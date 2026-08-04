import abc
import os

import torch
import torch.nn as nn

from typing import Callable

import jiant.proj.main.modeling.heads as heads

from jiant.proj.main.components.outputs import LogitsAndLossOutput
from jiant.proj.main.components.outputs import LogitsOutput
from jiant.utils.python.datastructures import take_one

from jiant.tasks.core import TaskTypes


class JiantTaskModelFactory:
    """This factory is used to create task models bundling the task,
       encoder, and task head within the task model.

    Attributes:
        registry (dict): Dynamic registry mapping task types to task models
    """

    registry = {}

    @classmethod
    def register(cls, task_type: TaskTypes) -> Callable:
        """Register task_type as a key mapping to a TaskModel

        Args:
            task_type (TaskTypes): TaskType key mapping to a BaseHead task head

        Returns:
            Callable: inner_wrapper() wrapping TaskModel constructor
        """

        def inner_wrapper(wrapped_class: Taskmodel) -> Callable:
            assert task_type not in cls.registry
            cls.registry[task_type] = wrapped_class
            return wrapped_class

        return inner_wrapper

    def __call__(cls, task, encoder, head, **kwargs):
        """This creates the TaskModel corresponding to the Task, abc.abstractmethod,
            and encoder used.

        Args:
            task (Task): Task
            encoder (JiantTransformersModel): encoder
            head (BaseHead): Task head
            **kwargs: Additional arguments for initializing TaskModel

        Returns:
            TaskModel: Initialized task model bundling task, encoder, and head
        """
        taskmodel_class = cls.registry[task.TASK_TYPE]
        taskmodel = taskmodel_class(task, encoder, head, **kwargs)
        return taskmodel


class Taskmodel(nn.Module, metaclass=abc.ABCMeta):
    def __init__(self, task, encoder, head):
        super().__init__()
        self.task = task
        self.encoder = encoder
        self.head = head
        self.layer_index = self._get_optional_int_env("BERT_LAYER_INDEX")
        self.tenney_probe_mode = os.environ.get("TENNEY_PROBE_MODE", "").strip()
        self.tenney_cumulative_max_layer = self._get_optional_int_env(
            "TENNEY_CUMULATIVE_MAX_LAYER"
        )
        self.freeze_encoder = os.environ.get("FREEZE_ENCODER", "0") == "1"
        if self.freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        self._init_tenney_probe()

    @staticmethod
    def _get_optional_int_env(name):
        value = os.environ.get(name, "")
        if value == "":
            return None
        return int(value)

    def _init_tenney_probe(self):
        if self.tenney_probe_mode == "":
            if self.tenney_cumulative_max_layer is not None:
                raise ValueError(
                    "TENNEY_CUMULATIVE_MAX_LAYER was set but TENNEY_PROBE_MODE is empty"
                )
            return
        if self.layer_index is not None:
            raise ValueError("TENNEY_PROBE_MODE and BERT_LAYER_INDEX are mutually exclusive")
        if self.tenney_probe_mode not in {"scalar_mix", "cumulative"}:
            raise ValueError(
                "TENNEY_PROBE_MODE must be scalar_mix or cumulative, got "
                f"{self.tenney_probe_mode}"
            )
        num_encoder_layers = getattr(getattr(self.encoder, "config", None), "num_hidden_layers", None)
        if num_encoder_layers is None:
            raise ValueError("TENNEY_PROBE_MODE requires encoder.config.num_hidden_layers")
        self.tenney_num_hidden_states = int(num_encoder_layers) + 1
        if self.tenney_probe_mode == "cumulative":
            if self.tenney_cumulative_max_layer is None:
                raise ValueError(
                    "TENNEY_PROBE_MODE=cumulative requires TENNEY_CUMULATIVE_MAX_LAYER"
                )
            if not (0 <= self.tenney_cumulative_max_layer < self.tenney_num_hidden_states):
                raise ValueError(
                    "TENNEY_CUMULATIVE_MAX_LAYER must be in [0, "
                    f"{self.tenney_num_hidden_states - 1}], got "
                    f"{self.tenney_cumulative_max_layer}"
                )
        elif self.tenney_cumulative_max_layer is not None:
            raise ValueError(
                "TENNEY_CUMULATIVE_MAX_LAYER should only be set for "
                "TENNEY_PROBE_MODE=cumulative"
            )

        self.tenney_scalar_logits = nn.Parameter(torch.zeros(self.tenney_num_hidden_states))
        self.tenney_scalar_gamma = nn.Parameter(torch.ones(1))
        print(
            "Tenney-style layer probing enabled: "
            f"mode={self.tenney_probe_mode}, "
            f"num_hidden_states={self.tenney_num_hidden_states}, "
            f"cumulative_max_layer={self.tenney_cumulative_max_layer}, "
            f"freeze_encoder={self.freeze_encoder}"
        )

    def encode_batch(self, input_ids, segment_ids, input_mask):
        if self.freeze_encoder:
            self.encoder.eval()
            with torch.no_grad():
                return self.encoder.encode(
                    input_ids=input_ids,
                    segment_ids=segment_ids,
                    input_mask=input_mask,
                )
        return self.encoder.encode(
            input_ids=input_ids,
            segment_ids=segment_ids,
            input_mask=input_mask,
        )

    def get_unpooled_for_probe(self, encoder_output):
        if self.tenney_probe_mode:
            hidden_states = encoder_output.other
            if hidden_states is None:
                raise ValueError(
                    "TENNEY_PROBE_MODE was set, but encoder did not return hidden_states"
                )
            if len(hidden_states) != self.tenney_num_hidden_states:
                raise ValueError(
                    "Unexpected hidden-state tensor count for Tenney probing: "
                    f"expected {self.tenney_num_hidden_states}, got {len(hidden_states)}"
                )
            if self.tenney_probe_mode == "cumulative":
                layer_count = self.tenney_cumulative_max_layer + 1
            else:
                layer_count = self.tenney_num_hidden_states
            weights = torch.softmax(self.tenney_scalar_logits[:layer_count], dim=0)
            mixed = None
            for layer_weight, layer_hidden in zip(weights, hidden_states[:layer_count]):
                if mixed is None:
                    mixed = layer_weight * layer_hidden
                else:
                    mixed = mixed + layer_weight * layer_hidden
            return self.tenney_scalar_gamma * mixed
        if self.layer_index is None:
            return encoder_output.unpooled
        hidden_states = encoder_output.other
        if hidden_states is None:
            raise ValueError("BERT_LAYER_INDEX was set, but encoder did not return hidden_states")
        if not (-len(hidden_states) <= self.layer_index < len(hidden_states)):
            raise IndexError(
                f"BERT_LAYER_INDEX={self.layer_index} is out of range for "
                f"{len(hidden_states)} hidden-state tensors"
            )
        return hidden_states[self.layer_index]

    def forward(self, batch, tokenizer, compute_loss: bool = False):
        raise NotImplementedError


@JiantTaskModelFactory.register(TaskTypes.CLASSIFICATION)
class ClassificationModel(Taskmodel):
    def __init__(self, task, encoder, head: heads.ClassificationHead, **kwargs):

        super().__init__(task=task, encoder=encoder, head=head)

    def forward(self, batch, tokenizer, compute_loss: bool = False):
        encoder_output = self.encode_batch(
            input_ids=batch.input_ids,
            segment_ids=batch.segment_ids,
            input_mask=batch.input_mask,
        )
        logits = self.head(pooled=encoder_output.pooled)
        if compute_loss:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                logits.view(-1, self.head.num_labels),
                batch.label_id.view(-1),
            )
            return LogitsAndLossOutput(logits=logits, loss=loss, other=encoder_output.other)
        else:
            return LogitsOutput(logits=logits, other=encoder_output.other)


@JiantTaskModelFactory.register(TaskTypes.REGRESSION)
class RegressionModel(Taskmodel):
    def __init__(self, task, encoder, head: heads.RegressionHead, **kwargs):
        super().__init__(task=task, encoder=encoder, head=head)

    def forward(self, batch, tokenizer, compute_loss: bool = False):
        encoder_output = self.encode_batch(
            input_ids=batch.input_ids,
            segment_ids=batch.segment_ids,
            input_mask=batch.input_mask,
        )
        # TODO: Abuse of notation - these aren't really logits  (issue #1187)
        logits = self.head(pooled=encoder_output.pooled)
        if compute_loss:
            loss_fct = nn.MSELoss()
            loss = loss_fct(logits.view(-1), batch.label.view(-1))
            return LogitsAndLossOutput(logits=logits, loss=loss, other=encoder_output.other)
        else:
            return LogitsOutput(logits=logits, other=encoder_output.other)


@JiantTaskModelFactory.register(TaskTypes.MULTIPLE_CHOICE)
class MultipleChoiceModel(Taskmodel):
    def __init__(self, task, encoder, head: heads.RegressionHead, **kwargs):
        super().__init__(task=task, encoder=encoder, head=head)
        self.num_choices = task.NUM_CHOICES

    def forward(self, batch, tokenizer, compute_loss: bool = False):
        choice_score_list = []
        encoder_output_other_ls = []
        for i in range(self.num_choices):
            encoder_output = self.encode_batch(
                input_ids=batch.input_ids[:, i],
                segment_ids=batch.segment_ids[:, i],
                input_mask=batch.input_mask[:, i],
            )
            choice_score = self.head(pooled=encoder_output.pooled)
            choice_score_list.append(choice_score)
            encoder_output_other_ls.append(encoder_output.other)

        reshaped_outputs = []
        if encoder_output_other_ls[0]:
            for j in range(len(encoder_output_other_ls[0])):
                reshaped_outputs.append(
                    [
                        torch.stack(
                            [misc[j][layer_i] for misc in encoder_output_other_ls],
                            dim=1,
                        )
                        for layer_i in range(len(encoder_output_other_ls[0][0]))
                    ]
                )
            reshaped_outputs = tuple(reshaped_outputs)

        logits = torch.cat(
            [choice_score.unsqueeze(1).squeeze(-1) for choice_score in choice_score_list], dim=1
        )

        if compute_loss:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_choices), batch.label_id.view(-1))
            return LogitsAndLossOutput(logits=logits, loss=loss, other=reshaped_outputs)
        else:
            return LogitsOutput(logits=logits, other=reshaped_outputs)


@JiantTaskModelFactory.register(TaskTypes.SPAN_COMPARISON_CLASSIFICATION)
class SpanComparisonModel(Taskmodel):
    def __init__(self, task, encoder, head: heads.SpanComparisonHead, **kwargs):
        super().__init__(task=task, encoder=encoder, head=head)

    def forward(self, batch, tokenizer, compute_loss: bool = False):
        """Summary

        Args:
            batch (TYPE): Description
            tokenizer (TYPE): Description
            compute_loss (bool, optional): Description

        Returns:
            TYPE: Description
        """
        encoder_output = self.encode_batch(
            input_ids=batch.input_ids,
            segment_ids=batch.segment_ids,
            input_mask=batch.input_mask,
        )
        logits = self.head(unpooled=self.get_unpooled_for_probe(encoder_output), spans=batch.spans)
        if compute_loss:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                logits.view(-1, self.head.num_labels),
                batch.label_id.view(-1),
            )
            return LogitsAndLossOutput(logits=logits, loss=loss, other=encoder_output.other)
        else:
            return LogitsOutput(logits=logits, other=encoder_output.other)


@JiantTaskModelFactory.register(TaskTypes.SPAN_PREDICTION)
class SpanPredictionModel(Taskmodel):
    def __init__(self, task, encoder, head: heads.TokenClassificationHead, **kwargs):
        super().__init__(task=task, encoder=encoder, head=head)
        self.offset_margin = 1000
        # 1000 is a big enough number that exp(-1000) will be strict 0 in float32.
        # So that if we add 1000 to the valid dimensions in the input of softmax,
        # we can guarantee the output distribution will only be non-zero at those dimensions.

    def forward(self, batch, tokenizer, compute_loss: bool = False):
        encoder_output = self.encode_batch(
            input_ids=batch.input_ids,
            segment_ids=batch.segment_ids,
            input_mask=batch.input_mask,
        )
        logits = self.head(unpooled=self.get_unpooled_for_probe(encoder_output))
        # Ensure logits in valid range is at least self.offset_margin higher than others
        logits_offset = logits.max() - logits.min() + self.offset_margin
        logits = logits + logits_offset * batch.selection_token_mask.unsqueeze(dim=2)
        if compute_loss:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                logits.transpose(dim0=1, dim1=2).flatten(end_dim=1),
                batch.gt_span_idxs.flatten(),
            )
            return LogitsAndLossOutput(logits=logits, loss=loss, other=encoder_output.other)
        else:
            return LogitsOutput(logits=logits, other=encoder_output.other)


@JiantTaskModelFactory.register(TaskTypes.MULTI_LABEL_SPAN_CLASSIFICATION)
class MultiLabelSpanComparisonModel(Taskmodel):
    def __init__(self, task, encoder, head: heads.SpanComparisonHead, **kwargs):
        super().__init__(task=task, encoder=encoder, head=head)

    def forward(self, batch, tokenizer, compute_loss: bool = False):
        encoder_output = self.encode_batch(
            input_ids=batch.input_ids,
            segment_ids=batch.segment_ids,
            input_mask=batch.input_mask,
        )
        logits = self.head(unpooled=self.get_unpooled_for_probe(encoder_output), spans=batch.spans)
        if compute_loss:
            loss_fct = nn.BCEWithLogitsLoss()
            loss = loss_fct(
                logits.view(-1, self.head.num_labels),
                batch.label_ids.float(),
            )
            return LogitsAndLossOutput(logits=logits, loss=loss, other=encoder_output.other)
        else:
            return LogitsOutput(logits=logits, other=encoder_output.other)


@JiantTaskModelFactory.register(TaskTypes.TAGGING)
class TokenClassificationModel(Taskmodel):
    """From RobertaForTokenClassification"""

    def __init__(self, task, encoder, head: heads.TokenClassificationHead, **kwargs):
        super().__init__(task=task, encoder=encoder, head=head)

    def forward(self, batch, tokenizer, compute_loss: bool = False):
        encoder_output = self.encode_batch(
            input_ids=batch.input_ids,
            segment_ids=batch.segment_ids,
            input_mask=batch.input_mask,
        )
        logits = self.head(unpooled=self.get_unpooled_for_probe(encoder_output))
        if compute_loss:
            loss_fct = nn.CrossEntropyLoss()
            active_loss = batch.label_mask.view(-1) == 1
            active_logits = logits.view(-1, self.head.num_labels)[active_loss]
            active_labels = batch.label_ids.view(-1)[active_loss]
            loss = loss_fct(active_logits, active_labels)
            return LogitsAndLossOutput(logits=logits, loss=loss, other=encoder_output.other)
        else:
            return LogitsOutput(logits=logits, other=encoder_output.other)


@JiantTaskModelFactory.register(TaskTypes.SQUAD_STYLE_QA)
class QAModel(Taskmodel):
    def __init__(self, task, encoder, head: heads.QAHead, **kwargs):
        super().__init__(task=task, encoder=encoder, head=head)

    def forward(self, batch, tokenizer, compute_loss: bool = False):
        encoder_output = self.encode_batch(
            input_ids=batch.input_ids,
            segment_ids=batch.segment_ids,
            input_mask=batch.input_mask,
        )
        logits = self.head(unpooled=self.get_unpooled_for_probe(encoder_output))
        if compute_loss:
            loss = compute_qa_loss(
                logits=logits,
                start_positions=batch.start_position,
                end_positions=batch.end_position,
            )
            return LogitsAndLossOutput(logits=logits, loss=loss, other=encoder_output.other)
        else:
            return LogitsOutput(logits=logits, other=encoder_output.other)


@JiantTaskModelFactory.register(TaskTypes.MASKED_LANGUAGE_MODELING)
class MLMModel(Taskmodel):
    def __init__(self, task, encoder, head: heads.BaseMLMHead, **kwargs):
        super().__init__(task=task, encoder=encoder, head=head)

    def forward(self, batch, tokenizer, compute_loss: bool = False):
        masked_batch = batch.get_masked(
            mlm_probability=self.task.mlm_probability,
            tokenizer=tokenizer,
            do_mask=self.task.do_mask,
        )
        encoder_output = self.encode_batch(
            input_ids=masked_batch.input_ids,
            segment_ids=masked_batch.segment_ids,
            input_mask=masked_batch.input_mask,
        )
        logits = self.head(unpooled=self.get_unpooled_for_probe(encoder_output))
        if compute_loss:
            loss = compute_mlm_loss(logits=logits, masked_lm_labels=masked_batch.masked_lm_labels)
            return LogitsAndLossOutput(logits=logits, loss=loss, other=encoder_output.other)
        else:
            return LogitsOutput(logits=logits, other=encoder_output.other)


@JiantTaskModelFactory.register(TaskTypes.EMBEDDING)
class EmbeddingModel(Taskmodel):
    def __init__(self, task, encoder, head: heads.AbstractPoolerHead, **kwargs):
        super().__init__(task=task, encoder=encoder, head=head)
        self.layer = kwargs["layer"]

    def forward(self, batch, tokenizer, compute_loss: bool = False):
        encoder_output = self.encode_batch(
            input_ids=batch.input_ids,
            segment_ids=batch.segment_ids,
            input_mask=batch.input_mask,
        )

        # A tuple of layers of hidden states
        hidden_states = take_one(encoder_output.other)
        layer_hidden_states = hidden_states[self.layer]

        if isinstance(self.head, heads.MeanPoolerHead):
            logits = self.head(unpooled=layer_hidden_states, input_mask=batch.input_mask)
        elif isinstance(self.head, heads.FirstPoolerHead):
            logits = self.head(layer_hidden_states)
        else:
            raise TypeError(type(self.head))

        # TODO: Abuse of notation - these aren't really logits  (issue #1187)
        if compute_loss:
            # TODO: make this optional?   (issue #1187)
            return LogitsAndLossOutput(
                logits=logits,
                loss=torch.tensor([0.0]),  # This is a horrible hack
                other=encoder_output.other,
            )
        else:
            return LogitsOutput(logits=logits, other=encoder_output.other)


def compute_mlm_loss(logits, masked_lm_labels):
    vocab_size = logits.shape[-1]
    loss_fct = nn.CrossEntropyLoss()
    return loss_fct(logits.view(-1, vocab_size), masked_lm_labels.view(-1))


def compute_qa_loss(logits, start_positions, end_positions):
    # Do we want to keep them as 1 tensor, or multiple?
    # bs x 2 x seq_len x 1

    start_logits, end_logits = logits[:, 0], logits[:, 1]
    # Taken from: RobertaForQuestionAnswering
    # If we are on multi-GPU, split add a dimension
    if len(start_positions.size()) > 1:
        start_positions = start_positions.squeeze(-1)
    if len(end_positions.size()) > 1:
        end_positions = end_positions.squeeze(-1)
    # sometimes the start/end positions are outside our model inputs, we ignore these terms
    ignored_index = start_logits.size(1)
    start_positions.clamp_(0, ignored_index)
    end_positions.clamp_(0, ignored_index)

    loss_fct = nn.CrossEntropyLoss(ignore_index=ignored_index)
    start_loss = loss_fct(start_logits, start_positions)
    end_loss = loss_fct(end_logits, end_positions)
    total_loss = (start_loss + end_loss) / 2
    return total_loss
