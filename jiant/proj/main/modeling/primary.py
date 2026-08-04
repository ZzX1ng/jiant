import abc
import atexit
import json
import os

from dataclasses import dataclass

from typing import Any
from typing import Callable
from typing import Dict
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F

import jiant.utils.python.strings as strings
from jiant.tasks.core import BatchMixin
from jiant.tasks.core import FeaturizationSpec
from jiant.tasks.core import Task

from jiant.proj.main.components.outputs import construct_output_from_dict
from jiant.proj.main.modeling.taskmodels import Taskmodel
from jiant.shared.model_resolution import ModelArchitectures

from jiant.utils.tokenization_utils import bow_tag_tokens
from jiant.utils.tokenization_utils import eow_tag_tokens
from jiant.utils.tokenization_utils import process_bytebpe_tokens
from jiant.utils.tokenization_utils import process_wordpiece_tokens
from jiant.utils.tokenization_utils import process_sentencepiece_tokens


_OUTLIER_PTQ_MODULES = []
_OUTLIER_PTQ_ATEXIT_REGISTERED = False


def _write_outlier_ptq_runtime_stats():
    output_path = os.environ.get("PTQ_OUTLIER_STATS_PATH", "").strip()
    if not output_path or not _OUTLIER_PTQ_MODULES:
        return
    module_summaries = [module.runtime_summary() for module in _OUTLIER_PTQ_MODULES]
    totals = {
        "weight_values": sum(item["weight_values"] for item in module_summaries),
        "weight_outliers": sum(item["weight_outliers"] for item in module_summaries),
        "activation_values": sum(item["activation_values"] for item in module_summaries),
        "activation_outliers": sum(item["activation_outliers"] for item in module_summaries),
        "low_bit_macs": sum(item["low_bit_macs"] for item in module_summaries),
        "outlier_macs": sum(item["outlier_macs"] for item in module_summaries),
        "low_bit_bops": sum(item["low_bit_bops"] for item in module_summaries),
        "outlier_replacement_bops": sum(
            item["outlier_replacement_bops"] for item in module_summaries
        ),
    }
    totals["weight_outlier_ratio"] = (
        totals["weight_outliers"] / totals["weight_values"]
        if totals["weight_values"]
        else 0.0
    )
    totals["activation_outlier_ratio"] = (
        totals["activation_outliers"] / totals["activation_values"]
        if totals["activation_values"]
        else 0.0
    )
    totals["normalized_bop_overhead"] = (
        (totals["outlier_replacement_bops"] - totals["low_bit_bops"])
        / totals["low_bit_bops"]
        if totals["low_bit_bops"]
        else 0.0
    )
    payload = {
        "mode": "single_sided_outlier_aware_fake_quant_ptq",
        "cost_model": "logical_replacement_bit_operations",
        "modules": module_summaries,
        "totals": totals,
    }
    try:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as writer:
            json.dump(payload, writer, indent=2, ensure_ascii=False)
            writer.write("\n")
    except Exception as exc:
        print(f"WARNING: failed to write PTQ outlier runtime stats: {exc}")


def _register_outlier_ptq_module(module):
    global _OUTLIER_PTQ_ATEXIT_REGISTERED
    _OUTLIER_PTQ_MODULES.append(module)
    if not _OUTLIER_PTQ_ATEXIT_REGISTERED:
        atexit.register(_write_outlier_ptq_runtime_stats)
        _OUTLIER_PTQ_ATEXIT_REGISTERED = True


@dataclass
class JiantModelOutput:
    pooled: torch.Tensor
    unpooled: torch.Tensor
    other: Any = None


def get_output_attr(output, attr_name, tuple_index=None):
    if hasattr(output, attr_name):
        return getattr(output, attr_name)
    if isinstance(output, dict) and attr_name in output:
        return output[attr_name]
    if tuple_index is not None and isinstance(output, (tuple, list)) and len(output) > tuple_index:
        return output[tuple_index]
    return None


class JiantModel(nn.Module):
    def __init__(
        self,
        task_dict: Dict[str, Task],
        encoder: nn.Module,
        taskmodels_dict: Dict[str, Taskmodel],
        task_to_taskmodel_map: Dict[str, str],
        tokenizer,
    ):
        super().__init__()
        self.task_dict = task_dict
        self.encoder = encoder
        self.taskmodels_dict = nn.ModuleDict(taskmodels_dict)
        self.task_to_taskmodel_map = task_to_taskmodel_map
        self.tokenizer = tokenizer

    def forward(self, batch: BatchMixin, task: Task, compute_loss: bool = False):
        """Calls to this forward method are delegated to the forward of the appropriate taskmodel.

        When JiantModel forward is called, the task name from the task argument is used as a key
        to select the appropriate submodule/taskmodel, and that taskmodel's forward is called.

        Args:
            batch (BatchMixin): model input.
            task (Task): task to which to delegate the forward call.
            compute_loss (bool): whether to calculate and return the loss.

        Returns:
            Dict containing the model output, optionally including the loss.

        """
        if isinstance(batch, dict):
            batch = task.Batch.from_dict(batch)
        if isinstance(task, str):
            task_name = task
            task = self.task_dict[task]
        else:
            task_name = task.name
            task = task
        taskmodel_key = self.task_to_taskmodel_map[task_name]
        taskmodel = self.taskmodels_dict[taskmodel_key]
        return taskmodel(
            batch=batch,
            tokenizer=self.tokenizer,
            compute_loss=compute_loss,
        ).to_dict()


def wrap_jiant_forward(
    jiant_model: Union[JiantModel, nn.DataParallel],
    batch: BatchMixin,
    task: Task,
    compute_loss: bool = False,
):
    """Wrapper to repackage model inputs using dictionaries for compatibility with DataParallel.

    Wrapper that converts batches (type BatchMixin) to dictionaries before delegating to
    JiantModel's forward method, and then converts the resulting model output dict into the
    appropriate model output dataclass.

    Args:
        jiant_model (Union[JiantModel, nn.DataParallel]):
        batch (BatchMixin): model input batch.
        task (Task): Task object passed for access in the taskmodel.
        compute_loss (bool): True if loss should be computed, False otherwise.

    Returns:
        Union[LogitsOutput, LogitsAndLossOutput, EmbeddingOutput]: model output dataclass.

    """
    assert isinstance(jiant_model, (JiantModel, nn.DataParallel))
    is_multi_gpu = isinstance(jiant_model, nn.DataParallel)
    model_output = construct_output_from_dict(
        jiant_model(
            batch=batch.to_dict() if is_multi_gpu else batch,
            task=task,
            compute_loss=compute_loss,
        )
    )
    if is_multi_gpu and compute_loss:
        model_output.loss = model_output.loss.mean()
    return model_output


class JiantTransformersModelFactory:
    """This factory is used to create JiantTransformersModels based on Huggingface's models.
    A wrapper class around Huggingface's Transformer models is used to abstract any inconsistencies
    in the classes.

    Attributes:
        registry (dict): Dynamic registry mapping ModelArchitectures to JiantTransformersModels
    """

    registry = {}

    @classmethod
    def get_registry(cls):
        return cls.registry

    @classmethod
    def build_featurization_spec(cls, model_type, max_seq_length):
        model_arch = ModelArchitectures.from_model_type(model_type)
        model_class = cls.get_registry()[model_arch]
        return model_class.get_feat_spec(model_type, max_seq_length)

    @classmethod
    def register(cls, model_arch: ModelArchitectures) -> Callable:
        """Register model_arch as a key mapping to a TaskModel

        Args:
            model_arch (ModelArchitectures): ModelArchitecture key mapping to a
                                             JiantTransformersModel

        Returns:
            Callable: inner_wrapper() wrapping TaskModel constructor
        """

        def inner_wrapper(wrapped_class: JiantTransformersModel) -> Callable:
            assert model_arch not in cls.registry
            cls.registry[model_arch] = wrapped_class
            return wrapped_class

        return inner_wrapper

    def __call__(cls, hf_model):
        """Returns the JiantTransformersModel wrapper class for the corresponding Hugging Face
        Transformer model.

        Args:
            hf_model (PreTrainedModel): Hugging Face model to convert to JiantTransformersModel

        Returns:
            JiantTransformersModel: Jiant wrapper class for Hugging Face model
        """
        encoder_class = cls.registry[ModelArchitectures(hf_model.config.model_type)]
        encoder = encoder_class(hf_model)
        return encoder


class JiantTransformersModel(metaclass=abc.ABCMeta):
    def __init__(self, baseObject):
        base_class = baseObject.__class__
        self.__class__ = type(
            base_class.__name__, (self.__class__, base_class), {}
        )
        self._copy_transformers_output_capture_registry(base_class=base_class)
        self.__dict__ = baseObject.__dict__
        self._maybe_install_piecewise_gelu()

    def _copy_transformers_output_capture_registry(self, base_class):
        try:
            from transformers.utils.output_capturing import _CAN_RECORD_REGISTRY
        except ImportError:
            return

        base_flags = _CAN_RECORD_REGISTRY.get(str(base_class))
        if base_flags is not None:
            _CAN_RECORD_REGISTRY[str(self.__class__)] = base_flags

    def _maybe_install_piecewise_gelu(self):
        layer_segments = os.environ.get("GELU_APPROX_LAYER_SEGMENTS", "")
        segments = os.environ.get("GELU_APPROX_SEGMENTS", "")
        if segments == "" and layer_segments == "":
            return
        min_x = float(os.environ.get("GELU_APPROX_MIN", "-4.0"))
        max_x = float(os.environ.get("GELU_APPROX_MAX", "4.0"))
        if not min_x < max_x:
            raise ValueError("GELU_APPROX_MIN must be smaller than GELU_APPROX_MAX")
        layer_segment_map = None
        if layer_segments:
            layer_segment_map = self._parse_gelu_layer_segments(layer_segments)
        else:
            segments = int(segments)
            if segments < 1:
                raise ValueError("GELU_APPROX_SEGMENTS must be a positive integer")
        replaced = 0
        layer_modules = getattr(getattr(self, "encoder", None), "layer", None)
        if layer_segment_map is not None:
            if layer_modules is None:
                raise ValueError("GELU_APPROX_LAYER_SEGMENTS requires encoder.layer modules")
            for layer_index, module in enumerate(layer_modules):
                if layer_index not in layer_segment_map:
                    continue
                module.intermediate_act_fn = PiecewiseLinearGelu(
                    segments=layer_segment_map[layer_index],
                    min_x=min_x,
                    max_x=max_x,
                )
                replaced += 1
            print(
                f"Installed layer-wise piecewise GELU: config={layer_segments}, "
                f"range=[{min_x}, {max_x}], modules={replaced}"
            )
        else:
            for module in self.modules():
                if hasattr(module, "intermediate_act_fn"):
                    module.intermediate_act_fn = PiecewiseLinearGelu(
                        segments=segments,
                        min_x=min_x,
                        max_x=max_x,
                    )
                    replaced += 1
            print(
                f"Installed piecewise GELU: segments={segments}, range=[{min_x}, {max_x}], "
                f"modules={replaced}"
            )

    def _parse_gelu_layer_segments(self, layer_segments):
        mapping = {}
        for spec in layer_segments.replace(";", ",").split(","):
            spec = spec.strip()
            if not spec:
                continue
            if ":" not in spec:
                raise ValueError(
                    "GELU_APPROX_LAYER_SEGMENTS entries must look like '0-11:4'"
                )
            layer_spec, segment_spec = spec.split(":", 1)
            segments = int(segment_spec)
            if segments < 1:
                raise ValueError("GELU layer segment counts must be positive")
            if "-" in layer_spec:
                start_spec, end_spec = layer_spec.split("-", 1)
                start = int(start_spec)
                end = int(end_spec)
            else:
                start = end = int(layer_spec)
            if start < 0 or end < start:
                raise ValueError("Invalid GELU layer range")
            for layer_index in range(start, end + 1):
                if layer_index in mapping:
                    raise ValueError(f"Duplicate GELU layer config for layer {layer_index}")
                mapping[layer_index] = segments
        if not mapping:
            raise ValueError("GELU_APPROX_LAYER_SEGMENTS did not select any layers")
        return mapping

    def _maybe_install_uniform_ptq(self):
        weight_bits_spec = os.environ.get("PTQ_WEIGHT_BITS", "").strip()
        act_bits_spec = os.environ.get("PTQ_ACT_BITS", "").strip()
        if weight_bits_spec == "" and act_bits_spec == "":
            return
        weight_bits = int(weight_bits_spec) if weight_bits_spec else 32
        act_bits = int(act_bits_spec) if act_bits_spec else 32
        weight_outlier_ratio = float(os.environ.get("PTQ_WEIGHT_OUTLIER_RATIO", "0"))
        act_outlier_ratio = float(os.environ.get("PTQ_ACT_OUTLIER_RATIO", "0"))
        outlier_bits = int(os.environ.get("PTQ_OUTLIER_BITS", "16"))
        act_quantile_sample_size = int(
            os.environ.get("PTQ_ACT_QUANTILE_SAMPLE_SIZE", "8192")
        )
        for name, bits in (("PTQ_WEIGHT_BITS", weight_bits), ("PTQ_ACT_BITS", act_bits)):
            if bits < 2 or bits > 32:
                raise ValueError(f"{name} must be in [2, 32], got {bits}")
        for name, ratio in (
            ("PTQ_WEIGHT_OUTLIER_RATIO", weight_outlier_ratio),
            ("PTQ_ACT_OUTLIER_RATIO", act_outlier_ratio),
        ):
            if ratio < 0 or ratio >= 1:
                raise ValueError(f"{name} must be in [0, 1), got {ratio}")
        if weight_outlier_ratio > 0 and act_outlier_ratio > 0:
            raise ValueError("Stage-1 outlier PTQ supports only one-sided protection per run")
        if outlier_bits <= max(weight_bits, act_bits) or outlier_bits > 32:
            raise ValueError(
                "PTQ_OUTLIER_BITS must be greater than both low-bit widths and at most 32"
            )
        if act_quantile_sample_size < 2:
            raise ValueError("PTQ_ACT_QUANTILE_SAMPLE_SIZE must be at least 2")
        if weight_bits == 32 and act_bits == 32:
            print("Uniform PTQ requested with W32A32; no linear modules replaced")
            return
        layer_modules = getattr(getattr(self, "encoder", None), "layer", None)
        if layer_modules is None:
            raise ValueError("Uniform PTQ requires encoder.layer modules")

        module_specs = [
            ("attention.self.query", ("attention", "self", "query")),
            ("attention.self.key", ("attention", "self", "key")),
            ("attention.self.value", ("attention", "self", "value")),
            ("attention.output.dense", ("attention", "output", "dense")),
            ("intermediate.dense", ("intermediate", "dense")),
            ("output.dense", ("output", "dense")),
        ]
        replaced = 0
        replaced_names = []
        for layer_index, layer in enumerate(layer_modules):
            for suffix, path in module_specs:
                parent = layer
                for attr in path[:-1]:
                    parent = getattr(parent, attr)
                attr = path[-1]
                linear = getattr(parent, attr)
                if not isinstance(linear, nn.Linear):
                    raise TypeError(
                        f"Expected nn.Linear at encoder.layer.{layer_index}.{suffix}, "
                        f"got {type(linear)}"
                    )
                module_name = f"encoder.layer.{layer_index}.{suffix}"
                if weight_outlier_ratio > 0 or act_outlier_ratio > 0:
                    replacement = OutlierAwareFakeQuantLinear(
                        linear=linear,
                        weight_bits=weight_bits,
                        act_bits=act_bits,
                        module_name=module_name,
                        weight_outlier_ratio=weight_outlier_ratio,
                        act_outlier_ratio=act_outlier_ratio,
                        outlier_bits=outlier_bits,
                        act_quantile_sample_size=act_quantile_sample_size,
                    )
                else:
                    replacement = UniformFakeQuantLinear(
                        linear=linear,
                        weight_bits=weight_bits,
                        act_bits=act_bits,
                        module_name=module_name,
                    )
                setattr(
                    parent,
                    attr,
                    replacement,
                )
                replaced += 1
                replaced_names.append(module_name)

        mode = (
            "single_sided_outlier_aware_fake_quant"
            if weight_outlier_ratio > 0 or act_outlier_ratio > 0
            else "uniform_fake_quant"
        )
        self.ptq_uniform_summary = {
            "mode": mode,
            "weight_bits": weight_bits,
            "act_bits": act_bits,
            "outlier_bits": outlier_bits,
            "weight_outlier_ratio": weight_outlier_ratio,
            "act_outlier_ratio": act_outlier_ratio,
            "granularity": "per_tensor_symmetric",
            "activation_scale": (
                "dynamic_sampled_quantile_per_forward"
                if act_outlier_ratio > 0
                else "dynamic_per_forward"
            ),
            "weight_scale": (
                "static_split_from_loaded_weight"
                if weight_outlier_ratio > 0
                else "dynamic_from_loaded_weight"
            ),
            "act_quantile_sample_size": act_quantile_sample_size,
            "modules_replaced": replaced,
            "module_names": replaced_names,
        }
        print(
            f"Installed {mode} PTQ: W{weight_bits}A{act_bits}, "
            f"W-outlier={weight_outlier_ratio:.6f}, "
            f"A-outlier={act_outlier_ratio:.6f}, outlier-bits={outlier_bits}, "
            f"modules={replaced}, target=bert_encoder_linear"
        )

    def _maybe_install_ffn_rank_pruning(self):
        rank_spec = os.environ.get("FFN_INTERMEDIATE_RANK", "")
        if rank_spec == "":
            return
        if os.environ.get("FFN_LOW_RANK", "") or os.environ.get("FFN_LOW_RANK_LAYER_SPEC", ""):
            raise ValueError(
                "Set only one of FFN_INTERMEDIATE_RANK, FFN_LOW_RANK, and "
                "FFN_LOW_RANK_LAYER_SPEC"
            )
        rank = int(rank_spec)
        if rank < 1:
            raise ValueError("FFN_INTERMEDIATE_RANK must be a positive integer")
        layer_modules = getattr(getattr(self, "encoder", None), "layer", None)
        if layer_modules is None:
            raise ValueError("FFN_INTERMEDIATE_RANK requires encoder.layer modules")
        replaced = 0
        original_sizes = set()
        with torch.no_grad():
            for layer_index, layer in enumerate(layer_modules):
                if not hasattr(layer, "intermediate") or not hasattr(layer, "output"):
                    continue
                intermediate_dense = getattr(layer.intermediate, "dense", None)
                output_dense = getattr(layer.output, "dense", None)
                if not isinstance(intermediate_dense, nn.Linear) or not isinstance(output_dense, nn.Linear):
                    continue
                original_size = intermediate_dense.out_features
                if output_dense.in_features != original_size:
                    raise ValueError(
                        f"Unexpected FFN shape at layer {layer_index}: "
                        f"intermediate out={original_size}, output in={output_dense.in_features}"
                    )
                if rank >= original_size:
                    original_sizes.add(original_size)
                    continue
                hidden_size = intermediate_dense.in_features
                out_features = output_dense.out_features
                device = intermediate_dense.weight.device
                dtype = intermediate_dense.weight.dtype

                in_score = intermediate_dense.weight.detach().float().norm(dim=1)
                out_score = output_dense.weight.detach().float().norm(dim=0)
                importance = in_score * out_score
                keep = torch.topk(importance, k=rank, largest=True).indices.sort().values
                keep = keep.to(device=intermediate_dense.weight.device)

                new_intermediate = nn.Linear(hidden_size, rank, bias=intermediate_dense.bias is not None)
                new_output = nn.Linear(rank, out_features, bias=output_dense.bias is not None)
                new_intermediate.to(device=device, dtype=dtype)
                new_output.to(device=output_dense.weight.device, dtype=output_dense.weight.dtype)

                new_intermediate.weight.copy_(intermediate_dense.weight.index_select(0, keep))
                if intermediate_dense.bias is not None:
                    new_intermediate.bias.copy_(intermediate_dense.bias.index_select(0, keep))
                new_output.weight.copy_(output_dense.weight.index_select(1, keep.to(output_dense.weight.device)))
                if output_dense.bias is not None:
                    new_output.bias.copy_(output_dense.bias)

                layer.intermediate.dense = new_intermediate
                layer.output.dense = new_output
                original_sizes.add(original_size)
                replaced += 1
        print(
            f"Installed FFN intermediate rank pruning: rank={rank}, "
            f"layers={replaced}, original_sizes={sorted(original_sizes)}"
        )

    def _maybe_install_ffn_low_rank(self):
        rank_spec = os.environ.get("FFN_LOW_RANK", "")
        layer_rank_spec = os.environ.get("FFN_LOW_RANK_LAYER_SPEC", "")
        if rank_spec == "" and layer_rank_spec == "":
            return
        if os.environ.get("FFN_INTERMEDIATE_RANK", ""):
            raise ValueError(
                "Set only one of FFN_INTERMEDIATE_RANK, FFN_LOW_RANK, and "
                "FFN_LOW_RANK_LAYER_SPEC"
            )
        if rank_spec and layer_rank_spec:
            raise ValueError("Set only one of FFN_LOW_RANK and FFN_LOW_RANK_LAYER_SPEC")
        rank = None
        layer_rank_map = None
        if layer_rank_spec:
            layer_rank_map = self._parse_ffn_low_rank_layer_spec(layer_rank_spec)
        else:
            rank = int(rank_spec)
            if rank < 1:
                raise ValueError("FFN_LOW_RANK must be a positive integer")
        layer_modules = getattr(getattr(self, "encoder", None), "layer", None)
        if layer_modules is None:
            raise ValueError("FFN low-rank requires encoder.layer modules")
        if layer_rank_map is not None:
            missing = sorted(set(range(len(layer_modules))) - set(layer_rank_map))
            if missing:
                raise ValueError(
                    "FFN_LOW_RANK_LAYER_SPEC must cover every encoder layer; "
                    f"missing={missing}"
                )
        replaced = 0
        shapes = set()
        ranks = set()
        with torch.no_grad():
            for layer_index, layer in enumerate(layer_modules):
                if not hasattr(layer, "intermediate") or not hasattr(layer, "output"):
                    continue
                layer_rank = layer_rank_map[layer_index] if layer_rank_map is not None else rank
                intermediate_dense = getattr(layer.intermediate, "dense", None)
                output_dense = getattr(layer.output, "dense", None)
                if not isinstance(intermediate_dense, nn.Linear) or not isinstance(output_dense, nn.Linear):
                    continue
                layer.intermediate.dense = self._build_svd_low_rank_linear(
                    intermediate_dense,
                    rank=layer_rank,
                    layer_index=layer_index,
                    name="intermediate.dense",
                )
                layer.output.dense = self._build_svd_low_rank_linear(
                    output_dense,
                    rank=layer_rank,
                    layer_index=layer_index,
                    name="output.dense",
                )
                shapes.add(
                    (
                        intermediate_dense.out_features,
                        intermediate_dense.in_features,
                        output_dense.out_features,
                        output_dense.in_features,
                    )
                )
                ranks.add(layer_rank)
                replaced += 1
        print(
            f"Installed FFN SVD low-rank: rank={rank if rank is not None else 'layer-wise'}, "
            f"layer_spec={layer_rank_spec}, layers={replaced}, ranks={sorted(ranks)}, "
            f"shapes={sorted(shapes)}"
        )

    def _parse_ffn_low_rank_layer_spec(self, layer_rank_spec):
        mapping = {}
        for spec in layer_rank_spec.replace(",", ";").split(";"):
            spec = spec.strip()
            if not spec:
                continue
            if ":" not in spec:
                raise ValueError("FFN_LOW_RANK_LAYER_SPEC entries must look like '0-14:512'")
            layer_spec, rank_spec = spec.split(":", 1)
            rank = int(rank_spec)
            if rank < 1:
                raise ValueError("FFN low-rank values must be positive")
            if "-" in layer_spec:
                start_spec, end_spec = layer_spec.split("-", 1)
                start = int(start_spec)
                end = int(end_spec)
            else:
                start = end = int(layer_spec)
            if start < 0 or end < start:
                raise ValueError("Invalid FFN low-rank layer range")
            for layer_index in range(start, end + 1):
                if layer_index in mapping:
                    raise ValueError(f"Duplicate FFN low-rank config for layer {layer_index}")
                mapping[layer_index] = rank
        if not mapping:
            raise ValueError("FFN_LOW_RANK_LAYER_SPEC did not select any layers")
        return mapping

    def _build_svd_low_rank_linear(self, linear, rank, layer_index, name):
        out_features, in_features = linear.weight.shape
        max_rank = min(out_features, in_features)
        if rank >= max_rank:
            raise ValueError(
                f"FFN_LOW_RANK={rank} is not lower than {name} max rank {max_rank} "
                f"at layer {layer_index}"
            )
        device = linear.weight.device
        dtype = linear.weight.dtype
        svd_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        weight = linear.weight.detach().to(device=svd_device, dtype=torch.float32)
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        u = u[:, :rank]
        s = s[:rank]
        vh = vh[:rank, :]
        sqrt_s = torch.sqrt(s)

        first = nn.Linear(in_features, rank, bias=False)
        second = nn.Linear(rank, out_features, bias=linear.bias is not None)
        first.weight.copy_((sqrt_s[:, None] * vh).cpu())
        second.weight.copy_((u * sqrt_s[None, :]).cpu())
        if linear.bias is not None:
            second.bias.copy_(linear.bias.detach().float().cpu())
        return nn.Sequential(
            first.to(device=device, dtype=dtype),
            second.to(device=device, dtype=dtype),
        )

    @classmethod
    @abc.abstractmethod
    def normalize_tokenizations(cls, tokenizer, space_tokenization, target_tokenization):
        """Abstract method to tag space_tokenization and process target_tokenization with
        the relevant tokenization method for the model.
        """
        pass

    @abc.abstractmethod
    def get_mlm_weights_dict(self, weights_dict):
        """Abstract method to get the pre-trained masked-language modeling head weights
        from the pretrained model from the weights_dict
        """
        pass

    @abc.abstractmethod
    def get_feat_spec(self, weights_dict):
        """Abstract method that should return a FeaturizationSpec specifying the
        tokenization details used for the model
        """
        pass

    def get_hidden_size(self):
        return self.config.hidden_size

    def get_hidden_dropout_prob(self):
        return self.config.hidden_dropout_prob

    def encode(self, input_ids, segment_ids, input_mask, output_hidden_states=True):
        output = self.forward(
            input_ids=input_ids,
            token_type_ids=segment_ids,
            attention_mask=input_mask,
            output_hidden_states=output_hidden_states,
        )
        hidden_states = get_output_attr(output, "hidden_states", tuple_index=2)
        return JiantModelOutput(
            pooled=get_output_attr(output, "pooler_output", tuple_index=1),
            unpooled=get_output_attr(output, "last_hidden_state", tuple_index=0),
            other=hidden_states,
        )


class PiecewiseLinearGelu(nn.Module):
    def __init__(self, segments: int, min_x: float = -4.0, max_x: float = 4.0):
        super().__init__()
        xs = torch.linspace(min_x, max_x, steps=segments + 1)
        ys = F.gelu(xs)
        self.segments = segments
        self.min_x = min_x
        self.max_x = max_x
        self.step = (max_x - min_x) / segments
        self.register_buffer("xs", xs)
        self.register_buffer("ys", ys)

    def forward(self, x):
        xs = self.xs.to(device=x.device, dtype=x.dtype)
        ys = self.ys.to(device=x.device, dtype=x.dtype)
        clipped = x.clamp(self.min_x, self.max_x)
        if self.segments == 1:
            idx = torch.zeros_like(x, dtype=torch.long)
        else:
            idx = torch.floor((clipped - self.min_x) / self.step).long()
            idx = idx.clamp(0, self.segments - 1)
        x0 = xs[idx]
        y0 = ys[idx]
        y1 = ys[idx + 1]
        y = y0 + (clipped - x0) * (y1 - y0) / self.step
        return torch.where(
            x < self.min_x,
            torch.zeros_like(x),
            torch.where(x > self.max_x, x, y),
        )


class UniformFakeQuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear, weight_bits: int, act_bits: int, module_name: str):
        super().__init__()
        self.linear = linear
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.module_name = module_name

    @staticmethod
    def fake_quant_tensor(x: torch.Tensor, bits: int):
        if bits >= 32:
            return x
        qmax = (1 << (bits - 1)) - 1
        max_abs = x.detach().abs().max()
        if max_abs.item() == 0:
            return x
        scale = max_abs / qmax
        return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale

    def forward(self, x):
        qx = self.fake_quant_tensor(x, self.act_bits)
        qw = self.fake_quant_tensor(self.linear.weight, self.weight_bits)
        return F.linear(qx, qw, self.linear.bias)

    def extra_repr(self):
        return (
            f"module_name={self.module_name}, "
            f"weight_bits={self.weight_bits}, act_bits={self.act_bits}"
        )


class OutlierAwareFakeQuantLinear(nn.Module):
    def __init__(
        self,
        linear: nn.Linear,
        weight_bits: int,
        act_bits: int,
        module_name: str,
        weight_outlier_ratio: float,
        act_outlier_ratio: float,
        outlier_bits: int,
        act_quantile_sample_size: int,
    ):
        super().__init__()
        self.linear = linear
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.module_name = module_name
        self.weight_outlier_ratio = weight_outlier_ratio
        self.act_outlier_ratio = act_outlier_ratio
        self.outlier_bits = outlier_bits
        self.act_quantile_sample_size = act_quantile_sample_size

        self.weight_values = linear.weight.numel()
        self.weight_outliers = 0
        self.weight_threshold = None
        self.activation_values = 0
        self.activation_outliers = 0
        self.activation_threshold_sum = 0.0
        self.activation_threshold_min = None
        self.activation_threshold_max = None
        self.activation_calls = 0
        self.low_bit_macs = 0
        self.outlier_macs = 0
        self.low_bit_bops = 0
        self.outlier_replacement_bops = 0

        with torch.no_grad():
            if weight_outlier_ratio > 0:
                flat_abs = linear.weight.detach().abs().reshape(-1)
                outlier_count = max(1, int(round(flat_abs.numel() * weight_outlier_ratio)))
                outlier_count = min(outlier_count, flat_abs.numel() - 1)
                top_values, top_indices = torch.topk(flat_abs, k=outlier_count, largest=True)
                flat_mask = torch.zeros_like(flat_abs, dtype=torch.bool)
                flat_mask[top_indices] = True
                weight_mask = flat_mask.reshape_as(linear.weight)
                quant_weight = self._split_fake_quant(
                    linear.weight.detach(),
                    weight_mask,
                    low_bits=weight_bits,
                    high_bits=outlier_bits,
                )
                self.weight_outliers = outlier_count
                self.weight_threshold = float(top_values.min().item())
            else:
                quant_weight = UniformFakeQuantLinear.fake_quant_tensor(
                    linear.weight.detach(), weight_bits
                )
        self.register_buffer("quant_weight", quant_weight)
        _register_outlier_ptq_module(self)

    @staticmethod
    def _split_fake_quant(x, outlier_mask, low_bits, high_bits):
        normal = x.masked_fill(outlier_mask, 0)
        outlier = x.masked_fill(~outlier_mask, 0)
        quant_normal = UniformFakeQuantLinear.fake_quant_tensor(normal, low_bits)
        quant_outlier = UniformFakeQuantLinear.fake_quant_tensor(outlier, high_bits)
        return quant_normal + quant_outlier

    def _activation_outlier_mask(self, x):
        flat_abs = x.detach().abs().reshape(-1)
        if flat_abs.numel() > self.act_quantile_sample_size:
            stride = max(flat_abs.numel() // self.act_quantile_sample_size, 1)
            sample = flat_abs[::stride][: self.act_quantile_sample_size]
        else:
            sample = flat_abs
        threshold = torch.quantile(
            sample.float(), 1.0 - self.act_outlier_ratio
        ).to(device=x.device, dtype=x.dtype)
        return flat_abs.reshape_as(x) > threshold, threshold

    def forward(self, x):
        if self.act_outlier_ratio > 0:
            act_mask, threshold = self._activation_outlier_mask(x)
            qx = self._split_fake_quant(
                x,
                act_mask,
                low_bits=self.act_bits,
                high_bits=self.outlier_bits,
            )
            activation_outliers = int(act_mask.sum().item())
            threshold_value = float(threshold.item())
            self.activation_values += x.numel()
            self.activation_outliers += activation_outliers
            self.activation_threshold_sum += threshold_value
            self.activation_threshold_min = (
                threshold_value
                if self.activation_threshold_min is None
                else min(self.activation_threshold_min, threshold_value)
            )
            self.activation_threshold_max = (
                threshold_value
                if self.activation_threshold_max is None
                else max(self.activation_threshold_max, threshold_value)
            )
            self.activation_calls += 1
        else:
            qx = UniformFakeQuantLinear.fake_quant_tensor(x, self.act_bits)
            activation_outliers = 0

        rows = x.numel() // self.linear.in_features
        total_macs = rows * self.linear.weight.numel()
        if self.weight_outlier_ratio > 0:
            outlier_macs = rows * self.weight_outliers
            high_bit_product = self.act_bits * self.outlier_bits
        else:
            outlier_macs = activation_outliers * self.linear.out_features
            high_bit_product = self.outlier_bits * self.weight_bits
        low_bit_product = self.act_bits * self.weight_bits
        low_bit_bops = total_macs * low_bit_product
        mixed_precision_bops = low_bit_bops + outlier_macs * (
            high_bit_product - low_bit_product
        )
        self.low_bit_macs += total_macs
        self.outlier_macs += outlier_macs
        self.low_bit_bops += low_bit_bops
        self.outlier_replacement_bops += mixed_precision_bops
        return F.linear(qx, self.quant_weight, self.linear.bias)

    def runtime_summary(self):
        return {
            "module_name": self.module_name,
            "weight_bits": self.weight_bits,
            "activation_bits": self.act_bits,
            "outlier_bits": self.outlier_bits,
            "weight_target_outlier_ratio": self.weight_outlier_ratio,
            "activation_target_outlier_ratio": self.act_outlier_ratio,
            "weight_values": self.weight_values,
            "weight_outliers": self.weight_outliers,
            "weight_actual_outlier_ratio": (
                self.weight_outliers / self.weight_values if self.weight_values else 0.0
            ),
            "weight_threshold": self.weight_threshold,
            "activation_values": self.activation_values,
            "activation_outliers": self.activation_outliers,
            "activation_actual_outlier_ratio": (
                self.activation_outliers / self.activation_values
                if self.activation_values
                else 0.0
            ),
            "activation_threshold_mean": (
                self.activation_threshold_sum / self.activation_calls
                if self.activation_calls
                else None
            ),
            "activation_threshold_min": self.activation_threshold_min,
            "activation_threshold_max": self.activation_threshold_max,
            "activation_calls": self.activation_calls,
            "low_bit_macs": self.low_bit_macs,
            "outlier_macs": self.outlier_macs,
            "low_bit_bops": self.low_bit_bops,
            "outlier_replacement_bops": self.outlier_replacement_bops,
            "normalized_bop_overhead": (
                (self.outlier_replacement_bops - self.low_bit_bops)
                / self.low_bit_bops
                if self.low_bit_bops
                else 0.0
            ),
        }

    def extra_repr(self):
        return (
            f"module_name={self.module_name}, weight_bits={self.weight_bits}, "
            f"act_bits={self.act_bits}, outlier_bits={self.outlier_bits}, "
            f"weight_outlier_ratio={self.weight_outlier_ratio}, "
            f"act_outlier_ratio={self.act_outlier_ratio}"
        )


@JiantTransformersModelFactory.register(ModelArchitectures.BERT)
class JiantBertModel(JiantTransformersModel):
    def __init__(self, baseObject):
        super().__init__(baseObject)

    def encode(self, input_ids, segment_ids, input_mask, output_hidden_states=True):
        output = self.forward(
            input_ids=input_ids,
            token_type_ids=segment_ids,
            attention_mask=input_mask,
            output_hidden_states=output_hidden_states,
        )
        return JiantModelOutput(
            pooled=get_output_attr(output, "pooler_output", tuple_index=1),
            unpooled=get_output_attr(output, "last_hidden_state", tuple_index=0),
            other=get_output_attr(output, "hidden_states", tuple_index=2),
        )

    @classmethod
    def normalize_tokenizations(cls, tokenizer, space_tokenization, target_tokenization):
        """See tokenization_normalization.py for details"""
        if tokenizer.init_kwargs.get("do_lower_case", False):
            space_tokenization = [token.lower() for token in space_tokenization]
        modifed_space_tokenization = bow_tag_tokens(space_tokenization)
        modifed_target_tokenization = process_wordpiece_tokens(target_tokenization)

        return modifed_space_tokenization, modifed_target_tokenization

    def get_feat_spec(self, max_seq_length):
        return FeaturizationSpec(
            max_seq_length=max_seq_length,
            cls_token_at_end=False,
            pad_on_left=False,
            cls_token_segment_id=0,
            pad_token_segment_id=0,
            pad_token_id=0,
            pad_token_mask_id=0,
            sequence_a_segment_id=0,
            sequence_b_segment_id=1,
            sep_token_extra=False,
        )

    def get_mlm_weights_dict(self, weights_dict):
        mlm_weights_map = {
            "bias": "cls.predictions.bias",
            "dense.weight": "cls.predictions.transform.dense.weight",
            "dense.bias": "cls.predictions.transform.dense.bias",
            "LayerNorm.weight": "cls.predictions.transform.LayerNorm.weight",
            "LayerNorm.bias": "cls.predictions.transform.LayerNorm.bias",
            "decoder.weight": "cls.predictions.decoder.weight",
            "decoder.bias": "cls.predictions.bias",  # <-- linked directly to bias
        }
        mlm_weights_dict = {new_k: weights_dict[old_k] for new_k, old_k in mlm_weights_map.items()}
        return mlm_weights_dict


@JiantTransformersModelFactory.register(ModelArchitectures.ROBERTA)
class JiantRobertaModel(JiantTransformersModel):
    def __init__(self, baseObject):
        super().__init__(baseObject)

    @classmethod
    def normalize_tokenizations(cls, tokenizer, space_tokenization, target_tokenization):
        """See tokenization_normalization.py for details"""
        modifed_space_tokenization = bow_tag_tokens(space_tokenization)
        modifed_target_tokenization = ["Ġ" + target_tokenization[0]] + target_tokenization[1:]
        modifed_target_tokenization = process_bytebpe_tokens(modifed_target_tokenization)

        return modifed_space_tokenization, modifed_target_tokenization

    def get_mlm_weights_dict(self, weights_dict):
        mlm_weights_dict = {
            strings.remove_prefix(k, "lm_head."): v for k, v in weights_dict.items()
        }
        mlm_weights_dict["decoder.bias"] = mlm_weights_dict["bias"]
        return mlm_weights_dict

    def get_feat_spec(self, max_seq_length):
        # RoBERTa is weird
        # token 0 = '<s>' which is the cls_token
        # token 1 = '</s>' which is the sep_token
        # Also two '</s>'s are used between sentences. Yes, not '</s><s>'.
        return FeaturizationSpec(
            max_seq_length=max_seq_length,
            cls_token_at_end=False,
            pad_on_left=False,
            cls_token_segment_id=0,
            pad_token_segment_id=0,
            pad_token_id=1,  # Roberta uses pad_token_id = 1
            pad_token_mask_id=0,
            sequence_a_segment_id=0,
            sequence_b_segment_id=0,  # RoBERTa has no token_type_ids
            sep_token_extra=True,
        )


@JiantTransformersModelFactory.register(ModelArchitectures.DEBERTAV2)
class JiantDebertaV2Model(JiantTransformersModel):
    def __init__(self, baseObject):
        super().__init__(baseObject)

    @classmethod
    def normalize_tokenizations(cls, tokenizer, space_tokenization, target_tokenization):
        """See tokenization_normalization.py for details"""
        space_tokenization = [token for token in space_tokenization]
        modifed_space_tokenization = bow_tag_tokens(space_tokenization)
        modifed_target_tokenization = process_sentencepiece_tokens(target_tokenization)

        return modifed_space_tokenization, modifed_target_tokenization

    def encode(self, input_ids, segment_ids, input_mask, output_hidden_states=True):
        output = self.forward(
            input_ids=input_ids,
            token_type_ids=segment_ids,
            attention_mask=input_mask,
            output_hidden_states=output_hidden_states,
        )
        return JiantModelOutput(
            pooled=output.last_hidden_state[:, 0, :],
            unpooled=output.last_hidden_state,
            other=output.hidden_states,
        )

    def get_mlm_weights_dict(self, weights_dict):
        mlm_weights_map = {
            "bias": "cls.predictions.bias",
            "dense.weight": "cls.predictions.transform.dense.weight",
            "dense.bias": "cls.predictions.transform.dense.bias",
            "LayerNorm.weight": "cls.predictions.transform.LayerNorm.weight",
            "LayerNorm.bias": "cls.predictions.transform.LayerNorm.bias",
            "decoder.weight": "cls.predictions.decoder.weight",
            "decoder.bias": "cls.predictions.bias",  # <-- linked directly to bias
        }
        mlm_weights_dict = {new_k: weights_dict[old_k] for new_k, old_k in mlm_weights_map.items()}
        return mlm_weights_dict

    def get_feat_spec(self, max_seq_length):
        return FeaturizationSpec(
            max_seq_length=max_seq_length,
            cls_token_at_end=False,
            pad_on_left=False,
            cls_token_segment_id=0,
            pad_token_segment_id=0,
            pad_token_id=0,
            pad_token_mask_id=0,
            sequence_a_segment_id=0,
            sequence_b_segment_id=1,
            sep_token_extra=False,
        )


@JiantTransformersModelFactory.register(ModelArchitectures.XLM_ROBERTA)
class JiantXLMRobertaModel(JiantTransformersModel):
    def __init__(self, baseObject):
        super().__init__(baseObject)

    @classmethod
    def normalize_tokenizations(cls, tokenizer, space_tokenization, target_tokenization):
        """See tokenization_normalization.py for details"""
        space_tokenization = [token.lower() for token in space_tokenization]
        modifed_space_tokenization = bow_tag_tokens(space_tokenization)
        modifed_target_tokenization = process_sentencepiece_tokens(target_tokenization)

        return modifed_space_tokenization, modifed_target_tokenization

    def get_feat_spec(self, max_seq_length):
        # XLM-RoBERTa is weird
        # token 0 = '<s>' which is the cls_token
        # token 1 = '</s>' which is the sep_token
        # Also two '</s>'s are used between sentences. Yes, not '</s><s>'.
        return FeaturizationSpec(
            max_seq_length=max_seq_length,
            cls_token_at_end=False,
            pad_on_left=False,
            cls_token_segment_id=0,
            pad_token_segment_id=0,
            pad_token_id=1,  # XLM-RoBERTa uses pad_token_id = 1
            pad_token_mask_id=0,
            sequence_a_segment_id=0,
            sequence_b_segment_id=0,  # XLM-RoBERTa has no token_type_ids
            sep_token_extra=True,
        )

    def get_mlm_weights_dict(self, weights_dict):
        mlm_weights_dict = {
            strings.remove_prefix(k, "lm_head."): v for k, v in weights_dict.items()
        }
        mlm_weights_dict["decoder.bias"] = mlm_weights_dict["bias"]
        return mlm_weights_dict


@JiantTransformersModelFactory.register(ModelArchitectures.XLM)
class JiantXLMModel(JiantTransformersModel):
    def __init__(self, baseObject):
        super().__init__(baseObject)

    @classmethod
    def normalize_tokenizations(cls, tokenizer, space_tokenization, target_tokenization):
        """See tokenization_normalization.py for details"""
        if tokenizer.init_kwargs.get("do_lowercase_and_remove_accent", False):
            space_tokenization = [token.lower() for token in space_tokenization]
        modifed_space_tokenization = eow_tag_tokens(space_tokenization)
        modifed_target_tokenization = target_tokenization

        return modifed_space_tokenization, modifed_target_tokenization

    def get_feat_spec(self, max_seq_length):
        return FeaturizationSpec(
            max_seq_length=max_seq_length,
            cls_token_at_end=False,
            pad_on_left=False,
            cls_token_segment_id=0,
            pad_token_segment_id=0,
            pad_token_id=0,
            pad_token_mask_id=0,
            sequence_a_segment_id=0,
            sequence_b_segment_id=0,  # RoBERTa has no token_type_ids
            sep_token_extra=False,
        )


@JiantTransformersModelFactory.register(ModelArchitectures.ALBERT)
class JiantAlbertModel(JiantTransformersModel):
    def __init__(self, baseObject):
        super().__init__(baseObject)

    @classmethod
    def normalize_tokenizations(cls, tokenizer, space_tokenization, target_tokenization):
        """See tokenization_normalization.py for details"""
        space_tokenization = [token.lower() for token in space_tokenization]
        modifed_space_tokenization = bow_tag_tokens(space_tokenization)
        modifed_target_tokenization = process_sentencepiece_tokens(target_tokenization)

        return modifed_space_tokenization, modifed_target_tokenization

    def get_mlm_weights_dict(self, weights_dict):
        mlm_weights_dict = {
            strings.remove_prefix(k, "predictions."): v for k, v in weights_dict.items()
        }
        return mlm_weights_dict

    def get_feat_spec(self, max_seq_length):
        return FeaturizationSpec(
            max_seq_length=max_seq_length,
            cls_token_at_end=False,  # ?
            pad_on_left=False,  # ok
            cls_token_segment_id=0,  # ok
            pad_token_segment_id=0,  # ok
            pad_token_id=0,  # I think?
            pad_token_mask_id=0,  # I think?
            sequence_a_segment_id=0,  # I think?
            sequence_b_segment_id=1,  # I think?
            sep_token_extra=False,
        )


@JiantTransformersModelFactory.register(ModelArchitectures.ELECTRA)
class JiantElectraModel(JiantTransformersModel):
    def __init__(self, baseObject):
        super().__init__(baseObject)

    def encode(self, input_ids, segment_ids, input_mask):
        output = self.forward(
            input_ids=input_ids, token_type_ids=segment_ids, attention_mask=input_mask
        )
        unpooled = output.hidden_states
        pooled = unpooled[:, 0, :]
        return JiantModelOutput(pooled=pooled, unpooled=unpooled, other=output.hidden_states)

    def get_feat_spec(self, max_seq_length):
        return FeaturizationSpec(
            max_seq_length=max_seq_length,
            cls_token_at_end=False,
            pad_on_left=False,
            cls_token_segment_id=0,
            pad_token_segment_id=0,
            pad_token_id=0,
            pad_token_mask_id=0,
            sequence_a_segment_id=0,
            sequence_b_segment_id=1,
            sep_token_extra=False,
        )

    @classmethod
    def normalize_tokenizations(cls, tokenizer, space_tokenization, target_tokenization):
        raise NotImplementedError()

    def get_mlm_weights_dict(self, weights_dict):
        raise NotImplementedError()


@JiantTransformersModelFactory.register(ModelArchitectures.BART)
class JiantBartModel(JiantTransformersModel):
    def __init__(self, baseObject):
        super().__init__(baseObject)

    def get_hidden_size(self):
        return self.config.d_model

    def get_hidden_dropout_prob(self):
        return self.config.dropout

    def get_feat_spec(self, max_seq_length):
        # BART is weird
        # token 0 = '<s>' which is the cls_token
        # token 1 = '</s>' which is the sep_token
        # Also two '</s>'s are used between sentences. Yes, not '</s><s>'.
        return FeaturizationSpec(
            max_seq_length=max_seq_length,
            cls_token_at_end=False,
            pad_on_left=False,
            cls_token_segment_id=0,
            pad_token_segment_id=0,
            pad_token_id=1,  # BART uses pad_token_id = 1
            pad_token_mask_id=0,
            sequence_a_segment_id=0,
            sequence_b_segment_id=0,  # BART has no token_type_ids
            sep_token_extra=True,
        )

    def encode(self, input_ids, input_mask, *args):
        # BART and mBART and encoder-decoder architectures.
        # As described in the BART paper and implemented in Transformers,
        # for single input tasks, the encoder input is the sequence,
        # the decode input is 1-shifted sequence, and the resulting
        # sentence representation is the final decoder state.
        # That's what we use for `unpooled` here.
        dec_last, dec_all, enc_last, enc_all = super().__call__(
            input_ids=input_ids,
            attention_mask=input_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        unpooled = dec_last
        other = (enc_all + dec_all,)

        bsize, slen = input_ids.shape
        batch_idx = torch.arange(bsize).to(input_ids.device)
        # Get last non-pad index
        pooled = unpooled[batch_idx, slen - input_ids.eq(self.config.pad_token_id).sum(1) - 1]
        return JiantModelOutput(pooled=pooled, unpooled=unpooled, other=other)

    def get_mlm_weights_dict(self, weights_dict):
        raise NotImplementedError()


@JiantTransformersModelFactory.register(ModelArchitectures.MBART)
class JiantMBartModel(JiantBartModel):
    def __init__(self, baseObject):
        super().__init__(baseObject)

    @classmethod
    def normalize_tokenizations(cls, tokenizer, space_tokenization, target_tokenization):
        raise NotImplementedError()

    def get_feat_spec(self, max_seq_length):
        # mBART is weird
        # token 0 = '<s>' which is the cls_token
        # token 1 = '</s>' which is the sep_token
        # Also two '</s>'s are used between sentences. Yes, not '</s><s>'.
        return FeaturizationSpec(
            max_seq_length=max_seq_length,
            cls_token_at_end=False,
            pad_on_left=False,
            cls_token_segment_id=0,
            pad_token_segment_id=0,
            pad_token_id=1,  # mBART uses pad_token_id = 1
            pad_token_mask_id=0,
            sequence_a_segment_id=0,
            sequence_b_segment_id=0,  # mBART has no token_type_ids
            sep_token_extra=True,
        )

    def get_mlm_weights_dict(self, weights_dict):
        raise NotImplementedError()
