#!/usr/bin/env python
"""Run the `adapters` (AdapterHub) library on the local Transformers 5.x build.

`adapters 1.3.0` pins `transformers~=4.57.6`, while this project runs Transformers
5.22.1.  A static scan of every `transformers` symbol the package imports shows that
204 of 219 symbols exist in 5.22.1 and that the Llama code path is fully available; the
missing ones are either other architectures (ALBERT/BEiT/BERT/DistilBERT/RoBERTa/ViT/
XLM-RoBERTa attention classes) or five symbols that were moved or dropped upstream.

This module restores exactly those five symbols *without touching the installed
Transformers package*, then exposes thin helpers for building bottleneck configs,
attaching them to a causal LM, and saving/loading only the adapter weights.

Verified behaviour on MiniCPM5-1B (see doc/experiments/task_1_adapter_math.md):

* `adapters.init` + `add_adapter` + `train_adapter` work on `LlamaForCausalLM`;
* deactivating the adapter reproduces the base logits bit for bit;
* saving only `adapter.safetensors` + `adapter_config.json` and reloading with
  `with_head=False` reproduces the trained logits bit for bit.
"""

from __future__ import annotations

import contextlib
import json
import re
import tempfile
from pathlib import Path
from typing import Any

ADAPTER_STRUCTURES = {
    "houlsby": "double_seq_bn",
    "pfeiffer": "seq_bn",
    "parallel": "par_seq_bn",
}
ADAPTER_INIT_SCHEMES = {"bert", "mam_adapter", "houlsby"}

_REMOTE_URL = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def apply_shims() -> dict[str, str]:
    """Restore the five symbols `adapters` needs.  Returns what was patched."""
    import huggingface_hub
    import transformers
    import transformers.modeling_utils as modeling_utils
    import transformers.utils as utils
    import transformers.utils.generic as generic

    patched: dict[str, str] = {}

    if not hasattr(huggingface_hub, "HfFolder"):
        class HfFolder:  # minimal stand-in; adapter training never touches the Hub
            @staticmethod
            def get_token():
                return None

            @staticmethod
            def save_token(token):
                return None

            @staticmethod
            def delete_token():
                return None

        huggingface_hub.HfFolder = HfFolder
        patched["huggingface_hub.HfFolder"] = "stub (Hub token API removed upstream)"

    if not hasattr(utils, "is_remote_url"):
        def is_remote_url(url):
            return isinstance(url, str) and bool(_REMOTE_URL.match(url))

        utils.is_remote_url = is_remote_url
        transformers.utils.is_remote_url = is_remote_url
        patched["transformers.utils.is_remote_url"] = "regex implementation"

    if not hasattr(generic, "_CAN_RECORD_REGISTRY"):
        from transformers.utils.output_capturing import _CAN_RECORD_REGISTRY

        generic._CAN_RECORD_REGISTRY = _CAN_RECORD_REGISTRY
        patched["transformers.utils.generic._CAN_RECORD_REGISTRY"] = (
            "re-exported from transformers.utils.output_capturing"
        )

    if not hasattr(generic, "working_or_temp_dir"):
        @contextlib.contextmanager
        def working_or_temp_dir(working_dir=None, use_temp_dir=False):
            if working_dir is None or use_temp_dir:
                with tempfile.TemporaryDirectory() as directory:
                    yield Path(directory)
            else:
                yield Path(working_dir)

        generic.working_or_temp_dir = working_or_temp_dir
        patched["transformers.utils.generic.working_or_temp_dir"] = (
            "context manager (only used by push-to-hub)"
        )

    if not hasattr(modeling_utils, "_init_weights"):
        modeling_utils._init_weights = False
        patched["transformers.modeling_utils._init_weights"] = (
            "False (module-level flag only read by adapter heads)"
        )

    return patched


def import_adapters():
    """Apply the shims and return the imported `adapters` module."""
    apply_shims()
    import adapters

    return adapters


def build_adapter_config(spec: dict[str, Any]):
    """Build a bottleneck config from a plain dict."""
    adapters = import_adapters()
    structure = spec.get("structure", "houlsby")
    if structure not in ADAPTER_STRUCTURES:
        raise ValueError(f"structure must be one of {sorted(ADAPTER_STRUCTURES)}")
    init_weights = spec.get("init_weights", "houlsby")
    if init_weights not in ADAPTER_INIT_SCHEMES:
        raise ValueError(f"init_weights must be one of {sorted(ADAPTER_INIT_SCHEMES)}")
    config_class = {
        "houlsby": adapters.DoubleSeqBnConfig,
        "pfeiffer": adapters.SeqBnConfig,
        "parallel": adapters.ParBnConfig,
    }[structure]
    kwargs: dict[str, Any] = {
        "reduction_factor": spec.get("reduction_factor", 16),
        "non_linearity": spec.get("non_linearity", "relu"),
        "dropout": spec.get("dropout", 0.0),
        "init_weights": init_weights,
    }
    if spec.get("init_weights_seed") is not None:
        kwargs["init_weights_seed"] = int(spec["init_weights_seed"])
    if spec.get("leave_out"):
        kwargs["leave_out"] = [int(layer) for layer in spec["leave_out"]]
    if structure == "parallel" and spec.get("scaling") is not None:
        kwargs["scaling"] = spec["scaling"]
    return config_class(**kwargs)


def adapters_per_layer(structure: str) -> int:
    return 2 if structure in {"houlsby", "parallel"} else 1


def expected_parameter_count(
    structure: str,
    hidden_size: int,
    layer_count: int,
    reduction_factor: int,
    leave_out: list[int] | None = None,
) -> dict[str, int]:
    """Closed-form count for a bias-carrying bottleneck adapter."""
    bottleneck_dim = max(1, hidden_size // int(reduction_factor))
    per_adapter = 2 * hidden_size * bottleneck_dim + hidden_size + bottleneck_dim
    skipped = len(set(leave_out or []))
    selected_layers = layer_count - skipped
    per_layer = adapters_per_layer(structure)
    return {
        "hidden_size": hidden_size,
        "bottleneck_dim": bottleneck_dim,
        "selected_layers": selected_layers,
        "adapters_per_layer": per_layer,
        "parameters_per_adapter": per_adapter,
        "adapter_parameters": selected_layers * per_layer * per_adapter,
    }


def attach_adapter(model, name: str, adapter_config):
    """Initialise the model for adapters, add and activate a trainable adapter."""
    adapters = import_adapters()
    adapters.init(model)
    model.add_adapter(name, config=adapter_config)
    model.train_adapter(name)
    patch_llama_cache_compat(model)
    return model


def patch_llama_cache_compat(model) -> int:
    """Make the adapter-wrapped Llama layers honour the Transformers 5.x KV cache.

    `adapters 1.3.0` rewrites `LlamaDecoderLayer.forward` with the Transformers 4.57
    signature (`past_key_value`, singular).  Transformers 5.22 calls the layer with
    `past_key_values` (plural), so the cache object lands in `**kwargs` and is silently
    dropped: teacher forcing still works, but incremental decoding degenerates into a
    single repeated token.

    The patch restores the native `LlamaAttention` class (the adapter wrapper around it
    only adds parallel-composition tensor juggling, which this project does not use) and
    rebinds the decoder layer forward to the 5.22 signature while keeping the two adapter
    calls (`attention_adapters`, `output_adapters`) in their original Houlsby positions.
    """
    import types

    from transformers.models.llama.modeling_llama import LlamaAttention

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = self.attention_adapters(hidden_states, residual, None)
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.output_adapters(hidden_states, residual, None)
        return hidden_states

    patched = 0
    for layer in model.model.layers:
        layer.self_attn.__class__ = LlamaAttention
        layer.forward = types.MethodType(forward, layer)
        patched += 1
    model._llama_cache_patch = {
        "patched_layers": patched,
        "reason": "adapters 1.3.0 uses the Transformers 4.57 past_key_value signature",
    }
    return patched


def adapter_parameter_report(model, base_parameters: int, spec: dict[str, Any]) -> dict[str, Any]:
    """Measured trainable parameters plus the closed-form expectation."""
    import torch

    trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    adapter_parameters = sum(
        parameter.numel() for name, parameter in trainable if "adapters." in name
    )
    other_trainable = sum(
        parameter.numel() for name, parameter in trainable if "adapters." not in name
    )
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    expected = expected_parameter_count(
        spec.get("structure", "houlsby"),
        int(model.config.hidden_size),
        len(model.model.layers),
        int(spec.get("reduction_factor", 16)),
        spec.get("leave_out"),
    )
    return {
        "base_parameters": base_parameters,
        "total_parameters": total_parameters,
        "added_parameters": total_parameters - base_parameters,
        "trainable_parameters": adapter_parameters + other_trainable,
        "adapter_parameters": adapter_parameters,
        "other_trainable_parameters": other_trainable,
        "frozen_parameters": total_parameters - adapter_parameters - other_trainable,
        "trainable_parameter_percent": 100
        * (adapter_parameters + other_trainable)
        / total_parameters,
        "trainable_parameter_bytes": sum(
            parameter.numel() * parameter.element_size() for _, parameter in trainable
        ),
        "trainable_tensor_count": len(trainable),
        "trainable_parameter_names_sample": [name for name, _ in trainable][:24],
        "expected": expected,
        "matches_expected": expected["adapter_parameters"] == adapter_parameters,
        "parameter_dtypes": {
            str(dtype): sum(1 for _, parameter in trainable if parameter.dtype == dtype)
            for dtype in {parameter.dtype for _, parameter in trainable}
        },
        "torch": torch.__version__,
    }


def activation_check(model, input_ids) -> dict[str, Any]:
    """Confirm the adapter is active and that disabling it restores the base model."""
    import torch

    model.eval()
    with torch.inference_mode():
        active = model(input_ids).logits.float().clone()
    active_adapters = model.active_adapters
    model.set_active_adapters(None)
    with torch.inference_mode():
        disabled = model(input_ids).logits.float().clone()
    model.set_active_adapters(active_adapters)
    with torch.inference_mode():
        reenabled = model(input_ids).logits.float().clone()
    return {
        "active_adapters": str(active_adapters),
        "max_abs_active_vs_disabled": float((active - disabled).abs().max()),
        "max_abs_reenabled_vs_active": float((reenabled - active).abs().max()),
        "adapter_changes_output": bool((active - disabled).abs().max() > 0),
        "toggle_is_exact": bool((reenabled - active).abs().max() == 0),
    }


def save_task_adapter(model, directory: Path, name: str) -> dict[str, Any]:
    """Save only the adapter weights and config (the untrained head is dropped)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_adapter(str(directory), name, use_safetensors=True)
    removed = []
    for file_name in ("model_head.safetensors", "head_config.json"):
        path = directory / file_name
        if path.exists():
            path.unlink()
            removed.append(file_name)
    files = sorted(item.name for item in directory.iterdir())
    return {"files": files, "removed_files": removed}


def load_task_adapter(model, directory: Path, load_as: str | None = None) -> str:
    """Inject and activate a saved adapter on a freshly loaded base model."""
    directory = Path(directory)
    if not (directory / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing adapter_config.json in {directory}")
    if not (directory / "adapter.safetensors").exists():
        raise FileNotFoundError(f"Missing adapter.safetensors in {directory}")
    adapters = import_adapters()
    adapters.init(model)
    name = model.load_adapter(
        str(directory), load_as=load_as, with_head=False, use_safetensors=True
    )
    model.set_active_adapters(name)
    patch_llama_cache_compat(model)
    return name


def read_adapter_config(directory: Path) -> dict[str, Any]:
    return json.loads((Path(directory) / "adapter_config.json").read_text(encoding="utf-8"))
