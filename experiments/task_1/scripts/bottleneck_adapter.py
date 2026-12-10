#!/usr/bin/env python
"""Bottleneck (Houlsby / Pfeiffer) adapters implemented with plain PyTorch.

No third-party adapter library is used: `adapters 1.3.0` pins Transformers 4.57 while
this environment runs Transformers 5.22.1, and its Llama wrappers silently drop the
Transformers 5.x `past_key_values` cache.  The modules below are injected directly into
`LlamaDecoderLayer` with forward hooks so that incremental decoding stays intact.

Insertion follows the Houlsby position: the adapter is applied to the output of a
sub-layer *before* the sub-layer residual is added back, i.e.

    y = x + Adapter(F(x)),   Adapter(h) = h + W_up sigma(W_down h + b_down) + b_up

For the pre-LN Llama decoder this means the adapter consumes the output of `self_attn`
and of `mlp`.  Houlsby (`structure="houlsby"`) inserts one module after each sub-layer;
Pfeiffer (`structure="pfeiffer"`) inserts a single module after the FFN sub-layer.

Adapters are attached as extra sub-modules of the decoder layer (not as wrappers that
rename base parameters), so the base `state_dict` remains untouched.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn

ADAPTER_FORMAT = "bottleneck-adapter-pytorch-v1"
STRUCTURES = {
    "houlsby": ("attn", "mlp"),
    "pfeiffer": ("mlp",),
}
NON_LINEARITIES = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}


@dataclass
class BottleneckAdapterConfig:
    """Configuration of the bottleneck adapter modules."""

    structure: str = "houlsby"
    reduction_factor: int = 16
    bottleneck_dim: int | None = None
    non_linearity: str = "relu"
    dropout: float = 0.0
    use_bias: bool = True
    init_std: float = 1e-3
    train_layer_norm: bool = True
    layers: list[int] | None = None
    base_model_name_or_path: str | None = None

    def validate(self) -> None:
        if self.structure not in STRUCTURES:
            raise ValueError(f"structure must be one of {sorted(STRUCTURES)}")
        if self.non_linearity not in NON_LINEARITIES:
            raise ValueError(f"non_linearity must be one of {sorted(NON_LINEARITIES)}")
        if self.bottleneck_dim is None and int(self.reduction_factor) <= 0:
            raise ValueError("reduction_factor must be positive")
        if self.bottleneck_dim is not None and int(self.bottleneck_dim) <= 0:
            raise ValueError("bottleneck_dim must be positive")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if float(self.init_std) < 0.0:
            raise ValueError("init_std must not be negative")

    def resolve_bottleneck_dim(self, hidden_size: int) -> int:
        if self.bottleneck_dim is not None:
            return int(self.bottleneck_dim)
        return max(1, hidden_size // int(self.reduction_factor))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["format"] = ADAPTER_FORMAT
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BottleneckAdapterConfig":
        if payload.get("format", ADAPTER_FORMAT) != ADAPTER_FORMAT:
            raise ValueError(f"Unsupported adapter format: {payload.get('format')}")
        known = {key: payload[key] for key in cls.__dataclass_fields__ if key in payload}
        config = cls(**known)
        config.validate()
        return config


class BottleneckAdapter(nn.Module):
    """h -> h + W_up sigma(W_down h + b_down) + b_up, near-identity at initialization."""

    def __init__(
        self,
        hidden_size: int,
        bottleneck_dim: int,
        non_linearity: str = "relu",
        dropout: float = 0.0,
        use_bias: bool = True,
        init_std: float = 1e-3,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck_dim = int(bottleneck_dim)
        self.down_proj = nn.Linear(
            self.hidden_size,
            self.bottleneck_dim,
            bias=use_bias,
            dtype=dtype,
            device=device,
        )
        self.up_proj = nn.Linear(
            self.bottleneck_dim,
            self.hidden_size,
            bias=use_bias,
            dtype=dtype,
            device=device,
        )
        self.activation = NON_LINEARITIES[non_linearity]()
        self.dropout = nn.Dropout(float(dropout))
        self.reset_parameters(init_std)

    def reset_parameters(self, init_std: float) -> None:
        """Small random down projection, exactly zero up projection and biases.

        The module is therefore an exact identity at step 0 (the strongest form of the
        near-identity initialization).  As with `B = 0` in LoRA, the down-projection
        gradient is zero on the first step and becomes non-zero once `up_proj` moves.
        """
        with torch.no_grad():
            if init_std > 0:
                self.down_proj.weight.normal_(mean=0.0, std=float(init_std))
            else:
                self.down_proj.weight.zero_()
            if self.down_proj.bias is not None:
                self.down_proj.bias.zero_()
            self.up_proj.weight.zero_()
            if self.up_proj.bias is not None:
                self.up_proj.bias.zero_()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        projected = self.down_proj(hidden_states)
        activated = self.dropout(self.activation(projected))
        return hidden_states + self.up_proj(activated)

    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}, bottleneck_dim={self.bottleneck_dim}"


class _AdapterHook:
    """Forward hook passing a sub-layer output through an adapter."""

    def __init__(self, adapter: BottleneckAdapter) -> None:
        self.adapter = adapter

    def __call__(self, module, args, output):  # noqa: D401 - torch hook signature
        if isinstance(output, tuple):
            return (self.adapter(output[0]),) + tuple(output[1:])
        return self.adapter(output)


def _decoder_layers(model) -> list[nn.Module]:
    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is None:
        raise ValueError("Could not locate decoder layers on the model")
    return list(layers)


def inject_adapters(model, config: BottleneckAdapterConfig) -> list[str]:
    """Attach adapter modules to decoder layers and return insertion names."""
    config.validate()
    if any(name.startswith("adapter_") for name, _ in model.named_parameters()):
        raise ValueError("The model already contains adapters")
    layers = _decoder_layers(model)
    hidden_size = int(model.config.hidden_size)
    bottleneck_dim = config.resolve_bottleneck_dim(hidden_size)
    reference = next(model.parameters())
    dtype = reference.dtype
    device = reference.device
    selected = (
        set(range(len(layers)))
        if config.layers is None
        else {int(index) for index in config.layers}
    )
    unknown = {index for index in selected if not 0 <= index < len(layers)}
    if unknown:
        raise ValueError(f"layer indices out of range: {sorted(unknown)}")

    inserted: list[str] = []
    for index, layer in enumerate(layers):
        if index not in selected:
            continue
        for position in STRUCTURES[config.structure]:
            sublayer = layer.self_attn if position == "attn" else layer.mlp
            adapter = BottleneckAdapter(
                hidden_size=hidden_size,
                bottleneck_dim=bottleneck_dim,
                non_linearity=config.non_linearity,
                dropout=config.dropout,
                use_bias=config.use_bias,
                init_std=config.init_std,
                dtype=dtype,
                device=device,
            )
            attribute = f"adapter_{position}"
            setattr(layer, attribute, adapter)
            handle = sublayer.register_forward_hook(_AdapterHook(adapter))
            if not hasattr(layer, "_adapter_hook_handles"):
                layer._adapter_hook_handles = []
            layer._adapter_hook_handles.append(handle)
            inserted.append(f"model.layers.{index}.{attribute}")
    if not inserted:
        raise ValueError("No adapter was inserted")
    model._adapter_config = config
    return inserted


def freeze_base_model(model, config: BottleneckAdapterConfig) -> None:
    """Freeze the base; unfreeze adapters and optionally the RMSNorms."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    for name, parameter in model.named_parameters():
        if ".adapter_" in name:
            parameter.requires_grad = True
        elif config.train_layer_norm and (
            name.endswith("input_layernorm.weight")
            or name.endswith("post_attention_layernorm.weight")
            or name == "model.norm.weight"
        ):
            parameter.requires_grad = True


def is_adapter_parameter(name: str) -> bool:
    return ".adapter_" in name


def adapter_state_dict(model) -> dict[str, torch.Tensor]:
    """State dict of every trainable parameter (adapters plus trained norms)."""
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def load_adapter_state_dict(model, state_dict: dict[str, torch.Tensor]) -> list[str]:
    """Load adapter tensors into an already injected model."""
    own = dict(model.named_parameters())
    missing = [name for name in state_dict if name not in own]
    if missing:
        raise KeyError(f"Adapter tensors are not present in the model: {missing[:5]}")
    with torch.no_grad():
        for name, tensor in state_dict.items():
            target = own[name]
            if tuple(target.shape) != tuple(tensor.shape):
                raise ValueError(
                    f"Shape mismatch for {name}: {tuple(target.shape)} vs {tuple(tensor.shape)}"
                )
            target.copy_(tensor.to(device=target.device, dtype=target.dtype))
    return sorted(state_dict)


def expected_parameter_counts(
    config: BottleneckAdapterConfig,
    hidden_size: int,
    layer_count: int,
    norm_parameter_count: int,
) -> dict[str, int]:
    """Closed-form parameter counts for independent verification."""
    bottleneck_dim = config.resolve_bottleneck_dim(hidden_size)
    per_adapter = 2 * hidden_size * bottleneck_dim
    if config.use_bias:
        per_adapter += hidden_size + bottleneck_dim
    selected_layers = (
        layer_count if config.layers is None else len(set(int(i) for i in config.layers))
    )
    per_layer = len(STRUCTURES[config.structure])
    adapter_parameters = selected_layers * per_layer * per_adapter
    norm_parameters = norm_parameter_count if config.train_layer_norm else 0
    return {
        "hidden_size": hidden_size,
        "bottleneck_dim": bottleneck_dim,
        "selected_layers": selected_layers,
        "adapters_per_layer": per_layer,
        "parameters_per_adapter": per_adapter,
        "adapter_parameters": adapter_parameters,
        "norm_parameters": norm_parameters,
        "total_trainable_parameters": adapter_parameters + norm_parameters,
    }


def parameter_statistics(model, base_parameters: int) -> dict[str, Any]:
    """Measured parameter statistics plus the closed-form expectation."""
    config: BottleneckAdapterConfig | None = getattr(model, "_adapter_config", None)
    trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    adapter_parameters = sum(
        parameter.numel() for name, parameter in trainable if is_adapter_parameter(name)
    )
    norm_parameters = sum(
        parameter.numel()
        for name, parameter in trainable
        if not is_adapter_parameter(name)
    )
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    statistics = {
        "base_parameters": base_parameters,
        "total_parameters": total_parameters,
        "added_parameters": total_parameters - base_parameters,
        "trainable_parameters": adapter_parameters + norm_parameters,
        "adapter_parameters": adapter_parameters,
        "trained_norm_parameters": norm_parameters,
        "frozen_parameters": total_parameters - adapter_parameters - norm_parameters,
        "trainable_parameter_percent": 100
        * (adapter_parameters + norm_parameters)
        / total_parameters,
        "trainable_parameter_bytes": sum(
            parameter.numel() * parameter.element_size() for _, parameter in trainable
        ),
        "trainable_tensor_count": len(trainable),
        "adapter_module_count": sum(
            1 for name, _ in model.named_modules() if ".adapter_" in name
        ),
        "trainable_parameter_names_sample": [name for name, _ in trainable][:24],
    }
    if config is not None:
        statistics["expected"] = expected_parameter_counts(
            config,
            int(model.config.hidden_size),
            len(_decoder_layers(model)),
            norm_parameters,
        )
        statistics["matches_expected"] = (
            statistics["expected"]["total_trainable_parameters"]
            == statistics["trainable_parameters"]
        )
        statistics["adapter_config"] = config.to_dict()
    return statistics


def save_adapter(model, directory: Path) -> dict[str, Any]:
    """Persist the adapter configuration and trainable tensors."""
    from safetensors.torch import save_file

    config: BottleneckAdapterConfig | None = getattr(model, "_adapter_config", None)
    if config is None:
        raise ValueError("The model has no injected adapters")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensors = adapter_state_dict(model)
    save_file(tensors, str(directory / "adapter_model.safetensors"))
    (directory / "adapter_config.json").write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "tensor_count": len(tensors),
        "element_count": sum(int(tensor.numel()) for tensor in tensors.values()),
    }


def load_adapter(model, directory: Path) -> tuple[BottleneckAdapterConfig, list[str]]:
    """Inject adapters described by `adapter_config.json` and load their weights."""
    from safetensors.torch import load_file

    directory = Path(directory)
    config_path = directory / "adapter_config.json"
    weights_path = directory / "adapter_model.safetensors"
    if not config_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Adapter config or weights missing in {directory}")
    config = BottleneckAdapterConfig.from_dict(
        json.loads(config_path.read_text(encoding="utf-8"))
    )
    inject_adapters(model, config)
    freeze_base_model(model, config)
    loaded = load_adapter_state_dict(model, load_file(str(weights_path), device="cpu"))
    return config, loaded


def iter_adapter_modules(model) -> Iterable[tuple[str, BottleneckAdapter]]:
    for name, module in model.named_modules():
        if isinstance(module, BottleneckAdapter):
            yield name, module


def adapter_identity_check(model) -> dict[str, Any]:
    """Verify that a freshly initialized adapter is an exact identity."""
    worst = 0.0
    checked = 0
    for _, module in iter_adapter_modules(model):
        with torch.no_grad():
            weight = module.down_proj.weight
            probe = torch.randn(
                4, module.hidden_size, dtype=weight.dtype, device=weight.device
            )
            output = module(probe)
            worst = max(worst, float((output - probe).abs().max()))
            checked += 1
    return {
        "modules_checked": checked,
        "max_abs_deviation_from_identity": worst,
        "is_exact_identity": worst == 0.0,
    }


def activation_check(model, input_ids) -> dict[str, Any]:
    """Confirm adapters change the output and that removing them restores the base."""
    handles = []
    for layer in _decoder_layers(model):
        for handle in getattr(layer, "_adapter_hook_handles", []):
            handles.append(handle)
            handle.remove()
    model.eval()
    with torch.inference_mode():
        without = model(input_ids).logits.float().clone()
    for layer in _decoder_layers(model):
        layer._adapter_hook_handles = []
        for position in STRUCTURES[getattr(model, "_adapter_config").structure]:
            sublayer = layer.self_attn if position == "attn" else layer.mlp
            adapter = getattr(layer, f"adapter_{position}", None)
            if adapter is not None:
                layer._adapter_hook_handles.append(
                    sublayer.register_forward_hook(_AdapterHook(adapter))
                )
    with torch.inference_mode():
        with_adapter = model(input_ids).logits.float().clone()
    return {
        "max_abs_with_vs_without": float((with_adapter - without).abs().max()),
        "adapters_change_output": bool((with_adapter - without).abs().max() > 0),
    }


def adapter_activation_check(model) -> dict[str, Any]:
    """Confirm the up projections moved away from zero after training."""
    up_norms = [
        float(module.up_proj.weight.detach().float().norm())
        for _, module in iter_adapter_modules(model)
    ]
    down_norms = [
        float(module.down_proj.weight.detach().float().norm())
        for _, module in iter_adapter_modules(model)
    ]
    return {
        "module_count": len(up_norms),
        "up_proj_norm_min": min(up_norms) if up_norms else 0.0,
        "up_proj_norm_max": max(up_norms) if up_norms else 0.0,
        "down_proj_norm_min": min(down_norms) if down_norms else 0.0,
        "down_proj_norm_max": max(down_norms) if down_norms else 0.0,
        "all_up_proj_nonzero": all(value > 0.0 for value in up_norms),
    }
