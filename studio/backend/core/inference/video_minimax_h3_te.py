# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen3-VL conditioner (50 of 64 layers, no lm_head/norm, ConvRot INT8); lossless as H3 reads
hidden_states[50]; 51st pass-through slot avoids post-norm and keeps
len(layers)==config.num_hidden_layers (diffusers guard); inert unless configured; bad artifacts
fall back to released bf16 encoder."""

from __future__ import annotations

import contextlib
import functools
from functools import lru_cache
from typing import Any, Optional

# ConvRot primitives shared with the denoiser's hosted INT8 checkpoint; re-exported here.
from .diffusion_batched import HostMemoryLoadError, host_memory_load_error, is_host_memory_error
from .diffusion_convrot import (  # noqa: F401  (re-export: callers and tests name them here)
    build_convrot_hadamard,
    rotate_convrot_activation,
)
from .diffusion_compiling import is_compiling as _thread_compiling
from .diffusion_load_stop import raise_if_load_stopped

# Not H3_COMPONENT_REPO: the VAEs moved to the GGUF mirror, the conditioner did not.
H3_TE_QUANT_REPO = "unsloth/MiniMax-H3-FP8"
H3_TE_INT8 = "int8"
# Hosted Q4_K_M GGUF: 18.2 GB vs 27.2, but 5.8% hidden_states[50] error vs bf16 against int8's 1.6%.
H3_TE_Q4_K_M = "q4_k_m"
H3_TE_QUANT_FILES: dict[str, str] = {
    # From MiniMaxAI text_encoder/ via quantize_convrot_int8_weight; reads official path only.
    H3_TE_INT8: "text_encoders/official/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    H3_TE_Q4_K_M: "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
}
H3_TE_QUANT_SOURCES: dict[str, str] = {
    H3_TE_INT8: H3_TE_QUANT_REPO,
    H3_TE_Q4_K_M: "unsloth/MiniMax-H3-GGUF",
}
# Never a request value: an explicit "nvfp4" keeps meaning the W4A4 runtime cast (refused for H3).
H3_TE_AUTO_ONLY_SCHEMES = frozenset({H3_TE_Q4_K_M})

# Default int8: 27 GB over 50 layers vs 66.7 GB dense 64-layer; transformers has no early exit.
# Not an INT8 GEMM: ConvRot dequantizes then F.linear; the win is bytes moved, not math.
H3_TE_QUANT_DEFAULT = H3_TE_INT8

H3_TE_QUANT_RESIDENT_GB: dict[str, float] = {
    H3_TE_INT8: 27.2,
    H3_TE_Q4_K_M: 18.3,
}

H3_TE_QUANT_AUTO_ENV = "UNSLOTH_H3_TE_QUANT_AUTO"
# Conditioner + denoiser + VAEs + headroom; below it int8 is re-read every prompt (L4: 47-53 s vs 19.7 s).
H3_TE_INT8_HOST_SET_GB = 27.2 + 20.3 + 11.1 + 5.9
H3_TE_LOW_RAM_SCHEME = H3_TE_Q4_K_M
# Off until the q4_k_m accuracy trade (LPIPS 0.08-0.30 vs int8) is accepted.
H3_TE_LOW_RAM_AUTO = False


# Must equal MiniMaxH3ModularPipeline.text_encoder_layer.
H3_TE_READ_LAYER = 50

# Validated per tensor at load so a re-upload with another group is refused, not decoded to noise.
H3_TE_CONVROT_GROUP = 256

# Any other comfy_quant format is unverified and refused.
_H3_TE_EXPECTED_QUANT = {"format": "int8_tensorwise", "convrot": True}

# Tensor-name suffixes that make up one quantized linear in the hosted layout.
_SCALE_SUFFIX = ".weight_scale"
_QUANT_SUFFIX = ".comfy_quant"


def h3_te_quant_scheme(mode: Optional[str]) -> Optional[str]:
    """Pure and non-raising; the request was validated at the route, unknown schemes give None."""
    if mode is None:
        return None
    normalized = str(mode).strip().lower().replace("-", "_")
    return normalized if normalized in H3_TE_QUANT_FILES else None


def h3_te_auto_scheme(
    *, host_capacity_gb: Optional[float] = None, denoiser_gb: Optional[float] = None
) -> str:
    """Scheme for an unset request. Uses total (cgroup-capped) RAM, not free RAM, so plan, staging and assembly agree."""
    import os

    forced = h3_te_quant_scheme(os.environ.get(H3_TE_QUANT_AUTO_ENV))
    if forced is not None:
        return forced
    if not H3_TE_LOW_RAM_AUTO:
        return H3_TE_INT8
    try:
        if host_capacity_gb is None:
            from utils.host_memory import host_ram_capacity_mib

            mib = host_ram_capacity_mib()
            if mib is None:
                return H3_TE_INT8
            host_capacity_gb = mib * (1 << 20) / 1e9
        need = H3_TE_INT8_HOST_SET_GB
        if denoiser_gb is not None:
            need = need - 20.3 + float(denoiser_gb)
        if float(host_capacity_gb) >= need:
            return H3_TE_INT8
        # Without gguf the 4-bit load falls back to the 66.7 GB dense encoder.
        import importlib.util

        if H3_TE_LOW_RAM_SCHEME == H3_TE_Q4_K_M and importlib.util.find_spec("gguf") is None:
            return H3_TE_INT8
        return H3_TE_LOW_RAM_SCHEME
    except Exception:  # noqa: BLE001 -- no reading, no change
        return H3_TE_INT8


def h3_te_file_stream_supported(scheme: Optional[str]) -> bool:
    """Whether ``scheme``'s hosted conditioner can be read from its file one layer at a time."""
    return h3_te_quant_scheme(scheme) == H3_TE_INT8


def h3_te_quant_filename(scheme: Optional[str]) -> Optional[str]:
    """The hosted checkpoint's path inside ``H3_TE_QUANT_REPO`` for ``scheme``, or None."""
    return H3_TE_QUANT_FILES.get(scheme or "")


def h3_te_quant_source(scheme: Optional[str]) -> str:
    """Unsloth repo for ``scheme``; never a third-party repack, even one an older install cached."""
    return H3_TE_QUANT_SOURCES.get(h3_te_quant_scheme(scheme) or "", H3_TE_QUANT_REPO)


def h3_te_resident_gb(scheme: Optional[str], *, bf16_gb: float) -> float:
    """Resident decimal GB of the conditioner this pick loads: the hosted quantized size when one
    exists for ``scheme``, else the released bfloat16 ``bf16_gb``."""
    resolved = h3_te_quant_scheme(scheme)
    return H3_TE_QUANT_RESIDENT_GB[resolved] if resolved else bf16_gb


# H is a normalized regular Hadamard (H @ H == I); dequantizing without the rotation gives noise.
@lru_cache(maxsize = None)
def _int8_convrot_linear_class() -> Any:
    """Built lazily so importing the module never imports torch, and once: a fresh class on a second load would retrace every compiled block."""
    import torch
    from torch import nn

    class Int8ConvRotLinear(nn.Module):
        """A Linear whose weight stays INT8 in the rotated basis for its whole residency.

        The parameter names are the hosted checkpoint's own (``weight``, ``weight_scale``, ``bias``)
        so the remapped state dict loads straight in under ``strict=True``.

        The forward keeps the weight quantized and dequantizes a bfloat16 view per call (at most
        262 MB, for the 25600x5120 MLP projections) rather than holding one. That is deliberate:
        the whole point of this path is that the encoder's RESIDENT footprint is 27 GB, and a
        cached dense view would put the 51 GB back. The per-output-channel scale is applied to the
        OUTPUT, not the weight, because it factors straight out of the matmul --
        ``sum_i x_i q_oi s_o == s_o * sum_i x_i q_oi`` -- which keeps it exact in float32 over a
        tiny tensor instead of approximate in bfloat16 over a huge one. INT8 values are integers
        below 256, so the ``.to(compute dtype)`` is exact in bfloat16.

        Weight-only (not W8A8): less error, and the conditioner runs once per generation.
        """

        def __init__(
            self, in_features: int, out_features: int, bias: bool, group_size: int
        ) -> None:
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.group_size = group_size
            self.register_buffer(
                "weight",
                torch.empty(out_features, in_features, dtype = torch.int8, device = "meta"),
                persistent = True,
            )
            self.register_buffer(
                "weight_scale",
                torch.empty(out_features, 1, dtype = torch.float32, device = "meta"),
                persistent = True,
            )
            if bias:
                self.register_buffer(
                    "bias",
                    torch.empty(out_features, dtype = torch.bfloat16, device = "meta"),
                    persistent = True,
                )
            else:
                self.bias = None
            # float16: scale the weight before the matmul; the unscaled int8 sum overflows 65504.
            self.scale_weight_first = False

        def forward(self, x: Any) -> Any:  # noqa: D102
            h = build_convrot_hadamard(self.group_size, device = x.device, dtype = x.dtype)
            rotated = rotate_convrot_activation(x, h, self.group_size)
            if getattr(self, "scale_weight_first", False):
                if (
                    not _thread_compiling()
                    and not torch.is_grad_enabled()
                    and x.dtype == torch.float16
                    and x.device.type in ("cpu", "cuda")
                    and self.weight.device == self.weight_scale.device == x.device
                    and self.weight.dtype == torch.int8
                    and self.weight_scale.dtype == torch.float32
                    and self.weight_scale.shape == (self.out_features, 1)
                ):
                    from .diffusion_fp8_dequant import dequant_rows, fused_dequant_enabled

                    # Same bits as the expression below (fp32 multiply, one half rounding), without two full fp32
                    # weight copies: the fused kernel writes half directly, else bounded fp32 row chunks.
                    weight = dequant_rows(
                        self.weight,
                        self.weight_scale,
                        x.dtype,
                        torch.Tensor.float,
                        triton_ok = fused_dequant_enabled(),
                    )
                else:
                    weight = (self.weight.to(torch.float32) * self.weight_scale).to(x.dtype)
                out = torch.nn.functional.linear(rotated, weight)
                if self.bias is not None:
                    out = out + self.bias.to(out.dtype)
                return out
            out = torch.nn.functional.linear(rotated, self.weight.to(x.dtype))
            out = out * self.weight_scale.reshape(1, -1).to(dtype = out.dtype, device = out.device)
            if self.bias is not None:
                out = out + self.bias.to(out.dtype)
            return out

        def extra_repr(self) -> str:  # noqa: D102
            return (
                f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, int8_convrot(group={self.group_size})"
            )

    return Int8ConvRotLinear


def scale_int8_weights_first(encoder: Any, dtype: Any) -> int:
    """The int8 module's float16 contract (``scale_weight_first``): the per-row scale goes on the weight before the
    matmul, since the unscaled int8 sum over 5120 / 25600 inputs overflows 65504 and the whole conditioning reads
    inf / NaN on an fp16 card (sm75). The shared int8 TE loader sets the same flag. Returns the modules set."""
    import torch

    if dtype is not torch.float16:
        return 0
    cls = _int8_convrot_linear_class()
    count = 0
    for module in encoder.modules():
        if isinstance(module, cls):
            module.scale_weight_first = True
            count += 1
    return count


def _terminator_layer_class() -> Any:
    """The 51st decoder slot: passes its input through untouched. See the module docstring."""
    from torch import nn

    class H3TextEncoderTerminatorLayer(nn.Module):
        """Zero-parameter stand-in for decoder layer 50 (0-based).

        MiniMax-H3 reads ``hidden_states[50]``, the input to this slot, so nothing this returns is
        ever consumed -- it exists only so the final ``norm`` lands on an entry no one reads and
        ``hidden_states[50]`` stays the raw post-layer-50 state. Holding real weights here would
        cost ~0.5 GB and change nothing."""

        def forward(self, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: D102
            return hidden_states

    return H3TextEncoderTerminatorLayer


# Checkpoint keys the read-layer conditioner has no module for: decoder layers 50+, the final norm, the head.
_H3_TE_UNREAD_KEYS = (
    r"^model\.language_model\.layers\.(?:5\d|[6-9]\d|[1-9]\d{2,})\.",
    r"^model\.language_model\.norm\.",
    r"^lm_head\.",
)
assert H3_TE_READ_LAYER == 50, "_H3_TE_UNREAD_KEYS spells out layers >= 50"


def h3_trim_read_layers_(encoder: Any) -> Any:
    """Gives a built Qwen3-VL conditioner the hosted int8 layout in place: ``H3_TE_READ_LAYER`` real decoder layers,
    a pass-through 51st slot, no final norm, no head. ``hidden_states[50]`` is unchanged: the dropped layers run after
    it and the norm only ever followed the read layer. Raises when the stack is not deeper than the read layer."""
    import torch

    config = getattr(encoder.config, "text_config", encoder.config)
    language_model = encoder.model.language_model
    layers = int(config.num_hidden_layers)
    if layers <= H3_TE_READ_LAYER:
        raise ValueError(
            f"the text_encoder has {layers} layers; MiniMax-H3 reads "
            f"hidden_states[{H3_TE_READ_LAYER}] and needs more than that"
        )
    del language_model.layers[H3_TE_READ_LAYER:]
    language_model.layers.append(_terminator_layer_class()())
    config.num_hidden_layers = H3_TE_READ_LAYER + 1
    language_model.norm = torch.nn.Identity()
    encoder.lm_head = torch.nn.Identity()
    return encoder


@lru_cache(maxsize = 1)
def h3_read_layers_text_encoder_class() -> Any:
    """``Qwen3VLForConditionalGeneration`` that trims itself to the read layers as it is built, so
    ``from_pretrained`` never reads or allocates decoder layers 50-63, the final norm or the head (about 15 GB of the
    66.7 GB bf16 release). Same state dict names, same ``hidden_states[50]``, bit for bit."""
    import transformers

    base = transformers.Qwen3VLForConditionalGeneration

    class H3ReadLayersQwen3VLForConditionalGeneration(base):
        _keys_to_ignore_on_load_unexpected = list(
            getattr(base, "_keys_to_ignore_on_load_unexpected", None) or ()
        ) + list(_H3_TE_UNREAD_KEYS)

        def __init__(self, config: Any, *args: Any, **kwargs: Any) -> None:
            text_config = getattr(config, "text_config", config)
            layers = int(text_config.num_hidden_layers)
            if layers <= H3_TE_READ_LAYER:
                raise ValueError(
                    f"the text_encoder has {layers} layers; MiniMax-H3 reads "
                    f"hidden_states[{H3_TE_READ_LAYER}] and needs more than that"
                )
            # Build only the layers the read needs (on meta under from_pretrained), then trim the slot after them.
            text_config.num_hidden_layers = H3_TE_READ_LAYER + 1
            super().__init__(config, *args, **kwargs)
            h3_trim_read_layers_(self)

    H3ReadLayersQwen3VLForConditionalGeneration.__qualname__ = (
        H3ReadLayersQwen3VLForConditionalGeneration.__name__
    )
    return H3ReadLayersQwen3VLForConditionalGeneration


def _h3_read_layers_spec_target(pipe: Any) -> Any:
    """The modular pipeline's ``text_encoder`` spec when loading it would build the read-layer conditioner: it
    names stock ``Qwen3VLForConditionalGeneration``, the pipeline reads ``hidden_states[H3_TE_READ_LAYER]`` and no
    encoder is seeded yet. Else None."""
    try:
        import transformers

        specs = getattr(pipe, "_component_specs", None)
        candidate = specs.get("text_encoder") if isinstance(specs, dict) else None
        layer = getattr(pipe, "text_encoder_layer", H3_TE_READ_LAYER)
        if (
            candidate is not None
            and getattr(candidate, "type_hint", None)
            is transformers.Qwen3VLForConditionalGeneration
            and layer == H3_TE_READ_LAYER
            and getattr(pipe, "text_encoder", None) is None
        ):
            return candidate
    except Exception:  # noqa: BLE001 -- unknown: the stock class may load
        return None
    return None


def h3_read_layers_spec(pipe: Any) -> Any:
    """Context manager: while it is open the modular pipeline's ``text_encoder`` spec builds the read-layer
    conditioner instead of the whole Qwen3-VL. A no-op unless ``_h3_read_layers_spec_target`` accepts the spec;
    the spec's class is restored on exit."""
    import contextlib

    @contextlib.contextmanager
    def _swap():
        spec = _h3_read_layers_spec_target(pipe)
        if spec is not None:
            try:
                spec.type_hint = h3_read_layers_text_encoder_class()
            except Exception:  # noqa: BLE001 -- the stock spec loads the whole conditioner, same output
                spec = None
        try:
            yield spec is not None
        finally:
            if spec is not None:
                import transformers
                spec.type_hint = transformers.Qwen3VLForConditionalGeneration

    return _swap()


# The released conditioner's shape (unsloth/MiniMax-H3 text_encoder/config.json); sizes what the read-layer load
# never holds, so its budgets follow from the stock ones instead of being typed in.
H3_TE_RELEASE_SHAPE: dict[str, int] = {
    "num_hidden_layers": 64,
    "hidden_size": 5120,
    "intermediate_size": 25600,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
}


def h3_te_unread_bytes(shape: Optional[dict] = None, *, bytes_per_param: int = 2) -> int:
    """Bytes of decoder layers ``H3_TE_READ_LAYER``.., the final norm and the untied ``lm_head``: what the
    read-layer conditioner does not load. 15.21 GB in bf16 for the release."""
    c = shape or H3_TE_RELEASE_SHAPE
    hidden, head_dim = c["hidden_size"], c["head_dim"]
    per_layer = (
        2 * hidden * c["num_attention_heads"] * head_dim  # q, o
        + 2 * hidden * c["num_key_value_heads"] * head_dim  # k, v
        + 3 * hidden * c["intermediate_size"]  # gate, up, down
        + 2 * hidden  # input / post-attention norms
        + 2 * head_dim  # q / k norms
    )
    unread_layers = max(0, c["num_hidden_layers"] - H3_TE_READ_LAYER)
    return bytes_per_param * (unread_layers * per_layer + c["vocab_size"] * hidden + hidden)


H3_TE_UNREAD_BF16_GB = h3_te_unread_bytes() / 1e9


def h3_te_read_layers_gb(stock_bf16_gb: float) -> float:
    """The read-layer conditioner's bf16 GB, from a budget sized for the whole released one."""
    return max(0.0, float(stock_bf16_gb) - H3_TE_UNREAD_BF16_GB)


def h3_is_read_layers_encoder(module: Any) -> bool:
    """Whether ``module`` is a conditioner with the read-layer layout (the bf16 class here, or the hosted one)."""
    try:
        layers = module.model.language_model.layers
        return (
            len(layers) == H3_TE_READ_LAYER + 1
            and type(layers[H3_TE_READ_LAYER]).__name__ == "H3TextEncoderTerminatorLayer"
        )
    except Exception:  # noqa: BLE001 -- not a Qwen3-VL conditioner: price it whole
        return False


def h3_bf16_te_gb(
    stock_bf16_gb: float,
    *,
    pipe: Any = None,
    module: Any = None,
) -> float:
    """bf16 conditioner budget: the read-layer size only where that is what is (or will be) loaded -- a loaded
    read-layer module, or a pipeline whose spec ``h3_read_layers_spec`` swaps. ``stock_bf16_gb`` otherwise
    (a stock class, another spec class, or nothing known)."""
    if module is None and pipe is not None:
        module = getattr(pipe, "text_encoder", None)
    if module is not None:
        return (
            h3_te_read_layers_gb(stock_bf16_gb)
            if h3_is_read_layers_encoder(module)
            else stock_bf16_gb
        )
    if pipe is not None and _h3_read_layers_spec_target(pipe) is not None:
        return h3_te_read_layers_gb(stock_bf16_gb)
    return float(stock_bf16_gb)


# Hosted keys use ComfyUI's flattened Qwen3-VL names; transformers nests them under ``model.``.
def h3_te_remap_key(key: str) -> str:
    """A hosted checkpoint tensor name in transformers' ``Qwen3VLForConditionalGeneration`` naming."""
    if key.startswith("visual."):
        return "model." + key
    if key.startswith("model."):
        return "model.language_model." + key[len("model.") :]
    return key


def _validate_comfy_quant(blob: Any, name: str) -> None:
    """Raise unless a tensor's ``comfy_quant`` metadata is the format this loader implements."""
    import json

    meta = json.loads(blob.cpu().numpy().tobytes().decode("utf-8").rstrip("\x00"))
    for field, expected in _H3_TE_EXPECTED_QUANT.items():
        if meta.get(field) != expected:
            raise ValueError(
                f"{name}: unsupported quant metadata {field}={meta.get(field)!r} "
                f"(this loader implements {field}={expected!r})"
            )
    group = int(meta.get("convrot_groupsize", H3_TE_CONVROT_GROUP))
    if group != H3_TE_CONVROT_GROUP:
        raise ValueError(
            f"{name}: ConvRot group {group} != the {H3_TE_CONVROT_GROUP} this loader implements"
        )


def h3_host_memory_error(part: str, dense_gb: float, exc: BaseException) -> HostMemoryLoadError:
    return host_memory_load_error("MiniMax-H3", part, exc, dense_gb)


def load_h3_quantized_text_encoder(
    base: str,
    scheme: str,
    *,
    dtype: Any,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    local_base: Optional[str] = None,
    local_files_only: bool = False,
    cancel_event: Optional[Any] = None,
    logger: Any = None,
    from_file: bool = False,
) -> Optional[Any]:
    """Loads with local_files_only so a reload after eviction never re-downloads; stays on CPU since enable_auto_cpu_offload owns placement; None on any problem.
    ``from_file``: the layers stay in the file and are read for each prompt (video_minimax_h3_te_file); int8 only."""
    try:
        filename = h3_te_quant_filename(scheme)
        if filename is None:
            return None

        import torch
        import transformers
        from accelerate import init_empty_weights
        from safetensors import safe_open

        from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback

        from .video_minimax_h3_te_file import (
            H3TeFileStream,
            UnmappedSafetensors,
            h3_te_streamed_from_file,
        )

        # Resolve as the stager did, so a cached legacy copy is read, not 401ed or re-pulled (27 GB).
        source_repo = h3_te_quant_source(scheme)
        path = hf_hub_download_with_xet_fallback(
            source_repo,
            filename,
            hf_token,
            cache_dir = cache_dir,
            cancel_event = cancel_event,
            # Pinned to cache_dir alone, a moved cache folder would re-pull 27 GB.
            reuse_other_cache_root = True,
            local_files_only = local_files_only,
            gguf_header_delta = True,
        )

        from .diffusion_families import pinned_revision_kwargs

        config = transformers.AutoConfig.from_pretrained(
            local_base or base,
            **pinned_revision_kwargs(local_base or base),
            subfolder = "text_encoder",
            token = hf_token,
            cache_dir = cache_dir,
            # local_base is None offline, so the hub id is read: the flag must be forwarded.
            local_files_only = local_files_only,
        )
        text_config = getattr(config, "text_config", config)
        released_layers = int(getattr(text_config, "num_hidden_layers", 0))
        if released_layers <= H3_TE_READ_LAYER:
            # Refuse a conditioner not deeper than the read layer; nothing else enforces the pairing.
            raise ValueError(
                f"{base} text_encoder has {released_layers} layers; MiniMax-H3 reads "
                f"hidden_states[{H3_TE_READ_LAYER}] and needs more than that"
            )
        # One slot past the read layer, so the read lands on the raw state, not the post-norm one.
        text_config.num_hidden_layers = H3_TE_READ_LAYER + 1

        # Non-persistent rotary buffers must be real on CPU, else a dense 51 GB CPU rebuild.
        with init_empty_weights(include_buffers = False):
            encoder = transformers.Qwen3VLForConditionalGeneration(config)

        language_model = encoder.model.language_model
        language_model.layers[H3_TE_READ_LAYER] = _terminator_layer_class()()
        # norm only follows the read layer and the head is never called; dropping it saves 1.56 GB.
        language_model.norm = torch.nn.Identity()
        encoder.lm_head = torch.nn.Identity()

        gguf_weights: set = set()
        file_names: dict[str, str] = {}
        if filename.endswith(".gguf"):
            if from_file:
                raise ValueError(f"the {scheme} conditioner cannot be read layer by layer")
            state_dict, quantized, gguf_weights = _h3_gguf_state(encoder, path, dtype)
        else:
            int8_linear_cls = _int8_convrot_linear_class()
            with (
                UnmappedSafetensors(path)
                if from_file
                else safe_open(path, framework = "pt", device = "cpu")
            ) as handle:
                names = set(handle.keys())
                quantized = {
                    name[: -len(_SCALE_SUFFIX)] for name in names if name.endswith(_SCALE_SUFFIX)
                }
                # Swap before loading so the state dict lands on int8 buffers, not bf16 Linears.
                for prefix in sorted(quantized):
                    quant_key = prefix + _QUANT_SUFFIX
                    if quant_key not in names:
                        raise ValueError(
                            f"{prefix}: quantized weight with no {_QUANT_SUFFIX} metadata"
                        )
                    _validate_comfy_quant(handle.get_tensor(quant_key), prefix)
                    target = h3_te_remap_key(prefix)
                    parent_path, _, leaf = target.rpartition(".")
                    parent = encoder.get_submodule(parent_path)
                    existing = getattr(parent, leaf)
                    slice_ = handle.get_slice(prefix + ".weight")
                    out_features, in_features = slice_.get_shape()
                    if (existing.out_features, existing.in_features) != (out_features, in_features):
                        raise ValueError(
                            f"{target}: checkpoint shape {(out_features, in_features)} != model "
                            f"{(existing.out_features, existing.in_features)}"
                        )
                    setattr(
                        parent,
                        leaf,
                        int8_linear_cls(
                            in_features,
                            out_features,
                            bias = (prefix + ".bias") in names,
                            group_size = H3_TE_CONVROT_GROUP,
                        ),
                    )

                # INT8 payload and fp32 scales keep their dtypes; dense parts follow the compute dtype.
                state_dict = {}
                for name in names:
                    if name.endswith(_QUANT_SUFFIX):
                        continue
                    if from_file and h3_te_streamed_from_file(h3_te_remap_key(name)):
                        file_names[name] = h3_te_remap_key(name)
                        continue
                    tensor = handle.get_tensor(name)
                    if (
                        not name.endswith(_SCALE_SUFFIX)
                        and tensor.is_floating_point()
                        and dtype is not None
                    ):
                        tensor = tensor.to(dtype)
                    state_dict[h3_te_remap_key(name)] = tensor

        # strict=True does not prove quantization: a dense re-upload loads as bf16 Linear and breaks
        # the VRAM preflight, so no plain Linear may survive in the decoder stack.
        from .diffusion_weight_only_quant import is_dense_linear

        dense = [
            name
            for name, module in language_model.layers.named_modules()
            if is_dense_linear(module)
        ]
        if dense:
            raise ValueError(
                f"{len(dense)} decoder projection(s) are not quantized in this artifact, "
                f"e.g. {', '.join(sorted(dense)[:3])}; it is not the {scheme} checkpoint this "
                f"path budgets for"
            )
        # GGUF projections were swapped in whole, so only their weights may be missing (or stay in the file).
        absent = gguf_weights | set(file_names.values())
        missing, unexpected = encoder.load_state_dict(state_dict, strict = False, assign = True)
        if unexpected or set(missing) - absent:
            raise ValueError(
                f"the {scheme} checkpoint does not match the conditioner: missing "
                f"{sorted(set(missing) - absent)[:3]}, unexpected {sorted(unexpected)[:3]}"
            )
        if from_file:
            encoder._unsloth_h3_te_file = H3TeFileStream(
                encoder, path, file_names, dtype, logger = logger
            ).install()
        # A dense CPU rebuild is the 51 GB allocation this path avoids, so leftover meta is a refusal.
        stranded = _meta_tensor_names(encoder)
        if stranded:
            raise ValueError(
                f"{len(stranded)} tensor(s) still on the meta device after loading, "
                f"e.g. {', '.join(stranded[:3])}"
            )
        scale_int8_weights_first(encoder, dtype)
        encoder.eval()
        if logger is not None:
            logger.info(
                "video.h3_te_quant: loaded the hosted %s conditioner (%s, %s), "
                "%d quantized layers over %d decoder layers",
                scheme,
                source_repo,
                filename,
                len(quantized),
                H3_TE_READ_LAYER,
            )
        return encoder
    except Exception as exc:  # noqa: BLE001 -- fall back to the released bfloat16 encoder
        if (cancel_event is not None and cancel_event.is_set()) or (
            isinstance(exc, RuntimeError) and str(exc) == "Cancelled"
        ):
            raise
        if is_host_memory_error(exc):
            from .video_minimax_h3 import H3_TEXT_ENCODER_BF16_GB
            raise h3_host_memory_error("text encoder", H3_TEXT_ENCODER_BF16_GB, exc) from exc
        if logger is not None:
            logger.warning(
                "video.h3_te_quant: hosted %s conditioner unusable (%s); "
                "loading the released bfloat16 encoder instead",
                scheme,
                exc,
            )
        return None


def _model_shape(module: Any, name: str) -> Optional[tuple]:
    owner_path, _, leaf = name.rpartition(".")
    try:
        owner = module.get_submodule(owner_path) if owner_path else module
    except AttributeError:
        return None
    tensor = owner._parameters.get(leaf)
    if tensor is None:
        tensor = owner._buffers.get(leaf)
    return None if tensor is None else tuple(tensor.shape)


def _h3_gguf_state(encoder: Any, path: str, dtype: Any) -> tuple[dict, set, set]:
    """``(dense state dict, quantized layer names, swapped weight keys)``; quantized projections become ``GGUFLinear``."""
    import math

    import gguf
    import torch

    from utils.gguf_dims import read_padded_ggufs

    from .diffusion_weight_only_quant import gguf_tensor, gguf_weight_only_linear

    read_padded_ggufs()
    reader = gguf.GGUFReader(path)
    state: dict = {}
    quantized: set = set()
    swapped: set = set()
    for t in reader.tensors:
        target = h3_te_remap_key(t.name)
        tensor, qtype = gguf_tensor(t)
        if qtype is None:
            if tensor.is_floating_point() and dtype is not None:
                tensor = tensor.to(dtype)
            # GGUF caps tensors at 4-D: the 5-D patch conv is stored with its first two dims merged.
            want = _model_shape(encoder, target)
            if want is not None and tuple(tensor.shape) != want:
                if tensor.numel() != math.prod(want) or len(tensor.shape) > len(want):
                    raise ValueError(
                        f"{t.name}: shape {tuple(tensor.shape)} cannot hold the model's {want}"
                    )
                tensor = tensor.reshape(want)
            state[target] = tensor
            continue
        if not target.endswith(".weight"):
            raise ValueError(f"{t.name}: a block-quantized tensor that is not a weight")
        parent_path, _, leaf = target[: -len(".weight")].rpartition(".")
        existing = getattr(encoder.get_submodule(parent_path), leaf)
        if type(existing) is not torch.nn.Linear or existing.bias is not None:
            raise ValueError(f"{target}: a quantized weight on a {type(existing).__name__}")
        setattr(
            encoder.get_submodule(parent_path),
            leaf,
            gguf_weight_only_linear(
                tensor,
                qtype,
                in_features = existing.in_features,
                out_features = existing.out_features,
                compute_dtype = dtype or torch.bfloat16,
            ),
        )
        quantized.add(target[: -len(".weight")])
        swapped.add(target)
    return state, quantized, swapped


def _meta_tensor_names(module: Any) -> list[str]:
    """Names of every parameter and buffer still on the meta device."""
    from itertools import chain
    return [
        name
        for name, tensor in chain(module.named_parameters(), module.named_buffers())
        if getattr(tensor, "is_meta", False)
    ]


# Group offloading pages the int8 conditioner in leaf by leaf instead of moving 27 GB whole.
H3_TE_STREAM_ENV = "UNSLOTH_H3_TE_STREAM"
# Encode footprint: the 1.56 GB embedding table + the prefetched leaf + activations (B200, 12 / 16 / 24 GB caps).
H3_TE_STREAMED_GB = 3.0
# Power-of-two arenas: torch's pinned allocator rounds each allocation up (13% extra pinned one by one).
_PIN_ARENA_BYTES = 1 << 31
_PIN_ALIGN = 512
# Arena fills (copies plus zeroed tails) run on a pool, so they are parallel from any calling thread.
_PIN_COPY_THREADS = 8
_PIN_ZERO_CHUNK = 64 << 20


def h3_te_stream_enabled() -> bool:
    """``UNSLOTH_H3_TE_STREAM=0`` keeps the conditioner in the CPU-offload rotation."""
    import os
    return str(os.environ.get(H3_TE_STREAM_ENV, "")).strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def h3_te_pin_allowed(
    payload_bytes: int = 0,
    device: Any = None,
    spare_bytes: int = 0,
) -> bool:
    """Whether to pin a payload whole and leave ``spare_bytes`` more free: group switch and ~1 GiB Windows/WSL cap;
    never raises."""
    try:
        import os

        from .diffusion_memory import GROUP_OFFLOAD_PIN_ENV, _pin_budget_mib, _pinned_memory_capped

        from .host_pinning import host_pinning_allowed

        forced = str(os.environ.get(GROUP_OFFLOAD_PIN_ENV, "")).strip().lower()
        if forced in ("0", "off", "false", "no") or not host_pinning_allowed(device):
            return False
        if forced in ("1", "on", "true", "yes"):
            return True
        if _pinned_memory_capped():
            return False
        budget = _pin_budget_mib()
        return budget is not None and (
            budget >= (max(_PIN_ARENA_BYTES, int(payload_bytes)) + spare_bytes) >> 20
        )
    except Exception:  # noqa: BLE001 -- unanswerable: stream unpinned
        return False


H3_TE_PIN_YIELD_ENV = "UNSLOTH_H3_TE_PIN_YIELD"


def h3_te_pin_yields(
    text_encoder: Any,
    streamed_denoiser: Any,
    device: Any = None,
    logger: Any = None,
) -> Optional[bool]:
    """False when the conditioner alone fits the pin budget but not beside the denoiser that will stream: the
    denoiser's blocks are read every step, the conditioner once per prompt, so the denoiser keeps the budget. None
    leaves the decision to ``stream_h3_text_encoder``. ``UNSLOTH_H3_TE_PIN_YIELD=0`` turns it off. Never raises."""
    try:
        import os

        if str(os.environ.get(H3_TE_PIN_YIELD_ENV, "")).strip().lower() in (
            "0",
            "off",
            "false",
            "no",
        ):
            return None
        if text_encoder is None or streamed_denoiser is None:
            return None
        te_bytes = _module_payload_bytes(text_encoder)
        dit_bytes = _host_payload_bytes(streamed_denoiser)
        if dit_bytes <= 0 or not h3_te_pin_allowed(te_bytes, device):
            return None
        if h3_te_pin_allowed(te_bytes + dit_bytes, device):
            return None
        if logger is not None:
            from .diffusion_memory import _pin_budget_mib
            logger.info(
                "video.h3_te_stream: the conditioner (%.1f GB) streams from pageable memory so the streamed "
                "denoiser (%.1f GB) can pin first (%s MiB pinnable)",
                te_bytes / 1e9,
                dit_bytes / 1e9,
                _pin_budget_mib(),
            )
        return False
    except Exception:  # noqa: BLE001 -- keep the stock decision
        return None


def _host_payload_bytes(module: Any) -> int:
    """Host bytes of ``module``'s CPU tensors, torchao subclasses at their inner (int8) size, not their bf16 shape."""
    from .diffusion_prequant import tensor_payload_bytes

    seen: set = set()
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        if id(tensor) not in seen and tensor.device.type == "cpu":
            seen.add(id(tensor))
            total += tensor_payload_bytes(tensor)
    return total


def _module_payload_bytes(module: Any) -> int:
    seen: set = set()
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        if id(tensor) not in seen and tensor.device.type == "cpu":
            seen.add(id(tensor))
            total += tensor.numel() * tensor.element_size()
    return total


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def _pinned_arena(size: int, fill: Any) -> Any:
    """A pinned uint8 arena of ``size`` bytes, every byte written by ``fill`` (before registering, where registered)."""
    import torch

    from .diffusion_memory import registered_pinned_empty

    arena = registered_pinned_empty(size, fill = fill)
    if arena is not None:
        return arena
    arena = torch.empty(size, dtype = torch.uint8, pin_memory = True)
    fill(arena)
    return arena


# Arenas sized to their payload (0.61 GB audio VAE pinned 2.15 GB); the host-looked-up vocab table stays mapped. =0 reverts.
H3_HOST_PIN_TRIM_ENV = "UNSLOTH_H3_HOST_PIN_TRIM"
_PIN_PAGE = 4096


def h3_host_pin_trim_enabled() -> bool:
    import os
    return str(os.environ.get(H3_HOST_PIN_TRIM_ENV, "")).strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def pin_module_in_place(
    module: Any,
    *,
    arena_bytes: int = _PIN_ARENA_BYTES,
    _arena_factory: Any = None,
    repoint: bool = False,
    skip: tuple = (),
) -> int:
    """Replaces tensors in _parameters/_buffers rather than .data, which would keep the mmap alive."""
    import torch

    skipped = {id(t) for t in skip if t is not None}
    slots: dict[int, list] = {}  # id(tensor) -> [tensor, [(owner dict, name, is_param)]]
    for sub in module.modules():
        for table, is_param in ((sub._parameters, True), (sub._buffers, False)):
            for name, tensor in list(table.items()):
                if tensor is None or id(tensor) in skipped:
                    continue
                entry = slots.setdefault(id(tensor), [tensor, []])
                entry[1].append((table, name, is_param))
    todo = []
    for tensor, owners in slots.values():
        if tensor.device.type != "cpu" or type(tensor.data) is not torch.Tensor:
            continue
        if tensor.numel() == 0 or (_arena_factory is None and tensor.is_pinned()):
            continue
        todo.append((tensor, owners))
    # Largest first, first fit. Placed up front, so each arena is filled before it is registered.
    todo.sort(key = lambda item: item[0].numel() * item[0].element_size(), reverse = True)
    arenas: list[list] = []  # [arena bytes, used bytes, [(tensor, owners, offset)]]
    pinned = 0
    for tensor, owners in todo:
        nbytes = tensor.numel() * tensor.element_size()
        need = _round_up(nbytes, _PIN_ALIGN)
        slot = next((a for a in arenas if a[0] - a[1] >= need), None)
        if slot is None:
            slot = [max(int(arena_bytes), 1 << (need - 1).bit_length()), 0, []]
            arenas.append(slot)
        slot[2].append((tensor, owners, slot[1]))
        slot[1] += need
        pinned += nbytes
    if h3_host_pin_trim_enabled():
        # placement is final: an arena's unused tail would only be zeroed and locked
        for arena in arenas:
            arena[0] = min(arena[0], _round_up(arena[1], _PIN_PAGE))
    placed = []  # (tensor, owners, pinned view)
    for size, _used, entries in arenas:
        raise_if_load_stopped()
        fill = functools.partial(_fill_arena, entries = entries)
        if _arena_factory is not None:
            arena = _arena_factory(size)
            fill(arena)
        else:
            arena = _pinned_arena(size, fill)
        placed.extend(
            (tensor, owners, _arena_view(arena, tensor, offset))
            for tensor, owners, offset in entries
        )
    for tensor, owners, view in placed:
        if repoint:
            # Only when the old storage is not an mmap view (weights the loader already copied or cast).
            tensor.data = view
        else:
            replacement = (
                torch.nn.Parameter(view, requires_grad = tensor.requires_grad)
                if isinstance(tensor, torch.nn.Parameter)
                else view
            )
            for table, name, _is_param in owners:
                table[name] = replacement
    return pinned


def _arena_view(arena: Any, tensor: Any, offset: int) -> Any:
    nbytes = tensor.numel() * tensor.element_size()
    return arena[offset : offset + nbytes].view(tensor.dtype).view(tensor.shape)


def _fill_arena(arena: Any, *, entries: list) -> None:
    """Copy and zero on a thread pool (GIL released); the copy faults pages in; no zero pass."""
    jobs = []  # (destination, source tensor or None to zero)
    end = 0
    for tensor, _owners, offset in entries:
        if offset > end:
            jobs.append((arena[end:offset], None))
        jobs.append((_arena_view(arena, tensor, offset), tensor))
        end = offset + tensor.numel() * tensor.element_size()
    jobs.extend(
        (arena[start : start + _PIN_ZERO_CHUNK], None)
        for start in range(end, arena.numel(), _PIN_ZERO_CHUNK)
    )

    def run(job: tuple) -> None:
        dst, src = job
        if src is None:
            dst.zero_()
        else:
            dst.copy_(src.detach())

    workers = min(_PIN_COPY_THREADS, len(jobs))
    if workers <= 1:
        for job in jobs:
            run(job)
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers = workers, thread_name_prefix = "unsloth-h3-te-pin") as pool:
        # list() re-raises the first failed copy, before any owner is replaced.
        list(pool.map(run, jobs))


# The streamed conditioner's vocabulary table (151936 x 5120 bf16, 1.56 GB) stays on the host: the prompt's rows are
# gathered there and only they are uploaded, not the whole table per encode. ``UNSLOTH_H3_HOST_EMBED_ROWS=0`` streams
# the table like every other leaf.
H3_HOST_EMBED_ROWS_ENV = "UNSLOTH_H3_HOST_EMBED_ROWS"
_HOST_ROWS_ATTR = "_unsloth_host_rows_device"


def h3_host_embed_rows_enabled() -> bool:
    import os
    return str(os.environ.get(H3_HOST_EMBED_ROWS_ENV, "")).strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _host_rows_forward(self: Any, input: Any) -> Any:
    """``nn.Embedding.forward`` on the host table (a gather: bit-identical), the rows sent to the onload device."""
    import torch.nn.functional as F

    weight = self.weight
    ids = input if input.device == weight.device else input.to(weight.device)
    rows = F.embedding(
        ids,
        weight,
        self.padding_idx,
        self.max_norm,
        self.norm_type,
        self.scale_grad_by_freq,
        self.sparse,
    )
    return rows.to(self.__dict__[_HOST_ROWS_ATTR])


def release_host_rows(target: Any) -> None:
    """Undo ``keep_h3_embedding_on_host``: the lookup runs wherever the table is moved next."""
    for sub in target.modules():
        if sub.__dict__.pop(_HOST_ROWS_ATTR, None) is not None:
            sub.__dict__.pop("forward", None)


def _host_rows_table(target: Any) -> Any:
    """The table ``keep_h3_embedding_on_host`` will take out of the stream (same static checks), or None."""
    try:
        import torch

        if target is None or not h3_host_embed_rows_enabled():
            return None
        getter = getattr(target, "get_input_embeddings", None)
        emb = getter() if callable(getter) else None
        if type(emb) is not torch.nn.Embedding or _HOST_ROWS_ATTR in emb.__dict__:
            return None
        weight = emb.weight
        if (
            type(weight.data) is not torch.Tensor
            or weight.device.type != "cpu"
            or emb.max_norm is not None
            or emb.sparse
            or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        ):
            return None
        return weight
    except Exception:  # noqa: BLE001 -- pin it with the rest
        return None


def _pin_streamed_table(target: Any, weight: Any) -> None:
    """The table stayed in the stream after all: pin it as the whole-module pin would have."""
    from .diffusion_memory import _offload_groups

    owner = next(m for m in target.modules() if m._parameters.get("weight") is weight)
    pin_module_in_place(owner, repoint = True)
    for group in _offload_groups(target):
        cpu = getattr(group, "cpu_param_dict", None)
        if isinstance(cpu, dict) and weight in cpu:
            cpu[weight] = weight.data


def keep_h3_embedding_on_host(target: Any, logger: Any = None) -> bool:
    """Take the group-offloaded language embedding out of the stream, its lookup done on the host. Run right after
    ``apply_group_offloading``; True when installed. Plain frozen bf16/fp16/fp32 tables only. Never raises."""
    try:
        if not h3_host_embed_rows_enabled():
            return False
        import types

        import torch

        getter = getattr(target, "get_input_embeddings", None)
        emb = getter() if callable(getter) else None
        if type(emb) is not torch.nn.Embedding or _HOST_ROWS_ATTR in emb.__dict__:
            return False
        weight = emb.weight
        if (
            type(weight.data) is not torch.Tensor
            or weight.device.type != "cpu"
            or weight.requires_grad
            or emb.max_norm is not None
            or emb.sparse
            or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        ):
            return False
        registry = getattr(emb, "_diffusers_hook", None)
        hooks = getattr(registry, "hooks", None) or {}
        # a streamed (lazy prefetch) setup also tracks the leaf's first execution; anything else keeps the stock leaf
        if "group_offloading" not in hooks or not set(hooks) <= {
            "group_offloading",
            "layer_execution_tracker",
        }:
            return False
        group = getattr(hooks["group_offloading"], "group", None)
        if group is None or list(getattr(group, "modules", None) or ()) != [emb]:
            return False
        onload = getattr(group, "onload_device", None)
        if onload is None:
            return False
        name = next((n for n, m in target.named_modules() if m is emb), None)
        lazy = (getattr(getattr(target, "_diffusers_hook", None), "hooks", None) or {}).get(
            "lazy_prefetch_group_offloading"
        )
        emb.__dict__[_HOST_ROWS_ATTR] = torch.device(onload)
        try:
            if "layer_execution_tracker" in hooks:
                registry.remove_hook("layer_execution_tracker", recurse = False)
            registry.remove_hook("group_offloading", recurse = False)
        finally:
            # set even if a removal failed half way: the table is on the host, so the lookup must be too
            emb.forward = types.MethodType(_host_rows_forward, emb)
        names = getattr(lazy, "_layer_execution_tracker_module_names", None)
        if isinstance(names, set) and name is not None:
            names.discard(name)  # no longer streamed: the first forward must not expect it
        # diffusers may hold the table's pinned twin; the lookup reads what the parameter points at now
        host = getattr(group, "cpu_param_dict", None) or {}
        pinned = host.get(weight)
        if (
            pinned is not None
            and pinned.device.type == "cpu"
            and weight.data_ptr() != pinned.data_ptr()
        ):
            weight.data = pinned
    except Exception as exc:  # noqa: BLE001 -- the streamed leaf still works
        if logger is not None:
            logger.warning("video.h3_te_stream: embedding stays streamed: %s", exc)
        return False
    if logger is not None:
        logger.info(
            "video.h3_te_stream: vocabulary table (%.2f GB) stays on the host, prompt rows uploaded",
            weight.numel() * weight.element_size() / 1e9,
        )
    return True


def stream_h3_text_encoder(
    manager: Any,
    text_encoder: Any,
    device: Any,
    *,
    pin: Optional[bool] = None,
    logger: Any = None,
) -> Optional[str]:
    """Stream MiniMax-H3's conditioner leaf by leaf via group offloading, outside the ComponentsManager rotation.

    Hooks go on ``text_encoder.model``, which the H3 encode step calls directly. ``pin=None`` decides from
    ``h3_te_pin_allowed``. Returns ``"stream"`` (pinned) / ``"stream_lazy"`` / ``"sync"`` (integrated GPU: no stream,
    nothing pinned), or None with nothing changed."""
    import torch

    onload = torch.device(device)
    target = getattr(text_encoder, "model", None)
    if onload.type != "cuda" or target is None or not h3_te_stream_enabled():
        return None
    try:
        import inspect

        from diffusers.hooks import apply_group_offloading
    except Exception:  # noqa: BLE001 -- no group offloading in this diffusers
        return None
    from .diffusion_memory import (
        _pin_vision_embedding_device,
        _remove_group_offload_hooks,
        install_group_offload_buffer_restore,
        install_group_offload_hooks_eager,
    )
    from .diffusion_prequant import _evict_rotation_hook, _unhook_from_manager

    from .host_pinning import host_pinning_allowed

    params = inspect.signature(apply_group_offloading).parameters
    # A stream makes diffusers pin each leaf; an integrated GPU streams synchronously from pageable memory instead.
    stream = host_pinning_allowed(onload)
    if not stream:
        pin = False
    elif pin is None:
        pin = h3_te_pin_allowed(_module_payload_bytes(text_encoder), onload)
    # Looked up on the host, so a pinned copy buys nothing; needs diffusers to take the pinned rest as it is.
    table = (
        _host_rows_table(target)
        if pin and h3_host_pin_trim_enabled() and "low_cpu_mem_usage" in params
        else None
    )
    if pin:
        try:
            pinned_bytes = pin_module_in_place(text_encoder, skip = (table,))
        except Exception as exc:  # noqa: BLE001 -- pinned host RAM refused: stream unpinned
            raise_if_load_stopped()
            if logger is not None:
                logger.warning("video.h3_te_stream: pinning failed, streaming unpinned: %s", exc)
            pin = False
            table = None
    kwargs: dict[str, Any] = {
        "onload_device": onload,
        "offload_device": torch.device("cpu"),
        "offload_type": "leaf_level",
        "use_stream": stream,
    }
    if stream:
        if "non_blocking" in params:
            kwargs["non_blocking"] = True
        if "record_stream" in params:
            kwargs["record_stream"] = True
        if "low_cpu_mem_usage" in params:
            # Pinned tensors are not copied; with the table mapped, onload pins only the rest.
            kwargs["low_cpu_mem_usage"] = not pin or table is not None
        elif not pin:
            return None
    try:
        text_encoder.requires_grad_(False)
        # The int8 weights are buffers, which stock diffusers leaves on the device after offload.
        install_group_offload_buffer_restore()
        install_group_offload_hooks_eager()
        apply_group_offloading(target, **kwargs)
        on_host = keep_h3_embedding_on_host(target, logger = logger)
        if table is not None:
            if on_host:
                if logger is not None:
                    logger.info(
                        "video.h3_host_pin_trim: conditioner pins %.2f GB in arenas sized to their weights, its "
                        "vocabulary table (%.2f GB) stays on its mapping",
                        pinned_bytes / 1e9,
                        table.numel() * table.element_size() / 1e9,
                    )
            else:
                try:
                    _pin_streamed_table(target, table)
                except Exception as exc:  # noqa: BLE001 -- streams pageable: correct, slower
                    if logger is not None:
                        logger.warning("video.h3_host_pin_trim: table not pinned: %s", exc)
        # Image prompts: Qwen3-VL's position interpolation reads the offloaded embedding's CPU device (transformers 5.5).
        _pin_vision_embedding_device(target)
    except Exception as exc:  # noqa: BLE001 -- keep the rotation
        _remove_group_offload_hooks(target)
        raise_if_load_stopped()
        if logger is not None:
            logger.warning(
                "video.h3_te_stream: group offloading refused, keeping the rotation: %s", exc
            )
        return None
    if not _unhook_from_manager(manager, text_encoder, logger = logger, what = "te_stream:hook"):
        # Still in the rotation: its pre_forward would move the whole module under the group hooks.
        _remove_group_offload_hooks(target)
        return None
    # The manager only evicts inside a managed pre_forward; else the last decode's VAE sits beside the encode.
    target.register_forward_pre_hook(_evict_rotation_hook(manager, onload))
    mode = ("stream" if pin else "stream_lazy") if stream else "sync"
    if logger is not None:
        logger.info(
            "video.h3_te_stream: conditioner streamed leaf by leaf on %s (%s host copy)",
            device,
            "pinned" if pin else "pageable",
        )
    return mode


# A mapped conditioner larger than the page cache is re-read from disk every prompt (L4: +78-84 s); anon pages are not.
H3_TE_RESIDENT_ENV = "UNSLOTH_H3_TE_RESIDENT"
_H3_TE_RESIDENT_MIN_MIB = 1024
_H3_TE_COPY_THREADS = 4
# Windows charges the copy to its commit limit beside the mapping (128 GB PC: 21 of the last 36 GiB, and long clips
# failed), and freeing it later did not bring that back. "0" copies there as elsewhere.
H3_TE_WINDOWS_MAPPED_ENV = "UNSLOTH_H3_TE_WINDOWS_MAPPED"


def h3_te_resident_enabled() -> bool:
    """``UNSLOTH_H3_TE_RESIDENT=0`` leaves the streamed conditioner on its memory mapping."""
    import os
    return str(os.environ.get(H3_TE_RESIDENT_ENV, "")).strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _stays_mapped_on_windows(
    need_mib: int, total_mib: Optional[int], available_mib: Optional[int], commit_mib: Optional[int]
) -> bool:
    """Whether Windows (the only host with a ``commit_mib``) has free RAM for all ``need_mib`` above the load's
    reserve: its file cache then keeps the conditioner between prompts, without a copy."""
    import os

    from .diffusion_small_host import encoder_resident_keep_mib

    if commit_mib is None or available_mib is None:
        return False
    if os.environ.get(H3_TE_WINDOWS_MAPPED_ENV, "").strip().lower() in ("0", "off", "false", "no"):
        return False
    return 0 < need_mib <= int(available_mib) - encoder_resident_keep_mib(total_mib)


def _host_mib(hosts: list) -> int:
    return -(-sum(h.numel() * h.element_size() for h in hosts) // (1 << 20))


def _streamed_host_tensors(target: Any, groups: Optional[list] = None) -> list:
    """(group, tensor, host) pageable CPU tensors, language model first: vision is only read for image prompts."""
    import torch

    if groups is None:
        from .diffusion_memory import _offload_groups
        groups = _offload_groups(target)
    names = {id(m): n for n, m in target.named_modules()}

    def _late(group: Any) -> bool:
        mods = list(getattr(group, "modules", None) or ())
        leader = getattr(group, "onload_leader", None)
        name = names.get(id(mods[0] if mods else leader), "")
        return "visual" in name.split(".")

    out: list = []
    seen: set = set()
    for group in sorted(groups, key = _late):
        cpu = getattr(group, "cpu_param_dict", None) or {}
        tensors = (
            [t for m in getattr(group, "modules", None) or () for t in m.parameters()]
            + [t for m in getattr(group, "modules", None) or () for t in m.buffers()]
            + list(getattr(group, "parameters", None) or ())
            + list(getattr(group, "buffers", None) or ())
        )
        for tensor in tensors:
            host = cpu.get(tensor, tensor)
            if id(tensor) in seen or host is None or host.device.type != "cpu":
                continue
            seen.add(id(tensor))
            if type(host) is not torch.Tensor and type(host) is not torch.nn.Parameter:
                continue  # tensor subclasses keep their own storage layout
            if host.numel() == 0 or host.is_pinned():
                continue
            out.append((group, tensor, host))
    return out


def keep_h3_te_resident(
    text_encoder: Any,
    *,
    logger: Any = None,
    groups: Optional[list] = None,
    host_ram: Any = None,
) -> int:
    """Copy the share of the streamed conditioner that fits beside the reserve into anonymous RAM; run after every
    load-time host allocation. ``host_ram``: ``(total, available, commit)`` MiB. Returns MiB copied. Raises only once
    its load is cancelled."""
    try:
        target = getattr(text_encoder, "model", None)
        if target is None:
            return 0
        from .diffusion_small_host import (
            encoder_resident_share_mib,
            host_commit_mib,
            host_ram_mib,
        )

        if host_ram is None:
            total, available = host_ram_mib()
            commit = host_commit_mib()
        else:
            total, available, commit = host_ram
        copied_ids = {id(e[3]) for e in getattr(target, _TE_RESIDENT_UNDO_ATTR, None) or ()}
        entries = [e for e in _streamed_host_tensors(target, groups) if id(e[2]) not in copied_ids]
        need = _host_mib([e[2] for e in entries])
        if (
            h3_te_resident_enabled()
            and not copied_ids
            and _stays_mapped_on_windows(need, total, available, commit)
        ):
            # Not marked as managed, so no top-up before a clip copies it; a running read-ahead goes on.
            if logger is not None:
                logger.info(
                    "video.h3_te_resident: the conditioner stays memory-mapped (%d MiB available host RAM hold its "
                    "%d MiB in the file cache, %d MiB of Windows commit left)",
                    available,
                    need,
                    commit,
                )
            return 0
        # the copy reads the rest itself; two readers would split the disk queue
        prefetched = _stop_h3_te_prefetch(target)
        if not h3_te_resident_enabled():
            return 0
        undo = _undo_list(target)  # marks the share as managed: later calls top it up
        if need <= 0:
            return 0
        share, why = encoder_resident_share_mib(
            need,
            host_total_mib = total,
            host_available_mib = available,
            host_commit_mib = commit,
            min_share_mib = min(need, _H3_TE_RESIDENT_MIN_MIB),
        )
        if share <= 0:
            if logger is not None:
                logger.info("video.h3_te_resident: the conditioner stays memory-mapped (%s)", why)
            return 0
        budget = share << 20
        chosen = []
        for entry in entries:
            nbytes = entry[2].numel() * entry[2].element_size()
            if nbytes <= budget:
                chosen.append(entry)
                budget -= nbytes
        copied = _copy_host_tensors_(chosen, undo = undo, release_mapped = prefetched)
        mib = copied >> 20
        if logger is not None:
            logger.info(
                "video.h3_te_resident: %d of %d MiB of the streamed conditioner copied into host RAM (%s)",
                mib,
                need,
                why,
            )
        return mib
    except Exception as exc:  # noqa: BLE001 -- the mapping still works
        raise_if_load_stopped()
        if logger is not None:
            logger.warning("video.h3_te_resident: kept the mapping: %s", exc)
        return 0


_TE_RESIDENT_UNDO_ATTR = "_unsloth_te_resident_undo"


def _undo_list(target: Any) -> list:
    undo = getattr(target, _TE_RESIDENT_UNDO_ATTR, None)
    if undo is None:
        undo = []
        try:
            setattr(target, _TE_RESIDENT_UNDO_ATTR, undo)
        except Exception:  # noqa: BLE001 -- no undo: the share cannot yield
            return []
    return undo


def top_up_h3_te_resident(text_encoder: Any, *, logger: Any = None) -> int:
    """``keep_h3_te_resident`` again after the load (a re-fit released resident denoiser host copies): copies the
    next share of the still-mapped conditioner. Only for a share the load already manages. Returns MiB copied."""
    target = getattr(text_encoder, "model", None)
    if target is None or getattr(target, _TE_RESIDENT_UNDO_ATTR, None) is None:
        return 0
    return keep_h3_te_resident(text_encoder, logger = logger)


def yield_h3_te_resident(
    text_encoder: Any,
    nbytes: int,
    *,
    logger: Any = None,
) -> int:
    """Return up to ``nbytes`` of the conditioner's resident share to its memory mapping (last copied first: vision,
    then the deepest language layers), so the anonymous copies are freed. Returns bytes given back. Never raises."""
    try:
        target = getattr(text_encoder, "model", None)
        undo = getattr(target, _TE_RESIDENT_UNDO_ATTR, None) if target is not None else None
        if not undo or nbytes <= 0:
            return 0
        import torch

        freed = 0
        with torch.no_grad():
            while undo and freed < nbytes:
                group, tensor, mapped, copy = undo.pop()
                cpu = getattr(group, "cpu_param_dict", None)
                if cpu is not None and cpu.get(tensor) is copy:
                    cpu[tensor] = mapped
                if tensor.device.type == "cpu" and tensor.data_ptr() == copy.data_ptr():
                    tensor.data = mapped
                freed += copy.numel() * copy.element_size()
                del copy
        if logger is not None:
            logger.info(
                "video.h3_te_resident: %d MiB of the conditioner's resident share returned to its mapping "
                "(host RAM for a demoted denoiser block)",
                freed >> 20,
            )
        return freed
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warning("video.h3_te_resident: could not yield the resident share: %s", exc)
        return 0


# "0" streams the mapped decoder layers one page fault after the other.
H3_TE_READ_AHEAD_ENV = "UNSLOTH_H3_TE_READ_AHEAD"
_TE_READ_AHEAD_ATTR = "_unsloth_te_read_ahead"


class _MappedLayerReadAhead:
    """MiniMax-H3-Image's ``EncoderReadAhead`` for the decoder layers ``keep_h3_te_resident`` left on their mapping,
    past the page cache: there each prompt pushes out its own first layers and the denoiser's unpinned blocks. A
    forward pre-hook, as ``yield_h3_te_resident`` and ``top_up_h3_te_resident`` move layers between two prompts."""

    def __init__(self, logger: Any = None) -> None:
        self.reader: Any = None
        self._logger = logger
        self._outgrows: Optional[bool] = None
        self._copied: Any = None

    def __call__(self, target: Any, _args: Any) -> None:
        # which layers, not how many: a share can shrink and grow by other ones
        copied = [id(entry[1]) for entry in getattr(target, _TE_RESIDENT_UNDO_ATTR, None) or ()]
        if copied == self._copied or self._outgrows is False:
            return
        self._copied = copied
        self.close()
        try:
            self._open(target)
        except Exception as exc:  # noqa: BLE001 -- the mapping still works
            if self._logger is not None:
                self._logger.warning("video.h3_te_read_ahead: skipped: %r", exc)

    def _open(self, target: Any) -> None:
        from .diffusion_memory import _offload_groups
        from .diffusion_minimax_h3_image import TE_PAGE_KEEP_MARGIN_GB, install_te_page_drop
        from .diffusion_minimax_h3_image_te_read import read_ahead, wanted
        from .diffusion_small_host import host_ram_mib
        from .pinned_file_read import pinned_file_reader

        layers = list(target.language_model.layers)
        groups = [_offload_groups(layer) for layer in layers]
        device = groups[0][0].onload_device
        if not wanted(device):
            return
        # a layer's weights in this order are the order they run in (its norms are too small to be read ahead)
        hosts = [[host for g in row for host in g.cpu_param_dict.values()] for row in groups]
        sizes = None
        if self._outgrows is None:
            files = pinned_file_reader(host for row in hosts for host in row)
            available = host_ram_mib()[1]
            if files is None or available is None:
                return
            sizes = [sum(host.nbytes for host in row if files.mapped(host)) for row in hosts]
            files.close()
            room = (available << 20) - int(TE_PAGE_KEEP_MARGIN_GB * 1e9)
            self._outgrows = sum(sizes) > max(0, room)
            if not self._outgrows:
                return  # the page cache holds them all, or none is mapped
        # No pin budget is asked: the ring takes the place of the 128 MiB pin each large weight gets without it.
        self.reader = read_ahead(self, [(host, True) for row in hosts for host in row], device)
        for row in groups:
            for group in row:
                group._unsloth_read_ahead = self.reader
        # Without direct reads (network disk, encrypted folder) the page cache works as before.
        if self.reader is not None and sizes is not None:
            # a layer in RAM may be back on its mapping later, so each one gets the hook
            install_te_page_drop(layers, 0, [max(1, size) for size in sizes])

    def close(self) -> None:
        if self.reader is not None:
            self.reader.close()
        self.reader = None


def install_h3_te_read_ahead(text_encoder: Any, *, logger: Any = None) -> None:
    """For a ``"stream_lazy"`` conditioner: Linux with an NVIDIA card, where its mapped layers outgrow the page cache."""
    import os

    target = getattr(text_encoder, "model", None)
    if target is None or os.environ.get(H3_TE_READ_AHEAD_ENV, "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return
    ahead = _MappedLayerReadAhead(logger)
    target.register_forward_pre_hook(ahead)
    setattr(target, _TE_READ_AHEAD_ATTR, ahead)


def close_h3_te_read_ahead(pipe: Any) -> None:
    """Before an unload: no thread, page-locked memory or view of the mapping stays."""
    target = getattr(getattr(pipe, "text_encoder", None), "model", None)
    ahead = getattr(target, _TE_READ_AHEAD_ATTR, None)
    if ahead is not None:
        ahead.close()


def _copy_host_tensors_(
    entries: list,
    undo: Optional[list] = None,
    release_mapped: bool = False,
) -> int:
    import torch
    from concurrent.futures import ThreadPoolExecutor

    release = _mapped_page_release(_clean_file_mappings()) if release_mapped else None

    def _fresh(host: Any) -> Any:
        out = torch.empty_like(host, memory_format = torch.contiguous_format)
        out.copy_(host)  # releases the GIL: parallel page faults keep the disk queue full
        if release is not None:
            release(host)
        return out

    with torch.no_grad(), ThreadPoolExecutor(_H3_TE_COPY_THREADS) as pool:
        jobs = [pool.submit(_fresh, e[2]) for e in entries]
        fresh = []
        try:
            for job in jobs:
                raise_if_load_stopped()
                fresh.append(job.result())
        except BaseException:
            pool.shutdown(wait = False, cancel_futures = True)
            raise
    copied = 0
    with torch.no_grad():
        for (group, tensor, host), new in zip(entries, fresh):
            cpu = getattr(group, "cpu_param_dict", None)
            if cpu is not None and tensor in cpu:
                cpu[tensor] = new
            if tensor.device.type == "cpu" and tensor.data_ptr() == host.data_ptr():
                tensor.data = new
            if undo is not None:
                undo.append((group, tensor, host, new))
            copied += new.numel() * new.element_size()
    return copied


# Cold start: warm the page cache for the resident copy while the int8 races leave the disk idle.
H3_TE_PREFETCH_ENV = "UNSLOTH_H3_TE_PREFETCH"
_TE_PREFETCH_ATTR = "_unsloth_te_prefetch"
# 64 MiB: fewer GIL hand-offs against the load thread's races (8 MiB slowed them ~10 s on L4)
_TE_PREFETCH_CHUNK = 64 << 20
_MADV_DONTNEED = 4


def h3_te_prefetch_enabled() -> bool:
    import os
    return str(os.environ.get(H3_TE_PREFETCH_ENV, "")).strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _file_mappings(maps_path: str = "/proc/self/maps", writable: bool = True) -> list:
    out = []
    try:
        # Decode like os.fsdecode, so a mapped path compares equal to the os.path string for the same file.
        with open(maps_path, encoding = "utf-8", errors = "surrogateescape") as fh:
            for line in fh:
                parts = line.split(None, 5)
                if len(parts) < 6 or not parts[5].startswith("/"):
                    continue
                if not writable and "w" in parts[1]:
                    continue
                lo, hi = parts[0].split("-")
                out.append((int(lo, 16), int(hi, 16), int(parts[2], 16), parts[5].rstrip("\n")))
    except (OSError, ValueError):
        return []
    out.sort()
    return out


def _clean_file_mappings(smaps_path: str = "/proc/self/smaps") -> list:
    """Sorted (start, end, file offset, path) of file mappings MADV_DONTNEED cannot lose data on: read-only shared
    ones, and private ones (read-only or writable) with no copy-on-write page, resident (``Anonymous``) or swapped out
    (``Swap``: a private file mapping only swaps pages it wrote)."""
    out = []
    cur = None

    def _close() -> None:
        if cur is not None and cur[5] == 0 and cur[6] == 0:
            out.append(tuple(cur[:4]))

    try:
        with open(smaps_path, encoding = "utf-8", errors = "surrogateescape") as fh:
            for line in fh:
                head = line.split(None, 5)
                if head and "-" in head[0] and not head[0].endswith(":"):
                    _close()
                    cur = None
                    if len(head) >= 6 and head[5].startswith("/"):
                        perms = head[1]
                        if perms.endswith("s") and "w" not in perms:
                            lo, hi = head[0].split("-")
                            out.append(
                                (int(lo, 16), int(hi, 16), int(head[2], 16), head[5].rstrip("\n"))
                            )
                        elif perms.endswith("p"):
                            lo, hi = head[0].split("-")
                            # [start, end, offset, path, perms, Anonymous kB, Swap kB]; unread counters stay unknown
                            cur = [
                                int(lo, 16),
                                int(hi, 16),
                                int(head[2], 16),
                                head[5].rstrip("\n"),
                                perms,
                                None,
                                None,
                            ]
                elif cur is not None and head and head[0] in ("Anonymous:", "Swap:"):
                    cur[5 if head[0] == "Anonymous:" else 6] = int(head[1])
            _close()
    except (OSError, ValueError, IndexError):
        return []
    out.sort()
    return out


def _host_file_ranges(hosts: list, mappings: list) -> list:
    import bisect

    starts = [m[0] for m in mappings]
    out: list = []
    for host in hosts:
        try:
            ptr = int(host.data_ptr())
            nbytes = int(host.numel()) * int(host.element_size())
        except Exception:  # noqa: BLE001
            continue
        i = bisect.bisect_right(starts, ptr) - 1
        if nbytes <= 0 or i < 0:
            continue
        lo, hi, off, path = mappings[i]
        if ptr + nbytes > hi:
            continue
        pos = off + (ptr - lo)
        if out and out[-1][0] == path and out[-1][1] + out[-1][2] == pos:
            out[-1] = (path, out[-1][1], out[-1][2] + nbytes)
        else:
            out.append((path, pos, nbytes))
    return out


class _TEPrefetch:
    def __init__(
        self,
        ranges: list,
        *,
        after: Any = None,
        budget: Optional[int] = None,
        logger: Any = None,
        hold: Optional[list] = None,
    ):
        import threading

        self.ranges = list(ranges)
        self.after = after
        self.budget = budget
        self.logger = logger
        self.hold = hold  # Windows: the storages whose addresses are read (ranges without a path)
        self.read = 0
        self.started_at: Optional[float] = None
        self.seconds = 0.0
        self.stopped = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target = self._run, name = "h3-te-prefetch", daemon = True)

    def start(self) -> "_TEPrefetch":
        self._thread.start()
        return self

    def _run(self) -> None:
        import os
        import time
        try:
            if self.after is not None:
                self.after.join()
            if self._stop.is_set():
                return
            self.started_at = time.monotonic()
            buf = bytearray(_TE_PREFETCH_CHUNK)
            view = memoryview(buf)
            fds: dict = {}
            try:
                for path, offset, nbytes in self.ranges:
                    fd = fds.get(path)
                    if fd is None and path is not None:
                        fd = fds[path] = os.open(path, os.O_RDONLY)
                    end = offset + nbytes
                    pos = offset
                    while pos < end:
                        if self._stop.is_set() or (
                            self.budget is not None and self.read >= self.budget
                        ):
                            return
                        if path is None:
                            n = min(_TE_PREFETCH_CHUNK, end - pos)
                            _prefetch_virtual_memory(pos, n)
                            pos += n
                            self.read += n
                            continue
                        n = os.preadv(fd, [view[: min(_TE_PREFETCH_CHUNK, end - pos)]], pos)
                        if n <= 0:
                            break
                        # A second read promotes the pages to the active LRU, so the denoiser's stale pages go first.
                        os.preadv(fd, [view[:n]], pos)
                        pos += n
                        self.read += n
            finally:
                for fd in fds.values():
                    os.close(fd)
                self.seconds = time.monotonic() - self.started_at
        except Exception as exc:  # noqa: BLE001 -- read-ahead only: the copy faults the pages itself
            if self.logger is not None:
                self.logger.warning("video.h3_te_prefetch: stopped: %s", exc)
        finally:
            if self.hold is not None:
                self.hold = None
                if not self._stop.is_set():
                    self._report()

    def stop(self, timeout: float = 5.0) -> None:
        self.stopped = self._thread.is_alive()
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout)
        self._report(" (stopped by the resident copy)" if self.stopped else "")

    def _report(self, how: str = "") -> None:
        if self.logger is not None:
            self.logger.info(
                "video.h3_te_prefetch: %d MiB of the conditioner read ahead in %.1f s%s",
                self.read >> 20,
                self.seconds,
                how,
            )


def _prefetch_virtual_memory(address: int, nbytes: int) -> None:
    """Windows: read mapped file pages into the file cache with large requests; charged to no commit."""
    import ctypes

    class _Range(ctypes.Structure):
        _fields_ = [("address", ctypes.c_void_p), ("nbytes", ctypes.c_size_t)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    prefetch = kernel32.PrefetchVirtualMemory
    prefetch.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulong]
    if not prefetch(kernel32.GetCurrentProcess(), 1, ctypes.byref(_Range(address, nbytes)), 0):
        raise OSError(f"PrefetchVirtualMemory: Windows error {ctypes.get_last_error()}")


def start_h3_te_prefetch(
    text_encoder: Any,
    *,
    after: Any = None,
    logger: Any = None,
) -> Optional[_TEPrefetch]:
    """Read-ahead of the conditioner's mapped bytes in copy order, once ``after`` is joined. Never raises."""
    try:
        target = getattr(text_encoder, "model", None)
        if target is None or not h3_te_prefetch_enabled() or not h3_te_resident_enabled():
            return None
        _stop_h3_te_prefetch(target)
        from .diffusion_small_host import encoder_resident_keep_mib, host_commit_mib, host_ram_mib

        hosts = [h for _g, _t, h in _streamed_host_tensors(target)]
        host_total, available = host_ram_mib()
        # No copy will read the file there: without this a first prompt on cold files faults it in page by page.
        windows = _stays_mapped_on_windows(
            _host_mib(hosts), host_total, available, host_commit_mib()
        )
        ranges = _host_file_ranges(hosts, [(0, 1 << 64, 0, None)] if windows else _file_mappings())
        total = sum(r[2] for r in ranges)
        if total <= 0 or available is None:
            return None
        budget = min(total, max(0, available - encoder_resident_keep_mib(host_total)) << 20)
        if budget < (_H3_TE_RESIDENT_MIN_MIB << 20):
            return None
        prefetch = _TEPrefetch(
            ranges,
            after = after,
            budget = budget,
            logger = logger,
            hold = [h.untyped_storage() for h in hosts] if windows else None,
        )
        if windows:
            import weakref

            # nothing else stops it: an unload or a stopped load must not wait for the disk to let go of the file
            weakref.finalize(target, prefetch._stop.set)
        setattr(target, _TE_PREFETCH_ATTR, prefetch)
        prefetch.start()
        if logger is not None:
            logger.info(
                "video.h3_te_prefetch: reading %d MiB of the conditioner into the page cache in the background "
                "(%d mapped ranges, %d MiB available)",
                budget >> 20,
                len(ranges),
                available,
            )
        return prefetch
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warning("video.h3_te_prefetch: not started: %s", exc)
        return None


def _stop_h3_te_prefetch(target: Any) -> bool:
    prefetch = getattr(target, _TE_PREFETCH_ATTR, None)
    if prefetch is None:
        return False
    try:
        delattr(target, _TE_PREFETCH_ATTR)
    except Exception:  # noqa: BLE001
        pass
    prefetch.stop()
    return True


def _mapped_page_release(mappings: list) -> Any:
    """MADV_DONTNEED a tensor's whole pages on a clean file mapping: without it the copy leaves ~4.5 GB in VmRSS."""
    import bisect
    import ctypes
    import ctypes.util
    import mmap as _mmap

    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno = True)
        madvise = libc.madvise
        madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        madvise.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None
    page = _mmap.PAGESIZE
    starts = [m[0] for m in mappings]

    def release(host: Any) -> int:
        """Bytes handed back (0 when the tensor is not wholly on a clean file mapping or madvise refused)."""
        try:
            ptr = int(host.data_ptr())
            end = ptr + int(host.numel()) * int(host.element_size())
            i = bisect.bisect_right(starts, ptr) - 1
            if i < 0 or end > mappings[i][1]:
                return 0  # not wholly on a clean file mapping: never zap anonymous or COW pages
            lo = -(-ptr // page) * page
            hi = end // page * page
            if hi > lo and madvise(lo, hi - lo, _MADV_DONTNEED) == 0:
                return hi - lo
        except Exception:  # noqa: BLE001 -- accounting only
            pass
        return 0

    return release


# Once every denoiser block is resident, leftover budget keeps conditioner leaf groups on device in read order (48 GB:
# ~0.8 s per render saved); requests needing more take it back first. Vision tower keeps streaming. =0 disables.
H3_TE_DEVICE_RESIDENT_ENV = "UNSLOTH_H3_TE_DEVICE_RESIDENT"
_TE_DEVICE_ATTR = "_unsloth_te_device"
_TE_SAVED_IO_ATTR = "_unsloth_te_saved_io"
# Planned device bytes per tensor: the allocator's 512-byte rounding plus an unsplit remainder (at most 1 MiB).
_ALLOC_ROUND = 512
_ALLOC_SPLIT_SLACK = 1 << 20


def h3_te_device_resident_enabled() -> bool:
    import os
    return str(os.environ.get(H3_TE_DEVICE_RESIDENT_ENV, "")).strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _planned_device_bytes(group: Any) -> int:
    from .video_minimax_h3_residency import _group_tensors, _tensor_bytes

    total = 0
    for t in _group_tensors(group):
        n = _tensor_bytes(t)
        total += _round_up(n, _ALLOC_ROUND) + (_ALLOC_SPLIT_SLACK if n > _ALLOC_SPLIT_SLACK else 0)
    return total


def _allocated_bytes(device: Any) -> Optional[int]:
    try:
        import torch

        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return None
        return int(torch.cuda.memory_allocated(dev))
    except Exception:  # noqa: BLE001
        return None


def _te_resident_onload(group: Any) -> Any:
    """Keep the side-stream sync: the next group may still be arriving via the previous group's prefetch."""
    stream = getattr(group, "stream", None)

    def onload_(*_a: Any, **_k: Any) -> None:
        if stream is not None:
            stream.synchronize()

    try:
        import torch
        return torch.compiler.disable(onload_)
    except Exception:  # noqa: BLE001
        return onload_


def _te_noop(*_a: Any, **_k: Any) -> None:
    return None


class H3TeDeviceShare:
    """The streamed conditioner's leaf groups resident on the device: a prefix in read order (language layers first)."""

    def __init__(
        self,
        text_encoder: Any,
        device: Any,
        *,
        logger: Any = None,
    ) -> None:
        from .diffusion_memory import _offload_groups
        from .video_minimax_h3_residency import _group_tensors

        target = getattr(text_encoder, "model", None)
        self.device = device
        self.logger = logger
        self.groups: list = []
        self.layer_of: list = []
        names = {id(m): n for n, m in target.named_modules()} if target is not None else {}
        for group in _offload_groups(target) if target is not None else []:
            mods = list(getattr(group, "modules", None) or ())
            leader = mods[0] if mods else getattr(group, "onload_leader", None)
            parts = names.get(id(leader), "").split(".")
            if (
                "visual" in parts
                or getattr(group, "stream", None) is None
                or not isinstance(getattr(group, "cpu_param_dict", None), dict)
                or not _group_tensors(group)
            ):
                continue
            layer = None
            if "layers" in parts and parts.index("layers") + 1 < len(parts):
                index = parts[parts.index("layers") + 1]
                layer = int(index) if index.isdigit() else None
            self.groups.append(group)
            self.layer_of.append(layer)
        self.planned = [_planned_device_bytes(g) for g in self.groups]
        self.layers = len({x for x in self.layer_of if x is not None})
        self._logged: Optional[int] = None

    @property
    def usable(self) -> bool:
        return bool(self.groups)

    def resident_count(self) -> int:
        n = 0
        for group in self.groups:
            if not group.__dict__.get(_TE_DEVICE_ATTR):
                break
            n += 1
        return n

    def resident_bytes(self) -> int:
        """Measured at onload; planned bytes off CUDA."""
        return sum(
            int(group.__dict__.get(_TE_DEVICE_ATTR) or 0)
            for group in self.groups
            if group.__dict__.get(_TE_DEVICE_ATTR)
        )

    def plan(self, budget_bytes: int) -> int:
        n = 0
        left = int(budget_bytes)
        while n < len(self.groups) and self.planned[n] <= left:
            left -= self.planned[n]
            n += 1
        return n

    def shrink(self, n: int) -> None:
        import torch
        demoted = False
        for group in reversed(self.groups[n:]):
            if not group.__dict__.get(_TE_DEVICE_ATTR):
                continue
            if not demoted and torch.cuda.is_available():
                torch.cuda.current_stream().synchronize()
            saved_on, saved_off = group.__dict__.get(_TE_SAVED_IO_ATTR, (None, None))
            for name, saved in (("onload_", saved_on), ("offload_", saved_off)):
                if saved is not None:
                    setattr(group, name, saved)
                else:
                    group.__dict__.pop(name, None)
            group.__dict__.pop(_TE_DEVICE_ATTR, None)
            group.offload_()  # back to its host copy, which was never dropped
            demoted = True

    def grow(self, n: int) -> None:
        import torch
        for group in self.groups[:n]:
            if group.__dict__.get(_TE_DEVICE_ATTR):
                continue
            before = _allocated_bytes(self.device)
            stream = getattr(group, "stream", None)
            try:
                group.onload_()
                if stream is not None:
                    stream.synchronize()
                if torch.cuda.is_available():
                    torch.cuda.current_stream().synchronize()
            except Exception:
                group.offload_()  # a half-onloaded group back on its host copy
                raise
            after = _allocated_bytes(self.device)
            held = after - before if before is not None and after is not None else None
            if held is None or held <= 0:
                held = _planned_device_bytes(group)
            group.__dict__[_TE_SAVED_IO_ATTR] = (
                group.__dict__.get("onload_"),
                group.__dict__.get("offload_"),
            )
            group.onload_ = _te_resident_onload(group)
            group.offload_ = _te_noop
            group.__dict__[_TE_DEVICE_ATTR] = max(1, int(held))

    def report(
        self,
        budget_bytes: int,
        *,
        force: bool = False,
    ) -> None:
        n = self.resident_count()
        if self.logger is None or (n == self._logged and not force):
            return
        self._logged = n
        full = sum(
            1
            for layer in {x for x in self.layer_of if x is not None}
            if all(
                self.groups[i].__dict__.get(_TE_DEVICE_ATTR)
                for i, x in enumerate(self.layer_of)
                if x == layer
            )
        )
        self.logger.info(
            "video.h3_te_resident_device: %d of %d TE layers resident on %s (%.2f GB, %d of %d leaf groups, "
            "%.2f GB left beside the resident denoiser)",
            full,
            self.layers,
            self.device,
            self.resident_bytes() / 1e9,
            n,
            len(self.groups),
            max(0, budget_bytes) / 1e9,
        )


def h3_te_device_share(
    text_encoder: Any,
    device: Any,
    mode: Any,
    *,
    logger: Any = None,
) -> Optional[H3TeDeviceShare]:
    """None unless the conditioner streams with a side stream. Never raises."""
    try:
        if mode not in ("stream", "stream_lazy") or not h3_te_device_resident_enabled():
            return None
        share = H3TeDeviceShare(text_encoder, device, logger = logger)
        return share if share.usable else None
    except Exception as exc:  # noqa: BLE001 -- the conditioner streams as before
        if logger is not None:
            logger.warning("video.h3_te_resident_device: staying streamed: %s", exc)
        return None


# "0": the H3 conditioner records every hidden state again.
H3_TE_READ_CAPTURE_ENV = "UNSLOTH_H3_TE_READ_CAPTURE"


def h3_te_read_capture_enabled() -> bool:
    import os
    return str(os.environ.get(H3_TE_READ_CAPTURE_ENV, "")).strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _is_compiling() -> bool:
    try:
        return _thread_compiling()
    except Exception:  # noqa: BLE001
        return False


def install_h3_te_read_capture(
    text_encoder: Any,
    *,
    layer: int = H3_TE_READ_LAYER,
    logger: Any = None,
) -> bool:
    """H3 reads only ``hidden_states[layer]``: run without recording and keep layer ``layer``'s input via a pre-hook.
    Past the DeepStack layers that input equals ``hidden_states[layer]`` in transformers 4.x and 5.x (5.x records
    those layers before the visual merge), so DeepStack layers are refused. Idempotent; never raises."""
    try:
        model = getattr(text_encoder, "model", None)
        layers = getattr(getattr(model, "language_model", None), "layers", None)
        if model is None or layers is None or not isinstance(layer, int):
            return False
        if getattr(model, "_unsloth_h3_read_capture", None) is not None:
            return True
        config = getattr(text_encoder, "config", None)
        deepstack = getattr(
            getattr(config, "vision_config", None), "deepstack_visual_indexes", None
        )
        deepstack_layers = len(deepstack) if deepstack is not None else None
        if deepstack_layers is None or not (deepstack_layers < layer < len(layers)):
            return False
        stock = model.forward
        target = layers[layer]
    except Exception:  # noqa: BLE001 - optimisation only
        return False

    @functools.wraps(stock)
    def forward(*args: Any, **kwargs: Any) -> Any:
        # Hook registration is untraceable: a compiled caller takes the stock forward (same states, no graph break).
        if (
            not kwargs.get("output_hidden_states")
            or _is_compiling()
            or not h3_te_read_capture_enabled()
        ):
            return stock(*args, **kwargs)
        captured: list = []

        def _keep(_module: Any, hook_args: tuple, hook_kwargs: dict) -> None:
            captured.append(hook_args[0] if hook_args else hook_kwargs.get("hidden_states"))

        handle = target.register_forward_pre_hook(_keep, with_kwargs = True)
        try:
            out = stock(*args, **{**kwargs, "output_hidden_states": False})
        finally:
            handle.remove()
        if len(captured) != 1 or captured[0] is None:
            del out, captured
            return stock(*args, **kwargs)
        states = [None] * (len(layers) + 1)
        states[layer] = captured[0]
        out.hidden_states = tuple(states)
        return out

    forward.__wrapped__ = stock
    try:
        model.forward = forward
        model._unsloth_h3_read_capture = layer
    except Exception:  # noqa: BLE001
        return False
    if logger is not None:
        logger.info("video.h3_te_read_capture: on (keeps hidden_states[%d] only)", layer)
    return True


def settle_h3_te_offload(text_encoder: Any, *, logger: Any = None) -> None:
    """After a Stop, return encoder parts left on the GPU to host memory and restart the recorded layer order.
    Later encodes are correct without this; it only frees that memory."""
    from .diffusion_memory import _offload_groups

    target = getattr(text_encoder, "model", None)
    if target is None:
        return
    try:
        groups = _offload_groups(target)
        if not groups:
            return
        lazy = target._diffusers_hook.hooks.get("lazy_prefetch_group_offloading")
        if lazy is not None:
            lazy.execution_order.clear()
        for stream in {id(g.stream): g.stream for g in groups if g.stream is not None}.values():
            stream.synchronize()
        for group in groups:
            group.offload_()
    except Exception as exc:  # noqa: BLE001 -- the Stop itself must still end the request
        if logger is not None:
            logger.warning("video.h3_te_stop: conditioner not reset after a Stop: %s", exc)


@contextlib.contextmanager
def h3_te_stop_scope(
    pipe: Any,
    check_cancel: Any,
    *,
    logger: Any = None,
):
    text_encoder = getattr(pipe, "text_encoder", None)
    model = getattr(text_encoder, "model", None)
    vision = getattr(getattr(model, "visual", None), "blocks", None) or ()
    layers = getattr(getattr(model, "language_model", None), "layers", None) or ()
    stopped = False

    def before_layer(_module: Any, _args: Any) -> None:
        nonlocal stopped
        try:
            check_cancel()
        except BaseException:
            stopped = True
            raise

    handles: list = []
    try:
        for layer in (*vision, *layers):
            handles.append(layer.register_forward_pre_hook(before_layer))
        yield
    finally:
        for handle in handles:
            handle.remove()
        if stopped:
            settle_h3_te_offload(text_encoder, logger = logger)
