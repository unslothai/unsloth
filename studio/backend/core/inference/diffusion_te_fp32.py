# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""More exact prompt encoding from stored 16-bit encoder weights. FLUX.2 klein and Z-Image read Qwen3 hidden states
whose residual stream carries ~16k outlier channels, so a bf16 encode moves the render off the fp32 one; most of it comes
through the pad tokens. In both modes the embedding output is upcast, so residual, norms, RoPE and attention run in fp32,
and each model's outputs go back to the stored dtype (Qwen-Image-2.1 takes its latent dtype from ``prompt_embeds``).

``fp16``, the default for the encoder sizes in a family's ``te_fp16_weights``: the weights are held as fp16 (same size; bf16's 8 bits
fit) and each GEMM is one fp16 ``W @ fp16(x)`` between the fused fp32 kernels of diffusion_te_fused. fp16 keeps 3 more bits of
``x``, but overflows above 65504: a non-finite encode is redone in the stored dtype and the load stays there. An encoder that
leaves the card after the encode (8 to 16 GB cards) keeps its stored weights, and each is converted on the card for its one
GEMM; only the layers that stay there are converted once.
UNSLOTH_DIFFUSION_TE_FP32=fp16 asks for it on every family flagged ``te_fp32_compute``.

``fp32`` (UNSLOTH_DIFFUSION_TE_FP32=1, families flagged ``te_fp32_compute``): the reference implementation's precision.
On CUDA ``W @ bf16(x) + W @ bf16(x - bf16(x))`` with fp32 output, else the weight is upcast per call; ~2.2x the encode.

UNSLOTH_DIFFUSION_TE_FP32=0 encodes in the stored dtype. Only plain ``nn.Linear`` and ``nn.Conv1d`` are touched; install
before offload hooks wrap them."""

from __future__ import annotations

import os
import types
from typing import Any, Optional

TE_FP32_ENV = "UNSLOTH_DIFFUSION_TE_FP32"
_MARK = "_unsloth_te_fp32"
# The stored dtype outputs are handed back in; diffusion_te_select reads it for the layer states it records inside.
OUTPUT_DTYPE_ATTR = "_unsloth_te_fp32_output_dtype"
_TEXT_ENCODER_ATTRS = ("text_encoder", "text_encoder_2", "text_encoder_3", "text_encoder_4")
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")
MODE_FP32 = "fp32"
MODE_FP16 = "fp16"


def te_compute_mode(family: Any) -> Optional[str]:
    """``fp16``, ``fp32`` or None (the stored dtype) for this family; the switch wins over the family default."""
    raw = (os.environ.get(TE_FP32_ENV) or "").strip().lower()
    if raw in _FALSE or family is None:
        return None
    if raw in _TRUE or raw == MODE_FP16:
        if not getattr(family, "te_fp32_compute", False):
            return None
        return MODE_FP16 if raw == MODE_FP16 else MODE_FP32
    return MODE_FP16 if getattr(family, "te_fp16_weights", ()) else None


def _fp16_by_request() -> bool:
    return (os.environ.get(TE_FP32_ENV) or "").strip().lower() == MODE_FP16


def _measured(encoder: Any, family: Any) -> bool:
    """Whether ``fp16`` is this encoder's default: a family may ship several sizes, and only some are measured. Cards
    without bf16 (T4, RTX 20) load fp16 weights and stay as they were."""
    import torch

    if getattr(encoder, "dtype", None) != torch.bfloat16:
        return False
    cfg = getattr(encoder, "config", None)
    cfg = getattr(cfg, "text_config", None) or cfg
    return getattr(cfg, "hidden_size", None) in getattr(family, "te_fp16_weights", ())


_SPLIT_OK: dict = {}


def _split_supported(device: Any, dtype: Any = None) -> bool:
    """Whether this device has a ``dtype`` (bf16) GEMM with fp32 output."""
    import torch

    dtype = dtype or torch.bfloat16
    key = (device.type, device.index, dtype)
    if key not in _SPLIT_OK:
        ok = False
        if device.type == "cuda":
            try:
                from .diffusion_speed import fp32_out_gemm_scope
                a = torch.ones((2, 2), dtype = dtype, device = device)
                with fp32_out_gemm_scope(dtype):
                    ok = torch.mm(a, a, out_dtype = torch.float32).dtype == torch.float32
            except Exception:  # noqa: BLE001 - no mm.dtype kernel
                ok = False
        _SPLIT_OK[key] = ok
    return _SPLIT_OK[key]


def _mm_fp32(a: Any, b: Any) -> Any:
    import torch
    return torch.mm(a, b, out_dtype = torch.float32)


def split_bf16_linear(
    x: Any,
    weight: Any,
    bias: Any = None,
    mm: Any = None,
) -> Any:
    """fp32 ``x @ weight.T + bias`` from a bf16 ``weight``; ``mm`` is injectable for CPU tests."""
    mm = mm or _mm_fp32
    x = x.float()
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    hi = flat.to(weight.dtype)
    lo = (flat - hi.float()).to(weight.dtype)
    wt = weight.t()
    out = mm(hi, wt) + mm(lo, wt)
    if bias is not None:
        out = out + bias.float()
    return out.reshape(*shape[:-1], out.shape[-1])


def _fp32_linear_forward(self: Any, x: Any) -> Any:
    import torch
    import torch.nn.functional as F

    weight = self.weight
    if weight.dtype == torch.bfloat16 and _split_supported(weight.device):
        return split_bf16_linear(x, weight, self.bias)
    bias = self.bias.float() if self.bias is not None else None
    return F.linear(x.float(), weight.float(), bias)


class _Fp16State:
    """Shared by one encoder's patched modules."""

    def __init__(
        self,
        stored: Any,
        linears: Any,
        logger: Any = None,
    ) -> None:
        self.stored = stored
        self.linears = linears
        self.logger = logger
        self.off = False  # overflowed: the stored dtype for the rest of the load
        self.unsupported = False  # as of the running encode: a card without the GEMM, or the host
        self.offloaded = False  # as of the running encode: hooks move at least some of the weights
        self.last: Any = None  # newest decoder layer output
        self.mask: Any = None  # diffusion_te_fused: the running encode's mask and its additive form
        self.fused = 0  # layers run by diffusion_te_fused
        self.checked = False  # its kernels passed on this card
        self.told = False  # said that this encoder does not compute as announced at load

    def as_stored(self) -> bool:
        return self.off or self.unsupported


def _look_up_placement(encoder: Any, state: _Fp16State) -> None:
    import torch

    from .diffusion_te_fused import ready

    if not state.off and not ready(state):
        state.off = True
    devices = {m.weight.device for m in state.linears}
    whole = getattr(encoder, "_hf_hook", None)  # whole-module offload
    card = getattr(whole, "execution_device", None)
    if whole is None and any(d.type == "cpu" for d in devices):
        from .diffusion_memory import _offload_groups
        card = next((g.onload_device for g in _offload_groups(encoder)), None)
    state.offloaded = whole is not None or card is not None
    if card is not None:
        # Weights on the host reach the card before their matmul, so where they are now decides nothing: a prompt
        # encodes the same whether all, some or none of the layers happen to be resident.
        devices = {torch.device(card) if d.type == "cpu" else d for d in devices}
    state.unsupported = (whole is not None and card is None) or not all(
        _split_supported(d, torch.float16) for d in devices
    )


def te_compute_tag(pipe: Any) -> Optional[str]:
    """What the next encode computes in when that is not the stored dtype: part of the persistent cache's key."""
    # Asked of the encoders, not of the pipeline: a second pipeline over the same encoder computes the same.
    for attr in _TEXT_ENCODER_ATTRS:
        enc = getattr(pipe, attr, None)
        if not getattr(enc, _MARK, None):
            continue
        state = getattr(enc, "_unsloth_te_fp16_state", None)
        if state is None:
            return MODE_FP32
        _look_up_placement(enc, state)
        if not state.as_stored():
            return MODE_FP16
    return None


def _stays_on_card(module: Any, state: _Fp16State) -> bool:
    """Whether no hook will take this weight off the card again, or look for the tensor it brought."""
    if not state.offloaded:
        return True
    try:
        from diffusers.hooks import group_offloading as go
        hook = module._diffusers_hook.get_hook(go._GROUP_OFFLOADING)
        # A later release points the weight at the stored host copy, a re-pin brings that copy back.
        return bool(hook.group._unsloth_resident) and "_unsloth_repin_range" not in vars(hook.group)
    except Exception:  # noqa: BLE001 - no group of its own, or one that streams
        return False


def _hold_as_fp16(module: Any) -> Any:
    """The weight as fp16 from here on. Never in its own memory: a cast-cache write or an idle host copy may still be
    reading the stored values; the freed block serves the next weight. A streamed weight is left as it is: its hooks
    compare it with their host copy."""
    import torch

    with torch.inference_mode(False), torch.no_grad():
        half = module.weight.data.to(torch.float16)
        if module._unsloth_te_fp16_hold and _stays_on_card(module, module._unsloth_te_fp16_state):
            module.weight.data = half
    return half


def _stored_weight(module: Any, stored: Any) -> Any:
    """The weight in the stored dtype. fp16 holds bf16's 8 bits; below 2**-14 a held weight is off by at most 2**-25."""
    return module.weight.to(stored)


def _fp16_linear_forward(self: Any, x: Any) -> Any:
    import torch
    import torch.nn.functional as F

    state, weight = self._unsloth_te_fp16_state, self.weight
    if state.as_stored():
        return F.linear(x.to(state.stored), _stored_weight(self, state.stored), self.bias)
    if weight.dtype != torch.float16:
        weight = _hold_as_fp16(self)
    bias = self.bias.to(torch.float16) if self.bias is not None else None
    out = F.linear(x.to(torch.float16), weight, bias)
    # A stock layer (a KV cache, per-row positions) runs in fp32 around it, and attention wants one dtype.
    return out.float() if x.dtype == torch.float32 else out


def _fp16_upcast_hook(state: _Fp16State) -> Any:
    def hook(module: Any, args: Any, output: Any) -> Any:
        if state.as_stored():
            return output
        return _upcast_output(module, args, output)

    return hook


def _fp16_layer_hook(state: _Fp16State) -> Any:
    def hook(module: Any, args: Any, output: Any) -> None:
        if not state.as_stored():
            state.last = output[0] if isinstance(output, tuple) else output

    return hook


def _fp16_guarded_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
    """An overflow anywhere reaches the residual stream, so the last layer's output tells."""
    import torch

    state = self._unsloth_te_fp16_state
    forward = self._unsloth_te_fp16_inner_forward
    _look_up_placement(self, state)
    if state.as_stored():
        if state.unsupported and not state.told and state.logger is not None:
            state.logger.info(
                "diffusion.text_encoder: its weights reach no card with fp16 GEMMs; this prompt encodes in %s",
                str(state.stored).replace("torch.", ""),
            )
        state.told = state.told or state.unsupported
        return forward(*args, **kwargs)
    from .diffusion_speed import fp32_out_gemm_scope

    try:
        # The speed profile turns fp16 accumulation on after the first image: later prompts would lose the precision.
        with fp32_out_gemm_scope(torch.float16):
            kwargs.setdefault("use_cache", False)  # nobody reads the cache of one prompt encode
            out = forward(*args, **kwargs)
        if state.last is None or bool(torch.isfinite(state.last).all()):
            return out
    finally:
        state.last = state.mask = None
    state.off = True
    for m in state.linears:
        m.weight.data = _stored_weight(m, state.stored).data
    if state.logger is not None:
        state.logger.warning(
            "diffusion.text_encoder: the fp16 encode overflowed; this prompt and the rest of the load encode in %s",
            str(state.stored).replace("torch.", ""),
        )
    del out
    return forward(*args, **kwargs)


def _upcast_output(module: Any, args: Any, output: Any) -> Any:
    import torch
    if torch.is_tensor(output) and output.is_floating_point() and output.dtype != torch.float32:
        return output.float()
    return output


def _cast_floats(
    value: Any,
    dtype: Any,
    done: Optional[dict] = None,
) -> Any:
    """``value`` with every fp32 tensor in it cast to ``dtype`` (tensors, tuples / lists, ModelOutput dicts). A tensor
    that occurs twice is cast once, and a dict lets go of each hidden state as soon as it is cast."""
    import torch

    done = {} if done is None else done
    if torch.is_tensor(value):
        if value.dtype != torch.float32:
            return value
        if id(value) not in done:
            done[id(value)] = value.to(dtype)
        return done[id(value)]
    if isinstance(value, (tuple, list)) and not hasattr(value, "keys"):
        cast = [_cast_floats(v, dtype, done) for v in value]
        return type(value)(cast) if type(value) in (tuple, list) else type(value)(*cast)
    if isinstance(value, dict):
        for key in list(value.keys()):
            held = value[key]
            if type(held) is tuple:
                value[key], states = None, list(held)
                del held
                for i in range(len(states)):
                    states[i] = _cast_floats(states[i], dtype, done)
                value[key] = tuple(states)
            else:
                value[key] = _cast_floats(held, dtype, done)
                del held
    return value


def _restore_dtype_hook(dtype: Any) -> Any:
    def hook(module: Any, args: Any, output: Any) -> Any:
        return _cast_floats(output, dtype)

    return hook


def _fp32_conv_forward(self: Any, x: Any) -> Any:
    bias = self.bias.float() if self.bias is not None else None
    return self._conv_forward(x.float(), self.weight.float(), bias)


def _fp32_conv_parent_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
    """Parent forward reads ``conv.weight`` directly, bypassing the child's forward patch. Swaps ``.data`` so the
    Parameter objects stay the ones group offloading keys its pinned copies on."""
    import torch

    swapped = []
    try:
        for conv in self._unsloth_te_fp32_convs:
            for p in (conv._parameters.get("weight"), conv._parameters.get("bias")):
                if p is not None and p.dtype != torch.float32:
                    stored = p.data
                    p.data = stored.float()
                    swapped.append((p, stored, p.data.data_ptr()))
        return self._unsloth_te_fp32_parent_forward(*args, **kwargs)
    finally:
        # An offload hook that moved the weight meanwhile owns it now.
        for p, stored, ptr in swapped:
            if p.data.data_ptr() == ptr:
                p.data = stored


def _eligible_linear(module: Any, cls: Any = None) -> bool:
    import torch

    if type(module) is not (
        cls or torch.nn.Linear
    ):  # isinstance would also patch LoRA / quantised / GGUF subclasses
        return False
    w = getattr(module, "weight", None)
    if (
        not isinstance(w, torch.Tensor) or type(w.data) is not torch.Tensor
    ):  # torchao / fp8 tensor subclasses
        return False
    return w.dtype in (torch.bfloat16, torch.float16)


def install_te_fp32(
    text_encoder: Any,
    mode: str = MODE_FP32,
    logger: Any = None,
    device: Any = None,
) -> int:
    """Returns the number of GEMMs switched (0 = left alone). Idempotent."""
    if text_encoder is None or getattr(text_encoder, _MARK, None):
        return int(getattr(text_encoder, _MARK, 0) or 0)
    try:
        embed = text_encoder.get_input_embeddings()
    except Exception:  # noqa: BLE001 - no token embedding to upcast from: not a language model encoder
        return 0
    if embed is None:
        return 0
    try:
        from transformers import PreTrainedModel
    except Exception:  # noqa: BLE001 - not a transformers encoder: the top module alone
        PreTrainedModel = ()
    models = [
        m
        for m in text_encoder.modules()
        if m is text_encoder or (PreTrainedModel and isinstance(m, PreTrainedModel))
    ]
    # A tower without the token embedding (Qwen3-VL's vision model) keeps its bf16 path: its norms would see fp32.
    towers = [m for m in models if not any(sub is embed for sub in m.modules())]
    skip = {id(sub) for tower in towers for sub in tower.modules()}
    linears = [m for m in text_encoder.modules() if id(m) not in skip and _eligible_linear(m)]
    if not linears:
        return 0
    stored = linears[0].weight.dtype
    import torch

    state = None
    if mode == MODE_FP16:
        from . import diffusion_te_fused as fused
        from .diffusion_te_truncate import _find_stack, is_passthrough

        found = _find_stack(text_encoder)
        layers = [m for m in found[1] if not is_passthrough(m)] if found is not None else []
        convs = any(
            _eligible_linear(m, torch.nn.Conv1d)
            for m in text_encoder.modules()
            if id(m) not in skip
        )
        if convs or not fused.eligible(layers, linears):
            return 0  # without the fused layer this mode costs more than the stored dtype
        state = _Fp16State(stored, linears, logger)
        tied = getattr(embed, "weight", None)
        for layer in layers:
            layer.register_forward_hook(_fp16_layer_hook(state))
        fused.install(layers, state)
        fused.prepare(layers[0].self_attn.config, state, device)
    for m in linears:
        if state is not None:
            m._unsloth_te_fp16_state = state
            m._unsloth_te_fp16_hold = m.weight is not tied
        m.forward = types.MethodType(
            _fp32_linear_forward if state is None else _fp16_linear_forward, m
        )

    for parent in text_encoder.modules():
        if id(parent) in skip:
            continue
        convs = [c for c in parent.children() if _eligible_linear(c, torch.nn.Conv1d)]
        if not convs:
            continue
        for c in convs:
            c.forward = types.MethodType(_fp32_conv_forward, c)
        parent._unsloth_te_fp32_convs = convs
        parent._unsloth_te_fp32_parent_forward = parent.forward
        parent.forward = types.MethodType(_fp32_conv_parent_forward, parent)
    embed.register_forward_hook(_upcast_output if state is None else _fp16_upcast_hook(state))
    # Each model entry point hands its outputs back in the stored dtype; inside, the residual stream stays fp32.
    restore = _restore_dtype_hook(stored)
    for m in models:
        if id(m) not in skip:
            m.register_forward_hook(restore)
    if state is not None:
        text_encoder._unsloth_te_fp16_state = state
        text_encoder._unsloth_te_fp16_inner_forward = text_encoder.forward
        text_encoder.forward = types.MethodType(_fp16_guarded_forward, text_encoder)
    setattr(text_encoder, OUTPUT_DTYPE_ATTR, stored)
    setattr(text_encoder, _MARK, len(linears))
    return len(linears)


def apply_te_fp32(
    pipe: Any,
    *,
    family: Any = None,
    te_quant: Optional[str] = None,
    device: Any = None,
    logger: Any = None,
) -> dict:
    """Never raises. ``device``: where the encoder will run."""
    if pipe is None:
        return {"skipped": "no pipeline"}
    mode = te_compute_mode(family)
    if mode is None:
        return {"skipped": "encodes at its stored precision"}
    if te_quant:
        return {"skipped": f"text encoder quantised ({te_quant})"}
    if mode == MODE_FP16:
        try:
            import torch

            from .rocm_bf16 import is_rocm_torch

            # ROCm is not measured: only when asked for.
            supported = (not is_rocm_torch(torch) or _fp16_by_request()) and _split_supported(
                torch.device(device), torch.float16
            )
        except Exception:  # noqa: BLE001 - no such device: the stored dtype
            supported = False
        if not supported:
            return {"skipped": "fp16 GEMMs are not measured on this device"}
    done: dict = {}
    for attr in _TEXT_ENCODER_ATTRS:
        enc = getattr(pipe, attr, None)
        if enc is None:
            continue
        if mode == MODE_FP16 and not _fp16_by_request() and not _measured(enc, family):
            continue
        try:
            n = install_te_fp32(enc, mode, logger, device)
        except Exception as exc:  # noqa: BLE001
            if logger is not None:
                logger.warning(
                    "diffusion.text_encoder: fp32 compute not installed on %s: %s", attr, exc
                )
            continue
        if n:
            done[attr] = n
    if done:
        try:
            setattr(pipe, _MARK, mode)  # keys the persistent conditioning cache apart
        except Exception:  # noqa: BLE001
            pass
    if done and logger is not None:
        logger.info(
            "diffusion.text_encoder: fp32 compute from stored weights (%s), %s",
            ", ".join(f"{k}: {v} GEMMs" for k, v in done.items()),
            "the reference implementation's encoder precision"
            if mode == MODE_FP32
            else "fp16 GEMMs between fp32 kernels",
        )
    return {"applied": done} if done else {"skipped": "no dense GEMM to switch"}
