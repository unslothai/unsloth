# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GGUF INT8 multiply on NVIDIA bf16 and gfx1200/1201/1151 (UNSLOTH_DIFFUSION_GGUF_W8A8: 0 off, 1 all Radeons)."""

from __future__ import annotations

import os
import threading
import time
import weakref
from functools import lru_cache
from typing import Any, Optional

GGUF_W8A8_ENV = "UNSLOTH_DIFFUSION_GGUF_W8A8"
SPEED_OPTIM = "gguf_int8_matmul"
FAMILIES = frozenset({"ltx-2.5", "ltx-2"})
# Ryzen AI Max only, with files of up to 4 bits: wider ones were picked for their precision.
WAN_FAMILIES = frozenset({"wan2.2-ti2v-5b", "wan2.2-t2v-a14b"})
WAN_ARCHS = frozenset({"gfx1151"})
_WAN_MAX_BITS = 5.4  # mean per weight: Q4_K_M has 5.3, Q5_K_S 5.5
VIDEO_FAMILIES = FAMILIES | WAN_FAMILIES
_SAME_DENOISER = {"ltx-2": "ltx-2.5"}  # LTX-2.3 has the same layers and widths.
# gfx1200: RX 9060 XT, gfx1201: RX 9070 / R9700, gfx1151: Ryzen AI Max
ROCM_ARCHS = frozenset({"gfx1200", "gfx1201", "gfx1151"})
_GFX1200_MIN_BYTES = 12 << 30  # The 8 GB card is untested.
_GROUP = 256
# Below this, conversions cost as much as the INT8 multiply saves.
MIN_ROWS = 256
_MARK = "_unsloth_gguf_w8a8"  # fewest input rows for the INT8 multiply (0 / absent: never)
_KEEP = "_unsloth_gguf_w8a8_keep"  # another Linear reads this one's input next (Q / K / V)
_GELU = "_unsloth_gguf_w8a8_gelu"  # set around one call: put the tanh GELU in the multiply; "done" once it is
_WHOLE = "_unsloth_gguf_w8a8_whole"  # on the denoiser: no Linear of the INT8 build stays in 16 bits
_STATE: dict = {"calls": 0, "shared": 0, "gelu": 0}
_TILES: dict = {}
_NO_TILE = (None, False)
_SLOT = threading.local()  # .codes: (weak ref to an input, [its INT8 rows and scales])


def enabled() -> bool:
    raw = (os.environ.get(GGUF_W8A8_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _card_index(target: Any) -> int:
    import torch
    device = torch.device(getattr(target, "torch_device", None) or "cuda")
    return device.index if device.index is not None else torch.cuda.current_device()


def early_build_spec(
    family: Any,
    target: Any,
    requested: Optional[str] = None,
    families: Any = FAMILIES,
) -> Optional[dict]:
    try:
        if getattr(family, "name", None) not in families:
            return None
        if _refusal(family, target, requested, patched = True):
            return None
        return {"act_int8": True, "rot_group": 256}
    except Exception:  # noqa: BLE001 - an early start only
        return None


def _refusal(
    family: Any,
    target: Any,
    requested: Optional[str],
    patched: Optional[bool] = None,
) -> Optional[str]:
    """Why this load keeps the bf16 multiply, or None. patched: GGUF forward state if the load has not patched yet."""
    import torch

    from .diffusion_gguf_compile import is_forward_patched
    from .diffusion_transformer_quant import auto_bf16_when_resident_cap_reason

    if not enabled():
        return f"{GGUF_W8A8_ENV}=0"
    if str(requested or "").strip().lower() in ("none", "off"):
        return "Precision is off"
    backend = getattr(target, "backend", "cuda")
    if getattr(target, "device", None) != "cuda" or backend not in ("cuda", "rocm"):
        return "not an NVIDIA or Radeon card"
    if getattr(target, "dtype", None) != torch.bfloat16:
        return "no bf16 compute"
    if not (is_forward_patched() if patched is None else patched):
        return "the compiled dequant is off"
    index = _card_index(target)
    name = getattr(family, "name", None)
    if backend == "rocm":
        from .rocm_bf16 import _device_gfx_arch

        if (os.environ.get(GGUF_W8A8_ENV) or "").strip().lower() in ("1", "on", "true", "yes"):
            return None
        arch = _device_gfx_arch(torch, index)
        if arch not in ROCM_ARCHS:
            return f"not on by default on {arch or 'this Radeon'}"
        if arch == "gfx1200" and (
            name != "ltx-2.5"
            or torch.cuda.get_device_properties(index).total_memory < _GFX1200_MIN_BYTES
        ):
            return "on gfx1200 only for LTX-2.5 on the 16 GB card"
        if name in WAN_FAMILIES and arch not in WAN_ARCHS:
            return "Wan takes it on Ryzen AI Max only"
        return None
    if name in WAN_FAMILIES:
        return "Wan takes it on Ryzen AI Max only"
    return auto_bf16_when_resident_cap_reason(
        _SAME_DENOISER.get(name, name), tuple(torch.cuda.get_device_capability(index))
    )


def _timed_checks(index: int) -> bool:
    import torch

    from . import diffusion_int8_gemm
    return diffusion_int8_gemm.unlisted_arch(tuple(torch.cuda.get_device_capability(index)))


def _rdna() -> Any:
    import torch

    from .rocm_bf16 import is_rocm_torch

    if not is_rocm_torch(torch):
        return None
    from . import diffusion_native_w8a8_rdna

    return diffusion_native_w8a8_rdna


def _multiply_refusal(index: int) -> Optional[str]:
    rdna = _rdna()
    if rdna is not None:
        import torch
        with torch.inference_mode(False):
            ready = rdna.prepare(torch.device("cuda", index)) and not rdna._STATE.get("broken")
        return None if ready else "no INT8 kernels on this card"
    from . import diffusion_native_w8a8_cuda as cuda_rotq

    if cuda_rotq.eager_route_ready(index):
        _TILES.pop(index, None)
        return None
    _TILES[index] = own = cuda_rotq.eager_gemm_tile(index)
    return None if own[0] else "no INT8 kernels on this card"


def install(
    transformer: Any,
    family: Any,
    target: Any,
    *,
    requested: Optional[str] = None,
    families: Any = VIDEO_FAMILIES,
    types: Any = None,
    min_rows: int = MIN_ROWS,
    logger: Any = None,
) -> int:
    name = getattr(family, "name", None)
    if transformer is None or name not in families:
        return 0
    direct: tuple = ()
    builds = None
    start = checked = time.perf_counter()
    try:
        why = _refusal(family, target, requested)
        if not why and name in WAN_FAMILIES and _mean_bits(transformer) > _WAN_MAX_BITS:
            why = "the file has over 4 bits"
        marked = 0 if why else mark(transformer, name, types = types, min_rows = min_rows)
        if marked:
            from . import diffusion_gguf_rotq_triton as gguf_rotq

            index, linears = _card_index(target), _marked(transformer)
            radeon = _rdna() is not None
            builds = None if radeon else gguf_rotq.start_builds(linears, index)
            if builds is not None and _timed_checks(index):
                builds.shutdown(wait = True)  # a race on this card: no compile beside it
            why = _multiply_refusal(index)
            checked = time.perf_counter()
            if why:
                marked = 0
                unmark(transformer)
            elif not radeon:
                direct = gguf_rotq.prepare(linears, index, builds)
    except Exception as exc:  # noqa: BLE001 - a faster multiply only
        why, marked = f"{type(exc).__name__}: {exc}", 0
        unmark(transformer)
    if builds is not None:
        builds.shutdown(wait = False, cancel_futures = True)
    if logger is not None:
        if marked:
            logger.info(
                "diffusion.gguf_w8a8: %d GGUF linears multiply in INT8 (%s; %s; %s=0 keeps bf16)",
                marked,
                f"straight from {', '.join(direct)}" if direct else "unpacked to bf16 first",
                _multiply_name(target),
                GGUF_W8A8_ENV,
            )
            logger.info(
                "diffusion.gguf_w8a8: kernels ready in %.1f s (%.1f s of it the INT8 multiply's checks)",
                time.perf_counter() - start,
                checked - start,
            )
        else:
            logger.info("diffusion.gguf_w8a8: bf16 multiply kept (%s)", why or "no matching linear")
    return marked


def install_all(
    denoisers: list,
    family: Any,
    target: Any,
    *,
    logger: Any = None,
    **kwargs: Any,
) -> int:
    """Every denoiser multiplies in INT8, or none does."""
    counts = [install(dit, family, target, logger = logger, **kwargs) for dit in denoisers]
    if all(counts):
        return sum(counts)
    for dit, count in zip(denoisers, counts):
        if count:
            unmark(dit)
            if logger is not None:
                logger.info("diffusion.gguf_w8a8: bf16 multiply kept in both denoisers")
    return 0


def _multiply_name(target: Any) -> str:
    tile = _TILES.get(_card_index(target), _NO_TILE)[0]
    if tile:
        return f"Studio's INT8 kernel, checked exact, tile {tile}; compiled layers keep cuBLAS here"
    return "Studio's INT8 kernel, checked exact"


def _marked(transformer: Any) -> list:
    return [m for m in transformer.modules() if getattr(m, _MARK, 0)]


def whole(transformer: Any) -> bool:
    from .video_lora import LORAS_BAKED_ATTR
    return bool(getattr(transformer, _WHOLE, False)) and not getattr(
        transformer, LORAS_BAKED_ATTR, False
    )


def unmark(transformer: Any) -> None:
    setattr(transformer, _WHOLE, False)
    for module in _marked(transformer):
        setattr(module, _MARK, 0)


def mark(
    transformer: Any,
    family: str,
    *,
    types: Any = None,
    min_rows: int = MIN_ROWS,
) -> int:
    from diffusers.quantizers.gguf.utils import GGUFLinear

    from . import diffusion_native_w8a8_cuda as cuda_rotq
    from .diffusion_transformer_quant import (
        DEFAULT_MIN_LINEAR_FEATURES,
        TQ_INT8,
        convrot_fqns,
        convrot_spec_for_scheme,
        exclude_tokens_for_scheme,
        make_filter_fn,
    )

    group, suffixes = convrot_spec_for_scheme(TQ_INT8, family)
    if group not in (0, _GROUP):
        return 0
    wanted = make_filter_fn(DEFAULT_MIN_LINEAR_FEATURES, exclude_tokens_for_scheme(TQ_INT8, family))
    count = left = 0
    listed = set(convrot_fqns(transformer, wanted, group, suffixes)) if group else None
    for fqn, module in transformer.named_modules():
        if not (wanted(module, fqn) if listed is None else fqn in listed):
            continue
        if family in WAN_FAMILIES and not fqn.startswith("blocks."):
            continue  # the text projection would save no time
        on = (
            isinstance(module, GGUFLinear)
            and _packed(module, types)
            and cuda_rotq.shape_ok(module.in_features, _GROUP)
            and cuda_rotq.gemm_shape_ok(module.in_features, module.out_features)
        )
        if on:
            setattr(module, _MARK, max(1, int(min_rows)))
            count += 1
        else:
            left += 1
    for module in transformer.modules():
        _mark_shared(module)
        _fold_gelu(module)
    # Only LTX gains INT8 attention from being whole.
    setattr(transformer, _WHOLE, bool(count) and not left and family not in WAN_FAMILIES)
    return count


def _mean_bits(transformer: Any) -> float:
    """Bits per block weight as loaded: a renamed file's name can be wrong or name no type."""
    from diffusers.quantizers.gguf.utils import GGUFLinear

    linears = [
        m
        for n, m in transformer.named_modules()
        if n.startswith("blocks.") and isinstance(m, GGUFLinear)
    ]
    stored = sum(m.weight.numel() * m.weight.element_size() for m in linears)
    return 8 * stored / max(1, sum(m.in_features * m.out_features for m in linears))


def _packed(module: Any, types: Any) -> bool:
    """Block-quantised weights only: a BF16 / F16 GGUF was picked for its precision."""
    name = getattr(getattr(module.weight, "quant_type", None), "name", "")
    return name in types if types is not None else name.startswith(("Q", "IQ", "TQ"))


def _mark_shared(attn: Any) -> None:
    qkv = [getattr(attn, n, None) for n in ("to_q", "to_k", "to_v")]
    # A LoRA hands its input to the packed layer first.
    qkv = [getattr(m, "base_layer", m) for m in qkv]
    if not all(getattr(m, _MARK, 0) for m in qkv):
        return
    # the perturbed-attention processors call V first, K last
    last = 1 if "Perturbed" in type(getattr(attn, "processor", None)).__name__ else 2
    for i, module in enumerate(qkv):
        setattr(module, _KEEP, i != last)


@lru_cache(maxsize = 1)
def _gelu_class() -> Any:
    from diffusers.models.activations import GELU
    class Int8GELU(GELU):
        """The multiply applies the tanh GELU itself; a LoRA on proj keeps stock order, as its delta comes first."""

        def forward(self, hidden_states: Any) -> Any:
            proj = self.proj
            if not getattr(proj, _MARK, 0):
                return super().forward(hidden_states)
            setattr(proj, _GELU, True)
            try:
                out = proj(hidden_states)
                done = getattr(proj, _GELU) == "done"
            finally:
                setattr(proj, _GELU, False)
            return out if done else self.gelu(out)

    return Int8GELU


def _fold_gelu(module: Any) -> None:
    cls = _gelu_class()
    if (
        type(module) is cls.__base__
        and module.approximate == "tanh"
        and getattr(module.proj, _MARK, 0)
    ):
        module.__class__ = cls


def _card_ready(device: Any, shape: tuple) -> bool:
    rdna = _rdna()
    if rdna is not None:
        return rdna.enabled_for(device.index) and not rdna._STATE.get("broken")
    from . import diffusion_native_w8a8_cuda as cuda_rotq

    return (
        device.type == "cuda"
        and cuda_rotq.eager_ready(device.index)
        and bool(_TILES.get(device.index, _NO_TILE)[0] or cuda_rotq.gemm_enabled_for(device.index))
        and cuda_rotq.eager_shape_warm((device.index, *shape, "gguf"))
    )


def takes(module: Any, inputs: Any) -> bool:
    least = getattr(module, _MARK, 0)
    if not least:
        return False
    import torch

    from . import diffusion_native_w8a8_cuda as cuda_rotq
    from .diffusion_native_quant import _autocast_on

    rows = inputs.numel() // module.in_features
    # raw launches carry no autograd or autocast, and tracers miss them
    return not (
        inputs.dtype != torch.bfloat16
        or rows < least
        or (torch.is_grad_enabled() and inputs.requires_grad)
        or _autocast_on(inputs)
        or cuda_rotq.eager_traced()
        or not _card_ready(inputs.device, (rows, module.in_features, module.out_features))
    )


def packed_codes(weight: Any, quant_type: Any) -> Optional[tuple]:
    """(int8 [out, in], fp32 [out]) in the rotated basis, or None (then unpack the weight and use dense_codes)."""
    from .diffusion_gguf_rotq_triton import convert
    return convert(weight.as_tensor(), quant_type)


def dense_codes(dense: Any) -> tuple:
    rdna = _rdna()
    if rdna is None:
        from . import diffusion_native_w8a8_cuda as cuda_rotq
        codes, scale = cuda_rotq._launch(dense, _GROUP)
    else:
        codes, scale = rdna.rotq(dense, _GROUP)
    return codes, scale.reshape(-1)


def _input_codes(module: Any, inputs: Any) -> tuple:
    from .diffusion_gguf_rotq_triton import convert_rows

    held = getattr(_SLOT, "codes", None)
    if held is not None and held[0]() is inputs:
        codes = held[1][0]
        _STATE["shared"] += 1
    else:
        _SLOT.codes = held = None
        rows, rdna = inputs.reshape(-1, inputs.shape[-1]), _rdna()
        codes = convert_rows(rows) if rdna is None else rdna.rotq(rows, _GROUP)
    _SLOT.codes = None
    if getattr(module, _KEEP, False):
        kept = [codes]
        # frees the rows with their input if a clip ends early
        _SLOT.codes = (weakref.ref(inputs, lambda _ref: kept.clear()), kept)
    return codes


def multiply(module: Any, inputs: Any, codes: tuple, bias: Any) -> Any:
    from . import diffusion_native_w8a8_cuda as cuda_rotq

    _STATE["calls"] += 1
    weight, weight_scale = codes
    xq, xs = _input_codes(module, inputs)
    rdna = _rdna()
    if rdna is not None:  # its multiply has no GELU: Int8GELU applies it after
        out = rdna.w8a8_mm(xq, xs, weight, weight_scale, bias, inputs.dtype)
        return out.reshape(*inputs.shape[:-1], weight.shape[0])
    index = inputs.device.index
    tile, gelu = _TILES.get(index, _NO_TILE)
    act = 0
    if getattr(module, _GELU, False) and (gelu if tile else cuda_rotq._STATE["act"].get(index)):
        act = 1
        setattr(module, _GELU, "done")
        _STATE["gelu"] += 1
    out = _own_gemm(xq, weight, xs, weight_scale, bias, tile, act) if tile else None
    if out is None:
        out = cuda_rotq._gemm_launch(xq, weight, xs, weight_scale, bias, act = act)
    return out.reshape(*inputs.shape[:-1], weight.shape[0])


def _own_gemm(xq: Any, wq: Any, xs: Any, ws: Any, bias: Any, tile: tuple, act: int) -> Any:
    import torch

    from . import diffusion_int8_gemm as g8
    from .diffusion_native_w8a8_cuda import _log

    if bias is not None and bias.stride(-1) != 1:  # the kernel reads bias[col] unstrided
        bias = bias.contiguous()
    try:
        return g8._launch(xq, wq, xs.reshape(-1), ws, bias, tile, native = True, act = act)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - the card's own tile is dropped
        _TILES[xq.device.index] = _NO_TILE
        _log().warning("diffusion.gguf_w8a8: the INT8 multiply failed (%s); bf16 from here on", exc)
        return None


def call_count() -> int:
    return int(_STATE["calls"])
