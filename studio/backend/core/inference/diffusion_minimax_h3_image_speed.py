# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image speed levers; UNSLOTH_H3_IMAGE_SPEED=0 disables them all."""

from __future__ import annotations

import os
import types
from typing import Any, Optional

SPEED_ENV = "UNSLOTH_H3_IMAGE_SPEED"
COMPILE_ENV = "UNSLOTH_H3_IMAGE_COMPILE"
QK_ROPE_ENV = "UNSLOTH_H3_IMAGE_QK_ROPE"
STREAMED_GEMM_ENV = "UNSLOTH_H3_IMAGE_INT8_GEMM_STREAMED"
FP16_STRIDED_ENV = "UNSLOTH_H3_IMAGE_FP16_STRIDED"
RDNA_SHARED_QKV_ENV = "UNSLOTH_H3_IMAGE_RDNA_SHARED_QKV"
LEVERS_ATTR = "_unsloth_h3_speed_levers"
_RESIDENT_PLACEMENTS = ("resident", "dit_resident")


def speed_enabled() -> bool:
    return (os.environ.get(SPEED_ENV) or "1").strip().lower() not in ("0", "off", "false", "no")


def streamed_gemm_enabled() -> bool:
    return (os.environ.get(STREAMED_GEMM_ENV) or "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def fp16_strided_enabled() -> bool:
    return (os.environ.get(FP16_STRIDED_ENV) or "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def rdna_shared_qkv_enabled() -> bool:
    return (os.environ.get(RDNA_SHARED_QKV_ENV) or "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def compile_enabled() -> bool:
    return (os.environ.get(COMPILE_ENV) or "").strip().lower() in ("1", "on", "true", "yes")


def image_qk_rope_enabled(resident: bool = False) -> bool:
    """``resident`` is ignored: the op is bit-exact to the unfused math of its rounding."""
    value = (os.environ.get(QK_ROPE_ENV) or "").strip().lower()
    return value not in ("0", "off", "false", "no")


def _row_pads(transformer: Any) -> list:
    out = []
    for parent in transformer.modules():
        for leaf, child in list(parent._modules.items()):
            if type(child).__name__ == "H3ImageRowPad" and "inner" in child._modules:
                out.append((parent, leaf, child))
    return out


def _unwrap(pads: list, keep: Any = None) -> int:
    n = 0
    for parent, leaf, wrapper in pads:
        inner = wrapper._modules["inner"]
        if keep is not None and not keep(inner):
            continue
        setattr(parent, leaf, inner)
        n += 1
    return n


def _fuse_qkv(transformer: Any, logger: Any) -> int:
    """fuse_h3_qkv_ needs bare projections."""
    from .diffusion_minimax_h3_image import wrap_row_multiple
    from .video_minimax_h3_attn import fuse_h3_qkv_

    pads = [p for p in _row_pads(transformer) if p[1] in ("to_q", "to_k", "to_v")]
    _unwrap(pads)
    # A wrapper still holding the projection keeps its source alive until the pass ends (OOM at 32 GB).
    for _parent, _leaf, wrapper in pads:
        wrapper._modules.pop("inner", None)
    try:
        fused = fuse_h3_qkv_(transformer, logger = logger)
    finally:
        for parent, leaf, wrapper in pads:
            if leaf in parent._modules:
                wrapper._modules["inner"] = parent._modules[leaf]
                setattr(parent, leaf, wrapper)
    for parent, _leaf, _wrapper in pads:
        if getattr(parent, "fused_projections", False) and type(
            parent._modules.get("to_qkv")
        ).__name__ != ("H3ImageRowPad"):
            wrap_row_multiple(parent, ["to_qkv"])
    return fused


def _fused_gemm_serves(inner: Any) -> bool:
    from .diffusion_int8_gemm import _REC
    rec = inner.__dict__.get(_REC)
    return bool(rec is not None and rec[4])


def install_h3_image_speed(
    pipe: Any,
    plan: Any,
    device: Any,
    logger: Any = None,
    int8_policy: Any = None,
    attention_backend: Optional[str] = None,
) -> tuple:
    """Call after placement, before the first forward; returns the engaged names, never raises."""
    levers: list = []
    _rocm_miopen_immediate(device, logger)
    try:
        levers = _install(
            pipe,
            plan,
            device,
            logger,
            int8_policy,
            **({"attention_backend": attention_backend} if attention_backend else {}),
        )
    except Exception as exc:  # noqa: BLE001 - an optimisation: the stock path stays
        if logger is not None:
            logger.warning("diffusion.minimax_h3_image: speed levers skipped: %s", exc)
    out = tuple(levers)
    try:
        setattr(pipe, LEVERS_ATTR, out)
    except Exception:  # noqa: BLE001
        pass
    if logger is not None and out:
        logger.info("diffusion.minimax_h3_image: speed levers %s", ",".join(out))
    return out


def _on_rocm(device: Any) -> bool:
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch
        return (
            torch.device(device).type == "cuda"
            and is_rocm_torch(torch)
            and torch.cuda.is_available()
        )
    except Exception:  # noqa: BLE001
        return False


def _rocm_miopen_immediate(device: Any, logger: Any) -> bool:
    """Process-global, so not under the speed switch; must run before the first conv locks MIOpen's db path."""
    if not _on_rocm(device):
        return False
    try:
        from . import diffusion_rocm_miopen_db as rocm_miopen_db
        rocm_miopen_db.seed_process(device, logger)
    except Exception:  # noqa: BLE001 - MIOpen keeps its own db
        pass
    try:
        from .diffusion_speed import _enable_miopen_immediate
        return _enable_miopen_immediate(logger)
    except Exception:  # noqa: BLE001 - keep MIOpen's Find path
        return False


def _dit_streamer_keeps_parameters(pipe: Any) -> bool:
    from .diffusion_minimax_h3_image import ModuleListStreamer
    streamers = [
        s
        for s in getattr(pipe, "_unsloth_h3_streamers", None) or ()
        if getattr(s, "_unsloth_role", None) == "transformer"
    ]
    return bool(streamers) and not any(
        isinstance(s, ModuleListStreamer)
        and int(getattr(s, "streamed", 1) or 0) > 0
        and not getattr(s, "keeps_parameters", False)
        for s in streamers
    )


def int8_gemm_route(
    placement: Optional[str],
    *,
    fp16_contract: bool = False,
    keeps_parameters: bool = False,
    streamed_gemm: bool = True,
) -> Optional[str]:
    """``keeps_parameters``: the DiT streamer copies into the same parameters, or streams nothing."""
    if fp16_contract:
        return None
    if placement in _RESIDENT_PLACEMENTS:
        return "resident"
    if placement == "stream" and streamed_gemm and keeps_parameters:
        return "streamed"
    return None


def _install(
    pipe: Any,
    plan: Any,
    device: Any,
    logger: Any,
    int8_policy: Any = None,
    attention_backend: Optional[str] = None,
) -> list:
    import torch

    transformer = getattr(pipe, "transformer", None)
    if transformer is None or not speed_enabled():
        return []
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return []
    levers: list = []
    resident = getattr(plan, "placement", None) in _RESIDENT_PLACEMENTS
    from .diffusion_minimax_h3_image import FP16_CONTRACT_ATTR

    # fp16 loads rescale inside each int8 Linear; the fused bf16 kernels would bypass that.
    fp16_contract = bool(transformer.__dict__.get(FP16_CONTRACT_ATTR))
    if fp16_contract:
        resident = False
    route = int8_gemm_route(
        getattr(plan, "placement", None),
        fp16_contract = fp16_contract,
        keeps_parameters = getattr(plan, "placement", None) == "stream"
        and _dit_streamer_keeps_parameters(pipe),
        streamed_gemm = streamed_gemm_enabled(),
    )
    if resident and _fuse_qkv(transformer, logger):
        levers.append("h3_fused_qkv")
    if route in ("resident", "streamed"):
        from .diffusion_int8_gemm import ROTQ_WITHOUT_GEMM_ATTR
        transformer.__dict__[ROTQ_WITHOUT_GEMM_ATTR] = True
    if route == "resident":
        from . import diffusion_int8_gemm as int8_gemm
        if int8_gemm.install(transformer, logger):
            _unwrap(_row_pads(transformer), keep = _fused_gemm_serves)
            levers.append("h3_int8_gemm")
    elif route == "streamed":
        from . import diffusion_int8_gemm as int8_gemm
        if int8_gemm.install(transformer, logger, device = dev):
            _unwrap(_row_pads(transformer), keep = _fused_gemm_serves)
            levers.append("h3_int8_gemm_streamed")
    if not compile_enabled():
        # after the QKV merge (it reads only plain Linears)
        from . import diffusion_fp8_row_quant as fp8_row_quant
        if fp8_row_quant.install(transformer, device = dev, logger = logger):
            levers.append("fp8_row_quant")
    from .diffusion_attention import (
        apply_attention_backend,
        explicit_pick_fallback,
        select_attention_backend,
    )
    from .video_minimax_h3_attn import (
        STRIDED_ATTN_ENV,
        _enabled,
        h3_attention_backend,
        install_strided_attention,
        shared_qkv_count,
    )
    from .video_minimax_h3_qknorm import (
        ROUNDING_EAGER,
        rocm_qk_rope_enabled,
        video_qk_rope_rounding,
    )

    from .diffusion_minimax_h3_image import _module_dtype

    # The block stack's dtype: the fp32 embedders and heads come first in parameter order.
    dtype = _module_dtype(transformer, skip_fp32 = True)
    target = types.SimpleNamespace(device = dev.type, dtype = dtype, torch_device = str(dev))
    from .diffusion_minimax_h3_image import explicit_attention_pick

    # SageAttention is installed by the DiT blocks' own route (install_checkpoint_attention).
    pick = explicit_attention_pick(attention_backend)
    request = attention_backend if pick not in (None, "sage") else None
    backend = select_attention_backend(target, request, speed_active = True)
    try:
        backend = h3_attention_backend(backend, requested = request, target = target)
    except Exception:  # noqa: BLE001 - keep the generic pick
        pass
    fallback = explicit_pick_fallback(target, request, speed_active = True)
    if fallback is not None:
        try:
            fallback = h3_attention_backend(fallback, requested = None, target = target)
        except Exception:  # noqa: BLE001 - keep the generic pick
            pass
    # The generic shared QKV kernels bypass the fp16 contract; the native-default processor does not.
    strided = _enabled(STRIDED_ATTN_ENV) and (not fp16_contract or fp16_strided_enabled())
    engaged = apply_attention_backend(
        pipe,
        backend,
        logger = logger,
        target = target,
        fallback = fallback,
        strided_processors = strided,
        **({"requested": attention_backend} if pick is not None else {}),
        **({"int8_policy": int8_policy} if int8_policy is not None else {}),
    )
    if engaged:
        levers.append(f"attention={engaged}")
    from . import diffusion_int8_attention as int8_attention

    fused = engaged in ("_native_cudnn", "_native_flash")
    # fp16 cards have no fused kernel to pin: cuDNN / flash SDPA need sm80.
    native_default = (
        fp16_contract and not engaged and pick not in ("native", "sdpa") and not _on_rocm(dev)
    )
    rdna_qkv = False
    if (
        not (fused or native_default)
        and not fp16_contract
        and _on_rocm(dev)
        and rdna_shared_qkv_enabled()
    ):
        from .diffusion_minimax_h3_image_rdna import rdna_native_qkv
        rdna_qkv = rdna_native_qkv(transformer)
    int8_forced = int8_attention.mode(int8_policy) == "force"
    # ROCm: fused q/k norm + RoPE in eager rounding, so an exact kernel keeps stock's bytes.
    rocm_qk = (
        not (fused or native_default or int8_forced)
        and not fp16_contract
        and _on_rocm(dev)
        and str(dtype) == "torch.bfloat16"
        and image_qk_rope_enabled(resident)
        and rocm_qk_rope_enabled()
    )
    rocm_stock = rocm_qk and not rdna_qkv
    if (
        (fused or native_default or int8_forced or rdna_qkv or rocm_stock)
        and strided
        and install_strided_attention(
            transformer,
            logger = logger,
            qk_rope = image_qk_rope_enabled(resident)
            if (fused or native_default or rocm_qk)
            else False,
            qk_rope_rounding = ROUNDING_EAGER if rocm_qk else video_qk_rope_rounding(),
            **({"shared_qkv": False, "native_default": native_default} if fp16_contract else {}),
            **({"stock_dispatch": True} if rdna_qkv else {}),
            **({"stock_dispatch": True, "shared_qkv": False} if rocm_stock else {}),
        )
    ):
        levers.append("h3_strided_attn")
        from .video_minimax_h3_qknorm import qk_rope_enabled

        procs = [getattr(m, "processor", None) for m in transformer.modules()]
        if (
            image_qk_rope_enabled(resident)
            and qk_rope_enabled()
            and any(getattr(p, "_unsloth_qk_rope", False) for p in procs)
        ):
            levers.append("h3_qk_rope")
            if any(getattr(p, "_unsloth_qk_rope_once", False) for p in procs):
                levers.append("h3_qk_rope_once")
        if shared_qkv_count(transformer):
            levers.append("h3_shared_qkv_quant")
        if int8_forced and int8_attention.install_int8_attention(
            transformer,
            device = dev,
            dtype = dtype,
            force = True,
            logger = logger,
            **({"policy": int8_policy} if int8_policy is not None else {}),
        ):
            levers.append("h3_int8_attention")
    elif int8_forced and logger is not None:
        logger.info(
            "diffusion.minimax_h3_image: INT8 attention is On but kept off: the strided attention processors it "
            "routes through are off (%s)",
            f"{STRIDED_ATTN_ENV}=0"
            if not _enabled(STRIDED_ATTN_ENV)
            else f"{FP16_STRIDED_ENV}=0"
            if not strided
            else "no H3 attention module took them",
        )
    if not compile_enabled():
        from .video_minimax_h3_rowmod import install as install_row_mod
        if install_row_mod(transformer, logger = logger):
            levers.append("h3_row_mod")
            from .diffusion_minimax_h3_image_batch import install_batched_row_mod
            install_batched_row_mod(transformer)
    # The streamed GEMM keeps the swapped Linears' parameters, so the fused SwiGLU serves there too.
    if "h3_int8_gemm" in levers or "h3_int8_gemm_streamed" in levers:
        from .video_minimax_h3_ffn import install as install_ffn
        if install_ffn(transformer, device = dev, logger = logger):
            levers.append("h3_fused_swiglu")
    if resident and compile_enabled():
        compiled = 0
        for block in getattr(transformer, "transformer_blocks", ()):
            block.compile()
            compiled += 1
        if compiled:
            levers.append("h3_compiled")
    return levers


def speed_levers(pipe: Any) -> Optional[tuple]:
    return getattr(pipe, LEVERS_ATTR, None)
