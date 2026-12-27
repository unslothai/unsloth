# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Spatial Winograd F(4x4, 3x3) for the 3x3x3 convs of each Wan VAE decoder residual block on NVIDIA CUDA."""

from __future__ import annotations

import math
import os
import sys
import threading
import time
import weakref
from typing import Any, Optional

from .rocm_bf16 import is_rocm_torch

ENV = "UNSLOTH_VAE_WINOGRAD_CUDA"
WORKSPACE_ENV = "UNSLOTH_VAE_WINOGRAD_CUDA_WORKSPACE_MIB"
WORKSPACE_MIB = 256
# Peak extra memory over cuDNN must stay well under 1.5 GiB.
_MAX_WORKSPACE_MIB = 1024
_TRUE = ("1", "true", "yes", "on", "force")
_FALSE = ("0", "false", "no", "off")
_SOURCES = (
    "diffusion_vae_winograd.py",
    "diffusion_vae_winograd_kernels.py",
    "diffusion_vae_fused.py",
    "diffusion_race_timing.py",
)
# F(4x4, 3x3): L1 norm of each row of G (filter transform) and of B^T (input transform).
_G_L1 = (0.25, 0.5, 0.5, 7.0 / 24.0, 7.0 / 24.0, 1.0)
_B_L1 = (10.0, 10.0, 10.0, 6.0, 6.0, 10.0)
# fp16 bounds: largest input transform, then the GEMM product the filter scale enforces.
_U_MAX = 32768.0
_P_MAX = 32752.0
_V_MAX = 16384.0
_SCALE_EXP = 64
_MIN_TRITON = (3, 3)
_INT32_MAX = 2**31 - 1
_NT, _BC, _BK = 4, 64, 64
_W_BK, _W_BC = 4, 64

COUNTS: dict = {
    "routed": 0,
    "fallback_cold": 0,
    "fallback_shape": 0,
    "fallback_memory": 0,
    "fallback_error": 0,
}
_LOCK = threading.Lock()
_STATE: dict = {"mod": None, "import_error": None, "failed": None}
# (device index, dtype name) whose kernels ran in this process.
_WARM: set = set()
# (device index, dtype name, min H*W or None = cuDNN, act bound, deepest raced depth, shallower verdicts)
_ATTR = "_unsloth_wino_cuda"
# Kept outside the module so a deep copy never carries a source-card tensor.
_SCALES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_LAST_CALL: list = [0.0]
# Seeded replay: each load's routing is fixed at its first decode.
_LOAD_ATTR = "_unsloth_wino_load"
_LATCH_ATTR = "_unsloth_wino_latch"
_LOADS: list = [0]
_LOAD_WARM: dict = {}  # load number -> frozenset of (device index, dtype name) warm at the load's first decode
_LOAD_WARM_KEEP = 64
# Longest wait of the first decode for a returning process's cached warm-up.
LATCH_WARM_WAIT_S = 10.0


def mode() -> str:
    raw = (os.environ.get(ENV) or "").strip().lower()
    if raw in _FALSE:
        return "off"
    if raw in _TRUE:
        return "on"
    return "auto"


def disabled() -> bool:
    return mode() == "off"


def workspace_bytes() -> int:
    raw = (os.environ.get(WORKSPACE_ENV) or "").strip()
    try:
        mib = int(raw) if raw else WORKSPACE_MIB
    except ValueError:
        mib = WORKSPACE_MIB
    return max(16, min(_MAX_WORKSPACE_MIB, mib)) << 20


def reset_counts() -> None:
    for k in COUNTS:
        COUNTS[k] = 0


def _torch() -> Any:
    import torch
    return torch


def _triton_ok() -> bool:
    try:
        import re

        import triton

        m = re.match(r"(\d+)\.(\d+)", str(triton.__version__))
        return bool(m) and (int(m.group(1)), int(m.group(2))) >= _MIN_TRITON
    except Exception:  # noqa: BLE001
        return False


def kernels() -> Any:
    with _LOCK:
        if _STATE["mod"] is not None or _STATE["import_error"] is not None:
            return _STATE["mod"]
        try:
            if not _triton_ok():
                raise ImportError(f"Triton older than {_MIN_TRITON} or missing")
            from . import diffusion_vae_winograd_kernels as mod
        except Exception as exc:  # noqa: BLE001
            mod = None
            _STATE["import_error"] = repr(exc)[:300]
        _STATE["mod"] = mod
        return mod


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _dtype_name(dtype: Any) -> str:
    return str(dtype).replace("torch.", "")


def _index(device: Any) -> int:
    torch = _torch()
    return int(device.index) if device.index is not None else int(torch.cuda.current_device())


def act_bound(norm: Any) -> Optional[float]:
    """Bound on |silu(rms_norm(x))|: sqrt(C) * max|gamma| + max|beta|."""
    torch = _torch()
    gamma = getattr(norm, "gamma", None)
    scale = getattr(norm, "scale", None)
    if not torch.is_tensor(gamma) or scale is None:
        return None
    try:
        g = float(gamma.detach().abs().max().float())
        bias = getattr(norm, "bias", None)
        b = float(bias.detach().abs().max().float()) if torch.is_tensor(bias) else 0.0
        bound = float(scale) * g + b
    except Exception:  # noqa: BLE001
        return None
    return bound if math.isfinite(bound) and bound > 0 else None


def weight_scale(weight: Any, bound: float) -> Any:
    """(36, K) fp32 power-of-two filter scales: for |x| <= bound, every fp16 GEMM product stays <= _P_MAX."""
    torch = _torch()
    dev = weight.device
    amax = weight.detach().abs().amax(dim = (1, 2, 3, 4)).float()
    g = torch.tensor(_G_L1, device = dev, dtype = torch.float32)
    b = torch.tensor(_B_L1, device = dev, dtype = torch.float32)
    vb = (g[:, None] * g[None, :]).reshape(36, 1) * amax[None, :]
    ub = (b[:, None] * b[None, :]).reshape(36, 1) * float(bound)
    target = _P_MAX / (3 * weight.shape[1] * ub)
    # The scaled filter must fit fp16 (<= 2**14); a dead channel (vb 0) gets a finite scale.
    ratio = torch.minimum(target, torch.full_like(target, _V_MAX)) / vb.clamp_min(1e-30)
    return torch.exp2(torch.floor(torch.log2(ratio)).clamp_(-_SCALE_EXP, _SCALE_EXP)).contiguous()


def _plan(c: int, d: int, h: int, w: int, k: int, budget: int) -> tuple:
    """Returns (tile rows per band, tile columns, tile rows, workspace bytes)."""
    th, tw = _cdiv(h, 4), _cdiv(w, 4)
    per_tile = 36 * 2 * (d * c + k)  # fp16 transformed input + fp16 products of one tile
    rows = max(1, min(th, budget // max(1, per_tile * tw)))
    return rows, tw, th, rows * tw * per_tile


def workspace_for(
    x_shape: tuple,
    k: int,
    budget: Optional[int] = None,
) -> int:
    """Extra bytes beyond the output: band workspace plus the transformed filter."""
    _, c, d, h, w = x_shape
    budget = workspace_bytes() if budget is None else budget
    return _plan(c, d, h, w, k, budget)[3] + 36 * 3 * c * k * 2


def eligible(x: Any, weight: Any) -> bool:
    """Temporal padding must already be in x."""
    torch = _torch()
    try:
        if x.dim() != 5 or weight.dim() != 5 or x.shape[0] != 1 or x.shape[2] < 3:
            return False
        if tuple(weight.shape[2:]) != (3, 3, 3) or weight.shape[1] != x.shape[1]:
            return False
        if x.dtype not in (torch.bfloat16, torch.float16) or weight.dtype != x.dtype:
            return False
        if x.device.type != "cuda" or weight.device != x.device or is_rocm_torch(torch):
            return False
        if x.stride(1) != 1:
            return False
        _, c, d, h, w = x.shape
        k = weight.shape[0]
        if c % 8 or k % 8:
            return False
        # The kernels' tile / channel math is int32 (offsets are int64).
        if max(d * h * w * c, (d - 2) * h * w * k) > _INT32_MAX:
            return False
        return True
    except Exception:  # noqa: BLE001
        return False


def conv3d(
    x: Any,
    weight: Any,
    scale: Any,
    bias: Any = None,
    budget: Optional[int] = None,
    fp32_accum: bool = True,
) -> Any:
    """Equals F.conv3d(x, weight, bias, 1, (0, 1, 1)) for channels-last x, batch 1."""
    mod = kernels()
    if mod is None:
        raise RuntimeError("Winograd kernels unavailable: " + str(_STATE["import_error"]))
    # Triton launches on the current device; the products are scaled for cuBLAS fp32 accumulation.
    import contextlib

    with _on_card(x), _fp32_accumulation() if fp32_accum else contextlib.nullcontext():
        return _conv3d(mod, x, weight, scale, bias, budget)


def _on_card(t: Any) -> Any:
    import contextlib

    torch = _torch()
    dev = getattr(t, "device", None)
    return (
        torch.cuda.device(dev) if getattr(dev, "type", None) == "cuda" else contextlib.nullcontext()
    )


def _fp32_accumulation() -> Any:
    import contextlib

    if not hasattr(_torch().backends.cuda.matmul, "allow_fp16_accumulation"):
        return contextlib.nullcontext()  # torch < 2.7: cuBLAS always accumulates fp16 GEMMs in fp32
    try:
        from .diffusion_speed import fp16_accumulation_scope
    except Exception:  # noqa: BLE001
        torch = _torch()
        if getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False):
            raise
        return contextlib.nullcontext()
    return fp16_accumulation_scope(False)


def _conv3d(mod: Any, x: Any, weight: Any, scale: Any, bias: Any, budget: Optional[int]) -> Any:
    torch = _torch()
    _, c, d, h, w = x.shape
    k = weight.shape[0]
    do = d - 2
    budget = workspace_bytes() if budget is None else budget
    rows, tw, th, _ = _plan(c, d, h, w, k, budget)
    dev = x.device
    inv = (1.0 / scale).contiguous()
    v = torch.empty((36, k, 3 * c), device = dev, dtype = torch.float16)  # B^T of each mode's GEMM
    sw = weight.stride()
    mod._wino_weight[(_cdiv(k, _W_BK), _cdiv(c, _W_BC))](
        weight, scale, v, k, c, sw[0], sw[1], sw[2], sw[3], sw[4], 3 * c * k, BK = _W_BK, BC = _W_BC,
        num_warps = 4,
    )  # fmt: skip
    vt = v.transpose(1, 2)
    out = torch.empty((1, do, h, w, k), device = dev, dtype = x.dtype).permute(0, 4, 1, 2, 3)
    so, sx = out.stride(), x.stride()
    u = torch.empty((36, rows * tw, d * c), device = dev, dtype = torch.float16)
    has_bias = bias is not None
    for row0 in range(0, th, rows):
        n = min(rows, th - row0) * tw
        uu = u[:, :n]
        mod._wino_pack[(_cdiv(n, _NT), _cdiv(c, _BC), d)](
            x, uu, c, d, h, w, sx[2], sx[3], sx[4], tw, row0, n, uu.stride(0), uu.stride(1),
            NT = _NT, BC = _BC, num_warps = 4,
        )  # fmt: skip
        for f in range(do):
            p = torch.bmm(uu[:, :, f * c : (f + 3) * c], vt)
            mod._wino_unpack[(_cdiv(n, _NT), _cdiv(k, _BK))](
                p, inv, bias if has_bias else inv, out, k, h, w, tw, row0, n, p.stride(0), f,
                so[2], so[3], so[4], HAS_BIAS = has_bias, NT = _NT, BK = _BK, num_warps = 4,
            )  # fmt: skip
            del p
    return out


def _is_oom(exc: BaseException) -> bool:
    """Also covers out-of-memory errors raised by cuBLAS or Triton launches."""
    try:
        if isinstance(exc, _torch().cuda.OutOfMemoryError):
            return True
    except Exception:  # noqa: BLE001
        pass
    text = str(exc).lower()
    return "out of memory" in text or "alloc_failed" in text


def _compiling_or_capturing(torch: Any) -> bool:
    try:
        from .diffusion_compiling import is_compiling
        if is_compiling():
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return True


def bind(
    conv: Any,
    device: Any,
    dtype: Any,
    min_hw: Optional[int],
    bound: Optional[float],
    min_d: int = 3,
    shallower: tuple = (),
) -> None:
    """shallower must be deepest first; plain values only, since multi-GPU replicas deep-copy the conv."""
    more = tuple((int(d), None if hw is None else int(hw)) for d, hw in shallower)
    setattr(conv, _ATTR, (_index(device), _dtype_name(dtype), min_hw, bound, int(min_d), more))
    _SCALES.pop(conv, None)


def unbind(conv: Any) -> None:
    for attr in (_ATTR, _LOAD_ATTR, _LATCH_ATTR):
        if hasattr(conv, attr):
            delattr(conv, attr)
    _SCALES.pop(conv, None)


def _new_load(convs: Any) -> int:
    with _LOCK:
        _LOADS[0] += 1
        load = _LOADS[0]
    for conv in convs:
        try:
            setattr(conv, _LOAD_ATTR, load)
            if hasattr(conv, _LATCH_ATTR):
                delattr(conv, _LATCH_ATTR)
        except AttributeError:
            pass
    return load


def _await_cached_warm(key: tuple) -> None:
    """Bounded wait for a cached warm-up still in flight at the first decode, so routing ignores denoise time."""
    job = _JOB[0]
    if job is None or not job.fast or key in _WARM:
        return
    deadline = time.monotonic() + LATCH_WARM_WAIT_S
    while (
        key not in _WARM
        and _JOB[0] is job
        and job.fast
        and not job.cancelled
        and _STATE["failed"] is None
        and time.monotonic() < deadline
    ):
        time.sleep(0.02)


def _latched(conv: Any, load: int, verdict: Any, key: Optional[tuple]) -> tuple:
    """Returns (verdict, warm set), frozen at the conv's first call of the load."""
    latch = getattr(conv, _LATCH_ATTR, None)
    if latch is not None and latch[0] == load:
        return latch[1], latch[2]
    with _LOCK:
        warm = _LOAD_WARM.get(load)
    if warm is None:
        if key is not None:
            _await_cached_warm(key)
        with _LOCK:
            warm = _LOAD_WARM.get(load)
            if warm is None:
                warm = _LOAD_WARM[load] = frozenset(_WARM)
                _STATS["latched_loads"] = _STATS.get("latched_loads", 0) + 1
                while len(_LOAD_WARM) > _LOAD_WARM_KEEP:
                    _LOAD_WARM.pop(next(iter(_LOAD_WARM)))
    try:
        setattr(conv, _LATCH_ATTR, (load, verdict, warm))
    except AttributeError:
        pass
    return verdict, warm


def _scale_for(conv: Any, weight: Any, bound: float) -> Any:
    try:
        version = None if weight.is_inference() else weight._version
    except Exception:  # noqa: BLE001
        version = None
    key = (weight.data_ptr(), weight.device, weight.dtype, version, bound)
    cached = _SCALES.get(conv)
    if cached is not None and cached[0] == key:
        return cached[1]
    scale = weight_scale(weight, bound)
    _SCALES[conv] = (key, scale)
    return scale


def maybe_conv(
    conv: Any,
    x: Any,
    bias: Any = None,
) -> Any:
    """None means the caller runs cuDNN; x is already causally padded in time. Never raises."""
    bound_verdict = getattr(conv, _ATTR, None)
    load = getattr(conv, _LOAD_ATTR, None)
    if bound_verdict is None and load is None:
        return None
    torch = _torch()
    if _compiling_or_capturing(torch):
        return None  # before any host-side state: nothing here may be traced
    _LAST_CALL[0] = time.monotonic()  # a decode is running: the idle job waits
    m = mode()
    if m == "off" or _STATE["failed"] is not None:
        return None
    warm = _WARM
    if load is not None:
        # Verdicts raced or kernels warmed later serve the next load.
        try:
            key = (
                (_index(x.device), _dtype_name(x.dtype))
                if getattr(x.device, "type", None) == "cuda"
                else None
            )
        except Exception:  # noqa: BLE001
            key = None
        bound_verdict, warm = _latched(conv, load, bound_verdict, key)
        if bound_verdict is None:
            return None
    try:
        index, dname, min_hw, bound, min_d = bound_verdict[:5]
        if x.shape[2] < min_d:
            # A shallower call takes only a verdict raced at a depth it reaches.
            for d, hw in bound_verdict[5] if len(bound_verdict) > 5 else ():
                if x.shape[2] >= d:
                    min_hw, min_d = hw, d
                    break
        if bound is None or bound * 100.0 > _U_MAX:
            COUNTS["fallback_shape"] += 1
            return None
        if x.device.type != "cuda" or (_index(x.device), _dtype_name(x.dtype)) != (index, dname):
            return None
        if m == "auto" and (
            min_hw is None or x.shape[3] * x.shape[4] < min_hw or x.shape[2] < min_d
        ):
            return None
        if (
            tuple(conv.stride) != (1, 1, 1)
            or tuple(conv.dilation) != (1, 1, 1)
            or conv.groups != 1
            or not eligible(x, conv.weight)
            or torch.is_grad_enabled()
            and (
                x.requires_grad
                or conv.weight.requires_grad
                or (bias is not None and bias.requires_grad)
            )
        ):
            COUNTS["fallback_shape"] += 1
            return None
        if (index, dname) not in warm:
            COUNTS["fallback_cold"] += 1
            return None
        weight = conv.weight
        scale = _scale_for(conv, weight, bound)
        out = conv3d(x, weight, scale, bias)
    except Exception as exc:  # noqa: BLE001
        if _is_oom(exc):
            COUNTS["fallback_memory"] += 1
            return None
        COUNTS["fallback_error"] += 1
        _STATE["failed"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return None
    COUNTS["routed"] += 1
    return out


# Set on LTX-2.x decoder convs running fp16 on cards with fp16-only tensor cores (T4, RTX 20).
_LTX2_ATTR = "_unsloth_wino_ltx2"


def mark_ltx2(decoder: Any) -> int:
    torch = _torch()
    done = 0
    for module in decoder.modules():
        if isinstance(module, torch.nn.Conv3d) and tuple(module.kernel_size) == (3, 3, 3):
            setattr(module, _LTX2_ATTR, True)
            done += 1
    return done


def ltx2_conv(conv: Any, x: Any, bias: Any, padding: Any, bounded: bool) -> Any:
    """bounded: x is silu(rms_norm(...)), never above sqrt(C). None means the caller runs cuDNN."""
    load = getattr(conv, _LOAD_ATTR, None)
    if (
        not getattr(conv, _LTX2_ATTR, False)
        or load is None
        or mode() == "off"
        or _STATE["failed"] is not None
    ):
        return None
    torch = _torch()
    weight = conv.weight
    pad = tuple(padding)
    if (
        pad not in ((0, 1, 1), (0, 0, 0))
        or x.dtype != torch.float16
        or tuple(conv.stride) != (1, 1, 1)
        or tuple(conv.dilation) != (1, 1, 1)
        or conv.groups != 1
        or torch.is_grad_enabled()
        or _compiling_or_capturing(torch)
        or not eligible(x, weight)
    ):
        COUNTS["fallback_shape"] += 1
        return None
    key = (_index(x.device), "float16")
    if key not in _latched(conv, load, None, key)[1]:
        COUNTS["fallback_cold"] += 1
        return None
    try:
        if bounded:
            scale = _scale_for(conv, weight, float(x.shape[1]) ** 0.5)
        else:
            low, high = torch.aminmax(x)
            top = float(torch.maximum(-low, high))
            if not 0 < top * 100.0 <= _U_MAX:  # also NaN: the stock conv shows it
                COUNTS["fallback_shape"] += 1
                return None
            scale = weight_scale(weight, top)
        out = conv3d(x, weight, scale, bias)
        if pad == (0, 0, 0):  # the space halo is in x too
            out = out[..., 1:-1, 1:-1].contiguous(memory_format = torch.channels_last_3d)
    except Exception as exc:  # noqa: BLE001
        if _is_oom(exc):
            COUNTS["fallback_memory"] += 1
            return None
        COUNTS["fallback_error"] += 1
        _STATE["failed"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return None
    COUNTS["routed"] += 1
    return out


def resblock_convs(vae: Any) -> list:
    """(conv, norm) of both causal convs in every decoder residual block, in module order."""
    from . import diffusion_vae_fused as fused

    decoder = getattr(vae, "decoder", None)
    out: list = []
    if decoder is None:
        return out
    for m in decoder.modules():
        if type(m).__name__.endswith("ResidualBlock") and fused._wan_resblock_fusable(m):
            for conv, norm in ((m.conv1, m.norm1), (m.conv2, m.norm2)):
                if tuple(getattr(conv, "kernel_size", ())) == (3, 3, 3):
                    out.append((conv, norm))
    return out


def stage_shapes(vae: Any, width: int, height: int, frames_per_call: int) -> dict:
    """Maps id(conv) to its (C, D, H, W, K) in a width x height decode with frames_per_call latent frames per call."""
    from . import diffusion_vae_fused as fused

    decoder = getattr(vae, "decoder", None)
    cfg = getattr(vae, "config", None)
    try:
        get = cfg.get if hasattr(cfg, "get") else lambda k, d = None: getattr(cfg, k, d)
        spatial = int(get("scale_factor_spatial", None) or 8)
    except Exception:  # noqa: BLE001
        spatial = 8
    if decoder is None:
        return {}
    h, w, t = height // spatial, width // spatial, max(1, int(frames_per_call))
    wanted = {id(c) for c, _ in resblock_convs(vae)}
    shapes: dict = {}
    for m in decoder.modules():
        if fused._wan_resample_ok(m):
            h, w = h * 2, w * 2
            if m.mode == "upsample3d":
                t *= 2
        elif id(m) in wanted:
            shapes[id(m)] = (int(m.in_channels), t + 2, h, w, int(m.out_channels))
    return shapes


# (width, height); the smaller sets how far down the verdict reaches.
RACE_SIZES = ((832, 480), (1280, 704))
_MARGIN = 0.03
# Winograd error vs fp64 may be at most this many times cuDNN's, or under the absolute floor.
_ERR_RATIO = 4.0
_ERR_FLOOR = 6e-3
_CHECK = (4, 24, 40)  # (D, H, W) of the accuracy slice
_FREE_SLACK = 1.25
_STORE: list = [None]
_STATS: dict = {
    "races": 0,
    "stored_hits": 0,
    "stored": 0,
    "skipped": 0,
    "errors": 0,
    "warmed": 0,
    "fast_warms": 0,
    "warm_ms": None,
    "latched_loads": 0,
    "last": {},
}


def _cudnn_extra() -> dict:
    torch = _torch()
    try:
        cudnn = torch.backends.cudnn.version()
    except Exception:  # noqa: BLE001
        cudnn = None
    try:
        from .video_vae_untiled import PAIR_FRAMES_ENV
    except Exception:  # noqa: BLE001
        PAIR_FRAMES_ENV = "UNSLOTH_VIDEO_VAE_WAN_PAIR_FRAMES"
    # Beyond the card / driver / toolchain fingerprint, the band workspace and raced depth change a verdict.
    return {
        "cudnn": cudnn,
        "workspace_mib": workspace_bytes() >> 20,
        "pair_frames": (os.environ.get(PAIR_FRAMES_ENV) or "").strip().lower(),
    }


def _store() -> Any:
    if _STORE[0] is None:
        from .diffusion_probe_cache import Namespace
        _STORE[0] = Namespace("vae_winograd_cuda", _SOURCES, extra = _cudnn_extra)
    return _STORE[0]


def _skey(dtype: Any, c: int, d: int, h: int, w: int, k: int) -> str:
    return f"wan|{_dtype_name(dtype)}|{c}x{k}|d{d}|{h}x{w}"


class RaceAborted(Exception):
    """A request arrived: the shape in flight is dropped and re-raced in a later idle spell."""


def _input(c: int, d: int, h: int, w: int, device: Any, dtype: Any, seed: int) -> Any:
    torch = _torch()
    g = torch.Generator(device = device).manual_seed(seed)
    # Drawn in dtype and activated in place: fp32 copies could OOM past race_one's free-memory check.
    x = torch.randn((1, d, h, w, c), generator = g, device = device, dtype = dtype)
    return torch.nn.functional.silu(x, inplace = True).permute(0, 4, 1, 2, 3)


def _rel_l2(y: Any, ref: Any) -> float:
    return float((y.double() - ref).norm() / ref.norm().clamp_min(1e-30))


def race_one(
    conv: Any,
    norm: Any,
    shape: tuple,
    device: Any,
    dtype: Any,
    abort: Any = None,
) -> dict:
    torch = _torch()
    F = torch.nn.functional
    c, d, h, w, k = shape
    bound = act_bound(norm)
    # Detached so an offload hook swapping the parameter to the host cannot move the timed tensor.
    weight = conv.weight.detach()
    if bound is None or bound * 100.0 > _U_MAX:
        return {"winograd": False, "reason": f"input bound {bound} too large for fp16 transforms"}
    if weight.device != device or weight.dtype != dtype:
        weight = weight.detach().to(device = device, dtype = dtype)
    if not eligible(_input(c, 3, 4, 4, device, dtype, 0), weight):
        return {"skip": "not eligible"}  # never stored: a layout question, not a measured verdict
    scale = weight_scale(weight, bound)
    pad = (0, 1, 1)
    cd, ch, cw = _CHECK
    xs = _input(c, cd, ch, cw, device, dtype, 7)
    from .diffusion_speed import cudnn_benchmark_scope

    with cudnn_benchmark_scope(False):
        ref = F.conv3d(xs.double(), weight.double(), None, 1, pad)
        y_c = F.conv3d(xs, weight, None, 1, pad)
    y_w = conv3d(xs, weight, scale)
    finite = bool(torch.isfinite(y_w).all())
    err_c, err_w = _rel_l2(y_c, ref), _rel_l2(y_w, ref)
    del xs, ref, y_c, y_w
    # a non-finite cuDNN error must not wave any candidate through the ratio test
    acc_ok = finite and (
        err_w <= _ERR_FLOOR or (math.isfinite(err_c) and err_w <= _ERR_RATIO * err_c)
    )
    rec: dict = {"err": {"cudnn": err_c, "winograd": err_w}, "finite": finite, "accurate": acc_ok}
    _WARM.add((_index(device), _dtype_name(dtype)))  # every kernel has now run in this process
    if not acc_ok:
        rec["winograd"] = False
        return rec
    el = torch.empty((), dtype = dtype).element_size()
    need = int(
        ((d * c + (d - 2) * k) * h * w * el + workspace_for((1, c, d, h, w), k)) * _FREE_SLACK
    )
    from .diffusion_memory import cuda_mem_get_info

    free, _ = cuda_mem_get_info(device)
    if free < need:
        return {"skip": f"free {free >> 20} MiB < {need >> 20} MiB"}
    x = _input(c, d, h, w, device, dtype, 11)
    with cudnn_benchmark_scope(
        False
    ):  # A Wan render holds this scope, so the race times the serving algorithm.
        ms = _time_arms(torch, F, x, weight, scale, pad, device, abort)
    del x
    if not getattr(ms, "steady", True):  # another load on the card: raced again after a later load
        return {"skip": "timings disagree"}
    rec["ms"] = {nm: round(v, 4) for nm, v in ms.items()}
    rec["winograd"] = bool(ms["winograd"] < ms["cudnn"] * (1.0 - _MARGIN))
    return rec


def _time_arms(
    torch: Any, F: Any, x: Any, weight: Any, scale: Any, pad: tuple, device: Any, abort: Any
) -> dict:
    def cudnn() -> Any:
        return F.conv3d(x, weight, None, 1, pad)

    def wino() -> Any:
        return conv3d(x, weight, scale)

    def check() -> None:
        if abort is not None and abort():
            raise RaceAborted

    from .diffusion_race_timing import time_arms

    return time_arms(
        {"cudnn": cudnn, "winograd": wino},
        stream = torch.cuda.current_stream(device),
        check = check,
    )


def _verdict_min_hw(results: dict) -> Optional[int]:
    """Min H*W from which all raced sizes won (halved if the smallest raced one); None if the largest did not win."""
    sizes = sorted(results)  # H*W ascending
    if not sizes or not results[sizes[-1]]:
        return None
    lo = sizes[-1]
    for hw in reversed(sizes):
        if not results[hw]:
            break
        lo = hw
    return lo // 2 if lo == sizes[0] else lo


def _frames_per_call(device: Any) -> int:
    try:
        from .video_vae_untiled import _pair_frames_enabled
        return 2 if _pair_frames_enabled(device) else 1
    except Exception:  # noqa: BLE001
        return 1


def _race_device(vae: Any, pipe: Any = None) -> tuple:
    """(card, dtype) the decoder runs on; the pipeline's execution card when offload parks the weights on the host."""
    torch = _torch()
    try:
        w = next(p for p in vae.decoder.parameters() if p.is_floating_point())
    except Exception:  # noqa: BLE001
        return None, None
    if w.device.type == "cuda":
        return w.device, w.dtype
    dev = getattr(pipe, "_execution_device", None) if pipe is not None else None
    try:
        dev = torch.device(dev) if dev is not None else None
    except Exception:  # noqa: BLE001
        dev = None
    if dev is None or dev.type != "cuda" or w.device.type == "meta":
        return None, None
    # an unindexed "cuda" names the load thread's current card: pin it, the idle race runs on another thread
    return (dev if dev.index is not None else torch.device("cuda", _index(dev))), w.dtype


def _plan_race(
    vae: Any,
    out: dict,
    pipe: Any = None,
) -> Optional[tuple]:
    """(device, dtype, card, {skey: [shape, [(conv, norm)], hw]}), or None with the reason in out["skip"]."""
    torch = _torch()
    if disabled():
        out["skip"] = "UNSLOTH_VAE_WINOGRAD_CUDA=0"
        return None
    if vae is None or type(vae).__name__ != "AutoencoderKLWan" or not torch.cuda.is_available():
        out["skip"] = "not a CUDA Wan VAE"
        return None
    if is_rocm_torch(torch):
        out["skip"] = "ROCm has its own conv3d router"
        return None
    if not getattr(vae, "_unsloth_vae_fused_installed", 0):
        out["skip"] = "VAE not fused"
        return None
    device, dtype = _race_device(vae, pipe)
    if device is None or dtype not in (torch.bfloat16, torch.float16):
        out["skip"] = "VAE not bf16 / fp16 on a CUDA card"
        return None
    if kernels() is None:
        out["skip"] = "no Triton: " + str(_STATE["import_error"])
        return None
    convs = resblock_convs(vae)
    if not convs:
        out["skip"] = "no residual 3x3x3 convs"
        return None
    # A paired-frame card still decodes some single latent frames (tiled, split, trailing odd): race both depths.
    fpcs = (2, 1) if _frames_per_call(device) == 2 else (1,)
    plan: dict = {}
    for fpc in fpcs:
        for width, height in RACE_SIZES:
            shapes = stage_shapes(vae, width, height, fpc)
            for conv, norm in convs:
                shape = shapes.get(id(conv))
                if shape is None:
                    continue
                c, d, h, w, k = shape
                entry = plan.setdefault(_skey(dtype, c, d, h, w, k), [shape, [], h * w])
                if (conv, norm) not in entry[1]:
                    entry[1].append((conv, norm))
    return device, dtype, f"cuda:{_index(device)}", plan


def _class_key(shape: tuple) -> tuple:
    return (shape[0], shape[4])  # (C_in, C_out): one verdict per conv class, across raced sizes


def _apply(plan: dict, records: dict, device: Any, dtype: Any) -> dict:
    """Bind verdicts per conv and depth; a depth with any unmeasured planned size stays on cuDNN."""
    per_conv: dict = {}  # id(conv) -> [conv, norm, class, {depth: [{hw: won}, unmeasured]}]
    for skey, (shape, pairs, hw) in plan.items():
        rec = records.get(skey)
        won = (
            rec["winograd"]
            if isinstance(rec, dict) and isinstance(rec.get("winograd"), bool)
            else None
        )
        for conv, norm in pairs:
            entry = per_conv.setdefault(id(conv), [conv, norm, _class_key(shape), {}])
            reg = entry[3].setdefault(shape[1], [{}, False])
            if won is None:
                reg[1] = True
            else:
                reg[0][hw] = (
                    reg[0].get(hw, True) and won
                )  # two raced shapes of one area: both must win
    by_class: dict = {}
    for conv, norm, cls, depths in per_conv.values():
        verdicts = {
            d: None if unmeasured else _verdict_min_hw(res)
            for d, (res, unmeasured) in depths.items()
        }
        order = sorted(verdicts.items(), reverse = True)  # deepest first
        (min_d, min_hw), more = order[0], tuple(order[1:])
        bind(conv, device, dtype, min_hw, act_bound(norm), min_d, more)
        for d, hw in verdicts.items():
            by_class.setdefault(cls, {}).setdefault(d, set()).add(hw)

    def one(hws: set) -> Any:
        return (
            next(iter(hws))
            if len(hws) == 1
            else tuple(sorted(hws, key = lambda h: -1 if h is None else h))
        )

    return {
        cls: one(next(iter(v.values())))
        if len(v) == 1
        else {f"d{d}": one(hw) for d, hw in sorted(v.items())}
        for cls, v in by_class.items()
    }


def _any_winograd(verdicts: dict) -> bool:
    def won(v: Any) -> bool:
        if isinstance(v, dict):
            return any(won(h) for h in v.values())
        if isinstance(v, tuple):
            return any(h is not None for h in v)
        return v is not None

    return any(won(v) for v in verdicts.values())


def _bind_ltx2(vae: Any, pipe: Any, out: dict, logger: Any, start: bool) -> bool:
    """LTX-2 needs no race: build or load its kernels now, not in the first decode. False: not a marked decoder."""
    parts = getattr(getattr(vae, "decoder", None), "modules", tuple)
    convs = [m for m in parts() if getattr(m, _LTX2_ATTR, False)]
    if not convs:
        return False
    if disabled() or kernels() is None:
        out["skip"] = "off or no Triton"
        return True
    device, dtype = _race_device(vae, pipe)
    if device is None or dtype != _torch().float16:
        out["skip"] = "VAE not fp16 on a CUDA card"
        return True
    _new_load(convs)
    if (_index(device), _dtype_name(dtype)) not in _WARM:
        card = f"cuda:{_index(device)}"
        job = queue_idle(device, dtype, card, {}, {}, [], logger, start, fast = True)
        out["queued"] = job is not None
    return True


def bind_at_load(
    pipe_or_vae: Any,
    logger: Any = None,
    start: bool = True,
) -> dict:
    """Bind stored verdicts and queue an idle job for the rest; never races or compiles on the load thread."""
    vae = getattr(pipe_or_vae, "vae", None) or pipe_or_vae
    # The pipeline names the execution card when offload parks the VAE on the host.
    pipe = pipe_or_vae if vae is not pipe_or_vae else None
    out: dict = {"shapes": {}}
    try:
        if _bind_ltx2(vae, pipe, out, logger, start):
            return out
        planned = _plan_race(vae, out, pipe) if pipe is not None else _plan_race(vae, out)
        if planned is None:
            for conv, _ in resblock_convs(vae) if vae is not None else ():
                unbind(conv)
            return out
        device, dtype, card, plan = planned
        _new_load({id(conv): conv for _, pairs, _ in plan.values() for conv, _ in pairs}.values())
        records: dict = {}
        missing = []
        for skey in plan:
            try:
                stored = _store().get(card, skey)
            except Exception:  # noqa: BLE001
                stored = None
            if isinstance(stored, dict) and isinstance(stored.get("winograd"), bool):
                _STATS["stored_hits"] += 1
                records[skey] = stored
                out["shapes"][skey] = dict(stored, source = "stored")
            elif mode() == "on":
                out["shapes"][skey] = {"source": "forced on: not raced"}
            else:
                missing.append(skey)
                out["shapes"][skey] = {"source": "queued for an idle race"}
        out["verdicts"] = {
            f"{c}x{k}": v for (c, k), v in _apply(plan, records, device, dtype).items()
        }
        need_warm = (_index(device), _dtype_name(dtype)) not in _WARM and _any_winograd(
            out["verdicts"]
        )
        # Cached kernels only need loading: warm now, as the first clip may leave no idle spell to wait for.
        fast = (
            not missing
            and (_index(device), _dtype_name(dtype)) not in _WARM
            and (need_warm or mode() == "on")
            and _kernels_cached(card, dtype)
        )
        if fast:
            out["warm"] = "now: kernels cached"
        if missing or need_warm or mode() == "on":
            out["queued"] = (
                queue_idle(device, dtype, card, plan, records, missing, logger, start, fast)
                is not None
            )
        _STATS["last"] = out
        _log(logger, out)
    except Exception as exc:  # noqa: BLE001
        _STATS["errors"] += 1
        out["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return out


def warm(device: Any, dtype: Any) -> None:
    import contextlib

    torch = _torch()
    # Own stream: the sync waits for these launches only, not for a render queued on the card.
    stream = torch.cuda.Stream(device = device) if getattr(device, "type", None) == "cuda" else None
    with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
        x = _input(16, 3, 8, 8, device, dtype, 1)
        g = torch.Generator(device = device).manual_seed(
            2
        )  # never the global RNG: this runs beside renders
        w = (
            torch.randn((16, 16, 3, 3, 3), generator = g, device = device, dtype = torch.float32)
            .mul_(0.05)
            .to(dtype)
        )
        scale = weight_scale(w, 4.0)
        # No fp32 accumulation scope: its flag is process-wide and this runs beside renders.
        conv3d(x, w, scale, fp32_accum = False)
        # bias variant of unpack: a biased call never compiles
        conv3d(x, w, scale, w[:, 0, 0, 0, 0].contiguous(), fp32_accum = False)
    if stream is not None:
        stream.synchronize()
    _WARM.add((_index(device), _dtype_name(dtype)))
    _STATS["warmed"] += 1


IDLE_S = 10.0
_POLL_S = 0.25
# A cached-kernel warm-up held off by CUDA graph captures this many polls falls back to the idle wait.
_FAST_TRIES = 40
_JOB: list = [None]
_KERNEL_NAMES = ("_wino_weight", "_wino_pack", "_wino_unpack")


def _warm_key(dtype: Any) -> str:
    return f"warm|{_dtype_name(dtype)}"


def _prepare_triton() -> None:
    """Triton's per-process CPU work, done before the capture hold to keep that hold short."""
    try:
        from triton.runtime.cache import triton_key
        triton_key()
        import triton.experimental.gluon  # noqa: F401
    except Exception:  # noqa: BLE001 - an older Triton: the warm-up pays it under the hold
        pass


def _triton_setup() -> dict:
    """What decides a Triton cache hit beyond the sources."""
    from .diffusion_vae_prebuild import _triton_cache_dir
    return {
        "cache_dir": _triton_cache_dir(),
        "env": sorted([k, v] for k, v in os.environ.items() if k.startswith("TRITON_")),
    }


def _kernel_files(index: Optional[int] = None) -> Optional[list]:
    """Triton cache files of every kernel launched on this card; None if a kernel never ran there or has no files."""
    mod = kernels()
    if mod is None:
        return None
    files: set = set()
    for name in _KERNEL_NAMES:
        fn = getattr(mod, name, None)
        caches = getattr(fn, "device_caches", None)
        tables = (
            [e[0] for d, e in list(caches.items()) if index is None or d == index]
            if caches is not None
            else list((getattr(fn, "cache", None) or {}).values())
        )
        found = [
            str(path)
            for table in tables
            for compiled in dict(table).values()
            for path in (getattr(compiled, "metadata_group", None) or {}).values()
        ]
        if not found:
            return None
        files.update(found)
        # Triton finds an entry through its __grp__ manifest
        files.update(
            os.path.join(os.path.dirname(f), "__grp__" + os.path.basename(f))
            for f in found
            if f.endswith(".json")
        )
    return sorted(files)


def _kernels_cached(card: str, dtype: Any) -> bool:
    """True when an earlier process warmed these kernels with this Triton setup and their files still exist."""
    try:
        if os.environ.get("TRITON_ALWAYS_COMPILE", "0") not in ("", "0"):
            return False
        rec = _store().get(card, _warm_key(dtype))
        if not isinstance(rec, dict) or rec.get("triton") != _triton_setup():
            return False
        files = rec.get("files")
        return bool(files) and all(isinstance(f, str) and os.path.isfile(f) for f in files)
    except Exception:  # noqa: BLE001
        return False


def _note_cached(
    card: str,
    dtype: Any,
    device: Any = None,
) -> None:
    try:
        if _kernels_cached(card, dtype):
            return
        files = _kernel_files(None if device is None else _index(device))
        if files and all(os.path.isfile(f) for f in files):
            _store().put(card, _warm_key(dtype), {"files": files, "triton": _triton_setup()})
    except Exception:  # noqa: BLE001
        pass


class _IdleJob:
    def __init__(
        self,
        device,
        dtype,
        card,
        plan,
        records,
        missing,
        logger,
        fast = False,
    ) -> None:
        self.fast = bool(fast)
        self.device = device
        self.dtype = dtype
        self.card = card
        self.plan = plan
        self.records = records
        self.left = list(missing)
        self.logger = logger
        self.cancelled = False
        self.aborts = 0
        self.done: dict = {}
        self.thread: Optional[threading.Thread] = None


def _device_scope(device: Any) -> Any:
    import contextlib
    torch = _torch()
    return (
        torch.cuda.device(device) if isinstance(device, torch.device) else contextlib.nullcontext()
    )


def _busy() -> bool:
    """Studio busy, or the VAE fold race has work left: two idle races must never time one card at once."""
    from . import diffusion_vae_fold_race as fold_race

    if fold_race.studio_busy():
        return True
    job = fold_race._JOB[0]
    return (
        job is not None
        and not getattr(job, "cancelled", False)
        and bool(getattr(job, "left", None))
    )


def _wait_idle(job: _IdleJob) -> bool:
    from . import diffusion_vae_fold_race as fold_race

    quiet_since: Optional[float] = None
    while not job.cancelled:
        now = time.monotonic()
        if _busy():
            quiet_since = None
        elif quiet_since is None:
            quiet_since = now
        elif now - max(quiet_since, fold_race._last_request(), _LAST_CALL[0]) >= IDLE_S:
            return True
        time.sleep(_POLL_S)
    return False


def _empty_cache_outside_capture() -> None:
    """empty_cache is process-wide: skipped while a CUDA graph records anywhere."""
    try:
        from .diffusion_cuda_graph import empty_cache_synced, run_if_capture_idle
        run_if_capture_idle(empty_cache_synced)
    except Exception:  # noqa: BLE001 - memory hand-back is best effort
        pass


def _release_job(job: _IdleJob) -> None:
    """Drops the (conv, norm) references so the idle-job slot does not pin an unloaded VAE."""
    with _LOCK:
        if _JOB[0] is job:
            _JOB[0] = None
    job.plan = {}


def run_idle_job(job: _IdleJob) -> None:
    """Warm first, then one shape per idle spell; GPU work holds CUDA graph captures off this card."""
    torch = _torch()
    abort = lambda: job.cancelled or _busy()  # noqa: E731
    from .diffusion_cuda_graph import hold_device_off_capture

    try:
        key = (_index(job.device), _dtype_name(job.dtype))
        tries = 0
        if job.fast:
            _prepare_triton()
        while key not in _WARM and not job.cancelled:
            if not job.fast and not _wait_idle(job):
                return
            try:
                with hold_device_off_capture(key[0]) as safe:
                    if not safe:
                        # a capture records on this card: retry shortly (cached kernels), else in a later idle spell
                        tries += 1
                        job.fast = job.fast and tries < _FAST_TRIES
                        if job.fast:
                            time.sleep(_POLL_S)
                        continue
                    t0 = time.perf_counter()
                    with torch.no_grad(), _device_scope(job.device):
                        warm(job.device, job.dtype)
                    _STATS["warm_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                    _STATS["fast_warms"] += int(job.fast)
            except Exception as exc:  # noqa: BLE001 - kernels that cannot run: cuDNN for good
                if _is_oom(
                    exc
                ):  # a full card, not a broken kernel: retry at idle, else the next load does
                    _STATS["skipped"] += 1
                    if job.fast:
                        job.fast = False
                        continue
                    return
                _STATE["failed"] = f"warm-up {type(exc).__name__}: {str(exc)[:160]}"
                _STATS["errors"] += 1
                return
            if key in _WARM:
                _note_cached(job.card, job.dtype, job.device)
        while job.left and not job.cancelled:
            if not _wait_idle(job):
                return
            skey = job.left[0]
            shape, pairs, _ = job.plan[skey]
            conv, norm = pairs[0]
            try:
                with hold_device_off_capture(key[0]) as safe:
                    if not safe:
                        raise RaceAborted
                    with torch.no_grad(), _device_scope(job.device):
                        rec = race_one(conv, norm, shape, job.device, job.dtype, abort)
                        if "winograd" in rec and not job.cancelled:
                            # publishing reads the norms' device tensors (act_bound): keep it inside the hold
                            job.records[skey] = rec
                            _apply(job.plan, job.records, job.device, job.dtype)
            except RaceAborted:
                job.aborts += 1
                continue
            except Exception as exc:  # noqa: BLE001
                if _is_oom(exc):
                    rec = {"skip": "out of memory"}  # never stored
                else:
                    _STATS["errors"] += 1
                    rec = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
            finally:
                _empty_cache_outside_capture()
            job.left.pop(0)
            if job.cancelled:
                return
            if "winograd" in rec:
                _STATS["races"] += 1
                if _store().put(job.card, skey, rec):
                    _STATS["stored"] += 1
            else:
                _STATS["skipped"] += 1
            job.done[skey] = rec
        if job.done:
            _log(job.logger, {"shapes": job.done, "aborts": job.aborts, "idle": True})
    except Exception as exc:  # noqa: BLE001
        _STATS["errors"] += 1
        job.done["error"] = repr(exc)[:200]
    finally:
        _release_job(job)


def queue_idle(
    device,
    dtype,
    card,
    plan,
    records,
    missing,
    logger = None,
    start: bool = True,
    fast: bool = False,
) -> Optional[_IdleJob]:
    try:
        job = _IdleJob(device, dtype, card, plan, records, missing, logger, fast)
        cancel_idle()
        with _LOCK:
            _JOB[0] = job
        if start:
            job.thread = threading.Thread(
                target = run_idle_job, args = (job,), name = "unsloth-vae-winograd-race", daemon = True
            )
            job.thread.start()
        return job
    except Exception:  # noqa: BLE001
        return None


def cancel_idle(timeout: float = 0.0) -> None:
    with _LOCK:
        job, _JOB[0] = _JOB[0], None
    if job is None:
        return
    job.cancelled = True
    thread = job.thread
    if timeout > 0 and thread is not None and thread is not threading.current_thread():
        thread.join(timeout)


def _log(logger: Any, out: dict) -> None:
    if logger is None:
        return
    parts = []
    for k, r in out.get("shapes", {}).items():
        if "winograd" in r:
            parts.append(
                f"{k}: {'winograd' if r['winograd'] else 'cudnn'} ({r.get('source', 'raced')}, ms {r.get('ms')})"
            )
        else:
            parts.append(
                f"{k}: none ({r.get('skip') or r.get('error') or r.get('reason') or r.get('source')})"
            )
    try:
        logger.info(
            "diffusion.vae_winograd: %s%s",
            "measured while idle: " if out.get("idle") else "",
            "; ".join(parts) or out.get("skip") or "nothing to do",
        )
    except Exception:  # noqa: BLE001
        pass


def report() -> dict:
    job = _JOB[0]
    return {
        "mode": mode(),
        "counts": dict(COUNTS),
        "warm": sorted(f"cuda:{i}|{d}" for i, d in _WARM),
        "failed": _STATE["failed"],
        **{k: v for k, v in _STATS.items() if k != "last"},
        "last": _STATS.get("last"),
        "idle_job": None
        if job is None
        else {"left": list(job.left), "done": dict(job.done), "aborts": job.aborts},
    }


def reset() -> None:
    cancel_idle()
    with _LOCK:
        _WARM.clear()
        _LOAD_WARM.clear()
        _STATE["failed"] = None
        _STATS.update(
            races = 0,
            stored_hits = 0,
            stored = 0,
            skipped = 0,
            errors = 0,
            warmed = 0,
            fast_warms = 0,
            warm_ms = None,
            latched_loads = 0,
            last = {},
        )
        _STORE[0] = None
    reset_counts()
