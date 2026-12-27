# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Routes a video VAE's nn.Conv3d on ROCm gfx11 through the Triton conv3d vendored from ROCm/aiter."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from typing import Any, Iterator, Optional
from .diffusion_compiling import is_compiling as _thread_compiling

ENABLE_ENV = "UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D"
LEGACY_ENABLE_ENV = "UNSLOTH_DIFFUSION_ROCM_AITER_CONV3D"
SELFCHECK_ENV = "UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_SELFCHECK"
WINOGRAD_ENV = "UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_WINOGRAD"
PREBUILD_ENV = "UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_PREBUILD"
# Bound on rel L2 vs fp32 F.conv3d: bf16 output rounding alone is ~1e-3; a broken tile, mask or stride is O(1).
SELFCHECK_REL_L2 = 1e-2
# Archs / VAE classes routed with the env unset.
DEFAULT_ON_ARCHES: tuple = ("gfx1151",)
DEFAULT_ON_VAES: tuple = ("AutoencoderKLWan", "AutoencoderKLLTX2Video")
# Decoders that run each layer once per clip or tile.
ONE_PASS_VAES: tuple = ("AutoencoderKLLTX2Video",)
VAE_KILL_ENVS: dict = {"AutoencoderKLLTX2Video": "UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_LTX2"}
# Archs with tuned kernel tables (ROCm/aiter PR #6973); other gfx11 archs borrow them by explicit opt-in only.
TUNED_ARCHES = ("gfx1151",)
# Free memory kept back beyond the workspace: the larger of these.
MEM_MARGIN_BYTES = 512 << 20
MEM_MARGIN_FRACTION = 0.03
# mem_get_info is a driver call: only calls whose workspace could matter pay it.
MEM_CHECK_MIN_BYTES = 64 << 20
# Oldest measured Triton release; older ones stay on MIOpen.
MIN_TRITON = (3, 6)
_INT32_MAX = 2**31 - 1
_BLOCK = 64

COUNTS = {
    "routed": 0,
    "fallback_error": 0,
    "fallback_shape": 0,
    "fallback_memory": 0,
    "fallback_cold": 0,
}
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")
_LOCK = threading.Lock()
_STATE: dict = {}
_FAILED: set = set()
_DEVICE_OK: dict = {}
_READY: set = set()
_REFUSED: set = set()
_VKEYS: dict = {}
_PENDING: dict = {}
_ATTEMPTS: dict = {}
_PB: dict = {}
_PB_LOCK = threading.RLock()
# A decode's cold variants go to one child once no new one appeared for this long.
KICK_DEBOUNCE_S = 3.0
MANIFEST_POLL_S = 1.0
# A variant a child fails to build twice stays on MIOpen until unload; an OOM skip is not charged.
MAX_ATTEMPTS = 2
# Free memory the prebuild child needs (its HIP context plus the largest literal-shape input).
PREBUILD_MIN_FREE = 2 << 30
# Compile budget of one child; the manifest keeps partial progress.
PREBUILD_TIMEOUT_S = 1500.0
FAULT_EXIT = 97
# Fault kill, no Python exception. SIGKILL / SIGTERM (our own stop) are not crashes.
_CRASH_EXITS = frozenset({-4, -6, -7, -11, 3, 0xC0000005, 0xC000001D, 0xC0000409})
_GPU_FAULT_MARKERS = (
    "illegal memory access",
    "illegal address",
    "code: 700",
    "memory access fault",
    "unspecified launch failure",
    "device-side assert",
    "hip error",
    "cuda error",
    "hiperror",
    "cudaerror",
    "triton error [hip]",
    "triton error [cuda]",
)


def reset_counts() -> None:
    for k in COUNTS:
        COUNTS[k] = 0


def _env_mode() -> Optional[bool]:
    raw = (os.environ.get(ENABLE_ENV) or "").strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    if (os.environ.get(LEGACY_ENABLE_ENV) or "").strip().lower() in _TRUE:
        return True
    return None


def winograd_enabled() -> bool:
    """On by default: with the +-1/sqrt(2), +-sqrt(2) points the bf16 error is MIOpen's, no longer 1.5x of it."""
    return (os.environ.get(WINOGRAD_ENV) or "").strip().lower() not in _FALSE


def arch_enabled(arch: str) -> bool:
    arch = (arch or "").split(":")[0].strip().lower()
    if not arch.startswith("gfx11"):
        return False
    mode = _env_mode()
    if mode is None:
        return arch in DEFAULT_ON_ARCHES
    return mode


def requested() -> bool:
    """Cheap pre-check: False when no arch can be on."""
    mode = _env_mode()
    return bool(DEFAULT_ON_ARCHES) if mode is None else mode


def _device_arch(torch: Any, index: Optional[int]) -> str:
    try:
        props = torch.cuda.get_device_properties(
            index if index is not None else torch.cuda.current_device()
        )
        return str(getattr(props, "gcnArchName", "") or "")
    except Exception:  # noqa: BLE001
        return ""


def _device_ok(torch: Any, index: Optional[int]) -> bool:
    key = index if index is not None else -1
    ok = _DEVICE_OK.get(key)
    if ok is None:
        from .rocm_bf16 import is_rocm_torch
        ok = bool(is_rocm_torch(torch)) and arch_enabled(_device_arch(torch, index))
        _DEVICE_OK[key] = ok
    return ok


def _kernels() -> Optional[Any]:
    """The vendored conv3d module, or None when Triton (or its HIP backend) is missing."""
    with _LOCK:
        if "mod" in _STATE:
            return _STATE["mod"]
        mod = None
        if not _triton_ok():
            _STATE["import_error"] = f"Triton older than {MIN_TRITON} or missing"
        else:
            try:
                from .rocm_triton_conv3d import conv3d as mod
            except Exception as exc:  # noqa: BLE001 - no Triton: MIOpen stays
                mod = None
                _STATE["import_error"] = repr(exc)[:300]
        _STATE["mod"] = mod
        return mod


def _route_name(mod: Any, x_shape, w_shape, stride, padding, dilation) -> Any:
    N, C, D, H, W = x_shape
    K, _c, T, R, S = w_shape
    return mod._resolve_route(T, R, S, stride, dilation, N, C, D, H, W, K, "ncdhw", padding = padding)


def plan(
    mod: Any,
    x_shape,
    w_shape,
    elt: int,
    stride,
    padding,
    dilation,
    contiguous: bool = True,
) -> tuple:
    """(route per mod.ALLOW_WINOGRAD, extra bytes incl. the output, largest element count any kernel indexes)."""
    N, C, D, H, W = x_shape
    K, _c, T, R, S = w_shape
    OD, P, Q = mod._out_dhw(D, H, W, T, R, S, stride, padding, dilation)
    route = _route_name(mod, x_shape, w_shape, stride, padding, dilation)
    names = route.name
    c_pad = -(-C // _BLOCK) * _BLOCK
    x_numel = N * C * D * H * W
    y_numel = N * K * OD * P * Q
    extra = y_numel * elt + (0 if contiguous else x_numel * elt)
    biggest = max(x_numel, y_numel)
    if names == "ONE_X_ONE_X_ONE":
        extra += K * C * elt
        biggest = max(biggest, K * C)
    elif names == "GENERAL":
        pack = K * (-(-(C * T * R * S) // _BLOCK) * _BLOCK)
        extra += pack * elt
        biggest = max(biggest, pack)
    else:
        blocked = N * c_pad * D * H * W
        if names == "CBLOCKED_NCDHW":
            extra += blocked * elt
            biggest = max(biggest, blocked)
        if names == "CBLOCKED_NCDHW":
            extra += K * 27 * c_pad * elt
            biggest = max(biggest, K * 27 * c_pad)
        else:
            from .rocm_triton_conv3d._utils import winograd_strip_rows

            tile_h, tile_w = (P + 3) // 4, (Q + 3) // 4
            tiles = winograd_strip_rows(c_pad, D, OD, K, tile_h, tile_w) * tile_w
            v = 36 * D * tiles * c_pad
            m = 36 * OD * tiles * K
            extra += (v + m) * 2 + T * 36 * K * c_pad * 2 + T * 36 * K * C * 4
            biggest = max(biggest, v, m, T * 36 * K * c_pad)
    return route, extra, biggest


def _free_bytes(torch: Any, device: Any) -> int:
    # Driver-free memory only: reserved-but-unallocated blocks are not counted.
    free, total = torch.cuda.mem_get_info(device)
    return int(free), int(total)


def _hip_oom(exc: BaseException) -> bool:
    """Transient HIP allocation refusal: no verdict, the shape stays retryable."""
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc).lower()
    if any(
        m in msg
        for m in (
            "illegal",
            "code: 700",
            "access fault",
            "device-side assert",
            "launch failure",
        )
    ):
        return False
    return (
        "hiperroroutofmemory" in msg
        or "hip error: out of memory" in msg
        or ("triton error [hip]" in msg and "code: 2," in msg and "out of memory" in msg)
    )


def reset_unloaded_kernels(objs: Any) -> int:
    """Clear cached Triton kernels that an OOM in module load left with a launcher but no module, so they reload."""
    n = 0
    for obj in objs:
        for _ in range(4):
            if obj is None or hasattr(obj, "device_caches"):
                break
            obj = getattr(obj, "fn", None)
        caches = getattr(obj, "device_caches", None)
        if not isinstance(caches, dict):
            continue
        for entry in list(caches.values()):
            cache = entry[0] if isinstance(entry, tuple) and entry else None
            if not isinstance(cache, dict):
                continue
            for k in list(cache.values()):
                if (
                    getattr(k, "_run", None) is not None
                    and getattr(k, "module", 0) is None
                    and getattr(k, "function", 0) is None
                ):
                    k._run = None
                    n += 1
    return n


def _vendored_jit_objects() -> list:
    prefix = __name__.rpartition(".")[0] + ".rocm_triton_conv3d"
    out: list = []
    for name, m in list(sys.modules.items()):
        if m is not None and (name == prefix or name.startswith(prefix + ".")):
            out.extend(vars(m).values())
    return out


def _consume_hip_error() -> None:
    """Triton's HIP launcher leaves its runtime error pending: clear it, or the next launch raises it."""
    from .host_pinning import consume_cuda_error

    consume_cuda_error()
    try:
        reset_unloaded_kernels(_vendored_jit_objects())
    except Exception:  # noqa: BLE001
        pass


def _selfcheck(torch: Any, mod: Any, device: Any, dtype: Any) -> bool:
    """One small conv per route against F.conv3d in fp32, once per (device, dtype); a miss keeps MIOpen."""
    key = ("selfcheck", str(device), str(dtype), bool(getattr(mod, "ALLOW_WINOGRAD", False)))
    if key in _STATE:
        return _STATE[key]
    ok = True
    if (os.environ.get(SELFCHECK_ENV) or "").strip().lower() not in _FALSE:
        import torch.nn.functional as F

        gen = torch.Generator(device = "cpu").manual_seed(0)
        cases = (  # 1x1x1, general (small C), cblocked, strided cblocked, (3,1,1) general, Winograd-eligible
            ((1, 32, 2, 6, 7), (48, 32, 1, 1, 1), (0, 0, 0), (1, 1, 1)),
            ((1, 8, 3, 6, 6), (16, 8, 3, 3, 3), (1, 1, 1), (1, 1, 1)),
            ((1, 64, 3, 6, 6), (64, 64, 3, 3, 3), (0, 1, 1), (1, 1, 1)),
            ((1, 64, 3, 9, 9), (64, 64, 3, 3, 3), (0, 1, 1), (1, 2, 2)),
            ((1, 32, 5, 6, 6), (32, 32, 3, 1, 1), (1, 0, 0), (2, 1, 1)),
            ((1, 160, 4, 64, 64), (96, 160, 3, 3, 3), (0, 1, 1), (1, 1, 1)),
        )
        try:
            with torch.no_grad():
                for xs, ws, pad, st in cases:
                    x = torch.randn(xs, generator = gen).to(device = device, dtype = dtype)
                    w = (torch.randn(ws, generator = gen) * 0.05).to(device = device, dtype = dtype)
                    b = torch.randn(ws[0], generator = gen).to(device = device, dtype = dtype)
                    y = mod.conv3d(x, w, b, st, pad, (1, 1, 1))
                    ref = F.conv3d(x.float(), w.float(), b.float(), stride = st, padding = pad)
                    rel = float((y.float() - ref).norm() / ref.norm())
                    if not (y.shape == ref.shape and rel < SELFCHECK_REL_L2):
                        ok = False
                        _STATE["selfcheck_error"] = f"{xs}x{ws}: rel L2 {rel:.3g}"
                        break
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - no Triton HIP backend, compile failure, ...
            if _hip_oom(exc):
                _consume_hip_error()
                raise torch.OutOfMemoryError(str(exc)[:500]) from exc
            ok = False
            _STATE["selfcheck_error"] = repr(exc)[:300]
    _STATE[key] = ok
    return ok


def _capturing(torch: Any) -> bool:
    """Never run the first-use self-check or a Triton compile inside CUDA / HIP graph capture."""
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def _triton_ok() -> bool:
    try:
        import triton
        parts = tuple(int(x) for x in str(triton.__version__).split(".")[:2])
        return parts >= MIN_TRITON
    except Exception:  # noqa: BLE001 - no Triton, or an unparsable stub
        return False


def _on_gpu(t: Any) -> bool:
    return bool(t.is_cuda)


def _reraise(torch: Any, exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return type(exc).__module__.startswith("torch._dynamo")


def _attempt(
    mod: Any, input: Any, weight: Any, bias: Any, key: tuple, gated: bool, logger: Any
) -> tuple:
    """(output or None, the COUNTS entry when None, route name)."""
    import torch

    x_shape, w_shape, stride, padding, dilation = key[:5]
    try:
        route, extra, biggest = plan(
            mod,
            x_shape,
            w_shape,
            input.element_size(),
            stride,
            padding,
            dilation,
            contiguous = input.is_contiguous(),
        )
    except Exception:  # noqa: BLE001 - shape the dispatcher rejects (non-positive output, ...)
        return None, "fallback_shape", ""
    route = route.name
    if key in _FAILED:
        return None, "fallback_error", route
    if biggest > _INT32_MAX:
        return None, "fallback_shape", route
    if extra >= MEM_CHECK_MIN_BYTES:
        free, total = _free_bytes(torch, input.device)
        if extra + max(MEM_MARGIN_BYTES, int(total * MEM_MARGIN_FRACTION)) > free:
            return None, "fallback_memory", route
    if gated and not _variant_ready(mod, input, weight, bias, key, logger):
        return None, "fallback_cold", route
    try:
        if weight.dim() == 4:
            return mod.conv2d_planes(input, weight, bias, padding), "", route
        return mod.conv3d(input, weight, bias, stride, padding, dilation), "", route
    except Exception as exc:  # noqa: BLE001 - not again for this shape
        if _reraise(torch, exc):
            raise
        if _hip_oom(exc):
            _consume_hip_error()
            return None, "fallback_memory", route
        _FAILED.add(key)
        if logger is not None:
            logger.warning(
                "diffusion.rocm_triton_conv3d: Triton conv3d (%s) failed for x=%s w=%s, not used again: %s",
                route,
                x_shape,
                w_shape,
                repr(exc)[:300],
            )
        return None, "fallback_error", route


def _picture_conv(torch: Any, m: Any) -> bool:
    """The 3x3 convolutions behind Wan's enlarging steps: only Winograd beats MIOpen there."""
    return (
        isinstance(m, torch.nn.Conv2d)
        and (m.kernel_size, m.stride, m.dilation) == ((3, 3), (1, 1), (1, 1))
        and isinstance(m.padding, tuple)
        and m.in_channels >= 160
        and m.out_channels >= 96
    )


def _args_3d(module: Any) -> tuple:
    """(weight shape, stride, padding, dilation), a Conv2d counting as one frame deep."""
    shape = tuple(module.weight.shape)
    args = tuple(module.stride), tuple(module.padding), tuple(module.dilation)
    if len(shape) == 5:
        return shape, *args
    stride, padding, dilation = args
    return (*shape[:2], 1, *shape[2:]), (1, *stride), (0, *padding), (1, *dilation)


def _make_conv_forward(module: Any, original: Any, logger: Any):
    import torch

    flat = isinstance(module, torch.nn.Conv2d)

    def _conv_forward(input, weight, bias):
        if (
            _thread_compiling()
            or not _on_gpu(input)
            or _capturing(torch)
            or input.dim() != (4 if flat else 5)
            or input.dtype not in (torch.bfloat16, torch.float16)
            or weight.dtype != input.dtype
            or (bias is not None and bias.dtype != input.dtype)
            or module.groups != 1
            or module.padding_mode != "zeros"
            or not isinstance(module.padding, tuple)
            or (torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad))
            or not _device_ok(torch, input.device.index)
        ):
            return original(input, weight, bias)
        mod = _kernels()
        if mod is None:
            return original(input, weight, bias)
        x = input
        if flat:
            x = input.unsqueeze(2)
            try:
                if _route_name(mod, x.shape, *_args_3d(module)).name != "WINOGRAD_HW":
                    return original(input, weight, bias)
            except Exception:  # noqa: BLE001 - a shape the dispatcher rejects
                return original(input, weight, bias)
        gated = _gated()
        if gated and not _selfcheck_ready(mod, input):
            COUNTS["fallback_cold"] += 1
            return original(input, weight, bias)
        try:
            checked = _selfcheck(torch, mod, input.device, input.dtype)
        except torch.OutOfMemoryError as exc:
            if not _hip_oom(exc.__cause__):
                raise
            checked = None
        if checked is None:
            COUNTS["fallback_memory"] += 1
            return original(input, weight, bias)
        if not checked:
            mod.ALLOW_WINOGRAD = False  # the next call checks the direct kernels alone
            return original(input, weight, bias)
        w_shape, stride, padding, dilation = _args_3d(module)
        key = (
            tuple(x.shape),
            w_shape,
            stride,
            padding,
            dilation,
            input.dtype,
            input.device.index,
        )
        y, why, route = _attempt(mod, x, weight, bias, key, gated, logger)
        if flat:
            y = None if y is None else y.squeeze(2)
        elif y is None and route.startswith(
            "WINOGRAD"
        ):  # cold, short of memory or failed: the direct kernel
            with mod.direct_only():
                y, why, _ = _attempt(mod, input, weight, bias, (*key, "direct"), gated, logger)
        COUNTS["routed" if y is not None else why] += 1
        return original(input, weight, bias) if y is None else y

    _conv_forward._unsloth_triton_conv3d = True
    return _conv_forward


def prebuild_enabled() -> bool:
    """Cold calls wait on a prebuild child (default) instead of compiling inline."""
    if (os.environ.get(PREBUILD_ENV) or "").strip().lower() in _FALSE:
        return False
    try:
        from . import diffusion_vae_prebuild
    except Exception:  # noqa: BLE001
        return False
    return diffusion_vae_prebuild.enabled()


def _source_digest() -> str:
    import hashlib

    h = hashlib.sha256()
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rocm_triton_conv3d")
    for name in sorted(os.listdir(root)):
        if name.endswith(".py"):
            with open(os.path.join(root, name), "rb") as f:
                h.update(name.encode() + b"\0" + f.read())
    return h.hexdigest()[:16]


def _manifest_path() -> Optional[str]:
    """Lives beside the Triton cache, so wiping the cache drops it; the key must cover Triton's own cache key."""
    with _PB_LOCK:
        if "path" in _PB:
            return _PB["path"]
        path = None
        try:
            import hashlib
            import json

            import torch
            import triton

            from . import diffusion_vae_prebuild

            root = diffusion_vae_prebuild._triton_cache_dir()
            if root:
                key = json.dumps(
                    [
                        _source_digest(),
                        str(torch.__version__),
                        str(triton.__version__),
                        _device_arch(torch, None).split(":")[0],
                        sorted((k, v) for k, v in os.environ.items() if k.startswith("TRITON_")),
                    ]
                )
                digest = hashlib.sha256(key.encode()).hexdigest()[:32]
                path = os.path.join(
                    root, diffusion_vae_prebuild._MARKER_DIR, f"rocm_conv3d_{digest}.json"
                )
        except Exception:  # noqa: BLE001 - no Triton / cache dir: compile inline as before
            path = None
        _PB["path"] = path
        return path


def _gated() -> bool:
    return prebuild_enabled() and _manifest_path() is not None


# 2: a HIP refusal leaves no verdict; older negative entries are dropped once and rechecked.
MANIFEST_VERSION = 2


def _migrate_manifest(data: dict) -> dict:
    if data.get("v", 1) >= MANIFEST_VERSION:
        return data
    out = dict(data)
    out["selfcheck"] = {k: v for k, v in (data.get("selfcheck") or {}).items() if v}
    out["refused"] = {
        k: r for k, r in (data.get("refused") or {}).items() if not _hip_oom(RuntimeError(str(r)))
    }
    return out


def _read_manifest(path: str) -> dict:
    import json
    try:
        with open(path, "r", encoding = "utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return _migrate_manifest(data)
    except Exception:  # noqa: BLE001 - absent, or mid-replace on Windows: next poll
        pass
    return {}


def _refresh(force: bool = False) -> None:
    path = _manifest_path()
    if path is None:
        return
    now = time.monotonic()
    with _PB_LOCK:
        if not force and now - _PB.get("polled", -1e9) < MANIFEST_POLL_S:
            return
        _PB["polled"] = now
        try:
            mtime = os.stat(path).st_mtime_ns
        except OSError:
            return
        if not force and mtime == _PB.get("mtime"):
            return
        data = _read_manifest(path)
        _PB["mtime"] = mtime
        _READY.update(k for k in data.get("keys", []) if isinstance(k, str))
        _REFUSED.update(k for k in (data.get("refused") or {}) if isinstance(k, str))
        _PB.setdefault("selfcheck", {}).update(
            {k: bool(v) for k, v in (data.get("selfcheck") or {}).items()}
        )


def _merge_manifest(
    path: str,
    keys = (),
    selfcheck: Optional[dict] = None,
    refused: Optional[dict] = None,
) -> None:
    import json

    os.makedirs(os.path.dirname(path), exist_ok = True)
    data = _read_manifest(path)
    merged = sorted(set(data.get("keys", [])) | set(keys))
    checks = dict(data.get("selfcheck") or {})
    checks.update(selfcheck or {})
    bad = dict(data.get("refused") or {})
    bad.update(refused or {})
    tmp = f"{path}.{os.getpid()}.tmp"
    out = {"v": MANIFEST_VERSION, "keys": merged, "selfcheck": checks}
    if bad:
        out["refused"] = bad
    with open(tmp, "w", encoding = "utf-8") as f:
        json.dump(out, f)
    for _ in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader holds it open
            time.sleep(0.05)
    try:
        os.remove(tmp)
    except OSError:
        pass


def _arch(index: Optional[int]) -> str:
    import torch
    return _device_arch(torch, index).split(":")[0]


def _sc_key(
    mod: Any,
    dtype: Any,
    arch: Optional[str] = None,
) -> str:
    arch = _arch(None) if arch is None else arch
    return f"{dtype}|{bool(getattr(mod, 'ALLOW_WINOGRAD', False))}|{arch}"


def _settled_sc_key(
    mod: Any,
    dtype: Any,
    arch: Optional[str] = None,
) -> str:
    """The self-check that counts: once the one with Winograd failed, that of the direct kernels alone."""
    sk = _sc_key(mod, dtype, arch)
    if getattr(mod, "ALLOW_WINOGRAD", False) and _PB.get("selfcheck", {}).get(sk) is False:
        mod.ALLOW_WINOGRAD = False
        sk = _sc_key(mod, dtype, arch)
    return sk


def _selfcheck_ready(mod: Any, input: Any) -> bool:
    """Gated: the self-check runs in this process only once a child compiled (and passed) it."""
    import torch

    def state_key() -> tuple:
        winograd = bool(getattr(mod, "ALLOW_WINOGRAD", False))
        return ("selfcheck", str(input.device), str(input.dtype), winograd)

    if state_key() in _STATE:
        return True
    arch = _arch(_index(torch, input.device))
    if _sc_key(mod, input.dtype, arch) not in _PB.get("selfcheck", {}):
        _refresh()
    sk = _settled_sc_key(mod, input.dtype, arch)
    ok = _PB.get("selfcheck", {}).get(sk)
    if ok is None:
        _note_pending(
            "selfcheck|" + sk,
            {
                "selfcheck": str(input.dtype).replace("torch.", ""),
                "device": _index(torch, input.device),
            },
        )
        return False
    if not ok:
        _STATE[state_key()] = False  # the child's self-check failed: MIOpen, nothing compiled here
    return True


def _index(torch: Any, device: Any) -> int:
    return int(device.index if device.index is not None else torch.cuda.current_device())


_DIRECT_ROUTES = ("ONE_X_ONE_X_ONE", "GENERAL", "CBLOCKED_NCDHW")


def _variant_key(
    mod: Any,
    x_shape,
    w_shape,
    stride,
    padding,
    dilation,
    dtype,
    has_bias,
    aligned,
    arch = None,
) -> str:
    """Key of the compiled variants mod.conv3d launches for this call, computed without compiling."""
    import json

    from .rocm_triton_conv3d._config import format_prepack_shape_key_3d, format_shape_key_3d
    from .rocm_triton_conv3d.conv3d_1x1x1 import _get_config as config_1x1x1
    from .rocm_triton_conv3d.conv3d_3x3x3 import _get_config_cblocked as config_cblocked
    from .rocm_triton_conv3d.conv3d_general import _get_config as config_general
    from .rocm_triton_conv3d import conv3d_winograd_hw_f4x3 as wino
    from .rocm_triton_conv3d.ncx_to_cblocked import _get_config_3d as config_prepack

    wino_configs = (wino._get_config_input, wino._get_config_gemm, wino._get_config_output)
    x_shape, w_shape = tuple(int(v) for v in x_shape), tuple(int(v) for v in w_shape)
    stride, padding, dilation = tuple(stride), tuple(padding), tuple(dilation)
    N, C, D, H, W = x_shape
    K, _c, T, R, S = w_shape
    route = mod._resolve_route(
        T, R, S, stride, dilation, N, C, D, H, W, K, "ncdhw", padding = padding
    ).name
    head = [
        route,
        C,
        K,
        T,
        R,
        S,
        stride,
        padding,
        dilation,
        str(dtype),
        bool(has_bias),
        bool(aligned),
        _arch(None) if arch is None else arch,
    ]
    if route.startswith("WINOGRAD"):  # one configuration and runtime sizes for every resolution
        return json.dumps(head + [sorted(config().items()) for config in wino_configs])
    if route not in _DIRECT_ROUTES:
        return json.dumps(head + [list(x_shape)])
    OD, P, Q = mod._out_dhw(D, H, W, T, R, S, stride, padding, dilation)
    M = N * OD * P * Q
    tail = None
    if route == "ONE_X_ONE_X_ONE":  # the launcher's key: T = R = S = 1, dilation 1
        key = format_shape_key_3d(N, C, D, H, W, K, 1, 1, 1, *stride, *padding, 1, 1, 1)
        configs = [config_1x1x1(shape_key = key, M = M, variants = ("ncdhw",))]
    elif route == "GENERAL":
        key = format_shape_key_3d(N, C, D, H, W, K, T, R, S, *stride, *padding, *dilation)
        configs = [config_general(shape_key = key, M = M, variants = ("ncdhw",))]
    else:
        key = format_shape_key_3d(N, C, D, H, W, K, 3, 3, 3, *stride, *padding, *dilation)
        pack = format_prepack_shape_key_3d(N, C, D, H, W, _BLOCK)
        configs = [config_prepack(shape_key = pack, M = D * H * W), config_cblocked(shape_key = key, M = M)]
        tail = _int_spec(D * H * W)
    return json.dumps(head + [[sorted(c.items()) for c in configs], tail])


def _int_spec(v: int) -> str:
    """Triton's specialisation class of an int kernel argument: one binary per class."""
    return "1" if v == 1 else ("16" if v % 16 == 0 else "")


def _literal_inputs(mod: Any, w_shape, stride, padding, dilation) -> list:
    """Input shapes of the tuned literal table entries matching this layer."""
    from .rocm_triton_conv3d._config import _table

    K, C, T, R, S = (int(v) for v in w_shape)
    want = dict(zip(("C", "K", "T", "R", "S"), (C, K, T, R, S)))
    want.update(zip(("sd", "sh", "sw"), stride))
    want.update(zip(("pd", "ph", "pw"), padding))
    want.update(zip(("dd", "dh", "dw"), dilation))
    out: list = []
    for name in ("CONV3D-1X1X1", "CONV3D-GENERAL", "CONV3D-3X3X3-CBLOCKED", "CONV3D-PREPACK"):
        table = _table(name) or {}
        for section in ("shapes_ncdhw", "shapes"):
            for key in table.get(section, {}):
                try:
                    f = {
                        k.strip(): int(v) for k, _, v in (p.partition("=") for p in key.split(","))
                    }
                except ValueError:
                    continue
                if name == "CONV3D-PREPACK":
                    if f.get("C") != C or (T, R, S) != (3, 3, 3):
                        continue
                elif any(f.get(k) != v for k, v in want.items()):
                    continue
                shape = (f["N"], C, f["D"], f["H"], f["W"])
                if shape not in out:
                    out.append(shape)
    return out


def _tiny_inputs(x_shape, w_shape, stride, padding, dilation):
    """Small inputs of the same layer (N=1, a few output voxels): same variant key as most real calls."""
    _n, C = x_shape[0], x_shape[1]
    K, _c, *ks = w_shape
    base = [max(1, d * (k - 1) + 1 - 2 * p) for k, p, d in zip(ks, padding, dilation)]
    for a in range(2):
        for b in range(4):
            for c in range(4):
                yield (1, C, base[0] + a, base[1] + b, base[2] + c)
    if tuple(ks) in (
        (3, 3, 3),
        (1, 3, 3),
    ):  # large enough for Winograd (WINOGRAD_MIN_TILES), both classes of D * H * W
        for a in range(2):
            for b in range(4):
                yield (1, C, base[0] + a, base[1] + 91 + b, base[2] + 91)


def _spec(x_shape, w_shape, stride, padding, dilation, dtype, has_bias, aligned, device) -> dict:
    return {
        "x": list(x_shape),
        "w": list(w_shape),
        "stride": list(stride),
        "padding": list(padding),
        "dilation": list(dilation),
        "dtype": str(dtype).replace("torch.", ""),
        "bias": bool(has_bias),
        "aligned": bool(aligned),
        "device": int(device),
    }


def _shrink(mod: Any, spec: dict, vkey: str) -> dict:
    args = (tuple(spec["stride"]), tuple(spec["padding"]), tuple(spec["dilation"]))
    arch = _arch(int(spec["device"]))
    for x in _tiny_inputs(spec["x"], spec["w"], *args):
        try:
            if (
                _variant_key(
                    mod,
                    x,
                    spec["w"],
                    *args,
                    "torch." + spec["dtype"],
                    spec["bias"],
                    spec["aligned"],
                    arch,
                )
                == vkey
            ):
                return dict(spec, x = list(x))
        except Exception:  # noqa: BLE001 - a tiny shape the dispatcher rejects
            continue
    return spec


def _variant_ready(mod: Any, input: Any, weight: Any, bias: Any, key: tuple, logger: Any) -> bool:
    """True when this call's compiled variants are listed in the manifest; else queue them for a child."""
    import torch

    aligned = (not input.is_contiguous()) or input.data_ptr() % 16 == 0
    ck = key + (bias is not None, aligned, bool(getattr(mod, "ALLOW_WINOGRAD", False)))
    vk = _VKEYS.get(ck)
    if vk is None:
        try:
            vk = _variant_key(
                mod,
                key[0],
                key[1],
                key[2],
                key[3],
                key[4],
                input.dtype,
                bias is not None,
                aligned,
                _arch(_index(torch, input.device)),
            )
        except Exception:  # noqa: BLE001 - unknown variant: MIOpen, never an inline compile
            vk = ""
        _VKEYS[ck] = vk
    if not vk:
        return False
    if vk in _READY:
        return True
    _refresh()
    if vk in _READY:
        return True
    if vk in _REFUSED or key[-1] == "direct":  # a stand-in is not worth a build
        return False
    spec = _spec(
        key[0],
        key[1],
        key[2],
        key[3],
        key[4],
        input.dtype,
        bias is not None,
        aligned,
        _index(torch, input.device),
    )
    _note_pending(vk, spec, mod = mod, logger = logger)
    return False


def _note_pending(
    vk: str,
    spec: dict,
    mod: Any = None,
    logger: Any = None,
) -> None:
    with _PB_LOCK:
        if vk in _PENDING:
            # A kick skipped for low free memory leaves its batch pending with no timer: re-arm on later cold calls.
            if _PB.get("timer") is None and not _PB.get("live"):
                _arm_timer()
            return
        if vk in _READY or vk in _REFUSED or vk in _PB.get("inflight", ()):
            return
        if _ATTEMPTS.get(vk, 0) >= MAX_ATTEMPTS:
            return
        if mod is not None and "x" in spec:
            spec = _shrink(mod, spec, vk)
        _PENDING[vk] = spec
        if logger is not None:
            _PB["logger"] = logger
        _arm_timer()


def _arm_timer() -> None:
    with _PB_LOCK:
        old = _PB.get("timer")
        if old is not None:
            old.cancel()
        t = threading.Timer(KICK_DEBOUNCE_S, _kick)
        t.daemon = True
        _PB["timer"] = t
        t.start()


def _kick(logger: Any = None) -> bool:
    """Hand the pending variants of one device to a prebuild child (one child at a time). Never raises."""
    try:
        import torch

        from . import diffusion_vae_prebuild

        with _PB_LOCK:
            _PB["timer"] = None
            logger = logger or _PB.get("logger")
            if _PB.get("held") or _PB.get("live") or not _PENDING:
                return False
            device = next(iter(_PENDING.values()))["device"]
            free, _total = torch.cuda.mem_get_info(device)
            if free < PREBUILD_MIN_FREE:
                return False  # stays pending: the next cold call re-arms
            batch = {k: s for k, s in _PENDING.items() if s["device"] == device}
            for k in batch:
                del _PENDING[k]
                _ATTEMPTS[k] = _ATTEMPTS.get(k, 0) + 1
            mod = _kernels()
            manifest = _manifest_path()
            job = {
                "name": "rocm conv3d",
                "owner": "video",
                "device": device,
                "manifest": manifest,
                "oom_report": _oom_report_path(manifest),
                "winograd": bool(getattr(mod, "ALLOW_WINOGRAD", False)),
                "selfcheck": sorted({s["selfcheck"] for s in batch.values() if "selfcheck" in s}),
                "specs": [dict(s, key = k) for k, s in batch.items() if "x" in s],
            }
            _PB["live"] = True
            _PB["inflight"] = set(batch)
            _PB["inflight_specs"] = dict(batch)
        ok = diffusion_vae_prebuild._spawn(
            job,
            logger,
            target = (__name__, "_prebuild_child"),
            timeout = PREBUILD_TIMEOUT_S,
            on_exit = _child_exit,
        )
        if not ok:
            _child_exit(None)
        return ok
    except Exception as exc:  # noqa: BLE001 - a prebuild, never a failed decode
        with _PB_LOCK:
            _PB["live"] = False
            _PB["inflight"] = set()
        if logger is not None:
            logger.info(
                "diffusion.rocm_triton_conv3d: prebuild skipped (%s: %s)", type(exc).__name__, exc
            )
        return False


def _release_winograd_filters() -> None:
    """Up to 4 GiB for Wan 2.2 that the next clip's denoiser can use; the next decode makes them again."""
    prepack = sys.modules.get(f"{__package__}.rocm_triton_conv3d._prepack")
    if prepack is not None:
        prepack._PACK_CACHE_3D_WINOGRAD_HW.release()


@contextlib.contextmanager
def hold_builds(tight: bool) -> Iterator[None]:
    """A child build beside a clip whose load only just fits can run its decode out of memory."""
    if not tight:
        try:
            yield
        finally:
            _release_winograd_filters()
        return
    with _PB_LOCK:
        _PB["held"] = True
        live = bool(_PB.get("live"))
    try:
        if live:
            from . import diffusion_vae_prebuild
            diffusion_vae_prebuild.cancel_all(
                "video"
            )  # what it finished stays; the decode asks for the rest again
        yield
    finally:
        with _PB_LOCK:
            _PB["held"] = False
            waiting = bool(_PENDING)
        if waiting:
            try:
                import torch
                torch.cuda.empty_cache()  # the clip's cache is not free for the child
            except Exception:  # noqa: BLE001 - a prebuild, never a failed clip
                pass
            _arm_timer()


def _oom_report_path(manifest: Optional[str]) -> Optional[str]:
    return f"{manifest}.oom.{os.getpid()}.json" if manifest else None


def _take_oom_report() -> dict:
    import json

    path = _oom_report_path(_manifest_path())
    out: dict = {"oom": [], "done": [], "current": None}
    if path is None:
        return out
    try:
        with open(path, "r", encoding = "utf-8") as f:
            data = json.load(f)
    except Exception:  # noqa: BLE001
        return out
    try:
        os.remove(path)
    except OSError:
        pass
    if isinstance(data, list):
        data = {"oom": data}
    if not isinstance(data, dict):
        return out
    for k in ("oom", "done", "skipped"):
        if isinstance(data.get(k), list):
            out[k] = [v for v in data[k] if isinstance(v, str)]
    if isinstance(data.get("current"), str):
        out["current"] = data["current"]
    return out


def _child_exit(exitcode: Any = None) -> None:
    report = _take_oom_report()
    oom = report["oom"]
    fault = exitcode == FAULT_EXIT or exitcode in _CRASH_EXITS
    current = report.get("current")
    with _PB_LOCK:
        specs = _PB.pop("inflight_specs", None) or {}
        _PB["live"] = False
        _PB["inflight"] = set()
        logger = _PB.get("logger")
        for k in oom:
            if _ATTEMPTS.get(k, 0) > 0:
                _ATTEMPTS[k] -= 1
    requeue: list = []
    culprit = None
    if fault:
        if exitcode != FAULT_EXIT and current and not current.startswith("selfcheck|"):
            culprit = current
            path = _manifest_path()
            if path is not None:
                try:
                    _merge_manifest(
                        path, refused = {current: f"prebuild child crashed (exit {exitcode})"}
                    )
                except OSError:
                    pass
        skipped = report.get("skipped")
        if skipped is None and culprit is not None:
            reached = set(report.get("done", [])) | set(oom) | {current}
            skipped = [k for k in specs if k not in reached and not k.startswith("selfcheck|")]
        # Requeue only after a refusal (it retires a variant); a culprit-less crash must not respawn forever.
        requeue = [k for k in skipped or () if k in specs]
    _refresh(force = True)
    with _PB_LOCK:
        # Never reached (no verdict): refund the attempt.
        for k in requeue:
            if k in _READY or k in _REFUSED:
                continue
            if _ATTEMPTS.get(k, 0) > 0:
                _ATTEMPTS[k] -= 1
            _PENDING.setdefault(k, specs[k])
        for k in [k for k in _PENDING if k in _READY or k in _REFUSED]:
            del _PENDING[k]
        if _PENDING:
            _arm_timer()
    if fault and logger is not None:
        logger.warning(
            "diffusion.rocm_triton_conv3d: prebuild child stopped at a GPU fault (exit %s)%s; "
            "%d variants go to the next child, the faulting one stays on MIOpen",
            exitcode,
            f" while building {culprit}" if culprit else "",
            len(requeue),
        )


def cancel_pending() -> None:
    """Unload: no new child for this VAE's variants; diffusion_vae_prebuild.cancel_all kills a live one."""
    with _PB_LOCK:
        t = _PB.get("timer")
        if t is not None:
            t.cancel()
        _PB["timer"] = None
        _PENDING.clear()
        # A child killed by unload, or starved by load, is no verdict: reset the budget.
        _ATTEMPTS.clear()


def _ordered_convs(vae: Any) -> list:
    """Decoder side first: the first render decodes; an encoder runs only for image input."""
    named = list(getattr(vae, "named_modules", lambda: [])())
    wrapped = [
        (n, m)
        for n, m in named
        if getattr(m.__dict__.get("_conv_forward"), "_unsloth_triton_conv3d", False)
    ]
    return [
        m for n, m in wrapped if not n.startswith("encoder") and not n.startswith("quant_conv")
    ] + [m for n, m in wrapped if n.startswith("encoder") or n.startswith("quant_conv")]


def prebuild(vae: Any, logger: Any = None) -> int:
    """Call after the VAE is placed; returns the number of variants queued. Never blocks, never raises."""
    try:
        if vae is None or not _gated():
            return 0
        import torch

        mod = _kernels()
        if mod is None:
            return 0
        _refresh(force = True)
        queued: dict = {}
        for m in _ordered_convs(vae):
            w = getattr(m, "weight", None)
            if w is None or not _on_gpu(w) or w.dtype not in (torch.bfloat16, torch.float16):
                continue
            if not _device_ok(torch, w.device.index):
                continue
            device = _index(torch, w.device)
            arch = _arch(device)
            sk = _settled_sc_key(mod, w.dtype, arch)
            if sk not in _PB.get("selfcheck", {}):
                queued.setdefault(
                    "selfcheck|" + sk,
                    {"selfcheck": str(w.dtype).replace("torch.", ""), "device": device},
                )
            w_shape, *args = _args_3d(m)
            has_bias = m.bias is not None
            shapes = list(_tiny_inputs((1, w.shape[1]), w_shape, *args))
            shapes += _literal_inputs(mod, w_shape, *args)
            for x in shapes:
                try:
                    vk = _variant_key(mod, x, w_shape, *args, w.dtype, has_bias, True, arch)
                    _r, _e, biggest = plan(mod, x, w_shape, w.element_size(), *args)
                except Exception:  # noqa: BLE001
                    continue
                # Past int32 the router keeps it on MIOpen, so nothing to build (a launch would fault).
                if biggest > _INT32_MAX:
                    continue
                if vk in _READY or vk in _REFUSED or vk in queued:
                    continue
                if w.dim() == 4 and _r.name != "WINOGRAD_HW":
                    continue
                queued[vk] = _spec(x, w_shape, *args, w.dtype, has_bias, True, device)
        with _PB_LOCK:
            for vk, spec in queued.items():
                if vk not in _PENDING and _ATTEMPTS.get(vk, 0) < MAX_ATTEMPTS:
                    _PENDING[vk] = spec
            if logger is not None:
                _PB["logger"] = logger
        n = sum(1 for k in queued if not k.startswith("selfcheck|"))
        if queued:
            _kick(logger)
            if logger is not None:
                logger.info(
                    "diffusion.rocm_triton_conv3d: prebuilding %d conv3d variants in a child", n
                )
        return n
    except Exception as exc:  # noqa: BLE001 - a prebuild, never a failed load
        if logger is not None:
            logger.info(
                "diffusion.rocm_triton_conv3d: prebuild skipped (%s: %s)", type(exc).__name__, exc
            )
        return 0


def _child_device(torch: Any, index: int) -> Any:
    torch.cuda.set_device(index)
    return torch.device("cuda", index)


def _write_child_report(path: Optional[str], report: dict) -> None:
    import json
    if not path:
        return
    try:
        os.makedirs(
            os.path.dirname(path), exist_ok = True
        )  # a first child may OOM before any manifest write
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding = "utf-8") as f:
            json.dump(report, f)
        os.replace(tmp, path)
    except OSError:
        pass


def _child_log(msg: str) -> None:
    print(f"diffusion.rocm_triton_conv3d prebuild child: {msg}", file = sys.stderr, flush = True)


def _is_gpu_fault(torch: Any, exc: BaseException) -> bool:
    err = getattr(torch, "AcceleratorError", None)
    if isinstance(err, type) and isinstance(exc, err):
        return True
    msg = str(exc).lower()
    return any(m in msg for m in _GPU_FAULT_MARKERS)


def _context_ok(torch: Any, dev: Any) -> bool:
    if getattr(dev, "type", "cuda") != "cuda":
        return True
    try:
        torch.cuda.synchronize(dev)
        torch.ones(1, device = dev).add_(1).item()
        return True
    except Exception:  # noqa: BLE001
        return False


def _child_abort(rc: int) -> None:
    """No interpreter teardown: on a poisoned context Triton's CompiledKernel.__del__ raises again."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(rc)


def _prebuild_child(job: dict) -> None:
    rc = _prebuild_child_run(job)
    if rc:
        _child_abort(rc)


def _prebuild_child_run(job: dict) -> int:
    import json

    import torch

    dev = _child_device(torch, int(job["device"]))
    mod = _kernels()
    if mod is None:
        return 0
    mod.ALLOW_WINOGRAD = bool(job.get("winograd"))
    path = job["manifest"]
    arch = _arch(int(job["device"]))
    rpath = job.get("oom_report")
    report: dict = {"oom": [], "done": [], "current": None}
    for name in job.get("selfcheck", []):
        dtype = getattr(torch, name)
        sk = _sc_key(mod, dtype, arch)
        report["current"] = "selfcheck|" + sk
        _write_child_report(rpath, report)
        try:
            ok = _selfcheck(torch, mod, dev, dtype)
        except torch.OutOfMemoryError:  # no verdict: reported, so the parent refunds the attempt
            torch.cuda.empty_cache()
            report["oom"].append("selfcheck|" + sk)
            report["current"] = None
            _write_child_report(rpath, report)
            continue
        _merge_manifest(path, selfcheck = {sk: ok})
        if not ok and not _context_ok(torch, dev):
            _child_log(
                f"self-check {name} broke the GPU context ({_STATE.get('selfcheck_error')}); stopping"
            )
            report["current"], report["skipped"] = None, []
            _write_child_report(rpath, report)
            return FAULT_EXIT
        report["done"].append("selfcheck|" + sk)
        report["current"] = None
        _write_child_report(rpath, report)
    specs = job.get("specs", [])
    with torch.no_grad():
        for i, spec in enumerate(specs, 1):
            dtype = getattr(torch, spec["dtype"])
            x_shape, w_shape = tuple(spec["x"]), tuple(spec["w"])
            args = (tuple(spec["stride"]), tuple(spec["padding"]), tuple(spec["dilation"]))
            try:
                route = json.loads(spec["key"])[0]
            except Exception:  # noqa: BLE001
                route = "?"
            what = (
                f"[{i}/{len(specs)}] {route} x={list(x_shape)} w={list(w_shape)} stride={list(args[0])} "
                f"padding={list(args[1])} dilation={list(args[2])} {spec['dtype']} bias={spec['bias']} "
                f"aligned={spec.get('aligned', True)}"
            )
            _child_log(what)
            report["current"] = spec["key"]
            _write_child_report(rpath, report)
            try:
                numel = 1
                for v in x_shape:
                    numel *= v
                if spec.get("aligned", True):
                    x = torch.zeros(x_shape, device = dev, dtype = dtype)
                else:  # one element past a fresh allocation: the misaligned variant
                    x = torch.zeros(numel + 8, device = dev, dtype = dtype)[1 : numel + 1].view(x_shape)
                aligned = x.data_ptr() % 16 == 0
                if (
                    _variant_key(mod, x_shape, w_shape, *args, dtype, spec["bias"], aligned, arch)
                    != spec["key"]
                ):
                    report["done"].append(spec["key"])
                    continue
                w = torch.zeros(w_shape, device = dev, dtype = dtype)
                b = torch.zeros(w_shape[0], device = dev, dtype = dtype) if spec["bias"] else None
                mod.conv3d(x, w, b, *args)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                del x, w, b
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, torch.OutOfMemoryError) or _hip_oom(exc):
                    if _hip_oom(exc):
                        _consume_hip_error()
                    torch.cuda.empty_cache()
                    report["oom"].append(spec["key"])
                    report["current"] = None
                    _write_child_report(rpath, report)
                    continue
                if _is_gpu_fault(torch, exc) or not _context_ok(torch, dev):
                    # Refuse this variant; the rest go to a fresh child (later launches here would fail too).
                    reason = f"{type(exc).__name__}: {exc}"[:300]
                    _child_log(f"GPU fault on {what}: {reason}; refused, stopping")
                    _merge_manifest(path, refused = {spec["key"]: reason})
                    report["skipped"] = [s["key"] for s in specs[i:]]
                    _write_child_report(rpath, report)
                    return FAULT_EXIT
                _child_log(f"failed (stays on MIOpen): {type(exc).__name__}: {str(exc)[:300]}")
                report["done"].append(spec["key"])
                report["current"] = None
                _write_child_report(rpath, report)
                continue
            finally:
                x = w = b = None
            _merge_manifest(path, keys = (spec["key"],))
            report["done"].append(spec["key"])
            report["current"] = None
            _write_child_report(rpath, report)
    return 0


def _default_on_vae(name: str) -> bool:
    if name not in DEFAULT_ON_VAES:
        return False
    kill = VAE_KILL_ENVS.get(name)
    return not (kill and (os.environ.get(kill) or "").strip().lower() in _FALSE)


def install(vae: Any, logger: Any = None) -> int:
    """Wrap each eligible nn.Conv3d; the device is re-checked per call because placement can follow install."""
    if vae is None or not requested() or not callable(getattr(vae, "modules", None)):
        return 0
    if _env_mode() is None and not _default_on_vae(type(vae).__name__):
        return 0
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch
    except Exception:  # noqa: BLE001
        return 0
    if not is_rocm_torch(torch) or not torch.cuda.is_available():
        return 0
    arch = _device_arch(torch, None)
    if not arch_enabled(arch):
        return 0
    if _kernels() is None:
        if logger is not None:
            logger.info(
                "diffusion.rocm_triton_conv3d: Triton conv3d unavailable (%s)",
                _STATE.get("import_error"),
            )
        return 0
    mod = _kernels()
    mod.ALLOW_WINOGRAD = winograd_enabled()
    mod.KEEP_WINOGRAD_FILTERS = type(vae).__name__ not in ONE_PASS_VAES
    pictures = _default_on_vae(type(vae).__name__)  # not in a VAE that only the env switched on
    n = 0
    for m in vae.modules():
        if (
            not (isinstance(m, torch.nn.Conv3d) or (pictures and _picture_conv(torch, m)))
            or m.groups != 1
            or m.padding_mode != "zeros"
        ):
            continue
        current = m._conv_forward
        if getattr(current, "_unsloth_triton_conv3d", False):
            continue
        m._conv_forward = _make_conv_forward(m, current, logger)
        n += 1
    if n and logger is not None:
        tuned = arch.split(":")[0] in TUNED_ARCHES
        logger.info(
            "diffusion.rocm_triton_conv3d: %d %s convolutions routed to the Triton conv3d on %s%s%s",
            n,
            type(vae).__name__,
            arch,
            "" if tuned else " (gfx1151 kernel tables)",
            " (Winograd routes on)" if mod.ALLOW_WINOGRAD else "",
        )
    return n


def uninstall(vae: Any) -> int:
    """Unwrap vae and drop the weight packs."""
    cancel_pending()
    n = 0
    for m in getattr(vae, "modules", lambda: [])():
        fwd = m.__dict__.get("_conv_forward")
        if getattr(fwd, "_unsloth_triton_conv3d", False):
            del m.__dict__["_conv_forward"]
            n += 1
    if n and _STATE.get("mod") is not None:
        try:
            from .rocm_triton_conv3d._prepack import clear_conv3d_weight_pack_caches
            clear_conv3d_weight_pack_caches()
        except Exception:  # noqa: BLE001 - stand-in module / no Triton: nothing cached
            pass
    return n
