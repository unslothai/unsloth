# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Attention backend: auto picks cuDNN on NVIDIA with a speed profile (Blackwell stays native if
torch picks cuDNN, unless UNSLOTH_DIFFUSION_BLACKWELL_NATIVE_ATTN=0); native, cudnn,
flash/flash3/flash4, sage, xformers, aiter; unavailable falls back to native (aiter on ROCm without diffusers' local
backend: the auto pick); torch/diffusers lazy."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import os
import re
import threading
import weakref
from typing import Any, Callable, Optional
from .diffusion_compiling import is_compiling as _thread_compiling
from .diffusion_probe_cache import CardStore

ATTN_AUTO = "auto"
ATTN_NATIVE = "native"

_ALIASES: dict[str, str] = {
    "native": "native",
    "sdpa": "native",
    "cudnn": "_native_cudnn",
    "flash": "flash",
    "flash2": "flash",
    "flash3": "_flash_3_hub",
    "flash4": "flash_4_hub",
    "sage": "sage",
    "xformers": "xformers",
    "aiter": "aiter",
    # Studio's INT8 attention kernel: the automatic native pick, with the strided processors routed to the kernel
    "unsloth_int8": "unsloth_int8",
    # torch SDPA pinned to its flash kernel (no flash_attn package needed)
    "flash_sdpa": "_native_flash",
}
ATTN_ALIASES = (ATTN_AUTO,) + tuple(dict.fromkeys(_ALIASES))
_DISPATCHER_NAMES: dict[str, str] = {
    "_native_flash": "flash_sdpa",
    "_native_cudnn": "cudnn",
    "_flash_3_hub": "flash3",
    "flash_4_hub": "flash4",
    "sage_hub": "sage",
}


def canonical_attention_request(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    folded = value.strip().lower()
    return _DISPATCHER_NAMES.get(folded, folded)


def normalize_attention_backend(value: Optional[str]) -> Optional[str]:
    if value is None:
        return ATTN_AUTO
    normalized = canonical_attention_request(str(value))
    if not normalized:
        return ATTN_AUTO
    if normalized not in ATTN_ALIASES:
        raise ValueError(
            f"Unsupported attention_backend '{value}'. Use one of: {', '.join(ATTN_ALIASES)}."
        )
    return normalized


# Kernels that need a specific CUDA arch at run time: (min, max-exclusive) capability.
_ARCH_CAPABILITY: dict[str, tuple[tuple[int, int], Optional[tuple[int, int]]]] = {
    "_flash_3_hub": ((9, 0), (10, 0)),  # Hopper (SM90) only
    "flash_4_hub": (
        (10, 0),
        None,
    ),  # SM100+; sm110 / sm120 unverified, so _fa4_kernel_runs also checks each card
}


def _cuda_capability() -> Optional[tuple[int, int]]:
    """(major, minor) compute capability of the active CUDA device, or None if unknown."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return tuple(torch.cuda.get_device_capability())  # type: ignore[return-value]
    except Exception:  # noqa: BLE001
        return None


def _backend_arch_supported(backend: str) -> bool:
    """An unknown CUDA arch is True, so it never blocks."""
    bounds = _ARCH_CAPABILITY.get(backend)
    if bounds is None:
        return True
    have = _cuda_capability()
    if have is None:
        return True
    low, high = bounds
    return have >= low and (high is None or have < high)


def _is_cuda_nvidia(target: Any) -> bool:
    if getattr(target, "device", None) != "cuda":
        return False
    try:
        import torch

        # torch.version.hip alone misreads AMD wheels that tag only __version__.
        from core._torchao_stub import _module_is_rocm
        return not _module_is_rocm(torch)
    except Exception:  # noqa: BLE001
        return False


# flash_sdp_enabled reports the user toggle, not a working kernel, so probe actual execution.
SDPA_FLASH = "flash"
SDPA_MEM_EFFICIENT = "mem_efficient"
SDPA_CUDNN = "cudnn"
SDPA_MATH = "math"

# Backends whose working set is O(N): they never materialise the score matrix.
_SDPA_SUBQUADRATIC = (SDPA_FLASH, SDPA_MEM_EFFICIENT, SDPA_CUDNN)

_SDPA_PROBE_LOCK = threading.Lock()
# (indexed device, dtype name) -> capability; process flags are applied on every read.
_SDPA_PROBE_CACHE: dict[tuple[str, str], tuple[str, ...]] = {}


# An incomplete ROCm probe is retried, but not by every check of the same load.
_ROCM_PROBE_RETRY_S = 120.0
_ROCM_PROBE_INCOMPLETE: dict[tuple[str, str], float] = {}
# Keys whose unanswered probe forced MATH: they read as math-only until a probe answers.
_ROCM_PROBE_FORCED_MATH: set[tuple[str, str]] = set()

# Candidate-card probes must not flip the process-wide SDPA switches the running card also uses.
_SDPA_PROBE_READ_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_sdpa_probe_read_only", default = False
)


@contextlib.contextmanager
def read_only_sdpa_probe():
    token = _SDPA_PROBE_READ_ONLY.set(True)
    try:
        yield
    finally:
        _SDPA_PROBE_READ_ONLY.reset(token)


# AOTriton refuses the archs it lists as experimental unless TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1, which Studio sets
# process-wide (main.py) so gfx1151 / gfx1100 do not fall back to MATH on AOTriton < 0.12. The opt-in is measured only on the
# archs below. AOTriton 0.12b added the gfx1103 / gfx1152 / gfx1153 iGPUs as experimental, and on a Radeon 780M (gfx1103) those
# kernels hung the GPU, both in the probe children and in the text encoder (#17985). Elsewhere the children probe with the
# opt-in off, so AOTriton's own release list decides, and the parent keeps only fused kernels a child confirmed.
ROCM_AOTRITON_EXPERIMENTAL_ENV = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"
ROCM_AOTRITON_EXPERIMENTAL_VERIFIED_ARCHS = frozenset(
    ("gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1101", "gfx1151", "gfx1200", "gfx1201")
)
_ROCM_UNVERIFIED_LOGGED: set[str] = set()


def _rocm_device_arch(device: str) -> str:
    try:
        import torch

        from .rocm_bf16 import _device_gfx_arch
        return _device_gfx_arch(torch, torch.device(device).index)
    except Exception:  # noqa: BLE001
        return ""


def _rocm_kfd_silicon_archs(device: str) -> Optional[list[str]]:
    """KFD's silicon target for ``device``; every KFD GPU's when the physical index cannot be resolved."""
    try:
        import torch

        from utils.hardware.amd import amd_kfd_gpu_gfx_targets

        from .sd_cpp_backend import _physical_index_of

        targets = amd_kfd_gpu_gfx_targets()
        if not targets:
            return targets
        physical, _masked = _physical_index_of(torch.device(device).index or 0)
        if physical is not None and 0 <= physical < len(targets):
            return [targets[physical]]
        return targets
    except Exception:  # noqa: BLE001
        return None


def _rocm_aotriton_experimental_verified(device: str) -> bool:
    """An unreadable arch counts as unverified."""
    verified = ROCM_AOTRITON_EXPERIMENTAL_VERIFIED_ARCHS
    if _rocm_device_arch(device) not in verified:
        return False
    import sys

    if sys.platform.startswith("linux") and any(
        key.startswith("HSA_OVERRIDE_GFX_VERSION") and value.strip()
        for key, value in os.environ.items()
    ):
        # The override renames the target torch reports; the kernels still run on the silicon KFD names.
        silicon = _rocm_kfd_silicon_archs(device)
        return bool(silicon) and all(arch in verified for arch in silicon)
    return True


def _rocm_children_experimental(device: str) -> bool:
    # UNSLOTH_ALLOW_ROCM_FUSED_SDPA=1 keeps the parent's fused kernels on, so the children must probe those.
    return not _rocm_guard_allowed() or _rocm_aotriton_experimental_verified(device)


def _probe_rocm_sdpa_kernels(device: str, dtype: Any) -> tuple[str, ...]:
    import time

    key = (device, str(dtype))
    last = _ROCM_PROBE_INCOMPLETE.get(key)
    if last is not None and time.monotonic() - last < _ROCM_PROBE_RETRY_S:
        if key not in _ROCM_PROBE_FORCED_MATH:
            return ()
        if not _SDPA_PROBE_READ_ONLY.get():
            # A read-only probe recorded it without touching the flags: the parent must run what this reports.
            try:
                _apply_rocm_guard((SDPA_MATH,))
            except Exception:  # noqa: BLE001 - a diagnostic may never fail a load
                pass
        return (SDPA_MATH,)
    available = _rocm_sdpa_children_stored(device, dtype)
    if available:
        _ROCM_PROBE_INCOMPLETE.pop(key, None)
        _ROCM_PROBE_FORCED_MATH.discard(key)
        if (
            not _SDPA_PROBE_READ_ONLY.get()
            and _rocm_guard_allowed()
            and str(dtype) in ("torch.float16", "torch.bfloat16")
        ):
            try:
                _apply_rocm_guard(available)
            except Exception:  # noqa: BLE001 - a diagnostic may never fail a load
                pass
    else:
        _ROCM_PROBE_INCOMPLETE[key] = time.monotonic()
        if str(dtype) in ("torch.float16", "torch.bfloat16") and not _rocm_children_experimental(
            device
        ):
            # No child answered, so fused kernels are unconfirmed: report MATH so callers bound the score matrix.
            try:
                if not _SDPA_PROBE_READ_ONLY.get():
                    _apply_rocm_guard((SDPA_MATH,))
                _ROCM_PROBE_FORCED_MATH.add(key)
                return (SDPA_MATH,)
            except Exception:  # noqa: BLE001 - a diagnostic may never fail a load
                pass
    return available


_SDPA_CHILD_SOURCES = ("diffusion_attention.py", "rocm_sdpa_probe.py")
_SDPA_CHILD_STORE: list = []  # [Namespace or None]
# Namespace tables are not thread-safe; never hold this while the children run.
_SDPA_CHILD_STORE_LOCK = threading.Lock()


def _sdpa_child_store() -> Any:
    if not _SDPA_CHILD_STORE:
        try:
            from .diffusion_probe_cache import Namespace
            _SDPA_CHILD_STORE.append(
                Namespace("rocm_sdpa_children", _SDPA_CHILD_SOURCES, quant_sources = False)
            )
        except Exception:  # noqa: BLE001
            _SDPA_CHILD_STORE.append(None)
    return _SDPA_CHILD_STORE[0]


# One set of children per card and dtype: a concurrent load takes their answer, even an empty one.
_SDPA_CHILD_TURNS: dict = {}


def rocm_sdpa_answer_ahead(device: str, dtype: Any) -> bool:
    """Have the children's answer stored before a load asks; no flag of this process changes."""
    try:
        return bool(_rocm_sdpa_children_stored(device, dtype))
    except Exception:  # noqa: BLE001 - the load asks for itself
        return False


def _rocm_sdpa_children_stored(device: str, dtype: Any) -> tuple[str, ...]:
    with _SDPA_CHILD_STORE_LOCK:
        turn, unanswered = _SDPA_CHILD_TURNS.setdefault(
            (str(device), str(dtype)), (threading.Lock(), threading.Event())
        )
    waited = not turn.acquire(blocking = False)
    if waited:
        turn.acquire()
    try:
        if waited and unanswered.is_set():
            return ()
        unanswered.clear()
        answer = _rocm_sdpa_children_answer(device, dtype)
        if not answer:
            unanswered.set()
        return answer
    finally:
        turn.release()


def _rocm_sdpa_children_answer(device: str, dtype: Any) -> tuple[str, ...]:
    """An incomplete answer (a child timed out or crashed) is never stored."""
    arch = _rocm_device_arch(device)
    slot = (
        f"{arch}:{str(dtype).removeprefix('torch.')}:experimental={int(_rocm_children_experimental(device))}"
        if arch
        else None
    )
    with _SDPA_CHILD_STORE_LOCK:
        ns = _sdpa_child_store() if slot else None
        try:
            hit = None if ns is None else ns.get(str(device), slot)
        except Exception:  # noqa: BLE001
            hit = None
    if ns is not None:
        known = (SDPA_MATH, SDPA_FLASH, SDPA_MEM_EFFICIENT)
        if (
            isinstance(hit, list)
            and hit
            and hit[0] == SDPA_MATH
            and all(isinstance(name, str) and name in known for name in hit)
        ):
            _module_logger().info(
                "diffusion.attention: ROCm SDPA kernels on %s (%s) from the probe cache: %s",
                device,
                str(dtype),
                ", ".join(hit),
            )
            return tuple(hit)
    available = _run_rocm_sdpa_children(device, dtype)
    if available and ns is not None:
        try:
            with _SDPA_CHILD_STORE_LOCK:
                ns.put(str(device), slot, list(available))
        except Exception:  # noqa: BLE001 - a cache write never fails a load
            pass
    return available


def _run_rocm_sdpa_children(device: str, dtype: Any) -> tuple[str, ...]:
    """Isolate each backend's HIP error state from Studio and from the other probes."""
    from concurrent.futures import ThreadPoolExecutor
    import json
    from pathlib import Path
    import subprocess
    import sys
    from utils.child_stdio import utf8_child_env
    from utils.native_path_leases import child_env_without_native_path_secret
    from utils.rocm_blas_env import add_torch_matmul_env
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs
    from utils.torch_device_probe import ROCM_DLL_DIRS_ENV_VAR, _rocm_dll_directories
    from .rocm_sdpa_probe import RESULT_PREFIX

    # A fresh interpreter lacks main.py's ROCm DLL registrations.
    child_env = child_env_without_native_path_secret()
    dll_directories = _rocm_dll_directories()
    if dll_directories:
        child_env[ROCM_DLL_DIRS_ENV_VAR] = os.pathsep.join(dll_directories)
    # Their reference is a 16-bit matmul.
    add_torch_matmul_env(child_env)
    if not _rocm_children_experimental(device):
        # "0" is check_env's opt-out: AOTriton's experimental archs answer "No available kernel".
        child_env[ROCM_AOTRITON_EXPERIMENTAL_ENV] = "0"
        if device not in _ROCM_UNVERIFIED_LOGGED:
            _ROCM_UNVERIFIED_LOGGED.add(device)
            _module_logger().info(
                "diffusion.attention: %s (%s) is not an arch AOTriton's experimental SDPA kernels are verified on; "
                "probing fused SDPA with them off. %s=1 keeps them.",
                device,
                _rocm_device_arch(device) or "unknown arch",
                ROCM_FUSED_SDPA_ALLOW_ENV,
            )

    def probe(backend: str) -> str:
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("rocm_sdpa_probe.py")),
                    device,
                    str(dtype).removeprefix("torch."),
                    backend,
                ],
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 45,
                env = utf8_child_env(child_env),
                **windows_hidden_subprocess_kwargs(),
            )
            replies = [
                line[len(RESULT_PREFIX) :]
                for line in result.stdout.splitlines()
                if line.startswith(RESULT_PREFIX)
            ]
            return json.loads(replies[-1]) if result.returncode == 0 and replies else "unknown"
        except Exception:
            return "unknown"

    if probe("MATH") != "available":
        return ()
    # One child per backend: an in-process fused failure would poison Studio.
    candidates = (
        (SDPA_FLASH, "FLASH_ATTENTION"),
        (SDPA_MEM_EFFICIENT, "EFFICIENT_ATTENTION"),
    )
    with ThreadPoolExecutor(max_workers = 2) as executor:
        statuses = list(executor.map(probe, (backend for _, backend in candidates)))
    available = [SDPA_MATH]
    for (name, _), status in zip(candidates, statuses):
        if status not in ("available", "unavailable", "failed"):
            return ()
        if status == "available":
            available.append(name)
    return tuple(available)


def _enabled_sdpa_kernels(kernels: tuple[str, ...]) -> tuple[str, ...]:
    if not kernels:
        return ()
    import torch

    flags = {
        SDPA_FLASH: "flash_sdp_enabled",
        SDPA_MEM_EFFICIENT: "mem_efficient_sdp_enabled",
        SDPA_CUDNN: "cudnn_sdp_enabled",
        SDPA_MATH: "math_sdp_enabled",
    }
    return tuple(k for k in kernels if getattr(torch.backends.cuda, flags[k], lambda: True)())


MPS_PREFILL_ATTENTION_OFF_ENV = "PYTORCH_MPS_DISABLE_PREFILL_ATTENTION"
MPS_PREFILL_HEAD_DIMS = frozenset((32, 64, 72, 80, 96, 128, 256))


def mps_prefill_supported() -> bool:
    import torch
    if os.environ.get(MPS_PREFILL_ATTENTION_OFF_ENV, "0") != "0":
        return False
    return _version_tuple(torch.__version__)[:2] >= (2, 13)


def mps_prefill_attention(
    query: Any,
    key: Any,
    value: Any,
    attn_mask: Any = None,
    seq_dim: int = -2,
) -> bool:
    """False means the MPSGraph path, which materialises the score matrix; ``seq_dim`` is the query's sequence axis."""
    import torch

    if (
        getattr(getattr(query, "device", None), "type", None) != "mps"
        or not mps_prefill_supported()
    ):
        return False
    if query.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    # torch converts a bool mask to q's dtype; a float mask of another dtype falls back.
    if attn_mask is not None and attn_mask.dtype not in (torch.bool, query.dtype):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)):
        return False
    return (
        query.shape[seq_dim] > 8
        and key.shape[seq_dim] > 0
        and query.shape[-1] == value.shape[-1]
        and query.shape[-1] in MPS_PREFILL_HEAD_DIMS
    )


def _mps_sdpa_kernels() -> tuple[str, ...]:
    """MPS ignores ``sdpa_kernel``, so answer from the build; head dims are not checked here."""
    return (SDPA_FLASH, SDPA_MATH) if mps_prefill_supported() else (SDPA_MATH,)


_CUDA_SDPA_CHILD = """
import json, sys, torch
from core.inference import diffusion_attention as attention
full = []
try:
    kernels = attention._probe_sdpa_kernels(sys.argv[1], getattr(torch, sys.argv[2]), full.append)
except Exception as exc:
    if not attention._is_out_of_memory(exc):
        raise
    kernels, full = (), [exc]
print("UNSLOTH_SDPA_PROBE " + json.dumps([kernels, not full]))
"""
_CUDA_SDPA_STORE = CardStore(
    "cuda_sdpa", ("diffusion_attention.py", "diffusion_sdpa_pin.py"), quant_sources = False
)
_CUDA_SDPA_CHILD_LOCK = threading.Lock()
_CUDA_SDPA_CHILD_FULL: dict[tuple[str, str], tuple[float, tuple[str, ...]]] = {}


class _IncompleteKernels(tuple):
    """A full card cut the probe short: a load must ask again."""


def _cuda_sdpa_kernels_from_child(device: str, dtype: Any) -> Optional[tuple[str, ...]]:
    """Asked in a throwaway child: the CUDA context a probe opens here holds VRAM until Studio exits. None when no
    child answered."""
    import json
    from pathlib import Path
    import subprocess
    import sys
    import time

    from utils.child_stdio import utf8_child_env
    from utils.native_path_leases import child_env_without_native_path_secret
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    name = str(dtype).removeprefix("torch.")
    index = device.partition(":")[2] or "0"
    known = (SDPA_FLASH, SDPA_MEM_EFFICIENT, SDPA_CUDNN, SDPA_MATH)
    # Held while the child runs, so previews asked together share one.
    with _CUDA_SDPA_CHILD_LOCK:
        hit = _CUDA_SDPA_STORE.get(index, name)
        if isinstance(hit, list) and hit and all(kernel in known for kernel in hit):
            return tuple(hit)
        full = _CUDA_SDPA_CHILD_FULL.get((index, name))
        if full is not None and time.monotonic() - full[0] < _ROCM_PROBE_RETRY_S:
            return full[1]
        env = child_env_without_native_path_secret()
        backend = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (backend, env.get("PYTHONPATH"))))
        try:
            result = subprocess.run(
                [sys.executable, "-c", _CUDA_SDPA_CHILD, device, name],
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 60,
                env = utf8_child_env(env),
                **windows_hidden_subprocess_kwargs(),
            )
            replies = [
                line.partition(" ")[2]
                for line in result.stdout.splitlines()
                if line.startswith("UNSLOTH_SDPA_PROBE ")
            ]
            kernels, complete = json.loads(replies[-1])
        except Exception:  # noqa: BLE001 - the caller probes in-process instead
            return None
        if complete:
            _CUDA_SDPA_STORE.put(index, name, kernels)
            return tuple(kernels)
        answer = _IncompleteKernels(kernels)
        _CUDA_SDPA_CHILD_FULL[(index, name)] = (time.monotonic(), answer)
        return answer


def _is_out_of_memory(exc: BaseException) -> bool:
    from .diffusion_transformer_quant import _is_out_of_memory as out_of_memory
    return out_of_memory(exc)


def _probe_sdpa_kernels(
    device: str,
    dtype: Any,
    out_of_memory: Optional[Callable[[BaseException], Any]] = None,
) -> tuple[str, ...]:
    import torch
    from torch.nn.attention import SDPBackend

    from .diffusion_sdpa_pin import CUDNN, EFFICIENT, FLASH, MATH, pinned_sdpa

    candidates = (
        (SDPA_FLASH, FLASH, "FLASH_ATTENTION"),
        (SDPA_MEM_EFFICIENT, EFFICIENT, "EFFICIENT_ATTENTION"),
        (SDPA_CUDNN, CUDNN, "CUDNN_ATTENTION"),
        (SDPA_MATH, MATH, "MATH"),
    )
    from core._torchao_stub import _module_is_rocm

    if device.split(":")[0] == "mps":
        return _mps_sdpa_kernels()
    if device.split(":")[0] == "cuda" and _module_is_rocm(torch):
        return _probe_rocm_sdpa_kernels(device, dtype)
    if device.split(":")[0] == "cuda":
        from .diffusion_device import cuda_image_plan

        # Reserved memory means this process already holds the card's context.
        if cuda_image_plan() and not torch.cuda.memory_reserved(device):
            answer = _cuda_sdpa_kernels_from_child(device, dtype)
            if answer is not None:
                return answer
    # Fused kernels reject some head_dims that a 1-element probe misses.
    q = torch.zeros((1, 2, 8, 64), device = device, dtype = dtype)
    available: list[str] = []
    for name, kind, backend in candidates:
        if not hasattr(SDPBackend, backend):
            continue
        try:
            out = pinned_sdpa(kind, q, q, q)
            # Windows ROCm raises a failed fused launch only at the next checked kernel: take it here.
            out.float().sum().item()
            available.append(name)
        except Exception as exc:  # noqa: BLE001 - "No available kernel" is the answer, not an error
            if out_of_memory is not None and _is_out_of_memory(exc):
                out_of_memory(exc)
            continue
    return tuple(available)


def available_sdpa_kernels(target: Any) -> tuple[str, ...]:
    """Empty when the probe cannot run; never read that as math-only."""
    kernels = _sdpa_capability(target)
    if _target_device(target).split(":")[0] == "mps":
        # MPS dispatch ignores the torch.backends.cuda toggles.
        return kernels
    return _enabled_sdpa_kernels(kernels)


def _target_device(target: Any) -> str:
    return str(getattr(target, "torch_device", None) or getattr(target, "device", "") or "")


def _sdpa_capability(target: Any) -> tuple[str, ...]:
    device = _target_device(target)
    if device == "cuda":
        ordinal = getattr(target, "ordinal", None)
        device = f"cuda:{ordinal}" if ordinal is not None else _indexed_cuda_device(device)
    if not device:
        return ()
    dtype = getattr(target, "dtype", None)
    if dtype is None:
        try:
            import torch

            # Fused kernels are half-precision only.
            dtype = torch.float16
        except Exception:  # noqa: BLE001
            return ()
    key = (device, str(dtype))
    with _SDPA_PROBE_LOCK:
        cached = _SDPA_PROBE_CACHE.get(key)
        if cached is not None:
            return cached
    try:
        available = _probe_sdpa_kernels(device, dtype)
    except Exception:  # noqa: BLE001 - a probe is a diagnostic; it may never fail a load
        available = ()
    # Retried, so never memoized: no answer (the probe failed), a forced MATH and a full card's partial answer.
    if not available or key in _ROCM_PROBE_FORCED_MATH or isinstance(available, _IncompleteKernels):
        return available
    with _SDPA_PROBE_LOCK:
        return _SDPA_PROBE_CACHE.setdefault(key, available)


def _family_sdpa_kernels(target: Any, head_dims: Any = None) -> tuple[str, ...]:
    kernels = available_sdpa_kernels(target)
    if (
        head_dims
        and _target_device(target).split(":")[0] == "mps"
        and not set(head_dims) <= MPS_PREFILL_HEAD_DIMS
    ):
        return tuple(k for k in kernels if k not in _SDPA_SUBQUADRATIC)
    return kernels


def sdpa_math_only(target: Any, head_dims: Any = None) -> bool:
    """An empty probe answer is False."""
    available = _family_sdpa_kernels(target, head_dims)
    if not available:
        return False
    return SDPA_MATH in available and not any(k in available for k in _SDPA_SUBQUADRATIC)


def sdpa_subquadratic_confirmed(target: Any, head_dims: Any = None) -> bool:
    """An unanswered probe is False."""
    return any(k in _SDPA_SUBQUADRATIC for k in _family_sdpa_kernels(target, head_dims))


SDPA_MATH_ONLY_MESSAGE = (
    "attention has no fused kernel on this device, so it will run on the SDPA math backend, "
    "which materialises the full attention score matrix (batch x heads x tokens x tokens, 4 bytes "
    "per element). Peak VRAM then grows with the SQUARE of the token count -- resolution x frames "
    "for video -- and can exceed the card by many times even for a small model. Lower the "
    "resolution or the frame count, or install a backend with a working kernel for this GPU."
)

SDPA_MATH_ONLY_MPS_OLD_TORCH_MESSAGE = (
    "PyTorch {torch} has no fused MPS attention kernel, so attention runs on the MPSGraph math path, which "
    "materialises the full attention score matrix: several times slower, and peak memory grows with the "
    "SQUARE of the token count -- resolution x frames for video. Upgrade to PyTorch 2.13 or newer: in the "
    "desktop app, Settings > Repair install upgrades it; otherwise rerun the installer with "
    "UNSLOTH_TORCH_UPGRADE=1. Until then, lower the resolution or the frame count."
)
SDPA_MATH_ONLY_MPS_MESSAGE = (
    "attention here runs on the MPSGraph math path ({why}), which materialises the full attention score "
    "matrix, so peak memory grows with the SQUARE of the token count -- resolution x frames for video. "
    "Lower the resolution or the frame count."
)


def sdpa_math_only_message(target: Any = None) -> str:
    if _target_device(target).split(":")[0] != "mps":
        return SDPA_MATH_ONLY_MESSAGE
    import torch

    if _version_tuple(torch.__version__)[:2] < (2, 13):
        return SDPA_MATH_ONLY_MPS_OLD_TORCH_MESSAGE.format(torch = torch.__version__)
    if os.environ.get(MPS_PREFILL_ATTENTION_OFF_ENV, "0") != "0":
        why = f"{MPS_PREFILL_ATTENTION_OFF_ENV} turns the fused kernel off"
    else:
        why = "the fused MPS kernel does not cover this model's attention head size"
    return SDPA_MATH_ONLY_MPS_MESSAGE.format(why = why)


def warn_if_sdpa_math_only(
    target: Any,
    logger: Any = None,
    head_dims: Any = None,
) -> bool:
    if not sdpa_math_only(target, head_dims):
        return False
    if logger is not None:
        logger.warning(
            "diffusion.attention.math_only: device=%s dtype=%s kernels=%s -- %s",
            getattr(target, "device", None),
            getattr(target, "dtype", None),
            ",".join(_family_sdpa_kernels(target, head_dims)) or "none",
            sdpa_math_only_message(target),
        )
    return True


ROCM_FUSED_SDPA_ALLOW_ENV = "UNSLOTH_ALLOW_ROCM_FUSED_SDPA"
_ROCM_GUARD_DISABLED: set[str] = set()


def guard_rocm_fused_sdpa(target: Any, logger: Any = None) -> tuple[str, ...]:
    """Disable failed ROCm fused backends only after math has been verified in isolation."""
    if not _is_cuda_rocm(target):
        return ()
    if not _rocm_guard_allowed():
        return ()
    import torch

    from types import SimpleNamespace
    from .rocm_bf16 import rocm_bf16_supported

    device = str(getattr(target, "torch_device", None) or getattr(target, "device", "cuda"))
    ordinal = getattr(target, "ordinal", None)
    if device == "cuda":
        device = f"cuda:{ordinal}" if ordinal is not None else _indexed_cuda_device(device)
    dtype = getattr(target, "dtype", None)
    if dtype not in (torch.float16, torch.bfloat16):
        dtype = (
            torch.bfloat16
            if rocm_bf16_supported(torch, torch.device(device).index)
            else torch.float16
        )
    available = _sdpa_capability(SimpleNamespace(device = device, dtype = dtype))
    return _apply_rocm_guard(available, logger)


def guard_rocm_fused_sdpa_cards(
    devices: Any,
    dtype: Any,
    logger: Any = None,
) -> tuple[str, ...]:
    """Switches are process-wide, so only kernels that ran on ALL cards stay on."""
    from types import SimpleNamespace

    if not _is_cuda_rocm(SimpleNamespace(device = "cuda")) or not _rocm_guard_allowed():
        return ()
    if dtype is None:
        import torch
        dtype = torch.float16  # _sdpa_capability's default
    if str(dtype) not in ("torch.float16", "torch.bfloat16"):
        return ()
    answers = []
    with read_only_sdpa_probe():
        for device in devices:
            available = _sdpa_capability(SimpleNamespace(device = str(device), dtype = dtype))
            if available:
                answers.append(available)
    if not answers:
        return ()
    common = tuple(k for k in answers[0] if all(k in a for a in answers[1:]))
    return _apply_rocm_guard(common, logger)


def _rocm_guard_allowed() -> bool:
    return os.environ.get(ROCM_FUSED_SDPA_ALLOW_ENV, "").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    )


def _apply_rocm_guard(available: tuple[str, ...], logger: Any = None) -> tuple[str, ...]:
    if SDPA_MATH not in available:
        return ()
    import torch

    disabled = []
    for name, enabled, switch in (
        (SDPA_FLASH, torch.backends.cuda.flash_sdp_enabled, torch.backends.cuda.enable_flash_sdp),
        (
            SDPA_MEM_EFFICIENT,
            torch.backends.cuda.mem_efficient_sdp_enabled,
            torch.backends.cuda.enable_mem_efficient_sdp,
        ),
    ):
        if name in available:
            # The flags are process-wide: re-enable only what this guard turned off for another card.
            if name in _ROCM_GUARD_DISABLED and not enabled():
                switch(True)
            _ROCM_GUARD_DISABLED.discard(name)
        elif enabled():
            switch(False)
            _ROCM_GUARD_DISABLED.add(name)
            disabled.append(name)
    if disabled:
        (logger or _module_logger()).warning(
            "diffusion.attention: disabled unavailable ROCm SDPA kernels %s; using the remaining kernels. "
            "If fused kernels are expected on this GPU, run 'unsloth studio update' to repair "
            "the AMD device packages. %s=1 skips this check.",
            ", ".join(disabled),
            ROCM_FUSED_SDPA_ALLOW_ENV,
        )
    return tuple(disabled)


# gfx1151: strided k/v is far slower than copying first once a head outgrows L2 (pytorch/pytorch#190154).
ROCM_CONTIGUOUS_KV_ENV = "UNSLOTH_DIFFUSION_ROCM_CONTIGUOUS_KV"
ROCM_CONTIGUOUS_KV_ARCHES = ("gfx1151",)
ROCM_CONTIGUOUS_KV_ATTR = "_unsloth_rocm_contiguous_kv"
_ROCM_CONTIGUOUS_KV_L2: dict[int, int] = {}  # device index -> L2 bytes, gfx1151 cards only
# Discrete RDNA: strided k/v is slower only at a power-of-two token stride >= 8 KiB, above these k + v bytes.
ROCM_CONTIGUOUS_KV_MIN_BYTES: dict[str, tuple[int, int]] = {
    "gfx1200": (67 * 1024**2, 8 * 1024),
    "gfx1201": (136 * 1024**2, 8 * 1024),
}
_ROCM_CONTIGUOUS_KV_BYTES: dict[
    int, tuple[int, int]
] = {}  # device index -> (k + v byte floor, stride floor)


def _rocm_contiguous_kv_wanted(key: Any, value: Any) -> bool:
    """Takes ``[B, S, H, D]`` k/v; gfx1151 compares one head to L2, discrete RDNA uses byte and stride floors."""
    try:
        if key.dim() != 4 or value.dim() != 4:
            return False
        index = key.device.index
        strided = [t for t in (key, value) if not t.permute(0, 2, 1, 3).is_contiguous()]
        l2 = _ROCM_CONTIGUOUS_KV_L2.get(index)
        if l2:
            return sum(t.shape[1] * t.shape[3] for t in strided) * key.element_size() > l2
        floors = _ROCM_CONTIGUOUS_KV_BYTES.get(index)
        if not floors or not strided:
            return False
        min_bytes, min_stride = floors
        if min_stride:
            stride = key.stride(1) * key.element_size()
            if stride < min_stride or stride & (stride - 1):
                return False
        return (key.numel() + value.numel()) * key.element_size() >= min_bytes
    except Exception:  # noqa: BLE001
        return False


ROCM_HEADS_MAJOR_COPY_ENV = "UNSLOTH_DIFFUSION_ROCM_HEADS_MAJOR_COPY"
_HM_ROWS = 64
_HM_FAILED = [False]  # a launch / JIT failure (not an OOM): the stock copy from then on
HM_STATS = {"fast": 0}


@functools.lru_cache(maxsize = None)
def _heads_major_kernel() -> Any:
    import triton
    import triton.language as tl

    from .triton_closure_globals import publish

    # S / H vary per request and model; specialising them only multiplies JIT variants (D keeps rows aligned)
    @triton.jit(do_not_specialize = ["S", "H"])
    def _heads_major_copy(src_ptr, dst_ptr, S, H, sb, ss, sh, D: tl.constexpr, ROWS: tl.constexpr):
        # one (batch, head) x ROWS tokens per program; each token row is D contiguous elements on both sides
        bh = tl.program_id(0).to(tl.int64)
        b = bh // H
        h = bh - b * H
        rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, D)
        mask = rows[:, None] < S
        src = src_ptr + b * sb + h * sh + rows.to(tl.int64)[:, None] * ss + cols[None, :]
        dst = dst_ptr + bh * S * D + rows.to(tl.int64)[:, None] * D + cols[None, :]
        tl.store(dst, tl.load(src, mask = mask), mask = mask)

    return publish(_heads_major_copy)


def _hm_enabled() -> bool:
    return not _HM_FAILED[0] and os.environ.get(
        ROCM_HEADS_MAJOR_COPY_ENV, ""
    ).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _wrapped_or_traced(torch: Any, t: Any) -> bool:
    """True for tensors the raw-pointer copy must not see (functorch, forward AD, modes, tracing) or on any error."""
    try:
        from .diffusion_native_w8a8_cuda import eager_traced

        if eager_traced():
            return True
        functorch = getattr(
            getattr(torch._C, "_functorch", None), "is_functorch_wrapped_tensor", None
        )
        if functorch is not None and functorch(t):
            return True
        if torch.autograd.forward_ad.unpack_dual(t)[1] is not None:
            return True
        if getattr(torch, "_is_zerotensor", lambda x: False)(t) or (t.numel() and not t.data_ptr()):
            return True
        from torch.utils._python_dispatch import _get_current_dispatch_mode

        return _get_current_dispatch_mode() is not None
    except Exception:  # noqa: BLE001
        return True


def _fast_heads_major(t: Any) -> Any:
    """Bit-identical ``t.permute(0, 2, 1, 3).contiguous()`` for ``[B, S, H, D]``; None when t does not qualify."""
    try:
        compiling = _thread_compiling()
    except Exception:  # noqa: BLE001
        compiling = True
    if compiling or not _hm_enabled():
        return None
    import torch

    if (
        type(t) is not torch.Tensor  # FakeTensor and other Python subclasses
        or t.layout != torch.strided
        or not t.is_cuda
        or t.requires_grad
        or t.is_neg()
        or t.is_conj()
        or t.dim() != 4
        or t.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or t.stride(3) != 1
        or t.shape[3] not in (64, 128, 256)
        or t.shape[1] > 65535 * _HM_ROWS
    ):
        return None
    if _wrapped_or_traced(torch, t):
        return None
    B, S, H, D = t.shape
    try:
        import triton
    except Exception:  # noqa: BLE001
        return None
    if not callable(getattr(triton, "jit", None)):
        return None
    with torch.cuda.device(t.device):
        # the capture query reads the current device: ask on the operand's card
        if torch.cuda.is_current_stream_capturing():
            return None
        out = torch.empty(
            (B, H, S, D), dtype = t.dtype, device = t.device
        )  # an OOM propagates as for the stock copy
        try:
            _heads_major_kernel()[(B * H, triton.cdiv(S, _HM_ROWS))](
                t, out, S, H, t.stride(0), t.stride(1), t.stride(2), D = D, ROWS = _HM_ROWS, num_warps = 4
            )
        except torch.OutOfMemoryError:
            raise
        except Exception:  # noqa: BLE001 - a launch / JIT problem keeps the stock copy
            _HM_FAILED[0] = True
            # a failed HIP launch leaves its error pending; the stock copy's launch would raise it
            from .host_pinning import consume_cuda_error

            consume_cuda_error()
            return None
    HM_STATS["fast"] += 1
    return out


def _heads_major(t: Any) -> Any:
    """``[B, H, S, D]`` memory so the native backend's permute hands SDPA a dense tensor."""
    if t.permute(0, 2, 1, 3).is_contiguous():
        return t
    fast = _fast_heads_major(t)
    if fast is not None:
        return fast.permute(0, 2, 1, 3)
    return t.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)


def _set_arg(args: list, kwargs: dict, index: int, name: str, value: Any) -> None:
    if len(args) > index:
        args[index] = value
    else:
        kwargs[name] = value


def _contiguous_native(native_fn: Any) -> Any:
    def _contiguous_kv(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("_parallel_config") is None:
            args = list(args)
            query = args[0] if args else kwargs.get("query")
            key = args[1] if len(args) > 1 else kwargs.get("key")
            value = args[2] if len(args) > 2 else kwargs.get("value")
            if _rocm_contiguous_qkv_wanted(query, key, value):
                _set_arg(args, kwargs, 0, "query", _heads_major(query))
                _set_arg(args, kwargs, 1, "key", _heads_major(key))
                _set_arg(args, kwargs, 2, "value", _heads_major(value))
            elif _rocm_contiguous_kv_wanted(key, value):
                _set_arg(args, kwargs, 1, "key", _heads_major(key))
                _set_arg(args, kwargs, 2, "value", _heads_major(value))
        return native_fn(*args, **kwargs)

    setattr(_contiguous_kv, ROCM_CONTIGUOUS_KV_ATTR, True)
    _contiguous_kv.__wrapped__ = native_fn  # type: ignore[attr-defined]
    return _contiguous_kv


def _install_contiguous_native() -> bool:
    try:
        from diffusers.models.attention_dispatch import (
            AttentionBackendName,
            _AttentionBackendRegistry,
        )
        backends = _AttentionBackendRegistry._backends
        native_fn = backends[AttentionBackendName.NATIVE]
    except Exception:  # noqa: BLE001
        return False
    if not callable(native_fn):
        return False
    if getattr(native_fn, ROCM_CONTIGUOUS_KV_ATTR, False):
        return True
    try:
        backends[AttentionBackendName.NATIVE] = _contiguous_native(native_fn)
    except Exception:  # noqa: BLE001
        return False
    return True


def install_rocm_contiguous_kv(target: Any) -> bool:
    """gfx1151: k/v over L2 reach SDPA contiguous; gfx1200 / gfx1201: large k/v with a power-of-two token stride."""
    if os.environ.get(ROCM_CONTIGUOUS_KV_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return False
    if not _is_cuda_rocm(target):
        return False
    arch = _rocm_gfx_arch(target)
    floor = ROCM_CONTIGUOUS_KV_MIN_BYTES.get(arch)
    if arch not in ROCM_CONTIGUOUS_KV_ARCHES and floor is None:
        return False
    try:
        import torch

        device = torch.device(
            _indexed_cuda_device(
                str(
                    getattr(target, "torch_device", None)
                    or getattr(target, "device", None)
                    or "cuda"
                )
            )
        )
        index = device.index if device.index is not None else torch.cuda.current_device()
        l2 = int(getattr(torch.cuda.get_device_properties(index), "L2_cache_size", 0) or 0)
    except Exception:  # noqa: BLE001
        return False
    if floor is not None:
        _ROCM_CONTIGUOUS_KV_BYTES[index] = floor
        return _install_contiguous_native()
    if l2 <= 0:
        return False
    _ROCM_CONTIGUOUS_KV_L2[index] = l2
    return _install_contiguous_native()


# gfx1151 training: copying q too is slower on short sequences, hence the floor. 0 disables.
ROCM_CONTIGUOUS_QKV_TRAIN_ENV = "UNSLOTH_DIFFUSION_ROCM_TRAIN_CONTIGUOUS_QKV"
ROCM_CONTIGUOUS_QKV_TRAIN_MIN_TOKENS = 2560
_ROCM_CONTIGUOUS_QKV_TRAIN: dict[int, int] = {}  # device index -> token floor


def _rocm_contiguous_qkv_wanted(query: Any, key: Any, value: Any) -> bool:
    """Only with grad on, and q and k both at the floor: short cross-attention keeps its path."""
    if not _ROCM_CONTIGUOUS_QKV_TRAIN:
        return False
    try:
        import torch

        if not torch.is_grad_enabled():
            return False
        floor = _ROCM_CONTIGUOUS_QKV_TRAIN.get(query.device.index)
        if floor is None or query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
            return False
        return query.shape[1] >= floor and key.shape[1] >= floor
    except Exception:  # noqa: BLE001
        return False


def _rocm_contiguous_qkv_floor() -> Optional[int]:
    raw = os.environ.get(ROCM_CONTIGUOUS_QKV_TRAIN_ENV, "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return None
    if raw.isdigit():
        return int(raw)
    return ROCM_CONTIGUOUS_QKV_TRAIN_MIN_TOKENS


def install_rocm_contiguous_qkv_training() -> tuple[int, ...]:
    """Returns the gfx1151 card indices covered; pass them to uninstall_rocm_contiguous_qkv_training."""
    floor = _rocm_contiguous_qkv_floor()
    if floor is None:
        return ()
    try:
        import torch

        from core.inference.rocm_bf16 import is_rocm_torch
        from utils.hardware.hardware import _props_gfx_arch

        if not is_rocm_torch(torch) or not torch.cuda.is_available():
            return ()
        cards = tuple(
            i
            for i in range(torch.cuda.device_count())
            if _props_gfx_arch(torch.cuda.get_device_properties(i)) in ROCM_CONTIGUOUS_KV_ARCHES
        )
    except Exception:  # noqa: BLE001
        return ()
    if not cards or not _install_contiguous_native():
        return ()
    for i in cards:
        _ROCM_CONTIGUOUS_QKV_TRAIN[i] = floor
    return cards


def uninstall_rocm_contiguous_qkv_training(cards: Any) -> None:
    for i in cards or ():
        _ROCM_CONTIGUOUS_QKV_TRAIN.pop(i, None)


def select_attention_backend(
    target: Any,
    requested: Optional[str],
    *,
    speed_active: bool,
    family: Any = None,
    speed_unset: bool = False,
) -> Optional[str]:
    """None keeps the diffusers default; auto stays native when speed is explicitly off."""
    alias = normalize_attention_backend(requested)
    if alias == "unsloth_int8":
        alias = ATTN_AUTO
        speed_active = True
    if alias == "aiter" and _is_cuda_rocm(target) and not _diffusers_aiter_usable():
        alias = ATTN_AUTO
    if alias != ATTN_AUTO:
        backend = _ALIASES[alias]
        if backend == "native":
            return None
        # AITER is the ROCm kernel; the NVIDIA-only guard below would drop it.
        if backend == "aiter":
            if getattr(target, "device", None) == "cuda" and not _is_cuda_nvidia(target):
                return backend
            return None
        # cuDNN / flash* / sage crash at the first generation off NVIDIA CUDA, except verified ROCm FA2.
        if not _is_cuda_nvidia(target):
            if backend == "flash" and _is_cuda_rocm(target) and _rocm_flash_attn_runs(target):
                return backend
            return None
        # An arch-gated kernel (flash3/flash4) on a card that can't run it sets fine then crashes.
        if not _backend_arch_supported(backend):
            return None
        # cuDNN fused SDPA needs Ampere+ (SM80); gate an explicit request like the auto path.
        if backend == "_native_cudnn" and not _cudnn_attention_supported():
            return None
        return backend
    if speed_active and _is_cuda_nvidia(target) and _cudnn_attention_supported():
        return AUTO_CUDNN
    if (speed_active or speed_unset) and _rocm_auto_flash(target, family):
        return ROCM_FLASH_CANDIDATE
    return None


def _diffusers_aiter_usable() -> bool:
    """diffusers 0.41+ has only the hub kernel, which Studio does not fetch."""
    try:
        from diffusers.models import attention_dispatch as dispatch
        names = {getattr(m, "value", None) for m in getattr(dispatch, "AttentionBackendName", ())}
        return "aiter" in names and bool(getattr(dispatch, "_CAN_USE_AITER_ATTN", False))
    except Exception:  # noqa: BLE001
        return False


_AITER_MISSING_REASON = (
    "this diffusers build has no usable local AITER backend (0.41+ ships only the hub-downloaded aiter_fa2_hub, "
    "which Studio does not fetch), so Studio's automatic pick runs"
)


def auto_attention_reason(engaged: Optional[str]) -> str:
    if not engaged:
        return "diffusers default"
    if "cudnn" in engaged:
        return "cuDNN fused attention upgrade"
    if engaged == "flash":
        return "verified ROCm flash attention"
    return f"{engaged} attention upgrade"


def attention_status_reason(requested: Optional[str], engaged: Optional[str]) -> str:
    try:
        is_auto = normalize_attention_backend(requested) == ATTN_AUTO
    except ValueError:
        is_auto = False
    if is_auto or not engaged:
        return auto_attention_reason(engaged)
    return "requested"


# Copy of diffusion_int8_attention.BACKEND, so the census needs no kernel import.
INT8_ATTENTION_BACKEND = "unsloth_int8"
# On every DiT after an apply: None if the tried backend engaged, else {tried, engaged, reason[, status]}.
ATTENTION_DECLINE_ATTR = "_unsloth_attention_decline"
# First fallback reason of the running _apply_attention_backend call on this thread.
_APPLY_NOTES = threading.local()
_STATUS_FELL_BACK = "fell_back"  # diffusion_auto_policy.RESOLVED_FELL_BACK
_STATUS_UNSUPPORTED = "unsupported"  # diffusion_auto_policy.RESOLVED_UNSUPPORTED
_SAGE_FP32_REASON = "SageAttention needs fp16 or bf16 and this pipeline runs in float32"
_BACKEND_LABELS = {
    ATTN_NATIVE: "native SDPA",
    "sage": "SageAttention",
    "sage_hub": "SageAttention",
    "_native_cudnn": "cuDNN attention",
    "_native_flash": "flash SDPA",
    "_native_efficient": "memory-efficient SDPA",
    "flash": "FlashAttention 2",
    "_flash_3_hub": "FlashAttention 3",
    "flash_4_hub": "FlashAttention 4",
    "xformers": "xformers",
    "aiter": "AITER",
    INT8_ATTENTION_BACKEND: "Studio's INT8 attention",
}


def _note_decline(why: str) -> None:
    if why and getattr(_APPLY_NOTES, "why", None) is None:
        _APPLY_NOTES.why = str(why)


def _sage_head_dim_reason(head_dims: Any) -> str:
    return f"SageAttention serves head_dim <= {_SAGE_MAX_HEAD_DIM} and this model uses " + ",".join(
        str(d) for d in sorted(head_dims)
    )


def _guard_missing_reason(backend: str) -> str:
    return (
        f"this diffusers build does not expose the {backend} backend the way Studio expects, so masked attention "
        "calls could not be routed around it"
    )


def _dtype_name(target: Any) -> str:
    return str(getattr(target, "dtype", None)).replace("torch.", "")


def _status_name(backend: Any) -> str:
    if backend is None:
        return ATTN_NATIVE
    name = str(getattr(backend, "value", backend)).strip()
    return name or ATTN_NATIVE


def _same_backend(name: str) -> frozenset:
    if name in ("sage", "sage_hub"):
        return frozenset({"sage", "sage_hub"})
    if name in (ATTN_NATIVE, "sdpa"):
        return frozenset({ATTN_NATIVE})
    return frozenset({name})


def _backend_label(name: Any) -> str:
    text = _status_name(name)
    return _BACKEND_LABELS.get(text, text)


def _stamp_decline(
    pipe: Any,
    declined: Optional[dict],
    dits: bool = True,
) -> None:
    """``dits=False`` (status path, may run mid-render): never mutate a compiled DiT."""
    targets = list(_attention_dits(pipe)) if pipe is not None and dits else []
    for obj in [pipe, *targets]:
        try:
            setattr(obj, ATTENTION_DECLINE_ATTR, declined)
        except Exception:  # noqa: BLE001 - a slotted object: the DiTs carry it
            pass


def _pipes(pipe: Any) -> list:
    return [p for p in (list(pipe) if isinstance(pipe, (list, tuple)) else [pipe]) if p is not None]


def attention_decline(pipe: Any) -> Optional[dict]:
    for p in _pipes(pipe):
        try:
            candidates = [p, *_attention_dits(p)]
        except Exception:  # noqa: BLE001
            candidates = [p]
        for obj in candidates:
            found = getattr(obj, ATTENTION_DECLINE_ATTR, None)
            if isinstance(found, dict):
                return found
    return None


def _module_route(proc: Any) -> Optional[str]:
    if proc is None or not hasattr(proc, "_attention_backend"):
        return None
    if getattr(proc, "_unsloth_int8", False) is True:
        return INT8_ATTENTION_BACKEND
    backend = getattr(proc, "_attention_backend", None)
    if type(backend).__name__ == "Int8Route":
        return INT8_ATTENTION_BACKEND
    return _status_name(backend)


def attention_census(pipe: Any) -> dict[str, int]:
    """How many attention modules of the pipeline's DiTs (or a list of views) route to each backend; {} when none do. Never raises."""
    counts: dict[str, int] = {}
    seen: set[int] = set()
    for p in _pipes(pipe):
        try:
            dits = list(_attention_dits(p))
        except Exception:  # noqa: BLE001
            dits = []
        if not dits and getattr(p, "transformer", None) is not None:
            dits = [p.transformer]
        for dit in dits:
            if id(dit) in seen:
                continue
            seen.add(id(dit))
            modules = getattr(dit, "modules", None)
            if not callable(modules):
                continue
            try:
                for module in modules():
                    route = _module_route(getattr(module, "processor", None))
                    if route is not None:
                        counts[route] = counts.get(route, 0) + 1
            except Exception:  # noqa: BLE001 - a census only
                continue
    return counts


def _platform_name(target: Any) -> str:
    device = str(getattr(target, "device", None) or "")
    if device == "mps":
        return "Apple Silicon (MPS)"
    if device == "cuda" and _is_cuda_rocm(target):
        return "an AMD ROCm GPU"
    if device == "cpu" or not device:
        return "the CPU"
    return device


def explicit_attention_decline(target: Any, requested: Any) -> Optional[tuple[str, str]]:
    """(reason, status) when select_attention_backend drops an explicit pick before trying a kernel, else None."""
    try:
        alias = normalize_attention_backend(requested)
    except ValueError:
        return None
    if alias in (ATTN_AUTO, INT8_ATTENTION_BACKEND):
        return None
    backend = _ALIASES[alias]
    if backend == ATTN_NATIVE:
        return None
    label = _backend_label(backend)
    if backend == "aiter":
        if getattr(target, "device", None) == "cuda" and not _is_cuda_nvidia(target):
            return None if _diffusers_aiter_usable() else (_AITER_MISSING_REASON, _STATUS_FELL_BACK)
        return (
            f"AITER is the ROCm attention kernel and this load runs on {_platform_name(target)}",
            (_STATUS_UNSUPPORTED),
        )
    if not _is_cuda_nvidia(target):
        if backend == "flash" and _is_cuda_rocm(target):
            if _rocm_flash_attn_runs(target):
                return None
            return (
                "flash_attn is not installed or did not pass its check on this ROCm GPU",
                _STATUS_FELL_BACK,
            )
        return f"{label} needs an NVIDIA CUDA GPU and this load runs on {_platform_name(target)}", (
            _STATUS_UNSUPPORTED
        )
    if not _backend_arch_supported(backend):
        low, high = _ARCH_CAPABILITY[backend]
        have = _cuda_capability()
        span = f"sm{low[0]}{low[1]}" + (f" to below sm{high[0]}{high[1]}" if high else " or newer")
        card = f"sm{have[0]}{have[1]}" if have else "unknown"
        return f"{label} needs a {span} GPU and this one is {card}", _STATUS_UNSUPPORTED
    if backend == "_native_cudnn" and not _cudnn_attention_supported():
        return "cuDNN fused attention needs an Ampere (sm80) or newer GPU", _STATUS_UNSUPPORTED
    return None


def _census_note(census: dict, value: str) -> str:
    if len(census) < 2:
        return ""
    total = sum(census.values())
    order = sorted(census, key = lambda k: (k != value, -census[k], k))
    parts = [f"{census[order[0]]} of {total} attention modules run {_backend_label(order[0])}"]
    parts += [f"{census[k]} run {_backend_label(k)}" for k in order[1:]]
    return "; " + ", ".join(parts)


def attention_resolved_entry(
    requested: Any,
    engaged: Any,
    pipe: Any = None,
    *,
    target: Any = None,
    reason: Optional[str] = None,
) -> tuple:
    """(explicit, engaged, reason[, status]), read off the modules: never names a backend no module runs."""
    census = attention_census(pipe) if pipe is not None else {}
    claimed = _status_name(engaged)
    value = claimed
    if census and not census.get(claimed):
        value = sorted(census, key = lambda k: (-census[k], k))[0]
    split = _census_note(census, value)
    try:
        alias = normalize_attention_backend(requested)
    except ValueError:
        alias = None
    if alias == ATTN_AUTO:
        text = reason or attention_status_reason(None, None if value == ATTN_NATIVE else value)
        if value != claimed:
            text += f"; {_backend_label(claimed)} is set but no attention module runs it"
        return (requested, value, text + split)
    if alias is None:
        return (requested, value, (reason or "requested") + split)
    wanted = _ALIASES[alias]
    accepted = _same_backend(_status_name(wanted))
    if value in accepted:
        return (requested, value, (reason or "requested") + split)
    status = _STATUS_FELL_BACK
    stamp = attention_decline(pipe)
    why = None
    if value == INT8_ATTENTION_BACKEND:
        modules = census.get(INT8_ATTENTION_BACKEND)
        why = "INT8 attention is On, so Studio's INT8 kernel runs " + (
            f"{modules} attention modules" if modules else "the attention modules"
        )
    elif (
        isinstance(stamp, dict)
        and _status_name(stamp.get("tried")) in accepted
        and stamp.get("reason")
    ):
        why = str(stamp["reason"])
        status = stamp.get("status") or status
    else:
        declined = explicit_attention_decline(target, requested) if target is not None else None
        if declined is not None:
            why, status = declined
            for view in _pipes(pipe):
                _stamp_decline(
                    view,
                    {"tried": wanted, "engaged": value, "reason": why, "status": status},
                    dits = False,
                )
        elif claimed in accepted:
            why = f"no attention module routes to {_backend_label(claimed)}"
        elif wanted == INT8_ATTENTION_BACKEND:
            why = (
                "Studio's INT8 attention did not pass its accuracy check on this GPU, or no attention module of "
                "this model can take it"
            )
        else:
            why = f"{_backend_label(wanted)} did not engage on this model and GPU"
    return (requested, value, why + split, status)


def annotate_attention_resolved(resolved: Any, pipe: Any) -> Any:
    entry = resolved.get("attention_backend") if isinstance(resolved, dict) else None
    if not isinstance(entry, dict):
        return resolved
    census = attention_census(pipe) if pipe is not None else {}
    entry["engaged"] = entry.get("value")
    entry["modules"] = int(census.get(str(entry.get("value")), 0)) if census else None
    entry["routed"] = dict(sorted(census.items()))
    return resolved


def live_attention_entry(entry: Any, pipe: Any, engaged: Any) -> Any:
    if not isinstance(entry, dict) or "routed" not in entry or pipe is None:
        return entry
    try:
        census = attention_census(pipe)
        if census == entry.get("routed"):
            return entry
        from .diffusion_auto_policy import build_resolved_record

        requested = entry.get("requested") if entry.get("source") == "explicit" else None
        record = build_resolved_record(
            {"attention_backend": attention_resolved_entry(requested, engaged, pipe)}
        )
        annotate_attention_resolved(record, pipe)
        fresh = record["attention_backend"]
        if fresh.get("value") == entry.get("value") and entry.get("source") == "auto":
            # same backend, only the split moved: keep the load's reason
            fresh["reason"] = entry.get("reason")
        return {**entry, **fresh}
    except Exception:  # noqa: BLE001 - reporting only
        return entry


def _is_cuda_rocm(target: Any) -> bool:
    return getattr(target, "device", None) == "cuda" and not _is_cuda_nvidia(target)


ROCM_FLASH_CANDIDATE = "_rocm_flash_candidate"


class _AutoCudnn(str):
    """Equals "_native_cudnn"; lets apply_attention_backend tell an auto pick from an explicit cudnn request."""

    __slots__ = ()


AUTO_CUDNN = _AutoCudnn("_native_cudnn")
# B200, torch 2.13, bf16: SDPA picks cuDNN at head_dim 64/128 but FLASH at 256, so probe per head_dim.
BLACKWELL_NATIVE_ATTN_ENV = (
    "UNSLOTH_DIFFUSION_BLACKWELL_NATIVE_ATTN"  # auto (default) | 0 keeps the cuDNN pin
)
_NATIVE_DISPATCH_CACHE: dict[tuple[str, str, int, bool], bool] = {}
# CUDA capabilities where native flash beat the cuDNN pin (torch 2.14.1+cu130); others keep the pin.
FLASH_FASTER_CAPABILITIES: dict[tuple[int, int], str] = {
    (
        8,
        0,
    ): "A100: cuDNN 1-44% slower than native flash (FLUX 0.92x, Lumina-2 0.74x, SD3.5 0.97x per call)",
    (
        8,
        9,
    ): "L4: cuDNN never faster than native flash (Lumina-2 0.70x per call, the rest 0.93-1.00x)",
}
NATIVE_FLASH_ATTN_ENV = "UNSLOTH_DIFFUSION_NATIVE_FLASH_ATTN"  # auto (default) | 0 keeps the cuDNN pin on FLASH_FASTER_CAPABILITIES cards
_NATIVE_FLASH_CACHE: dict[tuple[str, str, int, bool], bool] = {}
# DiTs that mask every call: torch's FLASH kernel takes no mask, so native dispatch is probed with a mask.
MASKED_ATTENTION_DITS: dict[str, str] = {
    "Krea2Transformer2DModel": "text rows padded to a 128-row bucket, masked as keys in every block",
}
ROCM_FLASH_ENV = "UNSLOTH_DIFFUSION_ROCM_FLASH"  # auto (timed) | 0 (auto never picks flash) | 1 (verified is enough)
ROCM_FLASH_MIN_GAIN = 0.03
# Judged on raw attention output, not the block: the residual and FFN would dilute a wrong attention.
ROCM_FLASH_BLOCK_TOL = 2e-2  # attention output rel L1
ROCM_FLASH_MAX_TOL = 5e-2  # attention max abs error / max abs output
ROCM_FLASH_PROBE_TOKENS = 4096  # the load-time bucket: a 1024^2 image DiT sequence
# Gated per (query, key) length bucket pair, so a 4096 verdict never decides a 30k-token call.
ROCM_FLASH_MIN_BUCKET = 256
ROCM_FLASH_LONG_PROBE = 16384  # from this length the probe times fewer runs
ROCM_FLASH_ADMISSIONS: dict[tuple, dict] = {}
# Bump when the block probe changes what it measures: every stored verdict is then re-timed.
ROCM_FLASH_PROBE_VERSION = 3
ROCM_FLASH_CACHE_DIR_ENV = "UNSLOTH_DIFFUSION_ROCM_FLASH_CACHE_DIR"


def _rocm_flash_mode() -> str:
    raw = os.environ.get(ROCM_FLASH_ENV, "auto").strip().lower()
    if raw in ("0", "false", "no", "off", "never"):
        return "0"
    if raw in ("1", "true", "yes", "on", "always"):
        return "1"
    return "auto"


def _rocm_gfx_arch(target: Any) -> str:
    try:
        import torch
        from utils.hardware.hardware import _props_gfx_arch

        device = torch.device(
            _indexed_cuda_device(
                str(getattr(target, "torch_device", None) or getattr(target, "device", None) or "")
            )
        )
        index = device.index if device.index is not None else torch.cuda.current_device()
        return _props_gfx_arch(torch.cuda.get_device_properties(index))
    except Exception:  # noqa: BLE001
        return ""


def _flash_attn_installed() -> bool:
    """Does not import flash_attn, so an auto load on a card without it logs nothing."""
    import sys

    if "flash_attn" in sys.modules:
        return sys.modules["flash_attn"] is not None
    try:
        import importlib.util
        return importlib.util.find_spec("flash_attn") is not None
    except Exception:  # noqa: BLE001
        return False


def _rocm_auto_flash(target: Any, family: Any = None) -> bool:
    if not _is_cuda_rocm(target) or _rocm_flash_mode() == "0":
        return False
    return _flash_attn_installed() and _rocm_flash_attn_runs(target)


def _dit_attention_geometries(pipe: Any) -> tuple[tuple[int, ...], ...]:
    """Distinct (hidden, heads, head_dim[, context width]); flash is set on all of them, so all are timed."""
    found: set[tuple[int, int, int]] = set()
    for dit in _attention_dits(pipe):
        modules = getattr(dit, "modules", None)
        if not callable(modules):
            continue
        try:
            for module in modules():
                heads = getattr(module, "heads", None)
                if not isinstance(heads, int) or isinstance(heads, bool):
                    heads = getattr(module, "num_heads", None)
                to_q = getattr(module, "to_q", None)
                fin = getattr(to_q, "in_features", None)
                fout = getattr(to_q, "out_features", None)
                if to_q is None:
                    # Fused self-attention (MiniMax-H3 resident INT8 deletes to_q / to_k / to_v): Q is a third of to_qkv.
                    to_qkv = getattr(module, "to_qkv", None)
                    fin = getattr(to_qkv, "in_features", None)
                    qkv_out = getattr(to_qkv, "out_features", None)
                    fout = (
                        qkv_out // 3
                        if isinstance(qkv_out, int) and qkv_out > 0 and qkv_out % 3 == 0
                        else None
                    )
                if not all(
                    isinstance(v, int) and not isinstance(v, bool) and v > 0
                    for v in (heads, fin, fout)
                ):
                    continue
                if fout % heads:
                    continue
                # Cross-attention reads K / V from a context of another width (to_k.in_features): a 4th element.
                kin = getattr(getattr(module, "to_k", None), "in_features", None)
                if isinstance(kin, int) and not isinstance(kin, bool) and kin > 0 and kin != fin:
                    found.add((fin, heads, fout // heads, kin))
                else:
                    found.add((fin, heads, fout // heads))
        except Exception:  # noqa: BLE001
            continue
    return tuple(sorted(found))


def _time_rocm_flash_block(
    device: str,
    dtype: Any,
    hidden: int,
    heads: int,
    head_dim: int,
    tokens: int = ROCM_FLASH_PROBE_TOKENS,
    kv_tokens: Optional[int] = None,
    ctx_dim: Optional[int] = None,
    batch: int = 1,
) -> dict:
    """Native and flash arms both use diffusers' dispatch_attention_fn, so arguments flash_attn rejects fail here."""
    import time

    import torch
    import torch.nn.functional as F
    from diffusers.models.attention_dispatch import AttentionBackendName, dispatch_attention_fn

    if not _install_rocm_flash_dispatch_guard():
        raise RuntimeError("diffusers flash backend registry not found")
    if dtype not in (torch.float16, torch.bfloat16):
        dtype = torch.bfloat16
    inner = heads * head_dim
    # Drawn on the device: a long bucket staged in host float32 would need GiBs of unbudgeted RAM.
    gen = torch.Generator(device = device).manual_seed(0)

    def rand(*shape):
        return torch.randn(shape, generator = gen, device = device, dtype = dtype)

    def w(rows: int, cols: int):
        return rand(rows, cols) * cols**-0.5

    kv = tokens if kv_tokens is None else int(kv_tokens)
    width = hidden if ctx_dim is None else int(ctx_dim)
    b = max(int(batch), 1)
    w_qkv, w_out, w_fc1, w_fc2 = (
        w(3 * inner, hidden),
        w(hidden, inner),
        w(4 * hidden, hidden),
        w(hidden, 4 * hidden),
    )
    x = rand(b, tokens, hidden)
    cross = kv != tokens or width != hidden
    ctx = rand(b, kv, width) if cross else None
    w_kv = w(2 * inner, width) if cross else None

    def project():
        xn = F.layer_norm(x, (hidden,))
        if ctx is None:
            h = F.linear(xn, w_qkv).view(b, tokens, 3, heads, head_dim)
            return h[:, :, 0], h[:, :, 1], h[:, :, 2]
        q = F.linear(xn, w_qkv[:inner]).view(b, tokens, heads, head_dim)
        h = F.linear(ctx, w_kv).view(b, kv, 2, heads, head_dim)
        return q, h[:, :, 0], h[:, :, 1]

    def via(backend):
        def attn(q, k, v):
            out = dispatch_attention_fn(
                q, k, v, attn_mask = None, dropout_p = 0.0, is_causal = False, backend = backend
            )
            return out[0] if isinstance(out, tuple) else out

        return attn

    native = via(AttentionBackendName.NATIVE)

    def block(attn):
        with torch.no_grad():
            a = attn(*project()).reshape(b, tokens, inner)
            x2 = x + F.linear(a, w_out)
            return x2 + F.linear(
                F.gelu(F.linear(F.layer_norm(x2, (hidden,)), w_fc1), approximate = "tanh"), w_fc2
            )

    arms = {"native": native, "flash": via(AttentionBackendName.FLASH)}
    with torch.no_grad():
        qkv = project()
        ref = native(*qkv).float()
        got = arms["flash"](*qkv).float()
        del qkv
        if tuple(got.shape) != tuple(ref.shape):
            raise RuntimeError(f"flash output shape {tuple(got.shape)} != {tuple(ref.shape)}")
        finite = bool(torch.isfinite(got).all())
        err = (got - ref).abs()
        rel = float(err.mean() / ref.abs().mean().clamp_min(1e-12))
        max_rel = float(err.max() / ref.abs().max().clamp_min(1e-12))
        del ref, got, err
        # diagnostic only: how much of the attention error survives the residual + FFN
        block_rel = None
        if tokens < ROCM_FLASH_LONG_PROBE:
            bref = block(native).float()
            bgot = block(arms["flash"]).float()
            block_rel = float((bgot - bref).abs().mean() / bref.abs().mean().clamp_min(1e-12))
            del bref, bgot
    times: dict[str, list] = {name: [] for name in arms}
    long = tokens >= ROCM_FLASH_LONG_PROBE
    for _ in range(1 if long else 2):
        for fn in arms.values():
            block(fn)
    from .diffusion_cuda_graph import synchronize_outside_capture

    synchronize_outside_capture(device)
    for _ in range(3 if long else 5):
        for name, fn in arms.items():
            from .diffusion_cuda_graph import synchronize_outside_capture

            synchronize_outside_capture(device)
            t0 = time.perf_counter()
            block(fn)
            from .diffusion_cuda_graph import synchronize_outside_capture

            synchronize_outside_capture(device)
            times[name].append((time.perf_counter() - t0) * 1000.0)
    med = {name: sorted(v)[len(v) // 2] for name, v in times.items()}
    return {
        "native_ms": round(med["native"], 3),
        "flash_ms": round(med["flash"], 3),
        "rel_l1": rel,
        "max_rel": max_rel,
        "block_rel_l1": block_rel,
        "finite": finite,
        "tokens": tokens,
        **({} if kv == tokens else {"kv_tokens": kv}),
        **({} if b == 1 else {"batch": b}),
    }


def _rocm_flash_verdicts_known(pipe: Any, target: Any) -> bool:
    try:
        device = _indexed_cuda_device(
            str(getattr(target, "torch_device", None) or getattr(target, "device", None) or "")
        )
        dtype = getattr(target, "dtype", None)
        geometries = _dit_attention_geometries(pipe)
        return bool(geometries) and all(
            _rocm_flash_geometry_admitted(device, dtype, geometry, stored_only = True) is not None
            for geometry in geometries
        )
    except Exception:  # noqa: BLE001
        return False


def _rocm_flash_block_admitted(
    pipe: Any,
    target: Any,
    logger: Any = None,
) -> bool:
    if target is None or not _rocm_auto_flash(target):
        return False
    mode = _rocm_flash_mode()
    if mode == "1":
        return _install_rocm_flash_dispatch_guard()
    geometries = _dit_attention_geometries(pipe)
    if not geometries:
        return False
    device = _indexed_cuda_device(
        str(getattr(target, "torch_device", None) or getattr(target, "device", None) or "")
    )
    dtype = getattr(target, "dtype", None)
    for geometry in geometries:
        if not _rocm_flash_geometry_admitted(device, dtype, geometry, logger):
            return False
    # diffusers' flash backend raises on attn_mask: masked calls must run native.
    if not _install_rocm_flash_dispatch_guard():
        return False
    gate: dict[tuple, frozenset] = {}
    for geometry in geometries:
        shape = (device, str(dtype), geometry[1], geometry[2])
        gate[shape] = gate.get(shape, frozenset()) | {tuple(geometry)}
    for dit in _attention_dits(pipe):
        try:
            setattr(dit, ROCM_FLASH_GATE_ATTR, gate)
        except Exception:  # noqa: BLE001
            pass
    return True


# Per DiT, {(device, dtype, heads, head_dim): geometries}: a model loaded with explicit flash is never gated.
ROCM_FLASH_GATE_ATTR = "_unsloth_rocm_flash_gate"
# Per thread so concurrent forwards never see each other; Dynamo traces threading.local reads.
_ROCM_FLASH_LOCAL = threading.local()
# (device, dtype, *geometry, query bucket, key bucket, batch bucket) -> whether flash serves it.
_ROCM_FLASH_BUCKETS: dict[tuple, bool] = {}
# Unrun probes defer per DiT, not verdicts; a transient shortfall cannot disable a working kernel
ROCM_FLASH_DEFERRED_ATTR = "_unsloth_rocm_flash_deferred"
_ROCM_FLASH_GATE_LOCK = threading.Lock()
# SDPA baseline for verdicts; if it moves, in-memory caches drop and keyed disk cache decides.
_ROCM_FLASH_BASELINE: list = [None]
# statically_known_true when this torch's Dynamo traces it without a guard, else None.
_ROCM_FLASH_STATICALLY_KNOWN_TRUE: list = [None]


def _resolve_statically_known_true() -> None:
    try:
        from torch._dynamo import trace_rules
        from torch.fx.experimental.symbolic_shapes import statically_known_true

        name = "torch.fx.experimental.symbolic_shapes.statically_known_true"
        if name in trace_rules.manual_torch_name_rule_map:
            _ROCM_FLASH_STATICALLY_KNOWN_TRUE[0] = statically_known_true
    except Exception:  # noqa: BLE001 - older torch: the direct comparison stays
        pass


def _sync_rocm_flash_baseline() -> None:
    try:
        current = _native_sdpa_baseline()
    except Exception:  # noqa: BLE001
        current = None
    if current != _ROCM_FLASH_BASELINE[0]:
        ROCM_FLASH_ADMISSIONS.clear()
        _ROCM_FLASH_BUCKETS.clear()
        _ROCM_FLASH_STORED_MISSES.clear()
        _ROCM_FLASH_BASELINE[0] = current


def _rocm_flash_bucket(tokens: Any) -> int:
    bucket = ROCM_FLASH_MIN_BUCKET
    while tokens >= bucket * 2:
        bucket *= 2
    return bucket


def _rocm_flash_batch_bucket(batch: int) -> int:
    bucket = 1
    while batch >= bucket * 2:
        bucket *= 2
    return bucket


def _active_rocm_flash_gate() -> Optional[dict]:
    return getattr(_ROCM_FLASH_LOCAL, "gate", None)


def _rocm_flash_capturing() -> bool:
    """A CUDA / HIP graph capture is under way (replays cannot re-route a call)."""
    try:
        import torch
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def _rocm_flash_length_reason(query: Any, key: Any) -> Optional[str]:
    """None when flash serves this call, else why not; a traced call's answer is baked into its graph."""
    gate = _active_rocm_flash_gate()
    if not gate:
        return None
    traced = _compiling()
    if not traced and _rocm_flash_capturing():
        return "compiled or captured"
    if getattr(_ROCM_FLASH_LOCAL, "probing", False):
        return None
    try:
        batch, seq, heads, head_dim = query.shape
        kv = key.shape[1]
        raw_device, dtype_name = str(query.device), str(query.dtype)
    except Exception:  # noqa: BLE001 - not an NHD tensor call: leave it to the kernel as before
        return None
    if traced:
        # Nothing here may graph-break: the constant-marked helpers get constants only, never a traced size.
        match = None
        for shape, found in gate.items():
            if shape[1] == dtype_name and heads == shape[2] and head_dim == shape[3]:
                match = (shape, found)
                break
        if match is None:
            return None
        h, d, geometries = match[0][2], match[0][3], tuple(sorted(match[1]))
        b_bucket = _rocm_flash_batch_bucket(batch)
        # statically_known_true adds no guard on the query length; the plain == fallback (torch 2.6) does.
        known = _ROCM_FLASH_STATICALLY_KNOWN_TRUE[0]
        joint = known(kv == seq) if known is not None else kv == seq
        kv_bucket = None if joint else _rocm_flash_bucket(kv)
        # Guard only where the route changes, so neighbouring same-verdict buckets reuse this graph.
        segments = _rocm_flash_traced_segments(
            raw_device, dtype_name, h, d, geometries, kv_bucket, b_bucket
        )
        for end, bucket, known, reason in segments:
            if seq < end:
                if known:
                    return reason
                return _rocm_flash_traced_reason(
                    raw_device,
                    dtype_name,
                    h,
                    d,
                    geometries,
                    bucket,
                    bucket if joint else kv_bucket,
                    b_bucket,
                )
        q_bucket = _rocm_flash_bucket(seq)
        return _rocm_flash_traced_reason(
            raw_device,
            dtype_name,
            h,
            d,
            geometries,
            q_bucket,
            q_bucket if joint else kv_bucket,
            b_bucket,
        )
    device = _indexed_cuda_device(raw_device)
    try:
        geometries = gate.get((device, dtype_name, int(heads), int(head_dim)))
    except Exception:  # noqa: BLE001
        return None
    if not geometries:
        return None
    return _rocm_flash_bucket_reason(
        device,
        query.dtype,
        tuple(sorted(geometries)),
        _rocm_flash_bucket(int(seq)),
        _rocm_flash_bucket(int(kv)),
        _rocm_flash_batch_bucket(int(batch)),
    )


def _once_per_trace(fn: Any, *args: Any) -> Any:
    """Answered once per compile: Dynamo retraces after a graph break and must see the same answers."""
    try:
        from torch._guards import CompileContext

        context = CompileContext.try_get()
        if context is None:
            return fn(*args)
        answers = context.__dict__.setdefault("_unsloth_trace_answers", {})
    except Exception:  # noqa: BLE001 - torch moved it: ask every time
        return fn(*args)
    key = (fn, args)
    if key not in answers:
        answers[key] = fn(*args)
    return answers[key]


def _rocm_flash_traced_reason(*args: Any) -> Optional[str]:
    return _once_per_trace(_rocm_flash_traced_reason_now, *args)


def _rocm_flash_traced_reason_now(
    raw_device: str,
    dtype_name: str,
    heads: int,
    head_dim: int,
    geometries: tuple,
    q_bucket: int,
    kv_bucket: int,
    b_bucket: int,
) -> Optional[str]:
    """Runs in plain Python while Dynamo traces; times an unknown bucket now, or goes native if there is no room."""
    try:
        import torch

        device = _indexed_cuda_device(raw_device)
        gate = _active_rocm_flash_gate()
        if gate and (device, dtype_name, heads, head_dim) not in gate:
            return "compiled or captured"
        dtype = getattr(torch, dtype_name.rpartition(".")[2], None)
        if not isinstance(dtype, torch.dtype):
            return "compiled or captured"
        return _rocm_flash_bucket_reason(device, dtype, geometries, q_bucket, kv_bucket, b_bucket)
    except Exception:  # noqa: BLE001
        return "compiled or captured"


# Traced query lengths are routed by segments up to this many tokens; longer ones guard on their own bucket.
_ROCM_FLASH_SEGMENT_LIMIT = 1 << 22
# Admission keys with no stored verdict at their first stored-only lookup.
_ROCM_FLASH_STORED_MISSES: set = set()
_ROCM_FLASH_SLOWER = "slower or inexact at this size"


def _rocm_flash_bucket_known(
    device: str, dtype: Any, geometries: tuple, q_bucket: int, kv_bucket: int, b_bucket: int
) -> Optional[bool]:
    """Never probes: True flash, False native, None untimed or deferred."""
    deferred = getattr(_ROCM_FLASH_LOCAL, "deferred", None)
    verdict: Optional[bool] = True
    for g in geometries:
        k = (device, str(dtype), *g, q_bucket, kv_bucket, b_bucket)
        ok = _ROCM_FLASH_BUCKETS.get(k)
        if ok is None and not (isinstance(deferred, set) and k in deferred):
            ok = _rocm_flash_geometry_admitted(
                device,
                dtype,
                g,
                tokens = q_bucket,
                batch = b_bucket,
                stored_only = True,
                **({} if kv_bucket == q_bucket else {"kv_tokens": kv_bucket}),
            )
            if ok is not None:
                _ROCM_FLASH_BUCKETS[k] = ok
        if ok is False:
            return False
        if ok is None:
            verdict = None
    return verdict


def _rocm_flash_traced_segments(*args: Any) -> tuple:
    return _once_per_trace(_rocm_flash_traced_segments_now, *args)


def _rocm_flash_traced_segments_now(
    raw_device: str,
    dtype_name: str,
    heads: int,
    head_dim: int,
    geometries: tuple,
    kv_bucket: Optional[int],
    b_bucket: int,
) -> tuple:
    """Ascending (end, bucket, known, reason) query-length segments; kv_bucket None: keys as long as queries."""
    try:
        import torch

        device = _indexed_cuda_device(raw_device)
        gate = _active_rocm_flash_gate()
        if gate and (device, dtype_name, heads, head_dim) not in gate:
            return ()
        dtype = getattr(torch, dtype_name.rpartition(".")[2], None)
        if not isinstance(dtype, torch.dtype):
            return ()
        _sync_rocm_flash_baseline()
        segments: list = []
        bucket = ROCM_FLASH_MIN_BUCKET
        with _ROCM_FLASH_GATE_LOCK:
            while bucket < _ROCM_FLASH_SEGMENT_LIMIT:
                ok = _rocm_flash_bucket_known(
                    device, dtype, geometries, bucket, kv_bucket or bucket, b_bucket
                )
                reason = None if ok else _ROCM_FLASH_SLOWER
                if ok is not None and segments and segments[-1][2] and segments[-1][3] == reason:
                    segments[-1] = (bucket * 2, segments[-1][1], True, reason)
                else:
                    segments.append((bucket * 2, bucket, ok is not None, reason))
                bucket *= 2
        return tuple(segments)
    except Exception:  # noqa: BLE001
        return ()


def _rocm_flash_bucket_reason(
    device: str, dtype: Any, geometries: tuple, q_bucket: int, kv_bucket: int, b_bucket: int
) -> Optional[str]:
    _sync_rocm_flash_baseline()
    keys = [(device, str(dtype), *g, q_bucket, kv_bucket, b_bucket) for g in geometries]
    if all(_ROCM_FLASH_BUCKETS.get(k) is True for k in keys):
        return None
    if any(_ROCM_FLASH_BUCKETS.get(k) is False for k in keys):
        return _ROCM_FLASH_SLOWER
    deferred = getattr(_ROCM_FLASH_LOCAL, "deferred", None)
    if not isinstance(deferred, set):
        deferred = set()  # no owning DiT: nothing to remember the deferral on
    if any(k in deferred for k in keys):
        return "timing deferred"
    with _ROCM_FLASH_GATE_LOCK:
        verdict = True
        for k, g in zip(keys, geometries):
            ok = _ROCM_FLASH_BUCKETS.get(k)
            if ok is None:
                ok = _rocm_flash_geometry_admitted(
                    device,
                    dtype,
                    g,
                    tokens = q_bucket,
                    batch = b_bucket,
                    live = True,
                    **({} if kv_bucket == q_bucket else {"kv_tokens": kv_bucket}),
                )
                if ok is None:
                    deferred.add(k)
                    return "timing deferred"
                _ROCM_FLASH_BUCKETS[k] = ok
            verdict = verdict and ok
    return None if verdict else _ROCM_FLASH_SLOWER


def _native_sdpa_fused_serves(
    device: Any, dtype: Any, heads: int, head_dim: int, tokens: int, kv_tokens: int, batch: int
) -> bool:
    try:
        import torch
        from torch.backends.cuda import (
            SDPAParams,
            can_use_efficient_attention,
            can_use_flash_attention,
        )

        cuda = torch.backends.cuda

        def view(n):
            return torch.empty((1, 1, 1, head_dim), device = device, dtype = dtype).expand(
                batch, heads, n, head_dim
            )

        q, k = view(tokens), view(kv_tokens)
        try:
            params = SDPAParams(q, k, k, None, 0.0, False, False)
        except TypeError:  # torch before enable_gqa
            params = SDPAParams(q, k, k, None, 0.0, False)
        return bool(
            (cuda.flash_sdp_enabled() and can_use_flash_attention(params, False))
            or (cuda.mem_efficient_sdp_enabled() and can_use_efficient_attention(params, False))
        )
    except Exception:  # noqa: BLE001
        return False


def block_activation_bytes(hidden: int, inner: int, width: int, elem: int) -> tuple[int, int]:
    """(per-query, per-key) token bytes of a DiT block's widest activations; width = key hidden size."""
    per_query = (11 * int(hidden) + 3 * int(inner)) * int(elem) + 2 * int(inner) * 4
    per_key = (int(width) + 2 * int(inner)) * int(elem)
    return per_query, per_key


def _rocm_flash_probe_bytes(
    geometry: tuple,
    tokens: int,
    kv_tokens: int,
    batch: int,
    dtype: Any,
    device: Any = "cuda",
) -> int:
    """Upper bound on the probe's allocations; without a fused kernel, math SDPA also holds fp32 scores + softmax."""
    hidden, heads, head_dim = (int(v) for v in geometry[:3])
    width = int(geometry[3]) if len(geometry) > 3 else hidden
    inner = heads * head_dim
    elem = getattr(dtype, "itemsize", 2) or 2
    weights = (4 * inner * hidden + 8 * hidden * hidden + 2 * inner * width) * elem
    per_query, per_key = block_activation_bytes(hidden, inner, width, elem)
    fused = _native_sdpa_fused_serves(device, dtype, heads, head_dim, tokens, kv_tokens, batch)
    scores = 0 if fused else 2 * batch * heads * tokens * kv_tokens * 4
    return weights + batch * (tokens * per_query + kv_tokens * per_key) + scores


def _rocm_flash_attention_share(geometry: tuple, tokens: int, kv_tokens: int) -> float:
    """Upper bound on attention's share of the block's FLOPs over a bucket pair, at the top length."""
    try:
        hidden, heads, head_dim = (int(v) for v in tuple(geometry)[:3])
        width = int(geometry[3]) if len(geometry) > 3 else hidden
        inner = heads * head_dim
        q = 2 * int(tokens) - 1
        kv = 2 * int(kv_tokens) - 1
        if min(hidden, inner, width, q, kv) <= 0:
            return 1.0
        cross = len(geometry) > 3 or int(kv_tokens) != int(tokens)
        linear = 2 * q * (2 * inner * hidden + 8 * hidden * hidden)
        linear += 2 * kv * 2 * inner * width if cross else 2 * q * 2 * inner * hidden
        attention = 4 * q * kv * inner
        return attention / (attention + linear)
    except Exception:  # noqa: BLE001 - unknown geometry: never skip the timing
        return 1.0


def _rocm_flash_probe_fits(device: str, need: int) -> bool:
    """Free plus idle cache, less the VRAM Budget reserve, must hold need + 25% + 256 MiB."""
    try:
        import torch

        from .diffusion_memory import user_budget_reserve_bytes

        free, total = torch.cuda.mem_get_info(device)
        cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        reserve = user_budget_reserve_bytes(device, total)
        return free + max(int(cached), 0) - reserve >= need * 1.25 + (256 << 20)
    except Exception:  # noqa: BLE001
        return False


def _rocm_flash_geometry_admitted(
    device: str,
    dtype: Any,
    geometry: tuple,
    logger: Any = None,
    tokens: int = ROCM_FLASH_PROBE_TOKENS,
    kv_tokens: Optional[int] = None,
    batch: int = 1,
    live: bool = False,
    stored_only: bool = False,
) -> Optional[bool]:
    """None when the probe could not run, or stored_only has no verdict; geometry[3] is the context width."""
    kv = tokens if kv_tokens is None else int(kv_tokens)
    # Nested geometry: a flat tuple aliases (h, H, d, ctx) at n with (h, H, d) at ctx x n.
    key = (device, str(dtype), tuple(geometry), tokens, kv, batch)
    _sync_rocm_flash_baseline()
    cached = ROCM_FLASH_ADMISSIONS.get(key)
    if cached is not None:
        return bool(cached.get("admitted"))
    share = _rocm_flash_attention_share(geometry, tokens, kv)
    if share < ROCM_FLASH_MIN_GAIN and _native_sdpa_fused_serves(
        device, dtype, int(geometry[1]), int(geometry[2]), tokens, kv, batch
    ):
        # Attention's share is under the required gain, so a timed win would be noise: ignore stored timings.
        rec = {"admitted": False, "untimed": True, "attention_share": share, "tokens": tokens}
        if kv != tokens:
            rec["kv_tokens"] = kv
        ROCM_FLASH_ADMISSIONS[key] = rec
        _module_logger().info(
            "diffusion.attention: ROCm flash at %s query x %s key tokens (hidden %s, heads %s, head_dim %s) "
            "stays on fused native SDPA untimed: attention is at most %.1f%% of the block, under the %.0f%% "
            "gain flash must show",
            tokens,
            kv,
            *(str(g) for g in tuple(geometry)[:3]),
            share * 100.0,
            ROCM_FLASH_MIN_GAIN * 100.0,
        )
        return False
    if stored_only and key in _ROCM_FLASH_STORED_MISSES:
        return (
            None  # traced segments ask for every bucket on every call: read the store once per slot
        )
    toolchain = _rocm_flash_toolchain_key(device)
    path = _rocm_flash_cache_path(toolchain)
    # Timings of a batch in one launch say nothing about one launch per row, so rows get their own slot.
    rows = "rows" if batch != 1 and _install_rocm_flash_rows() else ""
    size = (str(tokens) if kv == tokens else f"{tokens}x{kv}") + (
        "" if batch == 1 else f"b{batch}{rows}"
    )
    slot = "|".join((str(dtype), *(str(v) for v in geometry), size))
    stored = _load_rocm_flash_verdicts(path, toolchain).get(slot)
    if (
        stored is not None
        and _rocm_flash_record_ok(stored)
        and stored["tokens"] == tokens
        and stored.get("kv_tokens", stored["tokens"]) == kv
        and stored.get("batch", 1) == batch
    ):
        rec = {**stored, "admitted": _rocm_flash_wins(stored), "cached": True}
        ROCM_FLASH_ADMISSIONS[key] = rec
        _log_rocm_flash_verdict(logger, device, geometry, rec, "cached")
        return rec["admitted"]
    if stored_only:
        _ROCM_FLASH_STORED_MISSES.add(key)
        return None
    if live:
        need = _rocm_flash_probe_bytes(geometry, tokens, kv, batch, dtype, device)
        if not _rocm_flash_probe_fits(device, need):
            _module_logger().info(
                "diffusion.attention: ROCm flash timing at %s tokens deferred, no room beside this forward "
                "(needs about %.2f GiB); native SDPA for now",
                size,
                need / 2**30,
            )
            return None
    _ROCM_FLASH_LOCAL.probing = True  # the probe's own flash calls are not gated
    try:
        shape = {} if kv == tokens else {"kv_tokens": kv}
        if len(geometry) > 3:
            shape["ctx_dim"] = geometry[3]
        if batch != 1:
            shape["batch"] = batch
        rec = _time_rocm_flash_block(device, dtype, *geometry[:3], tokens = tokens, **shape)
    except Exception as exc:  # noqa: BLE001 - not cached: retried next load
        _module_logger().info(
            "diffusion.attention: ROCm flash timing probe could not run (%s); native SDPA", exc
        )
        return None
    finally:
        _ROCM_FLASH_LOCAL.probing = False
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    rec = dict(rec) if isinstance(rec, dict) else {}
    rec["geometry"] = {"hidden": geometry[0], "heads": geometry[1], "head_dim": geometry[2]}
    if len(geometry) > 3:
        rec["geometry"]["context"] = geometry[3]
    valid = _rocm_flash_record_ok(rec)
    rec["admitted"] = valid and _rocm_flash_wins(rec)
    ROCM_FLASH_ADMISSIONS[key] = rec
    _ROCM_FLASH_STORED_MISSES.discard(key)
    if valid:  # an implausible timing is not stored, so it cannot pin a verdict
        _save_rocm_flash_verdict(path, toolchain, slot, rec)
    _log_rocm_flash_verdict(logger, device, geometry, rec, "probe")
    return rec["admitted"]


def _real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _rocm_flash_record_ok(rec: Any) -> bool:
    import math
    try:
        if not isinstance(rec, dict) or not isinstance(rec.get("finite"), bool):
            return False
        for name in ("native_ms", "flash_ms"):
            v = rec.get(name)
            if not _real_number(v) or not math.isfinite(v) or v <= 0:
                return False
        for name in ("tokens", "kv_tokens", "batch"):
            n = rec.get(name, 1)
            if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
                return False
        rel = rec.get("rel_l1")
        if rec["finite"]:
            if not _real_number(rel) or not math.isfinite(rel) or rel < 0:
                return False
        elif rel is not None and not _real_number(rel):  # a non-finite output may leave NaN here
            return False
        max_rel = rec.get("max_rel")
        if rec["finite"]:
            if not _real_number(max_rel) or not math.isfinite(max_rel) or max_rel < 0:
                return False
        elif max_rel is not None and not _real_number(max_rel):
            return False
        if rec.get("block_rel_l1") is not None and not _real_number(rec["block_rel_l1"]):
            return False
        if "admitted" in rec and not isinstance(rec["admitted"], bool):
            return False
        geometry = rec.get("geometry")
        if geometry is not None and not (
            isinstance(geometry, dict)
            and all(
                isinstance(geometry.get(k), int)
                and not isinstance(geometry.get(k), bool)
                and geometry.get(k) > 0
                for k in ("hidden", "heads", "head_dim")
                + (("context",) if "context" in geometry else ())
            )
        ):
            return False
        return True
    except Exception:  # noqa: BLE001
        return False


def _rocm_flash_wins(rec: dict) -> bool:
    """Re-derived from the stored numbers on a cache hit, so a threshold change applies without re-timing."""
    try:
        return bool(
            rec["finite"] is True
            and float(rec["rel_l1"]) <= ROCM_FLASH_BLOCK_TOL
            and float(rec["max_rel"]) <= ROCM_FLASH_MAX_TOL
            and float(rec["flash_ms"]) <= float(rec["native_ms"]) * (1.0 - ROCM_FLASH_MIN_GAIN)
        )
    except Exception:  # noqa: BLE001 - malformed record: never flash
        return False


def _log_rocm_flash_verdict(
    logger: Any, device: str, geometry: tuple, rec: dict, source: str
) -> None:
    def num(value: Any, spec: str) -> str:
        try:
            return format(float(value), spec) if _real_number(value) else "?"
        except Exception:  # noqa: BLE001
            return "?"

    try:
        (logger or _module_logger()).info(
            "diffusion.attention: ROCm flash block %s %s (hidden %s, heads %s, head_dim %s, %s tokens): flash %s ms "
            "vs native %s ms, attention rel L1 %s, max %s -> %s",
            source,
            device,
            *(str(g) for g in tuple(geometry)[:3]),
            num(rec.get("tokens"), ".0f"),
            num(rec.get("flash_ms"), ".2f"),
            num(rec.get("native_ms"), ".2f"),
            num(rec.get("rel_l1"), ".2e"),
            num(rec.get("max_rel"), ".2e"),
            "flash" if rec.get("admitted") is True else "native",
        )
    except Exception:  # noqa: BLE001 - logging is diagnostic only
        pass


_ROCM_DRIVER_VERSION: list = []


def _rocm_driver_version() -> str:
    """The ROCm stack this process runs on (HIP runtime, amdgpu driver), not the wheel's torch.version.hip."""
    if _ROCM_DRIVER_VERSION:
        return _ROCM_DRIVER_VERSION[0]
    import ctypes
    import platform

    parts = []
    try:
        lib = None
        if os.name == "nt":
            names = ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"]
        else:
            with open("/proc/self/maps", encoding = "utf-8", errors = "replace") as f:
                names = sorted(
                    {line.split()[-1] for line in f if "libamdhip64" in line and "/" in line}
                )
        for name in names:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is not None:
            version = ctypes.c_int(0)
            if lib.hipDriverGetVersion(ctypes.byref(version)) == 0:
                parts.append(f"hipdriver{version.value}")
    except Exception:  # noqa: BLE001
        pass
    try:
        with open("/sys/module/amdgpu/version", encoding = "utf-8") as f:
            parts.append(f"amdgpu{f.read().strip()}")
    except OSError:
        try:
            parts.append(f"kernel{platform.release()}")
        except Exception:  # noqa: BLE001
            pass
    _ROCM_DRIVER_VERSION.append("driver:" + (",".join(parts) or "?"))
    return _ROCM_DRIVER_VERSION[0]


def _diffusers_flash_path_fingerprint() -> str:
    """Hashes the diffusers flash call path, so a diffusers change that alters the call re-times."""
    import hashlib
    import inspect

    import diffusers
    from diffusers.models.attention_dispatch import (
        AttentionBackendName,
        _AttentionBackendRegistry,
        dispatch_attention_fn,
    )

    flash = _AttentionBackendRegistry._backends[AttentionBackendName.FLASH]
    while (
        getattr(flash, _SAGE_GUARD_ATTR, False) and getattr(flash, "__wrapped__", None) is not None
    ):
        flash = flash.__wrapped__
    parts = []
    for fn in (dispatch_attention_fn, flash):
        try:
            parts.append(inspect.getsource(fn))
        except (OSError, TypeError):
            code = getattr(fn, "__code__", None)
            parts.append(repr((code.co_code, code.co_consts)) if code is not None else repr(fn))
    digest = hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"diffusers{getattr(diffusers, '__version__', '?')}:{digest}"


def _flash_attn_build_fingerprint() -> str:
    """size + mtime_ns of the loaded flash_attn kernel files: an in-place rebuild changes it."""
    import importlib.util
    import sys

    files: set[str] = set()
    for name in ("flash_attn", "flash_attn.flash_attn_interface", "flash_attn_2_cuda"):
        f = getattr(sys.modules.get(name), "__file__", None)
        if isinstance(f, str) and f:
            files.add(f)
    gpu = getattr(sys.modules.get("flash_attn.flash_attn_interface"), "flash_attn_gpu", None)
    gpu_file = getattr(gpu, "__file__", None)
    if isinstance(gpu_file, str) and gpu_file:
        files.add(gpu_file)
        if gpu_file.endswith(".py"):
            folder = os.path.dirname(gpu_file)
            files.update(os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".py"))
    elif "flash_attn_2_cuda" not in sys.modules:
        try:
            spec = importlib.util.find_spec("flash_attn_2_cuda")
            if spec is not None and spec.origin:
                files.add(spec.origin)
        except Exception:  # noqa: BLE001
            pass
    parts = []
    for f in sorted(files):
        try:
            st = os.stat(f)
            parts.append(f"{os.path.realpath(f)}:{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            parts.append(f"{f}:missing")
    import hashlib

    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()[:12]


def _rocm_flash_toolchain_key(device: str) -> Optional[str]:
    """What the block timing depends on; None (in-memory only) when any part is unreadable."""
    try:
        import hashlib
        import importlib.metadata
        import inspect
        import sys

        import torch
        from utils.hardware.hardware import _props_gfx_arch

        index = torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        props = torch.cuda.get_device_properties(index)
        fa = sys.modules.get("flash_attn")
        if fa is None:
            import flash_attn as fa
        fa_version = getattr(fa, "__version__", None) or importlib.metadata.version("flash_attn")
        # flash_attn may fall back to Triton itself when CK does not import; USE_TRITON_ROCM is the outcome.
        triton_amd = getattr(
            sys.modules.get("flash_attn.flash_attn_interface"), "USE_TRITON_ROCM", None
        )
        if not isinstance(triton_amd, bool):
            triton_amd = os.environ.get("FLASH_ATTENTION_TRITON_AMD_ENABLE", "FALSE") == "TRUE"
        backend = "ck"
        if triton_amd:
            import triton
            backend = f"triton{triton.__version__}"
        src = inspect.getsource(_time_rocm_flash_block)
        return "|".join(
            (
                f"v{ROCM_FLASH_PROBE_VERSION}",
                str(props.name),
                _props_gfx_arch(props) or "gfx?",
                f"torch{torch.__version__}",
                f"hip{getattr(torch.version, 'hip', None)}",
                _rocm_driver_version(),
                _native_sdpa_baseline(),
                f"flash_attn{fa_version}",
                os.path.dirname(os.path.realpath(fa.__file__)),
                backend,
                f"build{_flash_attn_build_fingerprint()}",
                _diffusers_flash_path_fingerprint(),
                hashlib.sha1(src.encode("utf-8")).hexdigest()[:12],
            )
        )
    except Exception:  # noqa: BLE001 - unidentifiable toolchain: never persisted
        return None


def _native_sdpa_baseline() -> str:
    """The native arm a verdict was timed against: enabled SDPA backends and the AOTriton experimental switch."""
    import torch

    cuda = torch.backends.cuda
    flags = "".join(
        name if enabled() else "-"
        for name, enabled in (
            ("f", cuda.flash_sdp_enabled),
            ("e", cuda.mem_efficient_sdp_enabled),
            ("m", cuda.math_sdp_enabled),
        )
    )
    experimental = os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "").strip() or "unset"
    return f"sdpa{flags},aotriton-exp{experimental}"


def _rocm_flash_cache_path(toolchain: Optional[str]) -> Optional[str]:
    if toolchain is None:
        return None
    import hashlib

    root = (os.environ.get(ROCM_FLASH_CACHE_DIR_ENV) or "").strip()
    if not root:
        try:
            from utils.paths.storage_roots import cache_root
            root = str(cache_root() / "diffusion_rocm_flash")
        except Exception:  # noqa: BLE001 - outside Studio: in-memory only
            return None
    return os.path.join(
        root, "probe_" + hashlib.sha1(toolchain.encode("utf-8")).hexdigest()[:16] + ".json"
    )


def _load_rocm_flash_verdicts(path: Optional[str], toolchain: Optional[str]) -> dict:
    import json
    if path is None or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding = "utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("key") != toolchain:
            return {}
        verdicts = data.get("verdicts")
        if not isinstance(verdicts, dict):
            return {}
        return {str(slot): rec for slot, rec in verdicts.items() if _rocm_flash_record_ok(rec)}
    except Exception:  # noqa: BLE001 - a corrupt / unreadable file is re-timed
        return {}


def _save_rocm_flash_verdict(
    path: Optional[str], toolchain: Optional[str], slot: str, rec: dict
) -> None:
    """Best effort: re-reads under the lock to merge what another process stored since."""
    if path is None:
        return
    import contextlib
    import json

    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok = True)
        try:
            from filelock import FileLock
            lock: Any = FileLock(f"{path}.lock", timeout = 60)
        except ImportError:
            lock = contextlib.nullcontext()
        with lock:
            verdicts = _load_rocm_flash_verdicts(path, toolchain)
            verdicts[slot] = {k: v for k, v in rec.items() if k not in ("admitted", "cached")}
            with open(tmp, "w", encoding = "utf-8") as f:
                json.dump({"key": toolchain, "verdicts": verdicts}, f, indent = 1, sort_keys = True)
            os.replace(tmp, path)
    except Exception:  # noqa: BLE001 - read-only cache / lock timeout: timed again next load
        try:
            os.remove(tmp)
        except OSError:
            pass


# Max abs error of the probe's flash_attn output against an fp32 reference (bf16 eps is ~4e-3).
_ROCM_FLASH_PROBE_TOL = 2e-2
# (device, dtype) -> whether flash_attn ran and matched; a probe that could not run is not cached.
_ROCM_FLASH_PROBE_CACHE: dict[tuple[str, str], bool] = {}
_ROCM_FLASH_MISSING_LOGGED: list[bool] = []

_ROCM_FLASH_HINT = (
    "the PyPI flash-attn wheel is the NVIDIA CUDA build; on ROCm install the DAO-AILab flash-attention ROCm build "
    "(github.com/Dao-AILab/flash-attention, CK backend, or FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE for Triton) "
    "or leave attention_backend on auto"
)


def _module_logger() -> Any:
    try:
        from loggers import get_logger
        return get_logger(__name__)
    except Exception:  # noqa: BLE001
        import logging
        return logging.getLogger(__name__)


def _run_rocm_flash_probe(device: str, dtype: Any) -> bool:
    import torch
    from flash_attn import flash_attn_func

    if dtype not in (torch.float16, torch.bfloat16):
        # diffusers' flash backend is half precision only, and the CK build raises on fp32.
        if dtype is not None:
            return False
        dtype = torch.bfloat16
    gen = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn((1, 128, 2, 64), generator = gen).to(device, dtype) for _ in range(3))
    try:
        out = flash_attn_func(q, k, v)
        torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:  # noqa: BLE001 - no kernel for this arch is the answer
        return False
    qf, kf, vf = (t.float().transpose(1, 2) for t in (q, k, v))
    ref = torch.softmax(qf @ kf.transpose(-1, -2) * qf.shape[-1] ** -0.5, dim = -1) @ vf
    err = (out.float() - ref.transpose(1, 2)).abs().max()
    return bool(torch.isfinite(err).item() and err.item() <= _ROCM_FLASH_PROBE_TOL)


_ROCM_FLASH_ENV_PREFIXES = ("HSA_", "HIP_", "ROCR_", "ROCM_", "TRITON_", "FLASH_ATTENTION_")


def _rocm_flash_check_context(device: str, dtype: Any) -> Optional[str]:
    """What the check depends on beyond the toolchain key; None on Windows drivers, whose updates cannot be seen."""
    import hashlib
    import inspect
    import platform

    import torch

    if os.name == "nt" or os.path.exists("/dev/dxg"):  # WSL runs on the Windows driver
        return None
    props = torch.cuda.get_device_properties(device)
    card = [str(getattr(props, n, "")) for n in ("uuid", "pci_domain_id", "pci_bus_id")]
    env = sorted(kv for kv in os.environ.items() if kv[0].startswith(_ROCM_FLASH_ENV_PREFIXES))
    check = hashlib.sha1(inspect.getsource(_run_rocm_flash_probe).encode("utf-8")).hexdigest()
    parts = (device, str(dtype), card, platform.release(), torch.version.git_version, env)
    return repr((*parts, check, _ROCM_FLASH_PROBE_TOL))


def _rocm_flash_runs_note(device: str, dtype: Any) -> tuple[Optional[str], Optional[str]]:
    """(path, content) of the note that flash_attn ran and matched here; Nones when nothing may be stored."""
    try:
        toolchain = _rocm_flash_toolchain_key(device)
        path = _rocm_flash_cache_path(toolchain)
        context = None if path is None else _rocm_flash_check_context(device, dtype)
        if context is None:
            return None, None
        folder, name = os.path.split(path)
        slot = f"{device}_{dtype}".replace("torch.", "").replace(":", "")
        return os.path.join(folder, f"runs_{slot}_{name}"), f"{toolchain}|{context}"
    except Exception:  # noqa: BLE001 - unidentifiable: checked at every start
        return None, None


def _rocm_flash_known_to_run(path: Optional[str], content: Optional[str]) -> bool:
    if path is None:
        return False
    try:
        with open(path, encoding = "utf-8") as f:
            return f.read() == content
    except (OSError, ValueError):
        return False


def _note_rocm_flash_runs(path: Optional[str], content: Optional[str]) -> None:
    if path is None:
        return
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok = True)
        with open(tmp, "w", encoding = "utf-8") as f:
            f.write(content)
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001 - a read-only cache: checked again at the next start
        try:
            os.remove(tmp)
        except OSError:
            pass


def _rocm_flash_attn_runs(target: Any) -> bool:
    device = _indexed_cuda_device(
        str(getattr(target, "torch_device", None) or getattr(target, "device", None) or "")
    )
    dtype = getattr(target, "dtype", None)
    key = (device, str(dtype))
    cached = _ROCM_FLASH_PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import flash_attn  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        if not _ROCM_FLASH_MISSING_LOGGED:
            _ROCM_FLASH_MISSING_LOGGED.append(True)
            _module_logger().warning(
                "diffusion.attention: flash requested on ROCm but flash_attn is not importable (%s); %s. "
                "Using the default backend",
                exc,
                _ROCM_FLASH_HINT,
            )
        return False
    # A kernel that passed is not checked again at every start; a failure is.
    note = _rocm_flash_runs_note(device, dtype)
    if _rocm_flash_known_to_run(*note):
        return _ROCM_FLASH_PROBE_CACHE.setdefault(key, True)
    try:
        ok = _run_rocm_flash_probe(device, dtype)
    except Exception:  # noqa: BLE001 - OOM / device trouble: no answer, keep native this time
        return False
    if ok:
        _note_rocm_flash_runs(*note)
    if not ok:
        _module_logger().warning(
            "diffusion.attention: flash_attn did not run or did not match SDPA on %s (%s); using the default backend",
            device,
            dtype,
        )
    return _ROCM_FLASH_PROBE_CACHE.setdefault(key, ok)


def _cudnn_attention_supported() -> bool:
    """cuDNN SDPA needs SM80+: T4/V100 fail at generation. Unknown capability passes."""
    have = _cuda_capability()
    return have is None or have >= (8, 0)


# (device, dtype, head_dim) -> "" or why not; arch support varies by sageattn build.
_SAGE_PROBE_CACHE: dict[tuple[str, str, int], str] = {}

_SAGE_MAX_HEAD_DIM = 128  # sageattn raises above 128
# SageAttention 2 is approximate, so the bounds are loose; a wrong-arch or broken build is far outside.
_SAGE_MIN_COSINE = 0.99
_SAGE_MAX_REL_L1 = 0.08


def _run_sage_probe(
    device: str,
    dtype: Any,
    head_dim: int = 128,
    sageattn: Any = None,
) -> str:
    """Empty when sageattn matches fp32 SDPA at head_dim, else the reason; raises on OOM."""
    import torch

    if sageattn is None:
        from sageattention import sageattn

    if dtype not in (torch.float16, torch.bfloat16):
        dtype = torch.float16
    shape = (1, 128, 2, int(head_dim))
    gen = torch.Generator(device = "cpu").manual_seed(0)
    q, k, v = (torch.randn(shape, generator = gen) for _ in range(3))
    k = k + 2.0 * torch.randn((1, 1, 1, shape[-1]), generator = gen)
    q, k, v = (t.to(device = device, dtype = dtype) for t in (q, k, v))
    try:
        out = sageattn(q, k, v, tensor_layout = "NHD")
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    try:
        ref = torch.nn.functional.scaled_dot_product_attention(
            *(t.float().transpose(1, 2) for t in (q, k, v))
        ).transpose(1, 2)
        got = out.float()
        if tuple(got.shape) != tuple(ref.shape):
            return f"self-check: output shape {tuple(got.shape)} != {tuple(ref.shape)}"
        if not bool(torch.isfinite(got).all()):
            return "self-check: non-finite output"
        cos = float(torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim = 0))
        rel = float((got - ref).abs().mean() / ref.abs().mean().clamp_min(1e-12))
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001
        return f"self-check: {type(exc).__name__}: {exc}"
    if cos < _SAGE_MIN_COSINE or rel > _SAGE_MAX_REL_L1:
        return f"self-check: cosine {cos:.4f}, relative L1 {rel:.4f} vs fp32 at head_dim {head_dim}"
    return ""


def _indexed_cuda_device(device: str) -> str:
    """Bare "cuda" -> this thread's current card, so one card's verdict is never reused for another."""
    if device != "cuda":
        return device
    try:
        import torch
        return f"cuda:{torch.cuda.current_device()}"
    except Exception:  # noqa: BLE001
        return device


def _sage_probe_head_dims(head_dims: Any) -> tuple[int, ...]:
    """Head dims Sage serves (<= 128; larger run native per call), 128 when none are known."""
    dims = sorted(
        {
            int(d)
            for d in (head_dims or ())
            if isinstance(d, int) and not isinstance(d, bool) and 0 < d <= _SAGE_MAX_HEAD_DIM
        }
    )
    return tuple(dims) or (_SAGE_MAX_HEAD_DIM,)


def _sage_kernel_runs(
    target: Any,
    logger: Any = None,
    head_dims: Any = None,
) -> Optional[bool]:
    """None (unaskable) keeps the request; an import failure is not cached, a later install may fix it."""
    device = str(getattr(target, "torch_device", None) or getattr(target, "device", None) or "")
    if not device.startswith("cuda"):
        return None
    device = _indexed_cuda_device(device)
    dtype = getattr(target, "dtype", None)
    error = ""
    for head_dim in _sage_probe_head_dims(head_dims):
        key = (device, str(dtype), head_dim)
        error = _SAGE_PROBE_CACHE.get(key)
        if error is None:
            try:
                error = _run_sage_probe(device, dtype, head_dim)
            except ImportError as exc:
                error = f"sageattention could not be imported ({type(exc).__name__}: {exc})"
                break
            except Exception:  # noqa: BLE001
                return None
            error = _SAGE_PROBE_CACHE.setdefault(key, error)
        if error:
            break
    if error:
        _note_decline(f"SageAttention failed its check on this GPU ({error})")
    if error and logger is not None:
        logger.warning(
            "diffusion.attention: SageAttention does not run on this GPU (%s); using the default backend",
            error,
        )
    return not error


def _runs_in_float32(target: Any) -> bool:
    """Video families promote fp16 to fp32 on cards without bf16; Sage cannot run there."""
    dtype = getattr(target, "dtype", None)
    if dtype is None:
        return False
    name = str(dtype).replace("torch.", "").lower()
    return name in ("float32", "fp32", "float")


# Calls Sage cannot take run native; the checks read only shapes, dtypes and the mask, so no graph break.
_SAGE_GUARD_ATTR = "_unsloth_sage_guard"
_SAGE_ROUTED: dict[str, int] = {}
_SAGE_ROUTED_LOGGED: set[str] = set()


def _sage_reroute_reason(query: Any, key: Any, value: Any, attn_mask: Any) -> Optional[str]:
    import torch

    if attn_mask is not None:
        return "attn_mask"
    if not all(isinstance(t, torch.Tensor) for t in (query, key, value)):
        return "inputs"
    if (
        query.dtype not in (torch.float16, torch.bfloat16)
        or key.dtype != query.dtype
        or value.dtype != query.dtype
    ):
        return "dtype"
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        return "rank"
    head_dim = query.shape[-1]
    if head_dim > _SAGE_MAX_HEAD_DIM or key.shape[-1] != head_dim or value.shape[-1] != head_dim:
        return "head_dim"
    if key.shape[2] == 0 or query.shape[2] % key.shape[2] != 0:
        return "heads"
    if query.device.type != "cuda":
        return "device"
    return None


def _note_reroute(label: str, reason: str, counts: dict, logged: set) -> None:
    """Eager only: under torch.compile the count would be a traced side effect."""
    try:
        if _thread_compiling():
            return
    except Exception:  # noqa: BLE001
        pass
    counts[reason] = counts.get(reason, 0) + 1
    if reason not in logged:
        logged.add(reason)
        import logging
        logging.getLogger(__name__).warning(
            "diffusion.attention: %s cannot take this attention call (%s); running it on the default "
            "backend instead",
            label,
            reason,
        )


def _note_sage_reroute(reason: str) -> None:
    _note_reroute("SageAttention", reason, _SAGE_ROUTED, _SAGE_ROUTED_LOGGED)


# sageattn reads arch via untraceable torch.cuda calls: opaque op keeps the block compiled.
_SAGE_OP_NAME = "unsloth_studio::sage_attention_nhd"
# Own op for the hub build, so a pip SageAttention 2 installed later never runs through it.
_SAGE_HUB_OP_NAME = "unsloth_studio::sage_hub_attention_nhd"
_SAGE_OPS: dict[str, dict[str, Any]] = {}
_SAGE_OP_LOCK = threading.Lock()


def _sage_custom_op(sage_fn: Any, op_name: str = _SAGE_OP_NAME) -> Optional[Any]:
    """Opaque torch.library op around a diffusers attention function (NHD), or None; used for Sage and FA4."""
    with _SAGE_OP_LOCK:
        slot = _SAGE_OPS.setdefault(op_name, {})
        if "op" in slot:
            slot["fn"] = sage_fn
            return slot["op"]
        try:
            import torch

            slot["fn"] = sage_fn

            def _impl(query, key, value, is_causal, scale):
                out = slot["fn"](
                    query = query, key = key, value = value, is_causal = is_causal, scale = scale
                )
                # Head dims under 64 come back as a padded slice; the fake describes a contiguous tensor.
                return out.contiguous()

            # custom_op infers the schema from real types, not `from __future__ import annotations` strings.
            _impl.__annotations__ = {
                "query": torch.Tensor,
                "key": torch.Tensor,
                "value": torch.Tensor,
                "is_causal": bool,
                "scale": Optional[float],
                "return": torch.Tensor,
            }
            _op = torch.library.custom_op(op_name, mutates_args = ())(_impl)

            @_op.register_fake
            def _(query, key, value, is_causal, scale):
                return query.new_empty((*query.shape[:-1], value.shape[-1]))

            slot["op"] = _op
        except Exception:  # noqa: BLE001 - old torch: call the function directly
            slot["op"] = None
        return slot["op"]


def _install_dispatch_guard(
    backend: str,
    reroute_reason: Any,
    note: Any,
    make_op: Any = None,
    ran: Any = None,
) -> bool:
    """Wrap the registered backend so unsupported calls run native; idempotent; False if registry moved"""
    try:
        from diffusers.models.attention_dispatch import (
            AttentionBackendName,
            _AttentionBackendRegistry,
        )

        backends = _AttentionBackendRegistry._backends
        name = AttentionBackendName(backend)
        kernel_fn = backends[name]
        native_fn = backends[AttentionBackendName.NATIVE]
    except Exception:  # noqa: BLE001
        return False
    if getattr(kernel_fn, _SAGE_GUARD_ATTR, False):
        return True
    if not callable(kernel_fn) or not callable(native_fn):
        return False

    # Eagerly: the guard runs inside compiled graphs, where a registration lock cannot trace.
    op = make_op(kernel_fn) if make_op is not None else None
    names = ("query", "key", "value", "attn_mask")

    def _guarded(*args: Any, **kwargs: Any) -> Any:
        bound = dict(zip(names, args))
        bound.update({n: kwargs[n] for n in names if n in kwargs})
        reason = reroute_reason(
            bound.get("query"), bound.get("key"), bound.get("value"), bound.get("attn_mask")
        )
        if reason is None:
            if ran is not None:
                ran()
            extra = {k: v for k, v in kwargs.items() if k not in names}
            plain = (
                op is not None
                and len(args) <= 4
                and not extra.get("return_lse", False)
                and extra.get("_parallel_config") is None
                and set(extra) <= {"is_causal", "scale", "return_lse", "_parallel_config"}
            )
            if plain:
                return op(
                    bound["query"],
                    bound["key"],
                    bound["value"],
                    bool(extra.get("is_causal", False)),
                    extra.get("scale"),
                )
            return kernel_fn(*args, **kwargs)
        note(reason)
        return native_fn(*args, **kwargs)

    setattr(_guarded, _SAGE_GUARD_ATTR, True)
    _guarded.__wrapped__ = kernel_fn  # type: ignore[attr-defined]
    try:
        backends[name] = _guarded
    except Exception:  # noqa: BLE001
        return False
    return True


def _install_sage_dispatch_guard() -> bool:
    return _install_dispatch_guard(
        "sage", lambda *a: _sage_reroute_reason(*a), _note_sage_reroute, _sage_custom_op
    )


# diffusers' flash_4_hub raises on any attn_mask; head dims are checked at load (_fa4_kernel_runs).
_FA4_ROUTED: dict[str, int] = {}
_FA4_ROUTED_LOGGED: set[str] = set()


def _fa4_reroute_reason(query: Any, key: Any, value: Any, attn_mask: Any) -> Optional[str]:
    import torch

    if attn_mask is not None:
        return "attn_mask"
    if not all(isinstance(t, torch.Tensor) for t in (query, key, value)):
        return "inputs"
    if (
        query.dtype not in (torch.float16, torch.bfloat16)
        or key.dtype != query.dtype
        or value.dtype != query.dtype
    ):
        return "dtype"
    if query.device.type != "cuda":
        return "device"
    return None


def _note_fa4_reroute(reason: str) -> None:
    _note_reroute("FlashAttention 4", reason, _FA4_ROUTED, _FA4_ROUTED_LOGGED)


# The hub FA4 launch graph-breaks a fullgraph compile, so it runs as an opaque op.
_FA4_OP_NAME = "unsloth_studio::flash_4_hub_attention_nhd"


# diffusers' flash (FA2) backend raises on any attn_mask; on ROCm those calls run native.
_ROCM_FLASH_ROUTED: dict[str, int] = {}
_ROCM_FLASH_ROUTED_LOGGED: set[str] = set()


def _rocm_flash_reroute_reason(query: Any, key: Any, value: Any, attn_mask: Any) -> Optional[str]:
    if attn_mask is not None:
        return "attn_mask"
    return _rocm_flash_length_reason(query, key)


# Launch flash_attn's Triton AMD kernel once per row: batched rows evict each other's cache. 0 disables.
ROCM_FLASH_ROWS_ENV = "UNSLOTH_DIFFUSION_ROCM_FLASH_ROWS"
_ROCM_FLASH_ROWS_ATTR = "_unsloth_rocm_flash_rows"
_ROCM_FLASH_ROWS_LOGGED = [False]


def _rocm_flash_rows_on() -> bool:
    return os.environ.get(ROCM_FLASH_ROWS_ENV, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _rocm_flash_rows_fwd(stock: Any) -> Any:
    """flash_attn's ``fwd`` with one kernel launch per batch row, each written into its slice of the output. It runs
    inside flash_attn's custom op, so compiled graphs do not change. Dropout, attention scores, ALiBi and calls that need
    a gradient keep ``stock``."""

    def fwd(
        q: Any, k: Any, v: Any, out: Any, alibi_slopes: Any, dropout_p: Any, *args: Any, **kw: Any
    ) -> Any:
        scores = kw.get("return_softmax", args[5] if len(args) > 5 else False)
        batch = q.shape[0]
        plain = not (scores or dropout_p or alibi_slopes is not None)
        if batch < 2 or not plain or any(t.requires_grad for t in (q, k, v)):
            return stock(q, k, v, out, alibi_slopes, dropout_p, *args, **kw)
        import torch

        if not _ROCM_FLASH_ROWS_LOGGED[0]:
            _ROCM_FLASH_ROWS_LOGGED[0] = True
            _module_logger().info(
                "diffusion.attention: ROCm flash runs a batch one row per launch (%d rows of %d tokens)",
                batch,
                q.shape[1],
            )
        if out is None:
            out = torch.empty_like(q)
        rows = [
            stock(q[r], k[r], v[r], out[r], None, dropout_p, *args, **kw)
            for r in (slice(i, i + 1) for i in range(batch))
        ]
        return (out, torch.cat([row[1] for row in rows]), *rows[0][2:])

    setattr(fwd, _ROCM_FLASH_ROWS_ATTR, True)
    fwd.__wrapped__ = stock  # type: ignore[attr-defined]
    return fwd


def _install_rocm_flash_rows() -> bool:
    """Wraps only the Triton AMD build's fwd; CK builds are left alone."""
    try:
        import importlib

        if not _rocm_flash_rows_on():
            return False
        gpu = importlib.import_module("flash_attn.flash_attn_interface").flash_attn_gpu
        if "flash_attn_triton_amd" not in str(getattr(gpu, "__name__", "")):
            return False
        if not getattr(gpu.fwd, _ROCM_FLASH_ROWS_ATTR, False):
            gpu.fwd = _rocm_flash_rows_fwd(gpu.fwd)
        return True
    except Exception:  # noqa: BLE001 - no flash_attn, or another layout: its own launch
        return False


def _install_rocm_flash_dispatch_guard() -> bool:
    _resolve_statically_known_true()
    _install_rocm_flash_rows()
    try:
        import torch
        torch.compiler.assume_constant_result(_rocm_flash_traced_reason)
        torch.compiler.assume_constant_result(_rocm_flash_traced_segments)
    except Exception:  # noqa: BLE001 - torch without it: a traced call graph-breaks into the helper, still correct
        pass
    return _install_dispatch_guard(
        "flash",
        _rocm_flash_reroute_reason,
        lambda reason: (
            _note_rocm_flash_route(reason),
            _note_reroute(
                "ROCm flash attention", reason, _ROCM_FLASH_ROUTED, _ROCM_FLASH_ROUTED_LOGGED
            ),
        ),
        ran = _note_rocm_flash_ran,
    )


# Per DiT: {"flash": n, "<reroute reason>": m} for this generation. Report only, never used to choose a kernel.
ROCM_FLASH_TALLY_ATTR = "_unsloth_rocm_flash_tally"
_ROCM_FLASH_HOOKS_ATTR = "_unsloth_rocm_flash_hooks"
# On the pipe: every hooked DiT, including ones _attention_dits does not enumerate (MiniMax-H3 views).
_ROCM_FLASH_DITS_ATTR = "_unsloth_rocm_flash_dits"
# On a hooked DiT: weak refs to its live CFG replicas.
_ROCM_FLASH_REPLICAS_ATTR = "_unsloth_rocm_flash_replicas"


def _rocm_flash_dits(pipe: Any) -> list:
    found: list = []
    registry = getattr(pipe, _ROCM_FLASH_DITS_ATTR, None) if pipe is not None else None
    for dit in list(registry or ()) + list(_attention_dits(pipe) if pipe is not None else ()):
        if getattr(dit, _ROCM_FLASH_HOOKS_ATTR, None) and not any(dit is d for d in found):
            found.append(dit)
    return found


def _with_rocm_flash_replicas(dits: list) -> list:
    out = list(dits)
    for source in dits:
        replicas = getattr(source, _ROCM_FLASH_REPLICAS_ATTR, None)
        if isinstance(replicas, weakref.WeakSet):
            out.extend(r for r in list(replicas) if not any(r is d for d in out))
    return out


def _compiling() -> bool:
    try:
        return _thread_compiling()
    except Exception:  # noqa: BLE001
        return False


def _note_rocm_flash_route(route: str) -> None:
    """Traced and replayed calls are not counted."""
    if _compiling() or getattr(_ROCM_FLASH_LOCAL, "probing", False):
        return
    tally = getattr(_ROCM_FLASH_LOCAL, "tally", None)
    if isinstance(tally, dict):
        tally[route] = tally.get(route, 0) + 1


def _note_rocm_flash_ran() -> None:
    _note_rocm_flash_route("flash")


def _track_rocm_flash_calls(pipe: Any) -> None:
    """Hooks set this thread's gate and tally to the running DiT's own."""
    for dit in _attention_dits(pipe):
        try:
            registry = getattr(pipe, _ROCM_FLASH_DITS_ATTR, None)
            if not isinstance(registry, list):
                registry = []
                setattr(pipe, _ROCM_FLASH_DITS_ATTR, registry)
            if not any(dit is d for d in registry):
                registry.append(dit)
        except Exception:  # noqa: BLE001
            pass
        _hook_rocm_flash_dit(dit)


def _hook_rocm_flash_dit(dit: Any) -> None:
    register_pre = getattr(dit, "register_forward_pre_hook", None)
    register_post = getattr(dit, "register_forward_hook", None)
    if not callable(register_pre) or not callable(register_post):
        return
    if getattr(dit, _ROCM_FLASH_HOOKS_ATTR, None):
        return

    # Use the hook's dit arg, never a closure: that cycle pins a dropped CFG replica's weights on its card.
    def pre(dit, _args) -> None:
        outer = getattr(_ROCM_FLASH_LOCAL, "stack", None)
        if outer is None:
            outer = _ROCM_FLASH_LOCAL.stack = []
        outer.append(
            (
                getattr(_ROCM_FLASH_LOCAL, "gate", None),
                getattr(_ROCM_FLASH_LOCAL, "tally", None),
                getattr(_ROCM_FLASH_LOCAL, "deferred", None),
            )
        )
        _ROCM_FLASH_LOCAL.gate = getattr(dit, ROCM_FLASH_GATE_ATTR, None) or None
        tally = getattr(dit, ROCM_FLASH_TALLY_ATTR, None)
        _ROCM_FLASH_LOCAL.tally = tally if isinstance(tally, dict) else None
        deferred = getattr(dit, ROCM_FLASH_DEFERRED_ATTR, None)
        _ROCM_FLASH_LOCAL.deferred = deferred if isinstance(deferred, set) else None

    def post(_module, _args, _output) -> None:
        stack = getattr(_ROCM_FLASH_LOCAL, "stack", None)
        gate, tally, deferred = stack.pop() if stack else (None, None, None)
        _ROCM_FLASH_LOCAL.gate, _ROCM_FLASH_LOCAL.tally = gate, tally
        _ROCM_FLASH_LOCAL.deferred = deferred

    try:
        try:  # also after a forward that raised, so a failed run never leaves its gate active
            post_handle = register_post(post, always_call = True)
        except TypeError:
            post_handle = register_post(post)
        handles = [register_pre(pre), post_handle]
        setattr(dit, _ROCM_FLASH_HOOKS_ATTR, handles)
        setattr(dit, ROCM_FLASH_TALLY_ATTR, {})
        setattr(dit, ROCM_FLASH_DEFERRED_ATTR, set())
    except Exception:  # noqa: BLE001
        pass


def track_rocm_flash_replica(source: Any, replica: Any, device: Any) -> None:
    """A CFG replica runs on its own thread, so it needs its own hooks and the gate keyed to its card."""
    if not getattr(source, _ROCM_FLASH_HOOKS_ATTR, None):
        return
    gate = getattr(source, ROCM_FLASH_GATE_ATTR, None)
    try:
        if gate:
            card = _indexed_cuda_device(str(device))
            gate = {(card, *shape[1:]): found for shape, found in gate.items()}
        setattr(replica, ROCM_FLASH_GATE_ATTR, gate or None)
        setattr(
            replica, _ROCM_FLASH_HOOKS_ATTR, None
        )  # the copied handles point at the source's hooks
    except Exception:  # noqa: BLE001
        return
    _hook_rocm_flash_dit(replica)
    try:  # the replica outlives a generation, so its deferred buckets must be reset with the source's
        replicas = getattr(source, _ROCM_FLASH_REPLICAS_ATTR, None)
        if not isinstance(replicas, weakref.WeakSet):
            replicas = weakref.WeakSet()
            setattr(source, _ROCM_FLASH_REPLICAS_ATTR, replicas)
        replicas.add(replica)
    except Exception:  # noqa: BLE001
        pass


def _untrack_rocm_flash_calls(pipe: Any) -> None:
    """Unhooks only the DiTs this pipe or view owns; an MoE view leaves the other expert's hooks alone."""
    dits = _attention_dits(pipe) if pipe is not None else []
    for dit in dits:
        handles = getattr(dit, _ROCM_FLASH_HOOKS_ATTR, None)
        if not handles:
            continue
        for handle in handles:
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass
        for attr in (_ROCM_FLASH_HOOKS_ATTR, ROCM_FLASH_TALLY_ATTR, ROCM_FLASH_DEFERRED_ATTR):
            try:
                setattr(dit, attr, None)
            except Exception:  # noqa: BLE001
                pass
    registry = getattr(pipe, _ROCM_FLASH_DITS_ATTR, None) if pipe is not None else None
    if isinstance(registry, list) and dits:
        registry[:] = [d for d in registry if not any(d is x for x in dits)]


def attention_may_run_native(pipe: Any) -> bool:
    """Whether a call may run native SDPA despite flash; conservative, never from past run reports"""
    return bool(_rocm_flash_dits(pipe))


def rocm_flash_ran(pipe: Any) -> Optional[tuple[str, str]]:
    """(value, reason) for the current generation's routes, or None when no DiT runs ROCm flash."""
    dits = _rocm_flash_dits(pipe)
    if not dits:
        return None
    total: dict[str, int] = {}
    for dit in _with_rocm_flash_replicas(dits):
        tally = getattr(dit, ROCM_FLASH_TALLY_ATTR, None)
        if isinstance(tally, dict):
            for name, count in tally.items():
                if isinstance(count, int):
                    total[name] = total.get(name, 0) + count
    flash = total.pop("flash", 0)
    native = sum(total.values())
    if flash + native == 0:
        return "flash", (
            "ROCm flash_attn; per-call routing is not tracked for compiled or graphed attention (masked calls and "
            "lengths flash does not serve run native SDPA)"
        )
    why = ", ".join(f"{name}: {count}" for name, count in sorted(total.items()))
    if native == 0:
        return "flash", "ROCm flash_attn on every attention call of the last generation"
    if flash == 0:
        return (
            "native",
            f"ROCm flash_attn engaged, but every attention call of the last generation ran native SDPA ({why})",
        )
    return "flash", (
        f"ROCm flash_attn on {flash} of {flash + native} attention calls of the last generation; the rest ran native "
        f"SDPA ({why})"
    )


def begin_attention_run(state: Any) -> None:
    """Call at each generation start: resets tallies and lets deferred buckets be retried."""
    for dit in _with_rocm_flash_replicas(_rocm_flash_dits(getattr(state, "pipe", None))):
        if isinstance(getattr(dit, ROCM_FLASH_TALLY_ATTR, None), dict):
            try:
                setattr(dit, ROCM_FLASH_TALLY_ATTR, {})
                setattr(dit, ROCM_FLASH_DEFERRED_ATTR, set())
            except Exception:  # noqa: BLE001
                pass


def report_attention_run(state: Any) -> None:
    """Updates only the badge: recipes, calibration keys and compile caches key on state.attention_backend."""
    try:
        ran = rocm_flash_ran(getattr(state, "pipe", None))
        resolved = getattr(state, "resolved", None)
        entry = resolved.get("attention_backend") if isinstance(resolved, dict) else None
        if ran is None or not isinstance(entry, dict):
            return
        value, reason = ran
        if entry.get("value") != value or entry.get("reason") != reason:
            entry = {**entry, "value": value, "reason": reason}
            object.__setattr__(state, "resolved", {**resolved, "attention_backend": entry})
    except Exception:  # noqa: BLE001 - reporting only
        pass


def _install_fa4_dispatch_guard() -> bool:
    return _install_dispatch_guard(
        "flash_4_hub",
        lambda *a: _fa4_reroute_reason(*a),
        _note_fa4_reroute,
        lambda fn: _sage_custom_op(fn, _FA4_OP_NAME),
    )


# (device, dtype, head_dim) -> "" or why not. FA4 is an exact kernel, so the bounds are tight.
_FA4_PROBE_CACHE: dict[tuple[str, str, int], str] = {}
_FA4_MIN_COSINE = 0.999
_FA4_MAX_REL_L1 = 0.02


def _run_fa4_probe(
    device: str,
    dtype: Any,
    head_dim: int = 128,
) -> str:
    """Empty when flash_4_hub matches fp32 SDPA at head_dim, else why not. Raises on OOM."""
    import torch
    from diffusers.models.attention_dispatch import AttentionBackendName, dispatch_attention_fn

    if dtype not in (torch.float16, torch.bfloat16):
        dtype = torch.bfloat16
    gen = torch.Generator(device = "cpu").manual_seed(0)
    q, k, v = (torch.randn((1, 256, 2, int(head_dim)), generator = gen) for _ in range(3))
    q, k, v = (t.to(device = device, dtype = dtype) for t in (q, k, v))
    try:
        out = dispatch_attention_fn(q, k, v, backend = AttentionBackendName.FLASH_4_HUB)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        if isinstance(out, tuple):
            out = out[0]
        ref = torch.nn.functional.scaled_dot_product_attention(
            *(t.float().transpose(1, 2) for t in (q, k, v))
        ).transpose(1, 2)
        got = out.float()
        if tuple(got.shape) != tuple(ref.shape):
            return f"self-check: output shape {tuple(got.shape)} != {tuple(ref.shape)}"
        if not bool(torch.isfinite(got).all()):
            return "self-check: non-finite output"
        cos = float(torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim = 0))
        rel = float((got - ref).abs().mean() / ref.abs().mean().clamp_min(1e-12))
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    if cos < _FA4_MIN_COSINE or rel > _FA4_MAX_REL_L1:
        return f"self-check: cosine {cos:.5f}, relative L1 {rel:.4f} vs fp32 at head_dim {head_dim}"
    return ""


def _fa4_kernel_runs(
    target: Any,
    logger: Any = None,
    head_dims: Any = None,
) -> Optional[bool]:
    """True when flash_4_hub passed at every DiT head dim, False when it failed, None when unaskable."""
    device = str(getattr(target, "torch_device", None) or getattr(target, "device", None) or "")
    if not device.startswith("cuda"):
        return None
    device = _indexed_cuda_device(device)
    dtype = getattr(target, "dtype", None)
    dims = sorted(
        {
            int(d)
            for d in (head_dims or ())
            if isinstance(d, int) and not isinstance(d, bool) and d > 0
        }
    )
    error = ""
    for head_dim in dims or [128]:
        key = (device, str(dtype), head_dim)
        error = _FA4_PROBE_CACHE.get(key)
        if error is None:
            try:
                error = _run_fa4_probe(device, dtype, head_dim)
            except Exception:  # noqa: BLE001
                return None
            error = _FA4_PROBE_CACHE.setdefault(key, error)
        if error:
            break
    if error and logger is not None:
        logger.warning(
            "diffusion.attention: FlashAttention 4 does not run correctly on this GPU (%s); using the default backend",
            error,
        )
    return not error


# Compiled at import: a cold re.match inside a traced region fails fullgraph tracing.
_VERSION_RE = re.compile(r"\s*(\d+(?:\.\d+)*)")


def _version_tuple(text: str) -> tuple[int, ...]:
    m = _VERSION_RE.match(str(text))
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def _sage_version_too_old() -> Optional[str]:
    """Why sageattention is below diffusers' floor, else None; uncached (reinstall may fix it)."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            installed = version("sageattention")
        except PackageNotFoundError:
            return None
        floor = "2.1.1"
        try:
            from diffusers.models.attention_dispatch import _REQUIRED_SAGE_VERSION
            if isinstance(_REQUIRED_SAGE_VERSION, str) and _REQUIRED_SAGE_VERSION.strip():
                floor = _REQUIRED_SAGE_VERSION.strip()
        except Exception:  # noqa: BLE001
            pass
        if _version_tuple(installed) and _version_tuple(installed) < _version_tuple(floor):
            return f"sageattention {installed} is older than {floor}, the SageAttention 2 release diffusers needs"
    except Exception:  # noqa: BLE001
        return None
    return None


def _sage_usable(
    pipe: Any,
    target: Any,
    logger: Any = None,
) -> bool:
    if target is not None and _runs_in_float32(target):
        _note_decline(_SAGE_FP32_REASON)
        if logger is not None:
            logger.warning(
                "diffusion.attention: SageAttention needs fp16 or bf16 and this pipeline runs in float32; "
                "using the default backend"
            )
        return False
    too_old = _sage_version_too_old()
    if too_old:
        _note_decline(too_old)
        if logger is not None:
            logger.warning("diffusion.attention: %s; using the default backend", too_old)
        return False
    head_dims = _dit_head_dims(pipe)
    if head_dims and min(head_dims) > _SAGE_MAX_HEAD_DIM:
        _note_decline(_sage_head_dim_reason(head_dims))
        if logger is not None:
            logger.warning(
                "diffusion.attention: SageAttention serves head_dim <= %d and this model uses %s; "
                "using the default backend",
                _SAGE_MAX_HEAD_DIM,
                ",".join(str(d) for d in sorted(head_dims)),
            )
        return False
    if target is not None and _sage_kernel_runs(target, logger, head_dims) is False:
        return False
    if not _install_sage_dispatch_guard():
        _note_decline(_guard_missing_reason("sage"))
        if logger is not None:
            logger.warning(
                "diffusion.attention: this diffusers build does not expose the sage backend the way Unsloth expects, "
                "so masked attention calls could not be routed around it; using the default backend"
            )
        return False
    return True


# PyPI has only SageAttention 1, which diffusers refuses, so sage can use the kernels-hub build.
SAGE_HUB_BACKEND = "sage_hub"
_SAGE_HUB_REPO = "kernels-community/sage-attention"
_SAGE_HUB_VERSIONS = (2, 1)
_SAGE_HUB_DIRECT_VERSIONS = (2, 3)
_SAGE_HUB_PROBE_CACHE: dict[tuple[str, str, int], str] = {}
_SAGE_HUB_LOCK = threading.Lock()
# A failed fetch, remembered until restart so the in-lock apply does not repeat it.
_SAGE_HUB_FAILED: list[str] = []
SAGE_SOURCE_HINT = (
    "SageAttention 2 is not published on PyPI (pip only has SageAttention 1.0.6), so on this platform it needs a "
    "source build or a community wheel"
)


def _pip_sage2_installed() -> bool:
    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            installed = version("sageattention")
        except PackageNotFoundError:
            return False
    except Exception:  # noqa: BLE001
        return False
    return bool(_version_tuple(installed)) and _sage_version_too_old() is None


def _load_sage_hub_kernel() -> tuple[Any, str]:
    """(sageattn, "") from the hub build, also set in diffusers' sage_hub slot, or (None, why)."""
    with _SAGE_HUB_LOCK:
        try:
            from diffusers.models.attention_dispatch import (
                _HUB_KERNELS_REGISTRY,
                AttentionBackendName,
            )
            config = _HUB_KERNELS_REGISTRY[AttentionBackendName(SAGE_HUB_BACKEND)]
        except Exception as exc:  # noqa: BLE001
            return None, f"this diffusers build has no sage_hub backend ({type(exc).__name__})"
        if callable(getattr(config, "kernel_fn", None)):
            return config.kernel_fn, ""
        if _SAGE_HUB_FAILED:
            return None, _SAGE_HUB_FAILED[0]
        try:
            # diffusers' sage_hub backend refuses to engage without an importable kernels.
            from kernels import get_kernel
        except Exception as exc:  # noqa: BLE001
            return None, f"the kernels package is not importable ({type(exc).__name__}: {exc})"
        # Direct loader first: kernels 0.12.3 reads only the hub's model-type mirror, with no build for current torch.
        fn, direct_why = _load_sage_hub_direct()
        if callable(fn):
            config.kernel_fn = fn
            return fn, ""
        errors = [f"direct: {direct_why}"]
        versions = list(_SAGE_HUB_VERSIONS)
        default = getattr(config, "version", None)
        if isinstance(default, int) and default not in versions:
            versions.append(default)
        for ver in versions:
            try:
                fn = getattr(get_kernel(_SAGE_HUB_REPO, version = ver), "sageattn", None)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"version {ver}: {type(exc).__name__}: {str(exc)[:200]}")
                continue
            if callable(fn):
                config.kernel_fn = fn
                return fn, ""
            errors.append(f"version {ver}: no sageattn in the build")
        _SAGE_HUB_FAILED.append(f"no {_SAGE_HUB_REPO} build loads here ({'; '.join(errors)})")
        return None, _SAGE_HUB_FAILED[0]


def _load_sage_hub_direct() -> tuple[Any, str]:
    from .diffusion_sage_hub import load_sageattn
    return load_sageattn(_SAGE_HUB_DIRECT_VERSIONS, repo = _SAGE_HUB_REPO)


def _sage_hub_kernel_runs(
    target: Any,
    sageattn: Any,
    head_dims: Any = None,
) -> tuple[Optional[bool], str]:
    """(True, "") when the hub sageattn passed at every head dim, (False, why), or (None, "") when unaskable."""
    device = str(getattr(target, "torch_device", None) or getattr(target, "device", None) or "")
    if not device.startswith("cuda"):
        return None, ""
    device = _indexed_cuda_device(device)
    dtype = getattr(target, "dtype", None)
    for head_dim in _sage_probe_head_dims(head_dims):
        key = (device, str(dtype), head_dim)
        error = _SAGE_HUB_PROBE_CACHE.get(key)
        if error is None:
            try:
                error = _run_sage_probe(device, dtype, head_dim, sageattn = sageattn)
            except Exception:  # noqa: BLE001
                return None, ""
            error = _SAGE_HUB_PROBE_CACHE.setdefault(key, error)
        if error:
            return False, error
    return True, ""


def _install_sage_hub_dispatch_guard() -> bool:
    return _install_dispatch_guard(
        SAGE_HUB_BACKEND,
        lambda *a: _sage_reroute_reason(*a),
        _note_sage_reroute,
        lambda fn: _sage_custom_op(fn, _SAGE_HUB_OP_NAME),
    )


def _sage_hub_backend(
    pipe: Any,
    target: Any,
    logger: Any = None,
) -> Optional[str]:
    def _decline(why: str) -> None:
        _note_decline(why)
        if logger is not None:
            logger.warning(
                "diffusion.attention: SageAttention unavailable: %s. %s. Using the default backend",
                why,
                SAGE_SOURCE_HINT,
            )

    if target is not None and _runs_in_float32(target):
        _note_decline(_SAGE_FP32_REASON)
        if logger is not None:
            logger.warning(
                "diffusion.attention: SageAttention needs fp16 or bf16 and this pipeline runs in float32; "
                "using the default backend"
            )
        return None
    head_dims = _dit_head_dims(pipe)
    if head_dims and min(head_dims) > _SAGE_MAX_HEAD_DIM:
        _note_decline(_sage_head_dim_reason(head_dims))
        if logger is not None:
            logger.warning(
                "diffusion.attention: SageAttention serves head_dim <= %d and this model uses %s; "
                "using the default backend",
                _SAGE_MAX_HEAD_DIM,
                ",".join(str(d) for d in sorted(head_dims)),
            )
        return None
    sageattn, why = _load_sage_hub_kernel()
    if sageattn is None:
        _decline(
            "sageattention is not installed and the Hugging Face kernels-hub build could not be loaded "
            f"({why})"
        )
        return None
    if target is not None:
        runs, why = _sage_hub_kernel_runs(target, sageattn, head_dims)
        if runs is False:
            _decline(
                "sageattention is not installed and the Hugging Face kernels-hub build failed its check on "
                f"this GPU ({why})"
            )
            return None
    if not _install_sage_hub_dispatch_guard():
        _note_decline(_guard_missing_reason("sage_hub"))
        if logger is not None:
            logger.warning(
                "diffusion.attention: this diffusers build does not expose the sage_hub backend the way Unsloth "
                "expects, so masked attention calls could not be routed around it; using the default backend"
            )
        return None
    if logger is not None:
        logger.info(
            "diffusion.attention: SageAttention 2 from the Hugging Face kernels hub (%s) passed its self-check",
            _SAGE_HUB_REPO,
        )
    return SAGE_HUB_BACKEND


# Only cutlass-dsl 4.4 / 4.5 load the hub FA4 build (4.6+ lacks cute.core.ThrMma, 4.3 PipelineClcFetchAsync).
FA4_CUTLASS_DSL_MIN = (4, 4)
FA4_CUTLASS_DSL_MAX_EXCL = (4, 6)
FA4_CUTLASS_DSL_SPEC = "nvidia-cutlass-dsl>=4.4,<4.6"
FA4_TVM_FFI_SPEC = "apache-tvm-ffi>=0.1.6,<0.2,!=0.1.8,!=0.1.8.post0"
FA4_KERNELS_MIN = (0, 12, 3)
FA4_KERNELS_SPEC = "kernels==0.12.3"


def _dist_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            return version(name)
        except PackageNotFoundError:
            return None
    except Exception:  # noqa: BLE001
        return None


def fa4_cutlass_dsl_ok(installed: Optional[str]) -> bool:
    have = _version_tuple(installed or "")[:2]
    return bool(have) and FA4_CUTLASS_DSL_MIN <= have < FA4_CUTLASS_DSL_MAX_EXCL


def _cutlass_dsl_dependents() -> list[str]:
    found = []
    try:
        from importlib.metadata import distributions
        for dist in distributions():
            for req in dist.requires or ():
                head = (
                    re.split(r"[\s;\[<>=!~]", req.strip(), maxsplit = 1)[0].lower().replace("_", "-")
                )
                if head == "nvidia-cutlass-dsl" and "extra ==" not in req:
                    found.append(
                        f"{dist.metadata['Name']} {dist.version} ({req.split(';')[0].strip()})"
                    )
                    break
    except Exception:  # noqa: BLE001
        pass
    return sorted(set(found))


def _fa4_python_deps_plan() -> tuple[list[str], Optional[str]]:
    """(requirements, refusal); never replaces an out-of-range cutlass-dsl, other packages may need it."""
    reqs: list[str] = []
    kernels = _dist_version("kernels")
    if (
        kernels is not None
        and _version_tuple(kernels)
        and _version_tuple(kernels) < FA4_KERNELS_MIN
    ):
        # Same dependencies as 0.12.1, so --no-deps is safe.
        reqs.append(FA4_KERNELS_SPEC)
    cutlass = _dist_version("nvidia-cutlass-dsl")
    if cutlass is None:
        reqs.append(FA4_CUTLASS_DSL_SPEC)
    elif not fa4_cutlass_dsl_ok(cutlass):
        users = [d for d in _cutlass_dsl_dependents() if not d.lower().startswith("flash-attn")]
        return [], (
            f"FlashAttention 4 from the kernels hub loads only with nvidia-cutlass-dsl 4.4.x or 4.5.x and {cutlass} is "
            "installed"
            + (f" (required by {', '.join(users)})" if users else "")
            + "; Unsloth does not replace it"
        )
    if _dist_version("apache-tvm-ffi") is None:
        reqs.append(FA4_TVM_FFI_SPEC)
    if _dist_version("einops") is None:
        reqs.append("einops")
    return reqs, None


def _pinned_constraints_file() -> Optional[str]:
    """Pins every installed distribution so a dependency install cannot move anything."""
    try:
        from .diffusion_nvfp4_install import _write_constraints, installed_distributions
        return _write_constraints(installed_distributions())
    except Exception:  # noqa: BLE001
        return None


def _refresh_diffusers_kernels_version(logger: Any = None) -> None:
    """Refresh diffusers' kernels version only before kernels is imported; after that, restart."""
    import sys

    if "kernels" in sys.modules:
        if logger is not None:
            logger.warning(
                "diffusion.attention: kernels was upgraded to %s for FlashAttention 4 and takes effect after Unsloth "
                "restarts; this load uses the default backend",
                FA4_KERNELS_SPEC.split("==", 1)[1],
            )
        return
    try:
        from diffusers.utils import import_utils
        installed = _dist_version("kernels")
        if installed and getattr(import_utils, "_kernels_version", None) not in (None, installed):
            import_utils._kernels_version = installed
            import_utils._kernels_available = True
            # diffusers memoizes is_kernels_version, so a check made before the upgrade would still answer False.
            cache_clear = getattr(
                getattr(import_utils, "is_kernels_version", None), "cache_clear", None
            )
            if callable(cache_clear):
                cache_clear()
    except Exception:  # noqa: BLE001
        pass


# cutlass-dsl reaches sys.path through a .pth file (libs-base in 4.4 / 4.5, the main dist in 4.6+).
_PTH_DISTRIBUTIONS = ("nvidia-cutlass-dsl-libs-base", "nvidia-cutlass-dsl")


def _activate_installed_pth_files(names: tuple[str, ...] = _PTH_DISTRIBUTIONS) -> None:
    """Run the .pth files of ``names`` now: the interpreter reads them only at startup."""
    try:
        import site
        import sys
        from importlib.metadata import PackageNotFoundError, distribution
    except Exception:  # noqa: BLE001
        return
    for name in names:
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            continue
        except Exception:  # noqa: BLE001
            continue
        for entry in dist.files or ():
            if not str(entry).endswith(".pth") or "/" in str(entry).replace("\\", "/"):
                continue
            try:
                path = os.fspath(dist.locate_file(entry))
                site.addpackage(os.path.dirname(path), os.path.basename(path), set(sys.path))
            except Exception:  # noqa: BLE001
                continue


def _ensure_fa4_python_deps(logger: Any = None) -> Optional[str]:
    """Returns the refusal reason, or None."""
    import importlib
    import subprocess
    import sys

    reqs, refusal = _fa4_python_deps_plan()
    if refusal is not None:
        if logger is not None:
            logger.warning("diffusion.attention: %s; using the default backend", refusal)
        return refusal
    if not reqs:
        # A FlashInfer install earlier in this process may have added cutlass-dsl without running its .pth.
        _activate_installed_pth_files()
        return None
    key = "fa4-deps:" + ",".join(reqs)
    if key in _INSTALL_ATTEMPTED:
        return None
    _INSTALL_ATTEMPTED.add(key)
    kernels_upgrade = [r for r in reqs if r == FA4_KERNELS_SPEC]
    deps = [r for r in reqs if r != FA4_KERNELS_SPEC]
    if logger is not None:
        logger.info(
            "diffusion.attention: installing %s for backend=flash_4_hub (wheel-only)",
            ", ".join(reqs),
        )
    base = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--only-binary",
        ":all:",
    ]
    constraints = _pinned_constraints_file() if deps else None
    try:
        if kernels_upgrade:
            subprocess.run(
                base + ["--no-deps", *kernels_upgrade], capture_output = True, timeout = 600, check = True
            )
            _refresh_diffusers_kernels_version(logger)
        if deps:
            # The constraints, when available, stop pip from moving installed packages.
            cmd = base + (["-c", constraints] if constraints else []) + deps
            subprocess.run(cmd, capture_output = True, timeout = 600, check = True)
        importlib.invalidate_caches()
        _activate_installed_pth_files()
    except Exception as exc:  # noqa: BLE001 - FA4 then falls back at set time
        if logger is not None:
            stderr = getattr(exc, "stderr", None)
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors = "replace")
            logger.warning(
                "diffusion.attention: could not install %s for FlashAttention 4: %s",
                ", ".join(reqs),
                _redacted_for_log((stderr or "").strip()[-1500:]) or _redacted_for_log(str(exc)),
            )
    finally:
        if constraints:
            try:
                os.unlink(constraints)
            except OSError:
                pass
    return None


# Wheels only (--only-binary=:all:): source builds need a CUDA toolchain the host may lack.
_INSTALLABLE_BACKENDS: dict[str, tuple[str, str]] = {
    # PyPI sageattention is only SageAttention 1, so use the hub build.
    "sage": ("kernels", "kernels"),
    "flash": ("flash_attn", "flash-attn"),
    "_flash_3_hub": ("kernels", "kernels"),  # FA3/FA4 from the HF kernels hub
    "flash_4_hub": ("kernels", "kernels"),
    # Never passed to pip by name; see _MATCHED_WHEEL_BACKENDS.
    "xformers": ("xformers", "xformers"),
}

# auto (default) or 1 installs a missing package on request; 0 never installs.
_ATTENTION_INSTALL_ENV = "UNSLOTH_DIFFUSION_ATTENTION_INSTALL"

# A recorded attempt stops the in-lock apply re-running the 600s install under _generate_lock.
_INSTALL_ATTEMPTED: set[str] = set()

# Wheels resolved against the running torch.
_MATCHED_WHEEL_BACKENDS = frozenset({"xformers"})
_XFORMERS_WHEEL_TARGET: Optional[tuple[Optional[str], Optional[str]]] = None
_XFORMERS_WHEEL_LOCK = threading.Lock()


_URL_IN_TEXT = re.compile(r"[a-zA-Z][a-zA-Z0-9+.\-]*://[^\s'\"<>]+")


def _redacted_for_log(text: str) -> str:
    """pip echoes URLs in stderr, and they may carry credentials."""
    try:
        from utils.wheel_utils import redact_url_credentials
    except Exception:  # noqa: BLE001 -- redaction must never be the thing that breaks a log
        return text
    return _URL_IN_TEXT.sub(lambda m: redact_url_credentials(m.group(0)), text)


def _xformers_wheel_target() -> tuple[Optional[str], Optional[str]]:
    """Exact xFormers wheel for this torch+CUDA pair, or a refusal: a mismatch loads silently broken."""
    global _XFORMERS_WHEEL_TARGET
    with _XFORMERS_WHEEL_LOCK:
        if _XFORMERS_WHEEL_TARGET is not None:
            return _XFORMERS_WHEEL_TARGET
        try:
            from utils.wheel_utils import probe_torch_wheel_env, xformers_wheel_url

            # include_windows: xFormers publishes win_amd64 wheels.
            env = probe_torch_wheel_env(timeout = 30, include_windows = True)
        except Exception as exc:  # noqa: BLE001 -- must never break a model load
            return (None, f"the xFormers wheel could not be resolved ({exc})")
        if env is None:
            # Not cached: a probe timeout is transient.
            return (
                None,
                "torch could not be probed, or this platform has no xFormers wheel "
                "(macOS / Windows on ARM)",
            )
        url = xformers_wheel_url(env)
        if url is None:
            # Name the platform: Linux aarch64 has no wheel even for a supported torch and CUDA pair.
            target = (
                None,
                f"no xFormers wheel is published for torch "
                f"{env.get('torch_version') or 'unknown'} with CUDA "
                f"{env.get('cuda_version') or 'none'} on "
                f"{env.get('platform_tag') or 'this platform'}",
            )
        else:
            target = (url, None)
        _XFORMERS_WHEEL_TARGET = target
        return target


# kernels >= 0.14.1 requires huggingface-hub >= 1.10.0.
_KERNELS_HUB_FLOOR = (1, 10)


def _kernels_hub_compatible() -> bool:
    """False for hub under 1.10; unknown hub allows install; --no-deps leaves this the only floor check."""
    try:
        import re
        from importlib.metadata import version

        m = re.match(r"\s*(\d+)(?:\.(\d+))?", version("huggingface_hub"))
        if m is None:
            return True
        return (int(m.group(1)), int(m.group(2) or 0)) >= _KERNELS_HUB_FLOOR
    except Exception:  # noqa: BLE001 - unknown hub -> keep the previous permissive behaviour
        return True


def _ensure_attention_backend_installed(backend: str, logger: Any = None) -> Optional[str]:
    if backend == "sage" and _pip_sage2_installed():
        return None
    reason = _ensure_backend_package(backend, logger)
    if reason is not None or backend not in ("flash_4_hub", "sage"):
        return reason
    if os.environ.get(_ATTENTION_INSTALL_ENV, "auto").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    try:
        import importlib.util
        if importlib.util.find_spec("kernels") is None:
            return None
    except Exception:  # noqa: BLE001
        return None
    if backend == "sage":
        # Fetched here, outside the loader's locks; apply finds it in diffusers' registry.
        _load_sage_hub_kernel()
        return None
    return _ensure_fa4_python_deps(logger)


def _ensure_backend_package(backend: str, logger: Any = None) -> Optional[str]:
    """Best-effort wheel-only install; returns the policy refusal reason, or None, and never raises."""
    import importlib.util
    import os
    import sys

    spec = _INSTALLABLE_BACKENDS.get(backend)
    if spec is None:
        return None
    module, package = spec
    gate = os.environ.get(_ATTENTION_INSTALL_ENV, "auto").strip().lower()
    if gate in ("0", "false", "no", "off"):
        return None
    # A hidden package stays unusable until restart; skip without recording an attempt.
    if module in sys.modules and sys.modules[module] is None:
        reason = f"{module} is disabled in this process because it requires a different torch"
        if module == "kernels":
            from utils.kernels_compat import hidden_reason
            reason = hidden_reason() or reason
        remedy = "restart Unsloth once the installer has removed it"
        if module == "xformers":
            from core._torchao_stub import xformers_hidden_reason
            if xformers_hidden_reason():
                reason, remedy = xformers_hidden_reason(), "then restart Unsloth"
        if logger is not None:
            logger.warning(
                "diffusion.attention: not installing %s for backend=%s: %s; %s. Using the "
                "default backend",
                package,
                backend,
                reason,
                remedy,
            )
        return reason
    # Policy refusal, checked before _INSTALL_ATTEMPTED so a fixed env can still install.
    if package == "kernels" and not _kernels_hub_compatible():
        if logger is not None:
            logger.warning(
                "diffusion.attention: not installing 'kernels' for backend=%s — the resident "
                "huggingface_hub is below %d.%d and a kernels install would break every later "
                "diffusers pipeline import; using the default backend",
                backend,
                *_KERNELS_HUB_FLOOR,
            )
        return "the resident huggingface_hub is too old for the kernels package"
    try:
        if importlib.util.find_spec(module) is not None:
            # Deliberately leave a mismatched xformers alone: install.ps1 repairs it outside any request.
            return None
    except Exception:  # noqa: BLE001 - a broken install probes as missing; try the install
        pass
    # PyPI flash-attn is the CUDA build: never pip it onto a ROCm torch.
    if backend == "flash" and _torch_is_rocm():
        reason = "flash-attn on PyPI is the NVIDIA CUDA build"
        if logger is not None:
            logger.warning(
                "diffusion.attention: not installing %s for backend=%s on ROCm: %s; %s. Using the default backend",
                package,
                backend,
                reason,
                _ROCM_FLASH_HINT,
            )
        return reason
    # xformers binds one exact (torch, CUDA) pair: resolve a matching wheel URL or refuse.
    if backend in _MATCHED_WHEEL_BACKENDS:
        wheel_url, refusal = _xformers_wheel_target()
        if wheel_url is None:
            if logger is not None:
                logger.warning(
                    "diffusion.attention: not installing %s for backend=%s — %s; an unpinned "
                    "install would land an extension that cannot load next to the resident "
                    "torch and would disable memory-efficient attention silently. Using the "
                    "default backend",
                    package,
                    backend,
                    refusal,
                )
            return refusal
        package = wheel_url
    # Log a redacted URL, since the mirror URL may carry a token.
    display = _redacted_for_log(package)
    if package in _INSTALL_ATTEMPTED:
        return None
    _INSTALL_ATTEMPTED.add(package)
    import subprocess

    requirement = package
    previous_kernels = None
    if package == "kernels":
        # Unpinned, pip takes the newest kernels, which an older transformers cannot import next to.
        from utils.kernels_compat import current_kernels_install_spec

        requirement = current_kernels_install_spec()
        previous_kernels = _dist_version("kernels")
        display = requirement
    if logger is not None:
        logger.info(
            "diffusion.attention: installing %s for backend=%s (wheel-only)", display, backend
        )
    try:
        subprocess.run(
            # --no-deps: wheels pin an exact torch that would replace the running one.
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--only-binary",
                ":all:",
                "--no-deps",
                requirement,
            ],
            capture_output = True,
            timeout = 600,
            check = True,
        )
        # Without this, find_spec can miss the new wheel.
        importlib.invalidate_caches()
        if package == "kernels":
            from utils.kernels_compat import check_kernels_install

            # A kernels transformers cannot import breaks every later process: roll it back instead.
            if check_kernels_install(previous_kernels, logger):
                _refresh_diffusers_kernels_version(logger)
    except Exception as exc:  # noqa: BLE001 - no wheel / no network -> native fallback
        if logger is not None:
            # str(CalledProcessError) shows only the exit code.
            stderr = getattr(exc, "stderr", None)
            if stderr:
                if isinstance(stderr, bytes):
                    stderr = stderr.decode("utf-8", errors = "replace")
                logger.warning(
                    "diffusion.attention: could not install %s; pip failed with: %s",
                    display,
                    # pip echoes the URL it was given, so redact its output too.
                    _redacted_for_log(stderr.strip()) or str(exc),
                )
            else:
                logger.warning(
                    "diffusion.attention: could not install %s (%s); falling back to default",
                    display,
                    _redacted_for_log(str(exc)),
                )
    return None


def _torch_is_rocm() -> bool:
    try:
        import torch

        from core._torchao_stub import _module_is_rocm
        return _module_is_rocm(torch)
    except Exception:  # noqa: BLE001
        return False


def _attention_dits(pipe: Any) -> list:
    """Every DiT the denoise loop runs: the backend must be set on all, or the second keeps the native default."""
    from .diffusion_autoopt.targets import denoiser_dits
    return denoiser_dits(pipe)


# cuDNN 9.19/9.20 (torch 2.11-2.13) has no head_dim 256 kernel, and a pinned cuDNN has no fallback.
_CUDNN_HEAD_DIM_CACHE: dict[tuple[str, str, int], bool] = {}


def _dit_head_dims(pipe: Any) -> set[int]:
    dims: set[int] = set()
    for dit in _attention_dits(pipe):
        config = getattr(dit, "config", None)
        value = None
        try:
            value = config.get("attention_head_dim") if hasattr(config, "get") else None
        except Exception:  # noqa: BLE001
            value = None
        if isinstance(value, int) and not isinstance(value, bool):
            dims.add(value)
            continue
        if isinstance(value, (list, tuple)) and value and all(isinstance(v, int) for v in value):
            dims.update(value)
            continue
        modules = getattr(dit, "modules", None)
        if not callable(modules):
            continue
        try:
            for module in modules():
                hd = getattr(module, "head_dim", None)
                if isinstance(hd, int) and not isinstance(hd, bool) and hd > 0:
                    dims.add(hd)
        except Exception:  # noqa: BLE001
            continue
    return dims


CUDNN_HEAD_DIM_PROBE_ENV = "UNSLOTH_DIFFUSION_CUDNN_HEAD_DIM_PROBE"


def _run_cudnn_head_dim_probe(device: str, dtype: Any, head_dim: int) -> bool:
    """True when cuDNN attention runs at head_dim; raises when that cannot be determined."""
    import torch

    if dtype not in (torch.float16, torch.bfloat16):
        dtype = torch.bfloat16
    # torch segfaults on relaunching a shape cuDNN failed to build, so do not reuse _probe_sdpa_kernels' shape.
    q = torch.zeros((1, 2, 16, int(head_dim)), device = device, dtype = dtype)
    try:
        from torch.backends.cuda import SDPAParams, can_use_cudnn_attention
    except ImportError:
        SDPAParams = can_use_cudnn_attention = None
    direct = None
    if SDPAParams is not None and can_use_cudnn_attention is not None:
        try:
            params = SDPAParams(q, q, q, None, 0.0, False, False)
        except TypeError:  # torch < 2.5 has no enable_gqa argument
            params = SDPAParams(q, q, q, None, 0.0, False)
        if not can_use_cudnn_attention(params, False):
            return False
        # sdpa_kernel flags are process-wide and would break other threads; the gate makes the bare op safe.
        direct = torch._scaled_dot_product_cudnn_attention
    from .diffusion_sdpa_pin import CUDNN, pinned_sdpa

    try:
        if direct is not None:
            direct(q, q, q, None, False)
        else:
            pinned_sdpa(CUDNN, q, q, q)
    except (torch.cuda.OutOfMemoryError, TypeError):
        raise  # TypeError: the op was re-signed, so no answer
    except Exception:  # noqa: BLE001 - "No available kernel" is the answer
        return False
    return True


def _cudnn_runs_head_dim(target: Any, head_dim: int) -> Optional[bool]:
    """Whether cuDNN attention runs at head_dim on target; None when that cannot be determined (not cached)."""
    device = str(getattr(target, "torch_device", None) or getattr(target, "device", None) or "")
    if not device.startswith("cuda"):
        return None
    device = _indexed_cuda_device(device)
    dtype = getattr(target, "dtype", None)
    # Keyed on the dtype the probe runs at: launching a failed shape twice segfaults.
    asked = "torch.float16" if str(dtype) == "torch.float16" else "torch.bfloat16"
    key = (device, asked, int(head_dim))
    cached = _CUDNN_HEAD_DIM_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        ran = _run_cudnn_head_dim_probe(device, dtype, head_dim)
    except Exception:  # noqa: BLE001 - no torch, no device, allocator trouble: no answer about the kernel
        return None
    return _CUDNN_HEAD_DIM_CACHE.setdefault(key, bool(ran))


def _native_sdp_choice(
    device: str,
    dtype: Any,
    head_dim: int,
    masked: bool = False,
) -> int:
    """torch's own SDPA choice (an SDPBackend value); masked asks with a boolean key-padding mask."""
    import torch

    q = torch.zeros(1, 2, 256, int(head_dim), device = device, dtype = dtype)
    if not masked:
        return int(torch._fused_sdp_choice(q, q, q))
    mask = torch.ones(1, 1, 1, 256, device = device, dtype = torch.bool)
    mask[..., -1] = False
    return int(torch._fused_sdp_choice(q, q, q, attn_mask = mask))


def _dits_mask_attention(pipe: Any) -> bool:
    return any(type(dit).__name__ in MASKED_ATTENTION_DITS for dit in _attention_dits(pipe))


def _probe_choice(device: str, dtype: Any, head_dim: int, masked: bool) -> int:
    if masked:
        return _native_sdp_choice(device, dtype, head_dim, masked = True)
    return _native_sdp_choice(device, dtype, head_dim)


def _device_capability(device: str) -> tuple[int, int]:
    import torch
    return tuple(torch.cuda.get_device_capability(device))  # type: ignore[return-value]


def _native_dispatches_cudnn(pipe: Any, target: Any) -> bool:
    """True when native SDPA on Blackwell already picks cuDNN for every head dim; unknowns keep the pin."""
    if (os.environ.get(BLACKWELL_NATIVE_ATTN_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return False
    if not _is_cuda_nvidia(target):
        return False
    device = str(getattr(target, "torch_device", None) or getattr(target, "device", None) or "")
    if not device.startswith("cuda"):
        return False
    dims = _dit_head_dims(pipe)
    if not dims:
        return False
    try:
        import torch
        from torch.nn.attention import SDPBackend

        device = _indexed_cuda_device(device)
        if _device_capability(device) < (10, 0):
            return False
        dtype = getattr(target, "dtype", None)
        if dtype not in (torch.bfloat16, torch.float16):
            return False
        masked = _dits_mask_attention(pipe)
        for dim in sorted(dims):
            key = (device, str(dtype), int(dim), masked)
            hit = _NATIVE_DISPATCH_CACHE.get(key)
            if hit is None:
                hit = _probe_choice(device, dtype, dim, masked) == int(SDPBackend.CUDNN_ATTENTION)
                _NATIVE_DISPATCH_CACHE[key] = hit
            if not hit:
                return False
        return True
    except Exception:  # noqa: BLE001 - unaskable: keep the pin
        return False


def _native_flash_measured_faster(pipe: Any, target: Any) -> bool:
    """True when native SDPA picks FLASH for every head dim on a FLASH_FASTER_CAPABILITIES card."""
    if (os.environ.get(NATIVE_FLASH_ATTN_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    if not _is_cuda_nvidia(target):
        return False
    device = str(getattr(target, "torch_device", None) or getattr(target, "device", None) or "")
    if not device.startswith("cuda"):
        return False
    dims = _dit_head_dims(pipe)
    if not dims:
        return False
    try:
        import torch
        from torch.nn.attention import SDPBackend

        device = _indexed_cuda_device(device)
        if tuple(_device_capability(device)) not in FLASH_FASTER_CAPABILITIES:
            return False
        dtype = getattr(target, "dtype", None)
        if dtype not in (torch.bfloat16, torch.float16):
            return False
        # No flash kernel takes a mask, so ask the way the real block call does.
        masked = _dits_mask_attention(pipe)
        for dim in sorted(dims):
            key = (device, str(dtype), int(dim), masked)
            hit = _NATIVE_FLASH_CACHE.get(key)
            if hit is None:
                hit = _probe_choice(device, dtype, dim, masked) == int(SDPBackend.FLASH_ATTENTION)
                _NATIVE_FLASH_CACHE[key] = hit
            if not hit:
                return False
        return True
    except Exception:  # noqa: BLE001 - unaskable: keep the pin
        return False


def _cudnn_serves_pipe(
    pipe: Any,
    target: Any,
    logger: Any = None,
) -> bool:
    """False only when cuDNN demonstrably lacks a DiT head_dim."""
    if (os.environ.get(CUDNN_HEAD_DIM_PROBE_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return True
    missing = sorted(d for d in _dit_head_dims(pipe) if _cudnn_runs_head_dim(target, d) is False)
    if missing and logger is not None:
        logger.warning(
            "diffusion.attention: cuDNN attention has no kernel for head_dim %s with this torch/cuDNN build; "
            "keeping the default SDPA dispatch",
            ",".join(str(d) for d in missing),
        )
    return not missing


def _configure_native_attention(pipe: Any, target: Any, logger: Any) -> None:
    rocm = _is_cuda_rocm(target)
    if rocm:
        try:
            guard_rocm_fused_sdpa(target, logger)
        except Exception as exc:
            _warn(logger, "ROCm fused SDPA check", exc)
    mps = getattr(target, "device", None) == "mps"
    if mps or (rocm and sdpa_math_only(target)):
        try:
            from .diffusion_qwenimage21_math import install
            if install(pipe, target, logger):
                if logger is not None and not mps:
                    logger.warning(
                        "diffusion.attention: Qwen-Image-2.1 is using bounded math attention; "
                        "check the AMD device packages if fused kernels are expected on this GPU"
                    )
                return
        except Exception as exc:
            _warn(logger, "bounded Qwen-Image-2.1 math attention", exc)
    warn_if_sdpa_math_only(target, logger, _dit_head_dims(pipe))


def _auto_request(requested: Any) -> bool:
    try:
        return normalize_attention_backend(requested) == ATTN_AUTO
    except ValueError:
        return False


_FLASH_FAMILY = frozenset({"flash", "_flash_3_hub", "flash_4_hub"})


def explicit_pick_fallback(
    target: Any,
    requested: Any,
    *,
    speed_active: bool,
    family: Any = None,
) -> Optional[str]:
    """Closest kernel to an unrunnable pick; None with speed off, which must stay bit-identical."""
    try:
        alias = normalize_attention_backend(requested)
    except ValueError:
        return None
    if alias in (ATTN_AUTO, INT8_ATTENTION_BACKEND) or _ALIASES[alias] == ATTN_NATIVE:
        return None
    if not speed_active or not _is_cuda_nvidia(target):
        return None
    if _ALIASES[alias] in _FLASH_FAMILY:
        return "_native_flash"
    try:
        pick = select_attention_backend(target, None, speed_active = speed_active, family = family)
    except Exception:  # noqa: BLE001
        return None
    return pick if isinstance(pick, _AutoCudnn) else None


def apply_attention_backend(
    pipe: Any,
    backend: Optional[str],
    *,
    logger: Any = None,
    target: Any = None,
    requested: Optional[str] = None,
    speed_active: bool = True,
    speed_unset_only: bool = False,
    int8_policy: Any = None,
    fallback: Any = None,
    strided_processors: bool = False,
) -> Optional[str]:
    """INT8 is never raced over an explicit attention pick; only a forced kernel layers on top of it."""

    def int8_settles() -> bool:
        if not _auto_request(requested):
            return False
        from .diffusion_int8_attention_dispatch import settles_without_flash
        return settles_without_flash(
            pipe,
            target,
            policy = int8_policy,
            speed_active = speed_active,
            speed_unset_only = speed_unset_only,
        )

    engaged = _apply_attention_backend(
        pipe,
        backend,
        logger = logger,
        target = target,
        strided_processors = strided_processors,
        int8_settles = int8_settles,
    )
    if fallback is not None and _status_name(engaged) == ATTN_NATIVE:
        first = attention_decline(pipe)
        engaged = _apply_attention_backend(
            pipe, fallback, logger = logger, target = target, strided_processors = strided_processors
        )
        if isinstance(first, dict):
            _stamp_decline(pipe, {**first, "engaged": _status_name(engaged)})
        if logger is not None:
            logger.info(
                "diffusion.attention: %s could not run here; falling back to %s",
                "the requested backend" if backend is None else _backend_label(backend),
                _backend_label(engaged),
            )
    try:
        from .diffusion_int8_attention import mode as int8_mode
        from .diffusion_int8_attention import requested as int8_requested
        int8_forced = int8_mode(int8_policy) == "force" or int8_requested(requested)
    except Exception:  # noqa: BLE001
        int8_forced = False
    if target is not None:
        try:
            from .diffusion_int8_attention import forget_plans
            forget_plans()
        except Exception as exc:  # noqa: BLE001 - an optimisation: the engaged backend stays
            _warn(logger, "unsloth_int8 plans", exc)
    if target is not None and (engaged is None or str(engaged).startswith("_native")):
        try:
            from .diffusion_int8_attention import (
                BACKEND,
                INCUMBENT_ATTR,
                install_auto,
                install_requested,
            )

            try:
                setattr(pipe, INCUMBENT_ATTR, engaged)
            except Exception:  # noqa: BLE001 - a slotted pipeline: the status keeps the kernel's name
                pass
            if install_requested(pipe, requested, target, logger = logger, policy = int8_policy):
                return BACKEND
            if _auto_request(requested) and install_auto(
                pipe,
                target,
                logger = logger,
                speed_active = speed_active,
                speed_unset_only = speed_unset_only,
                policy = int8_policy,
            ):
                return BACKEND
        except Exception as exc:  # noqa: BLE001 - an optimisation: the engaged backend stays
            _warn(logger, "unsloth_int8", exc)
    # an explicit attention pick keeps its backend unless the kernel is forced on top of it
    if target is not None and (int8_forced or _auto_request(requested)):
        try:
            from .diffusion_int8_attention import BACKEND
            from .diffusion_int8_attention_dispatch import install as install_int8_dispatch
            if install_int8_dispatch(
                pipe,
                target,
                requested = requested,
                logger = logger,
                speed_active = speed_active,
                speed_unset_only = speed_unset_only,
                policy = int8_policy,
            ):
                return BACKEND
        except Exception as exc:  # noqa: BLE001 - an optimisation: the engaged backend stays
            _warn(logger, "unsloth_int8 dispatch", exc)
    elif target is not None:
        try:
            # an earlier route on these DiTs gives the explicit pick back its own backend
            from .diffusion_int8_attention_dispatch import remove as remove_int8_dispatch
            remove_int8_dispatch(pipe)
        except Exception as exc:  # noqa: BLE001 - an optimisation: the engaged backend stays
            _warn(logger, "unsloth_int8 dispatch", exc)
    return engaged


def _apply_attention_backend(
    pipe: Any,
    backend: Optional[str],
    *,
    logger: Any = None,
    target: Any = None,
    strided_processors: bool = False,
    int8_settles: Optional[Callable[[], bool]] = None,
) -> Optional[str]:
    _APPLY_NOTES.why = None
    tried = None if backend in (None, ROCM_FLASH_CANDIDATE) else str(backend)
    try:
        engaged = _apply_attention_backend_impl(
            pipe,
            backend,
            logger = logger,
            target = target,
            strided_processors = strided_processors,
            int8_settles = int8_settles,
        )
    finally:
        why = getattr(_APPLY_NOTES, "why", None)
        _APPLY_NOTES.why = None
    declined = None
    if tried is not None and _status_name(engaged) not in _same_backend(_status_name(tried)):
        declined = {"tried": tried, "engaged": _status_name(engaged), "reason": why}
    _stamp_decline(pipe, declined)
    return engaged


def _apply_attention_backend_impl(
    pipe: Any,
    backend: Optional[str],
    *,
    logger: Any = None,
    target: Any = None,
    strided_processors: bool = False,
    int8_settles: Optional[Callable[[], bool]] = None,
) -> Optional[str]:
    from .diffusion_sdpa_pin import install as install_sdpa_pin

    native_kernel = False
    if target is not None:
        try:
            guard_rocm_fused_sdpa(target, logger)
        except Exception as exc:
            _warn(logger, "ROCm fused SDPA check", exc)
        install_rocm_contiguous_kv(target)
        if _target_device(target).split(":")[0] == "mps":
            from core._mps_sdpa_guard import install_mps_large_attention_guard
            install_mps_large_attention_guard(logger)
    from .diffusion_tp2 import is_installed as _tp_installed

    install_sdpa_pin()
    tp = [t for t in _attention_dits(pipe) if _tp_installed(t)]
    if tp:
        # diffusers' setter cannot reach the TP shards' processors, so they keep the backend they were built with.
        kept = getattr(tp[0], ATTENTION_BACKEND_ATTR, None)
        if logger is not None:
            logger.info(
                "diffusion.attention: tensor-parallel denoiser keeps backend=%s (request %s not applied)",
                kept or "native",
                backend,
            )
        return kept
    setters = [
        s
        for s in (getattr(t, "set_attention_backend", None) for t in _attention_dits(pipe))
        if callable(s)
    ]
    if not setters:
        # SDXL U-Net has no backend setter but still runs SDPA: report the math-only diagnosis.
        if target is not None:
            _configure_native_attention(pipe, target, logger)
        return None
    for dit in _attention_dits(pipe):  # only an auto admission below re-arms per-length gating
        try:
            setattr(dit, ROCM_FLASH_GATE_ATTR, None)
        except Exception:  # noqa: BLE001
            pass
    auto_pick = False
    if backend == ROCM_FLASH_CANDIDATE:
        if (
            int8_settles is not None
            and _rocm_flash_mode() == "auto"
            and not _rocm_flash_verdicts_known(pipe, target)
            and int8_settles()
        ):
            backend = None
            if logger is not None:
                logger.info(
                    "diffusion.attention: ROCm flash not timed; INT8 attention is far ahead of native on this card"
                )
        else:
            backend = "flash" if _rocm_flash_block_admitted(pipe, target, logger) else None
    if backend is not None:
        _ensure_attention_backend_installed(backend, logger)
        if backend == "sage":
            if _pip_sage2_installed():
                if not _sage_usable(pipe, target, logger):
                    backend = None
            else:
                too_old = _sage_version_too_old()
                if too_old and logger is not None:
                    logger.info("diffusion.attention: ignoring %s", too_old)
                backend = _sage_hub_backend(pipe, target, logger)
        # Re-verify at the dtype the pipeline runs in: selection may have seen the pre-promotion (fp16) dtype.
        if (
            backend == "flash"
            and target is not None
            and _is_cuda_rocm(target)
            and not _rocm_flash_attn_runs(target)
        ):
            _note_decline(
                f"flash_attn did not pass its check at {_dtype_name(target)} on this ROCm GPU"
            )
            backend = None
        if (
            backend == "flash"
            and target is not None
            and _is_cuda_rocm(target)
            and not _install_rocm_flash_dispatch_guard()
        ):
            # An explicit request too: without the guard a masked call would raise mid-generation, not run native.
            _note_decline(_guard_missing_reason("flash"))
            if logger is not None:
                logger.warning(
                    "diffusion.attention: this diffusers build does not expose the flash backend the way Unsloth "
                    "expects, so masked attention calls could not be routed around it; using the default backend"
                )
            backend = None
        if (
            backend == "_native_cudnn"
            and target is not None
            and not _cudnn_serves_pipe(pipe, target, logger)
        ):
            _note_decline(
                "cuDNN attention has no kernel for this model's head_dim with this torch/cuDNN build"
            )
            backend = None
        if backend == "_native_flash" and target is not None:
            # H3 Auto can pick flash after select(); refuse exclusive flash when this build has no kernel (#16294).
            try:
                kernels = available_sdpa_kernels(target)
            except Exception:  # noqa: BLE001 -- an unreadable probe must not force flash
                kernels = ()
            if SDPA_FLASH not in kernels:
                _note_decline("flash SDPA is not available in this torch build")
                # A probe that answered without cuDNN keeps the default dispatch; an empty one keeps Auto's cuDNN.
                cudnn_ok = (not kernels or SDPA_CUDNN in kernels) and _cudnn_serves_pipe(
                    pipe, target, logger
                )
                if logger is not None:
                    logger.info(
                        "diffusion.attention: flash SDPA unavailable on this torch build; using %s",
                        "cuDNN" if cudnn_ok else "the default SDPA dispatch",
                    )
                backend = AUTO_CUDNN if cudnn_ok else None
        if (
            isinstance(backend, _AutoCudnn)
            and target is not None
            and _native_dispatches_cudnn(pipe, target)
        ):
            if strided_processors:
                native_kernel = True
                if logger is not None:
                    logger.info(
                        "diffusion.attention: auto names cuDNN for the strided attention processors (native SDPA "
                        "already dispatches it on this Blackwell card, so they call it unwrapped)"
                    )
            else:
                if logger is not None:
                    logger.info(
                        "diffusion.attention: auto keeps native SDPA (it already dispatches cuDNN on this Blackwell "
                        "card; %s=0 pins cuDNN)",
                        BLACKWELL_NATIVE_ATTN_ENV,
                    )
                backend = None
        if (
            isinstance(backend, _AutoCudnn)
            and not native_kernel
            and target is not None
            and _native_flash_measured_faster(pipe, target)
        ):
            if strided_processors:
                # native runs flash at every head dim here: naming it runs the same kernel, unwrapped
                native_kernel = True
                if logger is not None:
                    logger.info(
                        "diffusion.attention: auto names flash SDPA for the strided attention processors (native "
                        "SDPA already dispatches it on this card, so they call it unwrapped)"
                    )
                backend = "_native_flash"
            else:
                if logger is not None:
                    logger.info(
                        "diffusion.attention: auto keeps native SDPA (flash attention measured faster than the "
                        "cuDNN pin on this card; %s=0 pins cuDNN)",
                        NATIVE_FLASH_ATTN_ENV,
                    )
                backend = None
        auto_pick = isinstance(backend, _AutoCudnn)
        if backend is not None:
            backend = str(backend)
        if backend == "flash_4_hub" and not _install_fa4_dispatch_guard():
            _note_decline(_guard_missing_reason("flash_4_hub"))
            if logger is not None:
                logger.warning(
                    "diffusion.attention: this diffusers build does not expose the flash_4_hub backend the way "
                    "Unsloth expects, so masked attention calls could not be routed around it; using the default "
                    "backend"
                )
            backend = None
    if backend is not None:
        engaged = False
        for fn in setters:
            try:
                fn(backend)
                engaged = True
            except Exception as exc:  # noqa: BLE001 - unavailable kernel -> restore native below
                _note_decline(
                    f"diffusers could not set it ({type(exc).__name__}: {str(exc)[:200]})"
                )
                _warn(logger, backend, exc)
        if (
            engaged
            and backend == "flash_4_hub"
            and target is not None
            and _fa4_kernel_runs(target, logger, _dit_head_dims(pipe)) is False
        ):
            # set_attention_backend fetches the kernel, so probe after it and undo the pin on failure.
            _note_decline("FlashAttention 4 did not pass its check on this GPU")
            for fn in setters:
                try:
                    fn(ATTN_NATIVE)
                except Exception as exc:  # noqa: BLE001
                    _warn(logger, ATTN_NATIVE, exc)
            engaged = False
        if engaged:
            _tag_dits(pipe, backend, auto_pick = auto_pick, native_kernel = native_kernel)
            if backend == "_native_cudnn" and target is not None and _is_cuda_nvidia(target):
                from .diffusion_flux3_attn import install as install_flux3_strided
                from .diffusion_qwenimage21_attn import install as install_q21_strided

                install_flux3_strided(pipe, backend, target, logger)
                install_q21_strided(pipe, backend, target, logger)
            if backend == "flash" and target is not None and _is_cuda_rocm(target):
                _track_rocm_flash_calls(pipe)
            else:
                _untrack_rocm_flash_calls(pipe)
            # set_attention_backend also pins process-wide: reset the global or a later component inherits this kernel.
            _reset_global_backend_to_native(logger)
            if logger is not None:
                logger.info("diffusion.attention: backend=%s", backend)
            return backend
    # No backend requested or all failed: pin native so a stale process-wide backend cannot leak in.
    _tag_dits(pipe, None)
    _untrack_rocm_flash_calls(pipe)
    _restore_native_backend(setters[0], logger)
    # Native defers to torch SDPA per call: MATH without a fused kernel; the flags lie (#8225).
    if target is not None:
        _configure_native_attention(pipe, target, logger)
    return None


# Read by graph_eligible: Sage under a replayed graph renders noise.
ATTENTION_BACKEND_ATTR = "_unsloth_attention_backend"
# auto's cuDNN pick, not explicit: diffusion_krea2_prefix_kv may swap it for flash on mask-free calls
ATTENTION_AUTO_PICK_ATTR = "_unsloth_attention_auto_pick"
# native SDPA dispatches this kernel at every head dim: strided processors may skip the sdpa_kernel wrapper
NATIVE_KERNEL_ATTR = "_unsloth_attention_native_kernel"


def _tag_dits(
    pipe: Any,
    backend: Optional[str],
    auto_pick: bool = False,
    native_kernel: bool = False,
) -> None:
    for dit in _attention_dits(pipe):
        try:
            setattr(dit, ATTENTION_BACKEND_ATTR, backend)
            setattr(dit, ATTENTION_AUTO_PICK_ATTR, bool(auto_pick and backend is not None))
            setattr(dit, NATIVE_KERNEL_ATTR, bool(native_kernel and backend is not None))
        except Exception:  # noqa: BLE001
            pass
        _refresh_native_kernel(dit, bool(native_kernel and backend is not None))


def _refresh_native_kernel(dit: Any, native_kernel: bool) -> None:
    """Strided processors copy the tag, so a later pick must reach them too."""
    modules = getattr(dit, "modules", None)
    if not callable(modules):
        return
    try:
        for m in modules():
            proc = getattr(m, "processor", None)
            if proc is not None and hasattr(type(proc), "_unsloth_native_kernel"):
                proc._unsloth_native_kernel = native_kernel
    except Exception:  # noqa: BLE001
        pass


def _active_attention_backend() -> Optional[str]:
    try:
        from diffusers.models.attention_dispatch import _AttentionBackendRegistry

        # get_active_backend() returns (AttentionBackendName, fn) or None
        active = _AttentionBackendRegistry.get_active_backend()
        if active is None:
            return None
        name = active[0] if isinstance(active, tuple) else active
        return getattr(name, "value", str(name))
    except Exception:  # noqa: BLE001
        return None


def _reset_global_backend_to_native(logger: Any) -> None:
    if _active_attention_backend() == ATTN_NATIVE:
        return
    try:
        from diffusers.models.attention_dispatch import (
            AttentionBackendName,
            _AttentionBackendRegistry,
        )
        _AttentionBackendRegistry.set_active_backend(AttentionBackendName.NATIVE)
    except Exception:  # noqa: BLE001 - best-effort; leave the global as-is on any change
        pass


def _restore_native_backend(set_backend_fn: Any, logger: Any) -> None:
    if _active_attention_backend() == ATTN_NATIVE:
        return
    try:
        set_backend_fn(ATTN_NATIVE)
    except Exception as exc:  # noqa: BLE001 - best-effort restore
        _warn(logger, ATTN_NATIVE, exc)


def _warn(logger: Any, what: str, exc: Exception) -> None:
    if logger is not None:
        logger.warning("diffusion.attention: %s unavailable (%s); using default", what, exc)


# Trims padding for fused SDPA; lossless, not bit-identical; varying length needs dynamic=None.
_HUNYUAN15_TRANSFORMER_CLS = "HunyuanVideo15Transformer3DModel"
_HUNYUAN15_PROCESSOR_CLS = "HunyuanVideo15AttnProcessor2_0"
_NULL_ATTN_FLAG = "_unsloth_null_attn_mask"

_NULL_PROCESSOR_CACHE: dict = {}


def _set_hunyuan_null_mask(module: Any, enabled: bool) -> None:
    """The flag is valid only for the forward whose pre-hook removed the padding."""
    for blk in getattr(module, "transformer_blocks", []):
        attn = getattr(blk, "attn", None)
        if attn is not None:
            setattr(attn, _NULL_ATTN_FLAG, enabled)


def _hunyuan_null_mask_state(module: Any) -> bool:
    for blk in getattr(module, "transformer_blocks", []):
        attn = getattr(blk, "attn", None)
        if attn is not None:
            return bool(getattr(attn, _NULL_ATTN_FLAG, False))
    return False


def _null_mask_processor_cls():
    cached = _NULL_PROCESSOR_CACHE.get("cls")
    if cached is not None:
        return cached

    import torch

    # read at call time so the INT8 dispatch route sees these calls too
    from diffusers.models import attention_dispatch
    from diffusers.models.transformers.transformer_hunyuan_video15 import (
        HunyuanVideo15AttnProcessor2_0,
    )

    class _HunyuanNullMaskProcessor(HunyuanVideo15AttnProcessor2_0):
        def __call__(
            self,
            attn,
            hidden_states,
            encoder_hidden_states = None,
            attention_mask = None,
            image_rotary_emb = None,
        ):
            # Fast path only if the pre-hook removed all padding; a constant bool so torch.compile folds it.
            if not getattr(attn, _NULL_ATTN_FLAG, False):
                return super().__call__(
                    attn,
                    hidden_states,
                    encoder_hidden_states = encoder_hidden_states,
                    attention_mask = attention_mask,
                    image_rotary_emb = image_rotary_emb,
                )

            # Null path = the stock body with the mask block removed and attn_mask=None.
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)

            query = query.unflatten(2, (attn.heads, -1))
            key = key.unflatten(2, (attn.heads, -1))
            value = value.unflatten(2, (attn.heads, -1))

            query = attn.norm_q(query)
            key = attn.norm_k(key)

            if image_rotary_emb is not None:
                from diffusers.models.embeddings import apply_rotary_emb
                query = apply_rotary_emb(query, image_rotary_emb, sequence_dim = 1)
                key = apply_rotary_emb(key, image_rotary_emb, sequence_dim = 1)

            if encoder_hidden_states is not None:
                encoder_query = attn.add_q_proj(encoder_hidden_states)
                encoder_key = attn.add_k_proj(encoder_hidden_states)
                encoder_value = attn.add_v_proj(encoder_hidden_states)

                encoder_query = encoder_query.unflatten(2, (attn.heads, -1))
                encoder_key = encoder_key.unflatten(2, (attn.heads, -1))
                encoder_value = encoder_value.unflatten(2, (attn.heads, -1))

                if attn.norm_added_q is not None:
                    encoder_query = attn.norm_added_q(encoder_query)
                if attn.norm_added_k is not None:
                    encoder_key = attn.norm_added_k(encoder_key)

                query = torch.cat([query, encoder_query], dim = 1)
                key = torch.cat([key, encoder_key], dim = 1)
                value = torch.cat([value, encoder_value], dim = 1)

            hidden_states = attention_dispatch.dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask = None,
                dropout_p = 0.0,
                is_causal = False,
                backend = self._attention_backend,
                parallel_config = self._parallel_config,
            )

            hidden_states = hidden_states.flatten(2, 3)
            hidden_states = hidden_states.to(query.dtype)

            if encoder_hidden_states is not None:
                enc_len = encoder_hidden_states.shape[1]
                hidden_states, encoder_hidden_states = (
                    hidden_states[:, :-enc_len],
                    hidden_states[:, -enc_len:],
                )
                if getattr(attn, "to_out", None) is not None:
                    hidden_states = attn.to_out[0](hidden_states)
                    hidden_states = attn.to_out[1](hidden_states)
                if getattr(attn, "to_add_out", None) is not None:
                    encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

            return hidden_states, encoder_hidden_states

    _NULL_PROCESSOR_CACHE["cls"] = _HunyuanNullMaskProcessor
    return _HunyuanNullMaskProcessor


def _trim_stream(states, mask):
    """Drops globally padded columns; all_valid means no mask is needed."""
    if states is None or mask is None or mask.dim() != 2:
        return states, mask, True
    mb = mask.bool()
    keep = mb.any(dim = 0)
    if not bool(keep.all()):
        states = states[:, keep]
        mask = mask[:, keep]
        mb = mb[:, keep]
    # Vacuously True for a 0-length stream, e.g. the unused byt5 stream in t2v.
    all_valid = bool(mb.all().item())
    return states, mask, all_valid


_TRIM_MEMO_ATTR = "_unsloth_trim_memo"


def _trim_plan(module: Any, kwargs: dict) -> dict:
    """Reused across steps; keyed on tensor identity and versions, so in-place edits replan."""
    import torch

    names = ("image_embeds", "encoder_attention_mask", "encoder_attention_mask_2")
    srcs = tuple(kwargs.get(n) for n in names)
    # Inference tensors have no version counter: keyed on identity alone.
    versions = tuple(
        ("inference" if t.is_inference() else t._version) if torch.is_tensor(t) else None
        for t in srcs
    )
    memo = module.__dict__.setdefault(_TRIM_MEMO_ATTR, [])
    for held, held_versions, plan in memo:
        if held_versions == versions and all(a is b for a, b in zip(held, srcs)):
            return plan
    image = srcs[0]
    plan = {
        "t2v": bool(image is not None and image.numel() > 0 and bool(torch.all(image == 0).item()))
    }
    for name, mask in zip(names[1:], srcs[1:]):
        if mask is None or not torch.is_tensor(mask) or mask.dim() != 2:
            plan[name] = (None, True)
            continue
        mb = mask.bool()
        keep = mb.any(dim = 0)
        index = None
        if not bool(keep.all()):
            index = keep.nonzero().squeeze(1)
            mb = mb.index_select(1, index)
        # vacuously True for a 0-length stream (byt5 in t2v)
        plan[name] = (index, bool(mb.all().item()))
    memo.insert(0, (srcs, versions, plan))
    del memo[4:]  # the CFG branches of one render
    return plan


def _apply_trim(states: Any, mask: Any, decided: tuple) -> tuple:
    if states is None or mask is None or mask.dim() != 2:
        return states, mask, True
    index, all_valid = decided
    if index is not None:
        states = states.index_select(1, index)
        mask = mask.index_select(1, index)
    return states, mask, all_valid


def _hunyuan_trim_pre_hook(module, args, kwargs):
    """Call the module, never module.forward, which skips this hook."""
    import torch

    original = dict(kwargs)
    try:
        null_ok = True

        plan = _trim_plan(module, kwargs)
        image = kwargs.get("image_embeds")
        if plan["t2v"]:
            # is_t2v stays True in forward: all() of an empty tensor is True.
            kwargs["image_embeds"] = image[:, :0]

        for skey, mkey, required in (
            ("encoder_hidden_states", "encoder_attention_mask", True),
            ("encoder_hidden_states_2", "encoder_attention_mask_2", False),
        ):
            # Only keyword streams: a positional encoder_hidden_states would collide.
            if skey not in kwargs:
                null_ok = null_ok and not required
                continue
            states, mask, all_valid = _apply_trim(kwargs.get(skey), kwargs.get(mkey), plan[mkey])
            kwargs[skey] = states
            kwargs[mkey] = mask
            null_ok = null_ok and all_valid

        # The TokenRefiner pooling divides by the mask sum: never pass a 0-length sequence.
        primary = kwargs.get("encoder_hidden_states")
        if primary is not None and primary.dim() == 3 and primary.shape[1] == 0:
            kwargs.clear()
            kwargs.update(original)
            null_ok = False

        _set_hunyuan_null_mask(module, null_ok)
        return args, kwargs
    except Exception:  # noqa: BLE001 - optimisation only; never break the forward
        kwargs.clear()
        kwargs.update(original)
        _set_hunyuan_null_mask(module, False)
        return args, kwargs


def _hunyuan_trim_post_hook(module, _args, output):
    """Runs after every forward, including ones that raise, so the flag cannot latch on."""
    _set_hunyuan_null_mask(module, False)
    return output


def hunyuan_branch_null_mask(kwargs: dict) -> bool:
    """Expects kwargs _hunyuan_trim_pre_hook already trimmed; False (the stock masked path) when unsure."""
    import torch
    try:
        primary = kwargs.get("encoder_hidden_states")
        if not torch.is_tensor(primary) or (primary.dim() == 3 and primary.shape[1] == 0):
            return False
        for skey, mkey in (
            ("encoder_hidden_states", "encoder_attention_mask"),
            ("encoder_hidden_states_2", "encoder_attention_mask_2"),
        ):
            mask = kwargs.get(mkey)
            if (
                skey in kwargs
                and torch.is_tensor(mask)
                and mask.dim() == 2
                and not bool(mask.bool().all())
            ):
                return False
        image = kwargs.get("image_embeds")
        # an untrimmed t2v image stream is all padding (the forward masks it out)
        return not (torch.is_tensor(image) and image.numel() > 0 and bool(torch.all(image == 0)))
    except Exception:  # noqa: BLE001 - unreadable inputs: keep the mask
        return False


def _install_null_processors(dit: Any, logger: Any) -> bool:
    try:
        cls = _null_mask_processor_cls()
    except Exception as exc:  # noqa: BLE001 - diffusers moved / unavailable -> skip
        _warn(logger, "hunyuan_attn_trim", exc)
        return False
    installed = 0
    for blk in getattr(dit, "transformer_blocks", []):
        attn = getattr(blk, "attn", None)
        proc = getattr(attn, "processor", None) if attn is not None else None
        if proc is None:
            continue
        if isinstance(proc, cls):
            installed += 1
            continue
        if type(proc).__name__ != _HUNYUAN15_PROCESSOR_CLS:
            continue
        new = cls()
        new._attention_backend = getattr(proc, "_attention_backend", None)
        new._parallel_config = getattr(proc, "_parallel_config", None)
        try:
            attn.set_processor(new)
        except Exception:  # noqa: BLE001 - fall back to direct assignment
            attn.processor = new
        installed += 1
    return installed > 0


def install_hunyuan_attention_trim(
    pipe: Any,
    family: Any,
    *,
    logger: Any = None,
) -> bool:
    """HunyuanVideo-1.5 only; call before apply_attention_backend, and not under static-shape compile."""
    if getattr(family, "transformer_class", None) != _HUNYUAN15_TRANSFORMER_CLS:
        return False
    engaged = False
    for dit in _attention_dits(pipe):
        if type(dit).__name__ != _HUNYUAN15_TRANSFORMER_CLS:
            continue
        if not _install_null_processors(dit, logger):
            continue
        _set_hunyuan_null_mask(dit, False)
        # The flag picks the attention branch inside the forward, so a CUDA graph must key on it.
        dit._unsloth_graph_key_extra = functools.partial(_hunyuan_null_mask_state, dit)
        if getattr(dit, "_unsloth_trim_hook", None) is None:
            pre_handle = None
            try:
                pre_handle = dit.register_forward_pre_hook(_hunyuan_trim_pre_hook, with_kwargs = True)
                # always_call: never leave the null-mask flag latched after a raise.
                post_handle = dit.register_forward_hook(_hunyuan_trim_post_hook, always_call = True)
                dit._unsloth_trim_hook = (pre_handle, post_handle)
            except Exception as exc:  # noqa: BLE001 - optimisation only
                if pre_handle is not None:
                    pre_handle.remove()
                _set_hunyuan_null_mask(dit, False)
                _warn(logger, "hunyuan_attn_trim", exc)
                continue
        engaged = True
    if engaged and logger is not None:
        logger.info("diffusion.attention: hunyuan padded-text trim engaged")
    return engaged


# declared checkpoint attention -> Studio backend of the same arithmetic (still probe-gated)
CHECKPOINT_ATTENTION_BACKENDS = {"int8": "sage"}


def checkpoint_attention_backend(declared: Any) -> Optional[str]:
    if not isinstance(declared, str):
        return None
    return CHECKPOINT_ATTENTION_BACKENDS.get(declared.strip().lower())
