# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Lets AOTAutogradCache store denoiser graphs with an sdpa_kernel block (FLUX.1, Z-Image, Qwen-
Image), whose Dynamo-baked calls are not on AOTAutogradCache's allowlist; the SDPA backend
priority order is keyed into the cache. UNSLOTH_DIFFUSION_SDPA_AOT_CACHE=0 disables it."""

from __future__ import annotations

import hashlib
import os
import threading
from typing import Any

from . import diffusion_compile_config as compile_config

_ENV = "UNSLOTH_DIFFUSION_SDPA_AOT_CACHE"
_INDUCTOR_MODULE = "torch._inductor.config"
_KNOB = "unsafe_marked_cacheable_functions"
# The names check_node_safe builds: f"{target.__module__}.{target.__name__}".
SDPA_HELPERS = ("torch.nn.attention._backend_from_string", "torch.nn.attention._sdpa_kernel")


def enabled() -> bool:
    raw = (os.environ.get(_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _cache_key_value(torch: Any) -> str:
    try:
        priority = tuple(int(b) for b in torch._C._get_sdp_priority_order())
    except Exception:  # noqa: BLE001 - no priority API on this build: key on the version alone
        priority = None
    return f"{torch.__version__}|sdp_priority={priority}"


def install(logger: Any = None) -> bool:
    """Mark the two SDPA helpers cacheable (idempotent, process-wide). False when disabled or unsupported."""
    if not enabled():
        return False
    try:
        import torch
        import torch.nn.attention as attention

        if not all(
            callable(getattr(attention, name.rsplit(".", 1)[1], None)) for name in SDPA_HELPERS
        ):
            return False
        # Both the recorded knob (re-applied on render threads) and this thread's live value.
        recorded = compile_config.get_knob(_INDUCTOR_MODULE, _KNOB)
        live = getattr(getattr(torch._inductor, "config", None), _KNOB, None)
        if not isinstance(recorded, dict) or not isinstance(live, dict):
            return False
        value = _cache_key_value(torch)
        if all(recorded.get(n) == value and live.get(n) == value for n in SDPA_HELPERS):
            return True
        merged = {**recorded, **live}
        merged.update({name: value for name in SDPA_HELPERS})
        if not compile_config.set_knob(_INDUCTOR_MODULE, _KNOB, merged):
            return False
        if logger is not None:
            logger.info(
                "diffusion.aot_cache: sdpa_kernel graphs are AOTAutograd-cacheable (%s)", value
            )
        return True
    except Exception as exc:  # noqa: BLE001 - optimisation only
        if logger is not None:
            logger.debug("diffusion.aot_cache: not installed (%s: %s)", type(exc).__name__, exc)
        return False


# libdevice pin: under emulate_precision_casts torch switches Triton to the CUDA toolkit libdevice only inside the
# first kernel compile, but FX cache entries are keyed on its hash (extern_libs_key) and looked up before that, so
# every restart silently missed (Wan2.2-TI2V-5B, torch 2.14.1). Pinning up front with torch's own resolver sets the
# same knob a compile would. UNSLOTH_DIFFUSION_PIN_LIBDEVICE=0 disables it.
_LIBDEVICE_ENV = "UNSLOTH_DIFFUSION_PIN_LIBDEVICE"


def pin_libdevice_enabled() -> bool:
    raw = (os.environ.get(_LIBDEVICE_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def pin_triton_libdevice(logger: Any = None) -> Any:
    """Resolve libdevice now as torch would at first compile; returns the path or None. Never raises.
    Call after emulate_precision_casts is set: that is when torch 2.13+ switches."""
    if not pin_libdevice_enabled():
        return None
    try:
        import warnings

        import torch

        if getattr(torch.version, "cuda", None) is None:
            return None
        # Probe capability, not version; import it since the submodule is not an attribute until imported.
        try:
            import importlib
            utils_triton = importlib.import_module("torch.utils._triton")
        except Exception:  # noqa: BLE001 - no such module on this build
            return None
        if not callable(getattr(utils_triton, "_extern_libs_key", None)):
            return None
        from torch._inductor.runtime import compile_tasks

        # The GATED resolver, never ``_set_triton_libdevice_path_impl``: on torch 2.12 the impl
        # would pick a libdevice file torch itself never selects.
        resolve = getattr(compile_tasks, "_set_triton_libdevice_path", None)
        if not callable(resolve):
            return None
        from triton import knobs

        before = knobs.nvidia.libdevice_path
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resolve()
        after = knobs.nvidia.libdevice_path
        if logger is not None and after != before:
            logger.info(
                "diffusion.aot_cache: Triton libdevice pinned before the first compile (%s)", after
            )
        return after
    except Exception as exc:  # noqa: BLE001 - optimisation only
        if logger is not None:
            logger.debug(
                "diffusion.aot_cache: libdevice not pinned (%s: %s)", type(exc).__name__, exc
            )
        return None


# Compile workers save ``.best_config`` under torch's default ``cache_key_tag``; this process carries Unsloth's tags,
# so every returning start missed and re-benchmarked its reductions (SDXL L4: ~40 kernels, 9.5 s). The kernel source
# hash is already in the key. UNSLOTH_DIFFUSION_AUTOTUNE_KEY_PIN=0 disables it.
_AUTOTUNE_KEY_ENV = "UNSLOTH_DIFFUSION_AUTOTUNE_KEY_PIN"
_TORCH_TAG_ENV = "TORCH_COMPILE_CACHE_KEY_TAG"
_AUTOTUNE_KEY_LOCK = threading.Lock()


def autotune_key_pin_enabled() -> bool:
    raw = (os.environ.get(_AUTOTUNE_KEY_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def worker_cache_key_tag() -> str:
    """A fresh compile worker's ``cache_key_tag``: torch's env default."""
    return os.environ.get(_TORCH_TAG_ENV, "")


def _autotune_key(filename: str, tag: str) -> str:
    """torch's ``AutotuneCache._prepare_key`` formula."""
    return hashlib.sha256(f"{os.path.basename(filename)}:{tag}".encode("utf-8")).hexdigest()


def _workers_get_parent_tag() -> bool:
    """True when torch passes its ``cache_key_tag`` to the workers (none up to 2.14): pinning would split them."""
    try:
        import importlib.util
        for name in (
            "torch._inductor.async_compile",
            "torch._inductor.runtime.compile_tasks",
            "torch._inductor.compile_worker.subproc_pool",
        ):
            spec = importlib.util.find_spec(name)
            origin = getattr(spec, "origin", None) if spec is not None else None
            if origin and os.path.isfile(origin):
                with open(origin, encoding = "utf-8") as fh:
                    if "cache_key_tag" in fh.read():
                        return True
    except Exception:  # noqa: BLE001
        return False
    return False


def pin_autotune_key(logger: Any = None) -> bool:
    """Key this process's autotune lookups as the workers key their saves (idempotent, process-wide). Never raises."""
    if not autotune_key_pin_enabled():
        return False
    try:
        import torch.compiler.config as cconfig
        from torch._inductor.runtime import autotune_cache

        cls = getattr(autotune_cache, "AutotuneCache", None)
        raw = getattr(cls, "__dict__", {}).get("_prepare_key")
        if not isinstance(raw, staticmethod):
            return False
        with _AUTOTUNE_KEY_LOCK:
            if getattr(raw.__func__, "_unsloth_worker_tag", False):
                return True
            stock = raw.__func__
            tag = getattr(cconfig, "cache_key_tag", None)
            probe = os.path.join("probe", "cunslothprobe.py")
            if not isinstance(tag, str) or stock(probe) != _autotune_key(probe, tag):
                return False
            if _workers_get_parent_tag():
                return False

            def _prepare_key(filename: str) -> str:
                return _autotune_key(filename, worker_cache_key_tag())

            _prepare_key._unsloth_worker_tag = True
            _prepare_key.__wrapped__ = stock
            cls._prepare_key = staticmethod(_prepare_key)
        if logger is not None:
            logger.info(
                "diffusion.aot_cache: autotune results keyed as the compile workers key them "
                "(tag %r, this process %r)",
                worker_cache_key_tag(),
                tag,
            )
        return True
    except Exception as exc:  # noqa: BLE001 - optimisation only
        if logger is not None:
            logger.debug(
                "diffusion.aot_cache: autotune key not pinned (%s: %s)", type(exc).__name__, exc
            )
        return False


# A kernel the FX graph cache stores (static launcher) is a pickled CachingAutotuner holding two absolute paths of the
# process that compiled it: its kernel file and its AutotuneCache's .best_config. A bundle loaded under another
# TORCHINDUCTOR_CACHE_DIR (moved or portable install, changed Studio home) then looks for tuned configs under the old
# dir, re-benchmarks, and writes there, raising when that dir cannot be created. Both files sit at
# cache_dir()/<subdir>/<name>, so unpickling rebases them on this process's cache dir. Skipped once torch does it
# itself (pytorch/pytorch#208677). UNSLOTH_DIFFUSION_AUTOTUNE_RELOCATE=0 disables it.
_RELOCATE_ENV = "UNSLOTH_DIFFUSION_AUTOTUNE_RELOCATE"
_RELOCATE_LOCK = threading.Lock()
_RELOCATED: dict[Any, Any] = {}


def autotune_relocate_enabled() -> bool:
    raw = (os.environ.get(_RELOCATE_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _rebase(path: Any) -> Any:
    """The same <subdir>/<name> under this process's inductor cache dir."""
    if not isinstance(path, str) or not path:
        return path
    parts = os.path.normpath(path).split(os.sep)
    if len(parts) < 3:
        return path
    from torch._inductor.runtime.runtime_utils import cache_dir

    return os.path.join(cache_dir(), *parts[-2:])


def _rebase_autotune_cache(cache: Any) -> None:
    local = getattr(cache, "local_cache", None)
    if isinstance(local, tuple) and len(local) == 2:
        cache.local_cache = (local[0], _rebase(local[1]))


def _rebase_autotuner(tuner: Any) -> None:
    filename = getattr(tuner, "filename", None)
    if filename is not None:
        tuner.filename = _rebase(filename)


def _torch_relocates(autotune_cache: Any) -> bool:
    """Whether this torch already rebases unpickled paths: the upstream helper, or its behaviour."""
    try:
        from torch._inductor.runtime import cache_dir_utils
        if callable(getattr(cache_dir_utils, "relocate_to_cache_dir", None)):
            return True
    except Exception:  # noqa: BLE001
        pass
    cls = autotune_cache.AutotuneCache
    fake = os.path.join(os.path.abspath(os.sep), "unsloth-relocate-probe", "ab", "c.best_config")
    probe = object.__new__(cls)
    cls.__setstate__(probe, {"configs_hash": "", "local_cache": (None, fake), "remote_cache": None})
    return probe.local_cache[1] != fake


def _wrap_setstate(cls: Any, rebase: Any) -> bool:
    stock = cls.__dict__.get("__setstate__")
    if not callable(stock):
        return False

    def __setstate__(self: Any, state: dict[str, Any]) -> None:
        stock(self, state)
        try:
            rebase(self)
        except Exception:  # noqa: BLE001 - keep the pickled path, as stock torch does
            pass

    __setstate__._unsloth_relocate = True  # type: ignore[attr-defined]
    __setstate__.__wrapped__ = stock  # type: ignore[attr-defined]
    cls.__setstate__ = __setstate__
    _RELOCATED[cls] = stock
    return True


def relocate_pickled_autotune_paths(logger: Any = None) -> bool:
    """Rebase unpickled kernel and .best_config paths on this process's cache dir (idempotent, process-wide).
    True when active. Never raises."""
    if not autotune_relocate_enabled():
        return False
    try:
        from torch._inductor.runtime import autotune_cache

        with _RELOCATE_LOCK:
            if autotune_cache.AutotuneCache in _RELOCATED:
                return True
            if _torch_relocates(autotune_cache):
                return False
            if not _wrap_setstate(autotune_cache.AutotuneCache, _rebase_autotune_cache):
                return False
            try:
                from torch._inductor.runtime import triton_heuristics
            except Exception:  # noqa: BLE001 - no triton: no CachingAutotuner to restore
                triton_heuristics = None
            tuner_cls = getattr(triton_heuristics, "CachingAutotuner", None)
            if tuner_cls is not None:
                _wrap_setstate(tuner_cls, _rebase_autotuner)
        if logger is not None:
            logger.info(
                "diffusion.aot_cache: restored kernels read their tuned configs under this cache dir"
            )
        return True
    except Exception as exc:  # noqa: BLE001 - optimisation only
        if logger is not None:
            logger.debug(
                "diffusion.aot_cache: autotune paths not relocated (%s: %s)",
                type(exc).__name__,
                exc,
            )
        return False


def _uninstall_relocation() -> None:
    with _RELOCATE_LOCK:
        for cls, stock in list(_RELOCATED.items()):
            cls.__setstate__ = stock
        _RELOCATED.clear()
