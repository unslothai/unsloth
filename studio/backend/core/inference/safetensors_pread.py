# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""pread instead of mmap for some Windows and integrated-GPU loads; UNSLOTH_SAFETENSORS_PREAD=auto|pread|mmap"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import struct
import sys
import threading
from typing import Any, Iterable, Iterator, Optional

from .diffusion_load_stop import raise_if_load_stopped

PREAD_ENV = "UNSLOTH_SAFETENSORS_PREAD"
MEMINFO = "/proc/meminfo"
FADVISE_ENV = "UNSLOTH_SAFETENSORS_FADVISE"
GiB = 1 << 30
# ROCm iGPU: pread if the load would leave available memory below the larger of these two.
PRESSURE_FLOOR_BYTES = 16 * GiB
PRESSURE_FRACTION = 0.25

_lock = threading.Lock()
_depth = 0
_original: Any = None
_diffusers_original: dict[Any, Any] = {}
_DIFFUSERS_LOADERS = ("diffusers.models.model_loading_utils", "diffusers.models.modeling_utils")
# Per load thread: (target dtype or None for fp32-only, kept dirs, every shard, diffusers too[, gate])
_local = threading.local()
fadvise_calls = 0
last_reader_decision: Optional[dict[str, Any]] = None


def _active_rules() -> tuple[tuple[Any, ...], ...]:
    return getattr(_local, "rules", ())


@contextlib.contextmanager
def folders_stay_mapped(names: Iterable[str]) -> Iterator[None]:
    """Shards in these folders stay memory-mapped in this thread's load, for weights that stay in their file."""
    previous = getattr(_local, "mapped", frozenset())
    _local.mapped = previous | frozenset(names)
    try:
        yield
    finally:
        _local.mapped = previous


def reader_mode() -> str:
    value = (os.environ.get(PREAD_ENV) or "").strip().lower()
    if value in ("0", "off", "false", "no", "mmap"):
        return "mmap"
    if value in ("1", "on", "true", "yes", "pread"):
        return "pread"
    return "auto"


def shared_memory_backend() -> dict[str, str]:
    """DGX Spark (Linux): a copy from a freshly mapped file runs at 0.12 GB/s; pread reads at 3.9. Slower on Windows."""
    from .host_pinning import cuda_is_integrated

    if reader_mode() == "mmap" or sys.platform != "linux" or not cuda_is_integrated():
        return {}
    from safetensors import safe_open

    return {"backend": "pread"} if _supports_backend(safe_open) else {}


def pread_wanted(integrated_cuda: bool = False) -> bool:
    mode = reader_mode()
    if mode != "auto":
        return mode == "pread"
    return sys.platform == "win32" or bool(integrated_cuda)


def host_memory() -> Optional[tuple[int, int]]:
    memory = _system_memory()
    if memory is None:
        return None
    available, total = memory
    try:
        from .diffusion_memory import _cgroup_available_memory_mib, _cgroup_memory_limit_mib
        headroom_mib = _cgroup_available_memory_mib()
        limit_mib = _cgroup_memory_limit_mib()
    except Exception:
        return available, total
    if headroom_mib is not None:
        available = min(available, int(headroom_mib) * 1024 * 1024)
    if limit_mib is not None:
        total = min(total, int(limit_mib) * 1024 * 1024)
    return available, total


def _system_memory() -> Optional[tuple[int, int]]:
    try:
        if sys.platform.startswith("linux"):
            fields = {}
            with open(MEMINFO, encoding = "ascii") as fh:
                for line in fh:
                    name, _, rest = line.partition(":")
                    if name in ("MemAvailable", "MemTotal"):
                        fields[name] = int(rest.split()[0]) * 1024
            if "MemAvailable" in fields and "MemTotal" in fields:
                return fields["MemAvailable"], fields["MemTotal"]
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.available), int(vm.total)
    except Exception:  # unknown: the caller keeps mmap
        return None


def checkpoint_bytes(shard: Any) -> int:
    """Sums .safetensors in the snapshot root or shard dir; variants count too, erring towards pread."""
    from pathlib import Path

    path = Path(shard)
    root = path.parent
    patterns = ["*.safetensors"]
    if any(
        (root.parent / index).exists() for index in ("model_index.json", "modular_model_index.json")
    ):
        root = root.parent
        patterns.append("*/*.safetensors")
    total = 0
    try:
        for f in (f for pattern in patterns for f in root.glob(pattern)):
            try:
                total += f.stat().st_size
            except OSError:
                pass
    except OSError:
        pass
    return total


def pressure_decision(
    load_bytes: int, memory: Optional[tuple[int, int]] = None
) -> tuple[bool, str]:
    memory = host_memory() if memory is None else memory
    if memory is None:
        return False, "host memory unreadable"
    available, total = memory
    from . import card_room_ahead

    available += card_room_ahead.held_bytes()  # taken early for this very load
    headroom = max(PRESSURE_FLOOR_BYTES, int(total * PRESSURE_FRACTION))
    left = available - int(load_bytes)
    numbers = f"available {available / GiB:.1f} GiB - load {load_bytes / GiB:.1f} GiB = {left / GiB:.1f} GiB"
    if left < headroom:
        return True, f"{numbers} < headroom {headroom / GiB:.1f} GiB"
    return False, f"{numbers} >= headroom {headroom / GiB:.1f} GiB"


def _own_memory_decision(load_bytes: int) -> Optional[tuple[bool, str]]:
    from utils.hardware import rocm_windows_apu_own_free_bytes

    own = rocm_windows_apu_own_free_bytes()
    if own is None or load_bytes > own:
        return None
    return (
        False,
        f"load {load_bytes / GiB:.1f} GiB <= {own / GiB:.1f} GiB free of the GPU's own memory",
    )


class _PressureGate:
    def __init__(self) -> None:
        self.pread: Optional[bool] = None

    def decide(self, shard: Any) -> bool:
        global last_reader_decision
        if self.pread is not None:
            return self.pread
        mode = reader_mode()
        if mode == "pread":
            use, reason = True, f"{PREAD_ENV}=pread"
        else:
            load_bytes = checkpoint_bytes(shard)
            use, reason = _own_memory_decision(load_bytes) or pressure_decision(load_bytes)
        self.pread = use
        reader = "pread" if use else "mmap"
        if not use and sys.platform == "win32":
            reason += "; Windows converting loads still read through pread"
        last_reader_decision = {"reader": reader, "reason": reason, "mode": mode}
        try:
            from loggers import get_logger
            get_logger(__name__).info(
                "safetensors reader: %s on a ROCm integrated GPU (%s)", reader, reason
            )
        except Exception:  # logging never fails a load
            pass
        return use


def _rule_reads_all(rule: tuple, path: Any) -> tuple[bool, bool]:
    """(every shard, diffusers too) for one rule; a pressure gate grants both only when it picks pread."""
    _, _, every, wide = rule[:4]
    gate = rule[4] if len(rule) > 4 else None
    if gate is not None and not (every and wide) and gate.decide(path):
        return True, True
    return bool(every), bool(wide)


def _drop_wanted(path: Any) -> bool:
    value = (os.environ.get(FADVISE_ENV) or "").strip().lower()
    if value in ("0", "off", "false", "no") or not hasattr(os, "posix_fadvise"):
        return False
    return any(len(r) > 4 and r[4] is not None and r[4].decide(path) for r in _active_rules())


def _supports_backend(safe_open: Any) -> bool:
    # safetensors < 0.8 has no backend keyword; wrappers drop __text_signature__, so read the innermost.
    fn = safe_open
    for _ in range(8):
        inner = getattr(fn, "__wrapped__", None)
        if inner is None:
            break
        fn = inner
    return "backend" in (getattr(fn, "__text_signature__", None) or "")


def pread_available() -> bool:
    if not pread_wanted():
        return False
    try:
        from safetensors import safe_open
        return _supports_backend(safe_open)
    except Exception:
        return False


def _backend_for(filename: Any, diffusers: bool = False) -> Optional[str]:
    """ "keep" marks a component the small-host route loads at its stored dtype."""
    from pathlib import Path

    from .diffusion_small_host import _safetensors_bytes_by_dtype

    path = Path(filename)
    rules = _active_rules()
    if path.parent.name in getattr(_local, "mapped", ()) or any(
        path.parent.name in rule[1] for rule in rules
    ):
        return "keep"
    if diffusers:
        return "pread" if any(all(_rule_reads_all(rule, path)) for rule in rules) else None
    stored = {k: v for k, v in _safetensors_bytes_by_dtype(path).items() if k != "kept"}
    if not stored:
        return None
    dominant = max(stored.items(), key = lambda kv: kv[1])[0]
    for rule in rules:
        to = rule[0]
        every, _ = _rule_reads_all(rule, path)
        if every:
            return "pread"
        if len(rule) > 4 and rule[4] is not None and sys.platform != "win32":
            # The ROCm gate picked mmap, which is final for this rule; Windows keeps its commit rule.
            continue
        if to is None and stored.get("float32", 0) * 2 > sum(stored.values()):
            return "pread"
        if to is not None and dominant in ("bfloat16", "float16", "float32") and dominant != to:
            return "pread"
    return None


def _core_pread_below(safe_open: Any) -> bool:
    # unsloth's Windows pread patch (transformers < 5.17) may sit underneath
    fn = safe_open
    for _ in range(8):
        if fn is None:
            return False
        if getattr(fn, "_unsloth_windows_pread", False):
            return True
        fn = getattr(fn, "__wrapped__", None)
    return False


def _with_pread(safe_open: Any) -> Any:
    @functools.wraps(safe_open)
    def pread_safe_open(filename: Any, *args: Any, **kwargs: Any) -> Any:
        # transformers 5.13 - 5.16 pass backend="mmap" explicitly.
        if not _active_rules():
            return safe_open(filename, *args, **kwargs)
        choice = _backend_for(filename)
        if choice == "pread" and kwargs.get("backend") in (None, "mmap"):
            kwargs["backend"] = "pread"
        elif choice == "keep" and kwargs.get("backend") == "pread":
            # transformers >= 5.17 asks for pread on Windows; the small-host route needs mmap
            kwargs["backend"] = "mmap"
        if choice != "pread" and _core_pread_below(safe_open):
            kwargs["_unsloth_keep_mmap"] = True
        return safe_open(filename, *args, **kwargs)

    return pread_safe_open


def _file_order(handle: Any) -> Any:
    return handle.offset_keys() if hasattr(handle, "offset_keys") else handle.keys()


def _stoppable_tensor(handle: Any, name: str) -> Any:
    raise_if_load_stopped()
    return handle.get_tensor(name)


def _diffusers_shard(tensors: dict, handle: Any) -> dict:
    # diffusers 0.44 reads the file's metadata off the state dict, also when the file has none.
    loader = sys.modules.get("diffusers.models.model_loading_utils")
    state_type = getattr(loader, "_TorchStateDict", None)
    if state_type is None:
        return tensors
    return state_type(tensors, metadata = handle.metadata() or {})


def _with_pread_state_dict(load_state_dict: Any) -> Any:
    import inspect

    try:
        signature: Any = inspect.signature(load_state_dict)
    except (TypeError, ValueError):
        signature = None

    def _plain_shard(checkpoint_file: Any, args: tuple, kwargs: dict) -> Optional[Any]:
        # only a plain .safetensors shard, mmap allowed, no DDUF (0.42 drops dduf_entries, so bind by name)
        if signature is None or not isinstance(checkpoint_file, (str, os.PathLike)):
            return None
        try:
            bound = signature.bind(checkpoint_file, *args, **kwargs)
        except TypeError:
            return None
        bound.apply_defaults()
        given = dict(bound.arguments)
        given.pop(next(iter(signature.parameters)), None)
        location = given.pop("map_location", "cpu")
        if (
            given.pop("disable_mmap", False)
            or given.pop("dduf_entries", None)
            or any(given.values())
        ):
            return None
        if not isinstance(location, str) or location == "meta":
            return None
        return location if str(checkpoint_file).endswith(".safetensors") else None

    @functools.wraps(load_state_dict)
    def pread_load_state_dict(checkpoint_file: Any, *args: Any, **kwargs: Any) -> Any:
        location = _plain_shard(checkpoint_file, args, kwargs) if _active_rules() else None
        if location is not None and _backend_for(checkpoint_file, diffusers = True) == "pread":
            try:
                from safetensors import safe_open
                if _drop_wanted(checkpoint_file):
                    return _read_dropping_pages(safe_open, str(checkpoint_file), location)
                with safe_open(
                    str(checkpoint_file), framework = "pt", device = location, backend = "pread"
                ) as handle:
                    get_all = getattr(handle, "get_tensors", None)
                    if callable(get_all) and location == "mps":
                        return _diffusers_shard(get_all(), handle)
                    tensors = {
                        name: _stoppable_tensor(handle, name) for name in _file_order(handle)
                    }
                    return _diffusers_shard(tensors, handle)
            except Exception:  # diffusers' own read raises its own error on a bad shard
                raise_if_load_stopped()
        return load_state_dict(checkpoint_file, *args, **kwargs)

    return pread_load_state_dict


def _tensor_spans(filename: Any) -> dict[str, tuple[int, int]]:
    from .diffusion_component_sizes import MAX_HEADER_BYTES

    with open(filename, "rb") as fh:
        (size,) = struct.unpack("<Q", fh.read(8))
        if size > MAX_HEADER_BYTES or 8 + size > os.fstat(fh.fileno()).st_size:
            raise ValueError(f"{filename}: safetensors header length {size} is out of range")
        header = json.loads(fh.read(size))
    base = 8 + size
    spans = {}
    for key, entry in header.items():
        if key == "__metadata__" or not isinstance(entry, dict):
            continue
        begin, end = entry["data_offsets"]
        spans[key] = (base + int(begin), int(end) - int(begin))
    return spans


def _read_dropping_pages(safe_open: Any, filename: str, location: str) -> dict[str, Any]:
    """Drops clean file pages so a cold load does not fill the GPU's shared pool."""
    global fadvise_calls
    fd = None
    try:
        spans = _tensor_spans(filename)
        fd = os.open(filename, os.O_RDONLY)
    except Exception:
        spans = {}
    out = {}
    try:
        with safe_open(filename, framework = "pt", device = location, backend = "pread") as handle:
            for name in handle.keys():
                out[name] = _stoppable_tensor(handle, name)
                span = spans.get(name)
                if fd is not None and span is not None and span[1] > 0:
                    try:
                        os.posix_fadvise(fd, span[0], span[1], os.POSIX_FADV_DONTNEED)
                        fadvise_calls += 1
                    except OSError:
                        pass
            return _diffusers_shard(out, handle)
    finally:
        if fd is not None:
            os.close(fd)


def _import_diffusers_loaders() -> None:
    """A scope entered before the diffusers loaders are imported reads its shards via mmap."""
    import importlib
    for name in _DIFFUSERS_LOADERS:
        try:
            importlib.import_module(name)
        except Exception:
            pass


def _install_diffusers() -> None:
    # caller holds _lock
    try:
        from safetensors import safe_open
        if not _supports_backend(safe_open):
            return
    except Exception:
        return
    ours = {id(wrapper): original for original, wrapper in _diffusers_original.values()}
    for name in _DIFFUSERS_LOADERS:
        module = sys.modules.get(name)
        current = getattr(module, "load_state_dict", None)
        if module is None or module in _diffusers_original or not callable(current):
            continue
        original = ours.get(id(current), current)
        wrapper = _with_pread_state_dict(original)
        _diffusers_original[module] = (original, wrapper)
        module.load_state_dict = wrapper


def _restore_diffusers() -> None:
    ours = {id(wrapper): original for original, wrapper in _diffusers_original.values()}
    for module in {*_diffusers_original, *map(sys.modules.get, _DIFFUSERS_LOADERS)}:
        current = getattr(module, "load_state_dict", None)
        if id(current) in ours:
            module.load_state_dict = ours[id(current)]
    _diffusers_original.clear()


@contextlib.contextmanager
def pread_safetensors(
    convert_to: Any = None,
    keep: Iterable[str] = (),
    every_shard: bool = False,
    integrated_cuda: bool = False,
    integrated_rocm: bool = False,
) -> Iterator[bool]:
    global _depth, _original
    installed = False
    previous_rules = None
    if pread_wanted(integrated_cuda) or (integrated_rocm and reader_mode() == "auto"):
        try:
            import transformers.modeling_utils as modeling_utils
            if integrated_cuda or integrated_rocm:
                _import_diffusers_loaders()
            with _lock:
                current = getattr(modeling_utils, "safe_open", None)
                if _depth:
                    installed = True
                elif current is not None and _supports_backend(current):
                    _original = current
                    modeling_utils.safe_open = _with_pread(current)
                    installed = True
                if installed:
                    _install_diffusers()
                    _depth += 1
        except Exception:  # the mmap backend still loads wherever commit allows
            installed = False
        if installed:
            to = None if convert_to is None else str(convert_to).replace("torch.", "")
            every = bool(every_shard or integrated_cuda)
            previous_rules = _active_rules()
            rule: tuple = (to, frozenset(keep), every, bool(integrated_cuda))
            if integrated_rocm and not integrated_cuda:
                rule += (_PressureGate(),)
            _local.rules = previous_rules + (rule,)
    try:
        yield installed
    finally:
        if installed:
            _local.rules = previous_rules
            with _lock:
                _depth -= 1
                if not _depth:
                    import transformers.modeling_utils as modeling_utils

                    if getattr(modeling_utils.safe_open, "__wrapped__", None) is _original:
                        modeling_utils.safe_open = _original
                    _original = None
                    _restore_diffusers()


def shared_memory_loads() -> Any:
    """DGX Spark copies a mapped file to the GPU at about 0.13 GB/s, so a whole run reads its shards first."""
    from .host_pinning import cuda_is_integrated
    return (
        pread_safetensors(integrated_cuda = True)
        if cuda_is_integrated()
        else contextlib.nullcontext()
    )
