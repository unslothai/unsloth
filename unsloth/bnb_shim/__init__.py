# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""4-bit and 8-bit LoRA without bitsandbytes: registers Unsloth's stand-in package (./bitsandbytes) under the
name `bitsandbytes` when the real one is not installed, or is installed but cannot load its native
library on a CUDA / ROCm GPU. A working bitsandbytes is never shadowed, except on Windows: there the stand-in
always serves (no GPU included) and an installed bitsandbytes is left alone and never imported, since Windows can
refuse its unsigned libraries and shows an error box for each try. Intel GPUs keep bitsandbytes on Windows too.

The stand-in is found by a meta path finder that also serves its distribution metadata, so
transformers', accelerate's and PEFT's availability and version checks pass and pre-quantized
bnb-4bit checkpoints load through their usual code paths. NF4 runs on Unsloth's Triton kernels.

UNSLOTH_BNB_SHIM: unset / "auto" as above, "0" never, "1" always (even over a working install).
UNSLOTH_BNB_SHIM_INT8: load_in_8bit on the stand-in; unset / "auto" on Windows, "0" never, "1" always.
UNSLOTH_BNB_SHIM_LIGHT=1: its kernels load without `import unsloth` (Studio's image processes).
UNSLOTH_BNB_SHIM_CACHE=0: probe an installed bitsandbytes every run instead of reusing an earlier run's
"cannot load" verdict for the same install, torch, driver and GPUs (UNSLOTH_BNB_SHIM_CACHE_DIR, default
~/.cache/unsloth/bnb_shim).
Stdlib only at import: unsloth/__init__.py installs this before transformers is imported.
"""

import contextlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import os
import sys

__all__ = [
    "SHIM_VERSION",
    "install",
    "int8_layers_enabled",
    "is_active",
    "is_shim",
    "refuse_int8",
    "vllm_blocked",
]

SHIM_VERSION = "0.49.2"
_ROOT = os.path.dirname(os.path.abspath(__file__))
_NAME = "bitsandbytes"
# unusable: the probe verdict for an installed bitsandbytes (None = not probed); probe: "import" or "disk".
_STATE = {"active": False, "reason": None, "unusable": None, "probe": None}


def _mode():
    value = os.environ.get("UNSLOTH_BNB_SHIM", "auto").strip().lower()
    if value in ("0", "false", "no", "off", "never"):
        return "off"
    if value in ("1", "true", "yes", "on", "force", "always"):
        return "force"
    return "auto"


def int8_layers_enabled():
    """The same rule as bitsandbytes/nn/modules.py, which cannot import this file."""
    value = os.environ.get("UNSLOTH_BNB_SHIM_INT8", "auto").strip().lower()
    if value in ("0", "false", "no", "off"):
        return False
    return value in ("1", "true", "yes", "on") or sys.platform == "win32"


def _windows_default():
    """Windows with a torch that is not Intel's. Reads metadata only: Studio asks before it may import torch."""
    if sys.platform != "win32":
        return False
    try:
        version = importlib.metadata.version("torch")
    except Exception:  # some builds of torch carry no metadata
        version = getattr(sys.modules.get("torch"), "__version__", None)
    return version is not None and "xpu" not in str(version).lower()


class _ShimDistribution(importlib.metadata.Distribution):
    _TEXT = {
        "METADATA": (
            "Metadata-Version: 2.1\n"
            f"Name: {_NAME}\n"
            f"Version: {SHIM_VERSION}\n"
            "Summary: Unsloth NF4 stand-in for bitsandbytes (Triton kernels, no native library)\n"
        ),
        "top_level.txt": f"{_NAME}\n",
        "INSTALLER": "unsloth\n",
    }

    def read_text(self, filename):
        return self._TEXT.get(filename)

    def locate_file(self, path):
        return os.path.join(_ROOT, str(path))


class _ShimFinder(importlib.abc.MetaPathFinder):
    _unsloth_bnb_shim = True

    def find_spec(
        self,
        fullname,
        path = None,
        target = None,
    ):
        if fullname != _NAME and not fullname.startswith(_NAME + "."):
            return None
        search = [_ROOT] if fullname == _NAME else path
        if not search:
            return None
        return importlib.machinery.PathFinder.find_spec(fullname, search)

    def find_distributions(self, context = importlib.metadata.DistributionFinder.Context()):
        name = getattr(context, "name", None)
        if name is None or name.lower().replace("-", "_").replace(".", "_") == _NAME:
            yield _ShimDistribution()


def is_shim(module = None):
    """True if `module` (default: the imported `bitsandbytes`) is the stand-in."""
    if module is None:
        module = sys.modules.get(_NAME)
        if module is None:
            return _STATE["active"]
    return bool(getattr(module, "__unsloth_shim__", False))


def is_active():
    return _STATE["active"]


def _purge():
    for name in [m for m in sys.modules if m == _NAME or m.startswith(_NAME + ".")]:
        sys.modules.pop(name, None)


def _has_gpu():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _is_rocm_torch(torch):
    # Inlined, not imported: tests load this file standalone. The +rocm version tag backs up a build that leaves
    # torch.version.hip unset.
    if getattr(torch.version, "hip", None):
        return True
    version = getattr(torch, "__version__", None)
    if type(version) is not str:
        version = getattr(getattr(torch, "version", None), "__version__", None)
    if type(version) is not str:
        version = str(version or "")
    return "rocm" in version.lower()


# Errors a later run may not repeat: never remembered as "unusable", in this process or on disk.
_TRANSIENT_ERRORS = (
    "out of memory",
    "cuda_error_out_of_memory",
    "busy or unavailable",
    "temporarily unavailable",
    "resource temporarily",
    "timed out",
    "interrupted",
    # Windows policy refusals (winerror.h); Smart App Control may allow the file on the next load.
    "winerror 577]",
    "winerror 1260]",
    "winerror 4551]",
    "winerror 4559]",
    "winerror 4581]",
)
_PROBE_CACHE_FORMAT = 2
# Environment that picks which native library bitsandbytes loads.
_PROBE_ENV = ("BNB_CUDA_VERSION", "BNB_ROCM_VERSION", "LD_LIBRARY_PATH", "CUDA_HOME", "ROCM_PATH")


def _transient(error):
    if isinstance(error, (MemoryError, TimeoutError, InterruptedError)):
        return True
    text = f"{type(error).__name__}: {error}".lower()
    return "outofmemory" in text or any(t in text for t in _TRANSIENT_ERRORS)


def _probe_cache_dir():
    """Directory of the cross-process probe cache, or None (UNSLOTH_BNB_SHIM_CACHE=0)."""
    if os.environ.get("UNSLOTH_BNB_SHIM_CACHE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    root = os.environ.get("UNSLOTH_BNB_SHIM_CACHE_DIR")
    if root:
        return root
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "unsloth", "bnb_shim")


def _mapped_libraries(prefix):
    try:
        with open("/proc/self/maps", encoding = "utf-8", errors = "replace") as handle:
            paths = {line.split()[-1] for line in handle if prefix in line and "/" in line}
    except OSError:
        return []
    return sorted(p for p in paths if os.path.basename(p).startswith(prefix))


def _driver_identity(rocm):
    """API version plus driver build, or None: an API version alone misses upgrades that keep it, so a stale
    verdict would outlive the fix. torch has no driver API."""
    import ctypes

    mode = ctypes.DEFAULT_MODE
    if rocm:
        if os.name == "nt":
            names = ("amdhip64.dll", "amdhip64_6.dll", "amdhip64_7.dll")
        else:
            # Only the runtime torch mapped (RTLD_NOLOAD): a soname lookup can load a second copy and abort (#21763).
            names = _mapped_libraries("libamdhip64.so")
            mode = getattr(os, "RTLD_NOLOAD", 4) | getattr(os, "RTLD_LAZY", 1)
        symbol, modules = (
            "hipDriverGetVersion",
            ("/sys/module/amdgpu/version", "/sys/module/amdgpu/srcversion"),
        )
    else:
        names = ("nvcuda.dll",) if os.name == "nt" else ("libcuda.so.1", "libcuda.so")
        symbol, modules = "cuDriverGetVersion", ("/proc/driver/nvidia/version",)
    api = build = None
    for name in names:
        try:
            library = ctypes.CDLL(name, mode = mode)
            version = ctypes.c_int(0)
            if getattr(library, symbol)(ctypes.byref(version)) != 0 or version.value <= 0:
                continue
            api = f"api{version.value}"
            if os.name == "nt":
                path = ctypes.create_unicode_buffer(32768)
                if ctypes.windll.kernel32.GetModuleFileNameW(
                    ctypes.c_void_p(library._handle), path, 32768
                ):
                    stat = os.stat(path.value)
                    build = f"{path.value}:{stat.st_size}:{stat.st_mtime_ns}"
            break
        except Exception:
            continue
    for module in modules if os.name != "nt" else ():
        try:
            with open(module, encoding = "utf-8", errors = "replace") as handle:
                build = handle.readline().strip() or None
        except OSError:
            continue
        if build:
            break
    return f"{api}|{build}" if api and build else None


def _probe_key(torch):
    """What the probe's verdict depends on, or None (probe, and cache nothing): the installed bitsandbytes
    (version, package directory, its files' mtimes), torch and its CUDA / HIP runtime, the driver, every
    visible GPU's capability, and the environment that picks the native library."""
    try:
        import importlib.util

        spec = importlib.util.find_spec(_NAME)
        locations = list(getattr(spec, "submodule_search_locations", None) or []) if spec else []
        if not locations:
            return None
        package = os.path.realpath(locations[0])
        files = {}
        with os.scandir(package) as entries:
            for entry in entries:
                # Not the directory's own mtime: __pycache__ appears in it on the first import of an install
                # without compiled bytecode (uv's default), which would change the key after the first probe.
                if entry.name != "__pycache__":
                    files[entry.name] = entry.stat().st_mtime_ns
        try:
            version = importlib.metadata.version(_NAME)
        except Exception:
            version = None
        # Without a driver identity a driver upgrade that fixes the native library would keep the old verdict.
        driver = _driver_identity(_is_rocm_torch(torch))
        if not driver:
            return None
        return {
            "format": _PROBE_CACHE_FORMAT,
            "bitsandbytes": version,
            "package": package,
            "files": sorted(files.items()),
            "python": sys.version,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            # torch.__version__ above carries the +rocm tag; the guarded-file lint keeps hip reads in _is_rocm_torch.
            "rocm": _is_rocm_torch(torch),
            "driver": driver,
            "capability": [
                list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())
            ],
            "env": [[name, os.environ.get(name)] for name in _PROBE_ENV],
        }
    except Exception:
        return None


def _probe_cache_path(key):
    import hashlib
    import json

    root = _probe_cache_dir()
    if root is None or key is None:
        return None
    digest = hashlib.sha256(json.dumps(key, sort_keys = True).encode()).hexdigest()[:24]
    return os.path.join(root, f"unusable-{digest}.json")


def _probe_cache_read(key):
    """True when an earlier process found this exact install unusable."""
    import json

    path = _probe_cache_path(key)
    if path is None:
        return False
    try:
        with open(path, encoding = "utf-8") as handle:
            entry = json.load(handle)
    except Exception:
        return False
    return entry.get("key") == json.loads(json.dumps(key)) and entry.get("unusable") is True


def _probe_cache_write(key):
    """Atomic: a reader sees the whole entry or none. Failures (read-only home, full disk) are ignored."""
    import json
    import tempfile

    path = _probe_cache_path(key)
    if path is None:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok = True)
        fd, tmp = tempfile.mkstemp(prefix = ".unusable-", suffix = ".tmp", dir = os.path.dirname(path))
        try:
            with os.fdopen(fd, "w", encoding = "utf-8") as handle:
                json.dump({"key": key, "unusable": True}, handle)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except Exception:
        pass


@contextlib.contextmanager
def _no_loader_box():
    if os.name != "nt":
        yield
        return
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32")
    before = kernel32.GetThreadErrorMode()
    # SEM_FAILCRITICALERRORS: a refused library opens no box that waits for a click.
    kernel32.SetThreadErrorMode(before | 1, None)
    try:
        yield
    finally:
        kernel32.SetThreadErrorMode(before, None)


def _probe_real(device_type):
    """(unusable, deterministic) for the installed bitsandbytes on this GPU."""
    try:
        with _no_loader_box():
            import bitsandbytes
    except Exception as error:
        return True, not _transient(error)
    try:
        from unsloth.bnb_availability import native_kernels_ready
    except Exception:
        return False, False
    if native_kernels_ready(bitsandbytes, device_type):
        return False, True
    # The import does not raise on 0.46+: the load error sits in the stub left as `lib`.
    lib = getattr(sys.modules.get(f"{_NAME}.cextension"), "lib", None)
    if lib is None:
        # 0.45 only logs it, so on Windows it may have been a refusal.
        return True, os.name != "nt"
    return True, not _transient(getattr(lib, "error_msg", ""))


def _real_unusable():
    """Installed bitsandbytes that cannot run on this machine's CUDA / ROCm GPU: the import raises,
    or its native library did not load (bitsandbytes >= 0.46 then imports with throwing stubs).

    Probed once per process. An "unusable" verdict is also kept on disk (UNSLOTH_BNB_SHIM_CACHE=0 off),
    keyed by everything it depends on (_probe_key), so later processes skip importing a broken
    bitsandbytes (about a second). "Usable" is not stored: that process imports bitsandbytes anyway.
    Out of memory and other transient errors are never remembered."""
    if _STATE.get("unusable") is not None:
        return _STATE["unusable"]
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        device_type = "hip" if _is_rocm_torch(torch) else "cuda"
    except Exception:
        return False
    try:
        # Pin BNB_ROCM_VERSION first (Windows ROCm wheels whose DLL suffix differs from
        # torch.version.hip), as _gpu_init does, or a working install would probe as broken.
        from unsloth.import_fixes import maybe_set_windows_rocm_bnb_version
        maybe_set_windows_rocm_bnb_version()
    except Exception:
        pass
    key = _probe_key(torch) if _probe_cache_dir() is not None else None
    if key is not None and _probe_cache_read(key):
        _STATE["unusable"] = True
        _STATE["probe"] = "disk"
        return True
    unusable, deterministic = _probe_real(device_type)
    if deterministic:
        _STATE["unusable"] = unusable
        _STATE["probe"] = "import"
        if unusable and key is not None:
            _probe_cache_write(key)
    return unusable


def _refresh_availability_caches():
    """transformers / PEFT / accelerate imported earlier may have cached 'not installed'."""
    import_utils = sys.modules.get("transformers.utils.import_utils")
    if import_utils is not None:
        try:
            if getattr(import_utils, "_bitsandbytes_available", None) is False:
                import_utils._bitsandbytes_available = True
            for name in ("is_bitsandbytes_available", "is_bitsandbytes_multi_backend_available"):
                getattr(getattr(import_utils, name, None), "cache_clear", lambda: None)()
        except Exception:
            pass
    integration = sys.modules.get("transformers.integrations.bitsandbytes")
    if integration is not None and getattr(integration, "bnb", None) is None:
        # Imported while bitsandbytes was missing, so its module-level `import bitsandbytes as bnb`
        # never ran; bind the stand-in its functions read.
        try:
            import bitsandbytes
            integration.bnb = bitsandbytes
        except Exception:
            pass
    for module_name, names in (
        ("peft.import_utils", ("is_bnb_available", "is_bnb_4bit_available")),
        (
            "accelerate.utils.imports",
            ("is_bnb_available", "is_4bit_bnb_available", "is_8bit_bnb_available"),
        ),
    ):
        module = sys.modules.get(module_name)
        if module is None:
            continue
        for name in names:
            try:
                getattr(getattr(module, name, None), "cache_clear", lambda: None)()
            except Exception:
                pass


def install():
    """Register the stand-in if wanted; returns True when `import bitsandbytes` gives the stand-in."""
    if _STATE["active"]:
        return True
    mode = _mode()
    if mode == "off":
        return False
    loaded = sys.modules.get(_NAME)
    if loaded is not None and is_shim(loaded):
        # Already the stand-in (registered by another copy of this module): keep its classes.
        _STATE["active"] = True
        return True
    if loaded is not None and mode == "auto":
        # Imported before Unsloth: whatever it is, the process already uses it.
        return False
    if any(getattr(finder, "_unsloth_bnb_shim", False) for finder in sys.meta_path):
        # Registered by another copy of this module (Studio's start-up) and not imported yet.
        _STATE["active"] = True
        return True
    if mode == "auto" and _windows_default():
        return _register(
            "Unsloth's own kernels serve 4-bit and 8-bit on Windows", first = True, quiet = True
        )
    real = loaded is not None or _real_installed()
    if mode == "auto" and not _has_gpu():
        # Its kernels need a CUDA / ROCm GPU; elsewhere nothing would use 4-bit anyway.
        return False
    if mode == "auto" and real:
        if not _real_unusable():
            return False
        reason = "its native library cannot load on this GPU"
        if _STATE.get("probe") == "disk":
            reason += ", remembered from an earlier run; UNSLOTH_BNB_SHIM_CACHE=0 checks again"
    elif mode == "force":
        reason = "UNSLOTH_BNB_SHIM=1"
    else:
        reason = "it is not installed"
    return _register(reason, first = real or mode == "force")


def _register(
    reason,
    first,
    quiet = False,
):
    _purge()
    finder = _ShimFinder()
    if first:
        sys.meta_path.insert(0, finder)
    else:
        sys.meta_path.append(finder)
    _STATE["active"] = True
    _STATE["reason"] = reason
    _refresh_availability_caches()
    if not quiet and os.environ.get("UNSLOTH_BNB_SHIM_QUIET", "0") != "1":
        print(
            f"Unsloth: bitsandbytes is unavailable ({reason}) - 4bit QLoRA uses Unsloth's own NF4 "
            "kernels instead (UNSLOTH_BNB_SHIM=0 turns this off). The 8-bit optimizers keep "
            "blockwise 8-bit state on Unsloth's Triton kernels. load_in_8bit=True "
            + (
                "uses Unsloth's own LLM.int8 layers."
                if int8_layers_enabled()
                else "loads an fp8 or int8 base where the GPU can (UNSLOTH_BNB_SHIM_INT8=1 for LLM.int8 layers)."
            )
        )
    return True


def _real_installed():
    import importlib.util
    try:
        return importlib.util.find_spec(_NAME) is not None
    except (ImportError, ValueError):
        return False


INT8_MESSAGE = (
    "Unsloth: 8-bit LLM.int8 (load_in_8bit=True) needs the bitsandbytes package, which is not "
    "installed or could not load its native library. Use load_in_4bit=True (Unsloth runs NF4 "
    "without bitsandbytes) or 16-bit. To use the package instead: `pip install bitsandbytes`, then start Python with "
    "UNSLOTH_BNB_SHIM=0."
)


def refuse_int8(load_in_8bit):
    """Loaders call this before weights load: without the stand-in's own 8-bit layers LLM.int8 needs the native library."""
    if load_in_8bit and is_shim() and not int8_layers_enabled():
        raise RuntimeError(INT8_MESSAGE)


def vllm_blocked(
    model_name, load_in_4bit, load_in_8bit, load_in_16bit, full_finetuning, quantization_config
):
    """True when fast_inference would hand vLLM a bitsandbytes model while the stand-in is active:
    vLLM's bitsandbytes loader needs the native library. 16-bit loads keep vLLM."""
    if not is_shim():
        return False
    if load_in_8bit:
        return True
    config = quantization_config
    if isinstance(config, dict):
        wants = (
            config.get("load_in_4bit")
            or config.get("load_in_8bit")
            or "bitsandbytes" in str(config.get("quant_method", ""))
        )
    elif config is not None:
        wants = getattr(config, "load_in_4bit", False) or getattr(config, "load_in_8bit", False)
    else:
        wants = False
    if wants or "bnb" in str(model_name).lower():
        return True
    return bool(load_in_4bit) and not load_in_16bit and not full_finetuning
