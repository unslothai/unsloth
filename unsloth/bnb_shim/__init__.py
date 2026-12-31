# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Stand-in for missing or unloadable bitsandbytes. Windows never imports an installed one: it can refuse unsigned libraries.
UNSLOTH_BNB_SHIM: "0" never, "1" always. UNSLOTH_BNB_SHIM_INT8: 8-bit layers on the stand-in, unset = Windows and where the package is missing.
Stdlib only at import: installed before transformers.
"""

import contextlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import os
import sys
import threading

__all__ = [
    "SHIM_VERSION",
    "install",
    "int8_layers_enabled",
    "is_active",
    "is_shim",
    "lend",
    "refuse_int8",
    "replaces_missing",
    "vllm_blocked",
]

SHIM_VERSION = "0.49.2"
_ROOT = os.path.dirname(os.path.abspath(__file__))
_NAME = "bitsandbytes"
# unusable: None = not probed; probe: "import" or "disk".
_STATE = {"active": False, "reason": None, "unusable": None, "probe": None, "missing": None}


def _mode():
    value = os.environ.get("UNSLOTH_BNB_SHIM", "auto").strip().lower()
    if value in ("0", "false", "no", "off", "never"):
        return "off"
    if value in ("1", "true", "yes", "on", "force", "always"):
        return "force"
    return "auto"


def _package_missing():
    # Python's own finder: it does not see the stand-in's. A leftover folder without a module has no origin.
    if _STATE["missing"] is None:
        spec = importlib.machinery.PathFinder.find_spec(_NAME)
        _STATE["missing"] = getattr(spec, "origin", None) is None
    return _STATE["missing"]


def int8_layers_first():
    """load_in_8bit = True takes the stand-in's LLM.int8 layers before an fp8 base: on Windows, or switched on."""
    value = os.environ.get("UNSLOTH_BNB_SHIM_INT8", "auto").strip().lower()
    return value in ("1", "true", "yes", "on") or (
        sys.platform == "win32" and value not in ("0", "false", "no", "off")
    )


def int8_layers_enabled():
    """Same rule as bitsandbytes/nn/modules.py, which cannot import this file."""
    value = os.environ.get("UNSLOTH_BNB_SHIM_INT8", "auto").strip().lower()
    return int8_layers_first() or (value not in ("0", "false", "no", "off") and _package_missing())


def _windows_default():
    return sys.platform == "win32" and _torch_not_intel()


def _torch_not_intel():
    """Reads metadata only: Studio asks before it may import torch."""
    try:
        version = importlib.metadata.version("torch")
    except Exception:  # some torch builds carry no metadata
        version = getattr(sys.modules.get("torch"), "__version__", None)
    return version is not None and "xpu" not in str(version).lower()


def _mlx_serves():
    """Same rule as unsloth_zoo.mlx.is_mlx_available."""
    import importlib.util
    import platform

    return (
        sys.platform == "darwin"
        and platform.machine() == "arm64"
        and os.environ.get("UNSLOTH_FORCE_GPU_PATH", "0") != "1"
        and importlib.util.find_spec("mlx") is not None
    )


def _zoo_loads_16bit_first():
    """True for an unsloth_zoo that loads 16-bit first on a CPU: it ships cpu/without_bitsandbytes.py."""
    import importlib.util

    try:
        spec = importlib.util.find_spec("unsloth_zoo")
    except (ImportError, ValueError):
        return False
    return any(
        os.path.isfile(os.path.join(root, "cpu", "without_bitsandbytes.py"))
        for root in getattr(spec, "submodule_search_locations", None) or ()
    )


def replaces_missing():
    return (
        _mode() == "auto"
        and not _real_installed()
        and _torch_not_intel()
        and not _mlx_serves()
        and _zoo_loads_16bit_first()
    )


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
    # Inlined, not imported: tests load this file alone; ROCm builds may leave version.hip unset.
    if getattr(torch.version, "hip", None):
        return True
    version = getattr(torch, "__version__", None)
    if type(version) is not str:
        version = getattr(getattr(torch, "version", None), "__version__", None)
    if type(version) is not str:
        version = str(version or "")
    return "rocm" in version.lower()


# Errors that may not recur: never cached as unusable.
_TRANSIENT_ERRORS = (
    "out of memory",
    "cuda_error_out_of_memory",
    "busy or unavailable",
    "temporarily unavailable",
    "resource temporarily",
    "timed out",
    "interrupted",
    # Windows policy refusals; Smart App Control may allow the next load.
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
    """None if no driver build is found: API version alone misses upgrades that keep it."""
    import ctypes

    mode = ctypes.DEFAULT_MODE
    if rocm:
        if os.name == "nt":
            names = ("amdhip64.dll", "amdhip64_6.dll", "amdhip64_7.dll")
        else:
            # Only the runtime torch mapped (RTLD_NOLOAD): soname lookup can load a second copy and abort (#21763).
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
    """What the probe's verdict depends on; None: probe runs uncached."""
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
                # The first import may create __pycache__: not in the key.
                if entry.name != "__pycache__":
                    files[entry.name] = entry.stat().st_mtime_ns
        try:
            version = importlib.metadata.version(_NAME)
        except Exception:
            version = None
        # Else a driver upgrade fixing the native library would keep the old verdict.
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
            # The guarded-file lint keeps hip reads in _is_rocm_torch.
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
    """Atomic: readers see a whole entry or none."""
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
    # SEM_FAILCRITICALERRORS: a refused library opens no box.
    kernel32.SetThreadErrorMode(before | 1, None)
    try:
        yield
    finally:
        kernel32.SetThreadErrorMode(before, None)


def _probe_real(device_type):
    """Returns (unusable, deterministic)."""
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
    # 0.46+ imports without raising: the load error is in the stub `lib`.
    lib = getattr(sys.modules.get(f"{_NAME}.cextension"), "lib", None)
    if lib is None:
        # 0.45 only logs it, so on Windows it may be a refusal.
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
        # Pin BNB_ROCM_VERSION first, or a working Windows ROCm install may probe as broken.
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


def _forget_availability():
    for name in (
        "transformers.utils.import_utils",
        "peft.import_utils",
        "accelerate.utils.imports",
    ):
        for attr, value in list(vars(sys.modules.get(name, object)).items()):
            if ("bnb" in attr or "bitsandbytes" in attr) and hasattr(value, "cache_clear"):
                value.cache_clear()


def _bind_integration():
    """transformers' own module, imported before the stand-in, skipped the imports its functions read."""
    integration = sys.modules.get("transformers.integrations.bitsandbytes")
    if integration is None or getattr(integration, "bnb", None) is not None:
        return
    import bitsandbytes
    import torch
    from transformers.pytorch_utils import Conv1D

    integration.bnb = bitsandbytes
    for name, value in (("torch", torch), ("nn", torch.nn), ("Conv1D", Conv1D)):
        vars(integration).setdefault(name, value)


def _refresh_availability_caches():
    import_utils = sys.modules.get("transformers.utils.import_utils")
    if getattr(import_utils, "_bitsandbytes_available", None) is False:  # transformers 4.x
        import_utils._bitsandbytes_available = True
    for refresh in (_forget_availability, _bind_integration):
        try:
            refresh()
        except Exception:
            pass


_LENT = {}  # bitsandbytes modules between two blocks: transformers must meet the same layer classes again
_LENDING = threading.RLock()


@contextlib.contextmanager
def lend(load_in_8bit = False):
    """`import bitsandbytes` works in the block, through the stand-in where the package is missing; nothing sees it afterwards, even when the block fails."""
    with _LENDING:
        leftover = not _STATE["active"] and _leftover()
        try:
            if leftover:
                raise ImportError("No module named 'bitsandbytes'")
            import bitsandbytes
        except ImportError:
            if _mode() == "off":
                raise
            if load_in_8bit and not int8_layers_enabled():
                raise ImportError(INT8_MESSAGE) from None
        else:
            yield bitsandbytes
            return
        import_utils = sys.modules.get("transformers.utils.import_utils")
        flag = getattr(import_utils, "_bitsandbytes_available", None)
        cache = os.environ.get("UNSLOTH_BNB_SHIM_CPU_CACHE")
        finder = _ShimFinder()
        _purge()
        sys.modules.update(_LENT)
        sys.meta_path.insert(0 if leftover else len(sys.meta_path), finder)
        # A block unpacks a model once: kept decoded weights would be a second copy of it.
        os.environ["UNSLOTH_BNB_SHIM_CPU_CACHE"] = "0"
        try:
            _refresh_availability_caches()
            import bitsandbytes
            yield bitsandbytes
        finally:
            if cache is None:
                os.environ.pop("UNSLOTH_BNB_SHIM_CPU_CACHE", None)
            else:
                os.environ["UNSLOTH_BNB_SHIM_CPU_CACHE"] = cache
            if finder in sys.meta_path:
                sys.meta_path.remove(finder)
            for name in [m for m in sys.modules if m == _NAME or m.startswith(_NAME + ".")]:
                _LENT[name] = sys.modules.pop(name)
            integration = sys.modules.get("transformers.integrations.bitsandbytes")
            if integration is not None:
                vars(integration).pop("bnb", None)
            import_utils = sys.modules.get("transformers.utils.import_utils")
            if hasattr(import_utils, "_bitsandbytes_available"):
                import_utils._bitsandbytes_available = bool(flag)
            _forget_availability()


def install():
    if _STATE["active"]:
        return True
    mode = _mode()
    if mode == "off":
        return False
    loaded = sys.modules.get(_NAME)
    if loaded is not None and is_shim(loaded):
        # Stand-in from another copy of this module: keep its classes.
        _STATE["active"] = True
        return True
    if loaded is not None and mode == "auto":
        # Imported before Unsloth: it is already in use.
        return False
    if any(getattr(finder, "_unsloth_bnb_shim", False) for finder in sys.meta_path):
        # Registered by another copy of this module (Studio's start-up), not imported yet.
        _STATE["active"] = True
        return True
    if mode == "auto" and _windows_default():
        return _register(
            "Unsloth's own kernels serve 4-bit and 8-bit on Windows", first = True, quiet = True
        )
    if mode == "auto" and not _real_installed():
        if not (replaces_missing() or _has_gpu()):
            return False
        return _register("it is not installed", first = _leftover(), quiet = True)
    if mode == "auto":
        if not _has_gpu() or not _real_unusable():
            return False
        reason = "its native library cannot load on this GPU"
        if _STATE.get("probe") == "disk":
            reason += ", remembered from an earlier run; UNSLOTH_BNB_SHIM_CACHE=0 checks again"
    else:
        reason = "UNSLOTH_BNB_SHIM=1"
    return _register(reason, first = True)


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


def _spec():
    import importlib.util
    try:
        return importlib.util.find_spec(_NAME)
    except (ImportError, ValueError):
        return None


def _leftover():
    """An uninstall can leave a folder without __init__.py behind. Python finds it before the last finder, so the stand-in goes first."""
    spec = _spec()
    return spec is not None and getattr(spec, "origin", _NAME) is None


def _real_installed():
    return _spec() is not None and not _leftover()


INT8_MESSAGE = (
    "Unsloth: 8-bit LLM.int8 (load_in_8bit=True, or a model saved in 8-bit) needs the bitsandbytes package, which is not "
    "installed or could not load its native library. Start Python with UNSLOTH_BNB_SHIM_INT8=1 to use Unsloth's own 8-bit "
    "layers instead, or load a model that is not saved in 8-bit with load_in_4bit=True or in 16-bit. To use the package: "
    "`pip install bitsandbytes`, then start Python with UNSLOTH_BNB_SHIM=0."
)


def refuse_int8(load_in_8bit):
    """Without the stand-in's 8-bit layers, LLM.int8 needs the native library."""
    if load_in_8bit and is_shim() and not int8_layers_enabled():
        raise RuntimeError(INT8_MESSAGE)


def _vllm_serves_4bit():
    """vLLM's 4-bit loader is content with the stand-in; its layers need Unsloth's kernels on this card."""
    import importlib.util
    try:
        if (
            importlib.util.find_spec("vllm") is None
        ):  # Windows: keep the switch to Unsloth inference
            return False
        from unsloth_zoo.vllm_nf4 import serves_without_bitsandbytes
        return serves_without_bitsandbytes()
    except Exception:  # an older unsloth_zoo beside this unsloth
        return False


def vllm_blocked(
    model_name, load_in_4bit, load_in_8bit, load_in_16bit, full_finetuning, quantization_config
):
    """vLLM's bitsandbytes loader needs the native library for 8-bit, and for 4-bit on cards where
    Unsloth's kernels were not timed in it."""
    if not is_shim():
        return False
    config = quantization_config
    if isinstance(config, dict):
        four, eight = config.get("load_in_4bit"), config.get("load_in_8bit")
        four = four or "bitsandbytes" in str(config.get("quant_method", ""))
    else:
        four = getattr(config, "load_in_4bit", False)
        eight = getattr(config, "load_in_8bit", False)
    name = str(model_name).lower()
    if load_in_8bit or eight or ("bnb" in name and "8bit" in name):
        return True
    if load_in_16bit or full_finetuning:
        return bool(four or "bnb" in name)
    return bool(four or load_in_4bit or "bnb" in name) and not _vllm_serves_4bit()
