# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Windows: keeps `import unsloth` alive when Smart App Control refuses a library. Stdlib only; Studio loads it by path."""

import atexit
import copy
import hashlib
import importlib.machinery
import importlib.util
import os
import re
import sys
import threading
import time

# Measured with Smart App Control (a load can take 14 s); each try may show a notice, so there are few.
WAITS = (1.0, 3.0, 8.0, 15.0)
SECONDS_PER_PROCESS = 30.0
SECONDS_OF_THE_SAME_ANSWER = 60.0
WAIT_FOR = frozenset(
    "numpy pandas pyarrow pydantic_core regex safetensors tokenizers torch triton".split()
)
# Triton builds these here; a refused cached one is rebuilt by Triton at once, so only a fresh build waits.
COMPILED_HERE = frozenset(("cuda_utils", "hip_utils"))

_REFUSED = 4551
_REFUSED_ENGLISH = "Application Control policy has blocked this file"
_MARK = "_unsloth_tries_refused_libraries_again"
_SEM_FAILCRITICALERRORS = 0x0001
_DONT_RESOLVE_DLL_REFERENCES = 0x0001

# Refused for good, these count as not installed (scikit-learn needs scipy, torchvision needs Pillow).
_GO_ON_WITHOUT = {
    "scipy": ("scipy", "sklearn"),
    "sklearn": ("sklearn",),
    "PIL": ("PIL", "torchvision"),
}
_TRANSFORMERS_NAME = {"PIL": "vision"}

# Unsigned files that only make small web tasks faster. Their packages have the same in plain Python.
_PLAIN_BY_SWITCH = ("AIOHTTP", "FROZENLIST", "MULTIDICT", "PROPCACHE", "YARL")
_PLAIN_BY_IMPORT_ERROR = frozenset(
    ("aiohttp._helpers", "aiohttp._http_writer", "markupsafe._speedups", "websockets.speedups")
)

_spent = 0.0
_told_to_wait = False
_still_refused = []
_torch_refused = None, float("-inf")
_absent = {}
_refused_texts = None
_signed_files = None


def _say(text):
    try:
        print(f"Unsloth: {text}", file = sys.stderr, flush = True)
    except Exception:
        pass


def _plain(text):
    return " ".join(str(text).split()).rstrip(" .\u3002").lower()


def is_refusal(error):
    """Error 4551: by winerror, or else by the text of an ImportError (English or this Windows' language)."""
    global _refused_texts
    if getattr(error, "winerror", None) == _REFUSED:
        return True
    if not isinstance(error, ImportError):
        return False
    if _refused_texts is None:
        import ctypes
        _refused_texts = [_plain(_REFUSED_ENGLISH)]
        try:
            _refused_texts.append(_plain(ctypes.FormatError(_REFUSED)) or _refused_texts[0])
        except Exception:
            pass
    text = _plain(error)
    return any(refused in text for refused in _refused_texts)


def came_from_refusal(error):
    """scipy and scikit-learn replace the refusal by "your install seems to be broken"."""
    seen = 0
    while error is not None and seen < 20:
        if is_refusal(error):
            return True
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
        seen += 1
    return False


def _signed_copy(file, refused = False):
    global _signed_files
    if _signed_files is None:
        _signed_files = False  # its imports (_hashlib, _socket) come back through this hook
        if not _smart_app_control_is_on():
            return False
        try:
            path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "_windows_signed_files.py"
            )
            spec = importlib.util.spec_from_file_location("_unsloth_windows_signed_files", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _signed_files = module
        except Exception:
            pass
    return bool(_signed_files) and _signed_files.before_load(file, refused)


def _try_again(load, error, package, file):
    global _spent, _told_to_wait
    try:
        changed = os.path.getmtime(file)
    except OSError:
        changed = None
    refused = package, file, changed
    new = package in COMPILED_HERE and changed is not None and time.time() - changed < 60
    # Left by an earlier start that waited in vain. Not a hash: each build of the helper can have other bytes.
    marker = f"{file}.refused"
    waits = WAITS if (new and not os.path.exists(marker)) or package in WAIT_FOR else (0.0,)
    if refused in _still_refused:
        waits = ()
    start = time.monotonic()
    tries = 0
    try:
        for wait in waits:
            if _spent + time.monotonic() - start + wait > SECONDS_PER_PROCESS:
                if tries:
                    break
                wait = 0.0
            if wait:
                if not _told_to_wait:
                    _told_to_wait = True
                    _say(
                        f"Windows Smart App Control is checking {file}. Trying again for up to "
                        f"{SECONDS_PER_PROCESS:.0f} seconds."
                    )
                time.sleep(wait)
            tries += 1
            try:
                loaded = load()
            except (ImportError, OSError) as again:
                if not is_refusal(again):
                    raise
                continue
            _say(
                f"Windows Smart App Control refused {file} at first and allowed it after "
                f"{time.monotonic() - start:.1f} s."
            )
            return loaded
    finally:
        _spent += time.monotonic() - start
    if refused not in _still_refused:
        _say(f"Windows Smart App Control keeps blocking {file} ({tries} more tries).")
        if new and tries > 1:
            try:
                open(marker, "wb").close()
            except OSError:
                pass
    _still_refused.append(refused)
    text = "msg" if isinstance(error, ImportError) else "strerror"
    # Measured: torch_cuda.dll 2.14.1+cu130 stays refused on some PCs under Python 3.12; the 3.13 one never was.
    other = ""
    if package == "torch" and sys.version_info[:2] == (3, 12):
        other = (
            "If it stays blocked, install Unsloth in a new environment with Python 3.13: PyTorch has other files "
            "for it, and Windows usually allows those. "
        )
    explained = (
        f"Windows Smart App Control blocked {file} (or a library it loads). This is not a broken install: Windows "
        f"does not trust this file yet. It may allow it later, so try again in a while. {other}Windows said: "
        f"{getattr(error, text)}"
    )
    setattr(error, text, explained)
    raise error


def _wrap_extension_modules(loader):
    original = loader.create_module

    def create_module(self, spec):
        if spec.name in _PLAIN_BY_IMPORT_ERROR and _smart_app_control_is_on():
            raise ImportError("not loaded while Smart App Control is on", name = spec.name)
        _signed_copy(spec.origin)
        try:
            return original(self, spec)
        except ImportError as error:
            if not is_refusal(error):
                raise
            refused = error
        if _signed_copy(spec.origin, refused = True):
            try:
                return original(self, spec)
            except ImportError as error:
                if not is_refusal(error):
                    raise
        package = spec.name.partition(".")[0]
        try:
            return _try_again(
                lambda: original(self, spec), refused, package, spec.origin or spec.name
            )
        except ImportError:
            # Else datasets imports the rest of a half-imported PIL for every text row.
            if spec.name == "PIL._imaging":
                _go_on_without("PIL")
            raise

    setattr(create_module, _MARK, True)
    loader.create_module = create_module


def _wrap_ctypes(ctypes):
    original = ctypes.CDLL.__init__

    def __init__(
        self,
        name = None,
        *args,
        **kwargs,
    ):
        file = str(name)
        if name is not None:
            _signed_copy(file)
        try:
            return original(self, name, *args, **kwargs)
        except OSError as error:
            if not is_refusal(error):
                raise
            refused = error
        if _signed_copy(file, refused = True):
            try:
                return original(self, name, *args, **kwargs)
            except OSError as error:
                if not is_refusal(error):
                    raise
        inside = re.split(r"[\\/](?:site|dist)-packages[\\/]", file)[-1]
        package = re.split(r"[\\/]", inside)[0].partition(".")[0]
        _try_again(lambda: original(self, name, *args, **kwargs), refused, package, file)

    ctypes.CDLL.__init__ = __init__


def _go_on_without(package):
    names = _GO_ON_WITHOUT[package]
    if _absent.keys() >= set(names):
        return
    flags = sys.modules.get("transformers.utils.import_utils")
    for name in names:
        sys.modules[name] = _absent[name] = None
        flag = _TRANSFORMERS_NAME.get(name, name)
        if hasattr(flags, f"_{flag}_available"):  # transformers 4 reads it once, at import
            setattr(flags, f"_{flag}_available", False)
        cached = getattr(flags, f"is_{flag}_available", None)
        if hasattr(cached, "cache_clear"):
            cached.cache_clear()
    datasets_config = sys.modules.get("datasets.config")
    if package == "PIL" and datasets_config is not None:
        datasets_config.PIL_AVAILABLE = False
    lost = "images cannot be used" if package == "PIL" else "text training does not need it"
    _say(f"going on without {' and '.join(names)} until the next start ({lost}).")


def _check_hf_xet(runtime):
    """huggingface_hub asks only whether hf_xet is installed, then fails the download when it cannot load."""
    original = runtime.is_package_available

    def is_package_available(name, *args, **kwargs):
        found = original(name, *args, **kwargs)
        if not found or name != "hf_xet" or "hf_xet" in sys.modules:
            return found
        try:
            importlib.import_module("hf_xet")
        except ImportError as error:
            if not is_refusal(error):
                return found
            os.environ["HF_HUB_DISABLE_XET"] = "1"  # also for the processes this one starts
            runtime.constants.HF_HUB_DISABLE_XET = True
            _say("downloading without hf_xet.")
            return False
        return found

    runtime.is_package_available = is_package_available


def _signed_helper(name, source):
    suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
    place = importlib.util.find_spec("unsloth_triton_helper")
    if place is None or not place.origin:
        return None
    source = source.encode() if isinstance(source, str) else source
    source = source.replace(b"\r\n", b"\n")
    libhip = _LIBHIP.search(source)
    if libhip:  # Triton writes the path of AMD's library into the source; the signed file asks for it instead
        os.environ["UNSLOTH_TRITON_LIBHIP"] = libhip[1].decode().replace("\\\\", "\\")
        source = source.replace(libhip[1], b"/*py_libhip_search_path*/", 1)
    folder = hashlib.sha256(source).hexdigest()[:16]
    file = os.path.join(os.path.dirname(place.origin), folder, name + suffix)
    return file if os.path.isfile(file) else None


def _use_signed_triton_helper(build):
    # Triton 3.8 and later compile through _compile_so; 3.7 through compile_module_from_src.
    entry = "_compile_so" if hasattr(build, "_compile_so") else "compile_module_from_src"
    original = getattr(build, entry, None)
    if original is None or getattr(original, _MARK, False):
        return

    def compile_module(src, *args, **kwargs):
        name = kwargs.get("name", args[0] if args else None)
        if name in COMPILED_HERE and kwargs.get("load_module", True):
            try:
                file = _signed_helper(name, src)
                if file is not None:
                    spec = importlib.util.spec_from_file_location(name, file)
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return module
            except Exception as error:
                _say(f"Triton builds its helper here, the signed one does not load: {error}")
        return original(src, *args, **kwargs)

    setattr(compile_module, _MARK, True)
    setattr(build, entry, compile_module)


def _ask_rocm_sdk_without_its_exe():
    """Triton expects rocm-sdk to be missing or to fail, never refused: a refusal stops every Triton kernel."""
    import subprocess

    original = subprocess.check_output
    if getattr(original, _MARK, False):
        return

    def check_output(*args, **kwargs):
        if not args or args[0] != _ROCM_SDK_ROOT:
            return original(*args, **kwargs)
        if importlib.util.find_spec("rocm_sdk") is not None:
            if importlib.util.find_spec("rocm_sdk_devel") is None:
                raise FileNotFoundError(2, "rocm[devel] is not installed", "rocm-sdk")
            args = ([sys.executable, "-m", "rocm_sdk", *_ROCM_SDK_ROOT[1:]], *args[1:])
        try:
            return original(*args, **kwargs)
        except OSError as error:
            if not is_refusal(error):
                raise
            raise FileNotFoundError(2, str(error), "rocm-sdk") from error

    setattr(check_output, _MARK, True)
    subprocess.check_output = check_output


def _smart_app_control_is_on():
    """Keep identical to import_fixes.py, which this file cannot import."""
    if sys.platform != "win32":
        return False
    try:
        import winreg
        key = r"SYSTEM\CurrentControlSet\Control\CI\Policy"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as policy:
            return winreg.QueryValueEx(policy, "VerifiedAndReputablePolicyState")[0] == 1
    except (ImportError, OSError):
        return False


def _load_cloud_storage_on_first_use(run, module):
    """Smart App Control can refuse PyArrow 26+'s cloud storage libraries."""
    files = {file.partition(".")[0] for file in os.listdir(os.path.dirname(module.__file__))}
    # A part inside arrow.dll stays: S3 can start there without its module, and then nothing would shut it down.
    parts = {
        part: names
        for part, (library, names) in _CLOUD_STORAGE.items()
        if part not in sys.modules and files & {library, f"lib{library}"}
    }
    sys.modules.update(dict.fromkeys(parts))
    try:
        run(module)
    finally:
        for part in parts:
            sys.modules.pop(part, None)
    if not parts:
        return
    original = module.__getattr__

    def __getattr__(name):
        for part, names in parts.items():
            if name in names:
                loaded = importlib.import_module(part)
                vars(module).update(
                    {each: getattr(loaded, each) for each in names if hasattr(loaded, each)}
                )
                return getattr(loaded, name)
        return original(name)

    module.__getattr__ = __getattr__
    if "pyarrow._s3fs" in parts:
        atexit.register(_shut_s3_down)


def _shut_s3_down():
    """As pyarrow.fs does, or the process crashes at its end. Unpickling loads S3 without pyarrow.fs."""
    s3 = sys.modules.get("pyarrow._s3fs")
    if s3 is not None:
        s3.ensure_s3_finalized()


def _sign_torch(module, refused = None):
    """torch loads its DLLs through kernel32, past the hooks of this file."""
    try:
        folder = os.path.join(os.path.dirname(module.__spec__.origin), "lib")
        if refused is None:
            for name in sorted(os.listdir(folder)):
                if name.lower().endswith(".dll"):
                    _signed_copy(os.path.join(folder, name))
            return False
        if _signed_copy(refused, refused = True):
            return True
        # torch names the DLL it asked for, which can be signed already while one it imports is refused.
        return any([_signed_copy(file, refused = True) for file in _refused_alone(folder)])
    except Exception:
        return False


def _refused_alone(folder):
    """The DLLs that Windows refuses themselves: each is mapped without the ones it imports."""
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    kernel32.LoadLibraryExW.argtypes = ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_uint32
    kernel32.LoadLibraryExW.restype = ctypes.c_void_p
    kernel32.FreeLibrary.argtypes = (ctypes.c_void_p,)
    refused = []
    for name in sorted(os.listdir(folder)):
        file = os.path.join(folder, name)
        if not name.lower().endswith(".dll") or not _signed_files.is_unsigned(file):
            continue
        handle = kernel32.LoadLibraryExW(file, None, _DONT_RESOLVE_DLL_REFERENCES)
        if handle:
            kernel32.FreeLibrary(handle)
        elif ctypes.get_last_error() == _REFUSED:
            refused.append(file)
    return refused


def _run_torch(run, module):
    """torch 2.15+ allows one start per process; before torch._C loads, a refusal may retry."""
    if _smart_app_control_is_on() and "torch._C" not in sys.modules:
        _sign_torch(module)
    try:
        run(module)
    except (ImportError, OSError) as error:
        if "torch._C" not in sys.modules and came_from_refusal(error):
            sys._torch_import_started = False
        raise


def _execute(name, run, module):
    if name == _PYARROW_FS and _smart_app_control_is_on():
        _load_cloud_storage_on_first_use(run, module)
        return
    if name == _TRITON_AMD:
        _ask_rocm_sdk_without_its_exe()
    # Python drops a module from sys.modules when its import fails, so the absent ones go back in.
    sys.modules.update(_absent)
    try:
        _run_torch(run, module) if name == "torch" else run(module)
    except (ImportError, OSError) as error:
        if not came_from_refusal(error):
            raise
        refused = error
    else:
        if name == _HUB_RUNTIME:
            _check_hf_xet(module)
        elif name == _TRITON_BUILD:
            _use_signed_triton_helper(module)
        return
    if name == "torch":
        if not isinstance(refused, OSError) or not is_refusal(refused):
            raise refused  # an extension module, already tried again
        # torch loads its DLLs through kernel32 first, so its body can simply run again.
        library = re.compile(r'"([^"]+\.(?:dll|pyd))"')
        named = library.search(str(refused))
        # torch_cpu.dll and torch_cuda.dll are both too large to fetch before a refusal.
        while named and _sign_torch(module, named.group(1)):
            try:
                _run_torch(run, module)
                return
            except OSError as error:
                if not is_refusal(error):
                    raise
                refused = error
            named = library.search(str(refused))
        _try_again(
            lambda: _run_torch(run, module), refused, "torch", named.group(1) if named else "torch"
        )
        return
    package = _still_refused[-1][0] if _still_refused else None
    if package not in _GO_ON_WITHOUT:
        raise refused
    _go_on_without(package)
    try:
        run(module)
    except ImportError:
        raise refused


def _execute_torch(run, module):
    """Unsloth imports torch in many places and a refused start can take 20 s, so one answer serves them all."""
    global _torch_refused
    refused, until = _torch_refused
    if time.monotonic() < until:
        raise refused.with_traceback(None)
    try:
        _execute("torch", run, module)
    except (ImportError, OSError) as error:
        if came_from_refusal(error):
            _torch_refused = error, time.monotonic() + SECONDS_OF_THE_SAME_ANSWER
        raise


_HUB_RUNTIME = "huggingface_hub.utils._runtime"
_TRITON_BUILD = "triton.runtime.build"
_TRITON_AMD = "triton.backends.amd.driver"
_ROCM_SDK_ROOT = ["rocm-sdk", "path", "--root"]
_PYARROW_FS = "pyarrow.fs"
_RPDS = "rpds"
_CLOUD_STORAGE = {
    "pyarrow._azurefs": ("arrow_azure", ("AzureFileSystem",)),
    "pyarrow._gcsfs": ("arrow_gcs", ("GcsFileSystem",)),
    "pyarrow._s3fs": (
        "arrow_s3",
        (
            "AwsDefaultS3RetryStrategy",
            "AwsStandardS3RetryStrategy",
            "S3FileSystem",
            "S3LogLevel",
            "S3RetryStrategy",
            "ensure_s3_finalized",
            "ensure_s3_initialized",
            "finalize_s3",
            "initialize_s3",
            "resolve_s3_region",
        ),
    ),
}
_LIBHIP = re.compile(rb'hipLibSearchPaths\[\] = \{"([^"]*)"\}')


class _Loader:
    """For one spec. The original loader may serve other modules too (pytest, a zip file), so it is never changed."""

    def __init__(self, name, spec):
        self._name, self._spec, self._original = name, spec, spec.loader

    def __getattr__(self, attribute):
        return getattr(self._original, attribute)

    def __reduce__(self):  # Studio loads this file by path, so pickle could not find this class
        return copy.copy, (self._original,)

    def exec_module(self, module):
        # The module gets the original back first, as from importlib.util.LazyLoader.
        if self._spec.loader is self:
            self._spec.loader = self._original
        if getattr(module, "__loader__", None) is self:
            module.__loader__ = self._original
        run = self._original.exec_module
        _execute_torch(run, module) if self._name == "torch" else _execute(self._name, run, module)


class _Finder:
    def __init__(self):
        self.busy = threading.local()

    def find_spec(
        self,
        name,
        path = None,
        target = None,
    ):
        if not (
            name in ("torch", _HUB_RUNTIME, _TRITON_BUILD, _TRITON_AMD, _PYARROW_FS, _RPDS)
            or name.startswith(("transformers.", "trl."))
        ):
            return None
        # Only jsonschema needs rpds, and Windows refuses the library of some new releases.
        if name == _RPDS:
            plain = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_plain_rpds.py")
            if not _smart_app_control_is_on() or not os.path.isfile(plain):
                return None
            return importlib.util.spec_from_file_location(name, plain)
        if getattr(self.busy, "name", None) == name:  # asked by another finder that asks them all
            return None
        self.busy.name = name
        try:
            finders = list(sys.meta_path)
            finders = finders[finders.index(self) + 1 :] if self in finders else []
            for finder in finders:
                find = getattr(finder, "find_spec", None)
                spec = find(name, path, target) if find is not None else None
                if spec is not None:
                    break
            else:
                return None
        finally:
            self.busy.name = None
        if hasattr(spec.loader, "exec_module"):
            spec.loader = _Loader(name, spec)
        return spec


def _use_plain_web_packages():
    if _smart_app_control_is_on():
        for package in _PLAIN_BY_SWITCH:
            os.environ.setdefault(f"{package}_NO_EXTENSIONS", "1")


def _keep_error_boxes_closed(ctypes):
    try:
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.SetErrorMode(kernel32.GetErrorMode() | _SEM_FAILCRITICALERRORS)
    except Exception:
        pass


def install():
    """Call before the first native import. Safe to call again, also from a second copy of this file."""
    if sys.platform != "win32":
        return False
    import ctypes
    from importlib.machinery import ExtensionFileLoader

    if getattr(ExtensionFileLoader.create_module, _MARK, False):
        return False
    _keep_error_boxes_closed(ctypes)
    _use_plain_web_packages()
    _wrap_extension_modules(ExtensionFileLoader)
    _wrap_ctypes(ctypes)
    if _HUB_RUNTIME in sys.modules:
        _check_hf_xet(sys.modules[_HUB_RUNTIME])
    if _TRITON_BUILD in sys.modules:
        _use_signed_triton_helper(sys.modules[_TRITON_BUILD])
    if _TRITON_AMD in sys.modules:
        _ask_rocm_sdk_without_its_exe()
    sys.meta_path.insert(0, _Finder())
    return True
