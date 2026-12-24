# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Windows: keep a library that Smart App Control refuses from ending `import unsloth` or a training run.

Smart App Control refuses some unsigned .pyd / .dll files (error 4551), a few of them only for the first seconds.
install() tries exactly that error again a few times, and lets the libraries text training can do without (scipy,
scikit-learn, Pillow, hf_xet) count as not installed when they stay refused.

Standard library only and no import of unsloth: Studio loads this file by path. Does nothing on other systems."""

import functools
import importlib
import os
import re
import sys
import threading
import time

# Seconds. Measured with Smart App Control on: a load can take 14 s while Windows asks its service, one of the few files
# allowed later came back after 19 s, most never did. Every refused try may also show a Windows notification: few tries.
WAITS = (1.0, 3.0, 8.0, 15.0)
SECONDS_PER_PROCESS = 30.0
# `import unsloth` cannot go on without these. Any other package, or any file once the time is used up, gets one more
# try at once.
WAIT_FOR = frozenset("numpy pandas pyarrow regex safetensors tokenizers torch triton".split())
# Triton compiles these on this computer. A cached one that is refused is compiled again at once, by Triton itself, so
# only a new one is waited for.
COMPILED_HERE = frozenset(("cuda_utils", "hip_utils"))

_REFUSED = 4551  # ERROR_SYSTEM_INTEGRITY_POLICY_VIOLATION
_REFUSED_ENGLISH = "Application Control policy has blocked this file"
_MARK = "_unsloth_tries_refused_libraries_again"
_SEM_FAILCRITICALERRORS = 0x0001

# Refused for good -> what must count as not installed: scikit-learn needs scipy, torchvision needs Pillow.
_GO_ON_WITHOUT = {
    "scipy": ("scipy", "sklearn"),
    "sklearn": ("sklearn",),
    "PIL": ("PIL", "torchvision"),
}
_TRANSFORMERS_NAME = {"PIL": "vision"}

_spent = 0.0
_told_to_wait = False
_still_refused = []  # (package, file, its time), one entry per failed load
_absent = {}  # the packages this process goes on without -> None
_refused_texts = None


def _say(text):
    try:
        print(f"Unsloth: {text}", file = sys.stderr, flush = True)
    except Exception:
        pass


def _plain(text):
    return " ".join(str(text).split()).rstrip(" .\u3002").lower()


def is_refusal(error):
    """Only error 4551. An ImportError has no winerror, just the text in the language of this Windows."""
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


def _explain(file, error):
    return (
        f"Windows Smart App Control blocked {file} (or a library it loads). This is not a broken install: Windows "
        f"does not trust this file yet. It may allow it later, so try again in a while. Windows said: {error}"
    )


def _import_error(file, error):
    return ImportError(
        _explain(file, error),
        name = getattr(error, "name", None),
        path = getattr(error, "path", None),
    )


def _os_error(file, error):
    clear = OSError(error.errno, _explain(file, error), None, _REFUSED)
    if getattr(clear, "winerror", None) != _REFUSED:  # not on Windows (tests)
        clear.winerror = _REFUSED
    return clear


def _try_again(
    load,
    error,
    package,
    file,
    clear_error = None,
):
    """load() until Windows allows it or the time is used up; then raise the refusal."""
    global _spent, _told_to_wait
    try:
        changed = os.path.getmtime(file)
    except OSError:
        changed = None
    refused = package, file, changed
    new = package in COMPILED_HERE and changed is not None and time.time() - changed < 60
    waits = WAITS if new or package in WAIT_FOR else (0.0,)
    if refused in _still_refused:
        waits = ()  # already waited for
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
    _still_refused.append(refused)
    if clear_error is None:
        raise error
    raise clear_error(file, error) from error


def _wrap_extension_modules(loader):
    original = loader.create_module

    def create_module(self, spec):
        try:
            return original(self, spec)
        except ImportError as error:
            if not is_refusal(error):
                raise
            refused = error
        package = spec.name.partition(".")[0]
        try:
            return _try_again(
                lambda: original(self, spec),
                refused,
                package,
                spec.origin or spec.name,
                _import_error,
            )
        except ImportError:
            # Before datasets sees a half imported PIL and imports the rest of it for every text row.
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
        try:
            return original(self, name, *args, **kwargs)
        except OSError as error:
            if not is_refusal(error):
                raise
            refused = error
        file = str(name)
        # ...\site-packages\scipy.libs\openblas.dll -> scipy
        inside = re.split(r"[\\/](?:site|dist)-packages[\\/]", file)[-1]
        package = re.split(r"[\\/]", inside)[0].partition(".")[0]
        _try_again(lambda: original(self, name, *args, **kwargs), refused, package, file)

    ctypes.CDLL.__init__ = __init__


def _go_on_without(package):
    """Make `package` look not installed: find_spec() answers None and an import raises ModuleNotFoundError."""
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


def _execute(name, run, module):
    """The body of torch, a transformers / trl module or huggingface_hub's runtime check."""
    # Again: Python takes a package out of sys.modules when its import, under way at the refusal, ends in the error.
    sys.modules.update(_absent)
    try:
        run(module)
    except (ImportError, OSError) as error:
        if not came_from_refusal(error):
            raise
        refused = error
    else:
        if name == _HUB_RUNTIME:
            _check_hf_xet(module)
        return
    if name == "torch":
        if not isinstance(refused, OSError) or not is_refusal(refused):
            raise refused  # an extension module, already tried again
        # torch loads its DLLs through kernel32 before anything else, so its body can simply start over.
        named = re.search(r'"([^"]+\.(?:dll|pyd))"', str(refused))
        _try_again(
            lambda: run(module), refused, "torch", named.group(1) if named else "torch", _os_error
        )
        return
    package = _still_refused[-1][0] if _still_refused else None
    if package not in _GO_ON_WITHOUT:
        raise refused
    # transformers imports scipy where it is installed, although only detection losses use it.
    _go_on_without(package)
    try:
        run(module)
    except ImportError:
        raise refused


_HUB_RUNTIME = "huggingface_hub.utils._runtime"


class _Finder:
    """Hands the modules above to _execute; every other import passes by."""

    def __init__(self):
        self.busy = threading.local()

    def find_spec(
        self,
        name,
        path = None,
        target = None,
    ):
        if not (
            name == "torch" or name == _HUB_RUNTIME or name.startswith(("transformers.", "trl."))
        ):
            return None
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
        run = getattr(spec.loader, "exec_module", None)
        if run is not None:
            try:
                spec.loader.exec_module = functools.partial(_execute, name, run)
            except AttributeError:
                pass
        return spec


def _keep_error_boxes_closed(ctypes):
    """Windows also opens a modal "Bad Image" box for each refused file, unless the process asks it not to.

    Stays set: libraries load at any time, and an error mode belongs to the whole process, so taking it back could
    undo what another thread set. The state object is the one of studio/backend/utils/subprocess_compat.py."""
    import types

    fresh = types.ModuleType("_unsloth_windows_error_mode")
    fresh.lock, fresh.held, fresh.before = threading.Lock(), {}, 0
    state = sys.modules.setdefault(fresh.__name__, fresh)
    try:
        kernel32 = ctypes.WinDLL("kernel32")
        with state.lock:
            state.before |= _SEM_FAILCRITICALERRORS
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
    _wrap_extension_modules(ExtensionFileLoader)
    _wrap_ctypes(ctypes)
    if _HUB_RUNTIME in sys.modules:
        _check_hf_xet(sys.modules[_HUB_RUNTIME])
    sys.meta_path.insert(0, _Finder())
    return True
