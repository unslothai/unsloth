# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One check per process that Triton can build its C helper here; if it cannot, every Triton path takes its plain code.

No kernel starts without that helper (``cuda_utils`` / ``hip_utils``, built with the C compiler and Python.h, then
cached on disk), so the check is work the first kernel does anyway."""

from __future__ import annotations

import atexit
import contextlib
import importlib.metadata
import importlib.util
import inspect
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import types

logger = logging.getLogger(__name__)

GUARD_ENV = "UNSLOTH_TRITON_GUARD"
# Set where Windows refused Triton (here or in unsloth/torch_native_fallback.py); child processes inherit it.
REFUSED_ENV = "UNSLOTH_TRITON_REFUSED"
_BLOCKED = "Windows Smart App Control blocked"  # must match unsloth/_windows_refused_libraries.py

_LOCK = threading.Lock()
_CHECKED = False
_OFF_REASON: str | None = None

# Memoised answers a load plan may have asked for before the check ran.
_STALE_CACHE_NAMES = ("kernel", "triton", "toolchain", "torch_compile_runtime")
# Libraries that also remember whether Triton is there. torchao asks torch, then imports it: no pipeline would load.
_ALSO_ASKED = ("torch.utils._triton", "transformers.utils.import_utils")


def triton_off_reason() -> str | None:
    """Why Triton is off in this process, or None while it is on."""
    if _OFF_REASON is not None or not _enabled():
        return _OFF_REASON
    return _too_old_for_smart_app_control() or _off_already()


def _enabled() -> bool:
    return (os.environ.get(GUARD_ENV) or "1").strip().lower() not in ("0", "off", "false", "no")


def refused_before() -> bool:
    return os.environ.get(REFUSED_ENV) == "1"


def is_refusal(exc: BaseException | None) -> bool:
    from utils.code_integrity import is_policy_refusal  # noqa: PLC0415
    for _ in range(20):
        if exc is None:
            return False
        if _BLOCKED in str(exc) or is_policy_refusal(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def note_refusal(exc: BaseException) -> bool:
    if not is_refusal(exc):
        return False
    os.environ[REFUSED_ENV] = "1"
    return True


def _off_already() -> str | None:
    if refused_before():
        return "Windows Smart App Control refused it earlier in this session"
    # `import unsloth` may have hidden Triton already; only its IS_OFF flag says so.
    if getattr(sys.modules.get("unsloth._triton_off"), "IS_OFF", False):
        return "Unsloth found that it cannot start here"
    return None


def _is_out_of_memory(exc: BaseException) -> bool:
    torch = sys.modules.get("torch")
    oom = getattr(torch, "OutOfMemoryError", None) or getattr(
        getattr(torch, "cuda", None), "OutOfMemoryError", None
    )
    return isinstance(exc, MemoryError) or (isinstance(oom, type) and isinstance(exc, oom))


def _build_driver() -> None:
    """Create Triton's driver, which builds or loads its C helper. Raises when no kernel could start."""
    from triton.runtime import driver  # noqa: PLC0415

    utils = getattr(driver.active, "utils", None)
    # Triton before 3.7 has no shared ``launch``: it also compiles C for every new kernel, so a cached helper is no proof.
    if (
        sys.platform.startswith("linux")
        and utils is not None
        and not hasattr(utils, "launch")
        and _missing_tool() is not None
    ):
        raise RuntimeError("Triton compiles C code for every new kernel")


def _missing_tool() -> tuple[str, str] | None:
    from ._linux_cc import python_headers_present, system_c_compiler  # noqa: PLC0415

    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    cc = system_c_compiler()
    if cc is None or shutil.which(cc) is None:
        return (
            "no C compiler was found"
            if cc is None
            else f"the C compiler CC names ({cc}) does not exist",
            "Install one (Ubuntu / WSL: sudo apt install build-essential, Fedora: sudo dnf install gcc, "
            "Arch: sudo pacman -S gcc)",
        )
    if not python_headers_present():
        return (
            f"Python.h of Python {version} is missing",
            f"Install it (Ubuntu / WSL: sudo apt install python{version}-dev, "
            f"Fedora: sudo dnf install python3-devel)",
        )
    return None


def _compiler_error() -> str | None:
    """The compiler's own first error on a file that only includes the headers Triton needs."""
    from ._linux_cc import python_include_dir, system_c_compiler  # noqa: PLC0415

    cc = system_c_compiler()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "probe.c")
            with open(src, "w", encoding = "utf-8") as fh:
                fh.write(
                    "#include <stdlib.h>\n#include <Python.h>\nint unsloth_probe(void){return 0;}\n"
                )
            done = subprocess.run(
                [
                    cc,
                    src,
                    "-shared",
                    "-fPIC",
                    "-o",
                    os.path.join(tmp, "probe.so"),
                    f"-I{python_include_dir()}",
                ],
                capture_output = True,
                timeout = 60,
            )
    except Exception as exc:  # noqa: BLE001 - only words for the log
        return f"{cc} could not run ({exc})"
    if done.returncode == 0:
        return None
    text = done.stderr.decode("utf-8", "replace").replace(src, "probe.c")
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    first = next((x for x in lines if "error" in x.lower()), lines[0] if lines else "")
    return f"{cc} failed with exit code {done.returncode}" + (f" ({first[:200]})" if first else "")


def _refusals():
    for name in ("_unsloth_windows_refused_libraries", "unsloth._windows_refused_libraries"):
        if sys.modules.get(name) is not None:
            return sys.modules[name]
    return None


def _helper():
    """unsloth/_triton_ctypes_helper.py, loaded by its path: importing unsloth would load much more. None if absent."""
    name = "_unsloth_triton_ctypes_helper"
    if sys.modules.get(name) is None:
        spec = importlib.util.find_spec("unsloth")
        for folder in list(spec.submodule_search_locations or []) if spec else []:
            path = os.path.join(folder, "_triton_ctypes_helper.py")
            if os.path.isfile(path):
                file_spec = importlib.util.spec_from_file_location(name, path)
                module = importlib.util.module_from_spec(file_spec)
                file_spec.loader.exec_module(module)
                sys.modules[name] = module
                break
    return sys.modules.get(name)


def _start_driver() -> None:
    refusals = _refusals()
    helper = None if refusals is None else _helper()
    if helper is None:
        _build_driver()
    else:
        helper.start_driver(refusals, _build_driver)


def _load_kernel_compiler() -> None:
    import torch  # noqa: PLC0415

    if getattr(torch.version, "hip", None):
        from triton.backends.amd import compiler  # noqa: PLC0415

        path, load = (
            getattr(compiler, n, None) for n in ("get_amd_codegen_path", "_load_amd_codegen")
        )
        if path is not None and load is not None:
            load(path())
        return
    from triton.backends.nvidia import compiler  # noqa: PLC0415

    ask = compiler.get_ptxas_version
    for card in range(torch.cuda.device_count()):
        major, minor = torch.cuda.get_device_capability(card)
        # Remembered by Triton, which asks the same for its first kernel.
        ask(major * 10 + minor) if inspect.signature(ask).parameters else ask()


def _ptxas_file(triton_file: str) -> str:
    """The ptxas Triton runs for this PC's newest card, by the same rule as unsloth/_triton_off.py."""
    import torch  # noqa: PLC0415

    folder = os.path.join(os.path.dirname(triton_file), "backends", "nvidia", "bin")
    blackwell = os.path.join(folder, "ptxas-blackwell.exe")
    cards = map(torch.cuda.get_device_capability, range(torch.cuda.device_count()))
    if max(cards, default = (0, 0)) >= (10, 0) and os.path.exists(blackwell):
        return blackwell
    return os.path.join(folder, "ptxas.exe")


def _kernel_compiler_refused() -> BaseException | None:
    """The error if Windows keeps that file from running. It gets up to 30 seconds once per file, not at every start."""
    refusals = _refusals()
    if refusals is None:
        return None
    try:
        from utils.paths.storage_roots import cache_root  # noqa: PLC0415
        mark = os.path.join(str(cache_root()), "triton_compiler_refused")
    except Exception:  # noqa: BLE001
        mark = os.devnull
    import triton  # noqa: PLC0415

    key = f"{triton.__version__} {triton.__file__}"
    try:
        with open(mark, encoding = "utf-8") as fh:
            known = fh.read() == key
    except OSError:
        known = False

    def load() -> None:
        try:
            _load_kernel_compiler()
        except OSError as exc:
            # A refused DLL was asked for again already; a refused program was not.
            if not refusals.is_refusal(exc) or "Smart App Control blocked" in str(exc):
                raise
            refusals._try_again(_load_kernel_compiler, exc, "triton", _ptxas_file(triton.__file__))

    try:
        helper = _helper() if known else None
        with contextlib.nullcontext() if helper is None else helper.without_waiting(refusals):
            load()
    except Exception as exc:  # noqa: BLE001
        if not refusals.came_from_refusal(exc):
            return None
        with contextlib.suppress(OSError):
            os.makedirs(os.path.dirname(mark), exist_ok = True)
            with open(mark, "w", encoding = "utf-8") as fh:
                fh.write(key)
        return exc
    if known:
        with contextlib.suppress(OSError):
            os.remove(mark)
    return None


def _explain(exc: BaseException) -> tuple[str, str]:
    """(what is missing, how to fix it)."""
    if _BLOCKED in str(exc):  # names the file
        return str(exc).rstrip("."), "Wait a while (Windows may allow the file later)"
    if refused_before() or is_refusal(exc):
        return (
            "Windows Smart App Control blocked one of its files",
            "Wait a while (Windows may allow the file later)",
        )
    if sys.platform.startswith("linux"):
        missing = _missing_tool()
        if missing is not None:
            return missing
        broken = _compiler_error()
        if broken is not None:
            return broken, (
                "Repair the C compiler (Ubuntu / WSL: sudo apt install build-essential, "
                "Fedora: sudo dnf install gcc glibc-devel)"
            )
    elif sys.platform == "win32":
        return (
            f"its C toolchain does not work ({type(exc).__name__})",
            "Install Visual Studio Build Tools with the C++ workload",
        )
    return f"{type(exc).__name__}: {str(exc)[:200]}", "Fix that"


def _switch_off(reason: str) -> None:
    global _OFF_REASON
    _OFF_REASON = reason
    # ``import triton`` now raises ImportError, the case every Triton path already handles.
    saved = {n: m for n, m in sys.modules.items() if n == "triton" or n.startswith("triton.")}
    sys.modules.update(dict.fromkeys(("triton", *saved)))  # type: ignore[arg-type]
    # Back at exit, or Triton's library prints leak notices.
    atexit.register(sys.modules.update, saved)
    for name, module in list(sys.modules.items()):
        if module is None or not (name.startswith("core.") or name in _ALSO_ASKED):
            continue
        space = vars(module)
        held = space.get("triton")
        if isinstance(held, types.ModuleType) and held.__name__ == "triton":
            space["triton"] = None
        if "_HAVE_TRITON" in space:
            space["_HAVE_TRITON"] = False
        for key, value in list(space.items()):
            clear = getattr(value, "cache_clear", None)
            if callable(clear) and (
                name == "torch.utils._triton" or any(part in key for part in _STALE_CACHE_NAMES)
            ):
                clear()
    # torch 2.12+ runs some operators (torch.bmm) on Triton kernels of its own.
    try:
        from torch.backends import python_native  # noqa: PLC0415
        python_native.triton.disable()
    except Exception:  # noqa: BLE001 - an older torch, or none of those kernels
        logger.debug("torch has no Triton overrides to switch off", exc_info = True)
    try:
        import torch._dynamo  # noqa: PLC0415

        config = torch._dynamo.config
        config.disable = True
        # torch 2.12+ keeps a set value per thread, and renders run on another one. Not TORCHDYNAMO_DISABLE: the chat
        # and training workers would inherit it.
        entry = getattr(config, "_config", {}).get("disable")
        if hasattr(entry, "env_value_force"):
            entry.env_value_force = True
    except Exception:  # noqa: BLE001
        logger.debug("torch.compile could not be switched off", exc_info = True)


def _too_old_for_smart_app_control() -> str | None:
    """Same rule as unsloth/_triton_off.py, which this process never imports."""
    from utils.code_integrity import smart_app_control_is_on  # noqa: PLC0415

    if not smart_app_control_is_on():
        return None
    try:
        version = importlib.metadata.version("triton-windows")
        if tuple(map(int, version.split(".")[:2])) >= (3, 7):
            return None
    except Exception:  # noqa: BLE001
        return None
    return (
        f"Triton {version} compiles a new library for each kernel, and Windows Smart App Control refuses some of "
        "them (PyTorch 2.12 or newer with triton-windows 3.7 or newer works)"
    )


def _give_up(exc: BaseException, log: logging.Logger) -> None:
    reason, fix = _explain(exc)
    _switch_off(reason)
    log.warning(
        "Triton cannot build GPU kernels on this machine: %s. Pictures and videos still work, only "
        "slower. %s, then restart Studio.",
        reason,
        fix,
    )
    log.debug("Triton could not start", exc_info = exc)


def ensure_triton_builds(log: logging.Logger | None = None) -> bool:
    """Call before a load uses the GPU. False: Triton cannot start a kernel here and is off until Studio restarts.

    Only the helper's build is judged. Out of memory is raised, and an error inside a kernel never gets here."""
    global _CHECKED
    log = log or logger
    if _CHECKED:
        return _OFF_REASON is None
    if not _enabled():
        return True
    with _LOCK:
        if _CHECKED:
            return _OFF_REASON is None
        try:
            import torch  # noqa: PLC0415

            if not torch.cuda.is_available():
                return True  # not latched: nothing was checked
            refused = _too_old_for_smart_app_control()
            if refused is not None:
                _switch_off(refused)
                _CHECKED = True
                log.warning(
                    "Triton stays off: %s. Pictures and videos still render, only slower.", refused
                )
                return False
            off = _off_already()
            if off is not None:
                _switch_off(off)
                log.info("Triton stays off: %s. Restart Studio to try again.", off)
                _CHECKED = True
                return False
            try:
                import triton  # noqa: PLC0415
            except Exception as exc:  # noqa: BLE001
                if not note_refusal(exc):
                    raise
                _give_up(exc, log)
                _CHECKED = True
                return False

            usable = callable(getattr(triton, "jit", None))
        except Exception as exc:  # noqa: BLE001 - no Triton: every path has handled that already
            if _is_out_of_memory(exc):
                raise
            usable = False
        if not usable:
            _CHECKED = True
            return True
        if sys.platform.startswith("linux"):
            from ._linux_cc import ensure_linux_c_compiler  # noqa: PLC0415

            # gcc or clang, else the installer's user-level zig cc: this process never set that one up.
            ensure_linux_c_compiler(log, warn = False)
        try:
            _start_driver()
            refused = _kernel_compiler_refused()
            if refused is not None:
                note_refusal(refused)
                _give_up(refused, log)
        except Exception as exc:  # noqa: BLE001
            if _is_out_of_memory(exc):
                raise
            if note_refusal(exc) or not _repaired_on_windows():
                _give_up(exc, log)
        _CHECKED = True
        return _OFF_REASON is None


def _repaired_on_windows() -> bool:
    """clang-cl without the CRT headers: ``crt_headers_reachable`` may switch to the bundled TinyCC."""
    if sys.platform != "win32":
        return False
    try:
        from ._msvc_env import crt_headers_reachable  # noqa: PLC0415

        if not crt_headers_reachable():
            return False
        _build_driver()
        return True
    except Exception as exc:  # noqa: BLE001
        if _is_out_of_memory(exc):
            raise
        note_refusal(exc)
        return False
