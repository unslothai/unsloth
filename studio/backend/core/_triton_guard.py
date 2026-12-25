# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One check per process that Triton can build its C helper here; if it cannot, every Triton path takes its plain code.

No kernel starts without that helper (``cuda_utils`` / ``hip_utils``, built with the C compiler and Python.h, then
cached on disk), so the check is work the first kernel does anyway."""

from __future__ import annotations

import atexit
import importlib.metadata
import importlib.util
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
# An official (not GGUF) model compiles its INT8 or FP8 transformer, so a fixed choice is refused without Triton.
_STILL_WORKS = (
    "Pictures and videos still work, only slower, with Precision (Advanced settings) on Auto: a fixed INT8 or FP8 may "
    "not load now"
)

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


def _explain(exc: BaseException) -> tuple[str, str]:
    """(what is missing, how to fix it)."""
    if refused_before() or is_refusal(exc):
        return "Windows Smart App Control blocked one of its files", refusal_fix()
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


def refusal_fix() -> str:
    """How to get Triton back after Windows refused the file it built here."""
    if importlib.util.find_spec("unsloth_triton_helper") is None:
        return (
            "To fix it for good, run `unsloth studio update` in a terminal: it installs Unsloth's signed Triton helper, "
            "which Windows allows"
        )
    return "Wait a while (Windows may allow the file later)"


def precision_blocked_reason() -> str | None:
    """Why a compiled precision (INT8, FP8) cannot load here, or None while Triton is on."""
    reason = triton_off_reason()
    if reason is None:
        return None
    fix = f". {refusal_fix()}, then restart Studio" if refused_before() else ""
    return f"it needs Triton, which is off here ({reason}){fix}"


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
        "Triton cannot build GPU kernels on this machine: %s. %s. %s, then restart Studio.",
        reason,
        _STILL_WORKS,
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
                log.warning("Triton stays off: %s. %s.", refused, _STILL_WORKS)
                return False
            off = _off_already()
            if off is not None:
                _switch_off(off)
                log.info(
                    "Triton stays off: %s. %s. Restart Studio to try again.", off, _STILL_WORKS
                )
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
            _build_driver()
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
