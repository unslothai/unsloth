# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Checks once per process that Triton can build its C helper; if not, Triton paths take their plain code."""

from __future__ import annotations

import atexit
import contextlib
import importlib.metadata
import importlib.util
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import types

logger = logging.getLogger(__name__)

GUARD_ENV = "UNSLOTH_TRITON_GUARD"
# Set when Windows refused Triton, here or in unsloth/torch_native_fallback.py; child processes inherit it.
REFUSED_ENV = "UNSLOTH_TRITON_REFUSED"
_BLOCKED = "Windows Smart App Control blocked"  # must match unsloth/_windows_refused_libraries.py
_STILL_WORKS = (
    "Pictures and videos still work, only slower, with Precision (Advanced settings) on Auto: a fixed FP8 may "
    "not load now"
)

# torch's inductor refuses older cards (GTX 900 / 10): GPUTooOldForTriton.
TRITON_MIN_CAPABILITY = (7, 0)

_RADEON_REPAIR = "_studio_triton_dual_issue"

_LOCK = threading.Lock()
_CHECKED = False
_OFF_REASON: str | None = None
_NOTICE: str | None = None
_COMMAND: str | None = None

# Memoised answers that may predate the check.
_STALE_CACHE_NAMES = ("kernel", "triton", "toolchain", "torch_compile_runtime")
# These also remember whether Triton is there; torchao asks torch, then imports it.
_ALSO_ASKED = ("torch.utils._triton", "transformers.utils.import_utils")


def triton_off_reason() -> str | None:
    if _OFF_REASON is not None or not _enabled():
        return _OFF_REASON
    return _too_old_for_smart_app_control() or _off_already()


def slower_status() -> dict[str, str | None]:
    return {"slower_notice": _NOTICE, "slower_command": _COMMAND}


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


def card_below_triton(index: int | None = None) -> str | None:
    try:
        import torch  # noqa: PLC0415

        if getattr(torch.version, "hip", None):
            return None
        major, minor = torch.cuda.get_device_capability(index)[:2]
        if (major, minor) >= TRITON_MIN_CAPABILITY:
            return None
        name = torch.cuda.get_device_name(index)
    except Exception:  # noqa: BLE001
        return None
    lowest = ".".join(map(str, TRITON_MIN_CAPABILITY))
    return f"{name} has compute capability {major}.{minor}, and Triton needs {lowest} or newer"


def _off_for_the_card(
    ordinal: int | None,
    log: logging.Logger,
    media: str | None = None,
    replaces: bool = False,
) -> bool:
    global _CHECKED
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    count = torch.cuda.device_count()
    too_old = card_below_triton(ordinal) if count else None
    if too_old is None:
        return False
    if _CHECKED and (replaces or _another_model_uses_triton(media)):
        return False
    _switch_off(too_old)
    _CHECKED = True
    newer = any(card_below_triton(i) is None for i in range(count))
    log.info(
        "Triton and torch.compile stay off: %s. Pictures and videos still work, only slower.%s",
        too_old,
        " Restart Studio before using the newer card again." if newer else "",
    )
    return True


_MEDIA_BACKENDS = {
    "image": ("core.inference.diffusion", "_diffusion_backend"),
    "video": ("core.inference.video", "_backend"),
}


def _another_model_uses_triton(media: str | None) -> bool:
    """Without Triton a loaded model still renders, only slower, so a load beside it leaves Triton on."""
    for kind, (home, name) in _MEDIA_BACKENDS.items():
        backend = getattr(sys.modules.get(home), name, None)
        if media is None or kind == media or backend is None:
            continue
        # Read without the backend's lock: a load may hold it for minutes.
        for model in (backend._state, backend._loading):
            if (
                model is not None
                and getattr(model, "error", None) is None
                and getattr(model, "engine", None) != "sd_cpp"
            ):
                return True
    return False


def card_after_unload(log: logging.Logger, ordinal: int | None, media: str) -> None:
    if _CHECKED:
        ensure_triton_builds(log, ordinal, media)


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
    """Raises when no kernel could start."""
    from triton.runtime import driver  # noqa: PLC0415

    utils = getattr(driver.active, "utils", None)
    # Triton before 3.7 compiles C for every new kernel, so a cached helper is no proof.
    if sys.platform.startswith("linux") and utils is not None and not hasattr(utils, "launch"):
        from ._linux_cc import compiler_is_pending  # noqa: PLC0415
        if compiler_is_pending():
            subprocess.run([os.environ["CC"], "--version"], stdout = subprocess.DEVNULL)
        if _missing_tool() is not None:
            raise RuntimeError("Triton compiles C code for every new kernel")


def _load_triton_compiler() -> None:
    """Loads Triton's circular imports before a load's threads can meet there (_DeadlockError or ImportError)."""
    for _ in range(3):
        try:
            import triton.compiler.code_generator  # noqa: F401, PLC0415
            return
        except Exception as exc:  # noqa: BLE001
            if _is_out_of_memory(exc):
                raise
            logger.debug("Triton's compiler modules did not load: %r", exc)


def _missing_tool() -> tuple[str, str] | None:
    from ._linux_cc import (  # noqa: PLC0415
        compiler_is_pending,
        python_headers_present,
        system_c_compiler,
    )

    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    cc = None if compiler_is_pending() else system_c_compiler()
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


def _package_specs() -> list[str]:
    if sys.platform == "win32":
        from ._msvc_env import _triton_windows_spec  # noqa: PLC0415
        return [_triton_windows_spec()]
    try:
        for line in importlib.metadata.requires("torch") or ():
            spec = line.split(";")[0].strip()
            if re.match(r"(pytorch-)?triton\b", spec):
                return [*_rocm_index(spec), spec]
    except Exception:  # noqa: BLE001
        logger.debug("torch's own requirement could not be read", exc_info = True)
    return ["triton"]


def _rocm_index(spec: str) -> list[str]:
    """PyPI has no Triton for the ROCm builds of torch."""
    rocm = re.search(r"\+rocm(\d+\.\d+)(\.[1-9]\d*)?", importlib.metadata.version("torch"))
    if rocm is None:
        return []
    if re.search(r"\+.*rocm", spec):
        if tuple(map(int, rocm[1].split("."))) >= (7, 13):
            return ["--index-url", "https://repo.amd.com/rocm/whl-multi-arch/"]
        release = rocm[1] + (rocm[2] or "")
        return ["--find-links", f"https://repo.radeon.com/rocm/manylinux/rocm-rel-{release}/"]
    return ["--index-url", f"https://download.pytorch.org/whl/rocm{rocm[1]}"]


def _shell_line(parts: list[str]) -> str:
    if sys.platform != "win32":
        return shlex.join(parts)
    line = " ".join(f'"{part}"' if re.search(r"[^\w.:/\\=-]", part) else part for part in parts)
    # PowerShell runs a quoted program only after its call operator.
    return f"& {line}" if line.startswith('"') else line


def _uv() -> str | None:
    try:
        from utils.mlx_repair import _uv_executable, uv_for_a_users_shell  # noqa: PLC0415
        return uv_for_a_users_shell(_uv_executable())
    except Exception:  # noqa: BLE001 - a hint must never raise
        logger.debug("uv could not be looked up", exc_info = True)
        return None


def _install_command(*flags: str) -> str:
    """For Studio's own environment, which uv makes without pip."""
    uv = _uv()
    python = sys.executable or "python"
    if uv is None and importlib.util.find_spec("pip") is not None:
        head = [python, "-m", "pip", "install"]
    else:
        head = [uv or "uv", "pip", "install", "--python", python]
    return _shell_line([*head, *flags, *_package_specs()])


def _explain_import(exc: BaseException) -> tuple[str, str, str]:
    if isinstance(exc, ModuleNotFoundError) and exc.name == "triton":
        return "the triton package is not installed", "Install it", _install_command()
    return (
        f"the triton package cannot be imported ({type(exc).__name__}: {str(exc)[:200]})",
        "Install it again",
        _install_command("--force-reinstall"),
    )


def refusal_fix() -> str:
    if importlib.util.find_spec("unsloth_triton_helper") is None:
        return (
            "Run `unsloth studio update` in a terminal: it installs Unsloth's signed Triton helper, which Windows "
            "allows"
        )
    return "Wait a while (Windows may allow the file later)"


def precision_blocked_reason() -> str | None:
    reason = triton_off_reason()
    if reason is None:
        return None
    fix = f". {refusal_fix()}, then restart Studio" if refused_before() else ""
    return f"it needs Triton, which is off here ({reason}){fix}"


def _hide_mslk(saved: dict) -> None:
    """mslk imports Triton at the top, and importing torchao (so every pipeline) or xformers imports mslk."""
    if "mslk" in sys.modules and "torchao" in sys.modules:
        return
    saved.update({n: m for n, m in sys.modules.items() if n == "mslk" or n.startswith("mslk.")})
    for name in ("mslk", *(n for n in saved if n.startswith("mslk."))):
        sys.modules[name] = None  # type: ignore[assignment]
    from ._torchao_stub import hide_xformers_built_for_another_torch  # noqa: PLC0415

    hide_xformers_built_for_another_torch()


def _switch_off(reason: str) -> None:
    global _OFF_REASON
    _OFF_REASON = reason
    # ``import triton`` now raises ImportError, the case every Triton path already handles.
    saved = {n: m for n, m in sys.modules.items() if n == "triton" or n.startswith("triton.")}
    sys.modules.update(dict.fromkeys(("triton", *saved)))  # type: ignore[arg-type]
    _hide_mslk(saved)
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
        # Transformers 4 keeps the answer in a variable; in core.* the name is a function.
        if space.get("_triton_available") is True:
            space["_triton_available"] = False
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
        # torch 2.12+ keeps a set value per thread, so force it; TORCHDYNAMO_DISABLE would leak into child workers.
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


def _give_up(
    exc: BaseException,
    log: logging.Logger,
    explain = _explain,
) -> None:
    global _NOTICE, _COMMAND
    reason, fix, *command = explain(exc)
    _switch_off(reason)
    if command:
        _COMMAND = command[0]
        fix = f"{fix}: {_COMMAND}"
    _NOTICE = f"Triton cannot build GPU kernels here: {reason}. {fix}, then restart Studio."
    log.warning(
        "Triton cannot build GPU kernels on this machine: %s. %s. %s, then restart Studio.",
        reason,
        _STILL_WORKS,
        fix,
    )
    log.debug("Triton could not start", exc_info = exc)


def repair_radeon_kernels(log: logging.Logger | None = None) -> bool:
    """Triton's kernels can crash or return wrong numbers on gfx110x / gfx115x cards: see unsloth/_triton_dual_issue.py."""
    try:
        import torch  # noqa: PLC0415

        if torch.version.hip is None:
            return False
        try:
            import triton  # noqa: F401, PLC0415
        except ImportError:  # PyTorch for Radeon on Windows comes without it: nothing to repair
            return False
        archs = []
        for index in range(torch.cuda.device_count()):
            with contextlib.suppress(Exception):  # an unreadable card must not hide the others
                archs.append(getattr(torch.cuda.get_device_properties(index), "gcnArchName", ""))
        module = sys.modules.get("unsloth._triton_dual_issue") or sys.modules.get(_RADEON_REPAIR)
        if module is None:
            # By its path: `import unsloth` would change PyTorch for pictures and videos.
            root = importlib.util.find_spec("unsloth").submodule_search_locations[0]
            path = os.path.join(root, "_triton_dual_issue.py")
            spec = importlib.util.spec_from_file_location(_RADEON_REPAIR, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[_RADEON_REPAIR] = module
        if not any(map(module.affected_arch, archs)) or not module.install():
            return False
        module.install_in_torch_compile(archs)
        return True
    except Exception as exc:  # noqa: BLE001 - the kernels then run as Triton makes them
        if _is_out_of_memory(exc):
            raise
        (log or logger).warning("Radeon: Triton's kernels run without Unsloth's repair (%r).", exc)
        return False


def ensure_triton_builds(
    log: logging.Logger | None = None,
    ordinal: int | None = None,
    media: str | None = None,
    replaces: bool = False,
) -> bool:
    global _CHECKED, _NOTICE
    log = log or logger
    if _OFF_REASON is not None:
        return False
    if not _enabled():
        repair_radeon_kernels(log)
        return True
    with _LOCK:
        if _OFF_REASON is not None:
            return False
        if _CHECKED:
            return not _off_for_the_card(ordinal, log, media, replaces)
        try:
            import torch  # noqa: PLC0415

            if not torch.cuda.is_available():
                return True  # not latched: nothing was checked
            refused = _too_old_for_smart_app_control()
            if refused is not None:
                _switch_off(refused)
                _NOTICE = f"Triton stays off: {refused}."
                _CHECKED = True
                log.warning("Triton stays off: %s. %s.", refused, _STILL_WORKS)
                return False
            off = _off_already()
            if off is not None:
                _switch_off(off)
                if refused_before():
                    _NOTICE = f"Triton stays off: {off}. {refusal_fix()}, then restart Studio."
                log.info(
                    "Triton stays off: %s. %s. Restart Studio to try again.", off, _STILL_WORKS
                )
                _CHECKED = True
                return False
            if _off_for_the_card(ordinal, log):
                return False
            try:
                import triton  # noqa: PLC0415
            except Exception as exc:  # noqa: BLE001
                if _is_out_of_memory(exc):
                    raise
                # torch.compile on a GPU raises TritonMissing at the first call, not every caller catches that
                _give_up(exc, log, _explain if note_refusal(exc) else _explain_import)
                _CHECKED = True
                return False

            usable = callable(getattr(triton, "jit", None))
        except Exception as exc:  # noqa: BLE001
            if _is_out_of_memory(exc):
                raise
            usable = False
        if not usable:
            _CHECKED = True
            return True
        _load_triton_compiler()
        repair_radeon_kernels(log)
        from utils.torch_native_fallback import triton_without_compiler  # noqa: PLC0415

        triton_without_compiler()  # first: it would drop a compiler that is still to be downloaded
        if sys.platform.startswith("linux"):
            from ._linux_cc import ensure_linux_c_compiler  # noqa: PLC0415
            ensure_linux_c_compiler(log, warn = False)
        try:
            _build_driver()
            if sys.platform.startswith("linux"):
                from utils.torch_native_fallback import triton_works_now  # noqa: PLC0415
                triton_works_now()
        except Exception as exc:  # noqa: BLE001
            if _is_out_of_memory(exc):
                raise
            if note_refusal(exc) or not _repaired_on_windows():
                _give_up(exc, log)
        _CHECKED = True
        return _OFF_REASON is None


def _repaired_on_windows() -> bool:
    """crt_headers_reachable may switch CC to the bundled TinyCC."""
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
