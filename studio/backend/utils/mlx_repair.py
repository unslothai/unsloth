# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Best-effort MLX self-heal for Apple Silicon. On macOS, Unsloth enables Train/Export only when the MLX training/export stack is usable (see utils.hardware.hardware.detect_hardware -> CHAT_ONLY). MLX is pulled only transitively via unsloth-zoo, and a resolver backtrack (mlx-vlm -> transformers>=5 vs the single-env transformers pin) can silently drop it, leaving Train/Export greyed out after a reinstall/update, so this reinstalls mlx by name on a background thread and re-detects, reopening the gate without a manual `unsloth studio update`. The install mirrors the main Apple Silicon installer (install_python_stack.py): it points UV_OVERRIDE at overrides-darwin-arm64.txt so the resolver keeps the Unsloth transformers pin AND installs a current mlx-vlm, and it requires the same minimum versions unsloth-zoo declares so a backtracked old mlx-vlm (which still imports but breaks VLM Train/Export) is never accepted as healthy. Mirrors the runtime backend self-heal already used for causal-conv1d (core.training.worker._ensure_causal_conv1d_fast_path): default-on, best-effort, opt out with UNSLOTH_DISABLE_MLX_AUTOREPAIR=1."""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import structlog

from utils.uv_path_safety import uv_safe_path

logger = structlog.get_logger(__name__)

DISABLE_ENV_VAR = "UNSLOTH_DISABLE_MLX_AUTOREPAIR"
_UNRESOLVED_PYTHON_MARKER = "No virtual environment or system Python installation found"
_MLX_MIN_VERSIONS = {"mlx": "0.22.0", "mlx-lm": "0.31.2", "mlx-vlm": "0.4.4"}
_MLX_PACKAGE_NAMES = tuple(_MLX_MIN_VERSIONS)
_MLX_RUNTIME_IMPORTS = ("mlx.core", "mlx_lm", "mlx_lm.sample_utils", "mlx_vlm")
_MLX_INSTALL_SPECS = {
    "mlx": "==0.33.0",
    "mlx-lm": ">=0.31.3,<=0.32.2",
    "mlx-vlm": ">=0.6.4,<=0.8.6",
}
_MLX_FALLBACK_SPEC = "==0.32.5"


def _mlx_spec() -> str:
    try:
        major = int(platform.mac_ver()[0].split(".", 1)[0])
    except ValueError:
        major = 0
    return (
        _MLX_INSTALL_SPECS["mlx"]
        if sys.version_info >= (3, 11) and major >= 15
        else _MLX_FALLBACK_SPEC
    )


MLX_PACKAGES = tuple(
    f"{name}{_mlx_spec() if name == 'mlx' else spec}" for name, spec in _MLX_INSTALL_SPECS.items()
)


_APPLE_SILICON_MARKERS = {"extra": "mlx", "sys_platform": "darwin", "platform_machine": "arm64"}


def _marker_applies(requirement) -> bool:
    try:
        return requirement.marker is None or requirement.marker.evaluate(_APPLE_SILICON_MARKERS)
    except Exception:  # noqa: BLE001 - a marker this packaging cannot evaluate
        return False


def _zoo_declared_specifier(package: str) -> str:
    try:
        from importlib.metadata import requires
    except ImportError:  # pragma: no cover - importlib.metadata is stdlib on every supported Python
        return ""
    try:
        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name
    except ImportError:
        return ""
    try:
        declared = requires("unsloth_zoo") or ()
    except Exception:
        return ""
    wanted = canonicalize_name(package)
    for raw in declared:
        try:
            requirement = Requirement(raw)
        except Exception:
            continue
        if (
            canonicalize_name(requirement.name) == wanted
            and str(requirement.specifier)
            and _marker_applies(requirement)
        ):
            return str(requirement.specifier)
    return ""


def _mlx_minimum(name: str) -> str:
    minimum = _MLX_MIN_VERSIONS[name]
    declared = _zoo_declared_specifier(name)
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
        for spec in SpecifierSet(declared):
            if spec.operator in (">=", "==", "~=") and Version(spec.version) > Version(minimum):
                minimum = spec.version
    except Exception:
        pass
    return minimum


def _follows_zoo_mlx_pin(declared: str) -> bool:
    if not declared.startswith("==") or any(c in declared for c in ",*"):
        return False
    try:
        from packaging.version import Version
        return Version(declared[2:].strip()) >= Version("0.32.3")
    except Exception:
        return False


def _install_packages() -> tuple[str, ...]:
    packages = []
    for name, spec in _MLX_INSTALL_SPECS.items():
        declared = _zoo_declared_specifier(name)
        if name == "mlx":
            packages.append(f"{name}{declared if _follows_zoo_mlx_pin(declared) else _mlx_spec()}")
        else:
            packages.append(f"{name}{spec},{declared}" if declared else f"{name}{spec}")
    return tuple(packages)


_MLX_REINSTALL_ARGS = tuple(
    arg for name in _MLX_PACKAGE_NAMES for arg in ("--reinstall-package", name)
)
_MLX_UPGRADE_ARGS = tuple(arg for name in _MLX_PACKAGE_NAMES for arg in ("--upgrade-package", name))
# Wheels only: an sdist's build backend would run arbitrary code in this unattended install.
_ONLY_BINARY_ARG = "--only-binary=:all:"
# Keeps secrets and package-source or cache-dir redirects out of an install nobody confirms.
_MLX_ENV_ALLOWLIST = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "TMPDIR",
        "TMP",
        "TEMP",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "all_proxy",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "UV_SYSTEM_CERTS",
        "UV_NATIVE_TLS",
    }
)
_REPAIR_TIMEOUT_S = 900

_attempted = False
_attempted_lock = threading.Lock()
_repair_thread: Optional[threading.Thread] = None
_repair_started_at: Optional[float] = None
_WORKER_BUDGET_S = _REPAIR_TIMEOUT_S + 300
_repair_clock = time.monotonic
_environment_mutated = False
_chat_only_repair_failed = False


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
        return True
    except Exception:
        return False


_BLOCKER_PART_CAP = 80
_BLOCKER_LINE_CAP = 200


def _bounded(text: str, cap: int = _BLOCKER_PART_CAP) -> str:
    folded = " ".join(str(text).split())
    if len(folded) > cap:
        folded = folded[: cap - 3].rstrip() + "..."
    return folded


def _one_line(exc: BaseException) -> str:
    return _bounded(str(exc))


def _mlx_runtime_import_blocker() -> Optional[str]:
    for module in _MLX_RUNTIME_IMPORTS:
        try:
            importlib.import_module(module)
        except Exception as exc:
            return f"{module} does not import ({type(exc).__name__}: {_one_line(exc)})"
    return None


def _mlx_runtime_imports_available() -> bool:
    return _mlx_runtime_import_blocker() is None


def _mlx_version_blockers() -> list[str]:
    try:
        from importlib.metadata import PackageNotFoundError
        from importlib.metadata import version as _dist_version

        from packaging.version import Version
    except Exception as exc:
        return [f"the version check could not run ({type(exc).__name__}: {_one_line(exc)})"]
    blockers: list[str] = []
    for name in _MLX_MIN_VERSIONS:
        minimum = _mlx_minimum(name)
        try:
            installed = _dist_version(name)
        except PackageNotFoundError:
            blockers.append(f"{name} is not installed (needs >={minimum})")
            continue
        except Exception as exc:
            blockers.append(f"{name} could not be read ({type(exc).__name__}: {_one_line(exc)})")
            continue
        try:
            if Version(installed) < Version(minimum):
                blockers.append(f"{name} {_bounded(installed)} is older than {minimum}")
        except Exception as exc:
            blockers.append(
                f"{name} {_bounded(installed)} is unreadable "
                f"({type(exc).__name__}: {_one_line(exc)})"
            )
    return blockers


def _mlx_versions_satisfy_minimums() -> bool:
    return not _mlx_version_blockers()


def mlx_stack_blockers() -> list[str]:
    versions = _mlx_version_blockers()
    if versions:
        return [_bounded(line, _BLOCKER_LINE_CAP) for line in versions]
    blocker = _mlx_runtime_import_blocker()
    return [_bounded(blocker, _BLOCKER_LINE_CAP)] if blocker else []


def mlx_stack_available() -> bool:
    if not _mlx_versions_satisfy_minimums():
        return False
    return _mlx_runtime_imports_available()


def mlx_repair_in_flight() -> bool:
    if os.environ.get(DISABLE_ENV_VAR) == "1":
        return False
    if not is_apple_silicon():
        return False
    with _attempted_lock:
        attempted, thread, started_at = _attempted, _repair_thread, _repair_started_at
    if not attempted:
        return True
    if thread is None or not thread.is_alive():
        return False
    if started_at is not None and _repair_clock() - started_at >= _WORKER_BUDGET_S:
        return False
    return True


def mlx_repair_started() -> bool:
    with _attempted_lock:
        return _attempted


_UV_NAME = "uv.exe" if os.name == "nt" else "uv"


def _uv_executable() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / _UV_NAME,
        Path.home() / ".cargo" / "bin" / _UV_NAME,
        Path("/opt/homebrew/bin/uv"),
        Path("/usr/local/bin/uv"),
    ):
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        except OSError:
            continue
    return None


def _venv_root() -> str | None:
    if sys.prefix == sys.base_prefix:
        return None
    try:
        if (Path(sys.prefix) / "pyvenv.cfg").is_file():
            return sys.prefix
    except OSError:
        pass
    return None


def _uv_install_cmd(*args: str) -> list[str] | None:
    uv = _uv_executable()
    if not uv:
        return None
    return [uv, "pip", "install", "--python", sys.executable, *args]


def _mlx_install_env() -> dict[str, str]:
    """Minimal, allowlisted environment for the unattended mlx install. The self-heal runs without confirmation on the default startup path, so it forwards only the variables uv genuinely needs (see _MLX_ENV_ALLOWLIST) instead of the full Unsloth environment: secrets and package-source redirects in os.environ are dropped so a malicious resolver-selected artifact cannot read Unsloth secrets or be steered to a hostile index. Mirror the main installer (install_python_stack.py) by pointing UV_OVERRIDE at overrides-darwin-arm64.txt, which keeps mlx-vlm/mlx-lm on the Unsloth Transformers floor: without it, uv keeps the Unsloth transformers pin only by silently backtracking mlx-vlm to an old, unsupported version (uv honours UV_OVERRIDE; plain pip ignores it, so the transformers constraint below is the pip-path safety net). We set UV_OVERRIDE ourselves, so a poisoned one in the process env is ignored. VIRTUAL_ENV is set from sys.prefix rather than forwarded from os.environ, for the same reason: it names the environment uv must install into, and taking it from the process env would let a caller redirect the install elsewhere. It does NOT rescue a venv whose bin/python has stopped resolving: an explicit --python outranks VIRTUAL_ENV, so uv reports the same unresolved-interpreter error either way, and nothing passable to `uv pip install` recovers that state, since --target and --prefix do exit 0 but resolve against whatever ambient interpreter uv finds and write a wrong-ABI or off-sys.path install, which is worse than staying chat-only because it defeats the mlx_stack_available() gate. That case is detected and reported instead: see the _UNRESOLVED_PYTHON_MARKER branch in attempt_mlx_repair."""
    env = {key: os.environ[key] for key in _MLX_ENV_ALLOWLIST if key in os.environ}
    if (venv_root := _venv_root()) is not None:
        env["VIRTUAL_ENV"] = venv_root
    override = (
        Path(__file__).resolve().parents[1]
        / "requirements"
        / "single-env"
        / "overrides-darwin-arm64.txt"
    )
    if override.is_file():
        env.setdefault("UV_OVERRIDE", uv_safe_path(override))
    return env


def _transformers_constraint_args() -> tuple[list[str], str | None]:
    """Pin so mlx install can't upgrade after import transformers."""
    from importlib.metadata import version as _dist_version

    pins = []
    for name in ("transformers", "datasets"):
        try:
            pins.append(f"{name}=={_dist_version(name)}\n")
        except Exception:
            if name == "datasets":
                pins.append("datasets<5.0.0\n")
    if not pins:
        return [], None
    fd, path = tempfile.mkstemp(prefix = "mlx_repair_", suffix = ".txt")
    with os.fdopen(fd, "w", encoding = "utf-8") as fh:
        fh.writelines(pins)
    return ["--constraint", path], path


def attempt_mlx_repair(*, timeout: int = _REPAIR_TIMEOUT_S) -> bool:
    global _environment_mutated
    constraint_path = None
    try:
        constraint_args, constraint_path = _transformers_constraint_args()
        packages = _install_packages()
        cmd = _uv_install_cmd(
            *_MLX_UPGRADE_ARGS,
            _ONLY_BINARY_ARG,
            *_MLX_REINSTALL_ARGS,
            *constraint_args,
            *packages,
        )
        if cmd is None:
            logger.warning(
                "MLX self-heal requires uv so Unsloth can apply dependency overrides; "
                "staying chat-only. Run `unsloth studio update` to restore uv."
            )
            return False
        logger.info("MLX self-heal: installing %s", ", ".join(packages))
        _environment_mutated = True
        result = subprocess.run(
            cmd,
            env = _mlx_install_env(),
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = timeout,
        )
    except subprocess.TimeoutExpired:
        logger.warning("MLX self-heal timed out after %ss; staying chat-only", timeout)
        return False
    except Exception as exc:  # pragma: no cover - environment dependent
        logger.warning("MLX self-heal could not start: %s", exc)
        return False
    finally:
        if constraint_path and os.path.exists(constraint_path):
            try:
                os.remove(constraint_path)
            except OSError:
                pass
    if result.returncode != 0:
        tail = (result.stdout or "")[-2000:]
        if _UNRESOLVED_PYTHON_MARKER in (result.stdout or ""):
            _environment_mutated = False
            logger.warning(
                "MLX self-heal could not use the Unsloth environment at %s: uv did not "
                "recognise it as a virtual environment. This usually means the venv's "
                "bin/python points at an interpreter that has since been upgraded or "
                "removed. Train/Export stay disabled until the environment is rebuilt: "
                "run `unsloth studio update`. uv said:\n%s",
                _venv_root() or sys.prefix,
                tail,
            )
            return False
        logger.warning("MLX self-heal failed (staying chat-only):\n%s", tail)
        return False
    importlib.invalidate_caches()
    if not mlx_stack_available():
        logger.warning(
            "MLX self-heal produced an incomplete or too-old MLX stack "
            "(need %s); staying chat-only.",
            ", ".join(f"{name}>={_mlx_minimum(name)}" for name in _MLX_MIN_VERSIONS),
        )
        return False
    return True


def _run_repair_and_redetect(epoch: Optional[int] = None) -> None:
    repaired = attempt_mlx_repair()
    try:
        from utils.hardware import hardware as hw
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("MLX self-heal could not import hardware detection: %s", exc)
        return
    if not repaired and not _environment_mutated:
        _settle_a_chat_only_install(hw)
        return
    try:
        with hw.owning_detection_epoch(epoch):
            hw.detect_hardware()
        if epoch is not None and hw.current_detection_epoch() != epoch:
            hw.detect_hardware()
        if repaired:
            logger.info(
                "MLX self-heal succeeded (reload the page). chat_only=%s",
                hw.CHAT_ONLY,
            )
        else:
            logger.info(
                "MLX self-heal installed but the stack is still unusable; re-measured so "
                "the reason matches what is now on disk: %s",
                hw.CHAT_ONLY_DETAIL,
            )
            _settle_a_chat_only_install(hw)
    except Exception as exc:  # pragma: no cover - defensive
        if not repaired:
            _settle_a_chat_only_install(hw)
        logger.warning("MLX installed but hardware re-detection failed: %s", exc)


def _settle_a_chat_only_install(hw) -> None:
    global _chat_only_repair_failed
    if not _installed_without_torch():
        return
    _chat_only_repair_failed = True
    if hw.settle_the_no_torch_verdict(hw.current_detection_epoch()):
        logger.info(
            "MLX self-heal could not restore MLX on a Chat only install; MLX models will not "
            "load until it succeeds (it retries after a restart, once hardware is detected)."
        )


def _installed_without_torch() -> bool:
    try:
        from studio.install_manifest import recorded_no_torch
        return recorded_no_torch() is True
    except Exception:
        return False


def start_mlx_autorepair_if_needed() -> bool:
    global _attempted, _repair_thread, _repair_started_at
    if not is_apple_silicon():
        return False
    from utils.hardware import hardware as _hw

    no_torch = _installed_without_torch()
    opted_out = os.environ.get(DISABLE_ENV_VAR) == "1"
    if (opted_out or no_torch) and not _hw.verdict_blames_the_mlx_stack():
        return False
    epoch = _hw.current_detection_epoch()
    if mlx_stack_available():
        if _hw.overturn_the_mlx_verdict(epoch):
            logger.info(
                "MLX stack measures usable after the warm, against a chat-only verdict "
                "from before it; re-detected. Train/Export are back (reload the page)."
            )
        return False
    if opted_out:
        if no_torch and _hw.settle_the_no_torch_verdict(epoch):
            logger.info(
                "MLX stack measures unusable on a --no-torch install; Train/Export stay "
                "off by request. Reinstall without --no-torch to enable them."
            )
        return False

    if _chat_only_repair_failed:
        _hw.settle_the_no_torch_verdict(epoch)
        return False
    with _attempted_lock:
        if _attempted:
            return False
        _attempted = True
        _repair_thread = threading.Thread(
            target = _run_repair_and_redetect,
            args = (epoch,),
            daemon = True,
            name = "mlx-autorepair",
        )
        _repair_started_at = _repair_clock()
        _repair_thread.start()
    logger.warning(
        "Apple Silicon without a usable MLX stack; attempting a one-time background "
        "reinstall of mlx/mlx-lm/mlx-vlm. "
        "Set %s=1 to disable.",
        DISABLE_ENV_VAR,
    )
    return True
