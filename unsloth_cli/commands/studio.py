# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import atexit
import contextlib
import functools
import importlib.util
import hashlib
import hmac
import http.client
import json
import os
import platform
import re
import secrets
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Tuple
import typer
from typer.core import TyperCommand

from unsloth_cli import _studio_deps, _studio_runtime_gate, _studio_stage
from unsloth_cli._argv import _expand_attached_np_short as _expand_attached_np_short
from unsloth_cli._inference import SpeculativeType
from unsloth_cli.commands import _password_prompt
from studio.backend.utils.code_integrity import smart_app_control_is_on
from studio.backend.utils.pid_records import (
    RecordedStart,
    pid_reuse_proven,
    pid_start_matches,
    recorded_start,
)

studio_app = typer.Typer(help = "Unsloth Studio commands.")


def _enable_verbose_access_logs() -> None:
    os.environ["UNSLOTH_STUDIO_ACCESS_LOG_DEDUP_MS"] = "0"
    os.environ["UNSLOTH_STUDIO_ACCESS_LOG_POLL_DEDUP_MS"] = "0"
    os.environ["LOG_LEVEL"] = "DEBUG"


# Root order must stay aligned with storage_roots.studio_root(); shim markers mirror install.ps1.
_CMD_SHIM_MARKERS = (b"unsloth-studio-managed-launcher", b"from unsloth_cli import app")
_CMD_SHIM_MAX_BYTES = 8192


def _looks_like_installer_managed_studio_home(candidate: Path) -> bool:
    # Default POSIX installs keep studio.conf outside the install tree.
    if (candidate / "share" / "studio.conf").is_file() or (
        candidate / "share" / "studio_install_id"
    ).is_file():
        return True
    if platform.system() != "Windows":
        return (candidate / "bin" / "unsloth").is_file()
    if (candidate / "bin" / "unsloth.exe").is_file():
        return True
    return _is_managed_cmd_shim(candidate / "bin" / "unsloth.cmd")


def _is_managed_cmd_shim(path: Path) -> bool:
    try:
        if path.stat().st_size > _CMD_SHIM_MAX_BYTES:
            return False
        body = path.read_bytes()
    except OSError:
        return False
    return all(marker in body for marker in _CMD_SHIM_MARKERS)


# Gives up quietly: the next start or update tries again.
_DELETE_ONCE_FREE = """import os, sys, time
for _ in range(20):
    try:
        os.unlink(sys.argv[1])
    except FileNotFoundError:
        break
    except OSError:
        time.sleep(0.5)"""


def _delete_after_exit(path: Path) -> None:
    # The base interpreter: a python.exe of the venv would look like a running Studio to an update.
    python = getattr(sys, "_base_executable", None) or sys.executable
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    quiet = subprocess.DEVNULL
    with contextlib.suppress(OSError):
        subprocess.Popen(
            [python, "-I", "-c", _DELETE_ONCE_FREE, str(path)],
            stdin = quiet,
            stdout = quiet,
            stderr = quiet,
            creationflags = flags,
        )


def _drop_refused_shim() -> bool:
    """With Smart App Control on, drop unsloth.exe so "unsloth" finds our unsloth.cmd. False if it is in use."""
    shim = STUDIO_HOME / "bin" / "unsloth.exe"
    if not shim.is_file() or not smart_app_control_is_on():
        return True
    if not _is_managed_cmd_shim(shim.with_name("unsloth.cmd")):
        return True
    try:
        shim.unlink(missing_ok = True)
    except OSError:
        return False
    return True


def _resolve_studio_home() -> tuple[Path, bool]:
    override = (os.environ.get("UNSLOTH_STUDIO_HOME") or "").strip()
    if not override:
        override = (os.environ.get("STUDIO_HOME") or "").strip()
    if override:
        try:
            return Path(override).expanduser().resolve(), True
        except (OSError, ValueError):
            return Path(override).expanduser(), True
    # Keeps the CLI on the same root as storage_roots.py.
    master = (os.environ.get("UNSLOTH_HOME") or "").strip()
    if master:
        try:
            candidate = Path(master).expanduser().resolve() / "studio"
        except (OSError, ValueError):
            candidate = Path(master).expanduser() / "studio"
        try:
            legacy = (Path.home() / ".unsloth" / "studio").resolve()
        except (OSError, ValueError):
            legacy = Path.home() / ".unsloth" / "studio"
        # Preserve legacy installs until a managed install exists at the master root.
        if candidate != legacy and not _looks_like_installer_managed_studio_home(candidate):
            if _looks_like_installer_managed_studio_home(legacy):
                return legacy, False
        return candidate, candidate != legacy
    try:
        prefix = Path(sys.prefix).resolve()
        if prefix.name == "unsloth_studio":
            inferred = prefix.parent
            legacy = (Path.home() / ".unsloth" / "studio").resolve()
            if inferred != legacy and _looks_like_installer_managed_studio_home(inferred):
                return inferred, True
    except (OSError, ValueError):
        pass
    return Path.home() / ".unsloth" / "studio", False


STUDIO_HOME, _STUDIO_HOME_IS_CUSTOM = _resolve_studio_home()

MASTER_ROOT_NOTE = ".unsloth-master-root"


def _recorded_master_root() -> Optional[Path]:
    """Master root recorded in this Studio tree, or None. Keep aligned with storage_roots._recorded_master_root()."""
    try:
        recorded = (STUDIO_HOME / "share" / MASTER_ROOT_NOTE).read_text(encoding = "utf-8").strip()
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not recorded:
        return None
    try:
        master = Path(recorded).expanduser().resolve()
        here = STUDIO_HOME.resolve()
        if not (master.is_dir() and (here == master or master in here.parents)):
            return None
        # Decline a note in the legacy tree whatever root it names, like storage_roots._is_legacy_studio_tree.
        try:
            if here == (Path.home() / ".unsloth" / "studio").resolve():
                return None
        except (OSError, RuntimeError, ValueError):
            pass
        return master
    except (OSError, ValueError):
        return None
    return None


def _master_root_llama_dir() -> Optional[Path]:
    """Under UNSLOTH_HOME the runtimes are siblings of studio/, so <studio home>/llama.cpp is one level too deep."""
    master = (os.environ.get("UNSLOTH_HOME") or "").strip()
    if not master:
        return None
    try:
        return Path(master).expanduser().resolve() / "llama.cpp"
    except (OSError, ValueError):
        return Path(master).expanduser() / "llama.cpp"


def _ensure_studio_env_exported() -> None:
    """Called per subcommand rather than at import, so unrelated importers see no env changes."""
    # storage_roots.studio_root() honours UNSLOTH_HOME, so export our root or the backend writes elsewhere.
    if not (os.environ.get("UNSLOTH_HOME") or "").strip():
        _recorded = _recorded_master_root()
        if _recorded is not None:
            os.environ["UNSLOTH_HOME"] = str(_recorded)
    if not _STUDIO_HOME_IS_CUSTOM and not (os.environ.get("UNSLOTH_HOME") or "").strip():
        return
    # Truthy-check, not setdefault: a blank UNSLOTH_STUDIO_HOME= must not win.
    if not (os.environ.get("UNSLOTH_STUDIO_HOME") or "").strip():
        os.environ["UNSLOTH_STUDIO_HOME"] = str(STUDIO_HOME)
    try:
        _legacy_studio = (Path.home() / ".unsloth" / "studio").resolve()
        _is_legacy = STUDIO_HOME.resolve() == _legacy_studio
    except (OSError, ValueError):
        _is_legacy = STUDIO_HOME == (Path.home() / ".unsloth" / "studio")
    # run.py keeps a non-blank UNSLOTH_LLAMA_CPP_PATH, so a wrong export wins everywhere.
    _llama_dir = _master_root_llama_dir()
    if _llama_dir is None:
        _llama_dir = (
            Path.home() / ".unsloth" / "llama.cpp" if _is_legacy else STUDIO_HOME / "llama.cpp"
        )
    if not (os.environ.get("UNSLOTH_LLAMA_CPP_PATH") or "").strip():
        os.environ["UNSLOTH_LLAMA_CPP_PATH"] = str(_llama_dir)


BOOTSTRAP_PASSWORD_FILE = ".bootstrap_password"
DESKTOP_SECRET_FILE = ".desktop_secret"
# Cached raw CLI API key; the full name carries a digest: ".cli_api_key_cli_<digest>".
CLI_API_KEY_FILE_PREFIX = ".cli_api_key_"
DEFAULT_ADMIN_USERNAME = "unsloth"
DESKTOP_SECRET_PREFIX = "desktop-"
API_KEY_PBKDF2_SALT_KEY = "api_key_pbkdf2_salt"
DESKTOP_SECRET_HASH_KEY = "desktop_secret_hash"
DESKTOP_SECRET_CREATED_AT_KEY = "desktop_secret_created_at"
PBKDF2_ITERATIONS = 100_000
_START_API_KEY_MARKER_ENV = "_UNSLOTH_START_API_KEY_MARKER"
_START_TOOLS_DEFAULT_ENV = "_UNSLOTH_START_TOOLS_DEFAULT"
# Marks run()'s re-exec'd child; a marked child still outside the venv must stop, not loop.
_STUDIO_REEXEC_ENV = "_UNSLOTH_STUDIO_REEXEC"
_CLOUDFLARE_INTENT_ENV = "_UNSLOTH_CLOUDFLARE_INTENT"


def _consume_start_api_key_marker_env() -> bool:
    return os.environ.pop(_START_API_KEY_MARKER_ENV, None) == "1"


def _preserve_cloudflare_intent(cloudflare: Optional[bool], secure: bool) -> None:
    if _CLOUDFLARE_INTENT_ENV in os.environ:
        return
    if secure or cloudflare is True:
        intent = "enabled"
    elif cloudflare is False:
        intent = "disabled"
    else:
        intent = "unset"
    os.environ[_CLOUDFLARE_INTENT_ENV] = intent


_PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent


def _should_hide_windows_subprocesses() -> bool:
    if platform.system() != "Windows":
        return False
    try:
        return not sys.stdout.isatty()
    except (AttributeError, OSError, ValueError):
        return True


def _windows_hidden_subprocess_kwargs() -> dict[str, object]:
    if not _should_hide_windows_subprocesses():
        return {}

    kwargs: dict[str, object] = {}
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if create_no_window:
        kwargs["creationflags"] = create_no_window

    startupinfo_factory = getattr(subprocess, "STARTUPINFO", None)
    startf_use_showwindow = getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
    sw_hide = getattr(subprocess, "SW_HIDE", 0)
    if startupinfo_factory is not None and startf_use_showwindow:
        startupinfo = startupinfo_factory()
        startupinfo.dwFlags |= startf_use_showwindow
        startupinfo.wShowWindow = sw_hide
        kwargs["startupinfo"] = startupinfo

    return kwargs


# App Control denies unsloth.exe, so run via python (#8490). Byte-identical to process.rs and install.ps1.
_WINDOWS_CLI_ENTRYPOINT = (
    "import sys, os; sys.path[:1] = [x for x in sys.path[:1] if getattr(sys.flags, 'safe_path', False) or x not in ('', os.getcwd())]; "
    "sys.argv[0] = 'unsloth'; from unsloth_cli import app; sys.exit(app())"
)

# Must match the trampoline's import and sys.path scrub; find_spec passes for an empty unsloth_cli.
_MANAGED_CLI_IMPORT_PROBE = (
    "import sys, os; sys.path[:1] = [x for x in sys.path[:1] if getattr(sys.flags, 'safe_path', False) or x not in ('', os.getcwd())]; "
    "from unsloth_cli import app; sys.exit(0)"
)

# Seconds; covers a cold interpreter start. A timeout means "no verdict", not failure.
_MANAGED_CLI_IMPORT_PROBE_TIMEOUT = 60

# AppLocker 1260, App Control / Smart App Control 4551. Not 577: a bad hash can be a damaged file.
_APPLICATION_CONTROL_WINERRORS = frozenset({1260, 4551})


def _managed_cli_argv(
    python: Path,
    *args: str,
    isolated: bool = False,
) -> List[str]:
    """-X utf8 must be explicit because -I implies -E; isolated mirrors process.rs."""
    flags = ["-X", "utf8", "-I"] if isolated else ["-X", "utf8"]
    return [str(python), *flags, "-c", _WINDOWS_CLI_ENTRYPOINT, *args]


def _is_application_control_block(error: OSError) -> bool:
    return getattr(error, "winerror", None) in _APPLICATION_CONTROL_WINERRORS


@contextlib.contextmanager
def _studio_runtime_launch_guard(*, inherited: bool = False, wait: bool = False):
    guard = _studio_runtime_gate.studio_runtime_launch_guard(
        STUDIO_HOME,
        inherited = inherited,
        wait = wait,
    )
    try:
        acquired = guard.__enter__()
    except _studio_runtime_gate.StudioRuntimeGateBusy:
        typer.echo(
            "Error: Unsloth installation is modifying the managed environment. "
            "Wait for it to finish, then try again.",
            err = True,
        )
        raise typer.Exit(1)
    except OSError as exc:
        typer.echo(f"Error: could not coordinate the Unsloth launch: {exc}", err = True)
        raise typer.Exit(1)

    global _held_launch_guard
    _held_launch_guard = guard
    try:
        yield acquired
    finally:
        _release_studio_runtime_launch_guard()


_held_launch_guard = None


def _release_studio_runtime_launch_guard() -> None:
    """Call only from the thread that took the guard: a Windows mutex has an owner."""
    global _held_launch_guard
    guard, _held_launch_guard = _held_launch_guard, None
    if guard is not None:
        guard.__exit__(None, None, None)


def _stream_for_subprocess(stream):
    """Return None without a real OS fd; Windows needs std handles passed explicitly."""
    if stream is None:
        return None
    try:
        stream.fileno()
    except (AttributeError, OSError, ValueError):
        return None
    return stream


def _display_host_for_bind(run_mod, host: str) -> str:
    return run_mod._display_host_for_bind(host)


def _network_share_host_for_bind(run_mod, host: str) -> str:
    resolver = getattr(run_mod, "_network_share_host_for_bind", None)
    if resolver is None:
        return _display_host_for_bind(run_mod, host)
    return resolver(host)


def _loopback_bind_host_for(host: str) -> str:
    from unsloth_cli._tool_policy import wildcard_loopback_host
    return wildcard_loopback_host(host) or "127.0.0.1"


def _is_wildcard_bind(host: str) -> bool:
    from unsloth_cli._tool_policy import is_wildcard_host
    return is_wildcard_host(host)


def _openable_host_for_bind(run_mod, host: str) -> str:
    """URL host: the LAN address if one resolves, else loopback, never a wildcard bind."""
    share_host = _network_share_host_for_bind(run_mod, host)
    if _is_wildcard_bind(share_host):
        return _loopback_bind_host_for(host)
    return share_host


_SSL_CERTFILE_ENV = "UNSLOTH_STUDIO_SSL_CERTFILE"
_SSL_KEYFILE_ENV = "UNSLOTH_STUDIO_SSL_KEYFILE"


def _tls_pair_from_env(
    ssl_certfile: Optional[Path], ssl_keyfile: Optional[Path]
) -> tuple[Optional[Path], Optional[Path], bool]:
    """Env pair only when neither flag is given; never for the Desktop backend, whose shell talks plain HTTP."""
    if ssl_certfile is not None or ssl_keyfile is not None:
        return ssl_certfile, ssl_keyfile, False
    if os.environ.get("UNSLOTH_STUDIO_DESKTOP_OWNER_KIND", "") == "tauri":
        return None, None, False
    cert = os.environ.get(_SSL_CERTFILE_ENV, "").strip()
    key = os.environ.get(_SSL_KEYFILE_ENV, "").strip()
    return (Path(cert) if cert else None), (Path(key) if key else None), bool(cert or key)


def _require_valid_tls_flags(
    ssl_certfile: Optional[Path],
    ssl_keyfile: Optional[Path],
    *,
    secure: bool,
    cloudflare: Optional[bool],
    from_env: bool = False,
) -> None:
    """Must run before the password gate can change or strip credentials; run_server re-checks the same rules."""
    if ssl_certfile is None and ssl_keyfile is None:
        return
    cert_name, key_name = (
        (_SSL_CERTFILE_ENV, _SSL_KEYFILE_ENV) if from_env else ("--ssl-certfile", "--ssl-keyfile")
    )
    if ssl_certfile is None or ssl_keyfile is None:
        verb = "set" if from_env else "passed"
        typer.echo(f"Error: {cert_name} and {key_name} must be {verb} together.", err = True)
        raise typer.Exit(2)
    if secure or cloudflare:
        typer.echo(
            f"Error: {cert_name}/{key_name} serve HTTPS directly; do not combine them "
            "with --secure or --cloudflare.",
            err = True,
        )
        raise typer.Exit(2)
    import ssl

    try:
        ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(
            str(ssl_certfile.expanduser()), str(ssl_keyfile.expanduser())
        )
    except (OSError, ssl.SSLError) as exc:
        typer.echo(
            f"Error: could not load the TLS certificate and key ({ssl_certfile}, {ssl_keyfile}): {exc}",
            err = True,
        )
        raise typer.Exit(2)


def _require_bind_host(host: str) -> None:
    if isinstance(host, str) and host.strip():
        return
    typer.echo(
        "Error: --host cannot be empty; use 0.0.0.0 to bind every IPv4 interface.",
        err = True,
    )
    raise typer.Exit(2)


def _normalize_wildcard_bind_host(host: str) -> str:
    from unsloth_cli._tool_policy import normalize_wildcard_bind_host
    try:
        return normalize_wildcard_bind_host(host)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err = True)
        raise typer.Exit(2) from None


def _require_unambiguous_ephemeral_bind(host: str, port: int) -> None:
    if port != 0:
        return
    from unsloth_cli._tool_policy import resolved_bind_address_count

    if resolved_bind_address_count(host) <= 1:
        return
    typer.echo(
        "Error: --port 0 cannot be used when --host resolves to multiple bind "
        "addresses; choose an explicit port.",
        err = True,
    )
    raise typer.Exit(2)


def _url_host(host: str) -> str:
    url_host = host.replace("%", "%25")
    return (
        f"[{url_host}]"
        if ":" in url_host and not (url_host.startswith("[") and url_host.endswith("]"))
        else url_host
    )


def _emit_run_cloudflare_notice(
    run_mod, host: str, display_host: str, actual_port: int, secure: bool
) -> None:
    from unsloth_cli._tool_policy import is_external_host

    if not is_external_host(host):
        return
    run_mod._verify_global_reachability(display_host, actual_port)
    run_mod._print_cloudflare_line(
        secure = secure,
        loopback_host = _loopback_bind_host_for(host),
    )


def _is_portable():
    """The portable build this Python belongs to, or None."""
    from studio.backend.utils.portable import portable_build
    return portable_build()


def _studio_venv_python() -> Optional[Path]:
    if platform.system() == "Windows":
        p = STUDIO_HOME / "unsloth_studio" / "Scripts" / "python.exe"
    else:
        p = STUDIO_HOME / "unsloth_studio" / "bin" / "python"
    return p if p.is_file() else None


def _resolved_or_self(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError):  # RuntimeError: symlink loop, Python < 3.13
        return path


def _running_in_studio_venv(venv_dir: Path) -> bool:
    """Compare resolved paths too: shebangs hold the resolved path, so a symlinked venv_dir looped forever."""
    # A portable build has no venv: its own Python runs everything.
    if _is_portable():
        return True
    prefix = Path(sys.prefix)
    for a, b in (
        (prefix, venv_dir),
        (_resolved_or_self(prefix), _resolved_or_self(venv_dir)),
    ):
        a_s = os.path.normcase(str(a))
        b_s = os.path.normcase(str(b)).rstrip(os.sep + (os.altsep or ""))
        if a_s == b_s or a_s.startswith(b_s + os.sep):
            return True
    try:
        return os.path.samefile(prefix, venv_dir)
    except (OSError, ValueError):
        return False


def _managed_cli_site_packages_layout(python: Path) -> bool:
    """Weaker than the import probe: an empty unsloth_cli/ or orphaned dist-info still passes."""
    site_packages = python.parent.parent / "Lib" / "site-packages"
    if (site_packages / "unsloth_cli").is_dir():
        return True
    return any(site_packages.glob("unsloth-*.dist-info"))


def _managed_cli_package_present(python: Path) -> bool:
    """Windows only. Asks the interpreter itself, since this gate fronts the .bootstrap_password strip."""
    if platform.system() != "Windows":
        return False
    try:
        probe = subprocess.run(
            [str(python), "-X", "utf8", "-c", _MANAGED_CLI_IMPORT_PROBE],
            capture_output = True,
            timeout = _MANAGED_CLI_IMPORT_PROBE_TIMEOUT,
            # A non-interactive Windows launch must not flash a console window (#8490).
            **_windows_hidden_subprocess_kwargs(),
        )
    except subprocess.TimeoutExpired:
        # Timeout is not failure: the untimed re-exec could still come up, so check the on-disk layout.
        return _managed_cli_site_packages_layout(python)
    except (OSError, subprocess.SubprocessError):
        # The re-exec runs that same interpreter. Fail closed: the caller strips .bootstrap_password first.
        return False
    return probe.returncode == 0


def _hsa_override_gfx_arch(value: Optional[str]) -> Optional[str]:
    """Keep in sync with _hsa_override_gfx_arch in studio/install_python_stack.py and install.sh."""
    if not value:
        return None
    # [0-9] rather than str.isdigit()/\d, both of which accept non-ASCII digits.
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", value.strip()):
        return None
    major, minor, step = (int(p) for p in value.strip().split("."))
    # Steppings are a single hex nibble; anything wider is not a real target.
    if not (0 <= step <= 15) or major <= 0 or minor > 9:
        return None
    return f"gfx{major}{minor}{step:x}"


def _torch_requires_rocm_metapackage(venv_dir: Path) -> bool:
    """Whether torch resolves via rocm meta-package; generic pytorch.org wheels orphan it."""
    for sp_pattern in ("lib/python*/site-packages", "Lib/site-packages"):
        for sp in venv_dir.glob(sp_pattern):
            for info in sp.glob("torch-*.dist-info"):
                if not re.fullmatch(r"torch-[^-]+\.dist-info", info.name):
                    continue
                metadata = info / "METADATA"
                if not metadata.is_file():
                    continue
                try:
                    text = metadata.read_text(encoding = "utf-8", errors = "replace")
                except OSError:
                    return False
                for line in text.splitlines():
                    if not line.lower().startswith("requires-dist:"):
                        continue
                    # Plain `rocm` and `rocm[libraries,devel]` both count; `rocm-sdk-core` is only a component.
                    if re.search(r"requires-dist:\s*rocm(?![-_a-z0-9])", line, re.IGNORECASE):
                        return True
                return False
    return False


# Read by studio/backend/utils/desktop_shell_env.py, which imports the login shell's ROCm variables.
ROCM_INSTALLED_ARCH_ENV = "UNSLOTH_ROCM_INSTALLED_ARCH"


def _installed_rocm_single_arch(venv_dir: Path) -> Optional[str]:
    """Reads the `rocm` meta-package, because globbing rocm_sdk_libraries_gfx* could match an orphan."""
    # Generic pytorch.org torch wheels orphan `rocm`, which would then name the old family.
    if not _torch_requires_rocm_metapackage(venv_dir):
        return None
    _metadata: Optional[Path] = None
    for sp_pattern in ("lib/python*/site-packages", "Lib/site-packages"):
        for sp in venv_dir.glob(sp_pattern):
            for info in sp.glob("rocm-*.dist-info"):
                # rocm-sdk-* also start "rocm-"; only the bare meta-package arbitrates.
                if (
                    re.fullmatch(r"rocm-[^-]+\.dist-info", info.name)
                    and (info / "METADATA").is_file()
                ):
                    _metadata = info / "METADATA"
                    break
    if _metadata is None:
        return None
    try:
        _text = _metadata.read_text(encoding = "utf-8", errors = "replace")
    except OSError:
        return None
    _families = set()
    for _line in _text.splitlines():
        if not _line.lower().startswith("requires-dist:"):
            continue
        _m = re.search(r"rocm[-_]sdk[-_]libraries[-_]([0-9a-zA-Z]+)", _line)
        if _m:
            _families.add(_m.group(1).lower())
    if len(_families) != 1:
        return None
    _family = _families.pop()
    # Single ISA only: a gfx120x-all family contradicts no override.
    return _family if re.fullmatch(r"gfx[0-9a-f]+", _family) else None


def _clear_hsa_override_contradicting_install(venv_dir: Path) -> Optional[str]:
    """Drop an HSA_OVERRIDE_GFX_VERSION no installed kernel can satisfy (#7331); keyed on the install, not hardware."""
    raw = os.environ.get("HSA_OVERRIDE_GFX_VERSION")
    if not raw or platform.system() == "Windows":
        return None
    arch = _installed_rocm_single_arch(venv_dir)
    if arch is None:
        return None
    named = _hsa_override_gfx_arch(raw)
    if named is None or named == arch:
        return None
    os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
    return arch


def _clear_hsa_override_before_launch(silent: bool = False) -> Optional[str]:
    _venv = STUDIO_HOME / "unsloth_studio"
    _root = Path(sys.prefix) if _running_in_studio_venv(_venv) else _venv
    _arch = _clear_hsa_override_contradicting_install(_root)
    # Published regardless: a desktop launch never had the override, but the profile still does.
    _installed = _installed_rocm_single_arch(_root)
    if _installed and platform.system() != "Windows":
        os.environ[ROCM_INSTALLED_ARCH_ENV] = _installed
    if _arch is not None and not silent:
        typer.echo(
            f"Cleared HSA_OVERRIDE_GFX_VERSION: this install carries {_arch} kernels "
            f"only, so the runtime has to report the real arch. Remove the export "
            f"from your shell profile as well, or the next terminal restores it.",
            err = True,
        )
    return _arch


def _find_run_py() -> Optional[Path]:
    run_py = _PACKAGE_ROOT / "studio" / "backend" / "run.py"
    if run_py.is_file():
        return run_py
    for pattern in (
        "lib/python*/site-packages/studio/backend/run.py",
        "Lib/site-packages/studio/backend/run.py",
    ):
        for match in (STUDIO_HOME / "unsloth_studio").glob(pattern):
            return match
    return None


def _install_state(deep: bool = False) -> dict:
    """STUDIO_HOME is an extra root so a CLI outside the managed venv still inspects that venv."""
    return _studio_deps.install_state(
        extra_roots = (STUDIO_HOME / "unsloth_studio",),
        deep = deep,
    )


_RUN_MODULE = None


def _load_run_module():
    """Import by file path: `studio update` can leave a partial site-packages tree that shadows an editable install."""
    global _RUN_MODULE
    if _RUN_MODULE is not None:
        return _RUN_MODULE

    run_py = _find_run_py()
    if run_py is None:
        raise ImportError("Could not find studio/backend/run.py. Re-run: unsloth studio setup")

    loaded = sys.modules.get("studio.backend.run")
    if loaded is not None:
        loaded_path = Path(getattr(loaded, "__file__", None) or "").resolve()
        if loaded_path == run_py.resolve():
            _RUN_MODULE = loaded
            return _RUN_MODULE

    spec = importlib.util.spec_from_file_location("studio.backend.run", run_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Unsloth backend from {run_py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["studio.backend.run"] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop("studio.backend.run", None)
        raise
    _RUN_MODULE = module
    return _RUN_MODULE


def _find_setup_script(repo_root: Optional[Path] = None) -> Optional[Path]:
    """*repo_root* is the --local checkout, and its script must win over the installed one."""
    name = "setup.ps1" if platform.system() == "Windows" else "setup.sh"
    # No fallback: the installed copy's script must not run for a --local checkout.
    if repo_root is not None:
        s = repo_root / "studio" / name
        return s if s.is_file() else None
    s = _PACKAGE_ROOT / "studio" / name
    if s.is_file():
        return s
    for pattern in (
        f"lib/python*/site-packages/studio/{name}",
        f"Lib/site-packages/studio/{name}",
    ):
        for match in (STUDIO_HOME / "unsloth_studio").glob(pattern):
            return match
    return None


# Mirrored in studio/backend/run.py argparse and the backend denylist test; bump both.
_PARALLEL_MIN = 1
_PARALLEL_MAX = 64
_PARALLEL_DEFAULT_RUN = 4
# At 1 every extra chat queues behind the generating one. _slots_that_fit_on_gpu() may cut it back.
_PARALLEL_DEFAULT_PLAIN = 4


def _resolve_secure(secure: bool, not_secure: bool) -> bool:
    """Typer parses the deprecated --not-secure alias independently, so last-wins order is restored from argv."""
    if not not_secure:
        return secure
    last_secure = max(
        (i for i, a in enumerate(sys.argv) if a in ("--secure", "--no-secure")),
        default = -1,
    )
    last_not_secure = max(
        (i for i, a in enumerate(sys.argv) if a == "--not-secure"),
        default = -1,
    )
    return secure if last_secure > last_not_secure else False


def _iter_editable_studio_source_roots(venv_dir: Path):
    """Yield repo roots from setuptools `__editable___*_finder.py` MAPPINGs that name `studio`."""
    import ast
    import re

    for sp_pattern in ("lib/python*/site-packages", "Lib/site-packages"):
        for sp in venv_dir.glob(sp_pattern):
            for finder in sp.glob("__editable___*_finder.py"):
                try:
                    src = finder.read_text(encoding = "utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                # [^}]* rejects nested dicts, which the setuptools template never emits.
                m = re.search(r"^MAPPING\s*(?::[^=]*)?=\s*(\{[^}]*\})", src, re.M | re.S)
                if not m:
                    continue
                try:
                    mapping = ast.literal_eval(m.group(1))
                except (SyntaxError, ValueError):
                    continue
                # literal_eval can return a set here, since the regex only captures `{...}`.
                if not isinstance(mapping, dict):
                    continue
                studio_pkg = mapping.get("studio")
                if studio_pkg:
                    yield Path(studio_pkg).parent


def _find_frontend_dist() -> Optional[Path]:
    """Editable source roots are probed too, so a shadowing `unsloth` on PATH cannot win."""
    candidates: List[Path] = [_PACKAGE_ROOT / "studio" / "frontend" / "dist"]
    venv_dir = STUDIO_HOME / "unsloth_studio"
    for pattern in (
        "lib/python*/site-packages/studio/frontend/dist",
        "Lib/site-packages/studio/frontend/dist",
    ):
        candidates.extend(venv_dir.glob(pattern))
    for repo_root in _iter_editable_studio_source_roots(venv_dir):
        candidates.append(repo_root / "studio" / "frontend" / "dist")
    seen: set[Path] = set()
    for c in candidates:
        try:
            resolved = c.resolve()
        except OSError:
            resolved = c
        if resolved in seen:
            continue
        seen.add(resolved)
        if (c / "index.html").is_file():
            return c
    return None


_direct_http_opener = None


def _direct_urlopen(request, timeout):
    global _direct_http_opener

    if _direct_http_opener is None:

        class _NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                raise urllib.error.HTTPError(
                    req.full_url, code, f"refusing redirect to {newurl}", headers, fp
                )

        _direct_http_opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirect(),
        )
    return _direct_http_opener.open(request, timeout = timeout)


def _wait_for_server(
    port: int,
    timeout: int = 30,
    request_host: str = "127.0.0.1",
) -> bool:
    import urllib.request
    import urllib.error

    url = f"http://{_url_host(request_host)}:{port}/api/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with _direct_urlopen(url, timeout = 2) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError, ConnectionError):
            pass
        time.sleep(0.5)
    return False


def _cli_api_key_secret_path(name: str) -> Path:
    """Stems need own keys; ASCII-only fits NAME_MAX; multibyte names re-minted (issue 10595)."""
    safe = "".join(
        ch if (ch.isascii() and ch.isalnum()) or ch in "-_" else "_" for ch in name
    ).strip("_")
    if not safe:
        safe = "cli"
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
    return STUDIO_HOME / "auth" / f"{CLI_API_KEY_FILE_PREFIX}{safe[:64]}_{digest}"


def _read_cli_api_key_secret(name: str) -> str:
    try:
        return _cli_api_key_secret_path(name).read_text(encoding = "utf-8").strip()
    except (OSError, ValueError):
        return ""


def _create_api_key_inprocess(name: str) -> str:
    """Direct storage call: must_change_password blocks HTTP POST /api/auth/api-keys on fresh installs."""
    storage = _load_backend_auth_storage()
    cached = _read_cli_api_key_secret(name)
    if cached and storage.validate_api_key_with_credential(cached, touch = False):
        return cached

    raw_key, _row = storage.create_api_key(
        username = storage.DEFAULT_ADMIN_USERNAME,
        name = name,
    )
    # Best-effort: raising would kill a healthy launch and re-mint on every retry.
    try:
        _write_auth_secret(_cli_api_key_secret_path(name), raw_key)
    except OSError as exc:
        typer.echo(
            f"Warning: could not cache the {name} API key ({exc}); this launch is "
            "unaffected, but the next one will create another key.",
            err = True,
        )
    return raw_key


def _load_backend_auth_storage():
    run_py = _find_run_py()
    backend_dir = run_py.parent if run_py is not None else _PACKAGE_ROOT / "studio" / "backend"
    if backend_dir.is_dir() and str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    auth_dir = backend_dir / "auth"
    storage_py = auth_dir / "storage.py"
    loaded = sys.modules.get("auth.storage")
    if loaded is not None:
        loaded_path = Path(getattr(loaded, "__file__", None) or "").resolve()
        if loaded_path == storage_py.resolve():
            return loaded

    package = sys.modules.get("auth")
    package_paths = [Path(path).resolve() for path in getattr(package, "__path__", [])]
    if package is None or auth_dir.resolve() not in package_paths:
        package = types.ModuleType("auth")
        package.__path__ = [str(auth_dir)]
        package.__package__ = "auth"
        package.__file__ = str(auth_dir / "__init__.py")
        sys.modules["auth"] = package

    spec = importlib.util.spec_from_file_location("auth.storage", storage_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load backend auth storage from {storage_py}")
    storage = importlib.util.module_from_spec(spec)
    sys.modules["auth.storage"] = storage
    spec.loader.exec_module(storage)

    return storage


def _write_auth_secret(path: Path, secret: str) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    # mkdir under a 022 umask leaves auth/ world-readable; the listing names the files.
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    fd, tmp_name = tempfile.mkstemp(prefix = f".{path.name}.", dir = path.parent)
    tmp_path = Path(tmp_name)
    try:
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        # newline pins LF: text mode writes CRLF and `$(cat ...)` leaves the CR on the credential.
        with os.fdopen(fd, "w", encoding = "utf-8", newline = "\n") as f:
            fd = -1
            f.write(secret + "\n")
        os.replace(tmp_path, path)
    except Exception:
        if fd >= 0:
            os.close(fd)
        tmp_path.unlink(missing_ok = True)
        raise
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _connect_auth_db() -> sqlite3.Connection:
    auth_dir = STUDIO_HOME / "auth"
    auth_dir.mkdir(parents = True, exist_ok = True)
    conn = sqlite3.connect(auth_dir / "auth.db")
    # A live server writes this DB while the CLI runs; the default lock wait is zero.
    conn.execute("PRAGMA busy_timeout=5000")
    # sqlite3.connect makes a new DB 0644 under a 022 umask; keep auth/ and auth.db private.
    for _path, _mode in ((auth_dir, 0o700), (auth_dir / "auth.db", 0o600)):
        try:
            os.chmod(_path, _mode)
        except OSError:
            pass
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS auth_user (
            id INTEGER PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_salt TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            jwt_secret TEXT NOT NULL,
            must_change_password INTEGER NOT NULL DEFAULT 0
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS refresh_tokens (
            id INTEGER PRIMARY KEY,
            token_hash TEXT NOT NULL,
            username TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            is_desktop INTEGER NOT NULL DEFAULT 0,
            secret_gen TEXT
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS api_keys (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            key_prefix TEXT NOT NULL,
            key_hash TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            last_used_at TEXT,
            expires_at TEXT,
            is_active INTEGER NOT NULL DEFAULT 1
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS app_secrets (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    auth_columns = {row[1] for row in conn.execute("PRAGMA table_info(auth_user)")}
    if "must_change_password" not in auth_columns:
        conn.execute(
            "ALTER TABLE auth_user ADD COLUMN must_change_password INTEGER NOT NULL DEFAULT 0"
        )
    refresh_columns = {row[1] for row in conn.execute("PRAGMA table_info(refresh_tokens)")}
    if "is_desktop" not in refresh_columns:
        conn.execute("ALTER TABLE refresh_tokens ADD COLUMN is_desktop INTEGER NOT NULL DEFAULT 0")
    if "secret_gen" not in refresh_columns:
        conn.execute("ALTER TABLE refresh_tokens ADD COLUMN secret_gen TEXT")
    conn.commit()
    return conn


def _pbkdf2_hex(value: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        value.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    ).hex()


def _hash_password(password: str) -> tuple[str, str]:
    salt = secrets.token_hex(16)
    pwd_hash = _pbkdf2_hex(password, salt.encode("utf-8"))
    return salt, pwd_hash


def _get_or_create_api_key_pbkdf2_salt(conn: sqlite3.Connection) -> bytes:
    row = conn.execute(
        "SELECT value FROM app_secrets WHERE key = ?",
        (API_KEY_PBKDF2_SALT_KEY,),
    ).fetchone()
    if row is None:
        salt_hex = secrets.token_hex(32)
        conn.execute(
            "INSERT OR IGNORE INTO app_secrets (key, value) VALUES (?, ?)",
            (API_KEY_PBKDF2_SALT_KEY, salt_hex),
        )
        row = conn.execute(
            "SELECT value FROM app_secrets WHERE key = ?",
            (API_KEY_PBKDF2_SALT_KEY,),
        ).fetchone()
    return bytes.fromhex(row[0])


def _ensure_cli_default_admin(conn: sqlite3.Connection) -> None:
    row = conn.execute(
        "SELECT 1 FROM auth_user WHERE username = ?",
        (DEFAULT_ADMIN_USERNAME,),
    ).fetchone()
    if row is not None:
        return

    bootstrap_password = secrets.token_urlsafe(32)
    password_salt, password_hash = _hash_password(bootstrap_password)
    conn.execute(
        """
        INSERT INTO auth_user (
            username,
            password_salt,
            password_hash,
            jwt_secret,
            must_change_password
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            DEFAULT_ADMIN_USERNAME,
            password_salt,
            password_hash,
            secrets.token_urlsafe(64),
            1,
        ),
    )
    _write_auth_secret(
        STUDIO_HOME / "auth" / BOOTSTRAP_PASSWORD_FILE,
        bootstrap_password,
    )


def _create_desktop_secret_in_cli() -> str:
    raw_secret = DESKTOP_SECRET_PREFIX + secrets.token_urlsafe(48)
    now = datetime.now(timezone.utc).isoformat()
    conn = _connect_auth_db()
    try:
        _ensure_cli_default_admin(conn)
        secret_hash = _pbkdf2_hex(raw_secret, _get_or_create_api_key_pbkdf2_salt(conn))
        conn.execute(
            "INSERT OR REPLACE INTO app_secrets (key, value) VALUES (?, ?)",
            (DESKTOP_SECRET_HASH_KEY, secret_hash),
        )
        conn.execute(
            "INSERT OR REPLACE INTO app_secrets (key, value) VALUES (?, ?)",
            (DESKTOP_SECRET_CREATED_AT_KEY, now),
        )
        conn.commit()
        return raw_secret
    finally:
        conn.close()


def _launch_publishes_tunnel(
    *, cloudflare: Optional[bool], host: str, secure: bool, api_only: bool
) -> bool:
    """Kept separate from _should_prompt_password_change, which also covers raw non-tunnel binds."""
    if secure:
        return True
    if cloudflare is not True:
        return False
    from unsloth_cli._tool_policy import is_wildcard_host

    return is_wildcard_host(host) and not api_only


def _bind_is_wildcard(host: str) -> bool:
    from unsloth_cli._tool_policy import is_wildcard_host
    return is_wildcard_host(host)


def _should_prompt_password_change(
    *, cloudflare: Optional[bool], host: str, secure: bool, api_only: bool
) -> bool:
    """is_external_host, not is_wildcard_host: a LAN bind can reach an older child serving the seeded password."""
    if secure:
        return True
    if not host or api_only:
        return False
    from unsloth_cli._tool_policy import is_external_host, is_wildcard_host

    if cloudflare is True and is_wildcard_host(host):
        # A tunnel prompts regardless of the terminal; headless is handled downstream.
        return True
    return is_external_host(host) and _prompt_streams_interactive() and _prompt_owns_the_terminal()


def _prompt_streams_interactive() -> bool:
    try:
        return sys.stdin.isatty() and sys.stderr.isatty()
    except (AttributeError, ValueError):
        return False


# Covers the first keystroke only; 30s stays inside a default Docker HEALTHCHECK start period.
_UNATTENDED_PROMPT_SECONDS = 30.0


def _prompt_owns_the_terminal() -> bool:
    """Whether this process can drive the terminal: backgrounded jobs get SIGTTOU; True on any doubt."""
    try:
        return os.tcgetpgrp(sys.stdin.fileno()) == os.getpgrp()
    except (AttributeError, OSError, ValueError):
        return True


def _bootstrap_deadline_active() -> bool:
    """Mirror of studio/backend/auth/bootstrap_timeout.py: malformed falls back to the 1h default, 0 disables."""
    raw = os.environ.get("UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT", "").strip()
    if not raw:
        return True
    try:
        return int(raw) > 0
    except ValueError:
        return True


# Set by the parent after an unanswered prompt so the re-exec'd child does not repeat the wait.
_UNATTENDED_PROMPT_DONE_ENV = "UNSLOTH_STUDIO_UNATTENDED_PROMPT_DONE"


def _deadline_sentence() -> str:
    if _bootstrap_deadline_active():
        return (
            "Unsloth shuts down after the bootstrap deadline "
            "(UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT, default 1h) unless the password "
            "is changed."
        )
    return (
        "The bootstrap shutdown deadline is DISABLED for this launch "
        "(UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT=0), so nothing will stop it serving "
        "that credential."
    )


def _generate_reset_password() -> str:
    try:
        import diceware
        return diceware.get_passphrase(
            options = diceware.handle_options(args = ["-n", "4", "-d", "", "-c"])
        )
    except Exception:
        return secrets.token_urlsafe(24)


def _cli_update_password(
    conn: sqlite3.Connection,
    username: str,
    new_password: str,
    *,
    revoke_api_keys: bool = False,
) -> None:
    """Mirrors the backend's update_password and change-password effects; file cleanup runs after commit."""
    password_salt, password_hash = _hash_password(new_password)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(auth_user)")}
    # Managed accounts keep credentials in account_* columns; the owner's row keeps the legacy columns.
    managed = False
    if "account_jwt_secret" in columns:
        row = conn.execute("SELECT role FROM auth_user WHERE username = ?", (username,)).fetchone()
        managed = bool(row) and row[0] not in (None, "owner")
    target_columns = (
        "account_password_salt = ?, account_password_hash = ?, account_jwt_secret = ?"
        if managed
        else "password_salt = ?, password_hash = ?, jwt_secret = ?"
    )
    with conn:
        conn.execute(
            f"""
            UPDATE auth_user
            SET {target_columns}, must_change_password = 0
            WHERE username = ?
            """,
            (password_salt, password_hash, secrets.token_urlsafe(64), username),
        )
        conn.execute("DELETE FROM refresh_tokens WHERE username = ?", (username,))
        if username == DEFAULT_ADMIN_USERNAME:
            conn.execute(
                "DELETE FROM app_secrets WHERE key IN (?, ?)",
                (DESKTOP_SECRET_HASH_KEY, DESKTOP_SECRET_CREATED_AT_KEY),
            )
        if revoke_api_keys:
            conn.execute("DELETE FROM api_keys WHERE username = ?", (username,))
            if managed:
                conn.execute(
                    "DELETE FROM account_api_keys WHERE account_id = "
                    "(SELECT account_id FROM auth_user WHERE username = ?)",
                    (username,),
                )
            columns = {row[1] for row in conn.execute("PRAGMA table_info(auth_user)")}
            if "setup_code_hash" in columns:
                conn.execute(
                    "UPDATE auth_user SET setup_code_hash = NULL, setup_code_expires_at = NULL WHERE username = ?",
                    (username,),
                )
    if username != DEFAULT_ADMIN_USERNAME:
        return
    stale_files = [BOOTSTRAP_PASSWORD_FILE, DESKTOP_SECRET_FILE]
    if revoke_api_keys:
        # Reset only: the rows are gone, so each cached key is plaintext for a dead credential.
        try:
            stale_files += sorted(
                p.name for p in (STUDIO_HOME / "auth").glob(f"{CLI_API_KEY_FILE_PREFIX}*")
            )
        except OSError:
            pass
    for stale in stale_files:
        stale_path = STUDIO_HOME / "auth" / stale
        try:
            stale_path.unlink(missing_ok = True)
        except OSError as exc:
            # The hash is committed, so truncate a file that cannot be unlinked or its plaintext could be reused.
            try:
                stale_path.write_text("", encoding = "utf-8")
                cleared = True
            except OSError:
                cleared = False
            if cleared:
                typer.echo(
                    f"Warning: could not remove stale {stale} file ({exc}); cleared its "
                    "contents so the old credential cannot be reused.",
                    err = True,
                )
            else:
                typer.echo(
                    f"Warning: could not remove or clear stale {stale} file ({exc}); the "
                    "old credential is still on disk. Remove it manually to prevent reuse "
                    "after a reset.",
                    err = True,
                )


def _apply_supplied_password_before_launch(supplied_password: "str | None") -> None:
    """Initial admin password only (pre-bind); override = auth bypass; secret stays off argv."""
    if not supplied_password:
        return
    try:
        conn = _connect_auth_db()
    except (OSError, sqlite3.Error) as exc:
        typer.echo(
            f"Error: --password could not open the Unsloth auth database ({exc}); not starting.",
            err = True,
        )
        raise typer.Exit(1)
    try:
        _ensure_cli_default_admin(conn)
        conn.commit()
        row = conn.execute(
            "SELECT password_salt, password_hash, must_change_password "
            "FROM auth_user WHERE username = ?",
            (DEFAULT_ADMIN_USERNAME,),
        ).fetchone()
        if not row:
            typer.echo(
                "Error: --password could not initialize the admin account; not starting.",
                err = True,
            )
            raise typer.Exit(1)
        if not row[2]:
            typer.echo(
                "Error: an Unsloth admin password is already set; --password only sets "
                "the initial password. Change it in the UI, or run `unsloth studio "
                "reset-password` for a new one.",
                err = True,
            )
            raise typer.Exit(1)
        password_salt, password_hash = row[0], row[1]

        def _is_current_password(candidate: str) -> bool:
            return hmac.compare_digest(
                _pbkdf2_hex(candidate, password_salt.encode("utf-8")), password_hash
            )

        problem = _password_prompt.validate_new_password(supplied_password, _is_current_password)
        if problem is not None:
            typer.echo(f"Error: {problem} Not starting.", err = True)
            raise typer.Exit(1)
        _cli_update_password(conn, DEFAULT_ADMIN_USERNAME, supplied_password)
        typer.echo(f"Password updated for '{DEFAULT_ADMIN_USERNAME}'.", err = True)
    except (OSError, sqlite3.Error) as exc:
        typer.echo(
            f"Error: --password could not update the Unsloth auth database ({exc}); not starting.",
            err = True,
        )
        raise typer.Exit(1)
    finally:
        conn.close()


def _strip_seeded_bootstrap_password_or_exit(*, context: str) -> None:
    """Removal is the protection: a child of any version then reads None, so a failed removal fails closed."""
    bootstrap_file = STUDIO_HOME / "auth" / BOOTSTRAP_PASSWORD_FILE
    try:
        bootstrap_file.unlink(missing_ok = True)
    except OSError as exc:
        typer.echo(
            "Error: refusing to publish Unsloth on a public Cloudflare URL: "
            f"could not remove the seeded bootstrap password file ({exc}), so an "
            f"older Unsloth child could still serve the default credential ({context}). "
            "Delete it manually or change the admin password (run `unsloth studio` "
            "locally with a terminal attached, or `unsloth studio reset-password`), "
            "then retry.",
            err = True,
        )
        raise typer.Exit(1)


def _require_servable_frontend_or_exit(
    *, frontend: Optional[Path], api_only: bool, cloudflare: Optional[bool], host: str, secure: bool
) -> Optional[Path]:
    """Must run before the gate strips .bootstrap_password: changing it in-band needs a login page."""
    if api_only or not _launch_publishes_tunnel(
        cloudflare = cloudflare, host = host, secure = secure, api_only = api_only
    ):
        return frontend
    if frontend is not None:
        # A user-supplied dist is not vetted, so `--frontend /bad/path` would otherwise bypass the guard.
        if (Path(frontend) / "index.html").is_file():
            return frontend
        typer.echo(
            "Error: --frontend points at a directory with no index.html, so a "
            "public Unsloth launch would have no login page to change the seeded "
            "admin password. Point --frontend at a built dist, rebuild it (re-run "
            "install.sh), or use --api-only.",
            err = True,
        )
        raise typer.Exit(1)
    resolved = _find_frontend_dist()
    if resolved is not None:
        return resolved
    typer.echo(
        "Error: the Unsloth frontend is not built, so a public launch would have "
        "no login page to change the seeded admin password. Build it (re-run "
        "install.sh), pass --frontend PATH to a built dist, or use --api-only.",
        err = True,
    )
    raise typer.Exit(1)


def _validate_inproc_backend_before_strip(
    *, cloudflare: Optional[bool], host: str, secure: bool, api_only: bool
) -> None:
    """Import the backend before the gate strips .bootstrap_password; headless only, so no prompt waits on it."""
    if not _launch_publishes_tunnel(
        cloudflare = cloudflare, host = host, secure = secure, api_only = api_only
    ):
        return
    if _prompt_streams_interactive():
        return
    try:
        _load_run_module()
    except Exception as exc:
        typer.echo(
            f"Error: the Unsloth backend could not be loaded ({exc}); refusing to "
            "expose Unsloth publicly before it is confirmed runnable. Re-run: "
            "unsloth studio setup",
            err = True,
        )
        raise typer.Exit(1)


def _tunnel_binary_confirmed_unavailable() -> bool:
    """True only if cloudflared is provably absent; doubt is False: a leak outweighs lockout."""
    run_py = _find_run_py()
    if run_py is None:
        return False
    backend_dir = run_py.parent
    tunnel_py = backend_dir / "cloudflare_tunnel.py"
    if not tunnel_py.is_file():
        return False
    # ensure_cloudflared() lazily imports utils.paths; without this path it wrongly reports unavailable.
    added_backend_path = False
    try:
        if str(backend_dir) not in sys.path:
            sys.path.insert(0, str(backend_dir))
            added_backend_path = True
        spec = importlib.util.spec_from_file_location("studio.backend.cloudflare_tunnel", tunnel_py)
        if spec is None or spec.loader is None:
            return False
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.ensure_cloudflared() is None
    except Exception:
        return False
    finally:
        if added_backend_path:
            try:
                sys.path.remove(str(backend_dir))
            except ValueError:
                pass


def _child_self_suppresses(*, in_studio_venv: bool, child_run_py: Optional[Path]) -> bool:
    """True only if the child is provably this install's backend; False on any doubt."""
    if in_studio_venv:
        return True
    if child_run_py is None:
        return False
    try:
        outer_run_py = (_PACKAGE_ROOT / "studio" / "backend" / "run.py").resolve()
        return child_run_py.resolve() == outer_run_py
    except OSError:
        return False


def _enforce_password_change_before_exposure(
    *,
    cloudflare: Optional[bool],
    host: str,
    secure: bool,
    api_only: bool,
    child_self_suppresses: bool = False,
) -> None:
    """Force a password change before network exposure; committing it in the parent keeps it off argv and env."""
    if not _should_prompt_password_change(
        cloudflare = cloudflare, host = host, secure = secure, api_only = api_only
    ):
        return
    # A non-secure tunnel only starts for a wildcard host, so `cloudflare is True` is not enough.
    tunnel_will_start = _launch_publishes_tunnel(
        cloudflare = cloudflare, host = host, secure = secure, api_only = api_only
    )
    if not tunnel_will_start and os.environ.get(_UNATTENDED_PROMPT_DONE_ENV):
        # Peek, never pop: run.py consumes it. A tunnel never skips here because it must fail closed.
        return
    if tunnel_will_start:
        exposure = "on a public Cloudflare URL"
    elif _bind_is_wildcard(host):
        exposure = "on every network interface"
    else:
        exposure = f"at {host}, which other machines on the network can reach"
    # Prove the password is not the seeded default; an old child could regenerate one. Unprovable fails closed.
    try:
        conn = _connect_auth_db()
    except (OSError, sqlite3.Error) as exc:
        typer.echo(
            f"Error: refusing to expose Unsloth {exposure}: could "
            f"not open the Unsloth auth database ({exc}) to confirm the admin "
            "password was changed. Retry (a transient database lock clears), or "
            "change the password first (run `unsloth studio` locally with a "
            "terminal attached, or `unsloth studio reset-password`).",
            err = True,
        )
        raise typer.Exit(1)
    try:
        try:
            _ensure_cli_default_admin(conn)
            # Commit before any re-exec: an uncommitted seed rolls back and an old child would regenerate its own.
            conn.commit()
        except (OSError, sqlite3.Error) as exc:
            try:
                (STUDIO_HOME / "auth" / BOOTSTRAP_PASSWORD_FILE).unlink(missing_ok = True)
            except OSError:
                pass
            typer.echo(
                f"Error: refusing to expose Unsloth {exposure}: could "
                f"not initialize the admin account ({exc}), so a re-exec'd Unsloth "
                "child could regenerate and serve a default credential. Retry (a "
                "transient database lock clears), or change the password first (run "
                "`unsloth studio` locally with a terminal attached, or `unsloth "
                "studio reset-password`).",
                err = True,
            )
            raise typer.Exit(1)
        try:
            row = conn.execute(
                "SELECT password_salt, password_hash, must_change_password "
                "FROM auth_user WHERE username = ?",
                (DEFAULT_ADMIN_USERNAME,),
            ).fetchone()
        except (OSError, sqlite3.Error) as exc:
            if child_self_suppresses:
                # The child suppresses the injection, so nothing serves the seeded credential.
                return
            # The admin is committed, so an old child will not regenerate; strip anyway and fail closed.
            typer.echo(
                f"Warning: could not read the Unsloth admin state back ({exc}); "
                "removing the seeded bootstrap password before public exposure.",
                err = True,
            )
            _strip_seeded_bootstrap_password_or_exit(context = "auth DB row unreadable")
            return
        if not row or not row[2]:
            return
        if not _prompt_streams_interactive():
            # The bootstrap deadline never arms for api-only, and TIMEOUT=0 disables it.
            if api_only or not _bootstrap_deadline_active():
                typer.echo(
                    "Error: refusing to publish Unsloth on a public Cloudflare "
                    "URL: the default admin password was never changed, no "
                    "terminal is attached to change it here, and the bootstrap "
                    "shutdown deadline does not apply to this launch (api-only, "
                    "or UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT=0). Change the "
                    "password first (run `unsloth studio` locally and log in, "
                    "or re-run with a terminal attached), then retry.",
                    err = True,
                )
                raise typer.Exit(1)
            if child_self_suppresses:
                # This install's own backend never serves the seeded credential publicly; keep the file for local recovery.
                typer.echo(
                    "Warning: Unsloth is being exposed publicly while the admin "
                    "account still uses its auto-generated bootstrap password. The "
                    "login page forces a change and the credential is never served "
                    "on the public page. Set a new password by running `unsloth "
                    "studio` locally with a terminal attached, or `unsloth studio "
                    "reset-password`; Unsloth shuts down after ~1h if the password "
                    "stays unchanged (UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT).",
                    err = True,
                )
                return
            # With no cloudflared, --secure is loopback only, so stripping the credential just locks the user out.
            if secure and _tunnel_binary_confirmed_unavailable():
                typer.echo(
                    "Error: refusing to expose Unsloth: the Cloudflare tunnel binary "
                    "(cloudflared) is unavailable and could not be downloaded, so no "
                    "public URL can start. The seeded bootstrap password is preserved "
                    "for recovery; fix connectivity and retry, or change the password "
                    "first (`unsloth studio` locally, or `unsloth studio "
                    "reset-password`).",
                    err = True,
                )
                raise typer.Exit(1)
            # An old studio-venv child would serve the seeded credential from disk, so delete it in the parent.
            _strip_seeded_bootstrap_password_or_exit(context = "no terminal to change it")
            typer.echo(
                "Warning: Unsloth is being exposed publicly while the admin account "
                "still uses its auto-generated bootstrap password. The seeded password "
                "file has been removed so it is not served on the public page. Set a new "
                "password by running `unsloth studio` locally with a terminal attached, "
                "or `unsloth studio reset-password`; Unsloth shuts down after ~1h if the "
                "password stays unchanged (UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT).",
                err = True,
            )
            return
        password_salt, password_hash = row[0], row[1]

        def _is_current_password(candidate: str) -> bool:
            return hmac.compare_digest(
                _pbkdf2_hex(candidate, password_salt.encode("utf-8")), password_hash
            )

        typer.echo(
            f"Unsloth Studio will be reachable {exposure}, so set a password now. "
            "Ctrl+C to abort.",
            err = True,
        )
        try:
            new_password = _password_prompt.prompt_new_password(
                _is_current_password,
                # A detached pty passes isatty but nobody types; a raw bind must not block, while a tunnel fails closed.
                first_key_timeout = None if tunnel_will_start else _UNATTENDED_PROMPT_SECONDS,
            )
        except _password_prompt.PromptUnattended:
            typer.echo(
                "Warning: no response at the terminal, so Unsloth is starting with "
                "the auto-generated admin password on a bind that is reachable from "
                f"the network. {_deadline_sentence()} Change it by logging in, or "
                "with `unsloth studio reset-password`.",
                err = True,
            )
            # Tell the child this terminal was already tried, or it waits again on the same pty and can trip a watchdog.
            os.environ[_UNATTENDED_PROMPT_DONE_ENV] = "1"
            return
        except (KeyboardInterrupt, EOFError):
            typer.echo(
                "\nError: password change aborted; refusing to expose Unsloth "
                "with the default admin password. Re-run and set a password, or "
                "pass one with --password / UNSLOTH_STUDIO_PASSWORD, or "
                + (
                    "launch without --secure/--cloudflare."
                    if tunnel_will_start
                    else "launch with -H 127.0.0.1 to stay off the network."
                ),
                err = True,
            )
            raise typer.Exit(1)
        _cli_update_password(conn, DEFAULT_ADMIN_USERNAME, new_password)
        typer.echo(f"Password updated for '{DEFAULT_ADMIN_USERNAME}'.", err = True)
    finally:
        conn.close()


def _parse_gpu_ids(value: Optional[str]) -> Optional[List[int]]:
    if value is None or not value.strip():
        return None
    try:
        ids = [int(part) for part in value.split(",") if part.strip()]
    except ValueError:
        raise ValueError(f"--gpus takes comma-separated GPU indices such as 0,1, not {value!r}.")
    if any(i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"--gpus needs distinct, non-negative GPU indices, not {value!r}.")
    return ids or None


def _load_option_conflict(
    engine: str,
    engine_parallelism: str,
    gguf_variant: Optional[str],
    engram: Optional[str],
    *,
    llama_args: bool = False,
    npu: bool = False,
) -> Optional[str]:
    if engine not in ("auto", "strata") and (gguf_variant or llama_args):
        return (
            f"--engine {engine} serves safetensors checkpoints; GGUF variants and "
            "llama-server flags apply only to the default backend."
        )
    if engram and (npu or engine != "auto" or not gguf_variant):
        return (
            "--engram applies to a GGUF quant of a Hugging Face repo; name one with "
            "--model repo:QUANT or --gguf-variant."
        )
    if engine == "auto" and engine_parallelism != "tensor":
        return "--engine-parallelism applies only to --engine vllm or --engine sglang."
    return None


def _load_model_via_http(
    port: int,
    api_key: str,
    model: str,
    gguf_variant: Optional[str],
    max_seq_length: int,
    load_in_4bit: bool,
    gpu_memory_mode: Literal["auto", "manual"] = "auto",
    tensor_parallel: bool = False,
    speculative_type: Optional[SpeculativeType] = None,
    spec_draft_n_max: Optional[int] = None,
    llama_extra_args: Optional[List[str]] = None,
    timeout: int = 600,
    request_host: str = "127.0.0.1",
    engine: str = "auto",
    engine_precision: str = "auto",
    engine_parallelism: str = "tensor",
    gpu_ids: Optional[List[int]] = None,
    engram_precision: Optional[str] = None,
) -> dict:
    import json
    import urllib.request
    import urllib.error

    from unsloth_cli._inference import raise_for_deferred_error, require_completed_padded_body

    payload: dict = {
        "model_path": model,
        "max_seq_length": max_seq_length,
        "load_in_4bit": load_in_4bit,
    }
    if gguf_variant:
        payload["gguf_variant"] = gguf_variant
    if engram_precision:
        payload["engram_precision"] = engram_precision
    if gpu_memory_mode == "manual":
        payload["gpu_memory_mode"] = "manual"
        payload["gpu_layers"] = -1
    if tensor_parallel:
        payload["tensor_parallel"] = True
    if speculative_type is not None:
        payload["speculative_type"] = speculative_type
    if spec_draft_n_max is not None:
        payload["spec_draft_n_max"] = spec_draft_n_max
    if llama_extra_args:
        payload["llama_extra_args"] = list(llama_extra_args)
    if engine != "auto":
        payload["engine"] = engine
        payload["engine_precision"] = engine_precision
        if engine_parallelism != "tensor":
            payload["engine_parallelism"] = engine_parallelism
    if gpu_ids:
        payload["gpu_ids"] = list(gpu_ids)

    data = json.dumps(payload).encode()
    url = f"http://{_url_host(request_host)}:{port}/api/inference/load"
    req = urllib.request.Request(
        url,
        data = data,
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method = "POST",
    )
    try:
        with _direct_urlopen(req, timeout = timeout) as resp:
            try:
                body = json.loads(resp.read())
            except ValueError:
                body = None
        # A slow load commits its 200 early and pads the body, so a late failure arrives in-band.
        return require_completed_padded_body(url, raise_for_deferred_error(url, body))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors = "replace")
        try:
            body = json.loads(body)["detail"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        raise RuntimeError(f"Model load failed (HTTP {exc.code}): {body}") from exc


def _ensure_engine_installed(engine: str, yes: bool, silent: bool) -> None:
    import time

    from core.inference import engine_install

    # status() answers "still checking" while the GPU probe runs; this caller can wait for it.
    reason = engine_install.support_reason(engine)
    if reason:
        raise RuntimeError(reason)
    row = engine_install.status(engine)
    # A rollback the owner chose is loadable as is, as in Settings.
    if row.get("current") or (row.get("installed") and row.get("restored")):
        return
    size = row.get("download_bytes")
    action = "Update" if row.get("installed") else "Install"
    question = f"{action} {engine} {row['version']}" + (
        f" (about {size / 1024**3:.1f} GiB to download)" if size else ""
    )
    notice = _engine_install_notice(engine, row)
    if not yes:
        if not sys.stdin.isatty():
            raise RuntimeError(
                f"{engine} is not installed. Re-run with --yes to install it, or install it "
                "from Settings > Inference engines."
            )
        if notice:
            typer.echo(notice)
        if not typer.confirm(f"{question}?", default = False):
            raise RuntimeError(f"{engine} was not installed, so the model was not loaded.")
    elif not silent:
        if notice:
            typer.echo(notice)
        typer.echo(f"{question}: --yes given, installing.")
    engine_install.start_install(engine)
    last = None
    while True:
        job = engine_install.status(engine)["job"]
        if job.get("state") != "running":
            break
        message = job.get("message") or job.get("phase")
        if message != last and not silent:
            typer.echo(f"  {engine}: {message}")
            last = message
        time.sleep(2)
    if job.get("state") != "success":
        raise RuntimeError(f"{engine} installation did not finish: {job.get('message')}")


def _engine_install_notice(engine: str, row: dict) -> Optional[str]:
    """The Windows consent text Settings shows before the same install (managedEngines.wsl*)."""
    if row.get("host") != "wsl":
        return None
    wsl = row.get("wsl") or {}
    if wsl.get("state") == "restart_required":
        return "Restart Windows to finish turning on WSL2, then run this command again."
    if wsl.get("state") == "ready" and wsl.get("distro"):
        return f"On Windows, {engine} runs inside Unsloth Studio's private WSL2 environment."
    return (
        f"On Windows, {engine} runs inside WSL2 (Windows Subsystem for Linux). Unsloth Studio will turn "
        "on WSL2 and set up its own private Ubuntu environment for engines; your existing Linux "
        "distributions are not touched. Windows will show one administrator (UAC) prompt, and "
        "may ask you to restart before the installation can finish. Nothing changes unless you "
        "answer yes."
    )


def _format_context_length_line(load_result: dict) -> Optional[str]:
    value = load_result.get("context_length")
    if isinstance(value, bool):
        return None
    try:
        value_int = int(value)
    except (TypeError, ValueError):
        return None
    if value_int <= 0:
        return None
    return f"  Context length: {value_int} tokens"


_MODELS_DIRS_ENV = "UNSLOTH_STUDIO_MODELS_DIRS"


def _export_models_dirs(models_dir: Optional[List[Path]]) -> None:
    """Pass --models-dir to the backend through the env, which both launch paths keep; it adds each as a Custom Folder."""
    if not models_dir:
        return
    resolved = []
    for raw in models_dir:
        path = Path(raw).expanduser()
        if not path.is_dir():
            typer.echo(f"Error: --models-dir {raw} is not an existing folder.", err = True)
            raise typer.Exit(2)
        resolved_path = str(path.resolve())
        if os.pathsep in resolved_path:
            typer.echo(
                f"Error: --models-dir {raw} contains '{os.pathsep}', which cannot be passed "
                "to Unsloth Studio. Rename the folder or add it from Custom Folders in the model picker.",
                err = True,
            )
            raise typer.Exit(2)
        resolved.append(resolved_path)
    existing = [p for p in os.environ.get(_MODELS_DIRS_ENV, "").split(os.pathsep) if p]
    merged = list(dict.fromkeys(existing + resolved))
    os.environ[_MODELS_DIRS_ENV] = os.pathsep.join(merged)


@studio_app.callback(invoke_without_command = True)
def studio_default(
    ctx: typer.Context,
    port: int = typer.Option(8888, "--port", "-p"),
    host: str = typer.Option("127.0.0.1", "--host", "-H"),
    frontend: Optional[Path] = typer.Option(None, "--frontend", "-f"),
    silent: bool = typer.Option(False, "--silent", "-q"),
    api_only: bool = typer.Option(
        False,
        "--api-only",
        help = "Run API server only, no frontend serving (for Tauri desktop app)",
    ),
    parallel: int = typer.Option(
        _PARALLEL_DEFAULT_PLAIN,
        "--parallel",
        "--n-parallel",
        min = _PARALLEL_MIN,
        max = _PARALLEL_MAX,
        help = (
            f"llama-server parallel decode slots ({_PARALLEL_MIN}..{_PARALLEL_MAX}). "
            f"Default {_PARALLEL_DEFAULT_PLAIN}. The Unsloth run settings "
            "(Parallel Slots) override it per load."
        ),
    ),
    cloudflare: Optional[bool] = typer.Option(
        None,
        "--cloudflare/--no-cloudflare",
        help = "Expose Unsloth on a PUBLIC internet URL via a free Cloudflare HTTPS "
        "tunnel, for non-api-only wildcard binds (0.0.0.0 or ::). Off by default; "
        "pass --cloudflare to enable it (--secure implies it). The Remote access "
        "'Start automatically' setting also starts one on every launch, on any host. "
        "--no-cloudflare forces both off but does not change a raw wildcard bind.",
    ),
    secure: bool = typer.Option(
        False,
        "--secure/--no-secure",
        help = "Expose ONLY a Cloudflare HTTPS link: bind localhost and fail closed "
        "if the tunnel can't start. Without it, --no-secure also serves the raw "
        "0.0.0.0 port, which is reachable from anywhere on the network.",
    ),
    not_secure: bool = typer.Option(
        False,
        "--not-secure",
        hidden = True,
        help = "Deprecated alias for --no-secure.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help = "Log every API request, including the high-frequency polling that is "
        "deduplicated by default.",
    ),
    enable_tools: Optional[bool] = typer.Option(
        None,
        "--enable-tools/--disable-tools",
        help = "Force server-side tools (web search, code execution) on or off for "
        "every request. Default: no server-wide policy, so the per-chat UI toggle "
        "(the request's own enable_tools) decides; `unsloth studio run` is the "
        "launcher that defaults them on. /v1/messages takes the on direction per "
        "request (enable_tools) because it has no confirmation channel; the off "
        "direction still applies everywhere.",
    ),
    disable_dns_pinning: bool = typer.Option(
        False,
        "--disable-dns-pinning",
        help = "Send the hostname (not the validated IP) in web fetches that go through an "
        "explicitly configured HTTP(S)_PROXY, so the proxy can apply hostname policy and "
        "TLS interception. Direct fetches stay pinned to the validated IP.",
    ),
    password: str = typer.Option(
        "",
        "--password",
        help = "Set the INITIAL admin password non-interactively (headless setups), "
        "only when none is set yet. Also reads the UNSLOTH_STUDIO_PASSWORD env var, or "
        "`--password -` to read one line from stdin. A literal value is visible in the "
        "process list and shell history. Rotate later with `unsloth studio reset-password`.",
    ),
    ssl_certfile: Optional[Path] = typer.Option(
        None,
        "--ssl-certfile",
        help = "Serve HTTPS with this certificate (PEM, full chain), e.g. a Tailscale or "
        "Let's Encrypt .crt. Needs --ssl-keyfile. Not combinable with --secure / --cloudflare. "
        "Without either flag, UNSLOTH_STUDIO_SSL_CERTFILE + UNSLOTH_STUDIO_SSL_KEYFILE are used.",
    ),
    ssl_keyfile: Optional[Path] = typer.Option(
        None,
        "--ssl-keyfile",
        help = "Private key (PEM) for --ssl-certfile.",
    ),
    models_dir: Optional[List[Path]] = typer.Option(
        None,
        "--models-dir",
        help = "Add a folder of local models to Unsloth Studio (repeatable). It is saved as a "
        "Custom Folder, so its models show up in the Chat and Train model pickers on this "
        "and later launches; remove it from Custom Folders in the model picker.",
    ),
):
    """Launch the Unsloth Studio server."""
    # --not-secure is a deprecated alias for --no-secure.
    secure = _resolve_secure(secure, not_secure)
    _ensure_studio_env_exported()
    _export_models_dirs(models_dir)
    if ctx.invoked_subcommand is not None:
        # Typer does not forward parent options, so `unsloth studio --parallel N run` would drop N.
        if parallel != _PARALLEL_DEFAULT_PLAIN:
            typer.echo(
                f"Error: --parallel on `unsloth studio` applies to the "
                f"plain-server path only. For `unsloth studio "
                f"{ctx.invoked_subcommand}`, put the flag after the "
                f"subcommand: `unsloth studio {ctx.invoked_subcommand} "
                f"--parallel {parallel} ...`",
                err = True,
            )
            raise typer.Exit(2)
        if cloudflare is not None:
            _cf_flag = "--cloudflare" if cloudflare else "--no-cloudflare"
            typer.echo(
                f"Error: {_cf_flag} on `unsloth studio` applies to the "
                f"plain-server path only. For `unsloth studio "
                f"{ctx.invoked_subcommand}`, put it after the subcommand: "
                f"`unsloth studio {ctx.invoked_subcommand} {_cf_flag} ...`",
                err = True,
            )
            raise typer.Exit(2)
        if secure:
            typer.echo(
                f"Error: --secure on `unsloth studio` applies to the "
                f"plain-server path only. For `unsloth studio "
                f"{ctx.invoked_subcommand}`, put it after the subcommand: "
                f"`unsloth studio {ctx.invoked_subcommand} --secure ...`",
                err = True,
            )
            raise typer.Exit(2)
        if verbose:
            typer.echo(
                f"Error: --verbose on `unsloth studio` applies to the "
                f"plain-server path only. For `unsloth studio "
                f"{ctx.invoked_subcommand}`, put it after the subcommand: "
                f"`unsloth studio {ctx.invoked_subcommand} --verbose ...`",
                err = True,
            )
            raise typer.Exit(2)
        if enable_tools is not None:
            _tool_flag = "--enable-tools" if enable_tools else "--disable-tools"
            typer.echo(
                f"Error: {_tool_flag} on `unsloth studio` applies to the "
                f"plain-server path only. For `unsloth studio "
                f"{ctx.invoked_subcommand}`, put it after the subcommand: "
                f"`unsloth studio {ctx.invoked_subcommand} {_tool_flag} ...`",
                err = True,
            )
            raise typer.Exit(2)
        if disable_dns_pinning:
            typer.echo(
                "Error: --disable-dns-pinning on `unsloth studio` applies to the "
                f"plain-server path only. For `unsloth studio {ctx.invoked_subcommand}`, "
                f"put it after the subcommand: `unsloth studio {ctx.invoked_subcommand} "
                "--disable-dns-pinning ...`",
                err = True,
            )
            raise typer.Exit(2)
        if api_only:
            typer.echo(
                f"Error: --api-only on `unsloth studio` applies to the "
                f"plain-server path only. For `unsloth studio "
                f"{ctx.invoked_subcommand}`, put it after the subcommand: "
                f"`unsloth studio {ctx.invoked_subcommand} --api-only ...`",
                err = True,
            )
            raise typer.Exit(2)
        if password:
            typer.echo(
                f"Error: --password on `unsloth studio` applies to the "
                f"plain-server path only. For `unsloth studio "
                f"{ctx.invoked_subcommand}`, put it after the subcommand: "
                f"`unsloth studio {ctx.invoked_subcommand} --password ...`",
                err = True,
            )
            raise typer.Exit(2)
        if ssl_certfile is not None or ssl_keyfile is not None:
            typer.echo(
                "Error: --ssl-certfile/--ssl-keyfile apply to `unsloth studio` itself, "
                f"not to `unsloth studio {ctx.invoked_subcommand}`.",
                err = True,
            )
            raise typer.Exit(2)
        return

    _require_bind_host(host)
    ssl_certfile, ssl_keyfile, tls_from_env = _tls_pair_from_env(ssl_certfile, ssl_keyfile)
    _require_valid_tls_flags(
        ssl_certfile, ssl_keyfile, secure = secure, cloudflare = cloudflare, from_env = tls_from_env
    )
    runtime_gate_handoff = _studio_runtime_gate.consume_runtime_gate_handoff()
    runtime_gate_acquire = _studio_runtime_gate.consume_runtime_gate_acquire()
    _preserve_cloudflare_intent(cloudflare, secure)

    if secure:
        if cloudflare is False:
            typer.echo(
                "Error: --secure requires the Cloudflare tunnel; do not combine it "
                "with --no-cloudflare.",
                err = True,
            )
            raise typer.Exit(2)
        if host not in ("127.0.0.1", "localhost", "::1"):
            typer.echo(
                "Note: --secure ignores -H (it binds loopback and serves only "
                "through the Cloudflare tunnel). Drop --secure to bind "
                f"{host} directly, or keep --secure for a tunnel-only public link.",
                err = True,
            )
        host = "127.0.0.1"

    host = _normalize_wildcard_bind_host(host)
    _require_unambiguous_ephemeral_bind(host, port)

    if verbose:
        _enable_verbose_access_logs()
    if disable_dns_pinning:
        os.environ["UNSLOTH_STUDIO_DISABLE_DNS_PINNING"] = "1"
    else:
        os.environ.setdefault("UNSLOTH_STUDIO_DISABLE_DNS_PINNING", "0")

    # Resolve the launcher before the headless gate strips the seeded password; a later abort would block login.
    studio_venv_dir = STUDIO_HOME / "unsloth_studio"
    in_studio_venv = _running_in_studio_venv(studio_venv_dir)
    # An HSA override that contradicts single-arch wheels fails every kernel launch (#7331).
    _clear_hsa_override_before_launch(silent = silent)
    studio_python = run_py = None
    resolved_frontend = frontend
    if not in_studio_venv:
        studio_python = _studio_venv_python()
        run_py = _find_run_py()
        if not (studio_python and run_py):
            typer.echo("Unsloth Studio not set up. Run install.sh first.")
            raise typer.Exit(1)
        resolved_frontend = _require_servable_frontend_or_exit(
            frontend = resolved_frontend,
            api_only = api_only,
            cloudflare = cloudflare,
            host = host,
            secure = secure,
        )
        # Non-public / api-only launches still forward a resolved dist, for the same silent 404.
        if resolved_frontend is None and not api_only:
            resolved_frontend = _find_frontend_dist()
    else:
        # No re-exec here: validate frontend and backend before the headless gate strips the seeded password.
        resolved_frontend = _require_servable_frontend_or_exit(
            frontend = resolved_frontend,
            api_only = api_only,
            cloudflare = cloudflare,
            host = host,
            secure = secure,
        )
        _validate_inproc_backend_before_strip(
            cloudflare = cloudflare, host = host, secure = secure, api_only = api_only
        )

    _apply_supplied_password_before_launch(_password_prompt.resolve_supplied_password(password))
    os.environ.pop(_password_prompt.SUPPLIED_PASSWORD_ENV, None)

    _enforce_password_change_before_exposure(
        cloudflare = cloudflare,
        host = host,
        secure = secure,
        api_only = api_only,
        child_self_suppresses = _child_self_suppresses(
            in_studio_venv = in_studio_venv, child_run_py = run_py
        ),
    )

    if not in_studio_venv:
        if studio_python and run_py:
            if not silent:
                typer.echo("Launching Unsloth Studio... Please wait...")
            args = [
                str(studio_python),
                str(run_py),
                "--host",
                host,
                "--port",
                str(port),
                "--parallel",
                str(parallel),
            ]
            if resolved_frontend is not None:
                args.extend(["--frontend", str(resolved_frontend)])
            if silent:
                args.append("--silent")
            if api_only:
                args.append("--api-only")
            # An older run.py defaults --cloudflare on, so an unset default must be passed as --no-cloudflare.
            if cloudflare is True:
                args.append("--cloudflare")
            elif not secure:
                args.append("--no-cloudflare")
            args.append("--secure" if secure else "--no-secure")
            if enable_tools is True:
                args.append("--enable-tools")
            elif enable_tools is False:
                args.append("--disable-tools")
            if ssl_certfile is not None:
                args.extend(["--ssl-certfile", str(ssl_certfile)])
            if ssl_keyfile is not None:
                args.extend(["--ssl-keyfile", str(ssl_keyfile)])
            # On Windows os.execvp keeps the parent alive and Ctrl+C would orphan the child.
            if sys.platform == "win32":
                import subprocess as _sp

                # Without our std handles, CREATE_NO_WINDOW hides the console and `unsloth studio > log` captures nothing.
                with _studio_runtime_launch_guard(inherited = runtime_gate_handoff):
                    proc = _sp.Popen(
                        args,
                        stdout = _stream_for_subprocess(sys.stdout),
                        stderr = _stream_for_subprocess(sys.stderr),
                        **_windows_hidden_subprocess_kwargs(),
                    )
                try:
                    rc = proc.wait()
                except KeyboardInterrupt:
                    rc = proc.wait()
                if rc != 0:
                    typer.echo(
                        f"\nError: Unsloth server exited unexpectedly (code {rc}).",
                        err = True,
                    )
                    typer.echo(
                        "Check the error above. If a package is missing, "
                        "re-run: unsloth studio setup",
                        err = True,
                    )
                raise typer.Exit(rc)
            else:
                os.execvp(str(studio_python), args)
        else:
            typer.echo("Unsloth Studio not set up. Run install.sh first.")
            raise typer.Exit(1)

    with _studio_runtime_launch_guard(
        inherited = runtime_gate_handoff,
        wait = runtime_gate_acquire,
    ):
        with _studio_deps.studio_backend_imports("unsloth studio"):
            run_mod = _load_run_module()
        run_server = run_mod.run_server

        if not silent:
            launch_host = _openable_host_for_bind(run_mod, host)
            scheme = "https" if ssl_certfile is not None else "http"
            typer.echo(f"Starting Unsloth Studio on {scheme}://{_url_host(launch_host)}:{port}")

        run_kwargs = dict(
            host = host,
            port = port,
            silent = silent,
            api_only = api_only,
            llama_parallel_slots = parallel,
            cloudflare = cloudflare,
            secure = secure,
            enable_tools = enable_tools,
        )
        if ssl_certfile is not None or ssl_keyfile is not None:
            run_kwargs["ssl_certfile"] = str(ssl_certfile) if ssl_certfile else None
            run_kwargs["ssl_keyfile"] = str(ssl_keyfile) if ssl_keyfile else None
        if resolved_frontend is not None:
            run_kwargs["frontend_path"] = resolved_frontend
        _drop_refused_shim()
        run_mod._on_secure_link_wait = _release_studio_runtime_launch_guard
        run_server(**run_kwargs)

    _graceful_shutdown_on_sigterm()
    getattr(run_mod, "_forget_running_models_on_hangup", lambda: None)()
    try:
        if run_mod._shutdown_event is not None:
            # Event.wait() with no timeout blocks at C level on Linux and swallows SIGINT.
            while not run_mod._shutdown_event.is_set():
                run_mod._shutdown_event.wait(timeout = 1)
        else:
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        getattr(run_mod, "_note_quit_signal", lambda: None)()
        run_mod._graceful_shutdown(run_mod._server)
        typer.echo("\nShutting down...")
    finally:
        getattr(run_mod, "_wait_for_server_shutdown", lambda: None)()
    # The desktop app and an in-venv `unsloth studio` serve from here, not run.py's __main__.
    getattr(run_mod, "_exit_without_finalizing", lambda: None)()


def _split_repo_variant(model_arg: str) -> tuple[str, Optional[str]]:
    """Split `org/name:variant` like llama.cpp's `-hf`; local paths and Windows drives pass through."""
    s = model_arg.strip()
    if not s:
        return s, None
    if s.startswith(("/", "./", "../", "~")) or s == ".":
        return s, None
    # Windows drive letter: the colon is a path separator.
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        return s, None
    if ":" not in s:
        return s, None
    repo, _, variant = s.rpartition(":")
    if not repo or not variant:
        return s, None
    # Quant labels never contain a slash; `foo:bar/baz` is not repo:variant.
    if "/" in variant:
        return s, None
    return repo, variant


def _consume_legacy_short_aliases(
    args: List[str], aliases: tuple[str, ...], current: Optional[str], canonical: str
) -> tuple[Optional[str], List[str]]:
    """Pop exact legacy shorts only; clusters like `-mg`/`-fa` stay for llama-server."""
    out: List[str] = []
    value = current
    i, n = 0, len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            out.extend(args[i:])
            break
        name, sep, inline = tok.partition("=")
        if name not in aliases:
            out.append(tok)
            i += 1
            continue
        if value is not None:
            raise typer.BadParameter(f"{name} conflicts with {canonical} already provided")
        if sep:
            if inline == "":
                raise typer.BadParameter(f"{name} requires a non-empty value")
            value = inline
            i += 1
        elif i + 1 < n:
            nxt = args[i + 1]
            # `--long` is unambiguously a flag; single-dash `-x` may be a path.
            if nxt.startswith("--") and nxt != "--":
                raise typer.BadParameter(f"{name} expects a value but got the flag {nxt}")
            value = nxt
            i += 2
        else:
            raise typer.BadParameter(f"{name} requires a value")
    return value, out


class _LlamaPassthroughCommand(TyperCommand):
    """Pass unknown short tokens to llama-server whole; Click would split `-dev` into `-de` plus our -v."""

    def make_parser(self, ctx):
        parser = super().make_parser(ctx)
        match_short = getattr(parser, "_match_short_opt", None)
        short_opts = getattr(parser, "_short_opt", None)
        if match_short is None or short_opts is None or not ctx.ignore_unknown_options:
            return parser

        def _match_short_opt(arg, state):
            if len(arg) > 2 and arg[:2] not in short_opts:
                state.largs.append(arg)
                return
            match_short(arg, state)

        parser._match_short_opt = _match_short_opt
        return parser


_RUN_PANEL_MODEL = "Model"
_RUN_PANEL_SERVER = "Server & network"
_RUN_PANEL_TOOLS = "Tool calls"
_RUN_PANEL_SAMPLING = "Sampling"
_RUN_PANEL_ADVANCED = "Advanced"


@studio_app.command(
    cls = _LlamaPassthroughCommand,
    context_settings = {
        "allow_extra_args": True,
        "ignore_unknown_options": True,
    },
)
def run(
    ctx: typer.Context,
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-hf",
        "--hf-repo",
        # `-m` / `-hfr` removed (Click clusters `-mg`/`-md`); the legacy shim still takes exact matches.
        rich_help_panel = _RUN_PANEL_MODEL,
        help = (
            "Model path or HF repo. Accepts llama.cpp-style "
            "`org/repo:variant` syntax. `-hf` / `--hf-repo` match "
            "llama-server's spelling. An AMD Ryzen AI NPU model is "
            "`lemonade:<id>` or its bare id, e.g. `qwen3-0.6b-FLM`."
        ),
    ),
    gguf_variant: Optional[str] = typer.Option(
        None,
        "--gguf-variant",
        rich_help_panel = _RUN_PANEL_MODEL,
        help = "GGUF quant variant (e.g. UD-Q4_K_XL)",
    ),
    engram: Optional[str] = typer.Option(
        None,
        "--engram",
        rich_help_panel = _RUN_PANEL_MODEL,
        help = (
            "Engram table precision for a GGUF repo that publishes standalone tables "
            "(e.g. Q8_0, MXFP8 or BF16), used in place of the quant's own table. It is "
            "downloaded on first use. Default: the table the quant ships with."
        ),
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        rich_help_panel = _RUN_PANEL_ADVANCED,
        help = "Log every API request, including the high-frequency polling that is "
        "deduplicated by default.",
    ),
    max_seq_length: int = typer.Option(
        0,
        "--max-seq-length",
        "--context-length",
        rich_help_panel = _RUN_PANEL_MODEL,
        help = "Runtime context length in tokens (0 = model default for GGUF; 2048 for hub "
        "models). --context-length works too.",
    ),
    gpu_memory_mode: Literal["auto", "manual"] = typer.Option(
        "auto",
        "--gpu-memory-mode",
        rich_help_panel = _RUN_PANEL_MODEL,
        help = (
            "GPU memory strategy for GGUF models. Auto lets Unsloth select GPUs "
            "and cap context to fit VRAM. Manual with default layers and context "
            "delegates placement and sizing to llama.cpp --fit, which uses every GPU; "
            "one GPU is planned as auto."
        ),
    ),
    speculative_type: Optional[SpeculativeType] = typer.Option(
        None,
        "--speculative-type",
        rich_help_panel = _RUN_PANEL_MODEL,
        help = (
            "Speculative decoding mode for GGUF models. DSpark automatically uses a "
            "matching dspark-*.gguf sidecar when available. Default: unset (Unsloth auto)."
        ),
    ),
    spec_draft_n_max: Optional[int] = typer.Option(
        None,
        "--spec-draft-n-max",
        min = 1,
        max = 16,
        rich_help_panel = _RUN_PANEL_MODEL,
        help = "Maximum draft tokens per step for MTP or DSpark (1..16).",
    ),
    load_in_4bit: bool = typer.Option(
        True, "--load-in-4bit/--no-load-in-4bit", rich_help_panel = _RUN_PANEL_MODEL
    ),
    api_key_name: str = typer.Option(
        "cli",
        "--api-key-name",
        rich_help_panel = _RUN_PANEL_ADVANCED,
        help = "Label for the API key reused across runs",
    ),
    port: int = typer.Option(8888, "--port", "-p", rich_help_panel = _RUN_PANEL_SERVER),
    host: str = typer.Option("127.0.0.1", "--host", "-H", rich_help_panel = _RUN_PANEL_SERVER),
    frontend: Optional[Path] = typer.Option(None, "--frontend", rich_help_panel = _RUN_PANEL_SERVER),
    api_only: bool = typer.Option(
        False,
        "--api-only",
        rich_help_panel = _RUN_PANEL_SERVER,
        help = "Serve only the API (no web UI), for a headless model server. "
        "Pairs with --secure to expose the API over the Cloudflare link alone.",
    ),
    silent: bool = typer.Option(False, "--silent", "-q", rich_help_panel = _RUN_PANEL_ADVANCED),
    enable_tools: Optional[bool] = typer.Option(
        None,
        "--enable-tools/--disable-tools",
        rich_help_panel = _RUN_PANEL_TOOLS,
        help = (
            "Force server-side tools (web search, code execution) on or off for "
            "every request. Default: on for every bind, with a request's own "
            "enable_tools: false (what the Unsloth UI sends) honored. /v1/messages "
            "takes the on direction per request (enable_tools) because it has no "
            "confirmation channel; the off direction still applies everywhere."
        ),
    ),
    disable_dns_pinning: bool = typer.Option(
        False,
        "--disable-dns-pinning",
        rich_help_panel = _RUN_PANEL_TOOLS,
        help = "Send the hostname (not the validated IP) in web fetches that go through an "
        "explicitly configured HTTP(S)_PROXY, so the proxy can apply hostname policy and "
        "TLS interception. Direct fetches stay pinned to the validated IP.",
    ),
    tool_call_healing: Optional[bool] = typer.Option(
        None,
        "--enable-tool-call-healing/--disable-tool-call-healing",
        rich_help_panel = _RUN_PANEL_TOOLS,
        help = (
            "Promote text-form tool calls (small GGUFs often emit <tool_call>...) "
            "back into structured calls on the client-tool passthrough. Default: on. "
            "An explicit --disable-tool-call-healing is an absolute server kill-switch."
        ),
    ),
    tool_call_nudging: Optional[bool] = typer.Option(
        None,
        "--enable-tool-call-nudging/--disable-tool-call-nudging",
        rich_help_panel = _RUN_PANEL_TOOLS,
        help = (
            "On the non-streaming client-tool passthrough, retry once with a short "
            "nudge when the model emitted a tool signal that healing could not repair. "
            "Default: on. No effect on streaming requests or the server-side agentic loop."
        ),
    ),
    temperature: Optional[float] = typer.Option(
        None,
        "--temperature",
        min = 0.0,
        max = 2.0,
        rich_help_panel = _RUN_PANEL_SAMPLING,
        help = (
            "Pin the sampling temperature for every request that omits it, overriding the "
            "model's recommended value. Default: unset (use the per-model recommendation)."
        ),
    ),
    top_p: Optional[float] = typer.Option(
        None,
        "--top-p",
        min = 0.0,
        max = 1.0,
        rich_help_panel = _RUN_PANEL_SAMPLING,
        help = "Pin top-p (nucleus) sampling. Default: unset (per-model recommendation).",
    ),
    top_k: Optional[int] = typer.Option(
        None,
        "--top-k",
        min = -1,
        max = 100,
        rich_help_panel = _RUN_PANEL_SAMPLING,
        help = "Pin top-k sampling. Default: unset (per-model recommendation).",
    ),
    min_p: Optional[float] = typer.Option(
        None,
        "--min-p",
        min = 0.0,
        max = 1.0,
        rich_help_panel = _RUN_PANEL_SAMPLING,
        help = "Pin min-p sampling threshold. Default: unset (per-model recommendation).",
    ),
    repetition_penalty: Optional[float] = typer.Option(
        None,
        "--repetition-penalty",
        min = 1.0,
        max = 2.0,
        rich_help_panel = _RUN_PANEL_SAMPLING,
        help = "Pin the repetition penalty. Default: unset (per-model recommendation).",
    ),
    presence_penalty: Optional[float] = typer.Option(
        None,
        "--presence-penalty",
        min = 0.0,
        max = 2.0,
        rich_help_panel = _RUN_PANEL_SAMPLING,
        help = "Pin the presence penalty. Default: unset (per-model recommendation).",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        rich_help_panel = _RUN_PANEL_ADVANCED,
        help = "Accepted for backward compatibility; the tool policy no longer prompts.",
    ),
    parallel: int = typer.Option(
        _PARALLEL_DEFAULT_RUN,
        "--parallel",
        "--n-parallel",
        "-np",
        min = _PARALLEL_MIN,
        max = _PARALLEL_MAX,
        rich_help_panel = _RUN_PANEL_SERVER,
        help = (
            "llama-server parallel decode slots. N requests share one "
            "loaded model and one KV cache of the full context "
            "(--kv-unified), so a single request can use all of it. "
            "llama.cpp builds without --kv-unified fall back to one slot. "
            "The Unsloth run settings (Parallel Slots) can override it per "
            "load."
        ),
    ),
    cloudflare: Optional[bool] = typer.Option(
        None,
        "--cloudflare/--no-cloudflare",
        rich_help_panel = _RUN_PANEL_SERVER,
        help = "Expose Unsloth on a PUBLIC internet URL via a free Cloudflare HTTPS "
        "tunnel, for non-api-only wildcard binds (0.0.0.0 or ::). Off by default; "
        "pass --cloudflare to enable it (--secure implies it). The Remote access "
        "'Start automatically' setting also starts one on every launch, on any host. "
        "--no-cloudflare forces both off but does not change a raw wildcard bind.",
    ),
    secure: bool = typer.Option(
        False,
        "--secure/--no-secure",
        rich_help_panel = _RUN_PANEL_SERVER,
        help = "Expose ONLY a Cloudflare HTTPS link: bind localhost and fail closed "
        "if the tunnel can't start. Without it, --no-secure also serves the raw "
        "0.0.0.0 port, which is reachable from anywhere on the network.",
    ),
    not_secure: bool = typer.Option(
        False,
        "--not-secure",
        hidden = True,
        help = "Deprecated alias for --no-secure.",
    ),
    tensor_parallel: bool = typer.Option(
        False,
        "--tensor-parallel/--no-tensor-parallel",
        rich_help_panel = _RUN_PANEL_MODEL,
        help = (
            "Split a GGUF across GPUs by tensor (--split-mode tensor) instead of "
            "by layer. Multi-GPU only (no effect on one GPU); dense models gain "
            "decode speed, MoE usually don't."
        ),
    ),
    engine: Literal["auto", "vllm", "sglang", "strata"] = typer.Option(
        "auto",
        "--engine",
        rich_help_panel = _RUN_PANEL_MODEL,
        help = (
            "Serve a safetensors model with vLLM or SGLang (Linux NVIDIA, or Windows through "
            "WSL2), or a GGUF quant with Strata, instead of Unsloth Studio's default backend. "
            "Installed on first use after a confirmation (--yes skips it)."
        ),
    ),
    engine_precision: Literal["auto", "bf16", "fp16", "int4", "int8", "fp8"] = typer.Option(
        "auto",
        "--engine-precision",
        rich_help_panel = _RUN_PANEL_MODEL,
        help = "Weight precision for --engine vllm/sglang (auto keeps the checkpoint's).",
    ),
    start_api_key_marker: bool = typer.Option(
        False,
        "--start-api-key-marker",
        hidden = True,
        help = "Emit an early API key marker for the unsloth start parent process.",
    ),
    password: str = typer.Option(
        "",
        "--password",
        rich_help_panel = _RUN_PANEL_ADVANCED,
        help = "Set the INITIAL admin password non-interactively (headless setups), "
        "only when none is set yet. Also reads the UNSLOTH_STUDIO_PASSWORD env var, or "
        "`--password -` to read one line from stdin. A literal value is visible in the "
        "process list and shell history. Rotate later with `unsloth studio reset-password`.",
    ),
    engine_parallelism: Literal["tensor", "pipeline", "data"] = typer.Option(
        "tensor",
        "--engine-parallelism",
        rich_help_panel = _RUN_PANEL_MODEL,
        help = (
            "How --engine vllm/sglang uses several GPUs: tensor splits each layer, pipeline "
            "splits the layers, data runs one replica per GPU and spreads requests across "
            "them. pipeline and data use every visible GPU unless --gpus narrows it."
        ),
    ),
    gpus: Optional[str] = typer.Option(
        None,
        "--gpus",
        rich_help_panel = _RUN_PANEL_MODEL,
        help = (
            "Comma-separated GPU indices to load the model on, for example 0,1 (the "
            "Unsloth Studio GPU picker). Default: automatic selection."
        ),
    ),
):
    """Start Unsloth, load a model, print an API key -- one-liner server.

    Unknown flags pass through to llama-server (GGUF only). Unsloth
    rejects managed flags with HTTP 400: model identity, network
    (--host/--port/--path/--api-prefix/--reuse-port), auth/TLS
    (--api-key/--ssl-*), single-model UI (--ui/--models-*/--webui),
    and parallel slots (use --parallel above). Full denylist in
    studio/backend/core/inference/llama_server_args.py. Other knobs
    (-c, -ngl, --jinja, --flash-attn, -t, ...) pass through and
    last-wins-override Unsloth's auto-set value.

    Example:
        unsloth studio run --model unsloth/Qwen3-1.7B-GGUF --gguf-variant UD-Q4_K_XL
        unsloth studio run --model unsloth/Qwen3-1.7B-GGUF --temperature 0.7 --seed 42 --parallel 8
        unsloth studio run --model some-model --chat-template-file /path/to/tpl.jinja
        unsloth studio run --model unsloth/Qwen3-27B-GGUF --gguf-variant Q8_0 --tensor-parallel
        unsloth studio run --model unsloth/Qwen3-8B --engine vllm --engine-parallelism data
        unsloth studio run --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --engine strata
    """
    # Passed via env, so an older re-exec target ignores it instead of treating it as a llama-server arg.
    inherited_start_api_key_marker = _consume_start_api_key_marker_env()
    start_api_key_marker = start_api_key_marker or inherited_start_api_key_marker
    start_tools_default = os.environ.pop(_START_TOOLS_DEFAULT_ENV, None) == "1"
    runtime_gate_handoff = _studio_runtime_gate.consume_runtime_gate_handoff()
    # The group callback skips its own clear when a subcommand is named, so clear it here (#7331).
    _clear_hsa_override_before_launch(silent = bool(silent))

    secure = _resolve_secure(secure, not_secure)
    _preserve_cloudflare_intent(cloudflare, secure)
    extra_llama_args: List[str] = list(ctx.args) if ctx.args else []

    # The backend reads this from the env at import, so set it before any re-exec.
    _healing_disabled = (
        os.environ.get("UNSLOTH_DISABLE_TOOL_CALL_HEALING") == "1"
        if tool_call_healing is None
        else not tool_call_healing
    )
    os.environ["UNSLOTH_DISABLE_TOOL_CALL_HEALING"] = "1" if _healing_disabled else "0"
    if tool_call_nudging is not None:
        os.environ["UNSLOTH_TOOL_CALL_NUDGE"] = "1" if tool_call_nudging else "0"
    elif "UNSLOTH_TOOL_CALL_NUDGE" not in os.environ:
        os.environ["UNSLOTH_TOOL_CALL_NUDGE"] = "1"

    # UNSLOTH_SAMPLING_* overrides client and per-model values, so write only explicitly set flags.
    for _sampling_env, _sampling_value in (
        ("UNSLOTH_SAMPLING_TEMPERATURE", temperature),
        ("UNSLOTH_SAMPLING_TOP_P", top_p),
        ("UNSLOTH_SAMPLING_TOP_K", top_k),
        ("UNSLOTH_SAMPLING_MIN_P", min_p),
        ("UNSLOTH_SAMPLING_REPETITION_PENALTY", repetition_penalty),
        ("UNSLOTH_SAMPLING_PRESENCE_PENALTY", presence_penalty),
    ):
        if _sampling_value is not None:
            os.environ[_sampling_env] = str(_sampling_value)

    # Set before any re-exec. --log-verbose keeps llama-server's own -v passthrough working.
    added_log_verbose = False
    if verbose:
        _enable_verbose_access_logs()
        if engine == "auto" and not any(
            a in ("--verbose", "-v", "--log-verbose") for a in extra_llama_args
        ):
            extra_llama_args.append("--log-verbose")
            added_log_verbose = True
    if disable_dns_pinning:
        os.environ["UNSLOTH_STUDIO_DISABLE_DNS_PINNING"] = "1"
    else:
        os.environ.setdefault("UNSLOTH_STUDIO_DISABLE_DNS_PINNING", "0")

    model, extra_llama_args = _consume_legacy_short_aliases(
        extra_llama_args,
        ("-m", "-hfr"),
        model,
        "--model",
    )
    legacy_frontend, extra_llama_args = _consume_legacy_short_aliases(
        extra_llama_args,
        ("-f",),
        str(frontend) if frontend is not None else None,
        "--frontend",
    )
    if legacy_frontend is not None and frontend is None:
        frontend = Path(legacy_frontend)

    if model is None:
        typer.echo(
            "Error: Missing option '--model' / '-hf' / '--hf-repo' "
            "(legacy aliases '-m' / '-hfr' are still accepted).",
            err = True,
        )
        raise typer.Exit(2)

    from unsloth_cli._npu import npu_model_path

    # An NPU model's `lemonade:` prefix is not a llama.cpp `repo:variant` split.
    npu_path = npu_model_path(model)
    if npu_path:
        if added_log_verbose:
            extra_llama_args.remove("--log-verbose")
        if gguf_variant or extra_llama_args or engine != "auto":
            typer.echo(
                "Error: NPU models run on FastFlowLM; --gguf-variant, --engine and "
                "llama-server flags do not apply to them.",
                err = True,
            )
            raise typer.Exit(2)
        model = npu_path
    parsed_repo, embedded_variant = (model, None) if npu_path else _split_repo_variant(model)
    if embedded_variant:
        if gguf_variant and gguf_variant != embedded_variant:
            typer.echo(
                f"Error: --model embeds variant '{embedded_variant}' but "
                f"--gguf-variant '{gguf_variant}' was also provided.",
                err = True,
            )
            raise typer.Exit(1)
        model = parsed_repo
        gguf_variant = gguf_variant or embedded_variant
    if engine == "strata":
        unused = [
            flag
            for flag, given in (
                ("llama-server flags", extra_llama_args),
                ("--engram", engram),
                ("--engine-precision", engine_precision != "auto"),
                ("--engine-parallelism", engine_parallelism != "tensor"),
                ("--parallel", parallel != _PARALLEL_DEFAULT_RUN),
                ("--speculative-type", speculative_type is not None),
                ("--spec-draft-n-max", spec_draft_n_max is not None),
                ("--tensor-parallel", tensor_parallel),
                ("--gpu-memory-mode", gpu_memory_mode != "auto"),
            )
            if given
        ]
        if unused:
            typer.echo(f"Error: --engine strata does not use {' or '.join(unused)}.", err = True)
            raise typer.Exit(2)
    conflict = _load_option_conflict(
        engine,
        engine_parallelism,
        gguf_variant,
        engram,
        llama_args = bool(extra_llama_args),
        npu = bool(npu_path),
    )
    if conflict:
        typer.echo(f"Error: {conflict}", err = True)
        raise typer.Exit(2)
    try:
        gpu_ids = _parse_gpu_ids(gpus)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err = True)
        raise typer.Exit(2)

    _require_bind_host(host)

    # --secure requires the tunnel; force a loopback bind so the raw port is never public.
    if secure:
        if cloudflare is False:
            typer.echo(
                "Error: --secure requires the Cloudflare tunnel; do not combine it "
                "with --no-cloudflare.",
                err = True,
            )
            raise typer.Exit(2)
        if host not in ("127.0.0.1", "localhost", "::1"):
            typer.echo(
                "Note: --secure ignores -H (it binds loopback and serves only "
                "through the Cloudflare tunnel). Drop --secure to bind "
                f"{host} directly, or keep --secure for a tunnel-only public link.",
                err = True,
            )
        host = "127.0.0.1"

    host = _normalize_wildcard_bind_host(host)
    _require_unambiguous_ephemeral_bind(host, port)

    # None applies the default without an override, so a request's enable_tools: false is honored.
    from unsloth_cli._tool_policy import is_external_host, resolve_tool_policy

    enable_tools = resolve_tool_policy(
        host = host,
        flag = enable_tools,
        yes = yes,
        silent = silent,
    )
    tools_off_by_default = start_tools_default and enable_tools is False

    studio_venv_dir = STUDIO_HOME / "unsloth_studio"
    in_studio_venv = _running_in_studio_venv(studio_venv_dir)
    reexeced = os.environ.pop(_STUDIO_REEXEC_ENV, None) == "1"
    if reexeced and not in_studio_venv:
        typer.echo(
            f"Error: re-launched through {studio_venv_dir} but still running from "
            f"{sys.prefix}, so not re-launching again. Check that UNSLOTH_STUDIO_HOME "
            "points at the Unsloth Studio install, or re-run: unsloth studio setup",
            err = True,
        )
        raise typer.Exit(1)
    studio_bin = None
    resolved_frontend = frontend
    if not in_studio_venv:
        studio_python = _studio_venv_python()
        if not studio_python:
            typer.echo("Unsloth Studio not set up. Run install.sh first.")
            raise typer.Exit(1)
        # Windows quarantine can delete the stub from a working venv, so the package check also counts.
        studio_bin = studio_python.parent / (
            "unsloth.exe" if platform.system() == "Windows" else "unsloth"
        )
        if not studio_bin.is_file() and not _managed_cli_package_present(studio_python):
            typer.echo("Unsloth venv missing 'unsloth' entry point. Re-run: unsloth studio setup")
            raise typer.Exit(1)
        resolved_frontend = _require_servable_frontend_or_exit(
            frontend = frontend,
            api_only = api_only,
            cloudflare = cloudflare,
            host = host,
            secure = secure,
        )
    else:
        resolved_frontend = _require_servable_frontend_or_exit(
            frontend = frontend,
            api_only = api_only,
            cloudflare = cloudflare,
            host = host,
            secure = secure,
        )
        _validate_inproc_backend_before_strip(
            cloudflare = cloudflare, host = host, secure = secure, api_only = api_only
        )

    _apply_supplied_password_before_launch(_password_prompt.resolve_supplied_password(password))
    os.environ.pop(_password_prompt.SUPPLIED_PASSWORD_ENV, None)

    # This re-exec may run an older console script, so it is not provably self-suppressing.
    _enforce_password_change_before_exposure(
        cloudflare = cloudflare,
        host = host,
        secure = secure,
        api_only = api_only,
        child_self_suppresses = _child_self_suppresses(
            in_studio_venv = in_studio_venv, child_run_py = None
        ),
    )

    if not in_studio_venv:
        # Application Control may block the generated unsloth.exe but not the signed python.exe.
        if sys.platform == "win32":
            launch_head = _managed_cli_argv(studio_python)
        elif _resolved_or_self(studio_venv_dir) != studio_venv_dir:
            # Older child CLIs loop via the console script's resolved shebang; python keeps the link.
            launch_head = [str(studio_python), "-c", _WINDOWS_CLI_ENTRYPOINT]
        else:
            launch_head = [str(studio_bin)]
        args = [
            *launch_head,
            "studio",
            "run",
            "--model",
            model,
            "--max-seq-length",
            str(max_seq_length),
            "--api-key-name",
            api_key_name,
            "--port",
            str(port),
            "--host",
            host,
        ]
        if gpu_memory_mode != "auto":
            args.extend(["--gpu-memory-mode", gpu_memory_mode])
        if gguf_variant:
            args.extend(["--gguf-variant", gguf_variant])
        if engram:
            args.extend(["--engram", engram])
        if speculative_type is not None:
            args.extend(["--speculative-type", speculative_type])
        if spec_draft_n_max is not None:
            args.extend(["--spec-draft-n-max", str(spec_draft_n_max)])
        # Explicit polarity: a future default flip on one layer must not invert the other.
        args.append("--load-in-4bit" if load_in_4bit else "--no-load-in-4bit")
        # Pass an auto-found frontend too, not just a user-supplied one: the child may not find it and would abort.
        if resolved_frontend is not None:
            args.extend(["--frontend", str(resolved_frontend)])
        if api_only:
            args.append("--api-only")
        if silent:
            args.append("--silent")
        if enable_tools is True:
            args.append("--enable-tools")
        elif enable_tools is False:
            args.append("--disable-tools")
        if yes:
            args.append("--yes")
        # Typer claims --parallel outside ctx.args; without this the child reverts to its default.
        args.extend(["--parallel", str(parallel)])
        # Explicit polarity: an older studio venv that defaults to cloudflare-on must not enable the tunnel.
        if cloudflare is True:
            args.append("--cloudflare")
        elif not secure:
            args.append("--no-cloudflare")
        args.append("--secure" if secure else "--no-secure")
        args.append("--tensor-parallel" if tensor_parallel else "--no-tensor-parallel")
        if engine != "auto":
            args.extend(["--engine", engine, "--engine-precision", engine_precision])
        # Only when set: an older studio-venv CLI would hand unknown flags to llama-server.
        if engine_parallelism != "tensor":
            args.extend(["--engine-parallelism", engine_parallelism])
        if gpu_ids:
            args.extend(["--gpus", ",".join(str(i) for i in gpu_ids)])
        if verbose:
            args.append("--verbose")
        if extra_llama_args:
            args.extend(extra_llama_args)

        if start_api_key_marker:
            os.environ[_START_API_KEY_MARKER_ENV] = "1"
        if start_tools_default:
            os.environ[_START_TOOLS_DEFAULT_ENV] = "1"
        os.environ[_STUDIO_REEXEC_ENV] = "1"
        try:
            if sys.platform == "win32":
                with _studio_runtime_launch_guard(inherited = runtime_gate_handoff) as gate_held:
                    popen_kwargs = {}
                    if gate_held:
                        popen_kwargs["env"] = _studio_runtime_gate.runtime_gate_child_environment()
                    proc = subprocess.Popen(args, **popen_kwargs)
                try:
                    rc = proc.wait()
                except KeyboardInterrupt:
                    rc = proc.wait()
                raise typer.Exit(rc)
            else:
                os.execvp(args[0], args)
        finally:
            os.environ.pop(_START_API_KEY_MARKER_ENV, None)
            os.environ.pop(_START_TOOLS_DEFAULT_ENV, None)
            os.environ.pop(_STUDIO_REEXEC_ENV, None)

    with _studio_deps.studio_backend_imports("unsloth studio"):
        run_mod = _load_run_module()
    run_server = run_mod.run_server

    # Must be set before uvicorn binds, through the import path the route handlers use.
    from state.tool_policy import set_tool_policy, set_tool_policy_default

    set_tool_policy_default(None if tools_off_by_default else True)
    set_tool_policy(None if tools_off_by_default else enable_tools)

    run_kwargs = dict(
        host = host,
        port = port,
        silent = True,
        api_only = api_only,
        llama_parallel_slots = parallel,
        cloudflare = cloudflare,
        secure = secure,
        emit_tauri_port = False,
        abort_if_own_studio = False,
    )
    if resolved_frontend is not None:
        run_kwargs["frontend_path"] = resolved_frontend
    with _studio_runtime_launch_guard(inherited = runtime_gate_handoff):
        _drop_refused_shim()
        run_mod._on_secure_link_wait = _release_studio_runtime_launch_guard
        app = run_server(**run_kwargs)
    actual_port = getattr(app.state, "server_port", port) or port

    from studio.backend.run import _graceful_shutdown, _server

    try:
        request_host = getattr(app.state, "server_request_host", None)
        if not isinstance(request_host, str) or not request_host:
            typer.echo("Error: server did not expose its bound address.", err = True)
            raise typer.Exit(1)
        if not silent:
            typer.echo("Starting Unsloth Studio...")
        if not _wait_for_server(actual_port, request_host = request_host):
            typer.echo("Error: server did not become healthy within 30 seconds.", err = True)
            raise typer.Exit(1)

        api_key = _create_api_key_inprocess(api_key_name)
        if start_api_key_marker:
            typer.echo(f"UNSLOTH_START_PORT: {actual_port}")
            typer.echo(f"UNSLOTH_START_API_KEY: {api_key}")

        if engine != "auto":
            try:
                _ensure_engine_installed(engine, yes, silent)
            except RuntimeError as exc:
                typer.echo(f"Error: {exc}", err = True)
                raise typer.Exit(1)
        if npu_path:
            from unsloth_cli._npu import prepare_npu_model
            def _npu_request(method, path, payload, timeout):
                import urllib.request
                request = urllib.request.Request(
                    f"http://{_url_host(request_host)}:{actual_port}{path}",
                    data = None if payload is None else json.dumps(payload).encode(),
                    headers = {
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                    },
                    method = method,
                )
                return _direct_urlopen(request, timeout = timeout)

            try:
                model = prepare_npu_model(
                    _npu_request,
                    model,
                    (lambda _line: None) if silent else typer.echo,
                )
            except RuntimeError as exc:
                typer.echo(f"Error: {exc}", err = True)
                raise typer.Exit(1)
        if not silent:
            typer.echo(f"Loading model: {model}...")
        try:
            result = _load_model_via_http(
                port = actual_port,
                api_key = api_key,
                model = model,
                gguf_variant = gguf_variant,
                max_seq_length = max_seq_length,
                load_in_4bit = load_in_4bit,
                gpu_memory_mode = gpu_memory_mode,
                tensor_parallel = tensor_parallel,
                speculative_type = speculative_type,
                spec_draft_n_max = spec_draft_n_max,
                llama_extra_args = extra_llama_args,
                request_host = request_host,
                engine = engine,
                engine_precision = engine_precision,
                engine_parallelism = engine_parallelism,
                gpu_ids = gpu_ids,
                engram_precision = engram,
            )
        except RuntimeError as exc:
            typer.echo(f"Error: {exc}", err = True)
            raise typer.Exit(1)
    except BaseException:
        _graceful_shutdown(_server)
        getattr(run_mod, "_wait_for_server_shutdown", lambda: None)()
        raise

    if result.get("memory_warning"):
        typer.echo(f"Warning: {result['memory_warning']}", err = True)
    loaded_model = result.get("model", model)
    display_variant = f" ({gguf_variant})" if gguf_variant else ""
    context_length_line = _format_context_length_line(result)

    display_host = _display_host_for_bind(run_mod, host)
    base_host = _openable_host_for_bind(run_mod, host)
    base_url = f"http://{_url_host(base_host)}:{actual_port}"
    sdk_base_url = f"{base_url}/v1"
    _cf_url = getattr(app.state, "cloudflare_url", None)
    if secure and _cf_url:
        sdk_base_url = f"{_cf_url}/v1"

    _tool_notice_fg = (217, 119, 87)
    _is_external = is_external_host(host)
    if tools_off_by_default:
        _tool_notice = "Server-side tools are off unless a request asks for them."
    elif enable_tools is False:
        _tool_notice = "Server-side tools are DISABLED (--disable-tools)."
    elif secure:
        _tool_notice = (
            "Server-side tools are ENABLED, reachable via the authenticated "
            "Cloudflare HTTPS tunnel. Anyone with the API key can run code on "
            "this machine. Do not share the API key. Pass --disable-tools to turn off."
        )
    elif _is_external:
        _tool_notice = (
            "Server-side tools are ENABLED and this port is network-reachable. "
            "Anyone who can reach it with the API key can run code on this "
            "machine. Do not share the API key. Pass --disable-tools to turn off."
        )
    else:
        _tool_notice = (
            "Server-side tools are ENABLED for loopback. Pass --disable-tools to turn off."
        )

    if not silent:
        typer.echo("")
        typer.echo("=" * 56)
        if secure and _cf_url:
            typer.echo(f"  Unsloth Studio running (secure) at {_cf_url}")
            typer.echo(f"  On this machine only: {base_url}")
        else:
            typer.echo(f"  Unsloth Studio running at {base_url}")
            _emit_run_cloudflare_notice(run_mod, host, display_host, actual_port, secure)
        typer.echo(f"  Model loaded: {loaded_model}{display_variant}")
        if context_length_line:
            typer.echo(context_length_line)
        typer.echo(f"  API Key:      {api_key}")
        typer.echo("")
        # An NPU model serves /v1/chat/completions only: no Anthropic or streaming Responses example.
        typer.echo("  OpenAI SDK base URL:" if npu_path else "  OpenAI / Anthropic SDK base URL:")
        typer.echo(f"    {sdk_base_url}")
        typer.echo("=" * 56)
        typer.secho(_tool_notice, fg = _tool_notice_fg, bold = True)
        typer.echo("")
        typer.echo("OpenAI Chat Completions:")
        typer.echo(f"  curl {sdk_base_url}/chat/completions \\")
        typer.echo(f'    -H "Authorization: Bearer {api_key}" \\')
        typer.echo('    -H "Content-Type: application/json" \\')
        typer.echo(
            """    -d '{"messages": [{"role": "user", "content": "Hello"}], "stream": true}'"""
        )
        typer.echo("")
        if not npu_path:
            typer.echo("Anthropic Messages:")
            typer.echo(f"  curl {sdk_base_url}/messages \\")
            typer.echo(f'    -H "Authorization: Bearer {api_key}" \\')
            typer.echo('    -H "Content-Type: application/json" \\')
            typer.echo(
                """    -d '{"max_tokens": 256, "messages": [{"role": "user", "content": "Hello"}], "stream": true}'"""
            )
            typer.echo("")
            typer.echo("OpenAI Responses:")
            typer.echo(f"  curl {sdk_base_url}/responses \\")
            typer.echo(f'    -H "Authorization: Bearer {api_key}" \\')
            typer.echo('    -H "Content-Type: application/json" \\')
            typer.echo("""    -d '{"input": "Hello", "stream": true}'""")
            typer.echo("")
    else:
        if secure and _cf_url:
            typer.echo(f"URL:     {_cf_url}")
            typer.echo(f"Local:   {base_url}")
        else:
            typer.echo(f"URL:     {base_url}")
            _emit_run_cloudflare_notice(run_mod, host, display_host, actual_port, secure)
        if context_length_line:
            typer.echo(context_length_line.strip())
        typer.echo(f"API Key: {api_key}")
        typer.secho(_tool_notice, fg = _tool_notice_fg, bold = True)

    _graceful_shutdown_on_sigterm()
    getattr(run_mod, "_forget_running_models_on_hangup", lambda: None)()
    try:
        if run_mod._shutdown_event is not None:
            while not run_mod._shutdown_event.is_set():
                run_mod._shutdown_event.wait(timeout = 1)
        else:
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        getattr(run_mod, "_note_quit_signal", lambda: None)()
        run_mod._graceful_shutdown(run_mod._server)
        typer.echo("\nShutting down...")
    finally:
        getattr(run_mod, "_wait_for_server_shutdown", lambda: None)()


_PID_FILE = STUDIO_HOME / "studio.pid"
PID_FILE_GLOB = "studio-*.pid"


def _pid_alive(pid: int) -> bool:
    """os.kill(pid, 0) raises WinError 87 on Windows, so psutil or tasklist decides there."""
    if sys.platform == "win32":
        try:
            import psutil

            # OpenProcess-based; access denied already counts as alive.
            return bool(psutil.pid_exists(int(pid)))
        except Exception:
            pass  # psutil is optional for the CLI install
        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {int(pid)}", "/NH", "/FO", "CSV"],
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 10,
            )
        except Exception:
            # Cannot determine; assume alive, taskkill no-ops if already gone.
            return True
        if out.returncode != 0:
            return True
        return f'"{int(pid)}"' in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _parse_pid_record(text: str) -> "tuple[int, RecordedStart, str | None] | None":
    lines = text.splitlines()
    if not lines or not lines[0].strip().isdigit():
        return None
    try:
        # isdigit() is not enough: "²".isdigit() is True but int() rejects it.
        pid = int(lines[0].strip())
    except ValueError:
        return None
    # kill(0) signals our whole process group; kill(1) is init. Never either.
    if pid < 2:
        return None
    created = recorded_start(lines)
    # Third line: the addresses run.py bound, absent in a legacy record.
    address = lines[2].strip() if len(lines) > 2 and lines[2].strip() else None
    return pid, created, address


def _read_pid_record(path: Path) -> "tuple[int, RecordedStart, str | None] | None":
    try:
        text = path.read_text(encoding = "utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return _parse_pid_record(text)


def _unlink_quietly(path: Path) -> None:
    """An undeletable record must not stop us reaching the other servers."""
    try:
        path.unlink(missing_ok = True)
    except OSError as e:
        typer.echo(f"Could not remove PID file {path.name}: {e}", err = True)


def _report_unreadable(paths: "list[Path]") -> None:
    names = ", ".join(sorted(p.name for p in paths))
    typer.echo(
        f"Could not read {len(paths)} PID file(s): {names}. A server recorded "
        f"there may still be running; re-run with permission to read "
        f"{STUDIO_HOME} to stop it.",
        err = True,
    )


def _pid_file_entries(
    unreadable: "list[Path] | None" = None,
) -> "list[tuple[int, list[RecordedStart], list[Path]]]":
    """Per PID so a second SIGTERM cannot hard-kill; stale files never veto a live server."""
    by_pid: "dict[int, tuple[list[RecordedStart], list[Path]]]" = {}
    try:
        paths = sorted(STUDIO_HOME.glob(PID_FILE_GLOB)) + [_PID_FILE]
    except OSError:
        paths = [_PID_FILE]
    seen = set()
    for path in paths:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            text = path.read_text(encoding = "utf-8")
        except (OSError, UnicodeDecodeError) as e:
            # Unreadable is not invalid: a root-owned or mid-write record may belong to a live server.
            typer.echo(f"Cannot read PID file {path.name}: {e}", err = True)
            if unreadable is not None:
                unreadable.append(path)
            continue
        record = _parse_pid_record(text)
        if record is None:
            typer.echo(f"Ignoring invalid PID file {path.name}")
            _unlink_quietly(path)
            continue
        pid, created, _address = record
        created_times, files = by_pid.setdefault(pid, ([], []))
        created_times.append(created)
        files.append(path)
    return [(pid, times, files) for pid, (times, files) in by_pid.items()]


def _pid_is_studio_server(pid: int, created_times: "Sequence[RecordedStart]" = ()) -> bool:
    return pid_start_matches(pid, created_times)


def _graceful_shutdown_on_sigterm() -> None:
    """Route SIGTERM into the Ctrl+C path, which saves a running training job before anything is killed."""
    import signal as _signal

    def _handler(signum, frame):
        # Restore the default so a second signal force-quits if the shutdown stalls.
        _signal.signal(_signal.SIGTERM, _signal.SIG_DFL)
        raise KeyboardInterrupt

    _signal.signal(_signal.SIGTERM, _handler)


def _signal_stop(pid: int) -> "str | None":
    import signal as _signal

    if pid < 2:
        return f"refusing to signal PID {pid}"
    try:
        if sys.platform == "win32":
            # /T also stops llama-server children, which otherwise keep GPU and port.
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check = True)
        else:
            os.kill(pid, _signal.SIGTERM)
    except ProcessLookupError:
        return None
    except Exception as e:
        return str(e)
    return None


@studio_app.command()
def stop():
    """Stop every running Unsloth Studio server for this STUDIO_HOME.

    The port fallback can leave more than one running, so stop them all.
    """
    unreadable: "list[Path]" = []
    entries = _pid_file_entries(unreadable)
    if not entries:
        if unreadable:
            # The servers behind unreadable records may still be running, so do not report success.
            _report_unreadable(unreadable)
            raise typer.Exit(1)
        typer.echo("No running Unsloth server found (no PID file).")
        raise typer.Exit(0)

    signalled, failed, unverified = [], [], []
    for pid, created_times, paths in entries:
        if not _pid_alive(pid):
            for path in paths:
                _unlink_quietly(path)
            continue
        if not _pid_is_studio_server(pid, created_times):
            if pid_reuse_proven(pid, created_times):
                for path in paths:
                    _unlink_quietly(path)
                continue
            unverified.append(pid)
            typer.echo(
                f"Could not verify Unsloth server identity (PID {pid}); kept its PID files.",
                err = True,
            )
            continue
        error = _signal_stop(pid)
        if error is not None:
            failed.append((pid, error))
            typer.echo(f"Failed to stop Unsloth server (PID {pid}): {error}", err = True)
            continue
        typer.echo(f"Sent shutdown signal to Unsloth server (PID {pid}).")
        signalled.append((pid, paths))

    if not signalled and not failed:
        if unverified:
            raise typer.Exit(1)
        if unreadable:
            _report_unreadable(unreadable)
            raise typer.Exit(1)
        typer.echo("No running Unsloth server found (cleaned up stale PID files).")
        raise typer.Exit(0)

    pending = list(signalled)
    step = 0.5 if sys.platform == "win32" else 0.05
    for attempt in range(round(5 / step) + 1):
        if not pending:
            break
        if attempt:
            time.sleep(step)
        for entry in list(pending):
            pid, paths = entry
            if not _pid_alive(pid):
                for path in paths:
                    _unlink_quietly(path)
                pending.remove(entry)

    stopped = len(signalled) - len(pending)
    if stopped:
        typer.echo(f"Unsloth server{'s' if stopped > 1 else ''} stopped ({stopped}).")
        if sys.platform == "win32":
            # taskkill /F ended the model servers too.
            from studio.backend.utils.gpu_stop import wake_card
            wake_card()
    for pid, _paths in pending:
        typer.echo(f"Unsloth server (PID {pid}) is shutting down (may take a few seconds).")
    if unreadable:
        _report_unreadable(unreadable)
    if failed or unreadable or unverified:
        raise typer.Exit(1)


def _wait_for_windows_setup_process(process) -> int:
    try:
        return process.wait()
    except BaseException:
        if process.poll() is not None:
            raise
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdin = subprocess.DEVNULL,
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
                check = False,
                **_windows_hidden_subprocess_kwargs(),
            )
        except BaseException:
            # taskkill interrupted or unavailable: hold the gate until setup exits naturally.
            pass
        while process.poll() is None:
            try:
                process.wait()
            except KeyboardInterrupt:
                continue
        raise


# -NoProfile drops $PSDefaultParameterValues, which may hold the only proxy out of a corporate host.
_PROXY_PROBE_BEGIN = "<<UNSLOTH_PROXY_DEFAULTS>>"
_PROXY_PROBE_END = "<</UNSLOTH_PROXY_DEFAULTS>>"

_PS_PROXY_PROBE = (
    "$ErrorActionPreference = 'SilentlyContinue'; "
    # PowerShell 5.1 writes redirected output in the console code page, which mangles non-ASCII proxies.
    "try { [Console]::OutputEncoding = "
    "New-Object System.Text.UTF8Encoding $false } catch { }; "
    "try { $OutputEncoding = [Console]::OutputEncoding } catch { }; "
    "$PSModuleAutoLoadingPreference = 'All'; "
    # Use the caller's host profile name, or this process loads the ConsoleHost profile.
    "$__unslothHostProfileName = $env:_UNSLOTH_PS_HOST_PROFILE; "
    # All-users first, PowerShell's own startup order, so a user profile overrides it by running last.
    "try { $__unslothProfiles = @($PROFILE.AllUsersAllHosts); "
    # ONLY the caller's host profile: other hosts' profiles can print, clobber the table, or exit.
    "if ($__unslothHostProfileName) { "
    "$__unslothProfiles += (Join-Path (Split-Path -Parent $PROFILE.AllUsersCurrentHost) "
    "$__unslothHostProfileName) }; "
    "$__unslothProfiles += $PROFILE.AllUsersCurrentHost; "
    "$__unslothProfiles += $PROFILE.CurrentUserAllHosts; "
    # Added, not substituted: VS Code sets TERM_PROGRAM=vscode for plain pwsh terminals too.
    "if ($__unslothHostProfileName) { "
    "$__unslothProfiles += (Join-Path (Split-Path -Parent $PROFILE.CurrentUserCurrentHost) "
    "$__unslothHostProfileName) }; "
    "$__unslothProfiles += $PROFILE.CurrentUserCurrentHost; "
    "foreach ($__unslothProfile in ($__unslothProfiles | Select-Object -Unique)) { "
    "if ($__unslothProfile -and (Test-Path -LiteralPath $__unslothProfile -PathType Leaf)) { "
    "try { . $__unslothProfile } catch { } } } } catch { }; "
    # Re-pinned: a profile may set [Console]::OutputEncoding, and the parent decodes UTF-8.
    "try { [Console]::OutputEncoding = "
    "New-Object System.Text.UTF8Encoding $false } catch { }; "
    "try { $OutputEncoding = [Console]::OutputEncoding } catch { }; "
    "$out = @{}; "
    "foreach ($k in @($PSDefaultParameterValues.Keys)) { "
    "if ($k -is [string] -and [regex]::IsMatch($k, ':Proxy(Credential|UseDefaultCredentials)?$', "
    "[System.Text.RegularExpressions.RegexOptions]::IgnoreCase)) { "
    "$v = $PSDefaultParameterValues[$k]; "
    "if ($v -is [uri]) { $out[$k] = $v.AbsoluteUri } "
    "elseif ($v -is [string] -or $v -is [bool]) { $out[$k] = $v } "
    # Serialize a script block's result: executable code must not cross the handoff.
    "elseif ($v -is [scriptblock]) { try { $r = & $v; "
    "if ($r -is [uri]) { $out[$k] = $r.AbsoluteUri } "
    "elseif ($r -is [string] -or $r -is [bool]) { $out[$k] = $r } } catch { } } } }; "
    # $out holds copies, and ConvertTo-Json:AsArray = $true would make this record an array.
    "$PSDefaultParameterValues = @{}; "
    # Frame the output so profile banners cannot break the parse; module-qualify cmdlets so aliases cannot.
    f"if ($out.Count -gt 0) {{ "
    f"Microsoft.PowerShell.Utility\\Write-Output '{_PROXY_PROBE_BEGIN}'; "
    f"$out | Microsoft.PowerShell.Utility\\ConvertTo-Json -Compress; "
    f"Microsoft.PowerShell.Utility\\Write-Output '{_PROXY_PROBE_END}' }}"
)


# What the CALLER's host names its own profile; an unidentifiable host gets none.
_HOST_PROFILE_BY_TERM_PROGRAM = {"vscode": "Microsoft.VSCode_profile.ps1"}


def _caller_host_profile_name() -> Optional[str]:
    term_program = (os.environ.get("TERM_PROGRAM") or "").strip().casefold()
    return _HOST_PROFILE_BY_TERM_PROGRAM.get(term_program)


_WINDOWS_PS_MODULE_DIR = r"System32\WindowsPowerShell\v1.0\Modules"
_WINDOWS_PS_HOSTS = frozenset({"powershell.exe", "powershell", "powershell_ise.exe"})


def _fold_module_entry(entry: str) -> str:
    return entry.replace("/", "\\").rstrip("\\").casefold()


def _windows_powershell_module_path(current: str) -> Optional[str]:
    """Put Windows PowerShell's modules first, or a 5.1 child may load the PowerShell 7 copies."""
    root = os.environ.get("SystemRoot")
    if not root:
        return None
    own = root.rstrip("\\/") + "\\" + _WINDOWS_PS_MODULE_DIR
    entries = [entry for entry in current.split(";") if entry.strip()]
    if entries and _fold_module_entry(entries[0]) == _fold_module_entry(own):
        return None
    kept = [e for e in entries if _fold_module_entry(e) != _fold_module_entry(own)]
    return ";".join([own] + kept)


def _profile_probe_env(host: str = "") -> dict:
    env = dict(os.environ)
    name = _caller_host_profile_name()
    if name:
        env["_UNSLOTH_PS_HOST_PROFILE"] = name
    else:
        env.pop("_UNSLOTH_PS_HOST_PROFILE", None)
    if platform.system() == "Windows" and _fold_module_entry(host).rsplit("\\", 1)[-1] in (
        _WINDOWS_PS_HOSTS
    ):
        # os.environ upper-cases keys on Windows; a hardcoded PSModulePath would add a second entry.
        key = next((k for k in env if k.upper() == "PSMODULEPATH"), "PSModulePath")
        reordered = _windows_powershell_module_path(env.get(key, ""))
        if reordered:
            env[key] = reordered
    return env


def _framed_probe_record(stdout: str) -> Optional[str]:
    start = stdout.find(_PROXY_PROBE_BEGIN)
    if start < 0:
        return None
    start += len(_PROXY_PROBE_BEGIN)
    end = stdout.find(_PROXY_PROBE_END, start)
    if end < 0:
        return None
    return stdout[start:end].strip() or None


def _profile_probe_hosts() -> list[str]:
    r"""Caller's host first, inferred from PSModulePath order since both trees can be present."""
    hosts = ["pwsh.exe", "powershell.exe"]
    module_path = os.environ.get("PSModulePath", "").lower()
    windows_at = module_path.find("windowspowershell")
    seven_at = module_path.find("powershell\\7")
    if windows_at >= 0 and (seven_at < 0 or windows_at < seven_at):
        hosts = ["powershell.exe", "pwsh.exe"]
    return [host for host in hosts if shutil.which(host)]


# Quoted annotations: Python 3.9 evaluates `str | list[str]` at def time and raises TypeError.

_PROFILE_PROBE_TIMEOUT_SECONDS = 20.0


def _probe_profile_proxy_defaults(powershell: "str | list[str]") -> Optional[str]:
    """Merged profile proxy defaults as JSON, or None; earlier hosts win."""
    hosts = [powershell] if isinstance(powershell, str) else list(powershell)
    # ONE budget for the whole probe: two hung profiles must not double the stated cost.
    deadline = time.monotonic() + _PROFILE_PROBE_TIMEOUT_SECONDS
    merged: dict = {}
    claimed: dict = {}
    seen_keys: set = set()
    for host in hosts:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        # A file, not a pipe: on Windows run() can hang on pipe EOF after its timeout kills the child.
        try:
            with tempfile.TemporaryFile() as sink:
                probe = subprocess.run(
                    [
                        host,
                        "-NoProfile",
                        "-NonInteractive",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-Command",
                        _PS_PROXY_PROBE,
                    ],
                    env = _profile_probe_env(host),
                    stdout = sink,
                    stderr = subprocess.DEVNULL,
                    encoding = "utf-8",
                    errors = "replace",
                    timeout = remaining,
                    **_windows_hidden_subprocess_kwargs(),
                )
                stdout = probe.stdout
                if stdout is None:
                    sink.seek(0)
                    stdout = sink.read()
        except (OSError, subprocess.SubprocessError):
            continue
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors = "replace")
        payload = _framed_probe_record(stdout or "")
        if not payload:
            continue
        try:
            parsed = json.loads(payload)
        except ValueError:
            continue
        if not isinstance(parsed, dict) or not parsed:
            continue
        # Per cmdlet: mixing hosts could offer Windows credentials to a proxy that never asked.
        for key, value in parsed.items():
            if not isinstance(key, str):
                continue
            cmdlet = key.split(":", 1)[0].casefold()
            folded = key.casefold()
            if _cmdlet_claimed_elsewhere(cmdlet, claimed, parsed):
                continue

            if folded in seen_keys:
                continue
            claimed[cmdlet] = parsed
            seen_keys.add(folded)
            merged[key] = value
    if not merged:
        return None
    return json.dumps(merged)


def _cmdlet_claimed_elsewhere(cmdlet: str, claimed: dict, source: object) -> bool:
    for owned, owner in claimed.items():
        if owner is source:
            continue
        if owned == cmdlet or _patterns_can_overlap(cmdlet, owned):
            return True
    return False


@functools.lru_cache(maxsize = 512)
def _patterns_can_overlap(left: str, right: str) -> bool:
    """Whether two wildcard patterns can match one string; any '[' counts as overlap."""
    if "[" in left or "[" in right:
        return True

    @functools.lru_cache(maxsize = None)
    def walk(i: int, j: int) -> bool:
        # Both patterns are consumed in step, except at '*', which may absorb one more character or none.
        if i == len(left):
            return all(char == "*" for char in right[j:])
        if j == len(right):
            return all(char == "*" for char in left[i:])
        here, there = left[i], right[j]
        if here == "*":
            return walk(i + 1, j) or walk(i, j + 1)
        if there == "*":
            return walk(i, j + 1) or walk(i + 1, j)
        if here == "?" or there == "?" or here == there:
            return walk(i + 1, j + 1)
        return False

    return walk(0, 0)


_PS_PROXY_DEFAULTS_PRELUDE = (
    "$__unslothProxyDefaults = $env:_UNSLOTH_PS_PROXY_DEFAULTS; "
    # Read once, then GONE: a profile proxy can carry credentials every native process would inherit.
    "Remove-Item Env:_UNSLOTH_PS_PROXY_DEFAULTS -ErrorAction SilentlyContinue; "
    "if ($__unslothProxyDefaults) { try { "
    "(ConvertFrom-Json $__unslothProxyDefaults).PSObject.Properties | ForEach-Object { "
    "$PSDefaultParameterValues[$_.Name] = $_.Value } } catch { } }; "
)


_UV_CACHE_BUCKETS = ("archive", "builds", "built-wheels", "wheels", "sdists")
# Only the stores `uv pip install` creates; re-check on a uv pin bump.
_UV_PIP_STORES = (
    "archive",
    "builds",
    "built-wheels",
    "git",
    "interpreter",
    "sdists",
    "simple",
    "wheels",
)
_UV_CACHE_METADATA_SUFFIXES = (".lock", ".msgpack", ".http", ".rev")


def _uv_is_bucket_name(name: str) -> bool:
    """Keep the shape rule in sync with install.sh and install.ps1; kinds here hold package bytes only."""
    kind, marker, version = name.rpartition("-v")
    # isascii too: isdigit() accepts non-ASCII digits, which the sh and PowerShell checks reject.
    return bool(marker) and version.isascii() and version.isdigit() and kind in _UV_CACHE_BUCKETS


def _uv_bucket_entry_name(cache_dir: Path, entry: Path) -> Optional[str]:
    """On APFS or NTFS `Archive-V0` is uv's `archive-v0`; samefile asks without creating anything."""
    if _uv_is_bucket_name(entry.name):
        return entry.name
    lowered = entry.name.lower()
    if lowered == entry.name or not _uv_is_bucket_name(lowered):
        return None
    try:
        return lowered if (cache_dir / lowered).samefile(entry) else None
    except OSError:
        return None


def _uv_cache_has_packages(cache_dir: Path) -> bool:
    """Metadata alone does not make a cache warm; same rule as install.sh:_configure_uv_cache."""
    try:
        buckets = [
            entry
            for entry in cache_dir.iterdir()
            if entry.is_dir() and _uv_bucket_entry_name(cache_dir, entry) is not None
        ]
    except (OSError, ValueError):
        return False
    for bucket in buckets:
        for _root, _dirs, files in os.walk(bucket):
            for name in files:
                if name in ("CACHEDIR.TAG", ".git", ".gitignore"):
                    continue
                if name.endswith(_UV_CACHE_METADATA_SUFFIXES):
                    continue
                return True
    return False


def _uv_platform_cache_dir() -> Optional[Path]:
    if platform.system() == "Windows":
        local_app_data = (os.environ.get("LOCALAPPDATA") or "").strip()
        return Path(local_app_data) / "uv" / "cache" if local_app_data else None
    xdg = (os.environ.get("XDG_CACHE_HOME") or "").strip()
    if xdg:
        return Path(xdg) / "uv"
    home = (os.environ.get("HOME") or "").strip()
    return Path(home) / ".cache" / "uv" if home else None


# clap's BoolishValueParser literals for UV_NO_CACHE.
_UV_TRUE = ("1", "y", "yes", "t", "true", "on")


def _uv_no_cache_requested() -> bool:
    """uv --no-cache outranks --cache-dir; UV_NO_CACHE is not stripped because uv ignores padded values."""
    return (os.environ.get("UV_NO_CACHE") or "").lower() in _UV_TRUE


def _uv_default_cache_dir(cwd: Optional[Path] = None) -> Optional[Path]:
    """Ask uv from setup's working directory, so uv.toml and UV_CONFIG_FILE count."""
    uv = shutil.which("uv")
    if not uv:
        return _uv_platform_cache_dir()
    child_env = {key: value for key, value in os.environ.items() if key != "UV_CACHE_DIR"}
    try:
        result = subprocess.run(
            [uv, "cache", "dir"],
            cwd = str(cwd) if cwd is not None else None,
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            env = child_env,
            timeout = 30,
            **_windows_hidden_subprocess_kwargs(),
        )
    except Exception:
        return _uv_platform_cache_dir()
    if result.returncode != 0:
        # A malformed uv.toml beside the CALLER fails this, though setup.sh runs uv elsewhere.
        return _uv_platform_cache_dir()
    lines = [line for line in (result.stdout or "").splitlines() if line.strip()]
    if not lines:
        return _uv_platform_cache_dir()
    # uv resolves a relative cache-dir against its working directory and does not expand "~".
    probe_cwd = str(cwd) if cwd is not None else os.getcwd()
    working = os.environ.get("UV_WORKING_DIR")
    base = os.path.join(probe_cwd, working) if working else probe_cwd
    return Path(os.path.abspath(os.path.join(base, lines[-1])))


def _recorded_install_uv_cache() -> Optional[Path]:
    """Recorded install cache; content cannot tell an installer fill from a lone backend wheel."""
    try:
        recorded = (STUDIO_HOME / "cache" / "uv-cache-dir").read_text(
            encoding = "utf-8-sig", errors = "surrogateescape"
        )
    except OSError:
        return None
    # Strip one trailing delimiter only: the path itself may contain a newline.
    if recorded.endswith("\n"):
        recorded = recorded[:-1]
    if recorded.endswith("\r"):
        recorded = recorded[:-1]
    if not recorded.strip():
        return None
    return Path(os.path.abspath(recorded))


def _backfill_uv_cache_marker(env: Optional[dict]) -> None:
    """Record cache for marker-less installs; content fallback goes stale once a wheel lands."""
    if (os.environ.get("UV_CACHE_DIR") or "").strip():
        return
    if _uv_no_cache_requested():
        return
    chosen = (env or {}).get("UV_CACHE_DIR")
    if not chosen:
        return
    live = _recorded_install_uv_cache()
    if live is not None and _uv_cache_has_packages(live):
        return
    stage_root = (os.environ.get(_studio_stage.STAGE_ROOT_ENV) or "").strip()
    if stage_root:
        # Desktop shells 805-807 run this setup inside a stage, so leave the marker for stage() to promote.
        marker = Path(stage_root) / _studio_stage.UV_CACHE_MARKER
    else:
        marker = STUDIO_HOME / "cache" / "uv-cache-dir"
    try:
        marker.parent.mkdir(parents = True, exist_ok = True)
        marker.unlink(missing_ok = True)
        # fsencode: an undecodable path arrives as surrogates and raises UnicodeEncodeError, not OSError.
        marker.write_bytes(os.fsencode(f"{chosen}\n"))
    except (OSError, ValueError):
        pass


def _uv_is_store_name(name: str) -> bool:
    """Stores a write probe must cover; narrower than install.sh's list, re-check on a uv pin bump."""
    kind, marker, version = name.rpartition("-v")
    return bool(marker) and version.isascii() and version.isdigit() and kind in _UV_PIP_STORES


def _uv_cache_folds_case(cache_dir: Path) -> bool:
    """Probed like install.sh: APFS folds, ext4 does not, and a Mac can have either mounted."""
    probe = cache_dir / f".unsloth-case-probe.{os.getpid()}-A"
    try:
        probe.mkdir()
    except OSError:
        return False
    try:
        return (cache_dir / f".unsloth-case-probe.{os.getpid()}-a").is_dir()
    finally:
        try:
            probe.rmdir()
        except OSError:
            pass


def _uv_cache_is_writable(cache_dir: Path) -> bool:
    """Create files for real: mode bits mislead on network mounts. Mirrors install.sh's _uv_cache_is_writable."""
    probes = [cache_dir]
    folds = _uv_cache_folds_case(cache_dir)
    try:
        for entry in cache_dir.iterdir():
            if not _uv_is_store_name(entry.name):
                # On APFS or NTFS `Python-V0` is the same path as `python-v0`.
                if not (folds and _uv_is_store_name(entry.name.lower())):
                    continue
            if not entry.is_dir():
                # A non-directory here is an existing path uv cannot mkdir.
                return False
            probes.append(entry)
            # uv rewrites index metadata on every resolve, so an unwritable shard aborts it.
            if entry.name.lower().startswith(("simple-", "wheels-")):
                # `index/<hash>` holds custom-index metadata; a read-only one aborts uv.
                shards = list(entry.iterdir())
                index_dir = entry / "index"
                if index_dir.is_dir():
                    shards.extend(index_dir.iterdir())
                for shard in shards:
                    if not shard.is_dir():
                        return False
                    probes.append(shard)
    except OSError:
        return False
    for target in probes:
        try:
            with tempfile.NamedTemporaryFile(dir = target, prefix = ".unsloth-write-probe."):
                pass
        except OSError:
            return False
    # Only .lock and sdists-v9/.git need writable; rejecting more discards the warm cache.
    for target in probes:
        if target == cache_dir:
            names = (".lock",)
        elif target.name.lower().startswith("sdists-"):
            names = (".git",)
        else:
            continue
        for name in names:
            control = target / name
            if not control.exists() and not control.is_symlink():
                continue
            # A `.lock` directory or symlink to one also aborts uv.
            if not control.is_file() or not os.access(control, os.R_OK | os.W_OK):
                return False
    return True


def _with_studio_uv_cache(env: Optional[dict], cwd: Optional[Path] = None) -> Optional[dict]:
    """Point setup at an already warm uv cache; otherwise uv may re-download what the install fetched."""
    if (os.environ.get("UV_CACHE_DIR") or "").strip():
        return env
    if _uv_no_cache_requested():
        # uv reads an exported empty value as `--cache-dir ''` and exits 2, even with --no-cache.
        no_cache = {**(env or os.environ)}
        no_cache.pop("UV_CACHE_DIR", None)
        return no_cache
    studio_cache = STUDIO_HOME / "cache" / "uv"
    recorded = _recorded_install_uv_cache()
    if (
        recorded is not None
        and _uv_cache_has_packages(recorded)
        and _uv_cache_is_writable(recorded)
    ):
        # setup treats this as the caller's choice, so an unwritable cache would abort every uv command.
        return {**(env or os.environ), "UV_CACHE_DIR": str(recorded)}
    # uv's default goes first: one wheel warms the Studio cache even in shared mode.
    default_cache = _uv_default_cache_dir(cwd)
    if (
        default_cache is not None
        and _uv_cache_has_packages(default_cache)
        and _uv_cache_is_writable(default_cache)
    ):
        return {**(env or os.environ), "UV_CACHE_DIR": str(default_cache)}
    # setup.sh skips its probe for an inherited UV_CACHE_DIR; creating STUDIO_HOME would hide a typo.
    if STUDIO_HOME.is_dir():
        try:
            studio_cache.mkdir(parents = True, exist_ok = True)
        except OSError:
            pass
        if not _uv_cache_is_writable(studio_cache):
            # Explicitly absent: setup.sh's own probe wants the variable gone.
            unset = {**(env or os.environ)}
            unset.pop("UV_CACHE_DIR", None)
            return unset
    return {**(env or os.environ), "UV_CACHE_DIR": str(studio_cache)}


def _with_studio_uv(env: Optional[dict]) -> Optional[dict]:
    """A custom STUDIO_HOME with <home>/python keeps uv and its Python there, not in the profile."""
    try:
        if (
            not _STUDIO_HOME_IS_CUSTOM
            or STUDIO_HOME.resolve() == (Path.home() / ".unsloth" / "studio").resolve()
        ):
            return env
    except (OSError, RuntimeError, ValueError):
        return env
    if not (STUDIO_HOME / "python").is_dir():
        return env
    out = {**(env if env is not None else os.environ)}
    if not (out.get("UV_PYTHON_INSTALL_DIR") or "").strip():
        out["UV_PYTHON_INSTALL_DIR"] = str(STUDIO_HOME / "python")
    # astral's unmanaged mode: that directory, no profile or user PATH edit (setup.sh, setup.ps1).
    if not any(
        (out.get(k) or "").strip()
        for k in ("UV_INSTALL_DIR", "UV_UNMANAGED_INSTALL", "XDG_BIN_HOME")
    ):
        out["UV_UNMANAGED_INSTALL"] = str(STUDIO_HOME / "uv")
    return out


_SETUP_OUTPUT_DRAIN_GRACE_SECONDS = 10.0


def _relay_output(source, target) -> None:
    sink = getattr(target, "buffer", target)
    while True:
        try:
            chunk = source.read1(65536)
        except (OSError, ValueError):
            return
        if not chunk:
            return
        try:
            sink.write(chunk)
            sink.flush()
        except (AttributeError, OSError, ValueError):
            pass


def _start_output_relays(process) -> list:
    threads = []
    for source, target in ((process.stdout, sys.stdout), (process.stderr, sys.stderr)):
        if source is None:
            continue
        thread = threading.Thread(target = _relay_output, args = (source, target), daemon = True)
        thread.start()
        threads.append(thread)
    return threads


def _join_output_relays(threads: list, grace: float) -> bool:
    """Join after the child exited, giving up after ``grace``; a stuck relay stays detached."""
    deadline = time.monotonic() + grace
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    return not any(thread.is_alive() for thread in threads)


def _finish_output_relays(threads: list) -> None:
    if not _join_output_relays(threads, _SETUP_OUTPUT_DRAIN_GRACE_SECONDS):
        typer.echo(
            "Setup output stayed open after setup exited (a leftover process holds it); continuing",
            err = True,
        )


def _run_setup_script(*, verbose: bool = False, repo_root: Optional[Path] = None) -> None:
    script = _find_setup_script(repo_root)
    if not script:
        if repo_root is not None:
            name = "setup.ps1" if platform.system() == "Windows" else "setup.sh"
            typer.echo(f"Error: {repo_root} has no studio/{name}.", err = True)
            typer.echo("  --local needs a complete checkout: the setup script builds", err = True)
            typer.echo("  the frontend into the tree that is installed editable.", err = True)
        else:
            typer.echo("Error: Could not find setup script (setup.sh / setup.ps1).")
        raise typer.Exit(1)

    env = {**os.environ, "UNSLOTH_VERBOSE": "1"} if verbose else None
    # Where setup runs uv from: setup.sh cds into its own directory, setup.ps1 keeps this cwd.
    setup_cwd = None if platform.system() == "Windows" else script.parent
    env = _with_studio_uv_cache(env, cwd = setup_cwd)
    env = _with_studio_uv(env)
    # A hint only: this interpreter may lie outside the managed venv, so setup.ps1 checks containment.
    env = {**(env or os.environ), "UNSLOTH_SETUP_HOST_PYTHON": sys.executable}

    # The desktop waits for EOF, so a process setup leaves behind must hold our pipe, not the desktop's (#23086).
    relay = os.environ.get("UNSLOTH_TAURI_UPDATE") == "1"
    if platform.system() == "Windows":
        # Resolved, not bare: PATH is not trusted here (#9440) and the Popen below has no OSError handler.
        powershell = _studio_runtime_gate.resolve_windows_powershell()
        powershell_args = [powershell]
        # Test presence, not truthiness: install.ps1 sets "{}" when it found no proxy.
        if os.environ.get("_UNSLOTH_PS_PROXY_DEFAULTS") is None:
            probed = _probe_profile_proxy_defaults(_profile_probe_hosts() or [powershell])
            if probed:
                env = {**(env or os.environ), "_UNSLOTH_PS_PROXY_DEFAULTS": probed}
        # Always -NoProfile: a profile aliasing uv or python would break setup.ps1.
        powershell_args.append("-NoProfile")
        if _should_hide_windows_subprocesses():
            # Avoid the Hidden/Bypass detection pair, as install.rs does; CREATE_NO_WINDOW hides the console.
            powershell_args.extend(["-NoLogo", "-NonInteractive"])
        # -Command with `*>&1`: -File drops setup.ps1's Write-Host output when stdout is a pipe.
        script_pwsh_literal = str(script).replace("'", "''")
        powershell_args.extend(
            [
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                f"{_PS_PROXY_DEFAULTS_PRELUDE}& '{script_pwsh_literal}' *>&1",
            ]
        )
        # Explicit streams: under CREATE_NO_WINDOW the child has no console and Write-Host output is lost.
        process = subprocess.Popen(
            powershell_args,
            env = env,
            stdin = _stream_for_subprocess(sys.stdin),
            stdout = subprocess.PIPE if relay else _stream_for_subprocess(sys.stdout),
            stderr = subprocess.PIPE if relay else _stream_for_subprocess(sys.stderr),
            **_windows_hidden_subprocess_kwargs(),
        )
        relays = _start_output_relays(process) if relay else []
        returncode = _wait_for_windows_setup_process(process)
        _finish_output_relays(relays)
    elif relay:
        process = subprocess.Popen(
            ["bash", str(script)], env = env, stdout = subprocess.PIPE, stderr = subprocess.PIPE
        )
        relays = _start_output_relays(process)
        try:
            returncode = process.wait()
        except BaseException:
            process.kill()
            process.wait()
            raise
        _finish_output_relays(relays)
    else:
        result = subprocess.run(["bash", str(script)], env = env)
        returncode = result.returncode

    if returncode != 0:
        raise typer.Exit(returncode)
    _backfill_uv_cache_marker(env)


# Fetched rather than shipped, so a launcher fix reaches users without waiting for a release.
_INSTALLER_URL_BASH = "https://unsloth.ai/install.sh"
_INSTALLER_URL_PWSH = "https://unsloth.ai/install.ps1"
_INSTALLER_FETCH_HOSTS = frozenset({"unsloth.ai", "raw.githubusercontent.com"})
_INSTALLER_FETCH_TIMEOUT = 30
_INSTALLER_MAX_BYTES = 8 * 1024 * 1024
# Match the flag this code passes: internal names can be renamed, and a false negative skips every refresh.
_INSTALLER_MARKERS = {
    "install.sh": (b"--shortcuts-only",),
    "install.ps1": (b"--shortcuts-only",),
}


def _is_allowed_installer_url(url: str) -> bool:
    split = urllib.parse.urlsplit(url)
    return split.scheme == "https" and split.hostname in _INSTALLER_FETCH_HOSTS


class _InstallerRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _is_allowed_installer_url(newurl):
            raise urllib.error.URLError(f"refused installer redirect to {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_installer_opener() -> urllib.request.OpenerDirector:
    """Private opener: reusing the installed one repoints handler.parent."""
    return urllib.request.build_opener(_InstallerRedirectHandler)


def _looks_like_installer(body: Optional[bytes], installer_name: str) -> bool:
    """Cheap shape check (not trust) so captive-portal or error pages are not piped into bash."""
    if not body or len(body) < 512:
        return False
    head = body.lstrip()[:256].lower()
    # `<#` opens PowerShell comment-based help, an ordinary start for install.ps1.
    if not head.startswith(b"<#") and (
        head.startswith((b"<!doctype", b"<html", b"<head", b"<?xml", b"<body"))
        or b"<html" in head
        or b"<!doctype" in head
    ):
        return False
    return all(marker in body for marker in _INSTALLER_MARKERS[installer_name])


def _fetch_installer(installer_name: str, *, verbose: bool = False) -> Optional[bytes]:
    url = _INSTALLER_URL_PWSH if installer_name == "install.ps1" else _INSTALLER_URL_BASH
    if not _is_allowed_installer_url(url):
        typer.echo(f"  refresh-launcher  refusing to fetch {installer_name} from {url}")
        return None
    with contextlib.suppress(Exception):
        import studio.prebuilt_core  # noqa: F401  its import lets Windows and macOS check certificates
    try:
        opener = _build_installer_opener()
        request = urllib.request.Request(url, headers = {"User-Agent": "unsloth-studio-update"})
        with opener.open(request, timeout = _INSTALLER_FETCH_TIMEOUT) as response:
            body = response.read(_INSTALLER_MAX_BYTES + 1)
            # read(amt) does not detect truncation; only a further read() raises IncompleteRead.
            if len(body) <= _INSTALLER_MAX_BYTES:
                body += response.read()
    except (
        urllib.error.URLError,
        # HTTP framing errors are neither URLError nor OSError.
        http.client.HTTPException,
        TimeoutError,
        OSError,
        ValueError,
    ) as exc:
        typer.echo(f"  refresh-launcher  skipped: could not fetch {url} ({exc})")
        return None

    if len(body) > _INSTALLER_MAX_BYTES:
        typer.echo(f"  refresh-launcher  skipped: oversized {installer_name} response")
        return None
    if not _looks_like_installer(body, installer_name):
        typer.echo(f"  refresh-launcher  skipped: response is not {installer_name}")
        return None
    if verbose:
        typer.echo(f"  refresh-launcher  fetched {url} ({len(body)} bytes)")
    return body


def _installer_script_candidates(installer_name: str) -> List[Path]:
    """Source-tree installers outrank the network: `update --local` is testing its own installer."""
    candidates: List[Path] = []
    local_repo = (os.environ.get("STUDIO_LOCAL_REPO") or "").strip()
    if local_repo:
        candidates.append(Path(local_repo).expanduser() / installer_name)
    # Clone or editable install: _PACKAGE_ROOT is the repo root.
    root = _PACKAGE_ROOT / installer_name
    if root not in candidates:
        candidates.append(root)
    return candidates


def _installers_on_disk(candidates: Sequence[Path]) -> List[Path]:
    found: List[Path] = []
    for candidate in candidates:
        try:
            if candidate.is_file():
                found.append(candidate)
        except OSError:
            continue
    return found


def _refresh_desktop_shortcuts(*, verbose: bool = False) -> None:
    if _is_portable():
        return
    env = {**os.environ}
    if verbose:
        env["UNSLOTH_VERBOSE"] = "1"

    is_windows = platform.system() == "Windows"
    installer_name = "install.ps1" if is_windows else "install.sh"

    args = ["--shortcuts-only"]
    if verbose:
        args.append("--verbose")

    checkouts = _installers_on_disk(_installer_script_candidates(installer_name))

    if is_windows:
        ps_argv: List[str] = [_studio_runtime_gate.resolve_windows_powershell()]
        # Always pass -NoProfile, as in _run_setup_script: otherwise the visible console path would load a profile.
        ps_argv.append("-NoProfile")
        if _should_hide_windows_subprocesses():
            # Avoid the Hidden/Bypass detection pair, as in _run_setup_script.
            ps_argv.extend(["-NoLogo", "-NonInteractive"])

        # Stops at the first candidate that launched; only an unlaunchable one moves on.
        if any(_run_installer_ps1(script, args, ps_argv, env) for script in checkouts):
            return
        fetched = _fetch_installer(installer_name, verbose = verbose)
        if fetched is not None:
            _run_fetched_installer_ps1(fetched, args, ps_argv, env)
        return

    if any(_run_installer_bash(script, args, env) for script in checkouts):
        return
    fetched = _fetch_installer(installer_name, verbose = verbose)
    if fetched is not None:
        _run_fetched_installer_bash(fetched, args, env)


def _run_installer_bash(script: Path, args: Sequence[str], env: dict) -> bool:
    """False only when bash could not be launched, so the caller can try the next candidate."""
    try:
        result = subprocess.run(["bash", str(script), *args], env = env, check = False)
    except OSError:
        return False
    if result.returncode != 0:
        typer.echo(f"  refresh-launcher  {script.name} exited {result.returncode}")
    return True


def _run_fetched_installer_bash(installer: bytes, args: Sequence[str], env: dict) -> None:
    try:
        result = subprocess.run(["bash", "-s", "--", *args], input = installer, env = env, check = False)
    except OSError as exc:
        typer.echo(f"  refresh-launcher  skipped: bash exec failed ({exc})")
        return
    if result.returncode != 0:
        typer.echo(f"  refresh-launcher  fetched install.sh exited {result.returncode}")


def _run_installer_ps1(
    script: Path, args: Sequence[str], ps_argv: Sequence[str], env: dict
) -> bool:
    """False only when PowerShell could not be launched."""
    quoted = str(script).replace("'", "''")
    argv = list(ps_argv)
    argv.extend(["-ExecutionPolicy", "Bypass", "-Command", f"& '{quoted}' {' '.join(args)} *>&1"])
    try:
        result = subprocess.run(argv, env = env, check = False, **_windows_hidden_subprocess_kwargs())
    except OSError:
        return False
    if result.returncode != 0:
        typer.echo(f"  refresh-launcher  {script.name} exited {result.returncode}")
    return True


def _run_fetched_installer_ps1(
    installer: bytes, args: Sequence[str], ps_argv: Sequence[str], env: dict
) -> None:
    """Uses -File, not `-Command -`: stdin decoding mangles install.ps1's box-drawing chars."""
    try:
        ps1_fd, ps1_path = tempfile.mkstemp(prefix = "unsloth-studio-refresh-", suffix = ".ps1")
    except OSError as exc:
        typer.echo(f"  refresh-launcher  skipped: could not create a temp script ({exc})")
        return
    try:
        try:
            with os.fdopen(ps1_fd, "wb") as fh:
                fh.write(b"\xef\xbb\xbf" + installer)
        except OSError as exc:
            typer.echo(f"  refresh-launcher  skipped: could not write the temp script ({exc})")
            return
        argv = list(ps_argv)
        argv.extend(["-ExecutionPolicy", "Bypass", "-File", ps1_path, *args])
        try:
            result = subprocess.run(
                argv, env = env, check = False, **_windows_hidden_subprocess_kwargs()
            )
        except OSError as exc:
            typer.echo(f"  refresh-launcher  skipped: powershell exec failed ({exc})")
            return
        if result.returncode != 0:
            typer.echo(f"  refresh-launcher  fetched install.ps1 exited {result.returncode}")
    finally:
        try:
            os.unlink(ps1_path)
        except OSError:
            pass


def _portable_repair() -> str:
    if sys.platform == "darwin":
        return (
            "quit Unsloth and replace only the app folder with the one in the disk image of this version. "
            "Do not replace the whole folder: your chats, models and settings are in its data folder."
        )
    return "unpack the archive of this version over this folder again. The data folder is kept."


def _refuse_in_portable(command: str) -> None:
    if _is_portable():
        typer.echo(
            f"A portable build has nothing to set up, so `{command}` does not apply. "
            f"To repair a damaged one, {_portable_repair()}",
            err = True,
        )
        raise typer.Exit(code = 1)


def _update_portable(archive: Optional[Path], rollback: bool) -> None:
    portable = _is_portable()
    if not portable:
        typer.echo("--from and --rollback are for portable builds.", err = True)
        raise typer.Exit(code = 2)
    backend = str(_PACKAGE_ROOT / "studio" / "backend")
    if backend not in sys.path:
        sys.path.insert(0, backend)
    from utils import portable_update

    shown = ""

    def progress(phase: str, done: int, total: int) -> None:
        nonlocal shown
        names = {
            "download": "Downloading",
            "unpack": "Unpacking",
            "check": "Trying the new version",
        }
        text = names[phase] + (f" {10 * (10 * done // total)}%" if total else "")
        if text != shown:
            shown = text
            typer.echo(text)

    try:
        if rollback:
            name = portable_update.roll_back()
        else:
            release = None
            if archive is None:
                release, error = portable_update.latest_release(refresh = True)
                if release is None:
                    raise portable_update.UpdateError(error)
                if not portable_update.is_newer(release["version"], portable.version):
                    typer.echo(f"Unsloth {portable.version} is the newest version.")
                    return
            name = portable_update.install(archive, release, progress).app.name
    except portable_update.UpdateError as exc:
        typer.echo(f"Error: {exc}", err = True)
        raise typer.Exit(code = 1) from None
    typer.echo(f"Done. Unsloth {name} runs from the next start on.")


@studio_app.command(hidden = True)
def setup(
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help = "Full pip/build output during setup for troubleshooting.",
    ),
):
    """Run Unsloth setup (called by install.ps1 / install.sh)."""
    _refuse_in_portable("unsloth studio setup")
    runtime_gate_handoff = _studio_runtime_gate.consume_runtime_gate_handoff()
    with _studio_runtime_launch_guard(inherited = runtime_gate_handoff):
        _studio_runtime_gate.ensure_managed_environment_is_idle(STUDIO_HOME)
        # Duplicate-metadata repair can reinstall unsloth even under SKIP_STUDIO_BASE, so free the Windows launcher.
        with _WindowsLauncherUpdateTransaction() as launcher_update:
            _run_setup_script(verbose = verbose)
            launcher_update.validate_launcher()


def _fail_if_install_damaged(package_name: str = "unsloth") -> None:
    """pip sees intact metadata as satisfied, so it exits 0 on a damaged install."""
    managed_venv = _studio_stage.runtime_root(STUDIO_HOME) / "unsloth_studio"
    if _studio_deps.running_outside_managed_venv((managed_venv,)):
        # This CLI is not in the venv the update wrote, so its file list describes the wrong tree.
        return
    managed_names = (package_name, "unsloth-zoo")
    managed_conflicts = _studio_deps.installed_metadata_conflicts(names = managed_names)
    if managed_conflicts:
        typer.echo("", err = True)
        typer.echo("Update finished, but Unsloth package metadata is inconsistent:", err = True)
        for entry in managed_conflicts:
            typer.echo(f"  {entry}", err = True)
        typer.echo("", err = True)
        typer.echo("The file check cannot safely choose between these records.", err = True)
        typer.echo("The installer could not repair its managed package metadata.", err = True)
        typer.echo(
            "Recreate the managed environment before running the Unsloth installer again.", err = True
        )
        typer.echo("", err = True)
        typer.echo(
            "To update anyway without this check: unsloth studio update --no-verify", err = True
        )
        raise typer.Exit(code = 1)
    other_conflicts = _studio_deps.installed_metadata_conflicts(exclude_names = managed_names)
    if other_conflicts:
        typer.echo("", err = True)
        typer.echo("Warning: some other packages have duplicate metadata:", err = True)
        for entry in other_conflicts:
            typer.echo(f"  {entry}", err = True)
        typer.echo("", err = True)
        typer.echo("Unsloth skipped file verification for these packages.", err = True)
        typer.echo(
            "Reinstall the intended version from its original package source, or use a clean environment.",
            err = True,
        )
    damaged = _studio_deps.damaged_installed_files()
    if not damaged:
        return
    typer.echo("", err = True)
    typer.echo("Update finished, but some installed files are damaged:", err = True)
    for entry in damaged:
        typer.echo(f"  {entry}", err = True)
    typer.echo("", err = True)
    typer.echo("An update cannot repair these. pip sees intact package metadata and", err = True)
    typer.echo("reinstalls nothing, so Unsloth will keep failing to start. Reinstall", err = True)
    typer.echo("over the top:", err = True)
    # Carry the custom root and install mode, or the reinstall builds a fresh default install with PyTorch.
    no_torch = False
    rocm_requested = False
    try:
        _manifest = _studio_deps.load_install_manifest_module()
        no_torch = _manifest is not None and _manifest.recorded_no_torch() is True
        rocm_requested = (
            _manifest is not None
            and getattr(_manifest, "recorded_rocm_torch_requested", lambda: False)() is True
        )
    except Exception:
        no_torch = False
    if platform.system() == "Windows":
        prefix = ""
        if _STUDIO_HOME_IS_CUSTOM:
            prefix = "$env:UNSLOTH_STUDIO_HOME = '{}'; ".format(str(STUDIO_HOME).replace("'", "''"))
        if no_torch:
            prefix += "$env:UNSLOTH_NO_TORCH = '1'; "
        elif rocm_requested:
            prefix += "$env:UNSLOTH_FORCE_ROCM_TORCH = '1'; "
        typer.echo(f"  {prefix}irm https://unsloth.ai/install.ps1 | iex", err = True)
    else:
        # The assignments go before `sh`, not before `curl`, so the installer sees them.
        env = ""
        if _STUDIO_HOME_IS_CUSTOM:
            env = f"UNSLOTH_STUDIO_HOME={shlex.quote(str(STUDIO_HOME))} "
        if no_torch:
            env += "UNSLOTH_NO_TORCH=1 "
        elif rocm_requested:
            env += "UNSLOTH_FORCE_ROCM_TORCH=1 "
        typer.echo(f"  curl -fsSL https://unsloth.ai/install.sh | {env}sh", err = True)
    typer.echo("", err = True)
    typer.echo("If a package above is still listed after that, the installer does not", err = True)
    typer.echo("manage it. Repair it directly, or remove it if nothing needs it:", err = True)
    # Without --no-deps, pip could swap the CUDA/ROCm torch build; without a version pin, it upgrades the package.
    _spec = "<package>==<installed version>"
    if platform.system() == "Windows":
        _py = str(Path(sys.executable)).replace("'", "''")
        typer.echo(f"  & '{_py}' -m pip install --force-reinstall --no-deps {_spec}", err = True)
    else:
        _py = shlex.quote(str(Path(sys.executable)))
        typer.echo(f"  {_py} -m pip install --force-reinstall --no-deps {_spec}", err = True)
    typer.echo("", err = True)
    typer.echo("To update anyway without this check: unsloth studio update --no-verify", err = True)
    raise typer.Exit(code = 1)


_DOCKER_IMAGE_FILE = Path("/etc/unsloth-studio-image")
_DOCKER_UPDATER = Path("/usr/local/bin/unsloth-studio-update")


def _update_docker_image_install() -> None:
    """Instead of setup.sh, which would run npm in the notebooks' environment and uv over shared CUDA folders."""
    if not _DOCKER_UPDATER.is_file():
        image = _DOCKER_IMAGE_FILE.read_text(encoding = "utf-8").strip()
        typer.echo(
            "This Docker image is updated from the host, not inside the container:", err = True
        )
        typer.echo(f"  docker pull {image}", err = True)
        typer.echo("Then start a new container from it.", err = True)
        raise typer.Exit(code = 1)
    if os.geteuid() != 0:
        typer.echo(
            "Updating Unsloth Studio in this container needs root. On the host, run:", err = True
        )
        typer.echo("  docker exec -u root <container> unsloth-studio-update", err = True)
        raise typer.Exit(code = 1)
    typer.echo("Docker image: updating with unsloth-studio-update.")
    if os.environ.get("UNSLOTH_TORCH_INDEX_FAMILY") or os.environ.get("UNSLOTH_TORCH_INDEX_URL"):
        typer.echo("The image has its own CUDA version, so UNSLOTH_TORCH_INDEX_* is ignored here.")
    # Not subprocess.run: it kills the updater right after Ctrl-C, while that puts the previous install back.
    os.execv(_DOCKER_UPDATER, [str(_DOCKER_UPDATER)])


@studio_app.command()
def update(
    local: bool = typer.Option(False, "--local", help = "Install from local repo instead of PyPI"),
    package: str = typer.Option(
        "unsloth", "--package", help = "Package name to install/update (for testing)"
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help = "Full pip/build output during update for troubleshooting.",
    ),
    verify: bool = typer.Option(
        True,
        "--verify/--no-verify",
        help = "After updating, scan installed files for damage an update cannot repair.",
    ),
    stage: bool = typer.Option(
        False,
        "--stage",
        hidden = True,
        help = "Accepted for 805-807 desktop shells, which get a refusal. Background staging is gone.",
    ),
    archive: Optional[Path] = typer.Option(
        None,
        "--from",
        exists = True,
        dir_okay = False,
        help = "Portable builds: update from this downloaded archive, without internet.",
    ),
    rollback: bool = typer.Option(
        False, "--rollback", help = "Portable builds: go back to the version before the last update."
    ),
):
    """Update Unsloth Studio dependencies and rebuild."""
    # `is True` and isinstance: an in-process caller that omits these gets a truthy OptionInfo.
    archive = archive if isinstance(archive, Path) else None
    if _is_portable() or archive or rollback is True:
        _update_portable(archive, rollback is True)
        return
    # The refresh subprocess must resolve the same install root.
    _ensure_studio_env_exported()
    # `is True`, not truthiness: an in-process caller that omits it gets a truthy OptionInfo sentinel.
    if stage is True:
        _refuse_staged_update()
        return
    staging = _studio_stage.is_staging()
    if not (local or staging or package != "unsloth") and _DOCKER_IMAGE_FILE.is_file():
        _update_docker_image_install()
    # Do not inherit SKIP_STUDIO_BASE from a parent install.ps1 session.
    os.environ.pop("SKIP_STUDIO_BASE", None)
    os.environ["STUDIO_PACKAGE_NAME"] = package
    repo_root: Optional[Path] = None
    if local:
        os.environ["STUDIO_LOCAL_INSTALL"] = "1"
        # In a non-editable install, parents[2] of __file__ is site-packages, which uv rejects.
        _explicit = (os.environ.get("STUDIO_LOCAL_REPO") or "").strip()
        repo_root = (
            Path(_explicit).expanduser().resolve()
            if _explicit
            else Path(__file__).resolve().parents[2]
        )
        if not (repo_root / "pyproject.toml").is_file():
            typer.echo("Error: --local needs an Unsloth checkout to install from.", err = True)
            typer.echo(f"  no pyproject.toml under: {repo_root}", err = True)
            typer.echo("  This CLI is running from an installed copy, not a source tree.", err = True)
            typer.echo("", err = True)
            typer.echo("  Point at a checkout:", err = True)
            if platform.system() == "Windows":
                # PowerShell has no `VAR=value command` prefix form.
                typer.echo(
                    "    $env:STUDIO_LOCAL_REPO='C:\\path\\to\\unsloth'; "
                    "unsloth studio update --local",
                    err = True,
                )
            else:
                typer.echo(
                    "    STUDIO_LOCAL_REPO=/path/to/unsloth unsloth studio update --local",
                    err = True,
                )
            typer.echo("  Or update from PyPI:", err = True)
            typer.echo("    unsloth studio update", err = True)
            raise typer.Exit(2)
        os.environ["STUDIO_LOCAL_REPO"] = str(repo_root)
    else:
        os.environ["STUDIO_LOCAL_INSTALL"] = "0"
        os.environ.pop("STUDIO_LOCAL_REPO", None)
    # The gate keeps a second Unsloth process off the venv during setup.
    runtime_gate_handoff = _studio_runtime_gate.consume_runtime_gate_handoff()
    with _studio_runtime_launch_guard(inherited = runtime_gate_handoff or staging):
        if not staging:
            _studio_runtime_gate.ensure_managed_environment_is_idle(STUDIO_HOME)
        # Constructed after the idle scan (pinned by test_studio_runtime_gate).
        launcher_transaction = _WindowsLauncherUpdateTransaction()
        if staging:
            launcher_transaction.enabled = False
        with launcher_transaction as launcher_update:
            _run_setup_script(verbose = verbose, repo_root = repo_root)
            # Runs even with --no-verify: a successful update must leave its own launcher usable.
            launcher_update.validate_launcher()
            if verify:
                _fail_if_install_damaged(package)
    # Tauri desktop owns its own bundle entries; refreshing here would duplicate shortcuts.
    if staging or os.environ.get("UNSLOTH_TAURI_UPDATE") == "1":
        if verbose:
            typer.echo("  refresh-launcher  skipped (Tauri update)")
        return
    _refresh_desktop_shortcuts(verbose = verbose)


def _discard_orphaned_stage() -> None:
    """805-807 desktop shells map any leftover stage directory to `stage` and re-spawn `--stage` forever."""
    stage = STUDIO_HOME / _studio_stage.STAGE_DIR_NAME
    if not os.path.lexists(stage):
        return
    aside = STUDIO_HOME / f".update-rollback-stage-{os.getpid()}"
    try:
        os.replace(stage, aside)
    except OSError:
        shutil.rmtree(stage, ignore_errors = True)
    else:
        shutil.rmtree(aside, ignore_errors = True)


def _refuse_staged_update() -> None:
    """The .update-failed.json marker makes 805-807 desktop shells skip this version; backend_version must not be null."""
    from importlib.metadata import version as package_version

    try:
        backend_version = package_version("unsloth")
    except Exception:
        backend_version = "unknown"
    if not isinstance(backend_version, str) or not backend_version:
        backend_version = "unknown"
    shell_version = (os.environ.get(_studio_stage.SHELL_VERSION_ENV) or "").strip() or None
    _discard_orphaned_stage()
    marker = STUDIO_HOME / ".update-failed.json"
    payload = (
        json.dumps({"backend_version": backend_version, "shell_version": shell_version}, indent = 2)
        + "\n"
    )
    try:
        marker.parent.mkdir(parents = True, exist_ok = True)
        temporary = marker.with_name(marker.name + f".{os.getpid()}.tmp")
        temporary.write_text(payload, encoding = "utf-8")
        os.replace(temporary, marker)
    except OSError:
        # A refusal the desktop can act on matters more than the marker.
        pass
    # stdout, not stderr: update.rs promotes a [TAURI:ERROR] line off the child's stdout.
    typer.echo("[TAURI:ERROR] background staging is no longer supported; run the standard update")
    raise typer.Exit(1)


class _WindowsLauncherUpdateTransaction:
    """Keep the managed Windows launcher recoverable during a Python update."""

    _VERSION_TIMEOUT_SECONDS = 10
    # Sentinel: matched by identity.
    _POLICY_BLOCKED = "an Application Control policy blocked the launcher"
    # Sentinel: absence is not corruption, since quarantine can leave a healthy environment.
    _LAUNCHER_ABSENT = "the updated launcher is not on disk"
    _RESTORE_ATTEMPTS = 3

    def __init__(self) -> None:
        self.enabled = platform.system() == "Windows"
        self.launcher: Optional[Path] = None
        self.backup: Optional[Path] = None
        self.legacy_backup: Optional[Path] = None
        self.stale: Optional[Path] = None
        self.shim: Optional[Path] = None
        self.lock_path: Optional[Path] = None
        self._lock_file = None
        self._validated = False

    @staticmethod
    def _is_valid_pe(path: Path) -> bool:
        try:
            if not path.is_file() or path.stat().st_size < 2:
                return False
            with path.open("rb") as handle:
                return handle.read(2) == b"MZ"
        except OSError:
            return False

    @staticmethod
    def _atomic_copy(source: Path, destination: Path) -> None:
        fd, temporary_name = tempfile.mkstemp(
            prefix = f".{destination.name}.",
            suffix = ".tmp",
            dir = str(destination.parent),
        )
        temporary = Path(temporary_name)
        try:
            with source.open("rb") as source_handle, os.fdopen(fd, "wb") as target_handle:
                fd = -1
                while True:
                    chunk = source_handle.read(1024 * 1024)
                    if not chunk:
                        break
                    target_handle.write(chunk)
                target_handle.flush()
                os.fsync(target_handle.fileno())
            os.replace(temporary, destination)
        finally:
            if fd >= 0:
                os.close(fd)
            try:
                temporary.unlink(missing_ok = True)
            except OSError:
                pass

    def _acquire_lock(self) -> None:
        import msvcrt

        assert self.lock_path is not None
        try:
            self.lock_path.parent.mkdir(parents = True, exist_ok = True)
        except OSError:
            pass
        lock_file = self.lock_path.open("a+b")
        try:
            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            lock_file.close()
            typer.echo(
                "Error: another Unsloth Studio update is already running for this environment.",
                err = True,
            )
            raise typer.Exit(1)
        self._lock_file = lock_file

    def _release_lock(self) -> None:
        if self._lock_file is None:
            return
        try:
            import msvcrt
            self._lock_file.seek(0)
            msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            self._lock_file.close()
            self._lock_file = None

    def _recover_missing_launcher(self) -> None:
        assert self.launcher is not None
        # Validity, not existence: a truncated launcher is just as unusable.
        if self._is_valid_pe(self.launcher):
            return
        last_error: Optional[Tuple[Path, OSError]] = None
        for recovery in (self.backup, self.stale, self.legacy_backup, self.shim):
            if recovery is not None and self._is_valid_pe(recovery):
                try:
                    self._atomic_copy(recovery, self.launcher)
                except OSError as exc:
                    # Antivirus can take a candidate between the header check and the copy, so try the next one.
                    last_error = (recovery, exc)
                    continue
                return
        if last_error is not None:
            recovery, exc = last_error
            typer.echo(
                f"Error: could not recover {self.launcher} from {recovery}: {exc}",
                err = True,
            )
            typer.echo(f"Manual recovery copy retained at: {recovery}", err = True)
            raise typer.Exit(1)

    @staticmethod
    def _files_match(left: Path, right: Path) -> bool:
        try:
            if left.stat().st_size != right.stat().st_size:
                return False
            with left.open("rb") as left_handle, right.open("rb") as right_handle:
                while True:
                    left_chunk = left_handle.read(1024 * 1024)
                    if left_chunk != right_handle.read(1024 * 1024):
                        return False
                    if not left_chunk:
                        return True
        except OSError:
            return False

    def _move_launcher_aside(self) -> None:
        """Free the launcher path: uv hard-errors when the script it replaces is in use."""
        assert self.launcher is not None and self.stale is not None
        if not self._is_valid_pe(self.launcher):
            return
        try:
            os.replace(self.launcher, self.stale)
        except OSError as exc:
            # Not fatal, but the pip fallback drops --upgrade-package, leaving unsloth at its old version.
            typer.echo(f"Warning: could not move the Unsloth launcher aside: {exc}", err = True)
            typer.echo(
                "  unsloth itself may not be upgraded. Close anything holding "
                f"{self.launcher} and re-run the update.",
                err = True,
            )

    def _retained_backup(self) -> Optional[Path]:
        if self.backup is not None and self._is_valid_pe(self.backup):
            return self.backup
        return None

    def _recovery_candidates(self) -> List[Path]:
        """Stand-in copies, best first; passing the header check does not make one runnable."""
        seen: List[Path] = []
        for path in (self.backup, self.stale, self.legacy_backup, self.shim):
            if path is None or not self._is_valid_pe(path):
                continue
            if not any(os.path.normcase(str(path)) == os.path.normcase(str(p)) for p in seen):
                seen.append(path)
        return seen

    def _restore_from(self, source: Path) -> bool:
        assert self.launcher is not None
        # Do not replace a possibly running Windows file with a byte-identical source.
        if self._is_valid_pe(self.launcher) and self._files_match(self.launcher, source):
            return True
        last_error: Optional[OSError] = None
        for attempt in range(self._RESTORE_ATTEMPTS):
            try:
                self._atomic_copy(source, self.launcher)
                return self._is_valid_pe(self.launcher)
            except OSError as exc:
                last_error = exc
                if attempt + 1 < self._RESTORE_ATTEMPTS:
                    time.sleep(0.1)
        if last_error is not None:
            typer.echo(f"Error: could not restore the Unsloth launcher: {last_error}", err = True)
        return False

    def _restore_runnable(self) -> bool:
        return self._restore_failure_reason() is None

    def _restore_failure_reason(self) -> Optional[str]:
        """Restore the first runnable copy, or return why the CLI still cannot run."""
        if self._launcher_health_error() is None:
            return None
        candidates = self._recovery_candidates()
        for source in candidates:
            if self._restore_from(source) and self._launcher_health_error() is None:
                return None
        # Nothing ran; leave the best candidate rather than whichever was tried last.
        if candidates:
            self._restore_from(candidates[0])
        # A launcher that is gone or denied by policy does not prove the CLI is broken.
        return self._recovered_cli_health_error()

    def _launcher_runs_error(self) -> Optional[str]:
        """Runs --version because a corrupt stub can still have a valid PE header."""
        assert self.launcher is not None
        if not self.launcher.exists():
            return self._LAUNCHER_ABSENT
        if not self._is_valid_pe(self.launcher):
            return "the updated launcher is not a non-empty PE file"
        if smart_app_control_is_on():
            # Not tried: each refused start shows a Windows notification.
            return self._POLICY_BLOCKED
        try:
            result = subprocess.run(
                [str(self.launcher), "--version"],
                check = False,
                capture_output = True,
                timeout = self._VERSION_TIMEOUT_SECONDS,
                **_windows_hidden_subprocess_kwargs(),
            )
        except subprocess.TimeoutExpired:
            return f"the updated launcher timed out after {self._VERSION_TIMEOUT_SECONDS} seconds"
        except OSError as exc:
            if _is_application_control_block(exc):
                return self._POLICY_BLOCKED
            return f"the updated launcher could not run --version ({exc})"
        if result.returncode != 0:
            return f"the updated launcher returned {result.returncode} for --version"
        return None

    def _launcher_health_error(self) -> Optional[str]:
        """Signed interpreter on App Control denial; else good installs roll back (issue 8490)."""
        error = self._launcher_runs_error()
        if error is self._POLICY_BLOCKED:
            return self._interpreter_health_error(error)
        return error

    def _recovered_cli_health_error(self) -> Optional[str]:
        """Use only after recovery failed: a missing or policy-blocked launcher does not prove the CLI broken (#8490)."""
        error = self._launcher_runs_error()
        if error is self._POLICY_BLOCKED or error is self._LAUNCHER_ABSENT:
            return self._interpreter_health_error(error)
        return error

    def _interpreter_health_error(self, reason: str) -> Optional[str]:
        """Runs the managed Python in isolated mode, mirroring build_update_command's Isolation::Isolated."""
        assert self.launcher is not None
        python = self.launcher.parent / "python.exe"
        if not python.is_file():
            blocked = reason is self._POLICY_BLOCKED
            state = "is blocked by an Application Control policy" if blocked else "is missing"
            return (
                f"the updated launcher {state} and there is no managed interpreter "
                f"at {python} to ask instead"
            )
        try:
            result = subprocess.run(
                _managed_cli_argv(python, "--version", isolated = True),
                check = False,
                capture_output = True,
                # Not the launcher's timeout: this is an interpreter start plus the whole CLI import.
                timeout = _MANAGED_CLI_IMPORT_PROBE_TIMEOUT,
                **_windows_hidden_subprocess_kwargs(),
            )
        except subprocess.TimeoutExpired:
            return (
                f"the managed Python CLI timed out after "
                f"{_MANAGED_CLI_IMPORT_PROBE_TIMEOUT} seconds"
            )
        except OSError as exc:
            return f"the managed Python CLI could not run --version ({exc})"
        if result.returncode != 0:
            return f"the managed Python CLI returned {result.returncode} for --version"
        return None

    @staticmethod
    def _managed_scripts_dir() -> Path:
        """Scripts dir of the venv that setup updates; a pip-installed or checkout CLI runs from a different one."""
        managed = STUDIO_HOME / "unsloth_studio"
        if (managed / "pyvenv.cfg").is_file():
            try:
                foreign = managed.resolve() != Path(sys.prefix).resolve()
            except OSError:
                foreign = True
            if foreign:
                return managed / "Scripts"
        return Path(sys.executable).resolve().parent

    def __enter__(self):
        if not self.enabled:
            return self
        try:
            scripts = self._managed_scripts_dir()
        except (OSError, RuntimeError) as exc:
            typer.echo(f"Error: could not resolve the managed Python environment: {exc}", err = True)
            raise typer.Exit(1)
        self.launcher = scripts / "unsloth.exe"
        self.backup = scripts / "unsloth.exe.update-backup"
        self.legacy_backup = scripts / "unsloth.exe.deleteme"
        # Outside the venv: setup.ps1 removes $VenvDir, which Windows refuses while a handle inside is open.
        self.lock_path = STUDIO_HOME / "unsloth.exe.update-lock"
        # install.ps1 hardlinks this to the launcher, so it is a valid recovery source.
        self.shim = STUDIO_HOME / "bin" / "unsloth.exe"
        self.stale = scripts / "unsloth.exe.update-stale"
        self._acquire_lock()
        try:
            self._recover_missing_launcher()
            if not self._is_valid_pe(self.launcher):
                # Warn, do not exit: the previous updater could leave no launcher, and refusing would strand those users.
                typer.echo(
                    f"Warning: the managed Unsloth launcher is missing or invalid: {self.launcher}",
                    err = True,
                )
                typer.echo("Continuing; setup may reinstall it.", err = True)
                if self._retained_backup() is None:
                    self.backup = None
            elif self._retained_backup() is None:
                # Never overwrite a usable backup: it holds the last launcher known to run.
                try:
                    self._atomic_copy(self.launcher, self.backup)
                except OSError as exc:
                    # A backup is a safety net, not a precondition.
                    typer.echo(f"Warning: could not back up the Unsloth launcher: {exc}", err = True)
                    self.backup = None
            self._move_launcher_aside()
        except BaseException:
            self._release_lock()
            raise
        return self

    def validate_launcher(self) -> None:
        if not self.enabled:
            return
        # Sample before any restore: whether setup published a launcher decides how a bad result reads.
        published = self.launcher.exists()
        error = self._launcher_health_error()
        if error is not None:
            reason = self._restore_failure_reason()
            restored = reason is None
            # If setup published nothing, restoring is success; a published launcher that cannot run is a failure.
            if published or not restored:
                # Absence names no cause (#9804); any other error is the published launcher's own and must win.
                cause = reason if error is self._LAUNCHER_ABSENT else None
                typer.echo(
                    f"Error: Unsloth Studio update failed because {cause or error}.",
                    err = True,
                )
                if restored:
                    typer.echo("The previous launcher was restored.", err = True)
                elif self._retained_backup() is not None:
                    typer.echo(f"Manual recovery copy retained at: {self.backup}", err = True)
                raise typer.Exit(1)
        self._validated = True
        # Keep the copies until the launcher is back: they are the only recovery material.
        if not self._is_valid_pe(self.launcher):
            return
        # Not at a server's start: the server's job object would end the helper with it.
        if not _drop_refused_shim():
            atexit.register(_delete_after_exit, self.shim)
        for orphan in (self.stale, self.backup, self.legacy_backup):
            if orphan is None:
                continue
            try:
                orphan.unlink(missing_ok = True)
            except OSError:
                pass

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        try:
            if self.enabled and exc_type is not None and not self._validated:
                if not self._restore_runnable() and self._retained_backup() is not None:
                    typer.echo(f"Manual recovery copy retained at: {self.backup}", err = True)
        finally:
            self._release_lock()
        return False


def _managed_llama_runtime_is_the_active_one() -> bool:
    return _llama_runtime_to_grade() is not None


def _llama_runtime_to_grade() -> Optional[Path]:
    """The llama.cpp tree to grade, or None when the backend would load a runtime the user chose."""
    pinned = os.environ.get("LLAMA_SERVER_PATH", "").strip()
    # A pin to a missing file falls through to the managed tree, which must then be graded.
    if pinned:
        try:
            stops_the_finder = Path(pinned).is_file()
        except PermissionError:
            # is_file can raise for a locked file on Windows; the finder treats it as denied and stops.
            stops_the_finder = True
        except OSError:
            stops_the_finder = False
        if stops_the_finder:
            return None
    # Without this path, llama_cpp_path_settings swallows a failed storage.studio_db import and reads no selection.
    backend_dir = _PACKAGE_ROOT / "studio" / "backend"
    if backend_dir.is_dir() and str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    try:
        from studio.backend.utils.llama_cpp_path_settings import (
            expanded_user_path,
            get_stored_custom_llama_cpp_path,
            llama_server_candidates,
        )
        from studio.install_llama_prebuilt import default_managed_llama_dir
    except Exception:
        # Without the settings module no stored selection can be read, so use the managed root.
        from studio.install_llama_prebuilt import default_managed_llama_dir
        return default_managed_llama_dir()
    # UNSLOTH_LLAMA_CPP_PATH outranks the stored folder, unless the desktop set it (managed marker).
    override = (os.environ.get("UNSLOTH_LLAMA_CPP_PATH") or "").strip()
    # A custom STUDIO_HOME export can name the managed tree without setting the marker.
    managed_override = os.environ.get("UNSLOTH_STUDIO_MANAGED_LLAMA_CPP_PATH") == "1"
    if override and not managed_override:
        # Not default_managed_llama_dir(): it reads the override first and would call every pin managed.
        managed_override = _same_runtime_tree(
            expanded_user_path(override), _managed_llama_dir_ignoring_the_override()
        )
    if override and not managed_override:
        # Not graded: setup.sh / setup.ps1 never read UNSLOTH_LLAMA_CPP_PATH, so a repair would loop.
        if _layout_stops_discovery(llama_server_candidates(expanded_user_path(override))):
            return None
    if get_stored_custom_llama_cpp_path() is not None:
        return None
    if managed_override:
        # The finder skips an override naming the managed tree, which is still ours.
        return default_managed_llama_dir()
    # Ignore the override, or it names the folder just ruled out.
    return _managed_llama_dir_ignoring_the_override()


def _same_runtime_tree(left: Path, right: Path) -> bool:
    """Compares like mark_managed_llama_cpp_path: non-strict, and unreadable paths count as different."""
    try:
        return left.resolve(strict = False) == right.resolve(strict = False)
    except (OSError, RuntimeError, ValueError):
        return False


def _layout_stops_discovery(candidates) -> bool:
    """Presence, not usability: the finder refuses to fall back past a non-executable or denied server."""
    for candidate in candidates:
        try:
            if candidate.is_file():
                return True
        except PermissionError:
            return True
        except OSError:
            continue
    return False


def _managed_llama_dir_ignoring_the_override() -> Path:
    """The desktop scrubs the studio home variables, so restore the inferred root or the legacy tree is graded."""
    from studio.install_llama_prebuilt import default_managed_llama_dir

    # Master root first: runtimes sit beside studio/.
    master_dir = _master_root_llama_dir()
    if master_dir is not None:
        return master_dir

    saved = os.environ.pop("UNSLOTH_LLAMA_CPP_PATH", None)
    had_home = "UNSLOTH_STUDIO_HOME" in os.environ
    saved_home = os.environ.get("UNSLOTH_STUDIO_HOME")
    # A blank UNSLOTH_STUDIO_HOME= counts as unset.
    if _STUDIO_HOME_IS_CUSTOM and not (saved_home or "").strip():
        os.environ["UNSLOTH_STUDIO_HOME"] = str(STUDIO_HOME)
    try:
        return default_managed_llama_dir()
    finally:
        if saved is not None:
            os.environ["UNSLOTH_LLAMA_CPP_PATH"] = saved
        if had_home:
            os.environ["UNSLOTH_STUDIO_HOME"] = saved_home
        else:
            os.environ.pop("UNSLOTH_STUDIO_HOME", None)


@studio_app.command("desktop-capabilities", hidden = True)
def desktop_capabilities(
    json_output: bool = typer.Option(
        False,
        "--json",
        help = "Emit machine-readable JSON.",
    ),
):
    state = _install_state()
    payload = {
        "desktop_protocol_version": 1,
        # 2 adds studio_install_ok; the desktop treats < 2 as stale.
        "desktop_manageability_version": 2,
        "supports_provision_desktop_auth": True,
        "supports_api_only": True,
        "supports_desktop_backend_ownership": True,
        "studio_install_ok": bool(state["ok"]),
        "studio_install_reason": state["reason"],
        # Null when nothing is installed yet. Older desktops ignore both keys.
        "llama_runtime_ok": None,
        "llama_runtime_reason": "",
        "version": "unknown",
    }
    # A probe that cannot answer must not turn a working install stale.
    try:
        from studio.install_llama_prebuilt import installed_runtime_health
        runtime_root = _llama_runtime_to_grade()
        if runtime_root is not None:
            health = installed_runtime_health(runtime_root)
            if health is not None:
                payload["llama_runtime_ok"], payload["llama_runtime_reason"] = health
        else:
            # Not cached: depends on an unwatched selection; managed.rs keys off this reason.
            payload["llama_runtime_reason"] = "llama_runtime_not_managed"
    except Exception:
        # Never cache a failed attempt: it shares the damaged tree's fingerprint.
        payload["llama_runtime_ok"] = None
        payload["llama_runtime_reason"] = "llama_runtime_probe_failed"
    try:
        from importlib.metadata import version as package_version
        payload["version"] = package_version("unsloth")
    except Exception:
        pass

    if json_output:
        typer.echo(json.dumps(payload, sort_keys = True))
        return

    for key, value in payload.items():
        typer.echo(f"{key}: {value}")


@studio_app.command("verify-install")
def verify_install(
    json_output: bool = typer.Option(
        False,
        "--json",
        help = "Emit machine-readable JSON.",
    ),
):
    """Check that the Unsloth Studio dependency install completed.

    Exits 0 when complete, 1 otherwise. setup.sh / setup.ps1 use the exit code
    to decide whether the "already up to date" fast path may be taken.

    Scans the installed files too, unlike `desktop-capabilities`: nothing times
    this one out.
    """
    state = _install_state(deep = True)

    if json_output:
        typer.echo(json.dumps(state, sort_keys = True))
        raise typer.Exit(0 if state["ok"] else 1)

    if state["ok"]:
        typer.echo("Unsloth Studio install is complete.")
        raise typer.Exit(0)

    typer.echo(f"Unsloth Studio install is incomplete ({state['reason']}).")
    if state["missing"]:
        typer.echo(f"  missing packages: {', '.join(state['missing'])}")
    if _is_portable():
        typer.echo(f"  to repair it, {_portable_repair()}")
    else:
        typer.echo("  repair with: unsloth studio update")
    raise typer.Exit(1)


@studio_app.command("provision-desktop-auth", hidden = True)
def provision_desktop_auth():
    """Create/repair desktop auth state for the local machine."""
    auth_dir = STUDIO_HOME / "auth"
    secret = _create_desktop_secret_in_cli()
    _write_auth_secret(auth_dir / DESKTOP_SECRET_FILE, secret)
    typer.echo("Desktop auth ready.")


def _owner_login_alias(conn: sqlite3.Connection) -> Optional[str]:
    if "login_alias" not in {row[1] for row in conn.execute("PRAGMA table_info(auth_user)")}:
        return None
    row = conn.execute(
        "SELECT login_alias FROM auth_user WHERE username = ?", (DEFAULT_ADMIN_USERNAME,)
    ).fetchone()
    return row[0] if row else None


def _reset_password_username(conn: sqlite3.Connection, username: Optional[str]) -> str:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(auth_user)")}
    active_filter = " WHERE is_active = 1" if "is_active" in columns else ""
    count = conn.execute("SELECT COUNT(*) FROM auth_user" + active_filter).fetchone()[0]
    if username is None and count > 1:
        typer.echo("Error: --username is required when multiple accounts are active.", err = True)
        raise typer.Exit(1)
    target = DEFAULT_ADMIN_USERNAME if username is None else username.casefold()
    if target == DEFAULT_ADMIN_USERNAME:
        _ensure_cli_default_admin(conn)
    elif conn.execute("SELECT 1 FROM auth_user WHERE username = ?", (target,)).fetchone() is None:
        if _owner_login_alias(conn) != target:
            typer.echo("Error: account not found.", err = True)
            raise typer.Exit(1)
        target = DEFAULT_ADMIN_USERNAME
    return target


@studio_app.command("reset-password")
def reset_password(
    username: Optional[str] = typer.Option(
        None, "--username", help = "Account to reset; required with multiple active accounts."
    ),
):
    """Reset an Unsloth account password. Rotates in place, so nothing needs restarting. Shared /p
    preview links are not revoked; rotate those in Settings if the old password leaked."""
    new_password = _generate_reset_password()
    try:
        conn = _connect_auth_db()
    except (OSError, sqlite3.Error) as exc:
        typer.echo(
            f"Error: could not open the auth database ({exc}). Check that "
            f"{STUDIO_HOME / 'auth'} is writable; if auth.db itself is unreadable, stop "
            "Unsloth, delete it, and start again to re-seed.",
            err = True,
        )
        raise typer.Exit(1)

    try:
        conn.execute("BEGIN IMMEDIATE")
        target = _reset_password_username(conn, username)
        alias = _owner_login_alias(conn) if target == DEFAULT_ADMIN_USERNAME else None
        _cli_update_password(conn, target, new_password, revoke_api_keys = True)
    except (OSError, sqlite3.Error) as exc:
        typer.echo(f"Error: could not reset the password ({exc}).", err = True)
        raise typer.Exit(1)
    finally:
        conn.close()

    signs_in_as = f" (also signs in as '{alias}')" if alias else ""
    typer.echo(f"New password for '{target}'{signs_in_as}: {new_password}")
    typer.echo(
        "Sessions and API keys revoked. A running Unsloth takes it on the next request, "
        "though repeated failed logins can hold the rate limit shut for up to a minute."
    )


@studio_app.command("reset-token-limit-password")
def reset_token_limit_password(
    username: Optional[str] = typer.Option(
        None, "--username", help = "Account to reset; required with multiple active accounts."
    ),
):
    """Remove a forgotten token limit password. The limit itself and what was used stay as they are."""
    try:
        with contextlib.closing(_connect_auth_db()) as auth_db:
            target = _reset_password_username(auth_db, username)
            home = STUDIO_HOME
            if target != DEFAULT_ADMIN_USERNAME:
                (account_id,) = auth_db.execute(
                    "SELECT account_id FROM auth_user WHERE username = ?", (target,)
                ).fetchone()
                home = home / "accounts" / account_id
        removed = 0
        if (home / "studio.db").is_file():
            with contextlib.closing(sqlite3.connect(home / "studio.db", timeout = 30)) as conn, conn:
                if conn.execute("PRAGMA table_info(usage_cap)").fetchone():
                    removed = conn.execute(
                        "UPDATE usage_cap SET lock_salt = NULL, lock_hash = NULL"
                        " WHERE lock_hash IS NOT NULL"
                    ).rowcount
    except (OSError, sqlite3.Error) as exc:
        typer.echo(f"Error: could not remove the token limit password ({exc}).", err = True)
        raise typer.Exit(1)
    typer.echo(
        f"Removed the token limit password for '{target}'."
        if removed
        else f"'{target}' has no token limit password."
    )
