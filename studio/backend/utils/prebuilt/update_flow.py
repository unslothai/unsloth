# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import structlog

from utils.child_stdio import utf8_child_env
from utils.prebuilt import single_flight
from utils.process_lifetime import adopt_pid, child_popen_kwargs, forget_pid, terminate_pid

logger = structlog.get_logger(__name__)

# Only successful resolves are cached, so a network blip retries.
RESOLVE_TTL_SECONDS = 24 * 60 * 60

PROGRESS_LINE_RE = re.compile(r"(\d+(?:\.\d+)?)%\s*\(")
CHILD_PID_LINE_RE = re.compile(r"\AUNSLOTH_INSTALLER_CHILD (started|stopped) (\d+)\Z")
DOWNLOAD_PROGRESS_CEILING = 0.95


class InstallerExit(RuntimeError):
    """whisper's installer exit code 2 means unavailable."""

    def __init__(self, returncode: int, message: str) -> None:
        super().__init__(message)
        self.returncode = returncode


_PREBUILT_LOG_RE = re.compile(r"^\[[\w.-]+-prebuilt\]\s?(?P<body>.*)$")
# Verdict lines, such as "prebuilt install failed:".
_PREBUILT_VERDICT_RE = re.compile(
    r"^(?:prebuilt\b[^:]*\b(?:reason|failed|refused)"
    r"|fatal helper (?:error|busy conflict)):\s*(?P<detail>.*)$"
)
_VERDICT_CONTINUATION_LIMIT = 8


# The installer logs this when the CUDA runtime could not be installed.
CPU_FALLBACK_NOTICE = "llama.cpp will run on the CPU"


def is_github_rate_limit_text(text: str) -> bool:
    """Require "github": huggingface.co 429s also exit 2, and GH_TOKEN advice can't fix those."""
    lowered = text.lower()
    if "github" not in lowered:
        return False
    return (
        "rate limit" in lowered
        or "too many requests" in lowered
        or "returned 403" in lowered
        or "returned 429" in lowered
    )


def github_token_present(env: Optional[dict] = None) -> bool:
    source = os.environ if env is None else env
    return bool(source.get("GH_TOKEN") or source.get("GITHUB_TOKEN"))


def github_rate_limit_advice(token_present: bool) -> str:
    if token_present:
        return "Wait for the limit to reset and try again."
    return "Set GH_TOKEN or GITHUB_TOKEN to avoid GitHub API rate limits."


def _installer_verdict(lines: Sequence[str]) -> str | None:
    """Last verdict wins; a raw tail hides it behind the long system report (#9970)."""
    verdict: list[str] | None = None
    open_block: list[str] | None = None
    for line in lines:
        stripped = line.strip()
        if CHILD_PID_LINE_RE.match(stripped) is not None:
            # Child PID lines can fall inside a multi-line reason without ending it.
            continue
        log_line = _PREBUILT_LOG_RE.match(stripped)
        if log_line is None:
            open_block = None
            continue
        body = log_line.group("body").strip()
        match = _PREBUILT_VERDICT_RE.match(body)
        if match is not None:
            verdict = open_block = [match.group("detail").strip()]
        elif open_block is not None and len(open_block) <= _VERDICT_CONTINUATION_LIMIT:
            open_block.append(body)
    if verdict is None:
        return None
    detail = "\n".join(part for part in verdict if part)
    return detail or None


def format_installer_failure_message(
    returncode: int,
    lines: Sequence[str],
    verdict_lines: Sequence[str] = (),
    hint_lines: Sequence[str] = (),
    env: Optional[dict] = None,
) -> str:
    advice = github_rate_limit_advice(github_token_present(env))
    detail = _installer_verdict(verdict_lines) or _installer_verdict(lines)
    if detail:
        if is_github_rate_limit_text(detail):
            return (
                f"installer exited {returncode}: GitHub API rate limit exceeded while "
                f"fetching prebuilt releases. {advice}"
            )
        clipped = detail if len(detail) <= 1500 else detail[:1497] + "..."
        return f"installer exited {returncode}: {clipped}"
    tail = "".join(lines).strip()[-1500:] or "no output"
    if any(is_github_rate_limit_text(line) for line in (*hint_lines, *lines)):
        return (
            f"installer exited {returncode}: GitHub API rate limit exceeded while fetching "
            f"prebuilt releases. {advice} Installer output: {tail}"
        )
    return f"installer exited {returncode}: {tail}"


JOB_IDLE = "idle"
JOB_RUNNING = "running"
JOB_SUCCESS = "success"
JOB_ERROR = "error"

PHASE_PENDING = "pending"
PHASE_RUNNING = "running"
PHASE_SUCCESS = "success"
PHASE_ERROR = "error"
PHASE_SKIPPED = "skipped"

_IDLE_JOB_FIELDS = dict(
    state = JOB_IDLE,
    operation = None,
    requested_backend = None,
    message = "",
    from_tag = None,
    to_tag = None,
    reload_required = None,
    error = None,
    progress = None,
    started_at = None,
    finished_at = None,
    phases = None,
)


def new_job() -> dict:
    return dict(_IDLE_JOB_FIELDS)


def reset_job(job: dict, job_lock: threading.Lock) -> None:
    with job_lock:
        job.update(_IDLE_JOB_FIELDS)


_utcnow_lock = threading.Lock()
_utcnow_seq = 0


def utcnow() -> str:
    """Millisecond UTC stamp with a per-process sequence suffix.

    Job started_at/finished_at values double as identity keys (the frontend
    dedupes start signals and reload notices by them), so two jobs claimed in
    the same whole second must never share a stamp (#23334 review).
    """
    global _utcnow_seq
    now = time.time()
    with _utcnow_lock:
        _utcnow_seq += 1
        seq = _utcnow_seq
    base = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now))
    return f"{base}.{int(now % 1 * 1000):03d}Z#{seq:06d}"


def is_under(path: Path, root: Path) -> bool:
    try:
        p, r = path.resolve(), root.resolve()
    except (OSError, ValueError):
        p, r = path, root
    return p == r or r in p.parents


def install_dir_for(binary_path: Optional[str], *, marker_name: str) -> Optional[Path]:
    if not binary_path:
        return None
    p = Path(binary_path)
    for parent in list(p.parents)[:5]:
        if (parent / marker_name).is_file():
            return parent
    return None


def find_installer_script(*, env_var: str, script_name: str) -> Optional[Path]:
    env = os.environ.get(env_var)
    if env and Path(env).is_file():
        return Path(env)
    here = Path(__file__).resolve()
    for up in here.parents:
        for cand in (up / script_name, up / "studio" / script_name):
            if cand.is_file():
                return cand
    return None


def resolve_prebuilt_for_host(
    *,
    force_refresh: bool,
    memo: dict,
    installer_script: Callable[[], Optional[Path]],
    log_message: str,
    extra_args: tuple[str, ...] = (),
    mode: tuple[str, ...] = ("--resolve-prebuilt", "latest"),
    extra_env: Optional[dict[str, str]] = None,
    max_age: Optional[float] = None,
) -> Optional[dict]:
    """Fail-open: errors return None so a source build never blocks the app."""
    now = time.time()
    cache_key = (*mode, *extra_args, *sorted((extra_env or {}).items()))
    if memo.get("key") == cache_key:
        age = now - memo.get("at", 0.0)
        if not force_refresh and age < RESOLVE_TTL_SECONDS:
            return memo.get("value")
        if force_refresh and max_age is not None and 0 <= age < max_age:
            return memo.get("value")
    gen = single_flight.generation(memo)
    return single_flight.run(
        ("resolve", id(memo), gen, cache_key),
        lambda: _run_resolver(
            memo = memo,
            gen = gen,
            cache_key = cache_key,
            installer_script = installer_script,
            log_message = log_message,
            extra_args = extra_args,
            mode = mode,
            extra_env = extra_env,
        ),
    )


def _run_resolver(
    *,
    memo: dict,
    gen: int,
    cache_key: tuple,
    installer_script: Callable[[], Optional[Path]],
    log_message: str,
    extra_args: tuple[str, ...],
    mode: tuple[str, ...],
    extra_env: Optional[dict[str, str]],
) -> Optional[dict]:
    now = time.time()
    script = installer_script()
    if script is None:
        return None
    value: Optional[dict] = None
    try:
        cmd = [
            sys.executable,
            str(script),
            *mode,
            "--output-format",
            "json",
            *extra_args,
        ]
        proc = subprocess.run(
            cmd,
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 60,
            env = {**os.environ, **extra_env} if extra_env else None,
        )
        out = (proc.stdout or "").strip()
        if proc.returncode == 0 and out:
            parsed = json.loads(out.splitlines()[-1])
            if isinstance(parsed, dict):
                value = parsed
    except Exception as exc:  # pragma: no cover - subprocess/json defensive
        logger.debug(log_message, error = str(exc))
        value = None
    # Not stored if an install invalidated the memo meanwhile (pre-install answer).
    if value is not None and single_flight.generation(memo) == gen:
        memo.update(at = now, key = cache_key, value = value)
    return value


def is_external_link(path: Optional[Path]) -> bool:
    """External links resolve into the user's own checkout: never auto-update them."""
    if path is None:
        return False
    try:
        if os.path.islink(path):
            return True
    except OSError:
        return False
    if os.name == "nt":
        try:
            import stat
            attrs = os.lstat(path).st_file_attributes  # type: ignore[attr-defined]
            return bool(attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT)
        except (OSError, AttributeError):
            return False
    return False


def resolves_into_studio_app_tree(path: Path) -> bool:
    """The Docker image links its own code from $UNSLOTH_STUDIO_APP, so those links are ours."""
    app = (os.environ.get("UNSLOTH_STUDIO_APP") or "").strip()
    if not app:
        return False
    try:
        root = os.path.realpath(app)
        return os.path.commonpath([root, os.path.realpath(path)]) == root
    except (OSError, ValueError):
        return False


def active_install_is_local_link(binary: Optional[str], *, dir_name: str) -> bool:
    """Stop at the component dir so a symlinked HOME or studio root can't false-positive."""
    if not binary:
        return False
    for parent in Path(binary).parents:
        if is_external_link(parent) and not resolves_into_studio_app_tree(parent):
            return True
        if parent.name == dir_name:
            break
    return False


def managed_install_root(
    binary: Optional[str],
    *,
    marker_root: Optional[Path],
    server_path_var: str,
    cpp_path_var: str,
    dir_name: str,
) -> Optional[Path]:
    """None when unmanaged: never install into an inactive or foreign tree."""
    if marker_root is not None:
        return marker_root
    if not binary:
        return None
    # The server-path pin is an explicit user choice; never auto-replace its tree.
    if os.environ.get(server_path_var):
        return None
    p = Path(binary)
    env = os.environ.get(cpp_path_var)
    if env and is_under(p, Path(env)):
        return Path(env)
    for parent in p.parents:
        if parent.name == dir_name:
            return parent
    return None


def local_link_status(job: dict, job_lock: threading.Lock) -> dict:
    with job_lock:
        snapshot = dict(job)
    return {
        "supported": False,
        "update_available": False,
        "stale": False,
        "installed_tag": None,
        "latest_tag": None,
        "published_repo": None,
        "installed_at_utc": None,
        "age_days": None,
        "source_build": False,
        "local_link": True,
        "update_size_bytes": None,
        "job": snapshot,
    }


def rocm_install_args(asset: Optional[str]) -> list[str]:
    """ROCm args from the marker asset, as setup.sh passes them; the probe can miss the gfx arch on amd-smi-only hosts."""
    if not asset:
        return []
    low = asset.lower()
    if "rocm" not in low and "hip" not in low:
        return []
    gfx = re.search(r"-gfx[0-9a-z]+", low)
    if gfx:
        return ["--rocm-gfx", gfx.group(0).lstrip("-")]
    return ["--has-rocm"]


class AnnouncedChildren:
    """Two threads drain this (Timer.cancel() can't stop a running callback): pop atomically."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pids: set[int] = set()

    def add(self, pid: int) -> None:
        with self._lock:
            self._pids.add(pid)

    def discard(self, pid: int) -> None:
        with self._lock:
            self._pids.discard(pid)

    def take(self) -> Optional[int]:
        with self._lock:
            return self._pids.pop() if self._pids else None


def stream_installer(
    cmd: list[str],
    env: dict[str, str],
    *,
    timeout_seconds: int,
    job: Optional[dict] = None,
    job_lock: Optional[threading.Lock] = None,
    set_progress: Optional[Callable[[float], None]] = None,
    reasons: Optional[list[str]] = None,
) -> bool:
    """Returns True if llama.cpp will run on the CPU; the installer still exits 0 (#17663)."""
    if set_progress is None:
        assert job is not None and job_lock is not None

        def set_progress(fraction: float) -> None:
            with job_lock:
                job["progress"] = max(job.get("progress") or 0.0, fraction)

    proc = subprocess.Popen(
        cmd,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        env = utf8_child_env(env),
        # No start_new_session: desktop stop kills this process group, including the installer.
        **child_popen_kwargs(),
    )
    # Kwargs are empty on macOS; record the pid to stop an orphan installer replacing files.
    adopt_pid(proc.pid)
    timed_out = threading.Event()

    announced = AnnouncedChildren()

    def _stop_announced() -> None:
        # No startup sweep is coming: a leftover validation server holds the GPU and staged files.
        while True:
            pid = announced.take()
            if pid is None:
                return
            terminate_pid(pid)

    def _kill_on_timeout() -> None:
        timed_out.set()
        proc.kill()
        _stop_announced()

    watchdog = threading.Timer(timeout_seconds, _kill_on_timeout)
    watchdog.daemon = True
    watchdog.start()
    tail_lines: list[str] = []
    # Separate lists so rate-limit retries can't crowd the verdict out of a cap.
    verdict_lines: list[str] = []
    hint_lines: list[str] = []
    open_verdict = False
    runs_on_cpu = False
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            tail_lines.append(line)
            runs_on_cpu = runs_on_cpu or CPU_FALLBACK_NOTICE in line
            if len(tail_lines) > 80:
                del tail_lines[0]
            stripped = line.strip()
            child_line = CHILD_PID_LINE_RE.match(stripped)
            log_line = None if child_line is not None else _PREBUILT_LOG_RE.match(stripped)
            body = log_line.group("body").strip() if log_line is not None else None
            if body is not None and _PREBUILT_VERDICT_RE.match(body) is not None:
                verdict_lines = [line]
                open_verdict = True
            elif open_verdict and body is not None:
                if len(verdict_lines) <= _VERDICT_CONTINUATION_LIMIT:
                    verdict_lines.append(line)
            elif body is None and child_line is None:
                # The unprefixed system report ends the verdict; child PID lines don't.
                open_verdict = False
            if not open_verdict and len(hint_lines) < 4 and is_github_rate_limit_text(line):
                hint_lines.append(line)
            child = child_line
            if child is not None:
                started, child_pid = child.group(1) == "started", int(child.group(2))
                if started:
                    adopt_pid(child_pid)
                    announced.add(child_pid)
                else:
                    forget_pid(child_pid)
                    announced.discard(child_pid)
                continue
            m = PROGRESS_LINE_RE.search(line)
            if m is None:
                continue
            set_progress(min(float(m.group(1)) / 100.0, 1.0) * DOWNLOAD_PROGRESS_CEILING)
        returncode = proc.wait()
    finally:
        watchdog.cancel()
        if proc.poll() is not None:
            forget_pid(proc.pid)
        _stop_announced()
    if timed_out.is_set():
        raise RuntimeError(f"installer timed out after {timeout_seconds}s")
    if returncode != 0:
        raise InstallerExit(
            returncode,
            format_installer_failure_message(
                returncode, tail_lines, verdict_lines, hint_lines, env = env
            ),
        )
    if reasons is not None:
        reason = _installer_verdict(verdict_lines)
        if reason:
            reasons.append(reason)
    return runs_on_cpu


def _new_phase_record(spec: dict) -> dict:
    runnable = spec.get("run") is not None
    return {
        "state": PHASE_PENDING if runnable else PHASE_SKIPPED,
        "reason": None if runnable else spec.get("skip_reason"),
        "progress": None,
        "to_tag": None,
        "reload_required": None,
        "message": "",
        "error": None,
    }


def run_chained_update(
    phases: list[dict],
    *,
    job: dict,
    job_lock: threading.Lock,
    on_failure: Optional[Callable[[], Optional[str]]] = None,
) -> None:
    runnable = [p for p in phases if p.get("run") is not None]
    total_weight = sum(float(p.get("weight") or 1.0) for p in runnable) or 1.0
    with job_lock:
        job["phases"] = {p["name"]: _new_phase_record(p) for p in phases}

    offset = 0.0
    done_messages: list[str] = []
    reload_required = False
    primary_to_tag: Optional[str] = None
    for index, phase in enumerate(phases):
        if phase.get("run") is None:
            continue
        name = phase["name"]
        weight = float(phase.get("weight") or 1.0) / total_weight
        with job_lock:
            job["phases"][name].update(state = PHASE_RUNNING, progress = 0.0)

        def set_progress(
            fraction: float,
            *,
            _name: str = name,
            _base: float = offset,
            _slice: float = weight,
        ) -> None:
            f = max(0.0, min(float(fraction), 1.0))
            with job_lock:
                record = job["phases"][_name]
                record["progress"] = max(record.get("progress") or 0.0, f)
                job["progress"] = max(job.get("progress") or 0.0, _base + f * _slice)

        try:
            result = phase["run"](set_progress) or {}
        except Exception as exc:
            failure = phase.get("failure_message") or f"{name} update failed."
            # Run recovery before the terminal state: pollers stop and resync once they see it.
            note = on_failure() if on_failure is not None else None
            if phase.get("affects_job_reload", True):
                reload_required = reload_required or bool(getattr(exc, "reload_required", False))
            with job_lock:
                job["phases"][name].update(state = PHASE_ERROR, error = str(exc))
                for later in phases[index + 1 :]:
                    if later.get("run") is not None:
                        job["phases"][later["name"]].update(state = PHASE_SKIPPED, reason = "aborted")
                # Keep earlier messages and reload_required so the caller sees that phase landed.
                job.update(
                    state = JOB_ERROR,
                    message = " ".join(done_messages + [failure] + ([note] if note else [])),
                    to_tag = primary_to_tag,
                    error = str(exc),
                    finished_at = utcnow(),
                )
                if done_messages or reload_required:
                    job["reload_required"] = reload_required
            return
        set_progress(1.0)
        offset += weight
        with job_lock:
            if result.get("skipped"):
                job["phases"][name].update(
                    state = PHASE_SKIPPED,
                    reason = result.get("skip_reason") or "up_to_date",
                )
            else:
                job["phases"][name].update(
                    state = PHASE_SUCCESS,
                    to_tag = result.get("to_tag"),
                    reload_required = result.get("reload_required"),
                    message = result.get("message") or "",
                )
        if result.get("message"):
            done_messages.append(result["message"])
        # Only primary-server phases raise job reload: whisper must not clear the chat checkpoint.
        if phase.get("affects_job_reload", True):
            reload_required = reload_required or bool(result.get("reload_required"))
            # Job-level to_tag means the installed llama build.
            if primary_to_tag is None and phase.get("reports_job_tag", True):
                primary_to_tag = result.get("to_tag")

    with job_lock:
        job.update(
            state = JOB_SUCCESS,
            message = " ".join(done_messages) or "Already up to date.",
            to_tag = primary_to_tag,
            reload_required = reload_required,
            error = None,
            progress = 1.0,
            finished_at = utcnow(),
        )
