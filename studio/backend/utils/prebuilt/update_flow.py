# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Shared mechanics of the llama.cpp / whisper.cpp in-app prebuilt updates. The component modules (utils.llama_cpp_update / utils.whisper_cpp_update) keep their public names, job dicts, and update policy (version comparison, pinning, pre/post install steps); everything mechanical (managed-root resolution, local-link detection, the resolve probe, the streamed installer run) lives here, parameterized so the modules' monkeypatch seams keep working."""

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

# Markerless (source-build) resolve answers are memoized for 24h; only successful answers are cached so a network blip retries.
RESOLVE_TTL_SECONDS = 24 * 60 * 60

# Matches the installer's download progress lines, e.g. "Downloading x.zip:  35.0% (12.3 MiB/35.1 MiB) at 8.2 MiB/s".
PROGRESS_LINE_RE = re.compile(r"(\d+(?:\.\d+)?)%\s*\(")
# The installer announces each server it starts to validate a build.
CHILD_PID_LINE_RE = re.compile(r"\AUNSLOTH_INSTALLER_CHILD (started|stopped) (\d+)\Z")
# The download dominates the update; extract/validate fill the last slice.
DOWNLOAD_PROGRESS_CEILING = 0.95


class InstallerExit(RuntimeError):
    """Installer subprocess exited nonzero; carries the exit code so phase runners can special-case contractual codes (whisper's 2 = unavailable)."""

    def __init__(self, returncode: int, message: str) -> None:
        super().__init__(message)
        self.returncode = returncode


# Any installer log line. whisper.cpp updates run through this same helper, so the component is matched as a pattern rather than llama's alone. The prefix is also what separates the installer's own lines from the unprefixed system report it prints after them.
_PREBUILT_LOG_RE = re.compile(r"^\[[\w.-]+-prebuilt\]\s?(?P<body>.*)$")
# The verdict line an installer logs before it exits: "prebuilt fallback reason:", "prebuilt install failed:", "prebuilt install refused:", "prebuilt busy reason:", "fatal helper error:", "fatal helper busy conflict:".
_PREBUILT_VERDICT_RE = re.compile(
    r"^(?:prebuilt\b[^:]*\b(?:reason|failed|refused)"
    r"|fatal helper (?:error|busy conflict)):\s*(?P<detail>.*)$"
)
# A multi-line reason (the preflight failure lists one library per line) is logged one prefixed line at a time, so a verdict owns the prefixed lines that follow it. Bounded because only the installer's own framing bounds them.
_VERDICT_CONTINUATION_LIMIT = 8


# install_llama_prebuilt.py logs this when the CUDA runtime it needs could not be installed.
CPU_FALLBACK_NOTICE = "llama.cpp will run on the CPU"


def is_github_rate_limit_text(text: str) -> bool:
    """Whether installer output blames a GitHub API rate limit. Both halves are required: huggingface.co rate-limits the validation model download with its own 429, and that failure also reaches the updater as installer exit 2, so rate-limit wording alone would hand a user GH_TOKEN advice that cannot fix it. GitHub itself answers an exceeded primary or secondary limit with 403 or 429."""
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
    """Whether the installer ran with a GitHub token, as fetch_json reads it."""
    source = os.environ if env is None else env
    return bool(source.get("GH_TOKEN") or source.get("GITHUB_TOKEN"))


def github_rate_limit_advice(token_present: bool) -> str:
    """What the user can actually do about the rate limit they just hit. An authenticated run has already spent the larger quota, or tripped a secondary limit, and telling it to set the token it is holding is advice it cannot act on. The installer draws the same distinction: fetch_json only appends the token hint when neither variable is set."""
    if token_present:
        return "Wait for the limit to reset and try again."
    return "Set GH_TOKEN or GITHUB_TOKEN to avoid GitHub API rate limits."


def _installer_verdict(lines: Sequence[str]) -> str | None:
    """The reason the installer exited on, with its continuation lines. The installer logs that reason before dumping a long system report (Windows PATH lines, nvidia-smi, ldd), so a raw tail hides rate-limit and network errors behind noise (#9970). The last verdict wins: it is the one the installer exited on, while an earlier rate-limit retry may have succeeded on a later attempt. An unprefixed line ends a verdict, which is where the system report begins."""
    verdict: list[str] | None = None
    open_block: list[str] | None = None
    for line in lines:
        stripped = line.strip()
        if CHILD_PID_LINE_RE.match(stripped) is not None:
            # A grandchild announcement is protocol, not output: it can land between a reason and its continuation lines without ending either.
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
    """Build an installer failure message that prefers the verdict over tail noise. *verdict_lines* and *hint_lines* are what stream_installer kept as they streamed: the system report is long enough on a Linux CUDA host to push the reason out of the bounded tail, so the tail alone is not a reliable place to find it. A rate-limit hint only annotates the tail, because the run may have retried past it and died of something else entirely. *env* is the environment the installer ran with, which decides the rate-limit advice."""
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
    """A fresh idle job-state dict (one per component module)."""
    return dict(_IDLE_JOB_FIELDS)


def reset_job(job: dict, job_lock: threading.Lock) -> None:
    """Return a job tracker to idle (test seam)."""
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
    """The directory holding the install marker: the install root the installer wrote and the one we re-install into. Walks up from the binary like the freshness marker reader does."""
    if not binary_path:
        return None
    p = Path(binary_path)
    for parent in list(p.parents)[:5]:
        if (parent / marker_name).is_file():
            return parent
    return None


def find_installer_script(*, env_var: str, script_name: str) -> Optional[Path]:
    """Locate the installer script. Honours the env override, then searches up from this file for both ``<root>/<script>`` and ``<root>/studio/<script>`` so it works in the dev tree and in an installed Unsloth layout."""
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
    """Run one of the installer's read-only resolvers (``--resolve-prebuilt latest`` by default) with ``--output-format json``; return the parsed payload or None. Fail-open: any error -> None so a source build never blocks the app. ``extra_env`` carries what the resolver cannot re-derive: the arch a previous install recorded, which setup forwarded from a probe this subprocess does not have. Part of the cache key, so changing it re-resolves rather than replaying a value found without it. ``max_age`` lets a forced call accept an answer at most that old."""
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
    """True when ``path`` is a locally-linked component dir: a POSIX symlink or a Windows junction / reparse point. Such a link resolves into the user's own checkout, so Unsloth must never auto-update it."""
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
    """True when ``path`` resolves inside $UNSLOTH_STUDIO_APP: the Docker image links its own code from there into the Studio home, so such a link is ours, not a user checkout. False wherever the variable is unset."""
    app = (os.environ.get("UNSLOTH_STUDIO_APP") or "").strip()
    if not app:
        return False
    try:
        root = os.path.realpath(app)
        return os.path.commonpath([root, os.path.realpath(path)]) == root
    except (OSError, ValueError):
        return False


def active_install_is_local_link(binary: Optional[str], *, dir_name: str) -> bool:
    """True when the active server binary resolves through a locally-linked component directory. An update would write through that link into the user's checkout (or fail), so the install is treated as externally managed: none is offered or applied. Checks only up to and including the component dir so a symlinked HOME / studio root above it can't trip a false positive, and skips a link into the image's own code tree (see resolves_into_studio_app_tree): the Docker image links whisper.cpp into the Studio home from there, and a --with-whisper-cpp-dir / --with-llama-cpp-dir checkout never resolves inside it."""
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
    """The Unsloth-managed component root the active binary lives under, or None when unmanaged. Installing where the active binary is not would not replace what discovery runs (a pinned server path, then the custom dir, then a component tree), so we refuse rather than install into an inactive or foreign tree."""
    if marker_root is not None:
        return marker_root
    if not binary:
        return None
    # The server-path pin is an explicit user choice that wins in discovery, so never auto-replace its tree, even the user's own checkout.
    if os.environ.get(server_path_var):
        return None
    p = Path(binary)
    env = os.environ.get(cpp_path_var)
    if env and is_under(p, Path(env)):
        return Path(env)
    for parent in p.parents:
        if parent.name == dir_name:
            return parent
    # PATH / system / custom install: not a managed tree, so do not offer.
    return None


def local_link_status(job: dict, job_lock: threading.Lock) -> dict:
    """Status payload for a local-link install: unmanaged, no update offered."""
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
    """Forward --rocm-gfx/--has-rocm from the marker asset, mirroring setup.sh. The installer probe can miss the gfx arch on amd-smi-only hosts; per-gfx ROCm bundles carry the family in the name (rocm-gfx110X), version-tagged bundles only rocm/hip."""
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
    """The pids the installer reported started, drained one at a time. Two threads drain it: the timeout watchdog, and the reader thread in its `finally` (``Timer.cancel()`` does not stop a callback that has already begun). A bare ``while pids: pids.pop()`` raises KeyError out of the loser of that race, replacing the installer error the caller is meant to see, so emptiness and the take are decided together."""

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
        """One pid, or None once there are none left."""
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
    """Run the installer, streaming its progress lines into job["progress"] (or through set_progress when given, e.g. a chained-phase progress window). Raises RuntimeError on timeout or a nonzero exit (with an output tail). Returns whether it said llama.cpp will run on the CPU, which it exits 0 on (#17663). *reasons*, when given, receives the reason a successful run logged (an installer that kept the existing install exits 0 with one)."""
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
        # Make the Python child emit the UTF-8 we decode above.
        env = utf8_child_env(env),
        # Deliberately NOT start_new_session: the desktop stop path force-kills this process group, and a session of its own would leave the installer rewriting files after the app reports stopped.
        **child_popen_kwargs(),
    )
    # The kwargs above are empty on macOS, so record it: an installer that outlives its owner keeps replacing files under the next launch.
    adopt_pid(proc.pid)
    timed_out = threading.Event()

    announced = AnnouncedChildren()

    def _stop_announced() -> None:
        # This process keeps running after an installer error, so no startup sweep is coming: a validation server left here holds the GPU and the staged files through the retry.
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
    # Two buckets, not one: a run can log a dozen rate-limit retries before the verdict line, and a single capped list would fill with retries and drop the verdict, which is the line the user needs.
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
                # Restart the block: this verdict supersedes any earlier one.
                verdict_lines = [line]
                open_verdict = True
            elif open_verdict and body is not None:
                if len(verdict_lines) <= _VERDICT_CONTINUATION_LIMIT:
                    verdict_lines.append(line)
            elif body is None and child_line is None:
                # Where the unprefixed system report starts, the verdict ends. A grandchild announcement is protocol, not output, and never ends one.
                open_verdict = False
            if not open_verdict and len(hint_lines) < 4 and is_github_rate_limit_text(line):
                hint_lines.append(line)
            child = child_line
            if child is not None:
                # Recorded while it runs and dropped when the installer says it stopped; one it never got to report stays for the sweep.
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
        # Anything it started and never reported as stopped, whether it timed out, exited nonzero, or died mid-line.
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
    """Initial breakdown entry for one phase of a chained job."""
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
    """Run update phases in order into one shared job dict (the worker of a combined llama+whisper apply). Each phase spec: ``name`` (breakdown key), ``weight`` (progress slice, normalized over runnable phases), ``run`` (callable(set_progress) -> result dict with to_tag/reload_required/message, raises on failure; None = skipped) and ``skip_reason`` / ``failure_message``. A failing phase aborts the chain: later phases are marked skipped (reason "aborted") and the job goes to error, keeping the reload_required and messages of already-succeeded phases so a partial success stays visible."""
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
            # Recovery runs before the terminal state: pollers stop and resync as soon as they see it.
            note = on_failure() if on_failure is not None else None
            if phase.get("affects_job_reload", True):
                reload_required = reload_required or bool(getattr(exc, "reload_required", False))
            with job_lock:
                job["phases"][name].update(state = PHASE_ERROR, error = str(exc))
                for later in phases[index + 1 :]:
                    if later.get("run") is not None:
                        job["phases"][later["name"]].update(state = PHASE_SKIPPED, reason = "aborted")
                # A partial success keeps its messages and reload_required so the caller sees the earlier phase did land.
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
        # Only phases affecting the primary llama server may raise the job-level reload flag: the frontend resyncs chat model state off it, and a whisper-only sidecar reload must not clear the chat checkpoint. Per-phase reload_required stays visible under job["phases"].
        if phase.get("affects_job_reload", True):
            reload_required = reload_required or bool(result.get("reload_required"))
            # The legacy job-level to_tag means "the llama build now installed"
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
