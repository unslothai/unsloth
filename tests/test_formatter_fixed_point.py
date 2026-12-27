# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import enforce_kwargs_spacing  # noqa: E402
from run_ruff_format import (  # noqa: E402
    CONFIG,
    JOBS_ENV,
    installed_ruff_version,
    pinned_ruff_version,
    version_mismatch,
)

_WINDOWS_COMMAND_LINE_LIMIT = 32767

# Budget by length, not file count, for the Windows cap (WinError 206).
_FORMAT_ARGV_BUDGET = 8000

_HOOK_ID = "ruff-format-with-kwargs"
_SELF_SKIPPED = Path(enforce_kwargs_spacing.__file__).resolve()
_TRACKED_GLOBS = ("*.py", "*.pyi")


def hook_exclude_pattern(config_text: str, hook_id: str) -> str | None:
    lines = config_text.splitlines()
    inside = False
    for line in lines:
        stripped = line.strip()
        if re.fullmatch(rf"-\s*id:\s*{re.escape(hook_id)}", stripped):
            inside = True
            continue
        if inside:
            if stripped.startswith("- id:") or stripped.startswith("- repo:"):
                break
            # A quoted regex may contain a `#`.
            quoted = re.fullmatch(r"exclude:\s*(['\"])(.*)\1\s*(?:#.*)?", stripped)
            if quoted:
                return quoted.group(2)
            bare = re.fullmatch(r"exclude:\s*(\S+)\s*(?:#.*)?", stripped)
            if bare:
                return bare.group(1)
    return None


def eligible_files(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", *_TRACKED_GLOBS],
        capture_output = True,
        text = True,
        check = True,
    )
    tracked = [name for name in out.stdout.split("\0") if name]
    pattern = hook_exclude_pattern(CONFIG.read_text(encoding = "utf-8"), _HOOK_ID)
    assert (
        pattern
    ), f"{CONFIG.name} no longer gives {_HOOK_ID} an exclude; the filter below is blind"
    excluded = re.compile(pattern)
    return [
        name
        for name in tracked
        if not excluded.search(name) and (root / name).resolve() != _SELF_SKIPPED
    ]


def _pinned_ruff_reason() -> str | None:
    pinned = pinned_ruff_version(CONFIG.read_text(encoding = "utf-8")) if CONFIG.exists() else None
    installed = installed_ruff_version()
    if installed is None:
        return "ruff is not installed here, and the formatter cannot run without it"
    if version_mismatch(pinned, installed):
        return f"the repo is formatted with ruff {pinned}, this environment has {installed}"
    return None


def guard_verdict(ruff_reason: str | None, in_ci: bool) -> str:
    """Fail, not skip, in CI so a moved ruff install step cannot go green."""
    if ruff_reason is None:
        return "run"
    return "fail" if in_ci else "skip"


def running_in_ci(environ: dict[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return bool(env.get("GITHUB_ACTIONS") or env.get("CI"))


_RUFF_REASON = _pinned_ruff_reason()
_VERDICT = guard_verdict(_RUFF_REASON, running_in_ci())


class TestTheExcludeComesFromTheConfig:
    def test_the_real_hook_still_names_an_exclude(self):
        pattern = hook_exclude_pattern(CONFIG.read_text(encoding = "utf-8"), _HOOK_ID)
        assert pattern, f"no exclude found for {_HOOK_ID}"
        re.compile(pattern)

    def test_it_reads_the_named_hook_and_not_a_neighbour(self):
        text = (
            "repos:\n"
            "  - repo: https://example.invalid/ruff\n"
            "    hooks:\n"
            "      - id: ruff\n"
            "        exclude: '\\.ipynb$'\n"
            "  - repo: local\n"
            "    hooks:\n"
            "      - id: ruff-format-with-kwargs\n"
            "        exclude: '^vendor/'\n"
            "      - id: something-else\n"
            "        exclude: '^other/'\n"
        )
        assert hook_exclude_pattern(text, "ruff-format-with-kwargs") == "^vendor/"
        assert hook_exclude_pattern(text, "ruff") == "\\.ipynb$"
        assert hook_exclude_pattern(text, "something-else") == "^other/"

    def test_a_hook_without_an_exclude_answers_none(self):
        text = "      - id: ruff-format-with-kwargs\n        entry: python x.py\n      - id: next\n"
        assert hook_exclude_pattern(text, "ruff-format-with-kwargs") is None

    def test_the_vendored_tree_and_the_generated_files_are_out(self):
        # Reformatting the vendored copy breaks its digest test.
        names = eligible_files(_ROOT)
        assert names
        assert not [n for n in names if n.startswith("studio/backend/vendor/")]
        assert not [n for n in names if n.endswith("chat_templates.py")]

    def test_the_spacing_pass_is_not_asked_to_rewrite_itself(self):
        names = eligible_files(_ROOT)
        assert _SELF_SKIPPED.is_file()
        assert not [n for n in names if (_ROOT / n).resolve() == _SELF_SKIPPED]
        assert "scripts/run_ruff_format.py" in names


class TestTheGuardCannotGoGreenHavingCheckedNothing:
    def test_a_usable_ruff_runs_the_check(self):
        assert guard_verdict(None, in_ci = False) == "run"
        assert guard_verdict(None, in_ci = True) == "run"

    def test_a_contributor_without_the_pin_is_only_skipped(self):
        assert guard_verdict("ruff is not installed here", in_ci = False) == "skip"

    def test_the_same_gap_in_ci_is_a_failure(self):
        assert guard_verdict("ruff is not installed here", in_ci = True) == "fail"
        assert guard_verdict("the repo is formatted with ruff 0.6.9", in_ci = True) == "fail"

    def test_ci_is_detected_from_either_variable(self):
        assert running_in_ci({"GITHUB_ACTIONS": "true"}) is True
        assert running_in_ci({"CI": "true"}) is True
        assert running_in_ci({}) is False
        assert running_in_ci({"CI": ""}) is False


def formatter_argvs(copies: list[str], head: list[str] | None = None) -> "list[list[str]]":
    head = head or [sys.executable, str(_ROOT / "scripts" / "run_ruff_format.py")]
    base = _command_line_length(head)
    argvs: list[list[str]] = []
    batch: list[str] = []
    used = base
    for path in copies:
        cost = _command_line_length([path])
        if batch and used + cost > _FORMAT_ARGV_BUDGET:
            argvs.append([*head, *batch])
            batch, used = [], base
        batch.append(path)
        used += cost
    if batch:
        argvs.append([*head, *batch])
    return argvs


def _command_line_length(argv: list[str]) -> int:
    return sum(len(arg) + 3 for arg in argv)


@pytest.mark.skipif(_VERDICT == "skip", reason = _RUFF_REASON or "")
def test_the_formatter_invocation_fits_in_a_windows_command_line():
    names = eligible_files(_ROOT)
    assert len(names) > 1000, f"only {len(names)} files matched; the file list has gone vacuous"

    # A hosted Windows runner's tmp_path: the smallest cap has the longest prefix.
    prefix = "C:\\Users\\RUNNER~1\\AppData\\Local\\Temp\\pytest-of-runner\\pytest-999\\test_0"
    copies = [prefix + "\\" + name for name in names]

    argvs = formatter_argvs(copies)
    assert [arg for argv in argvs for arg in argv[2:]] == copies, "batching lost or reordered files"

    worst = max(_command_line_length(argv) for argv in argvs)
    assert worst < _WINDOWS_COMMAND_LINE_LIMIT, (
        f"the widest of the {len(argvs)} formatter batches builds a {worst}-character command "
        f"line against Windows' {_WINDOWS_COMMAND_LINE_LIMIT}-character CreateProcess limit, so "
        f"this guard would die with WinError 206 on Windows before formatting anything. Lower "
        f"_FORMAT_ARGV_BUDGET (currently {_FORMAT_ARGV_BUDGET} over {len(names)} tracked files)."
    )
    unbatched = _command_line_length([sys.executable, "run_ruff_format.py", *copies])
    assert unbatched > _WINDOWS_COMMAND_LINE_LIMIT, (
        f"the whole tracked set now builds a {unbatched}-character command line, under the "
        f"{_WINDOWS_COMMAND_LINE_LIMIT} cap, so batching is no longer load-bearing and this "
        "test no longer proves anything. Delete both, or say why they stay."
    )


_HAS_PROC = os.path.isdir("/proc/self")

_OWN_GROUP = (
    {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    if os.name == "nt"
    else {"start_new_session": True}
)


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
            )
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if proc.poll() is None:
        proc.kill()
    proc.wait()


@contextlib.contextmanager
def _timeout_signal_held():
    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return
    held = []
    previous = signal.signal(signal.SIGALRM, lambda signum, frame: held.append(signum))
    try:
        yield
    finally:
        signal.signal(signal.SIGALRM, previous)
        if held:
            signal.raise_signal(signal.SIGALRM)


def _run_side_by_side(argvs: list[list[str]], log_dir: Path) -> list[tuple[int, str]]:
    """Uses the calling thread, not a pool, so a pytest-timeout raise reaches the kill loop."""
    log_dir.mkdir(parents = True, exist_ok = True)
    limit = max(1, min(len(argvs), os.cpu_count() or 1))
    env = {**os.environ, JOBS_ENV: "1"}
    results: list[tuple[int, str] | None] = [None] * len(argvs)
    running: dict[int, tuple[subprocess.Popen, Path]] = {}
    queued = list(enumerate(argvs))
    try:
        while queued or running:
            while queued and len(running) < limit:
                index, argv = queued.pop(0)
                log = log_dir / f"{index}.log"
                # SIGALRM is held so a timeout cannot land before the process is recorded.
                with _timeout_signal_held(), open(log, "wb") as sink:
                    running[index] = (
                        subprocess.Popen(
                            argv, stdout = sink, stderr = subprocess.STDOUT, env = env, **_OWN_GROUP
                        ),
                        log,
                    )
            for index, (proc, log) in list(running.items()):
                if proc.poll() is not None:
                    results[index] = (
                        proc.returncode,
                        log.read_text(encoding = "utf-8", errors = "replace"),
                    )
                    del running[index]
            if running:
                time.sleep(0.05)
    finally:
        for proc, _ in running.values():
            _kill_tree(proc)
    return [result for result in results if result is not None]


@pytest.mark.skipif(_VERDICT == "skip", reason = _RUFF_REASON or "")
def test_every_tracked_python_file_is_already_formatted(tmp_path):
    if _VERDICT == "fail":
        pytest.fail(
            f"this guard cannot run in CI: {_RUFF_REASON}.\n"
            "  The runner installs the pinned ruff in its own step (see the "
            "'Install the pinned ruff-unsloth (formatter fixed-point guard)' step in "
            ".github/workflows/studio-cross-tests-ci.yml).\n"
            "  Skipping here would report a green formatting guard that checked no files."
        )
    names = eligible_files(_ROOT)
    assert len(names) > 1000, f"only {len(names)} files matched; the file list has gone vacuous"

    # ruff finds line-length by walking up to pyproject.toml.
    shutil.copy2(_ROOT / "pyproject.toml", tmp_path / "pyproject.toml")

    originals: dict[str, bytes] = {}
    copies: list[str] = []
    for name in names:
        source = _ROOT / name
        target = tmp_path / name
        target.parent.mkdir(parents = True, exist_ok = True)
        originals[name] = source.read_bytes()
        target.write_bytes(originals[name])
        copies.append(str(target))

    for code, output in _run_side_by_side(formatter_argvs(copies), tmp_path / "formatter-logs"):
        assert code == 0, f"the formatter itself failed:\n{output}"

    drifted = [name for name in names if (tmp_path / name).read_bytes() != originals[name]]
    assert not drifted, (
        "these tracked files are not a fixed point of the ruff-format-with-kwargs hook, "
        "so pre-commit.ci will fail the next PR that edits them:\n"
        + "\n".join(f"  {name}" for name in drifted)
        + "\n  Fix: python scripts/run_ruff_format.py "
        + " ".join(drifted)
    )


def test_a_timeout_in_the_polling_loop_kills_the_running_formatters(tmp_path, monkeypatch):
    started = []
    real_popen = subprocess.Popen

    def popen(*args, **kwargs):
        started.append(real_popen(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(subprocess, "Popen", popen)
    pid_file = tmp_path / "grandchild.pid"
    wrapper = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        # Publish atomically so a reader never sees an empty pid file.
        f"open({str(pid_file)!r} + '.tmp', 'w').write(str(child.pid))\n"
        f"import os; os.replace({str(pid_file)!r} + '.tmp', {str(pid_file)!r})\n"
        "child.wait()\n"
    )

    def timeout(_seconds):
        deadline = real_monotonic() + 30
        while _read_pid(pid_file) is None and real_monotonic() < deadline:
            real_sleep(0.05)
        raise RuntimeError("stand-in for pytest-timeout")

    real_sleep, real_monotonic = time.sleep, time.monotonic
    monkeypatch.setattr(time, "sleep", timeout)
    with pytest.raises(RuntimeError, match = "stand-in"):
        _run_side_by_side([[sys.executable, "-c", wrapper]], tmp_path / "logs")
    assert started, "nothing was launched, so this proves nothing"
    assert all(proc.poll() is not None for proc in started), "a formatter outlived the timeout"
    grandchild = _read_pid(pid_file)
    assert grandchild is not None, "the batch never started its child"
    deadline = real_monotonic() + 30
    alive = _alive(grandchild)
    while alive and real_monotonic() < deadline:
        real_sleep(0.05)
        alive = _alive(grandchild)
    assert not alive, "the formatter's own child outlived the timeout"


@pytest.mark.skipif(not _HAS_PROC, reason = "reads Linux /proc")
def test_a_pid_reaped_between_the_two_probes_is_not_alive(monkeypatch):
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert not Path(f"/proc/{child.pid}").exists(), "the child was not reaped"
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    assert _alive(child.pid) is False


@pytest.mark.skipif(os.name == "nt", reason = "POSIX signal probe")
def test_without_proc_a_pid_the_signal_probe_finds_is_alive(monkeypatch):
    """Without /proc (macOS) a missing entry proves nothing."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    monkeypatch.setattr(sys.modules[__name__], "_HAS_PROC", False)
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    assert _alive(child.pid) is True


def _read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


def _alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output = True, text = True
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if not _HAS_PROC:
        return True
    # A killed orphan stays a zombie until reaped.
    try:
        with open(f"/proc/{pid}/stat", encoding = "utf-8") as stat:
            return stat.read().split(") ", 1)[1][0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False
    except OSError:
        return True


def test_side_by_side_results_come_back_in_order(tmp_path):
    argvs = [[sys.executable, "-c", f"import sys; print({i}); sys.exit({i % 2})"] for i in range(5)]
    results = _run_side_by_side(argvs, tmp_path)
    assert [code for code, _ in results] == [0, 1, 0, 1, 0]
    assert [output.strip() for _, output in results] == ["0", "1", "2", "3", "4"]


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason = "pytest-timeout raises no signal here")
def test_a_timeout_during_launch_still_kills_the_new_formatter(tmp_path, monkeypatch):
    started = []
    real_popen = subprocess.Popen

    def popen(*args, **kwargs):
        started.append(real_popen(*args, **kwargs))
        signal.raise_signal(signal.SIGALRM)
        return started[-1]

    def timeout(_signum, _frame):
        raise RuntimeError("stand-in for pytest-timeout")

    previous = signal.signal(signal.SIGALRM, timeout)
    monkeypatch.setattr(subprocess, "Popen", popen)
    try:
        with pytest.raises(RuntimeError, match = "stand-in"):
            _run_side_by_side(
                [[sys.executable, "-c", "import time; time.sleep(120)"]], tmp_path / "logs"
            )
    finally:
        signal.signal(signal.SIGALRM, previous)
    assert started, "nothing was launched, so this proves nothing"
    assert all(
        proc.poll() is not None for proc in started
    ), "the new formatter outlived the timeout"
