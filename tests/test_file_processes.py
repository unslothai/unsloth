# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""tests/_shared/file_processes.py: one process per test file, forked after the conftest ran."""

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

RUNNER = Path(__file__).with_name("_shared") / "file_processes.py"
SHARE = Path(__file__).with_name("_shared") / "xdist_cpu_share.py"
pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason = "needs os.fork")


@pytest.fixture
def repo(tmp_path):
    """A small tests/ with its own copy of the runner, whose conftest counts how often it really loads."""
    root = tmp_path / "repo"
    (root / "tests/_shared").mkdir(parents = True)
    for path in (RUNNER, SHARE):
        (root / "tests/_shared" / path.name).write_bytes(path.read_bytes())
    (root / "heavy.py").write_text("open('loads', 'a').write('x')\nseen = []\n", encoding = "utf-8")
    (root / "tests/conftest.py").write_text(
        "import sys\nsys.path.insert(0, '.')\nimport heavy\n", encoding = "utf-8"
    )
    return root


def _run(
    root,
    files: dict,
    *args,
    workers = 2,
    **kwargs,
):
    for name, text in files.items():
        (root / "tests" / name).write_text(text, encoding = "utf-8")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTEST", "OMP_", "MKL_", "OPENBLAS_", "UNSLOTH_TEST"))
    }
    cmd = [
        sys.executable,
        "tests/_shared/file_processes.py",
        "-n",
        str(workers),
        *(f"tests/{n}" for n in files),
        "--",
    ]
    return subprocess.run(
        [*cmd, "-q", "-p", "no:cacheprovider", *args],
        cwd = root,
        env = env,
        capture_output = True,
        text = True,
        timeout = 240,
        **kwargs,
    )


def test_files_share_the_imports_but_nothing_a_test_did(repo):
    leaks = "import heavy, os\ndef test_it():\n    assert not heavy.seen and 'LEAK' not in os.environ\n    heavy.seen.append(1); os.environ['LEAK'] = '1'\n"
    run = _run(repo, {f"test_{i}.py": leaks for i in range(5)})
    assert run.returncode == 0, run.stdout + run.stderr
    assert "5 of 5 files passed" in run.stdout
    assert (repo / "loads").read_text(encoding = "utf-8") == "xx"  # once per slot


def test_a_failure_a_crash_and_an_import_error_each_fail_the_run_and_are_named(repo):
    files = {
        "test_ok.py": "def test_ok(): pass\n",
        "test_bad.py": "def test_bad():\n    print('the reason')\n    assert 0\n",
        "test_crash.py": "import os\ndef test_crash(): os.abort()\n",
        "test_import.py": "import no_such_module\n",
        "test_none.py": "",
    }
    run = _run(repo, files)
    assert run.returncode == 1 and "2 of 5 files passed" in run.stdout, run.stdout + run.stderr
    summary = run.stdout.rpartition("files passed")[2]
    for name in ("tests/test_bad.py::test_bad", "tests/test_crash.py", "tests/test_import.py"):
        assert name in summary
    assert "the reason" in run.stdout and "signal 6" in run.stdout


def test_a_file_looks_like_an_xdist_worker(repo):
    text = (
        "import os\ndef test_it():\n    print('W', *(os.environ[k] for k in ('PYTEST_XDIST_WORKER', 'PYTEST_XDIST_WORKER_COUNT')))\n"
        "    assert 'OMP_NUM_THREADS' not in os.environ  # the real conftest sets it again\n"
    )
    run = _run(repo, {f"test_{i}.py": text for i in range(4)}, "-s", "-rP", workers = 2)
    assert run.returncode == 0, run.stdout + run.stderr


def test_what_a_file_leaves_running_ends_with_it(repo):
    text = "import subprocess, sys\ndef test_it():\n    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n    open('pid', 'w').write(str(p.pid))\n"
    assert _run(repo, {"test_a.py": text}).returncode == 0
    pid = int((repo / "pid").read_text(encoding = "utf-8"))
    for _ in range(50):
        try:
            state = (
                Path(f"/proc/{pid}/stat").read_text(encoding = "utf-8").rpartition(")")[2].split()[0]
            )
        except OSError:
            return
        if state == "Z":
            return
        time.sleep(0.1)
    pytest.fail(f"{pid} still runs ({state})")


def test_the_time_limit_names_the_file_that_was_running(repo):
    (repo / "tests/test_slow.py").write_text(
        "import time\ndef test_slow(): time.sleep(600)\n", encoding = "utf-8"
    )
    cmd = [
        "timeout",
        "--signal=INT",
        "--kill-after=30",
        "8",
        sys.executable,
        "tests/_shared/file_processes.py",
        "-n",
        "1",
        "tests/test_slow.py",
        "tests/test_after.py",
        "--",
        "-q",
    ]
    run = subprocess.run(cmd, cwd = repo, capture_output = True, text = True, timeout = 120)
    assert run.returncode == 124
    assert (
        re.search(r"stopped after \d+ s: tests/test_slow.py", run.stdout)
        and "never started: ['tests/test_after.py']" in run.stdout
    )


def test_a_second_interrupt_does_not_end_the_report(repo):
    (repo / "tests/test_slow.py").write_text(
        "import time\ndef test_slow(): time.sleep(600)\n", encoding = "utf-8"
    )
    cmd = [sys.executable, "tests/_shared/file_processes.py", "-n", "1"]
    run = subprocess.Popen(
        [*cmd, "tests/test_slow.py", "tests/test_after.py", "--", "-q"],
        cwd = repo,
        stdout = subprocess.PIPE,
        text = True,
        start_new_session = True,
    )
    try:
        assert "ready" in run.stdout.readline()
        time.sleep(1)  # the slow file starts
        for _ in range(50):
            run.send_signal(signal.SIGINT)
            time.sleep(0.002)
        out, _ = run.communicate(timeout = 60)
    finally:
        try:
            os.killpg(run.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    assert run.returncode == 2 and "never started: ['tests/test_after.py']" in out


def test_a_broken_conftest_fails_the_run(repo):
    (repo / "tests/conftest.py").write_text("raise RuntimeError('no torch')\n", encoding = "utf-8")
    run = _run(repo, {"test_a.py": "def test_a(): pass\n"})
    assert (
        run.returncode == 1
        and "no torch" in run.stdout
        and "tests/test_a.py - it never ran to its end" in run.stdout
    )


def test_a_folder_with_its_own_conftest_and_modules_loaded_before_the_first_fork(repo):
    (repo / "tests/part").mkdir()
    (repo / "tests/part/conftest.py").write_text("import heavy\n", encoding = "utf-8")
    (repo / "light.py").write_text("open('light', 'a').write('x')\n", encoding = "utf-8")
    files = ["part/test_a.py", "part/test_b.py", "part/test_c.py"]
    for name in files:
        (repo / "tests" / name).write_text("def test_it():\n    import light\n", encoding = "utf-8")
    options = ["--conftest", "tests/part/conftest.py", "--import", "light"]
    run = subprocess.run(
        [sys.executable, "tests/_shared/file_processes.py", "-n", "1", *options]
        + [f"tests/{name}" for name in files]
        + ["--", "-q", "-p", "no:cacheprovider"],
        cwd = repo, env = {**os.environ, "PYTHONPATH": str(repo)}, capture_output = True, text = True, timeout = 240,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout + run.stderr
    assert (repo / "light").read_text(encoding = "utf-8") == "x"
