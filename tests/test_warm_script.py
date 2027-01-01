# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import signal
import subprocess
import time

import pytest
from warm_script import WarmScripts

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason = "forks its runs")

SCRIPT = """
import os, sys, time
print("run", sys.argv[1], os.environ["MASTER_PORT"], os.getppid(), flush = True)
if sys.argv[1] == "sleep":
    time.sleep(600)
if sys.argv[1] == "raise":
    raise ValueError("planted")
sys.exit(int(sys.argv[1]))
"""


@pytest.fixture
def start(tmp_path):
    (tmp_path / "script.py").write_text(SCRIPT)
    made = []

    def start(
        what,
        imports = ("json",),
        warm = None,
        port = "1",
        per_run = (),
        **env,
    ):
        if warm is None:
            warm = WarmScripts(tmp_path, imports, per_run = per_run)
            made.append(warm)
        env = dict(os.environ, MASTER_PORT = port, **env)
        run = warm.start(tmp_path / "script.py", [what], env, tmp_path, tmp_path / f"{port}.log")
        return warm, run

    yield start
    for warm in made:
        warm.close()


def _log(run):
    with open(run.log) as f:
        return f.read()


def _running_log(run, timeout = 60):
    """The output of a run that is still going: another run can end before this one has printed."""
    end = time.monotonic() + timeout
    while not (os.path.exists(run.log) and _log(run).endswith("\n")):
        assert (
            run.poll() is None and time.monotonic() < end
        ), f"{run.log} holds no line, exit code {run.code}"
        time.sleep(0.02)
    return _log(run)


def test_exit_code_and_output_of_each_run(start):
    warm, first = start("0")
    assert first.wait(60) == 0
    _, second = start("3", warm = warm, port = "2")
    assert second.wait(60) == 3
    _, third = start("raise", warm = warm, port = "3")
    assert third.wait(60) == 1 and "ValueError: planted" in _log(third)
    ports, parents = zip(*(_log(run).split()[2:4] for run in (first, second, third)))
    assert ports == ("1", "2", "3") and len(set(parents)) == 1
    _, other = start("0", warm = warm, port = "4", RANK = "1")
    assert other.wait(60) == 0 and _log(other).split()[3] != parents[0]


def test_runs_that_overlap_share_the_process(start):
    warm, first = start("sleep", per_run = ("RANK",), RANK = "0")
    _, second = start("3", warm = warm, port = "2", RANK = "1")
    assert second.wait(60) == 3 and first.poll() is None
    printed = _running_log(first)
    first.kill()
    assert first.poll() == -signal.SIGKILL and len(warm.servers) == 1
    assert printed.split()[3] == _log(second).split()[3]


def test_a_killed_run_leaves_the_process_usable(start):
    warm, run = start("sleep")
    with pytest.raises(subprocess.TimeoutExpired):
        run.wait(3)
    run.kill()
    assert run.poll() == -signal.SIGKILL
    assert start("0", warm = warm)[1].wait(60) == 0


def test_a_process_killed_while_importing_is_replaced(start, tmp_path):
    (tmp_path / "slow_import.py").write_text(
        "import os, time\nif not os.path.exists('fast'):\n    time.sleep(600)\n"
    )
    path = os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")])
    warm, run = start("0", imports = ("slow_import",), PYTHONPATH = path)
    run.kill()
    assert run.poll() == -signal.SIGKILL
    (tmp_path / "fast").touch()
    assert start("0", warm = warm, PYTHONPATH = path)[1].wait(60) == 0


def test_a_failed_import_ends_the_run_with_its_traceback(start):
    _, run = start("0", imports = ("no_such_module_here",))
    assert run.wait(60) != 0
    assert "No module named 'no_such_module_here'" in _log(run)
    run.kill()


def test_at_most_that_many_processes_stay(start, tmp_path):
    warm, first = start("0", warm = None)
    warm.most = 2
    assert first.wait(60) == 0
    for rank in ("1", "2", "1", "3"):
        assert start("0", warm = warm, port = rank, RANK = rank)[1].wait(60) == 0
    assert len(warm.servers) == 2 and first.server.process.poll() == 0
    ranks = [dict(json.loads(key))["RANK"] for key in warm.servers]
    assert ranks == ["1", "3"]  # 2 was used longest ago
