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


def test_warm_ranks_keeps_failing_log_on_peer_timeout_and_shares_compile_dir(tmp_path, monkeypatch):
    from tests import _cp_tp_rl_runs as runs
    from tests._shared import warm_script

    started, fake_runs, servers = [], [], []

    class FakeRun:
        def __init__(self, log, outcome):
            self.log, self.outcome, self.killed = str(log), outcome, False
            fake_runs.append(self)

        def wait(self, timeout = None):
            if self.outcome == "timeout":
                raise subprocess.TimeoutExpired(self.log, timeout)
            return self.outcome

        def kill(self):
            self.killed = True

    class FakeWarm:
        def __init__(
            self,
            folder,
            imports,
            most = None,
            per_run = (),
        ):
            self.closed = False
            servers.append(self)

        def start(self, script, args, env, cwd, log):
            started.append((dict(env), str(log)))
            if len(started) == 1:
                log.write_text("Traceback: rank0 failed\n", encoding = "utf-8")
                return FakeRun(log, 1)
            return FakeRun(log, "timeout")

        def close(self):
            self.closed = True

    monkeypatch.setattr(warm_script, "WarmScripts", FakeWarm)
    with runs.warm_ranks(tmp_path / "warm", most = 2) as launch:
        code, log = launch(
            [], {"UNSLOTH_COMPILE_LOCATION": str(tmp_path / "other")}, tmp_path, 2, 12345
        )
    assert code == 1 and "Traceback: rank0 failed" in log
    assert all(r.killed for r in fake_runs) and servers[0].closed
    assert {e["UNSLOTH_COMPILE_LOCATION"] for e, _ in started} == {
        str(tmp_path / "warm" / "compiled")
    }
    layouts = [run.split("-", 1)[0] for _, run in runs.FULL_RUNS]
    switches = sum(a != b for a, b in zip(layouts, layouts[1:]))
    assert switches == 1, f"FULL_RUNS thrashes warm_ranks(most=2): {layouts}"


def test_reference_fixture_only_warms_when_module_sets_warm_ranks(tmp_path, monkeypatch):
    import contextlib
    import types
    from tests import _cp_tp_rl_runs as runs

    class Factory:
        def mktemp(self, name):
            p = tmp_path / name
            p.mkdir(parents = True, exist_ok = True)
            return p

    opened = []

    @contextlib.contextmanager
    def fake_warm(folder, most = None):
        opened.append((folder, most))
        yield "warm_launch"

    monkeypatch.setattr(runs, "warm_ranks", fake_warm)
    fn = getattr(runs.reference, "__wrapped__", runs.reference)
    cold_req = types.SimpleNamespace(module = types.SimpleNamespace())
    warm_req = types.SimpleNamespace(module = types.SimpleNamespace(WARM_RANKS = True))

    gen_cold = fn(cold_req, Factory())
    assert next(gen_cold).launch is None
    assert list(gen_cold) == [] and opened == []

    gen_warm = fn(warm_req, Factory())
    assert next(gen_warm).launch == "warm_launch"
    assert list(gen_warm) == [] and len(opened) == 1 and opened[0][1] == 2
