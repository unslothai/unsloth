# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import atexit
import multiprocessing
import os
import subprocess
import sys

import pytest
import torch.multiprocessing as mp

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "POSIX spawn")

_KEEP = []


class _AbortsAtShutdown:
    def __del__(self, abort = os.abort):
        abort()


def _rank(rank, out, folder, fail):
    _KEEP.append(_AbortsAtShutdown())
    atexit.register(lambda: open(os.path.join(folder, str(rank)), "w").close())
    out.put(rank)
    if fail:
        raise ValueError("a real failure")


def test_a_finished_rank_does_not_fail_at_shutdown(tmp_path):
    out = mp.get_context("spawn").Queue()
    mp.start_processes(_rank, args = (out, str(tmp_path), False), nprocs = 2, start_method = "spawn")
    assert sorted(out.get(timeout = 30) for _ in range(2)) == [0, 1]
    assert sorted(os.listdir(tmp_path)) == ["0", "1"]


def test_a_rank_the_zygote_spawns_does_not_fail_at_shutdown():
    test = f"{__file__}::test_a_finished_rank_does_not_fail_at_shutdown"
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test],
        env = {**os.environ, "UNSLOTH_TEST_RANK_ZYGOTE": "1"},
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert done.returncode == 0, done.stdout[-3000:]


def test_a_failing_rank_still_reports_its_error(tmp_path):
    out = mp.get_context("spawn").Queue()
    with pytest.raises(mp.ProcessRaisedException, match = "a real failure"):
        mp.start_processes(_rank, args = (out, str(tmp_path), True), nprocs = 1, start_method = "spawn")


def _leave(code):
    sys.exit(code)


@pytest.mark.parametrize("code", [0, 3])
def test_exit_codes_are_kept(code):
    process = multiprocessing.get_context("spawn").Process(target = _leave, args = (code,))
    process.start()
    process.join(60)
    assert process.exitcode == code


_BY_COMMAND = """
import atexit, os, sys, threading
class Aborts:
    def __del__(self, abort = os.abort):
        abort()
kept = Aborts()
atexit.register(lambda: print("atexit"))
threading.Timer(0.2, lambda: print("thread")).start()
print(__name__, sys.argv[1:], sys.path[0], "__file__" in globals())
if sys.argv[1] == "raise":
    raise ValueError("a real failure")
sys.exit({"none": None, "three": 3, "text": "a message"}[sys.argv[1]])
"""


@pytest.mark.parametrize("as_file", [False, True])
@pytest.mark.parametrize(
    "end, code, error",
    [("none", 0, ""), ("three", 3, ""), ("text", 1, "a message"), ("raise", 1, "a real failure")],
)
def test_a_rank_started_by_command_leaves_like_python_without_the_abort(
    tmp_path, as_file, end, code, error
):
    from spawned_exit import rank_command

    script = tmp_path / "rank.py"
    script.write_text(_BY_COMMAND)
    args = ([str(script)] if as_file else ["-c", _BY_COMMAND]) + [end]
    run = lambda command: subprocess.run(command, capture_output = True, text = True, timeout = 60)
    done, plain = run(rank_command(*args)), run([sys.executable, *args])
    assert plain.returncode < 0, "this rank does not abort at shutdown, so the test shows nothing"
    assert done.returncode == code and error in done.stderr, (done.returncode, done.stderr)
    folder = str(tmp_path) if as_file else ""
    said = f"__main__ {[end]} {folder} {as_file}"
    assert done.stdout.splitlines() == [said, "thread", "atexit"] == plain.stdout.splitlines()
