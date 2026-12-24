# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A spawned test process ends cleanly although something in it aborts during Python's shutdown, as a gloo thread of
torch.distributed does now and then; its results, atexit handlers, errors and exit codes arrive as before."""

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
