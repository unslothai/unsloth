# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""tests/conftest.py re-sets the worker's torch thread count after every test.

torch.set_num_threads on any thread (CpuStepEngine's worker sets its own) also stores ATen's process-wide count,
which every new thread and every Inductor CPU kernel's first call inherit. A flex_attention kernel compiled at the
worker's share and then run wider overran its per-thread scratch and aborted the worker (gemma3 flex tests after
tests/test_cpu_optimizer_step_ga_stage_cap.py). The two tests run in order on one worker: the first leaks a wider
count from a side thread, the second checks a fresh thread no longer inherits it."""

import threading

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.xdist_group("torch_threads_reset_between_tests"),
    pytest.mark.skipif(
        "parallel backend: OpenMP" not in torch.__config__.parallel_info(),
        reason = "per-thread counts and the conftest reset apply to the OpenMP backend only",
    ),
]

_SEEN = {}


def _fresh_thread_count():
    out = []
    worker = threading.Thread(target = lambda: out.append(torch.get_num_threads()))
    worker.start()
    worker.join()
    return out[0]


def test_1_a_side_thread_widens_the_process_count():
    main = torch.get_num_threads()
    _SEEN["main"] = main
    worker = threading.Thread(target = lambda: torch.set_num_threads(main + 2))
    worker.start()
    worker.join()
    # The main thread does not see it, but a thread started now does: this is the leak.
    assert torch.get_num_threads() == main
    assert _fresh_thread_count() == main + 2


def test_2_the_next_test_starts_from_the_worker_share():
    if "main" not in _SEEN:
        pytest.skip(
            reason = "needs test_1 to run first on this worker (selected alone or split by xdist)"
        )
    assert torch.get_num_threads() == _SEEN["main"]
    assert _fresh_thread_count() == _SEEN["main"]
