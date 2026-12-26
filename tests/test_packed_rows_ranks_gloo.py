# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Every rank packs or none does, whichever rank's packed-row check fails or finds a leak."""

import socket

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
dist = pytest.importorskip("torch.distributed")
if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip("needs gloo", allow_module_level = True)
packed_rows = pytest.importorskip("unsloth._packed_rows")


def _worker(rank, port, outcomes, listed, queue):
    dist.init_process_group(
        "gloo", init_method = f"tcp://127.0.0.1:{port}", rank = rank, world_size = len(outcomes)
    )
    try:

        def verdict(*args, **kwargs):
            if outcomes[rank] == "raises":
                raise RuntimeError("this rank cannot")
            return outcomes[rank]

        packed_rows._packed_rows_verdict = verdict
        packed_rows._measured_to_keep_rows_apart = lambda model: listed
        got, reason = packed_rows._checked_packed_rows(torch.nn.Linear(2, 2), None)
        queue.put((rank, got, reason, packed_rows._packed_rows_kept_apart(None, None)))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "outcomes, listed, want",
    [
        (("as_is", "as_is"), False, "as_is"),
        (("as_is", "raises"), False, "unchecked"),
        (("as_is", "raises"), True, None),
        (("raises", "mixes"), True, "mixes"),
    ],
)
def test_all_ranks_decide_the_same(outcomes, listed, want):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    methods = torch.multiprocessing.get_all_start_methods()
    context = torch.multiprocessing.get_context("fork" if "fork" in methods else "spawn")
    queue = context.Queue()
    ranks = [
        context.Process(target = _worker, args = (rank, port, outcomes, listed, queue))
        for rank in range(len(outcomes))
    ]
    for process in ranks:
        process.start()
    try:
        got = sorted(queue.get(timeout = 120) for _ in ranks)
    finally:
        for process in ranks:
            process.join(30)
            if process.is_alive():
                process.terminate()
    assert [verdict for _, verdict, _, _ in got] == [want] * len(outcomes)
    assert all((reason is None) is (want in ("as_is", None)) for _, _, reason, _ in got)
    assert [apart for *_, apart in got] == [want == "as_is"] * len(outcomes)
