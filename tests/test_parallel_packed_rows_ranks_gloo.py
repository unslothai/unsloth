# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from _rendezvous_port import free_port  # noqa: E402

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


def _run_ranks(worker, per_rank, listed):
    port = free_port()
    methods = torch.multiprocessing.get_all_start_methods()
    context = torch.multiprocessing.get_context("fork" if "fork" in methods else "spawn")
    queue = context.Queue()
    ranks = [
        context.Process(target = worker, args = (rank, port, per_rank, listed, queue))
        for rank in range(len(per_rank))
    ]
    for process in ranks:
        process.start()
    try:
        return sorted(queue.get(timeout = 120) for _ in ranks)
    finally:
        for process in ranks:
            process.join(30)
            if process.is_alive():
                process.terminate()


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
    got = _run_ranks(_worker, outcomes, listed)
    assert [verdict for _, verdict, _, _ in got] == [want] * len(outcomes)
    assert all((reason is None) is (want in ("as_is", None)) for _, _, reason, _ in got)
    assert [apart for *_, apart in got] == [want == "as_is"] * len(outcomes)


def _grpo_worker(rank, port, fails, listed, queue):
    from test_grpo_packing_leak_probe import FLAGS, HELPER, _namespace, _tiny, _trainer

    torch.set_num_threads(1)  # forked: the parent's threads are gone
    dist.init_process_group(
        "gloo", init_method = f"tcp://127.0.0.1:{port}", rank = rank, world_size = len(fails)
    )
    try:
        packed_rows._measured_to_keep_rows_apart = lambda model: listed
        model = _tiny("llama")
        if fails[rank]:
            model.forward = lambda **kwargs: 1 / 0
        _namespace()[HELPER](_trainer(), model)
        queue.put((rank, model.__dict__.get(FLAGS[1]) is not False))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "fails, listed, packs",
    [((False, False), False, True), ((False, True), False, False), ((False, True), True, True)],
)
def test_grpo_packs_on_all_ranks_or_on_none(fails, listed, packs):
    assert _run_ranks(_grpo_worker, fails, listed) == [(0, packs), (1, packs)]


def _rloo_worker(rank, port, images, listed, queue):
    from test_grpo_packing_leak_probe import FLAGS, _tiny, _trainer
    from unsloth.models._fused_rl_logprobs import rloo_fused_logps

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method = f"tcp://127.0.0.1:{port}", rank = rank, world_size = len(images)
    )
    try:
        packed_rows._measured_to_keep_rows_apart = lambda model: listed
        model = _tiny("llama")
        if not images[rank]:
            model.forward = lambda **kwargs: 1 / 0
        trainer = _trainer()
        trainer.temperature = 1.0
        ids = torch.arange(1, 17).view(2, 8)
        vision = {"pixel_values": torch.ones(2, 3), "num_images": [1, 1]} if images[rank] else {}
        traits = {"aux": False, "row_mask": False}
        try:
            with torch.no_grad():
                rloo_fused_logps(
                    trainer, traits, model, ids, torch.ones_like(ids), 4, 1, False, (), vision
                )
        except ZeroDivisionError:
            pass  # the text rank's scoring forward fails like its check did
        queue.put((rank, model.__dict__.get(FLAGS[1])))
    finally:
        dist.destroy_process_group()


def test_rloo_votes_on_a_rank_whose_batch_has_images():
    assert _run_ranks(_rloo_worker, (True, False), False) == [(0, False), (1, False)]
