# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

from __future__ import annotations

import os
import sys

import pytest

pytest.importorskip("accelerate")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # spawned ranks inherit sys.path
import _ddp_frozen_sync_worker as worker  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost")

CASES = [
    ("peft", True, {}),
    ("peft_sync_frozen", True, {"UNSLOTH_DDP_SYNC_FROZEN": "1"}),
    ("full", False, {}),
    ("graph_split", True, {"UNSLOTH_DDP_GRAPH_SPLIT": "1"}),
]


@pytest.fixture(scope = "module")
def ranks():
    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = free_port()
    procs = [
        ctx.Process(target = worker.run_rank, args = (rank, port, queue, CASES)) for rank in range(2)
    ]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout = 600) for _ in procs)
    for p in procs:
        p.join(60)
    for rank, out in results.items():
        assert "error" not in out, out["error"]
    return results


def test_lora_frozen_weights_are_not_broadcast(ranks):
    assert ranks[1]["peft"]["frozen"] == 1.0
    assert ranks[1]["peft"]["trainable"] == ranks[0]["peft"]["trainable"] == 0.0
    assert ranks[0]["peft"]["grad"] == ranks[1]["peft"]["grad"]


def test_kill_switch_and_full_finetuning_keep_the_broadcast(ranks):
    for case in ("peft_sync_frozen", "full"):
        assert ranks[1][case]["frozen"] == 0.0
        assert ranks[1][case]["trainable"] == 0.0


def test_dynamo_does_not_split_graphs_at_ddp_buckets(ranks):
    for rank in (0, 1):
        assert ranks[rank]["peft"]["optimize_ddp"] is False
        assert ranks[rank]["full"]["optimize_ddp"] is False
        assert ranks[rank]["graph_split"]["optimize_ddp"] is True


def test_new_trainer_reduces_a_reactivated_adapter(monkeypatch):
    from types import SimpleNamespace

    import torch

    peft = pytest.importorskip("peft")
    monkeypatch.delenv("UNSLOTH_DDP_SYNC_FROZEN", raising = False)
    defaults = worker.load_defaults()
    config = peft.LoraConfig(r = 2, target_modules = ["1"])
    model = peft.get_peft_model(worker.build(0, False), config)
    model.add_adapter("other", config)
    # A pre-existing exclusion is not ours, even if its parameter becomes trainable.
    keep = "base_model.model.0.weight"
    model._ddp_params_and_buffers_to_ignore = [keep]
    accelerator = SimpleNamespace(ddp_handler = None)
    monkeypatch.setattr(torch._dynamo.config, "optimize_ddp", False)
    for adapter in ("default", "other", "default"):
        model.set_adapter(adapter)
        model.get_parameter(keep).requires_grad_(adapter == "other")
        defaults._prepare_ddp_handler(accelerator, model)
        ignored = set(model._ddp_params_and_buffers_to_ignore)
        assert keep in ignored
        for name, p in model.named_parameters():
            if ".lora_" in name:
                assert (name in ignored) == (not p.requires_grad)
                if p.requires_grad:
                    assert not getattr(p, "_ddp_ignored", False)
