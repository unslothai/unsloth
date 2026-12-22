# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""At the end of trainer.train() the 16-bit weights of an int8 LoRA base return to the GPU. When they do not fit beside
the block CUDA graphs, the graphs' pool goes and the weights come back, instead of an error after the last step."""

import types

import pytest
import torch

from unsloth.models import _block_compile as bc
from unsloth.models import float8_training as f8t


@pytest.fixture
def model(monkeypatch):
    layers = [torch.nn.Linear(2, 2) for _ in range(3)]
    out = torch.nn.Sequential(*layers)
    out.__dict__["_unsloth_fp8_lora_bases"] = tuple(layers)
    out.log, out.room = [], 1

    def detach(
        module,
        park = False,
        codes_to = "host",
    ):
        if module in out.log:
            raise AssertionError("restored twice")
        if len(out.log) >= out.room:
            raise torch.cuda.OutOfMemoryError("no room")
        out.log.append(module)

    monkeypatch.setattr(f8t, "_fp8_lora_owner", lambda m: m)
    monkeypatch.setattr(
        f8t, "_load_fp8_lora_kernels", lambda: types.SimpleNamespace(detach_fp8_lora_base = detach)
    )
    return out


def test_restore_frees_the_graph_pool_and_goes_on(model, monkeypatch):
    freed = []

    def free():
        freed.append(len(model.log))
        model.room = 9

    monkeypatch.setattr(f8t, "_free_training_only_gpu_memory", free, raising = False)
    f8t.restore_fp8_lora_for_inference(model)
    assert model.log == list(model) and freed == [1]
    assert model.__dict__["_unsloth_fp8_lora_bases"] == ()


def test_restore_that_fits_frees_nothing(model, monkeypatch):
    model.room = 9
    monkeypatch.setattr(
        f8t, "_free_training_only_gpu_memory", lambda: pytest.fail("nothing to free"), raising = False
    )
    f8t.restore_fp8_lora_for_inference(model)
    assert model.log == list(model)


def test_restore_still_raises_when_freeing_does_not_help(model, monkeypatch):
    monkeypatch.setattr(f8t, "_free_training_only_gpu_memory", lambda: None, raising = False)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        f8t.restore_fp8_lora_for_inference(model)
    # Every layer still has its state: a second for_inference can finish the job.
    assert len(model.__dict__["_unsloth_fp8_lora_bases"]) == 3


def test_free_graph_pool_only_with_a_pool(monkeypatch):
    state = {**bc._CUDAGRAPH_STATE, "off": None, "release": None, "managers": {}, "notes": set()}
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", state)
    monkeypatch.setattr(bc, "_release_graph_pool", lambda: state.update(release = "done"))
    assert bc.free_graph_pool("test") is False and state["off"] is None
    state["managers"] = {0: object()}
    assert bc.free_graph_pool("test") is True and state["off"] == "memory"
    # A second call has nothing left to free.
    assert bc.free_graph_pool("test") is False
