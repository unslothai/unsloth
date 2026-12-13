# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""AsyncGRPO / AsyncDistillation merged weight sync with offloaded layers. TRL builds its manifest from, and
streams, the model's parameters; BlockSwap leaves zero-size placeholders on evicted layers between forwards,
so a dense model's sync sent vLLM empty weights. Only the packed GGUF case used to be refused."""

import types

import pytest
import torch
from torch import nn

import unsloth.models.rl as rl


def _trainer(lora_sync = False, fsdp = False):
    return types.SimpleNamespace(
        _lora_sync = lora_sync,
        accelerator = types.SimpleNamespace(state = None, device = None),
        is_fsdp_enabled = fsdp,
    )


def _block_swapped():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    # What an evicted BlockSwap layer looks like between forwards.
    model[1].weight.data = torch.empty(0)
    model[1]._unsloth_block_swap = object()
    return model


def test_imports_this_tree():
    import os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(rl.__file__).startswith(here), rl.__file__


@pytest.mark.parametrize("name", ["AsyncGRPOTrainer", "AsyncDistillationTrainer"])
def test_dense_block_swapped_merged_sync_is_refused(name):
    with pytest.raises(RuntimeError, match = "block-swapped decoder layers"):
        rl._async_grpo_gguf_merged_sync(_trainer(), _block_swapped(), name)


def test_dense_meta_offloaded_merged_sync_is_refused():
    model = nn.Sequential(nn.Linear(4, 4, device = "meta"))
    with pytest.raises(RuntimeError, match = "merged weights"):
        rl._async_grpo_gguf_merged_sync(_trainer(), model)


def test_dense_fsdp_meta_rank_is_left_to_trl():
    # FSDP cpu_ram_efficient_loading: non-rank-0 weights stay meta until prepare() syncs them from rank 0.
    trainer = _trainer(fsdp = True)
    rl._async_grpo_gguf_merged_sync(trainer, nn.Sequential(nn.Linear(4, 4, device = "meta")))
    assert not hasattr(trainer, "_streaming_iter")


def test_dense_fsdp_block_swapped_is_still_refused():
    with pytest.raises(RuntimeError, match = "block-swapped decoder layers"):
        rl._async_grpo_gguf_merged_sync(_trainer(fsdp = True), _block_swapped())


def test_dense_resident_merged_sync_is_left_to_trl():
    trainer = _trainer()
    rl._async_grpo_gguf_merged_sync(trainer, nn.Sequential(nn.Linear(4, 4)))
    assert not hasattr(trainer, "_streaming_iter")


def test_adapter_sync_with_block_swap_is_left_alone():
    trainer = _trainer(lora_sync = True)
    rl._async_grpo_gguf_merged_sync(trainer, _block_swapped())
    assert not hasattr(trainer, "_streaming_iter")
