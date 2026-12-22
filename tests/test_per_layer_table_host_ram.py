# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The default load of a Gemma 3n / 4 E model keeps its per-layer embedding table in host RAM when the model would not
fit the GPU otherwise, and changes nothing for other models, larger cards or a placement the caller chose."""

import types

import pytest
import torch

from unsloth.models import loader_utils as lu

GIB = 1 << 30


def _config(**text):
    return types.SimpleNamespace(text_config = types.SimpleNamespace(**text))


E4B = _config(
    vocab_size_per_layer_input = 262144, hidden_size_per_layer_input = 256, num_hidden_layers = 42
)


@pytest.fixture
def card(monkeypatch):
    from unsloth.models import _utils
    from unsloth_zoo import block_swap

    state = {"free": 7 * GIB, "count": 1}
    monkeypatch.delenv("UNSLOTH_HOST_TABLES", raising = False)
    monkeypatch.setattr(lu, "DEVICE_TYPE_TORCH", "cuda")
    monkeypatch.setattr(lu, "is_distributed", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: state["count"])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(_utils, "usable_cuda_bytes", lambda device: state["free"])
    monkeypatch.setattr(block_swap, "tables_load_straight_to_host", lambda: True, raising = False)
    return state


def _asks(
    config = E4B,
    device_map = lu.DEFAULT_DEVICE_MAP,
    offload = lu.OFFLOAD_EMBEDDING_AUTO,
):
    return lu.load_may_need_host_tables(config, torch.bfloat16, device_map, offload)


def test_table_size():
    assert lu.per_layer_table_bytes(E4B, torch.bfloat16) == 262144 * 256 * 42 * 2
    assert lu.per_layer_table_bytes(E4B, torch.float32) == 262144 * 256 * 42 * 4
    assert lu.per_layer_table_bytes(_config(vocab_size = 9, num_hidden_layers = 2)) == 0


def test_small_card_asks_for_a_plan(card):
    assert _asks()


def test_nothing_changes_elsewhere(card, monkeypatch):
    assert not _asks(config = _config(vocab_size = 262144, num_hidden_layers = 42))
    assert not _asks(device_map = "sequential")
    assert not _asks(device_map = {"": 0})
    assert not _asks(offload = False)
    card["count"] = 2
    assert not _asks()
    card.update(count = 1, free = 23 * GIB)
    assert not _asks()
    card["free"] = 7 * GIB
    monkeypatch.setenv("UNSLOTH_HOST_TABLES", "0")
    assert not _asks()


def _planner(room):
    """plan_block_swap for 5 GiB of weights beside a 5.25 GiB table on a card with `room` GiB, reserve 1.5 GiB."""

    def plan(
        name,
        max_memory,
        seq_len,
        offload_embedding = False,
        reserve_bytes = 1.5 * GIB,
        **options,
    ):
        for tables in (False, True)[: 1 + offload_embedding]:
            if (5 + (0 if tables else 5.25)) * GIB + reserve_bytes <= max_memory[0]:
                return types.SimpleNamespace(layers = 0, offload_embedding = tables)
        if max_memory[0] < 2 * GIB:
            raise RuntimeError("infeasible")
        return types.SimpleNamespace(layers = 9, offload_embedding = True)

    return lu._plan_host_tables(plan, "m", {0: room * GIB}, 1024, {"offload_embedding": True})


@pytest.mark.parametrize(
    "room, wanted, warned",
    [
        (24, False, False),
        (12, False, False),
        (7, True, False),
        (6, True, True),
        (4, False, False),
        (1, False, False),
    ],
)
def test_tables_move_only_when_that_makes_the_model_fit(capsys, room, wanted, warned):
    assert _planner(room) is wanted
    assert ('offload_layers = "auto"' in capsys.readouterr().out) is warned
