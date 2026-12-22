# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The default load of a Gemma 3n / 4 E model keeps its per-layer embedding table in host RAM when the model would not
fit the GPU otherwise, and changes nothing for other models, larger cards or a placement the caller chose."""

import types

import pytest
import torch

from unsloth.models import loader_utils as lu
from unsloth_zoo.device_map_planner import DeviceMapInfeasible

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
    # What FastModel / FastLanguageModel / FastVisionModel hand to the load when the caller chose nothing.
    assert _asks(device_map = lu.requested_device_map(lu.DEFAULT_DEVICE_MAP))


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


def test_a_planner_that_cannot_size_the_model_says_nothing(capsys):
    def plan(*args, **options):
        raise ImportError("TimmWrapperModel requires the timm library")

    assert lu._plan_host_tables(plan, "m", {0: GIB}, 1024, {}) is False
    assert not capsys.readouterr().out


def _planner(room):
    """plan_block_swap for 5 GiB of weights beside a 5.25 GiB table on a card with `room` GiB, reserve 1.5 GiB. Like
    the real one it plans with 90% of the free memory for a bitsandbytes load."""

    def plan(
        name,
        max_memory,
        seq_len,
        offload_embedding = False,
        reserve_bytes = 1.5 * GIB,
        **options,
    ):
        for tables in (False, True)[: 1 + offload_embedding]:
            if (5 + (0 if tables else 5.25)) * GIB + reserve_bytes <= 0.9 * max_memory[0]:
                return types.SimpleNamespace(layers = 0, offload_embedding = tables)
        if max_memory[0] < 2 * GIB:
            raise DeviceMapInfeasible("infeasible")
        return types.SimpleNamespace(layers = 9, offload_embedding = True)

    return lu._plan_host_tables(plan, "m", {0: room * GIB}, 1024, {"offload_embedding": True})


@pytest.mark.parametrize(
    "room, wanted, said",
    [
        (24, False, None),
        (12, False, None),
        # The weights fit, a step does not: main loads it and moves the table afterwards.
        (11.5, False, None),
        (11, True, None),
        (7.5, True, None),
        (6, True, 'offload_layers = "auto"'),
        (4, False, 'offload_layers = "auto"'),
        (1, False, "smaller model"),
    ],
)
def test_tables_move_only_when_that_makes_the_model_fit(capsys, room, wanted, said):
    assert _planner(room) is wanted
    out = capsys.readouterr().out
    assert (said in out) if said else not out


@pytest.mark.parametrize("needed", [True, None])
def test_the_load_says_that_the_table_stays_in_ram(capsys, monkeypatch, needed):
    monkeypatch.setattr(lu, "resolve_auto_block_swap", lambda *a, **k: (0, None, needed))
    assert lu.load_needs_host_tables(None, "m") is needed
    assert ("UNSLOTH_HOST_TABLES=0" in capsys.readouterr().out) is bool(needed)


class _Decoder(torch.nn.Module):
    def __init__(self, dtype = torch.float16):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(8, 4, dtype = dtype)
        self.embed_tokens_per_layer = torch.nn.Embedding(8, 6, dtype = torch.bfloat16)
        self.lm_head = torch.nn.Linear(4, 8, bias = False, dtype = dtype)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


def _hooked(dtype = torch.float16):
    from unsloth.models import vision

    model = _Decoder(dtype)
    table = model.embed_tokens_per_layer
    vision._keep_mapped_dtype(table)
    vision._install_offload_embedding_hooks(table, model.lm_head, torch.device("cpu"))
    return model, table


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_the_table_keeps_its_dtype_and_its_rows_follow_the_model(dtype):
    model, table = _hooked(dtype)
    ids = torch.tensor([[1, 5, 1]])
    assert table._pre_set_compute_dtype is torch.bfloat16
    rows = table(ids)
    assert rows.dtype is dtype and table.weight.dtype is torch.bfloat16
    assert torch.equal(rows, table.weight[ids].to(dtype))


@pytest.mark.parametrize(
    "asked",
    [
        dict(modules_to_save = ["embed_tokens_per_layer"], target_modules = ["q_proj"]),
        dict(modules_to_save = None, target_modules = ["q_proj", "embed_tokens_per_layer"]),
        dict(modules_to_save = None, target_modules = r"(.*\.)?(q_proj|embed_tokens_per_layer)"),
        dict(
            modules_to_save = None,
            target_modules = "all-linear",
            trainable_token_indices = {"embed_tokens_per_layer": [1]},
        ),
    ],
)
def test_training_a_table_in_host_ram_is_refused(asked):
    from unsloth.models import vision

    model, _ = _hooked()
    with pytest.raises(ValueError, match = "kept in host RAM"):
        vision.refuse_training_host_tables(model, **asked)
    vision.refuse_training_host_tables(model, ["embed_tokens", "lm_head"], ["q_proj"])
    vision.refuse_training_host_tables(model, None, r"(.*\.)?(q_proj|embed_tokens)")
    vision.refuse_training_host_tables(_Decoder(), **asked)
