# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An int8 LoRA base that does not fit whole goes on as many decoder layers as fit; the rest stay 4-bit."""

import types

import pytest
import torch

from unsloth.kernels import int8_lora
from unsloth.models import float8_training as f8t

from tests.test_int8_lora_nf4_auto import GIB, _Lora, _nf4_linear

LAYERS = 10
GROW = 0.1  # GiB per base


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up, self.down = _Lora(_nf4_linear()), _Lora(_nf4_linear())


@pytest.fixture
def card(monkeypatch):
    """10 layers of 2 bases, 2 GiB to grow in all; a step needs 1 GiB for its first batch, 1.5 for the longest."""
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([_Layer() for _ in range(LAYERS)])
    model.config = types.SimpleNamespace(hidden_size = 4096, model_type = "llama")
    model._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
    model._unsloth_int8_lora_auto = True
    model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    state = types.SimpleNamespace(model = model, free = 3.2 * GIB, total = 8 * GIB, enabled = 0)
    monkeypatch.delenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", raising = False)
    monkeypatch.delenv("UNSLOTH_INT8_LORA_PART", raising = False)
    monkeypatch.setattr(int8_lora, "nf4_eligible_base", lambda module: None)
    monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda index: state.free)
    monkeypatch.setattr(f8t, "_multiprocessor_count", lambda device: 40)
    monkeypatch.setattr(
        f8t, "_nf4_int8_growth", lambda bases: (int(GROW * GIB) * len(bases), 0.1 * GIB)
    )
    monkeypatch.setattr(
        f8t,
        "_int8_revert_reserve_bytes",
        lambda model, inputs: 1.5 * GIB if inputs["input_ids"].numel() > 2048 else GIB,
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: types.SimpleNamespace(total_memory = state.total),
    )

    def enable(
        model,
        recipe = None,
        allow_cpu = False,
    ):
        part = model.__dict__.get("_unsloth_int8_lora_nf4_part")
        bases = [m.base_layer for m in model.modules() if hasattr(m, "lora_A")]
        state.enabled = sum(part is None or id(b) in part for b in bases)
        return ["x"] * state.enabled

    monkeypatch.setattr(f8t, "enable_fp8_lora", enable)
    return state


def _settle(
    state,
    seq_len = 2048,
    dataset = None,
    steps = 0,
):
    trainer = types.SimpleNamespace(
        model = state.model,
        train_dataset = dataset,
        state = types.SimpleNamespace(max_steps = steps),
        args = types.SimpleNamespace(per_device_train_batch_size = 2, max_length = seq_len),
    )
    f8t.note_longest_int8_batch(trainer)
    inputs = {"input_ids": torch.zeros(2, 1024, dtype = torch.long)}
    return f8t.settle_int8_lora_auto(state.model, inputs)


def test_as_many_whole_layers_as_fit(card, capsys):
    assert _settle(card) == f8t.INT8_LORA_NF4_ON
    # 3.2 free - 0.5 margin - 1.5 for the longest batch = 1.2 GiB = 6 layers of 0.2.
    assert card.enabled == 12
    part = card.model.__dict__["_unsloth_int8_lora_nf4_part"]
    for i, layer in enumerate(card.model.layers):
        assert {id(layer.up.base_layer) in part, id(layer.down.base_layer) in part} == {i < 6}
    assert "8 of the 20" in capsys.readouterr().out


def test_a_base_that_fits_whole_is_switched_as_before(card, capsys):
    card.free = 24 * GIB
    assert _settle(card) == f8t.INT8_LORA_NF4_ON
    assert card.enabled == 20
    assert "_unsloth_int8_lora_nf4_part" not in card.model.__dict__


def test_the_16bit_layers_of_a_mixed_checkpoint_give_memory_back(card, monkeypatch, capsys):
    monkeypatch.setattr(f8t, "_nf4_int8_16bit_shrink", lambda model: 0.8 * GIB)
    assert _settle(card) == f8t.INT8_LORA_NF4_ON
    assert card.enabled == 20
    assert "stay 4-bit" not in capsys.readouterr().out
    # Converting: all 2 GiB may come before the first 16-bit layer shrinks.
    card.model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    card.model._unsloth_int8_lora_auto = True
    monkeypatch.setattr(f8t, "_nf4_int8_16bit_shrink", lambda model: 9 * GIB)
    card.free = 2.4 * GIB
    assert _settle(card) == f8t.INT8_LORA_NF4_ON
    assert card.enabled == 18


def test_what_a_16bit_layer_gives_back(card, monkeypatch):
    linear = torch.nn.Linear(256, 512, bias = False, dtype = torch.bfloat16)
    model = torch.nn.Sequential(_Lora(linear), _Lora(_nf4_linear()))
    monkeypatch.setattr(torch.nn.Parameter, "is_cuda", True, raising = False)
    monkeypatch.setattr(int8_lora, "eligible_base", lambda module: None)
    monkeypatch.setattr(int8_lora, "_CACHE_T", False)
    kernels = types.SimpleNamespace(offload_supported = lambda: True)
    monkeypatch.setattr(f8t, "_load_fp8_lora_kernels", lambda: kernels)
    assert f8t._nf4_int8_16bit_shrink(model) == 512 * 256 - 4 * 512
    # A vision tower stays in 16 bit: it gives nothing back.
    model.visual = torch.nn.Sequential(_Lora(torch.nn.Linear(256, 512, dtype = torch.bfloat16)))
    assert f8t._nf4_int8_16bit_shrink(model) == 512 * 256 - 4 * 512
    kernels.offload_supported = lambda: False
    assert f8t._nf4_int8_16bit_shrink(model) == 0


@pytest.mark.parametrize(
    "attention, head_dim, small, switched",
    [
        ("flex_attention", 256, True, False),
        ("flex_attention", 256, False, True),
        ("flex_attention", 128, True, True),
        ("sdpa", 256, True, True),
    ],
)
def test_no_part_where_flex_kernels_compile_again(
    card, monkeypatch, attention, head_dim, small, switched
):
    from unsloth.models import _utils

    monkeypatch.setattr(_utils, "_flex_small_smem_device_ok", lambda: small)
    config = card.model.config
    config.text_config = types.SimpleNamespace(
        hidden_size = 4096, _attn_implementation = attention, head_dim = head_dim
    )
    assert _settle(card) == (f8t.INT8_LORA_NF4_ON if switched else f8t.INT8_LORA_NF4_OFF)
    assert bool(card.enabled) is switched


@pytest.mark.parametrize("steps, on", [(33, False), (34, True), (0, True)])
def test_a_part_needs_enough_steps_to_win_back_its_compile_time(card, steps, on):
    """12 of 20 bases fit: 20 / 0.6 = 34 steps. 0 is a run of unknown length."""
    assert _settle(card, steps = steps) == (f8t.INT8_LORA_NF4_ON if on else f8t.INT8_LORA_NF4_OFF)
    assert card.enabled == (12 if on else 0)


def test_the_whole_base_switches_for_any_length(card, monkeypatch):
    monkeypatch.setattr(f8t, "_nf4_int8_16bit_shrink", lambda model: 0.8 * GIB)
    assert _settle(card, steps = 5) == f8t.INT8_LORA_NF4_ON
    assert card.enabled == 20


def test_a_larger_card_keeps_a_larger_margin(card):
    card.total = 24 * GIB
    assert _settle(card) == f8t.INT8_LORA_NF4_ON
    assert card.enabled == 2


def test_no_room_or_switched_off_keeps_4bit(card, monkeypatch):
    monkeypatch.setenv("UNSLOTH_INT8_LORA_PART", "0")
    assert _settle(card) == f8t.INT8_LORA_NF4_OFF
    card.model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    card.model._unsloth_int8_lora_auto = True
    monkeypatch.delenv("UNSLOTH_INT8_LORA_PART")
    card.free = 2.1 * GIB
    assert _settle(card) == f8t.INT8_LORA_NF4_OFF
    assert card.enabled == 0


def test_the_longest_row_of_the_dataset_counts(card):
    datasets = pytest.importorskip("datasets")
    rows = datasets.Dataset.from_list([{"input_ids": [1] * n} for n in (5, 900, 40)])
    assert f8t._longest_row_tokens(rows, 2048) == 1024
    assert f8t._longest_row_tokens(rows, 512) == 512
    assert f8t._longest_row_tokens(rows.remove_columns("input_ids"), 2048) == 2048
    assert f8t._longest_row_tokens(None, 2048) == 2048
    # 2 x 1024 tokens need 1 GiB: 1.7 GiB of room = 8 layers.
    assert _settle(card, dataset = rows) == f8t.INT8_LORA_NF4_ON
    assert card.enabled == 16


def test_dropped_rows_do_not_count_and_uncut_rows_do(card):
    datasets = pytest.importorskip("datasets")
    rows = datasets.Dataset.from_list([{"input_ids": [1] * n} for n in (5, 900, 3000)])
    assert f8t._longest_row_tokens(rows.select([1, 0]), 2048) == 1024
    card.model.max_seq_length = 2048
    trainer = types.SimpleNamespace(
        model = card.model,
        train_dataset = rows,
        args = types.SimpleNamespace(per_device_train_batch_size = 2),
    )
    f8t.note_longest_int8_batch(trainer)
    assert card.model.__dict__["_unsloth_int8_lora_longest"] == (2, 3072)
    trainer.args.max_length = 2048
    f8t.note_longest_int8_batch(trainer)
    assert card.model.__dict__["_unsloth_int8_lora_longest"] == (2, 2048)


def test_trainers_that_generate_keep_the_old_rule(card):
    card.model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING

    class GRPOTrainer:
        model = card.model
        args = types.SimpleNamespace(per_device_train_batch_size = 2, max_length = 2048)

    f8t.note_longest_int8_batch(GRPOTrainer())
    assert "_unsloth_int8_lora_longest" not in card.model.__dict__
