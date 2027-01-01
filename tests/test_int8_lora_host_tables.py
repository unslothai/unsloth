# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A 4-bit base whose int8 weights fit only without the embedding tables on the GPU moves those to host RAM."""

import types

import pytest
import torch

from unsloth.models import _int8_host_tables as host_tables
from unsloth.models import _utils, vision
from unsloth.models import float8_training as f8t

from tests.test_int8_lora_nf4_auto import GIB, _ids, settle  # noqa: F401
from tests.test_int8_lora_nf4_hardening import _converted, _converting, _trainable, pending  # noqa: F401


class _Table:
    """Gives and takes the memory of a real embedding table."""

    def __init__(self, card, gib):
        self.card, self.nbytes, self.on_gpu = card, gib * GIB, True

    def move(self, on_gpu):
        if on_gpu != self.on_gpu:
            self.card["vram"] += -self.nbytes if on_gpu else self.nbytes
        self.on_gpu = on_gpu

    def to(self, device):
        # Only bring_tables_back calls this.
        self.move(True)


@pytest.fixture
def tables(monkeypatch):
    def install(
        card,
        *sizes,
        ram = 64,
    ):
        found = [_Table(card, gib) for gib in sizes]
        card["moves"] = 0

        def move(model, chosen):
            card["moves"] += 1
            for table in chosen:
                table.move(False)

        def on(chosen, device):
            # Everything is on the CPU here: the first question is about the GPU, the second about host RAM.
            asks_for_host = chosen and chosen is not found
            return [table for table in chosen if table.on_gpu is not bool(asks_for_host)]

        monkeypatch.setattr(vision, "spare_embeddings", lambda model, require_frozen = True: found)
        monkeypatch.setattr(vision, "offload_input_embedding", move)
        monkeypatch.setattr(_utils, "_shares_host_memory", lambda device: card.get("shared", False))
        monkeypatch.setattr(host_tables, "_bytes", lambda chosen: sum(t.nbytes for t in chosen))
        monkeypatch.setattr(host_tables, "_on", on)
        monkeypatch.setattr(f8t, "_host_ram_fits", lambda nbytes: nbytes <= ram * GIB)
        monkeypatch.setattr(f8t, "_cuda_free_bytes", lambda index: card["vram"])
        return found

    return install


def _mode(model, batch = 4):
    return f8t.settle_int8_lora_auto(model, _ids(batch, 2048))


def test_the_tables_move_only_when_int8_needs_their_room(settle, tables):
    model, card, _ = settle
    found = tables(card, 5)
    assert _mode(model) == f8t.INT8_LORA_NF4_ON
    assert card["moves"] == 0 and found[0].on_gpu

    model._unsloth_int8_lora_nf4, model._unsloth_int8_lora_auto = f8t.INT8_LORA_NF4_PENDING, True
    card["vram"] = 2 * GIB
    assert _mode(model) == f8t.INT8_LORA_NF4_ON
    assert card["moves"] == 1 and not found[0].on_gpu and card["vram"] == 7 * GIB


@pytest.mark.parametrize(
    "why",
    [
        "too small",
        "host RAM",
        "shared memory",
        "switched off",
        "offload_embedding = False",
        "generates",
    ],
)
def test_the_base_stays_4bit_and_the_tables_stay(settle, tables, monkeypatch, why):
    model, card, calls = settle
    found = tables(card, 1 if why == "too small" else 5, ram = 4 if why == "host RAM" else 64)
    card["vram"], card["shared"] = 2 * GIB, why == "shared memory"
    if why == "switched off":
        monkeypatch.setenv("UNSLOTH_INT8_LORA_HOST_TABLES", "0")
    elif why == "offload_embedding = False":
        model._unsloth_offload_embedding_mode = False
    elif why == "generates":
        host_tables.keep_tables(f8t._fp8_lora_owner(model))
    assert _mode(model) == f8t.INT8_LORA_NF4_OFF
    assert calls["enable"] == [] and card["moves"] == 0 and found[0].on_gpu


def test_a_conversion_that_fails_brings_the_tables_back(settle, tables):
    model, card, _ = settle
    found = tables(card, 5)
    card["vram"], card["oom"] = 2 * GIB, True
    assert _mode(model) == f8t.INT8_LORA_NF4_OFF
    assert card["moves"] == 1 and found[0].on_gpu and card["vram"] == 2 * GIB


def test_generation_gets_the_tables_back_and_training_moves_them_again(
    pending, tables, monkeypatch
):
    model = _trainable(pending)
    calls = _converting(monkeypatch)
    card = {"vram": 2 * GIB}
    found = tables(card, 5)
    f8t.reattach_fp8_lora_on_train(model)
    model.train()
    assert len(_converted(model)) == 3 and not found[0].on_gpu

    f8t.restore_fp8_lora_for_inference(model)
    assert _converted(model) == [] and found[0].on_gpu

    f8t.enable_fp8_lora_for_training(model)
    assert len(_converted(model)) == 3 and not found[0].on_gpu
    assert len(calls) == 6 and card["moves"] == 2

    # No room to answer beside them: generation reads them from host RAM.
    card["vram"] = 5 * GIB
    f8t.restore_fp8_lora_for_inference(model)
    assert _converted(model) == [] and not found[0].on_gpu


def test_trainers_that_generate_keep_their_tables(pending, monkeypatch):
    model = _trainable(pending)
    model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    trainer = type("GRPOTrainer", (), {})()
    trainer.model, trainer.args, trainer.state = model, types.SimpleNamespace(), None
    f8t.note_longest_int8_batch(trainer)
    assert f8t._fp8_lora_owner(model).__dict__[host_tables._KEEP]


def _trainer(
    model,
    steps,
    done = 0,
):
    trainer = types.SimpleNamespace(model = model, args = types.SimpleNamespace())
    trainer.state = types.SimpleNamespace(max_steps = steps, global_step = done)
    return trainer


@pytest.mark.parametrize("steps, done", [(9, 0), (60, 55)])
def test_a_run_too_short_to_win_stays_4bit_and_the_next_one_may_switch(settle, tables, steps, done):
    model, card, calls = settle
    model.max_seq_length = 2048
    found = tables(card, 5)
    card["vram"] = 2 * GIB
    f8t.note_longest_int8_batch(_trainer(model, steps, done))
    assert _mode(model) == f8t.INT8_LORA_NF4_PENDING
    assert calls["enable"] == [] and card["moves"] == 0 and found[0].on_gpu

    f8t.note_longest_int8_batch(_trainer(model, 60))
    assert _mode(model) == f8t.INT8_LORA_NF4_ON and not found[0].on_gpu


def test_a_short_run_that_fits_with_its_tables_switches_as_before(settle, tables):
    model, card, _ = settle
    model.max_seq_length = 2048
    found = tables(card, 5)
    f8t.note_longest_int8_batch(_trainer(model, 3))
    assert _mode(model) == f8t.INT8_LORA_NF4_ON
    assert card["moves"] == 0 and found[0].on_gpu


def test_tables_that_do_not_fit_after_all_stay_in_host_ram(settle, tables, monkeypatch):
    model, card, _ = settle
    found = tables(card, 5)
    card["vram"] = 2 * GIB
    assert _mode(model) == f8t.INT8_LORA_NF4_ON

    def full(device):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(found[0], "to", full, raising = False)
    assert not host_tables.bring_tables_back(model, f8t._fp8_lora_owner(model))
    assert not found[0].on_gpu
