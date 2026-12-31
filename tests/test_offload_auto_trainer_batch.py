# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_offload_auto_trainer_replan import GIB, _load, _Model, _trainer  # noqa: E402

MARGIN = GIB // 4


def _loaded(
    free,
    swapped,
    n = 12,
    can_extend = True,
    per_row = GIB,
    host_budget = None,
):
    """`swapped` of `n` 1 GiB layers are in host RAM, `free` bytes on the card; `per_row` is per 2048 tokens."""
    ns, state = _load(free = free, per_row = per_row, host_budget = host_budget)
    estimate, state.known = ns["estimate_training_reserve_bytes"], []

    def step(
        config,
        seq_len,
        batch_size = 1,
        extra_bytes = 0,
    ):
        return batch_size * per_row * seq_len // 2048

    def reserve(
        config,
        seq_len,
        batch_size = 1,
        extra_bytes = 0,
        flash_attention = None,
        known_batch = False,
    ):
        state.known.append((known_batch, batch_size, seq_len))
        return (
            step(config, seq_len, batch_size) + MARGIN
            if known_batch
            else estimate(config, seq_len, batch_size)
        )

    ns["estimate_training_reserve_bytes"], ns["training_step_bytes"] = reserve, step
    ns["_auto_offload_host_bytes"] = lambda layers, picks: len(picks) * GIB
    model = _Model(n)
    if swapped:
        swap = ns["_new_block_swap"](model.layers, list(range(n - swapped, n)), 2, "spread")
        state.free = free
        state.extended = []

        def more_layers(layers, want, room):
            left = [i for i in range(1, len(layers)) if i not in swap.indices]  # layer 0 stays
            ((device, have),) = room.items()
            picks = left[: max(0, -(-(want - have) // GIB))]
            return picks, {device: have + len(picks) * GIB}

        def extend(layers, picks):
            state.extended.append(picks)
            swap.indices = sorted(swap.indices + picks)
            state.free += len(picks) * GIB
            return picks

        swap.can_extend, swap.more_layers, swap.extend = lambda: can_extend, more_layers, extend
        model._unsloth_block_swap = swap
        model._unsloth_offload_layers_optim = 2
    else:
        model._unsloth_offload_layers_auto = 2
    return ns, state, model


def _named(name, model, **kw):
    trainer = _trainer(model, **kw)
    cls = type(name, (types.SimpleNamespace,), {})
    return cls(**vars(trainer))


def test_a_larger_batch_moves_only_the_layers_it_is_short_of(capsys):
    ns, state, model = _loaded(free = 5 * GIB, swapped = 3)
    swap = model._unsloth_block_swap
    model.layers[1]._unsloth_skip_checkpoint = True
    assert ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 7)) is swap
    # 7.25 GiB wanted, 5 free: three more layers.
    assert state.extended == [[1, 2, 3]] and not state.removed and len(state.swaps) == 1
    assert not hasattr(model.layers[1], "_unsloth_skip_checkpoint")
    assert "3 -> 6 decoder layers" in capsys.readouterr().out


@pytest.mark.parametrize("batch, free", [(1, 0), (2, 0), (8, 9 * GIB)])
def test_nothing_happens_for_the_planned_batch_or_when_it_fits(batch, free, capsys):
    ns, state, model = _loaded(free = free, swapped = 3)
    assert (
        ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = batch))
        is model._unsloth_block_swap
    )
    assert not state.extended and not state.removed and capsys.readouterr().out == ""
    if batch <= 2:
        assert not state.known


def _rows(*lengths, **columns):
    datasets = pytest.importorskip("datasets")
    return datasets.Dataset.from_dict({"input_ids": [[1] * n for n in lengths], **columns})


def test_a_batch_that_never_fits_is_refused_before_anything_moves():
    ns, state, model = _loaded(free = 5 * GIB, swapped = 3)
    full = _rows(*[2048] * 20)
    with pytest.raises(
        RuntimeError, match = "per_device_train_batch_size = 16 at 2048 tokens"
    ) as error:
        ns["_replan_auto_offload_safely"](_trainer(model, batch_size = 16, train_dataset = full))
    assert type(error.value).__name__ == "AutoOffloadDoesNotFit"
    assert "16.00 GiB of GPU memory, but only 13.00 GiB is free even with 11 of 12" in str(
        error.value
    )
    assert not state.extended and not state.removed


@pytest.mark.parametrize("name, refused", [("SFTTrainer", 13), ("DPOTrainer", 7)])
def test_a_dataset_shorter_than_the_batch_is_one_smaller_batch(name, refused):
    # 11 GiB free with all movable layers swapped: 0.85 of 12 rows fits, of 13 not.
    for count in (refused - 1, refused):
        ns, state, model = _loaded(free = 3 * GIB, swapped = 3)
        data = _rows(*[2048] * count)
        trainer = _named(name, model, batch_size = 64, train_dataset = data)
        if count == refused:
            with pytest.raises(RuntimeError, match = "cannot fit per_device_train_batch_size = 64"):
                ns["replan_auto_offload_for_trainer"](trainer)
        else:
            ns["replan_auto_offload_for_trainer"](trainer)
            assert len(model._unsloth_block_swap.indices) == 11


def test_auto_find_batch_size_is_left_to_lower_the_batch():
    ns, state, model = _loaded(free = 5 * GIB, swapped = 3)
    trainer = _trainer(model, batch_size = 16, train_dataset = _rows(*[2048] * 20))
    trainer.args.auto_find_batch_size = True
    ns["_replan_auto_offload_safely"](trainer)
    assert len(model._unsloth_block_swap.indices) == 11


def _streamed(data):
    return data.to_iterable_dataset()


@pytest.mark.parametrize("kind", ["images", "streaming", "text", "absent", "slightly short"])
def test_a_run_is_not_refused_on_a_guess(kind, capsys):
    datasets = pytest.importorskip("datasets")
    data = {
        "images": lambda: _rows(*[2048] * 20, images = [[0]] * 20),
        "streaming": lambda: _streamed(_rows(*[2048] * 20)),
        "text": lambda: datasets.Dataset.from_dict({"text": ["a"] * 20}),
        "absent": lambda: None,
        "slightly short": lambda: _rows(*[2048] * 20),
    }[kind]()
    # 4 rows take 40 GiB as estimated, 12 with every layer but one swapped.
    ns, state, model = _loaded(free = 4 * GIB, swapped = 3, per_row = 10 * GIB)
    if kind == "slightly short":
        ns, state, model = _loaded(free = 4 * GIB, swapped = 3, per_row = 7 * GIB // 2)
    ns["_replan_auto_offload_safely"](_trainer(model, batch_size = 4, train_dataset = data))
    assert model._unsloth_block_swap.indices == list(range(1, 12))
    out = capsys.readouterr().out.splitlines()
    out = [line for line in out if "_arm_measured_host_promotion" not in line]
    assert len(out) == 1 and "keeps 11 of 12" in out[0] and "Lower either" in out[0]


def test_streamed_rows_that_are_packed_have_a_known_length():
    ns, state, model = _loaded(free = 4 * GIB, swapped = 3, per_row = 10 * GIB)
    trainer = _trainer(model, batch_size = 4, train_dataset = _streamed(_rows(*[7] * 20)))
    trainer.args.packing = True
    with pytest.raises(RuntimeError, match = "cannot fit per_device_train_batch_size = 4"):
        ns["replan_auto_offload_for_trainer"](trainer)


def test_one_long_row_gets_room_but_refuses_nothing():
    # 8 rows of 2048 never fit, but nearly every batch holds only rows of 100 tokens.
    data = _rows(2048, *[100] * 999)
    ns, state, model = _loaded(free = 4 * GIB, swapped = 3, per_row = 10 * GIB)
    ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 8, train_dataset = data))
    assert len(model._unsloth_block_swap.indices) == 11
    known = ns["_known_row_tokens"]
    trainer = types.SimpleNamespace(train_dataset = data, args = None)
    assert known(trainer, 8, 2048) == (2048, 100)
    # A padded batch is as wide as its longest row; a padding-free one counts its tokens.
    trainer.train_dataset = _rows(*[2048, 100] * 50)
    assert known(trainer, 8, 2048) == (2048, 2048)
    trainer.args = types.SimpleNamespace(padding_free = True)
    assert known(trainer, 8, 2048) == (2048, 1074)
    trainer.train_dataset = trainer.train_dataset.select(range(1, 100, 2))
    assert known(trainer, 8, 2048) == (100, 100)


def test_an_embedding_the_head_does_not_share_goes_first():
    ns, state, model = _loaded(free = 5 * GIB, swapped = 3)

    def embedding_to_host(model):
        state.free += 2 * GIB
        return True

    ns["_offload_embedding_for_room"] = embedding_to_host
    ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 6))
    assert state.free == 7 * GIB and not state.extended
    ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 9))
    assert state.extended == [[1]]


def test_gradient_accumulation_does_not_count():
    ns, state, model = _loaded(free = 0, swapped = 3)
    trainer = _trainer(model, batch_size = 2)
    trainer.args.gradient_accumulation_steps = 16
    ns["replan_auto_offload_for_trainer"](trainer)
    assert not state.extended


@pytest.mark.parametrize(
    "name, rows",
    [
        ("UnslothSFTTrainer", 4),
        ("UnslothDPOTrainer", 8),
        ("ORPOTrainer", 8),
        ("RewardTrainer", 8),
        ("KTOTrainer", 4),
    ],
)
def test_preference_trainers_count_both_answers(name, rows):
    ns, state, model = _loaded(free = 100 * GIB, swapped = 3)
    ns["replan_auto_offload_for_trainer"](_named(name, model, batch_size = 4))
    assert state.known[-1] == (True, rows, 2048)


def test_grpo_counts_its_mini_batch_and_is_never_refused(capsys):
    ns, state, model = _loaded(free = 100 * GIB, swapped = 3)
    trainer = _named("UnslothGRPOTrainer", model, batch_size = 16)
    ns["replan_auto_offload_for_trainer"](trainer)
    assert state.known[-1] == (True, 16, 2048)
    trainer.args.unsloth_grpo_mini_batch = 3
    trainer.args.max_prompt_length, trainer.args.max_completion_length = 500, 1000
    ns["replan_auto_offload_for_trainer"](trainer)
    assert state.known[-1] == (True, 6, 1500)
    ns, state, model = _loaded(free = 0, swapped = 3)
    ns["replan_auto_offload_for_trainer"](_named("UnslothGRPOTrainer", model, batch_size = 16))
    assert len(model._unsloth_block_swap.indices) == 11
    assert "can take 16.25 GiB" in capsys.readouterr().out


@pytest.mark.parametrize("name, grown", [("UnslothGRPOTrainer", 3), ("UnslothSFTTrainer", 11)])
def test_grpo_that_sizes_its_own_forwards_keeps_the_load_plan(name, grown, capsys):
    # Every Unsloth config has the field; only GRPO's loss reads it.
    ns, state, model = _loaded(free = 0, swapped = 3)
    trainer = _named(name, model, batch_size = 16)
    trainer.args.unsloth_grpo_mini_batch = None
    ns["_replan_auto_offload_safely"](trainer)
    assert len(model._unsloth_block_swap.indices) == grown


def test_a_larger_evaluation_batch_gets_room_but_is_not_refused():
    ns, state, model = _loaded(free = 5 * GIB, swapped = 3)
    trainer = _trainer(model, batch_size = 2, eval_dataset = object())
    trainer.args.per_device_eval_batch_size, trainer.args.eval_strategy = 16, "no"
    ns["replan_auto_offload_for_trainer"](trainer)
    assert not state.extended
    trainer.args.eval_strategy = "steps"
    # 16 rows without gradients weigh 8 training rows: 8.25 GiB wanted, 5 free.
    ns["replan_auto_offload_for_trainer"](trainer)
    assert len(state.extended[0]) == 4
    ns, state, model = _loaded(free = 5 * GIB, swapped = 3)
    trainer.model, trainer.args.per_device_eval_batch_size = model, 64
    ns["replan_auto_offload_for_trainer"](trainer)
    assert len(model._unsloth_block_swap.indices) == 11


def test_short_rows_are_planned_at_their_own_length():
    datasets = pytest.importorskip("datasets")
    ns, state, model = _loaded(free = 3 * GIB, swapped = 3)
    data = _rows(100, 512, 7)
    # 16 rows of 2048 tokens never fit, 16 of 512 need 4.25 GiB.
    ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 16, train_dataset = data))
    assert len(state.extended[0]) == 2
    lengths = ns["_tokenized_row_lengths"]
    dpo = {
        "prompt_ids": [[1] * 50, [1] * 9],
        "chosen_ids": [[1] * 20, [1] * 30],
        "rejected_ids": [[1] * 40, [1]],
    }
    assert lengths(datasets.Dataset.from_dict(dpo)).tolist() == [90, 39]
    # ORPO / CPO / KTO chosen rows and labels already hold the prompt.
    whole = {
        "prompt_input_ids": [[1] * 50, [1] * 9],
        "chosen_input_ids": [[1] * 70, [1] * 39],
        "chosen_labels": [[1] * 70, [1] * 39],
        "rejected_input_ids": [[1] * 90, [1] * 10],
        "rejected_labels": [[1] * 90, [1] * 10],
    }
    assert lengths(datasets.Dataset.from_dict(whole)).tolist() == [90, 39]
    for unknown in (
        datasets.Dataset.from_dict({"text": ["a"]}),
        data.with_transform(lambda rows: rows),
        None,
    ):
        assert lengths(unknown) is None


@pytest.mark.parametrize(
    "name, setting, grown",
    [
        ("GKDTrainer", {"max_new_tokens": 128}, 11),
        ("DistillationTrainer", {"max_completion_length": 512}, 11),
        ("DPOTrainer", {"max_completion_length": None}, 5),
    ],
)
def test_rows_a_trainer_generates_are_not_bounded_by_its_dataset(name, setting, grown):
    # TRL sets teacher and generation config after Trainer.__init__, where the plan is made.
    ns, state, model = _loaded(free = 3 * GIB, swapped = 3)
    trainer = _named(name, model, batch_size = 16, train_dataset = _rows(*[300] * 40))
    vars(trainer.args).update(setting)
    ns["_replan_auto_offload_safely"](trainer)
    assert len(model._unsloth_block_swap.indices) == grown


def test_host_ram_that_cannot_hold_the_layers_is_not_filled(capsys):
    for data in (None, _rows(*[2048] * 9)):
        ns, state, model = _loaded(free = 7 * GIB, swapped = 3, host_budget = 0)
        ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 7, train_dataset = data))
        assert not state.extended and "the plan stays as it is" in capsys.readouterr().out
    ns, state, model = _loaded(free = 5 * GIB, swapped = 3, host_budget = 0)
    ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 7))
    assert not state.extended
    with pytest.raises(RuntimeError, match = "UNSLOTH_OFFLOAD_HOST_LIMIT"):
        ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 7, train_dataset = data))


@pytest.mark.parametrize("why", ["head", "optimizer", "experts"])
def test_other_shortfalls_grow_the_swap_too_by_what_is_missing(why, monkeypatch):
    ns, state, model = _loaded(free = GIB // 2, swapped = 3)
    trainer = _trainer(model, batch_size = 2)
    assert ns["replan_auto_offload_for_trainer"](trainer) is model._unsloth_block_swap
    assert not state.extended
    if why == "head":
        model._unsloth_gguf_packed_census = {"packed_head": True}
    else:
        name = {
            "optimizer": "_optimizer_outgrows_load_plan",
            "experts": "_load_plan_left_out_expert_lora",
        }[why]
        ns[name] = lambda *args: True
    ns["replan_auto_offload_for_trainer"](trainer)
    assert state.extended == [[1, 2]] and not state.removed


def test_a_shortfall_the_load_knew_nothing_of_only_warns_at_the_planned_batch(capsys):
    ns, state, model = _loaded(free = 0, swapped = 3, per_row = 20 * GIB)
    model._unsloth_gguf_packed_census = {"packed_head": True}
    ns["_replan_auto_offload_safely"](_trainer(model, batch_size = 1))
    assert len(model._unsloth_block_swap.indices) == 11
    assert "keeps 11 of 12" in capsys.readouterr().out


def test_a_swap_that_cannot_grow_keeps_its_plan():
    ns, state, model = _loaded(free = 0, swapped = 3, can_extend = False)
    swap = model._unsloth_block_swap
    assert ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 7)) is swap
    assert not state.extended and not state.removed


def test_a_load_that_swapped_nothing_is_refused_only_when_the_step_does_not_fit(capsys):
    picks, full = list(range(1, 12)), _rows(*[2048] * 20)
    for batch, data in ((17, full), (32, None)):
        ns, state, model = _loaded(free = 4 * GIB, swapped = 0)
        plan = lambda layers, want, depth: (picks, max(0, want - state.free - 11 * GIB))
        ns["auto_swap_indices"] = plan
        ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = batch, train_dataset = data))
        assert model._unsloth_block_swap.indices == picks and "GiB short" in capsys.readouterr().out
    ns, state, model = _loaded(free = 4 * GIB, swapped = 0)
    ns["auto_swap_indices"] = plan
    with pytest.raises(RuntimeError, match = "about 18.00 GiB of GPU memory, but only 15.00 GiB"):
        ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 18, train_dataset = full))


def test_each_ddp_rank_grows_its_own_swap_and_none_refuses(capsys):
    full = _rows(*[2048] * 40)
    for free, more in ((5 * GIB, 3), (6 * GIB, 2), (8 * GIB, 0)):
        ns, state, model = _loaded(free = free, swapped = 3)
        del model._unsloth_offload_layers_optim
        trainer = _trainer(model, batch_size = 7, world_size = 2, train_dataset = full)
        assert ns["replan_auto_offload_for_trainer"](trainer) is None and not state.extended
        model._unsloth_offload_layers_auto_ddp = True
        assert ns["replan_auto_offload_for_trainer"](trainer) is model._unsloth_block_swap
        assert sum(map(len, state.extended)) == more and not state.removed
    # A rank that raised would leave the others waiting.
    ns, state, model = _loaded(free = 5 * GIB, swapped = 3)
    model._unsloth_offload_layers_auto_ddp = True
    ns["_replan_auto_offload_safely"](
        _trainer(model, batch_size = 16, world_size = 2, train_dataset = full)
    )
    assert len(model._unsloth_block_swap.indices) == 11
    assert "keeps 11 of 12" in capsys.readouterr().out
    for other in (
        {"is_fsdp_enabled": True},
        {"is_deepspeed_enabled": True},
        {"optimizer": object()},
    ):
        ns, state, model = _loaded(free = 5 * GIB, swapped = 3)
        model._unsloth_offload_layers_auto_ddp = True
        assert (
            ns["replan_auto_offload_for_trainer"](
                _trainer(model, batch_size = 7, world_size = 2, **other)
            )
            is None
        )
        assert not state.extended


def test_a_context_parallel_rank_is_priced_for_its_share_of_a_row():
    ns, state, model = _loaded(free = 0, swapped = 3)
    model._unsloth_offload_layers_auto_ddp = True
    trainer = _trainer(model, batch_size = 4, world_size = 2)
    trainer.args.context_parallel_size = 2
    ns["replan_auto_offload_for_trainer"](trainer)
    assert not state.extended and not state.known
    trainer.args.per_device_train_batch_size = 8
    ns["replan_auto_offload_for_trainer"](trainer)
    assert state.known[0] == (True, 8, 1024)


def test_a_ddp_plan_counts_the_gradient_buckets():
    ns, state, model = _loaded(free = 7 * GIB + MARGIN, swapped = 3)
    model._unsloth_offload_layers_auto_ddp = True
    model.parameters = lambda: [
        types.SimpleNamespace(
            nbytes = GIB // 2, requires_grad = True, numel = lambda: 0, element_size = lambda: 4
        )
    ]
    ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 7, world_size = 2))
    assert len(state.extended) == 1 and len(state.extended[0]) == 1


@pytest.mark.parametrize(
    "size, name, length, more",
    [
        (3 * GIB, "layers.0.mlp.lora_A", 2048, 3),
        (3 * GIB, "layers.0.mlp.experts.lora_A", 2048, 5),
        (3 * GIB, "layers.0.mlp.experts.lora_A", 256, 4),
        (GIB // 2, "layers.0.mlp.experts.lora_A", 2048, 0),
    ],
)
def test_a_ddp_plan_makes_room_for_the_gradients_of_a_large_lora_at_the_planned_batch(
    size, name, length, more
):
    ns, state, model = _loaded(free = 2 * GIB, swapped = 3)
    model.max_seq_length = length
    model._unsloth_offload_layers_auto_ddp = True
    p = types.SimpleNamespace(
        nbytes = size, requires_grad = True, numel = lambda: 0, element_size = lambda: 4
    )
    model.parameters = lambda: [p]
    model.named_parameters = lambda: [(name, p)]
    ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 2, world_size = 2))
    assert sum(map(len, state.extended)) == more
    model._unsloth_offload_layers_auto_ddp = False
    assert ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 2)) is not None
    assert sum(map(len, state.extended)) == more  # one process: nothing changes


def _expert_lora(size = 3 * GIB, free = 2 * GIB):
    ns, state, model = _loaded(free = free, swapped = 3)
    model._unsloth_offload_layers_auto_ddp = True
    p = types.SimpleNamespace(
        nbytes = size, requires_grad = True, numel = lambda: 0, element_size = lambda: 4
    )
    model.parameters = lambda: [p]
    model.named_parameters = lambda: [("layers.0.mlp.experts.lora_A", p)]
    return ns, state, model


@pytest.mark.parametrize(
    "mark, more",
    [
        (None, 5),
        ("_unsloth_tp", 0),
        ("_unsloth_pp", 0),
        ("_unsloth_ep", 0),
        ("_unsloth_fsdp2_native", 0),
    ],
)
def test_a_layout_that_cuts_the_model_keeps_its_plan_with_a_large_lora(mark, more):
    ns, state, model = _expert_lora()
    if mark:
        setattr(model, mark, object())
    ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 2, world_size = 2))
    assert sum(map(len, state.extended)) == more


@pytest.mark.parametrize("mini_batch, more", [(None, 0), (1, 5)])
def test_grpo_that_sizes_its_own_forwards_keeps_its_plan_with_a_large_lora(mini_batch, more):
    ns, state, model = _expert_lora()
    trainer = _named("UnslothGRPOTrainer", model, batch_size = 2, world_size = 2)
    trainer.args.unsloth_grpo_mini_batch = mini_batch
    ns["replan_auto_offload_for_trainer"](trainer)
    assert sum(map(len, state.extended)) == more


def test_a_small_expert_lora_is_priced_as_before_at_a_larger_batch():
    # 7.25 GiB for the rows and 0.5 of buckets fit exactly; 0.25 of bf16 copies would not.
    ns, state, model = _expert_lora(size = GIB // 2, free = 7 * GIB + 3 * GIB // 4)
    ns["replan_auto_offload_for_trainer"](_trainer(model, batch_size = 7, world_size = 2))
    assert not state.extended
