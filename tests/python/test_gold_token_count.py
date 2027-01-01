# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GOLD weighs every answer token of an update once, however the rows are split over steps and processes."""

import inspect
import types

import pytest
import torch

gold = pytest.importorskip("trl.experimental.gold.gold_trainer")
rl = pytest.importorskip("unsloth.models.rl_replacements")

TRL_LOSS = """    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        assert num_items_in_batch is None  # the mean of this micro-batch
        loss = inputs["value"][:, 1:][inputs["labels"][:, 1:] != -100].mean() * model
        return (loss, "outputs") if return_outputs else loss
"""


def _trainer(source = TRL_LOSS, **extra):
    ns = {"torch": torch, "_unsloth_gold_share": rl._unsloth_gold_share}
    exec("class T:\n" + rl.gold_trainer_compute_loss("compute_loss", source), ns)
    trainer = ns["T"]()
    trainer.__dict__.update(use_uld_loss = True, teacher_tokenizer = None, lmbda = 0.0, seq_kd = False)
    trainer.args = types.SimpleNamespace(
        n_gpu = 1, gradient_accumulation_steps = 2, average_tokens_across_devices = False
    )
    trainer.accelerator = types.SimpleNamespace(num_processes = 1)
    trainer.__dict__.update(extra)
    return trainer


def _rows():
    labels = torch.full((4, 9), -100)
    for i, n in enumerate((1, 7, 3, 2)):
        labels[i, 9 - n :] = 1
    return [{"labels": x[None], "value": torch.rand(1, 9)} for x in labels]


def _mean(rows):
    kept = [r["value"][:, 1:][r["labels"][:, 1:] != -100] for r in rows]
    return torch.cat(kept).mean()


def test_the_repeated_batch_is_counted_once():
    trainer, rows = _trainer(), _rows()
    for window in (rows[:2], rows[2:]):
        trainer._buffered_inputs = window
        got = sum(
            trainer.compute_loss(1.0, x, num_items_in_batch = torch.tensor(99.0)) for x in window
        )
        torch.testing.assert_close(got, _mean(window))


def test_two_processes_average_to_the_mean_of_all_tokens():
    rows, total = _rows(), []
    trainers = [_trainer(_buffered_inputs = rows[2 * i : 2 * i + 2]) for i in range(2)]
    everywhere = sum((r["labels"][:, 1:] != -100).sum() for r in rows)
    for trainer in trainers:
        trainer.args.average_tokens_across_devices = True
        trainer.accelerator = types.SimpleNamespace(
            num_processes = 2, reduce = lambda x, reduction: total.append(x) or everywhere
        )
    losses = [
        t.compute_loss(1.0, x, num_items_in_batch = 99) for t in trainers for x in t._buffered_inputs
    ]
    torch.testing.assert_close(sum(losses) / 2, _mean(rows))
    assert len(total) == 2


def test_a_process_without_answers_joins_the_reduction():
    rows, calls = _rows()[:2], []
    for x in rows:
        x["labels"][:] = -100
    trainer = _trainer(_buffered_inputs = rows)
    trainer.args.average_tokens_across_devices = True
    trainer.accelerator = types.SimpleNamespace(
        num_processes = 2, reduce = lambda x, reduction: calls.append(int(x)) or x + 5
    )
    shares = [rl._unsloth_gold_share(trainer, x, 99) for x in rows]
    assert calls == [0] and [float(x) for x in shares] == [0.0, 0.0]


def test_without_a_buffer_the_count_of_the_trainer_is_used():
    trainer, rows = _trainer(), _rows()
    count = sum((r["labels"][:, 1:] != -100).sum() for r in rows)
    got = sum(trainer.compute_loss(1.0, x, num_items_in_batch = count) for x in rows)
    torch.testing.assert_close(got, _mean(rows))


def test_a_teacher_with_another_tokenizer_gives_the_mean_of_the_steps():
    trainer, rows = _trainer(teacher_tokenizer = object()), _rows()[:2]
    got = sum(trainer.compute_loss(1.0, x, num_items_in_batch = torch.tensor(9)) for x in rows)
    torch.testing.assert_close(got, sum(_mean([x]) for x in rows) / 2)
    trainer.current_gradient_accumulation_steps = 1
    torch.testing.assert_close(
        trainer.compute_loss(1.0, rows[0], num_items_in_batch = torch.tensor(9)), _mean(rows[:1])
    )


@pytest.mark.parametrize("written", [{"lmbda": 0.5}, {"seq_kd": True}])
def test_answers_written_step_by_step_give_the_mean_of_the_steps(written):
    trainer, rows = _trainer(**written), _rows()[:2]
    got = sum(trainer.compute_loss(1.0, x, num_items_in_batch = torch.tensor(99)) for x in rows)
    torch.testing.assert_close(got, sum(_mean([x]) for x in rows) / 2)


def test_evaluation_and_outputs_are_untouched():
    trainer, rows = _trainer(), _rows()
    assert torch.equal(trainer.compute_loss(1.0, rows[1]), _mean(rows[1:2]))
    assert trainer.compute_loss(1.0, rows[1], True, torch.tensor(7))[1] == "outputs"


@pytest.mark.parametrize("teacher_tokenizer", [None, object()])
def test_evaluation_with_a_count_does_not_use_the_last_update(teacher_tokenizer):
    rows = _rows()
    trainer = _trainer(_buffered_inputs = rows[:2], teacher_tokenizer = teacher_tokenizer)
    with torch.no_grad():
        assert rl._unsloth_gold_share(trainer, rows[2], torch.tensor(3)) is None


def test_a_short_prompt_beside_a_long_one_keeps_its_whole_answer():
    # TRL < 1.7 reads each row from the end of the longest prompt on.
    cut = TRL_LOSS.replace(
        'loss = inputs["value"][:, 1:][inputs["labels"][:, 1:] != -100].mean() * model',
        'prompt_lengths = inputs["prompts"].shape[1]\n'
        '        kept = inputs["labels"][:, prompt_lengths:] != -100\n'
        '        loss = inputs["value"][:, prompt_lengths:][kept].mean() * model',
    )
    assert "prompt_lengths" in cut
    rows = _rows()
    batch = {k: torch.cat([r[k] for r in rows]) for k in ("labels", "value")}
    batch["prompts"] = torch.zeros(4, 8, dtype = torch.long)
    loss = _trainer(source = cut).compute_loss(1.0, batch, num_items_in_batch = torch.tensor(13))
    torch.testing.assert_close(loss, _mean(rows))


def test_generate_labels_only_the_answers_of_left_padded_prompts():
    source = inspect.getsource(gold.GOLDTrainer.generate_on_policy_outputs)
    ns = dict(vars(gold))
    exec("class T:\n" + rl.gold_trainer_on_policy_labels("generate_on_policy_outputs", source), ns)
    trainer = ns["T"]()
    trainer.use_transformers_paged = False
    trainer._build_sequence_batch = getattr(gold.GOLDTrainer, "_build_sequence_batch", None)
    trainer.processing_class = types.SimpleNamespace(
        pad_token_id = 0, decode = lambda ids, **kwargs: list(ids)
    )
    prompts = torch.tensor([[0, 0, 0, 5], [1, 2, 3, 4]])
    written = torch.cat([prompts, torch.tensor([[6, 7], [8, 9]])], 1)
    model = types.SimpleNamespace(
        generate = lambda **kwargs: types.SimpleNamespace(sequences = written)
    )
    inputs = {"prompts": prompts, "prompt_attention_mask": (prompts != 0).long()}
    _, _, labels, asked, answers = trainer.generate_on_policy_outputs(model, inputs, None)
    assert labels.tolist() == [[-100] * 4 + [6, 7], [-100] * 4 + [8, 9]]
    assert asked == [[5], [1, 2, 3, 4]] and answers == [[6, 7], [8, 9]]


def test_a_trl_without_compute_loss_keeps_its_own_code():
    renamed = TRL_LOSS.replace("def compute_loss(", "def loss_of_step(")
    assert rl.gold_trainer_compute_loss("loss_of_step", renamed) == renamed
    assert rl.gold_trainer_compute_loss("compute_loss", renamed) == renamed


def test_trl_still_has_what_the_factor_reads():
    source = inspect.getsource(gold)
    assert all(
        x in source
        for x in (
            "self.use_uld_loss",
            "self.teacher_tokenizer",
            "self.lmbda = ",
            "self.seq_kd = ",
            "def compute_loss(",
        )
    )
    assert 'reduction="batchmean"' in source  # the mean over the answer tokens of a micro-batch


@pytest.mark.parametrize("counts_tp_once, factor", [(True, 2), (False, 4)])
def test_tensor_parallel_ranks_follow_the_trainer_count(counts_tp_once, factor):
    trainer, rows = _trainer(get_tp_size = lambda: 2), _rows()
    trainer.args.average_tokens_across_devices, trainer.accelerator.num_processes = True, 4
    trainer._get_num_items_in_batch = (
        (lambda: trainer.get_tp_size()) if counts_tp_once else (lambda: None)
    )
    assert rl._unsloth_gold_share(trainer, rows[1], 7).item() == factor
