# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
import gc
import pickle
import random
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

_spoof.apply()
import unsloth  # noqa: E402, F401, I001 -- before trl, which it patches

ROWS, STEPS, BATCH, ACCUMULATION = 3000, 3, 2, 2
PARTS = dict(instruction_part = "### Question:\n", response_part = "\n\n### Answer:\n")
_loaded = {}


def _model():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    if not _loaded:
        _loaded["tokenizer"] = AutoTokenizer.from_pretrained(
            "hf-internal-testing/tiny-random-LlamaForCausalLM"
        )
    torch.manual_seed(1)
    sizes = dict(hidden_size = 16, intermediate_size = 16, num_hidden_layers = 1, num_attention_heads = 2)
    model = LlamaForCausalLM(
        LlamaConfig(vocab_size = len(_loaded["tokenizer"]), num_key_value_heads = 2, **sizes)
    )
    model.max_seq_length = 80
    return get_peft_model(model, LoraConfig(r = 2, target_modules = ["q_proj"])), _loaded["tokenizer"]


def _text(i, answered = True):
    return (
        f"### Question:\nwhat is {i} plus {i % 7}?"
        + f"\n\n### Answer:\nit is {i + i % 7}, which is all there is to say about these numbers for as long as they stay the same."
        * answered
    )


def _dataset(unanswered = (), rows = ROWS):
    from datasets import Dataset
    return Dataset.from_dict(
        {
            "text": [_text(i, i not in unanswered) for i in range(rows)],
            "source": ["made up"] * rows,
        }
    )


def _trainer(
    monkeypatch,
    path,
    every_row,
    dataset = None,
    mask = True,
    eval_dataset = None,
    trainer = {},
    **options,
):
    from trl import SFTConfig, SFTTrainer

    from unsloth.chat_templates import train_on_responses_only
    from unsloth.models import _rows_a_run_reads as on_request

    monkeypatch.setattr(on_request, "_FEWEST_ROWS_SAVED", 2_000)
    monkeypatch.setenv("UNSLOTH_PREPARE_ALL_ROWS", "1" if every_row else "0")
    model, tokenizer = _model()
    options = {"max_steps": STEPS, "dataset_text_field": "text", "save_strategy": "no", **options}
    options = dict(
        output_dir = str(path),
        per_device_train_batch_size = BATCH,
        gradient_accumulation_steps = ACCUMULATION,
        logging_steps = 1,
        report_to = "none",
        optim = "sgd",
        learning_rate = 0.1,
        use_cpu = True,
        bf16 = False,
        fp16 = False,
        **options,
    )
    made = SFTTrainer(
        model = model,
        processing_class = tokenizer,
        train_dataset = _dataset() if dataset is None else dataset,
        eval_dataset = eval_dataset,
        args = SFTConfig(**options),
        **trainer,
    )
    made = train_on_responses_only(made, **PARTS) if mask else made
    # Read again when training starts.
    monkeypatch.setenv("UNSLOTH_PREPARE_ALL_ROWS", "0")
    return made


def _both(monkeypatch, tmp_path, **options):
    return [
        _trainer(monkeypatch, tmp_path / str(every_row), every_row, **options)
        for every_row in (False, True)
    ]


def _kind(trainer):
    return type(trainer.train_dataset).__name__


def _batches(trainer, count = STEPS * ACCUMULATION):
    batches = iter(trainer.get_train_dataloader())
    return [next(batches) for _ in range(count)]


def _same(ours, theirs):
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        assert a.keys() == b.keys()
        for name in a:
            assert (
                torch.equal(a[name], b[name]) if torch.is_tensor(a[name]) else a[name] == b[name]
            ), name
    return True


def _losses(trainer):
    return [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]


@pytest.mark.parametrize("mask", [True, False])
@pytest.mark.parametrize("options", [{}, {"max_length": 40}], ids = str)
def test_same_rows_and_losses(monkeypatch, tmp_path, capsys, mask, options):
    ours, theirs = _both(monkeypatch, tmp_path, mask = mask, **options)
    assert (_kind(ours), _kind(theirs)) == ("RowsOnRequest", "Dataset")
    assert ours.train_dataset[5] == theirs.train_dataset[5]
    assert ours.train_dataset.column_names == theirs.train_dataset.column_names
    assert ours.train_dataset.features == theirs.train_dataset.features
    if mask:
        assert set(ours.train_dataset[5]["labels"]) > {-100}
    capsys.readouterr()
    assert _same(_batches(ours), _batches(theirs))
    said = capsys.readouterr().out
    assert said.count("Unsloth: Prepared ") == 1 and "of the 3,000 rows" in said
    for _ in range(2):
        ours.train()
        theirs.train()
        assert _losses(ours) == _losses(theirs) != []
        assert _kind(ours) == "RowsOnRequest"


def test_the_rest_of_a_dataset(monkeypatch, tmp_path):
    lost = {700, 2999}
    ours, theirs = _both(monkeypatch, tmp_path, dataset = _dataset(lost))
    whole = theirs.train_dataset
    assert len(whole) == ROWS - len(lost)
    uses = [
        lambda d: len(d),
        lambda d: d.num_rows,
        lambda d: d.shape,
        lambda d: repr(d),
        lambda d: d[-1],
        lambda d: d[699:702]["labels"],
        lambda d: d[[3, 1, 2]],
        lambda d: d[1500],
        lambda d: list(d["input_ids"]),
        lambda d: list(d),
        lambda d: d.format,
        lambda d: d.select(range(3))[:],
        lambda d: d.filter(lambda row: len(row["input_ids"]) % 2)[:],
        lambda d: d.map(lambda row: {"size": len(row["input_ids"])})[:],
        lambda d: d.remove_columns("labels")[:],
        lambda d: d.with_format("torch")[0]["labels"].tolist(),
        lambda d: d.train_test_split(10, seed = 1)["test"][:],
        lambda d: pickle.loads(pickle.dumps(d))[:],
        lambda d: copy.deepcopy(d)[:],
        lambda d: d.to_list(),
    ]
    first = ours.train_dataset
    for use in uses:
        ours.train_dataset = type(first)(first._preparation, first._first)
        assert use(ours.train_dataset) == use(whole)
    ours.train_dataset.set_format("torch")
    assert ours.train_dataset[2]["labels"].tolist() == whole[2]["labels"]


def test_the_switch_can_be_set_after_construction(monkeypatch, tmp_path):
    ours, theirs = _both(monkeypatch, tmp_path)
    monkeypatch.setenv("UNSLOTH_PREPARE_ALL_ROWS", "1")
    assert _same(_batches(ours), _batches(theirs))
    assert _kind(ours) == "Dataset"


@pytest.mark.parametrize("mask", [True, False])
@pytest.mark.parametrize("read", [True, False])
def test_planning_a_run_on_a_card_prepares_no_more_rows(monkeypatch, tmp_path, mask, read):
    from unsloth.models import _utils
    from unsloth.models.float8_training import _longest_row_tokens
    from unsloth.utils.flash_impl import _mean_document_length

    lost = range(200, ROWS, 9)
    ours, theirs = _both(monkeypatch, tmp_path, dataset = _dataset(lost), mask = mask)
    if read:
        _batches(ours, 1)
    plans = []
    for trainer in (ours, theirs):
        rows = trainer.train_dataset
        longest, usual = _utils._known_row_tokens(trainer, BATCH, 2048)
        exact = _longest_row_tokens(rows, 80), _mean_document_length(rows), len(rows)
        plans.append((exact, usual, longest))
    assert plans[0][0] == plans[1][0]
    assert plans[0][1] == pytest.approx(plans[1][1], rel = 0.1)
    assert plans[1][2] <= plans[0][2] <= 80
    assert ours.train_dataset.num_rows == ROWS - len(lost) * mask
    assert _kind(ours) == "RowsOnRequest"


@pytest.mark.parametrize(
    "others", ["short", "long", "too much text", "normalizer", "NFKC", "over the limit"]
)
def test_the_planned_memory_fits_the_longest_row(monkeypatch, tmp_path, others):
    from datasets import Dataset
    from tokenizers import normalizers

    from unsloth.models import _rows_a_run_reads as on_request
    from unsloth.models._utils import _tokenized_row_lengths

    if others == "too much text":
        monkeypatch.setattr(on_request, "_BYTES_TO_COUNT", 10_000)
    texts = [
        f"row {i}" if others in ("short", "NFKC", "over the limit") else _text(i)
        for i in range(ROWS)
    ]
    for i in range(10, ROWS, 10):
        texts[i] = "ation" * 30 if others == "NFKC" else "please " * 60
    # Not the longest text, but the most tokens.
    texts[1235] = "\ufdfa" * 4 if others == "NFKC" else "0123456789" * 7
    if others == "over the limit":
        texts[1235] += " " + "please " * 49
    try:
        _loaded.clear()
        if others == "normalizer":
            backend = _model()[1].backend_tokenizer
            parts = [normalizers.Replace("7", "7 7 7 ")]
            parts += [backend.normalizer] if backend.normalizer else []
            backend.normalizer = normalizers.Sequence(parts)
        if others == "NFKC":
            _model()[1].backend_tokenizer.normalizer = normalizers.NFKC()
        ours, theirs = _both(
            monkeypatch,
            tmp_path,
            dataset = Dataset.from_dict({"text": texts}),
            mask = False,
        )
        planned, exact = (_tokenized_row_lengths(t.train_dataset).max() for t in (ours, theirs))
        assert _kind(ours) == "RowsOnRequest"
        assert planned == (80 if others in ("too much text", "normalizer") else exact)
        assert exact > 63
    finally:
        _loaded.clear()


def test_iterating_reads_the_first_rows_only(monkeypatch, tmp_path):
    ours, theirs = _both(monkeypatch, tmp_path)
    for i, (a, b) in enumerate(zip(ours.train_dataset, theirs.train_dataset)):
        assert a == b
        if i == 1000:
            assert _kind(ours) == "RowsOnRequest"
            break
    assert _kind(ours) == "RowsOnRequest"


def _with_long_questions(rows):
    from datasets import Dataset

    texts = [_text(i) for i in range(ROWS)]
    for i in rows:
        texts[i] = texts[i].replace("what", "please " * 90 + "what")
    for i in range(150, ROWS, 90):
        texts[i] = texts[i].replace("what", "unbelievably " * 6 + "what")
    return Dataset.from_dict({"text": texts})


@pytest.mark.parametrize("kind", ["no answer", "cut before the answer", "picked rows"])
def test_the_text_tells_which_rows_are_dropped(monkeypatch, tmp_path, capsys, kind):
    lost = range(200, ROWS, 9)
    rows = _dataset(lost) if kind == "no answer" else _with_long_questions(lost)
    if kind == "picked rows":
        rows = rows.select([*range(150), *range(ROWS - 1, 149, -1)])
    ours, theirs = _both(monkeypatch, tmp_path, dataset = rows)
    capsys.readouterr()
    assert _same(_batches(ours, 40), _batches(theirs, 40))
    assert f"Left out {len(lost)} without an answer" in capsys.readouterr().out
    assert _kind(ours) == "RowsOnRequest"
    ours.train()
    theirs.train()
    assert _losses(ours) == _losses(theirs) != []
    assert len(ours.train_dataset) == len(theirs.train_dataset) == ROWS - len(lost)


@pytest.mark.parametrize("kind", ["many", "the text does not tell"])
def test_all_rows_are_prepared_if_that_is_needed(monkeypatch, tmp_path, kind):
    if kind == "many":
        rows = _dataset(range(200, ROWS, 3))
    else:
        rows = _dataset().map(
            lambda row, i: {
                "text": row["text"].replace("\n\n### Answer:\n", " ### Answer:")
                if i > 200 and i % 3 == 0
                else row["text"]
            },
            with_indices = True,
        )
    ours, theirs = _both(monkeypatch, tmp_path, dataset = rows)
    assert _kind(ours) == "RowsOnRequest"
    assert _same(_batches(ours), _batches(theirs))
    assert _kind(ours) == "Dataset" and len(ours.train_dataset) < ROWS - 900


def test_masking_after_the_loader_was_used(monkeypatch, tmp_path):
    from unsloth.chat_templates import train_on_responses_only

    ours, theirs = _both(monkeypatch, tmp_path, dataset = _dataset(range(200, ROWS, 9)), mask = False)
    assert _same(_batches(ours), _batches(theirs))
    monkeypatch.setenv("UNSLOTH_PREPARE_ALL_ROWS", "0")
    ours, theirs = (train_on_responses_only(trainer, **PARTS) for trainer in (ours, theirs))
    assert _kind(ours) == "RowsOnRequest"
    assert _same(_batches(ours), _batches(theirs))


def test_a_dropped_row_at_the_start_prepares_all_of_them(monkeypatch, tmp_path):
    ours, theirs = _both(monkeypatch, tmp_path, dataset = _dataset([7]))
    assert _kind(ours) == "Dataset"
    assert ours.train_dataset[:] == theirs.train_dataset[:]


def test_eval_rows_are_masked_too(monkeypatch, tmp_path):
    for eval_dataset in (_dataset(rows = 20), {"train": _dataset(rows = 20), "b": _dataset(rows = 5)}):
        ours, theirs = _both(monkeypatch, tmp_path, eval_dataset = eval_dataset)
        assert _kind(ours) == "RowsOnRequest"
        a, b = ours.eval_dataset, theirs.eval_dataset
        if isinstance(eval_dataset, dict):
            assert all(a[name][:] == b[name][:] for name in eval_dataset)
        else:
            assert a[:] == b[:] and "labels" in a.column_names


def test_max_steps_changed_after_construction(monkeypatch, tmp_path):
    ours, theirs = _both(monkeypatch, tmp_path)
    for steps, kind in ((5, "RowsOnRequest"), (200, "Dataset")):
        ours.args.max_steps = theirs.args.max_steps = steps
        assert _same(_batches(ours, steps * ACCUMULATION), _batches(theirs, steps * ACCUMULATION))
        assert _kind(ours) == kind


def test_reading_past_the_run(monkeypatch, tmp_path):
    ours, theirs = _both(monkeypatch, tmp_path)
    assert _same(_batches(ours, 200), _batches(theirs, 200))
    assert _kind(ours) == "RowsOnRequest"


@pytest.mark.parametrize("mask", [True, False])
@pytest.mark.parametrize("train", [True, False])
def test_kept_rows_do_not_keep_the_model(monkeypatch, tmp_path, mask, train):
    from transformers import DataCollatorForSeq2Seq

    ours, theirs = [
        _trainer(
            monkeypatch,
            tmp_path / str(every_row),
            every_row,
            mask = mask,
            trainer = dict(data_collator = DataCollatorForSeq2Seq(_model()[1], model = _model()[0])),
        )
        for every_row in (False, True)
    ]
    assert _kind(ours) == "RowsOnRequest"
    if train:
        ours.train()
    held = weakref.ref(ours), weakref.ref(ours.model), weakref.ref(ours.data_collator)
    rows, expected = ours.train_dataset, theirs.train_dataset
    del ours, theirs
    gc.collect()
    assert [thing() for thing in held] == [None, None, None]
    assert rows[ROWS - 1] == expected[ROWS - 1]
    assert rows.column_names == expected.column_names and rows[:] == expected[:]


def test_an_error_past_the_run_tells_the_way_out(monkeypatch, tmp_path):
    ours = _trainer(monkeypatch, tmp_path, False)
    batches = iter(ours.get_train_dataloader())
    next(batches)

    def fail(*_):
        raise ValueError("a row that cannot be read")

    monkeypatch.setattr(type(ours.train_dataset._preparation), "some", fail)
    with pytest.raises(RuntimeError, match = "UNSLOTH_PREPARE_ALL_ROWS=1") as told:
        list(batches)
    assert isinstance(told.value.__cause__, ValueError)


def test_max_steps_raised_by_a_callback(monkeypatch, tmp_path):
    from transformers import TrainerCallback

    class Longer(TrainerCallback):
        def on_step_end(self, args, state, control, **_):
            state.max_steps = 20

    ours, theirs = _both(monkeypatch, tmp_path)
    for trainer in (ours, theirs):
        trainer.add_callback(Longer())
        trainer.train()
    assert _losses(ours) == _losses(theirs) and len(_losses(ours)) == 20


def test_no_new_reference_cycle(monkeypatch, tmp_path):
    trainer = _trainer(monkeypatch, tmp_path, False)
    held = [cell.cell_contents for cell in vars(trainer)["get_train_dataloader"].__closure__]
    assert not any(x is trainer or getattr(x, "__self__", None) is trainer for x in held)
    assert not any(x is trainer for x in gc.get_referrers(trainer.train_dataset._preparation))


def test_random_numbers_are_as_before(monkeypatch, tmp_path):
    def state():
        return torch.get_rng_state().tolist(), random.getstate(), str(np.random.get_state())

    seen = []
    for every_row in (False, True):
        random.seed(5)
        np.random.seed(5)
        torch.manual_seed(5)
        trainer = _trainer(monkeypatch, tmp_path / str(every_row), every_row)
        states, loss = [state()], trainer.compute_loss
        trainer.compute_loss = lambda *a, loss = loss, states = states, **k: (
            states.append(state()),
            loss(*a, **k),
        )[1]
        trainer.train()
        seen.append([*states, state()])
    assert len(seen[0]) == STEPS * ACCUMULATION + 2
    assert seen[0] == seen[1]


def test_resume_reads_the_same_rows(monkeypatch, tmp_path):
    import peft
    from transformers import Trainer

    monkeypatch.setattr(peft.peft_model, "infer_device", lambda: "cpu")
    monkeypatch.setattr(peft.utils.save_and_load, "infer_device", lambda: "cpu")
    monkeypatch.setattr(Trainer, "_save_rng_state", lambda *_: None)
    monkeypatch.setattr(Trainer, "_load_rng_state", lambda *_: None)
    seen = []
    for every_row in (False, True):
        for resume in (None, True):
            trainer = _trainer(
                monkeypatch,
                tmp_path / str(every_row),
                every_row,
                save_strategy = "steps",
                save_steps = 2,
                max_steps = 4,
            )
            collate, read = trainer.data_collator, []
            trainer.data_collator = lambda rows, collate = collate, read = read: (
                read.append([row["input_ids"] for row in rows]),
                collate(rows),
            )[1]
            trainer.train(
                resume_from_checkpoint = resume and str(tmp_path / str(every_row) / "checkpoint-2")
            )
            assert (_kind(trainer) == "Dataset") is every_row
            seen.append((read, _losses(trainer)))
    assert seen[0] == seen[2] and seen[1] == seen[3]
    assert seen[1][0][:4] == seen[0][0][4:8]


def _change(tokenizer, what):
    from tokenizers import normalizers
    if what == "template":
        tokenizer.chat_template, tokenizer.eos_token = "{{ bos_token }}", "a"
    elif what == "bos":
        tokenizer.add_bos_token = False
    elif what == "added token":
        tokenizer.add_tokens(["plus"])
    else:
        tokenizer.backend_tokenizer.normalizer = normalizers.Lowercase()


@pytest.mark.parametrize("what", ["template", "bos", "added token", "normalizer"])
def test_the_tokenizer_can_change_before_training(monkeypatch, tmp_path, what):
    got = []
    try:
        for every_row in (False, True):
            _loaded.clear()
            trainer = _trainer(monkeypatch, tmp_path / str(every_row), every_row)
            _change(_loaded["tokenizer"], what)
            got.append((_batches(trainer), trainer.train_dataset[:]))
        assert _same(got[0][0], got[1][0]) and got[0][1] == got[1][1]
    finally:
        _loaded.clear()


LONG_MARKER = "### Question that the answer below has to complete in a few words:\n"
NO_ANSWER = {"empty answer": 160, "long marker": 160, "cut marker": 47}


def _odd_text(kind, i):
    question, answer = PARTS["instruction_part"], PARTS["response_part"]
    if kind == "quoted":
        return f"{question}why x{answer}\n\n\n is there" + " word" * 90 + f"{answer}it is {i}"
    if kind in NO_ANSWER:
        return f"{question}what is {i}?{answer}{question}" + "word " * 90
    letters = "\u0e01\u0e02\u0e04\u0e07" if kind == "thai" else "QXZJKVWqxzjkvw"
    draw = random.Random(i)
    long = "".join(draw.choice(letters) for _ in range(draw.randrange(5, 120)))
    return f"{question}{long}{answer}it is {i}"


@pytest.mark.parametrize(
    "kind",
    ["quoted", "empty answer", "long marker", "cut marker", "letters", "thai", "normalizer"],
)
def test_rows_that_only_masking_can_judge(monkeypatch, tmp_path, kind):
    from datasets import Dataset
    from tokenizers import normalizers

    question = PARTS["instruction_part"]
    if kind in NO_ANSWER:
        # Without the newlines the masker does not see a marker that follows an empty answer.
        question = "\n\n" + (question if kind == "empty answer" else LONG_MARKER)
        monkeypatch.setitem(PARTS, "instruction_part", question)
    texts = [_text(i).replace("### Question:\n", question) for i in range(ROWS)]
    for i in range(200, ROWS, 40):
        texts[i] = _odd_text(kind, i)
    try:
        _loaded.clear()
        backend = _model()[1].backend_tokenizer
        if kind == "normalizer":
            parts = [normalizers.Replace("q", "zqzqzqzq")]
            parts += [backend.normalizer] if backend.normalizer else []
            backend.normalizer = normalizers.Sequence(parts)
        ours, theirs = _both(
            monkeypatch,
            tmp_path,
            dataset = Dataset.from_dict({"text": texts}),
            max_length = NO_ANSWER.get(kind, 64),
        )
        assert _kind(ours) == "RowsOnRequest"
        kept = ours.train_dataset._preparation.rows_to_train_on()
        assert len(kept) == len(theirs.train_dataset)
        if kind in NO_ANSWER:
            assert (len(kept) < ROWS) == (kind != "cut marker")
        assert _same(_batches(ours, 40), _batches(theirs, 40))
    finally:
        _loaded.clear()


@pytest.mark.parametrize(
    "options",
    [
        {"seed": 7},
        {"seed": 7, "data_seed": 11},
        {"accelerator_config": {"dispatch_batches": True}},
        {"accelerator_config": {"split_batches": True}},
        {"accelerator_config": {"use_seedable_sampler": False}},
        {"dataloader_drop_last": True},
    ],
    ids = str,
)
def test_other_orders_and_loaders(monkeypatch, tmp_path, options):
    ours, theirs = _both(monkeypatch, tmp_path, dataset = _dataset(range(200, ROWS, 9)), **options)
    assert _kind(ours) == "RowsOnRequest"
    for trainer in (ours, theirs):
        torch.manual_seed(3)
        trainer.train()
    assert _losses(ours) == _losses(theirs) != []


def test_a_sampler_given_after_construction(monkeypatch, tmp_path):
    from torch.utils.data import WeightedRandomSampler

    ours, theirs = _both(monkeypatch, tmp_path)
    for trainer in (ours, theirs):
        trainer._get_train_sampler = lambda *_: WeightedRandomSampler(
            [1.0] * ROWS, ROWS, generator = torch.Generator().manual_seed(5)
        )
    assert _same(_batches(ours), _batches(theirs))
    assert _kind(ours) == "Dataset"


def test_special_tokens_added_to_some_rows_only(monkeypatch, tmp_path):
    bos = _model()[1].bos_token
    rows = _dataset().map(
        lambda row, i: {"text": bos * (i % 3 == 1) + row["text"]}, with_indices = True
    )
    ours, theirs = _both(monkeypatch, tmp_path, dataset = rows)
    assert _kind(ours) == "RowsOnRequest"
    assert _same(_batches(ours), _batches(theirs))


def test_the_dataset_can_change_after_construction(monkeypatch, tmp_path):
    rows = _dataset()
    ours, theirs = _both(monkeypatch, tmp_path, dataset = rows)
    rows.set_transform(lambda batch: {"text": ["changed"] * len(batch["text"])})
    assert _same(_batches(ours), _batches(theirs))
    ours.train_dataset = theirs.train_dataset = theirs.train_dataset.select(range(50, 90))
    assert _same(_batches(ours), _batches(theirs))


class _OwnLoader:
    def get_train_dataloader(self):
        return super().get_train_dataloader()


@pytest.mark.parametrize(
    "case",
    [
        "epochs",
        "many steps",
        "few rows",
        "packing",
        "formatting_func",
        "prompt",
        "messages",
        "format",
        "missing text",
        "images",
        "by length",
        "sampler",
        "own loader",
        "own loss",
        "workers",
        "unknown field",
        "slow tokenizer",
    ],
)
def test_every_row_is_prepared_as_before(monkeypatch, tmp_path, case):
    from datasets import Dataset
    from trl import SFTTrainer

    rows, options = _dataset(), dict(mask = False)
    if case == "epochs":
        options["max_steps"] = -1
    elif case == "many steps":
        options["max_steps"] = 200
    elif case == "few rows":
        rows = rows.select(range(1500))
    elif case == "packing":
        options["packing"] = True
    elif case == "formatting_func":
        options["trainer"] = dict(formatting_func = lambda row: row["source"])
    elif case == "prompt":
        rows = Dataset.from_dict({"prompt": ["Hello"] * ROWS, "completion": [" there"] * ROWS})
    elif case == "messages":
        chat = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "there"}]
        rows = Dataset.from_dict({"messages": [chat] * ROWS})
        _model()[1].chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    elif case == "format":
        rows = rows.with_format(None, columns = ["text"])
    elif case == "missing text":
        rows = Dataset.from_dict({"text": [_text(1)] * (ROWS - 1) + [None]})
        with pytest.raises(Exception):
            _trainer(monkeypatch, tmp_path, True, dataset = rows, **options)
        with pytest.raises(Exception):
            _trainer(monkeypatch, tmp_path, False, dataset = rows, **options)
        return
    elif case == "images":
        rows, seen = rows.add_column("images", [[]] * ROWS), []
        for every_row in (True, False):
            try:
                trainer = _trainer(monkeypatch, tmp_path, every_row, dataset = rows, **options)
                seen.append(trainer.train_dataset[:])
            except ValueError as error:
                seen.append(str(error))
        assert seen[0] == seen[1] and (type(seen[0]) is dict or "vision" in seen[0])
        return
    elif case == "by length":
        from trl import SFTConfig
        by_name = "train_sampling_strategy" in SFTConfig.__dataclass_fields__
        options.update(train_sampling_strategy = "group_by_length") if by_name else options.update(
            group_by_length = True
        )
    elif case == "sampler":
        monkeypatch.setattr(SFTTrainer, "_get_train_sampler", lambda self, *_: None, raising = False)
    elif case == "own loader":
        monkeypatch.setattr("trl.SFTTrainer", type("Mine", (_OwnLoader, SFTTrainer), {}))
    elif case == "own loss":
        monkeypatch.setattr("trl.SFTTrainer", type("Mine", (SFTTrainer,), {}))
    elif case == "workers":
        options["dataloader_num_workers"] = 2
    elif case == "unknown field":
        rows._field_of_a_later_datasets = None
    elif case == "slow tokenizer":
        from unsloth.models import _rows_a_run_reads
        def no_backend(backend):
            raise AttributeError("a slow tokenizer has none")

        monkeypatch.setattr(_rows_a_run_reads, "_own_backend", no_backend)
    trainer = _trainer(monkeypatch, tmp_path, False, dataset = rows, **options)
    assert _kind(trainer) == "Dataset"


def test_reasoning_left_out_of_other_answers(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from unsloth.models._rows_a_run_reads import _no_reasoning_to_leave_out

    preparation = _trainer(monkeypatch, tmp_path, False, mask = False).train_dataset._preparation
    for masker, plain in (
        (SimpleNamespace(), True),
        (SimpleNamespace(finds_lost_reasoning = False), True),
        (SimpleNamespace(finds_lost_reasoning = True), False),
        (SimpleNamespace(finds_lost_reasoning = True, reasoning_opener = "<think>"), True),
        (SimpleNamespace(finds_lost_reasoning = True, reasoning_opener = "what is 2999 plus"), False),
    ):
        assert _no_reasoning_to_leave_out(masker, preparation) is plain


@pytest.mark.parametrize("long", ["question", "answer"])
def test_a_tokenizer_that_cuts_at_the_start(monkeypatch, tmp_path, long):
    from datasets import Dataset

    texts = [_text(i) for i in range(ROWS)]
    for i in range(200, ROWS, 9):
        texts[i] = (
            texts[i].replace("what", "please " * 120 + "what")
            if long == "question"
            else texts[i] + " word" * 120
        )
    try:
        _loaded.clear()
        _model()[1].truncation_side = "left"
        ours, theirs = _both(
            monkeypatch, tmp_path, dataset = Dataset.from_dict({"text": texts}), max_length = 60
        )
        assert len(ours.train_dataset) == len(theirs.train_dataset)
        assert _same(_batches(ours, 40), _batches(theirs, 40))
    finally:
        _loaded.clear()


@pytest.mark.parametrize("side", ["right", "left"])
def test_a_processor_whose_tokenizer_cuts_at_the_start(monkeypatch, tmp_path, side):
    from unsloth.chat_templates import train_on_responses_only
    class Processor:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def __call__(self, *args, **kwargs):
            return self.tokenizer(*args, **kwargs)

        def __getattr__(self, name):
            if name in ("tokenizer", "truncation_side") or name.startswith("__"):
                raise AttributeError(name)
            return getattr(self.tokenizer, name)

    try:
        _loaded.clear()
        trainer = _trainer(monkeypatch, tmp_path, False, mask = False)
        preparation = trainer.train_dataset._preparation
        preparation.tokenizer = Processor(preparation.tokenizer)
        preparation.tokenizer.tokenizer.truncation_side = side
        train_on_responses_only(trainer, **PARTS)
        assert _kind(trainer) == ("RowsOnRequest" if side == "right" else "Dataset")
    finally:
        _loaded.clear()


def test_the_template_of_the_maskers_tokenizer_is_in_the_key(monkeypatch, tmp_path):
    from unsloth.chat_templates import train_on_responses_only
    keys = []
    try:
        for template in (None, "{{ bos_token }}"):
            _loaded.clear()
            trainer = _trainer(monkeypatch, tmp_path, False, mask = False)
            trainer.processing_class.chat_template = template
            train_on_responses_only(trainer, **PARTS)
            assert _kind(trainer) == "RowsOnRequest"
            keys.append(trainer.train_dataset._preparation.asked)
        assert keys[0] != keys[1]
    finally:
        _loaded.clear()


def _count(monkeypatch):
    """The batches of texts searched for an answer, and the lots of rows prepared."""
    from unsloth.models import _rows_a_run_reads as on_request

    searched, prepared = [], []
    search, some = on_request._SureAnswers.__call__, on_request._Preparation.some

    def count_search(self, batch):
        searched.append(len(batch["text"]))
        return search(self, batch)

    def count_some(self, rows):
        prepared.append(len(rows))
        return some(self, rows)

    monkeypatch.setattr(on_request._SureAnswers, "__call__", count_search)
    monkeypatch.setattr(on_request._Preparation, "some", count_some)
    return searched, prepared


def _from_disk(monkeypatch, path, dataset):
    import datasets

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", str(path / "cache"))
    if dataset is not None:  # else the file of the run before
        dataset.to_parquet(str(path / "rows.parquet"))
    return datasets.load_dataset("parquet", data_files = str(path / "rows.parquet"), split = "train")


LOST = range(200, ROWS, 9)


@pytest.mark.parametrize(
    "change", [None, "tokenizer", "template", "marker", "max_length", "dataset", "masker"]
)
def test_the_next_run_finds_the_search_on_the_disk(monkeypatch, tmp_path, change):
    from unsloth.models import _rows_a_run_reads as on_request

    searched, _ = _count(monkeypatch)
    got, counted, count = [], [], on_request._TokenCounts.__call__

    def count_tokens(self, batch):
        counted.append(len(batch["text"]))
        return count(self, batch)

    monkeypatch.setattr(on_request._TokenCounts, "__call__", count_tokens)
    try:
        for run in range(2):
            _loaded.clear()
            tokenizer, options, rows = _model()[1], {}, None if run else _dataset(LOST)
            if run and change == "tokenizer":
                tokenizer.add_tokens(["plus"])
            elif run and change == "template":
                tokenizer.chat_template = "{{ bos_token }}"
            elif run and change == "marker":
                monkeypatch.setitem(PARTS, "instruction_part", "### Question:\nwhat")
            elif run and change == "max_length":
                options = {"max_length": 70}
            elif run and change == "dataset":
                rows = _dataset(range(201, ROWS, 9))
            elif run and change == "masker":
                monkeypatch.setenv("UNSLOTH_TRAIN_ALL_ANSWERS", "1")
            dataset = _from_disk(monkeypatch, tmp_path, rows)
            trainer = _trainer(monkeypatch, tmp_path, False, dataset = dataset, **options)
            searched.clear(), counted.clear()
            got.append(_batches(trainer))
            longest = trainer.train_dataset._unsloth_token_lengths().max()
            assert _kind(trainer) == "RowsOnRequest"
            # One look at some rows, and the whole dataset in one batch.
            new = not run or change is not None
            assert searched == [on_request._ROWS_TO_LOOK_AT, ROWS] * new
            if not run or change is None:
                assert bool(counted) is new
        theirs = _trainer(monkeypatch, tmp_path, True, dataset = dataset, **options)
        assert _same(got[1], _batches(theirs))
        assert longest >= max(map(len, theirs.train_dataset["input_ids"]))
    finally:
        _loaded.clear()


@pytest.mark.parametrize(
    "change", ["newline", "zoo", "zoo's chat stops", "switch", "found in the template"]
)
def test_a_change_that_masks_other_rows_searches_again(monkeypatch, tmp_path, change):
    import unsloth_zoo.chat_stops as stops
    import unsloth_zoo.dataset_utils as zoo

    texts = [_text(i) for i in range(ROWS)]
    texts[150] = texts[150].replace("\n\n### Answer:\n", "\n### Answer:\n")
    rows = _dataset().remove_columns("text").add_column("text", texts)
    searched, _ = _count(monkeypatch)
    for run in range(2):
        if change == "newline":
            monkeypatch.setitem(PARTS, "response_part", "\n" * (run + 1) + "### Answer:\n")
        elif run and change.startswith("zoo"):
            module = zoo if change == "zoo" else stops
            newer = tmp_path / "newer.py"
            newer.write_bytes(
                Path(module.__file__).read_bytes() + b"\n# a repair of the same version\n"
            )
            monkeypatch.setattr(module, "__file__", str(newer))
        elif run and change == "switch":
            monkeypatch.setenv("UNSLOTH_TRAIN_GPT_OSS_REASONING", "0")
        elif run and change == "found in the template":
            found = tuple(PARTS.values())
            monkeypatch.setattr(zoo, "get_chat_template_parts", lambda *args, **kwargs: found)
            monkeypatch.setattr(sys.modules[__name__], "PARTS", {})
        dataset = _from_disk(monkeypatch, tmp_path, None if run else rows)
        ours, theirs = (
            _trainer(monkeypatch, tmp_path, every, dataset = dataset) for every in (False, True)
        )
        searched.clear()
        assert _same(_batches(ours), _batches(theirs))
        assert len(ours.train_dataset) == len(theirs.train_dataset)
        assert _kind(ours) == "RowsOnRequest" and searched


@pytest.mark.parametrize("file", [None, "packages.zip/unsloth_zoo/dataset_utils.py"])
def test_masking_code_that_cannot_be_read_prepares_every_row(monkeypatch, tmp_path, file):
    import unsloth_zoo.dataset_utils as zoo

    monkeypatch.setattr(zoo, "__file__", file and str(tmp_path / file))
    rows = {"dataset": _dataset(LOST), "eval_dataset": {"some": _dataset({1}, 20)}}
    ours, theirs = _both(monkeypatch, tmp_path, **rows)
    assert _kind(ours) == "Dataset" and ours.train_dataset[:] == theirs.train_dataset[:]
    assert ours.eval_dataset["some"][:] == theirs.eval_dataset["some"][:]


@pytest.mark.parametrize("ties, limit", [(100, 80), (200, 80), (200, 66)])
def test_the_longest_row_among_many_of_its_length(monkeypatch, tmp_path, ties, limit):
    from datasets import Dataset

    texts = ["hi"] * ROWS
    texts[:ties] = ["<s>" + "1" * 63 + "</s>"] * ties
    texts[1235] = "1" * 64
    rows = Dataset.from_dict({"text": texts})
    ours, theirs = _both(monkeypatch, tmp_path, dataset = rows, mask = False, max_length = limit)
    planned = ours.train_dataset._unsloth_token_lengths().max()
    exact = max(map(len, theirs.train_dataset["input_ids"]))
    assert _kind(ours) == "RowsOnRequest" and exact == min(67, limit)
    assert exact <= planned <= min(exact + 8, limit)


def test_a_cache_folder_that_cannot_be_written(monkeypatch, tmp_path):
    import datasets.arrow_dataset

    dataset = _from_disk(monkeypatch, tmp_path, _dataset(LOST))
    theirs = _batches(_trainer(monkeypatch, tmp_path, True, dataset = dataset))
    trainer = _trainer(monkeypatch, tmp_path, False, dataset = dataset)
    refused = []

    def refuse(*args, **kwargs):
        refused.append(kwargs.get("dir") or args)
        raise PermissionError("read-only")

    monkeypatch.setattr(datasets.arrow_dataset.tempfile, "NamedTemporaryFile", refuse)
    assert _same(_batches(trainer), theirs)
    assert refused and _kind(trainer) == "RowsOnRequest"


def test_a_second_training_prepares_nothing(monkeypatch, tmp_path):
    searched, prepared = _count(monkeypatch)
    trainer = _trainer(monkeypatch, tmp_path, False, dataset = _dataset(LOST))
    first = _batches(trainer)
    assert searched and prepared
    searched.clear(), prepared.clear()
    assert _same(first, _batches(trainer))
    assert not searched and not prepared


def _bytes_and(*merges):
    """A tokenizer of bytes and these merges."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    pieces = [*sorted(pre_tokenizers.ByteLevel.alphabet()), *map("".join, merges)]
    backend = Tokenizer(models.BPE({piece: i for i, piece in enumerate(pieces)}, list(merges)))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False, use_regex = False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object = backend, bos_token = "<s>", eos_token = "</s>", pad_token = "</s>"
    )


@pytest.mark.parametrize(
    "space, past_the_word", [("", False), (" ", False), ("\n", False), ("", True)]
)
def test_a_marker_in_one_token_with_the_first_word(monkeypatch, tmp_path, space, past_the_word):
    """As in "### Response:YES" with Llama 3: no token begins with ":Y", so one letter of the answer tells nothing."""
    from datasets import Dataset

    marker = {"": ":", " ": "\u0120", "\n": "\u010a"}[space]
    merges = [("Y", "E"), ("YE", "S"), (marker, "YES")]
    if past_the_word:  # as SuperBPE does
        merges[2:] = [("YES", "\u0120"), (marker, "YES\u0120")]
    monkeypatch.setitem(_loaded, "tokenizer", _bytes_and(*merges))
    monkeypatch.setitem(PARTS, "response_part", "\n### Answer:" + space)
    lost = range(200, ROWS, 9)
    texts = [
        f"### Question:\n{i}?\n### Answer:{space}{'YES' if i in lost else 'Yes'} it is"
        for i in range(ROWS)
    ]
    ours, theirs = _both(
        monkeypatch, tmp_path, dataset = Dataset.from_dict({"text": texts}), max_length = 80
    )
    assert _kind(ours) == "RowsOnRequest"
    assert len(ours.train_dataset) == len(theirs.train_dataset) < ROWS
    assert _same(_batches(ours, 40), _batches(theirs, 40))


@pytest.mark.parametrize("case", ["token", "token in a longer one", "single word"])
def test_a_marker_after_a_token(monkeypatch, tmp_path, case):
    from datasets import Dataset
    from tokenizers import AddedToken

    from unsloth.models import _rows_a_run_reads as on_request

    question, answer, end = "<|role|>question\n", "<|role|>answer\n", "<|end|>"
    monkeypatch.setitem(PARTS, "instruction_part", question)
    monkeypatch.setitem(PARTS, "response_part", answer)
    texts = [f"{question}what is {i} plus {i % 7}?{end}\n" for i in range(ROWS)]
    texts = [f"{text}{answer}it is {i + i % 7}{end}\n" for i, text in enumerate(texts)]
    for i in range(200, ROWS, 40):
        # Quoted markers are no answers, and some of these rows have none.
        quoted = f"{question}why say{' ' * (i % 3)}{answer}now {i}?{end}\n"
        texts[i] = quoted + f"{answer}no{end}\n" * (i % 80 == 0)
    try:
        _loaded.clear()
        tokens = [AddedToken("<|role|>", normalized = False)]
        tokens.append(AddedToken(end, normalized = False, single_word = case == "single word"))
        if case == "token in a longer one":
            tokens.append(AddedToken("5?<|end|>", normalized = False))
        _model()[1].add_tokens(tokens, special_tokens = True)
        ours, theirs = _both(monkeypatch, tmp_path, dataset = Dataset.from_dict({"text": texts}))
        assert _kind(ours) == "RowsOnRequest"
        search = on_request._SureAnswers(ours.train_dataset._preparation)
        assert (search._token_at_the_end("what?<|end|>") == end) is (case == "token")
        assert _same(_batches(ours), _batches(theirs))
        kept = ours.train_dataset._preparation.rows_to_train_on()
        assert len(kept) == len(theirs.train_dataset) < ROWS
    finally:
        _loaded.clear()


@pytest.mark.parametrize("case", ["second turn", "third turn", "marker in the system turn"])
def test_an_answer_past_the_limit_does_not_keep_the_row(monkeypatch, tmp_path, case):
    """The first answer is empty and the next one is cut off: the row has nothing to train on."""
    from datasets import Dataset

    monkeypatch.setitem(_loaded, "tokenizer", _bytes_and())
    question, answer = PARTS["instruction_part"], PARTS["response_part"]
    texts = [f"{question}sum {i}{answer}it is {i}" for i in range(ROWS)]
    empty = f"{question}What is the next question on file?{answer}"
    more = {
        "second turn": f"{question}next?{answer}five",
        "third turn": f"{question}a{answer}{question}b{answer}five",
        "marker in the system turn": f"{question}What is the next question on this file?{answer}five",
    }[case]
    if case == "marker in the system turn":
        empty = f"Write it after{answer}"
    lost = range(200, ROWS, 9)
    for i in lost:
        texts[i] = empty + more
    texts[150] = f"{question}a{answer}{question}b{answer}c"  # here the second answer fits
    ours, theirs = _both(
        monkeypatch, tmp_path, dataset = Dataset.from_dict({"text": texts}), max_length = 80
    )
    assert _kind(ours) == "RowsOnRequest"
    assert _same(_batches(ours, 40), _batches(theirs, 40))
    kept = ours.train_dataset._preparation.rows_to_train_on()
    assert len(kept) == len(theirs.train_dataset) == ROWS - len(lost)
    assert 150 in kept


@pytest.mark.parametrize(
    "question, answer, turns",
    [
        (
            "### Question:\n",
            "\n### Answer:\n",
            ["a", "", "What is the next question on this file?"],
        ),
        # The marker of the third question is only partly seen with the first answer.
        ("\nUser:", "\nAssistant:", ["a", "What is the next one on this list?", "And which one?"]),
    ],
    ids = ["empty question", "two empty answers"],
)
def test_a_later_empty_answer_does_not_keep_the_row(monkeypatch, tmp_path, question, answer, turns):
    from datasets import Dataset
    from tokenizers import pre_tokenizers

    tokenizer = _bytes_and(("\u010a", "\u010a"))
    # As GPT-2 does: two newlines are one token at the end of a text, but not before a word.
    tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    monkeypatch.setitem(_loaded, "tokenizer", tokenizer)
    monkeypatch.setitem(PARTS, "instruction_part", question)
    monkeypatch.setitem(PARTS, "response_part", answer)
    texts = [f"{question}sum {i}{answer}it is {i}" for i in range(ROWS)]
    lost = range(200, ROWS, 9)
    for i in lost:
        texts[i] = "".join(question + turn + answer for turn in turns) + "five"
    ours, theirs = _both(
        monkeypatch, tmp_path, dataset = Dataset.from_dict({"text": texts}), max_length = 80
    )
    assert _kind(ours) == "RowsOnRequest"
    kept = ours.train_dataset._preparation.rows_to_train_on()
    assert len(kept) == len(theirs.train_dataset) == ROWS - len(lost)
    assert _same(_batches(ours, 40), _batches(theirs, 40))
