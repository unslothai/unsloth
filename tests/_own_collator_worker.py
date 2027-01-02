# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
from pathlib import Path

import pytest
import torch
from transformers import DataCollatorForLanguageModeling, DataCollatorForSeq2Seq

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()

ANSWER = " It is"


def _mask_question(tokenizer, ids):
    start = tokenizer(ANSWER)["input_ids"]
    at = next(i for i in range(len(ids)) if ids[i : i + len(start)] == start)
    return [-100] * at + ids[at:]


class AnswersOnly(DataCollatorForSeq2Seq):
    def __call__(
        self,
        features,
        return_tensors = None,
    ):
        rows = [
            {
                "input_ids": list(row["input_ids"]),
                "attention_mask": [1] * len(row["input_ids"]),
                "labels": _mask_question(self.tokenizer, list(row["input_ids"])),
            }
            for row in features
        ]
        return super().__call__(rows, return_tensors)


class AnswersOnlyLM(DataCollatorForLanguageModeling):
    def torch_call(self, examples):
        return AnswersOnly(self.tokenizer)(examples)


class NoLabels(DataCollatorForSeq2Seq):
    def __call__(
        self,
        features,
        return_tensors = None,
    ):
        rows = [{"input_ids": list(row["input_ids"])} for row in features]
        return super().__call__(rows, return_tensors)


def _tiny_lora():
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        "trl-internal-testing/tiny-Qwen3ForCausalLM",
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 256,
        device_map = {"": "cpu"},
        use_gradient_checkpointing = False,
    )
    model = FastLanguageModel.get_peft_model(
        model, r = 4, target_modules = ["q_proj"], use_gradient_checkpointing = False
    )
    return model, tokenizer


@pytest.mark.parametrize(
    "collator, stored",
    [(c, s) for c in (AnswersOnly, AnswersOnlyLM) for s in ("text", "input_ids", "labels")]
    + [(NoLabels, "text"), (NoLabels, "input_ids")],
)
def test_the_batches_come_from_the_users_collator(collator, stored, tmp_path):
    from datasets import Dataset
    import trl
    from unsloth.models import llama

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(llama, "get_current_device", lambda: "cpu")
        model, tokenizer = _tiny_lora()
        texts = [f"What comes next?{' Then' * i}{ANSWER} {'yes ' * (7 - i)}" for i in range(6)]
        rows = [{"text": text} for text in texts]
        extra = {}
        if stored != "text":
            rows = [dict(tokenizer(text)) for text in texts]
            extra = {"dataset_kwargs": {"skip_prepare_dataset": True}}
        if stored == "labels":
            rows = [{**row, "labels": row["input_ids"]} for row in rows]
        rows = Dataset.from_list(rows)
        kwargs = {"mlm": False} if collator is AnswersOnlyLM else {}
        trainer = trl.SFTTrainer(
            model = model,
            processing_class = tokenizer,
            train_dataset = rows,
            eval_dataset = rows,
            data_collator = collator(tokenizer, **kwargs),
            args = trl.SFTConfig(
                output_dir = str(tmp_path),
                per_device_train_batch_size = 2,
                per_device_eval_batch_size = 2,
                max_steps = 1,
                max_length = 256,
                report_to = "none",
                save_strategy = "no",
                use_cpu = True,
                bf16 = False,
                fp16 = False,
                **extra,
            ),
        )
        for loader in (trainer.get_train_dataloader(), trainer.get_eval_dataloader()):
            count = 0
            for batch in loader:
                for ids, labels in zip(batch["input_ids"], batch["labels"]):
                    real = ids != tokenizer.pad_token_id
                    ids, wanted = ids[real].tolist(), ids[real].tolist()
                    if collator is not NoLabels:
                        wanted = _mask_question(tokenizer, ids)
                    assert labels[real].tolist() == wanted
                    count += 1
            assert count == len(rows)
        trainer.train()
        assert trainer.state.global_step == 1


_TALKS = [("Name a bird:", " Hawk"), ("Name a big sea animal:", " A blue whale")]


def _tokenized(tokenizer, **columns):
    rows = []
    for prompt, answer in _TALKS:
        start = tokenizer(prompt)["input_ids"]
        ids = start + tokenizer(answer + tokenizer.eos_token)["input_ids"]
        mask = [0] * len(start) + [1] * (len(ids) - len(start))
        labels = [token if bit else -100 for token, bit in zip(ids, mask)]
        made = {"completion_mask": mask, "assistant_masks": mask, "labels": labels}
        rows.append({"input_ids": ids, **{name: made[name] for name in columns}})
    return rows


def _rows(kind, tokenizer):
    if kind == "pairs":
        return [{"prompt": prompt, "completion": answer} for prompt, answer in _TALKS]
    if kind == "text":
        return [{"text": prompt + answer + tokenizer.eos_token} for prompt, answer in _TALKS]
    return _tokenized(tokenizer, **{name: True for name in kind.split()})


class KeepsLabels(DataCollatorForSeq2Seq):
    def __call__(
        self,
        features,
        return_tensors = None,
    ):
        names = ("input_ids", "labels")
        rows = [{name: row[name] for name in names if name in row} for row in features]
        return super().__call__(rows, return_tensors)


class MakesLabels(DataCollatorForSeq2Seq):
    def __call__(
        self,
        features,
        return_tensors = None,
    ):
        rows = [
            {"input_ids": row["input_ids"], "labels": self.wanted[tuple(row["input_ids"])]}
            for row in features
        ]
        return super().__call__(rows, return_tensors)


_BOTH = (True, True)


@pytest.mark.parametrize(
    "used", [DataCollatorForSeq2Seq, DataCollatorForLanguageModeling, KeepsLabels]
)
@pytest.mark.parametrize(
    "train, evals, answers_only, config, batch_size",
    [
        ("pairs", "pairs", _BOTH, {}, 1),
        ("pairs", "pairs", _BOTH, {}, 2),
        ("pairs", "pairs", _BOTH, {"completion_only_loss": True}, 1),
        ("pairs", "pairs", (False, False), {"completion_only_loss": False}, 1),
        ("completion_mask", "completion_mask", _BOTH, {"completion_only_loss": True}, 2),
        ("assistant_masks", "assistant_masks", _BOTH, {}, 1),
        ("assistant_masks", "assistant_masks", _BOTH, {}, 2),
        ("text", "labels", (False, True), {}, 1),
        ("text", "pairs", (False, False), {}, 1),
        ("text", "text", (False, False), {}, 2),
    ],
)
def test_a_masked_prompt_is_never_trained(
    tmp_path, train, evals, answers_only, config, used, batch_size
):
    from datasets import Dataset
    import trl
    from unsloth.models import llama

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(llama, "get_current_device", lambda: "cpu")
        model, tokenizer = _tiny_lora()
        kwargs = {"mlm": False} if used is DataCollatorForLanguageModeling else {}
        trainer = trl.SFTTrainer(
            model = model,
            processing_class = tokenizer,
            train_dataset = Dataset.from_list(_rows(train, tokenizer)),
            eval_dataset = Dataset.from_list(_rows(evals, tokenizer)),
            data_collator = used(tokenizer, **kwargs),
            args = trl.SFTConfig(
                output_dir = str(tmp_path),
                per_device_train_batch_size = batch_size,
                per_device_eval_batch_size = batch_size,
                max_steps = 1,
                max_length = 128,
                report_to = "none",
                use_cpu = True,
                bf16 = False,
                fp16 = False,
                **config,
            ),
        )
        wanted = {
            tuple(row["input_ids"]): row["labels"] for row in _tokenized(tokenizer, labels = True)
        }
        loaders = trainer.get_train_dataloader(), trainer.get_eval_dataloader()
        for loader, only in zip(loaders, answers_only):
            seen = set()
            for batch in loader:
                for ids, mask, labels in zip(
                    batch["input_ids"], batch["attention_mask"], batch["labels"]
                ):
                    tokens = tuple(ids[mask.bool()].tolist())
                    assert labels[mask.bool()].tolist() == (
                        wanted[tokens] if only else list(tokens)
                    )
                    assert (labels[mask == 0] == -100).all()
                    seen.add(tokens)
            assert seen == wanted.keys()
        if used is not KeepsLabels and answers_only == (
            False,
            False,
        ):
            assert type(trainer.data_collator) is DataCollatorForLanguageModeling


@pytest.mark.parametrize("used", [DataCollatorForSeq2Seq, KeepsLabels, MakesLabels])
@pytest.mark.parametrize("mask", ["completion_mask", "assistant_masks"])
def test_a_mask_on_unprepared_rows_is_used_or_refused(tmp_path, mask, used):
    from datasets import Dataset
    import trl
    from unsloth.models import llama

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(llama, "get_current_device", lambda: "cpu")
        model, tokenizer = _tiny_lora()
        wanted = {
            tuple(row["input_ids"]): row["labels"] for row in _tokenized(tokenizer, labels = True)
        }
        MakesLabels.wanted = wanted

        def batches():
            trainer = trl.SFTTrainer(
                model = model,
                processing_class = tokenizer,
                train_dataset = Dataset.from_list(_rows(mask, tokenizer)),
                data_collator = used(tokenizer),
                args = trl.SFTConfig(
                    output_dir = str(tmp_path),
                    per_device_train_batch_size = 1,
                    max_steps = 1,
                    report_to = "none",
                    use_cpu = True,
                    bf16 = False,
                    fp16 = False,
                    completion_only_loss = True,
                    dataset_kwargs = {"skip_prepare_dataset": True},
                ),
            )
            return list(trainer.get_train_dataloader())

        refuses = hasattr(trl.SFTTrainer, "_reject_skip_prepare_without_labels")
        if refuses and used is not MakesLabels:
            with pytest.raises(ValueError, match = "skip_prepare_dataset"):
                batches()
            return
        seen = {tuple(b["input_ids"][0].tolist()): b["labels"][0].tolist() for b in batches()}
        assert seen == wanted


def _padded(kind, tokenizer):
    """Rows that hold their padding already."""
    made = []
    for row in _tokenized(tokenizer, labels = True, completion_mask = True):
        spare = 24 - len(row["input_ids"])
        full = {"input_ids": row["input_ids"] + [tokenizer.pad_token_id] * spare}
        if kind == "labels":
            full["labels"] = row["labels"] + [-100] * spare
        elif kind == "completion_mask":
            full["completion_mask"] = row["completion_mask"] + [0] * spare
        made.append(full)
    return made


def _padded_trainer(tmp_path, collator, train, evals, **config):
    from datasets import Dataset
    import trl

    model, tokenizer = _tiny_lora()
    made = {kind: Dataset.from_list(_padded(kind, tokenizer)) for kind in evals}
    return trl.SFTTrainer(
        model = model,
        processing_class = tokenizer,
        train_dataset = Dataset.from_list(_padded(train, tokenizer)),
        eval_dataset = made if len(made) > 1 else made[evals[0]],
        data_collator = collator(tokenizer),
        args = trl.SFTConfig(
            output_dir = str(tmp_path),
            per_device_train_batch_size = 2,
            per_device_eval_batch_size = 2,
            max_steps = 1,
            max_length = 128,
            report_to = "none",
            use_cpu = True,
            bf16 = False,
            fp16 = False,
            **config,
        ),
    )


def _lm(tokenizer):
    return DataCollatorForLanguageModeling(tokenizer, mlm = False)


@pytest.mark.parametrize(
    "used, train, evals, config",
    [
        (_lm, "plain", ["labels"], {}),
        (_lm, "plain", ["labels", "plain"], {}),
        (_lm, "plain", ["labels"], {"packing": True}),
        (_lm, "plain", ["labels"], {"dataset_kwargs": {"skip_prepare_dataset": True}}),
        (_lm, "completion_mask", ["plain"], {"completion_only_loss": True}),
        (_lm, "completion_mask", ["labels"], {}),
        (_lm, "completion_mask", ["labels"], {"completion_only_loss": False}),
        (_lm, "labels", ["labels", "plain"], {}),
        (DataCollatorForSeq2Seq, "labels", ["plain"], {}),
        (DataCollatorForSeq2Seq, "plain", ["labels", "plain"], {}),
        (KeepsLabels, "plain", ["labels", "plain"], {}),
    ],
)
@pytest.mark.parametrize("graphs", [False, True])
def test_stored_padding_is_never_a_target(tmp_path, used, train, evals, config, graphs):
    from unsloth.models import _block_compile, llama
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(llama, "get_current_device", lambda: "cpu")
        patch.setenv("UNSLOTH_DROP_ROW_PADDING", "0")
        trainer = _padded_trainer(tmp_path, used, train, evals, **config)
        patch.setattr(_block_compile, "_CUDAGRAPH_MODE", "on" if graphs else "off")
        tokenizer = trainer.processing_class
        answers = {
            tuple(row["input_ids"]): row["labels"] for row in _tokenized(tokenizer, labels = True)
        }
        loaders = [(train, trainer.get_train_dataloader)]
        if len(evals) == 1:
            loaders.append((evals[0], trainer.get_eval_dataloader))
        else:
            for kind in evals:
                loaders.append((kind, lambda kind = kind: trainer.get_eval_dataloader(kind)))
                rows = trainer.eval_dataset[kind]
                loaders.append((kind, lambda rows = rows: trainer.get_eval_dataloader(rows)))
        for kind, loader in loaders:
            seen = set()
            for batch in loader():
                for ids, labels in zip(batch["input_ids"], batch["labels"]):
                    real = ids != tokenizer.pad_token_id
                    assert not real.all() and (labels[~real] == -100).all()
                    tokens = tuple(ids[real].tolist())
                    every = (
                        kind == "plain"
                        or kind == "completion_mask"
                        and not config.get("completion_only_loss")
                    )
                    wanted = list(tokens) if every else answers[tokens]
                    # TRL drops the first label of a packed or padding-free row, which is no target.
                    assert labels[real].tolist()[1:] == wanted[1:]
                    seen.add(tokens)
            assert seen == answers.keys()
        assert trainer.__dict__.get("_unsloth_batches_bucketed", False) is graphs


@pytest.mark.parametrize("flat", [False, True])
def test_the_collator_of_a_run_keeps_padding_out(tmp_path, flat):
    import pickle
    from unsloth.models import llama
    from unsloth.utils.packing import enable_padding_free_metadata

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(llama, "get_current_device", lambda: "cpu")
        trainer = _padded_trainer(tmp_path, _lm, "plain", ["labels"])
        pad = trainer.processing_class.pad_token_id
        if flat:
            trainer.data_collator.padding_free = True
            enable_padding_free_metadata(trainer.model, trainer)
        else:
            trainer.data_collator = pickle.loads(pickle.dumps(trainer.data_collator))
        ids = [5, 6, pad, pad]
        for row, wanted in (
            ({"input_ids": ids}, [5, 6, -100, -100]),
            ({"input_ids": ids, "labels": [-100, 6, pad, -100]}, [-100, 6, pad, -100]),
        ):
            batch = trainer.data_collator([row, row])
            assert batch["labels"].numel() == 8 and ("position_ids" in batch) is flat
            for labels in batch["labels"].view(2, 4).tolist():
                assert labels[1:] == wanted[1:]


def test_other_collators_stay_in_place(tmp_path):
    from transformers import DataCollatorWithFlattening
    from unsloth.models import llama
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(llama, "get_current_device", lambda: "cpu")
        flat = DataCollatorWithFlattening()
        trainer = _padded_trainer(tmp_path, lambda tokenizer: flat, "plain", ["labels"])
        assert trainer.data_collator is flat
        assert "position_ids" in next(iter(trainer.get_train_dataloader()))

        trainer = _padded_trainer(tmp_path, _lm, "labels", ["plain"])
        assert isinstance(trainer.data_collator, DataCollatorForSeq2Seq)
        trainer = _padded_trainer(tmp_path, _lm, "labels", ["labels"])
        assert type(trainer.data_collator) is DataCollatorForSeq2Seq

        trainer = _padded_trainer(tmp_path, _lm, "plain", ["labels"])
        trainer.data_collator = lambda rows: {"later": torch.ones(len(rows))}
        for loader in (trainer.get_train_dataloader, trainer.get_eval_dataloader):
            assert "later" in next(iter(loader()))


class PreferenceSeq2Seq(DataCollatorForSeq2Seq):
    def __call__(
        self,
        features,
        return_tensors = None,
    ):
        return {**type(self).trl(features), "seen_by": type(self).__name__}


class PreferenceLM(DataCollatorForLanguageModeling):
    def torch_call(self, examples):
        return {**type(self).trl(examples), "seen_by": type(self).__name__}


def test_dpo_uses_the_users_collator(tmp_path):
    from datasets import Dataset
    import trl
    from unsloth.models import llama

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(llama, "get_current_device", lambda: "cpu")
        rows = Dataset.from_list(
            [{"prompt": f"Say {i}", "chosen": f" {i}", "rejected": " no"} for i in range(4)]
        )

        def trainer(**kwargs):
            model, tokenizer = _tiny_lora()
            args = trl.DPOConfig(
                output_dir = str(tmp_path),
                per_device_train_batch_size = 2,
                max_length = 64,
                remove_unused_columns = False,
                report_to = "none",
                use_cpu = True,
                bf16 = False,
                fp16 = False,
            )
            kwargs = {name: make(tokenizer) for name, make in kwargs.items()}
            return trl.DPOTrainer(
                model = model,
                processing_class = tokenizer,
                train_dataset = rows,
                args = args,
                **kwargs,
            )

        stock = trainer().data_collator
        PreferenceSeq2Seq.trl = PreferenceLM.trl = staticmethod(stock)
        for own in (PreferenceSeq2Seq, lambda t: PreferenceLM(t, mlm = False)):
            used = trainer(data_collator = own).data_collator
            batch = used([dict(row) for row in trainer().train_dataset])
            assert batch["seen_by"] == type(used).__name__
            assert set(batch) - {"seen_by"} == set(
                stock([dict(row) for row in trainer().train_dataset])
            )
