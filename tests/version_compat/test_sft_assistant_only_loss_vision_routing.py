# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Labels must match UnslothVisionDataCollator(train_on_responses_only = True) on every transformers."""

from __future__ import annotations

import os

os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("ACCELERATE_MIXED_PRECISION", "no")

import functools
import importlib.util
import multiprocessing
import re
import sys
from pathlib import Path

import pytest


if importlib.util.find_spec("torch") is None:
    pytest.skip("torch not installed", allow_module_level = True)
if importlib.util.find_spec("trl") is None or importlib.util.find_spec("unsloth") is None:
    pytest.skip("trl or unsloth not installed", allow_module_level = True)


def _trl_has_assistant_only_loss():
    import dataclasses

    from trl import SFTConfig
    return any(field.name == "assistant_only_loss" for field in dataclasses.fields(SFTConfig))


# SFTConfig.assistant_only_loss needs TRL 0.20; the GRPO floor lane runs 0.18.2.
if not _trl_has_assistant_only_loss():
    pytest.skip("this TRL's SFTConfig has no assistant_only_loss", allow_module_level = True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_trl_fake_train_cpu as _harness  # noqa: E402
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

_spoof.apply()


@pytest.fixture(scope = "module", autouse = True)
def _cpu_only_torch():
    with pytest.MonkeyPatch.context() as mp:
        _harness._fake_cpu_gpu(mp)
        yield mp


@pytest.fixture(autouse = True)
def _require_stack(_cpu_only_torch):
    import torch
    import torch._dynamo
    import unsloth  # noqa: F401  -- patches TRL trainers to the Unsloth variants

    # `import unsloth` reinstalls the real torch.compile; keep the eager passthrough and dynamo off.
    _cpu_only_torch.setattr(torch, "compile", _harness._eager_compile)
    _cpu_only_torch.setattr(torch._dynamo.config, "disable", True)


VLMS = [
    "trl-internal-testing/tiny-Qwen2VLForConditionalGeneration",
    "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration",
    "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
]
VLM_IDS = ["qwen2vl", "qwen3vl", "gemma3"]
TEXT = "trl-internal-testing/tiny-Qwen3ForCausalLM"


@functools.lru_cache(maxsize = None)
def _load(repo):
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
    )

    try:
        if repo == TEXT:
            tok, model = (
                AutoTokenizer.from_pretrained(repo),
                AutoModelForCausalLM.from_pretrained(repo),
            )
        else:
            tok, model = (
                AutoProcessor.from_pretrained(repo),
                AutoModelForImageTextToText.from_pretrained(repo),
            )
    except OSError as e:
        pytest.skip(f"could not fetch {repo} (network/hub): {str(e)[:150]}")
    except (KeyError, ValueError) as e:
        if "does not recognize this architecture" not in str(e) and not isinstance(e, KeyError):
            raise
        pytest.skip(f"{repo}: this transformers cannot build it ({str(e)[:120]})")
    model = model.to(torch.float32)
    if not hasattr(model, "for_training"):
        model.for_training = lambda *a, **k: model.train()
    return model, tok


def _messages(image_part):
    first = [image_part] if image_part else []
    return [
        {"role": "user", "content": first + [{"type": "text", "text": "What is in this picture?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "A red square."}]},
        {"role": "user", "content": [{"type": "text", "text": "What color is it?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "It is red."}]},
    ]


def _vision_rows():
    from PIL import Image
    image = Image.new("RGB", (32, 32), (255, 0, 0))
    return [{"messages": _messages({"type": "image"}), "images": [image]} for _ in range(2)]


def _config(
    tmp_path,
    assistant_only_loss,
    vision = True,
):
    from trl import SFTConfig
    extra = (
        dict(
            remove_unused_columns = False,
            dataset_text_field = "",
            dataset_kwargs = {"skip_prepare_dataset": True},
        )
        if vision
        else {}
    )
    return SFTConfig(
        output_dir = str(tmp_path / "aol"),
        per_device_train_batch_size = 2,
        max_steps = 1,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        fp16 = False,
        bf16 = False,
        optim = "adamw_torch",
        max_length = None,
        padding_free = False,
        dataset_num_proc = 1,
        assistant_only_loss = assistant_only_loss,
        **extra,
    )


def _reference_labels(repo, rows):
    from unsloth.trainer import UnslothVisionDataCollator
    from unsloth_zoo.dataset_utils import get_chat_template_parts

    model, processor = _load(repo)
    instruction_part, response_part = get_chat_template_parts(processor)
    collator = UnslothVisionDataCollator(
        model,
        processor,
        train_on_responses_only = True,
        instruction_part = instruction_part,
        response_part = response_part,
    )
    return collator([dict(r) for r in rows])["labels"]


def _first_batch(trainer):
    return next(iter(trainer.get_train_dataloader()))


def _kept(processor, batch):
    ids, labels = batch["input_ids"][0], batch["labels"][0]
    return processor.tokenizer.decode(ids[labels != -100])


@pytest.mark.parametrize("repo", VLMS, ids = VLM_IDS)
def test_vision_assistant_only_loss_trains_with_unsloth_response_masks(tmp_path, repo):
    from datasets import Dataset
    from trl import SFTTrainer

    model, processor = _load(repo)
    rows = _vision_rows()
    trainer = SFTTrainer(
        model = model,
        processing_class = processor,
        args = _config(tmp_path, True),
        train_dataset = Dataset.from_list(rows),
    )
    batch = _first_batch(trainer)
    assert batch["labels"].tolist() == _reference_labels(repo, rows).tolist()
    kept = _kept(processor, batch)
    assert "A red square." in kept and "It is red." in kept
    assert "What color is it?" not in kept and "What is in this picture?" not in kept
    print(f"{repo.split('tiny-')[-1]} kept: {kept!r}")
    trainer.train()


@pytest.mark.parametrize("repo", VLMS[:1], ids = VLM_IDS[:1])
def test_plain_unsloth_vision_collator_honours_assistant_only_loss(tmp_path, repo):
    from trl import SFTTrainer
    from unsloth.trainer import UnslothVisionDataCollator

    model, processor = _load(repo)
    rows = _vision_rows()
    trainer = SFTTrainer(
        model = model,
        processing_class = processor,
        args = _config(tmp_path, True),
        data_collator = UnslothVisionDataCollator(model, processor),
        train_dataset = rows,
    )
    assert _first_batch(trainer)["labels"].tolist() == _reference_labels(repo, rows).tolist()


def test_assistant_only_loss_does_not_change_another_vision_trainer(tmp_path):
    from trl import SFTTrainer
    from unsloth.trainer import UnslothVisionDataCollator

    model, processor = _load(VLMS[2])
    collator = UnslothVisionDataCollator(model, processor)
    rows = _vision_rows()

    def trainer(only):
        return SFTTrainer(
            model = model,
            processing_class = processor,
            args = _config(tmp_path, only),
            data_collator = collator,
            train_dataset = rows,
        )

    full = trainer(False)
    before = _first_batch(full)["labels"].tolist()
    replies = trainer(True)
    kept = _kept(processor, _first_batch(replies))
    assert "It is red." in kept and "What color is it?" not in kept
    assert _first_batch(full)["labels"].tolist() == before
    assert _first_batch(trainer(False))["labels"].tolist() == before
    assert collator.train_on_responses_only is None


@pytest.mark.parametrize("from_zoo", [False, True])
def test_responses_only_does_not_change_another_vision_trainer(tmp_path, from_zoo):
    from trl import SFTTrainer
    from unsloth import trainer as unsloth_trainer
    from unsloth.chat_templates import train_on_responses_only
    from unsloth_zoo import vision_utils

    if not hasattr(vision_utils, "_own_collator"):
        pytest.skip("this unsloth_zoo masks the shared collator")
    model, processor = _load(VLMS[2])
    collator = (vision_utils if from_zoo else unsloth_trainer).UnslothVisionDataCollator(
        model, processor
    )
    collator.max_seq_length = 8192

    def trainer(only = False, max_length = None):
        args = _config(tmp_path, only)
        args.max_length = max_length
        return SFTTrainer(
            model = model,
            processing_class = processor,
            args = args,
            data_collator = collator,
            train_dataset = _vision_rows(),
        )

    full, replies = trainer(), trainer(max_length = 4096)
    # SFTConfig's max_length already gave this trainer a copy, so the mask goes on a copy of a copy.
    assert (replies.data_collator is collator) == from_zoo
    before = _first_batch(full)["labels"].tolist()
    parts = ("<start_of_turn>user\n", "<start_of_turn>model\n")
    train_on_responses_only(replies, *parts)
    kept = _kept(processor, _first_batch(replies))
    assert "It is red." in kept and "What color is it?" not in kept
    assert _first_batch(full)["labels"].tolist() == before
    asked = trainer(True)
    collator.pad_to_multiple_of = 512
    for each in (full, replies, asked):
        assert _first_batch(each)["input_ids"].shape[1] == 512


def _collate_in_worker(collator, rows):
    # Unpickling this name first makes a new process import this module, which applies the CUDA spoof.
    return dict(collator(rows))


@pytest.mark.parametrize("start_method", multiprocessing.get_all_start_methods())
def test_a_number_set_on_the_trainers_own_collator_holds_in_workers(start_method):
    from torch.utils.data import DataLoader
    from unsloth.trainer import UnslothVisionDataCollator, _own_collator

    rows = _vision_rows()
    collator = UnslothVisionDataCollator(*_load(VLMS[2]), max_seq_length = 2048)
    own = _own_collator(collator)
    longest = own(rows)["input_ids"].shape[1]
    # 300 and up: CPython shares smaller ints, which hides a comparison by identity.
    collator.max_seq_length = own.max_seq_length = 300
    own(rows)
    own.max_seq_length, own.ignore_index = longest - 2, -700
    collator.pad_to_multiple_of = 512
    loader = DataLoader(
        rows,
        batch_size = 2,
        collate_fn = functools.partial(_collate_in_worker, own),
        num_workers = 1,
        multiprocessing_context = start_method,
    )
    batch = next(iter(loader))
    assert batch["attention_mask"].sum(-1).tolist() == [longest - 2] * 2
    assert batch["input_ids"].shape[1] == 512
    assert (batch["labels"] == -700).any() and not (batch["labels"] == -100).any()


@pytest.mark.parametrize("max_length", [None, 4096])
def test_settings_changed_on_the_collator_later_reach_the_batches(tmp_path, max_length):
    from trl import SFTTrainer
    from unsloth.trainer import UnslothVisionDataCollator

    class Counting(UnslothVisionDataCollator):
        __slots__ = ("tag", "__dict__")

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.batches, self.tag = 0, "old"

        def __call__(self, examples):
            self.batches += 1
            return {**super().__call__(examples), "tag": self.tag}

        def __copy__(self):
            raise TypeError("not copyable")

        def __getstate__(self):
            return {"batches": self.batches}

    model, processor = _load(VLMS[2])
    rows = _vision_rows()
    for cls in (UnslothVisionDataCollator, Counting):
        collator = cls(model, processor)
        collator.max_seq_length, collator._own_max_seq_length = 8192, False
        args = _config(tmp_path, True)
        args.max_length = max_length
        trainer = SFTTrainer(
            model = model,
            processing_class = processor,
            args = args,
            data_collator = collator,
            train_dataset = rows,
        )
        assert trainer.data_collator is not collator
        assert _first_batch(trainer)["input_ids"].shape[1] < 512
        collator.pad_to_multiple_of = 512
        trainer.data_collator.ignore_index = -7
        if cls is Counting:
            collator.tag = "new"
        batch = _first_batch(trainer)
        assert batch["input_ids"].shape[1] == 512
        assert (batch["labels"] == -7).any() and not (batch["labels"] == -100).any()
        if cls is Counting:
            assert batch["tag"] == "new" and collator.batches == 2


def test_a_masking_collator_is_not_masked_twice_and_args_can_be_reused(tmp_path):
    from trl import SFTTrainer
    from unsloth.trainer import UnslothVisionDataCollator

    repo = VLMS[0]
    model, processor = _load(repo)
    rows = _vision_rows()
    collator = UnslothVisionDataCollator(
        model,
        processor,
        train_on_responses_only = True,
        instruction_part = "<|im_start|>user\n",
        response_part = "<|im_start|>assistant\n",
    )
    masker = collator.train_on_responses_only
    args = _config(tmp_path, True)
    SFTTrainer(
        model = model,
        processing_class = processor,
        args = args,
        data_collator = collator,
        train_dataset = rows,
    )
    assert collator.train_on_responses_only is masker
    second = SFTTrainer(
        model = model,
        processing_class = processor,
        args = args,
        data_collator = UnslothVisionDataCollator(model, processor),
        train_dataset = rows,
    )
    assert _first_batch(second)["labels"].tolist() == _reference_labels(repo, rows).tolist()


def test_a_smaller_max_length_cuts_vision_rows(tmp_path):
    from trl import SFTTrainer
    from unsloth.trainer import UnslothVisionDataCollator

    model, processor = _load(VLMS[0])
    rows = _vision_rows()
    collator = UnslothVisionDataCollator(model, processor)
    whole = collator(rows)["input_ids"]
    longest = whole.shape[1]
    for limit, width in ((longest - 2, longest - 2), (None, longest)):
        args = _config(tmp_path, False)
        args.max_length = limit
        trainer = SFTTrainer(
            model = model,
            processing_class = processor,
            args = args,
            data_collator = collator,
            train_dataset = rows,
        )
        assert trainer.data_collator(rows)["input_ids"].shape[1] == width
        assert collator(rows)["input_ids"].shape[1] == longest


def test_no_chat_template_leaves_trl_in_charge(tmp_path, capsys):
    import transformers
    from datasets import Dataset
    from packaging.version import Version
    from transformers import AutoProcessor
    from trl import SFTTrainer
    from unsloth.trainer import _route_vision_assistant_only_loss

    model, _ = _load(VLMS[0])
    processor = AutoProcessor.from_pretrained(VLMS[0])  # fresh: the template is removed below
    processor.chat_template = None
    processor.tokenizer.chat_template = None
    dataset = Dataset.from_list(_vision_rows())

    args = _config(tmp_path, True)
    assert _route_vision_assistant_only_loss(args, None, model, processor, dataset) is None
    assert args.assistant_only_loss is True
    assert not getattr(args, "_unsloth_assistant_only_loss", False)
    assert "could not auto-detect" in capsys.readouterr().out

    with pytest.raises((ValueError, TypeError)) as raised:
        SFTTrainer(
            model = model,
            processing_class = processor,
            args = _config(tmp_path, True),
            train_dataset = dataset,
        )
    if Version(transformers.__version__.split("+")[0]) < Version("5.18.0.dev0"):
        # TRL before its own support of images refuses them whatever Transformers is installed.
        assert re.search(
            r"requires transformers>=5\.18\.0|not yet supported for vision-language models",
            str(raised.value),
        )
    assert "Unsloth" not in str(raised.value)


def _collated(tmp_path, collator, rows, completion_only_loss):
    from trl import SFTTrainer

    args = _config(tmp_path, False)
    args.completion_only_loss = completion_only_loss
    trainer = SFTTrainer(
        model = _load(VLMS[2])[0],
        processing_class = collator.processor,
        args = args,
        data_collator = collator,
        train_dataset = rows,
        eval_dataset = rows,
    )
    batch = _first_batch(trainer)
    evaluated = next(iter(trainer.get_eval_dataloader()))
    assert batch["labels"].tolist() == evaluated["labels"].tolist()
    return batch


@pytest.mark.parametrize("explicit", [False, True])
def test_vision_full_loss_keeps_earlier_answers_unless_collator_overrides(tmp_path, explicit):
    from unsloth.trainer import UnslothVisionDataCollator

    model, processor = _load(VLMS[2])
    rows = [
        {
            "images": row["images"],
            "prompt": row["messages"][:-1],
            "completion": row["messages"][-1:],
        }
        for row in _vision_rows()
    ]
    options = {"completion_only_loss": True} if explicit else {}
    collator = UnslothVisionDataCollator(model, processor, **options)
    kept = _kept(processor, _collated(tmp_path, collator, rows, False))
    assert "It is red." in kept
    assert ("A red square." in kept) == (not explicit)
    assert ("What color is it?" in kept) == (not explicit)
    assert collator.completion_only_loss is True
    alone = collator(rows)["labels"].tolist()
    for setting in (None, True):
        assert _collated(tmp_path, collator, rows, setting)["labels"].tolist() == alone


def test_vision_full_loss_leaves_chats_split_by_the_collator_alone(tmp_path):
    """Chats split at the generation prompt: its last token must stay untrained."""
    from unsloth.trainer import UnslothVisionDataCollator

    model, processor = _load(VLMS[2])
    rows = [dict(row, messages = row["messages"][:2]) for row in _vision_rows()]
    collator = UnslothVisionDataCollator(
        model,
        processor,
        train_on_responses_only = True,
        instruction_part = "<start_of_turn>user",
        response_part = "<start_of_turn>model",
    )
    if not hasattr(collator, "split_generation_prompt"):
        pytest.skip("this unsloth_zoo does not split chats")
    collator.split_generation_prompt = True
    unset, full = (
        _collated(tmp_path, collator, rows, setting)["labels"].tolist() for setting in (None, False)
    )
    assert full == unset


def test_vision_without_assistant_only_loss_is_unchanged(tmp_path):
    from datasets import Dataset
    from trl import SFTTrainer

    model, processor = _load(VLMS[0])
    trainer = SFTTrainer(
        model = model,
        processing_class = processor,
        args = _config(tmp_path, False),
        train_dataset = Dataset.from_list(_vision_rows()),
    )
    assert type(trainer.data_collator).__name__ == "DataCollatorForVisionLanguageModeling"
    kept = _kept(processor, _first_batch(trainer))
    assert "What color is it?" in kept and "It is red." in kept


def test_text_assistant_only_loss_keeps_only_the_replies(tmp_path):
    from datasets import Dataset
    from trl import SFTTrainer

    model, tok = _load(TEXT)
    rows = [
        {
            "messages": [
                {"role": m["role"], "content": m["content"][-1]["text"]} for m in _messages(None)
            ]
        }
    ] * 2
    trainer = SFTTrainer(
        model = model,
        processing_class = tok,
        args = _config(tmp_path, True, vision = False),
        train_dataset = Dataset.from_list(rows),
    )
    assert trainer.args.assistant_only_loss is True
    batch = _first_batch(trainer)
    ids, labels = batch["input_ids"][0], batch["labels"][0]
    kept = tok.decode(ids[labels != -100])
    assert kept == "A red square.<|im_end|>\n<think>\n\n</think>\n\nIt is red.<|im_end|>\n"
