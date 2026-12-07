# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import inspect
import logging
import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch
from PIL import Image

from utils.datasets import data_collators

TRAINER = Path(__file__).resolve().parents[1] / "core" / "training" / "trainer.py"
IMAGE_TOKEN = 128815


def _trainer_tree():
    return ast.parse(TRAINER.read_text(encoding = "utf-8"))


def _deepseek_collator_call(tree):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "DeepSeekOCRDataCollator"
        ):
            return node
    raise AssertionError("trainer.py no longer builds DeepSeekOCRDataCollator")


def test_trainer_imports_deepseek_collator_from_a_real_module():
    imports = [
        node
        for node in ast.walk(_trainer_tree())
        if isinstance(node, ast.ImportFrom)
        and any(alias.name == "DeepSeekOCRDataCollator" for alias in node.names)
    ]
    assert imports, "trainer.py does not import DeepSeekOCRDataCollator"
    for node in imports:
        module = __import__(node.module, fromlist = ["DeepSeekOCRDataCollator"])
        assert module.DeepSeekOCRDataCollator is data_collators.DeepSeekOCRDataCollator


def test_trainer_call_matches_the_collator_signature():
    call = _deepseek_collator_call(_trainer_tree())
    keywords = {kw.arg: object() for kw in call.keywords}
    inspect.signature(data_collators.DeepSeekOCRDataCollator).bind(*call.args, **keywords)
    assert {"tokenizer", "model", "image_size", "base_size", "crop_mode", "row_separator"} <= set(
        keywords
    )


@pytest.fixture
def fake_deepseek_ocr(monkeypatch):
    calls = []

    class BasicImageTransform:
        def __init__(
            self,
            mean = None,
            std = None,
            normalize = True,
        ):
            self.mean = mean

        def __call__(self, image):
            width, height = image.size
            return torch.full((3, height, width), 0.5)

    def dynamic_preprocess(
        image,
        min_num = 2,
        max_num = 9,
        image_size = 640,
        use_thumbnail = False,
    ):
        calls.append({"max_num": max_num, "image_size": image_size})
        return [image.resize((image_size, image_size))] * 2, (2, 1)

    package = types.ModuleType("deepseek_ocr")
    module = types.ModuleType("deepseek_ocr.modeling_deepseekocr")
    module.BasicImageTransform = BasicImageTransform
    module.dynamic_preprocess = dynamic_preprocess
    package.modeling_deepseekocr = module
    monkeypatch.setitem(sys.modules, "deepseek_ocr", package)
    monkeypatch.setitem(sys.modules, "deepseek_ocr.modeling_deepseekocr", module)
    return calls


class _CharTokenizer:
    bos_token_id = 0
    eos_token_id = 1
    pad_token_id = 1

    def encode(
        self,
        text,
        add_special_tokens = False,
    ):
        return [1000 + ord(c) for c in text]


def _studio_row(prompt, answer, size):
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image", "image": Image.new("RGB", size)},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]
    }


def _collator(**kwargs):
    return data_collators.DeepSeekOCRDataCollator(
        tokenizer = _CharTokenizer(),
        model = types.SimpleNamespace(dtype = torch.float32),
        image_size = 640,
        base_size = 1024,
        crop_mode = True,
        **kwargs,
    )


def test_deepseek_collator_builds_a_batch_from_studio_rows(fake_deepseek_ocr):
    collator = _collator(train_on_responses_only = True)
    batch = collator([_studio_row("OCR", "ab", (32, 32)), _studio_row("OCR", "abcd", (800, 400))])

    global_tokens = (16 + 1) * 16 + 1
    crop_tokens = (10 * 2 + 1) * (10 * 1)
    image_counts = batch["images_seq_mask"].sum(dim = 1).tolist()
    assert image_counts == [global_tokens, global_tokens + crop_tokens]
    assert (batch["input_ids"][batch["images_seq_mask"]] == IMAGE_TOKEN).all()
    assert batch["images_spatial_crop"].tolist() == [[1, 1], [2, 1]]
    assert [tuple(crop.shape[0:1]) for crop, _ in batch["images"]] == [(1,), (2,)]
    assert [tuple(view.shape) for _, view in batch["images"]] == [(1, 3, 1024, 1024)] * 2

    for row, answer in enumerate(("ab", "abcd")):
        length = int(batch["attention_mask"][row].sum())
        trained = batch["labels"][row][batch["labels"][row] != -100].tolist()
        assert trained == [1000 + ord(c) for c in answer] + [1]
        assert batch["input_ids"][row, length - 1].item() == 1
        assert (batch["labels"][row, length:] == -100).all()
    assert batch["input_ids"][0, 1].item() == IMAGE_TOKEN


def test_deepseek_collator_full_sequence_keeps_prompt_text(fake_deepseek_ocr):
    batch = _collator(train_on_responses_only = False)([_studio_row("OCR", "ab", (32, 32))])
    trained = batch["labels"][0][batch["labels"][0] != -100].tolist()
    assert trained == [1000 + ord(c) for c in "\nOCR"] + [1000 + ord(c) for c in "ab"] + [1]


def test_deepseek_collator_reads_notebook_rows(fake_deepseek_ocr):
    row = {
        "messages": [
            {
                "role": "<|User|>",
                "content": "<image>\nFree OCR. ",
                "images": [Image.new("RGB", (16, 16))],
            },
            {"role": "<|Assistant|>", "content": "xy"},
        ]
    }
    batch = _collator(train_on_responses_only = True)([row])
    trained = batch["labels"][0][batch["labels"][0] != -100].tolist()
    assert trained == [1000 + ord("x"), 1000 + ord("y"), 1]


def test_deepseek_collator_refuses_a_row_without_image(fake_deepseek_ocr):
    row = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    with pytest.raises(ValueError, match = "no image"):
        _collator()([row])


def _shifted_targets(labels):
    return labels[:, 1:].tolist()


def test_audio_labels_keep_eos_when_pad_is_eos():
    batch = {
        "input_ids": torch.tensor([[2, 10, 11, 2], [12, 13, 14, 2]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]]),
    }
    labels = data_collators.mask_padding_labels(batch, pad_token_id = 2, ignore_ids = {99})
    assert _shifted_targets(labels) == [[-100, 11, 2], [13, 14, 2]]


def test_audio_labels_right_padding_and_placeholders():
    batch = {
        "input_ids": torch.tensor([[10, 99, 11, 2], [12, 2, 0, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]),
    }
    labels = data_collators.mask_padding_labels(batch, pad_token_id = 0, ignore_ids = {99})
    assert labels.tolist() == [[10, -100, 11, 2], [12, 2, -100, -100]]


def test_audio_labels_fall_back_to_pad_id_without_attention_mask():
    labels = data_collators.mask_padding_labels(
        {"input_ids": torch.tensor([[10, 11, 0]])}, pad_token_id = 0
    )
    assert labels.tolist() == [[10, 11, -100]]


def _audio_collator_block():
    lines = TRAINER.read_text(encoding = "utf-8").splitlines()
    start = next(
        i
        for i, line in enumerate(lines)
        if line.strip() == 'audio_col_name = getattr(self, "_audio_vlm_audio_col", "audio")'
    )
    end = next(
        i
        for i in range(start, len(lines))
        if lines[i].strip() == "data_collator = audio_vlm_collate_fn"
    )
    return textwrap.dedent("\n".join(lines[start:end]))


class _PadIsEosProcessor:
    class tokenizer:
        pad_token_id = 2
        audio_token_id = 99

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return messages[-1]["content"]

    def __call__(self, text, audio, return_tensors, padding):
        rows = [[int(word) for word in t.split()] for t in text]
        width = max(len(row) for row in rows)
        return {
            "input_ids": torch.tensor([[2] * (width - len(row)) + row for row in rows]),
            "attention_mask": torch.tensor(
                [[0] * (width - len(row)) + [1] * len(row) for row in rows]
            ),
        }


def test_audio_vlm_collator_keeps_eos_targets_when_pad_is_eos():
    namespace = {
        "processor": _PadIsEosProcessor(),
        "training_args": {},
        "self": types.SimpleNamespace(_audio_vlm_audio_col = "speech", model_name = "org/audio"),
        "logger": logging.getLogger("test_studio_collator_targets"),
        "types": types,
        "audio_response_masker": None,
    }
    exec(_audio_collator_block(), namespace)
    examples = [
        {"messages": [{"role": "assistant", "content": text}], "speech": {"array": [0.0]}}
        for text in ("10 99 11 2", "12 13 99 14 2")
    ]
    batch = namespace["audio_vlm_collate_fn"](examples)
    assert _shifted_targets(batch["labels"]) == [[-100, -100, 11, 2], [13, -100, 14, 2]]


def test_deepseek_ocr2_preset_tiles_like_its_notebook(fake_deepseek_ocr):
    collator = data_collators.DeepSeekOCRDataCollator(
        tokenizer = _CharTokenizer(),
        model = types.SimpleNamespace(dtype = torch.float32),
        image_size = 768,
        base_size = 1024,
        crop_mode = True,
        max_crops = 6,
        row_separator = False,
    )
    batch = collator([_studio_row("OCR", "ab", (700, 700)), _studio_row("OCR", "ab", (800, 400))])

    global_tokens = 16 * 16 + 1
    assert batch["images_seq_mask"].sum(dim = 1).tolist() == [
        global_tokens,
        global_tokens + (12 * 2) * (12 * 1),
    ]
    assert batch["images_spatial_crop"].tolist() == [[1, 1], [2, 1]]
    assert fake_deepseek_ocr == [{"max_num": 6, "image_size": 768}]


def test_deepseek_turns_keep_interleaved_images_in_order():
    a, b = object(), object()
    row = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Page 1:"},
                {"type": "image", "image": a},
                {"type": "text", "text": "Page 2:"},
                {"type": "image", "image": b},
                {"type": "text", "text": "Which page has the table?"},
            ],
        }
    ]
    ((_, content, images),) = data_collators._deepseek_ocr_turns(row)
    assert content == "Page 1:\n<image>\nPage 2:\n<image>\nWhich page has the table?"
    assert images == [a, b]


def test_deepseek_turns_single_image_still_leads():
    a = object()
    row = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Free OCR."}, {"type": "image", "image": a}],
        }
    ]
    ((_, content, images),) = data_collators._deepseek_ocr_turns(row)
    assert content == "<image>\nFree OCR."
    assert images == [a]


def test_deepseek_collator_pairs_interleaved_images_with_their_text(fake_deepseek_ocr):
    small, big = Image.new("RGB", (32, 32)), Image.new("RGB", (800, 400))
    row = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "P1:"},
                    {"type": "image", "image": small},
                    {"type": "text", "text": "P2:"},
                    {"type": "image", "image": big},
                ],
            },
            {"role": "assistant", "content": "x"},
        ]
    }
    batch = _collator()([row])
    ids = batch["input_ids"][0].tolist()
    assert ids[1:4] == [1000 + ord(c) for c in "P1:"]
    assert ids[5] == IMAGE_TOKEN
    assert batch["images_spatial_crop"].tolist() == [[1, 1], [2, 1]]
