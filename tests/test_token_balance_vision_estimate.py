# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import importlib.util
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")
accelerate_data_loader = pytest.importorskip("accelerate.data_loader")

_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "utils" / "token_budget.py"
_spec = importlib.util.spec_from_file_location("_unsloth_token_balance_vision", _PATH)
tb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tb
_spec.loader.exec_module(tb)

BS, GA, WS = 2, 4, 2
PATCH, MERGE = 14, 2


def smart_resize(
    height,
    width,
    factor = 28,
    min_pixels = 4 * 28 * 28,
    max_pixels = 1280 * 28 * 28,
):
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = (
            math.floor(height / beta / factor) * factor,
            math.floor(width / beta / factor) * factor,
        )
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


class _Tokenizer:
    def __call__(
        self,
        texts,
        add_special_tokens = False,
    ):
        return {"input_ids": [text.split() for text in texts]}


class _Processor:
    tokenizer = _Tokenizer()

    def _get_num_multimodal_tokens(
        self,
        image_sizes = None,
        **kwargs,
    ):
        tokens = []
        for height, width in image_sizes:
            h, w = smart_resize(height, width, factor = PATCH * MERGE)
            tokens.append((h // PATCH) * (w // PATCH) // (MERGE * MERGE))
        return SimpleNamespace(num_image_tokens = tokens)


class _VisionCollator:
    processor = _Processor()
    patch_size = PATCH
    image_size = 512
    max_seq_length = None
    truncation = False
    formatting_func = None
    padding_free = False

    def _select_messages_or_raw(self, example):
        return example["messages"]

    def _apply_chat_template(
        self,
        messages,
        example = None,
        tokenize = False,
        add_generation_prompt = False,
    ):
        words = []
        for message in messages:
            words.append(f"<{message['role']}>")
            for part in message["content"]:
                words.append("<image>" if part["type"] == "image" else part["text"])
        return " ".join(words)

    def _resize_images_inplace(self, images):
        for i, image in enumerate(images):
            width, height = image.size
            if width > self.image_size:
                images[i] = image.resize(
                    (self.image_size, max(1, height * self.image_size // width))
                )
        return images

    def _collate(self, examples):
        lengths = []
        for example in examples:
            text = self._apply_chat_template(example["messages"])
            images = [
                part["image"]
                for message in example["messages"]
                for part in message["content"]
                if part["type"] == "image"
            ]
            sizes = []
            for image in images:
                h, w = smart_resize(image.size[1], image.size[0], factor = PATCH * 2)
                sizes.append(SimpleNamespace(size = (w, h), resize = image.resize))
            sizes = self._resize_images_inplace(
                [tb._ImageExtent(s.size) if hasattr(tb, "_ImageExtent") else s for s in sizes]
            )
            tokens = self.processor._get_num_multimodal_tokens(
                [(s.size[1], s.size[0]) for s in sizes]
            )
            lengths.append(len(text.split()) - len(images) + sum(tokens.num_image_tokens))
        mask = torch.zeros(len(examples), max(lengths), dtype = torch.long)
        for row, n in enumerate(lengths):
            mask[row, :n] = 1
        return {"input_ids": torch.zeros_like(mask), "attention_mask": mask}

    def __call__(self, examples):
        return self._collate(examples)


_SIZES = [(64, 64), (320, 240), (640, 480), (1024, 768), (300, 900)]


def _rows(
    n = 48,
    seed = 0,
    image = None,
):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        picture = image if image is not None else Image.new("RGB", rng.choice(_SIZES))
        answer = " ".join("word" for _ in range(rng.choice([3, 20, 120, 400])))
        rows.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe this image."},
                            {"type": "image", "image": picture},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": answer}]},
                ]
            }
        )
    return rows


def _rank_batches(rows, rank, collator):
    inner = torch.utils.data.BatchSampler(
        torch.utils.data.SequentialSampler(rows), BS, drop_last = False
    )
    shard = accelerate_data_loader.BatchSamplerShard(
        inner, num_processes = WS, process_index = rank, split_batches = False
    )
    loader = SimpleNamespace(batch_sampler = shard, dataset = rows)
    trainer = SimpleNamespace(
        training_step = None,
        get_train_dataloader = lambda: loader,
        data_collator = collator,
        model_accepts_loss_kwargs = True,
        args = SimpleNamespace(
            gradient_accumulation_steps = GA,
            average_tokens_across_devices = True,
            padding_free = False,
            packing = False,
        ),
    )
    tb.install_token_budget(trainer)
    trainer.get_train_dataloader()
    return list(shard), bool(getattr(trainer, "_unsloth_token_balance_active", False))


def _collated_lengths(rows, collator):
    return [int(collator._collate([row])["attention_mask"].sum()) for row in rows]


def _slowest_rank_padded(per_rank, lengths, step):
    return max(
        sum(BS * max(lengths[i] for i in b) for b in per_rank[r][step * GA : (step + 1) * GA])
        for r in range(WS)
    )


@pytest.fixture
def ddp_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_TOKEN_BALANCE", raising = False)
    monkeypatch.delenv("UNSLOTH_TOKEN_BUDGET", raising = False)
    monkeypatch.setenv("WORLD_SIZE", str(WS))
    return monkeypatch


def test_lazy_vision_rows_are_balanced_under_ddp(ddp_env):
    rows, collator = _rows(), _VisionCollator()
    lengths = _collated_lengths(rows, collator)
    ddp_env.setenv("UNSLOTH_TOKEN_BALANCE", "0")
    plain = [_rank_batches(rows, r, collator)[0] for r in range(WS)]
    ddp_env.delenv("UNSLOTH_TOKEN_BALANCE")
    balanced = [_rank_batches(rows, r, collator) for r in range(WS)]
    assert all(active for _, active in balanced)
    balanced = [b for b, _ in balanced]
    steps = len(plain[0]) // GA
    for s in range(steps):
        rows_of = lambda per_rank: sorted(
            i for r in range(WS) for b in per_rank[r][s * GA : (s + 1) * GA] for i in b
        )
        assert rows_of(balanced) == rows_of(plain)
        assert _slowest_rank_padded(balanced, lengths, s) <= _slowest_rank_padded(plain, lengths, s)
    total = lambda per_rank: sum(_slowest_rank_padded(per_rank, lengths, s) for s in range(steps))
    assert total(balanced) < 0.9 * total(plain)


def test_estimate_matches_the_collated_token_counts():
    rows, collator = _rows(), _VisionCollator()
    assert tb._estimated_vision_lengths(collator, rows) == _collated_lengths(rows, collator)


def test_estimate_is_capped_at_the_collator_truncation():
    rows, collator = _rows(), _VisionCollator()
    collator.max_seq_length, collator.truncation = 200, True
    estimate = tb._estimated_vision_lengths(collator, rows)
    assert max(estimate) == 200
    assert estimate == [min(n, 200) for n in _collated_lengths(rows, _VisionCollator())]


def test_unreadable_image_keeps_todays_path(ddp_env):
    rows = _rows(image = "https://example.invalid/a.png")
    per_rank = [_rank_batches(rows, r, _VisionCollator()) for r in range(WS)]
    assert not any(active for _, active in per_rank)


def test_padded_step_groups_similar_lengths_and_evens_ranks():
    rng = random.Random(1)
    lengths = [rng.choice([40, 60, 300, 900]) for _ in range(BS * GA * WS)]
    indices = list(range(len(lengths)))
    out = tb.balance_step_indices(indices, lengths, BS, GA, WS, lockstep = False, padded = True)
    assert sorted(out) == indices
    before = tb._padded_cost(indices, lengths, BS, GA, WS, False)
    after = tb._padded_cost(out, lengths, BS, GA, WS, False)
    assert after < before


def _fake_collective(monkeypatch, other):
    """Two ranks under torch.distributed; the other rank reports `other` (None: its length probe failed)."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: WS)
    seen = []

    def all_gather_object(out, mine):
        seen.append(mine)
        out[0] = mine
        for i in range(1, len(out)):
            out[i] = other(mine) if callable(other) else other

    monkeypatch.setattr(dist, "all_gather_object", all_gather_object)
    return seen


def test_ranks_install_the_balanced_sampler_only_together(ddp_env):
    # The vision length probe failing on one rank (an image it cannot read) must not leave the others balanced:
    # rank 0 would deal its rows in the balanced order and rank 1 in the plain one, repeating and dropping rows.
    rows, collator = _rows(), _VisionCollator()
    seen = _fake_collective(ddp_env, None)
    batches, active = _rank_batches(rows, 0, collator)
    assert seen and seen[0] is not None  # this rank's probe worked
    assert not active
    ddp_env.setenv("UNSLOTH_TOKEN_BALANCE", "0")
    assert batches == _rank_batches(rows, 0, collator)[0]  # the plain order


def test_ranks_that_agree_still_balance(ddp_env):
    rows, collator = _rows(), _VisionCollator()
    _fake_collective(ddp_env, lambda mine: mine)
    assert _rank_batches(rows, 0, collator)[1]
