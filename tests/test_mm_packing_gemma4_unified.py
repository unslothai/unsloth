# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Gemma 4 12B (gemma4_unified) image rows packed into one row train like each document alone: same summed loss
and gradients, image tokens attending both ways only inside their own document. CPU float64 (the rotary tables stay float32)."""

import os
import sys

import pytest
import torch

pytest.importorskip("transformers.models.gemma4_unified")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_mm import build  # noqa: E402
from unsloth.utils import mm_packing  # noqa: E402


def _document(config, length, patches, generator):
    ids = torch.randint(3, 100, (1, length), generator = generator)
    labels = ids.clone()
    doc = {"input_ids": ids, "labels": labels, "mm_token_type_ids": torch.zeros_like(ids)}
    if patches:
        ids[0, 2 : 2 + patches] = config.image_token_id
        labels[0, 2 : 2 + patches] = -100
        doc["mm_token_type_ids"][0, 2 : 2 + patches] = 1
        width = config.vision_config.patch_size * config.vision_config.pooling_kernel_size
        doc["pixel_values"] = torch.rand(
            1, patches, 3 * width**2, generator = generator, dtype = torch.float64
        )
        doc["image_position_ids"] = torch.stack(
            [torch.arange(patches) % 2, torch.arange(patches) // 2], -1
        )[None]
    return doc


def _loss_and_grads(model, batches):
    model.zero_grad()
    total = 0.0
    for batch in batches:
        labels = batch["labels"]
        inputs = {k: v for k, v in batch.items() if k != "labels"}
        logits = model(**inputs, use_cache = False).logits
        loss = torch.nn.functional.cross_entropy(
            logits[0, :-1], labels[0, 1:], ignore_index = -100, reduction = "sum"
        )
        loss.backward()
        total += loss.item()
    return total, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _relative_error(grads, reference):
    return {
        n: ((grads[n] - g).norm() / g.norm()).item() for n, g in reference.items() if g.norm() > 0
    }


def test_packed_image_rows_train_like_each_document_alone():
    model = build("gemma4_unified", lora = False).double()
    assert model.config.get_text_config().use_bidirectional_attention == "vision"
    assert mm_packing.prepare_packed_multimodal_model(model) is None
    g = torch.Generator().manual_seed(0)
    # Two images of different sizes around a text-only document.
    docs = [_document(model.config, n, p, g) for n, p in ((12, 6), (9, 0), (14, 4))]
    loss, grads = _loss_and_grads(model, docs)
    packed = mm_packing.pack_multimodal_documents(docs)
    packed_loss, packed_grads = _loss_and_grads(model, [packed])
    assert packed_loss == pytest.approx(loss, rel = 1e-6)
    assert packed_grads.keys() == grads.keys() and any("vision" in n for n in grads)
    assert max(_relative_error(packed_grads, grads).values()) < 1e-4

    # Without the per-document positions the documents mix: the same check must see that.
    mixed = {k: v for k, v in packed.items() if k not in ("position_ids", "packed_seq_lengths")}
    _, mixed_grads = _loss_and_grads(model, [mixed])
    assert max(_relative_error(mixed_grads, grads).values()) > 1e-2
