# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Padding-free multimodal packing for Qwen4 VLMs (qwen4_exp), on a tiny random model built from the real
transformers classes: per-token loss and gradients of a packed row equal the padded batch, with images in
several documents and documents whose image tokens sit right at a packed boundary. The vision tower never
sees the text model's packed-row kwargs. GDN gets exact per-document reference kernels (CPU)."""

import pytest
import torch

qm = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig  # noqa: E402

from tests.utils.test_qwen4_exp_ple_packing import (  # noqa: E402, F401
    EOS,
    reference_gdn_kernels,
)
from unsloth.utils import mm_packing  # noqa: E402

IMAGE, VIDEO, V_START, V_END = 500, 501, 502, 503
PAD = 0
PATCH_DIM = 3 * 2 * 16 * 16
# Text-model packed-row kwargs: none may reach the vision tower.
TEXT_ROW_KWARGS = {
    "packed_seq_lengths",
    "cu_seq_lens_q",
    "cu_seq_lens_k",
    "max_length_q",
    "max_length_k",
    "seq_idx",
}


def _tiny_vlm():
    torch.manual_seed(0)
    config = Qwen4ExpConfig(
        text_config = dict(
            vocab_size = 512,
            hidden_size = 64,
            num_hidden_layers = 4,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 16,
            linear_conv_kernel_dim = 4,
            linear_key_head_dim = 16,
            linear_value_head_dim = 16,
            linear_num_key_heads = 2,
            linear_num_value_heads = 4,
            moe_intermediate_size = 32,
            shared_expert_intermediate_size = 32,
            num_experts = 4,
            num_experts_per_tok = 2,
            full_attention_interval = 4,
            hc_count = 4,
            hc_lowrank = 8,
            ple_layer_ids = [2],
            ple_embed_dim = 48,
            ple_conv_kernel_size = 4,
            ngram_size = 3,
            heads_per_ngram = 2,
            ngram_vocab_size_base = 1000,
            split_ngram_parts = 4,
            indexer_n_heads = 2,
            indexer_kv_heads = 1,
            indexer_head_dim = 16,
            indexer_budget = 2048,
            indexer_compress_ratio = 4,
            output_gate_type = "sigmoid",
            eos_token_id = EOS,
            bos_token_id = EOS,
            pad_token_id = PAD,
            rope_parameters = {
                "mrope_interleaved": True,
                "mrope_section": [1, 1, 0],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
        ),
        vision_config = dict(
            depth = 2,
            hidden_size = 32,
            intermediate_size = 64,
            num_heads = 4,
            patch_size = 16,
            temporal_patch_size = 2,
            spatial_merge_size = 2,
            out_hidden_size = 64,
            num_position_embeddings = 64,
        ),
        image_token_id = IMAGE,
        video_token_id = VIDEO,
        vision_start_token_id = V_START,
        vision_end_token_id = V_END,
    )
    config._attn_implementation = "sdpa"
    config.text_config._attn_implementation = "sdpa"
    config.vision_config._attn_implementation = "sdpa"
    model = qm.Qwen4ExpForConditionalGeneration(config).train()
    # HF init zeroes the PLE conv; a trained checkpoint does not.
    (ple,) = [m for m in model.modules() if isinstance(m, qm.Qwen4ExpTextPLELayer)]
    with torch.no_grad():
        ple.conv1d.weight.copy_(
            0.5 * torch.randn(ple.conv1d.weight.shape, generator = torch.Generator().manual_seed(3))
        )
    return model, ple


def _doc(g, pre, grids, post):
    """One processor-style document: text, then per image <start> image tokens <end>, then text."""
    ids = list(torch.randint(8, 400, (pre,), generator = g).tolist())
    pixels = []
    for t, h, w in grids:
        ids += [V_START] + [IMAGE] * (t * h * w // 4) + [V_END]
        pixels.append(torch.randn(t * h * w, PATCH_DIM, generator = g))
    ids += torch.randint(8, 400, (post,), generator = g).tolist() + [EOS]
    input_ids = torch.tensor([ids])
    doc = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": input_ids.masked_fill(input_ids >= V_START, -100).masked_fill(
            input_ids == IMAGE, -100
        ),
        "mm_token_type_ids": (input_ids == IMAGE).to(torch.int32),
    }
    if grids:
        doc["pixel_values"] = torch.cat(pixels)
        doc["image_grid_thw"] = torch.tensor(grids)
    return doc


def _documents():
    g = torch.Generator().manual_seed(1)
    return [
        _doc(g, 5, [(1, 4, 4)], 9),  # image mid document
        _doc(g, 0, [(1, 4, 8)], 6),  # image tokens open the document, right after a packed boundary
        _doc(g, 13, [], 4),  # text only
        _doc(g, 3, [(1, 2, 4), (1, 4, 4)], 0),  # two images, the last one closes the document
        _doc(g, 7, [], 2),
    ]


def _padded(docs):
    width = max(d["input_ids"].shape[1] for d in docs)
    batch = {}
    for key, fill in (
        ("input_ids", PAD),
        ("attention_mask", 0),
        ("labels", -100),
        ("mm_token_type_ids", 0),
    ):
        rows = [d[key][0] for d in docs]
        batch[key] = torch.stack(
            [torch.cat([r, r.new_full((width - r.numel(),), fill)]) for r in rows]
        )
    with_images = [d for d in docs if "pixel_values" in d]
    batch["pixel_values"] = torch.cat([d["pixel_values"] for d in with_images])
    batch["image_grid_thw"] = torch.cat([d["image_grid_thw"] for d in with_images])
    return batch


def _token_losses(model, batch):
    """Per-token next-token loss [rows, T - 1] (ignored targets 0) and the model's own mean loss."""
    out = model(**batch, use_cache = False)
    labels = batch["labels"]
    losses = torch.nn.functional.cross_entropy(
        out.logits[:, :-1].float().transpose(1, 2), labels[:, 1:], reduction = "none"
    )
    return losses, out.loss


def _grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _prepare(model, monkeypatch):
    monkeypatch.setenv("UNSLOTH_VLM_MROPE_PACKING", "1")
    return mm_packing.prepare_packed_multimodal_model(model)


def test_qwen4_is_a_supported_mrope_packing_type():
    assert {"qwen4_exp", "qwen4_moe"} <= mm_packing.MROPE_PACKED_MULTIMODAL_MODEL_TYPES
    assert {"qwen4_exp", "qwen4_moe"} <= mm_packing.SUPPORTED_PACKED_MULTIMODAL_MODEL_TYPES


def test_packed_qwen4_vlm_matches_padded_loss_and_grads(reference_gdn_kernels, monkeypatch):
    model, ple = _tiny_vlm()
    rope_index = _prepare(model, monkeypatch)
    assert rope_index is not None
    docs = _documents()

    padded = _padded(docs)
    pad_losses, _ = _token_losses(model, padded)
    pad_losses.sum().backward()
    pad_grads = _grads(model)
    model.zero_grad()

    packed = mm_packing.pack_multimodal_documents(docs, rope_index = rope_index)
    assert packed["position_ids"].shape[:2] == (4, 1)
    ple._unsloth_varlen_conv_hit = ple._unsloth_varlen_embedding_hit = False
    row_losses, _ = _token_losses(model, packed)
    row_losses.sum().backward()
    row_grads = _grads(model)
    assert ple._unsloth_varlen_conv_hit and ple._unsloth_varlen_embedding_hit

    # Per document, its tokens' losses in the packed row equal its row of the padded batch.
    start = 0
    for i, d in enumerate(docs):
        n = d["input_ids"].shape[1]
        torch.testing.assert_close(
            row_losses[0, start : start + n - 1], pad_losses[i, : n - 1], rtol = 1e-4, atol = 1e-5
        )
        if start + n - 1 < row_losses.shape[1]:
            # The boundary target (the next document's first token) is ignored.
            assert row_losses[0, start + n - 1] == 0
        start += n
    assert start == packed["input_ids"].shape[1]

    assert pad_grads.keys() == row_grads.keys()
    assert any("visual" in n for n in row_grads)
    for name, grad in pad_grads.items():
        torch.testing.assert_close(row_grads[name], grad, rtol = 1e-3, atol = 1e-5, msg = name)


def test_changing_one_document_leaves_the_others_alone(reference_gdn_kernels, monkeypatch):
    model, _ = _tiny_vlm()
    rope_index = _prepare(model, monkeypatch)
    docs = _documents()
    outs = []
    for seed in (5, 6):
        changed = dict(docs[1])
        changed["pixel_values"] = torch.randn(
            changed["pixel_values"].shape, generator = torch.Generator().manual_seed(seed)
        )
        batch = mm_packing.pack_multimodal_documents(
            [docs[0], changed, *docs[2:]], rope_index = rope_index
        )
        outs.append(model(**batch, use_cache = False).logits.detach())
    a, b = docs[0]["input_ids"].shape[1], docs[1]["input_ids"].shape[1]
    assert (outs[0][:, a : a + b] - outs[1][:, a : a + b]).abs().max() > 0
    torch.testing.assert_close(outs[0][:, :a], outs[1][:, :a])
    torch.testing.assert_close(outs[0][:, a + b :], outs[1][:, a + b :])


def test_vision_tower_never_sees_text_row_kwargs(reference_gdn_kernels, monkeypatch):
    model, _ = _tiny_vlm()
    rope_index = _prepare(model, monkeypatch)
    seen = []

    def record(module, args, kwargs):
        seen.append(set(kwargs))

    visual = model.model.visual
    handles = [visual.register_forward_pre_hook(record, with_kwargs = True)]
    handles += [
        m.register_forward_pre_hook(record, with_kwargs = True)
        for m in visual.modules()
        if isinstance(m, (qm.Qwen4ExpVisionBlock, qm.Qwen4ExpVisionAttention))
    ]
    try:
        batch = mm_packing.pack_multimodal_documents(_documents(), rope_index = rope_index)
        model(**batch, use_cache = False).logits.sum().backward()
    finally:
        for h in handles:
            h.remove()
    assert len(seen) == 1 + 2 * model.config.vision_config.depth
    assert all(not keys & TEXT_ROW_KWARGS for keys in seen), seen
