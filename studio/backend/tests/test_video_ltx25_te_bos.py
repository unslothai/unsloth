# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The LTX-2.5 encoder worker starts every prompt with ``<bos>``, as ltx-core's ``LTXGemmaTokenizer`` does. Gemma 4's
tokenizer (LTX-2.5) adds no ``<bos>`` with ``add_special_tokens=True``; Gemma 3's does, and keeps the stock ids. The
tokenizers here are real ``PreTrainedTokenizerFast`` objects: one without a post-processor (Gemma 4's behaviour),
one whose template adds ``<bos>`` (Gemma 3's). UNSLOTH_LTX25_TE_BOS=0 keeps the stock ids."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("tokenizers")
from tokenizers import Tokenizer, models, pre_tokenizers, processors  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from core.inference import video_ltx25_te_worker as worker  # noqa: E402

MAX_LEN = 8
WORDS = ["a", "woman", "gives", "high", "five", "then", "walks", "out", "of", "frame"]
PROMPTS = [
    "a woman gives a high five",
    "  then walks out  ",
    "a woman gives a high five then walks out of frame",  # longer than MAX_LEN
    "",
    "<bos>a woman",  # already starts with it
]


def _tokenizer(adds_bos: bool) -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3}
    vocab.update({w: 4 + i for i, w in enumerate(WORDS)})
    core = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    if adds_bos:
        core.post_processor = processors.TemplateProcessing(
            single = "<bos> $A", special_tokens = [("<bos>", 2)]
        )
    tok = PreTrainedTokenizerFast(
        tokenizer_object = core,
        bos_token = "<bos>",
        eos_token = "<eos>",
        pad_token = "<pad>",
        unk_token = "<unk>",
    )
    tok.padding_side = "left"
    return tok


def _ltx_core(tok, text: str, max_len: int):
    """ltx-core ``LTXGemmaTokenizer.tokenize_with_weights`` (packages/ltx-core/.../gemma/tokenizer.py)."""
    ids = tok(text.strip(), padding = False, truncation = True, max_length = max_len).input_ids
    if not ids or ids[0] != tok.bos_token_id:
        ids = [tok.bos_token_id, *ids][:max_len]
    out = tok.pad(
        {"input_ids": [ids]},
        padding = "max_length",
        max_length = max_len,
        return_tensors = "pt",
        return_attention_mask = True,
    )
    return out.input_ids[0], out.attention_mask[0]


def _stock(tok, texts, max_len):
    return tok(
        [str(p).strip() for p in texts],
        padding = "max_length",
        max_length = max_len,
        truncation = True,
        add_special_tokens = True,
        return_tensors = "pt",
    )


@pytest.fixture
def captured(monkeypatch):
    """Runs the worker's real ``_encode_on`` (its tokenization included) with the encode itself stubbed."""
    seen = []

    def fake_run(model, config, inputs, device, stream):
        seen.append(inputs)
        return torch.zeros(1), torch.zeros(1)

    monkeypatch.setattr(worker, "_encode_plan", lambda config, model, reserved = None: ("cpu", None))
    monkeypatch.setattr(worker, "_run_encode", fake_run)
    monkeypatch.delenv("UNSLOTH_LTX25_TE_BOS", raising = False)
    return seen


def test_gemma4_prompts_start_with_bos_like_ltx_core(captured):
    tok = _tokenizer(adds_bos = False)
    assert tok("a woman").input_ids[0] != tok.bos_token_id  # the Gemma 4 behaviour this guards
    worker._encode_on(tok, None, {"resident": True}, PROMPTS, MAX_LEN)
    (inputs,) = captured
    for row, text in enumerate(PROMPTS):
        ids, mask = _ltx_core(tok, text, MAX_LEN)
        assert inputs.input_ids[row].tolist() == ids.tolist(), text
        assert inputs.attention_mask[row].tolist() == mask.tolist(), text
        first = int(mask.argmax())
        assert int(inputs.input_ids[row, first]) == tok.bos_token_id
    # one <bos> only, even for the prompt that already carried it
    assert (inputs.input_ids[4] == tok.bos_token_id).sum() == 1


def test_per_row_encode_gets_bos_too(captured):
    tok = _tokenizer(adds_bos = False)
    worker._encode_on(tok, None, {"resident": True}, PROMPTS[:2], MAX_LEN, rows = True)
    (inputs,) = captured
    for one, text in zip(inputs, PROMPTS[:2]):
        ids, mask = _ltx_core(tok, text, MAX_LEN)
        assert one.input_ids[0].tolist() == ids.tolist()
        assert one.attention_mask[0].tolist() == mask.tolist()


def test_gemma3_tokenizer_keeps_the_stock_ids(captured):
    tok = _tokenizer(adds_bos = True)
    worker._encode_on(tok, None, {"resident": True}, PROMPTS[:3], MAX_LEN)
    (inputs,) = captured
    stock = _stock(tok, PROMPTS[:3], MAX_LEN)
    assert torch.equal(inputs.input_ids, stock.input_ids)
    assert torch.equal(inputs.attention_mask, stock.attention_mask)
    for row, text in enumerate(PROMPTS[:3]):
        ids, _ = _ltx_core(tok, text, MAX_LEN)
        assert inputs.input_ids[row].tolist() == ids.tolist()


def test_kill_switch_keeps_the_stock_ids(captured, monkeypatch):
    monkeypatch.setenv("UNSLOTH_LTX25_TE_BOS", "0")
    tok = _tokenizer(adds_bos = False)
    worker._encode_on(tok, None, {"resident": True}, PROMPTS, MAX_LEN)
    (inputs,) = captured
    stock = _stock(tok, PROMPTS, MAX_LEN)
    assert torch.equal(inputs.input_ids, stock.input_ids)
    assert torch.equal(inputs.attention_mask, stock.attention_mask)


def test_training_caption_cache_key_changes_with_bos(monkeypatch):
    """LTX-2.5 LoRA training encodes captions through the same worker; its on-disk caption cache must not hand back
    embeddings encoded without ``<bos>``."""
    import types

    import core.inference.video_ltx25 as v25
    from core.training import diffusion_dit_trainer as dit

    cfg = types.SimpleNamespace(base_model = "Lightricks/LTX-2.5-Diffusers", hf_token = None)
    monkeypatch.setattr(v25, "ltx25_te_prequant_sources", lambda quant, base: {})
    monkeypatch.setenv(v25.LTX25_TE_QUANT_ENV, "0")
    monkeypatch.delenv("UNSLOTH_LTX25_TE_BOS", raising = False)
    with_bos = dit._ltx25_conditioning_key(cfg)
    monkeypatch.setenv("UNSLOTH_LTX25_TE_BOS", "0")
    without = dit._ltx25_conditioning_key(cfg)
    assert with_bos != without
    assert without == "te-bf16-pack"  # the kill switch keeps the old key, so old caches still hit
