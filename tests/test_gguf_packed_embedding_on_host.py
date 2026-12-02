# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""A packed GGUF load whose input embedding will be offloaded decodes it straight into host RAM, so the 16-bit
table never sits on the card beside the packed blocks (the load peak that decides which quant fits)."""

import contextlib

import pytest
import torch
from torch import nn

from unsloth.models import gguf_packed as gp
from tests.test_gguf_packed_lora import _LAYERS, _VOCAB, _new_gguf_path, _write_llama_gguf


def _on_host(active = True):
    # main has no such scope: the load then runs as before, and the asserts below fail on it.
    scope = getattr(gp, "gguf_input_embedding_on_host", None)
    return contextlib.nullcontext() if scope is None else scope(active)


def _load(path, monkeypatch, on_host):
    from transformers import AutoModelForCausalLM

    calls = []
    decode = gp._dequantize_gguf_rows

    def spy(packed, ggml_type, rows, cols, dtype, *args, **kwargs):
        out = decode(packed, ggml_type, rows, cols, dtype, *args, **kwargs)
        calls.append({"rows": rows, "device": kwargs.get("device"), "out": out.device.type})
        return out

    monkeypatch.setattr(gp, "_dequantize_gguf_rows", spy)
    with gp.gguf_packed_load(), _on_host(on_host):
        model = AutoModelForCausalLM.from_pretrained(
            path,
            gguf_file = "tiny.gguf",
            dtype = torch.float32,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    return model, calls


def test_offloaded_embedding_is_decoded_on_the_host(tmp_path, monkeypatch):
    """Device spy: the packed blocks stand on an accelerator (CPU here, so the check is patched); the embedding
    table must be allocated on the host, never where the blocks are, and lm_head stays where it was."""
    _new_gguf_path()
    _write_llama_gguf(tmp_path / "tiny.gguf")
    reference, _ = _load(tmp_path, monkeypatch, on_host = False)
    monkeypatch.setattr(gp, "_on_accelerator", lambda tensor: True, raising = False)
    model, calls = _load(tmp_path, monkeypatch, on_host = True)

    embed = [c for c in calls if c["rows"] == _VOCAB]
    assert len(embed) == 2, calls  # embed_tokens and lm_head, both vocab rows
    assert embed[0]["device"] == "cpu" and embed[0]["out"] == "cpu", embed
    assert embed[1]["device"] is None, "lm_head is decoded where its blocks are"
    table = model.get_input_embeddings()
    assert getattr(table, "_unsloth_gguf_embedding_home", None) == torch.device("cpu")
    assert getattr(model, "_unsloth_gguf_embedding_home", None) == torch.device("cpu")
    assert model._unsloth_gguf_packed_census.get("embedding_on_host") == "model.embed_tokens"
    # Same table, same model.
    assert torch.equal(table.weight, reference.get_input_embeddings().weight)
    ids = torch.randint(0, _VOCAB, (2, 9))
    with torch.no_grad():
        assert torch.equal(model(input_ids = ids).logits, reference(input_ids = ids).logits)


def test_no_host_decode_without_offload(tmp_path, monkeypatch):
    _new_gguf_path()
    _write_llama_gguf(tmp_path / "tiny.gguf")
    monkeypatch.setattr(gp, "_on_accelerator", lambda tensor: True, raising = False)
    model, calls = _load(tmp_path, monkeypatch, on_host = False)
    assert all(c["device"] is None for c in calls)
    assert not hasattr(model.get_input_embeddings(), "_unsloth_gguf_embedding_home")
    assert "embedding_on_host" not in model._unsloth_gguf_packed_census


def test_tied_or_host_embedding_is_not_decoded_on_the_host(monkeypatch):
    if not hasattr(gp, "_host_decoded_input_embedding"):
        pytest.fail("main has no host decode")

    class Config:
        def __init__(self, tied):
            self.tie_word_embeddings = tied

        def get_text_config(self):
            return self

    class Model(nn.Module):
        def __init__(self, tied):
            super().__init__()
            self.config = Config(tied)
            self.embed = nn.Embedding(4, 2)
            self.head = nn.Linear(2, 4, bias = False)
            if tied:
                self.head.weight = self.embed.weight

        def get_input_embeddings(self):
            return self.embed

    with gp.gguf_input_embedding_on_host(True):
        # Blocks already on the host: nothing to move.
        assert gp._host_decoded_input_embedding(Model(False), None) is None
        monkeypatch.setattr(gp, "_on_accelerator", lambda tensor: True)
        untied, tied = Model(False), Model(True)
        assert gp._host_decoded_input_embedding(untied, untied.head) is untied.embed
        # lm_head reads the same table: it has to stay on the card.
        assert gp._host_decoded_input_embedding(tied, tied.head) is None
        split = Model(False)
        split.hf_device_map = {"embed": 0, "head": 1}
        assert gp._host_decoded_input_embedding(split, split.head) is None
    assert gp._host_decoded_input_embedding(untied, untied.head) is None


@pytest.mark.parametrize(
    "mode, needed, tight, kept",
    [
        (True, None, None, True),
        ("auto", None, True, True),
        ("auto", None, False, False),
        ("auto", True, False, True),
        # The block swap plan said the card has room: no reserve rule, as on main.
        ("auto", False, True, False),
        (False, None, None, False),
    ],
)
def test_settle_keeps_or_returns_the_table(monkeypatch, mode, needed, tight, kept):
    from unsloth.models import vision

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(8, 4)
            self.head = nn.Linear(4, 8, bias = False)

        def get_input_embeddings(self):
            return self.embed

        def get_output_embeddings(self):
            return self.head

    model = Model()
    home = torch.device("cpu")
    # FastLanguageModel rebuilds the embedding module after the load: only the model keeps the mark.
    setattr(model, gp.GGUF_EMBEDDING_HOME, home)
    seen = []
    monkeypatch.setattr(vision, "embedding_tight_at_load", lambda *a, **k: seen.append(a) or tight)
    moved = []
    monkeypatch.setattr(model.embed, "to", lambda device: moved.append(device), raising = False)
    hooked = []
    # Kept: the same offload main runs, so extra tables (Gemma per-layer) move too.
    monkeypatch.setattr(
        vision, "offload_input_embedding", lambda m, embeddings = None: hooked.append("all")
    )
    monkeypatch.setattr(
        vision, "_offload_embedding_for_room", lambda m, require_frozen: hooked.append("room")
    )
    assert vision.settle_gguf_host_embedding(model, mode, 64, needed = needed) is kept
    assert not hasattr(model.embed, gp.GGUF_EMBEDDING_HOME)
    assert not hasattr(model, gp.GGUF_EMBEDDING_HOME)
    assert hooked == ([("room" if mode == "auto" else "all")] if kept else [])
    assert moved == ([] if kept else [home])
    if mode == "auto" and needed is None:
        # The table is counted as if it were on its card.
        assert seen and seen[0][1] == 8 * 4 * 4 and seen[0][2] == home
    # A second call (get_peft_model, a reload) is a no-op.
    assert vision.settle_gguf_host_embedding(model, mode, 64, needed = needed) is False
