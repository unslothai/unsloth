# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Gemma 4 decodes through CUDA graphs with its per-layer embedding table in host RAM: the rows are looked up before
the replay. On the host, through the stand-in backend of test_generic_decode_graphs."""

import os
import sys
import types

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)

import unsloth.models._generic_decode_graphs as GG
from unsloth.models import vision

import transformers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_generic_decode_graphs import _ids  # noqa: E402
from test_generic_decode_graphs_default import _HostEmbedding, host  # noqa: E402, F401

GEMMA4 = "trl-internal-testing/tiny-Gemma4ForConditionalGeneration"
pytestmark = pytest.mark.skipif(
    not hasattr(transformers, "Gemma4ForConditionalGeneration"), reason = "needs Gemma 4"
)


@pytest.fixture
def gemma4():
    torch.manual_seed(0)
    model = transformers.Gemma4ForConditionalGeneration.from_pretrained(
        GEMMA4, dtype = torch.float32
    ).eval()
    model._old_generate = model.generate
    model.generate = types.MethodType(vision.unsloth_base_fast_generate, model)
    return model


class _Force(transformers.LogitsProcessor):
    """Makes the third new token of every row `token`."""

    def __init__(self, token, at):
        self.token, self.at = token, at

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == self.at:
            scores = torch.full_like(scores, float("-inf"))
            scores[:, self.token] = 0
        return scores


def _gen(
    model,
    bsz = 2,
    new = 12,
    force = None,
):
    ids, mask = _ids(model, bsz)
    processors = [] if force is None else [_Force(force, ids.shape[1] + 2)]
    out = model.generate(
        input_ids = ids,
        attention_mask = mask,
        max_new_tokens = new,
        min_new_tokens = new,
        do_sample = False,
        pad_token_id = 0,
        logits_processor = transformers.LogitsProcessorList(processors),
        output_logits = True,
        return_dict_in_generate = True,
    )
    return out.sequences, torch.stack(out.logits)


def _eager(model, monkeypatch, **kwargs):
    monkeypatch.setenv("UNSLOTH_DECODE_GENERIC_GRAPHS", "0")
    out = _gen(model, **kwargs)
    monkeypatch.delenv("UNSLOTH_DECODE_GENERIC_GRAPHS")
    model.__dict__.pop(GG._ATTR, None)
    return out


def _track(host, monkeypatch):
    inside = [False]
    record = host.record.__func__

    def tracked(fn):
        def run():
            inside[0] = True
            try:
                return fn()
            finally:
                inside[0] = False

        return run

    monkeypatch.setattr(
        host,
        "record",
        classmethod(lambda cls, pool, fn, cache: record(cls, pool, tracked(fn), cache)),
    )
    return inside


class _HostTable(_HostEmbedding):
    """The table's lookup, scaled as Gemma's: its weight is off the card."""

    def __init__(self, real, inside):
        super().__init__(real, inside)
        self.scale = real.embed_scale.detach().clone()
        self.seen = []

    def forward(self, ids):
        self.seen.append(ids.clone())
        return super().forward(ids) * self.scale


def _offload(host, model, monkeypatch):
    inside = _track(host, monkeypatch)
    text = model.model.language_model
    table = text.embed_tokens_per_layer = _HostTable(text.embed_tokens_per_layer, inside)
    monkeypatch.setattr(type(model), "device", property(lambda self: torch.device("cpu")))
    return table


@pytest.mark.parametrize("bsz", [1, 2])
def test_host_table_replays_like_eager(host, gemma4, monkeypatch, bsz):
    tokens, logits = _eager(gemma4, monkeypatch, bsz = bsz)
    table = _offload(host, gemma4, monkeypatch)
    got, got_logits = _gen(gemma4, bsz = bsz)
    s = GG.stats(gemma4)
    assert s["captures"] == 1 and s["replays"] >= 9, s
    assert torch.equal(tokens, got) and torch.equal(logits, got_logits)
    assert table.calls and not any(table.calls)  # no lookup inside a capture or replay


def test_placeholder_token_reads_the_pad_row(host, gemma4, monkeypatch):
    image = gemma4.config.image_token_id
    tokens, logits = _eager(gemma4, monkeypatch, force = image)
    table = _offload(host, gemma4, monkeypatch)
    got, got_logits = _gen(gemma4, force = image)
    assert GG.stats(gemma4)["replays"] >= 9
    assert (got == image).any() and not any((ids == image).any() for ids in table.seen)
    assert torch.equal(tokens, got) and torch.equal(logits, got_logits)


def test_input_embedding_and_table_in_host_ram(host, gemma4, monkeypatch):
    head = gemma4.get_output_embeddings()
    head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad = False)
    tokens, logits = _eager(gemma4, monkeypatch)
    table = _offload(host, gemma4, monkeypatch)
    real = gemma4.get_input_embeddings()
    embedding = _HostTable(real, [False])
    gemma4.set_input_embeddings(embedding)
    got, got_logits = _gen(gemma4)
    s = GG.stats(gemma4)
    assert s["replays"] >= 9, s
    assert torch.equal(tokens, got) and torch.equal(logits, got_logits)
    assert not any(table.calls)


def test_off_switch_and_unhooked_table_decode_eagerly(host, gemma4, monkeypatch):
    table = _offload(host, gemma4, monkeypatch)
    monkeypatch.setenv("UNSLOTH_DECODE_HOST_EMBEDDING_GRAPHS", "0")
    assert GG._fingerprint(gemma4) is None
    monkeypatch.delenv("UNSLOTH_DECODE_HOST_EMBEDDING_GRAPHS")
    first = GG._fingerprint(gemma4)
    assert first is not None
    table.weight = torch.nn.Parameter(torch.empty_like(table.weight), requires_grad = False)
    assert GG._fingerprint(gemma4) not in (None, first)
    table._unsloth_offload_hooks_installed = False
    assert GG._fingerprint(gemma4) is None


def test_gemma3n_ids_past_the_table_read_row_zero():
    config = types.SimpleNamespace(
        model_type = "gemma3n", text_config = types.SimpleNamespace(vocab_size_per_layer_input = 10)
    )
    ids = torch.tensor([[3], [12]])
    assert GG._table_ids(types.SimpleNamespace(config = config), ids).tolist() == [[3], [0]]
