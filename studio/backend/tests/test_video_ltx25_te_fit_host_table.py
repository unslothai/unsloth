# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 encoder worker, 8 GB card, input table that is not a Linux file view (every table on Windows): the fit
tier keeps the table on the host, as it does for a file view, instead of pricing it on the card and encoding on the
CPU. Uses the real ``keep_on_host``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def _model(
    width = 512,
    layers = 4,
    vocab = 4096,
):
    """Gemma 4 layout: an input table larger than a layer (the real one is 1920 MiB against ~200 MiB a layer)."""

    class StackModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            language = torch.nn.Module()
            language.embed_tokens = torch.nn.Embedding(vocab, width)
            language.layers = torch.nn.ModuleList(
                torch.nn.Linear(width, width) for _ in range(layers)
            )
            language.norm = torch.nn.LayerNorm(width)
            inner = torch.nn.Module()
            inner.language_model = language
            self.model = inner
            self.dtype = torch.float32

        def get_input_embeddings(self):
            return self.model.language_model.embed_tokens

        def forward(
            self,
            input_ids,
            attention_mask = None,
            output_hidden_states = True,
            use_cache = None,
        ):
            language = self.model.language_model
            h = language.embed_tokens(input_ids)
            states = [h]
            for layer in language.layers:
                h = torch.tanh(layer(h))
                states.append(h)
            return SimpleNamespace(hidden_states = tuple(states))

    return StackModel()


@pytest.fixture
def windows_card(monkeypatch):
    """A discrete 8 GB card on Windows: ``file_mapped`` is False for every table there."""
    from core.inference import diffusion_te_embed_host as embed_host
    from core.inference import video_ltx25_te_worker as worker

    monkeypatch.setattr(embed_host.sys, "platform", "win32")
    monkeypatch.setattr(worker, "_discrete_card", lambda device: True)
    monkeypatch.setattr(worker, "ENCODE_MARGIN_MIB", 10)
    monkeypatch.setattr(worker, "STREAM_ENCODE_FIT_MARGIN_MIB", 3)
    for env in (worker.STREAM_ENCODE_ENV, worker.STREAM_FIT_ENV, embed_host.EMBED_HOST_ENV):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.delenv(
        getattr(worker, "FIT_HOST_TABLE_ENV", "UNSLOTH_LTX25_TE_FIT_HOST_TABLE"), raising = False
    )
    return worker


def _room(monkeypatch, free_mib):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free_mib << 20, 8 << 30))


def _fit_with_table_on_host(worker, model):
    # The fit price with the 8 MiB table off the card (what Linux gets for its file-view table).
    return worker._stream_fit_need_mib(worker._stream_parts(model)) - 8


def test_a_table_that_is_not_a_file_view_streams_on_the_fit_tier(monkeypatch, windows_card):
    worker = windows_card
    from core.inference.diffusion_te_embed_host import file_mapped, is_host_embedding

    model = _model()
    table = model.get_input_embeddings()
    assert not file_mapped(table.weight.data)
    fit = _fit_with_table_on_host(worker, model)
    _room(monkeypatch, fit)  # room for the encode, not for the table as well
    config = {"device": "cuda:0", "resident": False}
    device, stream = worker._encode_plan(config, model)
    assert device == "cuda:0" and stream is not None
    assert config["_plan"]["stream_fit"] is True
    assert config["_plan"]["stream_fit_need_mib"] == fit
    # Hooked, so ``_Onload`` and the own / pin copies skip it: the streamed encode never puts it on the card.
    assert config["_embed_host_bytes"] == 8 << 20 and is_host_embedding(table)


def test_the_kill_switch_restores_the_file_view_only_rule(monkeypatch, windows_card):
    worker = windows_card
    monkeypatch.setenv("UNSLOTH_LTX25_TE_FIT_HOST_TABLE", "0")
    model = _model()
    _room(monkeypatch, _fit_with_table_on_host(worker, model))
    config = {"device": "cuda:0", "resident": False}
    assert worker._encode_plan(config, model) == ("cpu", None)
    assert config["_embed_host_bytes"] == 0


def test_a_card_that_met_the_conservative_need_is_untouched(monkeypatch, windows_card):
    """12 GB and larger: no early host-kept table, the run path keeps its Linux-only rule."""
    worker = windows_card
    from core.inference.diffusion_te_embed_host import is_host_embedding, keep_on_host

    model = _model()
    _room(monkeypatch, worker._stream_need_mib(worker._stream_parts(model)))
    config = {"device": "cuda:0", "resident": False}
    device, stream = worker._encode_plan(config, model)
    assert device == "cuda:0" and stream is not None
    assert "_plan" not in config and "_embed_host_bytes" not in config
    assert not is_host_embedding(model.get_input_embeddings())
    assert keep_on_host(model) == 0  # the default (run path) still needs a Linux file view


def test_the_host_table_gathers_the_same_rows(monkeypatch, windows_card):
    from core.inference.diffusion_te_embed_host import keep_on_host, set_device

    model = _model()
    ids = torch.tensor([[3, 17, 4095, 0]])
    want = model(ids).hidden_states
    assert keep_on_host(model, mapped_only = False) == 8 << 20
    set_device(model, "cpu")
    got = model(ids).hidden_states
    assert all(torch.equal(a, b) for a, b in zip(want, got))
