# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 encoder worker on a short card (8 GB): the streamed encode is priced at what it holds before the CPU
fallback, while a card that met the conservative streamed need keeps exactly its old plan."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def _model(
    width = 512,
    layers = 4,
    vocab = 4096,
):
    """Gemma 4 layout: an input table larger than the layers (the real one is 1920 MiB against ~200 MiB a layer)."""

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
            inner.vision_tower = torch.nn.Linear(width, width)
            self.model = inner
            self.dtype = torch.float32

        def get_input_embeddings(self):
            return self.model.language_model.embed_tokens

        def forward(
            self,
            input_ids,
            attention_mask,
            output_hidden_states,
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


def _patch_card(monkeypatch, worker, free_mib):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free_mib << 20, 8 << 30))


@pytest.fixture
def short_card(monkeypatch):
    """A discrete card whose input table the encode keeps on the host (as ``keep_on_host`` does for a file view)."""
    from core.inference import diffusion_te_embed_host as embed_host
    from core.inference import video_ltx25_te_worker as worker

    calls = []

    def keep_on_host(model):
        emb = model.get_input_embeddings()
        emb.__dict__[embed_host.ATTR] = ["hooks"]
        calls.append(emb)
        return emb.weight.numel() * emb.weight.element_size()

    monkeypatch.setattr(embed_host, "keep_on_host", keep_on_host)
    monkeypatch.setattr(worker, "_discrete_card", lambda device: True)
    monkeypatch.setattr(worker, "ENCODE_MARGIN_MIB", 10)
    monkeypatch.setattr(worker, "STREAM_ENCODE_FIT_MARGIN_MIB", 3)
    monkeypatch.delenv(worker.STREAM_ENCODE_ENV, raising = False)
    monkeypatch.delenv(worker.STREAM_FIT_ENV, raising = False)
    return calls


def test_the_streamed_fit_need_leaves_out_a_host_kept_table_and_the_whole_onload_margin(short_card):
    from core.inference import video_ltx25_te_worker as worker

    model = _model()
    parts = worker._stream_parts(model)
    conservative = worker._stream_need_mib(parts)
    # The 8 MiB table is in the conservative price, not yet host-kept.
    assert worker._stream_fit_need_mib(parts) == conservative - 10 + 3
    from core.inference.diffusion_te_embed_host import ATTR

    model.get_input_embeddings().__dict__[ATTR] = ["hooks"]
    assert worker._stream_fit_need_mib(parts) == conservative - 10 + 3 - 8


def test_a_short_card_streams_at_the_measured_need_instead_of_the_cpu(monkeypatch, short_card):
    from core.inference import video_ltx25_te_worker as worker

    model = _model()
    parts = worker._stream_parts(model)
    conservative = worker._stream_need_mib(parts)
    config = {"device": "cuda:0", "resident": False}
    _patch_card(monkeypatch, worker, conservative - 1)
    device, stream = worker._encode_plan(config, model)
    assert device == "cuda:0" and stream is not None
    fit = config["_plan"]["stream_fit_need_mib"]
    assert fit < conservative - 8  # the table and the whole-onload margin are out
    assert config["_plan"] == {
        "room_mib": conservative - 1,
        "stream_need_mib": conservative,
        "stream_fit_need_mib": fit,
        "stream_fit": True,
    }
    assert config["_embed_host_bytes"] == 8 << 20 and len(short_card) == 1
    # Exactly the fit need streams; one MiB less still encodes on the CPU.
    _patch_card(monkeypatch, worker, fit)
    assert worker._encode_plan(config, model)[0] == "cuda:0"
    _patch_card(monkeypatch, worker, fit - 1)
    assert worker._encode_plan(config, model) == ("cpu", None)
    assert "stream_fit" not in config["_plan"]
    assert len(short_card) == 1  # held once


def test_the_fit_tier_has_a_kill_switch(monkeypatch, short_card):
    from core.inference import video_ltx25_te_worker as worker

    model = _model()
    conservative = worker._stream_need_mib(worker._stream_parts(model))
    monkeypatch.setenv(worker.STREAM_FIT_ENV, "0")
    _patch_card(monkeypatch, worker, conservative - 1)
    config = {"device": "cuda:0", "resident": False}
    assert worker._encode_plan(config, model) == ("cpu", None)
    assert short_card == []


def test_a_card_that_met_the_conservative_need_keeps_its_old_plan(monkeypatch, short_card):
    """12 GB and larger: the same device, the same stream decision, no early host-kept table, no plan record."""
    from core.inference import video_ltx25_te_worker as worker

    model = _model()
    parts = worker._stream_parts(model)
    whole = worker._weights_mib(model) + worker.ENCODE_MARGIN_MIB
    conservative = worker._stream_need_mib(parts)
    for free, want in ((whole, ("cuda:0", False)), (conservative, ("cuda:0", True))):
        config = {"device": "cuda:0", "resident": False}
        _patch_card(monkeypatch, worker, free)
        device, stream = worker._encode_plan(config, model)
        assert (device, stream is not None) == want
        assert "_plan" not in config and "_embed_host_bytes" not in config
    assert short_card == []
    # Resident and non-card devices are untouched.
    _patch_card(monkeypatch, worker, 0)
    assert worker._encode_plan({"device": "cuda:0", "resident": True}, model) == ("cuda:0", None)
    assert worker._encode_plan({"device": "mps", "resident": False}, model) == ("mps", None)
    assert short_card == []


def test_the_budget_cap_after_the_server_reservation_is_still_applied(monkeypatch, short_card):
    from core.inference import video_ltx25_te_worker as worker

    model = _model()
    fit = worker._stream_fit_need_mib(worker._stream_parts(model)) - 8  # the table goes to the host
    _patch_card(monkeypatch, worker, 10_000)
    budget = fit + worker.WORKER_CONTEXT_MIB + 100
    config = {"device": "cuda:0", "resident": False, "budget_mib": budget}
    assert worker._encode_plan(config, model, server_reserved_mib = 100)[0] == "cuda:0"
    config = {"device": "cuda:0", "resident": False, "budget_mib": budget}
    assert worker._encode_plan(config, model, server_reserved_mib = 101) == ("cpu", None)


def test_the_reply_carries_the_plan_and_a_card_encode_streams(monkeypatch, short_card):
    from core.inference import video_ltx25_te_worker as worker

    model = _model()
    conservative = worker._stream_need_mib(worker._stream_parts(model))
    _patch_card(monkeypatch, worker, conservative - 1)
    seen = {}

    def run(model_, config, inputs, device, stream):
        seen.update(device = device, streamed = stream is not None)
        return torch.zeros(1, 2), torch.ones(1, 2)

    monkeypatch.setattr(worker, "_run_encode", run)

    class Tok:
        pad_token = "<pad>"
        padding_side = "left"

    monkeypatch.setattr(worker, "tokenize_prompts", lambda tok, texts, n: {"input_ids": None})
    config = {"device": "cuda:0", "resident": False}
    _e, _m, device = worker._encode_on(Tok(), model, config, ["a fox"], 8)
    assert device == "cuda:0" and seen == {"device": "cuda:0", "streamed": True}
    assert config["_plan"]["stream_fit"] is True


def test_the_server_warns_when_a_card_encoder_ran_on_the_cpu(monkeypatch):
    from core.inference import video_ltx25

    calls = []
    monkeypatch.setattr(video_ltx25.logger, "warning", lambda *a, **k: calls.append(("warning", a)))
    monkeypatch.setattr(video_ltx25.logger, "info", lambda *a, **k: calls.append(("info", a)))
    video_ltx25._log_encode({"device": "cuda:0"}, {"device": "cpu"}, "encoded on %s", "cpu")
    video_ltx25._log_encode({"device": "cuda:0"}, {"device": "cuda:0"}, "encoded on %s", "cuda:0")
    video_ltx25._log_encode({"device": "cpu"}, {"device": "cpu"}, "encoded on %s", "cpu")
    video_ltx25._log_encode(
        {"device": "cuda:0", "resident": True}, {"device": "cpu"}, "encoded on %s", "cpu"
    )
    assert [c[0] for c in calls] == ["warning", "info", "info", "info"]
    assert calls[0][1] == ("video.ltx25_te: encoded on %s %s", "cpu", {"device": "cpu"})


@pytest.mark.parametrize("fit", [True, False])
def test_the_fit_tier_keeps_the_host_weights_a_file_view(monkeypatch, short_card, fit):
    """No pinned or owned host copy on the fit tier (it took a 30 GB host to its OOM killer); other tiers as before."""
    from core.inference import video_ltx25_te_worker as worker

    model = _model()
    calls = []
    monkeypatch.setattr(worker, "_pin_host_copy", lambda m, c: calls.append("pin") or 0)
    monkeypatch.setattr(worker, "_own_host_copy", lambda m: calls.append("own") or True)
    monkeypatch.setattr(worker, "_bounce_for_encode", lambda m, d: False)

    class Stop(Exception):
        pass

    def streamed(*a, **k):
        raise Stop

    monkeypatch.setattr(worker, "_streamed", streamed)
    config = {"device": "cuda:0", "resident": False, "_pin_host": True, "_embed_host_bytes": 0}
    if fit:
        config["_plan"] = {"stream_fit": True}
    with pytest.raises(Stop):
        worker._run_encode(
            model, config, {"input_ids": None}, "cuda:0", worker._stream_parts(model)
        )
    assert calls == ([] if fit else ["pin", "own"])
