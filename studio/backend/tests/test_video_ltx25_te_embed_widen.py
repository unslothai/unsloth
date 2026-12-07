# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A float32 LTX-2.5 encoder load keeps the hosted bf16 input embedding on its file mapping and widens only the
gathered rows: bit-identical to widening the whole table, and ``keep_on_host`` engages instead of returning 0."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch

from core.inference import diffusion_te_embed_host as eh
from core.inference import video_ltx25_te_worker as worker

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "file-mapping check reads /proc"
)

VOCAB, WIDTH = 96, 256
EMBED_KEY = "model.language_model.embed_tokens.weight"


def _scaled_classes():
    out = []
    for mod, name in (
        ("transformers.models.gemma4.modeling_gemma4", "Gemma4TextScaledWordEmbedding"),
        (
            "transformers.models.gemma4_unified.modeling_gemma4_unified",
            "Gemma4UnifiedTextScaledWordEmbedding",
        ),
    ):
        try:
            out.append(getattr(importlib.import_module(mod), name))
        except (ImportError, AttributeError):
            pass
    return out


SCALED = _scaled_classes()


class _Scaled(torch.nn.Embedding):
    """transformers' Gemma 4 scaled embedding, for a transformers without it."""

    def __init__(
        self,
        num,
        dim,
        padding_idx,
        embed_scale = 1.0,
    ):
        super().__init__(num, dim, padding_idx)
        self.register_buffer("embed_scale", torch.tensor(embed_scale), persistent = False)

    def forward(self, input_ids):
        return super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)


class _Odd(torch.nn.Embedding):
    """An embedding whose forward is not rows * embed_scale: the row gather must not take it over."""

    def __init__(
        self,
        num,
        dim,
        padding_idx,
        embed_scale = 1.0,
    ):
        super().__init__(num, dim, padding_idx)
        self.register_buffer("embed_scale", torch.tensor(embed_scale), persistent = False)

    def forward(self, input_ids):
        return (super().forward(input_ids) + 1.0 / 3.0) * self.embed_scale.to(self.weight.dtype)


def _embedding_cls():
    return SCALED[0] if SCALED else _Scaled


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.self_attn.q_proj = torch.nn.Linear(WIDTH, WIDTH, bias = False)

    def forward(self, h):
        return h + self.self_attn.q_proj(h)


def _model_cls(embedding_cls):
    class _Gemma4Shaped(torch.nn.Module):
        """model.language_model.{embed_tokens (scaled), layers, norm}, as the worker's Gemma 4 encoder."""

        def __init__(self, cfg):
            super().__init__()
            language = torch.nn.Module()
            language.embed_tokens = embedding_cls(VOCAB, WIDTH, 0, embed_scale = WIDTH**0.5)
            language.layers = torch.nn.ModuleList([_Layer()])
            language.norm = torch.nn.LayerNorm(WIDTH)
            self.model = torch.nn.Module()
            self.model.language_model = language
            self.config = cfg

        def get_input_embeddings(self):
            return self.model.language_model.embed_tokens

        def forward(self, input_ids):
            language = self.model.language_model
            h = language.embed_tokens(input_ids)
            first = h
            for layer in language.layers:
                h = layer(h)
            return first, language.norm(h)

    return _Gemma4Shaped


def _hosted_ckpt(tmp_path):
    from core.inference.video_ltx25 import LTX25_TE_HOSTED_FORMAT

    torch.manual_seed(0)
    table = torch.randn(VOCAB, WIDTH, dtype = torch.float32).to(torch.bfloat16)
    path = tmp_path / "embed.bin"
    table.view(torch.int16).numpy().tofile(path)
    # MAP_PRIVATE view of the file, as safe_open leaves a bf16 tensor
    mapped = torch.from_file(
        str(path), shared = False, size = VOCAB * WIDTH, dtype = torch.bfloat16
    ).view(VOCAB, WIDTH)
    assert torch.equal(mapped, table)
    state = {
        EMBED_KEY: mapped,
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randint(
            -127, 128, (WIDTH, WIDTH), dtype = torch.int8
        ),
        "model.language_model.layers.0.self_attn.q_proj.weight_scale": torch.rand(
            WIDTH, 1, dtype = torch.float32
        )
        / 64,
        "model.language_model.norm.weight": torch.randn(WIDTH).to(torch.bfloat16),
        "model.language_model.norm.bias": torch.randn(WIDTH).to(torch.bfloat16),
    }
    return {
        "format": LTX25_TE_HOSTED_FORMAT,
        "metadata": {
            "base_model_id": "org/base",
            "scheme": "int8",
            "quant": {"group_size": worker.CONVROT_GROUP, "linears": 1},
        },
        "state_dict": state,
    }, table


@pytest.fixture
def hosted(tmp_path, monkeypatch):
    import transformers

    import core.inference.prequant_safetensors as ps

    monkeypatch.delenv(eh.EMBED_HOST_ENV, raising = False)
    monkeypatch.setattr(worker, "_discrete_card", lambda device: str(device).startswith("cuda"))
    monkeypatch.setattr(worker, "_hosted_path", lambda spec, common: "hosted.safetensors")
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: SimpleNamespace(tie_word_embeddings = False)),
    )

    def load(
        dtype = torch.float32,
        embedding_cls = None,
        **config,
    ):
        ckpt, table = _hosted_ckpt(tmp_path)
        monkeypatch.setattr(ps, "load_plain_prequant_safetensors", lambda path: ckpt)
        cfg = {
            "repo": "org/pack",
            "device": "cuda:0",
            "resident": False,
            "te_prequant": {"repo": "org/te", "filename": "te.safetensors", "base": "org/base"},
        }
        cfg.update(config)
        model = worker._load_hosted(cfg, _model_cls(embedding_cls or _embedding_cls()), dtype, {})
        return model, table

    return load


def _forward(model, ids):
    with torch.inference_mode():
        return model(ids)


IDS = torch.tensor([[0, 1, 5, 9, 63, 95, 2, 2]])


@linux_only
def test_float32_load_keeps_the_bf16_table_mapped_and_is_bit_identical(hosted, monkeypatch):
    model, table = hosted()
    emb = model.get_input_embeddings()
    assert emb.weight.dtype is torch.bfloat16 and eh.file_mapped(emb.weight.data)
    assert eh.widens_rows(emb)
    assert emb.embed_scale.dtype is torch.float32
    # every other dense tensor still follows the load dtype
    assert model.model.language_model.norm.weight.dtype is torch.float32
    first, out = _forward(model, IDS)
    assert first.dtype is torch.float32
    # the reference: the whole table widened at load, as before
    monkeypatch.setenv(eh.EMBED_HOST_ENV, "0")
    ref, _ = hosted()
    monkeypatch.delenv(eh.EMBED_HOST_ENV)
    ref_emb = ref.get_input_embeddings()
    assert ref_emb.weight.dtype is torch.float32 and not eh.widens_rows(ref_emb)
    ref_first, ref_out = _forward(ref, IDS)
    assert torch.equal(first, ref_first) and torch.equal(out, ref_out)
    # by hand: rows widened, then the float32 multiply
    by_hand = table[IDS].to(torch.float32) * torch.tensor(WIDTH**0.5, dtype = torch.float32)
    assert torch.equal(first, by_hand)
    # keep_on_host now engages (it returned 0 on the float32 copy) and stays bit-identical
    assert eh.keep_on_host(model) == VOCAB * WIDTH * 2
    assert eh.keep_on_host(ref) == 0
    assert eh.set_device(model, "cpu")
    held_first, held_out = _forward(model, IDS)
    assert torch.equal(held_first, ref_first) and torch.equal(held_out, ref_out)
    assert emb.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()


@linux_only
def test_whole_vocab_is_bit_identical_across_transformers_classes(hosted):
    ids = torch.arange(VOCAB).view(4, -1)
    for cls in [*SCALED, _Scaled, torch.nn.Embedding]:
        if cls is torch.nn.Embedding:

            def cls(
                num,
                dim,
                padding_idx,
                embed_scale = 1.0,
            ):  # noqa: F811 -- plain table
                return torch.nn.Embedding(num, dim, padding_idx)

        model, table = hosted(embedding_cls = cls)
        emb = model.get_input_embeddings()
        assert eh.widens_rows(emb), cls
        got = emb(ids)
        # the class's own forward over a float32 copy of the whole table, as the load widened it before
        want = type(emb).forward(_with_weight(emb, table.to(torch.float32)), ids)
        assert got.dtype is torch.float32 and torch.equal(got, want), cls


def _with_weight(emb, weight):
    clone = emb.__class__.__new__(emb.__class__)
    clone.__dict__.update(
        {k: v for k, v in emb.__dict__.items() if k not in ("forward", eh.WIDEN_ATTR)}
    )
    clone._parameters = {"weight": torch.nn.Parameter(weight, requires_grad = False)}
    return clone


@linux_only
def test_an_unknown_embedding_forward_widens_the_table_as_before(hosted, monkeypatch):
    model, _ = hosted(embedding_cls = _Odd)
    emb = model.get_input_embeddings()
    assert not eh.widens_rows(emb) and emb.weight.dtype is torch.float32
    monkeypatch.setenv(eh.EMBED_HOST_ENV, "0")
    ref, _ = hosted(embedding_cls = _Odd)
    assert all(torch.equal(a, b) for a, b in zip(_forward(model, IDS), _forward(ref, IDS)))


@pytest.mark.parametrize(
    "case",
    ["bfloat16", "not_linux", "disabled", "resident", "integrated", "cpu", "float16"],
)
def test_every_other_load_is_unchanged(hosted, monkeypatch, case):
    """bf16 loads keep the stored table as always; float32 loads off the gather's cell widen it at load."""
    dtype, config = torch.float32, {}
    if case == "bfloat16":
        dtype = torch.bfloat16
    elif case == "float16":
        dtype = torch.float16
    elif case == "not_linux":
        monkeypatch.setattr(worker.sys, "platform", "win32")
    elif case == "disabled":
        monkeypatch.setenv(eh.EMBED_HOST_ENV, "0")
    elif case == "resident":
        config["resident"] = True
    elif case == "integrated":
        monkeypatch.setattr(worker, "_discrete_card", lambda device: False)
    elif case == "cpu":
        config["device"] = "cpu"
    model, table = hosted(dtype = dtype, **config)
    emb = model.get_input_embeddings()
    assert (
        "_unsloth_te_embed_widen" not in emb.__dict__
    )  # literal: also runs against the merge base
    assert "forward" not in emb.__dict__
    assert emb.weight.dtype is dtype
    if dtype is torch.bfloat16:
        assert torch.equal(emb.weight, table)
    else:
        assert torch.equal(emb.weight, table.to(dtype))
        assert eh.keep_on_host(model) == 0


@linux_only
def test_sizers_leave_out_a_table_kept_on_the_host(hosted):
    model, _ = hosted()
    table_mib = (VOCAB * WIDTH * 2) / 2**20
    before = worker._tensors_mib([model])
    weights_before = (
        sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()]) >> 20
    )
    assert worker._weights_mib(model) == weights_before
    assert eh.keep_on_host(model)
    after_bytes = sum(
        t.numel() * t.element_size()
        for m in model.modules()
        if not eh.is_host_embedding(m)
        for t in [*m._parameters.values(), *m._buffers.values()]
        if t is not None
    )
    assert worker._weights_mib(model) == after_bytes >> 20
    assert worker._tensors_mib([model]) == after_bytes >> 20
    assert before >= worker._tensors_mib([model])
    assert table_mib > 0


def test_widen_rows_refuses_what_it_cannot_reproduce():
    table = torch.randn(8, 4).to(torch.bfloat16)
    plain = torch.nn.Embedding(8, 4)
    plain.weight = torch.nn.Parameter(table.clone(), requires_grad = False)
    assert not eh.widen_rows(plain, torch.float16)  # bf16 -> fp16 is not exact
    assert not eh.widen_rows(plain, torch.bfloat16)
    normed = torch.nn.Embedding(8, 4, max_norm = 1.0)
    normed.weight = torch.nn.Parameter(table.clone(), requires_grad = False)
    assert not eh.widen_rows(normed, torch.float32)
    wide = torch.nn.Embedding(8, 4)
    assert not eh.widen_rows(wide, torch.float32)  # already float32
    assert eh.widen_rows(plain, torch.float32) and eh.widen_rows(plain, torch.float32)
    assert torch.equal(plain(torch.tensor([3, 1])), table[[3, 1]].to(torch.float32))
