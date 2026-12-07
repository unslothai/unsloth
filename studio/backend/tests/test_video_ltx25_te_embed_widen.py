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
def test_onload_or_stream_decision_equals_the_widened_load_across_the_band(tmp_path, monkeypatch):
    """Free room swept across the old band (the table's bf16 size, below both the whole-onload and the streamed
    thresholds): the whole / streamed / CPU choice is the widened load's at every MiB."""
    monkeypatch.delenv(eh.EMBED_HOST_ENV, raising = False)
    monkeypatch.delenv(worker.STREAM_ENCODE_ENV, raising = False)
    vocab = 1 << 16  # 65536 x 256: 32 MiB bf16, 64 MiB float32, so the band is 32 MiB wide
    torch.manual_seed(0)
    table = torch.randn(vocab, WIDTH).to(torch.bfloat16)
    path = tmp_path / "big.bin"
    table.view(torch.int16).numpy().tofile(path)
    mapped = torch.from_file(str(path), shared = False, size = vocab * WIDTH, dtype = torch.bfloat16)

    def build(weight):
        model = _model_cls(_embedding_cls())(None)
        layers = []
        for _ in range(8):
            layer = _Layer()
            layer.mlp = torch.nn.Module()
            layer.mlp.up_proj = torch.nn.Linear(
                WIDTH, 8192, bias = False
            )  # 8 MiB: streaming saves 48 MiB
            layers.append(layer)
        model.model.language_model.layers = torch.nn.ModuleList(layers)
        emb = type(model.get_input_embeddings())(vocab, WIDTH, 0, embed_scale = WIDTH**0.5)
        emb.weight = torch.nn.Parameter(weight, requires_grad = False)
        model.model.language_model.embed_tokens = emb
        return model.requires_grad_(False)

    model = build(mapped.view(vocab, WIDTH))
    ref = build(table.to(torch.float32))
    assert eh.widen_rows(model.get_input_embeddings(), torch.float32)
    # the planners price the bf16 table at its float32 size, kept on the host or not
    for engaged in (False, True):
        if engaged:
            assert eh.keep_on_host(model) == vocab * WIDTH * 2
        assert worker._weights_mib(model) == worker._weights_mib(ref) > 64
        for recurse in (True, False):
            assert worker._tensors_mib(list(model.modules()), recurse) == worker._tensors_mib(
                list(ref.modules()), recurse
            )
    whole = worker._weights_mib(ref) + worker.ENCODE_MARGIN_MIB
    stream = worker._stream_need_mib(worker._stream_parts(ref))
    assert stream == worker._stream_need_mib(worker._stream_parts(model))
    band = (vocab * WIDTH * 2) >> 20
    assert band == 32 and stream < whole
    config = {"device": "cuda:0", "resident": False}
    seen = set()
    for threshold in (whole, stream):
        for room in range(threshold - band - 2, threshold + 3):
            monkeypatch.setattr(worker, "_encode_room_mib", lambda *a, r = room: r)
            got, want = worker._encode_plan(config, model), worker._encode_plan(config, ref)
            assert (got[0], got[1] is None) == (want[0], want[1] is None), room
            seen.add((want[0], want[1] is None))
    assert seen == {("cuda:0", True), ("cuda:0", False), ("cpu", True)}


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


@linux_only
@pytest.mark.parametrize("head", ["tied", "dropped"])
def test_a_tied_head_still_reading_the_table_widens_it(hosted, head):
    """Dead-tail truncation off or declined keeps the tied lm_head, which multiplies by the whole table: it widens
    after all (as before); once truncation dropped the head the table stays narrow."""
    model, table = hosted()
    emb = model.get_input_embeddings()
    model.lm_head = torch.nn.Linear(WIDTH, VOCAB, bias = False)
    if head == "tied":
        model.lm_head.weight = emb.weight
    else:
        model.lm_head = torch.nn.Identity()
    before = _forward(model, IDS)
    worker._widen_shared_table(model, torch.float32)
    if head == "tied":
        assert not eh.widens_rows(emb) and "forward" not in emb.__dict__
        assert emb.weight.dtype is torch.float32 and model.lm_head.weight is emb.weight
        assert torch.equal(emb.weight, table.to(torch.float32))
        hidden = _forward(model, IDS)[1]
        with torch.inference_mode():
            assert model.lm_head(hidden).dtype is torch.float32
    else:
        assert eh.widens_rows(emb) and emb.weight.dtype is torch.bfloat16
    assert all(torch.equal(a, b) for a, b in zip(before, _forward(model, IDS)))


def _tiny_gemma4_unified():
    """transformers' own Gemma4UnifiedForConditionalGeneration, LTX-2.5's encoder config shrunk (tied head, scaled
    embedding, sliding + full attention)."""
    transformers = pytest.importorskip("transformers")
    cls = getattr(transformers, "Gemma4UnifiedForConditionalGeneration", None)
    if cls is None:
        pytest.skip(
            reason = "this transformers has no Gemma4UnifiedForConditionalGeneration, LTX-2.5's encoder class"
        )
    text = dict(
        hidden_size = WIDTH,
        intermediate_size = 2 * WIDTH,
        num_hidden_layers = 3,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        num_global_key_value_heads = 1,
        head_dim = 128,
        global_head_dim = 128,
        vocab_size = VOCAB,
        vocab_size_per_layer_input = VOCAB,
        hidden_size_per_layer_input = 0,
        sliding_window = 4,
        layer_types = ["sliding_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v = True,
        final_logit_softcapping = 30.0,
        tie_word_embeddings = True,
        pad_token_id = 0,
        bos_token_id = 2,
        eos_token_id = 1,
    )
    cfg = transformers.Gemma4UnifiedConfig(text_config = text, tie_word_embeddings = True)
    return cls, cfg


class _Tokenizer:
    padding_side = "left"
    pad_token = "<pad>"
    eos_token = "<eos>"

    def __call__(
        self,
        texts,
        max_length = 8,
        **_kw,
    ):
        rows = []
        for t in texts:
            ids = [2] + [3 + (ord(c) % (VOCAB - 3)) for c in t][: max_length - 1]
            rows.append([0] * (max_length - len(ids)) + ids)
        ids = torch.tensor(rows)
        return SimpleNamespace(input_ids = ids, attention_mask = (ids != 0).long())


@linux_only
@pytest.mark.parametrize("truncate", ["on", "off"])
def test_real_gemma4_unified_encoder_packs_bit_identical_float32(tmp_path, monkeypatch, truncate):
    """The packed hidden states the worker returns: same bytes and float32 (``model.dtype`` reads the bf16 table)."""
    import transformers
    from accelerate import init_empty_weights

    import core.inference.prequant_safetensors as ps
    from core.inference.diffusion_te_truncate import TRUNCATE_ENV
    from core.inference.video_ltx25 import LTX25_TE_HOSTED_FORMAT

    cls, cfg = _tiny_gemma4_unified()
    if truncate == "off":
        monkeypatch.setenv(TRUNCATE_ENV, "0")
    with init_empty_weights(include_buffers = False):
        skeleton = cls(cfg)
    names = dict(skeleton.state_dict())
    projections = {
        f"{prefix}.{name}"
        for prefix, mod in skeleton.named_modules()
        if ".layers." in prefix
        for name in ("weight",)
        if isinstance(mod, torch.nn.Linear)
    }
    torch.manual_seed(0)
    state = {}
    for key, meta in names.items():
        if key == "lm_head.weight":
            continue
        if key in projections:
            state[key] = torch.randint(-127, 128, tuple(meta.shape), dtype = torch.int8)
            state[key + "_scale"] = torch.rand(meta.shape[0], 1) / 512
        elif meta.is_floating_point():
            state[key] = (torch.randn(tuple(meta.shape)) * 0.5).to(torch.bfloat16)
    key = "model.language_model.embed_tokens.weight"
    path = tmp_path / "embed.bin"
    state[key].view(torch.int16).numpy().tofile(path)
    state[key] = torch.from_file(
        str(path), shared = False, size = VOCAB * WIDTH, dtype = torch.bfloat16
    ).view(VOCAB, WIDTH)
    ckpt = {
        "format": LTX25_TE_HOSTED_FORMAT,
        "metadata": {
            "base_model_id": "org/base",
            "scheme": "int8",
            "quant": {"group_size": worker.CONVROT_GROUP, "linears": len(projections)},
        },
        "state_dict": state,
    }
    monkeypatch.setattr(
        ps, "load_plain_prequant_safetensors", lambda path: dict(ckpt, state_dict = dict(state))
    )
    monkeypatch.setattr(worker, "_discrete_card", lambda device: True)
    monkeypatch.setattr(worker, "_hosted_path", lambda spec, common: "hosted.safetensors")
    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", classmethod(lambda c, *a, **k: cfg)
    )
    config = {
        "repo": "org/pack",
        "device": "cuda:0",
        "resident": False,
        "te_prequant": {"repo": "org/te", "filename": "te.safetensors", "base": "org/base"},
    }

    def build():
        model = worker._load_hosted(dict(config), cls, torch.float32, {})
        model.eval()
        model.requires_grad_(False)
        worker._truncate_dead_tail(_Tokenizer(), model)
        worker._widen_shared_table(model, torch.float32)
        return model

    monkeypatch.delenv(eh.EMBED_HOST_ENV, raising = False)
    model = build()
    monkeypatch.setenv(eh.EMBED_HOST_ENV, "0")
    ref = build()
    monkeypatch.delenv(eh.EMBED_HOST_ENV)
    emb = model.get_input_embeddings()
    assert ref.get_input_embeddings().weight.dtype is torch.float32
    if truncate == "on":
        # the tied head is gone, so the table stays bf16 on its mapping and keep_on_host takes it
        assert emb.weight.dtype is torch.bfloat16 and eh.widens_rows(emb)
        assert model.dtype is torch.bfloat16 and worker._compute_dtype(model) is torch.float32
        assert eh.keep_on_host(model) == VOCAB * WIDTH * 2 and eh.set_device(model, "cpu")
    else:
        # the tied head still reads the whole table: widened at load, as before
        assert emb.weight.dtype is torch.float32 and not eh.widens_rows(emb)
    inputs = _Tokenizer()(["a red fox in the snow", "hi"], max_length = 8)
    with torch.inference_mode():
        got = worker._pack_hidden_states(model, inputs.input_ids, inputs.attention_mask)
        want = worker._pack_hidden_states(ref, inputs.input_ids, inputs.attention_mask)
    assert got.dtype is torch.float32 and want.dtype is torch.float32
    assert torch.equal(got, want)


@linux_only
@pytest.mark.parametrize("copies, floor_only", [(2, False), (1, True)])
def test_host_copy_and_pin_checks_decide_as_the_widened_load(
    hosted, monkeypatch, copies, floor_only
):
    """The pin (two copies) and owned-copy (one) checks price the narrow table as the float32 copy the load used to
    hold: across the decision boundary they answer exactly as for the widened load, whose free memory is that copy
    smaller."""
    import core.inference.diffusion_memory as dm

    model, _ = hosted()
    monkeypatch.setenv(eh.EMBED_HOST_ENV, "0")
    ref, _ = hosted()
    monkeypatch.delenv(eh.EMBED_HOST_ENV)
    assert eh.keep_on_host(model)
    table = VOCAB * WIDTH * 4
    assert worker._widened_table_bytes(model) == table and worker._widened_table_bytes(ref) == 0

    # at scale (meta tensors): a 64 MiB float32 table and 300 MiB of other host weights
    table_t = torch.empty(16 << 20, dtype = torch.float32, device = "meta")
    rest = [torch.empty(150 << 20, dtype = torch.bfloat16, device = "meta")]
    total_mib = 1 << 20
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: total_mib)
    reserve = (
        dm._PIN_RESERVE_MIN_BYTES
        if floor_only
        else max(dm._PIN_RESERVE_MIN_BYTES, int((total_mib << 20) * dm._PIN_RESERVE_FRACTION))
    )
    edge_mib = (reserve + copies * ((64 + 300) << 20)) >> 20
    flips = set()
    for avail in range(edge_mib - 8, edge_mib + 9):
        # the widened load held the table's float32 copy, so it saw that much less free memory
        monkeypatch.setattr(dm, "_available_system_memory_mib", lambda a = avail: a)
        want = worker._host_fits([table_t, *rest], copies, floor_only)
        monkeypatch.setattr(dm, "_available_system_memory_mib", lambda a = avail: a + 64)
        got = worker._host_fits(rest, copies, floor_only, 64 << 20)
        assert got == want, avail
        flips.add(want)
        # without the widened price the narrow load would pin / own on a host the widened one refused
        if not want:
            assert worker._host_fits(rest, copies, floor_only)
    assert flips == {True, False}
