# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.2 klein 4B's text projection takes its input unrounded in the hosted int8 file and in a build made at load,
through torchao and through the native int8 Linears (fp16-only cards, streamed denoisers, ROCm)."""

from __future__ import annotations

import logging
import types

import pytest

torch = pytest.importorskip("torch")

try:
    from ._torchao_installed import needs_torchao
except ImportError:
    from _torchao_installed import needs_torchao

import core.inference.diffusion_prequant as pq
import core.inference.diffusion_transformer_quant as tq
from core.inference.diffusion_convrot import is_rotated_linear
from core.inference.diffusion_families import detect_family

pytestmark = needs_torchao
BASE = "black-forest-labs/FLUX.2-klein-4B"
ENV = "UNSLOTH_DIFFUSION_INT8_FLOAT_TEXT_INPUT"


def _dense(width = 7680):
    cls = pytest.importorskip("diffusers").Flux2Transformer2DModel
    torch.manual_seed(0)
    model = cls(
        patch_size = 1,
        in_channels = 16,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 64,
        num_attention_heads = 8,
        joint_attention_dim = width,
        timestep_guidance_channels = 256,
        mlp_ratio = 2.0,
        axes_dims_rope = (16, 16, 16, 16),
    ).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.normal_(0.0, p.shape[1] ** -0.5)
    return model.to(torch.bfloat16)


def _text(width = 7680):
    """Tokens shaped like Qwen3's hidden states: two channels hundreds of times above the rest."""
    x = torch.randn(1, 24, width, generator = torch.Generator().manual_seed(1))
    x[..., 5] = 900.0
    x[..., 300] = -400.0
    return x.to(torch.bfloat16)


def _quantise(model, family = "flux.2-klein"):
    target = types.SimpleNamespace(device = "cpu", torch_device = "cpu", dtype = torch.bfloat16)
    pipe = types.SimpleNamespace(transformer = model)
    assert tq.quantize_transformer(pipe, target, mode = "int8", family = family) == "int8"
    return pipe.transformer


@pytest.fixture
def cuda_rules(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    monkeypatch.setattr(tq, "native_quant_scheme", lambda *a, **k: None)
    monkeypatch.setattr(tq, "fp16_card_native_scheme", lambda *a, **k: None)
    monkeypatch.setattr(tq, "select_transformer_quant_scheme", lambda *a, **k: "int8")


@pytest.fixture
def published(cuda_rules, monkeypatch, tmp_path):
    """The hosted file as it is today: the text projection rotated and int8 like every other layer."""
    from core.inference.diffusion_convrot import rotation_metadata
    from core.inference.prequant_safetensors import save_prequant_safetensors

    stored = _dense()
    with monkeypatch.context() as m:
        m.setenv(ENV, "0")
        _quantise(stored)
    assert is_rotated_linear(stored.context_embedder)
    rotated = [n for n, mod in stored.named_modules() if is_rotated_linear(mod)]
    path = str(tmp_path / "FLUX.2-klein-4B-INT8-ConvRot.safetensors")

    def write(family = "flux.2-klein"):
        save_prequant_safetensors(
            path,
            fmt = pq.prequant_format_for({"scheme": "int8", **rotation_metadata(256, rotated)}),
            state_dict = stored.state_dict(),
            metadata = {
                "scheme": "int8",
                "quant_backend": "torchao",
                "base_model_id": BASE,
                "min_features": 512,
                "exclude_name_tokens": list(tq.exclude_tokens_for_scheme("int8", "flux.2-klein")),
                "family": family,
                "torch_dtype": "bfloat16",
                **rotation_metadata(256, rotated),
            },
        )

    write()
    monkeypatch.setattr(pq, "_resolve_checkpoint_path", lambda *a, **k: path)
    monkeypatch.setattr(pq, "hosted_prequant_refusal", lambda *a, **k: None)
    monkeypatch.setattr(pq, "_load_transformer_config", lambda *a, **k: dict(stored.config))

    def load():
        from core.inference.diffusion_denoiser_prequant import denoiser_prequant_pipe_kwargs
        out = denoiser_prequant_pipe_kwargs(
            detect_family(BASE),
            BASE,
            scheme = "int8",
            dtype = torch.bfloat16,
            device = "cpu",
            logger = logging.getLogger("test"),
        )
        return out["transformer"]

    load.rotated, load.write, load.path = rotated, write, path
    return load


def _on_the_card(layer, x):
    """What a GPU computes: on a CPU a native W8A8 Linear takes its weight-only path."""
    import core.inference.diffusion_native_quant as native

    if not native.is_native_linear(layer) or not layer.act_int8:
        return layer(x.to(layer.weight.dtype))
    rows = x.to(layer.compute_dtype).reshape(-1, layer.in_features)
    out = native._w8a8_rows(rows, layer.rot_h, layer.weight_q, layer.weight_scale, layer.bias)
    return out.reshape(*x.shape[:-1], -1)


@torch.no_grad()
def _text_error(model):
    want = torch.nn.functional.linear(_text().float(), _dense().context_embedder.weight.float())
    want = want - want.mean(1, keepdim = True)  # what differs between tokens
    got = _on_the_card(model.context_embedder, _text()).float()
    return float((got - got.mean(1, keepdim = True) - want).norm() / want.norm())


def _float_text_input(model):
    layer = model.context_embedder
    assert type(layer) is torch.nn.Linear and type(layer.weight) is torch.nn.Parameter
    assert layer.weight.dtype == torch.bfloat16


def test_the_published_file_loads_with_a_float_text_projection(published):
    model = published()
    _float_text_input(model)
    still = [n for n, m in model.named_modules() if is_rotated_linear(m)]
    assert sorted(still) == sorted(set(published.rotated) - {"context_embedder"}) and still
    weight = _dense().context_embedder.weight.float()
    assert (model.context_embedder.weight.float() - weight).norm() < 0.01 * weight.norm()


def test_the_model_studio_loads_decides_not_the_family_tag_of_the_file(published):
    published.write(family = "my-klein-merge")
    _float_text_input(published())


def test_the_text_reaches_the_blocks_at_less_than_half_the_error(published, monkeypatch):
    after = _text_error(published())
    monkeypatch.setenv(ENV, "0")
    before = _text_error(published())
    # what is left is the rounding of the published weights
    assert before > 0.1 and after < before / 2, (before, after)


def test_the_switch_keeps_the_layer_as_published(published, monkeypatch):
    monkeypatch.setenv(ENV, "0")
    assert is_rotated_linear(published().context_embedder)


def test_a_build_made_at_load_leaves_the_text_projection_as_released(cuda_rules):
    model = _quantise(_dense())
    _float_text_input(model)
    assert torch.equal(model.context_embedder.weight, _dense().context_embedder.weight)
    info = model._unsloth_runtime_quant_info
    assert info["convrot_fqns"] and "context_embedder" not in info["convrot_fqns"]
    # the local cache compares this list with its key: a longer one would never be stored
    want = tq.exclude_tokens_for_scheme("int8", "flux.2-klein")
    assert sorted(t for t in info["exclude_name_tokens"] if t != "lora_") == sorted(want)


@pytest.mark.parametrize("family, width", [("flux.2-dev", 7680), ("flux.2-klein", 12288)])
def test_other_families_and_the_9b_quantise_what_they_did(cuda_rules, family, width):
    model = _quantise(_dense(width), family = family)
    assert type(model.context_embedder.weight).__name__ == "Int8Tensor"


def _add_lora(model):
    peft = pytest.importorskip("peft")
    model.add_adapter(peft.LoraConfig(r = 4, lora_alpha = 4, target_modules = ["context_embedder"]))
    wrapper = model.context_embedder
    with torch.no_grad():
        wrapper.lora_A["default"].weight.fill_(1e-3)
        wrapper.lora_B["default"].weight.fill_(1.0)
    return wrapper


@torch.no_grad()
def test_a_lora_on_the_text_projection_works_before_and_after_the_load(published):
    want = _dense().context_embedder(_text()).float() + 1e-3 * 4 * _text().float().sum(
        -1, keepdim = True
    )
    before = _dense()  # klein: a load that names LoRAs quantises the released weights below them
    _add_lora(before)
    before = _quantise(before)
    after = published()
    _add_lora(after)
    for model in (before, after):
        wrapper = model.context_embedder
        assert type(wrapper.base_layer) is torch.nn.Linear
        assert type(wrapper.base_layer.weight) is torch.nn.Parameter
        got = wrapper(_text()).float()
        assert (got - want).norm() < 0.03 * want.norm()


def test_the_whole_denoiser_runs_after_the_swap(published):
    model = published()
    ids = torch.zeros(16, 4)
    ids[:, 1] = torch.arange(4).repeat_interleave(4)
    ids[:, 2] = torch.arange(4).repeat(4)
    txt = torch.zeros(24, 4)
    txt[:, 3] = torch.arange(24)
    out = model(
        hidden_states = torch.randn(1, 16, 16, dtype = torch.bfloat16),
        encoder_hidden_states = _text(),
        timestep = torch.tensor([0.7], dtype = torch.bfloat16),
        img_ids = ids,
        txt_ids = txt,
        guidance = None,
        return_dict = False,
    )[0]
    assert out.shape == (1, 16, 16) and bool(out.isfinite().all())


def test_the_switch_never_reads_a_build_cached_with_the_float_layer(monkeypatch):
    from core.inference.diffusion_prequant_cache import key_parts

    def key(family, scheme = "int8"):
        return key_parts(
            family = family,
            transformer_class = "Flux2Transformer2DModel",
            scheme = scheme,
            component = "transformer",
            source_fp = "x",
        )

    cases = [("flux.2-klein", "int8"), ("flux.2-klein", "fp8"), ("flux.2-dev", "int8")]
    monkeypatch.delenv(ENV, raising = False)
    on = [key(*c) for c in cases]
    monkeypatch.setenv(ENV, "0")
    off = [key(*c) for c in cases]
    assert "int8_float_input" not in on[0]  # entries of earlier versions keep their key
    assert off[0] == {**on[0], "int8_float_input": False}
    assert off[1:] == on[1:]


def _native_layers(model):
    from core.inference.diffusion_native_quant import is_native_linear
    return {n: m for n, m in model.named_modules() if is_native_linear(m)}


def _native_at_load(
    dtype = torch.bfloat16,
    act_int8 = True,
    width = 7680,
):
    model = _dense(width).to(dtype)
    pipe = types.SimpleNamespace(transformer = model)
    done = tq._quantize_native(
        pipe,
        "int8",
        family = "flux.2-klein",
        min_features = tq.DEFAULT_MIN_LINEAR_FEATURES,
        act_int8 = act_int8,
        logger = None,
        compute_dtype = None if dtype is torch.bfloat16 else dtype,
    )
    assert done == "int8"
    return pipe.transformer


@pytest.fixture
def released(monkeypatch, tmp_path):
    """The released bf16 shards on disk and an empty build cache."""
    from core.inference import diffusion_prequant_cache as cache

    monkeypatch.delenv(ENV, raising = False)
    monkeypatch.setenv(cache.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.delenv(cache.ENV_MODE, raising = False)
    monkeypatch.setattr(cache, "_hub_source_stale", lambda shards, logger = None: False)
    root = tmp_path / "FLUX.2-klein-4B"
    _dense().save_pretrained(str(root / "transformer"), safe_serialization = True)
    return str(root)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_native_build_made_at_load_leaves_the_text_projection_as_released(monkeypatch, dtype):
    monkeypatch.delenv(ENV, raising = False)
    model = _native_at_load(dtype)
    layer = model.context_embedder
    assert type(layer) is torch.nn.Linear and layer.weight.dtype == dtype
    assert torch.equal(layer.weight, _dense().context_embedder.weight.to(dtype))
    rest = _native_layers(model)
    assert rest and all(m.act_int8 for m in rest.values())
    after = _text_error(model)
    monkeypatch.setenv(ENV, "0")
    kept = _native_at_load(dtype)
    assert set(_native_layers(kept)) == {*rest, "context_embedder"}
    assert _text_error(kept) > 0.1 and after < _text_error(kept) / 2


def test_a_native_build_that_never_rounds_inputs_and_the_9b_are_unchanged(monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    weight_only = _native_layers(_native_at_load(act_int8 = False))
    assert "context_embedder" in weight_only and not any(m.act_int8 for m in weight_only.values())
    assert "context_embedder" in _native_layers(_native_at_load(width = 12288))


@pytest.mark.parametrize("dtype", [None, torch.float16])
def test_the_published_file_read_as_native_linears(published, released, monkeypatch, dtype):
    from core.inference.diffusion_native_cache import native_spec
    from core.inference.diffusion_native_hosted import load_native_from_hosted

    cls = pytest.importorskip("diffusers").Flux2Transformer2DModel

    def read():
        return load_native_from_hosted(
            published.path,
            cls,
            released,
            spec = native_spec("int8", "flux.2-klein", act_int8 = True),
            family = "flux.2-klein",
            base = BASE,
            keep_fp32 = True,
            compute_dtype = dtype,
            logger = logging.getLogger("test"),
        )

    model = read()
    layer = model.context_embedder
    assert type(layer) is torch.nn.Linear and layer.weight.dtype == (dtype or torch.bfloat16)
    weight = _dense().context_embedder.weight.float()
    assert (layer.weight.float() - weight).norm() < 0.01 * weight.norm()
    assert set(_native_layers(model)) == set(published.rotated) - {"context_embedder"}
    after = _text_error(model)
    monkeypatch.setenv(ENV, "0")
    before = read()
    assert set(_native_layers(before)) == set(published.rotated)
    assert after < _text_error(before) / 2


def test_a_streamed_native_build_and_its_cached_copy(released, monkeypatch):
    import core.inference.diffusion_int8_text_input as text_input
    from core.inference import diffusion_native_cache as native_cache

    cls = pytest.importorskip("diffusers").Flux2Transformer2DModel
    fam = detect_family(BASE)
    spec = native_cache.native_spec("int8", fam.name, act_int8 = True)

    def build():
        return native_cache.build_from_shards(
            cls, released, spec, family = fam.name, dtype = torch.bfloat16
        )

    def store(model):
        pending = native_cache.save_deferred(model, fam, base_repo = BASE, source_base = released)
        assert pending.start() and pending.wait(120) and pending.result

    def read():
        now = native_cache.native_spec("int8", fam.name, act_int8 = True)
        return native_cache.read_for_load(fam, now, cls, base_repo = BASE, source_base = released)

    with (
        monkeypatch.context() as m
    ):  # an entry of an earlier version: every layer int8, today's key
        m.setattr(text_input, "_float_inputs", lambda *a: {})
        earlier = build()
        assert "context_embedder" in _native_layers(earlier)
        store(earlier)
    from_earlier = read()
    _float_text_input(from_earlier)
    weight = _dense().context_embedder.weight.float()
    assert (from_earlier.context_embedder.weight.float() - weight).norm() < 0.01 * weight.norm()

    streamed = build()
    _float_text_input(streamed)
    assert torch.equal(streamed.context_embedder.weight, _dense().context_embedder.weight)
    in_place = _native_at_load().state_dict()
    assert streamed.state_dict().keys() == in_place.keys()
    assert all(torch.equal(v, in_place[k]) for k, v in streamed.state_dict().items())

    monkeypatch.setenv(ENV, "0")
    assert read() is None  # the switched-off build has its own key
    store_off = native_cache.native_spec("int8", fam.name, act_int8 = True)
    assert store_off == {**spec, "int8_float_input": False}


def test_a_new_native_build_survives_its_own_cache(released, monkeypatch):
    from core.inference import diffusion_native_cache as native_cache

    cls = pytest.importorskip("diffusers").Flux2Transformer2DModel
    fam = detect_family(BASE)
    built = _native_at_load()
    pending = native_cache.save_deferred(built, fam, base_repo = BASE, source_base = released)
    assert pending.start() and pending.wait(120) and pending.result
    spec = native_cache.native_spec("int8", fam.name, act_int8 = True)
    got = native_cache.read_for_load(fam, spec, cls, base_repo = BASE, source_base = released)
    _float_text_input(got)
    want = built.state_dict()
    assert got.state_dict().keys() == want.keys()
    assert all(torch.equal(v, want[k]) for k, v in got.state_dict().items())
