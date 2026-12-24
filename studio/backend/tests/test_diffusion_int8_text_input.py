# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.2 klein 4B's text projection takes its input unrounded in the hosted int8 file and in a build made at load."""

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

    load.rotated, load.write = rotated, write
    return load


@torch.no_grad()
def _text_error(model):
    want = torch.nn.functional.linear(_text().float(), _dense().context_embedder.weight.float())
    want = want - want.mean(1, keepdim = True)  # what differs between tokens
    got = model.context_embedder(_text()).float()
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
