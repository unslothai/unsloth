# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Layer boundaries of Qwen4 hyper-connection models are hidden_size * hc_count wide: the layer-major GA fit check
and the pipeline stage width size them with one helper."""

import types

import pytest
import torch

from unsloth.models._residual_width import residual_stream_width


def _cfg(
    model_type,
    hidden = 2048,
    hc_count = 4,
):
    return types.SimpleNamespace(model_type = model_type, hidden_size = hidden, hc_count = hc_count)


@pytest.mark.parametrize(
    "model_type",
    ["qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"],
)
def test_qwen4_families_carry_hc_count_streams(model_type):
    assert residual_stream_width(_cfg(model_type)) == 2048 * 4
    assert residual_stream_width(_cfg(model_type), hidden = 256) == 256 * 4


@pytest.mark.parametrize(
    "config",
    [
        _cfg("llama"),
        _cfg("qwen3_moe"),
        _cfg("qwen4_moe_text", hc_count = 1),
        _cfg("qwen4_moe_text", hc_count = None),
        _cfg("qwen4_moe_text", hc_count = True),
        types.SimpleNamespace(model_type = "qwen4_moe_text", hidden_size = 64),
    ],
)
def test_everything_else_is_hidden_size(config):
    assert residual_stream_width(config) == config.hidden_size


def test_missing_hidden_size_is_none():
    assert (
        residual_stream_width(types.SimpleNamespace(model_type = "qwen4_moe_text", hc_count = 4))
        is None
    )


class _Text(types.SimpleNamespace):
    pass


class _Config:
    def __init__(self, text):
        self.text = text

    def get_text_config(self):
        return self.text


class _Model(torch.nn.Module):
    def __init__(self, text):
        super().__init__()
        self.config = _Config(text)
        self.embed = torch.nn.Embedding(8, 4, dtype = torch.bfloat16)

    def get_input_embeddings(self):
        return self.embed


@pytest.mark.parametrize(
    "model_type, streams", [("qwen4_moe_text", 4), ("qwen4_exp_text", 4), ("qwen3_moe", 1)]
)
def test_layer_major_fit_prices_every_stream(monkeypatch, model_type, streams):
    from unsloth.models import _layer_major_ga as lmga
    from unsloth_zoo.block_swap_layer_major import boundary_bytes

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    text = _Text(
        model_type = model_type,
        hidden_size = 2048,
        hc_count = 4,
        num_experts = 256,
        output_router_logits = False,
    )
    layers = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(40)])
    samples = [{"input_ids": torch.zeros(2, 2048, dtype = torch.long)} for _ in range(4)]
    ok, need = lmga._fits(_Model(text), layers, samples)
    assert ok is True
    assert need == boundary_bytes([2 * 2048] * 4, 2048 * streams, 40, 2)
    if streams > 1:
        # Qwen4-35B-A3B, GA 4, batch 2, seq 2048: 10.25 GiB of held layer inputs, not 2.56.
        assert round(need / 2**30, 2) == 10.25


def test_pp_stage_width_uses_the_same_helper():
    from unsloth.models import pp_native

    text = _Text(model_type = "qwen4_moe_text", hidden_size = 2048, hc_count = 4)
    model = _Model(text)
    assert pp_native._stage_width(model, 2048) == residual_stream_width(text, 2048) == 8192


@pytest.mark.parametrize("model_type", ["deepseek_v41", "deepseek_v41_text"])
def test_deepseek_v41_carries_hc_mult_streams(model_type):
    text = types.SimpleNamespace(model_type = model_type, hidden_size = 4096, hc_mult = 4)
    assert residual_stream_width(text) == 4096 * 4
    assert residual_stream_width(text, hidden = 256) == 256 * 4
    assert (
        residual_stream_width(
            types.SimpleNamespace(model_type = model_type, hidden_size = 64, hc_count = 4)
        )
        == 64
    )
    assert (
        residual_stream_width(
            types.SimpleNamespace(model_type = "qwen4_moe_text", hidden_size = 64, hc_mult = 4)
        )
        == 64
    )


def test_deepseek_v41_native_config_and_layer_width():
    from unsloth.models.deepseek_v41.configuration import DeepseekV41TextConfig

    text = DeepseekV41TextConfig()
    assert text.hc_mult > 1
    assert residual_stream_width(text) == text.hidden_size * text.hc_mult


@pytest.mark.parametrize("model_type", ["glm5_next", "glm5_next_text"])
def test_glm5_next_carries_hc_mult_streams(model_type):
    text = types.SimpleNamespace(model_type = model_type, hidden_size = 4096, hc_mult = 4, hc_eps = 1e-6)
    assert residual_stream_width(text) == 4096 * 4


def test_unknown_hyper_connection_family_counts_its_streams():
    for extra in ({"hc_sinkhorn_iters": 20}, {"hc_eps": 1e-6}, {"hc_lowrank": 64}):
        cfg = types.SimpleNamespace(
            model_type = "new_hc_family", hidden_size = 1024, hc_mult = 4, **extra
        )
        assert residual_stream_width(cfg) == 4096
    assert (
        residual_stream_width(types.SimpleNamespace(model_type = "other", hidden_size = 64, hc_count = 4))
        == 64
    )


@pytest.mark.parametrize(
    "module, cls",
    [
        ("glm5_next", "Glm5NextTextConfig"),
        ("deepseek_v4", "DeepseekV4Config"),
        ("hy_v4", "HYV4Config"),
        ("hy_v4_vl", "HYV4VLTextConfig"),
    ],
)
def test_native_hyper_connection_configs(module, cls):
    # Each of these models feeds its layers inputs_embeds expanded to [batch, seq, hc_mult, hidden].
    config_module = pytest.importorskip(
        f"transformers.models.{module}.configuration_{module}",
        reason = f"this transformers has no {module}",
    )
    text = getattr(config_module, cls)()
    assert text.hc_mult > 1
    assert residual_stream_width(text) == text.hidden_size * text.hc_mult
