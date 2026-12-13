# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Krea 2 with prefix-K/V attention and the text trim is never armed for CUDA graphs: the per-prompt key start would
decline every whole-step call, while arming still sized an offloaded placement (every block streamed)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
if not hasattr(diffusers, "Krea2Transformer2DModel"):
    pytest.skip("diffusers without Krea 2", allow_module_level = True)

from core.inference import diffusion_cuda_graph as cg  # noqa: E402
from core.inference import diffusion_krea2_prefix_kv as pkv  # noqa: E402
from core.inference import diffusion_krea2_text_trim as trim  # noqa: E402


def _model():
    torch.manual_seed(0)
    return diffusers.Krea2Transformer2DModel(
        in_channels = 8,
        num_layers = 2,
        attention_head_dim = 16,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        intermediate_size = 32,
        timestep_embed_dim = 16,
        text_hidden_dim = 32,
        num_text_layers = 3,
        text_num_attention_heads = 2,
        text_num_key_value_heads = 2,
        text_intermediate_size = 32,
        num_layerwise_text_blocks = 1,
        num_refiner_text_blocks = 1,
        axes_dims_rope = (4, 6, 6),
    ).eval()


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for env in (pkv.PREFIX_ENV, pkv.PREFIX_GRAPHS_ENV, trim.TEXT_TRIM_ENV):
        monkeypatch.delenv(env, raising = False)


def _eligible(model):
    pipe = SimpleNamespace(transformer = model)
    return cg.graph_eligible(
        SimpleNamespace(device = "cuda", backend = "cuda"),
        family = SimpleNamespace(name = "krea-2", supports_cuda_graph = True),
        pipe = pipe,
        offload_active = False,
        cache_active = False,
        speed_mode = "default",
    )


def test_prefix_kv_with_text_trim_declines_graphs():
    model = _model()
    assert pkv.install(model) > 0
    assert cg._graph_unsafe(model) == pkv.GRAPH_UNSAFE_REASON
    ok, reason = _eligible(model)
    assert not ok and reason == pkv.GRAPH_UNSAFE_REASON


@pytest.mark.parametrize("env", [(pkv.PREFIX_GRAPHS_ENV, "1"), (trim.TEXT_TRIM_ENV, "0")])
def test_switch_or_untrimmed_text_keeps_graphs(monkeypatch, env):
    monkeypatch.setenv(*env)
    model = _model()
    assert pkv.install(model) > 0
    assert cg._graph_unsafe(model) is None


def test_prefix_kv_off_never_marks(monkeypatch):
    monkeypatch.setenv(pkv.PREFIX_ENV, "0")
    model = _model()
    assert pkv.install(model) == 0
    assert cg._graph_unsafe(model) is None
