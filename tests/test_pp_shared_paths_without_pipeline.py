# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Without a pipeline, shared trainer functions behave as before and never load pp_driver.py."""

import sys
import types

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

import unsloth  # noqa: F401
from unsloth.models import _decode_graphs, _generic_decode_graphs, _utils, dpo_prefix_share, llama
from unsloth.utils import packing


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setitem(sys.modules, "unsloth.models.pp_driver", None)  # an import raises
    return LlamaForCausalLM(
        LlamaConfig(
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 2,
            num_attention_heads = 2,
            num_key_value_heads = 2,
            vocab_size = 32,
        )
    )


def test_the_host_embedding_is_still_looked_up(model, monkeypatch):
    monkeypatch.delenv("UNSLOTH_DECODE_HOST_EMBEDDING_GRAPHS", raising = False)
    assert _decode_graphs._host_embedding(model) is None
    table = object()
    monkeypatch.setattr(_generic_decode_graphs, "_offloaded_input_embedding", lambda m: table)
    assert _decode_graphs._host_embedding(model) is table


def test_for_inference_still_reaches_the_layout_checks(model, monkeypatch):
    seen = []
    monkeypatch.setattr(_utils, "_refuse_tensor_parallel_for_inference", seen.append)
    assert _utils._tensor_parallel_for_inference(model) is None
    assert seen == [model]


def test_a_transformers_cache_is_still_unpacked(model):
    cache = DynamicCache()
    keys = torch.randn(1, 2, 3, 8)
    for layer in range(2):
        cache.update(keys, keys + 1, layer)
    out = llama._cache_as_legacy_tuple(cache)
    assert isinstance(out, tuple) and len(out) == 2
    assert all(torch.equal(k, keys) and torch.equal(v, keys + 1) for k, v in out)


def test_the_prefix_share_answer_is_still_read(model, monkeypatch):
    asked = []
    monkeypatch.setattr(
        dpo_prefix_share, "_forwards_are_collective", lambda m: asked.append(m) or True
    )
    model._unsloth_dpo_prefix_share_eligible = True
    assert dpo_prefix_share._model_eligible(model, torch.device("cpu")) is False
    assert asked == [model]


def test_a_packed_row_is_still_probed(model, monkeypatch):
    probed = []

    def probe(model, layers, **inputs):
        probed.append(inputs)
        raise RuntimeError("probed")

    monkeypatch.setattr(packing, "_last_token_of_every_layer", probe)
    model.config.sliding_window = 4
    model.config._attn_implementation = "sdpa"
    with pytest.raises(RuntimeError, match = "probed"):
        packing.packed_rows_keep_window(model)
    assert probed


def test_the_checkpoint_planner_reads_the_schedule(monkeypatch):
    planner = object.__new__(_utils._AutoCheckpointSkip)
    planner.pp_pass = None
    stage = types.SimpleNamespace(
        _shapes = None, schedule = "gpipe", n_microbatches = 4, num_stages = 2, stage_index = 0
    )
    monkeypatch.setattr(type(planner), "_pp_stage", lambda self: stage)
    assert planner._pp_step_rows() is None
    assert planner._pp_in_flight() == (4, 4)


@pytest.mark.parametrize("adapter", [None, object()])
def test_only_a_pipeline_adapter_keeps_the_last_stage_from_driving(monkeypatch, adapter):
    from unsloth.models import pp_env, pp_native

    class Inkling2ForCausalLM(torch.nn.Module):
        pass

    class Decoder(torch.nn.Module):
        def pipeline_stage_forward(self):  # DeepSeek-V4.1
            pass

    inner = Inkling2ForCausalLM()
    parts = types.SimpleNamespace(adapter = adapter, inner = inner, decoder = Decoder())
    monkeypatch.setattr(pp_native, "_find_parts", lambda model: parts)
    layout = types.SimpleNamespace(schedule = "1f1b", fsdp2 = False, dp = 1)
    blocked = pp_env._driver_blocker(layout, inner)
    if adapter is None:
        assert blocked is None
    else:
        assert blocked == "Inkling2ForCausalLM (its stages run through a forward of their own)"
