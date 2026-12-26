# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import threading
import types

import pytest
import torch

transformers = pytest.importorskip("transformers")

from unsloth.models import _decode_graphs as G
from unsloth.models import _generic_decode_graphs as GG
from unsloth.models import vision


def _granite():
    # Static caches on transformers 4.57 and 5.x (its MoE classes only take them from 5.x on).
    config = transformers.GraniteConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 4,
        num_key_value_heads = 4, max_position_embeddings = 128, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2,
    )  # fmt: skip
    return transformers.GraniteForCausalLM(config).eval()


def _name(config, value):
    # The setter would check that flash attention is installed.
    config._attn_implementation_internal = value


def _ready(
    model,
    seen,
    fail = None,
):
    model._old_generate = model.generate

    def generate(self, *args, **kwargs):
        seen.append(
            (self.config.get_text_config()._attn_implementation, kwargs.get("cache_implementation"))
        )
        if fail is not None:
            raise fail
        return torch.zeros(1, 1)

    model._old_generate = types.MethodType(generate, model)
    model.generate = types.MethodType(vision.unsloth_base_fast_generate, model)
    return model


IDS = torch.randint(3, 60, (2, 7))


@pytest.fixture
def graphs(monkeypatch):
    calls = []

    def would_replay(model, args, kwargs, input_ids):
        calls.append(G.enabled.__name__)
        return True

    monkeypatch.setattr(GG, "would_replay", would_replay)
    monkeypatch.delenv("UNSLOTH_FLASH_ATTENTION_GENERATE", raising = False)
    monkeypatch.delenv("UNSLOTH_DISABLE_STATIC_GENERATION", raising = False)
    return calls


def test_generates_on_sdpa_with_a_static_cache_and_restores(graphs):
    seen, model = [], _granite()
    _name(model.config, "flash_attention_2")
    _ready(model, seen)
    for _ in range(2):
        model.generate(input_ids = IDS, max_new_tokens = 32)
        assert model.config._attn_implementation == "flash_attention_2"
    assert seen == [("sdpa", "static")] * 2


def test_restores_after_an_error(graphs):
    seen, model = [], _granite()
    _name(model.config, "flash_attention_2")
    _ready(model, seen, fail = ValueError("stop"))
    with pytest.raises(ValueError, match = "stop"):
        model.generate(input_ids = IDS, max_new_tokens = 32)
    assert seen == [("sdpa", "static")] and model.config._attn_implementation == "flash_attention_2"


@pytest.mark.parametrize(
    "reason",
    ["no graphs", "env", "output_attentions", "past_key_values", "cache_implementation", "synced_gpus", "remote code",
     "no sdpa"],
)  # fmt: skip
def test_keeps_flash_attention_and_the_growing_cache(graphs, monkeypatch, reason):
    seen, model, kwargs = [], _granite(), {}
    _name(model.config, "flash_attention_2")
    if reason == "no graphs":
        monkeypatch.setattr(GG, "would_replay", lambda *a: False)
    elif reason == "env":
        monkeypatch.setenv("UNSLOTH_FLASH_ATTENTION_GENERATE", "1")
    elif reason == "output_attentions":
        kwargs["output_attentions"] = True
    elif reason == "past_key_values":
        kwargs["past_key_values"] = transformers.DynamicCache()
    elif reason == "cache_implementation":
        kwargs["cache_implementation"] = "dynamic"
    elif reason == "synced_gpus":
        kwargs["synced_gpus"] = True
    else:
        name = "GraniteForCausalLM" if reason == "no sdpa" else "SomebodysModel"
        fields = {"_supports_sdpa": False} if reason == "no sdpa" else {}
        model.__class__ = type(name, (type(model),), {**fields, "__module__": "modeling_somebody"})
    _ready(model, seen).generate(input_ids = IDS, max_new_tokens = 32, **kwargs)
    assert len(seen) == 1 and seen[0][0] == "flash_attention_2" and seen[0][1] != "static", seen
    assert model.config._attn_implementation == "flash_attention_2"


def test_a_vision_tower_keeps_its_attention(graphs):
    config = transformers.Qwen2_5_VLConfig()
    for c in vision._iter_attention_configs(config):
        _name(c, "flash_attention_2")
    model = types.SimpleNamespace(config = config)
    text = [
        c
        for c in vision._text_attention_configs(config)
        if c._attn_implementation == "flash_attention_2"
    ]
    with vision._SdpaGenerate(model, text):
        assert config.get_text_config()._attn_implementation == "sdpa"
        assert config.vision_config._attn_implementation == "flash_attention_2"
    assert {c._attn_implementation for c in vision._iter_attention_configs(config)} == {
        "flash_attention_2"
    }


@pytest.mark.parametrize("first", [32, 8], ids = ["on sdpa", "on flash attention"])
def test_a_second_thread_waits_for_its_turn(monkeypatch, first):
    monkeypatch.delenv("UNSLOTH_FLASH_ATTENTION_GENERATE", raising = False)
    monkeypatch.setattr(G, "ENABLED", True)
    monkeypatch.setattr(GG, "would_replay", lambda m, a, kwargs, i: kwargs["max_new_tokens"] == 32)
    seen, model = {}, _granite()
    _name(model.config, "flash_attention_2")
    _ready(model, [])
    running, go = threading.Event(), threading.Event()

    def generate(self, *args, **kwargs):
        n = kwargs["max_new_tokens"]
        before = self.config._attn_implementation
        if n == first:
            # A nested call of the same thread does not wait.
            self.generate(input_ids = IDS, max_new_tokens = 4)
            running.set()
            assert go.wait(30)
        seen[n] = (before, self.config._attn_implementation)
        if n == first:
            raise ValueError("stop")

    model._old_generate = types.MethodType(generate, model)

    def call(n):
        try:
            model.generate(input_ids = IDS, max_new_tokens = n)
        except ValueError:
            pass

    second = 40 - first
    threads = [threading.Thread(target = call, args = (n,), daemon = True) for n in (first, second)]
    threads[0].start()
    assert running.wait(30)
    threads[1].start()
    threads[1].join(0.3)
    waited = threads[1].is_alive() and second not in seen
    go.set()
    for thread in threads:
        thread.join(30)
    assert waited and not any(thread.is_alive() for thread in threads)
    assert seen[32] == ("sdpa",) * 2 and seen[8] == ("flash_attention_2",) * 2
    assert model.config._attn_implementation == "flash_attention_2"
    assert not vision._FLASH_GENERATE_TURNS


@pytest.mark.parametrize(
    "rows, prompt, free, switches",
    [(4, 1500, 20, True), (1, 8000, 20, True), (4, 32000, 20, False), (1, 32000, 20, False),
     (1, 32000, 90, True)],
)  # fmt: skip
def test_a_prefill_mask_that_does_not_fit_keeps_flash_attention(
    graphs, monkeypatch, rows, prompt, free, switches
):
    total = types.SimpleNamespace(total_memory = (free + 4) * 1024**3)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: total)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (free * 1024**3, total.total_memory))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: 0)
    model = _granite().to(torch.bfloat16)
    _name(model.config, "flash_attention_2")
    cuda = property(lambda self: torch.device("cuda"))
    model.__class__ = type("GraniteForCausalLM", (type(model),), {"device": cuda})
    ids = IDS[:1, :1].expand(rows, prompt)
    kwargs = {"input_ids": ids, "max_new_tokens": 128}
    assert (vision._sdpa_generate_for_graphs(model, (), kwargs, ids) is not None) == switches


def test_would_replay_reads_the_call(monkeypatch):
    model = _granite()
    monkeypatch.setattr(GG, "wanted", lambda model: True)
    before = dict(GG.PLANS)
    assert GG.would_replay(model, (), {"input_ids": IDS, "max_new_tokens": 64}, IDS)
    assert not GG.would_replay(model, (), {"input_ids": IDS, "max_new_tokens": 2}, IDS)
    many = IDS[:1].expand(GG.MAX_BSZ + 1, -1)
    assert not GG.would_replay(model, (), {"input_ids": many, "max_new_tokens": 64}, many)
    monkeypatch.setattr(GG, "wanted", lambda model: False)
    assert not GG.would_replay(model, (), {"input_ids": IDS, "max_new_tokens": 64}, IDS)
    assert dict(GG.PLANS) == before
