# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""generate() reads the largest position and "is there padding?" from the GPU once per call, not at every token: a read
makes Python wait for the token before it can queue the next one."""

import os
import traceback
import types

import pytest

import unsloth  # noqa: F401  (must precede transformers)
import torch
import transformers
from packaging.version import Version
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

import unsloth.models._decode_graphs as G
import unsloth.models.llama as L
import unsloth.models.qwen3 as Q

HEAD_DIM = 8


class _Rope(torch.nn.Module):
    def __init__(self):
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
        freqs = torch.outer(torch.arange(256).float(), inv)
        self.cos, self.sin = (
            torch.cat((freqs, freqs), -1).cos(),
            torch.cat((freqs, freqs), -1).sin(),
        )
        self.asked = []

    def get_cached(
        self,
        seq_len,
        device_index = 0,
    ):
        self.asked.append(seq_len)
        return self.cos[:seq_len], self.sin[:seq_len]

    def extend_rope_embedding(self, x, seq_len):
        return self.cos, self.sin


class _HostReads(TorchDispatchMode):
    """Host reads (.item(), int(), bool()) started from Unsloth's files."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        if "_local_scalar_dense" in str(func):
            frames = [f.filename for f in traceback.extract_stack() if "/torch/" not in f.filename]
            folder = os.path.dirname(L.__file__)
            self.count += any(name.startswith(folder) for name in frames[-3:])
        return func(*args, **(kwargs or {}))


def _model(name, monkeypatch):
    monkeypatch.setattr(L, "DEVICE_TYPE_TORCH", "cpu")
    monkeypatch.setattr(L, "DEVICE_COUNT", 1)
    torch.manual_seed(0)
    sizes = dict(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = HEAD_DIM,
        eos_token_id = None, bos_token_id = None, pad_token_id = 0,
    )  # fmt: skip
    if name == "llama":
        model = LlamaForCausalLM(LlamaConfig(**sizes)).eval()
        decode = L.LlamaModel_fast_forward_inference
    else:
        model = Qwen3ForCausalLM(Qwen3Config(**sizes)).eval()
        decode = L._LlamaModel_fast_forward_inference(Q.Qwen3Attention_fast_forward_inference)
    model.max_seq_length = 256
    rope = _Rope()
    for layer in model.model.layers:
        layer._per_layer_device = torch.device("cpu")
        layer.self_attn.num_key_value_groups = 2
        layer.self_attn.head_dim = HEAD_DIM
    stock = type(model).forward
    fast = L.CausalLM_fast_forward(decode)

    def forward(
        self,
        input_ids = None,
        position_ids = None,
        attention_mask = None,
        **kwargs,
    ):
        cache = kwargs.pop("cache", None)
        cache = kwargs.pop("past_key_values", None) if cache is None else cache
        if input_ids.shape[1] > 1 or cache is None or len(cache) == 0:
            kwargs = {k: v for k, v in kwargs.items() if k in ("use_cache", "return_dict")}
            out = stock(
                self, input_ids = input_ids, position_ids = position_ids, attention_mask = attention_mask, **kwargs
            )  # fmt: skip
            for layer in self.model.layers:
                for key in ("paged_attention", "paged_attention_K", "paged_attention_V"):
                    layer.self_attn.__dict__.pop(key, None)
                layer.self_attn.rotary_emb = rope
            return out
        self.steps.append(position_ids[..., -1:].clone())
        return fast(
            self, input_ids = input_ids, position_ids = position_ids, attention_mask = attention_mask,
            past_key_values = cache, use_cache = True, return_dict = True,
        )  # fmt: skip

    model.steps = []
    model.forward = types.MethodType(forward, model)
    model.prepare_inputs_for_generation = types.MethodType(
        L._fast_prepare_inputs_for_generation, model
    )
    return model, rope


def _generate(
    model,
    new,
    scope = True,
    **inputs,
):
    model.steps.clear()
    kwargs = dict(max_new_tokens = new, do_sample = False, use_cache = True, **inputs)
    with torch.no_grad():
        if not scope:
            return model.generate(**kwargs)
        with G.plan_scope("eager"):  # as unsloth's generate() runs the call
            return model.generate(**kwargs)


@pytest.mark.parametrize("name", ["llama", "qwen3"])
@pytest.mark.parametrize("padded", [False, True])
def test_no_host_read_per_token(name, padded, monkeypatch):
    model, rope = _model(name, monkeypatch)
    ids = torch.randint(1, 64, (3, 9), generator = torch.Generator().manual_seed(0))
    mask = torch.ones_like(ids)
    if padded:
        mask[1, :4] = 0
        mask[2, :2] = 0
    counts = []
    for new in (6, 16):
        with _HostReads() as reads:
            out = _generate(model, new, input_ids = ids, attention_mask = mask)
        counts.append(reads.count)
    assert out.shape == (3, 9 + 16)
    assert counts[1] == counts[0], "a read for every token"
    # The rows asked for are the ones a read per token asks for, and the tokens are the same.
    asked = list(rope.asked)
    rope.asked.clear()
    assert torch.equal(_generate(model, 16, scope = False, input_ids = ids, attention_mask = mask), out)
    assert rope.asked == asked[-len(rope.asked) :]


def test_bound_is_the_largest_position(monkeypatch):
    """Left padding, and positions the caller passed that start far above the length of the prompt."""
    model, _ = _model("llama", monkeypatch)
    ids = torch.randint(1, 64, (2, 7), generator = torch.Generator().manual_seed(1))
    mask = torch.ones_like(ids)
    mask[0, :3] = 0
    seen = []
    real = G.step_positions
    monkeypatch.setattr(
        G, "step_positions", lambda p: seen.append((real(p), int(p.max()) + 1)) or seen[-1][0]
    )
    own = (mask.cumsum(-1) - 1).clamp(min = 0) + 100
    for extra in ({}, {"position_ids": own}):
        seen.clear()
        _generate(model, 12, input_ids = ids, attention_mask = mask, **extra)
        assert len(seen) == 11 and all(bound == largest for bound, largest in seen), seen
    # A second call starts again from its own prompt, and nothing is left behind.
    seen.clear()
    _generate(model, 5, input_ids = ids[:, :4], attention_mask = torch.ones(2, 4, dtype = torch.long))
    assert [bound for bound, _ in seen] == [5, 6, 7, 8]
    assert G.position_bound(model, own, True) is None and G.full_mask(model, mask, True) is None
    assert not hasattr(own, "_unsloth_position_end") and not hasattr(mask, "_unsloth_full")


def _recorder(monkeypatch, layers = 2):
    """A stock model behind Unsloth's input preparation that logs (known, read) for each step."""
    monkeypatch.setattr(L, "_cache_as_legacy_tuple", lambda cache: cache)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = layers,
            num_attention_heads = 4, num_key_value_heads = 2, eos_token_id = None,
            bos_token_id = None, pad_token_id = 0,
        )
    ).eval()  # fmt: skip
    stock = type(model).forward
    model.steps = []

    def forward(
        self,
        input_ids = None,
        position_ids = None,
        attention_mask = None,
        **kwargs,
    ):
        for tensor, name, read in (
            (position_ids, "_unsloth_position_end", lambda p: int(p.max()) + 1),
            (attention_mask, "_unsloth_full", lambda m: bool((m == 1).all())),
        ):
            known = getattr(tensor, name, None)
            if known is not None:
                self.steps.append((name, known, read(tensor)))
        return stock(
            self, input_ids = input_ids, position_ids = position_ids, attention_mask = attention_mask, **kwargs
        )  # fmt: skip

    model.forward = types.MethodType(forward, model)
    model.prepare_inputs_for_generation = types.MethodType(
        L._fast_prepare_inputs_for_generation, model
    )
    return model


@pytest.mark.parametrize("mode", ["greedy", "beams", "lookup", "assistant"])
@pytest.mark.parametrize("padding", ["left", "right", "own"])
def test_known_values_equal_a_read(mode, padding, monkeypatch):
    """Beams, steps of several tokens, rejected candidates, an assistant inside the call, prompts padded on the right."""
    if mode == "assistant" and Version(transformers.__version__) < Version("5.2.0"):
        pytest.skip("transformers 4 rejects past_key_values for the assistant, before and after")
    model = _recorder(monkeypatch)
    rows = 1 if mode in ("lookup", "assistant") else 2
    ids = torch.randint(1, 64, (rows, 7), generator = torch.Generator().manual_seed(1))
    mask = torch.ones_like(ids)
    if padding == "left":
        mask[0, :3] = 0
    elif padding == "right":
        mask[:, 5:] = 0
    kwargs = {
        "greedy": {},
        "beams": {"num_beams": 3},
        "lookup": {"prompt_lookup_num_tokens": 3, "eos_token_id": 64},  # never generated
    }.get(mode)
    assistant = None
    if kwargs is None:
        assistant = _recorder(monkeypatch, layers = 1)
        kwargs = {"assistant_model": assistant}
    if padding == "own":
        kwargs["position_ids"] = torch.arange(7).expand(rows, -1) + 100
    _generate(model, 10, input_ids = ids, attention_mask = mask, **kwargs)
    steps = model.steps + (assistant.steps if assistant is not None else [])
    assert steps and all(known == read for _, known, read in steps), steps


def test_mask_length_is_not_taken_as_a_position():
    """The graphs' upper bound (padding counted) must not choose the rotary table of an eager step."""
    position_ids = torch.tensor([[4], [2]])
    position_ids._unsloth_position_bound = 9
    assert G.step_positions(position_ids) == 5


@pytest.mark.parametrize("sliding_window", [None, 4, 9])
@pytest.mark.parametrize("padded", [False, True])
def test_step_mask_is_the_stock_one(padded, sliding_window):
    from unsloth.models._attn_mask_compat import _prepare_4d_causal_attention_mask_for_sdpa

    mask = torch.ones(2, 7, dtype = torch.long)
    if padded:
        mask[0, :3] = 0
    embeds = torch.zeros(2, 1, 4)
    stock = _prepare_4d_causal_attention_mask_for_sdpa(mask, (2, 1), embeds, 6, sliding_window)
    mask._unsloth_full = not padded
    with _HostReads() as reads:
        known = G.step_sdpa_mask(mask, (2, 1), embeds, 6, sliding_window)
    assert reads.count == 0
    assert (known is None) == (stock is None) and (stock is None or torch.equal(known, stock))
