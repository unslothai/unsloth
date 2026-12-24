# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU tests: a streamed image text encoder keeps its token table in RAM (same rows), tied tables keep streaming."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers.hooks")

from core.inference import diffusion_memory as mem  # noqa: E402
from core.inference.diffusion_te_embed_host import EMBED_HOST_ENV  # noqa: E402


class _TinyLM(torch.nn.Module):
    def __init__(self, tied = False):
        super().__init__()
        torch.manual_seed(0)
        self.embed_tokens = torch.nn.Embedding(50, 8).to(torch.bfloat16)
        self.proj = torch.nn.Linear(8, 8).to(torch.bfloat16)
        if tied:
            self.lm_head = torch.nn.Linear(8, 50, bias = False).to(torch.bfloat16)
            self.lm_head.weight = self.embed_tokens.weight

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, input_ids):
        return self.proj(self.embed_tokens(input_ids))


def _streamed(tied = False):
    from diffusers.hooks import apply_group_offloading

    m = _TinyLM(tied)
    apply_group_offloading(
        m,
        onload_device = torch.device("cpu"),
        offload_device = torch.device("cpu"),
        offload_type = "leaf_level",
        use_stream = False,
    )
    return m


@pytest.fixture(autouse = True)
def _tiny_tables_count(monkeypatch):
    monkeypatch.setattr(mem, "TOKEN_TABLE_HOST_MIN_MIB", 0)


def test_small_table_keeps_streaming(monkeypatch):
    monkeypatch.setattr(mem, "TOKEN_TABLE_HOST_MIN_MIB", 256)
    assert mem._keep_token_table_on_host(_streamed()) is False


def test_table_leaves_the_groups_and_the_rows_are_the_same(monkeypatch):
    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    ref, m = _streamed(), _streamed()
    before = len(mem._offload_groups(m))
    assert mem._keep_token_table_on_host(m) is True
    assert len(mem._offload_groups(m)) == before - 1
    ids = torch.tensor([[0, 3, 49, 3]])
    with torch.no_grad():
        assert torch.equal(ref(ids), m(ids))


def test_tied_table_and_kill_switch_keep_streaming(monkeypatch):
    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    tied = _streamed(tied = True)
    before = len(mem._offload_groups(tied))
    assert mem._keep_token_table_on_host(tied) is False
    assert len(mem._offload_groups(tied)) == before
    monkeypatch.setenv(EMBED_HOST_ENV, "0")
    assert mem._keep_token_table_on_host(_streamed()) is False


def test_encoder_without_a_token_table_is_left_alone():
    assert mem._keep_token_table_on_host(torch.nn.Linear(2, 2)) is False


def test_plain_host_table_without_a_file_mapping(monkeypatch):
    """Windows (and any table read into RAM): no mapping to check, the rows still come from the host table."""
    import sys

    from core.inference.diffusion_te_embed_host import file_mapped

    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    monkeypatch.setattr(sys, "platform", "win32")
    ref, m = _streamed(), _streamed()
    assert file_mapped(m.embed_tokens.weight.data) is False
    assert mem._keep_token_table_on_host(m) is True
    ids = torch.tensor([[7, 7, 1]])
    with torch.no_grad():
        assert torch.equal(ref(ids), m(ids))


def test_encoder_resident_on_the_card_is_unchanged(monkeypatch):
    """A card with room for the whole encoder installs no offload groups: its table stays with the other weights."""
    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    m = _TinyLM()
    assert mem._keep_token_table_on_host(m) is False
    assert "forward" not in m.embed_tokens.__dict__


def test_a_forward_that_stops_halfway_leaves_the_next_one_right(monkeypatch):
    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    ref, m = _streamed(), _streamed()
    assert mem._keep_token_table_on_host(m) is True
    ids = torch.tensor([[2, 9]])

    def stop(*_a):
        raise RuntimeError("stopped")

    handle = m.proj.register_forward_pre_hook(stop)
    with torch.no_grad(), pytest.raises(RuntimeError, match = "stopped"):
        m(ids)
    handle.remove()
    with torch.no_grad():
        assert torch.equal(ref(ids), m(ids))


def test_removing_the_offload_hooks_restores_the_stock_lookup(monkeypatch):
    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    ref, m = _TinyLM(), _streamed()
    assert mem._keep_token_table_on_host(m) is True
    mem._remove_group_offload_hooks(m)
    assert "forward" not in m.embed_tokens.__dict__
    assert mem._keep_token_table_on_host(m) is False  # no groups left
    ids = torch.tensor([[4, 1]])
    with torch.no_grad():
        assert torch.equal(ref(ids), m(ids))


class _Pipe:
    def __init__(self):
        self.transformer = torch.nn.Module()
        self.transformer.transformer_blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        self.text_encoder = _TinyLM()
        self.components = {"transformer": self.transformer, "text_encoder": self.text_encoder}


@pytest.mark.parametrize(
    "small_host, capped, env, expected",
    [
        (False, False, None, [(8, False)]),
        (False, True, None, [(2, False)]),
        (False, False, "3", [(3, False)]),
        (True, False, None, []),
    ],
)
def test_encoder_prefetch_depth_and_route(monkeypatch, small_host, capped, env, expected):
    """Low-RAM hosts run their own encoder prefetcher; capped pinned memory (WSL2) and the override bound the depth."""
    import inspect

    import diffusers.hooks as hooks

    from core.inference import diffusion_offload_prefetch as op

    if env is None:
        monkeypatch.delenv(op.PREFETCH_DEPTH_ENV, raising = False)
    else:
        monkeypatch.setenv(op.PREFETCH_DEPTH_ENV, env)
    stock = hooks.apply_group_offloading

    def on_cpu(module, **kwargs):
        kwargs.update(onload_device = torch.device("cpu"), use_stream = False, record_stream = False)
        kwargs.pop("non_blocking", None)
        kwargs.pop("low_cpu_mem_usage", None)
        stock(module, **kwargs)

    on_cpu.__signature__ = inspect.signature(stock)
    monkeypatch.setattr(hooks, "apply_group_offloading", on_cpu)
    monkeypatch.setattr(mem, "host_pinning_allowed", lambda *a, **k: True)
    monkeypatch.setattr(mem, "_pinned_memory_capped", lambda: capped)
    monkeypatch.setattr(mem, "_streamed_pin_plan", lambda *a, **k: (False, False))
    monkeypatch.setattr(mem, "_pin_top_level_group", lambda *a, **k: True)
    calls = []
    monkeypatch.setattr(
        op,
        "install_group_prefetch",
        lambda module, device, logger = None, *, depth = None, carry = True: (
            calls.append((depth, carry)) if isinstance(module, _TinyLM) else None
        ),
    )
    pipe = _Pipe()
    if small_host:
        pipe._unsloth_small_host = {"components": {"text_encoder": "memory-mapped"}}
    assert mem._apply_group_offload(pipe, "cuda", None, stream_text_encoders = True)
    assert calls == expected


def _t5(kind, dtype = torch.bfloat16):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = getattr(transformers, f"{kind}Config")(
        vocab_size = 64,
        d_model = 16,
        d_kv = 8,
        d_ff = 32,
        num_layers = 2,
        num_heads = 2,
        feed_forward_proj = "gated-gelu",
        is_encoder_decoder = False,
    )
    model = getattr(transformers, f"{kind}EncoderModel")(config).to(dtype).eval()
    return model.requires_grad_(False)


def _table_owners(module):
    table = module.get_input_embeddings().weight
    return [m for m in module.modules() if m._parameters.get("weight") is table]


def _offload_on_cpu(monkeypatch):
    import inspect

    import diffusers.hooks as hooks

    stock = hooks.apply_group_offloading

    def on_cpu(module, **kwargs):
        kwargs.update(onload_device = torch.device("cpu"), use_stream = False, record_stream = False)
        kwargs.pop("non_blocking", None)
        kwargs.pop("low_cpu_mem_usage", None)
        stock(module, **kwargs)

    on_cpu.__signature__ = inspect.signature(stock)
    monkeypatch.setattr(hooks, "apply_group_offloading", on_cpu)
    monkeypatch.setattr(mem, "host_pinning_allowed", lambda *a, **k: True)
    monkeypatch.setattr(mem, "_pinned_memory_capped", lambda: False)
    monkeypatch.setattr(mem, "_pin_top_level_group", lambda *a, **k: True)


def _tier(tier, pipe):
    if tier == "group":
        return mem._apply_group_offload(pipe, "cuda", None, stream_text_encoders = True)
    mem._apply_streaming_offload(pipe, "cuda", None)  # raises when it cannot
    return True


@pytest.mark.parametrize("kind", ["UMT5", "T5"])
@pytest.mark.parametrize("tier", ["group", "streaming"])
@pytest.mark.parametrize("storage", ["dense", "fp8"])
def test_wan_and_t5_encoders_keep_their_table_out_of_every_group(monkeypatch, kind, tier, storage):
    """The table sits in two modules (``shared`` and ``encoder.embed_tokens``): one owner, no group holds it."""
    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    _offload_on_cpu(monkeypatch)
    priced = []
    monkeypatch.setattr(
        mem, "_streamed_pin_plan", lambda dit, enc, *a, **k: priced.append(enc) or (False, False)
    )
    monkeypatch.setattr(mem, "_module_pin_mib", lambda m: len(_table_owners(m)) if m is enc else 0)
    ref, enc = _t5(kind), _t5(kind)
    if storage == "fp8":
        import types

        from core.inference.diffusion_precision import _cast_fp8
        for m in (ref, enc):
            _cast_fp8(m, types.SimpleNamespace(dtype = torch.bfloat16))
    names = set(ref.state_dict())
    pipe = _Pipe()
    pipe.text_encoder = pipe.components["text_encoder"] = enc
    assert _tier(tier, pipe)
    table = enc.get_input_embeddings().weight
    assert _table_owners(enc) == [enc.shared] and priced == [1]
    held = [
        t for g in mem._offload_groups(enc) for m in g.modules for t in m.parameters(recurse = False)
    ]
    assert held and all(t is not table for t in held)
    assert set(enc.state_dict()) == names
    ids = torch.tensor([[5, 9, 63, 1, 0]])
    with torch.no_grad():
        assert torch.equal(ref(ids).last_hidden_state, enc(ids).last_hidden_state)


@pytest.mark.parametrize("tier", ["group", "streaming"])
def test_kill_switch_streams_the_t5_table_from_both_modules(monkeypatch, tier):
    monkeypatch.setenv(EMBED_HOST_ENV, "0")
    _offload_on_cpu(monkeypatch)
    monkeypatch.setattr(mem, "_streamed_pin_plan", lambda *a, **k: (False, False))
    pipe = _Pipe()
    enc = pipe.text_encoder = pipe.components["text_encoder"] = _t5("UMT5")
    assert _tier(tier, pipe)
    assert len(_table_owners(enc)) == 2


def test_a_tied_head_and_a_different_lookup_keep_their_own_table():
    from core.inference.diffusion_te_embed_host import merge_tied_token_tables

    m = _TinyLM(tied = True)
    assert merge_tied_token_tables(m) == 0 and len(_table_owners(m)) == 2
    m = _TinyLM()
    m.scaled = torch.nn.Embedding(50, 8, padding_idx = 3)
    m.scaled.weight = m.embed_tokens.weight
    m.copy = torch.nn.Embedding(50, 8)
    assert merge_tied_token_tables(m) == 0 and len(_table_owners(m)) == 2


@pytest.mark.parametrize("kind", ["UMT5", "T5"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_small_host_leaves_the_t5_table_mapped_and_the_output_the_same(monkeypatch, kind, dtype):
    from core.inference import diffusion_small_host as sh

    monkeypatch.delenv(EMBED_HOST_ENV, raising = False)
    ref, enc = _t5(kind), _t5(kind)
    monkeypatch.setenv(EMBED_HOST_ENV, "0")
    sh.prepare_streamed_encoder_(ref, dtype)
    monkeypatch.delenv(EMBED_HOST_ENV)
    table = enc.shared.weight
    sh.prepare_streamed_encoder_(enc, dtype)
    assert enc.encoder.embed_tokens is enc.shared
    assert enc.shared.weight is table and table.dtype == torch.bfloat16
    assert all(p is not table for p in enc.parameters())
    assert enc.dtype == ref.dtype == dtype
    ids = torch.tensor([[5, 9, 63, 1, 0]])
    with torch.no_grad():
        assert torch.equal(ref(ids).last_hidden_state, enc(ids).last_hidden_state)
