# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import warnings
from types import SimpleNamespace

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models._utils as u


class _Module(torch.nn.Module):
    is_causal = True
    num_key_value_groups = 2


@pytest.fixture
def rocm(monkeypatch):
    def install(arch = "gfx1151", hip = "7.13.99004"):
        monkeypatch.setattr(torch.version, "hip", hip, raising = False)
        u._rocm_card_allows_sdpa.cache_clear()
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda index = 0: SimpleNamespace(gcnArchName = arch)
        )

    for name in (u._ROCM_SHORT_ROW_ENV_VAR, u._FLEX_LARGE_HEAD_DIM_ENV_VAR):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv(u._ROCM_WHOLE_BLOCK_ENV_VAR, "0")  # exact lengths reach flex
    monkeypatch.setattr(u, "_flex_tuned_bwd_device_ok", lambda: False)
    monkeypatch.setattr(u, "_flex_small_smem_device_ok", lambda: False)
    monkeypatch.setattr(u, "_flex_call_needs_backward", lambda *a: True)
    yield install
    u._rocm_card_allows_sdpa.cache_clear()


def _mask(kind, length):
    from torch.nn.attention.flex_attention import create_block_mask

    row = torch.arange(length)
    padding = torch.stack((row < length, row < length // 3))
    document = (row >= length // 2).long()

    def mask_mod(b, h, q, kv):
        mask = q >= kv
        if kind == "padded":
            return mask & padding[b, kv]
        if kind == "packed":
            return mask & (document[q] == document[kv])
        return mask & (q - kv < 40)

    return create_block_mask(mask_mod, 2, None, length, length, device = "cpu")


def _inputs(length, head_dim = 256):
    torch.manual_seed(0)
    return [torch.randn(2, heads, length, head_dim) for heads in (4, 2, 2)]


def _count_flex(monkeypatch):
    calls = []

    def flex(module, query, key, value, *args, **kwargs):
        calls.append(query.shape[2])
        return query, None

    return u._wrap_flex_attention_forward(flex), calls


@pytest.mark.parametrize("kind", ["padded", "packed", "sliding"])
def test_a_short_row_gives_the_flex_output(rocm, monkeypatch, kind):
    from torch.nn.attention.flex_attention import flex_attention

    rocm()
    wrapped, calls = _count_flex(monkeypatch)
    q, k, v = _inputs(150)
    mask = _mask(kind, 150)
    out = wrapped(_Module(), q, k, v, mask, scaling = 0.05)[0].transpose(1, 2)
    expected = flex_attention(q, k, v, block_mask = mask, scale = 0.05, enable_gqa = True)
    # A fully masked query row is NaN on some backends.
    rows = torch.isfinite(expected).all(-1) & (expected != 0).any(-1)
    assert not calls and rows.float().mean() > 0.6
    torch.testing.assert_close(out[rows], expected[rows], atol = 1e-5, rtol = 1e-4)


def test_only_short_training_rows_leave_flex(rocm, monkeypatch):
    rocm()
    wrapped, calls = _count_flex(monkeypatch)
    limit = u._ROCM_SHORT_ROW_TOKENS
    wrapped(_Module(), *_inputs(limit - 1), _mask("sliding", limit - 1), scaling = 0.05)
    assert calls == []
    for length in (
        limit + 1,
        limit,
        128,
    ):  # too long, and whole blocks, which have a faster flex kernel
        wrapped(_Module(), *_inputs(length), _mask("sliding", length), scaling = 0.05)
    assert calls == [limit + 1, limit, 128]
    wrapped(_Module(), *_inputs(150, 64), _mask("sliding", 150), scaling = 0.05)  # flash-sized head
    wrapped(_Module(), *_inputs(150), _mask("sliding", 150), softcap = 30.0)
    wrapped(_Module(), *_inputs(150), _mask("sliding", 150), kernel_options = {"num_warps": 8})
    monkeypatch.setattr(u, "_flex_call_needs_backward", lambda *a: False)
    wrapped(_Module(), *_inputs(150), _mask("sliding", 150), scaling = 0.05)
    assert calls == [limit + 1, limit, 128] + [150] * 4


def test_a_per_head_mask_stays_on_flex(rocm, monkeypatch):
    from torch.nn.attention.flex_attention import create_block_mask

    rocm()
    wrapped, calls = _count_flex(monkeypatch)
    mask = create_block_mask(
        lambda b, h, q, kv: (q >= kv) & (q - kv < 40 * (h + 1)), 2, 4, 150, 150, device = "cpu"
    )
    wrapped(_Module(), *_inputs(150), mask, scaling = 0.05)
    assert calls == [150]


@pytest.mark.parametrize("case", ["nvidia", "refused card", "switched off", "flex forced"])
def test_flex_stays_where_the_rule_does_not_apply(rocm, monkeypatch, case):
    rocm(
        arch = "gfx1200" if case == "refused card" else "gfx1151",
        hip = None if case == "nvidia" else "7.13",
    )
    if case == "switched off":
        monkeypatch.setenv(u._ROCM_SHORT_ROW_ENV_VAR, "0")
    if case == "flex forced":
        monkeypatch.setenv(u._FLEX_LARGE_HEAD_DIM_ENV_VAR, "1")
    wrapped, calls = _count_flex(monkeypatch)
    wrapped(_Module(), *_inputs(150), _mask("sliding", 150), scaling = 0.05)
    assert calls == [150]


@pytest.mark.parametrize(
    "chips", [("gfx1036", "gfx1200"), ("gfx1200", "gfx1036"), ("gfx1036", "gfx1201")]
)
def test_the_card_of_the_tensor_decides(rocm, monkeypatch, chips):
    """The graphics of a Ryzen processor (gfx1036) are often card 0. The current card must not matter."""
    rocm()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: SimpleNamespace(gcnArchName = chips[index])
    )
    wrapped, calls = _count_flex(monkeypatch)
    q, k, v = _inputs(150)
    for index, chip in enumerate(chips):
        real = u._rocm_card_takes_short_rows
        with monkeypatch.context() as patch:
            asked = []
            patch.setattr(
                u,
                "_rocm_card_takes_short_rows",
                lambda i, index = index: asked.append(i) or real(index),
            )
            calls.clear()
            wrapped(_Module(), q, k, v, _mask("sliding", 150), scaling = 0.05)
        assert asked == [q.device.index]
        assert calls == ([150] if chip == "gfx1200" else [])


class _Layers(torch.nn.Module):
    """A chain of layers; the stand-in for flex returns zeros, so a layer that took it is visible."""

    def __init__(self, count = 4):
        super().__init__()
        self.layers = torch.nn.ModuleList(_Module() for _ in range(count))
        self.attention = u._wrap_flex_attention_forward(
            lambda module, query, *args, **kwargs: (query.transpose(1, 2) * 0, None)
        )

    def forward(self, query, key, value, mask):
        outputs = []
        for layer in self.layers:
            out = self.attention(layer, query, key, value, mask, scaling = 0.05)[0]
            outputs.append(out)
            query = query + out.transpose(1, 2)
        return outputs


def _compiled(model, graphs):
    def backend(graph, inputs):
        graphs.append(graph)
        return graph

    torch._dynamo.reset()
    return torch.compile(model, backend = backend, fullgraph = True)


@pytest.mark.parametrize("arch, short_rows", [("gfx1151", True), ("gfx1200", False)])
def test_every_compiled_layer_decides_like_eager(rocm, arch, short_rows):
    rocm(arch = arch)
    model, graphs = _Layers(), []
    inputs = (*_inputs(150), _mask("sliding", 150))
    eager = model(*inputs)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message = r".*lru_cache.*'_utils\.py")
        compiled = _compiled(model, graphs)(*inputs)
    assert len(graphs) == 1
    for left, right in zip(eager, compiled):
        assert bool(left.any()) is bool(right.any()) is short_rows
        torch.testing.assert_close(left, right, equal_nan = True)


def test_a_compiled_block_shared_by_two_cards_asks_each_card(rocm, monkeypatch):
    from torch._subclasses import FakeTensorMode

    rocm()
    chips, asked, graphs = ("gfx1036", "gfx1200"), [], []

    def properties(index):
        asked.append(index)
        return SimpleNamespace(gcnArchName = chips[index])

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)

    def block(query):
        takes = u._rocm_card_takes_short_rows(query.device.index)
        return query.sum() if takes else query

    with FakeTensorMode():
        compiled = _compiled(block, graphs)
        shapes = [compiled(torch.empty(2, 3, device = f"cuda:{i}")).shape for i in (0, 1, 0, 1)]
    assert shapes == [(), (2, 3)] * 2
    assert asked == [0, 1] and len(graphs) == 2
