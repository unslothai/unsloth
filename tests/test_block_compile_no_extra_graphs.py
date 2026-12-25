# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Batches and passes that need no graph of their own reuse the one a decoder layer has already compiled."""

import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")

# By file path: importing the unsloth package needs an accelerator.
_PATH = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_block_compile.py")
_SPEC = importlib.util.spec_from_file_location("_u_block_compile_no_extra_graphs", _PATH)
M = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(M)


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    # Other test modules set these for the whole process.
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)


class _PaddingDecoderLayer(torch.nn.Module):
    """A Qwen4 linear attention layer in small: the padding mask comes as `conv_mask`, None when no row is padded."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(8, 8)

    def forward(
        self,
        hidden_states,
        attention_mask = None,
        conv_mask = None,
        **kwargs,
    ):
        if conv_mask is not None:
            hidden_states = (hidden_states * conv_mask[:, :, None]).to(hidden_states.dtype)
        return self.mix(hidden_states, **kwargs)

    def mix(self, hidden_states, **kwargs):
        return hidden_states + torch.tanh(self.proj(hidden_states)).cumsum(1)


@pytest.fixture
def frames(monkeypatch):
    from torch._dynamo.testing import CompileCounter

    counter, real = CompileCounter(), torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: real(fn, backend = counter, fullgraph = False, dynamic = None),
    )
    original = _PaddingDecoderLayer.forward
    torch._dynamo.reset()
    M._wrap(_PaddingDecoderLayer, {})
    yield counter
    _PaddingDecoderLayer.forward = original
    torch._dynamo.reset()


def _padding(lengths, length):
    return torch.arange(length)[None] < torch.tensor(lengths)[:, None]


def _batch_mask(lengths, length):
    """As transformers hands it to linear attention layers: a view of the batch's int64 mask, None without padding."""
    if all(n == length for n in lengths):
        return None
    return _padding(lengths, length).long()[:, -length:]


def _step(layer, reference, lengths, length):
    mask = _batch_mask(lengths, length)
    x = torch.randn(len(lengths), length, 8)
    xs, xr = x.clone().requires_grad_(), x.clone().requires_grad_()
    out = layer(xs, conv_mask = mask)
    out.square().sum().backward()
    ref = _PaddingDecoderLayer.forward.__wrapped__(reference, xr, conv_mask = mask)
    ref.square().sum().backward()
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(xs.grad, xr.grad)


def test_a_batch_without_padding_reuses_the_graph_of_padded_ones(frames):
    layer, reference = _PaddingDecoderLayer().train(), _PaddingDecoderLayer().train()
    reference.load_state_dict(layer.state_dict())
    _step(layer, reference, [16, 12], 16)
    _step(layer, reference, [20, 17], 20)
    before = frames.frame_count
    _step(layer, reference, [24, 24], 24)
    _step(layer, reference, [18, 9], 18)
    _step(layer, reference, [14, 14], 14)
    assert frames.frame_count == before


def test_an_unpadded_first_batch_shares_its_graph_with_padded_ones(frames):
    layer, reference = _PaddingDecoderLayer().train(), _PaddingDecoderLayer().train()
    reference.load_state_dict(layer.state_dict())
    _step(layer, reference, [16, 16], 16)
    before = frames.frame_count
    _step(layer, reference, [16, 12], 16)
    assert frames.frame_count == before
    _step(layer, reference, [20, 17], 20)
    before = frames.frame_count
    _step(layer, reference, [24, 24], 24)
    _step(layer, reference, [16, 16], 16)
    assert frames.frame_count == before


def test_the_dense_causal_flag_reaches_only_the_layers_that_read_it(frames):
    """unsloth_zoo passes it to every Qwen4 layer of a batch without padding; Dynamo guards on each keyword."""
    layer = _PaddingDecoderLayer().train()
    x = torch.randn(2, 16, 8)
    plain = layer(x.clone().requires_grad_(), conv_mask = _batch_mask([16, 12], 16))
    plain.sum().backward()
    before = frames.frame_count
    layer(
        x.clone().requires_grad_(), conv_mask = None, unsloth_qsa_dense_causal = True
    ).sum().backward()
    assert frames.frame_count == before
    flag = {"unsloth_qsa_dense_causal": True, "conv_mask": None}
    assert M._same_keywords(layer, flag) == {"conv_mask": None}
    layer.self_attn = torch.nn.Module()
    layer.self_attn.indexer = torch.nn.Linear(2, 2)
    assert M._same_keywords(layer, flag) is flag


def test_the_ngram_layer_always_gets_its_token_ids_as_a_view():
    layer, ids = _PaddingDecoderLayer().train(), torch.arange(12).view(2, 6).clone()
    assert (
        M._same_keywords(layer, {"ple_input_ids": ids})["ple_input_ids"] is ids
    )  # no n-gram layer
    layer.ple = torch.nn.Linear(2, 2)
    seen = M._same_keywords(layer, {"ple_input_ids": ids})["ple_input_ids"]
    assert seen._base is ids and torch.equal(seen, ids)
    assert M._same_keywords(layer, {"ple_input_ids": seen})["ple_input_ids"] is seen
    assert M._same_keywords(layer, {"ple_input_ids": None})["ple_input_ids"] is None


def test_the_default_is_the_layout_transformers_hands_out():
    masking_utils = pytest.importorskip("transformers.masking_utils")
    make = getattr(masking_utils, "create_recurrent_attention_mask", None)
    if make is None:
        pytest.skip("this transformers builds no recurrent mask")
    mask = make(
        config = None,
        inputs_embeds = torch.zeros(2, 16, 8),
        attention_mask = _padding([16, 12], 16).long(),
    )
    assert M._mask_layout(mask, 16) == M._PADDING_DEFAULT


def test_where_padding_stays_none():
    layer, hidden = _PaddingDecoderLayer().train(), torch.zeros(2, 6, 8)
    none = {"conv_mask": None}
    assert (
        M._normalise_padding(layer, hidden[:1], none)["conv_mask"] is None
    )  # one row is never padded
    first = M._normalise_padding(layer, hidden, none)["conv_mask"]
    assert first.dtype == torch.int64 and torch.equal(first, torch.ones(2, 6, dtype = torch.int64))
    M._normalise_padding(layer, hidden, {"conv_mask": _padding([6, 4], 6)})
    rebuilt = M._normalise_padding(layer, hidden, none)["conv_mask"]
    assert rebuilt.dtype == torch.bool and torch.equal(rebuilt, torch.ones(2, 6, dtype = torch.bool))
    packed = {**none, "packed_seq_lengths": torch.tensor([4, 2])}
    assert M._normalise_padding(layer, torch.zeros(1, 6, 8), packed)["conv_mask"] is None
    assert "conv_mask" not in M._normalise_padding(layer, hidden, {"attention_mask": None})
    # A mask no all-ones tensor can stand in for: None stays None.
    M._normalise_padding(layer, hidden, {"conv_mask": torch.ones(2, 6)})
    assert M._normalise_padding(layer, hidden, none)["conv_mask"] is None


def test_both_masks_of_a_layer_are_kept():
    layer, hidden = _PaddingDecoderLayer().train(), torch.zeros(2, 6, 8)
    causal = torch.ones(6, 6, dtype = torch.bool).tril()[None, None].repeat(2, 1, 1, 1)
    layer.is_causal = True
    layer.self_attn = layer
    M._normalise_mask(layer, hidden, {"attention_mask": causal})
    M._normalise_padding(layer, hidden, {"conv_mask": _padding([6, 4], 6)})
    calls = [
        M._normalise_padding(
            layer,
            hidden,
            M._normalise_mask(layer, hidden, {"attention_mask": None, "conv_mask": None}),
        )
        for _ in range(2)
    ]
    assert calls[0]["attention_mask"] is calls[1]["attention_mask"] is not None
    assert calls[0]["conv_mask"] is calls[1]["conv_mask"] is not None


def test_a_pass_without_autograd_builds_one_graph(frames):
    """DPO / KTO reference pass: the embedding hook marks only the first layer's input as requiring a gradient."""
    first, second = _PaddingDecoderLayer().train(), _PaddingDecoderLayer().train()
    x = torch.randn(2, 16, 8)
    second(first(x.clone().requires_grad_())).sum().backward()
    first.requires_grad_(False), second.requires_grad_(False)
    before = frames.frame_count
    with torch.no_grad():
        middle = first(x.clone().requires_grad_())
        one = frames.frame_count - before
        out = second(middle)
    assert one >= 1 and frames.frame_count - before == one
    assert not out.requires_grad
    unwrapped = _PaddingDecoderLayer.forward.__wrapped__
    torch.testing.assert_close(out, unwrapped(second, unwrapped(first, x)))


def test_a_recompute_sees_the_padding_its_forward_saw(frames):
    """Two forwards before the first backward (pipeline stages): only the second one has a padding mask."""
    from torch.utils.checkpoint import checkpoint

    layer, reference = _PaddingDecoderLayer().train(), _PaddingDecoderLayer().train()
    reference.load_state_dict(layer.state_dict())
    xs = [torch.randn(2, n, 8).requires_grad_() for n in (16, 12)]
    masks = [None, _padding([12, 7], 12)]
    outs = [checkpoint(layer, x, conv_mask = mask, use_reentrant = False) for x, mask in zip(xs, masks)]
    for out in outs:
        out.square().sum().backward()
    for x, mask in zip(xs, masks):
        y = x.detach().clone().requires_grad_()
        ref = _PaddingDecoderLayer.forward.__wrapped__(reference, y, conv_mask = mask)
        ref.square().sum().backward()
        torch.testing.assert_close(x.grad, y.grad)
    torch.testing.assert_close(layer.proj.weight.grad, reference.proj.weight.grad)
