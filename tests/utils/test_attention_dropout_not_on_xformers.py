# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import itertools
from types import SimpleNamespace

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.utils import attention_dispatch as ad

HEADS, TOKENS = 4, 24


class LowerTriangularMask:
    pass


class BlockDiagonalCausalLocalAttentionMask:
    def __init__(
        self,
        seqlens = (24,),
        window = 8,
    ):
        starts = [0, *itertools.accumulate(seqlens)]
        self.q_seqinfo = SimpleNamespace(seqstart_py = starts)
        self._window_size = window


class BlockDiagonalCausalMask:
    pass


def _seq_info(lengths):
    lengths = torch.tensor(lengths, dtype = torch.int32)
    ends = torch.nn.functional.pad(lengths.cumsum(0, dtype = torch.int32), (1, 0))
    return lengths, ends, int(lengths.max())


CASES = {
    "dense": dict(),
    "dense, xformers' causal mask": dict(causal_mask = LowerTriangularMask()),
    "packed": dict(seq_info = _seq_info([10, 14])),
    "packed, both directions": dict(seq_info = _seq_info([10, 14]), is_causal = False),
    "Mistral's window": dict(causal_mask = BlockDiagonalCausalLocalAttentionMask(), sliding_window = 8),
}


def _run(monkeypatch, kv_heads, config_kwargs, **case):
    calls = []

    def kernel(q, k, v, **kwargs):
        calls.append(kwargs.get("p"))
        return torch.zeros_like(q)

    monkeypatch.setattr(ad, "xformers_attention", kernel, raising = False)
    monkeypatch.setattr(ad, "build_xformers_block_causal_mask", lambda *a, **k: None, raising = False)
    monkeypatch.setattr(
        ad, "move_xformers_attention_bias", lambda bias, device: bias, raising = False
    )
    torch.manual_seed(0)
    q = torch.randn(1, HEADS, TOKENS, TOKENS)
    k = torch.randn(1, kv_heads, TOKENS, TOKENS)
    v = torch.eye(TOKENS).expand(1, kv_heads, TOKENS, TOKENS).clone().requires_grad_()
    context = ad.AttentionContext(
        **{
            **dict(
                bsz = 1,
                q_len = TOKENS,
                kv_seq_len = TOKENS,
                n_heads = HEADS,
                head_dim = TOKENS,
                requires_grad = True,
                seq_info = None,
                attention_mask = None,
                causal_mask = None,
                training = True,
            ),
            **case,
        }
    )
    config = ad.AttentionConfig(
        backend = ad.XFORMERS, n_kv_heads = kv_heads, n_groups = HEADS // kv_heads, **config_kwargs
    )
    out = ad.run_attention(config = config, context = context, Q = q, K = k, V = v)
    return calls, out.reshape(TOKENS, HEADS, TOKENS), v


@pytest.mark.parametrize("kv_heads", [4, 2])
@pytest.mark.parametrize("case", CASES.values(), ids = CASES)
def test_backward_uses_the_dropout_mask_of_the_forward(monkeypatch, case, kv_heads):
    kwargs = dict(xformers_kwargs = {"p": 0.3}, sdpa_kwargs = {"dropout_p": 0.3})
    calls, weights, v = _run(monkeypatch, kv_heads, kwargs, **case)
    assert calls == []
    masks = (weights == 0).transpose(0, 1)
    assert not torch.equal(masks[0], masks[1])
    cotangent = torch.randn(TOKENS, HEADS, TOKENS)
    (weights * cotangent).sum().backward()
    want = torch.einsum("qht,qhd->htd", weights.detach(), cotangent)
    want = want.view(kv_heads, HEADS // kv_heads, TOKENS, TOKENS).sum(1)
    torch.testing.assert_close(v.grad[0], want)


@pytest.mark.parametrize("case", CASES.values(), ids = CASES)
def test_no_dropout_keeps_xformers(monkeypatch, case):
    for kwargs in ({}, dict(xformers_kwargs = {"p": 0.0}, sdpa_kwargs = {"dropout_p": 0.0})):
        assert len(_run(monkeypatch, 4, kwargs, **case)[0]) == 1


@pytest.mark.parametrize(
    "extra, case",
    [
        ({"softcap": 50.0}, {}),
        ({"scale": 0.5}, {}),
        ({"softcap": 50.0}, CASES["Mistral's window"]),
        ({"scale": 0.5}, CASES["Mistral's window"]),
        ({"p": 0.2}, CASES["Mistral's window"]),
        ({}, dict(causal_mask = BlockDiagonalCausalMask())),
        ({}, dict(causal_mask = BlockDiagonalCausalLocalAttentionMask(), sliding_window = None)),
        (
            {},
            dict(causal_mask = BlockDiagonalCausalLocalAttentionMask((10, 14)), sliding_window = 8),
        ),
        ({}, dict(causal_mask = BlockDiagonalCausalLocalAttentionMask(), sliding_window = 4)),
    ],
    ids = [
        "softcap",
        "scale",
        "window softcap",
        "window scale",
        "window rate",
        "documents",
        "window",
        "windowed documents",
        "other window",
    ],
)
def test_dropout_that_sdpa_cannot_do_stops(monkeypatch, extra, case):
    kwargs = dict(xformers_kwargs = {"p": 0.1, **extra}, sdpa_kwargs = {"dropout_p": 0.1})
    with pytest.raises(RuntimeError, match = "Attention dropout has wrong gradients on xFormers"):
        _run(monkeypatch, 4, kwargs, **case)
    assert len(_run(monkeypatch, 4, dict(xformers_kwargs = {**extra, "p": 0.0}), **case)[0]) == 1


def test_it_is_said_once(monkeypatch, capsys):
    monkeypatch.setattr(ad, "_XFORMERS_DROPOUT_NOTED", [False])
    kwargs = dict(xformers_kwargs = {"p": 0.1}, sdpa_kwargs = {"dropout_p": 0.1})
    _run(monkeypatch, 4, dict(kwargs, xformers_kwargs = {}))
    assert "dropout" not in capsys.readouterr().out
    for _ in range(3):
        _run(monkeypatch, 4, kwargs)
    assert capsys.readouterr().out.count("Attention dropout runs on PyTorch attention") == 1


@pytest.mark.parametrize("noted", [False, True])
def test_a_compiled_layer_keeps_its_graph_after_the_note(monkeypatch, noted):
    flag = [noted]
    monkeypatch.setattr(ad, "_XFORMERS_DROPOUT_NOTED", flag)
    config = ad.AttentionConfig(
        backend = ad.XFORMERS, n_kv_heads = 2, n_groups = 1, sdpa_kwargs = {}
    ).with_dropout(0.3)

    def layer(q):
        context = ad.AttentionContext(
            bsz = 1,
            q_len = 8,
            kv_seq_len = 8,
            n_heads = 2,
            head_dim = 8,
            requires_grad = True,
            seq_info = None,
            attention_mask = None,
            causal_mask = None,
            training = True,
        )
        return ad.run_attention(config = config, context = context, Q = q, K = q, V = q)

    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    torch._dynamo.reset()
    compiled = torch.compile(layer, backend = backend)
    q = torch.randn(1, 2, 8, 8, requires_grad = True)
    compiled(q).sum().backward()
    first = len(graphs)
    assert first == 1
    flag[0] = not noted
    compiled(q)
    assert len(graphs) == first
