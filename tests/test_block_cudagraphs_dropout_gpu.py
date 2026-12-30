# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""Dropout in replayed CUDA graphs: compares gradients. The loss alone looks right when only backward uses another mask."""

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA GPU")

import unsloth  # noqa: F401, E402
import unsloth.models._block_compile as bc  # noqa: E402
from unsloth.utils import attention_dispatch as ad  # noqa: E402

H, HEADS, LENGTH, LAYERS, STEPS = 256, 4, 64, 3, 10


def _init(self, attention, hidden):
    torch.nn.Module.__init__(self)
    self.norm = torch.nn.LayerNorm(H)
    self.qkv = torch.nn.Linear(H, 3 * H)
    self.out = torch.nn.Linear(H, H)
    self.hidden = torch.nn.Dropout(hidden)
    self.attention_dropout = attention


def _forward(
    self,
    hidden_states,
    attention_mask = None,
    **kwargs,
):
    bsz, length, _ = hidden_states.shape
    qkv = self.qkv(self.norm(hidden_states)).view(bsz, length, 3, HEADS, H // HEADS)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    x = self.attend(q, k, v, attention_mask)
    return hidden_states + self.hidden(self.out(x.reshape(bsz, length, H)))


def _sdpa(self, q, k, v, mask):
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask = mask,
        dropout_p = self.attention_dropout if self.training else 0.0,
        is_causal = mask is None,
    ).transpose(1, 2)


def _routed(self, q, k, v, mask):
    """The attention call of the fast forwards where xFormers is the backend."""
    dropout = ad.training_dropout(self)
    config = ad.AttentionConfig(backend = ad.XFORMERS, n_kv_heads = HEADS, n_groups = 1).with_dropout(
        dropout
    )
    context = ad.AttentionContext(
        bsz = q.shape[0],
        q_len = q.shape[2],
        kv_seq_len = q.shape[2],
        n_heads = HEADS,
        head_dim = H // HEADS,
        requires_grad = q.requires_grad or bool(dropout),
        seq_info = None,
        attention_mask = mask,
        causal_mask = None,
        training = self.training,
    )
    return ad.run_attention(config = config, context = context, Q = q, K = k, V = v)


class RedrawnDropout(torch.autograd.Function):
    """xFormers' attention dropout: backward draws a mask of its own."""

    @staticmethod
    def attention(q, k, v, p):
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        return F.scaled_dot_product_attention(q, k, v, dropout_p = p, is_causal = True).transpose(1, 2)

    @staticmethod
    def forward(ctx, q, k, v, p):
        ctx.save_for_backward(q, k, v)
        ctx.p = p
        return RedrawnDropout.attention(q, k, v, p)

    @staticmethod
    def backward(ctx, grad):
        with torch.enable_grad():
            qkv = [t.detach().requires_grad_() for t in ctx.saved_tensors]
            out = RedrawnDropout.attention(*qkv, ctx.p)
        return *torch.autograd.grad(out, qkv, grad), None


@torch.compiler.disable
def _xformers_attention(
    q,
    k,
    v,
    attn_bias = None,
    p = 0.0,
):
    return RedrawnDropout.apply(q, k, v, p)


class EagerDropoutBlock(torch.nn.Module):
    __init__ = _init
    forward = _forward
    attend = _sdpa


class GpuDropoutDecoderLayer(torch.nn.Module):
    __init__ = _init
    forward = _forward
    attend = _sdpa


class RoutedDropoutDecoderLayer(torch.nn.Module):
    __init__ = _init
    forward = _forward
    attend = _routed


for _cls in (GpuDropoutDecoderLayer, RoutedDropoutDecoderLayer):
    bc._wrap(_cls, {**bc._COMPILE_OPTIONS, "triton.cudagraphs": True})


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)
    torch._dynamo.reset()
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    yield
    torch._dynamo.reset()
    torch.cuda.empty_cache()


def _padded_mask(side):
    mask = torch.ones(LENGTH, LENGTH, dtype = torch.bool, device = "cuda").tril()
    mask = mask[None, None].repeat(2, 1, 1, 1)
    if side == "right":
        mask[1, :, :, -20:] = False
    else:
        mask[1, :, :, :20] = False
    # A padding token sees itself, as the models do it: a row without any key is NaN.
    return mask | torch.eye(LENGTH, dtype = torch.bool, device = "cuda")


def _run(
    cls,
    attention,
    hidden,
    mask,
    gc,
    monkeypatch,
    seeded = True,
):
    """Gradients and loss of every step on one batch without an optimizer, and the replays of the last step."""
    from torch._inductor.cudagraph_trees import CUDAGraphTreeManager as Manager

    replays = [0]
    execute = Manager.execute_node

    def counted(self, *args, **kwargs):
        replays[0] += 1
        return execute(self, *args, **kwargs)

    torch.manual_seed(0)
    layers = torch.nn.ModuleList(cls(attention, hidden) for _ in range(LAYERS)).cuda().train()
    x = torch.randn(2, LENGTH, H, device = "cuda")
    grads, losses = [], []
    with monkeypatch.context() as patch:
        patch.setattr(Manager, "execute_node", counted)
        torch.manual_seed(7)
        for step in range(STEPS):
            if seeded:
                torch.manual_seed(100 + step)
            replays[0] = 0
            y = x.clone().requires_grad_()
            for layer in layers:
                if gc is None:
                    y = layer(y, attention_mask = mask)
                else:
                    y = ckpt(layer, y, mask, use_reentrant = gc == "reentrant")
            loss = y.float().square().mean()
            loss.backward()
            losses.append(loss.item())
            grads.append(torch.cat([p.grad.flatten().clone() for p in layers.parameters()]))
            layers.zero_grad(set_to_none = True)
    return grads, losses, replays[0]


def _differences(a, b):
    """One number per step: a maximum could hide a NaN."""
    return [float((x - y).norm() / y.norm()) for x, y in zip(a, b)]


@pytest.mark.parametrize("side", [None, "right", "left"])
@pytest.mark.parametrize("gc", [None, "reentrant", "nonreentrant"])
def test_attention_dropout_has_the_gradients_of_eager_code(side, gc, monkeypatch):
    mask = None if side is None else _padded_mask(side)
    want, losses, _ = _run(EagerDropoutBlock, 0.1, 0.0, mask, None, monkeypatch)
    got, graphed, replays = _run(GpuDropoutDecoderLayer, 0.1, 0.0, mask, gc, monkeypatch)
    assert replays or gc == "nonreentrant"
    assert all(d < 2e-3 for d in _differences(got, want))
    assert graphed == pytest.approx(losses, rel = 1e-4)
    # The test can fail: another mask is far away.
    assert all(d > 0.05 for d in _differences(want[1:], want[:-1]))


@pytest.mark.parametrize("gc", [None, "reentrant"])
def test_dropout_of_a_layer_routed_to_xformers_has_the_gradients_of_eager_code(gc, monkeypatch):
    monkeypatch.setattr(ad, "xformers_attention", _xformers_attention, raising = False)
    monkeypatch.setattr(ad, "build_xformers_block_causal_mask", lambda *a, **k: None)
    monkeypatch.setattr(ad, "move_xformers_attention_bias", lambda bias, device: bias)
    want, losses, _ = _run(EagerDropoutBlock, 0.1, 0.0, None, None, monkeypatch)
    got, graphed, replays = _run(RoutedDropoutDecoderLayer, 0.1, 0.0, None, gc, monkeypatch)
    assert all(d < 2e-3 for d in _differences(got, want))
    assert graphed == pytest.approx(losses, rel = 1e-4)
    assert replays


@pytest.mark.parametrize("attention, hidden", [(0.0, 0.1), (0.1, 0.1)])
def test_a_recompute_draws_the_hidden_dropout_of_its_forward(attention, hidden, monkeypatch):
    # Compiled plain dropout has its own random numbers, so the reference is the same graph without checkpointing.
    want, losses, _ = _run(GpuDropoutDecoderLayer, attention, hidden, None, None, monkeypatch)
    got, again, replays = _run(
        GpuDropoutDecoderLayer, attention, hidden, None, "reentrant", monkeypatch
    )
    assert replays
    assert all(d < 2e-3 for d in _differences(got, want))
    assert again == pytest.approx(losses, rel = 1e-4)
    assert all(d > 0.05 for d in _differences(want[1:], want[:-1]))


@pytest.mark.parametrize("attention, hidden", [(0.1, 0.0), (0.0, 0.1)])
def test_every_replay_draws_a_new_mask(attention, hidden, monkeypatch):
    run = _run(GpuDropoutDecoderLayer, attention, hidden, None, None, monkeypatch, seeded = False)
    assert run[2]
    assert len(set(run[1])) == STEPS
