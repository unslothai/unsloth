# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Fused Inkling 2 block / message attention residual (unsloth/kernels/inkling2_residual.py).

The Triton kernels run on CPU under TRITON_INTERPRET=1 (set before triton imports, so in a subprocess): forward and
input gradients against an fp64 oracle, then the routing patch_inkling2_model installs on modules shaped like
transformers' residuals (the real Inkling 2 Loop classes too when the installed transformers has them): engaged
only where the stock math is what runs, and the stock forward otherwise."""

import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

_ROOT = pathlib.Path(__file__).resolve().parents[1]

_PRELUDE = textwrap.dedent(
    """
    import importlib.util, os, sys, torch
    assert os.environ["TRITON_INTERPRET"] == "1"
    root = sys.argv[1]
    spec = importlib.util.spec_from_file_location("_t_ink2", root + "/unsloth/models/inkling2.py")
    ink2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ink2)
    kern = ink2._residual_kernels()
    assert kern.__file__.startswith(root), kern.__file__

    def oracle(b, p, q, eps):
        s = torch.cat([b, p.unsqueeze(-2)], -2).double()
        s = s * torch.rsqrt(s.square().mean(-1, keepdim = True) + eps)
        h = s.shape[-1]
        w = torch.softmax(torch.matmul(q.double().view(-1, h) * h ** -0.5, s.transpose(-1, -2)), -1)
        return torch.matmul(w, s)

    def rel(a, r):
        return float((a.detach().double() - r.detach()).abs().max() / (r.detach().abs().max() + 1e-30))
    """
)


def _run(body, extra_env = None):
    env = dict(os.environ, TRITON_INTERPRET = "1", CUDA_VISIBLE_DEVICES = "")
    env.pop("UNSLOTH_INKLING2_FUSED_RESIDUAL", None)
    env.update(extra_env or {})
    out = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(body), str(_ROOT)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
    )
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-6000:]
    return out.stdout


def test_kernel_matches_fp64_oracle_forward_and_input_grads():
    out = _run(
        """
        torch.manual_seed(0)
        # (blocks before the partial row, queries, hidden, block dtype): first layer (no blocks), Mini's 1 / 3 / 4
        # query forms, hidden not a multiple of the 128 tile, bf16 block states with an fp32 partial as the layers pass.
        for nb, qn, h, bd in [(0, 1, 72, torch.float32), (2, 1, 200, torch.bfloat16), (5, 3, 130, torch.float32),
                              (8, 4, 256, torch.bfloat16), (9, 1, 64, torch.float32), (15, 2, 40, torch.float32)]:
            b = (torch.randn(2, 3, nb, h) * 3).to(bd).requires_grad_()
            p = torch.randn(2, 3, h).requires_grad_()
            q = torch.randn(qn, h) * 4
            assert kern.fused_residual_supported(b, p, q)
            o = kern.inkling2_fused_residual(b, p, q, 1e-6)
            assert o.shape == (2, 3, qn, h) and o.dtype == torch.float32
            g = torch.randn_like(o)
            gb, gp = torch.autograd.grad(o, (b, p), g)
            assert gb.dtype == bd and gp.dtype == torch.float32 and gb.shape == b.shape
            b64, p64 = b.detach().double().requires_grad_(), p.detach().double().requires_grad_()
            o64 = oracle(b64, p64, q, 1e-6)
            assert rel(o, o64) < 2e-6, (nb, qn, rel(o, o64))
            gp64 = torch.autograd.grad(o64, p64, g.double(), retain_graph = True)[0]
            assert rel(gp, gp64) < 2e-6, (nb, qn, rel(gp, gp64))
            if nb:
                gb64 = torch.autograd.grad(o64, b64, g.double())[0]
                # bf16 block grads: one bf16 rounding of the fp32 grad, as the stock cat(...).float() backward does
                assert rel(gb, gb64) < (8e-3 if bd == torch.bfloat16 else 2e-6), (nb, qn, rel(gb, gb64))
        # A strided slice of a larger stack (the message residual's previous pass blocks): read in place.
        big = torch.randn(2, 3, 9, 96).bfloat16()
        b = big[..., 4:, :].requires_grad_()
        p = torch.randn(2, 3, 96).requires_grad_()
        q = torch.randn(4, 96)
        assert not b.is_contiguous()
        o = kern.inkling2_fused_residual(b, p, q, 1e-6)
        g = torch.randn_like(o)
        gb, gp = torch.autograd.grad(o, (b, p), g)
        b64, p64 = b.detach().double().requires_grad_(), p.detach().double().requires_grad_()
        o64 = oracle(b64, p64, q, 1e-6)
        gb64, gp64 = torch.autograd.grad(o64, (b64, p64), g.double())
        assert rel(o, o64) < 2e-6 and rel(gp, gp64) < 2e-6 and rel(gb, gb64) < 8e-3
        print("STATS", kern.FUSED_RESIDUAL_STATS)
        """
    )
    assert "STATS" in out


def test_supported_refuses_what_the_kernel_does_not_compute():
    _run(
        """
        b, p, q = torch.randn(1, 4, 2, 16), torch.randn(1, 4, 16), torch.randn(16)
        assert kern.fused_residual_supported(b, p, q)
        assert not kern.fused_residual_supported(b, p, q.clone().requires_grad_())   # trainable query
        with torch.no_grad():
            assert kern.fused_residual_supported(b, p, q.clone().requires_grad_())   # no grad: nothing to miss
        assert not kern.fused_residual_supported(torch.randn(1, 4, 40, 16), p, q)   # more blocks than the cap
        assert not kern.fused_residual_supported(b, torch.randn(1, 5, 16), q)       # leading dims differ
        assert not kern.fused_residual_supported(b.double(), p, q)
        class Sub(torch.Tensor):
            pass
        assert not kern.fused_residual_supported(b.as_subclass(Sub), p, q)          # DTensor-like subclasses
        os.environ["UNSLOTH_INKLING2_FUSED_RESIDUAL"] = "0"
        assert not kern.fused_residual_supported(b, p, q)
        os.environ["TRITON_INTERPRET"] = "0"
        os.environ.pop("UNSLOTH_INKLING2_FUSED_RESIDUAL")
        assert not kern.fused_residual_supported(b, p, q)                           # plain CPU tensors
        """
    )


_FAKE_MODULES = """
import torch.nn as nn

class FakeUnweightedRMSNorm(nn.Module):
    def __init__(self, eps = 1e-6):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        return (x * torch.rsqrt(x.square().mean(-1, keepdim = True) + self.variance_epsilon)).to(dt)

FakeUnweightedRMSNorm.forward.__module__ = "transformers.models.fake"

def eager(q, s, scaling):
    w = torch.softmax(torch.matmul(q, s.transpose(-1, -2)) * scaling, -1, dtype = torch.float32)
    return torch.matmul(w, s)

class Cfg:
    _attn_implementation = "eager"

class FakeLoopBlockAttentionResidual(nn.Module):
    def __init__(self, h, nq):
        super().__init__()
        self.query = nn.Parameter(torch.randn(nq, h) if nq > 1 else torch.randn(h), requires_grad = False)
        self.norm = FakeUnweightedRMSNorm()
        self.config = Cfg()
        self.calls = 0

    def forward(self, block_states, partial_block_states):
        self.calls += 1
        s = self.norm(torch.cat([block_states, partial_block_states.unsqueeze(-2)], -2).float())
        h = s.shape[-1]
        q = self.query.float().view(-1, h).expand(*s.shape[:-2], -1, -1)
        return eager(q, s, h ** -0.5).unbind(-2)

class FakeLoopMessageAttentionResidual(nn.Module):
    def __init__(self, h, loops):
        super().__init__()
        self.query = nn.Parameter(torch.randn(loops, 4, h), requires_grad = False)
        self.norm = FakeUnweightedRMSNorm()
        self.config = Cfg()

    def forward(self, block_states, partial_block_states, loop_layer_idx):
        s = self.norm(torch.cat([block_states, partial_block_states.unsqueeze(-2)], -2).float())
        h = s.shape[-1]
        q = self.query[loop_layer_idx].float().expand(*s.shape[:-2], -1, -1)
        return eager(q, s, h ** -0.5)

class Text(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.inputs = nn.ModuleList([FakeLoopBlockAttentionResidual(h, nq) for nq in (1, 3)])
        self.message_input = FakeLoopMessageAttentionResidual(h, 2)
        self.gradient_checkpointing = True
"""


def test_routing_engages_on_stock_modules_and_matches_the_stock_forward():
    out = _run(
        _FAKE_MODULES
        + textwrap.dedent(
            """
        torch.manual_seed(0)
        h = 48
        ref = Text(h)
        model = Text(h)
        model.load_state_dict(ref.state_dict())
        stock_block = type(ref.inputs[0]).forward
        stock_message = type(ref.message_input).forward
        # reference outputs with the stock forwards (before the class patch)
        b = torch.randn(2, 5, 4, h).bfloat16()
        p = torch.randn(2, 5, h)
        bs, ps = b.clone().requires_grad_(), p.clone().requires_grad_()
        want = [torch.stack(m(bs, ps), -2) for m in ref.inputs] + [ref.message_input(bs, ps, 1)]
        want_g = torch.autograd.grad(sum((w * (i + 1)).sum() for i, w in enumerate(want)), (bs, ps))

        assert ink2.fuse_inkling2_block_residuals(model) == 1
        assert ink2.fuse_inkling2_block_residuals(model) == 0        # idempotent
        assert ink2.checkpoint_inkling2_message_inputs(model) == 1
        model.train()
        before = dict(kern.FUSED_RESIDUAL_STATS)
        bh, ph = b.clone().requires_grad_(), p.clone().requires_grad_()
        got = [torch.stack(m(bh, ph), -2) for m in model.inputs] + [model.message_input(bh, ph, 1)]
        got_g = torch.autograd.grad(sum((w * (i + 1)).sum() for i, w in enumerate(got)), (bh, ph))
        assert kern.FUSED_RESIDUAL_STATS["forward"] - before["forward"] == 3, kern.FUSED_RESIDUAL_STATS
        assert kern.FUSED_RESIDUAL_STATS["backward"] - before["backward"] == 3, kern.FUSED_RESIDUAL_STATS
        assert all(m.calls == 0 for m in model.inputs)              # the stock body never ran
        for w, g in zip(want, got):
            assert w.shape == g.shape and rel(g, w) < 2e-6, rel(g, w)
        assert rel(got_g[1], want_g[1]) < 2e-6 and rel(got_g[0].float(), want_g[0].float()) < 8e-3

        # Falls back to the stock body: trainable query, hooked norm, other attention, keyword call, env off.
        def stock_calls(fn):
            m = model.inputs[0]
            m.calls = 0
            n = kern.FUSED_RESIDUAL_STATS["forward"]
            out = fn(m)
            assert kern.FUSED_RESIDUAL_STATS["forward"] == n and m.calls == 1
            return out
        m = model.inputs[0]
        m.query.requires_grad_(True)
        stock_calls(lambda m: m(bh, ph))
        m.query.requires_grad_(False)
        handle = m.norm.register_forward_hook(lambda *a: None)
        stock_calls(lambda m: m(bh, ph))
        handle.remove()
        m.config._attn_implementation = "flash_attention_2"
        stock_calls(lambda m: m(bh, ph))
        m.config._attn_implementation = "eager"
        stock_calls(lambda m: m(block_states = bh, partial_block_states = ph))
        os.environ["UNSLOTH_INKLING2_FUSED_RESIDUAL"] = "0"
        stock_calls(lambda m: m(bh, ph))
        os.environ.pop("UNSLOTH_INKLING2_FUSED_RESIDUAL")
        n = kern.FUSED_RESIDUAL_STATS["forward"]
        m(bh, ph)
        assert kern.FUSED_RESIDUAL_STATS["forward"] == n + 1
        print("OK")
        """
        )
    )
    assert "OK" in out


def test_real_inkling2_loop_residuals_route_through_the_kernel():
    """The installed transformers' Inkling 2 Loop residuals (5.24+), when present: patched forward == stock."""
    out = _run(
        """
        try:
            from transformers.models.inkling2_loop import modeling_inkling2_loop as M
        except Exception:
            print("SKIP no inkling2_loop"); raise SystemExit(0)
        from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
        cfg = Inkling2LoopTextConfig(hidden_size = 64, num_hidden_layers = 12, num_attention_heads = 4,
                                     num_key_value_heads = 2, head_dim = 16, vocab_size = 128)
        cfg._attn_implementation = "eager"
        torch.manual_seed(0)
        for nq in (1, 3):
            mod = M.Inkling2LoopBlockAttentionResidual(cfg, num_queries = nq)
            with torch.no_grad():
                mod.query.normal_()
            mod.query.requires_grad_(False)
            b, p = torch.randn(1, 6, 5, 64).bfloat16().requires_grad_(), torch.randn(1, 6, 64).requires_grad_()
            want = torch.stack(mod(b, p), -2)
            wg = torch.autograd.grad(want.sum(), (b, p))
            original = type(mod).forward
            try:
                assert ink2.fuse_inkling2_block_residuals(mod) == 1
                n = kern.FUSED_RESIDUAL_STATS["forward"]
                got = torch.stack(mod(b, p), -2)
                gg = torch.autograd.grad(got.sum(), (b, p))
                assert kern.FUSED_RESIDUAL_STATS["forward"] == n + 1
            finally:
                type(mod).forward = original
            assert rel(got, want) < 2e-6 and rel(gg[1], wg[1]) < 2e-6 and rel(gg[0].float(), wg[0].float()) < 8e-3
        print("OK real")
        """
    )
    if "SKIP no inkling2_loop" in out:
        pytest.skip("transformers without Inkling 2 Loop")
    assert "OK real" in out


def test_patched_forward_traces_under_torch_compile():
    """Under torch.compile the patched forwards trace the stock body: fullgraph holds, values match, no kernel call."""
    out = _run(
        _FAKE_MODULES
        + textwrap.dedent(
            """
        torch.manual_seed(0)
        model = Text(48)
        ink2._NORM_PROBED.clear()
        assert ink2.fuse_inkling2_block_residuals(model) == 1
        assert ink2.checkpoint_inkling2_message_inputs(model) == 1
        b, p = torch.randn(2, 5, 4, 48), torch.randn(2, 5, 48)
        m = model.inputs[1]
        want = torch.stack(type(m).forward._unsloth_original(m, b, p), -2)
        n = kern.FUSED_RESIDUAL_STATS["forward"]
        got = torch.stack(torch.compile(m, fullgraph = True, backend = "eager")(b, p), -2)
        msg = torch.compile(lambda b, p: model.message_input(b, p, 1), fullgraph = True, backend = "eager")(b, p)
        assert kern.FUSED_RESIDUAL_STATS["forward"] == n
        assert torch.allclose(got, want) and msg.shape == (2, 5, 4, 48)
        print("OK")
        """
        )
    )
    assert "OK" in out
