# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""optim = "adamw_4bit_unsloth": embeddings / lm_head keep 8-bit blockwise state by default
(unsloth/optimizers/adamw_4bit.py, embedding_bits)."""

import copy

import pytest
import torch
from real_accelerator import has_real_cuda

from unsloth.optimizers import adamw_4bit as A

D = torch.float64


def _oracle(
    p0,
    grads,
    lr = 1e-3,
    b1 = 0.9,
    b2 = 0.999,
    eps = 1e-8,
    wd = 0.01,
):
    """float64 AdamW, decoupled decay before the step."""
    p = p0.to(D).clone()
    m, v = torch.zeros_like(p), torch.zeros_like(p)
    for t, g in enumerate(grads, 1):
        g = g.to(D)
        p.mul_(1 - lr * wd)
        m.mul_(b1).add_(g, alpha = 1 - b1)
        v.mul_(b2).addcmul_(g, g, value = 1 - b2)
        p.add_(-(lr / (1 - b1**t)) * m / ((v / (1 - b2**t)).sqrt() + eps))
    return p


def _make(p, embedding_numels, **kwargs):
    A.AdamW4bitFromTrainer._embedding_numels = embedding_numels
    try:
        return A.AdamW4bitFromTrainer(
            [{"params": list(p) if isinstance(p, (list, tuple)) else [p], "weight_decay": 0.01}],
            lr = 1e-3,
            **kwargs,
        )
    finally:
        A.AdamW4bitFromTrainer._embedding_numels = ()


def _update_err(p, ref, p0):
    return ((p.detach().to(D) - ref).norm() / (ref - p0.to(D)).norm()).item()


def test_dynamic_maps_match_bitsandbytes():
    from unsloth.bnb_shim.bitsandbytes._quantize import create_dynamic_map
    assert torch.equal(A._dynamic_map(True), create_dynamic_map(signed = True))
    assert torch.equal(A._dynamic_map(False), create_dynamic_map(signed = False))


@pytest.mark.parametrize(
    "kwargs, env, bits",
    [
        ({}, None, 8),
        ({}, "4", 4),
        ({}, "32", 32),
        ({"embedding_bits": 4}, None, 4),
        ({"embedding_bits": 32}, "4", 32),
        ({"embedding_32bit": True}, None, 32),
        ({"embedding_32bit": True, "embedding_bits": 8}, None, 32),
    ],
)
def test_embedding_bits_routing(monkeypatch, kwargs, env, bits):
    if env is None:
        monkeypatch.delenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", env)
    emb = torch.nn.Parameter(torch.randn(100, 128))
    lin = torch.nn.Parameter(torch.randn(64, 128))
    opt = _make([emb, lin], (emb.numel(),), **kwargs)
    assert opt.embedding_bits == bits
    emb.grad, lin.grad = torch.randn_like(emb), torch.randn_like(lin)
    opt.step()
    if bits == 4:
        assert len(opt.param_groups) == 1 and "m_codes" in opt.state[emb]
    else:
        assert opt.param_groups[1]["optim_bits"] == bits and opt.param_groups[1]["params"][0] is emb
        assert ("state1" if bits == 8 else "exp_avg") in opt.state[emb]
    assert "m_codes" in opt.state[lin]


def test_embedding_bits_rejects_bad_values(monkeypatch):
    with pytest.raises(ValueError, match = "4, 8 or 32"):
        A._parse_optim_args("unsloth_adamw_4bit=1,embedding_bits=16")
    assert A._parse_optim_args("unsloth_adamw_4bit=1,embedding_bits=8")["embedding_bits"] == 8
    monkeypatch.setenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", "2")
    with pytest.raises(ValueError, match = "4, 8 or 32"):
        A.default_embedding_bits()


def test_8bit_state_layout_and_size():
    emb = torch.nn.Parameter(torch.randn(1001, 129))  # 129129: last 256 block partial
    opt = _make(emb, (emb.numel(),))
    emb.grad = torch.randn_like(emb)
    opt.step()
    st = opt.state[emb]
    assert st["state1"].dtype == st["state2"].dtype == torch.uint8
    assert st["state1"].shape == emb.shape and st["absmax1"].numel() == -(emb.numel() // -256)
    n = emb.numel()
    assert opt.state_bytes() == 2 * n + 2 * 4 * (-(n // -256)) + 2 * 256 * 4


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_8bit_torch_path_tracks_fp64_adamw(dtype):
    torch.manual_seed(0)
    shape = (1001, 129)
    p0 = torch.randn(shape) * 0.05
    grads = [torch.randn(shape) * (0.01 if k % 3 else 0.1) for k in range(30)]
    ref = _oracle(p0, grads)
    p = torch.nn.Parameter(p0.to(dtype).clone())
    opt = _make(p, (p.numel(),))
    opt._use_triton = False
    for g in grads:
        p.grad = g.to(dtype)
        opt.step()
    assert opt.kernel_8bit_calls == 0
    # 8-bit moments: ~2% of the update; bf16 weights add their own rounding (stochastic, unbiased)
    assert _update_err(p, ref, p0) < (0.03 if dtype is torch.float32 else 0.15)


def test_8bit_skips_non_finite_gradients():
    p = torch.nn.Parameter(torch.randn(64, 256))
    opt = _make(p, (p.numel(),))
    opt._use_triton = False
    g = torch.randn_like(p)
    g[3, 7] = float("nan")
    before = p.detach().clone()
    p.grad = g
    opt.step()
    assert torch.isfinite(p).all() and p[3, 7] == before[3, 7]


def test_8bit_state_dict_round_trip_is_bitwise():
    torch.manual_seed(1)
    p = torch.nn.Parameter(torch.randn(300, 256))
    opt = _make(p, (p.numel(),))
    opt._use_triton = False
    for _ in range(3):
        p.grad = torch.randn_like(p)
        opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    opt2 = _make(q, (q.numel(),))
    opt2._use_triton = False
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))  # as a checkpoint: no tensor shared
    assert sorted(opt2.state[q]) == sorted(opt.state[p])
    g = torch.randn_like(p)
    p.grad, q.grad = g.clone(), g.clone()
    opt.step()
    opt2.step()
    assert torch.equal(p, q)


def test_portable_resume_reads_8bit_embedding_state():
    from unsloth.models.portable_resume import _normalize_entry

    p = torch.nn.Parameter(torch.randn(64, 256))
    opt = _make(p, (p.numel(),))
    opt._use_triton = False
    p.grad = torch.randn_like(p)
    opt.step()
    st = opt.state[p]
    out = _normalize_entry({k: v.clone() for k, v in st.items()})
    assert out is not None and out["exp_avg"].dtype == torch.float32
    m = A._dequantize_8bit(st["state1"], st["absmax1"], st["qmap1"])
    torch.testing.assert_close(out["exp_avg"].reshape(-1), m.reshape(-1))


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_8bit_triton_matches_torch_path_and_oracle(dtype):
    torch.manual_seed(0)
    shape = (1001, 129)
    p0 = torch.randn(shape, device = "cuda") * 0.05
    grads = [torch.randn(shape, device = "cuda") * (0.01 if k % 3 else 0.1) for k in range(10)]
    ref = _oracle(p0, grads)
    out = {}
    for triton in (True, False):
        p = torch.nn.Parameter(p0.to(dtype).clone())
        opt = _make(p, (p.numel(),))
        opt._use_triton = triton
        for g in grads:
            p.grad = g.to(dtype)
            opt.step()
        assert opt.kernel_8bit_calls == (len(grads) if triton else 0)
        out[triton] = p.detach().clone()
    tol = 0.03 if dtype is torch.float32 else 0.15
    assert _update_err(out[True], ref, p0) < tol
    assert _update_err(out[False], ref, p0) < tol


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
def test_8bit_triton_resume_continues_bitwise():
    torch.manual_seed(2)
    p = torch.nn.Parameter(torch.randn(512, 256, device = "cuda"))
    opt = _make(p, (p.numel(),))
    for _ in range(4):
        p.grad = torch.randn_like(p)
        opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    opt2 = _make(q, (q.numel(),))
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))  # as a checkpoint: no tensor shared
    g = torch.randn_like(p)
    p.grad, q.grad = g.clone(), g.clone()
    opt.step()
    opt2.step()
    assert opt2.kernel_8bit_calls == 1 and torch.equal(p, q)


def test_resume_checkpoint_saved_with_4bit_embedding_state():
    """A checkpoint from before the split (embedding_bits=4, Trainer groups) loads into the default layout."""

    def build(bits):
        torch.manual_seed(0)
        emb = torch.nn.Parameter(torch.randn(64, 128))
        w = torch.nn.Parameter(torch.randn(128, 128))
        b = torch.nn.Parameter(torch.randn(128))
        A.AdamW4bitFromTrainer._embedding_numels = (emb.numel(),)
        try:
            opt = A.AdamW4bitFromTrainer(
                [{"params": [emb, w], "weight_decay": 0.01}, {"params": [b], "weight_decay": 0.0}],
                lr = 1e-3,
                embedding_bits = bits,
            )
        finally:
            A.AdamW4bitFromTrainer._embedding_numels = ()
        return opt, (emb, w, b)

    old, ps = build(4)
    for p in ps:
        p.grad = torch.randn_like(p)
    old.step()
    m_old, _ = A._dequantize_4bit(old.state[ps[0]], ps[0].numel(), old._table, 1e-8)

    new, qs = build(8)
    new.load_state_dict(copy.deepcopy(old.state_dict()))
    assert [
        (len(g["params"]), g.get("optim_bits"), g["weight_decay"]) for g in new.param_groups
    ] == [
        (1, None, 0.01),
        (1, None, 0.0),
        (1, 8, 0.01),
    ]
    st = new.state[qs[0]]
    assert "state1" in st and float(st["step"]) == 1
    m_new = A._dequantize_8bit(st["state1"], st["absmax1"], st["qmap1"].float())
    assert ((m_new - m_old).norm() / m_old.norm()).item() < 0.02
    assert torch.equal(new.state[qs[1]]["m_codes"], old.state[ps[1]]["m_codes"])
    for p in qs:
        p.grad = torch.randn_like(p)
    new.step()
    assert all(float(new.state[p]["step"]) == 2 for p in qs)
