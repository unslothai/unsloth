# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muon's one-pass weight update (UNSLOTH_MUON_FUSED_APPLY): bit-identical to the foreach multiply then add it replaces
(bfloat16 / float16 / float32 weights, transposed and sliced updates, with and without weight decay), whole steps
bit-identical to the kill switch, version counters bumped, dispatch gates; and the Gram-space output rescale in one
pass equal to the cast-then-multiply it replaces."""

import importlib.util
import os
import sys

import pytest
import torch
from real_accelerator import has_real_cuda

_OPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "optimizers"
)
gpu = pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")


def _load():
    name = "_test_muon_fused_apply_muon"
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, "muon.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


M = _load()


def _same_bits(a, b):
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8)) if a.dtype == b.dtype else False


def _eager(targets, outs, decay, alpha):
    if decay is not None:
        torch._foreach_mul_(
            targets, torch.tensor(decay, dtype = torch.float32, device = targets[0].device)
        )
    torch._foreach_add_(targets, outs, alpha = alpha)


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("decay", [None, 1 - 2e-4 * 0.1, 0.75])
def test_apply_bit_identical_to_foreach(dtype, decay):
    kernel = M._apply_kernel()
    assert kernel is not None, M._FUSED_APPLY_BROKEN
    g = torch.Generator(device = "cpu").manual_seed(0)
    dev = "cuda"
    shapes = [(1024, 768), (768, 1024), (4, 640, 384), (333, 517)]
    targets = [(torch.randn(s, generator = g) * 0.02).to(dev, dtype) for s in shapes]
    outs = [
        (torch.randn(s[::-1] if len(s) == 2 else (s[0], s[2], s[1]), generator = g))
        .to(dev, torch.bfloat16)
        .mT
        if k % 2
        else (torch.randn(s, generator = g)).to(dev, torch.bfloat16)
        for k, s in enumerate(shapes)
    ]
    # a slice of an expert stack, as the chunked layout hands it over
    stack = (torch.randn(8, 256, 512, generator = g) * 0.02).to(dev, dtype)
    targets.append(stack[2:5])
    outs.append(torch.randn(3, 256, 512, generator = g).to(dev, torch.bfloat16))
    for alpha in (-0.2 * 2e-4 * 32.0, -1e-3, 3.0):
        ref = [t.clone() for t in targets]
        _eager(ref, outs, decay, alpha)
        got = [t.clone() for t in targets]
        for t, o in zip(got, outs):
            kernel.apply_(t, o, decay, alpha)
        for r, t in zip(ref, got):
            assert _same_bits(r, t), (dtype, decay, alpha, (r.float() - t.float()).abs().max())


@gpu
@pytest.mark.parametrize("mom", [False, True])
def test_step_bit_identical_to_kill_switch(monkeypatch, mom):
    def run(env):
        monkeypatch.setenv("UNSLOTH_MUON_FUSED_APPLY", env)
        g = torch.Generator(device = "cpu").manual_seed(1)
        shapes = [(1024, 512), (512, 1024), (768, 768), (64, 32)] * 2
        ps = [
            torch.nn.Parameter((torch.randn(s, generator = g) * 0.02).to("cuda", torch.bfloat16))
            for s in shapes
        ]
        opt = M.UnslothMuon([{"params": ps, "use_muon": True}], lr = 1e-3, momentum_8bit = mom)
        before = M._FUSED_APPLY_CALLS["triton"]
        versions = [p._version for p in ps]
        for step in range(3):
            gg = torch.Generator(device = "cpu").manual_seed(10 + step)
            for p in ps:
                p.grad = torch.randn(p.shape, generator = gg).to("cuda", torch.bfloat16)
            opt.step()
        assert all(p._version > v for p, v in zip(ps, versions))
        return [p.detach().clone() for p in ps], M._FUSED_APPLY_CALLS["triton"] - before

    fused, calls = run("1")
    plain, none = run("0")
    assert calls > 0 and none == 0
    assert all(_same_bits(a, b) for a, b in zip(fused, plain))


def test_gates(monkeypatch):
    cpu = [torch.zeros(1024, 1024)]
    assert not M._fused_apply_ok(torch.device("cpu"), cpu)
    if not torch.cuda.is_available():
        return
    big = [torch.zeros(1024, 1024, device = "cuda")]
    small = [torch.zeros(64, 64, device = "cuda")]
    monkeypatch.setenv("UNSLOTH_MUON_FUSED_APPLY", "1")
    assert not M._fused_apply_ok(big[0].device, big + small)
    monkeypatch.setenv("UNSLOTH_MUON_FUSED_APPLY", "0")
    assert not M._fused_apply_ok(big[0].device, big)


def _half_gram_module():
    pytest.importorskip("triton")
    name = "_test_muon_fused_apply_half_gram"
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, "muon_half_gram.py"))
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except RuntimeError as exc:
        if has_real_cuda() or not str(exc).startswith("0 active drivers"):
            raise
        pytest.skip(f"the Triton kernel module needs a GPU driver to import here: {exc!r}")
    return module


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gram_unscale_one_pass_is_bit_identical(device, dtype):
    """Covers outputs far below float16's normal range (2^-14): they must not round in float16."""
    if device == "cuda" and not has_real_cuda():
        pytest.skip("needs a CUDA GPU")
    H = _half_gram_module()
    g = torch.Generator(device = "cpu").manual_seed(0)
    Y = (torch.randn(6, 128, 512, generator = g) * 0.02 * H._GRAM_SCALE).half().to(device)
    Y[0, 0, :8] = torch.tensor(
        [6e-8, 1e-7, 3e-6, 6e-5, -6e-8, -1e-5, 65504.0, 0.0], dtype = torch.float16
    )
    for logs in ([0.0] * 6, [0.0, 3.0, 17.0, 40.0, 60.0, 90.0]):
        kappa = torch.exp2(torch.tensor(logs, device = device)).view(-1, 1, 1)
        old = Y.to(dtype).mul_((1.0 / H._GRAM_SCALE) / kappa)
        new = H._unscale(Y, kappa, dtype)
        # rows scaled into bfloat16 / float32 subnormals (kappa 2^90) may round once instead of twice
        exact = slice(None) if max(logs) < 64 else slice(0, 5)
        assert _same_bits(old[exact], new[exact]), (logs, (old.float() - new.float()).abs().max())
        assert torch.allclose(old.float(), new.float(), rtol = 2**-7, atol = 2.0**-133)
    # a 0-dim scale still multiplies in float32
    k0 = torch.tensor(1.0, device = device)
    assert _same_bits(Y.to(dtype).mul_((1.0 / H._GRAM_SCALE) / k0), H._unscale(Y, k0, dtype))


@gpu
def test_launch_failure_mid_step_finishes_on_foreach(monkeypatch):
    """A kernel that fails to compile or launch on its second weight: the first keeps its fused update, the rest take
    the foreach path, and the step equals the kill switch's bit for bit."""
    kernel = M._apply_kernel()
    assert kernel is not None, M._FUSED_APPLY_BROKEN

    def run(env, fail_after = None):
        monkeypatch.setenv("UNSLOTH_MUON_FUSED_APPLY", env)
        g = torch.Generator(device = "cpu").manual_seed(2)
        ps = [
            torch.nn.Parameter((torch.randn(s, generator = g) * 0.02).to("cuda", torch.bfloat16))
            for s in [(1024, 512)] * 3
        ]
        for p in ps:
            p.grad = torch.randn(p.shape, generator = g).to("cuda", torch.bfloat16)
        opt = M.UnslothMuon([{"params": ps, "use_muon": True}], lr = 1e-3)
        if fail_after is not None:
            real, calls = kernel.apply_, [0]

            def flaky(*args):
                calls[0] += 1
                if calls[0] > fail_after:
                    raise RuntimeError("simulated launch failure")
                return real(*args)

            monkeypatch.setattr(kernel, "apply_", flaky)
        opt.step()
        return [p.detach().clone() for p in ps]

    plain = run("0")
    broken = M._FUSED_APPLY_BROKEN[:]
    try:
        flaky = run("1", fail_after = 1)
        assert len(M._FUSED_APPLY_BROKEN) == len(broken) + 1
    finally:
        M._FUSED_APPLY_BROKEN[:] = broken
    assert all(_same_bits(a, b) for a, b in zip(plain, flaky))
