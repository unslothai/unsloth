# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Unsloth's host AdamW for bfloat16 weights whose moments are not float32 (cpu_adamw_lowmem.py): 8-bit blockwise
or stochastically rounded bfloat16 moments that decay as float32 ones do (round to nearest froze them)."""

import importlib.util
import pathlib

import pytest
import torch

PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "optimizers" / "cpu_adamw_lowmem.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("_test_cpu_adamw_lowmem", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _moments(L, fmt, n):
    if fmt == "q8":
        return L.q8_state(n), L.q8_state(n)
    return torch.zeros(n, dtype = torch.bfloat16), torch.zeros(n, dtype = torch.bfloat16)


def _values(L, moment, signed):
    return L.q8_dequantize(*moment, signed) if isinstance(moment, tuple) else moment.float()


@pytest.mark.parametrize("signed", [True, False])
def test_q8_round_trip(signed):
    L = _load()
    g = torch.Generator().manual_seed(0)
    n = 4 * L.BLOCK + 77
    x = torch.randn(n, generator = g) * torch.logspace(-6, 0, n)[torch.randperm(n, generator = g)]
    x = x if signed else x.abs()
    x[:5] = 0
    codes, absmax = L.q8_state(n)
    L.q8_quantize(x, codes, absmax, signed)
    y = L.q8_dequantize(codes, absmax, signed)
    blocks = torch.nn.functional.pad(x, (0, -n % L.BLOCK)).view(-1, L.BLOCK).abs().amax(1)
    assert torch.equal(absmax, blocks)
    per = blocks.repeat_interleave(L.BLOCK)[:n]
    assert bool(((y - x).abs() <= 0.01 * per).all())
    assert bool((y[:5] == 0).all()) and bool(
        (torch.sign(y) == torch.sign(x))[x.abs() > 1e-3 * per].all()
    )


@pytest.mark.parametrize("fmt", ["q8", "bf16"])
def test_variance_decays_like_float32(monkeypatch, fmt):
    L = _load()
    monkeypatch.setattr(torch, "randint", None)  # noise is a counter hash, not torch's RNG
    n, steps = 3 * L.BLOCK + 11, 300
    w = (torch.randn(n, generator = torch.Generator().manual_seed(0)) * 0.05).to(torch.bfloat16)
    m, v = _moments(L, fmt, n)
    if fmt == "q8":
        v[1].fill_(1.0)
        v[0].fill_(255)  # code 255 of the unsigned map is 1.0
    else:
        v.fill_(1.0)
    step = torch.zeros(())
    for _ in range(steps):
        L.adamw_lowmem_step_(
            w,
            torch.zeros(n, dtype = torch.bfloat16),
            m,
            v,
            step,
            0,
            1e-6,
            0.9,
            0.999,
            1e-8,
            0.0,
            3407,
        )
    assert int(step.item()) == steps
    assert abs(_values(L, v, False).mean().item() - 0.999**steps) < 2e-3


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_q8_first_moment_reaches_both_endpoints(sign):
    """A constant gradient holds its block's absmax: the stored first moment reaches it whatever its sign (without
    a -1 code, a negative one shrank to -0.934)."""
    L = _load()
    n = L.BLOCK
    w = torch.zeros(n, dtype = torch.bfloat16)
    m, v = L.q8_state(n), L.q8_state(n)
    g = torch.full((n,), sign, dtype = torch.bfloat16)
    step = torch.zeros(())
    for _ in range(200):
        L.adamw_lowmem_step_(w, g, m, v, step, 0, 1e-6, 0.9, 0.999, 1e-8, 0.0, 3407)
    assert abs(L.q8_dequantize(*m, True).mean().item() - sign) < 1e-3


def test_q8_small_variance_is_never_zeroed():
    """Gradients 1 and 1e-4 in one block: the small variance (1e-8 of the absmax) is under the smallest code. Stored
    as 0 it left the momentum over eps alone, and a zero-gradient step moved the weight by 7.4 (float32: 6.7e-4)."""
    L = _load()
    n = L.BLOCK
    g = torch.full((n,), 1e-4)
    g[0] = 1.0
    w = torch.zeros(n, dtype = torch.bfloat16)
    m, v = L.q8_state(n), L.q8_state(n)
    step = torch.zeros(())
    for grad in (g, torch.zeros(n)):
        before = w.float()
        L.adamw_lowmem_step_(
            w, grad.to(torch.bfloat16), m, v, step, 0, 1e-3, 0.9, 0.999, 1e-8, 0.0, 3407
        )
    assert int((v[0][1:] == 0).sum()) == 0
    assert (w.float() - before)[1:].abs().max().item() < 1e-3


def test_quiet_q8_elements_decay_beside_an_active_one():
    """One element per block keeps the absmax at 1.0: the others' 0.1% decay per step is under half a code step,
    so nearest codes froze them (0.497 after 300 steps); bracketing codes chosen stochastically decay them."""
    L = _load()
    n, steps = 4 * L.BLOCK, 300
    w = torch.zeros(n, dtype = torch.bfloat16)
    m, v = L.q8_state(n), L.q8_state(n)
    active = torch.zeros(n, dtype = torch.bool)
    active[:: L.BLOCK] = True
    L.q8_quantize(torch.where(active, 1.0, 0.5), v[0], v[1], False)
    g = active.to(torch.bfloat16)
    step = torch.zeros(())
    for _ in range(steps):
        L.adamw_lowmem_step_(w, g, m, v, step, 0, 1e-6, 0.9, 0.999, 1e-8, 0.0, 3407)
    quiet = L.q8_dequantize(*v, False)[~active].mean().item()
    assert abs(quiet - 0.5 * 0.999**steps) < 5e-3, quiet


@pytest.mark.parametrize("fmt", ["q8", "bf16"])
def test_tracks_float32_adamw(fmt):
    L = _load()
    n = 5 * L.BLOCK + 3
    g = torch.Generator().manual_seed(1)
    w0 = (torch.randn(n, generator = g) * 0.05).to(torch.bfloat16)
    w, (m, v), step = w0.clone(), _moments(L, fmt, n), torch.zeros(())
    q = torch.nn.Parameter(w0.float())
    ref = torch.optim.AdamW([q], lr = 1e-3, weight_decay = 0.01)
    for i in range(60):
        grad = (torch.randn(n, generator = g) * (1.0 if i == 0 else 1e-2)).to(torch.bfloat16)
        L.adamw_lowmem_step_(
            w, grad * 2, m, v, step, 7, 1e-3, 0.9, 0.999, 1e-8, 0.01, 3407, grad_scale = 2.0
        )
        q.grad = grad.float()
        ref.step()
    moved = (q.detach() - w0.float()).abs().mean().item()
    drift = (w.float() - q.detach()).abs().mean().item()
    # bfloat16 weights alone (float32 moments, round to nearest) drift about 0.14 * moved here.
    assert drift < 0.15 * moved, (drift, moved)
    v_ref = ref.state[q]["exp_avg_sq"]
    assert torch.allclose(_values(L, v, False).mean(), v_ref.mean(), rtol = 0.05)
    # The same call again draws the same noise (resumes and replicas round alike).
    w2, (m2, v2), step2 = w0.clone(), _moments(L, fmt, n), torch.zeros(())
    g = torch.Generator().manual_seed(1)
    torch.randn(n, generator = g)
    for i in range(60):
        grad = (torch.randn(n, generator = g) * (1.0 if i == 0 else 1e-2)).to(torch.bfloat16)
        L.adamw_lowmem_step_(
            w2, grad * 2, m2, v2, step2, 7, 1e-3, 0.9, 0.999, 1e-8, 0.01, 3407, grad_scale = 2.0
        )
    assert torch.equal(w.view(torch.int16), w2.view(torch.int16))


@pytest.mark.parametrize("fmt", ["q8", "bf16"])
def test_compiled_tiles_match_eager(monkeypatch, fmt):
    """Full tiles run through torch.compile; the tail and hosts without a compiler run the same code eagerly."""
    L = _load()
    monkeypatch.setattr(L, "_TILE", 4 * L.BLOCK)
    n = 3 * L._TILE + 300
    g = torch.Generator().manual_seed(2)
    w0 = (torch.randn(n, generator = g) * 0.05).to(torch.bfloat16)
    grads = [(torch.randn(n, generator = g) * 1e-2).to(torch.bfloat16) for _ in range(3)]

    def run(compile_on):
        monkeypatch.setenv("UNSLOTH_CPU_LOWMEM_COMPILE", compile_on)
        w, (m, v), step = w0.clone(), _moments(L, fmt, n), torch.zeros(())
        for grad in grads:
            L.adamw_lowmem_step_(w, grad, m, v, step, 3, 1e-3, 0.9, 0.999, 1e-8, 0.01, 3407)
        return w, m, v

    eager, compiled = run("0"), run("1")
    fn = L._tile_q8 if fmt == "q8" else L._tile_bf16
    if L._COMPILED.get(fn) is None:
        pytest.skip("torch.compile cannot build CPU kernels here (the eager tiles ran)")
    assert torch.equal(eager[0].view(torch.int16), compiled[0].view(torch.int16))
    for a, b in zip(eager[1:], compiled[1:]):
        if fmt == "q8":
            assert torch.equal(a[0], b[0])
            assert torch.allclose(
                a[1], b[1], rtol = 1e-6, atol = 0
            )  # absmax: float32 sums may differ by an ulp
        else:  # float32 lerp may differ by an ulp, which can flip a stochastic rounding
            diff = (a.float() - b.float()).abs()
            assert (diff > 0).float().mean().item() < 0.01
            assert bool(
                (diff <= torch.maximum(a.float().abs(), b.float().abs()) * 2**-7 + 1e-9).all()
            )


@pytest.mark.parametrize("signed", [True, False])
def test_nearest_code_table_matches_bucketize(signed):
    """The 2**-8 bucket table gives torch.bucketize's code for every value, ties at the midpoints included."""
    L = _load()
    _, mid = L._map(signed)
    g = torch.Generator().manual_seed(0)
    low = -1.0 if signed else 0.0
    sign = (torch.randint(0, 2, (100_000,), generator = g) * 2 - 1) if signed else 1
    x = torch.cat(
        [
            torch.rand(500_000, generator = g) * (1.0 - low) + low,
            torch.logspace(-12, 0, 100_000) * sign,
            mid,
            torch.nextafter(mid, torch.full_like(mid, 2.0)),
            torch.nextafter(mid, torch.full_like(mid, -2.0)),
            torch.tensor([0.0, -0.0, 1.0] + ([-1.0] if signed else [])),
        ]
    ).clamp(low, 1.0)
    assert torch.equal(L._nearest_code(x, signed), torch.bucketize(x, mid))
