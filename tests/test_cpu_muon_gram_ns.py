# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU float32 Muon runs Newton-Schulz of rectangular matrices in Gram space; same iterate as the direct form."""

import pytest
import torch

import unsloth.optimizers.muon as muon

COEFFS = muon.DEFAULT_NS_COEFFICIENTS
STEPS = muon.DEFAULT_NS_STEPS
EPS = muon.DEFAULT_EPS


@pytest.fixture(autouse = True)
def _small_gram(monkeypatch, request):
    # The equivalence tests use small matrices; production keeps them on the direct form (_GRAM_MIN_ROWS).
    if not request.node.name.startswith("test_small_matrices_stay_direct"):
        monkeypatch.setattr(muon, "_GRAM_MIN_ROWS", 1, raising = False)


def _reference(G):
    a, b, c = COEFFS
    X = G.double()
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    X = X / torch.linalg.vector_norm(X, dim = (-2, -1), keepdim = True).clamp(min = EPS)
    for _ in range(STEPS):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if tall else X


def _rel(x, ref):
    return float((x.double() - ref).norm() / ref.norm())


def _count_gram(monkeypatch):
    calls = []
    real = muon._gram_newton_schulz

    def spy(*args, **kwargs):
        calls.append(args[0].shape)
        return real(*args, **kwargs)

    monkeypatch.setattr(muon, "_gram_newton_schulz", spy)
    return calls


@pytest.mark.parametrize("shape", [(96, 32), (32, 96), (64, 128), (48, 72)])
def test_gram_2d_matches_direct(shape, monkeypatch):
    G = torch.randn(*shape, generator = torch.Generator().manual_seed(0))
    calls = _count_gram(monkeypatch)
    out = muon.zeropower_via_newtonschulz(G, COEFFS, STEPS, EPS, torch.float32)
    assert len(calls) == 1 and tuple(calls[0]) == (min(shape), max(shape))
    assert out.shape == G.shape and out.dtype == torch.float32
    monkeypatch.setenv("UNSLOTH_CPU_MUON_GRAM_NS", "0")
    direct = muon.zeropower_via_newtonschulz(G, COEFFS, STEPS, EPS, torch.float32)
    assert len(calls) == 1
    ref = _reference(G)
    assert _rel(out, ref) < 1e-4
    assert _rel(direct, ref) < 1e-5
    # Unchanged input (the direct path clones before normalizing).
    assert torch.equal(G, torch.randn(*shape, generator = torch.Generator().manual_seed(0)))


def test_gram_stack_matches_direct(monkeypatch):
    G = torch.randn(3, 40, 100, generator = torch.Generator().manual_seed(1))
    calls = _count_gram(monkeypatch)
    out = muon.zeropower_via_newtonschulz(G, COEFFS, STEPS, EPS, torch.float32)
    assert len(calls) == 1 and tuple(calls[0]) == (3, 40, 100)
    assert _rel(out, _reference(G)) < 1e-4


def test_gram_skipped_for_square_bf16_and_kill_switch(monkeypatch):
    calls = _count_gram(monkeypatch)
    muon.zeropower_via_newtonschulz(torch.randn(64, 64), COEFFS, STEPS, EPS, torch.float32)
    muon.zeropower_via_newtonschulz(
        torch.randn(64, 80), COEFFS, STEPS, EPS, torch.float32
    )  # aspect < 1.5
    muon.zeropower_via_newtonschulz(torch.randn(64, 192), COEFFS, STEPS, EPS, torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_CPU_MUON_GRAM_NS", "0")
    muon.zeropower_via_newtonschulz(torch.randn(64, 192), COEFFS, STEPS, EPS, torch.float32)
    assert calls == []


def test_optimizer_step_uses_gram_on_cpu(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "0")
    torch.manual_seed(0)
    shapes = [(96, 32), (96, 32), (32, 32), (24, 80)]
    grads = [torch.randn(*s) for s in shapes]

    def run():
        params = [torch.nn.Parameter(torch.zeros(*s)) for s in shapes]
        opt = muon.UnslothMuon([{"params": params, "use_muon": True}], lr = 0.02, weight_decay = 0.0)
        for p, g in zip(params, grads):
            p.grad = g.clone()
        opt.step()
        return [p.detach().clone() for p in params]

    calls = _count_gram(monkeypatch)
    gram = run()
    assert len(calls) == 2  # the (96, 32) stack and (24, 80); the square one stays direct
    monkeypatch.setenv("UNSLOTH_CPU_MUON_GRAM_NS", "0")
    direct = run()
    for x, y in zip(gram, direct):
        assert torch.allclose(x, y, rtol = 1e-4, atol = 1e-6)


def test_cpu_ns_dtype_is_float32_unless_opted_in(monkeypatch):
    cpu = torch.device("cpu")
    monkeypatch.delenv("UNSLOTH_CPU_MUON_BF16_NS", raising = False)
    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: True, raising = False)
    assert muon._ns_dtype(cpu, None) == torch.float32  # AMX alone no longer switches to bfloat16
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "0")
    assert muon._ns_dtype(cpu, None) == torch.float32
    monkeypatch.setenv("UNSLOTH_CPU_MUON_BF16_NS", "1")
    assert muon._ns_dtype(cpu, None) == torch.bfloat16
    # An explicit ns_dtype always wins.
    assert muon._ns_dtype(cpu, torch.float32) == torch.float32


def _rank_one_step(shape, amp_dtype, batched):
    g = torch.Generator().manual_seed(32)
    grad = torch.randn(shape[0], 1, generator = g) @ torch.randn(1, shape[1], generator = g)
    param = torch.nn.Parameter(torch.ones_like(grad))
    opt = muon.UnslothMuon(
        [param], ns_dtype = torch.float32, lr = 0.01, batched = batched, weight_decay = 0.0
    )
    param.grad = grad.clone()
    if amp_dtype is None:
        opt.step()
    else:
        with torch.autocast("cpu", dtype = amp_dtype):
            opt.step()
    return (param.detach() - 1).norm().item()


@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batched", [False, True])
def test_cpu_autocast_keeps_float32_newton_schulz(amp_dtype, batched, monkeypatch):
    # Rank-one 64 x 96 under CPU autocast: the Gram recurrence ran in bfloat16 and the update norm hit 1154.
    calls = _count_gram(monkeypatch)
    monkeypatch.setenv("UNSLOTH_CPU_MUON_GRAM_NS", "0")
    direct = _rank_one_step((64, 96), None, batched)
    monkeypatch.delenv("UNSLOTH_CPU_MUON_GRAM_NS")
    amp = _rank_one_step((64, 96), amp_dtype, batched)
    assert len(calls) == 1
    assert 0.01 < direct < 0.05
    assert abs(amp - direct) < 1e-3 * direct


def test_small_matrices_stay_direct(monkeypatch):
    calls = _count_gram(monkeypatch)
    muon.zeropower_via_newtonschulz(torch.randn(48, 72), COEFFS, STEPS, EPS, torch.float32)
    muon.zeropower_via_newtonschulz(torch.randn(255, 1024), COEFFS, STEPS, EPS, torch.float32)
    assert calls == []
    muon.zeropower_via_newtonschulz(torch.randn(256, 512), COEFFS, STEPS, EPS, torch.float32)
    assert len(calls) == 1


def test_compiled_callers_take_the_direct_form(monkeypatch):
    calls = _count_gram(monkeypatch)
    monkeypatch.setattr(muon, "_compiling", lambda: True)
    muon.zeropower_via_newtonschulz(torch.randn(64, 192), COEFFS, STEPS, EPS, torch.float32)
    assert calls == []


@pytest.mark.parametrize("steps", [10, 15, 30])
def test_gram_stays_bounded_on_low_rank_with_many_steps(steps, monkeypatch):
    # Without restarts the Gram recurrence went inf / nan by step 10 on rank-deficient gradients.
    g = torch.Generator().manual_seed(0)
    G = torch.randn(64, 4, generator = g) @ torch.randn(4, 160, generator = g)
    calls = _count_gram(monkeypatch)
    out = muon.zeropower_via_newtonschulz(G, COEFFS, steps, EPS, torch.float32)
    assert len(calls) == 1
    assert torch.isfinite(out).all()
    assert float(torch.linalg.svdvals(out.double()).max()) < 1.5
