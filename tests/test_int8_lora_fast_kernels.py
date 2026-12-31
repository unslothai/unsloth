# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TMA forward and the un-rotation of the input gradient by butterflies against the kernels that they replace."""

import math

import pytest
import torch

from real_accelerator import has_real_cuda

IL = pytest.importorskip("unsloth.kernels.int8_lora")
if IL.triton is None:
    pytest.skip("needs Triton", allow_module_level = True)


def gpu(test):
    needs = pytest.mark.skipif(
        not has_real_cuda()
        or torch.version.hip is not None
        or torch.cuda.get_device_capability() < (8, 0),
        reason = "needs an NVIDIA GPU with int8 tensor cores",
    )
    return pytest.mark.gpu(needs(test))


@pytest.fixture
def every_card(monkeypatch):
    """The kernels are correct on every card with int8 tensor cores; the list of cards is about speed."""
    if IL._TRITON < IL._FAST_DGRAD_TRITON:
        pytest.skip("this Triton cannot build the fast input gradient")
    cap = tuple(torch.cuda.get_device_capability())
    monkeypatch.setattr(IL, "_FAST_KERNELS", True)
    monkeypatch.setattr(IL, "_FAST_DGRAD_CAPS", {cap})
    monkeypatch.setattr(IL, "_TMA_STATE", {})
    monkeypatch.setattr(IL, "_FAST_DGRAD_OFF", set())
    monkeypatch.setattr(IL, "_fast_dgrad_ok", lambda device: True)
    monkeypatch.setattr(IL, "_tma_tail", lambda tiles, device: False)
    IL.reset_int8_lora_stats()
    yield cap
    IL.reset_int8_lora_stats()


def _tma_card(cap):
    return cap in IL._TMA_CAPS and IL.TensorDescriptor is not None


def _fwd_tma_card(cap):
    return _tma_card(cap) and IL._TRITON >= IL._FWD_TMA_TRITON


def _codes(
    M,
    N,
    seed = 0,
):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    codes = torch.randint(-127, 128, (M, N), device = "cuda", generator = g, dtype = torch.int8)
    return codes, (torch.rand(M, device = "cuda", generator = g) + 0.5) * 1e-3


def _lora(
    M,
    R,
    C,
    dtype,
    transposed,
    seed = 3,
):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    la = torch.randn((M, R), device = "cuda", generator = g).to(dtype)
    lb = torch.randn((R, C), device = "cuda", generator = g).to(dtype)
    return la, lb.t().contiguous().t() if transposed else lb


def _both(monkeypatch, run):
    new = run()
    with monkeypatch.context() as m:
        m.setattr(IL, "_FAST_KERNELS", False)
        m.setattr(IL, "_fast_dgrad_ok", lambda device: False)
        old = run()
    return new, old


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "M, N, K, R, alpha",
    [
        (2048, 1024, 2560, 16, 2.0),
        (2177, 1152, 1024, 1, -0.5),  # partial last row tile
        (2050, 776, 768, 48, 1.0),  # partial last row and column tile
        (1030, 1000, 512, 64, 3.0),
    ],
)
@pytest.mark.parametrize("transposed", [True, False])
def test_forward_keeps_its_bits(monkeypatch, every_card, dtype, M, N, K, R, alpha, transposed):
    xq, xs = _codes(M, K)
    wq, ws = _codes(N, K, seed = 1)
    XA, Bt = _lora(M, R, N, dtype, transposed)
    delta = (XA @ Bt).to(dtype)
    runs = (
        lambda: IL._mm_lora(xq, xs, wq, ws, XA, Bt, alpha, dtype),
        lambda: IL._mm(xq, xs, wq, ws, delta, dtype),
        lambda: IL._mm(xq, xs, wq, ws, None, dtype),
    )
    for run in runs:
        new, old = _both(monkeypatch, run)
        assert torch.equal(new, old)
    assert IL.INT8_LORA_STATS["fwd_tma"] == (3 if _fwd_tma_card(every_card) else 0)


def _dgrad_ref(dyq, dys, wqt):
    M, K = dyq.shape[0], wqt.shape[0]
    H = IL._hadamard_pm1(dyq.device, torch.float64) / math.sqrt(IL.GROUP)
    rot = (dyq.double() @ wqt.double().t()) * dys.double()[:, None]
    return (rot.view(M, K // IL.GROUP, IL.GROUP) @ H).reshape(M, K)


def _rel(a, b):
    return float((a.double() - b).norm() / b.norm())


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "M, N, K, R, alpha",
    [
        (2048, 2560, 1024, 16, 2.0),
        (2177, 1024, 768, 1, -0.5),  # partial last row tile
        (1030, 1000, 512, 48, 1.0),  # N is no multiple of 16: no TMA descriptor
        (600, 16384, 256, 64, 3.0),  # the largest sums
    ],
)
def test_input_gradient_matches_fp64(monkeypatch, every_card, dtype, M, N, K, R, alpha):
    dyq, dys = _codes(M, N)
    wqt, _ = _codes(K, N, seed = 1)
    ref = _dgrad_ref(dyq, dys, wqt)
    size = float(ref.norm() / math.sqrt(ref.numel()))
    L, Rm = _lora(M, R, K, dtype, False)
    L = L * size
    delta = (L @ Rm).to(dtype)
    for run, extra in (
        (
            lambda: IL._dgrad_mm(dyq, dys, wqt, None, dtype, lora = (L, Rm, alpha)),
            alpha * (L.double() @ Rm.double()),
        ),
        (lambda: IL._dgrad_mm(dyq, dys, wqt, delta, dtype), delta.double()),
        (lambda: IL._dgrad_mm(dyq, dys, wqt, None, dtype), 0.0),
    ):
        new, old = _both(monkeypatch, run)
        # The rounding of the output is nearly all of either error.
        assert _rel(new, ref + extra) <= _rel(old, ref + extra) * 1.05 + 2e-4
    assert IL.INT8_LORA_STATS["dgrad_fast"] == 3
    assert IL.INT8_LORA_STATS["dgrad_tma"] == (3 if _tma_card(every_card) and N % 16 == 0 else 0)


@gpu
def test_input_gradient_extreme_codes_do_not_overflow(every_card):
    N = 40960  # the sums pass 2**29
    dyq = torch.full((128, N), 127, dtype = torch.int8, device = "cuda")
    wqt = torch.full((128, N), 127, dtype = torch.int8, device = "cuda")
    dys = torch.full((128,), 1e-6, device = "cuda")
    dys[5] = float("nan")
    out = IL._dgrad_mm(dyq, dys, wqt, None, torch.bfloat16)
    ref = _dgrad_ref(dyq, dys, wqt)
    assert out[5].isnan().all()
    keep = torch.arange(128, device = "cuda") != 5
    assert _rel(out[keep], ref[keep]) < 4e-3


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_input_gradient_range(monkeypatch, every_card, dtype):
    """Row norms from 1e-7 to 1e4, sums of one code, and the element bound of the fused gradient test."""
    M, N, K = 1024, 4096, 512
    dyq, dys = _codes(M, N)
    wqt, _ = _codes(K, N, seed = 1)
    dyq[:128] = 0
    dyq[:128, 7] = 1  # the smallest sums there are
    rows = _dgrad_ref(dyq, torch.ones_like(dys), wqt).norm(dim = 1)
    dys = (torch.logspace(-7, 4, M, device = "cuda", dtype = torch.float64) / rows).float()
    ref = _dgrad_ref(dyq, dys, wqt)
    new, old = _both(monkeypatch, lambda: IL._dgrad_mm(dyq, dys, wqt, None, dtype))
    assert torch.equal(new.isfinite(), old.isfinite())
    info = torch.finfo(dtype)
    # What the dtype holds as a normal number may not turn into zero (the floor drops exact zeros with fp64 noise).
    floor = (2.0**-30 * ref.abs().amax(1, keepdim = True)).clamp_min(info.tiny)
    assert not bool(((new == 0) & (ref.abs() > floor)).any())
    ulp = info.eps * ref.abs().clamp_min(info.tiny)
    bound = ulp * 0.5 + 2.0**-16 * ref.abs().amax(1, keepdim = True)
    keep = old.isfinite()
    assert bool(((new.double() - ref).abs() <= bound)[keep].all())


def _pair(dtype = torch.bfloat16):
    a, s = _codes(1024, 512)
    b, t = _codes(512, 512, seed = 1)
    L, Rm = _lora(1024, 16, 512, dtype, False)
    fwd = lambda: IL._mm_lora(a, s, b, t, L, Rm, 2.0, dtype)
    dgrad = lambda: IL._dgrad_mm(a, s, b, None, dtype, lora = (L, Rm, 2.0))
    return fwd, dgrad


@gpu
@pytest.mark.parametrize("how", ["raises", "wrong result"])
def test_a_tma_kernel_that_fails_falls_back(monkeypatch, every_card, how):
    if not _fwd_tma_card(every_card):
        pytest.skip("no TMA on this card")
    fwd, dgrad = _pair()
    good = fwd(), dgrad()
    seen = []
    monkeypatch.setattr(IL, "_warn_off", lambda what, index, error: seen.append(str(error)))
    monkeypatch.setattr(IL, "_TMA_STATE", {})
    if how == "raises":

        def broken(*args, **kwargs):
            raise RuntimeError("no descriptor")

        monkeypatch.setattr(IL, "tma_descriptor", broken)
    else:
        monkeypatch.setattr(IL, "_close", lambda out, ref: False)
    IL.reset_int8_lora_stats()
    for _ in range(2):
        assert torch.equal(fwd(), good[0])
        assert torch.equal(dgrad(), good[1])  # the same sums, so the same bits without TMA
    assert len(seen) == 2, seen  # once per kernel, not per call
    assert IL.INT8_LORA_STATS["fwd_tma"] == IL.INT8_LORA_STATS["dgrad_tma"] == 0


@gpu
def test_a_fast_gradient_that_does_not_compile_falls_back(monkeypatch, every_card):
    _, dgrad = _pair()
    with monkeypatch.context() as m:
        m.setattr(IL, "_fast_dgrad_ok", lambda device: False)
        good = dgrad()

    def broken(*args, **kwargs):
        raise RuntimeError("PassManager::run failed")

    seen = []
    monkeypatch.setattr(IL, "_warn_off", lambda what, index, error: seen.append(what))
    monkeypatch.setattr(IL, "_launch_dgrad_fast", broken)
    IL.reset_int8_lora_stats()
    for _ in range(2):
        assert torch.equal(dgrad(), good)
    assert seen == (["TMA"] if _tma_card(every_card) else []) + ["fast input gradient"]
    assert IL.INT8_LORA_STATS["dgrad_fast"] == 0


@gpu
def test_a_full_card_is_not_taken_for_a_broken_kernel(monkeypatch, every_card):
    if not _fwd_tma_card(every_card):
        pytest.skip("no TMA on this card")
    fwd, _ = _pair()
    launch = IL._launch_mm_tma

    def full(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(IL, "_launch_mm_tma", full)
    with pytest.raises(torch.OutOfMemoryError):
        fwd()
    monkeypatch.setattr(IL, "_launch_mm_tma", launch)
    fwd()
    assert IL.INT8_LORA_STATS["fwd_tma"] == 1


@gpu
def test_in_a_cuda_graph(every_card):
    fwd, dgrad = _pair()
    eager = fwd(), dgrad()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fwd(), dgrad()
    for t in out:
        t.zero_()
    graph.replay()
    assert torch.equal(out[0], eager[0]) and torch.equal(out[1], eager[1])
    assert IL.INT8_LORA_STATS["dgrad_fast"] == 2
    assert IL.INT8_LORA_STATS["fwd_tma"] == (2 if _fwd_tma_card(every_card) else 0)


@gpu
def test_other_weights_adapters_and_shapes_in_turn(monkeypatch, every_card):
    """Nothing a launch keeps may belong to the tensors of an earlier one."""
    a, s = _codes(1024, 512)
    layers = []
    for seed, (N, R) in enumerate([(512, 16), (512, 16), (768, 8), (512, 64)]):
        w, t = _codes(N, 512, seed = seed + 5)
        layers.append((w, t, *_lora(1024, R, N, torch.bfloat16, seed % 2 == 0, seed = seed)))

    def run():
        # Fresh memory at every call, freed between the calls.
        return [
            IL._mm_lora(a.clone(), s.clone(), w.clone(), t.clone(), L, B, 2.0, torch.bfloat16)
            for w, t, L, B in layers * 3
        ]

    new, old = _both(monkeypatch, run)
    assert all(torch.equal(x, y) for x, y in zip(new, old))
    layers[0][0].neg_()  # a weight that changes in place
    changed, old = _both(monkeypatch, run)
    assert torch.equal(changed[0], old[0]) and not torch.equal(changed[0], new[0])


@gpu
def test_the_check_leaves_the_random_state_alone(every_card):
    before = torch.cuda.get_rng_state()
    for run in _pair():
        run()
    # _pair's own generators are separate, as the check's is.
    assert torch.equal(before, torch.cuda.get_rng_state())


def _launches_in_torch(monkeypatch, spoil):
    """Both TMA launches by exact math on the CPU; spoil changes the product of the codes, not the LoRA term."""

    def finish(base, delta, lora, out):
        y = spoil(base)
        if delta is not None:
            y = y + delta.double()
        if lora is not None:
            y = y + lora[2] * (lora[0].double() @ lora[1].double())
        out.copy_(y.float())

    def forward(xq, xs, wq, ws, delta, lora, out):
        base = (xq.double() @ wq.double().t()) * xs.double()[:, None] * ws.double()[None, :]
        finish(base, delta, lora, out)

    def gradient(dyq, dys, wqt, delta, lora, out, tma):
        assert tma
        finish(_dgrad_ref(dyq, dys, wqt), delta, lora, out)

    monkeypatch.setattr(IL, "_launch_mm_tma", forward)
    monkeypatch.setattr(IL, "_launch_dgrad_fast", gradient)


def _without_a_tile(base):
    base = base.clone()
    base[:128, :128] = 0
    return base


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("probe", ["_probe_mm_tma", "_probe_dgrad_tma"])
def test_the_check_sees_a_wrong_product_beside_any_lora(monkeypatch, probe, dtype):
    loras = [
        (torch.ones((4, R), dtype = dtype), torch.ones((R, 4), dtype = dtype), alpha)
        for R in (1, 16, 64, 256)
        for alpha in (0.25, -1.0, 2.0, 16.0)
    ]
    others = [(None, None), (torch.ones(1, dtype = dtype), None)] + [(None, x) for x in loras]
    for spoil, good in ((lambda b: b, True), (torch.zeros_like, False), (_without_a_tile, False)):
        _launches_in_torch(monkeypatch, spoil)
        for delta, lora in others:
            assert getattr(IL, probe)(delta, lora, dtype, torch.device("cpu")) == good


def test_a_chain_of_layers_stays_on_the_fast_kernels(monkeypatch):
    monkeypatch.setattr(IL, "_FAST_KERNELS", True)
    monkeypatch.setattr(IL, "_ROCM", False)
    monkeypatch.setattr(IL, "_TRITON", (3, 8, 0))
    monkeypatch.setattr(IL, "TensorDescriptor", object)
    monkeypatch.setattr(IL, "_capability", lambda device: (12, 0))
    monkeypatch.setattr(IL, "_arch", lambda device: IL._arch_for((12, 0)))
    monkeypatch.setattr(IL, "_sm_count", lambda index: 36)
    monkeypatch.setattr(IL, "_TMA_STATE", {})
    monkeypatch.setattr(IL, "_FAST_DGRAD_OFF", set())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _launches_in_torch(monkeypatch, lambda base: base)
    checks, close = [], IL._close
    monkeypatch.setattr(IL, "_close", lambda out, ref: checks.append(1) or close(out, ref))
    IL.reset_int8_lora_stats()
    ranks = (16, 64, 8, 128, 32, 16)
    for layer, R in enumerate(ranks):
        g = torch.Generator().manual_seed(layer)
        codes = lambda m, n: torch.randint(-127, 128, (m, n), generator = g, dtype = torch.int8)
        x, w, scale = codes(300, 256), codes(256, 256), torch.full((300,), 1e-3)
        A, B = torch.randn(300, R).bfloat16(), torch.randn(256, R).bfloat16().t()
        IL._mm_lora(x, scale, w, scale[:256], A, B, 2.0, torch.bfloat16)
        IL._dgrad_mm(x, scale, w, None, torch.bfloat16, lora = (A, B, 2.0))
    counts = {key: IL.INT8_LORA_STATS[key] for key in ("fwd_tma", "dgrad_fast", "dgrad_tma")}
    IL.reset_int8_lora_stats()
    assert set(counts.values()) == {len(ranks)}, counts
    assert len(checks) == 2  # one check per kernel, not per layer


def test_shapes_that_tma_makes_slower_keep_the_pointer_kernel(monkeypatch):
    """Tile counts measured on an RTX 5060 Ti (36 SMs): TMA lost at 176 and 320 and nowhere else."""
    monkeypatch.setattr(IL, "_sm_count", lambda index: 36)
    device = torch.device("cuda", 0)
    assert [t for t in range(16, 1217, 16) if IL._tma_tail(t, device)] == [176, 320]
    # RTX 5090: TMA was faster at every count, also where the rule would give the pointer kernel.
    monkeypatch.setattr(IL, "_sm_count", lambda index: 170)
    assert not any(IL._tma_tail(t, device) for t in range(16, 6000, 16))


@gpu
def test_a_slow_tail_uses_the_pointer_kernel(monkeypatch, every_card):
    fwd, _ = _pair()
    good = fwd()
    monkeypatch.setattr(IL, "_tma_tail", lambda tiles, device: True)
    IL.reset_int8_lora_stats()
    assert torch.equal(fwd(), good)
    assert IL.INT8_LORA_STATS["fwd_tma"] == 0


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("cap", [(8, 0), (8, 6), (8, 9), (9, 0), (12, 0)])
def test_which_cards_get_the_new_kernels(monkeypatch, cap, fast):
    monkeypatch.setattr(IL, "_FAST_KERNELS", fast)
    monkeypatch.setattr(IL, "_ROCM", False)
    monkeypatch.setattr(IL, "_capability", lambda device: cap)
    monkeypatch.setattr(IL, "_arch", lambda device: IL._arch_for(cap))
    monkeypatch.setattr(IL, "_TRITON", (3, 9, 0))
    device = torch.device("cuda", 0)
    assert IL._fast_dgrad_ok(device) == (fast and cap in IL._FAST_DGRAD_CAPS)
    with monkeypatch.context() as m:
        m.setattr(IL, "_TRITON", (3, 3, 1))
        assert not IL._fast_dgrad_ok(device)
    # ROCm reports gfx12 as 12.x: never the NVIDIA kernels.
    monkeypatch.setattr(IL, "_ROCM", True)
    assert not IL._fast_dgrad_ok(device)
    assert not IL._tma_ready("fwd", None, torch.empty(1, 1))
