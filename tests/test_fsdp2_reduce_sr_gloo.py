# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_FSDP2_REDUCE_SR: float32 gradients FSDP2 accumulated over micro-batches are sent as 16-bit with
unbiased stochastic rounding. The rounding itself is checked per element, and on two gloo ranks the mean of many
stochastically rounded reduces converges to FSDP2's own float32 reduce-scatter while a single draw does not."""

from __future__ import annotations

import datetime
import multiprocessing
import os
import sys

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
from real_accelerator import has_real_cuda  # noqa: E402

dist = pytest.importorskip("torch.distributed")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_half_transport_gloo import (  # noqa: E402
    _model,
    _reduce_module,
    requires_custom_reduce_scatter,
)

if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip(
        reason = "gloo backend unavailable: the tests run FSDP2 on CPU gloo ranks",
        allow_module_level = True,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_stochastic_rounding_is_unbiased_per_element(dtype):
    sr = _reduce_module()._sr_torch
    g = torch.Generator().manual_seed(0)
    finfo = torch.finfo(dtype)
    # bfloat16 rounds on a 2^-126 grid below 2^-119 (unbiased, coarser): its neighbours are checked above that
    tiny = finfo.tiny if dtype == torch.float16 else 2.0**-100
    base = torch.tensor(
        [1.0, -1.0, 3.0, -0.0071, 1e-3, tiny, 2.0**-20, 1000.0], dtype = torch.float32
    )
    base = base.to(dtype).float()
    ulp = (base.to(dtype).view(torch.int16) + 1).view(dtype).float().abs() - base.abs()
    frac = torch.tensor([0.0, 0.3, 0.7, 0.1, 0.9, 0.5, 0.25, 0.6])
    x = base + torch.sign(base + 1e-30) * frac * ulp  # between two 16-bit neighbours
    draws = 4096
    out = torch.empty(draws, x.numel(), dtype = dtype)
    sr(x.expand(draws, -1).contiguous(), out, g)
    # every draw is one of the two neighbours
    assert torch.all((out.float() == base) | (out.float() == base + torch.sign(base + 1e-30) * ulp))
    mean = out.float().mean(0)
    sigma = ulp * (frac * (1 - frac)).sqrt() / draws**0.5
    assert torch.all((mean - x).abs() <= 5 * sigma + 1e-12 * ulp), (mean - x) / ulp
    nearest = x.to(dtype).float()  # round-to-nearest is biased for the same inputs
    assert ((nearest - x).abs() > 10 * sigma).sum() >= 5


def test_stochastic_rounding_specials():
    sr = _reduce_module()._sr_torch
    g = torch.Generator().manual_seed(1)
    x = torch.tensor([[0.0, -0.0, 65504.0, 70000.0, -70000.0, float("inf"), float("nan"), 2.5]])
    out = torch.empty(x.shape, dtype = torch.float16)
    sr(x, out, g)
    o = out.float()[0]
    assert o[0] == 0 and o[1] == 0 and o[2] == 65504
    assert o[3] == float("inf") and o[4] == float("-inf") and o[5] == float("inf")
    assert o[6].isnan() and o[7] == 2.5


def test_sr_kernel_leaves_per_step_arguments_unspecialised():
    # seed changes every step and scale / offset every row: specialising them recompiles mid run
    kernel = _reduce_module()._get_sr_kernel()
    if not kernel:
        pytest.skip("triton unavailable")
    fn = kernel[1]
    names = [getattr(p, "name", p) for p in fn.params]
    skipped = {names[i] if isinstance(i, int) else i for i in fn.do_not_specialize}
    assert {"scale_ptr", "seed", "offset"} <= skipped


def _kernel_variants(fn):
    caches = getattr(fn, "device_caches", None)
    if caches is not None:
        return sum(len(c[0]) for c in caches.values())
    return sum(len(c) for c in fn.cache.values())


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
def test_sr_kernel_compiles_once_across_steps():
    m = _reduce_module()
    kernel = m._get_sr_kernel()
    if not kernel:
        pytest.skip("triton unavailable")
    fn = kernel[1]
    g = torch.Generator().manual_seed(0)
    src = torch.randn(4, 4096, device = "cuda")
    dst = torch.empty(4, 4096, device = "cuda", dtype = torch.float16)
    scales = torch.rand(4, device = "cuda") + 0.5
    m._stochastic_round_(dst, src, g, scales)
    before = _kernel_variants(fn)
    for _ in range(64):  # 64 fresh seeds, four rows each
        m._stochastic_round_(dst, src, g, scales)
    assert m._sr_kernel is kernel
    assert _kernel_variants(fn) == before
    assert torch.allclose(dst.float(), src * scales[:, None], rtol = 2e-3, atol = 1e-6)


def test_switch(monkeypatch):
    m = _reduce_module()
    monkeypatch.delenv("UNSLOTH_FSDP2_REDUCE_SR", raising = False)
    assert not m.stochastic_rounding_enabled()
    for value, on in (("1", True), ("on", True), ("0", False), ("off", False)):
        monkeypatch.setenv("UNSLOTH_FSDP2_REDUCE_SR", value)
        assert m.stochastic_rounding_enabled() is on


def _run_grads(
    rank,
    world,
    dtype,
    sr,
    repeats,
    micro,
    mult = 3.0,
):
    from torch.distributed import fsdp
    from torch.distributed.device_mesh import init_device_mesh

    os.environ["UNSLOTH_FSDP2_REDUCE_TRANSPORT"] = "on"
    os.environ["UNSLOTH_FSDP2_REDUCE_SR"] = "1" if sr else "0"
    model = _model(32, 64)
    policy = fsdp.MixedPrecisionPolicy(param_dtype = dtype, reduce_dtype = torch.float32)
    mesh = init_device_mesh("cpu", (world,))
    for block in model:
        fsdp.fully_shard(block, mesh = mesh, mp_policy = policy)
    fsdp.fully_shard(model, mesh = mesh, mp_policy = policy)
    comms = _reduce_module().install_half_transport_reduce([*model, model])
    draws = []
    for _ in range(repeats):
        g = torch.Generator().manual_seed(
            100 + rank
        )  # the same data every repeat: only the rounding varies
        model.zero_grad(set_to_none = True)
        for i in range(micro):
            model.set_requires_gradient_sync(i == micro - 1)
            x = torch.randn(8, 32, generator = g).to(dtype)
            (model(x).float().square().mean() * mult).backward()
        draws.append(
            torch.cat([p.grad.to_local().detach().reshape(-1).clone() for p in model.parameters()])
        )
    counts = (
        sum(c.calls for c in comms),
        sum(c.fallbacks for c in comms),
        sum(c.sr_calls for c in comms),
    )
    return torch.stack(draws), counts


def _worker(rank, world, rendezvous, dtype_name, out, repeats):
    dist.init_process_group(
        "gloo", init_method = rendezvous, rank = rank, world_size = world,
        timeout = datetime.timedelta(seconds = 120),
    )  # fmt: skip
    try:
        dtype = getattr(torch, dtype_name)
        ref, ref_counts = _run_grads(rank, world, dtype, False, 1, 3)
        new, counts = _run_grads(rank, world, dtype, True, repeats, 3)
        ref = ref[0]
        scale = ref.abs().max()
        single = (new[0] - ref).abs().max() / scale  # one stochastic draw: rounding noise
        mean_err = (new.mean(0) - ref).abs().max() / scale  # many draws: the bias
        signed = ((new - ref).mean() / scale).abs()  # mean signed error over all elements and draws
        metrics = torch.tensor([single, mean_err, signed], dtype = torch.float64)
        dist.all_reduce(metrics, op = dist.ReduceOp.MAX)
        if rank == 0:
            with open(out, "w") as f:
                f.write(repr((list(ref_counts), list(counts), metrics.tolist())))
    finally:
        dist.destroy_process_group()


@requires_custom_reduce_scatter
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
def test_accumulated_gradients_carried_with_unbiased_rounding(tmp_path, dtype_name):
    import torch.multiprocessing as mp

    repeats = 256
    out = tmp_path / "result.txt"
    rendezvous = (tmp_path / "store").resolve().as_uri()
    mp.spawn(_worker, args = (2, rendezvous, dtype_name, str(out), repeats), nprocs = 2, join = True)
    ref_counts, counts, (single, mean_err, signed) = eval(out.read_text())  # noqa: S307
    assert ref_counts == [0, 3, 0]  # SR off: the float32 sums take the stock collective
    assert counts == [
        3 * repeats,
        0,
        3 * repeats,
    ]  # SR on: every accumulated reduce carried, rounded
    assert single > 0  # a single draw is not exact
    assert mean_err < single / 4, (
        single,
        mean_err,
    )  # the error averages out over draws (~1/16 expected)
    assert signed < single / 50, (single, signed)


def test_row_scales_keep_large_float16_sums_finite():
    m = _reduce_module()
    rows = torch.tensor(
        [[9.0e4, -1.2e5, 3.0, 1e-3], [1e-6, 2e-6, -3e-6, 0.0], [0.0, 0.0, 0.0, 0.0]]
    )
    scales = m._row_scales(rows)
    assert torch.all(torch.frexp(scales).mantissa == 0.5)  # powers of two
    assert torch.all((rows * scales[:, None]).abs().amax(1) < 2**15)
    assert scales[2] == 1
    out = torch.empty(rows.shape, dtype = torch.float16)
    g = torch.Generator().manual_seed(0)
    m._stochastic_round_(out, rows, g, scales)
    back = out.float() / scales[:, None]
    assert torch.isfinite(back).all()
    assert torch.allclose(back, rows, rtol = 2e-3, atol = 0)
    m._stochastic_round_(out, rows, g)  # unscaled: the sums above 65504 overflow
    assert out[0, :2].isinf().all()


def test_row_scales_reduce_without_a_float32_magnitude_copy():
    """The scales of a strided float32 transport piece match abs().amax bitwise (NaN, inf, zero and tiny
    rows included) and are computed without materialising |piece|: that copy is as large as the piece."""
    m = _reduce_module()
    g = torch.Generator().manual_seed(0)
    full = torch.randn(4, 300, generator = g) * torch.logspace(-40, 30, 300)
    full[1, 47], full[2, 111], full[3] = float("nan"), -float("inf"), 0.0
    full[0, 43] = 1e-45
    piece = full[:, 40:200]  # a column slice, as the transport loop takes it

    def reference(rows):
        amax = rows.abs().amax(dim = 1)
        scale = torch.ldexp(
            torch.ones_like(amax), (15 - torch.frexp(amax).exponent).clamp(-120, 120)
        )
        return torch.where(amax.isfinite() & (amax > 0), scale, torch.ones_like(amax))

    want = reference(piece)
    from torch.profiler import ProfilerActivity, profile

    with profile(activities = [ProfilerActivity.CPU], record_shapes = True) as prof:
        got = m._row_scales(piece)
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    assert got[3] == 1 and got[1] == 1 and got[2] == 1  # zero, NaN and inf rows keep scale 1
    # isfinite on the [rows] amax may take an abs; none may run over the piece itself.
    abs_shapes = [e.input_shapes for e in prof.events() if e.name == "aten::abs"]
    assert all(list(piece.shape) not in shapes for shapes in abs_shapes), abs_shapes


def _overflow_worker(rank, world, rendezvous, out):
    dist.init_process_group(
        "gloo", init_method = rendezvous, rank = rank, world_size = world,
        timeout = datetime.timedelta(seconds = 120),
    )  # fmt: skip
    try:
        dtype = torch.float16
        micro = (
            12  # many small float16 micro-batch gradients whose float32 sum leaves float16's range
        )
        probe, _ = _run_grads(rank, world, dtype, False, 1, micro, mult = 1.0)
        peak = probe.abs().max().reshape(1)
        dist.all_reduce(peak, op = dist.ReduceOp.MAX)
        mult = float(1.2e5 / peak)  # the float32 sum reaches ~1.2e5 > 65504, each micro-batch ~1e4
        ref, _ = _run_grads(rank, world, dtype, False, 1, micro, mult = mult)
        new, counts = _run_grads(rank, world, dtype, True, 1, micro, mult = mult)
        m = _reduce_module()
        saved = m._row_scales
        m._row_scales = lambda rows: torch.ones(rows.shape[0], dtype = rows.dtype, device = rows.device)
        try:
            unscaled, _ = _run_grads(rank, world, dtype, True, 1, micro, mult = mult)
        finally:
            m._row_scales = saved
        metrics = torch.tensor([
            float(ref.abs().max()),
            float(torch.isfinite(ref).all()),
            float(torch.isfinite(new).all()),
            float(((new - ref).abs().max() / ref.abs().max())),
            float(torch.isinf(unscaled).any()),
        ], dtype = torch.float64)  # fmt: skip
        gathered = [torch.zeros_like(metrics) for _ in range(world)]
        dist.all_gather(gathered, metrics)
        if rank == 0:
            with open(out, "w") as f:
                f.write(repr((list(counts), [t.tolist() for t in gathered])))
    finally:
        dist.destroy_process_group()


@requires_custom_reduce_scatter
def test_float16_sums_above_65504_stay_finite(tmp_path):
    import torch.multiprocessing as mp

    out = tmp_path / "result.txt"
    rendezvous = (tmp_path / "store").resolve().as_uri()
    mp.spawn(_overflow_worker, args = (2, rendezvous, str(out)), nprocs = 2, join = True)
    text = out.read_text()
    counts, rows = eval(text.replace("nan", 'float("nan")').replace("inf", 'float("inf")'))  # noqa: S307
    assert counts == [3, 0, 3]
    assert max(r[0] for r in rows) > 65504  # the float32 reduce really exceeds float16's range
    for peak, ref_finite, new_finite, rel, unscaled_inf in rows:
        assert ref_finite == 1 and new_finite == 1, rows
        assert rel < 1e-2, rows
    assert max(r[4] for r in rows) == 1  # without the row scales the same reduce sends inf


class _CutBlock(torch.nn.Sequential):
    cut = False

    def forward(self, x):
        y = super().forward(x)
        return x + (y.detach() if self.cut else y)


def _mixed_grads(rank, world, sr):
    from torch.distributed import fsdp
    from torch.distributed.device_mesh import init_device_mesh

    os.environ["UNSLOTH_FSDP2_REDUCE_TRANSPORT"] = "on"
    os.environ["UNSLOTH_FSDP2_REDUCE_SR"] = "1" if sr else "0"
    torch.manual_seed(0)
    model = torch.nn.Sequential(*[
        _CutBlock(torch.nn.Linear(32, 64), torch.nn.SiLU(), torch.nn.Linear(64, 32)) for _ in range(3)
    ])  # fmt: skip
    policy = fsdp.MixedPrecisionPolicy(param_dtype = torch.float16, reduce_dtype = torch.float32)
    mesh = init_device_mesh("cpu", (world,))
    for block in model:
        fsdp.fully_shard(block, mesh = mesh, mp_policy = policy)
    fsdp.fully_shard(model, mesh = mesh, mp_policy = policy)
    comms = _reduce_module().install_half_transport_reduce([*model, model])
    g = torch.Generator().manual_seed(100 + rank)
    for i in range(3):
        model.set_requires_gradient_sync(i == 2)
        # rank 1's middle block gets no gradient before the last micro-batch: fresh there, float32 sums on rank 0
        model[1].cut = rank == 1 and i < 2
        x = torch.randn(8, 32, generator = g).half()
        model(x).float().square().mean().backward()
    grads = torch.cat([p.grad.to_local().detach().reshape(-1) for p in model.parameters()])
    return grads, [
        sum(c.calls for c in comms),
        sum(c.fallbacks for c in comms),
        sum(c.sr_calls for c in comms),
    ]


def _mixed_worker(rank, world, rendezvous, out):
    dist.init_process_group(
        "gloo", init_method = rendezvous, rank = rank, world_size = world,
        timeout = datetime.timedelta(seconds = 60),
    )  # fmt: skip
    try:
        ref, _ = _mixed_grads(rank, world, False)
        new, counts = _mixed_grads(rank, world, True)
        rel = torch.tensor([float((new - ref).abs().max() / ref.abs().max())], dtype = torch.float64)
        dist.all_reduce(rel, op = dist.ReduceOp.MAX)
        if rank == 0:
            with open(out, "w") as f:
                f.write(repr((counts, rel.item())))
    finally:
        dist.destroy_process_group()


@requires_custom_reduce_scatter
def test_fresh_and_accumulated_ranks_round_together(tmp_path):
    import torch.multiprocessing as mp

    out = tmp_path / "result.txt"
    rendezvous = (tmp_path / "store").resolve().as_uri()
    mp.spawn(_mixed_worker, args = (2, rendezvous, str(out)), nprocs = 2, join = True)
    counts, rel = eval(out.read_text())  # noqa: S307
    assert counts == [
        3,
        0,
        3,
    ], counts  # one rank fresh, one accumulated: both round, no mismatched collective
    assert rel < 1e-2, rel
