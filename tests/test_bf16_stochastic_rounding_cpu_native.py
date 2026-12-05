# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import importlib.util  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = str(Path(__file__).resolve().parents[1])
SEED = 3407
STEPS = 3


@pytest.fixture(autouse = True)
def _bf16_moments(monkeypatch):
    # Unsloth's route keeps bfloat16 moments; zoo #3187 defaults its own AdamW to float32 ones.
    monkeypatch.setenv("UNSLOTH_CPU_SR_BF16_MOMENTS", "1")
    # These compare against zoo's step, which rounds bfloat16 moments to nearest; Unsloth's default steps them
    # with stochastic rounding instead (test_bf16_moments_decay_on_the_cpu_route).
    monkeypatch.setenv("UNSLOTH_CPU_SR_NEAREST_MOMENTS", "1")


def _zoo():
    try:
        from unsloth_zoo.cpu import stochastic_rounding as zoo
    except Exception as exc:
        pytest.skip(f"unsloth_zoo without the CPU stochastic rounding step ({exc})")
    if not hasattr(zoo, "_slice_size"):
        pytest.skip("unsloth_zoo older than #3001")
    # A renamed opt-out would silently compare float32 against bfloat16 moments.
    probe = getattr(zoo, "_float32_moments", None)
    assert probe is None or not probe(), "zoo ignores UNSLOTH_CPU_SR_BF16_MOMENTS=1"
    return zoo


def _load(root = ROOT):
    path = os.path.join(root, "unsloth/optimizers/bf16_stochastic_rounding.py")
    spec = importlib.util.spec_from_file_location("_test_bf16_sr_cpu_native", path)
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    assert os.path.realpath(sr.__file__).startswith(os.path.realpath(root)), sr.__file__
    return sr


def _no_randint(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("torch.randint drew stochastic rounding noise for a CPU weight")

    monkeypatch.setattr(torch, "randint", refuse)


def _data():
    g = torch.Generator().manual_seed(0)
    # 660000 elements: more than one zoo chunk on x86 (2**19).
    shapes = [(1100, 600), (600,), (37, 5)]
    weights = [(torch.randn(s, generator = g) * 0.05).to(torch.bfloat16) for s in shapes]
    grads = [
        [(torch.randn(s, generator = g) * 1e-2).to(torch.bfloat16) for s in shapes]
        for _ in range(STEPS)
    ]
    extra = torch.randn(16, 8, generator = g)
    extra_grads = [torch.randn(16, 8, generator = g) for _ in range(STEPS)]
    return weights, grads, extra, extra_grads


def _train(
    kind,
    amsgrad = False,
    maximize = False,
    weight_decay = 0.01,
):
    weights, grads, extra, extra_grads = _data()
    params = [torch.nn.Parameter(w.clone()) for w in weights]
    fp32 = torch.nn.Parameter(extra.clone())
    # float32 last keeps zoo's noise indices aligned with Unsloth's bf16-only indexing.
    opt = torch.optim.AdamW(
        params + [fp32],
        lr = 1e-3,
        weight_decay = weight_decay,
        fused = True,
        amsgrad = amsgrad,
        maximize = maximize,
    )
    if kind == "unsloth":
        assert _load().enable_bf16_stochastic_rounding(opt, seed = SEED, verbose = False) == len(params)
    else:
        assert _zoo().enable_cpu_bf16_stochastic_rounding(opt, seed = SEED)
    for step in range(STEPS):
        for p, g in zip(params, grads[step]):
            p.grad = g.clone()
        fp32.grad = extra_grads[step].clone()
        opt.step()
    return params, fp32, opt


def _assert_same(a, b):
    (pa, fa, oa), (pb, fb, ob) = a, b
    for x, y in zip(pa, pb):
        assert torch.equal(x.detach().view(torch.int16), y.detach().view(torch.int16))
        sa, sb = oa.state[x], ob.state[y]
        assert set(sa) == set(sb), (set(sa), set(sb))
        for key in sa:
            assert sa[key].dtype == sb[key].dtype, key
            assert torch.equal(sa[key], sb[key]), key
    assert torch.equal(fa.detach(), fb.detach())


@pytest.mark.parametrize("native", ["1", "0"], ids = ["native", "eager"])
@pytest.mark.parametrize(
    "amsgrad, maximize, weight_decay",
    [(False, False, 0.01), (True, False, 0.0), (False, True, 0.1)],
    ids = ["adamw", "amsgrad", "maximize"],
)
def test_cpu_bf16_weights_step_bitwise_like_zoo(
    monkeypatch, native, amsgrad, maximize, weight_decay
):
    zoo = _zoo()
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", native)
    monkeypatch.delenv("UNSLOTH_BF16_SR_FUSED", raising = False)
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    from unsloth_zoo.cpu.stochastic_rounding_native import native_sr_available

    if native == "1" and not native_sr_available():
        pytest.skip("zoo's native CPU step cannot be built here")
    reference = _train("zoo", amsgrad, maximize, weight_decay)
    with monkeypatch.context() as m:
        _no_randint(m)
        mine = _train("unsloth", amsgrad, maximize, weight_decay)
    _assert_same(mine, reference)
    opt = mine[2]
    route = "_unsloth_sr_cpu_native_weights" if native == "1" else "_unsloth_sr_cpu_eager_weights"
    other = "_unsloth_sr_cpu_eager_weights" if native == "1" else "_unsloth_sr_cpu_native_weights"
    assert opt.__dict__.get(route) == 3 * STEPS, opt.__dict__
    assert opt.__dict__.get(other, 0) == 0
    assert not opt.__dict__.get("_unsloth_sr_generators"), "the float32-copy route ran"
    # Some weight must differ from round-to-nearest, or the rounding is not stochastic.
    nearest = _train_nearest(amsgrad, maximize, weight_decay)
    assert any(not torch.equal(x.detach(), y.detach()) for x, y in zip(mine[0], nearest)), zoo


def _train_nearest(amsgrad, maximize, weight_decay):
    weights, grads, extra, extra_grads = _data()
    params = [torch.nn.Parameter(w.clone()) for w in weights]
    opt = torch.optim.AdamW(
        params, lr = 1e-3, weight_decay = weight_decay, fused = True, amsgrad = amsgrad, maximize = maximize
    )
    for step in range(STEPS):
        for p, g in zip(params, grads[step]):
            p.grad = g.clone()
        opt.step()
    return params


@pytest.mark.parametrize("nearest", ["0", "1"])
def test_bf16_moments_decay_on_the_cpu_route(monkeypatch, nearest):
    """torch AdamW keeps bfloat16 moments for bfloat16 weights. zoo's CPU step rounds them to nearest, so at
    beta2 = 0.999, 0.999 * v rounds back to v: exp_avg_sq never decays and updates stay shrunk after one large
    gradient. Unsloth's route steps them in float32 and rounds them back stochastically, so v decays as float32's
    does (UNSLOTH_CPU_SR_NEAREST_MOMENTS=1 keeps the frozen zoo step)."""
    _zoo()
    monkeypatch.setenv("UNSLOTH_CPU_SR_NEAREST_MOMENTS", nearest)
    monkeypatch.delenv("UNSLOTH_BF16_SR_FUSED", raising = False)
    sr = _load()
    n, steps = 1 << 14, 300
    p = torch.nn.Parameter(
        (torch.randn(n, generator = torch.Generator().manual_seed(0)) * 0.05).to(torch.bfloat16)
    )
    opt = torch.optim.AdamW([p], lr = 1e-6, weight_decay = 0.0, fused = True)
    opt.state[p] = {
        "step": torch.zeros((), dtype = torch.float32),
        "exp_avg": torch.zeros_like(p),
        "exp_avg_sq": torch.ones_like(p),
    }
    assert sr.enable_bf16_stochastic_rounding(opt, seed = SEED, verbose = False) == 1
    with monkeypatch.context() as m:
        _no_randint(m)
        for _ in range(steps):
            p.grad = torch.zeros_like(p)
            opt.step()
    v = opt.state[p]["exp_avg_sq"]
    assert v.dtype == torch.bfloat16 and int(opt.state[p]["step"].item()) == steps
    lowmem = opt.__dict__.get("_unsloth_sr_cpu_lowmem_weights", 0)
    if nearest == "1":
        assert lowmem == 0 and bool((v == 1).all())  # the freeze this route fixes
    else:
        assert lowmem == steps
        assert abs(v.float().mean().item() - 0.999**steps) < 2e-3, v.float().mean().item()
    # One large gradient then small ones: the update recovers as float32 AdamW's does.
    q = torch.nn.Parameter(p.detach().float().clone())
    ref = torch.optim.AdamW([q], lr = 1e-3, weight_decay = 0.01)
    opt.param_groups[0]["lr"], opt.param_groups[0]["weight_decay"] = 1e-3, 0.01
    (
        opt.state[p]["exp_avg"].zero_(),
        opt.state[p]["exp_avg_sq"].zero_(),
        opt.state[p]["step"].zero_(),
    )
    g = torch.Generator().manual_seed(1)
    for i in range(40):
        grad = torch.randn(n, generator = g) * (1.0 if i == 0 else 1e-2)
        p.grad, q.grad = grad.to(torch.bfloat16), grad.to(torch.bfloat16).float()
        opt.step(), ref.step()
    if nearest == "0":
        drift = (p.detach().float() - q.detach()).abs().mean().item()
        assert drift < 2e-3, drift
        v_ref = ref.state[q]["exp_avg_sq"]
        assert torch.allclose(opt.state[p]["exp_avg_sq"].float().mean(), v_ref.mean(), rtol = 0.02)


def test_native_and_eager_agree(monkeypatch):
    _zoo()
    from unsloth_zoo.cpu.stochastic_rounding_native import native_sr_available

    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", "1")
    if not native_sr_available():
        pytest.skip("zoo's native CPU step cannot be built here")
    native = _train("unsloth")
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", "0")
    eager = _train("unsloth")
    _assert_same(native, eager)


def test_kill_switch_keeps_float32_route(monkeypatch):
    _zoo()
    monkeypatch.setenv("UNSLOTH_BF16_SR_FUSED", "0")
    params, _, opt = _train("unsloth")
    assert opt.__dict__.get("_unsloth_sr_cpu_native_weights", 0) == 0
    assert opt.__dict__.get("_unsloth_sr_cpu_eager_weights", 0) == 0
    assert "cpu" in opt.__dict__.get("_unsloth_sr_generators", {})


def test_float32_moments_take_float32_route_then_native(monkeypatch):
    _zoo()
    monkeypatch.delenv("UNSLOTH_BF16_SR_FUSED", raising = False)
    weights, grads, _, _ = _data()
    p = torch.nn.Parameter(weights[0].clone())
    opt = torch.optim.AdamW([p], lr = 1e-3, fused = True)
    opt.state[p] = {
        "step": torch.zeros((), dtype = torch.float32),
        "exp_avg": torch.zeros_like(p, dtype = torch.float32),
        "exp_avg_sq": torch.zeros_like(p, dtype = torch.float32),
    }
    _load().enable_bf16_stochastic_rounding(opt, seed = SEED, verbose = False)
    for step in range(2):
        p.grad = grads[step][0].clone()
        opt.step()
    counted = opt.__dict__.get("_unsloth_sr_cpu_native_weights", 0) + opt.__dict__.get(
        "_unsloth_sr_cpu_eager_weights", 0
    )
    assert counted == 1, opt.__dict__
    assert opt.state[p]["exp_avg"].dtype == torch.bfloat16
    assert int(opt.state[p]["step"].item()) == 2


def _dtensor_worker(rank, world, port, out, root):
    try:
        import datetime

        import torch.distributed as dist

        os.environ.update(
            MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = str(rank), WORLD_SIZE = str(world)
        )
        os.environ.pop("UNSLOTH_BF16_SR_FUSED", None)
        os.environ["UNSLOTH_CPU_SR_BF16_MOMENTS"] = "1"
        os.environ["UNSLOTH_CPU_SR_NEAREST_MOMENTS"] = "1"
        # Spawned ranks import unsloth_zoo under the same CPU spoof as this suite.
        os.environ["UNSLOTH_ALLOW_CPU"] = "1"
        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
        )
        from torch.distributed.device_mesh import init_device_mesh

        try:
            from torch.distributed.tensor import Replicate, Shard, distribute_tensor
        except ImportError:  # torch < 2.5
            from torch.distributed._tensor import Replicate, Shard, distribute_tensor
        from unsloth_zoo.cpu import stochastic_rounding as zoo

        def refuse(*args, **kwargs):
            raise AssertionError("torch.randint drew stochastic rounding noise for a CPU shard")

        torch.randint = refuse
        sr = _load(root)
        mesh = init_device_mesh("cpu", (world,))
        g = torch.Generator().manual_seed(1)
        full = {
            "row": ((torch.randn(1024, 600, generator = g) * 0.05), [Shard(0)]),
            "rep": ((torch.randn(300, generator = g) * 0.05), [Replicate()]),
        }
        grads = {
            k: [torch.randn(w.shape, generator = g) * 1e-2 for _ in range(STEPS)]
            for k, (w, _) in full.items()
        }
        params = {
            k: torch.nn.Parameter(distribute_tensor(w.to(torch.bfloat16), mesh, pl))
            for k, (w, pl) in full.items()
        }
        opt = torch.optim.AdamW(list(params.values()), lr = 1e-3, weight_decay = 0.01, fused = True)
        covered = sr.enable_bf16_stochastic_rounding(opt, seed = SEED, verbose = False)
        local = {}
        for i, (k, p) in enumerate(params.items()):
            q = torch.nn.Parameter(p._local_tensor.detach().clone())
            rows = q.shape[0] if k == "row" else 0
            offset = rank * rows * 600 if k == "row" else 0
            index = i if offset == 0 else (i + offset * 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF
            local[k] = (q, torch.optim.AdamW([q], lr = 1e-3, weight_decay = 0.01, fused = True), index)
        for step in range(STEPS):
            for k, p in params.items():
                p.grad = distribute_tensor(grads[k][step].to(torch.bfloat16), mesh, full[k][1])
                q, ref_opt, index = local[k]
                q.grad = p.grad._local_tensor.clone()
                zoo._step_bf16_weight(ref_opt, q, index, ref_opt.param_groups[0], SEED)
            opt.step()
        result = {
            "rank": rank,
            "covered": covered,
            "native": opt.__dict__.get("_unsloth_sr_cpu_native_weights", 0),
            "eager": opt.__dict__.get("_unsloth_sr_cpu_eager_weights", 0),
            "dtensor_rounds": opt.__dict__.get("_unsloth_sr_dtensor_rounds", 0),
            "generators": sorted(opt.__dict__.get("_unsloth_sr_generators", {})),
            "equal_zoo": {
                k: bool(
                    torch.equal(
                        p._local_tensor.view(torch.int16), local[k][0].detach().view(torch.int16)
                    )
                )
                for k, p in params.items()
            },
            "moments_equal_zoo": {
                k: all(
                    torch.equal(
                        opt.state[p][key]._local_tensor, local[k][1].state[local[k][0]][key]
                    )
                    for key in ("exp_avg", "exp_avg_sq")
                )
                for k, p in params.items()
            },
            "state_dtensor": all(
                type(opt.state[p]["exp_avg"]).__name__ == "DTensor" for p in params.values()
            ),
            "rep": params["rep"]._local_tensor.view(torch.int16).tolist(),
            "row": params["row"]._local_tensor.view(torch.int16)[:4, :4].tolist(),
        }
        gathered = [None] * world
        dist.all_gather_object(gathered, result)
        if rank == 0:
            out.put({"ranks": gathered})
        dist.destroy_process_group()
    except Exception:
        out.put({"error": traceback.format_exc()[-3000:]})


def test_dtensor_cpu_shards_step_through_zoo():
    _zoo()
    import torch.multiprocessing as mp

    sys.path.insert(0, ROOT)
    from tests._rendezvous_port import free_port

    out = mp.get_context("spawn").Queue()
    mp.start_processes(
        _dtensor_worker, args = (2, free_port(), out, ROOT), nprocs = 2, join = True, start_method = "spawn"
    )
    results = []
    while not out.empty():
        results.append(out.get(timeout = 5))
    assert len(results) == 1 and "error" not in results[0], results[0].get("error", results)
    r0, r1 = results[0]["ranks"]
    for r in (r0, r1):
        assert r["covered"] == 2, r
        assert r["native"] + r["eager"] == 2 * STEPS, r
        assert r["dtensor_rounds"] == 2 * STEPS, r
        assert r["generators"] == [], r
        assert all(r["equal_zoo"].values()), r["equal_zoo"]
        assert all(r["moments_equal_zoo"].values()), r["moments_equal_zoo"]
        assert r["state_dtensor"], r
    assert r0["rep"] == r1["rep"]
    assert r0["row"] != r1["row"]
