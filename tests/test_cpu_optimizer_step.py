# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_CPU_OPTIMIZER_STEP: AdamW of the large weights on the CPU during backward (optimizers/cpu_offload_step.py)."""

import importlib.util
import os
import pathlib
import sys
import types

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
PATH = ROOT / "unsloth" / "optimizers" / "cpu_offload_step.py"


def _load():
    # Loaded by path so the test does not import unsloth (which needs a GPU stack); its one relative import
    # (state_offload) resolves through a stub package.
    pkg = types.ModuleType("_g163_opt")
    pkg.__path__ = [str(PATH.parent)]
    sys.modules.setdefault("_g163_opt", pkg)
    spec = importlib.util.spec_from_file_location("_g163_opt.cpu_offload_step", PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


def test_env_installs_on_trainer(monkeypatch):
    # Flip test: absent on main.
    assert PATH.exists(), "optimizers/cpu_offload_step.py is missing"
    m = _load()
    trainer = types.SimpleNamespace(create_scheduler = lambda *a, **k: "sched")
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP", raising = False)
    assert m.install_cpu_optimizer_step(trainer) is False
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP", "1")
    assert m.install_cpu_optimizer_step(trainer) is True
    assert getattr(trainer.create_scheduler, "_unsloth_cpu_step", False)
    assert m.install_cpu_optimizer_step(trainer) is True  # idempotent
    src = (ROOT / "unsloth" / "models" / "_utils.py").read_text()
    assert "install_cpu_optimizer_step" in src


def test_kinds_and_settings(monkeypatch):
    m = _load()
    w = torch.nn.Parameter(torch.zeros(4))
    assert (
        m.adam_kind(torch.optim.AdamW([w]), {"betas": (0.9, 0.99), "weight_decay": 0.1}) == "adamw"
    )
    adam = torch.optim.Adam([w], weight_decay = 0.1)
    assert m.adam_kind(adam, adam.param_groups[0]) == "adam"
    assert m.adam_kind(adam, dict(adam.param_groups[0], amsgrad = True)) is None
    assert m.adam_kind(torch.optim.SGD([w], lr = 0.1), {}) is None
    for value, want in (
        ("", None),
        ("0", None),
        ("auto", "auto"),
        ("0.25", 0.25),
        ("3", 1.0),
        ("x", None),
    ):
        monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_CPU_FRACTION", value)
        assert m.cpu_fraction_setting() == want
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS", "3")
    assert m.cpu_step_threads() == 3
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS")
    assert m.cpu_step_threads() >= 1
    # bf16 state streamed by the GPU (4 B / weight each way) at 12 GB/s = 3 Gparam/s vs a 1 Gparam/s CPU.
    f, rates = m.auto_cpu_fraction(None, 4, rates = (12.0, 1.0))
    assert abs(f - 0.25) < 1e-9 and rates["pcie_GBps"] == 12.0
    # The CPU half still moves its bf16 gradient and weight (2 B each way) over the same link.
    f, _ = m.auto_cpu_fraction(None, 4, 2, rates = (11.0, 2.0))
    assert abs(f / 2.0 - ((1 - f) * 4 + f * 2) / 11.0) < 1e-9
    params = [torch.zeros(n) for n in (100, 8192, 4096, 50000, 20000)]
    chosen = m.split_for_cpu(params, 0.25)
    assert [p.numel() for p in chosen] == [20000, 4096]


def _model(dtype, seed = 0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128),
        torch.nn.LayerNorm(128),
        torch.nn.GELU(),
        torch.nn.Linear(128, 96),
        torch.nn.Linear(96, 32, bias = False),
    )
    return model.to("cuda", dtype)


def _groups(model, **kw):
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    rest = [p for n, p in model.named_parameters() if p.ndim <= 1]
    return [dict(params = decay, weight_decay = 0.05), dict(params = rest, weight_decay = 0.0)]


def _batches(steps, dtype):
    g = torch.Generator().manual_seed(1)
    return [
        (
            torch.randn(8, 64, generator = g).to("cuda", dtype),
            torch.randn(8, 32, generator = g).to("cuda", dtype),
        )
        for _ in range(steps)
    ]


def _ulp(a, b):
    a, b = a.detach().float().cpu().contiguous(), b.detach().float().cpu().contiguous()
    ia, ib = a.view(torch.int32).long(), b.view(torch.int32).long()
    ia = torch.where(ia < 0, -(2**31) - ia, ia)
    ib = torch.where(ib < 0, -(2**31) - ib, ib)
    return int((ia - ib).abs().max())


def _run_cpu_step(
    m,
    dtype,
    steps,
    clip,
    ga = 1,
    master = "fp32",
):
    model = _model(dtype)
    opt = torch.optim.AdamW(_groups(model), lr = 1e-2, betas = (0.9, 0.99), eps = 1e-8, fused = True)
    final = {"v": True}
    wrapper = m.CpuOptimizerStep(
        opt, max_grad_norm = clip, is_final = lambda: final["v"], model = model, threads = 2, master = master
    )
    data = _batches(steps * ga, dtype)
    norms = []
    for s in range(steps):
        for k in range(ga):
            final["v"] = k == ga - 1
            x, y = data[s * ga + k]
            loss = torch.nn.functional.mse_loss(model(x).float(), y.float()) / ga
            loss.backward()
        if clip > 0:
            norms.append(float(wrapper.flush(clip)))
        opt.step()
        opt.zero_grad(set_to_none = True)
    torch.cuda.synchronize()
    return model, opt, wrapper, norms


def _run_reference(
    m,
    dtype,
    steps,
    clip,
    ga = 1,
    exact_coefs = None,
):
    """The same CPU fused AdamW, stepped after backward by hand (no hooks, streams or threads)."""
    model = _model(dtype)
    opt = torch.optim.AdamW(_groups(model), lr = 1e-2, betas = (0.9, 0.99), eps = 1e-8, fused = True)
    big = [(p, g) for g in opt.param_groups for p in g["params"] if p.numel() >= 4096]
    master = {id(p): p.detach().float().cpu().clone() for p, _ in big}
    moments = {
        id(p): (torch.zeros_like(master[id(p)]), torch.zeros_like(master[id(p)]), torch.zeros(()))
        for p, _ in big
    }
    data = _batches(steps * ga, dtype)
    norms = []
    for s in range(steps):
        for k in range(ga):
            x, y = data[s * ga + k]
            (torch.nn.functional.mse_loss(model(x).float(), y.float()) / ga).backward()
        # The CPU step's order: the large weights, then the small ones.
        grads = [p.grad for p, _ in big] + [
            p.grad for g in opt.param_groups for p in g["params"] if p.numel() < 4096
        ]
        total = torch.stack([n.float() * n.float() for n in torch._foreach_norm(grads, 2)]).sum()
        norms.append(float(total.sqrt()))
        coef = torch.clamp(clip / (total.sqrt() + 1e-6), max = 1.0) if clip > 0 else None
        c = float(coef) if coef is not None else 1.0
        for p, group in big:
            mm, vv, st = moments[id(p)]
            st.add_(1)
            g32 = p.grad.detach().float().cpu()
            torch._fused_adamw_(
                [master[id(p)]],
                [g32],
                [mm],
                [vv],
                [],
                [st],
                lr = group["lr"],
                beta1 = 0.9,
                beta2 = 0.99,
                weight_decay = group["weight_decay"],
                eps = 1e-8,
                amsgrad = False,
                maximize = False,
                grad_scale = torch.tensor(1.0 / c) if c != 1.0 else None,
                found_inf = torch.zeros(1) if c != 1.0 else None,
            )
            p.grad = None
        small = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
        if coef is not None and small:
            torch._foreach_mul_([p.grad for p in small], coef)
        opt.step()
        with torch.no_grad():
            for p, _ in big:
                p.copy_(master[id(p)].to("cuda"))
        opt.zero_grad(set_to_none = True)
    return model, opt, master, moments, norms


@cuda
def test_unclipped_bitwise_vs_plain_cpu_step():
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, torch.float32, 20, clip = 0.0)
    ref, ref_opt, master, moments, _ = _run_reference(m, torch.float32, 20, clip = 0.0)
    assert len(wrapper.owned) == 2  # the two weights with >= 4096 elements
    assert wrapper.hook_steps == 20 * 2 and wrapper.engine.updates == 40
    for a, b in zip(model.parameters(), ref.parameters()):
        assert torch.equal(a, b)
    for p in model.parameters():
        if p.numel() >= 4096:
            s = wrapper.engine.slots[id(p)]
            q = [r for r in ref.parameters() if r.shape == p.shape][0]
            assert torch.equal(s.exp_avg, moments[id(q)][0]) and torch.equal(
                s.exp_avg_sq, moments[id(q)][1]
            )


@cuda
def test_clipped_first_step_exact_then_estimate():
    m = _load()
    model, opt, wrapper, norms = _run_cpu_step(m, torch.float32, 6, clip = 0.05)
    ref, *_, ref_norms = _run_reference(m, torch.float32, 1, clip = 0.05)
    one, *_ = _run_cpu_step(m, torch.float32, 1, clip = 0.05)
    for a, b in zip(one.parameters(), ref.parameters()):
        assert torch.equal(a, b)  # step 1: exact norm, same kernel
    assert wrapper.late_steps == 2 and wrapper.hook_steps == 5 * 2
    assert abs(norms[0] - ref_norms[0]) <= 1e-6 * ref_norms[0]
    assert all(torch.isfinite(p).all() for p in model.parameters())


@cuda
def test_gradient_accumulation_waits_for_last_micro_batch():
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, torch.float32, 4, clip = 0.0, ga = 2)
    ref, *_ = _run_reference(m, torch.float32, 4, clip = 0.0, ga = 2)
    assert wrapper.hook_steps == 4 * 2
    for a, b in zip(model.parameters(), ref.parameters()):
        assert torch.equal(a, b)


@cuda
def test_state_dict_round_trip_matches_uninterrupted():
    m = _load()
    full, *_ = _run_cpu_step(m, torch.float32, 6, clip = 0.0)
    model, opt, wrapper, _ = _run_cpu_step(m, torch.float32, 3, clip = 0.0)
    saved = opt.state_dict()
    big = [
        i
        for i, p in enumerate(p for g in opt.param_groups for p in g["params"])
        if p.numel() >= 4096
    ]
    assert all(
        i in saved["state"] and saved["state"][i]["exp_avg"].dtype == torch.float32 for i in big
    )
    # A stock AdamW can read it.
    plain = torch.optim.AdamW(_groups(_model(torch.float32)), lr = 1e-2)
    plain.load_state_dict(saved)
    weights = [p.detach().clone() for p in model.parameters()]
    wrapper.close()
    resumed = _model(torch.float32)
    with torch.no_grad():
        for p, w in zip(resumed.parameters(), weights):
            p.copy_(w)
    opt2 = torch.optim.AdamW(_groups(resumed), lr = 1e-2, betas = (0.9, 0.99), eps = 1e-8, fused = True)
    w2 = m.CpuOptimizerStep(opt2, model = resumed, threads = 2)
    opt2.load_state_dict(saved)
    for x, y in _batches(6, torch.float32)[3:]:
        torch.nn.functional.mse_loss(resumed(x), y).backward()
        opt2.step()
        opt2.zero_grad(set_to_none = True)
    torch.cuda.synchronize()
    for a, b in zip(resumed.parameters(), full.parameters()):
        assert torch.equal(a, b)
    assert w2.hook_steps == 6


@cuda
def test_reads_live_groups_after_rebuild():
    # The LR scheduler writes the dicts the optimizer holds when it steps, which a trainer may have rebuilt.
    m = _load()
    model = _model(torch.float32)
    opt = torch.optim.AdamW(_groups(model), lr = 0.0, fused = True)
    w = m.CpuOptimizerStep(opt, model = model, threads = 2)
    opt.param_groups = [dict(g) for g in opt.param_groups]
    for g in opt.param_groups:
        g["lr"] = 1e-2
    before = [p.detach().clone() for p in model.parameters() if p.numel() >= 4096]
    x, y = _batches(1, torch.float32)[0]
    torch.nn.functional.mse_loss(model(x), y).backward()
    opt.step()
    torch.cuda.synchronize()
    after = [p for p in model.parameters() if p.numel() >= 4096]
    assert w.hook_steps == 2 and all(not torch.equal(a, b) for a, b in zip(before, after))


@cuda
def test_engine_step_async_contract():
    m = _load()
    engine = m.CpuStepEngine(threads = 2)
    p = torch.nn.Parameter(torch.randn(8192, device = "cuda"))
    g = torch.randn(8192, device = "cuda")
    hp = dict(kind = "adamw", lr = 1e-2, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)
    master = p.detach().cpu().clone()
    mm, vv, st = torch.zeros_like(master), torch.zeros_like(master), torch.zeros(())
    handle = engine.step_async([p], [g], hp)
    handle.wait_into_gpu()
    st.add_(1)
    torch._fused_adamw_(
        [master],
        [g.cpu()],
        [mm],
        [vv],
        [],
        [st],
        lr = 1e-2,
        beta1 = 0.9,
        beta2 = 0.999,
        weight_decay = 0.0,
        eps = 1e-8,
        amsgrad = False,
        maximize = False,
    )
    assert torch.equal(p.detach().cpu(), master)
    engine.close()


@cuda
def test_clip_coefficient_survives_its_caller():
    # The coefficient is made on the compute stream and dropped right after step_async: its memory must not be
    # reused before the side stream copied it (a stalled copy stream makes a missing record_stream visible).
    m = _load()
    engine = m.CpuStepEngine(threads = 1)
    p = torch.nn.Parameter(torch.randn(8192, device = "cuda"))
    hp = dict(kind = "adamw", lr = 0.0, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)
    engine.slot(p)  # its host buffers first: the first copy of the weight blocks on the copy stream
    grad = torch.randn(8192, device = "cuda")
    # Load these kernels first: lazy module loading on a cold process can outlast the stall below.
    torch.clamp(torch.full((), 3.0, device = "cuda"), max = 1.0).cpu()
    with torch.cuda.stream(engine.d2h):
        torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    with torch.cuda.stream(engine.d2h):
        torch.cuda._sleep(2_000_000_000)
    coef = torch.clamp(torch.full((), 3.0, device = "cuda"), max = 1.0)
    handle = engine.step_async([p], [grad], hp, coef)
    del coef
    junk = [torch.full((), 0.25, device = "cuda") for _ in range(64)]
    assert not engine.d2h.query(), "the copy stream was not stalled: this check would prove nothing"
    handle.wait_into_gpu()
    assert float(engine.slots[id(p)].coef[0]) == 1.0
    del junk
    engine.close()


@cuda
def test_threads_measured_when_not_set(monkeypatch):
    m = _load()
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS", raising = False)
    engine = m.CpuStepEngine()
    p = torch.nn.Parameter(torch.randn(8192, device = "cuda"))
    hp = dict(kind = "adamw", lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)
    engine.step_async([p], [torch.randn(8192, device = "cuda")], hp).wait_into_gpu()
    assert engine.thread_rates and engine.threads in engine.thread_rates
    assert m.CpuStepEngine(threads = 3).threads == 3


def _zoo_sr():
    try:
        from unsloth_zoo.cpu import stochastic_rounding as zoo
    except Exception as exc:
        pytest.skip(f"unsloth_zoo without the CPU stochastic rounding step ({exc})")
    if not hasattr(zoo, "_slice_size"):
        pytest.skip("unsloth_zoo older than #3001")
    return zoo


def test_bf16_sr_master_setting(monkeypatch):
    m = _load()
    for value, want in (
        ("bf16_sr", "bf16_sr"),
        ("sr", "bf16_sr"),
        ("param", "param"),
        ("", "fp32"),
    ):
        monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MASTER", value)
        assert m._master_mode() == want


def test_native_sr_step_on_a_worker_thread_is_bitwise():
    """The engine calls zoo's native step from its worker thread: the same as on the main thread."""
    import threading

    zoo = _zoo_sr()
    from unsloth_zoo.cpu.stochastic_rounding_native import native_sr_available, native_sr_step

    if not native_sr_available():
        pytest.skip("zoo's native CPU step cannot be built here")
    g = torch.Generator().manual_seed(0)
    w0 = (torch.randn(700_000, generator = g) * 0.05).to(torch.bfloat16)
    grads = [(torch.randn(700_000, generator = g) * 1e-2).to(torch.bfloat16) for _ in range(3)]
    group = dict(
        lr = 1e-5, betas = (0.9, 0.999), eps = 1e-8, weight_decay = 0.01, amsgrad = False, maximize = False
    )

    def run():
        w, m, v, step = w0.clone(), torch.zeros_like(w0), torch.zeros_like(w0), torch.zeros(())
        for grad in grads:
            step.add_(1)
            native_sr_step(
                [w],
                [grad],
                [m],
                [v],
                [],
                [step],
                [5],
                group,
                None,
                3407,
                zoo._CHUNK,
                zoo._period(),
                zoo._slice_size(),
            )
        return w, m, v

    main = run()
    out = {}
    t = threading.Thread(target = lambda: out.setdefault("r", run()))
    t.start()
    t.join()
    for a, b in zip(main, out["r"]):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))


@cuda
@pytest.mark.parametrize("native", ["1", "0"], ids = ["native", "eager"])
def test_bf16_sr_master_bitwise_vs_zoo_step(monkeypatch, native):
    """bf16_sr: the worker steps each bfloat16 master with zoo's CPU stochastic rounding AdamW, bit for bit what
    zoo's own optimizer wrapper does to the same masters stepped after backward."""
    zoo = _zoo_sr()
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", native)
    from unsloth_zoo.cpu.stochastic_rounding_native import native_sr_available

    if native == "1" and not native_sr_available():
        pytest.skip("zoo's native CPU step cannot be built here")
    m = _load()
    steps, lr = 12, 1e-4
    model = _model(torch.bfloat16)
    opt = torch.optim.AdamW(_groups(model), lr = lr, betas = (0.9, 0.99), eps = 1e-8, fused = True)
    wrapper = m.CpuOptimizerStep(opt, model = model, threads = 2, master = "bf16_sr", seed = 11)
    ref = _model(torch.bfloat16)
    ref_opt = torch.optim.AdamW(_groups(ref), lr = lr, betas = (0.9, 0.99), eps = 1e-8, fused = True)
    big = [(p, g) for g in ref_opt.param_groups for p in g["params"] if p.numel() >= 4096]
    masters = [torch.nn.Parameter(p.detach().cpu().clone()) for p, _ in big]
    cpu_opt = torch.optim.AdamW(
        [dict(params = [q], weight_decay = g["weight_decay"]) for q, (_, g) in zip(masters, big)],
        lr = lr,
        betas = (0.9, 0.99),
        eps = 1e-8,
        fused = True,
    )
    assert zoo.enable_cpu_bf16_stochastic_rounding(cpu_opt, seed = 11)
    data = _batches(steps, torch.bfloat16)
    for x, y in data:
        torch.nn.functional.mse_loss(model(x).float(), y.float()).backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        torch.nn.functional.mse_loss(ref(x).float(), y.float()).backward()
        for q, (p, _) in zip(masters, big):
            q.grad = p.grad.detach().cpu()
            p.grad = None
        cpu_opt.step()
        ref_opt.step()
        with torch.no_grad():
            for q, (p, _) in zip(masters, big):
                p.copy_(q.detach().to("cuda"))
        ref_opt.zero_grad(set_to_none = True)
    torch.cuda.synchronize()
    engine = wrapper.engine
    route = engine.sr_native_updates if native == "1" else engine.sr_eager_updates
    assert len(wrapper.owned) == 2 and route == 2 * steps, (
        engine.sr_native_updates,
        engine.sr_eager_updates,
    )
    for a, b in zip(model.parameters(), ref.parameters()):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    for q, (p, _) in zip(masters, big):
        s = next(s for s in engine.slots.values() if s.master.shape == q.shape)
        assert torch.equal(s.exp_avg, cpu_opt.state[q]["exp_avg"])
        assert torch.equal(s.exp_avg_sq, cpu_opt.state[q]["exp_avg_sq"])


@cuda
def test_bf16_sr_threads_measured_on_the_native_op(monkeypatch):
    zoo = _zoo_sr()
    from unsloth_zoo.cpu.stochastic_rounding_native import native_sr_available

    if not native_sr_available():
        pytest.skip("zoo's native CPU step cannot be built here")
    m = _load()
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS", raising = False)
    engine = m.CpuStepEngine(master = "bf16_sr")
    p = torch.nn.Parameter(torch.randn(8192, device = "cuda", dtype = torch.bfloat16))
    hp = dict(kind = "adamw", lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)
    engine.step_async(
        [p], [torch.randn(8192, device = "cuda", dtype = torch.bfloat16)], hp
    ).wait_into_gpu()
    assert engine.thread_rates and engine.threads in engine.thread_rates
    assert engine.sr_native_updates == 1 and zoo is not None
