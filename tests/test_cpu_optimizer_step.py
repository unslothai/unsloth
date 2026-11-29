# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_CPU_OPTIMIZER_STEP: AdamW of the large weights on the CPU during backward (optimizers/cpu_offload_step.py)."""

import importlib.util
import math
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


def _zoo():
    try:
        from unsloth_zoo.cpu import stochastic_rounding as zoo
    except ModuleNotFoundError as exc:
        # Only a zoo without the module skips; a broken transitive import fails the test.
        if exc.name not in (
            "unsloth_zoo",
            "unsloth_zoo.cpu",
            "unsloth_zoo.cpu.stochastic_rounding",
        ):
            raise
        pytest.skip(f"unsloth_zoo without the CPU stochastic rounding step ({exc})")
    if not hasattr(zoo, "_slice_size"):
        pytest.skip("unsloth_zoo older than #3001")
    return zoo


def _native_or_skip(native):
    from unsloth_zoo.cpu.stochastic_rounding_native import native_sr_available
    if native == "1" and not native_sr_available():
        pytest.skip("zoo's native CPU step cannot be built here")


native_and_eager = pytest.mark.parametrize("native", ["1", "0"], ids = ["native", "eager"])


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
        m.adam_kind(torch.optim.AdamW([w]), {"betas": (0.9, 0.99), "weight_decay": 0.1, "lr": 1e-3})
        == "adamw"
    )
    adam = torch.optim.Adam([w], weight_decay = 0.1)
    assert m.adam_kind(adam, adam.param_groups[0]) == "adam"  # L2 decay: not zoo's step, not owned
    assert m.adam_kind(adam, dict(adam.param_groups[0], amsgrad = True)) is None
    assert m.adam_kind(torch.optim.SGD([w], lr = 0.1), {}) is None
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS", "3")
    assert m.cpu_step_threads() == 3
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS")
    assert m.cpu_step_threads() >= 1
    for value, want in (
        ("", "bf16_sr"),
        ("bf16_sr", "bf16_sr"),
        ("sr", "bf16_sr"),
        ("fp32", None),
        ("param", None),
    ):
        monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MASTER", value)
        assert m._master_mode() == want


def _gate(
    monkeypatch,
    m,
    trainer = None,
    optimizer = None,
    **args,
):
    """_blocker with CUDA present and every other gate open, so only the condition under test can refuse."""
    monkeypatch.setattr(m.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(m, "_zoo_sr", lambda: object())
    monkeypatch.setattr(m, "_select_owned", lambda *a, **k: [])
    for key in (
        "UNSLOTH_CPU_OPTIMIZER_STEP_MASTER",
        "UNSLOTH_BF16_STOCHASTIC_ROUNDING",
        "WORLD_SIZE",
        "UNSLOTH_OFFLOAD_OPTIMIZER_STATE",
    ):
        monkeypatch.delenv(key, raising = False)
    if trainer is None:
        trainer = types.SimpleNamespace(args = types.SimpleNamespace(fp16 = False, **args))
    if optimizer is None:
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(4))])
    return trainer, optimizer


def test_other_master_modes_are_refused(monkeypatch):
    m = _load()
    trainer, optimizer = _gate(monkeypatch, m)
    assert (
        m._blocker(trainer, optimizer) is None
    )  # the gate is open: the refusal below is the master mode's
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MASTER", "fp32")
    reason = m._blocker(trainer, optimizer)
    assert reason is not None and "bf16_sr" in reason, reason


@pytest.mark.parametrize(
    "case",
    [
        "jit_checkpoint",
        "auto_find_batch_size",
        "scaler",
        "n_gpu",
        "world_size",
        "block_swap",
        "rocm",
        "kill_switch",
        "subclass",
        "old_zoo",
    ],
)
def test_blocker_refuses(monkeypatch, case):
    """Configurations the CPU step cannot run correctly under refuse it with a reason (review #1, #2, #7, #17,
    #21, #36, #40, #41, #45)."""
    m = _load()
    trainer, optimizer = _gate(monkeypatch, m)
    assert m._blocker(trainer, optimizer) is None
    if case == "jit_checkpoint":
        trainer.args.enable_jit_checkpoint = True
    elif case == "auto_find_batch_size":
        trainer.args.auto_find_batch_size = True
    elif case == "scaler":
        trainer.accelerator = types.SimpleNamespace(scaler = object(), mixed_precision = "bf16")
    elif case == "n_gpu":
        trainer.args.n_gpu = 2
    elif case == "world_size":
        import torch.distributed as dist
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda *a: 2)
    elif case == "block_swap":
        model = torch.nn.Linear(2, 2)
        model._unsloth_block_swap = object()
        trainer.model = model
    elif case == "rocm":
        monkeypatch.setattr(m.torch.version, "hip", None)
        monkeypatch.setattr(m.torch, "__version__", "2.10.0+rocm6.4")
    elif case == "kill_switch":
        monkeypatch.setenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "0")
    elif case == "subclass":

        class MyAdamW(torch.optim.AdamW):
            pass

        optimizer = MyAdamW([torch.nn.Parameter(torch.zeros(4))])
        assert m.adam_kind(optimizer, optimizer.param_groups[0]) is None
    elif case == "old_zoo":
        monkeypatch.setattr(m, "_zoo_sr", lambda: None)
    assert m._blocker(trainer, optimizer) is not None, case


def test_malformed_world_size_and_thread_override(monkeypatch):
    m = _load()
    monkeypatch.setenv("WORLD_SIZE", "x")
    assert m._world_size() == 1  # not a ValueError (review #47)
    for value, want in (("0", None), ("\u00b2", None), ("3", 3), ("", None), ("-2", None)):
        monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS", value)
        assert m._thread_override() == want, value  # review #26
        m.cpu_step_threads()  # never raises


def test_device_hyperparameters_are_not_owned():
    """A CUDA tensor lr would synchronize on every weight (review #46); capturable groups too."""
    m = _load()
    w = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW([w])
    assert m.adam_kind(opt, dict(opt.param_groups[0], capturable = True)) is None
    meta_lr = torch.zeros((), device = "meta")
    assert m.adam_kind(opt, dict(opt.param_groups[0], lr = meta_lr)) is None


def test_auto_fit_installer_always_runs():
    """The CPU step no longer skips the auto-fit installer (AdaLomo's 3-D repair, its fallback when the CPU step
    declines; review #9, #13)."""
    src = (ROOT / "unsloth" / "models" / "_utils.py").read_text()
    assert "if not cpu_step or auto_fit_forced" not in src
    i = src.index("install_cpu_optimizer_step(self)")
    block = src[i : i + 900]
    assert "install_auto_fit_optimizer(self)" in block


def _model(dtype = torch.bfloat16, seed = 0):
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


def _batches(steps, dtype = torch.bfloat16):
    g = torch.Generator().manual_seed(1)
    return [
        (
            torch.randn(8, 64, generator = g).to("cuda", dtype),
            torch.randn(8, 32, generator = g).to("cuda", dtype),
        )
        for _ in range(steps)
    ]


LR = 1e-3
SEED = 11


def _optimizer(model):
    return torch.optim.AdamW(_groups(model), lr = LR, betas = (0.9, 0.99), eps = 1e-8, fused = True)


def _loss(
    model,
    x,
    y,
    ga = 1,
):
    return torch.nn.functional.mse_loss(model(x).float(), y.float()) / ga


def _run_cpu_step(
    m,
    steps,
    clip,
    ga = 1,
):
    model = _model()
    opt = _optimizer(model)
    final = {"v": True}
    wrapper = m.CpuOptimizerStep(
        opt, max_grad_norm = clip, is_final = lambda: final["v"], model = model, threads = 2, seed = SEED
    )
    data = _batches(steps * ga)
    norms = []
    for s in range(steps):
        for k in range(ga):
            final["v"] = k == ga - 1
            x, y = data[s * ga + k]
            _loss(model, x, y, ga).backward()
        if clip > 0:
            norms.append(float(wrapper.flush(clip)))
        opt.step()
        opt.zero_grad(set_to_none = True)
    torch.cuda.synchronize()
    return model, opt, wrapper, norms


def _run_reference(
    m,
    steps,
    clip,
    ga = 1,
):
    """The same updates stepped after backward by hand: the large bfloat16 weights' masters through unsloth_zoo's own
    CPU stochastic rounding AdamW (indexed in the engine's order), the small ones by the GPU optimizer."""
    zoo = _zoo()
    model = _model()
    opt = _optimizer(model)
    big = [(p, g) for g in opt.param_groups for p in g["params"] if p.numel() >= 4096]
    masters = [torch.nn.Parameter(p.detach().cpu().clone()) for p, _ in big]
    cpu_opt = torch.optim.AdamW(
        [dict(params = [q], weight_decay = g["weight_decay"]) for q, (_, g) in zip(masters, big)],
        lr = LR,
        betas = (0.9, 0.99),
        eps = 1e-8,
        fused = True,
    )
    assert zoo.enable_cpu_bf16_stochastic_rounding(cpu_opt, seed = SEED)
    data = _batches(steps * ga)
    norms = []
    for s in range(steps):
        for k in range(ga):
            x, y = data[s * ga + k]
            _loss(model, x, y, ga).backward()
        # The CPU step's order: the large weights, then the small ones.
        grads = [p.grad for p, _ in big] + [
            p.grad for g in opt.param_groups for p in g["params"] if p.numel() < 4096
        ]
        total = torch.stack(
            [n * n for n in torch._foreach_norm(grads, 2, dtype = torch.float32)]
        ).sum()
        norms.append(float(total.sqrt()))
        coef = torch.clamp(clip / (total.sqrt() + 1e-6), max = 1.0) if clip > 0 else None
        c = float(coef) if coef is not None else 1.0
        cpu_opt.grad_scale = torch.tensor(1.0 / c, dtype = torch.float32) if c != 1.0 else None
        for q, (p, _) in zip(masters, big):
            q.grad = p.grad.detach().cpu()
            p.grad = None
        cpu_opt.step()
        small = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
        if coef is not None and small:
            torch._foreach_mul_([p.grad for p in small], coef)
        opt.step()
        with torch.no_grad():
            for q, (p, _) in zip(masters, big):
                p.copy_(q.detach().to("cuda"))
        opt.zero_grad(set_to_none = True)
    return model, opt, masters, cpu_opt, norms


def _same(a, b):
    return torch.equal(a.detach().view(torch.int16), b.detach().view(torch.int16))


@cuda
@pytest.mark.gpu
@native_and_eager
def test_unclipped_bitwise_vs_zoo_step(monkeypatch, native):
    _zoo()
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", native)
    _native_or_skip(native)
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, 20, clip = 0.0)
    ref, _, masters, cpu_opt, _ = _run_reference(m, 20, clip = 0.0)
    engine = wrapper.engine
    assert len(wrapper.owned) == 2  # the two weights with >= 4096 elements
    assert wrapper.hook_steps == 20 * 2 and engine.updates == 40
    route = engine.sr_native_updates if native == "1" else engine.sr_eager_updates
    assert route == 40, (engine.sr_native_updates, engine.sr_eager_updates)
    for a, b in zip(model.parameters(), ref.parameters()):
        assert _same(a, b)
    for q in masters:
        s = next(s for s in engine.slots.values() if s.master.shape == q.shape)
        assert torch.equal(s.exp_avg, cpu_opt.state[q]["exp_avg"])
        assert torch.equal(s.exp_avg_sq, cpu_opt.state[q]["exp_avg_sq"])
    # Stochastic rounding, not round to nearest: at this LR some updates are below half a bfloat16 spacing.
    plain = _model()
    plain_opt = _optimizer(plain)
    for x, y in _batches(20):
        _loss(plain, x, y).backward()
        plain_opt.step()
        plain_opt.zero_grad(set_to_none = True)
    big = [p for p in model.parameters() if p.numel() >= 4096]
    nearest = [p for p in plain.parameters() if p.numel() >= 4096]
    assert any(not _same(a, b) for a, b in zip(big, nearest))


@cuda
@pytest.mark.gpu
def test_clipped_first_step_exact_then_estimate():
    m = _load()
    model, opt, wrapper, norms = _run_cpu_step(m, 6, clip = 0.05)
    ref, *_, ref_norms = _run_reference(m, 1, clip = 0.05)
    one, *_ = _run_cpu_step(m, 1, clip = 0.05)
    for a, b in zip(one.parameters(), ref.parameters()):
        assert _same(a, b)  # step 1: exact norm, same step
    assert wrapper.late_steps == 2 and wrapper.hook_steps == 5 * 2
    assert abs(norms[0] - ref_norms[0]) <= 1e-6 * ref_norms[0]
    assert all(torch.isfinite(p).all() for p in model.parameters())


@cuda
@pytest.mark.gpu
def test_gradient_accumulation_waits_for_last_micro_batch():
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, 4, clip = 0.0, ga = 2)
    ref, *_ = _run_reference(m, 4, clip = 0.0, ga = 2)
    assert wrapper.hook_steps == 4 * 2
    for a, b in zip(model.parameters(), ref.parameters()):
        assert _same(a, b)


@cuda
@pytest.mark.gpu
def test_state_dict_round_trip_matches_uninterrupted():
    m = _load()
    full, *_ = _run_cpu_step(m, 6, clip = 0.0)
    model, opt, wrapper, _ = _run_cpu_step(m, 3, clip = 0.0)
    saved = opt.state_dict()
    big = [
        i
        for i, p in enumerate(p for g in opt.param_groups for p in g["params"])
        if p.numel() >= 4096
    ]
    assert all(
        i in saved["state"] and saved["state"][i]["exp_avg"].dtype == torch.bfloat16 for i in big
    )
    # A stock AdamW can read it.
    plain = torch.optim.AdamW(_groups(_model()), lr = LR)
    plain.load_state_dict(saved)
    weights = [p.detach().clone() for p in model.parameters()]
    wrapper.close()
    resumed = _model()
    with torch.no_grad():
        for p, w in zip(resumed.parameters(), weights):
            p.copy_(w)
    opt2 = _optimizer(resumed)
    w2 = m.CpuOptimizerStep(opt2, model = resumed, threads = 2, seed = SEED)
    opt2.load_state_dict(saved)
    for x, y in _batches(6)[3:]:
        _loss(resumed, x, y).backward()
        opt2.step()
        opt2.zero_grad(set_to_none = True)
    torch.cuda.synchronize()
    # The noise is a hash of (seed, step, weight index, chunk): the resumed run draws what the whole one drew.
    for a, b in zip(resumed.parameters(), full.parameters()):
        assert _same(a, b)
    assert w2.hook_steps == 6


@cuda
@pytest.mark.gpu
def test_reads_live_groups_after_rebuild():
    # The LR scheduler writes the dicts the optimizer holds when it steps, which a trainer may have rebuilt.
    m = _load()
    model = _model()
    opt = torch.optim.AdamW(_groups(model), lr = 0.0, fused = True)
    w = m.CpuOptimizerStep(opt, model = model, threads = 2)
    opt.param_groups = [dict(g) for g in opt.param_groups]
    for g in opt.param_groups:
        g["lr"] = 1e-1
    before = [p.detach().clone() for p in model.parameters() if p.numel() >= 4096]
    x, y = _batches(1)[0]
    _loss(model, x, y).backward()
    opt.step()
    torch.cuda.synchronize()
    after = [p for p in model.parameters() if p.numel() >= 4096]
    assert w.hook_steps == 2 and all(not torch.equal(a, b) for a, b in zip(before, after))


@cuda
@pytest.mark.gpu
def test_float32_weights_stay_on_the_gpu():
    m = _load()
    model = _model(torch.float32)
    opt = _optimizer(model)
    w = m.CpuOptimizerStep(opt, model = model, threads = 2)
    assert w.engine is None and not w.owned


@cuda
@pytest.mark.gpu
def test_engine_step_async_contract():
    zoo = _zoo()
    m = _load()
    engine = m.CpuStepEngine(threads = 2)
    p = torch.nn.Parameter(torch.randn(8192, device = "cuda", dtype = torch.bfloat16))
    g = torch.randn(8192, device = "cuda", dtype = torch.bfloat16)
    hp = dict(kind = "adamw", lr = 1e-2, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)
    q = torch.nn.Parameter(p.detach().cpu().clone())
    ref = torch.optim.AdamW(
        [q], lr = 1e-2, betas = (0.9, 0.999), eps = 1e-8, weight_decay = 0.0, fused = True
    )
    assert zoo.enable_cpu_bf16_stochastic_rounding(ref, seed = engine.seed)
    handle = engine.step_async([p], [g], hp)
    handle.wait_into_gpu()
    q.grad = g.cpu()
    ref.step()
    assert _same(p.cpu(), q)
    engine.close()


@cuda
@pytest.mark.gpu
def test_clip_coefficient_survives_its_caller():
    # The coefficient is made on the compute stream and dropped right after step_async: its memory must not be
    # reused before the side stream copied it (a stalled copy stream makes a missing record_stream visible).
    m = _load()
    engine = m.CpuStepEngine(threads = 1)
    p = torch.nn.Parameter(torch.randn(8192, device = "cuda", dtype = torch.bfloat16))
    hp = dict(kind = "adamw", lr = 0.0, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)
    engine.slot(p)  # its host buffers first: the first copy of the weight blocks on the copy stream
    grad = torch.randn(8192, device = "cuda", dtype = torch.bfloat16)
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
@pytest.mark.gpu
@native_and_eager
def test_threads_measured_when_not_set(monkeypatch, native):
    _zoo()
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", native)
    _native_or_skip(native)
    m = _load()
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS", raising = False)
    engine = m.CpuStepEngine()
    p = torch.nn.Parameter(torch.randn(8192, device = "cuda", dtype = torch.bfloat16))
    hp = dict(kind = "adamw", lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)
    counts = engine._trial_counts()
    # One warm-up step, then one step per count (a step is one update here: one weight).
    for _ in range(1 + len(counts)):
        grad = torch.randn(8192, device = "cuda", dtype = torch.bfloat16)
        engine.step_async([p], [grad], hp).wait_into_gpu()
    assert sorted(engine.thread_rates) == sorted(counts), engine.thread_rates
    assert engine.threads in engine.thread_rates
    route = engine.sr_native_updates if native == "1" else engine.sr_eager_updates
    assert route == 1 + len(counts)
    assert m.CpuStepEngine(threads = 3).threads == 3


def test_native_sr_step_on_a_worker_thread_is_bitwise():
    """The engine calls zoo's native step from its worker thread: the same as on the main thread."""
    import threading

    zoo = _zoo()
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


# ---- review findings on the engine and wrapper (each fails on the reviewed head a533408b5)


def _small_engine(m, **kw):
    return m.CpuStepEngine(threads = 1, **kw)


def _hp(lr = 1e-2):
    return dict(kind = "adamw", lr = lr, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)


def _bf16(*shape):
    return torch.randn(*shape, device = "cuda", dtype = torch.bfloat16)


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("clip", [0.0, 1.0])
@pytest.mark.parametrize("mixed", [False, True])
def test_scheduler_cpu_step_composes_with_gpu_rounding(monkeypatch, clip, mixed):
    """The production composition: Unsloth's GPU stochastic rounding wrapper installed by create_scheduler, the CPU
    step outermost. Every weight owned (both GPU batches empty) and a mixed model, clipped and not (review #11, #12,
    #19, #55)."""
    _zoo()
    m = _load()
    sr_path = ROOT / "unsloth" / "optimizers" / "bf16_stochastic_rounding.py"
    spec = importlib.util.spec_from_file_location("_g163_opt.bf16_stochastic_rounding", sr_path)
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP", "1")
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS", "1")
    monkeypatch.delenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE", raising = False)
    model = torch.nn.Module()
    model._unsloth_full_finetuning = True
    model.large = torch.nn.Parameter(torch.ones(4096, device = "cuda", dtype = torch.bfloat16))
    if mixed:
        model.small = torch.nn.Parameter(torch.ones(8, device = "cuda", dtype = torch.bfloat16))

    class Trainer:
        def create_scheduler(
            self,
            num_training_steps,
            optimizer = None,
        ):
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
            return self.lr_scheduler

    sr.patch_trainer_bf16_stochastic_rounding(Trainer)
    monkeypatch.setattr(sr, "_unsloth_model", lambda model: True)
    trainer = Trainer()
    trainer.lr_scheduler = None
    trainer.model = model
    trainer.args = types.SimpleNamespace(max_grad_norm = clip, seed = 3407, fp16 = False)
    trainer.optimizer = torch.optim.AdamW(model.parameters(), lr = 0.1, fused = True)
    assert m.install_cpu_optimizer_step(trainer)
    scheduler = trainer.create_scheduler(2, optimizer = trainer.optimizer)
    wrapper = trainer._unsloth_cpu_optimizer_step
    try:
        assert wrapper is not None and wrapper.engine is not None
        assert (
            not trainer.optimizer._optimizer_step_pre_hooks
        )  # no pre hook forcing one-weight GPU batches
        for _ in range(3):
            before = model.large.detach().clone()
            sum(p.float().sum() for p in model.parameters()).backward()
            trainer.optimizer.step()
            torch.cuda.synchronize()
            assert torch.ne(before, model.large).any().item()
            scheduler.step()
            trainer.optimizer.zero_grad(set_to_none = True)
        assert wrapper.engine.updates == 3
        if mixed:
            assert not torch.equal(model.small.detach(), torch.ones_like(model.small))
    finally:
        wrapper.close()


@cuda
@pytest.mark.gpu
def test_no_forward_hook_and_close_restores_the_optimizer():
    """No forward pre hook (whole-model compile reached its lock; review #10), and close() undoes every override,
    the marker and the worker (review #34, #63, #64)."""
    m = _load()
    model = _model()
    opt = _optimizer(model)
    methods = {
        name: opt.__dict__.get(name)
        for name in ("step", "zero_grad", "state_dict", "load_state_dict")
    }
    w = m.CpuOptimizerStep(opt, model = model, threads = 1)
    assert not model._forward_pre_hooks and not opt._optimizer_step_pre_hooks
    x, y = _batches(1)[0]
    _loss(model, x, y).backward()
    opt.step()
    w.close()
    assert not w.engine._thread.is_alive()
    assert {name: opt.__dict__.get(name) for name in methods} == methods
    assert "_unsloth_cpu_optimizer_step" not in opt.__dict__


@cuda
@pytest.mark.gpu
def test_unused_engine_is_collected():
    """The worker holds only a weak reference between jobs: dropping the engine stops it (review #5)."""
    import gc

    m = _load()
    engine = _small_engine(m)
    p = torch.nn.Parameter(_bf16(4096))
    engine.step_async([p], [_bf16(4096)], _hp()).wait_into_gpu()
    thread = engine._thread
    del engine
    gc.collect()
    thread.join(10)
    assert not thread.is_alive()


@cuda
@pytest.mark.gpu
def test_zero_clip_coefficient_is_applied_not_divided():
    """A zero coefficient (an overflowing norm) multiplies the gradient instead of dividing by zero (review #6)."""
    m = _load()
    engine = _small_engine(m)
    p = torch.nn.Parameter(_bf16(4096))
    before = p.detach().clone()
    engine.step_async([p], [_bf16(4096)], _hp(), torch.zeros((), device = "cuda")).wait_into_gpu()
    engine.wait_all()
    assert _same(p, before)  # a zero gradient: Adam's first update is 0 / (0 + eps) = 0
    engine.close()


@cuda
@pytest.mark.gpu
def test_gpu_only_step_measures_its_own_norm():
    """A step whose gradients are all GPU-stepped measures and clips with its own norm, not the previous step's
    (review #3)."""
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, 1, clip = 1.0)
    small = [p for p in model.parameters() if p.numel() < 4096]
    for p in small:
        p.grad = torch.full_like(p, 100.0)
    norm = float(wrapper.flush(1.0))
    want = math.sqrt(sum(p.numel() for p in small)) * 100.0
    assert abs(norm - want) <= 1e-3 * want, (norm, want)
    total = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in small))
    assert abs(total - 1.0) < 1e-2, total


@cuda
@pytest.mark.gpu
def test_checkpoint_without_owned_entries_resets_them():
    """A state dict without entries for the CPU weights starts them fresh, like stock AdamW (review #4)."""
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, 3, clip = 0.0)
    saved = opt.state_dict()
    owned_ids = [
        i
        for i, p in enumerate(q for g in opt.param_groups for q in g["params"])
        if id(p) in wrapper.owned
    ]
    for i in owned_ids:
        saved["state"].pop(i)
    opt.load_state_dict(saved)
    for s in wrapper.engine.slots.values():
        assert float(s.step) == 0 and not s.exp_avg.any() and not s.exp_avg_sq.any()
    wrapper.close()


@cuda
@pytest.mark.gpu
def test_load_with_unsupported_group_options_refuses():
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, 1, clip = 0.0)
    saved = opt.state_dict()
    for g in saved["param_groups"]:
        g["amsgrad"] = True
    with pytest.raises(RuntimeError, match = "does not reproduce"):
        opt.load_state_dict(saved)  # review #14
    wrapper.close()


@cuda
@pytest.mark.gpu
def test_resync_waits_for_the_copy_back():
    """Writing a master waits for the copy back still reading it (review #15, #18)."""
    m = _load()
    engine = _small_engine(m)
    p = torch.nn.Parameter(_bf16(4096))
    s = engine.slot(p)
    with torch.cuda.stream(engine.h2d):
        torch.cuda._sleep(200_000_000)
        event = torch.cuda.Event()
        event.record(engine.h2d)
    s.h2d_done = event
    engine.resync_master(p)
    assert event.query(), "the master was written while a copy back still read it"
    engine.close()


@cuda
@pytest.mark.gpu
def test_module_used_twice_is_not_owned():
    """A layer registered in two places gets two gradient callbacks per backward (review #16)."""
    m = _load()
    layer = torch.nn.Linear(128, 128).to("cuda", torch.bfloat16)
    model = torch.nn.Sequential(layer, torch.nn.GELU(), layer)
    opt = _optimizer(model)
    w = m.CpuOptimizerStep(opt, model = model, threads = 1)
    assert not w.owned and w.engine is None


@cuda
@pytest.mark.gpu
def test_clip_with_a_host_weight_in_the_optimizer():
    """An unowned CPU weight in the optimizer: norms meet on one device and its gradient is clipped on its own
    (review #20, #53)."""
    m = _load()
    model = _model()
    extra = torch.nn.Parameter(torch.ones(16, dtype = torch.bfloat16))
    groups = _groups(model)
    groups[1]["params"].append(extra)
    opt = torch.optim.AdamW(groups, lr = LR)
    w = m.CpuOptimizerStep(opt, max_grad_norm = 0.5, model = model, threads = 1)
    x, y = _batches(1)[0]
    _loss(model, x, y).backward()
    extra.grad = torch.full_like(extra, 10.0)
    norm = w.flush(0.5)
    assert torch.isfinite(norm) and float(extra.grad.float().abs().max()) < 10.0
    opt.step()
    w.close()


@cuda
@pytest.mark.gpu
def test_norm_only_query_keeps_the_limit():
    """max_norm = inf (a norm-only query) measures without clipping and keeps the configured limit (review #22)."""
    m = _load()
    model = _model()
    opt = _optimizer(model)
    w = m.CpuOptimizerStep(opt, max_grad_norm = 1.0, model = model, threads = 1)
    x, y = _batches(1)[0]
    _loss(model, x, y).backward()
    small = [p for p in model.parameters() if p.numel() < 4096]
    before = [p.grad.clone() for p in small]
    norm = w.flush(float("inf"))
    assert torch.isfinite(norm) and w.max_grad_norm == 1.0
    assert all(torch.equal(a, p.grad) for a, p in zip(before, small))
    opt.step()
    w.close()


@cuda
@pytest.mark.gpu
def test_saved_ids_follow_the_state_dict():
    """CPU entries use the ids of the dictionary being loaded or saved, not positions (review #23, #31)."""
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, 2, clip = 0.0)
    saved = opt.state_dict()
    shift = 40
    saved["state"] = {k + shift: v for k, v in saved["state"].items()}
    for g in saved["param_groups"]:
        g["params"] = [i + shift for i in g["params"]]
    for s in wrapper.engine.slots.values():
        s.step.zero_()
    opt.load_state_dict(saved)
    assert all(float(s.step) == 2 for s in wrapper.engine.slots.values())
    assert all(
        not opt.state.get(p) for p in wrapper.owned.values()
    )  # nothing left on the GPU optimizer
    again = opt.state_dict()
    assert set(again["state"]) == set(range(len(again["state"])))
    wrapper.close()


@cuda
@pytest.mark.gpu
def test_weight_written_on_the_gpu_reaches_the_master():
    """A model checkpoint load between steps is not undone by the next CPU update (review #25)."""
    m = _load()
    model = _model()
    opt = torch.optim.AdamW(_groups(model), lr = 0.0, fused = True)
    w = m.CpuOptimizerStep(opt, model = model, threads = 1)
    x, y = _batches(1)[0]
    _loss(model, x, y).backward()
    opt.step()
    opt.zero_grad(set_to_none = True)
    big = [p for p in model.parameters() if p.numel() >= 4096]
    with torch.no_grad():
        for p in big:
            p.fill_(0.5)
    _loss(model, x, y).backward()
    opt.step()
    torch.cuda.synchronize()
    assert all(bool((p == 0.5).all()) for p in big)  # lr 0: the weight stays what was loaded
    assert w.engine.master_resyncs == len(big)
    w.close()


@cuda
@pytest.mark.gpu
def test_host_buffers_ignore_the_default_device():
    """Moments and step are host tensors whatever the default device (review #27, #28, #37, #38, #39)."""
    m = _load()
    engine = _small_engine(m)
    p = torch.nn.Parameter(_bf16(4096))
    with torch.device("meta"):
        s = engine.slot(p)
    assert {t.device.type for t in (s.exp_avg, s.exp_avg_sq, s.step)} == {"cpu"}
    engine.close()


@cuda
@pytest.mark.gpu
def test_flush_without_gradients_returns_a_norm():
    m = _load()
    model = _model()
    opt = _optimizer(model)
    w = m.CpuOptimizerStep(opt, max_grad_norm = 1.0, model = model, threads = 1)
    norm = w.flush(1.0)
    assert torch.is_tensor(norm) and float(norm) == 0.0  # review #29
    w.close()


@cuda
@pytest.mark.gpu
def test_nonfinite_previous_norm_is_not_used():
    m = _load()
    model = _model()
    opt = _optimizer(model)
    w = m.CpuOptimizerStep(opt, max_grad_norm = 1.0, model = model, threads = 1)
    w._prev_total = torch.tensor(float("inf"), device = "cuda")
    w._prev_seen = torch.tensor(1.0, device = "cuda")
    w._seen = torch.tensor(4.0, device = "cuda")
    assert float(w._estimate()) == 4.0  # review #30
    w.close()


@cuda
@pytest.mark.gpu
def test_stock_load_bypass_is_adopted():
    """A state loaded through torch's Optimizer.load_state_dict directly (portable resume) moves into the CPU
    slots at the next step instead of being ignored (review #33)."""
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, 2, clip = 0.0)
    saved = opt.state_dict()
    for s in wrapper.engine.slots.values():
        s.step.zero_()
    torch.optim.Optimizer.load_state_dict(opt, saved)
    x, y = _batches(1)[0]
    _loss(model, x, y).backward()
    opt.step()
    torch.cuda.synchronize()
    assert wrapper.adopted_states == len(wrapper.owned)
    assert all(float(s.step) == 3 for s in wrapper.engine.slots.values())
    assert all(not opt.state.get(p) for p in wrapper.owned.values())
    wrapper.close()


@cuda
@pytest.mark.gpu
def test_abandoned_backward_is_reset_by_zero_grad():
    """A backward that raised after some weights were dispatched: zero_grad starts a fresh step (review #35)."""
    m = _load()
    model = _model()
    opt = _optimizer(model)
    w = m.CpuOptimizerStep(opt, model = model, threads = 1)
    x, y = _batches(1)[0]
    _loss(model, x, y).backward()
    assert w._dispatched
    opt.zero_grad(set_to_none = True)
    w.engine.wait_all()
    _loss(model, x, y).backward()  # no "handed to the CPU optimizer step twice"
    opt.step()
    w.close()


@cuda
@pytest.mark.gpu
def test_strided_weights_are_not_owned():
    m = _load()
    model = _model()
    weight = model[0].weight
    model[0].weight = torch.nn.Parameter(
        weight.detach().t().contiguous().t()
    )  # same shape, transposed strides
    opt = _optimizer(model)
    w = m.CpuOptimizerStep(opt, model = model, threads = 1)
    assert id(model[0].weight) not in w.owned  # review #42
    w.close()


@cuda
@pytest.mark.gpu
def test_step_async_rejects_bad_inputs_before_copying():
    m = _load()
    engine = _small_engine(m)
    a, b = torch.nn.Parameter(_bf16(4096)), torch.nn.Parameter(_bf16(4096))
    with pytest.raises(ValueError):
        engine.step_async([a], [], _hp())  # review #65
    sa, sb = engine.slot(a), engine.slot(b)
    before = sa.grad.clone()
    sb.busy = True
    with pytest.raises(RuntimeError, match = "twice"):
        engine.step_async([a, b], [_bf16(4096), _bf16(4096)], _hp())
    torch.cuda.synchronize()
    assert torch.equal(sa.grad, before) and not sa.busy  # review #72
    sb.busy = False
    engine.close()


@cuda
@pytest.mark.gpu
def test_sparse_gradient_refused():
    m = _load()
    model = _model()
    opt = _optimizer(model)
    w = m.CpuOptimizerStep(opt, model = model, threads = 1)
    p = next(iter(w.owned.values()))
    p.grad = torch.zeros_like(p).to_sparse()
    with pytest.raises(RuntimeError, match = "sparse"):
        w._ready(p)  # review #66
    p.grad = None
    w.close()


@cuda
@pytest.mark.gpu
def test_norm_accumulates_in_float32():
    m = _load()
    model = _model()
    opt = _optimizer(model)
    w = m.CpuOptimizerStep(opt, model = model, threads = 1)
    g = torch.full((4097,), 98.5, device = "cuda", dtype = torch.bfloat16)
    w._account([g], ["k"])
    want = float(g.float().norm()) ** 2
    assert abs(float(w._seen) - want) <= 1e-6 * want  # review #67: no bfloat16 norm
    w.close()


@cuda
@pytest.mark.gpu
def test_unset_seed_defaults():
    m = _load()
    engine = m.CpuStepEngine(threads = 1, seed = None)
    assert engine.seed == 3407  # review #68
    engine.close()


@cuda
@pytest.mark.gpu
def test_engine_leaves_the_training_rng_alone():
    m = _load()
    torch.manual_seed(5)
    want = torch.rand(3)
    torch.manual_seed(5)
    engine = (
        m.CpuStepEngine()
    )  # thread tuning on: measured on real steps, no random benchmark (review #54)
    p = torch.nn.Parameter(_bf16(4096))
    for _ in range(3):
        engine.step_async([p], [_bf16(4096)], _hp()).wait_into_gpu()
    assert torch.equal(
        torch.rand(3), want
    )  # the first draw after seeding: nothing else drew from the generator
    engine.close()


@cuda
@pytest.mark.gpu
def test_reinstall_retires_the_previous_step(monkeypatch):
    """A new optimizer (another train()) replaces the previous CPU step: its hooks go, one clip wrapper stays
    (review #8, #32, #51, #52)."""
    _zoo()
    m = _load()
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP", "1")
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS", "1")
    monkeypatch.delenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE", raising = False)
    model = _model()

    class Trainer:
        def create_scheduler(
            self,
            num_training_steps,
            optimizer = None,
        ):
            return None

    accelerator = types.SimpleNamespace(clip_grad_norm_ = lambda *a, **k: torch.tensor(0.0))
    accelerator.gradient_state = types.SimpleNamespace(sync_gradients = True)
    trainer = Trainer()
    trainer.model, trainer.accelerator = model, accelerator
    trainer.args = types.SimpleNamespace(max_grad_norm = 0.0, seed = 1, fp16 = False)
    m.install_cpu_optimizer_step(trainer)
    first = _optimizer(model)
    trainer.create_scheduler(1, optimizer = first)
    w1 = trainer._unsloth_cpu_optimizer_step
    assert w1.engine is not None and getattr(trainer, "_unsloth_updates_in_backward", False)
    clip = accelerator.clip_grad_norm_
    trainer.__dict__["_unsloth_token_budget_partial"] = True
    assert not w1.is_final()
    trainer.__dict__["_unsloth_token_budget_partial"] = False
    assert w1.is_final()
    second = _optimizer(model)
    trainer.create_scheduler(1, optimizer = second)
    w2 = trainer._unsloth_cpu_optimizer_step
    assert w2 is not w1 and not w1._handles and accelerator.clip_grad_norm_ is clip
    x, y = _batches(1)[0]
    _loss(model, x, y).backward()
    second.step()
    assert w1.hook_steps == 0 and w2.hook_steps == 2
    w2.close()


@cuda
@pytest.mark.gpu
def test_portable_resume_loads_cpu_moments_on_the_host():
    """A name-keyed (portable) resume keeps the CPU weights' moments on the host and puts them straight into their
    slots, instead of allocating them on the GPU until the first backward adopts them (Codex review on 083ee73d8)."""
    m = _load()
    sys.path.insert(0, str(ROOT / "tests" / "_shared"))
    from unsloth_models_loader import load_models_module

    portable = load_models_module("portable_resume")
    torch.manual_seed(0)
    model = torch.nn.Sequential(*[torch.nn.Linear(1024, 1024, bias = False) for _ in range(4)]).to(
        "cuda", torch.bfloat16
    )
    source = torch.optim.AdamW(model.parameters(), lr = 1e-3)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    source.step()
    named = portable.as_named_state(model, source, source.state_dict())
    cpu = lambda v: v.cpu().clone() if torch.is_tensor(v) else v
    saved = {
        "state": {n: {k: cpu(v) for k, v in e.items()} for n, e in named["state"].items()},
        "param_groups": named["param_groups"],
    }
    for p in model.parameters():
        p.grad = None
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3)
    w = m.CpuOptimizerStep(optimizer, model = model, threads = 1)
    assert len(w.owned) == 4
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    portable.portable_load_optimizer(model, optimizer, saved)
    torch.cuda.synchronize()
    # Every moment on the device first would be 4 x 2 x 2 MiB.
    assert torch.cuda.max_memory_allocated() - base < 1 << 20
    assert all(not optimizer.state.get(p) for p in model.parameters())
    name, p = next(iter(model.named_parameters()))
    s = w.engine.slots[id(p)]
    assert torch.equal(s.exp_avg, saved["state"][name]["exp_avg"]) and float(s.step) == 1
    w.close()
