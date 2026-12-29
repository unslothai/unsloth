# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
    # Load by path: importing unsloth needs a GPU stack; its relative import resolves via the stub package.
    pkg = types.ModuleType("_g163_opt")
    pkg.__path__ = [str(PATH.parent)]
    sys.modules.setdefault("_g163_opt", pkg)
    spec = importlib.util.spec_from_file_location("_g163_opt.cpu_offload_step", PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_ROCM = bool(getattr(torch.version, "hip", None)) or "rocm" in str(torch.__version__).lower()
cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or _ROCM, reason = "needs CUDA (the CPU step refuses ROCm)"
)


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
    assert PATH.exists(), "optimizers/cpu_offload_step.py is missing"
    m = _load()
    trainer = types.SimpleNamespace(create_scheduler = lambda *a, **k: "sched")
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP", raising = False)
    assert m.install_cpu_optimizer_step(trainer) is False
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP", "1")
    assert m.install_cpu_optimizer_step(trainer) is True
    assert getattr(trainer.create_scheduler, "_unsloth_cpu_step", False)
    assert m.install_cpu_optimizer_step(trainer) is True
    src = (ROOT / "unsloth" / "models" / "_utils.py").read_text(encoding = "utf-8")
    assert "install_cpu_optimizer_step" in src


def test_kinds_and_settings(monkeypatch):
    m = _load()
    w = torch.nn.Parameter(torch.zeros(4))
    assert (
        m.adam_kind(torch.optim.AdamW([w]), {"betas": (0.9, 0.99), "weight_decay": 0.1, "lr": 1e-3})
        == "adamw"
    )
    adam = torch.optim.Adam([w], weight_decay = 0.1)
    assert m.adam_kind(adam, adam.param_groups[0]) == "adam"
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
    # Fake a CUDA build on ROCm hosts too; the "rocm" case restores the tag.
    monkeypatch.setattr(m.torch.version, "hip", None)
    monkeypatch.setattr(m.torch, "__version__", "2.11.0+cu128")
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
    assert m._blocker(trainer, optimizer) is None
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
    assert m._world_size() == 1
    for value, want in (("0", None), ("\u00b2", None), ("3", 3), ("", None), ("-2", None)):
        monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS", value)
        assert m._thread_override() == want, value
        m.cpu_step_threads()


def test_device_hyperparameters_are_not_owned():
    m = _load()
    w = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW([w])
    assert m.adam_kind(opt, dict(opt.param_groups[0], capturable = True)) is None
    meta_lr = torch.zeros((), device = "meta")
    assert m.adam_kind(opt, dict(opt.param_groups[0], lr = meta_lr)) is None


def _host_engine(m, zoo):
    """The engine's host step without its CUDA streams and worker (slot() and _step_grad() only)."""
    import threading

    e = object.__new__(m.CpuStepEngine)
    e._zoo, e.slots, e.acc_dtype, e.seed = zoo, {}, None, 3407
    e._zoo_shim, e._cond, e._error = m._ZooOptimizer(), threading.Condition(), None
    e.moment_dtype = m._moment_dtype(zoo)
    e.sr_native_updates = e.sr_eager_updates = e.updates = e.lowmem_updates = 0
    return e


@native_and_eager
def test_variance_decays_on_the_host(monkeypatch, native):
    """Round to nearest froze bfloat16 moments (0.999 * v rounds to v); float32, bfloat16 and 8-bit must decay."""
    zoo = _zoo()
    if not getattr(zoo, "FLOAT32_MOMENTS", False):
        pytest.skip(reason = "needs unsloth_zoo with FLOAT32_MOMENTS (unsloth-zoo PR 3114)")
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", native)
    _native_or_skip(native)
    m = _load()
    hp = dict(lr = 1e-6, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)
    for keep, dtype in (("", torch.float32), ("bfloat16", torch.bfloat16), ("8bit", m.Q8)):
        monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", keep)
        e = _host_engine(m, zoo)
        s = e.slot(torch.randn(1 << 16, dtype = torch.bfloat16))
        assert m._moment_dtype_of(s.exp_avg) == m._moment_dtype_of(s.exp_avg_sq) == dtype
        m._load_moment(
            s.exp_avg_sq, "exp_avg_sq", {"exp_avg_sq": torch.ones(1 << 16)}, s.master.shape
        )
        nat, grad = m._native(), torch.zeros(1 << 16, dtype = torch.bfloat16)
        for _ in range(1000):
            e._step_grad(s, grad, hp, None, nat)
        counted = {
            "": e.sr_native_updates if native == "1" else e.sr_eager_updates,
            "bfloat16": e.lowmem_updates,
            "8bit": e.lowmem_updates,
        }[keep]
        assert counted == 1000, keep
        v = e.state_of(s)
        v = (
            m._q8_values(v["exp_avg_sq"], v["exp_avg_sq_absmax"], False)
            if keep == "8bit"
            else v["exp_avg_sq"].float()
        )
        assert abs(v.mean().item() - 0.999**1000) < 2e-3, (keep, v.mean().item())
    # a bfloat16 checkpoint (older Unsloth) resumes into float32 moments
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", "")
    e = _host_engine(m, zoo)
    saved = dict(
        step = torch.tensor(7.0),
        exp_avg = torch.full((4096,), 0.5, dtype = torch.bfloat16),
        exp_avg_sq = torch.full((4096,), 0.25, dtype = torch.bfloat16),
    )
    s = e.slot(torch.randn(4096, dtype = torch.bfloat16), saved)
    assert (
        s.exp_avg_sq.dtype == torch.float32
        and bool((s.exp_avg_sq == 0.25).all())
        and float(s.step) == 7.0
    )
    # a slot holding bfloat16 moments is upcast by the next load
    e.moment_dtype = torch.bfloat16
    s = e.slot(torch.randn(4096, dtype = torch.bfloat16))
    e.moment_dtype = torch.float32
    e.load_state(s, saved)
    assert s.exp_avg.dtype == s.exp_avg_sq.dtype == torch.float32 and bool((s.exp_avg == 0.5).all())
    e.moment_dtype = m.Q8
    s = e.slot(torch.randn(4096, dtype = torch.bfloat16), saved)
    q = e.state_of(s)
    assert q["exp_avg"].dtype == torch.uint8 and q["exp_avg_absmax"].dtype == torch.float32
    s2 = e.slot(torch.randn(4096, dtype = torch.bfloat16))
    e.load_state(s2, q)
    assert torch.equal(s2.exp_avg[0], s.exp_avg[0]) and torch.equal(
        s2.exp_avg_sq[1], s.exp_avg_sq[1]
    )
    e.moment_dtype = torch.float32
    s3 = e.slot(torch.randn(4096, dtype = torch.bfloat16))
    e.load_state(s3, q)
    assert s3.exp_avg.dtype == torch.float32
    assert torch.allclose(s3.exp_avg, torch.full((4096,), 0.5), rtol = 0.02)
    assert torch.allclose(s3.exp_avg_sq, torch.full((4096,), 0.25), rtol = 0.02)
    cast = {k: v if k == "step" else v.to(torch.bfloat16) for k, v in q.items()}
    s4 = e.slot(torch.randn(4096, dtype = torch.bfloat16))
    e.load_state(s4, cast)
    assert torch.allclose(s4.exp_avg, torch.full((4096,), 0.5), rtol = 0.02)
    assert torch.allclose(s4.exp_avg_sq, torch.full((4096,), 0.25), rtol = 0.02)
    f = m.float_moments(q)
    assert set(f) == {"step", "exp_avg", "exp_avg_sq"} and f["exp_avg"].dtype == torch.float32
    assert torch.allclose(f["exp_avg_sq"], torch.full((4096,), 0.25), rtol = 0.02)
    assert m.float_moments(saved) is saved


def test_float32_moments_only_when_they_fit(monkeypatch):
    m = _load()

    class Zoo:
        FLOAT32_MOMENTS = True

    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", raising = False)
    monkeypatch.setattr(m, "_host_available", lambda: 8 << 30)
    assert m._moment_dtype(Zoo(), 1 << 20) == torch.float32
    assert m._moment_dtype(Zoo(), 1 << 30) == m.Q8
    assert m._moment_dtype(object(), 1 << 20) == m.Q8
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", "bf16")
    assert m._moment_dtype(Zoo(), 1 << 20) == torch.bfloat16
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", "8bit")
    assert m._moment_dtype(Zoo(), 1 << 20) == m.Q8
    monkeypatch.setattr(m, "_host_available", lambda: None)
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS")
    assert m._moment_dtype(Zoo(), 1 << 30) == torch.float32


def test_auto_fit_installer_always_runs():
    src = (ROOT / "unsloth" / "models" / "_utils.py").read_text(encoding = "utf-8")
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


def _reference_moments(zoo, cpu_opt, masters):
    """The CPU step's moments are float32 with a zoo that takes them: start the reference's so too."""
    if _load()._moment_dtype(zoo) == torch.float32:
        for q in masters:
            cpu_opt.state[q] = dict(
                step = torch.zeros(()), exp_avg = torch.zeros(q.shape), exp_avg_sq = torch.zeros(q.shape)
            )


def _run_reference(
    m,
    steps,
    clip,
    ga = 1,
):
    """Reference: the same updates by hand, large masters via zoo's CPU SR AdamW, the rest on the GPU optimizer."""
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
    _reference_moments(zoo, cpu_opt, masters)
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
    assert len(wrapper.owned) == 2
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
        assert _same(a, b)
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
    moments = m._moment_dtype(m._zoo_sr())
    assert all(i in saved["state"] and saved["state"][i]["exp_avg"].dtype == moments for i in big)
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
    for a, b in zip(resumed.parameters(), full.parameters()):
        assert _same(a, b)
    assert w2.hook_steps == 6


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("route", ["wrapped", "stock_first"])
def test_resume_keeps_float32_moments_decaying(route):
    """A resume keeps float32 host moments, so v still decays; stock_first: torch's own load casts the moments to
    bfloat16 before the CPU step is installed, and adopting them upcasts them again."""
    m = _load()
    if m._moment_dtype(m._zoo_sr()) != torch.float32:
        pytest.skip(
            reason = "needs unsloth_zoo FLOAT32_MOMENTS and no UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS=bfloat16"
        )
    model, opt, wrapper, _ = _run_cpu_step(m, 3, clip = 0.0)
    saved = opt.state_dict()
    weights = [p.detach().clone() for p in model.parameters()]
    wrapper.close()
    resumed = _model()
    with torch.no_grad():
        for p, w in zip(resumed.parameters(), weights):
            p.copy_(w)
    opt2 = _optimizer(resumed)
    if route == "stock_first":
        opt2.load_state_dict(saved)
        assert any(s["exp_avg_sq"].dtype == torch.bfloat16 for s in opt2.state.values())
    w2 = m.CpuOptimizerStep(opt2, model = resumed, threads = 2, seed = SEED)
    if route == "wrapped":
        opt2.load_state_dict(saved)
    for g in opt2.param_groups:
        g["betas"] = (0.9, 0.999)  # bfloat16 v would not move at all
    x, y = _batches(1)[0]

    def zero_step():
        (_loss(resumed, x, y) * 0).backward()
        opt2.step()
        opt2.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        w2.engine.wait_all()

    zero_step()  # adopts a stock-loaded state
    slots = list(w2.engine.slots.values())
    assert slots and all(s.exp_avg_sq.dtype == s.exp_avg.dtype == torch.float32 for s in slots)
    v0 = sum(s.exp_avg_sq.double().sum().item() for s in slots)
    assert v0 > 0
    for _ in range(50):
        zero_step()
    v1 = sum(s.exp_avg_sq.double().sum().item() for s in slots)
    assert abs(v1 / v0 - 0.999**50) < 1e-3, v1 / v0
    w2.close()


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("route", ["wrapped", "stock_first"])
def test_resume_keeps_8bit_moments_decaying(monkeypatch, route):
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", "8bit")
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, 3, clip = 0.0)
    saved = opt.state_dict()
    weights = [p.detach().clone() for p in model.parameters()]
    wrapper.close()
    resumed = _model()
    with torch.no_grad():
        for p, w in zip(resumed.parameters(), weights):
            p.copy_(w)
    opt2 = _optimizer(resumed)
    if route == "stock_first":
        opt2.load_state_dict(saved)
    w2 = m.CpuOptimizerStep(opt2, model = resumed, threads = 2, seed = SEED)
    if route == "wrapped":
        opt2.load_state_dict(saved)
    for g in opt2.param_groups:
        g["betas"] = (0.9, 0.999)
    x, y = _batches(1)[0]

    def v_sum():
        return sum(
            m._q8_values(*s.exp_avg_sq, False).double().sum().item()
            for s in w2.engine.slots.values()
        )

    def zero_step():
        (_loss(resumed, x, y) * 0).backward()
        opt2.step()
        opt2.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        w2.engine.wait_all()

    zero_step()
    slots = list(w2.engine.slots.values())
    assert slots and all(isinstance(s.exp_avg_sq, tuple) for s in slots)
    v0 = v_sum()
    assert 0 < v0 < sum(s.master.numel() for s in slots)  # codes read as moments: mean v near 100
    for _ in range(50):
        zero_step()
    assert abs(v_sum() / v0 - 0.999**50) < 5e-3, v_sum() / v0
    w2.close()


@cuda
@pytest.mark.gpu
def test_reads_live_groups_after_rebuild():
    # A trainer may rebuild param_groups: the wrapper must read the live dicts the LR scheduler writes.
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
    _reference_moments(zoo, ref, [q])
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
    # Dropped after step_async: its memory must outlive the copy (a stalled copy exposes a missing record_stream).
    m = _load()
    engine = m.CpuStepEngine(threads = 1)
    p = torch.nn.Parameter(torch.randn(8192, device = "cuda", dtype = torch.bfloat16))
    hp = dict(kind = "adamw", lr = 0.0, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)
    engine.slot(p)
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
    for _ in range(1 + len(counts)):
        grad = torch.randn(8192, device = "cuda", dtype = torch.bfloat16)
        engine.step_async([p], [grad], hp).wait_into_gpu()
    assert sorted(engine.thread_rates) == sorted(counts), engine.thread_rates
    assert engine.threads in engine.thread_rates
    route = engine.sr_native_updates if native == "1" else engine.sr_eager_updates
    assert route == 1 + len(counts)
    assert m.CpuStepEngine(threads = 3).threads == 3


def test_native_sr_step_on_a_worker_thread_is_bitwise():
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
        assert not trainer.optimizer._optimizer_step_pre_hooks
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
    """No forward pre hook (whole-model compile reached its lock); close() undoes every override and the worker."""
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
def test_worker_drops_its_job_and_the_exit_hook_joins_it():
    # The exit hook (the finalizer) used to only wake the daemon worker, which then freed the last job's CUDA
    # events while Python finalized: torch released the GIL there and the process aborted (exit code 134).
    import time
    import weakref

    m = _load()
    engine = _small_engine(m)
    put, events = engine._queue.put, []

    def record(item):
        if item is not None:
            events.extend(weakref.ref(x) for x in item if isinstance(x, torch.cuda.Event))
        put(item)

    engine._queue.put = record
    p = torch.nn.Parameter(_bf16(4096))
    engine.step_async([p], [_bf16(4096)], _hp()).wait_into_gpu()
    assert events
    deadline = time.monotonic() + 10
    while any(r() is not None for r in events) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert all(r() is None for r in events)
    thread = engine._thread
    engine._finalizer()  # what runs at exit
    assert not thread.is_alive()
    events.clear()


@cuda
@pytest.mark.gpu
def test_zero_clip_coefficient_is_applied_not_divided():
    m = _load()
    engine = _small_engine(m)
    p = torch.nn.Parameter(_bf16(4096))
    before = p.detach().clone()
    engine.step_async([p], [_bf16(4096)], _hp(), torch.zeros((), device = "cuda")).wait_into_gpu()
    engine.wait_all()
    assert _same(p, before)
    engine.close()


@cuda
@pytest.mark.gpu
def test_gpu_only_step_measures_its_own_norm():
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
        opt.load_state_dict(saved)
    wrapper.close()


@cuda
@pytest.mark.gpu
def test_resync_waits_for_the_copy_back():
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
    """A layer registered in two places gets two gradient callbacks per backward."""
    m = _load()
    layer = torch.nn.Linear(128, 128).to("cuda", torch.bfloat16)
    model = torch.nn.Sequential(layer, torch.nn.GELU(), layer)
    opt = _optimizer(model)
    w = m.CpuOptimizerStep(opt, model = model, threads = 1)
    assert not w.owned and w.engine is None


@cuda
@pytest.mark.gpu
def test_clip_with_a_host_weight_in_the_optimizer():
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
    """CPU entries use the ids of the dictionary being loaded or saved, not positions."""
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
    assert all(not opt.state.get(p) for p in wrapper.owned.values())
    again = opt.state_dict()
    assert set(again["state"]) == set(range(len(again["state"])))
    wrapper.close()


@cuda
@pytest.mark.gpu
def test_weight_written_on_the_gpu_reaches_the_master():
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
    assert all(bool((p == 0.5).all()) for p in big)
    assert w.engine.master_resyncs == len(big)
    w.close()


@cuda
@pytest.mark.gpu
def test_host_buffers_ignore_the_default_device():
    m = _load()
    engine = _small_engine(m)
    p = torch.nn.Parameter(_bf16(4096))
    with torch.device("meta"):
        s = engine.slot(p)
    assert {t.device.type for t in (s.exp_avg, s.exp_avg_sq, s.step)} == {"cpu"}
    engine.close()


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("pin_state", ["0", "1"])
def test_8bit_moments_are_host_state(monkeypatch, pin_state):
    _zoo()
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", "8bit")
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_PIN_STATE", pin_state)
    m = _load()
    engine = m.CpuStepEngine(threads = 2)
    p = torch.nn.Parameter(torch.randn(3 * 4096, device = "cuda", dtype = torch.bfloat16))
    with torch.device("meta"):
        s = engine.slot(p)
    moments = (*s.exp_avg, *s.exp_avg_sq)
    assert {t.device.type for t in moments} == {"cpu"}
    assert all(t.is_pinned() == (pin_state == "1") for t in moments)
    engine.close()


@cuda
@pytest.mark.gpu
def test_flush_without_gradients_returns_a_norm():
    m = _load()
    model = _model()
    opt = _optimizer(model)
    w = m.CpuOptimizerStep(opt, max_grad_norm = 1.0, model = model, threads = 1)
    norm = w.flush(1.0)
    assert torch.is_tensor(norm) and float(norm) == 0.0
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
    assert float(w._estimate()) == 4.0
    w.close()


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("moments", ["", "8bit"])
def test_stock_load_bypass_is_adopted(monkeypatch, moments):
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", moments)
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, 2, clip = 0.0)
    saved = opt.state_dict()
    before = {
        k: [t.clone() for t in getattr(s, key)]
        for k, s in wrapper.engine.slots.items()
        for key in ("exp_avg",)
        if moments
    }
    for s in wrapper.engine.slots.values():
        s.step.zero_()
    torch.optim.Optimizer.load_state_dict(opt, saved)
    if moments:
        for p in wrapper.owned.values():
            wrapper._adopt(p)
        for k, s in wrapper.engine.slots.items():
            assert isinstance(s.exp_avg, tuple)
            assert all(torch.equal(a, b) for a, b in zip(s.exp_avg, before[k]))
            assert float(s.step) == 2
        wrapper.adopted_states = 0
        torch.optim.Optimizer.load_state_dict(opt, saved)
        for s in wrapper.engine.slots.values():
            s.step.zero_()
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
    assert id(model[0].weight) not in w.owned
    w.close()


@cuda
@pytest.mark.gpu
def test_step_async_rejects_bad_inputs_before_copying():
    m = _load()
    engine = _small_engine(m)
    a, b = torch.nn.Parameter(_bf16(4096)), torch.nn.Parameter(_bf16(4096))
    with pytest.raises(ValueError):
        engine.step_async([a], [], _hp())
    sa, sb = engine.slot(a), engine.slot(b)
    before = sa.grad.clone()
    sb.busy = True
    with pytest.raises(RuntimeError, match = "twice"):
        engine.step_async([a, b], [_bf16(4096), _bf16(4096)], _hp())
    torch.cuda.synchronize()
    assert torch.equal(sa.grad, before) and not sa.busy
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
        w._ready(p)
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
    assert abs(float(w._seen) - want) <= 1e-6 * want
    w.close()


@cuda
@pytest.mark.gpu
def test_unset_seed_defaults():
    m = _load()
    engine = m.CpuStepEngine(threads = 1, seed = None)
    assert engine.seed == 3407
    engine.close()


@cuda
@pytest.mark.gpu
def test_engine_leaves_the_training_rng_alone():
    m = _load()
    torch.manual_seed(5)
    want = torch.rand(3)
    torch.manual_seed(5)
    engine = m.CpuStepEngine()  # thread tuning on: measured on real steps, no random benchmark
    p = torch.nn.Parameter(_bf16(4096))
    for _ in range(3):
        engine.step_async([p], [_bf16(4096)], _hp()).wait_into_gpu()
    assert torch.equal(torch.rand(3), want)
    engine.close()


@cuda
@pytest.mark.gpu
def test_reinstall_retires_the_previous_step(monkeypatch):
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
    assert (
        torch.equal(s.exp_avg, saved["state"][name]["exp_avg"].to(s.exp_avg.dtype))
        and float(s.step) == 1
    )
    w.close()


# Gradient accumulation offload: each micro-batch's gradient goes to a host accumulator and is freed on the GPU.


def _run_ga_offload(
    m,
    steps,
    clip,
    ga,
    dtype = torch.float32,
    model = None,
    data = None,
    check_freed = True,
):
    model = model if model is not None else _model()
    opt = _optimizer(model)
    final = {"v": True}
    wrapper = m.CpuOptimizerStep(
        opt,
        max_grad_norm = clip,
        is_final = lambda: final["v"],
        model = model,
        threads = 2,
        seed = SEED,
        accumulate = True,
        accumulator_dtype = dtype,
    )
    data = data if data is not None else _batches(steps * ga)
    norms = []
    for s in range(steps):
        for k in range(ga):
            final["v"] = k == ga - 1
            x, y = data[s * ga + k]
            _loss(model, x, y, ga).backward()
            if check_freed:
                assert all(p.grad is None for p in wrapper.owned.values())
        if clip > 0:
            norms.append(float(wrapper.flush(clip)))
        opt.step()
        opt.zero_grad(set_to_none = True)
    torch.cuda.synchronize()
    return model, opt, wrapper, norms


def _run_reference_fp32_acc(steps, clip, ga):
    """Standard gradient accumulation with float32 gradients for the large weights (summed in micro-batch order,
    rounded to bfloat16 once), stepped by zoo's CPU SR AdamW; the small weights accumulate on the GPU as usual."""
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
    _reference_moments(zoo, cpu_opt, masters)
    assert zoo.enable_cpu_bf16_stochastic_rounding(cpu_opt, seed = SEED)
    data = _batches(steps * ga)
    norms = []
    for s in range(steps):
        acc = [None] * len(big)
        for k in range(ga):
            x, y = data[s * ga + k]
            _loss(model, x, y, ga).backward()
            for i, (p, _) in enumerate(big):
                g = p.grad.detach().cpu().float()
                acc[i] = g if acc[i] is None else acc[i].add_(g)
                p.grad = None
        small = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
        total = sum(float(torch.linalg.vector_norm(a, dtype = torch.float32)) ** 2 for a in acc)
        total += float(
            torch.stack(
                [
                    n * n
                    for n in torch._foreach_norm([p.grad for p in small], 2, dtype = torch.float32)
                ]
            ).sum()
        )
        norms.append(math.sqrt(total))
        c = min(1.0, clip / (math.sqrt(total) + 1e-6)) if clip > 0 else 1.0
        cpu_opt.grad_scale = torch.tensor(1.0 / c, dtype = torch.float32) if c != 1.0 else None
        for q, a in zip(masters, acc):
            q.grad = a.to(torch.bfloat16)
        cpu_opt.step()
        if c != 1.0:
            torch._foreach_mul_([p.grad for p in small], c)
        opt.step()
        with torch.no_grad():
            for q, (p, _) in zip(masters, big):
                p.copy_(q.detach().to("cuda"))
        opt.zero_grad(set_to_none = True)
    return model, norms


@cuda
@pytest.mark.gpu
@native_and_eager
def test_ga_offload_bfloat16_is_bitwise_standard_accumulation(monkeypatch, native):
    # bfloat16 host accumulation adds in the order and rounding of autograd's GPU accumulation: bitwise.
    _zoo()
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", native)
    _native_or_skip(native)
    m = _load()
    model, opt, wrapper, _ = _run_ga_offload(m, 4, 0.0, 4, dtype = torch.bfloat16)
    ref, *_ = _run_reference(m, 4, clip = 0.0, ga = 4)
    kept, _, kept_wrapper, _ = _run_cpu_step(
        m, 4, clip = 0.0, ga = 4
    )  # today's path: gradients on the GPU
    engine = wrapper.engine
    assert (
        engine.acc_adds == 4 * 4 * 2 and engine.acc_steps == 4 * 2 and wrapper.hook_steps == 4 * 2
    )
    assert (
        engine.acc_direct == 4 * 2
    )  # each step's first micro-batch lands in the accumulator itself
    assert kept_wrapper.engine.acc_adds == 0
    route = engine.sr_native_updates if native == "1" else engine.sr_eager_updates
    assert route == 8
    for a, b, c in zip(model.parameters(), ref.parameters(), kept.parameters()):
        assert _same(a, b) and _same(a, c)


@cuda
@pytest.mark.gpu
def test_ga_offload_float32_is_bitwise_float32_accumulation():
    m = _load()
    model, opt, wrapper, _ = _run_ga_offload(m, 4, 0.0, 4)
    ref, _ = _run_reference_fp32_acc(4, 0.0, 4)
    assert wrapper.engine.acc_dtype == torch.float32 and wrapper.engine.acc_steps == 8
    assert all(
        s.grad is None and s.acc.dtype == torch.float32 for s in wrapper.engine.slots.values()
    )
    for a, b in zip(model.parameters(), ref.parameters()):
        assert _same(a, b)


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids = ["fp32", "bf16"])
def test_ga_offload_clips_the_accumulated_gradient(dtype):
    # The first step clips with the exact norm of the accumulated gradients (bitwise vs the reference); later
    # steps estimate it during backward like the GA = 1 path, and every flush returns the exact norm.
    m = _load()
    one, _, w1, n1 = _run_ga_offload(m, 1, 0.05, 4, dtype = dtype)
    if dtype == torch.float32:
        ref, ref_norms = _run_reference_fp32_acc(1, 0.05, 4)
    else:
        ref, *_, ref_norms = _run_reference(m, 1, clip = 0.05, ga = 4)
    assert ref_norms[0] > 0.05 * 2, "the clip is not active: this check would prove nothing"
    for a, b in zip(one.parameters(), ref.parameters()):
        assert _same(a, b)
    assert abs(n1[0] - ref_norms[0]) <= 1e-5 * ref_norms[0]
    assert w1.engine.acc_steps == 2 and w1.hook_steps == 2  # stepped at optimizer.step()
    model, _, w, norms = _run_ga_offload(m, 6, 0.05, 4, dtype = dtype)
    if dtype == torch.float32:
        _, ref6 = _run_reference_fp32_acc(6, 0.05, 4)
        assert all(abs(a - b) <= 1e-2 * b for a, b in zip(norms, ref6)), (norms, ref6)
    assert w.engine.acc_steps == 12 and w.engine.updates == 12
    assert all(torch.isfinite(p).all() for p in model.parameters())


def _f32_model(seed = 0):
    """bfloat16 weights computed in float64: every row is independent, so a batch split in micro-batches changes only
    how the weight gradients are rounded (to bfloat16, per micro-batch or once)."""

    class Lin(torch.nn.Linear):
        def forward(self, x):
            return torch.nn.functional.linear(x.double(), self.weight.double(), self.bias.double())

    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        Lin(64, 128), torch.nn.GELU(), Lin(128, 96), torch.nn.GELU(), Lin(96, 32)
    )
    return model.to("cuda", torch.bfloat16)


def _token_batches(
    steps,
    ga,
    rows = 16,
):
    """Uneven micro-batches: the loss is a sum over rows normalized by the rows in the whole step (num_items_in_batch)."""
    g = torch.Generator().manual_seed(2)
    out = []
    for _ in range(steps):
        sizes = [rows // ga + (k - ga // 2) for k in range(ga)]  # e.g. 2, 3, 4, 5 rows
        for n in sizes:
            out.append(
                (
                    torch.randn(n, 64, generator = g).to("cuda"),
                    torch.randn(n, 32, generator = g).to("cuda"),
                )
            )
    return out


def _bf16_ulp(t):
    t = t.float().abs()
    return torch.where(
        t > 0,
        torch.exp2(torch.floor(torch.log2(t.clamp_min(1e-30))) - 7),
        torch.full_like(t, 2.0**-133),
    )


@cuda
@pytest.mark.gpu
def test_ga4_equals_ga1_with_4x_batch_within_rounding():
    """GA 4 (micro-batches of 2..5 rows, loss / num_items_in_batch) vs GA 1 on the same 14 rows at once.
    Derived bound per element of the gradient that reaches the step: each micro-batch gradient is rounded to bfloat16
    (unit roundoff 2^-8 each), the float32 sum is rounded once more, the GA 1 gradient once: so
    |G4 - G1| <= 2^-8 * sum_k |g_k| + ulp(G1) (the float64 forward's own error is far below that). One AdamW step moves a
    weight by at most lr * (1 + wd * |w|) (|m / sqrt(v)| = 1 on the first step) plus under one bfloat16 spacing of
    stochastic rounding, so the two runs' weights differ by at most twice that."""
    _zoo()
    m = _load()
    ga, lr, wd = 4, 1e-5, 0.05
    data = _token_batches(1, ga)
    num = sum(int(x.shape[0]) for x, _ in data)

    def loss_of(model, x, y):
        return (model(x) - y.double()).pow(2).sum() / num

    def train(accumulate):
        model = _f32_model()
        opt = torch.optim.AdamW(_groups(model), lr = lr, betas = (0.9, 0.99), eps = 1e-8, fused = True)
        final = {"v": True}
        w = m.CpuOptimizerStep(
            opt,
            is_final = lambda: final["v"],
            model = model,
            threads = 2,
            seed = SEED,
            accumulate = accumulate,
            accumulator_dtype = torch.float32 if accumulate else None,
        )
        total, accs = 0.0, None
        if accumulate:
            for k, (x, y) in enumerate(data):
                final["v"] = k == ga - 1
                loss = loss_of(model, x, y)
                loss.backward()
                total += float(loss.detach())
            w.engine.wait_all()
            accs = [w.engine.slots[id(p)].acc.clone() for p in w.owned.values()]
        else:
            loss = loss_of(model, torch.cat([c[0] for c in data]), torch.cat([c[1] for c in data]))
            loss.backward()
            total = float(loss)
        opt.step()
        opt.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        return model, w, accs, total

    ga4, w4, accs, loss4 = train(True)
    ga1, w1, _, loss1 = train(False)
    assert w4.engine.acc_adds == ga * len(w4.owned) == 8 and w1.engine.acc_adds == 0
    assert abs(loss4 - loss1) <= 1e-12 * abs(loss1)
    # The accumulated gradient against the GA 1 gradient, from the same starting weights.
    model = _f32_model()
    loss_of(model, torch.cat([c[0] for c in data]), torch.cat([c[1] for c in data])).backward()
    big = [p for p in model.parameters() if p.numel() >= 4096]
    g1 = [p.grad.float().cpu() for p in big]
    parts = []
    for cx, cy in data:
        model.zero_grad(set_to_none = True)
        loss_of(model, cx, cy).backward()
        parts.append([p.grad.float().abs().cpu() for p in big])
    assert len(accs) == len(g1) == 2
    for i, (acc, want) in enumerate(zip(accs, g1)):
        bound = 2.0**-8 * sum(part[i] for part in parts) + _bf16_ulp(want)
        got = acc.to(torch.bfloat16).float()
        assert bool(((got - want).abs() <= bound).all()), float(((got - want).abs() - bound).max())
    for a, b in zip(ga1.parameters(), ga4.parameters()):
        if a.numel() < 4096:
            continue
        step = lr * (1 + wd * a.float().abs())
        bound = 2 * (step + _bf16_ulp(a.float().abs() + step))
        assert bool(((a.float() - b.float()).abs() <= bound).all())


@cuda
@pytest.mark.gpu
def test_ga_offload_frees_gpu_gradients_between_micro_batches():
    m = _load()
    torch.manual_seed(0)
    model = torch.nn.Sequential(*[torch.nn.Linear(2048, 2048, bias = False) for _ in range(4)]).to(
        "cuda", torch.bfloat16
    )
    grads = sum(p.numel() * 2 for p in model.parameters())
    x = torch.randn(4, 2048, device = "cuda", dtype = torch.bfloat16)

    def peak(accumulate):
        opt = torch.optim.AdamW(model.parameters(), lr = 1e-4)
        final = {"v": False}
        w = m.CpuOptimizerStep(
            opt, is_final = lambda: final["v"], model = model, threads = 1, accumulate = accumulate
        )
        for k in range(3):
            final["v"] = k == 2
            model(x).float().pow(2).mean().backward()
            torch.cuda.synchronize()
            if k == 1:
                held = torch.cuda.memory_allocated()
        opt.step()
        opt.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        w.close()
        return held

    kept, freed = peak(False), peak(True)
    assert kept - freed >= grads * 0.95, (kept, freed, grads)


@cuda
@pytest.mark.gpu
def test_ga_offload_resume_matches_uninterrupted():
    m = _load()
    data = _batches(6 * 4)
    full, *_ = _run_ga_offload(m, 6, 0.0, 4, data = data)
    model, opt, wrapper, _ = _run_ga_offload(m, 3, 0.0, 4, data = data)
    saved = opt.state_dict()
    weights = [p.detach().clone() for p in model.parameters()]
    wrapper.close()
    resumed = _model()
    with torch.no_grad():
        for p, w in zip(resumed.parameters(), weights):
            p.copy_(w)
    opt2 = _optimizer(resumed)
    final = {"v": True}
    w2 = m.CpuOptimizerStep(
        opt2,
        is_final = lambda: final["v"],
        model = resumed,
        threads = 2,
        seed = SEED,
        accumulate = True,
        accumulator_dtype = torch.float32,
    )
    opt2.load_state_dict(saved)
    for s in range(3, 6):
        for k in range(4):
            final["v"] = k == 3
            x, y = data[s * 4 + k]
            _loss(resumed, x, y, 4).backward()
        opt2.step()
        opt2.zero_grad(set_to_none = True)
    torch.cuda.synchronize()
    for a, b in zip(resumed.parameters(), full.parameters()):
        assert _same(a, b)
    assert w2.engine.acc_steps == 3 * 2


@cuda
@pytest.mark.gpu
def test_ga_offload_abandoned_accumulation_is_reset_by_zero_grad():
    m = _load()
    data = _batches(8)
    model = _model()
    opt = _optimizer(model)
    final = {"v": False}
    w = m.CpuOptimizerStep(
        opt,
        is_final = lambda: final["v"],
        model = model,
        threads = 1,
        seed = SEED,
        accumulate = True,
        accumulator_dtype = torch.float32,
    )
    for x, y in data[:2]:
        _loss(model, x, y, 4).backward()
    opt.zero_grad(set_to_none = True)  # abandoned: the next step must not see these micro-batches
    assert all(s.acc_n == 0 for s in w.engine.slots.values())
    for k, (x, y) in enumerate(data[4:8]):
        final["v"] = k == 3
        _loss(model, x, y, 4).backward()
    opt.step()
    torch.cuda.synchronize()
    want = _model()
    wopt = _optimizer(want)
    wfinal = {"v": False}
    ww = m.CpuOptimizerStep(
        wopt,
        is_final = lambda: wfinal["v"],
        model = want,
        threads = 1,
        seed = SEED,
        accumulate = True,
        accumulator_dtype = torch.float32,
    )
    for k, (x, y) in enumerate(data[4:8]):
        wfinal["v"] = k == 3
        _loss(want, x, y, 4).backward()
    wopt.step()
    torch.cuda.synchronize()
    for a, b in zip(model.parameters(), want.parameters()):
        assert _same(a, b)
    w.close()
    ww.close()


@cuda
@pytest.mark.gpu
def test_ga_offload_weight_without_a_last_micro_batch_gradient_still_steps():
    # A weight used only in earlier micro-batches (an unrouted expert) is stepped at optimizer.step().
    m = _load()
    model = _model()
    opt = _optimizer(model)
    final = {"v": False}
    w = m.CpuOptimizerStep(
        opt,
        is_final = lambda: final["v"],
        model = model,
        threads = 1,
        seed = SEED,
        accumulate = True,
        accumulator_dtype = torch.float32,
    )
    last = model[3].weight
    before = last.detach().clone()
    x, y = _batches(1)[0]
    _loss(model, x, y).backward()
    final["v"] = True
    last.requires_grad_(False)
    _loss(model, x, y).backward()
    last.requires_grad_(True)
    opt.step()
    torch.cuda.synchronize()
    assert w.late_steps == 1 and w.engine.acc_steps == 2 and not torch.equal(before, last)
    w.close()


def test_ga_offload_kill_switch_and_accumulator_dtype(monkeypatch):
    m = _load()
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD", raising = False)
    planned, unplanned = types.SimpleNamespace(), types.SimpleNamespace()
    planned.__dict__[m._GA_FLAG] = True
    assert m.ga_offload_mode() == "auto"
    assert (
        m.ga_offload_enabled(planned)
        and not m.ga_offload_enabled(unplanned)
        and not m.ga_offload_enabled()
    )
    for off in ("0", "false", "off"):
        monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD", off)
        assert not m.ga_offload_enabled(planned)
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD", "1")
    assert m.ga_offload_enabled(unplanned)
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_DTYPE", "bf16")
    assert m.ga_accumulator_dtype(10) == torch.bfloat16
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_DTYPE", "float32")
    fake = types.SimpleNamespace(virtual_memory = lambda: types.SimpleNamespace(available = 64 << 30))
    monkeypatch.setitem(sys.modules, "psutil", fake)
    assert m.ga_accumulator_dtype(10) == torch.float32
    # float32 would not fit the host's RAM:
    assert m.ga_accumulator_dtype(1 << 60) == torch.bfloat16
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_DTYPE")
    assert (
        m.ga_accumulator_dtype(10) == torch.bfloat16
    )  # standard accumulation's rounding by default
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_STAGE_MB", "64")
    assert m._stage_numel() == 64 << 19
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_STAGE_MB", "x")
    assert m._stage_numel() is None


def test_ring_hands_out_regions_first_in_first_out():
    m = _load()
    ring = m._Ring(10)
    a, _ = ring.take(4)
    b, _ = ring.take(4)
    assert (a, b) == (0, 4)
    ring.give(a)
    c, _ = ring.take(4)  # does not fit after b (8 + 4 > 10): wraps to the start, before b
    assert c == 0
    ring.give(c)  # given back before b (an error before its job was queued): reclaimed only after b
    assert [r[0] for r in ring.live] == [4, 0]
    ring.give(b)
    assert not ring.live
    big, view = ring.take(16)  # larger than the arena: regrown once empty
    assert big == 0 and view.numel() == 16 and ring.size == 16


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("ga_offload", ["1", "0", "auto", "auto_planned"])
def test_installer_engages_ga_offload_by_gradient_accumulation(monkeypatch, ga_offload):
    _zoo()
    m = _load()
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP", "1")
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS", "1")
    if ga_offload in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD", ga_offload)
    else:
        monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD", raising = False)
    on = ga_offload in ("1", "auto_planned")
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
    accelerator.gradient_state = types.SimpleNamespace(sync_gradients = False)
    trainer = Trainer()
    trainer.model, trainer.accelerator = model, accelerator
    trainer.args = types.SimpleNamespace(
        max_grad_norm = 0.0, seed = 1, fp16 = False, gradient_accumulation_steps = 4
    )
    if ga_offload == "auto_planned":
        trainer.__dict__[m._GA_FLAG] = (
            True  # what the auto-fit planner sets when only the offload fits
        )
    m.install_cpu_optimizer_step(trainer)
    opt = _optimizer(model)
    trainer.create_scheduler(1, optimizer = opt)
    w = trainer._unsloth_cpu_optimizer_step
    assert w.accumulate == on
    data = _batches(4)
    for k, (x, y) in enumerate(data):
        accelerator.gradient_state.sync_gradients = k == 3
        _loss(model, x, y, 4).backward()
        if k < 3:
            held = [p.grad is not None for p in w.owned.values()]
            assert all(not h for h in held) if on else all(held)
    opt.step()
    torch.cuda.synchronize()
    assert w.engine.acc_adds == (4 * 2 if on else 0) and w.engine.updates == 2
    w.close()


def _load_auto_fit():
    m = _load()  # the stub package's cpu_offload_step, for auto_fit's relative import
    spec = importlib.util.spec_from_file_location("_g163_opt.auto_fit", PATH.parent / "auto_fit.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return m, module


class _PlanArgs:
    def __init__(self, **kw):
        self.gradient_accumulation_steps = 4
        self.world_size = 1
        self.n_gpu = 1
        self.fp16 = False
        self.optim = "adamw_torch_fused"
        self.max_grad_norm = 1.0
        self.per_device_train_batch_size = 1
        self.max_length = 512
        self.__dict__.update(kw)


class _PlanTrainer:
    def __init__(self, **kw):
        self.args = _PlanArgs(**kw)
        self.optimizer_cls_and_kwargs = None


def _plan_model():
    model = torch.nn.Sequential(
        *[torch.nn.Linear(1000, 1000, bias = False, dtype = torch.bfloat16) for _ in range(24)]
    )
    model._unsloth_full_finetuning = True
    return model


def _fake_psutil(monkeypatch, available):
    fake = types.SimpleNamespace(virtual_memory = lambda: types.SimpleNamespace(available = available))
    monkeypatch.setitem(sys.modules, "psutil", fake)


def test_auto_fit_leaves_gradient_accumulation_to_the_cpu_step(monkeypatch):
    """GA > 1 in one process and a step predicted not to fit: without the CPU step auto-fit can only say "use GA 1"
    (and at GA 1 it falls back to LOMO's update, or to nothing); with UNSLOTH_CPU_OPTIMIZER_STEP=1 it leaves the step
    to the CPU step, which keeps the user's AdamW and no GPU gradient of its weights."""
    m, af = _load_auto_fit()
    _fake_psutil(
        monkeypatch, 64 << 30
    )  # host RAM for the CPU step's buffers (refusal checked below)
    for name in (
        "UNSLOTH_AUTO_FIT_OPTIMIZER",
        "UNSLOTH_OFFLOAD_OPTIMIZER_STATE",
        "UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD",
    ):
        monkeypatch.delenv(name, raising = False)
    plan = af.plan_auto_fit(_PlanTrainer(), _plan_model(), usable_bytes = 0)
    assert plan["cpu_step"] <= plan["lomo"] < plan["standard"]
    tight = (
        (plan["cpu_step"] + plan["lomo"]) // 2 if plan["cpu_step"] < plan["lomo"] else plan["lomo"]
    )
    between = (plan["in_backward"] + plan["standard"]) // 2
    monkeypatch.setattr(af, "_usable_bytes", lambda params: between)
    monkeypatch.setattr(af, "_lomo_available", lambda: True)
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP", raising = False)
    tier, message = af._decide(_PlanTrainer(), _plan_model(), "auto")
    assert (
        tier is None and "gradient_accumulation_steps = 1" in message
    )  # today: a hint, then out of memory
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP", "1")
    trainer = _PlanTrainer()
    tier, message = af._decide(trainer, _plan_model(), "auto")
    assert tier == "cpu_step" and "UNSLOTH_CPU_OPTIMIZER_STEP=1" in message
    assert trainer.__dict__[m._GA_FLAG] is False  # the kept gradients fit: no offload (faster)
    # GA 1, where not even LOMO's update fits: the CPU step does, with AdamW (its first clipped step holds the
    # gradients, so it is planned without clipping here).
    monkeypatch.setattr(af, "_usable_bytes", lambda params: tight)
    assert af._decide(
        _PlanTrainer(gradient_accumulation_steps = 1, max_grad_norm = 0.0), _plan_model(), "auto"
    )[0] == ("cpu_step")
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP")
    tier, message = af._decide(
        _PlanTrainer(gradient_accumulation_steps = 1, max_grad_norm = 0.0), _plan_model(), "auto"
    )
    assert tier is None and "Neither" in message  # not even LOMO's update fits today
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP", "1")
    # Only the offload fits (the kept micro-batch gradients sit beside the activations): auto engages it, =1 too,
    # and the kill switch =0 leaves today's hint.
    assert plan["cpu_step_kept"] == plan["cpu_step"] + plan["grads"]
    room = (plan["cpu_step"] + plan["cpu_step_kept"]) // 2
    monkeypatch.setattr(af, "_usable_bytes", lambda params: room)
    for env, want in (("", True), ("1", True), ("0", None)):
        monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD", env)
        trainer = _PlanTrainer()
        tier, message = af._decide(trainer, _plan_model(), "auto")
        if want is None:
            assert tier is None and "gradient_accumulation_steps = 1" in message
            assert m._GA_FLAG not in trainer.__dict__
        else:
            assert (
                tier == "cpu_step" and "offload" in message and trainer.__dict__[m._GA_FLAG] is True
            )
            assert m.ga_offload_enabled(trainer)
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_OFFLOAD")
    # Forced tiers, other blockers and LoRA stay as they were.
    assert (
        af._decide(_PlanTrainer(gradient_accumulation_steps = 1), _plan_model(), "in_backward")[0]
        == "in_backward"
    )
    for blocked in (dict(fp16 = True), dict(world_size = 2), dict(torch_compile = True)):
        assert af._decide(_PlanTrainer(**blocked), _plan_model(), "auto")[0] != "cpu_step", blocked
    model = _plan_model()
    model._unsloth_full_finetuning = False
    assert af._decide(_PlanTrainer(), model, "auto")[0] != "cpu_step"
    # Host RAM too small for the CPU step's buffers: no CPU tier.
    _fake_psutil(monkeypatch, 1 << 30)
    assert af._decide(_PlanTrainer(), _plan_model(), "auto")[0] != "cpu_step"
    _fake_psutil(monkeypatch, 64 << 30)
    # Planned again on the weights the optimizer's groups let it own (L2-decay Adam groups stay on the GPU).
    model = _plan_model()
    half = list(model.parameters())[:12]
    plan_half = af.plan_auto_fit(_PlanTrainer(), model, usable_bytes = 0, cpu_owned = half)
    assert plan_half["cpu_step"] > plan["cpu_step"] + plan["grads"] // 2
    # Weights it would not step (float32) keep their gradient and state on the GPU: no CPU tier for them.
    model = _plan_model().float()
    model._unsloth_full_finetuning = True
    assert af.plan_auto_fit(_PlanTrainer(), model, usable_bytes = 0)["cpu_step"] is None
    assert af._decide(_PlanTrainer(), model, "auto")[0] != "cpu_step"


def test_auto_fit_create_optimizer_falls_back_when_the_cpu_step_declines(monkeypatch):
    m, af = _load_auto_fit()
    monkeypatch.delenv("UNSLOTH_AUTO_FIT_OPTIMIZER", raising = False)
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP", "1")
    calls = []
    monkeypatch.setattr(
        af,
        "_decide",
        lambda trainer, model, mode, cpu_step = True: calls.append(cpu_step)
        or (("cpu_step", "cpu message") if cpu_step else (None, "fallback message")),
    )
    model = _plan_model()

    class Trainer:
        def __init__(self):
            self.args = _PlanArgs()
            self.model = model
            self.optimizer = None

        def create_optimizer(self):
            self.optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3)
            return self.optimizer

    seen = []
    for why, owned, fits, want in (
        (None, True, True, [True]),
        ("no CUDA device", True, True, [True, False]),
        (
            None,
            False,
            True,
            [True, False],
        ),  # nothing it would step (float32 weights, L2-decay Adam groups)
        (None, True, False, [True, False]),  # what it really owns does not fit once planned again
    ):
        calls.clear()
        monkeypatch.setattr(m, "_blocker", lambda trainer, optimizer, why = why: why)
        monkeypatch.setattr(
            m,
            "_select_owned",
            lambda optimizer, model, owned = owned: [(p, None) for p in model.parameters()][:3]
            if owned
            else [],
        )
        monkeypatch.setattr(
            af,
            "_cpu_step_tier",
            lambda trainer, model, blocker, owned = None, fits = fits: (
                seen.append(len(owned or [])) or (("cpu_step", "checked") if fits else None)
            ),
        )
        trainer = Trainer()
        af.install_auto_fit_optimizer(trainer)
        optimizer = trainer.create_optimizer()
        assert calls == want and type(optimizer) is torch.optim.AdamW
        assert getattr(trainer, "_unsloth_auto_fit_tier", None) == "standard"
    assert seen == [3, 3]  # planned again on exactly the selected weights


def _shares(a, b):
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("copy", ["0", "1"])
def test_state_dict_returns_live_moments(monkeypatch, copy):
    """state_dict() aliases the live moments (copies under _STATE_COPY=1); loading it back keeps them."""
    _zoo()
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_STATE_COPY", copy)
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, 2, clip = 0.0)
    ids = wrapper._saved_ids(opt.state_dict()["param_groups"])
    saved = opt.state_dict()
    slots = {ids[key]: wrapper.engine.slots[key] for key in wrapper.owned}
    assert slots
    before = {i: (s.exp_avg.clone(), s.exp_avg_sq.clone(), float(s.step)) for i, s in slots.items()}
    for i, s in slots.items():
        for key in ("exp_avg", "exp_avg_sq"):
            assert _shares(saved["state"][i][key], getattr(s, key)) == (copy == "0")
        assert not _shares(saved["state"][i]["step"], s.step)
    opt.load_state_dict(saved)
    for i, s in slots.items():
        exp_avg, exp_avg_sq, step = before[i]
        assert float(exp_avg_sq.abs().sum()) > 0
        assert torch.equal(s.exp_avg, exp_avg) and torch.equal(s.exp_avg_sq, exp_avg_sq)
        assert float(s.step) == step
    wrapper.close()


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("pin_state", ["0", "1"])
def test_host_only_state_is_pageable(monkeypatch, pin_state):
    _zoo()
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_PIN_STATE", pin_state)
    m = _load()
    engine = m.CpuStepEngine(threads = 2)
    p = torch.nn.Parameter(torch.randn(3 * 4096, device = "cuda", dtype = torch.bfloat16))
    s = engine.slot(p)
    engine.enable_accumulation(torch.float32)
    pinned = pin_state == "1"
    assert s.master.is_pinned() and s.coef.is_pinned() and engine._ring.buffer.is_pinned()
    assert s.exp_avg.is_pinned() == s.exp_avg_sq.is_pinned() == s.acc.is_pinned() == pinned
    engine.reset_state(s)
    assert float(s.exp_avg.abs().sum()) == 0.0 and float(s.exp_avg_sq.abs().sum()) == 0.0
    engine.close()


def test_pinned_buffers_ask_for_exact_pinned_blocks(monkeypatch):
    m = _load()
    calls = []
    fake = types.ModuleType("unsloth_zoo.gradient_checkpointing")
    fake._maybe_enable_exact_pinned = lambda: calls.append("exact") or True
    monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", fake)
    monkeypatch.setattr(m.torch.cuda, "is_available", lambda: True)
    real_empty = torch.empty

    def empty(
        *args,
        pin_memory = False,
        **kwargs,
    ):
        if pin_memory:
            calls.append("pin")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(m.torch, "empty", empty)
    m._pinned((8,), torch.bfloat16)
    m._pinned((3,), torch.float32)
    assert calls == ["exact", "pin", "pin"]


def test_fraction_keeps_the_first_weights_on_the_gpu(monkeypatch):
    m = _load()
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_FRACTION", raising = False)
    assert m.cpu_step_fraction() == 1.0
    for bad in ("0", "1.5", "-0.2", "half", "nan"):
        monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_FRACTION", bad)
        with pytest.raises(ValueError):
            m.cpu_step_fraction()
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_FRACTION", "0.5")
    assert m.cpu_step_fraction() == 0.5
    group = {}
    owned = [(torch.empty(n), group) for n in (4096, 8192, 4096, 8192, 8192)]  # 32768 elements
    index = {id(p): i for i, (p, _) in enumerate(owned)}
    names = lambda kept: [index[id(p)] for p, _ in kept]
    assert names(m._keep_fraction(owned, 1.0)) == [0, 1, 2, 3, 4]
    assert names(m._keep_fraction(owned, 0.5)) == [3, 4]  # 0-2 hold 16384 = half
    assert names(m._keep_fraction(owned, 0.75)) == [1, 2, 3, 4]  # 8192 budget: a strict prefix
    assert m._keep_fraction([], 0.5) == []
    five = [(torch.empty(4096), group) for _ in range(5)]
    assert [id(p) for p, _ in m._keep_fraction(five, 0.8)] == [id(p) for p, _ in five[1:]]


def test_fraction_planner_counts_the_gpu_kept_weights(monkeypatch):
    m, af = _load_auto_fit()
    model = _plan_model()
    params = list(model.parameters())
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_FRACTION", raising = False)
    full = af.plan_auto_fit(_PlanTrainer(), model)
    assert len(af._cpu_step_owned(model, params)) == 24
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_FRACTION", "0.5")
    assert af._cpu_step_owned(model, params) == params[12:]
    half = af.plan_auto_fit(_PlanTrainer(), model)
    assert half["cpu_step"] > full["cpu_step"]  # the 12 kept weights hold state on the GPU


@cuda
@pytest.mark.gpu
def test_fraction_steps_the_rest_on_the_gpu_optimizer(monkeypatch):
    _zoo()
    m = _load()
    _, _, full, _ = _run_cpu_step(m, 1, clip = 0.0)
    everything = len(full.owned)
    full.close()
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_FRACTION", "0.5")
    model, opt, wrapper, _ = _run_cpu_step(m, 3, clip = 1.0)
    assert 0 < len(wrapper.owned) < everything
    kept = [
        p
        for g in opt.param_groups
        for p in g["params"]
        if p.numel() >= 4096 and id(p) not in wrapper.owned
    ]
    assert kept and all(
        id(p) in {id(q) for q in opt.state} and "exp_avg" in opt.state[p] for p in kept
    )
    assert all(torch.isfinite(p).all() for p in model.parameters())
    wrapper.close()


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float8_e4m3fn"])
def test_stock_load_keeps_8bit_moments_uncast(dtype):
    """Stock load casts state to the weight dtype (fp8 cannot hold codes above 16): the hooks keep 8-bit moments."""
    if not hasattr(torch, dtype):
        pytest.skip(f"torch without {dtype}")
    m = _load()
    p = torch.nn.Parameter(torch.zeros(4096, dtype = getattr(torch, dtype)), requires_grad = False)
    codes = torch.arange(4096, dtype = torch.int64).remainder(256).to(torch.uint8)
    absmax = torch.linspace(1e-7, 3.0, 16, dtype = torch.float32)
    saved = {
        "state": {0: {"step": torch.tensor(5.0), "exp_avg": codes, "exp_avg_absmax": absmax,
                      "exp_avg_sq": codes.flip(0), "exp_avg_sq_absmax": absmax.flip(0)}},
        "param_groups": [dict(torch.optim.AdamW([p]).param_groups[0], params = [0])],
    }  # fmt: skip
    plain = torch.optim.AdamW([p])
    torch.optim.Optimizer.load_state_dict(plain, saved)
    cast = plain.state[p]["exp_avg_absmax"]
    assert cast.dtype == p.dtype
    opt = torch.optim.AdamW([p])
    fake = types.SimpleNamespace(optimizer = opt, _handles = [], owned = {id(p): p})
    m.CpuOptimizerStep._hook_stock_load(fake)
    torch.optim.Optimizer.load_state_dict(opt, saved)
    st = opt.state[p]
    for key, want in (("exp_avg", codes), ("exp_avg_absmax", absmax), ("exp_avg_sq", codes.flip(0)),
                      ("exp_avg_sq_absmax", absmax.flip(0))):  # fmt: skip
        assert st[key].dtype == want.dtype and torch.equal(st[key], want), key
    assert float(st["step"]) == 5.0
    fake.owned.clear()
    opt.state.clear()
    torch.optim.Optimizer.load_state_dict(opt, saved)
    st = opt.state[p]
    assert "exp_avg_absmax" not in st and "exp_avg_sq_absmax" not in st
    want = m.float_moments(saved["state"][0])
    for key in ("exp_avg", "exp_avg_sq"):
        assert st[key].dtype == p.dtype, key
        assert torch.equal(st[key], want[key].to(p.dtype)), key
    for handle in fake._handles:
        handle.remove()


def _q4_engine(monkeypatch, m, zoo):
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", "4bit")
    e = _host_engine(m, zoo)
    assert e.moment_dtype == m.Q4
    return e


def _moment_nbytes(s):
    return sum(
        t.nbytes
        for t in {id(t): t for t in (*_tensors(s.exp_avg), *_tensors(s.exp_avg_sq))}.values()
    )


def _tensors(moment):
    if isinstance(moment, dict):
        return tuple(moment.values())
    return moment if isinstance(moment, tuple) else (moment,)


def test_4bit_moments_halve_host_ram_of_8bit(monkeypatch):
    zoo = _zoo()
    m = _load()
    shape = (1024, 1024)
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", "8bit")
    q8 = _host_engine(m, zoo).slot(torch.zeros(shape, dtype = torch.bfloat16))
    q4 = _q4_engine(monkeypatch, m, zoo).slot(torch.zeros(shape, dtype = torch.bfloat16))
    assert m._moment_dtype_of(q4.exp_avg) == m._moment_dtype_of(q4.exp_avg_sq) == m.Q4
    n = math.prod(shape)
    b8, b4 = _moment_nbytes(q8) / n, _moment_nbytes(q4) / n
    assert abs(b8 - m.moment_bytes(m.Q8)) < 1e-3 and abs(b4 - m.moment_bytes(m.Q4)) < 0.01
    assert 0.45 < 1 - b4 / b8 < 0.5, (b8, b4)
    assert m.moment_bytes(torch.float32) == 8 and m.moment_bytes(torch.bfloat16) == 4
    odd = _q4_engine(monkeypatch, m, zoo).slot(torch.zeros(4100, dtype = torch.bfloat16))
    assert m._moment_dtype_of(odd.exp_avg) == m.Q8


def test_auto_fit_prices_cpu_step_moments(monkeypatch):
    _zoo()
    m = _load()
    spec = importlib.util.spec_from_file_location("_g163_opt.auto_fit", PATH.parent / "auto_fit.py")
    af = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = af
    spec.loader.exec_module(af)
    w = torch.nn.Parameter(torch.zeros(1 << 20, dtype = torch.bfloat16))
    for asked, per in (("8bit", 4 + 2 + 8 / 256), ("4bit", 4 + 1 + 8 / 128), ("bf16", 8)):
        monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", asked)
        assert af._cpu_step_host_bytes(None, [w]) == int(w.numel() * per), asked
    odd = torch.nn.Parameter(torch.zeros(4100, dtype = torch.bfloat16))
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", "4bit")
    want = w.numel() * (4 + m.moment_bytes(m.Q4)) + odd.numel() * (4 + m.moment_bytes(m.Q8))
    assert af._cpu_step_host_bytes(None, [w, odd]) == int(want)


def _q4_run(
    monkeypatch,
    m,
    zoo,
    native,
    steps,
    shape = (256, 512),
    lr = 1e-2,
    seed = 0,
):
    monkeypatch.setenv("UNSLOTH_CPU_ADAMW4BIT_NATIVE", native)
    e = _q4_engine(monkeypatch, m, zoo)
    g = torch.Generator().manual_seed(seed)
    target = torch.randn(shape, generator = g)
    w = torch.zeros(shape, dtype = torch.bfloat16)
    s = e.slot(w)
    hp = dict(lr = lr, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.01)
    ref = torch.zeros(shape, requires_grad = True)
    opt = torch.optim.AdamW([ref], lr = lr, betas = (0.9, 0.999), eps = 1e-8, weight_decay = 0.01)
    for _ in range(steps):
        noise = 0.1 * torch.randn(shape, generator = g)
        grad = (s.master.float() - target + noise).to(torch.bfloat16)
        e._step_grad(s, grad, hp, None, None)
        ref.grad = ref.detach() - target + noise
        opt.step()
    return e, s, ref.detach(), target


@pytest.mark.parametrize("native", ["1", "0"], ids = ["native", "torch"])
def test_4bit_host_step_tracks_float32_adamw(monkeypatch, native):
    zoo = _zoo()
    m = _load()
    if native == "1":
        try:
            from unsloth_zoo.cpu.stochastic_rounding_native import native_adamw4bit_step  # noqa: F401
        except ImportError:
            pytest.skip("unsloth_zoo without the native AdamW4bit step")
    e, s, ref, target = _q4_run(monkeypatch, m, zoo, native, 600)
    assert e.q4_updates == 600 and e.updates == 600 and e.lowmem_updates == 0
    if native == "1":
        assert getattr(e, "q4_native_updates", 0) == 600
    err = (s.master.float() - target).norm() / target.norm()
    ref_err = (ref - target).norm() / target.norm()
    drift = (s.master.float() - ref).norm() / target.norm()
    assert err < 2 * ref_err + 0.01 and drift < 0.03, (float(err), float(ref_err), float(drift))


def test_4bit_native_and_torch_paths_agree(monkeypatch):
    zoo = _zoo()
    m = _load()
    try:
        from unsloth_zoo.cpu.stochastic_rounding_native import native_adamw4bit_step  # noqa: F401
    except ImportError:
        pytest.skip("unsloth_zoo without the native AdamW4bit step")
    _, a, *_ = _q4_run(monkeypatch, m, zoo, "1", 5)
    _, b, *_ = _q4_run(monkeypatch, m, zoo, "0", 5)
    assert _same(a.master, b.master)
    for key in a.exp_avg:
        x, y = a.exp_avg[key], b.exp_avg[key]
        if key.endswith("codes"):
            assert (x == y).float().mean() > 0.999, key
        else:
            assert torch.allclose(x, y, rtol = 1e-5, atol = 0), key


def test_4bit_variance_decays_and_state_round_trips(monkeypatch):
    zoo = _zoo()
    m = _load()
    e = _q4_engine(monkeypatch, m, zoo)
    n = 1 << 16
    s = e.slot(torch.randn(n, dtype = torch.bfloat16))
    m._load_q4(s.exp_avg, {"exp_avg": torch.zeros(n), "exp_avg_sq": torch.ones(n)}, (n,), 1e-8)
    hp = dict(lr = 1e-6, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)
    grad = torch.zeros(n, dtype = torch.bfloat16)
    for _ in range(1000):
        e._step_grad(s, grad, hp, None, None)
    saved = e.state_of(s)
    assert (
        set(saved) == {"step", "m_codes", "m_scale", "v_codes", "v_scale"}
        and float(saved["step"]) == 1000
    )
    v = m.float_moments(saved, (n,))["exp_avg_sq"]
    assert v.shape == (n,) and abs(v.mean().item() - 0.999**1000) < 2e-2, v.mean().item()
    s2 = e.slot(torch.randn(n, dtype = torch.bfloat16), saved)
    assert (
        all(torch.equal(s2.exp_avg[k], s.exp_avg[k]) for k in s.exp_avg) and float(s2.step) == 1000
    )
    for dtype in (torch.float32, m.Q8):
        e.moment_dtype = dtype
        s3 = e.slot(torch.randn(n, dtype = torch.bfloat16), saved)
        assert m._moment_dtype_of(s3.exp_avg) == dtype
        got = e.state_of(s3)
        dense = m.float_moments(got)["exp_avg_sq"].float().reshape(-1)
        assert torch.allclose(dense, v.reshape(-1), rtol = 0.05, atol = 1e-6)
        e.moment_dtype = m.Q4
        s4 = e.slot(torch.randn(n, dtype = torch.bfloat16), got)
        back = m.float_moments(e.state_of(s4), (n,))["exp_avg_sq"]
        assert torch.allclose(back, v, rtol = 0.1, atol = 1e-6)
    # stock torch load casts codes to the weight dtype: still read as codes
    cast = {k: v if k == "step" else v.to(torch.bfloat16) for k, v in saved.items()}
    s5 = e.slot(torch.randn(n, dtype = torch.bfloat16), cast)
    for k in s.exp_avg:
        if k.endswith("codes"):
            assert torch.equal(s5.exp_avg[k], s.exp_avg[k]), k
        else:
            assert torch.allclose(s5.exp_avg[k], s.exp_avg[k], rtol = 1e-2), k
    detached = e.detach_state(s, e.state_of(s))
    assert all(detached[k].data_ptr() != s.exp_avg[k].data_ptr() for k in s.exp_avg)


def test_float_moments_of_keeps_4bit_codes_for_adamw4bit(monkeypatch):
    """A destination that loads 4-bit codes itself (AdamW4bit) gets them packed, others dense."""
    zoo = _zoo()
    m = _load()
    e = _q4_engine(monkeypatch, m, zoo)
    n = 4096
    saved = e.state_of(e.slot(torch.randn(n, dtype = torch.bfloat16)))
    p = torch.nn.Parameter(torch.zeros(64, 64))
    opt = torch.optim.AdamW([p])
    sd = {"state": {0: saved}, "param_groups": [{"params": [0], "eps": 1e-8}]}
    assert m.float_moments_of(opt, sd, keep_4bit = True)[0] is saved
    dense = m.float_moments_of(opt, sd)[0]
    assert dense["exp_avg"].shape == (64, 64) and "m_codes" not in dense


def test_4bit_load_of_never_stepped_weights_stays_finite(monkeypatch):
    zoo = _zoo()
    m = _load()
    e = _q4_engine(monkeypatch, m, zoo)
    n = 4096
    torch.manual_seed(0)
    exp_avg, exp_avg_sq = torch.randn(n) * 1e-3, torch.rand(n) * 1e-6
    exp_avg[-128:], exp_avg_sq[-128:] = 0, 0
    exp_avg[5], exp_avg_sq[5] = 0, 0
    s = e.slot(
        torch.randn(n, dtype = torch.bfloat16),
        {"step": torch.tensor(10.0), "exp_avg": exp_avg, "exp_avg_sq": exp_avg_sq},
    )
    assert all(torch.isfinite(t).all() for t in s.exp_avg.values() if t.is_floating_point())
    dense = m.float_moments(e.state_of(s), (n,))
    assert torch.isfinite(dense["exp_avg"]).all() and torch.isfinite(dense["exp_avg_sq"]).all()
    hp = dict(lr = 1e-4, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)
    e._step_grad(s, torch.randn(n, dtype = torch.bfloat16) * 1e-3, hp, None, None)
    assert torch.isfinite(s.master.float()).all()


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("route", ["wrapped", "stock_first"])
def test_resume_keeps_4bit_moments_decaying(monkeypatch, route):
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", "4bit")
    m = _load()
    model, opt, wrapper, _ = _run_cpu_step(m, 3, clip = 0.0)
    assert all(isinstance(s.exp_avg, m._Q4) for s in wrapper.engine.slots.values())
    saved = opt.state_dict()
    weights = [p.detach().clone() for p in model.parameters()]
    wrapper.close()
    resumed = _model()
    with torch.no_grad():
        for p, w in zip(resumed.parameters(), weights):
            p.copy_(w)
    opt2 = _optimizer(resumed)
    if route == "stock_first":
        opt2.load_state_dict(saved)
    w2 = m.CpuOptimizerStep(opt2, model = resumed, threads = 2, seed = SEED)
    if route == "wrapped":
        opt2.load_state_dict(saved)
    for g in opt2.param_groups:
        g["betas"] = (0.9, 0.999)
    x, y = _batches(1)[0]

    def v_sum():
        return sum(
            m.float_moments(w2.engine.state_of(s))["exp_avg_sq"].double().sum().item()
            for s in w2.engine.slots.values()
        )

    def zero_step():
        (_loss(resumed, x, y) * 0).backward()
        opt2.step()
        opt2.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        w2.engine.wait_all()

    zero_step()
    slots = list(w2.engine.slots.values())
    assert slots and all(isinstance(s.exp_avg, m._Q4) for s in slots)
    assert all(float(s.step) == 4 for s in slots)
    v0 = v_sum()
    assert v0 > 0
    for _ in range(50):
        zero_step()
    assert abs(v_sum() / v0 - 0.999**50) < 2e-2, v_sum() / v0
    w2.close()
