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


def _make(
    p,
    embedding_numels,
    raw = False,
    **kwargs,
):
    if not raw and "embedding_bits" not in kwargs and "embedding_32bit" not in kwargs:
        kwargs["embedding_bits"] = 8  # unasked, CPU embeddings keep 4-bit state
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
    monkeypatch.setattr(A, "_on_cuda", lambda params: True)  # the default on CUDA weights
    emb = torch.nn.Parameter(torch.randn(100, 128))
    lin = torch.nn.Parameter(torch.randn(64, 128))
    opt = _make([emb, lin], (emb.numel(),), raw = True, **kwargs)
    assert opt.embedding_bits == bits
    emb.grad, lin.grad = torch.randn_like(emb), torch.randn_like(lin)
    opt.step()
    if bits == 32:
        assert opt.param_groups[1]["optim_bits"] == 32 and opt.param_groups[1]["params"][0] is emb
        assert "exp_avg" in opt.state[emb]
    else:
        # 4 and 8 keep the Trainer's group layout: checkpoints and schedulers move between them.
        assert len(opt.param_groups) == 1
        assert ("state1" if bits == 8 else "m_codes") in opt.state[emb]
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


def test_8bit_non_finite_gradients_like_the_kernel():
    p = torch.nn.Parameter(torch.randn(64, 256))
    opt = _make(p, (p.numel(),))
    opt._use_triton = False
    p.grad = torch.randn_like(p)
    opt.step()
    g = torch.randn_like(p)
    g[3, 7] = float("nan")
    before = p.detach().clone()
    p.grad = g
    opt.step()
    st = opt.state[p]
    m = A._dequantize_8bit(st["state1"], st["absmax1"], st["qmap1"].float()).view(p.shape)
    v = A._dequantize_8bit(st["state2"], st["absmax2"], st["qmap2"].float()).view(p.shape)
    assert torch.isfinite(p).all() and m[3, 7] == 0 and v[3, 7] == 0
    assert p[3, 7] == before[3, 7]  # the kernel keeps the weight too


def test_8bit_torch_path_chunks_large_weights(monkeypatch):
    torch.manual_seed(2)
    p0 = torch.randn(40, 300)
    grads = [torch.randn(40, 300) for _ in range(3)]
    out = []
    for chunk in (256, 1 << 20):
        monkeypatch.setattr(A, "_CHUNK_8BIT", chunk)
        p = torch.nn.Parameter(p0.clone())
        opt = _make(p, (p.numel(),))
        opt._use_triton = False
        for g in grads:
            p.grad = g.clone()
            opt.step()
        out.append(
            (p.detach().clone(), opt.state[p]["state1"].clone(), opt.state[p]["absmax2"].clone())
        )
    assert all(torch.equal(a, b) for a, b in zip(*out))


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


def test_dense_8bit_embedding_restart_preserves_first_moment_and_next_update():
    from unsloth.models.portable_resume import _normalize_entry

    torch.manual_seed(831)
    p = torch.nn.Parameter(torch.randn(101, 129))  # partial final block
    opt = _make(p, (p.numel(),))
    for _ in range(3):
        p.grad = torch.randn_like(p)
        opt.step()
    # Like FSDP2, pass the two decoded FP32 moments through the loader.
    checkpoint = copy.deepcopy(opt.state_dict())
    checkpoint["state"][0] = dense = _normalize_entry(checkpoint["state"][0])
    q = torch.nn.Parameter(p.detach().clone())
    resumed = _make(q, (q.numel(),))
    resumed.load_state_dict(checkpoint)
    assert torch.equal(_normalize_entry(resumed.state[q])["exp_avg"], dense["exp_avg"])
    p.grad = torch.randn_like(p)
    q.grad = p.grad.clone()
    opt.step()
    resumed.step()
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
        engaged = triton and A._triton_dtype_ok(p)  # bf16 needs sm80+ (a T4 takes the torch path)
        assert opt.kernel_8bit_calls == (len(grads) if engaged else 0)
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
    """A checkpoint with 4-bit embedding state loads into the default; the embedding moves to 8-bit state."""

    def build(bits, eps = 1e-8):
        torch.manual_seed(0)
        emb = torch.nn.Parameter(torch.randn(64, 128))
        w = torch.nn.Parameter(torch.randn(128, 128))
        b = torch.nn.Parameter(torch.randn(128))
        A.AdamW4bitFromTrainer._embedding_numels = (emb.numel(),)
        try:
            opt = A.AdamW4bitFromTrainer(
                [{"params": [emb, w], "weight_decay": 0.01}, {"params": [b], "weight_decay": 0.0}],
                lr = 1e-3,
                eps = eps,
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

    new, qs = build(8, eps = 1e-3)  # moments decode with the checkpoint's eps
    new.load_state_dict(copy.deepcopy(old.state_dict()))
    assert [len(g["params"]) for g in new.param_groups] == [2, 1]
    st = new.state[qs[0]]
    assert "state1" in st and float(st["step"]) == 1
    m_new = A._dequantize_8bit(st["state1"], st["absmax1"], st["qmap1"].float())
    assert ((m_new - m_old).norm() / m_old.norm()).item() < 0.02
    assert torch.equal(new.state[qs[1]]["m_codes"], old.state[ps[1]]["m_codes"])
    for p in qs:
        p.grad = torch.randn_like(p)
    new.step()
    assert all(float(new.state[p]["step"]) == 2 for p in qs)


def test_resume_8bit_checkpoint_at_4bit_requantizes():
    torch.manual_seed(3)
    emb = torch.nn.Parameter(torch.randn(64, 128))
    opt = _make(emb, (emb.numel(),))
    emb.grad = torch.randn_like(emb)
    opt.step()
    st = opt.state[emb]
    m8 = A._dequantize_8bit(st["state1"], st["absmax1"], st["qmap1"].float())
    q = torch.nn.Parameter(emb.detach().clone())
    opt4 = _make(q, (q.numel(),), embedding_bits = 4)
    opt4.load_state_dict(copy.deepcopy(opt.state_dict()))
    st4 = opt4.state[q]
    assert "m_codes" in st4 and "state1" not in st4 and float(st4["step"]) == 1
    m4, _ = A._dequantize_4bit(st4, q.numel(), opt4._table, 1e-8)
    assert ((m4 - m8).norm() / m8.norm()).item() < 0.2  # 4-bit NF4 m: ~10%


def test_parallel_planner_prices_8bit_embedding_state(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(A, "cpu_keeps_4bit", lambda params: False)  # priced as on CUDA

    from unsloth import parallel_auto as P

    model = torch.nn.Sequential(torch.nn.Embedding(512, 128))
    model.get_input_embeddings = lambda: model[0]
    args = SimpleNamespace(optim = "adamw_torch", optim_args = "unsloth_adamw_4bit=1")
    per = P._adamw_4bit_embedding_bytes(args, model, "adamw_4bit_unsloth")
    assert per == {512 * 128: 2 + 8 / 256}
    args.optim_args = "unsloth_adamw_4bit=1,embedding_bits=4"
    assert P._adamw_4bit_embedding_bytes(args, model, "adamw_4bit_unsloth") == {}
    assert P._adamw_4bit_embedding_bytes(args, model, "adamw_8bit") == {}


def test_load_keeps_the_live_group_state_bits():
    torch.manual_seed(4)
    p = torch.nn.Parameter(torch.randn(64, 256))
    opt = A.AdamW4bit([{"params": [p]}], lr = 1e-3)
    p.grad = torch.randn_like(p)
    opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    opt8 = A.AdamW4bit([{"params": [q], "optim_bits": 8}], lr = 1e-3)
    opt8.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert opt8.param_groups[0]["optim_bits"] == 8 and "state1" in opt8.state[q]


def test_bitsandbytes_32bit_state_names_are_not_read_as_8bit():
    assert A._saved_bits({"state1": torch.zeros(4), "state2": torch.zeros(4)}) is None


def _tiny_v_jump(device, triton):
    """A coordinate whose v falls below the block's smallest code while m stays live: the next zero-gradient step
    must not divide m by eps alone."""
    p = torch.nn.Parameter(torch.zeros(1, 256, device = device))
    opt = _make(p, (p.numel(),))
    opt._use_triton = triton
    g = torch.zeros(1, 256, device = device)
    g[0, 0], g[0, 1] = 0.1, 1e-5
    p.grad = g
    opt.step()
    before = p.detach().clone()
    p.grad = torch.zeros_like(g)
    opt.step()
    return opt, (p.detach() - before)[0, 1].abs().item()


def test_8bit_tiny_second_moment_does_not_jump_the_weight():
    _, jump = _tiny_v_jump("cpu", False)
    assert jump < 1e-2  # float64 AdamW: ~7e-4; a zero v code gives ~0.4


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
def test_8bit_tiny_second_moment_does_not_jump_the_weight_triton():
    opt, jump = _tiny_v_jump("cuda", True)
    assert opt.kernel_8bit_calls == 2 and jump < 1e-2


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
def test_8bit_triton_fp16_decay_and_update_round_once():
    out = {}
    for triton in (True, False):
        p = torch.nn.Parameter(torch.ones(1, 256, device = "cuda", dtype = torch.float16))
        A.AdamW4bitFromTrainer._embedding_numels = (p.numel(),)
        try:
            opt = A.AdamW4bitFromTrainer([{"params": [p], "weight_decay": 0.1}], lr = 2.4e-4)
        finally:
            A.AdamW4bitFromTrainer._embedding_numels = ()
        opt._use_triton = triton
        for _ in range(20):
            p.grad = torch.ones_like(p)
            opt.step()
        assert opt.kernel_8bit_calls == (20 if triton else 0)
        out[triton] = p.detach().float()
    assert (out[True] < 1).all() and torch.allclose(out[True], out[False], atol = 1e-3)


def test_torch_adam_resumes_8bit_embedding_state():
    from unsloth.optimizers.cpu_offload_step import float_moments_of

    p = torch.nn.Parameter(torch.randn(64, 256))
    opt = _make(p, (p.numel(),))
    opt._use_triton = False
    p.grad = torch.randn_like(p)
    opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    adam = torch.optim.AdamW([q], lr = 1e-3)
    sd = opt.state_dict()
    adam.load_state_dict(dict(sd, state = float_moments_of(adam, sd, dense_8bit = True)))
    st = opt.state[p]
    m = A._dequantize_8bit(st["state1"], st["absmax1"], st["qmap1"].float()).view(p.shape)
    assert torch.equal(adam.state[q]["exp_avg"], m)
    q.grad = torch.randn_like(q)
    adam.step()


def test_offload_credit_check_prices_8bit_embedding_state(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(A, "cpu_keeps_4bit", lambda params: False)  # priced as on CUDA

    from unsloth import parallel_auto as P

    model = torch.nn.Sequential(torch.nn.Embedding(512, 128), torch.nn.Linear(128, 128))
    model.get_input_embeddings = lambda: model[0]
    args = SimpleNamespace(optim = "adamw_torch", optim_args = "unsloth_adamw_4bit=1")
    optim = "adamw_4bit_unsloth"
    per = P._trainer_state_bytes(args)
    n = sum(p.numel() for p in model.parameters())
    charged = P._offloaded_state_bytes(n * per, optim, 512 * 128 * per)
    credit = dict(trainable = n, largest = 512 * 128, charged = charged, headroom = 0)
    monkeypatch.setitem(P._STATE, "choice", P.DDP)
    monkeypatch.setitem(P._STATE, "offload_credit", credit)
    P._check_load_offload_credit(args, None)  # flat 4-bit rate: fits exactly
    with pytest.raises(ValueError, match = "does not fit"):
        P._check_load_offload_credit(args, None, model)


def _stepped_8bit_state(dtype = torch.float32):
    torch.manual_seed(3)
    p = torch.nn.Parameter(torch.randn(64, 256, dtype = dtype))
    opt = _make(p, (p.numel(),))
    opt._use_triton = False
    for _ in range(2):
        p.grad = torch.randn_like(p)
        opt.step()
    st = opt.state[p]
    m = A._dequantize_8bit(st["state1"], st["absmax1"], st["qmap1"].float()).view(p.shape)
    v = A._dequantize_8bit(st["state2"], st["absmax2"], st["qmap2"].float()).view(p.shape)
    return p, opt, m, v


def test_cpu_optimizer_step_resumes_8bit_embedding_state(monkeypatch):
    """Saved without UNSLOTH_CPU_OPTIMIZER_STEP, resumed with it: the host slot gets the moments."""
    zoo = pytest.importorskip("unsloth_zoo.cpu.stochastic_rounding")
    import threading

    from unsloth.optimizers import cpu_offload_step as C

    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_MOMENTS", "")
    p, opt, m, v = _stepped_8bit_state(torch.bfloat16)
    e = object.__new__(C.CpuStepEngine)
    e._zoo, e.slots, e.acc_dtype, e.seed = zoo, {}, None, 3407
    e._zoo_shim, e._cond, e._error = C._ZooOptimizer(), threading.Condition(), None
    e.moment_dtype = C._moment_dtype(zoo)
    e.sr_native_updates = e.sr_eager_updates = e.updates = e.lowmem_updates = 0
    s = e.slot(p.detach().clone(), copy.deepcopy(opt.state[p]))
    assert float(s.step) == 2
    dense = C.float_moments(e.state_of(s), tuple(p.shape))
    assert torch.equal(dense["exp_avg"].float(), m) and torch.equal(dense["exp_avg_sq"].float(), v)


def test_portable_resume_into_adamw_subclass_reads_8bit_embedding_state(tmp_path, monkeypatch):
    """An AdamW subclass from the user's own module reads exp_avg: the 8-bit state is decoded for it."""
    import inspect

    transformers = pytest.importorskip("transformers")
    from unsloth.models import portable_resume as pr

    monkeypatch.setattr(
        transformers.Trainer, "__init__", inspect.unwrap(transformers.Trainer.__init__)
    )
    p, opt, m, v = _stepped_8bit_state()
    torch.save(opt.state_dict(), tmp_path / "optimizer.pt")
    model = torch.nn.Embedding(64, 256)
    with torch.no_grad():
        model.weight.copy_(p)
    UserAdamW = type("UserAdamW", (torch.optim.AdamW,), {"__module__": "my_project.optim"})
    optimizer = UserAdamW(model.parameters(), lr = 1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    torch.save(scheduler.state_dict(), tmp_path / "scheduler.pt")  # transformers needs both files
    trainer = transformers.Trainer(
        model = model,
        args = transformers.TrainingArguments(output_dir = str(tmp_path), use_cpu = True, report_to = []),
        optimizers = (optimizer, scheduler),
    )
    assert pr.install_portable_resume(trainer)
    trainer._load_optimizer_and_scheduler(str(tmp_path))
    st = optimizer.state[model.weight]
    assert torch.equal(st["exp_avg"], m) and torch.equal(st["exp_avg_sq"], v)
    model.weight.grad = torch.randn_like(model.weight)
    optimizer.step()


def test_cpu_optimizer_step_stock_load_decodes_8bit_embedding_state():
    """torch's own load_state_dict under the CPU step (a tied embedding it does not own) gets exp_avg / exp_avg_sq."""
    from unsloth.optimizers import cpu_offload_step as C

    p, opt, m, v = _stepped_8bit_state()
    q = torch.nn.Parameter(p.detach().clone())
    adam = torch.optim.AdamW([q], lr = 1e-3)
    w = object.__new__(C.CpuOptimizerStep)
    w.optimizer, w._handles, w.owned = adam, [], {}
    w._hook_stock_load()
    torch.optim.Optimizer.load_state_dict(adam, copy.deepcopy(opt.state_dict()))
    st = adam.state[q]
    assert "state1" not in st
    assert torch.equal(st["exp_avg"], m) and torch.equal(st["exp_avg_sq"], v)
    q.grad = torch.randn_like(q)
    adam.step()


def test_embedding_numels_tolerates_models_without_embeddings():
    from unsloth.optimizers.state_size import _adamw_4bit_options

    class NoEmbeddings(torch.nn.Module):
        def get_input_embeddings(self):
            raise NotImplementedError

        get_output_embeddings = get_input_embeddings

    assert A.embedding_numels(NoEmbeddings()) == ()
    assert _adamw_4bit_options(None, NoEmbeddings(), None)[1] == set()


def test_empty_embedding_bits_env_is_the_default(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", " ")
    assert A.default_embedding_bits() == 8


def test_bitsandbytes_32bit_state_loads_as_dense_moments():
    torch.manual_seed(4)
    p = torch.nn.Parameter(torch.randn(64, 256))
    opt = _make(p, (p.numel(),))
    opt._use_triton = False
    m, v = torch.randn(64, 256) * 1e-3, torch.rand(64, 256) * 1e-6
    sd = opt.state_dict()
    sd["state"] = {0: {"step": torch.tensor(5.0), "state1": m, "state2": v}}
    opt.load_state_dict(sd)
    assert "state1" in opt.state[p] and "absmax1" in opt.state[p]
    p.grad = torch.randn_like(p)
    opt.step()
    assert torch.isfinite(p).all()


@pytest.mark.parametrize(
    "kwargs, env, bits", [({}, None, 4), ({}, "8", 8), ({"embedding_bits": 8}, None, 8)]
)
def test_cpu_embeddings_keep_4bit_state_unless_asked(monkeypatch, kwargs, env, bits):
    """No native CPU 8-bit step: only an explicit request gives CPU embeddings 8-bit state."""
    if env is None:
        monkeypatch.delenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", env)
    emb = torch.nn.Parameter(torch.randn(100, 128))
    opt = _make(emb, (emb.numel(),), raw = True, **kwargs)
    assert opt.embedding_bits == bits
    emb.grad = torch.randn_like(emb)
    opt.step()
    assert ("state1" if bits == 8 else "m_codes") in opt.state[emb]


def test_load_keeps_the_saved_group_state_bits_when_unset():
    torch.manual_seed(5)
    p = torch.nn.Parameter(torch.randn(32, 256))
    opt = A.AdamW4bit([{"params": [p], "optim_bits": 32}], lr = 1e-3)
    p.grad = torch.randn_like(p)
    opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    opt2 = A.AdamW4bit([{"params": [q]}], lr = 1e-3)
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert opt2.param_groups[0]["optim_bits"] == 32
    assert torch.equal(opt2.state[q]["exp_avg"], opt.state[p]["exp_avg"])


def test_bitsandbytes_wrapped_state_loads():
    """bitsandbytes >= 0.48 nests each entry's state under __bnb_optimizer_quant_state__."""
    p, opt, m, v = _stepped_8bit_state()
    bias = torch.nn.Parameter(torch.randn(128))
    sd = opt.state_dict()
    entry = sd["state"][0]
    sd["state"] = {
        0: {"step": entry["step"], A._BNB_WRAPPED: {k: t for k, t in entry.items() if k != "step"}},
        1: {
            "step": entry["step"],
            A._BNB_WRAPPED: {"state1": torch.randn(128) * 1e-3, "state2": torch.rand(128) * 1e-6},
        },
    }
    sd["param_groups"][0]["params"] = [0, 1]
    q = torch.nn.Parameter(p.detach().clone())
    opt2 = _make([q, bias], (q.numel(),))
    opt2._use_triton = False
    opt2.load_state_dict(sd)
    assert torch.equal(opt2.state[q]["state1"], opt.state[p]["state1"])
    assert "exp_avg" in opt2.state[bias]
    q.grad, bias.grad = torch.randn_like(q), torch.randn_like(bias)
    opt2.step()
    assert torch.isfinite(q).all() and torch.isfinite(bias).all()


def test_planner_prices_cpu_embeddings_at_4bit_without_cuda(monkeypatch):
    from unsloth.optimizers.state_size import _adamw_4bit_options

    monkeypatch.delenv("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = torch.nn.Module()
    model.emb = torch.nn.Embedding(100, 128)
    model.get_input_embeddings = lambda: model.emb
    assert _adamw_4bit_options(None, model, None)[2] == 4
    assert _adamw_4bit_options(None, model, {"embedding_bits": 8})[2] == 8


def test_trainer_lookup_routes_per_call_not_per_class(monkeypatch):
    """Two models looked up before either optimizer is built: each keeps its own embedding routing."""
    from transformers import Trainer
    from unsloth.trainer import UnslothTrainingArguments

    monkeypatch.setattr(A, "cpu_keeps_4bit", lambda params: False)
    args = UnslothTrainingArguments(
        output_dir = "unused", optim = "adamw_4bit_unsloth", report_to = "none"
    )
    first, second = torch.nn.Embedding(96, 256), torch.nn.Embedding(64, 256)
    for m in (first, second):
        m.get_input_embeddings = (lambda m: lambda: m)(m)
    cls1, kw1 = Trainer.get_optimizer_cls_and_kwargs(args, first)
    cls2, kw2 = Trainer.get_optimizer_cls_and_kwargs(args, second)
    assert A.AdamW4bitFromTrainer._embedding_numels == ()
    opt1 = cls1([{"params": list(first.parameters())}], **kw1)
    assert opt1._bits(first.weight, opt1.param_groups[0]) == 8
    direct = A.AdamW4bitFromTrainer(
        [{"params": list(second.parameters())}], lr = 1e-3, embedding_bits = 8
    )
    assert direct._bits(second.weight, direct.param_groups[0]) == 4  # no lookup: no embedding known


def test_load_keeps_unchanged_saved_8bit_group_bitwise():
    torch.manual_seed(6)
    p = torch.nn.Parameter(torch.randn(32, 256))
    opt = A.AdamW4bit([{"params": [p], "optim_bits": 8}], lr = 1e-3)
    opt._use_triton = False
    p.grad = -torch.rand_like(p)
    opt.step()
    q = torch.nn.Parameter(p.detach().clone())
    opt2 = A.AdamW4bit([{"params": [q]}], lr = 1e-3)
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
    for k in ("state1", "state2", "absmax1", "absmax2"):
        assert torch.equal(opt2.state[q][k], opt.state[p][k]), k


@pytest.mark.parametrize("route", ["codes", "dense"])
def test_imported_8bit_zero_v_code_under_live_m_is_floored(monkeypatch, route):
    """bitsandbytes rounds a tiny v to the zero code beside a live m: the next zero-gradient step must not jump,
    whether the codes load as they are or portable resume decodes them to float32 first."""
    monkeypatch.setattr(A, "_CHUNK_8BIT", A.BLOCK_8BIT)  # the floor runs chunk by chunk
    p = torch.nn.Parameter(torch.zeros(2, 256))
    opt = _make(p, (p.numel(),))
    opt._use_triton = False
    g = torch.full((512,), 1e-5)
    g[0] = g[300] = 0.1
    m, v = 0.1 * g, 0.001 * g * g  # one AdamW step
    sd = opt.state_dict()
    entry = {"step": torch.tensor(1.0)}
    maps = A._maps_8bit("cpu")
    for key, x, code in (("1", m, maps[0]), ("2", v, maps[1])):
        codes, absmax = A._quantize_8bit(x, code)  # bitsandbytes' rounding: no floor
        entry["state" + key], entry["absmax" + key], entry["qmap" + key] = (
            codes.view(2, 256),
            absmax,
            code.clone(),
        )
    assert (entry["state2"].view(-1)[1:300] == 0).all()
    if route == "dense":
        entry = {
            "step": entry["step"],
            "exp_avg": A._dequantize_8bit(entry["state1"], entry["absmax1"], maps[0]).view(2, 256),
            "exp_avg_sq": A._dequantize_8bit(entry["state2"], entry["absmax2"], maps[1]).view(
                2, 256
            ),
        }
    sd["state"] = {0: entry}
    opt.load_state_dict(sd)
    p.grad = torch.zeros_like(p)
    opt.step()
    assert p.abs().max() < 1e-2, p.abs().max()


def test_floor_skips_blocks_whose_first_moment_scale_is_zero():
    maps = A._maps_8bit("cpu")
    zero_code = int((maps[0] == 0).nonzero()[0, 0])
    st = {
        "state1": torch.full((256,), zero_code + 5, dtype = torch.uint8),
        "state2": torch.zeros(256, dtype = torch.uint8),
        "absmax1": torch.zeros(1),
        "absmax2": torch.ones(1),
        "qmap1": maps[0].clone(),
        "qmap2": maps[1].clone(),
    }
    A._floor_8bit_v(st)
    assert (st["state2"] == 0).all()  # m decodes to 0 there: no variance is invented


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
def test_8bit_triton_negative_zero_gradient_keeps_zero_momentum():
    p = torch.nn.Parameter(torch.zeros(256, device = "cuda", dtype = torch.float16))
    opt = _make(p, (p.numel(),))
    g = torch.zeros(256, device = "cuda", dtype = torch.float16)
    g[0], g[1] = 1.0, -0.0
    p.grad = g
    opt.step()
    assert opt.kernel_8bit_calls == 1
    before = p.detach().clone()
    p.grad = torch.zeros_like(p)
    opt.step()
    assert p[1].item() == before[1].item() == 0.0
