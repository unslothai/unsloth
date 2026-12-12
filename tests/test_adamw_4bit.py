# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""optim = "adamw_4bit_unsloth" (unsloth/optimizers/adamw_4bit.py, unsloth/kernels/adamw_4bit.py)."""

import copy
import math

import pytest
import torch
from real_accelerator import has_real_cuda

from unsloth.optimizers import adamw_4bit as A

D = torch.float64


# ---------------------------------------------------------------------------------------------------
# float64 oracle, written independently of the module: bucketize on midpoints, log-space rounding for v
# ---------------------------------------------------------------------------------------------------
_LV = torch.tensor([2.0 ** (-A._V_RANGE_LOG2 * (15 - c) / 15) for c in range(16)], dtype = D)
_NF4 = torch.tensor(A._NF4, dtype = D)


def _oracle_step(
    p,
    g,
    m_hat,
    v_hat,
    t,
    lr,
    seed,
    b1 = 0.9,
    b2 = 0.999,
    eps = 1e-8,
    wd = 0.0,
):
    """One AdamW step from dequantized state (2-D weight, column-aware sqrt(v) normalizer, stochastic
    level choice from the module's hash bits); returns new p and the requantized m, v (dequantized)."""
    m = b1 * m_hat + (1 - b1) * g
    v = b2 * v_hat + (1 - b2) * g * g
    p = p * (1 - lr * wd) - lr / (1 - b1**t) * m / ((v / (1 - b2**t)).sqrt() + eps)
    s = v.sqrt()
    rows, cols = s.shape
    blockmax = (
        s.view(rows, cols // 128, 128).amax(2, keepdim = True).expand(-1, -1, 128).reshape(rows, cols)
    )
    n = torch.minimum(blockmax, s.amax(0, keepdim = True))
    z = torch.where(n > 0, s / torch.where(n > 0, n, 1), 0)
    k = torch.searchsorted(_LV, z.contiguous(), right = True).sub(1).clamp(0, 15)
    lo, hi = _LV[k], _LV[(k + 1).clamp(max = 15)]
    prob = torch.where(hi > lo, (z - lo) / (hi - lo), 0)
    u = (A._hash(torch.arange(s.numel()).view(s.shape), seed) >> 8).to(D) / 2**24
    sq = _LV[k + (u < prob).long()] * n
    r = (m / (sq + eps)).view(-1, 128)
    rmax = r.abs().amax(1, keepdim = True)
    y = torch.where(rmax > 0, r / torch.where(rmax > 0, rmax, 1), 0)
    mq = _NF4[torch.bucketize(y, (_NF4[1:] + _NF4[:-1]) / 2)] * rmax
    return p, (mq.view(m.shape) * (sq + eps)), sq * sq


def _grads(
    shape,
    steps,
    seed = 0,
):
    gen = torch.Generator().manual_seed(seed)
    # heavy tailed per-column and per-row scales, as real weight gradients have
    col = torch.exp(torch.randn(shape[-1], generator = gen, dtype = D) * 2)
    row = torch.exp(torch.randn(shape[0], 1, generator = gen, dtype = D))
    return [torch.randn(shape, generator = gen, dtype = D) * 1e-4 * col * row for _ in range(steps)]


def test_torch_path_matches_float64_oracle():
    shape, lr = (64, 256), 1e-3
    gs = _grads(shape, 8)
    p = torch.nn.Parameter(torch.zeros(shape))
    opt = A.AdamW4bit([p], lr = lr, weight_decay = 0.0, min_4bit_numel = 1)
    opt._use_triton = False
    opt._seed = lambda step, index: 99 + int(step)
    pr = torch.zeros(shape, dtype = D)
    m_hat = torch.zeros(shape, dtype = D)
    v_hat = torch.zeros(shape, dtype = D)
    for t, g in enumerate(gs, 1):
        p.grad = g.float()
        opt.step()
        pr, m_hat, v_hat = _oracle_step(pr, g, m_hat, v_hat, t, lr, seed = 99 + t)
        rel = (p.detach().double() - pr).norm() / pr.norm()
        assert rel < 1e-5, (t, float(rel))
    st = opt.state[p]
    assert st["m_codes"].dtype == torch.uint8 and st["v_codes"].numel() == p.numel() // 2
    assert st["v_col"].shape == (256,)


def _linear_v_map_step(
    m,
    v,
    g,
    t,
    b1 = 0.9,
    b2 = 0.999,
    eps = 1e-8,
):
    # torchao AdamW4bit's second moment map: levels 1/16 .. 1 of the block max, no zero
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    u = (m / (1 - b1**t)) / ((v / (1 - b2**t)).sqrt() + eps)
    vb = v.view(-1, 128)
    vmax = vb.amax(1, keepdim = True).clamp_min(1e-300)
    lin = torch.linspace(0, 1, 17, dtype = D)[1:]
    v = (lin[torch.bucketize(vb / vmax, (lin[1:] + lin[:-1]) / 2)] * vmax).view(v.shape)
    return m, v, u


def test_update_size_kept_where_linear_v_map_shrinks_it():
    """The 4-bit format keeps AdamW's step size; a linear v map (negative control) shrinks it."""
    shape, lr, steps = (32, 512), 1.0, 30
    gs = _grads(shape, steps, seed = 1)
    p = torch.nn.Parameter(torch.zeros(shape))
    opt = A.AdamW4bit([p], lr = lr, weight_decay = 0.0, min_4bit_numel = 1)
    opt._use_triton = False
    m = torch.zeros(shape, dtype = D)
    v = torch.zeros(shape, dtype = D)
    ml, vl = m.clone(), v.clone()  # negative control: a linear v map
    ours, control = [], []
    for t, g in enumerate(gs, 1):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        exact = (m / (1 - 0.9**t)) / ((v / (1 - 0.999**t)).sqrt() + 1e-8)
        with torch.no_grad():
            p.zero_()
        p.grad = g.float()
        opt.step()
        u = -p.detach().double()
        ml, vl, ul = _linear_v_map_step(ml, vl, g, t)
        if t > 10:
            ours.append(float((u * exact).sum() / exact.norm() ** 2))
            control.append(float((ul * exact).sum() / exact.norm() ** 2))
    mean = sum(ours) / len(ours)
    assert 0.93 < mean < 1.07, mean
    assert sum(control) / len(control) < 0.9, control


def test_outlier_columns_keep_update_size():
    """Gradients with a few 100x columns (inputs with massive activations): the column maxima keep the other
    columns' updates; with block maxima only they shrink to about half (negative control below)."""
    shape, steps = (32, 512), 30
    gen = torch.Generator().manual_seed(3)
    col = torch.ones(shape[1], dtype = D)
    col[torch.randperm(shape[1], generator = gen)[:4]] = 100.0
    mean = torch.randn(shape, generator = gen, dtype = D) * 0.3
    gs = [(mean + torch.randn(shape, generator = gen, dtype = D)) * 1e-4 * col for _ in range(steps)]

    def run(block_only):
        p = torch.nn.Parameter(torch.zeros(shape))
        opt = A.AdamW4bit([p], lr = 1.0, weight_decay = 0.0, min_4bit_numel = 1)
        opt._use_triton = False
        opt._columns = not block_only  # UNSLOTH_ADAMW_4BIT_COLUMNS=0
        m = torch.zeros(shape, dtype = D)
        v = torch.zeros(shape, dtype = D)
        projs = []
        for t, g in enumerate(gs, 1):
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            exact = (m / (1 - 0.9**t)) / ((v / (1 - 0.999**t)).sqrt() + 1e-8)
            with torch.no_grad():
                p.zero_()
            p.grad = g.float()
            opt.step()
            u = -p.detach().double()
            if t > 10:
                projs.append(float((u * exact).sum() / exact.norm() ** 2))
        return sum(projs) / len(projs)

    assert 0.93 < run(False) < 1.07
    assert run(True) < 0.8


def test_zero_tiny_and_huge_blocks_stay_finite():
    shape = (6, 1024)
    p = torch.nn.Parameter(torch.zeros(shape))
    opt = A.AdamW4bit([p], lr = 1e-3, weight_decay = 0.0)
    opt._use_triton = False
    gen = torch.Generator().manual_seed(0)
    for t in range(20):
        g = torch.zeros(shape)
        g[1] = 1e-30  # g * g underflows to 0
        g[2] = torch.randn(1024, generator = gen) * 1e-20
        g[3, :64], g[3, 64:] = 1e3, 1e-20
        g[4] = torch.randn(1024, generator = gen) * (1e-3 if t % 2 else 1e-12)
        p.grad = g
        opt.step()
    assert torch.isfinite(p).all()
    assert all(torch.isfinite(v).all() for k, v in opt.state[p].items() if v.is_floating_point())
    assert (p[0] == 0).all() and (p[5] == 0).all()
    assert p.abs().max() <= 20 * 1e-3 * 4


def test_small_and_32bit_group_keep_float32_state():
    big = torch.nn.Parameter(torch.randn(64, 128))
    small = torch.nn.Parameter(torch.randn(10))
    emb = torch.nn.Parameter(torch.randn(64, 128))
    opt = A.AdamW4bit(
        [{"params": [big, small]}, {"params": [emb], "optim_bits": 32}], min_4bit_numel = 1
    )
    for q in (big, small, emb):
        q.grad = torch.randn_like(q)
    opt.step()
    assert "m_codes" in opt.state[big]
    assert opt.state[small]["exp_avg"].dtype == torch.float32
    assert "exp_avg" in opt.state[emb]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_state_dict_round_trip_keeps_dtypes_and_resumes_exactly(dtype):
    torch.manual_seed(0)
    gs = [torch.randn(32, 256) * 1e-3 for _ in range(6)]
    p = torch.nn.Parameter(torch.randn(32, 256).to(dtype))
    opt = A.AdamW4bit([p], lr = 1e-3, min_4bit_numel = 1)
    opt._use_triton = False
    for g in gs[:3]:
        p.grad = g.to(dtype)
        opt.step()
    sd = copy.deepcopy(opt.state_dict())
    w = p.detach().clone()
    q = torch.nn.Parameter(w.clone())
    opt2 = A.AdamW4bit([q], lr = 1e-3, min_4bit_numel = 1)
    opt2._use_triton = False
    opt2.load_state_dict(sd)
    for k, v in opt.state[p].items():
        assert opt2.state[q][k].dtype == v.dtype, k
    if dtype is torch.float32:  # bfloat16 draws its rounding noise from per-optimizer generators
        for g in gs[3:]:
            p.grad = g.to(dtype)
            q.grad = g.to(dtype)
            opt.step()
            opt2.step()
        assert torch.equal(p, q)


def test_optim_name_selects_adamw_4bit():
    from transformers import Trainer
    from unsloth.trainer import UnslothTrainingArguments

    args = UnslothTrainingArguments(
        output_dir = "unused", optim = "adamw_4bit_unsloth", report_to = "none"
    )
    assert str(getattr(args.optim, "value", args.optim)) == "adamw_torch"
    assert A.is_adamw_4bit_marked(args)
    cls, kwargs = Trainer.get_optimizer_cls_and_kwargs(args)
    assert issubclass(cls, A.AdamW4bit) and kwargs["lr"] == args.learning_rate
    args.optim_args = "unsloth_adamw_4bit=1,embedding_32bit=true"
    assert Trainer.get_optimizer_cls_and_kwargs(args)[1]["embedding_32bit"] is True
    args.optim_args = "unsloth_adamw_4bit=1,bogus=1"
    with pytest.raises(ValueError, match = "bogus"):
        Trainer.get_optimizer_cls_and_kwargs(args)
    plain = UnslothTrainingArguments(output_dir = "unused", optim = "adamw_torch", report_to = "none")
    assert not A.is_adamw_4bit_marked(plain)
    assert Trainer.get_optimizer_cls_and_kwargs(plain)[0] is torch.optim.AdamW


def test_embedding_32bit_moves_embeddings_by_size():
    emb = torch.nn.Parameter(torch.randn(100, 128))
    lin = torch.nn.Parameter(torch.randn(64, 128))
    A.AdamW4bitFromTrainer._embedding_numels = (emb.numel(),)
    try:
        opt = A.AdamW4bitFromTrainer(
            [{"params": [emb, lin], "weight_decay": 0.1}], embedding_32bit = True
        )
    finally:
        A.AdamW4bitFromTrainer._embedding_numels = ()
    assert [len(g["params"]) for g in opt.param_groups] == [1, 1]
    assert opt.param_groups[1]["optim_bits"] == 32 and opt.param_groups[1]["weight_decay"] == 0.1


@pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_matches_torch_path_and_one_launch(dtype):
    torch.manual_seed(0)
    shapes = [(16, 1024), (2048, 16), (64, 300), (10,)]
    base = [torch.randn(s, device = "cuda") * 0.02 for s in shapes]
    pk = [torch.nn.Parameter(b.clone().to(dtype)) for b in base]
    pt = [torch.nn.Parameter(b.clone().to(dtype)) for b in base]
    ok = A.AdamW4bit(
        [{"params": pk[:2]}, {"params": pk[2:], "lr": 5e-4}], lr = 1e-3, min_4bit_numel = 1024
    )
    ot = A.AdamW4bit(
        [{"params": pt[:2]}, {"params": pt[2:], "lr": 5e-4}], lr = 1e-3, min_4bit_numel = 1024
    )
    ot._use_triton = False
    for _ in range(3):
        gs = [torch.randn(s, device = "cuda").to(dtype) * 1e-3 for s in shapes]
        for p, g in zip(pk, gs):
            p.grad = g.clone()
        for p, g in zip(pt, gs):
            p.grad = g.clone()
        ok.step()
        ot.step()
    # bfloat16 below sm80 takes the torch path by design
    assert ok.kernel_calls == (3 if A._triton_dtype_ok(pk[0]) else 0) and ot.kernel_calls == 0
    for a, b in zip(pk, pt):
        sa, sb = ok.state[a], ot.state[b]
        if "m_codes" in sa:
            assert (sa["m_codes"] != sb["m_codes"]).float().mean() < 1e-3
        tol = 4 * 2**-8 * b.abs().max().item() if dtype is torch.bfloat16 else 1e-6
        assert (a.float() - b.float()).abs().max().item() <= tol


@pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")
def test_failed_kernel_falls_back_to_torch_path(monkeypatch):
    from unsloth.kernels import adamw_4bit as K

    def broken(*args, **kwargs):
        raise RuntimeError("Internal Triton PTX codegen error")

    monkeypatch.setattr(K.MultiTensorPlan4bit, "launch", broken)
    p = torch.nn.Parameter(torch.randn(64, 256, device = "cuda"))
    q = torch.nn.Parameter(p.detach().clone())
    opt = A.AdamW4bit([p], min_4bit_numel = 1)
    ref = A.AdamW4bit([q], min_4bit_numel = 1)
    ref._use_triton = False
    g = torch.randn_like(p)
    p.grad, q.grad = g.clone(), g.clone()
    opt.step()
    ref.step()
    assert not opt._use_triton and torch.equal(p, q)


def test_torch_seed_matches_kernel_seed():
    # The multi-tensor kernel draws with seed(step, 0) + 2 * index; step 651018 puts seed(step, 0) near 2**30.
    seeds = A._Seeds()
    for step in (1, 651018):
        for index in (0, 1, 100):
            assert seeds(step, index) == seeds(step, 0) + 2 * index


@pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")
def test_late_kernel_compile_failure_does_not_replay_a_written_step(monkeypatch):
    from unsloth.kernels import adamw_4bit as K

    class Broken:
        def warmup(self, *args, **kwargs):
            raise RuntimeError("Internal Triton PTX codegen error")

    monkeypatch.setattr(K, "_colcopy_kernel", Broken())
    p = torch.nn.Parameter(torch.randn(64, 256, device = "cuda"))
    q = torch.nn.Parameter(p.detach().clone())
    opt = A.AdamW4bit([p], min_4bit_numel = 1)
    ref = A.AdamW4bit([q], min_4bit_numel = 1)
    ref._use_triton = False
    for _ in range(2):
        g = torch.randn_like(p)
        p.grad, q.grad = g.clone(), g.clone()
        opt.step()
        ref.step()
    assert not opt._use_triton and torch.equal(p, q)
    assert all(torch.equal(opt.state[p][k], ref.state[q][k]) for k in ref.state[q] if k != "step")


@pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA (CPU installs swap in another trainer)")
def test_embedding_learning_rate_keeps_embedding_32bit(tmp_path):
    import types
    import unsloth  # noqa: F401
    from unsloth.trainer import UnslothTrainer, UnslothTrainingArguments

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(64, 128)
            self.proj = torch.nn.Linear(128, 128, bias = False)
            self.lm_head = torch.nn.Linear(128, 96, bias = False)

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

    model = Tiny()
    args = UnslothTrainingArguments(
        output_dir = str(tmp_path),
        optim = "adamw_4bit_unsloth",
        optim_args = "embedding_32bit=true,min_4bit_numel=1024",
        embedding_learning_rate = 1e-5,
        report_to = "none",
    )
    names = [n for n, _ in model.named_parameters()]
    stub = types.SimpleNamespace(
        args = args, model = model, optimizer = None, optimizer_cls_and_kwargs = None,
        get_decay_parameter_names = lambda m: names,
    )  # fmt: skip
    opt = UnslothTrainer.create_optimizer(stub)
    full = {id(p) for g in opt.param_groups if g.get("optim_bits") == 32 for p in g["params"]}
    assert type(opt).__name__ == "AdamW4bitFromTrainer"
    assert full == {id(model.embed_tokens.weight), id(model.lm_head.weight)}


def test_native_fsdp2_and_tp_accept_4bit_adamw():
    from types import SimpleNamespace

    from unsloth import parallel_capabilities as PC

    opt = A.AdamW4bit([torch.nn.Parameter(torch.zeros(4096))])
    for what in ("fsdp2", "tp"):
        PC.refuse_shard_unaware_optimizer(opt, what)
    marked = SimpleNamespace(optim = "adamw_torch", optim_args = "unsloth_adamw_4bit=1")
    assert PC._optimizer_name(marked) == "adamw_4bit_unsloth"
    assert (
        PC._optimizer_name(SimpleNamespace(optim = "adamw_torch", optim_args = None)) == "adamw_torch"
    )


def _quantize_4bit_one_pass(m, v, st, table, eps, seed):
    """The whole-tensor conversion the streamed _quantize_4bit must match bit for bit."""
    tab = table.to(st["m_scale"].device)
    lv = tab[32:48]
    n = m.numel()
    m = m.reshape(-1).to(device = tab.device, dtype = torch.float32)
    s = v.reshape(-1).to(device = tab.device, dtype = torch.float32).clamp_min(0).sqrt()
    cols = st["v_col"].numel() if "v_col" in st else 0
    if cols:
        st["v_col"].copy_(s.view(-1, cols).amax(0).clamp_min(0))
    for e0, e1 in A._chunks(n, cols):
        b0, b1 = e0 // A.BLOCK, e1 // A.BLOCK
        sc = s[e0:e1]
        vsn = sc.view(-1, A.BLOCK).amax(1)
        nn = vsn.repeat_interleave(A.BLOCK)
        if cols:
            nn = torch.minimum(nn.view(-1, cols), st["v_col"][None, :]).reshape(-1)
        q = A._sr_code(sc, nn, lv, torch.arange(e0, e1, device = tab.device), seed)
        st["v_codes"][e0 // 2 : e1 // 2] = A._pack(q)
        st["v_scale"][b0:b1] = vsn
        r = (m[e0:e1] / (lv[q] * nn + eps)).view(-1, A.BLOCK)
        msn = r.abs().amax(1)
        st["m_codes"][e0 // 2 : e1 // 2] = A._pack(A._nf4_code(r, msn[:, None], tab[16:31]))
        st["m_scale"][b0:b1] = msn


class _LargestFloat32(torch.utils._python_dispatch.TorchDispatchMode):
    largest = 0

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        for t in () if func.is_view else out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor) and t.dtype == torch.float32:
                self.largest = max(self.largest, t.numel())
        return out


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("columns", [False, True])
def test_dense_to_4bit_streams_moments_bitwise(monkeypatch, columns, dtype):
    # A dense restore converts m and sqrt(v) one chunk at a time (not a whole float32 copy each), with the
    # same codes, scales and column maxima as converting the whole tensor, and leaves the inputs untouched.
    torch.manual_seed(117)
    p = torch.nn.Parameter(torch.empty(40, 256))
    opt = A.AdamW4bit([p])
    opt._columns = columns
    m, v = torch.randn(40, 256).to(dtype), torch.rand(40, 256).mul_(3).to(dtype)
    v[0].zero_()
    v[-1, ::2] = 1024
    v[5, 7] = -0.0
    v[6, 9] = -1e-30
    original = (m.clone(), v.clone())
    monkeypatch.setattr(A, "_CHUNK_ROWS_ELEMS", 3 * 256)

    def pack(fn):
        st = {}
        opt._init_state(p, st, opt.param_groups[0])
        fn(m, v, st, opt._table, 1e-8, 37)
        return st

    whole = pack(_quantize_4bit_one_pass)
    mode = _LargestFloat32()
    with mode:
        streamed = pack(A._quantize_4bit)
    assert ("v_col" in whole) == columns and "v_codes" in whole
    for k in whole:
        assert torch.equal(whole[k], streamed[k]), k
    assert torch.equal(m, original[0]) and torch.equal(v, original[1])
    assert mode.largest <= 3 * 256, mode.largest


@pytest.mark.parametrize("columns", ["1", "0"])
def test_dense_moments_load_into_4bit_state(monkeypatch, columns):
    monkeypatch.setenv("UNSLOTH_ADAMW_4BIT_COLUMNS", columns)
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(64, 256))
    ref = torch.optim.AdamW([w], lr = 1e-3)
    for _ in range(3):
        w.grad = torch.randn_like(w)
        ref.step()
    dense = ref.state_dict()
    m_ref, v_ref = (dense["state"][0][k].clone() for k in ("exp_avg", "exp_avg_sq"))
    p = torch.nn.Parameter(w.detach().clone())
    opt = A.AdamW4bit([p], lr = 1e-3)
    opt.load_state_dict(dense)
    st = opt.state[p]
    assert st["m_codes"].dtype == torch.uint8 and int(st["step"]) == 3
    assert ("v_col" in st) == (columns == "1")
    m, v = A._dequantize_4bit(st, p.numel(), opt._table, 1e-8)
    rel = lambda a, b: ((a - b.reshape(-1)).norm() / b.norm()).item()
    assert rel(m, m_ref) < 0.15 and rel(v, v_ref) < 0.35, (rel(m, m_ref), rel(v, v_ref))
    p.grad = torch.randn_like(p)
    opt.step()
    assert torch.isfinite(p).all() and int(opt.state[p]["step"]) == 4


def test_build_training_args_marks_plain_hf_arguments(tmp_path):
    import transformers

    from unsloth.optimizers.muon import build_training_args

    args = build_training_args(
        transformers.TrainingArguments, output_dir = str(tmp_path), optim = "adamw_4bit_unsloth",
        optim_args = "embedding_32bit=true", report_to = "none", use_cpu = True,
    )  # fmt: skip
    assert A.is_adamw_4bit_marked(args)
    model = torch.nn.Sequential(torch.nn.Linear(128, 128))
    trainer = transformers.Trainer(model = model, args = args)
    opt = trainer.create_optimizer()
    assert type(getattr(opt, "optimizer", opt)).__name__ == "AdamW4bitFromTrainer"
    plain = build_training_args(
        transformers.TrainingArguments,
        output_dir = str(tmp_path),
        optim = "adamw_torch",
        report_to = "none",
    )
    assert not A.is_adamw_4bit_marked(plain)


def test_load_state_dict_places_state_through_the_policy_in_its_own_dtype(monkeypatch):
    """State offload swaps torch's state policy during a load to keep state on the host; the codes and float32
    scales must go through it in their own dtype (no bfloat16 copy of every scale), not be moved to the weight's
    device past it, and never alias the caller's state dict."""
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(32, 256).to(torch.bfloat16))
    opt = A.AdamW4bit([p], lr = 1e-3, min_4bit_numel = 1)
    opt._use_triton = False
    p.grad = torch.randn_like(p) * 1e-3
    opt.step()
    sd = copy.deepcopy(opt.state_dict())
    original = torch.optim.Optimizer._process_value_according_to_param_policy
    seen, returned = [], {}

    def policy(
        param,
        value,
        param_id,
        param_groups,
        key = None,
    ):
        out = original(param, value, param_id, param_groups, key)
        seen.append((key, value.dtype, out.dtype))
        if key != "step":
            out = out.clone()
            returned[key] = out
        return out

    monkeypatch.setattr(
        torch.optim.Optimizer, "_process_value_according_to_param_policy", staticmethod(policy)
    )
    q = torch.nn.Parameter(p.detach().clone())
    opt2 = A.AdamW4bit([q], lr = 1e-3, min_4bit_numel = 1)
    opt2.load_state_dict(sd)
    tensors = {k for k, v in sd["state"][0].items() if k != "step"}
    assert tensors and set(returned) == tensors
    for key, src, out in seen:
        assert src == out, (key, src, out)  # no cast to the weight's bfloat16
    for k in tensors:
        assert opt2.state[q][k] is returned[k]
        assert opt2.state[q][k].data_ptr() != sd["state"][0][k].data_ptr()
        assert torch.equal(opt2.state[q][k], opt.state[p][k])


def test_load_state_dict_keeps_the_object_the_policy_returned(monkeypatch):
    """State offload's host policy returns the value itself when it is already in place and tracks it by id:
    a copy made after the policy dropped that tracking, leaving state on the host for a GPU step."""
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(32, 256).to(torch.bfloat16))
    opt = A.AdamW4bit([p], lr = 1e-3, min_4bit_numel = 1)
    opt._use_triton = False
    p.grad = torch.randn_like(p) * 1e-3
    opt.step()
    sd = copy.deepcopy(opt.state_dict())
    original = torch.optim.Optimizer._process_value_according_to_param_policy
    tracked = {}

    def host_policy(
        param,
        value,
        param_id,
        param_groups,
        key = None,
    ):
        if key == "step":
            return original(param, value, param_id, param_groups, key)
        tracked[key] = value
        return value

    monkeypatch.setattr(
        torch.optim.Optimizer, "_process_value_according_to_param_policy", staticmethod(host_policy)
    )
    q = torch.nn.Parameter(p.detach().clone())
    opt2 = A.AdamW4bit([q], lr = 1e-3, min_4bit_numel = 1)
    opt2.load_state_dict(sd)
    assert tracked
    for k, v in tracked.items():
        assert opt2.state[q][k] is v
        assert v.data_ptr() != sd["state"][0][k].data_ptr()
        assert torch.equal(v, opt.state[p][k])


def test_load_state_dict_hooks_see_full_state_and_unmapped_state_is_kept():
    """Post-load hooks run once every tensor is restored; state not mapped to a parameter survives the load."""
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(32, 256).to(torch.bfloat16))
    opt = A.AdamW4bit([p], lr = 1e-3, min_4bit_numel = 1)
    opt._use_triton = False
    p.grad = torch.randn_like(p) * 1e-3
    opt.step()
    sd = copy.deepcopy(opt.state_dict())
    sd["state"]["global"] = {"extra_tensor": torch.arange(3)}
    expected = set(opt.state[p])
    q = torch.nn.Parameter(p.detach().clone())
    opt2 = A.AdamW4bit([q], lr = 1e-3, min_4bit_numel = 1)
    seen, pre_seen = [], []
    opt2.register_load_state_dict_pre_hook(lambda o, d: pre_seen.append(set(d["state"][0])))
    opt2.register_load_state_dict_post_hook(lambda o: seen.append(set(o.state[q])))
    opt2.load_state_dict(sd)
    assert pre_seen == [expected]
    assert seen == [expected]
    assert torch.equal(opt2.state["global"]["extra_tensor"], torch.arange(3))
    opt2.load_state_dict(copy.deepcopy(sd))  # hooks stay registered and run once per load
    assert len(seen) == 2


def test_dense_moments_load_through_the_policy(monkeypatch):
    """float32 exp_avg / exp_avg_sq (32-bit kept or requantized) are placed by the state policy, as state offload's
    host policy needs, and the state keeps the object it returned."""
    torch.manual_seed(0)
    big, small = torch.nn.Parameter(torch.randn(64, 256)), torch.nn.Parameter(torch.randn(8))
    ref = torch.optim.AdamW([big, small], lr = 1e-3)
    big.grad, small.grad = torch.randn_like(big), torch.randn_like(small)
    ref.step()
    dense = copy.deepcopy(ref.state_dict())
    original = torch.optim.Optimizer._process_value_according_to_param_policy
    returned = {}

    def host_policy(
        param,
        value,
        param_id,
        param_groups,
        key = None,
    ):
        if key == "step":
            return original(param, value, param_id, param_groups, key)
        returned[(param_id, key)] = value
        return value

    monkeypatch.setattr(
        torch.optim.Optimizer, "_process_value_according_to_param_policy", staticmethod(host_policy)
    )
    p, q = torch.nn.Parameter(big.detach().clone()), torch.nn.Parameter(small.detach().clone())
    opt = A.AdamW4bit([p, q], lr = 1e-3)
    opt.load_state_dict(dense)
    assert {k for i, k in returned if i == 0} == {
        "m_codes",
        "m_scale",
        "v_codes",
        "v_scale",
        "v_col",
    }
    assert {k for i, k in returned if i == 1} == {"exp_avg", "exp_avg_sq"}
    for (i, k), v in returned.items():
        assert opt.state[(p, q)[i]][k] is v
    assert torch.equal(opt.state[q]["exp_avg"], dense["state"][1]["exp_avg"])
    assert opt.state[q]["exp_avg"].data_ptr() != dense["state"][1]["exp_avg"].data_ptr()
    assert int(opt.state[p]["step"]) == 1 and opt.state[p]["step"].dtype == torch.float32


def _seed_parity_run(
    device,
    dtype,
    plan,
    offload_chunk_bytes = None,
):
    g = torch.Generator().manual_seed(0)
    shapes = [(64, 256), (128, 256), (256, 128), (64, 512)]
    weights = [(torch.randn(s, generator = g) * 0.02).to(dtype) for s in shapes]
    grads = [[(torch.randn(s, generator = g) * 1e-3).to(dtype) for s in shapes] for _ in range(3)]
    params = [torch.nn.Parameter(w.to(device)) for w in weights]
    opt = A.AdamW4bit(params, lr = 1e-3, min_4bit_numel = 1)
    if offload_chunk_bytes is not None:
        from unsloth.optimizers.state_offload import offload_optimizer_state
        assert offload_optimizer_state(opt, chunk_bytes = offload_chunk_bytes) is not None
    for step in grads:
        for present in plan:
            for i, p in enumerate(params):
                p.grad = step[i].to(device) if i in present else None
            opt.step()
    return [p.detach().cpu() for p in params]


def test_seed_index_ignores_weights_without_a_gradient():
    """Survey S26-14 regression: rounding seeds must count all weights, not just those with a gradient."""
    full = _seed_parity_run("cpu", torch.bfloat16, [[0, 1, 2, 3]])
    for plan in ([[0, 1], [2, 3]], [[0], [1, 2], [3]], [[3], [2], [1], [0]]):
        split = _seed_parity_run("cpu", torch.bfloat16, plan)
        assert all(torch.equal(a, b) for a, b in zip(full, split)), plan
    skipped = _seed_parity_run("cpu", torch.bfloat16, [[0, 2, 3]])
    assert torch.equal(skipped[1], _seed_parity_run("cpu", torch.bfloat16, [[]])[1])
    assert all(torch.equal(full[i], skipped[i]) for i in (0, 2, 3))


@pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")
def test_state_offload_chunks_step_like_one_call():
    full = _seed_parity_run("cuda", torch.bfloat16, [[0, 1, 2, 3]])
    chunked = _seed_parity_run("cuda", torch.bfloat16, [[0, 1, 2, 3]], offload_chunk_bytes = 64 << 10)
    assert all(torch.equal(a, b) for a, b in zip(full, chunked))


def test_shard_seed_indices_never_collide(monkeypatch):
    """2 weights x 2 shards x 2 replicas on a (replicate, shard) mesh: every (weight, shard) gets its own rounding
    seed, replicas of one shard share it, and step seeds stay distinct too."""
    from types import SimpleNamespace

    from torch.distributed.tensor import Replicate, Shard

    monkeypatch.setattr(A, "_is_dtensor", lambda t: isinstance(t, SimpleNamespace))
    seeds = A._Seeds()
    count = 2
    by_shard = {}
    for weight in range(count):
        for replica in range(2):
            for shard in range(2):
                mesh = SimpleNamespace(
                    get_coordinate = lambda r = replica, s = shard: [r, s], size = lambda dim: 2
                )
                p = SimpleNamespace(device_mesh = mesh, placements = [Replicate(), Shard(0)])
                index = A._seed_index(weight, count, p)
                by_shard.setdefault((weight, shard), set()).add(index)
    assert all(len(v) == 1 for v in by_shard.values()), by_shard  # replicas agree
    indices = [next(iter(v)) for v in by_shard.values()]
    assert len(set(indices)) == len(indices) == 4, by_shard  # no two (weight, shard) pairs collide
    for step in (1, 2, 1000):
        assert len({seeds(step, i) for i in indices}) == 4
    plain = torch.nn.Parameter(torch.zeros(4))
    assert A._seed_index(1, count, plain) == 1  # a plain weight keeps its position index
