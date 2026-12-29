# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ROCm gfx12 K-tail padding (#22051): checks run on CPU with the padding forced on."""

import types

import pytest
import torch
import unsloth  # noqa: F401
from torch.utils._python_dispatch import TorchDispatchMode

from unsloth.kernels import fast_lora
from unsloth.kernels.fast_lora import LoRA_MLP, LoRA_QKV, LoRA_W

# Not a multiple of 128, so the unpadded backward contracts over the raw token count.
BSZ, SEQ = 2, 77
TOKENS = BSZ * SEQ
D, H, R = 48, 80, 8
_GEMMS = {"mm", "addmm", "addmm_", "matmul", "bmm"}


class _InnerDims(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.inner = []

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        name = func.overloadpacket.__name__
        if name in _GEMMS:
            a = args[1] if name.startswith("addmm") else args[0]
            self.inner.append(int(a.shape[-1]))
        return func(*args, **(kwargs or {}))


@pytest.fixture
def ktail(monkeypatch):
    def set_mode(force):
        monkeypatch.setattr(fast_lora, "_KTAIL_FORCE", force, raising = False)
        monkeypatch.setattr(fast_lora, "_KTAIL_OFF", not force, raising = False)

    return set_mode


def _swiglu_fwd(e, g):
    return torch.nn.functional.silu(e) * g


def _swiglu_bwd(DW, e, g):
    se = torch.sigmoid(e)
    f = se * e
    return f * g, DW * f, DW * g * se * (1 + e * (1 - se))


def _make(
    dtype,
    shapes,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(BSZ, SEQ, D, generator = g).to(dtype)
    mats = []
    for out_f, in_f in shapes:
        mats.append(
            (
                (torch.randn(out_f, in_f, generator = g) / in_f**0.5).to(dtype),
                (torch.randn(R, in_f, generator = g) / in_f**0.5).to(dtype),
                (torch.randn(out_f, R, generator = g) / R**0.5).to(dtype),
            )
        )
    return X, mats


def _lora(x, W, A, B, S):
    return x @ W.t() + S * (x @ A.t()) @ B.t()


def _run(
    kind,
    dtype,
    dropout_p = None,
    record = False,
):
    shapes = {
        "w": [(H, D)],
        "qkv": [(D, D), (D // 2, D), (D // 2, D)],
        "mlp": [(H, D), (H, D), (D, H)],
    }[kind]
    X0, mats = _make(dtype, shapes)
    X = X0.clone().requires_grad_(True)
    As = [m[1].clone().requires_grad_(True) for m in mats]
    Bs = [m[2].clone().requires_grad_(True) for m in mats]
    scales = [0.5, 0.25, 0.75][: len(mats)]
    torch.manual_seed(3)
    if kind == "w":
        args = (X, mats[0][0], None, As[0], Bs[0], scales[0]) + ((dropout_p,) if dropout_p else ())
        outs = (LoRA_W.apply(*args),)
    elif kind == "qkv":
        args = [X]
        for (W, _, _), A, B in zip(mats, As, Bs):
            args += [W, None, A, B, scales[0]]
        args += [False] + ([(dropout_p,) * 3] if dropout_p else [])
        outs = LoRA_QKV.apply(*args)
    else:
        args = [X]
        for (W, _, _), A, B, S in zip(mats, As, Bs, scales):
            args += [W, None, A, B, S]
        drop = (dropout_p,) * 3 if dropout_p else None
        outs = (
            LoRA_MLP.apply(*args, _swiglu_fwd, _swiglu_bwd, False, drop, None, None, None, False),
        )
    g = torch.Generator().manual_seed(9)
    cots = [torch.randn(o.shape, generator = g).to(dtype) for o in outs]
    params = [X] + As + Bs
    if record:
        with _InnerDims() as dims:
            grads = torch.autograd.grad(outs, params, cots)
        return grads, dims.inner
    return torch.autograd.grad(outs, params, cots), None


def _oracle(kind):
    shapes = {
        "w": [(H, D)],
        "qkv": [(D, D), (D // 2, D), (D // 2, D)],
        "mlp": [(H, D), (H, D), (D, H)],
    }[kind]
    X0, mats = _make(torch.float32, shapes)
    X = X0.double().requires_grad_(True)
    As = [m[1].double().requires_grad_(True) for m in mats]
    Bs = [m[2].double().requires_grad_(True) for m in mats]
    Ws = [m[0].double() for m in mats]
    scales = [0.5, 0.25, 0.75]
    if kind == "w":
        outs = (_lora(X, Ws[0], As[0], Bs[0], scales[0]),)
    elif kind == "qkv":
        outs = tuple(_lora(X, W, A, B, scales[0]) for W, A, B in zip(Ws, As, Bs))
    else:
        e = _lora(X, Ws[0], As[0], Bs[0], scales[0])
        up = _lora(X, Ws[1], As[1], Bs[1], scales[1])
        outs = (_lora(_swiglu_fwd(e, up), Ws[2], As[2], Bs[2], scales[2]),)
    g = torch.Generator().manual_seed(9)
    cots = [torch.randn(o.shape, generator = g).double() for o in outs]
    return torch.autograd.grad(outs, [X] + As + Bs, cots)


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("K", [1, 37, 64, 127, 128, 129, 192, 1495])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tokens_addmm_matches_addmm(ktail, K, dtype):
    ktail(True)
    g = torch.Generator().manual_seed(K)
    a = torch.randn(K, 24, generator = g).to(dtype).t()  # transposed view, as X.t() in the backward
    b = torch.randn(K, 8, generator = g).to(dtype)
    out = torch.full((24, 8), float("nan"), dtype = dtype)
    fast_lora._tokens_addmm_(out, a, b, 0.75)
    want = 0.75 * (a.double() @ b.double())
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert _rel(out, want) < tol


@pytest.mark.parametrize("kind", ["w", "qkv", "mlp"])
@pytest.mark.parametrize("dropout_p", [None, 0.1])
def test_no_token_count_gemm_when_padded(ktail, kind, dropout_p):
    ktail(False)
    _, plain = _run(kind, torch.float32, dropout_p, record = True)
    assert TOKENS in plain, plain
    ktail(True)
    _, padded = _run(kind, torch.float32, dropout_p, record = True)
    assert TOKENS not in padded, padded
    assert all(k % 128 == 0 for k in padded if k >= 64 and k not in (D, H, 3 * R, 2 * R, R)), padded


@pytest.mark.parametrize("kind", ["w", "qkv", "mlp"])
@pytest.mark.parametrize("dropout_p", [None, 0.1])
def test_padded_gradients_match_unpadded_fp32(ktail, kind, dropout_p):
    ktail(False)
    plain, _ = _run(kind, torch.float32, dropout_p)
    ktail(True)
    padded, _ = _run(kind, torch.float32, dropout_p)
    for p, q in zip(padded, plain):
        assert _rel(p, q) < 1e-5


@pytest.mark.parametrize("kind", ["w", "qkv", "mlp"])
def test_padded_gradients_match_fp64_oracle(ktail, kind):
    ktail(True)
    padded, _ = _run(kind, torch.float32)
    for p, ref in zip(padded, _oracle(kind)):
        assert _rel(p, ref) < 1e-5


def test_shared_lora_backward_padded(ktail):
    g = torch.Generator().manual_seed(5)
    X = torch.randn(TOKENS, D, generator = g)
    As = [
        torch.randn(D, R, generator = g) for _ in range(2)
    ]  # transposed, as the fused backward passes them
    Bs = [torch.randn(R, H, generator = g) for _ in range(2)]
    dYs = [torch.randn(TOKENS, H, generator = g) for _ in range(2)]
    ktail(False)
    plain = fast_lora._shared_lora_backward(X, dYs, As, Bs, 0.5, None)
    ktail(True)
    with _InnerDims() as dims:
        padded = fast_lora._shared_lora_backward(X, dYs, As, Bs, 0.5, None)
    assert TOKENS not in dims.inner
    for p_group, q_group in zip(padded[:2], plain[:2]):
        for p, q in zip(p_group, q_group):
            assert _rel(p, q) < 1e-5
    assert _rel(padded[2], plain[2]) < 1e-6


@pytest.mark.parametrize(
    "arch, picked",
    [
        ("gfx1201", True),
        ("gfx1200:sramecc-:xnack-", True),
        ("gfx1151", False),
        ("gfx942:sramecc+:xnack-", False),
    ],
)
def test_gate_reads_gcn_arch(monkeypatch, arch, picked):
    monkeypatch.setattr(fast_lora, "_KTAIL_OFF", False)
    monkeypatch.setattr(torch.version, "hip", "7.13.0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(gcnArchName = arch)
    )
    assert (0 in fast_lora._ktail_device_indices()) is picked


def test_gate_skips_unreadable_device(monkeypatch):
    def props(i):
        if i == 0:
            raise RuntimeError("unreadable")
        return types.SimpleNamespace(gcnArchName = "gfx1201")

    monkeypatch.setattr(fast_lora, "_KTAIL_OFF", False)
    monkeypatch.setattr(torch.version, "hip", "7.13.0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    assert fast_lora._ktail_device_indices() == frozenset({1})


def test_gate_off_on_cuda_and_cpu(monkeypatch):
    monkeypatch.setattr(fast_lora, "_KTAIL_FORCE", False)
    monkeypatch.setattr(fast_lora, "_KTAIL_OFF", False)
    monkeypatch.setattr(torch.version, "hip", None)
    # is_rocm_torch also reads the +rocm tag, so strip it too
    plain = str(torch.version.__version__).split("+")[0]
    monkeypatch.setattr(torch.version, "__version__", plain)
    monkeypatch.setattr(torch, "__version__", plain)
    assert fast_lora._ktail_device_indices() == frozenset()
    assert not fast_lora._ktail_pad(torch.zeros(1))


def test_gate_reads_rocm_tag_without_hip(monkeypatch):
    monkeypatch.setattr(fast_lora, "_KTAIL_OFF", False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "__version__", "2.11.0+rocm7.14.0")
    monkeypatch.setattr(torch, "__version__", "2.11.0+rocm7.14.0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(gcnArchName = "gfx1201")
    )
    assert fast_lora._ktail_device_indices() == frozenset({0})


def test_gate_resolved_at_import():
    assert isinstance(fast_lora._KTAIL_DEVICES, frozenset)


@pytest.mark.parametrize("force", [False, True])
def test_compiled_lora_backward_has_no_graph_break(ktail, force):
    if not fast_lora.TRACE_LORA_FUNCTIONS:
        # Before torch 2.11 fast_lora._apply is not traced, on purpose.
        pytest.skip(reason = "the fused LoRA Functions are traced only on torch >= 2.11")
    ktail(force)
    torch._dynamo.reset()
    g = torch.Generator().manual_seed(2)
    X = torch.randn(BSZ, SEQ, D, generator = g).requires_grad_(True)
    W = torch.randn(H, D, generator = g) / D**0.5
    A = (torch.randn(R, D, generator = g) / D**0.5).requires_grad_(True)
    B = (torch.randn(H, R, generator = g) / R**0.5).requires_grad_(True)

    def step(X, A, B):
        y = fast_lora._apply(LoRA_W, X, W, None, A, B, 0.5)
        return torch.autograd.grad(y.square().sum(), (X, A, B))

    explained = torch._dynamo.explain(step)(X, A, B)
    assert explained.graph_break_count == 0, [r.reason for r in explained.break_reasons]


class _Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        self.ops.append(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("K", [129, 192, 255, 1495])
@pytest.mark.parametrize("wide_a", [True, False])
def test_eager_tail_reads_last_tokens_in_place(ktail, K, wide_a):
    ktail(True)
    g = torch.Generator().manual_seed(K)
    M, N = (96, 8) if wide_a else (8, 96)
    a = torch.randn(K, M, generator = g).t()
    b = torch.randn(K, N, generator = g)
    out = torch.full((M, N), float("nan"))
    with _Ops() as rec:
        fast_lora._tokens_addmm_(out, a, b, 0.5)
    assert rec.ops.count("addmm_") == 2, rec.ops
    assert rec.ops.count("where") == 1, rec.ops
    assert not {"zeros", "new_zeros", "fill_", "zero_", "copy_"} & set(rec.ops), rec.ops
    assert _rel(out, 0.5 * (a.double() @ b.double())) < 1e-5


def test_eager_tail_misaligned_view_falls_back(ktail):
    ktail(True)
    K, M, N = 165, 3, 5
    g = torch.Generator().manual_seed(1)
    a = torch.randn(K, M, generator = g).t()
    b = torch.randn(K, N, generator = g)
    assert b[K - 128 :].data_ptr() % 16
    out = torch.empty((M, N))
    with _Ops() as rec:
        fast_lora._tokens_addmm_(out, a, b, 1.0)
    assert "where" not in rec.ops and "new_zeros" in rec.ops, rec.ops
    assert _rel(out, a.double() @ b.double()) < 1e-5


def test_tail_mask_cached_outside_inference_mode(ktail, monkeypatch):
    monkeypatch.setattr(fast_lora, "_KTAIL_KEEP", {})
    with torch.inference_mode():
        keep = fast_lora._ktail_keep(5, torch.device("cpu"))
    assert not keep.is_inference()
    assert keep.sum().item() == 5 and bool(keep[-5:].all())
    assert fast_lora._ktail_keep(5, torch.device("cpu")) is keep


@pytest.mark.parametrize(
    "K, M, N, copies",
    [
        (77, 8, 512, 1),
        (77, 512, 8, 1),
        (77, 8, 30, 2),
        (77, 5760, 8, 2),
        (77, 256, 512, 1),
        (77, 512, 1024, 0),
        (64, 8, 30, 2),
        (128, 8, 30, 0),
    ],
)
def test_other_weight_gradients_get_memory_behind_their_inputs(ktail, K, M, N, copies):
    a, b = torch.randn(K, M).t(), torch.randn(K, N)
    for force in (True, False):
        ktail(force)
        with _Ops() as rec:
            out = fast_lora.tokens_mm(a, b)
        assert rec.ops.count("cat") == (copies if force else 0), rec.ops
        assert _rel(out, a.double() @ b.double()) < 1e-5


@pytest.mark.parametrize("wide", [1, 2, 3, 8, 300])
def test_a_narrow_input_gets_a_kilobyte_behind_it(wide):
    x = torch.randn(77, wide, dtype = torch.bfloat16)
    y = fast_lora._spare_rows(x)
    assert torch.equal(x, y) and y.untyped_storage().nbytes() - y.nbytes >= 1024


@pytest.mark.parametrize("wide", [1024, 4096])
@pytest.mark.parametrize(
    "layout, copied",
    [
        ("dense", False),
        ("sliced", False),
        ("stepped_rows", False),
        ("expanded", True),
        ("stepped_columns", True),
        ("stored_by_token", True),
    ],
)
def test_the_width_limit_needs_whole_rows_in_memory(ktail, layout, copied, wide):
    x = {
        "dense": lambda: torch.randn(77, wide),
        "sliced": lambda: torch.randn(77, wide + 9)[:, 3 : wide + 3],
        "stepped_rows": lambda: torch.randn(154, wide)[::2],
        "expanded": lambda: torch.randn(1, wide).expand(77, wide),
        "stepped_columns": lambda: torch.randn(77, 2 * wide)[:, ::2],
        "stored_by_token": lambda: torch.randn(wide, 77).t(),
    }[layout]()
    ktail(True)
    y = torch.randn(77, 512)
    for a, b in ((x.t(), y), (y.t(), x)):
        with _Ops() as rec:
            out = fast_lora.tokens_mm(a, b)
        assert rec.ops.count("cat") == copied, rec.ops
        assert _rel(out, a.double() @ b.double()) < 1e-5


class _FreeBytes(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.free = {}

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        if func._schema.name == "aten::mm":
            free = []
            for x in args[:2]:
                last = x.storage_offset() + sum((n - 1) * s for n, s in zip(x.shape, x.stride()))
                free.append(x.untyped_storage().nbytes() - (last + 1) * x.element_size())
            self.free[(*args[0].shape, args[1].shape[1])] = (args[0].dtype, *free)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_a_trained_output_layer_keeps_the_memory_under_autocast(ktail, weight_dtype):
    from unsloth.models.diffusion_loss import chunked_cross_entropy

    ktail(True)
    hidden = torch.randn(20, 40, dtype = weight_dtype, requires_grad = True)
    weight = torch.randn(30, 40, dtype = weight_dtype, requires_grad = True)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        loss = chunked_cross_entropy(hidden, torch.arange(20), weight = weight)[0]
    with _FreeBytes() as rec:
        loss.backward()
    dtype, *free = rec.free[(30, 32, 40)]
    assert dtype == torch.bfloat16 and min(free) >= 1022, rec.free


def test_the_head_of_a_decision_model_keeps_the_memory(ktail):
    from unsloth.models import clef

    batch, length, hidden, width = 2, 77, 48, 32
    args = (
        torch.randn(batch, length, width),
        torch.randn(batch, 1, hidden),
        torch.randn(batch, length, hidden),
        torch.ones(hidden),
        torch.zeros(hidden),
        torch.randn(width, hidden),
        torch.zeros(batch, 1, dtype = torch.long),
        torch.full((batch, 1), length),
        1e-5,
        64,
        torch.bfloat16,
    )
    grads = []
    for force in (False, True):
        ktail(force)
        with _FreeBytes() as rec:
            grads.append(clef._norm_pool_backward(*args)[3])
        for tokens in (2 * 64, 2 * 13):
            free = rec.free[(width, tokens, hidden)][1:]
            assert (min(free) >= 1022) is (force and tokens % 128 != 0), rec.free
    assert _rel(grads[1], grads[0]) < 1e-5


def test_the_traced_lora_op_and_the_qat_adapter_use_it(ktail, monkeypatch):
    from unsloth.kernels import utils
    from unsloth.models import _qat_lora_merged as qat

    if not utils._HAS_LORA_FIRST_OP:
        pytest.skip("needs torch.library.custom_op")
    seen, real = [], fast_lora.tokens_mm
    counted = lambda a, b: seen.append((*a.shape, b.shape[1])) or real(a, b)  # noqa: E731
    monkeypatch.setattr(fast_lora, "tokens_mm", counted)
    monkeypatch.setattr(qat, "tokens_mm", counted)
    X, Wt, XA, Bt = (torch.randn(s) for s in ((77, 128), (128, 192), (77, 8), (8, 192)))
    grads = []
    for force in (False, True):
        ktail(force)
        Bt_ = Bt.clone().requires_grad_()
        torch.ops.unsloth.lora_first_addmm(X, Wt, XA, Bt_, 0.5).square().sum().backward()
        weight, z = torch.randn(192, 8).fill_(0.5).requires_grad_(), XA
        qat._MergedAdapterGrad.apply(X @ Wt, z, weight, 0.5).square().sum().backward()
        grads.append((Bt_.grad, weight.grad))
    assert seen == [(8, 77, 192), (192, 77, 8)] * 2
    for plain, padded in zip(*grads):
        assert _rel(padded, plain) < 1e-5


def test_the_lora_op_compiles_with_the_copy(ktail):
    from functorch.compile import make_boxed_func
    from torch._dynamo.backends.common import aot_autograd

    from unsloth.kernels import utils

    if not utils._HAS_LORA_FIRST_OP:
        pytest.skip("needs torch.library.custom_op")
    ktail(True)
    names = []

    def compiler(graph, inputs):
        names.extend(str(n.target) for n in graph.graph.nodes)
        return make_boxed_func(graph.forward)

    X, W, A, B = (torch.randn(s) for s in ((77, 128), (192, 128), (8, 128), (192, 8)))
    step = lambda B: utils.matmul_lora(X, W, None, A, B, 0.5)  # noqa: E731
    grads = []
    for fn in (
        step,
        torch.compile(step, backend = aot_autograd(fw_compiler = compiler), fullgraph = True),
    ):
        B_ = B.clone().requires_grad_()
        fn(B_).square().sum().backward()
        grads.append(B_.grad)
    assert any("lora_first_addmm" in n for n in names) and any("cat" in n for n in names), names
    assert _rel(grads[1], grads[0]) < 1e-5


@pytest.mark.parametrize(
    "hip, tag, padded",
    [
        ("7.2.26015", "7.2", True),
        ("7.14.60850", "7.14.1", True),
        ("7.15.26333", "10.0", True),
        ("7.16.26385", "10.1", False),
        ("7.17.26434", "10.2", False),
        (None, "10.0", True),
        (None, "10.1", False),
        ("unknown", "10.1", True),
    ],
)
def test_no_padding_from_rocm_10_1(monkeypatch, hip, tag, padded):
    monkeypatch.setattr(fast_lora, "_KTAIL_OFF", False)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.version, "__version__", f"2.16.0+rocm{tag}")
    monkeypatch.setattr(torch, "__version__", f"2.16.0+rocm{tag}")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(gcnArchName = "gfx1201")
    )
    assert (0 in fast_lora._ktail_device_indices()) is padded
