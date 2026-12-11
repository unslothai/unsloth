# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muon's Gram-space Newton-Schulz on CUDA (UNSLOTH_MUON_GRAM_NS): the restarted Gram recurrence equals the direct
iteration in fp64, dispatch (aspect, card table, replicas, kill switch), failure fallback, and on a real GPU fp64
oracle error within the direct bfloat16 path's own."""

import importlib.util
import os
import sys
import types

import pytest
import torch
from real_accelerator import has_real_cuda

_OPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "optimizers"
)
CO = (3.4445, -4.7750, 2.0315)


def _load():
    name = "_test_muon_gram_ns_muon"
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, "muon.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _kernel_module():
    pytest.importorskip("triton")
    name = "_test_muon_gram_ns_kernel"
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, "muon_half_gram.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(name, None)
        # Some Triton releases (3.2) query the active GPU driver when the autotuned kernels are defined.
        if has_real_cuda():
            raise
        pytest.skip(f"the Triton kernel module needs a GPU driver to import here: {exc!r}")
    return module


def _torch_sym_gram(
    X,
    Y = None,
    alpha = 1.0,
    beta = 0.0,
    W = None,
    scale = None,
):
    """The kernel's contract: float32 accumulate and epilogue (float64 stays float64), stored in X's dtype."""
    W = X if W is None else W
    acc = torch.float64 if X.dtype == torch.float64 else torch.float32
    out = alpha * torch.bmm(X.to(acc), W.to(acc).mT)
    out = out if Y is None else out + beta * Y.to(acc)
    out = out if scale is None else out * scale.to(acc).view(-1, 1, 1)
    return out.to(X.dtype)


def _ns64(X, steps = 5):
    Y = X.double()
    tall = Y.size(-2) > Y.size(-1)
    Y = Y.mT if tall else Y
    Y = Y / torch.linalg.vector_norm(Y, dim = (-2, -1), keepdim = True)
    for _ in range(steps):
        A = Y @ Y.mT
        Y = CO[0] * Y + (CO[1] * A + CO[2] * A @ A) @ Y
    return Y.mT if tall else Y


def _cuda_like(
    monkeypatch,
    M,
    name = "NVIDIA L4",
):
    monkeypatch.setattr(M, "_on_cuda", lambda Y: True)
    monkeypatch.setattr(M, "_capturing", lambda device: False)
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: object())
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: name)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.version, "hip", None)
    M._HALF_GRAM_ROWS_BY_DEVICE.clear()


@pytest.mark.parametrize("blocks", [(3, 2), (2, 3), (5,), (1, 1, 1, 1, 1), (2, 2, 1)])
@pytest.mark.parametrize("shape", [(1, 12, 40), (3, 16, 24)])
def test_restarted_gram_recurrence_equals_direct_newton_schulz_in_fp64(monkeypatch, blocks, shape):
    """The algebra: Q / R updates with the a I folded into the epilogues give the direct iterate exactly."""
    kernel = _kernel_module()
    monkeypatch.setattr(kernel, "sym_gram", _torch_sym_gram)
    g = torch.Generator().manual_seed(0)
    X = torch.randn(*shape, generator = g, dtype = torch.float64)
    X = X / torch.linalg.vector_norm(X, dim = (-2, -1), keepdim = True)
    out = kernel.gram_newton_schulz_sym([X.clone()], CO, blocks, inner = torch.float64)
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, _ns64(X, sum(blocks)), rtol = 1e-9, atol = 1e-9)


def test_blocks_restart_every_two_steps():
    M = _load()
    assert M._gram_gpu_blocks(5) == (2, 2, 1)
    assert M._gram_gpu_blocks(3) == (2, 1)
    assert M._gram_gpu_blocks(4) == (2, 2)
    assert M._gram_gpu_blocks(1) == (1,)


def test_dispatch(monkeypatch):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_GRAM_NS", raising = False)
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    wide = torch.empty(1, 2048, 6144, dtype = torch.bfloat16)
    with torch.no_grad():
        assert M._use_gram_gpu(wide, torch.bfloat16, 5)  # on by default
        monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
        assert M._use_gram_gpu(wide, torch.bfloat16, 5)
        assert M._use_gram_gpu(torch.empty(2048, 3072, dtype = torch.bfloat16), torch.bfloat16, 5)
        # Square-ish: no FLOP saving over the direct half-Gram.
        assert not M._use_gram_gpu(torch.empty(2048, 3000, dtype = torch.bfloat16), torch.bfloat16, 5)
        # Under the card's work gate (L4), and a short side under the tile floor however many experts.
        assert not M._use_gram_gpu(torch.empty(512, 2048, dtype = torch.bfloat16), torch.bfloat16, 5)
        assert not M._use_gram_gpu(
            torch.empty(512, 128, 2048, dtype = torch.bfloat16), torch.bfloat16, 5
        )
        assert not M._use_gram_gpu(wide, torch.float32, 5)
        assert not M._use_gram_gpu(wide.float(), torch.float32, 5)
        assert not M._use_gram_gpu(wide, torch.bfloat16, 0)
        monkeypatch.setattr(
            M, "_replica_ranks", lambda: True
        )  # DDP replicas keep the agreed direct path
        assert not M._use_gram_gpu(wide, torch.bfloat16, 5)
        monkeypatch.setattr(M, "_replica_ranks", lambda: False)
        monkeypatch.setattr(M, "_compiling", lambda: True)
        assert not M._use_gram_gpu(wide, torch.bfloat16, 5)
        monkeypatch.setattr(M, "_compiling", lambda: False)
        for off in ("0", "false", "off"):
            monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", off)
            assert not M._use_gram_gpu(wide, torch.bfloat16, 5)
        monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
        monkeypatch.setenv(
            "UNSLOTH_MUON_HALF_GRAM", "0"
        )  # the half-Gram switch turns both kernels off
        assert not M._use_gram_gpu(wide, torch.bfloat16, 5)


def _work(count, m, n):
    return count * m * m * n


@pytest.mark.parametrize(
    "name", ["NVIDIA L4", "NVIDIA A100-SXM4-80GB", "NVIDIA RTX PRO 6000 Blackwell Server Edition"]
)
def test_work_gate_takes_expert_stacks(monkeypatch, name):
    """Below the half-Gram row gate a stack takes the Gram-space path once count * m * m * n reaches the card's
    measured minimum; one expert alone does not. Unlisted cards keep the current path."""
    M = _load()
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M, name)
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    words = set(name.replace("-", " ").split())
    floor = next(w for names, w in M._GRAM_GPU_MIN_WORK if words.issuperset(names))
    for m, n in ((768, 2048), (512, 2048), (1024, 4096)):
        enough = -(-floor // _work(1, m, n))
        with torch.no_grad():
            assert M._use_gram_gpu(
                torch.empty(enough, m, n, dtype = torch.bfloat16), torch.bfloat16, 5
            )
            if enough > 1:
                small = torch.empty(enough - 1, m, n, dtype = torch.bfloat16)
                assert not M._use_gram_gpu(small, torch.bfloat16, 5)
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: "NVIDIA H100 80GB HBM3")
    with torch.no_grad():
        assert not M._use_gram_gpu(
            torch.empty(64, 768, 2048, dtype = torch.bfloat16), torch.bfloat16, 5
        )
    # "RTX 6000 Ada" shares a word with the listed Blackwell card but is a different card.
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda index = None: "NVIDIA RTX 6000 Ada Generation"
    )
    with torch.no_grad():
        assert not M._use_gram_gpu(
            torch.empty(64, 768, 2048, dtype = torch.bfloat16), torch.bfloat16, 5
        )


def test_gram_stack_cap(monkeypatch):
    """On a small card the 8 MB cap holds 2 experts of 768 x 2048; shapes the Gram-space path can take get the
    larger cap, so a stack carries enough work. Others (square, too thin, kill switches, CPU) keep the usual cap."""
    M = _load()
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(M, "_stack_bytes", lambda device: M._SMALL_GPU_STACK_BYTES)
    monkeypatch.setattr(M, "_per_matrix_device", lambda device: False)
    bf16 = torch.bfloat16
    per = lambda m, n, **kw: M._per_stack(cuda, m, n, bf16, bf16, **kw)
    gram = M._GRAM_GPU_STACK_BYTES // (768 * 2048 * 2)
    assert per(768, 2048) == per(2048, 768) == gram
    assert _work(gram, 768, 2048) >= dict(M._GRAM_GPU_MIN_WORK)[("L4",)]
    assert per(768, 2048, gram = False) == 2
    assert per(1024, 1024) == 4  # square: no Gram-space saving
    assert per(2048, 6144) == 1  # past the L4 row gate: the usual cap
    assert per(128, 2048) == M._SMALL_GPU_STACK_BYTES // (128 * 2048 * 2)
    assert M._per_stack(
        cuda, 768, 2048, torch.float16, torch.float32
    ) == M._SMALL_GPU_STACK_BYTES // (768 * 2048 * 4)
    assert M._per_stack(torch.device("cpu"), 768, 2048, bf16, bf16) == 2
    for env, off in (("UNSLOTH_MUON_GRAM_NS", "0"), ("UNSLOTH_MUON_HALF_GRAM", "0")):
        monkeypatch.setenv(env, off)
        assert per(768, 2048) == 2
        monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
        monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    monkeypatch.delenv("UNSLOTH_MUON_GRAM_NS")  # on by default: unset takes the Gram cap
    assert per(768, 2048) == M._GRAM_GPU_STACK_BYTES // (768 * 2048 * 2)
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    # A full Gram-cap stack of an eligible shape clears the small card's work gate.
    for m in (256, 512, 768, 1024, 1536):
        count = M._GRAM_GPU_STACK_BYTES // (m * 4 * m * 2)
        assert _work(count, m, 4 * m) >= dict(M._GRAM_GPU_MIN_WORK)[("L4",)]


def test_chunk_layout_stacks_experts_for_the_gram_path(monkeypatch):
    M = _load()
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    monkeypatch.setattr(M, "_stack_bytes", lambda device: M._SMALL_GPU_STACK_BYTES)
    monkeypatch.setattr(M, "_per_matrix_device", lambda device: False)
    monkeypatch.setattr(M, "_ns_dtype", lambda device, ns_dtype: torch.bfloat16)
    grads = [M._Matrix((128, 768, 2048), torch.device("cuda", 0))]
    counts = [c[1] for c in M._chunk_layout(grads, None)]
    gram = M._GRAM_GPU_STACK_BYTES // (768 * 2048 * 2)
    assert sum(counts) == 128 and max(counts) == gram
    assert max(c[1] for c in M._chunk_layout(grads, None, gram = False)) == 2


def test_gram_stack_cap_only_where_the_gram_path_can_run(monkeypatch):
    """No kernel or fp16 accumulation: the usual cap. DDP replicas: the step lays out with the usual cap."""
    M = _load()
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    cuda = torch.device("cuda", 0)
    assert M._gram_stack_bytes(cuda, 768, 2048, torch.bfloat16) == M._GRAM_GPU_STACK_BYTES
    matmul = torch.backends.cuda.matmul
    monkeypatch.setattr(
        torch.backends.cuda, "matmul", types.SimpleNamespace(allow_fp16_accumulation = True)
    )
    assert M._gram_stack_bytes(cuda, 768, 2048, torch.bfloat16) == 0
    monkeypatch.setattr(torch.backends.cuda, "matmul", matmul)
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: None)
    assert M._gram_stack_bytes(cuda, 768, 2048, torch.bfloat16) == 0
    seen = []
    monkeypatch.setattr(
        M, "_chunk_layout", lambda grads, ns_dtype, gram = True: seen.append(gram) or []
    )
    monkeypatch.setattr(M, "_replica_ranks", lambda: True)
    p = torch.nn.Parameter(torch.zeros(4, 8))
    p.grad = torch.ones(4, 8)
    M.UnslothMuon([p], lr = 1e-3).step()
    assert seen and not any(seen), seen


def test_planner_prices_work_gated_shapes(monkeypatch):
    """Memory planners price the Gram-space path down to _GRAM_GPU_MIN_SIDE rows on a work-gate card only."""
    M = _load()
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    cuda = torch.device("cuda", 0)
    assert M._gram_gpu_planned_rows(cuda) == M._GRAM_GPU_MIN_SIDE
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    M._HALF_GRAM_ROWS_BY_DEVICE.clear()
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: "NVIDIA H100 80GB HBM3")
    assert M._gram_gpu_planned_rows(cuda) == M._half_gram_rows(cuda)
    monkeypatch.delenv("UNSLOTH_MUON_GRAM_NS")  # on by default
    assert M._gram_gpu_planned_rows(cuda) == M._half_gram_rows(cuda)
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "0")
    assert M._gram_gpu_planned_rows(cuda) is None


def _on_cpu(monkeypatch, M, kernel, gram):
    _cuda_like(monkeypatch, M)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: kernel)
    monkeypatch.setattr(M, "_HALF_GRAM_BROKEN", [])
    monkeypatch.setattr(kernel, "sym_gram", gram)


@pytest.mark.parametrize("shape", [(16, 40), (40, 16), (2, 16, 40), (2, 40, 16)])
def test_wide_and_tall_inputs_route_through_the_gram_path(monkeypatch, shape):
    """2-D and stacked, wide and tall (transposed in): same result as the fp64 oracle to float16 precision."""
    M = _load()
    kernel = _kernel_module()
    _on_cpu(monkeypatch, M, kernel, _torch_sym_gram)
    X = torch.randn(*shape, generator = torch.Generator().manual_seed(1))
    before = M._GRAM_GPU_CALLS["triton"]
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X.to(torch.bfloat16), CO, 5, 1e-7)
    assert M._GRAM_GPU_CALLS["triton"] == before + 1
    assert out.shape == X.shape and out.dtype == torch.bfloat16
    ref = _ns64(X.to(torch.bfloat16))
    assert (out.double() - ref).norm() / ref.norm() < 3e-2


@pytest.mark.parametrize("fail", ["gram", "epilogue", "gram_oom", "epilogue_oom"])
def test_first_kernel_failure_hands_the_input_back(monkeypatch, fail):
    """A compile / tune failure in either specialization before the input is consumed: the direct path runs on the
    untouched input and gives the kill-switch result bit for bit."""
    M = _load()
    kernel = _kernel_module()
    X = torch.randn(16, 40, dtype = torch.bfloat16, generator = torch.Generator().manual_seed(2))
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "0")
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    with torch.no_grad():
        expected = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    error = torch.cuda.OutOfMemoryError if fail.endswith("oom") else RuntimeError
    calls = []

    def gram(
        X,
        Y = None,
        **kwargs,
    ):
        calls.append(Y is not None)
        if (Y is not None) == fail.startswith("epilogue"):
            raise error("injected")
        return _torch_sym_gram(X, Y, **kwargs)

    _on_cpu(monkeypatch, M, kernel, gram)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    monkeypatch.setattr(M, "_use_half_gram", lambda Y, dtype: True)
    real_half = M._half_gram_ns
    monkeypatch.setattr(M, "_half_gram_ns", lambda box, *a: None)  # the direct fallback: cuBLAS
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    assert real_half is not None
    assert torch.equal(out, expected)
    assert calls == ([False] if fail.startswith("gram") else [False, True])
    assert bool(M._HALF_GRAM_BROKEN) is not fail.endswith("oom")


_skip_no_cuda_triton = pytest.mark.skipif(
    not has_real_cuda()
    or torch.version.hip is not None
    or importlib.util.find_spec("triton") is None,
    reason = "needs CUDA and Triton",
)


def needs_cuda_triton(fn):
    return pytest.mark.gpu(_skip_no_cuda_triton(fn))


def _spectrum(m, n, kind, g):
    U, _ = torch.linalg.qr(torch.randn(m, m, generator = g, device = "cuda", dtype = torch.float64))
    V, _ = torch.linalg.qr(torch.randn(n, m, generator = g, device = "cuda", dtype = torch.float64))
    if kind == "power":
        s = torch.arange(1, m + 1, device = "cuda", dtype = torch.float64) ** -1.0
    elif kind == "steep":
        s = torch.logspace(0, -6, m, device = "cuda", dtype = torch.float64)
    else:
        s = torch.cat(
            [torch.ones(16, device = "cuda", dtype = torch.float64), torch.full((m - 16,), 1e-3, device = "cuda", dtype = torch.float64)]
        )  # fmt: skip
    return (U * s) @ V.T


@needs_cuda_triton
@pytest.mark.parametrize("kind", ["gauss", "power", "steep", "lowrank"])
@pytest.mark.parametrize(
    "shape",
    [(2048, 6144), (6144, 2048), (2, 2048, 3072), (8, 768, 2048), (8, 2048, 768), (16, 512, 2048)],
)
def test_gram_matches_fp64_within_the_direct_paths_error(monkeypatch, kind, shape):
    M = _load()
    g = torch.Generator(device = "cuda").manual_seed(0)
    if kind == "gauss":
        X64 = torch.randn(*shape, generator = g, device = "cuda", dtype = torch.float64)
    else:
        m, n = min(shape[-2:]), max(shape[-2:])
        X64 = torch.stack(
            [_spectrum(m, n, kind, g) for _ in range(shape[0] if len(shape) == 3 else 1)]
        )
        X64 = X64 if shape[-2] <= shape[-1] else X64.mT
        X64 = X64.reshape(shape)
    ref = _ns64(X64)
    X = X64.to(torch.bfloat16)

    def run(gram, half):
        monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", gram)
        monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", half)
        before = M._GRAM_GPU_CALLS["triton"]
        with torch.no_grad():
            out = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
        return out, M._GRAM_GPU_CALLS["triton"] - before

    direct, n0 = run("0", "force")
    gram, n1 = run("1", "force")
    assert (n0, n1) == (0, 1), "the Gram path did not run (or ran when switched off)"
    assert gram.shape == X.shape and gram.dtype == torch.bfloat16
    e_direct = ((direct.double() - ref).norm() / ref.norm()).item()
    e_gram = ((gram.double() - ref).norm() / ref.norm()).item()
    assert e_gram <= 1.25 * e_direct + 2e-3, (e_gram, e_direct)


@needs_cuda_triton
def test_expert_stack_takes_the_gram_path_when_enabled(monkeypatch):
    """UNSLOTH_MUON_GRAM_NS=1 on a listed card: a full stack of 768 x 2048 experts runs the Gram-space path (its fp64
    error within the cuBLAS path's), one expert alone keeps the direct path."""
    M = _load()
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    if M._gram_gpu_min_work(torch.device("cuda", 0)) is None:
        pytest.skip(
            reason = "this GPU is not on _GRAM_GPU_MIN_WORK, so the work gate never fires here"
        )
    count = M._GRAM_GPU_STACK_BYTES // (768 * 2048 * 2)
    X64 = torch.randn(
        count,
        768,
        2048,
        generator = torch.Generator(device = "cuda").manual_seed(0),
        device = "cuda",
        dtype = torch.float64,
    )
    ref = _ns64(X64)
    X = X64.to(torch.bfloat16)
    before = M._GRAM_GPU_CALLS["triton"]
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
        M.zeropower_via_newtonschulz(X[0], CO, 5, 1e-7)
    assert M._GRAM_GPU_CALLS["triton"] == before + 1
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "0")
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    with torch.no_grad():
        direct = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    err = lambda Y: ((Y.double() - ref).norm(dim = (-2, -1)) / ref.norm(dim = (-2, -1))).max().item()
    assert err(out) <= 1.25 * err(direct) + 2e-3, (err(out), err(direct))


@needs_cuda_triton
def test_sym_gram_second_operand_defaults_to_the_first():
    kernel = _kernel_module()
    X = torch.randn(2, 256, 512, device = "cuda", dtype = torch.bfloat16)
    assert torch.equal(kernel.sym_gram(X), kernel.sym_gram(X, W = X))
    A = kernel.sym_gram(X).float()
    P = (A @ A).to(torch.bfloat16)  # commuting symmetric pair
    out = kernel.sym_gram(P, A.to(torch.bfloat16), alpha = 1.0, beta = 0.5, W = A.to(torch.bfloat16))
    ref = P.float() @ A + 0.5 * A
    assert (out.float() - ref).abs().max() / ref.abs().max() < 2e-2


def test_replica_tile_agreement_ignores_float16_gram_space_entries():
    """A rank that ran the Gram-space path on an owned stack holds float16 tuner entries under the same shape
    prefix: the replica agreement must read and pin only the bfloat16 entries."""
    M = _load()

    class _Syrk:
        configs = ["c0", "c1", "c2"]
        cache = {
            (2048, 6144, 1, False, "torch.float16", "torch.float16"): "c2",
            (2048, 6144, 1, False, "torch.bfloat16", "torch.bfloat16"): "c1",
        }

    class _Kernel:
        _syrk = _Syrk()

    key = (2048, 6144, 1, False)
    assert M._half_gram_config(_Kernel, key) == 1
    assert M._pin_half_gram_config(_Kernel, key, 0)
    assert _Syrk.cache[(2048, 6144, 1, False, "torch.bfloat16", "torch.bfloat16")] == "c0"
    assert _Syrk.cache[(2048, 6144, 1, False, "torch.float16", "torch.float16")] == "c2"
    # Triton builds without dtypes in the key keep matching on the prefix alone.
    _Syrk.cache = {(2048, 6144, 1, False): "c2"}
    assert M._half_gram_config(_Kernel, key) == 2


@pytest.mark.parametrize(
    "coefficients, ok",
    [
        (CO, True),
        ((2.0, -1.5, 0.5), False),  # validated for the default coefficients only
        ((1.0, 1.0, 0.0), False),
        ((48.0, -96.0, 49.0), False),  # 48^3 overflows the float16 accumulator
        ((64.0, -63.0, 0.0), False),
        ((torch.tensor(3.4445), -4.7750, 2.0315), False),  # Triton takes `a` as a scalar argument
    ],
)
def test_gram_path_only_for_coefficients_float16_can_hold(monkeypatch, coefficients, ok):
    M = _load()
    kernel = _kernel_module()
    _on_cpu(monkeypatch, M, kernel, _torch_sym_gram)
    X = torch.zeros(16, 40, dtype = torch.bfloat16)
    X[0, 0] = 1
    assert M._gram_gpu_coefficients_ok(coefficients) is ok
    before = M._GRAM_GPU_CALLS["triton"]
    monkeypatch.setattr(M, "_half_gram_ns", lambda box, *a: None)
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X, coefficients, 3, 1e-7)
    assert M._GRAM_GPU_CALLS["triton"] == before + int(ok)
    assert torch.isfinite(out).all()


def test_tall_input_enters_the_gram_iteration_row_major(monkeypatch):
    """A tall stack arrives transposed (column-major): every Gram sees one row-major layout from the first call."""
    kernel = _kernel_module()
    strides = []

    def gram(
        X,
        Y = None,
        alpha = 1.0,
        beta = 0.0,
        W = None,
        scale = None,
    ):
        if Y is None:
            strides.append(X.stride())
        return _torch_sym_gram(X, Y, alpha, beta, W, scale)

    monkeypatch.setattr(kernel, "sym_gram", gram)
    X = torch.randn(2, 40, 16, dtype = torch.bfloat16).mT
    X = X / torch.linalg.vector_norm(X.float(), dim = (-2, -1), keepdim = True).to(X.dtype)
    kernel.gram_newton_schulz_sym([X], CO, (3, 2))
    assert len(strides) == 2 and strides[0] == strides[1] == (16 * 40, 40, 1)


def test_owner_round_planner_prices_the_gram_space_peak():
    M = _load()
    mn, ss = 2048 * 3072, 2048**2
    peak, kept = M._ns_stack_bytes(10, 2048, 3072, 2, 2, 2048)
    assert peak == 10 * 2 * max(2 * mn + 2 * ss, mn + 4 * ss) and kept == 10 * 2 * mn
    # Square and float32 stacks keep the direct-iteration price.
    mm = 2048 * 2048
    assert M._ns_stack_bytes(3, 2048, 2048, 2, 2, 2048)[0] == 3 * 2 * max(mm + 2 * mm, 2 * mm + mm)
    assert M._ns_stack_bytes(10, 2048, 3072, 4, 4, 2048)[0] == 10 * 4 * max(
        mn + 2 * ss, 2 * mn + ss
    )
    # float16 NS (float32 stack) never takes the Gram-space path.
    assert M._ns_stack_bytes(4, 2048, 3072, 4, 2, 2048)[0] == 4 * max(
        6 * mn, 2 * max(mn + 2 * ss, 2 * mn + ss)
    )


def test_owner_round_planner_prices_the_direct_path_where_the_gram_space_cannot_run(monkeypatch):
    M = _load()
    mn, ss = 2048 * 3072, 2048**2
    direct = 10 * 2 * max(mn + 2 * ss, 2 * mn + ss)
    assert M._ns_stack_bytes(10, 2048, 3072, 2, 2)[0] == direct  # no Gram-space on the device
    assert (
        M._ns_stack_bytes(10, 2048, 3072, 2, 2, 4096)[0] == direct
    )  # short side below the card's rows
    _cuda_like(monkeypatch, M)
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    assert M._gram_gpu_planned_rows(torch.device("cuda", 0)) == M._GRAM_GPU_MIN_SIDE  # L4 work gate
    assert M._gram_gpu_planned_rows(torch.device("cpu")) is None
    for env, on in (("UNSLOTH_MUON_GRAM_NS", "1"), ("UNSLOTH_MUON_HALF_GRAM", "1")):
        monkeypatch.setenv(env, "0")
        assert M._gram_gpu_planned_rows(torch.device("cuda", 0)) is None
        monkeypatch.setenv(env, on)
    monkeypatch.delenv("UNSLOTH_MUON_GRAM_NS")  # on by default: unset prices the Gram-space path
    assert M._gram_gpu_planned_rows(torch.device("cuda", 0)) == M._GRAM_GPU_MIN_SIDE
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")
    assert M._gram_gpu_planned_rows(torch.device("cuda", 0)) == 0


def test_weak_rows_survive_the_float16_iterate(monkeypatch):
    """Rows ~1e-7 of the strongest normalize below float16's smallest subnormal: the scaled iterate keeps them."""
    kernel = _kernel_module()
    monkeypatch.setattr(kernel, "sym_gram", _torch_sym_gram)
    X = torch.full((1, 16, 40), 1e-7, dtype = torch.float64)
    X[..., 1::2] *= -1
    X[:, 0] = 1
    X = X + 1e-8 * torch.randn(
        X.shape, generator = torch.Generator().manual_seed(3), dtype = torch.float64
    )
    X = (X / torch.linalg.vector_norm(X)).to(torch.bfloat16)
    assert X[:, 1:].abs().max() < 6e-8  # rounds to zero in float16
    out = kernel.gram_newton_schulz_sym([X.clone()], CO, (3, 2)).double()
    ref = _ns64(X)
    weak, weak_ref = out[:, 1:].norm(), ref[:, 1:].norm()
    assert weak_ref > 0 and abs(weak - weak_ref) / weak_ref < 0.2, (weak, weak_ref)


@needs_cuda_triton
def test_weak_rows_keep_their_update_on_cuda(monkeypatch):
    """One dominant row, the rest ~2e-6: normalized, the weak rows sit below float16's subnormals unless scaled."""
    M = _load()
    X = torch.full((2048, 6144), 2.25e-6, device = "cuda", dtype = torch.float64)
    X[:, 1::2] *= -1
    X[0] = 1
    ref = _ns64(X)
    X = X.to(torch.bfloat16)
    outs = {}
    for gram in ("0", "1"):
        monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", gram)
        monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")
        with torch.no_grad():
            outs[gram] = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7).double()
    e_direct, e_gram = (((outs[g] - ref).norm() / ref.norm()).item() for g in ("0", "1"))
    assert e_gram <= 1.25 * e_direct + 2e-3, (e_gram, e_direct)
    assert outs["1"][1:].norm() > 0.5 * ref[1:].norm()


@pytest.mark.parametrize("at", [3, 4, 5, 6])  # the first (2-step) block makes 6 calls
def test_out_of_memory_in_the_first_block_hands_the_input_back(monkeypatch, at):
    """Out of memory after the input was released but inside the first block: the direct path still runs on it."""
    M = _load()
    kernel = _kernel_module()
    X = torch.randn(16, 40, dtype = torch.bfloat16, generator = torch.Generator().manual_seed(4))
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "0")
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    with torch.no_grad():
        expected = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    calls = []

    def gram(*args, **kwargs):
        calls.append(1)
        if len(calls) == at:
            raise torch.cuda.OutOfMemoryError("injected")
        return _torch_sym_gram(*args, **kwargs)

    _on_cpu(monkeypatch, M, kernel, gram)
    monkeypatch.setattr(M, "_HALF_GRAM_OOM_SHAPES", set())
    monkeypatch.setattr(M, "_half_gram_ns", lambda box, *a: None)  # the direct fallback: cuBLAS
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    assert torch.equal(out, expected)
    assert M._HALF_GRAM_OOM_SHAPES


def test_out_of_memory_after_the_first_block_hands_back_the_partial_iterate(monkeypatch):
    """A later block failing hands back the iterate of the completed blocks (GramPartial) instead of raising."""
    kernel = _kernel_module()
    calls = []

    def gram(*args, **kwargs):
        calls.append(1)
        if len(calls) == 11:  # the second block's first Gram (the first, 3-step block makes 10)
            raise torch.cuda.OutOfMemoryError("injected")
        return _torch_sym_gram(*args, **kwargs)

    monkeypatch.setattr(kernel, "sym_gram", gram)
    X = torch.randn(1, 16, 40, dtype = torch.bfloat16)
    X = X / torch.linalg.vector_norm(X.float()).to(X.dtype)
    box = [X.clone()]
    with pytest.raises(kernel.GramPartial) as info:
        kernel.gram_newton_schulz_sym(box, CO, (3, 2))
    assert info.value.steps_done == 3 and info.value.oom
    assert len(box) == 1 and box[0].shape == X.shape and box[0].dtype == X.dtype
    ref = _ns64_raw(X, 3)
    assert (box[0].double() - ref).norm() / ref.norm() < 2e-2


@pytest.mark.parametrize("at", [7, 8, 11, 13])  # second block (calls 7-12), third block (13)
def test_out_of_memory_in_a_later_block_finishes_on_the_direct_path(monkeypatch, at):
    """Through zeropower_via_newtonschulz: the remaining steps run on the direct path, the shape is remembered, and
    the result matches the fp64 iteration to the Gram path's own precision."""
    M = _load()
    kernel = _kernel_module()
    calls = []

    def gram(*args, **kwargs):
        calls.append(1)
        if len(calls) == at:
            raise torch.cuda.OutOfMemoryError("injected")
        return _torch_sym_gram(*args, **kwargs)

    _on_cpu(monkeypatch, M, kernel, gram)
    monkeypatch.setattr(M, "_HALF_GRAM_OOM_SHAPES", set())
    X = torch.randn(16, 40, dtype = torch.bfloat16, generator = torch.Generator().manual_seed(5))
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)  # the shape is now out: cuBLAS finishes
    assert M._HALF_GRAM_OOM_SHAPES
    done = 4 if at >= 13 else 2  # blocks (2, 2, 1)
    err = lambda k: ((out.double() - _ns64(X, k)).norm() / _ns64(X, k).norm()).item()  # noqa: E731
    # 5 steps in all: not the partial iterate alone, nor 5 more steps on top of it
    assert err(5) < 3e-2 and err(5) < 0.5 * min(err(done), err(done + 5)), (
        err(5),
        err(done),
        err(done + 5),
    )


def test_more_steps_than_validated_take_the_direct_path(monkeypatch):
    M = _load()
    _cuda_like(monkeypatch, M)
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    wide = torch.empty(1, 2048, 6144, dtype = torch.bfloat16)
    assert M._use_gram_gpu(wide, torch.bfloat16, 5, CO)
    assert not M._use_gram_gpu(wide, torch.bfloat16, 6, CO)
    assert not M._use_gram_gpu(wide, torch.bfloat16, 25, CO)


@needs_cuda_triton
def test_two_row_gradient_keeps_the_recurrence_symmetric(monkeypatch):
    """Rounded B R products are not symmetric inside diagonal tiles; unsymmetrized, P R P amplifies it."""
    M = _load()
    X = torch.zeros(2048, 6144, device = "cuda", dtype = torch.float64)
    X[0, :8] = torch.tensor([2.0, -2, -2, -2, 2, 2, 2, 2])
    X[1, :8] = torch.tensor([-4.0, 4, 4, 4, -4, -4, 0, 0])
    ref = _ns64(X)
    X = X.to(torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")
    errors = {}
    for gram in ("0", "1"):
        monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", gram)
        with torch.no_grad():
            out = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7).double()
        errors[gram] = ((out - ref).norm() / ref.norm()).item()
    assert errors["1"] <= 1.25 * errors["0"] + 2e-3, errors


@needs_cuda_triton
def test_second_operand_products_store_symmetric_tiles():
    kernel = _kernel_module()
    A = torch.randn(1, 512, 512, device = "cuda", dtype = torch.float16)
    R = (A @ A.mT / 512).half()
    B = (R.float() @ R.float()).half()
    out = kernel.sym_gram(B, R, alpha = 1.0, beta = 0.5, W = R)
    assert torch.equal(out, out.mT)


def test_small_cross_terms_keep_the_weak_rows_sign(monkeypatch):
    """Strong rows of ones and weak rows ~5e-5 of them: unscaled, the cross terms of R, B and Q fall into float16's
    subnormals and the weak rows' update flips sign."""
    kernel = _kernel_module()
    monkeypatch.setattr(kernel, "sym_gram", _torch_sym_gram)
    X = torch.full((1, 64, 384), 5e-5, dtype = torch.float64)
    X[:, :32] = 1
    X = (X / torch.linalg.vector_norm(X)).to(torch.bfloat16)
    ref = _ns64(X)
    out = kernel.gram_newton_schulz_sym([X.clone()], CO, (3, 2)).double()
    weak, weak_ref = out[:, 32:], ref[:, 32:]
    assert torch.sign(weak).eq(torch.sign(weak_ref)).all()
    assert (weak - weak_ref).norm() / weak_ref.norm() < 0.1


def test_full_float16_accumulation_takes_the_direct_path(monkeypatch):
    M = _load()
    _cuda_like(monkeypatch, M)
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    wide = torch.empty(1, 2048, 6144, dtype = torch.bfloat16)
    assert M._use_gram_gpu(wide, torch.bfloat16, 5, CO)
    monkeypatch.setattr(
        torch.backends.cuda, "matmul", types.SimpleNamespace(allow_fp16_accumulation = True)
    )
    assert not M._use_gram_gpu(wide, torch.bfloat16, 5, CO)


def test_first_block_kernel_failure_hands_the_input_back(monkeypatch):
    """The two-operand specialization first compiles inside the first block, after the input was released."""
    M = _load()
    kernel = _kernel_module()
    X = torch.randn(16, 40, dtype = torch.bfloat16, generator = torch.Generator().manual_seed(5))
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "0")
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    with torch.no_grad():
        expected = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)

    def gram(*args, **kwargs):
        if kwargs.get("W") is not None:
            raise RuntimeError("injected compile failure")
        return _torch_sym_gram(*args, **kwargs)

    _on_cpu(monkeypatch, M, kernel, gram)
    monkeypatch.setattr(M, "_half_gram_ns", lambda box, *a: None)  # the direct fallback: cuBLAS
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    assert torch.equal(out, expected)
    assert M._HALF_GRAM_BROKEN


def _ns64_raw(X, steps = 5):
    """The iteration on X as given (already normalized by the caller, clamped for near-zero norms)."""
    Y = X.double()
    for _ in range(steps):
        A = Y @ Y.mT
        Y = CO[0] * Y + (CO[1] * A + CO[2] * A @ A) @ Y
    return Y


@pytest.mark.parametrize("norm", [1.0, 0.3, 1e-4, 1e-12, 1e-30, 0.0])
def test_float16_gram_keeps_near_zero_matrices(monkeypatch, norm):
    """A matrix whose norm was under Muon's eps reaches the Gram path below norm 1: per-matrix power-of-two scaling
    keeps it out of float16's subnormals (main flushed a 1e-30 matrix to zero: error 1.0). Mixed in one stack with a
    normalized matrix, whose result stays bitwise what it was without the scaling."""
    kernel = _kernel_module()
    monkeypatch.setattr(kernel, "sym_gram", _torch_sym_gram)
    g = torch.Generator().manual_seed(0)
    X = torch.randn(2, 64, 160, generator = g, dtype = torch.float64)
    X = X / torch.linalg.vector_norm(X, dim = (-2, -1), keepdim = True)
    X[1] *= norm
    Xb = X.to(torch.bfloat16)
    out = kernel.gram_newton_schulz_sym([Xb.clone()], CO, (2, 2, 1)).double()
    ref = _ns64_raw(Xb)
    for i in range(2):
        denom = ref[i].norm()
        err = ((out[i] - ref[i]).norm() / denom).item() if denom > 0 else out[i].abs().max().item()
        assert err < 2e-2, (
            norm,
            i,
            err,
        )  # float16 Gram: ~4e-3 on gaussians, the direct bfloat16 path ~1e-2
    # kappa = 1 for the normalized matrix: identical to scaling by the constant alone
    monkeypatch.setattr(kernel, "_kappa", lambda X, growth = 1.0: torch.ones(X.size(0), 1, 1))
    plain = kernel.gram_newton_schulz_sym([Xb.clone()], CO, (2, 2, 1)).double()
    assert torch.equal(plain[0], out[0])


def test_kappa_is_one_for_normalized_and_a_power_of_two_otherwise():
    kernel = _kernel_module()
    X = torch.randn(4, 8, 16, dtype = torch.bfloat16)
    X = X / torch.linalg.vector_norm(X.float(), dim = (-2, -1), keepdim = True).to(torch.bfloat16)
    X[1] *= 1e-12
    X[2] *= 0.0
    X[3] *= 0.75
    k = kernel._kappa(X).view(-1)
    assert k[0] == 1 and k[3] == 1  # within a factor 1.41 of norm 1
    assert k[1] == 2.0 ** round(-torch.log2(torch.tensor(1e-12)).item())
    assert k[2] == 2.0**kernel._KAPPA_LOG2_MAX  # zero matrix: capped, result stays 0
    assert torch.equal(torch.log2(k), torch.round(torch.log2(k)))


@pytest.mark.parametrize("norm", [1e-2, 3e-3, 1e-3, 1e-4, 1e-9, 1e-22, 1e-25, 1e-28, 1e-30, 1e-35])
@pytest.mark.parametrize("kind", ["single_entry", "outlier_column"])
def test_float16_gram_keeps_concentrated_near_zero_matrices_finite(monkeypatch, norm, kind):
    """A near-zero matrix grows by |a| per step until it saturates: lifted to norm 1 with its mass in one entry (or
    one column, an outlier channel's gradient) it overflowed float16 to inf. kappa is capped by that growth."""
    kernel = _kernel_module()
    monkeypatch.setattr(kernel, "sym_gram", _torch_sym_gram)
    g = torch.Generator().manual_seed(0)
    X = torch.zeros(64, 160, dtype = torch.float64)
    if kind == "single_entry":
        X[3, 7] = 1.0
    else:
        X[:, 5] = torch.randn(64, generator = g, dtype = torch.float64)
    Xb = (X / X.norm() * norm).to(torch.bfloat16)[None]
    out = kernel.gram_newton_schulz_sym([Xb.clone()], CO, (2, 2, 1)).double()
    assert torch.isfinite(out).all()
    ref = _ns64_raw(Xb)
    assert ((out - ref).norm() / ref.norm()).item() < 2e-2


def test_kappa_cap_follows_the_iteration_growth():
    kernel = _kernel_module()
    X = torch.zeros(3, 8, 16, dtype = torch.float32)
    X[:, 0, 0] = torch.tensor([1.0, 1e-2, 1e-30])
    k = kernel._kappa(X, 3.4445**5).view(-1)
    assert k[0] == 1  # normalized: unchanged
    peak = torch.clamp(X.flatten(1).norm(dim = 1) * k * 3.4445**5, max = kernel._KAPPA_SATURATION * k)
    assert (peak <= kernel._KAPPA_HEADROOM).all(), peak


@pytest.mark.parametrize("norm", [1.0, 1e-3, 1e-20, 1e-25, 1e-29])
def test_kappa_reads_the_norm_below_float32_square_underflow(norm):
    """Squares of entries below ~1e-19 underflow in float32: kappa still lifts the matrix out of float16's subnormals
    (to norm ~1, or within sqrt(m n) of it from the amax bound), never above norm ~1."""
    kernel = _kernel_module()
    X = torch.zeros(1, 8, 16, dtype = torch.float64)
    X[0, 2, 3], X[0, 5, 9] = 0.6, 0.8
    Xb = (X * norm).to(torch.bfloat16)
    true = torch.linalg.vector_norm(Xb.double()).item()
    scaled = true * kernel._kappa(Xb).item()
    low = 2**-0.6 if norm >= 1e-3 else 2**-0.6 / (8 * 16) ** 0.5
    assert low < scaled < 2**0.6, (norm, scaled)


def test_below_the_work_gate_keeps_the_usual_cap(monkeypatch):
    """20 experts of 512 x 768 on an L4 cannot reach the work gate even in one Gram-cap stack: they keep the usual
    8 MB cap (a 64 MB stack would only add memory on the direct path). Enough of them take the Gram cap."""
    M = _load()
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    monkeypatch.setattr(M, "_stack_bytes", lambda device: M._SMALL_GPU_STACK_BYTES)
    monkeypatch.setattr(M, "_per_matrix_device", lambda device: False)
    monkeypatch.setattr(M, "_ns_dtype", lambda device, ns_dtype: torch.bfloat16)
    cuda = torch.device("cuda", 0)
    usual = M._SMALL_GPU_STACK_BYTES // (512 * 768 * 2)
    gram = M._GRAM_GPU_STACK_BYTES // (512 * 768 * 2)
    assert _work(20, 512, 768) < dict(M._GRAM_GPU_MIN_WORK)[("L4",)] <= _work(gram, 512, 768)
    grads = [M._Matrix((20, 512, 768), cuda)]
    assert max(c[1] for c in M._chunk_layout(grads, None)) == usual
    grads = [M._Matrix((200, 512, 768), cuda)]
    assert max(c[1] for c in M._chunk_layout(grads, None)) == gram
    bf16 = torch.bfloat16
    assert M._per_stack(cuda, 512, 768, bf16, bf16, count = 20) == usual
    assert M._per_stack(cuda, 512, 768, bf16, bf16, count = 200) == gram


def test_layout_traces_without_device_queries(monkeypatch):
    """Traced steps never take the Gram-space path: the layout keeps the usual cap there without reading the card
    name or the fp16 accumulation flag (Dynamo cannot trace either)."""
    M = _load()
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "1")
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    M._GRAM_GPU_WORK_BY_DEVICE.clear()
    M._HALF_GRAM_ROWS_BY_DEVICE.clear()
    monkeypatch.setattr(M, "_stack_bytes", lambda device: M._SMALL_GPU_STACK_BYTES)
    monkeypatch.setattr(M, "_per_matrix_device", lambda device: False)
    cuda = torch.device("cuda", 0)

    def layout(x):
        return x + M._per_stack(cuda, 768, 2048, torch.bfloat16, torch.bfloat16)

    for options in ({"fullgraph": True}, {"fullgraph": True, "dynamic": True}):
        torch._dynamo.reset()
        out = torch.compile(layout, backend = "eager", **options)(torch.zeros(4))
        assert out[0].item() == M._SMALL_GPU_STACK_BYTES // (768 * 2048 * 2)
    torch._dynamo.reset()


@pytest.mark.parametrize("eight", [False, True])
def test_gram_cap_stack_out_of_memory_takes_the_usual_cap(monkeypatch, eight):
    """A Gram-cap stack that cannot be allocated is split into stacks of the usual cap: the step finishes with the
    same update as without the Gram cap, momentum (also 8-bit) sliced per expert."""
    M = _load()
    m, n, usual, gram = 32, 48, 4, 16
    monkeypatch.setattr(M, "_stack_bytes", lambda device: usual * m * n * 4)
    monkeypatch.setattr(M, "_per_matrix_device", lambda device: False)

    def run(cap, limit):
        torch.manual_seed(0)
        weights = [
            torch.nn.Parameter(torch.randn(12, m, n)),
            torch.nn.Parameter(torch.randn(m, n)),
            torch.nn.Parameter(torch.randn(5, m, n)),
        ]
        monkeypatch.setattr(M, "_gram_stack_bytes", lambda *a, **k: cap * m * n * 4)
        opt = M.UnslothMuon(weights, lr = 0.02, momentum_8bit = eight)
        empty, requests = torch.empty, []

        def limited(*shape, **kwargs):
            size = (
                tuple(shape[0])
                if len(shape) == 1 and isinstance(shape[0], (tuple, list))
                else shape
            )
            if len(size) == 3 and tuple(size[1:]) == (m, n):
                requests.append(size[0])
                if size[0] > limit:
                    raise torch.cuda.OutOfMemoryError("injected")
            return empty(*shape, **kwargs)

        for step in range(2):
            for w in weights:
                w.grad = torch.randn(w.shape, generator = torch.Generator().manual_seed(step))
            monkeypatch.setattr(torch, "empty", limited)
            try:
                opt.step()
            finally:
                monkeypatch.setattr(torch, "empty", empty)
        return [w.detach().clone() for w in weights], requests

    reference, _ = run(usual, 1 << 30)
    out, requests = run(gram, 2 * usual)
    assert any(r > 2 * usual for r in requests)  # the injected out of memory was hit
    for a, b in zip(out, reference):
        torch.testing.assert_close(a, b, rtol = 0, atol = 1e-6)


def test_directions_below_float16_range_stay_bounded(monkeypatch):
    """A direction whose normalized entries sit below float16's range after the matrix-wide scaling (here 1e-12 next
    to 1) is dropped by the float16 iterate; its exact update is at most |a|^steps times as small (~5e-10 here), far
    under a bfloat16 weight's rounding step. Pins that bound, and that the strong direction is unchanged."""
    kernel = _kernel_module()
    monkeypatch.setattr(kernel, "sym_gram", _torch_sym_gram)
    X = torch.zeros((1, 16, 24), dtype = torch.bfloat16)
    X[0, 0, 0] = 1
    X[0, 1, 1] = 1e-12
    out = kernel.gram_newton_schulz_sym([X.clone()], CO, (2, 2, 1)).double()
    ref = _ns64(X)
    assert ref[0, 1, 1].abs() < 1e-9
    assert (out - ref).abs().max() < 2e-2
    assert (out[0, 1:] - ref[0, 1:]).abs().max() < 1e-9
