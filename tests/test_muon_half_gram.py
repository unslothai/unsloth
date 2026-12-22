# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muon's symmetric ("half") Gram Newton-Schulz (optimizers/muon_half_gram.py): dispatch by the measured per-card
table, kill switch, cuBLAS under CUDA graph capture, and fp64 parity with the cuBLAS path."""

import importlib.util
import os
import sys

import pytest
import torch
from real_accelerator import has_real_cuda

_OPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "optimizers"
)
CO = (3.4445, -4.7750, 2.0315)


@pytest.fixture(autouse = True)
def _direct_iteration(monkeypatch):
    """These tests pin the direct half-Gram iteration; the Gram-space path has its own (test_muon_gram_ns.py)."""
    monkeypatch.setenv("UNSLOTH_MUON_GRAM_NS", "0")


def _load():
    name = "_test_muon_half_gram_muon"
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, "muon.py"))
    module = importlib.util.module_from_spec(spec)
    # Registered like an import: torch.compile resolves a traced function's globals through sys.modules.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _cuda_like(
    monkeypatch,
    M,
    name = "NVIDIA A100-SXM4-40GB",
    capturing = False,
):
    """CPU tensors stand in for CUDA ones in the dispatch decision (CPU-only hosts)."""
    monkeypatch.setattr(M, "_on_cuda", lambda Y: True)
    monkeypatch.setattr(M, "_capturing", lambda device: capturing)
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: object())
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: name)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.version, "hip", None)
    # A ROCm wheel also says so in its version tag (is_rocm_torch reads both): drop the tag too.
    monkeypatch.setattr(torch, "__version__", str(torch.__version__).split("+")[0])
    M._HALF_GRAM_ROWS_BY_DEVICE.clear()


def _wide(rows, dtype = torch.bfloat16):
    return torch.empty(rows, rows + 8, dtype = dtype)


@pytest.mark.parametrize(
    "name, rows, expected",
    [("NVIDIA A100-SXM4-40GB", 2048, True), ("NVIDIA A100 80GB PCIe", 4096, True), ("NVIDIA A100-SXM4-80GB", 1024, False),
     ("NVIDIA L4", 2048, True), ("NVIDIA L4", 1024, False), ("NVIDIA L40S", 4096, False), ("NVIDIA A30", 4096, False),
     ("NVIDIA GeForce RTX 4090", 4096, False), ("Tesla T4", 4096, False), ("NVIDIA H100 80GB HBM3", 4096, False),
     ("NVIDIA B200", 4096, False), ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 4096, False)],
)  # fmt: skip
def test_dispatch_follows_the_measured_table(monkeypatch, name, rows, expected):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M, name)
    with torch.no_grad():
        assert M._use_half_gram(_wide(rows), torch.bfloat16) is expected
        monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")  # kill switch
        assert M._use_half_gram(_wide(rows), torch.bfloat16) is False
        monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")  # any card, any size
        assert M._use_half_gram(_wide(rows), torch.bfloat16) is True


def test_dispatch_keeps_cublas_off_its_ground(monkeypatch):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    Y = _wide(4096)
    with torch.no_grad():
        assert M._use_half_gram(Y, torch.bfloat16)
        assert not M._use_half_gram(_wide(4096, torch.float16), torch.float16)  # T4 / fp16 NS
        assert not M._use_half_gram(_wide(4096, torch.float32), torch.float32)
        assert not M._use_half_gram(
            torch.nn.Parameter(Y), torch.bfloat16
        )  # a subclass (DTensor, FakeTensor, ...)
        monkeypatch.setattr(M, "_compiling", lambda: True)  # inside torch.compile
        assert not M._use_half_gram(Y, torch.bfloat16)
        monkeypatch.setattr(M, "_compiling", lambda: False)

        class Passthrough(torch.overrides.TorchFunctionMode):
            def __torch_function__(
                self,
                func,
                types,
                args = (),
                kwargs = None,
            ):
                return func(*args, **(kwargs or {}))

        with Passthrough():  # an active torch function mode
            assert not M._use_half_gram(Y, torch.bfloat16)
        monkeypatch.setattr(torch.version, "hip", "7.0")  # ROCm: unmeasured
        assert not M._use_half_gram(Y, torch.bfloat16)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(M, "_capturing", lambda device: True)  # CUDA graph capture
        assert not M._use_half_gram(Y, torch.bfloat16)
        monkeypatch.setattr(M, "_capturing", lambda device: False)
        monkeypatch.setattr(M, "_half_gram_kernel", lambda: None)  # no Triton
        assert not M._use_half_gram(Y, torch.bfloat16)
        monkeypatch.setattr(M, "_half_gram_kernel", lambda: object())
    assert not M._use_half_gram(
        Y.clone().requires_grad_(), torch.bfloat16
    )  # autograd: the kernel has no backward


def test_compiled_step_has_no_graph_break_from_the_dispatch(monkeypatch):
    """Under torch.compile the dispatch answers from _compiling() first: no untraceable call, fullgraph holds."""
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)

    def f(Y):
        return Y * 2 if M._use_half_gram(Y, torch.bfloat16) else Y + 1

    out = torch.compile(f, fullgraph = True, backend = "eager")(torch.ones(4, 4, dtype = torch.bfloat16))
    assert torch.equal(out, torch.full((4, 4), 2.0, dtype = torch.bfloat16))


def _ns64(X):
    Y = X.double()
    tall = Y.size(-2) > Y.size(-1)
    Y = Y.mT if tall else Y
    Y = Y / torch.linalg.vector_norm(Y, dim = (-2, -1), keepdim = True)
    for _ in range(5):
        A = Y @ Y.mT
        Y = CO[0] * Y + (CO[1] * A + CO[2] * A @ A) @ Y
    return Y.mT if tall else Y


_skip_no_cuda_triton = pytest.mark.skipif(
    not has_real_cuda()
    or torch.version.hip is not None
    or importlib.util.find_spec("triton") is None,
    reason = "needs CUDA and Triton",
)


def needs_cuda_triton(fn):
    # Real CUDA only (a CPU run may spoof torch.cuda.is_available), selected by GPU CI's -m gpu.
    return pytest.mark.gpu(_skip_no_cuda_triton(fn))


@needs_cuda_triton
@pytest.mark.parametrize(
    "shape", [(2048, 2048), (2048, 3072), (3072, 2048), (2, 2048, 2048), (3, 2112, 2304)]
)
def test_half_gram_matches_fp64_like_cublas(monkeypatch, shape):
    """Error vs an fp64 Newton-Schulz oracle is within cuBLAS's own (bf16 both), and the two paths agree."""
    M = _load()
    g = torch.Generator(device = "cuda").manual_seed(0)
    X = torch.randn(*shape, device = "cuda", dtype = torch.bfloat16, generator = g)
    ref = _ns64(X.float())

    def run(mode):
        monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", mode)
        before = M._HALF_GRAM_CALLS["triton"]
        if X.ndim == 2:
            out = M._zeropower_2d(X, CO, 5, 1e-7)
        else:
            out = M._zeropower_stack([X.clone()], CO, 5, 1e-7, torch.bfloat16, False, True)
        return out, M._HALF_GRAM_CALLS["triton"] - before

    cublas, n0 = run("0")
    half, n1 = run("force")
    assert (n0, n1) == (0, 1), "the half-Gram path did not run (or ran when switched off)"
    assert half.shape == cublas.shape == X.shape and half.dtype == torch.bfloat16
    e_cublas = (cublas.double() - ref).abs().max().item()
    e_half = (half.double() - ref).abs().max().item()
    assert e_half <= 1.5 * e_cublas + 1e-3, (e_half, e_cublas)
    assert (half.double() - cublas.double()).abs().max().item() < 2e-2


@needs_cuda_triton
def test_graph_capture_uses_cublas(monkeypatch):
    """Inside torch.cuda.graph capture the half-Gram is skipped (its autotune cannot be captured); replay is exact."""
    M = _load()
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")
    X = torch.randn(2048, 2048, device = "cuda", dtype = torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    eager = M._zeropower_2d(X, CO, 5, 1e-7)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        M._zeropower_2d(X, CO, 5, 1e-7)  # warm cuBLAS / the allocator outside the capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    before = M._HALF_GRAM_CALLS["triton"]
    with torch.cuda.graph(graph):
        out = M._zeropower_2d(X, CO, 5, 1e-7)
    assert M._HALF_GRAM_CALLS["triton"] == before
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


@needs_cuda_triton
def test_graph_plan_warmup_runs_the_captured_cublas_path(monkeypatch):
    """The eager warmup before a Muon CUDA graph capture runs what the capture records (cuBLAS), not the
    half-Gram (whose cold autotune would be wasted there); eager steps outside the graph still take it."""
    M = _load()
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(2048, 2304, device = "cuda"))
    opt = M.UnslothMuon([{"params": [w], "use_muon": True}], lr = 0.02, ns_dtype = torch.bfloat16)
    calls = []
    for _ in range(3):  # 1: eager (plan made), 2: warmup + capture + replay, 3: replay
        w.grad = torch.randn_like(w)
        before = M._HALF_GRAM_CALLS["triton"]
        opt.step()
        calls.append(M._HALF_GRAM_CALLS["triton"] - before)
    torch.cuda.synchronize()
    plans = opt.__dict__.get("_muon_graphs") or {}
    assert any(plan.graph is True for plan in plans.values()), "the step was not captured"
    assert calls == [1, 0, 0], calls


def test_cublas_newton_schulz_scope_turns_the_half_gram_off(monkeypatch):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    Y = _wide(4096)
    with torch.no_grad():
        with M._cublas_newton_schulz():
            with M._cublas_newton_schulz():
                assert not M._use_half_gram(Y, torch.bfloat16)
            assert not M._use_half_gram(Y, torch.bfloat16)
        assert M._use_half_gram(Y, torch.bfloat16)


def test_kernel_failure_falls_back_with_the_input_and_late_oom_propagates(monkeypatch):
    """A kernel that cannot compile or launch hands the input back (cuBLAS runs on it) and is not tried again;
    out of memory after the input is consumed is raised, not swallowed into a permanent fallback."""
    M = _load()
    X = torch.randn(1, 8, 16)

    class Broken:
        @staticmethod
        def newton_schulz_sym(box, *a):
            Y = box.pop()
            box.append(Y)  # what muon_half_gram does when its first iteration fails
            raise RuntimeError("no Triton backend")

    class LateOom:
        @staticmethod
        def newton_schulz_sym(box, *a):
            box.pop()
            raise torch.cuda.OutOfMemoryError("oom")

    monkeypatch.setattr(M, "_HALF_GRAM_BROKEN", [])
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: LateOom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        M._half_gram_ns([X], (3.4445, -4.775, 2.0315), 5)
    assert M._HALF_GRAM_BROKEN == []
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: Broken)
    box = [X]
    assert M._half_gram_ns(box, (3.4445, -4.775, 2.0315), 5) is None
    assert box and box[0] is X and M._HALF_GRAM_BROKEN


def _kernel_module():
    pytest.importorskip("triton")
    name = "_test_muon_half_gram_kernel"
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, "muon_half_gram.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except RuntimeError as exc:
        sys.modules.pop(name, None)
        # Some Triton releases (3.2) query the active GPU driver when the autotuned kernels are defined. Only the
        # zero-driver case skips: "2 active drivers" and any other import failure are real errors.
        if has_real_cuda() or not str(exc).startswith("0 active drivers"):
            raise
        pytest.skip(f"the Triton kernel module needs a GPU driver to import here: {exc!r}")
    return module


def _bmm_gram(
    X,
    Y = None,
    alpha = 1.0,
    beta = 0.0,
):
    if Y is None:
        return torch.bmm(X, X.mT)
    return torch.baddbmm(Y, X, X.mT, beta = beta, alpha = alpha)


def _half_gram_on_cpu(monkeypatch, M, kernel, gram):
    """Dispatch takes the half-Gram path on CPU tensors, with gram standing in for the Triton launch."""
    _cuda_like(monkeypatch, M)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "force")
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: kernel)
    monkeypatch.setattr(M, "_HALF_GRAM_BROKEN", [])
    monkeypatch.setattr(kernel, "sym_gram", gram)


@pytest.mark.parametrize("fail", ["gram", "epilogue", "gram_oom", "epilogue_oom"])
def test_first_iteration_failure_falls_back_to_the_exact_cublas_result(monkeypatch, fail):
    """Both specializations compile and tune in the first iteration, before the input changes: a failure (or a
    cold-autotune out of memory) in either hands the input back and cuBLAS gives the base result."""
    M = _load()
    kernel = _kernel_module()
    X = torch.randn(16, 32, dtype = torch.bfloat16)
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
        kernel._syrk.nargs = {"X": X}  # what a raising cold autotune leaves behind
        if (Y is not None) == fail.startswith("epilogue"):
            raise error("injected")
        return _bmm_gram(X, Y, **kwargs)

    _half_gram_on_cpu(monkeypatch, M, kernel, gram)
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    assert torch.equal(out, expected)
    assert calls == ([False] if fail.startswith("gram") else [False, True])
    # A compile / launch failure turns the kernel off; out of memory falls back for this call only.
    assert bool(M._HALF_GRAM_BROKEN) is not fail.endswith("oom")
    assert getattr(kernel._syrk, "nargs", None) is None


def test_optimizer_step_survives_an_epilogue_failure(monkeypatch):
    """Through UnslothMuon.step: the weight moves as on cuBLAS (no half-applied step with momentum advanced)."""
    M = _load()
    kernel = _kernel_module()
    torch.manual_seed(0)
    W = torch.randn(16, 32)
    G = torch.randn(16, 32)

    def step():
        w = torch.nn.Parameter(W.clone())
        w.grad = G.clone()
        opt = M.UnslothMuon([{"params": [w], "use_muon": True}], lr = 0.02, ns_dtype = torch.bfloat16)
        opt.step()
        return w.detach(), opt.state[w]["momentum_buffer"]

    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    w_ref, m_ref = step()

    def gram(
        X,
        Y = None,
        **kwargs,
    ):
        if Y is not None:
            raise RuntimeError("injected epilogue compile failure")
        return _bmm_gram(X)

    _half_gram_on_cpu(monkeypatch, M, kernel, gram)
    w_out, m_out = step()
    assert torch.equal(w_out, w_ref) and not torch.equal(w_out, W)
    assert torch.equal(m_out, m_ref)


def test_zero_steps_launch_nothing(monkeypatch):
    M = _load()
    kernel = _kernel_module()
    calls = []

    def gram(*args, **kwargs):
        calls.append(1)
        return _bmm_gram(*args, **kwargs)

    X = torch.randn(16, 32, dtype = torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    with torch.no_grad():
        expected = M.zeropower_via_newtonschulz(X, CO, 0, 1e-7)
    _half_gram_on_cpu(monkeypatch, M, kernel, gram)
    before = M._HALF_GRAM_CALLS["triton"]
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X, CO, 0, 1e-7)
    assert calls == [] and M._HALF_GRAM_CALLS["triton"] == before + 1
    assert torch.equal(out, expected)


def test_dispatch_declines_under_transforms(monkeypatch):
    """The raw launch is invisible to forward AD, TorchScript tracing and functorch, and keeps bf16 where CUDA
    autocast would cast cuBLAS's matmuls: each of these takes cuBLAS."""
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    Y = _wide(4096)
    seen = {}
    with torch.no_grad():
        assert M._use_half_gram(Y, torch.bfloat16)
        with torch.autograd.forward_ad.dual_level():  # operands may carry tangents (make_dual)
            seen["forward_ad"] = M._use_half_gram(Y, torch.bfloat16)

        def record(t, key):
            seen[key] = M._use_half_gram(Y, torch.bfloat16)
            return t + 1

        if hasattr(torch.jit, "trace"):
            torch.jit.trace(lambda t: record(t, "jit_trace"), torch.ones(2), check_trace = False)
        torch.func.vmap(lambda t: record(t, "vmap"))(torch.ones(2, 2))
        _set_cuda_autocast(True)
        try:
            seen["autocast"] = M._use_half_gram(Y, torch.bfloat16)
        finally:
            _set_cuda_autocast(False)
        assert M._use_half_gram(Y, torch.bfloat16)
    expected = {"forward_ad": False, "jit_trace": False, "vmap": False, "autocast": False}
    if not hasattr(torch.jit, "trace"):
        del expected["jit_trace"]
    assert seen == expected


def _set_cuda_autocast(enabled):
    try:
        torch.set_autocast_enabled("cuda", enabled)
    except TypeError:  # torch < 2.4: the flag is CUDA's
        torch.set_autocast_enabled(enabled)


def test_out_of_memory_keeps_that_shape_on_cublas(monkeypatch):
    """Out of memory sends that stack shape to cuBLAS from then on; other shapes keep the kernel."""
    M = _load()
    kernel = _kernel_module()
    X = torch.randn(16, 32, dtype = torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    with torch.no_grad():
        expected = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    calls = []

    def gram(
        X,
        Y = None,
        **kwargs,
    ):
        calls.append(tuple(X.shape))
        if X.size(-1) == 32:
            raise torch.cuda.OutOfMemoryError("injected")
        return _bmm_gram(X, Y, **kwargs)

    _half_gram_on_cpu(monkeypatch, M, kernel, gram)
    monkeypatch.setattr(M, "_HALF_GRAM_OOM_SHAPES", set(), raising = False)
    monkeypatch.setattr(M, "_half_gram_kernel", lambda: None if M._HALF_GRAM_BROKEN else kernel)
    before = M._HALF_GRAM_CALLS["triton"]
    with torch.no_grad():
        outs = [M.zeropower_via_newtonschulz(X, CO, 5, 1e-7) for _ in range(4)]
        assert calls == [(1, 16, 32)]
        M.zeropower_via_newtonschulz(torch.randn(16, 48, dtype = torch.bfloat16), CO, 5, 1e-7)
    assert all(torch.equal(o, expected) for o in outs)
    assert M._HALF_GRAM_BROKEN == []
    assert M._HALF_GRAM_CALLS["triton"] == before + 1
    assert len(calls) > 1


@pytest.mark.parametrize("shape", [(32, 16), (2, 32, 16)])
def test_tall_input_copy_out_of_memory_hands_the_input_back(monkeypatch, shape):
    """A tall input reaches the kernel transposed; out of memory while packing it falls back to cuBLAS."""
    M = _load()
    kernel = _kernel_module()
    X = torch.randn(*shape, dtype = torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_MUON_HALF_GRAM", "0")
    with torch.no_grad():
        expected = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    _half_gram_on_cpu(monkeypatch, M, kernel, _bmm_gram)
    contiguous = torch.Tensor.contiguous
    raised = []

    def packing(self, *args, **kwargs):
        if not raised and not self.is_contiguous():
            raised.append(tuple(self.shape))
            raise torch.cuda.OutOfMemoryError("injected while packing")
        return contiguous(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "contiguous", packing)
    with torch.no_grad():
        out = M.zeropower_via_newtonschulz(X, CO, 5, 1e-7)
    monkeypatch.setattr(torch.Tensor, "contiguous", contiguous)
    assert raised, "the input was not packed"
    assert torch.equal(out, expected)


def test_replica_ranks_take_cublas(monkeypatch):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    Y = _wide(4096)
    with torch.no_grad():
        assert M._use_half_gram(Y, torch.bfloat16)
        monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group = None: 2)
        assert not M._use_half_gram(Y, torch.bfloat16)
        with M._single_owner_newton_schulz():
            assert M._use_half_gram(Y, torch.bfloat16)
        assert not M._use_half_gram(Y, torch.bfloat16)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group = None: 1)
        assert M._use_half_gram(Y, torch.bfloat16)


def _two_ranks(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group = None: 2)


def test_replicas_take_the_half_gram_only_for_agreed_stacks(monkeypatch):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    _two_ranks(monkeypatch)
    Y, Z = _wide(4096), torch.empty(2, 2048, 2056, dtype = torch.bfloat16)
    state = M._half_gram_replicas({M._half_gram_key(Y): True}, set())
    with torch.no_grad():
        with state:
            assert M._use_half_gram(Y, torch.bfloat16)
            assert not M._use_half_gram(Z, torch.bfloat16)
        assert state.wanted == {(2, 2048, 2056, "cpu")}
        state.table[M._half_gram_key(Z)] = False
        with state:
            assert not M._use_half_gram(Z, torch.bfloat16)
        assert not M._use_half_gram(Y, torch.bfloat16)


@pytest.mark.parametrize("failures", [1, 2])
def test_agreed_replica_out_of_memory_retries_then_propagates(monkeypatch, failures):
    M = _load()
    kernel = _kernel_module()
    X = torch.randn(1, 16, 32, dtype = torch.bfloat16)
    _half_gram_on_cpu(monkeypatch, M, kernel, _bmm_gram)
    _two_ranks(monkeypatch)
    calls = []

    def gram(
        X,
        Y = None,
        **kwargs,
    ):
        calls.append(1)
        if len(calls) <= failures:
            raise torch.cuda.OutOfMemoryError("injected")
        return _bmm_gram(X, Y, **kwargs)

    monkeypatch.setattr(kernel, "sym_gram", gram)
    with torch.no_grad():
        if failures == 1:
            assert M._half_gram_ns([X.clone()], CO, 5) is not None
        else:
            with pytest.raises(torch.cuda.OutOfMemoryError):
                M._half_gram_ns([X.clone()], CO, 5)
    assert M._HALF_GRAM_BROKEN == []


class _Tuner:
    def __init__(self):
        self.configs = [object() for _ in range(3)]
        self.cache = {
            (16, 32, 1, False, "torch.bfloat16"): self.configs[2],
            (16, 16, 1, True, "torch.bfloat16"): self.configs[1],
        }


def test_tile_config_lookup_and_pin():
    M = _load()
    kernel = type("K", (), {"_syrk": _Tuner()})()
    assert M._half_gram_config(kernel, (16, 32, 1, False)) == 2
    assert M._half_gram_config(kernel, (16, 16, 1, True)) == 1
    assert M._half_gram_config(kernel, (64, 64, 1, True)) == -1
    assert M._pin_half_gram_config(kernel, (16, 32, 1, False), 0)
    assert kernel._syrk.cache[(16, 32, 1, False, "torch.bfloat16")] is kernel._syrk.configs[0]
    assert not M._pin_half_gram_config(kernel, (64, 64, 1, False), 0)


@pytest.mark.parametrize("graphed", [None, False])
def test_graph_eligible_replica_groups_step_eagerly_on_cublas(monkeypatch, graphed):
    """None: graph-eligible but stepping eagerly (first step, failed capture), where other replicas may replay a
    cuBLAS capture, so the half-Gram stays off. False: not graph-eligible, the agreed dispatch decides."""
    M = _load()
    _two_ranks(monkeypatch)
    monkeypatch.setattr(M.UnslothMuon, "_ns_process_group", lambda self: None)
    monkeypatch.setattr(M.UnslothMuon, "_graph_step", lambda self, *a: graphed)
    depths = []

    def use(Y, dtype):
        depths.append(getattr(M._HALF_GRAM_PAUSED, "depth", 0))
        return False

    monkeypatch.setattr(M, "_use_half_gram", use)
    w = torch.nn.Parameter(torch.randn(16, 32))
    opt = M.UnslothMuon([{"params": [w], "use_muon": True}], lr = 0.01, ns_dtype = torch.bfloat16)
    w.grad = torch.randn(16, 32)
    opt.step()
    assert depths and all(d == (1 if graphed is None else 0) for d in depths), depths
    assert getattr(M._HALF_GRAM_PAUSED, "depth", 0) == 0


def test_tile_config_lookup_matches_a_disk_cached_config():
    triton = pytest.importorskip("triton")
    M = _load()
    configs = [
        triton.Config({"BM": 128, "BK": 64}, num_warps = 8, num_stages = 3),
        triton.Config({"BM": 64, "BK": 32}, num_warps = 4, num_stages = 5),
    ]
    restored = triton.Config({"BM": 64, "BK": 32}, num_warps = 4, num_stages = 5)
    syrk = type(
        "T", (), {"configs": configs, "cache": {(16, 32, 1, False, "torch.bfloat16"): restored}}
    )()
    assert M._half_gram_config(type("K", (), {"_syrk": syrk})(), (16, 32, 1, False)) == 1


def test_agreed_stacks_keep_the_kernel_after_a_rank_local_failure_elsewhere(monkeypatch):
    """A later failure outside the agreement (distributed_ns, another shape) breaks the kernel on one rank only;
    the stacks every rank agreed on must keep it there too, or the replicas split."""
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_HALF_GRAM", raising = False)
    _cuda_like(monkeypatch, M)
    _two_ranks(monkeypatch)
    Y = _wide(4096)
    kernel = type("K", (), {"newton_schulz_sym": staticmethod(lambda box, *a: box.pop())})()
    M._HALF_GRAM_AGREED_KERNEL.append(kernel)
    M._HALF_GRAM_BROKEN.append("a rank-local failure elsewhere")
    state = M._half_gram_replicas({M._half_gram_key(Y): True}, set())
    with torch.no_grad(), state:
        assert M._use_half_gram(Y, torch.bfloat16)
        assert M._half_gram_ns([Y], CO, 5) is Y


def test_nccl_collective_runs_on_the_replicas_own_gpu(monkeypatch):
    """DDP on cuda:rank without set_device: the agreement must not send from cuda:0 on every rank."""
    import torch.distributed as dist
    from types import SimpleNamespace

    M = _load()
    monkeypatch.setattr(dist, "get_backend", lambda pg = None: "nccl")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    cpu, gpu1 = (
        SimpleNamespace(device = torch.device("cpu")),
        SimpleNamespace(device = torch.device("cuda", 1)),
    )
    assert M._collective_device(None, [cpu, gpu1]) == torch.device("cuda", 1)
    assert M._collective_device(None, []) == torch.device("cuda", 0)


@pytest.mark.parametrize("backend", ["xccl", "xpu:xccl,cpu:gloo"])
def test_xccl_collective_runs_on_the_replicas_own_xpu(monkeypatch, backend):
    import torch.distributed as dist
    from types import SimpleNamespace

    M = _load()
    monkeypatch.setattr(dist, "get_backend", lambda pg = None: backend)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch,
        "xpu",
        SimpleNamespace(
            is_available = lambda: True,
            current_device = lambda: 0,
            get_device_properties = lambda d: SimpleNamespace(has_fp64 = d.index != 2),
        ),
        raising = False,
    )
    cpu, xpu1 = (
        SimpleNamespace(device = torch.device("cpu")),
        SimpleNamespace(device = torch.device("xpu", 1)),
    )
    assert M._collective_device(None, [cpu, xpu1]) == torch.device("xpu", 1)
    assert M._collective_device(None, []) == torch.device("xpu", 0)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    assert M._collective_device(None, [xpu1]) == (
        None if backend == "xccl" else torch.device("cpu")
    )


def test_fp64_less_xpu_rank_joins_the_exchange_and_every_rank_steps_locally(monkeypatch):
    # Vote no inside the all_gather: an early return would leave the other ranks waiting in it.
    import torch.distributed as dist
    from types import SimpleNamespace

    M = _load()
    monkeypatch.setattr(
        torch,
        "xpu",
        SimpleNamespace(get_device_properties = lambda d: SimpleNamespace(has_fp64 = d.index == 0)),
        raising = False,
    )
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda pg = None: 2)
    monkeypatch.setattr(M, "_compiling", lambda: False)
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda data, **kw: tensor(data, **{**kw, "device": "cpu"}))
    p = torch.zeros(4, 4)

    def step(rank, all_gather):
        device = torch.device("xpu", rank)
        monkeypatch.setattr(M, "_collective_device", lambda pg, params: device)
        monkeypatch.setattr(M, "_all_gather", all_gather)
        opt = SimpleNamespace(
            distributed_ns = True,
            batched = True,
            _optimizer_step_pre_hooks = {},
            _optimizer_step_post_hooks = {},
            _ns_replicated = {},
            _ns_process_group = lambda: object(),
        )
        chunk = ([(p, p, p)], 1, 4, 4, device, torch.float32, torch.bfloat16)
        return M.UnslothMuon._ns_group(opt, [p], [chunk])

    class Sent(Exception):
        pass

    rows = []
    for rank in (0, 1):
        with pytest.raises(Sent):
            step(rank, lambda t, pg: rows.append(t.tolist()) or (_ for _ in ()).throw(Sent()))
    assert [row[2] for row in rows] == [1, 0]
    gathered = []
    results = [
        step(rank, lambda t, pg: gathered.append(1) or torch.tensor(rows[0] + rows[1]))
        for rank in (0, 1)
    ]
    assert results == [None, None] and gathered == [1, 1]


@pytest.mark.parametrize(
    "error, skips",
    [
        (RuntimeError("0 active drivers ([]). There should only be one."), True),
        (RuntimeError("2 active drivers ([a, b]). There should only be one."), False),
        (NameError("name 'tl' is not defined"), False),
        (RuntimeError("something else"), False),
    ],
)
def test_kernel_loader_skips_only_the_driverless_import(monkeypatch, error, skips):
    pytest.importorskip("triton")
    # On a GPU every kernel import error is real, the driverless one included.
    skips = skips and not has_real_cuda()

    class Loader:
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            raise error

    spec = importlib.util.spec_from_loader("_test_muon_half_gram_kernel", Loader())
    monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda *a, **k: spec)
    if skips:
        with pytest.raises(pytest.skip.Exception):
            _kernel_module()
    else:
        try:
            with pytest.raises(type(error)):
                _kernel_module()
        except pytest.skip.Exception:
            # A skip would hide a real import error (pytest reports it as skipped, not failed).
            pytest.fail(f"the loader skipped a real import error: {error!r}")
