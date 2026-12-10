# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
# CPU only: fake CUDA tensors stand in for the GPU; launcher stand-ins read each pointer, which fake tensors refuse.
import contextlib
import os
import time

import pytest

torch = pytest.importorskip("torch")
from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: E402
from torch.fx.experimental.proxy_tensor import make_fx  # noqa: E402

LAUNCHERS = ("_nvfp4_gemv_rows_kernel", "_nvfp4_matmul_fwd_kernel", "_nvfp4_dequant_kernel")


class _Kernel:
    def __init__(self, name, launches):
        self.name, self.launches = name, launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append(self.name)
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    arg.data_ptr()
            raise RuntimeError(
                "Triton Error [CUDA]: no kernel image is available for execution on the device"
            )

        return launch


@pytest.fixture
def N(monkeypatch):
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    from unsloth.kernels import nvfp4

    for name in ("UNSLOTH_NVFP4_GEMV", "UNSLOTH_NVFP4_FUSED", "UNSLOTH_NVFP4_FUSED_MAX_ROWS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(nvfp4, "_GEMV_ENV", None)
    monkeypatch.setattr(nvfp4, "_FUSED_ENV", None)
    monkeypatch.setattr(nvfp4, "_GEMV_BROKEN", set())
    monkeypatch.setattr(nvfp4, "_IS_HIP", False)
    monkeypatch.setattr(nvfp4, "_GEMV_OLD_TRITON", False)
    monkeypatch.setattr(nvfp4, "_FUSED_OLD_TRITON", False, raising = False)
    monkeypatch.setattr(nvfp4, "_old_triton_pre_sm80", lambda X: False)
    monkeypatch.setattr(
        nvfp4, "_fp8_triton_device_context", lambda *a, **k: contextlib.nullcontext()
    )
    monkeypatch.setattr(nvfp4, "_FLASHINFER", False)
    nvfp4.launches = []
    for name in LAUNCHERS:
        monkeypatch.setattr(nvfp4, name, _Kernel(name, nvfp4.launches))
    return nvfp4


def _gpu(N, monkeypatch, capability):
    monkeypatch.setattr(N, "_device_capability", lambda index: capability)


def _weights(device = "cpu"):
    g = torch.Generator().manual_seed(0)
    packed = torch.randint(0, 256, (128, 256), dtype = torch.uint8, generator = g)
    scale = (torch.rand((128, 32), generator = g) + 0.5).to(torch.float8_e4m3fn)
    global_scale = torch.tensor([2.0])
    return packed.to(device), scale.to(device), global_scale.to(device)


def _fake_cuda(mode, *tensors):
    with mode:
        return tuple(torch.empty(t.shape, dtype = t.dtype, device = "cuda") for t in tensors)


def _fake_mode(shape_env = None):
    try:
        mode = FakeTensorMode(allow_non_fake_inputs = True, shape_env = shape_env)
        with mode:
            torch.empty(1, device = "cuda")
    except Exception as error:
        pytest.skip(f"fake CUDA tensors unavailable: {error!r}")
    # Allocation alone works on a CPU-only torch; slicing a fake CUDA tensor does not.
    from tests._fake_cuda import require_fake_cuda_ops

    require_fake_cuda_ops(mode)
    return mode


CAPABILITIES = [(12, 1), (8, 0), (12, 0), (9, 0)]


@pytest.mark.parametrize("capability", CAPABILITIES)
@pytest.mark.parametrize("rows", [1, 2, 8, 64])
def test_make_fx_fake_over_public_linear_records_torch_ops(N, monkeypatch, capability, rows):
    _gpu(N, monkeypatch, capability)
    mode = _fake_mode()
    X = torch.randn(rows, 512, dtype = torch.bfloat16)
    X, packed, scale, global_scale = _fake_cuda(mode, X, *_weights())
    gm = make_fx(lambda x, p, s, g: N.nvfp4_linear(x, p, s, g), tracing_mode = "fake")(
        X, packed, scale, global_scale
    )
    assert N.launches == []
    assert not N._GEMV_BROKEN
    targets = {str(node.target) for node in gm.graph.nodes if node.op == "call_function"}
    assert any("mm" in t for t in targets), targets


@pytest.mark.parametrize("capability", CAPABILITIES)
def test_fake_tensor_mode_returns_fake_output_without_launching(N, monkeypatch, capability):
    _gpu(N, monkeypatch, capability)
    mode = _fake_mode()
    X, packed, scale, global_scale = _fake_cuda(
        mode, torch.randn(2, 512, dtype = torch.bfloat16), *_weights()
    )
    bias = _fake_cuda(mode, torch.zeros(128, dtype = torch.bfloat16))[0]
    with mode:
        Y = N.nvfp4_linear(X, packed, scale, global_scale, bias)
        W = N.nvfp4_dequantize(packed, scale, global_scale, torch.bfloat16)
    assert Y.shape == (2, 128) and Y.dtype == torch.bfloat16 and Y.device.type == "cuda"
    assert W.shape == (128, 512)
    assert N.launches == [] and not N._GEMV_BROKEN


def test_fake_cuda_ordinal_and_unbacked_rows_never_reach_the_device_query(N, monkeypatch):
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    def no_query(index):
        raise AssertionError(f"device {index} queried for a fake call")

    monkeypatch.setattr(N, "_device_capability", no_query)
    shape_env = ShapeEnv()
    mode = _fake_mode(shape_env)
    with mode:
        rows = shape_env.create_unbacked_symint()
        X = torch.empty((rows, 512), dtype = torch.bfloat16, device = "cuda:7")
        packed, scale, global_scale = (
            torch.empty(t.shape, dtype = t.dtype, device = "cuda:7") for t in _weights()
        )
        Y = N.nvfp4_linear(X, packed, scale, global_scale)
    assert Y.shape[1] == 128 and N.launches == []


def test_cached_flashinfer_route_is_not_disabled_by_a_fake_call(N, monkeypatch):
    _gpu(N, monkeypatch, (12, 1))
    mode = _fake_mode()

    def mm(X, *args, **kwargs):
        X.data_ptr()
        raise AssertionError("a fake call reached FlashInfer")

    monkeypatch.setattr(N, "_FLASHINFER", mm)
    monkeypatch.setattr(
        N, "_flashinfer_operands", lambda *a: (torch.empty(1), torch.ones(1), 512, 0)
    )
    X, packed, scale, global_scale = _fake_cuda(
        mode, torch.randn(2, 512, dtype = torch.bfloat16), *_weights()
    )
    make_fx(lambda x: N.nvfp4_linear(x, packed, scale, global_scale), tracing_mode = "fake")(X)
    assert N._FLASHINFER is mm


def test_a_fake_operand_reaching_a_raw_route_is_raised_not_remembered(N, monkeypatch):
    _gpu(N, monkeypatch, (12, 1))
    monkeypatch.setattr(N, "_gemv_config", lambda M, device: (2, 4, 512, 2))
    mode = _fake_mode()
    X, packed, scale, global_scale = _fake_cuda(
        mode, torch.randn(2, 512, dtype = torch.bfloat16), *_weights()
    )
    with mode, pytest.raises(RuntimeError):
        N._nvfp4_matmul_fwd_gemv(X, packed, scale, global_scale)
    assert not N._GEMV_BROKEN

    def mm(X, *args, **kwargs):
        raise RuntimeError(
            "Cannot access data pointer of Tensor (e.g. FakeTensor, FunctionalTensor)"
        )

    monkeypatch.setattr(N, "_FLASHINFER", mm)
    monkeypatch.setattr(
        N, "_flashinfer_operands", lambda *a: (torch.empty(1), torch.ones(1), 512, 0)
    )
    with mode, pytest.raises(RuntimeError):
        N._nvfp4_matmul_fwd_flashinfer(X, packed, scale, global_scale)
    assert N._FLASHINFER is mm


def test_real_cpu_trace_and_backward_match_eager(N):
    packed, scale, global_scale = _weights()
    X = torch.randn(3, 512, dtype = torch.float32)
    bias = torch.randn(128)
    want = X @ N._nvfp4_dequantize_torch(packed, scale, global_scale, torch.float32).t() + bias
    eager = N.nvfp4_linear(X, packed, scale, global_scale, bias)
    gm = make_fx(
        lambda x: N.nvfp4_linear(x, packed, scale, global_scale, bias), tracing_mode = "real"
    )(X)
    outs = [eager, gm(X)]
    if hasattr(torch.jit, "trace"):  # removed in torch 2.16
        traced = torch.jit.trace(
            lambda x: N.nvfp4_linear(x, packed, scale, global_scale, bias), (X,), check_trace = False
        )
        outs.append(traced(X))
    for out in outs:
        torch.testing.assert_close(out, want)
    Xg = X.clone().requires_grad_()
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(X, torch.ones_like(X))
        tangent = torch.autograd.forward_ad.unpack_dual(
            N.nvfp4_linear(dual, packed, scale, global_scale)
        ).tangent
    torch.testing.assert_close(
        tangent,
        torch.ones_like(X)
        @ N._nvfp4_dequantize_torch(packed, scale, global_scale, torch.float32).t(),
    )
    N.nvfp4_linear(Xg, packed, scale, global_scale, bias).sum().backward()
    torch.testing.assert_close(
        Xg.grad,
        N._nvfp4_dequantize_torch(packed, scale, global_scale, torch.float32).sum(0).expand_as(X),
    )
    vm = torch.func.vmap(lambda x: N.nvfp4_linear(x, packed, scale, global_scale, bias))(X[None])
    torch.testing.assert_close(vm[0], want)
    assert N.launches == []


@pytest.mark.parametrize("dynamic", [False, True])
def test_compile_fullgraph_has_no_graph_breaks(N, dynamic):
    import torch._dynamo

    packed, scale, global_scale = _weights()
    frames = []

    def backend(gm, example_inputs):
        frames.append(gm)
        return gm.forward

    def step(x):
        return N.nvfp4_linear(x, packed, scale, global_scale)

    torch._dynamo.reset()
    try:
        run = torch.compile(step, backend = backend, fullgraph = True, dynamic = dynamic)
        X = torch.randn(4, 512)
        torch.testing.assert_close(run(X), step(X))
        torch.testing.assert_close(run(torch.randn(6, 512)).shape, torch.Size([6, 128]))
    finally:
        torch._dynamo.reset()
    # fullgraph = True raises on any graph break; the second shape may recompile once when static.
    assert len(frames) == 1 if dynamic else 1 <= len(frames) <= 2


def test_plain_eager_call_skips_the_per_tensor_checks(N, monkeypatch):
    packed, scale, global_scale = (torch.nn.Parameter(t, requires_grad = False) for t in _weights())
    X = torch.randn(1, 512)
    assert N._raw_launch_declined(X, packed, scale, global_scale) is False
    dispatch, forward_ad, modes, functorch, _ = N._DECLINED

    def per_tensor(t):
        raise AssertionError("per-tensor check on the plain eager path")

    monkeypatch.setattr(N, "_DECLINED", (dispatch, forward_ad, modes, functorch, per_tensor))
    assert N._raw_launch_declined(X, packed, scale, global_scale) is False


def test_declined_only_for_calls_without_a_real_pointer(N):
    packed, scale, global_scale = _weights()
    X = torch.randn(2, 512)
    assert not N._raw_launch_declined(
        X, torch.nn.Parameter(packed, requires_grad = False), scale, global_scale
    )
    with FakeTensorMode() as mode:
        fake = mode.from_tensor(scale)
    assert N._raw_launch_declined(X, packed, fake, global_scale)
    with FakeTensorMode():
        assert N._raw_launch_declined(X, packed, scale, global_scale)
    assert torch.func.vmap(lambda g: torch.tensor(N._raw_launch_declined(X, packed, scale, g)))(
        global_scale[None]
    )
    with torch.autograd.forward_ad.dual_level():
        assert N._raw_launch_declined(X, packed, scale, global_scale)


def test_eager_guard_cost_is_small(N):
    # Generous: the plain path measures well under 1 us; this catches only gross regressions.
    packed, scale, global_scale = (torch.nn.Parameter(t, requires_grad = False) for t in _weights())
    X = torch.randn(1, 512)
    check = N._raw_launch_declined
    check(X, packed, scale, global_scale)
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(2000):
            check(X, packed, scale, global_scale)
        best = min(best, (time.perf_counter() - start) / 2000)
    assert best < 5e-6, f"{best * 1e6:.2f} us per call"


def test_dequant_never_names_the_fake_device_to_the_driver(N, monkeypatch):
    # torch.tensor(..., device = "cuda:7") and Python indexing (t[...]) set a device guard on the real driver: a
    # 1 to 7 GPU host fails a fake cuda:7 trace there. The torch route uses neither on device tensors.
    real_tensor, real_getitem = torch.tensor, torch.Tensor.__getitem__

    def tensor(
        *args,
        device = None,
        **kwargs,
    ):
        assert device is None or torch.device(device).type == "cpu", f"torch.tensor on {device}"
        return real_tensor(*args, device = device, **kwargs)

    def getitem(self, index):
        assert self.device.type == "cpu", f"Python indexing on a {self.device} tensor"
        return real_getitem(self, index)

    mode = _fake_mode()
    X, packed, scale, global_scale = _fake_cuda(
        mode, torch.randn(2, 512, dtype = torch.bfloat16), *_weights()
    )
    monkeypatch.setattr(torch, "tensor", tensor)
    monkeypatch.setattr(torch.Tensor, "__getitem__", getitem)
    with mode:
        W = N.nvfp4_dequantize(packed, scale, global_scale, torch.bfloat16)
        Y = N.nvfp4_linear(X, packed, scale, global_scale)
    assert W.shape == (128, 512) and Y.shape == (2, 128) and N.launches == []


@pytest.mark.parametrize("transform", ["vmap", "grad"])
def test_functorch_over_bias_alone_takes_torch_ops(N, transform):
    packed, scale, global_scale = _weights()
    X = torch.randn(3, 512)
    bias = torch.randn(128)
    W = N._nvfp4_dequantize_torch(packed, scale, global_scale, torch.float32)
    if transform == "vmap":
        out = torch.func.vmap(lambda b: N.nvfp4_linear(X, packed, scale, global_scale, b))(
            torch.stack([bias, -bias])
        )
        torch.testing.assert_close(out[1], X @ W.t() - bias)
    else:
        g = torch.func.grad(lambda b: N.nvfp4_linear(X, packed, scale, global_scale, b).sum())(bias)
        torch.testing.assert_close(g, torch.full_like(bias, 3.0))


def test_backward_under_a_mode_after_an_eager_forward_takes_torch_ops(N, monkeypatch):
    # The forward ran eagerly; its backward then runs under make_fx(real) or a TorchDispatchMode: no raw dX launch,
    # whose uninitialized output a tracer would record in place of the matmul.
    from torch.utils._python_dispatch import TorchDispatchMode

    launched = []
    monkeypatch.setattr(N, "_fused_ok", lambda *a, dx = False, **k: dx)  # the raw dX route only
    monkeypatch.setattr(
        N, "_nvfp4_matmul_dx_fused", lambda *a: launched.append(a) or torch.empty(0)
    )
    packed, scale, global_scale = _weights()
    W = N._nvfp4_dequantize_torch(packed, scale, global_scale, torch.float32)
    X = torch.randn(2, 512, requires_grad = True)
    Y = N.NVFP4Linear_matmul.apply(X, packed, scale, global_scale, None)

    seen = []

    class Record(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            seen.append(str(func))
            return func(*args, **(kwargs or {}))

    with Record():
        (dX,) = torch.autograd.grad(Y, X, torch.ones_like(Y), retain_graph = True)
    assert launched == [] and any("mm" in f for f in seen)
    torch.testing.assert_close(dX, torch.ones(2, 128) @ W)
    gm = make_fx(lambda g: torch.autograd.grad(Y, X, g, retain_graph = True)[0], tracing_mode = "real")(
        torch.ones_like(Y)
    )
    torch.testing.assert_close(gm(2 * torch.ones_like(Y)), 2 * torch.ones(2, 128) @ W)
    assert launched == []


@pytest.mark.parametrize("capability", CAPABILITIES)
def test_direct_autograd_function_under_fake_mode_never_launches(N, monkeypatch, capability):
    # A fake tensor's data_ptr() is 0 under a bare FakeTensorMode: a launch would read address 0, not raise.
    _gpu(N, monkeypatch, capability)
    mode = _fake_mode()
    X, packed, scale, global_scale = _fake_cuda(
        mode, torch.randn(2, 512, dtype = torch.bfloat16), *_weights()
    )
    with mode:
        Y = N.NVFP4Linear_matmul.apply(X, packed, scale, global_scale, None)
    assert Y.shape == (2, 128) and N.launches == [] and not N._GEMV_BROKEN
