# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
# CPU only: the fused NVFP4 quantizer and dequantizer decline fake / traced / mode-dispatched calls before any raw
# launch or shape guard, and the public quantizer hands the kernel only contiguous, non-negative-bit storage.
# Fake CUDA tensors stand in for the GPU and the kernels are replaced by recorders.
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("torchao.prototype.mx_formats.nvfp4_tensor")
from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: E402
from torch.fx.experimental.proxy_tensor import make_fx  # noqa: E402

from tests._fake_cuda import require_fake_cuda_ops  # noqa: E402


@pytest.fixture
def fq(monkeypatch):
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    from unsloth.kernels import nvfp4_fused_quant

    monkeypatch.delenv(nvfp4_fused_quant.NVFP4_FUSED_QUANT_ENV, raising = False)
    nvfp4_fused_quant.launched = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(x, q, s, *args, **kwargs):
                nvfp4_fused_quant.launched.append(x)

            return launch

    monkeypatch.setattr(nvfp4_fused_quant, "_build_kernel", lambda: Kernel())
    monkeypatch.setattr(
        nvfp4_fused_quant, "_dequantize_launch", lambda *a: nvfp4_fused_quant.launched.append(a[0])
    )
    return nvfp4_fused_quant


def _fake_mode(shape_env = None):
    try:
        mode = FakeTensorMode(allow_non_fake_inputs = True, shape_env = shape_env)
        with mode:
            torch.empty(1, device = "cuda")
    except Exception as error:
        pytest.skip(f"fake CUDA tensors unavailable: {error!r}")
    return mode


@pytest.mark.parametrize("pts", [False, True])
def test_fake_mode_never_launches_the_quantizer(fq, pts):
    mode = _fake_mode()
    # The declined quantizer runs torchao's ops on the fake CUDA tensor: a CUDA-built torch, no GPU.
    require_fake_cuda_ops(mode)
    with mode:
        w = torch.empty((64, 128), dtype = torch.bfloat16, device = "cuda")
        scale = torch.ones((), device = "cuda") if pts else None
        assert fq.to_nvfp4_fused(w, scale) is None
        s, q = fq.nvfp4_quantize_fused(w, scale)
        assert q.shape == (64, 64) and s.shape == (64, 8)
        qd = torch.empty((64, 64), dtype = torch.uint8, device = "cuda")
        sd = torch.empty((64, 8), dtype = torch.float8_e4m3fn, device = "cuda")
        assert fq.nvfp4_dequantize_fused(qd, sd, scale, torch.bfloat16) is None
    assert fq.launched == []


def test_make_fx_fake_records_no_raw_launch(fq):
    mode = _fake_mode()
    require_fake_cuda_ops(mode)
    with mode:
        w = torch.empty((2, 64, 128), dtype = torch.bfloat16, device = "cuda")
    gm = make_fx(lambda t: fq.nvfp4_quantize_fused(t)[1], tracing_mode = "fake")(w)
    assert fq.launched == []
    # torchao's quantizer in torch ops, not two empty buffers the launch would fill.
    targets = [str(node.target) for node in gm.graph.nodes if node.op == "call_function"]
    assert any("abs" in t for t in targets) and any("bitwise_or" in t for t in targets), targets


def test_unbacked_rows_are_not_guarded_before_the_decision(fq):
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shape_env = ShapeEnv()
    mode = _fake_mode(shape_env)
    with mode:
        rows = shape_env.create_unbacked_symint()
        w = torch.empty((rows, 64), dtype = torch.bfloat16, device = "cuda")
        assert fq.to_nvfp4_fused(w, None) is None
    assert fq.launched == []


def test_dispatch_mode_on_real_tensors_declines(fq):
    from torch.utils._python_dispatch import TorchDispatchMode

    class Pass(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    w = torch.randn(4, 32)
    with Pass():
        assert fq._declined(w, None)
    assert not fq._declined(w, None) and not fq._declined(torch.nn.Parameter(w), torch.ones(()))


@pytest.mark.parametrize("view", ["transpose", "slice", "neg"])
def test_strided_and_negative_views_reach_the_kernel_as_plain_storage(fq, monkeypatch, view):
    # The kernel indexes flat row-major storage and cannot see a negative bit: the public quantizer hands it a
    # contiguous copy with the sign applied.
    base = torch.randn(64, 64)
    x = {"transpose": base.t(), "slice": base[:, :32], "neg": torch._neg_view(base)}[view]
    monkeypatch.setattr(fq.torch.cuda, "device", lambda d: __import__("contextlib").nullcontext())
    fq.nvfp4_quantize_fused(x)
    (seen,) = fq.launched
    assert seen.is_contiguous() and not seen.is_neg()
    torch.testing.assert_close(seen, x.resolve_neg().contiguous())


def test_unsupported_inputs_raise(fq):
    with pytest.raises(ValueError):
        fq.nvfp4_quantize_fused(torch.randn(4, 32).half())
    with pytest.raises(ValueError):
        fq.nvfp4_quantize_fused(torch.randn(4, 24))
    with pytest.raises(ValueError):
        fq.nvfp4_quantize_fused(torch.randn(32))


def test_runtime_counts_are_not_specialized(fq):
    from unsloth.kernels import nvfp4_fused_quant as real

    def names(kernel):
        dns = getattr(kernel, "do_not_specialize", ())
        return {kernel.arg_names[i] if isinstance(i, int) else i for i in dns}

    assert {"n_groups", "groups_per_scale"} <= names(real._kernel)
    assert "n_groups" in names(real._dequant_kernel)
