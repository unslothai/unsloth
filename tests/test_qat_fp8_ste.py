# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""fp8 fake quant backward (_qat_fp8_ste.py): torchao's Float8FakeQuantizer rounds the incoming gradient to
float8_e4m3fn inside its dequantize, so training-sized gradients flush to zero and the loss gradient never reaches
the model through a fake quantized lm_head. After _prepare_model_for_qat the gradient passes through unchanged
and the forward is unchanged bit for bit."""

import pytest
import torch
import transformers

pytest.importorskip("torchao.quantization.qat")
fq = pytest.importorskip("torchao.quantization.qat.fake_quantizer")
if not hasattr(fq, "Float8FakeQuantizer"):
    pytest.skip("torchao without Float8FakeQuantizer", allow_module_level = True)

import unsloth  # noqa: F401
from torchao.quantization import PerRow, PerTensor
from torchao.quantization.qat import Float8FakeQuantizeConfig
from unsloth.models._utils import _prepare_model_for_qat

DIM = 128


@pytest.fixture
def ste():
    from unsloth.models import _qat_fp8_ste
    _qat_fp8_ste.install_float8_fake_quant_ste()
    return _qat_fp8_ste


class _Head(torch.nn.Module):
    """A decoder stand-in: one projection, then an lm_head, like the last layer of a causal LM."""

    def __init__(self, dtype):
        super().__init__()
        self.config = transformers.PretrainedConfig(tie_word_embeddings = False)
        self.o_proj = torch.nn.Linear(DIM, DIM, bias = False, dtype = dtype)
        self.lm_head = torch.nn.Linear(DIM, 4 * DIM, bias = False, dtype = dtype)

    def forward(self, x):
        return self.lm_head(self.o_proj(x))


def _torchao_reference(config, x):
    """torchao's Float8FakeQuantizer.forward, inlined, so the comparison does not depend on the class patch."""
    block_size = fq.get_block_size(x.shape, config.granularity)
    scale = fq._choose_scale_float8(
        x, block_size, config.dtype, hp_value_lb = config.hp_value_lb, hp_value_ub = config.hp_value_ub
    )
    return fq._dequantize_affine_float8(
        fq._quantize_affine_float8(x, scale, config.dtype), scale, x.dtype
    )


def _inputs(dtype, shape = (2, 16, DIM)):
    torch.manual_seed(0)
    x = torch.randn(*shape) * 3
    x.view(-1, DIM)[0, 5] = 500.0  # an outlier channel, as in Qwen3 hidden states
    return x.to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prepared_fp8_lm_head_passes_gradient(dtype):
    """Flip test: on the merge base the gradient into the lm_head input is all zero but one element per row."""
    model = _prepare_model_for_qat(_Head(dtype), "fp8-fp8")
    head = model.lm_head
    assert isinstance(head.activation_fake_quantizer, fq.Float8FakeQuantizer)
    h = _inputs(dtype).requires_grad_(True)
    logits = head(h)
    # Cross-entropy sized upstream gradients: softmax - onehot over a batch mean.
    g = (torch.randn_like(logits.float()) * 1e-3).to(dtype)
    logits.backward(g)
    w = head.weight_fake_quantizer(head.weight).detach()
    expected = (g.float() @ w.float()).to(dtype)  # d/dh with h fake quantized straight through
    zero = (h.grad == 0).float().mean().item()
    assert zero < 0.01, f"{zero:.1%} of the lm_head input gradient is exactly zero"
    torch.testing.assert_close(h.grad.float(), expected.float(), rtol = 2e-2, atol = 1e-5)


@pytest.mark.parametrize("float8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("granularity", [PerRow(), PerTensor()])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_forward_bitwise_and_gradient_straight_through(ste, granularity, dtype, float8_dtype):
    config = Float8FakeQuantizeConfig(dtype = float8_dtype, granularity = granularity)
    quantizer = fq.Float8FakeQuantizer(config)
    x = _inputs(dtype, (32, DIM)).requires_grad_(True)
    out = quantizer(x)
    assert torch.equal(out, _torchao_reference(config, x.detach()))
    for magnitude in (1.0, 1e-4, 1e-8):
        x.grad = None
        g = (torch.randn_like(out.float()) * magnitude).to(dtype)
        out.backward(g, retain_graph = True)
        assert torch.equal(x.grad, g), magnitude


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rowwise_forward_peak_bytes(ste, dtype):
    """Rowwise 16-bit inputs round trip in one FP32 buffer: 4 bytes of scratch + the 16-bit output per value,
    not torchao's FP32 cast, scaled, clamped and dequantized copies (13 bytes per value)."""
    import weakref
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    class Live(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.refs, self.size, self.cur, self.peak = {}, {}, 0, 0

        def drop(self, ptr):
            self.refs[ptr] -= 1
            if self.refs[ptr] == 0:
                del self.refs[ptr]
                self.cur -= self.size.pop(ptr)

        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            for t in tree_flatten(out)[0]:
                if isinstance(t, torch.Tensor):
                    st = t.untyped_storage()
                    ptr = st.data_ptr()
                    if ptr not in self.refs:
                        self.refs[ptr], self.size[ptr] = 0, st.nbytes()
                        self.cur += st.nbytes()
                        self.peak = max(self.peak, self.cur)
                    self.refs[ptr] += 1
                    weakref.finalize(t, self.drop, ptr)
            return out

    quantizer = fq.Float8FakeQuantizer(
        Float8FakeQuantizeConfig(dtype = torch.float8_e4m3fn, granularity = PerRow())
    )
    x = _inputs(dtype, (256, 4 * DIM))
    mode = Live()
    with mode:
        out = quantizer(x)
    assert torch.equal(out, _torchao_reference(quantizer.config, x))
    assert mode.peak <= 6.1 * x.numel(), mode.peak / x.numel()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_selective_checkpoint_caching_casts(ste, dtype):
    from functools import partial
    from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

    quantizer = fq.Float8FakeQuantizer(
        Float8FakeQuantizeConfig(dtype = torch.float8_e4m3fn, granularity = PerRow())
    )
    x = _inputs(dtype, (16, DIM)).requires_grad_(True)
    # The square saves its input, so backward recomputes the region and checks the cached casts.
    context_fn = partial(create_selective_checkpoint_contexts, [torch.ops.aten._to_copy.default])
    out = checkpoint(lambda t: quantizer(t).square(), x, use_reentrant = False, context_fn = context_fn)
    out.sum().backward()
    y = _torchao_reference(quantizer.config, x.detach())
    assert torch.equal(out, y.square())
    assert torch.equal(x.grad, 2 * y)


def test_upper_bound_clamp_masks_gradient(ste):
    config = Float8FakeQuantizeConfig(
        dtype = torch.float8_e4m3fn, granularity = PerRow(), hp_value_ub = 4.0
    )
    quantizer = fq.Float8FakeQuantizer(config)
    x = _inputs(torch.float32, (8, DIM)).requires_grad_(True)
    out = quantizer(x)
    assert torch.equal(out, _torchao_reference(config, x.detach()))
    out.backward(torch.ones_like(out))
    assert torch.equal(x.grad, (x.detach().abs() <= 4.0).float())


def test_disabled_quantizer_is_identity(ste):
    quantizer = fq.Float8FakeQuantizer(
        Float8FakeQuantizeConfig(dtype = torch.float8_e4m3fn, granularity = PerRow())
    )
    quantizer.enabled = False
    x = _inputs(torch.float32, (4, DIM))
    assert quantizer(x) is x


def test_quantizer_without_enabled_attribute(ste):
    # torchao 0.17's Float8FakeQuantizer never sets `enabled` (0.18 does): the forward must not read it.
    quantizer = fq.Float8FakeQuantizer(
        Float8FakeQuantizeConfig(dtype = torch.float8_e4m3fn, granularity = PerRow())
    )
    quantizer.__dict__.pop("enabled", None)
    assert not hasattr(quantizer, "enabled")
    x = _inputs(torch.float32, (4, DIM)).requires_grad_(True)
    out = quantizer(x)
    assert torch.equal(out, _torchao_reference(quantizer.config, x.detach()))
    out.backward(torch.ones_like(out))
    assert torch.equal(x.grad, torch.ones_like(x))


def test_compiled_matches_eager(ste):
    quantizer = fq.Float8FakeQuantizer(
        Float8FakeQuantizeConfig(dtype = torch.float8_e4m3fn, granularity = PerRow())
    )
    x = _inputs(torch.bfloat16, (64, DIM))
    g = (torch.randn(64, DIM) * 1e-3).to(torch.bfloat16)
    grads = []
    for fn in (quantizer, torch.compile(quantizer, backend = "aot_eager")):
        xi = x.clone().requires_grad_(True)
        out = fn(xi)
        out.backward(g)
        grads.append((out.detach(), xi.grad))
    assert torch.equal(grads[0][0], grads[1][0])
    assert torch.equal(grads[0][1], g) and torch.equal(grads[1][1], g)


def test_weight_memo_wraps_straight_through_forward(ste):
    from unsloth.models import _qat_weight_memo

    model = _prepare_model_for_qat(_Head(torch.float32), "fp8-fp8")
    forward = fq.Float8FakeQuantizer.__dict__["forward"]
    assert ste._already_installed(forward)
    # A second prepare leaves one straight-through forward, whatever wraps it.
    _prepare_model_for_qat(_Head(torch.float32), "fp8-fp8")
    assert ste._already_installed(fq.Float8FakeQuantizer.__dict__["forward"])
    assert getattr(_qat_weight_memo, "install_qat_weight_memo", None) is not None
    assert getattr(model.lm_head.activation_fake_quantizer, "enabled", True)


def test_kill_switch_keeps_torchao_backward(monkeypatch):
    from unsloth.models import _qat_fp8_ste

    def torchao_forward(self, x):
        return x

    monkeypatch.setattr(fq.Float8FakeQuantizer, "forward", torchao_forward)
    monkeypatch.setenv("UNSLOTH_QAT_FP8_STE", "0")
    assert _qat_fp8_ste.install_float8_fake_quant_ste() == -1
    assert fq.Float8FakeQuantizer.__dict__["forward"] is torchao_forward
    monkeypatch.setenv("UNSLOTH_QAT_FP8_STE", "1")
    _qat_fp8_ste.install_float8_fake_quant_ste()
    assert _qat_fp8_ste._already_installed(fq.Float8FakeQuantizer.__dict__["forward"])
