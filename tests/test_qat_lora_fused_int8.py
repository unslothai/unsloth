# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The fused merged QAT-LoRA tail for the symmetric int8 recipes (kernels/qat_int4.py intx_symmetric): qat_scheme
"cactus" (int8, PerGroup(32)) and "int8" (int8, PerAxis(0): one scale per row of any length). The residual
Q(W + s B A) - s B A it writes is bitwise the eager torchao one, so training, its gradients and the export are
unchanged; UNSLOTH_QAT_LORA_FUSED=0 restores the eager path."""

import copy

import pytest
import torch
import transformers
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

pytest.importorskip("torchao.quantization.qat")
peft = pytest.importorskip("peft")

import unsloth  # noqa: F401
from unsloth.models import _qat_lora_merged as qlm
from unsloth.models._utils import _prepare_model_for_qat
from unsloth.rocm_build import is_rocm_torch

pytestmark = pytest.mark.skipif(
    not has_real_cuda() or is_rocm_torch(torch),
    reason = "the fused QAT-LoRA kernels are NVIDIA CUDA only",
)
DIM = 256
SCHEMES = {"cactus": 32, "int8": 0}


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = transformers.PretrainedConfig(tie_word_embeddings = False)
        self.up_proj = torch.nn.Linear(DIM, 3 * DIM, bias = False)
        self.down_proj = torch.nn.Linear(3 * DIM, DIM, bias = False)

    def forward(self, x):
        return self.down_proj(torch.relu(self.up_proj(x)))


def _dtype():
    return torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16


def _skip_unsupported(dtype):
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Triton has no bf16 before sm80: the eager path runs there")


def _model(
    monkeypatch,
    scheme,
    dtype = None,
):
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    torch.manual_seed(0)
    model = peft.get_peft_model(
        _Block().to("cuda", dtype or _dtype()),
        peft.LoraConfig(
            r = 16, lora_alpha = 32, target_modules = ["up_proj", "down_proj"], lora_dropout = 0.0
        ),
    )
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std = 0.02)
    try:
        return _prepare_model_for_qat(model, scheme, lora_mode = "merged")
    except (ImportError, NotImplementedError, RuntimeError) as exc:
        pytest.skip(f"{scheme} QAT unavailable here: {exc}")


def _quantizer(monkeypatch, scheme):
    model = _model(monkeypatch, scheme)
    layer = next(m for m in model.modules() if isinstance(m, peft.tuners.lora.Linear))
    wrapper = layer.get_base_layer().weight_fake_quantizer
    assert not wrapper.__dict__.get("_full", False)  # weight-only: the residual op
    quantizer = qlm._QUANTIZERS[wrapper._key]
    for dtype in (torch.bfloat16, torch.float16):
        assert qlm._intx_symmetric_group_size(quantizer, dtype) == (SCHEMES[scheme], True, 8)
    return copy.deepcopy(quantizer)


def _special(rows, cols, dtype, seed):
    """Unit scale and LoRA scale weights, plus groups / rows that are constant, zero, signed zero, tiny (subnormal
    in 16 bits), huge, and a single outlier."""
    g = torch.Generator(device = "cuda").manual_seed(seed)
    W = torch.randn(rows, cols, device = "cuda", generator = g)
    W[::3] *= 0.02
    if rows >= 8:
        W[0] = 0.0
        W[1] = -0.0
        W[2] = 0.375
        W[3] *= 1e-39 if dtype == torch.bfloat16 else 1e-6
        W[4] *= 2e3 if dtype == torch.float16 else 1e30
        W[5] = 0.01
        W[5, cols // 2] = 9.0
        W[6, : min(cols, 32)] = 0.0
    return W.to(dtype)


def _merged(
    W,
    seed,
    scale = 2.0,
    r = 16,
):
    g = torch.Generator(device = "cuda").manual_seed(seed + 1)
    A = torch.randn(r, W.shape[1], device = "cuda", generator = g, dtype = W.dtype) * 0.02
    B = torch.randn(W.shape[0], r, device = "cuda", generator = g, dtype = W.dtype) * 0.02
    if W.shape[0] >= 8:
        B[:4] = 0  # zero, signed zero, constant and subnormal rows stay so in the merge
    return qlm._merged_fp32(W, A, B, scale)


def _eager(merged, W, quantizer):
    with torch.no_grad():
        quantized = quantizer(merged.to(W.dtype))
    residual = merged.clone().sub_(W).neg_().add_(quantized).to(quantized.dtype)
    return residual, quantized


def _bits(t):
    return t.view(torch.int16)


@pytest.mark.parametrize("scheme", list(SCHEMES))
@pytest.mark.parametrize("scale_precision", [None, torch.float32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "shape",
    [(1, 32), (7, 128), (33, 256), (31, 384), (1000, 3072), (4097, 640), (9, 2048), (3, 8960)],
)
def test_fused_int8_is_bitwise_torchao(shape, dtype, scale_precision, scheme, monkeypatch):
    from unsloth.kernels import qat_int4

    _skip_unsupported(dtype)
    quantizer = _quantizer(monkeypatch, scheme)
    quantizer.config.scale_precision = scale_precision
    group = SCHEMES[scheme]
    lowp = scale_precision is None
    assert qlm._intx_symmetric_group_size(quantizer, dtype) == (group, lowp, 8)
    eps = qlm._intx_default_eps(dtype)
    for seed in range(3):
        W = _special(*shape, dtype, seed)
        merged = _merged(W, seed, scale = (2.0, 0.5, 1 / 16)[seed])
        assert qat_int4.supported(merged, W, group)
        residual, quantized = _eager(merged, W, quantizer)
        fused_q = qat_int4.intx_symmetric(merged, W, group, lowp, eps, 8, quantized = True)
        fused_r = qat_int4.intx_symmetric(merged, W, group, lowp, eps, 8, quantized = False)
        assert fused_q.dtype == fused_r.dtype == dtype
        assert torch.equal(_bits(fused_q), _bits(quantized)), (fused_q != quantized).sum()
        assert torch.equal(_bits(fused_r), _bits(residual)), (fused_r != residual).sum()
        assert torch.equal(_bits(qlm._fused_tail(merged, W, quantizer)), _bits(residual))
        assert torch.equal(
            _bits(qlm._fused_tail(merged, W, quantizer, quantized = True)), _bits(quantized)
        )


@pytest.mark.parametrize("scheme", list(SCHEMES))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_int8_non_finite_and_strided(scheme, dtype, monkeypatch):
    from unsloth.kernels import qat_int4

    _skip_unsupported(dtype)
    quantizer = _quantizer(monkeypatch, scheme)
    group = SCHEMES[scheme]
    eps = qlm._intx_default_eps(dtype)
    W = _special(130, 2048, dtype, 7)
    merged = _merged(W, 7)
    merged[10, 5] = float("nan")
    merged[11, 130] = float("inf")
    merged[12, 300] = -float("inf")
    merged[13, 0:16] = 1e-41
    residual, quantized = _eager(merged, W, quantizer)
    fused_q = qat_int4.intx_symmetric(merged, W, group, True, eps, 8, quantized = True)
    fused_r = qat_int4.intx_symmetric(merged, W, group, True, eps, 8, quantized = False)
    for fused, eager in ((fused_q, quantized), (fused_r, residual)):
        assert torch.equal(fused.isnan(), eager.isnan()) and eager.isnan().any()
        keep = ~eager.isnan()
        assert torch.equal(_bits(fused[keep]), _bits(eager[keep]))
    # Row strided views (a slice of a wider buffer), as the fused path accepts them.
    big_m = torch.zeros(130, 2048 + 64, device = "cuda")
    big_w = torch.zeros(130, 2048 + 64, device = "cuda", dtype = dtype)
    big_m[:, :2048] = merged
    big_w[:, :2048] = W
    m_view, w_view = big_m[:, :2048], big_w[:, :2048]
    assert qat_int4.supported(m_view, w_view, group)
    fused = qat_int4.intx_symmetric(m_view, w_view, group, True, eps, 8, quantized = False)
    assert torch.equal(fused.isnan(), fused_r.isnan())
    keep = ~fused_r.isnan()
    assert torch.equal(_bits(fused[keep]), _bits(fused_r[keep]))


@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_fused_int8_engages_and_kill_switch(scheme, monkeypatch):
    dtype = _dtype()
    results = {}
    for flag in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_QAT_LORA_FUSED", flag)
        model = _model(monkeypatch, scheme, dtype)
        torch.manual_seed(1)
        x = torch.randn(4, 9, DIM, device = "cuda", dtype = dtype, requires_grad = True)
        before = qlm.fused_stats()["calls"]
        out = model(x)
        params = [p for n, p in model.named_parameters() if "lora_" in n]
        grads = torch.autograd.grad(out.float().square().sum(), [x, *params])
        results[flag] = (out, grads, qlm.fused_stats()["calls"] - before)
    assert results["1"][2] == 2 and results["0"][2] == 0
    assert torch.equal(results["1"][0], results["0"][0])
    for a, b in zip(results["1"][1], results["0"][1]):
        assert torch.equal(a, b)


@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_fused_int8_falls_back_for_other_configs(scheme, monkeypatch):
    quantizer = _quantizer(monkeypatch, scheme)
    for field, value in (
        ("eps", 1e-6),
        ("dtype", torch.int2),
        ("range_learning", True),
        ("scale_precision", torch.float16),
    ):
        other = copy.deepcopy(quantizer)
        setattr(other.config, field, value)
        assert qlm._intx_symmetric_group_size(other, torch.bfloat16) is None, field
    W = torch.randn(64, 256, device = "cuda", dtype = _dtype())
    merged = _merged(W, 0)
    assert qlm._fused_tail(merged.cpu(), W.cpu(), quantizer) is None
    monkeypatch.setenv("UNSLOTH_QAT_LORA_FUSED", "0")
    assert qlm._fused_tail(merged, W, quantizer) is None
