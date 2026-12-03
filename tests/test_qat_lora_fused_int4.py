# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The fused int4 tail of merged QAT-LoRA (kernels/qat_int4.py) is bitwise the eager residual, so training,
its gradients and the torchao export are unchanged; UNSLOTH_QAT_LORA_FUSED=0 restores the eager path."""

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
    not has_real_cuda() or is_rocm_torch(torch), reason = "the fused int4 kernel is NVIDIA CUDA only"
)
DIM = 256


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = transformers.PretrainedConfig(tie_word_embeddings = False)
        self.up_proj = torch.nn.Linear(DIM, 3 * DIM, bias = False)
        self.down_proj = torch.nn.Linear(3 * DIM, DIM, bias = False)

    def forward(self, x):
        return self.down_proj(torch.relu(self.up_proj(x)))


def _model(
    monkeypatch,
    dtype = torch.bfloat16,
    seed = 0,
):
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    torch.manual_seed(seed)
    model = peft.get_peft_model(
        _Block().to("cuda", dtype),
        peft.LoraConfig(
            r = 16, lora_alpha = 32, target_modules = ["up_proj", "down_proj"], lora_dropout = 0.0
        ),
    )
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std = 0.02)
    try:
        return _prepare_model_for_qat(model, "int4", lora_mode = "merged")
    except (ImportError, NotImplementedError, RuntimeError) as exc:
        pytest.skip(f"int4 QAT unavailable here: {exc}")


def _layers(model):
    return [m for m in model.modules() if isinstance(m, peft.tuners.lora.Linear)]


def _int4_quantizer(model):
    quantizer = qlm._QUANTIZERS[_layers(model)[0].get_base_layer().weight_fake_quantizer._key]
    assert qlm._int4_group_size(quantizer) == 128
    return quantizer


def _special(rows, cols, dtype, seed):
    """Unit scale and LoRA scale weights, plus groups that are constant, zero, signed zero, tiny (subnormal in
    16 bits), huge, and a single outlier."""
    g = torch.Generator(device = "cuda").manual_seed(seed)
    W = torch.randn(rows, cols, device = "cuda", generator = g)
    W[::3] *= 0.02
    if cols >= 128 and rows >= 8:
        W[0, :128] = 0.0
        W[1, :128] = -0.0
        W[2, :128] = 0.375
        W[3, :128] *= 1e-39 if dtype == torch.bfloat16 else 1e-6
        W[4, :128] *= 2e3 if dtype == torch.float16 else 1e30
        W[5, :128] = 0.01
        W[5, 7] = 9.0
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
        B[3] = 0  # the subnormal row stays subnormal in the merge
    return qlm._merged_fp32(W, A, B, scale), A, B


def _eager_residual(merged, W, quantizer):
    quantized = quantizer(merged.to(W.dtype))
    return merged.clone().sub_(W).neg_().add_(quantized).to(quantized.dtype), quantized


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 128),
        (7, 128),
        (33, 256),
        (31, 384),
        (1024, 1024),
        (3072, 1024),
        (1000, 3072),
        (4097, 640),
    ],
)
def test_fused_residual_is_bitwise_the_eager_one(shape, dtype, monkeypatch):
    from unsloth.kernels import qat_int4
    quantizer = _int4_quantizer(_model(monkeypatch))
    for seed in range(3):
        W = _special(*shape, dtype, seed)
        merged, _, _ = _merged(W, seed, scale = (2.0, 0.5, 1 / 16)[seed])
        assert qat_int4.supported(merged, W, 128)
        eager, quantized = _eager_residual(merged, W, quantizer)
        fused = qat_int4.int4_residual(merged, W, 128)
        assert fused.dtype == eager.dtype and fused.stride() == eager.stride()
        assert torch.equal(fused.view(torch.int16), eager.view(torch.int16)), (fused != eager).sum()
        fused_q = qat_int4.int4_residual(merged, W, 128, quantized = True)
        assert torch.equal(fused_q.view(torch.int16), quantized.view(torch.int16))


def test_non_finite_groups_match_the_eager_residual(monkeypatch):
    """NaN and +-inf in a group: the same positions are NaN, every other element is bitwise the eager one."""
    from unsloth.kernels import qat_int4

    quantizer = _int4_quantizer(_model(monkeypatch))
    W = _special(16, 512, torch.bfloat16, 3)
    merged, _, _ = _merged(W, 3)
    merged[0, 5] = float("nan")
    merged[1, 130] = float("inf")
    merged[2, 300] = -float("inf")
    merged[3, 0:2] = float("inf")
    eager, quantized = _eager_residual(merged, W, quantizer)
    for out, ref in (
        (qat_int4.int4_residual(merged, W, 128), eager),
        (qat_int4.int4_residual(merged, W, 128, quantized = True), quantized),
    ):
        assert torch.equal(out.isnan(), ref.isnan()) and ref.isnan().any()
        keep = ~ref.isnan()
        assert torch.equal(out[keep].view(torch.int16), ref[keep].view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group_size", [16, 32, 64, 256, 512, 1024])
def test_other_group_sizes(group_size, dtype, monkeypatch):
    """Groups past 128 launch fewer rows per program (no register spill); 130 rows leave a partial last block."""
    import copy

    from unsloth.kernels import qat_int4

    quantizer = copy.deepcopy(_int4_quantizer(_model(monkeypatch)))
    quantizer.config.group_size = group_size
    W = _special(130, 2048, dtype, 7)
    merged, _, _ = _merged(W, 7)
    eager, quantized = _eager_residual(merged, W, quantizer)
    assert torch.equal(
        qat_int4.int4_residual(merged, W, group_size).view(torch.int16), eager.view(torch.int16)
    )
    assert torch.equal(
        qat_int4.int4_residual(merged, W, group_size, quantized = True).view(torch.int16),
        quantized.view(torch.int16),
    )


def test_engages_and_kill_switch(monkeypatch):
    """The model's residual op runs the kernel (count > 0); UNSLOTH_QAT_LORA_FUSED=0 runs none and gives the
    same forward and the same straight-through gradients, bit for bit."""
    results = {}
    for flag in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_QAT_LORA_FUSED", flag)
        model = _model(monkeypatch)
        torch.manual_seed(1)
        x = torch.randn(4, 9, DIM, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
        before = qlm.fused_stats()["calls"]
        out = model(x)
        params = [p for n, p in model.named_parameters() if "lora_" in n]
        grads = torch.autograd.grad(out.float().square().sum(), [x, *params])
        results[flag] = (out, grads, qlm.fused_stats()["calls"] - before)
    assert results["1"][2] == 2 and results["0"][2] == 0
    assert torch.equal(results["1"][0], results["0"][0])
    for a, b in zip(results["1"][1], results["0"][1]):
        assert torch.equal(a, b)


def test_compiled_region_uses_the_kernel_without_graph_breaks(monkeypatch):
    from unsloth.kernels.utils import get_lora_parameters

    monkeypatch.setenv("UNSLOTH_QAT_LORA_FUSED", "1")
    model = _model(monkeypatch)
    torch._dynamo.reset()
    explanation = torch._dynamo.explain(model)(
        torch.randn(3, DIM, device = "cuda", dtype = torch.bfloat16)
    )
    assert explanation.graph_break_count == 0, explanation.break_reasons

    def residuals():
        return [get_lora_parameters(proj)[0] for proj in _layers(model)]

    torch._dynamo.reset()
    compiled = torch.compile(residuals, fullgraph = True)
    with torch.no_grad():
        eager = residuals()
        before = qlm.fused_stats()["calls"]
        traced = compiled()
        assert qlm.fused_stats()["calls"] - before == 2
    for a, b in zip(eager, traced):
        assert torch.equal(a, b)


def test_exported_weights_are_bitwise_the_fused_trained_weights(monkeypatch):
    """save.py's merge, really quantized by torchao's int4 config, dequantizes to the weight the fused kernel
    trained on: Q = the kernel's quantized output, and the kernel's residual + s B A rounds back to it."""
    from torchao.quantization import quantize_
    from unsloth.kernels import qat_int4
    from unsloth.models._utils import _merged_torchao_config_for_peft_qat
    from unsloth.save import _merge_lora

    model = _model(monkeypatch)
    config = _merged_torchao_config_for_peft_qat(model).quant_type
    for proj in _layers(model):
        base = proj.get_base_layer()
        A, B = proj.lora_A["default"].weight, proj.lora_B["default"].weight
        s = proj.scaling["default"]
        with torch.no_grad():
            merged = qlm._merged_fp32(base.weight, A, B, s)
            trained = qat_int4.int4_residual(merged, base.weight, 128, quantized = True)
            residual = base.weight_fake_quantizer(base.weight)  # the op the training forward calls
            assert torch.equal(residual, qat_int4.int4_residual(merged, base.weight, 128))
        W, _ = _merge_lora(proj, "layer")
        plain = torch.nn.Sequential(torch.nn.Linear(W.shape[1], W.shape[0], bias = False)).to(
            "cuda", W.dtype
        )
        with torch.no_grad():
            plain[0].weight.copy_(W)
        try:
            quantize_(plain, config)
            weight = plain[0].weight
            packed = weight.qdata
        except (
            ImportError,
            NotImplementedError,
            RuntimeError,
            AssertionError,
            AttributeError,
        ) as exc:
            pytest.skip(f"real int4 quantization unavailable here: {exc}")
        low = torch.bitwise_left_shift(packed, 4).bitwise_right_shift(4)
        high = packed.bitwise_right_shift(4)
        codes = torch.stack([low, high], dim = -1).view(packed.shape[0], -1).float()
        group = weight.block_size[-1]
        exported = (
            codes * weight.scale.t().float().repeat_interleave(group, dim = -1)
            + weight.zero_point.t().float().repeat_interleave(group, dim = -1)
        ).to(weight.dtype)
        assert torch.equal(exported, trained), (exported != trained).float().mean()


def test_falls_back_where_it_does_not_apply(monkeypatch):
    from unsloth.kernels import qat_int4

    quantizer = _int4_quantizer(_model(monkeypatch))
    W = torch.randn(64, 256, device = "cuda", dtype = torch.bfloat16)
    merged, _, _ = _merged(W, 0)
    assert not qat_int4.supported(merged, W.float(), 128)  # fp32 weight
    assert not qat_int4.supported(merged[:, :200], W[:, :200], 128)  # partial group
    assert not qat_int4.supported(merged.cpu(), W.cpu(), 128)
    assert not qat_int4.supported(merged, W, 96)  # not a power of two
    before = dict(qlm.fused_stats())
    out = qlm._fused_tail(merged.cpu(), W.cpu(), quantizer)  # CPU: eager path, nothing counted
    assert out is None and qlm.fused_stats()["calls"] == before["calls"]
    monkeypatch.setenv("UNSLOTH_QAT_LORA_FUSED", "0")
    assert qlm._fused_tail(merged, W, quantizer) is None


@pytest.mark.skipif(
    not has_real_cuda() or torch.cuda.mem_get_info()[0] < 24 * 2**30, reason = "needs 24 GB free"
)
def test_int64_offsets_past_two_to_the_31(monkeypatch):
    """A weight with more than 2**31 elements: the last rows (offsets past 2**31) match the eager residual."""
    from unsloth.kernels import qat_int4

    quantizer = _int4_quantizer(_model(monkeypatch))
    rows, cols = 131_200, 16_384  # 2.15e9 elements
    W = torch.empty(rows, cols, device = "cuda", dtype = torch.bfloat16)
    merged = torch.empty(rows, cols, device = "cuda", dtype = torch.float32)
    g = torch.Generator(device = "cuda").manual_seed(0)
    for i in range(0, rows, 8192):
        chunk = torch.randn(min(8192, rows - i), cols, device = "cuda", generator = g)
        W[i : i + 8192] = chunk.to(torch.bfloat16)
        merged[i : i + 8192] = chunk + 1e-3 * torch.randn(chunk.shape, device = "cuda", generator = g)
    del chunk
    fused = qat_int4.int4_residual(merged, W, 128)
    for start in (0, rows - 300, (2**31) // cols - 5):
        sl = slice(start, start + 300)
        eager, _ = _eager_residual(merged[sl], W[sl], quantizer)
        assert torch.equal(fused[sl].view(torch.int16), eager.view(torch.int16)), start


class _EmbeddingBlock(_Block):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(64, DIM)
        self.lm_head = torch.nn.Linear(DIM, 64, bias = False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


def _int8_int4_model(monkeypatch, dtype = torch.bfloat16):
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    torch.manual_seed(0)
    model = peft.get_peft_model(
        _EmbeddingBlock().to("cuda", dtype),
        peft.LoraConfig(
            r = 16, lora_alpha = 32, target_modules = ["up_proj", "down_proj"], lora_dropout = 0.0
        ),
    )
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std = 0.02)
    try:
        return _prepare_model_for_qat(model, "int8-int4", lora_mode = "merged")
    except (ImportError, NotImplementedError, RuntimeError) as exc:
        pytest.skip(f"int8-int4 QAT unavailable here: {exc}")


def _skip_unsupported(dtype):
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Triton has no bf16 before sm80: the eager path runs there")


def _symmetric_quantizer(model):
    wrapper = _layers(model)[0].get_base_layer().weight_fake_quantizer
    assert wrapper.__dict__.get("_full", False)
    quantizer = qlm._QUANTIZERS[wrapper._key]
    assert qlm._intx_symmetric_group_size(quantizer, torch.bfloat16) == (32, True)
    assert qlm._intx_symmetric_group_size(quantizer, torch.float16) == (32, True)
    return quantizer


@pytest.mark.parametrize("scale_precision", [None, torch.float32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "shape", [(1, 32), (7, 128), (33, 256), (1024, 1024), (1000, 3072), (4097, 640)]
)
def test_symmetric_int4_is_bitwise_torchao(shape, dtype, scale_precision, monkeypatch):
    import copy

    from unsloth.kernels import qat_int4

    _skip_unsupported(dtype)
    quantizer = copy.deepcopy(_symmetric_quantizer(_int8_int4_model(monkeypatch)))
    quantizer.config.scale_precision = scale_precision
    assert qlm._intx_symmetric_group_size(quantizer, dtype) == (32, scale_precision is None)
    for seed in range(3):
        W = _special(*shape, dtype, seed)
        merged, _, _ = _merged(W, seed, scale = (2.0, 0.5, 1 / 16)[seed])
        assert qat_int4.supported(merged, W, 32)
        with torch.no_grad():
            eager = quantizer(merged.to(dtype))
        fused = qat_int4.int4_symmetric_quantized(
            merged, W, 32, scale_precision is None, qlm._intx_default_eps(dtype)
        )
        assert fused.dtype == eager.dtype == dtype
        assert torch.equal(fused.view(torch.int16), eager.view(torch.int16)), (fused != eager).sum()
        assert torch.equal(
            qlm._fused_tail(merged, W, quantizer, quantized = True).view(torch.int16),
            eager.view(torch.int16),
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_precision", [None, torch.float32])
@pytest.mark.parametrize("group_size", [16, 64, 128, 256])
def test_symmetric_int4_other_group_sizes_and_non_finite(
    group_size, scale_precision, dtype, monkeypatch
):
    import copy

    from unsloth.kernels import qat_int4

    _skip_unsupported(dtype)
    quantizer = copy.deepcopy(_symmetric_quantizer(_int8_int4_model(monkeypatch)))
    quantizer.config.granularity = type(quantizer.config.granularity)(group_size)
    quantizer.config.scale_precision = scale_precision
    W = _special(130, 2048, dtype, 7)
    merged, _, _ = _merged(W, 7)
    merged[0, 5] = float("nan")
    merged[1, 130] = float("inf")
    merged[2, 300] = -float("inf")
    merged[9, 0:16] = 1e-41
    with torch.no_grad():
        eager = quantizer(merged.to(dtype))
    fused = qat_int4.int4_symmetric_quantized(
        merged, W, group_size, scale_precision is None, qlm._intx_default_eps(dtype)
    )
    assert torch.equal(fused.isnan(), eager.isnan()) and eager.isnan().any()
    keep = ~eager.isnan()
    assert torch.equal(fused[keep].view(torch.int16), eager[keep].view(torch.int16))


def test_symmetric_int4_engages_and_kill_switch(monkeypatch):
    dtype = torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16
    results = {}
    for flag in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_QAT_LORA_FUSED", flag)
        model = _int8_int4_model(monkeypatch, dtype)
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


def test_symmetric_int4_falls_back_for_other_configs(monkeypatch):
    import copy

    quantizer = _symmetric_quantizer(_int8_int4_model(monkeypatch))
    for field, value in (
        ("eps", 1e-6),
        ("dtype", torch.int8),
        ("range_learning", True),
        ("scale_precision", torch.float16),
    ):
        other = copy.deepcopy(quantizer)
        setattr(other.config, field, value)
        assert qlm._intx_symmetric_group_size(other, torch.bfloat16) is None, field
    W = torch.randn(64, 256, device = "cuda", dtype = torch.bfloat16)
    merged, _, _ = _merged(W, 0)
    assert qlm._fused_tail(merged, W, quantizer) is None
    assert qlm._fused_tail(merged.cpu(), W.cpu(), quantizer, quantized = True) is None
    monkeypatch.setenv("UNSLOTH_QAT_LORA_FUSED", "0")
    assert qlm._fused_tail(merged, W, quantizer, quantized = True) is None


def test_symmetric_int4_eps_follows_torchao(monkeypatch):
    from unsloth.kernels import qat_int4
    quantizer = _symmetric_quantizer(_int8_int4_model(monkeypatch))
    for dtype in (torch.bfloat16, torch.float16):
        if dtype == torch.bfloat16 and torch.cuda.get_device_capability() < (8, 0):
            continue
        assert qlm._intx_default_eps(dtype) in (
            torch.finfo(dtype).eps,
            torch.finfo(dtype).smallest_normal,
        )
        W = _special(64, 256, dtype, 5) * 0.001
        merged, _, _ = _merged(W, 5, scale = 1 / 16)
        with torch.no_grad():
            eager = quantizer(merged.to(dtype))
        fused = qat_int4.int4_symmetric_quantized(merged, W, 32, True, qlm._intx_default_eps(dtype))
        assert torch.equal(fused.view(torch.int16), eager.view(torch.int16))
        for eps in (torch.finfo(dtype).eps, torch.finfo(dtype).smallest_normal):
            if eps == qlm._intx_default_eps(dtype):
                continue
            other = qat_int4.int4_symmetric_quantized(merged, W, 32, True, eps)
            assert not torch.equal(other.view(torch.int16), eager.view(torch.int16))


def _fp8_int4_model(monkeypatch, dtype = torch.bfloat16):
    monkeypatch.setenv("UNSLOTH_QAT_WEIGHT_MEMO", "0")
    torch.manual_seed(0)
    model = peft.get_peft_model(
        _EmbeddingBlock().to("cuda", dtype),
        peft.LoraConfig(
            r = 16, lora_alpha = 32, target_modules = ["up_proj", "down_proj"], lora_dropout = 0.0
        ),
    )
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std = 0.02)
    try:
        return _prepare_model_for_qat(model, "fp8-int4", lora_mode = "merged")
    except (ImportError, NotImplementedError, RuntimeError) as exc:
        pytest.skip(f"fp8-int4 QAT unavailable here: {exc}")


def _fp8_int4_quantizer(model):
    wrapper = _layers(model)[0].get_base_layer().weight_fake_quantizer
    assert wrapper.__dict__.get("_full", False)
    quantizer = qlm._QUANTIZERS[wrapper._key]
    if qlm._fp8_int4_group_size(quantizer) is None:
        pytest.skip("the straight-through fp8-int4 weight stage is not installed with this torchao")
    assert qlm._fp8_int4_group_size(quantizer) == 128
    return quantizer


def _fp8_special(rows, cols, dtype, seed):
    """_special plus fp8 row cases: all-zero rows, a subnormal row, a row whose fp16 scale underflows to 0 (scale
    1), exact ties on the e4m3 grid and on the int4 grid, a zero group in a live row, and one large outlier."""
    W = _special(rows, cols, dtype, seed).float()
    if rows >= 12 and cols >= 256:
        W[0] = 0.0
        W[1] = -0.0
        W[3] = torch.randn(cols, device = "cuda") * (1e-39 if dtype == torch.bfloat16 else 1e-6)
        W[6, :128] = 0.0
        W[7] *= 1e-5
        ties = [448.0, 1.0625, 1.1875, -1.0625, 0.5 + 1 / 32, -(0.5 + 1 / 32), 2**-10, -(2**-10)]
        W[8] = torch.tensor(ties * (cols // 8), device = "cuda")
        W[9] = torch.tensor(
            [7.0, 0.5, -0.5, 1.5, -1.5, 2.5, 3.5, -3.5] * (cols // 8), device = "cuda"
        )
        W[10, 5] = 3e4
    return W.to(dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 128),
        (7, 256),
        (12, 1024),
        (33, 384),
        (130, 2176),
        (1024, 1024),
        (1000, 3072),
        (4097, 640),
    ],
)
def test_fp8_int4_is_bitwise_the_eager_quantizer(shape, dtype, monkeypatch):
    from unsloth.kernels import qat_int4

    _skip_unsupported(dtype)
    quantizer = _fp8_int4_quantizer(_fp8_int4_model(monkeypatch))
    for seed in range(3):
        W = _fp8_special(*shape, dtype, seed)
        merged, _, _ = _merged(W, seed, scale = (2.0, 0.5, 1 / 16)[seed])
        if shape[0] >= 12:
            merged[0] = 0.0  # all-zero rows stay zero after the merge
            merged[1] = -0.0
        assert qat_int4.supported(merged, W, 128)
        with torch.no_grad():
            eager = quantizer(merged.to(dtype))
        fused = qat_int4.fp8_int4_quantized(merged, W, 128)
        assert fused.dtype == eager.dtype == dtype and fused.stride() == eager.stride()
        assert torch.equal(fused.view(torch.int16), eager.view(torch.int16)), (fused != eager).sum()
        before = qlm.fused_stats()["calls"]
        tail = qlm._fused_tail(merged, W, quantizer, quantized = True)
        assert qlm.fused_stats()["calls"] == before + 1
        assert torch.equal(tail.view(torch.int16), eager.view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_int4_every_row_scale(dtype, monkeypatch):
    """One row per positive finite 16-bit row amax: every fp8 row scale the weight dtype can produce (fp16's
    scalar division by 448 is a multiply by float32(1 / 448) on CUDA and rounds 39 of them differently from a
    true division; fp16 amaxes under about 1.3e-5 give scale 0, replaced by 1). NaN rows match eager's: the largest
    amaxes overflow in the fp8 dequantization (448 * scale rounds past the dtype's max), and in fp16 the int4
    reciprocal 1 / scale overflows for group amaxes under about 1.2e-4 (inf * 0 = NaN)."""
    from unsloth.kernels import qat_int4

    _skip_unsupported(dtype)
    quantizer = _fp8_int4_quantizer(_fp8_int4_model(monkeypatch))
    amax = torch.arange(1, 2**15, dtype = torch.int32, device = "cuda").to(torch.int16).view(dtype)
    amax = amax[torch.isfinite(amax)].float()
    g = torch.Generator(device = "cuda").manual_seed(11)
    merged = (torch.rand(amax.numel(), 128, device = "cuda", generator = g) * 2 - 1) * amax[:, None]
    merged[:, 0] = amax
    W = merged.to(dtype)
    with torch.no_grad():
        eager = quantizer(merged.to(dtype))
    fused = qat_int4.fp8_int4_quantized(merged, W, 128)
    assert torch.equal(fused.isnan(), eager.isnan())
    keep = ~eager.isnan()
    assert keep.all(1).sum() > 0.95 * amax.numel()
    assert torch.equal(fused[keep].view(torch.int16), eager[keep].view(torch.int16)), (
        ((fused != eager) & keep).any(1).sum()
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group_size", [16, 32, 64, 128, 256, 512, 1024])
def test_fp8_int4_other_group_sizes_and_non_finite(group_size, dtype, monkeypatch):
    """NaN and +-inf: the same positions are NaN (whole rows through the fp8 row scale), every other element is
    bitwise the eager one. 130 rows leave a partial last row block, 2176 columns a partial last chunk."""
    import copy

    from unsloth.kernels import qat_int4

    _skip_unsupported(dtype)
    quantizer = copy.deepcopy(_fp8_int4_quantizer(_fp8_int4_model(monkeypatch)))
    quantizer.config.group_size = group_size
    assert qlm._fp8_int4_group_size(quantizer) == group_size
    W = _fp8_special(130, 2176 if 2176 % group_size == 0 else 2048, dtype, 7)
    merged, _, _ = _merged(W, 7)
    merged[20, 5] = float("nan")
    merged[21, 130] = float("inf")
    merged[22, 300] = -float("inf")
    merged[23, 0:2] = float("inf")
    merged[24] = 1e-41
    with torch.no_grad():
        eager = quantizer(merged.to(dtype))
    fused = qat_int4.fp8_int4_quantized(merged, W, group_size)
    assert torch.equal(fused.isnan(), eager.isnan()) and eager.isnan().any()
    keep = ~eager.isnan()
    assert torch.equal(fused[keep].view(torch.int16), eager[keep].view(torch.int16))


def test_fp8_int4_engages_and_kill_switch(monkeypatch):
    """The model's quantized op runs the kernel (count > 0); UNSLOTH_QAT_LORA_FUSED=0 runs none and gives the
    same forward and the same straight-through gradients, bit for bit."""
    dtype = torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16
    results = {}
    for flag in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_QAT_LORA_FUSED", flag)
        model = _fp8_int4_model(monkeypatch, dtype)
        _fp8_int4_quantizer(model)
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


def test_fp8_int4_falls_back_where_it_does_not_apply(monkeypatch):
    """torchao's own rowwise stage (UNSLOTH_QAT_FP8_STE=0 gives NaN for zero rows), subclasses and instance
    overrides, bf16 activations, CPU tensors and the kill switch keep the eager path."""
    import copy
    import types

    from torchao.quantization.qat import fake_quantizer as fq

    quantizer = _fp8_int4_quantizer(_fp8_int4_model(monkeypatch))
    W = torch.randn(64, 256, device = "cuda", dtype = torch.bfloat16)
    merged, _, _ = _merged(W, 0)
    assert qlm._fused_tail(merged, W, quantizer) is None  # the residual path never takes it
    assert qlm._fused_tail(merged.cpu(), W.cpu(), quantizer, quantized = True) is None
    other = copy.deepcopy(quantizer)
    other.config.activation_dtype = torch.bfloat16
    assert qlm._fp8_int4_group_size(other) is None
    other = copy.deepcopy(quantizer)
    other.forward = types.MethodType(lambda self, w: w, other)
    assert qlm._fp8_int4_group_size(other) is None
    other = copy.deepcopy(quantizer)
    other.enabled = False
    assert qlm._fp8_int4_group_size(other) is None

    class _Sub(fq.Int4WeightFakeQuantizer):
        def _fp8_activations_forward(self, w):
            return w

    sub = _Sub(quantizer.config)
    assert qlm._fp8_int4_group_size(sub) is None
    ours = fq.Int4WeightFakeQuantizer.__dict__["_fp8_activations_forward"]
    monkeypatch.setattr(fq.Int4WeightFakeQuantizer, "_fp8_activations_forward", lambda self, w: w)
    assert qlm._fp8_int4_group_size(quantizer) is None
    monkeypatch.setattr(fq.Int4WeightFakeQuantizer, "_fp8_activations_forward", ours)
    assert qlm._fp8_int4_group_size(quantizer) == 128
    monkeypatch.setenv("UNSLOTH_QAT_LORA_FUSED", "0")
    assert qlm._fused_tail(merged, W, quantizer, quantized = True) is None
