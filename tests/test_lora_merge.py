# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch
import torch.nn as nn

import unsloth  # noqa: F401
from unsloth.models import lora_merge as LM

peft = pytest.importorskip("peft")
FP8Linear = pytest.importorskip("transformers.integrations.finegrained_fp8").FP8Linear


def _fp8_linear(out_f, in_f, block, bias, seed):
    g = torch.Generator().manual_seed(seed)
    import inspect

    bias_kw = "bias" if "bias" in inspect.signature(FP8Linear.__init__).parameters else "has_bias"
    layer = FP8Linear(in_f, out_f, block_size = block, **{bias_kw: bias})
    W = torch.randn(out_f, in_f, generator = g) * 0.05
    rows, cols = -(-out_f // block[0]), -(-in_f // block[1])
    scale = torch.empty(rows, cols)
    for i in range(rows):
        for j in range(cols):
            tile = W[i * block[0] : (i + 1) * block[0], j * block[1] : (j + 1) * block[1]]
            scale[i, j] = tile.abs().amax() / 448.0
    full = scale.repeat_interleave(block[0], 0)[:out_f].repeat_interleave(block[1], 1)[:, :in_f]
    layer.weight.data = (W / full).to(torch.float8_e4m3fn)
    layer.weight_scale_inv.data = scale
    if bias:
        layer.bias.data = torch.randn(out_f, generator = g).to(torch.bfloat16)
    dense = layer.weight.data.float() * full
    return layer, dense


class _Tiny(nn.Module):
    def __init__(self, block, bias):
        super().__init__()
        self.q_proj, self.q_dense = _fp8_linear(384, 256, block, bias, 1)
        self.o_proj, self.o_dense = _fp8_linear(256, 384, block, False, 2)


def _peft(block, bias):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    model = _Tiny(block, bias)
    config = LoraConfig(
        r = 8, lora_alpha = 16, target_modules = ["q_proj", "o_proj"], init_lora_weights = False
    )
    model = get_peft_model(model, config)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.bfloat16)
    return model


def _expected(lora_layer, dense):
    A = lora_layer.lora_A["default"].weight.float()
    B = lora_layer.lora_B["default"].weight.float()
    return dense + (B @ A) * lora_layer.scaling["default"]


@pytest.mark.parametrize("block", [(128, 128), (64, 128)])
@pytest.mark.parametrize("bias", [False, True])
def test_merge_and_unload_dequantizes_fp8_base(block, bias):
    model = _peft(block, bias)
    tiny = model.base_model.model
    expected = {
        "q_proj": _expected(tiny.q_proj, tiny.q_dense),
        "o_proj": _expected(tiny.o_proj, tiny.o_dense),
    }
    merged = model.merge_and_unload()
    for name, want in expected.items():
        layer = getattr(merged, name)
        assert type(layer) is nn.Linear
        assert layer.weight.dtype == torch.bfloat16
        assert "weight_scale_inv" not in layer._parameters
        assert LM._FP8_MERGE_STATE not in layer.__dict__
        torch.testing.assert_close(layer.weight.float(), want, rtol = 1e-2, atol = 2e-3)
        x = torch.randn(3, layer.in_features, dtype = torch.bfloat16)
        ref = x.float() @ want.T + (0 if layer.bias is None else layer.bias.float())
        torch.testing.assert_close(layer(x).float(), ref, rtol = 3e-2, atol = 3e-2)


def test_merge_then_unmerge_restores_fp8_codes():
    model = _peft((128, 128), True)
    layer = model.base_model.model.q_proj
    base = layer.get_base_layer()
    codes = base.weight.data.clone()
    scale = base.weight_scale_inv.data.clone()
    model.merge_adapter()
    assert type(base) is nn.Linear and base.weight.dtype == torch.bfloat16
    model.unmerge_adapter()
    assert type(base) is FP8Linear
    assert base.weight.dtype == torch.float8_e4m3fn
    assert torch.equal(base.weight.data.view(torch.uint8), codes.view(torch.uint8))
    assert torch.equal(base.weight_scale_inv.data, scale)
    assert LM._FP8_MERGE_STATE not in base.__dict__


def test_safe_merge_on_fp8_base():
    model = _peft((128, 128), False)
    tiny = model.base_model.model
    want = _expected(tiny.o_proj, tiny.o_dense)
    merged = model.merge_and_unload(safe_merge = True)
    torch.testing.assert_close(merged.o_proj.weight.float(), want, rtol = 1e-2, atol = 2e-3)


def test_16bit_base_merge_untouched():
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 32, bias = False))
    before = model[0].weight.detach().clone()
    model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["0"], init_lora_weights = False))
    lora = model.base_model.model[0]
    want = (
        before
        + (lora.lora_B["default"].weight @ lora.lora_A["default"].weight) * lora.scaling["default"]
    )
    merged = model.merge_and_unload()
    torch.testing.assert_close(merged[0].weight, want)


def _small_delta_model(seed = 0):
    from peft import LoraConfig, get_peft_model

    g = torch.Generator().manual_seed(seed)
    model = nn.Sequential(nn.Linear(512, 256, bias = False))
    model[0].weight.data = (torch.randn(256, 512, generator = g) * 0.05).to(torch.bfloat16)
    model = get_peft_model(model, LoraConfig(r = 8, lora_alpha = 8, target_modules = ["0"]))
    lora = model.base_model.model[0]
    # Coherent delta of 3e-5, below half a bfloat16 ulp for most of W, so round to nearest drops it.
    lora.lora_A["default"].weight.data = torch.full((8, 512), 0.0625)
    lora.lora_B["default"].weight.data = torch.full((256, 8), 6e-5)
    for p in lora.parameters():
        p.data = p.data.to(torch.bfloat16)
    W = lora.base_layer.weight.detach().float().clone()
    delta = lora.lora_B["default"].weight.float() @ lora.lora_A["default"].weight.float()
    return model, W, delta


def _nearest(W, delta):
    return W.to(torch.bfloat16) + delta.to(torch.bfloat16)


@pytest.mark.parametrize("mode", [None, "stochastic"])
def test_merge_and_unload_keeps_sub_ulp_delta(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
    model, W, delta = _small_delta_model()
    merged = model.merge_and_unload()[0].weight
    assert merged.dtype == torch.bfloat16
    assert (_nearest(W, delta).float() - W).mean() < delta.mean() / 6
    shift = (merged.float() - W).mean()
    torch.testing.assert_close(shift, delta.mean(), atol = 0, rtol = 0.1)
    rows = (merged.float() - W).sum(1) / delta.sum(1)
    assert rows.mean().item() == pytest.approx(1.0, abs = 0.1)


def test_merge_and_unload_rounds_to_nearest_on_request(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    model, W, delta = _small_delta_model()
    merged = model.merge_and_unload()[0].weight
    assert torch.equal(merged, _nearest(W, delta))


def test_merge_and_unload_reproducible(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "stochastic")
    a = _small_delta_model()[0].merge_and_unload()[0].weight
    b = _small_delta_model()[0].merge_and_unload()[0].weight
    assert torch.equal(a, b)


def test_merge_adapter_keeps_peft_rounding(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "stochastic")
    model, W, delta = _small_delta_model()
    model.merge_adapter()
    merged = model.base_model.model[0].base_layer.weight
    assert torch.equal(merged, _nearest(W, delta))


def test_fp32_bias_follows_the_dense_weight():
    model = _peft((128, 128), True)
    base = model.base_model.model.q_proj.get_base_layer()
    bias = base.bias
    base.bias = nn.Parameter(bias.data.float())
    fp32_bias = base.bias
    model.merge_adapter()
    assert base.bias.dtype == base.weight.dtype == torch.bfloat16
    base(torch.randn(2, base.in_features, dtype = torch.bfloat16))
    model.unmerge_adapter()
    assert base.bias is fp32_bias
    merged = model.merge_and_unload().q_proj
    assert merged.bias.dtype == merged.weight.dtype
    merged(torch.randn(2, merged.in_features, dtype = torch.bfloat16))


def test_stochastic_safe_merge_keeps_lora_bias_dtype(monkeypatch):
    from peft import LoraConfig, get_peft_model

    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "stochastic")
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 32, bias = True)).to(torch.bfloat16)
    model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["0"], lora_bias = True))
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    merged = model.merge_and_unload(safe_merge = True)[0]
    assert merged.weight.dtype == merged.bias.dtype == torch.bfloat16
    merged(torch.randn(2, 64, dtype = torch.bfloat16))


def test_fp8_merge_follows_model_dtype_and_marks_dense_layers():
    from transformers import PretrainedConfig

    model = _peft((128, 128), False)
    tiny = model.base_model.model
    tiny.config = PretrainedConfig(torch_dtype = torch.float16)
    tiny.config.quantization_config = {"quant_method": "fp8", "modules_to_not_convert": ["lm_head"]}
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.merge_adapter()
    assert tiny.q_proj.get_base_layer().weight.dtype == torch.float16
    model.unmerge_adapter()
    merged = model.merge_and_unload()
    assert merged.q_proj.weight.dtype == merged.o_proj.weight.dtype == torch.float16
    merged.q_proj(torch.randn(2, merged.q_proj.in_features, dtype = torch.float16))
    assert merged.config.quantization_config["modules_to_not_convert"] == [
        "lm_head",
        "q_proj",
        "o_proj",
    ]


def test_final_merge_frees_fp8_codes_per_layer(monkeypatch):
    model = _peft((128, 128), False)
    tiny = model.base_model.model
    seen = []
    original = LM._densify_fp8

    def spy(base, *args):
        seen.append(sum(LM._FP8_MERGE_STATE in m.__dict__ for m in tiny.modules()))
        return original(base, *args)

    monkeypatch.setattr(LM, "_densify_fp8", spy)
    merged = model.merge_and_unload()
    assert seen == [0, 0]
    assert not any(LM._FP8_MERGED in m.__dict__ for m in merged.modules())


@pytest.mark.parametrize("marked", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_merged_4bit_weight_still_decodes_to_the_model_dtype(dtype, marked):
    # A trained LoRA is large enough for PEFT's own merge, which quantizes a float32 sum.
    bnb = pytest.importorskip("bitsandbytes")
    torch.manual_seed(0)
    model = nn.Module()
    # PEFT asks the model. One that is built from vLLM's weights (fast_inference) has no mark.
    model.is_loaded_in_4bit = marked
    model.q_proj = bnb.nn.Linear4bit(128, 64, bias = False, compute_dtype = dtype, quant_type = "nf4")
    model.q_proj.weight = bnb.nn.Params4bit(
        torch.randn(64, 128, dtype = dtype) * 0.05, requires_grad = False, quant_type = "nf4"
    )
    try:
        model.q_proj.weight = model.q_proj.weight.to("cpu")
        assert model.q_proj.weight.quant_state.dtype == dtype
    except (AssertionError, RuntimeError, AttributeError) as error:
        pytest.skip(f"bitsandbytes does not quantize on the CPU here: {error}")
    config = peft.LoraConfig(r = 4, target_modules = ["q_proj"], init_lora_weights = False)
    model = peft.get_peft_model(model, config)
    layer = model.base_model.model.q_proj
    assert isinstance(layer, peft.tuners.lora.Linear) != marked
    with torch.no_grad():
        want = layer.get_delta_weight("default").float()
        want += bnb.functional.dequantize_4bit(
            layer.base_layer.weight.data, layer.base_layer.weight.quant_state
        ).float()
    layer.merge()
    state = layer.base_layer.weight.quant_state
    assert state.dtype == dtype
    merged = bnb.functional.dequantize_4bit(layer.base_layer.weight.data, state)
    assert merged.dtype == dtype
    assert (merged.float() - want).norm() < 0.2 * want.norm()
    layer.unmerge()
    assert layer.base_layer.weight.quant_state.dtype == dtype


def _unmarked_4bit(bnb, packed = True):
    torch.manual_seed(0)
    model = nn.Module()
    model.q_proj = bnb.nn.Linear4bit(128, 64, bias = False, quant_type = "nf4")
    weight = bnb.nn.Params4bit(
        torch.randn(64, 128, dtype = torch.bfloat16) * 0.05, requires_grad = False, quant_type = "nf4"
    )
    if packed:
        try:
            weight = weight.to("cpu")
            assert weight.quant_state is not None
        except (AssertionError, RuntimeError, AttributeError) as error:
            pytest.skip(f"bitsandbytes does not quantize on the CPU here: {error}")
    model.q_proj.weight = weight
    config = peft.LoraConfig(r = 4, target_modules = ["q_proj"], init_lora_weights = False)
    return peft.get_peft_model(model, config)


@pytest.mark.parametrize("fails", [False, True])
def test_a_4bit_weight_from_vllm_merges_with_its_own_to(monkeypatch, fails):
    bnb = pytest.importorskip("bitsandbytes")
    layer = _unmarked_4bit(bnb).base_model.model.q_proj
    weight, params4bit = layer.base_layer.weight, bnb.nn.Params4bit
    weight.to = own_to = lambda *args, **kwargs: weight

    def strict(data, **kwargs):  # bitsandbytes < 0.50 takes no other arguments
        assert "to" not in kwargs
        if fails:
            raise RuntimeError("no room")
        return params4bit(data, **kwargs)

    monkeypatch.setattr(bnb.nn, "Params4bit", strict)
    if fails:
        with pytest.raises(RuntimeError, match = "no room"):
            layer.merge()
        assert layer.base_layer.weight is weight and weight.to is own_to
        assert not layer.merged_adapters
    else:
        layer.merge()
        assert layer.merged_adapters and "to" not in vars(layer.base_layer.weight)
        layer.unmerge()


def test_a_4bit_layer_that_is_not_packed_yet_merges_in_16_bit():
    bnb = pytest.importorskip("bitsandbytes")
    layer = _unmarked_4bit(bnb, packed = False).base_model.model.q_proj
    before = layer.base_layer.weight.data.clone()
    layer.merge()
    assert not torch.equal(layer.base_layer.weight.data, before)
    layer.unmerge()
    assert torch.allclose(layer.base_layer.weight.data, before, atol = 1e-2)
