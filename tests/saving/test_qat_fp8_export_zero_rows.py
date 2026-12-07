# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""fp8 torchao export of an all-zero weight row: torchao's scale is amax / 448 = 0 and its codes 0 / 0 = NaN, while
QAT trained the row as zeros (scale 1). The export writes zeros with scale 1; every other row is unchanged (CPU)."""

from __future__ import annotations

import importlib.util
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torchao") is None, reason = "require torchao"
)


def _fp8_weight(w, granularity):
    from torchao.quantization import Float8Tensor

    kwargs = {}
    try:
        from torchao.quantization.quantize_.common import KernelPreference
        kwargs["kernel_preference"] = KernelPreference.TORCH
    except Exception:
        pass
    return Float8Tensor.from_hp(
        w, float8_dtype = torch.float8_e4m3fn, granularity = granularity, **kwargs
    )


def _granularities():
    from torchao.quantization import PerRow, PerTensor
    return [PerRow(), PerTensor()]


@pytest.mark.parametrize("which", range(2))
def test_zero_rows_export_as_finite_zeros_and_other_rows_are_unchanged(which):
    from unsloth.models._utils import _finite_float8_zero_scales

    print("unsloth from", importlib.util.find_spec("unsloth").origin)
    granularity = _granularities()[which]
    torch.manual_seed(0)
    w = torch.randn(64, 128, dtype = torch.bfloat16)
    if which == 0:
        w[3] = 0
        w[40] = 0
    else:
        w.zero_()
    reference = _fp8_weight(w.clone(), granularity)
    lin = torch.nn.Linear(128, 64, bias = False)
    lin.weight = torch.nn.Parameter(_fp8_weight(w.clone(), granularity), requires_grad = False)
    model = torch.nn.Sequential(lin)
    assert not torch.isfinite(model[0].weight.dequantize()).all()  # torchao's export: NaN rows
    fixed = _finite_float8_zero_scales(model)
    assert fixed == (2 if which == 0 else 1)
    out = model[0].weight
    deq = out.dequantize()
    assert torch.isfinite(deq).all()
    zero_rows = (w == 0).all(dim = 1)
    assert (deq[zero_rows] == 0).all()
    # Nonzero rows: the same codes and scales, bit for bit.
    keep = ~zero_rows
    assert torch.equal(out.qdata[keep].view(torch.uint8), reference.qdata[keep].view(torch.uint8))
    if out.scale.numel() > 1:
        assert torch.equal(out.scale[keep], reference.scale[keep])
    assert _finite_float8_zero_scales(model) == 0  # idempotent


def test_no_zero_scale_changes_nothing():
    from torchao.quantization import PerRow
    from unsloth.models._utils import _finite_float8_zero_scales

    w = torch.randn(32, 64, dtype = torch.bfloat16)
    lin = torch.nn.Linear(64, 32, bias = False)
    lin.weight = torch.nn.Parameter(_fp8_weight(w, PerRow()), requires_grad = False)
    before = lin.weight.qdata.clone(), lin.weight.scale.clone()
    assert _finite_float8_zero_scales(torch.nn.Sequential(lin)) == 0
    assert torch.equal(lin.weight.qdata.view(torch.uint8), before[0].view(torch.uint8))
    assert torch.equal(lin.weight.scale, before[1])


def test_meta_weights_are_skipped():
    from torchao.quantization import PerRow
    from unsloth.models._utils import _finite_float8_zero_scales

    lin = torch.nn.Linear(16, 8, bias = False)
    weight = _fp8_weight(torch.zeros(8, 16, dtype = torch.bfloat16), PerRow()).to("meta")
    lin.weight = torch.nn.Parameter(weight, requires_grad = False)
    assert _finite_float8_zero_scales(torch.nn.Sequential(lin)) == 0


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(256, 256, bias = False)
        self.down_proj = torch.nn.Linear(256, 256, bias = False)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(32, 256)
        self.layers = torch.nn.ModuleList([_Block()])
        self.config = type("cfg", (), {"model_type": "llama"})()

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return None


def test_the_fp8_fp8_qat_convert_writes_no_nan(monkeypatch):
    """_convert_torchao_model (save_pretrained_torchao of a QAT model): torchao's fp8 quantize_ checks for an sm89+
    GPU, skipped here so the CPU runs the same Float8Tensor.from_hp."""
    from torchao.quantization import quant_api
    from unsloth.models._utils import _convert_torchao_model, _prepare_model_for_qat

    monkeypatch.setattr(quant_api, "_check_hardware_support", lambda *a, **k: None)
    model = _Model().to(torch.bfloat16)
    with torch.no_grad():
        model.layers[0].down_proj.weight[7] = 0
    model = _prepare_model_for_qat(model, "fp8-fp8")
    _convert_torchao_model(model)
    weight = model.layers[0].down_proj.weight
    assert type(weight).__name__ == "Float8Tensor" or hasattr(weight, "qdata")
    deq = weight.dequantize()
    assert torch.isfinite(deq).all()
    assert (deq[7] == 0).all()
    assert torch.isfinite(model.layers[0].q_proj.weight.dequantize()).all()


def _tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {f"t{i}": i for i in range(64)}
    vocab["<unk>"] = 64
    tok = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object = tok, unk_token = "<unk>")


def test_the_portable_fp8_export_writes_no_nan(tmp_path, monkeypatch):
    """_unsloth_save_torchao (save_method "torchao_fp8" / "portable_fp8", Studio's portable FP8) reloads the merged
    copy with Float8WeightOnlyConfig, which runs the same Float8Tensor.from_hp."""
    import unsloth.save as save
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 65,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        max_position_embeddings = 64,
    )
    model = LlamaForCausalLM(config).to(torch.bfloat16)
    with torch.no_grad():
        model.model.layers[0].mlp.down_proj.weight[5] = 0
    tokenizer = _tiny_tokenizer()

    def merged_16bit(model, tokenizer, save_directory, **kwargs):
        model.save_pretrained(save_directory)
        tokenizer.save_pretrained(save_directory)

    monkeypatch.setattr(save, "unsloth_generic_save", merged_16bit)
    out = save._unsloth_save_torchao(
        model, str(tmp_path / "out"), tokenizer, kind = "fp8", suffix = "torchao-fp8"
    )

    # Read the written tensors: transformers 4.57.6 cannot reload torchao 0.18's flattened fp8 safetensors.
    from safetensors.torch import load_file

    state = load_file(os.path.join(out, "model.safetensors"))
    prefix = "model.layers.0.mlp.down_proj."
    down = [v for k, v in state.items() if k.startswith(prefix)]
    qdata = next(v for v in down if v.dtype == torch.float8_e4m3fn)
    scale = next(v for v in down if v.dtype == torch.float32)
    deq = qdata.float() * scale.reshape(-1, 1)
    assert torch.isfinite(deq).all(), f"row 5: {deq[5, :4]}"
    assert (deq[5] == 0).all()
    assert (scale.flatten()[torch.arange(scale.numel()) != 5] > 0).all()
