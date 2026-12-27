# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU reference checks for the PQ2_0 grid and its GGUF representation."""

from types import SimpleNamespace

import pytest
import torch

import unsloth  # noqa: F401

pytest.importorskip("torchao")

from unsloth.models._utils import _prepare_model_for_qat
from unsloth.models.qat_pq2 import (
    PQ2WeightFakeQuantizer,
    _pack,
    _pq2_codes,
    export_pq2_gguf,
)
from unsloth.save import _unsloth_save_torchao_with_attached_config


def _matrix():
    h = torch.ones(1, 1)
    while len(h) < 128:
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    return h / 128**0.5


def test_pq2_half_ties_and_rounded_scale():
    blocks = torch.zeros(3, 128)
    blocks[0, :5] = torch.tensor([2.0, -1.0, 1.0, -0.99, 0.99])
    blocks[1, :2] = torch.tensor([1.0004, 0.5001])
    codes, scale = _pq2_codes(blocks)
    assert codes[0, :5].tolist() == [1, -1, 1, 0, 0]
    # Rounding the scale to fp16 before choosing codes would round this to 1.
    assert codes[1, 1] == 0
    assert codes[2].count_nonzero() == 0
    assert scale.dtype == torch.float16
    assert scale.flatten().tolist() == [2, 1, 0]


def test_pq2_reference_bytes():
    w = torch.zeros(2, 256)
    w[0, 0] = 1
    w[0, 129] = 1
    packed = _pack(w)
    # H[0] is positive, H[1] alternates + and -. The zero code is 01.
    assert packed.shape == (2, 68)
    assert packed[0].tobytes() == (b"\xa8\x2d" + b"\xaa" * 32 + b"\xa8\x2d" + b"\x22" * 32)
    assert packed[1].tobytes() == (b"\0\0" + b"\x55" * 32) * 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_pq2_forward_ste_and_teacher(dtype):
    torch.manual_seed(431)
    w = torch.randn(256, 3, dtype = dtype).T.requires_grad_()
    h = _matrix()
    folded = w.detach().float().reshape(-1, 128) @ h
    scale = folded.abs().amax(-1, keepdim = True)
    expected = (folded / scale).round() * scale.half()
    fq = PQ2WeightFakeQuantizer()
    y = fq(w)
    torch.testing.assert_close(y, (expected @ h).view_as(w).to(dtype), rtol = 1e-5, atol = 1e-6)
    dy = torch.randn_like(y)
    y.backward(dy)
    assert torch.equal(w.grad, dy)
    fq.enabled = False
    assert fq(w) is w
    fq.enabled = True
    with pytest.raises(ValueError, match = "128"):
        fq(torch.zeros(2, 64))


def test_pq2_does_not_quantize_the_tied_head_or_partial_rows():
    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type = "llama")
    model.embed_tokens = torch.nn.Embedding(32, 128)
    model.lm_head = torch.nn.Linear(128, 32, bias = False)
    model.lm_head.weight = model.embed_tokens.weight
    model.self_attn = torch.nn.Module()
    model.self_attn.q_proj = torch.nn.Linear(128, 128)
    model.self_attn.o_proj = torch.nn.Linear(144, 128)
    weight = model.self_attn.q_proj.weight
    model.is_loaded_in_4bit = True
    with pytest.raises(ValueError, match = "floating point"):
        _prepare_model_for_qat(model, "pq2")
    model.is_loaded_in_4bit = False
    _prepare_model_for_qat(model, "pq2")
    assert model.self_attn.q_proj.weight is weight
    assert type(model.self_attn.o_proj) is torch.nn.Linear
    assert type(model.lm_head) is torch.nn.Linear
    assert model.lm_head.weight is model.embed_tokens.weight
    with pytest.raises(ValueError, match = "export_pq2_gguf"):
        _unsloth_save_torchao_with_attached_config(model, None, None)
    assert isinstance(model.self_attn.q_proj.weight_fake_quantizer, PQ2WeightFakeQuantizer)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_pq2_gguf_roundtrip(tmp_path, dtype):
    gguf = pytest.importorskip("gguf")
    if not hasattr(gguf.GGMLQuantizationType, "PQ2_0"):
        pytest.skip("Needs PrismML-Eng/llama.cpp gguf-py")
    src, dst = tmp_path / "float.gguf", tmp_path / "pq2.gguf"
    torch.manual_seed(89)
    w = torch.randn(16, 256, dtype = dtype).float()
    name = "blk.0.ffn_down.weight"
    writer = gguf.GGUFWriter(src, "qwen3")
    writer.add_token_list(["a", "b"])
    if dtype == torch.bfloat16:
        raw = w.bfloat16().view(torch.uint8).numpy()
        writer.add_tensor(name, raw, raw_dtype = gguf.GGMLQuantizationType.BF16)
    else:
        writer.add_tensor(name, w.to(dtype).numpy())
    writer.add_tensor("output.weight", w.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    before = src.read_bytes()
    export_pq2_gguf(src, dst)
    assert src.read_bytes() == before
    with pytest.raises(FileExistsError):
        export_pq2_gguf(src, src)
    reader = gguf.GGUFReader(dst)
    assert reader.fields["tokenizer.ggml.tokens"].contents() == ["a", "b"]
    assert reader.fields["prism.hadamard.weight_names"].contents() == [name]
    assert reader.fields["prism.hadamard.block_size"].contents() == 128
    projection, head = reader.tensors
    assert projection.tensor_type == gguf.GGMLQuantizationType.PQ2_0
    assert projection.shape.tolist() == [256, 16]
    assert head.data.tobytes() == w.numpy().tobytes()
    blocks = torch.from_numpy(projection.data.copy()).view(-1, 34)
    scale = blocks[:, :2].view(torch.float16)
    codes = ((blocks[:, 2:, None] >> torch.arange(0, 8, 2)) & 3).reshape(-1, 128) - 1
    decoded = ((codes * scale).float() @ _matrix()).view_as(w)
    torch.testing.assert_close(decoded, PQ2WeightFakeQuantizer()(w), rtol = 1e-5, atol = 2e-6)
    with pytest.raises(ValueError, match = "Hadamard"):
        export_pq2_gguf(dst, tmp_path / "again.gguf")


def test_pq2_compiles_and_does_not_join_blocks_across_chunks():
    torch.manual_seed(9)
    w = torch.randn(8193, 128)
    w[-1] = 0
    fq = PQ2WeightFakeQuantizer()
    compiled = torch.compile(fq, backend = "eager", fullgraph = True)
    y = compiled(w)
    assert torch.equal(y, torch.cat((fq(w[:1024]), fq(w[1024:]))))
    assert y[-1].count_nonzero() == 0
    with pytest.raises(ValueError, match = "scale"):
        _pack(torch.full((1, 128), 1e5))
