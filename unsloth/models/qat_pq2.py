# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Prism PQ2_0 QAT for dense Llama and Qwen3 decoder projections.

Use qat_scheme="pq2" with a floating point base and, for LoRA, qat_lora_mode="merged".
The regular qat_distill path disables these quantizers for the frozen teacher.
For example, starting from a 16-bit model::

    from pathlib import Path
    from unsloth import FastLanguageModel
    from unsloth.models.qat_pq2 import export_pq2_gguf

    model = FastLanguageModel.get_peft_model(
        model, r = 16, qat_scheme = "pq2", qat_distill = 0.5, qat_lora_mode = "merged",
    )
    # Train normally, then save merged, unquantized weights.
    model.save_pretrained_gguf("merged", tokenizer, quantization_method = "f32")
    export_pq2_gguf(next(Path("merged").glob("*.gguf")), "student.gguf")

Use PrismML-Eng/llama.cpp's gguf-py for the last step and its runtime for
inference. The head, embeddings and incomplete rows stay in full precision.
A 4-bit QLoRA base cannot serve as the original teacher.
"""

import re

import torch
from torchao.quantization.qat.fake_quantizer import FakeQuantizerBase
from torchao.quantization.qat.linear import FakeQuantizedLinear

_BLOCK = 128
_BYTES = 2 + _BLOCK // 4
_CHUNK = 8192  # At most one million elements per transform.
_PROJECTIONS = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def _hadamard(blocks):
    # Normalized Sylvester transform along the last dimension, identity signs.
    # Butterfly adds stay float32 even inside an autocast region.
    x = blocks.float()
    stride = 1
    while stride < _BLOCK:
        a, b = x.reshape(-1, 2, stride).unbind(1)
        x = torch.stack((a + b, a - b), dim = 1)
        stride *= 2
    return x.reshape(-1, _BLOCK) * (_BLOCK**-0.5)


def _pq2_codes(blocks):
    # PrismML-Eng/llama.cpp ggml/src/ggml-quants.c, quantize_row_pq2_0_ref.
    # roundf breaks half ties away from zero, unlike torch.round. The reciprocal
    # uses the unrounded scale, but dequantization reads the stored fp16 scale.
    scale = blocks.abs().amax(dim = 1, keepdim = True)
    normalized = blocks * torch.where(scale > 0, scale.reciprocal(), 0.0)
    codes = (normalized >= 0.5).float() - (normalized <= -0.5).float()
    return codes, scale.half()


class _PQ2STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight):
        # Prism runs Q(W H) against H x. Undo H on the weight so the normal
        # Linear, the LoRA residual path and the teacher can all use x unchanged.
        out = torch.empty_like(weight, memory_format = torch.contiguous_format)
        src, dst = weight.reshape(-1, _BLOCK), out.view(-1, _BLOCK)
        for start in range(0, len(src), _CHUNK):
            chunk = slice(start, start + _CHUNK)
            codes, scale = _pq2_codes(_hadamard(src[chunk]))
            dst[chunk] = _hadamard(codes * scale)
        return out

    @staticmethod
    def backward(ctx, grad):
        # STE through Q, H H = I. No saved activations.
        return grad


class PQ2WeightFakeQuantizer(FakeQuantizerBase):
    config = None

    def __init__(self):
        super().__init__()
        self.enabled = True

    def forward(self, weight):
        if not self.enabled:
            return weight
        if weight.shape[-1] % _BLOCK:
            raise ValueError("PQ2 requires complete 128-element blocks within each row")
        return _PQ2STE.apply(weight)


def prepare_pq2(model):
    from ._utils import _is_plain_qat_linear, _peft_merged_module_name

    if getattr(getattr(model, "config", None), "model_type", None) not in ("llama", "qwen3"):
        raise ValueError("Unsloth: PQ2 supports dense Llama and Qwen3 models.")
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        raise ValueError("Unsloth: PQ2 needs a floating point base. Pass load_in_4bit=False.")

    targets = []
    for name, module in model.named_modules():
        if not _is_plain_qat_linear(module):
            continue
        merged = _peft_merged_module_name(name)
        if not merged or ".".join(merged.split(".")[-2:]) not in _PROJECTIONS:
            continue
        if module.in_features % _BLOCK:
            continue
        if module.weight.is_meta or not module.weight.is_floating_point():
            raise ValueError(f"Unsloth: PQ2 needs a materialized floating point weight at {name}.")
        targets.append((name, module))
    if not targets:
        raise ValueError(
            "Unsloth: PQ2 found no decoder projections with input width divisible by 128."
        )
    for name, module in targets:
        linear = FakeQuantizedLinear.from_linear(module)
        linear.weight_fake_quantizer = PQ2WeightFakeQuantizer()
        model.set_submodule(name, linear.train(module.training))


def _pack(weight):
    # Four codes per byte, least significant pair first. Reserve only the
    # packed result plus one chunk of scratch space for wide MLP weights.
    rows, width = weight.shape
    if width % _BLOCK:
        raise ValueError("PQ2 requires complete 128-element blocks within each row")
    blocks = weight.reshape(-1, _BLOCK)
    packed = torch.empty((len(blocks), _BYTES), dtype = torch.uint8)
    for start in range(0, len(blocks), _CHUNK):
        dst = packed[start : start + _CHUNK]
        codes, scale = _pq2_codes(_hadamard(blocks[start : start + _CHUNK]))
        if not torch.isfinite(scale).all():
            raise ValueError("PQ2 scale is not representable in fp16")
        dst[:, :2] = scale.contiguous().view(torch.uint8)
        a, b, c, d = (codes + 1).byte().reshape(len(dst), -1, 4).unbind(-1)
        dst[:, 2:] = a | (b << 2) | (c << 4) | (d << 6)
    return packed.view(rows, -1).numpy()


def export_pq2_gguf(input_path, output_path):
    """Pack a single unquantized GGUF, preserving the vocabulary, head and non-projection tensors.

    Use the same floating point dtype as the merged master weights when saving
    the input GGUF (or f32). An intermediate low-bit conversion changes the grid.
    """
    import sys
    import tempfile
    from contextlib import closing
    from pathlib import Path

    import gguf
    import numpy as np

    if not hasattr(gguf.GGMLQuantizationType, "PQ2_0") or not hasattr(
        gguf.GGUFWriter, "add_prism_hadamard_version"
    ):
        raise ImportError("Install gguf-py from PrismML-Eng/llama.cpp for PQ2_0 support.")
    out = Path(output_path)
    if out.exists():
        raise FileExistsError(out)
    # Copy-on-write exposes a writable view to torch without copying the entire
    # projection or permitting writes to the source file.
    reader = gguf.GGUFReader(input_path, mode = "c")
    if sys.byteorder != "little" or reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("PQ2 export requires little endian weights and host")
    if any(key.startswith(("split.", "prism.hadamard.")) for key in reader.fields):
        raise ValueError("PQ2 needs a single GGUF without an existing Hadamard transform")
    general = gguf.Keys.General
    arch = reader.fields[general.ARCHITECTURE].contents()
    if arch not in ("llama", "qwen3"):
        raise ValueError("PQ2 supports dense Llama and Qwen3 models")
    qtype = gguf.GGMLQuantizationType
    folded = []
    for tensor in reader.tensors:
        if tensor.tensor_type not in (qtype.F32, qtype.F16, qtype.BF16):
            raise ValueError(
                f"PQ2 needs unquantized input, got {tensor.tensor_type.name} at {tensor.name}"
            )
        match = re.fullmatch(r"blk\.\d+\.(\w+)\.weight", tensor.name)
        if match and match[1] in _PROJECTIONS.values() and tensor.shape[0] % _BLOCK == 0:
            folded.append(tensor.name)
    if not folded:
        raise ValueError("PQ2 found no eligible decoder projections")
    with tempfile.TemporaryDirectory(dir = out.parent) as tmp:
        path = Path(tmp) / "model.gguf"
        with closing(gguf.GGUFWriter(path, arch)) as writer:
            for key, field in reader.fields.items():
                if key.startswith("GGUF.") or key in (
                    general.ARCHITECTURE,
                    general.FILE_TYPE,
                    general.QUANTIZATION_VERSION,
                    general.ALIGNMENT,
                ):
                    continue
                writer.add_key_value(
                    key, field.contents(), field.types[0], sub_type = field.types[-1]
                )
            writer.add_custom_alignment(int(reader.alignment))
            writer.add_file_type(gguf.LlamaFileType.MOSTLY_PQ2_0)
            writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
            writer.add_prism_hadamard_version(1)
            writer.add_prism_hadamard_block_size(_BLOCK)
            writer.add_prism_hadamard_axis("input-last-dimension")
            writer.add_prism_hadamard_transform("normalized-sylvester-walsh-hadamard")
            writer.add_prism_hadamard_sign_mode("identity")
            writer.add_prism_hadamard_weight_names(folded)
            for tensor in reader.tensors:
                if tensor.name in folded:
                    width, rows = map(int, tensor.shape)
                    size = width // _BLOCK * _BYTES
                    writer.add_tensor_info(
                        tensor.name, (rows, size), np.uint8, rows * size, qtype.PQ2_0
                    )
                else:
                    writer.add_tensor_info(
                        tensor.name,
                        tensor.data.shape,
                        tensor.data.dtype,
                        tensor.n_bytes,
                        tensor.tensor_type,
                    )
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            for tensor in reader.tensors:
                if tensor.name in folded:
                    weight = torch.from_numpy(tensor.data)
                    if tensor.tensor_type == qtype.BF16:
                        weight = weight.view(torch.bfloat16)
                    writer.write_tensor_data(_pack(weight))
                    del weight
                else:
                    writer.write_tensor_data(tensor.data)
        path.replace(out)
