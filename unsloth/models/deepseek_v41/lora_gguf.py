# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""DeepSeek-V4.1 LoRA -> llama.cpp LoRA GGUF, written directly.

llama.cpp's converter cannot do it: its DeepSeek-V4.1 class copies the packed fp4 experts out of the checkpoint, and
an adapter has none. A LoRA GGUF is one (A, B) pair per base tensor under that tensor's own name, so no converter is
needed."""

import json
import os
import re

import torch

__all__ = [
    "is_deepseek_v41_config",
    "refuse_merged_deepseek_v41_gguf",
    "write_deepseek_v41_lora_gguf",
]

# Module path inside a decoder layer -> base GGUF tensor (inverse of gguf_packed_archs._deepseek41).
_LAYER_TENSORS = {
    "self_attn.q_a_proj": "attn_q_a",
    "self_attn.q_b_proj": "attn_q_b",
    "self_attn.kv_proj": "attn_kv",
    "self_attn.o_a_proj": "attn_output_a",
    "self_attn.o_b_proj": "attn_output_b",
    "self_attn.compressor.kv_proj": "attn_compressor_kv",
    "self_attn.compressor.gate_proj": "attn_compressor_gate",
    "self_attn.indexer.k_proj": "indexer.attn_k",
    "self_attn.indexer.q_b_proj": "indexer.attn_q_b",
    "self_attn.indexer.weights_proj": "indexer.proj",
    "mlp.shared_experts.gate_proj": "ffn_gate_shexp",
    "mlp.shared_experts.up_proj": "ffn_up_shexp",
    "mlp.shared_experts.down_proj": "ffn_down_shexp",
    "engram.wkv": "engram_kv",
}
_KEY = re.compile(r"^(?:base_model\.model\.)?(?:model\.)?(.+)\.(lora_A|lora_B)\.weight$")
_LAYER = re.compile(r"^layers\.(\d+)\.(.+)$")


def is_deepseek_v41_config(config):
    text = getattr(config, "text_config", None) or config
    return str(getattr(text, "model_type", "")).startswith("deepseek_v41")


def refuse_merged_deepseek_v41_gguf(model):
    """Raise before a merged GGUF export writes the 16-bit merge (about 1.5 TB) that llama.cpp's converter cannot
    read: it takes the routed experts from the released fp4 files only. A model without an adapter passes."""
    if not getattr(model, "peft_config", None) or not is_deepseek_v41_config(
        getattr(model, "config", None)
    ):
        return
    raise NotImplementedError(
        "Unsloth: a merged DeepSeek-V4.1 model cannot be exported to GGUF, since llama.cpp's converter reads the "
        "routed experts only from the released FP4 files. Export the LoRA instead: "
        '`model.save_pretrained_gguf(directory, tokenizer, save_method = "lora")`, then run llama.cpp on the '
        "DeepSeek-V4.1 GGUF with `--lora <file>`."
    )


def _pairs(name, A, B, groups):
    """(GGUF tensor, A [(E,) r, in], B [(E,) out, r]) of one saved LoRA pair; [] for an unknown module."""
    if name == "lm_head":
        return [("output", A, B)]
    layer = _LAYER.match(name)
    if layer is None:
        return []
    prefix, module = f"blk.{layer.group(1)}.", layer.group(2)
    if module == "mlp.experts.gate_up_proj":  # [E, 2 * ffn, r]: gate rows first
        gate, up = B.chunk(2, dim = 1)
        return [(prefix + "ffn_gate_exps", A, gate), (prefix + "ffn_up_exps", A, up)]
    if module == "mlp.experts.down_proj":
        return [(prefix + "ffn_down_exps", A, B)]
    if (
        module == "self_attn.o_a_proj"
    ):  # llama.cpp holds this weight as `groups` blocks: A is shared, B split by rows
        return [
            (
                prefix + "attn_output_a",
                A.unsqueeze(0).expand(groups, -1, -1),
                B.reshape(groups, -1, B.shape[-1]),
            )
        ]
    tensor = _LAYER_TENSORS.get(module)
    return [] if tensor is None else [(prefix + tensor, A, B)]


def _encode(gguf, tensor, outtype):
    """(numpy data, raw dtype) for GGUFWriter. q8_0 needs rows of a multiple of 32; other tensors stay f16."""
    Q = gguf.GGMLQuantizationType
    tensor = tensor.detach().contiguous()
    if outtype == "f32":
        return tensor.float().numpy(), Q.F32
    if outtype == "bf16":
        return tensor.to(torch.bfloat16).view(torch.uint8).numpy(), Q.BF16
    if outtype == "q8_0" and tensor.shape[-1] % 32 == 0:
        return gguf.quants.quantize(tensor.float().numpy(), Q.Q8_0), Q.Q8_0
    return tensor.to(torch.float16).numpy(), Q.F16


def write_deepseek_v41_lora_gguf(
    adapter_dir,
    config,
    out_path,
    outtype = "f16",
    name = None,
):
    """Write the adapter in `adapter_dir` to `out_path` and return its number of (A, B) pairs. Every lora_B must run
    at `lora_alpha / r` and expert factors be stacked per expert (save.py's converter input does both)."""
    import gguf
    from safetensors import safe_open

    text = getattr(config, "text_config", None) or config
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding = "utf-8") as f:
        alpha = json.load(f).get("lora_alpha")
    outtype = "f16" if outtype == "auto" else outtype
    if outtype == "q8_0":
        import gguf.quants  # noqa: F401
    path = os.path.join(adapter_dir, "adapter_model.safetensors")
    with safe_open(path, "pt", device = "cpu") as f:
        names, unknown = {}, []
        for key in f.keys():
            match = _KEY.match(key)
            if match is None:
                unknown.append(key)
            else:
                names.setdefault(match.group(1), {})[match.group(2)] = key
        plan = []
        for module, pair in names.items():
            if len(pair) != 2:
                unknown += list(pair.values())
                continue
            # No data is read here: a meta pair gives the names and shapes.
            shapes = [
                torch.empty(f.get_slice(pair[k]).get_shape(), device = "meta")
                for k in ("lora_A", "lora_B")
            ]
            targets = _pairs(module, *shapes, text.o_groups)
            if targets:
                plan.append((module, pair, [t for t, _, _ in targets]))
            else:
                unknown += list(pair.values())
        if unknown:
            raise NotImplementedError(
                f"Unsloth: a DeepSeek-V4.1 LoRA GGUF cannot hold {len(unknown)} tensors of this adapter, e.g. "
                f"{sorted(unknown)[:3]}. Train LoRA on the attention, shared expert, routed expert and engram "
                "projections only, or keep the adapter in its safetensors form."
            )
        writer = gguf.GGUFWriter(os.fspath(out_path), "deepseek41", use_temp_file = False)
        writer.add_type("adapter")
        writer.add_string("adapter.type", "lora")
        writer.add_float32("adapter.lora.alpha", float(alpha or 0.0))
        if name:
            writer.add_name(name)
        writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        count = 0
        for module, pair, _ in plan:
            A, B = (f.get_tensor(pair[k]) for k in ("lora_A", "lora_B"))
            for tensor, a, b in _pairs(module, A, B, text.o_groups):
                for suffix, value in (("lora_a", a), ("lora_b", b)):
                    data, dtype = _encode(gguf, value, outtype)
                    writer.add_tensor(f"{tensor}.weight.{suffix}", data, raw_dtype = dtype)
                count += 1
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    return count
