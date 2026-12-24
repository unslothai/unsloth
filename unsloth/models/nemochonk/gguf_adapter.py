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

"""PEFT LoRA adapter of the native NemoChonk -> a GGUF adapter our llama.cpp loads next to the model's GGUF."""

import json
import os
import re

import torch

from .configuration import NemoChonkConfig

__all__ = ["adapter_to_gguf", "gguf_tensor_name", "updates_first"]

# Our module -> GGUF tensor of the block. Linear attention and full attention share q / k / v / o.
_GGUF_NAMES = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "self_attn.output_gate": "attn_gate",
    "self_attn.decay_proj": "ssm_alpha",
    "self_attn.beta_proj": "ssm_beta",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "mlp.shared_experts.up_proj": "ffn_up_shexp",
    "mlp.shared_experts.down_proj": "ffn_down_shexp",
    "mlp.latent_down_proj": "ffn_latent_down",
    "mlp.latent_up_proj": "ffn_latent_up",
}


def updates_first(rows, config):
    """Row order of the k, v and beta projections in the GGUF: all heads of one Householder update before the next.
    Entry i is our row of GGUF row i."""
    heads, updates = config.linear_num_heads, config.linear_num_householder
    return torch.arange(rows, device = "cpu").view(heads, updates, -1).transpose(0, 1).reshape(-1)


def gguf_tensor_name(module):
    match = re.fullmatch(r"(?:.*\.)?layers\.(\d+)\.(.+)", module)
    if module.rsplit(".", 1)[-1] == "lm_head":
        return "output.weight", None, None
    if match is None or match[2] not in _GGUF_NAMES:
        raise ValueError(f"Unsloth: a LoRA on {module!r} has no place in the NemoChonk GGUF.")
    return (
        f"blk.{match[1]}.{_GGUF_NAMES[match[2]]}.weight",
        int(match[1]),
        match[2].rsplit(".", 1)[-1],
    )


def _expert_loras(model, scale):
    """{GGUF tensor: ([E, r, in], [E, out, r])} of the LoRAs on the expert stacks of a live PEFT model."""
    from unsloth_zoo.temporary_patches.moe_utils import _extract_lora_from_wrapper

    found = {}
    for name, module in model.named_modules():
        parameter = getattr(module, "parameter_name", None)
        if parameter not in ("gate_up_proj", "down_proj") or not hasattr(module, "lora_A"):
            continue
        extracted = _extract_lora_from_wrapper(module)
        block = re.search(r"\.layers\.(\d+)\.mlp\.experts(\.|$)", name)
        if extracted is None or block is None:
            raise ValueError(
                f"Unsloth: could not read the expert LoRA {name!r} for the GGUF adapter."
            )
        first, second, scaling = extracted[0], extracted[1], extracted[2]
        kind = "up" if parameter == "gate_up_proj" else "down"
        found[f"blk.{block[1]}.ffn_{kind}_exps.weight"] = (
            first.detach().float().cpu().transpose(1, 2),
            second.detach().float().cpu().transpose(1, 2) * (float(scaling) / scale),
        )
    return found


def adapter_to_gguf(
    adapter_dir,
    output_file,
    config = None,
    model = None,
    outtype = "f32",
):
    """Write the saved adapter (adapter_config.json + adapter_model.safetensors) as a GGUF adapter. LoRAs on the expert
    stacks are read from the live `model`: PEFT's file does not say which stack a nested one belongs to."""
    import numpy as np
    import gguf
    from safetensors.torch import load_file

    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding = "utf-8") as f:
        adapter = json.load(f)
    refused = [
        name
        for name in (
            "use_dora",
            "alpha_pattern",
            "rank_pattern",
            "modules_to_save",
            "fan_in_fan_out",
        )
        if adapter.get(name)
    ]
    if refused or adapter.get("bias", "none") != "none" or adapter.get("peft_type") != "LORA":
        raise ValueError(
            f"Unsloth: this adapter cannot be written as a GGUF LoRA ({refused or 'type / bias'})."
        )
    if adapter.get("target_parameters") and model is None:
        raise ValueError(
            "Unsloth: a LoRA on the experts is exported from the live model: pass model."
        )
    if config is None:
        config = NemoChonkConfig.from_pretrained(adapter_dir)
    pairs = {}
    for name, tensor in load_file(os.path.join(adapter_dir, "adapter_model.safetensors")).items():
        if name.endswith(".base_layer.weight"):
            continue  # PEFT's frozen copy of a targeted output head
        if ".mlp.experts." in name and model is not None:
            continue
        match = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", name)
        if match is None:
            raise ValueError(f"Unsloth: unexpected tensor {name!r} in the adapter.")
        pairs.setdefault(match[1], {})[match[2]] = tensor.float()
    alpha = float(adapter["lora_alpha"])
    if adapter.get("use_rslora"):
        alpha *= adapter["r"] ** 0.5  # llama.cpp scales by alpha / r
    writer = gguf.GGUFWriter(str(output_file), "nemochonk")
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", alpha)

    def add(name, a, b):
        for part, tensor in (("lora_a", a), ("lora_b", b)):
            array = tensor.contiguous().numpy()
            writer.add_tensor(f"{name}.{part}", array.astype(np.float16) if half else array)

    half = outtype in ("f16", "auto")
    if outtype not in ("f16", "auto", "f32"):
        raise ValueError(
            f"Unsloth: a NemoChonk GGUF adapter is written as f16 or f32, not {outtype!r}."
        )
    for module in sorted(pairs):
        a, b = pairs[module]["A"], pairs[module]["B"]
        name, block, leaf = gguf_tensor_name(module)
        if leaf in ("k_proj", "v_proj", "beta_proj") and config.blocks[block][0] == "M":
            b = b[updates_first(b.shape[0], config)]
        add(name, a, b)
    if model is not None:
        for name, (a, b) in sorted(_expert_loras(model, alpha / adapter["r"]).items()):
            add(name, a, b)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return output_file
