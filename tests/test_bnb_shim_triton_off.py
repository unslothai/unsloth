# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Triton turned off by _triton_off.py: the stand-in still loads, trains and saves 4-bit and 8-bit models on plain
PyTorch, with its 8-bit optimizers."""

import json
import os
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_triton_off import IMPORT, ROOT

TRAIN = """
import bitsandbytes as bnb, peft
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, LlamaConfig, LlamaForCausalLM
torch.manual_seed(0)
config = LlamaConfig(vocab_size = 64, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                     num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64)
LlamaForCausalLM(config).save_pretrained("tiny")
ids = torch.randint(0, 64, (4, 24))
from importlib import import_module
result = {"off": _triton_off.IS_OFF, "shim": bnb.__unsloth_shim__}
configs = {
    "16bit": None,
    "4bit": BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_use_double_quant = True,
                               bnb_4bit_compute_dtype = torch.float32),
    "8bit": BitsAndBytesConfig(load_in_8bit = True),
}
for name, quantization in configs.items():
    def load(path):
        return AutoModelForCausalLM.from_pretrained(path, quantization_config = quantization, dtype = torch.float32,
                                                    device_map = {"": "cpu"})
    model = load("tiny")
    kind = type(model.model.layers[0].self_attn.q_proj).__name__
    with torch.no_grad():
        logits = model(ids).logits
    model.save_pretrained(name)
    again = AutoModelForCausalLM.from_pretrained(name, dtype = torch.float32, device_map = {"": "cpu"})
    with torch.no_grad():
        same = bool(torch.equal(again(ids).logits, logits))
    out = {"kind": kind, "reload": same}
    for optimizer in ("AdamW8bit", "PagedAdamW8bit", "Lion8bit", "AdEMAMix8bit"):
        torch.manual_seed(1)
        lora = peft.get_peft_model(load("tiny"), peft.LoraConfig(r = 8, target_modules = ["q_proj", "v_proj", "down_proj"]))
        opt = getattr(bnb.optim, optimizer)([p for p in lora.parameters() if p.requires_grad], lr = 1e-2)
        losses = []
        for _ in range(8):
            loss = lora(ids, labels = ids).loss
            loss.backward(); opt.step(); opt.zero_grad(); losses.append(float(loss))
        out[optimizer] = losses
    result[name] = out
kernels = import_module("bitsandbytes._quantize")
result["kernels"] = kernels.triton_quantize_available("cuda")
print("T " + json.dumps(result))
"""


@pytest.mark.skipif(sys.platform != "linux", reason = "CC is only read on Linux")
def test_4bit_and_8bit_train_with_triton_off(tmp_path):
    pytest.importorskip("triton")
    pytest.importorskip("peft")
    from unsloth import _triton_off as off

    env = {k: v for k, v in os.environ.items() if k not in off._SWITCHES}
    env.update(CC = "/bin/false", TRITON_CACHE_DIR = str(tmp_path / "cache"), TRITON_INTERPRET = "0")
    env.update(UNSLOTH_ALLOW_CPU = "1", CUDA_VISIBLE_DEVICES = "", PYTHONPATH = ROOT)
    env.update(UNSLOTH_BNB_SHIM = "1", UNSLOTH_BNB_SHIM_INT8 = "1")
    p = subprocess.run(
        [
            sys.executable,
            "-c",
            IMPORT % {"works": False, "refused": "", "installed": False} + TRAIN,
        ],
        env = env,
        capture_output = True,
        text = True,
        cwd = tmp_path,
        timeout = 900,
    )
    line = [x for x in p.stdout.splitlines() if x.startswith("T ")]
    assert line, p.stdout[-1000:] + p.stderr[-3000:]
    result = json.loads(line[0][2:])
    assert result["off"] and result["shim"] and not result["kernels"]
    kinds = {"16bit": "Linear", "4bit": "Linear4bit", "8bit": "Linear8bitLt"}
    for name, kind in kinds.items():
        assert result[name]["kind"] == kind and result[name]["reload"]
        for optimizer in ("AdamW8bit", "PagedAdamW8bit", "Lion8bit", "AdEMAMix8bit"):
            losses = result[name][optimizer]
            assert losses[-1] < losses[0] - 0.05, (name, optimizer, losses)
            # The quantized base starts within a few percent of the 16-bit one.
            assert abs(losses[0] - result["16bit"][optimizer][0]) < 0.05 * losses[0]


def test_the_fused_lora_kernels_leave_llm_int8_layers_alone():
    # A checkpoint saved in 8-bit takes the fast model classes, whose kernels read `weight` as the weight itself.
    from unsloth.kernels.utils import _has_packed_qweight
    from unsloth.models.llama import _has_packed_base

    class Linear8bitLt(torch.nn.Linear):
        pass

    class LoRA(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base_layer = base

    for layer, answer in ((Linear8bitLt(8, 8), True), (torch.nn.Linear(8, 8), False)):
        assert _has_packed_base(LoRA(layer)) is answer and _has_packed_base(layer) is answer
        assert _has_packed_qweight(LoRA(layer)) is answer
