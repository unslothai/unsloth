# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""How Unsloth and Studio run llama.cpp's convert_lora_to_gguf.py: python -c LORA_CONVERTER_RUNNER SCRIPT ARGS."""

# Tensors that hold two of the model's projections, one below the other.
JOINED_TENSORS = ("attn_qkv_gate", "ssm_beta_alpha", "hc_attn_down_inject", "hc_ffn_down_inject")

# Runs the script with the `ndim` its LoRA tensors lack (the Muse Glimmer mapping reads it). Converters since
# 2026-12-28 also join the LoRAs of two projections, and stop when only one has a LoRA. Without the joined names in
# gguf's table they write both apart, as before; Unsloth joins them itself where the base GGUF does.
LORA_CONVERTER_RUNNER = (
    f"JOINED = {JOINED_TENSORS!r}\n"
    + """
import os, re, sys
path = sys.argv[1]
sys.argv, sys.path[0], __file__ = sys.argv[1:], os.path.dirname(path), path
with open(path, encoding = "utf-8") as f:
    source = f.read()
method = "    def dim(self) -> int:\\n"
if "def ndim(self)" not in source:
    ndim = "    @property\\n    def ndim(self) -> int:\\n        return len(self.shape)\\n\\n"
    source = source.replace(method, ndim + method, 1)
def keep_loras_apart(gguf):
    for tensors in gguf.MODEL_TENSORS.values():
        tensors[:] = [t for t in tensors if gguf.TENSOR_NAMES.get(t, "").rpartition(".")[2] not in JOINED]
source = re.sub(r"(?m)^import gguf$", "import gguf; keep_loras_apart(gguf)", source, count = 1)
exec(compile(source, path, "exec"))
"""
)
