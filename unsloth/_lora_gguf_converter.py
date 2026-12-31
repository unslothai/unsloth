# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

JOINED_TENSORS = ("attn_qkv_gate", "ssm_beta_alpha", "hc_attn_down_inject", "hc_ffn_down_inject")

PROJECTOR_NAME = r"vision|visual|image|audio|multi_modal_projector|mm_projector"
DECODER_NAME = r"language_model|text_model"

# Adds `ndim` (Muse Glimmer reads it); unlists the joined tensors converters merge since 2026-12-28; names the vision and
# audio layers llama.cpp leaves out; converts Mistral 3 with the class that does the work, its wrapper writes the base.
LORA_CONVERTER_RUNNER = (
    f"JOINED, PROJECTOR, DECODER = {JOINED_TENSORS!r}, {PROJECTOR_NAME!r}, {DECODER_NAME!r}\n"
    + """
import json, os, re, sys
path = sys.argv[1]
def say_what_is_left_out(adapter):
    file = os.path.join(adapter, "adapter_model.safetensors")
    try:
        with open(file, "rb") as f:
            names = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    except (OSError, ValueError, MemoryError):
        return
    names = {n.split(".lora_")[0] for n in names if ".lora_" in n}
    left = [n for n in names if re.search(PROJECTOR, n) and not re.search(DECODER, n)]
    if not left:
        return
    if len(left) == len(names):
        sys.exit(
            "RuntimeError: This LoRA trained only the vision / audio layers, and llama.cpp applies a LoRA GGUF to the text "
            "model only, so the file would be empty. Export the merged model as GGUF or merged_16bit instead, or save the "
            "adapter as safetensors."
        )
    print(
        f"Unsloth: Warning: {len(left)} of the {len(names)} trained layers are vision / audio layers and are NOT in this "
        "LoRA GGUF, because llama.cpp applies a LoRA to the text model only. For all of your training, export the merged "
        "model as GGUF or merged_16bit, or save the adapter as safetensors.", flush = True,
    )
def lora_class(cls, hparams):
    if "impl" not in getattr(cls, "__annotations__", {}):
        return cls
    kind = (hparams.get("text_config") or hparams).get("model_type")
    inner = getattr(cls, "Mistral4Model" if kind == "mistral4" else "Ministral3Model", None)
    if inner is None:
        sys.exit(f"RuntimeError: this llama.cpp cannot convert a LoRA of {cls.__name__}: it would write the base model.")
    return inner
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
parent, arch = "class LoraModel(model_class)", "model_arch = model_class.model_arch"
if parent in source and arch in source and "hparams = " in source:
    source = source.replace(parent, "class LoraModel(lora_class(model_class, hparams))", 1)
    source = source.replace(arch, "model_arch = lora_class(model_class, hparams).model_arch", 1)
if len(sys.argv) > 1:
    say_what_is_left_out(sys.argv[1])
exec(compile(source, path, "exec"))
"""
)
