# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

JOINED_TENSORS = ("attn_qkv_gate", "ssm_beta_alpha", "hc_attn_down_inject", "hc_ffn_down_inject")

PROJECTOR_NAME = r"vision|visual|image|audio|multi_modal_projector|mm_projector"
DECODER_NAME = r"language_model|text_model"

# Muse Glimmer reads `ndim`; converters merge JOINED_TENSORS since 2026-12-28; Mistral 3's wrapper writes the base.
LORA_CONVERTER_RUNNER = (
    f"JOINED, PROJECTOR, DECODER = {JOINED_TENSORS!r}, {PROJECTOR_NAME!r}, {DECODER_NAME!r}\n"
    + """
import json, os, re, sys
path = sys.argv[1]
TOWERS, left_out, empty, wrote, original = set(), set(), set(), set(), {}
try:
    with open(os.environ["UNSLOTH_LORA_GGUF_TOWERS"], encoding = "utf-8") as f:
        TOWERS.update(json.load(f))
except (KeyError, OSError, ValueError):
    pass
bare = lambda name: name.removeprefix("base_model.model.").removesuffix(".weight")
in_tower = lambda name: name in TOWERS or bool(re.search(PROJECTOR, name) and not re.search(DECODER, name))
def say_what_is_left_out(trained, left):
    if not trained or not left:
        return
    towers = all(in_tower(name) for name in left)
    way_out = "export the merged model as GGUF or merged_16bit, or save the adapter as safetensors."
    if len(left) == len(trained):
        what = "trained only the vision / audio layers" if towers else f"trained only layers that the file cannot hold ({min(left)})"
        sys.exit(
            f"RuntimeError: This LoRA {what}, and llama.cpp applies a LoRA GGUF to the text model only, so the file would "
            f"be empty. Instead, {way_out}"
        )
    what = "vision / audio layers and are" if towers else f"layers that llama.cpp cannot apply a LoRA to (such as {min(left)}) and are"
    print(
        f"Unsloth: Warning: {len(left)} of the {len(trained)} trained layers are {what} NOT in this LoRA GGUF, because "
        f"llama.cpp applies a LoRA to the text model only. For all of your training, {way_out}", flush = True,
    )
def layers_in_the_adapter(adapter):
    try:
        with open(os.path.join(adapter, "adapter_model.safetensors"), "rb") as f:
            names = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    except (OSError, ValueError, MemoryError):
        return set()
    return {bare(n.split(".lora_")[0]) for n in names if ".lora_" in n}
def recorded(cls):  # the converter's own class, noting which layers of the adapter it writes
    global can_ask
    can_ask = hasattr(cls, "filter_tensors") and hasattr(cls, "modify_tensors")
    if not can_ask:
        return cls
    class Recorded(cls):
        model_arch = cls.model_arch
        @classmethod
        def filter_tensors(cls, item):
            name = bare(item[0])
            # Some versions name a tower in a way that the text converter does not skip but stops at.
            kept = None if in_tower(name) else super().filter_tensors(item)
            if kept is None:
                left_out.add(name)
            else:
                original[kept[0]] = name
            return kept
        def modify_tensors(self, data, name, bid):
            layer = original.get(name, bare(name))
            for tensor in super().modify_tensors(data, name, bid):
                wrote.add(layer)
                yield tensor
            if layer not in wrote:
                empty.add(layer)
    Recorded.__name__, Recorded.__qualname__ = cls.__name__, cls.__qualname__
    return Recorded
def check_what_was_written():
    if not can_ask:
        return say_what_is_left_out(names, towers)
    # An untrained layer (lora_B still zero) is no loss.
    trained = {
        bare(re.split(r"\\.lora_(?:embedding_)?B", name)[0]) for name, tensor in globals().get("lora_model", {}).items()
        if re.search(r"\\.lora_(?:embedding_)?B", name) and bool((tensor != 0).any())
    }
    # Experts are written together, under the name of the last one: a block that wrote something holds its other layers.
    block = lambda name: (re.match(r".*?\\.\\d+\\.[^.]+", name) or re.match(".*", name))[0]
    blocks = {block(name) for name in wrote}
    say_what_is_left_out(trained, trained & (left_out | {name for name in empty if block(name) not in blocks}))
def lora_class(cls, hparams):
    if "impl" not in getattr(cls, "__annotations__", {}):
        return recorded(cls)
    kind = (hparams.get("text_config") or hparams).get("model_type")
    inner = getattr(cls, "Mistral4Model" if kind == "mistral4" else "Ministral3Model", None)
    if inner is None:
        sys.exit(f"RuntimeError: this llama.cpp cannot convert a LoRA of {cls.__name__}: it would write the base model.")
    return recorded(inner)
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
can_ask = False  # set by `recorded`; a converter that cannot be asked what it wrote is judged by the names
parent, arch = "class LoraModel(model_class)", "model_arch = model_class.model_arch"
if parent in source and arch in source and "hparams = " in source:
    source = source.replace(parent, "class LoraModel(lora_class(model_class, hparams))", 1)
    source = source.replace(arch, "model_arch = lora_class(model_class, hparams).model_arch", 1)
names = layers_in_the_adapter(sys.argv[1]) if len(sys.argv) > 1 else set()
towers = {name for name in names if in_tower(name)}
if towers == names:
    say_what_is_left_out(names, towers)
exec(compile(source, path, "exec"))
check_what_was_written()
"""
)
