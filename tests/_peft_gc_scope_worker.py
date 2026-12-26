# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""get_peft_model on tiny models, CPU: prints as JSON what each garbage collection had to look at."""

import gc
import hashlib
import inspect
import json
import os
import sys
import tempfile
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _zoo_aggressive_cuda_spoof  # noqa: E402

_zoo_aggressive_cuda_spoof.apply()

import unsloth  # noqa: E402,F401
import torch  # noqa: E402
import transformers  # noqa: E402
from unsloth import FastLanguageModel, FastModel, FastVisionModel  # noqa: E402
from unsloth.models import _gc_load_scope as scope  # noqa: E402
from unsloth.models import llama  # noqa: E402
from unsloth_zoo import compiler, lora_init_seed  # noqa: E402

llama.get_current_device = lambda *args, **kwargs: "cpu"  # the spoof claims a card
SWITCH = "UNSLOTH_GC_FREEZE_LOAD"
os.environ.pop(SWITCH, None)
os.environ.pop("UNSLOTH_GC_FREEZE", None)

TEXT = dict(
    vocab_size = 64, hidden_size = 32, intermediate_size = 32, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, max_position_embeddings = 64, pad_token_id = 0,
)  # fmt: skip


def save(kind):
    if kind == "llama":
        model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**TEXT))
    elif kind == "qwen3":
        model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(head_dim = 8, **TEXT))
    else:
        rope = {"type": "mrope", "rope_type": "default", "mrope_section": [1, 1, 2]}
        vision = dict(
            depth = 1, embed_dim = 16, hidden_size = 32, num_heads = 2, patch_size = 4, temporal_patch_size = 2,
            spatial_merge_size = 2,
        )  # fmt: skip
        model = transformers.Qwen2VLForConditionalGeneration(
            transformers.Qwen2VLConfig(
                text_config = dict(TEXT, rope_scaling = rope),
                vision_config = vision,
                image_token_id = 60,
                video_token_id = 61,
                vision_start_token_id = 62,
                vision_end_token_id = 63,
            )  # fmt: skip
        )
    folder = tempfile.mkdtemp()
    model.save_pretrained(folder)
    from tokenizers import Tokenizer, models

    words = Tokenizer(models.WordLevel({"<unk>": 0, "<eos>": 1}, unk_token = "<unk>"))
    transformers.PreTrainedTokenizerFast(
        tokenizer_object = words, unk_token = "<unk>", eos_token = "<eos>", pad_token = "<eos>"
    ).save_pretrained(folder)
    return folder


looked_at_all = []  # one entry per gc.collect(): was the heap from before the call in it?
real_collect = gc.collect


def collect(*args):
    looked_at_all.append(not scope._heap_frozen())
    return real_collect(*args)


gc.collect = collect


def added(
    cls,
    model,
    switch = None,
    in_use = False,
    **kwargs,
):
    """The model with adapters, and how many collections went over the whole heap."""
    lora_init_seed.reset_default_lora_seed_counter()
    scope._accelerator_memory_in_use = lambda: in_use
    if switch is not None:
        os.environ[SWITCH] = switch
    looked_at_all.clear()
    try:
        model = cls.get_peft_model(model, r = kwargs.pop("r", 4), **kwargs)
        return model, sum(looked_at_all), len(looked_at_all)
    finally:
        os.environ.pop(SWITCH, None)


def weights(model):
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        if "lora_" in name:
            digest.update(name.encode() + param.detach().float().numpy().tobytes())
    return digest.hexdigest()


def error_of(function):
    try:
        function()
    except Exception as error:
        return type(error).__name__
    return None


class Cycle:
    def __init__(self):
        self.me, self.tensor = self, torch.zeros(4)


def case(cls, folder):
    out = {}

    def load():
        return cls.from_pretrained(
            folder, max_seq_length = 32, dtype = torch.float32, load_in_4bit = False, device_map = "cpu"
        )[0]

    for seed in (None, 3407):
        for switch in (None, "0"):
            model, whole, total = added(cls, load(), switch = switch, random_state = seed)
            out[f"seed={seed} switch={switch}"] = dict(
                whole = whole, total = total, weights = weights(model), frozen = scope._heap_frozen()
            )

    # A second call on the same model: the text class keeps the adapters, the other one refuses.
    before = weights(model)
    looked_at_all.clear()
    out["second call"] = dict(
        error = error_of(lambda: added(cls, model, in_use = True, random_state = 3407)),
        total = len(looked_at_all),
        same = weights(model) == before,
        frozen = scope._heap_frozen(),
    )

    model = load()
    # The cycle is in an old generation, so only a collection of the whole heap finds it.
    held = Cycle()
    alive = weakref.ref(held.tensor)
    real_collect()
    del held
    model, whole, _ = added(cls, model, in_use = True)
    out["memory in use"] = dict(whole = whole, freed = alive() is None, frozen = scope._heap_frozen())

    refs = [weakref.ref(param) for param in model.parameters()]
    del model
    real_collect()
    real_collect()
    out["deleted"] = sum(ref() is not None for ref in refs)

    model = load()
    out["error"] = dict(error = error_of(lambda: added(cls, model, r = 0)), frozen = scope._heap_frozen())
    with scope.unsloth_gc_load_scope():
        model, _, _ = added(cls, model)
        inside = scope._heap_frozen()
    out["nested"] = dict(inside = inside, after = scope._heap_frozen())

    model = load()
    gc.freeze()
    model, _, _ = added(cls, model)
    out["frozen by the user"] = scope._heap_frozen()
    gc.unfreeze()

    model = load()
    model._unsloth_full_finetuning = True
    same, _, total = added(cls, model, in_use = True)
    out["full finetuning"] = dict(same = same is model, total = total)

    model = load()
    out["keyword"] = type(cls.get_peft_model(model = model, r = 4)).__name__
    return out


print(
    "RESULT "
    + json.dumps(
        {
            "FastLanguageModel": case(FastLanguageModel, save("llama")),
            "FastModel": case(FastModel, save("qwen3")),
            "FastVisionModel": case(FastVisionModel, save("vision")),
            "signature": [
                list(inspect.signature(c.get_peft_model).parameters)[:3]
                for c in (llama.FastLlamaModel, FastLanguageModel, llama.FastBaseModel)
            ],
            "walker": getattr(compiler._install_lora_forward_variant, "_unsloth_gc_thawed", False),
        }
    ),
    flush = True,
)
