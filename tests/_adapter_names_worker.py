# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Runs in its own process, on the CPU: pre_patch(), which replaces the forwards, is process wide."""

import importlib
import json
import os

import peft
import unsloth  # noqa: F401
import torch
import transformers
from peft import LoraConfig, get_peft_model
from unsloth.kernels import fast_lora

TINY = dict(
    vocab_size = 64, hidden_size = 32, intermediate_size = 48, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, max_position_embeddings = 128, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2,
)  # fmt: skip
FAMILIES = {
    "Llama": ("llama", {}),
    "Mistral": ("mistral", dict(sliding_window = None)),
    "Qwen2": ("qwen2", {}),
    "Qwen3": ("qwen3", dict(head_dim = 8)),
    "Gemma": ("gemma", dict(head_dim = 8)),
    "Granite": ("granite", {}),
}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
IDS = torch.arange(3, 10).repeat(4, 1)
NAMES = ["__base__", "default", "second", "__base__"]


def build(family):
    torch.manual_seed(0)
    config = getattr(transformers, family + "Config")(**TINY, **FAMILIES[family][1])
    model = getattr(transformers, family + "ForCausalLM")(config).float()
    model = get_peft_model(model, LoraConfig(r = 4, target_modules = TARGETS, task_type = "CAUSAL_LM"))
    model.add_adapter("second", LoraConfig(r = 3, target_modules = TARGETS, task_type = "CAUSAL_LM"))
    for name, weight in model.named_parameters():
        if "lora_" in name:
            torch.nn.init.normal_(weight, std = 0.3)
    model.set_adapter("default")
    return model.eval()


def scores(model, **kwargs):
    with torch.no_grad():
        return model(input_ids = IDS, **kwargs).logits.float()


def error_of(call, **kwargs):
    try:
        call(**kwargs)
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return "none"


def hooks_left(model):
    return sum(len(m._forward_pre_hooks) for m in model.modules())


calls = []
fused = fast_lora._apply


def counted(function, *args):
    calls.append(function.__name__)
    return fused(function, *args)


def asked(*args, **kwargs):
    calls.append("asked")
    return fast_lora.apply_lora_qkv(*args, **kwargs)


fast_lora._apply = counted
out = {}
# Transformers' own forwards first: pre_patch() replaces them, and PeftModelForCausalLM's for all families.
stock = {}
for family in FAMILIES:
    model = build(family)
    stock[family] = scores(model, adapter_names = NAMES), scores(model)
for family, (module, _) in FAMILIES.items():
    patcher = getattr(importlib.import_module(f"unsloth.models.{module}"), f"Fast{family}Model")
    patcher.pre_patch()
    model = build(family)
    inner = model.base_model.model
    for m in model.modules():
        m._unsloth_fast_path = True
        if type(m).__name__.endswith("RMSNorm") and not hasattr(m, "variance_epsilon"):
            m.variance_epsilon = m.eps
    for layer in inner.model.layers:
        layer.self_attn.__dict__["rotary_emb"] = inner.model.rotary_emb
        layer.self_attn.apply_qkv = asked
        layer.self_attn.apply_o = fast_lora.apply_lora_o
    model.max_seq_length = inner.max_seq_length = inner.model.max_seq_length = 128
    mixed, plain = stock[family]
    calls.clear()
    got = scores(model, adapter_names = NAMES)
    in_mixed = list(calls)
    calls.clear()
    plain_scores = scores(model)
    in_plain = list(calls)
    out[family] = dict(
        forward = type(model).forward.__name__,
        in_mixed = in_mixed,
        in_plain = in_plain,
        apart = (mixed - plain)[[0, 2, 3]].abs().amax((1, 2)).tolist(),
        mixed = (got - mixed).abs().max().item(),
        plain = (plain_scores - plain).abs().max().item(),
        wrong_name = error_of(lambda **k: scores(model, **k), adapter_names = ["nope"] * 4),
        wrong_count = error_of(lambda **k: scores(model, **k), adapter_names = ["default"] * 2),
        hooks_left = hooks_left(model),
        plain_after = (scores(model) - plain).abs().max().item(),
    )

# generate() runs inside the same scope: an error there must not leave PEFT's hooks on the layers.
inner = model.base_model.model


def failing(*args, **kwargs):
    from unsloth.models import _decode_graphs
    from unsloth_zoo.temporary_patches.utils import eager_decode_active

    out["during_generate"] = dict(
        hooks = hooks_left(model),
        graphs = _decode_graphs.enabled(),
        compiled_steps = not eager_decode_active(),
    )
    raise RuntimeError("no memory")


inner.generate = failing
_ENV = "UNSLOTH_DECODE_CUDA_GRAPHS"
os.environ[_ENV] = "1"
out["generate_error"] = error_of(model.generate, input_ids = IDS, adapter_names = NAMES)
out["hooks_after_generate"] = hooks_left(model)

from unsloth.models import _decode_graphs  # noqa: E402

# On a GPU, unsloth_zoo's LoRA forwards run without PEFT's own check of the number of names.
PeftLinear = peft.tuners.lora.Linear
peft_forward, PeftLinear.forward = PeftLinear.forward, lambda self, x, **kwargs: self.base_layer(x)
out["count_without_peft_check"] = error_of(
    lambda **k: scores(model, **k), adapter_names = ["default"] * 2
)
PeftLinear.forward = peft_forward

modules = list(model.modules())
with model._enable_peft_forward_hooks(adapter_names = NAMES):
    out["recordable_mixed"] = _decode_graphs._adapter_state(modules) is not None
out["recordable_plain"] = _decode_graphs._adapter_state(modules) is not None

# Dropping finished rows would leave more names than rows.
from unsloth.models._decode_row_compaction import call_refusal  # noqa: E402

out["drops_rows_mixed"] = call_refusal(inner, dict(adapter_names = NAMES)) is None
out["drops_rows_plain"] = call_refusal(inner, {}) is None
print("RESULT " + json.dumps(out))
