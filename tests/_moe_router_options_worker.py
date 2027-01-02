# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path[:0] = [
    str(Path(__file__).resolve().parent / name) for name in ("version_compat", "_shared")
]
from real_accelerator import has_real_cuda

has_real_cuda()  # keeps the answer from before the spoof
import test_trl_fake_train_cpu as fake

fake._fake_cpu_gpu(pytest.MonkeyPatch())

import unsloth
import torch

torch.compile = fake._eager_compile
MODELS = dict(
    qwen3_moe = "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
    qwen3_5_moe = "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
    glm4_moe = "trl-internal-testing/tiny-Glm4MoeForCausalLM",
)


def load(name, **options):
    return unsloth.FastLanguageModel.from_pretrained(
        MODELS[name],
        load_in_4bit = False,
        max_seq_length = 512,
        device_map = {"": "cpu"},
        dtype = torch.bfloat16,
        use_gradient_checkpointing = False,
        **options,
    )[0]


def applied(name, coef):
    model = load(name, output_router_logits = True, router_aux_loss_coef = coef)
    config = model.config.get_text_config()
    ids = torch.arange(5, 17)[None]
    with torch.no_grad():
        on = model(input_ids = ids, labels = ids)
        off = model(input_ids = ids, labels = ids, output_router_logits = False)
    return dict(
        logits = config.output_router_logits,
        config = config.router_aux_loss_coef,
        model = getattr(model, "router_aux_loss_coef", coef),
        loss = float(on.loss - off.loss),
        aux = float(on.aux_loss),
    )


def refused():
    try:
        load("glm4_moe", router_aux_loss_coef = 0.02)
    except TypeError as error:
        return str(error)


result = {"unsloth": unsloth.__file__}
for name in ("qwen3_moe", "qwen3_5_moe"):
    if importlib.util.find_spec(f"transformers.models.{name}") is None:
        continue
    for coef in (0.02, 0):
        try:
            result[f"{name}-{coef}"] = applied(name, coef)
        except TypeError as error:
            result[f"{name}-{coef}"] = str(error)
        except RuntimeError as error:
            no_card = ("Triton Error", "Cannot access accelerator device")
            if not any(text in str(error) for text in no_card) or has_real_cuda():
                raise
            result[f"{name}-{coef}"] = "no card: this transformers runs the model's Triton kernel"
result["refused"] = refused()
print("RESULT " + json.dumps(result), flush = True)
