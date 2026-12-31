# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""On a card Unsloth Zoo writes Qwen3-MoE anew and holds its load balancing loss in torch.compile."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = """
import functools, sys
import torch

def compile_that_fails_when_called(function = None, **options):  # as a build for the CPU does next to a card
    if function is None:
        return functools.partial(compile_that_fails_when_called, **options)
    @functools.wraps(function)
    def compiled(*args, **kwargs):
        raise RuntimeError("compiled " + function.__name__)
    return compiled

torch.compile = compile_that_fails_when_called
import unsloth
import transformers
from unsloth import context_parallel as cp
from unsloth.models import pp_native as ppn
from unsloth_zoo.compiler import unsloth_compile_transformers
from unsloth_zoo.temporary_patches import utils

utils.UNSLOTH_COMPILE_DISABLE = False  # the CPU backend turns it off
unsloth_compile_transformers("qwen3_moe", disable = False)
sizes = dict(hidden_size = 32, intermediate_size = 32, moe_intermediate_size = 16, num_hidden_layers = 2, vocab_size = 64)
heads = dict(num_attention_heads = 2, num_key_value_heads = 2, head_dim = 16, num_experts = 4, num_experts_per_tok = 2)
model = transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeForCausalLM(transformers.Qwen3MoeConfig(**sizes, **heads))
used = sys.modules[type(model).__module__].load_balancing_loss_func
try:
    used((torch.zeros(6, 4),), 4, 2, None)
    print("NOT COMPILED")
except RuntimeError as error:
    print("ZOO", error)
print("PIPELINE", ppn._moe_aux_plan(ppn._find_parts(model)) is not None)
print("CONTEXT", cp._cp_router_aux_target(model) is not None)
"""


def test_the_check_of_the_router_loss_starts_no_compiler(tmp_path):
    pytest.importorskip("transformers.models.qwen3_moe")
    path = os.pathsep.join(filter(None, (ROOT, os.environ.get("PYTHONPATH"))))
    env = dict(
        os.environ,
        PYTHONPATH = path,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_IS_PRESENT = "1",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_COMPILE_DISABLE = "0",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
    )
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        env = env,
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    said = [x for x in done.stdout.splitlines() if x.startswith(("ZOO", "NOT", "PIPE", "CONT"))]
    assert said == [
        "ZOO compiled load_balancing_loss_func",
        "PIPELINE True",
        "CONTEXT True",
    ], (said, done.stderr[-3000:])
