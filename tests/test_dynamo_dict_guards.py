# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A compiled layer that reads its own `__dict__` runs the branch that is true now, not the one of an earlier call."""

import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

_FILE = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_dynamo_dict_guards.py")

# Its own process: the patch stays in Dynamo for good.
_CHILD = r"""
import importlib.util, json, sys
import torch

spec = importlib.util.spec_from_file_location("_dynamo_dict_guards", sys.argv[1])
guards = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guards)

READS = {
    "get": lambda o: o.__dict__.get("mark") is not None,
    "vars_get": lambda o: vars(o).get("mark") is not None,
    "in": lambda o: "mark" in o.__dict__,
}


class Plain:
    pass


class Module(torch.nn.Module):
    pass


def layer_for(state, read):
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.state = state

        def forward(self, x):
            return x * 3 if read(self.state) else x * 2

    return Layer()


def run(state, read, changes):
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm

    torch._dynamo.reset()
    layer = torch.compile(layer_for(state, read), backend = backend)
    values = [float(layer(torch.ones(1)))]
    for change in changes:
        change(state)
        values.append(float(layer(torch.ones(1))))
    return values, len(graphs)


def add(state):
    state.mark = 1


def drop(state):
    del state.mark


def keep(state):
    pass


result = {"before": {}, "after": {}, "installed": None}
for phase in ("before", "after"):
    if phase == "after":
        result["installed"] = [guards.install(), guards.install()]
    for kind in (Plain, Module):
        for name, read in READS.items():
            result[phase][f"{kind.__name__}.{name}"] = run(kind(), read, (keep, add, keep, drop))


class Sets(torch.nn.Module):
    # The traced code creates the entry itself: the second call sees it, later calls add nothing.
    def forward(self, x):
        found = self.__dict__.get("mark")
        if found is None:
            self.mark = 7
            return x * 2 if self.__dict__.get("mark") == 7 else x * 5
        return x * 3


graphs = []


def backend(gm, inputs):
    graphs.append(gm)
    return gm


torch._dynamo.reset()
layer = torch.compile(Sets(), backend = backend)
result["sets"] = [[float(layer(torch.ones(1))) for _ in range(4)], len(graphs)]
print("RESULT " + json.dumps(result))
"""


def _run(code = _CHILD, **env):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", **env}
    env = {k: v for k, v in env.items() if v != "" or k == "CUDA_VISIBLE_DEVICES"}
    out = subprocess.run(
        [sys.executable, "-c", code, _FILE], capture_output = True, text = True, env = env
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, out.stdout[-2000:] + out.stderr[-4000:]
    return json.loads(lines[-1][len("RESULT ") :])


def test_own_dict_reads_are_guarded():
    found = _run()
    assert found["installed"] == [True, True]
    for name, (values, graphs) in found["after"].items():
        assert values == [2.0, 2.0, 3.0, 3.0, 2.0], name
        # One graph per answer, reused when the answer comes back.
        assert graphs == 2, name
    assert found["sets"] == [[2.0, 3.0, 3.0, 3.0], 2]


def test_the_switch_leaves_dynamo_alone():
    found = _run(UNSLOTH_COMPILE_DICT_GUARDS = "0")
    assert found["installed"] == [False, False]
    assert found["after"] == found["before"]


_BLOCKS = r"""
import json
import torch
import unsloth
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama import modeling_llama
from unsloth.models import _block_compile as bc

stock = modeling_llama.LlamaMLP.forward


def forward(self, x):
    out = stock(self, x)
    return out * 3 if self.__dict__.get("mark") else out


modeling_llama.LlamaMLP.forward = forward
torch.manual_seed(0)
model = LlamaForCausalLM(
    LlamaConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
        num_attention_heads = 2, num_key_value_heads = 2, attn_implementation = "sdpa",
    )
).float().train()
ids = torch.randint(1, 64, (2, 9))


def gradient(mark):
    for layer in model.model.layers:
        layer.mlp.__dict__.pop("mark", None)
        if mark:
            layer.mlp.mark = True
    model.zero_grad(set_to_none = True)
    model(input_ids = ids, labels = ids, use_cache = False).loss.backward()
    return model.model.layers[0].mlp.up_proj.weight.grad.clone()


order = (False, True, True, False)
plain = [gradient(mark) for mark in order]
real, graphs = torch.compile, []


def backend(gm, inputs):
    graphs.append(gm)
    return gm


def compile(fn, **kwargs):
    kept = {k: v for k, v in kwargs.items() if k in ("isolate_recompiles", "recompile_limit")}
    return real(fn, backend = backend, **kept)


torch.compile = compile
torch.cuda.is_available = lambda: True
model._unsloth_forced_float32 = False
bc._forced_float32 = lambda *args: False  # a machine without bf16 keeps float32 blocks uncompiled
wrapped = bc.patch_block_compile(model)
torch.cuda.is_available = lambda: False
found = [gradient(mark) for mark in order]
errors = [float((a - b).norm() / b.norm()) for a, b in zip(found, plain)]
print("RESULT " + json.dumps([bc._torch_supported(), wrapped, errors, len(graphs)]))
"""


def test_block_compiled_layers_follow_their_own_dict():
    pytest.importorskip("unsloth_zoo")
    from unsloth_zoo.temporary_patches import moe_utils

    if not hasattr(moe_utils, "prepare_moe_lora_records"):
        pytest.skip("this unsloth_zoo makes its expert LoRA records inside the trace: no guards")
    env = dict(
        UNSLOTH_ALLOW_CPU = "1",
        UNSLOTH_FORCE_FLOAT32 = "0",
        UNSLOTH_BLOCK_COMPILE = "",
        UNSLOTH_COMPILE_DISABLE = "",
    )
    supported, wrapped, errors, graphs = _run(_BLOCKS, **env)
    if not supported:
        pytest.skip("this torch is not block compiled")
    assert wrapped == ["LlamaDecoderLayer"] and graphs == 2
    assert max(errors) < 1e-4, errors


@pytest.mark.parametrize("fails", [False, True])
def test_guards_need_the_prepared_records(monkeypatch, fails):
    pytest.importorskip("unsloth_zoo")
    from unsloth.models import _block_compile, _dynamo_dict_guards
    from unsloth_zoo.temporary_patches import moe_utils

    def prepare(model):
        if fails:
            raise RuntimeError("no records")

    monkeypatch.setattr(moe_utils, "prepare_moe_lora_records", prepare, raising = False)
    monkeypatch.setattr(_dynamo_dict_guards, "install", lambda: True)
    assert _block_compile._guard_own_dict_reads(torch.nn.Module()) is not fails
