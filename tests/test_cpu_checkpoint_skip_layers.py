# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""get_peft_model(checkpoint_skip_layers = K) on a CPU-only host. The GPU route keeps K evenly spaced decoder layers
out of gradient checkpointing; the CPU route used to hand the option to LoraConfig, which raised TypeError."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys
import unsloth
from unsloth import FastLanguageModel
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

def model():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 4,
                      num_attention_heads = 2, num_key_value_heads = 1, head_dim = 8, max_position_embeddings = 64)
    return Qwen3ForCausalLM(cfg)

def layers(m):
    return [x for x in m.modules() if type(x).__name__ == "Qwen3DecoderLayer"]

def run(m):
    m.train()
    # What the trainer and for_training do: every flag rewritten to True.
    for x in m.modules():
        if hasattr(x, "gradient_checkpointing"):
            x.gradient_checkpointing = True
    calls = [0] * len(layers(m))
    for i, layer in enumerate(layers(m)):
        f = layer.__dict__.get("_gradient_checkpointing_func")
        if f is not None:
            def w(*a, _f = f, _i = i, **k):
                calls[_i] += 1
                return _f(*a, **k)
            layer._gradient_checkpointing_func = w
    ids = torch.randint(0, 64, (2, 8))
    m(input_ids = ids, labels = ids).loss.backward()
    grads = sum(p.grad is not None for n, p in m.named_parameters() if "lora_" in n)
    # lora_B starts at zero, so only the B factors get a nonzero gradient on the first step.
    moved = sum(p.grad is not None and bool(p.grad.abs().sum() > 0) for n, p in m.named_parameters() if "lora_B" in n)
    return {"calls": calls, "lora_grads": grads, "lora_B_nonzero": moved}

out = {"device_type": unsloth.DEVICE_TYPE}
import os
for keep in json.loads(os.environ.get("PROBE_KEEPS", '[0, 2, "max"]')):
    m = model()
    try:
        m = FastLanguageModel.get_peft_model(m, r = 4, target_modules = ["q_proj", "v_proj"],
                                             use_gradient_checkpointing = True, checkpoint_skip_layers = keep)
        out[str(keep)] = run(m)
    except Exception as e:
        out[str(keep)] = repr(e)[:300]
print("PROBE " + json.dumps(out))
"""


def _zoo_has_cpu_backend():
    import importlib.util
    spec = importlib.util.find_spec("unsloth_zoo")
    return bool(spec and spec.submodule_search_locations) and any(
        (Path(p) / "cpu" / "loader.py").is_file() for p in spec.submodule_search_locations
    )


def _run_probe(extra_env = None):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    for name in ("xpu", "npu"):
        try:
            if getattr(torch, name).is_available():
                pytest.skip(
                    reason = f"{name} host: hiding CUDA leaves that accelerator selected, not the CPU route"
                )
        except Exception:
            pass
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "UNSLOTH_ALLOW_CPU",
            "UNSLOTH_FORCE_CPU",
            "UNSLOTH_DISABLE_CPU_FALLBACK",
            "UNSLOTH_GC_KEEP_LAYERS",
        )
    }
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_GPU_PATH": "1"})
    env.update(extra_env or {})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _PROBE], capture_output = True, text = True, env = env, timeout = 1200
    )
    probe = next(
        (json.loads(x[6:]) for x in out.stdout.splitlines() if x.startswith("PROBE ")), None
    )
    if probe is None and "ROCm" in out.stderr:
        pytest.skip(
            reason = "ROCm runtime host without a ROCm torch stops at its install hint before the CPU route"
        )
    assert probe is not None, out.stderr[-3000:]
    assert probe["device_type"] == "cpu"
    return probe


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
def test_checkpoint_skip_layers_on_the_cpu_route():
    probe = _run_probe()
    # Each value is {"calls": checkpoint replays per decoder layer, "lora_grads": LoRA tensors with a gradient}.
    expected = {"0": [1, 1, 1, 1], "2": [1, 0, 1, 0], "max": [0, 0, 0, 0]}
    for keep, calls in expected.items():
        got = probe[keep]
        assert isinstance(got, dict), f"checkpoint_skip_layers = {keep}: {got}"
        assert (
            got["calls"] == calls
        ), f"checkpoint_skip_layers = {keep}: replays {got['calls']}, expected {calls}"
        # 4 layers x (q_proj, v_proj) x (A, B)
        assert (
            got["lora_grads"] == 16
        ), f"checkpoint_skip_layers = {keep}: {got['lora_grads']} of 16 LoRA grads"
        assert (
            got["lora_B_nonzero"] == 8
        ), f"checkpoint_skip_layers = {keep}: {got['lora_B_nonzero']} of 8 lora_B grads"


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
@pytest.mark.parametrize(
    "value, keep, calls",
    [
        (
            "2",
            0,
            [1, 0, 1, 0],
        ),  # no argument: the env var applies, as skip_checkpointing does on GPU
        ("max", 0, [0, 0, 0, 0]),
        ("0", 0, [1, 1, 1, 1]),
        ("auto", 0, [1, 1, 1, 1]),  # CPU "auto" keeps the CPU trainer's RAM choice
        ("x", 0, [1, 1, 1, 1]),  # invalid: warned and ignored
        ("max", 2, [1, 0, 1, 0]),  # an explicit argument wins over the env var
    ],
)
def test_gc_keep_layers_env_on_the_cpu_route(value, keep, calls):
    probe = _run_probe({"UNSLOTH_GC_KEEP_LAYERS": value, "PROBE_KEEPS": json.dumps([keep])})
    got = probe[str(keep)]
    assert isinstance(
        got, dict
    ), f"UNSLOTH_GC_KEEP_LAYERS = {value}, checkpoint_skip_layers = {keep}: {got}"
    assert got["calls"] == calls, (
        f"UNSLOTH_GC_KEEP_LAYERS = {value}, checkpoint_skip_layers = {keep}: replays {got['calls']}, "
        f"expected {calls}"
    )
    assert (
        got["lora_B_nonzero"] == 8
    ), f"UNSLOTH_GC_KEEP_LAYERS = {value}: {got['lora_B_nonzero']} of 8 lora_B grads"
