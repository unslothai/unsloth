# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A LoRA on every Mamba projection trains on the CPU backend and answers like the merged model."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import copy, json, sys
import torch
import unsloth
from unsloth import FastLanguageModel

model, tok = FastLanguageModel.from_pretrained(sys.argv[1], max_seq_length = 64,
                                               dtype = torch.float32, load_in_4bit = False)
model = FastLanguageModel.get_peft_model(model, r = 4, random_state = 0,
                                         target_modules = ["in_proj", "x_proj", "dt_proj"])
ids = torch.randint(0, 100, (2, 16), generator = torch.Generator().manual_seed(1))
model.train()
model(input_ids = ids, labels = ids).loss.backward()
gpu_only = sorted(m for m in sys.modules if m.startswith(("unsloth.models", "unsloth.kernels")))
idle, moved = [], 0
with torch.no_grad():
    for name, p in model.named_parameters():
        if "lora_B" in name:
            if p.grad is None or not p.grad.abs().sum() > 0:
                idle.append(name)
            else:
                p -= 10.0 * p.grad
                moved += 1
    model.eval()
    got = model(input_ids = ids).logits
    want = copy.deepcopy(model).merge_and_unload()(input_ids = ids).logits
print("PROBE " + json.dumps({"device_type": unsloth.DEVICE_TYPE, "idle": idle, "moved": moved,
                             "apart": (got - want).abs().max().item(), "gpu_only": gpu_only}))
"""


def _checkpoint(arch, path):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    import torch

    torch.manual_seed(0)
    config = getattr(transformers, f"{arch}Config")(
        vocab_size = 128, hidden_size = 32, state_size = 4, num_hidden_layers = 2
    )
    getattr(transformers, f"{arch}ForCausalLM")(config).save_pretrained(path)
    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t0")
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object = tok, unk_token = "t0", pad_token = "t1", eos_token = "t2"
    ).save_pretrained(path)


@pytest.mark.skipif(
    importlib.util.find_spec("unsloth_zoo") is None, reason = "needs unsloth_zoo's CPU backend"
)
@pytest.mark.parametrize("arch", ["Mamba", "FalconMamba"])
def test_every_mamba_projection_trains_on_the_cpu_backend(tmp_path, arch):
    _checkpoint(arch, tmp_path)
    hidden = ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    env = {k: v for k, v in os.environ.items() if k not in hidden}
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_GPU_PATH": "1"})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
    )
    line = next((line for line in run.stdout.splitlines() if line.startswith("PROBE ")), None)
    assert line, run.stdout[-2000:] + run.stderr[-4000:]
    result = json.loads(line[6:])
    if result["device_type"] != "cpu":
        pytest.skip(f"this host does not select the CPU backend ({result['device_type']})")
    assert result["idle"] == [] and result["moved"] == 6
    assert result["apart"] < 1e-5
    assert result["gpu_only"] == []
