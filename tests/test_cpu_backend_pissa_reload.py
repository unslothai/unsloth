# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend: a saved PiSSA adapter reloads as the same model, as on the GPU route."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys
import torch
mode, init, model_dir, out = sys.argv[1:5]
import unsloth
from unsloth import FastLanguageModel
torch.manual_seed(1 if mode == "save" else 2)  # a reload is a new process with its own random state
model, _ = FastLanguageModel.from_pretrained(model_dir if mode == "save" else out, max_seq_length = 64,
                                             dtype = torch.float32, load_in_4bit = False)
if mode == "save":
    model = FastLanguageModel.get_peft_model(model, r = 4, init_lora_weights = init,
                                             target_modules = ["q_proj", "v_proj", "gate_proj"])
    noise = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_" in n:  # stands in for training
                p.add_(0.02 * torch.randn(p.shape, generator = noise))
    model.save_pretrained(out)
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(model_dir).save_pretrained(out)
ids = torch.arange(1, 17).unsqueeze(0)
model.eval()
with torch.no_grad():
    logits = model(input_ids = ids, use_cache = False).logits.reshape(-1).tolist()
print("PROBE " + json.dumps({"device_type": unsloth.DEVICE_TYPE, "logits": logits,
                             "marker": os.path.isfile(os.path.join(out, "unsloth_lora_init.json")),
                             "gpu_only": sorted(m for m in sys.modules if m.startswith(("unsloth.models", "unsloth.kernels")))}))
"""


def _tiny_checkpoint(path):
    pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    import torch
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    # Wider than the sketch (r = 4), so the randomized SVD depends on its random draw.
    config = Qwen3Config(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        head_dim = 16,
        max_position_embeddings = 64,
    )
    Qwen3ForCausalLM(config).save_pretrained(path)
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t0")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tokenizer, unk_token = "t0", pad_token = "t1", eos_token = "t2"
    ).save_pretrained(path)
    return path


def _run(mode, init, model_dir, out):
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "UNSLOTH_ALLOW_CPU",
            "UNSLOTH_FORCE_CPU",
            "UNSLOTH_DISABLE_CPU_FALLBACK",
            "UNSLOTH_FAST_LORA_INIT",
        )
    }
    # UNSLOTH_FORCE_GPU_PATH keeps an Apple Silicon host off the MLX backend.
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_GPU_PATH": "1", "HF_HUB_OFFLINE": "1"})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, mode, init, model_dir, out],
        capture_output = True,
        text = True,
        env = env,
        timeout = 1200,
    )
    for line in result.stdout.splitlines():
        if line.startswith("PROBE "):
            return json.loads(line[6:])
    pytest.fail(result.stdout[-2000:] + result.stderr[-4000:])


def _zoo_has_cpu_backend():
    import importlib.util

    spec = importlib.util.find_spec("unsloth_zoo")
    locations = (
        list(spec.submodule_search_locations) if spec and spec.submodule_search_locations else []
    )
    return any((Path(p) / "cpu" / "loader.py").is_file() for p in locations)


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
@pytest.mark.parametrize("init", ["pissa", "pissa_niter_4"])
def test_cpu_backend_pissa_adapter_reloads_as_the_same_model(tmp_path, init):
    model_dir = _tiny_checkpoint(str(tmp_path / "base"))
    saved = _run("save", init, model_dir, str(tmp_path / "adapter"))
    if saved["device_type"] != "cpu":
        pytest.skip(f"this host does not select the CPU backend ({saved['device_type']})")
    reloaded = _run("load", init, model_dir, str(tmp_path / "adapter"))
    assert reloaded["logits"] == pytest.approx(saved["logits"], abs = 1e-4)
    # The marker tells the GPU loaders to rebuild with the same algorithm.
    assert saved["marker"]
    assert saved["gpu_only"] == [] and reloaded["gpu_only"] == []
