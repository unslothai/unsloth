# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_LOADS = r"""
import json, sys
import unsloth
from unsloth import FastLanguageModel
found = {"device": unsloth.DEVICE_TYPE}
for folder in sys.argv[1:]:
    try:
        model, _ = FastLanguageModel.from_pretrained(folder, max_seq_length = 64, load_in_4bit = False)
        found[folder] = float(sum(p.abs().sum() for n, p in model.named_parameters() if "lora_B" in n))
    except Exception as error:
        found[folder] = f"{type(error).__name__}: {error}"
print("FOUND " + json.dumps(found))
"""


def _models(root):
    pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    tokenizers = pytest.importorskip("tokenizers")
    from safetensors.torch import load_file, save_file
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = Qwen3ForCausalLM(config)
    words = {word: index for index, word in enumerate(["<unk>", "<eos>", "<pad>", "a", "b"])}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token = "<unk>"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = tokenizer, unk_token = "<unk>", eos_token = "<eos>", pad_token = "<pad>"
    )
    for name in ("base", "mlx"):
        model.save_pretrained(root / name)
        tokenizer.save_pretrained(root / name)
    file = root / "mlx" / "config.json"
    quant = {"group_size": 64, "bits": 4, "mode": "affine"}
    file.write_text(json.dumps(dict(json.loads(file.read_text()), quantization_config = quant)))
    lora = peft.LoraConfig(r = 2, target_modules = ["q_proj"], init_lora_weights = "gaussian")
    lora = peft.get_peft_model(model, lora)
    for name, param in lora.named_parameters():
        if "lora_B" in name:
            param.data.fill_(1.0)
    for name, base in (("fits", "base"), ("part", "base"), ("nothing", "base"), ("on_mlx", "mlx")):
        lora.peft_config["default"].base_model_name_or_path = str(root / base)
        lora.save_pretrained(root / name)
        old = {"part": "layers.0.", "nothing": "layers."}.get(name)
        if old:
            file = root / name / "adapter_model.safetensors"
            tensors = {
                k.replace(old, old.replace("layers", "blocks")): v
                for k, v in load_file(file).items()
            }
            save_file(tensors, file)


def test_a_cpu_load_stops_for_an_adapter_that_fits_nothing_and_for_mlx(tmp_path):
    _models(tmp_path)
    names = ("base", "fits", "part", "nothing", "mlx", "on_mlx")
    unset = ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    env = {name: value for name, value in os.environ.items() if name not in unset}
    # UNSLOTH_FORCE_GPU_PATH keeps an Apple Silicon host off the MLX backend.
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_GPU_PATH = "1", HF_HUB_OFFLINE = "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, "-c", _LOADS, *(str(tmp_path / name) for name in names)],
        env = env,
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    found = json.loads(run.stdout.rsplit("FOUND ", 1)[1].splitlines()[0])
    if found.pop("device") != "cpu":
        pytest.skip("this machine does not use the CPU backend")
    found = {Path(folder).name: result for folder, result in found.items()}
    assert found["base"] == 0 and found["fits"] == 2 * found["part"] > 0
    assert "None of the 4 tensors of the adapter" in found["nothing"]
    assert found["mlx"].startswith("ValueError") and "is quantized for MLX" in found["mlx"]
    assert f"`{tmp_path / 'mlx'}` is quantized for MLX" in found["on_mlx"]
