# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""load_in_fp8 converts float32 / float16 repositories too (torchao's row mode only takes bfloat16), and converts again
when the weights behind the same name changed."""

import json
import os
import subprocess
import sys
import types

import pytest
import torch

pytest.importorskip("torchao.quantization", exc_type = ImportError)

from unsloth.kernels import utils as kernel_utils
from unsloth.models import loader_utils

if kernel_utils.Float8Tensor is type(None):
    pytest.skip("this torchao has no Float8Tensor", allow_module_level = True)


@pytest.fixture
def convert(monkeypatch, tmp_path):
    import torchao.float8.inference as inference
    import torchao.quantization.quant_api as quant_api
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    # Converting runs on the CPU here; only torchao's hardware checks need an answer.
    for module in (inference, quant_api):
        for check in ("is_sm_at_least_89", "is_MI300", "is_MI350"):
            if hasattr(module, check):
                monkeypatch.setattr(module, check, lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(loader_utils, "_private_fp8_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(loader_utils, "clean_gpu_cache", lambda: None)
    tokenizer = types.SimpleNamespace(save_pretrained = lambda path: None)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    seen = []

    def run(stored, named, mode):
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size = 64,
                hidden_size = 256,
                intermediate_size = 256,
                num_hidden_layers = 1,
                num_attention_heads = 4,
                num_key_value_heads = 4,
                head_dim = 64,
                tie_word_embeddings = False,
            )
        ).to(stored)
        source = tmp_path / "source"
        model.save_pretrained(source)
        config = json.loads((source / "config.json").read_text())
        for key in ("dtype", "torch_dtype"):
            config.pop(key, None)
        if named is not None:
            config["torch_dtype"] = named
        (source / "config.json").write_text(json.dumps(config))
        real = Qwen3ForCausalLM.save_pretrained

        def save(self, *args, **kwargs):
            seen.append(self)
            return real(self, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Qwen3ForCausalLM, "save_pretrained", save)
            out = loader_utils._offline_quantize_to_fp8(str(source), mode)
        assert os.path.isfile(os.path.join(out, "config.json"))
        return model, seen[-1]

    return run


@pytest.mark.parametrize("mode", ["row", "block"])
@pytest.mark.parametrize(
    "stored, named",
    [
        (torch.bfloat16, "bfloat16"),
        (torch.float32, "float32"),
        (torch.float16, "float16"),
        (torch.float32, None),
        (torch.bfloat16, "float32"),
    ],
)
def test_every_source_dtype_converts_from_bfloat16(convert, stored, named, mode):
    source, converted = convert(stored, named, mode)
    weight = converted.model.layers[0].mlp.down_proj.weight
    assert isinstance(weight, kernel_utils.Float8Tensor)
    assert weight.dtype == torch.bfloat16
    assert converted.model.norm.weight.dtype == torch.bfloat16
    dense = source.model.layers[0].mlp.down_proj.weight.detach().float()
    assert (weight.dequantize().float() - dense).norm() < 0.04 * dense.norm()


def test_a_model_saved_to_the_same_folder_again_is_converted_again(convert, tmp_path):
    from safetensors.torch import load_file, save_file

    convert(torch.bfloat16, "bfloat16", "row")
    source = str(tmp_path / "source")
    first = loader_utils._offline_quantize_to_fp8(source, "row")
    assert loader_utils._offline_quantize_to_fp8(source, "row") == first
    weights = load_file(os.path.join(source, "model.safetensors"))
    weights = {name: weight + 5 for name, weight in weights.items()}
    save_file(weights, os.path.join(source, "model.safetensors"), metadata = {"format": "pt"})
    second = loader_utils._offline_quantize_to_fp8(source, "row")
    assert second != first and os.path.isdir(first)


def test_a_new_commit_of_a_repository_is_converted_again(tmp_path):
    # A real hub cache read by the installed Transformers: its configs do not always carry the commit.
    repo = tmp_path / "hub" / "models--org--model"
    commits = ["a" * 40, "b" * 40]
    for commit in commits:
        (repo / "snapshots" / commit).mkdir(parents = True)
        (repo / "snapshots" / commit / "config.json").write_text('{"model_type": "qwen3"}')
    (repo / "refs").mkdir()
    code = f"""
import pathlib
from unsloth.models.loader_utils import _fp8_source_version as version
main = pathlib.Path({str(repo / "refs" / "main")!r})
for commit in {commits!r}:
    main.write_text(commit)
    assert version("org/model") == version("org/model", commit) == "\\n" + commit, version("org/model")
assert version("org/absent") == ""
"""
    cache = {
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "PYTORCH_TRANSFORMERS_CACHE",
    }
    env = {**{k: v for k, v in os.environ.items() if k not in cache}, "UNSLOTH_ALLOW_CPU": "1"}
    env.update(HF_HOME = str(tmp_path), HF_HUB_CACHE = str(tmp_path / "hub"), HF_HUB_OFFLINE = "1")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    result = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True)
    assert result.returncode == 0, result.stderr[-3000:]
