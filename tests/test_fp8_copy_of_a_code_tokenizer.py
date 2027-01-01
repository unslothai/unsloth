# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import json

import pytest
import torch

pytest.importorskip("torchao.quantization", exc_type = ImportError)

from unsloth.kernels import utils as kernel_utils
from unsloth.models import loader_utils

if kernel_utils.Float8Tensor is type(None):
    pytest.skip("this torchao has no Float8Tensor", allow_module_level = True)


@pytest.fixture
def source(monkeypatch, tmp_path):
    import torchao.float8.inference as inference
    import torchao.quantization.quant_api as quant_api
    import transformers

    for module in (inference, quant_api):
        for check in ("is_sm_at_least_89", "is_MI300", "is_MI350"):
            if hasattr(module, check):
                monkeypatch.setattr(module, check, lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(loader_utils, "_private_fp8_cache_dir", lambda: str(tmp_path / "copies"))
    monkeypatch.setattr(loader_utils, "clean_gpu_cache", lambda: None)
    (tmp_path / "copies").mkdir()
    folder = tmp_path / "source"
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 256,
        intermediate_size = 256,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 4,
    )
    transformers.LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(folder)
    return folder


def _code_tokenizer(folder):
    auto_map = {"AutoTokenizer": ["tokenization_mine.MineTokenizer", None]}
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "MineTokenizer", "auto_map": auto_map})
    )
    (folder / "tokenization_mine.py").write_text("raise RuntimeError('this code must not run')\n")
    (folder / "tiktoken.model").write_text("x")
    (folder / "README.md").write_text("x")
    (folder / "tokenizer-compat").mkdir()
    (folder / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    (folder / "additional_chat_templates").mkdir()
    (folder / "additional_chat_templates" / "tool_use.jinja").write_text("x")


def test_its_files_go_into_the_copy_as_they_are(source):
    from pathlib import Path

    _code_tokenizer(source)
    copy = Path(loader_utils._offline_quantize_to_fp8(str(source), "row"))
    names = ("tokenizer_config.json", "tokenization_mine.py", "tiktoken.model")
    nested = ("tokenizer-compat/tokenizer.json", "additional_chat_templates/tool_use.jinja")
    for name in (*names, *nested):
        assert (copy / name).read_bytes() == (source / name).read_bytes()
    assert not (copy / "README.md").exists()
    assert not loader_utils._fp8_copy_incomplete(str(copy))


def test_a_model_without_a_tokenizer_still_says_so(source):
    import transformers

    # transformers 4 asks for protobuf before it looks for the files.
    pytest.importorskip("google.protobuf")
    with contextlib.suppress(OSError, ValueError, KeyError):
        transformers.AutoTokenizer.from_pretrained(str(source))
        pytest.skip("this transformers makes an empty tokenizer for such a model")
    with pytest.raises((OSError, ValueError, KeyError)):
        loader_utils._offline_quantize_to_fp8(str(source), "row")
    assert not list((source.parent / "copies").iterdir())


def test_half_a_tokenizer_is_not_published(source):
    _code_tokenizer(source)
    (source / "tiktoken.model").unlink()
    (source / "tokenizer-compat" / "tokenizer.json").unlink()
    with pytest.raises((OSError, ValueError, KeyError)):
        loader_utils._offline_quantize_to_fp8(str(source), "row")
    assert not list((source.parent / "copies").iterdir())


@pytest.mark.parametrize("mode", ["row", "block"])
def test_a_model_like_deepseek_v41(source, mode):
    """Its config has a vision part, only AutoModelForCausalLM knows the model, and some layers stay in float32."""
    import transformers

    class Config(transformers.LlamaConfig):
        model_type = "like_deepseek_v41"
        vision_config = {}

    class Model(transformers.LlamaForCausalLM):
        config_class = Config

        def __init__(self, config):
            super().__init__(config)
            # As Hy-V4's: not in the list of its class. Transformers 5 also keeps o_proj, a name that holds "o_pr".
            self._keep_in_fp32_modules_strict = ["q_proj", "o_pr"]

    transformers.AutoConfig.register(Config.model_type, Config, exist_ok = True)
    transformers.AutoModelForCausalLM.register(Config, Model, exist_ok = True)
    config = json.loads((source / "config.json").read_text())
    config.update(model_type = Config.model_type, architectures = ["Model"], vision_config = {})
    (source / "config.json").write_text(json.dumps(config))
    _code_tokenizer(source)
    copy = loader_utils._offline_quantize_to_fp8(str(source), mode)
    loader_utils._allow_perblock_checkpoint(transformers.AutoConfig.from_pretrained(copy))
    layer = Model.from_pretrained(copy, dtype = torch.bfloat16).model.layers[0].self_attn
    assert isinstance(layer.k_proj.weight.data, kernel_utils.Float8Tensor)
    assert type(layer.q_proj.weight.data) is torch.Tensor


@pytest.mark.parametrize("trust", [False, True])
def test_the_picture_class_is_left_only_for_a_model_it_does_not_know(trust):
    import transformers

    pictures, text = transformers.AutoModelForImageTextToText, transformers.AutoModelForCausalLM
    pick = loader_utils._fp8_auto_model
    assert pick(transformers.Qwen2_5_VLConfig(), trust) is pictures
    remote = type("RemoteConfig", (transformers.PretrainedConfig,), {})()
    assert pick(remote, trust) is pictures
    remote.auto_map = {"AutoModelForCausalLM": "modeling_mine.Mine"}
    assert pick(remote, trust) is (text if trust else pictures)
    # Only the text class knows a Llama, but its repository brings a picture model.
    llama = transformers.LlamaConfig(auto_map = {"AutoModelForImageTextToText": "modeling_mine.Mine"})
    assert pick(llama, trust) is (pictures if trust else text)
