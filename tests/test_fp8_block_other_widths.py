# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch

pytest.importorskip("torchao")
import unsloth  # noqa: F401
from unsloth.models import loader_utils


def _save(folder, intermediate):
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models

    config = LlamaConfig(
        vocab_size = 256,
        hidden_size = 256,
        intermediate_size = intermediate,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(folder)
    words = Tokenizer(models.WordLevel({f"t{i}": i for i in range(256)}, unk_token = "t0"))
    PreTrainedTokenizerFast(tokenizer_object = words).save_pretrained(folder)


@pytest.mark.parametrize(
    "intermediate, sixteen_bit", [(512, {"lm_head"}), (320, {"lm_head", "mlp"})]
)
def test_only_widths_that_fit_the_blocks_become_fp8(
    tmp_path, monkeypatch, intermediate, sixteen_bit
):
    import torchao.float8.inference as hardware
    import torchao.quantization.quant_api as quant_api
    import transformers

    for module in (hardware, quant_api):
        monkeypatch.setattr(module, "is_sm_at_least_89", lambda: True)
    source = tmp_path / "source"
    _save(source, intermediate)
    monkeypatch.setattr(loader_utils, "_private_fp8_cache_dir", lambda: str(tmp_path))
    seen = {}
    load = transformers.AutoModelForCausalLM.from_pretrained

    def keep(*args, **kwargs):
        model, _ = load(*args, **{**kwargs, "device_map": "cpu"})  # and the loading report
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                kind = next(k for k in ("lm_head", "mlp", "self_attn") if k in name)
                seen.setdefault(type(module.weight.data).__name__ == "Float8Tensor", set()).add(
                    kind
                )
        raise InterruptedError

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", keep)
    with pytest.raises(InterruptedError):
        loader_utils._offline_quantize_to_fp8(str(source), "block")
    assert seen[False] == sixteen_bit
    assert seen[True] == {"mlp", "self_attn"} - sixteen_bit


def test_remote_code_is_read_with_the_token_and_revision_of_the_caller(monkeypatch):
    from transformers import (
        AutoModelForCausalLM,
        LlamaConfig,
        LlamaForCausalLM,
        dynamic_module_utils,
    )

    seen = []

    def fetch(class_ref, repo, **kwargs):
        seen.append((class_ref, repo, kwargs))
        return LlamaForCausalLM

    monkeypatch.setattr(dynamic_module_utils, "get_class_from_dynamic_module", fetch)
    config = LlamaConfig(
        vocab_size = 256,
        hidden_size = 256,
        intermediate_size = 320,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    config.auto_map = {"AutoModelForCausalLM": "modeling.Model"}
    skips = loader_utils._fp8_block_skips(
        AutoModelForCausalLM, config, "org/private", True, revision = "v1", token = "secret"
    )
    assert seen == [("modeling.Model", "org/private", {"revision": "v1", "token": "secret"})]
    assert skips == ["lm_head"] + [
        f"model.layers.0.mlp.{name}" for name in ("down_proj", "gate_proj", "up_proj")
    ]
