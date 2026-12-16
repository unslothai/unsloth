# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import pathlib

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_TRAINED_NORM = 1.0 - 3e-4  # one Adam-sized step off 1.0: rounds back to 1.0 in bfloat16


def _restore():
    """The helper loaded from source: `import unsloth` needs a GPU, the helper does not."""
    import importlib.util

    path = _ROOT / "unsloth" / "models" / "_fp32_checkpoint_restore.py"
    spec = importlib.util.spec_from_file_location("_unsloth_fp32_checkpoint_restore", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.restore_float32_checkpoint_weights


def _save_full_finetune(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        max_position_embeddings = 64,
    )
    model = LlamaForCausalLM(config).to(torch.bfloat16)
    norms = {}
    for name, p in model.named_parameters():
        if "norm" in name:
            p.data = torch.full_like(p, _TRAINED_NORM, dtype = torch.float32)
            p.data[0] = 1.0 + 7e-4
            norms[name] = p.detach().clone()
    model.config.torch_dtype = torch.bfloat16
    model.save_pretrained(tmp_path)
    return norms


def _load_bf16(path):
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype = torch.bfloat16)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype = torch.bfloat16)


def test_restore_keeps_saved_float32_norms(tmp_path):
    restore_float32_checkpoint_weights = _restore()

    norms = _save_full_finetune(tmp_path)
    model = _load_bf16(tmp_path)
    params = dict(model.named_parameters())
    assert all(params[n].dtype == torch.bfloat16 for n in norms)
    assert not torch.equal(params[next(iter(norms))].float(), next(iter(norms.values())))

    n = restore_float32_checkpoint_weights(model, str(tmp_path), full_finetuning = True)
    assert n == len(norms)
    params = dict(model.named_parameters())
    for name, saved in norms.items():
        assert params[name].dtype == torch.float32
        assert torch.equal(params[name], saved), name
    assert {p.dtype for n, p in params.items() if n not in norms} == {torch.bfloat16}


def test_restore_covers_norms_the_load_already_upcast(tmp_path):
    """Some model code keeps norms in float32 and upcasts them during the load, after the 16-bit read
    rounded them (Qwen4's gated, hyper-connection and indexer norms): those are restored too."""
    restore_float32_checkpoint_weights = _restore()

    norms = _save_full_finetune(tmp_path)
    model = _load_bf16(tmp_path)
    params = dict(model.named_parameters())
    upcast = sorted(norms)[: len(norms) // 2 or 1]
    for name in upcast:
        params[name].data = params[
            name
        ].data.float()  # rounded, then upcast: the value is already lost
    assert not torch.equal(params[upcast[0]], norms[upcast[0]])

    assert restore_float32_checkpoint_weights(model, str(tmp_path), full_finetuning = True) == len(
        norms
    )
    params = dict(model.named_parameters())
    for name, saved in norms.items():
        assert params[name].dtype == torch.float32
        assert torch.equal(params[name], saved), name
    assert {p.dtype for n, p in params.items() if n not in norms} == {torch.bfloat16}


def test_restore_is_full_finetuning_only(tmp_path):
    restore_float32_checkpoint_weights = _restore()

    norms = _save_full_finetune(tmp_path)
    model = _load_bf16(tmp_path)
    assert restore_float32_checkpoint_weights(model, str(tmp_path), full_finetuning = False) == 0
    params = dict(model.named_parameters())
    assert all(params[n].dtype == torch.bfloat16 for n in norms)


def test_restore_keeps_tied_parameter_identity(tmp_path):
    restore_float32_checkpoint_weights = _restore()

    _save_full_finetune(tmp_path)
    model = _load_bf16(tmp_path)
    before = {n: id(p) for n, p in model.named_parameters()}
    restore_float32_checkpoint_weights(model, str(tmp_path), full_finetuning = True)
    assert {n: id(p) for n, p in model.named_parameters()} == before


def test_loader_restores_before_post_patch():
    src = (_ROOT / "unsloth" / "models" / "vision.py").read_text(encoding = "utf-8")
    tree = ast.parse(src)
    fn = next(
        n
        for c in ast.walk(tree)
        if isinstance(c, ast.ClassDef) and c.name == "FastBaseModel"
        for n in c.body
        if isinstance(n, ast.FunctionDef) and n.name == "from_pretrained"
    )
    calls = [
        (
            n.lineno,
            n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None),
        )
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
    ]
    restore = [ln for ln, name in calls if name == "restore_float32_checkpoint_weights"]
    post = [ln for ln, name in calls if name == "post_patch_model"]
    assert restore and post and min(restore) < min(post)


@pytest.mark.skipif(
    not (has_real_cuda() and torch.cuda.is_bf16_supported()),
    reason = "needs a bfloat16 CUDA GPU (the float16 path saves a float32 config)",
)
def test_full_finetune_reload_is_exact(tmp_path):
    from unsloth import FastLanguageModel

    norms = _save_full_finetune(tmp_path)
    model, _ = FastLanguageModel.from_pretrained(
        str(tmp_path),
        max_seq_length = 64,
        full_finetuning = True,
        load_in_4bit = False,
        load_in_16bit = True,
    )
    params = {n.replace("base_model.model.", ""): p for n, p in model.named_parameters()}
    for name, saved in norms.items():
        p = params[name]
        assert p.dtype == torch.float32, name
        assert torch.equal(p.detach().cpu(), saved), (
            name,
            (p.detach().cpu() - saved).abs().max().item(),
        )


def test_restore_matches_composite_model_saved_keys(tmp_path):
    from transformers import (
        CLIPVisionConfig,
        LlamaConfig,
        LlavaConfig,
        LlavaForConditionalGeneration,
    )

    restore_float32_checkpoint_weights = _restore()
    torch.manual_seed(0)
    config = LlavaConfig(
        vision_config = CLIPVisionConfig(
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 2,
            num_attention_heads = 2,
            image_size = 32,
            patch_size = 16,
        ),
        text_config = LlamaConfig(
            vocab_size = 64,
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 2,
            num_attention_heads = 2,
            num_key_value_heads = 1,
        ),
        image_token_index = 63,
    )
    model = LlavaForConditionalGeneration(config).to(torch.bfloat16)
    norms = {}
    for name, p in model.named_parameters():
        if "norm" in name:
            p.data = p.data.float() + 3e-4
            norms[name] = p.detach().clone()
    model.save_pretrained(tmp_path)
    try:
        reloaded = LlavaForConditionalGeneration.from_pretrained(tmp_path, dtype = torch.bfloat16)
    except TypeError:
        reloaded = LlavaForConditionalGeneration.from_pretrained(
            tmp_path, torch_dtype = torch.bfloat16
        )
    assert restore_float32_checkpoint_weights(reloaded, str(tmp_path), full_finetuning = True) == len(
        norms
    )
    params = dict(reloaded.named_parameters())
    for name, saved in norms.items():
        assert torch.equal(params[name], saved), name


def test_match_keys_refuses_ambiguous_names():
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location(
        "_r", _ROOT / "unsloth" / "models" / "_fp32_checkpoint_restore.py"
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    keys = ["language_model.model.norm.weight", "vision_model.norm.weight"]
    # Both keys reduce to "norm.weight": neither parameter may take one by that name alone.
    assert module._match_keys(["model.language_model.norm.weight"], keys) == {}
    assert module._match_keys(
        ["model.language_model.layers.0.input_layernorm.weight"],
        ["language_model.model.layers.0.input_layernorm.weight"],
    ) == {
        "model.language_model.layers.0.input_layernorm.weight": "language_model.model.layers.0.input_layernorm.weight"
    }


def test_loader_skips_restore_for_other_weight_files():
    src = (_ROOT / "unsloth" / "models" / "vision.py").read_text(encoding = "utf-8")
    i = src.index("restore_float32_checkpoint_weights(")
    gate = src[src.rindex("if (", 0, i) : i]
    for token in (
        '"variant"',
        '"gguf_file"',
        '"transformers_weights"',
        '"use_safetensors") is not False',
    ):
        assert token in gate, token


def test_single_safetensors_wins_over_stale_index(tmp_path):
    """transformers loads model.safetensors before a shard index; the restore must read the same file."""
    import json
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location(
        "_r", _ROOT / "unsloth" / "models" / "_fp32_checkpoint_restore.py"
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "model.safetensors").write_bytes(b"")
    (tmp_path / "old-00001-of-00001.safetensors").write_bytes(b"")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "old-00001-of-00001.safetensors"}})
    )
    assert module._checkpoint_files(str(tmp_path)) == [str(tmp_path / "model.safetensors")]
