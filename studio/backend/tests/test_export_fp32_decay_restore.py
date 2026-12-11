# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Export reload of a full finetune keeps the checkpoint's fp32 A_log / dt_bias (Gated DeltaNet decay)."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
Qwen3NextConfig = getattr(transformers, "Qwen3NextConfig", None)
if Qwen3NextConfig is None:
    pytest.skip(
        reason = "the tiny model is a Qwen3-Next config, which this transformers lacks",
        allow_module_level = True,
    )

from safetensors import safe_open  # noqa: E402

from core.export.fp32_decay import restore_fp32_decay_parameters  # noqa: E402

_DECAY = ("A_log", "dt_bias")


def _tiny_model():
    config = Qwen3NextConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 16,
        shared_expert_intermediate_size = 16,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        linear_num_value_heads = 4,
        linear_num_key_heads = 2,
        linear_key_head_dim = 8,
        linear_value_head_dim = 8,
        num_experts = 2,
        num_experts_per_tok = 1,
        layer_types = ["linear_attention", "linear_attention"],
    )
    torch.manual_seed(0)
    return transformers.AutoModelForCausalLM.from_config(config)


def _decay_params(model):
    return {n: p for n, p in model.named_parameters() if n.rsplit(".", 1)[-1] in _DECAY}


def _save_full_finetune(
    path: Path,
    decay_dtype = torch.float32,
    **save_kwargs,
):
    """What a float32 / FSDP2 full finetune writes: 16-bit weights, decay in its own dtype."""
    model = _tiny_model().to(torch.bfloat16)
    for param in _decay_params(model).values():
        # Values a bf16 round trip cannot hold, so a rounded reload is visible.
        param.data = (torch.randn_like(param, dtype = torch.float32) * 1.2345678).to(decay_dtype)
    model.save_pretrained(str(path), **save_kwargs)
    return {n: p.detach().clone() for n, p in _decay_params(model).items()}


def _reload(path: Path):
    return transformers.AutoModelForCausalLM.from_pretrained(str(path), dtype = torch.bfloat16)


def test_reload_rounds_decay_and_restore_brings_back_the_fp32_values(tmp_path):
    saved = _save_full_finetune(tmp_path)
    assert saved and all(v.dtype == torch.float32 for v in saved.values())
    model = _reload(tmp_path)
    # The premise: the 16-bit reload casts them, so the export would write rounded values.
    assert all(p.dtype == torch.bfloat16 for p in _decay_params(model).values())

    assert restore_fp32_decay_parameters(model, str(tmp_path)) == len(saved)
    restored = _decay_params(model)
    for name, value in saved.items():
        assert restored[name].dtype == torch.float32
        assert torch.equal(restored[name].detach(), value)
    # Everything else stays as loaded.
    assert model.get_input_embeddings().weight.dtype == torch.bfloat16
    # A second call is a no-op.
    assert restore_fp32_decay_parameters(model, str(tmp_path)) == 0


def test_sharded_checkpoint(tmp_path):
    saved = _save_full_finetune(tmp_path, max_shard_size = "20KB")
    assert (tmp_path / "model.safetensors.index.json").is_file()
    model = _reload(tmp_path)
    assert restore_fp32_decay_parameters(model, tmp_path) == len(saved)
    assert all(p.dtype == torch.float32 for p in _decay_params(model).values())


def test_renamed_prefix_matches_on_the_layer_path(tmp_path):
    saved = _save_full_finetune(tmp_path)
    model = _reload(tmp_path)
    # Rewrite the checkpoint under a wrapper prefix, as a multimodal checkpoint names its text backbone.
    from safetensors.torch import load_file, save_file

    tensors = load_file(str(tmp_path / "model.safetensors"))
    save_file(
        {k.replace("model.", "model.language_model.", 1): v for k, v in tensors.items()},
        str(tmp_path / "model.safetensors"),
        metadata = {"format": "pt"},
    )
    assert restore_fp32_decay_parameters(model, tmp_path) == len(saved)


def test_16bit_checkpoint_decay_is_left_alone(tmp_path):
    _save_full_finetune(tmp_path, decay_dtype = torch.bfloat16)
    with safe_open(str(tmp_path / "model.safetensors"), framework = "pt") as handle:
        assert {handle.get_slice(k).get_dtype() for k in handle.keys() if k.endswith(_DECAY)} == {
            "BF16"
        }
    model = _reload(tmp_path)
    assert restore_fp32_decay_parameters(model, tmp_path) == 0
    assert all(p.dtype == torch.bfloat16 for p in _decay_params(model).values())


def test_models_without_decay_and_hub_ids_do_nothing(tmp_path):
    plain = torch.nn.Sequential(torch.nn.Linear(4, 4).to(torch.bfloat16))
    # No decay parameters: the checkpoint folder is never read (it does not even exist).
    assert restore_fp32_decay_parameters(plain, tmp_path / "missing") == 0
    model = _tiny_model().to(torch.bfloat16)
    assert restore_fp32_decay_parameters(model, "Qwen/Qwen3-Next-80B-A3B-Instruct") == 0
    assert restore_fp32_decay_parameters(None, tmp_path) == 0


def test_block_swapped_model_is_left_alone(tmp_path):
    _save_full_finetune(tmp_path)
    model = _reload(tmp_path)
    model.model._unsloth_block_swap = object()
    assert restore_fp32_decay_parameters(model, tmp_path) == 0


def test_shape_mismatch_is_skipped(tmp_path):
    _save_full_finetune(tmp_path)
    index = {"metadata": {}, "weight_map": {}}
    with safe_open(str(tmp_path / "model.safetensors"), framework = "pt") as handle:
        index["weight_map"] = {k: "model.safetensors" for k in handle.keys()}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding = "utf-8")
    model = _reload(tmp_path)
    name, param = next(iter(_decay_params(model).items()))
    module_name, _, attr = name.rpartition(".")
    dict(model.named_modules())[module_name]._parameters[attr] = torch.nn.Parameter(
        torch.zeros(param.numel() + 1, dtype = torch.bfloat16)
    )
    assert restore_fp32_decay_parameters(model, tmp_path) == len(_decay_params(model)) - 1


def test_export_load_restores_decay_for_full_finetunes_only():
    """ExportBackend.load_checkpoint runs the restore on the non-PEFT, non-MLX branch."""
    source = (Path(__file__).resolve().parents[1] / "core" / "export" / "export.py").read_text(
        encoding = "utf-8"
    )
    branch = source.index("if not self.is_peft and not _IS_MLX:")
    following = source[branch : branch + 600]
    assert "restore_fp32_decay_parameters(model, checkpoint_path)" in following
    assert following.index("restore_fp32_decay_parameters") < following.index(
        "_attach_full_checkpoint_mtp_head"
    )
