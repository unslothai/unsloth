# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Merged vLLM weight sync of DeepSeek V3 family models on transformers 5: vLLM's DeepSeek loader only
accepts per-expert checkpoint names, so the fused runtime experts go out split, as the checkpoint has them.
Models whose vLLM loader takes the fused tensors (Qwen3-MoE, GLM-4 MoE on vLLM >= 0.26) keep the fused names."""

import os

import pytest
import torch

import unsloth.models.rl as rl
import unsloth.models.rl_replacements as R

transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_COMMON = dict(
    vocab_size = 64,
    hidden_size = 32,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    num_key_value_heads = 2,
    tie_word_embeddings = False,
    intermediate_size = 48,
    moe_intermediate_size = 16,
    num_experts_per_tok = 2,
)


def test_imports_this_tree():
    assert os.path.abspath(R.__file__).startswith(_HERE), R.__file__


def _deepseek_v3():
    return transformers.DeepseekV3ForCausalLM(
        transformers.DeepseekV3Config(
            **_COMMON,
            n_routed_experts = 4,
            n_shared_experts = 1,
            first_k_dense_replace = 1,
            n_group = 1,
            topk_group = 1,
            q_lora_rank = 16,
            kv_lora_rank = 16,
            qk_rope_head_dim = 8,
            qk_nope_head_dim = 8,
            v_head_dim = 8,
        )
    )


def _glm4_moe():
    return transformers.Glm4MoeForCausalLM(
        transformers.Glm4MoeConfig(
            **_COMMON,
            n_routed_experts = 4,
            n_shared_experts = 1,
            first_k_dense_replace = 1,
            n_group = 1,
            topk_group = 1,
            head_dim = 8,
        )
    )


def _qwen3_moe():
    return transformers.Qwen3MoeForCausalLM(
        transformers.Qwen3MoeConfig(**_COMMON, num_experts = 4, head_dim = 8)
    )


def _checkpoint(tmp_path):
    saved = {}
    for file in sorted(os.listdir(tmp_path / "ckpt")):
        if file.endswith(".safetensors"):
            saved.update(safetensors_torch.load_file(os.path.join(tmp_path / "ckpt", file)))
    return saved


def _built(factory, tmp_path):
    torch.manual_seed(0)
    model = factory().float()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.5)
    if not any(n.endswith("mlp.experts.gate_up_proj") for n, _ in model.named_parameters()):
        pytest.skip(reason = "transformers < 5 keeps per-expert modules: nothing to revert")
    model.save_pretrained(tmp_path / "ckpt", safe_serialization = True)
    saved = _checkpoint(tmp_path)
    # Persistent buffers (router e_score_correction_bias) are not walked by this parameter stream.
    buffers = {n for n, _ in model.named_buffers()}
    return model, {k: v for k, v in saved.items() if k not in buffers}


def _sent(model):
    items = ((n, p.data, p) for n, p in model.named_parameters())
    return {n: t.detach().clone() for n, t, _ in R._unsloth_vllm_checkpoint_names(model, items)}


@pytest.fixture(params = [True, False], ids = ["vllm_fused_ok", "vllm_old"])
def fused_ok(request, monkeypatch):
    monkeypatch.setattr(R, "_unsloth_vllm_fused_experts_ok", request.param)
    return request.param


def test_deepseek_v3_fused_experts_sync_under_checkpoint_names(tmp_path, fused_ok):
    model, saved = _built(_deepseek_v3, tmp_path)
    sent = _sent(model)
    assert not any(".experts.gate_up_proj" in n or n.endswith(".experts.down_proj") for n in sent)
    assert sorted(sent) == sorted(saved)
    for name, tensor in saved.items():
        torch.testing.assert_close(sent[name], tensor, rtol = 0, atol = 0)


@pytest.mark.parametrize("factory", [_qwen3_moe, _glm4_moe], ids = ["qwen3_moe", "glm4_moe"])
def test_fused_capable_loaders_keep_fused_names(tmp_path, factory, fused_ok):
    model, saved = _built(factory, tmp_path)
    sent = _sent(model)
    if fused_ok:
        assert R._unsloth_vllm_checkpoint_reverter(model) is None
        assert sorted(sent) == sorted(n for n, _ in model.named_parameters())
        return
    # vLLM < 0.26 loaders take only per-expert names.
    assert sorted(sent) == sorted(saved)
    for name, tensor in saved.items():
        torch.testing.assert_close(sent[name], tensor, rtol = 0, atol = 0)


def test_vllm_version_gate(monkeypatch):
    import importlib.metadata

    for installed, expected in (
        ("0.23.0", False),
        ("0.25.1", False),
        ("0.26.0", True),
        ("0.34.0", True),
    ):
        monkeypatch.setattr(R, "_unsloth_vllm_fused_experts_ok", None)
        monkeypatch.setattr(R, "importlib_version", lambda name, v = installed: v)
        assert R._unsloth_vllm_loads_fused_experts() is expected

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(R, "_unsloth_vllm_fused_experts_ok", None)
    monkeypatch.setattr(R, "importlib_version", missing)
    assert R._unsloth_vllm_loads_fused_experts() is False


def test_async_refit_streams_deepseek_v3_checkpoint_names(tmp_path, fused_ok):
    import types

    model, saved = _built(_deepseek_v3, tmp_path)
    trainer = types.SimpleNamespace(
        _lora_sync = False,
        accelerator = types.SimpleNamespace(state = None, device = None),
        is_fsdp_enabled = False,
        weight_transfer = types.SimpleNamespace(
            _weight_update_info = {"names": [], "dtype_names": [], "shapes": [], "packed": True}
        ),
    )
    rl._async_grpo_gguf_merged_sync(trainer, model)
    assert hasattr(
        trainer, "_streaming_iter"
    ), "fused DeepSeek V3 refit was left to TRL's runtime names"
    streamed = {n: t.detach().clone() for n, t in trainer._streaming_iter()}
    # The refit stream also carries persistent buffers, which vLLM's DeepSeek loader reads as weights: the full
    # checkpoint, router e_score_correction_bias included, not the parameter-only set above.
    checkpoint = _checkpoint(tmp_path)
    assert any(n.endswith("mlp.gate.e_score_correction_bias") for n in streamed)
    assert sorted(streamed) == sorted(checkpoint)
    for name, tensor in checkpoint.items():
        torch.testing.assert_close(streamed[name], tensor, rtol = 0, atol = 0)
