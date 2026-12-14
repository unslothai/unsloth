# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import types

import pytest
import torch

import unsloth.models.rl as rl
import unsloth.models.rl_replacements as R

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
safetensors_torch = pytest.importorskip("safetensors.torch")

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_imports_this_tree():
    assert os.path.abspath(R.__file__).startswith(_HERE), R.__file__


@pytest.fixture
def fused_ok(monkeypatch):
    monkeypatch.setattr(R, "_unsloth_vllm_fused_experts_ok", True)


def _lfm2_moe():
    config = transformers.Lfm2MoeConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        moe_intermediate_size = 16,
        num_hidden_layers = 2,
        num_dense_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        num_experts = 4,
        num_experts_per_tok = 2,
        layer_types = ["full_attention", "full_attention"],
    )
    return transformers.Lfm2MoeForCausalLM(config)


def _deepseek_v3():
    config = transformers.DeepseekV3Config(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        moe_intermediate_size = 16,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        n_routed_experts = 4,
        n_shared_experts = 1,
        num_experts_per_tok = 2,
        first_k_dense_replace = 1,
        n_group = 1,
        topk_group = 1,
        q_lora_rank = 16,
        kv_lora_rank = 16,
        qk_rope_head_dim = 8,
        qk_nope_head_dim = 8,
        v_head_dim = 8,
        tie_word_embeddings = False,
    )
    return transformers.DeepseekV3ForCausalLM(config)


def _built(factory, tmp_path):
    if factory is _lfm2_moe and not hasattr(transformers, "Lfm2MoeConfig"):
        pytest.skip(reason = "transformers without LFM2-MoE")
    torch.manual_seed(0)
    model = factory().float()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.5)
    if not any(n.endswith("experts.gate_up_proj") for n, _ in model.named_parameters()):
        pytest.skip(reason = "transformers < 5 keeps per-expert modules: nothing to revert")
    model.save_pretrained(tmp_path / "ckpt", safe_serialization = True)
    saved = {}
    for file in sorted(os.listdir(tmp_path / "ckpt")):
        if file.endswith(".safetensors"):
            saved.update(safetensors_torch.load_file(os.path.join(tmp_path / "ckpt", file)))
    buffers = {n for n, _ in model.named_buffers()}
    return model, {k: v for k, v in saved.items() if k not in buffers}


def test_unlisted_fused_moe_syncs_per_expert_checkpoint_names(tmp_path, fused_ok):
    model, saved = _built(_lfm2_moe, tmp_path)
    items = ((n, p.data, p) for n, p in model.named_parameters())
    sent = {n: t.detach().clone() for n, t, _ in R._unsloth_vllm_checkpoint_names(model, items)}
    assert not any(n.endswith(("experts.gate_up_proj", "experts.down_proj")) for n in sent), sorted(
        sent
    )
    assert sorted(sent) == sorted(saved)
    for name, tensor in saved.items():
        torch.testing.assert_close(sent[name], tensor, rtol = 0, atol = 0)


def _sent(owner, model, target):
    sync = R._UnslothVllmFrozenSync(owner, model, target)
    return [n for n, t, p in R._unsloth_vllm_iter_peft_merged(model) if sync.keep(n, t, p)]


def test_frozen_split_experts_are_not_resent(tmp_path, monkeypatch, fused_ok):
    monkeypatch.delenv("UNSLOTH_VLLM_SYNC_FROZEN_WEIGHTS", raising = False)
    model, _ = _built(_deepseek_v3, tmp_path)
    for param in model.parameters():
        param.requires_grad_(False)
    torch.manual_seed(1)
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_b_proj"], init_lora_weights = False),
    )
    owner, target = types.SimpleNamespace(), object()
    expert = lambda names: [n for n in names if ".mlp.experts." in n]
    first = _sent(owner, model, target)
    assert len(expert(first)) == 12, expert(first)
    assert expert(_sent(owner, model, target)) == []
    with torch.no_grad():
        model.base_model.model.model.layers[1].mlp.experts.down_proj.add_(1.0)
    third = expert(_sent(owner, model, target))
    assert sorted(third) == sorted(
        f"model.layers.1.mlp.experts.{i}.down_proj.weight" for i in range(4)
    )


def test_async_refit_leaves_quantized_buffer_model_to_trl():
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    model = transformers.LlamaForCausalLM(config)
    model.model.layers[0].mlp.register_buffer("scale", torch.ones(32), persistent = True)
    model.is_loaded_in_4bit = True
    trainer = types.SimpleNamespace(
        _lora_sync = False,
        accelerator = types.SimpleNamespace(state = None, device = None),
        is_fsdp_enabled = False,
        weight_transfer = types.SimpleNamespace(
            _weight_update_info = {"names": [], "dtype_names": [], "shapes": [], "packed": True}
        ),
    )
    rl._async_grpo_gguf_merged_sync(trainer, model)
    assert not hasattr(trainer, "_streaming_iter")


def test_frozen_split_packed_gguf_experts(tmp_path, monkeypatch, fused_ok):
    monkeypatch.delenv("UNSLOTH_VLLM_SYNC_FROZEN_WEIGHTS", raising = False)
    model, _ = _built(_deepseek_v3, tmp_path)
    for param in model.parameters():
        param.requires_grad_(False)
    experts = model.model.layers[1].mlp.experts
    for param in (experts.gate_up_proj, experts.down_proj):
        param.packed_format = "gguf"
        param._original_shape = tuple(param.shape)
        param.packed_dtype = param.dtype
    monkeypatch.setattr(R, "_unsloth_vllm_gguf_expert_weight", lambda stack: stack.data)
    torch.manual_seed(1)
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_b_proj"], init_lora_weights = False),
    )
    owner, target = types.SimpleNamespace(), object()

    def sent():
        sync = R._UnslothVllmFrozenSync(owner, model, target)
        items = R._unsloth_vllm_iter_peft_merged(model, keep_packed = sync.keep_packed)
        return [n for n, t, p in items if ".mlp.experts." in n and sync.keep(n, t, p)]

    assert len(sent()) == 12
    assert sent() == []


def test_async_refit_leaves_quantized_split_moe_to_trl(fused_ok):
    # LFM2-MoE splits its experts, so it has a checkpoint reverter; a 4-bit load must still go to TRL.
    if not hasattr(transformers, "Lfm2MoeConfig"):
        pytest.skip(reason = "transformers without LFM2-MoE")
    model = _lfm2_moe()
    if not any(n.endswith("experts.gate_up_proj") for n, _ in model.named_parameters()):
        pytest.skip(reason = "transformers < 5 keeps per-expert modules: nothing to revert")
    assert R._unsloth_vllm_checkpoint_reverter(model) is not None
    model.is_loaded_in_4bit = True
    trainer = types.SimpleNamespace(
        _lora_sync = False,
        accelerator = types.SimpleNamespace(state = None, device = None),
        is_fsdp_enabled = False,
        weight_transfer = types.SimpleNamespace(
            _weight_update_info = {"names": [], "dtype_names": [], "shapes": []}
        ),
    )
    rl._async_grpo_gguf_merged_sync(trainer, model)
    assert not hasattr(trainer, "_streaming_iter")
    assert trainer.weight_transfer._weight_update_info["names"] == []


class _Engine:
    def __init__(self):
        self.calls = []

    def load_weights(self, weights):
        self.calls.append([n for n, _ in weights])


def _colocate_generation(model):
    class Generation:
        def _iter_named_params(self):
            for name, param in self.model.named_parameters():
                yield name.removeprefix("base_model.model.").replace(".base_layer", ""), param

    assert R._unsloth_vllm_patch_iter_named_params(Generation)
    generation = Generation()
    generation.model = model
    generation.accelerator = types.SimpleNamespace(
        state = types.SimpleNamespace(deepspeed_plugin = None, fsdp_plugin = None)
    )
    generation._dist = types.SimpleNamespace(is_fsdp = False)
    generation.llm = None
    return generation


@pytest.mark.parametrize("use_peft", [True, False])
def test_colocate_sync_skips_frozen_split_experts(tmp_path, monkeypatch, fused_ok, use_peft):
    # VLLMGeneration (TRL >= 0.28) colocate path: split experts must be skipped after the first sync.
    monkeypatch.delenv("UNSLOTH_VLLM_SYNC_FROZEN_WEIGHTS", raising = False)
    model, _ = _built(_deepseek_v3, tmp_path)
    for name, param in model.named_parameters():
        param.requires_grad_(not use_peft and "q_b_proj" in name)
    if use_peft:
        torch.manual_seed(1)
        model = peft.get_peft_model(
            model,
            peft.LoraConfig(
                r = 4, lora_alpha = 8, target_modules = ["q_b_proj"], init_lora_weights = False
            ),
        )
    generation, engine = _colocate_generation(model), _Engine()
    expert = lambda: [n for call in engine.calls for n in call if ".mlp.experts." in n]
    R._unsloth_vllm_sync_colocate(generation, engine)
    assert len(expert()) == 12, expert()
    assert any("q_b_proj" in n for call in engine.calls for n in call)
    engine.calls.clear()
    R._unsloth_vllm_sync_colocate(generation, engine)
    assert expert() == []
    assert any("q_b_proj" in n for call in engine.calls for n in call)
    engine.calls.clear()
    base = model.base_model.model if use_peft else model
    with torch.no_grad():
        base.model.layers[1].mlp.experts.down_proj.add_(1.0)
    R._unsloth_vllm_sync_colocate(generation, engine)
    assert sorted(expert()) == sorted(
        f"model.layers.1.mlp.experts.{i}.down_proj.weight" for i in range(4)
    )
