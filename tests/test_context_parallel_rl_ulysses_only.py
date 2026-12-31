# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

import unsloth  # noqa: F401
from unsloth import context_parallel as cp
from unsloth.models.llama import LlamaAttention_fast_forward

transformers = pytest.importorskip("transformers")

RL_HYBRID_REFUSAL = "of the linear attention hybrids only the Gated DeltaNet ones do"


def _trainer():
    return types.SimpleNamespace(accelerator = None, train_dataset = None, eval_dataset = None)


def _rl(model, size = 2):
    # DPO / GRPO init leaves allow_fsdp2, and so allow_hybrids, off.
    return cp._check_cp_trainer(_trainer(), size, "ulysses", [model, None])


def _sft(model, size = 2):
    return cp._check_cp_trainer(_trainer(), size, "ulysses", [model], allow_fsdp2 = True)


def _fake_model(attn_cls):
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = attn_cls()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer(), Layer()])
            self.config = types.SimpleNamespace(
                model_type = "fake",
                num_attention_heads = 4,
                num_key_value_heads = 2,
                layer_types = ["full_attention"] * 2,
            )

    return Model()


def _llama_style():
    return _fake_model(
        type("LlamaAttention", (torch.nn.Module,), {"forward": LlamaAttention_fast_forward})
    )


def _minimax_m1():
    config = transformers.MiniMaxConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_local_experts = 2,
        num_experts_per_tok = 1,
        layer_types = ["linear_attention", "full_attention"],
        block_size = 4,
    )
    return transformers.MiniMaxForCausalLM(config)


def _minimax_m2():
    config = transformers.MiniMaxM2Config(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_local_experts = 2,
        num_experts_per_tok = 1,
    )
    return transformers.MiniMaxM2ForCausalLM(config)


@pytest.mark.skipif(not hasattr(transformers, "MiniMaxM2Config"), reason = "no MiniMax-M2")
def test_rl_and_sft_accept_real_minimax_m2():
    model = _minimax_m2()
    assert not cp._stateful_mixers(model)
    assert cp._generic_hf_attention(model)
    _sft(model)
    _rl(model)
    cp._check_cp_trainer(_trainer(), 2, "ulysses", [_llama_style(), model])


@pytest.mark.skipif(not hasattr(transformers, "MiniMaxConfig"), reason = "no MiniMax")
def test_rl_refuses_the_minimax_m1_lightning_hybrid():
    model = _minimax_m1()
    assert cp._stateful_mixers(model)
    with pytest.raises(NotImplementedError, match = RL_HYBRID_REFUSAL):
        _rl(model)


def test_only_the_model_that_trains_must_have_its_vision_tower_frozen():
    """DPO's reference model can come with a tower that requires gradients: it trains nothing."""
    distributed = types.SimpleNamespace(
        distributed_type = types.SimpleNamespace(name = "MULTI_GPU"),
        num_processes = 2,
        dispatch_batches = None,
    )
    trainer = types.SimpleNamespace(accelerator = distributed, train_dataset = None, eval_dataset = None)
    model, reference = _llama_style(), _llama_style()
    reference.vision_tower = torch.nn.Linear(2, 2)
    cp._check_cp_trainer(trainer, 2, "ulysses", [model, reference])
    with pytest.raises(NotImplementedError, match = "vision / audio tower"):
        cp._check_cp_trainer(trainer, 2, "ulysses", [reference, model])


def test_rl_keeps_accepting_llama_style_attention():
    model = _llama_style()
    assert not cp._generic_hf_attention(model)
    _rl(model)
    _sft(model)


def _named(**children):
    module = torch.nn.Module()
    for name, child in children.items():
        setattr(module, name, child)
    return module


def test_rl_hooks_sit_on_the_module_that_takes_the_input_ids():
    def decoder():
        return _named(embed_tokens = torch.nn.Embedding(4, 4), layers = torch.nn.ModuleList())

    text = decoder()
    causal = _named(model = text, lm_head = torch.nn.Linear(4, 4))
    assert cp._decoders(causal) == [text]
    assert cp._decoders(_named(pretrained_model = causal, v_head = torch.nn.Linear(4, 1))) == [text]
    assert cp._decoders(_named(module = causal)) == [text]

    around = _named(vision_tower = torch.nn.Linear(4, 4), language_model = decoder())
    assert cp._decoders(_named(model = around, lm_head = torch.nn.Linear(4, 4))) == [around]

    # A head beside the decoder makes the module around it the CausalLM.
    text = decoder()
    assert cp._decoders(_named(language_model = text, lm_head = torch.nn.Linear(4, 4))) == [text]


def test_dpo_router_loss_reaches_trls_own_head_behind_a_wrapped_forward(monkeypatch):
    """models/rl.py wraps TRL's forward, hiding the import in its body."""
    mixtral = pytest.importorskip("transformers.models.mixtral.modeling_mixtral")
    monkeypatch.setattr(mixtral, "load_balancing_loss_func", mixtral.load_balancing_loss_func)

    class Model(torch.nn.Module):
        router_aux_loss_coef = 0.1

    model = Model()
    model.router_aux_loss_coef = 0.1
    model.forward = lambda *args, **kwargs: None
    cp._install_in_local_import(model)
    assert not hasattr(mixtral.load_balancing_loss_func, "_unsloth_cp_original")
    cp._install_in_local_import(model, rl = True)
    assert hasattr(mixtral.load_balancing_loss_func, "_unsloth_cp_original")
