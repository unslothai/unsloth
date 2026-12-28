# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL's fused head on models whose decoder it does not find: Llama 4 (text and vision) and Nemotron 3 Omni."""

from __future__ import annotations

import pytest
import torch

import unsloth  # noqa: F401  (installs the TRL patches)

tu = pytest.importorskip("trl.trainer.utils")
if not hasattr(tu, "add_fused_lm_head"):
    pytest.skip("this TRL has no fused LM head", allow_module_level = True)
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Llama4ForCausalLM"):
    pytest.skip("this transformers has no Llama 4", allow_module_level = True)


def _tiny_llama4():
    from transformers import Llama4ForCausalLM, Llama4TextConfig

    config = Llama4TextConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        intermediate_size_mlp = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_local_experts = 2,
        num_experts_per_tok = 1,
        interleave_moe_layer_step = 1,
        no_rope_layers = [1, 1],
        attention_chunk_size = 16,
    )
    torch.manual_seed(0)
    return Llama4ForCausalLM(config).eval()


def test_fused_lm_head_runs_the_llama4_decoder():
    model = _tiny_llama4()
    assert model.base_model is model
    ids = torch.randint(0, 64, (1, 8), generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        stock = model(input_ids = ids, labels = ids).loss
    tu.add_fused_lm_head(model)
    with torch.no_grad():
        fused = model(input_ids = ids, labels = ids, fused_lm_head = True).loss
    torch.testing.assert_close(fused, stock, rtol = 1e-4, atol = 1e-4)
    # Key handling needs the class prefix.
    assert "base_model_prefix" not in vars(model)
    assert model.base_model_prefix == "language_model" and model.base_model is model


def test_fused_lm_head_wrapper_survives_deepcopy_and_reapplication():
    import copy

    model = _tiny_llama4()
    ids = torch.randint(0, 64, (1, 8), generator = torch.Generator().manual_seed(2))
    with torch.no_grad():
        stock = model(input_ids = ids, labels = ids).loss
    tu.add_fused_lm_head(model)
    clone = copy.deepcopy(model)
    with torch.no_grad():
        clone.lm_head.weight.mul_(2.0)
        fused = model(input_ids = ids, labels = ids, fused_lm_head = True).loss
        cloned = clone(input_ids = ids, labels = ids, fused_lm_head = True).loss
    torch.testing.assert_close(fused, stock, rtol = 1e-4, atol = 1e-4)
    assert not torch.allclose(cloned, stock)
    tu.add_fused_lm_head(model)
    with torch.no_grad():
        again = model(input_ids = ids, labels = ids, fused_lm_head = True).loss
    torch.testing.assert_close(again, stock, rtol = 1e-4, atol = 1e-4)


def _tiny_llama4_vision():
    from transformers import Llama4Config, Llama4ForConditionalGeneration

    text = _tiny_llama4().config.to_dict()
    vision = dict(
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        image_size = 28,
        patch_size = 14,
        projector_input_dim = 32,
        projector_output_dim = 32,
        vision_output_dim = 32,
    )
    config = Llama4Config(
        text_config = text,
        vision_config = vision,
        boi_token_index = 60,
        eoi_token_index = 61,
        image_token_index = 62,
    )
    torch.manual_seed(0)
    return Llama4ForConditionalGeneration(config)


def _tiny_nemotron_omni():
    module = pytest.importorskip("transformers.models.nemotron_h_omni")
    text = dict(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        hybrid_override_pattern = "*-",
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
    )
    vision = dict(
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        image_size = 28,
        patch_size = 14,
        video_temporal_patch_size = 2,
    )
    config = module.NemotronH_Omni_Reasoning_V3_Config(
        llm_config = text, vision_config = vision, use_audio_in_video = False
    )
    torch.manual_seed(0)
    return module.NemotronH_Omni_Reasoning_V3(config)


@pytest.mark.parametrize("make", [_tiny_llama4_vision, _tiny_nemotron_omni])
def test_fused_lm_head_reaches_a_head_inside_the_language_model(make, monkeypatch):
    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", "1")
    model = make().train()
    ids = torch.randint(3, 60, (2, 8), generator = torch.Generator().manual_seed(1))
    labels = ids.clone()
    labels[1, :3] = -100
    batch = dict(input_ids = ids, attention_mask = torch.ones_like(ids), labels = labels)

    def run(**extra):
        model.zero_grad()
        out = model(**batch, **extra)
        out.loss.backward()
        return out, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    stock, expected = run()
    rows = []
    head = model.language_model.lm_head
    head.register_forward_hook(lambda module, inputs, output: rows.append(output.shape[1]))
    tu.add_fused_lm_head(model)
    fused, grads = run(fused_lm_head = True)
    assert rows == [1]
    torch.testing.assert_close(fused.loss, stock.loss, rtol = 1e-5, atol = 1e-6)
    assert grads.keys() == expected.keys()
    for name, grad in expected.items():
        torch.testing.assert_close(grads[name], grad, rtol = 1e-3, atol = 1e-6, msg = name)
    assert not head._forward_pre_hooks
    again = model(**batch)
    torch.testing.assert_close(again.logits, stock.logits)


def test_fused_lm_head_restores_the_model_after_an_error():
    model = _tiny_llama4_vision()
    tu.add_fused_lm_head(model)
    before = set(vars(model))
    ids = torch.randint(3, 60, (1, 8))
    with pytest.raises(Exception):
        model(input_ids = ids, inputs_embeds = torch.zeros(1, 8, 32), labels = ids, fused_lm_head = True)
    assert set(vars(model)) == before
    assert not model.language_model.lm_head._forward_pre_hooks


@pytest.mark.parametrize("make", [_tiny_llama4, _tiny_llama4_vision, _tiny_nemotron_omni])
def test_fused_calls_in_threads_and_on_a_copy_do_not_mix(make):
    import copy
    from concurrent.futures import ThreadPoolExecutor

    model = make().eval()
    tu.add_fused_lm_head(model)
    clone = copy.deepcopy(model)
    with torch.no_grad():
        for parameter in clone.parameters():
            parameter.mul_(1.5)
    ids = [torch.randint(3, 60, (2, n), generator = torch.Generator().manual_seed(n)) for n in (6, 9)]

    def loss(which, i):
        with torch.no_grad():
            return which(input_ids = ids[i], labels = ids[i], fused_lm_head = True).loss

    expected = [loss(model, 0), loss(model, 1)]
    assert not torch.allclose(loss(clone, 0), expected[0])
    before = set(vars(model))
    with ThreadPoolExecutor(2) as pool:
        for i, result in enumerate(pool.map(lambda i: loss(model, i % 2), range(80))):
            torch.testing.assert_close(result, expected[i % 2])
    assert set(vars(model)) == before


@pytest.mark.parametrize("make", [_tiny_llama4, _tiny_llama4_vision])
def test_router_loss_of_llama4(make):
    # DPO and KTO always ask for it. Transformers 4's vision model returns no router logits: the loss counts as zero.
    from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

    model = make().eval()
    tu.add_fused_lm_head(model)
    ids = torch.randint(3, 60, (2, 8), generator = torch.Generator().manual_seed(1))
    batch = dict(input_ids = ids, attention_mask = torch.ones_like(ids))
    with torch.no_grad():
        plain = model(**batch, labels = ids, fused_lm_head = True)
        out = model(
            **batch,
            labels = ids,
            fused_lm_head = True,
            output_router_logits = True,
            router_aux_loss_coef = 0.5,
        )
        backbone = getattr(model, "model", model)
        router = getattr(backbone(**batch, output_router_logits = True), "router_logits", None)
    expected = (
        load_balancing_loss_func(router, 2, 1, batch["attention_mask"])
        if router
        else torch.tensor(0.0)
    )
    assert plain.aux_loss is None
    torch.testing.assert_close(out.aux_loss, expected)
    torch.testing.assert_close(out.loss, plain.loss + 0.5 * expected)
