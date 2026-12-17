# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Preference, RL, and distillation hidden-state scorers (_unsloth_gkd_dense_head, fused_head,
and dpo.py:_output_head) must unwrap an unhooked PEFT ModulesToSaveWrapper to its active nn.Linear
(or original_module under disable_adapter() / AdapterOffTeacher), keeping chunked/fused hidden-state
scoring active with exact forward/backward parity."""

import os
import types
import pytest
import torch

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402


def _imports(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    from unsloth.models import dpo as dpo_mod
    from unsloth.models._fused_rl_logprobs import fused_head, score_hidden_states
    from unsloth.models._on_policy_distillation import (
        AdapterOffTeacher,
        score_completion_logps,
    )
    from unsloth.models.rl_replacements import _unsloth_gkd_dense_head

    return (
        dpo_mod,
        fused_head,
        score_hidden_states,
        AdapterOffTeacher,
        score_completion_logps,
        _unsloth_gkd_dense_head,
    )


def _make_peft_mts(tied: bool):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size = 96,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = tied,
    )
    base = LlamaForCausalLM(cfg)
    # Mark forward as supporting UNSLOTH_RETURN_HIDDEN_STATES like Unsloth's fast forward.
    orig_fwd = base.forward

    def fast_fwd(*args, **kwargs):
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES") == "1":
            kwargs = dict(kwargs)
            kwargs["output_hidden_states"] = True
            kwargs["return_dict"] = True
            out = orig_fwd(*args, **kwargs)
            out.logits = out.hidden_states[-1]
            return out
        return orig_fwd(*args, **kwargs)

    fast_fwd.__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__ = fast_fwd
    base.forward = fast_fwd

    lora_cfg = peft.LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = ["q_proj", "v_proj"],
        modules_to_save = ["embed_tokens"] if tied else ["embed_tokens", "lm_head"],
        ensure_weight_tying = tied,
    )
    model = peft.get_peft_model(base, lora_cfg)
    with torch.no_grad():
        # Perturb the active adapter head/embedding so active != original_module.
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.add_(0.35 * torch.randn_like(param))
    return model


@pytest.mark.parametrize("tied", [False, True])
def test_modules_to_save_and_adapter_off_teacher_resolve_dense_head(monkeypatch, tied):
    dpo_mod, fused_head, _, AdapterOffTeacher, _, _unsloth_gkd_dense_head = _imports(monkeypatch)
    model = _make_peft_mts(tied = tied)
    wrapper = model.get_output_embeddings()
    active_linear = wrapper.modules_to_save["default"]
    base_linear = wrapper.original_module
    assert not torch.allclose(active_linear.weight, base_linear.weight)

    dummy_trainer = types.SimpleNamespace()
    assert _unsloth_gkd_dense_head(model) is active_linear
    assert fused_head(model)[0] is active_linear
    assert dpo_mod._output_head(dummy_trainer, model)[1][0] is active_linear.weight

    with model.disable_adapter():
        assert _unsloth_gkd_dense_head(model) is base_linear
        assert fused_head(model)[0] is base_linear
        assert dpo_mod._output_head(dummy_trainer, model)[1][0] is base_linear.weight

    teacher = AdapterOffTeacher(model)
    assert _unsloth_gkd_dense_head(teacher) is base_linear
    assert fused_head(teacher)[0] is base_linear
    assert dpo_mod._output_head(dummy_trainer, teacher)[1][0] is base_linear.weight

    # A hook on the outer ModulesToSaveWrapper (e.g. PEFT per-example adapter_names) must decline.
    handle = wrapper.register_forward_pre_hook(lambda mod, args: None)
    try:
        assert _unsloth_gkd_dense_head(model) is None
        assert fused_head(model)[0] is None
        assert dpo_mod._output_head(dummy_trainer, model) == (None, None)
    finally:
        handle.remove()


@pytest.mark.parametrize("tied", [False, True])
def test_hidden_state_scoring_and_opd_exact_parity_with_modules_to_save(monkeypatch, tied):
    _, fused_head, score_hidden_states, AdapterOffTeacher, score_completion_logps, _ = _imports(
        monkeypatch
    )
    model = _make_peft_mts(tied = tied)
    teacher = AdapterOffTeacher(model)

    prompt_ids = torch.tensor([[1, 4, 7], [2, 5, 8]])
    prompt_mask = torch.ones_like(prompt_ids)
    comp_ids = torch.tensor([[9, 10, 11, 3], [12, 13, 3, 0]])
    comp_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])

    # Fused hidden-state route vs UNSLOTH_FUSED_LINEAR=0 full-logits reference for BOTH student and AdapterOffTeacher.
    monkeypatch.setenv("UNSLOTH_FUSED_LINEAR", "1")
    assert fused_head(model)[0] is not None
    assert fused_head(teacher)[0] is not None
    s_fused = score_completion_logps(
        model, prompt_ids, prompt_mask, comp_ids, comp_mask, temperature = 1.0
    )
    t_fused = score_completion_logps(
        teacher, prompt_ids, prompt_mask, comp_ids, comp_mask, temperature = 1.0
    )

    monkeypatch.setenv("UNSLOTH_FUSED_LINEAR", "0")
    assert fused_head(model)[0] is None
    assert fused_head(teacher)[0] is None
    s_dense = score_completion_logps(
        model, prompt_ids, prompt_mask, comp_ids, comp_mask, temperature = 1.0
    )
    t_dense = score_completion_logps(
        teacher, prompt_ids, prompt_mask, comp_ids, comp_mask, temperature = 1.0
    )

    torch.testing.assert_close(s_fused, s_dense, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(t_fused, t_dense, rtol = 1e-5, atol = 1e-5)
    assert not torch.allclose(s_fused, t_fused)

    # Differentiable backward parity: fused score_hidden_states trains modules_to_save.default.weight, never original_module.
    monkeypatch.setenv("UNSLOTH_FUSED_LINEAR", "1")
    hidden = torch.randn(2, 4, 32, requires_grad = True)
    targets = comp_ids.clone()
    mask = comp_mask.bool()

    model.zero_grad()
    logps_fused, _ = score_hidden_states(model, hidden, targets, temperature = 1.0, mask = mask)
    (logps_fused * mask).sum().backward()
    grad_h_fused = hidden.grad.clone()
    grad_w_fused = model.get_output_embeddings().modules_to_save["default"].weight.grad.clone()
    assert model.get_output_embeddings().original_module.weight.grad is None

    hidden2 = hidden.detach().clone().requires_grad_(True)
    model.zero_grad()
    logits_ref = model.get_output_embeddings()(hidden2)
    logps_ref = (
        torch.log_softmax(logits_ref.float(), dim = -1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    )
    (logps_ref * mask).sum().backward()
    grad_h_ref = hidden2.grad.clone()
    grad_w_ref = model.get_output_embeddings().modules_to_save["default"].weight.grad.clone()

    torch.testing.assert_close(logps_fused * mask, logps_ref * mask, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(grad_h_fused, grad_h_ref, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(grad_w_fused, grad_w_ref, rtol = 1e-5, atol = 1e-5)


def test_mixed_active_adapters_follow_peft_passthrough(monkeypatch):
    dpo_mod, fused_head, _, _, _, _unsloth_gkd_dense_head = _imports(monkeypatch)
    model = _make_peft_mts(tied = False)
    wrapper = model.get_output_embeddings()
    base_linear = wrapper.original_module
    hidden = torch.randn(2, 3, 32)
    dummy_trainer = types.SimpleNamespace()
    # An active adapter without a saved copy sends PEFT to original_module.
    wrapper._active_adapter = ["default", "other"]
    try:
        torch.testing.assert_close(wrapper(hidden), base_linear(hidden))
        assert _unsloth_gkd_dense_head(model) is base_linear
        assert fused_head(model)[0] is base_linear
        assert dpo_mod._output_head(dummy_trainer, model)[1][0] is base_linear.weight
    finally:
        wrapper._active_adapter = "default"
