# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util

import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torchao") is None or importlib.util.find_spec("peft") is None,
    reason = "require torchao and peft",
)


def _gpt_oss():
    import transformers

    torch.manual_seed(0)
    cfg = transformers.GptOssConfig(
        vocab_size = 256, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32, num_local_experts = 4,
        num_experts_per_tok = 2, layer_types = ["full_attention"],
    )  # fmt: skip
    return transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype = torch.float32)


def _lora_qat_model(targets = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")):
    import peft
    from unsloth.models._utils import _prepare_model_for_qat

    model = _gpt_oss()
    experts = model.model.layers[0].mlp.experts
    downloaded = {a: getattr(experts, a).detach().clone() for a in ("gate_up_proj", "down_proj")}
    cfg = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj"],
        **({"target_parameters": list(targets)} if targets else {}),
    )  # fmt: skip
    model = peft.get_peft_model(model, cfg)
    with torch.no_grad():
        g = torch.Generator().manual_seed(1)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator = g) * 0.05)
    model = _prepare_model_for_qat(model, "int4")
    wrappers = {m.parameter_name: m for m in model.modules() if type(m).__name__ == "ParamWrapper"}
    return model, wrappers, downloaded


def _owner(wrapper):
    m = wrapper
    while hasattr(m, "base_layer"):
        m = m.base_layer
    return m


def _stats(wrapper):
    from unsloth_zoo.saving_utils import LoraStats

    adapter = "default"
    stats = LoraStats(
        module = wrapper.base_layer,
        lora_A = wrapper.lora_A[adapter].weight.detach(),
        lora_B = wrapper.lora_B[adapter].weight.detach(),
        alpha = wrapper.scaling[adapter],
    )
    stats.parameter_name = wrapper.parameter_name
    return stats


def _trained(wrapper):
    rounded = getattr(_owner(wrapper), wrapper.parameter_name).detach()
    delta = wrapper.get_delta_weight("default").detach()
    if delta.shape != rounded.shape:
        delta = delta.transpose(-2, -1)
    return rounded + delta


def test_the_export_merges_onto_the_rounded_stacks():
    from unsloth_zoo import saving_utils as SU

    model, wrappers, downloaded = _lora_qat_model()
    # The outer down_proj wrapper wraps another wrapper and has no `.module`.
    lora_weights, _ = SU.create_lora_statistics(model, return_state_dict = False)
    stats = {
        s.parameter_name: s for s in lora_weights.values() if getattr(s, "parameter_name", None)
    }
    assert set(stats) == set(wrappers)
    merge = {
        "gate_up_proj": SU._merge_moe_fused_gate_up_expert,
        "down_proj": SU._merge_moe_fused_down_proj_expert,
    }
    for name, wrapper in wrappers.items():
        trained = _trained(wrapper)
        exported = merge[name](
            downloaded[name].clone(), stats[name], torch.float32, is_transposed = True
        )
        assert (downloaded[name] - getattr(_owner(wrapper), name)).abs().max() > 1e-3
        torch.testing.assert_close(exported.cpu(), trained, atol = 1e-5, rtol = 1e-5)


def test_per_expert_checkpoint_tensors_map_onto_the_rounded_stack():
    """Some checkpoints (Qwen3-MoE, DeepSeek) store per-expert Linears in (out, in) layout."""
    from unsloth.models.qat_expert_stacks import (
        _MERGE_BASE_HOOK,
        _round_stack,
        expert_stack_weight_fake_quantizer,
    )
    from torchao.quantization import Int4WeightOnlyConfig

    # Groups of 128: torchao before 0.18 reads no other size.
    quantizer = expert_stack_weight_fake_quantizer(Int4WeightOnlyConfig(group_size = 128))
    E, I, H = 3, 128, 256
    for transposed in (False, True):
        torch.manual_seed(2)
        owner = torch.nn.Module()
        shape = (E, H, 2 * I) if transposed else (E, 2 * I, H)
        owner.gate_up_proj = torch.nn.Parameter(torch.randn(*shape) * 0.05, requires_grad = False)
        owner.down_proj = torch.nn.Parameter(
            torch.randn(*((E, I, H) if transposed else (E, H, I))) * 0.05, requires_grad = False
        )
        downloaded = {a: getattr(owner, a).detach().clone() for a in ("gate_up_proj", "down_proj")}
        for attr in ("gate_up_proj", "down_proj"):
            _round_stack(owner, attr, quantizer, transposed)
        hook = owner.__dict__[_MERGE_BASE_HOOK]
        for e in range(E):
            lin = lambda t: t[e].t() if transposed else t[e]  # noqa: E731
            gu, gu_r = lin(downloaded["gate_up_proj"]), lin(owner.gate_up_proj.detach())
            assert torch.equal(hook("gate_up_proj", gu[:I].clone(), "gate", e), gu_r[:I])
            assert torch.equal(hook("gate_up_proj", gu[I:].clone(), "up", e), gu_r[I:])
            dn, dn_r = lin(downloaded["down_proj"]), lin(owner.down_proj.detach())
            assert torch.equal(hook("down_proj", dn.clone(), "down", e), dn_r)
        assert torch.equal(
            hook("gate_up_proj", downloaded["gate_up_proj"], "gate_up"), owner.gate_up_proj.detach()
        )
        assert hook("other_proj", downloaded["down_proj"], "down") is None


def test_a_checkpoint_layout_it_cannot_match_refuses_the_export():
    from unsloth.models.qat_expert_stacks import _MERGE_BASE_HOOK

    model, wrappers, downloaded = _lora_qat_model()
    hook = _owner(wrappers["gate_up_proj"]).__dict__[_MERGE_BASE_HOOK]
    W = downloaded["gate_up_proj"]
    shuffled = W[:, :, torch.randperm(W.shape[-1], generator = torch.Generator().manual_seed(0))]
    with pytest.raises(RuntimeError, match = "layout"):
        hook("gate_up_proj", shuffled.contiguous(), "gate_up")
    with pytest.raises(RuntimeError, match = "layout"):
        hook("gate_up_proj", W[:, :-1].contiguous(), "gate_up")


def test_an_old_unsloth_zoo_refuses_the_export(monkeypatch):
    from unsloth_zoo import saving_utils as SU
    from unsloth.models.qat_expert_stacks import raise_if_export_cannot_use_trained_stacks

    model, _, _ = _lora_qat_model()
    raise_if_export_cannot_use_trained_stacks(model)
    monkeypatch.delattr(SU, "MERGE_BASE_HOOK", raising = False)
    with pytest.raises(RuntimeError, match = "unsloth_zoo"):
        raise_if_export_cannot_use_trained_stacks(model)
    raise_if_export_cannot_use_trained_stacks(_gpt_oss())


def test_every_training_forward_path_computes_the_rounded_base_plus_delta(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_utils

    model, wrappers, _ = _lora_qat_model()
    model.eval()
    mlp = model.base_model.model.model.layers[0].mlp
    owner = _owner(wrappers["gate_up_proj"])
    x = torch.randn(2, 6, 128, generator = torch.Generator().manual_seed(3))
    trained = {name: _trained(w) for name, w in wrappers.items()}

    with torch.no_grad():
        default = mlp(x)[0]
        monkeypatch.setattr(moe_utils, "_wrapper_uses_separated_moe_lora", lambda *a, **k: False)
        peft_fold = mlp(x)[0]
        monkeypatch.undo()
        for (
            name,
            w,
        ) in wrappers.items():  # the compiled path's fold reads the registered (rounded) parameter
            folded = moe_utils._moe_lora_folded_weight(w, owner._parameters[name], ["default"])
            torch.testing.assert_close(folded, trained[name], atol = 1e-6, rtol = 1e-6)
        saved = {name: owner._parameters[name].data.clone() for name in wrappers}
        try:
            for name in wrappers:
                owner._parameters[name].data.copy_(trained[name])
            with model.disable_adapter():
                reference = mlp(x)[0]
        finally:
            for name in wrappers:
                owner._parameters[name].data.copy_(saved[name])
    torch.testing.assert_close(default, reference, atol = 1e-5, rtol = 1e-5)
    torch.testing.assert_close(peft_fold, reference, atol = 1e-5, rtol = 1e-5)


def test_rounded_stacks_without_an_adapter_warn_and_do_not_need_the_new_zoo(monkeypatch):
    from unsloth_zoo import saving_utils as SU
    from unsloth.models.qat_expert_stacks import raise_if_export_cannot_use_trained_stacks

    model, _, _ = _lora_qat_model(targets = ("mlp.experts.gate_up_proj",))
    with pytest.warns(UserWarning, match = r"1 MoE expert stack\(s\).*experts\.down_proj"):
        raise_if_export_cannot_use_trained_stacks(model)
    attention_only, _, _ = _lora_qat_model(targets = ())
    monkeypatch.delattr(SU, "MERGE_BASE_HOOK", raising = False)
    with pytest.raises(RuntimeError, match = "unsloth_zoo"):
        raise_if_export_cannot_use_trained_stacks(model)
    with pytest.warns(UserWarning, match = r"2 MoE expert stack\(s\)"):
        raise_if_export_cannot_use_trained_stacks(attention_only)


def test_the_layout_check_runs_in_bounded_chunks(monkeypatch):
    from unsloth.models import qat_expert_stacks as qes

    torch.manual_seed(5)
    W = torch.randn(4, 64, 32)
    close, far = W + 0.01 * torch.randn_like(W), W[:, :, torch.randperm(32)]
    for chunk in (1 << 22, 100):
        monkeypatch.setattr(qes, "_GUARD_CHUNK", chunk)
        assert not qes._far_apart(close.to(torch.bfloat16), W)
        assert qes._far_apart(far, W)


def test_a_merged_adapter_is_not_added_twice():
    """After merge_adapter() the stack already holds Q(W) + delta."""
    from unsloth_zoo import saving_utils as SU
    from unsloth.models.qat_expert_stacks import raise_if_export_cannot_use_trained_stacks

    model, wrappers, downloaded = _lora_qat_model()
    trained = {name: _trained(w) for name, w in wrappers.items()}
    rounded = {name: getattr(_owner(w), name).detach().clone() for name, w in wrappers.items()}
    model.merge_adapter()
    assert all(w.merged for w in wrappers.values())
    raise_if_export_cannot_use_trained_stacks(model)
    lora_weights, _ = SU.create_lora_statistics(model, return_state_dict = False)
    stats = {
        s.parameter_name: s for s in lora_weights.values() if getattr(s, "parameter_name", None)
    }
    merge = {
        "gate_up_proj": SU._merge_moe_fused_gate_up_expert,
        "down_proj": SU._merge_moe_fused_down_proj_expert,
    }
    for name, wrapper in wrappers.items():
        hook = _owner(wrapper).__dict__["_unsloth_merge_base"]
        torch.testing.assert_close(
            hook(name, downloaded[name], "fused"), rounded[name], atol = 1e-6, rtol = 1e-6
        )
        exported = merge[name](
            downloaded[name].clone(), stats[name], torch.float32, is_transposed = True
        )
        torch.testing.assert_close(exported.cpu(), trained[name], atol = 1e-5, rtol = 1e-5)
        torch.testing.assert_close(
            getattr(_owner(wrapper), name).detach(), trained[name], atol = 1e-6, rtol = 1e-6
        )


def test_the_merged_adapter_cache_holds_one_stack_and_is_released():
    from unsloth.models import qat_expert_stacks as qes

    model, wrappers, downloaded = _lora_qat_model()
    model.merge_adapter()
    qes.raise_if_export_cannot_use_trained_stacks(model)
    for name, wrapper in wrappers.items():
        _owner(wrapper).__dict__["_unsloth_merge_base"](name, downloaded[name], "fused")
        assert len(qes._UNMERGED) == 1 and qes._UNMERGED["stack"][0][1] == name
    qes.release_export_caches()
    assert not qes._UNMERGED
