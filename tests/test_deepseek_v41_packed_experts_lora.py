# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
packed_experts = pytest.importorskip("unsloth_zoo.packed_experts")
cpu_mod = pytest.importorskip("unsloth_zoo.cpu")

from dsv41_native import native_experts_forward  # noqa: E402


@pytest.fixture(autouse = True)
def own_forward():
    """A model loaded by an earlier test puts zoo's MoE backend on the class for the whole process."""
    from unsloth.models.deepseek_v41 import modeling

    experts = modeling._DeepseekV41Experts
    before = dict(vars(experts))
    experts.forward = native_experts_forward(modeling)
    # zoo also reads the marks it left there.
    for name in before:
        if name.startswith(("_unsloth_", "_original_")):
            delattr(experts, name)
    yield
    for name in set(vars(experts)) - set(before):
        delattr(experts, name)
    for name, value in before.items():
        if vars(experts).get(name) is not value:
            setattr(experts, name, value)


def _tiny_config(mxfp4 = False):
    from unsloth.models.deepseek_v41.configuration import DeepseekV41TextConfig

    cfg = DeepseekV41TextConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        moe_intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        head_dim = 16,
        qk_nope_head_dim = 8,
        qk_rope_head_dim = 8,
        v_head_dim = 16,
        kv_lora_rank = 32,
        q_lora_rank = 32,
        o_lora_rank = 32,
        o_groups = 2,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        n_shared_experts = 1,
        first_k_dense_replace = 0,
        sliding_window = 16,
        index_n_heads = 2,
        index_head_dim = 16,
        index_topk = 4,
        compress_ratios = [0, 0],
        kv_source_layer_ids = [],
        index_source_layer_ids = [],
        candidate_source_layer_id = 0,
        engram_layer_ids = (),
        num_nextn_predict_layers = 0,
    )
    if mxfp4:
        cfg.unsloth_experts_format = "mxfp4"
    return cfg


def _build_dense_model(seed = 7):
    from unsloth.models.deepseek_v41.modeling import DeepseekV41TextForCausalLM

    torch.manual_seed(seed)
    model = DeepseekV41TextForCausalLM(_tiny_config(mxfp4 = False)).to(torch.bfloat16)
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                p.normal_(0.0, 0.05)
    model.max_seq_length = 32
    return model


def _dequantized_reference(packed_model):
    from unsloth.models.deepseek_v41.modeling import DeepseekV41TextForCausalLM

    ref = DeepseekV41TextForCausalLM(_tiny_config(mxfp4 = False)).to(torch.bfloat16)
    ref.max_seq_length = 32
    with torch.no_grad():
        ref_params = dict(ref.named_parameters())
        for name, param in packed_model.named_parameters():
            if packed_experts.is_packed_expert_param(param):
                ref_params[name].copy_(param.dequantize(dtype = torch.bfloat16))
            else:
                ref_params[name].copy_(param)
    return ref


def _attach_seeded_lora(model, seed = 19):
    from unsloth_zoo.temporary_patches.moe_utils import patch_param_wrapper_for_moe

    patch_param_wrapper_for_moe()
    torch.manual_seed(seed)
    peft_model = cpu_mod.FastCPUModel.get_peft_model(
        model,
        r = 4,
        lora_alpha = 8,
        use_gradient_checkpointing = False,
    )
    gen = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for name, param in sorted(peft_model.named_parameters()):
            if "lora_A" in name:
                param.copy_(torch.randn(param.shape, generator = gen, dtype = param.dtype) * 0.25)
            elif "lora_B" in name:
                param.copy_(torch.randn(param.shape, generator = gen, dtype = param.dtype) * 0.25)
    return peft_model


def _routed_expert_lora_params(peft_model):
    return [
        (name, param)
        for name, param in sorted(peft_model.named_parameters())
        if ".experts." in name and "shared_experts" not in name and "lora_" in name
    ]


@pytest.mark.parametrize("grouped", ["1", "0", "zoo"])
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8", "fp8_block"])
def test_deepseek_v41_packed_experts_lora_forward_and_grads_match_dense(fmt, grouped, monkeypatch):
    from unsloth.models.deepseek_v41 import modeling as dsv41

    if grouped == "zoo":
        # What a model loaded with Unsloth runs.
        from unsloth_zoo.temporary_patches.deepseek_v41 import patch_deepseek_v41_moe
        patch_deepseek_v41_moe()
        assert dsv41.DeepseekV41Experts.forward.__module__.startswith("unsloth_zoo.")
    else:
        monkeypatch.setenv("UNSLOTH_DSV41_PACKED_GROUPED", grouped)
    model = _build_dense_model()
    if fmt == "mxfp8":
        for _, exp in packed_experts.iter_dense_expert_stacks(model):
            for attr in ("gate_up_proj", "down_proj"):
                exp._parameters[attr] = packed_experts.quantize_experts_mxfp8(
                    exp._parameters[attr].data, dtype = torch.bfloat16, transposed = False
                )
    else:
        replaced = packed_experts.quantize_moe_expert_stacks(model, fmt, dtype = torch.bfloat16)
        assert replaced == 4

    ref_base = _dequantized_reference(model)
    packed_peft = _attach_seeded_lora(model)
    ref_peft = _attach_seeded_lora(ref_base)

    expert_loras = _routed_expert_lora_params(packed_peft)
    ref_expert_loras = dict(_routed_expert_lora_params(ref_peft))
    assert len(expert_loras) == 8

    ids = torch.tensor([[2, 11, 23, 37, 41], [5, 13, 29, 31, 43]])
    packed_peft.eval()
    ref_peft.eval()

    saved_b = [(p, p.detach().clone()) for name, p in expert_loras if "lora_B" in name]
    with torch.no_grad():
        for p, _ in saved_b:
            p.zero_()
        logits_zero = packed_peft(input_ids = ids).logits.float()
        for p, orig in saved_b:
            p.copy_(orig)
        before_grouped = dsv41.DSV41_STATS["experts_packed_grouped"]
        logits_active = packed_peft(input_ids = ids).logits.float()
        logits_ref = ref_peft(input_ids = ids).logits.float()

    used = dsv41.DSV41_STATS["experts_packed_grouped"] > before_grouped
    assert used == (grouped == "1")
    assert (logits_active - logits_zero).abs().max().item() > 1e-4
    torch.testing.assert_close(logits_active, logits_ref, rtol = 2e-2, atol = 2e-2)

    packed_peft.train()
    ref_peft.train()
    packed_loss = packed_peft(input_ids = ids, labels = ids).loss
    ref_loss = ref_peft(input_ids = ids, labels = ids).loss
    packed_loss.backward()
    ref_loss.backward()

    for name, param in expert_loras:
        assert param.grad is not None and param.grad.abs().max().item() > 0, name
        torch.testing.assert_close(
            param.grad.float(), ref_expert_loras[name].grad.float(), rtol = 3e-2, atol = 1e-3
        )


def test_deepseek_v41_mxfp4_finalized_experts_enable_and_train_lora():
    from unsloth.models.deepseek_v41 import modeling as dsv41
    from unsloth.models.deepseek_v41.modeling import DeepseekV41TextForCausalLM

    dense = _build_dense_model(seed = 13)
    mxfp4_model = DeepseekV41TextForCausalLM(_tiny_config(mxfp4 = True)).to(torch.bfloat16)
    mxfp4_model.max_seq_length = 32

    with torch.no_grad():
        dense_sd = dense.state_dict()
        mxfp4_sd = mxfp4_model.state_dict()
        for key in list(mxfp4_sd):
            if key in dense_sd:
                mxfp4_sd[key].copy_(dense_sd[key])
        for layer_idx in range(2):
            src_exp = dense.model.layers[layer_idx].mlp.experts
            for stem in ("gate_up", "down"):
                q = packed_experts.quantize_experts_mxfp4(
                    getattr(src_exp, f"{stem}_proj").data,
                    dtype = torch.bfloat16,
                    transposed = False,
                )
                mxfp4_sd[f"model.layers.{layer_idx}.mlp.experts.{stem}_blocks"].copy_(q.data)
                mxfp4_sd[f"model.layers.{layer_idx}.mlp.experts.{stem}_scales"].copy_(
                    q.mxfp4_scales
                )
        mxfp4_model.load_state_dict(mxfp4_sd, strict = True)

    for module in mxfp4_model.modules():
        if hasattr(module, "finalize_packed"):
            module.finalize_packed()

    exp0 = mxfp4_model.model.layers[0].mlp.experts
    assert getattr(exp0.gate_up_proj, "ds_shape", None) == (4, 128, 64)
    assert getattr(exp0.down_proj, "ds_shape", None) == (4, 64, 64)

    # Reloading raw blocks/scales into a finalized module must keep ds_shape.
    snap = copy.deepcopy(mxfp4_model.state_dict())
    mxfp4_model.load_state_dict(snap, strict = True)
    assert getattr(exp0.gate_up_proj, "ds_shape", None) == (4, 128, 64)
    assert getattr(exp0.down_proj, "ds_shape", None) == (4, 64, 64)

    ref_base = _dequantized_reference(mxfp4_model)
    packed_peft = _attach_seeded_lora(mxfp4_model)
    ref_peft = _attach_seeded_lora(ref_base)

    expert_loras = _routed_expert_lora_params(packed_peft)
    ref_expert_loras = dict(_routed_expert_lora_params(ref_peft))
    assert len(expert_loras) == 8

    ids = torch.tensor([[3, 9, 17, 25], [4, 12, 19, 27]])
    before_grouped = dsv41.DSV41_STATS["experts_packed_grouped"]
    packed_loss = packed_peft(input_ids = ids, labels = ids).loss
    ref_loss = ref_peft(input_ids = ids, labels = ids).loss
    assert dsv41.DSV41_STATS["experts_packed_grouped"] > before_grouped
    torch.testing.assert_close(packed_loss.float(), ref_loss.float(), rtol = 2e-2, atol = 2e-2)

    packed_loss.backward()
    ref_loss.backward()
    for name, param in expert_loras:
        assert param.grad is not None and param.grad.abs().max().item() > 0, name
        torch.testing.assert_close(
            param.grad.float(), ref_expert_loras[name].grad.float(), rtol = 3e-2, atol = 1e-3
        )


def test_deepseek_v41_mixed_dense_and_packed_expert_fallback_applies_stashed_lora():
    model = _build_dense_model(seed = 29)
    # gate_up_proj stays dense so _packed_grouped_linear declines.
    for _, exp in packed_experts.iter_dense_expert_stacks(model):
        exp._parameters["down_proj"] = packed_experts.quantize_experts_nvfp4(
            exp._parameters["down_proj"].data, dtype = torch.bfloat16, transposed = False
        )
    ref_base = _dequantized_reference(model)
    packed_peft = _attach_seeded_lora(model)
    ref_peft = _attach_seeded_lora(ref_base)

    ids = torch.tensor([[1, 6, 15, 22], [7, 14, 18, 30]])
    packed_loss = packed_peft(input_ids = ids, labels = ids).loss
    ref_loss = ref_peft(input_ids = ids, labels = ids).loss
    torch.testing.assert_close(packed_loss.float(), ref_loss.float(), rtol = 2e-2, atol = 2e-2)
    packed_loss.backward()
    ref_loss.backward()

    ref_loras = dict(_routed_expert_lora_params(ref_peft))
    for name, param in _routed_expert_lora_params(packed_peft):
        assert param.grad is not None and param.grad.abs().max().item() > 0, name
        torch.testing.assert_close(
            param.grad.float(), ref_loras[name].grad.float(), rtol = 3e-2, atol = 1e-3
        )
