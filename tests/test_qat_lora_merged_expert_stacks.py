# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Merged QAT-LoRA on packed MoE expert stacks: with qat_lora_merged = True every training forward computes
Q(W + delta) per stack with straight-through LoRA gradients, the residual follows the optimizer, state dicts hold W,
and the LoRA export writes Q(W + delta) (CPU, tiny gpt-oss)."""

import importlib.util

import pytest
import torch


@pytest.fixture(autouse = True)
def _roomy_host(monkeypatch):
    # The runner's own free RAM must not decide placement here; see tests/_roomy_host.py.
    from tests._roomy_host import pin_roomy_host
    pin_roomy_host(monkeypatch)


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torchao") is None or importlib.util.find_spec("peft") is None,
    reason = "require torchao and peft",
)

STACKS = ("gate_up_proj", "down_proj")


def _gpt_oss(seed = 0):
    import transformers

    torch.manual_seed(seed)
    cfg = transformers.GptOssConfig(
        vocab_size = 256, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32, num_local_experts = 4,
        num_experts_per_tok = 2, layer_types = ["full_attention"],
    )  # fmt: skip
    return transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype = torch.float32)


def _peft(model, **kwargs):
    import peft

    cfg = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj"],
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"], **kwargs,
    )  # fmt: skip
    model = peft.get_peft_model(model, cfg)
    with torch.no_grad():
        g = torch.Generator().manual_seed(1)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator = g) * 0.05)
    return model


def _merged_model(lora_merged = True):
    from unsloth.models._utils import _prepare_model_for_qat

    model = _gpt_oss()
    experts = model.model.layers[0].mlp.experts
    downloaded = {a: getattr(experts, a).detach().clone() for a in STACKS}
    model = _prepare_model_for_qat(_peft(model), "int4", lora_merged = lora_merged)
    wrappers = {m.parameter_name: m for m in model.modules() if type(m).__name__ == "ParamWrapper"}
    return model, wrappers, downloaded, experts


def _state(experts, name):
    from unsloth.models._qat_lora_merged_experts import _PLAN
    return experts.__dict__[_PLAN][name]


def _q_of_merge(experts, wrappers, downloaded):
    """Q(W + delta) from first principles: the stack's own quantizer on the unrounded W plus the adapter's delta."""
    from unsloth.models.qat_expert_stacks import _quantize_stack

    out = {}
    for name, w in wrappers.items():
        st = _state(experts, name)
        delta = w.get_delta_weight("default").detach()
        out[name] = _quantize_stack(
            (downloaded[name] + delta).to(downloaded[name].dtype), st.quantizer, st.transposed
        )
    return out


def _x():
    return torch.randn(2, 6, 128, generator = torch.Generator().manual_seed(3))


def _reference(mlp, experts, stacks, x):
    """The experts forward on `stacks`, with no adapter anywhere: the wrapper chain bypassed."""
    wrapper = mlp.experts
    saved = {n: experts._parameters[n] for n in stacks}
    try:
        mlp.experts = experts
        for n, v in stacks.items():
            experts._parameters[n] = v
        return mlp(x)[0]
    finally:
        mlp.experts = wrapper
        for n, v in saved.items():
            experts._parameters[n] = v


def test_every_training_forward_path_computes_q_of_the_merge(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_utils

    model, wrappers, downloaded, experts = _merged_model()
    model.eval()
    mlp = model.base_model.model.model.layers[0].mlp
    x = _x()
    qm = _q_of_merge(experts, wrappers, downloaded)
    with torch.no_grad():
        reference = _reference(mlp, experts, qm, x)
        default = mlp(x)[0]
        monkeypatch.setattr(moe_utils, "_wrapper_uses_separated_moe_lora", lambda *a, **k: False)
        peft_fold = mlp(x)[0]
        monkeypatch.undo()
        for name, w in wrappers.items():  # the compiled path folds the registered parameter
            folded = moe_utils._moe_lora_folded_weight(w, experts._parameters[name], ["default"])
            torch.testing.assert_close(folded, qm[name], atol = 1e-6, rtol = 0)
            assert (qm[name] - downloaded[name]).abs().max() > 1e-3  # Q moved the merge
    torch.testing.assert_close(default, reference, atol = 1e-5, rtol = 1e-5)
    torch.testing.assert_close(peft_fold, reference, atol = 1e-5, rtol = 1e-5)


def test_lora_gradients_are_the_straight_through_ones():
    """dA, dB: the plain LoRA gradients of the forward on Q(M) + (delta - delta.detach()); dX through Q(M)."""
    model, wrappers, downloaded, experts = _merged_model()
    model.train()
    mlp = model.base_model.model.model.layers[0].mlp
    x = _x().requires_grad_(True)
    G = torch.randn(2, 6, 128, generator = torch.Generator().manual_seed(4))
    factors = [
        p
        for w in wrappers.values()
        for p in (w.lora_A["default"].weight, w.lora_B["default"].weight)
    ]
    (mlp(x)[0] * G).sum().backward()
    got = [p.grad.clone() for p in factors] + [x.grad.clone()]
    for p in factors:
        p.grad = None
    x.grad = None
    qm = _q_of_merge(experts, wrappers, downloaded)
    ste = {}
    for name, w in wrappers.items():
        delta = w.get_delta_weight("default")
        ste[name] = qm[name] + (delta - delta.detach())
    (_reference(mlp, experts, ste, x) * G).sum().backward()
    want = [p.grad for p in factors] + [x.grad]
    for g, w in zip(got, want):
        assert w.abs().max() > 0
        torch.testing.assert_close(g, w, atol = 1e-5, rtol = 1e-4)


def test_an_optimizer_step_refreshes_the_residual_without_touching_the_old_one():
    model, wrappers, downloaded, experts = _merged_model()
    model.train()
    mlp = model.base_model.model.model.layers[0].mlp
    x = _x()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr = 1.0)
    mlp(x)[0].pow(2).mean().backward()
    before = {n: experts._parameters[n] for n in STACKS}
    snapshot = {n: v.detach().clone() for n, v in before.items()}
    opt.step()
    opt.zero_grad()
    with torch.no_grad():
        mlp(x)  # the next forward recomputes R for the updated adapter
    qm = _q_of_merge(experts, wrappers, downloaded)
    for name, w in wrappers.items():
        R = experts._parameters[name]
        assert R is not before[name]
        assert torch.equal(
            before[name], snapshot[name]
        )  # a pending backward keeps the R its forward used
        delta = w.get_delta_weight("default").detach()
        torch.testing.assert_close(R.detach() + delta, qm[name], atol = 1e-6, rtol = 0)
        assert not R.requires_grad
    with torch.no_grad():
        torch.testing.assert_close(mlp(x)[0], _reference(mlp, experts, qm, x), atol = 1e-5, rtol = 1e-5)


def test_a_refresh_under_inference_mode_still_trains_afterwards():
    """The first forward after a step runs under inference_mode (generation): the residual it builds is a normal
    tensor, so the next training forward can save it for backward."""
    model, wrappers, downloaded, experts = _merged_model()
    model.train()
    mlp = model.base_model.model.model.layers[0].mlp
    x = _x()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr = 1.0)
    mlp(x)[0].pow(2).mean().backward()
    opt.step()
    opt.zero_grad()
    with torch.inference_mode():
        mlp(x)
    for name in STACKS:
        assert not experts._parameters[name].is_inference(), name
    x = x.clone().requires_grad_(True)
    mlp(x)[0].pow(2).mean().backward()
    assert x.grad is not None and x.grad.abs().max() > 0


def test_distillation_refuses_merged_expert_stacks_before_changing_them():
    """QAT distillation scores against the 16-bit base, which merged expert stacks replace: refused up front."""
    from unsloth.models._qat_lora_merged_experts import _PLAN
    from unsloth.models._utils import _prepare_model_for_qat

    model = _peft(_gpt_oss())
    experts = model.base_model.model.model.layers[0].mlp.experts.get_base_layer()
    before = {a: getattr(experts, a).detach().clone() for a in STACKS}
    model._unsloth_qat_distill = {"alpha": 0.5}
    with pytest.raises(ValueError, match = "needs the frozen 16-bit weights"):
        _prepare_model_for_qat(model, "int4", lora_merged = True)
    assert _PLAN not in experts.__dict__
    for a in STACKS:
        assert torch.equal(getattr(experts, a).detach(), before[a]), a


def test_a_disabled_adapter_computes_the_rounded_base_and_enabling_it_restores_the_merge():
    from unsloth.models.qat_expert_stacks import _quantize_stack

    model, wrappers, downloaded, experts = _merged_model()
    model.eval()
    mlp = model.base_model.model.model.layers[0].mlp
    x = _x()
    qw = {
        n: _quantize_stack(
            downloaded[n], _state(experts, n).quantizer, _state(experts, n).transposed
        )
        for n in STACKS
    }
    with torch.no_grad():
        with model.disable_adapter():
            off = mlp(x)[0]
        on = mlp(x)[0]
        torch.testing.assert_close(off, _reference(mlp, experts, qw, x), atol = 1e-5, rtol = 1e-5)
        qm = _q_of_merge(experts, wrappers, downloaded)
        torch.testing.assert_close(on, _reference(mlp, experts, qm, x), atol = 1e-5, rtol = 1e-5)


def test_the_state_dict_holds_the_unrounded_weights_and_a_load_refreshes_both():
    model, wrappers, downloaded, experts = _merged_model()
    sd = model.state_dict()
    for name in STACKS:
        (key,) = [
            k
            for k in sd
            if k.endswith("experts.base_layer.base_layer." + name)
            or k.endswith("." + name)
            and "lora" not in k
        ]
        assert torch.equal(sd[key], downloaded[name])
        assert not torch.equal(experts._parameters[name].detach(), downloaded[name])
    # Load other unrounded weights: the master follows, and R is recomputed from it.
    new = {k: (v * 1.5 if k.endswith(STACKS) else v) for k, v in sd.items()}
    model.load_state_dict(new)
    for name, w in wrappers.items():
        st = _state(experts, name)
        assert torch.equal(st.master, downloaded[name] * 1.5)
    scaled = {n: downloaded[n] * 1.5 for n in STACKS}
    qm = _q_of_merge(experts, wrappers, scaled)
    for name, w in wrappers.items():
        delta = w.get_delta_weight("default").detach()
        torch.testing.assert_close(
            experts._parameters[name].detach() + delta, qm[name], atol = 1e-6, rtol = 0
        )


def test_the_export_writes_q_of_the_merge():
    """The zoo merge with the statistics the export builds: W + delta replaced by the trained Q(W + delta)."""
    from unsloth_zoo import saving_utils as SU

    model, wrappers, downloaded, experts = _merged_model()
    lora_weights, _ = SU.create_lora_statistics(model, return_state_dict = False)
    stats = {
        s.parameter_name: s for s in lora_weights.values() if getattr(s, "parameter_name", None)
    }
    assert set(stats) == set(wrappers)
    merge = {
        "gate_up_proj": SU._merge_moe_fused_gate_up_expert,
        "down_proj": SU._merge_moe_fused_down_proj_expert,
    }
    qm = _q_of_merge(experts, wrappers, downloaded)
    for name in wrappers:
        exported = merge[name](
            downloaded[name].clone(), stats[name], torch.float32, is_transposed = True
        )
        assert torch.equal(exported.cpu(), qm[name])
        # Trained forward = residual + delta, within float32 rounding of the export. Zoo merge may use GPU (.cpu()).
        delta = wrappers[name].get_delta_weight("default").detach()
        torch.testing.assert_close(
            (experts._parameters[name].detach() + delta).cpu(), exported.cpu(), atol = 1e-6, rtol = 0
        )


def test_per_expert_checkpoint_tensors_get_their_slice_of_q_of_the_merge():
    from unsloth.models._qat_lora_merged_experts import MERGED_WEIGHT_HOOK

    model, wrappers, downloaded, experts = _merged_model()
    qm = _q_of_merge(experts, wrappers, downloaded)
    hook = experts.__dict__[MERGED_WEIGHT_HOOK]
    I = downloaded["down_proj"].shape[1]
    for e in range(downloaded["gate_up_proj"].shape[0]):
        lin = lambda t: t[e].t()  # noqa: E731  gpt-oss stores (E, in, out)
        merged = {
            n: downloaded[n] + wrappers[n].get_delta_weight("default").detach() for n in STACKS
        }
        gu = lin(merged["gate_up_proj"])
        assert torch.equal(
            hook("gate_up_proj", gu[:I].clone(), "gate", e), lin(qm["gate_up_proj"])[:I]
        )
        assert torch.equal(
            hook("gate_up_proj", gu[I:].clone(), "up", e), lin(qm["gate_up_proj"])[I:]
        )
        assert torch.equal(
            hook("down_proj", lin(merged["down_proj"]).clone(), "down", e), lin(qm["down_proj"])
        )
    assert hook("other_proj", downloaded["down_proj"], "down") is None


def test_a_checkpoint_layout_it_cannot_match_stops_the_export():
    from unsloth_zoo import saving_utils as SU

    model, wrappers, downloaded, experts = _merged_model()
    lora_weights, _ = SU.create_lora_statistics(model, return_state_dict = False)
    stats = {
        s.parameter_name: s for s in lora_weights.values() if getattr(s, "parameter_name", None)
    }
    W = downloaded["gate_up_proj"]
    shuffled = W[:, :, torch.randperm(W.shape[-1], generator = torch.Generator().manual_seed(0))]
    before = dict(SU._MOE_MERGE_STATE)
    with pytest.raises(RuntimeError, match = "layout"):
        SU._merge_moe_fused_gate_up_expert(
            shuffled.contiguous(), stats["gate_up_proj"], torch.float32, is_transposed = True
        )
    # Raised, not recorded as a skipped expert (which would write the checkpoint weight unmerged).
    assert SU._MOE_MERGE_STATE.get("applied") == before.get("applied")
    assert SU._MOE_MERGE_STATE.get("fallback") == before.get("fallback")


def test_an_old_unsloth_zoo_refuses_the_export(monkeypatch):
    from unsloth_zoo import saving_utils as SU
    from unsloth.models.qat_expert_stacks import raise_if_export_cannot_use_trained_stacks

    model, _, _, _ = _merged_model()
    raise_if_export_cannot_use_trained_stacks(model)
    monkeypatch.delattr(SU, "MERGED_WEIGHT_HOOK", raising = False)
    with pytest.raises(RuntimeError, match = "unsloth_zoo"):
        raise_if_export_cannot_use_trained_stacks(model)


def test_quantizing_in_expert_chunks_changes_no_bit(monkeypatch):
    from unsloth.models import _qat_lora_merged_experts as M

    model, wrappers, downloaded, experts = _merged_model()
    st = _state(experts, "gate_up_proj")
    whole = st.quantized("default", residual = True)
    monkeypatch.setattr(M, "_CHUNK", 1)  # one expert per chunk
    assert torch.equal(st.quantized("default", residual = True), whole)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("swapped", [False, True])
def test_the_delta_from_factor_slices_is_the_slice_of_the_whole_delta(
    monkeypatch, grouped, swapped
):
    from unsloth_zoo.temporary_patches import moe_utils
    from unsloth.models import _qat_lora_merged_experts as M

    model, wrappers, downloaded, experts = _merged_model()
    if grouped:
        assert getattr(
            type(wrappers["down_proj"]).get_delta_weight, "_unsloth_moe_layout_patched", False
        )
        monkeypatch.setenv("UNSLOTH_MOE_LORA_B_LAYOUT", "grouped_by_expert")
        monkeypatch.setattr(
            moe_utils, "moe_lora_b_layout_for_wrapper", lambda *a, **k: "grouped_by_expert"
        )
    for name, w in wrappers.items():
        monkeypatch.setattr(w, "_did_swap_in_out_features", swapped)
        assert M._sliceable_delta(w)
        assert M._lora_b_grouped(w, "default") is grouped
        whole = w.get_delta_weight("default").detach()
        assert M._delta_shape(w, "default") == tuple(whole.shape)
        E = whole.shape[0]
        for start, stop in ((0, E), (0, 1), (1, 3), (E - 1, E)):
            assert torch.equal(M._delta_slice(w, "default", start, stop), whole[start:stop]), (
                name,
                start,
            )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_refresh_never_forms_the_whole_delta(monkeypatch, dtype):
    from unsloth.models import _qat_lora_merged_experts as M

    model, wrappers, downloaded, experts = _merged_model()
    model.to(dtype)
    expected = {
        name: (
            _state(experts, name).quantized("default", residual = True),
            _state(experts, name).quantized("default"),
        )
        for name in STACKS
    }
    refusal = M.merged_expert_stack_refusal([wrappers["down_proj"]], experts.down_proj, "down_proj")

    def whole(*args, **kwargs):
        raise AssertionError("the whole (E, d1, d2) delta was formed")

    peft_cls = type(wrappers["down_proj"])
    monkeypatch.setattr(peft_cls, "get_delta_weight", whole)
    monkeypatch.setattr(M, "_sliceable_delta", lambda w: True, raising = False)
    for chunk in (1, M._CHUNK):  # one expert per chunk, then the default
        monkeypatch.setattr(M, "_CHUNK", chunk)
        for name in STACKS:
            st = _state(experts, name)
            assert torch.equal(st.quantized("default", residual = True), expected[name][0])
            assert torch.equal(st.quantized("default"), expected[name][1])
    assert (
        M.merged_expert_stack_refusal([wrappers["down_proj"]], experts.down_proj, "down_proj")
        == refusal
    )


def test_a_foreign_get_delta_weight_override_is_called_whole(monkeypatch):
    from unsloth.models import _qat_lora_merged_experts as M

    model, wrappers, downloaded, experts = _merged_model()
    w = wrappers["down_proj"]
    calls = []
    original = type(w).get_delta_weight

    def custom(self, adapter, *args, **kwargs):
        calls.append(adapter)
        return original(self, adapter, *args, **kwargs) * 2

    monkeypatch.setattr(type(w), "get_delta_weight", custom)
    assert not M._sliceable_delta(w)
    torch.testing.assert_close(M._delta_slice(w, "default", 1, 3), custom(w, "default")[1:3])
    assert calls


def test_unsupported_states_are_refused():
    from unsloth.models._utils import _prepare_model_for_qat

    model = _peft(_gpt_oss())
    import peft

    model.add_adapter(
        "second",
        peft.LoraConfig(
            r = 2,
            target_modules = ["q_proj"],
            target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        ),  # fmt: skip
    )
    with pytest.raises(ValueError, match = "2 adapters; merged QAT-LoRA trains one"):
        _prepare_model_for_qat(model, "int4", lora_merged = True)

    model = _peft(_gpt_oss())
    model.base_model.model.model.layers[0].mlp.experts.get_base_layer().gate_up_proj.requires_grad_(
        True
    )
    with pytest.raises(ValueError, match = "trainable"):
        _prepare_model_for_qat(model, "int4", lora_merged = True)


def _two_adapter_model():
    import peft

    # The second adapter sits on the expert stacks only: q_proj keeps one adapter, which merged mode trains.
    model = _peft(_gpt_oss())
    model.add_adapter(
        "second",
        peft.LoraConfig(
            r = 2,
            target_modules = [],
            target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        ),  # fmt: skip
    )
    return model


def test_auto_mode_falls_back_to_base_only_qat_where_merged_training_cannot_apply():
    from unsloth.models._qat_lora_merged_experts import _PLAN
    from unsloth.models._utils import _prepare_model_for_qat
    from unsloth.models.qat_expert_stacks import _ROUNDED

    model = _two_adapter_model()
    with pytest.warns(UserWarning, match = "QAT trains the base only"):
        model = _prepare_model_for_qat(model, "int4", lora_mode = "auto")
    experts = model.base_model.model.model.layers[0].mlp.experts.get_base_layer()
    assert _PLAN not in experts.__dict__ and set(experts.__dict__[_ROUNDED]) == set(STACKS)


def test_stacks_the_recipe_leaves_unquantized_are_not_refused(monkeypatch):
    import unsloth.models.qat_expert_stacks as stacks
    from unsloth.models._qat_lora_merged_experts import _PLAN
    from unsloth.models._utils import _prepare_model_for_qat

    # No recipe takes the experts: their adapters stay as they are, so their states are never refused.
    monkeypatch.setattr(stacks, "_linear_weight_quantizer", lambda *args, **kwargs: None)
    model = _prepare_model_for_qat(_two_adapter_model(), "int4", lora_merged = True)
    experts = model.base_model.model.model.layers[0].mlp.experts.get_base_layer()
    assert _PLAN not in experts.__dict__ and stacks._ROUNDED not in experts.__dict__


def test_without_merged_mode_the_stacks_are_rounded_in_place_as_before():
    from unsloth.models._qat_lora_merged_experts import MERGED_WEIGHT_HOOK, _PLAN
    from unsloth.models.qat_expert_stacks import _MERGE_BASE_HOOK, _ROUNDED, _quantize_stack

    model, wrappers, downloaded, experts = _merged_model(lora_merged = False)
    assert _PLAN not in experts.__dict__ and MERGED_WEIGHT_HOOK not in experts.__dict__
    assert _MERGE_BASE_HOOK in experts.__dict__
    for name in STACKS:
        q, t, _ = experts.__dict__[_ROUNDED][name]
        assert torch.equal(
            experts._parameters[name].detach(), _quantize_stack(downloaded[name], q, t)
        )


def test_lora_states_peft_would_build_by_hand_are_refused():
    """PEFT's own ParamWrapper refuses dropout, DoRA and lora_bias at construction; a wrapper changed afterwards is
    still refused here rather than trained on a merge it does not compute."""
    from unsloth.models._qat_lora_merged_experts import merged_expert_stack_refusal

    model = _peft(_gpt_oss())
    w = next(
        m
        for m in model.modules()
        if type(m).__name__ == "ParamWrapper" and m.parameter_name == "gate_up_proj"
    )
    p = w.get_base_layer()._parameters["gate_up_proj"]
    assert merged_expert_stack_refusal([w], p, "s") is None
    assert "2 LoRA wrappers" in merged_expert_stack_refusal([w, w], p, "s")
    w.lora_dropout["default"] = torch.nn.Dropout(0.1)
    assert "lora_dropout" in merged_expert_stack_refusal([w], p, "s")
    w.lora_dropout["default"] = torch.nn.Identity()
    w.lora_B["default"].bias = torch.nn.Parameter(torch.zeros(w.lora_B["default"].out_features))
    assert "lora_bias" in merged_expert_stack_refusal([w], p, "s")
    w.lora_B["default"].bias = None
    w.use_dora["default"] = True
    assert "DoRA" in merged_expert_stack_refusal([w], p, "s")
    w.use_dora["default"] = False
    meta = torch.nn.Parameter(torch.empty(p.shape, device = "meta"), requires_grad = False)
    assert "meta" in merged_expert_stack_refusal([w], meta, "s")
    packed = torch.nn.Parameter(torch.zeros(p.shape, dtype = torch.uint8), requires_grad = False)
    assert "packed" in merged_expert_stack_refusal([w], packed, "s")


def test_an_optimizer_that_writes_through_raw_storage_still_refreshes_the_residual():
    """bitsandbytes 8-bit optimizers update the factors in place without bumping their _version: the step count
    keys the residual too."""

    class RawSGD(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})

        @torch.no_grad()
        def step(self, closure = None):
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        p.data.add_(p.grad.data, alpha = -1.0)  # .data: the version counter stays put

    model, wrappers, downloaded, experts = _merged_model()
    model.train()
    mlp = model.base_model.model.model.layers[0].mlp
    x = _x()
    opt = RawSGD([p for p in model.parameters() if p.requires_grad])
    mlp(x)[0].pow(2).mean().backward()
    versions = {n: w.lora_B["default"].weight._version for n, w in wrappers.items()}
    opt.step()
    assert versions == {n: w.lora_B["default"].weight._version for n, w in wrappers.items()}
    with torch.no_grad():
        mlp(x)
    qm = _q_of_merge(experts, wrappers, downloaded)
    for name, w in wrappers.items():
        delta = w.get_delta_weight("default").detach()
        torch.testing.assert_close(
            experts._parameters[name].detach() + delta, qm[name], atol = 1e-6, rtol = 0
        )


def test_merging_right_after_an_optimizer_step_merges_the_updated_adapter():
    """merge_adapter() / merge_and_unload() before the next forward: the merged stack is Q(W + delta_new), not
    R_old + delta_new."""
    for unload in (False, True):
        model, wrappers, downloaded, experts = _merged_model()
        model.train()
        mlp = model.base_model.model.model.layers[0].mlp
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.SGD(params, lr = 1.0)
        mlp(_x())[0].pow(2).mean().backward()
        opt.step()
        qm = _q_of_merge(experts, wrappers, downloaded)
        if unload:
            model = model.merge_and_unload()
        else:
            model.merge_adapter()
        for name in wrappers:
            torch.testing.assert_close(
                experts._parameters[name].detach(), qm[name], atol = 1e-6, rtol = 0
            )


def test_a_light_lora_in_16_bit_merges_to_q_of_the_merge(monkeypatch):
    """The rounding by chance that keeps a light LoRA elsewhere would move these stacks off their trained grid."""
    from unsloth.models import lora_merge

    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising = False)
    lora_merge.patch_peft_lora_merge()
    build = _gpt_oss
    monkeypatch.setitem(globals(), "_gpt_oss", lambda seed = 0: build(seed).to(torch.bfloat16))
    model, wrappers, _, experts = _merged_model()
    with torch.no_grad():
        for w in wrappers.values():
            w.lora_B["default"].weight.mul_(0.002)
    trained = {name: _state(experts, name).quantized("default").clone() for name in wrappers}
    model.merge_and_unload()
    for name, weight in trained.items():
        assert experts._parameters[name].dtype == torch.bfloat16
        assert (experts._parameters[name] != weight).float().mean() < 0.02


def test_an_export_with_the_adapter_disabled_follows_adapter_updates():
    """The export merges the adapter even while it is disabled; its cached Q(W + delta) must follow the adapter."""
    from unsloth.models._qat_lora_merged_experts import MERGED_WEIGHT_HOOK

    model, wrappers, downloaded, experts = _merged_model()
    hook = experts.__dict__[MERGED_WEIGHT_HOOK]
    with model.disable_adapter():
        first = {n: hook._stack(_state(experts, n)).clone() for n in wrappers}
        with torch.no_grad():
            for w in wrappers.values():
                w.lora_B["default"].weight.add_(0.05)
        qm = _q_of_merge(experts, wrappers, downloaded)
        for n in wrappers:
            again = hook._stack(_state(experts, n))
            assert not torch.equal(again, first[n])
            torch.testing.assert_close(again, qm[n], atol = 1e-6, rtol = 0)


def test_an_adapter_named_base_trains_on_q_of_the_merge():
    """The base-only state must not be keyed by a name an adapter can have."""
    import peft
    from unsloth.models._utils import _prepare_model_for_qat
    from unsloth.models.qat_expert_stacks import _quantize_stack

    model = _gpt_oss()
    experts = model.model.layers[0].mlp.experts
    downloaded = {a: getattr(experts, a).detach().clone() for a in STACKS}
    cfg = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj"],
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )  # fmt: skip
    model = peft.get_peft_model(model, cfg, adapter_name = "base")
    with torch.no_grad():
        g = torch.Generator().manual_seed(1)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator = g) * 0.05)
    model = _prepare_model_for_qat(model, "int4", lora_merged = True)
    wrappers = {m.parameter_name: m for m in model.modules() if type(m).__name__ == "ParamWrapper"}
    with torch.no_grad():
        model.base_model.model.model.layers[0].mlp(_x())
    for name, w in wrappers.items():
        st = _state(experts, name)
        delta = w.get_delta_weight("base").detach()
        qm = _quantize_stack(
            (downloaded[name] + delta).to(downloaded[name].dtype), st.quantizer, st.transposed
        )
        torch.testing.assert_close(
            experts._parameters[name].detach() + delta, qm, atol = 1e-6, rtol = 0
        )


def test_merging_while_the_adapter_is_disabled_still_merges_q_of_the_merge():
    model, wrappers, downloaded, experts = _merged_model()
    qm = _q_of_merge(experts, wrappers, downloaded)
    with model.disable_adapter():
        with torch.no_grad():
            model.base_model.model.model.layers[0].mlp(
                _x()
            )  # the forward installs Q(W) for the disabled adapter
        model.merge_and_unload()
    for name in wrappers:
        torch.testing.assert_close(experts._parameters[name].detach(), qm[name], atol = 1e-6, rtol = 0)


def test_unloading_without_merging_restores_the_rounded_base():
    from unsloth.models._qat_lora_merged_experts import MERGED_WEIGHT_HOOK, _MASTER
    from unsloth.models.qat_expert_stacks import _quantize_stack

    model, wrappers, downloaded, experts = _merged_model()
    states = {name: _state(experts, name) for name in wrappers}
    plain = model.unload()
    for name, st in states.items():
        qw = _quantize_stack(downloaded[name], st.quantizer, st.transposed)
        assert torch.equal(experts._parameters[name].detach(), qw)
        assert _MASTER + name not in experts._buffers
    assert MERGED_WEIGHT_HOOK not in experts.__dict__
    sd = {k: v for k, v in plain.state_dict().items() if k.endswith(STACKS)}
    for k, v in sd.items():
        assert torch.equal(v, experts._parameters[k.rsplit(".", 1)[1]].detach())


def test_merge_and_unload_releases_the_master_and_lets_a_new_adapter_merge():
    from unsloth.models._qat_lora_merged_experts import _MASTER, _PLAN, MERGED_WEIGHT_HOOK

    model, wrappers, downloaded, experts = _merged_model()
    qm = _q_of_merge(experts, wrappers, downloaded)
    model.merge_and_unload()
    for name in wrappers:
        torch.testing.assert_close(experts._parameters[name].detach(), qm[name], atol = 1e-6, rtol = 0)
        assert _MASTER + name not in experts._buffers and _MASTER + name not in experts.__dict__
    assert not experts.__dict__.get(_PLAN)
    assert MERGED_WEIGHT_HOOK not in experts.__dict__


def test_the_export_cache_is_bounded_across_the_model_and_released():
    from unsloth.models import _qat_lora_merged_experts as M
    from unsloth.models.qat_expert_stacks import release_export_caches

    model, wrappers, downloaded, experts = _merged_model()
    other_model, other_wrappers, _, other_experts = _merged_model()
    for owner, ws in ((experts, wrappers), (other_experts, other_wrappers)):
        hook = owner.__dict__[M.MERGED_WEIGHT_HOOK]
        for name in ws:
            hook._stack(_state(owner, name))
    assert len(M._EXPORT_CACHE) == 2  # four stacks asked for, two kept in total
    release_export_caches()
    assert not M._EXPORT_CACHE


def test_a_refresh_inside_autocast_builds_the_same_residual():
    """A mixed-precision forward refreshes R inside autocast; the export forms Q(W + delta) outside it. Both must use
    the same delta."""
    model, wrappers, downloaded, experts = _merged_model()
    mlp = model.base_model.model.model.layers[0].mlp
    with torch.no_grad():
        for w in wrappers.values():
            w.lora_B["default"].weight.add_(0.01)
        with torch.autocast("cpu", dtype = torch.bfloat16):
            mlp(_x())
    inside = {n: experts._parameters[n].detach().clone() for n in wrappers}
    for n in wrappers:
        _state(experts, n).refresh(force = True)
        assert torch.equal(experts._parameters[n].detach(), inside[n])
