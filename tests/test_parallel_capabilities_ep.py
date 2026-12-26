# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Expert parallel (UNSLOTH_EP_SIZE) in the registry: its refusals, family eligibility and cells. CPU, meta models."""

import sys
import types

import pytest
import torch

import unsloth  # noqa: F401
from unsloth import parallel_capabilities as caps
from unsloth.parallel_env import ParallelLayout

_ENV = (
    "UNSLOTH_PARALLEL",
    "UNSLOTH_TP_SIZE",
    "UNSLOTH_PP_SIZE",
    "UNSLOTH_CP_SIZE",
    "UNSLOTH_EP_SIZE",
    "UNSLOTH_FSDP2",
    "UNSLOTH_PARALLEL_STRICT",
    "WORLD_SIZE",
)


@pytest.fixture(autouse = True)
def clean_env(monkeypatch):
    from unsloth.models import tp_env

    for key in _ENV:
        monkeypatch.delenv(key, raising = False)
    tp_env._reset_env_layout()
    yield monkeypatch
    tp_env._reset_env_layout()


_SMALL = dict(vocab_size = 128, hidden_size = 64, num_hidden_layers = 2, num_attention_heads = 4)


def _meta(family):
    from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, Qwen3MoeConfig

    if family == "jetmoe":
        config = AutoConfig.for_model("jetmoe")
        for key, value in dict(_SMALL, intermediate_size = 32, num_key_value_heads = 2).items():
            setattr(config, key, value)
    elif family == "llama":
        config = LlamaConfig(**_SMALL, intermediate_size = 32)
    else:
        config = Qwen3MoeConfig(
            **_SMALL,
            intermediate_size = 32,
            num_key_value_heads = 4,
            num_experts = 4,
            num_experts_per_tok = 2,
            moe_intermediate_size = 32,
            head_dim = 16,
        )
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    return model.requires_grad_(False)


def _ep_layout(ep = 2, **kw):
    return ParallelLayout(1, ep, ep, kw.pop("fsdp2", False), ep = ep, **kw)


def _ep_query(**kw):
    base = dict(trainer = "sft", family = "qwen3_moe", moe = True, dp = 2, ep = 2, torch = (2, 13))
    base.update(kw)
    return caps.Query(**base)


def _refusal(query):
    with pytest.raises(NotImplementedError) as info:
        caps.check(query)
    return str(info.value)


def test_ep_with_vllm_is_refused():
    message = _refusal(_ep_query(trainer = "grpo", vllm = True))
    assert message.startswith("Unsloth: ep x vLLM: "), message
    assert "one rank's slice" in message and "fast_inference = False" in message, message
    caps.check(_ep_query(trainer = "grpo"), cells = False)
    caps.check(_ep_query(ep = 1, trainer = "grpo", vllm = True), cells = False)


def test_ep_with_its_expert_parallel_vllm_engine_passes():
    caps.check(_ep_query(trainer = "grpo", vllm = True, vllm_ep = True), cells = False)


@pytest.mark.parametrize(
    "axis",
    [
        dict(tp = 2, fsdp2 = True),
        dict(pp = 2, fsdp2 = True),
        dict(cp = 2, cp_backend = "ulysses", fsdp2 = True),
    ],
    ids = ["tp_fsdp2", "pp_fsdp2", "cp_fsdp2"],
)
def test_ep_with_another_model_axis_is_refused(axis):
    message = _refusal(_ep_query(**axis))
    names = {
        "tp": "ep x tp x cp / fsdp2",
        "pp": "ep x pp x tp / cp / fsdp2",
        "cp": "ep x cp x fsdp2",
    }
    axis_name = names[next(iter(axis))]
    assert message.startswith(f"Unsloth: {axis_name}: "), message
    assert "ep 2" in message, message


def test_ep_with_ulysses_cp_has_a_supported_cell_and_ring_is_refused():
    ulysses = _ep_query(dp = 1, cp = 2, cp_backend = "ulysses", expert_lora = True, mode = "lora")
    status, cell = caps.cell_status(ulysses)
    assert status == "supported" and "x ep_cp" in cell.name, (status, cell)
    message = _refusal(_ep_query(dp = 1, cp = 2, cp_backend = "ring", expert_lora = True, mode = "lora"))
    assert "no supported cell covers it" in message, message


@pytest.mark.parametrize(
    "family, reason",
    [
        ("jetmoe", "its experts forward takes ('layer_input',)"),
        ("llama", "no module has an `experts` child"),
    ],
)
def test_models_ep_cannot_shard_are_refused_by_the_registry(family, reason):
    model = _meta(family)
    query = caps.query_from(_ep_layout(), None, model)
    assert query.ep == 2 and reason in query.ep_blocker, query
    with pytest.raises(NotImplementedError) as info:
        caps.check_layout(_ep_layout(), None, model, types.SimpleNamespace(packing = False))
    message = str(info.value)
    assert message.startswith("Unsloth: ep x model: "), message
    assert reason in message and "Instead: drop ep" in message, message
    assert all(p.is_meta for p in model.parameters())


def test_a_model_ep_shards_is_not_refused_and_no_ep_asks_nothing():
    model = _meta("qwen3_moe")
    caps.check_layout(_ep_layout(), None, model, types.SimpleNamespace(packing = False))
    assert caps.query_from(_ep_layout(), None, model).ep_blocker == ""
    jetmoe = _meta("jetmoe")
    assert caps.query_from(ParallelLayout(1, 2, 2, False), None, jetmoe).ep_blocker == ""


def test_swapped_expert_lora_factors_shard_under_ep_and_stay_replicated_under_tp(monkeypatch):
    # zoo flags Llama4TextExperts (is_transposed) and Qwen3VLMoeTextExperts (transformers 5.x) as training expert
    # LoRA factors swapped against vanilla PEFT's: expert parallel cuts and saves them (gloo parity in
    # test_ep_moe_families_gloo.py), tensor parallel keeps such experts whole.
    from unsloth.models import tp_native

    for family in ("llama4", "qwen3_vl_moe"):
        assert caps._ep_blocker(family, 2) == "", family
        status, cell = caps.cell_status(_ep_query(family = family, expert_lora = True))
        assert status == "supported", (family, status, cell)
        assert (
            cell.parity
            == f"tests/test_ep_moe_families_gloo.py::test_ep_family_matches_one_process[{family}]"
        )
    model = _meta("qwen3_moe")
    block = tp_native.moe_blocks_with_experts(model)[0]
    experts = tp_native._experts_chain(block)[-1]
    if isinstance(experts, torch.nn.ModuleList):
        pytest.skip("transformers 4.x per-expert modules: no fused experts class to flag")
    monkeypatch.setattr(type(experts), "_unsloth_expert_lora_factors_swapped", True, raising = False)
    assert tp_native.expert_shard_problem(block, 2) is None
    assert tp_native.expert_shard_problem(block, 2, packed = False) == "swapped expert LoRA factors"
    assert caps.query_from(_ep_layout(), None, model).ep_blocker == ""
    caps.check_layout(_ep_layout(), None, model, types.SimpleNamespace(packing = False))


def test_family_table_answers_when_only_the_model_type_is_known():
    assert "layer_input" in caps._ep_blocker("jetmoe", 2)
    assert caps._ep_blocker("qwen3_moe", 2) == "" and caps._ep_blocker("jetmoe", 1) == ""
    message = _refusal(_ep_query(family = "jetmoe", ep_blocker = caps._ep_blocker("jetmoe", 2)))
    assert message.startswith("Unsloth: ep x model: "), message


def test_ep_cells_cite_the_gloo_tests_and_leave_dp_cells_alone():
    query = _ep_query(expert_lora = True)
    status, cell = caps.cell_status(query)
    assert (
        status == "supported" and cell.name == "MoE qwen3_moe x lora+experts x aux off x ep"
    ), cell
    assert cell.parity == (
        "tests/test_ep_moe_families_gloo.py::test_ep_family_matches_one_process[qwen3_moe]"
    )
    ddp = caps.cell_status(_ep_query(ep = 1, expert_lora = True))[1]
    assert ddp.name.endswith(" x ddp"), ddp.name
    assert "refused by the ep x model rule" in caps._moe_note("jetmoe", None, False, "ep")
    inkling = caps.cell_status(_ep_query(family = "inkling2", expert_lora = True))[1]
    assert inkling.name == "Inkling 2 x ep" and not inkling.missing(), inkling


def test_trainer_precheck_runs_for_an_ep_only_environment(clean_env):
    from unsloth.models import _utils, tp_env

    clean_env.setenv("UNSLOTH_EP_SIZE", "2")
    clean_env.setenv("WORLD_SIZE", "2")
    assert tp_env.env_layout() is None

    class Trainer:
        def __init__(
            self,
            model = None,
            args = None,
        ):
            pass

    trainer = object.__new__(Trainer)
    args = types.SimpleNamespace(packing = False)
    with pytest.raises(NotImplementedError, match = "ep x model: .*layer_input"):
        _utils._parallel_capabilities_pre(
            trainer, Trainer.__init__, (), {"args": args}, _meta("jetmoe")
        )
    vllm = types.SimpleNamespace(packing = False, use_vllm = True)
    with pytest.raises(NotImplementedError, match = "ep x vLLM"):
        _utils._parallel_capabilities_pre(
            trainer, Trainer.__init__, (), {"args": vllm}, _meta("qwen3_moe")
        )
    _utils._parallel_capabilities_pre(
        trainer, Trainer.__init__, (), {"args": args}, _meta("qwen3_moe")
    )


def test_fast_inference_is_refused_at_load_under_ep(clean_env):
    from unsloth.models import tp_env

    clean_env.setenv("UNSLOTH_EP_SIZE", "2")
    calls = []

    def from_pretrained(
        model_name = None,
        fast_inference = False,
        load_in_4bit = True,
        **kwargs,
    ):
        calls.append(model_name)

    load = tp_env.tensor_parallel_env_load(from_pretrained)
    with pytest.raises(NotImplementedError) as info:
        load("unsloth/Qwen3-30B-A3B", fast_inference = True)
    message = str(info.value)
    assert message.startswith(
        "Unsloth: UNSLOTH_EP_SIZE=2 (expert parallel) does not support vLLM"
    ), message
    assert "fast_inference = False" in message and not calls, message


@pytest.mark.parametrize(
    "kwargs, why",
    [
        (dict(load_in_4bit = True), "only 16-bit"),
        (dict(load_in_4bit = False, load_in_8bit = True), "only 16-bit"),
        (dict(load_in_4bit = False, full_finetuning = True), "only LoRA"),
    ],
    ids = ["4bit", "8bit", "full_finetuning"],
)
def test_fast_inference_under_ep_refuses_outside_the_proven_set(clean_env, kwargs, why):
    from unsloth.models import tp_env

    clean_env.setenv("UNSLOTH_EP_SIZE", "2")
    clean_env.setenv("WORLD_SIZE", "2")
    calls = []

    def from_pretrained(
        model_name = None,
        fast_inference = False,
        load_in_4bit = True,
        **kw,
    ):
        calls.append(model_name)

    load = tp_env.tensor_parallel_env_load(from_pretrained)
    with pytest.raises(NotImplementedError, match = why):
        load("unsloth/Qwen3-30B-A3B", fast_inference = True, **kwargs)
    assert not calls


def test_fast_inference_under_ep_kill_switch_and_replicas(clean_env):
    from unsloth.models import ep_native

    clean_env.setenv("UNSLOTH_EP_SIZE", "2")
    clean_env.setenv("WORLD_SIZE", "2")
    values = dict(fast_inference = True, load_in_4bit = False)
    assert ep_native.ep_vllm_load_problem(values) is None
    ep_native.ep_refuse_fast_inference(values)
    clean_env.setenv("UNSLOTH_EP_VLLM", "0")
    with pytest.raises(NotImplementedError, match = "UNSLOTH_EP_VLLM=0"):
        ep_native.ep_refuse_fast_inference(values)
    clean_env.delenv("UNSLOTH_EP_VLLM")
    clean_env.setenv("WORLD_SIZE", "4")
    with pytest.raises(NotImplementedError, match = "must equal the world size"):
        ep_native.ep_refuse_fast_inference(values)
    assert ep_native.ep_vllm_family_problem("qwen3_moe") is None
    assert "not proven" in ep_native.ep_vllm_family_problem("deepseek_v3")


@pytest.mark.parametrize(
    "family",
    ["qwen3_moe", "qwen2_moe", "qwen3_vl_moe", "qwen3_vl_moe_text", "mixtral", "qwen3_next"],
)
def test_ep_vllm_proven_families_are_admitted(family, monkeypatch):
    from unsloth.models import ep_native
    for name, (_, lacks) in list(ep_native._EP_VLLM_ZOO_FIXES.items()):
        monkeypatch.setitem(ep_native._EP_VLLM_ZOO_FIXES, name, (lambda: True, lacks))
    assert ep_native.ep_vllm_family_problem(family) is None


@pytest.mark.parametrize("family, fix", [("mixtral", "#3110"), ("qwen3_next", "#3113")])
def test_ep_vllm_refuses_family_when_unsloth_zoo_predates_its_fix(family, fix, monkeypatch):
    from unsloth.models import ep_native

    lacks = ep_native._EP_VLLM_ZOO_FIXES[family][1]
    monkeypatch.setitem(ep_native._EP_VLLM_ZOO_FIXES, family, (lambda: False, lacks))
    why = ep_native.ep_vllm_family_problem(family)
    assert why is not None and fix in why and "upgrade unsloth_zoo" in why, why

    def broken():
        raise ImportError("old unsloth_zoo")

    monkeypatch.setitem(ep_native._EP_VLLM_ZOO_FIXES, family, (broken, lacks))
    assert "upgrade unsloth_zoo" in ep_native.ep_vllm_family_problem(family)


def test_ep_vllm_zoo_probes_read_the_fixes(monkeypatch):
    import unsloth_zoo
    from unsloth.models import ep_native

    fixed = types.ModuleType("unsloth_zoo.empty_model")
    fixed._gdn_is_qwen3_next_layout = lambda gdn: True
    fixed.get_model_layer_config = lambda: {
        "standard_layers": ["model.layers.{kk}.block_sparse_moe.gate.weight"]
    }
    old = types.ModuleType("unsloth_zoo.empty_model")
    old.get_model_layer_config = lambda: {"standard_layers": ["model.layers.{kk}.mlp.gate.weight"]}
    for module, expect in ((fixed, True), (old, False)):
        monkeypatch.setitem(sys.modules, "unsloth_zoo.empty_model", module)
        monkeypatch.setattr(unsloth_zoo, "empty_model", module, raising = False)
        assert ep_native._zoo_rebuilds_mixtral_experts() is expect
        assert ep_native._zoo_splits_qwen3_next_gdn() is expect


def test_ep_vllm_vision_admits_only_proven_vision_families():
    from unsloth.models import ep_native

    assert ep_native.ep_vllm_vision_problem("qwen3_vl_moe_text") is None
    for model_type in ("qwen3_5_moe_text", "qwen3_moe", None):
        assert "not proven" in ep_native.ep_vllm_vision_problem(model_type), model_type
    assert "not proven" in ep_native.ep_vllm_family_problem("qwen3_5_moe_text")


@pytest.mark.parametrize(
    "family, reason",
    [
        ("glm4_moe", "not proven"),
        ("gpt_oss", "not proven"),
    ],
)
def test_ep_vllm_unproven_families_name_the_reason(family, reason):
    from unsloth.models import ep_native

    why = ep_native.ep_vllm_family_problem(family)
    assert why is not None and reason in why, why
    assert "without expert parallel as well" in why or "not proven" in why


def _hunyuan_meta():
    """Hunyuan-A13B's layout shrunk: 64 experts, a top-k per layer, a shared expert."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.for_model(
        "hunyuan_v1_moe",
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 16,
        num_hidden_layers = 3,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        num_experts = 64,
        moe_topk = [8, 8, 8],
        num_shared_expert = [1, 1, 1],
    )
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    return model.requires_grad_(False)


def test_hunyuan_v1_moe_is_not_blocked_by_its_default_config():
    """The family table once held hunyuan_v1_moe because its default config has num_experts = 1; a real
    (64-expert) model shards, so only the loaded model's own num_experts decides."""
    assert caps._ep_blocker("hunyuan_v1_moe", 2) == ""
    assert "hunyuan_v1_moe" not in caps._EP_BLOCKED_FAMILIES
    model = _hunyuan_meta()
    # transformers 4.x keeps per-expert modules: they shard as a per-expert list (models/ep_expert_lists.py).
    assert caps._ep_blocker(model, 2) == ""
    caps.check_layout(_ep_layout(), None, model, types.SimpleNamespace(packing = False))
    assert "refused" not in caps._moe_note("hunyuan_v1_moe", "lora", False, "ep")
    assert "refused" not in caps._moe_note("gpt_oss", "qlora", False, "ep")
    assert "refused" not in caps._moe_note("gpt_oss", "lora", False, "ep")


def test_gpt_oss_4bit_is_planned_when_the_experts_split_evenly():
    """load_in_4bit gpt-oss is refused only for an ep not dividing the released expert counts (32, 128)."""
    assert caps._ep_blocker("gpt_oss", 2) == ""
    assert caps._ep_blocker("gpt_oss", 2, load_in_4bit = False) == ""
    for ep in (2, 4, 8):
        assert caps._ep_blocker("gpt_oss", ep, load_in_4bit = True) == "", ep
    assert caps._ep_blocker("gpt_oss", 1, load_in_4bit = True) == ""
    assert caps._ep_blocker("qwen3_moe", 2, load_in_4bit = True) == ""
    assert caps._ep_blocker("gpt_oss", 3, load_in_4bit = False) == ""
    reason = caps._ep_blocker("gpt_oss", 3, load_in_4bit = True)
    assert "per-expert Linear lists" in reason and "32 experts over 3" in reason, reason
    message = _refusal(_ep_query(family = "gpt_oss", mode = "qlora", ep_blocker = reason))
    assert (
        message.startswith("Unsloth: ep x model: ") and "per-expert Linear lists" in message
    ), message
    # The checkpoint's own expert count when the caller read its config (Studio's model facts).
    assert "30 experts over 4" in caps._ep_blocker("gpt_oss", 4, load_in_4bit = True, experts = 30)
    assert caps._ep_blocker("gpt_oss", 3, load_in_4bit = True, experts = 6) == ""
    status, cell = caps.cell_status(_ep_query(family = "gpt_oss", mode = "qlora", attention = "eager"))
    assert status == "supported" and cell.name == "MoE gpt_oss x qlora x aux off x ep", (
        status,
        cell,
    )


def test_gpt_oss_with_zoo_bnb4bit_experts_shards_by_structure():
    """zoo's GptOssExpertsBnb4bit (what every load_in_4bit gpt-oss load installs), built unquantized on meta: its
    per-expert Linear lists now shard (models/ep_expert_lists.py), so the loaded model is not refused."""
    zoo_gpt_oss = pytest.importorskip("unsloth_zoo.temporary_patches.gpt_oss")
    bnb_experts = getattr(zoo_gpt_oss, "GptOssExpertsBnb4bit", None)
    if bnb_experts is None:
        pytest.skip("this unsloth_zoo has no GptOssExpertsBnb4bit")
    import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss
    from transformers import AutoConfig, AutoModelForCausalLM
    from unsloth.models import ep_native

    config = AutoConfig.for_model(
        "gpt_oss",
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 16,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        num_local_experts = 4,
        num_experts_per_tok = 2,
        layer_types = ["full_attention", "full_attention"],
    )
    stock = gpt_oss.GptOssExperts
    try:
        gpt_oss.GptOssExperts = bnb_experts
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config)
    finally:
        gpt_oss.GptOssExperts = stock
    assert type(model.model.layers[0].mlp.experts) is bnb_experts
    assert caps._ep_blocker(model, 2) == ""
    caps.check_layout(_ep_layout(), None, model, types.SimpleNamespace(packing = False))
    ep_native.ep_refuse_per_expert_lists(model)
    # 4 experts over 3 ranks do not split evenly: still refused, with the reason.
    assert "per-expert Linear lists" in caps._ep_blocker(model, 3)
    with torch.device("meta"):
        plain = AutoModelForCausalLM.from_config(config)
    assert caps._ep_blocker(plain, 2) == ""
    ep_native.ep_refuse_per_expert_lists(plain)


@pytest.mark.parametrize(
    "optim",
    ["torch.optim.muon", "othermuon", "torch.optim.adafactor"],
)
@pytest.mark.parametrize(
    "trained",
    [dict(expert_lora = True, mode = "lora"), dict(mode = "full")],
    ids = ["expert_lora", "full"],
)
def test_ep_refuses_whole_parameter_optimizers_on_expert_slices(optim, trained):
    """They would step this rank's expert slice as a whole parameter."""
    message = _refusal(_ep_query(optim = optim, **trained))
    assert message.startswith(
        "Unsloth: ep x optimizer: another library's Muon or torch.optim.Adafactor under expert parallel"
    ), message
    assert "AdamW" in message and "ep 2" in message, message


def test_ep_keeps_adamw_and_muon_without_trainable_experts():
    for optim in (
        "adamw_torch", "adamw_torch_fused", "adamw_8bit", "adamw_4bit_unsloth", "muon", "muon_8bit", "adafactor",
    ):  # fmt: skip
        caps.check(_ep_query(optim = optim, expert_lora = True, mode = "lora"), cells = False)
    # Expert stacks frozen (LoRA on attention / shared layers only): every trained parameter is whole on each rank.
    caps.check(_ep_query(optim = "muon", expert_lora = False, mode = "lora"), cells = False)
    caps.check(_ep_query(optim = "adafactor", expert_lora = False, mode = "lora"), cells = False)
    caps.check(_ep_query(optim = "muon", ep = 1, expert_lora = True, mode = "lora"), cells = False)


def test_ep_refuses_a_prebuilt_muon_on_expert_slices(monkeypatch):
    """Trainer(optimizers = (opt, ...)): check_layout reads only args.optim, so the instance is checked too."""
    model = _meta("qwen3_moe")
    monkeypatch.setattr(caps, "_expert_lora", lambda m: True)
    monkeypatch.setattr(caps, "_mode", lambda m: "lora")
    monkeypatch.setattr(
        caps, "_ep_stacks", lambda m, ep: True
    )  # transformers 4.x qwen3_moe is a list
    Muon = type("UnslothMuon", (torch.optim.SGD,), {})
    params = [torch.nn.Parameter(torch.randn(4, 4))]
    args = types.SimpleNamespace(optim = "adamw_torch", optim_args = None)
    with pytest.raises(NotImplementedError, match = r"^Unsloth: ep x optimizer: "):
        caps.refuse_ep_shard_unaware_optimizer(
            _ep_layout(), None, model, args, Muon(params, lr = 0.1)
        )
    caps.refuse_ep_shard_unaware_optimizer(
        _ep_layout(), None, model, args, torch.optim.AdamW(params)
    )
    caps.refuse_ep_shard_unaware_optimizer(_ep_layout(), None, model, args, None)
    caps.refuse_ep_shard_unaware_optimizer(
        _ep_layout(ep = 1), None, model, args, Muon(params, lr = 0.1)
    )


def test_trainer_precheck_refuses_a_prebuilt_muon_under_ep(clean_env, monkeypatch):
    from unsloth.models import _utils

    clean_env.setenv("UNSLOTH_EP_SIZE", "2")
    clean_env.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(caps, "_expert_lora", lambda m: True)
    monkeypatch.setattr(caps, "_mode", lambda m: "lora")
    monkeypatch.setattr(
        caps, "_ep_stacks", lambda m, ep: True
    )  # transformers 4.x qwen3_moe is a list

    class Trainer:
        def __init__(
            self,
            model = None,
            args = None,
            optimizers = (None, None),
        ):
            pass

    trainer = object.__new__(Trainer)
    args = types.SimpleNamespace(packing = False, optim = "adamw_torch", optim_args = None)
    params = [torch.nn.Parameter(torch.randn(4, 4))]
    Muon = type("UnslothMuon", (torch.optim.SGD,), {})
    model = _meta("qwen3_moe")
    with pytest.raises(NotImplementedError, match = r"^Unsloth: ep x optimizer: "):
        _utils._parallel_capabilities_pre(
            trainer,
            Trainer.__init__,
            (),
            {"args": args, "optimizers": (Muon(params, lr = 0.1), None)},
            model,
        )
    _utils._parallel_capabilities_pre(
        trainer,
        Trainer.__init__,
        (),
        {"args": args, "optimizers": (torch.optim.AdamW(params), None)},
        model,
    )


@pytest.mark.parametrize("positional", [False, True, "varargs"])
def test_ep_optimizer_class_overrides_optim(clean_env, positional):
    from transformers.optimization import Adafactor
    from unsloth.models import _utils

    clean_env.setenv("UNSLOTH_EP_SIZE", "2")
    clean_env.setenv("WORLD_SIZE", "2")
    clean_env.setattr(caps, "_ep_stacks", lambda m, ep: True)
    clean_env.setattr(caps, "_mode", lambda m: "lora")
    clean_env.setattr(caps, "_expert_lora", lambda m: True)
    model = _meta("qwen3_moe")

    class Trainer:
        def __init__(
            self,
            model = None,
            args = None,
            optimizer_cls_and_kwargs = None,
        ):
            pass

    class Wrapped(Trainer):
        def __init__(self, *args, **kwargs):  # no functools.wraps: the signature cannot be read
            super().__init__(*args, **kwargs)

    def check(cls, optim = "adamw_torch"):
        args = types.SimpleNamespace(packing = False, optim = optim, optim_args = None)
        override = (cls, {"lr": 0.01})
        if positional == "varargs":
            trainer, values = Wrapped, (model, args) + (None,) * 9 + (override,)
            call = (values, {})
        else:
            trainer, values = (
                Trainer,
                dict(model = model, args = args, optimizer_cls_and_kwargs = override),
            )
            call = (tuple(values.values()), {}) if positional else ((), values)
        _utils._parallel_capabilities_pre(trainer(), trainer.__init__, *call, model)

    check(Adafactor)
    for cls in (torch.optim.Adafactor, getattr(torch.optim, "Muon", type("Muon", (), {}))):
        with pytest.raises(NotImplementedError, match = r"^Unsloth: ep x optimizer: "):
            check(cls)
    check(torch.optim.AdamW, optim = "adafactor")
    clean_env.setattr(caps, "_expert_lora", lambda m: False)
    check(Adafactor)


@pytest.mark.parametrize("name", ["AsyncGRPO", "AsyncDistillation"])
def test_async_vllm_trainers_count_as_vllm_under_ep_and_tp(name):
    # TRL's async trainers always sync a vLLM server but have no use_vllm, so the vLLM rules missed them.
    trainer = type(f"{name}Trainer", (), {})
    config = type(f"{name}Config", (), {"packing": False})
    for cls, args in ((trainer, types.SimpleNamespace(packing = False)), (None, config())):
        query = caps.query_from(_ep_layout(), cls, _meta("qwen3_moe"), args)
        assert query.vllm and not query.vllm_ep, query
        with pytest.raises(NotImplementedError, match = "ep x vLLM"):
            caps.check_layout(_ep_layout(), cls, _meta("qwen3_moe"), args)
        tp = ParallelLayout(2, 1, 2, False)
        query = caps.query_from(tp, cls, _meta("llama"), args)
        assert query.tp == 2 and query.vllm and not query.vllm_tp, query
        with pytest.raises(NotImplementedError, match = "pp / tp x vLLM"):
            caps.check(query, cells = False)
    plain = caps.query_from(
        _ep_layout(), None, _meta("qwen3_moe"), types.SimpleNamespace(packing = False)
    )
    assert not plain.vllm


def test_ep_with_fsdp2_has_a_supported_cell():
    query = _ep_query(fsdp2 = True, expert_lora = True, mode = "lora")
    status, cell = caps.cell_status(query)
    assert status == "supported" and "ep_fsdp2" in cell.name, (status, cell)
    caps.check(query)


def test_offload_layers_needs_ep_or_fsdp2_alone():
    message = _refusal(_ep_query(fsdp2 = True, block_swap = True))
    assert message.startswith("Unsloth: ep x fsdp2 x memory: "), message
    caps.check(_ep_query(fsdp2 = True, expert_lora = True, mode = "lora"))


def test_shard_model_refuses_offload_layers_under_ep(monkeypatch):
    import torch.nn as nn

    from unsloth.models import fsdp2_native, layout_offload

    model = nn.Linear(2, 2)
    model.__dict__["_unsloth_ep"] = object()
    monkeypatch.setattr(layout_offload, "asked", lambda model: (1, None))
    with pytest.raises(RuntimeError, match = "offload_layers"):
        fsdp2_native.shard_model(model, fsdp2_native.FSDP2Config())
