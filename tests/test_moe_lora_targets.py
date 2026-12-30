# SPDX-License-Identifier: AGPL-3.0-only
import re
from types import SimpleNamespace

import pytest
import torch


class _ExpertWeights(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.zeros(2, 4, 8))
        self.down_proj = torch.nn.Parameter(torch.zeros(2, 8, 4))


class _Mlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = _ExpertWeights()


class _FakeMoeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_experts = 2, model_type = "qwen3_moe")
        self.mlp = _Mlp()


@pytest.mark.parametrize(
    "target_modules",
    [
        ".*mlp.*proj",
        ".*ffn.*proj",
        r"(?:\bmodel\.layers\.[\d]{1,}\.(?:mlp)\.(?:gate_proj|up_proj|down_proj))",
    ],
)
def test_regex_mlp_targets_discover_moe_parameters(target_modules):
    from unsloth.models._utils import get_moe_target_parameters
    assert get_moe_target_parameters(_FakeMoeModel(), target_modules) == [
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ]


@pytest.mark.parametrize("prefix", ["", "thinker."])
def test_regex_keeps_different_expert_leaves_in_their_own_layers(prefix):
    from unsloth.models._utils import get_moe_target_parameters
    pattern = re.escape(prefix) + (
        r"model\.layers\.(?:0\.mlp\.experts\.(gate_proj|up_proj)|1\.mlp\.experts\.down_proj)"
    )
    assert get_moe_target_parameters(_SharedExpertMoeModel(), pattern, path_prefix = prefix) == [
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.1.mlp.experts.down_proj",
    ]


@pytest.mark.parametrize(
    "suffix, leaves",
    [
        (r"(?:self_attn|mlp)\..*proj", ("gate_up_proj", "down_proj")),
        (r"mlp\.(gate_proj|up_proj|down_proj)", ("gate_up_proj", "down_proj")),
        (r"mlp\.down_proj", ("down_proj",)),
        (r"mlp\.experts\.\d+\.(gate_proj|up_proj)", ("gate_up_proj",)),
        (r"mlp\.experts\..*proj", ("gate_up_proj", "down_proj")),
    ],
)
@pytest.mark.parametrize("prefix", ["", "thinker."])
def test_a_regex_for_one_layer_trains_the_experts_of_that_layer(prefix, suffix, leaves):
    from unsloth.models._utils import get_moe_target_parameters

    pattern = re.escape(prefix) + r"model\.layers\.1\." + suffix
    for model, bank in ((_SharedExpertMoeModel(), "mlp."), (_SiblingExpertMoeModel(), "")):
        assert get_moe_target_parameters(model, pattern, path_prefix = prefix) == [
            f"model.layers.1.{bank}experts.{leaf}" for leaf in leaves
        ]
    whole = pattern.replace(r"layers\.1", r"layers\.\d+")
    assert get_moe_target_parameters(_SharedExpertMoeModel(), whole, path_prefix = prefix) == [
        f"mlp.experts.{leaf}" for leaf in leaves
    ]


@pytest.mark.parametrize(
    "layers, requested",
    [("[12]", [2]), ("[12]", [1, 2]), ("2", [1, 2]), (r"\d+", [2]), (r"\d+", [0, 1, 2])],
)
def test_the_same_layered_regex_again_matches_the_adapter(layers, requested):
    from peft import LoraConfig, get_peft_model
    from transformers import GptOssConfig, GptOssForCausalLM

    from unsloth.models._utils import get_moe_target_parameters
    from unsloth.models.llama import _layered_request_matches_adapter
    from unsloth.models.vision import _regex_targets_as_names, _target_parameters_in_layers

    config = GptOssConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 3,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 8,
        num_local_experts = 4,
        num_experts_per_tok = 2,
        pad_token_id = 0,
    )
    model = GptOssForCausalLM(config)
    pattern = rf"model\.layers\.{layers}\.(?:self_attn|mlp)\..*proj"
    parameters = get_moe_target_parameters(model, pattern)
    lora = LoraConfig(
        r = 2,
        target_modules = _regex_targets_as_names(model, pattern, requested),
        target_parameters = _target_parameters_in_layers(model, parameters, requested),
    )
    wrapped = get_peft_model(model, lora)
    assert _layered_request_matches_adapter(wrapped, pattern, requested)
    assert not _layered_request_matches_adapter(wrapped, pattern, [0])


def test_explicit_dotted_module_target_does_not_discover_moe_parameters():
    from unsloth.models._utils import get_moe_target_parameters
    assert (
        get_moe_target_parameters(
            _FakeMoeModel(),
            "model.layers.0.mlp.shared_expert.down_proj",
        )
        is None
    )


@pytest.mark.parametrize(
    "target_modules",
    [
        # Leaves include gate/up/down but the path is attention-only, so experts are not targeted.
        r"(?:\bmodel\.layers\.[\d]{1,}\.(?:self_attn|attention|attn|mixer)\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj))",
        ".*self_attn.*proj",
        r"model\.layers\.\d+\.(?:mlp|self_attn)\.(?:q_proj|k_proj|v_proj|o_proj)",
    ],
)
def test_attention_only_regex_does_not_discover_moe_parameters(target_modules):
    from unsloth.models._utils import get_moe_target_parameters
    assert get_moe_target_parameters(_FakeMoeModel(), target_modules) is None


def test_single_leaf_regex_targets_only_that_projection():
    from unsloth.models._utils import get_moe_target_parameters
    assert get_moe_target_parameters(_FakeMoeModel(), ".*experts.*down_proj") == [
        "mlp.experts.down_proj",
    ]
    assert get_moe_target_parameters(_FakeMoeModel(), ".*mlp.*gate_proj") == [
        "mlp.experts.gate_up_proj",
    ]


def test_auto_regex_mlp_tag_block_discovers_moe_on_fused_models():
    # On fused-expert models the leaves are attention-only; the mlp tag block signals MLP intent.
    from unsloth.models._utils import get_moe_target_parameters
    both_auto = (
        r"(?:\bmodel\.layers\.[\d]{1,}\."
        r"(?:self_attn|attention|attn|mixer|mlp|feed_forward|ffn|dense|mixer)\."
        r"(?:(?:q_proj|k_proj|v_proj|o_proj)))"
    )
    assert get_moe_target_parameters(_FakeMoeModel(), both_auto) == [
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ]


def test_explicit_attention_only_list_does_not_discover_moe_parameters():
    # Detection uses the original list: get_peft_regex emits an mlp block even for attention-only requests.
    from unsloth.models._utils import get_moe_target_parameters

    attn_only_list = ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert get_moe_target_parameters(_FakeMoeModel(), attn_only_list) is None
    assert get_moe_target_parameters(_FakeMoeModel(), tuple(attn_only_list)) is None

    scoped_regex = (
        r"(?:.*?(?:language|text).*?"
        r"(?:self_attn|attention|attn|mixer|mlp|feed_forward|ffn|dense|mixer).*?"
        r"(?:q_proj|k_proj|v_proj|o_proj))"
    )
    assert get_moe_target_parameters(_FakeMoeModel(), scoped_regex) == [
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ]


def test_frozen_mlp_full_list_does_not_discover_moe_parameters():
    # Detection keys on the scoped regex, or the original gate/up/down leaves would re-enable frozen experts.
    from unsloth.models._utils import (
        _select_moe_detection_targets,
        get_moe_target_parameters,
    )

    original_list = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    scoped_regex = (
        r"(?:.*?(?:language|text).*?"
        r"(?:self_attn|attention|attn|mixer).*?"
        r"(?:q_proj|k_proj|v_proj|o_proj))"
    )
    selected = _select_moe_detection_targets(
        original_list,
        scoped_regex,
        finetune_mlp_modules = False,
        finetune_language_layers = True,
    )
    assert selected is scoped_regex
    assert get_moe_target_parameters(_FakeMoeModel(), selected) is None


def test_frozen_language_full_list_does_not_discover_moe_parameters():
    from unsloth.models._utils import (
        _select_moe_detection_targets,
        get_moe_target_parameters,
    )

    original_list = ["q_proj", "gate_proj", "up_proj", "down_proj"]
    scoped_regex = (
        r"(?:.*?(?:vision|visual|image).*?"
        r"(?:self_attn|attention|attn|mixer).*?"
        r"(?:q_proj|k_proj|v_proj|o_proj))"
    )
    selected = _select_moe_detection_targets(
        original_list,
        scoped_regex,
        finetune_mlp_modules = True,
        finetune_language_layers = False,
    )
    assert selected is scoped_regex
    assert get_moe_target_parameters(_FakeMoeModel(), selected) is None


def test_in_scope_mlp_full_list_still_discovers_moe_parameters():
    from unsloth.models._utils import (
        _select_moe_detection_targets,
        get_moe_target_parameters,
    )

    original_list = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    scoped_regex = r".*self_attn.*proj"  # unused: original list is preferred
    selected = _select_moe_detection_targets(
        original_list,
        scoped_regex,
        finetune_mlp_modules = True,
        finetune_language_layers = True,
    )
    assert selected is original_list
    assert get_moe_target_parameters(_FakeMoeModel(), selected) == [
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ]


def test_attention_only_list_prefers_original_when_in_scope():
    from unsloth.models._utils import (
        _select_moe_detection_targets,
        get_moe_target_parameters,
    )

    attn_only_list = ["q_proj", "k_proj", "v_proj", "o_proj"]
    scoped_regex = (  # carries the spurious mlp block get_peft_regex always adds
        r"(?:.*?(?:language|text).*?"
        r"(?:self_attn|attention|attn|mixer|mlp|feed_forward|ffn|dense).*?"
        r"(?:q_proj|k_proj|v_proj|o_proj))"
    )
    selected = _select_moe_detection_targets(
        attn_only_list,
        scoped_regex,
        finetune_mlp_modules = True,
        finetune_language_layers = True,
    )
    assert selected is attn_only_list
    assert get_moe_target_parameters(_FakeMoeModel(), selected) is None


def test_unfused_expert_parameters_resolve_both_leaves():
    """NemotronH's unfused 3D expert Parameters must resolve both up_proj and down_proj (unsloth#4476)."""
    import torch
    from unsloth.models._utils import get_moe_target_parameters

    class _Cfg:
        model_type = "nemotron_h"
        n_routed_experts = 4

    class _Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg()
            self.up = torch.nn.Parameter(torch.zeros(4, 8, 8))
            self.down = torch.nn.Parameter(torch.zeros(4, 8, 8))

        def named_parameters(self, *args, **kwargs):
            yield "model.layers.1.mixer.experts.up_proj", self.up
            yield "model.layers.1.mixer.experts.down_proj", self.down

    got = get_moe_target_parameters(_Fake(), target_modules = ["up_proj", "down_proj"])
    assert got == ["experts.up_proj", "experts.down_proj"], got


ALL_MLP_LEAVES = ["gate_proj", "up_proj", "down_proj"]


def _unfused_moe_model(leaves = ("gate_proj", "up_proj", "down_proj"), container = "mixer"):
    """`container` picks the experts.* (mixer) or mlp.experts.* spelling."""
    experts = torch.nn.Module()
    for leaf in leaves:
        experts.register_parameter(leaf, torch.nn.Parameter(torch.zeros(4, 8, 8)))
    holder = torch.nn.Module()
    holder.add_module("experts", experts)
    model = torch.nn.Module()
    model.config = SimpleNamespace(n_routed_experts = 4, model_type = "nemotron_h")
    model.add_module(container, holder)
    return model


def _per_expert_submodule_moe_model(num_experts = 2):
    experts = torch.nn.ModuleList()
    for _ in range(num_experts):
        expert = torch.nn.Module()
        for leaf in ALL_MLP_LEAVES:
            expert.add_module(leaf, torch.nn.Linear(8, 8, bias = False))
        experts.append(expert)
    mlp = torch.nn.Module()
    mlp.add_module("experts", experts)
    model = torch.nn.Module()
    model.config = SimpleNamespace(num_experts = num_experts, model_type = "qwen3_moe")
    model.add_module("mlp", mlp)
    return model


def _per_expert_linear_moe_model(num_experts = 2):
    experts = torch.nn.Module()
    experts.add_module(
        "gate_up_projs",
        torch.nn.ModuleList([torch.nn.Linear(8, 16, bias = False) for _ in range(num_experts)]),
    )
    experts.add_module(
        "down_projs",
        torch.nn.ModuleList([torch.nn.Linear(16, 8, bias = False) for _ in range(num_experts)]),
    )
    mlp = torch.nn.Module()
    mlp.add_module("experts", experts)
    model = torch.nn.Module()
    model.config = SimpleNamespace(num_local_experts = num_experts, model_type = "gpt_oss")
    model.add_module("mlp", mlp)
    return model


def _unreachable_moe_model(num_experts = 2):
    """transformers 4.x Mixtral: w1/w2/w3 match no gate/up/down_proj, so the experts go untrained."""
    experts = torch.nn.ModuleList()
    for _ in range(num_experts):
        expert = torch.nn.Module()
        for leaf in ("w1", "w2", "w3"):
            expert.add_module(leaf, torch.nn.Linear(8, 8, bias = False))
        experts.append(expert)
    block = torch.nn.Module()
    block.add_module("experts", experts)
    model = torch.nn.Module()
    model.config = SimpleNamespace(num_local_experts = num_experts, model_type = "mixtral")
    model.add_module("block_sparse_moe", block)
    return model


@pytest.mark.parametrize(
    "container,prefix",
    [("mixer", "experts"), ("mlp", "mlp.experts")],
)
def test_unfused_experts_resolve_every_requested_leaf(container, prefix):
    from unsloth.models._utils import get_moe_target_parameters
    got = get_moe_target_parameters(
        _unfused_moe_model(container = container),
        target_modules = ALL_MLP_LEAVES,
    )
    assert got == [f"{prefix}.gate_proj", f"{prefix}.up_proj", f"{prefix}.down_proj"], got


def test_unfused_experts_honour_a_down_only_request():
    from unsloth.models._utils import get_moe_target_parameters
    got = get_moe_target_parameters(_unfused_moe_model(), target_modules = ["down_proj"])
    assert got == ["experts.down_proj"], got


def test_unfused_experts_honour_a_gate_only_request():
    from unsloth.models._utils import get_moe_target_parameters
    got = get_moe_target_parameters(_unfused_moe_model(), target_modules = ["gate_proj"])
    assert got == ["experts.gate_proj"], got


def test_gate_up_proj_shorthand_expands_to_both_unfused_leaves():
    from unsloth.models._utils import get_moe_target_parameters
    got = get_moe_target_parameters(_unfused_moe_model(), target_modules = ["gate_up_proj"])
    assert got == ["experts.gate_proj", "experts.up_proj"], got


def test_unfused_experts_skip_a_leaf_the_model_does_not_have():
    from unsloth.models._utils import get_moe_target_parameters

    model = _unfused_moe_model(leaves = ("up_proj", "down_proj"))
    got = get_moe_target_parameters(model, target_modules = ALL_MLP_LEAVES)
    assert got == ["experts.up_proj", "experts.down_proj"], got


def test_unfused_experts_are_not_touched_by_an_attention_only_request():
    from unsloth.models._utils import get_moe_target_parameters
    got = get_moe_target_parameters(
        _unfused_moe_model(),
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    assert got is None


def test_fused_layout_is_unchanged_by_the_unfused_fallback():
    from unsloth.models._utils import get_moe_target_parameters
    assert get_moe_target_parameters(_FakeMoeModel(), ALL_MLP_LEAVES) == [
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ]


def _warnings_from(target, *args, **kwargs):
    from unsloth.models import _utils

    records = []
    original = _utils.logger.warning
    _utils.logger.warning = lambda message, *a, **k: records.append(str(message))
    try:
        result = _utils.get_moe_target_parameters(target, *args, **kwargs)
    finally:
        _utils.logger.warning = original
    return result, records


def test_warns_when_no_route_reaches_the_experts():
    result, records = _warnings_from(_unreachable_moe_model(), ALL_MLP_LEAVES)
    assert result is None
    assert len(records) == 1, records
    assert "will NOT be trained" in records[0]


def test_does_not_warn_when_the_unfused_fallback_resolved_the_experts():
    result, records = _warnings_from(_unfused_moe_model(), ALL_MLP_LEAVES)
    assert result == ["experts.gate_proj", "experts.up_proj", "experts.down_proj"]
    assert records == []


def test_does_not_warn_when_an_ordinary_suffix_match_reaches_the_experts():
    """PEFT reaches per-expert submodules by leaf name, so a warning would be a false alarm."""
    result, records = _warnings_from(_per_expert_submodule_moe_model(), ALL_MLP_LEAVES)
    assert result is None
    assert records == []


def test_does_not_warn_for_the_per_expert_linear_layout():
    result, records = _warnings_from(_per_expert_linear_moe_model(), ALL_MLP_LEAVES)
    assert result is None
    assert records == []


def test_does_not_warn_for_an_attention_only_request():
    result, records = _warnings_from(
        _unreachable_moe_model(),
        ["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    assert result is None
    assert records == []


def test_does_not_warn_for_a_non_moe_model():
    plain = torch.nn.Module()
    plain.config = SimpleNamespace(model_type = "llama")
    result, records = _warnings_from(plain, ALL_MLP_LEAVES)
    assert result is None
    assert records == []


def _count_calls(model, method_name):
    calls = []
    original = getattr(model, method_name)

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    setattr(model, method_name, counting)
    return calls


def test_named_parameters_is_walked_once():
    from unsloth.models._utils import get_moe_target_parameters

    model = _unfused_moe_model()
    calls = _count_calls(model, "named_parameters")
    get_moe_target_parameters(model, ALL_MLP_LEAVES)
    assert len(calls) == 1, len(calls)


def _count_module_attribute_calls(name):
    from unsloth.models import _utils

    calls = []
    original = getattr(_utils, name)

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    setattr(_utils, name, counting)
    return calls, lambda: setattr(_utils, name, original)


def test_supplied_module_targets_are_not_recomputed():
    from unsloth.models import _utils

    calls, restore = _count_module_attribute_calls("get_moe_target_modules")
    try:
        result = _utils.get_moe_target_parameters(
            _unreachable_moe_model(),
            ALL_MLP_LEAVES,
            moe_module_targets = ["gate_up_projs.0"],
        )
    finally:
        restore()
    assert result is None
    assert calls == [], len(calls)


def test_module_targets_are_computed_when_the_caller_does_not_supply_them():
    from unsloth.models import _utils

    calls, restore = _count_module_attribute_calls("get_moe_target_modules")
    try:
        result = _utils.get_moe_target_parameters(_unreachable_moe_model(), ALL_MLP_LEAVES)
    finally:
        restore()
    assert result is None
    assert len(calls) == 1, len(calls)


def test_reachability_probe_runs_once_when_module_targets_are_empty():
    from unsloth.models import _utils

    calls, restore = _count_module_attribute_calls("_moe_experts_reachable_by_module_name")
    try:
        result = _utils.get_moe_target_parameters(
            _unreachable_moe_model(),
            ALL_MLP_LEAVES,
            moe_module_targets = [],
        )
    finally:
        restore()
    assert result is None
    assert len(calls) == 1, len(calls)


def test_reachability_probe_is_skipped_when_module_targets_resolved():
    from unsloth.models import _utils

    calls, restore = _count_module_attribute_calls("_moe_experts_reachable_by_module_name")
    try:
        _utils.get_moe_target_parameters(
            _per_expert_linear_moe_model(),
            ALL_MLP_LEAVES,
            moe_module_targets = ["gate_up_projs.0"],
        )
    finally:
        restore()
    assert calls == []


def test_supplied_module_targets_suppress_the_warning():
    model = _per_expert_linear_moe_model()
    result, records = _warnings_from(
        model,
        ALL_MLP_LEAVES,
        moe_module_targets = ["gate_up_projs.0", "gate_up_projs.1"],
    )
    assert result is None
    assert records == []


def _non_mlp_submodule_moe_model(num_experts = 2):
    experts = torch.nn.ModuleList()
    for _ in range(num_experts):
        expert = torch.nn.Module()
        for leaf in ALL_MLP_LEAVES:
            expert.add_module(leaf, torch.nn.Linear(8, 8, bias = False))
        experts.append(expert)
    mixer = torch.nn.Module()
    mixer.add_module("experts", experts)
    model = torch.nn.Module()
    model.config = SimpleNamespace(num_experts = num_experts, model_type = "nemotron_h")
    model.add_module("mixer", mixer)
    return model


def test_a_regex_that_peft_cannot_match_still_warns():
    """PEFT full-matches a str target_modules regex against the whole module path, not just the leaf."""
    result, records = _warnings_from(_non_mlp_submodule_moe_model(), ".*mlp.*down_proj")
    assert result is None
    assert len(records) == 1, records
    assert "will NOT be trained" in records[0]


def test_a_regex_that_peft_does_match_stays_quiet():
    result, records = _warnings_from(_non_mlp_submodule_moe_model(), ".*experts.*down_proj")
    assert result is None
    assert records == []


def test_an_uncompilable_regex_does_not_claim_reachability():
    result, records = _warnings_from(_non_mlp_submodule_moe_model(), ".*mlp.*(down_proj")
    assert result is None
    assert len(records) == 1, records


def test_a_list_target_modules_still_matches_by_suffix():
    result, records = _warnings_from(_non_mlp_submodule_moe_model(), ALL_MLP_LEAVES)
    assert result is None
    assert records == []


@pytest.fixture
def vision(monkeypatch):
    import unsloth  # noqa: F401
    import unsloth.models.vision as vision

    monkeypatch.setattr(vision, "clean_gpu_cache", lambda *a, **k: None)
    monkeypatch.setattr(
        vision.FastBaseModel, "post_patch_model", staticmethod(lambda model, **kwargs: model)
    )
    if not hasattr(torch.cpu, "empty_cache"):
        monkeypatch.setattr(torch.cpu, "empty_cache", lambda: None, raising = False)
    return vision


def _tiny_shared_expert_moe(family):
    transformers = pytest.importorskip("transformers")
    text = dict(
        model_type = f"{family}_text",
        vocab_size = 512,
        hidden_size = 64,
        num_hidden_layers = 4,
        layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        linear_key_head_dim = 16,
        linear_value_head_dim = 16,
        linear_num_key_heads = 2,
        linear_num_value_heads = 4,
        num_experts = 4,
        num_experts_per_tok = 2,
        moe_intermediate_size = 32,
        shared_expert_intermediate_size = 32,
        hc_count = 4,
        hc_lowrank = 8,
        ple_layer_ids = [2],
        ple_embed_dim = 64,
        ngram_vocab_size_base = 100,
        make_ngram_vocab_size_divisible_by = 16,
        split_ngram_parts = 2,
        indexer_n_heads = 2,
        indexer_kv_heads = 1,
        indexer_head_dim = 16,
        indexer_budget = 8,
        indexer_compress_ratio = 4,
        eos_token_id = 1,
        output_gate_type = "sigmoid",
        max_position_embeddings = 512,
        rope_parameters = {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    )
    try:
        config = transformers.AutoConfig.for_model(
            family,
            text_config = text,
            vision_config = {
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 2,
                "out_hidden_size": 64,
            },
        ).text_config
    except (KeyError, ValueError):
        pytest.skip(f"transformers {transformers.__version__} predates {family}")
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(config)
    model.max_seq_length = 64
    return model


def _adapted_expert_parameters(model):
    return sorted(
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and ".experts." in name
    )


@pytest.mark.parametrize("family", ["qwen4_moe", "qwen4_exp"])
@pytest.mark.parametrize(
    "target_modules",
    [None, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]],
)
def test_frozen_mlp_keeps_the_routed_experts_off_lora(vision, family, target_modules):
    kwargs = {} if target_modules is None else {"target_modules": target_modules}
    model = vision.FastBaseModel.get_peft_model(
        _tiny_shared_expert_moe(family),
        r = 4,
        finetune_mlp_modules = False,
        use_gradient_checkpointing = False,
        **kwargs,
    )
    assert any(".lora_A." in name for name, _ in model.named_parameters())
    assert _adapted_expert_parameters(model) == []


@pytest.mark.parametrize("family", ["qwen4_moe", "qwen4_exp"])
def test_default_scope_still_adapts_the_routed_experts(vision, family):
    model = vision.FastBaseModel.get_peft_model(
        _tiny_shared_expert_moe(family), r = 4, use_gradient_checkpointing = False
    )
    assert _adapted_expert_parameters(model)


class _SharedExpert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(4, 8)
        self.up_proj = torch.nn.Linear(4, 8)
        self.down_proj = torch.nn.Linear(8, 4)


class _SharedExpertMlp(_Mlp):
    def __init__(self):
        super().__init__()
        self.shared_expert = _SharedExpert()


class _Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        for leaf in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, leaf, torch.nn.Linear(4, 4))


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attention()
        self.mlp = _SharedExpertMlp()


class _SharedExpertMoeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_experts = 2, model_type = "qwen3_moe")
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_Layer(), _Layer()])


@pytest.mark.parametrize(
    "target_modules",
    [
        r"^(?!.*\.experts\.).*_proj$",
        r"^(?!.*expert).*mlp\.(gate_proj|up_proj|down_proj)$",
        r"^(?!.*\.experts\.).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        r"^(?!.*mlp).*_proj$",
        r".*mlp\.shared_expert\..*proj",
    ],
)
def test_a_regex_that_leaves_the_experts_out_does_not_train_them(target_modules):
    from unsloth.models._utils import get_moe_target_modules, get_moe_target_parameters
    assert get_moe_target_parameters(_SharedExpertMoeModel(), target_modules) is None
    assert get_moe_target_modules(_per_expert_linear_moe_model(), target_modules) == []


@pytest.mark.parametrize(
    "target_modules",
    [
        r".*mlp.*proj",
        r".*(self_attn|mlp)\..*_proj",
        r"^(?!.*visual).*(self_attn|mlp|experts).*_proj$",
        r"^(?!.*shared_experts).*mlp\.(gate_proj|up_proj|down_proj)$",
    ],
)
def test_a_regex_that_reaches_the_experts_still_trains_them(target_modules):
    from unsloth.models._utils import get_moe_target_parameters
    names = get_moe_target_parameters(_SharedExpertMoeModel(), target_modules)
    assert names == ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]


def test_generated_regex_is_not_read_for_experts_once_a_family_is_scoped_off():
    from unsloth_zoo.peft_utils import get_peft_regex
    from unsloth.models._utils import (
        _select_moe_detection_targets,
        get_moe_target_parameters,
    )

    model = _SharedExpertMoeModel()
    regex = get_peft_regex(
        model,
        finetune_vision_layers = False,
        finetune_language_layers = True,
        finetune_attention_modules = True,
        finetune_mlp_modules = False,
    )
    matched = [name for name, _ in model.named_modules() if re.fullmatch(regex, name)]
    assert matched and not any(".mlp." in name for name in matched)
    assert get_moe_target_parameters(model, regex) is None
    for flags in (
        dict(finetune_mlp_modules = False, finetune_language_layers = True),
        dict(finetune_mlp_modules = True, finetune_language_layers = False),
    ):
        selected = _select_moe_detection_targets(None, regex, auto_regex = True, **flags)
        assert selected is None
        assert get_moe_target_parameters(model, selected) is None
    assert _select_moe_detection_targets(None, regex, auto_regex = True) is regex
    assert _select_moe_detection_targets(None, regex, finetune_mlp_modules = False) is regex


@pytest.mark.parametrize(
    "target_modules",
    [
        r".*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))",
        r".*mlp\.shared_experts?\.(gate_proj|up_proj|down_proj)",
    ],
)
def test_shared_expert_scoped_regex_does_not_discover_moe_parameters(target_modules):
    from unsloth.models._utils import get_moe_target_parameters
    assert get_moe_target_parameters(_FakeMoeModel(), target_modules) is None


def test_regex_naming_both_shared_and_routed_experts_still_discovers_them():
    from unsloth.models._utils import get_moe_target_parameters
    assert get_moe_target_parameters(
        _FakeMoeModel(), r".*mlp\.(shared_expert|experts)\.(gate_proj|up_proj|down_proj)"
    ) == ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]


class _SiblingExpertLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Module()
        for leaf in ("gate_proj", "up_proj", "down_proj"):
            setattr(self.mlp, leaf, torch.nn.Linear(4, 4, bias = False))
        self.experts = _ExpertWeights()


class _SiblingExpertMoeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_experts = 2, model_type = "gemma4_text")
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_SiblingExpertLayer(), _SiblingExpertLayer()])


@pytest.mark.parametrize(
    "target_modules",
    [
        r"(?:\bmodel\.layers\.[\d]{1,}\.(?:mlp)\.(?:gate_proj|up_proj|down_proj))",
        r".*\.mlp\.(gate_proj|up_proj|down_proj)",
    ],
)
def test_mlp_regex_still_discovers_sibling_experts(target_modules):
    from unsloth.models._utils import get_moe_target_parameters
    assert get_moe_target_parameters(_SiblingExpertMoeModel(), target_modules) == [
        "experts.gate_up_proj",
        "experts.down_proj",
    ]


def test_shared_expert_regex_does_not_discover_sibling_experts():
    from unsloth.models._utils import get_moe_target_parameters
    assert (
        get_moe_target_parameters(
            _SiblingExpertMoeModel(), r".*mlp\.shared_expert\.(gate_proj|up_proj|down_proj)"
        )
        is None
    )


@pytest.mark.parametrize(
    "target_modules",
    [
        r".*mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)",
        r".*experts\.\d+\.(gate_proj|up_proj|down_proj)",
    ],
)
def test_transformers_4_per_expert_regex_still_discovers_fused_experts(target_modules):
    from unsloth.models._utils import get_moe_target_parameters
    assert get_moe_target_parameters(_FakeMoeModel(), target_modules) == [
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ]
    assert get_moe_target_parameters(_SiblingExpertMoeModel(), target_modules) == [
        "experts.gate_up_proj",
        "experts.down_proj",
    ]


def test_mlp_experts_regex_still_discovers_sibling_experts():
    from unsloth.models._utils import get_moe_target_parameters
    assert get_moe_target_parameters(
        _SiblingExpertMoeModel(), r".*mlp\.experts\.(gate_up_proj|down_proj)"
    ) == ["experts.gate_up_proj", "experts.down_proj"]


@pytest.mark.parametrize(
    "target_modules",
    [
        r"thinker\.model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)",
        r"^thinker\..*\.(q_proj|gate_proj|up_proj|down_proj)$",
    ],
)
def test_text_core_probe_keeps_the_wrapper_prefix(target_modules):
    from unsloth.models._utils import get_moe_target_parameters

    core = _FakeMoeModel()
    core.model = torch.nn.Module()
    core.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
    for layer in core.model.layers:
        layer.mlp = _Mlp()
    del core.mlp
    assert get_moe_target_parameters(core, target_modules) is None
    assert get_moe_target_parameters(core, target_modules, path_prefix = "thinker.") == [
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ]


def _get_peft_model(model, target_modules, monkeypatch, **kwargs):
    from transformers.trainer import Trainer
    from unsloth.models.vision import FastBaseModel

    # from_pretrained patches the trainer, get_peft_model checks that it did.
    def _fast_inner_training_loop(self):
        raise NotImplementedError

    monkeypatch.setattr(Trainer, "_inner_training_loop", _fast_inner_training_loop)
    model.max_seq_length = 32
    return FastBaseModel.get_peft_model(
        model, r = 2, target_modules = target_modules, use_gradient_checkpointing = False, **kwargs
    )


_TINY = dict(
    vocab_size = 128,
    hidden_size = 32,
    moe_intermediate_size = 16,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    num_key_value_heads = 2,
    head_dim = 8,
    num_experts = 4,
)


@pytest.mark.parametrize("target_modules", (None, "all-linear"))
def test_default_targets_train_every_expert_stack(target_modules, monkeypatch):
    """Zaya's only gate/up/down_proj Linear is the router's down_proj."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "ZayaForCausalLM"):
        pytest.skip(reason = "Zaya needs a newer transformers than the oldest one supported")
    model = transformers.ZayaForCausalLM(transformers.ZayaConfig(router_hidden_size = 8, **_TINY))
    model = _get_peft_model(model, target_modules, monkeypatch)
    wrapped = {
        module.parameter_name for module in model.modules() if hasattr(module, "parameter_name")
    }
    assert wrapped == {"gate_up_proj", "down_proj"}


@pytest.mark.parametrize("target_modules", (None, "all-linear"))
def test_default_targets_warn_only_when_the_experts_stay_frozen(target_modules, monkeypatch):
    """transformers 4.x has one Linear per expert, which the default regex skips."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    from unsloth.models import _utils

    records = []
    monkeypatch.setattr(_utils.logger, "warning", lambda message, *a, **k: records.append(message))
    model = Qwen3MoeForCausalLM(Qwen3MoeConfig(intermediate_size = 32, **_TINY))
    model = _get_peft_model(model, target_modules, monkeypatch)
    trained = any(
        "experts" in name for name, param in model.named_parameters() if param.requires_grad
    )
    assert any("will NOT be trained" in message for message in records) is not trained


def _stacked_moe(name):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, f"{name}ForCausalLM"):
        pytest.skip(reason = f"{name} needs a newer transformers than the oldest one supported")
    sizes = dict(_TINY, intermediate_size = 16, num_local_experts = 4, num_experts_per_tok = 2)
    config = getattr(transformers, f"{name}Config")(pad_token_id = 0, **sizes)
    torch.manual_seed(0)
    return getattr(transformers, f"{name}ForCausalLM")(config)


_MLP_LEAVES = ["gate_proj", "up_proj", "down_proj"]
_STACKED = ["GptOss", "Qwen3Moe", "Qwen2Moe", "Olmoe", "Mixtral"]


@pytest.mark.parametrize("name", _STACKED)
@pytest.mark.parametrize(
    "target_modules, off",
    [
        (None, "finetune_attention_modules"),
        (_MLP_LEAVES, "finetune_attention_modules"),
        (_MLP_LEAVES, "finetune_vision_layers"),
        (["q_proj", *_MLP_LEAVES], "finetune_attention_modules"),
    ],
)
def test_a_request_for_the_mlp_alone_trains_the_experts(name, target_modules, off, monkeypatch):
    model = _stacked_moe(name)
    if name == "Mixtral" and target_modules and any(".w1" in n for n, _ in model.named_modules()):
        pytest.skip(reason = "Transformers 4 names Mixtral's expert layers w1, w2 and w3")
    model = _get_peft_model(model, target_modules, monkeypatch, **{off: False})
    trained = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trained and all(".mlp." in n or ".block_sparse_moe." in n for n in trained), trained
    ids = torch.randint(1, 100, (2, 12))
    model(input_ids = ids, labels = ids).loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if ".lora_B." in n}
    assert any(".experts." in n or ".shared_expert." in n for n in grads)
    assert any(g is not None and g.any() for g in grads.values())
    if name == "GptOss":
        assert len(grads) == 4


@pytest.mark.parametrize("name", ["GptOss", "Qwen3Moe"])
@pytest.mark.parametrize("target_modules", [None, _MLP_LEAVES])
@pytest.mark.parametrize("layers", [{"finetune_last_n_layers": 1}, {"layers_to_transform": [1]}])
def test_expert_only_requests_keep_their_layers(name, target_modules, layers, monkeypatch):
    model = _get_peft_model(
        _stacked_moe(name), target_modules, monkeypatch, finetune_attention_modules = False, **layers
    )
    trained = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trained and all(".layers.1.mlp.experts." in n for n in trained), trained


@pytest.mark.parametrize("name", ["GptOss", "Qwen3Moe"])
def test_a_layer_that_does_not_exist_still_stops(name, monkeypatch):
    with pytest.raises(RuntimeError, match = "No layers to finetune"):
        _get_peft_model(
            _stacked_moe(name),
            None,
            monkeypatch,
            finetune_attention_modules = False,
            layers_to_transform = [99],
        )


@pytest.mark.parametrize(
    "target_modules, off",
    [
        (None, "finetune_mlp_modules"),
        (None, "finetune_language_layers"),
        (_MLP_LEAVES, "finetune_language_layers"),
        (["q_proj", "v_proj"], None),
        (["up_porj"], None),
    ],
)
def test_nothing_to_train_still_stops(target_modules, off, monkeypatch):
    flags = {off: False} if off else {}
    with pytest.raises(RuntimeError, match = "No (layers|modules) to finetune"):
        _get_peft_model(
            _stacked_moe("GptOss"),
            target_modules,
            monkeypatch,
            finetune_attention_modules = False,
            **flags,
        )


def _split_expert_gpt_oss(layers = 3):
    """GPT-OSS with one Linear per expert, as its bnb-4bit checkpoints load."""
    from transformers import GptOssConfig, GptOssForCausalLM

    config = GptOssConfig(
        vocab_size = 64,
        hidden_size = 8,
        intermediate_size = 16,
        num_hidden_layers = layers,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 4,
        num_local_experts = 2,
        num_experts_per_tok = 2,
        pad_token_id = 0,
    )
    model = GptOssForCausalLM(config)
    for layer in model.model.layers:
        layer.mlp.experts = _per_expert_linear_moe_model().mlp.experts
    model.max_seq_length = 64
    model._saved_temp_tokenizer = None
    return model


@pytest.mark.parametrize(
    "regex, expected",
    [
        (r"model\.layers\.1\.(?:self_attn|mlp)\..*proj", {(1, "gate_up"), (1, "down")}),
        (
            r"model\.layers\.[12]\.mlp\..*proj(?:s\.\d+)?",
            {(i, j) for i in (1, 2) for j in ("gate_up", "down")},
        ),
        (r"model\.layers\.(?:0\.mlp\.up_proj|2\.mlp\.down_proj)", {(0, "gate_up"), (2, "down")}),
        (
            r".*mlp\.(?:gate_proj|up_proj|down_proj)",
            {(i, j) for i in range(3) for j in ("gate_up", "down")},
        ),
    ],
    ids = ["one layer", "matches the experts itself", "leaf by layer", "every layer"],
)
def test_a_regex_for_some_layers_leaves_the_other_split_experts_alone(monkeypatch, regex, expected):
    from transformers.trainer import Trainer
    from unsloth.models.vision import FastBaseModel

    def _fast_inner_training_loop(*args, **kwargs):
        raise AssertionError

    # Loading a checkpoint patches the trainer; this model is built from a config.
    monkeypatch.setattr(Trainer, "_inner_training_loop", _fast_inner_training_loop)
    model = FastBaseModel.get_peft_model(
        _split_expert_gpt_oss(), r = 2, target_modules = regex, use_gradient_checkpointing = False
    )
    found = {
        re.search(r"layers\.(\d+)\.mlp\.experts\.(\w+)_projs\.(\d+)\.lora_A", name)
        for name, _ in model.named_parameters()
        if "experts" in name and "lora_A" in name
    }
    assert {(int(m[1]), m[2], int(m[3])) for m in found} == {
        (layer, leaf, expert) for layer, leaf in expected for expert in range(2)
    }
