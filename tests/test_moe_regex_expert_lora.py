# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A regex target_modules naming gate/up/down_proj must reach the routed experts exactly like the
equivalent leaf list, on real (tiny) MoE architectures. Before the fix a regex without an
``mlp``/``experts`` path segment resolved no expert parameters, so only shared-expert Linears
trained, with no warning."""

import copy
import logging
import re

import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

try:
    from tests._tiny_fixture_revisions import REVISIONS as _REVISIONS
except Exception:
    _REVISIONS = {}

TINY_MOE_REPOS = [
    "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
    "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
    "hf-internal-testing/tiny-random-Qwen3NextForCausalLM",
    "trl-internal-testing/tiny-GptOssForCausalLM",
    "hf-internal-testing/tiny-random-MixtralForCausalLM",
]

ALL_LEAVES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
USER_REGEX = (
    r"^(?!.*(visual|vision|mtp)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)
ALTERNATION_REGEX = r".*\.(gate|up|down)_proj"
ATTENTION_ONLY_REGEXES = [
    r".*\.(q_proj|k_proj|v_proj|o_proj)",
    r"^(?!.*(visual|vision)).*\.(q_proj|k_proj|v_proj|o_proj)$",
    r".*self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
]


_MODELS = {}


def _tiny_moe(repo):
    if repo not in _MODELS:
        try:
            config = transformers.AutoConfig.from_pretrained(repo, revision = _REVISIONS.get(repo))
        except Exception as exc:  # offline runner
            pytest.skip(
                reason = f"cannot load the config of {repo} (offline or unknown architecture): {exc}"
            )
        torch.manual_seed(0)
        try:
            _MODELS[repo] = transformers.AutoModelForCausalLM.from_config(config)
        except Exception as exc:
            pytest.skip(
                reason = f"{repo} needs a newer transformers than {transformers.__version__}: {exc}"
            )
    return _MODELS[repo]


def _trainable(model, target_modules, target_parameters):
    config = peft.LoraConfig(
        r = 4,
        lora_alpha = 4,
        target_modules = target_modules,
        target_parameters = target_parameters,
    )
    peft_model = peft.get_peft_model(copy.deepcopy(model), config)
    return sum(p.numel() for p in peft_model.parameters() if p.requires_grad)


@pytest.mark.parametrize("repo", TINY_MOE_REPOS)
def test_regex_naming_mlp_leaves_matches_list(repo):
    from unsloth.models._utils import get_moe_target_parameters

    model = _tiny_moe(repo)
    from_list = get_moe_target_parameters(model, ALL_LEAVES)
    # transformers 4.x keeps Qwen3-MoE / Mixtral experts as per-expert Linears, which PEFT reaches by name.
    per_expert = any(".experts.0." in name for name, _ in model.named_modules())
    assert from_list or per_expert, "list must reach the experts on this architecture"
    assert get_moe_target_parameters(model, USER_REGEX) == from_list
    assert get_moe_target_parameters(model, ALTERNATION_REGEX) == from_list

    # End to end through PEFT: same trainable count as the list.
    list_count = _trainable(model, ALL_LEAVES, from_list)
    regex_count = _trainable(model, USER_REGEX, get_moe_target_parameters(model, USER_REGEX))
    assert regex_count == list_count


@pytest.mark.parametrize("repo", TINY_MOE_REPOS)
@pytest.mark.parametrize("regex", ATTENTION_ONLY_REGEXES)
def test_attention_only_regex_gets_no_expert_lora(repo, regex):
    from unsloth.models._utils import get_moe_target_parameters
    model = _tiny_moe(repo)
    assert get_moe_target_parameters(model, regex) is None


@pytest.mark.parametrize("repo", TINY_MOE_REPOS[:1])
def test_lookahead_exclusion_is_respected(repo):
    from unsloth.models._utils import get_moe_target_parameters

    model = _tiny_moe(repo)
    down_only = get_moe_target_parameters(model, ["down_proj"])
    regex = r"^(?!.*(gate_proj|up_proj)).*\.(q_proj|gate_proj|up_proj|down_proj)$"
    assert get_moe_target_parameters(model, regex) == down_only
    gate_only = get_moe_target_parameters(model, ["gate_proj"])
    assert get_moe_target_parameters(model, r".*\.(q_proj|gate_proj)") == gate_only


@pytest.mark.parametrize("repo", TINY_MOE_REPOS[:1])
def test_default_calls_unchanged(repo):
    from unsloth.models._utils import get_moe_target_parameters

    model = _tiny_moe(repo)
    assert get_moe_target_parameters(model, None) is None
    assert get_moe_target_parameters(model, ["q_proj", "v_proj"]) is None
    assert get_moe_target_parameters(model, "gate_proj") == get_moe_target_parameters(
        model, ["gate_proj"]
    )
    # Path-tagged regexes keep their previous resolution.
    assert get_moe_target_parameters(model, ".*mlp.*proj") == get_moe_target_parameters(
        model, ["gate_proj", "up_proj", "down_proj"]
    )


def test_regex_naming_mlp_leaf_on_attention_path_warns(caplog):
    from unsloth.models import _utils

    model = _tiny_moe(TINY_MOE_REPOS[0])
    with caplog.at_level(logging.WARNING):
        _utils.logger.propagate = True
        assert _utils.get_moe_target_parameters(model, ATTENTION_ONLY_REGEXES[2]) is None
    assert "will NOT be trained" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _utils.get_moe_target_parameters(model, ATTENTION_ONLY_REGEXES[0]) is None
    assert "will NOT be trained" not in caplog.text


@pytest.mark.parametrize("repo", TINY_MOE_REPOS)
def test_layer_scoped_regex_does_not_widen_to_every_layer(repo):
    from unsloth.models._utils import get_moe_target_parameters, get_moe_target_modules
    model = _tiny_moe(repo)
    # Expert target_parameters attach in every layer, so a regex scoped to layer 0 must not reach them.
    for regex in (
        r"^model\.layers\.0\..*\.(gate_proj|down_proj)$",
        r"^(?!.*layers\.0\.).*\.(gate_proj|up_proj|down_proj)$",
    ):
        assert get_moe_target_parameters(model, regex) is None
        assert get_moe_target_modules(model, regex) == []


@pytest.mark.parametrize("repo", TINY_MOE_REPOS)
def test_regex_probes_only_the_loaded_models_paths(repo):
    from unsloth.models._utils import get_moe_target_parameters

    model = _tiny_moe(repo)
    stack = next(
        name.split("layers.")[0] for name, _ in model.named_parameters() if "experts" in name
    )
    # Excluding this model's decoder, or naming another architecture's decoder, reaches no expert.
    other = "language_model.model." if stack != "language_model.model." else "model."
    for regex in (
        rf"^(?!{re.escape(stack)}layers\.).*\.(q_proj|gate_proj|down_proj)$",
        rf"^{re.escape(other)}layers\..*\.(gate_proj|down_proj)$",
    ):
        assert get_moe_target_parameters(model, regex) is None


def test_regex_excluding_the_expert_block_reaches_no_expert():
    from unsloth.models._utils import get_moe_target_parameters

    class _Cfg:
        model_type = "nemotron_h"
        n_routed_experts = 4

    class _NemotronHLike(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg()
            self.up = torch.nn.Parameter(torch.zeros(4, 8, 8))
            self.down = torch.nn.Parameter(torch.zeros(4, 8, 8))

        def named_parameters(self, *args, **kwargs):
            for index in (1, 3):
                yield f"model.layers.{index}.mixer.experts.up_proj", self.up
                yield f"model.layers.{index}.mixer.experts.down_proj", self.down

    model = _NemotronHLike()
    assert get_moe_target_parameters(model, r".*\.(q_proj|up_proj|down_proj)$") == [
        "experts.up_proj",
        "experts.down_proj",
    ]
    # The experts live under mixer: a regex excluding mixer must not train them.
    assert get_moe_target_parameters(model, r"^(?!.*mixer).*\.(q_proj|up_proj|down_proj)$") is None


@pytest.mark.parametrize("repo", TINY_MOE_REPOS)
def test_layer_scoped_regex_warns_only_when_peft_reaches_no_expert(repo, caplog):
    from unsloth.models import _utils

    model = _tiny_moe(repo)
    regex = r"^model\.layers\.0\..*\.(gate_proj|down_proj)$"
    # transformers 4.x per-expert Linears in layer 0 are matched by PEFT directly: no warning there.
    reached = any(
        re.fullmatch(regex, name) for name, _ in model.named_modules() if "experts" in name
    )
    _utils.logger.propagate = True
    with caplog.at_level(logging.WARNING):
        _utils.get_moe_target_parameters(model, regex)
    assert ("will NOT be trained" in caplog.text) == (not reached)
