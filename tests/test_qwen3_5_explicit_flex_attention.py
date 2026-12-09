# SPDX-License-Identifier: AGPL-3.0-or-later
"""attn_implementation="flex_attention" on Qwen3.5 (#22204): transformers leaves
`_supports_flex_attn` unset for qwen3_5, so an explicit request must opt the architecture in,
not only the large-head-dim routing (which a card whose SDPA reaches cuDNN at head_dim 256, or
lacks the shared memory, never takes)."""

import pytest

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models._utils as u

modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")


def _tiny_config():
    from transformers import Qwen3_5Config
    return Qwen3_5Config(
        text_config = dict(
            vocab_size = 128,
            hidden_size = 64,
            intermediate_size = 128,
            num_hidden_layers = 2,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 256,
            layer_types = ["linear_attention", "full_attention"],
            linear_num_key_heads = 2,
            linear_num_value_heads = 2,
            linear_key_head_dim = 16,
            linear_value_head_dim = 16,
        ),
        vision_config = dict(
            depth = 1, hidden_size = 32, intermediate_size = 64, num_heads = 2, out_hidden_size = 64
        ),
    )


@pytest.fixture
def _no_head_dim_preference(monkeypatch):
    # The card the issue hit: head_dim 256 alone does not route to flex.
    monkeypatch.delenv(u._FLEX_LARGE_HEAD_DIM_ENV_VAR, raising = False)
    monkeypatch.delenv("UNSLOTH_ENABLE_FLEX_ATTENTION", raising = False)
    monkeypatch.setattr(u, "_prefers_flex_for_head_dim", lambda config: False)
    monkeypatch.setattr(u, "_flex_attention_gpu_is_supported", lambda: True)
    monkeypatch.delenv("UNSLOTH_FORCE_FLOAT32", raising = False)
    monkeypatch.setattr(u, "_flex_preferred_fits", lambda config, dtype = None: True)
    anchor = modeling.Qwen3_5PreTrainedModel
    had = "_supports_flex_attn" in vars(anchor)
    saved = vars(anchor).get("_supports_flex_attn")
    forced = set(u._FLEX_SUPPORT_FORCED)
    if had:
        delattr(anchor, "_supports_flex_attn")
    u._FLEX_SUPPORT_FORCED.clear()
    yield
    if "_supports_flex_attn" in vars(anchor):
        delattr(anchor, "_supports_flex_attn")
    if had:
        anchor._supports_flex_attn = saved
    u._FLEX_SUPPORT_FORCED.clear()
    u._FLEX_SUPPORT_FORCED.update(forced)


@pytest.mark.parametrize("class_name", ["Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"])
def test_explicit_flex_request_builds_the_model(_no_head_dim_preference, class_name):
    cls = getattr(modeling, class_name)
    config = _tiny_config()
    if class_name == "Qwen3_5ForCausalLM":
        config = config.text_config
    impl = u.resolve_attention_implementation(
        cls, config, requested_attn_implementation = "flex_attention"
    )
    assert impl == "flex_attention"
    # transformers validates the request at init: on main this raised
    # "Qwen3_5ForConditionalGeneration does not support ... flex_attention".
    model = cls._from_config(config, attn_implementation = impl)
    assert model.config._attn_implementation == "flex_attention"


def test_automatic_selection_does_not_opt_in(_no_head_dim_preference):
    cls = modeling.Qwen3_5ForConditionalGeneration
    impl = u.resolve_attention_implementation(cls, _tiny_config())
    assert impl != "flex_attention"
    assert "_supports_flex_attn" not in vars(modeling.Qwen3_5PreTrainedModel)


def test_kill_switch_still_refuses(_no_head_dim_preference, monkeypatch):
    monkeypatch.setenv("UNSLOTH_ENABLE_FLEX_ATTENTION", "0")
    u.resolve_attention_implementation(
        modeling.Qwen3_5ForConditionalGeneration,
        _tiny_config(),
        requested_attn_implementation = "flex_attention",
    )
    assert "_supports_flex_attn" not in vars(modeling.Qwen3_5PreTrainedModel)


def test_explicit_request_does_not_opt_in_other_architectures(_no_head_dim_preference):
    # GIT carries the interface markers but its decoder only takes eager; the class flag would
    # outlive the failed load and route later default loads to flex.
    git = pytest.importorskip("transformers.models.git.modeling_git")
    from transformers import GitConfig

    anchor = git.GitPreTrainedModel
    assert "_supports_flex_attn" not in vars(anchor)
    u.resolve_attention_implementation(
        git.GitForCausalLM, GitConfig(), requested_attn_implementation = "flex_attention"
    )
    assert "_supports_flex_attn" not in vars(anchor)


@pytest.mark.parametrize("blocker", ["dropout", "gpu", "shared_memory"])
def test_explicit_request_that_cannot_run_flex_leaves_the_flag_unset(
    _no_head_dim_preference, monkeypatch, blocker
):
    # transformers must keep refusing at load, not fail on the first training forward.
    config = _tiny_config()
    if blocker == "dropout":
        config.text_config.attention_dropout = 0.1
    elif blocker == "gpu":
        monkeypatch.setattr(u, "_flex_attention_gpu_is_supported", lambda: False)
    else:
        monkeypatch.setattr(u, "_flex_preferred_fits", lambda config, dtype = None: False)
    u.resolve_attention_implementation(
        modeling.Qwen3_5ForConditionalGeneration,
        config,
        requested_attn_implementation = "flex_attention",
    )
    assert "_supports_flex_attn" not in vars(modeling.Qwen3_5PreTrainedModel)


def test_a_blocked_request_keeps_an_earlier_opt_in(_no_head_dim_preference):
    cls = modeling.Qwen3_5ForConditionalGeneration
    u.resolve_attention_implementation(
        cls, _tiny_config(), requested_attn_implementation = "flex_attention"
    )
    assert vars(modeling.Qwen3_5PreTrainedModel).get("_supports_flex_attn") is True
    config = _tiny_config()
    config.text_config.attention_dropout = 0.1
    # The flag the first load set would let transformers accept this one: refused at load instead.
    with pytest.raises(ValueError, match = "flex_attention"):
        u.resolve_attention_implementation(
            cls, config, requested_attn_implementation = "flex_attention"
        )
    assert vars(modeling.Qwen3_5PreTrainedModel).get("_supports_flex_attn") is True


def test_a_shared_memory_refusal_says_why(_no_head_dim_preference, monkeypatch, capsys):
    monkeypatch.setattr(u, "_flex_preferred_fits", lambda config, dtype = None: False)
    u.resolve_attention_implementation(
        modeling.Qwen3_5ForConditionalGeneration,
        _tiny_config(),
        requested_attn_implementation = "flex_attention",
    )
    assert "shared memory" in capsys.readouterr().out


def test_the_shared_memory_message_needs_shared_memory_to_be_the_reason(
    _no_head_dim_preference, monkeypatch, capsys
):
    monkeypatch.setattr(u, "_flex_preferred_fits", lambda config, dtype = None: False)
    monkeypatch.setattr(u, "_flex_attention_gpu_is_supported", lambda: False)
    u.resolve_attention_implementation(
        modeling.Qwen3_5ForConditionalGeneration,
        _tiny_config(),
        requested_attn_implementation = "flex_attention",
    )
    assert "shared memory" not in capsys.readouterr().out


@pytest.mark.parametrize("blocker", ["dropout", "shared_memory"])
def test_a_vision_only_request_ignores_decoder_blockers(
    _no_head_dim_preference, monkeypatch, blocker
):
    config = _tiny_config()
    if blocker == "dropout":
        config.text_config.attention_dropout = 0.1
    else:
        monkeypatch.setattr(u, "_flex_preferred_fits", lambda config, dtype = None: False)
    request = {"": "sdpa", "text_config": "sdpa", "vision_config": "flex_attention"}
    u.resolve_attention_implementation(
        modeling.Qwen3_5ForConditionalGeneration, config, requested_attn_implementation = request
    )
    assert vars(modeling.Qwen3_5PreTrainedModel).get("_supports_flex_attn") is True


def test_a_decoder_mapping_request_is_still_checked(_no_head_dim_preference):
    config = _tiny_config()
    config.text_config.attention_dropout = 0.1
    request = {"": "sdpa", "text_config": "flex_attention"}
    u.resolve_attention_implementation(
        modeling.Qwen3_5ForConditionalGeneration, config, requested_attn_implementation = request
    )
    assert "_supports_flex_attn" not in vars(modeling.Qwen3_5PreTrainedModel)


def test_head_dim_routing_does_not_let_a_refused_request_through(
    _no_head_dim_preference, monkeypatch
):
    monkeypatch.setattr(u, "_prefers_flex_for_head_dim", lambda config: True)
    config = _tiny_config()
    config.text_config.attention_dropout = 0.1
    u.resolve_attention_implementation(
        modeling.Qwen3_5ForConditionalGeneration,
        config,
        requested_attn_implementation = "flex_attention",
    )
    assert "_supports_flex_attn" not in vars(modeling.Qwen3_5PreTrainedModel)


def test_the_kill_switch_refuses_a_vision_only_request_after_an_earlier_load(
    _no_head_dim_preference, monkeypatch
):
    request = {"": "sdpa", "text_config": "sdpa", "vision_config": "flex_attention"}
    cls = modeling.Qwen3_5ForConditionalGeneration
    u.resolve_attention_implementation(cls, _tiny_config(), requested_attn_implementation = request)
    monkeypatch.setenv("UNSLOTH_ENABLE_FLEX_ATTENTION", "0")
    with pytest.raises(ValueError, match = "flex_attention"):
        u.resolve_attention_implementation(
            cls, _tiny_config(), requested_attn_implementation = request
        )


def test_a_nested_decoder_mapping_is_still_checked(_no_head_dim_preference):
    config = _tiny_config()
    config.text_config.attention_dropout = 0.1
    request = {"": "sdpa", "text_config": {"": "flex_attention"}, "vision_config": "flex_attention"}
    u.resolve_attention_implementation(
        modeling.Qwen3_5ForConditionalGeneration, config, requested_attn_implementation = request
    )
    assert "_supports_flex_attn" not in vars(modeling.Qwen3_5PreTrainedModel)


def test_a_nested_decoder_only_mapping_is_an_explicit_request(_no_head_dim_preference):
    request = {"": "sdpa", "text_config": {"": "flex_attention"}}
    assert u.requests_flex_attention(request)
    u.resolve_attention_implementation(
        modeling.Qwen3_5ForConditionalGeneration,
        _tiny_config(),
        requested_attn_implementation = request,
    )
    assert vars(modeling.Qwen3_5PreTrainedModel).get("_supports_flex_attn") is True
