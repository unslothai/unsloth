# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""_set_generate_param: GenerationConfig fields go on the per-call copy of the caller's generation_config, never beside it."""

import ast
import copy

import pytest
from pathlib import Path
from types import SimpleNamespace


UTILS_PATH = Path(__file__).parents[1] / "unsloth" / "models" / "_utils.py"


def _load_function(name, namespace):
    tree = ast.parse(UTILS_PATH.read_text(encoding = "utf-8"))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(compile(ast.Module(body = [function], type_ignores = []), str(UTILS_PATH), "exec"), namespace)
    return namespace[name]


set_generate_param = _load_function("_set_generate_param", {})
copy_generation_config = _load_function("_copy_generation_config", {"copy": copy})


def test_no_generation_config_sets_a_plain_kwarg():
    kwargs = {"pad_token_id": 7}
    set_generate_param(kwargs, "pad_token_id", 99, keep_config_value = True)
    assert kwargs == {"pad_token_id": 99}


def test_config_unset_field_gets_filled_in_and_set_one_kept():
    for current, expected in ((None, 99), (7, 7)):
        kwargs = {"generation_config": SimpleNamespace(pad_token_id = current)}
        set_generate_param(kwargs, "pad_token_id", 99, keep_config_value = True)
        assert list(kwargs) == ["generation_config"]
        assert kwargs["generation_config"].pad_token_id == expected


def test_config_fields_go_on_one_per_call_copy():
    caller = SimpleNamespace(cache_implementation = "static")
    kwargs = {"generation_config": caller}
    copy_generation_config(kwargs)
    copied = kwargs["generation_config"]
    set_generate_param(kwargs, "cache_implementation", "dynamic")
    set_generate_param(kwargs, "compile_config", "computed")
    assert list(kwargs) == ["generation_config"]
    assert kwargs["generation_config"].cache_implementation == "dynamic"
    assert kwargs["generation_config"].compile_config == "computed"
    assert kwargs["generation_config"] is copied
    assert caller.cache_implementation == "static" and not hasattr(caller, "compile_config")


def test_a_callers_kwarg_next_to_a_config_is_left_alone():
    for name, caller_value in (
        ("pad_token_id", 11),
        ("cache_implementation", None),
        ("disable_compile", False),
    ):
        caller = SimpleNamespace(**{name: "config"})
        kwargs = {"generation_config": caller, name: caller_value}
        set_generate_param(kwargs, name, "ours")
        assert kwargs == {"generation_config": caller, name: caller_value}


def test_override_caller_beats_a_callers_kwarg():
    caller = SimpleNamespace(cache_implementation = "static")
    kwargs = {"generation_config": caller, "cache_implementation": "static"}
    copy_generation_config(kwargs)
    set_generate_param(kwargs, "cache_implementation", "dynamic", override_caller = True)
    assert list(kwargs) == ["generation_config"]
    assert kwargs["generation_config"].cache_implementation == "dynamic"
    assert caller.cache_implementation == "static"


def test_real_generation_config_merge_keeps_caller_and_unsloth_values():
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size = 16,
        hidden_size = 8,
        intermediate_size = 8,
        num_hidden_layers = 1,
        num_attention_heads = 1,
        num_key_value_heads = 1,
    )
    model = transformers.LlamaForCausalLM(config)
    model.generation_config.cache_implementation = "static"
    model.generation_config.disable_compile = True
    model.generation_config.pad_token_id = 5

    def merged(kwargs):
        kwargs = dict(kwargs)
        return model._prepare_generation_config(kwargs.pop("generation_config"), **kwargs)[0]

    for name, caller_value in (("cache_implementation", None), ("disable_compile", False)):
        kwargs = {"generation_config": transformers.GenerationConfig(), name: caller_value}
        set_generate_param(kwargs, name, True if name == "disable_compile" else "static")
        assert getattr(merged(kwargs), name) is caller_value

    caller = transformers.GenerationConfig(pad_token_id = 7)
    kwargs = {"generation_config": caller}
    copy_generation_config(kwargs)
    set_generate_param(kwargs, "pad_token_id", 2, keep_config_value = True)
    set_generate_param(kwargs, "cache_implementation", "dynamic", override_caller = True)
    assert list(kwargs) == ["generation_config"]
    merged_config = merged(kwargs)
    assert (merged_config.pad_token_id, merged_config.cache_implementation) == (7, "dynamic")
    assert caller.cache_implementation is None


def test_no_generation_config_is_left_alone_by_the_copy():
    kwargs = {"pad_token_id": 7}
    copy_generation_config(kwargs)
    assert kwargs == {"pad_token_id": 7}
