# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""_set_generate_param: GenerationConfig fields go on a copy of the caller's generation_config, never beside it."""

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


set_generate_param = _load_function("_set_generate_param", {"copy": copy})


def test_no_generation_config_sets_a_plain_kwarg():
    kwargs = {"pad_token_id": 7}
    set_generate_param(kwargs, "pad_token_id", 99, overwrite = False)
    assert kwargs == {"pad_token_id": 99}


def test_config_unset_field_gets_filled_in_and_set_one_kept():
    for current, expected in ((None, 99), (7, 7)):
        kwargs = {"generation_config": SimpleNamespace(pad_token_id = current)}
        set_generate_param(kwargs, "pad_token_id", 99, overwrite = False)
        assert list(kwargs) == ["generation_config"]
        assert kwargs["generation_config"].pad_token_id == expected


def test_config_field_overwritten_on_a_copy():
    caller = SimpleNamespace(cache_implementation = "static")
    kwargs = {"generation_config": caller}
    set_generate_param(kwargs, "cache_implementation", "dynamic")
    set_generate_param(kwargs, "compile_config", "computed")
    assert list(kwargs) == ["generation_config"]
    assert kwargs["generation_config"].cache_implementation == "dynamic"
    assert kwargs["generation_config"].compile_config == "computed"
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


def test_a_forced_value_beats_a_callers_kwarg():
    caller = SimpleNamespace(cache_implementation = "static")
    kwargs = {"generation_config": caller, "cache_implementation": "static"}
    set_generate_param(kwargs, "cache_implementation", "dynamic", force = True)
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
    set_generate_param(kwargs, "pad_token_id", 2, overwrite = False)
    set_generate_param(kwargs, "cache_implementation", "dynamic", force = True)
    assert list(kwargs) == ["generation_config"]
    merged_config = merged(kwargs)
    assert (merged_config.pad_token_id, merged_config.cache_implementation) == (7, "dynamic")
    assert caller.cache_implementation is None
