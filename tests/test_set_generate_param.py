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
    kwargs = {}
    set_generate_param(kwargs, "pad_token_id", 99)
    assert kwargs == {"pad_token_id": 99}


def test_no_generation_config_overwrite_false_still_sets_the_kwarg():
    kwargs = {"pad_token_id": 7}
    set_generate_param(kwargs, "pad_token_id", 99, overwrite = False)
    assert kwargs == {"pad_token_id": 99}


def test_config_present_unset_field_gets_filled_in():
    generation_config = SimpleNamespace(pad_token_id = None)
    kwargs = {"generation_config": generation_config}
    set_generate_param(kwargs, "pad_token_id", 99, overwrite = False)
    assert "pad_token_id" not in kwargs
    assert kwargs["generation_config"].pad_token_id == 99


def test_config_present_already_set_field_is_preserved_when_not_overwriting():
    generation_config = SimpleNamespace(pad_token_id = 7)
    kwargs = {"generation_config": generation_config}
    set_generate_param(kwargs, "pad_token_id", 99, overwrite = False)
    assert "pad_token_id" not in kwargs
    assert kwargs["generation_config"].pad_token_id == 7


def test_config_present_default_overwrite_forces_the_value():
    generation_config = SimpleNamespace(cache_implementation = "static")
    kwargs = {"generation_config": generation_config}
    set_generate_param(kwargs, "cache_implementation", "dynamic")
    assert "cache_implementation" not in kwargs
    assert kwargs["generation_config"].cache_implementation == "dynamic"


def test_no_leftover_kwarg_is_ever_left_alongside_an_explicit_config():
    for overwrite in (True, False):
        generation_config = SimpleNamespace(compile_config = None)
        kwargs = {"generation_config": generation_config, "compile_config": "stale"}
        set_generate_param(kwargs, "compile_config", "computed", overwrite = overwrite)
        assert "compile_config" not in kwargs


def test_a_raw_kwarg_next_to_a_config_still_wins_and_moves_onto_it():
    generation_config = SimpleNamespace(pad_token_id = 7)
    kwargs = {"generation_config": generation_config, "pad_token_id": 99}
    set_generate_param(kwargs, "pad_token_id", kwargs.get("pad_token_id", 0), overwrite = False)
    assert "pad_token_id" not in kwargs
    assert kwargs["generation_config"].pad_token_id == 99

    generation_config = SimpleNamespace(cache_implementation = None, compile_config = None)
    kwargs = {
        "generation_config": generation_config,
        "cache_implementation": "offloaded",
        "compile_config": "mine",
    }
    set_generate_param(kwargs, "cache_implementation", "static")
    set_generate_param(kwargs, "compile_config", "computed")
    assert list(kwargs) == ["generation_config"]
    assert kwargs["generation_config"].cache_implementation == "offloaded"
    assert kwargs["generation_config"].compile_config == "mine"


def test_an_explicit_none_next_to_a_config_still_wins():
    # On the config, None would be refilled from the model's generation_config (static) by the merge.
    generation_config = SimpleNamespace(cache_implementation = "static")
    kwargs = {"generation_config": generation_config, "cache_implementation": None}
    set_generate_param(kwargs, "cache_implementation", "static")
    assert kwargs["cache_implementation"] is None
    assert kwargs["generation_config"].cache_implementation == "static"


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
    model.generation_config.pad_token_id = 5

    def merged(kwargs):
        kwargs = dict(kwargs)
        return model._prepare_generation_config(kwargs.pop("generation_config"), **kwargs)[0]

    kwargs = {"generation_config": transformers.GenerationConfig(), "cache_implementation": None}
    set_generate_param(kwargs, "cache_implementation", "static")
    assert merged(kwargs).cache_implementation is None

    caller = transformers.GenerationConfig(pad_token_id = 7)
    kwargs = {"generation_config": caller}
    set_generate_param(kwargs, "pad_token_id", 2, overwrite = False)
    set_generate_param(kwargs, "cache_implementation", "dynamic", force = True)
    assert list(kwargs) == ["generation_config"]
    merged_config = merged(kwargs)
    assert (merged_config.pad_token_id, merged_config.cache_implementation) == (7, "dynamic")
    assert caller.cache_implementation is None


def test_a_forced_value_beats_a_raw_kwarg_next_to_a_config():
    generation_config = SimpleNamespace(cache_implementation = "static")
    kwargs = {"generation_config": generation_config, "cache_implementation": "static"}
    set_generate_param(kwargs, "cache_implementation", "dynamic", force = True)
    assert "cache_implementation" not in kwargs
    assert kwargs["generation_config"].cache_implementation == "dynamic"


def test_the_callers_config_is_never_mutated():
    generation_config = SimpleNamespace(pad_token_id = None, cache_implementation = "static")
    kwargs = {"generation_config": generation_config, "pad_token_id": 11}
    set_generate_param(kwargs, "pad_token_id", kwargs.get("pad_token_id", 0), overwrite = False)
    set_generate_param(kwargs, "cache_implementation", "dynamic", force = True)
    assert kwargs["generation_config"] is not generation_config
    assert kwargs["generation_config"].pad_token_id == 11
    assert generation_config.pad_token_id is None
    assert generation_config.cache_implementation == "static"
