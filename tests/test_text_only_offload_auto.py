# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""text_only = True with offload_layers = "auto": the single GPU planner sizes the text decoder instead of declining."""

import ast
import copy
import importlib
import inspect
import os
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch
import unsloth
from unsloth.models import _utils as utils_mod
from unsloth.models import loader_utils as lu

GiB = 2**30
VISION = os.path.join(os.path.dirname(inspect.getfile(unsloth)), "models", "vision.py")


@pytest.fixture
def repo(tmp_path):
    from transformers import Gemma3Config

    text = dict(
        vocab_size = 4096,
        hidden_size = 1024,
        intermediate_size = 4096,
        num_hidden_layers = 12,
        num_attention_heads = 8,
        num_key_value_heads = 8,
        head_dim = 128,
    )
    vision = dict(
        hidden_size = 1024,
        intermediate_size = 4096,
        num_hidden_layers = 6,
        num_attention_heads = 8,
        image_size = 224,
        patch_size = 14,
    )
    config = Gemma3Config(text_config = text, vision_config = vision)
    config.save_pretrained(tmp_path)
    return str(tmp_path), config


@pytest.fixture
def one_card(monkeypatch):
    # Another test file leaves a stand-in planner in sys.modules.
    monkeypatch.delitem(sys.modules, "unsloth_zoo.device_map_planner", raising = False)
    importlib.import_module("unsloth_zoo.device_map_planner")
    monkeypatch.setattr(lu, "DEVICE_TYPE_TORCH", "cuda", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(lu, "is_distributed", lambda: False)
    monkeypatch.setattr(utils_mod, "usable_cuda_bytes", lambda device: int(1.0 * GiB))


def _plan(repo, **kwargs):
    layers, _, _ = lu.resolve_auto_block_swap(
        "sequential",
        repo,
        max_seq_length = 256,
        placement = "spread",
        dtype = torch.float32,
        planner_kwargs = {"reserve_bytes": GiB // 4},
        **kwargs,
    )
    return layers, lu.auto_block_swap_last_plan()


def test_the_text_decoder_is_planned_from_its_config(repo, one_card):
    path, config = repo
    assert lu.planner_takes_config()
    whole, _ = _plan(path)
    text, plan = _plan(path, config = copy.deepcopy(config.text_config))
    # Without the vision tower fewer of the 12 text layers have to leave the card.
    assert plan is not None and 0 < text < whole <= 12


def test_a_decoder_class_from_the_repos_own_code_is_planned(tmp_path, one_card):
    from transformers import LlamaConfig

    (tmp_path / "modeling_own.py").write_text(
        "from transformers import LlamaForCausalLM\n\n\nclass OwnLM(LlamaForCausalLM):\n    pass\n",
        encoding = "utf-8",
    )
    nested = LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        auto_map = {"AutoModelForCausalLM": "modeling_own.OwnLM"},
    )
    assert not nested._name_or_path
    layers, plan = _plan(
        str(tmp_path),
        config = lu.planner_text_config(nested, str(tmp_path)),
        trust_remote_code = True,
        token = None,
        revision = None,
    )
    assert plan is not None and layers == 0 and plan.total_layers == 2


def _plan_kwargs(
    text_only,
    takes_config = True,
    gguf = None,
):
    """vision.py's own `_auto_plan_kwargs`, run with stand-ins for the loader's locals."""
    tree = ast.parse(open(VISION, encoding = "utf-8").read())
    source = open(VISION, encoding = "utf-8").read()
    wanted = [
        n
        for n in ast.walk(tree)
        if (isinstance(n, ast.FunctionDef) and n.name == "_auto_plan_kwargs")
        or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "_plan_text_decoder")
    ]
    assert len(wanted) == 2
    config = SimpleNamespace(name = "prepared")
    ns = dict.fromkeys(
        (
            "max_seq_length offload_embedding device_map_planner_kwargs token trust_remote_code _revision torch_dtype "
            "auto_config load_in_4bit load_in_8bit user_quantization_config load_in_16bit _modelopt_rewritten "
            "model_types _planner_skip_reason"
        ).split()
    )
    ns.update(
        {
            n: lambda *a, **k: {}
            for n in (
                "planner_kwargs_with_max_memory planner_config_overrides planner_hub_kwargs add_dtype_kwargs "
                "planner_quantization_kwargs compressed_tensors_planner_quantization "
                "modelopt_planner_quantization_config fp8_to_nf4_planner_quantization_config"
            ).split()
        },
        copy = copy,
        kwargs = {},
        SKIP_QUANTIZATION_MODULES = [],
        _architecture_skip_modules = lambda types: [],
        _planner_config = config,
        text_only_decoder = text_only,
        planner_takes_config = lambda: takes_config,
        planner_text_config = lu.planner_text_config,
        model_name = "org/vlm",
    )
    for node in sorted(wanted, key = lambda n: n.lineno):
        exec(textwrap.dedent(ast.get_source_segment(source, node, padded = True)), ns)
    return ns["_auto_plan_kwargs"]([], gguf or {}, None), config


def test_only_a_text_only_load_hands_its_config_to_the_planner():
    got, config = _plan_kwargs(text_only = True)
    assert got["skip_reason"] is None and got["config"].name == "prepared"
    assert got["config"] is not config  # the planner may write to it
    assert got["config"]._name_or_path == "org/vlm" and not hasattr(config, "_name_or_path")
    for text_only, takes_config in ((False, True), (True, False)):
        got, _ = _plan_kwargs(text_only, takes_config)
        assert "cannot rebuild" in got["skip_reason"] and "config" not in got
    got, _ = _plan_kwargs(text_only = True, gguf = {"model": "packed"})
    assert got["skip_reason"] is None and "config" not in got
