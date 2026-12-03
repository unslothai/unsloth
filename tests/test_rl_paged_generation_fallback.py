# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GRPO / RLOO paged (continuous batching) generation falls back to model.generate on Unsloth's forward."""

from __future__ import annotations

import ast
import importlib.util
import logging
import os
import re
import textwrap
from collections import defaultdict
from pathlib import Path

import pytest
import torch

SOURCE_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
NAMES = ("_unsloth_paged_generation_supported", "rl_trainer_paged_generation_fallback")


def _load():
    tree = ast.parse(SOURCE_PATH.read_text(encoding = "utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    assert {n.name for n in nodes} == set(NAMES)
    namespace = {
        "torch": torch,
        "re": re,
        "RL_FUNCTIONS": defaultdict(list),
        "logger": logging.getLogger("unsloth-test"),
    }
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(SOURCE_PATH), "exec"), namespace)
    return namespace


NS = _load()


def _module_with_forward(module_name):
    def forward(self, *args, **kwargs):
        return None

    forward.__module__ = module_name
    return type("M", (torch.nn.Module,), {"forward": forward})


class FakePeft(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def get_base_model(self):
        return self.base


@pytest.mark.parametrize(
    "owner, expected",
    [
        ("unsloth.models.llama", False),
        ("unsloth_compiled_module_gemma3", False),
        ("transformers.models.qwen2.modeling_qwen2", True),
    ],
)
def test_paged_generation_supported(owner, expected):
    supported = NS["_unsloth_paged_generation_supported"]
    model = _module_with_forward(owner)()
    assert supported(model, True) is expected
    assert supported(FakePeft(model), True) is expected
    assert supported(model, False) is False
    assert supported("org/model", True) is True
    # Only the inner decoder forward patched
    outer = _module_with_forward("transformers.models.llama.modeling_llama")()
    outer.model = model
    assert supported(FakePeft(outer), True) is expected


@pytest.mark.parametrize("attr", ["use_transformers_paged", "use_transformers_continuous_batching"])
def test_fallback_rewrite(attr):
    edit = NS["rl_trainer_paged_generation_fallback"]
    src = f"def __init__(self, model, args):\n    self.x = 1\n    self.{attr} = args.{attr}\n    if self.{attr}:\n        pass\n"
    new = edit("__init__", src)
    assert f"self.{attr} = _unsloth_paged_generation_supported(model, args.{attr})" in new
    assert "from unsloth.models.rl_replacements import _unsloth_paged_generation_supported" in new
    compile(new, "__init__", "exec")
    assert edit("_generate", src) == src


def _check_trl_file(path):
    edit = NS["rl_trainer_paged_generation_fallback"]
    text = Path(path).read_text(encoding = "utf-8")
    hits = 0
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, ast.FunctionDef) or node.name != "__init__":
            continue
        src = textwrap.dedent(ast.get_source_segment(text, node))
        if re.search(r"self\.use_transformers_(paged|continuous_batching) = args\.", src):
            new = edit("__init__", src)
            assert "= _unsloth_paged_generation_supported(model, args.use_transformers_" in new
            compile(new, "__init__", "exec")
            hits += 1
    return hits


def test_installed_trl_init_rewritten():
    spec = importlib.util.find_spec("trl")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("trl not installed, so there is no trainer source to rewrite")
    root = list(spec.submodule_search_locations)[0]
    hits = 0
    for name in ("grpo_trainer.py", "rloo_trainer.py"):
        path = os.path.join(root, "trainer", name)
        if os.path.exists(path):
            hits += _check_trl_file(path)
    assert hits >= 1
