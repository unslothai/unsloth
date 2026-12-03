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

"""GRPO / RLOO paged generation: model.to(half) must not leave float32 trainable params in half precision."""

from __future__ import annotations

import ast
import re
import textwrap
from collections import defaultdict
from pathlib import Path

import pytest
import torch

SOURCE_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
NAMES = (
    "_unsloth_paged_generation_cast",
    "rl_trainer_paged_generation_keep_trainable_dtype",
    "_unsloth_paged_generation_supported",
    "rl_trainer_paged_generation_fallback",
)


def _load():
    tree = ast.parse(SOURCE_PATH.read_text(encoding = "utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    assert {n.name for n in nodes} == set(NAMES)
    import logging

    namespace = {
        "torch": torch,
        "re": re,
        "RL_FUNCTIONS": defaultdict(list),
        "logger": logging.getLogger("unsloth-test"),
    }
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(SOURCE_PATH), "exec"), namespace)
    return namespace


NS = _load()

# TRL 0.22.2 - 0.29 (inference_mode around generate_batch) and TRL 1.x shapes of the paged branch.
TRL_022 = """
def _generate_single_turn(self, unwrapped_model, prompt_ids):
    if True:
        with nullcontext():
            # Cast to the appropriate dtype based on training configuration
            if self.args.bf16:
                unwrapped_model.to(torch.bfloat16)
            elif self.args.fp16:
                unwrapped_model.to(torch.float16)
            with torch.inference_mode():
                all_outputs = unwrapped_model.generate_batch(
                    prompt_ids, generation_config=None, progress_bar=False
                )
                unwrapped_model.train()
    return all_outputs
"""
TRL_1X = """
def _generate_single_turn(self, unwrapped_model, prompt_ids):
    if True:
        with nullcontext():
            # Cast to the appropriate dtype based on training configuration
            if self.args.bf16:
                unwrapped_model.to(torch.bfloat16)
            elif self.args.fp16:
                unwrapped_model.to(torch.float16)
            if self.args.cast_lm_head_to_fp32:
                unwrapped_model.lm_head.to(torch.float32)
            all_outputs = unwrapped_model.generate_batch(
                prompt_ids,
                generation_config=None,
                progress_bar=False,
            )
            unwrapped_model.train()
    return all_outputs
"""


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.base = torch.nn.Linear(8, 8, bias = False).to(torch.bfloat16).requires_grad_(False)
        self.lora_A = torch.nn.Linear(8, 2, bias = False)  # float32, trainable
        self.lora_B = torch.nn.Linear(2, 8, bias = False)
        self.lm_head = torch.nn.Linear(8, 4, bias = False).requires_grad_(False)
        self.seen = []

    def generate_batch(self, prompt_ids, **kwargs):
        self.seen.append({n: p.dtype for n, p in self.named_parameters()})
        if kwargs.get("boom"):
            raise RuntimeError("boom")
        return {0: prompt_ids}


class Args:
    def __init__(
        self,
        bf16 = True,
        fp16 = False,
        cast_lm_head_to_fp32 = False,
    ):
        self.bf16, self.fp16, self.cast_lm_head_to_fp32 = bf16, fp16, cast_lm_head_to_fp32


def _run(
    source,
    model,
    args,
    patched = True,
):
    if patched:
        source = NS["rl_trainer_paged_generation_keep_trainable_dtype"](
            "_generate_single_turn", source
        )
    from contextlib import nullcontext
    import types
    import sys

    fake = types.ModuleType("unsloth.models.rl_replacements")
    fake._unsloth_paged_generation_cast = NS["_unsloth_paged_generation_cast"]
    saved = {
        k: sys.modules.get(k)
        for k in ("unsloth", "unsloth.models", "unsloth.models.rl_replacements")
    }
    sys.modules.update(
        {
            "unsloth": types.ModuleType("unsloth"),
            "unsloth.models": types.ModuleType("unsloth.models"),
            "unsloth.models.rl_replacements": fake,
        }
    )
    try:
        ns = {"torch": torch, "nullcontext": nullcontext}
        exec(textwrap.dedent(source), ns)
        self = types.SimpleNamespace(args = args)
        return ns["_generate_single_turn"](self, model, [[1, 2]]), source
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


@pytest.mark.parametrize("trl_source", [TRL_022, TRL_1X], ids = ["trl022", "trl1x"])
@pytest.mark.parametrize("half", [torch.bfloat16, torch.float16])
def test_trainable_float32_survives_paged_generation(trl_source, half):
    model = TinyPolicy()
    model.lora_B.weight.grad = torch.full_like(model.lora_B.weight, 1e-3)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    params = {n: p for n, p in model.named_parameters()}
    out, source = _run(
        trl_source, model, Args(bf16 = half == torch.bfloat16, fp16 = half == torch.float16)
    )
    assert out == {0: [[1, 2]]}
    assert "_unsloth_paged_generation_cast(unwrapped_model, torch." in source
    # generation itself ran fully in half precision, as TRL intends
    assert set(model.seen[0].values()) == {half}
    for n, p in model.named_parameters():
        assert p is params[n]  # same Parameter objects, so the optimizer still owns them
    for n in ("lora_A.weight", "lora_B.weight"):
        p = params[n]
        assert p.dtype == torch.float32 and torch.equal(p.detach(), before[n]), n
    assert params["lora_B.weight"].grad.dtype == torch.float32
    assert torch.all(params["lora_B.weight"].grad == 1e-3)
    # frozen weights keep TRL's cast
    assert params["lm_head.weight"].dtype == half
    assert "generate_batch" not in vars(model)


def test_unpatched_trl_casts_adapters():
    # Base arm: TRL's own block leaves the adapters in bfloat16 for good.
    model = TinyPolicy()
    _run(TRL_1X, model, Args(), patched = False)
    assert model.lora_A.weight.dtype == torch.bfloat16


def test_restore_on_generation_error():
    model = TinyPolicy()
    before = model.lora_A.weight.detach().clone()
    NS["_unsloth_paged_generation_cast"](model, torch.bfloat16)
    assert model.lora_A.weight.dtype == torch.bfloat16
    with pytest.raises(RuntimeError):
        model.generate_batch([[1]], boom = True)
    assert model.lora_A.weight.dtype == torch.float32 and torch.equal(
        model.lora_A.weight.detach(), before
    )
    assert "generate_batch" not in vars(model)


def test_restore_inside_inference_mode_then_train():
    model = TinyPolicy()
    NS["_unsloth_paged_generation_cast"](model, torch.bfloat16)
    with torch.inference_mode():
        model.generate_batch([[1]])
    x = torch.randn(3, 8)
    loss = model.lora_B(model.lora_A(x)).sum()
    loss.backward()
    assert model.lora_A.weight.grad.dtype == torch.float32


def test_untouched_without_paged_branch():
    edit = NS["rl_trainer_paged_generation_keep_trainable_dtype"]
    src = "def f(self):\n    self.model.to(torch.bfloat16)\n"
    assert edit("f", src) == src


def _check_trl_file(path):
    edit = NS["rl_trainer_paged_generation_keep_trainable_dtype"]
    text = Path(path).read_text(encoding = "utf-8")
    hits = 0
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, ast.FunctionDef):
            continue
        src = textwrap.dedent(ast.get_source_segment(text, node))
        if "generate_batch" in src and "unwrapped_model.to(torch." in src:
            new = edit(node.name, src)
            assert "unwrapped_model.to(torch.bfloat16)" not in new
            assert "unwrapped_model.to(torch.float16)" not in new
            assert (
                "from unsloth.models.rl_replacements import _unsloth_paged_generation_cast" in new
            )
            compile(new, node.name, "exec")
            hits += 1
        if node.name == "__init__" and "self.use_transformers_" in src:
            new = NS["rl_trainer_paged_generation_fallback"]("__init__", src)
            assert "= _unsloth_paged_generation_supported(model, args.use_transformers_" in new
            compile(new, "__init__", "exec")
            hits += 1
    return hits


def test_installed_trl_sources_rewritten():
    import importlib.util
    import os

    spec = importlib.util.find_spec("trl")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("trl not installed")
    root = list(spec.submodule_search_locations)[0]
    hits = 0
    for name in ("grpo_trainer.py", "rloo_trainer.py"):
        path = os.path.join(root, "trainer", name)
        if os.path.exists(path):
            hits += _check_trl_file(path)
    assert hits >= 1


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
    # Unsloth patches only the inner decoder forward
    outer = _module_with_forward("transformers.models.llama.modeling_llama")()
    outer.model = model
    assert supported(FakePeft(outer), True) is expected


def test_fallback_rewrite_shapes():
    edit = NS["rl_trainer_paged_generation_fallback"]
    for attr in ("use_transformers_paged", "use_transformers_continuous_batching"):
        src = f"def __init__(self, model, args):\n    self.x = 1\n    self.{attr} = args.{attr}\n    if self.{attr}:\n        pass\n"
        new = edit("__init__", src)
        assert f"self.{attr} = _unsloth_paged_generation_supported(model, args.{attr})" in new
        compile(new, "__init__", "exec")
        assert edit("_generate", src) == src
