# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""unsloth_zoo compiles the free functions of a modeling file as whole graphs: none may reach code that has to stay out of them."""

import ast
import importlib
import inspect
from pathlib import Path

import pytest

import unsloth

compiler = pytest.importorskip("unsloth_zoo.compiler")

MODELS = Path(unsloth.__file__).parent / "models"
OURS = sorted(path.parent.name for path in MODELS.glob("*/modeling.py"))
# Families of Transformers with modules that stay out of torch.compile, or with our own code around them.
THEIRS = [
    "deepseek_v4",
    "glm5_next",
    "inkling",
    "inkling2",
    "muse_glimmer",
    "muse_spark",
    "qwen3_5",
    "qwen4_exp",
]


def _whole_graphs(source, tree, model_type):
    """The names of the functions that unsloth_zoo compiles with fullgraph = True, by its own rules."""
    kept_out = set(compiler.DISABLE_COMPILE_FUNCTIONS)
    kept_out |= set(compiler.DISABLE_COMPILE_MODEL_FUNCTIONS.get(model_type, ()))
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name in kept_out:
            continue
        text = ast.get_source_segment(source, node)
        if (
            compiler.function_has_tensor_inputs(text)
            and not compiler.function_only_called_at_init(source, node.name)
            and not compiler.calls_mask_creation_function(text)
            and not compiler.calls_disable_compile_function(text, kept_out)
        ):
            yield node.name


def _name_of(node):
    return getattr(node, "id", None) or getattr(node, "attr", None)


def _modules_kept_out(trees):
    """The attributes under which layers hold a module that is not compiled."""
    out = set()
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                name = _name_of(node.value.func) or ""
                if any(name.endswith(x) for x in compiler.DISABLE_COMPILE_MODULES):
                    out |= {t.attr for t in node.targets if isinstance(t, ast.Attribute)}
    return out


def _calls_a_module_kept_out(trees, whole):
    """Follows such a module from the layers through the parameters of the functions."""
    attributes = _modules_kept_out(trees)
    functions = {n.name: n for t in trees for n in t.body if isinstance(n, ast.FunctionDef)}
    for node in (n for t in trees for n in ast.walk(t) if isinstance(n, ast.ImportFrom)):
        aliases = {a.asname: functions.get(a.name) for a in node.names if a.asname}
        functions.update({name: found for name, found in aliases.items() if found is not None})
    scopes = [n for t in trees for n in ast.walk(t) if isinstance(n, ast.FunctionDef)]
    holds = {id(scope): set() for scope in scopes}

    def kept_out(node, scope):
        if isinstance(node, ast.Attribute):
            return node.attr in attributes
        return isinstance(node, ast.Name) and node.id in holds[id(scope)]

    reaches, grew = {}, True
    while grew:
        before = sum(map(len, holds.values())), len(reaches)
        for scope in scopes:
            for node in ast.walk(scope):
                if isinstance(node, ast.Assign) and kept_out(node.value, scope):
                    holds[id(scope)] |= {t.id for t in node.targets if isinstance(t, ast.Name)}
                if not isinstance(node, ast.Call):
                    continue
                called = functions.get(_name_of(node.func))
                if called is not None:
                    names = [a.arg for a in called.args.posonlyargs + called.args.args]
                    given = list(zip(names, node.args)) + [(k.arg, k.value) for k in node.keywords]
                    holds[id(called)] |= {name for name, value in given if kept_out(value, scope)}
                forward = isinstance(node.func, ast.Attribute) and node.func.attr == "forward"
                if kept_out(node.func.value if forward else node.func, scope):
                    reaches.setdefault(scope.name, ast.unparse(node.func))
                elif called is not None and called.name in reaches:
                    reaches.setdefault(scope.name, f"{called.name} > {reaches[called.name]}")
        grew = before != (sum(map(len, holds.values())), len(reaches))
    return {name: reaches[name] for name in whole if name in reaches}


def _reaches_a_disabled_function(function, seen = None):
    """The first function marked with torch.compiler.disable that this one names, itself or through ours."""
    seen = set() if seen is None else seen
    codes, names = [function.__code__], set()
    while codes:
        code = codes.pop()
        names |= set(code.co_names)
        codes += [c for c in code.co_consts if inspect.iscode(c)]
    for name in sorted(names):
        value = function.__globals__.get(name)
        if getattr(value, "_torchdynamo_disable", False) or hasattr(value, "_unsloth_undisabled"):
            return name
        if (
            inspect.isfunction(value)
            and value.__module__.startswith("unsloth")
            and value not in seen
        ):
            seen.add(value)
            found = _reaches_a_disabled_function(value, seen)
            if found is not None:
                return f"{name} > {found}"
    return None


def _check(module, model_type, files):
    source = Path(module.__file__).read_text(encoding = "utf-8")
    tree = ast.parse(source)
    trees = [tree] + [
        ast.parse(file.read_text(encoding = "utf-8"))
        for file in files
        if file != Path(module.__file__)
    ]
    whole = set(_whole_graphs(source, tree, model_type))
    assert whole
    found = _calls_a_module_kept_out(trees, whole)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in whole:
            if compiler.has_data_dependent_call(ast.get_source_segment(source, node)):
                found[node.name] = "values of a tensor"
    for name in whole:
        function = inspect.unwrap(getattr(module, name))
        if inspect.isfunction(function):
            reached = _reaches_a_disabled_function(function)
            if reached is not None:
                found[name] = reached
    return found


@pytest.mark.parametrize("model_type", OURS)
def test_our_modeling_files(model_type):
    module = importlib.import_module(f"unsloth.models.{model_type}.modeling")
    files = sorted((MODELS / model_type).glob("*.py"))
    assert not _check(module, model_type, files), "move these functions out of modeling.py"


@pytest.mark.parametrize("model_type", THEIRS)
def test_modeling_files_of_transformers(model_type):
    module = pytest.importorskip(f"transformers.models.{model_type}.modeling_{model_type}")
    assert not _check(module, model_type, [])


def test_the_expert_lora_of_deepseek_v41_is_no_graph_of_its_own():
    """Compiled by itself it runs twice per layer and makes every step on packed experts slower."""
    source = (MODELS / "deepseek_v41" / "modeling.py").read_text(encoding = "utf-8")
    assert "_add_expert_lora(" in source
    assert "_add_expert_lora" not in set(_whole_graphs(source, ast.parse(source), "deepseek_v41"))


_MODELING = """
import torch

from .helper import through as _through


class DeepseekV41HyperConnection(torch.nn.Module):
    def forward(self, x):
        return x


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_hc = DeepseekV41HyperConnection()
        self.mlp = torch.nn.Identity()

    def forward(self, x):
        hc = self.attn_hc
        return direct(self.attn_hc, x) + named(x, module = hc) + indirect(hc, x) + fine(self.mlp, x)


def direct(hc, x):
    return hc(x)


def named(x, module):
    return module.forward(x)


def indirect(hc, x):
    return _through(hc, x)


def fine(mlp, x):
    return mlp(x)


def values(x):
    return x.tolist()


def marked(x):
    return fine(_kept_out, x)


@torch.compiler.disable
def _kept_out(x):
    return x
"""


def test_the_search_finds_each_way(tmp_path, monkeypatch):
    package = tmp_path / "seen_by_the_search"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding = "utf-8")
    (package / "helper.py").write_text("def through(hc, x):\n    return hc(x)\n", encoding = "utf-8")
    (package / "modeling.py").write_text(_MODELING, encoding = "utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module("seen_by_the_search.modeling")
    found = _check(module, "deepseek_v41", sorted(package.glob("*.py")))
    assert {"direct", "named", "indirect", "marked", "values"} <= set(found)
    assert "fine" not in found
