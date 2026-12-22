# SPDX-License-Identifier: AGPL-3.0-only

"""A qat_scheme that fake-quantizes no layer (a tiny model whose every in_features is below the group size)
used to train without QAT silently unless UNSLOTH_STRICT_ENGAGE=1; it now warns."""

import ast
import os
import sys
import types
import warnings

import pytest

torch = pytest.importorskip("torch")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _record_fn():
    # Import unsloth.precision without the GPU-only unsloth/__init__.py, then exec the one function under test.
    for name, parts in (("unsloth", ("unsloth",)), ("unsloth.models", ("unsloth", "models"))):
        module = sys.modules.get(name)
        if module is None or not hasattr(module, "__path__"):
            module = types.ModuleType(name)
            module.__path__ = [os.path.join(ROOT, *parts)]
            sys.modules[name] = module
    with open(os.path.join(ROOT, "unsloth", "models", "_utils.py"), encoding = "utf-8") as f:
        source = f.read()
    node = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "_record_qat_engagement"
    )
    namespace = {
        "__name__": "unsloth.models._utils",
        "__package__": "unsloth.models",
        "warnings": warnings,
    }
    exec(compile(ast.Module([node], []), "_utils.py", "exec"), namespace)
    return namespace["_record_qat_engagement"]


class _Cfg:
    qat_scheme = "int4"


def _messages(model, monkeypatch):
    monkeypatch.delenv("UNSLOTH_STRICT_ENGAGE", raising = False)
    record = _record_fn()
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        record(model, _Cfg())
    return [str(w.message) for w in caught]


def test_zero_layer_qat_warns(monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(8, 8))
    messages = _messages(model, monkeypatch)
    assert any("fake-quantizes no layer" in m for m in messages), messages


def test_engaged_qat_is_quiet(monkeypatch):
    class FakeQuantizedLinear(torch.nn.Linear):
        pass

    model = torch.nn.Sequential(FakeQuantizedLinear(8, 8))
    assert not any("fake-quantizes no layer" in m for m in _messages(model, monkeypatch))
