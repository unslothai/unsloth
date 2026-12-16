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
    source = open(os.path.join(ROOT, "unsloth", "models", "_utils.py")).read()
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
