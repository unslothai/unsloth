# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Annotated, Any

import pytest
from pydantic import Field, TypeAdapter, ValidationError
from pydantic_core import to_json

_BACKEND = Path(__file__).resolve().parent.parent

_REPORT = r"""
import importlib, json, os, sys
from pathlib import Path

os.environ["UNSLOTH_STUDIO_DISABLE_TORCH_WARM"] = "1"
import pydantic
import main

root = Path.cwd()

def studio_models():
    found, queue = [], [pydantic.BaseModel]
    while queue:
        for model in queue.pop().__subclasses__():
            queue.append(model)
            source = getattr(sys.modules.get(model.__module__), "__file__", None)
            if source and root in Path(source).parents:
                found.append(model)
    return found

name = lambda model: f"{model.__module__}.{model.__qualname__}"
at_start = studio_models()
built = [name(m) for m in at_start if m.__pydantic_complete__]

for path in sorted(root.rglob("*.py")):
    parts = path.relative_to(root).with_suffix("").parts
    if "tests" not in parts and "utils.lazy_model import" in path.read_text(encoding = "utf-8"):
        importlib.import_module(".".join(parts))

eager, broken = [], {}
for model in studio_models():
    if pydantic.BaseModel in model.__bases__ and model.__module__ != "utils.lazy_model":
        eager.append(name(model))
    try:
        model.model_rebuild()
        model.model_json_schema()
    except Exception as exc:
        broken[name(model)] = f"{type(exc).__name__}: {exc}"
print("REPORT" + json.dumps({"models": len(at_start), "built": built, "eager": eager, "broken": broken}))
"""


@pytest.fixture(scope = "module")
def report():
    proc = subprocess.run(
        [sys.executable, "-c", _REPORT],
        cwd = str(_BACKEND),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.rpartition("REPORT")[2])


def test_starting_studio_leaves_unused_models_unbuilt(report):
    assert report["models"] > 500
    assert len(report["built"]) < report["models"] / 4, report["built"]


def test_every_model_builds(report):
    assert report["broken"] == {}
    assert report["eager"] == [], "import BaseModel from utils.lazy_model, not from pydantic"


def _pair():
    from utils.lazy_model import BaseModel

    class Child(BaseModel):
        a: int

    class Parent(BaseModel):
        child: Child
        anything: Any = None

    return Child, Parent


def test_a_model_only_used_inside_another_serializes_in_an_untyped_value():
    _, Parent = _pair()
    child = Parent.model_validate({"child": {"a": "1"}}).child
    assert to_json({"rows": [child]}) == b'{"rows":[{"a":1}]}'
    assert Parent(child = child, anything = [child]).model_dump()["anything"] == [{"a": 1}]


def test_a_constructed_model_serializes_in_an_untyped_value():
    Child, _ = _pair()
    assert to_json([Child.model_construct(a = 2)]) == b'[{"a":2}]'


def test_first_use_from_many_threads_at_once():
    failures = []

    def use(Parent, adapter, barrier, through_adapter):
        barrier.wait()
        try:
            make = adapter.validate_python if through_adapter else Parent.model_validate
            value = make({"child": {"a": "1"}})
            assert adapter.dump_python(value) == {"child": {"a": 1}, "anything": None}
            with pytest.raises(ValidationError):
                make({})
        except BaseException as exc:
            failures.append(repr(exc))

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(300):
            _, Parent = _pair()
            adapter = TypeAdapter(Annotated[Parent, Field()])
            barrier = threading.Barrier(8)
            threads = [
                threading.Thread(target = use, args = (Parent, adapter, barrier, i % 2))
                for i in range(8)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
    finally:
        sys.setswitchinterval(interval)
    assert failures == []
