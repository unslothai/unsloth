# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Unsloth trains some models with a compiled copy of their Transformers file. Packing finds the convolution and
recurrent kernels of a layer by name, so every name such a layer uses must still be found once the copy is in place.
Covers every model file of the installed Transformers that has these kernels, so a new release is checked too."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("unsloth_zoo")

try:
    import unsloth.utils.packing  # noqa: F401
except ImportError:
    pytest.skip(
        reason = "unsloth.utils.packing cannot import on this host (no supported accelerator)",
        allow_module_level = True,
    )

# In its own process: compiling a model file replaces its classes in transformers for good.
PROBE = r"""
import contextlib, glob, importlib, inspect, io, json, os, sys
import unsloth, torch, transformers
import unsloth.utils.packing as packing
from unsloth_zoo.compiler import unsloth_compile_transformers

NAMES = tuple(packing._KWARGS_KERNELS)
HELPERS = ("causal_conv1d_forward",)
root = os.path.join(os.path.dirname(transformers.__file__), "models")
found = {}
for path in sorted(glob.glob(os.path.join(root, "*", "modeling_*.py"))):
    with open(path, encoding = "utf-8") as f:
        if "causal_conv1d_fn" not in f.read():
            continue
    model_type = os.path.basename(os.path.dirname(path))
    if os.path.basename(path) != f"modeling_{model_type}.py":
        continue
    try:
        modeling = importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
    except ImportError:
        continue
    needs = {}
    for name, cls in list(vars(modeling).items()):
        if not (isinstance(cls, type) and issubclass(cls, torch.nn.Module) and cls.__module__ == modeling.__name__):
            continue
        source = inspect.getsource(cls)
        used = {n for n in NAMES if n in source and callable(vars(modeling).get(n))}
        if any(h in source for h in HELPERS) and callable(vars(modeling).get("causal_conv1d_fn")):
            used.add("causal_conv1d_fn")
        if used:
            needs[name] = sorted(used)
    if not needs:
        continue
    with contextlib.redirect_stdout(io.StringIO()):
        unsloth_compile_transformers(model_type)
    for name, used in needs.items():
        cls = getattr(modeling, name)
        module = cls.__new__(cls)
        torch.nn.Module.__init__(module)
        scope = packing._mixer_globals(module)
        copy = inspect.getmodule(cls).__name__.startswith("unsloth_compiled_module")
        found[f"{model_type}.{name}"] = dict(copy = copy, used = used, missing = [n for n in used if not callable(scope.get(n))])
print("PROBE " + json.dumps(found))
"""


def test_every_kernel_name_is_found_in_the_compiled_copy(tmp_path):
    env = dict(
        os.environ,
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "unsloth_compiled_cache"),
        UNSLOTH_DISABLE_STATISTICS = "1",
        PYTHONPATH = os.pathsep.join(p for p in sys.path if p),
    )
    env.pop(
        "UNSLOTH_DISABLE_CPU_FALLBACK", None
    )  # set by conftest.py; the probe runs without a GPU
    run = subprocess.run(
        [sys.executable, "-c", PROBE],
        env = env,
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    lines = [line for line in run.stdout.splitlines() if line.startswith("PROBE ")]
    assert run.returncode == 0 and lines, run.stdout[-2000:] + run.stderr[-4000:]
    found = json.loads(lines[-1][len("PROBE ") :])
    if not found:
        pytest.skip("this Transformers has no model with these kernels as module functions")
    lost = {name: row for name, row in found.items() if row["missing"]}
    assert not lost, lost
