# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]

FILES = {
    "sklearn/__init__.py": "import pandas",
    "sklearn/metrics.py": "def roc_curve(a, b): return ('roc', a, b)",
    "pandas/__init__.py": "",
    "scipy/__init__.py": "__version__ = '1'",
    "scipy/optimize.py": (
        "def linear_sum_assignment(c): return ('lsa', c)\n"
        "def milp(c, bounds): return ('milp', c, bounds.lo)\n"
        "class Bounds:\n    def __init__(self, lo, hi): self.lo = lo\n"
        "class LinearConstraint: pass"
    ),
    "scipy/integrate.py": "def quad(f): return ('quad', f)",
    "scipy/stats.py": "class beta:\n    ppf = staticmethod(lambda t, a, b: ('ppf', t, a, b))",
    "transformers/__init__.py": "",
    "transformers/generation/__init__.py": "",
    "transformers/generation/candidate_generator.py": (
        "import json\nfrom sklearn.metrics import roc_curve\n"
        "def update(a): return roc_curve(a, 1)\n"
        "def builtin(): return len([1, 2])"
    ),
    "transformers/generation/other.py": "from sklearn.metrics import roc_curve",
    "transformers/loss/__init__.py": "",
    "transformers/loss/loss_x.py": (
        "from scipy.optimize import linear_sum_assignment\ndef match(c): return linear_sum_assignment(c)"
    ),
    "xformers/__init__.py": "",
    "xformers/checkpoint.py": (
        "try:\n    from scipy.optimize import Bounds, LinearConstraint, milp\n    ok = True\n"
        "except ImportError:\n    ok = False\n"
        "def solve(): return milp(c = 3, bounds = Bounds(0, 1))"
    ),
    "diffusers/__init__.py": "",
    "diffusers/schedulers/__init__.py": "",
    "diffusers/schedulers/scheduling_x.py": (
        "import scipy.stats\nfrom scipy import integrate\n"
        "def beta(t): return scipy.stats.beta.ppf(t, 2, 3)\ndef area(f): return integrate.quad(f)"
    ),
}


@pytest.fixture
def run(tmp_path):
    for name, text in FILES.items():
        path = tmp_path / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(text, encoding = "utf-8")

    def _run(body: str, **env):
        code = (
            f"import sys, json; sys.path[:0] = [{str(tmp_path)!r}, {str(BACKEND)!r}]\n"
            "from utils.lean_media_imports import install_lean_media_imports as install\n"
            "heavy = lambda: sorted({m.partition('.')[0] for m in sys.modules} & {'sklearn', 'pandas', 'scipy'})\n"
            f"{body}"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output = True,
            text = True,
            timeout = 120,
            env = {**os.environ, "UNSLOTH_STUDIO_LEAN_IMPORTS": "", **env},
        )
        assert out.returncode == 0, out.stderr
        return json.loads(out.stdout.splitlines()[-1])

    return _run


IMPORT_ALL = (
    "import transformers.generation.candidate_generator as g, transformers.loss.loss_x as l\n"
    "import xformers.checkpoint as x, diffusers.schedulers.scheduling_x as s\n"
)


def test_a_load_imports_none_of_them(run):
    assert run("install()\n" + IMPORT_ALL + "print(json.dumps([heavy(), x.ok]))") == [[], True]


def test_switch_keeps_the_stock_imports(run):
    body = "assert not install()\n" + IMPORT_ALL + "print(json.dumps(heavy()))"
    assert run(body, UNSLOTH_STUDIO_LEAN_IMPORTS = "0") == ["pandas", "scipy", "sklearn"]


def test_the_functions_work_on_first_use(run):
    body = (
        "install()\n"
        + IMPORT_ALL
        + "print(json.dumps([g.update(5), l.match(6), x.solve(), s.beta(7), "
        "s.area(8), s.scipy.__version__, g.builtin(), heavy()]))"
    )
    assert run(body) == [
        ["roc", 5, 1], ["lsa", 6], ["milp", 3, 0], ["ppf", 7, 2, 3], ["quad", 8], "1", 2, ["pandas", "scipy", "sklearn"]
    ]  # fmt: skip


def test_other_modules_import_as_before(run):
    body = "install()\nimport transformers.generation.other as o\nprint(json.dumps([heavy(), o.roc_curve.__module__]))"
    assert run(body) == [["pandas", "sklearn"], "sklearn.metrics"]


def test_a_missing_scipy_still_reads_as_missing(run):
    body = "sys.modules['scipy'] = None\ninstall()\nimport xformers.checkpoint as x\nprint(json.dumps(x.ok))"
    assert run(body) is False


def test_an_imported_scipy_is_used_directly(run):
    body = (
        "import scipy.optimize as real\ninstall()\nimport transformers.loss.loss_x as l\n"
        "print(json.dumps(l.linear_sum_assignment is real.linear_sum_assignment))"
    )
    assert run(body) is True


def test_a_name_it_does_not_know_imports_the_real_module(run, tmp_path):
    (tmp_path / "scipy/optimize.py").write_text("linear_sum_assignment = max\nCONST = 4")
    (tmp_path / "transformers/loss/loss_x.py").write_text(
        "from scipy.optimize import linear_sum_assignment, CONST"
    )
    body = "install()\nimport transformers.loss.loss_x as l\nprint(json.dumps([l.CONST, heavy()]))"
    assert run(body) == [4, ["scipy"]]


def test_repeated_installs_add_one_finder(run):
    body = "install(); install()\nprint(json.dumps(sum(type(f).__name__ == '_LeanFinder' for f in sys.meta_path)))"
    assert run(body) == 1


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ("gate_torch_stack_import('hub download')", 0),
        ("hand_media_imports_to_load('image load')", 1),
    ],
)
def test_only_a_media_load_installs_it(run, call, expected):
    body = (
        f"from utils import torch_warmup\ntorch_warmup.{call}\n"
        "print(json.dumps(sum(type(f).__name__ == '_LeanFinder' for f in sys.meta_path)))"
    )
    assert run(body, UNSLOTH_STUDIO_DISABLE_DYNAMO_IMPORT_GATE = "1") == expected


def test_the_package_list_is_read_once(run, tmp_path):
    folder = tmp_path / "unsloth"
    folder.mkdir()
    (folder / "__init__.py").write_text("raise RuntimeError('must not run')")
    helper = BACKEND.parents[1] / "unsloth" / "_import_metadata_cache.py"
    (folder / helper.name).write_text(helper.read_text(encoding = "utf-8"), encoding = "utf-8")
    body = (
        "import importlib.metadata as md\nreal = md.packages_distributions; calls = []\n"
        "md.packages_distributions = lambda: calls.append(1) or real()\n"
        "install()\nmd.packages_distributions(); md.packages_distributions()\nprint(json.dumps(len(calls)))"
    )
    assert run(body) == 1


@pytest.mark.parametrize(
    "first",
    [
        "from core.inference.diffusion_families import assert_pipeline_class_available as check\n"
        "check('DiffusionPipeline', 'x')",
        "import core.inference.diffusion_minimax_h3_image",
    ],
)
def test_the_checks_before_a_load_import_none_of_them(run, tmp_path, first):
    """The load route asks these before the load itself starts; a load from the API has no page that ran first."""
    (tmp_path / "diffusers/__init__.py").write_text(
        "import transformers.generation.candidate_generator\nclass DiffusionPipeline: pass"
    )
    body = (
        "import contextlib, utils.torch_warmup as warm\nwarm.close_dynamo_import_window = lambda log: True\n"
        "warm.diffusers_import_window = lambda log: contextlib.nullcontext()\n"
        f"{first}\nprint(json.dumps(['diffusers' in sys.modules, heavy()]))"
    )
    assert run(body) == [True, []]


@pytest.mark.parametrize(
    ("source", "call"),
    [
        ("utils/torch_warmup.py", "def hand_media_imports_to_load"),
        ("utils/torch_warmup.py", "        join_background_warm()\n"),
        ("main.py", "    if probe_media:\n"),
        ("core/inference/video_ltx25_te_worker.py", "def _load(config"),
    ],
)
def test_every_first_import_installs_it(source, call):
    """In the block that ``call`` opens, or after it in its own block, and before anything heavy is imported."""
    text = (BACKEND / source).read_text(encoding = "utf-8")
    before, _, _ = text.partition(call)
    line = before.count("\n") + 1
    steps = None
    for node in ast.walk(ast.parse(text)):
        for block in (getattr(node, name, None) for name in ("body", "orelse", "finalbody")):
            for at, step in enumerate(block if isinstance(block, list) else ()):
                if step.lineno == line:
                    steps = getattr(step, "body", None) or block[at + 1 :]
    assert steps, f"{call!r} is not in {source}"
    for step in steps:
        if ast.unparse(step) == "install_lean_media_imports()":
            return
        for node in ast.walk(step):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            names += [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            heavy = {name.split(".")[0] for name in names} & {"torch", "transformers", "diffusers"}
            assert not heavy, f"{source} imports {heavy} before install_lean_media_imports()"
    raise AssertionError(f"{source} never calls install_lean_media_imports() after {call!r}")
