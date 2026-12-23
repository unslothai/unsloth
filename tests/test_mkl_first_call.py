# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The first CPU vector math call of a process is a small one on one thread, in Unsloth, in the tests and in the ranks
they spawn (tests/_shared/mkl_first_call.py says why)."""

import multiprocessing
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WATCH = """
import sys, torch
calls = []
real = torch.sqrt
torch.sqrt = lambda x: calls.append((x.numel(), x.device.type, x.dtype == torch.float32)) or real(x)
torch.backends.mkl.is_available = lambda: True
"""


def _run(code):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": REPO}
    done = subprocess.run(
        [sys.executable, "-c", code],
        env = env,
        cwd = REPO,
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip().splitlines()[-1]


def test_the_import_fix_makes_one_single_element_cpu_call():
    code = _WATCH + (
        "import importlib.util as u\n"
        "spec = u.spec_from_file_location('fixes', 'unsloth/import_fixes.py')\n"
        "m = u.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "torch.set_default_device('meta'); torch.set_default_dtype(torch.float64)\n"
        "m.settle_mkl_vector_math(); print(calls)"
    )
    assert _run(code) == "[(1, 'cpu', True)]"


def test_unsloth_settles_it_before_unsloth_zoo_and_the_models_are_imported():
    with open(os.path.join(REPO, "unsloth", "_gpu_init.py"), encoding = "utf-8") as f:
        source = f.read()
    call = source.index("\nsettle_mkl_vector_math()")
    assert call < source.index("\n    import unsloth_zoo") and call < source.index(
        "_CPUBackendSelected"
    )


@pytest.mark.parametrize("first", ["", "import torch\n"], ids = ["before_torch", "after_torch"])
def test_importing_the_tests_package_settles_it_once_torch_is_there(first):
    code = (
        first
        + "import sys\nimport tests._shared.mkl_first_call as m\n"
        + "assert ('torch' in sys.modules) == bool(%r)\n" % first
        + "seen = []\nreal = m.settle\nm.settle = lambda t: (seen.append(hasattr(t, 'sqrt')), real(t))\n"
        + "m.install()\nimport importlib.util\n"
        # A lookup alone, as transformers makes before it imports torch, must not use the hook up.
        + "assert importlib.util.find_spec('torch')\nimport torch\nm.install()\n"
        + "print(seen, any(type(f).__name__ == '_AfterTorch' for f in sys.meta_path))"
    )
    # Before torch: once from the import, once from the second install(). After: once from each install().
    assert _run(code) == "[True, True] False"


def _rank(queue):
    finder = any(type(f).__name__ == "_AfterTorch" for f in sys.meta_path)
    queue.put(("tests._shared.mkl_first_call" in sys.modules, finder))


def test_a_spawned_rank_settles_it_without_importing_unsloth():
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    rank = ctx.Process(target = _rank, args = (queue,))
    rank.start()
    try:
        assert queue.get(timeout = 240) == (
            True,
            False,
        )  # installed, and used up by the module's torch import
    finally:
        rank.join(60)
