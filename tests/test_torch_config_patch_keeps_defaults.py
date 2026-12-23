# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""config.patch objects torch builds while it is imported must not write through Unsloth's thread mirror: on torch
2.16 their exit left the "unset" marker as the default, so nested_graph_breaks read as True in every process and
compiled blocks could reuse the wrong graph (lost gradients in Gemma 3n style shared K/V layers)."""

import os
import subprocess
import sys
import textwrap

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_PRELUDE = """
import ast, functools, sys, threading
import torch
import torch._dynamo
import torch._dynamo.config as config
entry = config._config["nested_graph_breaks"]
if entry.default is not False:
    print("SKIP"); sys.exit()
premade = config.patch(nested_graph_breaks = True)
premade_off = config.patch(nested_graph_breaks = False)
premade_alias = config.patch(cache_size_limit = 77)  # an alias of recompile_limit
# Only this function, so the test needs no GPU.
path = sys.argv[1] + "/unsloth/import_fixes.py"
tree = ast.parse(open(path).read())
tree.body = [n for n in tree.body if getattr(n, "name", "") == "fix_dynamo_config_thread_visibility"]
import logging
from packaging.version import Version
space = {"functools": functools, "sys": sys, "Version": Version, "logger": logging.getLogger("x")}
exec(compile(tree, path, "exec"), space)
space["fix_dynamo_config_thread_visibility"]()

def elsewhere(name):
    seen = []
    thread = threading.Thread(target = lambda: seen.append(getattr(config, name)))
    thread.start(); thread.join()
    return seen[0]
"""


def _run(body):
    code = textwrap.dedent(_PRELUDE) + textwrap.dedent(body) + "\nprint('DONE')\n"
    run = subprocess.run(
        [sys.executable, "-c", code, ROOT],
        capture_output = True,
        text = True,
        timeout = 600,
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-3000:]
    if "SKIP" in run.stdout:
        pytest.skip("this torch has no nested_graph_breaks default to protect")
    assert run.stdout.rstrip().endswith("DONE")


pytestmark = pytest.mark.skipif(
    tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 12),
    reason = "torch keeps config overrides per thread from 2.12",
)


def test_premade_patch_objects_stay_on_their_thread():
    _run("""
        for patch in (premade, premade_off, config.patch(nested_graph_breaks = True)):
            with patch:
                assert elsewhere("nested_graph_breaks") is False
            assert config.nested_graph_breaks is False and entry.default is False
            assert elsewhere("nested_graph_breaks") is False
    """)


def test_premade_patch_of_an_alias_stays_on_its_thread():
    _run("""
        before = config.recompile_limit
        with premade_alias:
            assert config.recompile_limit == 77
            assert elsewhere("recompile_limit") == before
        assert config.recompile_limit == before and elsewhere("recompile_limit") == before
    """)


def test_compiling_leaves_nested_graph_breaks_off():
    _run("""
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.items = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(2))
            def forward(self, x, *rest, **kw):
                for layer, scale in zip(self.items, map(float, (1, 2))):
                    x = layer(x) * scale
                return x + sum(v for v in kw.values())
        block = Block()
        out = torch.compile(block, backend = "eager")(torch.ones(1, 4), a = torch.ones(4), b = torch.ones(4))
        out.sum().backward()
        assert config.nested_graph_breaks is False, config.nested_graph_breaks
        assert entry.default is False, entry.default
    """)


def test_direct_writes_still_reach_other_threads():
    _run("""
        config.recompile_limit = 1234
        config.cache_size_limit = 4321  # an alias of recompile_limit
        assert elsewhere("recompile_limit") == 4321
    """)
