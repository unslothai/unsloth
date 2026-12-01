# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""_tree_gdn_plan matches a recurrent layer's family over every function its forward reaches.

transformers >= 5.25 moved the gated DeltaNet / Mamba2 / LFM2 conv call out of the mixer forward into a module-level
causal_conv1d_forward helper (an nn.Module when `kernels` is installed), so no single function names the whole
family any more. Synthetic namespaces stand in for both layouts, so this runs on any transformers.
"""

import ast
import importlib
import os
import types

import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
RL_SOURCE_PATH = os.path.join(REPO_ROOT, "unsloth", "models", "rl.py")
NAMES = ("_tree_gdn_callers", "_tree_gdn_plan")
GDN = (("causal_conv1d_fn", "torch_chunk_gated_delta_rule"),)


@pytest.fixture(scope = "module")
def ns():
    src = open(RL_SOURCE_PATH, encoding = "utf-8").read()
    ns = {"types": types, "torch": torch, "importlib": importlib}
    for node in ast.parse(src).body:
        is_constant = isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_TREE_GDN_NAMES" for t in node.targets
        )
        if is_constant or (isinstance(node, ast.FunctionDef) and node.name in NAMES):
            exec(compile(ast.Module([node], []), RL_SOURCE_PATH, "exec"), ns)
    missing = [n for n in NAMES if n not in ns]
    assert not missing, f"rl.py lacks {missing}"
    return ns


def _modeling(source, helper_as_module = False):
    space = {"__name__": "fake_modeling", "torch": torch}
    exec(source, space)
    if helper_as_module and "causal_conv1d_forward" in space:
        fn = space["causal_conv1d_forward"]

        class Func(torch.nn.Module):
            def forward(self, *args, **kwargs):
                return fn(*args, **kwargs)

        space["causal_conv1d_forward"] = Func()
    mixer = type("Mixer", (torch.nn.Module,), {"forward": space["forward"]})
    model = torch.nn.Sequential(mixer(), torch.nn.Linear(2, 2))
    return model, space


OPS = """
def causal_conv1d_fn(x, *a, **k):
    return x
def torch_chunk_gated_delta_rule(x, *a, **k):
    return x
def other_scan(x, *a, **k):
    return x
"""

INLINE = (
    OPS
    + """
def forward(self, x):
    return torch_chunk_gated_delta_rule(causal_conv1d_fn(x))
"""
)

HELPER = (
    OPS
    + """
def causal_conv1d_forward(conv, x, **kwargs):
    return causal_conv1d_fn(x, **kwargs)
def forward(self, x):
    return torch_chunk_gated_delta_rule(causal_conv1d_forward(None, x))
"""
)

HELPER_OTHER_SCAN = (
    OPS
    + """
def causal_conv1d_forward(conv, x, **kwargs):
    return causal_conv1d_fn(x, **kwargs)
def forward(self, x):
    return other_scan(causal_conv1d_forward(None, x))
"""
)


def test_inline_family_is_planned(ns):
    model, space = _modeling(INLINE)
    plan = ns["_tree_gdn_plan"](model, GDN)
    assert [(s is space, set(n)) for s, n in plan] == [(True, set(GDN[0]))]


@pytest.mark.parametrize("helper_as_module", [False, True])
def test_family_split_across_a_helper_is_planned(ns, helper_as_module):
    model, space = _modeling(HELPER, helper_as_module)
    # No single function names both ops: the per-function check refused this layout.
    callers = ns["_tree_gdn_callers"](model, GDN[0])
    assert len(callers) == 2
    assert not any(all(n in fn.__code__.co_names for n in GDN[0]) for fn in callers)
    plan = ns["_tree_gdn_plan"](model, GDN)
    assert [(s is space, set(n)) for s, n in plan] == [(True, set(GDN[0]))]


@pytest.mark.parametrize("helper_as_module", [False, True])
def test_conv_with_another_scan_is_still_refused(ns, helper_as_module):
    model, _ = _modeling(HELPER_OTHER_SCAN, helper_as_module)
    assert ns["_tree_gdn_plan"](model, GDN) is None


def test_no_recurrent_layer_gives_an_empty_plan(ns):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    assert ns["_tree_gdn_plan"](model, GDN) == []
