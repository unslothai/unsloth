# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import importlib
import os
import types

import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
RL_SOURCE_PATH = os.path.join(REPO_ROOT, "unsloth", "models", "rl.py")
NAMES = ("_tree_global_names", "_tree_gdn_callers", "_tree_gdn_plan")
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


# The real chain on transformers >= 5.25: class forward, the compiled layer forward behind three wrappers, the conv
# helper as a module, the helper's function. That function sits at the walk's depth cap.
AT_THE_CAP = (
    OPS
    + """
def causal_conv1d_forward(conv, x, **kwargs):
    return causal_conv1d_fn(x, **kwargs)
def layer_forward(self, x):
    return torch_chunk_gated_delta_rule(causal_conv1d_forward(None, x))
def forward(self, x):
    return layer_forward(self, x)
"""
)


def _wrapped(fn):
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper.__wrapped__ = fn
    return wrapper


def _modeling_at_the_cap(class_wrappers):
    model, space = _modeling(AT_THE_CAP, helper_as_module = True)
    space["layer_forward"] = _wrapped(_wrapped(_wrapped(space["layer_forward"])))
    mixer = type(model[0])
    for _ in range(class_wrappers):
        mixer.forward = _wrapped(mixer.forward)
    return model, space


@pytest.mark.parametrize("class_wrappers", [0, 1, 3])
def test_wrapping_the_class_forward_keeps_the_plan(ns, class_wrappers):
    # unsloth_zoo's float16 gated-norm patch wraps the layer's class forward (unsloth-zoo#3925 made it the default).
    # The wrapper must not use up depth: with it counted, the conv helper is out of reach and the plan is refused.
    model, space = _modeling_at_the_cap(class_wrappers)
    callers = ns["_tree_gdn_callers"](model, GDN[0])
    assert sorted(fn.__name__ for fn in callers) == ["causal_conv1d_forward", "layer_forward"]
    plan = ns["_tree_gdn_plan"](model, GDN)
    assert [(s is space, set(n)) for s, n in plan] == [(True, set(GDN[0]))]


def test_a_helper_past_the_cap_is_still_out_of_reach(ns):
    # The cap itself is unchanged: one more call level below the class forward is not followed.
    model, space = _modeling(AT_THE_CAP, helper_as_module = True)
    space["layer_forward"] = _wrapped(_wrapped(_wrapped(_wrapped(space["layer_forward"]))))
    assert ns["_tree_gdn_plan"](model, GDN) is None


# A function the walk reaches in another namespace that names an op without reading it as a global: unsloth_zoo's
# fla_vendor._import_reference imports the torch reference inside its body, and an attribute read looks the same in
# co_names. The walk reaches it once flash-linear-attention is installed, through unsloth_zoo's CPU route for fla.
WITH_REFERENCE = (
    OPS
    + """
def forward(self, x):
    return torch_chunk_gated_delta_rule(causal_conv1d_fn(x)) + reference(x)
"""
)
NOT_A_GLOBAL_LOOKUP = {
    "local import": """
def reference(x):
    from fake_modeling import torch_chunk_gated_delta_rule as fn
    return fn(x)
""",
    "attribute": """
def reference(x):
    return ops.torch_chunk_gated_delta_rule(x)
""",
}


@pytest.mark.parametrize("kind", sorted(NOT_A_GLOBAL_LOOKUP))
def test_naming_an_op_without_a_global_lookup_is_not_a_caller(ns, kind):
    vendor = {"__name__": "fake_vendor"}
    exec(NOT_A_GLOBAL_LOOKUP[kind], vendor)
    model, space = _modeling(WITH_REFERENCE)
    space["reference"] = vendor["reference"]
    assert "torch_chunk_gated_delta_rule" in vendor["reference"].__code__.co_names
    callers = ns["_tree_gdn_callers"](model, GDN[0])
    assert [fn.__name__ for fn in callers] == ["forward"]
    # Counted as a caller, the vendor namespace joins the plan, has no such global to patch, and the tree is refused.
    plan = ns["_tree_gdn_plan"](model, GDN)
    assert [(s is space, set(n)) for s, n in plan] == [(True, set(GDN[0]))]


INSTANCE_BOUND = (
    OPS
    + """
def forward(self, x):
    return self.chunk_gated_delta_rule(self.causal_conv1d_fn(x))
"""
)


def test_kernels_bound_on_the_layer_are_refused(ns):
    # transformers < 5.16 binds the kernels in the layer's __init__: patching the namespace leaves them untouched,
    # so the plan must refuse instead of reporting that no layer reaches an op.
    model, space = _modeling(INSTANCE_BOUND)
    model[0].causal_conv1d_fn = space["causal_conv1d_fn"]
    model[0].chunk_gated_delta_rule = space["torch_chunk_gated_delta_rule"]
    assert ns["_tree_gdn_plan"](model, GDN) is None


def test_inline_family_is_planned(ns):
    model, space = _modeling(INLINE)
    plan = ns["_tree_gdn_plan"](model, GDN)
    assert [(s is space, set(n)) for s, n in plan] == [(True, set(GDN[0]))]


@pytest.mark.parametrize("helper_as_module", [False, True])
def test_family_split_across_a_helper_is_planned(ns, helper_as_module):
    model, space = _modeling(HELPER, helper_as_module)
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
