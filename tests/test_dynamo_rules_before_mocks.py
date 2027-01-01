# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

torch = pytest.importorskip("torch")
import torch._dynamo.trace_rules as trace_rules  # noqa: E402


@pytest.fixture(scope = "module")
def rules_cleared():
    # Importing the cross entropy losses, and some tests, leave them cleared like this.
    trace_rules.get_torch_obj_rule_map.cache_clear()


@pytest.fixture
def capability(monkeypatch):
    scope = {}
    exec("def capability(index = None): return (12, 0)", scope)
    monkeypatch.setattr(torch.cuda, "get_device_capability", scope["capability"])
    return scope["capability"]


def test_a_mocked_torch_function_is_traced_and_not_called_as_an_op(rules_cleared, capability):
    torch._dynamo.reset()

    def step(x):
        return x * (2 if torch.cuda.get_device_capability(0)[0] >= 12 else 3)

    compiled = torch.compile(step, backend = lambda graph, inputs: graph.forward, fullgraph = True)
    assert torch.equal(compiled(torch.ones(2)), torch.full((2,), 2.0))
    assert capability not in trace_rules.get_torch_obj_rule_map()


def test_rules_rebuilt_under_a_mock(capability):
    trace_rules.get_torch_obj_rule_map.cache_clear()
    assert capability in trace_rules.get_torch_obj_rule_map()


def test_do_not_reach_the_next_test():
    assert torch.cuda.get_device_capability in trace_rules.get_torch_obj_rule_map()
