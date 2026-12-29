# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The replica builder must peel offload wrappers past a retired graph, or it refuses the replica."""

from __future__ import annotations

import pytest
import torch

hooks = pytest.importorskip("diffusers.hooks", reason = "diffusers is not importable here")
HookRegistry, ModelHook = hooks.HookRegistry, hooks.ModelHook

from core.inference import diffusion_cuda_graph as cg
from core.inference import diffusion_multigpu as mg


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(mg.MULTIGPU_ENV, raising = False)
    monkeypatch.delenv(mg.CFG_PARALLEL_ENV, raising = False)
    yield


class _Dit(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)

    def forward(self, hidden_states):
        return self.proj(hidden_states)


class _NewForwardHook(ModelHook):
    def new_forward(self, module, *args, **kwargs):
        return self.fn_ref.original_forward(*args, **kwargs)


def _wrapped_chain(fn):
    out, seen = [], 0
    while fn is not None and seen < 16:
        seen += 1
        out.append(fn)
        fn = getattr(fn, "__wrapped__", None)
    return out


def _armed_then_hooked(*hooks):
    dit = _Dit()
    early = cg.GraphedForward(dit).enable()
    assert dit.__dict__["forward"] is early
    registry = HookRegistry.check_if_exists_or_initialize(dit)
    for name, hook in hooks:
        registry.register_hook(hook, name)
    cg.uninstall_all((early,))
    return dit, early


@pytest.mark.parametrize(
    "hooks",
    [
        (("group_offloading", ModelHook()),),
        (("group_offloading", ModelHook()), ("layer_execution_tracker", ModelHook())),
        (("group_offloading", _NewForwardHook()),),
    ],
    ids = ["one_hook", "two_hooks", "new_forward_hook"],
)
def test_retired_graph_leaves_no_link_in_the_hook_chain(hooks):
    dit, early = _armed_then_hooked(*hooks)
    slot = dit.__dict__["forward"]
    assert all(link is not early for link in _wrapped_chain(slot))
    for ref in dit._diffusers_hook._fn_refs:
        assert getattr(ref, "forward", None) is not early
        assert getattr(ref, "original_forward", None) is not early
    # update_wrapper's copied attributes must not keep the graph or its cache reachable.
    for link in _wrapped_chain(slot):
        state = getattr(link, "__dict__", None) or {}
        assert "cache" not in state and "module" not in state
    x = torch.randn(2, 4)
    torch.testing.assert_close(dit(x), dit.proj(x))
    assert early.stats["eager_calls"] == 0


def test_replica_builds_after_the_resident_graph_was_replaced():
    dit, _early = _armed_then_hooked(("group_offloading", ModelHook()))
    router = mg.CfgParallelRouter(dit, primary = "cpu", secondary = "cpu")
    assert router.had_override
    dit.forward = router
    replica = mg.build_replica(dit, torch.device("cpu"))
    assert replica is not dit
    x = torch.randn(2, 4)
    torch.testing.assert_close(replica(x), dit.proj(x))


def test_a_live_unknown_root_override_is_still_refused():
    dit = _Dit()
    dit.__dict__["forward"] = lambda hidden_states: hidden_states
    HookRegistry.check_if_exists_or_initialize(dit).register_hook(ModelHook(), "group_offloading")
    router = mg.CfgParallelRouter(dit, primary = "cpu", secondary = "cpu")
    dit.forward = router
    with pytest.raises(RuntimeError, match = "cannot be reproduced on a replica"):
        mg.build_replica(dit, torch.device("cpu"))


def test_retired_graph_leaves_no_link_in_an_accelerate_offload_hook():
    acc = pytest.importorskip("accelerate.hooks", reason = "accelerate is not importable here")

    class Denoiser(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.ones(()))

        def forward(
            self,
            x,
            return_dict = False,
        ):
            return x + self.offset

    module = Denoiser()
    retired = cg.GraphedForward(module).enable()
    acc.add_hook_to_module(module, acc.CpuOffload(execution_device = "cpu"))
    cg.uninstall_all((retired,))
    assert module._old_forward is not retired
    with torch.no_grad():
        torch.testing.assert_close(module(torch.ones(2)), torch.full((2,), 2.0))
    assert retired.stats["eager_calls"] == 0
    acc.remove_hook_from_module(module)
    assert module.forward is not retired
    assert not isinstance(module.forward, cg.GraphedForward)
