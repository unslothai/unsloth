# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Unsloth's non-reentrant checkpoint with offload hooks around a selective checkpoint (context_fn), on CPU.

From torch 2.16 checkpoint(..., context_fn = SAC) raises inside an active saved_tensors_hooks context unless
respect_saved_tensors_hooks is passed (2.15 warns). The wrapper enters the offload hooks around the call, so
it picks the 2.15 default (False) when torch takes the argument and the caller did not choose."""

import functools
import importlib.util
import inspect
import os
import warnings

import pytest
import torch
import torch.utils.checkpoint as torch_checkpoint

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRISTINE = getattr(torch_checkpoint.checkpoint, "_unsloth_original", torch_checkpoint.checkpoint)
TAKES_KWARG = "respect_saved_tensors_hooks" in inspect.signature(PRISTINE).parameters


def _module():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_non_reentrant_checkpoint_sac",
        os.path.join(HERE, "unsloth", "models", "non_reentrant_checkpoint.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Hooks:
    def __init__(self):
        self.packed = 0

    def __call__(self, function):
        def pack(t):
            self.packed += 1
            return t

        return torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t)


def _sac():
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
    def policy(ctx, op, *args, **kwargs):
        if op == torch.ops.aten.mm.default:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return functools.partial(create_selective_checkpoint_contexts, policy)


def _f(x, w):
    return torch.mm(x, w).sin().sum()


def _inputs():
    torch.manual_seed(0)
    return (
        torch.randn(4, 8, requires_grad = True),
        torch.randn(8, 8, requires_grad = True),
    )


def _grads(call):
    x, w = _inputs()
    call(_f, x, w).backward()
    return x.grad, w.grad


def test_selective_checkpoint_inside_offload_hooks_runs_and_matches_eager():
    hooks = _Hooks()
    wrapper = _module().non_reentrant_checkpoint(PRISTINE, hooks)
    with warnings.catch_warnings():
        # 2.15 warns when the argument is left unset: the wrapper must set it.
        warnings.simplefilter("error", FutureWarning)
        got = _grads(lambda f, *a: wrapper(f, *a, context_fn = _sac()))
    want = _grads(lambda f, *a: f(*a))
    for g, e in zip(got, want):
        torch.testing.assert_close(g, e)
    assert hooks.packed > 0


@pytest.mark.skipif(not TAKES_KWARG, reason = "this torch has no respect_saved_tensors_hooks")
def test_a_caller_choice_wins():
    counts = {}
    for respect in (False, True):
        hooks = _Hooks()
        wrapper = _module().non_reentrant_checkpoint(PRISTINE, hooks)
        _grads(lambda f, *a: wrapper(f, *a, context_fn = _sac(), respect_saved_tensors_hooks = respect))
        counts[respect] = hooks.packed
    # True routes the SAC-saved mm output through the hooks as well.
    assert counts[True] > counts[False]
    hooks = _Hooks()
    wrapper = _module().non_reentrant_checkpoint(PRISTINE, hooks)
    _grads(lambda f, *a: wrapper(f, *a, context_fn = _sac()))
    assert hooks.packed == counts[False]


@pytest.mark.parametrize("takes_kwarg", [True, False])
def test_kwarg_only_added_for_a_context_fn_and_a_torch_that_takes_it(takes_kwarg):
    seen = []

    if takes_kwarg:

        def original(
            function,
            *args,
            use_reentrant = None,
            context_fn = None,
            respect_saved_tensors_hooks = None,
            **kwargs,
        ):
            seen.append(respect_saved_tensors_hooks)
            return function(*args)
    else:

        def original(
            function,
            *args,
            use_reentrant = None,
            context_fn = None,
            **kwargs,
        ):
            seen.append(kwargs.get("respect_saved_tensors_hooks", "absent"))
            return function(*args)

    hooks = _Hooks()
    module = _module()
    wrapper = module.non_reentrant_checkpoint(original, hooks)
    x = torch.ones(2)
    wrapper(lambda t: t + 1, x)
    wrapper(lambda t: t + 1, x, context_fn = _sac())
    no_hooks = module.non_reentrant_checkpoint(original, None)
    no_hooks(lambda t: t + 1, x, context_fn = _sac())
    if takes_kwarg:
        assert seen == [None, False, None]
    else:
        assert seen == ["absent", "absent", "absent"]
