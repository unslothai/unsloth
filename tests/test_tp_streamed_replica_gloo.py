# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""generate under tensor parallel with offload_layers (models/tp_streamed_replica.py) on two gloo CPU ranks: the
offloaded layers are gathered whole into host RAM and streamed, then the training swap goes on over the shards."""

import contextlib
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_tp_replica_gloo as base  # noqa: E402

SWAPPED = [0, 1]


class _Anything:
    def __init__(self, *args, **kwargs):
        pass

    def query(self):
        return True

    def elapsed_time(self, other):
        return 0.0

    def __getattr__(self, name):
        return lambda *a, **k: None


def _cpu_block_swap():
    """unsloth_zoo's BlockSwap with torch.cuda's streams and events stood in for, as its own CPU tests run it."""
    os.environ["UNSLOTH_DISABLE_PINNED_MEMORY"] = "1"
    for name in ("Stream", "Event", "current_stream", "synchronize"):
        setattr(torch.cuda, name, _Anything)
    torch.cuda.stream = lambda s: contextlib.nullcontext()
    torch.cuda.current_device = lambda: 0
    torch.cuda.max_memory_allocated = lambda *a: 0
    from unsloth_zoo.block_swap import BlockSwap

    return BlockSwap


def _case_streamed(rank, world, tmp, arch):
    error = base._import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    from unsloth import FastLanguageModel
    from unsloth.models import _utils, layout_offload, tp_native, tp_replica

    os.environ["UNSLOTH_TP_STREAM_GENERATE"] = "1"
    BlockSwap, cpu = _cpu_block_swap(), torch.device("cpu")
    _utils._attach_block_swap = lambda model, indices, depth, device = None: BlockSwap(
        _utils.find_decoder_layers(model), indices, prefetch_depth = depth, device = cpu
    )
    layout_offload.StageHost._budget = staticmethod(lambda: None)
    repo, overrides = base.ARCHS[arch]
    model, plain = (base.build(repo, overrides) for _ in range(2))
    ids = base._batch(model)
    for m in (model, plain):
        tp_native.apply_tensor_parallel(m, base._mesh(world))
        base._train(m, ids, 2, tp_native.tp_clip_grad_norm_)
    prompt = ids[:1, :5]
    layers = _utils.find_decoder_layers(model)
    training = BlockSwap(layers, SWAPPED, prefetch_depth = 1, device = cpu)
    layers._unsloth_block_swap = model._unsloth_block_swap = training
    model.__dict__[layout_offload.INSTALLED] = True
    sharded = dict(model.named_parameters())
    out = {"greedy": [], "rounds": []}
    for inference in (False, True):  # rollout, training step, rollout, ...
        with torch.inference_mode(inference):
            out["greedy"].append(
                [
                    base._generate(m, prompt, do_sample = False, max_new_tokens = 8)
                    for m in (model, plain)
                ]
            )
        for m in (model, plain):
            m.train()
        grads = []
        for m in (model, plain):
            m(input_ids = ids, labels = ids, use_cache = False).loss.backward()
            grads.append(
                {
                    n: p.grad.full_tensor()
                    for n, p in m.named_parameters()
                    if p.grad is not None and tp_native._is_dtensor(p.grad)
                }
            )
            m.zero_grad(set_to_none = True)
        out["rounds"].append(
            dict(
                grads = bool(grads[0])
                and all(torch.equal(g, grads[1][n]) for n, g in grads[0].items()),
                back = layers._unsloth_block_swap is training and bool(training.handles),
                same = all(p is sharded[n] for n, p in model.named_parameters()),
            )
        )
    FastLanguageModel.for_inference(model)
    whole = layers._unsloth_block_swap
    out["streams"] = whole is not training and whole.indices == SWAPPED
    base._generate(model, prompt, do_sample = False, max_new_tokens = 3)
    out["whole_bytes"] = whole.host_bytes() > training.host_bytes()
    FastLanguageModel.for_training(model)
    out["released"] = not tp_replica.replica_active(model) and not whole.blocks

    def no_room(*args, **kwargs):
        raise RuntimeError("no room")

    plan, tp_replica._plan = tp_replica._plan, no_room
    try:
        base._generate(model, prompt, do_sample = False, max_new_tokens = 3)
        out["refused"] = False
    except RuntimeError as error:
        out["refused"] = (
            "no room" in str(error)
            and layers._unsloth_block_swap is training
            and bool(training.handles)
            and all(p is sharded[n] for n, p in model.named_parameters())
        )
    finally:
        tp_replica._plan = plan
    # A refused generate leaves nothing behind: the next one works.
    out["greedy"].append(
        [base._generate(m, prompt, do_sample = False, max_new_tokens = 8) for m in (model, plain)]
    )
    return out


base.CASES["streamed"] = _case_streamed


@pytest.mark.parametrize("arch", ["llama", "qwen3"])
def test_generate_streams_the_offloaded_layers_whole(arch):
    base.skip_unsupported(arch)
    for res in _spawn(arch):
        for got, want in res["greedy"]:
            assert got == want
        assert all(all(r.values()) for r in res["rounds"]), res["rounds"]
        assert res["streams"] and res["whole_bytes"] and res["released"] and res["refused"], res


def _spawn(arch):
    # The child imports this module, which registers the case.
    base._worker = _child
    try:
        return base._spawn("streamed", 2, arch = arch)
    finally:
        base._worker = _REAL_WORKER


_REAL_WORKER = base._worker


def _child(*args):
    _REAL_WORKER(*args)
