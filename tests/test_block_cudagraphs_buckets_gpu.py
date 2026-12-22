# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Block CUDA graph length buckets on a real GPU with real cudagraph trees: bucketed lengths keep
graphs on past the 2-shape cap, each bucket records once and then replays, weights match eager over
gradient accumulation; an unbucketed third length still turns graphs off."""

import importlib.util
import os
import sys

import pytest
import torch
from real_accelerator import has_real_cuda

pytestmark = pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")

_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models"
)
H = 256


def _load():
    spec = importlib.util.spec_from_file_location(
        "_ublock_compile_cg_buckets_gpu", os.path.join(_DIR, "_block_compile.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bc = _load()


def _forward(self, hidden_states, **kwargs):
    x = self.norm(hidden_states)
    return hidden_states + self.down(torch.nn.functional.silu(self.up(x)))


def _init(self):
    torch.nn.Module.__init__(self)
    self.norm = torch.nn.LayerNorm(H)
    self.up = torch.nn.Linear(H, 4 * H)
    self.down = torch.nn.Linear(4 * H, H)


class EagerBucketBlock(torch.nn.Module):
    __init__ = _init
    forward = _forward


class GpuBucketDecoderLayer(torch.nn.Module):
    __init__ = _init
    forward = _forward


bc._wrap(GpuBucketDecoderLayer, {**bc._COMPILE_OPTIONS, "triton.cudagraphs": True})


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)
    torch._dynamo.reset()
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    monkeypatch.setattr(bc, "_CUDAGRAPH_MAX_SHAPES", 2)
    monkeypatch.setattr(bc, "_BUCKETS_PER_OCTAVE", 4)
    yield
    torch._dynamo.reset()
    torch.cuda.empty_cache()


def _records(monkeypatch):
    from torch._inductor import cudagraph_trees as T

    count = {"record": 0, "replay": 0}
    manager = T.CUDAGraphTreeManager
    record, execute = manager.record_function, manager.execute_node

    def counted_record(this, *a, **k):
        count["record"] += 1
        return record(this, *a, **k)

    def counted_execute(this, *a, **k):
        count["replay"] += 1
        return execute(this, *a, **k)

    monkeypatch.setattr(manager, "record_function", counted_record)
    monkeypatch.setattr(manager, "execute_node", counted_execute)
    return count


def _train(
    lengths,
    checkpoint,
    after = None,
):
    from torch.utils.checkpoint import checkpoint as ckpt

    torch.manual_seed(0)
    graphed = torch.nn.ModuleList(GpuBucketDecoderLayer() for _ in range(3)).cuda().train()
    eager = torch.nn.ModuleList(EagerBucketBlock() for _ in range(3)).cuda().train()
    eager.load_state_dict(graphed.state_dict())
    opts = [torch.optim.SGD(m.parameters(), lr = 0.1) for m in (graphed, eager)]
    losses = {"graphed": [], "eager": []}
    for step, L in enumerate(lengths):
        g = torch.Generator(device = "cuda").manual_seed(step)
        xs = [torch.randn(2, L, H, device = "cuda", generator = g) for _ in range(2)]
        for name, layers, opt in (("graphed", graphed, opts[0]), ("eager", eager, opts[1])):
            for x in xs:
                y = x.clone().requires_grad_(checkpoint)
                for layer in layers:
                    y = ckpt(layer, y, use_reentrant = True) if checkpoint else layer(y)
                loss = y.float().square().mean()
                loss.backward()
                losses[name].append(loss.item())
            opt.step()
            opt.zero_grad(set_to_none = True)
        if after is not None:
            torch.cuda.synchronize()
            after(step)
    torch.testing.assert_close(losses["graphed"], losses["eager"], rtol = 2e-3, atol = 2e-4)
    for (name, p), q in zip(graphed.named_parameters(), eager.parameters()):
        torch.testing.assert_close(
            p, q, rtol = 2e-3, atol = 2e-4, msg = lambda m, name = name: f"{name}: {m}"
        )


@pytest.mark.parametrize("checkpoint", [False, True])
def test_bucketed_lengths_keep_graphs_on_and_replay(monkeypatch, checkpoint):
    count = _records(monkeypatch)
    lengths = [128, 160, 192, 224, 128, 160, 192, 224, 128, 224]
    seen = []
    _train(lengths, checkpoint, after = lambda s: seen.append(dict(count)))
    assert bc._CUDAGRAPH_STATE["off"] is None  # four bucket shapes, past the 2-shape cap
    # The second pass over the same four buckets records nothing new, only replays.
    assert seen[-1]["record"] == seen[3]["record"], seen
    assert seen[-1]["replay"] > seen[3]["replay"], seen


def test_unbucketed_lengths_still_turn_graphs_off(monkeypatch):
    _train([128, 130, 140, 128], checkpoint = False)
    assert bc._CUDAGRAPH_STATE["off"] == "shapes"
