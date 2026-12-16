# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os

import pytest
import torch
from real_accelerator import has_real_cuda

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

needs_cuda = pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")

_CAP = 16 << 20


def _module():
    path = os.path.join(_ROOT, "unsloth", "optimizers", "state_offload.py")
    spec = importlib.util.spec_from_file_location("_unsloth_state_offload_tiles", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Embedding(8192, 512),
        torch.nn.Linear(512, 512),
        torch.nn.GELU(),
        torch.nn.Linear(512, 256),
    ).cuda()


def _batches(steps):
    g = torch.Generator(device = "cuda").manual_seed(1)
    return [torch.randint(0, 8192, (8, 64), device = "cuda", generator = g) for _ in range(steps)]


def _run(
    cls,
    kw,
    offload,
    steps = 4,
    measure = False,
):
    model = _model()
    optimizer = cls(model.parameters(), lr = 1e-3, weight_decay = 0.01, **kw)
    offloader = _module().offload_optimizer_state(optimizer, chunk_bytes = _CAP) if offload else None
    peaks = []
    for x in _batches(steps):
        model(x).float().pow(2).mean().backward()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        optimizer.step()
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - before)
        optimizer.zero_grad(set_to_none = True)
    return model, optimizer, offloader, peaks


def _state(optimizer, model):
    out = []
    for p in model.parameters():
        for key, value in sorted(optimizer.state[p].items()):
            out.append((key, value.detach().cpu().clone()))
    return out


_CASES = [
    (torch.optim.AdamW, {"foreach": True}),
    (torch.optim.AdamW, {"foreach": False}),
    (torch.optim.AdamW, {"fused": True}),
    (torch.optim.Adam, {"foreach": True, "amsgrad": True}),
]


@needs_cuda
@pytest.mark.parametrize("overlap", ["1", "0"])
@pytest.mark.parametrize("cls,kw", _CASES)
def test_ranges_match_the_unoffloaded_step(monkeypatch, cls, kw, overlap):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_OVERLAP", overlap)
    ref, ref_opt, _, _ = _run(cls, kw, offload = False)
    got, got_opt, offloader, _ = _run(cls, kw, offload = True)
    assert offloader.tiled_steps == 4
    for a, b in zip(ref.parameters(), got.parameters()):
        assert torch.equal(a, b)
    sa, sb = _state(ref_opt, ref), _state(got_opt, got)
    assert [k for k, _ in sa] == [k for k, _ in sb]
    for (_, a), (_, b) in zip(sa, sb):
        assert torch.equal(a, b)
    params = set(got.parameters())
    assert set(got_opt.state) == params
    assert all(v.device.type == "cpu" for s in got_opt.state.values() for v in s.values())
    assert all(e[0] in params for e in offloader.buffers)
    sd = got_opt.state_dict()
    assert sorted(sd["state"]) == list(range(len(params)))
    assert sd["state"][0]["exp_avg"].shape == (8192, 512)
    assert float(sd["state"][0]["step"]) == 4


@needs_cuda
def test_a_weight_over_the_cap_stages_no_more_than_the_cap(monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_OVERLAP", "1")
    _, _, _, peaks = _run(torch.optim.AdamW, {"foreach": True}, offload = True)
    assert max(peaks) <= _CAP + (8 << 20), [p >> 20 for p in peaks]


@needs_cuda
def test_kill_switch_stages_the_weight_whole(monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_TILE", "0")
    _, _, offloader, peaks = _run(torch.optim.AdamW, {"foreach": True}, offload = True)
    assert offloader.tiled_steps == 0
    assert max(peaks) >= 32 << 20


@needs_cuda
@pytest.mark.parametrize("cls,kw", [_CASES[0], _CASES[2]])
def test_resume_mid_training_matches_an_uninterrupted_run(monkeypatch, cls, kw):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_OVERLAP", "1")
    module = _module()
    ref, ref_opt, _, _ = _run(cls, kw, offload = False, steps = 4)
    batches = _batches(4)

    def train(model, optimizer, xs):
        for x in xs:
            model(x).float().pow(2).mean().backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none = True)

    model = _model()
    optimizer = cls(model.parameters(), lr = 1e-3, weight_decay = 0.01, **kw)
    first = module.offload_optimizer_state(optimizer, chunk_bytes = _CAP)
    train(model, optimizer, batches[:2])
    assert first.tiled_steps == 2
    saved = optimizer.state_dict()
    weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    del model, optimizer, first

    resumed = _model()
    resumed.load_state_dict(weights)
    optimizer = cls(resumed.parameters(), lr = 1e-3, weight_decay = 0.01, **kw)
    second = module.offload_optimizer_state(optimizer, chunk_bytes = _CAP)
    optimizer.load_state_dict(saved)
    train(resumed, optimizer, batches[2:])
    torch.cuda.synchronize()
    assert second.tiled_steps == 2
    for a, b in zip(ref.parameters(), resumed.parameters()):
        assert torch.equal(a, b)
    for (ka, a), (kb, b) in zip(_state(ref_opt, ref), _state(optimizer, resumed)):
        assert ka == kb and torch.equal(a, b)


@needs_cuda
def test_a_tiny_cap_keeps_the_range_count_bounded():
    module = _module()
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3, foreach = True)
    offloader = module.offload_optimizer_state(optimizer, chunk_bytes = 1)
    model(_batches(1)[0]).float().pow(2).mean().backward()
    plan = offloader._tile_plan(optimizer, [p for p in model.parameters() if p.grad is not None])
    # Only the 4M-element embedding is large enough to split; 1024 element ranges would be 4096 calls.
    assert list(plan) == [model[0].weight]
    ranges = plan[model[0].weight][0]
    assert len(ranges) <= module._TILE_MAX_RANGES
    assert all(b - a >= module._TILE_MIN_ELEMENTS for a, b in ranges[:-1])
