# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A bitsandbytes optimizer resumed under UNSLOTH_OFFLOAD_OPTIMIZER_STATE builds its state one parameter at a
time: the localized (FSDP2 / TP) load_state_dict and the portable import both honour move_to_device=False, so
the device never holds every parameter's 8-bit state at once, and the resumed step is unchanged."""

import functools
import importlib.util
import inspect
import os
import sys

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "tests", "_shared"))

N_PARAMS = 16
# One 1M-element weight's two 8-bit moments are 2 MiB; all 16 at once would be 32 MiB.
ONE_PARAM_8BIT = 2 << 20


def _state_offload():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_state_offload_do15",
        os.path.join(_ROOT, "unsloth", "optimizers", "state_offload.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _models(name):
    from unsloth_models_loader import load_models_module

    module = load_models_module(name)
    assert module.__file__.startswith(os.path.join(_ROOT, "unsloth")), module.__file__
    return module


def test_host_staged_loaders_take_move_to_device():
    """The offloader only passes move_to_device=False to a loader whose signature takes it."""
    pytest.importorskip("bitsandbytes")
    offload = _state_offload()
    portable = _models("portable_resume")
    fsdp2_bnb = _models("fsdp2_bnb_optim")
    inner = torch.optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr = 0.1)
    load = functools.partial(portable._bnb_import, inner)
    assert offload._takes_move_to_device(load, inner) is True
    params = inspect.signature(fsdp2_bnb._LocalShardMixin.load_state_dict).parameters
    assert "move_to_device" in params
    assert (
        "move_to_device" in inspect.signature(fsdp2_bnb._LocalShardMixin._import_state).parameters
    )


def _cuda():
    if not torch.cuda.is_available():
        pytest.skip(reason = "bitsandbytes 8-bit optimizer state is built on a CUDA device")
    return pytest.importorskip("bitsandbytes")


def _model(seed = 0, n = N_PARAMS):
    torch.manual_seed(seed)
    return torch.nn.Sequential(*[torch.nn.Linear(1024, 1024, bias = False) for _ in range(n)]).cuda()


def _first(saved, n):
    """The checkpoint of the first n weights (the quantization workspace alone, at n = 1)."""
    keys = list(saved["state"])[:n]
    groups = [{**g, "params": [i for i in g["params"] if i in keys]} for g in saved["param_groups"]]
    return {"state": {k: saved["state"][k] for k in keys}, "param_groups": groups}


def _grads(model, seed):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    for p in model.parameters():
        p.grad = torch.randn(p.shape, device = "cuda", generator = g)


def _peak(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base, torch.cuda.memory_allocated() - base


def _state_devices(optimizer):
    return {
        t.device.type
        for s in optimizer.state.values()
        for t in s.values()
        if torch.is_tensor(t) and t.numel() > 256
    }


def _resume_and_step(
    bnb,
    saved,
    offloaded,
    load,
    n = N_PARAMS,
):
    from unsloth.models.fsdp2_bnb_optim import localize_bnb_optimizer

    model = _model(n = n)
    optimizer = bnb.optim.AdamW8bit(model.parameters(), lr = 1e-3)
    assert localize_bnb_optimizer(optimizer)
    if offloaded:
        offload = _state_offload()
        assert offload.offload_optimizer_state(optimizer, chunk_bytes = 3 << 20) is not None
    peak, held = _peak(lambda: load(model, optimizer, saved))
    if offloaded:
        assert _state_devices(optimizer) == {"cpu"}
    _grads(model, 2)
    optimizer.step()
    return peak, held, [p.detach().clone() for p in model.parameters()]


def _saved(bnb):
    """A localized AdamW8bit's own checkpoint (float32 moments), read with map_location = "cpu"."""
    from unsloth.models.fsdp2_bnb_optim import localize_bnb_optimizer

    model = _model()
    optimizer = bnb.optim.AdamW8bit(model.parameters(), lr = 1e-3)
    assert localize_bnb_optimizer(optimizer)
    _grads(model, 1)
    optimizer.step()
    cpu = lambda v: v.cpu().clone() if torch.is_tensor(v) else v
    sd = optimizer.state_dict()
    return {
        "state": {i: {k: cpu(v) for k, v in e.items()} for i, e in sd["state"].items()},
        "param_groups": sd["param_groups"],
    }


def test_localized_bnb_resume_offloaded_builds_one_parameter_at_a_time():
    bnb = _cuda()
    _models("fsdp2_bnb_optim")
    saved = _saved(bnb)
    load = lambda model, optimizer, sd: optimizer.load_state_dict(sd)
    one, _, _ = _resume_and_step(bnb, _first(saved, 1), True, load, n = 1)
    peak, held, after = _resume_and_step(bnb, saved, True, load)
    print(f"localized offloaded resume: peak {peak} held {held}, one weight {one}")
    # One weight's peak is its 8-bit moments plus the quantization workspace; holding every weight's 8-bit
    # moments on the device at once would add 15 more weights' worth (30 MiB).
    assert peak < one + 2 * ONE_PARAM_8BIT, (peak, one)
    assert held < 1 << 20, held
    _, _, reference = _resume_and_step(bnb, saved, False, load)
    for a, b in zip(after, reference):
        assert torch.equal(a, b)


def test_portable_bnb_import_offloaded_builds_one_parameter_at_a_time():
    bnb = _cuda()
    _models("fsdp2_bnb_optim")
    portable = _models("portable_resume")
    source = _model()
    torch_opt = torch.optim.AdamW(source.parameters(), lr = 1e-3)
    _grads(source, 1)
    torch_opt.step()
    named = portable.as_named_state(source, torch_opt, torch_opt.state_dict())
    cpu = lambda v: v.cpu().clone() if torch.is_tensor(v) else v
    saved = {
        "state": {n: {k: cpu(v) for k, v in e.items()} for n, e in named["state"].items()},
        "param_groups": named["param_groups"],
    }

    def load(model, optimizer, sd):
        portable.portable_load_optimizer(model, optimizer, sd)

    for localized in (False, True):
        results = []
        one = None
        for offloaded, n in ((True, 1), (True, N_PARAMS), (False, N_PARAMS)):
            model = _model(n = n)
            optimizer = bnb.optim.AdamW8bit(model.parameters(), lr = 1e-3)
            if localized:
                from unsloth.models.fsdp2_bnb_optim import localize_bnb_optimizer
                assert localize_bnb_optimizer(optimizer)
            if offloaded:
                offload = _state_offload()
                assert offload.offload_optimizer_state(optimizer, chunk_bytes = 3 << 20) is not None
            peak, held = _peak(lambda: load(model, optimizer, _first(saved, n)))
            if n == 1:
                one = peak
                continue
            if offloaded:
                print(
                    f"portable offloaded resume (localized={localized}): peak {peak} held {held}, "
                    f"one weight {one}"
                )
                assert _state_devices(optimizer) == {"cpu"}
                assert peak < one + 2 * ONE_PARAM_8BIT, (localized, peak, one)
                assert held < 1 << 20, (localized, held)
            _grads(model, 2)
            optimizer.step()
            results.append([p.detach().clone() for p in model.parameters()])
        for a, b in zip(*results):
            assert torch.equal(a, b)
