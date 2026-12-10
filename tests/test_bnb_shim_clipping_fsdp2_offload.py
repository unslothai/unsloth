# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The stand-in's clipping under the FSDP2 local-shard optimizer and the optimizer-state offload chunk loop, CPU:
resuming a checkpoint saved without percentile clipping with clipping on moves the weights on the first resumed
step (the FSDP2 loader allocates a zero history that must be seeded, not clipped against), on 2 Gloo ranks; an
invalid per-weight percentile override on a later weight is refused before any weight steps, in the FSDP2 step
loop (2 Gloo ranks) and in the offload chunk loop (one chunk per weight)."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO, "unsloth")
_BAD = (-1, 101, 5.5)

PRELUDE = f"""
import importlib.machinery as M, importlib.util, json, os, sys, types
spec = importlib.util.spec_from_file_location("_unsloth_bnb_shim", {os.path.join(ROOT, "bnb_shim", "__init__.py")!r})
shim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shim)
assert shim.install()
for name, path in (
    ("unsloth", {ROOT!r}),
    ("unsloth.models", {os.path.join(ROOT, "models")!r}),
    ("unsloth.optimizers", {os.path.join(ROOT, "optimizers")!r}),
):
    pkg = types.ModuleType(name); pkg.__path__ = [path]
    pkg.__spec__ = M.ModuleSpec(name, None, is_package = True); pkg.__spec__.submodule_search_locations = [path]
    sys.modules[name] = pkg
import torch
import bitsandbytes as bnb
assert bnb.optim.optimizer.__file__.startswith({ROOT!r}), bnb.optim.optimizer.__file__
torch.set_num_threads(1)
out = {{}}
"""

FSDP2 = (
    PRELUDE
    + f"""
import torch.distributed as dist
from torch.distributed.tensor import Shard, distribute_tensor, init_device_mesh
from unsloth.models.fsdp2_bnb_optim import localize_bnb_optimizer
dist.init_process_group("gloo")
mesh = init_device_mesh("cpu", (dist.get_world_size(),))

def weight():
    return torch.nn.Parameter(distribute_tensor(torch.ones(512), mesh, [Shard(0)]))

def make(params, bits, percentile):
    opt = bnb.optim.AdamW(params, lr = 0.1, betas = (0.0, 0.999), weight_decay = 0.0, optim_bits = bits,
                          min_8bit_size = 0, percentile_clipping = percentile)
    assert localize_bnb_optimizer(opt)
    return opt

# 1. resume a clipping-off checkpoint with percentile clipping on
for bits in (8, 32):
    w = weight()
    saved = make([w], bits, 100)
    w.grad = torch.zeros_like(w)
    saved.step()
    checkpoint = saved.state_dict()
    assert "gnorm_vec" not in checkpoint["state"][0]
    for percentile in (0, 5):
        w = weight()
        opt = make([w], bits, percentile)
        opt.load_state_dict(checkpoint)
        first = None
        for i in range(1, 6):
            before = w.to_local().detach().clone()
            w.grad = torch.ones_like(w)
            opt.step()
            if first is None and not torch.equal(w.to_local(), before):
                first = i
        out[f"resume_{{bits}}_{{percentile}}"] = first

# 2. an invalid override on the second weight is refused before the first weight steps
manager = bnb.optim.GlobalOptimManager.get_instance()
for bad in {_BAD!r}:
    manager.initialize()
    x, y = weight(), weight()
    opt = make([x, y], 32, 100)
    manager.register_parameters([x, y])
    manager.override_config(y, "percentile_clipping", bad)
    x.grad, y.grad = torch.ones_like(x), torch.ones_like(y)
    try:
        opt.step()
        error = None
    except ValueError as e:
        error = type(e).__name__
    out[f"invalid_{{bad}}"] = dict(
        error = error,
        x_unchanged = bool(torch.equal(x.to_local(), torch.ones_like(x.to_local()))),
        x_step = int(opt.state.get(x, {{}}).get("step", 0)),
    )
    manager.initialize()
if dist.get_rank() == 0:
    print("OUT " + json.dumps(out), flush = True)
dist.destroy_process_group()
"""
)

OFFLOAD = (
    PRELUDE
    + f"""
from unsloth.optimizers.state_offload import _StateOffloader
manager = bnb.optim.GlobalOptimManager.get_instance()
for bad in {_BAD!r} + (5,):
    manager.initialize()
    first, second = [torch.nn.Parameter(torch.ones(64)) for _ in range(2)]
    params = [first, second]
    opt = bnb.optim.AdamW(params, lr = 0.1, weight_decay = 0.0)
    manager.register_parameters(params)
    manager.override_config(second, "percentile_clipping", bad)
    for p in params:
        p.grad = torch.ones_like(p)
    offloader = _StateOffloader(opt, pin_memory = False, chunk_bytes = 512)
    assert offloader._chunks(params) == [[first], [second]]
    try:
        offloader._step_params(opt, (), {{}}, params)
        error = None
    except ValueError as e:
        error = type(e).__name__
    out[str(bad)] = dict(
        error = error,
        first_unchanged = bool(torch.equal(first.detach(), torch.ones(64))),
        second_unchanged = bool(torch.equal(second.detach(), torch.ones(64))),
        first_step = int(opt.state.get(first, {{}}).get("step", 0)),
        grads_kept = all(p.grad is not None for p in params) if error else None,
    )
    manager.initialize()
print("OUT " + json.dumps(out), flush = True)
"""
)


def _env():
    env = dict(
        os.environ, UNSLOTH_BNB_SHIM = "1", UNSLOTH_BNB_SHIM_QUIET = "1", CUDA_VISIBLE_DEVICES = ""
    )
    env.pop("PYTHONPATH", None)
    return env


def _out(proc):
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-8000:]
    return json.loads([l for l in proc.stdout.splitlines() if l.startswith("OUT ")][-1][4:])


@pytest.fixture(scope = "module")
def fsdp2(tmp_path_factory):
    dist = pytest.importorskip("torch.distributed")
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(
            reason = "the FSDP2 cases spawn 2 CPU ranks, which need torch.distributed with Gloo"
        )
    script = tmp_path_factory.mktemp("fsdp2_clip") / "worker.py"
    script.write_text(textwrap.dedent(FSDP2))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            "2",
            str(script),
        ],
        capture_output = True,
        text = True,
        env = _env(),
        timeout = 600,
        cwd = REPO,
    )
    return _out(proc)


@pytest.fixture(scope = "module")
def offload():
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(OFFLOAD)],
        capture_output = True,
        text = True,
        env = _env(),
        timeout = 300,
        cwd = REPO,
    )
    return _out(proc)


@pytest.mark.parametrize("bits", [8, 32])
@pytest.mark.parametrize("percentile", [0, 5])
def test_fsdp2_resume_without_history_moves_on_first_step(fsdp2, bits, percentile):
    # Before: the loader's zero history clipped every resumed update for ~95-100 steps.
    assert fsdp2[f"resume_{bits}_{percentile}"] == 1, fsdp2


@pytest.mark.parametrize("bad", _BAD)
def test_fsdp2_invalid_override_refused_before_any_weight_steps(fsdp2, bad):
    result = fsdp2[f"invalid_{bad}"]
    assert result == dict(error = "ValueError", x_unchanged = True, x_step = 0), result


@pytest.mark.parametrize("bad", _BAD)
def test_offload_chunks_invalid_override_refused_before_any_chunk_steps(offload, bad):
    result = offload[str(bad)]
    assert result == dict(
        error = "ValueError",
        first_unchanged = True,
        second_unchanged = True,
        first_step = 0,
        grads_kept = True,
    ), result


def test_offload_chunks_valid_override_still_steps(offload):
    result = offload["5"]
    assert (
        result["error"] is None and not result["first_unchanged"] and not result["second_unchanged"]
    )
    assert result["first_step"] == 1, result
