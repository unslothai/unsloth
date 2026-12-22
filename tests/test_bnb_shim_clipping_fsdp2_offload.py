# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The stand-in's clipping under the FSDP2 local-shard optimizer and the optimizer-state offload chunk loop, CPU:
resuming a checkpoint saved without percentile clipping with clipping on moves the weights on the first resumed
step (the FSDP2 loader allocates a zero history that must be seeded, not clipped against), on 2 Gloo ranks,
through the optimizer state dict, the native full optimizer.pt and the native sharded checkpoint, also after a
save made before the first resumed step; a sharded or full checkpoint with clipping history resumes on another
world size (2 -> 1 and 1 -> 2 ranks) with a fresh history; an invalid per-weight percentile or optim_bits
override on a later weight is refused before any weight steps, in the FSDP2 step loop (2 Gloo ranks) and in the
offload chunk loop (one chunk per weight)."""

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
_FORMATS = ("local", "pt", "dcp")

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
import copy
import torch.distributed as dist
from torch.distributed.tensor import Shard, distribute_tensor, init_device_mesh
from unsloth.models import fsdp2_native as native
from unsloth.models.fsdp2_bnb_optim import localize_bnb_optimizer
mode, directory = sys.argv[1], sys.argv[2]
dist.init_process_group("gloo")
world = dist.get_world_size()
mesh = init_device_mesh("cpu", (world,))

def weight():
    return torch.nn.Parameter(distribute_tensor(torch.ones(512), mesh, [Shard(0)]))

def model_for(w):
    model = torch.nn.Module()
    model.register_parameter("weight", w)
    return model

def save(opt, w, fmt, name):
    if fmt == "local":
        return copy.deepcopy(opt.state_dict())
    path = os.path.join(directory, f"{{name}}.{{fmt}}")
    if fmt == "pt":
        native.native_save_optimizer(model_for(w), opt, path)
    else:
        native.native_save_optimizer_sharded(model_for(w), opt, path)
    dist.barrier()
    return path

def load(opt, w, fmt, checkpoint):
    if fmt == "local":
        opt.load_state_dict(copy.deepcopy(checkpoint))
    else:
        native.native_load_optimizer(model_for(w), opt, checkpoint)

def first_move(opt, w, steps = 3):
    for i in range(1, steps + 1):
        before = w.to_local().detach().clone()
        w.grad = torch.ones_like(w)
        opt.step()
        if not torch.equal(w.to_local(), before):
            return i
    return None

def make(params, bits, percentile):
    opt = bnb.optim.AdamW(params, lr = 0.1, betas = (0.0, 0.999), weight_decay = 0.0, optim_bits = bits,
                          min_8bit_size = 0, percentile_clipping = percentile)
    assert localize_bnb_optimizer(opt)
    return opt

def history(bits = 32):
    # a percentile-5 run that stepped once: a real, nonzero clipping history on every rank
    w = weight()
    opt = make([w], bits, 5)
    w.grad = torch.ones_like(w)
    opt.step()
    opt.zero_grad(set_to_none = True)
    return opt, w

def finish():
    # os._exit skips interpreter teardown, where a joinable Gloo thread can std::terminate (exit -6) a finished rank.
    if dist.get_rank() == 0:
        print("OUT " + json.dumps(out), flush = True)
    dist.barrier()
    dist.destroy_process_group()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

def resume_resized(fmt, saved_world):
    w = weight()
    opt = make([w], 32, 5)
    try:
        load(opt, w, fmt, os.path.join(directory, f"history_ws{{saved_world}}.{{fmt}}"))
    except Exception as e:
        return type(e).__name__
    return first_move(opt, w)

if mode == "save":  # the history checkpoints another world size resumes
    for fmt in ("pt", "dcp"):
        opt, w = history()
        save(opt, w, fmt, f"history_ws{{world}}")
if mode.startswith("load_"):  # load_<fmt>_<saved world size>: resume it on this world size
    _, fmt, saved_world = mode.split("_")
    out[f"resized_{{fmt}}_{{saved_world}}_{{world}}"] = resume_resized(fmt, int(saved_world))
if mode == "kernel":  # the stand-in blind to the marker, as the bitsandbytes CUDA kernel: the wrapper seeds
    import bitsandbytes.optim.optimizer as stand_in
    stand_in._GNORM_UNSEEDED = "_unsloth_marker_not_read"
    for fmt in {_FORMATS!r}:
        for bits in (8, 32):
            w = weight()
            source = make([w], bits, 100)
            w.grad = torch.zeros_like(w)
            source.step()
            checkpoint = save(source, w, fmt, f"kernel_plain_{{bits}}")
            w = weight()
            opt = make([w], bits, 5)
            load(opt, w, fmt, checkpoint)
            resaved = save(opt, w, fmt, f"kernel_resaved_{{bits}}")
            out[f"kernel_{{fmt}}_{{bits}}"] = first_move(opt, w)
            w = weight()
            opt = make([w], bits, 5)
            load(opt, w, fmt, resaved)
            out[f"kernel_resaved_{{fmt}}_{{bits}}"] = first_move(opt, w)
if mode != "main":
    finish()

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

# 1b. the same through each checkpoint format, and after a save made before the first resumed step
for fmt in {_FORMATS!r}:
    for bits in (8, 32):
        w = weight()
        source = make([w], bits, 100)
        w.grad = torch.zeros_like(w)
        source.step()
        checkpoint = save(source, w, fmt, f"plain_{{bits}}")
        w = weight()
        opt = make([w], bits, 5)
        load(opt, w, fmt, checkpoint)
        resaved = save(opt, w, fmt, f"resaved_{{bits}}")
        out[f"native_{{fmt}}_{{bits}}"] = first_move(opt, w)
        w = weight()
        opt = make([w], bits, 5)
        load(opt, w, fmt, resaved)
        out[f"resaved_{{fmt}}_{{bits}}"] = first_move(opt, w)

# 1c. a restored, nonzero history is kept: the first step is clipped against it, not re-seeded
for fmt in {_FORMATS!r}:
    opt, w = history()
    checkpoint = save(opt, w, fmt, "history_same")
    w = weight()
    opt = make([w], 32, 5)
    load(opt, w, fmt, checkpoint)
    out[f"kept_{{fmt}}"] = torch.equal(opt.state[w]["gnorm_vec"], torch.full((100,), 256.0)) and not opt.state[w].get(
        "_unsloth_gnorm_vec_unseeded", False
    )

# 1d. this world size's history checkpoints, for the 1-rank resume
for fmt in ("pt", "dcp"):
    opt, w = history()
    save(opt, w, fmt, f"history_ws{{world}}")

# 2. an invalid override on the second weight is refused before the first weight steps
manager = bnb.optim.GlobalOptimManager.get_instance()
for key, bad in [("percentile_clipping", b) for b in {_BAD!r}] + [("optim_bits", 16)]:
    manager.initialize()
    x, y = weight(), weight()
    opt = make([x, y], 32, 100)
    manager.register_parameters([x, y])
    manager.override_config(y, key, bad)
    x.grad, y.grad = torch.ones_like(x), torch.ones_like(y)
    try:
        opt.step()
        error = None
    except (ValueError, NotImplementedError) as e:
        error = type(e).__name__
    out[f"invalid_{{bad}}"] = dict(
        error = error,
        x_unchanged = bool(torch.equal(x.to_local(), torch.ones_like(x.to_local()))),
        x_step = int(opt.state.get(x, {{}}).get("step", 0)),
    )
    manager.initialize()
finish()
"""
)

OFFLOAD = (
    PRELUDE
    + f"""
from unsloth.optimizers.state_offload import _StateOffloader
manager = bnb.optim.GlobalOptimManager.get_instance()
for key, bad in [("percentile_clipping", b) for b in {_BAD!r} + (5,)] + [("optim_bits", 16)]:
    manager.initialize()
    first, second = [torch.nn.Parameter(torch.ones(64)) for _ in range(2)]
    params = [first, second]
    opt = bnb.optim.AdamW(params, lr = 0.1, weight_decay = 0.0)
    manager.register_parameters(params)
    manager.override_config(second, key, bad)
    for p in params:
        p.grad = torch.ones_like(p)
    offloader = _StateOffloader(opt, pin_memory = False, chunk_bytes = 512)
    assert offloader._chunks(params) == [[first], [second]]
    try:
        offloader._step_params(opt, (), {{}}, params)
        error = None
    except (ValueError, NotImplementedError) as e:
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


def _ranks(
    script,
    n,
    mode,
    directory,
    check = True,
):
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(n),
            str(script),
            mode,
            str(directory),
        ],
        capture_output = True,
        text = True,
        env = _env(),
        timeout = 600,
        cwd = REPO,
    )
    if not check and proc.returncode != 0:
        return {"error": proc.stderr[-4000:]}
    return _out(proc)


@pytest.fixture(scope = "module")
def fsdp2(tmp_path_factory):
    dist = pytest.importorskip("torch.distributed")
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(
            reason = "the FSDP2 cases spawn 2 CPU ranks, which need torch.distributed with Gloo"
        )
    try:
        from torch.distributed.tensor import Shard, distribute_tensor, init_device_mesh  # noqa: F401
    except ImportError:
        pytest.skip(
            reason = "the FSDP2 cases need the public torch.distributed.tensor (torch >= 2.5)"
        )
    directory = tmp_path_factory.mktemp("fsdp2_clip")
    script = directory / "worker.py"
    script.write_text(textwrap.dedent(FSDP2))
    # 1 and 2 ranks save clipping history (2 ranks also run the other cases); then each resumes on the other
    out = _ranks(script, 1, "save", directory)
    out.update(_ranks(script, 2, "main", directory))
    out.update(_ranks(script, 2, "kernel", directory))
    for fmt in ("pt", "dcp"):
        for saved, loaded in ((2, 1), (1, 2)):
            result = _ranks(script, loaded, f"load_{fmt}_{saved}", directory, check = False)
            out[f"resized_{fmt}_{saved}_{loaded}"] = result.get(
                f"resized_{fmt}_{saved}_{loaded}", result
            )
    return out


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


@pytest.mark.parametrize("fmt", _FORMATS)
@pytest.mark.parametrize("bits", [8, 32])
def test_fsdp2_checkpoint_without_history_moves_on_first_step(fsdp2, fmt, bits):
    # Before (pt): torch's full-state load template kept its zero-gradient-step history, read as restored.
    assert fsdp2[f"native_{fmt}_{bits}"] == 1, fsdp2


@pytest.mark.parametrize("fmt", _FORMATS)
@pytest.mark.parametrize("bits", [8, 32])
def test_fsdp2_save_before_first_step_keeps_history_unseeded(fsdp2, fmt, bits):
    # Before: the re-save exported the pending zero history and the next resume clipped against it.
    assert fsdp2[f"resaved_{fmt}_{bits}"] == 1, fsdp2


@pytest.mark.parametrize("fmt", _FORMATS)
@pytest.mark.parametrize("bits", [8, 32])
def test_fsdp2_wrapper_seeds_history_for_bitsandbytes_kernel(fsdp2, fmt, bits):
    # bitsandbytes fills the history only on step 1, so the FSDP2 wrapper seeds it before a resumed step.
    assert fsdp2[f"kernel_{fmt}_{bits}"] == 1, fsdp2
    assert fsdp2[f"kernel_resaved_{fmt}_{bits}"] == 1, fsdp2


@pytest.mark.parametrize("fmt", _FORMATS)
def test_fsdp2_restored_history_is_kept(fsdp2, fmt):
    assert fsdp2[f"kept_{fmt}"] is True, fsdp2


@pytest.mark.parametrize("fmt", ["pt", "dcp"])
@pytest.mark.parametrize("saved, loaded", [(2, 1), (1, 2)])
def test_fsdp2_history_resumes_on_another_world_size(fsdp2, fmt, saved, loaded):
    # Before (dcp): the mesh-sized history failed dcp.load's size check before the loader could drop it.
    assert fsdp2[f"resized_{fmt}_{saved}_{loaded}"] == 1, fsdp2


@pytest.mark.parametrize("bad", _BAD + (16,))
def test_fsdp2_invalid_override_refused_before_any_weight_steps(fsdp2, bad):
    result = fsdp2[f"invalid_{bad}"]
    error = "NotImplementedError" if bad == 16 else "ValueError"
    assert result == dict(error = error, x_unchanged = True, x_step = 0), result


@pytest.mark.parametrize("bad", _BAD + (16,))
def test_offload_chunks_invalid_override_refused_before_any_chunk_steps(offload, bad):
    result = offload[str(bad)]
    assert result == dict(
        error = "NotImplementedError" if bad == 16 else "ValueError",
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
