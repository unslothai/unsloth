# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""bitsandbytes Lion and AdEMAMix (8-bit and 32-bit) under native FSDP2, stepped on the local shards (gloo
world of 2, CPU, bitsandbytes' CPU kernels). Both updates are elementwise, as AdamW's, so:

* the local-shard optimizer equals bitsandbytes stepping each rank's plain shard (bitwise), 32-bit Lion equals
  one process stepping the full tensors (bitwise), and the 8-bit ones stay close to it (blocks differ);
* the full optimizer state round-trips (Lion: state1 only; AdEMAMix: state1 holds both EMAs, (2, *shape)), its
  shapes are the full parameter's (world size independent), and a step after the reload equals one without it;
* a Trainer with optim = 'lion_8bit' / 'ademamix_8bit' keeps bitsandbytes on the local shards (it was refused
  before) and a checkpoint resume ends on the same weights as the uninterrupted run;
* UNSLOTH_FSDP2_BNB_LOCAL=0 still refuses them (torch has no Lion / AdEMAMix to switch to)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import datetime  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402
from test_fsdp2_native_trainer_ckpt_gloo import _free_port, _model, _stub_unsloth_save  # noqa: E402
from test_fsdp2_native_trainer_args_gloo import _install_wrapped_trainer_init  # noqa: E402
from test_fsdp2_native_bnb_8bit_gloo import (  # noqa: E402
    _SHAPES,
    _Toy,
    _grads,
    _groups,
    _locals,
    _raw,
    _set_grads,
)

if getattr(pytest.importorskip("bitsandbytes"), "__unsloth_shim__", False):
    # Only `import unsloth` puts the stand-in in place (always on Windows). Spawned ranks take over sys.path.
    sys.path.append(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "bnb_shim"
        )
    )

# name -> (bitsandbytes class name, kwargs, 8-bit state)
_OPTIMS = {
    "lion_8bit": ("Lion", {"optim_bits": 8}, True),
    "lion_32bit": ("Lion", {"optim_bits": 32}, False),
    "paged_lion_8bit": ("Lion", {"optim_bits": 8, "is_paged": True}, True),
    "ademamix_8bit": ("AdEMAMix", {"optim_bits": 8}, True),
    "ademamix_8bit_sched": ("AdEMAMix", {"optim_bits": 8, "t_alpha": 5, "t_beta3": 5}, True),
    "ademamix_32bit": ("AdEMAMix", {"optim_bits": 32}, False),
    "sgd_8bit": ("SGD", {"optim_bits": 8, "momentum": 0.9}, True),
    "sgd_32bit": ("SGD", {"optim_bits": 32, "momentum": 0.9}, False),
    "rmsprop_8bit": ("RMSprop", {"optim_bits": 8}, True),
    "adagrad_8bit": ("Adagrad", {"optim_bits": 8}, True),
}
# fp32 elementwise updates: the shards' result equals one process over the full tensors, bit for bit.
_EXACT = ("lion_32bit", "ademamix_32bit", "sgd_32bit")


def _build(name, groups):
    import bitsandbytes as bnb
    cls_name, kwargs, _ = _OPTIMS[name]
    return getattr(bnb.optim, cls_name)(groups, lr = 1e-2, weight_decay = 0.01, **kwargs)


def _case_unit(rank, tmp, name):
    import bitsandbytes as bnb
    from torch.distributed.device_mesh import init_device_mesh

    from unsloth.models.fsdp2_bnb_optim import is_local_shard_bnb_optimizer, localize_bnb_optimizer

    mesh = init_device_mesh("cpu", (2,))
    model = _Toy(mesh, 0)
    optimizer = _build(name, _groups(model))
    res = {"localized": bool(localize_bnb_optimizer(optimizer))}
    if not res["localized"]:
        return res
    assert is_local_shard_bnb_optimizer(optimizer)

    # bitsandbytes over this rank's plain shards, with one process's 8-bit choice (full numel >= min_8bit_size).
    manager = bnb.optim.GlobalOptimManager.get_instance()
    local0 = _locals(model)
    ref = {n: torch.nn.Parameter(t.clone()) for n, t in local0.items() if t.numel() > 0}
    for n, p in ref.items():
        manager.override_config(
            p, "min_8bit_size", 0 if getattr(model, n).numel() >= 4096 else 10**9
        )
    ref_opt = _build(
        name,
        [
            {"params": [ref[n] for n in ("w", "b", "row") if n in ref]},
            {"params": [ref[n] for n in ("odd", "mis", "rep") if n in ref], "lr": 5e-3},
        ],
    )
    # One process over the full tensors.
    single = {
        n: torch.nn.Parameter(
            (
                getattr(model, n).full_tensor() if n in _SHAPES else getattr(model, n).detach()
            ).clone()
        )
        for n in local0
    }
    single_opt = _build(
        name,
        [
            {"params": [single[n] for n in ("w", "b", "row")]},
            {"params": [single[n] for n in ("odd", "mis", "rep")], "lr": 5e-3},
        ],
    )
    for step in range(3):
        if step == 2:
            for opt in (optimizer, ref_opt, single_opt):
                opt.param_groups[0]["lr"] = 2e-3
        grads = _grads(step)
        _set_grads(model, grads)
        for n, p in ref.items():
            g = getattr(model, n).grad
            p.grad = (g._local_tensor if hasattr(g, "_local_tensor") else g).clone()
        for n, p in single.items():
            p.grad = grads[n].clone()
        optimizer.step()
        ref_opt.step()
        single_opt.step()
        optimizer.zero_grad(set_to_none = True)
    now = _locals(model)
    res["vs_shard_bnb"] = max((now[n] - ref[n].detach()).abs().max().item() for n in ref)
    res["moved"] = min((now[n] - local0[n]).abs().max().item() for n in ref)
    rel = {}
    for n in local0:
        got = getattr(model, n)
        got = got.full_tensor() if n in _SHAPES else got.detach()
        rel[n] = ((got - single[n].detach()).norm() / (single[n].detach().norm() + 1e-12)).item()
    res["vs_single_rel"] = max(rel.values())
    res["state_keys"] = sorted(k for k in optimizer.state[model.w] if k.startswith("state"))
    res["dtype_w"] = str(optimizer.state[model.w]["state1"].dtype)

    native = sys.modules["unsloth.models.fsdp2_native"]
    path = os.path.join(tmp, f"optimizer_{name}.pt")
    native.native_save_optimizer(model, optimizer, path)  # collective, written by rank 0
    full = torch.load(path, map_location = "cpu", weights_only = True)
    res["full_shapes"] = {
        n: {k: list(v.shape) for k, v in full["state"][n].items() if k.startswith("state")}
        for n in local0
    }
    # The exported (world size independent) state against one process's, read as its kernel reads it.
    from unsloth.models.fsdp2_bnb_optim import _dequantize

    res["state_vs_single_rel"] = max(
        ((full["state"][n][k] - want).norm() / (want.norm() + 1e-12)).item()
        for n in local0
        for k in full["state"][n]
        if k.startswith("state")
        for want in [_dequantize(single_opt.state[single[n]], k, single[n].device).cpu()]
    )
    if name in _EXACT:  # fp32 elementwise: the full state equals one process's, bit for bit
        res["full_vs_single"] = max(
            (full["state"][n][k] - single_opt.state[single[n]][k].cpu()).abs().max().item()
            for n in local0
            for k in full["state"][n]
            if k.startswith("state")
        )
    model2 = _Toy(mesh, 0)
    with torch.no_grad():
        for (_, p), (_, q) in zip(model.named_parameters(), model2.named_parameters()):
            (q._local_tensor if hasattr(q, "_local_tensor") else q).copy_(
                p._local_tensor if hasattr(p, "_local_tensor") else p
            )
    optimizer2 = _build(name, _groups(model2))
    localize_bnb_optimizer(optimizer2)
    native.native_load_optimizer(model2, optimizer2, path)
    raw1, raw2 = _raw(optimizer, model), _raw(optimizer2, model2)
    mismatch = []
    for n in raw1:
        if sorted(raw1[n]) != sorted(raw2[n]):
            mismatch.append((n, sorted(raw1[n]), sorted(raw2[n])))
            continue
        for k, v in raw1[n].items():
            if not (torch.equal(v, raw2[n][k]) if torch.is_tensor(v) else v == raw2[n][k]):
                mismatch.append((n, k))
    res["reload_mismatch"] = mismatch
    before, after = optimizer.state_dict()["state"], optimizer2.state_dict()["state"]
    res["reload_state_rel"] = max(
        (
            (
                (a := getattr(before[i][k], "full_tensor", lambda: before[i][k])())
                - getattr(after[i][k], "full_tensor", lambda: after[i][k])()
            ).norm()
            / (a.norm() + 1e-12)
        ).item()
        for i in before
        for k in before[i]
        if k.startswith("state")
    )
    grads = _grads(7)
    _set_grads(model, grads)
    _set_grads(model2, grads)
    optimizer.step()
    optimizer2.step()
    a, b = _locals(model), _locals(model2)
    res["after_reload_step_diff"] = max((a[n] - b[n]).abs().max().item() for n in a if a[n].numel())
    return res


def _case_positional(rank, tmp, name):
    """One GPU's optimizer.pt (keyed by position, 8-bit codes) resumed into the local-shard optimizer."""
    import copy

    from torch.distributed.device_mesh import init_device_mesh

    from unsloth.models.fsdp2_bnb_optim import localize_bnb_optimizer

    mesh = init_device_mesh("cpu", (2,))
    model = _Toy(mesh, 0)
    single = {
        n: torch.nn.Parameter(
            (p.full_tensor() if hasattr(p, "full_tensor") else p.detach()).clone()
        )
        for n, p in model.named_parameters()
    }
    single_opt = _build(
        name,
        [
            {"params": [single[n] for n in ("w", "b", "row")]},
            {"params": [single[n] for n in ("odd", "mis", "rep")], "lr": 5e-3},
        ],
    )
    for step in range(2):
        grads = _grads(step)
        for n, p in single.items():
            p.grad = grads[n].clone()
        single_opt.step()
    saved = copy.deepcopy(single_opt.state_dict())
    with torch.no_grad():
        for n, p in model.named_parameters():
            (p._local_tensor if hasattr(p, "_local_tensor") else p).copy_(
                torch.distributed.tensor.distribute_tensor(
                    single[n].detach(), mesh, p.placements
                )._local_tensor
                if hasattr(p, "_local_tensor")
                else single[n].detach()
            )
    optimizer = _build(name, _groups(model))
    assert localize_bnb_optimizer(optimizer)
    native = sys.modules["unsloth.models.fsdp2_native"]
    native.native_load_optimizer(model, optimizer, saved)
    full = optimizer.state_dict()["state"]
    names = [n for n in ("w", "b", "row", "odd", "mis", "rep")]
    res = {"state_rel": 0.0, "steps": []}
    for i, n in enumerate(names):
        ref = single_opt.state[single[n]]
        entry = full[i]
        res["steps"].append(int(entry["step"]))
        for key in ("state1", "state2"):
            if key not in ref:
                assert key not in entry, (n, key)
                continue
            got = entry[key]
            got = got.full_tensor() if hasattr(got, "full_tensor") else got
            want = ref[key]
            if want.dtype == torch.uint8:
                from unsloth.models.fsdp2_bnb_optim import _dequantize
                want = _dequantize(ref, key, want.device)
            rel = ((got.float() - want.float()).norm() / (want.float().norm() + 1e-12)).item()
            res["state_rel"] = max(res["state_rel"], rel)
    grads = _grads(5)
    _set_grads(model, grads)
    for n, p in single.items():
        p.grad = grads[n].clone()
    optimizer.step()
    single_opt.step()
    res["after_step_rel"] = max(
        (
            (
                (p.full_tensor() if hasattr(p, "full_tensor") else p.detach()) - single[n].detach()
            ).norm()
            / (single[n].detach().norm() + 1e-12)
        ).item()
        for n, p in model.named_parameters()
    )
    return res


def _trainer_case(
    tmp,
    optim,
    resume_from = None,
    max_steps = 4,
):
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments

    _install_wrapped_trainer_init()
    rows = [{"input_ids": list(range(5, 37)), "labels": list(range(5, 37))}] * 8
    args = TrainingArguments(
        output_dir = os.path.join(tmp, "out_" + optim),
        report_to = [],
        use_cpu = True,
        optim = optim,
        max_steps = max_steps,
        learning_rate = 1e-4,
        per_device_train_batch_size = 1,
        lr_scheduler_type = "linear",
        save_strategy = "steps",
        save_steps = 2,
        logging_steps = 1,
        seed = 0,
        data_seed = 0,
    )
    trainer = Trainer(model = _model(False, 1, tmp), args = args, train_dataset = Dataset.from_list(rows))
    trainer.train(resume_from_checkpoint = resume_from)
    return trainer


def _case_trainer(rank, tmp, optim):
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    native = _load_native()
    _stub_unsloth_save()
    trainer = _trainer_case(tmp, optim)
    inner = native._inner_optimizer(trainer.optimizer)
    res = {
        "optim": str(getattr(trainer.args.optim, "value", trainer.args.optim)),
        "cls": type(inner).__name__,
        "name": getattr(inner, "optimizer_name", None),
        "local_shards": getattr(type(inner), "_unsloth_fsdp2_local_shards", False),
        "losses": [h["loss"] for h in trainer.state.log_history if "loss" in h],
    }
    model = native._native_root(trainer.model)
    final = {
        n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
        for n, p in model.named_parameters()
    }
    ckpt = os.path.join(tmp, "out_" + optim, "checkpoint-2")
    dist.barrier()
    resumed = _trainer_case(tmp, optim, resume_from = ckpt)
    again = {
        n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
        for n, p in native._native_root(resumed.model).named_parameters()
    }
    res["resume_diff"] = max((again[n] - final[n]).abs().max().item() for n in final)
    res["resume_steps"] = resumed.state.global_step
    return res


def _case_liveness(rank, tmp, arg):
    """How many decoded float32 moment shards are alive at each gather / decode of a full CPU export."""
    import weakref

    from torch.distributed.device_mesh import init_device_mesh

    from unsloth.models import fsdp2_bnb_optim as bo

    name, writer = arg
    mesh = init_device_mesh("cpu", (2,))
    model = _Toy(mesh, 0)
    optimizer = _build(name, _groups(model))
    assert bo.localize_bnb_optimizer(optimizer)
    for step in range(2):
        _set_grads(model, _grads(step))
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
    decoded, peak = [], {"gather": 0, "decode": 0}
    dequantize, gather = bo._dequantize, bo._gather_to_cpu

    def alive():
        return sum(ref() is not None for ref in decoded)

    def settled():
        # gloo's worker may still hold the last gather's shard after the wait; only the non-writer waits it out.
        deadline = time.monotonic() + (2.0 if rank != writer else 0.0)
        while alive() and time.monotonic() < deadline:
            time.sleep(0.005)
        return alive()

    depth = [0]

    def counting_dequantize(raw, key, *a, **k):
        # Only an 8-bit key's float32 copy (a 32-bit key returns the live state itself); AdEMAMix recurses.
        top = depth[0] == 0 and raw[key].dtype == torch.uint8
        if top:
            peak["decode"] = max(peak["decode"], settled())
        depth[0] += 1
        try:
            value = dequantize(raw, key, *a, **k)
        finally:
            depth[0] -= 1
        if top:
            decoded.append(weakref.ref(value))
        return value

    def counting_gather(*a, **k):
        peak["gather"] = max(peak["gather"], alive())
        return gather(*a, **k)

    bo._dequantize, bo._gather_to_cpu = counting_dequantize, counting_gather
    try:
        with bo.full_cpu_state_export(optimizer, writer):
            state = optimizer.state_dict()["state"]
    finally:
        bo._dequantize, bo._gather_to_cpu = dequantize, gather
    keep = rank == writer
    values = [v for entry in state.values() for k, v in entry.items() if k.startswith("state")]
    return {
        "decoded": len(decoded),
        "peak": peak,
        "on_writer": all(
            (v is not None and v.device.type == "cpu") if keep else v is None for v in values
        ),
    }


def _worker(rank, world, port, out, case, tmp, arg):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
        UNSLOTH_FSDP2 = "1",
    )
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        _load_native()
        res = {
            "unit": _case_unit,
            "trainer": _case_trainer,
            "positional": _case_positional,
            "liveness": _case_liveness,
        }[case](rank, tmp, arg)
        out.put((rank, res))
    except Exception as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run(
    case,
    tmp_path,
    arg,
    timeout = 300,
):
    import torch.multiprocessing as mp

    out = mp.get_context("spawn").Queue()
    procs = mp.start_processes(
        _worker,
        args = (2, _free_port(), out, case, str(tmp_path), arg),
        nprocs = 2,
        join = False,
        start_method = "spawn",
    )
    deadline = time.time() + timeout
    try:
        while not procs.join(timeout = 5):
            if time.time() > deadline:
                for p in procs.processes:
                    p.kill()
                pytest.fail(
                    f"{case}: the ranks did not finish within {timeout} s (hung collective)"
                )
    except mp.ProcessExitedException as exc:
        pytest.fail(f"{case}: a rank died ({exc})")
    results = {}
    while not out.empty():
        rank, r = out.get(timeout = 5)
        results[rank] = r
    assert sorted(results) == [0, 1], results
    for rank, r in results.items():
        print("LION_ADEMAMIX_RESULT", case, arg, rank, r)
        assert "crash" not in r, r["crash"]
    return results


_CPU_FSDP2 = pytest.mark.skipif(
    not hasattr(torch.distributed, "init_process_group")
    or not torch.distributed.is_gloo_available(),
    reason = "needs torch.distributed with gloo",
)


@_CPU_FSDP2
@pytest.mark.parametrize("name", list(_OPTIMS))
def test_lion_and_ademamix_step_local_shards_like_bitsandbytes(name, tmp_path):
    results = _run("unit", tmp_path, name)
    eight_bit = _OPTIMS[name][2]
    ademamix = name.startswith("ademamix")
    for rank, r in results.items():
        assert r["localized"], r
        assert r["vs_shard_bnb"] == 0.0, r  # bitwise bitsandbytes on the plain shard
        assert r["moved"] > 0.0, r
        assert r["dtype_w"] == ("torch.uint8" if eight_bit else "torch.float32"), r
        assert r["state_keys"] == (["state1", "state2"] if ademamix else ["state1"]), r
        # one process: exact for fp32; the 8-bit blocks differ.
        assert r["vs_single_rel"] < (1e-12 if name in _EXACT else 2e-2), r
        assert r["reload_mismatch"] == [] and r["reload_state_rel"] == 0.0, r
        assert r["state_vs_single_rel"] < (1e-12 if name in _EXACT else 2e-2), r
        assert r["after_reload_step_diff"] == 0.0, r
    full = results[0]["full_shapes"]
    for n, shape in {**_SHAPES, "rep": (4096,)}.items():
        want = (
            {"state1": [2, *shape], "state2": list(shape)} if ademamix else {"state1": list(shape)}
        )
        assert full[n] == want, (n, full[n])
    if name in _EXACT:
        assert results[0]["full_vs_single"] == 0.0, results[0]


@_CPU_FSDP2
@pytest.mark.parametrize("writer", [0, 1])
@pytest.mark.parametrize("name", ["ademamix_8bit", "lion_8bit"])
def test_full_cpu_export_frees_each_decoded_moment_before_the_next(name, writer, tmp_path):
    # The full CPU export gathers each moment as it is decoded: at a gather only that moment's float32 shard is
    # alive (AdEMAMix: not also state2), and none of the previous parameter's is alive at the next decode.
    # Counted on the rank that does not write (it keeps nothing): on a CPU mesh the writer's output can be
    # the decoded tensor itself.
    results = _run("liveness", tmp_path, (name, writer))
    for rank, r in results.items():
        assert r["decoded"] > 0 and r["on_writer"], r
    assert results[1 - writer]["peak"] == {"gather": 1, "decode": 0}, results[1 - writer]


@_CPU_FSDP2
@pytest.mark.parametrize("name", ["lion_8bit", "lion_32bit", "ademamix_8bit", "ademamix_32bit"])
def test_one_gpu_checkpoint_resumes_into_local_shards(name, tmp_path):
    # A positional (one GPU) Lion / AdEMAMix optimizer.pt keeps its own moments: no Adam renaming, none dropped.
    results = _run("positional", tmp_path, name)
    for rank, r in results.items():
        assert r["steps"] == [2] * 6, r
        if name in _EXACT:
            assert r["state_rel"] == 0.0 and r["after_step_rel"] == 0.0, r
        else:  # requantized into each shard's own 8-bit blocks
            assert r["state_rel"] < 2e-2 and r["after_step_rel"] < 2e-2, r


@_CPU_FSDP2
@pytest.mark.parametrize("optim", ["lion_8bit", "ademamix_8bit"])
def test_trainer_keeps_lion_and_ademamix_and_resumes(optim, tmp_path):
    pytest.importorskip("datasets")
    results = _run("trainer", tmp_path, optim, timeout = 600)
    want_name = "lion" if optim.startswith("lion") else "ademamix"
    for rank, r in results.items():
        assert r["optim"] == optim, r
        assert r["name"] == want_name and r["local_shards"] is True, r
        assert r["losses"] and all(x == x for x in r["losses"]), r
        assert r["resume_steps"] == 4, r
        assert r["resume_diff"] == 0.0, r


@pytest.mark.parametrize(
    "optim", ["lion_8bit", "paged_lion_32bit", "ademamix", "paged_ademamix_8bit"]
)
def test_swap_keeps_lion_and_ademamix_and_refuses_them_when_local_is_off(optim, monkeypatch):
    native = _load_native()
    monkeypatch.setattr(native, "_bnb_local_shards_available", lambda cpu_shards = False: True)
    args = types.SimpleNamespace(optim = optim)
    assert native._swap_bnb_optimizer(args) is False
    assert args.optim == optim
    monkeypatch.setattr(native, "_bnb_local_shards_available", lambda cpu_shards = False: False)
    with pytest.raises(ValueError, match = "adamw_torch"):
        native._swap_bnb_optimizer(args)
    assert args.optim == optim


def test_supports_local_shards_covers_elementwise_bitsandbytes_only():
    import bitsandbytes as bnb

    _load_native()  # unsloth.models without `import unsloth`, which needs a GPU
    from unsloth.models.fsdp2_bnb_optim import supports_local_shards

    p = [torch.nn.Parameter(torch.zeros(8))]
    for cls, kwargs in (
        (bnb.optim.Lion8bit, {}),
        (bnb.optim.Lion32bit, {}),
        (bnb.optim.PagedLion8bit, {}),
        (bnb.optim.AdEMAMix8bit, {}),
        (bnb.optim.AdEMAMix, {"optim_bits": 32}),
        (bnb.optim.PagedAdEMAMix8bit, {}),
        (bnb.optim.AdamW8bit, {}),
        (bnb.optim.SGD8bit, {"lr": 1e-3, "momentum": 0.9}),
        (bnb.optim.RMSprop8bit, {}),
        (bnb.optim.Adagrad8bit, {}),
    ):
        assert supports_local_shards(cls(p, **kwargs)), cls.__name__
    # Per-tensor trust ratios (LAMB, LARS) are not shard local.
    assert not supports_local_shards(bnb.optim.LAMB8bit(p))
    assert not supports_local_shards(bnb.optim.LARS8bit(p, lr = 1e-3, momentum = 0.9))


def test_the_stand_in_steps_shards_and_refuses_lamb_and_lars():
    """The SGD, Adagrad, LAMB and LARS cases again, with Unsloth's stand-in as `bitsandbytes`."""
    here = os.path.dirname(os.path.abspath(__file__))
    shim = os.path.join(os.path.dirname(here), "unsloth", "bnb_shim")
    path = os.pathsep.join([shim, *filter(None, [os.environ.get("PYTHONPATH")])])
    name = "test_bnb_optimizer_that_cannot_step_shards_is_refused_when_built"
    proc = subprocess.run(
        [
            sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", __file__,
            os.path.join(here, "test_fsdp2_native_bnb_8bit_gloo.py"),
            "-k", f"supports_local_shards_covers or sgd_8bit or adagrad_8bit or {name}",
        ],
        env = dict(os.environ, PYTHONPATH = path, UNSLOTH_BNB_SHIM = "1"),
        capture_output = True, text = True,
    )  # fmt: skip
    assert proc.returncode == 0 and "4 passed" in proc.stdout, proc.stdout[-4000:]


def test_portable_import_into_a_plain_bitsandbytes_optimizer():
    # A one GPU resume of a portable (torch Adam form) checkpoint imports into a bitsandbytes AdamW that was never
    # localized: _LocalShardMixin._import_state runs on the plain instance.
    import bitsandbytes as bnb

    _load_native()
    from unsloth.models.fsdp2_bnb_optim import _dequantize
    from unsloth.models.portable_resume import _bnb_import

    for optim_bits in (8, 32):
        p = torch.nn.Parameter(torch.zeros(4096))
        opt = bnb.optim.AdamW([p], lr = 1e-3, optim_bits = optim_bits, min_8bit_size = 0)
        g = torch.Generator().manual_seed(0)
        exp_avg = torch.randn(4096, generator = g) * 1e-2
        exp_avg_sq = torch.rand(4096, generator = g) * 1e-4
        saved = {
            "state": {0: {"step": torch.tensor(3.0), "exp_avg": exp_avg, "exp_avg_sq": exp_avg_sq}},
            "param_groups": [
                {**{k: v for k, v in opt.param_groups[0].items() if k != "params"}, "params": [0]}
            ],
        }
        _bnb_import(opt, saved)
        raw = opt.state[p]
        assert raw["step"] == 3
        for key, want in (("state1", exp_avg), ("state2", exp_avg_sq)):
            got = _dequantize(raw, key, "cpu") if raw[key].dtype == torch.uint8 else raw[key]
            rel = ((got - want).norm() / want.norm()).item()
            assert rel < (2e-2 if optim_bits == 8 else 1e-7), (optim_bits, key, rel)


@pytest.mark.parametrize("n", [300, 3000, 4096, 5000, 100])
def test_ademamix_8bit_flat_absmax_layout(n, monkeypatch):
    # bitsandbytes' CUDA AdEMAMix 8-bit kernel reads the second EMA's block i at absmax1.view(-1)[(n + i * 256) // 256]
    # (the CPU kernel: one row per EMA). Export / import must read and write that layout; emulated here on CPU.
    import unsloth.models.fsdp2_bnb_optim as bo

    monkeypatch.setattr(bo, "_ademamix_flat_absmax", lambda device_type: True)
    import bitsandbytes as bnb

    p = torch.nn.Parameter(torch.zeros(n))
    opt = bnb.optim.AdEMAMix8bit([p], lr = 1e-3, min_8bit_size = 0)
    p.grad = torch.ones(n)
    opt.step()
    raw = opt.state[p]
    g = torch.Generator().manual_seed(n)
    values = torch.stack([torch.randn(n, generator = g) * 1e-2, torch.randn(n, generator = g) * 3e-2])
    bo._quantize_into(values, raw["qmap1"], raw["state1"], raw["absmax1"])
    blocks = raw["absmax1"].shape[1]
    flat = raw["absmax1"].reshape(-1)
    code = raw["qmap1"].float()
    j = torch.arange(n)
    kernel = torch.stack(
        [
            code[raw["state1"][0].long()] * flat[j // 256],
            code[raw["state1"][1].long()] * flat[(n + (j // 256) * 256) // 256],
        ]
    )
    rel = ((kernel - values).norm(dim = 1) / values.norm(dim = 1)).max().item()
    # n < 256: both EMAs share the one slot, the first quantized at the (larger) second's scale
    assert rel < (5e-2 if n < 256 else 2e-2), rel
    assert torch.equal(bo._dequantize(raw, "state1", "cpu"), kernel)
    rows = torch.zeros_like(raw["absmax1"])
    row_codes = torch.zeros_like(raw["state1"])
    bo._quantize_into(values, raw["qmap1"], row_codes, rows)
    row_raw = {"state1": row_codes, "qmap1": raw["qmap1"], "absmax1": rows}
    by_rows = bo._dequantize(row_raw, "state1", "cpu")
    monkeypatch.setattr(bo, "_ademamix_flat_absmax", lambda device_type: True)
    assert torch.equal(bo._dequantize(row_raw, "state1", "cpu"), by_rows)
    if n % 256:
        assert flat[2 * blocks - 1] == 0  # never written by the kernel
    else:  # aligned: the same as one row per EMA
        monkeypatch.setattr(bo, "_ademamix_flat_absmax", lambda device_type: False)
        assert torch.equal(bo._dequantize(raw, "state1", "cpu"), kernel)


@pytest.mark.parametrize("flat", [True, False])
def test_ademamix_8bit_misaligned_state_is_32bit_under_the_flat_kernel(flat, monkeypatch):
    # Where the kernel shares one absmax slot between the EMAs (CUDA, numel % 256 != 0), the state stays 32-bit.
    import bitsandbytes as bnb

    _load_native()
    import unsloth.models.fsdp2_bnb_optim as bo

    monkeypatch.setattr(bo, "_ademamix_flat_absmax", lambda device_type: flat)
    params = [torch.nn.Parameter(torch.zeros(n)) for n in (5000, 4096)]
    opt = bnb.optim.AdEMAMix8bit(params, lr = 1e-3, min_8bit_size = 0)
    assert bo.localize_bnb_optimizer(opt)
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    dtypes = [opt.state[p]["state1"].dtype for p in params]
    assert dtypes == [torch.float32 if flat else torch.uint8, torch.uint8], dtypes
