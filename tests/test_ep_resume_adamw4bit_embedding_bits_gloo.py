# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""base_lrs must cover every regrouped group, or the split embedding group's lr stays frozen."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))

_TIMEOUT_S = 60
EMB = 160 * 32  # above min_4bit_numel, so the 4-bit side really packs the embedding moments


def _kind(st):
    return "m_codes" if "m_codes" in st else "state1" if "state1" in st else "exp_avg"


_KIND = {4: "m_codes", 8: "state1", 32: "exp_avg"}


def _build(bits, rank):
    from types import SimpleNamespace

    from unsloth.optimizers.adamw_4bit import AdamW4bitFromTrainer

    torch.manual_seed(0)
    model = torch.nn.Module()
    model.embed_tokens = torch.nn.Embedding(160, 32)
    model.experts = torch.nn.Parameter(torch.randn(2, 32, 64) * 0.02 + rank)
    model.proj = torch.nn.Linear(32, 32)
    model.lm_head = torch.nn.Linear(32, 160, bias = False)
    decay = [n for n, _ in model.named_parameters() if "bias" not in n]
    groups = [
        {"params": [p for n, p in model.named_parameters() if n in decay], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if n not in decay], "weight_decay": 0.0},
    ]
    opt = AdamW4bitFromTrainer(groups, lr = 1e-3, embedding_bits = bits, embedding_numels = (EMB,))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 - s / 10)
    trainer = SimpleNamespace(
        model = model,
        optimizer = opt,
        lr_scheduler = scheduler,
        args = SimpleNamespace(),
        save_model = lambda *a, **k: None,
        get_decay_parameter_names = lambda m: decay,
        accelerator = SimpleNamespace(
            backward = lambda *a, **k: None, prepare_model = lambda *a, **k: None
        ),
    )
    return model, opt, scheduler, trainer


def _train(model, opt, scheduler, steps, rank):
    for s in range(steps):
        g = torch.Generator().manual_seed(100 * rank + s)
        for p in model.parameters():
            p.grad = torch.randn(p.shape, generator = g)
        opt.step()
        scheduler.step()


def _case(rank, world, tmp, saved_bits, bits):
    from torch.distributed.device_mesh import init_device_mesh
    from transformers.trainer import SCHEDULER_NAME
    from unsloth_models_loader import load_models_module

    epn = load_models_module("ep_native")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    model, opt, scheduler, _ = _build(saved_bits, rank)
    setattr(model, epn._EP, mesh)
    _train(model, opt, scheduler, 2, rank)
    directory = os.path.join(tmp, "checkpoint-2")
    path = epn._rank_path(directory)
    os.makedirs(os.path.dirname(path), exist_ok = True)
    torch.save(
        {
            "layout": epn._layout(model),
            "weights": {n: p.detach().clone() for n, p in model.named_parameters()},
            "optimizer": opt.state_dict(),
        },
        path,
    )
    if rank == 0:
        torch.save(scheduler.state_dict(), os.path.join(directory, SCHEDULER_NAME))
    torch.distributed.barrier()

    model2, opt2, scheduler2, trainer = _build(bits, rank)
    setattr(model2, epn._EP, mesh)
    assert epn.ep_trainer_setup(trainer)
    trainer._load_from_checkpoint(directory)
    trainer._load_optimizer_and_scheduler(directory)
    out = {
        "kinds": (
            _kind(opt.state[model.embed_tokens.weight]),
            _kind(opt2.state[model2.embed_tokens.weight]),
        ),
        "groups_saved": len(opt.param_groups),
        "groups_live": len(opt2.param_groups),
        "base_lrs": list(scheduler2.base_lrs),
        "steps": sorted({int(opt2.state[p]["step"]) for p in model2.parameters()}),
        "weights_equal": all(
            torch.equal(p, q) for p, q in zip(model.parameters(), model2.parameters())
        ),
    }
    _train(model2, opt2, scheduler2, 2, rank)
    out["lrs"] = [g["lr"] for g in opt2.param_groups]
    out["finite"] = all(torch.isfinite(p).all().item() for p in model2.parameters())
    torch.distributed.barrier()
    return out


def _worker(rank, world, tmp, saved_bits, bits):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    from test_fsdp2_native_adamw_4bit_gloo import _load_adamw_4bit
    from unsloth_models_loader import load_models_module

    # Load before the rendezvous, without unsloth (its import needs a GPU).
    load_models_module("ep_native")
    load_models_module("tp_native")
    _load_adamw_4bit()
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = _TIMEOUT_S),
    )
    try:
        res = _case(rank, world, tmp, saved_bits, bits)
    except BaseException as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    deadline = time.monotonic() + 3 * _TIMEOUT_S
    while time.monotonic() < deadline and not all(
        os.path.exists(os.path.join(tmp, f"result_{r}.pt")) for r in range(world)
    ):
        time.sleep(0.1)
    os._exit(0)


def _spawn(
    saved_bits,
    bits,
    world = 2,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, saved_bits, bits))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 180
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.1)
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(30)
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        return out


@pytest.mark.parametrize("saved_bits,bits", [(4, 32), (32, 4), (32, 8)])
def test_ep_trainer_resume_regroups_rank_state_and_scheduler(saved_bits, bits):
    results = _spawn(saved_bits, bits)
    for r in results:
        assert r is not None and "error" not in r, results
        assert r["groups_saved"] != r["groups_live"], r
        assert r["kinds"] == (_KIND[saved_bits], _KIND[bits]), r
        assert r["weights_equal"] and r["steps"] == [2] and r["finite"], r
        assert r["base_lrs"] == [1e-3] * r["groups_live"], r
        assert r["lrs"] == pytest.approx([1e-3 * (1 - 4 / 10)] * r["groups_live"]), r
