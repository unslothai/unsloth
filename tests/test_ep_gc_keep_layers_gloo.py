# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Gradient checkpointing keep-layers under expert parallel (gloo CPU, 2 ranks, fp32, tiny Qwen3-MoE).

The auto planner labels an expert parallel model "ep" (also when sharded through apply_expert_parallel without
UNSLOTH_EP_SIZE), agrees one count over the ranks with a MIN, and every rank then keeps the same layers. Keeping
layers changes no loss or gradient against all-checkpointed training, and UNSLOTH_GC_KEEP_LAYERS_EP = 0 turns it off."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import ast  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

from test_ep_moe_families_gloo import (  # noqa: E402
    FAMILIES,
    _build,
    _modules,
    _rows,
    _sum_loss,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_NAMES = (
    "_AutoCheckpointSkip",
    "_mark_checkpoint_skips",
    "_mark_layer_kept",
    "_pipeline_stand_in",
    "_fsdp2_sharded",
)


def _decoder_layers(model):
    for name, module in model.named_modules():
        if name.endswith("layers") and isinstance(module, torch.nn.ModuleList):
            return list(module)
    raise AssertionError("no decoder layers")


def _planner_ns():
    """The planner's source from unsloth/models/_utils.py, run as part of the unsloth.models package (the gloo ranks
    cannot import unsloth itself), so its relative imports reach the real ep_native and parallel_env."""
    src = open(os.path.join(HERE, "unsloth", "models", "_utils.py"), encoding = "utf-8").read()
    src += "\n" + open(os.path.join(HERE, "unsloth", "_gc_kwargs.py"), encoding = "utf-8").read()
    ns = {
        "__name__": "unsloth.models._utils",
        "__package__": "unsloth.models",
        "torch": torch,
        "os": os,
        "math": __import__("math"),
        "logger": logging.getLogger("test_ep_gc_keep_layers_gloo"),
        "find_decoder_layers": _decoder_layers,
    }
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and (
            n.name in _NAMES or n.name == "_skip_aware_flag"
        ):
            exec(ast.get_source_segment(src, n), ns)
    return ns


def _train(build, tpn, epn, repo, mesh, rows, rank, keep):
    from torch.nn.parallel import DistributedDataParallel

    model = _build(build, repo)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    epn.apply_expert_parallel(model, mesh)
    ns = _planner_ns()
    planner = ns["_AutoCheckpointSkip"].__new__(ns["_AutoCheckpointSkip"])
    planner.model = model
    layout = planner._distributed_layout()
    default = planner._default_layout(layout)
    kept = []
    if keep:
        # Rank-dependent counts, as two cards with different free memory or routing would size them.
        agreed = planner._agree_across_ranks(2 if rank == 0 else 1, None)
        kept = ns["_mark_checkpoint_skips"](model, agreed)
    checkpointed = [bool(layer.gradient_checkpointing) for layer in _decoder_layers(model)]
    ddp = DistributedDataParallel(model)
    n = sum(int((lab[:, 1:] != -100).sum()) for _, lab in rows)
    loss = _sum_loss(ddp, *rows[rank]) * len(rows) / n
    loss.backward()
    epn.ep_sync_expert_grads(model)
    # Each rank's own expert shards and the replicated rest: both arms hold the same layout.
    grads = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    return dict(
        loss = float(loss.detach()),
        grads = grads,
        layout = layout,
        default = default,
        kept = kept,
        checkpointed = checkpointed,
    )


def _case_keep_layers(
    rank,
    world,
    tmp,
    repo,
    env_ep = False,
    kill = False,
):
    from torch.distributed.device_mesh import init_device_mesh

    if env_ep:
        os.environ["UNSLOTH_EP_SIZE"] = str(world)
    if kill:
        os.environ["UNSLOTH_GC_KEEP_LAYERS_EP"] = "0"
    build, tpn, epn = _modules()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    probe = _build(build, repo)
    vocab = tpn._text_config(probe).vocab_size
    rows = [_rows(vocab, r) for r in range(world)]
    off = _train(build, tpn, epn, repo, mesh, rows, rank, keep = False)
    on = _train(build, tpn, epn, repo, mesh, rows, rank, keep = True)
    return dict(off = off, on = on)


def _worker(rank, world, tmp, case, kwargs):
    import datetime

    import torch.distributed as dist

    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 300),
    )
    try:
        res = globals()[case](rank, world, tmp, **kwargs)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": traceback.format_exc()[-6000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    import tempfile
    import time

    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 600
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.2)
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(30)
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        return out


@pytest.mark.parametrize("env_ep", [False, True], ids = ["direct_api", "env"])
def test_ep_keeps_the_same_layers_on_every_rank_with_unchanged_loss_and_grads(env_ep):
    results = _spawn("_case_keep_layers", repo = FAMILIES["qwen3_moe"], env_ep = env_ep)
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        on, off = r["on"], r["off"]
        assert on["layout"] == "ep" and on["default"] is True, (on["layout"], on["default"])
        # MIN over the ranks' votes (2 and 1): one kept layer, the same one everywhere.
        assert len(on["kept"]) == 1, on["kept"]
        assert on["checkpointed"].count(False) == 1 and all(off["checkpointed"]), (
            on["checkpointed"],
            off["checkpointed"],
        )
        assert on["loss"] == off["loss"], (on["loss"], off["loss"])
        assert set(on["grads"]) == set(off["grads"])
        assert any(".experts." in k and "lora_" in k for k in on["grads"])
        for k in off["grads"]:
            assert torch.equal(on["grads"][k], off["grads"][k]), k
    assert results[0]["on"]["kept"] == results[1]["on"]["kept"]


def test_ep_kill_switch_turns_the_layout_default_off():
    results = _spawn("_case_keep_layers", repo = FAMILIES["qwen3_moe"], kill = True)
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["on"]["layout"] == "ep" and r["on"]["default"] is False, r["on"]["default"]
