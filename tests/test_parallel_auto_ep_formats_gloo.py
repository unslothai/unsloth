# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The auto planner's per-rank price of packed per-expert routed experts (parallel_auto._ep_packed_expert_bytes,
from the safetensors header alone) against what expert_parallel_loading actually leaves on each rank (gloo CPU,
2 ranks, compressed-tensors NVFP4 / MXFP8 tiny Qwen3-MoE, fp32): the stored codes + scales of E / 2 experts.
The dequant workspace is a forward buffer, not storage: it is reported beside the storage price."""

import importlib
import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

import test_ep_packed_checkpoint_load_gloo as ckpt_ep  # noqa: E402
import test_ep_packed_experts_gloo as packed_ep  # noqa: E402


def _case_price(
    rank,
    world,
    tmp,
    fmt,
    packed = True,
):
    import torch.distributed as dist
    from safetensors import safe_open
    from torch.distributed.device_mesh import init_device_mesh

    if not packed:
        os.environ["UNSLOTH_PACKED_EXPERTS"] = "0"
    packed_ep._zoo_backend()
    tpn, epn, loader = packed_ep._modules()
    assert loader.install_packed_expert_loading()
    auto = importlib.import_module("unsloth.parallel_auto")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    path = os.path.join(tmp, "ckpt")
    if rank == 0:
        ckpt_ep._write_checkpoint(path, fmt)
    dist.barrier()
    with epn.expert_parallel_loading(mesh):
        model = ckpt_ep._load(path)
    held = ckpt_ep._nbytes(ckpt_ep._stacks(model))
    with safe_open(os.path.join(path, "model.safetensors"), framework = "pt") as f:
        header = [
            (k, f.get_slice(k).get_dtype(), tuple(f.get_slice(k).get_shape())) for k in f.keys()
        ]
    routed = [t for t in header if auto._is_routed_expert(t[0])]
    method = "compressed-tensors"
    found, why = auto._ep_packed_format(method, routed)
    price = auto._ep_packed_expert_bytes(found, routed, world, 4)
    workspace = (
        auto._ep_dequant_workspace(routed, 4, world, auto._dequant_chunk_cap()) if packed else 0
    )
    return {
        "format": found,
        "why": why,
        "held": held,
        "kept_bytes": (model.__dict__.get("_unsloth_tp_load_stats") or {}).get("kept_bytes"),
        "price": price,
        "workspace": workspace,
        "parallel_auto": auto.__file__,
    }


def _case_fp8_price(rank, world, tmp):
    """Block FP8 kept FP8 (transformers' FP8Experts, run on CPU as test_ep_expert_shapes_gloo does)."""
    import glob

    import torch.distributed as dist
    from safetensors import safe_open
    from torch.distributed.device_mesh import init_device_mesh

    import test_ep_expert_shapes_gloo as shapes

    build, tpn, epn = shapes._modules()
    shapes._fp8_on_cpu()
    auto = importlib.import_module("unsloth.parallel_auto")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    path = os.path.join(tmp, "fp8")
    if rank == 0:
        shapes._fp8_checkpoint(build, path, tmp)
    dist.barrier()
    with epn.expert_parallel_loading(mesh):
        model = shapes._load(path)
    held = sum(p.numel() * p.element_size() for p in shapes._stacks(tpn, model).values())
    header = []
    for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(file, framework = "pt") as f:
            header += [
                (k, f.get_slice(k).get_dtype(), tuple(f.get_slice(k).get_shape())) for k in f.keys()
            ]
    routed = [t for t in header if auto._is_routed_expert(t[0])]
    weights, _ = auto.checkpoint_estimate(routed, dtype_bytes = 4, fp8 = "kept")
    return {
        "held": held,
        "kept_bytes": (model.__dict__.get("_unsloth_tp_load_stats") or {}).get("kept_bytes"),
        "price": weights // world,
        "workspace": auto._ep_dequant_workspace(routed, 4, world),
        "routed": [t for t in routed if "layers.0." in t[0]][:6],
    }


def _worker(rank, world, tmp, case, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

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
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("requires a PyTorch build with Gloo")
    packed_ep._requirements()
    pytest.importorskip("compressed_tensors")
    pytest.importorskip("transformers.core_model_loading")
    if case == "_case_fp8_price":
        pytest.importorskip("transformers.integrations.finegrained_fp8")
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


@pytest.mark.parametrize("fmt, packed", [("nvfp4", True), ("mxfp8", True), ("nvfp4", False)])
def test_planner_price_matches_expert_parallel_loading_per_rank(fmt, packed):
    """Packed: codes + scales as stored, plus the workspace. UNSLOTH_PACKED_EXPERTS=0: 16-bit stacks, no workspace."""
    results = _spawn("_case_price", fmt = fmt, packed = packed)
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        print(f"{fmt}: {r}")
        assert r["format"] == fmt and r["why"] is None, r
        storage = r["price"] - r["workspace"]
        assert r["held"] > 0 and abs(storage - r["held"]) <= 0.1 * r["held"], r
        assert (r["workspace"] > 0) == packed, r


def test_planner_price_matches_block_fp8_expert_parallel_loading_per_rank():
    results = _spawn("_case_fp8_price")
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        print(f"fp8: {r}")
        assert r["held"] > 0 and abs(r["price"] - r["held"]) <= 0.1 * r["held"], r
        assert r["workspace"] > 0, r
