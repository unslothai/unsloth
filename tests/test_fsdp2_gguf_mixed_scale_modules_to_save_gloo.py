# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 sharded loading of a GGUF with a `.scale` tensor keeps the unscaled packed weights as row chunks.
A PEFT modules_to_save on such a projection densifies it (and its copy) before PEFT wraps it: the dense weights must
keep the chunk's row tag, or shard_model treats a half-height weight as whole and the forward fails or trains a
different model. Compared with one process holding the full model."""

import multiprocessing
import os
import sys
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_gguf_packed_parallel_gloo import (
    _clean,
    _gp,
    _llama_from_gguf,
    _requirements,
    _stub_packages,
)  # noqa: E402

IDS = torch.tensor([[1, 5, 9, 3, 7, 2, 4, 8]])


def _wrap(model):
    from peft import LoraConfig, get_peft_model

    _gp().patch_peft_for_gguf_packed_linears()
    torch.manual_seed(1)
    model = get_peft_model(
        model,
        LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = ["q_proj"],
            modules_to_save = ["k_proj"],
            init_lora_weights = False,
        ),
    )
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters()):
            if "lora_" in name:
                p.copy_(torch.randn(p.shape, generator = g) * 0.05)
    return model.train()


def _case(rank, world, tmp, path):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor
    from unsloth_models_loader import load_models_module

    load = load_models_module("fsdp2_load")
    native = load_models_module("fsdp2_native")
    reference = _wrap(_llama_from_gguf(path))
    want = reference(input_ids = IDS, labels = IDS).loss
    want.backward()
    want_grads = {
        _clean(k): p.grad.detach().clone()
        for k, p in reference.named_parameters()
        if p.grad is not None
    }
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("fsdp",))["fsdp"]
    with load.fsdp2_sharded_loading(mesh):
        base = _llama_from_gguf(path)
    model = native.shard_model(_wrap(base), native.FSDP2Config(param_dtype = torch.float32))
    shapes = {k: tuple(p.shape) for k, p in model.named_parameters() if "k_proj" in k}
    try:
        loss = model(input_ids = IDS, labels = IDS).loss
        loss.backward()
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}", "shapes": shapes}
    worst = 0.0
    for k, p in model.named_parameters():
        if p.grad is None or _clean(k) not in want_grads:
            continue
        g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
        worst = max(worst, float((g - want_grads[_clean(k)]).abs().max()))
    return {"loss": (float(loss), float(want)), "grad_diff": worst, "shapes": shapes}


def _worker(rank, world, tmp, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    _stub_packages()
    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 600),
    )
    try:
        res = _case(rank, world, tmp, **kwargs)
    except BaseException as exc:  # noqa: BLE001 - a rank must report
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def test_mixed_scale_sharded_load_with_modules_to_save_matches_one_process(tmp_path):
    _requirements("llama")
    from test_gguf_packed_offload_auto import _write_llama_gguf

    path = tmp_path / "scaled" / "tiny.gguf"
    path.parent.mkdir()
    _write_llama_gguf(str(path), scaled = ("attn_q",), scale = 2.0)
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target = _worker, args = (r, 2, str(tmp_path), {"path": str(path)}))
        for r in range(2)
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
    results = [torch.load(tmp_path / f"result_{r}.pt", weights_only = False) for r in range(2)]
    for rank, r in enumerate(results):
        print("MIXED_SCALE_MTS", rank, r)
    for r in results:
        assert "error" not in r, r
        assert abs(r["loss"][0] - r["loss"][1]) < 1e-4, r
        assert r["grad_diff"] < 1e-4, r
