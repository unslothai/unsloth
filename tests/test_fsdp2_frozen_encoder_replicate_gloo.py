# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2, sharded layout, frozen vision tower and projector (LoRA on the language model only) of a
tiny random Llava whose image family has no dummy input: rank 0 trains on an image batch, rank 1 on text
only. The frozen encoder is replicated instead of sharded, so the mixed micro-batch neither raises nor
hangs, and the grads equal the unsharded model's. UNSLOTH_FSDP2_REPLICATE_FROZEN_ENCODERS=0 keeps the
old refusal; an image family with a dummy keeps its tower sharded (no extra memory)."""

import datetime
import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_fsdp2_vision_gate_gloo as T  # noqa: E402


def _worker(rank, world, port, mode, out):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        UNSLOTH_FSDP2 = "1",
    )
    if mode == "off":
        os.environ["UNSLOTH_FSDP2_REPLICATE_FROZEN_ENCODERS"] = "0"
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 30)
    )
    result = {"rank": rank}
    try:
        native, vision = T._load_native()
        if mode != "dummy":
            vision._dummy_inputs = lambda mm, tower: None  # an image family with no dummy
        ref, model = T._build("frozen"), T._build("frozen")
        for m in (ref, model):
            for n, p in m.named_parameters():
                p.requires_grad_(not ("vision_tower" in n or "multi_modal_projector" in n))
        native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32, fit_layout = False))
        from torch.distributed.tensor import DTensor

        result["tower_sharded"] = any(
            isinstance(p, DTensor) for n, p in model.named_parameters() if "vision_tower" in n
        )
        batches = T._batches()
        for b in batches:
            (ref(**b).loss / len(batches)).backward()
        model(**batches[rank]).loss.backward()
        worst, compared = 0.0, 0
        for (n, p), (_, q) in zip(model.named_parameters(), ref.named_parameters()):
            if q.grad is None:
                continue
            if p.grad is None:
                result.setdefault("missing", []).append(n)
                continue
            g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
            worst = max(worst, ((g - q.grad).abs().max() / (q.grad.abs().max() + 1e-8)).item())
            compared += 1
        result.update(ok = True, worst = worst, compared = compared)
    except Exception as exc:
        result.update(ok = False, error = f"{type(exc).__name__}: {str(exc)[:400]}")
    with open(f"{out}.{rank}", "w", encoding = "utf-8") as f:
        json.dump(result, f)
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def _run(mode, tmp_path):
    import time

    import torch.multiprocessing as mp

    out = str(tmp_path / "result.json")
    saved = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        ctx = mp.start_processes(
            _worker,
            args = (2, T._free_port(), mode, out),
            nprocs = 2,
            join = False,
            start_method = "spawn",
        )
    finally:
        if saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved
    deadline = time.time() + 300
    while True:
        try:
            if ctx.join(timeout = 5):
                break
        except Exception:
            break
        if time.time() > deadline:
            break
    for p in ctx.processes:
        if p.is_alive():
            p.kill()
    results = []
    for rank in range(2):
        try:
            with open(f"{out}.{rank}", encoding = "utf-8") as f:
                results.append(json.load(f))
        except FileNotFoundError:
            results.append({"rank": rank, "ok": False, "error": "no result (hung or killed)"})
    return results


@pytest.mark.parametrize("mode", ["replicate", "off", "dummy"])
def test_frozen_encoder_mixed_batch_sharded_layout(mode, tmp_path):
    pytest.importorskip("transformers.models.llava")
    if sys.platform == "win32" or not torch.distributed.is_gloo_available():
        pytest.skip("needs torch.distributed with gloo")
    results = _run(mode, tmp_path)
    print("FROZEN_ENCODER", mode, results)
    if mode == "off":
        assert all(not r["ok"] and "no dummy image input" in r.get("error", "") for r in results)
        return
    for r in results:
        assert r["ok"], r
        assert not r.get("missing"), r
        assert r["compared"] > 0 and r["worst"] < 1e-4, r
        # Replicated only where no dummy exists; a dummy-capable tower stays sharded.
        assert r["tower_sharded"] == (mode == "dummy"), r
