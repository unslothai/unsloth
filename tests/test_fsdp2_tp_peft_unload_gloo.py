# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""PEFT merge_and_unload() / unload() called directly on a native FSDP2 or tensor parallel model, 2-rank gloo, CPU.

Both drop the outer PeftModel that owns the sharding (the FSDP2 root, the tensor parallel root), so before the
returned model crashed on its next forward (`got mixed torch.Tensor and DTensor`). Now both refuse and point to
save_pretrained_merged; Unsloth's own gathered merged exports (fsdp2_gathered / tp_collective, where the merge
runs on rank 0) still call through and merge exactly."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys
import tempfile
import traceback

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tests"))

from test_tp_native_oracle import ARCHS, _batch, build  # noqa: E402

TOL = 1e-4
NAMES = ("merge_and_unload", "unload")


def _diff(a, b, ids):
    with torch.no_grad():
        return float((a(input_ids = ids).logits - b(input_ids = ids).logits).abs().max())


def _merged_diff(merged, want):
    sd, ref = merged.state_dict(), want.state_dict()
    if sorted(sd) != sorted(ref):
        return float("inf")
    return max(float((sd[k].float() - ref[k].float()).abs().max()) for k in ref)


def _fsdp2(world):
    from unsloth.models import fsdp2_native

    repo, overrides = ARCHS["llama"]
    model, ref = build(repo, overrides), build(repo, overrides)
    ids = _batch(model)
    fsdp2_native.shard_model(
        model, fsdp2_native.FSDP2Config(device = "cpu", param_dtype = torch.float32)
    )
    model.train()  # one backward first: the crash needs the FSDP2 root state a training step leaves
    model(input_ids = ids, labels = ids, use_cache = False).loss.backward()
    model.zero_grad(set_to_none = True)
    model.eval()
    ref.eval()
    return model, ref, ids


def _tp(world):
    from torch.distributed.device_mesh import init_device_mesh

    from unsloth.models import tp_native

    repo, overrides = ARCHS["llama"]
    model, ref = build(repo, overrides), build(repo, overrides)
    ids = _batch(model)
    mesh = init_device_mesh("cpu", (1, world), mesh_dim_names = ("dp", "tp"))["tp"]
    tp_native.apply_tensor_parallel(model, mesh)
    model.eval()
    ref.eval()
    return model, ref, ids


def _try_unload(model, ref, ids, name):
    """The user's call. Returned: its forward must match the reference. Refused: the model is untouched."""
    res = {}
    try:
        got = getattr(model, name)()
    except RuntimeError as exc:
        res["refused"] = str(exc)
        got = None
    if got is not None:
        want = getattr(ref, name)()
        try:
            res["diff"] = _diff(got, want, ids)
        except (
            Exception
        ) as exc:  # before: aten.embedding / aten.mm got mixed torch.Tensor and DTensor
            res["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    else:
        res["lora_left"] = sum(1 for m in model.modules() if hasattr(m, "lora_A"))
        res["diff"] = _diff(model, ref, ids)
    return res


def _case_fsdp2(rank, world):
    from unsloth.models.fsdp2_save import fsdp2_gathered

    out = {}
    for name in NAMES:
        model, ref, ids = _fsdp2(world)
        out[name] = _try_unload(model, ref, ids, name)
    # Unsloth's merged export path: merge_and_unload on the writer inside fsdp2_gathered calls through.
    model, ref, ids = _fsdp2(world)
    with fsdp2_gathered(model) as writer:
        if writer:
            out["export_diff"] = _merged_diff(model.merge_and_unload(), ref.merge_and_unload())
    return out


def _case_tp(rank, world):
    from unsloth.models import tp_replica

    out = {}
    for name in NAMES:
        model, ref, ids = _tp(world)
        out[name] = _try_unload(model, ref, ids, name)
    # Unsloth's merged export path: merge_and_unload on rank 0 inside tp_collective (replica gathered).
    model, ref, ids = _tp(world)
    want = ref.merge_and_unload()
    out["export_diff"] = tp_replica.tp_collective(
        model, "save_pretrained_merged", lambda: _merged_diff(model.merge_and_unload(), want)
    )
    # The collective leaves the TP model as it found it: still exact.
    out["after_export_diff"] = _diff(model, build(*ARCHS["llama"]).eval(), ids)
    return out


def _worker(rank, world, port, case, tmp):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    torch.set_num_threads(2)
    import torch.distributed as dist

    res = {}
    try:
        from test_tp_native_gloo import _import_checkout_unsloth
        err = _import_checkout_unsloth()
        if err:
            res = {"skip": err}
        else:
            dist.init_process_group("gloo", rank = rank, world_size = world)
            res = globals()[f"_case_{case}"](rank, world)
    except Exception:
        res["fatal"] = traceback.format_exc()[-3000:]
    finally:
        torch.save(res, os.path.join(tmp, f"r{rank}.pt"))
        if dist.is_initialized():
            dist.destroy_process_group()


def _run(case, world = 2):
    from test_tp_native_gloo import _free_port

    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp)) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(900)
            if p.is_alive():
                p.kill()
        results = []
        for r in range(world):
            path = os.path.join(tmp, f"r{r}.pt")
            assert os.path.exists(path), f"rank {r} wrote no result"
            results.append(torch.load(path, weights_only = False))
    for res in results:
        if "skip" in res:
            pytest.skip(reason = f"a rank could not import this checkout's unsloth: {res['skip']}")
        assert "fatal" not in res, res.get("fatal")
    return results


def _check_unload(results):
    for rank, res in enumerate(results):
        for name in NAMES:
            r = res[name]
            # Failing before: the returned model's forward raised (mixed torch.Tensor and DTensor).
            assert "error" not in r, (rank, name, r)
            if "refused" in r:
                assert f"`{name}()`" in r["refused"] and "save_pretrained_merged" in r["refused"], r
                assert r["lora_left"] > 0, r
            assert r["diff"] < TOL, (rank, name, r)


@pytest.mark.parametrize("case", ["fsdp2", "tp"])
def test_peft_unload_on_sharded_model_is_refused_not_crashing(case):
    results = _run(case)
    _check_unload(results)
    assert results[0]["export_diff"] < TOL, results[0]
    if case == "tp":
        assert results[1]["export_diff"] < TOL, results[1]  # rank 0's result, published
        for res in results:
            assert res["after_export_diff"] < TOL, res


def test_peft_unload_without_sharding_is_untouched():
    """Not sharded: no instance override, PEFT's own merge_and_unload / unload run as before."""
    repo, overrides = ARCHS["llama"]
    for name in NAMES:
        model = build(repo, overrides)
        ids = _batch(model)
        with torch.no_grad():
            before = model(input_ids = ids).logits
        assert all(name not in level.__dict__ for level in (model, model.base_model))
        got = getattr(model, name)()
        assert sum(1 for m in got.modules() if hasattr(m, "lora_A")) == 0
        if name == "merge_and_unload":
            with torch.no_grad():
                assert float((got(input_ids = ids).logits - before).abs().max()) < TOL
