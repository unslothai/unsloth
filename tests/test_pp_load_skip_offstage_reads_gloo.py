# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Pipeline parallel bitsandbytes 4-bit quantize-on-load on a gloo CPU world of 2 ranks: a rank neither reads nor
quantizes the checkpoint tensors of layers (and the embedding / head) its stages do not keep. Each rank quantizes
only its own 4-bit weights (half the layers here, versus all of them with UNSLOTH_PP_SKIP_OFFSTAGE_READS=0), reads
fewer checkpoint bytes, and installs the same model: every parameter (placeholders included: type, shape, dtype,
strides, QuantState shapes) matches the read-everything load, owned bytes and QuantStates bitwise."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytest.importorskip("bitsandbytes")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_load_gloo import (  # noqa: E402
    _free_port,
    _pp_load,
    _save_checkpoint,
    _torch_pipelining_error,
    ppn,
)
from test_pp_load_quantize_on_load_gloo import _four_bit, _load4  # noqa: E402


def _qs_fields(qs):
    if qs is None:
        return None
    out = {
        "shape": tuple(qs.shape),
        "dtype": qs.dtype,
        "blocksize": qs.blocksize,
        "quant_type": qs.quant_type,
        "absmax": (tuple(qs.absmax.shape), qs.absmax.dtype, qs.absmax.device.type),
        "code": qs.code.tolist(),
        "nested": qs.state2 is not None,
    }
    if qs.state2 is not None:
        s2 = qs.state2
        out["state2"] = (
            tuple(s2.absmax.shape),
            s2.absmax.dtype,
            s2.blocksize,
            s2.dtype,
            s2.code.tolist(),
        )
    return out


def _snapshot(model, ppl):
    snap = {}
    for name, p in model.named_parameters(remove_duplicate = False):
        qs = getattr(p, "quant_state", None)
        snap[name] = {
            "type": type(p).__name__,
            "shape": tuple(p.shape),
            "dtype": p.dtype,
            "device": p.device.type,
            "stride": tuple(p.stride()),
            "placeholder": ppl.is_placeholder(p),
            "requires_grad": p.requires_grad,
            "qs": _qs_fields(qs),
            "data": None if ppl.is_placeholder(p) else p.detach().clone(),
            "absmax": None if ppl.is_placeholder(p) or qs is None else qs.absmax.clone(),
            "offset": None
            if ppl.is_placeholder(p) or qs is None or qs.offset is None
            else qs.offset.clone(),
            "absmax2": None
            if ppl.is_placeholder(p) or qs is None or qs.state2 is None
            else qs.state2.absmax.clone(),
        }
    return snap


def _case(rank, world, ckpt, schedule):
    import bitsandbytes.functional as bnbf
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import core_model_loading as loading

    ppl = _pp_load()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("pp",))["pp"]
    config = ppn.PPConfig(layers_per_stage = [4, 4])
    calls = {"quantize": 0, "read": 0}
    quantize, read = bnbf.quantize_4bit, loading._materialize_copy

    def counting_quantize(*args, **kwargs):
        calls["quantize"] += 1
        return quantize(*args, **kwargs)

    def counting_read(*args, **kwargs):
        calls["read"] += 1
        return read(*args, **kwargs)

    bnbf.quantize_4bit = counting_quantize
    loading._materialize_copy = counting_read
    arms = {}
    try:
        for arm, flag in (("all", "0"), ("own", None)):
            if flag is None:
                os.environ.pop("UNSLOTH_PP_SKIP_OFFSTAGE_READS", None)
            else:
                os.environ["UNSLOTH_PP_SKIP_OFFSTAGE_READS"] = flag
            calls.update(quantize = 0, read = 0)
            with ppl.pipeline_sharded_loading(mesh, schedule = schedule, config = config):
                model = _load4(ckpt)
            arms[arm] = {
                "calls": dict(calls),
                "stats": dict(model.__dict__.get("_unsloth_pp_preload") or {}),
                "snap": _snapshot(model, ppl),
                "four_bit": len(_four_bit(model)),
                "owned_four_bit": sum(1 for p in _four_bit(model) if not ppl.is_placeholder(p)),
            }
    finally:
        bnbf.quantize_4bit, loading._materialize_copy = quantize, read
        os.environ.pop("UNSLOTH_PP_SKIP_OFFSTAGE_READS", None)
    a, b = arms["all"]["snap"], arms["own"]["snap"]
    diffs = sorted(set(a) ^ set(b))
    for name in sorted(set(a) & set(b)):
        x, y = a[name], b[name]
        for field in (
            "type",
            "shape",
            "dtype",
            "device",
            "stride",
            "placeholder",
            "requires_grad",
            "qs",
        ):
            if x[field] != y[field]:
                diffs.append((name, field, x[field], y[field]))
        for field in ("data", "absmax", "offset", "absmax2"):
            if (x[field] is None) != (y[field] is None) or (
                x[field] is not None and not torch.equal(x[field], y[field])
            ):
                diffs.append((name, field))
    for arm in arms.values():
        arm.pop("snap")
    return {"arms": arms, "diffs": diffs}


def _worker(rank, world, port, tmp, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 180)
    )
    try:
        try:
            res = _case(rank, world, **kwargs)
        except (
            Exception
        ) as exc:  # reported, so a refusal on an old tree reads as a failure, not a hang
            import traceback
            res = {
                "error": f"{type(exc).__name__}: {exc}"[:800],
                "tb": traceback.format_exc()[-3000:],
            }
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("schedule,tie", [("gpipe", False), ("1f1b", True)], ids = ["untied", "tied"])
def test_quantize_on_load_skips_offstage_reads(schedule, tie):
    if _torch_pipelining_error():
        pytest.skip(_torch_pipelining_error())
    try:
        from transformers import core_model_loading  # noqa: F401
    except Exception:
        pytest.skip("transformers 4.x: no per-tensor quantize-on-load hook")
    world = 2
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _save_checkpoint("llama", os.path.join(tmp, "ckpt"), tie = tie)
        kwargs = dict(ckpt = ckpt, schedule = schedule)
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        assert [p.exitcode for p in procs] == [0] * world
        results = [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]
    for rank, res in enumerate(results):
        assert "error" not in res, res
        full, own = res["arms"]["all"], res["arms"]["own"]
        print(f"rank {rank}: all {full['calls']} own {own['calls']} stats {own['stats']}")
        # The same model either way, placeholders included.
        assert res["diffs"] == [], res["diffs"][:10]
        assert own["owned_four_bit"] == full["owned_four_bit"] > 0
        assert full["owned_four_bit"] < full["four_bit"]
        # Read-everything quantizes every 4-bit weight; per stage quantizes only the owned ones (plus one
        # QuantState template per dtype / blocksize).
        assert full["calls"]["quantize"] >= full["four_bit"], full
        assert own["calls"]["quantize"] <= own["owned_four_bit"] + 1, own
        assert own["calls"]["read"] < full["calls"]["read"], (own["calls"], full["calls"])
        assert own["stats"]["skipped_reads"] > 0 and full["stats"]["skipped_reads"] == 0
        assert own["stats"]["read_bytes"] < full["stats"]["read_bytes"], (
            own["stats"],
            full["stats"],
        )
        assert own["stats"]["installed_bytes"] == full["stats"]["installed_bytes"]
