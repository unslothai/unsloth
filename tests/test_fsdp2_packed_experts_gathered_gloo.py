# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 with sharded zoo packed expert stacks (UNSLOTH_FSDP2_SHARD_PACKED=1), gloo world of 2: the
whole copies fsdp2_save.fsdp2_gathered hands a save must be the packed stacks they were sharded from (class,
block scales, layout attributes), not plain uint8 parameters, so a merge or export dequantizes them instead
of reading their codes as weights."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))
import test_ep_packed_experts_gloo as ep  # noqa: E402


def _same(a, b):
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return (
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and a.dtype == b.dtype
            and torch.equal(a, b)
        )
    return a == b


def _case(rank, world, fmt):
    from torch.distributed.tensor import DTensor
    from unsloth_models_loader import load_models_module

    ep._zoo_backend()
    native = load_models_module("fsdp2_native")
    save = load_models_module("fsdp2_save")
    import unsloth_zoo.packed_experts as pe

    def build():
        model = ep._base()
        ep._quantize(model, fmt)
        return ep._lora(model)

    ref = build()
    want = {
        n.replace("_checkpoint_wrapped_module.", ""): (
            type(p),
            p.detach().clone(),
            dict(p.__dict__),
            p.dequantize(torch.float32),
        )
        for n, p in ref.named_parameters()
        if pe.is_packed_expert_param(p)
    }
    os.environ["UNSLOTH_FSDP2_SHARD_PACKED"] = "1"
    model = native.shard_model(
        build(), native.FSDP2Config(param_dtype = torch.float32, shard_frozen = None)
    )
    names = [n for n, p in model.named_parameters() if isinstance(p, DTensor) and n in want]
    checks = {}
    with save.fsdp2_gathered(model) as writer:
        if writer:
            params = dict(model.named_parameters())
            for n in names:
                cls, codes, attrs, dense = want[n]
                p = params[n]
                checks[n] = {
                    "class": type(p).__name__,
                    "class_ok": type(p) is cls,
                    "codes_ok": torch.equal(p.detach().view(torch.uint8), codes.view(torch.uint8)),
                    "attrs_ok": all(
                        _same(getattr(p, k, None), v)
                        for k, v in attrs.items()
                        if not k.startswith("_unsloth_fsdp2")
                    ),
                    "packed": bool(pe.is_packed_expert_param(p)),
                    "dense_ok": bool(
                        pe.is_packed_expert_param(p)
                        and torch.equal(p.dequantize(torch.float32), dense)
                    ),
                }
    # The sharded parameters are back in the model afterwards.
    restored = sum(isinstance(p, DTensor) for n, p in model.named_parameters() if n in names)
    return {"writer": bool(writer), "names": names, "checks": checks, "restored": restored}


def _worker(rank, world, tmp, fmt):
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
        res = _case(rank, world, fmt)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(fmt, world = 2):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, tmp, fmt)) for r in range(world)]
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


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_fsdp2_gathered_keeps_sharded_packed_expert_stacks_packed(fmt):
    import inspect

    ep._requirements()
    from torch.distributed.fsdp import fully_shard

    if "ignored_params" not in inspect.signature(fully_shard).parameters:
        pytest.skip("torch without fully_shard(ignored_params) (2.7+)")
    results = _spawn(fmt)
    print("GATHERED_PACKED", fmt, [r and {k: r[k] for k in ("writer", "checks")} for r in results])
    for rank, r in enumerate(results):
        assert r is not None and "error" not in r, r
        assert len(r["names"]) == 4, (rank, r["names"])
        assert r["restored"] == 4, (rank, r)
    writer = results[0]
    assert writer["writer"] and len(writer["checks"]) == 4, writer
    for name, check in writer["checks"].items():
        assert all(check[k] for k in ("class_ok", "codes_ok", "attrs_ok", "packed", "dense_ok")), (
            name,
            check,
        )
