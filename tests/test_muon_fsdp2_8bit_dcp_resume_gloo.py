# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Sharded (DCP) optimizer resume of 8-bit Muon momentum onto another placement, on two Gloo ranks:
row shards (8-bit) to column shards (full momentum), 8-bit to momentum_8bit off, full momentum to 8-bit
row shards, and an expert stack whose blocks span the column shards. The momentum must survive."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import datetime  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_native_gloo import _free_port  # noqa: E402


def _resume_dcp(muon, native, mesh, case, directory):
    import test_muon_fsdp2_8bit_empty_and_resume_gloo as base
    from torch.distributed.tensor import Shard, distribute_tensor
    from unsloth.optimizers.muon_8bit import q8_dequantize

    shape = tuple(case["shape"])
    source_placement, target_placement = Shard(case["source"]), Shard(case["target"])
    rng = torch.Generator().manual_seed(75)
    initial = torch.randn(shape, generator = rng)
    source, source_opt = base._make(
        muon, native, mesh, initial, source_placement, case["source_eight"]
    )
    for _ in range(3):
        grad = torch.randn(shape, generator = rng)
        source.weight.grad = distribute_tensor(grad, mesh, [source_placement])
        source_opt.step()
    weights = source.weight.full_tensor().detach()
    saved = source_opt.state[source.weight]
    if "momentum_q" in saved:
        saved_kind = "q8"
        expected = q8_dequantize(
            saved["momentum_q"].full_tensor(), saved["momentum_absmax"].full_tensor()
        )
        saved_codes = saved["momentum_q"].full_tensor()
        saved_absmax = saved["momentum_absmax"].full_tensor()
    else:
        saved_kind = "full"
        expected = saved["momentum_buffer"].full_tensor()
    native.native_save_optimizer_sharded(source, source_opt, Path(directory) / "optimizer_dcp")
    native.native_save_optimizer(source, source_opt, Path(directory) / "optimizer.pt")

    def target():
        return base._make(muon, native, mesh, weights, target_placement, case["target_eight"])

    resumed, resumed_opt = target()
    native.native_load_optimizer(resumed, resumed_opt, Path(directory) / "optimizer_dcp")
    entry = resumed_opt.state[resumed.weight]
    kinds = sorted(k for k in entry if k in ("momentum_q", "momentum_absmax", "momentum_buffer"))
    eligible = case["target_eight"] and muon._q8_eligible(resumed.weight, 0, None)
    if "momentum_buffer" in entry:
        loaded_error = (entry["momentum_buffer"].full_tensor() - expected).abs().max().item()
    else:
        assert saved_kind == "q8"
        assert torch.equal(entry["momentum_q"].full_tensor(), saved_codes)
        assert torch.equal(entry["momentum_absmax"].full_tensor(), saved_absmax)
        loaded_error = 0.0
    # The full-state optimizer.pt resume of the same run, and one with no state, as references.
    reference, reference_opt = target()
    native.native_load_optimizer(reference, reference_opt, Path(directory) / "optimizer.pt")
    fresh, fresh_opt = target()
    grad = torch.randn(shape, generator = rng)
    for model, optimizer in (
        (resumed, resumed_opt),
        (reference, reference_opt),
        (fresh, fresh_opt),
    ):
        model.weight.grad = distribute_tensor(grad, mesh, [target_placement])
        optimizer.step()
    after = resumed.weight.full_tensor()
    return {
        "saved": saved_kind,
        "kinds": kinds,
        "eligible": eligible,
        "loaded_error": loaded_error,
        "reference_delta": (after - reference.weight.full_tensor()).abs().max().item(),
        "fresh_delta": (after - fresh.weight.full_tensor()).abs().max().item(),
    }


def _worker(rank, world, port, out, case):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        os.environ["UNSLOTH_MUON_8BIT_MIN_NUMEL"] = "0"
        os.environ["UNSLOTH_MUON_8BIT_SR"] = "0"
        torch.set_num_threads(1)
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        import test_muon_fsdp2_8bit_empty_and_resume_gloo as base

        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
        )
        mesh = init_device_mesh("cpu", (world,))
        muon, native = base._load()
        result = _resume_dcp(muon, native, mesh, case, os.path.join(out, "ckpt"))
        torch.save(result, os.path.join(out, f"r{rank}.pt"))
        dist.destroy_process_group()
    except BaseException:
        Path(os.path.join(out, f"r{rank}.err")).write_text(traceback.format_exc())
        raise


def _launch(case, world = 2):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "ckpt"))
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, case)) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(300)
        errors = [Path(tmp, f"r{r}.err") for r in range(world)]
        assert not any(e.exists() for e in errors), "\n".join(
            e.read_text() for e in errors if e.exists()
        )
        assert [p.exitcode for p in procs] == [0] * world
        return [torch.load(os.path.join(tmp, f"r{r}.pt")) for r in range(world)]


@pytest.mark.parametrize(
    "shape, source, source_eight, target, target_eight, saved, kinds",
    [
        # 8-bit row shards to column shards: full momentum decoded from the codes.
        ((8, 256), 0, True, 1, True, "q8", ["momentum_buffer"]),
        ((8, 512), 0, True, 1, True, "q8", ["momentum_buffer"]),
        # 8-bit row shards resumed with momentum_8bit off.
        ((8, 256), 0, True, 0, False, "q8", ["momentum_buffer"]),
        # Full momentum (column shards) to 8-bit row shards, and the same placement back.
        ((8, 256), 1, True, 0, True, "full", ["momentum_buffer"]),
        ((8, 256), 0, True, 0, True, "q8", ["momentum_absmax", "momentum_q"]),
        # An expert stack (one absmax row per matrix) whose blocks span the column shards.
        ((4, 6, 96), 0, True, 1, True, "q8", ["momentum_buffer"]),
        ((4, 6, 96), 0, True, 2, True, "q8", ["momentum_buffer"]),
    ],
)
def test_sharded_resume_keeps_8bit_momentum_across_placements(
    shape, source, source_eight, target, target_eight, saved, kinds
):
    results = _launch(
        dict(
            shape = shape,
            source = source,
            source_eight = source_eight,
            target = target,
            target_eight = target_eight,
        )
    )
    for r in results:
        assert r["saved"] == saved, r
        assert r["kinds"] == kinds, r
        assert r["loaded_error"] == 0.0, r
        assert r["reference_delta"] < 1e-6, r
        assert r["fresh_delta"] > 1e-4, r
