# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Qwen4Exp (Qwen3.8-Flash-Next) pp2 under block compile over NCCL on two GPUs, vs one block-compiled process."""

import multiprocessing
import os
import sys
import tempfile

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
pytest.importorskip(
    "transformers.models.qwen4_exp", reason = "transformers without qwen4_exp (5.22+)"
)
needs_two_gpus = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason = "block compile x pp runs on two CUDA GPUs (NCCL)",
)
STEPS = 3


def _helpers(gpus):
    # Import real unsloth before gloo (it stubs the package); gloo blanks CUDA_VISIBLE_DEVICES, so it is reset below.
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    import unsloth  # noqa: F401
    from unsloth.models import pp_native  # noqa: F401

    sys.path.insert(0, HERE)
    import test_pp_mm_moe_aux_gloo as gloo

    os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    return gloo


def _compiled(model):
    from unsloth.models._block_compile import patch_block_compile
    return list(patch_block_compile(model))


def _stats():
    from torch._dynamo.utils import counters
    from unsloth.models._block_compile import get_block_compile_stats

    stats = get_block_compile_stats().values()
    return {
        "compiled_layers": sum(s.get("compiled", 0) for s in stats),
        "failed_layers": sum(s.get("fallback", 0) + s.get("compile_error", 0) for s in stats),
        "unique_graphs": int(counters["stats"].get("unique_graphs", 0)),
    }


def _case(rank, world, tmp, schedule, n_mb):
    gloo = _helpers(os.environ["UNSLOTH_TEST_PP_GPUS"])
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from unsloth.models import pp_native as ppn
    from unsloth.models._block_compile import reset_block_compile_stats

    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group(
        "nccl", rank = rank, world_size = world, timeout = __import__("datetime").timedelta(seconds = 300)
    )
    try:
        ids, labels, mask = (t.cuda() for t in gloo.batch("qwen4_exp"))
        # All ranks run the reference: compiling may use the process group, so skipping it hangs the first broadcast.
        ref_model = gloo.build("qwen4_exp", lora = "experts", aux = False).cuda()
        out = {"ref_classes": _compiled(ref_model)}
        ref = gloo._reference(ref_model, ids, labels, mask, n_mb, STEPS)
        out["ref"] = {
            "losses": ref["losses"],
            "grads": {k: v.cpu() for k, v in ref["grads"].items()},
        }
        out["ref_stats"] = _stats()
        del ref_model
        dist.barrier()
        reset_block_compile_stats()
        before = _stats()
        model = gloo.build("qwen4_exp", lora = "experts", aux = False).cuda()
        _compiled(model)  # registers this model's layers; the classes are already wrapped
        mesh = init_device_mesh("cuda", (world,), mesh_dim_names = ("pp",))["pp"]
        pp = ppn.apply_pipeline_parallel(
            model, mesh, n_microbatches = n_mb, schedule = schedule, config = ppn.PPConfig(text_only = True)
        )
        opt = torch.optim.AdamW(pp.parameters(), lr = 1e-2, foreach = False)
        losses, grads = [], {}
        for step in range(STEPS):
            loss = pp.step(ids, labels, attention_mask = mask)
            if step == 0:
                grads = {
                    n: p.grad.detach().cpu().clone()
                    for n, p in model.named_parameters()
                    if p.requires_grad and p.grad is not None
                }
            opt.step()
            opt.zero_grad(set_to_none = True)
            losses.append(float(loss))
        after = _stats()
        stats = {
            "compiled_layers": after["compiled_layers"],
            "failed_layers": after["failed_layers"],
            "unique_graphs": after["unique_graphs"] - before["unique_graphs"],
        }
        out.update(losses = losses, grads = grads, stats = stats)
        torch.save(out, os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _worker(rank, world, port, tmp, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    try:
        _case(rank, world, tmp, **kwargs)
    except BaseException as error:  # peer rank fails at its next collective: keep the first error
        import traceback
        torch.save(
            {"error": repr(error), "trace": traceback.format_exc()},
            os.path.join(tmp, f"result_{rank}.pt"),
        )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _spawn(world = 2, **kwargs):
    from tests._rendezvous_port import free_port

    os.environ["UNSLOTH_TEST_PP_GPUS"] = os.environ.get("CUDA_VISIBLE_DEVICES") or ",".join(
        str(i) for i in range(torch.cuda.device_count())
    )
    ctx = multiprocessing.get_context("spawn")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(1800)
        codes = [p.exitcode for p in procs]
        for p in procs:
            if p.is_alive():
                p.kill()
        results = [
            torch.load(path, weights_only = False) if os.path.exists(path) else {"error": "no result"}
            for path in (os.path.join(tmp, f"result_{r}.pt") for r in range(world))
        ]
        for rank, res in enumerate(results):
            assert "error" not in res, (rank, res["error"], res.get("trace"))
        assert codes == [0] * world, f"rank exit codes {codes}"
        return results


@needs_two_gpus
@pytest.mark.parametrize("schedule", ["1f1b", "gpipe"])
def test_pp2_block_compiled_qwen4exp_matches_one_process(schedule):
    results = _spawn(schedule = schedule, n_mb = 2)
    ref = results[0]["ref"]
    assert results[1]["ref"]["losses"] == pytest.approx(ref["losses"], rel = 1e-6), (
        results[1]["ref"],
        ref,
    )
    assert results[0]["ref_stats"]["compiled_layers"] > 0, results[0]["ref_stats"]
    owned = []
    for rank, res in enumerate(results):
        assert res["stats"]["compiled_layers"] > 0 and not res["stats"]["failed_layers"], (
            rank,
            res["stats"],
        )
        assert res["stats"]["unique_graphs"] <= results[0]["ref_stats"]["unique_graphs"], (
            rank,
            res["stats"],
            results[0]["ref_stats"],
        )
        assert res["losses"] == pytest.approx(ref["losses"], rel = 1e-5, abs = 1e-5), (
            rank,
            res["losses"],
            ref,
        )
        worst = 0.0
        for name, grad in res["grads"].items():
            want = ref["grads"][name]
            worst = max(worst, float((grad - want).abs().max() / want.abs().max().clamp_min(1e-12)))
        assert worst < 1e-4, (rank, worst)
        owned += list(res["grads"])
    assert len(owned) == len(set(owned)) and any("mlp.experts" in n for n in owned), owned[:8]
