# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The expert parallel plan vote under rank-local raises and calls: a rank the Trainer's prebuilt optimizer
check refuses still votes (its peers raise at once instead of waiting in the vote), and a re-apply on one rank
only ends in a clear error naming the every-rank contract, not a bare backend timeout."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

PG_TIMEOUT = 5


def _tiny_moe():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_experts = 4,
        num_experts_per_tok = 1,
    )
    config._attn_implementation = "eager"
    return Qwen3MoeForCausalLM(config)


def _worker(rank, world, tmp, scenario):
    os.environ.update(
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
        UNSLOTH_EP_SIZE = str(world),
        UNSLOTH_DISABLE_CPU_FALLBACK = "0",
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    res = {}
    try:
        import transformers
        from torch.distributed.device_mesh import init_device_mesh

        from unsloth.models import ep_native as epn
        from unsloth.models._utils import patch_gradient_accumulation_fix

        res["ep_native"] = epn.__file__
        patch_gradient_accumulation_fix(transformers.Trainer)
        dist.init_process_group(
            "gloo",
            store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
            rank = rank,
            world_size = world,
            timeout = datetime.timedelta(seconds = PG_TIMEOUT),
        )
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
        model = _tiny_moe()
        epn.apply_expert_parallel(model, mesh)
        if scenario == "trainer_optimizer" and rank == 1:
            model = (
                _tiny_moe()
            )  # this rank alone rebuilt its model, then built an optimizer over it
        dist.barrier()
        res["was_ep"] = epn.is_expert_parallel(model)
        start = time.monotonic()
        try:
            if scenario == "trainer_optimizer":
                optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)
                args = transformers.TrainingArguments(output_dir = tmp, report_to = [], use_cpu = True)
                transformers.Trainer(model = model, args = args, optimizers = (optimizer, None))
            elif rank == 0:  # rank_local: only rank 0 re-applies; rank 1 stays connected and idle
                assert epn.apply_expert_parallel(model, mesh) is model
            else:
                time.sleep(PG_TIMEOUT + 3)
            res["error"] = None
        except Exception as exc:
            res["error"] = f"{type(exc).__name__}: {exc}"
        res["seconds"] = time.monotonic() - start
        res["is_ep"] = epn.is_expert_parallel(model)
        if scenario == "trainer_optimizer" and rank == 1:
            time.sleep(
                PG_TIMEOUT + 3
            )  # keep the peer connected: a rank stuck in the vote times out
    except BaseException as exc:
        import traceback
        res["crash"] = f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def _spawn(
    scenario,
    world = 2,
    timeout = 240,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, tmp, scenario)) for r in range(world)]
        for p in procs:
            p.start()
        deadline = time.monotonic() + timeout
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
    assert all(r is not None and "crash" not in r for r in out), out
    want = os.path.realpath(os.path.join(ROOT, "unsloth", "models", "ep_native.py"))
    for r in out:
        assert os.path.realpath(r["ep_native"]) == want, (r["ep_native"], want)
    return out


def test_trainer_prebuilt_optimizer_refusal_reaches_every_rank_without_waiting():
    zero, one = _spawn("trainer_optimizer")
    assert zero["was_ep"] and not one["was_ep"], (zero, one)
    assert one["error"] and "never update" in one["error"], one
    # Rank 0 kept its expert parallel model: it must raise with rank 1 at once, not sit in the vote until the
    # process group timeout.
    assert zero["error"] and "refused on another rank: rank 1" in zero["error"], zero
    assert zero["seconds"] < PG_TIMEOUT - 1, zero
    assert zero["is_ep"] and not one["is_ep"], (zero, one)


def test_reapply_on_one_rank_only_names_the_every_rank_contract():
    zero, one = _spawn("rank_local")
    assert zero["was_ep"] and one["was_ep"], (zero, one)
    assert one["error"] is None, one
    assert zero["error"] and "must run on every rank" in zero["error"], zero
    assert zero["is_ep"], zero
