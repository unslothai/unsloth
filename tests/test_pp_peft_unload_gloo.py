# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""PEFT merge_and_unload() / unload() called directly on a pipeline parallel model (keep_replica), 2-rank gloo, CPU.

Each rank holds only its own stage's trained LoRA. Before, unload / merge_and_unload returned a model whose other
stages ran with the untrained, still attached adapters (logits off, no error). Now both refuse and point to
save_pretrained_merged; Unsloth's own merged exports (pp_collective) still merge every stage's training exactly."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys
import tempfile
import traceback
import zlib

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tests"))

from test_tp_native_oracle import ARCHS, _batch, build  # noqa: E402

TOL = 1e-4


def _delta(name, p):
    g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
    return torch.randn(p.shape, generator = g) * 0.05


def _split_and_train(world):
    """A PP model (keep_replica) whose every stage's LoRA moved, and a one-process reference with the same moves."""
    from torch.distributed.device_mesh import init_device_mesh

    from unsloth.models import pp_native

    repo, overrides = ARCHS["llama"]
    model, ref = build(repo, overrides), build(repo, overrides)
    ids = _batch(model)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("pp",))
    pp_native.apply_pipeline_parallel(
        model, mesh["pp"], config = pp_native.PPConfig(keep_replica = True)
    )
    mine = []
    with torch.no_grad():  # an optimizer step: each rank moves the trainable params of its stage
        for name, p in model.named_parameters():
            if p.requires_grad and p.device.type != "meta" and p.numel():
                p.add_(_delta(name, p))
                mine.append(name)
    every = [None] * world
    torch.distributed.all_gather_object(every, mine)
    owners = {name: r for r in range(world) for name in every[r]}
    with torch.no_grad():
        params = dict(ref.named_parameters())
        for name in owners:
            params[name].add_(_delta(name, params[name]))
    model.eval()
    ref.eval()
    return model, ref, ids, sorted(set(owners.values()))


def _case_unload(rank, world):
    from unsloth.models import pp_env

    out = {}
    for name in ("merge_and_unload", "unload"):
        model, ref, ids, owners = _split_and_train(world)
        res = {"owners": owners}
        try:
            got = getattr(model, name)()
        except RuntimeError as exc:
            res["refused"] = str(exc)
            got = None
        if got is not None:  # silently returned: is it the trained model?
            want = getattr(ref, name)()
            got.generate(input_ids = ids[:1, :4], max_new_tokens = 2, do_sample = False, pad_token_id = 0)
            with torch.no_grad():
                res["diff"] = float(
                    (got(input_ids = ids).logits - want(input_ids = ids).logits).abs().max()
                )
        else:  # refused: the model is untouched and the documented path (generate on the PP model) is exact
            res["lora_left"] = sum(1 for m in model.modules() if hasattr(m, "lora_A"))
            gen = model.generate(
                input_ids = ids[:1, :4], max_new_tokens = 3, do_sample = False, pad_token_id = 0
            )
            gen_ref = ref.generate(
                input_ids = ids[:1, :4], max_new_tokens = 3, do_sample = False, pad_token_id = 0
            )
            res["gen_eq"] = gen.tolist() == gen_ref.tolist()
            with torch.no_grad():
                res["diff"] = float(
                    (model(input_ids = ids).logits - ref(input_ids = ids).logits).abs().max()
                )
            pp_env.release_replica(model)
        out[name] = res

    # Unsloth's merged exports run merge_and_unload inside pp_collective (rank 0, every stage gathered): it
    # calls through and merges every stage's training.
    model, ref, ids, _ = _split_and_train(world)
    merged = pp_env.pp_collective(
        model,
        "save_pretrained_merged",
        lambda: {k: v.detach().clone() for k, v in model.merge_and_unload().state_dict().items()},
    )
    if rank == 0:
        want = ref.merge_and_unload().state_dict()
        out["export_keys_match"] = sorted(merged) == sorted(want)
        out["export_diff"] = max(float((merged[k] - want[k]).abs().max()) for k in want)
    return out


def _worker(rank, world, port, tmp):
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
            res = _case_unload(rank, world)
    except Exception:
        res["fatal"] = traceback.format_exc()[-3000:]
    finally:
        torch.save(res, os.path.join(tmp, f"r{rank}.pt"))
        if dist.is_initialized():
            dist.destroy_process_group()


def test_pp_peft_unload_is_refused_not_silently_wrong():
    from test_tp_native_gloo import _free_port

    world = 2
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, port, tmp)) for r in range(world)]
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
            pytest.skip(f"import unsloth failed on this host: {res['skip']}")
        assert "fatal" not in res, res.get("fatal")
    for rank, res in enumerate(results):
        for name in ("merge_and_unload", "unload"):
            r = res[name]
            assert r["owners"] == [0, 1], r  # both stages trained something
            if "refused" in r:
                assert f"`{name}()`" in r["refused"] and "save_pretrained_merged" in r["refused"], r
                assert r["lora_left"] > 0 and r["gen_eq"], r
            # Failing before: a silently returned model off by ~0.3 (the other stage's untrained LoRA).
            assert r["diff"] < TOL, (rank, name, r)
    assert results[0]["export_keys_match"], results[0]
    assert results[0]["export_diff"] < TOL, results[0]


def test_peft_unload_without_pipeline_parallel_is_untouched():
    """Not pipeline parallel: no instance override, PEFT's own merge_and_unload / unload run as before."""
    repo, overrides = ARCHS["llama"]
    for name in ("merge_and_unload", "unload"):
        model = build(repo, overrides)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.add_(_delta(n, p))
        model.eval()
        ids = _batch(model)
        with torch.no_grad():
            before = model(input_ids = ids).logits
        levels = [model, model.base_model]
        assert all(name not in level.__dict__ for level in levels)
        got = getattr(model, name)()
        assert sum(1 for m in got.modules() if hasattr(m, "lora_A")) == 0
        if name == "merge_and_unload":
            with torch.no_grad():
                assert float((got(input_ids = ids).logits - before).abs().max()) < TOL
