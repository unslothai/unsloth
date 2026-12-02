# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_FSDP2_SHARD_REF=1 under native FSDP2, gloo CPU world of 2 (fsdp2_native.py loaded on its own):
the full fine-tuning reference TRL builds after Trainer.__init__ is sharded over the policy's mesh, so each
rank keeps half of it, and its log-probs are unchanged. Off (the default), declined cases, and the policy
not being native all leave the reference as it was."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import copy  # noqa: E402
import sys  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _tiny():
    import transformers

    config = transformers.LlamaConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(config).float()


def _logps(model, ids):
    with torch.no_grad():
        logits = model(input_ids = ids).logits[:, :-1].float()
    return torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)


def _local_bytes(model):
    total = 0
    for p in model.parameters():
        t = p.to_local() if hasattr(p, "to_local") else p
        total += t.numel() * t.element_size()
    return total


def _worker(rank, world, port, out, case):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        UNSLOTH_FSDP2 = "1",
    )
    if case != "default_off":
        os.environ["UNSLOTH_FSDP2_SHARD_REF"] = "1"
    import datetime

    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        native = _load_native()
        policy = _tiny()
        ref = copy.deepcopy(policy)
        ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
        before = _logps(ref, ids)
        full_bytes = _local_bytes(ref)
        policy = native.shard_model(policy, native.FSDP2Config(device = "cpu"))
        args = SimpleNamespace(use_cpu = True, sync_ref_model = case == "sync_ref_model")
        trainer = SimpleNamespace(model = policy, ref_model = ref, args = args)
        result = native.native_fsdp2_shard_reference(trainer)
        after = _logps(trainer.ref_model, ids)
        out.put(
            (
                rank,
                dict(
                    engaged = result is not None,
                    native = native.is_native_fsdp2(trainer.ref_model),
                    dtensor = all(hasattr(p, "to_local") for p in trainer.ref_model.parameters()),
                    plain = [
                        n
                        for n, p in trainer.ref_model.named_parameters()
                        if not hasattr(p, "to_local")
                    ][:6],
                    frac = _local_bytes(trainer.ref_model) / full_bytes,
                    max_err = (after - before).abs().max().item(),
                    grads = any(p.requires_grad for p in trainer.ref_model.parameters()),
                ),
            )
        )
    except Exception as e:  # noqa: BLE001
        import traceback
        out.put((rank, dict(error = f"{e!r}\n{traceback.format_exc()}")))
    finally:
        dist.destroy_process_group()


def _run(case):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    mp.start_processes(
        _worker, args = (2, _free_port(), out, case), nprocs = 2, join = True, start_method = "spawn"
    )
    results = {}
    while not out.empty():
        rank, r = out.get(timeout = 5)
        results[rank] = r
    assert sorted(results) == [0, 1], results
    for rank, r in results.items():
        print("SHARD_REF", case, rank, r)
        assert "error" not in r, r["error"]
    return results


def test_reference_is_sharded_and_scores_the_same():
    for r in _run("on").values():
        assert r["engaged"] and r["native"] and r["dtensor"]
        assert r["frac"] < 0.55, r["frac"]  # half per rank (a little more for uneven dims)
        assert r["max_err"] == 0.0, r["max_err"]
        assert not r["grads"]


@pytest.mark.parametrize("case", ["default_off", "sync_ref_model"])
def test_reference_stays_replicated(case):
    for r in _run(case).values():
        assert not r["engaged"] and not r["native"] and not r["dtensor"]
        assert r["frac"] == 1.0 and r["max_err"] == 0.0
