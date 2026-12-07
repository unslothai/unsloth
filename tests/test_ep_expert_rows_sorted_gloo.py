# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_EP_EXPERT_ROWS chunks run in local expert order (few experts per chunk) and still match one experts call."""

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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ep_expert_rows_gloo import _chunked_calls, _tiny_moe  # noqa: E402
from test_tp_native_gloo import _free_port, _import_checkout_unsloth  # noqa: E402

import transformers  # noqa: E402

SEQ, ROWS = 64, 16


def _run(rank):
    from peft import LoraConfig, get_peft_model

    from unsloth.models import ep_native

    model = _tiny_moe("cpu")
    torch.manual_seed(1)
    model = get_peft_model(
        model,
        LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False),
    )
    ep_native.apply_expert_parallel(model)
    chunks = []
    real = ep_native._ep_expert_chunk

    def spy(shard, prior, dense, got_x, row, ic, wc, *rest):
        chunks.append(ic.reshape(-1).tolist())
        return real(shard, prior, dense, got_x, row, ic, wc, *rest)

    ids = torch.randint(0, 128, (1, SEQ), generator = torch.Generator().manual_seed(rank))
    out = {}
    for arm in ("one_call", "chunked"):
        if arm == "chunked":
            os.environ["UNSLOTH_EP_EXPERT_ROWS"] = str(ROWS)
            ep_native._ep_expert_chunk = spy
        model.zero_grad(set_to_none = True)
        res = model(input_ids = ids, labels = ids)
        res.loss.backward()
        out[arm] = {
            "loss": res.loss.detach(),
            "logits": res.logits.detach(),
            "grads": {
                n: p.grad.detach().clone()
                for n, p in model.named_parameters()
                if p.requires_grad and p.grad is not None
            },
        }
    ep_native._ep_expert_chunk = real
    os.environ.pop("UNSLOTH_EP_EXPERT_ROWS", None)
    out["chunks"] = chunks
    shards = [m.__dict__.get("_unsloth_tp_expert_shard") for m in model.modules()]
    out["per_rank"] = next(s.per_rank for s in shards if s is not None)
    out["chunked_calls"] = _chunked_calls(model)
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
    for key in ("UNSLOTH_EP_SIZE", "UNSLOTH_PARALLEL", "UNSLOTH_EP_EXPERT_ROWS"):
        os.environ.pop(key, None)
    torch.set_num_threads(1)
    import torch.distributed as dist

    try:
        error = _import_checkout_unsloth()
        if error is not None:
            res = {"skip": error}
        else:
            from unsloth import context_parallel as cpm

            cpm.DEVICE_TYPE_TORCH = "cpu"
            dist.init_process_group("gloo")
            res = _run(rank)
    except Exception as e:
        import traceback
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    torch.save(res, os.path.join(tmp, f"r{rank}.pt"))


def _spawn(world = 2):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, port, tmp)) for r in range(world)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
            if p.is_alive():
                p.kill()
        results = []
        for r in range(world):
            path = os.path.join(tmp, f"r{r}.pt")
            results.append(
                torch.load(path, weights_only = False)
                if os.path.exists(path)
                else {"error": f"rank {r} died"}
            )
    if "skip" in results[0]:
        pytest.skip(f"import unsloth failed on this host: {results[0]['skip']}")
    return results


@pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason = "expert parallel needs fused MoE expert stacks (transformers >= 5)",
)
def test_ep_expert_rows_chunks_are_expert_sorted_and_match_one_call():
    for rank, res in enumerate(_spawn()):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["chunked_calls"] > 0, ("the chunked path never ran", rank)
        one, chunked = res["one_call"], res["chunked"]
        torch.testing.assert_close(chunked["loss"], one["loss"], rtol = 1e-5, atol = 1e-6)
        torch.testing.assert_close(chunked["logits"], one["logits"], rtol = 1e-5, atol = 1e-5)
        assert chunked["grads"].keys() == one["grads"].keys()
        for name, g in one["grads"].items():
            torch.testing.assert_close(chunked["grads"][name], g, rtol = 1e-4, atol = 1e-6, msg = name)
        # Each chunk holds a run of local experts, so all chunks together read far fewer than C * E_local.
        chunks, per_rank = res["chunks"], res["per_rank"]
        assert len(chunks) >= 4, (rank, len(chunks))
        for ids in chunks:
            assert ids == sorted(ids), (rank, ids)
        total = sum(len(set(ids)) for ids in chunks)
        assert total < len(chunks) * per_rank, (rank, total, len(chunks), per_rank)
