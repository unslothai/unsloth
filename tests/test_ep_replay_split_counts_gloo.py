# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A checkpoint replay of native EP reuses its first pass's split counts: no count all_to_all, the same loss and
bitwise the same router and expert grads as exchanging the counts again (UNSLOTH_EP_REPLAY_COUNTS=0), with
asymmetric routes (a rank's tokens sent mostly to one rank, some twice to one expert) over two steps."""

import multiprocessing
import os

if os.environ.get("UNSLOTH_TEST_RANKS_ON_GPU") != "1" and (
    multiprocessing.parent_process() is not None
    or getattr(multiprocessing.current_process(), "_inheriting", False)
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ep_expert_rows_gloo import _tiny_moe  # noqa: E402
from test_tp_native_gloo import _free_port, _import_checkout_unsloth  # noqa: E402

import transformers  # noqa: E402

SEQ, STEPS = 32, 2


def _skewed(ep_native, rank):
    experts = ep_native._ep_experts

    def routed(shard, prior, hidden, index, weights):
        # Rank 0: every route on rank 0's experts, some tokens twice on one expert. Rank 1: even tokens as routed,
        # odd tokens on rank 1's experts. Deterministic, so the first pass and the replay agree.
        if rank == 0:
            index = index % shard.per_rank
        else:
            odd = torch.arange(index.shape[0], device = index.device) % 2 == 1
            moved = index % shard.per_rank + shard.per_rank
            index = torch.where(odd.view(-1, *([1] * (index.dim() - 1))), moved, index)
        return experts(shard, prior, hidden, index, weights)

    ep_native._ep_experts = routed


def _counting(dist, counts):
    a2a = dist.all_to_all_single

    def counted(output, input, *args, **kwargs):
        if input.dtype == torch.int64 and input.dim() == 1:
            counts["split"] += 1
        else:
            counts["rows"] += 1
        return a2a(output, input, *args, **kwargs)

    dist.all_to_all_single = counted


def _run(rank, device, reuse):
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model

    from unsloth.models import ep_native

    os.environ["UNSLOTH_EP_REPLAY_COUNTS"] = "1" if reuse else "0"
    model = _tiny_moe(device)
    torch.manual_seed(1)
    model = get_peft_model(
        model,
        LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    model.train()
    ep_native.apply_expert_parallel(model)
    _skewed(ep_native, rank)
    counts = {"split": 0, "rows": 0}
    _counting(dist, counts)
    ep_native.EP_REPLAY_STATS.update(counts_stored = 0, counts_reused = 0)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr = 0.1)
    losses, grads = [], []
    for step in range(STEPS):
        ids = torch.randint(
            0, 128, (1, SEQ), generator = torch.Generator().manual_seed(10 * step + rank)
        ).to(device)
        out = model(input_ids = ids, labels = ids)
        out.loss.backward()
        losses.append(out.loss.detach().cpu())
        grads.append(
            {
                n: p.grad.detach().cpu().clone()
                for n, p in model.named_parameters()
                if p.grad is not None
            }
        )
        opt.step()
        opt.zero_grad(set_to_none = True)
    return {
        "losses": losses,
        "grads": grads,
        "counts": counts,
        "stats": dict(ep_native.EP_REPLAY_STATS),
        "calls": sum(s.calls for s in _shards(model)),
    }


def _shards(model):
    shards = [m.__dict__.get("_unsloth_tp_expert_shard") for m in model.modules()]
    return [s for s in shards if s is not None]


def _worker(rank, world, port, tmp, reuse):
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
            on_gpu = os.environ.get("UNSLOTH_TEST_RANKS_ON_GPU") == "1"
            device = f"cuda:{rank}" if on_gpu else "cpu"
            if on_gpu:
                torch.cuda.set_device(rank)
            else:
                from unsloth import context_parallel as cpm
                cpm.DEVICE_TYPE_TORCH = "cpu"
            dist.init_process_group("nccl" if on_gpu else "gloo")
            res = _run(rank, device, reuse)
    except Exception as e:
        import traceback
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    torch.save(res, os.path.join(tmp, f"r{rank}.pt"))


def _spawn(reuse, world = 2):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, reuse)) for r in range(world)
        ]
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
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
    return results


@pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason = "expert parallel needs fused MoE expert stacks (transformers >= 5)",
)
def test_ep_checkpoint_replay_reuses_split_counts():
    reused, exchanged = _spawn(True), _spawn(False)
    for rank in range(2):
        a, b = reused[rank], exchanged[rank]
        # 2 layers x 2 steps, each a first pass and a replay.
        assert a["calls"] == b["calls"] == 8, (a["calls"], b["calls"])
        assert b["stats"] == {"counts_stored": 0, "counts_reused": 0}, b["stats"]
        assert a["stats"] == {"counts_stored": 4, "counts_reused": 4}, a["stats"]
        assert b["counts"]["split"] == 8 and a["counts"]["split"] == 4, (a["counts"], b["counts"])
        assert a["counts"]["rows"] == b["counts"]["rows"], (a["counts"], b["counts"])
        for la, lb in zip(a["losses"], b["losses"]):
            assert torch.equal(la, lb), (rank, la, lb)
        for ga, gb in zip(a["grads"], b["grads"]):
            assert ga.keys() == gb.keys()
            # Router LoRA grads flow through the replayed routing weights.
            assert any(".mlp.gate.lora_" in n for n in ga), sorted(ga)[:4]
            assert any(".experts." in n and "lora_" in n for n in ga)
            for name in ga:
                assert torch.equal(ga[name], gb[name]), (rank, name)
