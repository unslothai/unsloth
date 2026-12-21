# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native EP's one-call expert path frees the received rows before the experts run, with balanced, skewed
(one rank owns every route, duplicate routes) and empty-rank routing; grads stay defined on the idle rank."""

import multiprocessing
import os

if os.environ.get("UNSLOTH_TEST_RANKS_ON_GPU") != "1" and (
    multiprocessing.parent_process() is not None
    or getattr(multiprocessing.current_process(), "_inheriting", False)
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import contextlib  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import weakref  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ep_expert_rows_gloo import _tiny_moe  # noqa: E402
from test_tp_native_gloo import _free_port, _import_checkout_unsloth  # noqa: E402

import transformers  # noqa: E402

SEQ = 64


def _instrument(ep_native, tp_native, skew):
    """Weakrefs to each received hidden-row buffer; the expert call records how many are still alive."""
    received, alive_at_experts = [], []
    a2a = ep_native._a2a

    def owned_a2a(x, send, recv, group):
        # Gloo's worker thread drops its finished work (which holds the output tensor) only after wait() returns,
        # so a weakref to that tensor can still be alive at the expert call. Probe a copy only the product holds.
        return a2a(x, send, recv, group).clone()

    ep_native._a2a = owned_a2a
    exchange = ep_native._Exchange
    apply = exchange.apply

    def recording_apply(send, recv, group, *tensors):
        out = apply(send, recv, group, *tensors)
        if len(tensors) == 2:  # (rows of x, routing weights): the received hidden rows are out[0]
            received.append(weakref.ref(out[0]))
        return out

    locals_ = tp_native._expert_locals

    @contextlib.contextmanager
    def checking_locals(shard):
        alive_at_experts.append(sum(ref() is not None for ref in received))
        received.clear()
        with locals_(shard):
            yield

    experts = ep_native._ep_experts

    def routed(shard, prior, hidden, index, weights):
        if skew:
            # Every route on rank 0's experts (some tokens twice on one expert): rank 1 receives nothing.
            index = index % shard.per_rank
        return experts(shard, prior, hidden, index, weights)

    exchange.apply = recording_apply
    tp_native._expert_locals = checking_locals
    ep_native._ep_experts = routed
    return alive_at_experts


def _run(rank, device, skew):
    from peft import LoraConfig, get_peft_model

    from unsloth.models import ep_native, tp_native

    model = _tiny_moe(device)
    torch.manual_seed(1)
    model = get_peft_model(
        model,
        LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False),
    )
    ep_native.apply_expert_parallel(model)
    alive = _instrument(ep_native, tp_native, skew)
    ids = torch.randint(0, 128, (1, SEQ), generator = torch.Generator().manual_seed(rank)).to(device)
    model.zero_grad(set_to_none = True)
    out = model(input_ids = ids, labels = ids)
    out.loss.backward()
    with torch.no_grad():
        model(input_ids = ids)
    grads = {
        n: p.grad.detach().cpu().clone()
        for n, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }
    idle = sum(getattr(s, "idle_skips", 0) for s in _shards(model))
    return {
        "alive": list(alive),
        "loss": out.loss.detach().cpu(),
        "grads": grads,
        "expert_lora": [n for n in grads if ".experts." in n and "lora_" in n],
        "calls": sum(s.calls for s in _shards(model)),
        "idle_skips": idle,
    }


def _shards(model):
    shards = [m.__dict__.get("_unsloth_tp_expert_shard") for m in model.modules()]
    return [s for s in shards if s is not None]


def _worker(rank, world, port, tmp, skew):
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
            res = _run(rank, device, skew)
    except Exception as e:
        import traceback
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    torch.save(res, os.path.join(tmp, f"r{rank}.pt"))


def _spawn(skew, world = 2):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, skew)) for r in range(world)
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
    return results


@pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason = "expert parallel needs fused MoE expert stacks (transformers >= 5)",
)
@pytest.mark.parametrize("skew", [False, True], ids = ["balanced", "one_rank_owns_all"])
def test_ep_receive_rows_released_before_experts(skew):
    results = _spawn(skew)
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        # 2 layers: forward, no_grad forward
        assert len(res["alive"]) == res["calls"] == 4, (rank, res["alive"], res["calls"])
        assert res["alive"] == [0] * len(res["alive"]), (rank, res["alive"])
        assert torch.isfinite(res["loss"]), rank
        assert res["expert_lora"], rank
        for name, g in res["grads"].items():
            assert torch.isfinite(g).all(), (rank, name)
    if skew:
        # Rank 1 owns no route: its experts still get (zero) grads through the empty-rank ties.
        idle_grads = results[1]["grads"]
        for name in results[1]["expert_lora"]:
            assert idle_grads[name].abs().sum() == 0, name
        busy = results[0]["grads"]
        assert any(busy[n].abs().sum() > 0 for n in results[0]["expert_lora"])
