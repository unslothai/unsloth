# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if os.environ.get("UNSLOTH_TEST_RANKS_ON_GPU") != "1" and (
    multiprocessing.parent_process() is not None
    or getattr(multiprocessing.current_process(), "_inheriting", False)
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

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
        # Deterministic, so the replay routes the same rows as the first pass.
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


def _abandoned(rank, device, reentrant):
    """What is still kept after passes that never finish their backward, the garbage collector off."""
    import gc
    import time

    from unsloth.models import ep_native

    os.environ["UNSLOTH_EP_KEEP_ROWS"] = "1"
    model = _tiny_moe(device)
    if (
        reentrant
    ):  # the autograd node owns the frame, as in Unsloth's own checkpoint (which needs a GPU)
        from unsloth_zoo.gradient_checkpointing import patch_checkpoint_function_routing
        patch_checkpoint_function_routing()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": reentrant})
    if reentrant:
        model.enable_input_require_grads()
    model.train()
    ep_native.apply_expert_parallel(model)
    shards = _shards(model)
    ids = torch.randint(0, 128, (1, SEQ), generator = torch.Generator().manual_seed(rank)).to(device)
    left = lambda: sum(len(v) for v in ep_native._KEPT_ROWS.values())

    def released():
        """Another thread can hold on to a finished pass for a few milliseconds more."""
        end = time.monotonic() + 10
        while left() and time.monotonic() < end:
            time.sleep(0.001)
        return left()

    loss = lambda: model(input_ids = ids, labels = ids).loss
    seen = {}
    gc.collect()
    gc.disable()

    kept = loss()
    seen["graph alive"] = left()
    del kept
    seen["forward without backward"] = released()

    kept = loss()
    model.eval()
    with torch.no_grad():
        loss()
    model.train()
    seen["eval between"] = left()
    kept.backward()
    del kept
    seen["after that backward"] = released()

    # The second block raises on every rank: in the first pass, then in the recompute.
    experts, fail = ep_native._ep_experts, {"replay": False}

    def failing(shard, *args):
        if shard is shards[1 - fail["replay"]] and torch.is_grad_enabled() | (not fail["replay"]):
            if not fail["replay"] or fail["armed"]:
                raise RuntimeError("stopped here")
        return experts(shard, *args)

    ep_native._ep_experts = failing
    try:
        loss()
    except RuntimeError as e:
        assert "stopped here" in str(e), e
    seen["forward raised"] = released()
    fail.update(replay = True, armed = False)
    kept = loss()
    fail["armed"] = True
    try:
        kept.backward()
    except RuntimeError as e:
        assert "stopped here" in str(e), e
        seen["raised in the recompute"] = left()
    del kept
    seen["backward raised"] = released()
    gc.enable()
    return {"seen": seen}


def _run(
    rank,
    device,
    reuse,
    keep = "auto",
):
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model

    from unsloth.models import ep_native

    os.environ["UNSLOTH_EP_REPLAY_COUNTS"] = "1" if reuse else "0"
    # "one_rank": rank 1 has no room, so no rank keeps its rows.
    os.environ["UNSLOTH_EP_KEEP_ROWS"] = {"one_rank": str(1 - rank)}.get(keep, keep)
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
    ep_native.EP_KEPT_STATS.update(kept = 0, reused = 0)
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
        "kept": dict(ep_native.EP_KEPT_STATS),
        "left": sum(len(v) for v in ep_native._KEPT_ROWS.values()),
        "calls": sum(s.calls for s in _shards(model)),
    }


def _shards(model):
    shards = [m.__dict__.get("_unsloth_tp_expert_shard") for m in model.modules()]
    return [s for s in shards if s is not None]


def _worker(rank, world, port, tmp, reuse, keep):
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
            if keep.startswith("abandoned"):
                res = _abandoned(rank, device, keep.endswith(" reentrant"))
            else:
                res = _run(rank, device, reuse, keep)
    except Exception as e:
        import traceback
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    torch.save(res, os.path.join(tmp, f"r{rank}.pt"))


def _spawn(
    reuse,
    world = 2,
    keep = "auto",
):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, reuse, keep))
            for r in range(world)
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


@pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason = "expert parallel needs fused MoE expert stacks (transformers >= 5)",
)
def test_ep_checkpoint_replay_reuses_kept_rows():
    """UNSLOTH_EP_KEEP_ROWS: the recompute reads the first pass's rows; the same losses and gradients, bit for bit."""
    kept, sent, one = _spawn(True, keep = "1"), _spawn(True, keep = "0"), _spawn(True, keep = "one_rank")
    for rank in range(2):
        a, b, c = kept[rank], sent[rank], one[rank]
        assert a["kept"] == {"kept": 4, "reused": 4} and a["left"] == 0, a
        assert b["kept"] == c["kept"] == {"kept": 0, "reused": 0}, (b["kept"], c["kept"])
        # Four exchanges of rows per call forward and three backward: the recompute's four are gone.
        assert b["counts"] == c["counts"] == {"split": 4, "rows": 44}, (b["counts"], c["counts"])
        assert a["counts"] == {"split": 4, "rows": 28}, a["counts"]
        for other in (b, c):
            assert all(torch.equal(x, y) for x, y in zip(a["losses"], other["losses"]))
            for ga, gb in zip(a["grads"], other["grads"]):
                assert ga.keys() == gb.keys()
                assert all(torch.equal(ga[n], gb[n]) for n in ga)


@pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason = "expert parallel needs fused MoE expert stacks (transformers >= 5)",
)
@pytest.mark.parametrize("checkpoint", ["non_reentrant", "reentrant"])
def test_abandoned_passes_free_their_kept_rows(checkpoint):
    """Kept rows go with the graph of their pass: no backward, an evaluation in between, an error on the way."""
    for res in _spawn(True, keep = f"abandoned {checkpoint}"):
        assert res["seen"] == {
            "graph alive": 2,
            "forward without backward": 0,
            "eval between": 2,
            "after that backward": 0,
            "forward raised": 0,
            "raised in the recompute": 1,
            "backward raised": 0,
        }, res["seen"]


def _state(**values):
    from unsloth.models import ep_native
    return {**ep_native._new_keep_state(), **values}


class _Shard:
    blocks, ep = 10, 2


@pytest.mark.parametrize(
    "steps, peak_gb, held, expected",
    [(0, 2, 0, False), (1, 2, 0, True), (1, 11.5, 0, False), (1, 11.5, 2 * 2**30, True)],
)
def test_rows_are_kept_only_with_room(monkeypatch, steps, peak_gb, held, expected):
    """The first step never keeps; later ones do when the peak of the earlier steps left room for all blocks."""
    _import_checkout_unsloth()
    from unsloth.models import ep_native

    monkeypatch.delenv("UNSLOTH_EP_KEEP_ROWS", raising = False)
    monkeypatch.setattr(_Shard, "keep_state", _state(steps = steps, held = held), raising = False)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: int(peak_gb * 2**30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 8 * 2**30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4 * 2**30, 16 * 2**30))
    x = torch.empty(4096, 2048, dtype = torch.bfloat16, device = "meta")  # 10 blocks: 320 MiB

    class Row:
        device, shape = torch.device("cuda", 0), x.shape
        element_size = staticmethod(x.element_size)

    assert ep_native._room_for_rows(_Shard, Row) is expected
    monkeypatch.setenv("UNSLOTH_EP_KEEP_ROWS", "0")
    assert ep_native._room_for_rows(_Shard, Row) is False


def test_a_new_trainer_starts_with_fresh_measurements(monkeypatch):
    """Two models keep apart, a second trainer starts over, and rows another rank refused do not count as held."""
    _import_checkout_unsloth()
    from unsloth.models import ep_native

    def model(blocks = 2):
        net, state = torch.nn.Sequential(*[torch.nn.Linear(1, 1) for _ in range(blocks)]), _state()
        for block in net:
            shard = block.__dict__["_unsloth_tp_expert_shard"] = _Shard()
            shard.keep_state = state
        return net

    a, b = model(), model()
    first = a[0].__dict__["_unsloth_tp_expert_shard"]
    first.keep_state.update(steps = 3, peak = 5, asked = (3, 4096), keep = True, need = 7, held = 7)
    assert a[1].__dict__["_unsloth_tp_expert_shard"].keep_state["steps"] == 3
    assert b[0].__dict__["_unsloth_tp_expert_shard"].keep_state == _state()
    ep_native._reset_keep_state(a)
    assert all(m.__dict__["_unsloth_tp_expert_shard"].keep_state == _state() for m in a)

    first.keep_state.update(steps = 1, need = 7)
    ep_native._keep_rows(first, (None, 0), None, None, None, None)
    assert first.keep_state["held"] == 0
