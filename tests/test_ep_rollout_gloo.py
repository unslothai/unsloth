# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Generation on all experts under expert parallel: failures, votes and what is left afterwards."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import datetime  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import weakref  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

GiB = 1 << 30


class _Setup:
    def __init__(
        self,
        rank,
        world,
        ep = None,
    ):
        import test_ep_moe_families_gloo as families
        from torch.distributed.device_mesh import init_device_mesh

        build, self.tpn, self.epn = families._modules()
        from unsloth.models import ep_export, ep_rollout, tp_replica

        self.export, self.rollout, self.replica = ep_export, ep_rollout, tp_replica
        repo = families.FAMILIES["gpt_oss"]  # fused stacks on transformers 4 and 5
        self.ref = families._build(build, repo).eval()
        self.model = families._build(build, repo).eval()
        if ep is None:
            mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
        else:
            mesh = init_device_mesh("cpu", (world // ep, ep), mesh_dim_names = ("dp", "ep"))
        self.epn.apply_expert_parallel(self.model, mesh)
        vocab = self.tpn._text_config(self.ref).vocab_size
        g = torch.Generator().manual_seed(40 + rank)
        self.prompt = torch.randint(1, vocab, (2, 3 + rank), generator = g)
        self.kw = dict(
            max_new_tokens = 7 - 2 * rank if world == 2 else 4,
            do_sample = False,
            pad_token_id = 0,
            eos_token_id = None,
        )
        self.blocks = self.tpn.moe_blocks_with_experts(self.model)
        self.items = ep_export._expert_items(self.model)
        self.shards = self._stacks()

    def _stacks(self):
        return [(m, n, m._parameters[n]) for _, owners in self.items for m, n in owners]

    def generate(
        self,
        model = None,
        **kw,
    ):
        with torch.no_grad():
            return (model or self.model).generate(input_ids = self.prompt, **self.kw, **kw)

    def report(self, **found):
        """Collective: after it the model is the split one, and its forward still exchanges."""
        with torch.no_grad():
            logits = [m(input_ids = torch.arange(1, 6)[None]).logits for m in (self.ref, self.model)]
        back = all(m._parameters[n] is p for m, n, p in self.shards)
        marks = any(self.epn._EP_WHOLE in b.__dict__ for b in self.blocks)
        found.update(
            stats = dict(self.rollout.STATS),
            back = back and not marks,
            after = torch.allclose(*logits, atol = 1e-5),
        )
        return found


class _FullCard(torch.overrides.TorchFunctionMode):
    """Out of memory for every new tensor of `least` bytes."""

    def __init__(self, least):
        super().__init__()
        self.least = least

    def __torch_function__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        kwargs = kwargs or {}
        if func in (torch.empty, torch.Tensor.new_empty):
            size = args[-1] if isinstance(args[-1], (tuple, list, int)) else 0
            dtype = kwargs.get("dtype") or (
                args[0].dtype if func is torch.Tensor.new_empty else torch.float32
            )
            n = torch.Size([size] if isinstance(size, int) else size).numel()
            if n * torch.zeros((), dtype = dtype).element_size() >= self.least:
                raise torch.OutOfMemoryError("CUDA out of memory.")
        return func(*args, **kwargs)


def _case_gather_out_of_memory(rank, world):
    s = _Setup(rank, world)
    want = s.generate(s.ref)
    largest = max(s.export._local_bytes(p) for p, _ in s.items) * world
    with _FullCard(largest if rank else 1 << 60):
        got = s.generate()
    return s.report(same = torch.equal(got, want))


def _fail_at(s, step, error):
    calls = []

    def hook(module, args):
        calls.append(1)
        if len(calls) == step:
            raise error

    return s.blocks[-1].register_forward_pre_hook(hook)


def _case_generate_fails(rank, world, kind):
    from transformers import LogitsProcessorList, MinLengthLogitsProcessor

    s = _Setup(rank, world)
    want, errors = s.generate(s.ref), []
    error = (
        ValueError("a bad step")
        if kind == "error"
        else torch.OutOfMemoryError("CUDA out of memory.")
    )
    kw = {}
    if kind == "once":  # a processor may hold the failed attempt's state: no rank may start again
        kw["logits_processor"] = LogitsProcessorList(
            [MinLengthLogitsProcessor(0, 0, device = "cpu")] * (rank == 0)
        )
    hook = _fail_at(s, 3, error) if rank else None
    got = None
    try:
        got = s.generate(**kw)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    if hook is not None:
        hook.remove()
    again = s.generate()
    return s.report(
        same = got is not None and torch.equal(got, want),
        again = torch.equal(again, want),
        errors = errors,
    )


def _case_votes(rank, world, why):
    s = _Setup(rank, world, ep = 2)
    want = s.generate(s.ref)
    if why == "replica":  # only the second replica group is short
        s.replica._free_bytes = lambda device: (0 if rank >= 2 else 1 << 50, "")
    elif why == "cache":  # room for the experts and the margin, none for the cache of this call
        need = s.export._whole_bytes(s.items, 2)
        s.replica._free_bytes = lambda device: (need + s.replica._margin(need), "")
        s.kw["max_new_tokens"] = 4
    elif why == "offload" and rank == 1:  # ranks may swap different layers

        class Swap:
            indices, blocks = [0], []

        s.blocks[0].__dict__["_unsloth_block_swap"] = Swap()
    got = s.generate()
    s.blocks[0].__dict__.pop("_unsloth_block_swap", None)
    return s.report(same = torch.equal(got, want))


def _case_state_of_the_moment(rank, world, inference):
    s = _Setup(rank, world)
    from unsloth.models import _decode_graphs

    leaves = {id(m): m for _, owners in s.items for m, _ in owners}
    seen, released, nested, inner = [], [], [], []

    def cache(
        module, args, output
    ):  # as zoo's fused kernels do: tables over the stacks of this call
        for name, p in module._parameters.items():
            if p is not None and module.training is False:
                module.__dict__["_unsloth_table_" + name] = {"w": {"codes": [p.data.reshape(-1)]}}
                seen.append(weakref.ref(p))

    def again(module, args):
        if not nested:
            nested.append(1)
            inner.append(s.generate())

    release = _decode_graphs.release
    _decode_graphs.release = lambda *a, **k: released.append(
        all(m._parameters[n] is p for m, n, p in s.shards)
    ) or release(*a, **k)
    exchanged, sharded = [], s.epn._ep_experts
    s.epn._ep_experts = lambda *a: exchanged.append(1) or sharded(*a)
    same, alive, tables, first = [], [], [], s.generate(s.ref)
    for step in range(3):
        hooks = [m.register_forward_hook(cache) for m in leaves.values()]
        hooks.append(s.blocks[0].register_forward_pre_hook(again))
        with torch.inference_mode(inference):
            got = s.generate()
        for h in hooks:
            h.remove()
        shard_ids = {id(p) for _, _, p in s.shards}
        alive.append(sum(r() is not None and id(r()) not in shard_ids for r in seen))
        tables.append(
            sum(k.startswith("_unsloth_table_") for m in leaves.values() for k in m.__dict__)
        )
        same.append(torch.equal(got, s.generate(s.ref)))
        with torch.no_grad():  # an optimizer step: each rank moves the experts it holds
            whole = dict(s.ref.named_parameters())
            for name, p in s.model.named_parameters():
                scale = 1.5 + step
                p.mul_(scale)
                whole[name].mul_(scale)
    return s.report(
        same = all(same),
        inner = torch.equal(inner[0], first),
        alive = alive,
        tables = tables,
        released = released,
        exchanged = len(exchanged),
    )


def _worker(rank, world, tmp, case, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import torch.distributed as dist

    torch.set_num_threads(2)
    store = dist.FileStore(os.path.join(tmp, "rendezvous"), world)
    dist.init_process_group(
        "gloo", store = store, rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 40)
    )
    try:
        res = globals()[case](rank, world, **kwargs)
    except BaseException as exc:
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 300
        for p in procs:
            p.join(max(0, deadline - time.monotonic()))
            if p.is_alive():
                p.kill()
        out = [os.path.join(tmp, f"result_{r}.pt") for r in range(world)]
        out = [torch.load(f, weights_only = False) if os.path.exists(f) else None for f in out]
    assert all(r is not None and "error" not in r for r in out), out
    assert all(r["back"] and r["after"] for r in out), out
    return out


def test_a_rank_without_memory_for_the_gather_keeps_every_rank_split():
    for r in _spawn("_case_gather_out_of_memory"):
        assert r["same"] and r["stats"] == {"whole": 0, "split": 1}, r


def test_out_of_memory_in_generate_repeats_it_split_on_every_rank():
    for r in _spawn("_case_generate_fails", kind = "memory"):
        # The later call does not gather again.
        assert r["same"] and r["again"] and r["stats"] == {"whole": 0, "split": 2}, r


@pytest.mark.parametrize("kind", ["error", "once"])
def test_an_error_in_generate_reaches_every_rank(kind):
    results = _spawn("_case_generate_fails", kind = kind)
    assert ["another process" in r["errors"][0] for r in results] == [True, False], results
    assert all(r["again"] and r["stats"]["whole"] == 1 for r in results), results


@pytest.mark.parametrize("why", ["replica", "cache", "offload"])
def test_every_replica_takes_the_same_way(why):
    for r in _spawn("_case_votes", world = 4, why = why):
        assert r["same"] and r["stats"] == {"whole": 0, "split": 1}, r


@pytest.mark.parametrize("inference", [False, True])
def test_each_generation_reads_the_experts_of_the_moment(inference):
    for r in _spawn("_case_state_of_the_moment", inference = inference):
        assert r["same"] and r["inner"] and r["stats"] == {"whole": 3, "split": 0}, r
        assert r["alive"] == r["tables"] == [0, 0, 0], r
        assert r["released"] == [True] * 3, r
        assert r["exchanged"] == 0, r
