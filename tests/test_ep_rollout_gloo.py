# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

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
        repo = families.FAMILIES["gpt_oss"]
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
        params = (*self.ref.parameters(), *self.model.parameters())
        self.built = [(p, p.detach().clone()) for p in params]

    def spy_on_the_stacks(self):
        call, equal, group = self.rollout._call, [], self.epn._mesh(self.model).get_group()

        def spy(prior, args, kwargs, whole):
            if whole:
                fresh = [self.epn._gather_expert(p, group) for _, _, p in self.shards]
                read = [m._parameters[n] for m, n, _ in self.shards]
                equal.append(all(map(torch.equal, read, fresh)))
            return call(prior, args, kwargs, whole)

        self.rollout._call = spy
        return equal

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
        with torch.no_grad():
            for p, built in self.built:
                p.copy_(built)
            logits = [m(input_ids = torch.arange(1, 6)[None]).logits for m in (self.ref, self.model)]
        back = all(m._parameters[n] is p for m, n, p in self.shards)
        marks = any(self.epn._EP_WHOLE in b.__dict__ for b in self.blocks)
        found.update(
            stats = dict(self.rollout.STATS),
            back = back and not marks,
            after = float((logits[0] - logits[1]).abs().max() / logits[0].abs().max()),
        )
        return found


class _FullCard(torch.overrides.TorchFunctionMode):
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
    if why == "replica":
        s.replica._free_bytes = lambda device: (0 if rank >= 2 else 1 << 50, "")
    elif why == "cache":
        need = s.export._whole_bytes(s.items, 2)
        s.replica._free_bytes = lambda device: (need + s.replica._margin(need), "")
        s.kw["max_new_tokens"] = 4
    elif why == "offload" and rank == 1:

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

    def cache(module, args, output):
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
    equal = s.spy_on_the_stacks()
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
        with torch.no_grad():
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
        equal = equal,
    )


def _case_kept_experts(rank, world, event):
    s = _Setup(rank, world, ep = 2 if world > 2 else None)
    from unsloth.models import _decode_graphs

    s.replica._keeps_whole = lambda *a: True
    _decode_graphs.rl_generating = lambda: True
    names = {id(p): n for n, p in s.model.named_parameters()}
    for i, (p, _) in enumerate(s.items):
        p.requires_grad_(i % 2 == 0)
    whole = dict(s.ref.named_parameters())
    leaves = {id(m): m for _, owners in s.items for m, _ in owners}

    def cache(module, args, output):
        for name, p in module._parameters.items():
            if p is not None and "_unsloth_table_" + name not in module.__dict__:
                module.__dict__["_unsloth_table_" + name] = [p.data.reshape(-1)]

    def tables():
        return {
            (i, k): v[0].untyped_storage().data_ptr()
            for i, m in enumerate(leaves.values())
            for k, v in m.__dict__.items()
            if k.startswith("_unsloth_table_")
        }

    hooks = [m.register_forward_hook(cache) for m in leaves.values()]
    places, release, released = [], _decode_graphs.release, []
    _decode_graphs.release = lambda *a, **k: released.append(len(places)) or release(*a, **k)
    equal = s.spy_on_the_stacks()
    call, same, errors, trains, hidden = s.rollout._call, [], [], [], []

    def spy(prior, args, kwargs, whole):
        out = call(prior, args, kwargs, whole)
        if whole and len(places) == len(same) + len(errors):
            places.append(([m._parameters[n].data_ptr() for m, n, _ in s.shards], tables()))
        return out

    s.rollout._call = spy
    for step in range(5):
        if step == 3:
            if event == "lost" and rank == 1:
                s.blocks[0].__dict__[s.rollout._KEPT].whole.clear()
            elif event == "written":
                for p, _ in s.items:
                    with torch.no_grad():
                        p.data.mul_(0.5)
                        whole[names[id(p)]].mul_(0.5)
            elif event == "raises" and rank == 1:
                s.epn._join_shards, join = None, s.epn._join_shards
            elif event == "checksum" and rank == 1:
                prints, s.replica._prints = s.replica._prints, None
            elif event == "export":
                s.rollout.drop_kept(s.model)
        want = s.generate(s.ref)
        try:
            with torch.inference_mode(event == "inference"):
                same.append(torch.equal(s.generate(), want))
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        if event == "raises" and rank == 1 and step == 3:
            s.epn._join_shards = join
        if event == "checksum" and rank == 1 and step == 3:
            s.replica._prints = prints
        hidden.append(len(s.blocks[0].__dict__[s.replica._SEEN].whole))
        with torch.no_grad():
            s.model(input_ids = s.prompt[:, :3])
            trains.append(tables())
            for p, _ in s.items:
                if p.requires_grad:
                    p.mul_(1.5 + step)
                    whole[names[id(p)]].mul_(1.5 + step)
    for h in hooks:
        h.remove()
    s.rollout.drop_kept(s.model)
    return s.report(
        same = same,
        errors = errors,
        places = [a[0] == b[0] and a[1] == b[1] for a, b in zip(places, places[1:])],
        tables = len(places[0][1]),
        trains = all(t == trains[0] for t in trains) and len(trains[0]) > 0,
        released = released,
        equal = equal,
        hidden = hidden,
    )


def _case_training_ends(rank, world):
    s = _Setup(rank, world)
    import types

    from unsloth.models import _decode_graphs, _gc_train_scope

    s.replica._keeps_whole = lambda *a: True
    first, left = s.blocks[0].__dict__, []

    class Trainer:
        model = s.model

        def train(self):
            with _decode_graphs.rl_generation():
                for _ in range(2):
                    s.generate()
            left.append(s.rollout._KEPT in first)

    _gc_train_scope.patch_trainer_train_gc_scope(Trainer)
    Trainer().train()
    left.append(s.rollout._KEPT in first or s.replica._SEEN in first)
    Trainer.train.__wrapped__(Trainer())
    _gc_train_scope.drop_whole_weights(types.SimpleNamespace(model = s.model))
    left.append(s.rollout._KEPT in first or s.replica._SEEN in first)
    return s.report(left = left, same = torch.equal(s.generate(), s.generate(s.ref)))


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
    assert all(r["back"] for r in out), [(r["back"], r["stats"]) for r in out]
    assert all(r["after"] < 1e-5 for r in out), [r["after"] for r in out]
    return out


def test_a_rank_without_memory_for_the_gather_keeps_every_rank_split():
    for r in _spawn("_case_gather_out_of_memory"):
        assert r["same"] and r["stats"] == {"whole": 0, "split": 1, "kept": 0}, r


def test_out_of_memory_in_generate_repeats_it_split_on_every_rank():
    for r in _spawn("_case_generate_fails", kind = "memory"):
        assert r["same"] and r["again"] and r["stats"] == {"whole": 0, "split": 2, "kept": 0}, r


@pytest.mark.parametrize("kind", ["error", "once"])
def test_an_error_in_generate_reaches_every_rank(kind):
    results = _spawn("_case_generate_fails", kind = kind)
    assert ["another process" in r["errors"][0] for r in results] == [True, False], results
    assert all(r["again"] and r["stats"]["whole"] == 1 for r in results), results


@pytest.mark.parametrize("why", ["replica", "cache", "offload"])
def test_every_replica_takes_the_same_way(why):
    for r in _spawn("_case_votes", world = 4, why = why):
        assert r["same"] and r["stats"] == {"whole": 0, "split": 1, "kept": 0}, r


@pytest.mark.parametrize("inference", [False, True])
def test_each_generation_reads_the_experts_of_the_moment(inference):
    for r in _spawn("_case_state_of_the_moment", inference = inference):
        assert r["same"] and r["inner"] and r["stats"] == {"whole": 3, "split": 0, "kept": 0}, r
        assert r["alive"] == r["tables"] == [0, 0, 0], r
        assert r["released"] == [True] * 3, r
        assert r["exchanged"] == 0, r
        assert len(r["equal"]) >= 3 and all(r["equal"]), r


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize(
    "event", [None, "inference", "lost", "written", "export", "raises", "checksum"]
)
def test_the_next_rollout_uses_the_experts_of_the_last_one(event, world):
    for r in _spawn("_case_kept_experts", world = world, event = event):
        assert r["tables"] > 0 and r["trains"] and r["hidden"] == [0] * 5, r
        assert len(r["equal"]) >= 4 and all(r["equal"]), r
        if event in (None, "inference"):
            assert r["same"] == [True] * 5 and not r["errors"], r
            assert r["stats"] == {"whole": 5, "split": 0, "kept": 3}, r
            assert r["places"][1:] == [True] * 3, r
        elif event == "raises":
            assert r["same"] == [True] * 4 and len(r["errors"]) == 1, r
            assert r["stats"]["whole"] == 4, r
        else:
            assert r["same"] == [True] * 5 and not r["errors"], r
            assert r["stats"] == {
                "whole": 5,
                "split": 0,
                "kept": 1 if event == "checksum" else 2,
            }, r
            assert 3 in r["released"], r


def test_the_experts_are_counted_by_their_whole_size(monkeypatch):
    import types

    from unsloth.models import _decode_graphs, ep_rollout, tp_replica

    frozen = torch.nn.Parameter(torch.zeros(8), requires_grad = False)
    owner = types.SimpleNamespace(_parameters = {"weight": torch.zeros(16)})
    items, swaps, found = [(frozen, [(owner, "weight")])], [(owner, "weight", frozen)], []
    monkeypatch.setattr(
        tp_replica,
        "_keep",
        lambda first, rollout: found.append(rollout.held),
    )
    block, out, device = torch.nn.Module(), torch.zeros(2, 5), torch.device("cpu")
    monkeypatch.setattr(_decode_graphs, "rl_generating", lambda: False)
    assert ep_rollout._keeps(block, items, [], swaps, out, device) is None and not found
    monkeypatch.setattr(_decode_graphs, "rl_generating", lambda: True)
    assert ep_rollout._keeps(block, items, [], swaps, out, device) is None and found == [64]


def test_an_evaluation_and_the_end_of_training_free_the_kept_experts():
    for r in _spawn("_case_training_ends"):
        assert r["left"] == [True, False, True, False] and r["same"], r


def test_the_modules_of_other_models_are_not_walked():
    import types

    from unsloth.models import _gc_train_scope, ep_rollout  # noqa: F401

    class Plain(torch.nn.Module):
        def modules(self):
            raise AssertionError("an evaluation step walked the modules")

    for model in (Plain(), types.SimpleNamespace()):
        _gc_train_scope.drop_whole_weights(types.SimpleNamespace(model = model))


def test_trained_4bit_experts_are_never_used_again():
    import types

    from unsloth.models import ep_native, ep_rollout, tp_replica

    param = torch.nn.Parameter(torch.zeros(8))
    owner = types.SimpleNamespace(_parameters = {"weight": torch.nn.Parameter(torch.zeros(16))})
    items, device = [(param, [(owner, "weight")])], torch.device("cpu")
    for layout, usable in (((0, 1, 1, 2, 2, 2), True), (("4bit", 2, 2), False)):
        setattr(param, ep_native._EP, layout)
        kept = ep_rollout._Kept([(owner, "weight", param)], tp_replica._prints([], device), [])
        assert kept.holds(items, [param], device) is usable
