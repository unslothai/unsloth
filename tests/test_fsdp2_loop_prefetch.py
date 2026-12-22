# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 explicit prefetch on a fixed-loop decoder (Inkling-2-Mini: layers [start, end) run
loop_num_passes times before the layers after them).

Registration-order lists name the wrong unit on one occurrence of a looped layer: with A B C D and B C looped
twice (execution A B C B C D, backward D C B C B A) the first forward of C prefetched D and the first backward of
B prefetched A. The plan now follows the execution order: forward lists switch per occurrence, backward keeps the
prefix every occurrence shares (FSDP2's own reverse post-forward order otherwise). Plain stacks and unverified
loops keep the registration-order plan. The execution order comes from inkling2.inkling2_stage_layers (the
looping code Unsloth runs for pipeline stages, matching transformers' Inkling2LoopTextModel.forward) and a real
autograd backward; the FSDP API is mocked, and two gloo ranks run real fully_shard.
"""

from __future__ import annotations

import ast
import importlib.util
import os
from types import SimpleNamespace

import pytest

if __import__("multiprocessing").parent_process() is not None or getattr(
    __import__("multiprocessing").current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

torch = pytest.importorskip("torch")

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.join(HERE, "..", "unsloth", "models", "fsdp2_perf.py")
INKLING2 = os.path.join(HERE, "..", "unsloth", "models", "inkling2.py")

_spec = importlib.util.spec_from_file_location("_fsdp2_perf_loop_prefetch", PERF)
fsdp2_perf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fsdp2_perf)


def _stage_layers():
    """inkling2.inkling2_stage_layers by source (importing unsloth.models would import unsloth)."""
    with open(INKLING2, encoding = "utf-8") as f:
        tree = ast.parse(f.read(), filename = INKLING2)
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "inkling2_stage_layers"
    )
    scope = {}
    exec(compile(ast.Module([fn], []), INKLING2, "exec"), scope)
    return scope["inkling2_stage_layers"]


inkling2_stage_layers = _stage_layers()

D = 8


class Block(torch.nn.Module):
    attention_type = "full_attention"
    is_block_boundary = False

    def __init__(self, name):
        super().__init__()
        self.name = name
        self.w = torch.nn.Linear(D, D)

    def forward(
        self,
        h,
        b,
        messages = None,
        cache_offset = None,
        **kwargs,
    ):
        if messages is not None:
            h = h + messages
        return h + torch.tanh(self.w(h))


class MessageInput(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.full((D,), 0.1))

    def forward(self, previous_b, previous_h, loop_layer_idx):
        return previous_h * self.scale


class LoopDecoder(torch.nn.Module):
    """Four blocks A B C D; with a loop, B C run `passes` times (Inkling-2-Mini's text model shape)."""

    def __init__(
        self,
        loop = (1, 3, 2),
        model_type = "inkling2_loop_text",
        message_input = True,
    ):
        super().__init__()
        self.config = SimpleNamespace(model_type = model_type, num_hidden_layers = 4)
        if loop is not None:
            start, end, passes = loop
            self.config.loop_layer_index_start = start
            self.config.loop_layer_index_end = end
            self.config.loop_num_passes = passes
        self.layers = torch.nn.ModuleList(Block(n) for n in "ABCD")
        if message_input:
            self.message_input = MessageInput()

    def forward(
        self,
        h,
        checkpoint = False,
    ):
        b = h.new_zeros(*h.shape[:-1], 0, h.shape[-1])
        kwargs = {"full_attention": {}}
        if not hasattr(self, "message_input") or self.config.model_type not in (
            "inkling2_loop_text",
            "inkling2_loop",
        ):
            for layer in self.layers:
                h = layer(h, b)
            return h
        return inkling2_stage_layers(self, 0, len(self.layers), h, b, kwargs)[0]


class Model(torch.nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.embed = torch.nn.Embedding(16, D)
        self.model = LoopDecoder(**kw)
        self.head = torch.nn.Linear(D, 16, bias = False)

    def forward(self, ids):
        h = self.model(self.embed(ids))
        return torch.nn.functional.cross_entropy(self.head(h).flatten(0, 1), ids.flatten())


def _mock_fully_shard(module, **kwargs):
    """Stands in for fully_shard: the prefetch setters record their targets on the module."""
    module._fwd = []
    module._bwd = []
    module.set_modules_to_forward_prefetch = lambda mods, m = module: setattr(
        m, "_fwd", [x.name for x in mods]
    )
    module.set_modules_to_backward_prefetch = lambda mods, m = module: setattr(
        m, "_bwd", [x.name for x in mods]
    )


def _plan(model, depth):
    units = list(model.model.layers)
    fsdp2_perf.shard_model_layout(
        model,
        units,
        None,
        fsdp2_perf.FSDP2Layout(),
        fully_shard_fn = _mock_fully_shard,
        forward_prefetch = depth,
        backward_prefetch = depth,
    )
    return units


def _trace(
    model,
    steps = 1,
    checkpoint = False,
):
    """Real forward / autograd order of the blocks with the prefetch list each held when it ran (forward:
    appended pre-hook, so after the plan's own hooks; backward: full backward pre-hook)."""
    fwd, bwd = [], []
    handles = []
    for layer in model.model.layers:
        handles.append(
            layer.register_forward_pre_hook(
                lambda m, a: fwd.append((m.name, list(m._fwd)))
                if torch._C._current_graph_task_id() == -1
                else None
            )
        )
        handles.append(
            layer.register_full_backward_pre_hook(lambda m, g: bwd.append((m.name, list(m._bwd))))
        )
    ids = torch.randint(0, 16, (2, 5), generator = torch.Generator().manual_seed(0))
    for _ in range(steps):
        model(ids).backward()
    for h in handles:
        h.remove()
    return fwd, bwd


STEP = "ABCBCD"


def _check_against_execution(fwd, bwd, depth):
    """Every installed list names units that really run next (forward: exactly the next `depth` distinct
    ones; backward: a prefix of them, empty meaning FSDP2's default)."""

    def next_units(seq, at):
        seen, out = {seq[at][0]}, []
        step_end = (at // len(STEP) + 1) * len(
            STEP
        )  # a step's last unit prefetches nothing past it
        for name, _ in seq[at + 1 : step_end]:
            if len(out) >= depth or name in seen:
                break
            seen.add(name)
            out.append(name)
        return out

    for at, (name, ahead) in enumerate(fwd):
        assert ahead == next_units(fwd, at), (at, name, ahead, [n for n, _ in fwd])
    for at, (name, behind) in enumerate(bwd):
        want = next_units(bwd, at)
        assert behind == want[: len(behind)], (at, name, behind, [n for n, _ in bwd])


@pytest.mark.parametrize("depth", [1, 2])
def test_looped_decoder_prefetches_the_units_that_run_next(depth):
    torch.manual_seed(0)
    model = Model()
    _plan(model, depth)
    fwd, bwd = _trace(model, steps = 2)
    assert [n for n, _ in fwd] == list("ABCBCD") * 2
    assert [n for n, _ in bwd] == list("DCBCBA") * 2
    _check_against_execution(fwd, bwd, depth)


def test_looped_plan_at_depth_one():
    torch.manual_seed(0)
    model = Model()
    _plan(model, 1)
    fwd, bwd = _trace(model)
    # C first prefetches B (the second pass), then D; B always prefetches C.
    assert fwd == [
        ("A", ["B"]),
        ("B", ["C"]),
        ("C", ["B"]),
        ("B", ["C"]),
        ("C", ["D"]),
        ("D", []),
    ]
    # B is followed by C then A in backward: no explicit list (FSDP2's default follows each occurrence).
    assert dict(bwd) == {"D": ["C"], "C": ["B"], "B": [], "A": []}


def test_gradient_checkpointing_recompute_does_not_count_an_occurrence():
    torch.manual_seed(0)
    model = Model()
    _plan(model, 1)
    for layer in model.model.layers:
        layer.forward = lambda *a, _f = layer.forward, **k: torch.utils.checkpoint.checkpoint(
            _f, *a, use_reentrant = False, **k
        )
    fwd, bwd = _trace(model, steps = 3)
    assert [n for n, _ in fwd] == list("ABCBCD") * 3
    _check_against_execution(fwd, bwd, 1)


@pytest.mark.parametrize(
    "kw",
    [
        dict(loop = None),  # ordinary stack
        dict(loop = (1, 3, 1)),  # one pass: a plain stack
        dict(model_type = "llama"),  # not a known looping decoder
        dict(message_input = False),
        dict(loop = (1, 9, 2)),  # bounds outside the layers
    ],
)
@pytest.mark.parametrize("depth", [1, 2])
def test_plain_stacks_and_unverified_loops_keep_the_registration_order_plan(kw, depth):
    torch.manual_seed(0)
    model = Model(**kw)
    units = _plan(model, depth)
    schedule = getattr(fsdp2_perf, "fixed_loop_schedule", None)  # absent before loop-aware prefetch
    assert schedule is None or schedule(model, units) is None
    names = [u.name for u in units]
    for i, unit in enumerate(units):
        assert unit._fwd == names[i + 1 : i + 1 + depth]
        assert unit._bwd == names[max(0, i - depth) : i][::-1]
        assert not getattr(unit, "_unsloth_occurrence_prefetch", None)


def test_loop_with_a_missing_unit_is_unverified():
    model = Model()
    units = [model.model.layers[i] for i in (0, 1, 3)]  # C stayed in the root
    assert fsdp2_perf.fixed_loop_schedule(model, units) is None
    units = list(model.model.layers)
    order, decoder = fsdp2_perf.fixed_loop_schedule(model, units)
    assert order == [0, 1, 2, 1, 2, 3] and decoder is model.model


def test_schedule_with_extra_units_and_three_passes():
    model = Model(loop = (1, 3, 3))
    extra = torch.nn.Linear(2, 2)
    units = [extra, *model.model.layers]
    order, _ = fsdp2_perf.fixed_loop_schedule(model, units)
    assert order == [0, 1, 2, 3, 2, 3, 2, 3, 4]


# Two gloo ranks, real fully_shard: loss / gradients match an unsharded copy and every forward prefetch FSDP2
# issues names the unit that runs next.


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _worker(rank, world, port, checkpoint, out):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    dist.init_process_group("gloo", rank = rank, world_size = world)
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy
        from torch.distributed.tensor import DTensor

        torch.manual_seed(0)
        ref = Model()
        torch.manual_seed(0)
        model = Model()
        units = list(model.model.layers)
        wrapped = fsdp2_perf.shard_model_layout(
            model,
            units,
            MixedPrecisionPolicy(),
            fsdp2_perf.FSDP2Layout(),
            forward_prefetch = 1,
            backward_prefetch = 1,
        )
        if checkpoint:
            for m in (ref, model):
                for layer in m.model.layers:
                    layer.forward = (
                        lambda *a, _f = layer.forward, **k: torch.utils.checkpoint.checkpoint(
                            _f, *a, use_reentrant = False, **k
                        )
                    )
        name = {id(u._get_fsdp_state()): u.name for u in wrapped}
        fwd = []
        for u in wrapped:
            u.register_forward_pre_hook(
                lambda m, a: fwd.append(
                    (m.name, [name[id(s)] for s in m._get_fsdp_state()._states_to_forward_prefetch])
                )
                if torch._C._current_graph_task_id() == -1
                else None
            )
        ids = torch.randint(0, 16, (2, 5), generator = torch.Generator().manual_seed(1))
        diffs = []
        for _ in range(2):
            for m in (ref, model):
                for p in m.parameters():
                    p.grad = None
            ref_loss = ref(ids)
            ref_loss.backward()
            loss = model(ids)
            loss.backward()
            diffs.append(abs(float(loss) - float(ref_loss)))
            ref_grads = dict(ref.named_parameters())
            for n, p in model.named_parameters():
                g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
                diffs.append(float((g - ref_grads[n].grad).abs().max()))
        if rank == 0:
            out.put({"fwd": fwd, "max_diff": max(diffs)})
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("checkpoint", [False, True])
def test_two_gloo_ranks_real_fully_shard(checkpoint):
    dist = pytest.importorskip("torch.distributed")
    pytest.importorskip("torch.distributed.fsdp")
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(
            "torch.distributed was built without the gloo backend, so two CPU ranks cannot run here"
        )
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.SimpleQueue()
    mp.start_processes(
        _worker, args = (2, _free_port(), checkpoint, out), nprocs = 2, join = True, start_method = "spawn"
    )
    res = out.get()
    assert res["max_diff"] < 1e-5, res
    one = [("A", ["B"]), ("B", ["C"]), ("C", ["B"]), ("B", ["C"]), ("C", ["D"]), ("D", [])]
    assert res["fwd"] == one * 2, res["fwd"]
