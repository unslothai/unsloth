# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The automatic int8 LoRA base under DDP: two gloo ranks train on the same base, whatever differs between them, and a
resumed run keeps it. In int8 they compute what one process with the int8 base computes."""

from __future__ import annotations

import os
import sys
import types

import pytest

pytest.importorskip("accelerate")
pytest.importorskip("peft")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # spawned ranks inherit sys.path
import _int8_lora_ddp_worker as worker  # noqa: E402

LONG, SHORT = 30, 6  # two rows of each: above and below the worker's FLOOR
FULL = {"int8_layers": 6}
NONE = {"int8_layers": 0}
# The first two steps of two ranks read 8 rows; a resumed run starts at row 8.
CASES = [
    ("int8", dict(lengths = [LONG])),
    ("one_rank_short", dict(lengths = [SHORT, SHORT, LONG, LONG])),
    ("all_short", dict(lengths = [SHORT])),
    ("no_room", dict(lengths = [LONG], rank = {1: dict(no_room = "1 MiB free GPU memory")})),
    ("fails", dict(lengths = [LONG], rank = {1: dict(fail = True)})),
    ("other_card", dict(lengths = [LONG], rank = {1: dict(pending = False)})),
    ("saved", dict(lengths = [LONG] * 8 + [SHORT] * 24, save = True)),
    (
        "resumed",
        dict(lengths = [LONG] * 8 + [SHORT] * 24, dir = "saved", resume = "checkpoint-2", steps = 4),
    ),
    ("saved_16", dict(lengths = [SHORT] * 8 + [LONG] * 24, save = True)),
    (
        "resumed_16",
        dict(lengths = [SHORT] * 8 + [LONG] * 24, dir = "saved_16", resume = "checkpoint-2", steps = 4),
    ),
    ("again", dict(lengths = [LONG], again = True)),
    ("exact", dict(lengths = [LONG], rank = {1: dict(exact = "1.mlp.down_proj.base_layer")})),
]


def _run(world, cases, out_dir):
    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = free_port()
    procs = [
        ctx.Process(target = worker.run_rank, args = (rank, world, port, queue, cases, out_dir))
        for rank in range(world)
    ]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout = 600) for _ in procs)
    for p in procs:
        p.join(60)
    for out in results.values():
        assert "error" not in out, out["error"]
    return results


@pytest.fixture(scope = "module")
def ranks(tmp_path_factory):
    if sys.platform == "win32":
        pytest.skip("two gloo ranks over TCP localhost")
    return _run(2, CASES, str(tmp_path_factory.mktemp("ddp")))


@pytest.fixture(scope = "module")
def one(tmp_path_factory):
    cases = [("int8", dict(lengths = [LONG])), ("bf16", dict(lengths = [LONG], pending = False))]
    return _run(1, cases, str(tmp_path_factory.mktemp("one")))[0]


@pytest.mark.parametrize("case, record", [
    ("int8", FULL),
    ("one_rank_short", FULL),
    ("all_short", NONE),
    ("no_room", NONE),
    ("fails", NONE),
    ("other_card", None),
    ("saved", FULL),
    ("resumed", FULL),
    ("saved_16", NONE),
    ("resumed_16", NONE),
    ("again", FULL),
])  # fmt: skip
def test_every_rank_trains_on_the_same_base(ranks, case, record):
    for rank in (0, 1):
        out = ranks[rank][case]
        assert out["wrapper"] == "DistributedDataParallel"
        assert out["int8_layers"] == (record or NONE)["int8_layers"]
        assert out["record"] == record
        assert out["graph_votes"], "block CUDA graphs no longer know that DDP owns the blocks"
        assert out["weights"] == ranks[0][case]["weights"]


def _far(a, b):
    import torch

    flat = lambda tree: torch.cat([torch.tensor(tree[k]).flatten() for k in sorted(tree)])
    x, y = flat(a), flat(b)
    return float((x - y).norm() / y.norm())


def test_a_layer_one_rank_keeps_out_of_int8_stays_out_on_all(ranks):
    for rank in (0, 1):
        out = ranks[rank]["exact"]
        assert (out["mode"], out["int8_layers"]) == ("int8", 5)
        assert out["weights"] == ranks[0]["exact"]["weights"]


def test_int8_under_ddp_matches_int8_in_one_process(ranks, one):
    ddp = ranks[0]["int8"]
    assert ddp["losses"] == pytest.approx(one["int8"]["losses"], rel = 1e-5)
    assert _far(ddp["grads"], one["int8"]["grads"]) < 1e-4
    # The int8 base is told apart from the 16-bit one.
    assert _far(ddp["grads"], one["bf16"]["grads"]) > 1e-3
    assert _far(ranks[0]["no_room"]["grads"], one["bf16"]["grads"]) < 1e-4


@pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost")
@pytest.mark.parametrize("no_room_on", [None, 1])
def test_context_parallel_trains_on_int8_like_one_process(no_room_on):
    """2 rows of 16 tokens cut in two: 16 tokens per GPU reach the floor, and one GPU without room keeps both out."""
    from test_parallel_cp_compose_gloo import _spawn

    env = dict(UNSLOTH_INT8_LORA_MIN_HIDDEN = "0", UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS = "16")
    run = lambda world, **kwargs: _spawn(
        "train", world, env, bs = 2, arch = "llama_wide", dtype = "bfloat16", fp32 = True, **kwargs
    )
    (one,) = run(1, int8 = {} if no_room_on is None else None)
    assert "error" not in one, (one.get("error"), one.get("trace"))
    for rank, res in enumerate(run(2, cp = 2, int8 = dict(no_room_on = no_room_on))):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["cp_backend"] == "ulysses" and res["ulysses_calls"] > 0
        layers = one["int8"]["layers"] if no_room_on is None else 0
        assert layers or no_room_on is not None
        assert res["int8"]["layers"] == layers and bool(res["int8"]["forwards"]) == bool(layers)
        assert res["int8"]["record"] == {"int8_layers": layers}
        assert res["losses"][0] == pytest.approx(one["losses"][0], rel = 1e-5), rank
        # Rounding of bfloat16 attention on half a row, as in tests/test_cp_low_precision_gloo.py.
        far = _far(*({k: v.tolist() for k, v in side["grads"].items()} for side in (res, one)))
        assert far < 5e-2, (rank, far)


LAYERS = 10


@pytest.fixture
def packed(monkeypatch):
    """A 4-bit model of 10 layers, two Linear each, that fits whole on this rank; `other` is what rank 1 votes."""
    import torch

    from tests.test_int8_lora_nf4_auto import _Lora, _nf4_linear
    from unsloth.kernels import int8_lora
    from unsloth.models import float8_training as f8t
    from unsloth.models import int8_lora_ddp

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(
        [torch.nn.Sequential(_Lora(_nf4_linear()), _Lora(_nf4_linear())) for _ in range(LAYERS)]
    )
    model.config = types.SimpleNamespace(hidden_size = 4096, model_type = "llama")
    model.peft_config = {"default": object()}
    model.get_base_model = lambda: model
    model._unsloth_int8_lora_auto = True
    model._unsloth_int8_lora_nf4 = f8t.INT8_LORA_NF4_PENDING
    model._unsloth_int8_lora_ddp = int8_lora_ddp.INT8_LORA_DDP_PENDING
    run = types.SimpleNamespace(model = model, other = [2 * LAYERS], part = None)
    monkeypatch.delenv("UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS", raising = False)
    monkeypatch.setattr(int8_lora, "nf4_eligible_base", lambda module: None)
    monkeypatch.setattr(f8t, "note_longest_int8_batch", lambda trainer: None)
    monkeypatch.setattr(f8t, "_multiprocessor_count", lambda device: 40)
    monkeypatch.setattr(f8t, "_int8_lora_auto_no_room", lambda *a, **k: None)
    monkeypatch.setattr(
        f8t, "_plan_int8_lora_nf4", lambda model, bases, inputs: (bases, 1 << 30, None)
    )
    monkeypatch.setattr(f8t, "_longest_int8_reserve", lambda model, inputs: 2 << 30)
    monkeypatch.setattr(int8_lora_ddp, "_highest", lambda ddp, values: values)

    def lowest(ddp, values):
        return [min(values[0], run.other[0])] if len(values) == 1 else values

    def enable(model, recipe = None):
        run.part = model.__dict__.get("_unsloth_int8_lora_nf4_part")
        return ["x"] * (2 * LAYERS if run.part is None else len(run.part))

    monkeypatch.setattr(int8_lora_ddp, "_lowest", lowest)
    monkeypatch.setattr(f8t, "enable_fp8_lora", enable)
    run.trainer = types.SimpleNamespace(
        model = model, state = types.SimpleNamespace(stateful_callbacks = {})
    )
    run.ddp = types.SimpleNamespace(
        module = model, parameters_to_ignore = {n for n, _ in model.named_parameters()}
    )
    run.settle = lambda: int8_lora_ddp.settle(
        run.trainer, run.ddp, {"input_ids": torch.zeros(2, 1024, dtype = torch.long)}
    )
    return run


def test_4bit_layers_follow_the_rank_with_the_least_room(packed):
    packed.other = [8]
    assert packed.settle() == "int8"
    first = [lora.base_layer for layer in packed.model.layers for lora in layer][:8]
    assert packed.part == {id(base) for base in first}
    assert packed.trainer.state.stateful_callbacks == {"UnslothInt8LoRABase": {"int8_layers": 8}}
    assert packed.model._unsloth_int8_lora_nf4_reserve == 2 << 30


def test_4bit_layers_kept_out_of_int8_do_not_count(packed, monkeypatch):
    from unsloth.models import float8_training as f8t

    kept = packed.model.layers[0][1].base_layer
    monkeypatch.setattr(f8t, "int8_exact_linears", lambda model: frozenset({id(kept)}))
    packed.other = [2 * LAYERS - 1]
    assert packed.settle() == "int8"
    assert packed.part is None, "19 of 19 layers are all of them"
    assert packed.trainer.state.stateful_callbacks == {"UnslothInt8LoRABase": {"int8_layers": 19}}


def test_4bit_resume_keeps_the_recorded_layers(packed):
    packed.trainer.state.stateful_callbacks["UnslothInt8LoRABase"] = {"int8_layers": 6}
    assert packed.settle() == "int8"
    assert len(packed.part) == 6


@pytest.mark.parametrize("theirs, base", [((0, 512), "int8"), ((0, 4096), "off"), ((1, 0), "off")])
def test_mixed_cards_follow_the_strictest_one(packed, monkeypatch, theirs, base):
    """2,048 tokens here. The other card: (int8 not possible, tokens int8 needs to win on it)."""
    from unsloth.models import int8_lora_ddp

    def highest(ddp, values):
        return [max(values[0], theirs[0]), *values[1:4], max(values[4], theirs[1]), *values[5:]]

    monkeypatch.setattr(int8_lora_ddp, "_highest", highest)
    assert packed.settle() == base


def test_4bit_stays_everywhere_when_one_rank_has_no_room(packed):
    packed.other = [0]
    assert packed.settle() == "off"
    assert packed.part is None and packed.model._unsloth_int8_lora_nf4 == "4bit"


def test_a_backend_other_than_ddp_keeps_the_loaded_base(packed):
    import torch

    from unsloth.models import float8_training as f8t
    from unsloth.models import int8_lora_ddp

    assert int8_lora_ddp.ddp_module(packed.model) is None
    inputs = {"input_ids": torch.zeros(2, 1024, dtype = torch.long)}
    assert f8t.settle_int8_lora_auto(packed.model, inputs) == "off"
    assert f8t.settle_int8_lora_auto(packed.model, inputs) is None


@pytest.mark.parametrize("sharded", [True, False])
def test_context_parallel_counts_the_tokens_of_one_gpu(packed, monkeypatch, sharded):
    """2 rows of 1,024 tokens: SFT cuts them before the vote, DPO and GRPO after it, where a GPU trains half of them."""
    from unsloth.models import float8_training as f8t

    seen = []
    monkeypatch.setattr(
        f8t,
        "_plan_int8_lora_nf4",
        lambda model, bases, inputs: (
            seen.append(inputs["input_ids"].shape),
            (bases, 1 << 30, None),
        )[1],
    )

    def note(trainer):
        trainer.model._unsloth_int8_lora_longest = (4, 4097)

    monkeypatch.setattr(f8t, "note_longest_int8_batch", note)
    packed.trainer._context_parallel_manager = types.SimpleNamespace(
        size = 2, backend = "ulysses", in_training_step = sharded
    )
    assert packed.settle() == "int8"
    assert seen == [(2, 1024 if sharded else 512)]
    assert packed.model._unsloth_int8_lora_longest == (4, 2049)


@pytest.mark.parametrize("backend", ["ulysses", "ring"])
def test_ring_attention_keeps_the_loaded_base(monkeypatch, backend):
    from unsloth.models import int8_lora_ddp

    class Wrapped:
        process_group = None

    monkeypatch.setattr("torch.nn.parallel.DistributedDataParallel", Wrapped)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group = None: 2)
    ddp = Wrapped()
    trainer = types.SimpleNamespace(
        _context_parallel_manager = types.SimpleNamespace(backend = backend)
    )
    assert int8_lora_ddp.ddp_module(ddp, trainer) is (ddp if backend == "ulysses" else None)


def test_frozen_weights_that_ddp_reads_stay_as_loaded(packed):
    packed.ddp.parameters_to_ignore = set()
    assert packed.settle() == "off"
