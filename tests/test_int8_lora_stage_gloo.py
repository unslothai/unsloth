# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Automatic int8 LoRA base on two CPU gloo pipeline stages; int8 codes multiply in float32."""

import functools
import os
import sys

import pytest
from warm_script import WarmScripts  # tests/_shared, on sys.path via tests/conftest.py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pp_gloo_train as script  # noqa: E402

# One worker: its processes stay warm.
pytestmark = [
    pytest.mark.xdist_group("test_int8_lora_stage_gloo"),
    pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost"),
]

BEFORE_LOAD = """
from unsloth.kernels import fp8_lora, int8_lora
from unsloth.models import float8_training as f8t, int8_lora_stage
sys.path.insert(0, os.path.join(os.environ["TEST_REPO"], "tests"))
from _int8_lora_ddp_worker import _cpu_kernels
fp8_lora._OFFLOAD_CPU_WEIGHTS = True
_cpu_kernels(torch, int8_lora)
real_enable = f8t.enable_fp8_lora
f8t.enable_fp8_lora = lambda m, recipe = None: real_enable(m, recipe, allow_cpu = True)
rank = int(os.environ.get("RANK", "0"))
if cfg.get("four"):  # the kernels of a 4-bit base need a GPU: what each stage would convert
    int8_lora.nf4_eligible_base = lambda module: None
    f8t._int8_revert_reserve_bytes, f8t._nf4_int8_fits = lambda *a: 1, lambda *a: (True, None)
    def convert(m, recipe = None):
        on = f8t._model_attr(m, "_unsloth_int8_lora_nf4", str) == f8t.INT8_LORA_NF4_ON
        bases = f8t._nf4_int8_candidates(m) if on else []
        if on:
            print("CONVERTS", len(bases), recipe, flush = True)
        return bases
    f8t.enable_fp8_lora = convert
f8t.int8_lora_auto_reason = lambda m, stage = False, **k: (
    "1 MiB free GPU memory" if rank in cfg.get("no_room", ()) else None if stage else "decided below"
)
"""
AFTER_LOAD = """
if rank or int(os.environ.get("WORLD_SIZE", "1")) > 1:
    f8t.int8_lora_from_env(model)  # a GPU load ends with it
"""
AFTER_LORA = """
if cfg.get("int8") and int(os.environ.get("WORLD_SIZE", "1")) == 1:
    model._unsloth_fp8_lora_recipe = f8t.INT8_LORA_RECIPE
    f8t.enable_fp8_lora(model, f8t.INT8_LORA_RECIPE)
"""
ENV = dict(
    UNSLOTH_CPU_BF16 = "1",  # a CPU without native bf16 would load float32, which has no int8 base
    UNSLOTH_INT8_LORA_MIN_HIDDEN = "0",
    UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS = "1",
)
LAYERS, BASES = 8, 8 * 5  # k_proj and v_proj are too narrow for the int8 kernels


@pytest.fixture(scope = "module")
def warm(tmp_path_factory):
    scripts = WarmScripts(tmp_path_factory.mktemp("warm"), ("unsloth", "datasets"))
    yield scripts
    scripts.close()


@pytest.fixture
def model(tmp_path, monkeypatch, warm):
    pytest.importorskip("trl")
    run = script.RUN
    for mark, code in (
        ("\nmodel, tok = ", BEFORE_LOAD),
        ('\nif not cfg.get("full"):', AFTER_LOAD),
        ("\ngrads, times = ", AFTER_LORA),
    ):
        assert run.count(mark) == 1
        run = run.replace(mark, code + mark)
    monkeypatch.setattr(script, "RUN", run)
    monkeypatch.setattr(script, "train", functools.partial(script.train, start = warm.start))
    path = str(tmp_path / "model")
    script.checkpoint("llama", path, layers = LAYERS, hidden_size = 128, intermediate_size = 256)
    from safetensors.torch import load_file, save_file

    file = os.path.join(path, "model.safetensors")
    weights = load_file(file)
    # Huge activation: that output layer stays out of int8.
    weights["model.layers.2.mlp.down_proj.weight"] *= 3000
    save_file(weights, file, metadata = {"format": "pt"})
    return path


def _far(
    ranks,
    one,
    step = 0,
):
    got = script.merged(ranks, "grads", step)
    want = one["grads"][step]
    assert set(got) == set(want)
    error = sum(float((got[n] - t).double().square().sum()) for n, t in want.items())
    return (error / sum(float(t.double().square().sum()) for t in want.values())) ** 0.5


def _layers(ranks):
    return [res["low_bases"] for res in ranks]


@pytest.mark.parametrize("trainer", ["sft", "dpo"])
def test_two_stages_train_on_int8_as_one_process_does(model, trainer, tmp_path):
    kw = dict(trainer = trainer, dtype = "auto", args = dict(max_steps = 2), rows = 24)
    [one] = script.train(str(tmp_path), "one", model, env = ENV, int8 = True, **kw)
    [bf16] = script.train(str(tmp_path), "bf16", model, env = ENV, **kw)
    two = script.train(str(tmp_path), "two", model, "pp=2", 2, env = ENV, **kw)
    assert _layers([one, bf16]) == [BASES - 1, 0]
    assert sum(_layers(two)) == BASES - 1 and min(_layers(two)) > 0
    near, far = _far(two, one), _far(two, bf16)
    assert near < far / 2, (near, far)
    for res in two:
        assert res["loss"] == pytest.approx(one["loss"], abs = 2e-2)


def test_a_stage_without_room_keeps_its_base(model, tmp_path):
    two = script.train(
        str(tmp_path), "two", model, "pp=2", 2, env = ENV, trainer = "sft", dtype = "auto", no_room = [1]
    )
    assert _layers(two)[0] > 0 and _layers(two)[1] == 0


@pytest.mark.parametrize("env", [
    dict(UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS = "100000"),
])  # fmt: skip
def test_small_micro_batches_keep_the_base(model, env, tmp_path):
    kw = dict(trainer = "sft", dtype = "auto", args = dict(max_steps = 2))
    two = script.train(str(tmp_path), "two", model, "pp=2", 2, env = dict(ENV, **env), **kw)
    assert _layers(two) == [0, 0]
    assert (
        "every pipeline stage keeps the LoRA base as loaded" in (tmp_path / "two.0.log").read_text()
    )


def test_int8_by_name_converts_where_the_automatic_choice_would_not(model, tmp_path):
    env = dict(ENV, UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS = "100000")
    kw = dict(trainer = "sft", dtype = "auto", args = dict(max_steps = 2))
    auto = script.train(str(tmp_path), "auto", model, "pp=2", 2, env = ENV, **kw)
    named = script.train(
        str(tmp_path),
        "named",
        model,
        "pp=2",
        2,
        env = env,
        loaded = True,
        load = dict(float8_training = "int8_lora"),  # what load_in_8bit = "int8" becomes
        **kw,
    )
    assert _layers(named) == _layers(auto) and sum(_layers(named)) == BASES - 1
    for a, b in zip(named, auto):
        assert a["loss"] == b["loss"]
    assert _far(named, dict(grads = [script.merged(auto, "grads", 0)])) == 0.0


def test_a_resumed_run_keeps_the_decision(model, tmp_path):
    args = dict(save_strategy = "steps", save_steps = 1, max_steps = 1)
    kw = dict(trainer = "sft", dtype = "auto")
    first = script.train(str(tmp_path), "two", model, "pp=2", 2, env = ENV, args = args, **kw)
    checkpoint = str(tmp_path / "two_run" / "checkpoint-1")
    env = dict(ENV, UNSLOTH_INT8_LORA_AUTO_MIN_TOKENS = "100000")
    again = script.train(
        str(tmp_path),
        "again",
        model,
        "pp=2",
        2,
        env = env,
        args = dict(max_steps = 2),
        resume = checkpoint,
        **kw,
    )
    assert _layers(again) == _layers(first) and min(_layers(first)) > 0


def test_a_resumed_stage_that_had_no_room_keeps_its_base(model, tmp_path):
    kw = dict(trainer = "sft", dtype = "auto", env = ENV)
    args = dict(save_strategy = "steps", save_steps = 1, max_steps = 1)
    first = script.train(str(tmp_path), "two", model, "pp=2", 2, args = args, no_room = [1], **kw)
    checkpoint = str(tmp_path / "two_run" / "checkpoint-1")
    args = dict(max_steps = 2)
    again = script.train(
        str(tmp_path), "again", model, "pp=2", 2, args = args, resume = checkpoint, **kw
    )
    assert _layers(again) == _layers(first) and _layers(first)[0] > 0 == _layers(first)[1]


@pytest.mark.parametrize("trainer", ["sft", "dpo"])
def test_stages_convert_a_4bit_base(model, trainer, tmp_path):
    pytest.importorskip("bitsandbytes")
    script.train(
        str(tmp_path), "two", model, "pp=2", 2, env = ENV, trainer = trainer, dtype = "auto", four = True
    )
    logs = [(tmp_path / f"two.{rank}.log").read_text() for rank in (0, 1)]
    found = [log.split("CONVERTS ")[1].split()[0] for log in logs]
    # All targets but the first stage's huge-activation MLP output.
    assert found == [str(LAYERS // 2 * 7 - 1), str(LAYERS // 2 * 7)]


def test_a_second_trainer_keeps_and_records_the_int8_base(monkeypatch):
    from types import SimpleNamespace

    import torch

    from unsloth.models import int8_lora_ddp, int8_lora_stage as stages

    model = torch.nn.Module()
    model.__dict__[stages._PENDING] = True
    stage = SimpleNamespace(model = model, num_stages = 2, stage_index = 0, group = None)

    def gather(
        every,
        mine,
        group = None,
    ):
        every[:] = [mine, mine]

    converted = []
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(stages, "_refusal", lambda *a: (None, False, False))
    monkeypatch.setattr(stages, "_spike_layers", lambda *a: {})
    monkeypatch.setattr(stages, "_convert", lambda *a: converted.append(a[-1]) or [5, 3])
    for _ in range(2):
        trainer = SimpleNamespace(state = SimpleNamespace(stateful_callbacks = {}))
        stages.settle(trainer, stage, {})
        assert int8_lora_ddp._recorded_layers(trainer) == 10
        assert stages._recorded(trainer, stage) == [5, 3]
        assert trainer._unsloth_int8_lora_auto_settled
    assert converted == [None]
    # A resumed stage may choose no more layers than it had.
    model.__dict__.pop(stages._LAYERS)
    trainer.__dict__.pop(stages._SETTLED)
    stages.settle(trainer, stage, {})
    assert converted == [None, 3]


def test_a_stage_stays_on_its_gpu_when_weights_wait_in_host_ram():
    from types import SimpleNamespace

    import torch

    from unsloth.models.pp_native import PipelineParallel

    where = lambda *names: SimpleNamespace(
        module = SimpleNamespace(
            parameters = lambda: iter([SimpleNamespace(device = torch.device(n)) for n in names])
        )
    )
    device = PipelineParallel.device.fget
    assert device(where("meta", "cpu", "cuda:1")) == torch.device("cuda:1")
    assert device(where("meta", "cpu")) == device(where()) == torch.device("cpu")
