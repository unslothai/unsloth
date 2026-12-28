# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import types

import pytest
import torch

import unsloth  # noqa: F401
from unsloth import _windows_card_limit as wcl
from unsloth.models import _utils, gguf_packed
from unsloth.models import loader_utils as lu

GIB = 1 << 30


@pytest.mark.parametrize("case", ["windows", "linux", "shared", "rocm", "rocm wheel", "off"])
def test_where_a_margin_applies(monkeypatch, case):
    monkeypatch.setattr(wcl, "_spills", lambda: case != "linux")
    monkeypatch.setattr(wcl, "_charged_to_windows", lambda device: case == "shared")
    monkeypatch.setattr(torch.version, "hip", "7.2" if case == "rocm" else None, raising = False)
    if case == "rocm wheel":
        monkeypatch.setattr(torch.version, "__version__", "2.9.0+rocm7.1")
    if case == "off":
        monkeypatch.setenv("UNSLOTH_WINDOWS_CARD_LIMIT", "0")
    assert (wcl.plan_margin() > 0) is (case == "windows")


@pytest.mark.skipif(
    _utils.decoded_layer_bytes is None, reason = "needs an unsloth_zoo that prices the decoded layer"
)
def test_the_packed_layer_that_trains_on_int8_keeps_nothing(monkeypatch):
    layer = torch.nn.ModuleList(torch.nn.Linear(8, 4, bias = False) for _ in range(3))
    layer[0]._unsloth_gguf_packed_linear = layer[1]._unsloth_gguf_packed_linear = True
    layer[1]._unsloth_gguf_int8_ok = True
    monkeypatch.setattr(_utils, "find_decoder_layers", lambda model: [layer])
    assert _utils._kept_decoded_bytes(None) == 2 * 8 * 4


@pytest.mark.parametrize("zoo_takes_margin", [True, False])
def test_the_load_hands_the_margin_to_the_planner(monkeypatch, zoo_takes_margin):
    # Another test may have reloaded the module: patch the one the loader imports.
    planner = importlib.import_module("unsloth_zoo.device_map_planner")

    got = []
    plan = types.SimpleNamespace(
        layers = 0, offload_embedding = True, device_plan = None, notes = [], describe = lambda: "x"
    )

    def newer(
        name,
        *,
        max_memory,
        seq_len,
        margin_bytes = 0,
    ):
        got.append(margin_bytes)
        return plan

    def older(name, *, max_memory, seq_len):
        got.append(None)
        return plan

    monkeypatch.setattr(planner, "plan_block_swap", newer if zoo_takes_margin else older)
    monkeypatch.setattr(lu, "DEVICE_TYPE_TORCH", "cuda", raising = False)
    monkeypatch.setattr(lu, "is_distributed", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(_utils, "usable_cuda_bytes", lambda device: 15 * GIB)
    monkeypatch.setattr(wcl, "_watched", lambda device: True)
    assert lu.resolve_auto_block_swap("sequential", "some/model", max_seq_length = 2048)[2]
    assert got == [wcl._PLAN_MARGIN if zoo_takes_margin else None]
    assert gguf_packed.GgufPackedPlannerSizes.keeps_decoded_layer


def test_a_card_or_ram_too_small_for_the_margin_still_gets_a_plan():
    class DeviceMapInfeasible(Exception):
        pass

    calls = []

    def plan(
        name,
        *,
        prefetch_depth = 2,
        margin_bytes = 0,
    ):
        calls.append((margin_bytes, prefetch_depth))
        if margin_bytes or name == "never":
            raise DeviceMapInfeasible(margin_bytes)
        return "plan"

    assert lu._plan_with_fewest_slots(plan, "model", margin_bytes = 5) == ("plan", None)
    assert calls == [(5, 2), (5, 1), (0, 2)]
    with pytest.raises(DeviceMapInfeasible):
        lu._plan_with_fewest_slots(plan, "never", margin_bytes = 5)


def test_preference_rows_count_the_decoded_layer(monkeypatch):
    from unsloth_zoo import block_swap

    from unsloth.models import varlen_pack

    monkeypatch.setattr(
        block_swap,
        "training_step_bytes",
        lambda config, tokens, device = None, decoded_bytes = 0: 2 * GIB + decoded_bytes,
    )
    monkeypatch.setattr(_utils, "usable_cuda_bytes", lambda device: 2.5 * GIB)
    model = types.SimpleNamespace(config = None)
    for decoded, fits in ((0, True), (GIB, False)):
        monkeypatch.setattr(_utils, "_kept_decoded_bytes", lambda model: decoded)
        assert varlen_pack.together_fits(model, 100, "cuda:0") is fits


def test_a_plan_leaves_room_on_windows_only(monkeypatch):
    calls = []

    def estimate(
        config,
        seq_len,
        batch_size = 1,
        extra_bytes = 0,
        known_batch = False,
    ):
        calls.append(known_batch)
        return (3 if known_batch else 5) * GIB

    monkeypatch.setattr(_utils, "estimate_training_reserve_bytes", estimate)
    monkeypatch.setattr(_utils, "training_step_bytes", estimate)
    monkeypatch.setattr(_utils, "find_decoder_layers", lambda model: [])
    model = types.SimpleNamespace(config = None, max_seq_length = 2048)
    reserve = lambda: _utils._training_reserve_bytes(model, trainable = False)[0]
    monkeypatch.setattr(wcl, "_watched", lambda device: False)
    assert reserve() == 5 * GIB and calls == [False]
    monkeypatch.setattr(wcl, "_watched", lambda device: True)
    assert reserve() == 5 * GIB
    monkeypatch.setattr(wcl, "_PLAN_MARGIN", 3 * GIB)
    assert reserve() == 6 * GIB


# GiB, 12B GGUF on an RTX 5090 with 30.26 GiB free before loading: highest allocated and reserved after loading, step 1, step 2
# and later. Seconds per step: 0.81, 0.87, 1.16, 2.1 and 4.4.
_RUNS = {
    "roomy": [(18.37, 18.6), (23.1, 23.8), (24.6, 25.2), (24.6, 25.2)],
    "fits": [(28.47, 28.7), (29.45, 30.1), (29.47, 30.16), (29.47, 30.16)],
    "close": [(28.77, 29.0), (29.75, 30.4), (29.77, 30.46), (29.77, 30.46)],
    "too large": [(29.07, 29.3), (30.05, 30.7), (30.07, 30.76), (30.07, 30.76)],
    "too large later": [(29.07, 29.3), (29.5, 30.1), (29.5, 30.1), (30.37, 31.06)],
}


def _messages(
    monkeypatch,
    caplog,
    run,
    *,
    windows = True,
    now = None,
    micro = 0,
):
    """now: free and reserved GiB while training; by default the card is full and the cache as large as its peak."""
    state = dict(free = 20.26, reserved = 10, peaks = (0, 0), card = 0)
    monkeypatch.setattr(wcl, "_OTHERS", {})
    monkeypatch.setattr(wcl, "_spills", lambda: windows)
    monkeypatch.setattr(wcl, "_charged_to_windows", lambda device: False)
    for name, value in dict(
        is_available = lambda: True,
        current_device = lambda: state["card"],
        mem_get_info = lambda card: (int(state["free"] * GIB), int(31.82 * GIB)),
        memory_reserved = lambda card: int(state["reserved"] * GIB),
        max_memory_allocated = lambda card: int(state["peaks"][0] * GIB),
        max_memory_reserved = lambda card: int(state["peaks"][1] * GIB),
        get_device_properties = lambda card: types.SimpleNamespace(total_memory = int(31.82 * GIB)),
    ).items():
        monkeypatch.setattr(torch.cuda, name, value)
    _utils._unsloth_load_begins()
    with caplog.at_level("WARNING", logger = "unsloth"):
        trainer = types.SimpleNamespace()
        for call, state["peaks"] in enumerate(
            [*run, *run[-1:] * (8 - len(run)), (99, 99), (99, 99)]
        ):
            if micro:
                trainer.state = types.SimpleNamespace(global_step = call // micro)
            state["free"], state["reserved"] = now or (0, state["peaks"][1])
            wcl.warn_if_too_large(trainer)
    return [r.getMessage() for r in caplog.records if "of GPU memory" in r.getMessage()]


@pytest.mark.parametrize("run", [*_RUNS, "too large on linux", "loading only"])
def test_one_message_when_training_needs_more_than_the_card(monkeypatch, caplog, run):
    peaks = [(32.1, 32.4)] * 4 if run == "loading only" else _RUNS[run.removesuffix(" on linux")]
    said = _messages(monkeypatch, caplog, peaks, windows = "linux" not in run)
    assert len(said) == (run in ("too large", "too large later"))
    assert not said or "30.26 GiB of this card" in said[0]


@pytest.mark.parametrize(
    "case, run, now, count",
    [
        ("another program closed", _RUNS["too large"], (3, 30.76), 0),
        ("vLLM sleeps", _RUNS["too large"], (12, 30.76), 0),
        ("the cache was emptied after a step", _RUNS["too large"], (5, 25.26), 1),
        ("an earlier training reserved more", [(28, 33), (28.5, 33), (29, 33)], (0, 30), 0),
        (
            "an earlier training allocated more",
            [(30.1, 30.3), (30.1, 31), (30.1, 31.2)],
            (0, 31.2),
            0,
        ),
    ],
)
def test_only_a_training_that_does_not_fit_is_named(monkeypatch, caplog, case, run, now, count):
    assert len(_messages(monkeypatch, caplog, run, now = now)) == count


def test_micro_batches_do_not_use_up_the_eight_steps(monkeypatch, caplog):
    # The optimizer's memory comes after the first eight micro-batches.
    run = [(28, 28.3)] + [(29, 29.5)] * 7 + [(30.4, 30.8)] * 9
    assert len(_messages(monkeypatch, caplog, run, micro = 8)) == 1


def test_a_load_past_the_card_leaves_no_negative_reading(monkeypatch):
    monkeypatch.setattr(wcl, "_OTHERS", {})
    monkeypatch.setattr(wcl, "_watched", lambda device: True)
    monkeypatch.setattr(wcl, "_spills", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda card: (0, 32 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda card: 33 * GIB)
    wcl.before_load()
    assert wcl._OTHERS == {1: 0}
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    trainer = types.SimpleNamespace()
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda card: pytest.fail("other card"))
    wcl.warn_if_too_large(trainer)


def test_the_training_step_asks(monkeypatch):
    asked = []
    monkeypatch.setattr(_utils, "warn_if_too_large", asked.append)
    trainer = types.SimpleNamespace(model = None, args = None, state = None)
    _utils._retry_step_on_oom(lambda self: "loss")(trainer)
    assert asked == [trainer]
