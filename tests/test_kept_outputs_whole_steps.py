# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import collections
import inspect
import os
import sys
import types

import pytest
import torch

transformers = pytest.importorskip("transformers")
KO = pytest.importorskip("unsloth_zoo.kept_outputs")
pytest.importorskip("unsloth_zoo.block_swap_layer_major")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_layer_major_ga import _collate, _Data, _model, _Swap

from unsloth.models import _decode_promote, _layer_major_ga, _utils

GA = 4


@pytest.fixture(autouse = True)
def _one_copy_of_each_module(monkeypatch):
    """Other test files may reimport unsloth, so pin the copies patched here."""
    for module in (_utils, _decode_promote, _layer_major_ga, KO):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(_utils._dequant_cache, "_KEPT", KO)


@pytest.fixture
def run(tmp_path, monkeypatch):
    before = dict(vars(transformers.Trainer))
    for name in ("training_step", "get_batch_samples", "train"):
        plain = inspect.unwrap(getattr(transformers.Trainer, name))
        if plain.__name__ == "_unsloth_get_batch_samples":  # else the patch takes Trainer as done
            plain = inspect.getclosurevars(plain).nonlocals["original"]
        monkeypatch.setattr(transformers.Trainer, name, plain)
    monkeypatch.setattr(
        transformers.Trainer, "_unsloth_host_promotion_wrapped", False, raising = False
    )
    _utils.patch_gradient_accumulation_fix(transformers.Trainer)
    swap = _Swap()
    swap.blocks = [object()]
    monkeypatch.setattr(_decode_promote, "_live_swap", lambda model: swap)
    monkeypatch.setattr(_layer_major_ga, "_usable_cuda_bytes", lambda device: 1 << 40)
    monkeypatch.setattr(KO, "measured_platform", lambda: True)
    monkeypatch.setattr(KO, "LINEARS", [True])
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_SWAP", [lambda: None])
    fresh = {"windows": False, "others": []}
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_KIND", fresh, raising = False)

    def train(mode, steps):
        monkeypatch.setenv("UNSLOTH_OFFLOAD_LAYER_MAJOR", mode)
        calls, windows, step, begin, window = (
            [],
            [],
            [0],
            KO.step_begin,
            _layer_major_ga.run_layer_major,
        )

        def step_begin(tokens = None, **kwargs):
            calls.append((step[0], tokens))
            begin(tokens, **kwargs)

        def run_layer_major(layers, fns, **kwargs):
            out = window(layers, fns, **kwargs)
            if out[0] is not None:
                windows.append(step[0])
                assert _utils._dequant_cache.KEEPING == [
                    True
                ]  # the window's own backward still reads
            return out

        monkeypatch.setattr(KO, "step_begin", step_begin)
        monkeypatch.setattr(_layer_major_ga, "run_layer_major", run_layer_major)

        class Steps(transformers.TrainerCallback):
            def on_step_begin(self, args, state, control, **kwargs):
                step[0] = state.global_step + 1

        model = _model()
        model.get_base_model().model.layers._unsloth_block_swap = swap
        args = transformers.TrainingArguments(
            output_dir = str(tmp_path), per_device_train_batch_size = 2, gradient_accumulation_steps = GA,
            max_steps = steps, report_to = [], save_strategy = "no", use_cpu = True, disable_tqdm = True,
        )  # fmt: skip
        transformers.Trainer(
            model = model,
            args = args,
            train_dataset = _Data(),
            data_collator = _collate,
            callbacks = [Steps()],
        ).train()
        return {s: [t for n, t in calls if n == s] for s in range(1, steps + 1)}, windows

    yield train
    KO.reset_kept_outputs()
    monkeypatch.undo()
    for name, value in dict(vars(transformers.Trainer)).items():
        if name not in before:
            delattr(transformers.Trainer, name)
        elif value is not before[name]:
            setattr(transformers.Trainer, name, before[name])


def test_a_window_is_one_timed_step_with_all_its_tokens(run):
    calls, windows = run("1", 9)
    assert len(windows) >= 6
    assert all(len(calls[s]) == 1 for s in windows)
    assert _utils._KEPT_OUTPUTS_KIND["windows"]
    single, whole = calls[windows[0]][0], calls[windows[-1]][0]
    assert whole > (GA - 1) * single / 2


def test_micro_batches_without_windows_are_timed_one_by_one(run):
    calls, windows = run("0", 3)
    assert not windows and [len(c) for c in calls.values()] == [GA] * 3
    assert not _utils._KEPT_OUTPUTS_KIND["windows"]


@pytest.mark.parametrize("windows, want", [(False, GA), (True, 1)])
def test_the_trial_times_all_micro_batches_of_an_update_together(monkeypatch, windows, want):
    if not hasattr(KO, "MICRO_BATCHES"):
        pytest.skip("older unsloth_zoo")
    monkeypatch.setattr(KO, "MICRO_BATCHES", [7])
    swap = types.SimpleNamespace(blocks = [object()])
    monkeypatch.setattr(_decode_promote, "_live_swap", lambda model: swap)
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_SWAP", [lambda: swap])
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_KIND", {"windows": windows, "others": []})
    trainer = _trainer(windows, 1)
    trainer.model, trainer.args = None, types.SimpleNamespace(gradient_accumulation_steps = GA)
    _utils._kept_outputs_step(trainer, {"input_ids": torch.zeros(2, 8)})
    assert KO.MICRO_BATCHES == [want]
    KO.reset_kept_outputs()


def _trainer(window, step):
    out = types.SimpleNamespace(state = types.SimpleNamespace(global_step = step))
    if window:
        out._unsloth_layer_major_window = ([], [], 1)
    return out


def test_a_single_step_of_the_other_kind_is_left_out_and_the_trial_goes_on(monkeypatch):
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_SWAP", [lambda: object()])
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_KIND", {"windows": True, "others": []})
    KO.reset_kept_outputs()
    state = KO._STATE
    for _ in range(GA):
        state.last = (0.0, 8)
        _utils._kept_outputs_step_ran(_trainer(False, 5))
        assert state.last is None
    _utils._kept_outputs_step_ran(_trainer(True, 6))
    assert KO._STATE is state and _utils._KEPT_OUTPUTS_KIND == {"windows": True, "others": []}
    for step in (7, 8, 9):
        _utils._kept_outputs_step_ran(_trainer(False, step))
    assert KO._STATE is not state and not _utils._KEPT_OUTPUTS_KIND["windows"]


@pytest.mark.parametrize("ga", [4, 16])
@pytest.mark.parametrize("windows_first", [0, 2, 5])
def test_control_steps_do_not_use_up_the_trial(monkeypatch, ga, windows_first):
    monkeypatch.setattr(KO, "measured_platform", lambda: True)
    monkeypatch.setattr(KO, "_swap_used", lambda: 0)
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    swap = types.SimpleNamespace(blocks = [object()])
    monkeypatch.setattr(_decode_promote, "_live_swap", lambda model: swap)
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_SWAP", [lambda: swap])
    monkeypatch.setattr(_utils, "_KEPT_OUTPUTS_KIND", {"windows": True, "others": []})
    now = [0.0]
    begin = KO.step_begin
    monkeypatch.setattr(KO, "step_begin", lambda tokens: begin(tokens, clock = lambda: now[0]))
    KO.reset_kept_outputs()
    inputs = {"input_ids": torch.zeros(2, 8)}

    def call(step, window, seconds, nbytes):
        trainer = _trainer(False, step)
        trainer.model = None
        _utils._kept_outputs_step(trainer, inputs)
        state = KO._STATE
        state.sized_for, state.limit = max(state.sized_for, state.tokens), {"linear": nbytes}
        state.used = collections.Counter(linear = nbytes)
        now[0] += seconds
        _utils._kept_outputs_step_ran(_trainer(window, step))

    for step in range(windows_first):
        call(step, True, 1.0, 100 * ga)
    before = KO._STATE.steps, dict(KO._STATE.used), KO._STATE.limit
    for step in (100, 101):
        for _ in range(ga):
            call(step, False, 0.4, 100)
    assert (KO._STATE.steps, dict(KO._STATE.used), KO._STATE.limit) == before
    for step in range(200, 206):
        call(step, True, 1.0, 100 * ga)
    # seconds per token, or (seconds, tokens, ...) with a newer unsloth_zoo
    timed = [t[0] / t[1] if isinstance(t, tuple) else t for t in KO._STATE.plain_s]
    assert timed == pytest.approx([1.0 / 16] * 3)
    assert KO._STATE.phase in ("fill", "kept")
    KO.reset_kept_outputs()


def test_a_micro_batch_inside_a_window_begins_no_step(monkeypatch):
    assert not _utils._inside_layer_major_window(_trainer(False, 1))
    assert _utils._inside_layer_major_window(_trainer(True, 1))
    monkeypatch.setattr(_layer_major_ga._TLS, "passthrough", True, raising = False)
    assert _utils._inside_layer_major_window(_trainer(False, 1))
