# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Batched LoRA runs build their own optimizer and never call get_peft_model, so Core's trainer re-plan for the
real optimizer (and the adapters) does not run: the load-time Auto offload plan must already be sized for every
member's adapter under the batch's optimizer."""

from __future__ import annotations

import inspect
import math

import pytest

from core.training import multi_lora_trainer as mlt

from ._stub_unsloth import stubbed_unsloth


def _config(optim = None, members = ()):
    config = {"batch_size": 2, "lora_r": 16}
    if optim is not None:
        config["optim"] = optim
    if members:
        config["batch_members"] = [
            {"run_id": f"r{i}", "config": {"batch_size": b, "lora_r": r}}
            for i, (b, r) in enumerate(members)
        ]
    return config


def test_one_member_adamw_8bit_keeps_the_single_job_shape():
    # What Core's own planner assumes: one rank-16 adapter under adamw_8bit.
    assert mlt._batched_offload_plan_shape(_config(members = [(2, 16)])) == {
        "batch_size": 2,
        "lora_rank": 16,
    }
    assert mlt._batched_offload_plan_shape(_config()) == {"batch_size": 2, "lora_rank": 16}


@pytest.mark.parametrize("optim", ["adamw_8bit", "adamw_bnb_8bit"])
def test_eight_bit_sums_the_members(optim):
    shape = mlt._batched_offload_plan_shape(_config(optim, [(2, 16), (4, 32), (1, 8)]))
    assert shape == {"batch_size": 4, "lora_rank": 56}


@pytest.mark.parametrize(
    "optim, state, per_group",
    [
        ("adamw_torch", 8, 4),
        ("adamw_torch_fused", 8, 4),
        ("muon", 8, 0),
        ("adamw_4bit_unsloth", 1, 0),
    ],
)
def test_other_optimizers_scale_the_rank_by_their_state(optim, state, per_group):
    shape = mlt._batched_offload_plan_shape(_config(optim, [(2, 16), (2, 32)]))
    assert shape["batch_size"] == 2
    assert shape["lora_rank"] == math.ceil((48 * (8 + state) + 32 * per_group) / (10 + 1 / 32))


def test_one_torch_adamw_member_matches_cores_single_run_price():
    # Core charges a single run's torch AdamW 12 bytes of state per param (moments + foreach temporary).
    shape = mlt._batched_offload_plan_shape(_config("adamw_torch", [(2, 16)]))
    assert shape["lora_rank"] == math.ceil(16 * (8 + 12) / (10 + 1 / 32))


def test_torch_adamw_charges_the_foreach_temporary_once_per_group():
    one_temp = mlt._batched_offload_plan_shape(_config("adamw_torch", [(2, 64)] * 3))["lora_rank"]
    assert one_temp == math.ceil((192 * 16 + 64 * 4) / (10 + 1 / 32))
    assert one_temp < math.ceil(192 * 20 / (10 + 1 / 32))


def test_every_optimizer_create_optimizer_builds_is_priced():
    source = inspect.getsource(mlt)
    for optim in mlt._BATCH_OPTIM_STATE_BYTES:
        assert (
            f'"{optim}"'
            in source.split("def create_optimizer", 1)[1].split("return self.optimizer", 1)[0]
        )


def test_load_base_keeps_the_single_job_shape_until_a_retry():
    source = inspect.getsource(mlt._load_base)
    assert "_batched_offload_plan_shape(config)" in source
    assert 'if config.get("_batched_offload_plan")' in source
    assert "else worker._offload_plan_shape(config)" in source


class _OOM(RuntimeError):
    pass


def _oom():
    return _OOM("CUDA out of memory. Tried to allocate 2.00 GiB")


def _batch_config(**extra):
    config = _config("adamw_torch", [(2, 64)] * 3)
    config.update({"batch_size": 2, "lora_r": 64, "offload_layers": "auto"}, **extra)
    return config


def _members(config):
    return [
        mlt._Member(slot = -1, run_id = m["run_id"], config = m["config"])
        for m in config["batch_members"]
    ]


def _session():
    import types as _types
    return {
        "trainer": _types.SimpleNamespace(should_stop = False, model = object(), tokenizer = object())
    }


def test_retry_only_for_a_first_step_oom_under_auto():
    config = _batch_config()
    members = _members(config)
    assert mlt._retries_with_batched_offload_plan(_oom(), config, members, _session())
    assert not mlt._retries_with_batched_offload_plan(
        ValueError("bad"), config, members, _session()
    )
    assert not mlt._retries_with_batched_offload_plan(
        _oom(), _batch_config(offload_layers = 0), members, _session()
    )
    assert not mlt._retries_with_batched_offload_plan(
        _oom(), _batch_config(offload_layers = 8), members, _session()
    )
    assert not mlt._retries_with_batched_offload_plan(_oom(), config, members, {})
    stopping = _session()
    stopping["trainer"].should_stop = True
    assert not mlt._retries_with_batched_offload_plan(_oom(), config, members, stopping)
    members[1].step = 1
    assert not mlt._retries_with_batched_offload_plan(_oom(), config, members, _session())


def test_no_retry_when_the_batched_shape_is_the_single_job_shape():
    config = _config("adamw_8bit", [(2, 16)])
    config.update({"offload_layers": "auto"})
    assert not mlt._retries_with_batched_offload_plan(_oom(), config, _members(config), _session())


class _Events:
    def __init__(self):
        self.items = []

    def put(self, event):
        self.items.append(event)


def test_first_step_oom_reloads_once_with_the_batched_plan(monkeypatch):
    config = _batch_config()
    calls = []

    def fake_run(event_queue, stop_queue, attempt_config, members, session):
        calls.append((attempt_config.get("_batched_offload_plan"), [m.output_dir for m in members]))
        session.setdefault(
            "trainer", __import__("types").SimpleNamespace(should_stop = False, model = 1, tokenizer = 1)
        )
        session.setdefault("inbox", None)
        if len(calls) == 1:
            for i, m in enumerate(members):
                m.output_dir = f"/out/{i}"
            raise _oom()

    monkeypatch.setattr(mlt, "_run", fake_run)
    monkeypatch.setattr(
        "core.training.worker._send_status", lambda q, m: q.put({"type": "status", "message": m})
    )
    events = _Events()
    mlt.run_multi_lora_training(events, None, config)
    assert calls == [(None, ["", "", ""]), (True, ["/out/0", "/out/1", "/out/2"])]
    warnings = [e for e in events.items if e["type"] == "warning"]
    assert len(warnings) == 1 and "ran out of GPU memory" in warnings[0]["message"]
    assert not [e for e in events.items if e["type"] == "error"]


def test_a_second_oom_reports_the_error_without_another_retry(monkeypatch):
    config = _batch_config()
    calls = []

    def fake_run(event_queue, stop_queue, attempt_config, members, session):
        calls.append(attempt_config.get("_batched_offload_plan"))
        session.setdefault(
            "trainer", __import__("types").SimpleNamespace(should_stop = False, model = 1, tokenizer = 1)
        )
        session.setdefault("inbox", None)
        raise _oom()

    monkeypatch.setattr(mlt, "_run", fake_run)
    monkeypatch.setattr("core.training.worker._send_status", lambda q, m: None)
    events = _Events()
    mlt.run_multi_lora_training(events, None, config)
    assert calls == [None, True]
    errors = [e for e in events.items if e["type"] == "error"]
    assert len(errors) == 4 and "ran out of VRAM" in errors[-1]["error"]


def test_a_non_oom_failure_is_reported_once_as_before(monkeypatch):
    config = _batch_config()
    calls = []

    def fake_run(event_queue, stop_queue, attempt_config, members, session):
        calls.append(1)
        raise ValueError("dataset broke")

    monkeypatch.setattr(mlt, "_run", fake_run)
    events = _Events()
    mlt.run_multi_lora_training(events, None, config)
    assert calls == [1]
    assert [e["error"] for e in events.items if e["type"] == "error"][-1] == "dataset broke"


@pytest.mark.parametrize("optim", ["adamw_8bit", "adamw_4bit_unsloth", "muon", "adamw_torch"])
@pytest.mark.parametrize(
    "members", [[(2, 16)], [(1, 4), (2, 8)], [(4, 64), (1, 8)], [(1, 8), (8, 4), (2, 32)]]
)
def test_never_below_the_single_job_shape(optim, members):
    config = _config(optim, members)
    config["batch_size"], config["lora_r"] = 8, 64
    shape = mlt._batched_offload_plan_shape(config)
    assert shape["batch_size"] >= 8 and shape["lora_rank"] >= 64


def test_unset_and_bad_values_fall_back_to_defaults():
    config = {
        "optim": None,
        "batch_size": 0,
        "lora_r": None,
        "batch_members": [{"run_id": "a", "config": {"batch_size": 0, "lora_r": None}}],
    }
    assert mlt._batched_offload_plan_shape(config) == {"batch_size": 1, "lora_rank": 16}


def test_a_member_whose_dataset_failed_is_not_reloaded_on_the_retry(monkeypatch):
    import sys
    import types

    with stubbed_unsloth():
        import core.training.trainer  # noqa: F401 - run_multi_lora_training imports it

    config = _batch_config(model_name = "m")
    formatted = []

    def format_dataset(trainer, cfg, hf_token, *a):
        run_id = next(m["run_id"] for m in config["batch_members"] if m["config"] is cfg)
        formatted.append(run_id)
        if run_id == "r1":
            raise ValueError("bad dataset")
        return {"dataset": [], "final_format": ""}

    def load_base(trainer, cfg, hf_token, event_queue):
        raise _oom()

    trainer = types.SimpleNamespace(should_stop = False, model = None, tokenizer = None)
    monkeypatch.setitem(
        sys.modules, "unsloth.kernels.multi_lora", types.SimpleNamespace(inject_multi_lora = None)
    )
    monkeypatch.setattr("core.import_guards.ensure_real_packages", lambda *a: None)
    monkeypatch.setattr("core.training.worker._send_status", lambda q, m: None)
    monkeypatch.setattr("core.training.worker._worker_hf_token", lambda cfg: None)
    monkeypatch.setattr(mlt, "_new_trainer", lambda: trainer)
    monkeypatch.setattr(mlt, "_start_stop_reader", lambda *a: None)
    monkeypatch.setattr(mlt, "_detect_model", lambda *a: None)
    monkeypatch.setattr(mlt, "_member_row_bound", lambda *a: None)
    monkeypatch.setattr(mlt, "_format_dataset", format_dataset)
    monkeypatch.setattr(mlt, "_load_base", load_base)
    events = _Events()
    mlt.run_multi_lora_training(events, None, config)
    assert formatted == ["r0", "r1", "r2", "r0", "r2"]
    r1_errors = [e for e in events.items if e["type"] == "error" and e.get("member_run_id") == "r1"]
    assert len(r1_errors) == 1 and r1_errors[0]["error"] == "bad dataset"
