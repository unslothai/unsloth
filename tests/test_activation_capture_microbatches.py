# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A captured step covers every gradient-accumulation microbatch, and a checkpoint recompute is not counted twice."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

_SRC = Path(__file__).resolve().parents[1] / "unsloth" / "activation_capture.py"
_spec = importlib.util.spec_from_file_location("activation_capture_under_test", _SRC)
ac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ac)

H = 4


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(H, H, bias = False)
        torch.nn.init.eye_(self.proj.weight)

    def forward(self, x):
        return (self.proj(x),)


class _Model(torch.nn.Module):
    def __init__(self, checkpointed):
        super().__init__()
        self.config = SimpleNamespace(hidden_size = H, intermediate_size = H, _name_or_path = "tiny")
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_Layer(), _Layer()])
        self.checkpointed = checkpointed

    def forward(self, x):
        for layer in self.model.layers:
            if self.checkpointed:
                x = checkpoint(lambda t, m = layer: m(t)[0], x, use_reentrant = True)
            else:
                x = layer(x)[0]
        return x


def _capture(tmp_path, checkpointed):
    model = _Model(checkpointed)
    cfg = ac.ActivationCaptureConfig(
        output_dir = str(tmp_path), capture_interval = 1, capture_lora_norms = False
    )
    cap = ac.ActivationCapture(model, cfg)
    cap.attach()
    return model, cap


@pytest.mark.parametrize("checkpointed", [False, True])
def test_a_step_averages_every_microbatch(tmp_path, checkpointed):
    model, cap = _capture(tmp_path, checkpointed)
    micro = [
        torch.full((1, 2, H), 1.0, requires_grad = True),
        torch.full((1, 2, H), -3.0, requires_grad = True),
    ]
    cap.mark_capture(step = 0)
    for x in micro:
        model(x).sum().backward()
    cap.flush()
    record = json.loads((tmp_path / "activation_log.jsonl").read_text().splitlines()[-1])
    layer0 = record["layers"]["0"]
    assert layer0["mean_abs"] == pytest.approx([2.0] * H)
    assert layer0["mean"] == pytest.approx([-1.0] * H)
    # d(sum)/dH is 1 everywhere: 2 microbatches x 2 tokens x H channels of ones.
    assert record["grad_norms"]["0"] == pytest.approx((2 * 2 * H) ** 0.5)


def test_a_new_step_starts_from_zero(tmp_path):
    model, cap = _capture(tmp_path, checkpointed = False)
    for step, value in ((0, 5.0), (1, 2.0)):
        cap.mark_capture(step = step)
        model(torch.full((1, 1, H), value, requires_grad = True)).sum().backward()
        cap.flush()
    record = json.loads((tmp_path / "activation_log.jsonl").read_text().splitlines()[-1])
    assert record["step"] == 1
    assert record["layers"]["0"]["mean_abs"] == pytest.approx([2.0] * H)


def test_the_gradient_norm_spans_row_chunks(tmp_path):
    # More rows than one chunk, in half precision, so the chunked fp32 reduction is what gets measured.
    model, cap = _capture(tmp_path, checkpointed = False)
    model.half()
    rows = ac._GRAD_NORM_ROWS * 2 + 7
    cap.mark_capture(step = 0)
    model(
        torch.full((1, rows, H), 0.5, dtype = torch.float16, requires_grad = True)
    ).float().sum().backward()
    cap.flush()
    record = json.loads((tmp_path / "activation_log.jsonl").read_text().splitlines()[-1])
    assert record["grad_norms"]["0"] == pytest.approx((rows * H) ** 0.5)


@pytest.mark.parametrize("interval", [0, -1])
def test_a_non_positive_interval_is_refused_up_front(tmp_path, interval):
    with pytest.raises(ValueError, match = "capture_interval"):
        ac.ActivationCaptureConfig(output_dir = str(tmp_path), capture_interval = interval)


def _state(step, max_steps = 10):
    return SimpleNamespace(global_step = step, max_steps = max_steps, log_history = [{"loss": 9.9}])


def _records(tmp_path):
    log = tmp_path / "activation_log.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def test_a_snapshot_carries_the_loss_of_its_own_step(tmp_path):
    model, cap = _capture(tmp_path, checkpointed = False)
    cb = ac.ActivationCaptureCallback(cap)
    cb.on_train_begin(None, _state(0), None)
    cb.on_step_begin(None, _state(0), None)
    model(torch.ones(1, 1, H, requires_grad = True)).sum().backward()
    cb.on_step_end(None, _state(1), None)
    # Nothing written until the step's own log arrives; the 9.9 in log_history is an older step's.
    assert _records(tmp_path) == []
    cb.on_log(None, _state(1), None, logs = {"loss": 2.5})
    assert [(r["step"], r["loss"]) for r in _records(tmp_path)] == [(0, 2.5)]


def test_a_step_without_a_log_is_written_without_a_loss(tmp_path):
    model, cap = _capture(tmp_path, checkpointed = False)
    cb = ac.ActivationCaptureCallback(cap)
    cb.on_train_begin(None, _state(0), None)
    cb.on_step_begin(None, _state(0), None)
    model(torch.ones(1, 1, H, requires_grad = True)).sum().backward()
    cb.on_step_end(None, _state(1), None)
    # A forward after the step (eval) must not land in the held snapshot.
    model(torch.full((1, 1, H), 100.0))
    cb.on_step_begin(None, _state(1), None)
    records = _records(tmp_path)
    assert [(r["step"], r["loss"]) for r in records] == [(0, None)]
    assert records[0]["layers"]["0"]["mean_abs"] == pytest.approx([1.0] * H)


def test_a_retry_after_an_aborted_run_does_not_double_the_hooks(tmp_path):
    model, cap = _capture(tmp_path, checkpointed = False)
    cb = ac.ActivationCaptureCallback(cap)
    cb.on_train_begin(None, _state(0), None)
    cb.on_step_begin(None, _state(0), None)
    # The run raises here: no on_step_end, no on_train_end, capture still armed.
    cb2 = ac.ActivationCaptureCallback(cap)
    cb2.on_train_begin(None, _state(0), None)
    assert len(cap._hooks) == len(cap._layers)
    assert len(cap._grad_hooks) == len(cap._layers)
    cb2.on_step_begin(None, _state(0), None)
    model(torch.full((1, 1, H), 3.0, requires_grad = True)).sum().backward()
    cb2.on_step_end(None, _state(1), None)
    cb2.on_log(None, _state(1), None, logs = {"loss": 1.0})
    assert _records(tmp_path)[-1]["layers"]["0"]["mean_abs"] == pytest.approx([3.0] * H)


def test_backward_hooks_exist_only_during_a_captured_step(tmp_path):
    # Layer-major accumulation runs a step the slow way while any module has a backward hook.
    model, cap = _capture(tmp_path, checkpointed = False)
    cap.config.capture_interval = 2
    cb = ac.ActivationCaptureCallback(cap)
    cb.on_train_begin(None, _state(0), None)
    hooked = []
    for step in range(4):
        cb.on_step_begin(None, _state(step), None)
        hooked.append(any(m._backward_hooks for m in model.modules()))
        model(torch.ones(1, 1, H, requires_grad = True)).sum().backward()
        cb.on_step_end(None, _state(step + 1), None)
        assert not any(m._backward_hooks for m in model.modules())
        cb.on_log(None, _state(step + 1), None, logs = {"loss": 1.0})
    assert hooked == [True, False, True, False]
    records = _records(tmp_path)
    assert [r["step"] for r in records] == [0, 2]
    assert all(r["grad_norms"]["0"] == pytest.approx(H**0.5) for r in records)


def test_a_subclass_can_store_capture_without_files(tmp_path, monkeypatch):
    # The Unsloth Studio worker stores to its DB this way, with no output_dir at all.
    monkeypatch.chdir(tmp_path)
    seen = {"meta": None, "records": []}

    class _ToDb(ac.ActivationCapture):
        def _write_metadata(self, metadata):
            seen["meta"] = metadata

        def _write_record(self, record):
            seen["records"].append(record)

    model = _Model(checkpointed = False)
    cap = _ToDb(
        model,
        ac.ActivationCaptureConfig(output_dir = "", capture_interval = 1, capture_lora_norms = False),
    )
    cap.attach()
    cap.mark_capture(step = 0, loss = 0.5)
    model(torch.ones(1, 1, H, requires_grad = True)).sum().backward()
    cap.flush()
    assert seen["meta"]["model_name"] == "tiny"
    assert [(r["step"], r["loss"]) for r in seen["records"]] == [(0, 0.5)]
    assert list(tmp_path.iterdir()) == []


def test_non_finite_values_are_written_as_null(tmp_path):
    model, cap = _capture(tmp_path, checkpointed = False)
    cap.mark_capture(step = 0, loss = float("nan"))
    model(torch.tensor([[[float("inf"), 1.0, 1.0, 1.0]]], requires_grad = True)).sum().backward()
    cap.flush()
    line = (tmp_path / "activation_log.jsonl").read_text().splitlines()[-1]
    record = json.loads(line, parse_constant = lambda c: pytest.fail(f"non-JSON token {c}"))
    assert record["loss"] is None
    assert record["layers"]["0"]["mean_abs"][0] is None


def test_a_resumed_run_has_no_step_zero_baseline(tmp_path):
    model, cap = _capture(tmp_path, checkpointed = False)
    cap.config.capture_interval = 3
    cb = ac.ActivationCaptureCallback(cap)
    cb.on_train_begin(None, _state(7), None)
    cb.on_step_begin(None, _state(7), None)
    model(torch.ones(1, 1, H, requires_grad = True)).sum().backward()
    cb.on_step_end(None, _state(8), None)
    cb.on_log(None, _state(8), None, logs = {"loss": 1.0})
    cb.on_step_begin(None, _state(8), None)
    assert _records(tmp_path) == []


def test_grad_norms_drop_the_fp16_loss_scale(tmp_path):
    model, cap = _capture(tmp_path, checkpointed = False)
    cb = ac.ActivationCaptureCallback(cap)
    optimizer = SimpleNamespace(scaler = SimpleNamespace(get_scale = lambda: 1024.0))
    cb.on_step_begin(None, _state(0), None, optimizer = optimizer)
    (model(torch.ones(1, 2, H, requires_grad = True)).sum() * 1024.0).backward()
    cb.on_step_end(None, _state(1), None)
    cb.on_log(None, _state(1), None, logs = {"loss": 1.0})
    record = json.loads((tmp_path / "activation_log.jsonl").read_text().splitlines()[-1])
    assert record["grad_norms"]["0"] == pytest.approx((2 * H) ** 0.5)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason = "needs two GPUs")
def test_data_parallel_replicas_match_one_gpu(tmp_path):
    records = []
    for replicas in (1, 2):
        out = tmp_path / str(replicas)
        model, cap = _capture(out, checkpointed = False)
        model.cuda(0)
        net = torch.nn.DataParallel(model, [0, 1]) if replicas == 2 else model
        x = torch.arange(4.0 * 2 * H).reshape(4, 2, H).cuda(0).requires_grad_()
        cap.mark_capture(step = 0)
        net(x).sum().backward()
        cap.flush()
        records.append(json.loads((out / "activation_log.jsonl").read_text()))
    one, two = records
    for key in ("0", "1"):
        assert two["layers"][key]["mean_abs"] == pytest.approx(one["layers"][key]["mean_abs"])
        assert two["grad_norms"][key] == pytest.approx(one["grad_norms"][key])


def test_sums_on_several_devices_are_merged_at_flush(tmp_path):
    model, cap = _capture(tmp_path, checkpointed = False)
    cap.mark_capture(step = 0)
    ones = torch.ones(H)
    cap._add_sums(0, "gpu0", 2, ones * 2, ones)
    cap._add_sums(0, "gpu1", 2, ones * 6, ones)
    cap._grad_sq[0] = {"gpu0": 9.0, "gpu1": 16.0}
    cap.flush()
    record = json.loads((tmp_path / "activation_log.jsonl").read_text())
    assert record["layers"]["0"] == {"mean_abs": [2.0] * H, "mean": [0.5] * H}
    assert record["grad_norms"]["0"] == 5.0


def test_an_averaged_log_is_not_stored_as_the_step_loss(tmp_path):
    model, cap = _capture(tmp_path, checkpointed = False)
    cb = ac.ActivationCaptureCallback(cap)
    # logging_steps = 2, then one single-step window.
    for step, loss in ((0, None), (1, 5.0), (2, 7.0)):
        cb.on_step_begin(None, _state(step), None)
        model(torch.ones(1, 2, H))
        cb.on_step_end(None, _state(step + 1), None)
        if loss is not None:
            cb.on_log(None, _state(step + 1), None, logs = {"loss": loss})
    records = [
        json.loads(line) for line in (tmp_path / "activation_log.jsonl").read_text().splitlines()
    ]
    assert [(r["step"], r["loss"]) for r in records] == [(0, None), (1, None), (2, 7.0)]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason = "needs two GPUs")
def test_replicas_may_finish_in_a_different_order_each_capture(tmp_path):
    model, cap = _capture(tmp_path, checkpointed = False)
    for step, order in enumerate(((0, 1), (1, 0))):
        cap.mark_capture(step = step)
        for gpu in order:
            ones = torch.ones(H, device = gpu)
            cap._add_sums(0, ones.device, 1, ones, ones)
        cap.flush()
    records = (tmp_path / "activation_log.jsonl").read_text().splitlines()
    assert [json.loads(r)["layers"]["0"]["mean_abs"] for r in records] == [[1.0] * H] * 2
