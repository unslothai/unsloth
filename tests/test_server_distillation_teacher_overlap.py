# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ServerDistillationTrainer: the teacher server request runs beside the student forward."""

from __future__ import annotations

import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
fused = pytest.importorskip("test_server_distillation_fused")
_Model, _batch, _teacher, _placed, _trainer, _classes = (
    fused._Model,
    fused._batch,
    fused._teacher,
    fused._placed,
    fused._trainer,
    fused._classes,
)


class _SlowModel(_Model):
    """Student whose forward takes ``delay`` seconds, recording when it ran."""

    def __init__(self, delay, log):
        super().__init__()
        self.delay, self.log = delay, log

    def forward(
        self,
        input_ids,
        attention_mask = None,
        **kwargs,
    ):
        import time

        self.log.append(("student", time.perf_counter()))
        time.sleep(self.delay)
        out = super().forward(input_ids, attention_mask = attention_mask, **kwargs)
        self.log.append(("student_end", time.perf_counter()))
        return out


def _slow_teacher(
    t,
    teacher,
    delay,
    log,
    error = None,
):
    import threading
    import time

    def call(inputs, prompt_length):
        log.append(("teacher", time.perf_counter()))
        assert all(
            inputs[k].device.type == "cpu" for k in ("input_ids", "attention_mask", "labels")
        )
        log.append(("teacher_thread", threading.current_thread().name))
        log.append(("teacher_grad", torch.is_grad_enabled()))
        time.sleep(delay)
        log.append(("teacher_end", time.perf_counter()))
        if error is not None:
            raise error
        return _placed(teacher, inputs, prompt_length)

    t._get_teacher_token_logprobs_from_server = call
    return t


@pytest.mark.parametrize("beta,K", [(0.0, 4), (1.0, 1)])
def test_teacher_request_overlaps_student_forward(monkeypatch, beta, K):
    # A 0.5 s teacher server and a 0.5 s student forward: the step takes ~0.5 s, not ~1 s, with the
    # same loss and grads, bit for bit, as the sequential path (UNSLOTH_SERVER_DISTILLATION_OVERLAP=0).
    import time

    stock, fused = _classes()
    inputs = _batch()
    teacher = _teacher(inputs, K, 1.0, True)
    results = {}
    for overlap in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_SERVER_DISTILLATION_OVERLAP", overlap)
        log = []
        model = _SlowModel(0.5, log)
        t = _slow_teacher(
            _trainer(fused, model, teacher, beta = beta, K = K, tail = True, temperature = 1.0),
            teacher,
            0.5,
            log,
        )
        start = time.perf_counter()
        loss = fused.compute_loss(t, model, dict(inputs))
        wall = time.perf_counter() - start
        loss.backward()
        grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
        events = dict((name, value) for name, value in log)
        results[overlap] = (
            loss.detach(),
            grads,
            wall,
            events,
            t.__dict__.get("_unsloth_server_distillation_teacher_overlapped", 0),
        )
    on, off = results["1"], results["0"]
    # Overlap: the teacher started before the student forward ended, and on a worker thread.
    assert on[3]["teacher"] < on[3]["student_end"] and on[3]["student"] < on[3]["teacher_end"]
    assert on[4] == 1 and off[4] == 0
    assert on[3]["teacher_thread"].startswith("unsloth-teacher") and not on[3]["teacher_grad"]
    assert off[3]["teacher"] >= off[3]["student_end"]
    assert on[2] < 0.85 and off[2] >= 1.0, (on[2], off[2])
    torch.testing.assert_close(on[0], off[0], atol = 0, rtol = 0)
    for a, b in zip(on[1], off[1]):
        torch.testing.assert_close(a, b, atol = 0, rtol = 0)


def test_teacher_errors_raise_and_never_outlive_the_step(monkeypatch):
    stock, fused = _classes()
    inputs = _batch()
    teacher = _teacher(inputs, 1, 1.0, False)
    log = []
    model = _SlowModel(0.0, log)
    t = _slow_teacher(
        _trainer(fused, model, teacher, beta = 0.5, K = 1, tail = True, temperature = 1.0),
        teacher,
        0.05,
        log,
        error = TimeoutError("teacher timed out"),
    )
    with pytest.raises(TimeoutError, match = "teacher timed out"):
        fused.compute_loss(t, model, dict(inputs))

    # A student forward that fails still waits for its in-flight request before raising.
    class _Broken(_SlowModel):
        def forward(self, *args, **kwargs):
            raise RuntimeError("student OOM")

    log = []
    model = _Broken(0.0, log)
    t = _slow_teacher(
        _trainer(fused, model, teacher, beta = 0.5, K = 1, tail = True, temperature = 1.0),
        teacher,
        0.3,
        log,
    )
    with pytest.raises(RuntimeError, match = "student OOM"):
        fused.compute_loss(t, model, dict(inputs))
    assert [name for name, _ in log][-1] == "teacher_end"
