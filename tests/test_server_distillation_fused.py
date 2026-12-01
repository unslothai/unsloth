# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
import unsloth  # noqa: F401,E402

sd = pytest.importorskip("trl.experimental.server_distillation.server_distillation_trainer")
fused_linear = pytest.importorskip("unsloth_zoo.fused_losses.fused_linear")
from unsloth.models import _server_distillation as usd  # noqa: E402

H, V = 16, 48


def _trl_class():
    for klass in sd.ServerDistillationTrainer.__mro__:
        if klass.__name__ in usd._TRL_CLASS_NAMES and "compute_loss" in klass.__dict__:
            return klass
    pytest.skip("no ServerDistillationTrainer.compute_loss in the installed TRL")


class _Model(torch.nn.Module):
    """Unsloth-style CausalLM: ``.logits`` is the last hidden state under UNSLOTH_RETURN_HIDDEN_STATES=1."""

    def __init__(
        self,
        softcap = None,
        peak = 0.0,
    ):
        super().__init__()
        from transformers import Qwen3Config

        self.config = Qwen3Config(hidden_size = H, vocab_size = V, num_hidden_layers = 1)
        if softcap:
            self.config.final_logit_softcapping = softcap
        gen = torch.Generator().manual_seed(0)
        d = torch.float64
        self.embed = torch.nn.Embedding(V, H).to(d)
        self.embed.weight.data = torch.randn(V, H, generator = gen, dtype = d)
        self.mix = torch.nn.Linear(H, H, dtype = d)
        self.mix.weight.data = torch.randn(H, H, generator = gen, dtype = d) / H**0.5
        self.mix.bias.data = torch.randn(H, generator = gen, dtype = d) * 0.1
        self.lm_head = torch.nn.Linear(H, V, bias = False, dtype = d)
        self.lm_head.weight.data = torch.randn(V, H, generator = gen, dtype = d)
        if peak:
            self.lm_head.weight.data[3] = self.lm_head.weight.data[3].sign() * peak
            self.mix.weight.data = torch.eye(H, dtype = d) * 4.0
        self.softcap = softcap
        self.forwards = []
        self.training = True

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self,
        input_ids,
        attention_mask = None,
        **kwargs,
    ):
        h = torch.tanh(self.mix(self.embed(input_ids)))
        hidden = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1"
        self.forwards.append("hidden" if hidden else "logits")
        if hidden:
            return SimpleNamespace(logits = h)
        z = self.lm_head(h)
        if self.softcap:
            z = self.softcap * torch.tanh(z / self.softcap)
        return SimpleNamespace(logits = z)


class _Accel:
    is_main_process = True
    num_processes = 1

    def unwrap_model(self, model, **kwargs):
        return model


def _batch(
    B = 3,
    P = 5,
    C = 7,
    seed = 1,
    lengths = None,
    prompt_pad = None,
):
    gen = torch.Generator().manual_seed(seed)
    prompt_ids = torch.randint(0, V, (B, P), generator = gen)
    prompt_mask = torch.ones(B, P, dtype = torch.long)
    for row, pad in enumerate(prompt_pad if prompt_pad is not None else [2, 0, 1][:B]):
        prompt_mask[row, :pad] = 0
    completion_ids = torch.randint(0, V, (B, C), generator = gen)
    completion_mask = torch.zeros(B, C, dtype = torch.long)
    for row, n in enumerate(lengths if lengths is not None else [C, C - 3, 2][:B]):
        completion_mask[row, :n] = 1
    return {
        "prompt_ids": prompt_ids,
        "prompt_mask": prompt_mask,
        "completion_ids": completion_ids,
        "completion_mask": completion_mask,
    }


def _teacher(
    inputs,
    K,
    temperature,
    overlap,
    seed = 2,
):
    gen = torch.Generator().manual_seed(seed)
    completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
    B, C = completion_ids.shape
    logits = torch.randn(B, C, V, generator = gen, dtype = torch.float64) * 3
    if overlap:
        logits.view(-1, V)[torch.arange(B * C)[::2], completion_ids.reshape(-1)[::2]] += 50
    logp = torch.log_softmax(logits / temperature, dim = -1)
    top_lp, top_ids = logp.topk(K, dim = -1)
    actual = logp.gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)
    valid = completion_mask.bool()
    width = int(completion_mask.sum(1).max())
    neg = float("-inf")
    return {
        "actual_logprobs": torch.where(valid, actual, neg)[:, :width].float(),
        "topk_logprobs": torch.where(valid.unsqueeze(-1), top_lp, neg)[:, :width].float(),
        "topk_token_ids": torch.where(valid.unsqueeze(-1), top_ids, 0)[:, :width],
    }


def _placed(teacher, inputs, prompt_length):
    """Left-pad by ``P - prompt_length`` (-inf / id 0), mirroring TRL's server offset from the shortest real prompt."""
    offset = inputs["prompt_ids"].shape[1] - prompt_length
    if offset == 0:
        return teacher
    pad = lambda t, v: torch.cat(
        [torch.full_like(t[:, :1], v).expand(-1, offset, *t.shape[2:]), t], dim = 1
    )
    return {
        "actual_logprobs": pad(teacher["actual_logprobs"], float("-inf")),
        "topk_logprobs": pad(teacher["topk_logprobs"], float("-inf")),
        "topk_token_ids": pad(teacher["topk_token_ids"], 0),
    }


def _trainer(
    cls,
    model,
    teacher,
    beta,
    K,
    tail,
    temperature,
    ga = 1,
):
    t = cls.__new__(cls)
    t.beta = beta
    t.temperature = temperature
    t.loss_top_k = K
    t.loss_add_tail = tail
    t.reverse_kl_top_1_mode = "sampled"
    t.model = model
    t.accelerator = _Accel()
    t.current_gradient_accumulation_steps = ga
    t._get_teacher_token_logprobs_from_server = lambda inputs, prompt_length: _placed(
        teacher, inputs, prompt_length
    )
    return t


def _classes():
    trl_cls = _trl_class()
    stock = type("Stock", (trl_cls,), {})
    fused = type("Fused", (trl_cls,), {})
    assert usd.wrap_server_distillation(fused), "TRL's compute_loss source changed"
    return stock, fused


def _run(cls, model, inputs, teacher, **kw):
    model.zero_grad(set_to_none = True)
    model.forwards.clear()
    loss = cls.compute_loss(_trainer(cls, model, teacher, **kw), model, dict(inputs))
    loss.backward()
    grads = [p.grad.detach().clone() if p.grad is not None else None for p in model.parameters()]
    return loss.detach(), grads, list(model.forwards)


def _exact_kernel(
    hidden,
    weight,
    targets,
    *,
    bias = None,
    mask = None,
    temperature = 1.0,
    logit_scale_multiply = 0.0,
    logit_scale_divide = 0.0,
    logit_softcapping = 0.0,
    **kw,
):
    z = hidden @ weight.t()
    if bias is not None:
        z = z + bias
    if logit_scale_multiply:
        z = z * logit_scale_multiply
    if logit_scale_divide:
        z = z / logit_scale_divide
    if logit_softcapping:
        z = logit_softcapping * torch.tanh(z / logit_softcapping)
    out = torch.log_softmax(z / temperature, dim = -1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return out if mask is None else torch.where(mask.bool(), out, torch.zeros_like(out))


@pytest.fixture(params = ["exact", "zoo"])
def kernel(request, monkeypatch):
    if request.param == "exact":
        import unsloth.models._fused_rl_logprobs as frl
        monkeypatch.setattr(frl, "_kernel", lambda: _exact_kernel)
        return 1e-10
    # zoo kernel returns float32, so 1e-5 is rounding against the float64 oracle.
    return 1e-5


def _check(
    model,
    inputs,
    teacher,
    tol = 1e-10,
    **kw,
):
    stock, fused = _classes()
    calls = fused_linear.CALLS["logprobs"]
    ref, ref_grads, ref_forwards = _run(stock, model, inputs, teacher, **kw)
    out, grads, forwards = _run(fused, model, inputs, teacher, **kw)
    if tol >= 1e-6:
        assert fused_linear.CALLS["logprobs"] > calls, "fused head did not run"
    assert ref_forwards == ["logits"] and forwards == ["hidden"]
    assert torch.isfinite(out) and torch.isfinite(ref)
    torch.testing.assert_close(out.double(), ref.double(), atol = tol, rtol = tol)
    for a, b in zip(grads, ref_grads):
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.isfinite(a).all()
            torch.testing.assert_close(a.double(), b.double(), atol = tol, rtol = tol)
    return out, ref


@pytest.mark.parametrize("tail", [True, False])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("beta,K", [(0.0, 1), (0.0, 4), (0.5, 1), (1.0, 1), (0.1, 1)])
@pytest.mark.parametrize("overlap", [False, True])
def test_matches_trl_dense_fp64(kernel, beta, K, tail, temperature, overlap):
    model = _Model()
    inputs = _batch()
    teacher = _teacher(inputs, K, temperature, overlap)
    _check(model, inputs, teacher, tol = kernel, beta = beta, K = K, tail = tail, temperature = temperature)


@pytest.mark.parametrize("beta,K", [(0.0, 2), (0.5, 1)])
def test_softcap_and_grad_accumulation(kernel, beta, K):
    model = _Model(softcap = 2.5)
    inputs = _batch(B = 2, P = 4, C = 6, lengths = [6, 3], prompt_pad = [0, 3])
    teacher = _teacher(inputs, K, 1.0, True)
    _check(model, inputs, teacher, tol = kernel, beta = beta, K = K, tail = True, temperature = 1.0, ga = 4)


@pytest.mark.parametrize("peak", [12.0, 30.0])
@pytest.mark.parametrize("beta,K", [(0.0, 1), (0.0, 3), (0.5, 1), (1.0, 1)])
def test_selected_probability_near_one(kernel, peak, beta, K):
    # Teacher top-1 = id 3 with student p ~ 1: the tail bucket is ~log(0), clamped by TRL, must stay finite.
    model = _Model(peak = peak)
    inputs = _batch()
    with torch.no_grad():
        p3 = torch.softmax(model(inputs["completion_ids"]).logits, -1)[..., 3]
    model.forwards.clear()
    assert float(p3.max()) > 1 - 1e-4, float(p3.max())
    inputs["completion_ids"][:, ::2] = 3
    teacher = _teacher(inputs, K, 1.0, False)
    teacher["topk_token_ids"][..., 0] = torch.where(
        torch.isfinite(teacher["topk_logprobs"][..., 0]), 3, 0
    )
    teacher["topk_logprobs"][..., 0] = torch.where(
        torch.isfinite(teacher["topk_logprobs"][..., 0]), -1e-9, float("-inf")
    )
    _check(
        model, inputs, teacher, tol = max(kernel, 1e-9), beta = beta, K = K, tail = True, temperature = 1.0
    )


@pytest.mark.parametrize("beta,K", [(0.0, 1), (0.5, 1), (1.0, 1)])
def test_very_few_valid_tokens(kernel, beta, K):
    model = _Model()
    inputs = _batch(lengths = [1, 0, 0], prompt_pad = [0, 2, 4])
    teacher = _teacher(inputs, K, 1.0, True)
    _check(model, inputs, teacher, tol = kernel, beta = beta, K = K, tail = True, temperature = 1.0)


def test_kill_switch_and_logits_fallback(monkeypatch):
    stock, fused = _classes()
    inputs = _batch()
    teacher = _teacher(inputs, 1, 1.0, False)
    model = _Model()
    ref, _, _ = _run(stock, model, inputs, teacher, beta = 0.5, K = 1, tail = True, temperature = 1.0)

    monkeypatch.setenv("UNSLOTH_SERVER_DISTILLATION_FUSED", "0")
    calls = fused_linear.CALLS["logprobs"]
    out, _, forwards = _run(
        fused, model, inputs, teacher, beta = 0.5, K = 1, tail = True, temperature = 1.0
    )
    assert fused_linear.CALLS["logprobs"] == calls and forwards == ["logits"]
    torch.testing.assert_close(out, ref, atol = 0, rtol = 0)
    monkeypatch.delenv("UNSLOTH_SERVER_DISTILLATION_FUSED")

    class _Ignores(_Model):
        def forward(
            self,
            input_ids,
            attention_mask = None,
            **kwargs,
        ):
            self.forwards.append("logits")
            return SimpleNamespace(logits = self.lm_head(torch.tanh(self.mix(self.embed(input_ids)))))

    model = _Ignores()
    t = _trainer(fused, model, teacher, beta = 0.5, K = 1, tail = True, temperature = 1.0)
    out = fused.compute_loss(t, model, dict(inputs))
    torch.testing.assert_close(out.detach(), ref, atol = 1e-12, rtol = 1e-12)
    assert model.forwards == ["logits"] and t._unsloth_server_distillation_fused_off
    model.forwards.clear()
    fused.compute_loss(t, model, dict(inputs))
    assert model.forwards == ["logits"]


def test_return_outputs_and_source_drift():
    stock, fused = _classes()
    inputs = _batch()
    teacher = _teacher(inputs, 1, 1.0, False)
    model = _Model()
    t = _trainer(fused, model, teacher, beta = 0.5, K = 1, tail = True, temperature = 1.0)
    loss, outputs = fused.compute_loss(t, model, dict(inputs), return_outputs = True)
    assert outputs.logits.shape[-1] == V and model.forwards == ["logits"]

    class Drifted(_trl_class()):
        pass

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs = False,
        num_items_in_batch = None,
    ):
        return None

    import types

    shadow = types.new_class("ServerDistillationTrainer", (Drifted,))
    shadow.compute_loss = compute_loss
    shadow.__module__ = "trl.fake"
    assert not usd.wrap_server_distillation(type("X", (shadow,), {}))


def test_installed_trainer_is_routed():
    # Importing unsloth generates UnslothServerDistillationTrainer; rl.py must wrap its compute_loss.
    cls = sd.ServerDistillationTrainer
    if not cls.__name__.startswith("Unsloth"):
        pytest.skip("unsloth did not replace ServerDistillationTrainer in this process")
    assert getattr(cls.compute_loss, "_unsloth_server_distillation", False)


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
