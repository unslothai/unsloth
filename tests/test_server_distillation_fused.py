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
        bias = False,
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
        self.lm_head = torch.nn.Linear(H, V, bias = bias, dtype = d)
        self.lm_head.weight.data = torch.randn(V, H, generator = gen, dtype = d)
        if bias:
            self.lm_head.bias.data = torch.randn(V, generator = gen, dtype = d) * 2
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


def _run(
    cls,
    model,
    inputs,
    teacher,
    trainers = None,
    **kw,
):
    model.zero_grad(set_to_none = True)
    model.forwards.clear()
    trainer = _trainer(cls, model, teacher, **kw)
    if trainers is not None:
        trainers.append(trainer)
    loss = cls.compute_loss(trainer, model, dict(inputs))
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
    z = hidden.to(weight.dtype) @ weight.t()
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
    if tol >= 1e-6 and not (kw.get("beta") == 0 and kw.get("tail") is False):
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


def test_gate_is_structural_not_source_text():
    trl_cls = _trl_class()

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs = False,
        num_items_in_batch = None,
    ):
        return trl_cls.compute_loss(self, model, inputs, return_outputs, num_items_in_batch)

    import types

    reworded = types.new_class("ServerDistillationTrainer", (trl_cls,))
    reworded.compute_loss = compute_loss
    reworded.__module__ = usd._TRL_MODULE
    assert usd.wrap_server_distillation(type("Y", (reworded,), {}))

    def forward_kl(self, teacher_result, log_probs, labels):
        return None

    renamed = types.new_class("ServerDistillationTrainer", (trl_cls,))
    renamed._compute_server_forward_kl_loss = forward_kl
    renamed.__module__ = usd._TRL_MODULE
    assert not usd.wrap_server_distillation(type("Z", (renamed,), {}))


def test_installed_trainer_is_routed():
    # Importing unsloth generates UnslothServerDistillationTrainer; rl.py must wrap its compute_loss.
    cls = sd.ServerDistillationTrainer
    if not cls.__name__.startswith("Unsloth"):
        pytest.skip("unsloth did not replace ServerDistillationTrainer in this process")
    assert getattr(cls.compute_loss, "_unsloth_server_distillation", False)


def _dense_support_logps(h, w, b, ids, temperature, multiply, divide, softcap):
    z = h @ w.t()
    if b is not None:
        z = z + b
    if multiply:
        z = z * multiply
    if divide:
        z = z / divide
    if softcap:
        z = softcap * torch.tanh(z / softcap)
    lp = torch.log_softmax(z / temperature, dim = -1)
    V_ = w.shape[0]
    valid = (ids >= 0) & (ids < V_)
    out = (
        lp.unsqueeze(2)
        .expand(*ids.shape[:2], ids.shape[2], V_)
        .gather(-1, torch.where(valid, ids, 0).unsqueeze(-1))
        .squeeze(-1)
    )
    return torch.where(valid, out, torch.zeros_like(out))


def _support_case(
    K,
    bias,
    dup,
    seed = 0,
    B = 2,
    T = 5,
):
    gen = torch.Generator().manual_seed(seed)
    d = torch.float64
    h = torch.randn(B, T, H, generator = gen, dtype = d)
    w = torch.randn(V, H, generator = gen, dtype = d) / 2
    b = torch.randn(V, generator = gen, dtype = d) * 3 if bias else None
    ids = torch.randint(0, V, (B, T, K), generator = gen)
    if dup and K > 1:
        ids[..., 1] = ids[..., 0]
        ids[0, 0, :] = ids[0, 0, 0]
    return h, w, b, ids


def _support_logps(h, w, b, ids, temperature, multiply, divide, softcap, trainable):
    head = torch.nn.Linear(H, V, bias = b is not None, dtype = torch.float64)
    head.weight.data = w.clone()
    if b is not None:
        head.bias.data = b.clone()
    head.requires_grad_(trainable)
    hh = h.clone().requires_grad_(True)
    t = type("T", (), {})()
    t.temperature = temperature
    out = usd._student_support_logps(t, (None, head, (multiply, divide, softcap)), hh, ids)
    return out, hh, head, t


@pytest.mark.parametrize("K", [1, 2, 8])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dup", [False, True])
@pytest.mark.parametrize(
    "transform",
    [(1.0, 0.0, 0.0, 0.0), (0.7, 0.0, 0.0, 3.0), (1.3, 0.5, 0.0, 0.0), (1.0, 0.0, 4.0, 2.5)],
)
def test_one_pass_support_logps_and_grads(kernel, K, bias, dup, transform):
    temperature, multiply, divide, softcap = transform
    h, w, b, ids = _support_case(K, bias, dup)
    upstream = torch.randn(
        ids.shape, generator = torch.Generator().manual_seed(7), dtype = torch.float64
    )
    ref_h = h.clone().requires_grad_(True)
    ref_w = w.clone().requires_grad_(True)
    ref_b = b.clone().requires_grad_(True) if b is not None else None
    ref = _dense_support_logps(ref_h, ref_w, ref_b, ids, temperature, multiply, divide, softcap)
    (ref * upstream).sum().backward()
    out, hh, head, t = _support_logps(h, w, b, ids, temperature, multiply, divide, softcap, True)
    (out * upstream).sum().backward()
    tol = kernel
    torch.testing.assert_close(out.double(), ref.double(), atol = tol, rtol = tol)
    torch.testing.assert_close(hh.grad.double(), ref_h.grad, atol = tol, rtol = tol)
    torch.testing.assert_close(head.weight.grad.double(), ref_w.grad, atol = tol, rtol = tol)
    if b is not None:
        torch.testing.assert_close(head.bias.grad.double(), ref_b.grad, atol = tol, rtol = tol)
    B, T = ids.shape[:2]
    assert t._unsloth_server_distillation_kernel_rows == B * T


def test_one_pass_out_of_range_ids_and_frozen_head(kernel):
    h, w, b, ids = _support_case(4, True, False)
    ids[0, 1, 2] = V + 5
    ids[1, 3, :] = V
    ref = _dense_support_logps(h, w, b, ids, 1.0, 0.0, 0.0, 0.0)
    out, hh, head, t = _support_logps(h, w, b, ids, 1.0, 0.0, 0.0, 0.0, False)
    out.sum().backward()
    torch.testing.assert_close(out.double(), ref, atol = kernel, rtol = kernel)
    assert head.weight.grad is None and torch.isfinite(hh.grad).all()
    assert (out[1, 3] == 0).all() and out[0, 1, 2] == 0


@pytest.mark.parametrize("K", [2, 8])
def test_one_pass_kill_switch_row_count(kernel, monkeypatch, K):
    h, w, b, ids = _support_case(K, True, True)
    out1, _, _, t1 = _support_logps(h, w, b, ids, 0.8, 0.0, 0.0, 3.0, True)
    monkeypatch.setenv("UNSLOTH_SERVER_DISTILLATION_ONE_PASS", "0")
    out0, _, _, t0 = _support_logps(h, w, b, ids, 0.8, 0.0, 0.0, 3.0, True)
    B, T = ids.shape[:2]
    assert t1._unsloth_server_distillation_kernel_rows == B * T
    assert t0._unsloth_server_distillation_kernel_rows == B * T * K
    torch.testing.assert_close(out1.double(), out0.double(), atol = kernel, rtol = kernel)


@pytest.mark.parametrize("tail", [True, False])
@pytest.mark.parametrize("beta,K", [(0.0, 2), (0.0, 8), (1.0, 1), (0.5, 1)])
@pytest.mark.parametrize("head", ["bias", "softcap"])
def test_trl_parity_biased_and_softcapped_head(kernel, tail, beta, K, head):
    model = _Model(bias = head == "bias", softcap = 3.0 if head == "softcap" else None)
    inputs = _batch()
    teacher = _teacher(inputs, K, 1.0, True)
    _check(model, inputs, teacher, tol = kernel, beta = beta, K = K, tail = tail, temperature = 1.0)


@pytest.mark.parametrize("beta,K", [(0.0, 8), (1.0, 1)])
def test_trl_parity_sampled_is_top1_and_duplicate_ids(kernel, beta, K):
    model = _Model(bias = True)
    inputs = _batch()
    teacher = _teacher(inputs, K, 1.0, False)
    valid = torch.isfinite(teacher["topk_logprobs"][..., 0])
    width = teacher["topk_token_ids"].shape[1]
    teacher["topk_token_ids"][..., 0] = torch.where(valid, inputs["completion_ids"][:, :width], 0)
    if K > 1:
        teacher["topk_token_ids"][..., 1] = teacher["topk_token_ids"][..., 0]
    _check(model, inputs, teacher, tol = kernel, beta = beta, K = K, tail = True, temperature = 1.0)


def test_trainable_half_head_scores_all_ids_in_one_pass(kernel, monkeypatch):
    h, w, b, ids = _support_case(4, True, False)
    head = torch.nn.Linear(H, V, dtype = torch.bfloat16)
    head.weight.data = w.to(torch.bfloat16)
    head.bias.data = b.to(torch.bfloat16)
    t = type("T", (), {})()
    t.temperature = 1.0
    usd._student_support_logps(t, (None, head, (0.0, 0.0, 0.0)), h.to(torch.bfloat16), ids)
    multi = usd._kernel_takes_score_ids()
    assert t._unsloth_server_distillation_kernel_rows == (
        ids.shape[0] * ids.shape[1] if multi else ids.numel()
    )
    assert t.__dict__.get("_unsloth_server_distillation_multi_score_calls", 0) == int(multi)
    monkeypatch.setenv("UNSLOTH_SERVER_DISTILLATION_MULTI_SCORE", "0")
    t = type("T", (), {})()
    t.temperature = 1.0
    usd._student_support_logps(t, (None, head, (0.0, 0.0, 0.0)), h.to(torch.bfloat16), ids)
    assert t._unsloth_server_distillation_kernel_rows == ids.numel()
    monkeypatch.delenv("UNSLOTH_SERVER_DISTILLATION_MULTI_SCORE")
    head.requires_grad_(False)
    t = type("T", (), {})()
    t.temperature = 1.0
    usd._student_support_logps(t, (None, head, (0.0, 0.0, 0.0)), h.to(torch.bfloat16), ids)
    assert t._unsloth_server_distillation_kernel_rows == ids.shape[0] * ids.shape[1]


@pytest.mark.parametrize("bias", [False, True])
def test_one_pass_chunked_gather_grads(kernel, monkeypatch, bias):
    monkeypatch.setattr(usd, "_gather_chunk", lambda n_rows, K, H: 3)
    h, w, b, ids = _support_case(4, bias, True)
    upstream = torch.randn(
        ids.shape, generator = torch.Generator().manual_seed(3), dtype = torch.float64
    )
    ref_h = h.clone().requires_grad_(True)
    ref_w = w.clone().requires_grad_(True)
    ref_b = b.clone().requires_grad_(True) if b is not None else None
    ref = _dense_support_logps(ref_h, ref_w, ref_b, ids, 0.9, 0.0, 0.0, 3.0)
    (ref * upstream).sum().backward()
    out, hh, head, _ = _support_logps(h, w, b, ids, 0.9, 0.0, 0.0, 3.0, True)
    (out * upstream).sum().backward()
    torch.testing.assert_close(out.double(), ref, atol = kernel, rtol = kernel)
    torch.testing.assert_close(hh.grad.double(), ref_h.grad, atol = kernel, rtol = kernel)
    torch.testing.assert_close(head.weight.grad.double(), ref_w.grad, atol = kernel, rtol = kernel)
    if b is not None:
        torch.testing.assert_close(head.bias.grad.double(), ref_b.grad, atol = kernel, rtol = kernel)


def test_one_pass_gather_ignores_autocast():
    h, w, b, ids = _support_case(4, True, False)
    head = torch.nn.Linear(H, V, dtype = torch.float32).requires_grad_(False)
    head.weight.data = w.float() * 7
    head.bias.data = b.float()
    rows, flat = h.float().reshape(-1, H), ids.reshape(-1, ids.shape[-1])
    ref = usd._transformed_logits(rows, head, flat, 0.9, 0.0, 0.0, 30.0)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        out = usd._transformed_logits(rows, head, flat, 0.9, 0.0, 0.0, 30.0)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref, atol = 0, rtol = 0)


def _fused_counts(model, inputs, teacher, **kw):
    _, fused = _classes()
    trainers = []
    calls = fused_linear.CALLS["logprobs"]
    loss, grads, _ = _run(fused, model, inputs, teacher, trainers = trainers, **kw)
    d = trainers[0].__dict__
    return loss, grads, fused_linear.CALLS["logprobs"] - calls, d


@pytest.mark.parametrize("K", [1, 8, 32])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("head", ["plain", "bias", "softcap"])
def test_forward_kl_without_tail_skips_vocab_pass(kernel, K, temperature, head):
    model = _Model(bias = head == "bias", softcap = 3.0 if head == "softcap" else None)
    inputs = _batch()
    teacher = _teacher(inputs, K, temperature, True)
    if K > 1:
        teacher["topk_token_ids"][..., 1] = teacher["topk_token_ids"][..., 0]
        teacher["topk_logprobs"][0, :, -1] = float("-inf")
    kw = dict(beta = 0.0, K = K, tail = False, temperature = temperature)
    _check(model, inputs, teacher, tol = kernel, **kw)
    loss, grads, calls, d = _fused_counts(model, inputs, teacher, **kw)
    assert calls == 0 and d.get("_unsloth_server_distillation_kernel_rows", 0) == 0
    assert d["_unsloth_server_distillation_shift_only_calls"] == 1


def test_forward_kl_shift_only_gates(kernel, monkeypatch):
    model = _Model()
    inputs = _batch()
    teacher = _teacher(inputs, 4, 1.0, True)
    kw = dict(beta = 0.0, K = 4, tail = False, temperature = 1.0)
    on, on_grads, _, d = _fused_counts(model, inputs, teacher, **kw)
    assert d["_unsloth_server_distillation_shift_only_calls"] == 1
    for name, value in (("tail", True), ("beta", 0.5)):
        _, _, _, d = _fused_counts(
            model,
            inputs,
            _teacher(inputs, 1 if name == "beta" else 4, 1.0, True),
            **{**kw, name: value, "K": 1 if name == "beta" else 4},
        )
        assert "_unsloth_server_distillation_shift_only_calls" not in d, name
    monkeypatch.setenv("UNSLOTH_SERVER_DISTILLATION_SHIFT_ONLY", "0")
    off, off_grads, _, d = _fused_counts(model, inputs, teacher, **kw)
    assert "_unsloth_server_distillation_shift_only_calls" not in d
    assert d["_unsloth_server_distillation_kernel_rows"] > 0
    torch.testing.assert_close(on.double(), off.double(), atol = max(kernel, 1e-6), rtol = 1e-5)
    for a, b in zip(on_grads, off_grads):
        if a is not None:
            torch.testing.assert_close(a.double(), b.double(), atol = max(kernel, 1e-6), rtol = 1e-5)
    monkeypatch.delenv("UNSLOTH_SERVER_DISTILLATION_SHIFT_ONLY")
    _, fused = _classes()
    custom = type(
        "Custom",
        (fused,),
        {
            "_compute_server_forward_kl_loss": lambda self,
            teacher_result,
            student_log_probs,
            labels: student_log_probs.exp().sum()
        },
    )
    trainer = _trainer(custom, model, teacher, **kw)
    custom.compute_loss(trainer, model, dict(inputs))
    assert "_unsloth_server_distillation_shift_only_calls" not in trainer.__dict__


def test_forward_kl_shift_only_trainable_half_head():
    model = _Model(bias = True)
    inputs = _batch()
    teacher = _teacher(inputs, 8, 1.0, True)
    kw = dict(beta = 0.0, K = 8, tail = False, temperature = 1.0)
    stock, _ = _classes()
    ref, ref_grads, _ = _run(stock, model, inputs, teacher, **kw)
    model.lm_head.to(torch.bfloat16)
    loss, grads, calls, d = _fused_counts(model, inputs, teacher, **kw)
    assert calls == 0 and d["_unsloth_server_distillation_shift_only_calls"] == 1
    torch.testing.assert_close(loss.double(), ref.double(), atol = 2e-2, rtol = 2e-2)
    names = [n for n, _ in model.named_parameters()]
    for n, a, b in zip(names, grads, ref_grads):
        cos = torch.nn.functional.cosine_similarity(
            a.double().flatten(), b.double().flatten(), dim = 0
        )
        assert cos > 0.999, (n, float(cos))


@pytest.mark.parametrize("tail", [True, False])
@pytest.mark.parametrize("beta,K", [(0.0, 1), (0.0, 8), (0.5, 1), (1.0, 1)])
@pytest.mark.parametrize("lengths", [[7, 1, 0], [7, 4, 2], [1, 0, 0], [0, 0, 1]])
def test_only_label_rows_are_scored(kernel, tail, beta, K, lengths, monkeypatch):
    model = _Model(bias = True)
    inputs = _batch(lengths = lengths, prompt_pad = [0, 2, 4])
    teacher = _teacher(inputs, K, 1.0, True)
    kw = dict(beta = beta, K = K, tail = tail, temperature = 1.0)
    _check(model, inputs, teacher, tol = kernel, **kw)
    loss, grads, _, d = _fused_counts(model, inputs, teacher, **kw)
    width = teacher["topk_token_ids"].shape[1]
    rows = 3 * (width + 4)
    expected = rows - 1 if sum(lengths) == 0 else rows - sum(lengths)
    assert d["_unsloth_server_distillation_rows_skipped"] == expected
    monkeypatch.setenv("UNSLOTH_SERVER_DISTILLATION_LABEL_ROWS", "0")
    off, off_grads, _, d = _fused_counts(model, inputs, teacher, **kw)
    assert "_unsloth_server_distillation_rows_skipped" not in d
    torch.testing.assert_close(loss.double(), off.double(), atol = kernel, rtol = kernel)
    for a, b in zip(grads, off_grads):
        assert (a is None) == (b is None)
        if a is not None:
            torch.testing.assert_close(a.double(), b.double(), atol = kernel, rtol = kernel)


@pytest.mark.parametrize(
    "beta,K,name",
    [
        (0.0, 4, "_compute_server_forward_kl_loss"),
        (0.0, 4, "_reduce_divergence_loss"),
        (0.5, 1, "_compute_server_sparse_top_1_divergence_loss"),
    ],
)
def test_label_rows_keep_masked_rows_for_overridden_loss(beta, K, name, monkeypatch):
    model = _Model()
    inputs = _batch(lengths = [7, 1, 0], prompt_pad = [0, 2, 4])
    teacher = _teacher(inputs, K, 1.0, True)
    kw = dict(beta = beta, K = K, tail = False, temperature = 1.0)
    _, fused = _classes()
    if name == "_reduce_divergence_loss":
        body = staticmethod(lambda jsd, **kwargs: jsd.sum())
    else:
        body = lambda self, teacher_result, student_log_probs, **kwargs: (
            student_log_probs.exp().sum()
        )
    custom = type("Custom", (fused,), {name: body})
    trainers = []
    on, on_grads, _ = _run(custom, model, inputs, teacher, trainers = trainers, **kw)
    assert "_unsloth_server_distillation_rows_skipped" not in trainers[0].__dict__
    monkeypatch.setenv("UNSLOTH_SERVER_DISTILLATION_LABEL_ROWS", "0")
    off, off_grads, _ = _run(custom, model, inputs, teacher, **kw)
    assert torch.equal(on, off)
    for a, b in zip(on_grads, off_grads):
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.equal(a, b)


def _support_widths(cls, model, inputs, teacher, monkeypatch, **kw):
    widths = []
    real = usd._student_support_logps

    def spy(trainer, route, hidden, ids):
        widths.append(int(ids.shape[-1]))
        return real(trainer, route, hidden, ids)

    monkeypatch.setattr(usd, "_student_support_logps", spy)
    loss, grads, _ = _run(cls, model, inputs, teacher, **kw)
    monkeypatch.setattr(usd, "_student_support_logps", real)
    return widths, loss, grads


@pytest.mark.parametrize("tail", [True, False])
@pytest.mark.parametrize("overlap", [False, True])
def test_reverse_kl_scores_only_sampled_token(kernel, tail, overlap, monkeypatch):
    model = _Model(bias = True)
    inputs = _batch(lengths = [7, 4, 2], prompt_pad = [0, 2, 4])
    teacher = _teacher(inputs, 1, 1.0, overlap)
    kw = dict(beta = 1.0, K = 1, tail = tail, temperature = 1.0)
    _check(model, inputs, teacher, tol = kernel, **kw)
    _, fused = _classes()
    widths, _, _ = _support_widths(fused, model, inputs, teacher, monkeypatch, **kw)
    assert widths == [1]
    mixed, _, _ = _support_widths(fused, model, inputs, teacher, monkeypatch, **{**kw, "beta": 0.5})
    assert mixed == [2]
    custom = type(
        "Custom",
        (fused,),
        {
            "_compute_server_sparse_top_1_divergence_loss": lambda self,
            teacher_result,
            student_log_probs,
            **kwargs: student_log_probs.exp().sum()
        },
    )
    overridden, _, _ = _support_widths(custom, model, inputs, teacher, monkeypatch, **kw)
    assert overridden == [2]


@pytest.mark.parametrize(
    "beta, trainable, expect",
    [(1.0, False, torch.float32), (1.0, True, torch.bfloat16), (0.0, False, torch.bfloat16)],
)
def test_reverse_kl_frozen_half_head_scores_fp32_rows(beta, trainable, expect, monkeypatch):
    import unsloth.models._fused_rl_logprobs as frl

    seen = []

    def spy(rows, weight, ids, **kwargs):
        seen.append(rows.dtype)
        return torch.zeros(rows.shape[0], dtype = rows.dtype) + rows.sum() * 0

    monkeypatch.setattr(frl, "_kernel", lambda: spy)
    head = torch.nn.Linear(H, V, bias = False, dtype = torch.bfloat16)
    head.weight.requires_grad_(trainable)
    trainer = SimpleNamespace(beta = beta, temperature = 1.0, loss_add_tail = True)
    hidden = torch.randn(2, 3, H, dtype = torch.bfloat16, requires_grad = True)
    ids = torch.randint(0, V, (2, 3, 1))
    usd._student_support_logps(trainer, (None, head, (None, None, None)), hidden, ids)
    assert seen == [expect]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("trainable", [False, True])
def test_shift_only_saves_native_hidden_rows(monkeypatch, dtype, trainable):
    # _GatheredLogits promotes each tile itself, so the support-shift route must not save an fp32
    # copy of every hidden row (2x the 16-bit states) for backward.
    monkeypatch.setattr(usd, "_gather_chunk", lambda n_rows, K, H: 3)
    B, T, K = 2, 5, 6
    g = torch.Generator().manual_seed(11)
    hidden = (torch.randn(B, T, H, generator = g) * 0.5).to(dtype)
    ids = torch.randint(-2, V + 2, (B, T, K), generator = g)
    ids[0, 1, 2] = ids[0, 1, 0]
    head = torch.nn.Linear(H, V, bias = True).to(dtype).requires_grad_(trainable)
    trainer = SimpleNamespace(temperature = 0.8)
    route = (None, head, (None, None, 3.0))
    upstream = torch.randn(B, T, K, generator = g)

    def run(x):
        leaf = x.detach().clone().requires_grad_(True)
        head.zero_grad(set_to_none = True)
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            out = usd._support_shift(trainer, route, leaf, ids)
        (out * upstream).sum().backward()
        grads = [p.grad for p in head.parameters()] if trainable else []
        return out.detach(), leaf.grad, grads, saved

    out, grad_h, grads, saved = run(hidden)
    assert not any(t.dtype == torch.float32 and t.shape == (B * T, H) for t in saved), [
        (t.dtype, tuple(t.shape)) for t in saved
    ]
    # Same numbers as promoting every row up front.
    ref, ref_h, ref_grads, _ = run(hidden.float())
    assert torch.equal(out, ref)
    assert torch.equal(grad_h, ref_h.to(dtype))
    for a, b in zip(grads, ref_grads):
        assert torch.equal(a, b)
