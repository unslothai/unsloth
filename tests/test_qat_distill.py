# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""QAT distillation (unsloth/models/_qat_distill.py): the teacher is the student with adapters and fake quantizers
off (the exact 16-bit base, no weight copied), and the mixed CE + KD loss matches an fp64 dense reference, with
gradient accumulation exact. CPU only: a random-init tiny Qwen3 (hidden 128, so int4 group 128 applies)."""

import copy
import math
import os
import types

import pytest
import torch

import unsloth  # noqa: F401  (patches before transformers / peft)
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

from unsloth.models import _qat_distill as qd
from unsloth.models._utils import _prepare_model_for_qat, _unsloth_pre_compute_loss

pytest.importorskip("torchao")

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _base(seed = 0, dtype = torch.bfloat16):
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size = 256,
        hidden_size = 128,
        intermediate_size = 256,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 64,
        max_position_embeddings = 64,
        tie_word_embeddings = False,
    )
    model = Qwen3ForCausalLM(config).to(dtype).eval()
    model.config._attn_implementation = "eager"
    return model


def _hidden_states_forward(model):
    """Honour UNSLOTH_RETURN_HIDDEN_STATES like Unsloth's CausalLM forward (the head input as .logits)."""

    def forward(
        self,
        input_ids = None,
        attention_mask = None,
        use_cache = None,
        **kwargs,
    ):
        return_dict = kwargs.get("return_dict")
        if return_dict is None:  # transformers' rule: the call's argument, else the config
            return_dict = getattr(self.config, "return_dict", True)
        hidden = self.model(
            input_ids = input_ids, attention_mask = attention_mask, use_cache = False, return_dict = True
        ).last_hidden_state
        keep = kwargs.get("logits_to_keep") or kwargs.get("num_logits_to_keep")
        if keep and kwargs.get("labels") is None:  # Unsloth's forward slices only without labels
            hidden = hidden[:, -keep:]
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
            out = CausalLMOutputWithPast(logits = hidden)
        else:
            out = CausalLMOutputWithPast(logits = self.lm_head(hidden))
        return out if return_dict else (out.logits,)

    model.forward = types.MethodType(forward, model)


def _student(
    scheme,
    distill = 0.5,
    seed = 0,
    dtype = torch.bfloat16,
):
    base = _base(seed, dtype)
    reference = copy.deepcopy(base)
    _hidden_states_forward(base)
    torch.manual_seed(seed + 1)
    peft = get_peft_model(
        base,
        LoraConfig(
            r = 8, lora_alpha = 16, target_modules = TARGETS, lora_dropout = 0.0, init_lora_weights = False
        ),
    )
    if distill is not None:
        qd.set_qat_distill(peft, distill)
    peft = _prepare_model_for_qat(peft, scheme)
    return peft, reference


def _quantizers(model):
    from torchao.quantization.qat.fake_quantizer import FakeQuantizerBase
    return [m for m in model.modules() if isinstance(m, FakeQuantizerBase)]


def _ids(
    rows = 2,
    cols = 12,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (rows, cols), generator = g)


@pytest.mark.parametrize("scheme", ["int4", "int8"])
def test_teacher_is_the_exact_16bit_base_and_restores(scheme):
    student, reference = _student(scheme)
    assert sum(1 for _ in _quantizers(student)) > 0
    x = _ids()
    with torch.no_grad():
        before = student(input_ids = x).logits
        base_logits = reference.lm_head(reference.model(input_ids = x).last_hidden_state)
        ptrs = {p.data_ptr() for p in student.parameters()}
        enabled = [getattr(q, "enabled", True) for q in _quantizers(student)]
        with qd.qat_teacher(student):
            teacher = student(input_ids = x).logits
            assert all(not getattr(q, "enabled", True) for q in _quantizers(student))
        after = student(input_ids = x).logits
    # Adapters and every fake quantizer off: bitwise the 16-bit base model.
    assert torch.equal(teacher, base_logits)
    assert not torch.equal(before, base_logits)
    assert torch.equal(after, before)
    assert [getattr(q, "enabled", True) for q in _quantizers(student)] == enabled
    # No weight copied or rewritten by the teacher pass.
    assert {p.data_ptr() for p in student.parameters()} == ptrs


def test_distilling_model_is_not_rounded_and_rounded_model_refuses():
    # int8 weight-only: Unsloth rounds frozen bases onto the grid in place unless the model distills.
    student, reference = _student("int8", distill = 0.5)
    assert not qd._rounded_modules(student)
    rounded, _ = _student("int8", distill = None)
    assert qd._rounded_modules(rounded)
    with pytest.raises(RuntimeError, match = "rounded onto"):
        with qd.qat_teacher(rounded):
            pass
    with pytest.raises(RuntimeError, match = "rounded onto"):
        qd.set_qat_distill(rounded, 0.5)


def test_parse():
    assert qd.parse_qat_distill(False) is None
    assert qd.parse_qat_distill(True) == {"coef": 1.0, "beta": 0.0, "temperature": 1.0}
    assert qd.parse_qat_distill(0.25)["coef"] == 0.25
    assert qd.parse_qat_distill({"beta": 0.5, "temperature": 2})["temperature"] == 2.0
    for bad in (1.5, -0.1, {"coef": 0.5, "alpha": 1}, {"temperature": 0}):
        with pytest.raises((ValueError, TypeError)):
            qd.parse_qat_distill(bad)
    os.environ[qd._ENV] = "coef=0.5,beta=0.5"
    try:
        assert qd.parse_qat_distill(None) == {"coef": 0.5, "beta": 0.5, "temperature": 1.0}
    finally:
        os.environ.pop(qd._ENV)
    assert qd.parse_qat_distill(None) is None


def _oracle(student, x, labels, divisor, coef, beta, temperature):
    """fp64 dense CE + generalized JSD, differentiable in the student (TRL GKD convention)."""
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
    try:
        hs = student(input_ids = x).logits
        with torch.no_grad(), qd.qat_teacher(student):
            ht = student(input_ids = x).logits
    finally:
        os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES")
    head = student.get_output_embeddings()
    w_s = head.weight
    fq = getattr(head, "weight_fake_quantizer", None)
    if fq is not None:
        w_s = fq(w_s)
    shifted = torch.full_like(labels, -100)
    shifted[:, :-1] = labels[:, 1:]
    keep = shifted.reshape(-1) != -100
    s = (hs.reshape(-1, hs.shape[-1]).double() @ w_s.double().t())[keep]
    t = (ht.reshape(-1, ht.shape[-1]).double() @ head.weight.double().t())[keep]
    ce = torch.nn.functional.cross_entropy(s, shifted.reshape(-1)[keep], reduction = "sum") / divisor
    s_lp = torch.log_softmax(s / temperature, -1)
    t_lp = torch.log_softmax(t / temperature, -1)
    if beta == 0:
        kd = (t_lp.exp() * (t_lp - s_lp)).sum()
    elif beta == 1:
        kd = (s_lp.exp() * (s_lp - t_lp)).sum()
    else:
        m = torch.logsumexp(torch.stack([s_lp + math.log(1 - beta), t_lp + math.log(beta)]), 0)
        kd = beta * (t_lp.exp() * (t_lp - m)).sum() + (1 - beta) * (s_lp.exp() * (s_lp - m)).sum()
    kd = kd / divisor
    return (1 - coef) * ce + coef * kd


class _Trainer:
    args = None
    accelerator = None


def _lora_grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def _zero(model):
    for p in model.parameters():
        p.grad = None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "beta,temperature,coef", [(0.0, 1.0, 0.5), (0.5, 2.0, 1.0), (1.0, 1.0, 0.3)]
)
def test_loss_and_grads_match_fp64_oracle(beta, temperature, coef, dtype):
    student, _ = _student(
        "int4", distill = {"coef": coef, "beta": beta, "temperature": temperature}, dtype = dtype
    )
    student.train()
    x = _ids(3, 12, seed = 1)
    labels = x.clone()
    labels[0, :5] = -100  # prompt mask
    labels[2, :] = -100  # fully masked row
    n = int((labels[:, 1:] != -100).sum())
    loss = qd.qat_distill_compute_loss(_Trainer(), student, {"input_ids": x, "labels": labels})
    assert qd.qat_distill_stats()["fused"] > 0
    loss.backward()
    got = _lora_grads(student)
    _zero(student)
    ref = _oracle(student, x, labels, n, coef, beta, temperature)
    ref.backward()
    want = _lora_grads(student)
    _zero(student)
    # float32: the fused loss is the oracle to fp32 rounding; bfloat16 adds the model's own backward rounding.
    loss_tol, grad_tol = (1e-5, 1e-4) if dtype == torch.float32 else (2e-3, 3e-2)
    assert abs(loss.item() - ref.item()) <= loss_tol * abs(ref.item()) + 1e-7
    num = sum(((got[k].double() - want[k].double()) ** 2).sum() for k in got) ** 0.5
    den = sum((want[k].double() ** 2).sum() for k in want) ** 0.5
    assert den > 0 and num / den < grad_tol, (num / den).item()


def test_gradient_accumulation_is_exact_with_num_items():
    student, _ = _student("int8", distill = 0.5)
    student.train()
    x = _ids(4, 10, seed = 2)
    labels = x.clone()
    labels[1, :6] = -100
    total = int((labels[:, 1:] != -100).sum())
    full = qd.qat_distill_compute_loss(
        _Trainer(), student, {"input_ids": x, "labels": labels}, num_items_in_batch = total
    )
    full.backward()
    g_full = _lora_grads(student)
    _zero(student)
    parts = sum(
        qd.qat_distill_compute_loss(
            _Trainer(),
            student,
            {"input_ids": x[i : i + 2], "labels": labels[i : i + 2]},
            num_items_in_batch = total,
        )
        for i in (0, 2)
    )
    parts.backward()
    g_parts = _lora_grads(student)
    _zero(student)
    assert abs(full.item() - parts.item()) <= 1e-4 * abs(full.item())
    # Relative to the whole gradient, not per element: a split batch runs its bf16 matmuls at another shape, and
    # on some CPUs that lands int8 fake-quantised activations one step over. CI measured 2.4e-3 (1e-7 here);
    # dividing each half by its own token count instead of num_items_in_batch gives 0.95. 3e-2 is the bf16
    # gradient tolerance of the oracle test above.
    num = sum(((g_full[k].double() - g_parts[k].double()) ** 2).sum() for k in g_full) ** 0.5
    den = sum((g_full[k].double() ** 2).sum() for k in g_full) ** 0.5
    assert den > 0 and num / den < 3e-2, (num / den).item()


def test_identity_gives_zero_kd():
    # Student == teacher (adapter B = 0 and no fake quantizer active): KD is zero, loss is the pure CE.
    student, _ = _student("int8", distill = 1.0)
    student.train()
    for name, p in student.named_parameters():
        if "lora_B" in name:
            torch.nn.init.zeros_(p)
    x = _ids(2, 12, seed = 3)
    labels = x.clone()
    if not all("enabled" in vars(q) for q in _quantizers(student)):
        pytest.skip("this torchao's quantizers have no enabled flag")
    for q in _quantizers(student):
        q.enabled = False
    try:
        kd = qd.qat_distill_compute_loss(_Trainer(), student, {"input_ids": x, "labels": labels})
        kd.backward()
    finally:
        for q in _quantizers(student):
            q.enabled = True
    assert abs(kd.item()) < 1e-6, kd.item()
    grad = max(
        p.grad.abs().max().item() for n, p in student.named_parameters() if p.grad is not None
    )
    assert grad < 1e-5, grad


def test_compute_loss_hook_routes_only_when_distilling():
    calls = []
    trainer = types.SimpleNamespace(
        args = types.SimpleNamespace(gradient_accumulation_steps = 1),
        _old_compute_loss = lambda model, inputs, *a, **k: calls.append("ce") or torch.tensor(1.0),
    )
    student, _ = _student("int8", distill = 0.5)
    student.train()
    x = _ids(2, 8)
    out = _unsloth_pre_compute_loss(trainer, student, {"input_ids": x, "labels": x.clone()})
    assert calls == [] and out.requires_grad
    student._unsloth_qat_distill = None
    _unsloth_pre_compute_loss(trainer, student, {"input_ids": x, "labels": x.clone()})
    student.eval()
    _unsloth_pre_compute_loss(trainer, student, {"input_ids": x, "labels": x.clone()})
    assert calls == ["ce", "ce"]


def test_dense_fallback_matches_fused():
    student, _ = _student("int8", distill = {"coef": 0.4, "beta": 0.5, "temperature": 1.5})
    student.train()
    x = _ids(2, 12, seed = 4)
    labels = x.clone()
    fused = qd.qat_distill_compute_loss(_Trainer(), student, {"input_ids": x, "labels": labels})
    os.environ["UNSLOTH_FUSED_LINEAR"] = "0"
    try:
        dense = qd.qat_distill_compute_loss(_Trainer(), student, {"input_ids": x, "labels": labels})
    finally:
        os.environ.pop("UNSLOTH_FUSED_LINEAR")
    assert abs(fused.item() - dense.item()) <= 2e-3 * abs(dense.item())


@pytest.mark.parametrize("fused", ["1", "0"])
@pytest.mark.parametrize("name", ["logits_to_keep", "num_logits_to_keep"])
def test_logits_slicing_arguments_do_not_reach_the_label_free_forwards(name, fused, monkeypatch):
    """A batch carrying logits_to_keep: the labelled training forward ignores it, so the QAD forwards (run
    without labels) must not slice either, or the outputs stop lining up with the shifted labels."""
    student, _ = _student("int8", distill = {"coef": 0.5, "beta": 0.0, "temperature": 1.0})
    student.train()
    monkeypatch.setenv("UNSLOTH_FUSED_LINEAR", fused)
    x = _ids(2, 12, seed = 6)
    plain = qd.qat_distill_compute_loss(_Trainer(), student, {"input_ids": x, "labels": x.clone()})
    sliced = qd.qat_distill_compute_loss(
        _Trainer(), student, {"input_ids": x, "labels": x.clone(), name: 3}
    )
    torch.testing.assert_close(sliced, plain)


@pytest.mark.parametrize("fused", ["1", "0"])
def test_return_dict_false_config_still_distills(fused, monkeypatch):
    """A config with return_dict = False makes the forwards return tuples; the QAD forwards ask for structured
    outputs, so the loss matches the default config."""
    student, _ = _student("int8", distill = {"coef": 0.5, "beta": 0.0, "temperature": 1.0})
    student.train()
    monkeypatch.setenv("UNSLOTH_FUSED_LINEAR", fused)
    x = _ids(2, 12, seed = 7)
    plain = qd.qat_distill_compute_loss(_Trainer(), student, {"input_ids": x, "labels": x.clone()})
    monkeypatch.setattr(student.config, "return_dict", False)
    tupled = qd.qat_distill_compute_loss(_Trainer(), student, {"input_ids": x, "labels": x.clone()})
    torch.testing.assert_close(tupled, plain)


def test_disabling_clears_the_stored_config():
    student, _ = _student("int8", distill = {"coef": 0.4, "beta": 0.5, "temperature": 1.5})
    assert qd.qat_distill_config(student) is not None
    assert qd.set_qat_distill(student, False) is None
    inner = student
    for _ in range(8):
        assert qd._ATTR not in inner.__dict__
        if not isinstance(getattr(inner, "model", None), torch.nn.Module):
            break
        inner = inner.model
    assert qd.qat_distill_config(student) is None


def test_dense_fallback_does_not_transform_logits_twice(monkeypatch):
    """The forward already applied the logit scale / softcapping to the logits it returns (Gemma 2 and the like):
    the dense fallback must score those logits as they are."""
    import unsloth.models.rl_replacements as rl

    student, _ = _student("int8", distill = {"coef": 0.5, "beta": 0.0, "temperature": 1.0})
    student.train()
    x = _ids(2, 12, seed = 5)
    labels = x.clone()
    monkeypatch.setattr(rl, "_unsloth_gkd_logit_transforms", lambda model: (4.0, 0.5))
    monkeypatch.setenv("UNSLOTH_FUSED_LINEAR", "0")
    # A caller left hidden-state mode on: the dense path must still score vocabulary logits.
    monkeypatch.setenv("UNSLOTH_RETURN_HIDDEN_STATES", "1")
    with torch.no_grad():
        dense = qd.qat_distill_compute_loss(_Trainer(), student, {"input_ids": x, "labels": labels})
        assert os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] == "1"
        os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0"
        s_logits = student(input_ids = x).logits
        with qd.qat_teacher(student):
            t_logits = student(input_ids = x).logits
    shifted = torch.full_like(labels, -100)
    shifted[:, :-1] = labels[:, 1:]
    divisor = (shifted != -100).sum().float()
    ce, kd = qd.dense_qat_distill_losses(s_logits, t_logits, shifted, divisor, 0.0, 1.0)
    torch.testing.assert_close(dense.float(), (0.5 * ce + 0.5 * kd).float(), rtol = 1e-4, atol = 1e-5)


def test_encoder_decoder_models_are_refused():
    import types as _types

    model = torch.nn.Linear(2, 2)
    model.config = _types.SimpleNamespace(is_encoder_decoder = True)
    with pytest.raises(ValueError, match = "encoder-decoder"):
        qd.set_qat_distill(model, 0.5)


def test_frozen_packed_expert_stacks_are_refused_before_rounding():
    """QAT rounds frozen packed 3-D MoE expert stacks in place, which would leave QAD a quantized teacher: the
    combination is refused before any stack is rounded (the weights stay 16-bit)."""
    import transformers
    from unsloth.models._utils import _prepare_model_for_qat

    torch.manual_seed(0)
    cfg = transformers.GptOssConfig(
        vocab_size = 256, hidden_size = 128, intermediate_size = 128, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32, num_local_experts = 4,
        num_experts_per_tok = 2, layer_types = ["full_attention"] * 2,
    )  # fmt: skip
    model = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype = torch.float32)
    stacks = {
        f"{n}.{a}": p
        for n, m in model.named_modules()
        for a in ("gate_up_proj", "down_proj")
        if (p := m._parameters.get(a)) is not None and p.dim() == 3
    }
    assert stacks
    originals = {k: v.detach().clone() for k, v in stacks.items()}
    for p in model.parameters():
        p.requires_grad_(False)
    qd.set_qat_distill(model, 0.5)
    with pytest.raises(ValueError, match = "expert"):
        _prepare_model_for_qat(model, "int4")
    for name, p in stacks.items():
        assert torch.equal(p.detach(), originals[name]), name


def test_parse_candidate_k():
    assert "candidate_k" not in qd.parse_qat_distill({"beta": 0.5})
    assert qd.parse_qat_distill({"candidate_k": 64})["candidate_k"] == 64
    assert "candidate_k" not in qd.parse_qat_distill({"candidate_k": None})
    for bad in (0, -3, 2.5, True):
        with pytest.raises(ValueError, match = "candidate_k"):
            qd.parse_qat_distill({"candidate_k": bad})
    os.environ[qd._ENV] = "coef=0.5,candidate_k=32"
    try:
        assert qd.parse_qat_distill(None) == {
            "coef": 0.5,
            "beta": 0.0,
            "temperature": 1.0,
            "candidate_k": 32,
        }
    finally:
        os.environ.pop(qd._ENV)


def _candidate_zoo():
    from unsloth_zoo.fused_losses import fused_linear as fl
    import inspect

    if "candidate_k" not in inspect.signature(fl.fused_linear_jsd).parameters:
        pytest.skip("this unsloth_zoo has no candidate-set fused_linear_jsd")
    return fl


@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_candidate_k_equal_to_vocab_is_the_full_kd(beta):
    fl = _candidate_zoo()
    x = _ids(2, 12, seed = 5)
    labels = x.clone()
    out = {}
    for name, candidates in (("full", False), ("cand", True)):
        student, _ = _student("int8", distill = {"coef": 0.7, "beta": beta}, dtype = torch.float32)
        student.train()
        if candidates:
            student._unsloth_qat_distill = dict(
                student._unsloth_qat_distill,
                candidate_k = student.get_output_embeddings().weight.shape[0],
            )
        before = fl.CALLS.get("jsd_candidates", 0)
        loss = qd.qat_distill_compute_loss(_Trainer(), student, {"input_ids": x, "labels": labels})
        assert fl.CALLS.get("jsd_candidates", 0) == before + int(candidates)
        loss.backward()
        out[name] = (loss.item(), _lora_grads(student))
    assert abs(out["full"][0] - out["cand"][0]) <= 1e-5 * abs(out["full"][0])
    g_full, g_cand = out["full"][1], out["cand"][1]
    num = sum(((g_full[k].double() - g_cand[k].double()) ** 2).sum() for k in g_full) ** 0.5
    den = sum((g_full[k].double() ** 2).sum() for k in g_full) ** 0.5
    assert den > 0 and num / den < 1e-4, (num / den).item()


def test_candidate_k_fused_matches_dense_fallback():
    _candidate_zoo()
    student, _ = _student(
        "int8", distill = {"coef": 1.0, "beta": 0.5, "candidate_k": 5}, dtype = torch.float32
    )
    student.train()
    x = _ids(2, 12, seed = 6)
    labels = x.clone()
    fused = qd.qat_distill_compute_loss(_Trainer(), student, {"input_ids": x, "labels": labels})
    os.environ["UNSLOTH_FUSED_LINEAR"] = "0"
    try:
        dense = qd.qat_distill_compute_loss(_Trainer(), student, {"input_ids": x, "labels": labels})
    finally:
        os.environ.pop("UNSLOTH_FUSED_LINEAR")
    full_student, _ = _student("int8", distill = {"coef": 1.0, "beta": 0.5}, dtype = torch.float32)
    full_student.train()
    full = qd.qat_distill_compute_loss(_Trainer(), full_student, {"input_ids": x, "labels": labels})
    assert abs(fused.item() - dense.item()) <= 1e-5 * abs(dense.item())
    assert abs(fused.item() - full.item()) > 1e-3 * abs(full.item())  # a different objective


def _dense_inputs(
    rows = 24,
    vocab = 96,
    dtype = torch.bfloat16,
):
    torch.manual_seed(3)
    s = (torch.randn(2, rows // 2, vocab) * 4).to(dtype).requires_grad_(True)
    t = (torch.randn(2, rows // 2, vocab) * 4).to(dtype)
    labels = torch.randint(0, vocab, (2, rows // 2))
    labels[0, ::5] = -100
    return s, t, labels


def _dense_reference(s, t, labels, divisor, beta, temperature, scale, softcap, candidate_k):
    """The unchunked formula (the fallback before row chunking), in float64."""
    keep = labels.reshape(-1) != -100
    vocab = s.shape[-1]
    s = s.reshape(-1, vocab)[keep].double() * scale
    t = t.reshape(-1, vocab)[keep].double() * scale
    if softcap:
        s, t = softcap * torch.tanh(s / softcap), softcap * torch.tanh(t / softcap)
    ce = torch.nn.functional.cross_entropy(s, labels.reshape(-1)[keep], reduction = "sum")
    s, t = s / temperature, t / temperature
    if candidate_k is not None:
        ids = t.topk(candidate_k, dim = -1).indices
        s, t = s.gather(-1, ids), t.gather(-1, ids)
    s_lp, t_lp = torch.log_softmax(s, -1), torch.log_softmax(t, -1)
    if beta == 0:
        kd = (t_lp.exp() * (t_lp - s_lp)).sum()
    elif beta == 1:
        kd = (s_lp.exp() * (s_lp - t_lp)).sum()
    else:
        m = torch.logsumexp(torch.stack([s_lp + math.log(1 - beta), t_lp + math.log(beta)]), 0)
        kd = beta * (t_lp.exp() * (t_lp - m)).sum() + (1 - beta) * (s_lp.exp() * (s_lp - m)).sum()
    divisor = divisor.double()
    return ce / divisor, kd / divisor


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("candidate_k", [None, 8])
def test_dense_fallback_row_chunks_match_the_unchunked_formula(beta, candidate_k, monkeypatch):
    """Several row chunks (forced small) give the same CE, KD and student gradient as the float64 formula."""
    if hasattr(qd, "_DENSE_CHUNK_ELEMENTS"):
        monkeypatch.setattr(
            qd, "_DENSE_CHUNK_ELEMENTS", 5 * 96
        )  # 5 rows per chunk, a ragged last chunk
    s, t, labels = _dense_inputs(dtype = torch.float32)
    divisor = torch.tensor(17.0)
    args = (beta, 2.0)
    extra = dict(scale = 0.5, softcap = 30.0, candidate_k = candidate_k)
    ce, kd = qd.dense_qat_distill_losses(s, t, labels, divisor, *args, **extra)
    (0.3 * ce + 0.7 * kd).backward()
    s_ref = s.detach().clone().requires_grad_(True)
    ce_ref, kd_ref = _dense_reference(s_ref, t, labels, divisor, *args, **extra)
    (0.3 * ce_ref + 0.7 * kd_ref).backward()
    torch.testing.assert_close(ce.double(), ce_ref.double(), rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(kd.double(), kd_ref.double(), rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(s.grad, s_ref.grad, rtol = 1e-4, atol = 1e-7)


def _graph_saved_bytes(roots, exclude):
    """Bytes of the distinct tensors the autograd graph behind `roots` saved for backward (inputs excluded)."""
    seen, storages, stack = set(), {}, [r.grad_fn for r in roots if r.grad_fn is not None]
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        tensors = []
        for name in dir(node):
            if name.startswith("_saved_"):
                try:
                    value = getattr(node, name)
                except Exception:
                    continue
                tensors += [
                    v
                    for v in (value if isinstance(value, (tuple, list)) else (value,))
                    if torch.is_tensor(v)
                ]
        try:
            tensors += [
                v for v in node.saved_tensors if torch.is_tensor(v)
            ]  # custom autograd.Function
        except Exception:
            pass
        for v in tensors:
            ptr = v.untyped_storage().data_ptr()
            if ptr not in exclude:
                storages[ptr] = v.untyped_storage().nbytes()
        stack += [n for n, _ in node.next_functions]
    return sum(storages.values())


def test_dense_fallback_saves_no_float32_logits_copy():
    """Flip test: the unchunked fallback's autograd graph kept several float32 [tokens, V] copies of the logits
    (upcast, log-softmax planes, exp) until backward; the row-chunked one keeps two gradients in the logits dtype."""
    s, t, labels = _dense_inputs(rows = 64, vocab = 512)
    ce, kd = qd.dense_qat_distill_losses(s, t, labels, torch.tensor(1.0), 0.5, 1.0)
    exclude = {s.untyped_storage().data_ptr(), t.untyped_storage().data_ptr()}
    saved = _graph_saved_bytes((ce, kd), exclude)
    logits_bytes = s.numel() * s.element_size()
    assert (
        saved <= 2 * logits_bytes + 4096
    ), f"{saved} bytes saved for backward, logits are {logits_bytes}"
    (ce + kd).backward()
    assert torch.isfinite(s.grad).all() and s.grad.dtype == s.dtype


def test_dense_fallback_without_labelled_tokens_is_zero():
    s, t, labels = _dense_inputs()
    labels.fill_(-100)
    ce, kd = qd.dense_qat_distill_losses(s, t, labels, torch.tensor(1.0), 0.0, 1.0)
    (ce + kd).backward()
    assert ce.item() == 0.0 and kd.item() == 0.0 and not s.grad.any()


def test_dense_fallback_pure_kd_keeps_one_gradient():
    """coef 1 (the default) backpropagates KD only: no CE gradient is stored, and the KD gradient is unchanged."""
    s, t, labels = _dense_inputs(rows = 64, vocab = 512)
    ce, kd = qd.dense_qat_distill_losses(s, t, labels, torch.tensor(3.0), 0.5, 1.0, ce_grad = False)
    saved = _graph_saved_bytes(
        (kd,), {s.untyped_storage().data_ptr(), t.untyped_storage().data_ptr()}
    )
    assert saved <= s.numel() * s.element_size() + 4096
    assert not ce.requires_grad
    kd.backward()
    s_ref = s.detach().clone().requires_grad_(True)
    ce_ref, kd_ref = qd.dense_qat_distill_losses(s_ref, t, labels, torch.tensor(3.0), 0.5, 1.0)
    kd_ref.backward()
    assert ce.item() == ce_ref.item() and kd.item() == kd_ref.item()
    assert torch.equal(s.grad, s_ref.grad)


@pytest.mark.parametrize("coef", [1.0, 0.5])
def test_fused_pure_kd_builds_no_ce_gradient(coef, monkeypatch):
    """The fused CE takes its gradient in forward. coef 1 (the default) only logs CE, so it runs without grad:
    same loss, logged CE / KD and LoRA grads as the grad-on call, which a mixed coef still makes."""
    from unsloth_zoo.fused_losses import fused_linear as fl

    real, modes = fl.fused_linear_cross_entropy, []

    def recording(*args, **kwargs):
        modes.append(torch.is_grad_enabled())
        return real(*args, **kwargs)

    x = _ids(3, 12, seed = 2)
    labels = x.clone()
    labels[0, :4] = -100
    runs = {}
    for arm in ("grad_on", "patched"):
        student, _ = _student(
            "int8", distill = {"coef": coef, "beta": 0.0, "temperature": 1.0}, seed = 3
        )
        student.train()
        if arm == "grad_on":
            # The pre-change behaviour: CE always under grad.
            monkeypatch.setattr(
                fl, "fused_linear_cross_entropy", lambda *a, **k: torch.enable_grad()(real)(*a, **k)
            )
        else:
            monkeypatch.setattr(fl, "fused_linear_cross_entropy", recording)
        loss = qd.qat_distill_compute_loss(_Trainer(), student, {"input_ids": x, "labels": labels})
        stats = qd.qat_distill_stats()
        loss.backward()
        runs[arm] = (loss.detach(), stats["last_ce"], stats["last_kd"], _lora_grads(student))
    assert modes == [coef < 1.0]
    (l0, ce0, kd0, g0), (l1, ce1, kd1, g1) = runs["grad_on"], runs["patched"]
    assert torch.equal(l0, l1) and torch.equal(ce0, ce1) and torch.equal(kd0, kd1)
    assert ce1.item() > 0
    assert g0.keys() == g1.keys() and all(torch.equal(g0[k], g1[k]) for k in g0)


def test_dense_fallback_float16_small_gradients_survive_loss_scaling():
    """float16 logits: gradients below float16's range must reach the student once the loss scale is applied, as on the
    unchunked float32 graph (a float16 copy stored before backward would flush them to zero)."""
    vocab, scale = 65536, 2.0**16
    s = torch.zeros(1, 1, vocab, dtype = torch.float16, requires_grad = True)
    t = torch.zeros(1, 1, vocab, dtype = torch.float16)
    t[0, 0, 0] = 1e-2
    labels = torch.zeros(1, 1, dtype = torch.long)
    _, kd = qd.dense_qat_distill_losses(s, t, labels, torch.tensor(1.0), 0.0, 1.0)
    (kd * scale).backward()
    s_ref = s.detach().clone().requires_grad_(True)
    _, kd_ref = qd._dense_row_losses(s_ref[0], t[0], labels[0], 0.0, 1.0, 1.0, 0.0, None)
    (kd_ref * scale).backward()
    assert s_ref.grad[0, 0, 1:].ne(0).all()
    assert torch.equal(s.grad, s_ref.grad)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("ce_grad", [False, True])
def test_dense_fallback_candidate_k_saves_only_candidate_gradients(dtype, ce_grad, monkeypatch):
    """Flip test: with candidate_k the KD gradient is zero off the teacher's top-K ids, so the dense fallback keeps
    only the [rows, K] candidate gradients (+ ids) for backward, not a [rows, V] plane; the result still matches the
    float64 formula, ties included."""
    monkeypatch.setattr(qd, "_DENSE_CHUNK_ELEMENTS", 5 * 512)  # several chunks, a ragged last one
    s, t, labels = _dense_inputs(rows = 64, vocab = 512, dtype = dtype)
    t[0, 0, :3] = 50.0  # tied top teacher logits
    k, divisor = 8, torch.tensor(7.0)
    ce, kd = qd.dense_qat_distill_losses(
        s, t, labels, divisor, 0.5, 2.0, candidate_k = k, ce_grad = ce_grad
    )
    exclude = {s.untyped_storage().data_ptr(), t.untyped_storage().data_ptr()}
    saved = _graph_saved_bytes((ce, kd), exclude)
    logits_bytes = s.numel() * s.element_size()
    g_bytes = s.numel() * (2 if dtype == torch.bfloat16 else 4)
    allowed = (g_bytes if ce_grad else 0) + g_bytes // 8 + 4096
    assert saved <= allowed, f"{saved} bytes saved for backward, logits are {logits_bytes}"
    loss = (0.3 * ce + 0.7 * kd) if ce_grad else kd
    (loss * 1024.0).backward()
    s_ref = s.detach().double().requires_grad_(True)
    ce_ref, kd_ref = _dense_reference(s_ref, t.double(), labels, divisor, 0.5, 2.0, 1.0, 0.0, k)
    loss_ref = (0.3 * ce_ref + 0.7 * kd_ref) if ce_grad else kd_ref
    (loss_ref * 1024.0).backward()
    tol = dict(rtol = 1e-4, atol = 1e-5) if dtype == torch.float32 else dict(rtol = 2e-2, atol = 2e-2)
    torch.testing.assert_close(kd.double(), kd_ref, **tol)
    torch.testing.assert_close(s.grad.double(), s_ref.grad, **tol)
