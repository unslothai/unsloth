# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import importlib
import math
import importlib.util
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
MODULE_PY = ROOT / "unsloth" / "models" / "_async_distill_fused_jsd.py"
RL_PY = ROOT / "unsloth" / "models" / "rl.py"
REAL = "trl.experimental.async_distillation.async_distillation_trainer"

TRL_SOURCE = """import torch
import torch.nn.functional as F
import torch.utils.checkpoint  # noqa: F401  the TRL copy calls torch.utils.checkpoint.checkpoint

def _add_tail_bucket(log_probs, valid_mask):
    log_sum = torch.logsumexp(log_probs, dim=-1, keepdim=True)
    log_sum = torch.clamp(log_sum, max=-1e-7)  # ensure sum < 1
    tail = torch.log(-torch.expm1(log_sum))  # log(1 - exp(log_sum))
    tail_mask = torch.ones_like(valid_mask[..., :1], dtype=torch.bool)
    return torch.cat([log_probs, tail], dim=-1), torch.cat([valid_mask, tail_mask], dim=-1)


def _jsd_divergence(student_log_probs, teacher_log_probs, beta, support_mask):
    safe_student = torch.where(support_mask, student_log_probs, torch.zeros_like(student_log_probs))
    safe_teacher = torch.where(support_mask, teacher_log_probs, torch.zeros_like(teacher_log_probs))
    student_probs = torch.where(support_mask, student_log_probs.exp(), torch.zeros_like(student_log_probs))
    teacher_probs = torch.where(support_mask, teacher_log_probs.exp(), torch.zeros_like(teacher_log_probs))

    if beta == 0:
        return torch.nan_to_num(teacher_probs * (safe_teacher - safe_student), nan=0.0)
    elif beta == 1:
        return torch.nan_to_num(student_probs * (safe_student - safe_teacher), nan=0.0)
    else:
        beta_t = torch.tensor(beta, dtype=student_log_probs.dtype, device=student_log_probs.device)
        tiny = torch.finfo(student_probs.dtype).tiny
        mixture_probs = (1 - beta_t) * student_probs + beta_t * teacher_probs
        safe_mixture = torch.where(
            support_mask, torch.log(mixture_probs.clamp_min(tiny)), torch.zeros_like(student_log_probs)
        )
        kl_teacher = torch.nan_to_num(teacher_probs * (safe_teacher - safe_mixture), nan=0.0)
        kl_student = torch.nan_to_num(student_probs * (safe_student - safe_mixture), nan=0.0)
        return beta_t * kl_teacher + (1 - beta_t) * kl_student


def _jsd_loss_chunk(
    hidden_chunk: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None,
    logit_scale: float,
    final_logit_softcapping: float | None,
    target_ids_chunk: torch.Tensor,
    teacher_logps_chunk: torch.Tensor,
    candidate_mask_chunk: torch.Tensor,
    beta: float,
    temperature: float,
    add_tail_bucket: bool,
    teacher_id_idx_chunk: torch.Tensor | None,
    num_teachers: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = hidden_chunk.float() @ lm_head_weight.float().t()
    if lm_head_bias is not None:
        logits = logits + lm_head_bias.float()
    if logit_scale != 1.0:
        logits = logits * logit_scale
    if final_logit_softcapping is not None:
        logits = final_logit_softcapping * torch.tanh(logits / final_logit_softcapping)
    logits = logits / temperature

    student_log_probs_full = F.log_softmax(logits, dim=-1)
    neg_inf = torch.full((), float("-inf"), dtype=student_log_probs_full.dtype, device=student_log_probs_full.device)
    student_support_logps = student_log_probs_full.gather(-1, target_ids_chunk.clamp_min(0))
    student_support_logps = torch.where(candidate_mask_chunk, student_support_logps, neg_inf)
    teacher_support_logps = torch.where(candidate_mask_chunk, teacher_logps_chunk, neg_inf)

    if add_tail_bucket:
        student_log_probs, support_mask = _add_tail_bucket(student_support_logps, candidate_mask_chunk)
        teacher_log_probs, _ = _add_tail_bucket(teacher_support_logps, candidate_mask_chunk)
    else:
        student_log_probs = student_support_logps - torch.logsumexp(student_support_logps, dim=-1, keepdim=True)
        teacher_log_probs = teacher_support_logps - torch.logsumexp(teacher_support_logps, dim=-1, keepdim=True)
        support_mask = candidate_mask_chunk

    jsd = _jsd_divergence(student_log_probs, teacher_log_probs, beta=beta, support_mask=support_mask)
    chunk_loss = jsd.sum()

    with torch.no_grad():
        per_token_jsd = jsd.sum(dim=-1)
        chunk_jsd_sum = per_token_jsd.sum()

        student_probs_full = student_log_probs_full.exp()
        per_token_entropy = -(student_probs_full * student_log_probs_full).sum(dim=-1)
        chunk_entropy_sum = per_token_entropy.sum()

        safe_teacher_log_probs = torch.where(support_mask, teacher_log_probs, torch.zeros_like(teacher_log_probs))
        teacher_probs = torch.where(support_mask, teacher_log_probs.exp(), torch.zeros_like(teacher_log_probs))
        per_token_teacher_entropy = torch.nan_to_num(-(teacher_probs * safe_teacher_log_probs).sum(dim=-1), nan=0.0)
        chunk_teacher_entropy_sum = per_token_teacher_entropy.sum()

        chunk_per_teacher_stats = jsd.new_zeros(3 * num_teachers)
        if teacher_id_idx_chunk is not None:
            stats = []
            for idx in range(num_teachers):
                teacher_mask = teacher_id_idx_chunk == idx
                stats.append(teacher_mask.sum().float())
                stats.append(per_token_jsd[teacher_mask].sum())
                stats.append(per_token_teacher_entropy[teacher_mask].sum())
            chunk_per_teacher_stats = torch.stack(stats)

    return chunk_loss, chunk_jsd_sum, chunk_entropy_sum, chunk_teacher_entropy_sum, chunk_per_teacher_stats


def _chunked_jsd_loss(
    hidden_valid: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None,
    logit_scale: float,
    final_logit_softcapping: float | None,
    target_ids: torch.Tensor,
    teacher_target_logps: torch.Tensor,
    valid_candidate_mask: torch.Tensor,
    beta: float,
    temperature: float,
    add_tail_bucket: bool,
    teacher_id_idx: torch.Tensor | None,
    num_teachers: int,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    loss = hidden_valid.new_zeros(())
    jsd_sum = hidden_valid.new_zeros(())
    entropy_sum = hidden_valid.new_zeros(())
    teacher_entropy_sum = hidden_valid.new_zeros(())
    per_teacher_stats = hidden_valid.new_zeros(3 * num_teachers)
    for start in range(0, hidden_valid.size(0), chunk_size):
        end = start + chunk_size
        chunk_loss, chunk_jsd_sum, chunk_entropy_sum, chunk_teacher_entropy_sum, chunk_per_teacher_stats = (
            torch.utils.checkpoint.checkpoint(
                _jsd_loss_chunk,
                hidden_valid[start:end],
                lm_head_weight,
                lm_head_bias,
                logit_scale,
                final_logit_softcapping,
                target_ids[start:end],
                teacher_target_logps[start:end],
                valid_candidate_mask[start:end],
                beta,
                temperature,
                add_tail_bucket,
                teacher_id_idx[start:end] if teacher_id_idx is not None else None,
                num_teachers,
                use_reentrant=False,
            )
        )
        loss = loss + chunk_loss
        jsd_sum = jsd_sum + chunk_jsd_sum
        entropy_sum = entropy_sum + chunk_entropy_sum
        teacher_entropy_sum = teacher_entropy_sum + chunk_teacher_entropy_sum
        per_teacher_stats = per_teacher_stats + chunk_per_teacher_stats
    return loss, jsd_sum, entropy_sum, teacher_entropy_sum, per_teacher_stats
"""


def _load_fused():
    assert MODULE_PY.is_file(), "unsloth/models/_async_distill_fused_jsd.py is missing"
    spec = importlib.util.spec_from_file_location(
        "_unsloth_async_distill_fused_jsd_test", MODULE_PY
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_zoo_kernel():
    try:
        spec = importlib.util.find_spec("unsloth_zoo")
    except (ImportError, ValueError):
        spec = None
    if spec is None or not spec.submodule_search_locations:
        pytest.skip(reason = "unsloth_zoo not installed")
    zoo = Path(list(spec.submodule_search_locations)[0])
    if not (zoo / "fused_losses" / "fused_linear.py").is_file():
        pytest.skip(reason = "unsloth_zoo has no fused_losses/fused_linear.py")
    names = (
        "unsloth_zoo",
        "unsloth_zoo.fused_losses",
        "unsloth_zoo.rocm_build",
        "unsloth_zoo.fused_losses.fused_linear",
    )
    if "unsloth_zoo" in sys.modules:
        module = importlib.import_module("unsloth_zoo.fused_losses.fused_linear")
    else:
        saved = {name: sys.modules.get(name) for name in names}
        try:
            for name, path in (
                ("unsloth_zoo", zoo),
                ("unsloth_zoo.fused_losses", zoo / "fused_losses"),
            ):
                package = types.ModuleType(name)
                package.__path__ = [str(path)]
                sys.modules[name] = package
            module = importlib.import_module("unsloth_zoo.fused_losses.fused_linear")
        finally:
            for name, value in saved.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value
    kernel = getattr(module, "fused_linear_logprobs", None)
    import inspect

    if kernel is None or "score_ids" not in inspect.signature(kernel).parameters:
        pytest.skip(reason = "unsloth_zoo fused_linear_logprobs predates score_ids")
    return kernel


@pytest.fixture(scope = "module")
def zoo_kernel():
    return _load_zoo_kernel()


def _trl_copy(
    tmp_path,
    name,
    source = TRL_SOURCE,
):
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding = "utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # Dynamo imports a traced function's module by name
    spec.loader.exec_module(module)
    return module


def _patched(
    tmp_path,
    kernel,
    name = "fake_trl_head",
):
    fused = _load_fused()
    fused._kernel = lambda: kernel
    module = _trl_copy(tmp_path, name)
    messages = []
    assert fused.patch_async_distill_fused_jsd(module, messages.append), messages
    assert module._chunked_jsd_loss._unsloth_fused_jsd and messages == []
    return fused, module


def _inputs(
    n = 70,
    hidden = 24,
    vocab = 61,
    k = 6,
    seed = 0,
    head_grad = False,
    bias = False,
    teachers = 1,
):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(n, hidden, generator = g, dtype = torch.float64) * 1.5
    w = torch.randn(vocab, hidden, generator = g, dtype = torch.float64) * 0.4
    b = torch.randn(vocab, generator = g, dtype = torch.float64) if bias else None
    ids = torch.randint(0, vocab, (n, k), generator = g)
    ids[::5, -1] = -1
    ids[1::9, 1] = ids[1::9, 0]
    t = torch.log_softmax(torch.randn(n, vocab, generator = g, dtype = torch.float64) * 2, -1)
    t = t.gather(-1, ids.clamp_min(0))
    t = torch.where(ids >= 0, t, torch.full_like(t, float("-inf")))
    mask = ids >= 0
    mask[1::9, 1] = False
    who = torch.randint(0, teachers, (n,), generator = g) if teachers > 1 else None
    return dict(
        h = h, w = w, b = b, ids = ids, t = t, mask = mask, who = who, teachers = teachers, head_grad = head_grad
    )


def _run(
    module,
    case,
    dtype,
    beta,
    tail,
    scale = 1.0,
    softcap = None,
    temperature = 1.0,
    chunk = 16,
):
    h = case["h"].to(dtype).requires_grad_(True)
    w = torch.nn.Parameter(case["w"].to(dtype), requires_grad = case["head_grad"])
    b = (
        torch.nn.Parameter(case["b"].to(dtype), requires_grad = case["head_grad"])
        if case["b"] is not None
        else None
    )
    out = module._chunked_jsd_loss(
        h,
        w,
        b,
        scale,
        softcap,
        case["ids"],
        case["t"].to(dtype),
        case["mask"],
        beta,
        temperature,
        tail,
        case["who"],
        case["teachers"],
        chunk,
    )
    out[0].backward()
    return out, h.grad, w.grad, (b.grad if b is not None else None)


def _rel(a, b):
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


CASES = [
    (0.0, True, 1.0, None, 1.0, False, False, 1),
    (0.0, False, 1.0, None, 1.0, True, True, 1),
    (0.5, True, 0.7, 4.0, 0.9, True, False, 2),
    (0.5, False, 1.0, None, 1.3, False, True, 1),
    (1.0, True, 1.0, 3.0, 1.0, False, False, 3),
    (1.0, False, 1.25, None, 0.8, True, False, 1),
]


@pytest.mark.parametrize(
    "beta, tail, scale, softcap, temperature, head_grad, bias, teachers", CASES
)
def test_fused_matches_trl_chunked_loss_and_fp64_oracle(
    tmp_path, zoo_kernel, beta, tail, scale, softcap, temperature, head_grad, bias, teachers
):
    stock = _trl_copy(tmp_path, "fake_trl_stock")
    fused, head = _patched(tmp_path, zoo_kernel)
    case = _inputs(
        seed = int(beta * 10) + 3 * teachers, head_grad = head_grad, bias = bias, teachers = teachers
    )
    kw = dict(beta = beta, tail = tail, scale = scale, softcap = softcap, temperature = temperature)
    want = _run(stock, case, torch.float32, **kw)
    got = _run(head, case, torch.float32, **kw)
    oracle = _run(stock, case, torch.float64, **kw)
    assert fused.ASYNC_DISTILL_FUSED_JSD_CALLS == {"fused": 1, "stock": 0}
    for name, a, b, exact in zip(
        ("loss", "jsd", "entropy", "teacher_entropy", "per_teacher"), got[0], want[0], oracle[0]
    ):
        assert a.dtype == b.dtype == torch.float32, name
        assert a.shape == b.shape, name
        torch.testing.assert_close(a, b, rtol = 2e-5, atol = 2e-5, msg = name)
        if exact.abs().max() > 0:
            assert _rel(a, exact) <= max(2 * _rel(b, exact), 1e-5), name
    grads = [("hidden", got[1], want[1], oracle[1])]
    if head_grad:
        grads.append(("weight", got[2], want[2], oracle[2]))
        if bias:
            grads.append(("bias", got[3], want[3], oracle[3]))
    for name, a, b, exact in grads:
        assert a.dtype == b.dtype, name
        assert _rel(a, b) < 1e-4, (name, _rel(a, b))
        assert _rel(a, exact) <= max(2 * _rel(b, exact), 1e-5), (
            name,
            _rel(a, exact),
            _rel(b, exact),
        )


@pytest.mark.parametrize("tail", [False, True])
def test_entropy_metric_rides_the_score_pass(tmp_path, zoo_kernel, monkeypatch, tail):
    import inspect

    if "return_score_entropy" not in inspect.signature(zoo_kernel).parameters:
        pytest.skip(reason = "unsloth_zoo fused_linear_logprobs predates return_score_entropy")
    calls = zoo_kernel.__globals__["CALLS"]
    case = _inputs(seed = 11, head_grad = True, bias = True)
    kw = dict(beta = 0.5, tail = tail, scale = 0.9, softcap = 4.0, temperature = 0.8)
    results = {}
    for join in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_ASYNC_DISTILL_JOIN_ENTROPY", join)
        _, head = _patched(tmp_path, zoo_kernel, name = f"fake_trl_join_{join}_{int(tail)}")
        before = calls["logprobs"]
        results[join] = _run(head, case, torch.float32, **kw)
        # The separate metric pass is the only plain log-prob call: joined, it is gone.
        assert calls["logprobs"] - before == (0 if join == "1" else 1), join
    stock = _trl_copy(tmp_path, f"fake_trl_join_stock_{int(tail)}")
    oracle = _run(stock, case, torch.float64, **kw)
    joined, separate = results["1"], results["0"]
    for name, a, b in zip(
        ("loss", "jsd", "teacher_entropy", "per_teacher"),
        (joined[0][i] for i in (0, 1, 3, 4)),
        (separate[0][i] for i in (0, 1, 3, 4)),
    ):
        assert torch.equal(a, b), name
    torch.testing.assert_close(joined[0][2], separate[0][2], rtol = 2e-5, atol = 2e-5)
    assert _rel(joined[0][2], oracle[0][2]) < 1e-5
    for a, b in zip(joined[1:], separate[1:]):
        assert torch.equal(a, b), _rel(a, b)
    # A row without a valid candidate is skipped by the score pass: that batch keeps the separate metric pass.
    case["ids"][3] = -1
    case["mask"][3] = False
    case["t"][3] = float("-inf")
    monkeypatch.setenv("UNSLOTH_ASYNC_DISTILL_JOIN_ENTROPY", "1")
    _, head = _patched(tmp_path, zoo_kernel, name = f"fake_trl_join_empty_{int(tail)}")
    before = calls["logprobs"]
    _run(head, case, torch.float32, **kw)
    assert calls["logprobs"] - before == 1


@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_confident_student_tail_matches_fp64(tmp_path, zoo_kernel, beta):
    # The candidates hold all but 5e-11 .. 2e-4 of the student's mass: TRL's fp32 log(1 - sum p) cancels.
    import inspect

    if "return_score_tail" not in inspect.signature(zoo_kernel).parameters:
        pytest.skip(reason = "unsloth_zoo fused_linear_logprobs predates return_score_tail")
    stock = _trl_copy(tmp_path, "fake_trl_stock")
    fused, head = _patched(tmp_path, zoo_kernel)
    case = _inputs(n = 40, seed = 5)
    h, w = case["h"], case["w"].clone()
    k = case["ids"].shape[-1]
    w[: h.shape[0]] += h * 24.0 / h.norm(dim = -1, keepdim = True) ** 2  # row r's top id is r
    ids = (h @ w.t()).topk(k, -1).indices
    t = torch.log_softmax(
        torch.randn(ids.shape, generator = torch.Generator().manual_seed(1), dtype = torch.float64), -1
    ) + math.log(0.95)
    case.update(w = w, ids = ids, t = t, mask = torch.ones_like(ids, dtype = torch.bool))
    tail = torch.log_softmax(h @ w.t(), -1).scatter(-1, ids, float("-inf")).logsumexp(-1).exp()
    assert 1e-12 < float(tail.min()) and float(tail.max()) < 1e-3, (tail.min(), tail.max())
    # fp64 oracle: TRL's loss with an fp64 head matmul and without its 1 - 1e-7 clamp (fp64 resolves these tails).
    source = TRL_SOURCE.replace("max=-1e-7", "max=-1e-300")
    source = source.replace(
        "hidden_chunk.float() @ lm_head_weight.float().t()", "hidden_chunk @ lm_head_weight.t()"
    )
    assert source.count("-1e-300") == 1 and "hidden_chunk @ lm_head_weight.t()" in source
    exact = _trl_copy(tmp_path, "fake_trl_fp64", source)
    kw = dict(beta = beta, tail = True)
    want = _run(stock, case, torch.float32, **kw)
    got = _run(head, case, torch.float32, **kw)
    oracle = _run(exact, case, torch.float64, **kw)
    assert fused.ASYNC_DISTILL_FUSED_JSD_CALLS == {"fused": 1, "stock": 0}
    print(
        "loss",
        _rel(got[0][0], oracle[0][0]),
        _rel(want[0][0], oracle[0][0]),
        "grad",
        _rel(got[1], oracle[1]),
        _rel(want[1], oracle[1]),
    )
    assert _rel(got[0][0], oracle[0][0]) < 1e-5, _rel(got[0][0], oracle[0][0])
    assert _rel(got[1], oracle[1]) < 1e-4, (_rel(got[1], oracle[1]), _rel(want[1], oracle[1]))


@pytest.mark.parametrize("k", [1, 2])
def test_confident_teacher_tail_keeps_trl_floor(tmp_path, zoo_kernel, k):
    # A teacher logprob of 0.0 (or a support summing to 1) gets TRL's 1e-7 tail floor, not fp32 tiny.
    import inspect

    if "return_score_tail" not in inspect.signature(zoo_kernel).parameters:
        pytest.skip(reason = "unsloth_zoo fused_linear_logprobs predates return_score_tail")
    stock = _trl_copy(tmp_path, "fake_trl_stock")
    fused, head = _patched(tmp_path, zoo_kernel)
    case = _inputs(n = 40, k = 2, seed = 7)
    ids = case["ids"][:, :k].clone()
    ids[ids < 0] = 3
    if k == 2:
        ids[:, 1] = (ids[:, 0] + 1) % case["w"].shape[0]
    t = torch.full(ids.shape, -math.log(k), dtype = torch.float64)
    case.update(ids = ids, t = t, mask = torch.ones_like(ids, dtype = torch.bool))
    kw = dict(beta = 1.0, tail = True)
    want = _run(stock, case, torch.float32, **kw)
    got = _run(head, case, torch.float32, **kw)
    assert fused.ASYNC_DISTILL_FUSED_JSD_CALLS == {"fused": 1, "stock": 0}
    assert _rel(got[0][0], want[0][0]) < 1e-4, (float(got[0][0]), float(want[0][0]))
    assert _rel(got[1], want[1]) < 1e-4, _rel(got[1], want[1])


def test_kill_switch_and_unsupported_inputs_run_trl_bitwise(tmp_path, zoo_kernel, monkeypatch):
    stock = _trl_copy(tmp_path, "fake_trl_stock")
    fused, head = _patched(tmp_path, zoo_kernel)
    case = _inputs(seed = 11, head_grad = True)
    kw = dict(beta = 0.5, tail = True)
    monkeypatch.setenv("UNSLOTH_ASYNC_DISTILL_FUSED_JSD", "0")
    got = _run(head, case, torch.float32, **kw)
    want = _run(stock, case, torch.float32, **kw)
    assert fused.ASYNC_DISTILL_FUSED_JSD_CALLS == {"fused": 0, "stock": 1}
    for a, b in zip((*got[0], got[1], got[2]), (*want[0], want[1], want[2])):
        assert torch.equal(a, b), _rel(a, b)
    monkeypatch.delenv("UNSLOTH_ASYNC_DISTILL_FUSED_JSD")
    _run(head, case, torch.float64, **kw)
    _run(head, case, torch.float32, **kw, scale = 0.0)
    _run(head, case, torch.float32, **kw, softcap = 0.0)
    _run(head, case, torch.bfloat16, **kw)
    assert fused.ASYNC_DISTILL_FUSED_JSD_CALLS == {"fused": 0, "stock": 5}
    _run(head, case, torch.float32, **kw)
    assert fused.ASYNC_DISTILL_FUSED_JSD_CALLS == {"fused": 1, "stock": 5}


def test_bf16_head_needs_full_vocab_fp32_logits():
    fused = _load_fused()
    weight = types.SimpleNamespace(dtype = torch.bfloat16, device = torch.device("cuda", 0))
    for mode, expected in (((True, False), True), ((False, True), False), ((False, False), False)):
        kernel = types.SimpleNamespace(
            __globals__ = {"_logits_mode": lambda device, dtype, m = mode: m}
        )
        assert fused._fp32_logits(kernel, weight) is expected, mode
    kernel = types.SimpleNamespace(
        __globals__ = {"_logits_mode": lambda device, dtype: (True, False), "_RECOMPUTE_FP32": False}
    )
    assert fused._fp32_logits(kernel, weight) is False


def test_out_of_vocab_id_keeps_trl_error(tmp_path, zoo_kernel):
    fused, head = _patched(tmp_path, zoo_kernel)
    case = _inputs(seed = 5)
    case["ids"][3, 0] = case["w"].shape[0] + 2
    with pytest.raises(RuntimeError):
        _run(head, case, torch.float32, beta = 0.0, tail = True)
    assert fused.ASYNC_DISTILL_FUSED_JSD_CALLS == {"fused": 0, "stock": 1}


def test_changed_trl_loss_is_left_alone(tmp_path):
    fused = _load_fused()
    source = TRL_SOURCE.replace("per_token_entropy.sum()", "per_token_entropy.mean()")
    assert source != TRL_SOURCE
    module = _trl_copy(tmp_path, "fake_trl_changed", source)
    original = module._chunked_jsd_loss
    messages = []
    assert not fused.patch_async_distill_fused_jsd(module, messages.append)
    assert (
        module._chunked_jsd_loss is original
        and len(messages) == 1
        and "_jsd_loss_chunk changed" in messages[0]
    )


def test_digest_ignores_docstrings_comments_and_the_head_matmul_wrapper(tmp_path):
    fused = _load_fused()
    source = TRL_SOURCE.replace(
        "    loss = hidden_valid.new_zeros(())\n",
        '    """Doc."""\n    # a comment\n    loss = hidden_valid.new_zeros(())  # trailing\n',
        1,
    )
    module = _trl_copy(tmp_path, "fake_trl_doc", source)
    original = module._jsd_loss_chunk

    def wrapper(*args):
        return original(*args)

    wrapper.__wrapped__ = original
    module._jsd_loss_chunk = wrapper
    assert fused._stock_mismatch(module) is None


def test_real_trl_module_is_recognized_when_installed():
    try:
        if importlib.util.find_spec("trl.experimental.async_distillation") is None:
            pytest.skip(reason = "TRL < 1.14 has no AsyncDistillationTrainer")
    except ModuleNotFoundError:
        pytest.skip(reason = "trl.experimental not installed")
    module = importlib.import_module(REAL)
    assert _load_fused()._stock_mismatch(module) is None


def test_patch_is_called_from_patch_trl_async_distillation():
    source = RL_PY.read_text(encoding = "utf-8")
    start = source.index("def patch_trl_async_distillation(")
    end = source.find("\ndef ", start + 1)
    body = source[start:end]
    assert "patch_async_distill_fused_jsd(module, logger.info)" in body
    assert body.index("patch_async_distill_fused_jsd(module") < body.index(
        "_patch_async_distill_head_matmul(module)"
    )


@pytest.mark.parametrize(
    "lengths",
    [(70,), tuple(range(70, 80)), (70, 72, 260, 300, 70)],
    ids = ["one", "one-chunk-sweep", "multi-chunk"],
)
def test_enclosing_compile_traces_the_chunk_loop_without_a_recompile_per_length(
    tmp_path, zoo_kernel, lengths
):
    # A compiled call traces TRL's checkpointed chunks as one graph (fullgraph), guarding only the chunk count, so
    # varying token counts reuse it. torch 2.12-2.14 fail tracing more than one chunk, so there a longer call stays a
    # graph break running the fused loss eagerly.
    stock = _trl_copy(tmp_path, "fake_trl_stock")
    fused, head = _patched(tmp_path, zoo_kernel)
    real = head._chunked_jsd_loss
    multi = max(lengths) > 256
    fullgraph = fused._TRACE_MULTI_CHUNK or not multi
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    head._chunked_jsd_loss = torch.compile(
        real, fullgraph = fullgraph, dynamic = len(lengths) > 1, backend = backend
    )
    try:
        for n in lengths:
            case = _inputs(n = n, seed = n, head_grad = True)
            want = _run(stock, case, torch.float32, beta = 0.5, tail = True, chunk = 256)
            got = _run(head, case, torch.float32, beta = 0.5, tail = True, chunk = 256)
            for a, b in zip((*got[0], got[1], got[2]), (*want[0], want[1], want[2])):
                torch.testing.assert_close(a, b, rtol = 2e-5, atol = 2e-5)
    finally:
        head._chunked_jsd_loss = real
        torch._dynamo.reset()
    eager = 0 if fused._TRACE_MULTI_CHUNK else sum(n > 256 for n in lengths)
    assert fused.ASYNC_DISTILL_FUSED_JSD_CALLS == {"fused": eager, "stock": 0}
    if fullgraph:
        # one graph per chunk count (plus at most one static first compile), not one per length
        assert len(graphs) <= len({(n + 255) // 256 for n in lengths}) + 1, len(graphs)


def test_failed_fused_call_keeps_no_tensor_alive(tmp_path):
    import gc
    import weakref

    held = []

    def kernel(*args, **kwargs):
        scratch = torch.ones(1024)
        held.append(weakref.ref(scratch))
        raise RuntimeError("injected kernel failure")

    stock = _trl_copy(tmp_path, "fake_trl_stock")
    fused, head = _patched(tmp_path, kernel)
    fused._fp32_logits = lambda kernel, weight: True
    case = _inputs(seed = 9)
    got = _run(head, case, torch.float32, beta = 0.0, tail = True)
    want = _run(stock, case, torch.float32, beta = 0.0, tail = True)
    assert torch.equal(got[0][0], want[0][0])
    assert fused.ASYNC_DISTILL_FUSED_JSD_CALLS == {"fused": 0, "stock": 1}
    assert fused._FAILED and all(isinstance(r, str) for r in fused._FAILED)
    gc.collect()
    assert held and held[0]() is None


def test_fp32_head_switch_keeps_trls_loop(tmp_path, zoo_kernel, monkeypatch):
    fused, head = _patched(tmp_path, zoo_kernel)
    monkeypatch.setenv("UNSLOTH_ASYNC_DISTILL_FP32_HEAD", "1")
    _run(head, _inputs(seed = 4), torch.float32, beta = 0.0, tail = True)
    assert fused.ASYNC_DISTILL_FUSED_JSD_CALLS == {"fused": 0, "stock": 1}


def _rl_head_helpers():
    import ast
    import contextlib

    tree = ast.parse(RL_PY.read_text(encoding = "utf-8"))
    names = (
        "_async_distill_autocast_available",
        "_ASYNC_DISTILL_AUTOCAST_AVAILABLE",
        "_async_distill_autocast_off",
    )
    body = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(getattr(target, "id", None) in names for target in node.targets)
        )
    ]
    namespace = {"torch": torch, "contextlib": contextlib}
    exec(compile(ast.Module(body = body, type_ignores = []), str(RL_PY), "exec"), namespace)
    return namespace["_async_distill_autocast_off"]


def test_fp32_head_autocast_guard_compiles_without_the_autocast_probe(monkeypatch):
    # Untraceable probe stand-in: torch < 2.12 Dynamo cannot trace torch._C._is_autocast_available.
    autocast_off = _rl_head_helpers()
    autocast_mode = torch.amp.autocast_mode
    monkeypatch.setattr(
        autocast_mode,
        "is_autocast_available",
        torch.compiler.disable(autocast_mode.is_autocast_available),
    )

    def head(hidden, weight):
        with autocast_off(hidden.device.type):
            return hidden.float() @ weight.float().t()

    hidden = torch.randn(70, 24, requires_grad = True)
    weight = torch.randn(61, 24)
    torch._dynamo.reset()
    try:
        out = torch.compile(head, fullgraph = True, backend = "eager")(hidden, weight)
        out.sum().backward()
    finally:
        torch._dynamo.reset()
    torch.testing.assert_close(out, hidden.detach() @ weight.t())
    with autocast_off("meta"):
        pass
