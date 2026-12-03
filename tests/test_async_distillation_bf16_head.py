# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""AsyncDistillation's lm_head matmul: bf16 inputs into fp32 logits instead of an fp32 copy of the head per chunk.

The TRL functions below are TRL v1.19.0 / main verbatim (docstrings and comments dropped), so the test runs on any
installed TRL; with TRL >= 1.19 the real module is checked too. CPU only: CUDA runs torch.mm(out_dtype = fp32), here
the same math runs through the fp32 fallback with the fast path forced on.
"""

import ast
import functools
import importlib
import importlib.util
import inspect
import os
import textwrap
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
RL_PY = ROOT / "unsloth" / "models" / "rl.py"
REAL = "trl.experimental.async_distillation.async_distillation_trainer"
NAMES = (
    "_ASYNC_DISTILL_MM_FAILED",
    "_async_distill_mm_fp32",
    "_AsyncDistillHeadLogits",
    "_ASYNC_DISTILL_MM_OUT_DTYPE",
    "_async_distill_bf16_fp32_gemm",
    "_async_distill_fast_head",
    "_async_distill_head_logits",
    "_ASYNC_DISTILL_FP32_HEAD",
    "_patch_async_distill_head_matmul",
)

TRL_SOURCE = """import torch
import torch.nn.functional as F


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


class _Logger:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(message)


def _version(text):
    from packaging.version import Version
    return Version(text.split("+")[0])


def _lift():
    tree = ast.parse(RL_PY.read_text(encoding = "utf-8"))
    body = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in NAMES:
            body.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in NAMES for t in node.targets
        ):
            body.append(node)
    assert {getattr(n, "name", None) or n.targets[0].id for n in body} == set(
        NAMES
    ), "rl.py lacks the head patch"
    logger = _Logger()
    space = {
        "torch": torch,
        "os": os,
        "inspect": inspect,
        "textwrap": textwrap,
        "functools": functools,
        "logger": logger,
        "Version": _version,
    }
    exec(compile(ast.Module(body = body, type_ignores = []), str(RL_PY), "exec"), space)
    return space, logger


def _trl_copy(tmp_path, name = "fake_trl_async_distillation"):
    path = tmp_path / f"{name}.py"
    path.write_text(TRL_SOURCE, encoding = "utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _inputs(
    n = 150,
    hidden = 48,
    vocab = 97,
    k = 6,
    seed = 0,
    head_grad = False,
):
    g = torch.Generator().manual_seed(seed)
    h = (torch.randn(n, hidden, generator = g) * 2).to(torch.bfloat16).requires_grad_(True)
    w = (torch.randn(vocab, hidden, generator = g) * 0.3).to(torch.bfloat16).requires_grad_(head_grad)
    ids = torch.randint(0, vocab, (n, k), generator = g)
    ids[::7, -1] = -1
    t = torch.log_softmax(torch.randn(n, k, generator = g) * 2, -1)
    t = torch.where(ids >= 0, t, torch.full_like(t, float("-inf")))
    return h, w, ids, t, ids >= 0


def _run(
    module,
    h,
    w,
    ids,
    t,
    mask,
    beta,
    tail_bucket,
    softcap = None,
    temperature = 1.0,
    chunk = 64,
    dtype = None,
):
    if dtype is not None:
        h = h.detach().to(dtype).requires_grad_(True)
        w = w.detach().to(dtype).requires_grad_(w.requires_grad)
        t = t.to(dtype)
    else:
        h = h.detach().clone().requires_grad_(True)
        w = w.detach().clone().requires_grad_(w.requires_grad)
    out = module._chunked_jsd_loss(
        h, w, None, 1.0, softcap, ids, t, mask, beta, temperature, tail_bucket, None, 1, chunk
    )
    out[0].backward()
    return out, h.grad, w.grad


def _rel(a, b):
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def test_patch_rewrites_only_the_head_matmul(tmp_path):
    space, logger = _lift()
    module = _trl_copy(tmp_path)
    original = module._jsd_loss_chunk
    space["_patch_async_distill_head_matmul"](module)
    patched = module._jsd_loss_chunk
    assert patched is not original and patched._unsloth_head_matmul
    assert patched.__wrapped__ is original
    space["_patch_async_distill_head_matmul"](module)
    assert module._jsd_loss_chunk is patched
    assert module._unsloth_async_distill_head_logits is space["_async_distill_head_logits"]
    assert logger.messages == []


def test_changed_trl_source_is_left_alone(tmp_path):
    space, logger = _lift()
    module = _trl_copy(tmp_path, "fake_trl_changed")
    source = TRL_SOURCE.replace(
        "hidden_chunk.float() @ lm_head_weight.float().t()", "hidden_chunk @ lm_head_weight.t()"
    )
    path = tmp_path / "fake_trl_changed.py"
    path.write_text(source, encoding = "utf-8")
    spec = importlib.util.spec_from_file_location("fake_trl_changed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module._jsd_loss_chunk
    space["_patch_async_distill_head_matmul"](module)
    assert module._jsd_loss_chunk is original
    assert len(logger.messages) == 1


def test_cpu_and_kill_switch_keep_trl_bitwise(tmp_path, monkeypatch):
    space, _ = _lift()
    base = _trl_copy(tmp_path, "fake_trl_base")
    head = _trl_copy(tmp_path, "fake_trl_head")
    space["_patch_async_distill_head_matmul"](head)
    inputs = _inputs(head_grad = True)
    want = _run(base, *inputs, beta = 0.5, tail_bucket = True)
    # CPU tensors: the fast path is off, TRL's fp32 matmul runs.
    got = _run(head, *inputs, beta = 0.5, tail_bucket = True)
    for a, b in zip((*want[0], *want[1:]), (*got[0], *got[1:])):
        assert torch.equal(a, b)
    monkeypatch.setenv("UNSLOTH_ASYNC_DISTILL_FP32_HEAD", "1")
    monkeypatch.setitem(space, "_ASYNC_DISTILL_MM_OUT_DTYPE", True)
    assert not space["_async_distill_fast_head"](inputs[0].detach(), inputs[1].detach())


@pytest.mark.parametrize(
    "beta, tail_bucket, softcap, head_grad",
    [
        (0.0, True, None, False),
        (0.0, False, 30.0, True),
        (0.5, True, 30.0, False),
        (0.5, False, None, True),
        (1.0, True, None, True),
        (1.0, False, 30.0, False),
    ],
)
def test_bf16_head_matches_trl_and_fp64_oracle(tmp_path, beta, tail_bucket, softcap, head_grad):
    space, _ = _lift()
    base = _trl_copy(tmp_path, "fake_trl_base")
    head = _trl_copy(tmp_path, "fake_trl_head")
    space["_patch_async_distill_head_matmul"](head)
    calls = []
    real_apply = space["_AsyncDistillHeadLogits"].apply

    def counted(*args):
        calls.append(1)
        return real_apply(*args)

    # Force the CUDA path: the Function runs, its matmuls fall back to fp32 on CPU tensors.
    space["_async_distill_fast_head"] = lambda hidden, weight: True
    space["_AsyncDistillHeadLogits"].apply = counted
    try:
        inputs = _inputs(head_grad = head_grad, seed = int(beta * 10) + 3)
        kw = dict(beta = beta, tail_bucket = tail_bucket, softcap = softcap, temperature = 0.9)
        trl = _run(base, *inputs, **kw)
        new = _run(head, *inputs, **kw)
        oracle = _run(base, *inputs, **kw, dtype = torch.float64)
    finally:
        del space["_AsyncDistillHeadLogits"].apply
    # 3 chunks, each run once forward and once in the checkpoint recompute.
    assert len(calls) == 6
    # Forward: the same fp32 products, so the loss and the metrics are TRL's.
    for a, b in zip(new[0], trl[0]):
        torch.testing.assert_close(a, b, rtol = 1e-6, atol = 1e-6)
    # TRL's own fp32 error against fp64 (large for the beta = 1 tail bucket's clamp); the new path adds nothing.
    assert _rel(new[0][0], oracle[0][0]) <= 1.01 * _rel(trl[0][0], oracle[0][0]) + 1e-6
    # Backward: the logit gradient is rounded to bf16 before the matmuls (TRL's chunked divergence kernel does the
    # same); the bf16 result itself is rounded already, so the error stays at bf16 resolution.
    grads = [(new[1], trl[1], oracle[1])]
    if head_grad:
        grads.append((new[2], trl[2], oracle[2]))
    for got, ref, exact in grads:
        assert got.dtype == ref.dtype == torch.bfloat16
        trl_err, new_err = _rel(ref, exact), _rel(got, exact)
        assert new_err < max(2 * trl_err, 4e-3), (new_err, trl_err)
        assert _rel(got, ref) < 8e-3


def test_real_trl_module_is_patched_when_installed():
    try:
        if importlib.util.find_spec("trl.experimental.async_distillation") is None:
            pytest.skip(reason = "TRL < 1.19 has no AsyncDistillationTrainer")
    except ModuleNotFoundError:
        pytest.skip(reason = "trl.experimental not installed")
    module = importlib.import_module(REAL)
    space, logger = _lift()
    original = module._jsd_loss_chunk
    try:
        space["_patch_async_distill_head_matmul"](module)
        assert module._jsd_loss_chunk._unsloth_head_matmul, logger.messages
    finally:
        module._jsd_loss_chunk = original


def test_patch_is_called_from_patch_trl_async_distillation():
    source = RL_PY.read_text(encoding = "utf-8")
    start = source.index("def patch_trl_async_distillation(")
    end = source.find("\ndef ", start + 1)
    assert "_patch_async_distill_head_matmul(module)" in source[start:end]


@pytest.mark.parametrize(
    "hip, major, expected", [(None, 8, True), (None, 7, False), ("7.0", 9, False)]
)
def test_fast_head_off_on_rocm_and_pre_ampere(monkeypatch, hip, major, expected):
    space, _ = _lift()
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (major, 0))
    assert space["_async_distill_bf16_fp32_gemm"](0) is expected


class _FakeCudaBf16:
    is_cuda = True
    dtype = torch.bfloat16

    def __init__(self, value):
        self.value = value

    def float(self):
        return self.value


def test_failed_mm_launch_falls_back_and_disables_fast_path(monkeypatch):
    space, logger = _lift()
    real_mm = torch.mm

    def mm(
        a,
        b,
        out_dtype = None,
    ):
        if out_dtype is not None:
            raise RuntimeError(
                "gemm input type at::BFloat16 and output type float is not supported for ROCm"
            )
        return real_mm(a, b)

    monkeypatch.setattr(torch, "mm", mm)
    a, b = torch.randn(3, 4), torch.randn(4, 5)
    out = space["_async_distill_mm_fp32"](_FakeCudaBf16(a), _FakeCudaBf16(b))
    assert torch.equal(out, real_mm(a, b))
    assert space["_ASYNC_DISTILL_MM_FAILED"] and logger.messages
    monkeypatch.setitem(space, "_ASYNC_DISTILL_MM_OUT_DTYPE", True)
    assert not space["_async_distill_fast_head"](_FakeCudaBf16(a), _FakeCudaBf16(b))
