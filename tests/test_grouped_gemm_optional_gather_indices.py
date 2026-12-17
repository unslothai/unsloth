# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""gather_indices may be None when nothing permutes; forward and dX must not dereference it."""

import sys
from pathlib import Path

import pytest
from real_accelerator import (
    has_real_cuda,
    unsloth_device_type,
)  # tests/_shared, on sys.path via tests/conftest.py

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

pytest.importorskip("triton", reason = "the grouped GEMM is a Triton kernel")

try:
    from unsloth.kernels.moe.grouped_gemm.interface import grouped_gemm
except Exception as exc:  # pragma: no cover - depends on the installed stack
    pytest.skip(f"grouped_gemm is unimportable here: {exc}", allow_module_level = True)


DEVICE = unsloth_device_type()
# The grouped GEMM asserts CUDA tensors, so it stays on CUDA.
CUDA = has_real_cuda()
requires_cuda = pytest.mark.skipif(
    not CUDA, reason = "the grouped GEMM asserts torch.cuda tensors (CUDA / ROCm)"
)

NUM_EXPERTS = 2
TOKENS_PER_EXPERT = 4
TOTAL_TOKENS = NUM_EXPERTS * TOKENS_PER_EXPERT
# The dX and dW kernels static_assert that N and K divide block sizes up to 256.
N = K = 256


def _operands(device, requires_grad = False):
    X = torch.randn(TOTAL_TOKENS, K, device = device, dtype = torch.bfloat16)
    W = torch.randn(NUM_EXPERTS, N, K, device = device, dtype = torch.bfloat16)
    m_sizes = torch.full((NUM_EXPERTS,), TOKENS_PER_EXPERT, device = device, dtype = torch.int32)
    return X.requires_grad_(requires_grad), W.requires_grad_(requires_grad), m_sizes


def test_the_default_survives_the_wrapper_when_nothing_permutes():
    """On CPU the call has to die inside `grouped_gemm_forward` on its device
    assert. An AttributeError instead means the wrapper dereferenced None."""
    X, W, m_sizes = _operands("cpu")
    with pytest.raises(AssertionError, match = "must be on CUDA"):
        grouped_gemm(
            X = X,
            W = W,
            m_sizes = m_sizes,
            topk = 1,
            permute_x = False,
            permute_y = False,
            autotune = True,
        )


@pytest.mark.parametrize("permute_x, permute_y", [(True, False), (False, True)])
def test_permuting_without_indices_still_fails_with_the_explicit_message(permute_x, permute_y):
    """Guard makes gather_indices optional, so it must fire before anything dereferences None."""
    X, W, m_sizes = _operands("cpu")
    with pytest.raises(AssertionError, match = "gather_indices is required"):
        grouped_gemm(
            X = X,
            W = W,
            m_sizes = m_sizes,
            topk = 1,
            permute_x = permute_x,
            permute_y = permute_y,
            autotune = True,
        )


@requires_cuda
def test_forward_matches_the_dummy_index_workaround():
    """`torch.arange(total_tokens)` is what callers pass today to get past the
    crash, and the kernel never reads it, so both paths must agree exactly."""
    X, W, m_sizes = _operands(DEVICE)
    dummy = torch.arange(TOTAL_TOKENS, device = DEVICE, dtype = torch.int32)

    without = grouped_gemm(
        X = X,
        W = W,
        m_sizes = m_sizes,
        topk = 1,
        permute_x = False,
        permute_y = False,
        autotune = True,
    )
    with_dummy = grouped_gemm(
        X = X,
        W = W,
        m_sizes = m_sizes,
        topk = 1,
        gather_indices = dummy,
        permute_x = False,
        permute_y = False,
        autotune = True,
    )

    assert without.shape == (TOTAL_TOKENS, N)
    assert torch.equal(without, with_dummy)

    reference = torch.cat(
        [
            X[e * TOKENS_PER_EXPERT : (e + 1) * TOKENS_PER_EXPERT] @ W[e].T
            for e in range(NUM_EXPERTS)
        ]
    )
    torch.testing.assert_close(without, reference)


@requires_cuda
@pytest.mark.parametrize("topk", [1, 2, 4])
def test_backward_matches_the_dummy_index_workaround(topk):
    """`grouped_gemm_dX` sized its output off `gather_indices.shape[0]`, so the
    backward pass has to be exercised separately from the forward.

    Parametrised on topk because at topk = 1 the replacement (`M_total`) and the
    thing it replaces coincide, so that case alone cannot tell a correct fix from
    one that only holds when dX's `[NUM_TOKENS * TOPK, K]` output is `M_total`.
    """
    grads = {}
    for name, gather_indices in (
        ("none", None),
        ("dummy", torch.arange(TOTAL_TOKENS, device = DEVICE, dtype = torch.int32)),
    ):
        torch.manual_seed(0)
        X, W, m_sizes = _operands(DEVICE, requires_grad = True)
        grouped_gemm(
            X = X,
            W = W,
            m_sizes = m_sizes,
            topk = topk,
            gather_indices = gather_indices,
            permute_x = False,
            permute_y = False,
            autotune = True,
        ).sum().backward()
        grads[name] = (X.grad, W.grad)

    assert grads["none"][0].shape == grads["dummy"][0].shape
    assert torch.equal(grads["none"][0], grads["dummy"][0])
    assert torch.equal(grads["none"][1], grads["dummy"][1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
