# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""fast_lora's fused kernels on a packed GGUF base (GgufPackedState.matmul): a checkpoint replay decodes the weight
once for its forward and the input gradient that follows, as UnslothGGUFLinear does."""

import numpy as np
import torch

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp


def _cpu_linear():
    t = ref.GGML_TYPE_IDS["Q8_0"]
    elems, size = ref.GGML_BLOCK[t]
    raw = np.random.default_rng(3).integers(0, 256, size = (64 * 256 // elems, size), dtype = np.uint8)
    raw[:, 0:2] = np.array([1e-2], dtype = np.float16).view(np.uint8)
    packed = torch.from_numpy(raw.reshape(64, ref.row_bytes(t, 256)).copy())
    return gp.UnslothGGUFLinear.from_packed(packed, t, 256, 64, compute_dtype = torch.float32)


def test_fused_lora_replay_decodes_once_for_forward_and_dx(monkeypatch):
    # fast_lora's kernels read a packed GGUF base through GgufPackedState.matmul: in a checkpoint replay the forward
    # keeps its decoded weight for the dX that follows, as _GGUFLinearFunction does (2 decodes per micro-batch, not 3).
    from unsloth.kernels.utils import matmul_lora

    module = _cpu_linear()
    state = module.mxfp4_quant_state()
    W = module.weight_packed
    x, g = torch.randn(16, 256), torch.randn(16, 64)
    reference = (x @ module.weight.t(), g @ module.weight)
    decodes = []
    ops = gp.gguf_ops()

    def counted(fn):
        return lambda *a, **k: decodes.append(fn.__name__) or fn(*a, **k)

    # Every packed product decodes the blocks once: dequantize, linear and linear_backward_input alike.
    fake = type(ops)(
        **{
            **vars(ops),
            **{
                n: counted(getattr(ops, n))
                for n in ("dequantize", "linear", "linear_backward_input")
            },
        }
    )
    monkeypatch.setattr(gp, "gguf_ops", lambda: fake)
    monkeypatch.setattr(gp, "gguf_eager_ops", lambda: fake, raising = False)
    monkeypatch.setattr(gp, "_IN_CHECKPOINT_RECOMPUTE", [True])
    y = matmul_lora(x, W, state, None, None, None)
    dx = matmul_lora(g, W.t(), state, None, None, None)
    assert len(decodes) == 1, decodes
    assert torch.allclose(y, reference[0]) and torch.allclose(dx, reference[1])
    assert "_unsloth_recompute_weight" not in state.__dict__  # released after its dX
    monkeypatch.setattr(gp, "_IN_CHECKPOINT_RECOMPUTE", [False])
    decodes.clear()
    matmul_lora(x, W, state, None, None, None)
    matmul_lora(g, W.t(), state, None, None, None)
    assert len(decodes) == 2  # outside a replay nothing is kept
    assert "_unsloth_recompute_weight" not in state.__dict__


def test_fused_lora_replay_releases_the_weight_through_dequantize(monkeypatch):
    # gate / up / q / k / v / o take their dX through fast_dequantize (GgufPackedState.dequantize), not matmul.
    from unsloth.kernels.fast_lora import _base_dgrad
    from unsloth.kernels.utils import matmul_lora

    module = _cpu_linear()
    state = module.mxfp4_quant_state()
    W = module.weight_packed
    g = torch.randn(16, 64)
    monkeypatch.setattr(gp, "_IN_CHECKPOINT_RECOMPUTE", [True])
    matmul_lora(torch.randn(16, 256), W, state, None, None, None)
    kept = state.__dict__["_unsloth_recompute_weight"]
    dx = _base_dgrad(g, W, state)
    assert "_unsloth_recompute_weight" not in state.__dict__
    assert torch.equal(dx, g @ kept)
    assert torch.allclose(dx, g @ module.weight)
