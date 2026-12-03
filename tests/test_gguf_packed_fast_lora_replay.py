# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
    assert "_unsloth_recompute_weight" not in state.__dict__
    monkeypatch.setattr(gp, "_IN_CHECKPOINT_RECOMPUTE", [False])
    decodes.clear()
    matmul_lora(x, W, state, None, None, None)
    matmul_lora(g, W.t(), state, None, None, None)
    assert len(decodes) == 2
    assert "_unsloth_recompute_weight" not in state.__dict__


def test_fused_lora_replay_releases_the_weight_through_dequantize(monkeypatch):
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


def test_traced_fused_lora_keeps_one_graph_and_leaves_a_replay_weight():
    # Dynamo before torch 2.13 breaks the graph on `__dict__.pop`: one break per packed Linear per compiled block.
    from unsloth.kernels.utils import matmul_lora

    module = _cpu_linear()
    state = module.mxfp4_quant_state()
    W = module.weight_packed
    x = torch.randn(16, 256)
    fn = lambda x: matmul_lora(x, W, state, None, None, None) * 2
    torch._dynamo.reset()
    try:
        explain = torch._dynamo.explain(fn)(x)
        assert explain.graph_break_count == 0, [str(r.reason)[:200] for r in explain.break_reasons]
        # An eager replay's kept decode belongs to its own dX; a traced call never consumes it.
        kept = torch.zeros(1)
        state.__dict__["_unsloth_recompute_weight"] = kept
        torch._dynamo.reset()
        y = torch.compile(fn, backend = "eager", fullgraph = True)(x)
        assert state.__dict__.get("_unsloth_recompute_weight") is kept
        assert torch.allclose(y, 2 * (x @ module.weight.t()))
    finally:
        state.__dict__.pop("_unsloth_recompute_weight", None)
        torch._dynamo.reset()
