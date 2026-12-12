# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""ROCm GPU: a refused AOTriton kernel stays out of Hugging Face SDPA attention, eager and compiled."""

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not has_real_cuda(), reason = "needs a real ROCm GPU"
)

_FUSED = ("_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention")


def _verdict(ok):
    return {"flash": ok, "efficient": ok, "arch": "", "source": "test", "detail": ""}


def _fused_ops(compiled):
    sdpa_attention = pytest.importorskip("transformers.integrations.sdpa_attention")
    module = torch.nn.Module()
    module.is_causal = True
    module.num_key_value_groups = 2

    def step(q, k, v):
        return sdpa_attention.sdpa_attention_forward(module, q, k, v, None)[0]

    if compiled:
        torch._dynamo.reset()
        step = torch.compile(step, fullgraph = True)
    kw = dict(device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    q = torch.randn(2, 8, 256, 64, **kw)
    k = torch.randn(2, 4, 256, 64, **kw)
    v = torch.randn(2, 4, 256, 64, **kw)
    step(q, k, v).float().sum().backward()  # warm up / compile outside the profile
    with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CPU]) as prof:
        out = step(q, k, v)
        out.float().sum().backward()
        torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    return sorted({e.key for e in prof.key_averages() if any(f in e.key for f in _FUSED)})


@pytest.mark.parametrize("compiled", [False, True], ids = ["eager", "compiled"])
def test_refused_kernels_stay_out_of_hugging_face_sdpa(monkeypatch, compiled):
    from unsloth.utils import attention_dispatch  # noqa: F401  (installs the guard)
    from unsloth.utils import rocm_sdpa_check

    monkeypatch.setitem(rocm_sdpa_check._VERDICTS, 0, _verdict(True))
    passing = _fused_ops(compiled)
    if not passing:
        pytest.skip("no AOTriton flash / memory-efficient kernel runs on this host")
    monkeypatch.setitem(rocm_sdpa_check._VERDICTS, 0, _verdict(False))
    refused = _fused_ops(compiled)
    torch._dynamo.reset()
    assert refused == [], f"refused kernels ran: {refused} (passing verdict ran {passing})"
