# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Gemma / Gemma2 prefill final norm must scale by (1 + weight) in float32, as transformers does.

The decode loops pass a float32 scratch buffer for 1 + weight. The final norm of a prefill passes
none, and fast_rms_layernorm_inference_gemma then rounded 1 + weight to the bf16 / fp16 weight dtype.
"""

from __future__ import annotations

import ast
import pathlib

import pytest
import torch

LLAMA = pathlib.Path(__file__).resolve().parent.parent / "unsloth" / "models" / "llama.py"


def _load_norm():
    tree = ast.parse(LLAMA.read_text(encoding = "utf-8"))
    fn = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "fast_rms_layernorm_inference_gemma"
        ),
        None,
    )
    if fn is None:
        pytest.fail(
            "fast_rms_layernorm_inference_gemma is gone from unsloth/models/llama.py. If it moved "
            "or was renamed, repoint this test rather than deleting it."
        )
    ns = {"torch": torch}
    exec(compile(ast.Module(body = [fn], type_ignores = []), str(LLAMA), "exec"), ns)
    return ns["fast_rms_layernorm_inference_gemma"]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("arch, cls", [("gemma", "GemmaRMSNorm"), ("gemma2", "Gemma2RMSNorm")])
def test_prefill_final_norm_matches_transformers(arch, cls, dtype):
    module = pytest.importorskip(f"transformers.models.{arch}.modeling_{arch}")
    norm = getattr(module, cls)(2048, eps = 1e-6)
    norm.weight.data = (torch.randn(2048, generator = torch.Generator().manual_seed(0)) * 0.5).to(
        dtype
    )
    norm.variance_epsilon = norm.eps  # what the Gemma post_patch sets
    X = (torch.randn(1, 128, 2048, generator = torch.Generator().manual_seed(1)) * 3).to(dtype)

    expected = norm(X.clone())
    out = _load_norm()(norm, X.clone())

    torch.testing.assert_close(out, expected, atol = 0, rtol = 0)
