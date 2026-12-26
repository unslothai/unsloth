# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest
import torch

from core.inference import diffusion_int8_attention_triton as T

if T.triton is None:
    pytest.skip("Triton is not installed", allow_module_level = True)

try:
    from triton._C.libtriton import native_specialize_impl
    from triton.backends.compiler import BaseBackend
except Exception:  # noqa: BLE001 -- older Triton without the native specialiser
    pytest.skip("this Triton has no native_specialize_impl", allow_module_level = True)

LENGTHS = (
    126,
    1000,
    1024,
    1039,
    2048,
    2560,
    3000,
    4096,
    4112,
    4176,
    6144,
    10011,
    16464,
    32760,
    75600,
)


def _key(kernel, args):
    # The runtime int arguments of a launch, in order, against the kernel's non-constexpr parameters.
    params = [p for p in kernel.params if not p.is_constexpr]
    ints = []
    for p, a in zip(params, args):
        if isinstance(a, int) and not isinstance(a, bool):
            spec = not p.do_not_specialize
            align = not p.do_not_specialize_on_alignment
            ints.append((p.name, native_specialize_impl(BaseBackend, a, False, spec, align)))
    return tuple(ints)


HEADS = (24, 30, 32, 40, 56)


@pytest.mark.parametrize("D", [128, 64])
def test_fused_quantiser_kernels_compile_once_across_lengths(monkeypatch, D):
    monkeypatch.setattr(T, "prefetch_fix", lambda: False)
    cfg = dict(T.DEFAULT_CONFIGS[D])
    keys = {"prep": set(), "kv": set()}
    n_ptrs = {"prep": 9, "kv": 9}
    for S, H in ((S, H) for S in LENGTHS for H in HEADS):
        q = torch.empty(1, S, H, D, device = "meta", dtype = torch.bfloat16)
        plan = T._make_plan(q, q, q, cfg, None, None)
        for name, kernel in (("prep", T.prep_kernel), ("kv", T.kv_kernel)):
            args = plan[f"{name}_args"]
            params = [p for p in kernel.params if not p.is_constexpr]
            assert len(params) == n_ptrs[name] + len(args)
            keys[name].add(_key(kernel, (None,) * n_ptrs[name] + tuple(args)))
    assert len(keys["prep"]) == 1, keys["prep"]
    assert len(keys["kv"]) == 1, keys["kv"]


@pytest.mark.parametrize("D", [128, 64])
def test_attention_kernel_compiles_once_across_lengths(monkeypatch, D):
    monkeypatch.setattr(T, "prefetch_fix", lambda: False)
    cfg = dict(T.DEFAULT_CONFIGS[D])
    keys = set()
    params = [p for p in T.attn_kernel.params if not p.is_constexpr]
    for S, H in ((S, H) for S in LENGTHS for H in HEADS):
        q = torch.empty(1, S, H, D, device = "meta", dtype = torch.bfloat16)
        args = T._make_plan(q, q, q, cfg, None, None)["attn_args"]
        assert len(params) == 9 + len(args)
        keys.add(_key(T.attn_kernel, (None,) * 9 + tuple(args)))
    if T._rocm_build():
        assert len(keys) > 1, keys
    else:
        assert len(keys) == 1, keys
