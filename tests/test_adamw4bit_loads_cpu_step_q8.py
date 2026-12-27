# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""CPU-step 8-bit codes and absmax must resume into AdamW4bit as decoded moments."""

import pytest
import torch

from unsloth.optimizers.adamw_4bit import AdamW4bit
from unsloth.optimizers.cpu_adamw_lowmem import BLOCK, q8_quantize
from unsloth.optimizers.cpu_offload_step import float_moments


def _q8_entry(n, seed):
    g = torch.Generator().manual_seed(seed)
    m = torch.randn(n, generator = g) * 1e-2
    v = torch.rand(n, generator = g) ** 2 * 1e-4
    entry = {"step": torch.tensor(5.0)}
    for key, x, signed in (("exp_avg", m, True), ("exp_avg_sq", v, False)):
        codes = torch.empty(n, dtype = torch.uint8)
        absmax = torch.empty(-(-n // BLOCK), dtype = torch.float32)
        q8_quantize(x, codes, absmax, signed)
        entry[key], entry[key + "_absmax"] = codes, absmax
    return entry


def _optimizer(bits):
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(64, 256))
    return AdamW4bit([{"params": [p], "optim_bits": bits}], lr = 1e-3), p


@pytest.mark.parametrize("bits", [32, 8, 4])
def test_cpu_step_8bit_moments_load_decoded(bits):
    entry = _q8_entry(64 * 256, seed = 1)
    dense = float_moments(entry)
    got, p = _optimizer(bits)
    sd = got.state_dict()
    got.load_state_dict(
        dict(
            sd,
            state = {
                0: {
                    k: v.view(64, 256) if k in ("exp_avg", "exp_avg_sq") else v
                    for k, v in entry.items()
                }
            },
        )
    )
    ref, q = _optimizer(bits)
    ref.load_state_dict(
        dict(
            ref.state_dict(),
            state = {
                0: {
                    "step": entry["step"],
                    "exp_avg": dense["exp_avg"].view(64, 256),
                    "exp_avg_sq": dense["exp_avg_sq"].view(64, 256),
                }
            },
        )
    )
    a, b = got.state[p], ref.state[q]
    assert a.keys() == b.keys()
    for key in a:
        if torch.is_tensor(a[key]):
            assert torch.equal(a[key], b[key]), key
