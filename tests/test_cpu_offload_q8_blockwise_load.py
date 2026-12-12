# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""AdamW4bit's 8-bit (bitsandbytes layout) embedding moments load into the CPU optimizer step's slots tile by tile,
to the same moments the whole-weight float32 conversion gives."""

import importlib.util
import os
import sys
import threading

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_adamw_4bit_gloo import REPO, _load_adamw_4bit  # noqa: E402


def _load_step():
    A = _load_adamw_4bit()
    name = "unsloth.optimizers.cpu_offload_step"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(REPO, "unsloth", "optimizers", "cpu_offload_step.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return A, sys.modules[name]


def _engine(m, dtype):
    e = object.__new__(m.CpuStepEngine)
    e.slots, e._cond, e._error, e.moment_dtype = {}, threading.Condition(), None, dtype
    return e


def _slot(m, shape, dtype):
    s = m._Slot()
    s.master = torch.zeros(shape, dtype = torch.bfloat16)
    s.exp_avg, s.exp_avg_sq = m._new_moments(shape, dtype)
    s.step = torch.zeros((), dtype = torch.float32)
    s.busy = 0
    return s


def _saved_8bit(A, shape):
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(shape))
    opt = A.AdamW4bit([{"params": [p], "optim_bits": 8}], lr = 1e-3)
    for _ in range(3):
        p.grad = torch.randn(shape) * torch.rand(shape[0], 1) * 3
        opt.step()
    st = opt.state[p]
    assert st["state1"].dtype == torch.uint8 and st["absmax1"].dim() == 1
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}


def _moments(s):
    out = []
    for moment in (s.exp_avg, s.exp_avg_sq):
        out += list(moment) if isinstance(moment, tuple) else [moment]
    return out + [s.step]


@pytest.mark.parametrize("shape", [(37, 300), (3000, 701)])
@pytest.mark.parametrize("target", ["q8", "float32"])
def test_q8_blockwise_entry_loads_tile_by_tile(monkeypatch, shape, target):
    A, m = _load_step()
    dtype = m.Q8 if target == "q8" else torch.float32
    saved = _saved_8bit(A, shape)
    e = _engine(m, dtype)
    direct = _slot(m, shape, dtype)
    e.load_state(direct, dict(saved))

    calls = []
    original = m._q8_blockwise_dense

    def dense(entry, shape = None):
        calls.append(shape)
        return original(entry, shape)

    monkeypatch.setattr(m, "_q8_blockwise_dense", dense)
    e.load_state(_slot(m, shape, dtype), dict(saved))
    assert calls == [], "the whole-weight float32 conversion ran"

    # Reference: the whole-weight float32 conversion, then the generic per-key load.
    ref = _slot(m, shape, dtype)
    state = original(dict(saved), torch.Size(shape))
    for key in m._MOMENTS:
        m._load_moment(getattr(ref, key), key, state, torch.Size(shape))
    ref.step.fill_(float(saved["step"]))
    for a, b in zip(_moments(direct), _moments(ref)):
        assert a.dtype == b.dtype and torch.equal(a, b)
