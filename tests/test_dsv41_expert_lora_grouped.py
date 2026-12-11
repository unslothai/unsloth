# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""DSV4.1 packed expert LoRA: grouped GEMMs over device offsets vs the old per-expert loop (CPU, stubbed GEMM)."""

import contextlib

import pytest
import torch
from torch.overrides import TorchFunctionMode

from unsloth.models.deepseek_v41 import modeling as dsv41

moe_utils = pytest.importorskip("unsloth_zoo.temporary_patches.moe_utils")

E, H, I, R, TOP_K, N_TOK = 6, 32, 16, 4, 2, 10


def _native_forward():
    """Unsloth's own experts forward, also when unsloth_zoo has already swapped it for its MoE backend."""
    for value in vars(dsv41._DeepseekV41Experts).values():
        if getattr(value, "__qualname__", "") == "_DeepseekV41Experts.forward":
            return value
    raise AssertionError(
        "unsloth/models/deepseek_v41/modeling.py no longer defines _DeepseekV41Experts.forward"
    )


def _old_add_expert_lora(out, x, lora, sizes):
    if lora is None:
        return out
    first, second, scaling = lora
    deltas = []
    for expert_idx, rows in enumerate(torch.split(x, sizes)):
        if rows.shape[0]:
            deltas.append((rows @ first[expert_idx].to(x.dtype)) @ second[expert_idx].to(x.dtype))
    if not deltas:
        return out
    return out + torch.cat(deltas).float() * scaling


class _HostReads(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.reads = []

    def __torch_function__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        name = getattr(func, "__name__", "")
        if name in ("tolist", "item", "__int__", "__bool__", "__index__"):
            self.reads.append(name)
        return func(*args, **(kwargs or {}))


def _dense_grouped(x, param, counts, transpose_b):
    ids = torch.repeat_interleave(
        torch.arange(param.shape[0], device = x.device), counts, output_size = x.shape[0]
    )
    return torch.einsum("nk,nok->no", x, param.detach()[ids].to(x.dtype))


def _setup(monkeypatch, dtype):
    torch.manual_seed(0)
    config = type(
        "Cfg",
        (),
        dict(
            hidden_size = H,
            moe_intermediate_size = I,
            swiglu_limit = 7.0,
            _experts_implementation = "eager",
        ),
    )()
    experts = dsv41._DeepseekV41Experts(config, E)
    with torch.no_grad():
        experts.gate_up_proj.normal_(0, 0.2)
        experts.down_proj.normal_(0, 0.2)
    experts.requires_grad_(False)
    loras = {
        "gate_up_proj": [
            (torch.randn(E, H, R) * 0.3).requires_grad_(),
            (torch.randn(E, R, 2 * I) * 0.3).requires_grad_(),
            2.0,
        ],
        "down_proj": [
            (torch.randn(E, I, R) * 0.3).requires_grad_(),
            (torch.randn(E, R, H) * 0.3).requires_grad_(),
            2.0,
        ],
    }
    # unsloth_zoo's patch_deepseek_v41_moe swaps the class's forward process-wide once an earlier test in the
    # worker applies the temporary patches, and that forward never calls _take_expert_lora (no LoRA gradient).
    # These tests are about the native packed path, so every setup (the tests undo monkeypatch midway) pins it.
    monkeypatch.setattr(dsv41._DeepseekV41Experts, "forward", _native_forward())
    monkeypatch.setattr(dsv41, "_packed_grouped_linear", lambda *p: _dense_grouped)
    monkeypatch.setattr(dsv41, "_take_expert_lora", lambda module, name: tuple(loras[name]))
    hidden = (torch.randn(N_TOK, H)).to(dtype).requires_grad_()
    # Experts 1 and 4 get no rows.
    top_k_index = torch.tensor(
        [[0, 2], [3, 5], [0, 3], [2, 5], [5, 0], [3, 2], [0, 5], [2, 3], [5, 3], [0, 2]]
    )
    top_k_weights = torch.rand(N_TOK, TOP_K).to(dtype)
    return experts, loras, hidden, top_k_index, top_k_weights


def _run(experts, loras, hidden, idx, w):
    params = [hidden] + [t for v in loras.values() for t in v[:2]]
    for p in params:
        p.grad = None
    out = experts(hidden, idx, w)
    out.float().square().sum().backward()
    return [out.detach()] + [p.grad.clone() for p in params]


@contextlib.contextmanager
def _native_grouped_mm(monkeypatch):
    # Zoo's probe says no on CPU; force torch._grouped_mm.
    if not hasattr(torch, "_grouped_mm"):
        pytest.skip("torch._grouped_mm absent")
    monkeypatch.setattr(moe_utils, "_grouped_mm_supported_on", lambda device: True)
    yield


def _reference(monkeypatch, experts, loras, hidden, idx, w):
    monkeypatch.setattr(
        dsv41,
        "_add_expert_lora",
        lambda out, x, lora, *a: _old_add_expert_lora(
            out, x, lora, torch.bincount(idx.reshape(-1), minlength = E).tolist()
        ),
    )
    try:
        return _run(experts, loras, hidden, idx, w)
    finally:
        monkeypatch.undo()


def _check_close(got, want, dtype):
    names = ["out", "dX", "dA_gate_up", "dB_gate_up", "dA_down", "dB_down"]
    for name, a, b in zip(names, got, want):
        if dtype == torch.float32:
            torch.testing.assert_close(a, b, rtol = 2e-6, atol = 2e-6, msg = name)
        else:
            torch.testing.assert_close(a.float(), b.float(), rtol = 1.6e-2, atol = 1e-2, msg = name)


def test_imported_tree():
    print("dsv41 module:", dsv41.__file__, "zoo moe_utils:", moe_utils.__file__)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_expert_lora_no_host_read_and_matches_old_loop(monkeypatch, dtype):
    experts, loras, hidden, idx, w = _setup(monkeypatch, dtype)
    with _native_grouped_mm(monkeypatch):
        # Zoo's once-per-process grouped_mm probes read on the host: settle them before counting.
        _run(experts, loras, hidden, idx, w)
        before = dict(dsv41.DSV41_STATS)
        mode = _HostReads()
        with mode:
            got = _run(experts, loras, hidden, idx, w)
        assert mode.reads == [], f"host reads in the expert LoRA forward/backward: {mode.reads}"
        assert (
            dsv41.DSV41_STATS.get("expert_lora_grouped", 0) - before.get("expert_lora_grouped", 0)
            == 2
        )
    monkeypatch.undo()
    experts, loras, hidden, idx, w = _setup(monkeypatch, dtype)
    want = _reference(monkeypatch, experts, loras, hidden, idx, w)
    _check_close(got, want, dtype)


def test_expert_lora_zoo_own_fallback_matches_old_loop(monkeypatch):
    experts, loras, hidden, idx, w = _setup(monkeypatch, torch.float32)
    got = _run(experts, loras, hidden, idx, w)
    monkeypatch.undo()
    experts, loras, hidden, idx, w = _setup(monkeypatch, torch.float32)
    want = _reference(monkeypatch, experts, loras, hidden, idx, w)
    _check_close(got, want, torch.float32)


@pytest.mark.parametrize("missing", ["torch_grouped_mm", "zoo_helper"])
def test_expert_lora_falls_back_to_loop(monkeypatch, missing):
    experts, loras, hidden, idx, w = _setup(monkeypatch, torch.float32)
    if missing == "torch_grouped_mm":
        if hasattr(torch, "_grouped_mm"):
            monkeypatch.delattr(torch, "_grouped_mm")
    else:
        monkeypatch.delattr(moe_utils, "_apply_lora_grouped_mm")
    before = dict(dsv41.DSV41_STATS)
    got = _run(experts, loras, hidden, idx, w)
    assert dsv41.DSV41_STATS["expert_lora_loop"] - before["expert_lora_loop"] == 2
    assert dsv41.DSV41_STATS["expert_lora_grouped"] == before["expert_lora_grouped"]
    monkeypatch.undo()
    experts, loras, hidden, idx, w = _setup(monkeypatch, torch.float32)
    want = _reference(monkeypatch, experts, loras, hidden, idx, w)
    for a, b in zip(got, want):
        assert torch.equal(a, b)
