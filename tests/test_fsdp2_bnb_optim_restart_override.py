# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A local-shard bitsandbytes AdamW (tensor parallel / native FSDP2) restarted from its own state_dict keeps the
per-module overrides the Trainer registers (32-bit state for nn.Embedding under 8-bit Adam). load_state_dict
allocated the state before the first step resolved the overrides, so the embedding came back with 8-bit state and
took 8-bit updates from then on."""

from __future__ import annotations

import pytest


def _build(bnb, torch, device):
    torch.manual_seed(0)
    emb = torch.nn.Embedding(128, 64).to(device)
    lin = torch.nn.Linear(64, 128, bias = False).to(device)
    # A restart is a new process: the manager's resolved slot configs start empty.
    bnb.optim.GlobalOptimManager.get_instance().initialize()
    bnb.optim.GlobalOptimManager.get_instance().register_module_override(
        emb, "weight", {"optim_bits": 32}
    )
    opt = bnb.optim.AdamW8bit([emb.weight, lin.weight], lr = 1e-3, weight_decay = 0.01)
    from unsloth.models.fsdp2_bnb_optim import localize_bnb_optimizer

    assert localize_bnb_optimizer(opt)
    return emb, lin, opt


def _step(torch, emb, lin, opt, seed):
    g = torch.Generator().manual_seed(seed)
    emb.weight.grad = torch.randn(emb.weight.shape, generator = g).to(emb.weight.device)
    lin.weight.grad = torch.randn(lin.weight.shape, generator = g).to(lin.weight.device)
    opt.step()


@pytest.fixture
def fresh_override_manager():
    bnb = pytest.importorskip("bitsandbytes")
    yield
    # The manager is a process-wide singleton keyed by slot position: leave no override for later tests.
    bnb.optim.GlobalOptimManager.get_instance().initialize()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_local_shard_bnb_restart_keeps_32bit_embedding_override(
    device, fresh_override_manager, monkeypatch
):
    bnb = pytest.importorskip("bitsandbytes")
    import torch

    # On CUDA Unsloth's own 8-bit kernel gives Trainer embeddings 8-bit state by default; keep the 32-bit override.
    monkeypatch.setenv("UNSLOTH_OWN_8BIT_EMBEDDING_STATE", "0")

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip(reason = "CUDA parametrization needs a CUDA device")
    w = torch.nn.Parameter(torch.zeros(4096, device = device))
    w.grad = torch.ones(4096, device = device)
    probe = bnb.optim.AdamW8bit([w], lr = 1e-3)
    try:
        probe.step()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(reason = f"bitsandbytes build has no {device} 8-bit optimizer step: {exc}")

    emb, lin, opt = _build(bnb, torch, device)
    for seed in (1, 2):
        _step(torch, emb, lin, opt, seed)
    assert opt.state[emb.weight]["state1"].dtype == torch.float32
    assert opt.state[lin.weight]["state1"].dtype == torch.uint8
    saved = opt.state_dict()

    emb2, lin2, opt2 = _build(bnb, torch, device)
    with torch.no_grad():
        emb2.weight.copy_(emb.weight)
        lin2.weight.copy_(lin.weight)
    opt2.load_state_dict(saved)
    for key in ("state1", "state2"):
        restored = opt2.state[emb2.weight][key]
        assert restored.dtype == torch.float32, restored.dtype
        assert torch.equal(restored, opt.state[emb.weight][key])
        assert torch.equal(opt2.state[lin2.weight][key], opt.state[lin.weight][key])

    # The next update matches the uninterrupted optimizer exactly.
    _step(torch, emb, lin, opt, 3)
    _step(torch, emb2, lin2, opt2, 3)
    assert torch.equal(emb2.weight, emb.weight)
    assert torch.equal(lin2.weight, lin.weight)


def test_portable_bnb_import_keeps_32bit_embedding_override(fresh_override_manager):
    """The portable resume import into a plain (not localized) bitsandbytes AdamW keeps the override too."""
    bnb = pytest.importorskip("bitsandbytes")
    import torch

    from unsloth.models.portable_resume import _bnb_import

    torch.manual_seed(0)
    emb = torch.nn.Embedding(128, 64)
    lin = torch.nn.Linear(64, 128, bias = False)
    ref = torch.optim.AdamW([emb.weight, lin.weight], lr = 1e-3)
    for _ in range(2):
        for p in (emb.weight, lin.weight):
            p.grad = torch.randn_like(p)
        ref.step()
    saved = ref.state_dict()

    manager = bnb.optim.GlobalOptimManager.get_instance()
    manager.initialize()
    manager.register_module_override(emb, "weight", {"optim_bits": 32})
    opt = bnb.optim.AdamW8bit([emb.weight, lin.weight], lr = 1e-3)
    _bnb_import(opt, saved)
    assert opt.state[emb.weight]["state1"].dtype == torch.float32
    assert torch.equal(opt.state[emb.weight]["state1"], saved["state"][0]["exp_avg"])
    assert torch.equal(opt.state[emb.weight]["state2"], saved["state"][0]["exp_avg_sq"])
    assert opt.state[lin.weight]["state1"].dtype == torch.uint8
