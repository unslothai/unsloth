# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools
import os
import sys
import types

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = "unsloth_ademamix_absmax1_flat"


@pytest.fixture(scope = "module")
def mods():
    # The modules only, without the GPU unsloth import.
    pkg = types.ModuleType("_rfx_models")
    pkg.__path__ = [os.path.join(_ROOT, "unsloth", "models")]
    sys.modules[pkg.__name__] = pkg
    from _rfx_models import fsdp2_bnb_optim as bo, portable_resume as pr

    yield bo, pr
    for name in [n for n in sys.modules if n == "_rfx_models" or n.startswith("_rfx_models.")]:
        del sys.modules[name]


def _flat_checkpoint(n = 4097):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros(n))
    p = model.weight
    opt = bnb.optim.AdEMAMix8bit([p], lr = 1e-3)
    opt.init_state(opt.param_groups[0], p, 0, 0)
    raw = opt.state[p]
    raw["step"] = 2
    raw["state1"].fill_(raw["qmap1"].argmax().item())
    flat = raw["absmax1"].view(-1)
    blocks = raw["absmax1"].shape[1]
    flat[:-1] = torch.arange(1, 2 * blocks, dtype = flat.dtype)
    flat[-1] = 0
    second = n // 256
    expected = (
        raw["qmap1"][raw["state1"][1].long()]
        * flat[second : second + blocks].repeat_interleave(256)[:n]
    )
    return model, opt, expected


def _resume_slow_ema(bo, pr, model, saved):
    receiver = bnb.optim.AdEMAMix8bit([model.weight], lr = 1e-3)
    assert bo.localize_bnb_optimizer(receiver)
    saved["param_groups"][0]["param_names"] = ["weight"]
    return pr.as_named_state(model, receiver, saved)["state"]["weight"]["state1"][1]


def test_recorded_flat_layout_decodes_on_cpu(mods):
    bo, pr = mods
    model, opt, expected = _flat_checkpoint()
    saved = opt.state_dict()
    saved[KEY] = True
    out = _resume_slow_ema(bo, pr, model, saved)
    torch.testing.assert_close(out, expected, rtol = 0, atol = 0)


def test_the_layout_hook_records_the_writers_kernel(mods, monkeypatch):
    bo, pr = mods
    _, opt, _ = _flat_checkpoint()
    for flat in (True, False):
        monkeypatch.setattr(bo, "_ademamix_flat_absmax", lambda device_type: flat)
        handle = opt.register_state_dict_post_hook(bo.ademamix_layout_hook)
        assert opt.state_dict()[KEY] is flat
        handle.remove()


def test_recorded_row_layout_is_kept(mods):
    bo, pr = mods
    model, opt, _ = _flat_checkpoint()
    saved = opt.state_dict()
    saved[KEY] = False
    raw = opt.state[model.weight]
    blocks = raw["absmax1"].shape[1]
    want = (
        raw["qmap1"][raw["state1"][1].long()]
        * raw["absmax1"][1].repeat_interleave(256)[: model.weight.numel()]
    )
    torch.testing.assert_close(_resume_slow_ema(bo, pr, model, saved), want, rtol = 0, atol = 0)
    assert blocks == 17


def test_trainer_save_records_the_layout(mods, monkeypatch, tmp_path):
    bo, pr = mods
    model, opt, _ = _flat_checkpoint()
    monkeypatch.setattr(bo, "_ademamix_flat_absmax", lambda device_type: True)

    class Trainer:
        def _load_optimizer_and_scheduler(self, checkpoint):
            pass

        def _save_optimizer_and_scheduler(self, output_dir):
            torch.save(self.optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))

    trainer = Trainer()
    trainer.model = model
    trainer.optimizer = opt
    assert pr.install_portable_resume(trainer)
    trainer._save_optimizer_and_scheduler(str(tmp_path))
    saved = torch.load(tmp_path / "optimizer.pt", weights_only = False)
    assert saved[KEY] is True
    assert KEY not in opt.state_dict()


def test_layout_save_wrapper_keeps_async_checkpoints(mods):
    bo, pr = mods
    from _rfx_models import _async_checkpoint as ac

    class Trainer:
        args = None

        def _load_optimizer_and_scheduler(self, checkpoint):
            pass

        def _save_optimizer_and_scheduler(self, output_dir):
            pass

    trainer = Trainer()
    trainer.model = torch.nn.Linear(4, 4)
    trainer.optimizer = torch.optim.AdamW(trainer.model.parameters())
    assert not ac._sharded(trainer)
    assert pr.install_portable_resume(trainer)
    assert "_save_optimizer_and_scheduler" in trainer.__dict__
    assert not ac._sharded(trainer)
    # A trainer that already replaced the save (tensor / expert parallel) stays sharded.
    other = Trainer()
    other.model = trainer.model
    other.optimizer = trainer.optimizer
    other._save_optimizer_and_scheduler = lambda output_dir: None
    assert pr.install_portable_resume(other)
    assert ac._sharded(other)
    # A later per-instance wrapper of the layout save is a real replacement.
    save = trainer._save_optimizer_and_scheduler
    trainer._save_optimizer_and_scheduler = functools.wraps(save)(
        lambda output_dir: save(output_dir)
    )
    assert ac._sharded(trainer)


def test_recorded_flat_layout_switches_to_32bit_on_cpu(mods):
    bo, pr = mods
    model, opt, expected = _flat_checkpoint()
    saved = opt.state_dict()
    saved[KEY] = True
    receiver = bnb.optim.AdEMAMix8bit([model.weight], lr = 1e-3, min_8bit_size = 10**9)
    entry = pr._adapt_bnb_moment_precision(receiver, saved)["state"][0]
    raw = next((v for v in entry.values() if isinstance(v, dict)), entry)
    assert raw["state1"].dtype == torch.float32
    torch.testing.assert_close(raw["state1"][1], expected, rtol = 0, atol = 0)


def test_a_flat_record_wins_over_a_stale_tail(mods):
    # The flat kernel never writes the last slot, so a value left by an earlier row layout must not flip it.
    bo, _ = mods
    absmax = torch.arange(1, 35, dtype = torch.float32).view(2, 17)
    assert bo._ademamix_saved_offset(absmax, 4097, "flat") == 16
    assert bo._ademamix_saved_offset(absmax, 4097, "row") == 17
    # Unrecorded: a nonzero tail still proves the row layout.
    assert bo._ademamix_saved_offset(absmax, 4097, torch.device("cpu")) == 17


def test_unrecorded_8bit_state_is_not_relaid(mods, monkeypatch):
    bo, pr = mods
    model, opt, _ = _flat_checkpoint()
    saved = opt.state_dict()
    raw = opt.state[model.weight]
    raw["absmax1"].view(-1)[-1] = 99.0  # stale row-era tail on a CUDA-written state
    monkeypatch.setattr(bo, "_ademamix_flat_absmax", lambda device_type: True)
    receiver = bnb.optim.AdEMAMix8bit([model.weight], lr = 1e-3)
    assert pr._adapt_bnb_moment_precision(receiver, saved) is saved


def test_mixed_device_kinds_record_nothing(mods, monkeypatch):
    bo, _ = mods
    _, opt, _ = _flat_checkpoint()
    monkeypatch.setattr(bo, "_ademamix_flat_absmax", lambda device_type: device_type == "meta")
    opt.param_groups[0]["params"].append(torch.nn.Parameter(torch.zeros(3, device = "meta")))
    handle = opt.register_state_dict_post_hook(bo.ademamix_layout_hook)
    try:
        assert KEY not in opt.state_dict()
    finally:
        handle.remove()
        opt.param_groups[0]["params"].pop()


def test_recorded_flat_layout_stays_8bit_on_cpu(mods):
    # Default resume: the receiver stays 8-bit, so the CPU kernel needs absmax1 one row per EMA.
    bo, pr = mods
    model, opt, expected = _flat_checkpoint()
    saved = opt.state_dict()
    saved[KEY] = True
    receiver = bnb.optim.AdEMAMix8bit([model.weight], lr = 1e-3)
    receiver.load_state_dict(pr._prepare_packed_adam(None, receiver, saved))
    raw = receiver.state[model.weight]
    assert raw["state1"].dtype == torch.uint8
    slow = raw["qmap1"][raw["state1"][1].long()] * raw["absmax1"][1].repeat_interleave(256)[:4097]
    torch.testing.assert_close(slow, expected, rtol = 0, atol = 0)


def test_row_checkpoint_is_requantized_for_a_flat_kernel(mods, monkeypatch):
    bo, pr = mods
    model, opt, _ = _flat_checkpoint()
    saved = opt.state_dict()
    saved[KEY] = False
    dense = bo._dequantize(opt.state[model.weight], "state1", "cpu", stepped_on = "row")
    monkeypatch.setattr(bo, "_ademamix_flat_absmax", lambda device_type: True)
    receiver = bnb.optim.AdEMAMix8bit([model.weight], lr = 1e-3)
    entry = pr._adapt_bnb_moment_precision(receiver, saved)["state"][0]
    raw = next((v for v in entry.values() if isinstance(v, dict)), entry)
    assert raw["absmax1"].reshape(-1)[-1].item() == 0
    out = bo._dequantize(raw, "state1", "cpu", stepped_on = "flat")
    # Only the first EMA's tail block shares its scale with the second EMA's first block, so only it requantizes.
    torch.testing.assert_close(out[1], dense[1], rtol = 0, atol = 0)
    torch.testing.assert_close(out[0, :4096], dense[0, :4096], rtol = 0, atol = 0)
    torch.testing.assert_close(out[0, 4096:], dense[0, 4096:], rtol = 0.02, atol = 0)


def test_a_failed_probe_is_not_recorded(mods, monkeypatch):
    bo, _ = mods
    _, opt, _ = _flat_checkpoint()
    monkeypatch.setattr(bo, "_ADEMAMIX_PROBE_FAILED", {"cpu"})
    monkeypatch.setattr(bo, "_ademamix_flat_absmax", lambda device_type: True)
    handle = opt.register_state_dict_post_hook(bo.ademamix_layout_hook)
    try:
        assert KEY not in opt.state_dict()
    finally:
        handle.remove()
