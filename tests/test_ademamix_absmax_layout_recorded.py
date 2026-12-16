# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A 1-GPU AdEMAMix 8-bit checkpoint records its absmax1 layout, so a resume on another device decodes a ragged
tensor's slow EMA with the right block scales. The CUDA kernel writes the second EMA's scales flat from slot
n // 256 and leaves the last slot 0; the CPU kernel writes one row per EMA."""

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
    """A state as the CUDA kernel lays it out: absmax1 viewed flat, second EMA from slot n // 256, tail slot 0."""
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
    saved[KEY] = True  # written by a CUDA run, whose kernel lays absmax1 out flat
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
    # The hook is only held during the save.
    assert KEY not in opt.state_dict()


def test_layout_save_wrapper_keeps_async_checkpoints(mods):
    # A 1-GPU trainer stays unsharded for UNSLOTH_ASYNC_CHECKPOINT: the save wrapper only adds the record.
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
