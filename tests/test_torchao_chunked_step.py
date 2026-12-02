# Unsloth - 2x faster, 60% less VRAM LLM training and finetuning
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""torchao low-bit AdamW steps large weights in row chunks: the same update, smaller optimizer-step temporaries."""

import importlib.util
import os
import sys
import types

import pytest
import torch

torchao_optim = pytest.importorskip("torchao.optim")

HERE = os.path.dirname(os.path.abspath(__file__))
OPT_DIR = os.path.join(HERE, os.pardir, "unsloth", "optimizers")


def _load(name):
    path = os.path.join(OPT_DIR, name + ".py")
    spec = importlib.util.spec_from_file_location("_g_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(
    cls,
    chunk,
    device,
    monkeypatch,
    steps = 3,
):
    chunked = _load("torchao_chunked_step")
    monkeypatch.setenv("UNSLOTH_TORCHAO_CHUNK_ELEMENTS", str(256 * 64))
    gen = torch.Generator().manual_seed(0)
    big = torch.nn.Parameter(torch.randn(1000, 64, generator = gen).to(device))
    small = torch.nn.Parameter(torch.randn(10, 8, generator = gen).to(device))
    grads = [
        (torch.randn(1000, 64, generator = gen) * 1e-2, torch.randn(10, 8, generator = gen))
        for _ in range(steps)
    ]
    opt = cls([big, small], lr = 1e-2, weight_decay = 0.1)
    if chunk:
        assert chunked.chunk_torchao_low_bit_step(opt)
    for g_big, g_small in grads:
        big.grad = g_big.to(device)
        small.grad = g_small.to(device)
        opt.step()
        assert big.grad is not None  # the hidden gradient is put back
    state = opt.state[big]
    return (
        big.detach().cpu(),
        small.detach().cpu(),
        state["exp_avg"].dequantize().cpu(),
        state["exp_avg_sq"].dequantize().cpu(),
        float(state["step"]),
        dict(chunked.STATS),
    )


@pytest.mark.parametrize("name", ["AdamW4bit", "AdamW8bit"])
def test_chunked_step_matches_torchao(name, monkeypatch):
    cls = getattr(torchao_optim, name)
    ref = _run(cls, False, "cpu", monkeypatch)
    out = _run(cls, True, "cpu", monkeypatch)
    for a, b in zip(ref[:4], out[:4]):
        assert torch.equal(a, b)
    assert ref[4] == out[4] == 3.0
    # 1000 rows of 64 in chunks of 256 rows: 4 slices per step, 3 steps.
    assert out[5]["chunked_params"] == 3 and out[5]["chunk_calls"] == 12


def test_kill_switch(monkeypatch):
    chunked = _load("torchao_chunked_step")
    monkeypatch.setenv("UNSLOTH_TORCHAO_CHUNKED_STEP", "0")
    opt = torchao_optim.AdamW4bit([torch.nn.Parameter(torch.randn(1000, 64))], lr = 1e-3)
    assert not chunked.chunk_torchao_low_bit_step(opt)


def test_trainer_hook_installs_it():
    """The Trainer.create_scheduler patch chunks a torchao low-bit optimizer, also under accelerate's wrapper."""
    # The optimizers directory as a package of its own, so its relative import resolves without importing Unsloth.
    package = types.ModuleType("_unsloth_optimizers_under_test")
    package.__path__ = [os.path.abspath(OPT_DIR)]
    sys.modules[package.__name__] = package
    name = package.__name__ + ".bf16_stochastic_rounding"
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(OPT_DIR, "bf16_stochastic_rounding.py")
    )
    sr = importlib.util.module_from_spec(spec)
    sys.modules[name] = sr
    spec.loader.exec_module(sr)

    class Trainer:
        lr_scheduler = None
        model = None
        args = None

        def create_scheduler(
            self,
            num_training_steps,
            optimizer = None,
        ):
            return None

    class Wrapped:
        def __init__(self, inner):
            self.optimizer = inner
            self.param_groups = inner.param_groups

    sr.patch_trainer_bf16_stochastic_rounding(Trainer)
    inner = torchao_optim.AdamW4bit([torch.nn.Parameter(torch.randn(1000, 64))], lr = 1e-3)
    trainer = Trainer()
    trainer.optimizer = Wrapped(inner)
    trainer.create_scheduler(10)
    assert getattr(inner, "_unsloth_torchao_chunked_step", False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA memory check")
def test_step_transient_shrinks_on_gpu(monkeypatch):
    chunked = _load("torchao_chunked_step")
    monkeypatch.delenv("UNSLOTH_TORCHAO_CHUNK_ELEMENTS", raising = False)
    peaks = {}
    for chunk in (False, True):
        p = torch.nn.Parameter(torch.randn(16384, 4096, device = "cuda", dtype = torch.bfloat16))
        opt = torchao_optim.AdamW4bit([p], lr = 1e-5)
        if chunk:
            assert chunked.chunk_torchao_low_bit_step(opt)
        p.grad = torch.randn_like(p)
        opt.step()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        opt.step()
        torch.cuda.synchronize()
        peaks[chunk] = torch.cuda.max_memory_allocated() - base
        del opt, p
        torch.cuda.empty_cache()
    # 64M elements: torchao holds ~24 bytes / element at once; 16M-element chunks hold a quarter of that.
    assert peaks[True] < 0.4 * peaks[False], peaks
