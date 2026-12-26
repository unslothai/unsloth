# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""The one-kernel mixing of a new token against the module's loop."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from real_accelerator import has_real_cuda

_INTERPRETED = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("mixing_kernel", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
torch.manual_seed(0)
worst = 0.0
for shape, hc, rounds in (((3, 1), 4, 20), ((17, 2), 4, 3), ((5, 1), 2, 1)):
    comb = (torch.randn(*shape, hc, hc) * 3).softmax(-1) + 1e-6
    want = comb.double()
    want = want / (want.sum(-2, keepdim = True) + 1e-6)
    for _ in range(rounds - 1):
        want = want / (want.sum(-1, keepdim = True) + 1e-6)
        want = want / (want.sum(-2, keepdim = True) + 1e-6)
    got = module.mixing_rounds(comb, rounds, 1e-6)
    assert got.shape == comb.shape
    worst = max(worst, float((got.double() - want).abs().max()))
print("WORST", worst)
"""


def test_the_kernel_equals_the_loop_in_the_interpreter():
    pytest.importorskip("triton")
    path = Path(__file__).resolve().parents[1] / "unsloth/models/deepseek_v41/_mixing_kernel.py"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "2")
    run = subprocess.run(
        [sys.executable, "-c", _INTERPRETED, str(path)],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    line = next((l for l in run.stdout.splitlines() if l.startswith("WORST ")), None)
    assert line is not None, run.stderr[-2000:]
    assert float(line.split()[1]) < 1e-6


def test_the_rest_of_the_step_equals_the_module():
    from unsloth.models.deepseek_v41 import modeling
    from unsloth.models.deepseek_v41.configuration import DeepseekV41TextConfig

    config = DeepseekV41TextConfig(
        hidden_size = 32,
        num_hidden_layers = 1,
        engram_layer_ids = [],
        kv_source_layer_ids = [],
        index_source_layer_ids = [],
        compress_ratios = [0],
    )
    hc = modeling.DeepseekV41HyperConnection(config)
    with torch.no_grad():
        hc.fn.normal_(), hc.base.normal_(), hc.scale.normal_()
    x = torch.randn(3, 1, config.hc_mult, 32)

    def rounds(comb, count, eps):
        comb = comb / (comb.sum(-2, keepdim = True) + eps)
        for _ in range(count - 1):
            comb = comb / (comb.sum(-1, keepdim = True) + eps)
            comb = comb / (comb.sum(-2, keepdim = True) + eps)
        return comb

    for got, want in zip(modeling._mixing_in_one_kernel(hc, x, rounds), hc(x)):
        assert torch.equal(got, want)


class _OnCard(torch.Tensor):
    is_cuda = True


def test_an_offloaded_layer_leaves_the_kernel_to_the_others(monkeypatch):
    import contextlib

    from accelerate.hooks import attach_align_device_hook

    from unsloth.models.deepseek_v41 import modeling
    from unsloth.models.deepseek_v41.configuration import DeepseekV41TextConfig

    config = DeepseekV41TextConfig(
        hidden_size = 32,
        num_hidden_layers = 1,
        engram_layer_ids = [],
        kv_source_layer_ids = [],
        index_source_layer_ids = [],
        compress_ratios = [0],
    )
    chain = [modeling.DeepseekV41HyperConnection(config) for _ in range(4)]
    with torch.no_grad():
        for hc in chain:
            hc.fn.normal_(), hc.base.normal_(), hc.scale.normal_()
    x = torch.randn(3, 1, config.hc_mult, 32)
    want = [hc(x) for hc in chain]
    weights = {name: value.clone() for name, value in chain[1].state_dict().items()}
    attach_align_device_hook(chain[1], execution_device = "cpu", offload = True, weights_map = weights)
    launches = []

    def rounds(comb, count, eps):
        launches.append(count)
        comb = comb / (comb.sum(-2, keepdim = True) + eps)
        for _ in range(count - 1):
            comb = comb / (comb.sum(-1, keepdim = True) + eps)
            comb = comb / (comb.sum(-2, keepdim = True) + eps)
        return comb

    monkeypatch.setattr(modeling, "_MIXING_ROUNDS", {"kernel": rounds, "failed": False})
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.version, "hip", None)
    for hc, expected in zip(chain, want):
        for got, value in zip(modeling._token_mixing(hc, x.as_subclass(_OnCard)), expected):
            assert torch.equal(got.as_subclass(torch.Tensor), value)
    assert len(launches) == 3
    assert not modeling._MIXING_ROUNDS["failed"]


@pytest.mark.skipif(
    not has_real_cuda() or torch.version.hip is not None,
    reason = "NVIDIA card",
)
def test_on_a_card():
    from unsloth.models.deepseek_v41 import modeling
    from unsloth.models.deepseek_v41._mixing_kernel import mixing_rounds

    comb = (torch.randn(5, 1, 4, 4, device = "cuda") * 3).softmax(-1) + 1e-6
    want = comb.double()
    want = want / (want.sum(-2, keepdim = True) + 1e-6)
    for _ in range(19):
        want = want / (want.sum(-1, keepdim = True) + 1e-6)
        want = want / (want.sum(-2, keepdim = True) + 1e-6)
    assert (mixing_rounds(comb, 20, 1e-6).double() - want).abs().max() < 1e-6
    assert not modeling._MIXING_ROUNDS["failed"]
