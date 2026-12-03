# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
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

"""Q-GaLore INT8 weights (weight_quant) resume on the grid they were quantized on."""

import importlib.util
import io
import os
import sys

import pytest
import torch
import torch.nn as nn

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_optimizers_dir = os.path.join(_repo_root, "unsloth", "optimizers")


def _load_module(name, filepath):
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_load_module(
    "unsloth.optimizers.q_galore_projector", os.path.join(_optimizers_dir, "q_galore_projector.py")
)
_adamw_mod = _load_module(
    "unsloth.optimizers.q_galore_adamw", os.path.join(_optimizers_dir, "q_galore_adamw.py")
)


def _bnb_steps_on(device):
    try:
        import bitsandbytes

        probe = nn.Parameter(torch.ones(2, device = device))
        probe.grad = torch.zeros(2, device = device)
        bitsandbytes.optim.AdamW32bit([probe], lr = 0.0).step()
        return True
    except Exception:
        return False


def _build(
    device,
    stochastic,
    state = None,
):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 64, bias = False)).to(device)
    if state is not None:
        model.load_state_dict(state)
    groups = _adamw_mod.make_q_galore_param_groups(
        model,
        rank = 4,
        proj_quant = False,
        weight_quant = True,
        stochastic_round = stochastic,
        weight_group_size = 32,
        target_modules = ["0"],
    )
    _adamw_mod.QGaLoreAdamW8bit.init_weight_quantization(model, groups, group_size = 32)
    _adamw_mod.install_weight_quant_hooks(model)
    return model, _adamw_mod.QGaLoreAdamW8bit(groups, lr = 1e-2)


def _step(model, optimizer, i, device):
    torch.manual_seed(100 + i)
    x = torch.randn(8, 64, device = device)
    model(x).square().sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none = True)


@pytest.mark.skipif(not _adamw_mod._HAS_BNB, reason = "bitsandbytes is required")
@pytest.mark.parametrize("stochastic", [False, True])
def test_weight_quant_resume_matches_uninterrupted(stochastic):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not _bnb_steps_on(device):
        pytest.skip(f"This bitsandbytes version cannot run an optimizer step on {device}")
    model, optimizer = _build(device, stochastic)
    # The first step's grid holds the trained weights' range; later grids are kept while values fit them.
    for i in range(3):
        _step(model, optimizer, i, device)
    weights = io.BytesIO()
    torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, weights)
    opt_state = io.BytesIO()
    torch.save(optimizer.state_dict(), opt_state)
    weights.seek(0)
    opt_state.seek(0)

    # As transformers resumes: model weights first, then the optimizer (weights_only, on the CPU).
    resumed_model, resumed = _build(device, stochastic)
    resumed_model.load_state_dict(torch.load(weights, map_location = "cpu", weights_only = True))
    resumed.load_state_dict(torch.load(opt_state, map_location = "cpu", weights_only = True))
    for i in range(3, 6):
        _step(model, optimizer, i, device)
        _step(resumed_model, resumed, i, device)
    a, b = model[0].weight, resumed_model[0].weight
    # A fresh min-max grid on resume re-rounded every weight: codes and scales drifted from the uninterrupted run.
    assert torch.equal(a._q_scales, b._q_scales)
    assert torch.equal(a._q_zeros, b._q_zeros)
    assert torch.equal(a._q_data, b._q_data)
