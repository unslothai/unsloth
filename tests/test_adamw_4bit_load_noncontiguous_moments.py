# Unsloth - 2x faster, 60% less memory LLM finetuning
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

"""Non-contiguous dense moments loaded into 32-bit AdamW4bit state are stored contiguous."""

import torch

from unsloth.optimizers.adamw_4bit import AdamW4bit


def test_load_state_dict_makes_32bit_moments_contiguous():
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(32, 32))
    opt = AdamW4bit([{"params": [p], "optim_bits": 32}], lr = 1e-2)
    m = torch.randn(32, 32).t()
    v = torch.rand(32, 32).t() + 0.1
    assert not m.is_contiguous() and not v.is_contiguous()
    state = {0: {"step": torch.tensor(1.0), "exp_avg": m, "exp_avg_sq": v}}
    opt.load_state_dict({"state": state, "param_groups": opt.state_dict()["param_groups"]})
    assert opt.state[p]["exp_avg"].is_contiguous()
    assert opt.state[p]["exp_avg_sq"].is_contiguous()
    assert torch.equal(opt.state[p]["exp_avg"], m)
    assert torch.equal(opt.state[p]["exp_avg_sq"], v)
