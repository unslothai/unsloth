# Unsloth Zoo - Utilities for Unsloth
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

"""float32 requested + packed (quantized) GGUF experts: one warning naming the 16-bit expert compute."""

import warnings

import pytest
import torch
from torch import nn

gp = pytest.importorskip("unsloth.models.gguf_packed")
pytest.importorskip("transformers.integrations.gguf.utils")

Q8_0 = 8


class _Config:
    tie_word_embeddings = False
    architectures = ["Tiny"]

    def get_text_config(self):
        return self


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        cols, rows, experts = 32, 4, 2
        nbytes = gp._ref.row_bytes(Q8_0, cols)
        self.gate_up_proj = nn.Parameter(
            torch.zeros((experts, rows, nbytes), dtype = torch.uint8), requires_grad = False
        )
        self._unsloth_gguf_expert_types = {"gate_up_proj": (Q8_0, cols, False)}


class _Tiny(nn.Module):
    def __init__(self, moe):
        super().__init__()
        self.config = _Config()
        self.experts = _Experts() if moe else nn.Linear(4, 4)

    def get_output_embeddings(self):
        return None


def _convert(dtype, moe = True):
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        census = gp.convert_gguf_packed_model(_Tiny(moe), dtype)
    hits = [w for w in caught if "MoE expert stacks are quantized" in str(w.message)]
    return census, hits


@pytest.fixture(autouse = True)
def _fresh():
    if gp.gguf_expert_param_class() is None:
        pytest.skip(reason = "this unsloth_zoo cannot keep GGUF experts packed")
    flag = getattr(gp, "_FLOAT32_EXPERTS_WARNED", [False])
    flag[0] = False
    yield
    flag[0] = False


def test_float32_with_packed_experts_warns_once():
    census, hits = _convert(torch.float32)
    assert census["packed_experts"] == 1
    assert len(hits) == 1
    message = str(hits[0].message)
    assert "float32" in message and "bfloat16" in message
    _, again = _convert(torch.float32)
    assert again == []


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_16bit_with_packed_experts_is_quiet(dtype):
    census, hits = _convert(dtype)
    assert census["packed_experts"] == 1 and hits == []


def test_float32_without_packed_experts_is_quiet():
    census, hits = _convert(torch.float32, moe = False)
    assert census["packed_experts"] == 0 and hits == []
