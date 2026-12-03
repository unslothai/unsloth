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
"""DeepSeek-V4.1 indexer: the sorted top-k reaches torch.compile as one opaque op, never as a sort Inductor would
generate a Triton kernel for (ptxas spends over 15 minutes on that kernel on sm80), with the eager values (CPU)."""

import pytest

torch = pytest.importorskip("torch")

from unsloth.models.deepseek_v41 import modeling as dsv41  # noqa: E402


def _scores(rows, width, seed):
    g = torch.Generator().manual_seed(seed)
    score = torch.randn(1, rows, width, generator = g)
    # rows see a growing prefix, as the indexer's causal mask leaves them
    visible = torch.arange(width) < (torch.arange(1, rows + 1) * width // rows).unsqueeze(-1)
    return score.masked_fill(~visible, float("-inf"))


def _reference(score, k):
    return score.topk(k, dim = -1, sorted = False).indices.sort(dim = -1).values


def _indexer_tail(score, k, lens, offset):
    idxs = dsv41.sorted_topk_indices(score, k)
    return torch.where(idxs < lens, idxs + offset, -1).to(torch.int32)


def test_eager_values():
    for k in (1, 7, 16):
        score = _scores(12, 16, k)
        assert torch.equal(dsv41.sorted_topk_indices(score, k), _reference(score, k))


def test_compiled_graph_holds_the_op_not_a_sort():
    if dsv41._SORTED_TOPK is None:
        pytest.skip("torch.library.custom_op unavailable")
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    fn = torch.compile(_indexer_tail, backend = backend, dynamic = True, fullgraph = True)
    for rows, width, k in ((12, 16, 8), (20, 24, 8), (9, 32, 16)):
        score = _scores(rows, width, rows)
        lens = (torch.arange(1, rows + 1) * width // rows).unsqueeze(-1)
        got = fn(score, k, lens, rows)
        want = torch.where(_reference(score, k) < lens, _reference(score, k) + rows, -1).to(
            torch.int32
        )
        assert torch.equal(got, want)
    assert graphs
    targets = [
        str(n.target)
        for gm in graphs
        for n in gm.graph.nodes
        if n.op in ("call_function", "call_method")
    ]
    assert any("dsv41_sorted_topk" in t for t in targets), targets
    assert not any(
        t in ("sort", "topk", "argsort") or t.endswith((".sort", ".topk")) for t in targets
    ), targets


def test_op_fake_shape_under_dynamic_k():
    if dsv41._SORTED_TOPK is None:
        pytest.skip("torch.library.custom_op unavailable")
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        out = dsv41._SORTED_TOPK(torch.empty(2, 5, 11), 4)
    assert tuple(out.shape) == (2, 5, 4) and out.dtype == torch.int64
