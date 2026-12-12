# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""DeepSeek-V4.1 indexer under torch.compile: past one chunk's budget the score is still query-chunked (one opaque op
runs the eager loop); within it the single traced chunk stays. Indices and candidate mask equal the eager path's
either way (CPU, aot_eager)."""

import os
import sys

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_deepseek_v41_indexer_chunk import SEQ, _record_calls  # noqa: E402
from test_deepseek_v41_native import _tiny_model  # noqa: E402
from unsloth.models.deepseek_v41 import indexer_score as dsv41_index  # noqa: E402
from unsloth.models.deepseek_v41 import modeling as dsv41_modeling  # noqa: E402

CHUNK_ENV = "UNSLOTH_DSV41_INDEXER_Q_CHUNK"

pytestmark = pytest.mark.skipif(
    dsv41_index._SELECT_OP is None, reason = "torch without torch.library.custom_op"
)


@pytest.mark.parametrize("small_budget", [True, False])
@pytest.mark.parametrize("chunk", [None, 7])
def test_compiled_indexer_is_chunked_and_matches_eager(monkeypatch, chunk, small_budget):
    if small_budget:
        # A few rows per chunk, so the compiled forward takes the opaque chunked op.
        monkeypatch.setattr(dsv41_modeling, "_INDEXER_SCORE_BUDGET", 64 * 8)
    if chunk is None:
        monkeypatch.delenv(CHUNK_ENV, raising = False)
    else:
        monkeypatch.setenv(CHUNK_ENV, str(chunk))
    model = _tiny_model().eval()
    torch.manual_seed(2)
    ids = torch.randint(0, 512, (2, SEQ))
    calls, handles = _record_calls(model)
    with torch.no_grad():
        model(input_ids = ids)
    for h in handles:
        h.remove()
    assert any(c[0].is_candidate_source for c in calls) and any(c[0].uses_candidates for c in calls)

    seen = []
    select_rows = dsv41_index._select_rows

    def recording(*args, **kwargs):
        seen.append(len(args[-1]))
        return select_rows(*args, **kwargs)

    monkeypatch.setattr(dsv41_index, "_select_rows", recording)
    torch._dynamo.reset()
    shared_eager, shared_compiled = {}, {}
    for module, args, _, _ in calls:
        args = list(args)
        eager = module(*args, shared_eager)
        n_eager = len(seen)
        if small_budget:
            compiled = torch.compile(module.forward, backend = "aot_eager", dynamic = True)(
                *args, shared = shared_compiled
            )
            # The compiled call reached the eager loop through the op, with the row chunks computed inside it.
            assert len(seen) == n_eager + 1
            assert seen[-1] > 1 if chunk is None else seen[-1] == -(-SEQ // chunk), seen
        else:
            # Within the budget: the single chunk is traced (the recording wrapper is not called at run time).
            compiled = torch.compile(module.forward, backend = "aot_eager", dynamic = True)(
                *args, shared = shared_compiled
            )
        assert torch.equal(compiled, eager)
        for key in ("index_k", "candidates"):
            assert (key in shared_compiled) == (key in shared_eager)
            if key in shared_eager:
                assert torch.equal(shared_compiled[key], shared_eager[key]), key
    torch._dynamo.reset()


def test_row_ranges_follow_the_budget():
    ranges = dsv41_index.indexer_row_ranges(32768, 32768, 1 << 26)
    assert ranges[0] == (0, 2048) and ranges[-1][1] == 32768 and len(ranges) == 16
    assert dsv41_index.indexer_row_ranges(0, 1, 1) == [(0, 0)]


@pytest.mark.parametrize("candidate_source", [True, False])
def test_select_op_matches_its_fake(monkeypatch, candidate_source):
    # 37 compressed positions with block size 4: a single chunk's candidate mask is a non-contiguous slice.
    monkeypatch.delenv(CHUNK_ENV, raising = False)
    torch.manual_seed(0)
    q, k, w = torch.randn(1, 40, 2, 8), torch.randn(1, 37, 8), torch.randn(1, 40, 2)
    args = (q, k, w, 1, 8, 0, None, candidate_source, 2, 4, False, 1 << 30)
    torch.library.opcheck(dsv41_index._SELECT_OP, args, test_utils = ("test_faketensor",))
