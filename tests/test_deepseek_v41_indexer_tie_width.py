# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""DeepSeek-V4.1 indexer top-k: equal scores resolve to the lowest key index, so a document's selections and
log-probs do not depend on how far its row is padded (packed GRPO scores one completion at two widths)."""

import pytest

torch = pytest.importorskip("torch")

from real_accelerator import has_real_cuda  # noqa: E402  tests/_shared, on sys.path via tests/conftest.py
from unsloth.models.deepseek_v41 import indexer_score  # noqa: E402
from unsloth.models.deepseek_v41 import modeling as dsv41  # noqa: E402
from unsloth.models.deepseek_v41.configuration import DeepseekV41Config  # noqa: E402


def _stable_reference(score, k):
    return score.sort(dim = -1, descending = True, stable = True).indices[..., :k].sort(dim = -1).values


@pytest.fixture(params = ["unique_key", "checked"])
def path(request, monkeypatch):
    # Both selection paths: the unique (score, index) key for small inputs, the checked top-k for large ones.
    monkeypatch.setattr(
        indexer_score, "_UNIQUE_KEY_MAX", 1 << 40 if request.param == "unique_key" else 0
    )
    return request.param


def test_negative_zero_ties_with_zero(path):
    # -0.0 first: unfolded, it would rank below +0.0 and lose index 0.
    score = torch.tensor([[[-0.0, 0.0, 1.0, 0.0, -0.0]]])
    assert indexer_score.lowest_index_topk(score, 2).tolist() == [[[0, 2]]]


def test_lowest_index_topk_matches_a_stable_sort(path):
    g = torch.Generator().manual_seed(0)
    for _ in range(100):
        n = int(torch.randint(1, 200, (1,), generator = g))
        k = int(torch.randint(1, n + 1, (1,), generator = g))
        # Few distinct values: many ties, -inf included.
        score = torch.randint(-3, 3, (2, 4, n), generator = g).float()
        score[score == -3] = float("-inf")
        assert torch.equal(indexer_score.lowest_index_topk(score, k), _stable_reference(score, k))
        assert torch.equal(dsv41.sorted_topk_indices(score, k), _stable_reference(score, k))


def test_row_slices_give_the_same_selection(monkeypatch, path):
    g = torch.Generator().manual_seed(3)
    score = torch.randint(-2, 2, (2, 9, 40), generator = g).float()
    want = _stable_reference(score, 6)
    monkeypatch.setattr(indexer_score, "_TIE_SLICE", 41)  # one row per slice
    assert torch.equal(indexer_score.lowest_index_topk(score, 6), want)


def test_lens_hint_keeps_every_visible_pick_exact(path):
    g = torch.Generator().manual_seed(4)
    for _ in range(50):
        n = int(torch.randint(2, 120, (1,), generator = g))
        k = int(torch.randint(1, n + 1, (1,), generator = g))
        score = torch.randint(-2, 2, (2, 7, n), generator = g).float()
        score[score == -2] = float("-inf")
        lens = torch.randint(0, n + 1, (7, 1), generator = g)
        score.masked_fill_(torch.arange(n) >= lens, float("-inf"))
        got = indexer_score.lowest_index_topk(score, k, lens)
        want = _stable_reference(score, k)
        assert torch.equal(torch.where(got < lens, got, -1), torch.where(want < lens, want, -1))


def test_without_ties_the_selection_is_the_plain_top_k(path):
    g = torch.Generator().manual_seed(1)
    for n, k in ((1, 1), (16, 3), (100, 100), (257, 64)):
        score = torch.randn(3, 5, n, generator = g)
        want = score.topk(k, dim = -1).indices.sort(dim = -1).values
        assert torch.equal(indexer_score.lowest_index_topk(score, k), want)


def test_selection_does_not_depend_on_padded_width(path):
    g = torch.Generator().manual_seed(2)
    score = torch.randint(0, 2, (1, 6, 20), generator = g).float()
    for width in (20, 33, 64, 300):
        padded = torch.cat([score, score.new_full((1, 6, width - 20), float("-inf"))], dim = -1)
        assert torch.equal(indexer_score.lowest_index_topk(padded, 7), _stable_reference(score, 7))


def test_candidate_blocks_take_the_lowest_tied_blocks(path):
    logits = torch.zeros(1, 1, 16)
    keep = indexer_score.select_candidate_blocks(logits, torch.tensor([[16]]), 2, 2)
    # The last block is forced in; one more of the seven tied blocks: block 0.
    assert keep[0, 0].nonzero().flatten().tolist() == [0, 1, 14, 15]


def test_candidate_blocks_compile_without_a_graph_break(path):
    if indexer_score._LOWEST_INDEX_TOPK_OP is None:
        pytest.skip("torch.library.custom_op unavailable")
    torch._dynamo.reset()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    fn = torch.compile(indexer_score.select_candidate_blocks, backend = backend, fullgraph = True)
    logits = torch.zeros(1, 3, 16)
    lens = torch.tensor([[4], [9], [16]])
    assert torch.equal(
        fn(logits, lens, 2, 2), indexer_score.select_candidate_blocks(logits, lens, 2, 2)
    )
    targets = [str(n.target) for gm in graphs for n in gm.graph.nodes if n.op == "call_function"]
    assert any("dsv41_lowest_index_topk" in t for t in targets), targets


def test_checked_path_lens_hint_returns_in_range_indices(monkeypatch):
    monkeypatch.setattr(indexer_score, "_UNIQUE_KEY_MAX", 0)
    score = torch.full((1, 3, 10), float("-inf"))
    lens = torch.tensor([[2], [5], [10]])
    score.masked_fill_(torch.arange(10) < lens, 1.0)
    score[0, 2, 9] = 0.5  # one row without ties
    got = indexer_score.lowest_index_topk(score, 4, lens)
    assert int(got.max()) < 10
    want = _stable_reference(score, 4)
    assert torch.equal(torch.where(got < lens, got, -1), torch.where(want < lens, want, -1))


def _tiny_model():
    text = dict(
        vocab_size = 512,
        hidden_size = 64,
        moe_intermediate_size = 32,
        num_hidden_layers = 6,
        num_attention_heads = 2,
        head_dim = 32,
        qk_rope_head_dim = 8,
        q_lora_rank = 32,
        o_groups = 2,
        o_lora_rank = 16,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        sliding_window = 4,
        compress_ratios = [0, 0, 2, 2, 1, 1, 0],
        kv_source_layer_ids = [2, 4],
        index_source_layer_ids = [2, 3, 4, 5],
        candidate_source_layer_id = 4,
        candidate_topk_blocks = 2,
        candidate_block_size = 2,
        index_n_heads = 2,
        index_head_dim = 16,
        index_topk = 3,
        engram_layer_ids = [1, 4],
        engram_vocab_size = 101,
        engram_max_ngram_size = 3,
        engram_n_heads = 2,
        engram_head_dim = 32,
        engram_compressed_vocab_size = 97,
        num_nextn_predict_layers = 0,
        max_position_embeddings = 1024,
    )
    primes, offsets = dsv41.engram_layout(
        tuple(text["engram_layer_ids"]),
        text["engram_max_ngram_size"],
        text["engram_n_heads"],
        text["engram_vocab_size"],
    )
    text["engram_num_embeddings"] = [o[-1] + p[-1][-1] for o, p in zip(offsets, primes)]
    torch.manual_seed(0)
    model = dsv41.DeepseekV41ForCausalLM(DeepseekV41Config(text_config = text)).float().eval()
    model.bind_token_map([i % 97 for i in range(512)])
    for rows, layer_id in zip(text["engram_num_embeddings"], text["engram_layer_ids"]):
        model.model.set_engram_table(layer_id, torch.randn(rows, text["engram_head_dim"]) * 0.5)
    return model


def test_document_scores_the_same_at_every_padded_width(path):
    model = _tiny_model()
    seen = []

    def hook(module, args, out):
        seqlen = args[0].shape[1]
        seen.append(torch.where(out >= 0, out - seqlen, -1)[:, :23])  # rows carry offset = seqlen

    hooks = [
        m.register_forward_hook(hook)
        for m in model.modules()
        if isinstance(m, dsv41.DeepseekV41Indexer)
    ]
    g = torch.Generator().manual_seed(5)
    doc = torch.randint(3, 512, (1, 23), generator = g)
    runs = {}
    try:
        for width in (23, 48, 64):
            seen.clear()
            ids = torch.cat([doc, doc.new_full((1, width - 23), 2)], dim = 1)
            with torch.no_grad():
                logits = model(input_ids = ids).logits[0, :22].float()
            logp = torch.log_softmax(logits, -1).gather(-1, doc[0, 1:].unsqueeze(-1))
            runs[width] = (list(seen), logp)
    finally:
        for h in hooks:
            h.remove()
    sel23, lp23 = runs[23]
    assert sel23, "the indexer did not run"
    for width in (48, 64):
        sel, lp = runs[width]
        for a, b in zip(sel23, sel):
            # A narrower row may hold fewer slots (topk = min(index_topk, compressed length)): pad with -1.
            k = max(a.shape[-1], b.shape[-1])
            a = torch.nn.functional.pad(a, (0, k - a.shape[-1]), value = -1)
            b = torch.nn.functional.pad(b, (0, k - b.shape[-1]), value = -1)
            assert torch.equal(
                a, b
            ), f"selection moved at width {width}; log-probs by {float((lp - lp23).abs().max())}"
        # Selections are bitwise equal; the rest moves only by GEMM shape rounding (the MoE experts see a different
        # token count), ~5e-7 here. A tie resolved differently moves log-probs by ~1e-2.
        drift = float((lp - lp23).abs().max())
        assert drift < 1e-5, f"log-probs moved at width {width}: {drift}"


@pytest.mark.skipif(
    not has_real_cuda() or torch.version.hip is not None,
    reason = "the tie kernel runs on NVIDIA CUDA only (ROCm keeps the host-checked path)",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_cuda_checked_path_matches_without_a_host_sync(monkeypatch, dtype):
    monkeypatch.setattr(indexer_score, "_UNIQUE_KEY_MAX", 0)
    g = torch.Generator().manual_seed(6)
    for n, k in ((300, 17), (2500, 64), (5000, 1000)):
        score = torch.randint(-3, 3, (2, 33, n), generator = g).to(dtype)
        score[score == -3] = float("-inf")
        score[score == 0] = -0.0
        score[:, ::2, ::3] = 0.0
        score = score.cuda()
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            got = indexer_score.lowest_index_topk(score, k)
        finally:
            torch.cuda.set_sync_debug_mode(0)
        assert torch.equal(got.cpu(), _stable_reference(score.float().cpu(), k))
    assert not indexer_score._TIE_KERNEL_BROKEN


def test_make_fx_traces_the_top_k_as_one_opaque_op(monkeypatch):
    # A Triton launch is invisible to a make_fx / export trace: the graph must hold the opaque op, which reruns it.
    from torch.fx.experimental.proxy_tensor import make_fx

    if indexer_score._LOWEST_INDEX_TOPK_OP is None:
        pytest.skip("torch.library.custom_op is unavailable")
    monkeypatch.setattr(indexer_score, "_UNIQUE_KEY_MAX", 0)
    score = torch.zeros(3, 1025)
    gm = make_fx(lambda x: indexer_score.lowest_index_topk(x, 4))(score)
    assert any("dsv41_lowest_index_topk" in str(node.target) for node in gm.graph.nodes)
    other = torch.randint(-2, 2, (3, 1025)).float()
    assert torch.equal(gm(other), _stable_reference(other, 4))


def test_tie_kernel_failing_after_a_write_falls_back_to_exact_picks(monkeypatch):
    # A launch that raises may already have written the picks (``above`` itself without lens) and its scratch.
    def write_then_fail(score, picks, low, need, scratch):
        picks.fill_(0)
        scratch.fill_(0)
        return None

    monkeypatch.setattr(indexer_score, "_UNIQUE_KEY_MAX", 0)
    monkeypatch.setattr(indexer_score, "_tie_kernel_ok", lambda score: True)
    monkeypatch.setattr(indexer_score, "_fill_ties_on_device", write_then_fail)
    score = torch.zeros(2, 1025)
    score[1, ::3] = 1.0
    for lens in (None, torch.tensor([[1025], [700]])):
        assert torch.equal(
            indexer_score.lowest_index_topk(score, 4, lens), _stable_reference(score, 4)
        )


def test_tie_kernel_is_defined_at_module_scope():
    # Triton before 3.4 resolves ``tl`` through the kernel's module globals only.
    pytest.importorskip("triton")
    from unsloth.models.deepseek_v41 import _indexer_kernels
    for kernel in (_indexer_kernels._fill_ties_kernel, _indexer_kernels._indexer_score_kernel):
        assert "tl" in kernel.fn.__globals__


def test_jit_trace_and_pre_dispatch_make_fx_keep_the_tie_check(monkeypatch):
    # Traced on a tie-free input and replayed on a tied one: the host branch must not be baked into the trace.
    from torch.fx.experimental.proxy_tensor import make_fx

    if indexer_score._LOWEST_INDEX_TOPK_OP is None:
        pytest.skip("torch.library.custom_op is unavailable")
    monkeypatch.setattr(indexer_score, "_UNIQUE_KEY_MAX", 0)
    free = torch.arange(1025.0).expand(2, -1).contiguous()
    tied = torch.zeros(2, 1025)

    def select(x):
        return indexer_score.lowest_index_topk(x, 4)

    traces = [make_fx(select, pre_dispatch = True)(free)]
    if hasattr(torch.jit, "trace"):  # removed in torch 2.16
        traces.append(torch.jit.trace(select, (free,), check_trace = False))
    for traced in traces:
        assert torch.equal(traced(tied), _stable_reference(tied, 4))


def test_indexer_score_backward_under_a_dispatch_mode():
    from torch.utils._python_dispatch import TorchDispatchMode

    class Forward(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 8, 2, 16, generator = g).requires_grad_()
    k = torch.randn(1, 4, 16, generator = g).requires_grad_()
    w = torch.randn(1, 8, 2, generator = g).requires_grad_()
    want = torch.autograd.grad(
        indexer_score.indexer_score(q, k, w, 2).nan_to_num(0, 0, 0).sum(), (q, k, w)
    )
    with Forward():
        out = indexer_score.indexer_score(q, k, w, 2)
    got = torch.autograd.grad(out.nan_to_num(0, 0, 0).sum(), (q, k, w))
    for a, b in zip(got, want):
        assert torch.equal(a, b)


def test_tie_kernel_layout_never_copies_and_failures_stay_per_dtype(monkeypatch):
    x = torch.zeros(5, 6, 7, 33)
    assert indexer_score._row_layout(x) == [(210, 33)]
    assert indexer_score._row_layout(x.transpose(0, 1)) == [(6, 7 * 33), (5, 6 * 7 * 33), (7, 33)]
    assert indexer_score._row_layout(x[0, :, 0].T) == [(33, 1)]
    assert indexer_score._row_layout(x[0, 0, 0]) == [(1, 0)]

    class Failing:
        def __getitem__(self, grid):
            def launch(score, *args, **kwargs):
                raise RuntimeError("no bf16 build")

            return launch

    monkeypatch.setattr(indexer_score, "_TIE_KERNEL", Failing())
    monkeypatch.setattr(indexer_score, "_TIE_KERNEL_BROKEN", set())
    monkeypatch.setattr(torch.cuda, "device", lambda device: __import__("contextlib").nullcontext())
    score = torch.zeros(2, 9, dtype = torch.bfloat16)
    picks = torch.full((2, 4), 9)
    low, need = torch.zeros(2, 1, dtype = torch.bfloat16), torch.ones(2, 1, dtype = torch.int64)
    assert indexer_score._fill_ties_on_device(score, picks, low, need, picks.clone()) is None
    assert indexer_score._TIE_KERNEL_BROKEN == {(score.device, torch.bfloat16)}


@pytest.mark.skipif(
    not has_real_cuda() or torch.version.hip is not None,
    reason = "the tie kernel runs on NVIDIA CUDA only (ROCm keeps the host-checked path)",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_cuda_strided_checked_path_has_no_host_sync_and_captures(monkeypatch, dtype):
    monkeypatch.setattr(indexer_score, "_UNIQUE_KEY_MAX", 0)
    g = torch.Generator().manual_seed(7)
    layouts = (
        lambda t: t[: 4097 * 1025].view(1025, 4097).T,
        lambda t: t.view(4097, 2, 1025).transpose(0, 1),
        lambda t: t.view(1025, 2, 4097).permute(1, 2, 0),
    )
    base = torch.randint(-2, 2, (2 * 4097 * 1025,), generator = g).to(dtype).cuda()
    for layout in layouts:
        score = layout(base)
        assert not score.is_contiguous()
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            got = indexer_score.lowest_index_topk(score, 64)
        finally:
            torch.cuda.set_sync_debug_mode(0)
        assert torch.equal(got.cpu(), _stable_reference(score.float().cpu(), 64))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = indexer_score.lowest_index_topk(score, 64)
        score.copy_(torch.zeros_like(score))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.cpu(), _stable_reference(score.float().cpu(), 64))
    assert not indexer_score._TIE_KERNEL_BROKEN


class _CudaScore(torch.Tensor):
    is_cuda = property(lambda self: True)


@pytest.mark.parametrize("rocm", [True, False])
def test_rocm_never_ranks_by_the_int64_key(monkeypatch, rocm):
    """ROCm's int64 top-k returns indices past the row's end, and the candidate blocks then fault the GPU."""
    calls, real = [], indexer_score._unique_key_topk
    monkeypatch.setattr(indexer_score, "is_rocm_torch", lambda torch: rocm)
    monkeypatch.setattr(indexer_score, "_tie_kernel_ok", lambda score: False)
    monkeypatch.setattr(
        indexer_score, "_unique_key_topk", lambda *args: calls.append(1) or real(*args)
    )
    score = torch.randn(2, 7, 5).masked_fill(torch.arange(5) > 2, float("-inf"))
    got = indexer_score._lowest_index_topk(score.as_subclass(_CudaScore), 2, None)
    assert torch.equal(got.as_subclass(torch.Tensor), real(score, 2))
    assert bool(calls) is not rocm
