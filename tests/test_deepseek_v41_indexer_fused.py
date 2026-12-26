# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""DeepSeek-V4.1 fused indexer score (indexer_score.py): fp64 oracle, top-k selection, compile, kill switch."""

import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from unsloth.models.deepseek_v41 import indexer_score as IS  # noqa: E402
from unsloth.models.deepseek_v41 import modeling as dsv41  # noqa: E402

from unsloth.rocm_build import is_rocm_torch  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
fused = pytest.mark.skipif(
    not torch.cuda.is_available() or is_rocm_torch(torch), reason = "fused route is CUDA only"
)


def _dtype():
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def _old_score(
    q,
    k,
    w,
    ratio,
    row_offset = 0,
    dtype = torch.float32,
):
    """The modeling code's einsum score before this change (one chunk); dtype float64 = the oracle."""
    seqlen, n_comp = q.shape[1], k.shape[1]
    score = torch.einsum("bshd,btd->bsht", q.to(dtype), k.to(dtype))
    score = (score.relu() * w.to(dtype).unsqueeze(-1)).sum(dim = 2)
    lens = ((torch.arange(1, seqlen + 1, device = q.device) + row_offset) // ratio).unsqueeze(-1)
    return score.masked_fill(torch.arange(n_comp, device = q.device) >= lens, float("-inf"))


def _oracle(
    q,
    k,
    w,
    ratio,
    row_offset = 0,
):
    return _old_score(q, k, w, ratio, row_offset, dtype = torch.float64)


def _inputs(
    b,
    s,
    t,
    h,
    d,
    dtype,
    device,
    seed = 0,
    unit = False,
):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    q = torch.randn(b, s, h, d, generator = g).to(device, dtype)
    k = torch.randn(b, t, d, generator = g).to(device, dtype)
    w = torch.randn(b, s, h, generator = g)
    if not unit:
        w = w * (d**-0.5 * h**-0.5)
    return q, k, w.to(device)


def test_reference_matches_old_einsum_cpu():
    """The torch path (CPU / kill switch) is the old code, row-chunked. Chunks may change the last digits
    of a CPU multiply (without AVX-512 they do)."""
    q, k, w = _inputs(2, 37, 18, 4, 16, torch.float32, "cpu")
    old = IS._TORCH_BUDGET
    try:
        IS._TORCH_BUDGET = 2 * 4 * 18 * 5  # 5-row chunks
        for ratio, off in ((2, 0), (1, 0), (2, 11), (4, 3)):
            ref = _old_score(q, k[:, : (37 + off) // ratio], w, ratio, off)
            got = IS.indexer_score_reference(q, k[:, : (37 + off) // ratio], w, ratio, off)
            torch.testing.assert_close(got, ref, rtol = 1e-6, atol = 1e-6)
    finally:
        IS._TORCH_BUDGET = old


def test_cpu_routes_to_torch():
    before = IS.INDEXER_SCORE_STATS["torch"]
    q, k, w = _inputs(1, 8, 4, 2, 8, torch.float32, "cpu")
    IS.indexer_score(q, k, w, 2)
    assert IS.INDEXER_SCORE_STATS["torch"] == before + 1


CASES = [
    # b, s, t, h, d, ratio, row_offset
    (1, 64, 32, 4, 16, 2, 0),
    (2, 129, 129, 32, 128, 1, 0),
    (1, 200, 100, 8, 64, 2, 0),
    (2, 77, 50, 3, 40, 2, 23),  # odd head count, head_dim not a power of two, a later query chunk
    (1, 513, 513, 32, 128, 1, 0),
    (1, 1000, 250, 32, 128, 4, 0),
]


@fused
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("unit", [False, True])
def test_fused_vs_fp64_oracle(case, dtype, unit):
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("bf16 runs the torch path below sm80")
    b, s, t, h, d, ratio, off = case
    t = min(t, (s + off) // ratio)
    q, k, w = _inputs(b, s, t, h, d, dtype, "cuda", seed = s + t, unit = unit)
    IS._FUSED_BROKEN.clear()
    before = IS.INDEXER_SCORE_STATS["fused"]
    got = IS.indexer_score(q, k, w, ratio, off)
    assert IS.INDEXER_SCORE_STATS["fused"] == before + 1
    ref = _old_score(q, k, w, ratio, off)
    exact = _oracle(q, k, w, ratio, off)
    mask = torch.isfinite(exact)
    # same -inf mask
    assert torch.equal(torch.isfinite(got), mask) and torch.equal(torch.isfinite(ref), mask)
    err_got = (got.double() - exact)[mask].abs()
    err_ref = (ref.double() - exact)[mask].abs()
    scale = exact[mask].abs().max().item() + 1e-30
    # fp32 accumulation over d products and h heads: both within a few fp32 ulps of the magnitude
    tol = 64 * torch.finfo(torch.float32).eps * scale * (1 + h * d / 512)
    assert err_got.max().item() <= tol, (err_got.max().item(), tol)
    # no less accurate than the einsum it replaces (mean error within 1.5x)
    assert err_got.mean().item() <= 1.5 * err_ref.mean().item() + 1e-12


def test_varying_lengths_are_not_specialized_cpu():
    pytest.importorskip("triton")
    kernel = IS._build_kernel()
    names = {p.name for p in kernel.params if p.do_not_specialize}
    assert {"ratio", "row_offset", "stride_wb", "stride_ob"} <= names, names
    assert not names & {"seqlen", "n_comp"}, names


@cuda
def test_ratio_and_chunk_offset_do_not_recompile():
    dtype = _dtype()
    q, k, w = _inputs(1, 64, 16, 4, 64, dtype, "cuda")
    IS._fused(q, k, w, 4, 5)
    before = sum(len(cache[0]) for cache in IS._KERNEL.device_caches.values())
    for ratio in (1, 2, 4, 16):
        for offset in (0, 1, 13, 32):
            out = IS._fused(q, k, w, ratio, offset)
            torch.testing.assert_close(
                out, _oracle(q, k, w, ratio, offset).float(), rtol = 1e-3, atol = 1e-3
            )
    after = sum(len(cache[0]) for cache in IS._KERNEL.device_caches.values())
    assert after == before, (before, after)


@cuda
def test_mixed_dtype_keys_stay_fp32():
    """16-bit queries with fp32 keys (an fp32 k_proj): keys must not be rounded to 16 bits."""
    q, k, w = _inputs(1, 200, 100, 8, 64, _dtype(), "cuda", seed = 3)
    k = k.float() + 1e-3 * torch.randn_like(k, dtype = torch.float32)
    got = IS.indexer_score(q, k, w, 2)
    ref = _old_score(q, k, w, 2)
    exact = _oracle(q, k, w, 2)
    mask = torch.isfinite(exact)
    err_got = (got.double() - exact)[mask].abs()
    err_ref = (ref.double() - exact)[mask].abs()
    tol = 64 * torch.finfo(torch.float32).eps * exact[mask].abs().max().item() * (1 + 8 * 64 / 512)
    assert err_got.max().item() <= tol, (err_got.max().item(), tol)
    assert err_got.mean().item() <= 1.5 * err_ref.mean().item() + 1e-12


@cuda
def test_negative_control_fails():
    q, k, w = _inputs(1, 128, 64, 8, 64, _dtype(), "cuda")
    got = IS.indexer_score(q, k, w, 2) * (1 + 2**-7)
    exact = _oracle(q, k, w, 2)
    mask = torch.isfinite(exact)
    err = (got.double() - exact)[mask].abs().max().item()
    tol = 64 * torch.finfo(torch.float32).eps * exact[mask].abs().max().item() * (1 + 8 * 64 / 512)
    assert err > tol


@cuda
@pytest.mark.parametrize("ratio", [1, 2])
def test_topk_selection_matches_oracle(ratio):
    """Selected key sets: a key the fused score picks and the fp64 score does not is a near tie."""
    b, s, h, d, topk = 1, 2048, 32, 128, 512
    t = s // ratio
    q, k, w = _inputs(b, s, t, h, d, _dtype(), "cuda", seed = 7)
    got = IS.indexer_score(q, k, w, ratio)
    ref = _old_score(q, k, w, ratio)
    exact = _oracle(q, k, w, ratio)
    n = min(topk, t)
    sel = lambda x: set(
        map(
            tuple,
            torch.stack(
                torch.where(  # noqa: E731
                    torch.zeros_like(x, dtype = torch.bool).scatter_(
                        -1, x.topk(n, dim = -1).indices, True
                    )
                    & torch.isfinite(x)
                ),
                -1,
            ).tolist(),
        )
    )
    s_got, s_ref, s_exact = sel(got), sel(ref), sel(exact)
    miss_got, miss_ref = len(s_got ^ s_exact), len(s_ref ^ s_exact)
    total = len(s_exact)
    assert miss_got <= max(8, 2 * miss_ref), (miss_got, miss_ref, total)
    assert miss_got / total < 1e-3


@cuda
def test_compiled_is_one_graph_and_matches_eager():
    torch._dynamo.reset()
    q, k, w = _inputs(2, 300, 150, 32, 128, _dtype(), "cuda")

    def f(q, k, w):
        return IS.indexer_score(q, k, w, 2, 0).topk(64, dim = -1).values

    eager = f(q, k, w)
    compiled = torch.compile(f, fullgraph = True, dynamic = False)(q, k, w)
    assert torch.equal(eager, compiled)
    compiled_dyn = torch.compile(f, fullgraph = True, dynamic = True)(q, k, w)
    assert torch.equal(eager, compiled_dyn)


@fused
def test_indexer_module_fused_vs_kill_switch():
    """The real-width indexer layer: same indices as the einsum path except near ties; kill switch off = einsum."""
    code = r"""
import os, sys, json, torch
import unsloth
DT = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
from unsloth.models.deepseek_v41 import modeling as M
from unsloth.models.deepseek_v41 import indexer_score as IS
from unsloth.models.deepseek_v41.configuration import DeepseekV41Config
cfg = DeepseekV41Config(text_config = dict(num_hidden_layers = 6, n_routed_experts = 8, num_experts_per_tok = 6,
    compress_ratios = [0, 2, 2, 1, 1, 1], kv_source_layer_ids = [1, 3], index_source_layer_ids = [1, 3, 4],
    candidate_source_layer_id = 3, engram_layer_ids = [], engram_num_embeddings = [], num_nextn_predict_layers = 0,
    dspark_target_layer_ids = [])).text_config
torch.manual_seed(0)
out = {}
S = 1024
for layer in (1, 3):
    ind = M.DeepseekV41Indexer(cfg, layer).cuda().to(DT)
    with torch.no_grad():
        for p in ind.parameters():
            p.normal_(0, 0.02) if p.dim() > 1 else None
    x = torch.randn(1, S, cfg.hidden_size, device = "cuda", dtype = DT)
    qr = torch.randn(1, S, cfg.q_lora_rank, device = "cuda", dtype = DT)
    ratio = cfg.compress_ratios[layer]
    latent = torch.randn(1, S // ratio, cfg.head_dim, device = "cuda", dtype = DT)
    inv = M._inv_freq(cfg.qk_rope_head_dim, cfg.rope_theta, 0, 1.0, 32.0, 1.0).cuda()
    cos, sin = M._rope_cos_sin(torch.arange(S, device = "cuda"), inv)
    ccos, csin = M._rope_cos_sin(torch.arange(0, S, ratio, device = "cuda"), inv)
    shared = {}
    idx = ind(x, qr, latent, cos, sin, ccos, csin, S, shared = shared)
    out[layer] = idx.cpu().tolist()
out["stats"] = dict(IS.INDEXER_SCORE_STATS)
json.dump(out, open(sys.argv[1], "w"))
"""
    import json
    import tempfile

    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        for flag in ("1", "0"):
            path = os.path.join(tmp, f"{flag}.json")
            env = dict(os.environ, UNSLOTH_DSV41_INDEXER_FUSED = flag)
            subprocess.run([sys.executable, "-c", code, path], env = env, check = True)
            res[flag] = json.load(open(path))
    assert res["1"]["stats"]["fused"] == 2 and res["1"]["stats"]["torch"] == 0
    assert res["0"]["stats"]["fused"] == 0
    for layer in ("1", "3"):
        a = torch.tensor(res["1"][layer])
        b = torch.tensor(res["0"][layer])
        same = sum(len(set(x.tolist()) & set(y.tolist())) for x, y in zip(a[0], b[0]))
        total = sum(len(set(y.tolist())) for y in b[0])
        assert same / total > 0.999, (layer, same, total)


class _CudaLike:
    """Passes every shape / dtype check, so only the ROCm gate decides."""

    device = torch.device("cuda")
    dtype = torch.float32

    def __init__(self, ndim):
        self.shape = (1,) * (ndim - 1) + (64,)

    def dim(self):
        return len(self.shape)


def _supported():
    return IS._fused_supported(_CudaLike(4), _CudaLike(3), _CudaLike(3))


def test_fused_route_accepts_cuda_wheels(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu128")
    assert _supported() is True


@pytest.mark.parametrize("hip, version", [("7.13.0", "2.11.0"), (None, "2.11.0+rocm7.13.0")])
def test_fused_route_refuses_rocm_wheels(monkeypatch, hip, version):
    # AMD SDK / Radeon wheels can ship with torch.version.hip unset and only a +rocm tag in __version__.
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch, "__version__", version)
    assert _supported() is False
