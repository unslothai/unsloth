# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402


@pytest.mark.parametrize(
    "share, link_gbps, threads, expected",
    [
        (0.114, 7.88, 64, True),
        (0.184, 7.88, 64, False),
        (0.118, 15.75, 64, False),
        (0.120, 7.88, 42, False),
        # Unpriceable inputs keep today's plan.
        (None, 7.88, 64, False),
        (0.114, None, 64, False),
        (0.114, 7.88, None, False),
    ],
)
def test_cpu_experts_beat_the_cache_only_on_a_weak_link_with_many_threads(
    share, link_gbps, threads, expected
):
    assert lc._moe_cache_loses_to_cpu_experts(share, link_gbps, threads) is expected


@pytest.mark.parametrize(
    "stdout, expected",
    [
        # width.max reads x16 on an x8 slot; the current width is the real one.
        ("0, 3, 16, 8\n", pytest.approx(7.88)),
        ("0, 4, 16, 16\n", pytest.approx(31.504)),
        ("0, 3, 16, 8\n1, 4, 16, 16\n", pytest.approx(31.504)),
        ("0, [N/A], [N/A], [N/A]\n", None),
        ("0, 3, 16, 8\n1, [N/A], [N/A], [N/A]\n", pytest.approx(7.88)),
    ],
)
def test_host_link_reads_max_gen_and_current_width(monkeypatch, stdout, expected):
    from utils.hardware import gpu_query

    def fake(argv, **kw):
        assert any("pcie.link.width.current" in a for a in argv)
        return subprocess.CompletedProcess(argv, 0, stdout = stdout, stderr = "")

    monkeypatch.setattr(gpu_query, "run_nvidia_smi", fake)
    assert LlamaCppBackend._nvidia_host_link() == expected


def test_host_link_failure_is_unpriceable(monkeypatch):
    from utils.hardware import gpu_query

    def boom(argv, **kw):
        raise OSError("no nvidia-smi")

    monkeypatch.setattr(gpu_query, "run_nvidia_smi", boom)
    assert LlamaCppBackend._nvidia_host_link() is None


@pytest.mark.parametrize(
    "share, link_gbps, threads, expected",
    [
        (0.232, 7.88, 64, True),
        (0.25, 7.88, 64, False),
        (0.232, 15.75, 64, False),
        (0.232, 7.88, 42, False),
    ],
)
def test_looped_inkling_cache_loses_below_the_all_moe_floor_on_a_weak_link(
    share, link_gbps, threads, expected
):
    got = lc._moe_cache_loses_to_cpu_experts(
        share, link_gbps, threads, max_share = lc._MOE_CACHE_WEAK_LINK_MAX_SHARE_LOOP
    )
    assert got is expected
    assert lc._moe_cache_loses_to_cpu_experts(share, link_gbps, threads) is False


def _backend(arch, qwen4, all_moe):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._architecture = arch
    backend._moe_cache_on_any_spill = lambda _path: qwen4
    backend._moe_cache_all_moe = lambda _path: all_moe
    return backend


@pytest.mark.parametrize(
    "arch, qwen4, all_moe, drafter, expected",
    [
        ("qwen4exp", True, False, False, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE),
        ("qwen4exp", True, False, True, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE),
        ("inkling2_loop", False, True, False, lc._MOE_CACHE_WEAK_LINK_MAX_SHARE_LOOP),
        ("inkling2_loop", False, True, True, None),
        ("inkling2_loop", False, False, False, None),
        ("gemma4", False, False, False, None),
        ("gpt_oss", False, True, False, None),
    ],
)
def test_weak_link_share_bound_per_family(arch, qwen4, all_moe, drafter, expected):
    backend = _backend(arch, qwen4, all_moe)
    assert backend._moe_cache_weak_link_max_share("m.gguf", drafter = drafter) == expected


@pytest.mark.parametrize(
    "env, switch, expected",
    [
        ({}, {}, "48"),
        ({"A": "1"}, {"UNSLOTH_MOE_SHORT_CPU": "1"}, "48"),
        ({}, {"UNSLOTH_MOE_SHORT_CPU": "0"}, None),
        ({}, {"UNSLOTH_MOE_SHORT_CPU": "off"}, None),
        ({"GGML_OP_OFFLOAD_MIN_BATCH": "41"}, {}, None),
        ({"GGML_OP_OFFLOAD_MIN_BATCH": ""}, {}, None),
    ],
)
def test_short_cpu_env_scopes_the_offload_threshold_to_the_child(env, switch, expected):
    out = lc._moe_short_cpu_env(env, switch)
    if expected is None:
        assert out is None
        return
    assert out == {**env, "GGML_OP_OFFLOAD_MIN_BATCH": expected}
    assert "GGML_OP_OFFLOAD_MIN_BATCH" not in env


@pytest.mark.parametrize(
    "thin, switch, override, expected",
    [
        (True, {"UNSLOTH_QWEN4_THIN_SHORT_CPU": "0"}, {}, None),
        (True, {}, {}, "48"),
        (False, {"UNSLOTH_QWEN4_THIN_SHORT_CPU": "0"}, {}, "48"),
        (True, {"UNSLOTH_MOE_SHORT_CPU": "0"}, {}, None),
        (True, {}, {"GGML_OP_OFFLOAD_MIN_BATCH": "35"}, None),
    ],
)
def test_short_cpu_thin_cache_opt_in(thin, switch, override, expected):
    env = {"A": "1", **override}
    out = lc._moe_short_cpu_env(env, switch, thin = thin)
    assert env == {"A": "1", **override}
    if expected is None:
        assert out is None
    else:
        assert out == {**env, "GGML_OP_OFFLOAD_MIN_BATCH": expected}


_NEW = {"ngram_mod_flavor": "new"}
_STOCK_NGRAM = ["--spec-type", "ngram-mod", *lc._build_ngram_mod_flags(_NEW)]


@pytest.mark.parametrize(
    "caps, flags, env, engaged",
    [
        (_NEW, _STOCK_NGRAM, {}, True),
        (_NEW, _STOCK_NGRAM, {"UNSLOTH_INKLING_CPU_NGRAM": "1"}, True),
        (_NEW, _STOCK_NGRAM, {"UNSLOTH_INKLING_CPU_NGRAM": "0"}, False),
        (_NEW, _STOCK_NGRAM, {"GGML_OP_OFFLOAD_MIN_BATCH": "32"}, False),
        ({"ngram_mod_flavor": "legacy"}, _STOCK_NGRAM, {}, False),
        (_NEW, ["--spec-type", "none"], {}, False),
        (_NEW, ["--spec-type", "ngram-mod", *lc._build_ngram_mod_flags(_NEW, n_max = 16)], {}, False),
    ],
)
def test_inkling_cpu_ngram_keeps_the_verify_batch_under_32_rows(caps, flags, env, engaged):
    out = lc._inkling_cpu_ngram_flags(caps, flags, env)
    if not engaged:
        assert out is None
        return
    assert out == ["--spec-type", "ngram-mod", *lc._build_ngram_mod_flags(_NEW, n_min = 30, n_max = 30)]
    assert 1 + int(out[out.index("--spec-ngram-mod-n-max") + 1]) < 32


@pytest.mark.parametrize(
    "links, gpu_ids, expected",
    [
        # Only a selected GPU's own link counts.
        ({0: 31.5, 1: 3.94}, [1], lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK),
        ({0: 31.5, 1: 3.94}, [0], lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA),
        ({0: 31.5, 1: 3.94}, [0, 1], lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK),
        # PCIe 3 x8 and 4 x4 are unmeasured and keep the default share.
        ({0: 3.938}, [0], lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK),
        ({0: 7.88}, [0], lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA),
        ({0: 7.876}, [0], lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA),
        ({}, [0], lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA),
        ({0: 3.94}, [2], lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA),
        ({0: 3.94}, [0, 2], lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA),
    ],
)
def test_a_weak_link_on_a_selected_gpu_keeps_a_larger_expert_cache(
    monkeypatch, links, gpu_ids, expected
):
    monkeypatch.setattr(LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", True)
    monkeypatch.setattr(LlamaCppBackend, "_nvidia_host_links", staticmethod(lambda: links))
    assert LlamaCppBackend._spill_cache_share_cuda(gpu_ids) == expected


@pytest.mark.parametrize("pci_indices", [False, None])
def test_cuda_ordinals_keep_the_default_share(monkeypatch, pci_indices):
    # MIG and torch / HIP fallbacks report ordinals, which nvidia-smi's index does not name.
    monkeypatch.setattr(LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", pci_indices)
    monkeypatch.setattr(
        LlamaCppBackend, "_nvidia_host_links", staticmethod(lambda: {0: 3.94, 1: 3.94})
    )
    assert LlamaCppBackend._spill_cache_share_cuda([0]) == lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA


def test_one_load_asks_for_the_host_links_once(monkeypatch):
    from core.inference import llama_cpp
    from utils.hardware import gpu_query

    whole, half = "0, 4, 16, 16\n1, 3, 8, 8\n", "0, 4, 16, 16\n1, [N/A], 8, 8\n"
    answers, asked = [], []

    def run(argv, **_kwargs):
        asked.append(argv)
        out = answers.pop(0)
        return subprocess.CompletedProcess(argv, 0 if out else 9, stdout = out, stderr = "")

    monkeypatch.setattr(gpu_query, "run_nvidia_smi", run)
    links = LlamaCppBackend._nvidia_host_links
    both = pytest.approx({0: 31.504, 1: 7.88})
    # An empty answer and one that misses a card are asked for again.
    answers += ["", half, whole]
    with llama_cpp._load_probe_memo_scope():
        assert links() == {}
        assert links() == pytest.approx({0: 31.504})
        links().clear()
        assert links() == links() == both
        assert len(asked) == 3
    # The next load asks anew, and outside a load nothing is kept.
    answers += ["0, 3, 8, 8\n", whole, whole]
    with llama_cpp._load_probe_memo_scope():
        assert links() == links() == pytest.approx({0: 7.88})
    assert links() == links() == both
    assert len(asked) == 6


def test_a_link_narrower_than_its_maximum_is_asked_for_again(monkeypatch):
    """nvidia-smi: the current width "may be reduced when the GPU is not in use"; the maximum may not."""
    from utils.hardware import gpu_query

    resting, working = "0, 4, 16, 4\n", "0, 4, 16, 16\n"
    answers, asked = [resting, resting, working], []

    def run(argv, **_kwargs):
        asked.append(argv[1])
        return subprocess.CompletedProcess(argv, 0, stdout = answers.pop(0), stderr = "")

    monkeypatch.setattr(gpu_query, "run_nvidia_smi", run)
    links = LlamaCppBackend._nvidia_host_links
    with lc._load_probe_memo_scope():
        assert links() == links() == pytest.approx({0: 7.876})
        assert links() == links() == pytest.approx({0: 31.504})
    assert len(asked) == 3
    assert all("pcie.link.gen.max" in q and "gen.current" not in q for q in asked)


def test_the_host_links_are_read_per_gpu(monkeypatch):
    from utils.hardware import gpu_query

    out = "0, 4, 16, 16\n1, 3, 16, 4\n2, 4, 16, 8\n3, bad, 16, 16\n"
    monkeypatch.setattr(
        gpu_query,
        "run_nvidia_smi",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout = out, stderr = ""),
    )
    links = LlamaCppBackend._nvidia_host_links()
    assert links == pytest.approx({0: 31.504, 1: 3.94, 2: 15.752})


def _fake_cap(share_at):
    calls = []

    def cap_of(
        want,
        min_share = lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA,
        floor = 65536,
    ):
        calls.append(min_share)
        for ctx in range(want, floor - 1, -256):
            if share_at(ctx) >= min_share:
                return ctx, share_at(ctx)
        return floor, share_at(floor)

    return functools.partial(cap_of, min_share = lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK), calls


def _linear_share(at_floor):
    return lambda ctx: at_floor - (ctx - 65536) * 1e-6


def test_a_reachable_weak_link_share_keeps_its_context():
    cap_of, calls = _fake_cap(_linear_share(0.95))
    got, share = lc._weak_link_cache_cap(cap_of, lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK, 207872)
    assert share >= lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK and got > 65536
    assert calls == [lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK]


def test_an_unreachable_weak_link_share_keeps_the_default_share():
    # Regression: an unreachable share must not make Auto drop to the 64K floor and q8_0 KV.
    cap_of, calls = _fake_cap(_linear_share(0.854))
    got, share = lc._weak_link_cache_cap(cap_of, lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK, 207872)
    assert calls == [
        lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK,
        lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA,
    ]
    assert share >= lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA
    assert got > 65536


def test_a_q8_0_walk_after_the_weak_link_step_keeps_the_f16_context():
    q8_cap_of, calls = _fake_cap(_linear_share(0.898))
    got, share = lc._weak_link_cache_cap(
        q8_cap_of, lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK, 207872, keep_ctx = 143104
    )
    assert calls == [
        lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK,
        lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA,
    ]
    assert got == 143104 and share >= lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA


def test_a_q8_0_walk_that_holds_the_share_past_the_f16_context_keeps_its_own():
    q8_cap_of, calls = _fake_cap(_linear_share(0.98))
    got, share = lc._weak_link_cache_cap(
        q8_cap_of, lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK, 207872, keep_ctx = 131072
    )
    assert calls == [lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK]
    assert got > 131072 and share >= lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK


def test_the_keep_context_never_raises_past_the_wanted_context():
    q8_cap_of, _ = _fake_cap(_linear_share(0.8))
    got, _share = lc._weak_link_cache_cap(
        q8_cap_of, lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK, 98304, keep_ctx = 143104
    )
    assert got <= 98304
