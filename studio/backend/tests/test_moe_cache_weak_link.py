# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A spilled Qwen4 behind a weak PCIe link on a many-core host keeps the --fit split's CPU experts."""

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
        # RTX 5060 8 GB, PCIe 3 x8, 64 threads, UD-Q4_K_XL: CPU experts won.
        (0.114, 7.88, 64, True),
        # Same box, UD-IQ3_XXS: the cache won.
        (0.184, 7.88, 64, False),
        # RTX 5060 Ti 8 GB on PCIe 4 x8: the cache won.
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
        ("3, 16, 8\n", (pytest.approx(7.88), 3)),
        ("4, 16, 16\n", (pytest.approx(31.504), 4)),
        ("3, 16, 8\n4, 16, 16\n", (pytest.approx(31.504), 4)),
        ("[N/A], [N/A], [N/A]\n", None),
    ],
)
def test_host_link_reads_max_gen_and_current_width(monkeypatch, stdout, expected):
    from utils.hardware import gpu_query

    def fake(argv, **kw):
        assert any("pcie.link.width.current" in a for a in argv)
        return subprocess.CompletedProcess(argv, 0, stdout = stdout, stderr = "")

    monkeypatch.setattr(gpu_query, "run_nvidia_smi", fake)
    got = LlamaCppBackend._nvidia_host_link()
    if expected is None:
        assert got is None
    else:
        assert got[0] == expected[0] and got[1] == expected[1]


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
        # RTX 3090 on PCIe 3 x4 beside an RTX 6000 Ada on PCIe 4 x16: only the 3090's own link counts.
        ({0: 31.5, 1: 3.94}, [1], lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK),
        ({0: 31.5, 1: 3.94}, [0], lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA),
        ({0: 31.5, 1: 3.94}, [0, 1], lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK),
        # PCIe 4 x2 has the measured bandwidth; PCIe 3 x8 and 4 x4 are unmeasured and keep the default.
        ({0: 3.938}, [0], lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK),
        ({0: 7.88}, [0], lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA),
        ({0: 7.876}, [0], lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA),
        # An unreadable link on any selected GPU keeps the default share.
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
    # MIG listings and the torch / HIP fallbacks report ordinals, which nvidia-smi's index does not name.
    monkeypatch.setattr(LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", pci_indices)
    monkeypatch.setattr(
        LlamaCppBackend, "_nvidia_host_links", staticmethod(lambda: {0: 3.94, 1: 3.94})
    )
    assert LlamaCppBackend._spill_cache_share_cuda([0]) == lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA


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
    # Regression: 0.875 fails even at the 64K floor; Auto used to drop there and step KV to q8_0.
    cap_of, calls = _fake_cap(_linear_share(0.854))
    got, share = lc._weak_link_cache_cap(cap_of, lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK, 207872)
    assert calls == [
        lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK,
        lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA,
    ]
    assert share >= lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA
    assert got > 65536


def test_a_q8_0_walk_that_reaches_the_share_takes_no_fallback():
    # f16 misses 0.875 at the 64K floor, q8_0 holds it: the f16 walk stays at the floor so the KV step can reach it.
    cap_of, calls = _fake_cap(_linear_share(0.867))
    q8_cap_of, q8_calls = _fake_cap(_linear_share(0.898))
    got, share = lc._weak_link_cache_cap(
        cap_of, lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK, 207872, q8_cap_of = q8_cap_of
    )
    assert calls == [lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK]
    assert q8_calls == [lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK]
    assert got == 65536 and share < lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK


def test_when_neither_kv_type_reaches_the_share_the_default_share_keeps_the_context():
    cap_of, calls = _fake_cap(_linear_share(0.854))
    q8_cap_of, _ = _fake_cap(_linear_share(0.8715))
    got, share = lc._weak_link_cache_cap(
        cap_of, lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK, 207872, q8_cap_of = q8_cap_of
    )
    assert calls == [
        lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK,
        lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA,
    ]
    assert share >= lc._QWEN4_SPILL_CTX_CACHE_SHARE_CUDA and got > 65536


def test_an_f16_walk_that_reaches_the_share_never_prices_q8_0():
    cap_of, _ = _fake_cap(_linear_share(0.95))
    q8_cap_of, q8_calls = _fake_cap(_linear_share(0.97))
    got, share = lc._weak_link_cache_cap(
        cap_of, lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK, 207872, q8_cap_of = q8_cap_of
    )
    assert q8_calls == [] and share >= lc._QWEN4_SPILL_CTX_CACHE_SHARE_WEAK_LINK
