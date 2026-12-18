# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A user ngram depth above 64 must be priced, not the 64 the drafterless reserve assumed.

llama-server reserves the target's output rows at min(n_batch, slots * (n_max + 1))
(common_speculative_get_output_limits), and --spec-ngram-mod-n-max accepts up to 1024. With
Gemma-4-26B, 4 unified slots, -ub 1120 at 154,112 cells, the CPU reserve probe (the native
scheduler with the server's parked argmax chains) measured a compute buffer of 652.3 MiB at
n_max 64 and 1424.3 MiB at n_max 128 (559.8 MiB without verify rows); at -ub 512 and 256,000
cells 541.5 vs 1305.5 MiB (357.5 MiB without). Studio priced both as 64, so a user n_max 128
under-priced the plan by about 580-660 MiB.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402, I001
from test_llama_cpp_placement import _discrete_linux_host, _pinned_host_ram  # noqa: F401, E402
import test_spec_verify_rows_small_card as small  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
GEMMA_VOCAB = 262144
# (model, ubatch, ctx, slots, n_max, parked compute MiB over n_max 8): CPU reserve probe, o1 r105 probe119.tsv.
PROBE_GROWTH = [
    ("gem", 512, 65536, 4, 96, 700.001),
    ("gem", 512, 65536, 4, 128, 948.002),
    ("gem", 512, 65536, 4, 192, 948.002),
    ("gem", 512, 65536, 4, 256, 948.002),
    ("gem", 512, 154112, 4, 96, 700.001),
    ("gem", 512, 154112, 4, 128, 948.001),
    ("gem", 512, 154112, 4, 192, 948.001),
    ("gem", 512, 154112, 4, 256, 948.001),
    ("gem", 1120, 65536, 4, 96, 608.564),
    ("gem", 1120, 65536, 4, 128, 864.565),
    ("gem", 1120, 65536, 4, 192, 1376.566),
    ("gem", 1120, 65536, 4, 256, 1888.567),
    ("gem", 1120, 154112, 4, 96, 608.564),
    ("gem", 1120, 154112, 4, 128, 864.564),
    ("gem", 1120, 154112, 4, 192, 1376.565),
    ("gem", 1120, 154112, 4, 256, 1888.566),
    ("q4", 512, 65536, 4, 128, 770.792),
    ("q4", 512, 65536, 4, 256, 770.792),
    ("gem", 512, 65536, 1, 96, 118.001),
    ("gem", 512, 65536, 1, 128, 182.001),
    ("gem", 512, 65536, 1, 192, 310.001),
    ("gem", 512, 65536, 1, 256, 438.001),
    ("gem", 512, 154112, 1, 96, 21.001),
    ("gem", 512, 154112, 1, 128, 53.001),
    ("gem", 512, 154112, 1, 192, 310.001),
    ("gem", 512, 154112, 1, 256, 438.001),
    ("gem", 1120, 65536, 1, 96, 0.000),
    ("gem", 1120, 65536, 1, 128, 0.000),
    ("gem", 1120, 65536, 1, 192, 218.563),
    ("gem", 1120, 65536, 1, 256, 346.563),
    ("gem", 1120, 154112, 1, 96, 0.001),
    ("gem", 1120, 154112, 1, 128, 0.001),
    ("gem", 1120, 154112, 1, 192, 25.563),
    ("gem", 1120, 154112, 1, 256, 89.564),
    ("q4", 512, 65536, 1, 128, 151.186),
    ("q4", 512, 65536, 1, 256, 393.687),
]
VOCAB = {"gem": 262144, "q4": 248320}


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch, _discrete_linux_host):
    for name in (
        "UNSLOTH_KV_STEP",
        "UNSLOTH_NGRAM_WIDE_ROWS",
        "LLAMA_ARG_CACHE_TYPE_K",
        "LLAMA_ARG_CACHE_TYPE_V",
        "LLAMA_ARG_FLASH_ATTN",
        "LLAMA_ARG_CTX_SIZE",
        "LLAMA_ARG_SPEC_TYPE",
    ):
        monkeypatch.delenv(name, raising = False)


@pytest.mark.parametrize(
    "extras, named, default, expected",
    [
        ([], {"ngram-mod"}, False, 64),
        (["--spec-ngram-mod-n-max", "128"], {"ngram-mod"}, False, 128),
        (["--spec-ngram-mod-n-max=256"], {"ngram-mod"}, False, 256),
        (["--spec-ngram-mod-n-max", "8"], {"ngram-mod"}, False, 8),
        # --spec-default resets the mod depth to 64 when it comes later, as llama.cpp parses in order.
        (["--spec-ngram-mod-n-max", "128", "--spec-default"], set(), True, 64),
        (["--spec-default", "--spec-ngram-mod-n-max", "128"], set(), True, 128),
        (["--spec-ngram-simple-size-m", "96"], {"ngram-simple"}, False, 96),
        (["--spec-ngram-simple-size-m", "96"], {"ngram-mod"}, False, 64),
        ([], {"ngram-simple"}, False, 48),
        ([], {"ngram-cache"}, False, 8),
        (["--spec-ngram-map-k4v-size-m", "200"], {"ngram-map-k4v", "ngram-mod"}, False, 200),
        (["--spec-ngram-mod-n-max", "x"], {"ngram-mod"}, False, 64),
    ],
)
def test_rows_depth_matches_common_speculative_n_max(extras, named, default, expected):
    assert lc._extra_args_ngram_rows_n_max(extras, named, default) == expected


def _gemma(backend):
    small._qwen35_4b(backend)
    backend._vocab_size = GEMMA_VOCAB
    return backend


@pytest.mark.parametrize("n_max", [0, 8, 32, 48, 64])
def test_depths_up_to_64_price_exactly_as_before(n_max):
    backend = _gemma(LlamaCppBackend())
    for ub, par in ((512, 4), (1120, 4), (512, 1), (512, 16)):
        kw = dict(n_ubatch = ub, n_parallel = par)
        old = (
            0
            if n_max <= 0
            else backend._estimate_compute_buffer_bytes(**kw, spec_draft_n_max = n_max)
            - backend._estimate_compute_buffer_bytes(**kw)
        )
        assert backend._spec_verify_output_bytes(**kw, spec_draft_n_max = n_max) == max(0, old)


def test_rows_past_64_cost_two_vocab_rows_each_up_to_the_ubatch():
    backend = _gemma(LlamaCppBackend())
    row = GEMMA_VOCAB * 4
    p128 = backend._spec_verify_output_bytes(n_ubatch = 1120, n_parallel = 4, spec_draft_n_max = 128)
    assert p128 == (516 - 4) * 2 * row
    # The graph reserves min(ubatch, rows): past -ub 512 more depth costs nothing more.
    p512_128 = backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 4, spec_draft_n_max = 128)
    p512_1024 = backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 4, spec_draft_n_max = 1024)
    assert p512_128 == p512_1024 == (512 - 4) * 2 * row
    one = backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 1, spec_draft_n_max = 128)
    assert one == (129 - 1) * 2 * row
    # Never below the 64 price (the wide price only adds).
    p64 = backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 16, spec_draft_n_max = 64)
    p65 = backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 16, spec_draft_n_max = 65)
    assert p65 >= p64
    backend._reserves_micro_batch_outputs = True
    assert backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 4, spec_draft_n_max = 128) == 0


@pytest.mark.parametrize("model, ub, ctx, np_, n_max, growth", PROBE_GROWTH)
def test_price_covers_the_reserve_probe(model, ub, ctx, np_, n_max, growth):
    backend = _gemma(LlamaCppBackend())
    backend._vocab_size = VOCAB[model]
    priced = (
        backend._spec_verify_output_bytes(n_ubatch = ub, n_parallel = np_, spec_draft_n_max = n_max) / MIB
    )
    assert priced >= growth, (priced, growth)
    # Conservative, but not by more than the reuse the probe shows at -ub 1120 with one slot (~0.45 GiB).
    assert priced - growth <= 480, (priced, growth)


def _plan(
    tmp_path,
    free_mib,
    extras,
    monkeypatch = None,
    wide_rows = None,
):
    if monkeypatch is not None and wide_rows is not None:
        monkeypatch.setenv("UNSLOTH_NGRAM_WIDE_ROWS", wide_rows)
    tmp_path.mkdir(parents = True, exist_ok = True)
    backend, gguf = placement._backend(
        tmp_path, vulkan = False, memory = [(0, free_mib, small.TOTAL_3070)]
    )
    backend._get_gguf_size_bytes = lambda _path: 2912109728
    backend._read_gguf_metadata = lambda _path: small._qwen35_4b(backend)
    del backend._can_estimate_kv
    caps = {
        **backend.probe_server_capabilities(),
        "supports_kv_unified": True,
        "supports_flash_attn": True,
        "supports_ngram_mod": True,
        "ngram_mod_flavor": "new",
    }
    backend.probe_server_capabilities = lambda _binary = None: caps
    result = placement._launch(
        backend,
        gguf,
        model_identifier = "unsloth/Qwen3.5-4B-GGUF",
        n_ctx = 0,
        n_parallel = 4,
        extra_args = tuple(extras),
    )
    cmd = result["cmd"]

    def flag(name):
        return cmd[len(cmd) - 1 - cmd[::-1].index(name) + 1] if name in cmd else None

    return cmd, int(flag("-c")), flag("--cache-type-k")


MOD = ("--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "8")


def test_wide_user_depth_shrinks_the_plan_and_the_switch_restores_it(tmp_path, monkeypatch):
    free = small.FREE_3070[0]
    _, c64, k64 = _plan(tmp_path / "n64", free, (*MOD, "--spec-ngram-mod-n-max", "64"))
    _, c32, k32 = _plan(tmp_path / "n32", free, (*MOD, "--spec-ngram-mod-n-max", "32"))
    cmd128, c128, k128 = _plan(tmp_path / "n128", free, (*MOD, "--spec-ngram-mod-n-max", "128"))
    _, c128_off, k128_off = _plan(
        tmp_path / "n128off", free, (*MOD, "--spec-ngram-mod-n-max", "128"), monkeypatch, "0"
    )
    assert "128" in cmd128 and "--fit" in cmd128 and cmd128[cmd128.index("--fit") + 1] == "off"
    # Depths up to 64 plan as before; the kill switch plans 128 as 64 did (today's launch).
    assert (c32, k32) == (c64, k64)
    assert (c128_off, k128_off) == (c64, k64)
    # 128 reserves 2 vocab rows per verify row (about 485 MiB more on this vocab): less context or a lighter KV type.
    assert (c128, k128) != (c64, k64)
    if k128 == k64:
        assert c128 < c64


def test_depth_alone_in_extras_prices_studios_own_ngram_launch(tmp_path):
    # No --spec-type: Studio emits --spec-default itself and the extras' depth follows it, so llama.cpp drafts 128.
    free = small.FREE_3070[0]
    cmd0, c0, k0 = _plan(tmp_path / "none", free, ())
    _, c64, k64 = _plan(tmp_path / "n64", free, ("--spec-ngram-mod-n-max", "64"))
    cmd128, c128, k128 = _plan(tmp_path / "n128", free, ("--spec-ngram-mod-n-max", "128"))
    assert "--spec-default" in cmd0 and "--spec-default" in cmd128
    assert cmd128.index("--spec-ngram-mod-n-max") > cmd128.index("--spec-default")
    assert (c64, k64) == (c0, k0)
    assert (c128, k128) != (c0, k0)
    if k128 == k0:
        assert c128 < c0
