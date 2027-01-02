# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from . import _sidecar_fit_helpers as h

WARMUP = "I cmn  common_init_: warming up the model with an empty run - please wait ..."
LOST = "E ggml_vulkan: device lost on AMD Radeon(TM) 8060S Graphics"
FAST_FAIL = 0xC0000409


@pytest.fixture
def launch(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))

    def run(
        *,
        lines = (WARMUP,),
        rc = FAST_FAIL,
        vulkan = True,
        auto = True,
        extra = None,
        fits = 262144,
        needs_no_flash = False,
    ):
        backend, gguf = h.cuda_backend(tmp_path, memory = [(0, 400_000, 400_000)], vulkan = vulkan)
        backend._can_estimate_kv = lambda: True
        backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **kw: n_ctx * 1024
        backend._context_length = 1048576

        def healthy(i, cmd):
            if needs_no_flash:
                return h.last(cmd, "--flash-attn") == "off"
            return int(h.last(cmd, "-c")) <= fits

        cmds = h.spawns(
            backend,
            gguf,
            healthy = healthy,
            crash = lambda i, cmd: None if healthy(i, cmd) else rc,
            stdout = lambda i, cmd: () if healthy(i, cmd) else lines,
            n_ctx = 496384,
            max_seq_length_auto_derived = auto,
            extra_args = extra,
        )
        assert cmds
        sizes = [int(h.last(cmd, "-c")) for cmd in cmds]
        return backend, cmds.loaded, sizes

    return run


@pytest.mark.parametrize(
    "lines",
    [
        (WARMUP,),
        (WARMUP, LOST, "E ggml_vulkan: queue.submit at ggml-vulkan.cpp:342"),
        (WARMUP, "E ggml_vulkan: device fault on AMD Radeon(TM) 8060S Graphics: hang", LOST),
    ],
)
def test_retry_at_half_the_auto_context(launch, lines):
    backend, loaded, sizes = launch(lines = lines)
    assert loaded is True
    assert sizes[0] == 496384
    assert sizes[-1] == 248064
    assert backend._effective_context_length == backend._max_context_length == sizes[-1]


def test_warmup_budget_is_shared_by_all_retries(launch):
    _, loaded, sizes = launch(fits = 0)
    assert not loaded
    assert sorted(set(sizes)) == [123904, 248064, 496384]
    assert sizes.count(123904) > 1


def test_later_flash_fallback_reports_the_context_it_inherited(launch):
    backend, loaded, sizes = launch(needs_no_flash = True)
    assert loaded is True
    assert sizes[-1] == 123904
    assert backend._effective_context_length == backend._max_context_length == sizes[-1]
    assert backend._kv_cache_context_total == sizes[-1]


@pytest.mark.parametrize(
    "options",
    [
        {"vulkan": False},
        {"auto": False},
        {"extra": ["-c", "496384"]},
        {"rc": 1},
        {"lines": ("I sched_reserve: Vulkan0 compute buffer size = 2758.79 MiB",)},
        {"lines": (WARMUP, "E failed to allocate Vulkan0 buffer")},
        {"lines": (WARMUP, "ggml-vulkan.cpp:16700: GGML_ASSERT(pipeline->compiled) failed")},
        {
            "lines": (
                WARMUP,
                "ggml_vulkan: Error: Missing op: SOFT_MAX",
                "ggml-vulkan.cpp:9120: fatal error",
            )
        },
        {"lines": (WARMUP, "I srv    load_model: initializing slots")},
    ],
)
def test_unrelated_failures_keep_the_context(launch, options):
    _, _, sizes = launch(**options)
    assert set(sizes) == {496384}
