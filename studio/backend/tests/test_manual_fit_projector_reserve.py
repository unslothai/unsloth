# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Manual mode + Auto layers: the GPU vision projector must not abort the fitted load (discussion 213)."""

from __future__ import annotations

import pytest

from core.inference import llama_cpp as lc

from . import _sidecar_fit_helpers as h

RTX3090 = ((0, 24_142, 24_576),)
GGUF_217GB = 217 * h.GIB
MMPROJ_F16 = 926 * h.MIB
PROJECTOR_OOM = (
    "E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 926.00 MiB on device 0: cudaMalloc failed: out of memory",
    "E alloc_tensor_range: failed to allocate CUDA0 buffer of size 970985472",
    "ggml/src/ggml-backend.cpp:329: GGML_ASSERT(buffer) failed",
)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FIT_RESERVE_SIDECARS", raising = False)


def _backend(
    tmp_path,
    *,
    gguf_bytes = GGUF_217GB,
    memory = RTX3090,
):
    backend, gguf = h.cuda_backend(tmp_path, memory = memory)
    mmproj = tmp_path / "mmproj-F16.gguf"
    mmproj.write_bytes(b"clip")
    backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)
    backend._mmproj_vram_bytes = lambda _path: MMPROJ_F16
    backend._get_gguf_size_bytes = lambda path: (
        8 * h.GIB
        if "dspark" in str(path)
        else (MMPROJ_F16 if "mmproj" in str(path) else gguf_bytes)
    )
    caps = dict(h.CAPS, supports_no_mmproj_offload = True)
    backend.probe_server_capabilities = lambda _binary = None: dict(caps)
    return backend, gguf


def _load(
    backend,
    gguf,
    tmp_path,
    extra_args = None,
    **kw,
):
    def crash(_i, cmd):
        return -6 if "--mmproj" in cmd and "--no-mmproj-offload" not in cmd else None

    def stdout(_i, cmd):
        return PROJECTOR_OOM if crash(_i, cmd) else ("srv  server_run_i: model loaded",)

    return h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: crash(i, cmd) is None,
        crash = crash,
        stdout = stdout,
        n_ctx = 1040768,
        is_vision = True,
        dspark_draft_path = h.sidecar(tmp_path),
        extra_args = tuple(extra_args) if extra_args else None,
        **h.MANUAL_AUTO,
        **kw,
    )


def test_discussion_213_load_runs_the_projector_on_cpu_first_try(tmp_path):
    backend, gguf = _backend(tmp_path)
    cmds = _load(backend, gguf, tmp_path)
    assert cmds.loaded
    assert len(cmds) == 1, [c[-6:] for c in cmds]
    assert "--mmproj" in cmds[0] and "--no-mmproj-offload" in cmds[0]


def test_kill_switch_restores_the_crash_and_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FIT_RESERVE_SIDECARS", "0")
    backend, gguf = _backend(tmp_path)
    cmds = _load(backend, gguf, tmp_path)
    assert "--no-mmproj-offload" not in cmds[0]


def test_explicit_mmproj_offload_keeps_it_on_the_gpu_with_a_reserve(tmp_path):
    backend, gguf = _backend(tmp_path)
    cmds = _load(backend, gguf, tmp_path, extra_args = ["--mmproj-offload"])
    assert "--no-mmproj-offload" not in cmds[0]
    assert int(h.last(cmds[0], "--fit-target")) >= 512 + 926 + lc._MMPROJ_FIT_COMPUTE_MIB


def test_a_load_that_fits_keeps_the_projector_on_gpu_and_reserves_it(tmp_path):
    backend, gguf = _backend(tmp_path, gguf_bytes = 4 * h.GIB)
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: True,
        n_ctx = 8192,
        is_vision = True,
        **h.MANUAL_AUTO,
    )
    assert len(cmds) == 1
    assert "--no-mmproj-offload" not in cmds[0]
    assert h.last(cmds[0], "--fit-target") == str(512 + 926 + lc._MMPROJ_FIT_COMPUTE_MIB)


def test_a_server_that_prices_the_projector_gets_no_double_reserve(tmp_path, monkeypatch):
    monkeypatch.setattr(
        lc, "_fitter_has_marker", lambda _b, markers: markers is lc._FIT_PRICES_MMPROJ_MARKERS
    )
    backend, gguf = _backend(tmp_path, gguf_bytes = 4 * h.GIB)
    cmds = h.spawns(
        backend, gguf, healthy = lambda i, cmd: True, n_ctx = 8192, is_vision = True, **h.MANUAL_AUTO
    )
    assert "--no-mmproj-offload" not in cmds[0]
    assert h.last(cmds[0], "--fit-target") == "512"


@pytest.mark.parametrize(
    "kw, want",
    [
        (dict(weights_bytes = GGUF_217GB, gpu_free_mib = [24_142]), ("pin", 0)),
        (dict(weights_bytes = 4 * h.GIB, gpu_free_mib = [24_142]), ("reserve", 926 + 256)),
        (dict(weights_bytes = GGUF_217GB, gpu_free_mib = []), ("reserve", 926 + 256)),
        (
            dict(weights_bytes = GGUF_217GB, gpu_free_mib = [24_142], user_offload = True),
            ("reserve", 926 + 256),
        ),
        (
            dict(weights_bytes = GGUF_217GB, gpu_free_mib = [24_142], can_pin = False),
            ("reserve", 926 + 256),
        ),
        (dict(weights_bytes = 280 * h.GIB, gpu_free_mib = [48_000] * 3), ("pin", 0)),
        (
            dict(weights_bytes = 4 * h.GIB, gpu_free_mib = [24_142], fitter_prices_mmproj = True),
            ("reserve", 0),
        ),
        (
            dict(weights_bytes = GGUF_217GB, gpu_free_mib = [24_142], fitter_prices_mmproj = True),
            ("pin", 0),
        ),
        (
            dict(
                weights_bytes = GGUF_217GB,
                gpu_free_mib = [24_142],
                fitter_prices_mmproj = True,
                fitter_spills_sidecars = True,
            ),
            ("reserve", 0),
        ),
    ],
    ids = [
        "spills",
        "fits",
        "no-probe",
        "user-offload",
        "old-server",
        "three-cards",
        "priced-fits",
        "priced-spills",
        "server-spills",
    ],
)
def test_projector_plan(kw, want):
    args = dict(kv_bytes = 0, draft_bytes = 0, mmproj_bytes = MMPROJ_F16, user_offload = None, can_pin = True)
    args.update(kw)
    assert lc._manual_fit_projector_plan(**args) == want


@pytest.mark.parametrize("mode", ["auto", "manual"])
def test_an_explicit_1m_context_is_sized_never_shrunk(tmp_path, mode):
    backend, gguf = _backend(tmp_path)
    kw = dict(h.MANUAL_AUTO) if mode == "manual" else {}
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: True,
        n_ctx = 1040768,
        n_parallel = 4,
        is_vision = True,
        dspark_draft_path = h.sidecar(tmp_path),
        **kw,
    )
    assert len(cmds) == 1
    for flag, want in (("-c", "1040768"), ("--fit-ctx", "1040768"), ("--parallel", "4")):
        assert h.last(cmds[0], flag) == want
    assert "--mmproj" in cmds[0] and "--no-mmproj-offload" in cmds[0]


@pytest.mark.parametrize(
    "gib, ctx, memory",
    [
        (20, 262144, RTX3090),
        (20, 262144, ((0, 24_142, 24_576), (1, 24_142, 24_576))),
        (60, 524288, RTX3090),
        (217, 1040768, RTX3090),
    ],
    ids = ["20g-256k-1gpu", "20g-256k-2gpu", "60g-512k-1gpu", "217g-1m-1gpu"],
)
def test_auto_mode_keeps_an_explicit_context_and_kv_type(tmp_path, gib, ctx, memory):
    backend, gguf = _backend(tmp_path, gguf_bytes = gib * h.GIB, memory = memory)
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **kw: n_ctx * 64 * 1024
    backend._context_length = 1048576
    cmds = h.spawns(
        backend, gguf, healthy = lambda i, cmd: True, n_ctx = ctx, n_parallel = 4, is_vision = True
    )
    assert h.last(cmds[-1], "-c") == str(ctx)
    assert h.last(cmds[-1], "--parallel") == "4"
    assert "--cache-type-k" not in cmds[-1] and "--cache-type-v" not in cmds[-1]


@pytest.mark.parametrize(
    "keep, want_ctx_kept", [("1", True), ("0", False)], ids = ["default", "kill-switch"]
)
def test_tensor_parallel_keeps_an_explicit_context_via_layer_split(
    tmp_path, monkeypatch, keep, want_ctx_kept
):
    monkeypatch.setenv("UNSLOTH_TP_KEEP_EXPLICIT_CTX", keep)
    two = ((0, 24_142, 24_576), (1, 24_142, 24_576))
    backend, gguf = _backend(tmp_path, gguf_bytes = 20 * h.GIB, memory = two)
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **kw: n_ctx * 64 * 1024
    backend._context_length = 1048576
    cmds = h.spawns(
        backend, gguf, healthy = lambda i, cmd: True, n_ctx = 262144, n_parallel = 4, tensor_parallel = True
    )
    if want_ctx_kept:
        assert h.last(cmds[-1], "-c") == "262144"
        assert h.last(cmds[-1], "--split-mode") != "tensor"
    else:
        assert int(h.last(cmds[-1], "-c")) < 262144
        assert h.last(cmds[-1], "--split-mode") == "tensor"


@pytest.mark.parametrize("gpu_ids", [None, [1, 0]], ids = ["default-order", "reordered"])
def test_every_card_keeps_the_projector_reserve(tmp_path, monkeypatch, gpu_ids):
    # The projector loads on the child's first visible device, which a reordered selection makes GPU 1.
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    mixed = ((0, 46_000, 49_152), (1, 22_000, 24_576))
    backend, gguf = _backend(tmp_path, gguf_bytes = 4 * h.GIB, memory = mixed)
    kw = dict(h.MANUAL_AUTO)
    if gpu_ids:
        kw["gpu_ids"] = gpu_ids
    cmds = h.spawns(backend, gguf, healthy = lambda i, cmd: True, n_ctx = 8192, is_vision = True, **kw)
    assert "--no-mmproj-offload" not in cmds[0]
    margins = [int(v) for v in h.last(cmds[0], "--fit-target").split(",")]
    assert min(margins) >= 512 + 926 + lc._MMPROJ_FIT_COMPUTE_MIB, margins


def test_tensor_parallel_stays_when_its_own_scratch_fits_the_context(tmp_path):
    # Priced like the tensor planner (no pipeline-split copies), the pool holds 262144 tokens: keep tensor mode.
    two = ((0, 24_142, 24_576), (1, 24_142, 24_576))
    backend, gguf = _backend(tmp_path, gguf_bytes = 20 * h.GIB, memory = two)
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **kw: n_ctx * 32 * 1024
    backend._compute_buffer_ctx_bytes = lambda *a, layer_split = False, **kw: (
        10 * h.GIB if layer_split else h.GIB
    )
    backend._context_length = 1048576
    cmds = h.spawns(
        backend, gguf, healthy = lambda i, cmd: True, n_ctx = 262144, n_parallel = 4, tensor_parallel = True
    )
    assert h.last(cmds[-1], "-c") == "262144"
    assert h.last(cmds[-1], "--split-mode") == "tensor"
