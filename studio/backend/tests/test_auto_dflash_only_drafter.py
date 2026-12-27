# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _sidecar_fit_helpers as h  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402
from test_mtp_drafter_companion import (  # noqa: E402
    _dflash_fetch_during_auto_load,
    _gguf_header,
    _qwen4_spill_load,
)

GLIMMER_BYTES = 14_610_000_000  # Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
SWITCH = "UNSLOTH_AUTO_DFLASH_ONLY_DRAFTER"


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)
    monkeypatch.delenv("UNSLOTH_AUTO_DFLASH", raising = False)


def _glimmer_files(
    tmp_path,
    nextn = None,
    arch = "muse-glimmer",
):
    kv = {"general.name": "Muse-Glimmer-1.5-30B", f"{arch}.block_count": 48}
    if nextn is not None:
        kv[f"{arch}.nextn_predict_layers"] = nextn
    return {
        "model": _gguf_header(tmp_path / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", arch, kv),
        "dflash": _gguf_header(tmp_path / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "dflash", {}),
    }


def _glimmer_load(
    monkeypatch,
    tmp_path,
    *,
    free_mib = 32_000,
    backend_kind = "cuda",
    switch = None,
    default = None,
    nextn = None,
    arch = "muse-glimmer",
    **kwargs,
):
    if switch is not None:
        monkeypatch.setenv(SWITCH, switch)
    if default is not None:
        monkeypatch.setattr(lc, "_AUTO_DFLASH_ONLY_DRAFTER_DEFAULT", default)
    monkeypatch.setattr(
        LlamaCppBackend, "_get_gguf_size_bytes", staticmethod(lambda _path: GLIMMER_BYTES)
    )
    monkeypatch.setattr(lc, "_host_pinned_input_bytes", lambda *_a, **_k: 0)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_get_gpu_free_memory",
        staticmethod(lambda _binary = None, **_kw: [(0, free_mib)]),
    )
    if backend_kind == "metal":
        monkeypatch.setattr(
            LlamaCppBackend,
            "_get_gpu_free_memory",
            staticmethod(lambda _binary = None, **_kw: []),
        )
        monkeypatch.setattr(
            LlamaCppBackend,
            "_apple_metal_memory_budget_bytes",
            staticmethod(lambda: free_mib * 1024 * 1024),
        )
    monkeypatch.setattr(
        LlamaCppBackend, "_mtp_draft_gpu_backend", lambda self, _binary = None: backend_kind
    )
    files = _glimmer_files(tmp_path, nextn, arch)
    return _dflash_fetch_during_auto_load(
        monkeypatch,
        supports_dspark = False,
        supports_dflash = True,
        dspark_cached = None,
        model_file = files["model"],
        dflash_file = files["dflash"],
        **kwargs,
    )


@pytest.mark.parametrize(
    "raw, default, arch, expected",
    [
        (None, False, "muse-glimmer", False),
        (None, True, "muse-glimmer", True),
        (None, True, "llama", False),
        ("", True, "muse-glimmer", True),
        ("auto", True, "muse-glimmer", True),
        ("1", False, "muse-glimmer", True),
        ("on", False, "llama", True),
        ("0", True, "muse-glimmer", False),
        ("off", True, "muse-glimmer", False),
    ],
)
def test_the_only_drafter_switch(monkeypatch, raw, default, arch, expected):
    if raw is not None:
        monkeypatch.setenv(SWITCH, raw)
    monkeypatch.setattr(lc, "_AUTO_DFLASH_ONLY_DRAFTER_DEFAULT", default)
    assert lc._auto_dflash_only_drafter_enabled(arch) is expected


@pytest.mark.parametrize("kind, asked", [("metal", False), ("cuda", True), ("unified", True)])
def test_the_plan_is_asked_before_the_fetch_except_on_a_mac(monkeypatch, tmp_path, kind, asked):
    calls = []
    monkeypatch.setattr(
        LlamaCppBackend,
        "_dflash_fits_beside_ctx",
        lambda self, *_a, **_k: calls.append(1) or False,
    )
    seen = _glimmer_load(monkeypatch, tmp_path, free_mib = 40_000, backend_kind = kind)
    assert bool(calls) is asked
    assert seen["dflash_fetched"] is not asked


def test_a_plan_check_that_fails_still_fetches(monkeypatch, tmp_path):
    def broken(self, *_a, **_k):
        raise RuntimeError("probe")

    monkeypatch.setattr(LlamaCppBackend, "_dflash_fits_beside_ctx", broken)
    assert _glimmer_load(monkeypatch, tmp_path, free_mib = 40_000)["dflash_fetched"]


def test_the_default_ships_on_for_muse_glimmer_only():
    assert lc._AUTO_DFLASH_ONLY_DRAFTER_DEFAULT is True
    assert lc._AUTO_DFLASH_ONLY_DRAFTER_ARCHS == frozenset({"muse-glimmer"})


# Resident edge: 14.61 GB weights + 1 GiB KV floor, x1.1 margin, + 2.5 GiB drafter room = 19.01k MiB free.
@pytest.mark.parametrize(
    "free_mib, backend_kind, switch, default, expected",
    [
        (32_000, "cuda", None, None, True),
        (32_000, "cuda", None, False, False),
        (32_000, "cuda", "1", False, True),
        (24_000, "cuda", None, True, True),
        (19_100, "cuda", None, True, True),
        (18_900, "cuda", None, True, False),
        (16_303, "cuda", None, True, False),
        (12_000, "cuda", None, True, False),
        (32_000, "cuda", "0", True, False),
        (32_000, "rocm", None, True, True),
        (19_100, "rocm", None, True, True),
        (18_900, "rocm", None, True, False),
        (32_000, "rocm", "0", True, False),
        (32_000, "apu", None, True, True),
        (18_900, "apu", None, True, False),
        (32_000, "amd-vulkan", None, True, True),
        (18_900, "amd-vulkan", None, True, False),
        (32_000, "vulkan", None, True, False),
        (32_000, "metal", None, True, True),
        (18_900, "metal", None, True, False),
        (32_000, "metal", "0", True, False),
        (54_000, "unified", None, True, True),
        (32_768, "unified", None, True, True),
        (32_000, "unified", None, True, False),
        (54_000, "unified", "0", True, False),
    ],
    ids = [
        "shipped_default",
        "default_off",
        "env_on",
        "24gb",
        "edge_in",
        "edge_out",
        "16gb",
        "spill",
        "env_off",
        "rocm",
        "rocm_edge_in",
        "rocm_edge_out",
        "rocm_env_off",
        "apu",
        "apu_edge_out",
        "amd_vulkan",
        "amd_vulkan_edge_out",
        "vulkan",
        "metal",
        "metal_edge_out",
        "metal_env_off",
        "unified",
        "unified_edge_in",
        "unified_edge_out",
        "unified_env_off",
    ],
)
def test_auto_fetches_and_uses_dflash_only_where_it_is_resident(
    monkeypatch, tmp_path, free_mib, backend_kind, switch, default, expected
):
    seen = _glimmer_load(
        monkeypatch,
        tmp_path,
        free_mib = free_mib,
        backend_kind = backend_kind,
        switch = switch,
        default = default,
    )
    assert seen["dflash_fetched"] is expected
    assert seen["dflash_promoted"] is expected


IGPU = ("AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", True, 15_824)
BIG_IGPU = ("AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", True, 60_000)
UHD = ("Intel(R) UHD Graphics 770 (ADL-S GT1)", True, 30_000)
R9700 = ("AMD Radeon AI PRO R9700 (RADV GFX1201)", False, 32_566)
RX9060 = ("AMD Radeon RX 9060 XT (RADV GFX1200)", False, 16_200)
RX7900 = ("AMD Radeon RX 7900 XT (RADV NAVI31)", False, 16_500)  # full with the model alone
RTX5090 = ("NVIDIA GeForce RTX 5090", False, 32_000)


def _desktop(
    monkeypatch,
    devices,
    kind = "vulkan",
):
    """A PC that lists ``devices`` (name, is the CPU's graphics, free MiB) in this order."""
    for name in (
        "LLAMA_ARG_DEVICE",
        "GGML_VK_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(name, raising = False)
    probe = [
        {"index": i, "name": name, "is_igpu": igpu, "type_known": True}
        for i, (name, igpu, _free) in enumerate(devices)
    ]
    memory = [(i, free, 0 if igpu else free) for i, (_n, igpu, free) in enumerate(devices)]
    backend = LlamaCppBackend()
    for name, value in (
        ("_is_vulkan_backend", kind == "vulkan"),
        ("_run_vulkan_probe", probe if kind == "vulkan" else []),
        ("_mtp_draft_gpu_backend", kind),
        ("_get_gpu_memory", memory),
        ("_get_gguf_size_bytes", GLIMMER_BYTES),
    ):
        monkeypatch.setattr(LlamaCppBackend, name, staticmethod(lambda *_a, _v = value, **_k: _v))
    monkeypatch.setattr(lc, "_host_pinned_input_bytes", lambda *_a, **_k: 0)
    return backend


@pytest.mark.parametrize(
    "kind, devices, options, expected",
    [
        ("vulkan", (R9700,), {}, True),
        ("vulkan", (IGPU, R9700), {}, True),
        ("vulkan", (R9700, IGPU), {}, True),
        ("vulkan", (UHD, R9700), {}, True),
        ("vulkan", (IGPU, R9700), {"gpu_ids": [1]}, True),
        ("vulkan", (IGPU, R9700), {"extra_args": ["--device", "Vulkan1"]}, True),
        ("vulkan", (IGPU, R9700), {"gpu_ids": [0]}, False),
        ("vulkan", (IGPU, R9700), {"extra_args": ["--device", "Vulkan0"]}, False),
        ("vulkan", (IGPU, R9700), {"extra_args": ["--device", "none"]}, False),
        ("vulkan", (IGPU, RX9060), {}, False),
        ("vulkan", (RX9060, IGPU), {}, False),
        ("vulkan", (RX9060, RX9060), {}, True),
        ("vulkan", (RX9060, IGPU, RX9060), {}, True),
        ("vulkan", (RTX5090,), {}, False),
        ("vulkan", (RTX5090, IGPU), {}, False),
        ("vulkan", (R9700, RTX5090), {}, False),
        ("rocm", (R9700, IGPU), {}, True),
        ("rocm", (RX9060, IGPU), {}, False),
        ("rocm", (IGPU, RX9060), {}, False),
        ("rocm", (RX9060, RX9060), {}, True),
        ("rocm", (R9700, BIG_IGPU), {"gpu_ids": [0]}, True),
        ("rocm", (R9700, BIG_IGPU), {"extra_args": ["--device", "ROCm0"]}, True),
        ("rocm", (R9700, BIG_IGPU), {"gpu_ids": [1]}, False),
        ("rocm", (R9700, BIG_IGPU), {"extra_args": ["--device", "ROCm1"]}, False),
        ("rocm", (R9700, BIG_IGPU), {"extra_args": ["--device", "none"]}, False),
    ],
)
def test_the_cpu_graphics_neither_blocks_nor_pays_for_the_drafter(
    monkeypatch, tmp_path, kind, devices, options, expected
):
    backend = _desktop(monkeypatch, devices, kind)
    model = _glimmer_files(tmp_path)["model"]
    assert backend._auto_dflash_only_drafter_resident(model, **options) is expected


@pytest.mark.parametrize("kind", ["vulkan", "rocm"])
@pytest.mark.parametrize(
    "devices, options, expected",
    [
        ((RX7900,), {}, True),
        ((RX7900, IGPU), {}, True),
        ((IGPU, RX7900), {}, True),
        ((RX7900, BIG_IGPU), {"gpu_ids": [1]}, False),
        ((RX7900, BIG_IGPU), {"extra_args": ["--device", "GPU1"]}, False),
        ((RX7900, BIG_IGPU), {"extra_args": ["--device", "GPU0"]}, True),
    ],
)
def test_the_cpu_graphics_does_not_pay_for_the_vision_projector(
    monkeypatch, tmp_path, kind, devices, options, expected
):
    backend = _desktop(monkeypatch, devices, kind)
    projector = tmp_path / "mmproj.gguf"
    projector.write_bytes(b"x")
    model = _glimmer_files(tmp_path)["model"]
    assert backend._mmproj_vram_tight(model, mmproj_path = str(projector), **options) is expected


@pytest.mark.parametrize(
    "arch, ram, carve_out, live, expected",
    [
        ("gfx1151", 28_000, 96 * 1024, False, 28_000 + 96 * 1024),
        ("gfx1151", 110_000, 0, False, 110_000),
        ("gfx1151", 90_000, 0, True, 90_000 + GLIMMER_BYTES // 2**20),
        ("gfx1151", 28_000, 96 * 1024, True, 32_000 + 96 * 1024),
        ("gfx1201", 60_000, 0, False, 0),
        (None, 60_000, 0, False, 0),
    ],
    ids = ["carve_out", "shared", "own_server", "capped", "discrete", "not_listed"],
)
def test_the_memory_an_unsized_strix_halo_can_give(
    monkeypatch, arch, ram, carve_out, live, expected
):
    monkeypatch.setattr(lc, "_hip_listed_arch_for_load", lambda _binary, _env: arch)
    backend = LlamaCppBackend()
    for name, value in (
        ("_igpu_dedicated_memory_bytes", carve_out * 2**20 or None),
        ("_linux_apu_carve_out_free_mib", None),
        ("_available_system_memory_mib", ram),
        ("_host_memory_capacity_mib", 32_000),
        ("_get_gguf_size_bytes", GLIMMER_BYTES),
    ):
        monkeypatch.setattr(backend, name, lambda *_a, _v = value, **_k: _v)
    if live:
        backend._process = SimpleNamespace(poll = lambda: None)
        backend._gguf_path = "live.gguf"
    try:
        assert backend._listed_strix_halo_free_mib("llama-server") == expected
    finally:
        backend._process = None


@pytest.mark.parametrize("switch, expected", [(None, False), ("1", True)])
def test_an_unmeasured_arch_needs_the_switch(monkeypatch, tmp_path, switch, expected):
    seen = _glimmer_load(monkeypatch, tmp_path, arch = "llama", switch = switch)
    assert seen["dflash_fetched"] is expected
    assert seen["dflash_promoted"] is expected


def test_auto_dflash_off_still_wins_over_the_switch(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_AUTO_DFLASH", "0")
    seen = _glimmer_load(monkeypatch, tmp_path, default = True)
    assert seen["dflash_fetched"] is False
    assert seen["dflash_promoted"] is False


def test_an_mtp_sidecar_keeps_auto_on_mtp(monkeypatch, tmp_path):
    seen = _glimmer_load(
        monkeypatch, tmp_path, default = True, mtp_draft_path = "/cache/snap/mtp-model-Q8_0.gguf"
    )
    assert seen["dflash_fetched"] is False
    assert seen["dflash_promoted"] is False


def test_an_embedded_mtp_head_keeps_auto_on_mtp(monkeypatch, tmp_path):
    seen = _glimmer_load(monkeypatch, tmp_path, default = True, nextn = 1)
    assert seen["dflash_fetched"] is False
    assert seen["dflash_promoted"] is False


@pytest.mark.parametrize(
    "free_mib, expected",
    [(24_000, True), (31_300, False), (15_800, False)],
    ids = ["mild_spill", "resident", "heavy_spill"],
)
def test_the_qwen4_spill_rule_is_unchanged_with_the_switch_on(
    monkeypatch, tmp_path, free_mib, expected
):
    monkeypatch.setenv(SWITCH, "1")
    seen = _qwen4_spill_load(monkeypatch, tmp_path, free_mib = free_mib)
    assert seen["dflash_fetched"] is expected
    assert seen["dflash_promoted"] is expected


@pytest.mark.parametrize("default", [False, True])
def test_a_cached_sidecar_auto_skips_logs_ngram_mod_not_keeping_mtp(monkeypatch, tmp_path, default):
    files = _glimmer_files(tmp_path)
    seen = _glimmer_load(
        monkeypatch,
        tmp_path,
        free_mib = 12_000 if default else 32_000,
        default = default,
        gguf_path = files["model"],
        dflash_draft_path = files["dflash"],
    )
    assert seen["dflash_promoted"] is False
    assert not any("keeping MTP" in m for m in seen["log"])
    assert any(m.startswith("Auto: no MTP head, so using %s") for m in seen["log"])


def test_a_model_with_mtp_still_logs_keeping_mtp(monkeypatch, tmp_path):
    files = _glimmer_files(tmp_path, nextn = 1)
    seen = _glimmer_load(
        monkeypatch,
        tmp_path,
        nextn = 1,
        gguf_path = files["model"],
        dflash_draft_path = files["dflash"],
    )
    assert any("Auto: keeping MTP" in m for m in seen["log"])
    assert not any("no MTP head" in m for m in seen["log"])


def _launch(
    monkeypatch,
    tmp_path,
    *,
    switch,
    vulkan = False,
    memory = h.ONE,
):
    if switch is not None:
        monkeypatch.setenv(SWITCH, switch)
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)
    backend, gguf = h.cuda_backend(tmp_path, memory = memory, vulkan = vulkan, draft_key = "dflash")
    backend.probe_server_capabilities = lambda _binary = None: dict(h.CAPS, supports_ngram_mod = True)
    draft = h.sidecar(tmp_path, "dflash")
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, c: True,
        speculative_type = "auto",
        dflash_draft_path = draft,
    )
    assert cmds, "no llama-server launch"
    return backend, cmds[-1], draft


def test_launch_with_the_switch_off_runs_ngram_mod(monkeypatch, tmp_path):
    backend, cmd, _draft = _launch(monkeypatch, tmp_path, switch = "0")
    assert "--spec-default" in cmd
    assert h.last(cmd, "--model-draft") is None
    assert h.last(cmd, "--spec-type") is None
    assert backend._speculative_type == "default"
    assert backend.spec_drafter_kind == "ngram"


def test_launch_with_the_switch_on_runs_dflash(monkeypatch, tmp_path):
    backend, cmd, draft = _launch(monkeypatch, tmp_path, switch = "1")
    assert h.last(cmd, "--spec-type") == "draft-dflash"
    assert h.last(cmd, "--model-draft") == draft
    assert "--spec-default" not in cmd
    assert backend.spec_drafter_kind == "dflash"


def test_launch_on_vulkan_keeps_ngram_mod_with_the_switch_on(monkeypatch, tmp_path):
    backend, cmd, _draft = _launch(monkeypatch, tmp_path, switch = "1", vulkan = True)
    assert h.last(cmd, "--spec-type") != "draft-dflash"
    assert h.last(cmd, "--model-draft") is None


MIB = 1024 * 1024
MEASURED_DRAFT_MODEL = 1784.23 * MIB
MEASURED_DRAFT_KV = 165.00 * MIB
MEASURED_DRAFT_COMPUTE = 62.37 * MIB
MEASURED_LAYER_INPUT = 260.00 * MIB
MEASURED_TARGET_COMPUTE_GROWTH = (695.71 - 456.31) * MIB
MEASURED_DFLASH_GPU = (
    MEASURED_DRAFT_MODEL
    + MEASURED_DRAFT_KV
    + MEASURED_DRAFT_COMPUTE
    + MEASURED_LAYER_INPUT
    + MEASURED_TARGET_COMPUTE_GROWTH
)


def _muse_dflash2_backend(
    monkeypatch,
    tmp_path,
    selector = True,
):
    kv = {"dflash.block_size": 16, "dflash.target_layers": [2, 14, 26, 38, 50]}
    if selector:
        kv["dflash.selector_rank"] = 256
    draft = _gguf_header(tmp_path / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "dflash", kv)
    backend = LlamaCppBackend()
    backend._architecture = "muse-glimmer"
    backend._embedding_length = 6656
    backend._vocab_size = 202048
    backend._kv_lora_rank = None
    monkeypatch.setattr(backend, "_mtp_draft_kv_bytes", lambda *_a, **_k: int(MEASURED_DRAFT_KV))
    db = LlamaCppBackend.__new__(LlamaCppBackend)
    db._architecture = "dflash"
    db._compute_activation_width = lambda: 79872
    db._embedding_length = 6656
    db._vocab_size = 202048
    db._n_heads = 32
    db._kv_key_length = 128
    db._qsa_compute_bytes_per_cell = lambda *_a, **_k: 0
    monkeypatch.setattr(backend, "_draft_backend_for", lambda _path: db)
    return backend, draft


def _dflash_gpu_reserve(
    backend,
    draft,
    n_parallel = 4,
    n_ubatch = 512,
    n_batch = None,
):
    return (
        backend._estimate_mtp_overhead_bytes(
            196096,
            spec_draft_n_max = 3,
            drafter_path = draft,
            draft_weights_bytes = 1_750_000_000,
            n_parallel = n_parallel,
            mtp_keeps_target_ctx = False,
            target_rollback = False,
            n_ubatch = n_ubatch,
            n_batch = n_batch,
        )
        + backend._MTP_DRAFT_COMPUTE_BYTES
    )


def test_the_dflash2_reserve_matches_the_measured_muse_load(monkeypatch, tmp_path):
    backend, draft = _muse_dflash2_backend(monkeypatch, tmp_path)
    reserve = _dflash_gpu_reserve(backend, draft)
    assert MEASURED_DFLASH_GPU <= reserve <= MEASURED_DFLASH_GPU + 160 * MIB


def test_the_dflash2_reserve_scales_with_slots_and_batch(monkeypatch, tmp_path):
    backend, draft = _muse_dflash2_backend(monkeypatch, tmp_path)
    four = _dflash_gpu_reserve(backend, draft)
    assert _dflash_gpu_reserve(backend, draft, n_parallel = 8) - four == pytest.approx(
        MEASURED_DRAFT_COMPUTE + backend._spec_verify_rows_bytes(4, 3), abs = MIB
    )
    assert _dflash_gpu_reserve(backend, draft, n_ubatch = 4096) - four == pytest.approx(
        MEASURED_LAYER_INPUT, abs = MIB
    )


def test_the_dflash2_layer_input_follows_the_logical_batch(monkeypatch, tmp_path):
    backend, draft = _muse_dflash2_backend(monkeypatch, tmp_path)
    default = _dflash_gpu_reserve(backend, draft)
    assert _dflash_gpu_reserve(backend, draft, n_batch = 2048) == default
    assert _dflash_gpu_reserve(backend, draft, n_batch = 8192) - default == pytest.approx(
        3 * MEASURED_LAYER_INPUT, abs = MIB
    )


@pytest.mark.parametrize(
    "args, env, ctx, fields, expected",
    [
        ([], {}, 196096, (), 2048),
        (["--batch-size", "8192"], {}, 196096, (), 8192),
        (["-b", "8192"], {}, 4096, (), 4096),
        ([], {"LLAMA_ARG_BATCH": "4096"}, 196096, (), 4096),
        ([], {}, 196096, (8192,), 8192),
        (["-b", "1024"], {}, 196096, (8192,), 1024),
    ],
)
def test_the_layer_input_batch_reads_what_llama_cpp_runs(args, env, ctx, fields, expected):
    assert lc._layer_input_batch(args, env, ctx, *fields) == expected


def test_a_dflash_drafter_without_a_selector_keeps_the_old_price(monkeypatch, tmp_path):
    (tmp_path / "v2").mkdir()
    (tmp_path / "v1").mkdir()
    backend, dflash2 = _muse_dflash2_backend(monkeypatch, tmp_path / "v2")
    _backend, dflash1 = _muse_dflash2_backend(monkeypatch, tmp_path / "v1", selector = False)
    assert lc._dflash2_draft_shape(dflash2) == (16, 5)
    assert lc._dflash2_draft_shape(dflash1) is None
    kw = dict(n_parallel = 4, spec_draft_n_max = 3, nextn_only = False)
    old = backend._mtp_draft_compute_bytes(196096, drafter_path = dflash1, **kw)
    assert old >= backend._DFLASH_DRAFT_COMPUTE_BYTES
    assert old != backend._mtp_draft_compute_bytes(196096, drafter_path = dflash2, **kw)


def test_a_qwen4_target_keeps_the_old_dflash2_price(monkeypatch, tmp_path):
    backend, draft = _muse_dflash2_backend(monkeypatch, tmp_path)
    kw = dict(n_parallel = 4, spec_draft_n_max = 3, nextn_only = False)
    muse = backend._mtp_draft_compute_bytes(196096, drafter_path = draft, **kw)
    backend._architecture = "qwen4exp"
    qwen4 = backend._mtp_draft_compute_bytes(196096, drafter_path = draft, **kw)
    assert qwen4 != muse
    assert qwen4 >= backend._DFLASH_DRAFT_COMPUTE_BYTES


@pytest.mark.parametrize("loaded, expected", [(True, True), (False, False)])
def test_a_metal_reload_is_not_judged_by_what_the_old_server_holds(
    monkeypatch, tmp_path, real_apple_metal_budget, loaded, expected
):
    import psutil  # noqa: PLC0415
    import utils.hardware as hw  # noqa: PLC0415
    from utils.hardware import hardware  # noqa: PLC0415

    gib = 1024**3
    monkeypatch.setattr(hw, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(hardware, "_metal_recommended_working_set_bytes", lambda: 36 * gib)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(total = 48 * gib, available = 18 * gib)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_get_gguf_size_bytes", staticmethod(lambda _path: GLIMMER_BYTES)
    )
    monkeypatch.setattr(lc, "_host_pinned_input_bytes", lambda *_a, **_k: 0)
    backend = LlamaCppBackend()
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda _binary = None: "metal")
    monkeypatch.setattr(backend, "_process", SimpleNamespace(poll = lambda: None) if loaded else None)
    model = str(_glimmer_files(tmp_path)["model"])
    assert backend._auto_dflash_only_drafter_resident(model) is expected
