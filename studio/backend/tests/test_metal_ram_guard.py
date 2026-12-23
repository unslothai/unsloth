# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Mac runs a model larger than its RAM when the CPU's share stays mapped from the file: UD-IQ2_XXS of
DeepSeek-V4.1-Flash (153 GiB without its lookup table) ran on a 128 GB M5 Max. UD-Q8_K_XL (283 GiB) ran a
256 GB Mac Studio out of memory: its MXFP4 experts are repacked for the CPU, so what the GPU did not take
became private copies, and iogpu.wired_limit_mb was raised to 245 GB. The CPU's experts must stay mapped,
the GPU must leave RAM to macOS, and the user must hear that the model is larger than the Mac."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_metal_explicit_context_guard as g  # noqa: E402

from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

GIB = 1024**3
MIB = 1024**2
TABLE = 188.8
# GiB without the lookup table, from the GGUF headers.
Q8_K_XL, IQ3_XXS, GLM_Q4_K_XL = 283.4, 216.8, 185.4


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for k in ("UNSLOTH_METAL_RAM_GUARD", "LLAMA_ARG_REPACK"):
        monkeypatch.delenv(k, raising = False)


def _mac(
    tmp_path,
    monkeypatch,
    weights_gib,
    *,
    ram_gib = 256,
    limit_gib = 245,
    other_apps_gib = 8,
    can_no_repack = True,
    **launch,
):
    import utils.hardware.hardware as hardware

    limit = int(limit_gib * GIB)
    avail = int((ram_gib - other_apps_gib) * 1024)
    monkeypatch.setattr(hardware, "_metal_recommended_working_set_bytes", lambda **k: limit)
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: int(ram_gib * 1024))
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))
    backend = LlamaCppBackend()
    backend._n_experts = 384
    backend._metal_demand_paged_embedding_bytes = lambda *a, **k: int(TABLE * GIB)
    backend._apple_lookup_table_discount = lambda embd, *a, **k: embd
    probe = LlamaCppBackend.probe_server_capabilities

    def caps(*a, **k):
        return {
            **probe("/fake/llama-server"),
            "supports_no_repack": can_no_repack,
            "supports_fit_target": True,
        }

    backend.probe_server_capabilities = caps
    real_popen = g.patch.object

    # The harness reports host RAM as unknown; set it once the harness has done so.
    def with_ram(*a, **k):
        backend._available_system_memory_mib = lambda *x, **y: avail
        return real_popen(*a, **k)

    monkeypatch.setattr(g.patch, "object", with_ram)
    got = g._launch(
        tmp_path,
        monkeypatch,
        n_ctx = launch.pop("n_ctx", 0),
        backend = backend,
        real_fit = True,
        budget_bytes = int(min(limit, avail * MIB) * 0.85),
        wired_bytes = int((limit - GIB) * 0.95),
        weights_bytes = int((weights_gib + TABLE) * GIB),
        kv_per_token = 20 * 1024,
        native = 65536,
        **launch,
    )
    return got["cmd"], backend


def _fit_target_mib(cmd):
    return float(cmd[cmd.index("--fit-target") + 1].split(",")[0]) if "--fit-target" in cmd else 0.0


def test_the_reported_mac_keeps_the_experts_mapped_and_leaves_ram_to_macos(tmp_path, monkeypatch):
    cmd, backend = _mac(tmp_path, monkeypatch, Q8_K_XL)
    assert "--no-repack" in cmd, cmd
    # At most 224 of the 256 GiB may be wired, not 231.
    assert 245 * 1024 - _fit_target_mib(cmd) <= 224 * 1024
    warning = backend.last_load_warning or ""
    assert "this Mac has 256 GB" in warning
    assert backend.prelaunch_load_notice == warning  # shown while it loads


def test_the_default_wired_limit_needs_no_repack_too(tmp_path, monkeypatch):
    cmd, backend = _mac(tmp_path, monkeypatch, Q8_K_XL, limit_gib = 192)
    assert "--no-repack" in cmd, cmd
    assert "this Mac has 256 GB" in (backend.last_load_warning or "")


@pytest.mark.parametrize("weights", [IQ3_XXS, GLM_Q4_K_XL])
@pytest.mark.parametrize("limit", [245, 192])
def test_a_model_that_fits_in_ram_is_launched_as_before(tmp_path, monkeypatch, weights, limit):
    cmd, backend = _mac(tmp_path, monkeypatch, weights, limit_gib = limit)
    assert "--no-repack" not in cmd, cmd
    assert "this Mac has" not in (backend.last_load_warning or "")
    monkeypatch.setenv("UNSLOTH_METAL_RAM_GUARD", "0")
    before, _ = _mac(tmp_path, monkeypatch, weights, limit_gib = limit)
    assert _fit_target_mib(cmd) == _fit_target_mib(before)


def test_other_apps_holding_the_ram_keep_the_spill_mapped_without_blaming_the_model(
    tmp_path, monkeypatch
):
    cmd, backend = _mac(tmp_path, monkeypatch, IQ3_XXS, limit_gib = 192, other_apps_gib = 60)
    assert "--no-repack" in cmd, cmd
    assert "this Mac has" not in (backend.last_load_warning or "")


def test_a_user_repack_flag_comes_last(tmp_path, monkeypatch):
    cmd, _ = _mac(tmp_path, monkeypatch, Q8_K_XL, extra_args = ["--repack"])
    assert "--repack" in cmd
    assert "--no-repack" not in cmd or cmd.index("--repack") > cmd.index("--no-repack")


def test_a_manual_layer_count_keeps_its_margin_but_not_the_copies(tmp_path, monkeypatch):
    cmd, _ = _mac(
        tmp_path, monkeypatch, Q8_K_XL, n_ctx = 8192, gpu_memory_mode = "manual", gpu_layers = 20
    )
    assert "--no-repack" in cmd, cmd
    assert _fit_target_mib(cmd) == 0


def test_a_build_without_the_flag_does_not_get_it(tmp_path, monkeypatch):
    cmd, backend = _mac(tmp_path, monkeypatch, Q8_K_XL, can_no_repack = False)
    assert "--no-repack" not in cmd, cmd
    assert "this Mac has 256 GB" in (backend.last_load_warning or "")


def test_kill_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_METAL_RAM_GUARD", "0")
    cmd, backend = _mac(tmp_path, monkeypatch, Q8_K_XL)
    assert "--no-repack" not in cmd, cmd
    assert not backend.last_load_warning


@pytest.mark.parametrize(
    "need_gib, ram_gib, limit_gib, other_gib, want",
    [
        (299, 256, 245, 8, (21, True, True)),
        (299, 256, 192, 8, (0, True, True)),
        (258, 256, 245, 8, (21, True, True)),
        (230, 256, 245, 8, None),
        (236, 256, 245, 8, (21, False, False)),  # past the raised limit, still inside the RAM
        (230, 256, 192, 8, (0, False, False)),
        (188, 192, 144, 6, (0, True, True)),
        (168, 128, 107.5, 5, (0, True, True)),
        (168, 128, 122.5, 5, (10.5, True, True)),
        (128, 64, 60, 5, (4, True, True)),
        (299, 512, 384, 10, None),
        (10, 16, 12, 8, None),  # wholly on the GPU: nothing is copied
        (13, 16, 12, 8, (0, True, False)),
    ],
)
def test_the_guard(monkeypatch, need_gib, ram_gib, limit_gib, other_gib, want):
    import utils.hardware.hardware as hardware

    monkeypatch.setattr(
        hardware, "_metal_recommended_working_set_bytes", lambda **k: int(limit_gib * GIB)
    )
    backend = LlamaCppBackend()
    backend._total_system_memory_mib = lambda: int(ram_gib * 1024)
    backend._available_system_memory_mib = lambda: int((ram_gib - other_gib) * 1024)
    backend._apple_metal_wired_headroom_bytes = lambda: int((limit_gib - 1) * GIB * 0.95)
    got = backend._metal_ram_guard(need_gib * 1024)
    assert got == (None if want is None else (want[0] * 1024, *want[1:]))


def test_unreadable_ram_changes_nothing(monkeypatch):
    backend = LlamaCppBackend()
    backend._total_system_memory_mib = lambda: None
    backend._available_system_memory_mib = lambda: None
    assert backend._metal_ram_guard(299 * 1024) is None
