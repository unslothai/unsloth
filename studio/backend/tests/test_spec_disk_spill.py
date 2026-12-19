# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto turns speculation off for a spilled MoE that pages from disk (weights + drafter > free VRAM + usable RAM)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402

from core.inference import llama_cpp as lc  # noqa: E402

GB = 1024**3
SWITCH = "UNSLOTH_SPEC_ON_DISK_SPILL"


@pytest.fixture(autouse = True)
def _no_switch(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)


def _drop(env = None, **kw):
    args = dict(
        weight_bytes = 97 * GB,
        lazy_bytes = 0,
        draft_bytes = 11 * GB,
        gpu_free_mib = [23_000],
        host_avail_mib = 57 * 1024,
    )
    args.update(kw)
    return lc._spec_disk_spill_drop(env = {} if env is None else env, **args)


def test_pages_from_disk_drops():
    # 0731 UD-Q2_K_XL + DSpark Q8_0 on a 24 GB card with 57 GiB available.
    assert _drop()


def test_fits_ram_and_vram_keeps():
    assert not _drop(host_avail_mib = 120 * 1024)
    # 0731 UD-IQ1_S without the drafter would fit; the drafter's 11 GB pushes it to disk.
    assert _drop(weight_bytes = 77 * GB, host_avail_mib = 66 * 1024)
    assert not _drop(weight_bytes = 77 * GB, draft_bytes = 0, host_avail_mib = 66 * 1024)


def test_lazy_tables_are_not_counted():
    # DeepSeek-V4.1 1214 UD-IQ1_S: 217 GB read, 103 GB of it the lazily streamed table.
    assert not _drop(
        weight_bytes = 217 * GB, lazy_bytes = 103 * GB, draft_bytes = 8 * GB, host_avail_mib = 120 * 1024
    )
    assert _drop(
        weight_bytes = 217 * GB, lazy_bytes = 103 * GB, draft_bytes = 8 * GB, host_avail_mib = 57 * 1024
    )


def test_headroom_is_kept_free():
    # Need 97 + 11 - 23000 MiB; usable = avail - 2048 MiB.
    need_mib = (97 + 11) * 1024 - 23_000
    assert _drop(host_avail_mib = need_mib + 2047)
    assert not _drop(host_avail_mib = need_mib + 2049)


@pytest.mark.parametrize("value", ["1", "true", "on", "YES"])
def test_kill_switch_keeps_the_drafter(value, monkeypatch):
    assert not _drop(env = {SWITCH: value})
    monkeypatch.setenv(SWITCH, value)
    assert not lc._spec_disk_spill_drop(
        weight_bytes = 97 * GB,
        lazy_bytes = 0,
        draft_bytes = 11 * GB,
        gpu_free_mib = [23_000],
        host_avail_mib = 57 * 1024,
    )


@pytest.mark.parametrize("value", ["0", "", "off"])
def test_other_switch_values_drop(value):
    assert _drop(env = {SWITCH: value})


def test_unknown_ram_keeps_the_drafter():
    assert not _drop(host_avail_mib = None)
    assert not _drop(weight_bytes = 0)


def _ssd_backend(
    tmp_path,
    monkeypatch,
    *,
    available_gib = 57,
    card_free_mib = 23_000,
):
    """A 125 GB spilled MoE with its 1 GB DSpark on one 24 GB card, at the given available RAM."""
    backend, gguf, sidecar = placement._dsv41_spilled_backend(
        tmp_path, monkeypatch, available_gib = available_gib
    )
    target = gguf.rename(tmp_path / "Spilled-MoE-UD-Q2_K_XL-00001-of-00003.gguf")
    backend._get_gpu_memory = lambda _binary = None, **_kw: [(0, card_free_mib, 24_564)]
    backend._get_gpu_free_memory = lambda _binary = None, **_kw: [(0, card_free_mib)]
    backend._host_memory_capacity_mib = lambda: 64 * 1024
    return backend, target, sidecar


def test_auto_drops_dspark_when_the_load_pages_from_disk(tmp_path, monkeypatch):
    backend, gguf, sidecar = _ssd_backend(tmp_path, monkeypatch)

    cmd = placement._launch_dsv41(backend, gguf, sidecar)

    assert "--model-draft" not in cmd
    # Off, not the ngram-mod substitute: n-gram verify batches page experts in too.
    assert "--spec-type" not in cmd or cmd[cmd.index("--spec-type") + 1] == "none"
    assert backend.spec_fallback_reason == "drafter_moe_spill"
    assert backend._requested_spec_mode == "auto"
    assert backend.spec_drafter_kind == "dspark"
    # The same Auto request reuses the server instead of reloading the disk-backed weights.
    same = lc.GgufLoadIntent(
        gguf_path = str(gguf),
        model_identifier = "test",
        dspark_draft_path = str(sidecar),
        n_ctx = 0,
        n_parallel = 4,
        n_parallel_from_default = True,
        speculative_type = "auto",
    )
    assert backend._runtime_matches_intent(same, None)


@pytest.mark.parametrize("case", ["kill_switch", "explicit_dspark", "ram_holds_it"])
def test_drafter_kept_otherwise(tmp_path, monkeypatch, case):
    backend, gguf, sidecar = _ssd_backend(
        tmp_path, monkeypatch, available_gib = 240 if case == "ram_holds_it" else 57
    )
    if case == "kill_switch":
        monkeypatch.setenv(SWITCH, "1")
    spec = "dspark" if case == "explicit_dspark" else "auto"

    cmd = placement._launch_dsv41(backend, gguf, sidecar, speculative_type = spec)

    assert cmd[cmd.index("--model-draft") + 1] == str(sidecar)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"


@pytest.mark.parametrize("kill_switch", [False, True])
def test_expert_first_stand_down_turns_off_while_paging(tmp_path, monkeypatch, kill_switch):
    # The expert-share stand-down falls back to ngram-mod; paging from disk turns it off instead.
    backend, gguf, sidecar = placement._dsv41_spilled_backend(
        tmp_path, monkeypatch, available_gib = 57
    )
    if kill_switch:
        monkeypatch.setenv(SWITCH, "1")

    cmd = placement._launch_dsv41(backend, gguf, sidecar)

    assert "--model-draft" not in cmd
    assert cmd[cmd.index("--ubatch-size") + 1] == "1024"
    assert backend.spec_fallback_reason == "drafter_moe_spill"
    if kill_switch:
        assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    else:
        assert "--spec-type" not in cmd or cmd[cmd.index("--spec-type") + 1] == "none"
