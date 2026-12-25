# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A CPU load keeps its chat slots when only the lookup table, which stays on disk, exceeds the free RAM."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _launch_plan_harness as H  # noqa: E402
import pytest  # noqa: E402


def _slots(rows, cell):
    argv = rows[cell][2]
    return argv[argv.index("--parallel") + 1]


# Qwen4 UD-IQ3_XXS: a 27 GB file, 11 GB of it the lookup table. 27.5 GB of free RAM holds the rest.
FITS = "cpu-linux|qwen4_35b_a3b_iq3xxs|v00|g0|r32|auto"


def test_the_lookup_table_on_disk_costs_no_slots(tmp_path):
    full = FITS.replace("r32", "r16")
    # No lookup table: 21 GB of weights beside 20 GB of free RAM still means one slot.
    no_table = "cpu-linux|qwen36_35b_a3b_q4kxl|v00|g0|r32|busy"
    rows = H.plan_variants(tmp_path, [([FITS, full, no_table], {})], {"busy": {"avail_mib": 20480}})
    assert [_slots(rows[0], c) for c in (FITS, full, no_table)] == ["4", "1", "1"], rows


def test_a_table_that_stays_in_ram_or_on_a_hard_disk_counts(tmp_path):
    profiles = {
        "lazy_off": {"extra_args": ["--lazy-mode", "off"]},
        "lazy_off_env": {"env": {"LLAMA_ARG_LAZY_MODE": "off"}},
        "old_build": {"no_lazy_mode": True},
        "hdd": {"hard_disk": True},
        "own_slots": {"hard_disk": True, "n_parallel": 4},
    }
    cells = {name: FITS.replace("auto", name) for name in profiles}
    rows = H.plan_variants(tmp_path, [(list(cells.values()), {})], profiles)[0]
    slots = {name: _slots(rows, cell) for name, cell in cells.items()}
    assert slots == {**dict.fromkeys(profiles, "1"), "own_slots": "4"}


@pytest.mark.parametrize("slow, expected", [("table", 0), ("model", 7), (None, 7)])
def test_a_table_in_its_own_file_is_judged_by_its_own_drive(tmp_path, monkeypatch, slow, expected):
    from core.inference import page_read_ahead
    from core.inference.llama_cpp import LlamaCppBackend

    files = {name: str((tmp_path / f"{name}.gguf").resolve()) for name in ("model", "table")}
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._launch_ple = (files["model"], files["table"])
    backend._lazy_read_host_bytes = lambda *a, **k: 7
    monkeypatch.setattr(page_read_ahead, "_drive_is_fast", lambda p: p != files.get(slow))
    assert backend._table_bytes_on_fast_disk(files["model"], {}, None) == expected
