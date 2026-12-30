# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from utils import host_memory

pytestmark = pytest.mark.xdist_group("pinned_moe_ram_notice")

MIB = 1024 * 1024
TOTAL_MIB = 48 * 1024


@pytest.fixture
def backend(monkeypatch):
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b.needed_mib = 36 * 1024
    b.free_mib = int(33.8 * 1024)
    b.seen = []

    def keeps(
        self,
        fit_kwargs,
        growth_bytes,
        *,
        announce = True,
    ):
        self.seen.append((fit_kwargs.get("avail_mib"), growth_bytes, announce))
        # The notice's search must not leave this flag set.
        self._rocm_pin_past_share = True
        return fit_kwargs["avail_mib"] >= self.needed_mib

    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", keeps)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: b.free_mib)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: TOTAL_MIB)
    )
    monkeypatch.setattr(host_memory, "own_private_mib", lambda: 900)
    return b


def _needed_gb(notice):
    return float(re.search(r"about (\d+\.\d) GB needed", notice).group(1))


def test_the_reported_host_names_its_free_and_needed_ram(backend):
    notice = backend._pinned_moe_ram_notice([({"model_size": 1}, 7 * MIB)])
    assert re.fullmatch(
        r"Loaded in slower mode: 33\.8 GB of RAM free, about 36\.[01] GB needed to keep the "
        r"model's experts in RAM\. Close other programs and pages in the Unsloth browser, or choose "
        r"a file about 3 GB smaller, and reload for full speed\.",
        notice,
    )
    assert "\u2014" not in notice


def test_ram_that_unsloth_itself_keeps_is_named_with_the_restart_that_frees_it(
    backend, monkeypatch
):
    monkeypatch.setattr(host_memory, "own_private_mib", lambda: 11 * 1024 + 205)
    notice = backend._pinned_moe_ram_notice([({"model_size": 1}, 0)])
    assert notice.endswith(
        "and reload for full speed. Unsloth itself holds 11.2 GB of RAM: eject image and voice "
        "models, and if the notice stays, restart Unsloth."
    )
    for held in (4095, None):
        monkeypatch.setattr(host_memory, "own_private_mib", lambda held = held: held)
        notice = backend._pinned_moe_ram_notice([({"model_size": 1}, 0)])
        assert notice.endswith("and reload for full speed.")


@pytest.mark.parametrize(
    "info, held",
    [
        ({"rss": 15667 * MIB, "private": 18215 * MIB}, 15667),
        ({"rss": 6000 * MIB, "private": 2000 * MIB}, 2000),
        ({"rss": 6000 * MIB, "shared": 5000 * MIB}, 1000),
        ({"rss": 6000 * MIB}, 6000),
    ],
)
def test_own_ram_leaves_out_mapped_files_and_untouched_commit(monkeypatch, info, held):
    psutil = pytest.importorskip("psutil")
    me = types.SimpleNamespace(memory_info = lambda: types.SimpleNamespace(**info))
    monkeypatch.setattr(psutil, "Process", lambda: me)
    assert host_memory.own_private_mib() == held


def test_own_ram_reads_this_process_for_real(tmp_path):
    pytest.importorskip("psutil")
    code = """
import mmap, sys
from utils.host_memory import own_private_mib
size = 256 * 1024 * 1024
base = own_private_mib()
with open(sys.argv[1], "rb") as f, mmap.mmap(f.fileno(), 0, access = mmap.ACCESS_READ) as m:
    sum(m[i] for i in range(0, size, 4096))
    mapped = own_private_mib()
held = bytearray(b"x") * size
print(mapped - base, own_private_mib() - base)
"""
    path = tmp_path / "mapped.bin"
    with open(path, "wb") as f:
        f.truncate(256 * MIB)
    out = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        cwd = Path(host_memory.__file__).parents[1],
        capture_output = True,
        text = True,
        check = True,
    ).stdout
    mapped, held = map(int, out.split())
    if sys.platform != "darwin":  # no shared or private figure there
        assert mapped < 64
    assert 224 <= held <= 320


def test_the_figure_is_the_smallest_free_ram_the_refused_check_admits(backend):
    backend.needed_mib = 36 * 1024 + 300
    notice = backend._pinned_moe_ram_notice([({"model_size": 1}, 0)])
    # Rounded up, so the advice never names less than the check wants.
    assert 36.3 <= _needed_gb(notice) <= 36.4
    assert all(announce is False for _, _, announce in backend.seen)
    assert all(growth == 0 for _, growth, _ in backend.seen)


def test_the_search_leaves_the_rocm_past_share_flag_as_it_was(backend):
    backend._rocm_pin_past_share = False
    assert backend._pinned_moe_ram_notice([({"model_size": 1}, 0)])
    assert backend._rocm_pin_past_share is False


def test_any_refused_check_that_would_keep_names_the_lower_need(backend, monkeypatch):
    def keeps(
        self,
        fit_kwargs,
        growth_bytes,
        *,
        announce = True,
    ):
        need = {1: 39 * 1024, 2: 35 * 1024}[fit_kwargs["model_size"]]
        return fit_kwargs["avail_mib"] >= need

    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", keeps)
    notice = backend._pinned_moe_ram_notice([({"model_size": 1}, 0), ({"model_size": 2}, 0)])
    assert 35.0 <= _needed_gb(notice) <= 35.1


def test_no_notice_when_more_free_ram_would_not_pin(backend):
    backend.needed_mib = 10**9
    assert backend._pinned_moe_ram_notice([({"model_size": 1}, 0)]) is None


def test_no_notice_when_the_need_is_past_what_closing_programs_frees(backend):
    # 15% of RAM stays in use on any desktop.
    backend.needed_mib = 47 * 1024
    assert backend._pinned_moe_ram_notice([({"model_size": 1}, 0)]) is None


def test_no_notice_when_the_live_verdict_does_not_reproduce(backend):
    backend.needed_mib = 30 * 1024
    assert backend._pinned_moe_ram_notice([({"model_size": 1}, 0)]) is None


def test_no_notice_when_ram_is_unreadable(backend, monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: None))
    assert backend._pinned_moe_ram_notice([({"model_size": 1}, 0)]) is None


def test_a_failing_check_drops_the_notice_not_the_load(backend, monkeypatch):
    def boom(
        self,
        fit_kwargs,
        growth_bytes,
        *,
        announce = True,
    ):
        raise RuntimeError("unpriced")

    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", boom)
    assert backend._pinned_moe_ram_notice([({"model_size": 1}, 0)]) is None


# Plan-only replay: Qwen4-35B-A3B UD-Q4_K_XL on Windows ROCm, a 16 GB card and 48 GB of RAM.
@pytest.fixture(scope = "module")
def replay(tmp_path_factory):
    import _launch_plan_harness as H
    data = H.run_matrix(
        jobs = 2,
        only = "rocm-win|qwen4_35b_a3b_q4kxl|v16|g4|r48|",
        workdir = str(tmp_path_factory.mktemp("lp")),
    )
    return {row["cell"]["avail_gb"]: row for row in data["results"].values()}


@pytest.mark.parametrize("avail", [33, 34, 36])
def test_replay_the_mapped_fallback_says_so(replay, avail):
    row = replay[avail]
    assert row["argv"], row.get("error")
    argv = row["argv"]
    assert "--load-mode" not in argv
    notice = row.get("warning") or ""
    assert notice.startswith(f"Loaded in slower mode: {avail}.0 GB of RAM free, about ")
    assert notice.endswith(" GB smaller, and reload for full speed.")
    assert avail < _needed_gb(notice) <= 40


def test_replay_the_pinned_plan_says_nothing(replay):
    row = replay[37]
    argv = row["argv"]
    assert argv, row.get("error")
    assert argv[argv.index("--load-mode") + 1] == "none"
    assert row.get("warning") is None


def test_replay_a_need_past_reachable_ram_says_nothing(replay):
    row = replay[40]
    assert row["argv"], row.get("error")
    assert "--load-mode" not in row["argv"]
    assert row.get("warning") is None


# RTX 3060 Ti with 32 GB of RAM (#28207).
def _small_card(
    tmp_path,
    *avail,
    env = None,
):
    import _launch_plan_harness as H

    profiles = {f"free{mib}": {"avail_mib": mib} for mib in avail}
    cells = [f"cuda-win|qwen4_35b_a3b_q4kxl|v08|g4|r32|{tag}" for tag in profiles]
    (plans,) = H.plan_variants(tmp_path, [(cells, env or {})], profiles = profiles)
    rows = [plans[cell] for cell in cells]
    return [(H.flag(argv, "--moe-cache-mib"), row.get("warning") or "") for row, _, argv in rows]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_dropped_expert_cache_says_how_much_ram_brings_it_back(tmp_path):
    (short_cache, short), (tight_cache, tight) = _small_card(tmp_path / "a", 22000, 24000)
    assert short_cache is None and tight_cache is None
    for notice in (short, tight):
        assert notice.startswith("Loaded in slower mode: "), notice
    assert 24 < _needed_gb(short) <= 27
    named = int(_needed_gb(short) * 1024) + 512
    ((cache, warning),) = _small_card(tmp_path / "b", named)
    assert cache == "auto"
    assert "slower mode" not in warning


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_build_that_drops_the_cache_anyway_promises_nothing(tmp_path):
    # Without pageable reuse, 26.2 GB (the amount the notice would name) still launches without the cache.
    rows = _small_card(tmp_path, 22000, 26850, env = {"UNSLOTH_MOE_CACHE_PAGEABLE": "off"})
    assert [cache for cache, _ in rows] == [None, None]
    assert not any("slower mode" in warning for _, warning in rows)
