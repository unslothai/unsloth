# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A spilled MoE load kept memory-mapped for want of free RAM tells the user how much it needed (#24637)."""

import re

import pytest

from core.inference.llama_cpp import LlamaCppBackend

# One worker plans the shared launches once.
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
        # The check under test may flag a past-share pin; the notice's search must not leave it.
        self._rocm_pin_past_share = True
        return fit_kwargs["avail_mib"] >= self.needed_mib

    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", keeps)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: b.free_mib)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: TOTAL_MIB)
    )
    return b


def _needed_gb(notice):
    return float(re.search(r"about (\d+\.\d) GB needed", notice).group(1))


def test_the_reported_host_names_its_free_and_needed_ram(backend):
    notice = backend._pinned_moe_ram_notice([({"model_size": 1}, 7 * MIB)])
    assert re.fullmatch(
        r"Loaded in slower mode: 33\.8 GB of RAM free, about 36\.[01] GB needed to keep the "
        r"model's experts in RAM\. Close other programs and reload for full speed\.",
        notice,
    )
    assert "\u2014" not in notice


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
    # The share-of-total rule: closing programs does not change total RAM.
    backend.needed_mib = 10**9
    assert backend._pinned_moe_ram_notice([({"model_size": 1}, 0)]) is None


def test_no_notice_when_the_need_is_past_what_closing_programs_frees(backend):
    # 15% of RAM stays in use on any desktop: a 47 GB need on a 48 GB host is not advice.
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
    assert notice.endswith("Close other programs and reload for full speed.")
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
