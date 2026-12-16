# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A dismissed iGPU notice stays dismissed only for the allocation it was dismissed at."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import igpu_carveout_notice_settings as notice  # noqa: E402


class TestAFreshInstall:
    def test_nothing_is_dismissed(self):
        assert notice.get_dismissed_at_gb() is None
        assert notice.notice_already_dismissed(32.0) is False

    def test_an_unknown_allocation_is_not_silenced(self):
        assert notice.notice_already_dismissed(None) is False


class TestDismissal:
    def test_dismissing_silences_the_same_allocation(self):
        notice.dismiss_notice(32.0)
        assert notice.get_dismissed_at_gb() == 32.0
        assert notice.notice_already_dismissed(32.0) is True

    def test_it_stays_silent_at_a_smaller_allocation(self):
        notice.dismiss_notice(64.0)
        assert notice.notice_already_dismissed(32.0) is True

    def test_it_speaks_again_after_the_user_raises_the_allocation(self):
        notice.dismiss_notice(32.0)
        assert notice.notice_already_dismissed(64.0) is False

    def test_a_driver_rounding_difference_does_not_re_show_it(self):
        notice.dismiss_notice(95.83)
        assert notice.notice_already_dismissed(95.9) is True

    def test_dismissal_only_ever_rises(self):
        notice.dismiss_notice(64.0)
        notice.dismiss_notice(16.0)
        assert notice.get_dismissed_at_gb() == 64.0

    def test_an_unknown_allocation_is_silent_once_dismissed(self):
        notice.dismiss_notice(32.0)
        assert notice.notice_already_dismissed(None) is True


class TestCorruptRows:
    """A bad row must fail toward showing the notice, never toward hiding it."""

    def test_junk_reads_as_never_dismissed(self):
        from storage.studio_db import upsert_app_settings
        for junk in ("banana", "", -5, 0, True, False, None):
            upsert_app_settings({notice.IGPU_CARVEOUT_NOTICE_KEY: junk})
            assert notice.get_dismissed_at_gb() is None, junk
            assert notice.notice_already_dismissed(32.0) is False, junk

    def test_a_numeric_string_is_honoured(self):
        from storage.studio_db import upsert_app_settings
        upsert_app_settings({notice.IGPU_CARVEOUT_NOTICE_KEY: "48"})
        assert notice.get_dismissed_at_gb() == 48.0

    def test_dismissing_with_junk_does_not_crash_or_store(self):
        assert notice.dismiss_notice(None) is None
        assert notice.dismiss_notice(-1) is None
        assert notice.get_dismissed_at_gb() is None


class TestAHostileDismissalValue:
    """current_gb is client-controlled and json accepts Infinity; storing that would silence the notice."""

    @pytest.mark.parametrize(
        "value",
        [
            float("inf"),
            float("-inf"),
            float("nan"),
            10**9,
            2**53,
            -1,
            0,
        ],
    )
    def test_it_cannot_silence_the_notice_forever(self, value):
        notice.dismiss_notice(value)
        assert notice.notice_already_dismissed(32.0) is False, value

    @pytest.mark.parametrize(
        "stored",
        [
            float("inf"),
            float("nan"),
            "Infinity",
            "1e999",
            "-inf",
        ],
    )
    def test_a_corrupt_row_reads_as_never_dismissed(self, stored):
        from storage.studio_db import upsert_app_settings
        upsert_app_settings({notice.IGPU_CARVEOUT_NOTICE_KEY: stored})
        assert notice.notice_already_dismissed(32.0) is False, stored


class TestTheToleranceBoundary:
    """The slack is a tenth of a GB, and both sides arrive rounded to a tenth."""

    def test_a_reading_exactly_one_tenth_above_stays_dismissed(self):
        # 95.8 + 0.1 is 95.89999999999999 in binary floats.
        assert 95.8 + 0.1 == pytest.approx(95.9), "the float is only 1 ulp off"
        assert (95.9 <= 95.8 + 0.1) is False, "which is what the old comparison read"
        notice.dismiss_notice(95.8)
        assert notice.notice_already_dismissed(95.9) is True

    def test_two_tenths_above_still_speaks(self):
        notice.dismiss_notice(95.8)
        assert notice.notice_already_dismissed(96.0) is False

    def test_the_boundary_holds_across_the_ladder(self):
        for rung in (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128):
            reading = round(rung - 0.2, 1)
            notice.dismiss_notice(reading)
            assert notice.notice_already_dismissed(round(reading + 0.1, 1)) is True, rung
            assert notice.notice_already_dismissed(round(reading + 0.2, 1)) is False, rung


class TestShowAgain:
    """Settings' "Show again" undoes "Don't show again"; nothing else did, so a click was forever."""

    def test_clearing_re_arms_the_notice(self):
        notice.dismiss_notice(32.0)
        notice.clear_dismissal()
        assert notice.get_dismissed_at_gb() is None
        assert notice.notice_already_dismissed(32.0) is False

    def test_a_later_dismissal_starts_from_nothing(self):
        # Dismissal only rises, so a stale 64 GB record would otherwise outvote the new click.
        notice.dismiss_notice(64.0)
        notice.clear_dismissal()
        notice.dismiss_notice(16.0)
        assert notice.get_dismissed_at_gb() == 16.0

    def test_clearing_a_notice_never_dismissed_is_harmless(self):
        notice.clear_dismissal()
        assert notice.get_dismissed_at_gb() is None


class TestTheRoutes:
    @pytest.fixture
    def client(self, monkeypatch):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        import routes.inference as inference_routes
        import routes.settings as settings

        resident = {"advice": None}

        def _resident():
            if isinstance(resident["advice"], Exception):
                raise resident["advice"]
            return resident["advice"]

        monkeypatch.setattr(inference_routes, "resident_carveout_advice", _resident)
        app = FastAPI()
        app.include_router(settings.router)
        app.dependency_overrides[settings.get_current_subject] = lambda: "admin"
        return TestClient(app, raise_server_exceptions = False), resident

    ADVICE = {
        "current_gb": 32.0,
        "needed_gb": 42.9,
        "suggested_gb": 48,
        "machine_gb": 127.8,
        "host_left_gb": 79.8,
        "message": "Weights need about 43 GB ...",
    }

    def test_a_fresh_install_reports_nothing(self, client):
        c, _ = client
        response = c.get("/igpu-carveout-notice")
        assert response.status_code == 200
        assert response.json() == {"dismissed_at_gb": None, "advice": None}

    def test_delete_undoes_the_toast_action(self, client):
        c, _ = client
        assert c.post("/igpu-carveout-notice/dismiss", json = {"current_gb": 32}).status_code == 200
        assert c.get("/igpu-carveout-notice").json()["dismissed_at_gb"] == 32.0

        response = c.delete("/igpu-carveout-notice/dismiss")
        assert response.status_code == 200
        assert response.json() == {"dismissed_at_gb": None}
        assert c.get("/igpu-carveout-notice").json()["dismissed_at_gb"] is None
        assert notice.notice_already_dismissed(32.0) is False

    def test_the_advice_is_shown_even_while_dismissed(self, client):
        c, resident = client
        resident["advice"] = self.ADVICE
        c.post("/igpu-carveout-notice/dismiss", json = {"current_gb": 32})
        assert c.get("/igpu-carveout-notice").json() == {
            "dismissed_at_gb": 32.0,
            "advice": self.ADVICE,
        }

    def test_an_unreadable_backend_still_lets_the_dismissal_be_cleared(self, client):
        c, resident = client
        resident["advice"] = RuntimeError("backend went away")
        notice.dismiss_notice(32.0)
        response = c.get("/igpu-carveout-notice")
        assert response.status_code == 200
        assert response.json() == {"dismissed_at_gb": 32.0, "advice": None}

    def test_a_failed_clear_is_reported_not_swallowed(self, client, monkeypatch):
        import storage.studio_db as studio_db

        c, _ = client
        notice.dismiss_notice(32.0)

        def _boom(*_args, **_kwargs):
            raise OSError("database is locked")

        monkeypatch.setattr(studio_db, "upsert_app_settings", _boom)
        assert c.delete("/igpu-carveout-notice/dismiss").status_code == 500
        assert notice.get_dismissed_at_gb() == 32.0
