# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import time

import routes.models as models_routes


def test_the_scan_does_not_stall_other_requests(monkeypatch, tmp_path):
    scan_seconds = 0.3
    heartbeat_seconds = 0.01

    def _slow_scan(outputs_dir: str, exports_dir: str, hf_token):
        time.sleep(scan_seconds)
        return []

    monkeypatch.setattr(models_routes, "_scan_loras_sync", _slow_scan)
    monkeypatch.setattr(models_routes, "resolve_output_dir", lambda value: tmp_path)
    monkeypatch.setattr(models_routes, "resolve_export_dir", lambda value: tmp_path)

    ticks: list[float] = []
    during: list[int] = []

    async def _drive():
        stop = False

        async def heartbeat():
            while not stop:
                ticks.append(time.perf_counter())
                await asyncio.sleep(heartbeat_seconds)

        beat = asyncio.create_task(heartbeat())
        await asyncio.sleep(heartbeat_seconds * 5)
        before = len(ticks)
        await models_routes.scan_loras(
            outputs_dir = str(tmp_path),
            exports_dir = str(tmp_path),
            current_subject = "test-user",
        )
        during.append(len(ticks) - before)
        stop = True
        beat.cancel()
        try:
            await beat
        except asyncio.CancelledError:
            pass

    asyncio.run(_drive())

    # A blocking scan records 0 ticks, so the floor is loose.
    assert during[0] >= 3, f"heartbeat ran {during[0]} times during a {scan_seconds}s scan"
