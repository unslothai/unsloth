# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Two devices of one account: Stop on one ends its own picture, not the picture the other draws."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx
import pytest

from auth import policy

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_image_batch_foreign_unload_guard import (  # noqa: E402,F401 -- the fixture is found by name
    _create,
    _until,
    _waiting,
    multi_account_studio,
)

GENERATE = "/api/inference/images/generate"
CANCEL = GENERATE + "/cancel"


@pytest.fixture
def studio(multi_account_studio, monkeypatch):  # noqa: F811
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: False)
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: False)
    return multi_account_studio


def _named(run) -> dict:
    return {"X-Unsloth-Run-Sequence": run} if run else {}


def _run(app, scenario) -> None:
    async def main():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as http:

            def draw(prompt, run, **extra):
                body = {**_create(prompt), **extra}
                return asyncio.ensure_future(http.post(GENERATE, json = body, headers = _named(run)))

            async def stop(run):
                return (await http.post(CANCEL, headers = _named(run))).json()

            await scenario(draw, stop)

    asyncio.run(main())


@pytest.mark.parametrize("extra", [{}, {"seed": 3}], ids = ["joins a batch", "waits alone"])
@pytest.mark.parametrize("named", [True, False])
def test_stop_on_a_waiting_device_leaves_the_picture_being_drawn(studio, extra, named):
    app, backend, hold_slot, slot_release, _entered, _release, calls, _saved = studio

    async def scenario(draw, stop):
        hold_slot()
        drawing = backend._active_generate_cancel
        phone = draw("phone", "phone", **extra)
        await _until(lambda: _waiting() or len(backend._queued_generate_cancels) > 0)
        assert await stop("another run") == {"cancelled": False}
        assert not phone.done()
        assert await stop("phone" if named else None) == {"cancelled": True}
        # Without a name, as an older page asks, Stop still ends whatever is drawing.
        assert drawing.is_set() is not named
        if named:
            answer = await phone
            assert answer.status_code == 409 and "cancel" in answer.json()["detail"].lower()
            assert calls == []
        slot_release.set()
        await phone

    _run(app, scenario)


@pytest.mark.parametrize("stopped", ["desktop", "phone"])
def test_stop_in_a_shared_batch_keeps_the_other_devices_picture(studio, stopped):
    app, _backend, hold_slot, slot_release, entered, release, _calls, saved = studio

    async def scenario(draw, stop):
        hold_slot()
        runs = {}
        for count, name in enumerate(("desktop", "phone"), 1):
            runs[name] = draw(name, name)
            await _until(lambda count = count: _waiting() >= count)
        slot_release.set()
        await _until(entered.is_set)
        assert await stop(stopped) == {"cancelled": True}
        release.set()
        answers = {name: await run for name, run in runs.items()}
        kept = next(name for name in runs if name != stopped)
        assert answers[stopped].status_code == 409
        assert answers[kept].status_code == 200, answers[kept].text
        assert [record["prompt"] for record in saved] == [kept]

    _run(app, scenario)
