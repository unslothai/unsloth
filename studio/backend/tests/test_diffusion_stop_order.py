# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stop, a second Stop, Start and quit in quick succession, with real child processes."""

from __future__ import annotations

import asyncio
import signal
import threading
import time

import pytest

_BODY = {
    "base_model": "stabilityai/sdxl-turbo",
    "data_dir": "uploads/my-images",
    "output_dir": "my-lora-run",
    "train_steps": 10,
}


# The spawned child imports this module, so Studio is imported inside the tests only.
def _loads_and_ignores_sigterm(*, event_queue, stop_queue, config):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    event_queue.put({"type": "model_load_started"})
    time.sleep(120)


def _wait_loading(service):
    deadline = time.monotonic() + 60
    while "Loading base" not in service.status()["message"]:
        assert time.monotonic() < deadline, service.status()
        time.sleep(0.02)
    return service._proc


@pytest.fixture
def service(monkeypatch, tmp_path):
    import core.training.diffusion_training_service as dts
    import routes.training as tr

    class _LLM:
        def is_training_active(self):
            return False

    svc = dts.DiffusionTrainingService(target = _loads_and_ignores_sigterm)
    monkeypatch.setattr(dts, "get_diffusion_training_service", lambda: svc)
    monkeypatch.setattr(svc, "_persist_run_record", lambda: None)
    monkeypatch.setattr(tr, "get_training_backend", lambda: _LLM())
    monkeypatch.setattr(tr, "_free_gpu_for_diffusion_training", lambda: None)
    monkeypatch.setattr(
        "core.training.diffusion_train_common.training_pipeline_import_error", lambda family: None
    )
    monkeypatch.setattr(
        "core.training.diffusion_train_common.discover_image_caption_pairs",
        lambda data_dir, **kw: [("img.png", "caption")],
    )
    yield svc
    if svc._proc is not None and svc._proc.is_alive():
        svc._proc.kill()
        svc._proc.join(10)


def test_stop_twice_then_start_keeps_only_the_new_run(service, monkeypatch):
    import routes.training as tr
    from models.training import DiffusionTrainingStartRequest

    body = DiffusionTrainingStartRequest(**_BODY)
    on_loop, join = [], threading.Thread.join

    def recorded(thread, timeout = None):
        if thread is service._pump and thread.is_alive():
            on_loop.append(threading.current_thread() is threading.main_thread())
        return join(thread, timeout)

    async def run():
        first = (await tr.start_diffusion_training(body, "u", False)).job_id
        old = await asyncio.to_thread(_wait_loading, service)
        monkeypatch.setattr(threading.Thread, "join", recorded)
        stops = [
            asyncio.create_task(tr.stop_diffusion_training(None, current_subject = "u"))
            for _ in range(2)
        ]
        await asyncio.sleep(0)
        second = (await tr.start_diffusion_training(body, "u", False)).job_id
        return first, old, second, [r["status"] for r in await asyncio.gather(*stops)]

    first, old, second, stops = asyncio.run(run())
    assert sorted(stops) == ["idle", "stopping"]
    assert first != second and not old.is_alive()
    assert service.job_id == second and service.is_active()
    assert not any(on_loop)
    new = _wait_loading(service)
    assert service.stop(job_id = first) is False and new.is_alive()
    assert service.stop(job_id = second) is True and not new.is_alive()


def test_a_stop_before_the_first_run_never_reaches_the_service(service, monkeypatch):
    import routes.training as tr
    monkeypatch.setattr(service, "stop", lambda **_: pytest.fail("could end a run started since"))
    assert asyncio.run(tr.stop_diffusion_training(None, current_subject = "u")) == {"status": "idle"}


def test_quit_during_a_stop_leaves_no_child(service):
    service.start(dict(_BODY))
    child = _wait_loading(service)
    stop = threading.Thread(target = service.stop)
    stop.start()
    assert service.stop_for_shutdown(timeout = 30) is True
    stop.join(30)
    assert not stop.is_alive() and not child.is_alive()
    assert service.status()["status"] == "stopped"
