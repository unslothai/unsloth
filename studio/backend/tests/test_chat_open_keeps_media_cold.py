# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Opening Chat asks both media status routes; while no image or video model was ever used they answer
without importing the media backends, and answer exactly what the imported, unloaded backends do."""

import importlib.util
import json
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]

_CHILD = r"""
import json, os, sys, threading
sys.path.insert(0, sys.argv[1])
MEDIA = ("core.inference.diffusion", "core.inference.video")
out = {"imported": {}, "cold": {}, "full": {}}

from fastapi import FastAPI
from fastapi.testclient import TestClient
from auth import authentication as auth
from core.inference import diffusion_device
from core.inference import diffusion_engine_router as router
from core.inference import gpu_arbiter, media_keepwarm
from hub.services.models import deletion, downloads
from routes import inference, models, training, video
from utils.hardware import hardware as hw


def note(step):
    out["imported"][step] = [name for name in MEDIA if name in sys.modules]


app = FastAPI()
app.include_router(inference.studio_router, prefix = "/images_api")
app.include_router(video.router, prefix = "/video_api")
via_key = [False]
app.dependency_overrides[auth.get_current_subject] = lambda: "unsloth"
app.dependency_overrides[auth.authenticated_via_api_key] = lambda: via_key[0]
client = TestClient(app)


class Target:
    device = None


diffusion_device.resolve_diffusion_device_target = lambda **_: Target


def states():
    for name, device, target in (
        ("undetected", None, None),
        ("cpu", hw.DeviceType.CPU, "cpu"),
        ("cuda", hw.DeviceType.CUDA, "cuda"),
        ("mps", hw.DeviceType.MLX, "mps"),
    ):
        hw.DEVICE = device
        event = threading.Event()
        if device is not None:
            event.set()
        hw.DETECTION_COMPLETE = event
        Target.device = target
        caps = getattr(sys.modules.get("core.inference.video_families"), "video_family_capabilities", None)
        if caps is not None:
            caps.cache_clear()
        for key in (False, True):
            via_key[0] = key
            for pin in ("auto", "sd_cpp", "diffusers"):
                os.environ["UNSLOTH_DIFFUSION_ENGINE"] = pin
                for native in ("auto", "0"):
                    os.environ["UNSLOTH_DIFFUSION_SD_CPP"] = native
                    for reason in (None, "no GGUF"):
                        router._fallback_reason = reason
                        yield f"{name}/{key}/{pin}/{native}/{reason}"


def answers():
    got = {}
    for state in states():
        for path in (
            "/images_api/images/status",
            "/images_api/images/status?explicit_image=true",
            "/video_api/video/status",
        ):
            r = client.get(path)
            got[f"{state} {path}"] = [r.status_code, r.text]
    return got


note("start")
out["cold"] = answers()
note("status")
out["download"] = downloads._diffusion_load_in_flight("org/model")
note("download")
out["delete"] = [
    deletion._diffusion_blocks_delete("org/model"),
    deletion._video_blocks_delete("org/model"),
    models._active_diffusion_backend() is None,
    models._active_video_backend() is None,
]
note("delete")
deletion.any_model_load_blocks_cache_clear()
note("cache clear")
out["training"] = training._background_video_generation_active()
note("training")
media_keepwarm.engine_if_imported(gpu_arbiter.DIFFUSION)
media_keepwarm.engine_if_imported(gpu_arbiter.VIDEO)
note("idle unload")

import core.inference.diffusion, core.inference.video

out["full"] = answers()
out["engines"] = [
    type(media_keepwarm.engine_if_imported(owner)).__name__
    for owner in (gpu_arbiter.DIFFUSION, gpu_arbiter.VIDEO)
]
print("RESULT" + json.dumps(out))
"""


@pytest.fixture(scope = "module")
def fresh_process():
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(BACKEND)],
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 600,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT")]
    assert lines, done.stderr[-4000:]
    return json.loads(lines[-1][len("RESULT") :])


@pytest.mark.parametrize(
    "step", ["start", "status", "download", "delete", "cache clear", "training", "idle unload"]
)
def test_nothing_imports_an_unused_media_backend(fresh_process, step):
    assert fresh_process["imported"][step] == []


def test_the_cold_answer_is_the_full_answer(fresh_process):
    cold, full = fresh_process["cold"], fresh_process["full"]
    assert len(cold) == 4 * 2 * 3 * 2 * 2 * 3
    assert {code for code, _ in cold.values()} == {200}
    assert cold == full
    videos = {text for path, (_, text) in cold.items() if path.endswith("/video/status")}
    answers = [json.loads(text) for text in videos]
    if importlib.util.find_spec("diffusers") and importlib.util.find_spec("torch"):
        assert all(answer["supported_families"] for answer in answers)
    if any(answer["modular_families"] for answer in answers):
        # Only with a diffusers that has the modular families does Apple's list differ.
        assert len(videos) == 2, "Apple's shorter family list was never compared"


def test_an_unused_backend_blocks_nothing(fresh_process):
    assert fresh_process["download"] is False
    assert fresh_process["delete"] == [None, None, True, True]
    assert fresh_process["training"] is False


def test_an_imported_backend_is_asked(fresh_process):
    assert fresh_process["engines"] == ["DiffusionBackend", "VideoBackend"]


def test_another_selected_engine_is_asked_without_diffusers(monkeypatch):
    from core.inference import diffusion_engine_router as router
    from core.inference import media_keepwarm

    native = object()
    monkeypatch.delitem(sys.modules, "core.inference.diffusion", raising = False)
    monkeypatch.setattr(router, "get_active_diffusion_engine", lambda: native)
    monkeypatch.setattr(router, "_active_engine_name", router.ENGINE_SD_CPP)
    assert media_keepwarm.engine_if_imported(media_keepwarm.DIFFUSION) is native
    monkeypatch.setattr(router, "_active_engine_name", router.ENGINE_DIFFUSERS)
    assert media_keepwarm.engine_if_imported(media_keepwarm.DIFFUSION) is None


def test_an_import_in_progress_is_waited_for(monkeypatch, tmp_path):
    """The name is in sys.modules from the first line of the import, so the full code answers."""
    from core.inference import media_keepwarm

    gate = types.SimpleNamespace(entered = threading.Event(), go = threading.Event())
    monkeypatch.setitem(sys.modules, "_media_import_gate", gate)
    package = sys.modules["core.inference"]
    (tmp_path / "video.py").write_text(
        "import _media_import_gate as gate\n"
        "gate.entered.set()\n"
        "gate.go.wait(30)\n"
        "def get_video_backend():\n"
        "    return 'loading backend'\n",
        encoding = "utf-8",
    )
    monkeypatch.delitem(sys.modules, "core.inference.video", raising = False)
    monkeypatch.setattr(package, "video", None, raising = False)
    monkeypatch.setattr(package, "__path__", [str(tmp_path), *package.__path__])

    def _import():
        import core.inference.video  # noqa: F401

    importer = threading.Thread(target = _import)
    importer.start()
    assert gate.entered.wait(30)
    seen = []
    reader = threading.Thread(
        target = lambda: seen.append(media_keepwarm.engine_if_imported(media_keepwarm.VIDEO))
    )
    reader.start()
    reader.join(0.3)
    waited = reader.is_alive()
    gate.go.set()
    importer.join(30)
    reader.join(30)
    sys.modules.pop("core.inference.video", None)
    assert waited and seen == ["loading backend"]
