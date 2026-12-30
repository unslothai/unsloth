# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The settings that the native engine takes and never reads are named by the server, for the pages and in the load's record."""

from __future__ import annotations

import time
import types

import pytest

from core.inference import diffusion_engine_router as router
from core.inference import sd_cpp_backend as bk
from core.inference import torch_free
from core.inference.native_unused_settings import (
    H3_SPEEDS,
    IMAGE_SPEEDS,
    unused_record,
    unused_settings,
    VIDEO_SPEEDS,
)
from models.inference import (
    DiffusionLoadRequest,
    DiffusionStatusResponse,
    VideoLoadRequest,
    VideoStatusResponse,
)

SETTINGS = {
    "speed_mode",
    "text_encoder_quant",
    "attention_backend",
    "int8_attention",
    "transformer_cache",
    "lora_fuse",
}
ASKED = {
    "speed_mode": "eager",
    "attention_backend": "sage",
    "int8_attention": "on",
    "transformer_cache": "static",
    "lora_fuse": "on",
}


@pytest.mark.parametrize(
    "request_model,speeds",
    [
        (DiffusionLoadRequest, IMAGE_SPEEDS),
        (VideoLoadRequest, VIDEO_SPEEDS),
        (VideoLoadRequest, H3_SPEEDS),
    ],
)
def test_every_listed_value_is_one_a_load_can_ask_for(request_model, speeds):
    listed = unused_settings(speeds)
    assert set(listed) == SETTINGS
    for name, values in listed.items():
        if name not in request_model.model_fields:
            assert (request_model, name) == (VideoLoadRequest, "lora_fuse")
            continue
        for value, reason in values.items():
            asked = request_model(model_path = "a/b", **{name: value})
            assert getattr(asked, name) == value
            assert "native engine" in reason
        assert "auto" not in values


def test_the_record_names_only_what_was_asked_for_and_not_used():
    assert unused_record(dict.fromkeys(SETTINGS), IMAGE_SPEEDS) == {}
    assert unused_record({"transformer_cache": "off", "int8_attention": "auto"}, IMAGE_SPEEDS) == {}
    assert unused_record({"speed_mode": "max", "memory_mode": "fast"}, IMAGE_SPEEDS) == {}
    assert set(unused_record({"speed_mode": "max"}, VIDEO_SPEEDS)) == {"speed_mode"}
    # Dense is greyed on the pages, so a load that asked for it says so too.
    assert set(unused_record({"text_encoder_quant": "none"}, IMAGE_SPEEDS)) == {
        "text_encoder_quant"
    }
    assert unused_record({"transformer_cache": "none"}, IMAGE_SPEEDS) == {}
    policy = types.SimpleNamespace(request = "on")
    value, engaged, _reason, status = unused_record({"int8_attention": policy}, H3_SPEEDS)[
        "int8_attention"
    ]
    assert (value, engaged, status) == ("on", "off", "unsupported")


def _load_picture(monkeypatch, **asked):
    backend = bk.SdCppDiffusionBackend()
    engine = types.SimpleNamespace(version = lambda: "test", binary = "/x/sd-cli")
    monkeypatch.setattr(backend, "_resolve_backend", lambda: ("oneshot", None, engine))
    monkeypatch.setattr(backend, "_asset_specs", lambda *a, **k: [])
    monkeypatch.setattr(backend, "_preflight_companion_repos", lambda *a, **k: None)
    monkeypatch.setattr(backend, "_set_expected_bytes", lambda *a, **k: None)
    monkeypatch.setattr(
        backend,
        "_fetch_assets",
        lambda *a, **k: {"diffusion_model": "/m/z.gguf", "vae": "/m/vae.sft", "llm": "/m/llm.sft"},
    )
    monkeypatch.setattr(bk, "_assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr(bk, "_base_sample_sigmas", lambda _repo, base, *a, **k: (None, base))
    monkeypatch.setattr(
        bk, "resolve_diffusion_device_target", lambda *a, **k: types.SimpleNamespace(device = "cpu")
    )
    backend.begin_load("unsloth/Z-Image-Turbo-GGUF", gguf_filename = "z.gguf", **asked)
    for _ in range(200):
        if backend._state is not None or (backend._loading and backend._loading.error):
            break
        time.sleep(0.05)
    status = backend.status()
    assert status["loaded"], backend._loading and backend._loading.error
    return status


def test_a_picture_load_reports_the_settings_it_did_not_use(monkeypatch):
    record = _load_picture(monkeypatch, **ASKED, memory_mode = "balanced")["resolved"]
    for name, value in ASKED.items():
        entry = record[name]
        assert (entry["requested"], entry["status"]) == (value, "unsupported"), name
        assert "native engine" in entry["reason"]
    # No attention value, or the page would show it as the attention that runs.
    assert record["attention_backend"]["value"] is None


def test_a_plain_picture_load_reports_nothing_unused(monkeypatch):
    record = _load_picture(monkeypatch, speed_mode = "max", int8_attention = "auto")["resolved"]
    assert not SETTINGS & set(record)


NATIVE = {"loaded": True, "engine": "sd_cpp", "model_kind": "gguf", "family": "z-image"}


@pytest.mark.parametrize(
    "status,torch_missing,sent",
    [
        (NATIVE, False, True),
        # The same GGUF on PyTorch can be switched with the Engine select.
        ({**NATIVE, "engine": "diffusers"}, False, True),
        ({**NATIVE, "engine": "diffusers", "model_kind": "pipeline"}, False, False),
        # The engine of the last load says nothing about the next one.
        ({"loaded": False, "engine": "sd_cpp"}, False, False),
        ({"loaded": False, "engine": "diffusers"}, True, True),
    ],
)
def test_the_images_status_sends_the_list_when_native_can_be_next(
    monkeypatch, status, torch_missing, sent
):
    monkeypatch.setattr(torch_free, "torch_absent", lambda: torch_missing)
    monkeypatch.setattr(router, "host_runs_gguf_native_only", lambda: False)
    answer = router.engine_choice_status(status).get("native_unused_settings")
    assert answer == (unused_settings(IMAGE_SPEEDS) if sent else None)


def test_both_status_answers_carry_the_list():
    for answer in (DiffusionStatusResponse, VideoStatusResponse):
        assert "native_unused_settings" in answer.model_fields
