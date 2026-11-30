# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
from io import BytesIO

from PIL import Image


def _png_b64() -> str:
    buf = BytesIO()
    Image.new("RGB", (2, 2), (1, 2, 3)).save(buf, format = "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_legacy_generate_stream_names_the_loaded_gguf(monkeypatch):
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_subject
    import routes.inference as inference_route

    monkeypatch.setattr(
        inference_route, "get_inference_backend", lambda: SimpleNamespace(active_model_name = None)
    )
    monkeypatch.setattr(
        inference_route, "_loaded_slot_ident", lambda: "unsloth/gemma-4-E2B-it-GGUF"
    )
    app = FastAPI()
    app.include_router(inference_route.router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    r = TestClient(app).post(
        "/api/inference/generate/stream",
        json = {"messages": [{"role": "user", "content": "hi"}], "image_base64": _png_b64()},
    )

    assert r.status_code == 400, r.text
    assert "unsloth/gemma-4-E2B-it-GGUF" in r.text
    assert "/v1/chat/completions" in r.text
