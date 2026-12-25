# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The steps, guidance and sizes the pages read from the server. A changed row regenerates the list the frontend tests
seed with ``UNSLOTH_FREEZE_UPDATE=1 pytest tests/test_media_recipes.py``."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.inference import diffusion_families as df
from core.inference import video_families as vf
from core.inference.media_catalog_updates import built_in_recipes

FIXTURES = Path(__file__).parent / "fixtures"
SNAPSHOT = FIXTURES / "media_recipes.json"
# media-recipes.test.ts reads the same names.
NAMES = json.loads((FIXTURES / "model_recipe_names.json").read_text(encoding = "utf-8"))


def _rows(value, indent = ""):
    """One line per row, so a changed recipe is a one-line diff."""
    if isinstance(value, dict) and any(isinstance(v, (dict, list)) for v in value.values()):
        inner = ",\n".join(
            f"{indent} {json.dumps(k)}: {_rows(v, indent + ' ')}" for k, v in value.items()
        )
        return f"{{\n{inner}\n{indent}}}"
    if isinstance(value, list):
        return "[\n" + ",\n".join(f"{indent} {json.dumps(v)}" for v in value) + f"\n{indent}]"
    return json.dumps(value)


def test_the_list_the_frontend_tests_use_is_the_one_the_server_sends():
    if os.environ.get("UNSLOTH_FREEZE_UPDATE") == "1":
        SNAPSHOT.write_text(_rows(built_in_recipes()) + "\n", encoding = "utf-8")
    assert built_in_recipes() == json.loads(SNAPSHOT.read_text(encoding = "utf-8"))


def test_the_catalog_route_carries_the_built_in_list(monkeypatch):
    from auth.authentication import get_current_subject
    from routes import media_catalog_updates as route

    monkeypatch.setattr(route, "get_media_catalog", lambda: {"schemaVersion": 1})
    app = FastAPI()
    app.include_router(route.router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    body = TestClient(app).get("/api/inference/media-catalog").json()
    assert body["recipes"] == built_in_recipes()


@pytest.mark.parametrize("case", NAMES, ids = lambda c: "/".join((c["repo"], c.get("file", ""))))
def test_a_name_gets_the_same_recipe_as_on_the_pages(case):
    ids = (case.get("file"), case["repo"])
    if case["kind"] == "image":
        got = df.default_generation_params(*ids, case.get("family"))
        if case.get("family") == "anima":
            got = df.default_generation_params("circlestone-labs/Anima", *ids)
    else:
        fam = vf.detect_video_family(case["repo"], case.get("family"))
        got = vf.default_video_generation_params(
            *ids,
            fallback = (fam.default_steps, fam.default_guidance) if fam else (8, 1.0),
            family = fam.name if fam else None,
        )
    assert got == (case["steps"], case["guidance"])


def test_a_companion_base_repo_does_not_make_the_checkpoint_fast():
    # FLUX.1's base repo is schnell; the header says this file is dev.
    ids = ("my_flux.safetensors", "flux.1-dev", "/models/mine", "black-forest-labs/FLUX.1-schnell")
    assert df.default_generation_params(*ids) == (20, 3.5)


def test_a_shipped_sigma_grid_outranks_a_name_hint():
    assert df.generation_params_with_grid((1.0, 0.5), "someone/x-8step") == (2, 0.0)
