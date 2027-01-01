# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
import types

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import diffusion_families, media_catalog, video_families
from core.inference.diffusion_inference_info import family_inference_infos
from hub.services.models import account_access
from utils.api_errors import install_api_error_handlers


@pytest.fixture
def selectable(monkeypatch):
    # Selectability needs diffusers, so it is faked.
    hidden = set()

    def pick(fam):
        return fam.name not in hidden

    monkeypatch.setattr(diffusion_families, "family_selectable", pick)
    monkeypatch.setattr(media_catalog, "family_selectable", pick)
    return hidden


def _rows():
    return [row.model_dump() for row in media_catalog.media_catalog_payload().models]


def test_every_selectable_family_is_a_row_sized_from_its_registry(selectable):
    rows = _rows()
    bf16 = {i["family"]: i["estimated_resident_gb"]["bf16"] for i in family_inference_infos()}
    images = [row for row in rows if row["kind"] == "image" and not row["low_vram"]]
    assert [row["family"] for row in images] == [f.name for f in diffusion_families._FAMILIES]
    for row in images:
        expected = bf16.get(row["family"])
        assert row["size_bytes"] == (None if expected is None else round(expected * 1e9))
        assert row["low_vram"] is False
    videos = [row for row in rows if row["kind"] == "video" and not row["low_vram"]]
    assert [row["family"] for row in videos] == [f.name for f in video_families._FAMILIES]
    sizes = {f.name: f.bf16_components_gb for f in video_families._FAMILIES}
    for row in videos:
        assert row["size_bytes"] == round(sum(sizes[row["family"]]) * 1e9)
    assert set(rows[0]) == {
        "id",
        "kind",
        "family",
        "display_name",
        "size_bytes",
        "low_vram",
        "video_limits",
    }
    kinds = [row["kind"] for row in rows]
    assert kinds == sorted(kinds)


def test_video_gguf_repos_are_low_vram_rows_without_a_size(selectable):
    ggufs = [row for row in _rows() if row["low_vram"] and row["kind"] == "video"]
    expected = [(f.gguf_repo, f.name) for f in video_families._FAMILIES if f.gguf_repo]
    assert [(row["id"], row["family"]) for row in ggufs] == expected
    assert {row["size_bytes"] for row in ggufs} == {None}
    assert {row["kind"] for row in ggufs} == {"video"}


def test_with_nothing_loaded_a_row_says_what_a_clip_may_ask_for(selectable):
    families = {fam.name: fam for fam in video_families._FAMILIES}
    rows = _rows()
    assert all(row["video_limits"] is None for row in rows if row["kind"] == "image")
    videos = [row for row in rows if row["kind"] == "video"]
    assert {row["family"] for row in videos} == set(families)
    for row in videos:
        fam, limits = families[row["family"]], row["video_limits"]
        check = video_families.validate_video_request_shape
        assert limits["resolution_presets"]
        for width, height in limits["resolution_presets"]:
            check(fam, width, height, limits["num_frames"], limits["fps"])
        step, offset = limits["frame_step"], limits["frame_offset"]
        shortest = next(
            n
            for n in range(limits["min_num_frames"], limits["min_num_frames"] + step)
            if (n - offset) % step == 0
        )
        check(fam, num_frames = shortest)
        with pytest.raises(video_families.VideoShapeError):
            check(fam, num_frames = shortest + 1 if step > 1 else limits["max_num_frames"] + 1)
        with pytest.raises(video_families.VideoShapeError):
            check(fam, limits["resolution_multiple"] + 1, limits["resolution_multiple"])


def test_mirror_ids_resolve_back_to_their_family(selectable):
    rows = _rows()
    by_id = {row["id"]: row for row in rows}
    assert by_id["unsloth/FLUX.1-schnell"]["family"] == "flux.1"
    assert by_id["unsloth/Wan2.2-TI2V-5B-GGUF"]["display_name"] == "Wan2.2-TI2V-5B-GGUF"
    for row in rows:
        detect = diffusion_families.detect_family
        if row["kind"] == "video":
            detect = video_families.detect_video_family
        assert detect(row["id"]).name == row["family"], row["id"]


def test_apple_silicon_drops_the_video_pipelines_it_cannot_run_but_keeps_their_gguf(selectable):
    everywhere = {(r["family"], r["id"], r["low_vram"]) for r in _rows() if r["kind"] == "video"}
    on_mps = media_catalog.media_catalog_payload(device = "mps").models
    dropped = {fam.name for fam in video_families._FAMILIES if fam.modular_workflow}
    assert dropped and {(r.family, r.id, r.low_vram) for r in on_mps if r.kind == "video"} == {
        row for row in everywhere if row[0] not in dropped or row[2]
    }


def test_minimax_h3_video_gguf_is_listed_on_apple_silicon(selectable):
    # The Mac load refusal for the H3 pipeline points at this GGUF.
    def h3(device):
        return [
            (r.id, r.low_vram)
            for r in media_catalog.media_catalog_payload(device = device).models
            if r.kind == "video" and r.family == "minimax-h3"
        ]

    assert h3("mps") == [("unsloth/MiniMax-H3-GGUF", True)]
    for device in (None, "cuda", "cpu", "xpu"):
        assert h3(device) == [("unsloth/MiniMax-H3", False), ("unsloth/MiniMax-H3-GGUF", True)]
    selectable.add("minimax-h3")
    assert h3("mps") == [] and h3("cuda") == []


def test_devices_that_run_every_video_pipeline_keep_the_same_video_rows(selectable):
    for device in (None, "cuda", "cuda:1", "cpu", "xpu", ""):
        videos = [
            (r.family, r.id, r.low_vram)
            for r in media_catalog.media_catalog_payload(device = device).models
            if r.kind == "video"
        ]
        expected = []
        for fam in video_families.pipeline_available_video_families(device = device):
            expected.append(
                (fam.name, diffusion_families.mirror_repo(fam.base_repo) or fam.base_repo, False)
            )
            if fam.gguf_repo:
                expected.append((fam.name, fam.gguf_repo, True))
        assert videos == expected, device


H3 = "minimax-h3-image"
H3_GGUF = "unsloth/MiniMax-H3-Image-GGUF"


def _h3_ids(device):
    models = media_catalog.media_catalog_payload(device = device).models
    return [(m.id, m.kind, m.low_vram) for m in models if m.family == H3]


@pytest.mark.parametrize("device", ["mps", "cpu"])
def test_where_the_h3_pipeline_cannot_load_only_its_gguf_is_listed(selectable, monkeypatch, device):
    monkeypatch.delenv("UNSLOTH_H3_IMAGE_ALLOW_ANY_DEVICE", raising = False)
    assert _h3_ids(device) == [(H3_GGUF, "image", True)]


@pytest.mark.parametrize("device", ["cuda", "cuda:1", None])
def test_on_cuda_the_h3_pipeline_stays_and_its_gguf_joins_it(selectable, device):
    assert _h3_ids(device) == [
        ("MiniMaxAI/MiniMax-H3-Image", "image", False),
        (H3_GGUF, "image", True),
    ]


def test_the_h3_gguf_row_survives_an_unselectable_pipeline(selectable):
    selectable.add(H3)
    assert _h3_ids("mps") == [(H3_GGUF, "image", True)]


def test_only_the_cuda_only_family_changes_off_cuda(selectable):
    def base_rows(device):
        models = media_catalog.media_catalog_payload(device).models
        return [r.id for r in models if r.kind == "image" and not r.low_vram]

    # Ideogram 4.6 is CUDA-only because its vendored pipeline was measured there only (#23504).
    cuda_only = {fam.base_repo for fam in diffusion_families._FAMILIES if fam.pipeline_cuda_only}
    assert cuda_only == {"MiniMaxAI/MiniMax-H3-Image", "ideogram-ai/Ideogram-4.6-dev"}
    assert set(base_rows("cuda")) - set(base_rows("mps")) == cuda_only
    image_ggufs = [
        (r.id, r.family)
        for r in media_catalog.media_catalog_payload("cuda").models
        if r.kind == "image" and r.low_vram
    ]
    assert image_ggufs == [(H3_GGUF, H3)]
    assert diffusion_families.detect_family_for_pick(H3_GGUF).name == H3


@pytest.mark.parametrize("device", ["cuda", "cuda:1", "mps", "cpu", "xpu", ""])
def test_the_catalog_refusal_matches_the_loader(monkeypatch, device):
    from core.inference import diffusion_minimax_h3_image as h3i

    monkeypatch.delenv(h3i.ALLOW_ANY_DEVICE_ENV, raising = False)
    fam = next(f for f in diffusion_families._FAMILIES if f.name == H3)
    assert fam.catalog_gguf_repo == h3i.H3_IMAGE_GGUF_REPO
    loader_refuses = bool(h3i.h3_image_device_refusal(device))
    # "" is an unread device: the catalog refuses nothing there, but the loader does.
    assert diffusion_families.pipeline_device_refused(fam, device) == (
        loader_refuses and device != ""
    )


def test_the_route_asks_for_the_device(client, monkeypatch):
    from core.inference import diffusion_device

    seen = []
    target = type("Target", (), {"device": "mps"})()
    monkeypatch.setattr(diffusion_device, "resolve_diffusion_device_target", lambda: target)
    monkeypatch.setattr(
        media_catalog, "media_catalog_payload", lambda device = None: seen.append(device) or PAYLOAD
    )
    assert client.get("/api/inference/media/catalog").status_code == 200
    assert seen == ["mps"]


def test_an_unselectable_family_is_left_out(selectable):
    selectable.update({"flux.1", "wan2.2-ti2v-5b"})
    families = {row["family"] for row in _rows()}
    assert "flux.1" not in families and "wan2.2-ti2v-5b" not in families
    assert "z-image" in families and "ltx-2" in families


@pytest.fixture
def client():
    from routes import inference

    app = FastAPI()
    install_api_error_handlers(app)
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    app.include_router(inference.router, prefix = "/api/inference")
    app.include_router(inference.studio_router, prefix = "/api/inference")
    app.include_router(inference.router, prefix = "/v1")
    yield TestClient(app)


PAYLOAD = media_catalog.MediaCatalogResponse(
    models = [
        {"id": "unsloth/Z-Image-Turbo", "kind": "image", "family": "z-image", "display_name": "Z"},
        {"id": "unsloth/FLUX.2-dev", "kind": "image", "family": "flux.2-dev", "display_name": "F"},
    ]
)


def test_the_route_serves_every_row_to_the_owner(client, monkeypatch):
    monkeypatch.setattr(media_catalog, "media_catalog_payload", lambda device = None: PAYLOAD)
    response = client.get("/api/inference/media/catalog")
    assert response.status_code == 200
    assert media_catalog.MediaCatalogResponse.model_validate(response.json()) == PAYLOAD
    assert client.get("/v1/media/catalog").status_code == 404


def test_a_managed_account_sees_only_the_rows_it_may_use(client, monkeypatch):
    monkeypatch.setattr(media_catalog, "media_catalog_payload", lambda device = None: PAYLOAD)
    seen = []
    monkeypatch.setattr(account_access, "managed_account", lambda: True)
    monkeypatch.setattr(account_access, "model_grants", lambda: set())
    monkeypatch.setattr(account_access, "_warm_public_repos", lambda *a: None)
    monkeypatch.setattr(
        account_access,
        "model_visible",
        lambda reference, **_k: seen.append(reference) or "FLUX" not in reference,
    )
    response = client.get("/api/inference/media/catalog")
    assert [row["id"] for row in response.json()["models"]] == ["unsloth/Z-Image-Turbo"]
    assert seen == ["unsloth/Z-Image-Turbo", "unsloth/FLUX.2-dev"]
    assert len(PAYLOAD.models) == 2


def test_a_builder_failure_answers_503_without_its_text(client, monkeypatch):
    def build(device = None):
        raise RuntimeError("/home/me/.cache/huggingface exploded")

    monkeypatch.setattr(media_catalog, "media_catalog_payload", build)
    response = client.get("/api/inference/media/catalog")
    assert response.status_code == 503
    assert "Unsloth Studio could not list image and video models right now." in response.text
    assert "exploded" not in response.text


@pytest.mark.parametrize("torch_installed", [True, False])
def test_every_listed_model_passes_the_check_of_its_load(selectable, monkeypatch, torch_installed):
    from core.inference import diffusion, diffusion_engine_router, torch_free, video
    from core.inference.diffusion import DiffusionBackend
    from core.inference.video import VideoBackend

    # On a PC with an NVIDIA card and every library in place, no row may be refused.
    monkeypatch.setattr(diffusion_engine_router, "native_binary_installed", lambda **_k: True)
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_ALLOW_ANY_DEVICE", "1")
    monkeypatch.setattr(diffusion_families, "family_pipeline_available", lambda _fam: True)
    monkeypatch.setattr(diffusion, "assert_pipeline_class_available", lambda *_a, **_k: None)
    monkeypatch.setattr(video, "_assert_diffusers_has", lambda _fam: None)
    monkeypatch.setattr(
        video,
        "resolve_diffusion_device_target",
        lambda **_k: types.SimpleNamespace(device = "cuda"),
    )
    monkeypatch.setattr(torch_free, "_torch_spec", lambda: object() if torch_installed else None)
    if not torch_installed:
        monkeypatch.setitem(sys.modules, "torch", None)
    backends = {"image": DiffusionBackend(), "video": VideoBackend()}
    refused = {}
    for row in _rows():
        file = (
            "minimax_h3_fl2va-Q4_K_M.gguf" if row["family"] == "minimax-h3" else "model-Q4_K_M.gguf"
        )
        gguf = {"gguf_filename": file} if row["id"].endswith("-GGUF") else {}
        kind = "gguf" if gguf else "pipeline"
        try:
            fam = backends[row["kind"]].validate_load_request(row["id"], model_kind = kind, **gguf)
            assert fam.name == row["family"]
        except Exception as exc:  # noqa: BLE001 - every wrong row in one run
            refused[row["id"]] = str(exc)
    assert refused == {}
    if not torch_installed:
        assert "QuantStack/FLUX.1-Krea-dev-GGUF" in {row["id"] for row in _rows()}
        return
    ids = {row["family"]: row["id"] for row in _rows() if row["kind"] == "image"}
    assert ids["moss-image"] == "OpenMOSS-Team/MOSS-Image-SFT"
    assert ids["qwen-image-layered"] == "unsloth/Qwen-Image-Layered-GGUF"
