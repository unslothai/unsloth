# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An edit sent without a size keeps the shape of its first photo, through the route and the MCP tool."""

from __future__ import annotations

import base64
import dataclasses
import io
import types

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import diffusion_engine_router, image_gallery, sd_cpp_backend
from core.inference.diffusion_families import detect_family
from routes import inference as routes

from .test_diffusion_backend import _FakePipe, _loaded_backend, fake_runtime  # noqa: F401
from .test_sd_cpp_backend import _FakeEngine, _RedrawServer

PORTRAIT, LANDSCAPE = (576, 1024), (1200, 800)
PYTORCH = {
    "flux.2-klein": "black-forest-labs/FLUX.2-klein-4B",
    "flux.3-klein": "black-forest-labs/FLUX.3-klein-4B",
    "qwen-image-2.1": "Qwen/Qwen-Image-2.1",
    "minimax-h3-image": "MiniMaxAI/MiniMax-H3-Image",
}
IDEOGRAM = "ideogram-ai/ideogram-4.6"
NATIVE = {
    "flux.3-klein": "unsloth/FLUX.3-klein-4B-GGUF",
    "qwen-image-2.1": "unsloth/Qwen-Image-2.1-GGUF",
    "minimax-h3-image": "unsloth/MiniMax-H3-Image-GGUF",
}


def _photo(size) -> str:
    out = io.BytesIO()
    Image.new("RGB", size, (90, 120, 40)).save(out, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


class _Pipe(_FakePipe):
    def __call__(
        self,
        *,
        prompt = None,
        image = None,
        reference_images = None,
        width = None,
        height = None,
        num_inference_steps = 4,
        guidance_scale = 1.0,
        num_images_per_prompt = 1,
        generator = None,
        callback_on_step_end = None,
        snapback = False,
        output_resolution = 1024,
        max_area = None,
        _auto_resize = True,
    ):
        self.last_kwargs = {"width": width, "height": height}
        size = (width, height) if width and height else reference_images[0][0].size
        return types.SimpleNamespace(
            images = [Image.new("RGB", size) for _ in range(num_images_per_prompt)]
        )


def _pytorch(tmp_path, repo):
    backend = _loaded_backend(tmp_path)
    backend._state = dataclasses.replace(backend._state, family = detect_family(repo), pipe = _Pipe())
    return backend


def _native(
    tmp_path,
    repo,
    server = False,
):
    fam = detect_family(repo)
    binary = tmp_path / "sd-cli"
    markers = (fam.sd_cpp_edit_marker, fam.sd_cpp_arch_marker, "sd")
    binary.write_bytes("\0".join(m for m in markers if m).encode())
    engine = _FakeEngine()
    engine.binary = str(binary)

    def _write(_files, params, output_path, **_kw):
        engine.refs = len(params.ref_images)
        Image.new("RGB", (params.width, params.height)).save(output_path)

    engine.generate = _write
    backend = sd_cpp_backend.SdCppDiffusionBackend(engine = engine)
    running = _RedrawServer(str(binary)) if server else None
    if running is not None:
        running.backend = backend
    backend._state = sd_cpp_backend._SdState(
        repo_id = repo,
        base_repo = fam.base_repo,
        family = fam,
        device = "cpu",
        files = sd_cpp_backend.SdCppModelFiles(
            diffusion_model = "/m/model.gguf",
            vae = "/m/vae.safetensors",
            llm = "/m/llm.gguf",
            llm_vision = "/m/mmproj.gguf",
        ),
        sampling_method = fam.sd_cpp_sampling_method,
        flow_shift = fam.sd_cpp_flow_shift,
        mode = "server" if server else "oneshot",
        server = running,
    )
    return backend


@pytest.fixture
def studio(monkeypatch, tmp_path):
    monkeypatch.setattr(image_gallery, "gallery_dir", lambda *_a, **_k: tmp_path / "gallery")
    (tmp_path / "gallery").mkdir()
    monkeypatch.setattr(routes, "_release_mask_segmenter_for_render", lambda: None)
    app = FastAPI()
    app.include_router(routes.studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: True

    def use(backend):
        monkeypatch.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: backend)
        return app

    return use


def _answer(app, **body):
    response = TestClient(app).post(
        "/api/inference/images/generate",
        json = {"prompt": "make it snow", "enhance_prompt": False, **body},
    )
    if response.status_code != 200:
        return response.status_code, response.json()["detail"]
    image = response.json()["images"][0]
    return (image["width"], image["height"]), image["workflow"]


def _matched(repo, shape = PORTRAIT):
    small = {"flux.3-klein": (384, 688, 624, 416), "qwen-image-2.1": (384, 672, 640, 416)}
    if sides := small.get(detect_family(repo).name):
        return sides[:2] if shape is PORTRAIT else sides[2:]
    if detect_family(repo).dimension_multiple == 32:
        return {PORTRAIT: (768, 1376), LANDSCAPE: (1248, 832)}[shape]
    return {PORTRAIT: (768, 1360), LANDSCAPE: (1248, 832)}[shape]


@pytest.mark.parametrize("named", [{}, {"workflow": "reference"}], ids = ["no workflow", "reference"])
@pytest.mark.parametrize("repo", PYTORCH.values(), ids = PYTORCH)
def test_pytorch_edit_without_a_size_keeps_the_first_photos_shape(
    studio, fake_runtime, tmp_path, repo, named
):
    second = {"reference_images": [_photo((400, 400))]}
    for shape in (PORTRAIT, LANDSCAPE):
        app = studio(_pytorch(tmp_path, repo))
        expected = _matched(repo, shape)
        assert (expected[0] < expected[1]) == (shape is PORTRAIT)
        assert _answer(app, init_image = _photo(shape), **named) == (expected, "reference")
        assert _answer(app, init_image = _photo(shape), **second, **named) == (expected, "reference")


def test_a_reference_may_have_any_size(studio, fake_runtime, tmp_path):
    app = studio(_pytorch(tmp_path, PYTORCH["flux.2-klein"]))
    assert _answer(app, init_image = _photo((1000, 750))) == ((1184, 880), "reference")


@pytest.mark.parametrize("workflow", [None, "outpaint"])
@pytest.mark.parametrize("size", [(1000, 750), (270, 260)])
@pytest.mark.parametrize("engine", ["diffusers", "sd_cpp"])
def test_the_saved_recipe_of_a_masked_picture_can_be_sent_back(
    studio, fake_runtime, tmp_path, monkeypatch, engine, size, workflow
):
    import diffusers

    from .test_diffusion_inpaint_mask import _PilInpaintPipeline
    from .test_sd_cpp_backend import _redraw_backend

    monkeypatch.setattr(diffusers, "ZImageInpaintPipeline", _PilInpaintPipeline, raising = False)
    native = engine == "sd_cpp"
    client = TestClient(studio(_redraw_backend()[0] if native else _loaded_backend(tmp_path)))
    url = "/api/inference/images/"
    mask = Image.new("L", size, 0)
    mask.paste(255, (40, 40, 120, 100))
    out = io.BytesIO()
    mask.save(out, format = "PNG")
    body = {"init_image": _photo(size), "mask_image": base64.b64encode(out.getvalue()).decode()}
    body.update(prompt = "a kite", steps = 4, guidance = 0.0, seed = 3, workflow = workflow)
    first = client.post(url + "generate", json = body)
    assert first.status_code == 200, first.text
    saved = first.json()["images"][0]
    assert (saved["width"], saved["height"]) == size
    recipe = {k: saved[k] for k in ("prompt", "width", "height", "steps", "guidance", "seed")}
    again = client.post(url + "generate", json = {**body, **recipe})
    assert again.status_code == 200, again.text
    again = again.json()["images"][0]
    assert (again["width"], again["height"]) == size
    pixels = [
        Image.open(io.BytesIO(client.get(url + f"gallery/{i['id']}/file").content)).tobytes()
        for i in (saved, again)
    ]
    assert pixels[0] == pixels[1]
    # Where the size counts it is still checked.
    for other in ({}, {"init_image": body["init_image"]}, {"mask_image": body["mask_image"]}):
        sent = {"prompt": "a kite", "width": 1000, "height": 750, **other}
        assert client.post(url + "generate", json = sent).status_code == 422


def test_an_upscale_ignores_the_size_it_is_sent():
    from models.inference import DiffusionGenerateRequest

    sent = {"prompt": "p", "init_image": "x", "width": 1000, "height": 750}
    asked = DiffusionGenerateRequest(**sent, upscale = 2)
    assert (asked.width, asked.height) == (992, 752)
    for other in ({"upscale": 1}, {"upscale": 2, "provider_id": "cloud"}):
        with pytest.raises(ValueError, match = "multiple of 16"):
            DiffusionGenerateRequest(**sent, **other)


@pytest.mark.parametrize("workflow", ["reference", "edit"])
@pytest.mark.parametrize("device, expected", [("cpu", (384, 688)), ("vulkan", (768, 1360))])
def test_a_klein_edit_starts_small_only_on_the_processor(
    studio, tmp_path, device, expected, workflow
):
    backend = _native(tmp_path, NATIVE["flux.3-klein"])
    backend._state = dataclasses.replace(backend._state, device = device)
    app = studio(backend)
    assert _answer(app, init_image = _photo(PORTRAIT), workflow = workflow) == (expected, workflow)


@pytest.mark.parametrize("family", ["flux.3-klein", "qwen-image-2.1"])
def test_a_pytorch_edit_starts_small_unless_a_detail_is_named(
    studio, fake_runtime, tmp_path, family
):
    app = studio(_pytorch(tmp_path, PYTORCH[family]))
    body = {"init_image": _photo(PORTRAIT), "workflow": "edit"}
    assert _answer(app, **body) == (_matched(PYTORCH[family]), "edit")
    if family == "qwen-image-2.1":
        assert _answer(app, reference_resolution = 1024, **body)[0] == (768, 1376)


@pytest.mark.parametrize(
    "family, on_card",
    [("flux.3-klein", None), ("qwen-image-2.1", 2048), ("minimax-h3-image", None)],
)
def test_the_status_names_the_small_edit_size_on_the_processor(tmp_path, family, on_card):
    backend = _native(tmp_path, NATIVE[family])
    small = None if family == "minimax-h3-image" else 512
    assert backend.status()["conditioning"]["edit_output_resolution"] == small
    backend._state = dataclasses.replace(backend._state, device = "vulkan")
    assert backend.status()["conditioning"]["edit_output_resolution"] == on_card


def test_the_switch_keeps_the_usual_edit_size(monkeypatch, studio, tmp_path):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CPU_START_SIZE", "0")
    app = studio(_native(tmp_path, NATIVE["flux.3-klein"]))
    assert _answer(app, init_image = _photo(PORTRAIT), workflow = "reference")[0] == (768, 1360)


def test_an_edit_asked_for_in_chat_starts_small_too():
    from core.inference.generate_image_tool import _shape_of

    def shape(family, device):
        return tuple(_shape_of(_photo((1024, 1024)), {"family": family, "device": device}).values())

    assert shape("flux.3-klein", "cpu") == (512, 512)
    assert shape("flux.3-klein", "cuda") == shape("flux.2-klein", "cpu") == (1024, 1024)


def test_ideogram_edit_without_a_size_returns_the_photos_own_size(studio, fake_runtime, tmp_path):
    app = studio(_pytorch(tmp_path, IDEOGRAM))
    assert _answer(app, init_image = _photo(PORTRAIT), workflow = "reference")[0] == PORTRAIT
    assert _answer(app, init_image = _photo(PORTRAIT))[0] == PORTRAIT


def test_ideogram_gallery_distinguishes_matching_from_custom(studio, fake_runtime, tmp_path):
    # The final sizes agree but only the first request denoises at 768 x 416.
    app = studio(_pytorch(tmp_path, IDEOGRAM))
    client = TestClient(app)
    root = "/api/inference/images"
    for size, matched in (({}, True), ({"width": 768, "height": 432}, None)):
        response = client.post(
            f"{root}/generate",
            json = {
                "prompt": "make it snow",
                "init_image": _photo((768, 432)),
                "workflow": "edit",
                **size,
            },
        )
        assert response.status_code == 200
        image = response.json()["images"][0]
        assert (image["width"], image["height"]) == (768, 432)
        records = client.get(f"{root}/gallery").json()["images"]
        saved = next(row for row in records if row["id"] == image["id"])
        assert saved.get("edit_match_source") is matched


def test_a_reference_never_grows_to_the_larger_edit_size(studio, fake_runtime, tmp_path):
    h3, large = PYTORCH["minimax-h3-image"], (3000, 4000)
    for backend in (_pytorch(tmp_path, h3), _native(tmp_path, NATIVE["minimax-h3-image"])):
        app = studio(backend)
        assert _answer(app, init_image = _photo(PORTRAIT))[0] == (768, 1376)
        assert _answer(app, init_image = _photo(PORTRAIT), workflow = "edit")[0] == (1536, 2720)
    app = studio(_pytorch(tmp_path, IDEOGRAM))
    for named in ({}, {"workflow": "reference"}):
        assert _answer(app, init_image = _photo(large), **named)[0] == (880, 1184)
    width, height = _answer(app, init_image = _photo(large), workflow = "edit")[0]
    assert width * height > 2 * 1024 * 1024


@pytest.mark.parametrize("server", [False, True], ids = ["cli", "server"])
@pytest.mark.parametrize("repo", NATIVE.values(), ids = NATIVE)
def test_native_edit_without_workflow_or_size_runs_and_keeps_the_shape(
    studio, tmp_path, repo, server
):
    app = studio(_native(tmp_path, repo, server))
    body = {"init_image": _photo(PORTRAIT), "reference_images": [_photo((400, 400))]}
    assert _answer(app, **body) == (_matched(repo), "reference")
    assert _answer(app, workflow = "reference", **body) == (_matched(repo), "reference")
    assert _answer(app, width = 512, height = 768, **body) == ((512, 768), "reference")


def test_native_photo_alone_is_still_redrawn_where_the_engine_can(studio, tmp_path):
    app = studio(_native(tmp_path, NATIVE["flux.3-klein"], server = True))
    assert _answer(app, init_image = _photo(PORTRAIT)) == (PORTRAIT, "img2img")
    assert _answer(app, init_image = _photo(PORTRAIT), strength = 0.5) == (PORTRAIT, "img2img")


def test_native_photo_alone_is_a_reference_where_the_engine_cannot_redraw(studio, tmp_path):
    repo = NATIVE["qwen-image-2.1"]
    app = studio(_native(tmp_path, repo))
    assert _answer(app, init_image = _photo(PORTRAIT)) == (_matched(repo), "reference")


def test_a_given_size_and_a_picture_from_text_stay_as_they_were(
    monkeypatch, studio, fake_runtime, tmp_path
):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CPU_START_SIZE", "0")
    app = studio(_pytorch(tmp_path, PYTORCH["flux.2-klein"]))
    assert _answer(app) == ((1024, 1024), "txt2img")
    for named in ({}, {"workflow": "reference"}):
        sized = _answer(app, init_image = _photo(PORTRAIT), width = 512, height = 768, **named)
        assert sized == ((512, 768), "reference")


def test_only_a_photo_the_model_reads_counts_as_a_reference():
    def reads(
        workflows,
        native = False,
        **fields,
    ):
        body = routes.DiffusionGenerateRequest(prompt = "p", **{"init_image": "x", **fields})
        return routes._photo_is_a_reference(body, workflows, native)

    klein = ["txt2img", "reference", "inpaint", "outpaint"]
    assert reads(klein)
    assert not reads(klein, init_image = None)
    assert not reads(klein, mask_image = "m")
    assert not reads(klein, upscale = 2.0)
    assert not reads(["txt2img", "img2img", "upscale", "inpaint"])
    assert reads(["edit"])
    both = [*klein, "img2img", "upscale"]
    assert reads(both) and not reads(both, strength = 0.6)
    assert not reads(both, native = True)
    assert reads(both, native = True, reference_images = ["y"])
    assert reads(both, strength = 0.6, reference_images = ["y"])


def test_the_mcp_tool_keeps_the_shape_and_names_the_size(monkeypatch, studio, tmp_path):
    pytest.importorskip("fastmcp")
    from .mcp_harness import run_tool

    repo = NATIVE["qwen-image-2.1"]
    app = studio(_native(tmp_path, repo))
    result, _ = run_tool(
        monkeypatch,
        app,
        "generate_image",
        {
            "prompt": "put the mug on the table",
            "init_image": {"data_url": _photo(PORTRAIT)},
            "reference_images": [{"data_url": _photo((400, 400))}],
            "return_media": "link",
        },
    )
    assert result["isError"] is False, result
    image = result["structuredContent"]["images"][0]
    assert (image["width"], image["height"]) == _matched(repo)
