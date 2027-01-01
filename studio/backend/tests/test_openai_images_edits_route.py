# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""POST /v1/images/edits through the real route and the real engines' request checks."""

from __future__ import annotations

import base64
import io
import json

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import EpsImagePlugin, Image
from starlette.datastructures import FormData

from auth.authentication import get_current_subject
from core.inference import (
    diffusion_engine_router,
    image_gallery,
    image_snapback,
    media_keepwarm,
    openai_image_edits,
)
from core.inference.diffusion import decode_b64_image
from hub.services.models import account_access
from routes import inference as routes
from utils.api_errors import install_api_error_handlers

from .test_diffusion_backend import fake_runtime  # noqa: F401
from .test_edit_without_a_size import (
    IDEOGRAM,
    LANDSCAPE,
    NATIVE,
    PORTRAIT,
    PYTORCH,
    _matched,
    _native,
    _pytorch,
)

KLEIN = PYTORCH["flux.2-klein"]
KONTEXT = "black-forest-labs/FLUX.1-Kontext-dev"
Z_IMAGE = "Tongyi-MAI/Z-Image-Turbo"


def _png(
    size = PORTRAIT,
    mode = "RGB",
    color = (90, 120, 40),
) -> bytes:
    out = io.BytesIO()
    Image.new(mode, size, color).save(out, format = "PNG")
    return out.getvalue()


def _mask(size = PORTRAIT) -> bytes:
    """The upper half is transparent: this API's way to say "change this"."""
    image = Image.new("RGBA", size, (0, 0, 0, 255))
    image.paste((0, 0, 0, 0), (0, 0, size[0], size[1] // 2))
    out = io.BytesIO()
    image.save(out, format = "PNG")
    return out.getvalue()


def _files(
    *photos,
    field = "image",
    mask = None,
):
    files = [(field, (f"{i}.png", photo, "image/png")) for i, photo in enumerate(photos)]
    return files + ([("mask", ("mask.png", mask, "image/png"))] if mask else [])


@pytest.fixture
def serve(monkeypatch, tmp_path):
    folder = tmp_path / "gallery"
    folder.mkdir()
    monkeypatch.setattr(image_gallery, "gallery_dir", lambda *_a, **_k: folder)
    app = FastAPI()
    install_api_error_handlers(app)
    app.include_router(routes.router, prefix = "/v1")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    client = TestClient(app, raise_server_exceptions = False)

    def use(backend):
        client.calls = calls = []
        real = backend.generate

        def generate(**kwargs):
            calls.append(kwargs)
            return real(**kwargs)

        backend.generate = generate
        monkeypatch.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: backend)
        return client

    return use


def _edit(client, files, **data):
    return client.post("/v1/images/edits", data = {"prompt": "make it snow", **data}, files = files)


def _size(response):
    assert response.status_code == 200, response.text
    (item,) = response.json()["data"]
    return Image.open(io.BytesIO(base64.b64decode(item["b64_json"]))).size


def _refusal(response, param):
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["param"] == param, error
    return error["message"]


def test_the_form_open_webui_sends(serve, fake_runtime, tmp_path):
    client = serve(_pytorch(tmp_path, KLEIN))
    form = {"model": "flux2-klein", "n": "1", "response_format": "b64_json"}
    assert _size(_edit(client, _files(_png()), **form)) == _matched(KLEIN)
    two = _files(_png(LANDSCAPE), _png((400, 400)), field = "image[]")
    assert _size(_edit(client, two, size = "auto", **form)) == _matched(KLEIN, LANDSCAPE)
    assert _size(_edit(client, two, size = "768x512", **form)) == (768, 512)
    single, pair = client.calls[0], client.calls[1]
    assert (single["workflow"], single["reference_images"]) == ("reference", None)
    assert base64.b64decode(single["init_image"]) == _png()
    assert [base64.b64decode(p) for p in pair["reference_images"]] == [_png((400, 400))]


@pytest.mark.parametrize("repo", [KONTEXT, "Qwen/Qwen-Image-Edit-2511", PYTORCH["qwen-image-2.1"]])
def test_models_with_the_edit_workflow_use_it(serve, fake_runtime, tmp_path, repo):
    client = serve(_pytorch(tmp_path, repo))
    width, height = _size(_edit(client, _files(_png()), response_format = "b64_json"))
    assert width < height
    assert client.calls[0]["workflow"] == "edit"
    (record,) = image_gallery.list_images()
    assert record["reference_resolution"] == (1024 if "2.1" in repo else None)


def test_an_ideogram_edit_is_finished_as_on_the_images_page(
    serve, fake_runtime, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        image_snapback, "apply", lambda image, _s: Image.new("RGB", image.size, "red")
    )
    client = serve(_pytorch(tmp_path, IDEOGRAM))
    for output_format in ("png", "webp"):
        form = {"response_format": "b64_json", "output_format": output_format}
        response = _edit(client, _files(_png((768, 432))), **form)
        assert _size(response) == (768, 432)
        data = base64.b64decode(response.json()["data"][0]["b64_json"])
        assert Image.open(io.BytesIO(data)).convert("RGB").getpixel((9, 9))[0] > 240
    record = image_gallery.list_images()[-1]
    assert record["edit_match_source"] is True and record["snapback"] is True


def test_the_native_engine_and_json_with_a_data_url(serve, tmp_path):
    client = serve(_native(tmp_path, NATIVE["flux.3-klein"]))
    url = "data:image/png;base64," + base64.b64encode(_png()).decode()
    body = {"prompt": "make it snow", "images": [{"image_url": url}], "response_format": "b64_json"}
    response = client.post("/v1/images/edits", json = body)
    assert _size(response) == _matched(NATIVE["flux.3-klein"])


def test_the_gallery_keeps_the_real_size_and_no_name_from_the_request(
    serve, fake_runtime, tmp_path
):
    client = serve(_pytorch(tmp_path, KLEIN))
    files = [("image", ("../../evil.png", _png(), "image/png"))]
    response = _edit(client, files)
    assert response.status_code == 200 and "file-signed?token=" in response.json()["data"][0]["url"]
    (record,) = image_gallery.list_images()
    assert (record["width"], record["height"]) == _matched(KLEIN)
    assert (record["workflow"], record["reference_image_count"]) == ("reference", None)
    assert not list(tmp_path.parent.rglob("evil*"))
    # Restore on the Images page needs the photos.
    kept = image_gallery.source_image(record["id"], "init")
    assert kept.read_bytes() == _png()
    two = _files(_png(), _png((400, 400)))
    assert _edit(client, two, output_format = "webp").status_code == 200
    pair = image_gallery.list_images()[0]
    assert image_gallery.source_image(pair["id"], "references-0").read_bytes() == _png((400, 400))


def test_a_mask_reaches_each_model_the_way_it_reads_one(serve, tmp_path):
    class _Backend:
        def __init__(self, **status):
            self._status = {"loaded": True, "repo_id": "org/model", "family": "x", **status}

        def status(self):
            return self._status

        def generate(self, **kwargs):
            return {"images": [Image.new("RGB", PORTRAIT)], "seed": 1, "workflow": "edit"}

    files = _files(_png(), mask = _mask())
    client = serve(_Backend(workflows = ["txt2img", "reference", "inpaint"]))
    assert _edit(client, files).status_code == 200
    call = client.calls[0]
    assert call.get("workflow") is None and "localized_edit" not in call
    white = Image.open(io.BytesIO(base64.b64decode(call["mask_image"])))
    assert (white.mode, white.getpixel((5, 5)), white.getpixel((5, 1000))) == ("L", 255, 0)
    two = _files(_png(), _png(), mask = _mask())
    assert _refusal(_edit(client, two), "image") == "org/model takes one photo with a mask."

    unified = {"localized_edit_modes": ["annotate", "paint", "mask"]}
    client = serve(_Backend(workflows = ["txt2img", "reference", "edit"], conditioning = unified))
    assert _edit(client, files).status_code == 200
    call = client.calls[0]
    assert (call["workflow"], call["localized_edit"].mode) == ("edit", "mask")

    client = serve(_Backend(workflows = ["edit"]))
    assert "takes no mask" in _refusal(_edit(client, files), "mask")
    opaque = _files(_png(), mask = _png(mode = "RGBA", color = (0, 0, 0, 255)))
    assert "no transparent part" in _refusal(_edit(client, opaque), "mask")
    assert client.calls == []


def test_a_mask_on_the_native_engine_keeps_the_size_of_the_photo(serve, tmp_path):
    client = serve(_native(tmp_path, NATIVE["flux.3-klein"], server = True))
    response = _edit(client, _files(_png(), mask = _mask()), response_format = "b64_json")
    assert _size(response) == PORTRAIT
    (record,) = image_gallery.list_images()
    assert image_gallery.source_image(record["id"], "mask") is not None
    assert record["strength"] == client.calls[0]["strength"] == 0.8


def test_what_cannot_be_done_is_said_before_the_model_runs(serve, fake_runtime, tmp_path):
    client = serve(_pytorch(tmp_path, KLEIN))
    photo = _files(_png())
    assert _refusal(_edit(client, None), "image") == "Send at least one photo as image."
    assert "not a picture" in _refusal(_edit(client, _files(b"%PDF-1.7")), "image")
    assert "too large" in _refusal(_edit(client, _files(_png((4100, 8)))), "image")
    assert "at most 16" in _edit(client, _files(*[_png((64, 64))] * 18)).json()["error"]["message"]
    for param, value in (
        ("background", "transparent"),
        ("output_format", "gif"),
        ("size", "100x100"),
        ("n", "11"),
    ):
        _refusal(_edit(client, photo, **{param: value}), param)
    twice = _refusal(_edit(client, photo, reference_images = "AAAA"), "reference_images")
    assert twice == "Send every photo as image, and the mask as mask."
    for image in ({"file_id": "file-1"}, {"image_url": "https://example.com/a.png"}):
        body = {"prompt": "p", "images": [image]}
        assert "as a file or a data URL" in _refusal(
            client.post("/v1/images/edits", json = body), "image"
        )
    assert client.calls == []
    # Accepted without effect: apps send these by themselves.
    common = dict(quality = "high", moderation = "low", input_fidelity = "high", background = "auto")
    assert _edit(client, photo, user = "u", **common).status_code == 200
    # A form's empty field is an omitted one.
    empty = dict(n = "", size = "", seed = "", steps = "", loras = "", mask = "", init_image = "")
    assert _edit(client, photo, **empty).status_code == 200


def test_openais_streaming_example(serve, fake_runtime, tmp_path):
    client = serve(_pytorch(tmp_path, KLEIN))
    form = {"model": "gpt-image-2", "stream": "true", "partial_images": "2"}
    reply = _edit(client, _files(_png()), **form)
    assert reply.status_code == 200, reply.text
    assert reply.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(x[6:]) for x in reply.text.splitlines() if x.startswith("data: ")]
    assert [e["type"] for e in events] == ["image_edit.partial_image", "image_edit.completed"]
    width, height = _matched(KLEIN)
    for event in events:
        image = Image.open(io.BytesIO(base64.b64decode(event["b64_json"])))
        assert (image.size, event["size"]) == ((width, height), f"{width}x{height}")
    as_url = _edit(client, _files(_png()), stream = "true", response_format = "url")
    assert "always b64_json" in _refusal(as_url, "response_format")
    # Without stream a GPT Image name is answered with the bytes, other names with a link.
    assert _size(_edit(client, _files(_png()), model = "gpt-image-2")) == (width, height)
    assert "url" in _edit(client, _files(_png()), model = "flux2-klein").json()["data"][0]


def test_large_uploads_leave_no_open_file(serve, fake_runtime, tmp_path, monkeypatch):
    closed = []
    real = FormData.close

    async def _close(form):
        closed.append(form)
        await real(form)

    monkeypatch.setattr(FormData, "close", _close)
    client = serve(_pytorch(tmp_path, KLEIN))
    assert _edit(client, _files(_png())).status_code == 200
    assert _edit(client, _files(b"%PDF-1.7")).status_code == 400
    assert len(closed) == 2


def test_the_openai_client(serve, fake_runtime, tmp_path):
    openai = pytest.importorskip("openai")
    http = serve(_pytorch(tmp_path, KLEIN))
    client = openai.OpenAI(
        api_key = "k", base_url = "http://testserver/v1", http_client = http, max_retries = 0
    )
    common = dict(model = "gpt-image-1.5", prompt = "make it snow")
    one = client.images.edit(image = ("a.png", _png()), **common)
    assert Image.open(io.BytesIO(base64.b64decode(one.data[0].b64_json))).size == _matched(KLEIN)
    client.images.edit(image = [("a.png", _png()), ("b.png", _png((400, 400)))], n = 2, **common)
    assert (len(http.calls[1]["reference_images"]), http.calls[1]["batch_size"]) == (1, 2)
    events = list(client.images.edit(image = ("a.png", _png()), stream = True, **common))
    assert [event.type for event in events] == ["image_edit.completed"]
    with pytest.raises(openai.BadRequestError) as refused:
        client.images.edit(image = ("a.png", b"nothing"), **common)
    assert refused.value.param == "image"


def test_a_photo_over_the_byte_limit_is_refused(serve, fake_runtime, tmp_path, monkeypatch):
    client = serve(_pytorch(tmp_path, KLEIN))
    monkeypatch.setattr(openai_image_edits, "MAX_PHOTO_BYTES", 100)
    assert "too large" in _refusal(_edit(client, _files(_png())), "image")
    body = {"prompt": "p", "image": "A" * 200}
    assert "too large" in _refusal(client.post("/v1/images/edits", json = body), "image")


def test_an_eps_photo_never_starts_ghostscript(serve, fake_runtime, tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(EpsImagePlugin, "gs_binary", "gs")
    monkeypatch.setattr("subprocess.check_call", lambda cmd, *a, **k: started.append(cmd))
    eps = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 64 64\n{ } loop\n%%EOF\n"
    client = serve(_pytorch(tmp_path, KLEIN))
    assert "EPS" in _refusal(_edit(client, _files(eps)), "image")
    assert "EPS" in _refusal(_edit(client, _files(_png(), mask = eps)), "mask")
    with pytest.raises(ValueError, match = "EPS"):
        decode_b64_image(base64.b64encode(eps).decode())
    assert started == [] and client.calls == []


def test_the_engines_own_refusal_reaches_the_caller(serve, fake_runtime, tmp_path):
    client = serve(_pytorch(tmp_path, KLEIN))
    message = _refusal(_edit(client, _files(*[_png((64, 64))] * 5)), None)
    assert "4" in message and "failed" not in message
    client = serve(_pytorch(tmp_path, Z_IMAGE))
    assert "cannot edit photos" in _refusal(_edit(client, _files(_png())), "model")


@pytest.mark.parametrize("empty", [None, "", [], [""], [None], {"image_url": ""}])
def test_generations_takes_an_empty_photo_field_as_none(serve, fake_runtime, tmp_path, empty):
    client = serve(_pytorch(tmp_path, KLEIN))
    body = {"prompt": "p", "size": "512x512", "image": empty, "images": empty, "mask": empty}
    assert client.post("/v1/images/generations", json = body).status_code == 200


@pytest.mark.parametrize("field", ["image", "images", "init_image", "reference_images", "mask"])
def test_generations_names_the_edits_address_for_a_photo(serve, fake_runtime, tmp_path, field):
    client = serve(_pytorch(tmp_path, KLEIN))
    body = {"prompt": "make it snow", field: ["data:image/png;base64,AAAA"]}
    message = _refusal(client.post("/v1/images/generations", json = body), "image")
    assert message == openai_image_edits.SEND_TO_EDITS_MSG
    assert client.calls == []


def test_the_same_rights_as_generations(serve, fake_runtime, tmp_path, monkeypatch):
    client = serve(_pytorch(tmp_path, KLEIN))
    seen = []

    def _refuse(status, kind):
        seen.append(kind)
        raise HTTPException(status_code = 403, detail = "Not your model.")

    monkeypatch.setattr(account_access, "managed_account", lambda: True)
    monkeypatch.setattr(account_access, "require_media_generation_access", _refuse)
    assert _edit(client, _files(_png())).status_code == 403
    generations = client.post("/v1/images/generations", json = {"prompt": "p"})
    assert generations.status_code == 403 and seen == ["diffusion", "diffusion"]
    assert client.calls == []
    paths = ("/v1/images/edits", "/v1/images/generations")
    assert len({media_keepwarm.owner_for_path(path) for path in paths}) == 1
