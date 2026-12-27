# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Phone photos keep their rotation in an EXIF tag; training must read them as inference does."""

import io
import sys

import pytest

Image = pytest.importorskip("PIL.Image")
from PIL import ImageOps  # noqa: E402

from utils import upright  # noqa: E402
from utils.datasets import format_conversion as fc  # noqa: E402

_SIZE = (40, 24)


def _photo(
    orientation = 6,
    fmt = "PNG",
    exif = None,
):
    image = Image.new("RGB", _SIZE, "white")
    image.paste((255, 0, 0), (0, 0, 10, 6))
    tag = Image.Exif()
    tag[0x0112] = orientation
    out = io.BytesIO()
    image.save(out, fmt, exif = tag if exif is None else exif)
    return out.getvalue()


def _expected(data):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def _same(image, data):
    want = _expected(data)
    return image.size == want.size and image.tobytes() == want.tobytes()


@pytest.fixture(params = ["helper", "older unsloth_zoo"])
def _reader(request, monkeypatch):
    upright._helper.cache_clear()
    if request.param == "older unsloth_zoo":
        monkeypatch.setattr(upright.importlib.util, "find_spec", lambda name: None)
    elif upright._helper() is upright._with_pillow:
        pytest.skip("the installed unsloth_zoo has no image_orientation.py")
    yield request.param
    upright._helper.cache_clear()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "TIFF"])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_every_orientation(_reader, fmt, orientation):
    data = _photo(orientation, fmt)
    image = upright.open_upright(io.BytesIO(data))
    assert _same(image.convert("RGB"), data)
    # A second reader must not turn it again.
    assert ImageOps.exif_transpose(image).size == image.size


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_a_damaged_tag_leaves_the_photo_as_stored(_reader, fmt):
    data = _photo(fmt = fmt, exif = b"Exif\x00\x00garbage!!")
    assert upright.open_upright(io.BytesIO(data)).convert("RGB").size == _SIZE


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "TIFF", "MPO"])
@pytest.mark.parametrize("orientation", [1, 6])
def test_a_read_photo_can_be_deleted(_reader, fmt, orientation, tmp_path):
    path = tmp_path / "photo"
    path.write_bytes(_photo(orientation, fmt))
    picture = upright.open_upright(path).convert("RGB")
    path.unlink()  # Windows refuses while the file is open
    assert picture.size == (_SIZE if orientation == 1 else _SIZE[::-1])


def _pictures(rows):
    return [
        part["image"]
        for row in rows
        for m in row["messages"]
        for part in m["content"]
        if part["type"] == "image"
    ]


@pytest.mark.parametrize("source", ["path", "url"])
def test_text_and_image_columns(_reader, source, tmp_path, monkeypatch):
    data = _photo()
    (tmp_path / "a.png").write_bytes(data)
    monkeypatch.setattr(fc, "_own_image_path", lambda path, account: path)
    monkeypatch.setattr(fc, "fetch_untrusted_image_bytes", lambda url: data)
    monkeypatch.setattr(fc, "fetch_opted_in_image_bytes", lambda url: data)
    cell = str(tmp_path / "a.png") if source == "path" else "https://images.example/a.png"
    datasets = pytest.importorskip("datasets")
    rows = datasets.Dataset.from_dict({"image": [cell] * 2, "text": ["x", "y"]})
    pictures = _pictures(fc.convert_to_vlm_format(rows, instruction = "Read."))
    assert len(pictures) == 2 and all(_same(picture, data) for picture in pictures)


@pytest.mark.parametrize("source", ["path", "bytes", "struct path"])
def test_sharegpt_pictures(_reader, source, tmp_path, monkeypatch):
    data = _photo()
    (tmp_path / "a.png").write_bytes(data)
    monkeypatch.setattr(fc, "_own_image_path", lambda path, account: path)
    path = str(tmp_path / "a.png")
    cell = {
        "path": path,
        "bytes": {"bytes": data, "path": None},
        "struct path": {"bytes": None, "path": path},
    }
    row = {
        "image": cell[source],
        "conversations": [
            {"from": "human", "value": "<image>\nRead."},
            {"from": "gpt", "value": "ok"},
        ],
    }
    pictures = _pictures(fc.convert_sharegpt_with_images_to_vlm_format([row], image_column = "image"))
    assert len(pictures) == 1 and _same(pictures[0], data)


@pytest.mark.parametrize("preview", ["training page", "recipe"])
def test_the_dataset_preview_shows_what_is_trained(_reader, preview, monkeypatch):
    from core.data_recipe.jsonable import to_preview_jsonable
    from hub.services.datasets import formatting

    show = (
        formatting._serialize_preview_value if preview == "training page" else to_preview_jsonable
    )
    shown = show({"bytes": _photo(), "path": None})
    assert (shown["width"], shown["height"]) == _SIZE[::-1]
    if preview == "training page":
        turned = []
        monkeypatch.setattr(formatting, "turn_upright", turned.append)
        monkeypatch.setattr(formatting, "_IMAGE_PREVIEW_MAX_PIXELS", 10)
        assert "omitted" in show(_photo()) and not turned  # too large: never decoded


def test_a_picture_opened_in_python_stays_as_it_is(_reader):
    from utils.datasets.data_collators import DeepSeekOCRDataCollator

    data = _photo()
    opened = Image.open(io.BytesIO(data))
    to_rgb = DeepSeekOCRDataCollator._to_rgb
    assert to_rgb(None, opened).size == _SIZE
    assert _same(to_rgb(None, {"bytes": data}), data)


def test_the_helper_is_read_without_pytorch():
    import subprocess
    from pathlib import Path

    code = (
        "import sys\n"
        "from utils import upright\n"
        "upright._helper()\n"
        "assert 'torch' not in sys.modules and 'unsloth_zoo' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd = Path(upright.__file__).parents[1], check = True)


def test_a_damaged_tag_does_not_stop_an_image_model_run(_reader, tmp_path):
    pytest.importorskip("torch")
    from core.training.diffusion_lora_trainer import _open_resized

    path = tmp_path / "a.png"
    path.write_bytes(_photo(exif = b"Exif\x00\x00garbage!!"))
    assert _open_resized(str(path), 64)[1] == _SIZE
    path.write_bytes(_photo())
    assert _open_resized(str(path), 64)[1] == _SIZE[::-1]
