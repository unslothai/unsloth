# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io

import pytest

Image = pytest.importorskip("PIL.Image")

from utils.datasets import format_conversion as fc, training_pictures  # noqa: E402


def _icon():
    icon = Image.new("RGBA", (40, 24), (0, 0, 0, 0))
    icon.paste((0, 0, 0, 255), (0, 0, 20, 24))
    return icon


def _png(image, **options):
    out = io.BytesIO()
    image.save(out, "PNG", **options)
    return out.getvalue()


def _clear_palette():
    image = Image.new("P", (40, 24), 0)
    image.putpalette([0] * 768)
    image.paste(1, (0, 0, 20, 24))
    return _png(image, transparency = 0)


ICONS = {
    "RGBA": lambda: _png(_icon()),
    "gray": lambda: _png(_icon().convert("LA")),
    "palette": _clear_palette,
}


def _is_the_icon(picture):
    want = Image.new("RGB", (40, 24), "white")
    want.paste((0, 0, 0), (0, 0, 20, 24))
    rgba = picture.convert("RGBA")
    return (
        Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB").tobytes()
        == want.tobytes()
    )


def _pictures(rows):
    return [
        part["image"]
        for row in rows
        for m in row["messages"]
        for part in m["content"]
        if part["type"] == "image"
    ]


@pytest.fixture(params = ICONS)
def png(request, tmp_path, monkeypatch):
    data = ICONS[request.param]()
    (tmp_path / "a.png").write_bytes(data)
    monkeypatch.setattr(fc, "_own_image_path", lambda path, account: path)
    monkeypatch.setattr(fc, "fetch_untrusted_image_bytes", lambda url: data)
    monkeypatch.setattr(fc, "fetch_opted_in_image_bytes", lambda url: data)
    return data


@pytest.mark.parametrize("source", ["path", "url"])
def test_text_and_image_columns(png, source, tmp_path):
    cell = str(tmp_path / "a.png") if source == "path" else "https://images.example/a.png"
    datasets = pytest.importorskip("datasets")
    rows = datasets.Dataset.from_dict({"image": [cell] * 2, "text": ["x", "y"]})
    pictures = _pictures(fc.convert_to_vlm_format(rows, instruction = "Read."))
    assert len(pictures) == 2 and all(map(_is_the_icon, pictures))


@pytest.mark.parametrize("source", ["path", "bytes", "struct path"])
def test_sharegpt_pictures(png, source, tmp_path):
    path = str(tmp_path / "a.png")
    cell = {
        "path": path,
        "bytes": {"bytes": png, "path": None},
        "struct path": {"bytes": None, "path": path},
    }
    row = {
        "image": cell[source],
        "conversations": [
            {"from": "human", "value": "<image>\nRead."},
            {"from": "gpt", "value": "ok"},
        ],
    }
    datasets = pytest.importorskip("datasets")
    pictures = _pictures(
        fc.convert_sharegpt_with_images_to_vlm_format(datasets.Dataset.from_list([row]))
    )
    assert len(pictures) == 1 and _is_the_icon(pictures[0])


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "LA", "L", "P", "CMYK"])
def test_opaque_pictures_are_rgb(mode, tmp_path):
    path = tmp_path / "photo"
    Image.new("RGB", (8, 8), (10, 200, 30)).convert(mode).save(path, "TIFF")
    picture = training_pictures.open_training_picture(path)
    path.unlink()
    assert picture.mode == "RGB" and picture.size == (8, 8)


@pytest.mark.parametrize("read", ["file", "audio row"])
def test_a_16_bit_scan_is_not_clipped_to_white(read):
    pytest.importorskip("unsloth_zoo.vision_utils")  # it teaches Pillow to scale 16 bits
    np = pytest.importorskip("numpy")
    scan = Image.fromarray((np.arange(64 * 64).reshape(64, 64) * 16).astype("uint16"))
    if read == "file":
        picture = training_pictures.open_training_picture(io.BytesIO(_png(scan)))
    else:
        picture = training_pictures.training_rgb(scan, None)
    assert picture.mode == "RGB" and 100 < np.asarray(picture).mean() < 160


def test_a_transparent_picture_holds_no_open_file(tmp_path):
    path = tmp_path / "icon.png"
    path.write_bytes(_png(_icon()))
    picture = training_pictures.open_training_picture(path)
    path.unlink()
    assert picture.mode == "RGBA" and _is_the_icon(picture)


def test_the_image_processor_decides():
    pytest.importorskip("unsloth_zoo.image_alpha")
    from transformers.image_transforms import convert_to_rgb

    assert (
        training_pictures.training_rgb(_icon(), None).tobytes() == convert_to_rgb(_icon()).tobytes()
    )
    photo = Image.new("RGB", (8, 8))
    assert training_pictures.training_rgb(photo, None) is photo


def _dark_half(picture):
    left, right = picture.getpixel((2, 12)), picture.getpixel((37, 12))
    return max(left) < 40 and min(right) > 215


def test_the_recipe_preview_shows_the_icon(png):
    import base64
    from core.data_recipe.jsonable import to_preview_jsonable

    shown = to_preview_jsonable({"bytes": png, "path": None})
    assert _dark_half(Image.open(io.BytesIO(base64.b64decode(shown["data"]))))


def test_image_model_pictures_get_a_white_background(png, tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    import datasets
    from core.training import diffusion_h3_image_trainer as h3
    from routes import training

    monkeypatch.setattr(h3, "canvas_for", lambda *args: (40, 24))
    pixels = np.asarray(h3.load_picture(str(tmp_path / "a.png"), 40)).reshape(24, 40, 3)
    assert _dark_half(Image.fromarray((pixels * 255).astype("uint8")))

    rows = datasets.Dataset.from_list(
        [{"image": {"bytes": png, "path": None}}],
        features = datasets.Features({"image": datasets.Image()}),
    )
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: rows)
    assert training._materialize_hf_dataset({"repo": "a/b"}, tmp_path, 1) == 1
    assert _dark_half(Image.open(tmp_path / "img_0000.png"))


@pytest.mark.parametrize(
    "kind", ["icon", "16 bit", "opaque RGBA", "opaque P", "RGB", "L", "broken"]
)
def test_h3_image_training_prepares_a_picture_again_if_it_was_read_wrong(kind, tmp_path):
    pytest.importorskip("torch")
    from core.training import diffusion_h3_image_trainer as h3
    from core.training.diffusion_train_extras import PersistentConditioningCache

    path = tmp_path / "a.png"
    if kind == "icon":
        _icon().save(path)
    elif kind == "16 bit":
        Image.new("I;16", (8, 8), 4096).save(path)
    elif kind == "broken":
        path.write_bytes(b"no picture")
    else:
        Image.new("RGB", (8, 8), (10, 200, 30)).convert(kind.split()[-1]).save(path)
    cache = PersistentConditioningCache(str(tmp_path / "cache"), "h3img", 64)
    before = cache.entry_key("h3img", h3._H3_IMAGE_LATENT_CACHE_VERSION, str(path), "r64")
    assert (h3._picture_key(cache, str(path), 64) != before) is (kind in ("icon", "16 bit"))
