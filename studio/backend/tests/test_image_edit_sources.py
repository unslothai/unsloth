# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
import io
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image, ImageChops, ImageDraw

from core.inference import image_gallery, image_snapback, image_sources


def _url(color):
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def gallery(tmp_path, monkeypatch):
    monkeypatch.setattr(image_gallery, "gallery_dir", lambda: tmp_path)
    return tmp_path


def _save(created_at, sources = None):
    meta = {"prompt": "p", "created_at": created_at, "width": 8, "height": 8}
    meta.update(steps = 1, guidance = 1.0, seed = 0)
    if sources:
        meta["sources"] = sources
    return image_gallery.save(Image.new("RGB", (8, 8)), meta)["id"]


def test_uploads_are_kept_once_and_go_with_the_last_edit(gallery):
    def record():
        return image_sources.record(
            gallery,
            init_image = _url("red"),
            mask_image = _url("white"),
            marks = _url("green"),
            reference_images = [_url("blue")],
        )

    first, second = _save(1.0, record()), _save(2.0, record())
    stored = gallery / image_sources.SOURCES_DIR
    for slot in ("init", "mask", "marks", "references-0"):
        assert image_gallery.source_image(first, slot).is_file()
    for slot in ("references-1", "../init"):
        assert image_gallery.source_image(first, slot) is None
    image_gallery.delete(first)
    assert len(list(stored.iterdir())) == 4
    image_gallery.delete(second)
    assert list(stored.iterdir()) == []


def test_deleting_an_edit_spares_the_upload_of_every_save_under_way(gallery):
    def record():
        return image_sources.record(gallery, init_image = _url("red"))

    with image_sources.saving():
        waiting = record()
        with image_sources.saving():
            first = _save(1.0, record())
        image_gallery.delete(first)
        second = _save(2.0, waiting)
    assert image_gallery.source_image(second, "init").is_file()
    image_gallery.delete(second)
    assert list((gallery / image_sources.SOURCES_DIR).iterdir()) == []


def test_an_edit_saved_while_the_gallery_is_read_keeps_its_upload(gallery, monkeypatch):
    first = _save(1.0, image_sources.record(gallery, init_image = _url("red")))
    recorded, listed_first, saved = threading.Event(), threading.Event(), []

    def save():
        with image_sources.saving():
            sources = image_sources.record(gallery, init_image = _url("red"))
            recorded.set()
            listed_first.wait(10)
            saved.append(_save(2.0, sources))

    saver = threading.Thread(target = save)
    listing = image_gallery._listed_pngs

    def listed(directory):
        found = listing(directory)
        listed_first.set()
        saver.join(1)
        return found

    saver.start()
    assert recorded.wait(10)
    monkeypatch.setattr(image_gallery, "_listed_pngs", listed)
    image_gallery.delete(first)
    saver.join(10)
    assert image_gallery.source_image(saved[0], "init").is_file()


def test_clear_releases_uploads_but_spares_an_archived_edit(gallery):
    keep = _save(1.0, image_sources.record(gallery, init_image = _url("red")))
    _save(2.0, image_sources.record(gallery, init_image = _url("blue")))
    image_gallery.set_flags(keep, archived = True)
    image_gallery.clear()
    assert len(list((gallery / image_sources.SOURCES_DIR).iterdir())) == 1
    assert image_gallery.source_image(keep, "init").is_file()


def test_a_padded_canvas_or_a_non_image_is_not_kept(gallery):
    built = dict(init_image = _url("red"), mask_image = _url("white"), init_is_built = True)
    assert image_sources.record(gallery, **built) is None
    assert image_sources.record(gallery, **built, init_id = "abc") == {"init": {"id": "abc"}}
    bad = "data:image/png;base64," + base64.b64encode(b"<svg onload=x>").decode()
    assert image_sources.record(gallery, init_image = bad) is None
    assert image_sources.path_for(gallery, "../../etc/passwd") is None


def test_versions_keep_both_branches_of_an_image_edited_twice(gallery):
    root = _save(1.0)
    a = _save(2.0, {"init": {"id": root}})
    b = _save(3.0, {"init": {"id": root}})
    c = _save(4.0, {"init": {"id": a}})
    _save(5.0)
    tree = [(root, None), (a, root), (b, root), (c, a)]
    for start in (root, a, b, c):
        assert [(r["id"], r["parent_id"]) for r in image_gallery.versions(start)] == tree
    image_gallery.delete(root)
    assert [r["id"] for r in image_gallery.versions(c)] == [a, c]


def test_an_upload_stays_while_a_picture_that_may_use_it_cannot_be_read(gallery, monkeypatch):
    first = _save(1.0, image_sources.record(gallery, init_image = _url("red")))
    second = _save(2.0, image_sources.record(gallery, init_image = _url("red")))
    listed = image_gallery._listed_meta

    def unreadable(path, info):
        if path.stem == second:
            raise PermissionError("locked")
        return listed(path, info)

    monkeypatch.setattr(image_gallery, "_listed_meta", unreadable)
    image_gallery.delete(first)
    monkeypatch.undo()
    monkeypatch.setattr(image_gallery, "gallery_dir", lambda: gallery)
    assert image_gallery.source_image(second, "init").is_file()


def test_snapback_restores_only_what_barely_changed(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    source = Image.new("RGB", (512, 512), (90, 140, 200))
    ImageDraw.Draw(source).rectangle((300, 300, 420, 420), fill = (40, 90, 40))
    edited = Image.eval(source, lambda v: min(255, v + 6))
    ImageDraw.Draw(edited).ellipse((60, 60, 160, 160), fill = (230, 40, 40))
    out = image_snapback.apply(edited, source)
    for spot in ((480, 480), (360, 360)):
        assert out.getpixel(spot) == source.getpixel(spot)
    r, g, b = out.getpixel((110, 110))
    assert r > 200 and g < 70 and b < 70
    assert image_snapback.apply(edited.convert("RGBA"), source).tobytes() == out.tobytes()
    everything = Image.new("RGB", (512, 512), (250, 240, 10))
    for untouched in (everything, Image.new("RGB", (512, 256)), source.convert("RGBA")):
        assert image_snapback.apply(untouched, source) is untouched


def _drifted_edit():
    source = Image.new("RGB", (512, 512), (90, 140, 200))
    edited = Image.eval(source, lambda v: min(255, v + 6))
    ImageDraw.Draw(edited).ellipse((60, 60, 160, 160), fill = (230, 40, 40))
    raw = io.BytesIO()
    source.save(raw, "PNG")
    return source, edited, "data:image/png;base64," + base64.b64encode(raw.getvalue()).decode()


@pytest.mark.parametrize(
    "asked, by_model, restored", [(None, True, True), (False, True, False), (None, False, False)]
)
def test_unchanged_areas_follow_the_model_unless_the_request_says(asked, by_model, restored):
    from routes.inference import _snapback_edit

    source, edited, url = _drifted_edit()
    request = SimpleNamespace(snapback = asked, init_image = url, init_has_marks = False)
    result = {"workflow": "edit", "restores_unchanged_areas": by_model}
    out, recorded = _snapback_edit(request, result, edited)
    assert (out.getpixel((480, 480)) == source.getpixel((480, 480))) is restored
    assert recorded == ({"snapback": True} if restored else {})


def test_the_model_default_leaves_restyles_other_sizes_and_references_alone():
    from routes.inference import _snapback_edit

    _, edited, url = _drifted_edit()
    request = SimpleNamespace(snapback = None, init_image = url, init_has_marks = False)
    edit = {"workflow": "edit", "restores_unchanged_areas": True}
    restyled = Image.new("RGB", (512, 512), (250, 240, 10))
    for result, image in (
        (edit, restyled),
        (edit, edited.resize((1024, 1024))),
        ({**edit, "workflow": "reference"}, edited),
    ):
        assert _snapback_edit(request, result, image) == (image, {})


def test_a_small_picture_the_model_enlarged_is_restored_by_default():
    from core.inference.diffusion_ideogram4_6 import enlarge_small_reference
    from routes.inference import _snapback_edit

    source = Image.new("RGB", (200, 200), (90, 140, 200))
    ImageDraw.Draw(source).rectangle((120, 120, 180, 180), fill = (30, 90, 60))
    enlarged = enlarge_small_reference(source)
    edited = Image.eval(enlarged, lambda v: min(255, v + 6))
    ImageDraw.Draw(edited).ellipse((20, 20, 70, 70), fill = (230, 40, 40))
    request = SimpleNamespace(snapback = None, init_image = _png_url(source), init_has_marks = False)
    out, recorded = _snapback_edit(
        request, {"workflow": "edit", "restores_unchanged_areas": True}, edited
    )
    assert recorded == {"snapback": True} and out.size == (256, 256)
    assert out.getpixel((190, 190)) == enlarged.getpixel((190, 190))


def _png_url(image):
    raw = io.BytesIO()
    image.save(raw, "PNG")
    return "data:image/png;base64," + base64.b64encode(raw.getvalue()).decode()


@pytest.mark.parametrize("from_gallery", [True, False])
@pytest.mark.parametrize("by_model", [True, False])
@pytest.mark.parametrize("clear", [True, False])
def test_marks_the_model_copied_are_taken_out_of_the_result(
    tmp_path, monkeypatch, from_gallery, by_model, clear
):
    from core.inference import image_gallery
    from routes.inference import _snapback_edit

    source = Image.new("RGBA", (512, 512), (90, 140, 200, 255))
    if clear:
        source.paste((0, 0, 0, 0), (300, 300, 512, 512))
    marked = Image.new("RGB", source.size, "white")
    marked.paste(source, mask = source)
    clean = marked.copy()
    ImageDraw.Draw(marked).ellipse((60, 60, 240, 240), outline = (255, 32, 32), width = 8)
    # The model drew the new thing, kept the ring, and drifted a little.
    edited = Image.eval(marked, lambda v: max(0, v - 4))
    ImageDraw.Draw(edited).ellipse((110, 110, 190, 190), fill = (250, 220, 40))
    kept = tmp_path / "kept.png"
    source.save(kept)
    monkeypatch.setattr(image_gallery, "owned_image_path", lambda _id: kept)
    request = SimpleNamespace(
        snapback = None,
        init_image = _png_url(marked),
        init_has_marks = True,
        source_image_id = "kept" if from_gallery else None,
        source_image = None if from_gallery else _png_url(source),
    )
    out, _ = _snapback_edit(
        request, {"workflow": "edit", "restores_unchanged_areas": by_model}, edited
    )
    ring = zip(out.getpixel((150, 64)), clean.getpixel((150, 64)))
    assert all(abs(got - want) <= 3 for got, want in ring)
    red, green, blue = out.getpixel((150, 150))
    assert red > 200 and green > 180 and blue < 90
    assert (out.getpixel((480, 480)) == clean.getpixel((480, 480))) is by_model


def _marked(clean):
    marked = Image.new("RGB", clean.size, "white")
    marked.paste(clean, mask = clean.convert("RGBA"))
    ImageDraw.Draw(marked).ellipse((60, 60, 240, 240), outline = (255, 32, 32), width = 8)
    return marked


def _marks_request(source, marked):
    return SimpleNamespace(
        snapback = False,
        init_image = _png_url(marked),
        init_has_marks = True,
        source_image_id = None,
        source_image = _png_url(source),
    )


@pytest.mark.parametrize("clear_source", [True, False])
def test_taking_marks_out_keeps_the_transparency_of_the_result(clear_source):
    from routes.inference import _snapback_edit

    source = Image.new("RGBA", (512, 512), (90, 140, 200, 255))
    if clear_source:
        source.paste((0, 0, 0, 0), (0, 0, 512, 150))
    marked = _marked(source)
    edited = marked.convert("RGBA")
    edited.paste((0, 0, 0, 0), (300, 300, 512, 512))
    edited.putpixel((400, 100), (10, 20, 30, 128))
    out, _ = _snapback_edit(_marks_request(source, marked), {"workflow": "edit"}, edited)
    assert out.mode == "RGBA"
    assert out.getpixel((480, 480))[3] == 0 and out.getpixel((400, 100)) == (10, 20, 30, 128)
    assert out.getpixel((150, 64)) == source.getpixel((150, 64))
    assert out.getpixel((150, 236)) == source.getpixel((150, 236))


@pytest.mark.parametrize("mode", ["LA", "P"])
def test_taking_marks_out_keeps_the_transparency_of_a_result_that_is_not_rgba(mode):
    source = Image.new("RGB", (512, 512), (140, 140, 140))
    marked = source.copy()
    ImageDraw.Draw(marked).ellipse((60, 60, 240, 240), outline = (20, 20, 20), width = 8)
    edited = marked.convert("RGBA")
    edited.paste((0, 0, 0, 0), (300, 300, 512, 512))
    out = image_snapback.without_marks(edited.convert(mode), marked, source).convert("RGBA")
    assert out.getpixel((480, 480))[3] == 0
    assert out.getpixel((150, 64)) == (140, 140, 140, 255)


@pytest.mark.parametrize("size", [(256, 256), (1024, 1024)])
def test_marks_are_taken_out_of_a_result_of_another_size(size):
    from routes.inference import _snapback_edit

    source = Image.new("RGB", (512, 512), (90, 140, 200))
    marked = _marked(source)
    out, _ = _snapback_edit(
        _marks_request(source, marked), {"workflow": "edit"}, marked.resize(size, Image.LANCZOS)
    )
    assert out.size == size
    assert out.getpixel((150 * size[0] // 512, 64 * size[1] // 512)) == (90, 140, 200)


@pytest.mark.parametrize("from_gallery", [True, False])
def test_marks_are_taken_out_when_the_viewer_shrank_a_very_large_original(
    tmp_path, monkeypatch, from_gallery
):
    from core.inference import image_gallery
    from routes.inference import _snapback_edit

    source = Image.new("RGB", (4200, 420), (90, 140, 200))
    marked = _marked(source.resize((4096, 410)))
    edited = Image.eval(marked, lambda v: max(0, v - 4))
    request = _marks_request(source, marked)
    request.snapback = None
    if from_gallery:
        source.save(tmp_path / "kept.png")
        monkeypatch.setattr(image_gallery, "owned_image_path", lambda _id: tmp_path / "kept.png")
        request.source_image_id, request.source_image = "kept", None
    ImageDraw.Draw(edited).rectangle((600, 100, 700, 200), fill = (250, 220, 40))
    result = {"workflow": "edit", "restores_unchanged_areas": True}
    out, recorded = _snapback_edit(request, result, edited)
    assert recorded == {"snapback": True} and out.size == (4096, 410)
    assert out.getpixel((150, 64)) == out.getpixel((3000, 300)) == (90, 140, 200)


@pytest.mark.parametrize("stroke", [3, 8, 40])
@pytest.mark.parametrize("ring_copied", [True, False])
def test_an_object_drawn_in_the_color_of_the_mark_is_kept(stroke, ring_copied):
    source = Image.new("RGB", (512, 512), (90, 140, 200))
    marked, wanted = source.copy(), source.copy()
    ring = (60, 60, 380, 380)
    ImageDraw.Draw(marked).ellipse(ring, outline = (255, 32, 32), width = stroke)
    gap = stroke + 40 if ring_copied else -4
    ball = (60 + gap, 60 + gap, 380 - gap, 380 - gap)
    ImageDraw.Draw(wanted).ellipse(ball, fill = (225, 35, 40))
    edited = wanted.copy()
    if ring_copied:
        ImageDraw.Draw(edited).ellipse(ring, outline = (255, 32, 32), width = stroke)
    out = image_snapback.without_marks(edited, marked, source)
    assert ImageChops.difference(out, wanted).getbbox() is None


def test_a_marked_edit_without_its_clean_picture_is_kept_as_drawn(monkeypatch):
    from core.inference import image_gallery
    from routes.inference import _snapback_edit

    source, edited, url = _drifted_edit()
    monkeypatch.setattr(image_gallery, "owned_image_path", lambda _id: None)
    request = SimpleNamespace(
        snapback = False,
        init_image = url,
        init_has_marks = True,
        source_image_id = "gone",
        source_image = None,
    )
    assert _snapback_edit(request, {"workflow": "edit"}, edited) == (edited, {})
    other_shape = source.resize((256, 128))
    assert image_snapback.without_marks(edited, source, other_shape) is edited


def test_an_edit_too_faint_to_tell_from_drift_is_kept():
    source = Image.new("RGB", (512, 512), (120, 120, 120))
    dotted = source.copy()
    ImageDraw.Draw(dotted).line((100, 100, 300, 100), fill = (90, 90, 90), width = 2)
    for edited in (dotted, Image.eval(source, lambda v: v + 10)):
        assert image_snapback.apply(edited, source) is edited


def test_a_failed_save_leaves_no_upload_behind(gallery, monkeypatch):
    stored = gallery / image_sources.SOURCES_DIR
    shared = _save(1.0, image_sources.record(gallery, init_image = _url("red")))

    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    with pytest.raises(OSError), image_sources.saving(), monkeypatch.context() as patch:
        sources = image_sources.record(
            gallery, init_image = _url("red"), reference_images = [_url("blue")]
        )
        patch.setattr(image_gallery.os, "replace", full)
        _save(2.0, sources)
    assert len(list(stored.iterdir())) == 1
    assert image_gallery.source_image(shared, "init").is_file()


def test_uploads_that_no_recipe_names_are_dropped(gallery, monkeypatch):
    stored = gallery / image_sources.SOURCES_DIR
    with image_sources.saving():
        sources = image_sources.record(
            gallery, init_image = _url("red"), reference_images = [_url("blue"), "bm90IGEgcGljdHVyZQ=="]
        )
        _save(1.0, sources)
    assert set(sources) == {"init"} and len(list(stored.iterdir())) == 1

    def full(path, data):
        open(path, "wb").close()
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(image_sources.Path, "write_bytes", full)
    with image_sources.saving():
        assert image_sources.record(gallery, init_image = _url("green")) is None
    assert len(list(stored.iterdir())) == 1


def test_only_plain_numbers_name_a_reference(gallery):
    sources = image_sources.record(
        gallery, init_image = _url("red"), reference_images = [_url("blue")] * 3
    )
    assert image_sources.entry(sources, "references-2")
    for index in ("\u00b2", "02", "-1", "9" * 5000, ""):
        assert image_sources.entry(sources, f"references-{index}") is None


def test_uploads_left_behind_by_a_crash_go_after_a_day(gallery, monkeypatch):
    stored = gallery / image_sources.SOURCES_DIR
    used = _save(1.0, image_sources.record(gallery, init_image = _url("red")))
    names = {"red": next(stored.iterdir()).name}

    def left_behind(color, hours):
        before = set(stored.iterdir())
        image_sources.record(gallery, init_image = _url(color))
        (path,) = set(stored.iterdir()) - before
        os.utime(path, (time.time() - hours * 3600,) * 2)
        names[color] = path.name

    left_behind("blue", 30)
    left_behind("green", 1)
    half_written = stored / f".{names['blue']}.0123.tmp"
    half_written.write_bytes(b"half")
    foreign = stored / "notes.txt"
    foreign.write_text("mine")
    for path in (stored / names["red"], half_written, foreign):
        os.utime(path, (time.time() - 30 * 3600,) * 2)

    listed = image_gallery._listed_pngs
    monkeypatch.setattr(
        image_gallery, "_listed_pngs", lambda _d: (_ for _ in ()).throw(PermissionError("locked"))
    )
    image_gallery.sweep_uploads()
    assert (stored / names["blue"]).is_file()

    monkeypatch.setattr(image_gallery, "_listed_pngs", listed)
    image_gallery.sweep_uploads()
    assert {p.name for p in stored.iterdir()} == {names["red"], names["green"], "notes.txt"}
    assert image_gallery.source_image(used, "init").is_file()


def test_the_start_sweeps_the_uploads_of_every_account():
    source = (image_gallery.Path(__file__).parent.parent / "main.py").read_text(encoding = "utf-8")
    assert "run_as(account, image_gallery.sweep_uploads)" in source
