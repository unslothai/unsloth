# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pictures of a vision dataset are decoded on several threads; rows, errors and the RAM bound stay the same."""

import contextvars
import gc
import io
import threading
import time
import weakref

import numpy as np
import pytest
from datasets import Dataset, Features, Image, List, Value
from PIL import Image as PILImage
from PIL import ImageFile

from utils.datasets import format_conversion as fc
from utils.datasets import vision_rows

SIZE = (512, 384)
CALLER = contextvars.ContextVar("caller", default = None)


def _photo(i):
    small = np.random.default_rng(i).integers(0, 255, (6, 8, 3), dtype = np.uint8)
    return PILImage.fromarray(small).resize(SIZE)


def _jpeg(i, damaged = False):
    out = io.BytesIO()
    exif = PILImage.Exif()
    if i % 3 == 0:
        exif[0x0112] = 6
    _photo(i).save(out, "JPEG", exif = exif)
    data = out.getvalue()
    return data[: len(data) // 2] if damaged else data


def _flat(
    tmp_path,
    n,
    damaged = (),
):
    rows = {
        "image": [{"bytes": _jpeg(i, i in damaged), "path": None} for i in range(n)],
        "text": [f"t{i}" if i != 3 else None for i in range(n)],
    }
    features = Features({"image": Image(), "text": Value("string")})
    return fc.convert_to_vlm_format, dict(
        dataset = Dataset.from_dict(rows, features = features), instruction = "Read it."
    )


def _paths(tmp_path, n, damaged):
    paths = []
    for i in range(n):
        paths.append(str(tmp_path / f"{i}.jpg"))
        (tmp_path / f"{i}.jpg").write_bytes(_jpeg(i, i in damaged))
    return paths


def _files(
    tmp_path,
    n,
    damaged = (),
):
    rows = {"image": _paths(tmp_path, n, damaged), "text": [f"t{i}" for i in range(n)]}
    return fc.convert_to_vlm_format, dict(dataset = Dataset.from_dict(rows), instruction = "Read it.")


def _chats(n):
    return [
        [{"from": "human", "value": "<image> What?"}, {"from": "gpt", "value": f"a{i}"}]
        for i in range(n)
    ]


def _chat(
    tmp_path,
    n,
    damaged = (),
):
    cells = [{"bytes": _jpeg(i, i in damaged), "path": None} for i in range(n)]
    turns = List({"from": Value("string"), "value": Value("string")})
    rows = Dataset.from_dict(
        {"image": cells, "conversations": _chats(n)},
        features = Features({"image": Image(), "conversations": turns}),
    )
    return fc.convert_sharegpt_with_images_to_vlm_format, dict(dataset = rows)


def _chat_files(
    tmp_path,
    n,
    damaged = (),
):
    rows = {"image": _paths(tmp_path, n, damaged), "conversations": _chats(n)}
    return fc.convert_sharegpt_with_images_to_vlm_format, dict(dataset = Dataset.from_dict(rows))


def _llava(
    tmp_path,
    n,
    damaged = (),
):
    part = {"type": Value("string"), "text": Value("string"), "index": Value("int64")}
    rows = Dataset.from_dict(
        {
            "messages": [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "index": 0, "text": None},
                            {"type": "text", "text": f"q{i}", "index": None},
                        ],
                    }
                ]
                for i in range(n)
            ],
            "images": [[{"bytes": _jpeg(i, i in damaged), "path": None}] for i in range(n)],
        },
        features = Features(
            {
                "messages": List({"role": Value("string"), "content": List(part)}),
                "images": List(Image()),
            }
        ),
    )
    return fc.convert_llava_to_vlm_format, dict(dataset = rows)


ALL = [_flat, _files, _chat, _chat_files, _llava]
EMBEDDED = [_flat, _chat, _llava]


class _Decodes:
    """Counts decodes that run at once and pictures that are alive."""

    def __init__(
        self,
        monkeypatch,
        wait = 0.0,
    ):
        self.live, self.active, self.peak, self.peak_live = {}, 0, 0, 0
        self.callers, self.threads, self.large_live = set(), set(), [0]
        lock, load = threading.Lock(), ImageFile.ImageFile.load

        def counted(image):
            if not getattr(image, "tile", None):
                return load(image)
            with lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
                self.live[id(image)] = weakref.ref(
                    image, lambda _, key = id(image): self.live.pop(key, None)
                )
                self.peak_live = max(self.peak_live, len(self.live))
                alive = [ref() for ref in list(self.live.values())]
                self.large_live.append(sum(x is not None and max(x.size) >= 2048 for x in alive))
                del alive
                self.callers.add(CALLER.get())
                self.threads.add(threading.get_ident())
            try:
                time.sleep(wait)
                return load(image)
            finally:
                with lock:
                    self.active -= 1

        monkeypatch.setattr(ImageFile.ImageFile, "load", counted)


@pytest.fixture
def threads(monkeypatch):
    def set_threads(count, room = 10**6):
        """``count`` threads and RAM for ``room`` pictures."""
        free = room * SIZE[0] * SIZE[1] * 4 / vision_rows._DECODED_SHARE
        monkeypatch.setattr(vision_rows, "_free_bytes", lambda: free + 4)
        monkeypatch.setattr(fc, "_decode_threads", lambda: count, raising = False)

    return set_threads


def _pixels(rows):
    return [
        vision_rows._with_pictures(row, lambda image: (image.mode, image.size, image.tobytes()))
        for row in rows
    ]


@pytest.mark.parametrize("make", ALL)
def test_pictures_are_decoded_on_several_threads(make, tmp_path, threads, monkeypatch):
    convert, kwargs = make(tmp_path, 24)
    threads(4)
    decodes = _Decodes(monkeypatch, wait = 0.02)
    token = CALLER.set("alice")
    try:
        convert(**kwargs)
    finally:
        CALLER.reset(token)
    assert 1 < decodes.peak <= 4
    assert decodes.callers == {"alice"}


@pytest.mark.parametrize("make", ALL)
@pytest.mark.parametrize("room", [0, 3, 12, 10**6])
def test_rows_are_the_same_as_on_one_thread(make, room, tmp_path, threads):
    convert, kwargs = make(tmp_path, 30)
    threads(1)
    expected = _pixels(convert(**kwargs))
    threads(4, room)
    rows = convert(**kwargs)
    assert isinstance(rows, vision_rows.VisionRows)
    assert _pixels(rows) == expected


@pytest.mark.parametrize("make", [_files, _chat_files])
def test_damaged_files_skip_the_same_rows(make, tmp_path, threads, monkeypatch):
    convert, kwargs = make(tmp_path, 30, damaged = (7, 8, 21))
    results = []
    for count in (1, 4):
        threads(count)
        logs = []
        monkeypatch.setattr(
            fc.logger, "info", lambda message, *a, _logs = logs: _logs.append(message)
        )
        results.append((_pixels(convert(**kwargs)), logs))
    assert results[0] == results[1]
    assert len(results[1][0]) == 27
    assert any("Skipped 3/30" in message for message in results[1][1])


@pytest.mark.parametrize("make", EMBEDDED)
def test_a_damaged_embedded_picture_still_stops_the_conversion(
    make, tmp_path, threads, monkeypatch
):
    convert, kwargs = make(tmp_path, 30, damaged = (17, 18))
    added, add = [], vision_rows.PictureKeeper.add
    monkeypatch.setattr(
        vision_rows.PictureKeeper, "add", lambda self, row: (added.append(1), add(self, row))
    )
    seen = []
    for count in (1, 4):
        threads(count)
        added.clear()
        with pytest.raises(OSError) as caught:
            convert(**kwargs)
        seen.append((type(caught.value), str(caught.value), len(added)))
    assert seen[0] == seen[1]
    assert not [t for t in threading.enumerate() if t.name.startswith("ThreadPoolExecutor")]


@pytest.mark.parametrize("room", [0, 6, 14])
def test_pictures_decoded_ahead_count_towards_the_ram_share(room, tmp_path, threads, monkeypatch):
    convert, kwargs = _files(tmp_path, 40)
    threads(4, room)
    decodes = _Decodes(monkeypatch, wait = 0.002)
    rows = convert(**kwargs)
    gc.collect()
    assert len(rows) == 40
    # The one being converted comes on top, as on one thread.
    assert decodes.peak_live <= room + 1
    held = []
    for row in rows.as_stored():
        vision_rows._with_pictures(
            row, lambda x: held.append(not isinstance(x, vision_rows._StoredPicture))
        )
    assert sum(held) == room


@pytest.mark.parametrize("make", ALL)
def test_small_pictures_and_little_ram_stay_on_the_callers_thread(
    make, tmp_path, threads, monkeypatch
):
    for size, room in (((256, 256), 10**6), (SIZE, 0)):
        monkeypatch.setitem(globals(), "SIZE", size)
        convert, kwargs = make(tmp_path, 12)
        threads(4, room)
        decodes = _Decodes(monkeypatch)
        assert len(convert(**kwargs)) >= 11
        assert decodes.peak == 1
        assert decodes.threads == {threading.get_ident()}
        monkeypatch.undo()


@pytest.mark.parametrize("make", ALL)
def test_large_rows_after_smaller_ones_stay_within_the_ram_share(
    make, tmp_path, threads, monkeypatch
):
    encode = _jpeg

    def _growing(i, damaged = False):
        monkeypatch.setitem(globals(), "SIZE", (512, 384) if i < 6 else (2048, 1536))
        return encode(i, damaged)

    monkeypatch.setitem(globals(), "_jpeg", _growing)
    convert, kwargs = make(tmp_path, 24)
    monkeypatch.setitem(globals(), "SIZE", (512, 384))
    most = []
    for count in (1, 4):
        threads(count, 40)  # two of the large pictures
        with monkeypatch.context() as patch:
            decodes = _Decodes(patch, wait = 0.002)
            assert len(convert(**kwargs)) >= 23
        most.append(max(decodes.large_live))
    assert most[1] <= max(2, most[0])


@pytest.mark.parametrize("make", ALL)
def test_a_cancelled_conversion_leaves_no_thread(make, tmp_path, threads, monkeypatch):
    convert, kwargs = make(tmp_path, 40)
    threads(4)
    decodes = _Decodes(monkeypatch, wait = 0.005)
    add = vision_rows.PictureKeeper.add

    def _cancel(self, row):
        if len(self) == 6:
            raise KeyboardInterrupt
        add(self, row)

    monkeypatch.setattr(vision_rows.PictureKeeper, "add", _cancel)
    with pytest.raises(KeyboardInterrupt):
        convert(**kwargs)
    gc.collect()
    assert len(decodes.threads) > 1
    assert not [t for t in threading.enumerate() if t.name.startswith("ThreadPoolExecutor")]


def test_a_transform_runs_on_the_callers_thread(tmp_path, threads):
    convert, kwargs = _flat(tmp_path, 12)
    seen = set()

    def _transform(batch):
        seen.add(threading.get_ident())
        return batch

    kwargs["dataset"].set_transform(_transform)
    threads(4)
    convert(**kwargs)
    assert seen == {threading.get_ident()}


def test_llava_rows_without_an_images_column(threads):
    threads(4)
    rows = Dataset.from_dict({"messages": [[{"role": "user", "content": "Hi"}]] * 3})
    assert len(fc.convert_llava_to_vlm_format(rows)) == 3


@pytest.mark.parametrize("make", ALL)
def test_headers_are_not_read_through_a_run_of_small_rows(make, tmp_path, threads, monkeypatch):
    encode, measured, measure = _jpeg, [], fc._decoded_bytes

    def _mostly_small(i, damaged = False):
        monkeypatch.setitem(globals(), "SIZE", (512, 384) if i in (0, 60) else (64, 48))
        return encode(i, damaged)

    monkeypatch.setitem(globals(), "_jpeg", _mostly_small)
    convert, kwargs = make(tmp_path, 90)
    monkeypatch.setitem(globals(), "SIZE", (512, 384))
    monkeypatch.setattr(
        fc, "_decoded_bytes", lambda *args: measured.append(measure(*args)) or measured[-1]
    )
    threads(4)
    assert len(convert(**kwargs)) >= 89
    assert 0 < len(measured) <= 50
