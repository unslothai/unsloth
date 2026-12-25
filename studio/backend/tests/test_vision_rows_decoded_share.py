# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pictures beyond a share of the free RAM are decoded when a vision row is read, with the same pixels."""

import ast
import io
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from datasets import Dataset, Features, Image, List, Value, load_from_disk
from PIL import Image as PILImage

from core.training.eval_dataset import split_dataset_for_evaluation
from utils.datasets import format_conversion as fc
from utils.datasets import vision_rows

LOAD = PILImage.Image.load


def _photo(
    i,
    mode = "RGB",
    size = (40, 30),
):
    pixels = np.random.default_rng(i).integers(0, 255, (size[1], size[0], 3), dtype = np.uint8)
    return PILImage.fromarray(pixels).convert(mode)


def _bytes(image, turned = False):
    out = io.BytesIO()
    exif = PILImage.Exif()
    if turned:
        exif[0x0112] = 6
    image.save(out, "JPEG" if image.mode == "RGB" else "PNG", exif = exif)
    return {"bytes": out.getvalue(), "path": None}


@pytest.fixture
def share(monkeypatch):
    def set_free(count):
        """RAM for ``count`` pictures of 40 x 30."""
        free = count * 40 * 30 * 4 / vision_rows._DECODED_SHARE
        monkeypatch.setattr(vision_rows, "_free_bytes", lambda: free + 1)

    return set_free


def _saved(dataset, tmp_path):
    dataset.save_to_disk(str(tmp_path / "rows"))
    return load_from_disk(str(tmp_path / "rows"))


def _flat(tmp_path, n = 12):
    cells = [_bytes(_photo(i, "P" if i % 5 == 4 else "RGB"), turned = i % 3 == 0) for i in range(n)]
    rows = Dataset.from_dict(
        {"image": cells, "text": [f"t{i}" if i != 3 else None for i in range(n)]},
        features = Features({"image": Image(), "text": Value("string")}),
    )
    return fc.convert_to_vlm_format, dict(dataset = _saved(rows, tmp_path), instruction = "Read it.")


def _picture_lists(tmp_path, n = 6):
    rows = Dataset.from_dict(
        {
            "images": [[_bytes(_photo(10 * i + k)) for k in range(2)] for i in range(n)],
            "conversations": [
                [
                    {"from": "human", "value": "<image> or <image>?"},
                    {"from": "gpt", "value": f"a{i}"},
                ]
                for i in range(n)
            ],
        },
        features = Features(
            {
                "images": List(Image()),
                "conversations": List({"from": Value("string"), "value": Value("string")}),
            }
        ),
    )
    return fc.convert_sharegpt_with_images_to_vlm_format, dict(
        dataset = _saved(rows, tmp_path), image_column = "images"
    )


def _files(tmp_path, n = 6):
    paths = []
    for i in range(n):
        paths.append(str(tmp_path / f"{i}.png"))
        _photo(i).save(paths[-1])
    rows = Dataset.from_dict({"image": paths, "text": [f"t{i}" for i in range(n)]})
    return fc.convert_to_vlm_format, dict(dataset = rows, instruction = "Read it.")


def _llava(tmp_path, n = 6):
    turn = {"type": Value("string"), "text": Value("string"), "index": Value("int64")}
    ask = [
        {"type": "image", "index": 1, "text": None},
        {"type": "image", "index": 0, "text": None},
        {"type": "text", "text": "Which?", "index": None},
    ]
    rows = Dataset.from_dict(
        {
            "messages": [
                [
                    {"role": "user", "content": ask},
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": f"a{i}", "index": None}],
                    },
                ]
                for i in range(n)
            ],
            "images": [[_bytes(_photo(10 * i + k)) for k in range(2)] for i in range(n)],
        },
        features = Features(
            {
                "messages": List({"role": Value("string"), "content": List(turn)}),
                "images": List(Image()),
            }
        ),
    )
    return fc.convert_llava_to_vlm_format, dict(dataset = _saved(rows, tmp_path))


def _pixels(row):
    """The row with each picture as its mode, size and bytes."""
    return vision_rows._with_pictures(row, lambda image: (image.mode, image.size, image.tobytes()))


def _stored(rows):
    found = []
    for row in rows.as_stored():
        vision_rows._with_pictures(
            row, lambda x: found.append(isinstance(x, vision_rows._StoredPicture))
        )
    return sum(found), len(found)


@pytest.mark.parametrize("make", [_flat, _picture_lists, _files, _llava])
def test_rows_read_the_same_whatever_stays_decoded(make, tmp_path, share):
    convert, kwargs = make(tmp_path)
    share(10**6)
    held = convert(**kwargs)
    assert _stored(held)[0] == 0
    expected = [_pixels(row) for row in held]
    pictures = _stored(held)[1]
    for room in (0, 4):
        share(room)
        rows = convert(**kwargs)
        assert isinstance(rows, list) and len(rows) == len(held)
        assert _stored(rows) == (pictures - room, pictures)
        for _epoch in range(2):
            assert [_pixels(row) for row in rows] == expected
        assert _stored(rows)[0] == pictures - room  # reading keeps nothing
        assert [_pixels(row) for row in rows[2:4]] == expected[2:4]
        assert _pixels(rows[-1]) == expected[-1]


def test_splits_renames_and_copies_decode_nothing(tmp_path, share, monkeypatch):
    convert, kwargs = _flat(tmp_path, n = 40)
    share(0)
    rows = convert(**kwargs)
    expected = [_pixels(row) for row in rows]
    monkeypatch.setattr(vision_rows, "_decoded", None)
    train, held_out = split_dataset_for_evaluation(rows)
    named = fc.name_vision_turns(vision_rows.VisionRows(rows.as_stored()[:0]))
    fc.require_own_message_images(rows)
    copied = pickle.loads(pickle.dumps(vision_rows.VisionRows(rows.as_stored()[:0])))
    monkeypatch.undo()
    assert named == copied == []
    order = np.random.default_rng(3407).permutation(len(rows))
    assert [_pixels(row) for row in held_out] == [expected[i] for i in order[: len(held_out)]]
    assert [_pixels(row) for row in train] == [expected[i] for i in order[len(held_out) :]]


def test_a_missing_file_names_the_reason(tmp_path, share):
    convert, kwargs = _files(tmp_path)
    share(0)
    rows = convert(**kwargs)
    (tmp_path / "2.png").unlink()
    assert len(rows[1]["messages"]) == 2
    with pytest.raises(OSError, match = "keep the dataset files in place"):
        rows[2]


def test_marking_the_models_of_a_trainer_reads_no_row(tmp_path, share, monkeypatch):
    torch = pytest.importorskip("torch")
    # From its source: this job has no unsloth_zoo, which the import of the module needs.
    source = (Path(__file__).resolve().parents[3] / "unsloth/models/_utils.py").read_text(
        encoding = "utf-8"
    )
    mark = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "_mark_trainer_models"
    )
    marked = []
    scope = {"torch": torch, "_mark_unsloth_model": marked.append}
    exec(compile(ast.Module(body = [mark], type_ignores = []), "_utils.py", "exec"), scope)
    convert, kwargs = _flat(tmp_path)
    share(0)
    rows = convert(**kwargs)
    monkeypatch.setattr(vision_rows, "_decoded", None)
    model = torch.nn.Linear(1, 1)
    scope["_mark_trainer_models"](SimpleNamespace(train_dataset = rows, model = model, models = [model]))
    assert marked == [model]
