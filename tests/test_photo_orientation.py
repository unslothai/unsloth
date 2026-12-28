# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import importlib.util
import io
import sys
from pathlib import Path

import pytest

Image = pytest.importorskip("PIL.Image")
from PIL import ImageOps  # noqa: E402

SIZE = (40, 24)


def _photo(
    orientation,
    exif = None,
    fmt = "PNG",
):
    image = Image.new("RGB", SIZE, "white")
    image.paste((255, 0, 0), (0, 0, 10, 6))
    tag = Image.Exif()
    tag[0x0112] = orientation
    out = io.BytesIO()
    image.save(out, fmt, exif = tag if exif is None else exif)
    return out.getvalue()


@pytest.mark.parametrize("older_zoo", [False, True])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_decision_rows_turn_photos_upright(orientation, older_zoo, monkeypatch, tmp_path):
    from unsloth.models._decision_common import _row_images

    if older_zoo:
        monkeypatch.setitem(sys.modules, "unsloth_zoo.image_orientation", None)
    data = _photo(orientation)
    want = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    (got,) = _row_images({"images": [{"bytes": data, "path": None}]})
    assert (got.size, got.tobytes()) == (want.size, want.tobytes())

    path = tmp_path / "a.png"
    path.write_bytes(data)
    (got,) = _row_images({"images": [{"bytes": None, "path": str(path)}]})
    got.load()
    path.unlink()  # Windows refuses while the picture holds its file
    assert (got.size, got.tobytes()) == (want.size, want.tobytes())

    opened = Image.open(io.BytesIO(data))
    assert _row_images({"images": [opened]}) == [opened]
    damaged = _photo(1, exif = b"Exif\x00\x00garbage!!")
    assert _row_images({"images": [{"bytes": damaged}]})[0].size == SIZE


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "TIFF"])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_the_token_budget_counts_the_turned_picture(orientation, fmt):
    from unsloth.utils.token_budget import _image_extent

    data = _photo(orientation, fmt = fmt)
    assert _image_extent(data) == (SIZE if orientation < 5 else SIZE[::-1])
    assert _image_extent(_photo(1, exif = b"Exif\x00\x00garbage!!")) == SIZE
