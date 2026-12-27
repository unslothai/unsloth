# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import io
import sys
from pathlib import Path

import pytest

Image = pytest.importorskip("PIL.Image")
from PIL import ImageOps  # noqa: E402

SIZE = (40, 24)


def _photo(orientation, exif = None):
    image = Image.new("RGB", SIZE, "white")
    image.paste((255, 0, 0), (0, 0, 10, 6))
    tag = Image.Exif()
    tag[0x0112] = orientation
    out = io.BytesIO()
    image.save(out, "PNG", exif = tag if exif is None else exif)
    return out.getvalue()


@pytest.mark.parametrize("older_zoo", [False, True])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_decision_rows_turn_photos_upright(orientation, older_zoo, monkeypatch):
    from unsloth.models._decision_common import _row_images

    if older_zoo:
        monkeypatch.setitem(sys.modules, "unsloth_zoo.image_orientation", None)
    data = _photo(orientation)
    want = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    (got,) = _row_images({"images": [{"bytes": data, "path": None}]})
    assert (got.size, got.tobytes()) == (want.size, want.tobytes())

    opened = Image.open(io.BytesIO(data))
    assert _row_images({"images": [opened]}) == [opened]
    damaged = _photo(1, exif = b"Exif\x00\x00garbage!!")
    assert _row_images({"images": [{"bytes": damaged}]})[0].size == SIZE


@pytest.mark.parametrize("orientation", range(1, 9))
def test_the_token_budget_counts_the_turned_picture(orientation):
    from unsloth.utils.token_budget import _image_extent
    assert _image_extent(_photo(orientation)) == (SIZE if orientation < 5 else SIZE[::-1])
    assert _image_extent(_photo(1, exif = b"Exif\x00\x00garbage!!")) == SIZE
