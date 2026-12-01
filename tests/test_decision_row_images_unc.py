# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Clef training must not open a Windows network share a dataset row names as an image (SMB, NTLM leak)."""

import ast
import io
import json
import pathlib
import sys
import types

import pytest
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "models"


def _row_images(fake_zoo):
    tree = ast.parse((ROOT / "_decision_common.py").read_text(encoding = "utf-8"))
    wanted = {"_row_images", "_parsed"}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    ns = {"json": json}
    exec(compile(ast.Module(body = body, type_ignores = []), "_decision_common.py", "exec"), ns)
    return ns["_row_images"]


@pytest.fixture
def windows_zoo(monkeypatch):
    # unsloth_zoo's share rule with its Windows branch forced on.
    def _is_network_share(path):
        p = path.replace("\\", "/")
        if p[:5].lower() == "file:":
            p = p[5:]
        return p.startswith("//") and p[2:].split("/", 1)[0].lower() not in (
            "",
            "localhost",
            "wsl$",
        )

    def _refuse_network_share_image(path):
        if isinstance(path, str) and _is_network_share(path):
            raise ValueError(f"Unsloth: Refusing an image path on a network share: `{path}`.")
        return path

    zoo = types.ModuleType("unsloth_zoo")
    vision = types.ModuleType("unsloth_zoo.vision_utils")
    vision._refuse_network_share_image = _refuse_network_share_image
    zoo.vision_utils = vision
    monkeypatch.setitem(sys.modules, "unsloth_zoo", zoo)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.vision_utils", vision)
    opened = []
    real_open = Image.open

    def spy(fp, *args, **kwargs):
        opened.append(fp)
        if isinstance(fp, str) and fp.startswith("\\\\"):
            raise OSError("would have opened SMB")
        return real_open(fp, *args, **kwargs)

    monkeypatch.setattr(Image, "open", spy)
    return opened


@pytest.mark.parametrize(
    "images",
    [
        {"bytes": None, "path": r"\\attacker\share\a.png"},
        [{"bytes": None, "path": "//attacker/share/a.png"}],
        json.dumps([{"bytes": None, "path": r"\\attacker\share\a.png"}]),
    ],
)
def test_share_path_in_a_row_is_refused_before_open(windows_zoo, images):
    with pytest.raises(ValueError, match = "network share"):
        _row_images(windows_zoo)({"images": images})
    assert windows_zoo == []


def test_string_share_image_is_refused(windows_zoo):
    with pytest.raises(ValueError, match = "network share"):
        _row_images(windows_zoo)({"images": [r"\\attacker\share\a.png"]})


def test_local_and_inline_images_unchanged(windows_zoo, tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, format = "PNG")
    local = tmp_path / "a.png"
    local.write_bytes(buf.getvalue())
    found = _row_images(windows_zoo)(
        {
            "images": [
                {"bytes": buf.getvalue(), "path": r"\\attacker\share\ignored.png"},
                {"bytes": None, "path": str(local)},
                {"bytes": None, "path": None},
            ]
        }
    )
    assert [image.size for image in found] == [(4, 4), (4, 4)]
