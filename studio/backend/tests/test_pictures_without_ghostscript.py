# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A picture that is a PostScript program is never handed to Ghostscript, in no process of Studio."""

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
EPS = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 8 8\n%%EndComments\n0 0 8 8 rectfill\nshowpage\n%%EOF\n"

# Stands for an installed Ghostscript: every look for it or call of it is written down.
OPEN_IT = """
import io, shutil, subprocess, sys
calls = []
def note(name):
    def seen(*args, **kwargs):
        calls.append(name)
        return "gs"
    return seen
def read(data):
    from PIL import Image
    subprocess.check_call, which = note("check_call"), shutil.which
    shutil.which = lambda name, *a, **k: note("which")() if str(name).startswith("gs") else which(name, *a, **k)
    try:
        with Image.open(io.BytesIO(data)) as picture:
            picture.load()
    except OSError as error:
        print("refused", error)
    print("calls", calls)
"""
DATA = f"\ndata = {EPS!r}\n"


def _run(code: str, tmp_path) -> str:
    env = dict(
        os.environ,
        PYTHONPATH = str(BACKEND),
        HOME = str(tmp_path),
        USERPROFILE = str(tmp_path),
        UNSLOTH_STUDIO_HOME = str(tmp_path / "studio"),
    )
    done = subprocess.run(
        [sys.executable, "-c", OPEN_IT + DATA + code],
        capture_output = True,
        text = True,
        env = env,
        cwd = tmp_path,
        timeout = 300,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


def test_pillow_alone_would_look_for_ghostscript(tmp_path):
    assert "calls []" not in _run("read(data)", tmp_path)


@pytest.mark.parametrize(
    "first", ["", "import PIL.EpsImagePlugin\n", "from PIL import Image; Image.init()\n"]
)
def test_the_switch_works_before_and_after_pillow_is_loaded(first, tmp_path):
    out = _run(
        first + "from utils.security.postscript import install\ninstall(); install()\nread(data)",
        tmp_path,
    )
    assert "refused" in out and "calls []" in out


def test_a_child_process_of_studio_has_it(tmp_path):
    out = _run(
        "from utils.native_path_leases import run_without_native_path_secret\n"
        "run_without_native_path_secret(read, data)",
        tmp_path,
    )
    assert "refused" in out and "calls []" in out


def test_the_server_has_it():
    import main  # noqa: F401
    from PIL import EpsImagePlugin, Image

    assert EpsImagePlugin.gs_binary is False
    with pytest.raises(OSError):
        with Image.open(io.BytesIO(EPS)) as picture:
            picture.load()


def test_other_pictures_open_as_before(tmp_path):
    out = _run(
        "from utils.security.postscript import install\ninstall()\n"
        "from PIL import Image\n"
        "for kind in ('PNG', 'JPEG', 'WEBP', 'BMP', 'GIF', 'TIFF'):\n"
        "    held = io.BytesIO(); Image.new('RGB', (8, 8), 'red').save(held, kind)\n"
        "    print(kind, Image.open(io.BytesIO(held.getvalue())).convert('RGB').size)\n",
        tmp_path,
    )
    assert out.count("(8, 8)") == 6
