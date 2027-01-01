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


@pytest.mark.parametrize(
    "start, entry",
    [
        ("from core.training.parallel_launch import rank_main", "rank_main(print)"),
        ("from core.training.diffusion_ddp import worker_main", "worker_main()"),
    ],
)
def test_the_other_cards_of_a_training_have_it(start, entry, tmp_path):
    """The rank stops at torch, which it imports after the switch; then the picture is read."""
    out = _run(
        f"""
{start}
import os, types
import core.training.parallel_launch as text, core.training.diffusion_ddp as pictures
os.environ.update({{pictures._ENV_RANK: "1", pictures._ENV_WORLD: "2", pictures._ENV_PORT: "1"}})
class Stop(BaseException): pass
def stop(*args, **kwargs): raise Stop
sys.stdin = types.SimpleNamespace(read = lambda: "{{}}", buffer = io.BytesIO(b"{{}}"))
text._RankEvents = stop
sys.modules["torch"] = None
try:
    {entry}
except (Stop, ImportError):
    pass
del sys.modules["torch"]
read(data)
""",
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


_ENGINES = {
    "vllm_server.py": (
        ["app"],
        {"vllm/entrypoints/serve/middleware/authenticate.py": "GUARDED_PREFIX = ()"},
    ),
    "sglang_server.py": ([], {"sglang/launch_server.py": "import app"}),
    "tabbyapi_server.py": (["app.py"], {}),
}


@pytest.mark.parametrize("launcher", _ENGINES)
def test_an_engine_and_the_servers_it_starts_have_it(launcher, tmp_path):
    """A stand-in reads the picture in its own process and in a spawned one; TabbyAPI starts none."""
    arguments, files = _ENGINES[launcher]
    spawns = launcher != "tabbyapi_server.py"
    both = """
def once():
    read(data)
    sys.stdout.flush()
def both():
    import multiprocessing
    once()
    if not SPAWNS:
        return print("arguments", sys.argv[1:])
    child = multiprocessing.get_context("spawn").Process(target = once)
    child.start()
    child.join()
    print("arguments", sys.argv[1:])
"""
    files = {
        **files,
        "app.py": "import picture\npicture.both()\n",
        "picture.py": f"SPAWNS = {spawns}\n" + OPEN_IT + DATA + both,
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(text, encoding = "utf-8")
    arguments = [str(tmp_path / one) if one.endswith(".py") else one for one in arguments]
    done = subprocess.run(
        [sys.executable, str(BACKEND / "core" / "inference" / launcher), *arguments, "--port", "1"],
        capture_output = True,
        text = True,
        env = dict(os.environ, PYTHONPATH = str(tmp_path) if spawns else ""),
        cwd = tmp_path,
        timeout = 300,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.count("refused") == done.stdout.count("calls []") == 1 + spawns
    assert "arguments ['--port', '1']" in done.stdout


def test_a_pillow_without_the_switch(tmp_path):
    """Before 10.1 Pillow has no gs_binary; its Ghostscript() calls the program all the same."""
    out = _run(
        "import PIL.EpsImagePlugin as eps\n"
        "eps.Ghostscript = lambda *a, **k: calls.append('run')\n"
        "from utils.security.postscript import install\ninstall()\nread(data)",
        tmp_path,
    )
    assert "refused" in out and "calls []" in out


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
