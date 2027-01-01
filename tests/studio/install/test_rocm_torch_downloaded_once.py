# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""install.sh with a real uv and an index like PyTorch's for ROCm: torch has no metadata file and the server ignores Range."""

import base64
import hashlib
import http.server
import io
import os
import shutil
import subprocess
import threading
import zipfile
from pathlib import Path
from urllib.parse import quote, unquote

import pytest

INSTALL_SH = Path(__file__).resolve().parents[3] / "install.sh"
UV = shutil.which("uv")
pytestmark = pytest.mark.skipif(
    os.name == "nt" or UV is None or shutil.which("bash") is None, reason = "needs uv and bash"
)


def _function(name):
    text = INSTALL_SH.read_text(encoding = "utf-8")
    start = text.index(f"\n{name}() {{\n") + 1
    return text[start : text.index("\n}\n", start) + 3]


def _wheel(
    name,
    version,
    requires = (),
):
    info = f"{name}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    files = {
        f"{name}/__init__.py": b"",
        f"{info}/METADATA": (
            metadata + "".join(f"Requires-Dist: {r}\n" for r in requires)
        ).encode(),
        f"{info}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    digest = (
        lambda data: base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    )
    record = "".join(f"{path},sha256={digest(data)},{len(data)}\n" for path, data in files.items())
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for path, data in files.items():
            archive.writestr(path, data)
        archive.writestr(f"{info}/RECORD", f"{record}{info}/RECORD,,\n")
    return out.getvalue()


WHEELS = {
    f"{name}-{version}-py3-none-any.whl": _wheel(name, version, requires)
    for name, version, requires in (
        ("torch", "2.11.0+rocm7.2", ("filelock",)),
        ("torchvision", "0.26.0+rocm7.2", ("torch==2.11.0",)),
        ("torchaudio", "2.11.0+rocm7.2", ()),
        ("filelock", "3.0", ()),
    )
}


@pytest.fixture
def index():
    whole = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            name = unquote(self.path).rstrip("/").rsplit("/", 1)[-1]
            data = WHEELS.get(name)
            if data is None:
                links = [w for w in WHEELS if w.split("-")[0] == name]
                data = "".join(f'<a href="/files/{quote(w)}">{w}</a>\n' for w in links).encode()
            elif self.command == "GET":
                whole.append(name.split("-")[0])
            self.send_response(200 if data else 404)
            self.send_header("Content-Type", "application/zip" if name in WHEELS else "text/html")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(data)

        do_GET = do_HEAD

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    yield f"http://127.0.0.1:{server.server_port}/whl", whole
    server.shutdown()


def _install(
    tmp_path,
    url,
    *args,
    pin = "",
    first = "",
    spec = "torch>=2.11.0,<2.12.0",
):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("UV_", "PIP_", "VIRTUAL_ENV"))}
    env.update(UV_CACHE_DIR = str(tmp_path / "cache"), UV_NO_CONFIG = "1", UV_HTTP_RETRIES = "0")
    venv = tmp_path / "venv"
    if not venv.exists():
        subprocess.run([UV, "venv", "-q", str(venv)], check = True, env = env, timeout = 120)
    names = ("_torch_spec_with_extra", "_pinned_attempt", "_install_torch_default_index")
    script = f"""
set -e
C_WARN=; _TORCH_EXTRA=; _PREV_TORCH_PIN={pin!r}
_VENV_PY={str(venv / "bin" / "python")!r}
TORCH_INDEX_URL={url!r}; _torch_index_leaf={url.rsplit("/", 1)[-1]!r}
TORCH_CONSTRAINT={spec!r}; TORCHVISION_CONSTRAINT='torchvision<0.27.0'; TORCHAUDIO_CONSTRAINT='torchaudio<2.12.0'
substep() {{ :; }}
_torchaudio_for_torch_minor() {{ echo 'torchaudio==2.11.*'; }}
run_install_cmd() {{ shift; echo "RUN $*"; {first or '"$@"'}; }}
run_install_cmd_retry() {{ shift; echo "RUN $*"; "$@"; }}
{"".join(_function(name) for name in names)}
_install_torch_default_index {" ".join(args)}
"""
    done = subprocess.run(
        ["bash", "-c", script], capture_output = True, text = True, env = env, timeout = 240
    )
    assert done.returncode == 0, done.stdout + done.stderr
    site = next(venv.glob("lib/python*/site-packages"))
    assert {p.name.split("-")[0] for p in site.glob("*.dist-info")} == {
        w.split("-")[0] for w in WHEELS
    }
    return [line for line in done.stdout.splitlines() if line.startswith("RUN ")]


@pytest.mark.parametrize("pin", ["", "torch==2.11.0"])
def test_rocm_torch_is_downloaded_once(tmp_path, index, pin):
    url, whole = index
    spec = {"spec": pin} if pin else {}
    runs = _install(tmp_path, f"{url}/rocm7.2", pin = pin, **spec)
    assert whole.count("torch") == 1, runs
    assert ["--no-deps" in run for run in runs] == [True, False]


def test_a_cached_rocm_torch_is_not_downloaded_again(tmp_path, index):
    url, whole = index
    _install(tmp_path, f"{url}/rocm7.2")
    shutil.rmtree(tmp_path / "venv")
    whole.clear()
    _install(tmp_path, f"{url}/rocm7.2")
    assert "torch" not in whole


def test_a_failed_first_step_leaves_the_install_as_it_was(tmp_path, index):
    url, _whole = index
    assert len(_install(tmp_path, f"{url}/rocm7.2", first = "return 2")) == 2


def test_other_indexes_and_repairs_run_one_command(tmp_path, index):
    url, _whole = index
    assert len(_install(tmp_path, f"{url}/cu130")) == 1
    assert len(_install(tmp_path, f"{url}/rocm7.2", "--force-reinstall")) == 1
