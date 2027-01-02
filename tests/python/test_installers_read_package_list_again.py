# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import http.server
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "studio"))

import install_python_stack as ips  # noqa: E402
from unsloth_pwsh_runner import run_pwsh  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("uv") is None, reason = "needs uv")
OLD, NEW = "2026.10.6", "2026.10.7"


def _wheel(
    index: Path,
    name: str,
    version: str,
    requires = (),
) -> None:
    stem = f"{name.replace('-', '_')}-{version}"
    meta = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    parts = {
        "METADATA": meta + "".join(f"Requires-Dist: {r}\n" for r in requires),
        "WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    parts["RECORD"] = "".join(f"{stem}.dist-info/{part},,\n" for part in (*parts, "RECORD"))
    with zipfile.ZipFile(index / f"{stem}-py3-none-any.whl", "w") as z:
        for part, text in parts.items():
            z.writestr(f"{stem}.dist-info/{part}", text)


@pytest.fixture
def index(tmp_path, monkeypatch):
    files = tmp_path / "index"
    files.mkdir()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if (files / "hang").exists():
                time.sleep(60)
            name = self.path.strip("/").split("/")[-1]
            wheel = files / name
            if name.endswith(".whl") and wheel.is_file():
                body, kind = wheel.read_bytes(), "application/octet-stream"
            else:
                stem = name.replace("-", "_") + "-2"
                links = [f for f in sorted(os.listdir(files)) if f.startswith(stem)]
                body = "".join(f'<a href="/files/{f}">{f}</a>\n' for f in links).encode()
                kind = "text/html"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "max-age=600, public")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)

        do_HEAD = do_GET

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    for key in [k for k in os.environ if k.startswith(("UV_", "PIP_"))]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("UV_NO_CONFIG", "1")
    monkeypatch.setenv("UV_DEFAULT_INDEX", f"http://127.0.0.1:{server.server_port}/simple")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    _uv("venv", "-q", "--python", sys.executable, str(_home(tmp_path) / "venv"))
    yield files
    server.shutdown()
    server.server_close()


def _uv(*args) -> str:
    done = subprocess.run(["uv", *args], capture_output = True, text = True, timeout = 120)
    assert done.returncode == 0, done.stderr
    return done.stdout


def _home(tmp_path) -> Path:
    return tmp_path / "Jörg Müller"


def _python(tmp_path) -> str:
    folder = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    return str(_home(tmp_path) / "venv" / folder)


def _update(tmp_path) -> str:
    _uv("pip", "install", "--python", _python(tmp_path), "--upgrade-package", "unsloth", "unsloth")
    listed = _uv("pip", "freeze", "--python", _python(tmp_path))
    return re.search(r"(?m)^unsloth==(\S+)", listed).group(1)


@pytest.fixture(params = ["python", "sh", "powershell"])
def installer(request, tmp_path, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(ips, "USE_UV", True)
        monkeypatch.setattr(sys, "executable", _python(tmp_path))

        def warning(installed, newest):
            said = []
            monkeypatch.setattr(ips, "_note", lambda text, *a: said.append(text))
            monkeypatch.setattr(
                ips.install_manifest, "installed_version_probe", lambda *a: (installed, False)
            )
            ips._warn_if_unsloth_stayed_behind(newest)
            return " ".join(said)

        return lambda: ips._read_newest_unsloth() or "", warning

    if request.param == "sh":
        posix_sh = shutil.which("sh")
        if not posix_sh or sys.platform == "win32":
            pytest.skip("needs a POSIX shell")
        source = (ROOT / "install.sh").read_text(encoding = "utf-8")
        names = ("_read_newest_unsloth", "_warn_if_unsloth_stayed_behind")
        head = "set -eu\n" + "\n".join(
            re.search(rf"(?ms)^{n}\(\) \{{.*?^\}}", source).group(0) for n in names
        )
        head += f"\n_VENV_PY={shlex.quote(_python(tmp_path))}\n"
        head += 'C_WARN=""\nPACKAGE_NAME=unsloth\nsubstep() { printf "%s\\n" "$1"; }\n'

        def run(body):
            done = subprocess.run(
                [posix_sh, "-c", head + body], capture_output = True, text = True, timeout = 120
            )
            assert done.returncode == 0, done.stderr
            return " ".join(done.stdout.split())

        return (
            lambda: run('_read_newest_unsloth\necho "$_newest_unsloth"'),
            lambda installed, newest: run(
                f"_newest_unsloth={newest}\n_warn_if_unsloth_stayed_behind {installed}"
            ),
        )

    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        pytest.skip("PowerShell unavailable")
    source = (ROOT / "install.ps1").read_text(encoding = "utf-8")
    names = ("Get-NewestUnsloth", "Write-UnslothStayedBehind")
    head = '$ErrorActionPreference = "Stop"\n'
    head += "\n".join(
        re.search(rf"(?ms)^    function {n} \{{.*?^    \}}", source).group(0) for n in names
    )
    quote = lambda value: "'" + str(value).replace("'", "''") + "'"  # noqa: E731
    head += f"\n$VenvDir = {quote(_home(tmp_path))}\n$VenvPython = {quote(_python(tmp_path))}\n$script:UvExe = 'uv'\n"
    head += "$PackageName = 'unsloth'\n$StudioLocalInstall = $false\n"
    head += "function substep { param($Message, $Color); Write-Output $Message }\n"

    def run_ps(body):
        script = tmp_path / "run.ps1"
        script.write_text(head + body, encoding = "utf-8-sig")
        done = run_pwsh(
            [shell, "-NoProfile", "-File", str(script)], capture_output = True, text = True, timeout = 180
        )
        assert done.returncode == 0, done.stderr
        return " ".join(done.stdout.split())

    return (
        lambda: run_ps(
            "$before = $env:UV_HTTP_RETRIES\nWrite-Output (Get-NewestUnsloth)\n"
            "if ($env:UV_HTTP_RETRIES -ne $before) { throw 'UV_HTTP_RETRIES changed' }\n"
        ),
        lambda installed, newest: run_ps(
            f"Write-UnslothStayedBehind {quote(installed)} {quote(newest)}\n"
        ),
    )


def _release(index, version):
    _wheel(index, "unsloth", version, [f"unsloth-zoo>={version}"])
    _wheel(index, "unsloth-zoo", version)


def test_an_update_minutes_after_a_release_gets_it(index, installer, tmp_path):
    newest, _ = installer
    _release(index, OLD)
    _uv("pip", "install", "--python", _python(tmp_path), "unsloth-zoo")
    _release(index, NEW)
    assert _update(tmp_path) == OLD, "uv no longer reuses the old list, so this test proves nothing"
    assert newest() == NEW
    assert _update(tmp_path) == NEW


def test_without_a_network_nothing_is_read_and_nothing_fails(index, installer, monkeypatch):
    _release(index, OLD)
    monkeypatch.setenv("UV_OFFLINE", "1")
    assert installer[0]() == ""


def test_an_index_that_does_not_answer_is_left_after_8_seconds(index, installer, monkeypatch):
    _release(index, OLD)
    (index / "hang").touch()
    monkeypatch.setenv("UV_HTTP_TIMEOUT", "180")
    start = time.monotonic()
    assert installer[0]() == ""
    assert 5 < time.monotonic() - start < 30


def test_an_index_that_refuses_is_left_at_once(index, installer, monkeypatch):
    monkeypatch.setenv("UV_DEFAULT_INDEX", "http://127.0.0.1:9/simple")
    monkeypatch.setenv("UV_HTTP_RETRIES", "5")
    start = time.monotonic()
    assert installer[0]() == ""
    assert time.monotonic() - start < 12


def test_without_uv_nothing_fails(index, installer, monkeypatch, tmp_path):
    if sys.platform == "win32":
        monkeypatch.setenv("PATH", str(Path(os.environ["SystemRoot"]) / "System32"))
    else:
        for tool in ("sh", "pwsh", "powershell"):
            if shutil.which(tool):
                (tmp_path / tool).symlink_to(shutil.which(tool))
        monkeypatch.setenv("PATH", str(tmp_path))
    assert shutil.which("uv") is None
    assert installer[0]() == ""


@pytest.mark.parametrize(
    "installed, newest, told",
    [
        (OLD, NEW, True),
        ("2026.9.30", "2026.10.1", True),
        (NEW, NEW, False),
        ("2026.10.10", "2026.10.9", False),
    ],
)
def test_a_version_that_stayed_behind_is_named(index, installer, installed, newest, told):
    said = installer[1](installed, newest)
    if not told:
        assert said == ""
        return
    assert f"unsloth {newest} is out, but {installed} stays installed" in said
    assert "unsloth studio update" in said


@pytest.mark.parametrize(
    "path, read, install",
    [
        ("install.sh", "\n    _read_newest_unsloth\n", "\n    _relax_unsloth_floors_to_index\n"),
        (
            "install.ps1",
            "$_newestUnsloth = Get-NewestUnsloth",
            "$_floors = Resolve-UnslothFloorsForIndex",
        ),
        (
            "studio/install_python_stack.py",
            "newest_unsloth = _read_newest_unsloth()",
            '_progress("base packages',
        ),
    ],
)
def test_the_lists_are_read_before_anything_is_chosen(path, read, install):
    text = (ROOT / path).read_text(encoding = "utf-8")
    assert text.count(read) == 1
    assert text.index(read) < text.index(install)
