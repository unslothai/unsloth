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

"""An interrupted installer download continues where it stopped, also in a new process (#25759).

A real local server: what is under test is the Range / If-Range exchange and a body that is cut.
"""

import errno
import hashlib
import http.server
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
STUDIO = PACKAGE_ROOT / "studio"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, STUDIO / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


NODE = _load("studio_install_node_prebuilt_resume", "install_node_prebuilt.py")
LLAMA = _load("studio_install_llama_prebuilt_resume", "install_llama_prebuilt.py")
AUDIO = _load("studio_install_audio_cpp_prebuilt_resume", "install_audio_cpp_prebuilt.py")
CORE = sys.modules["prebuilt_core"]

MIB = 1024 * 1024
PAYLOAD = hashlib.shake_256(b"unsloth").digest(4 * MIB)
SHA = hashlib.sha256(PAYLOAD).hexdigest()
NAME = "app-b1-windows-x64-cuda13-older.zip"
TAG = "b1-mix-aaaaaaa"


class _Server:
    """Serves *body* with ranges. ``cuts[i]`` is where the body of request i ends early."""

    def __init__(
        self,
        body = PAYLOAD,
        cuts = (),
        etag = '"v1"',
        answer = None,
        hold = False,
    ) -> None:
        self.body, self.cuts, self.etag, self.answer, self.hold = (
            body,
            list(cuts),
            etag,
            answer,
            hold,
        )
        self.ranges: list = []
        self.if_ranges: list = []
        self.cut_sent = threading.Event()
        self.release = threading.Event()
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                asked = self.headers.get("Range")
                index = len(server.ranges)
                server.ranges.append(asked)
                server.if_ranges.append(self.headers.get("If-Range"))
                self.close_connection = True
                if server.answer is not None and server.answer(self, index, asked):
                    return
                start = int(re.fullmatch(r"bytes=(\d+)-", asked)[1]) if asked else 0
                if self.headers.get("If-Range") not in (None, server.etag):
                    start = 0
                size = len(server.body)
                if start >= size:
                    self.reply(416, b"", {"Content-Range": f"bytes */{size}"})
                    return
                end = server.cuts[index] if index < len(server.cuts) else None
                headers = {"ETag": server.etag} if server.etag else {}
                if start:
                    headers["Content-Range"] = f"bytes {start}-{size - 1}/{size}"
                self.reply(206 if start else 200, server.body[start:], headers, end and end - start)
                if end is not None:
                    server.cut_sent.set()
                    if server.hold:
                        server.release.wait(60)

            def reply(
                self,
                status,
                body,
                headers,
                send = None,
            ):
                self.send_response(status)
                for key, value in {"Content-Length": str(len(body)), **headers}.items():
                    if value is not None:
                        self.send_header(key, value)
                self.end_headers()
                try:
                    self.wfile.write(body[:send])
                    self.wfile.flush()
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/{NAME}"

    def __enter__(self):
        threading.Thread(target = self.httpd.serve_forever, daemon = True).start()
        return self

    def __exit__(self, *exc):
        self.release.set()
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture(autouse = True)
def _no_backoff(monkeypatch):
    monkeypatch.setattr(NODE, "sleep_backoff", lambda *a, **k: None)
    monkeypatch.setattr(CORE, "sleep_backoff", lambda *a, **k: None)


@pytest.fixture
def logs(monkeypatch):
    lines: list = []
    monkeypatch.setattr(LLAMA, "log", lines.append)
    return lines


def _destination(
    tmp_path,
    sha = SHA,
    tag = TAG,
    name = NAME,
):
    cache = CORE.DownloadCache(tmp_path / "llama.cpp", ".staging", lambda _m: None)
    cache.begin(tag)
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok = True)
    destination = cache.destination(name, sha, scratch)
    assert scratch not in destination.parents
    return destination


def _part(destination):
    return destination.with_name(destination.name + ".part")


def _leave_partial(
    url,
    destination,
    data,
    *,
    etag = '"v1"',
    total = len(PAYLOAD),
):
    """What a killed installer leaves."""
    _part(destination).write_bytes(data)
    info = {"url": url, "total": total, "validator": etag}
    _part(destination).with_name(_part(destination).name + ".json").write_text(json.dumps(info))


def _verified(
    srv,
    destination,
    sha = SHA,
):
    LLAMA.download_file_verified(srv.url, destination, expected_sha256 = sha, label = "archive")


# ── Within one process ──


@pytest.mark.parametrize("which", ["llama", "node"])
def test_a_cut_body_resumes_at_the_byte_it_stopped_at(tmp_path, which):
    module = {"llama": LLAMA, "node": NODE}[which]
    destination = tmp_path / NAME
    with _Server(cuts = [MIB + 7, 3 * MIB]) as srv:
        module.download_file(srv.url, destination)
    assert srv.ranges == [None, f"bytes={MIB + 7}-", f"bytes={3 * MIB}-"]
    assert srv.if_ranges == [None, '"v1"', '"v1"']
    assert destination.read_bytes() == PAYLOAD
    assert [p.name for p in tmp_path.iterdir()] == [NAME]


def test_a_bad_line_that_makes_progress_does_not_use_up_the_attempts(tmp_path):
    cuts = [(i + 1) * MIB // 2 for i in range(7)]
    with _Server(cuts = cuts) as srv:
        LLAMA.download_file(srv.url, tmp_path / NAME)
    assert (tmp_path / NAME).read_bytes() == PAYLOAD
    assert len(srv.ranges) == 8 > LLAMA.HTTP_FETCH_ATTEMPTS


def test_a_line_that_stands_still_does(tmp_path):
    with _Server(cuts = [MIB // 2] + [MIB // 2 + n for n in range(1, 50)]) as srv:
        with pytest.raises(CORE.TruncatedDownload):
            LLAMA.download_file(srv.url, tmp_path / NAME)
    assert len(srv.ranges) == LLAMA.HTTP_FETCH_ATTEMPTS
    assert list(tmp_path.iterdir()) == []


def test_without_a_validator_two_answers_are_joined_only_under_a_sha256(tmp_path):
    with _Server(cuts = [MIB], etag = None) as srv:
        LLAMA.download_file(srv.url, tmp_path / NAME)
        assert srv.ranges == [None, None]
    with _Server(cuts = [MIB], etag = None) as srv:
        _verified(srv, _destination(tmp_path))
        assert srv.ranges == [None, f"bytes={MIB}-"]
        assert srv.if_ranges == [None, None]


def test_a_stalled_transfer_resumes(tmp_path, monkeypatch, logs):
    real, calls = CORE.copy_response_body, []

    def stall_once(response, write, **kwargs):
        calls.append(kwargs["initial_bytes"])
        if len(calls) == 1:
            write(response.read(MIB))
            raise CORE.StalledDownload("download stalled")
        return real(response, write, **kwargs)

    monkeypatch.setattr(CORE, "copy_response_body", stall_once)
    with _Server() as srv:
        _verified(srv, _destination(tmp_path))
    assert srv.ranges == [None, f"bytes={MIB}-"]
    assert calls == [0, MIB]


# ── Answers that do not continue the file ──


def _ignores_range(handler, _index, _asked):
    handler.reply(200, PAYLOAD, {"ETag": '"v1"'})
    return True


def _foreign_start(handler, _index, asked):
    if asked:
        handler.reply(
            206, PAYLOAD[5:], {"Content-Range": f"bytes 5-{len(PAYLOAD) - 1}/{len(PAYLOAD)}"}
        )
    return bool(asked)


def _foreign_total(handler, _index, asked):
    if asked:
        handler.reply(206, b"x" * 10, {"Content-Range": f"bytes {MIB}-{MIB + 9}/{MIB + 10}"})
    return bool(asked)


def _foreign_etag(handler, _index, asked):
    if asked:
        span = f"bytes {MIB}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}"
        handler.reply(206, PAYLOAD[MIB:], {"Content-Range": span, "ETag": '"v2"'})
    return bool(asked)


def _no_content_range(handler, _index, asked):
    if asked:
        handler.reply(206, PAYLOAD[MIB:], {})
    return bool(asked)


def _compressed(handler, _index, asked):
    if asked:
        span = f"bytes {MIB}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}"
        handler.reply(206, PAYLOAD[MIB:], {"Content-Range": span, "Content-Encoding": "gzip"})
    return bool(asked)


def _refuses_ranges(handler, _index, asked):
    if asked:
        handler.reply(416, b"", {})
    return bool(asked)


def _bad_request(handler, _index, asked):
    if asked:
        handler.reply(400, b"", {})
    return bool(asked)


@pytest.mark.parametrize(
    ("answer", "requests"),
    [
        (_ignores_range, 1),
        (_foreign_start, 2),
        (_foreign_total, 2),
        (_foreign_etag, 2),
        (_no_content_range, 2),
        (_compressed, 2),
        (_refuses_ranges, 2),
        (_bad_request, 2),
    ],
)
def test_an_answer_that_does_not_continue_the_file_starts_it_again(tmp_path, answer, requests):
    destination = _destination(tmp_path)
    with _Server(answer = answer) as srv:
        _leave_partial(srv.url, destination, PAYLOAD[:MIB])
        _verified(srv, destination)
    assert srv.ranges == [f"bytes={MIB}-", None][:requests]
    assert destination.read_bytes() == PAYLOAD
    assert [p.name for p in destination.parent.iterdir()] == [NAME]


@pytest.mark.parametrize("status", [403, 404])
def test_a_refusal_that_is_not_about_the_range_keeps_the_part(tmp_path, status):
    def refuse(handler, index, _asked):
        if index < 2:
            handler.reply(status, b"", {})
        return index < 2

    destination = _destination(tmp_path)
    with _Server(answer = refuse) as srv:
        _leave_partial(srv.url, destination, PAYLOAD[:MIB])
        with pytest.raises(CORE.urllib.error.HTTPError):
            _verified(srv, destination)
        _verified(srv, destination)
    assert srv.ranges == [f"bytes={MIB}-", None, f"bytes={MIB}-"]
    assert destination.read_bytes() == PAYLOAD


def test_a_changed_file_is_sent_whole(tmp_path):
    destination = _destination(tmp_path)
    with _Server(etag = '"v2"') as srv:
        _leave_partial(srv.url, destination, b"old" * 1000, etag = '"v1"')
        _verified(srv, destination)
    assert srv.if_ranges == ['"v1"']
    assert destination.read_bytes() == PAYLOAD


@pytest.mark.parametrize("total", [len(PAYLOAD), None])
def test_a_complete_part_is_used_as_it_is(tmp_path, total):
    """size == total needs no request; with an unknown total the 416 says so."""
    destination = _destination(tmp_path)
    with _Server() as srv:
        _leave_partial(srv.url, destination, PAYLOAD, total = total)
        _verified(srv, destination)
    assert srv.ranges == ([] if total else [f"bytes={len(PAYLOAD)}-"])
    assert destination.read_bytes() == PAYLOAD


def test_a_part_longer_than_the_file_is_dropped(tmp_path):
    destination = _destination(tmp_path)
    with _Server() as srv:
        _leave_partial(srv.url, destination, PAYLOAD + b"more")
        _verified(srv, destination)
    assert srv.ranges == [None]


def test_no_content_length_still_resumes(tmp_path):
    def chunked_then_cut(handler, index, _asked):
        if index:
            return False
        handler.protocol_version = "HTTP/1.1"
        handler.reply(
            200, b"", {"Content-Length": None, "Transfer-Encoding": "chunked", "ETag": '"v1"'}
        )
        handler.wfile.write(b"%x\r\n" % MIB + PAYLOAD[:MIB] + b"\r\n")
        return True

    destination = _destination(tmp_path)
    with _Server(answer = chunked_then_cut) as srv:
        _verified(srv, destination)
    assert srv.ranges == [None, f"bytes={MIB}-"]
    assert destination.read_bytes() == PAYLOAD


def test_a_compressed_body_is_never_resumed(tmp_path):
    def gzip_cut(handler, index, _asked):
        if index:
            return False
        handler.reply(200, PAYLOAD, {"Content-Encoding": "gzip", "ETag": '"v1"'}, send = MIB)
        return True

    with _Server(answer = gzip_cut) as srv:
        _verified(srv, _destination(tmp_path))
    assert srv.ranges == [None, None]


# ── Checksums ──


def test_a_wrong_checksum_after_a_resume_downloads_once_more_from_zero(tmp_path, logs):
    destination = _destination(tmp_path)
    with _Server() as srv:
        _leave_partial(srv.url, destination, b"\0" * MIB)
        _verified(srv, destination)
    assert srv.ranges == [f"bytes={MIB}-", None]
    assert destination.read_bytes() == PAYLOAD
    assert not any("checksum mismatch" in line for line in logs), "counted against the release"


def test_a_release_with_a_wrong_checksum_still_fails(tmp_path):
    wrong = "0" * 64
    destination = _destination(tmp_path, sha = wrong)
    with _Server() as srv:
        _leave_partial(srv.url, destination, PAYLOAD[:MIB])
        with pytest.raises(CORE.PrebuiltFallback, match = "checksum mismatch after retry"):
            _verified(srv, destination, sha = wrong)
    assert srv.ranges == [f"bytes={MIB}-", None, None]
    assert list(destination.parent.iterdir()) == []


def test_a_verified_archive_is_reused_and_a_damaged_one_is_not(tmp_path):
    destination = _destination(tmp_path)
    with _Server() as srv:
        _verified(srv, destination)
        _verified(srv, destination)
        assert len(srv.ranges) == 1
        destination.write_bytes(b"damaged")
        _verified(srv, destination)
        assert srv.ranges == [None, None]
    assert destination.read_bytes() == PAYLOAD


def test_audio_cpp_archives_resume_and_are_reused(tmp_path):
    cache = CORE.DownloadCache(tmp_path / "audio.cpp", ".staging", lambda _m: None)
    cache.begin(TAG)
    (tmp_path / "scratch").mkdir()
    destination = cache.destination(NAME, SHA, tmp_path / "scratch")
    with _Server() as srv:
        _leave_partial(srv.url, destination, b"\0" * MIB)
        for _ in range(2):
            got, digest = AUDIO._fetch_asset(cache, tmp_path / "scratch", NAME, srv.url, SHA)
            assert (got, digest) == (destination, SHA)
    assert srv.ranges == [f"bytes={MIB}-", None]


# ── The files on disk ──


@pytest.mark.skipif(os.name == "nt", reason = "symlinks need a privilege on Windows")
@pytest.mark.parametrize("link", [os.symlink, os.link])
def test_a_planted_link_is_not_followed(tmp_path, link):
    victim = tmp_path / "victim"
    victim.write_bytes(PAYLOAD[:MIB])
    destination = _destination(tmp_path)
    with _Server() as srv:
        _leave_partial(srv.url, destination, b"")
        for path in (_part(destination), Path(str(_part(destination)) + ".json")):
            path.unlink()
            link(victim, path)
        _verified(srv, destination)
    assert srv.ranges == [None]
    assert victim.read_bytes() == PAYLOAD[:MIB]
    assert destination.read_bytes() == PAYLOAD and not destination.is_symlink()


@pytest.mark.skipif(os.name == "nt", reason = "symlinks need a privilege on Windows")
def test_a_linked_cache_folder_is_refused(tmp_path):
    elsewhere, scratch = tmp_path / "elsewhere", tmp_path / "scratch"
    (elsewhere / "keep").mkdir(parents = True)
    scratch.mkdir()
    (tmp_path / ".staging").mkdir()
    (tmp_path / ".staging" / "llama.cpp.downloads").symlink_to(elsewhere)
    cache = CORE.DownloadCache(tmp_path / "llama.cpp", ".staging", lambda _m: None)
    cache.begin(TAG)
    assert cache.destination(NAME, SHA, scratch) == scratch / NAME
    cache.finish()
    cache.close()
    assert (elsewhere / "keep").is_dir()


@pytest.mark.skipif(os.name == "nt", reason = "POSIX modes")
def test_only_the_user_can_read_the_cache(tmp_path):
    folder = _destination(tmp_path).parent
    for path in (folder, folder.parent, folder.parent.parent):
        assert path.stat().st_mode & 0o777 == 0o700


def test_an_archive_without_a_digest_is_not_kept(tmp_path):
    cache = CORE.DownloadCache(tmp_path / "llama.cpp", ".staging", lambda _m: None)
    cache.begin(TAG)
    for name, sha in ((NAME, None), ("../" + NAME, SHA)):
        assert cache.destination(name, sha, tmp_path) == tmp_path / name


def test_other_releases_and_old_parts_are_cleaned_up(tmp_path):
    old = _destination(tmp_path, tag = "b0-mix-old")
    _part(old).write_bytes(b"x")
    current = _destination(tmp_path)
    assert not old.exists() and not old.parent.parent.exists()
    _part(current).write_bytes(b"x")

    def open_and_close():
        CORE.DownloadCache(tmp_path / "llama.cpp", ".staging", lambda _m: None).close()

    open_and_close()
    assert _part(current).exists()
    week_ago = time.time() - CORE.DOWNLOAD_CACHE_MAX_AGE_SECONDS - 60
    for path in (_part(current), current.parent, current.parent.parent):
        os.utime(path, (week_ago, week_ago))
    open_and_close()
    assert not (tmp_path / ".staging").exists()


def test_a_walk_back_keeps_only_the_unfinished_download_of_the_newer_release(tmp_path):
    cache = CORE.DownloadCache(tmp_path / "llama.cpp", ".staging", lambda _m: None)
    newer = {}
    for tag, suffix in (("b3", ".part"), ("b2", "")):
        cache.begin(tag)
        newer[tag] = cache.destination(NAME, SHA, tmp_path)
        newer[tag].with_name(NAME + suffix).write_bytes(b"x")
    cache.begin("b1")
    installed = cache.destination(NAME, SHA, tmp_path)
    installed.write_bytes(b"x")
    cache.finish()
    cache.close()
    assert [p.name for p in cache.path.iterdir()] == ["b3"]
    assert _part(newer["b3"]).exists()


def test_a_full_disk_drops_the_part(tmp_path, monkeypatch):
    destination = _destination(tmp_path)

    def full(response, write, **_kwargs):
        write(response.read(MIB))
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(CORE, "copy_response_body", full)
    with _Server() as srv, pytest.raises(OSError, match = "No space left"):
        _verified(srv, destination)
    assert list(destination.parent.iterdir()) == []


def test_the_scratch_volume_is_used_when_the_install_volume_is_nearly_full(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    free = {True: 100 * 1024**3, False: 1024**3}
    monkeypatch.setattr(
        CORE.shutil, "disk_usage", lambda p: type("U", (), {"free": free[Path(p) == scratch]})
    )
    cache = CORE.DownloadCache(tmp_path / "llama.cpp", ".staging", lambda _m: None)
    cache.begin(TAG)
    assert cache.destination(NAME, SHA, scratch) == scratch / NAME


# ── Progress ──


def test_progress_after_a_resume_counts_the_whole_file_but_only_the_new_speed(monkeypatch, capsys):
    monkeypatch.setenv("UNSLOTH_PROGRESS_PERCENT_STEP", "5")
    clock = [100.0]
    monkeypatch.setattr(CORE.time, "monotonic", lambda: clock[0])
    progress = CORE.DownloadProgress("Downloading x", 100 * MIB, initial_bytes = 75 * MIB)
    progress.is_tty, progress.stream = False, sys.stderr
    clock[0] += 5
    progress.update(80 * MIB)
    # The updater reads the percent from this line (update_flow.PROGRESS_LINE_RE).
    assert capsys.readouterr().err == "Downloading x:  80.0% (80.0 MiB/100.0 MiB) at 1.0 MiB/s\n"


# ── Whole installer runs ──

DRIVER = """
import shutil, sys, types
from pathlib import Path
studio, install_dir, url, sha, name = sys.argv[1:]
sys.path.insert(0, studio)
import install_llama_prebuilt as M
assert Path(M.__file__).parent == Path(studio)
windows = sys.platform == "win32"
host = types.SimpleNamespace(is_windows = windows, is_macos = False, is_linux = not windows,
                             system = "Test", machine = "x64")
choice = M.AssetChoice(repo = "unslothai/llama.cpp", tag = "b1", name = name, url = url,
                       source_label = "published", expected_sha256 = sha,
                       install_kind = "windows-cpu" if windows else "linux-cpu")
plan = M.InstallReleasePlan(requested_tag = "latest", llama_tag = "b1", release_tag = "b1-mix-aaaaaaa",
                            attempts = [choice],
                            approved_checksums = types.SimpleNamespace(ggml_tree = None))
route = types.SimpleNamespace(host = host, backend = "auto", published_repo = "unslothai/llama.cpp",
                              published_release_tag = "")
M.route_backend_request = lambda **_k: route
M.existing_install_current_without_plan = lambda *_a, **_k: False
M.select_backend_install = lambda **_k: M.BackendSelection(
    backend = "auto", host = host, published_repo = "unslothai/llama.cpp", published_release_tag = "",
    requested_tag = "latest", release_plans = [plan], persist_llama_backend = None,
    persist_rocm_gfx = None)
M.existing_install_matches_plan = lambda d, *_a, **_k: (d / "build").is_dir()
M.diffusion_visual_server_backfill_needed = lambda *_a, **_k: False
M.prebuilt_needs_functional_validation = lambda *_a, **_k: False
for noop in ("sync_marker_selection", "ensure_fit_params_executable", "ensure_converter_scripts",
             "ensure_diffusion_visual_server", "record_visual_server_absence"):
    setattr(M, noop, lambda *_a, **_k: None)

def validate(attempts, host, install_dir, work_dir, *_a, **_k):
    staging = M.create_install_staging_dir(install_dir)
    M.install_from_archives(attempts[0], host, staging, work_dir)
    return attempts[0], staging, False

M.validate_prebuilt_attempts = validate
M.activate_install_tree = lambda staging, target, _h: shutil.move(str(staging), str(target))
M.install_prebuilt(Path(install_dir), "latest", "unslothai/llama.cpp", "")
"""


def _bundle():
    """A small real archive for this system; the padding does not compress."""
    raw, padding = io.BytesIO(), PAYLOAD
    if os.name == "nt":
        name = "app-b1-windows-x64-cpu.zip"
        with zipfile.ZipFile(raw, "w") as archive:
            for member in ("llama-server.exe", "llama-quantize.exe", "llama.dll"):
                archive.writestr(member, padding)
    else:
        name = "app-b1-linux-x64-cpu.tar.gz"
        with tarfile.open(fileobj = raw, mode = "w:gz") as archive:
            for member in ("llama-server", "llama-quantize", "libllama.so"):
                info = tarfile.TarInfo(member)
                info.size, info.mode = len(padding), 0o755
                archive.addfile(info, io.BytesIO(padding))
    return name, raw.getvalue()


def _start(tmp_path, srv, name, body):
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER, encoding = "utf-8")
    sha = hashlib.sha256(body).hexdigest()
    root = tmp_path / "home with space"
    root.mkdir(exist_ok = True)
    return subprocess.Popen(
        [sys.executable, str(driver), str(STUDIO), str(root / "llama.cpp"), srv.url, sha, name],
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        text = True,
    )


def _installed(tmp_path):
    root = tmp_path / "home with space"
    sub = "Release/llama-server.exe" if os.name == "nt" else "llama-server"
    assert (root / "llama.cpp" / "build" / "bin" / sub).read_bytes() == PAYLOAD
    left = [p for p in root.rglob("*") if p.suffix in (".part", ".zip", ".gz", ".json")]
    assert left == [] and not (root / ".staging").exists()


def test_a_killed_installer_resumes_in_a_new_process(tmp_path):
    name, body = _bundle()
    half = len(body) // 2
    with _Server(body = body, cuts = [half], hold = True) as srv:
        first = _start(tmp_path, srv, name, body)
        try:
            assert srv.cut_sent.wait(120), "the first installer never asked for the archive"
            time.sleep(1.5)
        finally:
            first.kill()
            first.communicate()
        srv.release.set()
        second = _start(tmp_path, srv, name, body)
        out, _ = second.communicate(timeout = 240)
    assert second.returncode == 0, out
    assert len(srv.ranges) == 2
    assert srv.ranges[1] is not None, "the second run started again from byte 0"
    resumed_at = int(re.fullmatch(r"bytes=(\d+)-", srv.ranges[1])[1])
    assert half // 2 < resumed_at <= half
    assert f"resuming {name} from byte {resumed_at} of {len(body)}" in out
    _installed(tmp_path)


def test_two_installers_at_once_share_one_download(tmp_path):
    name, body = _bundle()
    with _Server(body = body, cuts = [len(body) // 2], hold = True) as srv:
        first = _start(tmp_path, srv, name, body)
        assert srv.cut_sent.wait(120)
        second = _start(tmp_path, srv, name, body)
        time.sleep(3)
        assert len(srv.ranges) == 1, "the second installer did not wait for the first"
        srv.release.set()
        outs = [p.communicate(timeout = 240)[0] for p in (first, second)]
    assert [first.returncode, second.returncode] == [0, 0], outs
    assert srv.ranges == [None, f"bytes={len(body) // 2}-"]
    _installed(tmp_path)
