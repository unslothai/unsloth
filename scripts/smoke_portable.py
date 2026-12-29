#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Uses a portable archive the way a person without internet would, then updates it from a file.

    python scripts/smoke_portable.py <archive> --model tiny.gguf [--window]

The caller cuts the network (see release-portable.yml). Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import contextmanager
from pathlib import Path

from build_portable import make_disk_image

WINDOWS = os.name == "nt"
PORT = 8963
SIGNED_IN = re.compile(r'"request_completed".*"/api/chat/.*"status_code": 200')


def check(condition: object, text: str) -> None:
    print(("ok    " if condition else "FAIL  ") + text, flush = True)
    if not condition:
        raise SystemExit(1)


@contextmanager
def mounted(image: Path):
    with tempfile.TemporaryDirectory() as point:
        attach = ["hdiutil", "attach", "-nobrowse", "-readonly", "-mountpoint", point, image]
        subprocess.run(attach, check = True, stdout = subprocess.DEVNULL)
        try:
            yield Path(point)
        finally:
            subprocess.run(["hdiutil", "detach", "-force", point], stdout = subprocess.DEVNULL)


def unpack(archive: Path, folder: Path) -> Path:
    if archive.suffix == ".dmg":
        with mounted(archive) as image:
            (top,) = (path for path in image.iterdir() if (path / "app").is_dir())
            return Path(shutil.copytree(top, folder / top.name, symlinks = True))
    folder.mkdir(parents = True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as source:
            source.extractall(folder)
    else:
        with tarfile.open(archive) as source:
            source.extractall(folder, filter = "tar")
    return next(folder.iterdir())


def next_version(archive: Path, target: Path) -> str:
    """The same build under a higher version, which is enough to test the updater."""

    def rename(path: str) -> str:
        return path.replace(old, new, 1)

    def content(path: str, data: bytes) -> bytes:
        if path.endswith("/app/current.txt"):
            return new.removeprefix("/app/").encode()
        return json.dumps(json.loads(data) | {"version": "99.0.0"}).encode()

    def changes(path: str) -> bool:
        return path.endswith(("/app/current.txt", f"{old}/portable.json"))

    if archive.suffix == ".dmg":
        with tempfile.TemporaryDirectory() as folder:
            app = unpack(archive, Path(folder)) / "app"
            old = app / (app / "current.txt").read_text().strip()
            new = f"99.0.0-{old.name.rsplit('-', 1)[1]}"
            marker = old / "portable.json"
            marker.write_bytes(content("portable.json", marker.read_bytes()))
            (app / "current.txt").write_text(new)
            old.rename(app / new)
            # The quickest format: only the update reads this one.
            make_disk_image(Path(folder), target, "-format", "UDZO")
        return new
    if archive.suffix == ".zip":
        with (
            zipfile.ZipFile(archive) as source,
            zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel = 1) as copy,
        ):
            current = next(n for n in source.namelist() if n.endswith("app/current.txt"))
            old = f"/app/{source.read(current).decode().strip()}"
            new = f"/app/99.0.0-{old.rsplit('-', 1)[1]}"
            for member in source.infolist():
                data = source.read(member)
                if changes(member.filename):
                    data = content(member.filename, data)
                member.filename = rename(member.filename)
                copy.writestr(member, data, zipfile.ZIP_DEFLATED, 1)
    else:
        import io
        with tarfile.open(archive) as source, tarfile.open(target, "w:gz", compresslevel = 1) as copy:
            members = source.getmembers()
            current = next(m for m in members if m.name.endswith("app/current.txt"))
            old = f"/app/{source.extractfile(current).read().decode().strip()}"
            new = f"/app/99.0.0-{old.rsplit('-', 1)[1]}"
            for member in members:
                data = source.extractfile(member) if member.isreg() else None
                if changes(member.name):
                    changed = content(member.name, data.read())
                    member.size, data = len(changed), io.BytesIO(changed)
                member.name = rename(member.name)
                # The header of a long path wins over the name.
                member.pax_headers = {}
                copy.addfile(member, data)
    return new.removeprefix("/app/")


class Portable:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.token = ""

    def build(self) -> Path:
        return self.root / "app" / (self.root / "app" / "current.txt").read_text().strip()

    def command(self, *arguments: str) -> list[str]:
        if not arguments and WINDOWS:
            return [str(self.root / "Unsloth.exe")]
        if not arguments and sys.platform == "darwin":
            return [str(self.root / "Unsloth.app" / "Contents" / "MacOS" / "Unsloth")]
        if WINDOWS:
            return ["cmd", "/c", str(self.root / "unsloth-cli.bat"), *arguments]
        return [str(self.root / "unsloth"), *arguments]

    def run(self, *arguments: str) -> subprocess.CompletedProcess:
        result = subprocess.run(
            self.command(*arguments), capture_output = True, text = True, encoding = "utf-8",
            errors = "replace", stdin = subprocess.DEVNULL,
        )  # fmt: skip
        print("      " + "\n      ".join((result.stdout + result.stderr).strip().splitlines()[-4:]))
        return result

    def call(
        self,
        path: str,
        body: object = None,
        headers: dict | None = None,
        port: int = PORT,
    ):
        headers = {"Authorization": f"Bearer {self.token}"} | (headers or {}) if self.token else {}
        data = None
        if body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, headers)
        try:
            with urllib.request.urlopen(request, timeout = 300) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            print(error.read().decode("utf-8", "replace")[:2000])
            for log in sorted((self.root / "data/studio/logs/llama-server").glob("*"))[-2:]:
                print(f"--- {log.name}", log.read_text("utf-8", "replace")[-3000:], sep = "\n")
            return check(False, f"{path} answers")

    def secret(self) -> str:
        return (self.root / "data/studio/auth/.desktop_secret").read_text().strip()

    def start(self) -> None:
        self.token = ""
        self.log = open(self.root.parent / "server.log", "ab")
        self.server = subprocess.Popen(
            self.command("studio", "-H", "127.0.0.1", "-p", str(PORT)),
            stdin = subprocess.DEVNULL, stdout = self.log, stderr = subprocess.STDOUT,
        )  # fmt: skip
        started = time.monotonic()
        while True:
            try:
                self.call("/api/health")
                break
            except OSError:
                late = time.monotonic() - started > 300
                if late or self.server.poll() is not None:
                    print((self.root.parent / "server.log").read_text("utf-8", "replace")[-6000:])
                    check(False, "the server starts")
                time.sleep(0.5)
        check(True, f"the server starts ({time.monotonic() - started:.0f} s)")
        check(
            self.run("studio", "provision-desktop-auth").returncode == 0, "the window can sign in"
        )
        self.token = self.call("/api/auth/desktop-login", {"secret": self.secret()})["access_token"]

    def stop(self) -> None:
        self.call("/api/desktop/shutdown", {}, {"X-Desktop-Secret": self.secret()})
        check(self.server.wait(60) == 0, "the server stops")
        self.log.close()


def open_window(portable: Portable) -> dict:
    """The page asks for its chats once it is open and signed in, which the server's log shows."""
    studio = portable.root / "data" / "studio"
    known = {path: path.stat().st_size for path in (studio / "logs").glob("*.log")}
    owner = studio / "run" / "desktop_backend.json"
    owner.unlink(missing_ok = True)
    output = portable.root.parent / "window.log"
    with open(output, "wb") as log:
        process = subprocess.Popen(
            portable.command(), stdin = subprocess.DEVNULL, stdout = log, stderr = subprocess.STDOUT
        )
    text, signed_in = "", None
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline and not signed_in and not process.poll():
        time.sleep(1)
        text = "".join(
            path.read_bytes()[known.get(path, 0) :].decode("utf-8", "replace")
            for path in (studio / "logs").glob("*.log")
        )
        signed_in = SIGNED_IN.search(text)
    if not signed_in:
        print(text[-3000:])
        for path in (output, studio / "tauri.log"):
            if path.is_file():
                print(f"--- {path.name}", path.read_text("utf-8", "replace")[-3000:], sep = "\n")
    check(signed_in, "the window opens and signs in")
    return json.loads(owner.read_text(encoding = "utf-8"))


def running(pid: int) -> bool:
    if WINDOWS:
        found = subprocess.check_output(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"])
        return f'"{pid}"'.encode() in found
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], stdout = subprocess.PIPE).stdout
    # Z: it has ended, and this script has not collected it.
    return bool(state.strip()) and not state.strip().startswith(b"Z")


def close_window(record: dict, killed: bool = True) -> None:
    # The app itself: the launcher has ended by now.
    killed = killed or WINDOWS
    if WINDOWS:
        subprocess.run(["taskkill", "/F", "/PID", str(record["app_pid"])], check = True)
    else:
        os.kill(record["app_pid"], signal.SIGKILL if killed else signal.SIGTERM)
    stops = f"the server stops with a window that was {'killed' if killed else 'closed'}"
    # The server deletes its temporary files after it stops answering.
    deadline = time.monotonic() + 60
    while any(running(record[pid]) for pid in ("app_pid", "backend_pid")):
        if time.monotonic() > deadline:
            check(False, stops)
        time.sleep(0.5)
    check(True, stops)


def two_copies(portable: Portable) -> None:
    """A copy has the install id, the secret and the server record of the original."""
    copy = Portable(portable.root.parent / "copy")
    shutil.copytree(portable.root, copy.root, symlinks = True)
    records = [open_window(folder) for folder in (portable, copy)]
    for folder, record in zip((portable, copy), records):
        folder.call("/api/health", port = record["port"])
    check(records[0]["port"] != records[1]["port"], "a copy opens its own window and server")
    for record in records:
        close_window(record, killed = False)
    shutil.rmtree(copy.root)


def browser(portable: Portable) -> None:
    """Windows without WebView2, which this variable hides from the app."""
    empty = portable.root.parent / "no webview"
    empty.mkdir()
    hidden = {**os.environ, "WEBVIEW2_BROWSER_EXECUTABLE_FOLDER": str(empty)}
    subprocess.run(portable.command(), env = hidden, stdin = subprocess.DEVNULL, check = True)
    page = b""
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline and not page:
        time.sleep(1)
        try:
            page = urllib.request.urlopen("http://127.0.0.1:8888/", timeout = 30).read()
        except OSError:
            pass
    check(b"<html" in page.lower(), "without WebView2, the app is served to the browser")
    find = "(Get-NetTCPConnection -State Listen -LocalPort 8888).OwningProcess"
    server = subprocess.check_output(["powershell", "-NoProfile", "-Command", find], text = True)
    subprocess.run(["taskkill", "/F", "/T", "/PID", server.split()[0]], check = True)


def files(folder: Path) -> set[str]:
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*")}


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    parser.add_argument("archive", type = Path)
    parser.add_argument("--model", type = Path, required = True)
    parser.add_argument("--allow-network", action = "store_true")
    parser.add_argument("--window", action = "store_true")
    args = parser.parse_args()
    archive, model = args.archive.resolve(), args.model.resolve()

    work = Path(tempfile.mkdtemp(prefix = "portable-smoke-")).resolve()
    home = work / "home"
    for name in ("AppData/Local", "AppData/Roaming"):
        (home / name).mkdir(parents = True)
    # A normal install on the same computer, which a portable build must leave alone.
    for name in (
        ".unsloth/studio/studio.db",
        "studio_sandbox/session/file",
        ".cache/huggingface/token",
    ):
        (home / name).parent.mkdir(parents = True, exist_ok = True)
        (home / name).write_text("belongs to another install")
    # Every Mac has it.
    (home / "Library" / "Application Support").mkdir(parents = True)
    before = files(home)
    os.environ.update(
        HOME = str(home), USERPROFILE = str(home), LOCALAPPDATA = str(home / "AppData" / "Local"),
        APPDATA = str(home / "AppData" / "Roaming"), UNSLOTH_HOME = str(home / ".unsloth"),
        PYTHONPATH = str(home), HF_HOME = str(home / ".cache" / "huggingface"),
    )  # fmt: skip
    for name in ("PYTHONHOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "pythonLocation"):
        os.environ.pop(name, None)

    try:
        urllib.request.urlopen("https://github.com", timeout = 10)
        check(args.allow_network, "this computer is offline")
    except OSError:
        print("ok    this computer is offline", flush = True)

    portable = Portable(unpack(archive, work / "Unslöth földer"))
    build = portable.build()
    shipped = files(build)
    portable.start()
    source = portable.call("/api/studio/install-source")["install_source"]
    check(source == "portable", f"it knows that it is portable ({source})")
    portable.call("/api/inference/load", {"model_path": str(model), "max_seq_length": 256})
    name = portable.call("/api/inference/status")["active_model"]
    question = {"model": name, "messages": [{"role": "user", "content": "Once"}], "max_tokens": 8}
    answer = portable.call("/v1/chat/completions", question)
    check(answer["usage"]["completion_tokens"] > 0, "a model answers")
    thread = {
        "id": "smoke",
        "title": "Kept",
        "modelType": "base",
        "modelId": str(model),
        "archived": False,
    }
    portable.call("/api/chat/threads", thread | {"createdAt": 1})
    portable.stop()
    check(portable.run("studio", "verify-install").returncode == 0, "the install is complete")

    if args.window:
        close_window(open_window(portable))
        two_copies(portable)

    newer = work / {".zip": "newer.zip", ".dmg": "newer.dmg"}.get(archive.suffix, "newer.tar.gz")
    version = next_version(archive, newer)
    check(
        portable.run("studio", "update", "--from", str(newer)).returncode == 0,
        "the update installs",
    )
    check(portable.build().name == version, f"{version} is selected")
    portable.start()
    threads = portable.call("/api/chat/threads")
    titles = [
        row["title"] for row in (threads["threads"] if isinstance(threads, dict) else threads)
    ]
    check(titles == ["Kept"], f"the chat is still there after the update: {titles}")
    portable.stop()
    check(portable.run("studio", "update", "--rollback").returncode == 0, "the rollback works")
    check(portable.build() == build, f"{build.name} is selected again")

    # The font library of Ubuntu 22.04 marks every font folder that it reads.
    changed = sorted(name for name in files(build) ^ shipped if not name.endswith("/fonts/.uuid"))
    check(not changed, f"nothing was written into the build's own folder: {changed[:20]}")
    # Services of the computer: Windows PowerShell, which the server asks for the hardware, and the
    # accessibility bus of a Linux desktop.
    others = ("AppData/Local/Microsoft/Windows/PowerShell/", ".config/glib-2.0/settings/")
    added = [
        name for name in sorted(files(home) - before)
        if not any(f"{name}/".startswith(own) or own.startswith(f"{name}/") for own in others)
    ]  # fmt: skip
    check(not added, f"nothing was written to the home folder: {added[:20]}")
    # Last, because the browser of the computer keeps files in the home folder.
    if args.window and WINDOWS:
        browser(portable)
    shutil.rmtree(work, ignore_errors = True)


if __name__ == "__main__":
    main()
