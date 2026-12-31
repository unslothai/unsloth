# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The small sd.cpp package that runs on llama.cpp's ggml files, from a local release server."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import http.server
import json
import os
import shutil
import sys
import threading
import types
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import install_sd_cpp_prebuilt as M  # noqa: E402
import install_whisper_prebuilt as W  # noqa: E402
from core.inference import sd_cpp_backend, sd_cpp_engine  # noqa: E402

TAG = M.DEFAULT_TAG
TREE = "678ce19d17afffbb20abce2c5fe042a8cb8c6987"
OTHER_TREE = "1" * 40
SLIM_TAG = f"{TAG}-slim-{TREE[:12]}"
LINUX_LIBS = ("libggml-base.so.0", "libggml.so.0", "libggml-cuda.so")
WINDOWS_LIBS = ("ggml-base.dll", "ggml.dll", "ggml-cuda.dll")
DEVICES = "CUDA0\tNVIDIA GeForce RTX 4090\nCPU\tAMD Ryzen 9\n"


class Cancelled(Exception):
    pass


class Host:
    def __init__(self, monkeypatch, tmp_path):
        self.monkeypatch = monkeypatch
        self.home = tmp_path / "home"
        self.root = self.home / "stable-diffusion.cpp"
        self.served = tmp_path / "served"
        self.served.mkdir()
        self.requests: list[str] = []
        self.sms = ["89"]
        self.devices = DEVICES
        self.libs, self.system = LINUX_LIBS, "Linux"
        host = self

        class Handler(http.server.SimpleHTTPRequestHandler):
            def do_GET(self):
                host.requests.append(self.path)
                super().do_GET()

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), functools.partial(Handler, directory = str(self.served))
        )
        threading.Thread(target = self.server.serve_forever, args = (0.02,), daemon = True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        for name in (
            "UNSLOTH_SD_CPP_REPO",
            "UNSLOTH_SD_CPP_TAG",
            "UNSLOTH_SD_CPP_CUDA_SMS",
            "UNSLOTH_SD_CPP_PACKAGE",
            "UNSLOTH_LLAMA_CPP_PATH",
            "UNSLOTH_HOME",
        ):
            monkeypatch.delenv(name, raising = False)
        monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(self.home))
        monkeypatch.setattr(M.platform, "system", lambda: self.system)
        monkeypatch.setattr(M.platform, "machine", lambda: "x86_64")
        monkeypatch.setattr(M, "_DOWNLOAD_ATTEMPTS", 1)
        monkeypatch.setattr(M, "_fetch_release", lambda *a, **k: self.release)
        monkeypatch.setattr(
            M._core, "release_asset_download_url", lambda r, tag, name: f"{self.url}/{tag}/{name}"
        )
        monkeypatch.setattr(M, "host_cuda_sms", lambda: (list(self.sms), list(self.sms)))
        monkeypatch.setattr(M, "_detected_host", lambda: None)
        monkeypatch.setattr(W, "host_from_llama", lambda _host: self.info())
        monkeypatch.setattr(M, "_studio_env", lambda binary: {})
        monkeypatch.setattr(M, "_run_probe", self.probe)
        monkeypatch.setattr(M, "verify_install_enabled", lambda: False)
        self.new_process()
        self.llama_cpp()
        self.publish_full("cuda13")
        self.publish_full("vulkan", keep = True)

    def new_process(self):
        self.requests.clear()
        self.monkeypatch.setattr(M, "_SLIM_MANIFESTS", {})
        self.monkeypatch.setattr(M, "_REFUSED_SLIM", {})
        for memo in ("ACCELERATOR", "SHIPS_SERVER", "PIN", "CUDA_SMS"):
            self.monkeypatch.setattr(M, f"_INSTALLED_{memo}_MEMO", {})

    def info(self):
        windows = self.system == "Windows"
        return W.HostInfo(
            self.system, "x86_64", self.system.lower(), "x64", ".zip", windows, False, False
        )

    def probe(
        self,
        binary,
        arg,
        env,
        timeout = 30.0,
    ):
        text = Path(binary).read_text()
        out = self.devices if arg == "--list-devices" else ""
        if text.startswith("broken"):
            out = "error while loading shared libraries: libcudart.so.13: cannot open"
        return types.SimpleNamespace(returncode = 0, stdout = out, stderr = "")

    def llama_cpp(
        self,
        tree = TREE,
        line = "cuda13",
        tag = "b13749",
        text = "llama ",
        **marker,
    ):
        """As the update does it: a new folder takes the place of the old one."""
        root = self.home / "llama.cpp"
        shutil.rmtree(root, ignore_errors = True)
        self.llama = root / "build" / "bin"
        if os.name == "nt":
            self.llama = self.llama / "Release"
        self.llama.mkdir(parents = True)
        for name in (*self.libs, "libggml-cpu-zen4.so", "ggml-cpu-zen4.dll", "libllama.so.0"):
            (self.llama / name).write_text(text + name)
        marker = {"release_tag": tag, "ggml_tree": tree, "runtime_line": line, **marker}
        (root / "UNSLOTH_PREBUILT_INFO.json").write_text(json.dumps(marker))

    def _zip(self, tag, name, files):
        path = self.served / tag / name
        path.parent.mkdir(exist_ok = True)
        with zipfile.ZipFile(path, "w") as zf:
            for file, text in files.items():
                zf.writestr(f"sd/{file}", text)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def publish_full(
        self,
        what,
        keep = False,
    ):
        linux = self.system == "Linux"
        where = "Linux-Ubuntu-22.04-x86_64" if linux else "win"
        name = f"sd-{TAG}-bin-{where}-{what}{'' if linux else '-x64'}.zip"
        cli, server = M._binary_names()
        files = {cli: "full " + what, server: "full " + what, "LICENSE": "ours"}
        module = f"libggml-{what[:4]}.so" if linux else f"ggml-{what[:4]}.dll"
        files.update({lib: f"full {what} {lib}" for lib in (*self.libs[:2], module)})
        digest = self._zip(TAG, name, files)
        asset = {
            "name": name,
            "browser_download_url": f"{self.url}/{TAG}/{name}",
            "digest": f"sha256:{digest}",
        }
        old = self.release["assets"] if keep else []
        self.release = {"tag_name": TAG, "assets": [*old, asset]}

    def publish_slim(
        self,
        tree = TREE,
        text = "slim",
        ends = "Linux-Ubuntu-22.04-x86_64-cuda13",
        **row,
    ):
        cli, server = M._binary_names()
        own_cpu = "libggml-cpu-zen4.so" if self.system == "Linux" else "ggml-cpu-zen4.dll"
        tag = f"{TAG}-slim-{tree[:12]}"
        name = f"sd-{TAG}-bin-{ends}-slim.zip"
        files = {cli: text, server: text, own_cpu: "own cpu", "LICENSE": "ours"}
        digest = self._zip(tag, name, files)
        row = {
            "name": name,
            "sha256": digest,
            "install_kind": "slim",
            "os": self.system.lower(),
            "arch": "x64",
            "runtime_line": "cuda13",
            "requires_ggml_tree": tree,
            "requires_llama_tag": "b13749",
            "requires_ggml_sonames": list(self.libs[:2]),
            "fast_sms": ["89", "100"],
            **row,
        }
        (self.served / tag / M.SD_MANIFEST_ASSET).write_text(json.dumps({"assets": [row]}))

    def install(
        self,
        accelerator = "cuda",
        **kw,
    ):
        self.new_process()
        return M.install(install_dir = self.root, accelerator = accelerator, cuda_major = "13", **kw)

    @property
    def record(self):
        return M.read_install_record(self.root)

    @property
    def kind(self):
        return self.record.get("install_kind", "full")

    def asked(self, word):
        return [r for r in self.requests if word in r]

    def tree(self):
        return {
            p.relative_to(self.home).as_posix(): (p.read_bytes() if p.is_file() else None)
            for p in self.home.rglob("*")
            if "llama.cpp" not in p.parts
        }

    def bin(self, name):
        return self.root / "sd" / name


@pytest.fixture
def host(monkeypatch, tmp_path):
    host = Host(monkeypatch, tmp_path)
    yield host
    host.server.shutdown()
    host.server.server_close()


def test_the_small_package_runs_on_the_files_of_llama_cpp(host):
    cpu = ("libggml-cpu-zen4.so", "ggml-cpu-zen4.dll")
    host.publish_slim(requires_ggml_sonames = [*LINUX_LIBS[:2], *cpu])
    cli = host.install()
    assert cli == host.bin(M._binary_names()[0]) and cli.read_text() == "slim"
    for name in LINUX_LIBS:
        assert host.bin(name).samefile(host.llama / name)
    assert host.bin("libggml-cpu-zen4.so").read_text() == "own cpu"
    assert not host.bin("libllama.so.0").exists() and not host.bin("ggml-cpu-zen4.dll").exists()
    record = host.record
    assert (record["install_kind"], record["tag"], record["slim_release_tag"]) == (
        "slim",
        TAG,
        SLIM_TAG,
    )
    assert (record["requires_ggml_tree"], record["llama_release_tag"]) == (TREE, "b13749")
    assert record["linked_libraries"] == sorted(LINUX_LIBS)
    assert record["cuda_sms"] == ["89", "100"] and record["ships_server"] is True
    assert (host.root / M.OWNERSHIP_MARKER).is_file()
    assert host.asked("cuda13.zip") == [], "the full package is not downloaded"
    assert not M.install_is_stale(host.root)
    assert [p.name for p in host.home.iterdir() if p.name.startswith(".")] == []


def test_studio_finds_the_small_package_and_gives_it_the_cuda_runtime(host):
    host.publish_slim()
    cli = host.install()
    assert sd_cpp_engine.find_sd_cpp_binary() == str(cli)
    assert sd_cpp_backend._installed_accelerator_of(str(cli)) == "cuda"
    assert sd_cpp_engine._needs_host_cuda_runtime(str(cli.parent))


def test_an_archive_that_is_a_tar_file(host, tmp_path):
    import tarfile

    host.publish_slim()
    folder = host.served / SLIM_TAG
    manifest = json.loads((folder / M.SD_MANIFEST_ASSET).read_text())
    row = manifest["assets"][0]
    with zipfile.ZipFile(folder / row["name"]) as zf:
        zf.extractall(tmp_path / "x")
    row["name"] = row["name"].replace(".zip", ".tar.gz")
    with tarfile.open(folder / row["name"], "w:gz") as tf:
        tf.add(tmp_path / "x" / "sd", "sd")
    row["sha256"] = hashlib.sha256((folder / row["name"]).read_bytes()).hexdigest()
    (folder / M.SD_MANIFEST_ASSET).write_text(json.dumps(manifest))
    host.install()
    assert host.kind == "slim"


MISFITS = {
    "other tree": (dict(requires_ggml_tree = OTHER_TREE), {}, "not made for this PC"),
    "other runtime line": (dict(runtime_line = "cuda12"), {}, "not made for this PC"),
    "other processor": (dict(arch = "arm64"), {}, "not made for this PC"),
    "not a small one": (dict(install_kind = "full"), {}, "not made for this PC"),
    "card not in fast_sms": (dict(fast_sms = ["75"]), {}, "not known to be as fast"),
    "no card proven": (dict(fast_sms = []), {}, "not known to be as fast"),
    "one of two cards": ({}, dict(sms = ["75", "89"]), "not known to be as fast"),
    "card not read": ({}, dict(sms = []), "could not be read"),
    "missing soname": (dict(requires_ggml_sonames = ["libggml-base.so.1"]), {}, "libggml-base.so.1"),
    "no checksum": (dict(sha256 = None), {}, "no checksum"),
}


@pytest.mark.parametrize("why", MISFITS)
def test_what_does_not_fit_keeps_the_full_package(host, capsys, why):
    row, attrs, line = MISFITS[why]
    vars(host).update(attrs)
    host.publish_slim(**row)
    host.install()
    assert host.kind == "full"
    assert host.asked("-slim.zip") == []
    said = [t for t in capsys.readouterr().out.splitlines() if "using the full package" in t]
    assert len(said) == 1 and line in said[0]


def test_a_damaged_download_is_not_installed(host, capsys):
    host.publish_slim(sha256 = "0" * 64)
    host.install()
    assert host.kind == "full" and "sha256 mismatch" in capsys.readouterr().out


def test_an_older_system_keeps_the_full_package(host, monkeypatch, capsys):
    monkeypatch.setattr(
        M._core, "glibc_below", lambda floor: "2.31" if floor == "glibc-2.35" else None
    )
    host.publish_slim(min_os = "glibc-2.35")
    host.install()
    assert host.kind == "full" and "needs glibc-2.35" in capsys.readouterr().out


def test_a_card_that_llama_cpp_has_no_code_for_keeps_the_full_package(host):
    host.llama_cpp(supported_sms = ["100"])
    host.publish_slim()
    host.install()
    assert host.kind == "full"


def test_a_llama_cpp_for_another_cuda_keeps_the_full_package(host):
    host.llama_cpp(line = "cuda12")
    host.publish_slim(runtime_line = "cuda12")
    host.install()
    assert host.kind == "full" and host.asked("slim") == []


@pytest.mark.parametrize("marker", [None, {}, {"runtime_line": None}, {"ggml_tree": None}])
def test_without_a_cuda_llama_cpp_nothing_is_asked(host, marker):
    if marker is None:
        shutil.rmtree(host.home / "llama.cpp")
    elif marker:
        host.llama_cpp(**marker)
    else:
        (host.home / "llama.cpp" / "UNSLOTH_PREBUILT_INFO.json").write_text("{}")
    host.publish_slim()
    host.install()
    assert host.kind == "full" and host.asked("slim") == []


def test_no_small_release_costs_one_request_per_process(host):
    host.install()
    assert host.kind == "full" and len(host.asked("slim")) == 1
    M.install(install_dir = host.root, accelerator = "cuda", cuda_major = "13")
    assert len(host.asked("slim")) == 1


def test_offline_the_old_install_stays(host, monkeypatch):
    host.install()
    before = host.tree()
    host.publish_slim()
    host.server.shutdown()
    host.server.server_close()
    with pytest.raises(OSError):
        host.install()
    assert host.tree() == before


@pytest.mark.parametrize(
    "text, devices, line",
    [
        ("broken", DEVICES, "libcudart.so.13"),
        ("slim", "CPU\tAMD Ryzen 9\n", "graphics card"),
        ("slim", "CUDA0\tNVIDIA GeForce RTX 4090\n", "processor"),
    ],
)
@pytest.mark.parametrize("installed", [False, True])
def test_a_refused_small_package_is_not_downloaded_again(
    host, capsys, text, devices, line, installed
):
    if installed:
        host.install()
    host.publish_slim(text = text)
    host.devices = devices
    cli = host.install()
    assert host.kind == "full" and cli.read_text() == "full cuda13"
    assert line in capsys.readouterr().out
    assert len(host.asked("-slim.zip")) == 1
    host.devices = DEVICES
    host.install()
    host.install("vulkan")
    host.install()
    assert host.asked("slim") == [] and host.kind == "full"
    # Another llama.cpp is another pair.
    host.llama_cpp(tree = OTHER_TREE)
    host.publish_slim(OTHER_TREE)
    host.install()
    assert host.kind == "slim"


def test_a_refusal_is_kept_when_the_full_download_fails(host):
    host.install()
    host.publish_slim(text = "broken")
    shutil.rmtree(host.served / TAG)
    for _ in range(2):
        with pytest.raises(OSError):
            host.install()
    assert host.asked("slim") == []
    assert host.record["accelerator"] == "cuda" and host.record["slim_refused"] == SLIM_TAG


@pytest.mark.parametrize("moment", ["download", "swap"])
def test_a_cancel_leaves_the_old_install_alone(host, monkeypatch, capsys, moment):
    host.install("vulkan")
    before = host.tree()
    host.publish_slim()
    state = {"stop": False}

    def check():
        if state["stop"]:
            raise Cancelled

    step = {"download": "_download", "swap": "_keep_other_files"}[moment]
    real = getattr(M, step)

    def stop(*args, **kw):
        if moment == "swap":
            real(*args, **kw)
        state["stop"] = True
        if moment == "download":
            real(*args, **kw)

    monkeypatch.setattr(M, step, stop)
    with pytest.raises(Cancelled):
        host.install(check_cancelled = check)
    assert "using the full package" not in capsys.readouterr().out
    assert host.tree() == before
    assert host.asked("cuda13.zip") == []


def test_a_failed_swap_leaves_the_old_install_usable(host, monkeypatch):
    host.install("vulkan")
    before = host.tree()
    host.publish_slim()
    shutil.rmtree(host.served / TAG)

    def busy(*args, **kw):
        raise M._core.BusyInstallConflict("in use")

    monkeypatch.setattr(M._core, "swap_into_place", busy)
    with pytest.raises(OSError):
        host.install()
    assert host.tree() == before


def test_an_update_of_llama_cpp_does_not_change_the_installed_one(host):
    host.publish_slim()
    host.install()
    before = {name: host.bin(name).read_text() for name in LINUX_LIBS}
    host.llama_cpp(tree = OTHER_TREE, tag = "b14000", text = "newer ")
    assert {name: host.bin(name).read_text() for name in LINUX_LIBS} == before
    assert not M.install_is_stale(host.root)
    shutil.rmtree(host.home / "llama.cpp")
    assert {name: host.bin(name).read_text() for name in LINUX_LIBS} == before


def test_to_vulkan_and_back(host):
    host.publish_slim()
    host.install()
    llama = {p: p.read_text() for p in host.llama.iterdir()}
    cli = host.install("vulkan")
    assert cli.read_text() == "full vulkan"
    assert "install_kind" not in host.record and host.record["accelerator"] == "vulkan"
    assert host.bin("libggml-base.so.0").read_text() == "full vulkan libggml-base.so.0"
    assert not host.bin("libggml-cuda.so").exists()
    assert {p: p.read_text() for p in host.llama.iterdir()} == llama, "llama.cpp was written over"
    assert host.install().read_text() == "slim"
    assert host.kind == "slim" and not host.bin("libggml-vulk.so").exists()
    assert {p: p.read_text() for p in host.llama.iterdir()} == llama
    assert [p.name for p in host.home.iterdir() if p.name.startswith(".")] == []


def test_an_unsafe_archive_does_not_move_files_outside_the_install(host):
    host.install()
    mine, link = host.home / "mine.txt", host.home / "link.txt"
    mine.write_text("mine")
    os.link(mine, link)
    asset = host.release["assets"][0]
    digest = host._zip(TAG, asset["name"], {M._binary_names()[0]: "bad", "../../mine.txt": "bad"})
    asset["digest"] = f"sha256:{digest}"
    with pytest.raises(RuntimeError, match = "unsafe path"):
        host.install()
    assert mine.read_text() == "mine"


def test_a_later_archive_does_not_write_into_shared_files(host):
    """The CUDA runtime of a Windows release is a second archive over the same folder."""
    host.publish_slim()
    host.install()
    name = LINUX_LIBS[0]
    before = (host.llama / name).read_text()
    path = host.home / "cudart.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"sd/{name}", "other")
    with zipfile.ZipFile(path) as zf:
        M._safe_extractall(zf, host.root)
    assert host.bin(name).read_text() == "other" and (host.llama / name).read_text() == before


def test_a_half_deleted_old_install_is_removed_later(host):
    old = host.home / f".{host.root.name}.old-123"
    other = host.home / f".{host.root.name}.old-mine"
    for folder in (old, other):
        (folder / "sd").mkdir(parents = True)
        os.utime(folder, (1, 1))
    host.publish_slim()
    host.install()
    assert host.kind == "slim" and not old.exists() and other.is_dir()


def test_a_new_card_and_a_new_pin_replace_the_small_package(host, monkeypatch, capsys):
    host.publish_slim()
    host.install()
    host.sms = ["75", "89"]
    assert M.install_is_stale(host.root) and "is not used on sm_75" in capsys.readouterr().out
    host.install()
    assert host.kind == "full" and not M.install_is_stale(host.root)
    host.sms = ["89"]
    host.install()
    assert host.kind == "slim"
    monkeypatch.setattr(M, "DEFAULT_TAG", "master-999-0000000-u0000000")
    assert M.install_is_stale(host.root)


def test_studio_repairs_updates_and_upgrades_it(host, monkeypatch):
    """The same through the backend, which decides when the installer runs."""
    bk = sd_cpp_backend
    monkeypatch.setattr(
        bk, "_server_binary_runnable", lambda b: Path(b).read_text() in ("slim", "full cuda13")
    )
    monkeypatch.setattr(bk, "_failed_pin_upgrades", set())
    monkeypatch.setattr(bk, "_failed_accelerator_upgrades", set())
    monkeypatch.setattr(sd_cpp_engine, "host_cuda_runtime_major", lambda: "13")
    host.publish_slim()

    def ensure():
        host.new_process()
        cli = bk.ensure_sd_cpp_binary(accelerator = "cuda")
        assert cli and Path(cli).read_text() == ("slim" if host.kind == "slim" else "full cuda13")
        assert bk.ensure_sd_server_binary(accelerator = "cuda")
        return host.kind, len(host.requests)

    assert ensure() == ("slim", 2)
    assert ensure() == ("slim", 0)
    host.bin(M._binary_names()[0]).write_text("damaged")
    assert ensure() == ("slim", 2), "repaired"
    host.llama_cpp(tree = OTHER_TREE, tag = "b14000", text = "newer ")
    assert ensure() == ("slim", 0), "an update of llama.cpp changes nothing"
    new = "master-999-0000000-u0000000"
    monkeypatch.setattr(M, "DEFAULT_TAG", new)
    host.release["tag_name"] = new
    assert ensure() == ("full", 2), "a new pin without a small package yet"
    assert host.record["tag"] == new and ensure() == ("full", 0)


def test_files_of_the_user_survive(host):
    host.install("vulkan")
    (host.root / "my notes.txt").write_text("mine")
    (host.root / "sd" / "models" / "empty").mkdir(parents = True)
    (host.root / "sd" / "models" / "a.gguf").write_text("model")
    inode = (host.root / "sd" / "models" / "a.gguf").stat().st_ino
    (host.root / "sd" / "LICENSE").write_text("old package")
    links = os.name != "nt"
    if links:
        (host.root / "link").symlink_to("sd/models")
    host.publish_slim()
    host.install()
    assert host.kind == "slim"
    assert (host.root / "my notes.txt").read_text() == "mine"
    assert (host.root / "sd" / "models" / "a.gguf").stat().st_ino == inode
    assert (host.root / "sd" / "models" / "empty").is_dir()
    assert (host.root / "sd" / "LICENSE").read_text() == "ours"
    if links:
        assert os.readlink(host.root / "link") == "sd/models"


@pytest.mark.skipif(os.name == "nt", reason = "symbolic links need a privilege on Windows")
def test_an_install_folder_that_is_a_link_stays_one(host, tmp_path):
    disk = tmp_path / "disk"
    disk.mkdir()
    host.root.symlink_to(disk)
    host.publish_slim()
    host.install()
    assert host.root.is_symlink() and (disk / M.INSTALL_RECORD).is_file()
    assert host.kind == "slim"


def test_the_switch_for_the_full_package(host, monkeypatch):
    host.publish_slim()
    host.install()
    monkeypatch.setenv("UNSLOTH_SD_CPP_PACKAGE", "full")
    assert M.install_is_stale(host.root)
    host.install()
    assert host.kind == "full" and host.asked("slim") == []
    assert not M.install_is_stale(host.root)


@pytest.mark.parametrize(
    "name, value",
    [
        ("UNSLOTH_SD_CPP_REPO", M.DEFAULT_REPO),
        ("UNSLOTH_SD_CPP_TAG", TAG),
        ("UNSLOTH_SD_CPP_CUDA_SMS", "89"),
    ],
)
def test_a_release_the_user_picked_is_taken_as_it_is(host, monkeypatch, name, value):
    host.publish_slim()
    monkeypatch.setenv(name, value)
    host.install()
    assert host.kind == "full" and host.asked("slim") == []


@pytest.mark.parametrize("system", ["Linux", "Windows", "Darwin"])
@pytest.mark.parametrize("accelerator", ["auto", "cpu", "vulkan", "rocm", "cuda"])
def test_only_nvidia_cards_get_the_small_package(host, system, accelerator):
    host.system = system
    wanted = accelerator == "cuda" and system != "Darwin"
    assert M.slim_fits(accelerator, M.DEFAULT_REPO) is wanted
    assert not M.slim_fits(accelerator, M.UPSTREAM_FALLBACK_REPO)


def test_windows_names(host, monkeypatch):
    host.system, host.libs = "Windows", WINDOWS_LIBS
    fake = types.SimpleNamespace(
        platform = "win32", path = sys.path, executable = sys.executable, stderr = sys.stderr
    )
    monkeypatch.setattr(M, "sys", fake)
    host.llama_cpp()
    host.publish_full("cuda13")
    host.publish_slim(ends = "win-cuda13-x64")
    cli = host.install()
    assert cli.name == "sd-cli.exe" and host.kind == "slim"
    assert host.record["linked_libraries"] == sorted(WINDOWS_LIBS)
    assert host.bin("ggml-cpu-zen4.dll").read_text() == "own cpu"
    assert not host.bin("libggml-cpu-zen4.so").exists()
    assert sd_cpp_engine._needs_host_cuda_runtime(str(cli.parent))


@pytest.mark.skipif(os.name != "nt", reason = "only Windows locks a loaded library")
def test_a_library_that_a_running_llama_cpp_has_loaded(host):
    """Both ways of replacing the small package: a new folder, and writing into the old one."""
    dll = Path(os.environ["SystemRoot"]) / "System32" / "version.dll"
    name = LINUX_LIBS[0]
    shutil.copyfile(dll, host.llama / name)
    loaded = ctypes.WinDLL(str(host.llama / name))
    want = dll.read_bytes()
    try:
        host.publish_slim()
        host.install()
        assert host.kind == "slim"
        with pytest.raises(PermissionError):
            (host.llama / name).write_bytes(b"locked")
        host.install()
        assert host.kind == "slim"
        host.install("vulkan")
        assert host.bin(name).read_text() == f"full vulkan {name}"
        assert (host.llama / name).read_bytes() == want
    finally:
        free = ctypes.WinDLL("kernel32").FreeLibrary
        free.argtypes = [ctypes.c_void_p]
        free(loaded._handle)
    left = [p for p in host.home.iterdir() if p.name.startswith(".")]
    for path in left:
        os.utime(path, (1, 1))
    M._remove_stale_leftovers(host.root)
    assert [p.name for p in host.home.iterdir() if p.name.startswith(".")] == []
