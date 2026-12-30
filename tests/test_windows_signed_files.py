# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import hashlib
import importlib.util
import json
import os
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "unsloth" / "_windows_signed_files.py"


def _library(text, signed = False):
    head = bytearray(b"MZ" + bytes(0x3A) + struct.pack("<I", 0x40) + b"PE\0\0" + bytes(20 + 240))
    struct.pack_into("<H", head, 0x40 + 24, 0x20B)
    raw = bytes(head) + text.encode()
    if signed:
        raw = bytearray(raw + bytes(-len(raw) % 8))
        struct.pack_into("<I", raw, 0x40 + 24 + 64, 0x1234)
        struct.pack_into("<II", raw, 0x40 + 24 + 112 + 32, len(raw), 0x100)
        raw = bytes(raw) + b"certificate".ljust(0x100, b"\0")
    return raw


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


class _Place:
    def __init__(self, folder):
        self.site = folder / "Lib" / "site-packages"
        self.old = {name: _library(name) for name in ("pkg/_a.pyd", "pkg.libs/b.dll")}
        self.new = {name: _library(name, signed = True) for name in self.old}
        self.pack, self.list = folder / "pkg.zip", folder / "signed_files.json"
        for name, raw in self.old.items():
            (self.site / name).parent.mkdir(parents = True, exist_ok = True)
            (self.site / name).write_bytes(raw)
        self.publish()

    def publish(self):
        with zipfile.ZipFile(self.pack, "w") as z:
            for name, raw in self.new.items():
                z.writestr(name, raw)
        raw = self.pack.read_bytes()
        files = {name: [_sha(self.old[name]), _sha(self.new[name])] for name in self.old}
        pack = {
            "url": self.pack.as_uri(),
            "size": len(raw),
            "sha256": _sha(raw),
            "files": files,
        }
        self.list.write_text(json.dumps({"version": 1, "packs": {"pkg-1-cp313-win_amd64": pack}}))

    def now(self):
        return {name: (self.site / name).read_bytes() for name in self.old}


@pytest.fixture
def place(tmp_path, monkeypatch):
    place = _Place(tmp_path)
    monkeypatch.setenv("UNSLOTH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("UNSLOTH_SIGNED_FILES_LIST", place.list.as_uri())
    for name in ("UV_OFFLINE", "HF_HUB_OFFLINE", "UNSLOTH_OFFLINE", "UNSLOTH_SIGNED_FILES"):
        monkeypatch.delenv(name, raising = False)
    return place


@pytest.fixture
def load(monkeypatch):
    def load(on = True):
        spec = importlib.util.spec_from_file_location("_signed_files_under_test", MODULE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setattr(module, "smart_app_control_is_on", lambda: on)
        return module

    return load


def test_the_first_load_brings_the_whole_package(place, load):
    signed = load()
    assert signed.before_load(str(place.site / "pkg/_a.pyd"))
    assert place.now() == place.new
    assert not signed.before_load(str(place.site / "pkg.libs/b.dll"))
    assert not load().before_load(str(place.site / "pkg/_a.pyd"))


def test_nothing_happens_without_smart_app_control(place, load):
    assert not load(on = False).before_load(str(place.site / "pkg/_a.pyd"))
    assert place.now() == place.old
    assert not (Path(os.environ["UNSLOTH_HOME"])).exists()


def test_it_can_be_switched_off(place, load, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SIGNED_FILES", "0")
    assert not load().before_load(str(place.site / "pkg/_a.pyd"))
    assert place.now() == place.old


def test_a_changed_file_stays(place, load):
    mine = _library("built here")
    (place.site / "pkg.libs/b.dll").write_bytes(mine)
    assert load().before_load(str(place.site / "pkg/_a.pyd"))
    assert place.now() == {"pkg/_a.pyd": place.new["pkg/_a.pyd"], "pkg.libs/b.dll": mine}


def test_a_signed_file_with_other_code_is_refused(place, load):
    place.new["pkg/_a.pyd"] = _library("Pkg/_a.pyd", signed = True)
    place.publish()
    load().before_load(str(place.site / "pkg/_a.pyd"))
    assert place.now() == {**place.new, "pkg/_a.pyd": place.old["pkg/_a.pyd"]}


def test_the_cache_of_uv_stays_as_it_is(place, load, tmp_path):
    cached = tmp_path / "cached.pyd"
    os.link(place.site / "pkg/_a.pyd", cached)
    assert load().before_load(str(place.site / "pkg/_a.pyd"))
    assert cached.read_bytes() == place.old["pkg/_a.pyd"]


@pytest.mark.parametrize("fault", ["pack", "member", "gone", "list"])
def test_a_wrong_download_changes_nothing(place, load, fault):
    if fault == "pack":
        place.pack.write_bytes(place.pack.read_bytes() + b"x")
    elif fault == "member":
        place.new["pkg/_a.pyd"] += b"x"
        signed = _sha(_library("other", signed = True))
        place.publish()
        data = json.loads(place.list.read_text())
        for entry in data["packs"].values():
            entry["files"] = {name: [old, signed] for name, (old, _) in entry["files"].items()}
        place.list.write_text(json.dumps(data))
    elif fault == "gone":
        place.pack.unlink()
    else:
        place.list.write_text("not a list")
    assert not load().before_load(str(place.site / "pkg/_a.pyd"))
    assert place.now() == place.old
    assert not [p for p in place.site.rglob("*") if p.suffix in (".part", ".old")]


def test_a_dead_connection_costs_one_start_only(place, load, monkeypatch):
    place.list.unlink()
    asked = []
    for _ in range(3):
        signed = load()
        fetch = signed._fetch
        monkeypatch.setattr(signed, "_fetch", lambda *a: (asked.append(a[0]), fetch(*a))[1])
        assert not signed.before_load(str(place.site / "pkg/_a.pyd"))
    assert len(asked) == 1


def _two_packs(place):
    data = json.loads(place.list.read_text())
    ((_, pack),) = data["packs"].items()
    data["packs"] = {
        str(n): {**pack, "files": {name: pack["files"][name]}}
        for n, name in enumerate(pack["files"])
    }
    place.list.write_text(json.dumps(data))


def test_a_dead_download_holds_one_import_of_one_start(place, load, monkeypatch):
    _two_packs(place)
    load().signed_list()
    asked = []

    def dead(url, *_):
        asked.append(url)
        raise TimeoutError(url)

    for _ in range(2):
        signed = load()
        monkeypatch.setattr(signed, "_fetch", dead)
        for name in place.old:
            assert not signed.before_load(str(place.site / name))
    assert len(asked) == 1
    signed = load()
    assert signed.before_load(str(place.site / "pkg/_a.pyd"), refused = True)
    assert signed.before_load(str(place.site / "pkg.libs/b.dll"))
    assert place.now() == place.new


@pytest.mark.parametrize("installer", [True, False])
def test_two_packages_with_the_same_library_both_get_it(place, load, installer):
    place.old["pkg.libs/b.dll"] = place.old["pkg/_a.pyd"]
    place.new["pkg.libs/b.dll"] = place.new["pkg/_a.pyd"]
    (place.site / "pkg.libs/b.dll").write_bytes(place.old["pkg/_a.pyd"])
    place.publish()
    _two_packs(place)
    signed = load()
    if installer:
        signed.main([str(place.site)])
    else:
        assert all(signed.before_load(str(place.site / name), refused = True) for name in place.old)
    assert place.now() == place.new


def test_a_pack_that_is_gone_does_not_stop_the_others(place, load, monkeypatch):
    _two_packs(place)
    signed = load()
    fetch, answers = signed._fetch, iter([signed.urllib.error.HTTPError("", 404, "", None, None)])

    def first_is_gone(url, *rest):
        if url == place.pack.as_uri():
            for error in answers:
                raise error
        return fetch(url, *rest)

    monkeypatch.setattr(signed, "_fetch", first_is_gone)
    assert not signed.before_load(str(place.site / "pkg/_a.pyd"))
    assert signed.before_load(str(place.site / "pkg.libs/b.dll"))


def test_offline_uses_the_last_list_and_asks_nothing(place, load, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    signed = load()
    monkeypatch.setattr(signed, "_fetch", lambda *a: pytest.fail("asked the network"))
    assert not signed.before_load(str(place.site / "pkg/_a.pyd"))
    assert place.now() == place.old


def test_a_file_in_use_is_renamed_aside(place, load, monkeypatch):
    signed = load()
    replace, target = os.replace, str(place.site / "pkg/_a.pyd")

    def windows(source, goal):
        if goal == target and os.path.exists(goal):
            raise PermissionError(13, "in use")
        replace(source, goal)

    monkeypatch.setattr(signed.os, "replace", windows)
    assert signed.before_load(target)
    assert place.now() == place.new


def test_the_installers_call_covers_a_folder(place, load, capsys):
    assert load().main([str(place.site)]) == 0
    assert place.now() == place.new
    assert capsys.readouterr().out.startswith("2 library files replaced by signed copies")


def test_the_installers_call_fetches_several_packs_at_once(place, load, monkeypatch):
    _two_packs(place)
    signed, fetched = load(), []
    fetch = signed._pack_bytes
    monkeypatch.setattr(signed, "_pack_bytes", lambda name: (fetched.append(name), fetch(name))[1])
    signed.main([str(place.site)])
    assert place.now() == place.new and sorted(fetched) == ["0", "1"] and not signed._ready


def _environments(place, kept):
    """What the installers leave during an update: the new environment, and the old one set aside with its copies."""
    home = place.site.parents[1]
    new = home / "unsloth_studio" / "Lib" / "site-packages"
    old = home / "unsloth_studio.rollback.20261230120000.4711" / "Lib" / "site-packages"
    for site, files in ((new, place.old), (old, kept)):
        for name, raw in files.items():
            (site / name).parent.mkdir(parents = True, exist_ok = True)
            (site / name).write_bytes(raw)
    place.site = new
    return old


@pytest.mark.parametrize("installer", [True, False])
def test_an_update_takes_the_copies_of_the_old_environment(place, load, monkeypatch, installer):
    old = _environments(place, place.new)
    signed = load()
    monkeypatch.setattr(signed, "_pack_bytes", lambda *a: pytest.fail("fetched a pack"))
    if installer:
        signed.main([str(place.site)])
    else:
        assert signed.before_load(str(place.site / "pkg/_a.pyd"))
    assert place.now() == place.new
    # Copies, no links: the old environment can come back, or go.
    assert not os.path.samefile(old / "pkg/_a.pyd", place.site / "pkg/_a.pyd")


@pytest.mark.parametrize("installer", [True, False])
def test_other_files_of_the_old_environment_are_not_taken(place, load, monkeypatch, installer):
    _environments(place, {"pkg/_a.pyd": place.old["pkg/_a.pyd"], "pkg.libs/b.dll": b"MZ"})
    signed = load()
    if installer:
        signed.main([str(place.site)])
    else:
        assert signed.before_load(str(place.site / "pkg/_a.pyd"))
    assert place.now() == place.new


def test_an_old_environment_that_is_being_deleted_leaves_nothing_unsigned(place, load, monkeypatch):
    old = _environments(place, place.new)
    signed = load()
    digest = signed._sha256

    def deleted_after(path):
        found = digest(path)
        if Path(path).is_relative_to(old):
            os.unlink(path)
        return found

    monkeypatch.setattr(signed, "_sha256", deleted_after)
    assert signed.before_load(str(place.site / "pkg/_a.pyd"))
    assert place.now() == place.new


def test_an_update_without_a_connection_keeps_what_the_old_environment_has(
    place, load, monkeypatch
):
    _environments(place, {"pkg.libs/b.dll": place.new["pkg.libs/b.dll"]})
    signed = load()
    monkeypatch.setattr(signed, "_pack_bytes", lambda *a: None)
    signed.main([str(place.site)])
    assert place.now() == {**place.old, "pkg.libs/b.dll": place.new["pkg.libs/b.dll"]}


def test_large_files_only_after_a_refusal(place, load, monkeypatch, capsys):
    signed = load()
    monkeypatch.setattr(signed, "LARGE", 100)
    assert not signed.before_load(str(place.site / "pkg/_a.pyd"))
    assert signed.before_load(str(place.site / "pkg/_a.pyd"), refused = True)
    assert place.now() == place.new
    assert "Windows refused a library" in capsys.readouterr().err


def test_the_installers_call_writes_nothing_to_stderr(place, load, monkeypatch, capsys):
    signed = load()
    monkeypatch.setattr(signed, "LARGE", len(place.old["pkg.libs/b.dll"]))
    assert place.pack.stat().st_size > signed.LARGE
    assert signed.main([str(place.site)]) == 0
    assert place.now() == place.new and not capsys.readouterr().err


def test_it_runs_as_a_script_with_the_standard_library_only():
    done = subprocess.run([sys.executable, "-I", "-S", str(MODULE), "."], capture_output = True)
    assert done.returncode == 0 and not done.stderr


def test_the_hook_survives_the_libraries_of_its_own_client(tmp_path, monkeypatch):
    hook = tmp_path / "_windows_refused_libraries.py"
    hook.write_bytes((MODULE.parent / hook.name).read_bytes())
    (tmp_path / MODULE.name).write_text(
        "import sys\n"
        "answer = sys.modules['_hook_under_test']._signed_copy('_socket.pyd')\n"
        "before_load = lambda file, refused = False: answer is False\n"
    )
    spec = importlib.util.spec_from_file_location("_hook_under_test", hook)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "_hook_under_test", module)
    monkeypatch.setattr(module, "_smart_app_control_is_on", lambda: True)
    assert module._signed_copy("first.pyd") and module._signed_copy("second.pyd")


def test_the_hook_loads_no_client_without_smart_app_control(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "_hook_under_test", MODULE.with_name("_windows_refused_libraries.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_smart_app_control_is_on", lambda: False)
    monkeypatch.setattr(
        module.importlib.util, "spec_from_file_location", lambda *a, **k: pytest.fail("loaded")
    )
    assert not module._signed_copy("first.pyd")


def test_a_package_by_name_gets_its_large_files_too(place, load, monkeypatch):
    signed = load()
    monkeypatch.setattr(signed, "LARGE", 100)
    info = place.site / "pkg-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: pkg\nVersion: 1\n")
    (info / "RECORD").write_text("".join(f"{name},,\n" for name in place.old))
    monkeypatch.syspath_prepend(str(place.site))
    clone = place.site.parent / "clone"
    (clone / "pkg").mkdir(parents = True)
    monkeypatch.chdir(clone)
    signed.main([str(place.site)])
    assert place.now() == place.old
    assert signed.main(["pkg", "not-installed", str(place.site / "no-such-folder")]) == 0
    assert place.now() == place.new


def test_an_expired_certificate_in_the_store_leaves_the_check_to_windows(load, monkeypatch):
    signed = load()
    error, asked, sent = signed.urllib.error.URLError, [], []
    expired = error(signed.ssl.SSLCertVerificationError("certificate has expired"))

    def urlopen(request, timeout, context):
        asked.append(context)
        sent.append(request)
        if context is None:
            raise expired
        return "answer"

    monkeypatch.setattr(signed.urllib.request, "urlopen", urlopen)
    assert signed._open("https://host/list", 1.0) == "answer"
    assert sent[0] is not sent[1], "urllib rewrites a request that went through a proxy"
    assert asked[0] is None and type(asked[1]).__module__.startswith("truststore")

    monkeypatch.setattr(signed, "_windows_check", lambda: None)
    with pytest.raises(error):
        signed._open("https://host/list", 1.0)
    asked.clear()
    expired = error("offline")
    monkeypatch.setattr(signed, "_windows_check", lambda: pytest.fail("not a certificate"))
    with pytest.raises(error):
        signed._open("https://host/list", 1.0)
    assert asked == [None]
