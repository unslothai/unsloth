# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import io
import json
import random
import subprocess
import sys
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.inference import audio_cpp_server  # noqa: E402
from utils import audio_cpp_freshness as afresh  # noqa: E402
from utils import audio_cpp_update as aupd  # noqa: E402
from utils import llama_cpp_freshness as lfresh  # noqa: E402
from utils import llama_cpp_update as upd  # noqa: E402
from utils import whisper_cpp_freshness as wfresh  # noqa: E402
from utils import whisper_cpp_update as wupd  # noqa: E402
from utils.prebuilt import freshness_flow as flow  # noqa: E402

LLAMA, WHISPER, AUDIO = (f"unslothai/{name}.cpp" for name in ("llama", "whisper", "audio"))
GOOD, BAD, HOTFIX = "b13656-mix-4a00bd3", "b13683-mix-ca6b126", "b13683-mix-ad1103c"
W_GOOD, W_BAD = "v1.9.6-unsloth.22", "v1.9.6-unsloth.23"
A_GOOD, A_BAD = "v0.9.9-unsloth.1", "v0.9.9-unsloth.2"
NOTE = "**Known problem.**\n\nwithdrawn: pictures are read wrongly\n\n## Faster\n"


def rel(
    tag,
    published,
    *,
    pre = False,
    body = "notes",
    assets = (),
):
    return {
        "tag_name": tag,
        "published_at": f"2026-12-{published}Z",
        "prerelease": pre,
        "draft": False,
        "body": body,
        "assets": [{"name": name, "size": 7} for name in assets],
    }


class GitHub:
    def __init__(self):
        self.releases = {
            LLAMA: [rel(BAD, "25T10:01:57", pre = True, body = NOTE), rel(GOOD, "25T00:14:58")],
            # The partner went back with llama.cpp and carries no line of its own.
            WHISPER: [rel(W_BAD, "25T10:23:09", pre = True), rel(W_GOOD, "25T00:40:25")],
            AUDIO: [rel(A_BAD, "25T11:50:14"), rel(A_GOOD, "23T01:27:56")],
        }
        self.api = "ok"
        self.pointer: dict[str, str | None] = {}
        self.api_calls: list[str] = []
        self.pointer_calls: list[str] = []

    def latest(self, repo):
        full = [r for r in self.releases[repo] if not r["prerelease"]]
        return max(full, key = lambda r: r["published_at"])["tag_name"]

    def open(
        self,
        req,
        timeout = None,
    ):
        url = req.full_url
        if url.startswith("https://github.com/"):
            repo = url.split("github.com/")[1].removesuffix("/releases/latest")
            self.pointer_calls.append(repo)
            tag = self.pointer.get(repo, self.latest(repo))
            if tag is None:
                raise urllib.error.URLError("offline")
            answer = io.BytesIO(b"")
            answer.geturl = lambda: f"https://github.com/{repo}/releases/tag/{tag}"
            return answer
        repo = url.split("/repos/")[1].split("/releases")[0]
        self.api_calls.append(repo)
        if self.api == "offline":
            raise urllib.error.URLError("offline")
        if self.api == "limited":
            headers = {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(time.time() + 60)}
            raise urllib.error.HTTPError(url, 403, "rate limit exceeded", headers, io.BytesIO(b""))
        return io.BytesIO(json.dumps(self.releases[repo]).encode())


def _restart():
    for mod in (lfresh, wfresh, afresh):
        mod.reset_caches()
    flow._withdrawn_tags.clear()
    flow._api_rate_limited_until = 0.0
    upd._reset_job_for_tests()
    for memo in (upd._resolve_memo, upd._backends_memo, wupd._resolve_memo):
        memo.clear()


@pytest.fixture
def pc(monkeypatch, tmp_path):
    for name in (
        *lfresh.PIN_VARS,
        *wfresh.PIN_VARS,
        *aupd._SETUP_SKIP_VARS,
        "UNSLOTH_LLAMA_CPP_PATH",
        "UNSLOTH_WHISPER_CPP_PATH",
        "UNSLOTH_AUDIO_CPP_TAG",
        "UNSLOTH_AUDIO_CPP_REPO",
        "UNSLOTH_SKIP_AUDIO_CPP_INSTALL",
        "UNSLOTH_DISABLE_UPDATE_CHECK",
        "GH_TOKEN",
        "GITHUB_TOKEN",
        flow.KEEP_WITHDRAWN_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    github = GitHub()
    monkeypatch.setattr(flow, "auth_safe_open", github.open)
    for mod, name in ((lfresh, "llama"), (wfresh, "whisper"), (afresh, "audio")):
        monkeypatch.setattr(mod, "_cache_dir", lambda name = name: tmp_path / "cache" / name)
    _restart()
    trees = {name: tmp_path / f"{name}.cpp" for name in ("llama", "whisper", "audio")}
    markers = {
        "llama": trees["llama"] / lfresh._INSTALL_MARKER_NAME,
        "whisper": trees["whisper"] / wfresh._INSTALL_MARKER_NAME,
        "audio": trees["audio"] / audio_cpp_server.INSTALL_RECORD,
    }
    binaries = {}
    for name in ("llama", "whisper"):
        binaries[name] = trees[name] / "build" / "bin" / f"{name}-server"
        binaries[name].parent.mkdir(parents = True)
        binaries[name].write_text("stub")
    trees["audio"].mkdir()
    (trees["audio"] / ".unsloth-studio-owned").touch()
    binaries["audio"] = trees["audio"] / "audiocpp_server"

    def install(name, tag, **fields):
        fields.setdefault("installed_at_utc", "2026-12-25T12:30:00Z")
        base = {"release_tag": tag, "published_repo": f"unslothai/{name}.cpp"}
        if name == "llama":
            base.update(tag = tag.split("-")[0], requested_tag = "latest", backend = "cuda")
            base.update(backend_request = "auto", llama_backend = "auto")
        elif name == "whisper":
            base.update(install_kind = "slim", backend = "cuda")
        else:
            binaries["audio"].write_text("stub")
            base.update(accelerator = "cpu", accelerator_request = "cpu")
        markers[name].write_text(json.dumps({**base, **fields}))
        lfresh._marker_cache.clear()
        wfresh._marker_cache.clear()

    def installed(name):
        return json.loads(markers[name].read_text())["release_tag"]

    commands: list[list[str]] = []
    state = SimpleNamespace(installer_rc = 0, unloaded = 0)

    def stream(cmd, env, **kwargs):
        cmd = [str(part) for part in cmd]
        commands.append(cmd)
        name = next(n for n in trees if f"install_{n}" in cmd[1])
        if state.installer_rc:
            raise upd._flow.InstallerExit(state.installer_rc, "installer exited: no route to host")
        pin = "--published-release-tag"
        tag = cmd[cmd.index(pin) + 1] if pin in cmd else github.latest(f"unslothai/{name}.cpp")
        pinned = {"release_pinned": True} if env.get("UNSLOTH_LLAMA_RELEASE_TAG") == tag else {}
        install(name, tag, installed_at_utc = "2026-12-25T18:00:00Z", **pinned)
        return False

    monkeypatch.setattr(upd._flow, "stream_installer", stream)
    monkeypatch.setattr(upd, "_find_binary", lambda: str(binaries["llama"]))
    monkeypatch.setattr(upd, "_studio_custom_path_active", lambda: False)
    monkeypatch.setattr(upd, "_pending_backend_migration", lambda *a, **k: None)
    monkeypatch.setattr(
        wupd,
        "_find_binary",
        lambda: str(binaries["whisper"]) if markers["whisper"].exists() else None,
    )
    monkeypatch.setattr(wupd, "first_install_dir", lambda: None)
    monkeypatch.setattr(wupd, "_record_installed", lambda: None)
    monkeypatch.setattr(
        audio_cpp_server,
        "find_audio_cpp_server_binary",
        lambda: str(binaries["audio"]) if markers["audio"].exists() else None,
    )
    monkeypatch.setattr(audio_cpp_server, "managed_audio_cpp_dir", lambda: trees["audio"])
    monkeypatch.setattr(aupd, "_host_has_prebuilt", lambda *a, **k: True)
    monkeypatch.setattr(aupd, "_unload_audio_cpp_models", lambda: False)
    monkeypatch.setattr(upd.sys, "platform", "linux")

    def resolve(*, published_release_tag = None, **kwargs):
        return {
            "prebuilt_available": True,
            "release_tag": published_release_tag or github.latest(WHISPER),
        }

    monkeypatch.setattr(wupd, "_resolve_prebuilt_for_host", resolve)

    def update():
        before = len(commands)
        action = upd.start_update()
        deadline = time.monotonic() + 30
        while upd._job["state"] == "running" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert upd._job["state"] != "running"
        return SimpleNamespace(action = action, job = dict(upd._job), commands = commands[before:])

    install("audio", A_BAD)
    yield SimpleNamespace(
        github = github, install = install, installed = installed, update = update, state = state
    )
    _restart()


def _offer(status):
    return status["update_available"], status["withdrawn"], status["latest_tag"]


def test_a_withdrawn_release_is_offered_the_older_latest(pc):
    pc.install("llama", BAD)
    status = upd.get_update_status()
    assert _offer(status) == (True, True, GOOD)
    assert status["llama_update_available"] and status["update_component"] == "llama"
    assert not status["stale"]
    assert upd.get_update_changelog()["matched"] is False


def test_it_costs_no_github_call_beyond_the_one_a_day(pc):
    pc.install("llama", BAD)
    pc.install("whisper", W_BAD)
    pc.github.releases[WHISPER][0]["body"] = NOTE
    pc.github.releases[AUDIO][0].update(prerelease = True, body = NOTE)
    upd.get_update_status()
    asked = sorted(set(pc.github.api_calls))
    assert asked == sorted([LLAMA, WHISPER, AUDIO])
    first = len(pc.github.api_calls)
    for _ in range(3):
        _restart()
        status = upd.get_update_status()
        assert _offer(status) == (True, True, GOOD)
        assert status["whisper"]["withdrawn"] and status["audio"]["withdrawn"]
    assert len(pc.github.api_calls) == first == 3 and pc.github.pointer_calls == []


def test_a_higher_latest_stays_an_ordinary_update(pc):
    pc.install("llama", BAD)
    pc.github.releases[LLAMA].insert(0, rel(HOTFIX, "25T20:00:00"))
    assert _offer(upd.get_update_status()) == (True, False, HOTFIX)


def test_a_withdrawn_mix_goes_back_to_the_older_mix_of_its_base_build(pc):
    taken_back = "b13656-mix-bad0bad"
    pc.github.releases[LLAMA] = [
        rel(taken_back, "25T10:01:57", pre = True, body = NOTE),
        rel(GOOD, "25T00:14:58"),
    ]
    pc.install("llama", taken_back)
    for _ in range(2):
        status = upd.get_update_status()
        assert _offer(status) == (True, True, GOOD)
        assert status["installed_tag"] == taken_back
        _restart()
    assert "taken back" in pc.update().job["message"]
    _restart()
    assert _offer(upd.get_update_status()) == (False, False, GOOD)


def test_a_prerelease_that_was_not_taken_back_is_left_alone(pc):
    pc.install("llama", BAD)
    pc.github.releases[LLAMA][0]["body"] = "hold: tests\n\nThis was not withdrawn: see below"
    assert _offer(upd.get_update_status()) == (False, False, GOOD)


def test_a_release_that_is_offered_again_is_not_withdrawn(pc):
    pc.install("llama", BAD)
    pc.github.releases[LLAMA][0]["prerelease"] = False
    assert _offer(upd.get_update_status()) == (False, False, BAD)


def test_an_older_install_never_sees_the_withdrawn_release(pc):
    pc.install("llama", GOOD)
    assert _offer(upd.get_update_status()) == (False, False, GOOD)


@pytest.mark.parametrize(
    "marker, env",
    [
        ({"release_pinned": True}, {}),
        ({"requested_tag": "b13683"}, {}),
        ({}, {"UNSLOTH_LLAMA_RELEASE_TAG": BAD}),
        ({}, {"UNSLOTH_LLAMA_TAG": "b13683"}),
        ({}, {"LLAMA_SERVER_PATH": "/opt/mine/llama-server"}),
        ({}, {"UNSLOTH_KEEP_WITHDRAWN_ENGINE": "1"}),
        ({"published_repo": "somebody/llama.cpp"}, {}),
    ],
)
def test_a_build_the_user_chose_stays(pc, monkeypatch, marker, env):
    pc.install("llama", BAD, **marker)
    pc.github.releases["somebody/llama.cpp"] = [rel(GOOD, "25T00:14:58")]
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    status = upd.get_update_status()
    assert (status["update_available"], status["withdrawn"]) == (False, False)
    result = pc.update()
    assert result.action["reason"] == "up_to_date" and result.commands == []
    assert pc.installed("llama") == BAD


@pytest.mark.parametrize("api", ["offline", "limited"])
def test_no_answer_offers_nothing(pc, api):
    pc.install("llama", BAD)
    pc.github.api = api
    status = upd.get_update_status()
    assert (status["update_available"], status["withdrawn"]) == (False, False)
    assert pc.update().commands == [] and pc.installed("llama") == BAD


def test_disabled_update_checks_offer_nothing(pc, monkeypatch):
    pc.install("llama", BAD)
    monkeypatch.setenv("UNSLOTH_DISABLE_UPDATE_CHECK", "1")
    assert upd.get_update_status()["update_available"] is False
    assert pc.github.api_calls == []


def test_update_goes_back_once_and_the_partner_follows(pc):
    pc.install("llama", BAD)
    pc.install("whisper", W_BAD)
    result = pc.update()
    assert result.job["state"] == "success", result.job
    assert (pc.installed("llama"), pc.installed("whisper")) == (GOOD, W_GOOD)
    llama_cmd, whisper_cmd = result.commands
    assert llama_cmd[-2:] == ["--published-release-tag", GOOD]
    # whisper.cpp's installer picks the release that fits the llama.cpp it finds.
    assert "--published-release-tag" not in whisper_cmd
    assert BAD in result.job["message"] and "taken back" in result.job["message"]
    for _ in range(2):
        _restart()
        status = upd.get_update_status()
        assert _offer(status) == (False, False, GOOD)
        assert not status["whisper"]["update_available"]
        again = pc.update()
        assert again.action["reason"] == "up_to_date" and again.commands == []


def test_retry_finishes_a_way_back_whose_whisper_half_failed(pc, monkeypatch):
    pc.install("llama", BAD)
    pc.install("whisper", W_BAD, paired_llama_tag = BAD)
    assert not upd.get_update_status()["whisper"]["update_available"]
    working = upd._flow.stream_installer

    def whisper_fails(cmd, env, **kwargs):
        if "install_whisper" in str(cmd[1]):
            raise upd._flow.InstallerExit(1, "connection reset")
        return working(cmd, env, **kwargs)

    monkeypatch.setattr(upd._flow, "stream_installer", whisper_fails)
    assert pc.update().job["state"] == "error"
    assert (pc.installed("llama"), pc.installed("whisper")) == (GOOD, W_BAD)
    monkeypatch.setattr(upd._flow, "stream_installer", working)
    _restart()
    status = upd.get_update_status()
    assert status["update_available"] and status["update_component"] == "whisper"
    assert status["whisper"]["withdrawn"] and status["whisper"]["latest_tag"] == W_GOOD
    assert pc.update().job["state"] == "success" and pc.installed("whisper") == W_GOOD
    assert not upd.get_update_status()["update_available"]


def test_a_whisper_release_the_user_named_is_not_called_withdrawn_for_its_partner(pc):
    pc.install("llama", GOOD)
    pc.install("whisper", W_BAD, paired_llama_tag = BAD, release_pinned = True)
    assert not upd.get_update_status()["update_available"]


def test_a_whisper_with_its_own_ggml_still_gets_its_ordinary_update(pc):
    pc.install("llama", BAD)
    pc.install("whisper", "v1.9.6-unsloth.21", install_kind = "fat", backend = "cpu")
    assert upd.get_update_status()["whisper"]["update_available"]
    assert pc.update().job["state"] == "success"
    assert (pc.installed("llama"), pc.installed("whisper")) == (GOOD, W_GOOD)


def test_macos_lets_the_installer_choose(pc, monkeypatch):
    monkeypatch.setattr(upd.sys, "platform", "darwin")
    pc.install("llama", BAD)
    result = pc.update()
    assert "--published-release-tag" not in result.commands[0]
    assert pc.installed("llama") == GOOD


@pytest.mark.parametrize("pointer", [None, "b9000", HOTFIX])
def test_an_older_build_needs_both_github_hosts_to_name_it(pc, pointer):
    pc.install("llama", BAD)
    pc.github.pointer[LLAMA] = pointer
    result = pc.update()
    assert result.action["reason"] == "latest_unconfirmed" and result.commands == []
    assert pc.installed("llama") == BAD


def test_a_failed_download_keeps_the_engine_and_the_offer(pc):
    pc.install("llama", BAD)
    pc.install("whisper", W_BAD)
    pc.state.installer_rc = 1
    result = pc.update()
    assert result.job["state"] == "error"
    assert (pc.installed("llama"), pc.installed("whisper")) == (BAD, W_BAD)
    assert _offer(upd.get_update_status()) == (True, True, GOOD)


def test_a_backend_switch_keeps_the_release_the_user_named(pc, monkeypatch):
    pc.install("llama", BAD, release_pinned = True)
    options = [{"backend": "vulkan", "available": True, "resolved_backend": "vulkan"}]
    monkeypatch.setattr(upd, "_resolve_backends_for_host", lambda *a, **k: {"x": 1})
    monkeypatch.setattr(upd, "_backend_options", lambda resolved: options)
    monkeypatch.setattr(upd, "_selection_applied", lambda *a: False)
    seen = {}

    def stream(cmd, env, **kwargs):
        seen.update(env)
        raise upd._flow.InstallerExit(1, "stop here")

    monkeypatch.setattr(upd._flow, "stream_installer", stream)
    upd.start_backend_switch("vulkan")
    while upd._job["state"] == "running":
        time.sleep(0.01)
    assert seen["UNSLOTH_LLAMA_RELEASE_TAG"] == BAD


def _cache(mod, repo, tag, age_hours):
    path = flow.cache_path_for(repo, mod._cache_dir())
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps({"fetched_at": time.time() - age_hours * 3600, "latest_tag": tag}))


def test_a_cached_latest_from_before_the_way_back_is_asked_again_once(pc):
    _cache(lfresh, LLAMA, BAD, 5)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 60))
    pc.install("llama", GOOD, installed_at_utc = now)
    assert _offer(upd.get_update_status()) == (False, False, GOOD)
    calls = pc.github.api_calls.count(LLAMA)
    _restart()
    assert _offer(upd.get_update_status()) == (False, False, GOOD)
    assert (calls, pc.github.api_calls.count(LLAMA)) == (1, 1)


def test_an_install_date_in_the_future_does_not_turn_the_cache_off(pc):
    pc.install("llama", GOOD, installed_at_utc = "2099-01-01T00:00:00Z")
    for _ in range(3):
        upd.get_update_status()
    assert pc.github.api_calls.count(LLAMA) == 1


@pytest.mark.parametrize("api", ["offline", "limited"])
def test_an_old_cache_cannot_bring_the_withdrawn_release_back(pc, api):
    _cache(lfresh, LLAMA, BAD, 5)
    pc.install("llama", GOOD)
    pc.github.api = api
    result = pc.update()
    assert result.action["reason"] == "latest_unconfirmed" and result.commands == []
    assert pc.installed("llama") == GOOD


def test_a_cached_latest_that_github_still_names_installs_without_the_api(pc):
    _cache(lfresh, LLAMA, GOOD, 5)
    pc.install("llama", "b13171-mix-036ab38")
    pc.github.api = "limited"
    assert pc.update().job["state"] == "success"
    assert pc.installed("llama") == GOOD


@pytest.mark.parametrize("cached", ["b13656-mix-d67e382", BAD])
def test_without_the_api_the_update_is_the_release_github_names(pc, cached):
    _cache(lfresh, LLAMA, cached, 5)
    _cache(afresh, AUDIO, A_GOOD, 5)
    pc.install("llama", "b13171-mix-036ab38")
    pc.install("audio", "v0.9.8-unsloth.1")
    pc.github.api = "limited"
    result = pc.update()
    assert result.job["state"] == "success", result.job
    assert (pc.installed("llama"), pc.installed("audio")) == (GOOD, A_BAD)


def test_a_first_audio_install_without_the_api_takes_the_release_github_names(pc):
    _cache(afresh, AUDIO, A_GOOD, 5)
    afresh.latest_published_release(AUDIO)
    afresh._release_failed_at[AUDIO] = (time.monotonic(), 60.0)
    phase = {"repo": AUDIO, "from_tag": None, "to_tag": A_GOOD, "pin_release_tag": A_GOOD}
    assert aupd._confirm_target(phase) and phase["pin_release_tag"] == A_BAD
    pc.github.pointer[AUDIO] = None
    assert not aupd._confirm_target(phase)


def test_the_cache_file_of_another_process_brings_its_withdrawn_tags(pc):
    pc.install("llama", BAD)
    pc.github.releases[LLAMA][0]["prerelease"] = False
    assert _offer(upd.get_update_status()) == (False, False, BAD)
    path = flow.cache_path_for(LLAMA, lfresh._cache_dir())
    path.write_text(
        json.dumps({"fetched_at": time.time(), "latest_tag": GOOD, "withdrawn": {BAD: True}})
    )
    lfresh._release_memo.clear()
    assert _offer(upd.get_update_status()) == (True, True, GOOD)


def test_a_cache_file_of_an_older_studio_still_reads(pc):
    _cache(lfresh, LLAMA, GOOD, 1)
    pc.install("llama", BAD, installed_at_utc = "2020-01-01T00:00:00Z")
    assert _offer(upd.get_update_status()) == (False, False, GOOD)
    assert _offer(upd.get_update_status(force_refresh = True)) == (True, True, GOOD)


def test_a_whisper_release_taken_back_alone_is_offered_and_goes_back(pc):
    pc.install("llama", GOOD)
    pc.install("whisper", W_BAD)
    assert not upd.get_update_status(force_refresh = True)["update_available"]
    pc.github.releases[WHISPER][0]["body"] = NOTE
    status = upd.get_update_status(force_refresh = True)
    assert status["update_available"] and status["update_component"] == "whisper"
    assert status["whisper"]["withdrawn"] and status["whisper"]["latest_tag"] == W_GOOD
    result = pc.update()
    assert result.job["state"] == "success", result.job
    assert (pc.installed("llama"), pc.installed("whisper")) == (GOOD, W_GOOD)
    assert "--published-release-tag" not in result.commands[0]
    _restart()
    assert not upd.get_update_status()["update_available"]


@pytest.mark.parametrize("how", ["env", "marker"])
def test_a_whisper_release_the_user_named_does_not_follow(pc, monkeypatch, how):
    pc.install("llama", BAD)
    pc.install("whisper", W_BAD, **({"release_pinned": True} if how == "marker" else {}))
    if how == "env":
        monkeypatch.setenv("UNSLOTH_WHISPER_RELEASE_TAG", W_BAD)
    pc.update()
    assert (pc.installed("llama"), pc.installed("whisper")) == (GOOD, W_BAD)


def test_an_audio_release_taken_back_goes_back(pc):
    pc.install("llama", GOOD)
    pc.install("audio", A_BAD)
    assert not upd.get_update_status(force_refresh = True)["update_available"]
    pc.github.releases[AUDIO][0].update(prerelease = True, body = NOTE)
    status = upd.get_update_status(force_refresh = True)
    assert status["update_component"] == "audio" and status["audio"]["withdrawn"]
    record = {"published_repo": AUDIO, "release_tag": A_BAD}
    page = aupd.release_status(str(audio_cpp_server.find_audio_cpp_server_binary()), record)
    assert page == {"expected_tag": A_GOOD, "outdated": True}
    result = pc.update()
    assert result.job["state"] == "success", result.job
    # --keep-newer would keep the faulty one.
    assert result.commands[0][-2:] == ["--published-release-tag", A_GOOD]
    assert pc.installed("audio") == A_GOOD
    _restart()
    assert not upd.get_update_status()["update_available"]


def test_an_audio_hotfix_is_an_ordinary_update(pc):
    pc.install("llama", GOOD)
    pc.install("audio", A_BAD)
    pc.github.releases[AUDIO][0].update(prerelease = True, body = NOTE)
    pc.github.releases[AUDIO].insert(0, rel("v0.9.9-unsloth.3", "25T20:00:00"))
    assert "withdrawn" not in upd.get_update_status(force_refresh = True)["audio"]
    result = pc.update()
    assert result.commands[0][-1] == "--keep-newer" and "taken back" not in result.job["message"]
    assert pc.installed("audio") == "v0.9.9-unsloth.3"


def test_an_old_cache_cannot_install_a_withdrawn_audio_release(pc):
    pc.github.releases[AUDIO][0].update(prerelease = True, body = NOTE)
    _cache(afresh, AUDIO, A_BAD, 5)
    pc.install("llama", GOOD)
    pc.install("audio", A_GOOD)
    pc.github.api = "limited"
    result = pc.update()
    assert result.commands == [] and pc.installed("audio") == A_GOOD


def test_one_update_reaches_a_state_that_offers_nothing(pc):
    rng = random.Random(32)
    for _ in range(60):
        builds = rng.sample(range(13000, 14000), 5)
        listed = [
            rel(
                f"b{build}-mix-{rng.randrange(16**7):07x}",
                f"{day:02d}T00:00:00",
                pre = rng.random() < 0.5,
                body = NOTE if rng.random() < 0.7 else "notes",
            )
            for day, build in enumerate(builds, start = 10)
        ]
        listed[rng.randrange(5)]["prerelease"] = False
        pc.github.releases[LLAMA] = listed
        _restart()
        for mod in (lfresh, wfresh, afresh):
            mod.reset_caches(drop_disk = True)
        pc.install("llama", rng.choice(listed)["tag_name"])
        if upd.get_update_status()["llama_update_available"]:
            assert pc.update().job["state"] == "success"
            assert pc.installed("llama") == pc.github.latest(LLAMA)
        _restart()
        assert not upd.get_update_status()["llama_update_available"]


def test_the_pointer_lookup_accepts_only_a_release_of_that_repo(monkeypatch):
    for url in (
        "https://github.com/unslothai/llama.cpp/releases",
        "https://github.com/somebody/llama.cpp/releases/tag/b1",
        "https://example.com/unslothai/llama.cpp/releases/tag/b1",
    ):
        answer = io.BytesIO(b"")
        answer.geturl = lambda url = url: url
        monkeypatch.setattr(flow, "auth_safe_open", lambda *a, answer = answer, **k: answer)
        assert flow.latest_pointer_tag(LLAMA) is None


def test_the_audio_installer_reads_the_same_line():
    assert aupd._installer()._WITHDRAWN_LINE.pattern == flow._WITHDRAWN_LINE.pattern
    assert aupd._installer()._WITHDRAWN_LINE.flags == flow._WITHDRAWN_LINE.flags
