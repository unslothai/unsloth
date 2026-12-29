# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import runpy
import sys
import threading
from functools import partial
from importlib.metadata import PathDistribution
from pathlib import Path

import pytest

from auth import authentication
from utils import docker_data, hf_cache_settings, project_workspace_settings, update_status
from utils.account_context import AccountContext, run_as


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(text, encoding = "utf-8")


@pytest.fixture
def docker_studio(tmp_path, monkeypatch):
    src = tmp_path / "opt/unsloth-studio/src"
    _write(src / "studio/backend/main.py", "")
    dist_info = tmp_path / "venv/lib/python3.12/site-packages/unsloth-2026.12.1.dist-info"
    _write(dist_info / "METADATA", "Name: unsloth\nVersion: 2026.12.1\n")
    _write(
        dist_info / "direct_url.json",
        json.dumps({"url": src.as_uri(), "dir_info": {"editable": True}}),
    )
    monkeypatch.setattr(update_status, "distribution", lambda name: PathDistribution(dist_info))
    monkeypatch.setattr(
        update_status, "DOCKER_IMAGE_FILE", tmp_path / "etc/unsloth-studio-image", raising = False
    )
    bin_dir = tmp_path / "usr/local/bin"
    bin_dir.mkdir(parents = True)
    monkeypatch.setenv("PATH", str(bin_dir))
    update_status.reset_install_source_cache()
    yield tmp_path
    update_status.reset_install_source_cache()


def _install_updater(root: Path) -> None:
    updater = root / "usr/local/bin/unsloth-studio-update"
    _write(updater, "#!/usr/bin/env bash\n")
    updater.chmod(0o755)


def test_nvidia_image_offers_its_in_place_updater(docker_studio):
    _write(docker_studio / "etc/unsloth-studio-image", "unsloth/unsloth\n")
    _install_updater(docker_studio)
    status = update_status.get_studio_install_source_status("2026.12.1")
    assert status["install_source"] == "docker"
    assert status["docker_image"] == "unsloth/unsloth"
    assert status["docker_updater"] is True
    assert status["reason"] is None


@pytest.mark.parametrize(
    "image", ["unsloth/unsloth-rocm:studio", "unsloth/unsloth-rocm:gfx906-studio"]
)
def test_rocm_image_without_an_updater_points_at_its_own_tag(docker_studio, image):
    _write(docker_studio / "etc/unsloth-studio-image", image + "\n")
    status = update_status.get_studio_install_source_status("2026.12.1")
    assert status["install_source"] == "docker"
    assert status["docker_image"] == image
    assert status["docker_updater"] is False


def test_docker_image_is_not_offered_pypi_updates(docker_studio):
    _write(docker_studio / "etc/unsloth-studio-image", "unsloth/unsloth\n")
    status = update_status.get_studio_update_status("2026.12.1")
    assert status["install_source"] == "docker"
    assert status["can_show_web_notification"] is False


def test_editable_checkout_without_image_provenance_stays_local(docker_studio):
    status = update_status.get_studio_install_source_status("2026.12.1")
    assert status["install_source"] == "editable"
    assert status["reason"] == "local_source"
    assert "docker_image" not in status


def test_undecodable_image_file_is_treated_as_absent(docker_studio):
    path = docker_studio / "etc/unsloth-studio-image"
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(b"\x80\xff\n")
    status = update_status.get_studio_install_source_status("2026.12.1")
    assert status["install_source"] == "editable"
    assert "docker_image" not in status


def test_pypi_install_without_image_provenance_stays_pypi(tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    dist_info = site / "unsloth-2026.12.1.dist-info"
    _write(site / "unsloth/__init__.py", "")
    _write(dist_info / "METADATA", "Name: unsloth\nVersion: 2026.12.1\n")
    _write(dist_info / "RECORD", "unsloth/__init__.py,,\n")
    monkeypatch.setattr(update_status, "distribution", lambda name: PathDistribution(dist_info))
    monkeypatch.setattr(update_status, "DOCKER_IMAGE_FILE", tmp_path / "missing", raising = False)
    update_status.reset_install_source_cache()
    status = update_status.get_studio_install_source_status("2026.12.1")
    update_status.reset_install_source_cache()
    assert status["install_source"] == "pypi"
    assert "docker_image" not in status


CONTAINER_ROOT = "308 68 0:46 / / rw,relatime - overlay overlay rw,lowerdir=/l,upperdir=/u"
UNNAMED = "ab7e206f51c7bda7214303a936bc83f61f7dacc6a87e1bc1d9387cc967b19979"
PODS = "/var/lib/kubelet/pods/0c1d/volumes"


def _mount(
    root: str,
    point: str,
    fs_type: str = "ext4",
) -> str:
    point = point.replace(" ", "\\040")
    return f"351 308 8:1 {root} {point} rw,relatime master:1 - {fs_type} /dev/sda1 rw"


@pytest.fixture
def ephemeral_home(docker_studio, monkeypatch):
    home = docker_studio / "studio home"
    home.mkdir()
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(home))
    _write(docker_studio / "etc/unsloth-studio-image", "unsloth/unsloth\n")
    mountinfo = docker_studio / "mountinfo"
    monkeypatch.setattr(docker_data, "MOUNTINFO", str(mountinfo))

    def read(*mounts: str, key: str = "home"):
        mountinfo.write_text("\n".join([CONTAINER_ROOT, *mounts]) + "\n", encoding = "utf-8")
        status = update_status.get_studio_install_source_status("2026.12.1")
        return status[f"docker_ephemeral_{key}"]

    read.home = os.path.realpath(home)
    return read


linux_paths = pytest.mark.skipif(os.name == "nt", reason = "mountinfo holds POSIX paths")


@linux_paths
@pytest.mark.parametrize(
    "root, fs_type",
    [
        (f"/var/lib/docker/volumes/{UNNAMED}/_data", "ext4"),
        (f"/volumes/{UNNAMED}/_data", "btrfs"),
        (f"/home/u/.local/share/containers/storage/volumes/{UNNAMED}/_data", "ext4"),
        (f"/var/lib/nerdctl/1935db59/volumes/default/{UNNAMED}/_data", "xfs"),
        (f"{PODS}/kubernetes.io~empty-dir/studio", "ext4"),
        ("/", "tmpfs"),
    ],
)
def test_a_throwaway_mount_is_reported_with_the_folder_to_rescue(ephemeral_home, root, fs_type):
    assert ephemeral_home(_mount(root, ephemeral_home.home, fs_type)) == ephemeral_home.home


@linux_paths
def test_no_mount_on_the_home_is_reported(ephemeral_home):
    assert ephemeral_home() == ephemeral_home.home
    home = ephemeral_home.home
    beside = [_mount("/srv/a", f"{home}/outputs"), _mount("/srv/b", f"{home}-app")]
    assert ephemeral_home(*beside) == home


@linux_paths
@pytest.mark.parametrize(
    "root, fs_type",
    [
        ("/var/lib/docker/volumes/unsloth-studio/_data", "ext4"),
        ("/volumes/deadbeef/_data", "btrfs"),
        ("/home/u/unsloth", "ext4"),
        (f"/docker-desktop-bind-mounts/Ubuntu/{UNNAMED}", "ext4"),
        ("/Users/u/unsloth", "fakeowner"),
        ("/appdata/unsloth", "fuse.shfs"),
        ("/", "ext4"),
        ("/", "nfs4"),
        (f"{PODS}/kubernetes.io~local-volume/pv", "xfs"),
    ],
)
def test_a_named_volume_or_a_host_folder_is_not_reported(ephemeral_home, root, fs_type):
    assert ephemeral_home(_mount(root, ephemeral_home.home, fs_type)) is None


@linux_paths
def test_the_closest_mount_above_the_home_decides(ephemeral_home):
    parent = os.path.dirname(ephemeral_home.home)
    lasting = _mount("/srv/unsloth", parent)
    assert ephemeral_home(lasting) is None
    unnamed = _mount(f"/var/lib/docker/volumes/{UNNAMED}/_data", ephemeral_home.home)
    assert ephemeral_home(unnamed, lasting) == ephemeral_home.home


@linux_paths
def test_a_linked_home_is_followed_to_its_volume(ephemeral_home, monkeypatch):
    link = Path(ephemeral_home.home).with_name("link")
    link.symlink_to(ephemeral_home.home)
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(link))
    assert ephemeral_home(_mount("/srv/unsloth", ephemeral_home.home)) is None


@linux_paths
def test_an_unreadable_mount_table_gives_no_warning(ephemeral_home, monkeypatch, tmp_path):
    assert ephemeral_home("351 308 8:1 / / rw") is None
    monkeypatch.setattr(docker_data, "MOUNTINFO", str(tmp_path / "missing"))
    status = update_status.get_studio_install_source_status("2026.12.1")
    assert status["docker_ephemeral_home"] is None


@linux_paths
def test_projects_and_skills_an_older_image_kept_outside_the_home(
    ephemeral_home, monkeypatch, tmp_path
):
    user = tmp_path / "root"
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.delenv("UNSLOTH_STUDIO_PROJECTS_HOME", raising = False)
    projects, chosen = user / "Documents/Unsloth Studio", tmp_path / "mine"
    skills = user / ".agents/skills"
    monkeypatch.setenv("UNSLOTH_STUDIO_DOCUMENTS_HOME", str(user / "Documents"))
    settings = {"projects_home": str(chosen), "projects_home_history": [str(projects / "old")]}
    monkeypatch.setattr(project_workspace_settings, "_stored_settings", lambda: settings)
    assert (ephemeral_home(key = "projects"), ephemeral_home(key = "skills")) == ([], None)
    for folder in (projects / "old", chosen, skills):
        folder.mkdir(parents = True)
    assert ephemeral_home(key = "projects") == [str(projects), str(chosen)]
    assert ephemeral_home(key = "skills") == str(skills)
    on_host = [_mount("/srv/a", os.path.realpath(folder)) for folder in (projects, skills)]
    assert ephemeral_home(*on_host, key = "projects") == [str(chosen)]
    assert ephemeral_home(*on_host, key = "skills") is None
    assert ephemeral_home(_mount("/srv/b", ephemeral_home.home), key = "projects") == []
    member = AccountContext("a1", "sam", "member")
    assert run_as(member, partial(ephemeral_home, key = "projects")) == [str(projects)]
    monkeypatch.setattr(project_workspace_settings, "_stored_settings", lambda: 1 / 0)
    assert ephemeral_home(key = "projects") == [str(projects)]
    skills.rmdir()
    skills.symlink_to(ephemeral_home.home)
    assert ephemeral_home(key = "skills") is None


@pytest.fixture
def model_volumes(ephemeral_home, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "root"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising = False)
    monkeypatch.setattr(hf_cache_settings, "_portable_cache_home", lambda: None)
    kept = _mount("/var/lib/docker/volumes/unsloth-studio/_data", ephemeral_home.home)

    def read(
        mounts: dict = {},
        home: tuple = (kept,),
        **env: Path,
    ):
        explicit = {key: str(value) for key, value in env.items()}
        monkeypatch.setattr(hf_cache_settings, "_EXPLICIT_CACHE_ENV", explicit)
        named = [_mount(f"/v/volumes/{name}/_data", str(point)) for name, point in mounts.items()]
        ephemeral_home(*home, *named)
        return update_status.get_studio_install_source_status("2026.12.1")["docker_model_volumes"]

    return read


@linux_paths
def test_models_are_reported_even_when_the_data_folder_is_on_a_volume(model_volumes, tmp_path):
    cache = tmp_path / "workspace/.cache/huggingface"
    assert model_volumes(HF_HOME = cache) == [f"unsloth-models:{cache}/hub"]
    for point in (tmp_path / "workspace", cache, cache / "hub"):
        assert model_volumes({"mine": point}, HF_HOME = cache) == []


@linux_paths
@pytest.mark.parametrize("folder", ["opt/hub", "models"])
def test_the_folder_itself_is_mounted_never_the_one_above_it(model_volumes, tmp_path, folder):
    hub = tmp_path / folder
    assert model_volumes(HF_HUB_CACHE = hub) == [f"unsloth-models:{hub}"]


@linux_paths
def test_every_folder_that_holds_models_is_reported_to_the_owner(
    model_volumes, monkeypatch, tmp_path
):
    chosen, earlier, unused = (tmp_path / name for name in ("chosen", "earlier", "unused"))
    monkeypatch.setattr(hf_cache_settings, "_stored_cache_home", lambda: chosen)
    monkeypatch.setattr(hf_cache_settings, "_stored_history", lambda: [earlier, unused])
    (earlier / "hub/models--unsloth--Qwen3-0.6B-GGUF").mkdir(parents = True)
    assert model_volumes() == [f"unsloth-models:{chosen}/hub", f"unsloth-models-2:{earlier}/hub"]
    assert model_volumes({"mine": earlier}) == [f"unsloth-models:{chosen}/hub"]
    member = AccountContext("a1", "sam", "member")
    assert run_as(member, model_volumes) == [f"unsloth-models:{chosen}/hub"]


@linux_paths
def test_unreadable_history_does_not_hide_other_model_folders(model_volumes, monkeypatch, tmp_path):
    active, blocked, saved = (tmp_path / name for name in ("active", "blocked", "saved"))
    monkeypatch.setattr(hf_cache_settings, "_stored_history", lambda: [blocked, saved])
    (saved / "hub/models--org--model").mkdir(parents = True)
    glob = Path.glob

    def scan(path, pattern, **kwargs):
        if path == blocked / "hub":
            raise PermissionError(path)
        return glob(path, pattern, **kwargs)

    monkeypatch.setattr(Path, "glob", scan)
    assert model_volumes(HF_HOME = active) == [
        f"unsloth-models:{active}/hub",
        f"unsloth-models-2:{saved}/hub",
    ]


@linux_paths
def test_a_volume_that_is_already_mounted_is_not_offered_for_a_second_folder(
    model_volumes, monkeypatch, tmp_path
):
    first, second = tmp_path / "first", tmp_path / "second"
    monkeypatch.setattr(hf_cache_settings, "_stored_cache_home", lambda: first)
    monkeypatch.setattr(hf_cache_settings, "_stored_history", lambda: [second])
    (second / "hub/models--unsloth--Qwen3-0.6B-GGUF").mkdir(parents = True)
    kept = {"unsloth-models": first / "hub"}
    assert model_volumes(kept) == [f"unsloth-models-2:{second}/hub"]


@linux_paths
def test_models_inside_a_lost_data_folder_need_no_volume_of_their_own(
    model_volumes, ephemeral_home
):
    inside, beside = (Path(ephemeral_home.home) / "hf", Path(f"{ephemeral_home.home}-hf"))
    assert model_volumes(home = (), HF_HOME = inside) == []
    assert model_volumes(home = (), HF_HOME = beside) == [f"unsloth-models:{beside}/hub"]


@linux_paths
@pytest.mark.parametrize("stuck", ["get_hf_cache_paths", "known_hf_hub_caches"])
def test_a_model_folder_that_never_answers_does_not_hold_up_about(
    model_volumes, monkeypatch, tmp_path, stuck
):
    from hub.services.models import local_inventory

    answer = threading.Event()
    real = getattr(hf_cache_settings, stuck)
    monkeypatch.setattr(local_inventory, "_CUSTOM_FOLDER_SCAN_TIMEOUT_S", 0.2)
    monkeypatch.setattr(local_inventory, "_custom_folder_scans", {})
    monkeypatch.setattr(hf_cache_settings, stuck, lambda: (answer.wait(3), real())[1])
    cache = tmp_path / "workspace/.cache/huggingface"
    try:
        assert model_volumes(HF_HOME = cache) == []
    finally:
        answer.set()


@linux_paths
@pytest.mark.parametrize("via_api_key", [False, True])
def test_an_api_key_does_not_get_the_model_folders(
    model_volumes, monkeypatch, tmp_path, via_api_key
):
    import main
    from fastapi.security import HTTPAuthorizationCredentials
    from fastapi.testclient import TestClient

    token = "sk-unsloth-key" if via_api_key else "session"
    bearer = HTTPAuthorizationCredentials(scheme = "Bearer", credentials = token)
    monkeypatch.setitem(main.app.dependency_overrides, main.get_current_subject, lambda: "unsloth")
    monkeypatch.setitem(main.app.dependency_overrides, authentication.security, lambda: bearer)
    volumes = model_volumes(HF_HOME = tmp_path / "workspace/.cache/huggingface")
    lost = {
        "docker_ephemeral_home": "/root/.unsloth/studio",
        "docker_ephemeral_projects": ["/srv/shop"],
        "docker_ephemeral_skills": "/root/.agents/skills",
        "docker_model_volumes": volumes,
    }
    monkeypatch.setattr(update_status, "_docker_ephemeral_data", lambda: lost)
    answer = TestClient(main.app).get("/api/studio/install-source")
    assert answer.status_code == 200
    assert answer.json()["install_source"] == "docker"
    assert volumes
    for name, paths in lost.items():
        assert bool(answer.json()[name]) is not via_api_key, name
        assert via_api_key or answer.json()[name] == paths


@linux_paths
def test_the_start_log_gets_the_volumes_about_shows(model_volumes, tmp_path, capsys):
    shown = model_volumes(HF_HOME = tmp_path / "workspace/.cache/huggingface")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", ["docker_data"])
        runpy.run_module("utils.docker_data", run_name = "__main__")
    # A background thread of an earlier test may log a line in between.
    printed = [x for x in capsys.readouterr().out.splitlines() if str(tmp_path) in x]
    assert printed == shown != []
