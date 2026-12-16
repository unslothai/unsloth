# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
from importlib.metadata import PathDistribution
from pathlib import Path

import pytest

from utils import update_status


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
