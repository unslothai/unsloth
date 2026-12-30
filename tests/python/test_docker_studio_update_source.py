# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-Present the Unsloth team. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER = REPO_ROOT / "docker"
IMAGE_FILE = "/etc/unsloth-studio-image"


def _image_file_run(dockerfile: Path) -> str:
    text = dockerfile.read_text(encoding = "utf-8")
    match = re.search(r"^RUN ((?:.*\\\n)*.*" + re.escape(IMAGE_FILE) + r".*)$", text, re.M)
    assert match, f"{dockerfile.name} does not record its image in {IMAGE_FILE}"
    return match.group(1)


def test_backend_reads_the_file_the_images_write():
    source = (REPO_ROOT / "studio/backend/utils/update_status.py").read_text(encoding = "utf-8")
    assert f'Path("{IMAGE_FILE}")' in source


def test_nvidia_image_records_its_repo_and_ships_the_updater():
    text = (DOCKER / "Dockerfile.studio").read_text(encoding = "utf-8")
    assert f'echo "unsloth/unsloth" > {IMAGE_FILE}' in _image_file_run(DOCKER / "Dockerfile.studio")
    assert "COPY unsloth_studio_update.sh /usr/local/bin/unsloth-studio-update" in text


@pytest.mark.skipif(shutil.which("sh") is None, reason = "needs sh")
@pytest.mark.parametrize(
    "gfx, image",
    [
        ("", "unsloth/unsloth-rocm:studio"),
        ("gfx906", "unsloth/unsloth-rocm:gfx906-studio"),
        ("gfx1151", "unsloth/unsloth-rocm:gfx1151-studio"),
    ],
)
def test_rocm_image_records_the_tag_it_is_published_under(tmp_path, gfx, image):
    run = _image_file_run(DOCKER / "Dockerfile.studio-rocm")
    build = tmp_path / "unsloth-rocm-build"
    build.write_text(
        f'TORCH_INDEX_URL=x\nTORCH_SPEC="torch"\nROCM_GFX={gfx}\nROCM_VERSION=7.2\n',
        encoding = "utf-8",
    )
    out = tmp_path / "unsloth-studio-image"
    run = run.replace("/etc/unsloth-rocm-build", str(build)).replace(IMAGE_FILE, str(out))
    subprocess.run(["sh", "-ec", run], check = True)
    assert out.read_text(encoding = "utf-8").strip() == image
    assert "COPY unsloth_studio_update.sh" not in (DOCKER / "Dockerfile.studio-rocm").read_text(
        encoding = "utf-8"
    )
