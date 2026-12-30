# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pathlib
import tomllib

import pytest
from packaging.requirements import Requirement

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
NO_TORCH = REPO_ROOT / "studio" / "backend" / "requirements" / "no-torch-runtime.txt"

PLATFORMS = {
    "macos_x86_64": ("darwin", "x86_64"),
    "macos_arm64": ("darwin", "arm64"),
    "linux_x86_64": ("linux", "x86_64"),
    "linux_aarch64": ("linux", "aarch64"),
    "win_amd64": ("win32", "AMD64"),
    "win_arm64": ("win32", "ARM64"),
}


def _sources():
    lines = [
        line.split("#", 1)[0].strip() for line in NO_TORCH.read_text(encoding = "utf-8").splitlines()
    ]
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding = "utf-8"))["project"]
    return {
        "no-torch-runtime.txt": [line for line in lines if line],
        "pyproject[huggingfacenotorch]": project["optional-dependencies"]["huggingfacenotorch"],
    }


SOURCES = _sources()


def _sentencepiece(lines, platform, python):
    sys_platform, machine = PLATFORMS[platform]
    env = {
        "python_version": python,
        "python_full_version": python + ".0",
        "sys_platform": sys_platform,
        "platform_machine": machine,
    }
    live = [
        r
        for r in map(Requirement, lines)
        if r.name.lower() == "sentencepiece" and (r.marker is None or r.marker.evaluate(env))
    ]
    assert len(live) == 1, (platform, python, [str(r) for r in live])
    return live[0].specifier


@pytest.mark.parametrize("source", sorted(SOURCES))
@pytest.mark.parametrize("python", ["3.10", "3.11", "3.12", "3.13", "3.14"])
@pytest.mark.parametrize("platform", sorted(PLATFORMS))
def test_sentencepiece_resolves_to_a_release_with_a_wheel(source, python, platform):
    if source == "no-torch-runtime.txt" and not platform.startswith("macos"):
        pytest.skip("only MLX reads it without PyTorch")
    specifier = _sentencepiece(SOURCES[source], platform, python)
    if platform == "macos_x86_64":
        assert not specifier.contains(
            "0.2.3"
        ), f"{source} lets Intel macOS resolve sentencepiece 0.2.3"
        assert specifier.contains("0.2.2"), (source, str(specifier))
    else:
        assert specifier.contains("0.2.3"), (source, platform, str(specifier))
