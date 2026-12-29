# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A full disk is named as one on Windows too, whatever language Windows speaks: chat, image and video downloads."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from core.inference.diffusion_component_fetch import component_fetch_error, fetch_failure_kind
from hub.utils import download_registry
from utils.datasets.memory_fallback import is_disk_full

GERMAN = "Es steht nicht genug Speicherplatz auf dem Datenträger zur Verfügung."
FRENCH = "Espace insuffisant sur le disque."
WINDOWS = [
    "Data processing error: IO Error: There is not enough space on the disk. (os error 112)",
    f"Data processing error: IO Error: {GERMAN} (os error 112)",
    f"Data processing error: IO Error: {FRENCH} (os error 112)",
    "Data processing error: IO Error: Der Datenträger ist voll. (os error 39)",
    f"OSError: [WinError 112] {GERMAN}",
]


@pytest.fixture
def system(monkeypatch):
    def set_to(platform):
        try:
            from hub.utils import disk_full
        except ImportError:  # main has no such module
            return
        monkeypatch.setattr(disk_full, "sys", SimpleNamespace(platform = platform))

    return set_to


@pytest.mark.parametrize("text", WINDOWS)
def test_a_chat_model_download_says_the_disk_is_full(system, text):
    system("win32")
    message = download_registry.humanize_worker_error(f"Traceback\nRuntimeError: {text}")
    assert message.startswith("Not enough disk space")
    assert "Free up space and try again" in message


@pytest.mark.parametrize("text", WINDOWS)
def test_an_image_or_video_part_says_the_disk_is_full(system, text):
    system("win32")
    error = component_fetch_error("vae", "org/model", RuntimeError(text))
    assert error.kind == "disk_full"
    assert "Free up space and try again" in str(error)


@pytest.mark.parametrize("text", WINDOWS)
def test_a_text_encoder_file_says_the_disk_is_full(system, text):
    from core.inference.diffusion_te_prequant import disk_full_detail
    system("win32")
    assert disk_full_detail(text, None, local_files_only = True)


@pytest.mark.parametrize("code", [112, 39])
def test_the_error_number_alone_is_enough(code):
    error = OSError(22, "Der Datenträger ist voll")
    if sys.platform == "win32":
        error = OSError(None, "Der Datenträger ist voll", None, code)
    else:
        error.winerror = code
    assert fetch_failure_kind(error) == "disk_full"
    assert is_disk_full(error)


@pytest.mark.parametrize("platform", ["linux", "darwin"])
@pytest.mark.parametrize(
    "text", ["Host is down (os error 112)", "Directory not empty (os error 39)"]
)
def test_the_same_numbers_mean_something_else_on_linux(system, platform, text):
    system(platform)
    assert fetch_failure_kind(RuntimeError(text)) != "disk_full"
    assert download_registry.humanize_worker_error(text) == text


@pytest.mark.parametrize("platform", ["win32", "linux"])
@pytest.mark.parametrize(
    "text",
    [
        "",
        "file not found (os error 2)",
        "no route (os error 1120)",
        "busy (os error 280)",
        "HTTP 404",
    ],
)
def test_other_errors_stay_what_they_were(system, platform, text):
    system(platform)
    assert fetch_failure_kind(RuntimeError(text)) != "disk_full"
    assert download_registry.humanize_worker_error(text) == text


@pytest.mark.parametrize("text", ["[Errno 122] quota", "Disc quota exceeded (os error 69)"])
def test_a_used_up_quota_counts_as_a_full_disk(text):
    from core.inference.diffusion_te_prequant import disk_full_detail
    assert disk_full_detail(text, None, local_files_only = True)
    assert fetch_failure_kind(RuntimeError(text)) == "disk_full"
