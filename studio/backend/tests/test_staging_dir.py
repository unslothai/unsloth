# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import sys

import pytest

from integrations.blender import runtime as blender
from utils import llama_cpp_source, staging_dir


def test_a_windows_staging_folder_inherits_and_is_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        staging_dir.tempfile, "mkdtemp", lambda **_: pytest.fail("mkdtemp blocks inheritance")
    )
    modes, mkdir = [], os.mkdir
    monkeypatch.setattr(
        staging_dir.os, "mkdir", lambda path, *mode: (modes.append(mode), mkdir(path, *mode))
    )
    with pytest.raises(RuntimeError), staging_dir.staging_dir(tmp_path, ".x-") as staged:
        (staged / "file").write_text("x")
        assert staged.parent == tmp_path and staged.name.startswith(".x-")
        raise RuntimeError
    # Any explicit 0o700 is what gives a Windows folder its administrators-only permissions.
    assert modes == [()] and not staged.exists()


@pytest.mark.parametrize("module", [blender, llama_cpp_source])
def test_published_sources_are_staged_in_an_inheriting_folder(module):
    assert module.staging_dir is staging_dir.staging_dir and not hasattr(module, "tempfile")
