# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Install lines for the user's own terminal, where Studio's own uv is not on PATH."""

import importlib.util
import shlex
import sys

import pytest

from core.inference import claude_agent
from utils import claude_agent_runtime, llm_compressor_export, mlx_repair, paths, s3_runtime


def _llm_compressor_line():
    probe = llm_compressor_export.probe_llm_compressor_for_compressed_export()
    return probe["workspace_install_command"]


HINTS = {
    "claude agent status": claude_agent.sdk_missing,
    "claude agent repair": claude_agent_runtime.manual_command,
    "llm-compressor": _llm_compressor_line,
    "s3": s3_runtime.s3_install_message,
}


@pytest.fixture
def no_pip(monkeypatch):
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "pip" else find_spec(name, *a)
    )


@pytest.mark.parametrize("studios_own", [True, False])
@pytest.mark.parametrize("hint", HINTS)
def test_the_hint_names_studios_own_uv_by_its_path(
    monkeypatch, tmp_path, no_pip, hint, studios_own
):
    uv = tmp_path / ("uv" if studios_own else "bin") / mlx_repair._UV_NAME
    monkeypatch.setattr(paths, "studio_root", lambda: tmp_path)
    monkeypatch.setattr(mlx_repair.shutil, "which", lambda name: str(uv) if name == "uv" else None)
    line = HINTS[hint]()
    assert (str(uv) in line) is studios_own, line
    assert "pip install --python" in line, line


def test_a_path_with_a_space_stays_one_word(monkeypatch):
    parts = ["/opt/my tools/uv", "pip", "install", "a>=1,<=2"]
    monkeypatch.setattr(mlx_repair.os, "name", "posix")
    assert shlex.split(mlx_repair.shell_line(parts)) == parts
    monkeypatch.setattr(mlx_repair.os, "name", "nt")
    line = mlx_repair.shell_line(["C:\\My Tools\\uv.exe", *parts[1:]])
    assert line == '& "C:\\My Tools\\uv.exe" pip install "a>=1,<=2"'


@pytest.mark.parametrize(
    ("folder", "variable", "google", "colab"),
    [
        (True, None, "absent", False),
        (True, None, "without colab", False),
        (True, None, "with colab", True),
        (True, "COLAB_JUPYTER_IP", "absent", True),
        (True, "COLAB_BACKEND_URL", "absent", True),
        (False, "COLAB_JUPYTER_IP", "with colab", False),
    ],
)
def test_a_content_folder_alone_is_not_colab(
    monkeypatch, tmp_path, folder, variable, google, colab
):
    import main

    for name in ("COLAB_BACKEND_URL", "COLAB_JUPYTER_IP"):
        monkeypatch.delenv(name, raising = False)
    if variable:
        monkeypatch.setenv(variable, "x")
    for name in [name for name in sys.modules if name.split(".")[0] == "google"]:
        monkeypatch.delitem(sys.modules, name)
    if google != "absent":
        package = tmp_path / "google" / ("colab" if google == "with colab" else "other")
        package.mkdir(parents = True)
        for place in (package, package.parent):
            (place / "__init__.py").write_text("")
    monkeypatch.setattr(sys, "path", [str(tmp_path)])
    monkeypatch.setattr(sys, "path_hooks", list(sys.path_hooks))
    monkeypatch.setattr(main.os.path, "isdir", lambda path: folder and path == "/content")
    assert main._runs_in_colab() is colab
