# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A model's tool call may name a share; probing one makes Windows sign in to its host."""

import ntpath
import os
import types

import pytest

from core.inference import browser_agent, tools, view_image
from utils.paths.path_utils import is_network_or_device_path

HOST = "evil.example"
SHARES = [
    rf"\\{HOST}\share\x.py",
    f"//{HOST}/share/x.py",
    rf"\/{HOST}\share/x.py",
    rf"\\?\UNC\{HOST}\share\x.py",
    f"//?/UNC/{HOST}/share/x.py",
    rf"\??\UNC\{HOST}\share\x.py",
]
WORKDIR = r"C:\work\chat"


class _WindowsOs(types.SimpleNamespace):
    def __getattr__(self, name):
        return getattr(os, name)


@pytest.fixture
def touched(monkeypatch):
    """Windows path rules on any host; every disk probe is recorded and none is made."""
    seen = []

    def probe(answer):
        def call(path, *_args, **_kwargs):
            seen.append(str(path))
            return answer(path)

        return call

    path = types.ModuleType("path")
    path.__dict__.update({k: v for k, v in vars(ntpath).items() if not k.startswith("__")})
    path.realpath = probe(ntpath.normpath)
    path.exists = path.lexists = path.isfile = path.isdir = probe(lambda _path: False)

    def missing(target):
        raise FileNotFoundError(target)

    fake = _WindowsOs(
        path = path,
        sep = "\\",
        open = probe(missing),
        stat = probe(missing),
        access = probe(lambda _path: False),
        supports_dir_fd = set(),
    )
    for module in (tools, view_image, browser_agent):
        monkeypatch.setattr(module, "os", fake)
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: WORKDIR)
    monkeypatch.setattr(tools, "resolve_sandbox_workdir", lambda session_id = None: WORKDIR)
    monkeypatch.setattr(tools.os_sandbox, "trusted_tool_folder_roots", lambda: ())
    return seen


def _reached(seen):
    return [path for path in seen if HOST in path and is_network_or_device_path(path)]


@pytest.mark.parametrize("path", SHARES + [f"/mnt/data/{share}" for share in SHARES])
def test_file_tools_refuse_a_share_before_touching_it(touched, path):
    assert view_image.view_image(path, WORKDIR).startswith("Error: ")
    target, error = tools._edit_file_resolve(path, None, False)
    assert target is None or target.startswith(WORKDIR)
    with pytest.raises(ValueError):
        browser_agent._workspace_file_request(path, None)
    assert touched
    assert not _reached(touched)


@pytest.mark.parametrize("path", SHARES)
def test_command_and_output_paths_are_not_probed(touched, path):
    assert tools._with_script_runner(path) == path
    tools._missing_path_hint(f"FileNotFoundError: No such file or directory: '{path}'", WORKDIR)
    assert not _reached(touched)


@pytest.mark.parametrize("path", SHARES)
def test_approval_card_does_not_probe_a_share(touched, monkeypatch, path):
    monkeypatch.setattr(tools.os_sandbox, "cached_tool_capability", lambda _name: (True, ""))
    for name, arguments in (
        ("python", {"code": f"open({path!r}).read()"}),
        ("terminal", {"command": f"cat '{path}'"}),
    ):
        assert tools._host_path_operands(name, next(iter(arguments.values())))
        assert tools.approval_sandbox_paths(name, arguments).card() == {"read": [], "write": []}
    assert not _reached(touched)


def test_script_in_a_trusted_folder_on_a_share_still_runs(touched, monkeypatch):
    root = r"\\nas\team\skills"
    monkeypatch.setattr(tools.os_sandbox, "trusted_tool_folder_roots", lambda: (root,))
    monkeypatch.setattr(tools.os_sandbox, "_is_within", lambda path, base: path.startswith(base))
    monkeypatch.setattr(tools.os.path, "isfile", lambda _path: True)
    command = "//nas/team/skills/run.py --x"
    assert tools._with_script_runner(command) == f"python {command}"


def test_file_uri_naming_a_share_is_not_probed(touched):
    path = browser_agent.workspace_path_of(f"file:////{HOST}/share/x.html")
    assert path == f"//{HOST}/share/x.html"
    with pytest.raises(ValueError):
        browser_agent._workspace_file_request(path, None)
    assert not _reached(touched)


@pytest.mark.parametrize(
    "workdir, real, path",
    [
        (r"\\nas\team\proj", r"\\nas\team\proj", r"\\nas\team\proj\src\a.py"),
        (r"\\nas\team\proj", r"\\nas\team\proj", "//nas/team/proj/src/a.py"),
        (r"Z:\proj", r"\\nas\team\proj", r"\\nas\team\proj\src\a.py"),
        (r"Z:\proj", r"\\nas\team\proj", r"src\a.py"),
        (WORKDIR, WORKDIR, rf"\\?\{WORKDIR}\src\a.py"),
    ],
)
def test_a_project_on_a_share_still_opens(touched, monkeypatch, workdir, real, path):
    def realpath(value, **_kwargs):
        text = ntpath.normpath(value)
        touched.append(text)
        if text.startswith("\\\\?\\"):
            text = text[4:]
        return real + text[len(workdir) :] if text.startswith(workdir) else text

    monkeypatch.setattr(tools.os.path, "realpath", realpath)
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: workdir)
    target, error = tools._edit_file_resolve(path, None, False)
    assert not error
    assert target.lower() == (real + r"\src\a.py").lower()
    view_image.view_image(path, workdir)
    assert any(p.lower() == target.lower() for p in touched)


def test_full_access_edit_keeps_reaching_a_share(touched):
    target, error = tools._edit_file_resolve(r"\\nas\team\a.py", None, True)
    assert (target, error) == (r"\\nas\team\a.py", "")
