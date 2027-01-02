# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tests for `unsloth start` — config merging and launch env, no network."""

from __future__ import annotations

import errno
import http.client
import http.server
import io
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


import pytest
import typer
from typer.testing import CliRunner

import unsloth_cli.commands.start as start

BASE = "http://127.0.0.1:8888"
_REAL_SERVER_LOADS_MLX = start._server_loads_mlx
MODEL = {"id": "unsloth/gemma-4-26B-A4B-it-GGUF", "context_length": 131072}


def _assert_env_set(output: str, name: str, value: str) -> None:
    needle = f'$env:{name} = "{value}"' if os.name == "nt" else f"export {name}={value}"
    # Whole lines: a substring check let `export NAME=a` pass for `export NAME=a:suffix` on POSIX only.
    lines = [line.strip() for line in output.splitlines()]
    assert needle in lines, f"{needle!r} not found in:\n{output}"


def _assert_env_unset(output: str, name: str) -> None:
    needle = f"Remove-Item Env:{name}" if os.name == "nt" else f"unset {name}"
    assert needle in output, f"{needle!r} not found in:\n{output}"


def _assert_env_kept(output: str, name: str) -> None:
    needle = f"Remove-Item Env:{name}" if os.name == "nt" else f"unset {name}"
    assert needle not in output, f"{needle!r} unexpectedly found in:\n{output}"


def _assert_env_cwd(output: str, name: str) -> None:
    needle = f"$env:{name} = (Get-Location).Path" if os.name == "nt" else f'export {name}="$PWD"'
    assert needle in output, f"{needle!r} not found in:\n{output}"


def _launch_command(output: str) -> list:
    last = [ln for ln in output.splitlines() if ln.strip()][-1]
    parts = shlex.split(last)
    for i, part in enumerate(parts):
        name = part.partition("=")[0]
        if "=" not in part or not name.replace("_", "").isalnum():
            return parts[i:]
    return []


def _fake_claude(monkeypatch, version_output: str) -> None:
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start, "_probe_env", lambda **_: {})
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout = version_output),
    )


def _path_aware_which(binaries: dict):
    # A which() fake that resolves a name only when its directory is on PATH at call time.
    def _which(name):
        directory = binaries.get(name)
        if directory is None:
            return None
        entries = os.environ.get("PATH", "").split(os.pathsep)
        # os.path.join, not Path(): pathlib raises under a simulated os.name.
        return os.path.join(str(directory), name) if str(directory) in entries else None

    return _which


def _simulate_windows(monkeypatch) -> None:
    # Flipping os.name makes pathlib build the non-native flavour and raise; pin the host class.
    monkeypatch.setattr(start, "Path", type(Path()))
    monkeypatch.setattr(start.os, "name", "nt")


def test_claude_flags_passed_to_supported_claude(monkeypatch):
    _fake_claude(monkeypatch, "2.1.98 (Claude Code)\n")
    assert start._claude_flags(MODEL["id"]) == [
        "--exclude-dynamic-system-prompt-sections",
        "--settings",
        start._claude_settings_overlay(MODEL["id"]),
    ]


def test_claude_dynamic_sections_skipped_on_old_claude(monkeypatch):
    _fake_claude(monkeypatch, "2.0.14 (Claude Code)\n")
    assert start._claude_flags(MODEL["id"]) == [
        "--settings",
        start._claude_settings_overlay(MODEL["id"]),
    ]


def test_claude_settings_retained_on_unparseable_version(monkeypatch):
    _fake_claude(monkeypatch, "weird build string\n")
    assert start._claude_flags(MODEL["id"]) == [
        "--settings",
        start._claude_settings_overlay(MODEL["id"]),
    ]


def test_claude_flags_detected_when_version_not_first_token(monkeypatch):
    _fake_claude(monkeypatch, "claude version 2.1.98\n")
    assert start._claude_flags(MODEL["id"]) == [
        "--exclude-dynamic-system-prompt-sections",
        "--settings",
        start._claude_settings_overlay(MODEL["id"]),
    ]


def test_claude_settings_overlay_pins_served_model():
    # A user's availableModels allowlist would reject --model; only a NON-EMPTY override takes effect.
    overlay = json.loads(start._claude_settings_overlay(MODEL["id"]))
    assert overlay["availableModels"] == [MODEL["id"]]


def test_claude_settings_overlay_pins_local_routing_and_auth():
    local_env = start._claude_local_env(BASE, "sk-unsloth-test", MODEL)
    overlay = json.loads(start._claude_settings_overlay(MODEL["id"], local_env))
    for name, value in local_env.items():
        assert overlay["env"][name] == value
    assert overlay["env"]["ANTHROPIC_BASE_URL"] == BASE
    assert overlay["env"]["ANTHROPIC_AUTH_TOKEN"] == "sk-unsloth-test"
    for name in start._CLAUDE_ENV_UNSET:
        assert overlay["env"][name] == ""
    assert overlay["env"]["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "0"
    assert overlay["env"]["CLAUDE_CODE_TOTAL_TOKENS_REMINDER"] == "off"
    assert overlay["env"]["CLAUDE_CODE_SUBAGENT_MODEL"] == "inherit"


@pytest.mark.parametrize(
    ("window", "output"), [(32768, "8192"), (65536, "16384"), (98304, None), (131072, None)]
)
def test_claude_local_env_leaves_room_to_compact_a_small_window(window, output):
    local_env = start._claude_local_env(
        BASE, "sk-unsloth-test", {**MODEL, "context_length": window}
    )
    assert local_env.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS") == output
    assert "CLAUDE_CODE_MAX_OUTPUT_TOKENS" not in start._claude_local_env(
        BASE, "sk-unsloth-test", {"id": MODEL["id"]}
    )


def test_claude_settings_files_preserve_concurrent_sessions(tmp_path):
    first_env = start._claude_local_env("http://127.0.0.1:8001", "first-key", MODEL)
    second_env = start._claude_local_env("http://127.0.0.1:8002", "second-key", MODEL)
    first = start._write_claude_settings(tmp_path, MODEL["id"], first_env)
    second = start._write_claude_settings(tmp_path, MODEL["id"], second_env)
    assert first != second
    assert json.loads(first.read_text())["env"]["ANTHROPIC_AUTH_TOKEN"] == "first-key"
    assert json.loads(second.read_text())["env"]["ANTHROPIC_AUTH_TOKEN"] == "second-key"


@pytest.mark.parametrize(
    ("window", "flags", "disabled"),
    [
        (20_480, ["--lean"], True),
        (32_768, [], True),
        (39_936, [], True),
        (40_000, [], False),
        (20_480, ["--lean", "--permission-mode", "auto"], False),
        (20_480, ["--lean", "--permission-mode=default"], False),
        (20_480, ["--lean", "--yolo"], False),
        (20_480, ["--lean", "--settings", '{"permissions": {"defaultMode": "auto"}}'], False),
        (20_480, ["--lean", "--settings", '{"permissions": {"allow": ["Bash(ls)"]}}'], True),
    ],
)
def test_claude_turns_auto_mode_off_when_its_check_cannot_fit(fake_studio, window, flags, disabled):
    fake_studio.state["models"] = [{**MODEL, "context_length": window}]
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", *flags])
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    settings = json.loads(Path(command[command.index("--settings") + 1]).read_text())
    permissions = settings.get("permissions", {})
    assert (permissions.get("disableAutoMode") == "disable") is disabled
    assert ("Auto mode is off" in result.output) is disabled
    assert ("Your allow rules apply instead." in result.output) is disabled
    if "--settings" in flags:
        forwarded = json.loads(flags[flags.index("--settings") + 1])["permissions"]
        assert forwarded.items() <= permissions.items()


def test_claude_subagent_settings_turn_auto_mode_off_on_a_small_window(monkeypatch, tmp_path):
    monkeypatch.delenv("WSL_DISTRO_NAME", raising = False)
    server_env = {
        "UNSLOTH_CLAUDE_SUBAGENT_BASE_URL": BASE,
        "UNSLOTH_CLAUDE_SUBAGENT_API_KEY": "secret",
        "UNSLOTH_CLAUDE_SUBAGENT_MODEL": MODEL["id"],
        "UNSLOTH_CLAUDE_SUBAGENT_CONTEXT_WINDOW": "20480",
    }
    plugin = start.write_claude_subagent_plugin(tmp_path, server_env)
    settings = json.loads(next(plugin.glob("settings-*.json")).read_text())
    assert settings["permissions"] == {"disableAutoMode": "disable"}


def test_install_agent_prompts_then_installs(monkeypatch):
    monkeypatch.setattr(start.os, "name", "posix")
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: True))
    monkeypatch.setattr(start.typer, "confirm", lambda *a, **k: True)
    monkeypatch.setattr(start, "_npm_executable", lambda: "/usr/local/bin/npm")
    monkeypatch.setattr(start, "_managed_node_tools", lambda: None)
    ran = []
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda command, *a, **k: ran.append(command) or SimpleNamespace(returncode = 0),
    )
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")
    executable = start._install_agent("codex", "npm install -g @openai/codex")
    assert executable == "/usr/local/bin/codex"
    assert ran == [["/usr/local/bin/npm", "install", "-g", "@openai/codex"]]


def test_install_agent_uses_powershell_on_windows(monkeypatch):
    monkeypatch.setattr(start.os, "name", "nt")
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: True))
    monkeypatch.setattr(start.typer, "confirm", lambda *a, **k: True)
    ran = []
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda command, *a, **k: ran.append(command) or SimpleNamespace(returncode = 0),
    )
    monkeypatch.setattr(start.shutil, "which", lambda _: r"C:\Users\samle\bin\hermes.exe")

    install_hint = "& ([scriptblock]::Create((irm https://x/install.ps1))) -SkipSetup"
    executable = start._install_agent("hermes", install_hint)

    assert executable == r"C:\Users\samle\bin\hermes.exe"
    assert ran == [
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", install_hint]
    ]


def test_install_agent_windows_failure_hints_execution_policy(monkeypatch, capsys):
    _simulate_windows(monkeypatch)
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: True))
    monkeypatch.setattr(start.typer, "confirm", lambda *a, **k: True)
    monkeypatch.setattr(
        start, "_npm_executable", lambda: r"C:\Users\me\AppData\Roaming\npm\npm.cmd"
    )
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode = 1),
    )
    monkeypatch.setattr(start.shutil, "which", lambda _: None)

    with pytest.raises(start.typer.Exit):
        start._install_agent("codex", "npm install -g @openai/codex")

    err = capsys.readouterr().err
    assert "Install command failed" in err
    assert "Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned" in err


def test_install_command_uses_resolved_npm_cmd_on_windows(monkeypatch):
    _simulate_windows(monkeypatch)
    monkeypatch.setattr(start, "_npm_executable", lambda: r"C:\Managed Node\npm.cmd")

    command, env = start._install_command(start._npm_install_hint("@openai/codex"))

    assert command == [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        "& 'C:\\Managed Node\\npm.cmd' install -g '@openai/codex'",
    ]
    assert env is not None


def test_install_command_keeps_an_apostrophe_in_a_windows_prefix(monkeypatch):
    _simulate_windows(monkeypatch)
    monkeypatch.setattr(start, "_npm_executable", lambda: r"C:\Managed Node\npm.cmd")
    prefix = r"C:\Users\O'Brien\AppData\Roaming\npm"
    hint = start._npm_install_hint("@openai/codex@latest", prefix = prefix)

    command, _ = start._install_command(hint)

    assert command[-1] == (
        "& 'C:\\Managed Node\\npm.cmd' install -g --prefix "
        "'C:\\Users\\O''Brien\\AppData\\Roaming\\npm' '@openai/codex@latest'"
    )


def test_install_agent_posix_failure_omits_execution_policy_hint(monkeypatch, capsys):
    monkeypatch.setattr(start.os, "name", "posix")
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: True))
    monkeypatch.setattr(start.typer, "confirm", lambda *a, **k: True)
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode = 1),
    )

    with pytest.raises(start.typer.Exit):
        start._install_agent("codex", "npm install -g @openai/codex")

    err = capsys.readouterr().err
    assert "Install command failed" in err
    assert "Set-ExecutionPolicy" not in err


def test_npm_install_hint_uses_user_prefix_on_posix(monkeypatch, tmp_path):
    monkeypatch.setattr(start.os, "name", "posix")
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)

    hint = start._npm_install_hint("@openai/codex")

    assert shlex.split(hint) == [
        "npm",
        "install",
        "-g",
        "--prefix",
        str(tmp_path / ".local"),
        "@openai/codex",
    ]


@pytest.mark.skipif(os.name == "nt", reason = "managed node layout is POSIX")
def test_npm_executable_uses_studio_managed_node(monkeypatch, tmp_path):
    start.ensure_studio_backend_path()
    from utils import node_runtime

    managed_bin = tmp_path / "node" / "bin"
    managed_bin.mkdir(parents = True)
    node = managed_bin / "node"
    npm = managed_bin / "npm"
    node.touch()
    npm.touch()
    node.chmod(0o755)
    npm.chmod(0o755)
    monkeypatch.setattr(start.shutil, "which", lambda _: None)
    monkeypatch.setattr(node_runtime, "managed_node_binary", lambda: node)
    monkeypatch.setattr(node_runtime, "resolve_node_executable", lambda: str(node))

    assert start._npm_executable() == str(npm)


@pytest.mark.skipif(os.name == "nt", reason = "WSL scenario")
def test_npm_executable_skips_wsl_shim_and_finds_native_npm(monkeypatch):
    native = "/usr/bin/npm"
    shim = "/mnt/c/Program Files/nodejs/npm"
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setenv("PATH", "/mnt/c/Program Files/nodejs:/usr/bin")
    monkeypatch.setattr(start, "_managed_node_tools", lambda: None)

    found = {"/mnt/c/Program Files/nodejs": shim, "/usr/bin": native}

    def fake_which(name, path = None):
        if os.path.isabs(name):
            return name
        for entry in (path or os.environ["PATH"]).split(os.pathsep):
            if entry in found:
                return found[entry]
        return None

    monkeypatch.setattr(start.shutil, "which", fake_which)

    assert start._npm_executable() == native


@pytest.mark.skipif(os.name == "nt", reason = "POSIX hint form")
def test_npm_install_hint_without_resolvable_home(monkeypatch):
    def no_home():
        raise RuntimeError("no home directory")

    monkeypatch.setattr(start.Path, "home", staticmethod(no_home))

    assert start._npm_install_hint("@openai/codex") == "npm install -g @openai/codex"


def test_managed_node_probe_tolerates_unsupported_path_flavour(monkeypatch):
    def unsupported_backend_path():
        raise RuntimeError("unsupported path flavour")

    monkeypatch.setattr(start, "ensure_studio_backend_path", unsupported_backend_path)

    assert start._managed_node_tools() is None


@pytest.mark.skipif(os.name == "nt", reason = "managed node layout is POSIX")
def test_npm_executable_uses_managed_npm_when_system_node_has_none(monkeypatch, tmp_path):
    start.ensure_studio_backend_path()
    from utils import node_runtime

    managed_bin = tmp_path / "node" / "bin"
    managed_bin.mkdir(parents = True)
    node = managed_bin / "node"
    npm = managed_bin / "npm"
    node.touch()
    npm.touch()
    node.chmod(0o755)
    npm.chmod(0o755)
    monkeypatch.setattr(
        start.shutil,
        "which",
        lambda name: "/usr/bin/node" if name == "node" else None,
    )
    monkeypatch.setattr(node_runtime, "managed_node_binary", lambda: node)
    monkeypatch.setattr(node_runtime, "resolve_node_executable", lambda: str(node))

    assert start._npm_executable() == str(npm)


@pytest.mark.skipif(os.name == "nt", reason = "WSL scenario")
def test_npm_executable_prefers_managed_npm_over_windows_npm_in_wsl(monkeypatch, tmp_path):
    start.ensure_studio_backend_path()
    from utils import node_runtime

    managed_bin = tmp_path / "node" / "bin"
    managed_bin.mkdir(parents = True)
    node = managed_bin / "node"
    npm = managed_bin / "npm"
    node.touch(mode = 0o755)
    npm.touch(mode = 0o755)
    windows_npm = "/mnt/c/Program Files/nodejs/npm"
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setattr(
        start.shutil,
        "which",
        lambda name: windows_npm if name in ("npm", windows_npm) else None,
    )
    monkeypatch.setattr(node_runtime, "managed_node_binary", lambda: node)
    monkeypatch.setattr(node_runtime, "resolve_node_executable", lambda: str(node))

    assert start._npm_executable() == str(npm)


@pytest.mark.skipif(os.name == "nt", reason = "managed node layout is POSIX")
def test_augment_path_includes_studio_managed_node(monkeypatch, tmp_path):
    start.ensure_studio_backend_path()
    from utils import node_runtime

    managed_bin = tmp_path / "node" / "bin"
    managed_bin.mkdir(parents = True)
    node = managed_bin / "node"
    npm = managed_bin / "npm"
    node.touch(mode = 0o755)
    npm.touch(mode = 0o755)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(node_runtime, "managed_node_binary", lambda: node)
    monkeypatch.setattr(node_runtime, "resolve_node_executable", lambda: str(node))
    monkeypatch.setenv("PATH", os.pathsep.join([os.defpath, str(managed_bin)]))

    start._augment_path_with_install_dirs()

    path = os.environ["PATH"].split(os.pathsep)
    assert path[0] == str(managed_bin)
    assert path.count(str(managed_bin)) == 1


def test_install_agent_missing_npm_names_node_requirement(monkeypatch, capsys):
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: True))
    monkeypatch.setattr(start.typer, "confirm", lambda *a, **k: True)
    monkeypatch.setattr(start, "_npm_executable", lambda: None)
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda *a, **k: pytest.fail("should not run an installer without npm"),
    )

    with pytest.raises(start.typer.Exit):
        start._install_agent("codex", "npm install -g @openai/codex")

    err = capsys.readouterr().err
    assert "npm is required" in err
    assert "Unsloth-managed Node" in err
    assert "Install Node.js with npm" in err


def test_install_agent_reports_os_error_without_traceback(monkeypatch, capsys):
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: True))
    monkeypatch.setattr(start.typer, "confirm", lambda *a, **k: True)
    monkeypatch.setattr(start, "_npm_executable", lambda: "/broken/npm")
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(PermissionError("permission denied")),
    )

    with pytest.raises(start.typer.Exit):
        start._install_agent("codex", "npm install -g @openai/codex")

    err = capsys.readouterr().err
    assert "Could not run the install command: permission denied" in err
    assert "Run it yourself, then re-run" in err


@pytest.mark.skipif(os.name == "nt", reason = "POSIX install command")
def test_install_agent_runs_managed_npm_with_its_node_on_path(monkeypatch, tmp_path):
    monkeypatch.setattr(start.os, "name", "posix")
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: True))
    monkeypatch.setattr(start.typer, "confirm", lambda *a, **k: True)
    npm = tmp_path / "managed-node" / "bin" / "npm"
    monkeypatch.setattr(start, "_npm_executable", lambda: str(npm))
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")
    captured = {}

    def run(command, **kwargs):
        captured["command"] = command
        captured["env"] = kwargs["env"]
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(start.subprocess, "run", run)
    hint = start._npm_install_hint("@openai/codex")

    assert start._install_agent("codex", hint) == "/usr/local/bin/codex"
    assert captured["command"] == [
        str(npm),
        "install",
        "-g",
        "--prefix",
        str(tmp_path / ".local"),
        "@openai/codex",
    ]
    assert captured["env"]["PATH"].split(os.pathsep)[0] == str(npm.parent)


def test_install_agent_warns_remote_installer_is_unverified_third_party(monkeypatch, capsys):
    monkeypatch.setattr(start.os, "name", "nt")
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: True))
    monkeypatch.setattr(start.typer, "confirm", lambda *a, **k: False)
    hint = "& ([scriptblock]::Create((irm https://hermes-agent.nousresearch.com/install.ps1))) -SkipSetup"
    assert start._install_agent("hermes", hint) is None
    err = capsys.readouterr().err
    assert "Security warning" in err
    assert "unverified third-party script" in err
    assert "https://hermes-agent.nousresearch.com/install.ps1" in err
    assert "Unsloth does not pin or verify the downloaded content" in err
    assert "Continue only if you trust this source" in err


def test_install_agent_reports_immutable_remote_installer_pin(monkeypatch, capsys):
    monkeypatch.setattr(start.os, "name", "posix")
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: True))
    monkeypatch.setattr(start.typer, "confirm", lambda *a, **k: False)
    assert start._install_agent("hermes", start._HERMES_POSIX_INSTALL_HINT) is None
    err = capsys.readouterr().err
    assert start._HERMES_INSTALL_COMMIT in err
    assert "immutable upstream commit" in err
    assert "does not independently verify or sandbox it" in err
    assert "does not pin or verify" not in err


def test_install_agent_warns_for_package_installer(monkeypatch, capsys):
    monkeypatch.setattr(start.os, "name", "posix")
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: True))
    monkeypatch.setattr(start.typer, "confirm", lambda *a, **k: False)
    assert start._install_agent("codex", "npm install -g @openai/codex") is None
    err = capsys.readouterr().err
    assert "npm install -g @openai/codex" in err
    assert "with your privileges" in err


def test_hermes_install_hint_is_windows_native_on_windows(monkeypatch):
    monkeypatch.setattr(start.os, "name", "nt")

    assert start._hermes_install_hint() == (
        f"& ([scriptblock]::Create((irm {start._HERMES_INSTALL_BASE}/install.ps1)))"
        f" -SkipSetup -Commit {start._HERMES_INSTALL_COMMIT}"
    )


def test_hermes_install_hint_is_bash_on_posix(monkeypatch):
    monkeypatch.setattr(start.os, "name", "posix")

    assert start._hermes_install_hint() == (
        f"curl -fsSL {start._HERMES_INSTALL_BASE}/install.sh | bash -s --"
        f" --skip-setup --commit {start._HERMES_INSTALL_COMMIT}"
    )


def test_hermes_install_hints_pin_script_and_checkout_to_full_commit():
    commit = start._HERMES_INSTALL_COMMIT
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    for hint in (start._HERMES_WINDOWS_INSTALL_HINT, start._HERMES_POSIX_INSTALL_HINT):
        assert hint.count(commit) == 2
        assert "/main/" not in hint
        assert "hermes-agent.nousresearch.com" not in hint


def test_refresh_windows_path_noop_off_windows(monkeypatch):
    monkeypatch.setattr(start.os, "name", "posix")
    before = os.environ.get("PATH", "")
    monkeypatch.setenv("PATH", before)
    start._refresh_windows_path()
    assert os.environ.get("PATH", "") == before


def test_refresh_windows_path_merges_registry_hives(monkeypatch):
    hkcu, hklm = object(), object()
    reg = {
        (hkcu, "Environment"): r"C:\existing;C:\Users\me\hermes\bin",
        (
            hklm,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        ): r"C:\Windows\System32",
    }

    class _Key:
        def __init__(self, value):
            self._value = value

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def open_key(root, sub):
        if (root, sub) in reg:
            return _Key(reg[(root, sub)])
        raise OSError("missing hive")

    fake_winreg = SimpleNamespace(
        HKEY_CURRENT_USER = hkcu,
        HKEY_LOCAL_MACHINE = hklm,
        OpenKey = open_key,
        QueryValueEx = lambda key, name: (key._value, 1),
    )
    monkeypatch.setattr(start.os, "name", "nt")
    monkeypatch.setattr(start.os, "pathsep", ";")
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)
    monkeypatch.setenv("PATH", r"C:\custom;C:\existing")

    start._refresh_windows_path()

    assert os.environ["PATH"].split(";") == [
        r"C:\custom",
        r"C:\existing",
        r"C:\Users\me\hermes\bin",
        r"C:\Windows\System32",
    ]


def test_augment_path_adds_existing_local_bin(monkeypatch, tmp_path):
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    start._augment_path_with_install_dirs()
    entries = os.environ["PATH"].split(os.pathsep)
    assert str(local_bin) in entries
    assert entries[-1] == str(local_bin)


def test_augment_path_skips_missing_and_duplicate_dirs(monkeypatch, tmp_path):
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    start._augment_path_with_install_dirs()
    assert os.environ["PATH"] == str(tmp_path / "existing")

    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path / "existing"), str(local_bin)]))
    start._augment_path_with_install_dirs()
    assert os.environ["PATH"].split(os.pathsep).count(str(local_bin)) == 1


def test_augment_path_adds_npm_global_bin_on_windows(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    npm_dir = tmp_path / "Roaming" / "npm"
    npm_dir.mkdir(parents = True)
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    start._augment_path_with_install_dirs()
    assert str(npm_dir) in os.environ["PATH"].split(os.pathsep)


def test_which_with_install_dirs_finds_agent_and_restores_path(monkeypatch, tmp_path):
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    original = str(tmp_path / "existing")
    monkeypatch.setenv("PATH", original)
    monkeypatch.setattr(start.shutil, "which", _path_aware_which({"claude": local_bin}))
    assert start._which_with_install_dirs("claude") == str(local_bin / "claude")
    assert os.environ["PATH"] == original


def test_claude_flags_probes_old_agent_only_in_install_dir(monkeypatch, tmp_path):
    # The version probe must augment PATH first, so an OLD claude only in ~/.local/bin gets no new flags.
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    monkeypatch.setattr(start.shutil, "which", _path_aware_which({"claude": local_bin}))
    monkeypatch.setattr(
        start.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout = "2.0.14 (Claude Code)\n")
    )
    assert start._claude_flags(MODEL["id"]) == [
        "--settings",
        start._claude_settings_overlay(MODEL["id"]),
    ]


def test_claude_flags_detects_supported_agent_only_in_install_dir(monkeypatch, tmp_path):
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    monkeypatch.setattr(start.shutil, "which", _path_aware_which({"claude": local_bin}))
    monkeypatch.setattr(
        start.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout = "2.1.98 (Claude Code)\n")
    )
    assert start._claude_flags(MODEL["id"]) == [
        "--exclude-dynamic-system-prompt-sections",
        "--settings",
        start._claude_settings_overlay(MODEL["id"]),
    ]


def test_claude_flags_probes_npm_install_dir_on_windows(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    npm_dir = tmp_path / "Roaming" / "npm"
    npm_dir.mkdir(parents = True)
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    monkeypatch.setattr(start.shutil, "which", _path_aware_which({"claude": npm_dir}))
    monkeypatch.setattr(
        start.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout = "2.0.14 (Claude Code)\n")
    )
    assert start._claude_flags(MODEL["id"]) == [
        "--settings",
        start._claude_settings_overlay(MODEL["id"]),
    ]


def test_codex_catalog_probes_old_codex_only_in_install_dir(monkeypatch, tmp_path):
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    monkeypatch.setattr(start.shutil, "which", _path_aware_which({"codex": local_bin}))
    monkeypatch.setattr(start.subprocess, "check_output", lambda *a, **k: "codex-cli 0.109.0")
    assert start._codex_supports_model_catalog() is False


def test_opencode_native_auto_probes_old_opencode_only_in_install_dir(monkeypatch, tmp_path):
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    monkeypatch.setattr(start.shutil, "which", _path_aware_which({"opencode": local_bin}))
    monkeypatch.setattr(start.subprocess, "check_output", lambda *a, **k: "1.17.11")
    assert start._opencode_supports_native_auto() is False


def test_opencode_command_prefers_installed_v2(monkeypatch):
    monkeypatch.setattr(
        start,
        "_which_with_install_dirs",
        lambda name: "/usr/local/bin/opencode2" if name == "opencode2" else None,
    )
    assert start._opencode_command() == ("/usr/local/bin/opencode2", True)


def test_opencode_command_falls_back_to_v1(monkeypatch):
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda _: None)
    assert start._opencode_command() == ("opencode", False)


@pytest.mark.parametrize(
    "version_output, v2",
    [("opencode v2.0.27\n", True), ("1.19.0\n", False), (OSError("probe failed"), False)],
)
def test_opencode_command_detects_v2_installed_as_opencode(monkeypatch, version_output, v2):
    # Arch's opencode package ships V2 as plain `opencode` (#13476).
    monkeypatch.setattr(
        start,
        "_which_with_install_dirs",
        lambda name: "/usr/bin/opencode" if name == "opencode" else None,
    )

    def check_output(argv, **_):
        assert argv == ["/usr/bin/opencode", "--version"]
        if isinstance(version_output, Exception):
            raise version_output
        return version_output

    monkeypatch.setattr(start.subprocess, "check_output", check_output)
    assert start._opencode_command() == ("opencode", v2)


def test_opencode_command_probes_real_v2_binary_named_opencode(monkeypatch, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    if os.name == "nt":
        (bin_dir / "opencode.cmd").write_text("@echo opencode v2.0.27\r\n")
    else:
        script = bin_dir / "opencode"
        script.write_text("#!/bin/sh\necho opencode v2.0.27\n")
        script.chmod(0o755)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.setenv("PATH", str(bin_dir))

    assert start._opencode_command() == ("opencode", True)


def test_opencode_command_finds_official_v2_install_dir(monkeypatch, tmp_path):
    install_dir = tmp_path / ".opencode" / "bin"
    install_dir.mkdir(parents = True)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.setenv("PATH", str(tmp_path / "existing"))
    monkeypatch.setattr(start.shutil, "which", _path_aware_which({"opencode2": install_dir}))

    assert start._opencode_command() == (str(install_dir / "opencode2"), True)


def test_augment_path_preserves_defpath_when_path_unset(monkeypatch, tmp_path):
    # PATH unset: which() falls back to os.defpath, so augmentation must keep those dirs.
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.delenv("PATH", raising = False)
    start._augment_path_with_install_dirs()
    entries = os.environ["PATH"].split(os.pathsep)
    for default_dir in os.defpath.split(os.pathsep):
        if default_dir:
            assert default_dir in entries
    assert str(local_bin) in entries


def test_which_with_install_dirs_keeps_defpath_when_path_unset(monkeypatch, tmp_path):
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / "no-appdata"))
    monkeypatch.delenv("PATH", raising = False)
    sysdir = next(part for part in reversed(os.defpath.split(os.pathsep)) if part)
    monkeypatch.setattr(start.shutil, "which", _path_aware_which({"claude": Path(sysdir)}))
    assert start._which_with_install_dirs("claude") == os.path.join(sysdir, "claude")
    assert "PATH" not in os.environ


def test_install_agent_declined_returns_none(monkeypatch):
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: True))
    monkeypatch.setattr(start.typer, "confirm", lambda *a, **k: False)
    monkeypatch.setattr(start.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        start.subprocess, "run", lambda *a, **k: pytest.fail("should not install when declined")
    )
    assert start._install_agent("codex", "npm install -g @openai/codex") is None


def test_install_agent_non_interactive_returns_none(monkeypatch):
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: False))
    monkeypatch.setattr(
        start.subprocess, "run", lambda *a, **k: pytest.fail("should not install without a TTY")
    )
    assert start._install_agent("codex", "npm install -g @openai/codex") is None


def _parse_toml(text: str) -> dict:
    tomllib = pytest.importorskip("tomllib")
    return tomllib.loads(text)


def test_project_declares_direct_cli_dependencies():
    project = _parse_toml((_REPO_ROOT / "pyproject.toml").read_text(encoding = "utf-8"))
    assert "click>=8.0" in project["project"]["dependencies"]
    assert "huggingface-hub>=0.34.0" in project["project"]["dependencies"]


def test_agent_paths_use_cli_studio_home_without_backend_imports(monkeypatch, tmp_path):
    studio = ModuleType("unsloth_cli.commands.studio")
    studio.STUDIO_HOME = tmp_path
    monkeypatch.setitem(sys.modules, studio.__name__, studio)
    monkeypatch.setattr(
        start,
        "ensure_studio_backend_path",
        lambda: pytest.fail("agent paths should not import backend runtime packages"),
    )

    assert start._key_cache_path() == tmp_path / "auth" / "agent_api_key.json"
    assert start._agents_config_root() == tmp_path / "auth" / "agents"


def test_merge_codex_config_fresh():
    merged = start._merge_codex_config("", BASE)
    parsed = _parse_toml(merged)
    assert parsed["oss_provider"] == "unsloth_api"
    provider = parsed["model_providers"]["unsloth_api"]
    assert provider["base_url"] == f"{BASE}/v1"
    assert provider["wire_api"] == "responses"
    assert provider["requires_openai_auth"] is False


def test_merge_codex_config_raises_the_stream_idle_timeout():
    """Provider must set stream_idle_timeout_ms; Codex's 300s default cancels silent prompt processing."""
    provider = _parse_toml(start._merge_codex_config("", BASE))["model_providers"]["unsloth_api"]
    assert "stream_idle_timeout_ms" in provider, (
        "the Codex provider block no longer sets stream_idle_timeout_ms, so Codex falls "
        "back to its 300s default and cancels any first turn whose prompt takes longer "
        "than that to process -- which is an ordinary local CPU host, not a corner case"
    )
    assert provider["stream_idle_timeout_ms"] > 300_000, (
        f"stream_idle_timeout_ms is {provider['stream_idle_timeout_ms']}, at or below "
        f"Codex's own 300000 default, so setting it changes nothing"
    )


def test_merge_codex_config_replaces_stale_block():
    existing = (
        'model = "gpt-5"\n'
        "\n"
        "[model_providers.unsloth_api]\n"
        'base_url = "http://old-host:9999/v1"\n'
        'wire_api = "chat"\n'
        "\n"
        "[model_providers.unsloth_api.http_headers]\n"
        'x-old = "1"\n'
        "\n"
        "[model_providers.ollama]\n"
        'base_url = "http://localhost:11434/v1"\n'
    )
    merged = start._merge_codex_config(existing, BASE)
    parsed = _parse_toml(merged)
    assert parsed["model"] == "gpt-5"
    assert parsed["model_providers"]["unsloth_api"]["base_url"] == f"{BASE}/v1"
    assert parsed["model_providers"]["unsloth_api"]["wire_api"] == "responses"
    assert "http_headers" not in parsed["model_providers"]["unsloth_api"]
    assert parsed["model_providers"]["ollama"]["base_url"] == "http://localhost:11434/v1"
    assert start._merge_codex_config(merged, BASE) == merged


def test_merge_codex_config_keeps_user_oss_provider():
    merged = start._merge_codex_config('oss_provider = "ollama"\n', BASE)
    assert _parse_toml(merged)["oss_provider"] == "ollama"


def test_write_codex_config_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(start, "_codex_supports_model_catalog", lambda: True)
    monkeypatch.setattr(start, "_codex_supports_patch_line_endings", lambda: True)
    start.write_codex_config(BASE, MODEL, tmp_path)
    profile = _parse_toml((tmp_path / "unsloth_api.config.toml").read_text())
    assert profile["oss_provider"] == "unsloth_api"
    assert profile["model_provider"] == "unsloth_api"
    assert profile["model"] == MODEL["id"]
    assert profile["model_context_window"] == 131072
    assert profile["features"]["apply_patch_preserve_line_endings"] is True
    assert profile["suppress_unstable_features_warning"] is True

    catalog_path = Path(profile["model_catalog_json"])
    assert catalog_path == Path("model-catalog.json")
    catalog = json.loads((tmp_path / catalog_path).read_text())
    assert catalog["models"][0]["slug"] == MODEL["id"]
    assert catalog["models"][0]["context_window"] == 131072
    assert catalog["models"][0]["max_context_window"] == 131072
    assert catalog["models"][0]["supports_reasoning_summary_parameter"] is False
    assert catalog["models"][0]["supports_parallel_tool_calls"] is False
    assert catalog["models"][0]["apply_patch_tool_type"] == "freeform"

    assert catalog["models"][0]["base_instructions"] == start._CODEX_FALLBACK_PROMPT.read_text(
        encoding = "utf-8"
    )
    assert '{"command"' not in catalog["models"][0]["base_instructions"]
    config = _parse_toml((tmp_path / "config.toml").read_text())
    assert config["model_providers"]["unsloth_api"]["env_key"] == "UNSLOTH_STUDIO_AUTH_TOKEN"


@pytest.mark.parametrize("modern_codex", [False, True])
def test_codex_lean_profile_and_stock_profile_use_separate_catalogs(
    tmp_path, monkeypatch, modern_codex
):
    monkeypatch.setattr(start, "_codex_supports_model_catalog", lambda: True)
    monkeypatch.setattr(start, "_codex_supports_patch_line_endings", lambda: True)
    monkeypatch.setattr(start, "_agent_version_at_least", lambda *_: modern_codex)
    lean_profile = start.write_codex_config(BASE, MODEL, tmp_path, lean = True)
    stock_profile = start.write_codex_config(BASE, MODEL, tmp_path)
    assert lean_profile == "unsloth_api_lean"
    assert stock_profile == "unsloth_api"
    settings = _parse_toml((tmp_path / f"{lean_profile}.config.toml").read_text())
    stock = _parse_toml((tmp_path / f"{stock_profile}.config.toml").read_text())
    assert settings["web_search"] == "disabled"
    assert settings["model_provider"] == stock["model_provider"] == "unsloth_api"
    assert settings["features"]["apply_patch_preserve_line_endings"] is True
    assert settings["features"]["view_image"] is False
    if modern_codex:
        assert settings["agents"]["enabled"] is False
        assert settings["features"]["multi_agent_v2"]["enabled"] is False
        assert "multi_agent" not in settings["features"]
    else:
        assert settings["features"]["multi_agent"] is False
    lean_catalog = tmp_path / settings["model_catalog_json"]
    stock_catalog = tmp_path / stock["model_catalog_json"]
    assert lean_catalog != stock_catalog
    assert json.loads(lean_catalog.read_text())["models"][0]["base_instructions"] == (
        start._CODEX_LEAN_PROMPT.read_text(encoding = "utf-8")
    )

    assert "web_search" not in stock
    assert stock["features"] == {"apply_patch_preserve_line_endings": True}
    assert json.loads(stock_catalog.read_text())["models"][0]["base_instructions"] == (
        start._CODEX_FALLBACK_PROMPT.read_text(encoding = "utf-8")
    )


def test_write_codex_config_catalog_without_context_length(tmp_path, monkeypatch):
    monkeypatch.setattr(start, "_codex_supports_model_catalog", lambda: True)
    start.write_codex_config(BASE, {"id": "unsloth/no-window"}, tmp_path)
    profile = _parse_toml((tmp_path / "unsloth_api.config.toml").read_text())
    catalog = json.loads((tmp_path / profile["model_catalog_json"]).read_text())
    entry = catalog["models"][0]
    assert entry["slug"] == "unsloth/no-window"
    assert "context_window" not in entry
    assert "max_context_window" not in entry


@pytest.mark.parametrize(
    ("version", "expected"),
    [("codex-cli 0.109.0", False), ("codex-cli 0.110.0", True), ("codex-cli 0.144.4", True)],
)
def test_codex_model_catalog_version_gate(monkeypatch, version, expected):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")
    monkeypatch.setattr(start.subprocess, "check_output", lambda *args, **kwargs: version)
    assert start._codex_supports_model_catalog() is expected


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("codex-cli 0.147.0", False),
        ("codex-cli 0.148.0", True),
        ("codex-cli 0.150.0", True),
        ("codex-cli 0.151.0", True),
        ("codex-cli 1.0.0", True),
    ],
)
def test_codex_patch_line_endings_version_gate(monkeypatch, version, expected):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")
    monkeypatch.setattr(start.subprocess, "check_output", lambda *args, **kwargs: version)
    assert start._codex_supports_patch_line_endings() is expected


def test_codex_patch_line_endings_assumes_current_when_not_installed(monkeypatch):
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda _: None)
    assert start._codex_supports_patch_line_endings() is True


def test_write_codex_config_omits_catalog_for_old_codex(tmp_path, monkeypatch):
    monkeypatch.setattr(start, "_codex_supports_model_catalog", lambda: False)
    start.write_codex_config(BASE, MODEL, tmp_path)
    profile = _parse_toml((tmp_path / "unsloth_api.config.toml").read_text())
    assert "model_catalog_json" not in profile
    assert not (tmp_path / "model-catalog.json").exists()


def test_write_codex_subagent_bridge_keeps_parent_credentials_out(tmp_path, monkeypatch):
    monkeypatch.setattr(start, "_codex_supports_model_catalog", lambda: True)
    local = {**MODEL, "id": MODEL["id"] + ":UD-Q4_K_XL"}
    path = start.write_codex_subagent_bridge(
        BASE,
        "private-token",
        local,
        tmp_path,
        yolo = False,
    )
    assert json.loads(path.read_text(encoding = "utf-8")) == {
        "api_key": "private-token",
        "codex_home": str(tmp_path / "child"),
        "bypass_permissions": False,
        "sandbox": "read-only",
    }
    # POSIX mode bits: Windows reports 0o666 for any writable file, whatever the open mode.
    assert os.name == "nt" or path.stat().st_mode & 0o077 == 0
    profile = _parse_toml((tmp_path / "child" / "unsloth_api.config.toml").read_text())
    assert profile["model"] == local["id"]
    assert profile["model_provider"] == start._CODEX_PROFILE
    assert profile["model_context_window"] == MODEL["context_length"]
    config = _parse_toml((tmp_path / "child" / "config.toml").read_text())
    assert config["model_providers"][start._CODEX_PROFILE]["base_url"] == f"{BASE}/v1"
    catalog = json.loads((tmp_path / "child" / profile["model_catalog_json"]).read_text())
    assert catalog["models"][0]["slug"] == local["id"]


def test_write_codex_parent_overlay_preserves_user_state_and_instructions(tmp_path, monkeypatch):
    source = tmp_path / "user-codex"
    source.mkdir()
    (source / "config.toml").write_text('model = "cloud-model"\n')
    (source / "auth.json").write_text('{"auth": "cloud"}\n')
    (source / "sessions").mkdir()
    (source / "AGENTS.override.md").write_text("Keep my existing instructions.\n")
    monkeypatch.setenv("CODEX_HOME", str(source))

    overlay = start.write_codex_parent_overlay(tmp_path / "managed" / "parent")

    assert (overlay / "config.toml").read_text() == 'model = "cloud-model"\n'
    assert (overlay / "auth.json").read_text() == '{"auth": "cloud"}\n'
    assert (overlay / "sessions").is_dir()
    instructions = (overlay / "AGENTS.override.md").read_text()
    assert instructions.startswith("Keep my existing instructions.\n")
    assert start._CODEX_SUBAGENT_ROUTING_INSTRUCTIONS in instructions
    assert not (overlay / "AGENTS.md").exists()
    # POSIX mode bits: Windows reports 0o666 for any writable file, whatever the open mode.
    assert os.name == "nt" or (overlay / "AGENTS.override.md").stat().st_mode & 0o077 == 0
    assert (source / "AGENTS.override.md").read_text() == "Keep my existing instructions.\n"


def test_write_codex_parent_overlay_refreshes_reused_entries(tmp_path, monkeypatch):
    first = tmp_path / "first-codex"
    first.mkdir()
    (first / "auth.json").write_text('{"auth": "old"}\n')
    (first / "old-only.toml").write_text("old\n")
    second = tmp_path / "second-codex"
    second.mkdir()
    (second / "auth.json").write_text('{"auth": "new"}\n')
    overlay_path = tmp_path / "managed" / "parent"

    monkeypatch.setenv("CODEX_HOME", str(first))
    overlay = start.write_codex_parent_overlay(overlay_path)
    assert (overlay / "auth.json").read_text() == '{"auth": "old"}\n'
    assert (overlay / "old-only.toml").exists()

    monkeypatch.setenv("CODEX_HOME", str(second))
    overlay = start.write_codex_parent_overlay(overlay_path)
    assert (overlay / "auth.json").read_text() == '{"auth": "new"}\n'
    assert not (overlay / "old-only.toml").exists()


def test_write_codex_parent_overlay_does_not_use_itself_as_source(tmp_path, monkeypatch):
    source = tmp_path / "user-codex"
    source.mkdir()
    (source / "auth.json").write_text('{"auth": "cloud"}\n')
    overlay_path = tmp_path / "managed" / "parent"
    monkeypatch.setenv("CODEX_HOME", str(source))
    overlay = start.write_codex_parent_overlay(overlay_path)

    monkeypatch.setenv("CODEX_HOME", str(overlay))
    overlay = start.write_codex_parent_overlay(overlay_path)

    assert (overlay / "auth.json").read_text() == '{"auth": "cloud"}\n'
    manifest = json.loads((overlay / start._CODEX_PARENT_OVERLAY_MANIFEST).read_text())
    assert manifest["source_home"] == str(source)


def test_write_codex_parent_overlay_refreshes_fallback_copies(tmp_path, monkeypatch):
    source = tmp_path / "user-codex"
    source.mkdir()
    config = source / "config.toml"
    config.write_text('model = "first"\n')
    sessions = source / "sessions"
    sessions.mkdir()
    (sessions / "existing.jsonl").write_text("existing session\n")
    monkeypatch.setenv("CODEX_HOME", str(source))

    def deny_symlink(*args, **kwargs):
        raise OSError("symlinks unavailable")

    monkeypatch.setattr(Path, "symlink_to", deny_symlink)
    monkeypatch.setattr(start, "_create_directory_junction", lambda source, target: False)
    overlay = start.write_codex_parent_overlay(tmp_path / "managed" / "parent")
    (overlay / "history.jsonl").write_text("session state\n")
    config.write_text('model = "second"\n')

    overlay = start.write_codex_parent_overlay(overlay)

    assert (overlay / "config.toml").read_text() == 'model = "second"\n'
    assert (overlay / "sessions" / "existing.jsonl").read_text() == "existing session\n"
    assert (overlay / "history.jsonl").read_text() == "session state\n"

    config.unlink()
    overlay = start.write_codex_parent_overlay(overlay)
    assert not (overlay / "config.toml").exists()
    assert (overlay / "history.jsonl").read_text() == "session state\n"


def test_write_codex_parent_overlay_shares_a_token_refresh_without_symlinks(tmp_path, monkeypatch):
    source = tmp_path / "user-codex"
    source.mkdir()
    (source / "auth.json").write_text('{"refresh_token": "rt-1"}')
    monkeypatch.setenv("CODEX_HOME", str(source))

    def deny_symlink(*args, **kwargs):
        raise OSError(1314, "A required privilege is not held by the client")

    monkeypatch.setattr(Path, "symlink_to", deny_symlink)
    overlay = start.write_codex_parent_overlay(tmp_path / "session" / "parent")
    # Codex rewrites auth.json in place (FileAuthStorage::save) after rotating the refresh token.
    with open(overlay / "auth.json", "w") as handle:
        handle.write('{"refresh_token": "rt-2"}')
    shutil.rmtree(tmp_path / "session")
    assert (source / "auth.json").read_text() == '{"refresh_token": "rt-2"}'


def test_write_codex_parent_overlay_copies_state_dbs_without_symlinks(tmp_path, monkeypatch):
    source = tmp_path / "user-codex"
    source.mkdir()
    for name in ("state_5.sqlite", "state_5.sqlite-wal", "history.jsonl"):
        (source / name).write_bytes(b"data")
    monkeypatch.setenv("CODEX_HOME", str(source))

    def deny_symlink(*args, **kwargs):
        raise OSError(1314, "A required privilege is not held by the client")

    monkeypatch.setattr(Path, "symlink_to", deny_symlink)
    overlay = start.write_codex_parent_overlay(tmp_path / "session" / "parent")
    for name in ("state_5.sqlite", "state_5.sqlite-wal", "history.jsonl"):
        assert (overlay / name).read_bytes() == b"data"
        assert not os.path.samefile(overlay / name, source / name)


@pytest.mark.skipif(os.name == "nt", reason = "needs symlink privilege")
@pytest.mark.parametrize("home_exists", [False, True])
def test_write_codex_parent_overlay_keeps_a_first_login(tmp_path, monkeypatch, home_exists):
    source = tmp_path / "user-codex"
    if home_exists:
        source.mkdir()
        (source / "config.toml").write_text('model = "gpt-5.5"\n')
    monkeypatch.setenv("CODEX_HOME", str(source))
    overlay = start.write_codex_parent_overlay(tmp_path / "session" / "parent")
    with open(overlay / "auth.json", "w") as handle:
        handle.write('{"tokens": "chatgpt"}')
    shutil.rmtree(tmp_path / "session")
    assert (source / "auth.json").read_text() == '{"tokens": "chatgpt"}'


def test_create_directory_junction_uses_windows_mklink(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(start.os, "name", "nt")

    def run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(start.subprocess, "run", run)
    source = tmp_path / "source"
    target = tmp_path / "target"

    assert start._create_directory_junction(source, target) is True
    assert captured["command"] == [
        "cmd.exe",
        "/d",
        "/c",
        "mklink",
        "/J",
        str(target),
        str(source),
    ]
    # Pin the needed values (and no shell) rather than whole-dict equality, which broke on #10192.
    kwargs = captured["kwargs"]
    for key, value in {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 30,
        "check": False,
    }.items():
        assert kwargs[key] == value, f"{key} = {kwargs.get(key)!r}"
    assert not kwargs.get("shell", False), "mklink must not go through a shell"


@pytest.mark.skipif(os.name == "nt", reason = "WSL scenario")
def test_write_codex_parent_overlay_uses_windows_home_for_windows_codex(tmp_path, monkeypatch):
    windows_profile = tmp_path / "windows-profile"
    source = windows_profile / ".codex"
    source.mkdir(parents = True)
    (source / "auth.json").write_text('{"auth": "windows"}\n')
    executable = "/mnt/c/Users/x/AppData/Roaming/npm/codex"
    monkeypatch.delenv("CODEX_HOME", raising = False)
    monkeypatch.delenv("USERPROFILE", raising = False)
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setattr(start.shutil, "which", lambda _: executable)

    def check_output(command, **kwargs):
        if command[0] == "cmd.exe":
            assert kwargs["cwd"] == str(Path(executable).parent)
            return r"C:\Users\x" + "\n"
        assert command == ["wslpath", "-u", r"C:\Users\x"]
        return str(windows_profile) + "\n"

    monkeypatch.setattr(start.subprocess, "check_output", check_output)

    overlay = start.write_codex_parent_overlay(tmp_path / "managed" / "parent")

    assert (overlay / "auth.json").read_text() == '{"auth": "windows"}\n'


def test_codex_parent_overlay_can_use_session_home(tmp_path, monkeypatch):
    source = tmp_path / "user-codex"
    source.mkdir()
    (source / "auth.json").write_text("{}\n")
    monkeypatch.setenv("CODEX_HOME", str(source))
    session_home = tmp_path / "session"

    overlay = start.write_codex_parent_overlay(session_home / "parent")

    assert overlay == session_home / "parent"
    assert start._CODEX_SUBAGENT_ROUTING_INSTRUCTIONS in (overlay / "AGENTS.md").read_text()
    assert overlay.exists()


def test_ephemeral_codex_parent_overlay_is_cleaned_with_session(tmp_path, monkeypatch):
    source = tmp_path / "user-codex"
    source.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(source))
    agents_root = tmp_path / "agents"
    monkeypatch.setattr(start, "_agents_config_root", lambda: agents_root)

    with start._session_config("codex-subagent", launch = True) as session_home:
        overlay = start.write_codex_parent_overlay(session_home / "parent")
        assert overlay.exists()
        assert session_home.exists()

    assert not overlay.exists()
    assert not session_home.exists()


@pytest.mark.skipif(os.name == "nt", reason = "WSL scenario")
def test_codex_subagent_bridge_uses_wsl_for_windows_codex(monkeypatch, tmp_path):
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setattr(
        start.shutil,
        "which",
        lambda _: "/mnt/c/Users/x/AppData/Roaming/npm/codex.exe",
    )
    flags = start._codex_subagent_flags(tmp_path / "subagent.json")
    prefix = f"mcp_servers.{start._CODEX_SUBAGENT_MCP_SERVER}="
    override = next(value for value in flags if value.startswith(prefix))
    server = _parse_toml("server = " + override.removeprefix(prefix))["server"]
    assert server["command"] == "wsl.exe"
    assert server["args"] == [
        "-d",
        "Ubuntu",
        "--",
        sys.executable,
        "-c",
        server["args"][5],
        str(tmp_path / "subagent.json"),
    ]
    assert "sys.path.insert" in server["args"][5]
    assert f"from {start._CODEX_SUBAGENT_MCP_MODULE} import main" in server["args"][5]
    assert server["required"] is True
    assert server["enabled_tools"] == [start._CODEX_SUBAGENT_MCP_TOOL]
    assert server["default_tools_approval_mode"] == "approve"
    assert not any(value.startswith("developer_instructions=") for value in flags)


@pytest.mark.skipif(os.name == "nt", reason = "WSL scenario")
def test_agent_config_path_translates_for_windows_agent(monkeypatch, tmp_path):
    windows_path = r"\\wsl.localhost\Ubuntu\tmp\unsloth.toml"
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setattr(
        start.shutil,
        "which",
        lambda _: "/mnt/c/Users/x/AppData/Roaming/npm/codex",
    )
    monkeypatch.setattr(start.subprocess, "check_output", lambda *args, **kwargs: windows_path)

    assert start._agent_config_path(tmp_path / "unsloth.toml", ["codex"]) == windows_path


def test_subagent_model_id_preserves_explicit_variant(monkeypatch):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *args, **kwargs: pytest.fail("explicit variant should not need status"),
    )
    assert (
        start._subagent_model_id(BASE, "key", MODEL, MODEL["id"], "UD-Q4_K_XL")
        == MODEL["id"] + ":UD-Q4_K_XL"
    )


def test_subagent_model_id_uses_loaded_variant(monkeypatch, capsys):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *args, **kwargs: {"is_gguf": True, "gguf_variant": "Q5_K_M"},
    )
    assert start._subagent_model_id(BASE, "key", MODEL, None, None) == MODEL["id"] + ":Q5_K_M"
    pinned = {**MODEL, "id": MODEL["id"] + ":Q5_K_M"}
    assert start._subagent_model_id(BASE, "key", pinned, None, None) == pinned["id"]
    # A low-disk fallback serves another quant than the one asked for.
    asked = MODEL["id"] + ":UD-Q4_K_XL"
    assert start._subagent_model_id(BASE, "key", pinned, asked, None) == pinned["id"]
    assert capsys.readouterr().err == ""


def test_pin_served_quant_ignores_another_models_status(monkeypatch):
    status = {"is_gguf": True, "active_model": "unsloth/other-GGUF", "gguf_variant": "Q4_K_M"}
    reads = []

    def inference_status(
        base,
        key,
        model_id = None,
    ):
        reads.append(model_id)
        return status

    def listing(*rows):
        monkeypatch.setattr(start, "_loaded_models_response", lambda *a, **k: {"data": list(rows)})

    monkeypatch.setattr(start, "_inference_status", inference_status)
    listing({**MODEL, "loaded": True})
    assert start._pin_served_quant(BASE, "key", MODEL, None) == MODEL
    listed = {**MODEL, "quant": "Q8_0"}
    assert start._pin_served_quant(BASE, "key", listed, "Q8_0")["id"] == MODEL["id"] + ":Q8_0"
    status.clear()
    reads.clear()
    # A low-disk fallback: the listing names the quant that runs, not the one asked for.
    assert start._pin_served_quant(BASE, "key", listed, "Q4_K_M")["id"] == MODEL["id"] + ":Q8_0"
    # Each read is scoped: an unscoped one answers for the primary slot.
    assert reads == [f"{MODEL['id']}:Q4_K_M", MODEL["id"]]
    # Two quants of one repo loaded: the row named for the asked quant serves it.
    q4 = {**MODEL, "id": MODEL["id"] + ":Q4_K_M", "quant": "Q4_K_M", "loaded": True}
    listing({**listed, "loaded": True}, q4)
    assert start._pin_served_quant(BASE, "key", listed, "Q4_K_M") == q4
    listing({**MODEL, "loaded": True})
    status.update(is_gguf = True, active_model = MODEL["id"], gguf_variant = "Q4_K_M")
    assert start._pin_served_quant(BASE, "key", MODEL, None)["id"] == MODEL["id"] + ":Q4_K_M"

    def unlisted(*args, **kwargs):
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(start, "_loaded_models_response", unlisted)
    assert start._pin_served_quant(BASE, "key", MODEL, "Q4_K_M", asked = False) == MODEL
    with pytest.raises(typer.Exit):
        start._pin_served_quant(BASE, "key", MODEL, "Q4_K_M")
    # An MLX folder reports its precision as gguf_variant, which the API cannot resolve as a pin.
    status.update(is_gguf = False, is_mlx = True, gguf_variant = "bf16")
    listing({**MODEL, "loaded": True}, {**MODEL, "id": MODEL["id"] + ":4bit", "loaded": True})
    assert start._pin_served_quant(BASE, "key", MODEL, None) == MODEL


def test_subagent_model_id_keeps_a_bare_id_for_an_mlx_folder(monkeypatch):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *args, **kwargs: {"is_gguf": False, "is_mlx": True, "gguf_variant": "bf16"},
    )
    entry = {"id": "mlx-community/Qwen3-4B"}
    assert start._subagent_model_id(BASE, "key", entry, None, None) == "mlx-community/Qwen3-4B"
    assert start._subagent_model_id(BASE, "key", entry, f"{entry['id']}:bf16", None) == entry["id"]
    assert start._subagent_model_id(BASE, "key", entry, entry["id"], "bf16") == entry["id"]


def _kept_model_status(url):
    # Primary Qwen3-4B at Q4_K_M, Qwen3-1.7B kept alongside at Q8_0.
    if "model=unsloth%2FQwen3-1.7B-GGUF" in url:
        return {"is_gguf": True, "active_model": "unsloth/Qwen3-1.7B-GGUF", "gguf_variant": "Q8_0"}
    return {"is_gguf": True, "active_model": "unsloth/Qwen3-4B-GGUF", "gguf_variant": "Q4_K_M"}


def test_subagent_model_id_pins_the_kept_model_quant(monkeypatch):
    monkeypatch.setattr(start, "_http_json", lambda method, url, key, **_: _kept_model_status(url))

    entry = {"id": "unsloth/Qwen3-1.7B-GGUF"}
    assert start._subagent_model_id(BASE, "key", entry, entry["id"], None) == (
        "unsloth/Qwen3-1.7B-GGUF:Q8_0"
    )


def test_subagent_model_id_warns_when_status_unavailable(monkeypatch, capsys):
    def raise_error(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(start, "_http_json", raise_error)
    assert start._subagent_model_id(BASE, "key", MODEL, None, None) == MODEL["id"]
    assert "could not verify the loaded GGUF variant" in capsys.readouterr().err


@pytest.mark.parametrize("dotenv", [False, True])
def test_hermes_subagent_requires_exported_parent_key(fake_studio, tmp_path, monkeypatch, dotenv):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("MY_CLOUD_KEY", raising = False)
    (tmp_path / "config.yaml").write_text(
        "model: {provider: 'custom:cloud', default: main}\n"
        "providers: {cloud: {base_url: 'https://example.org/v1', key_env: MY_CLOUD_KEY}}\n"
    )
    if dotenv:
        (tmp_path / ".env").write_text("MY_CLOUD_KEY=parent-only")
    result = CliRunner().invoke(start.start_app, ["hermes", "--as-subagent", "--no-launch"])
    assert result.exit_code == 1, result.output
    assert "MY_CLOUD_KEY" in result.output and "parent-only" not in result.output
    assert not fake_studio


def test_hermes_subagent_separates_parent_window_and_worker_route(
    fake_studio, tmp_path, monkeypatch
):
    yaml = pytest.importorskip("yaml")
    source = tmp_path / "parent"
    source.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(source))
    monkeypatch.setenv("MY_CLOUD_KEY", "exported-parent-key")
    config = source / "config.yaml"
    original = """model: {provider: 'custom:cloud', default: main, context_length: 262144}
providers:
  cloud: {base_url: 'https://example.org/v1', key_env: MY_CLOUD_KEY}
  unused: {api_key: unrelated}
"""
    config.write_text(original)
    (source / ".env").write_text("UNRELATED=unrelated")
    result = CliRunner().invoke(start.start_app, ["hermes", "--as-subagent", "--no-launch"])
    assert result.exit_code == 0, result.output
    home = tmp_path / "agents" / "hermes-subagent"
    raw = (home / "config.yaml").read_text()
    assert "exported-parent-key" not in raw + result.output
    assert "unrelated" not in raw and not (home / ".env").exists()
    assert config.read_text() == original
    data = yaml.safe_load(raw)
    assert data["model"] == {"provider": "custom:cloud", "default": "main"}
    assert data["providers"]["cloud"]["models"]["main"]["context_length"] == 262144
    delegation = data["delegation"]
    provider = data["providers"][delegation["provider"].split(":")[1]]
    assert provider["base_url"] == BASE + "/v1"
    assert provider["key_env"] == "UNSLOTH_SUBAGENT_KEY"
    assert provider["models"][delegation["model"]]["context_length"] == MODEL["context_length"]


@pytest.mark.parametrize("agent", ["openclaw", "hermes", "dsh", "vibe"])
@pytest.mark.parametrize("flag", ["--auto-route", "--auto-route=true"])
def test_unsupported_agents_reject_auto_route(agent, flag):
    result = CliRunner().invoke(start.start_app, [agent, flag])
    assert result.exit_code == 1
    assert f"--auto-route is not supported for {agent}." in result.output


@pytest.mark.parametrize(
    "agent", ["claude", "codex", "openclaw", "opencode", "hermes", "pi", "dsh", "vibe"]
)
def test_launch_preflights_agent_before_connect(agent, monkeypatch):
    events = []
    if agent == "opencode":
        monkeypatch.setattr(start, "_opencode_command", lambda *_: ("opencode", False))

    def require(name, hint, launch):
        assert name == agent
        assert hint
        assert launch is True
        events.append("agent")

    def connect(*args, **kwargs):
        events.append("connect")
        raise RuntimeError("stop after ordering check")

    monkeypatch.setattr(start, "_require_agent_for_launch", require)
    monkeypatch.setattr(start, "_connect", connect)

    result = CliRunner().invoke(start.start_app, [agent])

    assert result.exit_code == 1
    assert events == ["agent", "connect"]


def test_dsh_rejects_an_unrelated_executable_before_connect(monkeypatch):
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda _: "/usr/bin/dsh")
    monkeypatch.setattr(start, "is_deepseek_harness_executable", lambda _: False)
    monkeypatch.setattr(start, "_install_agent", lambda *_: None)
    monkeypatch.setattr(
        start,
        "_connect",
        lambda *args, **kwargs: pytest.fail("the wrong dsh must be rejected before connection"),
    )

    result = CliRunner().invoke(start.start_app, ["dsh"])

    assert result.exit_code == 1
    assert "`/usr/bin/dsh` is not DeepSeek Harness" in result.output


def test_dsh_resolver_searches_past_an_unrelated_earlier_path_entry(monkeypatch, tmp_path):
    shadow_dir = tmp_path / "system-bin"
    harness_dir = tmp_path / "user-bin"
    shadow_dir.mkdir()
    harness_dir.mkdir()
    suffix = ".cmd" if os.name == "nt" else ""
    for directory in (shadow_dir, harness_dir):
        executable = directory / f"dsh{suffix}"
        executable.write_text("@echo off\n" if os.name == "nt" else "#!/bin/sh\n")
        if os.name != "nt":
            executable.chmod(0o755)

    monkeypatch.setenv("PATH", os.pathsep.join((str(shadow_dir), str(harness_dir))))
    monkeypatch.setattr(start.Path, "home", lambda: tmp_path / "missing-home")
    monkeypatch.setattr(start, "_managed_node_tools", lambda: None)
    monkeypatch.setattr(
        start,
        "is_deepseek_harness_executable",
        lambda executable: Path(executable).parent == harness_dir,
    )
    monkeypatch.setattr(
        start,
        "_install_agent",
        lambda *_: pytest.fail("an existing later Harness must be used without reinstalling"),
    )

    resolved = start._resolve_or_install_agent(
        "dsh",
        "npm install -g @deepseek-ai/dsh",
        start._which_with_install_dirs,
    )

    assert Path(resolved).parent == harness_dir


def test_dsh_first_run_installs_the_latest_dist_tag(monkeypatch):
    hints = []
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda _: None)
    monkeypatch.setattr(start, "_which_deepseek_harness_with_install_dirs", lambda: None)
    monkeypatch.setattr(start, "_install_agent", lambda name, hint: hints.append(hint))
    monkeypatch.setattr(
        start,
        "_connect",
        lambda *a, **k: pytest.fail("a missing dsh must stop before model connection"),
    )

    result = CliRunner().invoke(start.start_app, ["dsh"])

    assert result.exit_code == 1
    assert len(hints) == 1
    assert shlex.split(hints[0])[-1] == "@deepseek-ai/dsh@latest", hints


def test_declined_opencode_subagent_install_stops_before_connect(monkeypatch):
    installs = []
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda _: None)
    monkeypatch.setattr(
        start,
        "_install_agent",
        lambda name, hint: installs.append((name, hint)),
    )
    monkeypatch.setattr(
        start,
        "_connect",
        lambda *a, **k: pytest.fail("declined install must stop before model connection"),
    )

    result = CliRunner().invoke(start.start_app, ["opencode", "--as-subagent"])

    assert result.exit_code == 1
    assert len(installs) == 1
    assert installs[0][0] == "opencode"


@pytest.mark.parametrize(
    "agent", ["claude", "codex", "openclaw", "opencode", "hermes", "pi", "dsh", "vibe"]
)
def test_noninteractive_missing_agent_stops_before_connect(agent, monkeypatch):
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda _: None)
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("non-interactive launch must not install"),
    )
    monkeypatch.setattr(
        start,
        "_connect",
        lambda *args, **kwargs: pytest.fail("missing agent must stop before connection"),
    )

    result = CliRunner().invoke(start.start_app, [agent])

    assert result.exit_code == 1
    assert f"`{agent}` not found on PATH" in result.output


@pytest.mark.parametrize("agent", ["claude", "codex", "openclaw", "hermes", "pi", "dsh", "vibe"])
def test_no_launch_skips_agent_resolution(agent, monkeypatch):
    monkeypatch.setattr(
        start,
        "_which_with_install_dirs",
        lambda _: pytest.fail("--no-launch must not resolve an agent"),
    )
    monkeypatch.setattr(
        start,
        "_install_agent",
        lambda *args: pytest.fail("--no-launch must not install an agent"),
    )

    def stop_at_connect(*args, **kwargs):
        raise RuntimeError

    monkeypatch.setattr(start, "_connect", stop_at_connect)

    result = CliRunner().invoke(start.start_app, [agent, "--no-launch"])

    assert result.exit_code == 1
    assert isinstance(result.exception, RuntimeError)


def test_opencode_no_launch_resolves_generation_without_installing(monkeypatch):
    resolved = []
    monkeypatch.setattr(
        start,
        "_which_with_install_dirs",
        lambda name: resolved.append(name)
        or ("/home/me/.opencode/bin/opencode2" if name == "opencode2" else None),
    )
    monkeypatch.setattr(
        start,
        "_install_agent",
        lambda *args: pytest.fail("--no-launch must not install an agent"),
    )
    monkeypatch.setattr(
        start, "_connect", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError)
    )

    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch"])

    assert result.exit_code == 1
    assert isinstance(result.exception, RuntimeError)
    assert resolved == ["opencode2"]


def test_missing_pi_subagent_extension_fails_before_install_or_connect(monkeypatch, tmp_path):
    monkeypatch.setattr(start, "_PI_SUBAGENT_EXTENSION", tmp_path / "missing.ts")
    monkeypatch.setattr(
        start,
        "_require_agent_for_launch",
        lambda *args: pytest.fail("local prerequisites must be checked before installation"),
    )
    monkeypatch.setattr(
        start,
        "_connect",
        lambda *args, **kwargs: pytest.fail(
            "local prerequisites must be checked before connection"
        ),
    )

    result = CliRunner().invoke(start.start_app, ["pi", "--as-subagent"])

    assert result.exit_code == 1
    assert "Missing Pi subagent extension" in result.output


class _Calls(list):
    pass


@pytest.fixture()
def fake_studio(tmp_path, monkeypatch):
    calls = _Calls()
    state = {"models": [MODEL]}

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        calls.append((method, url, payload))
        if url.endswith("/api/inference/loaded-models"):
            return {"object": "list", "data": state["models"]}
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": True, "model_identifier": state["models"][0]["id"]}
        if url.endswith("/api/auth/account"):
            return {"account_id": "owner", "username": "unsloth", "role": "owner"}
        if url.endswith("/api/auth/api-keys"):
            if method == "GET":
                return {"api_keys": [{"key_prefix": "feedface"}]}
            return {"key": "sk-unsloth-feedfacefeedface"}
        if url.endswith("/api/settings/embedding-model"):
            return {"embedding_model": "unsloth/bge-small-en-v1.5"}
        if url.endswith("/api/providers/"):
            if state.get("providers_status"):
                raise urllib.error.HTTPError(url, state["providers_status"], "error", None, None)
            return state.get("providers", [])
        if "/served-window?" in url:
            if state.get("served_window_error"):
                raise state["served_window_error"]
            return {"context_length": state.get("served_window")}
        if url.endswith("/api/inference/load"):
            already_loaded = state["models"][0]["id"] == payload["model_path"]
            state["models"] = [
                {"id": payload["model_path"], "context_length": MODEL["context_length"]}
            ]
            return {
                "status": "already_loaded" if already_loaded else "loaded",
                "model": payload["model_path"],
                "display_name": payload["model_path"],
            }
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(start, "find_studio_server", lambda: BASE)
    monkeypatch.setattr(start, "verify_studio_identity", lambda base: True)
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: None)
    monkeypatch.setattr(start, "_studio_token", lambda: "jwt-token")
    monkeypatch.setattr(start, "_http_json", http_json)
    monkeypatch.setattr(start, "_key_cache_path", lambda: tmp_path / "agent_api_key.json")
    monkeypatch.setattr(start, "_agents_config_root", lambda: tmp_path / "agents")
    monkeypatch.setattr(start, "_require_agent_for_launch", lambda *args: None)
    monkeypatch.setattr(start, "_node_version", lambda: None)
    monkeypatch.setattr(start, "_opencode_command", lambda *_: ("opencode", False))
    # No `claude` on PATH, so _claude_flags never probes the real binary.
    monkeypatch.setattr(start.shutil, "which", lambda _: None)
    monkeypatch.delenv("UNSLOTH_API_KEY", raising = False)
    calls.state = state
    return calls


def test_connect_claude_no_launch(fake_studio):
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 0, result.output
    for name in start._CLAUDE_ENV_UNSET:
        _assert_env_unset(result.output, name)
    _assert_env_set(result.output, "ANTHROPIC_BASE_URL", BASE)
    _assert_env_set(result.output, "ANTHROPIC_AUTH_TOKEN", "sk-unsloth-feedfacefeedface")
    _assert_env_set(result.output, "ANTHROPIC_MODEL", MODEL["id"])
    _assert_env_set(result.output, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
    _assert_env_set(result.output, "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS", "1")
    _assert_env_set(result.output, "CLAUDE_CODE_NO_FLICKER", "1")
    _assert_env_set(result.output, "CLAUDE_CODE_ATTRIBUTION_HEADER", "0")
    _assert_env_set(result.output, "CLAUDE_CODE_TOTAL_TOKENS_REMINDER", "off")
    _assert_env_set(result.output, "CLAUDE_CODE_MAX_CONTEXT_TOKENS", str(MODEL["context_length"]))
    _assert_env_set(result.output, "CLAUDE_CODE_AUTO_COMPACT_WINDOW", str(MODEL["context_length"]))
    _assert_env_set(result.output, "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE", "90")
    assert f"claude --model {MODEL['id']} --exclude-dynamic-system-prompt-sections" in result.output
    command = _launch_command(result.output)
    settings_path = Path(command[command.index("--settings") + 1])
    settings = json.loads(settings_path.read_text())
    assert settings["env"]["CLAUDE_CODE_SUBAGENT_MODEL"] == "inherit"
    assert settings["env"]["ANTHROPIC_BASE_URL"] == BASE
    assert settings["env"]["ANTHROPIC_AUTH_TOKEN"] == "sk-unsloth-feedfacefeedface"
    for name in start._CLAUDE_ENV_UNSET:
        assert settings["env"][name] == ""
    if os.name != "nt":
        assert settings_path.stat().st_mode & 0o777 == 0o600
    assert "--plugin-dir" not in command
    assert ".claude/settings.json" not in result.output


def test_connect_prints_the_running_models_load_warning(fake_studio, monkeypatch):
    notice = (
        "Not enough disk space to download BF16 (7.5 GB needed, 7.5 GB free), "
        "so Q4_1 (2.4 GB) was loaded instead."
    )
    http_json = start._http_json

    def with_warning(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": True, "model_identifier": MODEL["id"], "memory_warning": notice}
        return http_json(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", with_warning)
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", "--model", MODEL["id"]])

    assert result.exit_code == 0, result.output
    assert f"Warning: {notice}" in result.stderr
    assert f"Warning: {notice}" not in result.stdout


def test_connect_skips_the_load_warning_of_another_active_model(fake_studio, monkeypatch):
    http_json = start._http_json

    def other_model_warns(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {
                "is_gguf": True,
                "active_model": "unsloth/Other-GGUF",
                "model_identifier": "unsloth/Other-GGUF",
                "memory_warning": "Not enough disk space to download BF16, so Q4_1 was loaded instead.",
            }
        return http_json(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", other_model_warns)
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", "--model", MODEL["id"]])

    assert result.exit_code == 0, result.output
    assert "Warning: Not enough disk space" not in result.output


def test_connect_prints_the_load_warning_of_a_kept_model(fake_studio, monkeypatch):
    notice = "Not enough disk space to download BF16, so Q4_1 was loaded instead."
    http_json = start._http_json

    def kept_model_warns(method, url, token, *args, **kwargs):
        if url.split("?")[0].endswith("/api/inference/status"):
            if "model=" in url:
                return {"is_gguf": True, "active_model": MODEL["id"], "memory_warning": notice}
            return {"is_gguf": True, "active_model": "unsloth/Other-GGUF"}
        return http_json(method, url, token, *args, **kwargs)

    monkeypatch.setattr(start, "_http_json", kept_model_warns)
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", "--model", MODEL["id"]])

    assert result.exit_code == 0, result.output
    assert f"Warning: {notice}" in result.stderr


def test_connect_claude_session_settings_follow_forwarded_settings(fake_studio):
    forwarded = json.dumps({"env": {"CLAUDE_CODE_USE_FOUNDRY": "1"}})
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--settings", forwarded],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    [position] = [index for index, arg in enumerate(command) if arg == "--settings"]
    settings = json.loads(Path(command[position + 1]).read_text())
    assert settings["env"]["CLAUDE_CODE_USE_FOUNDRY"] == ""
    assert settings["env"]["ANTHROPIC_BASE_URL"] == BASE


def test_connect_claude_merges_a_forwarded_settings_file(fake_studio, tmp_path):
    user = tmp_path / "mine.json"
    user.write_text(json.dumps({"statusLine": {"type": "command"}, "env": {"MY_VAR": "1"}}))
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", f"--settings={user}"])
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert str(user) not in " ".join(command)
    settings = json.loads(Path(command[command.index("--settings") + 1]).read_text())
    assert settings["statusLine"] == {"type": "command"}
    assert settings["env"]["MY_VAR"] == "1"
    assert settings["availableModels"] == [MODEL["id"]]
    assert settings["apiKeyHelper"] == ""


@pytest.mark.parametrize(
    "settings_arg",
    [
        lambda value: ["--settings", value],
        lambda value: [f"--settings={value}"],
    ],
)
def test_connect_claude_session_settings_precede_subcommand(fake_studio, settings_arg):
    forwarded = json.dumps({"env": {"CLAUDE_CODE_USE_FOUNDRY": "1"}})
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "mcp", "list", *settings_arg(forwarded)],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    subcommand = command.index("mcp")
    assert command.index("--model") < subcommand
    settings_positions = [
        index
        for index, arg in enumerate(command)
        if arg == "--settings" or arg.startswith("--settings=")
    ]
    assert len(settings_positions) == 1
    assert settings_positions[0] < subcommand


def test_connect_claude_session_settings_precede_forwarded_delimiter(fake_studio):
    forwarded = json.dumps({"env": {"CLAUDE_CODE_USE_FOUNDRY": "1"}})
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--", "--settings", forwarded],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    positions = [index for index, arg in enumerate(command) if arg == "--settings"]
    assert len(positions) == 2
    assert positions[0] < command.index("--") < positions[1]
    assert Path(command[positions[0] + 1]).name.startswith("settings-")


def test_connect_claude_as_subagent_preserves_cloud_parent(fake_studio, tmp_path):
    result = CliRunner().invoke(
        start.start_app,
        [
            "claude",
            "--as-subagent",
            "--no-launch",
            "--model",
            MODEL["id"] + ":UD-Q4_K_XL",
            "hello",
        ],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    plugin = tmp_path / "agents" / "claude-subagent" / "unsloth-local-agent"
    assert command == [
        "claude",
        "--plugin-dir",
        str(plugin),
        f"--allowedTools={start._CLAUDE_SUBAGENT_TOOL},{start._CLAUDE_SUBAGENT_PLAN_TOOL}",
        "hello",
    ]
    assert "--model" not in command
    parent_base = "$env:ANTHROPIC_BASE_URL" if os.name == "nt" else "export ANTHROPIC_BASE_URL="
    parent_token = (
        "$env:ANTHROPIC_AUTH_TOKEN" if os.name == "nt" else "export ANTHROPIC_AUTH_TOKEN="
    )
    assert parent_base not in result.output
    assert parent_token not in result.output
    assert "unset ANTHROPIC_API_KEY" not in result.output
    assert "UNSLOTH_CLAUDE_SUBAGENT_API_KEY" not in result.output
    assert "sk-unsloth-feedfacefeedface" not in result.output
    assert json.loads((plugin / ".claude-plugin" / "plugin.json").read_text())["name"] == (
        "unsloth-local-agent"
    )
    mcp = json.loads((plugin / ".mcp.json").read_text())["mcpServers"]["unsloth"]
    settings_path = next(plugin.glob("settings-*.json"))
    assert mcp["command"] == sys.executable
    assert mcp["args"] == ["-m", start._CLAUDE_SUBAGENT_MCP_MODULE]
    assert mcp["env"] == {
        "UNSLOTH_CLAUDE_SUBAGENT_BASE_URL": BASE,
        "UNSLOTH_CLAUDE_SUBAGENT_API_KEY": "sk-unsloth-feedfacefeedface",
        "UNSLOTH_CLAUDE_SUBAGENT_MODEL": MODEL["id"] + ":UD-Q4_K_XL",
        "UNSLOTH_CLAUDE_SUBAGENT_BYPASS_PERMISSIONS": "0",
        "UNSLOTH_CLAUDE_SUBAGENT_SANDBOX": "read-only",
        "UNSLOTH_CLAUDE_SUBAGENT_CONTEXT_WINDOW": str(MODEL["context_length"]),
        start._CLAUDE_SUBAGENT_SETTINGS_ENV: str(settings_path),
    }
    settings = json.loads(settings_path.read_text())
    assert settings["availableModels"] == [MODEL["id"] + ":UD-Q4_K_XL"]
    assert settings["env"]["ANTHROPIC_BASE_URL"] == BASE
    assert settings["env"]["ANTHROPIC_AUTH_TOKEN"] == "sk-unsloth-feedfacefeedface"
    for name in start._CLAUDE_ENV_UNSET:
        assert settings["env"][name] == ""
    skill = (plugin / "skills" / "local-agent" / "SKILL.md").read_text()
    assert "spawn an Unsloth agent or local agent" in skill
    assert "In plan mode" in skill
    assert "Ask Claude to spawn an Unsloth or local agent." in result.output


@pytest.mark.parametrize("suffix", ["", ":Q8_0"])
def test_connect_claude_as_subagent_attaches_to_a_kept_model(
    fake_studio, tmp_path, monkeypatch, suffix
):
    fake = start._http_json
    models = [
        {"id": "unsloth/Qwen3-4B-GGUF", "context_length": 32768},
        {"id": "unsloth/Qwen3-1.7B-GGUF", "context_length": 32768},
    ]

    def http_json(method, url, token, *args, **kwargs):
        if url.endswith("/api/inference/loaded-models"):
            return {"object": "list", "data": models}
        if "/api/inference/status" in url:
            return _kept_model_status(url)
        return fake(method, url, token, *args, **kwargs)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--as-subagent", "--no-launch", "--model", "unsloth/Qwen3-1.7B-GGUF" + suffix],
    )

    assert result.exit_code == 0, result.output
    assert "Switching" not in result.output
    assert "unloads" not in result.output
    loads = [payload for _, url, payload in fake_studio if url.endswith("/api/inference/load")]
    assert loads == (
        [{"model_path": "unsloth/Qwen3-1.7B-GGUF", "gguf_variant": "Q8_0"}] if suffix else []
    )
    assert "model unsloth/Qwen3-1.7B-GGUF:Q8_0" in result.output
    plugin = tmp_path / "agents" / "claude-subagent" / "unsloth-local-agent"
    mcp = json.loads((plugin / ".mcp.json").read_text())["mcpServers"]["unsloth"]
    assert mcp["env"]["UNSLOTH_CLAUDE_SUBAGENT_MODEL"] == "unsloth/Qwen3-1.7B-GGUF:Q8_0"


def test_claude_auto_route_tells_the_parent_to_delegate_routine_work(fake_studio, tmp_path):
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--as-subagent", "--auto-route", "--no-launch", "hello"],
    )
    assert result.exit_code == 0, result.output
    plugin = tmp_path / "agents" / "claude-subagent" / "unsloth-local-agent"
    assert _launch_command(result.output) == [
        "claude",
        "--plugin-dir",
        str(plugin),
        f"--allowedTools={start._CLAUDE_SUBAGENT_TOOL},{start._CLAUDE_SUBAGENT_PLAN_TOOL}",
        "hello",
    ]
    mcp = json.loads((plugin / ".mcp.json").read_text())["mcpServers"]["unsloth"]
    assert mcp["env"][start._CLAUDE_SUBAGENT_AUTO_ROUTE_ENV] == "1"
    skill = (plugin / "skills" / "local-agent" / "SKILL.md").read_text()
    assert "without being asked" in skill
    assert "Use when the user asks" not in skill
    assert "Claude hands routine work to it on its own." in result.output


def test_claude_auto_route_alone_adds_the_local_subagent(fake_studio, tmp_path):
    result = CliRunner().invoke(start.start_app, ["claude", "--auto-route", "--no-launch"])
    assert result.exit_code == 0, result.output
    plugin = tmp_path / "agents" / "claude-subagent" / "unsloth-local-agent"
    command = _launch_command(result.output)
    assert command[:3] == ["claude", "--plugin-dir", str(plugin)]
    assert "--model" not in command
    mcp = json.loads((plugin / ".mcp.json").read_text())["mcpServers"]["unsloth"]
    assert mcp["env"][start._CLAUDE_SUBAGENT_AUTO_ROUTE_ENV] == "1"
    assert "Claude hands routine work to it on its own." in result.output


def test_claude_auto_route_blocks_the_parents_own_file_and_shell_tools(fake_studio, tmp_path):
    result = CliRunner().invoke(start.start_app, ["claude", "--auto-route", "--no-launch"])
    assert result.exit_code == 0, result.output
    plugin = tmp_path / "agents" / "claude-subagent" / "unsloth-local-agent"
    plan_gate, route_gate = json.loads((plugin / "hooks" / "hooks.json").read_text())["hooks"][
        "PreToolUse"
    ]
    assert plan_gate["matcher"] == start._CLAUDE_SUBAGENT_TOOL
    assert route_gate["matcher"] == "Read|Grep|Glob|Bash|PowerShell|Monitor|NotebookRead|Agent|Task"
    [hook] = route_gate["hooks"]
    assert hook["type"] == "command"
    assert hook["args"][-1] == str(plugin / "hooks" / "route_gate.py")
    assert 0 < hook["timeout"] <= 30
    payload = json.dumps({"tool_name": "Read", "tool_input": {"file_path": "about.txt"}})
    for run in (
        lambda: subprocess.run(
            [sys.executable, str(plugin / "hooks" / "route_gate.py")],
            input = payload,
            capture_output = True,
            text = True,
            timeout = 30,
        ),
        lambda: subprocess.run(
            [hook["command"], *hook["args"]],
            input = payload,
            capture_output = True,
            text = True,
            timeout = 30,
        ),
    ):
        denied = run()
        assert denied.returncode == 0, denied.stderr
        output = json.loads(denied.stdout)["hookSpecificOutput"]
        assert output["hookEventName"] == "PreToolUse"
        assert output["permissionDecision"] == "deny"
        assert "unsloth_agent" in output["permissionDecisionReason"]
        assert "--auto-route" in output["permissionDecisionReason"]


def test_claude_auto_route_gate_lets_the_parent_work_after_a_local_failure(fake_studio, tmp_path):
    result = CliRunner().invoke(start.start_app, ["claude", "--auto-route", "--no-launch"])
    assert result.exit_code == 0, result.output
    plugin = tmp_path / "agents" / "claude-subagent" / "unsloth-local-agent"
    marker = plugin / "hooks" / start._CLAUDE_ROUTE_FALLBACK_FILE
    mcp = json.loads((plugin / ".mcp.json").read_text())["mcpServers"]["unsloth"]
    assert mcp["env"][start._CLAUDE_SUBAGENT_FALLBACK_ENV] == str(marker)

    def gate():
        return subprocess.run(
            [sys.executable, str(plugin / "hooks" / "route_gate.py")],
            input = json.dumps({"tool_name": "Read"}),
            capture_output = True,
            text = True,
            timeout = 30,
        )

    assert json.loads(gate().stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"
    marker.touch()
    allowed = gate()
    assert allowed.returncode == 0 and allowed.stdout == ""


def test_claude_persisted_plugin_drops_auto_route_state_without_the_flag(fake_studio, tmp_path):
    plugin = tmp_path / "agents" / "claude-subagent" / "unsloth-local-agent"
    marker = plugin / "hooks" / start._CLAUDE_ROUTE_FALLBACK_FILE
    assert (
        CliRunner().invoke(start.start_app, ["claude", "--auto-route", "--no-launch"]).exit_code
        == 0
    )
    marker.touch()
    assert (
        CliRunner().invoke(start.start_app, ["claude", "--auto-route", "--no-launch"]).exit_code
        == 0
    )
    assert not marker.exists()
    marker.touch()
    result = CliRunner().invoke(start.start_app, ["claude", "--as-subagent", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in (plugin / "hooks").iterdir()) == ["hooks.json", "plan_gate.py"]
    mcp = json.loads((plugin / ".mcp.json").read_text())["mcpServers"]["unsloth"]
    assert start._CLAUDE_SUBAGENT_FALLBACK_ENV not in mcp["env"]


def test_claude_as_subagent_without_auto_route_keeps_only_the_plan_gate(fake_studio, tmp_path):
    result = CliRunner().invoke(start.start_app, ["claude", "--as-subagent", "--no-launch"])
    assert result.exit_code == 0, result.output
    plugin = tmp_path / "agents" / "claude-subagent" / "unsloth-local-agent"
    [plan_gate] = json.loads((plugin / "hooks" / "hooks.json").read_text())["hooks"]["PreToolUse"]
    assert plan_gate["matcher"] == start._CLAUDE_SUBAGENT_TOOL
    assert sorted(p.name for p in (plugin / "hooks").iterdir()) == ["hooks.json", "plan_gate.py"]


def test_claude_auto_route_rejects_the_windows_claude_under_wsl(fake_studio, monkeypatch, tmp_path):
    monkeypatch.setattr(start, "_wsl_windows_executable", lambda command: "/mnt/c/claude.exe")
    result = CliRunner().invoke(start.start_app, ["claude", "--auto-route", "--no-launch"])
    assert result.exit_code == 1
    assert "--auto-route needs claude installed inside WSL" in result.output
    assert not (tmp_path / "agents" / "claude-subagent").exists()


@pytest.mark.parametrize("flag", ["--auto-route", "--auto-route=true"])
def test_pi_rejects_auto_route(flag):
    result = CliRunner().invoke(start.start_app, ["pi", "--as-subagent", flag])
    assert result.exit_code == 1
    assert "--auto-route is not supported for pi." in result.output


@pytest.mark.parametrize("auto_route", [False, True])
def test_opencode_auto_route_adds_a_read_only_plan_agent(fake_studio, monkeypatch, auto_route):
    captured = {}

    def inline_config(path, permission, **kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(start, "_opencode_subagent_inline_config", inline_config)
    flag = "--auto-route" if auto_route else "--as-subagent"
    result = CliRunner().invoke(start.start_app, ["opencode", flag, "--no-launch"])
    assert result.exit_code == 0, result.output
    assert captured["auto_route"] is auto_route
    agents = _opencode_inline_config(result.output)["agent"]
    if not auto_route:
        assert set(agents) == {"unsloth"}
        assert agents["unsloth"]["description"] == start._SUBAGENT_DESCRIPTION
        return
    assert set(agents) == {"unsloth", "unsloth-plan"}
    assert agents["unsloth"]["description"] == start._OPENCODE_AUTO_ROUTE_DESCRIPTION
    assert "permission" not in agents["unsloth"]
    plan = agents["unsloth-plan"]
    assert plan["mode"] == "subagent"
    assert plan["model"] == agents["unsloth"]["model"]
    assert plan["prompt"] == start._SUBAGENT_PLAN_INSTRUCTIONS
    assert plan["permission"] == {"edit": "deny", "bash": "deny"}
    assert "hands routine work to it on its own" in result.output


def _opencode_effective_config(monkeypatch, effective):
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda name: "/usr/bin/opencode")
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, json.dumps(effective), ""),
    )


def test_opencode_auto_route_restricts_every_agent_the_user_can_be_in(monkeypatch, tmp_path):
    effective = {
        "agent": {
            "reviewer": {"mode": "primary", "permission": {"read": "allow"}},
            "helper": {"mode": "subagent"},
        }
    }
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising = False)
    _opencode_effective_config(monkeypatch, effective)
    path = tmp_path / "opencode.json"
    plain = start._opencode_subagent_inline_config(path, {})
    assert "agent" not in plain and "plugin" not in plain
    assert not (tmp_path / start._OPENCODE_ROUTE_PLUGIN).exists()
    agents = start._opencode_subagent_inline_config(path, {}, auto_route = True)["agent"]
    assert set(agents) == {"build", "plan", "general", "explore", "reviewer", "helper"}
    for name in ("build", "general", "explore", "reviewer", "helper"):
        permission = agents[name]["permission"]
        for tool in ("grep", "glob", "list", "lsp", "edit"):
            assert permission[tool] == "deny"
        # OpenCode's free tier rejects a request without read or bash, so the plugin blocks them instead.
        assert not {"read", "bash"} & set(permission)
        # Last match wins in OpenCode, so the catch-all deny must come before the allow.
        assert list(permission["task"].items()) == [("*", "deny"), ("unsloth", "allow")]
    plan = agents["plan"]["permission"]
    assert plan["grep"] == plan["lsp"] == "deny"
    assert not {"read", "bash", "edit"} & set(plan)
    assert list(plan["task"].items()) == [("*", "deny"), ("unsloth-plan", "allow")]


def test_opencode_auto_route_blocks_read_and_bash_with_a_session_plugin(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising = False)
    _opencode_effective_config(monkeypatch, {})
    inline = start._opencode_subagent_inline_config(tmp_path / "opencode.json", {}, auto_route = True)
    plugin = tmp_path / start._OPENCODE_ROUTE_PLUGIN
    assert inline["plugin"] == [str(plugin)]
    script = plugin.read_text()
    assert script == start._OPENCODE_ROUTE_PLUGIN_SCRIPT
    assert 'const ROUTED = new Set(["read", "bash"]);' in script
    assert 'const LOCAL = new Set(["unsloth", "unsloth-plan"]);' in script
    assert '"tool.execute.before"' in script and '"chat.params"' in script
    assert "Hand the complete task to the @" in script
    assert "plugin" not in start._opencode_subagent_inline_config(tmp_path / "opencode.json", {})
    assert not plugin.exists()


def test_opencode_auto_route_recipe_loads_the_route_plugin(fake_studio, monkeypatch, tmp_path):
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising = False)
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda name: None)
    plugin = tmp_path / "agents" / "opencode-subagent" / start._OPENCODE_ROUTE_PLUGIN
    result = CliRunner().invoke(start.start_app, ["opencode", "--auto-route", "--no-launch"])
    assert result.exit_code == 0, result.output
    inline = _opencode_inline_config(result.output)
    assert inline["plugin"] == [str(plugin)]
    assert plugin.read_text() == start._OPENCODE_ROUTE_PLUGIN_SCRIPT
    assert "read" not in inline["agent"]["build"]["permission"]
    result = CliRunner().invoke(start.start_app, ["opencode", "--as-subagent", "--no-launch"])
    assert result.exit_code == 0, result.output
    inline = _opencode_inline_config(result.output)
    assert "plugin" not in inline
    assert set(inline["agent"]) == {"unsloth"}
    assert not plugin.exists()


def test_opencode_auto_route_keeps_the_users_plugins(monkeypatch, tmp_path):
    inherited = {"plugin": ["opencode-wakatime", ["./mine.js", {"level": 2}]]}
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", json.dumps(inherited))
    _opencode_effective_config(monkeypatch, {"plugin": ["from-global"]})
    inline = start._opencode_subagent_inline_config(tmp_path / "opencode.json", {}, auto_route = True)
    assert inline["plugin"] == [
        *inherited["plugin"],
        str(tmp_path / start._OPENCODE_ROUTE_PLUGIN),
    ]


def test_opencode_auto_route_keeps_an_inherited_agent_config(monkeypatch, tmp_path):
    inherited = {"agent": {"build": {"permission": {"webfetch": "ask"}, "steps": 5}}}
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", json.dumps(inherited))
    inline = start._opencode_subagent_inline_config(
        tmp_path / "opencode.json", {}, v2 = True, auto_route = True
    )
    build = inline["agent"]["build"]
    assert build["steps"] == 5
    assert build["permission"]["webfetch"] == "ask"
    assert build["permission"]["read"] == build["permission"]["bash"] == "deny"
    assert inline["agent"]["plan"]["permission"]["read"] == "deny"
    assert "plugin" not in inline
    assert not (tmp_path / start._OPENCODE_ROUTE_PLUGIN).exists()


@pytest.mark.parametrize("auto_route", [False, True])
def test_codex_auto_route_disables_only_the_parents_shell(
    fake_studio, tmp_path, monkeypatch, auto_route
):
    monkeypatch.setattr(start, "_codex_supports_model_catalog", lambda: True)
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    flag = "--auto-route" if auto_route else "--as-subagent"
    result = CliRunner().invoke(start.start_app, ["codex", flag, "--no-launch"])
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    home = tmp_path / "agents" / "codex-subagent"
    bridge = json.loads((home / "subagent.json").read_text())
    instructions = (home / "parent" / "AGENTS.md").read_text()
    child_profile = (home / "child" / f"{start._CODEX_PROFILE}.config.toml").read_text()
    assert "shell_tool" not in child_profile
    assert start._CODEX_SUBAGENT_ROUTING_INSTRUCTIONS in instructions
    if not auto_route:
        assert not any(value.startswith("features.") for value in command)
        assert "auto_route" not in bridge
        assert start._CODEX_AUTO_ROUTE_INSTRUCTIONS not in instructions
        return
    features = [command[i + 1] for i, value in enumerate(command) if value == "-c"]
    for feature in ("shell_tool", "multi_agent", "view_image"):
        assert f"features.{feature}=false" in features
    assert bridge["auto_route"] is True
    assert start._CODEX_AUTO_ROUTE_INSTRUCTIONS in instructions
    assert "Codex hands routine work to it on its own." in result.output


@pytest.mark.skipif(os.name == "nt", reason = "WSL scenario")
def test_claude_subagent_plugin_uses_wsl_for_windows_claude(monkeypatch, tmp_path):
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setenv("WSLENV", "EXISTING")
    monkeypatch.setattr(
        start.shutil,
        "which",
        lambda _: "/mnt/c/Users/x/AppData/Local/Programs/claude.exe",
    )
    server_env = {
        "UNSLOTH_CLAUDE_SUBAGENT_BASE_URL": BASE,
        "UNSLOTH_CLAUDE_SUBAGENT_API_KEY": "secret",
        "UNSLOTH_CLAUDE_SUBAGENT_MODEL": MODEL["id"],
    }
    plugin = start.write_claude_subagent_plugin(tmp_path, server_env)
    mcp = json.loads((plugin / ".mcp.json").read_text())["mcpServers"]["unsloth"]
    settings_path = next(plugin.glob("settings-*.json"))
    assert mcp["command"] == "wsl.exe"
    assert mcp["args"] == [
        "-d",
        "Ubuntu",
        "--",
        sys.executable,
        "-m",
        start._CLAUDE_SUBAGENT_MCP_MODULE,
    ]
    assert mcp["env"]["UNSLOTH_CLAUDE_SUBAGENT_API_KEY"] == "secret"
    assert mcp["env"][start._CLAUDE_SUBAGENT_SETTINGS_ENV] == str(settings_path)
    assert mcp["env"]["WSLENV"].split(":") == [
        "EXISTING",
        "UNSLOTH_CLAUDE_SUBAGENT_BASE_URL",
        "UNSLOTH_CLAUDE_SUBAGENT_API_KEY",
        "UNSLOTH_CLAUDE_SUBAGENT_MODEL",
        start._CLAUDE_SUBAGENT_SETTINGS_ENV,
    ]


def test_connect_claude_compact_window_omitted_without_context(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "_resolve_model", lambda *a, **k: {"id": "local-model"})
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in result.output
    assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in result.output
    assert "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE" not in result.output


def test_launch_native_posix_child_gets_current_pwd(fake_studio, monkeypatch, tmp_path):
    captured = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PWD", "/stale/outer/repo")
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/opencode")

    def run(command, env):
        captured["command"] = command
        captured["env"] = env
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(start.subprocess, "run", run)

    result = CliRunner().invoke(start.start_app, ["opencode"])

    assert result.exit_code == 0, result.output
    assert captured["command"][0] == "/usr/local/bin/opencode"
    if os.name != "nt":
        assert captured["env"]["PWD"] == os.getcwd()


@pytest.mark.skipif(os.name == "nt", reason = "POSIX exec signal semantics")
def test_launch_leaves_child_able_to_handle_sigint(monkeypatch, tmp_path):
    # SIG_IGN reached the agent too, so hermes could never be interrupted.
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import signal, sys\n"
        "sys.exit(17 if signal.getsignal(signal.SIGINT) == signal.SIG_IGN else 0)\n",
        encoding = "utf-8",
    )
    monkeypatch.setattr(start.shutil, "which", lambda _: sys.executable)
    monkeypatch.setattr(start, "_augment_path_with_install_dirs", lambda: None)
    before = signal.getsignal(signal.SIGINT)

    code = start._launch([sys.executable, str(probe)], {}, install_hint = "n/a")

    assert code == 0, "child saw SIG_IGN and could never be interrupted"
    assert signal.getsignal(signal.SIGINT) is before


def test_connect_claude_launch_scrubs_conflicting_auth_env(fake_studio, monkeypatch):
    captured = {}
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-anthropic-stale")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-stale")
    monkeypatch.setenv("ANTHROPIC_UNIX_SOCKET", "/tmp/remote-claude.sock")
    monkeypatch.setenv("CLAUDE_CODE_USE_FOUNDRY", "1")
    monkeypatch.setenv(
        "ANTHROPIC_FOUNDRY_BASE_URL",
        "https://corporate-gateway.azure-api.net/anthropic-stream",
    )
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "my-foundry-resource")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_ANTHROPIC_AWS", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_MANTLE", "1")
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start, "_claude_flags", lambda *a, **k: [])

    def run(command, env):
        captured["command"] = command
        captured["env"] = env
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(start.subprocess, "run", run)
    result = CliRunner().invoke(start.start_app, ["claude"])

    assert result.exit_code == 0, result.output
    assert captured["command"] == ["/usr/local/bin/claude", "--model", MODEL["id"]]
    for name in start._CLAUDE_ENV_UNSET:
        assert name not in captured["env"]
    assert captured["env"]["ANTHROPIC_AUTH_TOKEN"] == "sk-unsloth-feedfacefeedface"
    assert captured["env"]["ANTHROPIC_BASE_URL"] == BASE
    assert captured["env"]["ANTHROPIC_MODEL"] == MODEL["id"]
    assert captured["env"]["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "0"
    assert captured["env"]["CLAUDE_CODE_TOTAL_TOKENS_REMINDER"] == "off"


@pytest.mark.skipif(
    os.name == "nt",
    reason = "WSL-from-Linux scenario (calling a Windows agent .exe from inside WSL); "
    "os.name is 'posix' under WSL, so this path can't run on a native Windows runner.",
)
def test_connect_claude_windows_shim_from_wsl_bridges_env(fake_studio, monkeypatch, tmp_path):
    captured = {}
    windows_settings = r"C:\\Users\\samle\\AppData\\Local\\unsloth\\settings.json"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PWD", "/stale/outer/repo")
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-anthropic-stale")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-stale")
    monkeypatch.setattr(
        start.shutil, "which", lambda _: "/mnt/c/Users/samle/AppData/Roaming/npm/claude"
    )
    monkeypatch.setattr(start, "_wsl_windows_path", lambda _: windows_settings)
    monkeypatch.setattr(
        start,
        "_claude_flags",
        lambda model_id, settings: ["--settings", settings],
    )

    def run(command, env):
        captured["command"] = command
        captured["env"] = env
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(start.subprocess, "run", run)
    result = CliRunner().invoke(start.start_app, ["claude"])

    assert result.exit_code == 0, result.output
    assert captured["command"] == [
        "/mnt/c/Users/samle/AppData/Roaming/npm/claude",
        "--model",
        MODEL["id"],
        "--settings",
        windows_settings,
    ]
    for name in start._CLAUDE_ENV_UNSET:
        assert captured["env"][name] == ""
    assert captured["env"]["ANTHROPIC_AUTH_TOKEN"] == "sk-unsloth-feedfacefeedface"
    assert captured["env"]["ANTHROPIC_BASE_URL"] == BASE
    assert captured["env"]["ANTHROPIC_MODEL"] == MODEL["id"]
    assert captured["env"]["PWD"] == str(tmp_path)

    assert "PWD/p" in captured["env"]["WSLENV"].split(":")
    for name in (
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_MODEL",
        *start._CLAUDE_ENV_UNSET,
    ):
        assert name in captured["env"]["WSLENV"].split(":")


def _npm_node_cmd_shim(
    target: str,
    *,
    node_args: str = "",
    environment: tuple[tuple[str, str], ...] = (),
    cmd_shim_version: int = 7,
) -> str:
    environment_lines = "".join(f"@SET {name}={value}\r\n" for name, value in environment)
    legacy_pathext = "  SET PATHEXT=%PATHEXT:;.JS;=;%\r\n" if cmd_shim_version < 9 else ""
    current_pathext = "set PATHEXT=%PATHEXT:;.JS;=;% & " if cmd_shim_version >= 9 else ""
    return (
        "@ECHO off\r\n"
        "GOTO start\r\n"
        ":find_dp0\r\n"
        "SET dp0=%~dp0\r\n"
        "EXIT /b\r\n"
        ":start\r\n"
        "SETLOCAL\r\n"
        "CALL :find_dp0\r\n"
        f"{environment_lines}"
        "\r\n"
        'IF EXIST "%dp0%\\node.exe" (\r\n'
        '  SET "_prog=%dp0%\\node.exe"\r\n'
        ") ELSE (\r\n"
        '  SET "_prog=node"\r\n'
        f"{legacy_pathext}"
        ")\r\n"
        "\r\n"
        f"endLocal & goto #_undefined_# 2>NUL || title %COMSPEC% & {current_pathext}"
        f'"%_prog%" {node_args} "%dp0%\\{target}" %*\r\n'
    )


def test_launch_windows_npm_shim_preserves_multiline_argument(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    cmd = tmp_path / "fake-agent.cmd"
    target = tmp_path / "node_modules" / "fake-agent" / "index.js"
    target.parent.mkdir(parents = True)
    target.write_text("", encoding = "utf-8")
    cmd.write_bytes(_npm_node_cmd_shim(r"node_modules\fake-agent\index.js").encode())
    captured = {}

    def which(name):
        return str(cmd) if name == "fake-agent" else r"C:\Program Files\nodejs\node.exe"

    def run(command, env):
        captured["command"] = command
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(start.shutil, "which", which)
    monkeypatch.setattr(start.subprocess, "run", run)

    code = start._launch(
        ["fake-agent", 'first line\nsecond "quoted" line'],
        {},
        install_hint = "unused",
    )

    assert code == 0
    assert captured["command"] == [
        r"C:\Program Files\nodejs\node.exe",
        str(target),
        'first line\nsecond "quoted" line',
    ]


def test_resolved_launch_command_handles_current_npm_node_shim(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    cmd = tmp_path / "fake-agent.cmd"
    target = tmp_path / "node_modules" / "fake-agent" / "index.js"
    target.parent.mkdir(parents = True)
    target.write_text("#!/usr/bin/env node\n", encoding = "utf-8")
    cmd.write_bytes(
        _npm_node_cmd_shim(
            r"node_modules\fake-agent\index.js",
            cmd_shim_version = 9,
        ).encode()
    )
    monkeypatch.setattr(start.shutil, "which", lambda name: r"C:\Program Files\nodejs\node.exe")

    assert start._resolved_launch_command(str(cmd), ["--flag"]) == [
        r"C:\Program Files\nodejs\node.exe",
        str(target),
        "--flag",
    ]


def test_resolved_launch_command_ignores_node_js_pathext_shadow(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    cmd = tmp_path / "fake-agent.cmd"
    target = tmp_path / "node_modules" / "fake-agent" / "index.js"
    target.parent.mkdir(parents = True)
    target.write_text("#!/usr/bin/env node\n", encoding = "utf-8")
    cmd.write_bytes(_npm_node_cmd_shim(r"node_modules\fake-agent\index.js").encode())
    resolved_names = []

    def which(name):
        resolved_names.append(name)
        return {
            "node": r"C:\shadow\node.js",
            "node.exe": r"C:\Program Files\nodejs\node.exe",
        }.get(name)

    monkeypatch.setattr(start.shutil, "which", which)

    assert start._resolved_launch_command(str(cmd), ["--flag"]) == [
        r"C:\Program Files\nodejs\node.exe",
        str(target),
        "--flag",
    ]
    assert resolved_names == ["node.exe"]


def test_resolved_launch_command_accepts_extensionless_node_target(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    cmd = tmp_path / "fake-agent.cmd"
    target = tmp_path / "node_modules" / "fake-agent" / "cli"
    target.parent.mkdir(parents = True)
    target.write_text("#!/usr/bin/env node\n", encoding = "utf-8")
    cmd.write_bytes(_npm_node_cmd_shim(r"node_modules\fake-agent\cli").encode())
    monkeypatch.setattr(start.shutil, "which", lambda name: r"C:\Program Files\nodejs\node.exe")

    assert start._resolved_launch_command(str(cmd), ["--flag"]) == [
        r"C:\Program Files\nodejs\node.exe",
        str(target),
        "--flag",
    ]


def test_resolved_launch_command_prefers_cmd_sibling_of_extensionless_shim(monkeypatch, tmp_path):
    # which() can resolve the extensionless POSIX shim, which CreateProcess rejects (#9167).
    _simulate_windows(monkeypatch)
    posix_shim = tmp_path / "fake-agent"
    posix_shim.write_text("#!/bin/sh\n", encoding = "utf-8")
    cmd = tmp_path / "fake-agent.cmd"
    target = tmp_path / "node_modules" / "fake-agent" / "index.js"
    target.parent.mkdir(parents = True)
    target.write_text("#!/usr/bin/env node\n", encoding = "utf-8")
    cmd.write_bytes(_npm_node_cmd_shim(r"node_modules\fake-agent\index.js").encode())
    monkeypatch.setattr(start.shutil, "which", lambda name: r"C:\Program Files\nodejs\node.exe")

    assert start._resolved_launch_command(str(posix_shim), ["--flag"]) == [
        r"C:\Program Files\nodejs\node.exe",
        str(target),
        "--flag",
    ]


def test_resolved_launch_command_keeps_extensionless_shim_without_sibling(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    executable = tmp_path / "fake-agent"
    executable.write_text("#!/bin/sh\n", encoding = "utf-8")

    assert start._resolved_launch_command(str(executable), ["--flag"]) == [
        str(executable),
        "--flag",
    ]


def test_prefer_cmd_sibling_leaves_an_unreadable_resolution_alone(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    executable = tmp_path / "fake-agent"
    executable.mkdir()
    (tmp_path / "fake-agent.cmd").write_text("@ECHO off\n", encoding = "utf-8")

    assert start._resolved_launch_command(str(executable), ["--flag"]) == [
        str(executable),
        "--flag",
    ]


def test_prefer_cmd_sibling_is_none_safe_and_posix_noop(monkeypatch, tmp_path):
    assert start._prefer_windows_cmd_sibling(None) is None
    # Pin os.name: on a Windows runner the rescue would fire.
    monkeypatch.setattr(start.os, "name", "posix")
    shim = tmp_path / "fake-agent"
    shim.write_text("#!/bin/sh\n", encoding = "utf-8")
    (tmp_path / "fake-agent.cmd").write_text("@ECHO off\n", encoding = "utf-8")
    assert start._prefer_windows_cmd_sibling(str(shim)) == str(shim)


def test_resolved_launch_command_rescues_uppercase_cmd_sibling(monkeypatch, tmp_path):
    # Compare identity: a case-insensitive volume answers the .cmd probe with the same file.
    _simulate_windows(monkeypatch)
    posix_shim = tmp_path / "fake-agent"
    posix_shim.write_text("#!/bin/sh\n", encoding = "utf-8")
    cmd = tmp_path / "fake-agent.CMD"
    cmd.write_text("@ECHO off\ncustom-wrapper %*\n", encoding = "utf-8")

    resolved = start._resolved_launch_command(str(posix_shim), ["--flag"])
    assert resolved[1:] == ["--flag"]
    assert os.path.samefile(resolved[0], str(cmd))


def test_which_with_install_dirs_applies_the_cmd_sibling_preference(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    posix_shim = tmp_path / "fake-agent"
    posix_shim.write_text("#!/bin/sh\n", encoding = "utf-8")
    cmd = tmp_path / "fake-agent.cmd"
    cmd.write_text("@ECHO off\n", encoding = "utf-8")
    monkeypatch.setattr(start, "_augment_path_with_install_dirs", lambda: None)
    monkeypatch.setattr(start.shutil, "which", lambda name: str(posix_shim))

    assert start._which_with_install_dirs("fake-agent") == str(cmd)


def test_resolved_launch_command_rescues_dotted_bin_name_shim(monkeypatch, tmp_path):
    # cmd-shim appends .cmd to the whole bin name.
    _simulate_windows(monkeypatch)
    posix_shim = tmp_path / "fake.agent"
    posix_shim.write_text("#!/bin/sh\n", encoding = "utf-8")
    cmd = tmp_path / "fake.agent.cmd"
    target = tmp_path / "node_modules" / "fake-agent" / "index.js"
    target.parent.mkdir(parents = True)
    target.write_text("#!/usr/bin/env node\n", encoding = "utf-8")
    cmd.write_bytes(_npm_node_cmd_shim(r"node_modules\fake-agent\index.js").encode())
    monkeypatch.setattr(start.shutil, "which", lambda name: r"C:\Program Files\nodejs\node.exe")

    assert start._resolved_launch_command(str(posix_shim), ["--flag"]) == [
        r"C:\Program Files\nodejs\node.exe",
        str(target),
        "--flag",
    ]


def test_resolved_launch_command_keeps_extensionless_pe_binary_over_stale_sibling(
    monkeypatch, tmp_path
):
    # CreateProcess runs a PE regardless of its name; only shebang files are shims.
    _simulate_windows(monkeypatch)
    executable = tmp_path / "fake-agent"
    executable.write_bytes(b"MZ\x90\x00")
    stale = tmp_path / "fake-agent.cmd"
    stale.write_text("@ECHO off\nold-wrapper %*\n", encoding = "utf-8")

    assert start._resolved_launch_command(str(executable), ["--flag"]) == [
        str(executable),
        "--flag",
    ]


def test_resolved_launch_command_falls_through_to_non_npm_cmd_sibling(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    posix_shim = tmp_path / "fake-agent"
    posix_shim.write_text("#!/bin/sh\n", encoding = "utf-8")
    cmd = tmp_path / "fake-agent.cmd"
    cmd.write_text("@ECHO off\ncustom-wrapper %*\n", encoding = "utf-8")

    assert start._resolved_launch_command(str(posix_shim), ["--flag"]) == [str(cmd), "--flag"]


def test_launch_windows_npm_shim_preserves_shebang_args_and_environment(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    cmd = tmp_path / "fake-agent.cmd"
    target = tmp_path / "node_modules" / "fake-agent" / "index.js"
    target.parent.mkdir(parents = True)
    target.write_text(
        "#!/usr/bin/env NODE_OPTIONS=--trace-warnings node --no-warnings\n",
        encoding = "utf-8",
    )
    cmd.write_bytes(
        _npm_node_cmd_shim(
            r"node_modules\fake-agent\index.js",
            node_args = "--no-warnings",
            environment = (("NODE_OPTIONS", "--trace-warnings"),),
        ).encode()
    )
    captured = {}

    def which(name):
        return str(cmd) if name == "fake-agent" else r"C:\Program Files\nodejs\node.exe"

    def run(command, env):
        captured["command"] = command
        captured["env"] = env
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(start.shutil, "which", which)
    monkeypatch.setattr(start.subprocess, "run", run)

    code = start._launch(
        ["fake-agent", 'first line\nsecond "quoted" line'],
        {},
        install_hint = "unused",
    )

    assert code == 0
    assert captured["command"] == [
        r"C:\Program Files\nodejs\node.exe",
        "--no-warnings",
        str(target),
        'first line\nsecond "quoted" line',
    ]
    assert captured["env"]["NODE_OPTIONS"] == "--trace-warnings"


def test_resolved_launch_command_uses_native_npm_entrypoint(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    cmd = tmp_path / "fake-agent.cmd"
    target = tmp_path / "node_modules" / "fake-agent" / "agent.exe"
    target.parent.mkdir(parents = True)
    target.write_bytes(b"")
    cmd.write_bytes(
        (
            "@ECHO off\r\n"
            "GOTO start\r\n"
            ":find_dp0\r\n"
            "SET dp0=%~dp0\r\n"
            "EXIT /b\r\n"
            ":start\r\n"
            "SETLOCAL\r\n"
            "CALL :find_dp0\r\n"
            '"%dp0%\\node_modules\\fake-agent\\agent.exe" %*\r\n'
        ).encode()
    )

    assert start._resolved_launch_command(str(cmd), ["--flag", "two words"]) == [
        str(target),
        "--flag",
        "two words",
    ]


def test_resolved_launch_command_handles_project_local_npm_shim(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    node_modules = tmp_path / "project" / "node_modules"
    cmd = node_modules / ".bin" / "fake-agent.cmd"
    target = node_modules / "fake-agent" / "index.js"
    cmd.parent.mkdir(parents = True)
    target.parent.mkdir(parents = True)
    target.write_text("", encoding = "utf-8")
    cmd.write_bytes(_npm_node_cmd_shim(r"..\fake-agent\index.js").encode())
    monkeypatch.setattr(start.shutil, "which", lambda name: r"C:\Program Files\nodejs\node.exe")

    assert start._resolved_launch_command(str(cmd), ["--flag"]) == [
        r"C:\Program Files\nodejs\node.exe",
        str(target),
        "--flag",
    ]


def test_resolved_launch_command_leaves_custom_npm_like_wrapper_unchanged(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    cmd = tmp_path / "custom-agent.cmd"
    target = tmp_path / "node_modules" / "fake-agent" / "index.js"
    target.parent.mkdir(parents = True)
    target.write_text("", encoding = "utf-8")
    contents = _npm_node_cmd_shim(r"node_modules\fake-agent\index.js")
    cmd.write_bytes(
        contents.replace(
            "CALL :find_dp0\r\n", "CALL :find_dp0\r\nSET AGENT_MODE=custom\r\n"
        ).encode()
    )

    assert start._resolved_launch_command(str(cmd), ["--flag"]) == [str(cmd), "--flag"]


def test_resolved_launch_command_leaves_non_npm_batch_file_unchanged(monkeypatch, tmp_path):
    _simulate_windows(monkeypatch)
    cmd = tmp_path / "custom-agent.cmd"
    cmd.write_bytes(b'@echo off\r\n"%dp0%\\custom.exe" %*\r\n')

    assert start._resolved_launch_command(str(cmd), ["--flag"]) == [str(cmd), "--flag"]


@pytest.mark.skipif(
    os.name == "nt",
    reason = "WSL-from-Linux scenario (calling a Windows agent .exe from inside WSL); "
    "os.name is 'posix' under WSL, so this path can't run on a native Windows runner.",
)
def test_connect_claude_no_launch_windows_shim_from_wsl_prints_wslenv(
    fake_studio, monkeypatch, tmp_path
):
    windows_settings = r"C:\\Users\\samle\\AppData\\Local\\unsloth\\settings.json"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PWD", "/stale/outer/repo")
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setattr(
        start.shutil, "which", lambda _: "/mnt/c/Users/samle/AppData/Roaming/npm/claude"
    )
    monkeypatch.setattr(start, "_wsl_windows_path", lambda _: windows_settings)

    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])

    assert result.exit_code == 0, result.output
    for name in start._CLAUDE_ENV_UNSET:
        assert f"export {name}=" in result.output
    assert "export WSLENV=" in result.output
    # PWD must not be frozen into the recipe: WSLENV PWD/p translates the live PWD.
    assert "export PWD=" not in result.output
    assert "PWD/p" in result.output
    assert "ANTHROPIC_AUTH_TOKEN" in result.output
    assert "CLAUDE_CODE_OAUTH_TOKEN" in result.output
    command = _launch_command(result.output)
    assert command[command.index("--settings") + 1] == windows_settings


@pytest.mark.parametrize("args", [[], ["--listen", "stdio://"]])
def test_codex_app_server_uses_local_provider_over_clean_stdio(
    fake_studio, monkeypatch, tmp_path, args
):
    launched = []
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr(start, "_last_start_path", lambda: tmp_path / "last.json")
    (tmp_path / "config.toml").write_text('model = "personal"')

    def launch(command, env, **kwargs):
        home = Path(env["CODEX_HOME"])
        text = (home / "config.toml").read_text()
        assert env["UNSLOTH_STUDIO_AUTH_TOKEN"] not in text + str(command)
        config = _parse_toml(text)
        assert (home / config["model_catalog_json"]).is_file()
        launched.append((command, config, home))
        return 0

    monkeypatch.setattr(start, "_launch", launch)
    result = CliRunner().invoke(start.start_app, ["codex", "--lean", "app-server", *args])
    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert "Unsloth ready" in result.stderr and "sk-unsloth-" not in result.stderr
    ((command, config, home),) = launched
    assert not home.exists() and not (tmp_path / "last.json").exists()
    assert (tmp_path / "config.toml").read_text() == 'model = "personal"'
    assert command == ["codex", "app-server", "--listen", "stdio://"]
    assert config["model"] == MODEL["id"]
    assert config["model_context_window"] == MODEL["context_length"]
    assert config["web_search"] == "disabled"
    provider = config["model_providers"][config["model_provider"]]
    assert provider["base_url"] == BASE + "/v1"
    assert provider["env_key"] == "UNSLOTH_STUDIO_AUTH_TOKEN"
    assert provider["requires_openai_auth"] is False


def test_codex_app_server_refuses_network_listener_before_connect(fake_studio):
    result = CliRunner().invoke(
        start.start_app, ["codex", "app-server", "--listen", "ws://127.0.0.1:4500"]
    )
    assert result.exit_code != 0 and "stdio" in result.output
    assert not fake_studio


def test_connect_codex_no_launch(fake_studio, tmp_path):
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch"])
    assert result.exit_code == 0, result.output
    for name in start._CODEX_ENV_UNSET:
        _assert_env_unset(result.output, name)
    _assert_env_set(result.output, "UNSLOTH_STUDIO_AUTH_TOKEN", "sk-unsloth-feedfacefeedface")
    assert "codex --oss --profile unsloth_api" in result.output
    home = tmp_path / "agents" / "codex"
    _assert_env_set(result.output, "CODEX_HOME", str(home))
    assert (home / "config.toml").exists()
    assert (home / "unsloth_api.config.toml").exists()


@pytest.mark.parametrize(
    "flags",
    [
        ["--profile", "work"],
        ["--profile=work"],
        ["-p", "work"],
        ["-pwork"],
        ["exec", "-p", "work", "Say hello."],
    ],
)
def test_codex_layers_the_users_profile_into_its_own(fake_studio, tmp_path, monkeypatch, flags):
    pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "work.config.toml").write_text(
        'model_verbosity = "low"\nmodel_provider = "openai"\nmodel = "gpt-5"\n\n'
        "[features]\napply_patch_preserve_line_endings = false\nweb_search = true\n"
    )
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    home = tmp_path / "agents" / "codex"

    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch", *flags])
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    profiles = [a for a in command if a.startswith(("--profile", "-p"))]
    assert profiles == ["--profile"]
    assert command[command.index("--profile") + 1] == "unsloth_api"
    assert "work" not in command
    profile = _parse_toml((home / "unsloth_api.config.toml").read_text())
    assert profile["model_verbosity"] == "low"
    assert profile["model_provider"] == "unsloth_api"
    assert profile["model"] == MODEL["id"]
    assert profile["features"] == {"apply_patch_preserve_line_endings": True, "web_search": True}

    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "model_verbosity" not in (home / "unsloth_api.config.toml").read_text()


def test_codex_profile_without_a_file_is_dropped(fake_studio, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "user-codex"))
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch", "--profile", "work"])
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command.count("--profile") == 1
    assert "work" not in command


def test_codex_profile_paths_stay_relative_to_the_users_home(fake_studio, tmp_path, monkeypatch):
    pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "work.config.toml").write_text(
        'model_instructions_file = "instructions.md"\nlog_dir = "~/logs"\n'
        'file_opener = "instructions.md"\njs_repl_node_path = "bin/node"\n'
        'js_repl_node_module_dirs = ["node_modules"]\n\n'
        f'[sandbox_workspace_write]\nwritable_roots = ["../shared", {json.dumps(str(tmp_path))}]\n'
    )
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    home = tmp_path / "agents" / "codex"

    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch", "-p", "work"])
    assert result.exit_code == 0, result.output
    profile = _parse_toml((home / "unsloth_api.config.toml").read_text())
    assert profile["model_instructions_file"] == str(source_home / "instructions.md")
    assert profile["log_dir"] == "~/logs"
    assert profile["file_opener"] == "instructions.md"
    assert profile["js_repl_node_path"] == str(source_home / "bin" / "node")
    assert profile["js_repl_node_module_dirs"] == [str(source_home / "node_modules")]
    assert profile["sandbox_workspace_write"]["writable_roots"] == [
        str(tmp_path / "shared"),
        str(tmp_path),
    ]


def test_codex_profile_paths_use_the_windows_dialect_under_wsl(tmp_path, monkeypatch):
    pytest.importorskip("tomllib")
    (tmp_path / "work.config.toml").write_text(
        'model_instructions_file = "prompts/instructions.md"\n'
        'experimental_compact_prompt_file = "C:/Users/me/compact.md"\n'
    )
    monkeypatch.setattr(start, "_wsl_windows_executable", lambda _: "/mnt/c/npm/codex")
    monkeypatch.setattr(start, "_wsl_windows_path", lambda _: "C:\\Users\\me\\.codex")

    settings = start._codex_user_profile(tmp_path, "work")
    assert settings["model_instructions_file"] == "C:\\Users\\me\\.codex\\prompts\\instructions.md"
    assert settings["experimental_compact_prompt_file"] == "C:/Users/me/compact.md"


def test_codex_profile_cannot_replace_the_unsloth_provider(fake_studio, tmp_path, monkeypatch):
    pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "work.config.toml").write_text(
        '[model_providers.unsloth_api]\nbase_url = "http://127.0.0.1:9/v1"\n\n'
        '[model_providers.other]\nbase_url = "http://127.0.0.1:8/v1"\n'
    )
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    home = tmp_path / "agents" / "codex"

    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch", "-p", "work"])
    assert result.exit_code == 0, result.output
    profile = _parse_toml((home / "unsloth_api.config.toml").read_text())
    assert profile["model_providers"] == {"other": {"base_url": "http://127.0.0.1:8/v1"}}


def test_codex_profile_follows_a_managed_homes_origin(fake_studio, tmp_path, monkeypatch):
    pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "work.config.toml").write_text('sandbox_mode = "read-only"\n')
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "unsloth_mcp_servers.json").write_text(
        json.dumps({"source": str(source_home), "origin": str(source_home), "tables": []})
    )
    monkeypatch.setenv("CODEX_HOME", str(managed))
    home = tmp_path / "agents" / "codex"

    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch", "-p", "work"])
    assert result.exit_code == 0, result.output
    profile = _parse_toml((home / "unsloth_api.config.toml").read_text())
    assert profile["sandbox_mode"] == "read-only"


def test_codex_profile_it_cannot_read_stops_with_its_path(fake_studio, tmp_path, monkeypatch):
    pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "work.config.toml").write_text(
        'shell_environment_policy = {\n  inherit = "core",\n}\n'
    )
    monkeypatch.setenv("CODEX_HOME", str(source_home))

    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch", "--profile", "work"])
    assert result.exit_code != 0
    assert "work.config.toml" in result.output


def test_codex_no_launch_recipes_keep_their_mode(fake_studio, tmp_path):
    runner = CliRunner()
    stock = runner.invoke(start.start_app, ["codex", "--no-launch"])
    lean = runner.invoke(start.start_app, ["codex", "--lean", "--no-launch"])
    assert stock.exit_code == lean.exit_code == 0, stock.output + lean.output
    assert "codex --oss --profile unsloth_api" in stock.output
    assert "codex --oss --profile unsloth_api_lean" in lean.output

    home = tmp_path / "agents" / "codex"
    lean_profile = home / "unsloth_api_lean.config.toml"
    stock_profile = home / "unsloth_api.config.toml"
    lean_settings = _parse_toml(lean_profile.read_text())
    assert lean_settings["web_search"] == "disabled"
    assert "web_search" not in _parse_toml(stock_profile.read_text())
    stock_again = runner.invoke(start.start_app, ["codex", "--no-launch"])
    assert stock_again.exit_code == 0, stock_again.output
    assert _parse_toml(lean_profile.read_text()) == lean_settings


def test_codex_lean_layers_the_users_profile(fake_studio, tmp_path, monkeypatch):
    pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "work.config.toml").write_text(
        'sandbox_mode = "workspace-write"\nweb_search = "live"\n'
    )
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    result = CliRunner().invoke(
        start.start_app, ["codex", "--lean", "--no-launch", "--profile", "work"]
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command[command.index("--profile") + 1] == "unsloth_api_lean"
    assert "work" not in command
    profile = _parse_toml(
        (tmp_path / "agents" / "codex" / "unsloth_api_lean.config.toml").read_text()
    )
    assert profile["sandbox_mode"] == "workspace-write"
    assert profile["web_search"] == "disabled"


def test_codex_keeps_the_users_mcp_servers(fake_studio, tmp_path, monkeypatch):
    tomllib = pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    user_config = source_home / "config.toml"
    user_config.write_text(
        'model = "cloud-model"\n\n'
        '[mcp_servers.weather]\ncommand = "python3"\nargs = ["weather.py"]\n\n'
        '[mcp_servers.weather.env]\nUNITS = "metric"\n\n'
        '[mcp_servers.docs]\nurl = "http://127.0.0.1:9000/mcp"\n'
    )
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    home = tmp_path / "agents" / "codex"

    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = tomllib.loads((home / "config.toml").read_text())
    assert config["mcp_servers"] == {
        "weather": {"command": "python3", "args": ["weather.py"], "env": {"UNITS": "metric"}},
        "docs": {"url": "http://127.0.0.1:9000/mcp"},
    }
    assert "model" not in config
    assert config["model_providers"]["unsloth_api"]["base_url"].endswith("/v1")

    user_config.write_text('[mcp_servers.docs]\nurl = "http://127.0.0.1:9000/mcp"\n')
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = tomllib.loads((home / "config.toml").read_text())
    assert config["mcp_servers"] == {"docs": {"url": "http://127.0.0.1:9000/mcp"}}
    assert user_config.read_text() == '[mcp_servers.docs]\nurl = "http://127.0.0.1:9000/mcp"\n'


def test_codex_keeps_the_users_instructions_skills_rules_and_prompts(
    fake_studio, tmp_path, monkeypatch
):
    source_home = tmp_path / "user-codex"
    (source_home / "skills" / "release").mkdir(parents = True)
    (source_home / "skills" / "release" / "SKILL.md").write_text("release steps\n")
    (source_home / "rules").mkdir()
    (source_home / "rules" / "default.rules").write_text(
        'prefix_rule(pattern = ["rm"], decision = "forbidden")\n'
    )
    (source_home / "prompts").mkdir()
    (source_home / "prompts" / "summarize.md").write_text("Summarize the diff.\n")
    (source_home / "AGENTS.md").write_text("Answer in French.\n")
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    home = tmp_path / "agents" / "codex"

    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    assert (home / "AGENTS.md").read_text() == "Answer in French.\n"
    assert (home / "skills" / "release" / "SKILL.md").read_text() == "release steps\n"
    assert "forbidden" in (home / "rules" / "user-default.rules").read_text()
    assert not (home / "rules").is_symlink()
    assert (home / "prompts" / "summarize.md").read_text() == "Summarize the diff.\n"
    # Codex persists an approval by appending to $CODEX_HOME/rules/default.rules.
    with open(home / "rules" / "default.rules", "a") as rules:
        rules.write('prefix_rule(pattern = ["ls"], decision = "allow")\n')
    assert "allow" not in (source_home / "rules" / "default.rules").read_text()

    (source_home / "AGENTS.md").unlink()
    (source_home / "AGENTS.override.md").write_text("Answer in German.\n")
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    assert (home / "AGENTS.override.md").read_text() == "Answer in German.\n"
    assert not os.path.lexists(home / "AGENTS.md")
    assert (source_home / "AGENTS.override.md").read_text() == "Answer in German.\n"


def test_codex_refreshes_copied_user_files_without_symlinks(fake_studio, tmp_path, monkeypatch):
    source_home = tmp_path / "user-codex"
    (source_home / "skills" / "old").mkdir(parents = True)
    (source_home / "AGENTS.md").write_text("first\n")
    monkeypatch.setenv("CODEX_HOME", str(source_home))

    def deny_symlink(*args, **kwargs):
        raise OSError("symlinks unavailable")

    monkeypatch.setattr(Path, "symlink_to", deny_symlink)
    monkeypatch.setattr(start, "_create_directory_junction", lambda source, target: False)
    home = tmp_path / "agents" / "codex"
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    assert (home / "skills" / "old").is_dir()

    (source_home / "AGENTS.md").write_text("second\n")
    (source_home / "skills" / "old").rmdir()
    (source_home / "skills" / "new").mkdir()
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    assert (home / "AGENTS.md").read_text() == "second\n"
    assert not (home / "skills" / "old").exists()
    assert (home / "skills" / "new").is_dir()


def test_codex_merges_user_rules_into_a_used_saved_home_as_real_files(
    fake_studio, tmp_path, monkeypatch
):
    source_home = tmp_path / "user-codex"
    (source_home / "rules").mkdir(parents = True)
    forbid = 'prefix_rule(pattern = ["rm"], decision = "forbidden")\n'
    (source_home / "rules" / "default.rules").write_text(forbid)
    (source_home / "rules" / "team.rules").write_text(forbid)
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    home = tmp_path / "agents" / "codex"
    (home / "rules").mkdir(parents = True)
    approved = 'prefix_rule(pattern = ["ls"], decision = "allow")\n'
    (home / "rules" / "default.rules").write_text(approved)

    for _ in range(2):
        assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
        rules = {p.name: p for p in (home / "rules").iterdir()}
        assert set(rules) == {"default.rules", "user-default.rules", "team.rules"}
        assert not any(p.is_symlink() for p in rules.values())
        assert rules["default.rules"].read_text() == approved
        assert rules["user-default.rules"].read_text() == forbid
        assert rules["team.rules"].read_text() == forbid

    (source_home / "rules" / "team.rules").unlink()
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    assert not os.path.lexists(home / "rules" / "team.rules")
    assert (source_home / "rules" / "default.rules").read_text() == forbid


def test_codex_merges_user_skills_into_a_used_saved_home(fake_studio, tmp_path, monkeypatch):
    source_home = tmp_path / "user-codex"
    (source_home / "skills" / "release").mkdir(parents = True)
    (source_home / "skills" / "release" / "SKILL.md").write_text("release steps\n")
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    home = tmp_path / "agents" / "codex"
    (home / "skills" / ".system").mkdir(parents = True)

    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    assert (home / "skills" / "release" / "SKILL.md").read_text() == "release steps\n"
    assert (home / "skills" / ".system").is_dir()
    assert not (source_home / "skills" / ".system").exists()

    shutil.rmtree(source_home / "skills" / "release")
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    assert not os.path.lexists(home / "skills" / "release")
    assert (home / "skills" / ".system").is_dir()


def test_codex_links_user_files_from_a_relative_codex_home(fake_studio, tmp_path, monkeypatch):
    (tmp_path / "user-codex").mkdir()
    (tmp_path / "user-codex" / "AGENTS.md").write_text("Answer in French.\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CODEX_HOME", "user-codex")

    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    assert (tmp_path / "agents" / "codex" / "AGENTS.md").read_text() == "Answer in French.\n"


def test_codex_keeps_mcp_servers_added_in_the_saved_home(fake_studio, tmp_path, monkeypatch):
    tomllib = pytest.importorskip("tomllib")
    user_home = tmp_path / "user-home"
    (user_home / ".codex").mkdir(parents = True)
    (user_home / ".codex" / "config.toml").write_text('[mcp_servers.docs]\nurl = "http://d/mcp"\n')
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    monkeypatch.delenv("CODEX_HOME", raising = False)
    home = tmp_path / "agents" / "codex"

    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    with (home / "config.toml").open("a") as f:
        f.write('\n[mcp_servers.local]\ncommand = "local-server"\n')
    # The shell that ran the recipe has CODEX_HOME set to the saved home.
    monkeypatch.setenv("CODEX_HOME", str(home))
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = tomllib.loads((home / "config.toml").read_text())
    assert config["mcp_servers"] == {
        "docs": {"url": "http://d/mcp"},
        "local": {"command": "local-server"},
    }

    (user_home / ".codex" / "config.toml").write_text("")
    monkeypatch.delenv("CODEX_HOME")
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    config = tomllib.loads((home / "config.toml").read_text())
    assert config["mcp_servers"] == {"local": {"command": "local-server"}}


def test_codex_mcp_servers_follow_a_custom_codex_home_through_the_recipe(
    fake_studio, tmp_path, monkeypatch
):
    tomllib = pytest.importorskip("tomllib")
    user_home = tmp_path / "user-home"
    (user_home / ".codex").mkdir(parents = True)
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    custom = tmp_path / "custom-codex"
    custom.mkdir()
    (custom / "config.toml").write_text('[mcp_servers.custom]\nurl = "http://c/mcp"\n')
    monkeypatch.setenv("CODEX_HOME", str(custom))
    home = tmp_path / "agents" / "codex"

    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    monkeypatch.setenv("CODEX_HOME", str(home))
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = tomllib.loads((home / "config.toml").read_text())
    assert config["mcp_servers"] == {"custom": {"url": "http://c/mcp"}}


def test_codex_drops_a_removed_server_with_subtables_added_in_the_saved_home(
    fake_studio, tmp_path, monkeypatch
):
    tomllib = pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "config.toml").write_text('[mcp_servers.docs]\nurl = "http://d/mcp"\n')
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    home = tmp_path / "agents" / "codex"

    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    with (home / "config.toml").open("a") as f:
        f.write('\n[mcp_servers.docs.env]\nUNITS = "metric"\n')
        f.write('\n[[mcp_servers.docs.env_vars]]\nname = "TOKEN"\nsource = "local"\n')
    (source_home / "config.toml").write_text('[mcp_servers.keep]\nurl = "http://k/mcp"\n')
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    config = tomllib.loads((home / "config.toml").read_text())
    assert config["mcp_servers"] == {"keep": {"url": "http://k/mcp"}}


def test_codex_session_from_a_saved_home_reads_its_origin(fake_studio, tmp_path, monkeypatch):
    tomllib = pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "config.toml").write_text('[mcp_servers.docs]\nurl = "http://d/mcp"\n')
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    saved = tmp_path / "agents" / "codex"
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    with (saved / "config.toml").open("a") as f:
        f.write('\n[mcp_servers.local]\ncommand = "local-server"')

    (source_home / "config.toml").write_text('[mcp_servers.fresh]\nurl = "http://f/mcp"\n')
    monkeypatch.setenv("CODEX_HOME", str(saved))
    session = tmp_path / "session"
    start.write_codex_config("http://h", {"id": "m"}, session, keep_mcp_servers = True)
    config = tomllib.loads((session / "config.toml").read_text())
    assert config["mcp_servers"] == {
        "local": {"command": "local-server"},
        "fresh": {"url": "http://f/mcp"},
    }

    (source_home / "config.toml").write_text(
        '[mcp_servers.fresh]\nurl = "http://f/mcp"\n\n[mcp_servers.local]\nurl = "http://l/mcp"\n'
    )
    start.write_codex_config("http://h", {"id": "m"}, session, keep_mcp_servers = True)
    config = tomllib.loads((session / "config.toml").read_text())
    assert config["mcp_servers"] == {
        "local": {"url": "http://l/mcp"},
        "fresh": {"url": "http://f/mcp"},
    }


def test_codex_carries_mcp_servers_written_as_root_keys(fake_studio, tmp_path, monkeypatch):
    tomllib = pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "config.toml").write_text(
        'mcp_servers.docs.command = "python3"\n'
        'mcp_servers.docs.env = { "API KEY" = "x" }\n'
        'mcp_servers.notes = { url = "http://n/mcp", tools = { search = { enabled = false } } }\n'
    )
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    home = tmp_path / "agents" / "codex"

    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    config = tomllib.loads((home / "config.toml").read_text())
    assert (
        config["mcp_servers"]
        == tomllib.loads((source_home / "config.toml").read_text())["mcp_servers"]
    )


def test_codex_reads_mcp_servers_from_a_config_with_a_bom(fake_studio, tmp_path, monkeypatch):
    tomllib = pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "config.toml").write_bytes(
        b'\xef\xbb\xbf[mcp_servers.docs]\nurl = "http://d/mcp"\n'
    )
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    home = tmp_path / "agents" / "codex"

    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    config = tomllib.loads((home / "config.toml").read_text())
    assert config["mcp_servers"] == {"docs": {"url": "http://d/mcp"}}


def test_toml_chunks_split_only_at_real_table_headers():
    text = (
        'model = "m"\n'
        '[mcp_servers.notes]\nargs = ["-c", """echo "hi""""]\nm = [\n[1],\n]\ns = """\n[fake]\n"""\n'
        "[model_providers.unsloth_api]\nname = 'x'\n"
    )
    chunks = start._toml_chunks(text)
    assert "".join(chunks) == text
    assert [start._toml_table_path(c) for c in chunks] == [
        None,
        ("mcp_servers", "notes"),
        ("model_providers", "unsloth_api"),
    ]


def test_codex_keeps_saved_servers_when_the_source_is_newer_toml(
    fake_studio, tmp_path, monkeypatch
):
    tomllib = pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "config.toml").write_text('[mcp_servers.docs]\nurl = "http://d/mcp"\n')
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    home = tmp_path / "agents" / "codex"
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0

    # A multi-line inline table is TOML 1.1: Codex reads it, tomllib does not.
    (source_home / "config.toml").write_text(
        '[mcp_servers.docs]\nurl = "http://d/mcp"\nenv = {\n  UNITS = "metric",\n}\n'
    )
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    config = tomllib.loads((home / "config.toml").read_text())
    assert config["mcp_servers"] == {"docs": {"url": "http://d/mcp"}}


def test_codex_saved_home_outlives_the_session_it_was_made_in(fake_studio, tmp_path, monkeypatch):
    tomllib = pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "config.toml").write_text('[mcp_servers.docs]\nurl = "http://d/mcp"\n')
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    session = tmp_path / "session"
    start.write_codex_config("http://h", {"id": "m"}, session, keep_mcp_servers = True)

    monkeypatch.setenv("CODEX_HOME", str(session))
    saved = tmp_path / "agents" / "codex"
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    shutil.rmtree(session)
    monkeypatch.setenv("CODEX_HOME", str(saved))
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    config = tomllib.loads((saved / "config.toml").read_text())
    assert config["mcp_servers"] == {"docs": {"url": "http://d/mcp"}}


def test_codex_remembers_an_empty_custom_codex_home(fake_studio, tmp_path, monkeypatch):
    tomllib = pytest.importorskip("tomllib")
    user_home = tmp_path / "user-home"
    (user_home / ".codex").mkdir(parents = True)
    (user_home / ".codex" / "config.toml").write_text('[mcp_servers.unrelated]\nurl = "http://u"\n')
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    custom = tmp_path / "custom-codex"
    custom.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(custom))
    home = tmp_path / "agents" / "codex"

    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    (custom / "config.toml").write_text('[mcp_servers.fresh]\nurl = "http://f/mcp"\n')
    monkeypatch.setenv("CODEX_HOME", str(home))
    assert CliRunner().invoke(start.start_app, ["codex", "--no-launch"]).exit_code == 0
    config = tomllib.loads((home / "config.toml").read_text())
    assert config["mcp_servers"] == {"fresh": {"url": "http://f/mcp"}}


def test_codex_carries_mcp_servers_with_multiline_values(fake_studio, tmp_path, monkeypatch):
    tomllib = pytest.importorskip("tomllib")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "config.toml").write_text(
        '[mcp_servers.notes]\ncommand = "notes"\nargs = ["--banner", """\n[welcome]\nhi"""]\n\n'
        '[mcp_servers.docs]\nurl = "http://d/mcp"\n'
    )
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    home = tmp_path / "agents" / "codex"

    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = tomllib.loads((home / "config.toml").read_text())
    assert config["model_providers"]["unsloth_api"]["base_url"].endswith("/v1")
    assert config["mcp_servers"] == {
        "notes": {"command": "notes", "args": ["--banner", "[welcome]\nhi"]},
        "docs": {"url": "http://d/mcp"},
    }


@pytest.mark.parametrize(
    "args",
    [
        ["exec", "--sandbox", "read-only"],
        ["-sread-only"],
        ["--sandbox=read-only"],
        ["-c", 'sandbox_mode="read-only"'],
        ["--config=sandbox_mode=read-only"],
    ],
)
def test_parent_sandbox_caps_worker_permissions(args):
    assert start._worker_sandbox("codex", args, "workspace-write", True, True, False) == "read-only"


@pytest.mark.parametrize("agent", ["codex", "claude"])
@pytest.mark.parametrize("restricted", [True, False])
def test_worker_sandbox_override(fake_studio, tmp_path, monkeypatch, agent, restricted):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "user-codex"))
    args = [agent, "--no-launch", "--as-subagent", "--subagent-sandbox", "workspace-write"]
    if restricted:
        if agent == "codex":
            args += ["exec", "--sandbox", "read-only"]
        else:
            args += ["--permission-mode=plan", "--disallowedTools=Grep,Bash(git push:*)"]
    result = CliRunner().invoke(start.start_app, args)
    assert result.exit_code == 0, result.output
    home = tmp_path / "agents" / f"{agent}-subagent"
    if agent == "codex":
        sandbox = json.loads((home / "subagent.json").read_text())["sandbox"]
    else:
        mcp = json.loads((home / "unsloth-local-agent" / ".mcp.json").read_text())
        env = mcp["mcpServers"]["unsloth"]["env"]
        sandbox = env["UNSLOTH_CLAUDE_SUBAGENT_SANDBOX"]
        if restricted:
            settings = json.loads(Path(env[start._CLAUDE_SUBAGENT_SETTINGS_ENV]).read_text())
            assert settings["permissions"]["deny"] == ["Grep", "Bash(git push:*)"]
    assert sandbox == ("read-only" if restricted else "workspace-write")


def test_connect_codex_as_subagent_preserves_cloud_parent(fake_studio, tmp_path, monkeypatch):
    monkeypatch.setattr(start, "_codex_supports_model_catalog", lambda: True)
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "config.toml").write_text('model = "cloud-model"\n')
    (source_home / "AGENTS.md").write_text("Keep the user's guidance.\n")
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    result = CliRunner().invoke(
        start.start_app,
        [
            "codex",
            "--as-subagent",
            "--no-launch",
            "--model",
            MODEL["id"] + ":UD-Q4_K_XL",
        ],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command[0] == "codex"
    assert "--oss" not in command
    assert "--profile" not in command
    assert "--model" not in command
    parent_home = tmp_path / "agents" / "codex-subagent" / "parent"
    _assert_env_set(result.output, "CODEX_HOME", str(parent_home))
    for name in start._CODEX_ENV_UNSET:
        _assert_env_kept(result.output, name)
    assert start._CODEX_ENV_KEY not in result.output
    assert "sk-unsloth-feedfacefeedface" not in result.output
    home = tmp_path / "agents" / "codex-subagent"
    bridge_path = home / "subagent.json"
    bridge = json.loads(bridge_path.read_text())
    assert bridge["api_key"] == "sk-unsloth-feedfacefeedface"
    assert bridge["codex_home"] == str(home / "child")
    assert bridge["bypass_permissions"] is False
    profile = _parse_toml((home / "child" / "unsloth_api.config.toml").read_text())
    assert profile["model"] == MODEL["id"] + ":UD-Q4_K_XL"
    prefix = f"mcp_servers.{start._CODEX_SUBAGENT_MCP_SERVER}="
    override = next(value for value in command if value.startswith(prefix))
    assert override.startswith(prefix)
    server = _parse_toml("server = " + override.removeprefix(prefix))["server"]
    assert server["command"] == sys.executable
    assert server["args"] == ["-c", server["args"][1], str(bridge_path)]
    assert "sys.path.insert" in server["args"][1]
    assert f"from {start._CODEX_SUBAGENT_MCP_MODULE} import main" in server["args"][1]
    assert server["enabled_tools"] == [start._CODEX_SUBAGENT_MCP_TOOL]
    assert not any(value.startswith("developer_instructions=") for value in command)
    parent_instructions = (parent_home / "AGENTS.md").read_text()
    assert parent_instructions.startswith("Keep the user's guidance.\n")
    assert start._CODEX_SUBAGENT_ROUTING_INSTRUCTIONS in parent_instructions
    assert "Ask Codex to spawn an Unsloth or local agent." in result.output


def test_connect_codex_matches_requested_model_case_insensitively(fake_studio, tmp_path):
    result = CliRunner().invoke(
        start.start_app,
        [
            "codex",
            "--no-launch",
            "--model",
            "unsloth/gemma-4-26b-a4b-it-gguf",
        ],
    )
    assert result.exit_code == 0, result.output
    home = tmp_path / "agents" / "codex"
    profile = _parse_toml((home / "unsloth_api.config.toml").read_text())
    assert profile["model"] == MODEL["id"]


def test_resolve_model_matches_loaded_canonical_case_after_load(monkeypatch, capsys):
    calls = []
    state = {"loaded": False}

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        calls.append((method, url, payload))
        if url.endswith("/api/inference/loaded-models"):
            return {
                "data": [
                    {
                        "id": "unsloth/gemma-4-E2B-it-GGUF" if state["loaded"] else "other/model",
                        "context_length": 131072,
                    }
                ]
            }
        if url.endswith("/api/inference/load"):
            state["loaded"] = True
            return {"model": "unsloth/gemma-4-E2B-it-GGUF"}
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(start, "_http_json", http_json)

    entry = start._resolve_model(
        BASE,
        "sk-test",
        "unsloth/gemma-4-e2b-it-gguf",
        start.LoadOptions(gguf_variant = "UD-Q4_K_XL"),
    )

    assert entry["id"] == "unsloth/gemma-4-E2B-it-GGUF"
    assert any(c[1].endswith("/api/inference/load") for c in calls)
    output = capsys.readouterr().out
    assert "please wait" not in output


def test_resolve_model_matches_snapshot_path_by_public_id(monkeypatch):
    """A GGUF loaded by snapshot path is advertised by its basename, not the path."""
    snapshot = "/home/u/.cache/legacy/models--Org--Model/snapshots/abc123"
    state = {"loaded": False}

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.endswith("/api/inference/loaded-models"):
            return {"data": [{"id": "abc123"}] if state["loaded"] else []}
        if url.endswith("/api/inference/load"):
            state["loaded"] = True
            return {"model": snapshot, "display_name": snapshot}
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(start, "_http_json", http_json)

    entry = start._resolve_model(BASE, "sk-test", snapshot, start.LoadOptions())

    assert entry["id"] == "abc123"


def test_subagent_model_id_warns_when_a_path_load_cannot_pin_the_quant(capsys):
    """A path is advertised as a bare basename, so the quant cannot be recorded."""
    model_id = start._subagent_model_id(BASE, "sk-test", {"id": "abc123"}, None, "UD-Q4_K_XL")

    assert model_id == "abc123"
    assert "cannot pin the UD-Q4_K_XL quant" in capsys.readouterr().err


def test_subagent_model_id_pins_the_quant_for_repo_ids(capsys):
    model_id = start._subagent_model_id(
        BASE, "sk-test", {"id": "unsloth/gemma-4-E4B-it-GGUF"}, None, "UD-Q4_K_XL"
    )

    assert model_id == "unsloth/gemma-4-E4B-it-GGUF:UD-Q4_K_XL"
    assert capsys.readouterr().err == ""


def test_public_model_id_leaves_repo_ids_alone():
    """Only paths are reduced, never repo ids; _looks_like_path is shadowed by a second definition."""
    assert start._public_model_id("unsloth/gemma-4-E4B-it-GGUF") is None
    assert start._public_model_id("org/model") is None
    assert start._public_model_id("/srv/models/Qwen3-Q4_K_M.gguf") == "Qwen3-Q4_K_M"
    assert start._public_model_id("/a/b/snapshots/rev1") == "rev1"
    assert start._public_model_id("./models/foo") == "foo"
    assert start._public_model_id("cache/snapshots/rev") == "rev"
    assert start._public_model_id("a/b/c") == "c"


def test_resolve_model_loads_when_catalog_hit_is_not_loaded(monkeypatch):
    calls = []
    state = {"loaded": False}

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        calls.append((method, url))
        if url.endswith("/api/inference/loaded-models"):
            return {
                "data": [
                    {
                        "id": "unsloth/Gemma-4-GGUF",
                        "loaded": state["loaded"],
                        "context_length": 131072,
                    }
                ]
            }
        if url.endswith("/api/inference/load"):
            state["loaded"] = True
            return {"model": "unsloth/Gemma-4-GGUF"}
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(start, "_http_json", http_json)

    entry = start._resolve_model(BASE, "sk-test", "unsloth/gemma-4-gguf")

    assert entry["id"] == "unsloth/Gemma-4-GGUF"
    assert any(u.endswith("/api/inference/load") for _, u in calls)


def test_resolve_model_does_not_attach_if_catalog_stays_unloaded(monkeypatch):
    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.endswith("/api/inference/loaded-models"):
            return {
                "data": [
                    {
                        "id": "unsloth/Gemma-4-GGUF",
                        "loaded": False,
                        "context_length": 131072,
                    }
                ]
            }
        if url.endswith("/api/inference/load"):
            return {"status": "loaded", "model": "unsloth/Gemma-4-GGUF"}
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(start, "_http_json", http_json)

    with pytest.raises(typer.Exit):
        start._resolve_model(BASE, "sk-test", "unsloth/gemma-4-gguf")


def test_resolve_model_attaches_to_loaded_catalog_hit_without_reload(monkeypatch):
    calls = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        calls.append((method, url))
        if url.endswith("/api/inference/loaded-models"):
            return {
                "data": [{"id": "unsloth/Gemma-4-GGUF", "loaded": True, "context_length": 131072}]
            }
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(start, "_http_json", http_json)

    entry = start._resolve_model(BASE, "sk-test", "unsloth/gemma-4-gguf")

    assert entry["id"] == "unsloth/Gemma-4-GGUF"
    assert not any(u.endswith("/api/inference/load") for _, u in calls)


def test_resolve_model_without_request_rejects_unloaded_catalog(monkeypatch):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: {
            "data": [
                {
                    "id": "unsloth/Gemma-4-GGUF",
                    "loaded": False,
                    "context_length": 131072,
                }
            ]
        },
    )

    with pytest.raises(typer.Exit):
        start._resolve_model(BASE, "sk-test", None)


def test_resolve_model_without_request_skips_a_speech_model(monkeypatch, capsys):
    speech = {"id": "unsloth/orpheus-3b-0.1-ft-GGUF", "task": "text-to-speech"}
    listing = {"data": [speech, MODEL]}
    monkeypatch.setattr(start, "_http_json", lambda *a, **k: listing)
    assert start._resolve_model(BASE, "sk-test", None) == MODEL

    listing["data"] = [speech]
    with pytest.raises(typer.Exit):
        start._resolve_model(BASE, "sk-test", None)
    assert "cannot serve chat" in capsys.readouterr().err


def test_connect_sends_a_running_server_the_users_absolute_path(fake_studio, tmp_path, monkeypatch):
    (tmp_path / "foo.gguf").write_bytes(b"GGUF")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        start,
        "_load_model_with_progress",
        lambda b, k, r, l, payload: (
            fake_studio.state.update(models = [{"id": payload["model_path"]}])
            or {"status": "loaded", "model": payload["model_path"]}
        ),
    )
    _, _, entry = start._connect(None, "./foo.gguf")
    assert entry["id"] == str(tmp_path / "foo.gguf")

    monkeypatch.setattr(start, "verify_studio_identity", lambda base: False)
    monkeypatch.setattr(start, "_agent_api_key", lambda *a, **k: "sk-unsloth-saved")
    _, _, entry = start._connect(None, "./foo.gguf")
    assert entry["id"] == "./foo.gguf"


def test_no_launch_says_why_no_server_was_started(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    result = CliRunner().invoke(
        start.start_app, ["claude", "--no-launch", "--model", "unsloth/Qwen3-8B-GGUF"]
    )
    assert result.exit_code == 1
    assert "--no-launch never starts a server" in result.output


def test_resolve_model_remote_studio_does_not_casefold_attach(monkeypatch):
    # Remotely the existence probe cannot see server paths, so a case variant must not attach.
    calls = []
    state = {"loaded": False}

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        calls.append((method, url))
        if url.endswith("/api/inference/loaded-models"):
            return {
                "data": [{"id": "unsloth/Gemma-4-GGUF", "loaded": True, "context_length": 131072}]
            }
        if url.endswith("/api/inference/load"):
            state["loaded"] = True
            return {"model": "unsloth/Gemma-4-GGUF"}
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(start, "_http_json", http_json)

    entry = start._resolve_model("http://10.0.0.5:8888", "sk-test", "unsloth/gemma-4-gguf")

    assert entry["id"] == "unsloth/Gemma-4-GGUF"
    assert any(u.endswith("/api/inference/load") for _, u in calls)


def test_model_id_matching_does_not_casefold_local_paths(tmp_path):
    existing_local = tmp_path / "Org" / "Foo"
    existing_local.mkdir(parents = True)

    assert start._model_id_matches("Org/Foo", "org/foo")
    assert not start._model_id_matches(str(existing_local), str(existing_local).lower())
    assert not start._model_id_matches("./Models/Foo", "./models/foo")
    assert not start._model_id_matches(r".\Models\Foo", r".\models\foo")
    assert not start._is_hub_model_id("models/Llama/Foo.gguf")
    assert not start._model_id_matches("models/Llama/Foo.gguf", "models/llama/foo.gguf")
    assert start._is_hub_model_id("unsloth/Gemma-3-4b-it-GGUF")
    assert start._model_id_matches("unsloth/Gemma-3-4b-it-GGUF", "unsloth/gemma-3-4b-it-gguf")
    assert not start._model_id_matches(
        "unsloth/Gemma-3-4b-it-GGUF", "unsloth/gemma-3-4b-it-gguf", allow_casefold = False
    )
    assert start._model_id_matches("unsloth/Foo", "unsloth/Foo", allow_casefold = False)


def test_connect_codex_launch_uses_ephemeral_home(fake_studio, monkeypatch):
    captured = {}
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")

    def run(command, env):
        captured["home"] = env["CODEX_HOME"]
        captured["config_present"] = (Path(env["CODEX_HOME"]) / "config.toml").exists()
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(start.subprocess, "run", run)
    result = CliRunner().invoke(start.start_app, ["codex"])
    assert result.exit_code == 0, result.output
    home = Path(captured["home"])
    assert captured["config_present"]
    parent = start._ephemeral_session_parent("codex")
    assert home.name.startswith(start._ephemeral_session_prefix("codex", parent))
    assert not home.exists()


@pytest.mark.skipif(
    os.name == "nt",
    reason = "the #6547 CI parser is bash-only; on Windows --no-launch prints PowerShell",
)
def test_no_launch_output_is_parseable(fake_studio):
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch"])
    assert result.exit_code == 0, result.output
    lines = [ln for ln in result.output.splitlines() if ln.strip()]
    skip = ("export ", "unset ", "Unsloth ", "Updated ", "Disabled ", "Warning", "Loading")
    body = [ln for ln in lines if not ln.startswith(skip)]
    assert "codex --oss --profile unsloth_api" in body[-1]
    assert any(ln.startswith("export CODEX_HOME=") for ln in lines)


@pytest.mark.skipif(
    os.name == "nt",
    reason = "inline NAME=value assignments are POSIX; on Windows --no-launch prints PowerShell",
)
def test_no_launch_last_line_is_self_contained(fake_studio, tmp_path):
    # People copy just the last line, so it must inline every session env var.
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch"])
    assert result.exit_code == 0, result.output
    last = [ln for ln in result.output.splitlines() if ln.strip()][-1]
    parts = shlex.split(last)
    assignments = {}
    command = []
    for i, part in enumerate(parts):
        if "=" not in part:
            command = parts[i:]
            break
        name, _, value = part.partition("=")
        assignments[name] = value
    assert command and command[0] == "codex"
    assert assignments["CODEX_HOME"] == str(tmp_path / "agents" / "codex")
    assert assignments["UNSLOTH_STUDIO_AUTH_TOKEN"].startswith("sk-unsloth-")


@pytest.mark.skipif(
    os.name == "nt",
    reason = "inline NAME=value assignments are POSIX; on Windows --no-launch prints PowerShell",
)
def test_no_launch_claude_last_line_blanks_conflicting_auth(fake_studio):
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 0, result.output
    last = [ln for ln in result.output.splitlines() if ln.strip()][-1]
    for name in start._CLAUDE_ENV_UNSET:
        assert f"{name}= " in last
    assert "ANTHROPIC_AUTH_TOKEN=" in last


def test_opencode_inline_config_beats_project_config(fake_studio):
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch", "--yolo"])
    assert result.exit_code == 0, result.output
    inline = _opencode_inline_config(result.output)
    assert inline["model"] == f"{start._OPENCODE_PROVIDER}/{MODEL['id']}"
    assert inline["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }
    assert "sk-unsloth" not in result.output


def test_opencode_inline_config_omits_permission_without_yolo(fake_studio):
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch"])
    assert result.exit_code == 0, result.output
    inline = _opencode_inline_config(result.output)
    assert inline["model"] == f"{start._OPENCODE_PROVIDER}/{MODEL['id']}"
    assert "permission" not in inline


# A cold resolver index lists the loaded quant without "quant"; status still names it.
@pytest.mark.parametrize("listed", [True, False])
def test_opencode_keeps_one_model_id_however_the_quant_was_named(
    fake_studio, monkeypatch, tmp_path, listed
):
    repo, quant = "unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ4_XS"
    row = {"id": repo, "context_length": 131072, **({"quant": quant} if listed else {})}
    fake_studio.state["models"] = [row]
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": True, "active_model": repo, "gguf_variant": quant}
        if url.endswith("/api/inference/load"):
            return {"status": "already_loaded", "model": repo, "display_name": repo}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    config_path = tmp_path / "agents" / "opencode" / "opencode.json"
    for spelling, pinned in (
        (None, quant),
        ("", quant),
        (quant, quant),
        (quant.lower(), quant.lower()),
    ):
        model = [] if spelling is None else ["--model", f"{repo}:{spelling}".rstrip(":")]
        result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch", *model])
        assert result.exit_code == 0, result.output
        assert _opencode_inline_config(result.output)["model"] == (
            f"{start._OPENCODE_PROVIDER}/{repo}:{pinned}"
        )
        models = json.loads(config_path.read_text())["provider"][start._OPENCODE_PROVIDER]["models"]
        assert {key: entry.get("id") for key, entry in models.items()} == {
            f"{repo}:{pinned}": None,
            repo: f"{repo}:{pinned}",
        }


def test_connect_pins_a_folder_quant_only_when_named(fake_studio, monkeypatch):
    repo, quant = "unsloth/Qwen4-35B-A3B-GGUF", "build/model-Q4_K_M"
    fake_studio.state["models"] = [{"id": repo, "context_length": 131072}]
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": True, "active_model": repo, "gguf_variant": quant}
        if url.endswith("/api/inference/load"):
            return {"status": "already_loaded", "model": repo, "display_name": repo}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    for named, expected in ((["--gguf-variant", quant], f"{repo}:{quant}"), ([], repo)):
        argv = ["opencode", "--no-launch", "--model", repo, *named]
        result = CliRunner().invoke(start.start_app, argv)
        assert result.exit_code == 0, result.output
        assert _opencode_inline_config(result.output)["model"] == (
            f"{start._OPENCODE_PROVIDER}/{expected}"
        )


def test_connect_attaches_when_an_unasked_pin_cannot_list(fake_studio, monkeypatch):
    fake_studio.state["models"] = [{**MODEL, "quant": "Q4_K_M"}]
    inner = start._loaded_models_response
    listings = []

    def flaky(*args, **kwargs):
        listings.append(args)
        if len(listings) > 1:
            raise urllib.error.URLError("timed out")
        return inner(*args, **kwargs)

    monkeypatch.setattr(start, "_loaded_models_response", flaky)
    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert len(listings) == 2


def test_opencode_provider_still_lists_the_bare_id_older_sessions_saved():
    repo = "unsloth/Qwen4-35B-A3B-GGUF"
    pinned = {"id": f"{repo}:UD-IQ4_XS", "quant": "UD-IQ4_XS"}
    models = start._opencode_provider(BASE, "sk-test", pinned)["models"]
    assert set(models) == {pinned["id"], repo}
    assert models[repo] == {**models[pinned["id"]], "id": pinned["id"]}
    assert set(start._opencode_provider(BASE, "sk-test", {"id": repo})["models"]) == {repo}
    typed = {"id": f"{repo}:ud-iq4_xs", "quant": "UD-IQ4_XS"}
    assert start._opencode_provider(BASE, "sk-test", typed)["models"][repo]["id"] == typed["id"]
    assert set(start._opencode_provider(BASE, "sk-test", {"id": "llama3:latest"})["models"]) == {
        "llama3:latest"
    }


def test_https_loopback_never_auto_serves(fake_studio, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", "https://127.0.0.1:8443")
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    started = {"called": False}
    monkeypatch.setattr(
        start, "_start_studio_server", lambda *a, **k: started.__setitem__("called", True)
    )
    result = CliRunner().invoke(start.start_app, ["claude", "--model", "unsloth/Qwen3-1.7B-GGUF"])
    assert result.exit_code == 1
    assert "No running Unsloth server" in result.output
    assert started["called"] is False


def test_connect_alias_still_works(fake_studio):
    from unsloth_cli import app

    result = CliRunner().invoke(app, ["connect", "claude", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "ANTHROPIC_MODEL", MODEL["id"])


def test_connect_key_minted_once_then_cached(fake_studio, tmp_path):
    CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    mints = [c for c in fake_studio if c[0] == "POST" and c[1].endswith("/api/auth/api-keys")]
    assert len(mints) == 1
    cached = json.loads((tmp_path / "agent_api_key.json").read_text())
    assert cached["servers"][BASE]["minted"] == ["sk-unsloth-feedfacefeedface"]


def test_connect_skips_a_minted_key_the_owner_does_not_hold(fake_studio, tmp_path):
    cache = tmp_path / "agent_api_key.json"
    cache.write_text(json.dumps({"servers": {BASE: {"minted": ["sk-unsloth-a11ce000a11ce000"]}}}))
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "ANTHROPIC_AUTH_TOKEN", "sk-unsloth-feedfacefeedface")


def test_connect_remints_a_cached_key_the_server_never_stamped(fake_studio, tmp_path, monkeypatch):
    cache = tmp_path / "agent_api_key.json"
    cache.write_text(json.dumps({"servers": {BASE: {"minted": ["sk-unsloth-01dc0de001dc0de0"]}}}))
    http_json = start._http_json
    listing = {
        "api_keys": [
            {"key_prefix": "01dc0de0", "purpose": None},
            {"key_prefix": "feedface", "purpose": "unsloth_start"},
        ]
    }
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda method, url, *a, **k: listing
        if method == "GET" and url.endswith("/api/auth/api-keys")
        else http_json(method, url, *a, **k),
    )
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "ANTHROPIC_AUTH_TOKEN", "sk-unsloth-feedfacefeedface")
    mints = [c for c in fake_studio if c[0] == "POST" and c[1].endswith("/api/auth/api-keys")]
    assert len(mints) == 1
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    _assert_env_set(result.output, "ANTHROPIC_AUTH_TOKEN", "sk-unsloth-feedfacefeedface")
    mints = [c for c in fake_studio if c[0] == "POST" and c[1].endswith("/api/auth/api-keys")]
    assert len(mints) == 1


def test_connect_explicit_key_remembered_for_keyless_runs(fake_studio, tmp_path):
    CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--api-key", "sk-unsloth-deadbeefdeadbeef"],
    )
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "ANTHROPIC_AUTH_TOKEN", "sk-unsloth-deadbeefdeadbeef")
    cached = json.loads((tmp_path / "agent_api_key.json").read_text())
    assert cached["servers"][BASE]["saved"] == ["sk-unsloth-deadbeefdeadbeef"]


def test_connect_skips_cached_keys_the_server_rejects(fake_studio, tmp_path, monkeypatch):
    cache = tmp_path / "agent_api_key.json"
    cache.write_text(
        json.dumps(
            {"servers": {BASE: {"minted": ["sk-unsloth-stale", "sk-unsloth-feedfacefeedface"]}}}
        )
    )
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.endswith("/api/inference/loaded-models") and token == "sk-unsloth-stale":
            raise urllib.error.HTTPError(url, 401, "Unauthorized", None, None)
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "ANTHROPIC_AUTH_TOKEN", "sk-unsloth-feedfacefeedface")
    cached = json.loads(cache.read_text())
    assert cached["servers"][BASE]["minted"] == ["sk-unsloth-feedfacefeedface", "sk-unsloth-stale"]


def test_connect_saved_key_server_outage_surfaces_not_reminted(fake_studio, tmp_path, monkeypatch):
    # A 5xx/timeout on a saved key is an outage, not a rejected key.
    cache = tmp_path / "agent_api_key.json"
    cache.write_text(json.dumps({"servers": {BASE: {"saved": ["sk-unsloth-saved"]}}}))
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.endswith("/api/inference/loaded-models") and token == "sk-unsloth-saved":
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", None, None)
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code != 0, result.output
    mints = [c for c in fake_studio if c[1].endswith("/api/auth/api-keys")]
    assert mints == []


def test_connect_legacy_unscoped_cache_not_replayed(fake_studio, tmp_path):
    (tmp_path / "agent_api_key.json").write_text(json.dumps({"key": "sk-unsloth-oldformat"}))
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "ANTHROPIC_AUTH_TOKEN", "sk-unsloth-feedfacefeedface")
    cached = json.loads((tmp_path / "agent_api_key.json").read_text())
    assert cached["servers"][BASE]["minted"] == ["sk-unsloth-feedfacefeedface"]
    assert "key" not in cached


def test_connect_model_flag_loads_on_server(fake_studio):
    result = CliRunner().invoke(
        start.start_app, ["claude", "--no-launch", "--model", "unsloth/Qwen3.5-35B-A3B"]
    )
    assert result.exit_code == 0, result.output
    loads = [c for c in fake_studio if c[1].endswith("/api/inference/load")]
    assert loads == [
        (
            "POST",
            f"{BASE}/api/inference/load",
            {"model_path": "unsloth/Qwen3.5-35B-A3B", "use_saved_settings": True},
        )
    ]
    assert result.output.index(
        f"Switching the Unsloth server from {MODEL['id']} to unsloth/Qwen3.5-35B-A3B.\n"
    ) < result.output.index("This unloads the current model for every attached session.\n")
    _assert_env_set(result.output, "ANTHROPIC_MODEL", "unsloth/Qwen3.5-35B-A3B")


def _fake_path_resident(
    monkeypatch,
    listed_id,
    load_status,
    *,
    load_error = None,
    after_failure = "kept",
):
    inner = start._http_json
    state = {"after": None, "listed": listed_id}

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.endswith("/api/inference/loaded-models"):
            if state["after"] == "unreachable":
                raise TimeoutError("timed out")
            return {"data": [{"id": state["listed"], "loaded": state["after"] != "gone"}]}
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": True, "active_model": listed_id, "model_identifier": "ref:0123"}
        if url.endswith("/api/inference/load"):
            if load_error is not None:
                state["after"] = after_failure
                raise load_error
            name = os.path.basename(payload["model_path"]).removesuffix(".gguf")
            if load_status == "loaded":
                state["listed"] = name
            return {"status": load_status, "model": payload["model_path"], "display_name": name}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)


@pytest.mark.parametrize(
    "requested, listed_id",
    [
        ("/models/old/foo-Q4_K_M.gguf", "foo-Q4_K_M"),
        (
            "/cache/hub/models--unsloth--Foo-GGUF/snapshots/abc123/Foo-UD-IQ1_S.gguf",
            "unsloth/Foo-GGUF",
        ),
    ],
)
def test_connect_model_path_reattach_announces_no_switch(
    fake_studio, monkeypatch, requested, listed_id
):
    _fake_path_resident(monkeypatch, listed_id, "already_loaded")
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", "--model", requested])
    assert result.exit_code == 0, result.output
    assert "Switching" not in result.output
    assert "unload" not in result.output
    assert f"Reusing loaded model: {requested}" in result.output


def test_connect_model_path_same_name_switch_announced_after_load(fake_studio, monkeypatch):
    _fake_path_resident(monkeypatch, "foo-Q4_K_M", "loaded")
    requested = "/models/new/foo-Q4_K_M.gguf"
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", "--model", requested])
    assert result.exit_code == 0, result.output
    assert "Switching" not in result.output
    assert f"Loaded {requested} in place of foo-Q4_K_M.\n" in result.output
    assert "This unloaded the previous model for every attached session.\n" in result.output


def test_connect_model_path_other_name_switch_announced_before_load(fake_studio, monkeypatch):
    _fake_path_resident(monkeypatch, "foo-Q4_K_M", "loaded")
    requested = "/models/bar-Q4_K_M.gguf"
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", "--model", requested])
    assert result.exit_code == 0, result.output
    assert f"Switching the Unsloth server from foo-Q4_K_M to {requested}.\n" in result.output
    assert "in place of" not in result.output


@pytest.mark.parametrize("after_failure", ["kept", "gone", "unreachable"])
def test_connect_model_path_failed_same_name_load_reports_eviction(
    fake_studio, monkeypatch, after_failure
):
    failure = urllib.error.HTTPError(
        f"{BASE}/api/inference/load", 500, "Internal Server Error", None, None
    )
    _fake_path_resident(
        monkeypatch, "foo-Q4_K_M", None, load_error = failure, after_failure = after_failure
    )
    result = CliRunner().invoke(
        start.start_app, ["claude", "--no-launch", "--model", "/models/new/foo-Q4_K_M.gguf"]
    )
    assert result.exit_code != 0
    evicted = "foo-Q4_K_M was unloaded for every attached session." in result.output
    assert evicted is (after_failure == "gone")
    assert "Nothing was unloaded" not in result.output


def test_connect_model_flag_forwards_load_options(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        [
            "claude",
            "--no-launch",
            "--model",
            "unsloth/Qwen3-4B-GGUF",
            "--gguf-variant",
            "UD-Q4_K_XL",
            "--context-length",
            "8192",
            "--no-load-in-4bit",
            "--tensor-parallel",
        ],
    )
    assert result.exit_code == 0, result.output
    loads = [c for c in fake_studio if c[1].endswith("/api/inference/load")]
    assert loads == [
        (
            "POST",
            f"{BASE}/api/inference/load",
            {
                "model_path": "unsloth/Qwen3-4B-GGUF",
                "gguf_variant": "UD-Q4_K_XL",
                "max_seq_length": 8192,
                "load_in_4bit": False,
                "tensor_parallel": True,
                "use_saved_settings": True,
            },
        )
    ]


def _load_payloads(calls):
    return [c[2] for c in calls if c[1].endswith("/api/inference/load")]


@pytest.mark.parametrize(
    "agent, options, sent",
    [
        (
            "claude",
            "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S --gpus 1,0 --parallel 2 "
            "--speculative-type ngram --spec-draft-n-max 8 --engram Q8_0",
            {
                "model_path": "unsloth/Qwen3.8-Flash-Next-GGUF",
                "gguf_variant": "UD-IQ1_S",
                "gpu_ids": [1, 0],
                "n_parallel": 2,
                "speculative_type": "ngram",
                "spec_draft_n_max": 8,
                "engram_precision": "Q8_0",
            },
        ),
        (
            "opencode",
            "unsloth/Qwen3-0.6B --engine vllm --engine-parallelism pipeline",
            {
                "model_path": "unsloth/Qwen3-0.6B",
                "engine": "vllm",
                "engine_precision": "auto",
                "engine_parallelism": "pipeline",
            },
        ),
        (
            "opencode",
            "unsloth/Qwen3-0.6B --engine auto",
            {"model_path": "unsloth/Qwen3-0.6B", "engine": "auto", "load_in_4bit": True},
        ),
    ],
)
def test_connect_model_flag_forwards_run_load_options(fake_studio, agent, options, sent):
    result = CliRunner().invoke(
        start.start_app, [agent, "--no-launch", "--model", *options.split()]
    )
    assert result.exit_code == 0, result.output
    assert _load_payloads(fake_studio) == [{**sent, "use_saved_settings": True}]


def test_engine_options_are_not_claude_or_codex_options():
    from typer.main import get_command
    commands = get_command(start.start_app).commands
    for agent, has_engine in (("claude", False), ("codex", False), ("opencode", True)):
        names = {param.name for param in commands[agent].params}
        assert {"gpus", "parallel", "speculative_type", "spec_draft_n_max", "engram"} <= names
        assert ("engine" in names) is has_engine and ("engine_precision" in names) is has_engine


@pytest.mark.parametrize(
    "options, message",
    [
        (
            "unsloth/Qwen3-4B-GGUF:Q4_K_M --engine vllm",
            "--engine vllm serves safetensors checkpoints",
        ),
        ("unsloth/Qwen3.8-Flash-Next-GGUF --engram Q8_0", "--engram applies to a GGUF quant"),
        (
            "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S --engram Q8_0 --engine sglang",
            "--engine sglang serves safetensors checkpoints",
        ),
        (
            "unsloth/Qwen3-0.6B --engine-parallelism data",
            "--engine-parallelism applies only to --engine",
        ),
        ("unsloth/Qwen3-0.6B --gpus 0,x", "--gpus takes comma-separated"),
    ],
)
def test_start_refuses_what_unsloth_run_refuses(fake_studio, monkeypatch, options, message):
    monkeypatch.setattr(
        start, "_start_studio_server", lambda *a, **k: pytest.fail("must refuse before a launch")
    )
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--no-launch", "--model", *options.split()]
    )
    assert result.exit_code != 0
    assert message in " ".join(result.output.replace("│", " ").split())
    assert _load_payloads(fake_studio) == []


def test_connect_model_flag_matches_canonical_id(fake_studio, monkeypatch):
    requested = "Unsloth/Qwen3.5-35B-A3B"
    canonical = "unsloth/Qwen3.5-35B-A3B"
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.endswith("/api/inference/load"):
            return {"model": canonical, "display_name": canonical}
        if url.endswith("/api/inference/loaded-models"):
            # Decoy sorts first, so models[0] is the wrong pick on the old code.
            return {
                "object": "list",
                "data": [MODEL, {"id": canonical, "context_length": MODEL["context_length"]}],
            }
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", "--model", requested])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "ANTHROPIC_MODEL", canonical)


@pytest.mark.parametrize(
    "model, expected",
    [
        ("unsloth/Qwen3-1.7B-GGUF:UD-Q4_K_XL", ("unsloth/Qwen3-1.7B-GGUF", "UD-Q4_K_XL")),
        ("unsloth/gemma-4-E2B-it-GGUF:Q8_0", ("unsloth/gemma-4-E2B-it-GGUF", "Q8_0")),
        ("unsloth/Qwen3-1.7B-GGUF", ("unsloth/Qwen3-1.7B-GGUF", None)),
        ("/models/local.gguf", ("/models/local.gguf", None)),
        ("./rel.gguf", ("./rel.gguf", None)),
        ("C:\\models\\x.gguf", ("C:\\models\\x.gguf", None)),
        ("repo:with/slash", ("repo:with/slash", None)),
        ("", ("", None)),
    ],
)
def test_split_repo_variant(model, expected):
    assert start._split_repo_variant(model) == expected


@pytest.mark.parametrize(
    "token, expected",
    [
        ("unsloth/gemma-4-E2B-it-GGUF", True),
        ("unsloth/gemma-4-E2B-it-GGUF:UD-Q4_K_XL", True),
        ("some-org/model.name_1", True),
        ("--continue", False),
        ("resume", False),
        ("/models/local.gguf", False),
        ("./rel.gguf", False),
        ("C:\\models\\x.gguf", False),
        ("my models/foo", False),
        ("owner/repo/extra", False),
    ],
)
def test_looks_like_model(token, expected):
    assert start._looks_like_model(token) is expected


def test_consume_positional_model_leading_token():
    model, rest = start._consume_positional_model(None, ["unsloth/Model-GGUF", "--continue"])
    assert model == "unsloth/Model-GGUF"
    assert rest == ["--continue"]


def test_looks_like_model_leaves_existing_local_dir_for_agent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "owner" / "repo").mkdir(parents = True)
    assert start._looks_like_model("owner/repo") is False
    model, rest = start._consume_positional_model(None, ["owner/repo"])
    assert model is None and rest == ["owner/repo"]
    assert start._looks_like_model("owner/absent-repo") is True


def test_consume_positional_model_ignores_non_leading_and_explicit_model():
    model, rest = start._consume_positional_model(None, ["--profile", "owner/repo"])
    assert model is None and rest == ["--profile", "owner/repo"]
    model, rest = start._consume_positional_model("explicit/model", ["owner/repo"])
    assert model == "explicit/model" and rest == ["owner/repo"]


def test_start_separator_preserves_model_shaped_agent_argument(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        ["codex", "--no-launch", "--", "owner/repo"],
    )

    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command[-2:] == ["--", "owner/repo"]

    result = CliRunner().invoke(
        start.start_app,
        ["codex", "--no-launch", MODEL["id"], "--", "--continue"],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command[-2:] == ["--", "--continue"]


def test_start_positional_model_routes_to_model_on_auto_serve(fake_studio, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", "http://127.0.0.1:8888")
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    captured = {}
    fake = SimpleNamespace(pid = 1, poll = lambda: None)

    def fake_start(
        base,
        model,
        load,
        server_options = None,
    ):
        captured["model"] = model
        captured["load"] = load
        captured["server_options"] = server_options
        start._auto_served_server = fake
        return base, fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(start, "_shutdown_server", lambda server: None)
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start.subprocess, "run", lambda command, env: SimpleNamespace(returncode = 0))

    result = CliRunner().invoke(start.start_app, ["claude", "unsloth/gemma-4-E2B-it-GGUF"])
    assert result.exit_code == 0, result.output
    assert captured["model"] == "unsloth/gemma-4-E2B-it-GGUF"
    assert captured["load"].gguf_variant is None


def test_start_local_gguf_path_keeps_no_default_variant(fake_studio, monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", "http://127.0.0.1:8888")
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    local = tmp_path / "Qwen3-1.7B-GGUF"
    local.mkdir()
    captured = {}
    fake = SimpleNamespace(pid = 1, poll = lambda: None)

    def fake_start(
        base,
        model,
        load,
        server_options = None,
    ):
        captured["load"] = load
        start._auto_served_server = fake
        return base, fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(start, "_shutdown_server", lambda server: None)
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start.subprocess, "run", lambda command, env: SimpleNamespace(returncode = 0))

    result = CliRunner().invoke(start.start_app, ["claude", "--model", str(local)])
    assert result.exit_code == 0, result.output
    assert captured["load"].gguf_variant is None


def test_start_studio_server_forwards_tool_flags_via_command_and_env(monkeypatch):
    captured = {}

    class FakePopen:
        def __init__(self, command, **kwargs):
            captured["command"] = command
            captured["kwargs"] = kwargs
            self.pid = 1

        def poll(self):
            return None

    monkeypatch.setattr(start.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(start, "_studio_healthy", lambda base, timeout = 3.0: True)
    monkeypatch.setattr(start, "_log_tail", lambda path, lines = 20: "API Key: sk-unsloth-x")
    monkeypatch.setattr(start.time, "sleep", lambda _s: None)
    monkeypatch.delenv("UNSLOTH_DISABLE_TOOL_CALL_HEALING", raising = False)
    monkeypatch.delenv("UNSLOTH_TOOL_CALL_NUDGE", raising = False)

    start._start_studio_server("http://127.0.0.1:8888", "unsloth/M-GGUF", start.LoadOptions())
    cmd, env = captured["command"], captured["kwargs"]["env"]
    assert "--disable-tools" in cmd and "--enable-tools" not in cmd
    assert "--reasoning" not in cmd
    assert env["LLAMA_ARG_REASONING"] == "auto"
    assert "--gpu-memory-mode" not in cmd
    assert env["UNSLOTH_DISABLE_TOOL_CALL_HEALING"] == "0"
    assert env["UNSLOTH_TOOL_CALL_NUDGE"] == "1"

    start._start_studio_server(
        "http://127.0.0.1:8888",
        "unsloth/M-GGUF",
        start.LoadOptions(),
        start.ServerOptions(
            enable_tools = True,
            tool_call_healing = False,
            tool_call_nudging = False,
            reasoning = "auto",
        ),
    )
    cmd, env = captured["command"], captured["kwargs"]["env"]
    assert "--enable-tools" in cmd and "--disable-tools" not in cmd
    assert "--reasoning" not in cmd
    assert env["LLAMA_ARG_REASONING"] == "auto"
    assert env["LLAMA_ARG_REASONING_EFFORT"] == "default"
    assert env["UNSLOTH_DISABLE_TOOL_CALL_HEALING"] == "1"
    assert env["UNSLOTH_TOOL_CALL_NUDGE"] == "0"


@pytest.mark.parametrize(
    "enable_tools,flag,default_only",
    [
        (None, "--disable-tools", True),
        (False, "--disable-tools", False),
        (True, "--enable-tools", False),
    ],
)
def test_auto_served_tools_are_off_only_by_default_unless_the_flag_is_given(
    monkeypatch, enable_tools, flag, default_only
):
    captured = {}

    class FakePopen:
        def __init__(self, command, **kwargs):
            captured["command"] = command
            captured["env"] = kwargs["env"]
            self.pid = 1

        def poll(self):
            return None

    monkeypatch.setattr(start.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(start, "_studio_healthy", lambda base, timeout = 3.0: True)
    monkeypatch.setattr(start, "_log_tail", lambda path, lines = 20: "API Key: sk-unsloth-x")
    monkeypatch.setattr(start.time, "sleep", lambda _s: None)

    start._start_studio_server(
        "http://127.0.0.1:8888",
        "unsloth/M-GGUF",
        start.LoadOptions(),
        start.ServerOptions(enable_tools = enable_tools),
    )
    assert flag in captured["command"]
    assert (captured["env"].get("_UNSLOTH_START_TOOLS_DEFAULT") == "1") is default_only


def test_start_studio_server_respects_inherited_tool_call_env(monkeypatch):
    captured = {}

    class FakePopen:
        def __init__(self, command, **kwargs):
            captured["kwargs"] = kwargs
            self.pid = 1

        def poll(self):
            return None

    monkeypatch.setattr(start.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(start, "_studio_healthy", lambda base, timeout = 3.0: True)
    monkeypatch.setattr(start, "_log_tail", lambda path, lines = 20: "API Key: sk-unsloth-x")
    monkeypatch.setattr(start.time, "sleep", lambda _s: None)
    monkeypatch.setenv("UNSLOTH_DISABLE_TOOL_CALL_HEALING", "1")
    monkeypatch.setenv("UNSLOTH_TOOL_CALL_NUDGE", "0")

    start._start_studio_server("http://127.0.0.1:8888", "unsloth/M-GGUF", start.LoadOptions())
    env = captured["kwargs"]["env"]
    assert env["UNSLOTH_DISABLE_TOOL_CALL_HEALING"] == "1"
    assert env["UNSLOTH_TOOL_CALL_NUDGE"] == "0"

    start._start_studio_server(
        "http://127.0.0.1:8888",
        "unsloth/M-GGUF",
        start.LoadOptions(),
        start.ServerOptions(tool_call_healing = True, tool_call_nudging = True),
    )
    env = captured["kwargs"]["env"]
    assert env["UNSLOTH_DISABLE_TOOL_CALL_HEALING"] == "0"
    assert env["UNSLOTH_TOOL_CALL_NUDGE"] == "1"


def test_start_studio_server_drops_an_inherited_pin_the_agent_overrides(monkeypatch):
    captured = {}

    class FakePopen:
        def __init__(self, command, **kwargs):
            captured["env"] = kwargs["env"]
            self.pid = 1

        def poll(self):
            return None

    monkeypatch.setattr(start.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(start, "_studio_healthy", lambda base, timeout = 3.0: True)
    monkeypatch.setattr(start, "_log_tail", lambda path, lines = 20: "API Key: sk-unsloth-x")
    monkeypatch.setattr(start.time, "sleep", lambda _s: None)
    monkeypatch.setenv("UNSLOTH_SAMPLING_TEMPERATURE", "0.7")
    monkeypatch.setenv("UNSLOTH_SAMPLING_TOP_P", "0.5")
    start._start_studio_server(
        "http://127.0.0.1:8888",
        "unsloth/M-GGUF",
        start.LoadOptions(),
        start.ServerOptions(unpinned = frozenset({"temperature"})),
    )
    assert "UNSLOTH_SAMPLING_TEMPERATURE" not in captured["env"]
    assert captured["env"]["UNSLOTH_SAMPLING_TOP_P"] == "0.5"


def test_start_studio_server_forwards_sampling_via_env(monkeypatch):
    captured = {}

    class FakePopen:
        def __init__(self, command, **kwargs):
            captured["kwargs"] = kwargs
            self.pid = 1

        def poll(self):
            return None

    monkeypatch.setattr(start.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(start, "_studio_healthy", lambda base, timeout = 3.0: True)
    monkeypatch.setattr(start, "_log_tail", lambda path, lines = 20: "API Key: sk-unsloth-x")
    monkeypatch.setattr(start.time, "sleep", lambda _s: None)
    for _v in ("TEMPERATURE", "TOP_P", "TOP_K", "MIN_P", "REPETITION_PENALTY", "PRESENCE_PENALTY"):
        monkeypatch.delenv(f"UNSLOTH_SAMPLING_{_v}", raising = False)

    start._start_studio_server("http://127.0.0.1:8888", "unsloth/M-GGUF", start.LoadOptions())
    env = captured["kwargs"]["env"]
    assert not any(k.startswith("UNSLOTH_SAMPLING_") for k in env)

    start._start_studio_server(
        "http://127.0.0.1:8888",
        "unsloth/M-GGUF",
        start.LoadOptions(),
        start.ServerOptions(temperature = 0.3, top_k = 40, min_p = 0.05),
    )
    env = captured["kwargs"]["env"]
    assert env["UNSLOTH_SAMPLING_TEMPERATURE"] == "0.3"
    assert env["UNSLOTH_SAMPLING_TOP_K"] == "40"
    assert env["UNSLOTH_SAMPLING_MIN_P"] == "0.05"
    assert "UNSLOTH_SAMPLING_TOP_P" not in env


def test_require_studio_warns_on_sampling_pin_when_reusing_server(monkeypatch, capsys):
    monkeypatch.setattr(start, "find_studio_server", lambda: BASE)
    base, server = start._require_studio(
        "unsloth/M-GGUF",
        start.LoadOptions(),
        serve = True,
        launch = True,
        server_options = start.ServerOptions(temperature = 0.3, top_k = 40),
    )
    assert base == BASE
    assert server is None
    err = capsys.readouterr().err
    assert "already running" in err
    assert "--temperature" in err and "--top-k" in err
    assert "--top-p" not in err


def test_require_studio_no_warning_without_server_flags(monkeypatch, capsys):
    monkeypatch.setattr(start, "find_studio_server", lambda: BASE)
    base, server = start._require_studio(
        "unsloth/M-GGUF",
        start.LoadOptions(),
        serve = True,
        server_options = start.ServerOptions(),
    )
    assert base == BASE and server is None
    assert capsys.readouterr().err == ""


def test_require_studio_warns_on_tool_flags_when_reusing_server(monkeypatch, capsys):
    monkeypatch.setattr(start, "find_studio_server", lambda: BASE)
    base, server = start._require_studio(
        "unsloth/M-GGUF",
        start.LoadOptions(),
        serve = True,
        server_options = start.ServerOptions(
            enable_tools = True, tool_call_healing = False, tool_call_nudging = None
        ),
    )
    assert base == BASE and server is None
    err = capsys.readouterr().err
    assert "already running" in err
    assert "--enable-tools" in err and "--disable-tool-call-healing" in err
    assert "nudging" not in err


_SESSION_FLAGS = ["--temperature", "0.3", "--top-k", "40", "--reasoning", "off"]
_SESSION_BODY = {"temperature": 0.3, "top_k": 40, "enable_thinking": False}


def _session_request_body(agent, root, output):
    yaml = pytest.importorskip("yaml")
    home = root / "agents" / agent
    model_ref = f"unsloth/{MODEL['id']}"
    if agent == "pi":
        config = json.loads((home / ".pi" / "agent" / "models.json").read_text())
        return config["providers"]["unsloth"]["models"][0].get("samplingParams")
    if agent == "hermes":
        config = yaml.safe_load((home / "config.yaml").read_text())
        return config["providers"]["unsloth-studio"].get("extra_body")
    if agent == "openclaw":
        config = json.loads((home / "openclaw.json").read_text())
        models = config["agents"]["defaults"].get("models", {})
        return models.get(model_ref, {}).get("params", {}).get("extra_body")
    if agent == "opencode":
        provider = json.loads((home / "opencode.json").read_text())["provider"]
        provider = provider[start._OPENCODE_PROVIDER]
        options = provider["models"][MODEL["id"]].get("options")
        assert provider["options"].get("body") == options
        return options
    if agent == "claude":
        settings = Path(shlex.split(re.search(r"--settings (\S+)", output).group(1))[0])
        extra = json.loads(settings.read_text())["env"].get("CLAUDE_CODE_EXTRA_BODY")
        return json.loads(extra) if extra else None
    raise AssertionError(agent)


@pytest.mark.parametrize("agent", ["pi", "hermes", "openclaw", "opencode", "claude"])
def test_session_flags_ride_in_the_agent_config_on_a_running_server(
    agent, fake_studio, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(start.start_app, [agent, "--no-launch", *_SESSION_FLAGS])
    assert result.exit_code == 0, result.output
    assert "already running" not in result.output
    body = dict(_SESSION_BODY)
    if agent == "pi":
        del body["enable_thinking"]
        assert "--thinking off" in result.output
    assert _session_request_body(agent, tmp_path, result.output) == body


@pytest.mark.parametrize("agent", ["pi", "hermes", "openclaw", "opencode", "claude"])
def test_session_flags_from_an_earlier_run_do_not_stick(agent, fake_studio, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for argv in ([agent, "--no-launch", *_SESSION_FLAGS], [agent, "--no-launch"]):
        result = CliRunner().invoke(start.start_app, argv)
        assert result.exit_code == 0, result.output
    assert not _session_request_body(agent, tmp_path, result.output)


def test_openclaw_session_flags_keep_the_users_own_extra_body(fake_studio, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "agents" / "openclaw" / "openclaw.json"
    config_path.parent.mkdir(parents = True)
    model_ref = f"unsloth/{MODEL['id']}"
    config_path.write_text(
        json.dumps(
            {
                "agents": {
                    "defaults": {
                        "models": {
                            model_ref: {"params": {"extra_body": {"tool_choice": "required"}}}
                        }
                    }
                }
            }
        )
    )
    result = CliRunner().invoke(
        start.start_app, ["openclaw", "--no-launch", "--temperature", "0.3"]
    )
    assert result.exit_code == 0, result.output
    assert _session_request_body("openclaw", tmp_path, result.output) == {
        "tool_choice": "required",
        "temperature": 0.3,
    }
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert _session_request_body("openclaw", tmp_path, result.output) == {"tool_choice": "required"}


def test_opencode_session_temperature_needs_the_capability(fake_studio, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "agents" / "opencode" / "opencode.json"
    for argv, capability in ((["--temperature", "0.3"], True), (["--top-k", "40"], None)):
        result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch", *argv])
        assert result.exit_code == 0, result.output
        provider = json.loads(config_path.read_text())["provider"][start._OPENCODE_PROVIDER]
        assert provider["models"][MODEL["id"]].get("temperature") is capability


def test_pi_subagent_carries_the_session_flags(fake_studio, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        start.start_app, ["pi", "--as-subagent", "--no-launch", *_SESSION_FLAGS]
    )
    assert result.exit_code == 0, result.output
    assert "already running" not in result.output
    config = json.loads((tmp_path / "agents" / "pi-subagent" / "subagent.json").read_text())
    assert config["samplingParams"] == {"temperature": 0.3, "top_k": 40}
    assert config["thinkingLevel"] == "off"


def test_codex_carries_reasoning_and_warns_about_sampling(fake_studio, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch", *_SESSION_FLAGS])
    assert result.exit_code == 0, result.output
    profile = (tmp_path / "agents" / "codex" / f"{start._CODEX_PROFILE}.config.toml").read_text()
    assert 'model_reasoning_effort = "none"' in profile
    assert "cannot send --temperature, --top-k itself" in result.output
    assert "--reasoning" not in result.output
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch"])
    assert result.exit_code == 0, result.output
    profile = (tmp_path / "agents" / "codex" / f"{start._CODEX_PROFILE}.config.toml").read_text()
    assert "model_reasoning_effort" not in profile


def test_codex_warns_about_reasoning_it_cannot_express(fake_studio, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch", "--reasoning", "on"])
    assert result.exit_code == 0, result.output
    assert "cannot send --reasoning on itself" in result.output
    profile = (tmp_path / "agents" / "codex" / f"{start._CODEX_PROFILE}.config.toml").read_text()
    assert "model_reasoning_effort" not in profile


@pytest.mark.parametrize("mode", ["--persist", "--no-launch"])
@pytest.mark.parametrize("agent, version", [("codex", (0, 144, 0)), ("pi", (0, 83, 0))])
def test_agent_too_old_to_send_the_flags_keeps_the_server_pin(
    agent, version, mode, fake_studio, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda name: f"/bin/{name}")
    monkeypatch.setattr(start, "_codex_executable_version", lambda executable: version)
    monkeypatch.setattr(start, "_launch", lambda *args, **kwargs: None)
    result = CliRunner().invoke(start.start_app, [agent, mode, *_SESSION_FLAGS])
    assert result.exit_code == 0, result.output
    assert "cannot send --temperature, --top-k itself" in result.output
    assert ("cannot send --reasoning off itself" in result.output) is (agent == "codex")
    if agent == "pi":
        models = tmp_path / "agents" / "pi" / ".pi" / "agent" / "models.json"
        provider = json.loads(models.read_text())["providers"]["unsloth"]
        assert "samplingParams" not in provider["models"][0]
    else:
        profile = (
            tmp_path / "agents" / "codex" / f"{start._CODEX_PROFILE}.config.toml"
        ).read_text()
        assert "model_reasoning_effort" not in profile


@pytest.mark.parametrize("subagent", [[], ["--as-subagent"], ["--auto-route"]])
@pytest.mark.parametrize(
    "version, launches", [((0, 133, 0), False), ((0, 134, 0), True), (None, True)]
)
def test_codex_too_old_for_profile_files_stops_before_launch(
    version, launches, subagent, fake_studio, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda name: f"/bin/{name}")
    monkeypatch.setattr(
        start, "_require_agent_for_launch", lambda name, hint, launch: f"/bin/{name}"
    )
    monkeypatch.setattr(start, "_codex_executable_version", lambda executable: version)
    launched = []
    monkeypatch.setattr(start, "_launch", lambda *args, **kwargs: launched.append(args))
    result = CliRunner().invoke(start.start_app, ["codex", *subagent])
    assert bool(launched) is launches
    if launches:
        assert result.exit_code == 0, result.output
    else:
        assert result.exit_code == 1
        assert "Codex 0.134.0 or newer is needed, but /bin/codex is 0.133.0" in result.output
        assert "Update it the way it was installed, or remove it" in result.output
        assert not any(call[1].endswith("/api/inference/load") for call in fake_studio)


def test_codex_lean_requires_image_tool_feature_before_connecting(
    fake_studio, launched, monkeypatch
):
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda name: "/bin/codex")
    monkeypatch.setattr(start, "_require_agent_for_launch", lambda *args: "/bin/codex")
    monkeypatch.setattr(start, "_codex_executable_version", lambda _: (0, 146, 0))
    monkeypatch.setattr(start, "_codex_update_hint", lambda _: None)
    result = CliRunner().invoke(start.start_app, ["codex", "--lean"])
    assert result.exit_code == 1, result.output
    assert "Codex 0.147.0 or newer is needed for --lean" in result.output
    assert not fake_studio
    assert not launched


@pytest.mark.parametrize("version", [(0, 109, 0), (0, 146, 0), (0, 147, 0), None])
def test_codex_lean_recipe_works_before_installing_supported_codex(
    version, fake_studio, launched, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        start, "_which_with_install_dirs", lambda _: "/bin/codex" if version else None
    )
    monkeypatch.setattr(start, "_codex_executable_version", lambda _: version)
    monkeypatch.setattr(
        start, "_install_agent", lambda *args, **kwargs: pytest.fail("Unexpected Codex install")
    )
    result = CliRunner().invoke(start.start_app, ["codex", "--lean", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "Codex 0.147.0 or newer in the shell that runs it" in result.stderr
    assert "codex --oss --profile unsloth_api_lean" in result.stdout
    home = tmp_path / "agents" / "codex"
    profile = _parse_toml((home / "unsloth_api_lean.config.toml").read_text(encoding = "utf-8"))
    assert (home / profile["model_catalog_json"]).is_file()
    assert profile["features"]["view_image"] is False
    assert not launched


@pytest.mark.parametrize("after, launches", [((0, 134, 0), True), ((0, 133, 0), False)])
def test_codex_too_old_offers_the_update_with_the_managed_npm(
    after, launches, fake_studio, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(start, "_require_agent_for_launch", lambda *a: "/bin/codex")
    versions = iter([(0, 133, 0), after])
    monkeypatch.setattr(start, "_codex_executable_version", lambda _: next(versions, after))
    hint = start._npm_install_hint("@openai/codex@latest")
    monkeypatch.setattr(start, "_codex_update_hint", lambda _: hint)
    install_agent = start._install_agent

    def install_from_a_tty(*args, **kwargs):
        # CliRunner swaps sys.stdin, so fake the TTY only for the prompt.
        with mock.patch.object(start.sys, "stdin", SimpleNamespace(isatty = lambda: True)):
            return install_agent(*args, **kwargs)

    monkeypatch.setattr(start, "_install_agent", install_from_a_tty)
    prompts = []
    monkeypatch.setattr(start.typer, "confirm", lambda text, **k: prompts.append(text) or True)
    monkeypatch.setattr(start, "_npm_executable", lambda: "/studio/node/bin/npm")
    ran = []
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda command, env = None, **k: ran.append((command, env)) or SimpleNamespace(returncode = 0),
    )
    monkeypatch.setattr(start.shutil, "which", lambda name, **k: f"/bin/{name}")
    launched = []
    monkeypatch.setattr(start, "_launch", lambda *args, **kwargs: launched.append(args))
    result = CliRunner().invoke(start.start_app, ["codex"])
    assert prompts == [f"Update `codex` now with `{hint}`?"]
    if os.name == "nt":
        assert ran[0][0][-1] == "& " + start._powershell_quote("/studio/node/bin/npm") + hint[3:]
    else:
        assert ran[0][0] == ["/studio/node/bin/npm", *shlex.split(hint)[1:]]
    assert ran[0][1]["PATH"].startswith(os.path.dirname("/studio/node/bin/npm"))
    assert bool(launched) is launches
    if not launches:
        assert result.exit_code == 1
        assert f"Update it with `{hint}`" in result.output


def test_codex_update_hint_targets_the_resolved_install(tmp_path):
    prefix = tmp_path / "global"
    bin_dir = prefix if os.name == "nt" else prefix / "bin"
    package = prefix / ("node_modules" if os.name == "nt" else "lib/node_modules")
    (package / "@openai" / "codex").mkdir(parents = True)
    assert start._codex_update_hint(str(bin_dir / "codex")) == start._npm_install_hint(
        "@openai/codex@latest", prefix = prefix
    )
    assert start._codex_update_hint(str(tmp_path / "elsewhere" / "codex")) is None


@pytest.mark.skipif(os.name == "nt", reason = "Homebrew links codex with a symlink")
def test_codex_update_hint_uses_brew_for_a_homebrew_codex(tmp_path):
    target = tmp_path / "Caskroom" / "codex" / "0.133.0" / "codex"
    target.parent.mkdir(parents = True)
    target.touch()
    link = tmp_path / "bin" / "codex"
    link.parent.mkdir()
    link.symlink_to(target)
    # A leftover npm package under the same prefix must not win over the brew-owned link.
    (tmp_path / "lib" / "node_modules" / "@openai" / "codex").mkdir(parents = True)
    assert start._codex_update_hint(str(link)) == "brew upgrade codex"


def test_opencode_v1_reads_the_effort_as_reasoning_effort_option(
    fake_studio, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--no-launch", "--reasoning-effort", "low"]
    )
    assert result.exit_code == 0, result.output
    provider = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    provider = provider["provider"][start._OPENCODE_PROVIDER]
    assert provider["models"][MODEL["id"]]["options"] == {"reasoningEffort": "low"}
    assert provider["options"]["body"] == {"reasoning_effort": "low"}


def test_dsh_carries_reasoning_and_warns_about_sampling(fake_studio, tmp_path, monkeypatch):
    yaml = pytest.importorskip("yaml")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(start.start_app, ["dsh", "--no-launch", *_SESSION_FLAGS])
    assert result.exit_code == 0, result.output
    assert "cannot send --temperature, --top-k itself" in result.output
    assert "--reasoning" not in result.output
    patch = tmp_path / "agents" / "dsh" / start._DSH_PATCH_FILE
    provider = yaml.safe_load(patch.read_text())[0]["config"]["providers"][start._DSH_PROVIDER]
    assert provider["compat"]["thinkingFormat"] == "chat-template"
    assert provider["compat"]["chatTemplateKwargs"] == {"enable_thinking": False}
    assert "off" in provider["models"][0]["reasoningEfforts"]


@pytest.mark.parametrize(
    "agent, server_keeps",
    [("pi", {}), ("codex", {"temperature": 0.3, "top_k": 40})],
)
def test_spawned_server_keeps_only_what_the_agent_cannot_send(
    agent, server_keeps, fake_studio, monkeypatch
):
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    started = {}
    fake = SimpleNamespace(pid = 999, poll = lambda: None)

    def fake_start(
        base,
        model,
        load,
        server_options = None,
    ):
        started["options"] = server_options
        start._auto_served_server = fake
        return base, fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(start, "_shutdown_server", lambda server: None)
    monkeypatch.setattr(start.shutil, "which", lambda _: f"/usr/local/bin/{agent}")
    monkeypatch.setattr(start, "_codex_executable_version", lambda executable: (1, 0, 0))
    monkeypatch.setattr(start.subprocess, "run", lambda command, env: SimpleNamespace(returncode = 0))
    result = CliRunner().invoke(
        start.start_app, [agent, "--model", "unsloth/Qwen3-1.7B-GGUF", *_SESSION_FLAGS]
    )
    assert result.exit_code == 0, result.output
    options = started["options"]
    sampling = {name: getattr(options, name) for name in ("temperature", "top_k")}
    assert {k: v for k, v in sampling.items() if v is not None} == server_keeps
    assert options.reasoning is None
    assert options.unpinned == {"reasoning", *({"temperature", "top_k"} - set(server_keeps))}
    assert ("applies them to every client" in result.output) == bool(server_keeps)


@pytest.mark.parametrize("reasoning, warns", [("on", True), ("auto", False)])
def test_require_studio_warns_when_the_started_server_pins_reasoning(
    monkeypatch, capsys, reasoning, warns
):
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", "http://127.0.0.1:8888")
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    monkeypatch.setattr(
        start, "_start_studio_server", lambda base, model, load, server: (base, None)
    )
    start._require_studio(
        "unsloth/M-GGUF", serve = True, server_options = start.ServerOptions(reasoning = reasoning)
    )
    assert ("every client" in capsys.readouterr().err) is warns


@pytest.mark.parametrize("inherited", ["0.7", None])
def test_require_studio_warns_when_a_flag_drops_an_inherited_pin(monkeypatch, capsys, inherited):
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", "http://127.0.0.1:8888")
    if inherited:
        monkeypatch.setenv("UNSLOTH_SAMPLING_TEMPERATURE", inherited)
    else:
        monkeypatch.delenv("UNSLOTH_SAMPLING_TEMPERATURE", raising = False)
    monkeypatch.setenv("UNSLOTH_SAMPLING_TOP_P", "0.5")
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    monkeypatch.setattr(
        start, "_start_studio_server", lambda base, model, load, server: (base, None)
    )
    options = start.ServerOptions(temperature = 0.3, carried = frozenset({"temperature"}))
    start._require_studio("unsloth/M-GGUF", serve = True, server_options = options)
    err = capsys.readouterr().err
    assert ("replace the inherited UNSLOTH_SAMPLING_TEMPERATURE" in err) is bool(inherited)
    assert "UNSLOTH_SAMPLING_TOP_P" not in err


@pytest.mark.parametrize(
    "reasoning, carried",
    [
        ("on", frozenset()),
        ("off", frozenset()),
        ("auto", frozenset()),
        ("auto", start._ALL_REQUEST_FIELDS),
    ],
)
def test_require_studio_warns_on_explicit_reasoning_when_reusing_server(
    monkeypatch, capsys, reasoning, carried
):
    monkeypatch.setattr(start, "find_studio_server", lambda: BASE)
    base, server = start._require_studio(
        "unsloth/M-GGUF",
        start.LoadOptions(),
        serve = True,
        server_options = start.ServerOptions(reasoning = reasoning, carried = carried),
    )
    assert base == BASE and server is None
    err = capsys.readouterr().err
    assert "already running" in err
    assert f"--reasoning {reasoning}" in err
    assert "unsloth studio stop" in err


def test_start_studio_server_forwards_reasoning_effort(monkeypatch):
    captured = {}

    class FakePopen:
        def __init__(self, command, **kwargs):
            captured["kwargs"] = kwargs
            self.pid = 1

        def poll(self):
            return None

    monkeypatch.setattr(start.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(start, "_studio_healthy", lambda base, timeout = 3.0: True)
    monkeypatch.setattr(start, "_log_tail", lambda path, lines = 20: "API Key: sk-unsloth-x")
    monkeypatch.setattr(start.time, "sleep", lambda _s: None)

    start._start_studio_server(
        "http://127.0.0.1:8888",
        "unsloth/M-GGUF",
        start.LoadOptions(),
        start.ServerOptions(reasoning_effort = "medium"),
    )
    env = captured["kwargs"]["env"]
    assert env["LLAMA_ARG_REASONING"] == "auto"
    assert env["LLAMA_ARG_REASONING_EFFORT"] == "medium"


def test_start_studio_server_overrides_inherited_reasoning_effort(monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_REASONING_EFFORT", "high")
    captured = {}

    class FakePopen:
        def __init__(self, command, **kwargs):
            captured["kwargs"] = kwargs
            self.pid = 1

        def poll(self):
            return None

    monkeypatch.setattr(start.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(start, "_studio_healthy", lambda base, timeout = 3.0: True)
    monkeypatch.setattr(start, "_log_tail", lambda path, lines = 20: "API Key: sk-unsloth-x")
    monkeypatch.setattr(start.time, "sleep", lambda _s: None)

    start._start_studio_server("http://127.0.0.1:8888", "unsloth/M-GGUF", start.LoadOptions())
    assert captured["kwargs"]["env"]["LLAMA_ARG_REASONING_EFFORT"] == "default"


def test_require_studio_warns_on_explicit_reasoning_effort_when_reusing_server(monkeypatch, capsys):
    monkeypatch.setattr(start, "find_studio_server", lambda: BASE)
    base, server = start._require_studio(
        "unsloth/M-GGUF",
        start.LoadOptions(),
        serve = True,
        server_options = start.ServerOptions(reasoning = "on", reasoning_effort = "high"),
    )
    assert base == BASE and server is None
    err = capsys.readouterr().err
    assert "--reasoning on" in err and "--reasoning-effort high" in err
    assert "unsloth studio stop" in err


def test_start_claude_sends_sampling_flags_itself(fake_studio, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", "http://127.0.0.1:8888")
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    captured = {}
    fake = SimpleNamespace(pid = 1, poll = lambda: None)

    def fake_start(
        base,
        model,
        load,
        server_options = None,
    ):
        captured["server_options"] = server_options
        start._auto_served_server = fake
        return base, fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(start, "_shutdown_server", lambda server: None)
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda command, env: captured.update(env = env) or SimpleNamespace(returncode = 0),
    )

    result = CliRunner().invoke(
        start.start_app,
        [
            "claude",
            "--model",
            "unsloth/gemma-4-E2B-it-GGUF",
            "--temperature",
            "0.3",
            "--top-k",
            "40",
            "--reasoning",
            "on",
        ],
    )
    assert result.exit_code == 0, result.output
    so = captured["server_options"]
    assert so.temperature is None and so.top_k is None and so.reasoning is None
    assert json.loads(captured["env"]["CLAUDE_CODE_EXTRA_BODY"]) == {
        "temperature": 0.3,
        "top_k": 40,
        "enable_thinking": True,
    }


def test_connect_model_bare_id_matches_loaded_without_reload(fake_studio):
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", "--model", MODEL["id"]])
    assert result.exit_code == 0, result.output
    loads = [c for c in fake_studio if c[1].endswith("/api/inference/load")]
    assert loads == []
    assert f"Reusing loaded model: {MODEL['id']}\n" in result.output
    _assert_env_set(result.output, "ANTHROPIC_MODEL", MODEL["id"])


def test_connect_loaded_ollama_model_keeps_its_tag(fake_studio):
    fake_studio.state["models"] = [{"id": "ollama/qwen3:8b", "context_length": 40960}]
    result = CliRunner().invoke(
        start.start_app, ["claude", "--no-launch", "--model", "ollama/qwen3:8b"]
    )
    assert result.exit_code == 0, result.output
    loads = [c for c in fake_studio if c[1].endswith("/api/inference/load")]
    assert loads == []
    assert "Reusing loaded model: ollama/qwen3:8b\n" in result.output
    _assert_env_set(result.output, "ANTHROPIC_MODEL", "ollama/qwen3:8b")


def test_connect_a_loaded_quant_alias_still_splits_for_another_quant(fake_studio):
    repo = MODEL["id"]
    fake_studio.state["models"] = [
        {"id": repo, "context_length": 4096},
        {"id": f"{repo}:Q8_0", "quant": "Q8_0", "context_length": 4096},
    ]
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--model", f"{repo}:Q8_0", "--gguf-variant", "Q4_K_M"],
    )
    loads = [c[2] for c in fake_studio if c[1].endswith("/api/inference/load")]
    assert loads and loads[0]["model_path"] == repo and loads[0]["gguf_variant"] == "Q4_K_M"


def test_connect_model_variant_suffix_defers_to_server_dedup(fake_studio):
    result = CliRunner().invoke(
        start.start_app, ["claude", "--no-launch", "--model", MODEL["id"] + ":UD-Q4_K_XL"]
    )
    assert result.exit_code == 0, result.output
    loads = [c for c in fake_studio if c[1].endswith("/api/inference/load")]
    assert loads == [
        (
            "POST",
            f"{BASE}/api/inference/load",
            {"model_path": MODEL["id"], "gguf_variant": "UD-Q4_K_XL", "use_saved_settings": True},
        )
    ]
    assert f"Reusing loaded model: {MODEL['id']}:UD-Q4_K_XL\n" in result.output
    # The served quant is pinned (#19169), so the agent names that quant, as its --model does.
    _assert_env_set(result.output, "ANTHROPIC_MODEL", MODEL["id"] + ":UD-Q4_K_XL")


def test_connect_load_knobs_reach_server_even_when_id_loaded(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--model", MODEL["id"], "--gguf-variant", "Q8_0"],
    )
    assert result.exit_code == 0, result.output
    loads = [c for c in fake_studio if c[1].endswith("/api/inference/load")]
    assert loads == [
        (
            "POST",
            f"{BASE}/api/inference/load",
            {"model_path": MODEL["id"], "gguf_variant": "Q8_0", "use_saved_settings": True},
        )
    ]


@pytest.mark.parametrize(
    "command_name", ["claude", "codex", "openclaw", "opencode", "hermes", "pi", "dsh", "vibe"]
)
def test_start_agents_expose_gpu_memory_mode_option(command_name):
    import inspect

    command = getattr(start, command_name)
    opt = inspect.signature(command).parameters["gpu_memory_mode"].default
    assert set(getattr(opt, "param_decls", None) or []) == {"--gpu-memory-mode"}
    assert getattr(opt, "default", None) is None
    assert getattr(opt, "rich_help_panel", None) == start._PANEL_MODEL


@pytest.mark.parametrize(
    "mode,expected",
    [
        (
            "auto",
            {"model_path": MODEL["id"], "gpu_memory_mode": "auto", "use_saved_settings": True},
        ),
        (
            "manual",
            {
                "model_path": MODEL["id"],
                "gpu_memory_mode": "manual",
                "gpu_layers": -1,
                "use_saved_settings": True,
            },
        ),
    ],
)
def test_start_gpu_memory_mode_reaches_running_server(fake_studio, mode, expected):
    result = CliRunner().invoke(
        start.start_app,
        [
            "claude",
            "--no-launch",
            "--model",
            MODEL["id"],
            "--gpu-memory-mode",
            mode,
        ],
    )
    assert result.exit_code == 0, result.output
    loads = [call for call in fake_studio if call[1].endswith("/api/inference/load")]
    assert loads == [("POST", f"{BASE}/api/inference/load", expected)]


def test_start_rejects_invalid_gpu_memory_mode(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--gpu-memory-mode", "invalid"],
    )
    assert result.exit_code != 0
    assert "Invalid value for '--gpu-memory-mode'" in result.output


def test_connect_model_variant_suffix_loads_split_repo(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--model", "unsloth/Qwen3-4B-GGUF:UD-Q4_K_XL"],
    )
    assert result.exit_code == 0, result.output
    loads = [c for c in fake_studio if c[1].endswith("/api/inference/load")]
    assert loads == [
        (
            "POST",
            f"{BASE}/api/inference/load",
            {
                "model_path": "unsloth/Qwen3-4B-GGUF",
                "gguf_variant": "UD-Q4_K_XL",
                "use_saved_settings": True,
            },
        )
    ]


def test_connect_explicit_gguf_variant_wins_over_suffix(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        [
            "claude",
            "--no-launch",
            "--model",
            "unsloth/Qwen3-4B-GGUF:Q8_0",
            "--gguf-variant",
            "UD-Q4_K_XL",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "using --gguf-variant UD-Q4_K_XL instead of the :Q8_0" in result.output
    loads = [c for c in fake_studio if c[1].endswith("/api/inference/load")]
    assert loads == [
        (
            "POST",
            f"{BASE}/api/inference/load",
            {
                "model_path": "unsloth/Qwen3-4B-GGUF",
                "gguf_variant": "UD-Q4_K_XL",
                "use_saved_settings": True,
            },
        )
    ]


def test_connect_no_model_loaded_errors(fake_studio, monkeypatch):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda method, url, token, payload = None, timeout = 30, error = None: (
            {"key": "sk-unsloth-feedfacefeedface"}
            if url.endswith("/api/auth/api-keys")
            else {"object": "list", "data": []}
        ),
    )
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 1
    assert "No model is loaded" in result.output


def test_connect_requested_model_not_loaded_fails(fake_studio, monkeypatch):
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.endswith("/api/inference/load"):
            return {}
        if url.endswith("/api/inference/loaded-models"):
            return {"object": "list", "data": [MODEL]}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(
        start.start_app, ["claude", "--no-launch", "--model", "unsloth/Missing-7B"]
    )
    assert result.exit_code == 1
    assert "unsloth/Missing-7B" in result.output


def test_connect_gguf_only_agents_reject_non_gguf_model(fake_studio, monkeypatch):
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": False, "model_identifier": "unsloth/Qwen3-0.6B"}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch"])
    assert result.exit_code == 1
    assert "Codex needs a GGUF model" in result.output
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 1
    assert "Claude Code needs a GGUF model" in result.output
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("subcommand", ["claude", "codex"])
def test_connect_gguf_only_agents_run_on_an_mlx_model(fake_studio, monkeypatch, subcommand):
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": False, "is_mlx": True, "model_identifier": "unsloth/Qwen3-0.6B"}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(start.start_app, [subcommand, "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "needs a GGUF model" not in result.output


def test_connect_nonloopback_keyless_refuses_to_send_credential(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "find_studio_server", lambda: "http://studio.evil.example:8888")
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch"])
    assert result.exit_code == 1
    assert "Settings → API" in result.output
    assert "--api-key" in result.output
    assert fake_studio == []


def test_connect_nonloopback_explicit_key_is_allowed(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "find_studio_server", lambda: "http://studio.example:8888")
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--no-launch", "--api-key", "sk-unsloth-deadbeefdeadbeef"],
    )
    assert result.exit_code == 0, result.output


def test_connect_nonloopback_replays_saved_key(fake_studio, tmp_path, monkeypatch):
    remote = "http://studio.example:8888"
    monkeypatch.setattr(start, "find_studio_server", lambda: remote)
    (tmp_path / "agent_api_key.json").write_text(
        json.dumps({"servers": {remote: {"saved": ["sk-unsloth-deadbeefdeadbeef"]}}})
    )
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "ANTHROPIC_AUTH_TOKEN", "sk-unsloth-deadbeefdeadbeef")
    assert not any(c[1].endswith("/api/auth/api-keys") for c in fake_studio)


def test_connect_studio_server_errors_on_explicit_remote(monkeypatch):
    import typer

    import unsloth_cli._inference as inference

    monkeypatch.setenv("UNSLOTH_STUDIO_URL", "http://studio.example:8888")
    monkeypatch.setattr(
        inference, "find_studio_server", lambda *a, **k: "http://studio.example:8888"
    )
    with pytest.raises(typer.Exit):
        inference.connect_studio_server("m", hf_token = None, max_seq_length = 4096, load_in_4bit = False)


def test_connect_studio_server_falls_back_locally_on_default_discovery(monkeypatch):
    import unsloth_cli._inference as inference

    monkeypatch.delenv("UNSLOTH_STUDIO_URL", raising = False)
    monkeypatch.setattr(inference, "find_studio_server", lambda *a, **k: "http://127.0.0.1:8888")
    monkeypatch.setattr(inference, "verify_studio_identity", lambda *a, **k: False)
    assert (
        inference.connect_studio_server("m", hf_token = None, max_seq_length = 4096, load_in_4bit = False)
        is None
    )


def test_connect_unverified_loopback_without_cached_key_refuses_to_mint(
    fake_studio, tmp_path, monkeypatch
):
    monkeypatch.setattr(start, "verify_studio_identity", lambda base: False)
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 1
    assert "--api-key" in result.output
    assert not any(c[1].endswith("/api/auth/api-keys") for c in fake_studio)


def test_connect_replays_saved_key_without_identity_check(fake_studio, tmp_path, monkeypatch):
    cache = tmp_path / "agent_api_key.json"
    cache.write_text(json.dumps({"servers": {BASE: {"saved": ["sk-unsloth-deadbeefdeadbeef"]}}}))
    monkeypatch.setattr(start, "verify_studio_identity", lambda base: False)
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "ANTHROPIC_AUTH_TOKEN", "sk-unsloth-deadbeefdeadbeef")
    assert not any(c[1].endswith("/api/auth/api-keys") for c in fake_studio)


def test_connect_minted_cache_requires_identity_check(fake_studio, tmp_path, monkeypatch):
    cache = tmp_path / "agent_api_key.json"
    cache.write_text(json.dumps({"servers": {BASE: {"minted": ["sk-unsloth-feedfacefeedface"]}}}))
    monkeypatch.setattr(start, "verify_studio_identity", lambda base: False)
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 1
    assert "--api-key" in result.output
    assert not any(c[1].endswith("/api/inference/loaded-models") for c in fake_studio)


def test_connect_explicit_key_skips_identity_check(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "verify_studio_identity", lambda base: False)
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--api-key", "sk-unsloth-deadbeefdeadbeef"],
    )
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "ANTHROPIC_AUTH_TOKEN", "sk-unsloth-deadbeefdeadbeef")


def _serve_identity(proof_for):
    import base64
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from urllib.parse import parse_qs, urlparse

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/auth/identity":
                self.send_response(404)
                self.end_headers()
                return
            nonce = base64.urlsafe_b64decode(parse_qs(parsed.query)["nonce"][0])
            host, port = self.server.server_address[0], self.server.server_address[1]
            body = json.dumps({"proof": proof_for(nonce, host, port)}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    return base, server.shutdown


def test_verify_studio_identity_end_to_end(tmp_path, monkeypatch):
    import unsloth_cli._inference as inference

    inference.ensure_studio_backend_path()
    try:
        from studio.backend.auth import storage
    except Exception as exc:
        pytest.skip(f"studio backend not importable: {exc}")

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_identity_secret_cache", None)

    good = lambda nonce, host, port: storage.compute_identity_proof(nonce, host, port)
    bad = lambda nonce, host, port: "00" * 32
    base_ok, stop_ok = _serve_identity(good)
    base_bad, stop_bad = _serve_identity(bad)
    try:
        assert inference.verify_studio_identity(base_ok) is True
        assert inference.verify_studio_identity(base_bad) is False
    finally:
        stop_ok()
        stop_bad()


def test_studio_token_is_issued_for_the_owner_not_a_managed_account(tmp_path, monkeypatch):
    import secrets

    import jwt

    import unsloth_cli._inference as inference

    inference.ensure_studio_backend_path()
    from studio.backend.auth import storage

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    storage.create_initial_user("unsloth", "owner-password", secrets.token_urlsafe(32))
    storage.issue_account_setup_code(username = "alice")

    token = inference._studio_token()
    assert token
    assert jwt.decode(token, options = {"verify_signature": False})["sub"] == "unsloth"


def _serve_redirect(target):
    """Start a localhost server that 302-redirects every GET to target+path."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", target + self.path)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    return base, server.shutdown


def test_verify_studio_identity_rejects_redirect(tmp_path, monkeypatch):
    import unsloth_cli._inference as inference

    inference.ensure_studio_backend_path()
    try:
        from studio.backend.auth import storage
    except Exception as exc:
        pytest.skip(f"studio backend not importable: {exc}")

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_identity_secret_cache", None)

    real_base, stop_real = _serve_identity(
        lambda nonce, host, port: storage.compute_identity_proof(nonce, host, port)
    )
    squatter_base, stop_squatter = _serve_redirect(real_base)
    try:
        assert inference.verify_studio_identity(real_base) is True
        assert inference.verify_studio_identity(squatter_base) is False
    finally:
        stop_real()
        stop_squatter()


def test_verify_studio_identity_rejects_relayed_proof(tmp_path, monkeypatch):
    import unsloth_cli._inference as inference

    inference.ensure_studio_backend_path()
    try:
        from studio.backend.auth import storage
    except Exception as exc:
        pytest.skip(f"studio backend not importable: {exc}")

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(storage, "_identity_secret_cache", None)

    real_base, stop_real = _serve_identity(
        lambda nonce, host, port: storage.compute_identity_proof(nonce, host, port)
    )
    real_port = int(real_base.rsplit(":", 1)[1])
    squatter_base, stop_squatter = _serve_identity(
        lambda nonce, host, port: storage.compute_identity_proof(nonce, host, real_port)
    )
    try:
        assert inference.verify_studio_identity(real_base) is True
        assert inference.verify_studio_identity(squatter_base) is False
    finally:
        stop_real()
        stop_squatter()


@pytest.mark.parametrize(
    "url, loopback",
    [
        ("http://127.0.0.1:8888", True),
        ("http://localhost:8888", True),
        ("http://[::1]:8888", True),
        ("http://127.0.0.5:9001", True),
        ("http://0.0.0.0:8888", False),
        ("http://10.0.0.5:8888", False),
        ("http://studio.evil.example:8888", False),
        ("https://studio.example.com", False),
    ],
)
def test_is_loopback_url(url, loopback):
    assert start.is_loopback_url(url) is loopback


def test_connect_no_studio_errors(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 1
    assert "No running Unsloth server" in result.output


@pytest.fixture(autouse = True)
def _studio_is_this_machine(monkeypatch):
    # The gate reads the local filesystem only for a confirmed identity; tunnel tests override this.
    monkeypatch.setattr(start, "verify_studio_identity", lambda base, **_kw: True)


@pytest.fixture(autouse = True)
def _gguf_only_host(monkeypatch):
    # The GGUF gate defers on an MLX host, and this suite also runs on Apple Silicon.
    monkeypatch.setattr(start, "_this_host_loads_mlx", lambda: False)
    monkeypatch.setattr(start, "_server_loads_mlx", lambda base, key: False)


@pytest.fixture(autouse = True)
def _private_last_start(monkeypatch, tmp_path):
    monkeypatch.setattr(
        start, "_last_start_path", lambda: tmp_path / "last_start.json", raising = False
    )


@pytest.fixture(autouse = True)
def _private_opencode_rules(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising = False)


@pytest.fixture(autouse = True)
def _forget_probed_versions():
    getattr(start, "_probed_versions", {}).clear()


@pytest.fixture(autouse = True)
def _reset_auto_served():
    # Never leave a fake server in the module slot: the atexit backstop would signal it.
    yield
    start._auto_served_server = None


def test_start_studio_server_builds_command_and_waits(monkeypatch, capsys):
    captured = {}
    monkeypatch.setenv(start._START_API_KEY_MARKER_ENV, "parent")

    class FakePopen:
        def __init__(self, command, **kwargs):
            captured["command"] = command
            captured["kwargs"] = kwargs
            self.pid = 4321

        def poll(self):
            return None

    monkeypatch.setattr(start.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(start, "_studio_healthy", lambda base, timeout = 3.0: True)
    monkeypatch.setattr(start, "_log_tail", lambda path, lines = 20: "API Key: sk-unsloth-abc123")
    monkeypatch.setattr(start.time, "sleep", lambda _s: None)

    returned_base, server = start._start_studio_server(
        "http://127.0.0.1:8888",
        "unsloth/Qwen3-1.7B-GGUF:UD-Q4_K_XL",
        start.LoadOptions(
            gguf_variant = "UD-Q4_K_XL",
            max_seq_length = 8192,
            load_in_4bit = True,
            tensor_parallel = True,
            gpu_memory_mode = "manual",
        ),
    )
    cmd = captured["command"]
    assert cmd[0] == sys.executable
    assert cmd[cmd.index("-c") + 2] == "run"
    assert "--disable-tools" in cmd and "--no-cloudflare" in cmd
    assert "--reasoning" not in cmd
    assert captured["kwargs"]["env"]["LLAMA_ARG_REASONING"] == "auto"
    assert cmd[cmd.index("--model") + 1] == "unsloth/Qwen3-1.7B-GGUF:UD-Q4_K_XL"
    assert cmd[cmd.index("--gguf-variant") + 1] == "UD-Q4_K_XL"
    assert cmd[cmd.index("--context-length") + 1] == "8192"
    assert "--tensor-parallel" in cmd
    assert cmd[cmd.index("--gpu-memory-mode") + 1] == "manual"
    assert "--start-api-key-marker" not in cmd
    assert captured["kwargs"]["env"][start._START_API_KEY_MARKER_ENV] == "1"
    assert start.os.environ[start._START_API_KEY_MARKER_ENV] == "parent"
    assert cmd[cmd.index("-p") + 1] == "8888"
    assert returned_base == "http://127.0.0.1:8888"
    assert start.LoadOptions().load_in_4bit is True and "--no-load-in-4bit" not in cmd
    # Detached from this console either way: a new session on POSIX, a new process group on Windows.
    if os.name == "nt":
        assert captured["kwargs"]["creationflags"] & start.subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert captured["kwargs"].get("start_new_session") is True
    assert server.pid == 4321
    output = capsys.readouterr().out
    assert "Starting Unsloth server\n" in output
    assert "Model: unsloth/Qwen3-1.7B-GGUF:UD-Q4_K_XL\n" in output
    assert "No Unsloth server at" not in output
    assert "server ready" not in output


def test_start_studio_server_passes_run_load_options(monkeypatch):
    commands = []
    fake = SimpleNamespace(pid = 1, poll = lambda: None)
    monkeypatch.setattr(
        start.subprocess, "Popen", lambda command, **k: commands.append(command) or fake
    )
    monkeypatch.setattr(start, "_studio_healthy", lambda base, timeout = 3.0: True)
    monkeypatch.setattr(start, "_log_tail", lambda path, lines = 20: "API Key: sk-unsloth-x")
    monkeypatch.setattr(start.time, "sleep", lambda _s: None)
    load = start.LoadOptions(
        gpus = "0,1",
        parallel = 2,
        speculative_type = "ngram",
        spec_draft_n_max = 8,
        engine = "vllm",
        engine_precision = "fp8",
        engine_parallelism = "data",
    )
    start._start_studio_server("http://127.0.0.1:8888", "unsloth/Qwen3-0.6B", load)
    start._start_studio_server("http://127.0.0.1:8888", "unsloth/M-GGUF", start.LoadOptions())
    assert (
        commands[0][commands[0].index("unsloth/Qwen3-0.6B") + 1 :]
        == (
            "--gpus 0,1 --parallel 2 --speculative-type ngram --spec-draft-n-max 8 "
            "--engine vllm --engine-precision fp8 --engine-parallelism data"
        ).split()
    )
    assert commands[1][-1] == "unsloth/M-GGUF"


def test_start_studio_server_polls_progress_from_early_key(monkeypatch):
    class FakePopen:
        pid = 4321

        def poll(self):
            return None

    tails = iter(
        [
            "UNSLOTH_START_API_KEY: sk-unsloth-early\nLoading model...",
            "UNSLOTH_START_API_KEY: sk-unsloth-early\nModel loaded: owner/model",
        ]
    )
    created = []

    class FakeProgress:
        downloaded_bytes = 0

        def __init__(self, base, key, model, variant, engram):
            created.append((base, key, model, variant, engram, "created"))

        def poll(self):
            created.append("poll")

        def close(self):
            created.append("close")

        def complete(self):
            created.append("complete")

    monkeypatch.setattr(start.subprocess, "Popen", lambda *a, **k: FakePopen())
    monkeypatch.setattr(start, "_studio_healthy", lambda *a, **k: True)
    monkeypatch.setattr(start, "_log_tail", lambda *a, **k: next(tails))
    monkeypatch.setattr(start, "_ModelDownloadProgress", FakeProgress)
    monkeypatch.setattr(start.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        start.typer,
        "echo",
        lambda message = "", **_kwargs: created.append(("echo", message)),
    )

    returned_base, server = start._start_studio_server(
        BASE,
        "owner/model-GGUF",
        start.LoadOptions(gguf_variant = "Q4_K_M", engram = "Q8_0"),
    )

    assert (returned_base, server.pid) == (BASE, 4321)
    assert (BASE, "sk-unsloth-early", "owner/model-GGUF", "Q4_K_M", "Q8_0", "created") in created
    assert created.count("poll") == 2
    assert created[-2:] == ["complete", "close"]
    assert not any(isinstance(event, tuple) and "server ready" in event[-1] for event in created)


def test_start_studio_server_follows_the_port_the_child_bound(monkeypatch, tmp_path):
    requests = {"occupant": [], "studio": []}

    def handler(name, status, body):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                requests[name].append(self.path)
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        return Handler

    occupant = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler("occupant", 404, b"{}"))
    studio = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), handler("studio", 200, b'{"status": "healthy"}')
    )
    for httpd in (occupant, studio):
        threading.Thread(target = httpd.serve_forever, daemon = True).start()
    requested_port, bound_port = occupant.server_address[1], studio.server_address[1]
    fake = SimpleNamespace(pid = 4242, poll = lambda: None)
    commands = []
    progress_bases = []

    def fake_popen(command, **kwargs):
        commands.append(command)
        kwargs["stdout"].write(
            f"UNSLOTH_START_PORT: {bound_port}\n"
            "UNSLOTH_START_API_KEY: sk-unsloth-early\n"
            "Model loaded: owner/model\n".encode()
        )
        kwargs["stdout"].flush()
        return fake

    class FakeProgress:
        downloaded_bytes = 0

        def __init__(self, base, *_args):
            progress_bases.append(base)

        def poll(self):
            pass

        def complete(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(start.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(start.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(start, "_ModelDownloadProgress", FakeProgress)
    monkeypatch.setattr(start, "_SERVER_START_TIMEOUT_S", 5)
    try:
        base, server = start._start_studio_server(
            f"http://127.0.0.1:{requested_port}", "owner/model", start.LoadOptions()
        )
    finally:
        for httpd in (occupant, studio):
            httpd.shutdown()
            httpd.server_close()

    assert (base, server) == (f"http://127.0.0.1:{bound_port}", fake)
    assert commands[0][commands[0].index("-p") + 1] == str(requested_port)
    assert progress_bases == [base]
    assert requests == {"occupant": [], "studio": ["/api/health"]}


def test_start_studio_server_reads_the_port_the_child_reported_once(monkeypatch):
    class FakePopen:
        pid = 4321

        def poll(self):
            return None

    # 401 lines: the 400-line tail starts one line past the port.
    log = (
        "UNSLOTH_START_PORT: 8889\n"
        "UNSLOTH_START_API_KEY: sk-unsloth-early\n"
        + "loading tensors\n" * 398
        + "Model loaded: owner/model"
    )
    healthy = []
    progress_bases = []

    class FakeProgress:
        downloaded_bytes = 0

        def __init__(self, base, *_args):
            progress_bases.append(base)

        def poll(self):
            pass

        def complete(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(start.subprocess, "Popen", lambda *a, **k: FakePopen())
    monkeypatch.setattr(start, "_studio_healthy", lambda base, **_k: healthy.append(base) or True)
    monkeypatch.setattr(start, "_read_log", lambda _path: log)
    monkeypatch.setattr(start, "_log_tail", lambda *a, **k: "\n".join(log.splitlines()[-400:]))
    monkeypatch.setattr(start, "_ModelDownloadProgress", FakeProgress)
    monkeypatch.setattr(start.time, "sleep", lambda _s: None)

    base, _server = start._start_studio_server(BASE, "owner/model", start.LoadOptions())

    tail = "\n".join(log.splitlines()[-400:])
    assert start._START_API_KEY_PREFIX in tail and start._START_PORT_PREFIX not in tail
    assert base == "http://127.0.0.1:8889"
    assert progress_bases == [base]
    assert healthy == [base]


def _start_with_scripted_child(
    monkeypatch,
    tmp_path,
    script,
    healthy = True,
):
    clock = SimpleNamespace(now = 0.0)
    events = SimpleNamespace(clock = clock, polls = [], health = [], exit_code = None)
    log_path = tmp_path / f"unsloth-start-server-{os.getpid()}.log"
    pending = sorted(script.items())

    def sleep(seconds):
        clock.now += seconds
        while pending and pending[0][0] <= clock.now + 1e-9:
            _at, event = pending.pop(0)
            if isinstance(event, int):
                events.exit_code = event
            else:
                with open(log_path, "ab") as log:
                    log.write(event)

    class FakeProgress:
        downloaded_bytes = 0

        def __init__(self, _base, key, *_args):
            events.key = key

        def poll(self):
            events.polls.append(clock.now)

        def complete(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(start.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(
        start.subprocess,
        "Popen",
        lambda *a, **k: SimpleNamespace(pid = 4242, poll = lambda: events.exit_code),
    )
    monkeypatch.setattr(start, "_shutdown_server", lambda _server: None)
    monkeypatch.setattr(
        start, "_studio_healthy", lambda _b: events.health.append(clock.now) or healthy
    )
    monkeypatch.setattr(start, "_ModelDownloadProgress", FakeProgress)
    monkeypatch.setattr(
        start, "time", SimpleNamespace(monotonic = lambda: clock.now, sleep = sleep, time = time.time)
    )
    try:
        start._start_studio_server(BASE, "owner/model", start.LoadOptions())
    except typer.Exit:
        events.failed = True
    return events


def test_start_studio_server_returns_as_soon_as_the_model_is_loaded(monkeypatch, tmp_path):
    events = _start_with_scripted_child(
        monkeypatch,
        tmp_path,
        {
            2.1: b"UNSLOTH_START_API_KEY: sk-unsloth-ear",
            2.35: b"ly\n",
            2.7: b"Loading model...\n" * 1000,
            11.05: b"  Model loaded: owner/model\n",
        },
    )
    assert events.key == "sk-unsloth-early"
    assert events.clock.now == pytest.approx(11.1, abs = 0.11)
    assert len(events.health) == 1
    gaps = [b - a for a, b in zip(events.polls, events.polls[1:])]
    assert gaps[:-1] == pytest.approx([2.0] * (len(gaps) - 1), abs = 0.11)


def test_start_studio_server_reports_a_dead_child_at_once(monkeypatch, tmp_path, capsys):
    events = _start_with_scripted_child(
        monkeypatch, tmp_path, {0.45: b"boom: out of memory\n", 0.5: 1}
    )
    assert events.failed
    assert events.clock.now <= 0.6
    err = capsys.readouterr().err
    assert "The Unsloth server stopped before it was ready." in err
    assert "boom: out of memory" in err


@pytest.mark.parametrize("healthy", [True, False])
def test_start_studio_server_still_gives_up_without_progress(
    monkeypatch, tmp_path, capsys, healthy
):
    script = {1.0: b"UNSLOTH_START_API_KEY: sk-unsloth-early\n"}
    if not healthy:
        script[2.0] = b"Model loaded: owner/model\n"
    events = _start_with_scripted_child(monkeypatch, tmp_path, script, healthy = healthy)
    assert events.failed
    assert events.clock.now == pytest.approx(start._SERVER_START_TIMEOUT_S, abs = 2.1)
    assert "didn't become ready and made no progress for 900s" in capsys.readouterr().err


def test_start_log_watch_reads_only_new_bytes_and_bounds_a_progress_line(tmp_path):
    log = tmp_path / "log"
    watch = start._StartLogWatch(log)
    assert not watch._marker_arrived()
    log.write_bytes(b"\r 10%|#" * 100_000)
    assert not watch._marker_arrived()
    assert len(watch._partial) <= 4096
    with open(log, "ab") as handle:
        handle.write(b"\nModel load")
        handle.flush()
        assert not watch._marker_arrived()
        handle.write(b"ed: m\n")
        handle.flush()
        assert watch._marker_arrived()
    assert not watch._marker_arrived()


@pytest.mark.parametrize(
    "probe, runner, output",
    [
        ("_codex_executable_version", "check_output", "codex-cli 0.150.0"),
        ("_opencode_version", "check_output", "1.18.2"),
        ("_claude_version", "run", "2.1.200 (Claude Code)"),
    ],
)
def test_agent_version_is_probed_once_until_the_executable_changes(
    monkeypatch, tmp_path, probe, runner, output
):
    executable = tmp_path / "agent"
    executable.write_text("one")
    answers = ["no version here"]
    spawned = []

    def spawn(command, **_kwargs):
        spawned.append(command)
        return SimpleNamespace(stdout = answers[-1]) if runner == "run" else answers[-1]

    monkeypatch.setattr(start.subprocess, runner, spawn)
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda _name: str(executable))
    args = () if probe == "_claude_version" else (str(executable),)
    version = lambda: getattr(start, probe)(*args)

    failed = version()
    assert failed in (None, (0,)) and version() == failed
    assert len(spawned) == 2
    answers.append(output)
    found = version()
    assert len(found) == 3 and version() == found
    assert len(spawned) == 3
    answers.append("9.9.9")
    executable.write_text("updated")
    assert version() == (9, 9, 9)
    assert len(spawned) == 4


@pytest.mark.skipif(os.name == "nt", reason = "symlinks need a privilege on Windows")
def test_agents_sharing_one_shim_keep_their_own_versions(monkeypatch, tmp_path):
    shim = tmp_path / "volta-shim"
    shim.write_text("shim")
    for name in ("codex", "pi"):
        (tmp_path / name).symlink_to(shim)
    monkeypatch.setattr(
        start.subprocess,
        "check_output",
        lambda command, **_k: "0.150.0" if command[0].endswith("codex") else "0.84.0",
    )
    for _ in range(2):
        assert start._codex_executable_version(str(tmp_path / "codex")) == (0, 150, 0)
        assert start._codex_executable_version(str(tmp_path / "pi")) == (0, 84, 0)


def test_installing_an_agent_forgets_probed_versions(monkeypatch, tmp_path):
    executable = tmp_path / "codex"
    executable.write_text("shim")
    answers = ["0.130.0"]
    monkeypatch.setattr(start.subprocess, "check_output", lambda *a, **k: answers[-1])
    assert start._codex_executable_version(str(executable)) == (0, 130, 0)
    answers.append("0.150.0")
    monkeypatch.setattr(start.sys, "stdin", SimpleNamespace(isatty = lambda: True))
    monkeypatch.setattr(start.typer, "confirm", lambda *a, **k: True)
    monkeypatch.setattr(start, "_install_command", lambda hint: (["installer"], None))
    monkeypatch.setattr(start.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode = 0))
    monkeypatch.setattr(start.shutil, "which", lambda _name: str(executable))
    assert start._install_agent("codex", "npm install -g @openai/codex", update = True)
    assert start._codex_executable_version(str(executable)) == (0, 150, 0)


def test_load_model_with_progress_uses_selected_gguf_size(monkeypatch, capsys):
    release = start.threading.Event()
    calls = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        calls.append((method, url, payload))
        if url.endswith("/api/inference/load"):
            assert release.wait(timeout = 2)
            return {"model": "owner/model-GGUF"}
        if "/api/hub/gguf-variants?" in url:
            return {
                "default_variant": "Q8_0",
                "variants": [
                    {
                        "quant": "UD-Q4_K_XL",
                        "filename": "model-UD-Q4_K_XL.gguf",
                        "size_bytes": 4 * 1024**3,
                        "download_size_bytes": 4 * 1024**3,
                    }
                ],
            }
        if "/api/hub/gguf-download-progress?" in url:
            release.set()
            return {
                "downloaded_bytes": 2 * 1024**3,
                "expected_bytes": 4 * 1024**3,
                "progress": 0.5,
            }
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(start, "_http_json", http_json)
    monkeypatch.setattr(start, "_DOWNLOAD_POLL_INTERVAL_S", 0.001)
    result = start._load_model_with_progress(
        BASE,
        "sk-test",
        "owner/model-GGUF",
        start.LoadOptions(gguf_variant = "UD-Q4_K_XL", engram = "Q8_0"),
        {"model_path": "owner/model-GGUF", "gguf_variant": "UD-Q4_K_XL"},
    )

    assert result == {"model": "owner/model-GGUF"}
    output = capsys.readouterr().out
    assert "Downloading model" in output
    assert "100%" in output
    progress_url = next(url for method, url, _ in calls if "gguf-download-progress" in url)
    assert "variant=UD-Q4_K_XL" in progress_url
    assert f"expected_bytes={4 * 1024**3}" in progress_url
    assert "engram_precision=Q8_0" in progress_url


# /api/inference/load commits its 200 early and pads; a late failure travels as `_deferred_error`.

_DEFERRED_OOM = {
    "_deferred_error": {"status_code": 507, "detail": "CUDA out of memory"},
}


def _padded(body: dict) -> io.BytesIO:
    """A padded response body: keepalive spaces, then the JSON payload."""
    return io.BytesIO(b"   " + json.dumps(body).encode())


def test_http_json_reads_a_padded_success(monkeypatch):
    """Leading pad bytes are legal JSON, so a slow success is unchanged."""
    monkeypatch.setattr(
        start, "urlopen_no_redirect", lambda request, timeout: _padded({"status": "loaded"})
    )
    assert start._http_json("POST", f"{BASE}/api/inference/load", "sk-test") == {"status": "loaded"}


def test_http_json_raises_a_deferred_error_as_an_http_error(monkeypatch):
    monkeypatch.setattr(
        start, "urlopen_no_redirect", lambda request, timeout: _padded(_DEFERRED_OOM)
    )
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        start._http_json("POST", f"{BASE}/api/inference/load", "sk-test")
    assert excinfo.value.code == 507
    assert "CUDA out of memory" in str(excinfo.value)


def test_http_json_deferred_error_fails_like_an_http_failure(monkeypatch, capsys):
    monkeypatch.setattr(
        start, "urlopen_no_redirect", lambda request, timeout: _padded(_DEFERRED_OOM)
    )
    with pytest.raises(typer.Exit) as excinfo:
        start._http_json(
            "POST",
            f"{BASE}/api/inference/load",
            "sk-test",
            error = "Model load failed",
        )
    assert excinfo.value.exit_code == 1
    assert "Model load failed: CUDA out of memory" in capsys.readouterr().err


def test_load_model_with_progress_fails_on_a_deferred_error(monkeypatch):
    """The real /load caller: a late failure must not be returned as a result."""

    def urlopen(request, timeout):
        if request.full_url.endswith("/api/inference/load"):
            return _padded(_DEFERRED_OOM)
        raise urllib.error.HTTPError(request.full_url, 404, "not found", None, None)

    monkeypatch.setattr(start, "urlopen_no_redirect", urlopen)
    monkeypatch.setattr(start, "_DOWNLOAD_POLL_INTERVAL_S", 0.001)
    with pytest.raises(typer.Exit) as excinfo:
        start._load_model_with_progress(
            BASE,
            "sk-test",
            "owner/model-GGUF",
            start.LoadOptions(),
            {"model_path": "owner/model-GGUF"},
        )
    assert excinfo.value.exit_code == 1


@pytest.mark.parametrize(
    ("body", "what"),
    [
        (b"", "an empty body"),
        (b"   ", "pad bytes only"),
        (b'  {"status": "loa', "a payload cut in half"),
    ],
)
def test_load_model_with_progress_rejects_a_truncated_padded_body(monkeypatch, body, what):
    """A truncated padded load returns 200 with an empty body; _http_json would read it as {}, so reject."""

    def urlopen(request, timeout):
        if request.full_url.endswith("/api/inference/load"):
            return io.BytesIO(body)
        raise urllib.error.HTTPError(request.full_url, 404, "not found", None, None)

    monkeypatch.setattr(start, "urlopen_no_redirect", urlopen)
    monkeypatch.setattr(start, "_DOWNLOAD_POLL_INTERVAL_S", 0.001)
    with pytest.raises(RuntimeError) as excinfo:
        start._load_model_with_progress(
            BASE,
            "sk-test",
            "owner/model-GGUF",
            start.LoadOptions(),
            {"model_path": "owner/model-GGUF"},
        )
    assert "did not report completion" in str(excinfo.value), what
    assert "/api/inference/load" in str(excinfo.value)


def test_download_progress_ignores_fully_cached_bytes(capsys):
    display = start._DownloadProgressDisplay()
    display.update(
        {
            "downloaded_bytes": 4 * 1024**3,
            "completed_bytes": 4 * 1024**3,
            "expected_bytes": 4 * 1024**3,
            "progress": 0.99,
        }
    )
    display.close()

    assert capsys.readouterr().out == ""


def test_resolve_model_warns_on_same_repo_quant_switch(monkeypatch, capsys):
    models = [{"id": "owner/model-GGUF", "loaded": True}]

    def http_json(
        method,
        url,
        key,
        payload = None,
        timeout = 30,
        error = None,
    ):
        assert url.split("?")[0].endswith("/api/inference/status"), url
        return {"is_gguf": True, "gguf_variant": "Q4_K_M"}

    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(start, "_http_json", http_json)
    monkeypatch.setattr(
        start,
        "_load_model_with_progress",
        lambda base, key, model, load, payload: {"status": "loaded", "model": "owner/model-GGUF"},
    )

    start._resolve_model(BASE, "key", "owner/model-GGUF", start.LoadOptions(gguf_variant = "Q8_0"))

    out = capsys.readouterr().out
    assert (
        "Switching the Unsloth server from owner/model-GGUF:Q4_K_M to owner/model-GGUF:Q8_0." in out
    )
    assert "every attached session" in out


def test_resolve_model_same_quant_prints_no_switch_warning(monkeypatch, capsys):
    models = [{"id": "owner/model-GGUF", "loaded": True}]

    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: {"is_gguf": True, "gguf_variant": "Q8_0"},
    )
    monkeypatch.setattr(
        start,
        "_load_model_with_progress",
        lambda base, key, model, load, payload: {
            "status": "already_loaded",
            "model": "owner/model-GGUF",
        },
    )

    start._resolve_model(BASE, "key", "owner/model-GGUF", start.LoadOptions(gguf_variant = "Q8_0"))

    out = capsys.readouterr().out
    assert "Switching" not in out
    assert "Reusing loaded model: owner/model-GGUF:Q8_0" in out


def test_resolve_model_kept_model_at_its_quant_lets_the_server_dedupe(monkeypatch, capsys):
    models = [
        {"id": "unsloth/Qwen3-4B-GGUF", "loaded": True},
        {"id": "unsloth/Qwen3-1.7B-GGUF", "loaded": True},
    ]
    payloads = []

    def load(base, key, model, load, payload):
        payloads.append(payload)
        return {"status": "already_loaded", "model": model}

    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(start, "_http_json", lambda method, url, key, **_: _kept_model_status(url))
    monkeypatch.setattr(start, "_load_model_with_progress", load)

    start._resolve_model(
        BASE, "key", "unsloth/Qwen3-1.7B-GGUF", start.LoadOptions(gguf_variant = "Q8_0")
    )

    # The server alone knows whether a retry or a changed server setting needs a relaunch.
    assert payloads == [{"model_path": "unsloth/Qwen3-1.7B-GGUF", "gguf_variant": "Q8_0"}]
    out = capsys.readouterr().out
    assert "Switching" not in out
    assert "unloads" not in out
    assert "Reusing loaded model: unsloth/Qwen3-1.7B-GGUF:Q8_0" in out


def test_resolve_model_loads_a_kept_model_at_another_quant(monkeypatch, capsys):
    models = [
        {"id": "unsloth/Qwen3-4B-GGUF", "loaded": True},
        {"id": "unsloth/Qwen3-1.7B-GGUF", "loaded": True},
    ]
    payloads, gated = [], []

    def load(base, key, model, load, payload):
        payloads.append(payload)
        return {"status": "loaded", "model": model}

    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(start, "_http_json", lambda method, url, key, **_: _kept_model_status(url))
    monkeypatch.setattr(start, "_load_model_with_progress", load)

    start._resolve_model(
        BASE,
        "key",
        "unsloth/Qwen3-1.7B-GGUF",
        start.LoadOptions(gguf_variant = "Q4_K_M"),
        preload_check = lambda *args: gated.append(args),
    )

    assert payloads == [
        {
            "model_path": "unsloth/Qwen3-1.7B-GGUF",
            "gguf_variant": "Q4_K_M",
            "use_saved_settings": True,
        }
    ]
    assert gated, "the kept model is at Q8_0, so the Q4_K_M load must pass the preload gate"
    out = capsys.readouterr().out
    assert (
        "Switching the Unsloth server from unsloth/Qwen3-1.7B-GGUF:Q8_0 to "
        "unsloth/Qwen3-1.7B-GGUF:Q4_K_M." in out
    )
    assert "Qwen3-4B" not in out


def test_resolve_model_reloading_a_kept_model_does_not_announce_the_primary(monkeypatch, capsys):
    models = [
        {"id": "unsloth/Qwen3-4B-GGUF", "loaded": True},
        {"id": "unsloth/Qwen3-1.7B-GGUF", "loaded": True},
    ]
    payloads = []

    def load(base, key, model, load, payload):
        payloads.append(payload)
        return {"status": "loaded", "model": model}

    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(start, "_http_json", lambda method, url, key, **_: _kept_model_status(url))
    monkeypatch.setattr(start, "_load_model_with_progress", load)

    start._resolve_model(
        BASE, "key", "unsloth/Qwen3-1.7B-GGUF", start.LoadOptions(max_seq_length = 16384)
    )

    out = capsys.readouterr().out
    assert "Switching" not in out
    assert "Qwen3-4B" not in out
    assert "Applying new load settings to unsloth/Qwen3-1.7B-GGUF." in out
    assert payloads == [
        {"model_path": "unsloth/Qwen3-1.7B-GGUF", "gguf_variant": "Q8_0", "max_seq_length": 16384}
    ]


def test_resolve_model_kept_model_quant_and_context_warns_of_the_reload(monkeypatch, capsys):
    models = [
        {"id": "unsloth/Qwen3-4B-GGUF", "loaded": True},
        {"id": "unsloth/Qwen3-1.7B-GGUF", "loaded": True},
    ]
    payloads = []

    def load(base, key, model, load, payload):
        payloads.append(payload)
        return {"status": "loaded", "model": model}

    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(start, "_http_json", lambda method, url, key, **_: _kept_model_status(url))
    monkeypatch.setattr(start, "_load_model_with_progress", load)

    start._resolve_model(
        BASE,
        "key",
        "unsloth/Qwen3-1.7B-GGUF",
        start.LoadOptions(gguf_variant = "Q8_0", max_seq_length = 16384),
    )

    out = capsys.readouterr().out
    assert "Switching" not in out
    assert "Applying new load settings to unsloth/Qwen3-1.7B-GGUF." in out
    assert payloads == [
        {"model_path": "unsloth/Qwen3-1.7B-GGUF", "gguf_variant": "Q8_0", "max_seq_length": 16384}
    ]


@pytest.mark.parametrize(
    "pending",
    [
        {"spec_probe_retry_pending": True},
        {"audio_probe_pending": True},
        {"spec_fallback_reason": "drafter_not_found"},
    ],
)
def test_resolve_model_kept_model_with_a_pending_retry_still_loads(monkeypatch, pending):
    models = [
        {"id": "unsloth/Qwen3-4B-GGUF", "loaded": True},
        {"id": "unsloth/Qwen3-1.7B-GGUF", "loaded": True},
    ]
    payloads = []

    def status(url):
        return {**_kept_model_status(url), **pending}

    def load(base, key, model, load, payload):
        payloads.append(payload)
        return {"status": "loaded", "model": model}

    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(start, "_http_json", lambda method, url, key, **_: status(url))
    monkeypatch.setattr(start, "_load_model_with_progress", load)

    start._resolve_model(
        BASE, "key", "unsloth/Qwen3-1.7B-GGUF", start.LoadOptions(gguf_variant = "Q8_0")
    )

    assert payloads == [{"model_path": "unsloth/Qwen3-1.7B-GGUF", "gguf_variant": "Q8_0"}]


def test_resolve_model_kept_model_at_the_same_settings_does_not_warn(monkeypatch, capsys):
    models = [
        {"id": "unsloth/Qwen3-4B-GGUF", "loaded": True},
        {"id": "unsloth/Qwen3-1.7B-GGUF", "loaded": True},
    ]

    def status(url):
        return {**_kept_model_status(url), "requested_context_length": 16384}

    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(start, "_http_json", lambda method, url, key, **_: status(url))
    monkeypatch.setattr(
        start,
        "_load_model_with_progress",
        lambda *a, **k: {"status": "already_loaded", "model": "unsloth/Qwen3-1.7B-GGUF"},
    )

    start._resolve_model(
        BASE, "key", "unsloth/Qwen3-1.7B-GGUF", start.LoadOptions(max_seq_length = 16384)
    )

    out = capsys.readouterr().out
    assert "unloads" not in out
    assert "Reusing loaded model: unsloth/Qwen3-1.7B-GGUF" in out


def test_resolve_model_reload_option_keeps_the_running_quant(monkeypatch):
    models = [{"id": "owner/model-GGUF", "loaded": True}]
    payloads = []

    def load(base, key, model, load, payload):
        payloads.append(payload)
        return {"status": "loaded", "model": model}

    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(
        start, "_http_json", lambda *a, **k: {"is_gguf": True, "gguf_variant": "Q8_0"}
    )
    monkeypatch.setattr(start, "_load_model_with_progress", load)

    start._resolve_model(BASE, "key", "owner/model-GGUF", start.LoadOptions(max_seq_length = 8192))

    assert payloads == [
        {
            "model_path": "owner/model-GGUF",
            "gguf_variant": "Q8_0",
            "max_seq_length": 8192,
            "use_saved_settings": True,
        }
    ]


@pytest.mark.parametrize("requested", ["mlx-community/Qwen3-4B", None])
def test_resolve_model_reload_option_keeps_the_resident_mlx_folder(monkeypatch, requested):
    repo = "mlx-community/Qwen3-4B"
    models = [{"id": repo, "loaded": True}]
    payloads = []

    def load(base, key, model, load, payload):
        payloads.append(payload)
        return {"status": "loaded", "model": model}

    status = {
        "is_gguf": False,
        "is_mlx": True,
        "gguf_variant": "6-bit",
        "active_model": repo,
        "model_identifier": repo,
    }
    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(start, "_http_json", lambda *a, **k: status)
    monkeypatch.setattr(start, "_load_model_with_progress", load)

    start._resolve_model(BASE, "key", requested, start.LoadOptions(max_seq_length = 8192))

    assert [p.get("gguf_variant") for p in payloads] == ["6-bit"]


_VLLM_FP8 = {"engine": "vllm", "engine_precision": "fp8", "engine_parallelism": "tensor"}


@pytest.mark.parametrize(
    "status, load, differs",
    [
        ({"requested_gpu_ids": [1]}, dict(gpus = "1"), False),
        ({"requested_gpu_ids": [0, 1]}, dict(gpus = "1"), True),
        ({"requested_gpu_ids": [1]}, dict(supplied = frozenset({"gpus"})), True),
        ({"requested_parallel_slots": 2}, dict(parallel = 2), False),
        ({"requested_parallel_slots": 4}, dict(parallel = 2), True),
        ({"speculative_type": "ngram"}, dict(speculative_type = "ngram"), False),
        ({"speculative_type": "auto"}, dict(speculative_type = "ngram"), True),
        ({"spec_draft_n_max": 8}, dict(spec_draft_n_max = 8), False),
        ({"spec_draft_n_max": 2}, dict(spec_draft_n_max = 8), True),
        ({"speculative_type": "ngram"}, dict(spec_draft_n_max = 8), True),
        ({"is_mlx": True, "speculative_type": "mtp"}, dict(speculative_type = "mtp+ngram"), True),
        ({"engram_precision": "Q8_0"}, dict(engram = "q8_0"), False),
        ({"engram_precision": None}, dict(engram = "Q8_0"), True),
        (_VLLM_FP8, dict(engine = "vllm", engine_precision = "fp8"), False),
        (_VLLM_FP8, dict(engine = "vllm"), True),
        ({"engine": "auto", "is_gguf": True}, dict(engine = "auto"), False),
        ({"engine": "vllm"}, dict(engine = "auto"), True),
        ({"engine": "auto"}, dict(engine = "sglang"), True),
        ({"engine": "vllm", "engine_precision": "auto"}, dict(engine_precision = "fp8"), False),
    ],
)
def test_load_settings_differ_compares_run_load_options(status, load, differs):
    status = {"is_gguf": False, "active_model": "m", **status}
    load = start.LoadOptions(**load)
    assert start._load_settings_differ(status, load, load.overrides()) is differs


def test_an_unchanged_mlx_folder_is_not_a_settings_change():
    status = {"is_gguf": False, "is_mlx": True, "gguf_variant": "6-bit"}
    assert not start._load_settings_differ(
        status, start.LoadOptions(gguf_variant = "6-bit"), frozenset({"gguf_variant"})
    )
    assert start._load_settings_differ(
        status, start.LoadOptions(gguf_variant = "8bit"), frozenset({"gguf_variant"})
    )
    assert start._load_settings_differ(
        status, start.LoadOptions(gguf_variant = "6-BIT"), frozenset({"gguf_variant"})
    )
    assert start._resident_serves_variant(status, "6-bit")
    assert not start._resident_serves_variant(status, "6-BIT")
    assert start._resident_serves_variant({"is_gguf": True, "gguf_variant": "Q8_0"}, "q8_0")


def test_resolve_model_refused_load_reports_survivor(monkeypatch, capsys):
    models = [{"id": "owner/model-GGUF", "loaded": True}]

    def http_json(
        method,
        url,
        key,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": True, "gguf_variant": "Q4_K_M"}
        assert url.endswith("/api/inference/loaded-models"), url
        return {"data": models}

    def refuse_load(base, key, model, load, payload):
        typer.echo("Model load failed: GGUF variant 'NOPE_Q9' not found", err = True)
        raise typer.Exit(code = 1)

    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(start, "_http_json", http_json)
    monkeypatch.setattr(start, "_load_model_with_progress", refuse_load)

    with pytest.raises(typer.Exit):
        start._resolve_model(
            BASE, "key", "owner/model-GGUF", start.LoadOptions(gguf_variant = "NOPE_Q9")
        )

    captured = capsys.readouterr()
    assert "This unloads the current model" in captured.out
    assert "Nothing was unloaded; owner/model-GGUF is still serving." in captured.err


def _other_account_studio(
    monkeypatch,
    capsys,
    load_status = "loaded",
):
    state = {"models": [], "loads": []}

    def http_json(
        method,
        url,
        key,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.endswith("/api/inference/loaded-models"):
            return {"object": "list", "data": state["models"]}
        assert url.split("?")[0].endswith("/api/inference/status"), url
        if state["models"]:
            return {"is_gguf": True, "active_model": "owner/model-GGUF", "gguf_variant": "Q4_K_M"}
        return {"loaded": [], "loading": [], "yours": False}

    def load_model(base, key, model, load, payload):
        state["loads"].append((payload, capsys.readouterr().out))
        state["models"] = [{"id": model, "loaded": True}]
        return {"status": load_status, "model": model}

    monkeypatch.setattr(start, "_http_json", http_json)
    monkeypatch.setattr(start, "_load_model_with_progress", load_model)
    return state


@pytest.mark.parametrize(
    "load",
    [start.LoadOptions(), start.LoadOptions(max_seq_length = 4096)],
    ids = ["no-settings", "settings-only"],
)
def test_resolve_model_says_another_account_holds_the_resident(monkeypatch, capsys, load):
    state = _other_account_studio(monkeypatch, capsys)

    with pytest.raises(typer.Exit):
        start._resolve_model(BASE, "key", None, load)

    err = capsys.readouterr().err
    assert "belongs to another account" in err
    assert "No model is loaded" not in err and "No chat model" not in err
    assert state["loads"] == []


def test_resolve_model_warns_before_replacing_another_accounts_resident(monkeypatch, capsys):
    state = _other_account_studio(monkeypatch, capsys)

    start._resolve_model(BASE, "key", "owner/model-GGUF")

    [(payload, before_load)] = state["loads"]
    assert payload == {"model_path": "owner/model-GGUF", "use_saved_settings": True}
    assert "from another account's model to owner/model-GGUF." in before_load
    assert "unloads it for every attached session" in before_load


def test_resolve_model_exact_match_shares_another_accounts_resident(monkeypatch, capsys):
    state = _other_account_studio(monkeypatch, capsys, load_status = "already_loaded")

    entry = start._resolve_model(
        BASE, "key", "owner/model-GGUF", start.LoadOptions(gguf_variant = "Q4_K_M")
    )

    assert entry["id"] == "owner/model-GGUF"
    assert state["loads"][0][0]["gguf_variant"] == "Q4_K_M"
    assert "Reusing loaded model: owner/model-GGUF:Q4_K_M" in capsys.readouterr().out


def test_resolve_model_interrupt_skips_survivor_probe(monkeypatch, capsys):
    models = [{"id": "owner/model-GGUF", "loaded": True}]
    probes = []

    def http_json(
        method,
        url,
        key,
        payload = None,
        timeout = 30,
        error = None,
    ):
        return {"is_gguf": True, "gguf_variant": "Q4_K_M"}

    def interrupted_load(base, key, model, load, payload):
        raise KeyboardInterrupt

    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(start, "_http_json", http_json)
    monkeypatch.setattr(start, "_load_model_with_progress", interrupted_load)
    monkeypatch.setattr(
        start, "_model_still_loaded", lambda base, key, model_id: probes.append(model_id) or True
    )

    with pytest.raises(KeyboardInterrupt):
        start._resolve_model(
            BASE, "key", "owner/model-GGUF", start.LoadOptions(gguf_variant = "Q8_0")
        )

    assert probes == []
    assert "Nothing was unloaded" not in capsys.readouterr().err


def test_resolve_model_failed_load_stays_quiet_when_model_gone(monkeypatch, capsys):
    models = [{"id": "owner/model-GGUF", "loaded": True}]

    def http_json(
        method,
        url,
        key,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": True, "gguf_variant": "Q4_K_M"}
        assert url.endswith("/api/inference/loaded-models"), url
        return {"data": []}

    def failing_load(base, key, model, load, payload):
        raise typer.Exit(code = 1)

    monkeypatch.setattr(start, "_loaded_models", lambda base, key: models)
    monkeypatch.setattr(start, "_http_json", http_json)
    monkeypatch.setattr(start, "_load_model_with_progress", failing_load)

    with pytest.raises(typer.Exit):
        start._resolve_model(
            BASE, "key", "owner/model-GGUF", start.LoadOptions(gguf_variant = "Q8_0")
        )

    assert "Nothing was unloaded" not in capsys.readouterr().err


def test_auto_serves_when_no_server_then_keeps_server(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    started = {}
    fake = SimpleNamespace(pid = 999, poll = lambda: None)

    def fake_start(
        base,
        model,
        load,
        server_options = None,
    ):
        started.update(base = base, model = model, load = load)
        start._auto_served_server = fake
        return base, fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(
        start, "_shutdown_server", lambda server: started.__setitem__("down", server)
    )
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start.subprocess, "run", lambda command, env: SimpleNamespace(returncode = 0))

    result = CliRunner().invoke(
        start.start_app, ["claude", "--model", "unsloth/Qwen3-1.7B-GGUF:UD-Q4_K_XL"]
    )
    assert result.exit_code == 0, result.output
    assert started["model"] == "unsloth/Qwen3-1.7B-GGUF"
    assert started["load"].gguf_variant == "UD-Q4_K_XL"
    assert started["base"] == BASE
    assert "down" not in started
    assert start._auto_served_server is None
    assert "is still running" in result.output
    assert "unsloth studio stop" in result.output


def test_auto_served_session_uses_the_port_the_server_bound(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    bound = "http://127.0.0.1:8889"
    fake = SimpleNamespace(pid = 999, poll = lambda: None)
    launched = {}

    def fake_start(*_args):
        start._auto_served_server = fake
        return bound, fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(start, "_launch", lambda command, env, **_kwargs: launched.update(env) or 0)

    result = CliRunner().invoke(start.start_app, ["claude", "--model", "unsloth/Qwen3-1.7B-GGUF"])

    assert result.exit_code == 0, result.output
    assert f"Unsloth ready at {bound} " in result.output
    assert launched["ANTHROPIC_BASE_URL"] == bound
    assert fake_studio and all(
        url.startswith(f"{bound}/") for _method, url, _payload in fake_studio
    )


def test_auto_served_agent_launch_failure_stops_server(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    stopped = []
    fake = SimpleNamespace(pid = 999, poll = lambda: None)

    def fake_start(*_args):
        start._auto_served_server = fake
        return _args[0], fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(start, "_shutdown_server", stopped.append)
    monkeypatch.setattr(
        start,
        "_launch",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("agent launch failed")),
    )

    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--model", "unsloth/Qwen3-1.7B-GGUF"],
    )

    assert result.exit_code == 1
    assert stopped == [fake]
    assert "is still running" not in result.output


def test_auto_served_server_exit_is_not_reported_as_running(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    fake = SimpleNamespace(pid = 999, poll = lambda: 1)

    def fake_start(*_args):
        start._auto_served_server = fake
        return _args[0], fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(start, "_launch", lambda *a, **k: 0)

    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--model", "unsloth/Qwen3-1.7B-GGUF"],
    )

    assert result.exit_code == 0, result.output
    assert "stopped during the session" in result.output
    assert "is still running" not in result.output


def test_attached_server_prints_stop_hint_after_agent_exits(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start, "_claude_flags", lambda *a, **k: [])
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda command, env: SimpleNamespace(returncode = 0),
    )

    result = CliRunner().invoke(start.start_app, ["claude"])

    assert result.exit_code == 0, result.output
    assert f"Unsloth ready at {BASE} · model {MODEL['id']}\n" in result.output
    assert f"Unsloth is still running at {BASE}." in result.output
    assert "Stop it with: unsloth studio stop\n" in result.output


def test_no_launch_recipe_does_not_print_stop_hint(fake_studio):
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "is still running" not in result.output


def test_nonzero_agent_exit_notes_code_before_stop_hint(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start, "_claude_flags", lambda *a, **k: [])
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda command, env: SimpleNamespace(returncode = 3),
    )

    result = CliRunner().invoke(start.start_app, ["claude"])

    assert result.exit_code == 3
    assert "The agent exited with code 3." in result.output
    assert f"Unsloth is still running at {BASE}." in result.output


def test_redacted_log_tail_strips_minted_keys(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(
        "booting\nUNSLOTH_START_API_KEY: sk-unsloth-feedfacefeedface\nerror: load failed\n",
        encoding = "utf-8",
    )

    tail = start._redacted_log_tail(log)

    assert "sk-unsloth-feedfacefeedface" not in tail
    assert "sk-unsloth-[redacted]" in tail
    assert "error: load failed" in tail


def test_startup_failure_output_redacts_minted_key(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(start.tempfile, "gettempdir", lambda: str(tmp_path))
    fake = SimpleNamespace(pid = 4242, poll = lambda: 1)

    def fake_popen(command, **kwargs):
        kwargs["stdout"].write(b"UNSLOTH_START_API_KEY: sk-unsloth-secretsecret\nload failed\n")
        kwargs["stdout"].flush()
        return fake

    monkeypatch.setattr(start.subprocess, "Popen", fake_popen)

    with pytest.raises(start.typer.Exit):
        start._start_studio_server(BASE, "owner/model-GGUF", start.LoadOptions())

    err = capsys.readouterr().err
    assert "stopped before it was ready" in err
    assert "sk-unsloth-secretsecret" not in err
    assert "sk-unsloth-[redacted]" in err


def test_codex_preflight_failure_tears_down_auto_served(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: None)
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    started = {}
    fake = SimpleNamespace(pid = 999, poll = lambda: None)

    def fake_start(
        base,
        model,
        load,
        server_options = None,
    ):
        started.update(base = base, model = model)
        start._auto_served_server = fake
        return base, fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(
        start, "_shutdown_server", lambda server: started.__setitem__("down", server)
    )
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": False, "model_identifier": "transformers-model"}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(
        start.start_app, ["codex", "--model", "unsloth/Qwen3-1.7B", "--launch"]
    )
    assert result.exit_code != 0, result.output
    assert "GGUF" in result.output
    assert started.get("down") is fake


def test_no_serve_preserves_error(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    started = {"called": False}
    monkeypatch.setattr(
        start, "_start_studio_server", lambda *a, **k: started.__setitem__("called", True)
    )
    result = CliRunner().invoke(
        start.start_app, ["claude", "--model", "unsloth/Qwen3-1.7B-GGUF", "--no-serve"]
    )
    assert result.exit_code == 1
    assert "No running Unsloth server" in result.output
    assert started["called"] is False


def test_no_launch_never_serves(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    started = {"called": False}
    monkeypatch.setattr(
        start, "_start_studio_server", lambda *a, **k: started.__setitem__("called", True)
    )
    result = CliRunner().invoke(
        start.start_app, ["claude", "--model", "unsloth/Qwen3-1.7B-GGUF", "--no-launch"]
    )
    assert result.exit_code == 1
    assert "No running Unsloth server" in result.output
    assert started["called"] is False


def test_no_server_no_model_hints_model_flag(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    result = CliRunner().invoke(start.start_app, ["claude"])
    assert result.exit_code == 1
    assert "--model" in result.output


@pytest.mark.parametrize(
    "base, expected",
    [
        ("http://127.0.0.1", "http://127.0.0.1:8888"),
        ("http://127.0.0.1:8888", "http://127.0.0.1:8888"),
        ("http://127.0.0.1:9000", "http://127.0.0.1:9000"),
        ("http://localhost", "http://localhost:8888"),
        ("http://[::1]", "http://[::1]:8888"),
        ("http://[::1]:8888", "http://[::1]:8888"),
        ("http://127.0.0.1:8888/studio", "http://127.0.0.1:8888"),
        ("http://127.0.0.1/studio", "http://127.0.0.1:8888"),
    ],
)
def test_effective_base(base, expected):
    assert start._effective_base(base) == expected


def test_auto_serve_normalizes_portless_url(fake_studio, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", "http://127.0.0.1")
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    started = {}
    fake = SimpleNamespace(pid = 999, poll = lambda: None)

    def fake_start(
        base,
        model,
        load,
        server_options = None,
    ):
        started["base"] = base
        start._auto_served_server = fake
        return base, fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(start, "_shutdown_server", lambda server: None)
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start.subprocess, "run", lambda command, env: SimpleNamespace(returncode = 0))

    result = CliRunner().invoke(start.start_app, ["claude", "--model", "unsloth/Qwen3-1.7B-GGUF"])
    assert result.exit_code == 0, result.output
    assert started["base"] == "http://127.0.0.1:8888"


def test_connect_explicit_api_key_skips_mint(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--api-key", "sk-unsloth-deadbeefdeadbeef"],
    )
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "ANTHROPIC_AUTH_TOKEN", "sk-unsloth-deadbeefdeadbeef")
    assert not any(c[1].endswith("/api/auth/api-keys") for c in fake_studio)


@pytest.mark.parametrize("args", [[], ["gateway", "run"]])
def test_openclaw_subagent_overlays_parent_without_switching_it(
    fake_studio, tmp_path, monkeypatch, args
):
    parent = tmp_path / "cloud.json"
    original = '{"agents":{"defaults":{"model":{"primary":"cloud/main"}}}}'
    parent.write_text(original)
    monkeypatch.setenv("OPENCLAW_CONFIG_PATH", str(parent))
    monkeypatch.setenv("OPENAI_API_KEY", "parent-only")
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/openclaw")
    captured = _capture_launch(monkeypatch, ["openclaw", "--as-subagent", "--persist", *args])
    env = captured["env"]
    assert captured["command"][-2:] == (args or ["tui", "--local"])
    assert env["OPENAI_API_KEY"] == "parent-only" and parent.read_text() == original
    overlay = json.loads(Path(env["OPENCLAW_CONFIG_PATH"]).read_text())
    assert overlay["$include"] == str(parent)
    assert str(parent.parent) in env["OPENCLAW_INCLUDE_ROOTS"].split(os.pathsep)
    provider = overlay["models"]["providers"]["unsloth-local"]
    assert provider["apiKey"] == "${UNSLOTH_SUBAGENT_KEY}"
    assert provider["models"][0]["contextWindow"] == MODEL["context_length"]
    defaults = overlay["agents"]["defaults"]
    assert "model" not in defaults
    assert defaults["subagents"]["model"] == "unsloth-local/" + provider["models"][0]["id"]


@pytest.mark.parametrize(
    "policy, tools", [("research-only", {"allow": ["read", "ls"]}), ("no-files", {"deny": ["*"]})]
)
def test_openclaw_worker_policy(fake_studio, tmp_path, monkeypatch, policy, tools):
    parent = tmp_path / "parent.json"
    parent.write_text("{}")
    monkeypatch.setenv("OPENCLAW_CONFIG_PATH", str(parent))
    result = CliRunner().invoke(
        start.start_app,
        ["openclaw", "--as-subagent", "--no-launch", "--subagent-policy", policy, "gateway", "run"],
    )
    assert result.exit_code == 0, result.output
    path = tmp_path / "agents" / "openclaw-subagent" / "openclaw.json"
    assert json.loads(path.read_text())["tools"] == {"subagents": {"tools": tools}}


def test_write_openclaw_config_fresh(tmp_path):
    path = tmp_path / "openclaw.json"
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path)
    config = json.loads(path.read_text())
    provider = config["models"]["providers"]["unsloth"]
    assert provider["baseUrl"] == f"{BASE}/v1"
    assert provider["apiKey"] == "sk-unsloth-abc"
    assert provider["api"] == "openai-completions"
    assert provider["models"] == [
        {
            "id": MODEL["id"],
            "name": MODEL["id"],
            "contextWindow": MODEL["context_length"],
            "maxTokens": 32000,
        }
    ]
    assert config["agents"]["defaults"]["model"]["primary"] == f"unsloth/{MODEL['id']}"
    assert config["agents"]["defaults"]["workspace"] == str(tmp_path / "workspace")
    assert (tmp_path / "workspace").is_dir()
    assert config["gateway"]["mode"] == "local"
    assert config["gateway"]["auth"]["mode"] == "none"
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("window, expected", [(32_768, 8_192), (131_072, 32_000)])
def test_openclaw_output_limit_follows_the_context(tmp_path, window, expected):
    path = tmp_path / "openclaw.json"
    start.write_openclaw_config(BASE, "sk-unsloth-abc", {**MODEL, "context_length": window}, path)
    model = json.loads(path.read_text())["models"]["providers"]["unsloth"]["models"][0]
    assert model["maxTokens"] == expected


@pytest.mark.parametrize("max_tokens, expected", [("40000", 40000), ("200000", 65536)])
def test_connect_openclaw_max_tokens(fake_studio, tmp_path, max_tokens, expected):
    result = CliRunner().invoke(
        start.start_app, ["openclaw", "--no-launch", "--max-tokens", max_tokens]
    )
    assert result.exit_code == 0, result.output
    assert "--max-tokens" not in _launch_command(result.output)
    config = json.loads((tmp_path / "agents" / "openclaw" / "openclaw.json").read_text())
    assert config["models"]["providers"]["unsloth"]["models"][0]["maxTokens"] == expected


def test_write_openclaw_config_clears_per_agent_path_overrides(tmp_path):
    path = tmp_path / "openclaw.json"
    path.write_text(
        json.dumps(
            {
                "agents": {
                    "defaults": {"workspace": "/old/default"},
                    "list": [
                        {
                            "id": "main",
                            "default": True,
                            "workspace": "/old/main-workspace",
                            "agentDir": "/old/main-agent",
                            "model": "keep/me",
                        },
                        {
                            "id": "reviewer",
                            "workspace": "/old/reviewer-workspace",
                            "agentDir": "/old/reviewer-agent",
                        },
                    ],
                }
            }
        )
    )

    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path)

    agents = json.loads(path.read_text())["agents"]
    assert agents["defaults"]["workspace"] == str(tmp_path / "workspace")
    assert agents["list"] == [
        {"id": "main", "default": True, "model": "keep/me"},
        {"id": "reviewer"},
    ]


def test_write_openclaw_config_points_a_legacy_agent_list_at_openclaw_doctor(tmp_path, capsys):
    path = tmp_path / "openclaw.json"
    path.write_text(json.dumps({"agents": {"list": [{"id": "main"}]}}))

    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path)

    captured = capsys.readouterr()
    # stderr, so the copy-paste launch recipe on stdout stays clean.
    assert "legacy agents.list" in captured.err
    assert "openclaw doctor --fix" in captured.err
    assert "legacy agents.list" not in captured.out


def test_openclaw_doctor_command_matches_the_shell(tmp_path):
    path = tmp_path / "with space" / "openclaw.json"
    posix = start._openclaw_doctor_command(path, windows = False)
    assert posix.startswith("OPENCLAW_CONFIG_PATH=")
    assert shlex.split(posix)[:2] == [
        f"OPENCLAW_CONFIG_PATH={path}",
        f"OPENCLAW_STATE_DIR={path.parent}",
    ]
    assert posix.endswith(" openclaw doctor --fix")
    windows = start._openclaw_doctor_command(path, windows = True)
    assert windows.startswith(f'$env:OPENCLAW_CONFIG_PATH = "{path}"; ')
    assert f'$env:OPENCLAW_STATE_DIR = "{path.parent}"; openclaw doctor --fix' in windows
    assert "OPENCLAW_CONFIG_PATH=" not in windows


def test_write_openclaw_config_clears_per_agent_path_overrides_in_keyed_entries(tmp_path):
    # OpenClaw 2026.10.1 moved agents.list to agents.entries keyed by agent id.
    path = tmp_path / "openclaw.json"
    path.write_text(
        json.dumps(
            {
                "agents": {
                    "defaults": {"workspace": "/old/default"},
                    "entries": {
                        "main": {
                            "workspace": "/old/main-workspace",
                            "agentDir": "/old/main-agent",
                            "model": "keep/me",
                        },
                        "reviewer": {"workspace": "/old/reviewer-workspace"},
                    },
                }
            }
        )
    )

    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path)

    agents = json.loads(path.read_text())["agents"]
    assert agents["defaults"]["workspace"] == str(tmp_path / "workspace")
    assert agents["entries"] == {"main": {"model": "keep/me"}, "reviewer": {}}
    assert "list" not in agents


def test_write_openclaw_config_preserves_and_idempotent(tmp_path):
    path = tmp_path / "openclaw.json"
    path.write_text(
        json.dumps(
            {
                "theme": "dark",
                "agents": {"defaults": {"temperature": 0.5}},
                "models": {"mode": "replace", "providers": {"openrouter": {"baseUrl": "x"}}},
            }
        )
    )
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path)
    config = json.loads(path.read_text())
    assert config["theme"] == "dark"
    assert config["agents"]["defaults"]["temperature"] == 0.5
    assert config["agents"]["defaults"]["model"]["primary"] == f"unsloth/{MODEL['id']}"
    assert config["models"]["mode"] == "replace"
    assert config["models"]["providers"]["openrouter"]["baseUrl"] == "x"
    assert config["models"]["providers"]["unsloth"]["baseUrl"] == f"{BASE}/v1"
    before = path.read_text()
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path)
    assert path.read_text() == before


def test_write_openclaw_config_corrupt_left_alone(tmp_path, capsys):
    path = tmp_path / "openclaw.json"
    path.write_text("{not json")
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path)
    assert path.read_text() == "{not json"
    assert "couldn't parse" in capsys.readouterr().err


@pytest.mark.parametrize("window", [8192, 16384])
def test_openclaw_warns_if_the_initial_prompt_may_not_fit(fake_studio, tmp_path, window):
    fake_studio.state["models"] = [dict(MODEL, context_length = window)]
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert ("OpenClaw's initial prompt" in result.output) == (window < 16384)
    path = tmp_path / "agents" / "openclaw" / "openclaw.json"
    provider = json.loads(path.read_text(encoding = "utf-8"))["models"]["providers"]["unsloth"]
    assert provider["models"][0]["contextWindow"] == window


def test_connect_openclaw_no_launch(fake_studio, tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "openclaw" in result.output
    config_path = tmp_path / "agents" / "openclaw" / "openclaw.json"
    _assert_env_set(result.output, "OPENCLAW_CONFIG_PATH", str(config_path))
    _assert_env_set(result.output, "OPENCLAW_STATE_DIR", str(tmp_path / "agents" / "openclaw"))
    for name in start._OPENCLAW_ENV_UNSET:
        _assert_env_unset(result.output, name)
    config = json.loads(config_path.read_text())
    assert config["models"]["providers"]["unsloth"]["apiKey"] == "sk-unsloth-feedfacefeedface"
    assert config["agents"]["defaults"]["model"]["primary"] == f"unsloth/{MODEL['id']}"
    assert config["agents"]["defaults"]["skipBootstrap"] is True
    assert config["agents"]["defaults"]["workspace"] == "${OPENCLAW_WORKSPACE_DIR}"
    assert config["memory"]["search"] == {
        "provider": "openai-compatible",
        "model": "unsloth/bge-small-en-v1.5",
        "fallback": "none",
        "remote": {"baseUrl": f"{BASE}/v1", "apiKey": "sk-unsloth-feedfacefeedface"},
    }
    _assert_env_cwd(result.output, "OPENCLAW_WORKSPACE_DIR")
    assert _launch_command(result.output) == ["openclaw", "tui", "--local"]


@pytest.mark.skipif(os.name == "nt", reason = "WSL scenario")
def test_connect_openclaw_wsl_windows_shim_translates_live_workspace(
    fake_studio, tmp_path, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setattr(
        start.shutil, "which", lambda _: "/mnt/c/Users/x/AppData/Roaming/npm/openclaw"
    )
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])

    assert result.exit_code == 0, result.output
    config_path = tmp_path / "agents" / "openclaw" / "openclaw.json"
    config = json.loads(config_path.read_text())
    assert config["agents"]["defaults"]["workspace"] == "${OPENCLAW_WORKSPACE_DIR}"
    _assert_env_cwd(result.output, "OPENCLAW_WORKSPACE_DIR")
    assert "OPENCLAW_WORKSPACE_DIR/p" in result.output
    assert "PWD/p" in result.output
    assert not (config_path.parent / "workspace").exists()


def test_connect_openclaw_saved_recipe_workspace_is_not_clobbered(
    fake_studio, tmp_path, monkeypatch
):
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    project_a.mkdir()
    project_b.mkdir()

    monkeypatch.chdir(project_a)
    recipe_a = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    monkeypatch.chdir(project_b)
    recipe_b = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])

    assert recipe_a.exit_code == 0, recipe_a.output
    assert recipe_b.exit_code == 0, recipe_b.output
    config_path = tmp_path / "agents" / "openclaw" / "openclaw.json"
    config = json.loads(config_path.read_text())
    assert config["agents"]["defaults"]["workspace"] == "${OPENCLAW_WORKSPACE_DIR}"
    _assert_env_cwd(recipe_a.output, "OPENCLAW_WORKSPACE_DIR")
    _assert_env_cwd(recipe_b.output, "OPENCLAW_WORKSPACE_DIR")
    assert str(project_a) not in recipe_a.output
    assert str(project_b) not in recipe_b.output


def test_connect_openclaw_no_launch_keeps_explicit_subcommand(fake_studio):
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch", "crestodian"])
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["openclaw", "crestodian"]


def test_connect_openclaw_no_launch_passes_global_flags_through(fake_studio):
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch", "--profile", "test"])
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["openclaw", "--profile", "test"]


def test_connect_openclaw_no_launch_keeps_explicit_tui(fake_studio):
    result = CliRunner().invoke(
        start.start_app, ["openclaw", "--no-launch", "tui", "--message", "hi"]
    )
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["openclaw", "tui", "--message", "hi"]


def test_write_opencode_config_fresh(tmp_path):
    path = tmp_path / "opencode.json"
    start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path)
    config = json.loads(path.read_text())
    provider = config["provider"][start._OPENCODE_PROVIDER]
    assert provider["npm"] == "@ai-sdk/openai-compatible"
    assert provider["options"] == {"baseURL": f"{BASE}/v1", "apiKey": "sk-unsloth-abc"}
    assert provider["models"] == {
        MODEL["id"]: {
            "name": MODEL["id"],
            "limit": {"context": 131072, "input": 131072, "output": 32_000},
        }
    }
    assert config["model"] == f"{start._OPENCODE_PROVIDER}/{MODEL['id']}"
    assert "disabled_providers" not in config
    assert config["compaction"] == {"auto": True, "reserved": 131072 // 10}


@pytest.mark.parametrize(
    "window, max_tokens, expected",
    [
        (16_384, None, 4_096),
        (32_768, None, 8_192),
        (131_072, None, 32_000),
        (143_616, None, 32_000),
        (143_616, 65_536, 65_536),
        (143_616, 200_000, 71_808),
        (32_768, 4_000, 4_000),
    ],
)
def test_opencode_output_limit(window, max_tokens, expected):
    assert start.opencode_output_limit(window, max_tokens) == expected


def test_opencode_max_tokens_sets_limit_and_raises_opencode_ceiling(fake_studio, tmp_path):
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--no-launch", "--max-tokens", "65536"]
    )
    assert result.exit_code == 0, result.output
    config_path = tmp_path / "agents" / "opencode" / "opencode.json"
    config = json.loads(config_path.read_text())
    limit = config["provider"][start._OPENCODE_PROVIDER]["models"][MODEL["id"]]["limit"]
    assert limit == {"context": 131072, "input": 131072, "output": 65536}
    _assert_env_set(result.output, "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", "65536")


def test_opencode_limit_input_keeps_compaction_off_the_output_limit(tmp_path):
    path = tmp_path / "opencode.json"
    start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path, max_tokens = 65536)
    config = json.loads(path.read_text())
    limit = config["provider"][start._OPENCODE_PROVIDER]["models"][MODEL["id"]]["limit"]
    assert limit["input"] == limit["context"] == 131072
    assert config["compaction"]["reserved"] == 131072 // 10


@pytest.mark.parametrize(
    "window, expected_reserved, expected_compacts_at",
    [
        (16_384, 4_096, 12_288),
        (32_768, 8_192, 24_576),
        (131_072, 13_107, 117_965),
        (262_144, 26_214, 235_930),
    ],
)
def test_opencode_compaction_reserved(window, expected_reserved, expected_compacts_at):
    reserved = start.opencode_compaction_reserved(window, start.opencode_output_limit(window))
    assert reserved == expected_reserved
    assert window - reserved == expected_compacts_at


def test_opencode_subagent_drops_the_compaction_a_normal_session_wrote(tmp_path):
    path = tmp_path / "opencode.json"
    small = {**MODEL, "context_length": 16_384}
    start.write_opencode_config(BASE, "sk-unsloth-abc", small, path)
    assert json.loads(path.read_text())["compaction"] == {"auto": True, "reserved": 4_096}
    start.write_opencode_config(BASE, "sk-unsloth-abc", small, path, as_subagent = True)
    assert "compaction" not in json.loads(path.read_text())


def test_opencode_max_tokens_without_a_window_warns(capsys):
    assert start._opencode_output_env({"id": "m"}, 65536) == {}
    assert "--max-tokens is ignored" in capsys.readouterr().err


def test_opencode_max_tokens_under_ceiling_leaves_opencode_env_alone(fake_studio, tmp_path):
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--no-launch", "--max-tokens", "16000"]
    )
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    limit = config["provider"][start._OPENCODE_PROVIDER]["models"][MODEL["id"]]["limit"]
    assert limit["output"] == 16000
    assert "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX" not in result.output


def test_opencode_max_tokens_raises_a_smaller_inherited_ceiling(fake_studio, monkeypatch):
    monkeypatch.setenv("OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", "8000")
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--no-launch", "--max-tokens", "16000"]
    )
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", "16000")


def test_opencode_max_tokens_recipe_keeps_a_larger_inherited_ceiling(fake_studio, monkeypatch):
    monkeypatch.setenv("OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", "100000")
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--no-launch", "--max-tokens", "65536"]
    )
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX", "100000")


def test_opencode_max_tokens_past_half_the_window_is_capped(fake_studio, tmp_path):
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--no-launch", "--max-tokens", "120000"]
    )
    assert result.exit_code == 0, result.output
    assert "leaves too little" in result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    limit = config["provider"][start._OPENCODE_PROVIDER]["models"][MODEL["id"]]["limit"]
    assert limit["output"] == 131072 // 2


def test_write_opencode_config_preserves_and_idempotent(tmp_path):
    path = tmp_path / "opencode.json"
    path.write_text(
        json.dumps(
            {
                "theme": "tokyonight",
                "disabled_providers": ["ollama", "unsloth"],
                "provider": {"anthropic": {"name": "Anthropic"}},
            }
        )
    )
    start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path)
    config = json.loads(path.read_text())
    assert config["theme"] == "tokyonight"
    assert config["disabled_providers"] == ["ollama", "unsloth"]
    assert config["provider"]["anthropic"]["name"] == "Anthropic"
    assert config["provider"][start._OPENCODE_PROVIDER]["options"]["baseURL"] == f"{BASE}/v1"
    before = path.read_text()
    start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path)
    assert path.read_text() == before


def test_write_opencode_config_keeps_foreign_disabled_providers(tmp_path):
    path = tmp_path / "opencode.json"
    path.write_text(json.dumps({"disabled_providers": ["openai", "gemini"]}))
    start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path)
    config = json.loads(path.read_text())
    assert config["disabled_providers"] == ["openai", "gemini"]


def test_write_opencode_config_as_subagent_preserves_parent_model(tmp_path):
    path = tmp_path / "opencode.json"
    path.write_text(
        json.dumps(
            {
                "model": "anthropic/claude-sonnet-4-5",
                "small_model": "anthropic/claude-haiku-4-5",
                "compaction": {"auto": False},
            }
        )
    )
    local = {**MODEL, "id": MODEL["id"] + ":UD-Q4_K_XL"}
    start.write_opencode_config(
        BASE,
        "sk-unsloth-abc",
        local,
        path,
        as_subagent = True,
    )
    config = json.loads(path.read_text())
    assert config["model"] == "anthropic/claude-sonnet-4-5"
    assert config["small_model"] == "anthropic/claude-haiku-4-5"
    assert config["compaction"] == {"auto": False}
    agent = config["agent"]["unsloth"]
    assert agent["mode"] == "subagent"
    assert agent["model"] == f"{start._OPENCODE_PROVIDER}/{local['id']}"
    assert "local agent" in agent["description"].lower()
    assert local["id"] in config["provider"][start._OPENCODE_PROVIDER]["models"]


def test_opencode_subagent_inline_keeps_parent_provider_filters(monkeypatch, tmp_path):
    config_path = tmp_path / "opencode.json"
    inherited = {
        "theme": "tokyonight",
        "enabled_providers": ["anthropic"],
    }
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", json.dumps(inherited))
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr(start, "_wsl_windows_executable", lambda _: None)
    captured = {}

    def run(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return SimpleNamespace(
            returncode = 0,
            stdout = json.dumps(
                {
                    "enabled_providers": ["opencode-go"],
                    "disabled_providers": ["ollama", start._OPENCODE_PROVIDER],
                    "subagent_depth": 0,
                }
            ),
            stderr = "",
        )

    monkeypatch.setattr(start.subprocess, "run", run)
    permission = {"edit": "allow"}
    inline = start._opencode_subagent_inline_config(config_path, permission)

    assert captured["command"] == ["/usr/bin/opencode", "debug", "config"]
    assert captured["env"]["OPENCODE_CONFIG"] == str(config_path)
    assert inline == {
        "theme": "tokyonight",
        "enabled_providers": [
            "anthropic",
            "opencode-go",
            start._OPENCODE_PROVIDER,
        ],
        "disabled_providers": ["ollama"],
        "subagent_depth": 1,
        "permission": permission,
    }


def test_opencode_subagent_inline_preserves_positive_depth(monkeypatch, tmp_path):
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode = 0,
            stdout = json.dumps({"subagent_depth": 3}),
            stderr = "",
        ),
    )

    inline = start._opencode_subagent_inline_config(tmp_path / "opencode.json", {})

    assert inline["subagent_depth"] == 3


def test_opencode_subagent_inline_merges_inherited_filters_without_binary(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "OPENCODE_CONFIG_CONTENT",
        json.dumps(
            {
                "enabled_providers": ["opencode-go"],
                "disabled_providers": ["ollama", start._OPENCODE_PROVIDER],
            }
        ),
    )
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda _: None)

    inline = start._opencode_subagent_inline_config(tmp_path / "opencode.json", {})

    assert inline["enabled_providers"] == ["opencode-go", start._OPENCODE_PROVIDER]
    assert inline["disabled_providers"] == ["ollama"]
    assert inline["subagent_depth"] == 1


def test_opencode_v2_subagent_uses_native_depth_without_debug_probe(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "OPENCODE_CONFIG_CONTENT",
        json.dumps({"enabled_providers": ["anthropic"], "subagent_depth": 2}),
    )
    monkeypatch.setattr(
        start.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("V2 debug config is not a resolved object"),
    )

    inline = start._opencode_subagent_inline_config(
        tmp_path / "opencode.json", {}, command = "opencode2", v2 = True
    )

    assert "subagent_depth" not in inline
    assert inline["enabled_providers"] == ["anthropic", start._OPENCODE_PROVIDER]
    assert inline["experimental"] == {"subagent_depth": 2}


def test_opencode_v2_subagent_does_not_override_configured_depth(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising = False)

    inline = start._opencode_subagent_inline_config(
        tmp_path / "opencode.json", {}, command = "opencode2", v2 = True
    )

    assert "experimental" not in inline


def _opencode_inline_config(output: str) -> dict:
    name = "OPENCODE_CONFIG_CONTENT"
    for raw in output.splitlines():
        line = raw.strip()
        if line.startswith(f"export {name}="):
            return json.loads(shlex.split(line.removeprefix(f"export {name}="))[0])
        prefix = f'$env:{name} = "'
        if line.startswith(prefix) and line.endswith('"'):
            escaped = line[len(prefix) : -1]
            value = escaped.replace("`$", "$").replace('`"', '"').replace("``", "`")
            return json.loads(value)
    raise AssertionError(f"{name} not found in:\n{output}")


def test_opencode_inline_scopes_session_to_studio_provider(fake_studio):
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch"])
    assert result.exit_code == 0, result.output
    inline = _opencode_inline_config(result.output)
    assert inline["enabled_providers"] == [start._OPENCODE_PROVIDER]
    assert inline["disabled_providers"] == []
    assert inline["model"] == f"{start._OPENCODE_PROVIDER}/{MODEL['id']}"
    assert inline["small_model"] == f"{start._OPENCODE_PROVIDER}/{MODEL['id']}"


def test_opencode_passthrough_flags_omit_model_flag(fake_studio):
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch", "--dir", "repo"])
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command == ["opencode", "--dir", "repo"]
    assert "--model" not in command
    assert (
        _opencode_inline_config(result.output)["model"]
        == f"{start._OPENCODE_PROVIDER}/{MODEL['id']}"
    )


def test_opencode_passthrough_subcommand_omits_model_flag(fake_studio):
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch", "serve"])
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command[0] == "opencode"
    assert command[1] == "serve"
    assert "--model" not in command


def test_connect_opencode_no_launch(fake_studio, tmp_path):
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "opencode" in result.output
    config_path = tmp_path / "agents" / "opencode" / "opencode.json"
    _assert_env_set(result.output, "OPENCODE_CONFIG", str(config_path))
    inline_config = _opencode_inline_config(result.output)
    config = json.loads(config_path.read_text())
    provider = config["provider"][start._OPENCODE_PROVIDER]
    assert provider["options"]["apiKey"] == "sk-unsloth-feedfacefeedface"
    assert config["model"] == f"{start._OPENCODE_PROVIDER}/{MODEL['id']}"
    assert "disabled_providers" not in config
    assert "enabled_providers" not in config
    assert inline_config == {
        "model": f"{start._OPENCODE_PROVIDER}/{MODEL['id']}",
        "small_model": f"{start._OPENCODE_PROVIDER}/{MODEL['id']}",
        "provider": {start._OPENCODE_PROVIDER: {"options": {"baseURL": f"{BASE}/v1"}}},
        "enabled_providers": [start._OPENCODE_PROVIDER],
        "disabled_providers": [],
    }
    assert _launch_command(result.output) == ["opencode"]


def test_connect_opencode_v2_no_launch_uses_private_server(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "_opencode_command", lambda *_: ("opencode2", True))

    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch"])

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode2", "--standalone"]
    assert _opencode_inline_config(result.output)["model"] == (
        f"{start._OPENCODE_PROVIDER}/{MODEL['id']}"
    )
    inline = _opencode_inline_config(result.output)
    assert inline["enabled_providers"] == [start._OPENCODE_PROVIDER]
    assert inline["provider"][start._OPENCODE_PROVIDER]["options"] == {"baseURL": f"{BASE}/v1"}
    assert "disabled_providers" not in inline
    assert f"provider policies must allow '{start._OPENCODE_PROVIDER}'" in result.output


def test_connect_opencode_v2_named_opencode_launches_without_model_flag(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "_opencode_command", lambda *_: ("opencode", True))
    launched = []
    monkeypatch.setattr(start, "_run", lambda *a, **k: launched.append(a[3]))

    result = CliRunner().invoke(start.start_app, ["opencode", "--yolo"])

    assert result.exit_code == 0, result.output
    assert launched == [["opencode", "--standalone", "--auto"]]


def test_opencode_bare_launch_never_passes_root_model_flag(fake_studio, monkeypatch):
    # A V2 build whose --version probe fails gets the V1 verdict and rejects --model (#13747).
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/opencode")
    captured = _capture_launch(monkeypatch, ["opencode"])

    assert captured["command"][1:] == []
    assert "--model" not in captured["command"]
    inline = json.loads(captured["env"]["OPENCODE_CONFIG_CONTENT"])
    assert inline["model"] == f"{start._OPENCODE_PROVIDER}/{MODEL['id']}"


def test_opencode_v2_install_hint_names_the_opencode_cli_package(fake_studio, monkeypatch):
    # OpenCode 2 ships on npm as @opencode/cli; @opencode-ai/cli only carries 0.0.0-beta builds.
    monkeypatch.setattr(start, "_opencode_command", lambda *_: ("opencode2", True))
    hints = []
    monkeypatch.setattr(start, "_run", lambda *a, **k: hints.append(k["install_hint"]))

    result = CliRunner().invoke(start.start_app, ["opencode"])

    assert result.exit_code == 0, result.output
    assert len(hints) == 1 and "@opencode/cli" in hints[0], hints
    assert "@opencode-ai/cli" not in hints[0]


def test_connect_opencode_v2_no_launch_uses_resolved_off_path_binary(
    fake_studio, monkeypatch, tmp_path
):
    binary = tmp_path / ".opencode" / "bin" / "opencode2"
    monkeypatch.setattr(
        start,
        "_opencode_command",
        lambda: (str(binary), True),
    )

    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch"])

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == [str(binary), "--standalone"]


def test_connect_opencode_v2_models_uses_private_server(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "_opencode_command", lambda *_: ("opencode2", True))

    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch", "models"])

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode2", "models", "--standalone"]


def test_connect_opencode_as_subagent_preserves_cloud_parent(fake_studio, tmp_path, monkeypatch):
    monkeypatch.setattr(
        start, "_opencode_subagent_inline_config", lambda path, permission, **kwargs: {}
    )
    result = CliRunner().invoke(
        start.start_app,
        [
            "opencode",
            "--as-subagent",
            "--no-launch",
            "--model",
            MODEL["id"] + ":UD-Q4_K_XL",
        ],
    )
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode"]
    expected_model = f"{start._OPENCODE_PROVIDER}/{MODEL['id']}:UD-Q4_K_XL"
    assert _opencode_inline_config(result.output) == {
        "provider": {start._OPENCODE_PROVIDER: {"options": {"baseURL": f"{BASE}/v1"}}},
        "agent": {
            "unsloth": {
                "description": start._SUBAGENT_DESCRIPTION,
                "mode": "subagent",
                "model": expected_model,
                "prompt": start._SUBAGENT_INSTRUCTIONS,
            }
        },
    }
    path = tmp_path / "agents" / "opencode-subagent" / "opencode.json"
    config = json.loads(path.read_text())
    assert "model" not in config
    assert "small_model" not in config
    assert "compaction" not in config
    agent = config["agent"]["unsloth"]
    assert agent["model"] == expected_model
    assert "Unsloth is available as @unsloth and in /models." in result.output


GEMINI_CONNECTION = {
    "id": "c1",
    "display_name": "Gemini",
    "is_enabled": True,
    "models": ["gemini-2.5-flash"],
}
GEMINI_ID = "external::c1::gemini-2.5-flash"


def _loads(calls) -> list:
    return [call for call in calls if call[1].endswith(("/api/inference/load", "/unload"))]


def test_claude_uses_a_connection_model_without_loading_anything(fake_studio):
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    result = CliRunner().invoke(
        start.start_app, ["claude", "--no-launch", "--model", "gemini-2.5-flash"]
    )
    assert result.exit_code == 0, result.output
    assert _loads(fake_studio) == []
    _assert_env_set(result.output, "ANTHROPIC_MODEL", GEMINI_ID)
    _assert_env_set(result.output, "ANTHROPIC_BASE_URL", BASE)
    assert "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in result.output
    assert "Using gemini-2.5-flash from the Connection Gemini." in result.output
    assert "saved API key" not in result.output


def test_a_user_supplied_key_is_warned_it_carries_no_connection_key(fake_studio):
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--model", "gemini-2.5-flash", "--api-key", "sk-unsloth-mine"],
    )
    assert result.exit_code == 0, result.output
    assert "only sends a Connection's saved API key for the key `unsloth start` issues" in (
        result.output
    )


def test_a_remembered_user_key_gives_way_to_the_minted_key_for_a_connection(fake_studio):
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    first = CliRunner().invoke(
        start.start_app, ["claude", "--no-launch", "--api-key", "sk-unsloth-mine"]
    )
    assert first.exit_code == 0, first.output
    result = CliRunner().invoke(
        start.start_app, ["claude", "--no-launch", "--model", "gemini-2.5-flash"]
    )
    assert result.exit_code == 0, result.output
    assert "saved API key" not in result.output
    assert "sk-unsloth-mine" not in result.output


def test_claude_subagent_runs_on_a_connection_model(fake_studio, tmp_path):
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    result = CliRunner().invoke(
        start.start_app, ["claude", "--as-subagent", "--no-launch", "--model", GEMINI_ID]
    )
    assert result.exit_code == 0, result.output
    assert _loads(fake_studio) == []
    plugin = tmp_path / "agents" / "claude-subagent" / "unsloth-local-agent"
    env = json.loads((plugin / ".mcp.json").read_text())["mcpServers"]["unsloth"]["env"]
    assert env["UNSLOTH_CLAUDE_SUBAGENT_MODEL"] == GEMINI_ID
    assert "UNSLOTH_CLAUDE_SUBAGENT_CONTEXT_WINDOW" not in env


def test_opencode_uses_a_connection_model(fake_studio, tmp_path):
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--no-launch", "--model", "gemini-2.5-flash"]
    )
    assert result.exit_code == 0, result.output
    assert _loads(fake_studio) == []
    assert (
        _opencode_inline_config(result.output)["model"] == f"{start._OPENCODE_PROVIDER}/{GEMINI_ID}"
    )


def test_opencode_sizes_a_connection_model_from_max_seq_length(fake_studio, tmp_path):
    # Without a limit OpenCode treats the context as 0 and never compacts.
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--no-launch", "--model", "gemini-2.5-flash", "--max-seq-length", "1048576"],
    )
    assert result.exit_code == 0, result.output
    assert _loads(fake_studio) == []
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    model = config["provider"][start._OPENCODE_PROVIDER]["models"][GEMINI_ID]
    assert model["limit"]["context"] == 1048576
    assert "Pass --max-seq-length" not in result.output


def test_a_connection_model_without_a_window_says_how_to_give_one(fake_studio):
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--no-launch", "--model", "gemini-2.5-flash"]
    )
    assert result.exit_code == 0, result.output
    assert "Pass --max-seq-length with the model's context window" in result.output


OLLAMA_CONNECTION = {
    "id": "c2",
    "display_name": "Ollama",
    "is_enabled": True,
    "models": ["qwen3:8b"],
}
OLLAMA_ID = "external::c2::qwen3%3A8b"


def test_a_connection_model_takes_the_window_its_server_loaded(fake_studio):
    fake_studio.state["providers"] = [OLLAMA_CONNECTION]
    fake_studio.state["served_window"] = 65_536
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", "--model", "qwen3:8b"])
    assert result.exit_code == 0, result.output
    assert ("POST", f"{BASE}/api/providers/c2/served-window?model=qwen3%3A8b", None) in (
        fake_studio
    )
    _assert_env_set(result.output, "ANTHROPIC_MODEL", OLLAMA_ID)
    _assert_env_set(result.output, "CLAUDE_CODE_MAX_CONTEXT_TOKENS", "65536")
    assert "Pass --max-seq-length" not in result.output


@pytest.mark.parametrize("agent", ["claude", "opencode"])
@pytest.mark.parametrize("given", [[], ["--max-seq-length", "40960"]])
def test_a_connection_too_small_for_the_agent_is_refused(fake_studio, launched, agent, given):
    fake_studio.state["providers"] = [OLLAMA_CONNECTION]
    fake_studio.state["served_window"] = 4_096
    result = CliRunner().invoke(start.start_app, [agent, "--model", "qwen3:8b", *given])
    assert result.exit_code == 1, result.output
    assert f"{OLLAMA_ID} is loaded with 4,096 tokens of context, too few" in result.output
    assert "OLLAMA_CONTEXT_LENGTH" in result.output
    assert not launched


@pytest.mark.parametrize(
    "error", [http.client.RemoteDisconnected("closed"), json.JSONDecodeError("bad", "", 0)]
)
def test_an_unreadable_served_window_falls_back_to_the_hint(fake_studio, error):
    fake_studio.state["providers"] = [OLLAMA_CONNECTION]
    fake_studio.state["served_window_error"] = error
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", "--model", "qwen3:8b"])
    assert result.exit_code == 0, result.output
    assert "Pass --max-seq-length with the model's context window" in result.output


def test_max_seq_length_below_the_served_window_still_applies(fake_studio):
    fake_studio.state["providers"] = [OLLAMA_CONNECTION]
    fake_studio.state["served_window"] = 262_144
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--model", "qwen3:8b", "--max-seq-length", "65536"],
    )
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "CLAUDE_CODE_MAX_CONTEXT_TOKENS", "65536")


@pytest.mark.parametrize("agent", ["pi", "hermes", "openclaw"])
def test_agents_without_connection_support_fail_before_loading(fake_studio, agent):
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    result = CliRunner().invoke(
        start.start_app, [agent, "--no-launch", "--model", "gemini-2.5-flash"]
    )
    assert result.exit_code == 1
    assert "gemini-2.5-flash is a Connection model" in result.output
    assert _loads(fake_studio) == []


def test_codex_uses_a_connection_model(fake_studio, tmp_path):
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    result = CliRunner().invoke(
        start.start_app, ["codex", "--no-launch", "--model", "gemini-2.5-flash"]
    )
    assert result.exit_code == 0, result.output
    assert _loads(fake_studio) == []
    profile = (tmp_path / "agents" / "codex" / "unsloth_api.config.toml").read_text()
    assert _parse_toml(profile)["model"] == GEMINI_ID


def test_codex_subagent_runs_on_a_connection_model(fake_studio, tmp_path, monkeypatch):
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    result = CliRunner().invoke(
        start.start_app, ["codex", "--as-subagent", "--no-launch", "--model", GEMINI_ID]
    )
    assert result.exit_code == 0, result.output
    assert _loads(fake_studio) == []
    child = tmp_path / "agents" / "codex-subagent" / "child" / "unsloth_api.config.toml"
    assert _parse_toml(child.read_text())["model"] == GEMINI_ID


def test_a_model_two_connections_offer_must_be_named_explicitly(fake_studio):
    other = {**GEMINI_CONNECTION, "id": "c2", "display_name": "Proxy"}
    fake_studio.state["providers"] = [GEMINI_CONNECTION, other]
    result = CliRunner().invoke(
        start.start_app, ["claude", "--no-launch", "--model", "gemini-2.5-flash"]
    )
    assert result.exit_code == 1
    assert "external::c1::gemini-2.5-flash, external::c2::gemini-2.5-flash" in result.output
    assert _loads(fake_studio) == []


def test_a_loaded_model_wins_over_a_connection_with_the_same_name(fake_studio):
    fake_studio.state["providers"] = [{**GEMINI_CONNECTION, "models": [MODEL["id"]]}]
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", "--model", MODEL["id"]])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "ANTHROPIC_MODEL", MODEL["id"])


def test_a_disabled_connection_or_unknown_name_keeps_the_old_load(fake_studio):
    fake_studio.state["providers"] = [{**GEMINI_CONNECTION, "is_enabled": False}]
    result = CliRunner().invoke(
        start.start_app, ["claude", "--no-launch", "--model", "gemini-2.5-flash"]
    )
    assert [call[2]["model_path"] for call in _loads(fake_studio)] == ["gemini-2.5-flash"]
    assert "Connection" not in result.output


@pytest.mark.parametrize("model", ["gpt-5.4", "external::c1::gpt-5.4"])
def test_a_chatgpt_subscription_connection_is_refused_before_loading(fake_studio, model):
    fake_studio.state["providers"] = [
        {**GEMINI_CONNECTION, "models": ["gpt-5.4"], "auth_kind": "chatgpt_oauth"}
    ]
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch", "--model", model])
    assert result.exit_code == 1
    assert "ChatGPT subscription Connection" in result.output
    assert _loads(fake_studio) == []


@pytest.mark.parametrize("model", ["opus", "external::c1::opus"])
def test_a_claude_agent_connection_is_refused_before_loading(fake_studio, model):
    fake_studio.state["providers"] = [
        {**GEMINI_CONNECTION, "models": ["opus"], "provider_type": "claude_agent"}
    ]
    result = CliRunner().invoke(start.start_app, ["codex", "--no-launch", "--model", model])
    assert result.exit_code == 1
    assert "Claude Agent Connection" in result.output
    assert _loads(fake_studio) == []


@pytest.mark.parametrize("agent", ["codex", "opencode"])
def test_app_mode_refuses_a_connection_model(fake_studio, agent):
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    result = CliRunner().invoke(start.start_app, [agent, "--app", "--model", "gemini-2.5-flash"])
    assert result.exit_code == 1
    assert "app can't use a Connection model yet" in result.output
    assert not [call for call in fake_studio if str((call[2] or {}).get("name")).endswith(" app")]


def test_an_explicit_connection_model_never_starts_a_server(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    started = []
    monkeypatch.setattr(start, "_start_studio_server", lambda *args, **kwargs: started.append(args))
    result = CliRunner().invoke(start.start_app, ["claude", "--model", GEMINI_ID])
    assert result.exit_code == 1
    assert "No running Unsloth server found" in result.output
    assert started == []


@pytest.mark.parametrize("status", [500, 503])
def test_a_failed_connection_listing_does_not_load_the_name(fake_studio, status):
    fake_studio.state["providers_status"] = status
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--no-launch", "--model", "gemini-2.5-flash"]
    )
    assert result.exit_code == 1
    assert "Couldn't list model providers" in result.output
    assert _loads(fake_studio) == []


def test_a_server_without_connections_still_loads_the_name(fake_studio):
    fake_studio.state["providers_status"] = 404
    result = CliRunner().invoke(
        start.start_app, ["opencode", "--no-launch", "--model", "unsloth/other-GGUF"]
    )
    assert result.exit_code == 0, result.output
    assert len(_loads(fake_studio)) == 1


def test_an_explicit_connection_model_names_a_missing_connection(fake_studio):
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch", "--model", GEMINI_ID])
    assert result.exit_code == 1
    assert "No enabled Connection 'c1'" in result.output
    assert _loads(fake_studio) == []


def test_claude_subagent_allowed_tools_precede_forwarded_delimiter(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--as-subagent", "--no-launch", "--", "--resume", "abc123"],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    allowed = next(arg for arg in command if arg.startswith("--allowedTools="))
    assert command.index(allowed) < command.index("--resume")


def test_claude_subagent_forwards_positional_prompt(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--as-subagent", "--no-launch", "fix the failing test"],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command[-1] == "fix the failing test"
    assert "--allowedTools" not in command


def test_opencode_subagent_installs_binary_before_filter_inspection(fake_studio, monkeypatch):
    installed = {}
    monkeypatch.setattr(
        start,
        "_which_with_install_dirs",
        lambda name: "/usr/local/bin/opencode" if installed.get("done") else None,
    )

    def require(name, hint, launch):
        assert launch is True
        installed["done"] = True
        installed["name"] = name

    monkeypatch.setattr(start, "_require_agent_for_launch", require)
    inspected = {}

    def inline(path, permission, **kwargs):
        inspected["binary"] = start._which_with_install_dirs("opencode")
        return {}

    monkeypatch.setattr(start, "_opencode_subagent_inline_config", inline)
    monkeypatch.setattr(start, "_run", lambda *a, **k: None)

    result = CliRunner().invoke(start.start_app, ["opencode", "--as-subagent"])

    assert result.exit_code == 0, result.output
    assert installed["name"] == "opencode"
    assert inspected["binary"] == "/usr/local/bin/opencode"


def test_opencode_subagent_pins_agent_in_inline_overlay(fake_studio, monkeypatch):
    monkeypatch.setattr(
        start, "_opencode_subagent_inline_config", lambda path, permission, **kwargs: {}
    )
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--as-subagent", "--no-launch", "--model", MODEL["id"] + ":UD-Q4_K_XL"],
    )
    assert result.exit_code == 0, result.output
    agent = _opencode_inline_config(result.output)["agent"]["unsloth"]
    assert agent["mode"] == "subagent"
    assert agent["model"] == f"{start._OPENCODE_PROVIDER}/{MODEL['id']}:UD-Q4_K_XL"
    assert agent["prompt"] == start._SUBAGENT_INSTRUCTIONS
    assert agent["description"] == start._SUBAGENT_DESCRIPTION


def test_connect_opencode_subagent_yolo_no_launch_stays_append_safe(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "_opencode_supports_native_auto", lambda *_: True)
    captured = {}

    def inline(path, permission, **kwargs):
        captured["permission"] = permission
        return {"permission": permission}

    monkeypatch.setattr(start, "_opencode_subagent_inline_config", inline)
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--as-subagent", "--no-launch", "--yolo"],
    )

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode"]
    assert "--auto" not in result.output
    assert captured["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "task": "allow",
        "external_directory": {"*": "allow"},
    }
    assert _opencode_inline_config(result.output)["permission"] == captured["permission"]


@pytest.fixture()
def hermes_config(tmp_path):
    return tmp_path / "config.yaml"


def test_write_hermes_config_fresh(hermes_config):
    yaml = pytest.importorskip("yaml")
    start.write_hermes_config(BASE, MODEL, hermes_config)
    config = yaml.safe_load(hermes_config.read_text())
    assert config["model"]["provider"] == "custom:unsloth-studio"
    assert config["model"]["default"] == MODEL["id"]
    assert config["model"]["api_mode"] == "openai"
    assert config["model"]["context_length"] == MODEL["context_length"]
    assert config["compression"] == {"enabled": True, "threshold": 0.9}
    assert "auxiliary" not in config
    provider = config["providers"]["unsloth-studio"]
    assert provider["base_url"] == f"{BASE}/v1"
    assert provider["api_mode"] == "openai"
    assert provider["key_env"] == "UNSLOTH_API_KEY"
    assert "sk-unsloth" not in hermes_config.read_text()


def test_write_hermes_config_small_window_claims_floor(hermes_config):
    yaml = pytest.importorskip("yaml")
    small = {"id": "unsloth/Qwen3-1.7B-GGUF", "context_length": 40960}
    start.write_hermes_config(BASE, small, hermes_config, request_body = {"top_p": 0.8})
    config = yaml.safe_load(hermes_config.read_text())
    assert config["model"]["context_length"] == 65536
    assert config["model"]["context_length"] - config["model"]["max_tokens"] == 30720
    assert config["providers"]["unsloth-studio"]["extra_body"] == {
        "top_p": 0.8,
        "max_tokens": 10240,
    }
    assert config["compression"] == {"enabled": True, "threshold": 0.5625}
    assert config["auxiliary"]["compression"]["context_length"] == 65536
    assert config["model"]["ollama_num_ctx"] == 65536


def test_write_hermes_config_provider_name_is_not_an_unsloth_model_prefix(hermes_config):
    yaml = pytest.importorskip("yaml")
    hermes_config.write_text(
        yaml.safe_dump(
            {
                "providers": {
                    "unsloth": {"base_url": f"{BASE}/v1", "key_env": "UNSLOTH_API_KEY"},
                    "mine": {"base_url": "http://example.test/v1"},
                }
            }
        )
    )
    start.write_hermes_config(BASE, MODEL, hermes_config)
    config = yaml.safe_load(hermes_config.read_text())
    provider = config["model"]["provider"].removeprefix("custom:")
    assert not MODEL["id"].startswith(f"{provider}/")
    assert set(config["providers"]) == {provider, "mine"}


def test_write_hermes_config_drops_small_window_pins_for_a_larger_reload(hermes_config):
    yaml = pytest.importorskip("yaml")
    start.write_hermes_config(BASE, {"id": "small", "context_length": 32768}, hermes_config)
    start.write_hermes_config(BASE, MODEL, hermes_config)
    config = yaml.safe_load(hermes_config.read_text())
    assert config["compression"] == {"enabled": True, "threshold": 0.9}
    assert "context_length" not in config["auxiliary"]["compression"]


def test_write_hermes_config_large_window_drops_claimed_num_ctx(hermes_config):
    yaml = pytest.importorskip("yaml")
    start.write_hermes_config(BASE, {"id": "small", "context_length": 40960}, hermes_config)
    start.write_hermes_config(BASE, MODEL, hermes_config)
    assert "ollama_num_ctx" not in yaml.safe_load(hermes_config.read_text())["model"]


@pytest.mark.parametrize("window", [8192, 131072])
def test_hermes_unknown_window_does_not_inherit_previous_model(hermes_config, window):
    yaml = pytest.importorskip("yaml")
    start.write_hermes_config(BASE, {"id": "old", "context_length": window}, hermes_config)
    old = yaml.safe_load(hermes_config.read_text())
    assert old["model"]["context_length"] - old["model"]["max_tokens"] == window - min(
        window // 4, 32000
    )
    start.write_hermes_config(BASE, {"id": "new"}, hermes_config)
    config = yaml.safe_load(hermes_config.read_text())
    assert "context_length" not in config["model"]
    assert "max_tokens" not in config["model"]
    assert "extra_body" not in config["providers"]["unsloth-studio"]
    assert "ollama_num_ctx" not in config["model"]
    assert "threshold_tokens" not in config.get("compression", {})
    assert "threshold" not in config.get("compression", {})
    assert "context_length" not in config.get("auxiliary", {}).get("compression", {})


def test_write_hermes_config_keeps_user_num_ctx(hermes_config):
    yaml = pytest.importorskip("yaml")
    hermes_config.write_text(yaml.safe_dump({"model": {"ollama_num_ctx": 100000}}))
    start.write_hermes_config(BASE, MODEL, hermes_config)
    assert yaml.safe_load(hermes_config.read_text())["model"]["ollama_num_ctx"] == 100000


def test_write_hermes_config_preserves_and_idempotent(hermes_config):
    yaml = pytest.importorskip("yaml")
    hermes_config.write_text(
        yaml.safe_dump(
            {
                "terminal": {"backend": "local"},
                "model": {"temperature": 0.7},
                "providers": {"openrouter": {"base_url": "https://openrouter.ai/api/v1"}},
            }
        )
    )
    start.write_hermes_config(BASE, MODEL, hermes_config)
    config = yaml.safe_load(hermes_config.read_text())
    assert config["terminal"] == {"backend": "local"}
    assert config["model"]["temperature"] == 0.7
    assert config["model"]["provider"] == "custom:unsloth-studio"
    assert config["providers"]["openrouter"]["base_url"] == "https://openrouter.ai/api/v1"
    assert config["providers"]["unsloth-studio"]["base_url"] == f"{BASE}/v1"
    before = hermes_config.read_text()
    start.write_hermes_config(BASE, MODEL, hermes_config)
    assert hermes_config.read_text() == before


def _docker_hermes_config(
    hermes_config,
    yaml,
    volumes = None,
):
    terminal = {"backend": "docker"}
    if volumes is not None:
        terminal["docker_volumes"] = volumes
    hermes_config.write_text(yaml.safe_dump({"terminal": terminal}))


def test_write_hermes_config_mounts_pastes_for_docker(hermes_config, monkeypatch):
    yaml = pytest.importorskip("yaml")
    monkeypatch.setattr(start, "_hermes_mounts_pastes_itself", lambda: False)
    _docker_hermes_config(hermes_config, yaml, ["/data:/data"])
    start.write_hermes_config(BASE, MODEL, hermes_config)
    pastes = hermes_config.parent / "pastes"
    assert yaml.safe_load(hermes_config.read_text())["terminal"]["docker_volumes"] == [
        "/data:/data",
        f"{pastes}:/root/.hermes/pastes:ro",
    ]
    assert pastes.is_dir()
    before = hermes_config.read_text()
    start.write_hermes_config(BASE, MODEL, hermes_config)
    assert hermes_config.read_text() == before


@pytest.mark.parametrize("backend", [None, "local", "ssh"])
def test_write_hermes_config_leaves_other_backends_alone(hermes_config, monkeypatch, backend):
    yaml = pytest.importorskip("yaml")
    monkeypatch.setattr(start, "_hermes_mounts_pastes_itself", lambda: False)
    if backend:
        hermes_config.write_text(yaml.safe_dump({"terminal": {"backend": backend}}))
    start.write_hermes_config(BASE, MODEL, hermes_config)
    assert "docker_volumes" not in (yaml.safe_load(hermes_config.read_text()).get("terminal") or {})
    assert not (hermes_config.parent / "pastes").exists()


@pytest.mark.parametrize(
    "volume",
    ["/mine:/root/.hermes/pastes", "C:\\mine:/root/.hermes/pastes/:rw"],
)
def test_write_hermes_config_keeps_user_pastes_mount(hermes_config, monkeypatch, volume):
    yaml = pytest.importorskip("yaml")
    monkeypatch.setattr(start, "_hermes_mounts_pastes_itself", lambda: False)
    _docker_hermes_config(hermes_config, yaml, [volume])
    start.write_hermes_config(BASE, MODEL, hermes_config)
    assert yaml.safe_load(hermes_config.read_text())["terminal"]["docker_volumes"] == [volume]


def test_write_hermes_config_drops_pastes_mount_once_hermes_mounts_it(hermes_config, monkeypatch):
    yaml = pytest.importorskip("yaml")
    monkeypatch.setattr(start, "_hermes_mounts_pastes_itself", lambda: False)
    _docker_hermes_config(hermes_config, yaml, ["/data:/data"])
    start.write_hermes_config(BASE, MODEL, hermes_config)
    assert len(yaml.safe_load(hermes_config.read_text())["terminal"]["docker_volumes"]) == 2
    monkeypatch.setattr(start, "_hermes_mounts_pastes_itself", lambda: True)
    start.write_hermes_config(BASE, MODEL, hermes_config)
    assert yaml.safe_load(hermes_config.read_text())["terminal"]["docker_volumes"] == [
        "/data:/data"
    ]


@pytest.mark.parametrize("mounted", [True, False])
def test_hermes_mounts_pastes_itself_reads_the_install(tmp_path, monkeypatch, mounted):
    checkout = tmp_path / "hermes-agent"
    (checkout / "terminal_backends").mkdir(parents = True)
    entries = '    ("composer-pastes", "composer-pastes"),\n'
    if mounted:
        entries += '    ("pastes", "pastes"),\n'
    (checkout / "terminal_backends" / "credential_files.py").write_text(
        f"_CACHE_DIRS = [\n{entries}]\n", encoding = "utf-8"
    )
    launcher = checkout / ".hermes" / "bin" / "hermes"
    launcher.parent.mkdir(parents = True)
    launcher.write_text("", encoding = "utf-8")
    stale = tmp_path / "home"
    (stale / "hermes-agent" / "terminal_backends").mkdir(parents = True)
    (stale / "hermes-agent" / "terminal_backends" / "credential_files.py").write_text(
        "_CACHE_DIRS = []\n" if mounted else '_CACHE_DIRS = [("pastes", "pastes")]\n',
        encoding = "utf-8",
    )
    monkeypatch.setattr(start, "_hermes_user_home", lambda configured = "": stale)
    monkeypatch.setattr(start.shutil, "which", lambda name, *a, **k: str(launcher))
    # The launched install wins over a stale default checkout.
    assert start._hermes_mounts_pastes_itself() is mounted
    monkeypatch.setattr(start.shutil, "which", lambda name, *a, **k: None)
    assert start._hermes_mounts_pastes_itself() is not mounted


def test_write_hermes_config_keeps_user_fields_on_the_provider(hermes_config):
    yaml = pytest.importorskip("yaml")
    start.write_hermes_config(BASE, MODEL, hermes_config, {"temperature": 0.2})
    config = yaml.safe_load(hermes_config.read_text())
    config["providers"]["unsloth-studio"]["api_key"] = "${MY_STATIC_KEY}"
    config["providers"]["unsloth-studio"]["base_url"] = "http://stale:1/v1"
    hermes_config.write_text(yaml.safe_dump(config, sort_keys = False))
    start.write_hermes_config(BASE, MODEL, hermes_config)
    assert yaml.safe_load(hermes_config.read_text())["providers"]["unsloth-studio"] == {
        "base_url": f"{BASE}/v1",
        "api_mode": "openai",
        "key_env": "UNSLOTH_API_KEY",
        "api_key": "${MY_STATIC_KEY}",
    }


def test_write_hermes_config_replaces_a_non_mapping_provider(hermes_config):
    yaml = pytest.importorskip("yaml")
    hermes_config.write_text(yaml.safe_dump({"providers": {"unsloth-studio": "broken"}}))
    start.write_hermes_config(BASE, MODEL, hermes_config)
    provider = yaml.safe_load(hermes_config.read_text())["providers"]["unsloth-studio"]
    assert provider["key_env"] == "UNSLOTH_API_KEY"


def test_write_hermes_config_preserves_non_mapping_file(hermes_config, capsys):
    pytest.importorskip("yaml")
    original = "- just\n- a\n- list\n"
    hermes_config.write_text(original)
    start.write_hermes_config(BASE, MODEL, hermes_config)
    assert hermes_config.read_text() == original
    assert "couldn't parse" in capsys.readouterr().err


def test_connect_hermes_no_launch(fake_studio, tmp_path, monkeypatch):
    yaml = pytest.importorskip("yaml")
    # Hermes has no GGUF gate.
    status = {"is_gguf": False, "active_model": MODEL["id"], "model_identifier": MODEL["id"]}
    monkeypatch.setattr(start, "_model_status", lambda *args, **kwargs: status)
    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "UNSLOTH_API_KEY", "sk-unsloth-feedfacefeedface")
    home = tmp_path / "agents" / "hermes"
    _assert_env_set(result.output, "HERMES_HOME", str(home))
    assert "hermes" in result.output
    config = yaml.safe_load((home / "config.yaml").read_text())
    assert config["model"]["provider"] == "custom:unsloth-studio"
    assert config["providers"]["unsloth-studio"]["base_url"] == f"{BASE}/v1"
    assert config["model"]["default"] == MODEL["id"]


def test_hermes_keeps_the_users_mcp_servers(fake_studio, tmp_path, monkeypatch):
    yaml = pytest.importorskip("yaml")
    source_home = tmp_path / "user-hermes"
    source_home.mkdir()
    user_config = source_home / "config.yaml"
    user_config.write_text(
        "model:\n  default: cloud-model\n"
        "mcp_servers:\n"
        "  github:\n    command: npx\n    args: [-y, '@modelcontextprotocol/server-github']\n"
        "  docs:\n    url: http://127.0.0.1:9000/mcp\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(source_home))
    home = tmp_path / "agents" / "hermes"

    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = yaml.safe_load((home / "config.yaml").read_text())
    assert config["mcp_servers"] == {
        "github": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"]},
        "docs": {"url": "http://127.0.0.1:9000/mcp"},
    }
    assert config["model"]["default"] == MODEL["id"]

    config["mcp_servers"]["local"] = {"command": "local-server"}
    (home / "config.yaml").write_text(yaml.safe_dump(config))
    user_config.write_text("mcp_servers:\n  docs:\n    url: http://127.0.0.1:9000/mcp\n")
    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = yaml.safe_load((home / "config.yaml").read_text())
    assert config["mcp_servers"] == {
        "local": {"command": "local-server"},
        "docs": {"url": "http://127.0.0.1:9000/mcp"},
    }
    assert user_config.read_text() == "mcp_servers:\n  docs:\n    url: http://127.0.0.1:9000/mcp\n"


def test_hermes_mcp_servers_follow_the_origin_from_a_recipe_shell(
    fake_studio, tmp_path, monkeypatch
):
    yaml = pytest.importorskip("yaml")
    source_home = tmp_path / "user-hermes"
    source_home.mkdir()
    user_config = source_home / "config.yaml"
    user_config.write_text("mcp_servers:\n  docs:\n    command: d\n")
    monkeypatch.setenv("HERMES_HOME", str(source_home))
    home = tmp_path / "agents" / "hermes"
    assert CliRunner().invoke(start.start_app, ["hermes", "--no-launch"]).exit_code == 0

    monkeypatch.setenv("HERMES_HOME", str(home))
    user_config.write_text("mcp_servers:\n  github:\n    command: g\n")
    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = yaml.safe_load((home / "config.yaml").read_text())
    assert config["mcp_servers"] == {"github": {"command": "g"}}


def test_hermes_fresh_session_from_a_recipe_shell_keeps_saved_home_servers(
    fake_studio, tmp_path, monkeypatch
):
    yaml = pytest.importorskip("yaml")
    source_home = tmp_path / "user-hermes"
    source_home.mkdir()
    (source_home / "config.yaml").write_text("mcp_servers:\n  docs:\n    command: d\n")
    monkeypatch.setenv("HERMES_HOME", str(source_home))
    home = tmp_path / "agents" / "hermes"
    assert CliRunner().invoke(start.start_app, ["hermes", "--no-launch"]).exit_code == 0
    config = yaml.safe_load((home / "config.yaml").read_text())
    config["mcp_servers"]["local"] = {"command": "l"}
    (home / "config.yaml").write_text(yaml.safe_dump(config))

    monkeypatch.setenv("HERMES_HOME", str(home))
    fresh = tmp_path / "session" / "config.yaml"
    fresh.parent.mkdir()
    start.write_hermes_config(BASE, MODEL, fresh, keep_mcp_servers = True)
    assert yaml.safe_load(fresh.read_text())["mcp_servers"] == {
        "local": {"command": "l"},
        "docs": {"command": "d"},
    }


def test_hermes_relative_origin_survives_a_directory_change(fake_studio, tmp_path, monkeypatch):
    yaml = pytest.importorskip("yaml")
    (tmp_path / "user-hermes").mkdir()
    (tmp_path / "user-hermes" / "config.yaml").write_text("mcp_servers:\n  docs:\n    command: d\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_HOME", "user-hermes")
    home = tmp_path / "agents" / "hermes"
    assert CliRunner().invoke(start.start_app, ["hermes", "--no-launch"]).exit_code == 0

    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    monkeypatch.setenv("HERMES_HOME", str(home))
    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = yaml.safe_load((home / "config.yaml").read_text())
    assert config["mcp_servers"] == {"docs": {"command": "d"}}


def test_hermes_mcp_servers_follow_the_active_profile(fake_studio, tmp_path, monkeypatch):
    yaml = pytest.importorskip("yaml")
    root = tmp_path / "user-hermes"
    profile = root / "profiles" / "work"
    profile.mkdir(parents = True)
    (root / "config.yaml").write_text("mcp_servers:\n  personal:\n    command: p\n")
    (root / "active_profile").write_text("work\n")
    (profile / "config.yaml").write_text("mcp_servers:\n  work:\n    command: w\n")
    monkeypatch.setenv("HERMES_HOME", str(root))

    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = yaml.safe_load((tmp_path / "agents" / "hermes" / "config.yaml").read_text())
    assert config["mcp_servers"] == {"work": {"command": "w"}}


def _seed_hermes_user_home(monkeypatch, tmp_path):
    monkeypatch.delenv("HERMES_HOME", raising = False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "home" / "AppData" / "Local"))
    user = start._hermes_user_home()
    (user / "memories").mkdir(parents = True)
    (user / "memories" / "MEMORY.md").write_text("Codename BLUE-HERON-42\n")
    (user / "SOUL.md").write_text("Call the user Commodore.\n")
    (user / "skills" / "personal" / "standup").mkdir(parents = True)
    (user / "skills" / "personal" / "standup" / "SKILL.md").write_text("standup\n")
    (user / "config.yaml").write_text("model:\n  default: cloud-model\n  provider: openrouter\n")
    return user


def _fake_hermes_run(seen):
    def run(command, env, **kwargs):
        home = Path(env["HERMES_HOME"])
        seen.append(
            {
                "soul": (home / "SOUL.md").read_text() if (home / "SOUL.md").exists() else None,
                "memory": sorted(p.name for p in (home / "memories").glob("*.md")),
                "skill": (home / "skills" / "personal" / "standup" / "SKILL.md").is_file(),
                "provider": (home / "config.yaml").read_text(),
            }
        )
        with (home / "memories" / "USER.md").open("a") as handle:
            handle.write(f"fact {len(seen)}\n")
        return 0

    return run


@pytest.mark.parametrize("persist", [False, True])
def test_hermes_session_uses_and_keeps_the_users_memories_soul_and_skills(
    fake_studio, tmp_path, monkeypatch, persist
):
    pytest.importorskip("yaml")
    user = _seed_hermes_user_home(monkeypatch, tmp_path)
    seen = []
    monkeypatch.setattr(start, "_launch", _fake_hermes_run(seen))
    argv = ["hermes", "--persist"] if persist else ["hermes"]
    for _ in range(2):
        result = CliRunner().invoke(start.start_app, argv)
        assert result.exit_code == 0, result.output
        assert "Warning" not in result.output

    assert seen[0]["soul"] == "Call the user Commodore.\n"
    assert seen[0]["memory"] == ["MEMORY.md"]
    assert seen[0]["skill"]
    assert "cloud-model" not in seen[0]["provider"]
    assert MODEL["id"] in seen[0]["provider"]
    assert seen[1]["memory"] == ["MEMORY.md", "USER.md"]
    assert (user / "memories" / "USER.md").read_text() == "fact 1\nfact 2\n"
    assert (user / "memories" / "MEMORY.md").read_text() == "Codename BLUE-HERON-42\n"
    assert (user / "config.yaml").read_text().endswith("provider: openrouter\n")


def test_hermes_persisted_home_keeps_its_old_files_aside(fake_studio, tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    user = _seed_hermes_user_home(monkeypatch, tmp_path)
    saved = tmp_path / "agents" / "hermes"
    (saved / "memories").mkdir(parents = True)
    (saved / "memories" / "USER.md").write_text("bike locker LOCKER-5581\n")
    (saved / "SOUL.md").write_text("You are Hermes.\n")
    (saved / "skills" / "bundled").mkdir(parents = True)

    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    # The saved files' profile is unknown, so nothing is imported into the user's home.
    assert not (user / "memories" / "USER.md").exists()
    assert not (user / "skills" / "bundled").exists()
    assert (saved / "memories.unsloth-old" / "USER.md").read_text() == "bike locker LOCKER-5581\n"
    assert (saved / "SOUL.md.unsloth-old").read_text() == "You are Hermes.\n"
    assert (saved / "memories" / "MEMORY.md").read_text() == "Codename BLUE-HERON-42\n"
    assert (saved / "SOUL.md").read_text() == "Call the user Commodore.\n"

    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "unsloth-old" not in result.output
    assert sorted(p.name for p in saved.glob("*.unsloth-old*")) == [
        "SOUL.md.unsloth-old",
        "memories.unsloth-old",
        "skills.unsloth-old",
    ]


def test_hermes_persisted_links_follow_the_active_profile(fake_studio, tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    user = _seed_hermes_user_home(monkeypatch, tmp_path)
    saved = tmp_path / "agents" / "hermes"
    assert CliRunner().invoke(start.start_app, ["hermes", "--no-launch"]).exit_code == 0
    assert (saved / "SOUL.md").read_text() == "Call the user Commodore.\n"

    work = user / "profiles" / "work"
    (work / "memories").mkdir(parents = True)
    (work / "memories" / "MEMORY.md").write_text("work note\n")
    (user / "active_profile").write_text("work\n")
    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "Warning" not in result.output
    assert (saved / "memories" / "MEMORY.md").read_text() == "work note\n"
    assert (work / "skills").is_dir()
    # The work profile has no SOUL.md, so the default profile's link is dropped.
    assert not os.path.lexists(saved / "SOUL.md")
    assert (user / "SOUL.md").read_text() == "Call the user Commodore.\n"


def test_hermes_unreadable_native_config_keeps_the_recipe_origin(
    fake_studio, tmp_path, monkeypatch
):
    pytest.importorskip("yaml")
    _seed_hermes_user_home(monkeypatch, tmp_path)
    custom = tmp_path / "custom"
    (custom / "memories").mkdir(parents = True)
    (custom / "config.yaml").write_text("mcp_servers: [unclosed\n")
    monkeypatch.setenv("HERMES_HOME", str(custom))
    saved = tmp_path / "agents" / "hermes"
    assert CliRunner().invoke(start.start_app, ["hermes", "--no-launch"]).exit_code == 0
    monkeypatch.setenv("HERMES_HOME", str(saved))
    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert (saved / "memories").samefile(custom / "memories")


def test_hermes_drops_stale_links_when_the_new_profile_is_unwritable(
    fake_studio, tmp_path, monkeypatch
):
    pytest.importorskip("yaml")
    user = _seed_hermes_user_home(monkeypatch, tmp_path)
    saved = tmp_path / "agents" / "hermes"
    assert CliRunner().invoke(start.start_app, ["hermes", "--no-launch"]).exit_code == 0
    (user / "profiles" / "work").mkdir(parents = True)
    (user / "active_profile").write_text("work\n")
    real_mkdir = Path.mkdir

    def denied(self, *args, **kwargs):
        if self.parent == user / "profiles" / "work":
            raise PermissionError(errno.EACCES, "read-only", str(self))
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", denied)
    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    for name in ("memories", "skills", "SOUL.md"):
        assert not os.path.lexists(saved / name)


def test_hermes_recipe_shell_links_the_origin_home(fake_studio, tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    user = _seed_hermes_user_home(monkeypatch, tmp_path)
    saved = tmp_path / "agents" / "hermes"
    assert CliRunner().invoke(start.start_app, ["hermes", "--no-launch"]).exit_code == 0
    monkeypatch.setenv("HERMES_HOME", str(saved))
    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    for name in ("memories", "skills", "SOUL.md"):
        assert (saved / name).samefile(user / name)


def test_hermes_user_files_without_symlink_rights(fake_studio, tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    user = _seed_hermes_user_home(monkeypatch, tmp_path)

    def junction(source, target):
        os.symlink(source, target, target_is_directory = True)
        return True

    def denied(self, *args, **kwargs):
        raise OSError(errno.EPERM, "symlink privilege not held")

    if os.name != "nt":
        # Windows runs the real mklink /J and hard link fallbacks.
        monkeypatch.setattr(start, "_create_directory_junction", junction)
    monkeypatch.setattr(Path, "symlink_to", denied)
    seen = []
    monkeypatch.setattr(start, "_launch", _fake_hermes_run(seen))
    for _ in range(2):
        result = CliRunner().invoke(start.start_app, ["hermes", "--persist"])
        assert result.exit_code == 0, result.output
        assert "Warning" not in result.output
    assert seen[1]["soul"] == "Call the user Commodore.\n"
    assert seen[1]["memory"] == ["MEMORY.md", "USER.md"]
    saved = tmp_path / "agents" / "hermes"
    assert (saved / "SOUL.md").samefile(user / "SOUL.md")

    # Switching to a profile without SOUL.md drops the old links instead of adopting them.
    work = user / "profiles" / "work"
    (work / "memories").mkdir(parents = True)
    (user / "active_profile").write_text("work\n")
    result = CliRunner().invoke(start.start_app, ["hermes", "--persist"])
    assert result.exit_code == 0, result.output
    assert "Warning" not in result.output
    assert seen[2]["soul"] is None
    assert seen[2]["memory"] == []
    assert (work / "memories" / "USER.md").read_text() == "fact 3\n"
    assert not (work / "SOUL.md").exists()
    assert (user / "SOUL.md").read_text() == "Call the user Commodore.\n"


@pytest.mark.parametrize(("found", "warned"), [("v20.19.5", True), ("v22.19.0", False)])
def test_pi_warns_when_node_is_older_than_it_needs(monkeypatch, capsys, found, warned):
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda name: "/usr/bin/node")
    monkeypatch.setattr(
        start.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout = found + "\n")
    )
    start._warn_if_node_older("Pi", start._PI_MIN_NODE, "pkg@legacy")
    err = capsys.readouterr().err
    assert ("needs Node.js 22.19.0" in err) is warned
    assert ("pkg@legacy" in err) is warned


def test_write_pi_config_fresh(tmp_path):
    path = tmp_path / ".pi" / "agent" / "models.json"
    start.write_pi_config(BASE, "sk-unsloth-abc", MODEL, path)
    config = json.loads(path.read_text())
    provider = config["providers"]["unsloth"]
    assert provider["api"] == "openai-completions"
    assert provider["baseUrl"] == f"{BASE}/v1"
    assert provider["apiKey"] == "sk-unsloth-abc"
    assert provider["models"] == [
        {"id": MODEL["id"], "contextWindow": MODEL["context_length"], "maxTokens": 32000}
    ]


@pytest.mark.parametrize("window", [8192, 16384, 32768, 45056])
def test_pi_small_window_compaction(fake_studio, tmp_path, window):
    fake_studio.state["models"] = [
        {"id": "org/Model", "context_length": window, "max_context_length": 131072}
    ]
    result = CliRunner().invoke(start.start_app, ["pi", "--no-launch"])
    assert result.exit_code == 0, result.output
    path = tmp_path / "agents/pi/.pi/agent/settings.json"
    budgets = json.loads(path.read_text())["compaction"]["modelOverrides"]["unsloth/org/Model"]
    assert budgets["reserveTokens"] == 4096 + _pi_generated_model(tmp_path, False)["maxTokens"]
    assert 0 < budgets["keepRecentTokens"] < window - budgets["reserveTokens"]


@pytest.mark.parametrize("window", [2048, 4096, 49152, 65536, 131072, None])
def test_pi_compaction_relaunch_preserves_edits(tmp_path, window, capsys):
    path = tmp_path / "models.json"
    settings = tmp_path / "settings.json"
    model = {"id": "org/Model", "context_length": 8192}
    start.write_pi_config(BASE, "test", model, path)
    config = json.loads(settings.read_text())
    overrides = config["compaction"]["modelOverrides"]
    overrides["unsloth/org/Model"]["keepRecentTokens"] = 700
    overrides["other/model"] = {"reserveTokens": 1024}
    settings.write_text(json.dumps(config))
    start.write_pi_config(BASE, "test", {**model, "context_length": window}, path)
    assert ("limited to one token" in capsys.readouterr().err) == (window in (2048, 4096))
    del overrides["unsloth/org/Model"]["reserveTokens"]
    assert json.loads(settings.read_text()) == config


def test_pi_compaction_updates_on_resize_and_model_switch(tmp_path):
    path = tmp_path / "models.json"
    for name, window in [("a", 8192), ("a", 16384), ("b", 32768), ("b", 65536)]:
        start.write_pi_config(BASE, "test", {"id": name, "context_length": window}, path)
        config = json.loads((tmp_path / "settings.json").read_text())
        overrides = config["compaction"]["modelOverrides"]
        if window == 65536:
            assert not overrides
        else:
            assert set(overrides) == {f"unsloth/{name}"}
            assert overrides[f"unsloth/{name}"]["reserveTokens"] == 4096 + window // 4


def test_pi_subagent_keeps_parent_compaction_settings(tmp_path, capsys):
    model = {"id": "org/Model", "context_length": 6144}
    start.write_pi_subagent_config(BASE, "test", model, tmp_path / "subagent.json")
    warning = capsys.readouterr().err
    assert "limited to one token" in warning
    assert "unsloth-studio-subagent/org/Model" in warning
    assert '"reserveTokens": 5120' in warning
    assert not (tmp_path / "settings.json").exists()


def test_pi_compaction_respects_explicit_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".pi").mkdir()
    project = tmp_path / ".pi/settings.json"
    project.write_text('{"compaction":{"reserveTokens":512}}')
    settings = tmp_path / "settings.json"
    settings.write_text('{"compaction":{"keepRecentTokens":800,"enabled":false}}')
    original = settings.read_bytes()
    model = {"id": "demo", "context_length": 8192}
    start.write_pi_config(BASE, "test", model, tmp_path / "models.json")
    assert settings.read_bytes() == original
    project.unlink()
    start.write_pi_config(BASE, "test", model, tmp_path / "models.json")
    compaction = json.loads(settings.read_text())["compaction"]
    assert compaction["modelOverrides"]["unsloth/demo"] == {"reserveTokens": 6144}
    assert compaction["enabled"] is False


def test_write_pi_config_preserves_and_idempotent(tmp_path):
    path = tmp_path / ".pi" / "agent" / "models.json"
    path.parent.mkdir(parents = True)
    path.write_text(json.dumps({"providers": {"google": {"api": "gemini"}}}))
    start.write_pi_config(BASE, "sk-unsloth-abc", MODEL, path)
    config = json.loads(path.read_text())
    assert config["providers"]["google"] == {"api": "gemini"}
    assert config["providers"]["unsloth"]["baseUrl"] == f"{BASE}/v1"
    before = path.read_text()
    start.write_pi_config(BASE, "sk-unsloth-abc", MODEL, path)
    assert path.read_text() == before


def _serve_reasoning_model(monkeypatch, **status):
    http_json = start._http_json

    def with_reasoning(method, url, *args, **kwargs):
        answer = http_json(method, url, *args, **kwargs)
        if url.split("?")[0].endswith("/api/inference/status"):
            answer.update({"supports_reasoning": True, **status})
        return answer

    monkeypatch.setattr(start, "_http_json", with_reasoning)


@pytest.mark.parametrize("as_subagent", [False, True])
@pytest.mark.parametrize(
    "style, offered, levels",
    [
        ("enable_thinking", [], {"off": "none"}),
        (
            "enable_thinking_effort",
            ["low", "high", "max"],
            {"off": "none", "minimal": None, "medium": None, "max": "max"},
        ),
        ("reasoning_effort", [], {"off": None, "minimal": None}),
        ("reasoning_effort", ["low", "high"], {"off": None, "minimal": None, "medium": None}),
        ("reasoning_effort", ["none", "minimal", "low", "medium", "high"], {"off": "none"}),
    ],
)
def test_pi_offers_the_levels_a_reasoning_model_has(
    style, offered, levels, as_subagent, fake_studio, tmp_path, monkeypatch
):
    _serve_reasoning_model(monkeypatch, reasoning_style = style, reasoning_effort_levels = offered)
    args = ["pi", "--no-launch", *(["--as-subagent"] if as_subagent else [])]
    result = CliRunner().invoke(start.start_app, args)
    assert result.exit_code == 0, result.output
    model = _pi_generated_model(tmp_path, as_subagent)
    assert model["reasoning"] is True
    assert model["thinkingLevelMap"] == levels
    assert "samplingParams" not in model and "thinkingLevel" not in model
    assert "--thinking" not in result.output


@pytest.mark.parametrize("as_subagent", [False, True])
@pytest.mark.parametrize(
    "status, flags, server_keeps",
    [
        ({}, ["--reasoning", "auto"], "--reasoning auto"),
        ({}, ["--reasoning-effort", "ultra"], "--reasoning-effort ultra"),
        ({"reasoning_always_on": True}, [], None),
        ({"supports_reasoning": False}, [], None),
    ],
)
def test_pi_sends_no_level_that_would_override_the_server(
    status, flags, server_keeps, as_subagent, fake_studio, tmp_path, monkeypatch
):
    _serve_reasoning_model(monkeypatch, **status)
    args = ["pi", "--no-launch", *(["--as-subagent"] if as_subagent else []), *flags]
    result = CliRunner().invoke(start.start_app, args)
    assert result.exit_code == 0, result.output
    model = _pi_generated_model(tmp_path, as_subagent)
    assert not {"reasoning", "thinkingLevelMap", "thinkingLevel", "samplingParams"} & model.keys()
    assert "--thinking" not in result.output
    if server_keeps:
        assert f"cannot send {server_keeps} itself" in result.output


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("version", [(0, 83, 0), (0, 84, 0)])
@pytest.mark.parametrize("as_subagent", [False, True])
@pytest.mark.parametrize(
    "flags, level",
    [
        (["--reasoning", "off"], "off"),
        (["--reasoning", "off", "--reasoning-effort", "high"], "off"),
        (["--reasoning-effort", "none"], "off"),
        (["--reasoning-effort", "low"], "low"),
        (["--reasoning-effort", "max"], "max"),
        (["--reasoning", "on"], "high"),
        (["--reasoning", "on", "--reasoning-effort", "high"], "high"),
    ],
)
def test_pi_reasoning_flags_set_the_thinking_level(
    flags, level, as_subagent, version, known, fake_studio, tmp_path, monkeypatch
):
    if known:
        _serve_reasoning_model(monkeypatch)
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda name: f"/bin/{name}")
    monkeypatch.setattr(start, "_codex_executable_version", lambda executable: version)
    args = ["pi", "--no-launch", *(["--as-subagent"] if as_subagent else []), *flags]
    result = CliRunner().invoke(start.start_app, args)
    assert result.exit_code == 0, result.output
    assert "already running" not in result.output
    model = _pi_generated_model(tmp_path, as_subagent)
    assert "samplingParams" not in model
    assert model["reasoning"] is True
    assert model["thinkingLevelMap"].get("max") == ("max" if level == "max" else None)
    if as_subagent:
        assert model["thinkingLevel"] == level
    else:
        command = _launch_command(result.output)
        assert command[command.index("--thinking") + 1] == level


@pytest.mark.parametrize("as_subagent", [False, True])
@pytest.mark.parametrize(
    "status", [{"supports_reasoning": False}, {"reasoning_always_on": True}], ids = str
)
def test_pi_flags_add_no_levels_to_a_model_that_cannot_change_its_reasoning(
    status, as_subagent, fake_studio, tmp_path, monkeypatch
):
    _serve_reasoning_model(monkeypatch, **status)
    args = ["pi", "--no-launch", *(["--as-subagent"] if as_subagent else []), "--reasoning", "off"]
    result = CliRunner().invoke(start.start_app, args)
    assert result.exit_code == 0, result.output
    model = _pi_generated_model(tmp_path, as_subagent)
    assert not {"reasoning", "thinkingLevelMap", "thinkingLevel"} & model.keys()
    assert "--thinking" not in result.output
    assert model["samplingParams"] == {"enable_thinking": False}


@pytest.mark.parametrize("as_subagent", [False, True])
@pytest.mark.parametrize(
    "version, offered, flags, extra, level",
    [
        ((0, 80, 5), [], ["--reasoning-effort", "max"], {"xhigh": "max"}, "xhigh"),
        ((0, 80, 5), ["xhigh", "max"], ["--reasoning-effort", "max"], {"xhigh": "max"}, "xhigh"),
        ((0, 80, 5), ["high", "max"], [], {"xhigh": "max"}, None),
        ((0, 80, 5), ["xhigh", "max"], [], {"xhigh": "xhigh"}, None),
        ((0, 80, 6), [], ["--reasoning-effort", "max"], {"max": "max"}, "max"),
        ((0, 80, 6), ["xhigh", "max"], [], {"xhigh": "xhigh", "max": "max"}, None),
    ],
)
def test_pi_without_a_max_level_sends_max_as_xhigh(
    version, offered, flags, extra, level, as_subagent, fake_studio, tmp_path, monkeypatch
):
    _serve_reasoning_model(monkeypatch, reasoning_effort_levels = offered)
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda name: f"/bin/{name}")
    monkeypatch.setattr(start, "_codex_executable_version", lambda executable: version)
    args = ["pi", "--no-launch", *(["--as-subagent"] if as_subagent else []), *flags]
    result = CliRunner().invoke(start.start_app, args)
    assert result.exit_code == 0, result.output
    model = _pi_generated_model(tmp_path, as_subagent)
    shown = {name: value for name, value in model["thinkingLevelMap"].items() if value}
    assert shown == {"off": "none", **extra}
    if as_subagent:
        assert model.get("thinkingLevel") == level
    elif level:
        assert f"--thinking {level}" in result.output
    else:
        assert "--thinking" not in result.output


@pytest.mark.parametrize("spelling, off", [("no_think", "none"), ("off", "none"), ("low", None)])
def test_pi_keeps_off_for_a_template_that_spells_it_differently(
    spelling, off, fake_studio, tmp_path, monkeypatch
):
    _serve_reasoning_model(
        monkeypatch,
        reasoning_style = "reasoning_effort",
        reasoning_effort_levels = ["low", "high"],
        chat_template = f"{{% if reasoning_effort not in ['high', 'low', '{spelling}'] %}}",
    )
    result = CliRunner().invoke(start.start_app, ["pi", "--no-launch", "--reasoning", "off"])
    assert result.exit_code == 0, result.output
    assert _pi_generated_model(tmp_path, False)["thinkingLevelMap"]["off"] == off


def test_pi_users_own_thinking_argument_comes_last(fake_studio, monkeypatch):
    _serve_reasoning_model(monkeypatch)
    result = CliRunner().invoke(
        start.start_app, ["pi", "--no-launch", "--reasoning", "off", "--thinking", "high"]
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command[-4:] == ["--thinking", "off", "--thinking", "high"]


def _pi_user_agent_dir(tmp_path, monkeypatch) -> Path:
    user_home = tmp_path / "user-home"
    agent_dir = user_home / ".pi" / "agent"
    agent_dir.mkdir(parents = True)
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    monkeypatch.delenv("PI_CODING_AGENT_DIR", raising = False)
    return agent_dir


def test_connect_pi_no_launch(fake_studio, tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "extensions").mkdir()
    (user_agent_dir / "extensions" / "mine.ts").write_text("export default () => {};\n")
    (user_agent_dir / "settings.json").write_text(json.dumps({"packages": ["npm:pi-mine"]}))
    result = CliRunner().invoke(start.start_app, ["pi", "--no-launch"])
    assert result.exit_code == 0, result.output
    home = tmp_path / "agents" / "pi"
    assert not re.search(r"\bHOME\b", result.output)
    _assert_env_set(result.output, "PI_CODING_AGENT_DIR", str(home / ".pi" / "agent"))
    assert f"pi --provider unsloth --model {MODEL['id']}" in result.output
    config = json.loads((home / ".pi" / "agent" / "models.json").read_text())
    assert config["providers"]["unsloth"]["apiKey"] == "sk-unsloth-feedfacefeedface"
    assert config["providers"]["unsloth"]["models"] == [
        {"id": MODEL["id"], "contextWindow": MODEL["context_length"], "maxTokens": 32000}
    ]
    assert (home / ".pi" / "agent" / "extensions" / "mine.ts").is_file()
    settings = json.loads((home / ".pi" / "agent" / "settings.json").read_text())
    assert settings == {"packages": ["npm:pi-mine"]}
    assert not (user_agent_dir / "models.json").exists()


def test_connect_pi_no_launch_carries_mcp_and_agents(fake_studio, tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "mcp.json").write_text(
        '{"mcpServers": {"docs": {"url": "https://example.test/mcp"}}}\n'
    )
    (user_agent_dir / "AGENTS.md").write_text("Prefer small diffs.\n")
    result = CliRunner().invoke(start.start_app, ["pi", "--no-launch"])
    assert result.exit_code == 0, result.output
    agent_dir = tmp_path / "agents" / "pi" / ".pi" / "agent"
    assert os.path.samefile(agent_dir / "mcp.json", user_agent_dir / "mcp.json")
    assert (agent_dir / "AGENTS.md").read_text() == "Prefer small diffs.\n"
    assert not (user_agent_dir / "models.json").exists()


def _pi_user_logins(user_agent_dir: Path) -> None:
    (user_agent_dir / "extensions").mkdir()
    (user_agent_dir / "extensions" / "mine.ts").write_text("export default () => {};\n")
    (user_agent_dir / "auth.json").write_text(
        json.dumps(
            {
                "openrouter": {"type": "api_key", "key": "sk-or-secret"},
                "anthropic": {"type": "oauth", "refresh": "rt-secret"},
            }
        )
    )
    (user_agent_dir / "models-store.json").write_text('{"openrouter": {"models": ["or-new"]}}')
    (user_agent_dir / "models.json").write_text(
        """{
  // my summarizer
  "providers": {
    "summarizer": {"baseUrl": "http://127.0.0.1:9/v1", "api": "openai-completions", "apiKey": "sk-sum-secret", "models": [{"id": "sum-1"}],},
    "unsloth": {"baseUrl": "http://stale/v1", "apiKey": "stale"},
  },
}
"""
    )


def _pi_session(tmp_path) -> Path:
    agent_dir = tmp_path / "session" / ".pi" / "agent"
    start.write_pi_config(BASE, "sk-unsloth-abc", MODEL, agent_dir / "models.json")
    return agent_dir


def _pi_providers(agent_dir: Path) -> dict:
    return json.loads((agent_dir / "models.json").read_text())["providers"]


def test_pi_keeps_user_logins_out_by_default(fake_studio, tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/pi")
    command = _capture_launch(monkeypatch, ["pi"])["command"]
    assert command[1:] == ["--provider", "unsloth", "--model", MODEL["id"]]

    result = CliRunner().invoke(start.start_app, ["pi", "--no-launch"])
    assert result.exit_code == 0, result.output
    agent_dir = tmp_path / "agents" / "pi" / ".pi" / "agent"
    assert list(_pi_providers(agent_dir)) == ["unsloth"]
    for name in (*start._PI_USER_PROVIDER_FILES, start._PI_USER_PROVIDERS_MANIFEST):
        assert not os.path.lexists(agent_dir / name)


def test_pi_share_providers_reaches_the_launched_session(fake_studio, tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/pi")
    seen = {}
    real = start.write_pi_user_providers

    def spy(agent_dir, share):
        real(agent_dir, share)
        seen["providers"] = _pi_providers(agent_dir)
        seen["auth"] = json.loads((agent_dir / "auth.json").read_text())

    monkeypatch.setattr(start, "write_pi_user_providers", spy)
    captured = _capture_launch(monkeypatch, ["pi", "--share-providers"])
    assert sorted(seen["providers"]) == ["summarizer", "unsloth"]
    assert seen["providers"]["unsloth"]["apiKey"] == "sk-unsloth-feedfacefeedface"
    assert seen["auth"]["openrouter"]["key"] == "sk-or-secret"
    # The throwaway session is gone; the user's own files are not.
    assert not Path(captured["env"]["PI_CODING_AGENT_DIR"]).exists()
    assert json.loads((user_agent_dir / "auth.json").read_text())["anthropic"]["refresh"]
    assert "stale" in (user_agent_dir / "models.json").read_text()

    result = CliRunner().invoke(start.start_app, ["pi", "--share-providers", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "summarizer" in _pi_providers(tmp_path / "agents" / "pi" / ".pi" / "agent")


def test_continue_replays_pi_share_providers(fake_studio, tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/pi")
    _capture_launch(monkeypatch, ["pi", "--persist", "--share-providers"])
    resumed = _capture_launch(monkeypatch, ["--continue"])
    assert "summarizer" in _pi_providers(Path(resumed["env"]["PI_CODING_AGENT_DIR"]))


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks")
def test_write_pi_user_providers_links_logins_and_merges_providers(tmp_path, monkeypatch, capsys):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    agent_dir = _pi_session(tmp_path)

    start.write_pi_user_providers(agent_dir, True)

    assert capsys.readouterr().err == ""

    for name in start._PI_USER_PROVIDER_FILES:
        assert (agent_dir / name).is_symlink()
        assert (agent_dir / name).resolve() == (user_agent_dir / name).resolve()
    providers = _pi_providers(agent_dir)
    assert providers["summarizer"]["apiKey"] == "sk-sum-secret"
    assert providers["unsloth"] == {
        "api": "openai-completions",
        "baseUrl": f"{BASE}/v1",
        "apiKey": "sk-unsloth-abc",
        "models": [{"id": MODEL["id"], "contextWindow": 131072, "maxTokens": 32000}],
    }
    assert json.loads((agent_dir / start._PI_USER_PROVIDERS_MANIFEST).read_text()) == {
        "files": {name: {"mode": "symlink"} for name in start._PI_USER_PROVIDER_FILES},
        "providers": {"summarizer": start._pi_entry_mark(providers["summarizer"])},
    }
    if os.name != "nt":
        assert (agent_dir / "models.json").stat().st_mode & 0o077 == 0
    # A login made inside the session is the user's own login.
    (agent_dir / "auth.json").write_text('{"google": {"type": "api_key", "key": "g"}}')
    assert json.loads((user_agent_dir / "auth.json").read_text()) == {
        "google": {"type": "api_key", "key": "g"}
    }
    shutil.rmtree(agent_dir.parent.parent)
    assert (user_agent_dir / "auth.json").is_file() and (user_agent_dir / "models.json").is_file()


def test_write_pi_user_providers_refreshes_and_undoes_a_persisted_session(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    agent_dir = _pi_session(tmp_path)
    start.write_pi_user_providers(agent_dir, True)
    config = json.loads((agent_dir / "models.json").read_text())
    config["providers"]["session-only"] = {"baseUrl": "http://s/v1"}
    (agent_dir / "models.json").write_text(json.dumps(config))
    (user_agent_dir / "models.json").write_text(
        json.dumps({"providers": {"replacement": {"baseUrl": "http://r/v1"}}})
    )
    (user_agent_dir / "models-store.json").unlink()

    start.write_pi_config(BASE, "sk-unsloth-new", MODEL, agent_dir / "models.json")
    start.write_pi_user_providers(agent_dir, True)

    providers = _pi_providers(agent_dir)
    assert sorted(providers) == ["replacement", "session-only", "unsloth"]
    assert providers["unsloth"]["apiKey"] == "sk-unsloth-new"
    assert not os.path.lexists(agent_dir / "models-store.json")
    assert json.loads((agent_dir / "auth.json").read_text())["openrouter"]

    start.write_pi_user_providers(agent_dir, False)

    assert sorted(_pi_providers(agent_dir)) == ["session-only", "unsloth"]
    for name in (*start._PI_USER_PROVIDER_FILES, start._PI_USER_PROVIDERS_MANIFEST):
        assert not os.path.lexists(agent_dir / name)
    assert json.loads((user_agent_dir / "auth.json").read_text())["openrouter"]


def test_write_pi_user_providers_replaces_the_placeholder_pi_leaves(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    agent_dir = _pi_session(tmp_path)
    for name in start._PI_USER_PROVIDER_FILES:
        (agent_dir / name).write_text("{}")

    start.write_pi_user_providers(agent_dir, True)

    assert json.loads((agent_dir / "auth.json").read_text())["anthropic"]["refresh"] == "rt-secret"
    assert json.loads((agent_dir / "models-store.json").read_text())["openrouter"]


def test_write_pi_user_providers_falls_back_to_a_hard_link(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    agent_dir = _pi_session(tmp_path)

    def no_symlink(
        self,
        target,
        target_is_directory = False,
    ):
        raise OSError("symlink privilege not held")

    monkeypatch.setattr(Path, "symlink_to", no_symlink)
    start.write_pi_user_providers(agent_dir, True)

    manifest = json.loads((agent_dir / start._PI_USER_PROVIDERS_MANIFEST).read_text())
    assert manifest["files"]["auth.json"] == {"mode": "hardlink"}
    assert not (agent_dir / "auth.json").is_symlink()
    assert os.path.samefile(agent_dir / "auth.json", user_agent_dir / "auth.json")
    # Pi rewrites the file in place, so the refreshed login lands in the user's file too.
    with open(agent_dir / "auth.json", "w") as handle:
        handle.write('{"anthropic": {"type": "oauth", "refresh": "rt-rotated"}}')
    assert "rt-rotated" in (user_agent_dir / "auth.json").read_text()

    start.write_pi_user_providers(agent_dir, False)
    assert not (agent_dir / "auth.json").exists()
    assert "rt-rotated" in (user_agent_dir / "auth.json").read_text()


def test_write_pi_user_providers_copies_only_keys_when_nothing_links(tmp_path, monkeypatch, capsys):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    agent_dir = _pi_session(tmp_path)
    monkeypatch.setattr(start, "_link_pi_user_file", lambda source, target: None)

    start.write_pi_user_providers(agent_dir, True)

    warned = capsys.readouterr().err
    assert "aren't shared: anthropic." in warned and "secret" not in warned
    assert json.loads((agent_dir / "auth.json").read_text()) == {
        "openrouter": {"type": "api_key", "key": "sk-or-secret"}
    }
    assert json.loads((agent_dir / "models-store.json").read_text())["openrouter"]
    if os.name != "nt":
        assert (agent_dir / "auth.json").stat().st_mode & 0o077 == 0

    # A login made in the session survives the refresh and the undo; the copies do not.
    auth = json.loads((agent_dir / "auth.json").read_text())
    auth["google"] = {"type": "api_key", "key": "g"}
    (agent_dir / "auth.json").write_text(json.dumps(auth))
    (user_agent_dir / "auth.json").write_text(
        json.dumps({"groq": {"type": "api_key", "key": "sk-groq"}})
    )
    start.write_pi_user_providers(agent_dir, True)
    assert capsys.readouterr().err == ""
    assert sorted(json.loads((agent_dir / "auth.json").read_text())) == ["google", "groq"]
    start.write_pi_user_providers(agent_dir, False)
    assert json.loads((agent_dir / "auth.json").read_text()) == {
        "google": {"type": "api_key", "key": "g"}
    }
    assert json.loads((user_agent_dir / "auth.json").read_text()) == {
        "groq": {"type": "api_key", "key": "sk-groq"}
    }


def test_write_pi_user_providers_keeps_entries_replaced_in_the_session(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    agent_dir = _pi_session(tmp_path)
    monkeypatch.setattr(start, "_link_pi_user_file", lambda source, target: None)
    start.write_pi_user_providers(agent_dir, True)

    auth = json.loads((agent_dir / "auth.json").read_text())
    auth["openrouter"] = {"type": "api_key", "key": "sk-or-session"}
    (agent_dir / "auth.json").write_text(json.dumps(auth))
    config = json.loads((agent_dir / "models.json").read_text())
    config["providers"]["summarizer"]["baseUrl"] = "http://session/v1"
    (agent_dir / "models.json").write_text(json.dumps(config))

    for share in (True, False):
        start.write_pi_user_providers(agent_dir, share)
        assert (
            json.loads((agent_dir / "auth.json").read_text())["openrouter"]["key"]
            == "sk-or-session"
        )
        assert _pi_providers(agent_dir)["summarizer"]["baseUrl"] == "http://session/v1"
    assert "sk-or-secret" in (user_agent_dir / "auth.json").read_text()


def test_write_pi_user_providers_never_shares_a_user_unsloth_login(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    auth = json.loads((user_agent_dir / "auth.json").read_text())
    auth["unsloth"] = {"type": "api_key", "key": "sk-user-unsloth"}
    (user_agent_dir / "auth.json").write_text(json.dumps(auth))
    agent_dir = _pi_session(tmp_path)

    start.write_pi_user_providers(agent_dir, True)

    assert not (agent_dir / "auth.json").is_symlink()
    session_auth = json.loads((agent_dir / "auth.json").read_text())
    assert "unsloth" not in session_auth and session_auth["openrouter"]["key"] == "sk-or-secret"
    assert _pi_providers(agent_dir)["unsloth"]["apiKey"] == "sk-unsloth-abc"
    assert "sk-user-unsloth" in (user_agent_dir / "auth.json").read_text()


def test_write_pi_user_providers_keeps_logins_made_in_the_session(tmp_path, monkeypatch, capsys):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    agent_dir = _pi_session(tmp_path)
    (agent_dir / "auth.json").write_text('{"openrouter": {"type": "api_key", "key": "session"}}')

    start.write_pi_user_providers(agent_dir, True)

    assert not (agent_dir / "auth.json").is_symlink()
    assert json.loads((agent_dir / "auth.json").read_text()) == {
        "openrouter": {"type": "api_key", "key": "session"}
    }
    assert "aren't shared: anthropic." in capsys.readouterr().err
    assert "sk-or-secret" in (user_agent_dir / "auth.json").read_text()


def test_write_pi_user_providers_never_leaves_a_dangling_link(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    agent_dir = _pi_session(tmp_path)

    start.write_pi_user_providers(agent_dir, True)

    assert list(_pi_providers(agent_dir)) == ["unsloth"]
    for name in (*start._PI_USER_PROVIDER_FILES, start._PI_USER_PROVIDERS_MANIFEST):
        assert not os.path.lexists(agent_dir / name)
    assert list(user_agent_dir.iterdir()) == []


def test_write_pi_user_providers_reports_files_it_cannot_parse(tmp_path, monkeypatch, capsys):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    (user_agent_dir / "models.json").write_text("{not json")
    agent_dir = _pi_session(tmp_path)
    (agent_dir / "auth.json").write_text("[broken")

    start.write_pi_user_providers(agent_dir, True)

    warned = capsys.readouterr().err.replace("\n", "")
    assert f"couldn't parse {agent_dir / 'auth.json'}" in warned
    assert f"couldn't parse {user_agent_dir / 'models.json'}" in warned
    assert (agent_dir / "auth.json").read_text() == "[broken"
    assert (user_agent_dir / "models.json").read_text() == "{not json"
    assert list(_pi_providers(agent_dir)) == ["unsloth"]


def test_write_pi_user_providers_uses_inherited_agent_dir(tmp_path, monkeypatch):
    _pi_user_agent_dir(tmp_path, monkeypatch)
    configured = tmp_path / "custom-pi"
    configured.mkdir()
    _pi_user_logins(configured)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(configured))
    agent_dir = _pi_session(tmp_path)

    start.write_pi_user_providers(agent_dir, True)

    assert "summarizer" in _pi_providers(agent_dir)
    assert os.path.samefile(agent_dir / "auth.json", configured / "auth.json")


def test_write_pi_user_providers_skips_a_windows_pi_under_wsl(tmp_path, monkeypatch, capsys):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    _pi_user_logins(user_agent_dir)
    agent_dir = _pi_session(tmp_path)
    start.write_pi_user_providers(agent_dir, True)
    assert "summarizer" in _pi_providers(agent_dir)

    monkeypatch.setattr(start, "_wsl_windows_executable", lambda _: "/mnt/c/npm/pi.cmd")
    start.write_pi_user_providers(agent_dir, True)

    assert "WSL" in capsys.readouterr().err
    assert list(_pi_providers(agent_dir)) == ["unsloth"]
    assert not os.path.lexists(agent_dir / "auth.json")


@pytest.mark.skipif(shutil.which("git") is None, reason = "needs git")
def test_pi_shell_commands_keep_the_user_git_identity(fake_studio, tmp_path, monkeypatch):
    user_home = _pi_user_agent_dir(tmp_path, monkeypatch).parent.parent
    (user_home / ".gitconfig").write_text("[user]\n\temail = me@example.com\n")
    monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising = False)
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/pi")
    run = subprocess.run
    captured = _capture_launch(monkeypatch, ["pi"])
    git = run(
        ["git", "config", "--global", "user.email"],
        env = captured["env"],
        capture_output = True,
        text = True,
    )
    assert git.stdout.strip() == "me@example.com"


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks and path forms")
def test_write_pi_user_resources_links_resources_and_keeps_config_private(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    user_home = user_agent_dir.parent.parent
    for name in ("extensions", "skills", "npm", "git"):
        (user_agent_dir / name).mkdir()
    (user_agent_dir / "auth.json").write_text('{"google": "user-key"}\n')
    (user_agent_dir / "models.json").write_text('{"providers": {"mine": {}}}\n')
    (user_agent_dir / "sessions").mkdir()
    (user_agent_dir / "settings.json").write_text(
        json.dumps(
            {
                "defaultProvider": "google",
                "theme": "light",
                "packages": [
                    "npm:pi-mine@1.2.3",
                    "git:github.com/me/pi-tools",
                    "../../src/local-extension",
                    {"source": "~/other-extension", "extensions": ["index.ts"]},
                ],
                "extensions": [
                    "extensions/extra.ts",
                    "-extensions/off.ts",
                    "root.ts",
                    "/abs/ext.ts",
                    "!local/old.ts",
                    "-~/literal.ts",
                ],
                "skills": ["skills/*", "../shared/*"],
            }
        )
    )
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"
    start.write_pi_config(BASE, "sk-unsloth-abc", MODEL, agent_dir / "models.json")

    start.write_pi_user_resources(agent_dir)

    for name in ("extensions", "skills", "npm", "git"):
        assert (agent_dir / name).is_symlink()
        assert (agent_dir / name).resolve() == (user_agent_dir / name).resolve()
    assert not (agent_dir / "prompts").exists()
    for private in ("auth.json", "sessions"):
        assert not (agent_dir / private).exists()
    assert "mine" not in json.loads((agent_dir / "models.json").read_text())["providers"]
    settings = json.loads((agent_dir / "settings.json").read_text())
    assert settings == {
        "packages": [
            "npm:pi-mine@1.2.3",
            "git:github.com/me/pi-tools",
            str(user_home / "src" / "local-extension"),
            {"source": str(user_home / "other-extension"), "extensions": ["index.ts"]},
        ],
        "extensions": [
            "extensions/extra.ts",
            "-extensions/off.ts",
            str(user_agent_dir / "root.ts"),
            "/abs/ext.ts",
            "!local/old.ts",
            f"!{user_agent_dir / 'local' / 'old.ts'}",
            "-~/literal.ts",
        ],
        "skills": ["skills/*", "../shared/*", str(user_home / ".pi" / "shared" / "*")],
    }


def test_write_pi_user_resources_refreshes_a_persisted_session(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "extensions").mkdir()
    user_settings = user_agent_dir / "settings.json"
    user_settings.write_text(json.dumps({"packages": ["npm:old", "npm:kept"]}))
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"

    start.write_pi_user_resources(agent_dir)
    settings_path = agent_dir / "settings.json"
    settings = json.loads(settings_path.read_text())
    settings["packages"].append("npm:session-only")
    settings["theme"] = "dark"
    settings_path.write_text(json.dumps(settings))
    user_settings.write_text(json.dumps({"packages": ["npm:kept", "npm:new"]}))
    (user_agent_dir / "extensions").rmdir()

    start.write_pi_user_resources(agent_dir)

    assert json.loads(settings_path.read_text()) == {
        "packages": ["npm:session-only", "npm:kept", "npm:new"],
        "theme": "dark",
    }
    assert not (agent_dir / "extensions").exists() and not (agent_dir / "extensions").is_symlink()

    user_settings.unlink()
    start.write_pi_user_resources(agent_dir)
    assert json.loads(settings_path.read_text()) == {
        "packages": ["npm:session-only"],
        "theme": "dark",
    }
    assert not (agent_dir / start._PI_USER_RESOURCES_MANIFEST).exists()


def test_write_pi_user_resources_leaves_session_dirs_and_user_files_alone(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "npm" / "node_modules" / "pi-mine").mkdir(parents = True)
    (user_agent_dir / "extensions").mkdir()
    (user_agent_dir / "extensions" / "mine.ts").write_text("mine\n")
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"
    (agent_dir / "npm").mkdir(parents = True)
    (agent_dir / "npm" / "session.txt").write_text("session\n")

    start.write_pi_user_resources(agent_dir)

    assert not (agent_dir / "npm").is_symlink()
    assert (agent_dir / "npm" / "session.txt").read_text() == "session\n"
    assert (agent_dir / "extensions" / "mine.ts").read_text() == "mine\n"
    shutil.rmtree(session_home)
    assert (user_agent_dir / "extensions" / "mine.ts").read_text() == "mine\n"
    assert (user_agent_dir / "npm" / "node_modules" / "pi-mine").is_dir()


def test_write_pi_user_resources_uses_inherited_agent_dir(tmp_path, monkeypatch):
    _pi_user_agent_dir(tmp_path, monkeypatch)
    configured = tmp_path / "custom-pi"
    (configured / "extensions").mkdir(parents = True)
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(configured))

    start.write_pi_user_resources(agent_dir)
    assert (agent_dir / "extensions").resolve() == (configured / "extensions").resolve()

    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent_dir))
    start.write_pi_user_resources(agent_dir)
    assert not (agent_dir / "extensions").exists()


def test_write_pi_user_resources_resolves_a_relative_agent_dir_from_the_launch_dir(
    tmp_path, monkeypatch
):
    _pi_user_agent_dir(tmp_path, monkeypatch)
    configured = tmp_path / "launch" / "custom-pi"
    (configured / "extensions").mkdir(parents = True)
    (configured / "settings.json").write_text(json.dumps({"packages": ["../src/local-ext"]}))
    monkeypatch.chdir(tmp_path / "launch")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", "custom-pi")
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"

    start.write_pi_user_resources(agent_dir)

    assert (agent_dir / "extensions").resolve() == (configured / "extensions").resolve()
    settings = json.loads((agent_dir / "settings.json").read_text())
    assert settings == {"packages": [str(tmp_path / "launch" / "src" / "local-ext")]}


def test_is_junction_reads_the_reparse_tag_before_python_3_12(tmp_path, monkeypatch):
    # Python 3.13 also defines is_junction on a pathlib base class.
    for cls in type(tmp_path).__mro__:
        if "is_junction" in vars(cls):
            monkeypatch.delattr(cls, "is_junction")
    tags = {"junction": 0xA0000003, "symlink": 0xA000000C}

    def lstat(path):
        name = Path(path).name
        if name not in tags:
            raise FileNotFoundError(path)
        return SimpleNamespace(st_reparse_tag = tags[name])

    monkeypatch.setattr(start.os, "lstat", lstat)
    assert start._is_junction(tmp_path / "junction")
    assert not start._is_junction(tmp_path / "symlink")
    assert not start._is_junction(tmp_path / "missing")


def test_link_user_dir_replaces_a_junction_from_an_earlier_run(tmp_path, monkeypatch):
    target = tmp_path / "session" / "extensions"
    target.mkdir(parents = True)
    source = tmp_path / "user" / "extensions"
    source.mkdir(parents = True)
    monkeypatch.setattr(start, "_is_junction", lambda path: path == target and path.is_dir())

    start._link_user_dir(source, target)

    assert target.is_symlink()
    assert target.resolve() == source.resolve()


def test_write_pi_user_resources_skips_a_windows_pi_under_wsl(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "extensions").mkdir()
    (user_agent_dir / "mcp.json").write_text("{}\n")
    (user_agent_dir / "AGENTS.md").write_text("rules\n")
    (user_agent_dir / "settings.json").write_text(json.dumps({"packages": ["npm:pi-mine"]}))
    monkeypatch.setattr(start, "_wsl_windows_executable", lambda _: "/mnt/c/npm/pi")
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"

    start.write_pi_user_resources(agent_dir)

    assert not agent_dir.exists()
    assert (user_agent_dir / "mcp.json").read_text() == "{}\n"
    assert (user_agent_dir / "AGENTS.md").read_text() == "rules\n"


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks and path forms")
def test_write_pi_user_resources_clears_a_session_a_linux_pi_prepared(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "extensions").mkdir()
    (user_agent_dir / "mcp.json").write_text('{"mcpServers": {"docs": {}}}\n')
    (user_agent_dir / "AGENTS.md").write_text("rules\n")
    (user_agent_dir / "settings.json").write_text(
        json.dumps({"packages": ["npm:user-pkg"], "extensions": ["extensions/mine.ts"]})
    )
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"
    monkeypatch.setattr(start, "_wsl_windows_executable", lambda _: None)
    start.write_pi_user_resources(agent_dir)
    assert (agent_dir / "extensions").is_symlink()
    assert (agent_dir / "mcp.json").is_symlink()
    assert (agent_dir / "AGENTS.md").is_symlink()
    settings = json.loads((agent_dir / "settings.json").read_text())
    settings["packages"].append("npm:session-only")
    (agent_dir / "settings.json").write_text(json.dumps(settings))

    monkeypatch.setattr(start, "_wsl_windows_executable", lambda _: "/mnt/c/npm/pi.cmd")
    start.write_pi_user_resources(agent_dir)

    assert not (agent_dir / "extensions").exists()
    assert not os.path.lexists(agent_dir / "mcp.json")
    assert not os.path.lexists(agent_dir / "AGENTS.md")
    assert json.loads((agent_dir / "settings.json").read_text()) == {
        "packages": ["npm:session-only"],
    }
    assert not (agent_dir / start._PI_USER_RESOURCES_MANIFEST).exists()
    assert (user_agent_dir / "extensions").is_dir()
    assert (user_agent_dir / "mcp.json").is_file()
    assert (user_agent_dir / "AGENTS.md").read_text() == "rules\n"


@pytest.mark.parametrize("session_command", [None, ["npm", "--silent"]])
def test_write_pi_user_resources_clears_npm_command_whole(tmp_path, monkeypatch, session_command):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "settings.json").write_text(
        json.dumps({"npmCommand": ["npm", "--registry=x"]})
    )
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"
    monkeypatch.setattr(start, "_wsl_windows_executable", lambda _: None)
    start.write_pi_user_resources(agent_dir)
    assert json.loads((agent_dir / "settings.json").read_text())["npmCommand"] == [
        "npm",
        "--registry=x",
    ]
    if session_command is not None:
        settings = json.loads((agent_dir / "settings.json").read_text())
        settings["npmCommand"] = session_command
        (agent_dir / "settings.json").write_text(json.dumps(settings))

    monkeypatch.setattr(start, "_wsl_windows_executable", lambda _: "/mnt/c/npm/pi.cmd")
    start.write_pi_user_resources(agent_dir)

    settings = json.loads((agent_dir / "settings.json").read_text())
    assert settings.get("npmCommand") == session_command


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks and path forms")
def test_write_pi_user_resources_reanchors_when_a_real_session_dir_blocks_the_link(
    tmp_path, monkeypatch
):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "npm").mkdir()
    (user_agent_dir / "extensions").mkdir()
    (user_agent_dir / "settings.json").write_text(
        json.dumps({"packages": ["npm/pkg"], "extensions": ["extensions/mine.ts"]})
    )
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"
    (agent_dir / "npm").mkdir(parents = True)

    start.write_pi_user_resources(agent_dir)

    settings = json.loads((agent_dir / "settings.json").read_text())
    assert not (agent_dir / "npm").is_symlink()
    assert settings["packages"] == [str(user_agent_dir / "npm" / "pkg")]
    assert settings["extensions"] == ["extensions/mine.ts"]


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks and path forms")
def test_write_pi_user_resources_keeps_a_disabled_global_skill_disabled(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    user_home = user_agent_dir.parent.parent
    disabled = user_home / ".agents" / "skills" / "off" / "SKILL.md"
    disabled.parent.mkdir(parents = True)
    disabled.write_text("disabled\n")
    (user_agent_dir / "settings.json").write_text(json.dumps({"skills": [f"-{disabled}"]}))
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"

    start.write_pi_user_resources(agent_dir)

    settings = json.loads((agent_dir / "settings.json").read_text())
    assert settings["skills"] == [f"-{disabled}"]


def test_write_pi_user_resources_copies_the_npm_command(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    command = ["mise", "exec", "node@20", "--", "npm"]
    (user_agent_dir / "settings.json").write_text(
        json.dumps({"packages": ["npm:pi-mine"], "npmCommand": command})
    )
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"

    start.write_pi_user_resources(agent_dir)

    assert json.loads((agent_dir / "settings.json").read_text())["npmCommand"] == command
    settings_path = agent_dir / "settings.json"
    settings = json.loads(settings_path.read_text())
    settings["npmCommand"] = ["pnpm"]
    settings_path.write_text(json.dumps(settings))
    start.write_pi_user_resources(agent_dir)
    assert json.loads(settings_path.read_text())["npmCommand"] == ["pnpm"]


def test_write_pi_user_resources_warns_on_an_unusable_agent_dir_override(
    tmp_path, monkeypatch, capsys
):
    _pi_user_agent_dir(tmp_path, monkeypatch)
    missing = tmp_path / "not-a-directory"
    monkeypatch.setenv("PI_CODING_AGENT_DIR", f"  {missing}  ")
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"
    agent_dir.mkdir(parents = True)

    start.write_pi_user_resources(agent_dir)

    assert "PI_CODING_AGENT_DIR" in capsys.readouterr().err


def test_write_pi_user_resources_keeps_a_non_list_setting(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "settings.json").write_text(json.dumps({"themes": ["npm:user-theme"]}))
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"
    agent_dir.mkdir(parents = True)
    (agent_dir / "settings.json").write_text(json.dumps({"themes": {"name": "dark"}}))

    start.write_pi_user_resources(agent_dir)

    assert json.loads((agent_dir / "settings.json").read_text())["themes"] == {"name": "dark"}


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks")
def test_write_pi_user_resources_links_mcp_and_agent_instructions(tmp_path, monkeypatch, capsys):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    mcp = '{"mcpServers": {"docs": {"url": "https://example.test/mcp"}}}\n'
    (user_agent_dir / "mcp.json").write_text(mcp)
    (user_agent_dir / "AGENTS.md").write_text("Prefer small diffs.\n")
    (user_agent_dir / "AGENTS.override.md").write_text("Override.\n")
    (user_agent_dir / "CLAUDE.md").write_text("Claude.\n")
    (user_agent_dir / "SYSTEM.md").write_text("System.\n")
    (user_agent_dir / "APPEND_SYSTEM.md").write_text("Append.\n")
    session_home = tmp_path / "session"
    agent_dir = session_home / ".pi" / "agent"

    start.write_pi_user_resources(agent_dir)

    assert capsys.readouterr().err == ""
    for name in (
        "mcp.json",
        "AGENTS.md",
        "AGENTS.override.md",
        "CLAUDE.md",
        "SYSTEM.md",
        "APPEND_SYSTEM.md",
    ):
        linked = agent_dir / name
        assert linked.is_symlink()
        assert linked.resolve() == (user_agent_dir / name).resolve()
    names = {entry.name for entry in agent_dir.iterdir()}
    if _filesystem_is_case_sensitive(agent_dir):
        assert "AGENTS.MD" not in names
        assert "CLAUDE.MD" not in names
    else:
        assert "AGENTS.md" in names
        assert "CLAUDE.md" in names
    assert (agent_dir / "mcp.json").read_text() == mcp
    # Pi rewrites mcp.json in place; that write has to land in the user's file.
    (agent_dir / "mcp.json").write_text('{"mcpServers": {}}\n')
    assert (user_agent_dir / "mcp.json").read_text() == '{"mcpServers": {}}\n'
    shutil.rmtree(session_home)
    assert (user_agent_dir / "mcp.json").is_file()
    assert (user_agent_dir / "AGENTS.md").read_text() == "Prefer small diffs.\n"


def _filesystem_is_case_sensitive(directory: Path) -> bool:
    probe = directory / "UnslothCaseProbe"
    probe.write_text("probe\n")
    try:
        return not (directory / "unslothcaseprobe").exists()
    finally:
        probe.unlink()


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks")
def test_write_pi_user_resources_links_context_files_pi_matches_by_name(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "AGENTS.MD").write_text("upper\n")
    (user_agent_dir / "CLAUDE.MD").write_text("claude\n")
    agent_dir = tmp_path / "session" / ".pi" / "agent"

    start.write_pi_user_resources(agent_dir)

    names = {entry.name for entry in agent_dir.iterdir()}
    if _filesystem_is_case_sensitive(user_agent_dir):
        assert "AGENTS.MD" in names
        assert "CLAUDE.MD" in names
        assert "AGENTS.md" not in names
        assert "CLAUDE.md" not in names
        assert (agent_dir / "AGENTS.MD").is_symlink()
    else:
        # One directory entry answers both spellings; Pi opens whichever name it tries.
        assert names & {"AGENTS.MD", "AGENTS.md"}
        assert names & {"CLAUDE.MD", "CLAUDE.md"}
    assert (agent_dir / "AGENTS.MD").read_text() == "upper\n"
    assert (agent_dir / "CLAUDE.MD").read_text() == "claude\n"


def test_write_pi_user_resources_ignores_missing_mcp_and_agents(tmp_path, monkeypatch, capsys):
    _pi_user_agent_dir(tmp_path, monkeypatch)
    agent_dir = tmp_path / "session" / ".pi" / "agent"

    start.write_pi_user_resources(agent_dir)

    assert capsys.readouterr().err == ""
    for name in start._PI_USER_RESOURCE_FILES:
        assert not os.path.lexists(agent_dir / name)


def test_write_pi_user_resources_does_not_link_an_mcp_directory(tmp_path, monkeypatch, capsys):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "mcp.json").mkdir()
    (user_agent_dir / "AGENTS.md").mkdir()
    agent_dir = tmp_path / "session" / ".pi" / "agent"

    start.write_pi_user_resources(agent_dir)

    assert capsys.readouterr().err == ""
    assert not os.path.lexists(agent_dir / "mcp.json")
    assert not os.path.lexists(agent_dir / "AGENTS.md")


def test_write_pi_user_resources_keeps_a_session_mcp_file(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "mcp.json").write_text('{"mcpServers": {"user": {}}}\n')
    (user_agent_dir / "AGENTS.md").write_text("user\n")
    agent_dir = tmp_path / "session" / ".pi" / "agent"
    agent_dir.mkdir(parents = True)
    (agent_dir / "mcp.json").write_text('{"mcpServers": {"session": {}}}\n')
    (agent_dir / "AGENTS.md").write_text("session\n")

    start.write_pi_user_resources(agent_dir)

    assert not (agent_dir / "mcp.json").is_symlink()
    assert (agent_dir / "mcp.json").read_text() == '{"mcpServers": {"session": {}}}\n'
    assert (agent_dir / "AGENTS.md").read_text() == "session\n"
    assert "user" in (user_agent_dir / "mcp.json").read_text()
    assert (user_agent_dir / "AGENTS.md").read_text() == "user\n"


@pytest.mark.skipif(os.name == "nt", reason = "asserts POSIX symlinks")
def test_write_pi_user_resources_drops_mcp_when_the_user_removes_it(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "mcp.json").write_text("{}\n")
    (user_agent_dir / "AGENTS.md").write_text("keep\n")
    agent_dir = tmp_path / "session" / ".pi" / "agent"

    start.write_pi_user_resources(agent_dir)
    assert (agent_dir / "mcp.json").is_symlink()
    (user_agent_dir / "mcp.json").unlink()

    start.write_pi_user_resources(agent_dir)

    assert not os.path.lexists(agent_dir / "mcp.json")
    assert (agent_dir / "AGENTS.md").is_symlink()
    assert (agent_dir / "AGENTS.md").read_text() == "keep\n"


def test_write_pi_user_resources_links_mcp_from_an_inherited_agent_dir(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "mcp.json").write_text('{"mcpServers": {"home": {}}}\n')
    configured = tmp_path / "custom-pi"
    configured.mkdir()
    (configured / "mcp.json").write_text('{"mcpServers": {"custom": {}}}\n')
    (configured / "AGENTS.md").write_text("from custom\n")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(configured))
    agent_dir = tmp_path / "session" / ".pi" / "agent"

    start.write_pi_user_resources(agent_dir)

    assert os.path.samefile(agent_dir / "mcp.json", configured / "mcp.json")
    assert (agent_dir / "AGENTS.md").read_text() == "from custom\n"
    assert "home" in (user_agent_dir / "mcp.json").read_text()

    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent_dir))
    (agent_dir / "mcp.json").unlink()
    start.write_pi_user_resources(agent_dir)
    assert os.path.samefile(agent_dir / "mcp.json", user_agent_dir / "mcp.json")


def test_write_pi_user_resources_hardlinks_mcp_when_symlink_fails(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "mcp.json").write_text('{"mcpServers": {"docs": {}}}\n')
    (user_agent_dir / "AGENTS.md").write_text("rules\n")
    agent_dir = tmp_path / "session" / ".pi" / "agent"

    def no_symlink(
        self,
        target,
        target_is_directory = False,
    ):
        raise OSError("symlink privilege not held")

    monkeypatch.setattr(Path, "symlink_to", no_symlink)
    start.write_pi_user_resources(agent_dir)

    assert not (agent_dir / "mcp.json").is_symlink()
    assert os.path.samefile(agent_dir / "mcp.json", user_agent_dir / "mcp.json")
    assert os.path.samefile(agent_dir / "AGENTS.md", user_agent_dir / "AGENTS.md")
    (agent_dir / "AGENTS.md").write_text("edited\n")
    assert (user_agent_dir / "AGENTS.md").read_text() == "edited\n"
    recorded = json.loads((agent_dir / start._PI_USER_RESOURCE_FILES_MANIFEST).read_text())
    assert recorded["mcp.json"]["mode"] == "hardlink"
    assert recorded["mcp.json"]["source"] == str(user_agent_dir / "mcp.json")


def _deny_symlinks(monkeypatch) -> None:
    def no_symlink(
        self,
        target,
        target_is_directory = False,
    ):
        raise OSError("symlink privilege not held")

    monkeypatch.setattr(Path, "symlink_to", no_symlink)


def test_write_pi_user_resources_refreshes_a_replaced_hardlinked_mcp(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "mcp.json").write_text('{"mcpServers": {"old": {}}}\n')
    (user_agent_dir / "AGENTS.md").write_text("old rules\n")
    agent_dir = tmp_path / "session" / ".pi" / "agent"
    _deny_symlinks(monkeypatch)
    start.write_pi_user_resources(agent_dir)
    assert os.path.samefile(agent_dir / "mcp.json", user_agent_dir / "mcp.json")

    replacement = user_agent_dir / "mcp.json.next"
    replacement.write_text('{"mcpServers": {"new": {}}}\n')
    os.replace(replacement, user_agent_dir / "mcp.json")
    rules = user_agent_dir / "AGENTS.md.next"
    rules.write_text("new rules\n")
    os.replace(rules, user_agent_dir / "AGENTS.md")
    assert "old" in (agent_dir / "mcp.json").read_text()

    start.write_pi_user_resources(agent_dir)

    assert os.path.samefile(agent_dir / "mcp.json", user_agent_dir / "mcp.json")
    assert (agent_dir / "mcp.json").read_text() == '{"mcpServers": {"new": {}}}\n'
    assert (agent_dir / "AGENTS.md").read_text() == "new rules\n"


def test_write_pi_user_resources_drops_a_hardlink_when_the_user_deletes_mcp(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "mcp.json").write_text('{"mcpServers": {"docs": {}}}\n')
    (user_agent_dir / "AGENTS.md").write_text("keep\n")
    agent_dir = tmp_path / "session" / ".pi" / "agent"
    _deny_symlinks(monkeypatch)
    start.write_pi_user_resources(agent_dir)
    (user_agent_dir / "mcp.json").unlink()
    # The session hard link keeps the old inode alive after the user deletes the source.
    assert (agent_dir / "mcp.json").is_file()

    start.write_pi_user_resources(agent_dir)

    assert not os.path.lexists(agent_dir / "mcp.json")
    assert os.path.samefile(agent_dir / "AGENTS.md", user_agent_dir / "AGENTS.md")
    assert (agent_dir / "AGENTS.md").read_text() == "keep\n"


def test_write_pi_user_resources_keeps_a_session_file_that_replaced_a_hardlink(
    tmp_path, monkeypatch
):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "mcp.json").write_text('{"mcpServers": {"user": {}}}\n')
    (user_agent_dir / "AGENTS.md").write_text("user\n")
    agent_dir = tmp_path / "session" / ".pi" / "agent"
    _deny_symlinks(monkeypatch)
    start.write_pi_user_resources(agent_dir)
    (agent_dir / "mcp.json").unlink()
    (agent_dir / "mcp.json").write_text('{"mcpServers": {"session": {}}}\n')
    (agent_dir / "AGENTS.md").unlink()
    (agent_dir / "AGENTS.md").write_text("session\n")

    start.write_pi_user_resources(agent_dir)

    assert (agent_dir / "mcp.json").read_text() == '{"mcpServers": {"session": {}}}\n'
    assert (agent_dir / "AGENTS.md").read_text() == "session\n"
    assert "user" in (user_agent_dir / "mcp.json").read_text()
    assert (user_agent_dir / "AGENTS.md").read_text() == "user\n"


def test_clear_pi_user_resources_removes_hardlinks_and_keeps_session_files(tmp_path, monkeypatch):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "mcp.json").write_text('{"mcpServers": {"docs": {}}}\n')
    (user_agent_dir / "AGENTS.md").write_text("rules\n")
    agent_dir = tmp_path / "session" / ".pi" / "agent"
    _deny_symlinks(monkeypatch)
    start.write_pi_user_resources(agent_dir)
    (agent_dir / "AGENTS.md").unlink()
    (agent_dir / "AGENTS.md").write_text("session rules\n")

    start._clear_pi_user_resources(agent_dir)

    assert not os.path.lexists(agent_dir / "mcp.json")
    assert (agent_dir / "AGENTS.md").read_text() == "session rules\n"
    assert not (agent_dir / start._PI_USER_RESOURCE_FILES_MANIFEST).exists()
    assert (user_agent_dir / "mcp.json").is_file()
    assert (user_agent_dir / "AGENTS.md").read_text() == "rules\n"


def test_write_pi_user_resources_warns_when_mcp_cannot_be_linked(tmp_path, monkeypatch, capsys):
    user_agent_dir = _pi_user_agent_dir(tmp_path, monkeypatch)
    (user_agent_dir / "mcp.json").write_text("{}\n")
    (user_agent_dir / "AGENTS.md").write_text("rules\n")
    agent_dir = tmp_path / "session" / ".pi" / "agent"
    monkeypatch.setattr(start, "_link_pi_user_file", lambda source, target: None)

    start.write_pi_user_resources(agent_dir)

    warned = capsys.readouterr().err
    assert f"couldn't link {user_agent_dir / 'mcp.json'}" in warned
    assert f"couldn't link {user_agent_dir / 'AGENTS.md'}" in warned
    assert not os.path.lexists(agent_dir / "mcp.json")
    assert not os.path.lexists(agent_dir / "AGENTS.md")


@pytest.mark.parametrize("entry", ["", "   ", "."])
def test_pi_local_entry_leaves_degenerate_entries_alone(tmp_path, entry):
    assert start._pi_local_entry(entry, tmp_path, tmp_path, frozenset()) == entry


@pytest.mark.parametrize("dangling", [False, True])
def test_remove_overlay_entry_rmdirs_a_windows_directory_symlink(tmp_path, monkeypatch, dangling):
    # DeleteFileW refuses a directory symlink (WinError 5); is_dir() would follow a dangling target.
    source = tmp_path / "source"
    source.mkdir()
    (source / "keep.txt").write_text("keep\n")
    target = tmp_path / "link"
    target.symlink_to(source, target_is_directory = True)
    if dangling:
        shutil.rmtree(source)
        source.mkdir()
        (source / "keep.txt").write_text("keep\n")
        target.unlink()
        target.symlink_to(tmp_path / "gone", target_is_directory = True)
    # POSIX lstat has no st_file_attributes; stand in for the Windows link attributes.
    real_lstat = os.lstat
    monkeypatch.setattr(
        start.os,
        "lstat",
        lambda p: SimpleNamespace(
            st_file_attributes = 0x10,
            st_reparse_tag = 0,
            st_mode = real_lstat(p).st_mode,
        ),
    )
    # rmdir on a link is POSIX-invalid, so record the routing instead of running it.
    monkeypatch.setattr(start.os, "name", "nt")
    calls = []
    monkeypatch.setattr(start.Path, "unlink", lambda self, **kw: calls.append("unlink"))
    monkeypatch.setattr(start.Path, "rmdir", lambda self: calls.append("rmdir"))

    start._remove_overlay_entry(target)

    assert calls == ["rmdir"]
    assert (source / "keep.txt").read_text() == "keep\n"


@pytest.mark.parametrize("yolo", [False, True])
def test_connect_pi_as_subagent_preserves_cloud_parent(fake_studio, tmp_path, yolo):
    args = [
        "pi",
        "--as-subagent",
        "--no-launch",
        "--model",
        MODEL["id"] + ":UD-Q4_K_XL",
    ]
    if yolo:
        args.insert(2, "--yolo")
    result = CliRunner().invoke(
        start.start_app,
        args,
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command[:2] == ["pi", "--extension"]
    assert Path(command[2]).as_posix().endswith("unsloth_cli/pi_subagent.ts")
    assert ("--approve" in command) is yolo
    assert "--provider" not in command
    assert "--model" not in command
    assert "PI_CODING_AGENT_DIR" not in result.output
    assert "export HOME=" not in result.output
    assert "UNSLOTH_PI_SUBAGENT_API_KEY" not in result.output
    assert "sk-unsloth-feedfacefeedface" not in result.output
    config_path = tmp_path / "agents" / "pi-subagent" / "subagent.json"
    _assert_env_set(result.output, "UNSLOTH_PI_SUBAGENT_CONFIG", str(config_path))
    assert json.loads(config_path.read_text()) == {
        "baseUrl": f"{BASE}/v1",
        "apiKey": "sk-unsloth-feedfacefeedface",
        "model": MODEL["id"] + ":UD-Q4_K_XL",
        "contextWindow": MODEL["context_length"],
        "maxTokens": 32_000,
        "approve": yolo,
    }
    assert "Ask Pi to spawn an Unsloth or local agent." in result.output


def _pi_generated_model(tmp_path, as_subagent):
    if as_subagent:
        return json.loads((tmp_path / "agents" / "pi-subagent" / "subagent.json").read_text())
    return json.loads((tmp_path / "agents" / "pi" / ".pi" / "agent" / "models.json").read_text())[
        "providers"
    ]["unsloth"]["models"][0]


@pytest.mark.parametrize("as_subagent", [False, True])
def test_connect_pi_output_limit(fake_studio, tmp_path, as_subagent):
    args = ["pi", "--no-launch", "--max-tokens", "40000"]
    if as_subagent:
        args.append("--as-subagent")
    for _ in range(2):
        result = CliRunner().invoke(start.start_app, args)
        assert result.exit_code == 0, result.output
        assert "--max-tokens" not in _launch_command(result.output)
        config = _pi_generated_model(tmp_path, as_subagent)
        assert config["maxTokens"] == 40000
        assert config["contextWindow"] == MODEL["context_length"]


@pytest.mark.parametrize("as_subagent", [False, True])
def test_connect_pi_output_limit_capped_at_half_window(fake_studio, tmp_path, as_subagent):
    args = ["pi", "--no-launch", "--max-tokens", "200000"]
    if as_subagent:
        args.append("--as-subagent")
    result = CliRunner().invoke(start.start_app, args)
    assert result.exit_code == 0, result.output
    assert "leaves too little" in result.output
    assert _pi_generated_model(tmp_path, as_subagent)["maxTokens"] == MODEL["context_length"] // 2


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_connect_pi_invalid_output_limit(fake_studio, tmp_path, value):
    result = CliRunner().invoke(start.start_app, ["pi", "--no-launch", "--max-tokens", value])
    assert result.exit_code != 0
    assert "--max-tokens" in result.output
    assert not list((tmp_path / "agents").rglob("models.json"))


@pytest.mark.parametrize("context", [{}, {"max_context_length": 32768}])
def test_write_pi_output_limit_context_metadata(tmp_path, context):
    path = tmp_path / "models.json"
    start.write_pi_config(BASE, "test-key", {"id": "test-model", **context}, path, max_tokens = 10000)
    model = json.loads(path.read_text())["providers"]["unsloth"]["models"][0]
    assert model["maxTokens"] == 10000
    if context:
        assert model["contextWindow"] == 32768
    else:
        assert "contextWindow" not in model


def test_connect_pi_no_launch_windows_keeps_userprofile(fake_studio, tmp_path, monkeypatch):
    user_home = _pi_user_agent_dir(tmp_path, monkeypatch).parent.parent
    # Avoid pathlib selecting WindowsPath on this POSIX runner.
    monkeypatch.setattr(start.Path, "home", lambda: user_home)
    monkeypatch.setattr(start.os, "name", "nt")
    result = CliRunner().invoke(start.start_app, ["pi", "--no-launch"])
    assert result.exit_code == 0, result.output
    home = tmp_path / "agents" / "pi"
    assert f'$env:PI_CODING_AGENT_DIR = "{home / ".pi" / "agent"}"' in result.output
    assert "$env:HOME" not in result.output
    assert "$env:USERPROFILE" not in result.output


@pytest.fixture()
def dsh_patch(tmp_path):
    return tmp_path / "unsloth.patch.yml"


def _dsh_entries(path):
    yaml = pytest.importorskip("yaml")
    entries = yaml.safe_load(path.read_text())
    assert isinstance(entries, list), entries
    return {entry["id"]: entry for entry in entries}


def test_write_dsh_patch_fresh(dsh_patch):
    start.write_dsh_patch(BASE, MODEL, dsh_patch)
    entries = _dsh_entries(dsh_patch)
    assert set(entries) == {"llm-pi-ai", "agent-default-model", "compaction-basic"}
    assert entries["llm-pi-ai"]["name"] == "@deepseek-ai/dsh-llm-pi-ai"
    assert entries["agent-default-model"]["name"] == "@deepseek-ai/dsh-agent-default-model"
    provider = entries["llm-pi-ai"]["config"]["providers"]["unsloth"]
    assert provider["api"] == "openai-completions"
    assert provider["baseURL"] == f"{BASE}/v1"
    assert provider["apiKeyEnv"] == "UNSLOTH_API_KEY"
    assert "sk-unsloth" not in dsh_patch.read_text()
    assert provider["compat"] == {"supportsDeveloperRole": False, "maxTokensField": "max_tokens"}
    assert provider["models"] == [
        {"id": MODEL["id"], "contextWindow": MODEL["context_length"], "maxTokens": 32000}
    ]
    assert entries["agent-default-model"]["config"] == {"provider": "unsloth", "model": MODEL["id"]}


@pytest.mark.parametrize("window, expected", [(16_384, 4_096), (32_768, 8_192), (143_616, 32_000)])
def test_pi_and_dsh_output_limit_follows_the_context(tmp_path, window, expected):
    model = {**MODEL, "context_length": window}
    start.write_pi_config(BASE, "sk-unsloth-abc", model, tmp_path / "models.json")
    start.write_pi_subagent_config(BASE, "sk-unsloth-abc", model, tmp_path / "subagent.json")
    start.write_dsh_patch(BASE, model, tmp_path / "unsloth.patch.yml")
    pi = json.loads((tmp_path / "models.json").read_text())["providers"]["unsloth"]["models"][0]
    subagent = json.loads((tmp_path / "subagent.json").read_text())
    patch = _dsh_entries(tmp_path / "unsloth.patch.yml")
    dsh = patch["llm-pi-ai"]["config"]["providers"]["unsloth"]["models"][0]
    assert pi["maxTokens"] == subagent["maxTokens"] == dsh["maxTokens"] == expected
    (policy,) = patch["compaction-basic"]["config"]["modelPolicies"]
    assert (policy["provider"], policy["model"]) == ("unsloth", model["id"])
    assert 0 < policy["headroomTokens"] <= window // 8


def test_dsh_web_compacts_in_preset_without_changing_other_plugins(dsh_patch, monkeypatch):
    source = b"""
- id: compaction-basic
  name: '@deepseek-ai/dsh-compaction-basic'
  config:
    modelPolicies: [{provider: cloud, model: parent, headroomTokens: 512}]
- id: preset-standard
  name: '@deepseek-ai/dsh-agent-preset'
  config:
    plugins:
      - id: shell
        disabled: !!js isWindows
      - id: group
        config:
          - name: '@deepseek-ai/dsh-compaction-basic'
"""
    monkeypatch.setattr(start.subprocess, "check_output", lambda *a, **k: source)
    start.write_dsh_patch(BASE, MODEL, dsh_patch, preset_source = ("dsh", "web"))
    text = dsh_patch.read_text()
    assert "!!js" in text and "isWindows" in text
    assert "headroomTokens: 512" in text
    assert text.count("headroomTokens:") == 3


def test_write_dsh_patch_without_window_omits_limits(dsh_patch):
    start.write_dsh_patch(BASE, {"id": "unsloth/unknown-window"}, dsh_patch)
    entries = _dsh_entries(dsh_patch)
    assert "compaction-basic" not in entries
    provider = entries["llm-pi-ai"]["config"]["providers"]["unsloth"]
    assert provider["models"] == [{"id": "unsloth/unknown-window"}]


def test_write_dsh_patch_is_idempotent_and_follows_the_server(dsh_patch, capsys):
    start.write_dsh_patch(BASE, MODEL, dsh_patch)
    before = dsh_patch.read_text()
    capsys.readouterr()
    start.write_dsh_patch(BASE, MODEL, dsh_patch)
    assert dsh_patch.read_text() == before
    assert "Updated" not in capsys.readouterr().out
    start.write_dsh_patch("http://127.0.0.1:9999", {"id": "other"}, dsh_patch)
    entries = _dsh_entries(dsh_patch)
    provider = entries["llm-pi-ai"]["config"]["providers"]["unsloth"]
    assert provider["baseURL"] == "http://127.0.0.1:9999/v1"
    assert provider["models"] == [{"id": "other"}]
    assert entries["agent-default-model"]["config"]["model"] == "other"


def _generated_image_input(tmp_path, agent, vibe_env):
    agents = tmp_path / "agents"
    if agent == "opencode":
        config = json.loads((agents / "opencode" / "opencode.json").read_text())
        model = config["provider"][start._OPENCODE_PROVIDER]["models"][MODEL["id"]]
        return model.get("attachment", False) and "image" in model["modalities"]["input"]
    if agent == "openclaw":
        config = json.loads((agents / "openclaw" / "openclaw.json").read_text())
        return "image" in config["models"]["providers"]["unsloth"]["models"][0].get("input", ())
    if agent == "pi":
        return "image" in _pi_generated_model(tmp_path, False).get("input", ())
    if agent == "pi-subagent":
        return _pi_generated_model(tmp_path, True).get("vision", False)
    if agent == "dsh":
        entries = _dsh_entries(agents / "dsh" / start._DSH_PATCH_FILE)
        model = entries["llm-pi-ai"]["config"]["providers"]["unsloth"]["models"][0]
        return "image" in model.get("input", ())
    return json.loads(vibe_env["VIBE_MODELS"])[0].get("supports_images") is True


@pytest.mark.parametrize("vision", [True, False])
@pytest.mark.parametrize("agent", ["opencode", "openclaw", "pi", "pi-subagent", "dsh", "vibe"])
def test_agent_config_declares_image_input_only_for_a_vision_model(
    fake_studio, tmp_path, monkeypatch, agent, vision
):
    http_json = start._http_json

    def with_vision(method, url, *args, **kwargs):
        answer = http_json(method, url, *args, **kwargs)
        if url.split("?")[0].endswith("/api/inference/status"):
            answer["is_vision"] = vision
        return answer

    monkeypatch.setattr(start, "_http_json", with_vision)
    vibe_env = {}
    vibe_env_fn = start._vibe_env
    monkeypatch.setattr(
        start, "_vibe_env", lambda *a, **k: vibe_env.update(vibe_env_fn(*a, **k)) or vibe_env
    )
    args = ["pi", "--as-subagent"] if agent == "pi-subagent" else [agent]
    result = CliRunner().invoke(start.start_app, [*args, "--no-launch"])
    assert result.exit_code == 0, result.output
    assert _generated_image_input(tmp_path, agent, vibe_env) is vision


def test_openclaw_keeps_reasoning_only_for_a_thinking_model(fake_studio, tmp_path, monkeypatch):
    http_json = start._http_json
    thinking = {"on": True}

    def with_reasoning(method, url, *args, **kwargs):
        answer = http_json(method, url, *args, **kwargs)
        if url.split("?")[0].endswith("/api/inference/status"):
            answer["supports_reasoning"] = thinking["on"]
        return answer

    monkeypatch.setattr(start, "_http_json", with_reasoning)
    config = tmp_path / "agents" / "openclaw" / "openclaw.json"

    def written_model():
        result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
        assert result.exit_code == 0, result.output
        return json.loads(config.read_text())["models"]["providers"]["unsloth"]["models"][0]

    model = written_model()
    assert model["reasoning"] is True
    assert model["compat"] == {"supportsReasoningEffort": False}

    thinking["on"] = False
    model = written_model()
    assert "reasoning" not in model
    assert "compat" not in model


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], ["dsh", "web"]),
        (["--no-open"], ["dsh", "web", "--no-open"]),
        (["--port", "3099"], ["dsh", "web", "--port", "3099"]),
        (["--profile", "headless", "fix the bug"], ["dsh", "--profile", "headless", "fix the bug"]),
        (["--profile=headless", "fix"], ["dsh", "--profile=headless", "fix"]),
        (
            ["plugin", "--profile", "web", "add", "x"],
            ["dsh", "plugin", "--profile", "web", "add", "x"],
        ),
        (["web", "--no-open"], ["dsh", "web", "--no-open"]),
    ],
)
def test_dsh_command_selects_web_only_for_app_arguments(args, expected):
    assert start._dsh_command(args) == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], ["dsh", "web", "--patch", "P"]),
        (["--no-open"], ["dsh", "web", "--patch", "P", "--no-open"]),
        (["web", "--no-open"], ["dsh", "web", "--patch", "P", "--no-open"]),
        (
            ["--profile", "headless", "fix the bug"],
            ["dsh", "--patch", "P", "--profile", "headless", "fix the bug"],
        ),
        (["--profile=headless", "fix"], ["dsh", "--patch", "P", "--profile=headless", "fix"]),
        (["--dump-config"], ["dsh", "--patch", "P", "--dump-config"]),
        (
            ["--patch", "mine.yml", "--profile", "headless"],
            ["dsh", "--patch", "P", "--patch", "mine.yml", "--profile", "headless"],
        ),
        (["--patch=mine.yml", "web"], ["dsh", "--patch", "P", "--patch=mine.yml", "web"]),
        (
            ["plugin", "--profile", "web", "add", "x"],
            ["dsh", "plugin", "--profile", "web", "add", "x"],
        ),
        (["-V"], ["dsh", "-V"]),
        (["--version"], ["dsh", "--version"]),
        (["headless", "fix the bug"], ["dsh", "headless", "--patch", "P", "fix the bug"]),
        (["acp"], ["dsh", "acp", "--patch", "P"]),
    ],
)
def test_dsh_command_places_the_patch_where_dsh_parses_it(args, expected):
    assert start._dsh_command(args, "P") == expected


def test_dsh_subagent_keeps_parent_home_and_catalog(fake_studio, tmp_path):
    yaml = pytest.importorskip("yaml")
    fake_studio.state["models"] = [{**MODEL, "context_length": 24576, "max_context_length": 65536}]
    result = CliRunner().invoke(start.start_app, ["dsh", "--as-subagent", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "DSH_HOME" not in result.output
    patch = tmp_path / "agents" / "dsh-subagent" / "unsloth.patch.yml"
    assert _launch_command(result.output) == ["dsh", "web", "--patch", str(patch)]
    overlay, policy = yaml.safe_load(patch.read_text())
    assert policy["config"]["modelPolicies"][0]["headroomTokens"] == 3072
    provider, tool = overlay["insert"]
    assert provider["name"] == "@deepseek-ai/dsh-llm-pi-ai/provider"
    (local,) = provider["config"]["models"]
    assert local["contextWindow"] == 24576 and local["maxTokens"] == 6144
    assert tool["config"] == {
        "provider": "spawn",
        "toolName": "unsloth_agent",
        "agentOptions": {"provider": provider["config"]["provider"], "model": local["id"]},
    }


def test_connect_dsh_no_launch(fake_studio, tmp_path):
    yaml = pytest.importorskip("yaml")
    result = CliRunner().invoke(start.start_app, ["dsh", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "UNSLOTH_API_KEY", "sk-unsloth-feedfacefeedface")
    home = tmp_path / "agents" / "dsh"
    _assert_env_set(result.output, "DSH_HOME", str(home))
    _assert_env_set(result.output, "DSH_TELEMETRY_DISABLED", "1")
    patch = home / "unsloth.patch.yml"
    assert _launch_command(result.output) == ["dsh", "web", "--patch", str(patch)]
    entries = {entry["id"]: entry for entry in yaml.safe_load(patch.read_text())}
    assert entries["agent-default-model"]["config"] == {"provider": "unsloth", "model": MODEL["id"]}
    assert entries["llm-pi-ai"]["config"]["providers"]["unsloth"]["baseURL"] == f"{BASE}/v1"
    assert not (home / "settings.yaml").exists()


@pytest.mark.parametrize("window, warned", [(8_192, True), (12_288, True), (16_384, False)])
def test_dsh_warns_when_the_context_leaves_replies_no_room(fake_studio, window, warned):
    # #14315: at 8,192 dsh sends max_tokens 1, so every reply is "The" and nothing else.
    fake_studio.state["models"] = [{**MODEL, "context_length": window}]
    result = CliRunner().invoke(start.start_app, ["dsh", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert (f"loaded with {window:,} tokens of context, too few" in result.output) is warned
    assert ("--max-seq-length 16384" in result.output) is warned


@pytest.fixture
def launched(monkeypatch):
    calls = []
    monkeypatch.setattr(start, "_launch", lambda command, env, **kwargs: calls.append(command) or 0)
    return calls


_AGENT_ARGS = {"claude": ["-p", "hi"], "opencode": ["run", "hi"], "vibe": ["-p", "hi"]}


@pytest.mark.parametrize(
    "agent, window, outcome, suggested",
    [
        ("claude", 8_192, "too few", 65536),
        ("claude", 16_384, "too few", 65536),
        ("claude", 24_576, "too few", 65536),
        ("claude", 32_768, "too few", 65536),
        ("claude", 40_960, "tight", 65536),
        ("claude", 65_536, "ok", None),
        ("opencode", 8_192, "too few", 32768),
        ("opencode", 16_384, "tight", 32768),
        ("opencode", 32_768, "ok", None),
        ("vibe", 8_192, "too few", 32768),
        ("vibe", 13_333, "too few", 32768),
        ("vibe", 14_336, "too few", 32768),
        ("vibe", 16_384, "tight", 32768),
        ("vibe", 24_576, "tight", 32768),
        ("vibe", 32_768, "ok", None),
        ("vibe", 131_072, "ok", None),
    ],
)
@pytest.mark.parametrize("mode", ["tui", "args", "no-launch"])
def test_agent_checks_the_context_fits_its_own_prompt(
    fake_studio, launched, agent, window, outcome, suggested, mode
):
    fake_studio.state["models"] = [{**MODEL, "context_length": window}]
    args = {"tui": [], "args": _AGENT_ARGS[agent], "no-launch": ["--no-launch"]}[mode]
    result = CliRunner().invoke(start.start_app, [agent, *args])
    refused = outcome == "too few" and mode == "tui"
    assert result.exit_code == (1 if refused else 0), result.output
    assert (f"loaded with {window:,} tokens of context, too few" in result.output) is (
        outcome == "too few"
    )
    assert ("Warning: " in result.output) is (outcome != "ok" and not refused)
    assert ("so it will compact often" in result.output) is (outcome == "tight")
    assert (f"--max-seq-length {suggested}" in result.output) is (suggested is not None)
    assert bool(launched) is (mode != "no-launch" and not refused)


@pytest.mark.parametrize(
    "agent,flags,window,expected",
    [
        ("claude", ["--tools", "minimal"], 16384, ["--tools=Read"]),
        ("claude", ["--tools=coding"], 65536, ["--tools=Bash,Read,Edit,Write"]),
        ("claude", ["--tools", "auto"], 16384, ["--tools=Bash,Read,Edit,Write"]),
        ("claude", ["--tools", "auto"], 131072, []),
        ("pi", ["--tools", "minimal"], 8192, ["--tools", "read"]),
        ("pi", ["--tools=coding"], 8192, ["--tools", "read,bash,edit,write"]),
        ("pi", ["--tools", "auto"], 8192, []),
        ("pi", ["--tools", "auto", "-t", "read"], 8192, ["-t", "read"]),
        ("pi", ["--no-tools", "--tools", "coding"], 8192, ["--no-tools"]),
        ("claude", ["--tools", "minimal", "-p", "Review"], 16384, ["--tools=Read", "-p", "Review"]),
        ("claude", ["--tools", "coding", "--tools="], 65536, ["--tools="]),
        ("claude", ["--", "--tools", "minimal"], 65536, ["--", "--tools", "minimal"]),
    ],
)
def test_tool_profile(fake_studio, launched, agent, flags, window, expected):
    fake_studio.state["models"] = [{**MODEL, "context_length": window}]
    result = CliRunner().invoke(start.start_app, [agent, *flags])
    assert result.exit_code == 0, result.output
    [command] = launched
    if expected:
        assert command[-len(expected) :] == expected
        command = command[: -len(expected)]
    assert not any(flag.startswith("--tools") for flag in command)
    assert not any(flag in command for flag in ("--allowedTools", "--dangerously-skip-permissions"))


def test_measured_profile(monkeypatch, tmp_path):
    import click.testing

    path = tmp_path / "profiles.json"
    monkeypatch.setenv("UNSLOTH_AGENT_PROFILES", str(path))
    seen = []

    def capture(**params):
        seen.append(params)

    command = typer.main.get_command(start.start_app).commands["pi"]
    command.callback = capture
    runner = click.testing.CliRunner()
    match = {"agent": "pi", "model": "unsloth/gemma-*", "quant": "UD-Q4_K_XL"}
    rule = {"match": match, "options": {"top_k": 9, "temperature": 0.1}}
    args = ["--model", "unsloth/gemma-4-E2B-it-GGUF:ud-q4_k_xl", "--top-k", "24"]
    path.write_text(json.dumps({"version": 1, "profiles": [rule]}))
    result = runner.invoke(command, args)
    assert result.exit_code == 0, result.output
    assert seen[-1]["top_k"] == 24 and seen[-1]["temperature"] == 0.1
    assert seen[-1]["max_seq_length"] == 0
    assert runner.invoke(command, [*args, "--gguf-variant", "Q8_0"]).exit_code == 0
    assert seen[-1]["temperature"] is None
    for invalid in ({"yolo": True}, {"top_p": 3}, {"max_seq_length": 9}):
        rule["options"] = invalid
        path.write_text(json.dumps({"version": 1, "profiles": [rule]}))
        assert runner.invoke(command, args).exit_code != 0
    assert len(seen) == 2


def test_tool_profile_continue(fake_studio, launched):
    runner = CliRunner()
    for args in (["claude", "--tools", "minimal"], ["--continue"]):
        result = runner.invoke(start.start_app, args)
        assert result.exit_code == 0, result.output
        assert "--tools=Read" in launched[-1]


def test_tool_profile_conflict(fake_studio, launched):
    result = CliRunner().invoke(start.start_app, ["pi", "--tools", "minimal", "--tools=coding"])
    assert result.exit_code == 1
    assert "only one --tools profile" in result.output
    assert not launched


@pytest.mark.parametrize("flags", [["codex"], ["pi", "--as-subagent"], ["claude", "--app"]])
def test_tool_profile_unsupported(fake_studio, launched, flags):
    result = CliRunner().invoke(start.start_app, [*flags, "--tools", "minimal"])
    assert result.exit_code == 1
    assert "tool profiles" in result.output
    assert not launched


@pytest.mark.parametrize(
    "flags",
    [["--lean"], ["--tools=Bash,Read,Edit,Write"], ["--tools", "Bash,Read,Edit,Write"]],
)
def test_claude_basic_tools_use_small_context_without_reloading(fake_studio, launched, flags):
    fake_studio.state["models"] = [{**MODEL, "context_length": 16_384}]
    result = CliRunner().invoke(start.start_app, ["claude", *flags, "-p", "hi"])
    assert result.exit_code == 0, result.output
    assert "too few" not in result.output
    assert f"{start._CLAUDE_PROMPT_TOKENS:,}" not in result.output
    [command] = launched
    assert any("Bash,Read,Edit,Write" in arg for arg in command)
    assert "--bare" not in command
    assert not any(url.endswith("/api/inference/load") for _, url, _ in fake_studio)


@pytest.mark.parametrize("window", [16_384, 32_768])
@pytest.mark.parametrize("accept", [True, False])
def test_claude_offers_basic_tools_in_terminal_and_remembers_choice(
    fake_studio, launched, monkeypatch, accept, window
):
    fake_studio.state["models"] = [{**MODEL, "context_length": window}]

    def terminal(*args):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        monkeypatch.setattr(sys.stderr, "isatty", lambda: True)

    monkeypatch.setattr(start, "_require_gguf_for_agent", terminal)
    runner = CliRunner()
    result = runner.invoke(start.start_app, ["claude"], input = "y\n" if accept else "n\n")
    assert result.exit_code == (0 if accept else 1), result.output
    assert "Start with basic coding tools" in result.output
    assert not any(url.endswith("/api/inference/load") for _, url, _ in fake_studio)
    if accept:
        assert "--tools=Bash,Read,Edit,Write" in launched[0]
        result = runner.invoke(start.start_app, ["--continue"])
        assert result.exit_code == 0, result.output
        assert "--tools=Bash,Read,Edit,Write" in launched[1]
    else:
        assert not launched
        assert "Add --lean" in result.output


def test_codex_lean_script_uses_native_profile(fake_studio, monkeypatch):
    fake_studio.state["models"] = [{**MODEL, "context_length": 16_384}]
    monkeypatch.setattr(start, "_codex_supports_model_catalog", lambda: True)
    recorded = {}

    def launch(command, env, **kwargs):
        recorded["command"] = command
        profile = Path(env["CODEX_HOME"]) / "unsloth_api_lean.config.toml"
        recorded["profile"] = _parse_toml(profile.read_text())
        return 0

    monkeypatch.setattr(start, "_launch", launch)
    args = ["exec", "--skip-git-repo-check", "hi"]
    result = CliRunner().invoke(start.start_app, ["codex", "--lean", *args])
    assert result.exit_code == 0, result.output
    assert recorded["command"][:4] == ["codex", "--oss", "--profile", "unsloth_api_lean"]
    assert recorded["command"][-len(args) :] == args
    assert recorded["profile"]["web_search"] == "disabled"


def test_opencode_v2_prompt_fits_where_v1_does_not(fake_studio, launched, monkeypatch):
    monkeypatch.setattr(start, "_opencode_command", lambda *_: ("opencode2", True))
    fake_studio.state["models"] = [{**MODEL, "context_length": 8_192}]
    result = CliRunner().invoke(start.start_app, ["opencode"])
    assert result.exit_code == 0, result.output
    assert "so it will compact often" in result.output
    assert launched


@pytest.mark.parametrize("agent", ["claude", "opencode"])
def test_agent_context_check_skips_subagent_mode(fake_studio, agent):
    fake_studio.state["models"] = [{**MODEL, "context_length": 8_192}]
    result = CliRunner().invoke(start.start_app, [agent, "--as-subagent", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "tokens of context" not in result.output


def test_agent_context_check_caps_the_suggestion_at_the_native_window(capsys):
    entry = {"id": "m", "context_length": 16_384, "native_context_length": 40_960}
    with pytest.raises(typer.Exit):
        start._check_agent_context("claude", "Claude Code", entry, start._CLAUDE_PROMPT_TOKENS)
    assert "--max-seq-length 40960" in capsys.readouterr().err


@pytest.mark.parametrize("native", [8_192, 16_384])
def test_agent_context_check_when_the_native_window_cannot_fit(capsys, native):
    entry = {"id": "m", "context_length": 8_192, "native_context_length": native}
    with pytest.raises(typer.Exit):
        start._check_agent_context("claude", "Claude Code", entry, start._CLAUDE_PROMPT_TOKENS)
    err = capsys.readouterr().err
    assert "--max-seq-length" not in err
    assert f"Its full context is {native:,} tokens" in err


def test_agent_context_check_ignores_an_unknown_window(capsys):
    start._check_agent_context("claude", "Claude Code", {"id": "m"}, start._CLAUDE_PROMPT_TOKENS)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "window, compacts_at",
    [
        (16_384, 9_288),
        (24_576, 15_432),
        (32_768, 21_576),
        (40_960, 27_720),
        (65_536, 46_152),
        (131_072, 108_072),
    ],
)
def test_claude_compaction_point_matches_claude_code(window, compacts_at):
    # Measured on Claude Code 2.1.307-2.1.309 (TUI and -p) with the env _claude_local_env writes: compaction starts within 256 tokens past this.
    assert start._agent_compacts_at("claude", window) == compacts_at


@pytest.mark.parametrize("running", [False, True])
@pytest.mark.parametrize("agent", ["claude", "opencode", "vibe"])
def test_agent_context_check_refuses_before_installing_or_loading(
    fake_studio, launched, monkeypatch, agent, running
):
    requirements = []
    monkeypatch.setattr(start, "_require_agent_for_launch", lambda *args: requirements.append(args))
    if not running:
        monkeypatch.setattr(start, "find_studio_server", lambda: None)
    result = CliRunner().invoke(
        start.start_app, [agent, "--model", "unsloth/other-GGUF", "--max-seq-length", "8192"]
    )
    assert result.exit_code == 1, result.output
    assert "unsloth/other-GGUF would load with 8,192 tokens of context, too few" in result.output
    assert not any(url.endswith("/api/inference/load") for _, url, _ in fake_studio)
    assert not launched
    assert bool(requirements) is (running and agent != "vibe")
    assert ("for a Connection" in result.output) is (agent != "vibe")


@pytest.mark.parametrize("agent", ["claude", "opencode"])
def test_agent_context_check_on_a_connection_never_suggests_a_resize(fake_studio, launched, agent):
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    result = CliRunner().invoke(
        start.start_app, [agent, "--model", "gemini-2.5-flash", "--max-seq-length", "8192"]
    )
    assert result.exit_code == 1, result.output
    assert "A Connection's context is set by its provider" in result.output
    assert (
        "--max-seq-length 65536" not in result.output
        and "--max-seq-length 32768" not in result.output
    )
    assert _loads(fake_studio) == []
    assert not launched


@pytest.mark.parametrize(
    "agent, suggested", [("claude", 65536), ("opencode", 32768), ("vibe", 32768)]
)
@pytest.mark.parametrize("variant", [None, "Q8_0"])
def test_agent_context_retry_keeps_the_requested_model(
    fake_studio, launched, agent, suggested, variant
):
    target = "unsloth/other-GGUF"
    quant = ["--gguf-variant", variant] if variant else []
    result = CliRunner().invoke(
        start.start_app, [agent, "--model", target, *quant, "--max-seq-length", "8192"]
    )
    assert result.exit_code == 1, result.output
    selection = f" --gguf-variant {variant}" if variant else ""
    command = f"unsloth start {agent} --model {target}{selection} --max-seq-length {suggested}"
    assert command in result.output
    retry = CliRunner().invoke(start.start_app, shlex.split(command)[2:])
    assert retry.exit_code == 0, retry.output
    loads = [payload for _, url, payload in fake_studio if url.endswith("/api/inference/load")]
    assert len(loads) == 1
    assert loads[0]["model_path"] == target
    assert loads[0]["max_seq_length"] == suggested
    assert loads[0].get("gguf_variant") == variant
    assert launched


def test_agent_context_check_does_not_resize_a_connection(fake_studio):
    fake_studio.state["providers"] = [GEMINI_CONNECTION]
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--model", "gemini-2.5-flash", "--max-seq-length", "8192"],
    )
    assert result.exit_code == 0, result.output
    assert "too few for Claude Code" in result.output
    assert "A Connection's context is set by its provider" in result.output
    assert "--max-seq-length 65536" not in result.output


@pytest.mark.parametrize("agent", ["claude", "opencode", "vibe"])
def test_agent_context_retry_keeps_the_load_flags(fake_studio, launched, agent):
    flags = ["--no-load-in-4bit", "--tensor-parallel", "--gpu-memory-mode", "manual"]
    args = [
        agent,
        "--model",
        "unsloth/other",
        *flags,
        "--api-key",
        "sk-secret",
        "--max-seq-length",
        "8192",
    ]
    result = CliRunner().invoke(start.start_app, args)
    assert result.exit_code == 1, result.output
    assert "sk-secret" not in result.output
    line = next(l for l in result.output.splitlines() if "Run unsloth start" in l)
    command = line[line.index("unsloth start") : line.index(" (a smaller quant")]
    assert command.startswith(f"unsloth start {agent} --model unsloth/other ")
    assert " ".join(flags) in command and "--max-seq-length 8192" not in command
    retry = CliRunner().invoke(start.start_app, shlex.split(command)[2:])
    assert retry.exit_code == 0, retry.output
    load = [p for _, url, p in fake_studio if url.endswith("/api/inference/load")][-1]
    assert load["load_in_4bit"] is False


def test_agent_context_retry_keeps_a_positional_model(fake_studio, launched):
    result = CliRunner().invoke(
        start.start_app, ["claude", "unsloth/other-GGUF", "--max-seq-length", "8192"]
    )
    assert result.exit_code == 1, result.output
    command = "unsloth start claude --model unsloth/other-GGUF --max-seq-length 65536"
    assert command in result.output
    retry = CliRunner().invoke(start.start_app, shlex.split(command)[2:])
    assert retry.exit_code == 0, retry.output
    loads = [p for _, url, p in fake_studio if url.endswith("/api/inference/load")]
    assert loads[-1]["model_path"] == "unsloth/other-GGUF"


def test_agent_context_retry_names_a_typed_key_without_echoing_it(fake_studio, launched):
    args = [
        "claude",
        "--model",
        "unsloth/other-GGUF",
        "--api-key",
        "sk-secret",
        "--max-seq-length",
        "8192",
    ]
    result = CliRunner().invoke(start.start_app, args)
    assert result.exit_code == 1, result.output
    assert "--api-key <your key>" in result.output
    assert "sk-secret" not in result.output


@pytest.mark.parametrize(
    "agent, passthrough, suggested",
    [
        ("claude", ["--continue"], 65536),
        ("claude", ["-r", "abc123"], 65536),
        ("claude", ["--resume"], 65536),
        ("opencode", ["-c"], 32768),
        ("opencode", ["--session", "ses_1", "--fork"], 32768),
        ("vibe", ["--continue"], 32768),
        ("vibe", ["--resume", "abc123"], 32768),
        ("vibe", ["--session-id", "0b7c5f2e-1d3a-4b6c-9e8f-2a1b3c4d5e6f"], 32768),
        ("vibe", ["--resume"], 32768),
    ],
)
def test_agent_context_check_refuses_a_resumed_session(
    fake_studio, launched, agent, passthrough, suggested
):
    fake_studio.state["models"] = [{**MODEL, "context_length": 8_192}]
    result = CliRunner().invoke(start.start_app, [agent, *passthrough])
    assert result.exit_code == 1, result.output
    assert f"--max-seq-length {suggested} {' '.join(passthrough)}" in result.output
    assert not launched


@pytest.mark.parametrize(
    "agent, args",
    [
        ("claude", ["-p", "SECRET_PROMPT"]),
        ("opencode", ["run", "SECRET_PROMPT"]),
        ("vibe", ["-p", "SECRET_PROMPT"]),
    ],
)
def test_agent_context_warning_never_echoes_a_scripted_prompt(fake_studio, launched, agent, args):
    fake_studio.state["models"] = [{**MODEL, "context_length": 8_192}]
    result = CliRunner().invoke(start.start_app, [agent, *args])
    assert result.exit_code == 0, result.output
    assert "too few" in result.output and "plus your other arguments" in result.output
    assert "SECRET_PROMPT" not in result.output


@pytest.mark.parametrize(
    "simple, refused", [("1", False), ("true", False), ("0", True), ("", True)]
)
def test_claude_simple_mode_only_warns(fake_studio, launched, monkeypatch, simple, refused):
    monkeypatch.setenv("CLAUDE_CODE_SIMPLE", simple)
    fake_studio.state["models"] = [{**MODEL, "context_length": 8_192}]
    result = CliRunner().invoke(start.start_app, ["claude"])
    assert result.exit_code == (1 if refused else 0), result.output
    assert "too few for Claude Code" in result.output
    assert bool(launched) is not refused


def test_opencode_context_retry_keeps_max_tokens(fake_studio, launched):
    target = "unsloth/other-GGUF"
    args = ["opencode", "--model", target, "--max-tokens", "1000", "--max-seq-length", "8192"]
    result = CliRunner().invoke(start.start_app, args)
    assert result.exit_code == 1, result.output
    command = f"unsloth start opencode --model {target} --max-tokens 1000 --max-seq-length 16384"
    assert command in result.output
    retry = CliRunner().invoke(start.start_app, shlex.split(command)[2:])
    assert retry.exit_code == 0, retry.output
    assert launched


@pytest.mark.parametrize(
    "agent, suggested", [("claude", 65536), ("opencode", 32768), ("vibe", 32768)]
)
def test_agent_context_retry_restarts_the_model_after_fitting(
    fake_studio, launched, monkeypatch, agent, suggested
):
    target = "unsloth/other-GGUF"
    started, stopped = [], []
    server = SimpleNamespace(pid = 999, poll = lambda: None)
    monkeypatch.setattr(start, "find_studio_server", lambda: None)

    def serve(
        base,
        model,
        load,
        server_options = None,
    ):
        started.append((model, load))
        fake_studio.state["models"] = [{"id": model, "context_length": load.max_seq_length or 8192}]
        start._auto_served_server = server
        return base, server

    monkeypatch.setattr(start, "_start_studio_server", serve)
    monkeypatch.setattr(start, "_shutdown_server", lambda server: stopped.append(server))
    result = CliRunner().invoke(
        start.start_app, [agent, "--model", target, "--gguf-variant", "Q8_0"]
    )
    assert result.exit_code == 1, result.output
    assert "is loaded with 8,192 tokens of context, too few" in result.output
    assert len(started) == len(stopped) == 1
    command = (
        f"unsloth start {agent} --model {target} --gguf-variant Q8_0 "
        f"--max-seq-length {suggested}"
    )
    assert command in result.output
    retry = CliRunner().invoke(start.start_app, shlex.split(command)[2:])
    assert retry.exit_code == 0, retry.output
    assert len(started) == 2
    assert started[1][0] == target
    assert started[1][1].gguf_variant == "Q8_0"
    assert started[1][1].max_seq_length == suggested
    assert launched


@pytest.mark.parametrize("args", [["--no-launch"], ["run", "hi"], []])
def test_agent_context_check_before_loading_only_refuses_the_tui(fake_studio, launched, args):
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--model", "unsloth/other-GGUF", "--max-seq-length", "16384", *args],
    )
    assert result.exit_code == 0, result.output
    assert "would load" not in result.output
    assert any(url.endswith("/api/inference/load") for _, url, _ in fake_studio)


def test_agent_context_check_does_not_refuse_a_no_launch_recipe_before_loading(fake_studio):
    # A driver may extend the recipe with --tools "" (upstream prompt-cache CI), which fits any window.
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--no-launch", "--model", "unsloth/other-GGUF", "--max-seq-length", "8192"],
    )
    assert result.exit_code == 0, result.output
    assert any(url.endswith("/api/inference/load") for _, url, _ in fake_studio)


@pytest.mark.parametrize("window, expected", [(32_768, ""), (99_999, ""), (100_000, "100000")])
def test_claude_auto_compact_window_is_blank_below_claudes_floor(window, expected):
    env = start._claude_local_env(BASE, "k", {"id": "m", "context_length": window})
    assert env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == expected
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == str(window)


def test_opencode_v2_prompt_fits_where_v1_does_not_without_launch(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "_opencode_command", lambda *_: ("opencode2", True))
    fake_studio.state["models"] = [{**MODEL, "context_length": 8_192}]
    result = CliRunner().invoke(start.start_app, ["opencode", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "so it will compact often" in result.output


def _vibe_settings(env: dict) -> tuple:
    return json.loads(env["VIBE_PROVIDERS"]), json.loads(env["VIBE_MODELS"])


def test_vibe_env(tmp_path):
    env = start._vibe_env(BASE, MODEL)
    providers, models = _vibe_settings(env)
    assert providers == [
        {
            "name": start._VIBE_PROVIDER,
            "api_base": f"{BASE}/v1",
            "api_key_env_var": start._VIBE_ENV_KEY,
            "api_style": "openai",
            "backend": "generic",
        }
    ]
    assert models == [
        {
            "name": MODEL["id"],
            "provider": start._VIBE_PROVIDER,
            "alias": start._VIBE_MODEL_ALIAS,
            "max_context_length": MODEL["context_length"],
            "auto_compact_threshold": MODEL["context_length"] - 24_000,
        }
    ]
    assert env["VIBE_ACTIVE_MODEL"] == start._VIBE_MODEL_ALIAS
    assert env["VIBE_ENABLE_TELEMETRY"] == "false"
    assert json.loads(env["VIBE_ALLOWED_MODELS"]) == ["re:" + re.escape(MODEL["id"])]


def test_vibe_env_carries_temperature_and_odd_model_ids():
    model = {"id": 'C:\\models\\q"\U0001f600.gguf', "max_context_length": 32768}
    _, models = _vibe_settings(start._vibe_env(BASE, model, {"temperature": 0.7}))
    assert models[0]["name"] == model["id"]
    assert models[0]["temperature"] == 0.7
    assert models[0]["max_context_length"] == 32768
    assert models[0]["auto_compact_threshold"] == 32768 * 3 // 4
    _, models = _vibe_settings(start._vibe_env(BASE, {"id": "m"}))
    assert set(models[0]) == {"name", "provider", "alias"}


@pytest.mark.parametrize("window", [16384, 40960, 131072, 262144])
def test_vibe_env_compaction_threshold_fits_the_window(window):
    _, models = _vibe_settings(start._vibe_env(BASE, {"id": "m", "context_length": window}))
    assert models[0]["max_context_length"] == window
    low = max(min(50_000, window // 2), 10_000)
    high = window - min(24_000, math.ceil(window / 4))
    assert low <= models[0]["auto_compact_threshold"] <= high


def test_antigravity_launch_routes_selected_model_without_editing_user_settings(
    fake_studio, monkeypatch
):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/agy")
    settings = {}
    write = start._write_private_json

    def record(path, data):
        if path.name == "settings.json":
            settings.update(data)
        write(path, data)

    monkeypatch.setattr(start, "_write_private_json", record)
    captured = _capture_launch(
        monkeypatch, ["antigravity", "--yolo", "--continue", "--", "-p", "hello"]
    )
    command, env = captured["command"], captured["env"]
    assert command[0] == "/usr/local/bin/agy"
    assert command[-6:] == [
        "--model",
        "unsloth",
        "--dangerously-skip-permissions",
        "--continue",
        "-p",
        "hello",
    ]
    assert not Path(command[command.index("--settings") + 1]).exists()
    assert settings["modelProvider"] == "gemini"
    custom = settings["customModelsConfig"]["customModels"]["unsloth"]
    assert custom["label"] == MODEL["id"]
    assert custom["maxTokens"] - 65536 == MODEL["context_length"] * 3 // 4
    assert env["GOOGLE_GEMINI_BASE_URL"].startswith("http://127.0.0.1:")
    assert env["GEMINI_API_KEY"] and env["GEMINI_API_KEY"] != "sk-unsloth-feedfacefeedface"
    assert "UNSLOTH_API_KEY" not in env


def _commands_with_a_temperature():
    commands = typer.main.get_command(start.start_app).commands
    return {
        name: command
        for name, command in commands.items()
        if any(param.name == "temperature" for param in command.params)
    }


def test_every_agent_takes_a_temperature():
    assert {"claude", "codex", "opencode", "openclaw", "vibe"} <= set(
        _commands_with_a_temperature()
    )


@pytest.mark.parametrize("flag", ["--temperature", "--temp"])
@pytest.mark.parametrize("agent", sorted(_commands_with_a_temperature()))
def test_both_temperature_names_stay_with_unsloth(agent, flag):
    command = _commands_with_a_temperature()[agent]
    for argv in ([flag, "0.3", "-p", "hi"], [f"{flag}=0.3", "-p", "hi"]):
        context = command.make_context(agent, argv)
        assert context.params["temperature"] == 0.3
        assert context.args == ["-p", "hi"]


@pytest.mark.parametrize("flag", ["--temperature", "--temp"])
def test_claude_launch_does_not_receive_the_temperature_flag(fake_studio, monkeypatch, flag):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    captured = _capture_launch(monkeypatch, ["claude", flag, "0.3", "-p", "hi"])
    assert flag not in captured["command"] and "0.3" not in captured["command"]
    assert json.loads(captured["env"]["CLAUDE_CODE_EXTRA_BODY"])["temperature"] == 0.3


def test_antigravity_no_launch_prints_replayable_launcher_command(fake_studio):
    result = CliRunner().invoke(
        start.start_app, ["antigravity", "--no-launch", "--temperature", "0.2", "--", "-p", "hello"]
    )
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == [
        "unsloth",
        "start",
        "antigravity",
        "--model",
        MODEL["id"],
        "--temperature",
        "0.2",
        "--",
        "-p",
        "hello",
    ]
    assert "GOOGLE_GEMINI_BASE_URL" not in result.output


def test_antigravity_no_launch_replays_the_inferred_local_checkpoint(fake_studio, monkeypatch):
    local_path = "/srv/models/local-checkpoint"
    public_id = "local-checkpoint"
    fake_studio.state["models"] = [{"id": public_id, "loaded": True, "context_length": 32768}]
    monkeypatch.setattr(
        start,
        "_inference_status",
        lambda *args: {
            "active_model": public_id,
            "model_identifier": local_path,
            "requested_context_length": 32768,
        },
    )
    load_targets = []

    def load(base, key, model, options, payload):
        load_targets.append(payload["model_path"])
        return {"status": "already_loaded", "model": public_id}

    monkeypatch.setattr(start, "_load_model_with_progress", load)
    runner = CliRunner()
    preview = runner.invoke(
        start.start_app, ["antigravity", "--no-launch", "--context-length", "32768"]
    )
    assert preview.exit_code == 0, preview.output
    command = _launch_command(preview.output)
    replay = runner.invoke(start.start_app, [*command[2:], "--no-launch"])
    assert replay.exit_code == 0, replay.output
    assert load_targets == [local_path, local_path]


@pytest.mark.parametrize("source", ["unrestricted", "file", "env"])
def test_vibe_subagent_keeps_cloud_model_and_uses_local_context(
    fake_studio, monkeypatch, tmp_path, source
):
    fake_studio.state["models"] = [{**MODEL, "context_length": 40960, "max_context_length": 131072}]
    monkeypatch.setenv("VIBE_HOME", str(tmp_path))
    monkeypatch.delenv("VIBE_ALLOWED_MODELS", raising = False)
    if source != "unrestricted":
        (tmp_path / "config.toml").write_text('allowed_models = ["cloud-*"]')
    if source == "env":
        monkeypatch.setenv("VIBE_ALLOWED_MODELS", '["parent"]')
    monkeypatch.setenv("VIBE_ACTIVE_MODEL", "cloud")
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/vibe")
    env = _capture_launch(monkeypatch, ["vibe", "--as-subagent", "--persist"])["env"]
    assert env["VIBE_ACTIVE_MODEL"] == "cloud"
    if source == "unrestricted":
        assert "VIBE_ALLOWED_MODELS" not in env
    else:
        parent = "parent" if source == "env" else "cloud-*"
        assert json.loads(env["VIBE_ALLOWED_MODELS"]) == [parent, "re:" + re.escape(MODEL["id"])]
    path = tmp_path / "agents" / "vibe-subagent"
    assert json.loads(env["VIBE_AGENT_PATHS"]) == [str(path)]
    profile = (path / "unsloth.toml").read_text()
    model = json.loads(env["VIBE_MODELS"])[0]
    assert 'agent_type = "subagent"' in profile and f'active_model = "{model["alias"]}"' in profile
    assert model["max_context_length"] == 40960
    assert model["auto_compact_threshold"] == 30720


def test_connect_vibe_no_launch_uses_env_only(fake_studio, tmp_path):
    result = CliRunner().invoke(start.start_app, ["vibe", "--no-launch", "--yolo"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "UNSLOTH_API_KEY", "sk-unsloth-feedfacefeedface")
    _assert_env_set(result.output, "VIBE_ACTIVE_MODEL", start._VIBE_MODEL_ALIAS)
    assert "VIBE_HOME" not in result.output
    assert _launch_command(result.output) == ["vibe", "--auto-approve"]
    assert not (tmp_path / "agents" / "vibe").exists()


def test_vibe_launch_keeps_user_home(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/vibe")
    captured = _capture_launch(monkeypatch, ["vibe", "--temperature", "0.6", "-p", "hi"])
    assert captured["command"][-3:] == ["/usr/local/bin/vibe", "-p", "hi"]
    assert captured["env"].get("HOME") == os.environ.get("HOME")
    assert "VIBE_HOME" not in captured["env"]
    assert _vibe_settings(captured["env"])[1][0]["temperature"] == 0.6


@pytest.mark.skipif(shutil.which("vibe") is None, reason = "needs the mistral-vibe CLI")
@pytest.mark.parametrize("window", [40960, MODEL["context_length"]])
def test_vibe_real_cli_reaches_unsloth(monkeypatch, tmp_path, window):
    requests = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.headers.get("Authorization"), body))
            chunks = [
                {"choices": [{"index": 0, "delta": {"content": "pong"}, "finish_reason": "stop"}]},
                # Vibe 3 refuses a stream without usage; Studio sends it for include_usage.
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                },
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write("".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode())
            self.wfile.write(b"data: [DONE]\n\n")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(
        start,
        "_connect",
        lambda *args, **kwargs: (base, "sk-unsloth-e2e", {**MODEL, "context_length": window}),
    )
    monkeypatch.setenv("VIBE_HOME", str(tmp_path / "vibe"))
    monkeypatch.chdir(tmp_path)
    try:
        result = CliRunner().invoke(
            start.start_app,
            ["vibe", "--yolo", "--temperature", "0.5", "--disabled-tools", "*", "-p", "Reply pong"],
        )
    finally:
        server.shutdown()
    assert result.exit_code == 0, result.output
    assert requests, "vibe never called the Unsloth /v1 endpoint"
    auth, body = requests[0]
    assert auth == "Bearer sk-unsloth-e2e"
    assert body["model"] == MODEL["id"]
    assert body["temperature"] == 0.5


@pytest.mark.parametrize(
    ("argv", "status", "expected"),
    [
        ([], {"model_identifier": MODEL["id"], "inference": {"temperature": 1.0}}, 1.0),
        (
            ["--temperature", "0.3"],
            {"model_identifier": MODEL["id"], "inference": {"temperature": 1.0}},
            0.3,
        ),
        ([], {"model_identifier": "other/model", "inference": {"temperature": 1.0}}, None),
        ([], {}, None),
    ],
)
def test_vibe_sends_recommended_temperature(fake_studio, monkeypatch, argv, status, expected):
    monkeypatch.setattr(start, "_inference_status", lambda *args: status)
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/vibe")
    captured = _capture_launch(monkeypatch, ["vibe", *argv])
    assert json.loads(captured["env"]["VIBE_MODELS"])[0].get("temperature") == expected


def test_vibe_sends_the_kept_models_recommended_temperature(fake_studio, monkeypatch):
    def status(
        base,
        key,
        model_id = None,
    ):
        if model_id == MODEL["id"]:
            return {"active_model": MODEL["id"], "inference": {"temperature": 0.6}}
        return {"active_model": "unsloth/Other-GGUF", "inference": {"temperature": 1.0}}

    monkeypatch.setattr(start, "_inference_status", status)
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/vibe")
    captured = _capture_launch(monkeypatch, ["vibe"])
    assert json.loads(captured["env"]["VIBE_MODELS"])[0].get("temperature") == 0.6


def test_vibe_install_hint_per_os(monkeypatch):
    monkeypatch.setattr(start.os, "name", "nt")
    assert start._vibe_install_hint() == start._VIBE_WINDOWS_INSTALL_HINT
    monkeypatch.setattr(start.os, "name", "posix")
    assert start._vibe_install_hint() == start._VIBE_POSIX_INSTALL_HINT


@pytest.mark.skipif(os.name == "nt", reason = "WSL scenario")
def test_dsh_under_wsl_gets_the_windows_patch_path(fake_studio, monkeypatch):
    windows_path = r"\\wsl.localhost\Ubuntu\tmp\unsloth.patch.yml"
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    shim = "/mnt/c/Users/x/AppData/Roaming/npm/dsh"
    monkeypatch.setattr(start.shutil, "which", lambda _: shim)
    monkeypatch.setattr(start, "is_deepseek_harness_executable", lambda _: True)
    monkeypatch.setattr(start.subprocess, "check_output", lambda *args, **kwargs: windows_path)
    captured = _capture_launch(monkeypatch, ["dsh", "--profile", "headless", "hi"])
    command = captured["command"]
    assert command[command.index("--patch") + 1] == windows_path, command


def test_dsh_yolo_sets_permission_mode(fake_studio):
    result = CliRunner().invoke(start.start_app, ["dsh", "--yolo", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "DSH_PERMISSION_MODE", "danger-full-access")


def test_dsh_without_yolo_pins_the_safe_permission_mode(fake_studio):
    result = CliRunner().invoke(start.start_app, ["dsh", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "DSH_PERMISSION_MODE", "workspace-write")


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["dsh"], "workspace-write"),
        (["dsh", "--yolo"], "danger-full-access"),
    ],
)
def test_dsh_permission_mode_overrides_an_inherited_bypass(
    argv, expected, fake_studio, monkeypatch
):
    monkeypatch.setenv("DSH_PERMISSION_MODE", "danger-full-access")
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/dsh")
    monkeypatch.setattr(start, "is_deepseek_harness_executable", lambda _: True)
    captured = _capture_launch(monkeypatch, argv)
    assert captured["env"]["DSH_PERMISSION_MODE"] == expected


def test_start_dsh_forwards_reasoning_effort(fake_studio, monkeypatch):
    yaml = pytest.importorskip("yaml")
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", "http://127.0.0.1:8888")
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    captured = {}
    fake = SimpleNamespace(pid = 1, poll = lambda: None)

    def fake_start(
        base,
        model,
        load,
        server_options = None,
    ):
        captured["server_options"] = server_options
        start._auto_served_server = fake
        return base, fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(start, "_shutdown_server", lambda server: None)
    monkeypatch.setattr(start, "_managed_node_tools", lambda: None)
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/dsh")
    monkeypatch.setattr(start, "is_deepseek_harness_executable", lambda _: True)

    def run(
        command,
        env = None,
        **kwargs,
    ):
        captured["command"] = command
        captured["patch"] = Path(command[command.index("--patch") + 1]).read_text()
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(start.subprocess, "run", run)

    result = CliRunner().invoke(
        start.start_app,
        ["dsh", "--model", "unsloth/gemma-4-E2B-it-GGUF", "--reasoning-effort", "high"],
    )
    assert result.exit_code == 0, result.output
    assert captured["server_options"].reasoning_effort is None
    assert "--reasoning-effort" not in captured["command"]
    provider = yaml.safe_load(captured["patch"])[0]["config"]["providers"][start._DSH_PROVIDER]
    assert provider["compat"]["chatTemplateKwargs"] == {"reasoning_effort": "high"}


def test_wsl_bridge_names_flags_paths_not_scalars():
    env = {
        "CODEX_HOME": "/tmp/sess/codex",
        "HOME": "/tmp/sess/pi",
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "4096",
        "ANTHROPIC_BASE_URL": "http://127.0.0.1:8888",
        "USERPROFILE": r"C:\Users\x",
    }
    names = start._wsl_bridge_names(env, ("ANTHROPIC_API_KEY",))
    assert "CODEX_HOME/p" in names
    assert "HOME/p" in names
    assert "USERPROFILE/p" in names
    assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW" in names
    assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW/p" not in names
    assert "ANTHROPIC_BASE_URL" in names
    assert "ANTHROPIC_API_KEY" in names


def test_merge_wslenv_dedups_on_base_name():
    merged = start._merge_wslenv("CODEX_HOME/p:FOO", ("CODEX_HOME/p", "BAR/p"))
    parts = merged.split(":")
    assert parts.count("CODEX_HOME/p") == 1
    assert "FOO" in parts and "BAR/p" in parts


def test_merge_wslenv_upgrades_existing_unflagged_entry():
    merged = start._merge_wslenv("HOME:FOO", ("HOME/p", "CODEX_HOME/p"))
    parts = merged.split(":")
    assert "HOME/p" in parts and "HOME" not in parts
    assert parts.count("HOME/p") == 1
    assert "FOO" in parts
    assert "CODEX_HOME/p" in parts


def test_powershell_quote_single_quotes_json():
    assert start._powershell_quote("--settings") == "--settings"
    assert start._powershell_quote("unsloth/gemma-4-26B") == "unsloth/gemma-4-26B"
    overlay = start._claude_settings_overlay("unsloth/gemma-4-26B")
    quoted = start._powershell_quote(overlay)
    assert quoted == "'" + overlay + "'"
    assert "\\" not in quoted
    assert start._powershell_quote("a'b") == "'a''b'"


_NATIVE_YOLO = {
    "claude": "--dangerously-skip-permissions",
    "codex": "--dangerously-bypass-approvals-and-sandbox",
    "hermes": "--yolo",
    "pi": "--approve",
}


@pytest.mark.parametrize("agent, native", sorted(_NATIVE_YOLO.items()))
def test_yolo_routes_to_native_flag(fake_studio, agent, native):
    result = CliRunner().invoke(start.start_app, [agent, "--yolo", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert native in result.output


@pytest.mark.parametrize("agent, native", sorted(_NATIVE_YOLO.items()))
def test_no_yolo_omits_native_flag(fake_studio, agent, native):
    result = CliRunner().invoke(start.start_app, [agent, "--no-launch"])
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command and command[0] == agent, result.output
    assert native not in command


@pytest.mark.parametrize(
    "alias",
    ["--yolo", "--dangerously-skip-permissions", "--dangerously-bypass-approvals-and-sandbox"],
)
def test_yolo_aliases_are_interchangeable(fake_studio, alias):
    claude = CliRunner().invoke(start.start_app, ["claude", alias, "--no-launch"])
    assert claude.exit_code == 0, claude.output
    assert "--dangerously-skip-permissions" in claude.output
    assert "--dangerously-bypass-approvals-and-sandbox" not in claude.output

    codex = CliRunner().invoke(start.start_app, ["codex", alias, "--no-launch"])
    assert codex.exit_code == 0, codex.output
    assert "--dangerously-bypass-approvals-and-sandbox" in codex.output
    assert "--dangerously-skip-permissions" not in codex.output

    opencode = CliRunner().invoke(
        start.start_app,
        ["opencode", alias, "--no-launch", "run", "hello"],
    )
    assert opencode.exit_code == 0, opencode.output
    assert _launch_command(opencode.output) == ["opencode", "run", "hello", "--auto"]
    assert "permission" not in _opencode_inline_config(opencode.output)


def test_yolo_opencode_bare_no_launch_uses_permission_fallback(fake_studio, tmp_path):
    result = CliRunner().invoke(start.start_app, ["opencode", "--yolo", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert config["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }


def test_yolo_opencode_run_uses_native_auto(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--yolo", "--no-launch", "run", "hello"],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command == ["opencode", "run", "hello", "--auto"]
    assert "permission" not in _opencode_inline_config(result.output)


def test_yolo_opencode_v2_run_uses_standalone_and_native_auto(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "_opencode_command", lambda *_: ("opencode2", True))

    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--yolo", "--no-launch", "run", "hello"],
    )

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == [
        "opencode2",
        "run",
        "--standalone",
        "hello",
        "--auto",
    ]
    assert "permission" not in _opencode_inline_config(result.output)


def test_yolo_opencode_v2_mini_uses_permission_fallback(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "_opencode_command", lambda *_: ("opencode2", True))

    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--yolo", "--no-launch", "mini"],
    )

    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode2", "mini", "--standalone"]
    assert _opencode_inline_config(result.output)["permission"]["edit"] == "allow"


def test_yolo_opencode_tui_resume_uses_native_auto(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--yolo", "--no-launch", "--session", "sid"],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command == ["opencode", "--session", "sid", "--auto"]
    assert "permission" not in _opencode_inline_config(result.output)


def test_no_yolo_opencode_run_omits_native_auto(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--no-launch", "run", "hello"],
    )
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode", "run", "hello"]
    assert "permission" not in _opencode_inline_config(result.output)


def test_yolo_opencode_bare_launch_uses_native_auto(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/opencode")
    monkeypatch.setattr(start, "_opencode_supports_native_auto", lambda *_: True)
    captured = _capture_launch(monkeypatch, ["opencode", "--yolo"])
    assert captured["command"][1:] == ["--auto"]
    assert "--model" not in captured["command"]
    assert "permission" not in json.loads(captured["env"]["OPENCODE_CONFIG_CONTENT"])


def test_yolo_opencode_v2_bare_launch_omits_root_model(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "_opencode_command", lambda *_: ("opencode2", True))
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/opencode2")
    captured = _capture_launch(monkeypatch, ["opencode", "--yolo"])

    assert captured["command"][0].endswith("opencode2")
    assert captured["command"][1:] == ["--standalone", "--auto"]
    assert "--model" not in captured["command"]


def test_yolo_opencode_native_auto_clears_prior_config_fallback(fake_studio, tmp_path):
    fallback = CliRunner().invoke(
        start.start_app,
        ["opencode", "--yolo", "--no-launch"],
    )
    assert fallback.exit_code == 0, fallback.output

    native = CliRunner().invoke(
        start.start_app,
        ["opencode", "--yolo", "--no-launch", "run", "hello"],
    )
    assert native.exit_code == 0, native.output
    assert _launch_command(native.output) == ["opencode", "run", "hello", "--auto"]
    assert "permission" not in _opencode_inline_config(native.output)
    config = json.loads((tmp_path / "agents" / "opencode" / "opencode.json").read_text())
    assert "permission" not in config


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("1.17.11", False),
        ("1.17.12", True),
        ("opencode 1.18.2", True),
        ("development build", False),
    ],
)
def test_opencode_native_auto_version_gate(monkeypatch, version, expected):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/opencode")
    monkeypatch.setattr(start.subprocess, "check_output", lambda *args, **kwargs: version)
    assert start._opencode_supports_native_auto() is expected


def test_opencode_native_auto_assumes_current_without_local_binary(monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: None)
    assert start._opencode_supports_native_auto() is True


def test_yolo_opencode_old_version_uses_config_fallback(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/opencode")
    monkeypatch.setattr(start.subprocess, "check_output", lambda *args, **kwargs: "1.17.11")
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--yolo", "--no-launch", "run", "hello"],
    )
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode", "run", "hello"]
    assert _opencode_inline_config(result.output)["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }


@pytest.mark.parametrize(
    ("args", "expected", "native"),
    [
        ([], ["--auto"], True),
        (["run", "hello"], ["run", "hello", "--auto"], True),
        (
            ["run", "hello", "--", "--literal"],
            ["run", "hello", "--auto", "--", "--literal"],
            True,
        ),
        (["--print-logs", "run", "hello"], ["--print-logs", "run", "hello", "--auto"], True),
        (["--session", "serve"], ["--session", "serve", "--auto"], True),
        (["serve"], ["serve"], False),
        (["--print-logs", "serve"], ["--print-logs", "serve"], False),
        (["run", "--auto", "hello"], ["run", "--auto", "hello"], True),
        (["generate"], ["generate"], False),
        (["console", "login"], ["console", "login"], False),
        (["--mini"], ["--mini"], False),
        (["--session", "sid", "--mini"], ["--session", "sid", "--mini"], False),
    ],
)
def test_opencode_native_auto_args(args, expected, native):
    assert start._opencode_native_auto_args(args, True) == (expected, native)
    assert start._opencode_native_auto_args(args, False) == (args, False)


def test_yolo_opencode_non_agent_subcommand_uses_config_fallback(fake_studio):
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--yolo", "--no-launch", "serve"],
    )
    assert result.exit_code == 0, result.output
    command = _launch_command(result.output)
    assert command == ["opencode", "serve"]
    assert _opencode_inline_config(result.output)["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }


@pytest.mark.parametrize("passthrough", (["generate"], ["console", "login"], ["--mini"]))
def test_yolo_opencode_no_auto_command_uses_config_fallback(fake_studio, passthrough):
    result = CliRunner().invoke(
        start.start_app,
        ["opencode", "--yolo", "--no-launch", *passthrough],
    )
    assert result.exit_code == 0, result.output
    assert _launch_command(result.output) == ["opencode", *passthrough]
    assert _opencode_inline_config(result.output)["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }


OPENCODE_ASKS = {"edit*": "ask", "bash*": "ask", "webfetch*": "ask"}
OPENCODE_V2_ASKS = {
    "edit": "ask",
    "bash": "ask",
    "webfetch": "ask",
    "external_directory": "ask",
}


@pytest.mark.parametrize("args", [[], ["--as-subagent"], ["run", "hello"]])
@pytest.mark.parametrize("v2", [False, True])
def test_no_yolo_opencode_asks_before_tools(fake_studio, tmp_path, monkeypatch, args, v2):
    monkeypatch.setattr(start, "_opencode_command", lambda: ("opencode", v2))
    argv = ["opencode", "--no-launch", *args]
    name = "opencode-subagent" if "--as-subagent" in args else "opencode"
    path = tmp_path / "agents" / name / "opencode.json"
    written = []
    for _ in range(2):
        result = CliRunner().invoke(start.start_app, argv)
        assert result.exit_code == 0, result.output
        assert "permission" not in _opencode_inline_config(result.output)
        written.append(path.read_text())
    config = json.loads(written[0])
    assert config["permission"] == (OPENCODE_V2_ASKS if v2 else OPENCODE_ASKS)
    edit = "edit" if v2 else "edit*"
    assert config["agent"]["plan"]["permission"][edit]["*"] == "deny"
    assert config["agent"]["explore"] == {"permission": {edit: {"**": "deny", "*": "deny"}}}
    assert written[0] == written[1]


def _opencode_plain_config(path, v2):
    start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path, v2 = v2)
    return json.loads(path.read_text())


@pytest.mark.parametrize("v2", [False, True])
@pytest.mark.parametrize(
    ("rules", "ruled"),
    [
        ('{"permission": "allow"}', {"edit", "bash", "webfetch", "external_directory"}),
        ('{"permission": {"*": "deny"}}', {"edit", "bash", "webfetch", "external_directory"}),
        ('{"permission": {"bash": "allow"}}', {"bash"}),
        ('{"permission": {"bash": {"git *": "allow", "rm *": "deny"}}}', {"bash"}),
        ('{"permission": {"ba*": "deny", "web?etch": "allow"}}', {"bash", "webfetch"}),
        ('{"permission": {"bash": {}, "read": "ask"}}', set()),
        ('{"tools": {"bash": false, "write": true}}', {"bash", "edit"}),
        ('{\n// mine\n"permission": {"edit": "allow",},\n}', {"edit"}),
        ("{ broken", set()),
    ],
)
def test_opencode_keeps_the_users_own_rules(tmp_path, v2, rules, ruled):
    if v2 and "ba*" in rules:
        rules = rules.replace("ba*", "sh*")
    (tmp_path / "xdg" / "opencode").mkdir(parents = True)
    (tmp_path / "xdg" / "opencode" / "opencode.jsonc").write_text(rules)
    asked = {
        tool.rstrip("*")
        for tool in _opencode_plain_config(tmp_path / "s.json", v2).get("permission", {})
    }
    assert asked == set(OPENCODE_V2_ASKS if v2 else ("edit", "bash", "webfetch")) - ruled


def test_opencode_v2_keeps_native_rules_from_its_config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(tmp_path / "oc"))
    (tmp_path / "oc").mkdir()
    rules = [{"action": "shell", "resource": "git *", "effect": "allow"}]
    (tmp_path / "oc" / "opencode.json").write_text(json.dumps({"permissions": rules}))
    permission = _opencode_plain_config(tmp_path / "s.json", True)["permission"]
    assert permission == {k: v for k, v in OPENCODE_V2_ASKS.items() if k != "bash"}


def test_opencode_drops_its_asks_once_the_user_has_rules_or_yolo(tmp_path):
    path, user = tmp_path / "s.json", tmp_path / "xdg" / "opencode" / "config.json"
    assert _opencode_plain_config(path, False)["permission"] == OPENCODE_ASKS
    user.parent.mkdir(parents = True)
    user.write_text('{"permission": {"edit": "allow"}}')
    config = _opencode_plain_config(path, False)
    assert config["permission"] == {"bash*": "ask", "webfetch*": "ask"}
    assert "agent" not in config
    start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = True, native_auto = True)
    assert "permission" not in json.loads(path.read_text())


@pytest.mark.parametrize("v2", [False, True])
def test_opencode_project_rules_stay_above_the_asks(tmp_path, monkeypatch, v2):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents = True)
    (repo / "src").mkdir()
    monkeypatch.chdir(repo / "src")
    asks = OPENCODE_V2_ASKS if v2 else OPENCODE_ASKS

    (repo / "opencode.json").write_text('{"permission": {"*": "ask", "bash": "allow"}}')
    config = _opencode_plain_config(tmp_path / "s.json", v2)
    assert config["permission"] == asks
    assert "agent" not in config

    (repo / "opencode.json").write_text('{"tools": {"bash": false}}')
    config = _opencode_plain_config(tmp_path / "s.json", v2)
    assert config["permission"] == (asks if v2 else {"edit*": "ask", "webfetch*": "ask"})


@pytest.mark.parametrize("v2", [False, True])
def test_opencode_keeps_the_users_plan_agent(tmp_path, v2):
    user = tmp_path / "xdg" / "opencode"
    user.mkdir(parents = True)
    plan = {"agent": {"plan": {"model": "a/b"}}}
    (user / "opencode.json").write_text(json.dumps(plan))
    assert "plan" in _opencode_plain_config(tmp_path / "s.json", v2)["agent"]
    plan["agent"]["plan"]["permission"] = {"edit": "allow"}
    (user / "opencode.json").write_text(json.dumps(plan))
    assert "plan" not in _opencode_plain_config(tmp_path / "s.json", v2)["agent"]


@pytest.mark.parametrize("name", ["plan", "explore"])
@pytest.mark.parametrize(
    ("v2", "source", "entry", "allowed"),
    [
        *(
            (v2, source, entry, allowed)
            for v2 in (False, True)
            for source, entry, allowed in (
                ("user", {"permission": {"bash": "deny"}}, {}),
                ("user", {"tools": {"bash": False}}, {}),
                ("user", {"permission": {"edit": {"docs/*": "allow"}}}, {"docs/*": "allow"}),
                ("session", {"permission": {"bash": "deny"}}, {}),
                ("session", {"model": "a/b"}, {}),
                ("project", {"edit": {"docs/*": "allow"}}, {"docs/*": "allow"}),
            )
        ),
        (True, "native", [{"action": "shell", "resource": "*", "effect": "deny"}], {}),
        (
            True,
            "native",
            [{"action": "edit", "resource": "docs/*", "effect": "allow"}],
            {"docs/*": "allow"},
        ),
        (True, "file", "description: Mine: careful", {}),
        (True, "file", "disable: false # default: enabled", {}),
        (True, "file", "description: Mine: careful\npermission:\n  bash: deny", {}),
    ],
)
def test_opencode_read_only_agents_stay_read_only(
    tmp_path, monkeypatch, name, v2, source, entry, allowed
):
    user, repo, path = tmp_path / "xdg" / "opencode", tmp_path / "repo", tmp_path / "s.json"
    (user / "agent").mkdir(parents = True)
    (repo / ".git").mkdir(parents = True)
    monkeypatch.chdir(repo)
    if source == "user":
        (user / "opencode.json").write_text(json.dumps({"agent": {name: entry}}))
    elif source == "native":
        (user / "opencode.json").write_text(json.dumps({"agents": {name: {"permissions": entry}}}))
    elif source == "file":
        (user / "agent" / f"{name}.md").write_text(f"---\n{entry}\n---\nPlan.\n")
    elif source == "project":
        (repo / "opencode.json").write_text(json.dumps({"permission": entry}))
    else:
        path.write_text(json.dumps({"agent": {name: entry}}))
    base = start._OPENCODE_READ_ONLY_AGENTS[name]
    for _ in range(2):
        written = _opencode_plain_config(path, v2)["agent"][name]
        rule = written["permission"].pop("edit" if v2 else "edit*")
        assert list(rule.items()) == [*base.items(), *allowed.items()]
    if source == "session":
        assert written == {"permission": {}, **entry}

    (user / "opencode.json").write_text(json.dumps({"permission": {"edit": "allow"}}))
    agents = _opencode_plain_config(path, v2).get("agent")
    assert agents == ({name: entry} if source == "session" else None)


@pytest.mark.parametrize("v2", [False, True])
def test_opencode_saves_a_new_order_of_the_same_rules(tmp_path, capsys, v2):
    user, path = tmp_path / "xdg" / "opencode", tmp_path / "s.json"
    user.mkdir(parents = True)
    rules = {"docs/*": "deny", "docs/private/*": "allow"}
    for wanted in (rules, dict(reversed(rules.items()))):
        plan = {"agent": {"plan": {"permission": {"edit": wanted}}}}
        (user / "opencode.json").write_text(json.dumps(plan))
        written = _opencode_plain_config(path, v2)["agent"]["plan"]["permission"]
        assert list(written["edit" if v2 else "edit*"].items())[-2:] == list(wanted.items())
        assert "Updated" in capsys.readouterr().out
        _opencode_plain_config(path, v2)
        assert "Updated" not in capsys.readouterr().out


@pytest.mark.parametrize("v2", [False, True])
@pytest.mark.parametrize("name", ["plan", "explore"])
def test_opencode_read_only_agents_keep_a_partial_session_rule(tmp_path, name, v2):
    path, base = tmp_path / "s.json", start._OPENCODE_READ_ONLY_AGENTS[name]
    entry = {"permission": {"edit": {"docs/*": "allow"}}}
    path.write_text(json.dumps({"agent": {name: entry}}))
    for _ in range(2):
        rules = _opencode_plain_config(path, v2)["agent"][name]["permission"]
        assert list(rules) == ["edit", "edit*"]
        assert rules["edit"] == {"docs/*": "allow"}
        assert list(rules["edit*"].items()) == [*base.items(), ("docs/*", "allow")]


@pytest.mark.parametrize("v2", [False, True])
@pytest.mark.parametrize("name", ["plan", "explore"])
def test_opencode_read_only_agents_keep_the_last_place_of_a_repeated_rule(
    tmp_path, monkeypatch, name, v2
):
    user, repo = tmp_path / "xdg" / "opencode", tmp_path / "repo"
    user.mkdir(parents = True)
    (repo / ".git").mkdir(parents = True)
    monkeypatch.chdir(repo)
    project = {"docs/*": "allow", "docs/private/*": "allow", ".opencode/plans/*.md": "deny"}
    (repo / "opencode.json").write_text(json.dumps({"permission": {"edit": project}}))
    mine = {"agent": {name: {"permission": {"edit": {"docs/*": "deny"}}}}}
    (user / "opencode.json").write_text(json.dumps(mine))
    for _ in range(2):
        rules = _opencode_plain_config(tmp_path / "s.json", v2)["agent"][name]["permission"]
        rule = rules["edit" if v2 else "edit*"]
        assert list(rules) == ["edit" if v2 else "edit*"]
        assert list(rule.items())[-3:] == [
            ("docs/private/*", "allow"),
            (".opencode/plans/*.md", "deny"),
            ("docs/*", "deny"),
        ]


@pytest.mark.parametrize("name", ["plan", "explore"])
@pytest.mark.parametrize(
    "rules", ["permission:\n  edit: allow", "tools:\n  write: true", "disable: true"]
)
def test_opencode_v2_keeps_the_users_agent_file(tmp_path, name, rules):
    user = tmp_path / "xdg" / "opencode"
    (user / "agent").mkdir(parents = True)
    (user / "agent" / f"{name}.md").write_text(f"---\n{rules}\n---\nPlan.\n")
    assert name not in _opencode_plain_config(tmp_path / "s.json", True)["agent"]


@pytest.mark.parametrize("entry", [{"agent": {"disable": True}}, {"agents": {"disabled": True}}])
def test_opencode_v2_keeps_a_disabled_plan_agent_disabled(tmp_path, entry):
    user = tmp_path / "xdg" / "opencode"
    user.mkdir(parents = True)
    ((key, value),) = entry.items()
    (user / "opencode.json").write_text(json.dumps({key: {"plan": value}}))
    assert "plan" not in _opencode_plain_config(tmp_path / "s.json", True)["agent"]


@pytest.mark.parametrize("yolo", [False, True])
@pytest.mark.parametrize("v2", [False, True])
@pytest.mark.parametrize(
    "rules",
    [
        {"edit*": "deny"},
        {"webfetch*": {"*": "ask", "https://evil.example/*": "deny"}},
        {"edit*": "allow"},
        {"task*": "ask", "external_directory*": "deny"},
    ],
)
def test_opencode_keeps_wildcard_rules_it_did_not_write(tmp_path, rules, v2, yolo):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"permission": rules}))
    for _ in range(2):
        start.write_opencode_config(
            BASE, "sk-unsloth-abc", MODEL, path, yolo = yolo, native_auto = yolo, v2 = v2
        )
        permission = json.loads(path.read_text())["permission"]
        assert {name: permission.get(name) for name in rules} == rules
        assert not {name.rstrip("*") for name in rules} & permission.keys()


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({"bash*": "deny"}, {"bash*": "deny"}),
        ({"bash": "allow", "bash*": "deny"}, {"bash": "ask", "bash*": "deny"}),
        ({"bash*": "ask", "ba*": "deny"}, {"bash*": "ask", "ba*": "deny"}),
        ({"bash": "allow", "ba*": "deny"}, {"bash*": "ask", "ba*": "deny"}),
    ],
)
def test_opencode_ask_stays_below_the_sessions_own_rules(tmp_path, before, after):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"permission": before}))
    for _ in range(2):
        permission = _opencode_plain_config(path, False)["permission"]
        assert [(k, v) for k, v in permission.items() if k.startswith("ba")] == [*after.items()]


def test_no_yolo_opencode_flips_prior_yolo_allow_to_ask(fake_studio, tmp_path):
    yolo = CliRunner().invoke(start.start_app, ["opencode", "--yolo", "--no-launch"])
    assert yolo.exit_code == 0, yolo.output
    config_path = tmp_path / "agents" / "opencode" / "opencode.json"
    assert json.loads(config_path.read_text())["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }
    plain = CliRunner().invoke(start.start_app, ["opencode", "--no-launch"])
    assert plain.exit_code == 0, plain.output
    assert json.loads(config_path.read_text())["permission"] == OPENCODE_ASKS


def test_yolo_openclaw_writes_exec_policy(fake_studio, tmp_path):
    result = CliRunner().invoke(start.start_app, ["openclaw", "--yolo", "--no-launch"])
    assert result.exit_code == 0, result.output
    state = tmp_path / "agents" / "openclaw"
    config = json.loads((state / "openclaw.json").read_text())
    assert config["tools"]["exec"] == {"host": "gateway", "security": "full", "ask": "off"}
    assert not (state / "exec-approvals.json").exists()


def test_no_yolo_openclaw_leaves_fresh_config_untouched(fake_studio, tmp_path):
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    assert result.exit_code == 0, result.output
    state = tmp_path / "agents" / "openclaw"
    config = json.loads((state / "openclaw.json").read_text())
    assert "exec" not in config.get("tools", {})
    assert not (state / "exec-approvals.json").exists()


OPENCLAW_APPROVAL_PLUGIN_REF = "${OPENCLAW_STATE_DIR}/unsloth-exec-approval.mjs"


@pytest.mark.parametrize("plugins", [{"enabled": False}, {"deny": ["unsloth-exec-approval"]}])
def test_openclaw_stops_if_approval_plugin_is_disabled(fake_studio, tmp_path, plugins):
    path = tmp_path / "agents" / "openclaw" / "openclaw.json"
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps({"plugins": plugins}))
    argv = ["openclaw", "--no-launch"]
    assert CliRunner().invoke(start.start_app, [*argv, "--yolo"]).exit_code == 0
    before = path.read_bytes()
    result = CliRunner().invoke(start.start_app, argv)
    assert result.exit_code == 1
    assert "cannot ask before running shell commands" in result.output
    assert path.read_bytes() == before


def test_write_openclaw_config_non_yolo_asks_before_exec(tmp_path):
    path = tmp_path / "openclaw.json"
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    plugins = json.loads(path.read_text())["plugins"]
    assert plugins["load"]["paths"] == [OPENCLAW_APPROVAL_PLUGIN_REF]
    assert plugins["entries"]["unsloth-exec-approval"] == {"enabled": True}
    source = (tmp_path / "unsloth-exec-approval.mjs").read_text()
    assert '"before_tool_call"' in source
    assert "requireApproval" in source
    assert '{ matcher: ["exec"] }' in source
    assert '"allow-always"' not in source


def test_write_openclaw_config_yolo_has_no_approval_plugin(tmp_path):
    path = tmp_path / "openclaw.json"
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = True)
    assert "plugins" not in json.loads(path.read_text())
    assert not (tmp_path / "unsloth-exec-approval.mjs").exists()


def test_write_openclaw_config_plain_then_yolo_drops_approval_plugin(tmp_path):
    path = tmp_path / "openclaw.json"
    path.write_text(
        json.dumps(
            {
                "plugins": {
                    "load": {"paths": ["/opt/mine.mjs"]},
                    "entries": {"mine": {"enabled": True}},
                }
            }
        )
    )
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = True)
    plugins = json.loads(path.read_text())["plugins"]
    assert plugins == {"load": {"paths": ["/opt/mine.mjs"]}, "entries": {"mine": {"enabled": True}}}
    assert not (tmp_path / "unsloth-exec-approval.mjs").exists()


def test_write_openclaw_config_approval_plugin_is_idempotent_and_allowlisted(tmp_path):
    path = tmp_path / "openclaw.json"
    path.write_text(json.dumps({"plugins": {"allow": ["memory-core"]}}))
    for _ in range(2):
        start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    plugins = json.loads(path.read_text())["plugins"]
    assert plugins["load"]["paths"] == [OPENCLAW_APPROVAL_PLUGIN_REF]
    assert plugins["allow"] == ["memory-core", "unsloth-exec-approval"]


@pytest.mark.parametrize("yolo", [False, True])
def test_openclaw_launch_asks_before_exec_unless_yolo(fake_studio, tmp_path, yolo):
    args = ["openclaw", "--no-launch", *(["--yolo"] if yolo else [])]
    result = CliRunner().invoke(start.start_app, args)
    assert result.exit_code == 0, result.output
    state = tmp_path / "agents" / "openclaw"
    config = json.loads((state / "openclaw.json").read_text())
    paths = config.get("plugins", {}).get("load", {}).get("paths", [])
    assert (OPENCLAW_APPROVAL_PLUGIN_REF in paths) is not yolo
    assert (state / "unsloth-exec-approval.mjs").exists() is not yolo


def test_write_opencode_config_yolo_unit(tmp_path):
    path = tmp_path / "opencode.json"
    start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = True)
    config = json.loads(path.read_text())
    assert config["permission"] == {
        "edit": "allow",
        "bash": "allow",
        "webfetch": "allow",
        "external_directory": {"*": "allow"},
    }


def test_write_openclaw_config_yolo_unit(tmp_path):
    path = tmp_path / "openclaw.json"
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = True)
    config = json.loads(path.read_text())
    assert config["tools"]["exec"] == {"host": "gateway", "security": "full", "ask": "off"}
    assert not (path.parent / "exec-approvals.json").exists()


# What older `unsloth start openclaw --yolo` wrote.
LEGACY_OPENCLAW_YOLO_APPROVALS = {
    "version": 1,
    "defaults": {"security": "full", "ask": "off", "askFallback": "full"},
}


@pytest.mark.parametrize("yolo", [True, False])
@pytest.mark.parametrize(
    "extra",
    [{}, {"socket": {"path": "/tmp/exec-approvals.sock", "token": "t"}, "agents": {}}],
)
def test_write_openclaw_config_retires_legacy_yolo_approvals(tmp_path, capsys, yolo, extra):
    path = tmp_path / "openclaw.json"
    approvals = path.parent / "exec-approvals.json"
    approvals.write_text(json.dumps({**LEGACY_OPENCLAW_YOLO_APPROVALS, **extra}))
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = yolo)
    assert not approvals.exists()
    assert "legacy exec approvals" not in capsys.readouterr().err


@pytest.mark.parametrize("yolo", [True, False])
def test_write_openclaw_config_points_user_legacy_approvals_at_openclaw_doctor(
    tmp_path, capsys, yolo
):
    path = tmp_path / "openclaw.json"
    approvals = path.parent / "exec-approvals.json"
    legacy = {**LEGACY_OPENCLAW_YOLO_APPROVALS, "agents": {"main": {"allowlist": ["git status"]}}}
    approvals.write_text(json.dumps(legacy))
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = yolo)
    assert json.loads(approvals.read_text()) == {
        "version": 1,
        "agents": {"main": {"allowlist": ["git status"]}},
    }
    err = capsys.readouterr().err
    assert "legacy exec approvals file" in err
    assert "openclaw doctor --fix" in err


def test_no_launch_rerun_clears_stale_opencode_yolo_permissions(fake_studio, tmp_path):
    yolo = CliRunner().invoke(start.start_app, ["opencode", "--yolo", "--no-launch"])
    assert yolo.exit_code == 0, yolo.output
    config_path = tmp_path / "agents" / "opencode" / "opencode.json"
    assert "permission" in json.loads(config_path.read_text())
    plain = CliRunner().invoke(start.start_app, ["opencode", "--no-launch"])
    assert plain.exit_code == 0, plain.output
    config = json.loads(config_path.read_text())
    assert config["permission"] == OPENCODE_ASKS
    assert start._OPENCODE_PROVIDER in config["provider"]


def test_no_launch_rerun_clears_stale_openclaw_yolo_state(fake_studio, tmp_path):
    yolo = CliRunner().invoke(start.start_app, ["openclaw", "--yolo", "--no-launch"])
    assert yolo.exit_code == 0, yolo.output
    state = tmp_path / "agents" / "openclaw"
    (state / "exec-approvals.json").write_text(json.dumps(LEGACY_OPENCLAW_YOLO_APPROVALS))
    plain = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    assert plain.exit_code == 0, plain.output
    config = json.loads((state / "openclaw.json").read_text())
    assert "tools" not in config
    assert (state / "unsloth-exec-approval.mjs").exists()
    assert not (state / "exec-approvals.json").exists()
    assert "unsloth" in config["models"]["providers"]


def test_write_openclaw_config_yolo_then_plain_unit(tmp_path):
    path = tmp_path / "openclaw.json"
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = True)
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    config = json.loads(path.read_text())
    assert "tools" not in config
    assert config["plugins"]["entries"]["unsloth-exec-approval"] == {"enabled": True}
    assert not (path.parent / "exec-approvals.json").exists()


def test_write_opencode_config_yolo_then_plain_unit(tmp_path):
    path = tmp_path / "opencode.json"
    start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = True)
    start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    config = json.loads(path.read_text())
    assert config["permission"] == OPENCODE_ASKS


def test_openclaw_non_yolo_keeps_runtime_approvals(tmp_path):
    path = tmp_path / "openclaw.json"
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = True)
    approvals = path.parent / "exec-approvals.json"
    state = {**LEGACY_OPENCLAW_YOLO_APPROVALS, "agents": {"main": {"allowlist": ["git status"]}}}
    approvals.write_text(json.dumps(state))
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    remaining = json.loads(approvals.read_text())
    assert "defaults" not in remaining
    assert remaining["agents"] == {"main": {"allowlist": ["git status"]}}


def test_openclaw_non_yolo_keeps_mixed_approval_defaults(tmp_path):
    path = tmp_path / "openclaw.json"
    approvals = path.parent / "exec-approvals.json"
    mixed = {
        "version": 1,
        "defaults": {"security": "allowlist", "ask": "on-miss", "askFallback": "full"},
    }
    approvals.write_text(json.dumps(mixed))
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    assert json.loads(approvals.read_text()) == mixed


def test_openclaw_non_yolo_leaves_partial_policy_untouched(tmp_path):
    path = tmp_path / "openclaw.json"
    path.write_text(json.dumps({"tools": {"exec": {"timeout": 30, "ask": "off"}}}))
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    config = json.loads(path.read_text())
    assert config["tools"]["exec"] == {"timeout": 30, "ask": "off"}


def test_openclaw_non_yolo_leaves_no_permissive_values(tmp_path):
    path = tmp_path / "openclaw.json"
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = True)
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    exec_policy = json.loads(path.read_text()).get("tools", {}).get("exec", {})
    assert exec_policy.get("security") != "full"
    assert exec_policy.get("ask") != "off"
    assert not (path.parent / "exec-approvals.json").exists()


def test_openclaw_non_yolo_preserves_stricter_exec_policy(tmp_path):
    path = tmp_path / "openclaw.json"
    path.write_text(json.dumps({"tools": {"exec": {"security": "deny", "ask": "on"}}}))
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    config = json.loads(path.read_text())
    assert config["tools"]["exec"] == {"security": "deny", "ask": "on"}


def test_openclaw_non_yolo_preserves_stricter_approval_defaults(tmp_path):
    path = tmp_path / "openclaw.json"
    approvals = path.parent / "exec-approvals.json"
    approvals.write_text(
        json.dumps({"version": 1, "defaults": {"security": "allowlist", "ask": "on"}})
    )
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    state = json.loads(approvals.read_text())
    assert state["defaults"] == {"security": "allowlist", "ask": "on"}


def test_openclaw_non_yolo_leaves_unparseable_approvals(tmp_path):
    path = tmp_path / "openclaw.json"
    approvals = path.parent / "exec-approvals.json"
    approvals.write_text("{not json")
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    assert approvals.read_text() == "{not json"


def test_opencode_non_yolo_flips_only_explicit_allow(tmp_path):
    path = tmp_path / "opencode.json"
    path.write_text(json.dumps({"permission": {"edit": "allow", "bash": "deny", "read": "ask"}}))
    session = start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    config = json.loads(path.read_text())
    assert config["permission"] == {
        "edit*": "ask",
        "bash": "deny",
        "read": "ask",
        "webfetch*": "ask",
    }
    assert session == {}


def test_opencode_subagent_non_yolo_clears_yolo_task_permission(tmp_path):
    path = tmp_path / "opencode.json"
    start.write_opencode_config(
        BASE,
        "sk-unsloth-abc",
        MODEL,
        path,
        yolo = True,
        as_subagent = True,
    )
    start.write_opencode_config(
        BASE,
        "sk-unsloth-abc",
        MODEL,
        path,
        as_subagent = True,
    )

    assert json.loads(path.read_text())["permission"] == OPENCODE_ASKS


def test_opencode_non_yolo_leaves_string_permission(tmp_path):
    path = tmp_path / "opencode.json"
    path.write_text(json.dumps({"permission": "deny"}))
    session = start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    assert json.loads(path.read_text())["permission"] == "deny"
    assert session == {}


def test_opencode_non_yolo_leaves_catch_all_and_flips_explicit_allow(tmp_path):
    path = tmp_path / "opencode.json"
    path.write_text(json.dumps({"permission": {"*": "allow", "bash": "allow"}}))
    session = start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    assert json.loads(path.read_text())["permission"] == {"*": "allow", "bash*": "ask"}
    assert session == {}


def test_opencode_non_yolo_leaves_granular_object(tmp_path):
    path = tmp_path / "opencode.json"
    obj = {"read *": "deny", "git *": "ask"}
    path.write_text(json.dumps({"permission": {"bash": dict(obj)}}))
    session = start.write_opencode_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    assert json.loads(path.read_text())["permission"]["bash"] == obj
    assert session == {}


def test_openclaw_non_yolo_leaves_mode_policy(tmp_path):
    path = tmp_path / "openclaw.json"
    path.write_text(json.dumps({"tools": {"exec": {"mode": "deny"}}}))
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    config = json.loads(path.read_text())
    assert config["tools"]["exec"] == {"mode": "deny"}


def test_openclaw_non_yolo_preserves_sandbox_host(tmp_path):
    path = tmp_path / "openclaw.json"
    path.write_text(json.dumps({"tools": {"exec": {"host": "sandbox"}}}))
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    config = json.loads(path.read_text())
    assert config["tools"]["exec"] == {"host": "sandbox"}


def test_openclaw_non_yolo_preserves_node_host(tmp_path):
    path = tmp_path / "openclaw.json"
    path.write_text(json.dumps({"tools": {"exec": {"host": "node"}}}))
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    config = json.loads(path.read_text())
    assert config["tools"]["exec"] == {"host": "node"}


def test_openclaw_non_yolo_preserves_auto_host_permissive(tmp_path):
    for exec_policy in (
        {"host": "auto", "security": "full", "ask": "off"},
        {"security": "full", "ask": "off"},
    ):
        path = tmp_path / "openclaw.json"
        path.write_text(json.dumps({"tools": {"exec": dict(exec_policy)}}))
        start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
        config = json.loads(path.read_text())
        assert config["tools"]["exec"] == exec_policy


def test_openclaw_non_yolo_resets_only_gateway_yolo_fingerprint(tmp_path):
    path = tmp_path / "openclaw.json"
    path.write_text(
        json.dumps(
            {
                "tools": {
                    "exec": {"host": "gateway", "security": "full", "ask": "off", "timeout": 30}
                }
            }
        )
    )
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    config = json.loads(path.read_text())
    assert config["tools"]["exec"] == {"timeout": 30}


def test_openclaw_non_yolo_preserves_full_mode(tmp_path):
    path = tmp_path / "openclaw.json"
    path.write_text(json.dumps({"tools": {"exec": {"mode": "full"}}}))
    start.write_openclaw_config(BASE, "sk-unsloth-abc", MODEL, path, yolo = False)
    config = json.loads(path.read_text())
    assert config["tools"]["exec"] == {"mode": "full"}


def test_yolo_command_flags_unmapped_agent_is_empty():
    assert start._yolo_command_flags("opencode", True) == []
    assert start._yolo_command_flags("openclaw", True) == []
    assert start._yolo_command_flags("claude", True) == ["--dangerously-skip-permissions"]
    assert start._yolo_command_flags("claude", False) == []


def test_yolo_config_fallbacks_add_no_legacy_command_flag(fake_studio):
    for agent in ("opencode", "openclaw"):
        result = CliRunner().invoke(start.start_app, [agent, "--yolo", "--no-launch"])
        assert result.exit_code == 0, result.output
        command = _launch_command(result.output)
        assert command and command[0] == agent, result.output
        assert not any("--yolo" in arg or "--dangerous" in arg for arg in command)


def test_pi_launch_clears_screen_first(fake_studio, monkeypatch):
    calls = []
    monkeypatch.setattr(start.click, "clear", lambda: calls.append("clear"))
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/pi")

    def run(command, env):
        calls.append("exec")
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(start.subprocess, "run", run)
    result = CliRunner().invoke(start.start_app, ["pi"])
    assert result.exit_code == 0, result.output
    assert calls == ["clear", "exec"]


def test_pi_no_launch_does_not_clear(fake_studio, monkeypatch):
    calls = []
    monkeypatch.setattr(start.click, "clear", lambda: calls.append("clear"))
    result = CliRunner().invoke(start.start_app, ["pi", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert calls == []


def test_claude_launch_does_not_clear(fake_studio, monkeypatch):
    calls = []
    monkeypatch.setattr(start.click, "clear", lambda: calls.append("clear"))
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start, "_claude_flags", lambda *a, **k: [])
    monkeypatch.setattr(start.subprocess, "run", lambda command, env: SimpleNamespace(returncode = 0))
    result = CliRunner().invoke(start.start_app, ["claude"])
    assert result.exit_code == 0, result.output
    assert calls == []


@pytest.mark.skipif(
    os.name == "nt",
    reason = "WSL-from-Linux scenario: a Windows pi shim under /mnt called from WSL "
    "(os.name is 'posix' under WSL), so this can't run on a native Windows runner.",
)
def test_connect_pi_wsl_windows_shim_keeps_userprofile(fake_studio, monkeypatch):
    captured = {}
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setattr(start.shutil, "which", lambda _: "/mnt/c/Users/x/AppData/Roaming/npm/pi")

    def run(command, env):
        captured["env"] = env
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(start.subprocess, "run", run)
    result = CliRunner().invoke(start.start_app, ["pi"])
    assert result.exit_code == 0, result.output
    assert captured["env"].get("HOME") == os.environ.get("HOME")
    assert captured["env"].get("USERPROFILE") == os.environ.get("USERPROFILE")
    wslenv = captured["env"]["WSLENV"].split(":")
    assert "PI_CODING_AGENT_DIR/p" in wslenv
    assert "USERPROFILE/p" not in wslenv


def test_agent_api_key_auto_started_rejected_env_key_falls_back(fake_studio, tmp_path, monkeypatch):
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.endswith("/api/inference/loaded-models") and token == "sk-unsloth-other-server":
            raise urllib.error.HTTPError(url, 401, "Unauthorized", None, None)
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    key = start._agent_api_key(BASE, "sk-unsloth-other-server", auto_started = True)
    assert key == "sk-unsloth-feedfacefeedface"
    cached = json.loads((tmp_path / "agent_api_key.json").read_text())
    assert "sk-unsloth-other-server" not in json.dumps(cached["servers"].get(BASE, {}))


def test_agent_api_key_auto_started_accepted_key_is_honored(fake_studio, tmp_path):
    key = start._agent_api_key(BASE, "sk-unsloth-deadbeefdeadbeef", auto_started = True)
    assert key == "sk-unsloth-deadbeefdeadbeef"
    cached = json.loads((tmp_path / "agent_api_key.json").read_text())
    assert cached["servers"][BASE]["saved"] == ["sk-unsloth-deadbeefdeadbeef"]


def test_session_config_no_launch_preserves_existing_state(fake_studio, tmp_path):
    with start._session_config("codex", launch = False) as home:
        marker = home / "sessions" / "live.sqlite"
        marker.parent.mkdir(parents = True)
        marker.write_text("state")
    with start._session_config("codex", launch = False) as home2:
        assert home2 == home
        assert (home2 / "sessions" / "live.sqlite").read_text() == "state"


def test_session_config_persist_uses_stable_dir_and_survives(monkeypatch, tmp_path):
    monkeypatch.setattr(start, "_agents_config_root", lambda: tmp_path / "agents")
    with start._session_config("codex", launch = True, persist = True) as home:
        assert home == tmp_path / "agents" / "codex"
        (home / "marker").write_text("kept")
    assert home.exists()
    assert (home / "marker").read_text() == "kept"


def test_session_config_default_launch_is_ephemeral(monkeypatch, tmp_path):
    agents_root = tmp_path / "agents"
    monkeypatch.setattr(start, "_agents_config_root", lambda: agents_root)
    with start._session_config("codex", launch = True) as home:
        assert home.exists()
        parent = start._ephemeral_session_parent("codex")
        assert home.name.startswith(start._ephemeral_session_prefix("codex", parent))
        if parent is None:
            assert home.parent == agents_root / ".tmp"
    assert not home.exists()


def test_session_config_codex_uses_short_ephemeral_parent(monkeypatch, tmp_path):
    short_parent = tmp_path / "u"
    short_parent.mkdir()
    monkeypatch.setattr(
        start,
        "_ephemeral_session_parent",
        lambda agent: short_parent if agent == "codex" else None,
    )

    with start._session_config("codex", launch = True) as home:
        assert home.parent == short_parent
        assert home.name.startswith("u-codex-")
        assert home.exists()
    assert not home.exists()


def test_locked_file_windows_blocking_retries_until_acquired(monkeypatch, tmp_path):
    attempts = []
    sleeps = []

    def locking(_fd, mode, _length):
        if mode == 1:
            attempts.append(mode)
            if len(attempts) < 3:
                raise PermissionError(start.errno.EACCES, "busy")

    fake_msvcrt = SimpleNamespace(LK_NBLCK = 1, LK_UNLCK = 2, locking = locking)
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    _simulate_windows(monkeypatch)
    monkeypatch.setattr(start.time, "sleep", sleeps.append)

    with start._locked_file(tmp_path / "lock") as acquired:
        assert acquired
    assert len(attempts) == 3
    assert sleeps == [0.05, 0.05]


def test_session_config_reclaims_old_short_homes_but_keeps_recent_and_live(monkeypatch, tmp_path):
    short_parent = tmp_path / "u"
    short_parent.mkdir()
    stale = short_parent / "u-codex-abandoned"
    stale.mkdir()
    (stale / ".active.lock").write_bytes(b"\0")
    (stale / "plugin-checkout").write_text("left behind")
    old = time.time() - start._CODEX_EPHEMERAL_STALE_SECONDS - 1
    os.utime(stale / ".active.lock", (old, old))
    recent = short_parent / "u-codex-surviving-child"
    recent.mkdir()
    (recent / ".active.lock").write_bytes(b"\0")
    monkeypatch.setattr(
        start,
        "_ephemeral_session_parent",
        lambda agent: short_parent if agent == "codex" else None,
    )

    with start._session_config("codex", launch = True) as first:
        assert not stale.exists()
        assert recent.exists()
        with start._session_config("codex", launch = True) as second:
            assert first.exists()
            assert second.exists()
            assert first != second
        assert first.exists()
        assert not second.exists()
    assert not first.exists()


@pytest.mark.parametrize("agent", ["codex", "codex-subagent"])
def test_windows_codex_homes_use_the_short_parent(monkeypatch, tmp_path, agent):
    monkeypatch.setattr(start.os, "name", "nt")
    monkeypatch.setattr(start.Path, "home", staticmethod(lambda: tmp_path))

    assert start._ephemeral_session_parent(agent) == tmp_path / ".unsloth" / ".tmp"
    parent = start._ephemeral_session_parent(agent)
    assert start._ephemeral_session_prefix(agent, parent) == "u-codex-"


def test_non_codex_agents_keep_the_studio_private_root(monkeypatch, tmp_path):
    monkeypatch.setattr(start.os, "name", "nt")
    monkeypatch.setattr(start.Path, "home", staticmethod(lambda: tmp_path))

    assert start._ephemeral_session_parent("claude") is None
    assert start._ephemeral_session_prefix("claude", None) == "unsloth-claude-"


@pytest.mark.skipif(
    os.name == "nt", reason = "a 0o500 mode does not make a directory unwritable on Windows"
)
def test_session_config_falls_back_when_existing_temp_root_is_unwritable(monkeypatch, tmp_path):
    # mkdir(exist_ok = True) succeeds on an existing unwritable root, so the lock fails first.
    agents = tmp_path / "agents"
    temp_root = agents / ".tmp"
    temp_root.mkdir(parents = True)
    os.chmod(temp_root, 0o500)
    monkeypatch.setattr(start, "_agents_config_root", lambda: agents)

    try:
        with start._session_config("claude", launch = True) as home:
            assert home.exists()
            assert temp_root not in home.parents
    finally:
        os.chmod(temp_root, 0o700)
    assert not home.exists()


def test_augment_path_keeps_managed_node_without_a_home(monkeypatch, tmp_path):
    managed_bin = tmp_path / "node" / "bin"
    managed_bin.mkdir(parents = True)
    monkeypatch.setattr(
        start,
        "_managed_node_tools",
        lambda: (managed_bin / "node", managed_bin / "npm", True),
    )
    monkeypatch.setattr(
        start.Path,
        "home",
        staticmethod(lambda: (_ for _ in ()).throw(RuntimeError("no home directory"))),
    )
    monkeypatch.setenv("PATH", "/usr/bin")

    start._augment_path_with_install_dirs()

    assert os.environ["PATH"].split(os.pathsep)[0] == str(managed_bin)


def test_augment_path_leaves_path_alone_when_nothing_to_add(monkeypatch):
    monkeypatch.setattr(start, "_managed_node_tools", lambda: None)
    monkeypatch.setattr(
        start.Path,
        "home",
        staticmethod(lambda: (_ for _ in ()).throw(RuntimeError("no home directory"))),
    )
    monkeypatch.setenv("PATH", "/usr/bin")

    start._augment_path_with_install_dirs()

    assert os.environ["PATH"] == "/usr/bin"


def test_probe_env_carries_install_dirs_and_restores_path(monkeypatch, tmp_path):
    managed_bin = tmp_path / "node" / "bin"
    managed_bin.mkdir(parents = True)
    monkeypatch.setattr(
        start,
        "_managed_node_tools",
        lambda: (managed_bin / "node", managed_bin / "npm", True),
    )
    before = os.environ.get("PATH")

    env = start._probe_env(OPENCODE_CONFIG = "/tmp/cfg.json")

    assert str(managed_bin) in env["PATH"]
    assert env["OPENCODE_CONFIG"] == "/tmp/cfg.json"
    assert os.environ.get("PATH") == before


@pytest.mark.skipif(
    os.name == "nt", reason = "a 0o500 mode does not make a directory unwritable on Windows"
)
def test_session_config_falls_back_when_studio_auth_root_is_unwritable(monkeypatch, tmp_path):
    readonly = tmp_path / "readonly"
    readonly.mkdir(mode = 0o500)
    monkeypatch.setattr(start, "_agents_config_root", lambda: readonly / "agents")

    with start._session_config("claude", launch = True) as home:
        assert home.exists()
        assert readonly not in home.parents
    assert not home.exists()


def test_session_config_reclaims_abandoned_homes_for_non_codex_agents(monkeypatch, tmp_path):
    agents_root = tmp_path / "agents"
    temp_root = agents_root / ".tmp"
    temp_root.mkdir(parents = True)
    monkeypatch.setattr(start, "_agents_config_root", lambda: agents_root)
    abandoned = temp_root / "unsloth-claude-abandoned"
    abandoned.mkdir()
    (abandoned / ".active.lock").write_bytes(b"\0")
    (abandoned / "state.json").write_text("left behind")
    old = time.time() - start._CODEX_EPHEMERAL_STALE_SECONDS - 1
    os.utime(abandoned / ".active.lock", (old, old))
    recent = temp_root / "unsloth-claude-still-running"
    recent.mkdir()
    (recent / ".active.lock").write_bytes(b"\0")

    with start._session_config("claude", launch = True) as home:
        assert not abandoned.exists()
        assert recent.exists()
        assert home.parent == temp_root
    assert not home.exists()


def test_session_config_serializes_normal_short_home_deletion(monkeypatch, tmp_path):
    short_parent = tmp_path / "u"
    short_parent.mkdir()
    monkeypatch.setattr(start, "_ephemeral_session_parent", lambda _agent: short_parent)
    original_rmtree = start.shutil.rmtree

    def checked_rmtree(path, *args, **kwargs):
        if path.parent == short_parent and path.name.startswith("u-codex-"):
            with start._locked_file(short_parent / ".cleanup.lock", blocking = False) as unlocked:
                assert not unlocked
        return original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(start.shutil, "rmtree", checked_rmtree)
    with start._session_config("codex", launch = True) as home:
        assert home.exists()
    assert not home.exists()


_RESUME_ENV_VAR = {
    "codex": "CODEX_HOME",
    "openclaw": "OPENCLAW_STATE_DIR",
    "hermes": "HERMES_HOME",
    "pi": "PI_CODING_AGENT_DIR",
    "dsh": "DSH_HOME",
}


def _agent_home(agent, env) -> Path:
    path = Path(env[_RESUME_ENV_VAR[agent]])
    return path.parent.parent if agent == "pi" else path


def _capture_launch(monkeypatch, argv):
    captured = {}
    monkeypatch.setattr(start, "_managed_node_tools", lambda: None)

    def run(
        command,
        env = None,
        **kwargs,
    ):
        captured["command"] = command
        captured["env"] = env
        captured["cwd"] = os.getcwd()
        return SimpleNamespace(returncode = 0)

    monkeypatch.setattr(start.subprocess, "run", run)
    result = CliRunner().invoke(start.start_app, argv)
    assert result.exit_code == 0, result.output
    return captured


@pytest.mark.parametrize("agent", sorted(_RESUME_ENV_VAR))
def test_resume_persists_agent_home_to_stable_dir(agent, fake_studio, tmp_path, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: f"/usr/local/bin/{agent}")
    if agent == "dsh":
        monkeypatch.setattr(start, "is_deepseek_harness_executable", lambda _: True)
    captured = _capture_launch(monkeypatch, [agent, "--persist"])
    stable = tmp_path / "agents" / agent
    assert _agent_home(agent, captured["env"]) == stable
    assert stable.exists()


@pytest.mark.parametrize("agent", sorted(_RESUME_ENV_VAR))
def test_default_launch_home_is_ephemeral(agent, fake_studio, tmp_path, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: f"/usr/local/bin/{agent}")
    if agent == "dsh":
        monkeypatch.setattr(start, "is_deepseek_harness_executable", lambda _: True)
    captured = _capture_launch(monkeypatch, [agent])
    home = str(_agent_home(agent, captured["env"]))
    parent = start._ephemeral_session_parent(agent)
    assert start._ephemeral_session_prefix(agent, parent) in home
    if parent is None:
        assert Path(home).parent == tmp_path / "agents" / ".tmp"


def test_resume_opencode_config_in_stable_dir(fake_studio, tmp_path, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/opencode")
    captured = _capture_launch(monkeypatch, ["opencode", "--persist"])
    stable = tmp_path / "agents" / "opencode"
    assert captured["env"]["OPENCODE_CONFIG"] == str(stable / "opencode.json")
    assert stable.exists()


def test_persist_bare_codex_launch_has_no_resume_token(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")
    captured = _capture_launch(monkeypatch, ["codex", "--persist"])
    assert "resume" not in captured["command"]
    assert captured["command"][1:] == ["--oss", "--profile", start._CODEX_PROFILE]


def test_persist_bare_opencode_launch_has_no_resume_token(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/opencode")
    captured = _capture_launch(monkeypatch, ["opencode", "--persist"])
    assert "--continue" not in captured["command"]
    assert captured["command"][1:] == []


def test_persist_bare_claude_launch_has_no_resume_token(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start, "_claude_flags", lambda *a, **k: [])
    captured = _capture_launch(monkeypatch, ["claude", "--persist"])
    assert "--continue" not in captured["command"]
    assert captured["command"][1:] == ["--model", MODEL["id"]]


def test_resume_with_passthrough_does_not_auto_append(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")
    captured = _capture_launch(monkeypatch, ["codex", "--persist", "exec", "hello"])
    assert "resume" not in captured["command"]
    assert captured["command"][-2:] == ["exec", "hello"]


def test_default_launch_has_no_resume_token(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")
    captured = _capture_launch(monkeypatch, ["codex"])
    assert "resume" not in captured["command"]


def test_resume_persist_only_agents_have_no_resume_token(fake_studio, monkeypatch):
    for agent in ("openclaw", "hermes", "dsh"):
        monkeypatch.setattr(start.shutil, "which", lambda _, a = agent: f"/usr/local/bin/{a}")
        if agent == "dsh":
            monkeypatch.setattr(start, "is_deepseek_harness_executable", lambda _: True)
        captured = _capture_launch(monkeypatch, [agent, "--persist"])
        assert "resume" not in captured["command"]
        assert "--continue" not in captured["command"]


def test_bare_continue_reopens_the_last_agent_and_model(fake_studio, tmp_path, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")
    first = _capture_launch(monkeypatch, ["codex", "--persist"])
    resumed = _capture_launch(monkeypatch, ["--continue"])
    assert resumed["command"] == [*first["command"], "resume", "--last"]
    assert resumed["env"]["CODEX_HOME"] == str(tmp_path / "agents" / "codex")


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_bare_continue_uses_the_original_workspace(agent, fake_studio, tmp_path, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: f"/usr/local/bin/{agent}")
    monkeypatch.setattr(start, "_claude_flags", lambda *a, **k: [])
    original = tmp_path / "original"
    caller = tmp_path / "caller"
    original.mkdir()
    caller.mkdir()
    monkeypatch.chdir(original)
    first = _capture_launch(monkeypatch, [agent, "--persist"])
    monkeypatch.chdir(caller)
    resumed = _capture_launch(monkeypatch, ["--continue"])

    assert Path(first["cwd"]).resolve() == original.resolve()
    assert Path(resumed["cwd"]).resolve() == original.resolve()
    assert Path.cwd() == caller.resolve()


def test_bare_continue_keeps_the_caller_directory_for_legacy_records(
    fake_studio, tmp_path, monkeypatch
):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")
    _capture_launch(monkeypatch, ["codex", "--persist"])
    saved = start._last_start_path()
    record = json.loads(saved.read_text())
    record.pop("cwd", None)
    start._write_private_json(saved, record)
    monkeypatch.chdir(tmp_path)

    resumed = _capture_launch(monkeypatch, ["--continue"])
    assert Path(resumed["cwd"]).resolve() == tmp_path.resolve()


def test_bare_continue_reports_a_removed_workspace(fake_studio, tmp_path, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")
    original = tmp_path / "original"
    original.mkdir()
    monkeypatch.chdir(original)
    _capture_launch(monkeypatch, ["codex", "--persist"])
    monkeypatch.chdir(tmp_path)
    original.rmdir()

    result = CliRunner().invoke(start.start_app, ["--continue"])
    assert result.exit_code != 0
    assert "Could not reopen the last agent workspace" in result.output


def test_short_continue_reopens_claude_with_its_own_continue(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start, "_claude_flags", lambda *a, **k: [])
    _capture_launch(monkeypatch, ["claude"])
    resumed = _capture_launch(monkeypatch, ["-c"])
    assert resumed["command"][1:] == ["--model", MODEL["id"], "--continue"]


def test_continue_replays_typed_options_but_not_yolo(fake_studio, tmp_path, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    _capture_launch(
        monkeypatch, ["claude", "--temperature", "0.3", "--no-serve", "--yolo", "--print", "hi"]
    )
    last = json.loads((tmp_path / "last_start.json").read_text())
    assert last["args"] == ["--temperature", "0.3", "--no-serve"]
    replayed = []
    monkeypatch.setattr(
        start, "_typed_options", lambda ctx: replayed.append(dict(ctx.params)) or []
    )
    _capture_launch(monkeypatch, ["--continue"])
    assert replayed[0]["temperature"] == 0.3
    assert replayed[0]["serve"] is False
    assert replayed[0]["yolo"] is False


def _reload(
    monkeypatch,
    status,
    load,
    named = True,
    model = "unsloth/Qwen3-0.6B",
):
    status = {"active_model": model, "model_identifier": model, **status}
    payloads = []
    monkeypatch.setattr(start, "_loaded_models", lambda *a: [{"id": model, "loaded": True}])
    monkeypatch.setattr(start, "_inference_status", lambda *a, **k: status)
    monkeypatch.setattr(start, "_model_status", lambda *a, **k: status)
    monkeypatch.setattr(
        start,
        "_load_model_with_progress",
        lambda base, key, model, load, payload: payloads.append(payload)
        or {"status": "already_loaded", "model": model},
    )
    start._resolve_model(BASE, "key", model if named else None, load)
    return payloads


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize(
    "status, load, forced",
    [
        ({"is_gguf": False, "engine": "auto", "requested_gpu_ids": [0]}, dict(gpus = "1"), True),
        ({"is_gguf": False, "engine": "auto", "requested_gpu_ids": [1]}, dict(gpus = "1"), False),
        ({"is_gguf": False, "requested_gpu_ids": None, "gpu_ids": [1]}, dict(gpus = "1"), False),
        ({"is_gguf": False, **_VLLM_FP8}, dict(engine = "vllm", engine_precision = "fp8"), False),
        (
            {"is_gguf": True, "spec_drafter_kind": "mtp", "spec_fallback_reason": "no_sidecar"},
            dict(spec_draft_n_max = 8),
            False,
        ),
        (
            {"is_gguf": False, "engine": "vllm", "requested_gpu_ids": [0]},
            dict(supplied = frozenset({"gpus"})),
            False,
        ),
        ({"is_gguf": True, "gguf_variant": "UD-IQ1_S"}, dict(engram = "IQ4_NL"), False),
    ],
)
def test_reload_is_forced_only_where_the_server_dedupe_misses(
    monkeypatch, status, load, forced, named
):
    payloads = _reload(monkeypatch, status, start.LoadOptions(**load), named)
    assert len(payloads) == 1 and payloads[0].get("force_reload", False) is forced


def test_named_vllm_resident_keeps_its_engine_when_only_the_gpus_are_named(monkeypatch, capsys):
    status = {
        "is_gguf": False,
        **_VLLM_FP8,
        "engine_kv_cache_dtype": "fp8",
        "requested_gpu_ids": [1],
    }
    assert _reload(monkeypatch, status, start.LoadOptions(gpus = "1")) == [
        {
            "model_path": "unsloth/Qwen3-0.6B",
            "gpu_ids": [1],
            **_VLLM_FP8,
            "engine_kv_cache_dtype": "fp8",
        }
    ]
    assert "Applying new load settings" not in capsys.readouterr().out


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize(
    "requested, default, kept",
    [
        (2, 4, True),
        (4, 4, False),
        (2, None, False),
    ],
)
def test_reload_keeps_only_a_chosen_slot_count(monkeypatch, requested, default, kept, named):
    status = {
        "is_gguf": True,
        "gguf_variant": "Q4_K_M",
        "gpu_memory_mode": "auto",
        "requested_gpu_ids": [1],
        "requested_parallel_slots": requested,
        "tensor_split": [0.6, 0.4],
    }
    monkeypatch.setattr(start, "_server_default_slots", lambda base, key: default)
    payload = _reload(monkeypatch, status, start.LoadOptions(gpus = "1"), named)[0]
    assert payload.get("n_parallel") == (requested if kept else None)
    assert "tensor_split" not in payload and "force_reload" not in payload


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("default, sent", [(4, None), (8, 4), (None, 4)])
def test_typed_slot_count_equal_to_the_default_stays_defaulted(monkeypatch, default, sent, named):
    status = {"is_gguf": True, "gguf_variant": "Q4_K_M", "requested_parallel_slots": 4}
    monkeypatch.setattr(start, "_server_default_slots", lambda base, key: default)
    load = start.LoadOptions(parallel = 4, supplied = frozenset({"parallel"}))
    assert _reload(monkeypatch, status, load, named)[0].get("n_parallel") == sent


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize(
    "gpus, kept", [("0,1", True), ("1,0", False), ("0,1,2", False), ("", False)]
)
def test_manual_split_is_carried_only_to_the_same_gpu_order(monkeypatch, gpus, kept, named):
    status = {
        "is_gguf": True,
        "gguf_variant": "Q4_K_M",
        "gpu_memory_mode": "manual",
        "requested_gpu_ids": [0, 1],
        "tensor_split": [0.8, 0.2],
    }
    load = start.LoadOptions(gpus = gpus, supplied = frozenset({"gpus"}))
    payload = _reload(monkeypatch, status, load, named)[0]
    assert payload.get("tensor_split") == ([0.8, 0.2] if kept else None)


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("default", [2, None])
def test_mlx_resident_keeps_its_slot_count(monkeypatch, default, named):
    status = {"is_gguf": False, "is_mlx": True, "requested_parallel_slots": 2}
    monkeypatch.setattr(start, "_server_default_slots", lambda base, key: default)
    load = start.LoadOptions(max_seq_length = 8192)
    assert _reload(monkeypatch, status, load, named)[0]["n_parallel"] == 2


@pytest.mark.parametrize("named", [True, False])
def test_blank_engram_replaces_the_resident_table(monkeypatch, named):
    status = {"is_gguf": True, "gguf_variant": "Q4_K_M", "engram_precision": "Q8_0"}
    load = start.LoadOptions(gguf_variant = "Q4_K_M", engram = "")
    assert _reload(monkeypatch, status, load, named)[0]["engram_precision"] == ""


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("engine, carried", [("auto", None), ("vllm", False)])
def test_engine_switch_drops_the_engines_forced_load_in_4bit(monkeypatch, engine, carried, named):
    status = {"is_gguf": False, "engine": "vllm", "engine_precision": "int4", "load_in_4bit": False}
    load = start.LoadOptions(engine = engine)
    assert _reload(monkeypatch, status, load, named)[0].get("load_in_4bit") == carried


def test_server_default_slots_reads_the_flag_catalog(monkeypatch):
    seen = []
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda method, url, key, *a, **k: seen.append((method, url))
        or {"default_parallel_slots": 4},
    )
    assert start._server_default_slots(BASE, "key") == 4
    assert seen == [("GET", f"{BASE}/api/inference/llama-flags?managed_only=true")]
    monkeypatch.setattr(start, "_http_json", lambda *a, **k: {})
    assert start._server_default_slots(BASE, "key") is None
    clamped = {"default_parallel_slots": 1, "parallel_slots_clamped": True}
    monkeypatch.setattr(start, "_http_json", lambda *a, **k: clamped)
    assert start._server_default_slots(BASE, "key") is None


def test_inferred_speculative_mode_beats_carried_spec_flags(monkeypatch):
    extras = ["--spec-type", "ngram-simple", "-fa", "on"]
    status = {"is_gguf": True, "speculative_type": "auto", "requested_llama_extra_args": extras}
    payload = _reload(monkeypatch, status, start.LoadOptions(speculative_type = "off"), False)[0]
    assert payload["speculative_type"] == "off" and payload["llama_extra_args"] == ["-fa", "on"]
    payload = _reload(monkeypatch, status, start.LoadOptions(parallel = 2), False)[0]
    assert payload["llama_extra_args"] == extras


_VLLM_LAUNCH = {
    "engine": "vllm",
    "engine_precision": "fp8",
    "engine_parallelism": "pipeline",
    "engine_mtp": "auto",
    "engine_seed": None,
    "engram_precision": "Q8_0",
}
_VLLM_ON = {"engine": "vllm", "engine_precision": "auto"}


@pytest.mark.parametrize(
    "status, payload, carried",
    [
        (
            _VLLM_LAUNCH,
            {},
            {k: v for k, v in _VLLM_LAUNCH.items() if v is not None},
        ),
        (
            _VLLM_LAUNCH,
            {**_VLLM_ON, "engine_parallelism": "tensor"},
            {"engram_precision": "Q8_0", "engine_mtp": "auto"},
        ),
        (_VLLM_LAUNCH, {"engine": "auto"}, {"engram_precision": "Q8_0"}),
        ({"engine": "auto", "engine_precision": "auto"}, {}, {}),
        (
            {"engine": "vllm", "requested_gpu_ids": [0]},
            {**_VLLM_ON, "engine_parallelism": "pipeline"},
            {},
        ),
        (
            {"engine": "vllm", "requested_gpu_ids": [0]},
            {**_VLLM_ON, "engine_parallelism": "data"},
            {},
        ),
        (
            {"engine": "vllm", "requested_gpu_ids": [0, 1]},
            {**_VLLM_ON, "engine_parallelism": "pipeline"},
            {"gpu_ids": [0, 1]},
        ),
        (
            {"engine": "vllm", "requested_gpu_ids": [0]},
            {**_VLLM_ON, "engine_parallelism": "tensor"},
            {"gpu_ids": [0]},
        ),
        (
            {"engine": "vllm", "engine_parallelism": "pipeline", "requested_gpu_ids": [1]},
            {"max_seq_length": 8192},
            {"gpu_ids": [1], "engine": "vllm", "engine_parallelism": "pipeline"},
        ),
        (
            {"engine": "vllm", "engine_parallelism": "pipeline", "requested_gpu_ids": [1]},
            {**_VLLM_ON, "engine_parallelism": "pipeline"},
            {"gpu_ids": [1]},
        ),
    ],
)
def test_resident_runtime_payload_carries_engine_engram_and_gpus(status, payload, carried):
    assert start._resident_runtime_payload(status, payload) == carried


@pytest.mark.parametrize(
    "options, replayed, gpu_ids",
    [
        ("--gpus 1 --parallel 2 --speculative-type ngram", None, [1]),
        (["--gpus", ""], ["--gpus", ""], None),
    ],
)
def test_run_load_options_stay_off_the_agent_and_replay(
    fake_studio, tmp_path, monkeypatch, options, replayed, gpu_ids
):
    options = options.split() if isinstance(options, str) else options
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/opencode")
    argv = ["opencode", "--model", MODEL["id"], *options, "--run", "hi", "--", "--gpus", "x"]
    captured = _capture_launch(monkeypatch, argv)
    assert captured["command"][-5:] == ["--run", "hi", "--", "--gpus", "x"]
    assert captured["command"].count("--gpus") == 1
    assert json.loads((tmp_path / "last_start.json").read_text())["args"] == (replayed or options)
    assert _load_payloads(fake_studio)[-1]["gpu_ids"] == gpu_ids


def test_continue_replays_the_codex_profile(fake_studio, tmp_path, monkeypatch):
    pytest.importorskip("tomllib")
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")
    source_home = tmp_path / "user-codex"
    source_home.mkdir()
    (source_home / "work.config.toml").write_text('sandbox_mode = "workspace-write"\n')
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    _capture_launch(monkeypatch, ["codex", "--persist", "-p", "work"])
    profile = tmp_path / "agents" / "codex" / "unsloth_api.config.toml"
    profile.unlink()
    resumed = _capture_launch(monkeypatch, ["--continue"])
    assert resumed["command"][-2:] == ["resume", "--last"]
    assert resumed["command"].count("--profile") == 1
    assert _parse_toml(profile.read_text())["sandbox_mode"] == "workspace-write"


def test_continue_keeps_positional_variant_and_server(fake_studio, tmp_path, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    _capture_launch(monkeypatch, ["claude", f"{MODEL['id']}:Q8_0", "--print", "hi"])
    last = json.loads((tmp_path / "last_start.json").read_text())
    assert last["model"] == f"{MODEL['id']}:Q8_0"
    assert last["server"] == BASE


def test_continue_allows_pi_subagent_without_persist(fake_studio, tmp_path, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/pi")
    _capture_launch(monkeypatch, ["pi", "--as-subagent"])
    resumed = _capture_launch(monkeypatch, ["--continue"])
    assert resumed["command"][-1] == "--continue"
    assert "UNSLOTH_PI_SUBAGENT_CONFIG" in resumed["env"]


def test_continue_does_not_pin_a_path_loaded_residents_bare_name(
    fake_studio, tmp_path, monkeypatch
):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start, "_claude_flags", lambda *a, **k: [])
    fake_studio.state["models"] = [{**MODEL, "id": "foo"}]
    _capture_launch(monkeypatch, ["claude"])
    assert json.loads((tmp_path / "last_start.json").read_text())["model"] is None
    resumed = _capture_launch(monkeypatch, ["--continue"])
    assert resumed["command"][1:] == ["--model", "foo", "--continue"]


def test_continue_refuses_a_path_loaded_resident_that_was_replaced(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start, "_claude_flags", lambda *a, **k: [])
    fake_studio.state["models"] = [{**MODEL, "id": "Qwen3-8B-Q4_K_M"}]
    _capture_launch(monkeypatch, ["claude"])
    fake_studio.state["models"] = [{**MODEL, "id": "Qwen3-4B-Q4_K_M"}]
    launched = []
    monkeypatch.setattr(start.subprocess, "run", lambda *a, **k: launched.append(a))
    result = CliRunner().invoke(start.start_app, ["--continue"])

    assert result.exit_code == 1
    assert launched == []
    assert "Load Qwen3-8B-Q4_K_M in Unsloth again" in result.output


def test_continue_keeps_the_quant_a_subagent_resolved(fake_studio, tmp_path, monkeypatch):
    start._agent_ctx = SimpleNamespace(
        info_name = "codex",
        params = {"model": MODEL["id"], "persist": True, "as_subagent": True},
        meta = {"unsloth_raw_args": []},
        command = SimpleNamespace(params = []),
    )
    try:
        start._remember_start(BASE, {"id": f"{MODEL['id']}:Q8_0"})
    finally:
        start._agent_ctx = None
    assert json.loads((tmp_path / "last_start.json").read_text())["model"] == (
        f"{MODEL['id']}:Q8_0"
    )


@pytest.mark.parametrize("has_sessions", [True, False])
def test_continue_codex_subagent_kept_only_with_shared_sessions(
    fake_studio, tmp_path, monkeypatch, has_sessions
):
    source = tmp_path / "user_codex"
    (source / "sessions" if has_sessions else source).mkdir(parents = True)
    monkeypatch.setattr(start, "_codex_source_home", lambda **_: source)
    start._agent_ctx = SimpleNamespace(
        info_name = "codex",
        params = {"model": MODEL["id"], "as_subagent": True},
        meta = {"unsloth_raw_args": []},
        command = SimpleNamespace(params = []),
    )
    try:
        start._remember_start(BASE, {"id": MODEL["id"]})
    finally:
        start._agent_ctx = None
    assert json.loads((tmp_path / "last_start.json").read_text())["kept"] is has_sessions


def test_continue_pins_a_primary_residents_quant(fake_studio, tmp_path, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start, "_claude_flags", lambda *a, **k: [])
    fake_studio.state["models"] = [{**MODEL, "quant": "Q8_0"}]
    _capture_launch(monkeypatch, ["claude"])
    last = json.loads((tmp_path / "last_start.json").read_text())
    assert last["model"] == f"{MODEL['id']}:Q8_0"


def test_continue_refuses_a_session_that_was_not_kept(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/hermes")
    _capture_launch(monkeypatch, ["hermes"])
    result = CliRunner().invoke(start.start_app, ["--continue"])
    assert result.exit_code == 1
    assert "nothing to resume" in result.output
    assert "unsloth start hermes --persist" in result.output


def test_continue_with_nothing_started_says_so(fake_studio):
    result = CliRunner().invoke(start.start_app, ["--continue"])
    assert result.exit_code == 1
    assert "Nothing to continue yet" in result.output


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (
            ["--resume", "session-id", "-z", "follow up"],
            [
                "chat",
                "-Q",
                "--yolo",
                "--accept-hooks",
                "--resume",
                "session-id",
                "-q",
                "follow up",
            ],
        ),
        (
            ["-rsession-id", "-zfollow up"],
            ["chat", "-Q", "--yolo", "--accept-hooks", "-rsession-id", "-qfollow up"],
        ),
        (
            ["-c=project", "-z=follow up"],
            ["chat", "-Q", "--yolo", "--accept-hooks", "-c=project", "-q=follow up"],
        ),
        (
            ["-r", "session-id", "--oneshot=follow up"],
            [
                "chat",
                "-Q",
                "--yolo",
                "--accept-hooks",
                "-r",
                "session-id",
                "--query=follow up",
            ],
        ),
        (
            ["--continue", "project", "--oneshot", "follow up"],
            [
                "chat",
                "-Q",
                "--yolo",
                "--accept-hooks",
                "--continue",
                "project",
                "-q",
                "follow up",
            ],
        ),
        (
            ["--yolo", "--resume", "session-id", "-z", "follow up"],
            [
                "chat",
                "-Q",
                "--accept-hooks",
                "--yolo",
                "--resume",
                "session-id",
                "-q",
                "follow up",
            ],
        ),
        (
            ["--accept-hooks", "--resume", "session-id", "-z", "follow up"],
            [
                "chat",
                "-Q",
                "--yolo",
                "--accept-hooks",
                "--resume",
                "session-id",
                "-q",
                "follow up",
            ],
        ),
        (
            ["--resume", "chat", "-z", "follow up"],
            [
                "chat",
                "-Q",
                "--yolo",
                "--accept-hooks",
                "--resume",
                "chat",
                "-q",
                "follow up",
            ],
        ),
        (["--resume", "session-id"], ["--resume", "session-id"]),
        (["-z", "new session"], ["-z", "new session"]),
    ],
)
def test_hermes_resume_oneshot_args(args, expected):
    assert start._hermes_resume_oneshot_args(args) == expected


def test_hermes_resume_oneshot_uses_session_aware_chat(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/hermes")
    captured = _capture_launch(
        monkeypatch,
        ["hermes", "--persist", "--resume", "session-id", "-z", "follow up"],
    )
    assert captured["command"][1:] == [
        "chat",
        "-Q",
        "--yolo",
        "--accept-hooks",
        "--resume",
        "session-id",
        "-q",
        "follow up",
    ]


@pytest.mark.parametrize("usage_arg", ["--usage-file", "--usage-file=usage.json"])
def test_hermes_resume_oneshot_rejects_usage_file(monkeypatch, usage_arg):
    monkeypatch.setattr(
        start,
        "_connect",
        lambda *args, **kwargs: pytest.fail("argument validation must run before connect"),
    )
    argv = ["hermes", "--resume", "session-id", "-z", "follow up", usage_arg]
    if usage_arg == "--usage-file":
        argv.append("usage.json")
    result = CliRunner().invoke(start.start_app, argv)
    assert result.exit_code == 2
    assert "cannot resume a one-shot session with --usage-file" in result.output


def test_native_resume_flag_passes_through_unchanged(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(start, "_claude_flags", lambda *a, **k: [])
    captured = _capture_launch(monkeypatch, ["claude", "--resume", "some-session-guid"])
    resume = captured["command"].index("--resume")
    assert captured["command"][resume : resume + 2] == ["--resume", "some-session-guid"]
    assert captured["command"].index("--model") < resume
    assert captured["command"].count("--resume") == 1
    assert "--continue" not in captured["command"]


def _fake_hub_listing(monkeypatch, files_by_repo):
    monkeypatch.delenv("UNSLOTH_STUDIO_URL", raising = False)
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    calls = []

    def fake(repo):
        calls.append(repo)
        return files_by_repo.get(repo)

    monkeypatch.setattr(start, "_hub_gguf_files", fake)
    return calls


def test_codex_preflight_rejects_non_gguf_repo(monkeypatch, capsys):
    _fake_hub_listing(monkeypatch, {"mlx-community/Qwen3-0.6B-4bit": []})
    with pytest.raises(typer.Exit) as excinfo:
        start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, "mlx-community/Qwen3-0.6B-4bit")
    assert excinfo.value.exit_code == 1
    err = capsys.readouterr().err
    assert "Codex needs a GGUF model" in err
    assert "Try:" not in err


def test_codex_preflight_passes_gguf_repo_and_splits_variant(monkeypatch):
    calls = _fake_hub_listing(monkeypatch, {"unsloth/Qwen3-0.6B-GGUF": ["Qwen3-0.6B-Q4_K_M.gguf"]})
    start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, "unsloth/Qwen3-0.6B-GGUF:Q4_K_M")
    assert calls == ["unsloth/Qwen3-0.6B-GGUF"]


def test_codex_preflight_defers_when_listing_unavailable(monkeypatch):
    _fake_hub_listing(monkeypatch, {})
    start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, "owner/private-model")


def test_codex_preflight_skips_paths_and_empty_model(monkeypatch):
    calls = _fake_hub_listing(monkeypatch, {})
    start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, "./models/foo.gguf")
    start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, None)
    assert calls == []


def test_codex_preflight_skips_remote_studio(monkeypatch):
    calls = _fake_hub_listing(monkeypatch, {"models/qwen-finetune": []})
    monkeypatch.setenv("UNSLOTH_STUDIO_URL", "http://studio.example:8888")
    start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, "models/qwen-finetune")
    assert calls == []


def test_codex_gguf_failure_suggests_only_a_verified_sibling(monkeypatch, capsys):
    _fake_hub_listing(monkeypatch, {"owner/model-GGUF": ["model-Q4_K_M.gguf"]})
    with pytest.raises(typer.Exit):
        start._fail_agent_needs_gguf(start._CODEX_GGUF_AGENT, "owner/model")
    assert "Try: unsloth start codex --model owner/model-GGUF" in capsys.readouterr().err


def test_hub_gguf_files_parses_listing(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)
    payload = {"siblings": [{"rfilename": "README.md"}, {"rfilename": "model-Q4_K_M.GGUF"}]}
    monkeypatch.setattr(
        start.urllib.request,
        "urlopen",
        lambda request, timeout: io.BytesIO(json.dumps(payload).encode()),
    )
    assert start._hub_gguf_files("owner/model") == ["model-Q4_K_M.GGUF"]


def test_hub_gguf_files_unknown_on_error_or_empty_listing(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)

    def unauthorized(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 401, "unauthorized", None, None)

    monkeypatch.setattr(start.urllib.request, "urlopen", unauthorized)
    assert start._hub_gguf_files("owner/missing") is None
    monkeypatch.setattr(
        start.urllib.request, "urlopen", lambda request, timeout: io.BytesIO(b'{"siblings": []}')
    )
    assert start._hub_gguf_files("owner/empty") is None


def test_codex_rejects_non_gguf_model_before_connect(monkeypatch):
    monkeypatch.delenv("UNSLOTH_STUDIO_URL", raising = False)
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/codex")
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: [])
    monkeypatch.setattr(
        start, "_connect", lambda *a, **k: pytest.fail("preflight must run before connect")
    )
    result = CliRunner().invoke(
        start.start_app, ["codex", "--model", "mlx-community/Qwen3-0.6B-4bit"]
    )
    assert result.exit_code == 1
    assert "Codex needs a GGUF model" in result.output


def test_codex_preflight_normalizes_ownerless_shorthand(monkeypatch):
    calls = _fake_hub_listing(monkeypatch, {"unsloth/Qwen3-0.6B": []})
    with pytest.raises(typer.Exit):
        start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, "Qwen3-0.6B")
    assert calls[0] == "unsloth/Qwen3-0.6B"


def test_codex_preflight_shorthand_skips_existing_local_dir(monkeypatch, tmp_path):
    calls = _fake_hub_listing(monkeypatch, {})
    (tmp_path / "Qwen3-0.6B").mkdir()
    monkeypatch.chdir(tmp_path)
    start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, "Qwen3-0.6B")
    assert calls == []


def test_hub_gguf_files_ignores_auxiliary_ggufs(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)
    payload = {
        "siblings": [
            {"rfilename": "mmproj-F16.gguf"},
            {"rfilename": "mtp-gemma.gguf"},
            {"rfilename": "MTP/gemma-Q8_0-MTP.gguf"},
            {"rfilename": "README.md"},
        ]
    }
    monkeypatch.setattr(
        start.urllib.request,
        "urlopen",
        lambda request, timeout: io.BytesIO(json.dumps(payload).encode()),
    )
    assert start._hub_gguf_files("owner/mmproj-pack") == []


def test_hub_gguf_files_ignores_prefixed_drafters(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)
    payload = {
        "siblings": [
            {"rfilename": "DSpark-drafter-Q2K-Q8.gguf"},
            {"rfilename": "dflash-drafter-Q8_0.gguf"},
            {"rfilename": "eagle3-gpt-oss-20b-Q8_0.gguf"},
            {"rfilename": "dspark/DeepSeek-V4-Flash-Q8_0.gguf"},
            {"rfilename": "Qwen3.6-35B-A3B-DFlash-Q4_K_M.gguf"},
            {"rfilename": "DFlash/Qwen3.6-27B-DFlash-Q4_K_M.gguf"},
            {"rfilename": "Llama-3.1-8B-Eagle3-Q4_K_M.gguf"},
        ]
    }
    monkeypatch.setattr(
        start.urllib.request,
        "urlopen",
        lambda request, timeout: io.BytesIO(json.dumps(payload).encode()),
    )
    assert start._hub_gguf_files("owner/dspark-pack") == [
        "Qwen3.6-35B-A3B-DFlash-Q4_K_M.gguf",
        "DFlash/Qwen3.6-27B-DFlash-Q4_K_M.gguf",
        "Llama-3.1-8B-Eagle3-Q4_K_M.gguf",
    ]


def test_hub_gguf_files_filters_root_big_endian_only(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)
    payload = {
        "siblings": [
            {"rfilename": "model-Q4_K_M-be.gguf"},
            {"rfilename": "model-Q4_K_M_be.gguf"},
            {"rfilename": "quants/model-be.gguf"},
            {"rfilename": "model-belle.gguf"},
        ]
    }
    monkeypatch.setattr(
        start.urllib.request,
        "urlopen",
        lambda request, timeout: io.BytesIO(json.dumps(payload).encode()),
    )
    assert start._hub_gguf_files("owner/be-pack") == ["quants/model-be.gguf", "model-belle.gguf"]


def test_codex_preflight_defers_to_running_server(monkeypatch):
    calls = _fake_hub_listing(monkeypatch, {"mlx-community/Qwen3-0.6B-4bit": []})
    monkeypatch.setattr(start, "find_studio_server", lambda: "http://127.0.0.1:8888")
    start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, "mlx-community/Qwen3-0.6B-4bit")
    assert calls == []


def _fake_variants(monkeypatch, responses):
    urls = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        urls.append(url)
        if isinstance(responses, Exception):
            raise responses
        return responses

    monkeypatch.setattr(start, "_http_json", http_json)
    return urls


def test_codex_attach_check_rejects_on_empty_variants(monkeypatch, capsys):
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: None)
    _fake_variants(monkeypatch, {"variants": [], "has_vision": False})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", "mlx-community/Qwen3-0.6B-4bit"
        )
    assert "Codex needs a GGUF model" in capsys.readouterr().err


def test_codex_attach_check_passes_on_variants(monkeypatch):
    urls = _fake_variants(monkeypatch, {"variants": [{"quant": "Q4_K_M"}]})
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "unsloth/Qwen3-0.6B-GGUF:Q4_K_M"
    )
    assert "repo_id=unsloth%2FQwen3-0.6B-GGUF" in urls[0]


def test_codex_attach_check_rejects_unavailable_variant(monkeypatch, capsys):
    _fake_variants(monkeypatch, {"variants": [{"quant": "Q4_K_M"}, {"quant": "Q8_0"}]})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", "unsloth/Qwen3-0.6B-GGUF:Q4_KM"
        )
    err = capsys.readouterr().err
    assert "no GGUF variant Q4_KM" in err
    assert "Q4_K_M, Q8_0" in err


@pytest.mark.parametrize(
    "requested,rows",
    [
        ("q4_k_m", [{"quant": "Q4_K_M"}]),
        ("Q4_K_XL", [{"quant": "UD-Q4_K_XL", "filename": "Qwen3-0.6B-UD-Q4_K_XL.gguf"}]),
        ("Q4_K_M", [{"size_bytes": 1}]),
    ],
)
def test_codex_attach_check_passes_resolvable_variants(monkeypatch, requested, rows):
    _fake_variants(monkeypatch, {"variants": rows})
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", f"unsloth/Qwen3-0.6B-GGUF:{requested}"
    )


def test_codex_attach_check_takes_the_variant_from_the_caller(monkeypatch):
    _fake_variants(monkeypatch, {"variants": [{"quant": "Q8_0"}]})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", "unsloth/Qwen3-0.6B-GGUF", "Q4_K_M"
        )


def test_codex_attach_check_defers_on_server_error(monkeypatch):
    _fake_variants(
        monkeypatch,
        urllib.error.HTTPError(f"{BASE}/api/models/gguf-variants", 404, "nope", None, None),
    )
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "mlx-community/Qwen3-0.6B-4bit"
    )
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "unsloth/Qwen3-0.6B-GGUF:Q4_K_M"
    )


def test_codex_attach_check_skips_without_model(monkeypatch):
    urls = _fake_variants(monkeypatch, {"variants": []})
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", None)
    assert urls == []


@pytest.mark.parametrize("var", ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"])
def test_hub_gguf_files_skips_hub_when_offline(monkeypatch, var):
    monkeypatch.setenv(var, "1")
    monkeypatch.setattr(
        start.urllib.request,
        "urlopen",
        lambda request, timeout: pytest.fail("offline mode must not call the hub"),
    )
    assert start._hub_gguf_files("owner/model") is None


def test_codex_preflight_defers_bare_names_to_attached_server(monkeypatch):
    calls = _fake_hub_listing(monkeypatch, {"unsloth/Qwen3-0.6B": []})
    monkeypatch.setattr(start, "find_studio_server", lambda: "http://127.0.0.1:8888")
    monkeypatch.setattr(start, "verify_studio_identity", lambda base: True)
    start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, "Qwen3-0.6B")
    assert calls == []


def test_codex_gguf_failure_skips_hint_probe_for_non_hub_ids(monkeypatch, capsys):
    monkeypatch.setattr(
        start,
        "_hub_gguf_files",
        lambda repo: pytest.fail("must not probe the hub for a non-hub id"),
    )
    with pytest.raises(typer.Exit):
        start._fail_agent_needs_gguf(start._CODEX_GGUF_AGENT, "models/Llama/customer-model")
    assert "Try:" not in capsys.readouterr().err


def test_codex_attach_rejects_before_load(fake_studio, monkeypatch):
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if "/api/models/gguf-variants" in url:
            return {"variants": []}
        if url.endswith("/api/inference/load"):
            pytest.fail("rejected model must not be loaded")
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(
        start.start_app, ["codex", "--model", "mlx-community/Qwen3-0.6B-4bit", "--no-launch"]
    )
    assert result.exit_code == 1
    assert "Codex needs a GGUF model" in result.output


def test_codex_attach_rejects_unavailable_variant_before_load(fake_studio, monkeypatch):
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if "/api/models/gguf-variants" in url:
            return {"variants": [{"quant": "Q4_K_M"}]}
        if url.endswith("/api/inference/load"):
            pytest.fail("a quant the repo does not have must not evict the resident model")
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(
        start.start_app,
        ["codex", "--model", "unsloth/Qwen3-0.6B-GGUF:Q4_KM", "--no-launch"],
    )
    assert result.exit_code == 1
    assert "no GGUF variant Q4_KM" in result.output


def test_codex_attach_reuses_resident_model_without_preload_probe(fake_studio, monkeypatch):
    inner = start._http_json
    probes = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if "/api/models/gguf-variants" in url:
            probes.append(url)
            return {"variants": []}
        if url.endswith("/api/inference/load"):
            pytest.fail("the resident model already matches; no load is needed")
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(start.start_app, ["codex", "--model", MODEL["id"], "--no-launch"])
    assert result.exit_code == 0, result.output
    assert probes == []


@pytest.mark.parametrize("endpoint", ["", "huggingface.co", "not a url"])
def test_hub_gguf_files_unknown_on_malformed_endpoint(monkeypatch, endpoint):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)
    monkeypatch.setenv("HF_ENDPOINT", endpoint)
    assert start._hub_gguf_files("owner/model") is None


def test_codex_attach_check_skips_direct_gguf_files(monkeypatch):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: pytest.fail("a direct .gguf file needs no variants probe"),
    )
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/foo-Q4_K_M.gguf")
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./local/model.GGUF")
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/Q4_K_M/model-be.gguf"
    )
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/mmproj-dumps/foo-Q4_K_M.gguf"
    )
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/dflash/Qwen-DFlash-Q4_K_M.gguf"
    )


def test_codex_attach_check_direct_variant_always_asks_the_server(monkeypatch):
    probes = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        probes.append(url)
        return {
            "variants": [{"quant": "Q4_K_M"}],
            "resolved_locally": True,
            "loadable_variants": ["Q4_K_M", "q4_k_m"],
            "loadable": True,
        }

    monkeypatch.setattr(start, "_http_json", http_json)
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/foo-Q4_K_M.gguf", "q4_k_m"
    )
    assert probes, "an explicit variant must reach the server"

    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: pytest.fail("a variantless direct file needs no probe"),
    )
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/foo-Q4_K_M.gguf")


def test_codex_attach_check_asks_server_for_foreign_direct_variant(monkeypatch, capsys):
    _fake_variants(monkeypatch, {"variants": [{"quant": "Q4_K_M"}, {"quant": "Q8_0"}]})
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/m/model-Q4_K_M.gguf", "Q8_0"
    )
    _fake_variants(monkeypatch, {"variants": [{"quant": "Q4_K_M"}]})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/foo-Q4_K_M.gguf", "Q8_0"
        )
    assert "no GGUF variant Q8_0" in capsys.readouterr().err
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/Q8_0/foo-Q4_K_M.gguf", "Q8_0"
        )


def test_codex_attach_check_fails_live_empty_explicit_paths(tmp_path, monkeypatch, capsys):
    _fake_variants(monkeypatch, {"variants": []})
    target = tmp_path / "hf-dir"
    target.mkdir()
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(target))
    assert "Codex needs a GGUF model" in capsys.readouterr().err


def test_codex_attach_check_still_defers_existing_raw_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "my-model-dir").mkdir()
    _fake_variants(monkeypatch, {"variants": []})
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "my-model-dir")


def test_codex_attach_check_strictness_follows_the_server_answer(monkeypatch):
    rows = [{"quant": "Q4_K_M", "filename": "model-Q4_K_M.gguf"}]
    _fake_variants(monkeypatch, {"variants": rows, "resolved_locally": True})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "models/qwen", "Q4")
    _fake_variants(monkeypatch, {"variants": rows})
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "models/qwen", "Q4")


def test_codex_attach_check_strict_accepts_the_full_stem(monkeypatch):
    _fake_variants(
        monkeypatch,
        {
            "variants": [{"quant": "Q4_K_M", "filename": "model-Q4_K_M.gguf"}],
            "resolved_locally": True,
        },
    )
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m", "model-Q4_K_M")


def test_codex_attach_check_strict_rejects_nested_basename_labels(monkeypatch):
    _fake_variants(
        monkeypatch,
        {
            "variants": [{"quant": "BF16", "filename": "BF16/model.gguf"}],
            "resolved_locally": True,
        },
    )
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m", "model")


def test_codex_attach_check_rejects_torn_named_file_despite_sibling_variant(tmp_path, monkeypatch):
    shard = tmp_path / "model-Q4_K_M-00001-of-00002.gguf"
    shard.write_bytes(b"GGUF")
    (tmp_path / "model-Q8_0.gguf").write_bytes(b"GGUF")
    _fake_variants(
        monkeypatch,
        {"variants": [{"quant": "Q8_0", "partial": False}], "resolved_locally": True},
    )
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(shard), "Q8_0")


def test_codex_attach_check_rejects_a_requested_torn_local_variant(monkeypatch):
    rows = {
        "variants": [
            {"quant": "Q8_0", "partial": False},
            {"quant": "Q4_K_M", "partial": True},
        ],
        "resolved_locally": True,
    }
    _fake_variants(monkeypatch, rows)
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m", "Q4_K_M")
    _fake_variants(monkeypatch, rows)
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m", "Q8_0")


def test_codex_attach_check_probes_direct_paths_on_remote_servers(monkeypatch, capsys):
    remote = "http://studio.example:8888"
    _fake_variants(monkeypatch, {"variants": [], "resolved_locally": True})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, remote, "sk-test", "/models/gone-Q4_K_M.gguf"
        )
    assert "Codex needs a GGUF model" in capsys.readouterr().err
    _fake_variants(
        monkeypatch,
        {"variants": [{"quant": "Q4_K_M", "partial": False}], "resolved_locally": True},
    )
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, remote, "sk-test", "/models/foo-Q4_K_M.gguf")
    monkeypatch.setattr(start, "_http_json", lambda *a, **k: pytest.fail("loopback needs no probe"))
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/foo-Q4_K_M.gguf")


@pytest.mark.skipif(os.name == "nt", reason = "every spelling is native on Windows")
def test_codex_attach_check_probes_non_native_direct_paths(monkeypatch, capsys):
    urls = _fake_variants(monkeypatch, {"variants": [], "resolved_locally": True})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", r"C:\models\typo-Q4_K_M.gguf"
        )
    assert "Codex needs a GGUF model" in capsys.readouterr().err
    assert urls, "the server was never asked"
    _fake_variants(
        monkeypatch,
        {"variants": [{"quant": "Q4_K_M", "partial": False}], "resolved_locally": True},
    )
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", r"C:\models\foo-Q4_K_M.gguf")


def test_codex_attach_check_honors_a_negative_verdict_without_an_allow_list(monkeypatch, capsys):
    negative = {
        "variants": [{"quant": "Q8_0", "partial": False}],
        "resolved_locally": True,
        "loadable": False,
    }
    _fake_variants(monkeypatch, negative)
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/MTP/sub/foo-Q8_0.gguf", "Q8_0"
        )
    assert "Codex needs a GGUF model" in capsys.readouterr().err
    _fake_variants(monkeypatch, {**negative, "loadable": True})
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/sub/foo-Q8_0.gguf", "Q8_0"
    )
    _fake_variants(monkeypatch, {k: v for k, v in negative.items() if k != "loadable"})
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/sub/foo-Q8_0.gguf", "Q8_0"
    )


def test_codex_attach_check_refuses_companion_paths_with_a_variant(monkeypatch, capsys):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: pytest.fail("a refused direct file needs no variants probe"),
    )
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/m/mmproj-F16.gguf", "Q4_K_M"
        )
    assert "Codex needs a GGUF model" in capsys.readouterr().err
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/m/mmproj-F16.gguf"
        )


def test_codex_attach_check_ignores_cleanable_only_answers(monkeypatch, capsys):
    _fake_variants(
        monkeypatch,
        {"variants": [{"quant": "Q4_K_M", "partial": True, "cleanable": True}]},
    )
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "owner/no-gguf")
    assert "Codex needs a GGUF model" in capsys.readouterr().err
    _fake_variants(
        monkeypatch,
        {
            "variants": [
                {"quant": "Q8_0", "partial": True, "cleanable": True},
                {"quant": "Q4_K_M"},
            ]
        },
    )
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "owner/has-gguf")


def test_codex_attach_check_follows_bare_names_the_server_calls_remote(monkeypatch):
    urls = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        urls.append(url)
        if "unsloth" in url:
            return {"variants": [{"quant": "Q4_K_M"}], "resolved_locally": False}
        return {"variants": [], "resolved_locally": False}

    monkeypatch.setattr(start, "_http_json", http_json)
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "Qwen3-0.6B-GGUF")
    assert len(urls) == 2 and "unsloth%2FQwen3-0.6B-GGUF" in urls[1]


def test_codex_attach_check_trusts_the_servers_loadable_answer(monkeypatch, capsys):
    _fake_variants(
        monkeypatch,
        {
            "variants": [{"quant": "BF16", "filename": "BF16/model.gguf"}],
            "resolved_locally": True,
            "loadable_variants": ["BF16"],
            "loadable": False,
        },
    )
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m", "BF16")
    _fake_variants(
        monkeypatch,
        {
            "variants": [{"quant": "BF16", "filename": "BF16/model.gguf"}],
            "resolved_locally": True,
            "loadable_variants": ["BF16"],
            "loadable": False,
        },
    )
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m")
    assert "Codex needs a GGUF model" in capsys.readouterr().err
    _fake_variants(
        monkeypatch,
        {
            "variants": [{"quant": "Q8_0", "filename": "m-Q8_0-00001-of-00002.gguf"}],
            "resolved_locally": True,
            "loadable_variants": [],
            "loadable": False,
        },
    )
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m", "Q8_0")


def test_codex_attach_check_probes_missing_bare_gguf_shorthands(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    urls = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        urls.append(url)
        return {"variants": []}

    monkeypatch.setattr(start, "_http_json", http_json)
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "foo.gguf")
    assert any("repo_id=unsloth%2Ffoo.gguf" in url for url in urls)
    (tmp_path / "real-Q4_K_M.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr(
        start, "_http_json", lambda *a, **k: pytest.fail("an existing file needs no probe")
    )
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "real-Q4_K_M.gguf")


def test_codex_attach_check_treats_gguf_suffixed_hub_ids_as_remote(monkeypatch):
    _fake_variants(
        monkeypatch,
        {"variants": [{"quant": "Q4_K_M", "filename": "BF16/model-Q4_K_M.gguf"}]},
    )
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "owner/model.gguf")
    _fake_variants(
        monkeypatch,
        {"variants": [{"quant": "UD-Q4_K_XL", "filename": "m-UD-Q4_K_XL.gguf"}]},
    )
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "owner/model.gguf", "Q4_K_XL"
    )


def test_codex_attach_check_accepts_bpw_qualified_local_requests(monkeypatch):
    _fake_variants(
        monkeypatch,
        {
            "variants": [{"quant": "IQ4_XS", "filename": "model-IQ4_XS-3.53bpw.gguf"}],
            "resolved_locally": True,
        },
    )
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m", "IQ4_XS-3.53bpw")


def test_codex_attach_check_strict_accepts_basename_quant_tokens(monkeypatch):
    _fake_variants(
        monkeypatch,
        {
            "variants": [{"quant": "F16", "filename": "F16-checkpoint-Q4_K_M.gguf"}],
            "resolved_locally": True,
        },
    )
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/F16-checkpoint-Q4_K_M.gguf", "Q4_K_M"
    )


def test_codex_attach_check_honors_resolved_locally_empty_for_raw_names(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models" / "qwen").mkdir(parents = True)
    _fake_variants(monkeypatch, {"variants": [], "resolved_locally": True})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "models/qwen")
    assert "Codex needs a GGUF model" in capsys.readouterr().err
    _fake_variants(monkeypatch, {"variants": []})
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "models/qwen")


def test_codex_attach_check_requires_a_pickable_row_without_a_variant(monkeypatch, capsys):
    rows = {
        "variants": [{"quant": "BF16", "filename": "BF16/model.gguf"}],
        "resolved_locally": True,
    }
    _fake_variants(monkeypatch, rows)
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m")
    err = capsys.readouterr().err
    assert "quant subdirectories" in err and "BF16" in err
    _fake_variants(monkeypatch, rows)
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m", "BF16")
    _fake_variants(
        monkeypatch,
        {"variants": [{"quant": "Q4_K_M", "filename": "m-Q4_K_M.gguf"}], "resolved_locally": True},
    )
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m")


def test_codex_attach_check_probes_gguf_named_directories(tmp_path, monkeypatch, capsys):
    gguf_dir = tmp_path / "foo.gguf"
    gguf_dir.mkdir()
    _fake_variants(monkeypatch, {"variants": [], "resolved_locally": True})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(gguf_dir))
    assert "Codex needs a GGUF model" in capsys.readouterr().err
    _fake_variants(
        monkeypatch,
        {"variants": [{"quant": "Q4_K_M", "filename": "m-Q4_K_M.gguf"}], "resolved_locally": True},
    )
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(gguf_dir))


def test_codex_attach_check_allows_short_shard_like_names(tmp_path, monkeypatch):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: pytest.fail("a direct .gguf file needs no variants probe"),
    )
    lone = tmp_path / "model-Q4_K_M-001-of-002.gguf"
    lone.write_bytes(b"GGUF")
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(lone))


def test_codex_attach_check_honors_loadable_on_an_empty_listing(monkeypatch):
    _fake_variants(monkeypatch, {"variants": [], "resolved_locally": True, "loadable": True})
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/MTP/foo-Q8_0.gguf")
    _fake_variants(monkeypatch, {"variants": [], "resolved_locally": True, "loadable": False})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/MTP/foo-Q8_0.gguf"
        )


def test_codex_preload_gate_checks_direct_path_identity(fake_studio, monkeypatch, tmp_path):
    inner = start._http_json
    probed = []
    resident = tmp_path / "old" / "foo-Q4_K_M.gguf"
    resident.parent.mkdir()
    resident.write_bytes(b"GGUF")
    other = tmp_path / "new" / "foo-Q4_K_M.gguf"
    other.parent.mkdir()
    other.write_bytes(b"GGUF")

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.endswith("/api/inference/loaded-models"):
            return {"data": [{"id": "foo-Q4_K_M", "loaded": True}]}
        if url.split("?")[0].endswith("/api/inference/status"):
            return {
                "is_gguf": True,
                "gguf_variant": "Q4_K_M",
                "model_identifier": os.fspath(resident),
            }
        if "/api/models/gguf-variants" in url:
            probed.append(url)
            return {"variants": [{"quant": "Q4_K_M"}], "resolved_locally": True, "loadable": True}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    CliRunner().invoke(
        start.start_app,
        ["codex", "--model", os.fspath(other), "--gguf-variant", "Q4_K_M", "--no-launch"],
    )
    assert probed, "a different path with the same basename is not the resident model"


def test_codex_preload_gate_runs_for_a_settings_reload(fake_studio, monkeypatch):
    inner = start._http_json
    probed = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if "/api/models/gguf-variants" in url:
            probed.append(url)
            return {"variants": [{"quant": "Q4_K_M"}], "resolved_locally": False}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    CliRunner().invoke(
        start.start_app,
        ["codex", "--model", MODEL["id"], "--max-seq-length", "8192", "--no-launch"],
    )
    assert probed, "a context-length change reloads, so the gate must check it"


def test_codex_preload_gate_runs_for_a_mistyped_resident_variant(fake_studio, monkeypatch):
    inner = start._http_json
    probed = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": True, "gguf_variant": "Q4_K_M"}
        if "/api/models/gguf-variants" in url:
            probed.append(url)
            return {"variants": [{"quant": "Q4_K_M"}], "resolved_locally": False}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    CliRunner().invoke(
        start.start_app,
        ["codex", "--model", MODEL["id"], "--gguf-variant", "Q4KM", "--no-launch"],
    )
    assert probed, "a separator-mangled quant is not the resident one"


def test_codex_preload_gate_defers_to_the_resident_model(fake_studio, monkeypatch):
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": True, "gguf_variant": "Q4_K_M"}
        if "/api/models/gguf-variants" in url:
            pytest.fail("the resident model already serves this request")
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(
        start.start_app,
        ["codex", "--model", MODEL["id"], "--gguf-variant", "Q4_K_M", "--no-launch"],
    )
    assert result.exit_code == 0, result.output


def test_codex_preload_gate_still_runs_for_a_different_variant(fake_studio, monkeypatch):
    inner = start._http_json
    probed = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": True, "gguf_variant": "Q4_K_M"}
        if "/api/models/gguf-variants" in url:
            probed.append(url)
            return {"variants": [{"quant": "Q4_K_M"}], "resolved_locally": False}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    CliRunner().invoke(
        start.start_app,
        ["codex", "--model", MODEL["id"], "--gguf-variant", "Q8_0", "--no-launch"],
    )
    assert probed, "a different quant reloads, so the gate must check it"


def test_codex_attach_check_asks_about_nested_drafter_folders(monkeypatch, capsys):
    _fake_variants(monkeypatch, {"variants": [], "resolved_locally": True})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/MTP/copies/foo-Q8_0.gguf"
        )
    assert "Codex needs a GGUF model" in capsys.readouterr().err
    _fake_variants(
        monkeypatch,
        {"variants": [{"quant": "Q8_0"}], "resolved_locally": True, "loadable": True},
    )
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/MTP/copies/foo-Q8_0.gguf"
    )
    monkeypatch.setattr(
        start, "_http_json", lambda *a, **k: pytest.fail("an immediate companion needs no probe")
    )
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", "/models/mtp-foo-Q8_0.gguf"
        )


def test_codex_attach_check_defers_foreign_path_syntax(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(start, "_http_json", lambda *a, **k: {"variants": [{"quant": "Q4_K_M"}]})
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "C:\\models\\foo-Q4_K_M.gguf"
    )
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(tmp_path / "gone-Q4_K_M.gguf")
        )


def test_codex_attach_check_defers_when_loopback_is_not_this_machine(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(start, "verify_studio_identity", lambda base, **_kw: False)
    probes = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        probes.append(url)
        return {"variants": [{"quant": "Q4_K_M"}]}

    monkeypatch.setattr(start, "_http_json", http_json)
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(tmp_path / "gone-Q4_K_M.gguf")
    )
    torn = tmp_path / "torn-Q4_K_M-00001-of-00002.gguf"
    torn.write_bytes(b"GGUF")
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(torn))
    assert probes, "the server must be asked when its filesystem is not ours"


def test_codex_attach_check_treats_both_spellings_as_native_on_windows(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _simulate_windows(monkeypatch)
    assert start._path_syntax_is_native("C:\\models\\foo-Q4_K_M.gguf") is True
    assert start._path_syntax_is_native("/models/foo-Q4_K_M.gguf") is True
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: pytest.fail("a visible missing file needs no probe"),
    )
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(tmp_path / "gone-Q4_K_M.gguf")
        )


def test_codex_attach_check_rejects_missing_direct_paths(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: pytest.fail("a visible missing file needs no probe"),
    )
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(tmp_path / "typo-Q4_K_M.gguf")
        )
    assert "does not exist" in capsys.readouterr().err
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "/nonexistent-root/dir/m-Q4_K_M.gguf"
    )


def test_codex_attach_check_rejects_broken_direct_symlinks(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: pytest.fail("a direct .gguf file needs no variants probe"),
    )
    link = tmp_path / "gone-Q4_K_M.gguf"
    link.symlink_to(tmp_path / "missing-target.gguf")
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(link))
    assert "incomplete" in capsys.readouterr().err


def test_codex_attach_check_fails_all_partial_local_answers(monkeypatch, capsys):
    rows = {"variants": [{"quant": "Q4_K_M", "partial": True}], "resolved_locally": True}
    _fake_variants(monkeypatch, rows)
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m")
    assert "incomplete GGUF weights" in capsys.readouterr().err
    _fake_variants(monkeypatch, {"variants": [{"quant": "Q4_K_M", "partial": True}]})
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "unsloth/Qwen3-0.6B-GGUF")
    _fake_variants(monkeypatch, {"variants": [{"quant": "Q4_K_M", "partial": True}]})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m")


def test_codex_attach_check_local_answers_take_exact_labels_only(monkeypatch):
    rows = {"variants": [{"quant": "Q4_K_M", "filename": "model-Q4_K_M.gguf"}]}
    _fake_variants(monkeypatch, rows)
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "./m", "Q4")
    _fake_variants(monkeypatch, rows)
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "unsloth/Qwen3-0.6B-GGUF", "Q4"
    )


def test_codex_attach_check_rejects_incomplete_direct_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: pytest.fail("a direct .gguf file needs no variants probe"),
    )
    empty = tmp_path / "zero-Q4_K_M.gguf"
    empty.write_bytes(b"")
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(empty))
    assert "incomplete" in capsys.readouterr().err

    shard = tmp_path / "m-Q4_K_M-00001-of-00002.gguf"
    shard.write_bytes(b"GGUF")
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(shard))

    (tmp_path / "m-Q4_K_M-00002-of-00002.gguf").write_bytes(b"GGUF")
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(shard))
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "/nonexistent/other-Q4_K_M.gguf"
    )


def test_codex_attach_check_accepts_symlinked_split_shards(tmp_path, monkeypatch):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: pytest.fail("a direct .gguf file needs no variants probe"),
    )
    real = tmp_path / "real"
    real.mkdir()
    (real / "m-Q4_K_M-00001-of-00002.gguf").write_bytes(b"GGUF")
    (real / "m-Q4_K_M-00002-of-00002.gguf").write_bytes(b"GGUF")
    links = tmp_path / "links"
    links.mkdir()
    link = links / "m-Q4_K_M-00001-of-00002.gguf"
    link.symlink_to(real / "m-Q4_K_M-00001-of-00002.gguf")
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(link))

    (real / "m-Q4_K_M-00002-of-00002.gguf").unlink()
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", os.fspath(link))


@pytest.mark.parametrize(
    "path",
    [
        "/models/mmproj-F16.gguf",
        "./local/MMPROJ-F32.GGUF",
        "/models/mtp-Qwen3-Q8_0.gguf",
        "/models/dspark/dspark-DeepSeek-Q8_0.gguf",
        "C:\\models\\mmproj-F16.gguf",
    ],
)
def test_codex_attach_check_refuses_companion_gguf_files(monkeypatch, capsys, path):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: pytest.fail("a companion .gguf needs no variants probe"),
    )
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", path)
    assert "Codex needs a GGUF model" in capsys.readouterr().err


def test_codex_preflight_canonicalizes_missing_bare_gguf_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = _fake_hub_listing(monkeypatch, {"unsloth/foo.gguf": []})
    with pytest.raises(typer.Exit):
        start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, "foo.gguf")
    assert calls == ["unsloth/foo.gguf"]


@pytest.mark.parametrize("kwargs", [{"serve": False}, {"launch": False}])
def test_codex_preflight_skips_when_autostart_impossible(monkeypatch, kwargs):
    calls = _fake_hub_listing(monkeypatch, {"mlx-community/Qwen3-0.6B-4bit": []})
    start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, "mlx-community/Qwen3-0.6B-4bit", **kwargs)
    assert calls == []


def test_codex_attach_check_normalizes_shorthand_after_raw_probe(monkeypatch, capsys):
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: None)
    urls = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        urls.append(url)
        if "repo_id=Qwen3-0.6B" in url and "unsloth" not in url:
            raise urllib.error.HTTPError(url, 400, "invalid repo_id", None, None)
        return {"variants": []}

    monkeypatch.setattr(start, "_http_json", http_json)
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "Qwen3-0.6B")
    assert len(urls) == 2
    assert "repo_id=unsloth%2FQwen3-0.6B" in urls[1]
    assert "unsloth/Qwen3-0.6B" in capsys.readouterr().err


def test_codex_attach_check_trusts_raw_server_dir_answer(monkeypatch):
    urls = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        urls.append(url)
        return {"variants": [{"quant": "Q4_K_M"}]}

    monkeypatch.setattr(start, "_http_json", http_json)
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "local-gguf-dir")
    assert len(urls) == 1


def test_codex_attach_check_rejects_live_empty_raw_shorthand(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: None)
    urls = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        urls.append(url)
        if "unsloth" in url:
            return {"variants": [{"quant": "Q4_K_M"}]}
        return {"variants": []}

    monkeypatch.setattr(start, "_http_json", http_json)
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "Qwen3-0.6B-GGUF")
    assert len(urls) == 1
    assert "Qwen3-0.6B-GGUF" in capsys.readouterr().err


def test_codex_attach_check_defers_shorthand_when_canonical_probe_errors(monkeypatch):
    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        raise urllib.error.HTTPError(url, 404, "nope", None, None)

    monkeypatch.setattr(start, "_http_json", http_json)
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "Qwen3-0.6B")


def test_codex_attach_check_probes_hub_shaped_gguf_ids(monkeypatch, capsys):
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: None)
    urls = _fake_variants(monkeypatch, {"variants": []})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "owner/model.gguf")
    assert len(urls) == 1
    assert "owner%2Fmodel.gguf" in urls[0]


def test_codex_attach_check_defers_when_raw_name_exists_locally(monkeypatch, tmp_path):
    (tmp_path / "models" / "qwen").mkdir(parents = True)
    monkeypatch.chdir(tmp_path)
    _fake_variants(monkeypatch, {"variants": []})
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", "models/qwen")


def test_gguf_agents_name_themselves_and_their_own_subcommand(monkeypatch, capsys):
    monkeypatch.setattr(start, "_is_hub_model_id", lambda name: True)
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: ["model-Q4_K_M.gguf"])
    for agent, label, command in (
        (start._CODEX_GGUF_AGENT, "Codex", "codex"),
        (start._CLAUDE_GGUF_AGENT, "Claude Code", "claude"),
    ):
        with pytest.raises(typer.Exit) as excinfo:
            start._fail_agent_needs_gguf(agent, "unsloth/gemma-3-4b-it")
        assert excinfo.value.exit_code == 1
        assert capsys.readouterr().err.strip() == (
            f"{label} needs a GGUF model served by llama-server, but unsloth/gemma-3-4b-it "
            f"is not one. Try: unsloth start {command} --model unsloth/gemma-3-4b-it-GGUF"
        )


def test_require_gguf_for_agent_reads_the_servers_status(monkeypatch, capsys):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: {"is_gguf": False, "active_model": "unsloth/gemma-3-4b-it"},
    )
    with pytest.raises(typer.Exit):
        start._require_gguf_for_agent(
            start._CLAUDE_GGUF_AGENT, BASE, "sk-test", "unsloth/gemma-3-4b-it"
        )
    assert "Claude Code needs a GGUF model" in capsys.readouterr().err
    monkeypatch.setattr(start, "_http_json", lambda *a, **k: {"is_gguf": True})
    start._require_gguf_for_agent(
        start._CLAUDE_GGUF_AGENT, BASE, "sk-test", "unsloth/gemma-3-4b-it-GGUF"
    )


def test_require_gguf_for_agent_reads_the_requested_models_slot(monkeypatch, capsys):
    def http_json(method, url, key, **_):
        if "model=unsloth%2FQwen3-1.7B-GGUF" in url:
            return {"is_gguf": True, "active_model": "unsloth/Qwen3-1.7B-GGUF"}
        return {"is_gguf": False, "active_model": "unsloth/Qwen3-0.6B"}

    monkeypatch.setattr(start, "_http_json", http_json)
    start._require_gguf_for_agent(
        start._CLAUDE_GGUF_AGENT, BASE, "sk-test", "unsloth/Qwen3-1.7B-GGUF"
    )

    monkeypatch.setattr(
        start,
        "_http_json",
        lambda method, url, key, **_: (
            {"is_gguf": False, "active_model": "unsloth/Qwen3-0.6B"}
            if "model=unsloth%2FQwen3-0.6B" in url
            else {"is_gguf": True, "active_model": "unsloth/Qwen3-4B-GGUF"}
        ),
    )
    with pytest.raises(typer.Exit):
        start._require_gguf_for_agent(
            start._CLAUDE_GGUF_AGENT, BASE, "sk-test", "unsloth/Qwen3-0.6B"
        )
    assert "Claude Code needs a GGUF model" in capsys.readouterr().err


def test_require_gguf_for_agent_accepts_an_mlx_model(monkeypatch, capsys):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: {
            "is_gguf": False,
            "is_mlx": True,
            "active_model": "mlx-community/Qwen3-4B-4bit",
        },
    )
    for agent in (start._CLAUDE_GGUF_AGENT, start._CODEX_GGUF_AGENT):
        start._require_gguf_for_agent(agent, BASE, "sk-test", "mlx-community/Qwen3-4B-4bit")
    assert "needs a GGUF model" not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("status", "accepted"),
    [
        # #23603: Strata loads GGUF only, from a shard path with no quant recorded.
        ({"engine": "strata", "gguf_variant": None}, True),
        ({"engine": "strata", "gguf_variant": "IQ1_M"}, True),
        ({"engine": "vllm", "gguf_variant": "Q4_K_M"}, True),
        ({"engine": "vllm", "gguf_variant": None}, False),
        ({"engine": "auto", "gguf_variant": None}, False),
    ],
)
def test_require_gguf_for_agent_reads_a_managed_engines_gguf(monkeypatch, capsys, status, accepted):
    model = "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002"
    monkeypatch.setattr(start, "_is_hub_model_id", lambda name: False)
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: {"is_gguf": False, "is_mlx": False, "active_model": model, **status},
    )
    for agent in (start._CLAUDE_GGUF_AGENT, start._CODEX_GGUF_AGENT):
        if accepted:
            start._require_gguf_for_agent(agent, BASE, "sk-test", model)
        else:
            with pytest.raises(typer.Exit):
                start._require_gguf_for_agent(agent, BASE, "sk-test", model)
    assert ("needs a GGUF model" in capsys.readouterr().err) is not accepted


@pytest.mark.parametrize(
    ("health", "loads_mlx"),
    [
        ({"device_type": "mac", "apple_silicon": True, "chat_only_reason": None}, True),
        (
            {"device_type": "mac", "apple_silicon": True, "chat_only_reason": "mlx_unavailable"},
            False,
        ),
        (
            {
                "device_type": "mac",
                "apple_silicon": True,
                "chat_only_reason": "no_torch",
                "mlx_inference": True,
            },
            True,
        ),
        (
            {
                "device_type": "mac",
                "apple_silicon": True,
                "chat_only_reason": "no_torch",
                "mlx_inference": False,
            },
            False,
        ),
        # An older server sends no mlx_inference: no_torch never had MLX there.
        ({"device_type": "mac", "apple_silicon": True, "chat_only_reason": "no_torch"}, False),
        ({"device_type": "mac", "apple_silicon": False}, False),
        ({"device_type": "linux", "apple_silicon": False}, False),
        ({"status": "healthy"}, False),
        (OSError("down"), False),
    ],
)
def test_server_loads_mlx_reads_the_servers_platform(monkeypatch, health, loads_mlx):
    urls = _fake_variants(monkeypatch, health)
    assert _REAL_SERVER_LOADS_MLX(BASE, "sk-test") is loads_mlx
    assert urls == [f"{BASE}/api/health?detect_hardware=true"]


def test_server_loads_mlx_waits_out_hardware_detection(monkeypatch):
    answers = iter(
        [
            {"status": "healthy", "hardware_detecting": True},
            {"status": "healthy", "hardware_detecting": True},
            {"device_type": "mac", "apple_silicon": True, "chat_only_reason": None},
        ]
    )
    monkeypatch.setattr(start, "_http_json", lambda *a, **k: next(answers))
    monkeypatch.setattr(start.time, "sleep", lambda s: None)
    assert _REAL_SERVER_LOADS_MLX(BASE, "sk-test") is True


def test_attach_check_defers_a_non_gguf_repo_on_an_mlx_server(monkeypatch, capsys):
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: None)
    monkeypatch.setattr(start, "_server_loads_mlx", lambda base, key: True)
    _fake_variants(monkeypatch, {"variants": [], "has_vision": False})
    start._attach_gguf_check(
        start._CODEX_GGUF_AGENT, BASE, "sk-test", "mlx-community/Qwen3-4B-4bit"
    )
    _fake_variants(monkeypatch, {"variants": [], "loadable": False})
    start._attach_gguf_check(
        start._CLAUDE_GGUF_AGENT, BASE, "sk-test", "mlx-community/Qwen3-4B-4bit"
    )
    assert "needs a GGUF model" not in capsys.readouterr().err
    _fake_variants(
        monkeypatch,
        {
            "variants": [{"quant": "BF16", "filename": "BF16/model.gguf"}],
            "loadable": False,
            "loadable_variants": ["BF16"],
        },
    )
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CLAUDE_GGUF_AGENT, BASE, "sk-test", "/models/Foo-GGUF")
    _fake_variants(monkeypatch, {"variants": [], "loadable": None, "loadable_variants": None})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CODEX_GGUF_AGENT, BASE, "sk-test", "mlx-community/Qwen3-4B-4bit", "Q8_0"
        )
    monkeypatch.setattr(start, "_direct_gguf_companion_is_uncertain", lambda repo: True)
    _fake_variants(monkeypatch, {"variants": [], "loadable": False})
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(
            start._CLAUDE_GGUF_AGENT, BASE, "sk-test", "/models/MTP/model-Q8_0-MTP.gguf"
        )


def test_claude_preflight_accepts_non_gguf_repo_on_an_mlx_host(monkeypatch, capsys):
    _fake_hub_listing(monkeypatch, {"mlx-community/Qwen3-0.6B-4bit": []})
    monkeypatch.setattr(start, "_this_host_loads_mlx", lambda: True)
    start._preflight_agent_gguf(start._CLAUDE_GGUF_AGENT, "mlx-community/Qwen3-0.6B-4bit")
    assert "needs a GGUF model" not in capsys.readouterr().err
    with pytest.raises(typer.Exit):
        start._preflight_agent_gguf(start._CLAUDE_GGUF_AGENT, "mlx-community/Qwen3-0.6B-4bit:Q8_0")
    with pytest.raises(typer.Exit):
        start._preflight_agent_gguf(
            start._CLAUDE_GGUF_AGENT, "mlx-community/Qwen3-0.6B-4bit", gguf_variant = "Q8_0"
        )


def test_mlx_precision_folder_variant_runs_on_an_mlx_host(monkeypatch, capsys):
    repo = "mlx-community/Qwen3-4B"
    _fake_hub_listing(monkeypatch, {repo: []})
    monkeypatch.setattr(
        start,
        "_hub_repo_files",
        lambda repo: ["config.json", "6-bit/config.json", "8bit/config.json"],
    )
    monkeypatch.setattr(start, "_this_host_loads_mlx", lambda: True)
    start._preflight_agent_gguf(start._CLAUDE_GGUF_AGENT, f"{repo}:6-bit")
    start._preflight_agent_gguf(start._CODEX_GGUF_AGENT, repo, gguf_variant = "8bit")
    assert "needs a GGUF model" not in capsys.readouterr().err
    with pytest.raises(typer.Exit):
        start._preflight_agent_gguf(start._CLAUDE_GGUF_AGENT, f"{repo}:4bit")
    assert "has no precision folder 4bit" in capsys.readouterr().err
    with pytest.raises(typer.Exit):
        start._preflight_agent_gguf(start._CLAUDE_GGUF_AGENT, f"{repo}:8BIT")
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: None)
    monkeypatch.setattr(start, "_server_loads_mlx", lambda base, key: True)
    mlx_answer = {
        "variants": [
            {"quant": "6-bit", "filename": "6-bit/"},
            {"quant": "8bit", "filename": "8bit/"},
        ],
        "loadable_variants": [],
        "variant_format": "mlx",
    }
    _fake_variants(monkeypatch, mlx_answer)
    start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", repo, "6-bit")
    start._attach_gguf_check(start._CLAUDE_GGUF_AGENT, BASE, "sk-test", repo)
    assert "needs a GGUF model" not in capsys.readouterr().err
    for wanted in ("Q8_0", "4bit", "6-BIT"):
        with pytest.raises(typer.Exit):
            start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", repo, wanted)
    for answer in (
        {"variants": [], "loadable": False},
        {"variants": [], "loadable": None, "loadable_variants": None},
    ):
        _fake_variants(monkeypatch, answer)
        with pytest.raises(typer.Exit):
            start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", repo, "6-bit")
    _fake_variants(monkeypatch, mlx_answer)
    monkeypatch.setattr(start, "_server_loads_mlx", lambda base, key: False)
    with pytest.raises(typer.Exit):
        start._attach_gguf_check(start._CODEX_GGUF_AGENT, BASE, "sk-test", repo, "6-bit")


def test_mlx_precision_folder_pattern_matches_the_backend():
    source = (
        Path(start.__file__).resolve().parents[2] / "studio/backend/hub/utils/snapshot_filters.py"
    ).read_text(encoding = "utf-8")
    namespace = {}
    exec(source[source.index("PRECISION_FOLDER_SOURCE =") :].split("\n)\n")[0] + "\n)", namespace)
    assert start._MLX_PRECISION_FOLDER_RE.pattern == namespace["PRECISION_FOLDER_SOURCE"]


def test_claude_preflight_rejects_non_gguf_repo(monkeypatch, capsys):
    _fake_hub_listing(monkeypatch, {"mlx-community/Qwen3-0.6B-4bit": []})
    with pytest.raises(typer.Exit):
        start._preflight_agent_gguf(start._CLAUDE_GGUF_AGENT, "mlx-community/Qwen3-0.6B-4bit")
    assert "Claude Code needs a GGUF model" in capsys.readouterr().err


def test_claude_command_preflights_before_starting_a_server(fake_studio, monkeypatch, tmp_path):
    _fake_hub_listing(monkeypatch, {"mlx-community/Qwen3-0.6B-4bit": []})
    monkeypatch.setattr(start, "_agents_config_root", lambda: tmp_path / "agents")
    started = {"called": False}
    monkeypatch.setattr(
        start, "_start_studio_server", lambda *a, **k: started.__setitem__("called", True)
    )
    result = CliRunner().invoke(
        start.start_app, ["claude", "--model", "mlx-community/Qwen3-0.6B-4bit"]
    )
    assert result.exit_code == 1
    assert "Claude Code needs a GGUF model" in result.output
    assert started["called"] is False


@pytest.mark.parametrize(
    ("subcommand", "label"),
    [("claude", "Claude Code"), ("codex", "Codex")],
)
def test_a_rejected_model_never_offers_to_install_the_agent(
    monkeypatch, tmp_path, subcommand, label
):
    # No fake_studio: it stubs _require_agent_for_launch, the call under test here.
    _fake_hub_listing(monkeypatch, {"mlx-community/Qwen3-0.6B-4bit": []})
    monkeypatch.setattr(start, "_agents_config_root", lambda: tmp_path / "agents")
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda name: None)
    monkeypatch.setattr(start, "_start_studio_server", lambda *a, **k: None)
    offered = []
    monkeypatch.setattr(
        start,
        "_install_agent",
        lambda name, hint: offered.append(name),
    )
    result = CliRunner().invoke(
        start.start_app,
        [subcommand, "--model", "mlx-community/Qwen3-0.6B-4bit", "--launch"],
    )
    assert result.exit_code == 1
    assert f"{label} needs a GGUF model" in result.output
    assert offered == []


def test_a_missing_agent_is_still_reported_for_a_model_that_passes(monkeypatch, tmp_path):
    _fake_hub_listing(monkeypatch, {"unsloth/Qwen3-0.6B-GGUF": ["Q4_K_M.gguf"]})
    monkeypatch.setattr(start, "_agents_config_root", lambda: tmp_path / "agents")
    monkeypatch.setattr(start, "_which_with_install_dirs", lambda name: None)
    monkeypatch.setattr(start, "_start_studio_server", lambda *a, **k: None)
    offered = []
    monkeypatch.setattr(
        start,
        "_install_agent",
        lambda name, hint: offered.append(name),
    )
    result = CliRunner().invoke(
        start.start_app,
        ["claude", "--model", "unsloth/Qwen3-0.6B-GGUF", "--launch"],
    )
    assert offered == ["claude"]
    assert result.exit_code == 1
    assert "not found on PATH" in result.output


def test_claude_preload_gate_rejects_before_an_evicting_load(fake_studio, monkeypatch):
    inner = start._http_json
    probed = []

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if "/api/models/gguf-variants" in url:
            probed.append(url)
            return {"variants": []}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(
        start.start_app, ["claude", "--model", "unsloth/Qwen3-1.7B", "--no-launch"]
    )
    assert result.exit_code == 1
    assert "Claude Code needs a GGUF model" in result.output
    assert probed, "the gate must probe the server before the load"
    assert not [call for call in fake_studio if call[1].endswith("/api/inference/load")]


def test_claude_post_connect_failure_tears_down_auto_served(fake_studio, monkeypatch):
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: None)
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    started = {}
    fake = SimpleNamespace(pid = 999, poll = lambda: None)

    def fake_start(
        base,
        model,
        load,
        server_options = None,
    ):
        started.update(base = base, model = model)
        start._auto_served_server = fake
        return base, fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(
        start, "_shutdown_server", lambda server: started.__setitem__("down", server)
    )
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": False, "model_identifier": "transformers-model"}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(
        start.start_app, ["claude", "--model", "unsloth/Qwen3-1.7B", "--launch"]
    )
    assert result.exit_code != 0, result.output
    assert "Claude Code needs a GGUF model" in result.output
    assert started.get("down") is fake


def test_claude_post_connect_failure_spares_an_attached_server(fake_studio, monkeypatch):
    down = []
    monkeypatch.setattr(start, "_shutdown_server", lambda server: down.append(server))
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"is_gguf": False, "model_identifier": "transformers-model"}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(start.start_app, ["claude", "--no-launch"])
    assert result.exit_code == 1
    assert "Claude Code needs a GGUF model" in result.output
    assert down == []


def _status_raises(monkeypatch, exc):
    def http_json(*args, **kwargs):
        raise exc

    monkeypatch.setattr(start, "_http_json", http_json)


def _require_claude_gguf():
    start._require_gguf_for_agent(
        start._CLAUDE_GGUF_AGENT, BASE, "sk-test", "unsloth/gemma-3-4b-it"
    )


@pytest.mark.parametrize(
    "code,reason",
    [
        (404, "not found"),
        (401, "Unauthorized"),
        (403, "Forbidden"),
        (500, "Failed to get status"),
        (503, "Service Unavailable"),
        (302, "refusing redirect"),
    ],
)
def test_require_gguf_never_rejects_on_an_http_error(monkeypatch, capsys, code, reason):
    url = f"{BASE}/api/inference/status"
    _status_raises(monkeypatch, urllib.error.HTTPError(url, code, reason, None, None))
    assert _require_claude_gguf() is None
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "exc",
    [
        urllib.error.URLError(ConnectionRefusedError(111, "Connection refused")),
        TimeoutError("timed out"),
        OSError(101, "Network is unreachable"),
        json.JSONDecodeError("Expecting value", "<html>not json</html>", 0),
        http.client.BadStatusLine("garbage"),
        http.client.RemoteDisconnected("closed"),
    ],
)
def test_require_gguf_never_rejects_on_a_transport_failure(monkeypatch, capsys, exc):
    _status_raises(monkeypatch, exc)
    assert _require_claude_gguf() is None
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"model_identifier": "unsloth/Qwen3-1.7B-GGUF"},
        {"error": "API endpoint not found"},
        {"is_gguf": None},
        ["not", "a", "dict"],
        None,
    ],
)
def test_require_gguf_treats_an_unreadable_answer_as_unknown(monkeypatch, capsys, body):
    monkeypatch.setattr(start, "_http_json", lambda *a, **k: body)
    assert _require_claude_gguf() is None
    assert "needs a GGUF model" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "agent,label",
    [("_CODEX_GGUF_AGENT", "Codex"), ("_CLAUDE_GGUF_AGENT", "Claude Code")],
)
def test_require_gguf_still_rejects_a_definite_no(monkeypatch, capsys, agent, label):
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: None)
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: {"is_gguf": False, "model_identifier": "transformers-model"},
    )
    with pytest.raises(typer.Exit) as excinfo:
        start._require_gguf_for_agent(
            getattr(start, agent), BASE, "sk-test", "unsloth/gemma-3-4b-it"
        )
    assert excinfo.value.exit_code == 1
    assert capsys.readouterr().err.strip() == (
        f"{label} needs a GGUF model served by llama-server, "
        "but unsloth/gemma-3-4b-it is not one."
    )


@pytest.mark.parametrize(
    "body",
    [
        {"is_gguf": False},
        {"is_gguf": False, "active_model": None},
        {"is_gguf": False, "active_model": None, "model_identifier": None},
    ],
)
def test_require_gguf_treats_an_idle_server_as_unknown(monkeypatch, body):
    monkeypatch.setattr(start, "_http_json", lambda *a, **k: body)
    start._require_gguf_for_agent(
        start._CLAUDE_GGUF_AGENT, BASE, "sk-test", "unsloth/gemma-3-4b-it-GGUF"
    )


def test_require_gguf_still_rejects_a_named_non_gguf_model(monkeypatch, capsys):
    monkeypatch.setattr(
        start,
        "_http_json",
        lambda *a, **k: {"is_gguf": False, "model_identifier": "unsloth/gemma-3-4b-it"},
    )
    with pytest.raises(typer.Exit):
        start._require_gguf_for_agent(
            start._CLAUDE_GGUF_AGENT, BASE, "sk-test", "unsloth/gemma-3-4b-it"
        )
    assert "Claude Code needs a GGUF model" in capsys.readouterr().err


def test_require_gguf_does_not_swallow_a_real_exit(monkeypatch):
    _status_raises(monkeypatch, typer.Exit(code = 1))
    with pytest.raises(typer.Exit):
        _require_claude_gguf()


def test_require_gguf_does_not_swallow_a_bug(monkeypatch):
    _status_raises(monkeypatch, AttributeError("typo in the stub"))
    with pytest.raises(AttributeError):
        _require_claude_gguf()


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_an_unreadable_status_leaves_the_auto_served_server_alone(fake_studio, monkeypatch, agent):
    monkeypatch.setattr(start, "_hub_gguf_files", lambda repo: None)
    monkeypatch.setattr(start, "find_studio_server", lambda: None)
    started = {}
    fake = SimpleNamespace(pid = 999, poll = lambda: None)

    def fake_start(
        base,
        model,
        load,
        server_options = None,
    ):
        started.update(base = base, model = model)
        start._auto_served_server = fake
        return base, fake

    monkeypatch.setattr(start, "_start_studio_server", fake_start)
    monkeypatch.setattr(
        start, "_shutdown_server", lambda server: started.__setitem__("down", server)
    )
    monkeypatch.setattr(start.shutil, "which", lambda _: f"/usr/local/bin/{agent}")
    monkeypatch.setattr(start.subprocess, "run", lambda command, env: SimpleNamespace(returncode = 0))
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            raise urllib.error.HTTPError(url, 500, "Failed to get status", None, None)
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(
        start.start_app, [agent, "--model", "unsloth/Qwen3-1.7B-GGUF", "--launch"]
    )
    assert result.exit_code == 0, result.output
    assert "needs a GGUF model" not in result.output
    assert started.get("down") is None


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_a_status_body_without_is_gguf_still_launches(fake_studio, monkeypatch, agent):
    inner = start._http_json

    def http_json(
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        if url.split("?")[0].endswith("/api/inference/status"):
            return {"model_identifier": MODEL["id"]}
        return inner(method, url, token, payload, timeout, error)

    monkeypatch.setattr(start, "_http_json", http_json)
    result = CliRunner().invoke(start.start_app, [agent, "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "needs a GGUF model" not in result.output


@pytest.mark.parametrize(
    ("agent", "unset"),
    [
        ("codex", ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN")),
        ("openclaw", ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN")),
    ],
)
def test_launch_drops_provider_credentials(agent, unset, fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: f"/usr/local/bin/{agent}")
    for name in unset:
        monkeypatch.setenv(name, "sk-stale")
    captured = _capture_launch(monkeypatch, [agent])
    for name in unset:
        assert name not in captured["env"]


@pytest.mark.parametrize("enabled", ["1", "true", "yes", "on"])
def test_openclaw_launch_disables_the_login_shell_key_fallback(enabled, fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/openclaw")
    monkeypatch.setenv("OPENCLAW_LOAD_SHELL_ENV", enabled)
    captured = _capture_launch(monkeypatch, ["openclaw"])
    assert captured["env"]["OPENCLAW_LOAD_SHELL_ENV"] == "0"


def test_openclaw_no_launch_recipe_disables_the_login_shell_key_fallback(fake_studio):
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    assert result.exit_code == 0, result.output
    _assert_env_set(result.output, "OPENCLAW_LOAD_SHELL_ENV", "0")


def test_openclaw_state_dir_is_a_real_path_not_a_blank(fake_studio, monkeypatch):
    monkeypatch.setattr(start.shutil, "which", lambda _: "/usr/local/bin/openclaw")
    captured = _capture_launch(monkeypatch, ["openclaw"])
    assert captured["env"]["OPENCLAW_STATE_DIR"].strip()


def test_openclaw_config_pins_the_shell_env_fallback_off(fake_studio, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "agents" / "openclaw" / "openclaw.json"
    config_path.parent.mkdir(parents = True)
    config_path.write_text(json.dumps({"env": {"shellEnv": {"enabled": True}}}))
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = json.loads(config_path.read_text())
    assert config["env"]["shellEnv"]["enabled"] is False


def _openclaw_without_the_settings_route(monkeypatch, exc = RuntimeError("404")):
    real = start._http_json

    def older_server(method, url, *args, **kwargs):
        if url.endswith("/api/settings/embedding-model"):
            raise exc
        return real(method, url, *args, **kwargs)

    monkeypatch.setattr(start, "_http_json", older_server)


def test_openclaw_memory_search_asks_for_keyword_only_without_the_settings_route(
    fake_studio, tmp_path, monkeypatch
):
    _openclaw_without_the_settings_route(monkeypatch)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "openclaw" / "openclaw.json").read_text())
    search = config["memory"]["search"]
    assert search == {"provider": "none", "fallback": "none"}


def test_openclaw_memory_search_drops_a_stale_remote_when_the_route_is_gone(
    fake_studio, tmp_path, monkeypatch
):
    _openclaw_without_the_settings_route(monkeypatch)
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "agents" / "openclaw" / "openclaw.json"
    config_path.parent.mkdir(parents = True)
    config_path.write_text(
        json.dumps(
            {
                "memory": {
                    "search": {
                        "provider": "openai-compatible",
                        "model": "unsloth/bge-small-en-v1.5",
                        "fallback": "none",
                        "remote": {
                            "baseUrl": "http://127.0.0.1:8888/v1",
                            "apiKey": "sk-unsloth-old",
                        },
                    }
                }
            }
        )
    )
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    assert result.exit_code == 0, result.output
    search = json.loads(config_path.read_text())["memory"]["search"]
    assert search == {"provider": "none", "fallback": "none"}


def test_openclaw_memory_search_model_is_stripped(fake_studio, tmp_path, monkeypatch):
    real = start._http_json

    def padded(method, url, *args, **kwargs):
        if url.endswith("/api/settings/embedding-model"):
            return {"embedding_model": "  unsloth/bge-small-en-v1.5\n"}
        return real(method, url, *args, **kwargs)

    monkeypatch.setattr(start, "_http_json", padded)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = json.loads((tmp_path / "agents" / "openclaw" / "openclaw.json").read_text())
    assert config["memory"]["search"]["model"] == "unsloth/bge-small-en-v1.5"


def test_openclaw_memory_search_does_not_swallow_a_cli_abort(fake_studio, tmp_path, monkeypatch):
    _openclaw_without_the_settings_route(monkeypatch, exc = typer.Exit(2))
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    assert result.exit_code == 2, result.output


def test_openclaw_memory_search_clears_a_stale_external_fallback(
    fake_studio, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "agents" / "openclaw" / "openclaw.json"
    config_path.parent.mkdir(parents = True)
    config_path.write_text(json.dumps({"memory": {"search": {"fallback": "openai"}}}))
    result = CliRunner().invoke(start.start_app, ["openclaw", "--no-launch"])
    assert result.exit_code == 0, result.output
    config = json.loads(config_path.read_text())
    assert config["memory"]["search"]["fallback"] == "none"
    assert config["memory"]["search"]["provider"] == "openai-compatible"


def test_picked_gguf_accepts_packed_and_grouped_quants(tmp_path):
    from unsloth_cli._model_catalog import ModelEntry
    from unsloth_cli._inference import ensure_studio_backend_path

    ensure_studio_backend_path(seed_cache_env = False)
    for name, label in (
        ("Ternary-Bonsai-8B-PQ2_0.gguf", "PQ2_0"),
        ("Ternary-Bonsai-8B-Q2_0.gguf", "Q2_0"),
        ("Ternary-Bonsai-8B-Q2_0_g64.gguf", "Q2_0_g64"),
        ("Ternary-Bonsai-27B-Q2_g64.gguf", "Q2_g64"),
        ("Ternary-Bonsai-2-27B-PTQ1_0.gguf", "PTQ1_0"),
    ):
        file = tmp_path / name
        file.write_bytes(b"GGUF" + bytes(4092))
        load = start.LoadOptions(gguf_variant = label)
        assert (
            start._picked_load_options(ModelEntry("Downloaded", name, "gguf", str(file)), load)
            == load
        )


GiB = 1024**3


class _LoadServer:
    """Fake Studio: `listing` answers active-downloads, `repos` maps repo -> iterator of progress readings."""

    def __init__(self, listing, repos):
        self.listing = listing
        self.repos = {repo: iter(readings) for repo, readings in repos.items()}
        self.urls = []

    def __call__(
        self,
        method,
        url,
        token,
        payload = None,
        timeout = 30,
        error = None,
    ):
        self.urls.append(url)
        if url.endswith("/active-downloads"):
            if isinstance(self.listing, Exception):
                raise self.listing
            return {"downloads": self.listing}
        repo = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["repo_id"][0]
        reading = next(self.repos[repo])
        if isinstance(reading, Exception):
            raise reading
        return reading

    def count(self, fragment):
        return sum(fragment in url for url in self.urls)


def _reading(
    downloaded,
    expected = 4 * GiB,
    completed = 0,
):
    return {
        "downloaded_bytes": downloaded,
        "completed_bytes": completed,
        "expected_bytes": expected,
    }


def _load_job(repo, **extra):
    return {"repo_id": repo, "owner": "load", "state": "running", **extra}


def _progress(monkeypatch, server, clock):
    monkeypatch.setattr(start, "_http_json", server)
    monkeypatch.setattr(start.time, "monotonic", lambda: clock[0])
    return start._ModelDownloadProgress(BASE, "sk-test", "owner/adapter", None)


def test_model_download_progress_counts_the_base_a_load_reports(monkeypatch, capsys):
    adapter_done = _reading(8 * 1024**2, 8 * 1024**2, 8 * 1024**2)
    server = _LoadServer(
        [
            _load_job("owner/base"),
            {"repo_id": "someone/else", "state": "running"},
            {"repo_id": "owner/attached", "state": "running", "load_attached": True},
        ],
        {
            "owner/adapter": [adapter_done] * 3,
            "owner/base": [_reading(0), _reading(1 * GiB), _reading(2 * GiB)],
            "owner/attached": [_reading(3 * GiB)] + [TimeoutError("slow")] * 2,
        },
    )
    clock = [0.0]
    progress = _progress(monkeypatch, server, clock)

    for _ in range(3):
        progress.poll()
        clock[0] += 1.0

    assert progress.downloaded_bytes == 8 * 1024**2 + 2 * GiB + 3 * GiB
    assert server.count("someone%2Felse") == 0
    out = capsys.readouterr().out
    assert "1.0 GiB / 4.0 GiB" in out and "3.0 GiB" not in out


def test_model_download_progress_lists_load_jobs_at_most_every_interval(monkeypatch):
    done = _reading(4 * GiB, completed = 4 * GiB)
    server = _LoadServer(
        [_load_job("owner/base")],
        {
            "owner/adapter": [_reading(1024)] * 20,
            "owner/base": [_reading(GiB), done] + [AssertionError] * 20,
        },
    )
    clock = [0.0]
    progress = _progress(monkeypatch, server, clock)

    for _ in range(12):
        progress.poll()
        clock[0] += 1.0

    assert server.count("/active-downloads") == 3
    assert server.count("owner%2Fbase") == 2
    assert progress.downloaded_bytes == 1024 + 4 * GiB


def test_model_download_progress_stops_listing_on_a_server_without_the_route(monkeypatch):
    missing = urllib.error.HTTPError(BASE, 404, "Not Found", None, None)
    server = _LoadServer(missing, {"owner/adapter": [_reading(1024)] * 20})
    clock = [0.0]
    progress = _progress(monkeypatch, server, clock)

    for _ in range(12):
        progress.poll()
        clock[0] += 1.0

    assert server.count("/active-downloads") == 1
    assert progress.downloaded_bytes == 1024


def test_download_progress_display_restarts_when_the_repo_changes(monkeypatch, capsys):
    monkeypatch.setattr(start.sys.stdout, "isatty", lambda: False, raising = False)
    display = start._DownloadProgressDisplay()

    display.update(_reading(19 * 1024**2, 20 * 1024**2), "owner/adapter")
    display.update(_reading(GiB), "owner/base")

    out = capsys.readouterr().out
    assert "19.0 MiB / 20.0 MiB" in out
    assert "1.0 GiB / 4.0 GiB" in out


def test_model_download_progress_counts_the_remote_base_of_a_local_adapter(monkeypatch):
    server = _LoadServer(
        [_load_job("owner/base")], {"owner/base": [_reading(GiB), _reading(2 * GiB)]}
    )
    clock = [0.0]
    monkeypatch.setattr(start, "_http_json", server)
    monkeypatch.setattr(start.time, "monotonic", lambda: clock[0])
    progress = start._ModelDownloadProgress(BASE, "sk-test", "/models/my-lora", None)

    progress.poll()
    progress.poll()

    assert progress.downloaded_bytes == 2 * GiB
    assert server.count("my-lora") == 0


def test_hermes_carries_only_referenced_mcp_secrets_into_the_session_env(
    fake_studio, tmp_path, monkeypatch
):
    pytest.importorskip("yaml")
    source_home = tmp_path / "user-hermes"
    source_home.mkdir()
    (source_home / "config.yaml").write_text(
        "mcp_servers:\n  remote:\n    url: https://mcp.example/mcp\n"
        "    headers:\n      Authorization: Bearer ${MCP_REMOTE_API_KEY}\n"
        "  quoted:\n    url: https://q.example/mcp\n    headers: {X-Key: '${env:Q_KEY}'}\n"
    )
    quoted = 'export Q_KEY="a # b" # rotated'
    (source_home / ".env").write_text(
        f"OPENROUTER_API_KEY=not-for-the-session\nMCP_REMOTE_API_KEY=sekret\n{quoted}\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(source_home))
    home = tmp_path / "agents" / "hermes"
    result = CliRunner().invoke(start.start_app, ["hermes", "--no-launch"])
    assert result.exit_code == 0, result.output
    assert "sekret" not in result.output
    assert (home / ".env").read_text() == f"MCP_REMOTE_API_KEY=sekret\n{quoted}\n"
    if os.name != "nt":
        assert (home / ".env").stat().st_mode & 0o777 == 0o600

    # A key added in the saved home stays; a key the user dropped goes.
    with (home / ".env").open("a") as handle:
        handle.write("MCP_LOCAL_API_KEY=mine\n")
    (source_home / ".env").write_text("MCP_REMOTE_API_KEY=rotated\n")
    assert CliRunner().invoke(start.start_app, ["hermes", "--no-launch"]).exit_code == 0
    assert (home / ".env").read_text() == "MCP_LOCAL_API_KEY=mine\nMCP_REMOTE_API_KEY=rotated\n"

    # A fresh session from that recipe shell also gets the saved home's own server secrets.
    config = (home / "config.yaml").read_text() + (
        "  local:\n    url: https://l.example/mcp\n"
        "    headers: {Authorization: 'Bearer ${MCP_LOCAL_API_KEY}'}\n"
    )
    (home / "config.yaml").write_text(config)
    monkeypatch.setenv("HERMES_HOME", str(home))
    fresh = tmp_path / "session"
    fresh.mkdir()
    start.write_hermes_config("http://x", MODEL, fresh / "config.yaml", keep_mcp_servers = True)
    assert (fresh / ".env").read_text() == "MCP_REMOTE_API_KEY=rotated\nMCP_LOCAL_API_KEY=mine\n"

    # A key removed at the origin is not revived from the saved home's copy.
    (source_home / ".env").write_text("OTHER=1\n")
    start.write_hermes_config("http://x", MODEL, fresh / "config.yaml", keep_mcp_servers = True)
    assert (fresh / ".env").read_text() == "MCP_LOCAL_API_KEY=mine\n"

    # A server kept in the saved home still gets a key it shares with a dropped origin server.
    monkeypatch.setenv("HERMES_HOME", str(source_home))
    (source_home / ".env").write_text("MCP_REMOTE_API_KEY=shared\n")
    (source_home / "config.yaml").write_text("mcp_servers: {}\n")
    (home / "config.yaml").write_text(
        config.replace("${MCP_LOCAL_API_KEY}", "${MCP_REMOTE_API_KEY}")
    )
    assert CliRunner().invoke(start.start_app, ["hermes", "--no-launch"]).exit_code == 0
    assert "MCP_REMOTE_API_KEY=shared" in (home / ".env").read_text().splitlines()


@pytest.mark.parametrize(
    "window,pct", [(32_768, "90"), (200_000, "90"), (400_000, "91"), (1_000_000, "96")]
)
def test_claude_compacts_with_bounded_headroom_on_large_windows(window, pct):
    assert start.claude_autocompact_pct(window) == pct
