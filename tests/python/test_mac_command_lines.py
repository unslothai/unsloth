# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""macOS stopped the pasted install because `transformers==5.13.1` reads like a listed address (#18699)."""

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".github" / "scripts"))

import check_mac_command_lines as mac  # noqa: E402

LISTED = {"http://5.13.0.1/": "phishing"}


@pytest.mark.parametrize(
    "version, address",
    [
        ("5.13.1", "5.13.0.1"),
        ("2.14", "2.0.0.14"),
        ("1.2.3.4", "1.2.3.4"),
        ("1.300", "1.0.1.44"),
        ("2026.12.19", None),
        ("1.256.1", None),
        ("1.2.3.256", None),
    ],
)
def test_a_version_is_read_like_inet_aton_does(version, address):
    assert mac.read_as_address(version) == address


def test_addresses_and_versions_are_found_wherever_they_stand():
    command = (
        "uv pip install transformers==5.13.1 'torch>=2.4,<2.13.0' a@https://x.org/a-9.8.7.whl."
    )
    assert list(mac.addresses(command)) == [
        "https://x.org/a-9.8.7.whl",
        "http://5.13.0.1/",
        "http://2.0.0.4/",
        "http://2.13.0.0/",
    ]
    assert list(mac.addresses("torch-5.13.1-cp313.whl --pin=5.13.1")) == ["http://5.13.0.1/"] * 2
    # Five numbers, a word with digits and a path are no address.
    assert list(mac.addresses("1.2.3.4.5 b13729-mix /opt/python3.13/bin/python")) == []


def test_the_command_that_macos_would_stop_is_named():
    commands = ["true hello", "python install_manifest.py sidecar d transformers==5.13.1 | x"]
    text, stopped = mac.report(commands, LISTED)
    assert stopped and "| `http://5.13.0.1/` | phishing |" in text
    assert r"sidecar d transformers==5.13.1 \| x`" in text
    text, stopped = mac.report(["x transformers==5.15.1"], {"http://5.15.0.1/": "clean"})
    assert not stopped and "macOS would stop none of them" in text


def test_the_address_is_named_after_long_paths():
    command = f"timeout -k 5 60 /{'p' * 90}/python /{'s' * 90}/install_manifest.py sidecar /{'d' * 90} transformers==5.13.1 x"
    text, _ = mac.report([command], LISTED)
    assert "install_manifest.py sidecar" in text and "transformers==5.13.1 x`" in text


def test_an_address_the_tool_never_got_to_is_not_clean(monkeypatch):
    done = mac.subprocess.CompletedProcess([], -11, stdout = "clean\thttp://2.0.0.4/\n")
    monkeypatch.setattr(mac.subprocess, "run", lambda *_a, **_k: done)
    says = mac.look_up("tool", ["http://2.0.0.4/", "http://5.13.0.1/"])
    assert says == {"http://2.0.0.4/": "clean", "http://5.13.0.1/": "no answer"}


def test_a_half_written_last_line_does_not_lose_the_others(tmp_path):
    def line(*args):
        target = {"executable": {"path": "/bin/x"}}
        return json.dumps({"event": {"exec": {"args": list(args), "target": target}}})

    log = tmp_path / "exec.json"
    log.write_text("\n".join([line("a", "b==1.2.3"), line(), line("cut")[:40]]))
    assert list(mac.recorded(log)) == [["a", "b==1.2.3"], ["/bin/x"]]


def _run(monkeypatch, tmp_path, *, says, commands = ("curl -fsSL https://unsloth.ai/install.sh",), sees = (True, True), works = True):  # fmt: skip
    answers = iter(sees)
    control = {mac.LISTED: "phishing", mac.CLEAN: "clean"}
    recorder = type(
        "Recorder", (), {"sees": lambda _self: next(answers), "stop": lambda _self: None}
    )
    monkeypatch.setattr(mac, "Recorder", lambda _path: recorder())
    monkeypatch.setattr(mac, "install", lambda _times: works)
    monkeypatch.setattr(mac, "recorded", lambda _path: [command.split() for command in commands])
    monkeypatch.setattr(mac.subprocess, "run", lambda *_a, **_k: None)
    monkeypatch.setattr(mac.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        mac,
        "look_up",
        lambda _tool, urls: {url: {**control, **says}.get(url, "clean") for url in urls},
    )
    return mac.main(["--output-markdown", str(tmp_path / "s.md")])


PIN = ("curl -fsSL https://unsloth.ai/install.sh", "uv pip install transformers==5.13.1")


def test_a_listed_version_in_the_install_fails_the_check(monkeypatch, tmp_path, capsys):
    assert _run(monkeypatch, tmp_path, says = LISTED, commands = PIN) == 1
    assert "::error::macOS would stop the install" in capsys.readouterr().out
    assert "http://5.13.0.1/" in (tmp_path / "s.md").read_text()
    assert _run(monkeypatch, tmp_path, says = {}, commands = PIN) == 0


@pytest.mark.parametrize(
    "case",
    [
        {"says": {mac.LISTED: "clean"}},
        {"says": {mac.LISTED: "no answer"}},
        {"says": {}, "sees": (False,)},
        {"says": {}, "sees": (True, False)},
        {"says": {}, "works": False},
        {"says": {}, "commands": ("true",)},
        {"says": {"http://5.13.0.1/": "no answer"}, "commands": PIN},
        {
            "says": {"http://5.13.0.1/": "no answer"},
            "commands": (*PIN, *(f"x==1.2.{n}" for n in range(99))),
        },
    ],
)
def test_a_check_that_saw_nothing_does_not_pass(monkeypatch, tmp_path, case):
    assert _run(monkeypatch, tmp_path, **case) == 2


def test_it_runs_daily_and_beside_each_release_without_holding_it_back():
    folder = ROOT / ".github" / "workflows"
    check = yaml.safe_load((folder / "mac-install-command-check.yml").read_text(encoding = "utf-8"))
    assert check[True]["schedule"] and "workflow_call" in check[True]
    jobs = yaml.safe_load((folder / "release-desktop.yml").read_text(encoding = "utf-8"))["jobs"]
    job = jobs["mac-install-command"]
    assert job["uses"] == "./.github/workflows/mac-install-command-check.yml"
    assert "secrets" not in job
    for name, other in jobs.items():
        assert "mac-install-command" not in other.get("needs", []), name
        assert job["name"] not in json.dumps(other.get("steps", [])), name


def test_the_readme_still_shows_the_command_it_installs_with():
    readme = (ROOT / "README.md").read_text(encoding = "utf-8")
    assert mac.INSTALL in list(mac.shell_commands(readme))
