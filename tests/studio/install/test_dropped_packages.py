# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An update removes what older versions installed, and nothing that anybody else needs or added."""

import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studio"))

import install_manifest as im  # noqa: E402

LAST_PASS = 2_000_000_000.0
BEFORE, AFTER = LAST_PASS - 60, LAST_PASS + 60


@pytest.fixture
def venv(tmp_path, monkeypatch):
    """An environment of made-up packages; the requirement files are empty."""
    root = tmp_path / "venv"
    site = root / "site-packages"
    site.mkdir(parents = True)
    (root / im.SIDECAR_OWNED_MARKER).touch()
    files = tmp_path / "requirements"
    (files / "single-env").mkdir(parents = True)
    for name in im.TRACKED_REQUIREMENT_FILES:
        (files / name).touch()
    monkeypatch.setattr(im, "venv_root", lambda: root)
    monkeypatch.setattr(im, "_metadata_scan_paths", lambda: [str(site)])

    class Venv:
        requirements = files

        @staticmethod
        def add(
            name,
            *requires,
            installer = "uv",
            when = BEFORE,
        ):
            info = site / f"{name.replace('-', '_')}-1.0.dist-info"
            info.mkdir()
            lines = [f"Name: {name}", "Version: 1.0", *(f"Requires-Dist: {r}" for r in requires)]
            (info / "METADATA").write_text("Metadata-Version: 2.1\n" + "\n".join(lines) + "\n")
            (info / "INSTALLER").write_text(installer + "\n")
            (info / "RECORD").touch()
            os.utime(info / "RECORD", (when, when))
            return info

        @staticmethod
        def ask(last_pass = LAST_PASS):
            remove, settled = im.dropped_packages(last_pass and last_pass * 1000, files)
            return sorted(remove), set(settled)

    (files / "studio.txt").write_text("fastapi\n")
    Venv.add("fastapi")
    return Venv


def test_a_package_and_what_only_it_brought_are_removed(venv):
    venv.add("jiwer", "rapidfuzz>=3")
    venv.add("rapidfuzz")
    venv.add("torch")
    remove, settled = venv.ask()
    assert remove == ["jiwer", "rapidfuzz"]
    assert "scipy" in settled and not settled & {"jiwer", "rapidfuzz", "torch"}


def test_a_package_that_another_one_requires_stays(venv):
    venv.add("scipy")
    venv.add("open-spiel", "scipy>=1")
    assert venv.ask()[0] == []
    assert "scipy" not in venv.ask()[1], "asked again when open-spiel is gone"


def test_an_extra_counts_only_when_something_asks_for_it(venv):
    venv.add("joblib")
    venv.add("fsspec", 'joblib; extra == "all"')
    assert venv.ask()[0] == ["joblib"]
    venv.add("reader", "fsspec[all]")
    assert venv.ask()[0] == []


def test_what_a_package_installed_without_its_requirements_declares_does_not_count(venv):
    venv.add("scipy")
    venv.add("pyloudnorm", "scipy")
    (venv.requirements / "extras-no-deps.txt").write_text("pyloudnorm==1.0\n")
    assert venv.ask()[0] == ["scipy"]
    venv.add("hf-transfer")
    venv.add("mflux", "hf-transfer")
    assert venv.ask()[0] == ["hf-transfer", "scipy"]


def test_a_package_that_this_system_still_gets_stays(venv):
    venv.add("scipy")
    line = "scipy<2; sys_platform {} '" + sys.platform + "'\n"
    file = venv.requirements / "single-env" / "data-designer-deps.txt"
    file.write_text(line.format("=="))
    assert venv.ask()[0] == []
    file.write_text(line.format("!="))
    assert venv.ask()[0] == ["scipy"]


@pytest.mark.parametrize("how", [{"installer": "pip"}, {"when": AFTER}])
def test_what_the_user_or_the_chat_added_stays_for_good(venv, how):
    venv.add("scipy", **how)
    remove, settled = venv.ask()
    assert remove == [] and "scipy" in settled
    im.settle_dropped_packages(settled)
    assert venv.ask(AFTER + 60) == ([], set())


def test_a_package_from_a_folder_or_address_stays(venv):
    (venv.add("scipy") / "direct_url.json").write_text("{}")
    assert venv.ask()[0] == []


def test_a_removed_package_that_comes_back_is_left_alone(venv):
    im.settle_dropped_packages(["scipy"])
    im.settle_dropped_packages(["jiwer"])
    assert im.settled_dropped_packages() == {"jiwer", "scipy"}
    venv.add("scipy")
    assert venv.ask()[0] == []


def test_nothing_is_removed_without_a_finished_pass_before(venv):
    venv.add("scipy")
    remove, settled = venv.ask(None)
    assert remove == [] and "scipy" not in settled


def test_an_environment_that_is_not_ours_is_not_touched(venv):
    venv.add("scipy")
    (im.venv_root() / im.SIDECAR_OWNED_MARKER).unlink()
    assert venv.ask() == ([], set())


def test_the_names_are_spelled_as_the_metadata_index_spells_them():
    assert [im._canonical(name) for name in im.DROPPED_PACKAGES] == list(im.DROPPED_PACKAGES)
    assert set(im.NO_DEPS_REQUIREMENT_FILES) <= set(im.TRACKED_REQUIREMENT_FILES)


@pytest.fixture
def stack(monkeypatch):
    import install_python_stack as stack
    monkeypatch.setattr(stack, "_PASS_UNCONTENDED", True)
    return stack


def test_the_pass_removes_reports_and_remembers(venv, stack, monkeypatch, capsys):
    venv.add("jiwer")
    venv.add("mammoth")
    asked = []
    monkeypatch.setattr(stack, "REQ_ROOT", venv.requirements)
    monkeypatch.setattr(
        stack, "_uninstall_distribution", lambda name: asked.append(name) or name == "jiwer"
    )
    stack._remove_dropped_packages(LAST_PASS * 1000)
    assert sorted(asked) == ["jiwer", "mammoth"]
    said = capsys.readouterr().out
    assert "jiwer" in said and "mammoth" not in said
    settled = im.settled_dropped_packages()
    assert "jiwer" in settled and "mammoth" not in settled, "a failed one is tried next time"


def test_a_failure_never_reaches_the_user(venv, stack, monkeypatch, capsys):
    monkeypatch.setattr(stack.install_manifest, "dropped_packages", lambda *a: 1 / 0)
    stack._remove_dropped_packages(LAST_PASS * 1000)
    assert capsys.readouterr().out == ""


def test_the_time_of_the_last_pass_is_read_from_either_copy(venv, stack):
    assert stack._last_pass_end_ms() is None
    im.previous_manifest_path().write_text('{"completed_at_ms": 7}')
    assert stack._last_pass_end_ms() == 7


def test_mflux_is_still_installed_without_its_requirements():
    source = (REPO / "studio" / "install_python_stack.py").read_text(encoding = "utf-8")
    call = source[source.index("def _install_mlx_diffusion_engine") :]
    assert '"--no-deps"' in call[: call.index("except SystemExit")]


def test_an_extra_that_only_an_unused_extra_asks_for_does_not_count(venv):
    venv.add("markdown2")
    venv.add("fastmcp-slim", 'markdown2>=1; extra == "openai"', 'mcp; extra == "server"')
    venv.add("fastmcp", "fastmcp-slim[server]", 'fastmcp-slim[openai]; extra == "openai"')
    assert venv.ask()[0] == ["markdown2"]
    venv.add("agent", "fastmcp[openai]")
    assert venv.ask()[0] == []


def test_no_requirement_file_asks_for_an_extra():
    """dropped_packages reads names from these files, not extras."""
    from packaging.requirements import Requirement

    root = REPO / "studio" / "backend" / "requirements"
    for file in im.TRACKED_REQUIREMENT_FILES:
        for line in (root / file).read_text(encoding = "utf-8").splitlines():
            text = line.split("#", 1)[0].strip()
            if text and not text.startswith("-"):
                assert not Requirement(text).extras, (file, text)


def test_a_package_somebody_added_long_ago_stays(venv):
    venv.add("scipy", when = BEFORE - 7 * 86400)
    venv.add("jiwer", when = BEFORE - 60)
    remove, settled = venv.ask()
    assert remove == ["jiwer"] and "scipy" in settled


def test_an_update_of_an_update_changes_nothing(venv):
    info = venv.add("jiwer")
    remove, settled = venv.ask()
    assert remove == ["jiwer"]
    for path in info.iterdir():
        path.unlink()
    info.rmdir()
    im.settle_dropped_packages([*settled, *remove])
    record = im.venv_root() / im.DROPPED_PACKAGES_RECORD
    before = record.read_bytes()
    for _ in range(2):
        assert venv.ask() == ([], set())
        im.settle_dropped_packages([])
    assert record.read_bytes() == before
