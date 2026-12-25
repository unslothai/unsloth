# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studio"))

import install_manifest as im  # noqa: E402

LAST_PASS = 2_000_000_000.0
BEFORE, AFTER = LAST_PASS - 600, LAST_PASS + 600
STUDIO = ("fastapi", "uvicorn", "pydantic", "pandas", "jinja2", "httpx")


@pytest.fixture
def venv(tmp_path, monkeypatch):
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
            (site / f"{name}.pyd").touch()
            (info / "RECORD").write_text(f"{name}.pyd,,\n")
            os.utime(info / "RECORD", (when, when))
            return info

        @staticmethod
        def ask(last_pass = LAST_PASS):
            remove, settled = im.dropped_packages(last_pass and last_pass * 1000, files)
            return sorted(remove), set(settled)

    (files / "studio.txt").write_text("\n".join(STUDIO))
    for number, name in enumerate(STUDIO):
        Venv.add(name, when = BEFORE + (-1 if number < 3 else 1))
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
    venv.add("mammoth", "cobble")
    venv.add("cobble")
    asked = []
    monkeypatch.setattr(stack, "REQ_ROOT", venv.requirements)
    monkeypatch.setattr(
        stack, "_uninstall_distribution", lambda name: asked.append(name) or name == "jiwer"
    )
    stack._remove_dropped_packages(LAST_PASS * 1000)
    assert asked == ["jiwer", "mammoth"], "cobble stays, because mammoth does"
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
    from packaging.requirements import Requirement
    root = REPO / "studio" / "backend" / "requirements"
    for file in im.TRACKED_REQUIREMENT_FILES:
        for line in (root / file).read_text(encoding = "utf-8").splitlines():
            text = line.split("#", 1)[0].strip()
            if text and not text.startswith("-"):
                assert not Requirement(text).extras, (file, text)


def test_a_package_somebody_added_long_ago_stays(venv):
    venv.add("scipy", when = BEFORE - 7 * 86400)
    venv.add("jiwer")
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


@pytest.mark.parametrize("seconds", [-30, 30])
def test_a_package_added_right_after_an_install_or_right_before_an_update_stays(venv, seconds):
    venv.add("scipy", when = BEFORE + seconds)
    remove, settled = venv.ask()
    assert remove == [] and "scipy" in settled


def test_an_upgrade_by_the_user_that_moved_some_of_studios_packages_stays(venv):
    day = BEFORE - 86400
    moved = ("requests", "urllib3", "rich", "pygments")
    with (venv.requirements / "studio.txt").open("a") as file:
        file.write("\n" + "\n".join(moved))
    for number, name in enumerate(moved):
        venv.add(name, when = day + (-1 if number < 2 else 1))
    venv.add("librosa", when = day)
    assert venv.ask()[0] == []


def test_two_records_of_a_package_are_not_studios(venv, monkeypatch):
    venv.add("scipy", installer = "pip")
    venv.add("jiwer")
    other = venv.add("scipy-again")
    (other / "METADATA").write_text("Metadata-Version: 2.1\nName: scipy\nVersion: 2.0\n")
    assert venv.ask()[0] == ["jiwer"]


def test_an_extra_that_the_user_asked_for_keeps_its_packages(venv):
    venv.add("mammoth", "cobble")
    venv.add("cobble")
    venv.add("jiwer")
    venv.add("lxml")
    lines = [f'{name}; extra == "docx"' for name in ("mammoth", "lxml")]
    venv.add("markitdown", *lines, 'markitdown[docx]; extra == "all"', when = AFTER)
    assert venv.ask()[0] == ["jiwer"]


def test_an_extra_that_is_not_all_there_or_of_a_package_of_studios_keeps_nothing(venv):
    lines = ('mammoth; extra == "docx"', 'lxml; extra == "docx"')
    venv.add("mammoth")
    info = venv.add("markitdown", *lines, when = AFTER)
    assert venv.ask()[0] == ["mammoth"], "lxml is not there"
    venv.add("lxml")
    assert venv.ask()[0] == []
    os.utime(info / "RECORD", (BEFORE, BEFORE))
    assert venv.ask()[0] == ["mammoth"], "Studio installed markitdown, and without the extra"


def test_a_package_in_use_stays_whole_with_what_it_requires(venv, monkeypatch):
    venv.add("scikit-learn", "scipy", "joblib")
    venv.add("scipy")
    venv.add("joblib")
    venv.add("jiwer")
    in_use = ["scikit-learn.pyd"]

    def open_file(path, *args, **kwargs):
        if Path(path).name in in_use:
            raise PermissionError(13, "in use")
        return open(path, *args, **kwargs)

    monkeypatch.setattr(im.sys, "platform", "win32")
    monkeypatch.setattr(im, "open", open_file, raising = False)
    remove, settled = venv.ask()
    assert remove == ["jiwer"]
    assert not settled & {"scikit-learn", "scipy", "joblib"}, "asked again by the next update"
    in_use.clear()
    assert venv.ask()[0] == ["jiwer", "joblib", "scikit-learn", "scipy"]


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason = "needs a folder that this user may not change"
)
def test_a_package_in_a_folder_that_may_not_be_changed_stays_whole(venv):
    info = venv.add("jiwer")
    folder = info.parent / "jiwer"
    folder.mkdir()
    (folder / "a.py").touch()
    (info / "RECORD").write_text("jiwer/a.py,,\n")
    os.utime(info / "RECORD", (BEFORE, BEFORE))
    folder.chmod(0o555)
    try:
        assert venv.ask()[0] == []
    finally:
        folder.chmod(0o755)
    assert venv.ask()[0] == ["jiwer"]


@pytest.mark.skipif(os.name == "nt" or not shutil.which("uv"), reason = "needs uv and links")
def test_a_package_whose_folder_is_linked_to_another_environment_stays(tmp_path, monkeypatch):
    """docker/Dockerfile.studio links Studio's nvidia/*/lib to the notebooks' environment."""
    wheel = tmp_path / "jiwer-1.0-py3-none-any.whl"
    library, info = "nvidia/npp/lib/libnppc.so.12", "jiwer-1.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(library, "library")
        archive.writestr(f"{info}/METADATA", "Metadata-Version: 2.1\nName: jiwer\nVersion: 1.0\n")
        archive.writestr(
            f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        archive.writestr(
            f"{info}/RECORD", f"{library},,\n{info}/METADATA,,\n{info}/WHEEL,,\n{info}/RECORD,,\n"
        )

    def uv(*command, check = True):
        subprocess.run(["uv", *map(str, command)], check = check, capture_output = True)

    def environment(name):
        uv("venv", "--python", sys.executable, tmp_path / name)
        python = tmp_path / name / "bin" / "python"
        uv("pip", "install", "--offline", "--no-deps", "--python", python, wheel)
        (site,) = (tmp_path / name / "lib").glob("python*/site-packages")
        return python, site

    _, notebooks = environment("notebooks")
    python, studio = environment("studio")
    # Studio's own folder under another name, as a home that is itself a link.
    (tmp_path / "home").symlink_to(tmp_path / "studio")
    monkeypatch.setattr(im, "venv_root", lambda: tmp_path / "home")
    monkeypatch.setattr(im, "_metadata_scan_paths", lambda: [str(studio)])
    assert not im._unsafe_to_remove("jiwer")

    folder = studio / "nvidia/npp/lib"
    shutil.rmtree(folder)
    folder.symlink_to(notebooks / "nvidia/npp/lib")
    assert im._unsafe_to_remove("jiwer")
    # Why: uv deletes the other environment's library, then fails on the link and leaves half a package.
    assert (notebooks / library).is_file()
    uv("pip", "uninstall", "--python", python, "jiwer", check = False)
    assert not (notebooks / library).exists(), "uv no longer follows links: the guard can go"


def test_a_package_comes_before_what_it_requires(venv):
    venv.add("cobble")
    venv.add("scikit-learn", "scipy")
    venv.add("scipy")
    venv.add("mammoth", "cobble")
    names, _ = im.dropped_packages(LAST_PASS * 1000, venv.requirements)
    assert names.index("scikit-learn") < names.index("scipy")
    assert names.index("mammoth") < names.index("cobble")


def test_an_installer_that_replaces_itself_hands_the_time_on(venv, stack, monkeypatch):
    started = []

    class Done:
        returncode = 0

    monkeypatch.setattr(stack.subprocess, "run", lambda *a, env, **k: started.append(env) or Done)
    monkeypatch.setattr(stack, "_LAST_PASS_MS", 7.0)
    stack._rerun_replaced_installer()
    monkeypatch.setattr(stack.os, "environ", started[0])
    assert stack._last_pass_end_ms() == 7.0
    del started[0][stack._LAST_PASS_ENV]
    assert stack._last_pass_end_ms() is None, "an older installer started this one"
    started[0][stack._LAST_PASS_ENV] = str(None)
    assert stack._last_pass_end_ms() is None, "a first installation"
