# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""`unsloth studio update --local` over a released install: setup's npm files must not hide the checkout."""

import os
import subprocess
import sys
import venv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NPM_FILE = "backend/core/data_recipe/oxc-validator/node_modules/x/index.js"

# An editable install is found by a finder that setuptools puts behind Python's own.
EDITABLE = """
import importlib.util, sys
class Finder:
    @staticmethod
    def find_spec(name, path = None, target = None):
        if name == "studio":
            return importlib.util.spec_from_file_location(name, {init!r}, submodule_search_locations = [{folder!r}])
sys.meta_path.append(Finder)
"""
WHERE = "import studio.backend.utils as u; print(u.WHERE)"
OVERLAY = """
import sys
sys.path.insert(0, sys.argv[1])
import install_python_stack as ips
ips._step = lambda *a, **k: None
def failed(*a, **k): raise SystemExit(1)
ok = sys.argv[2] == "ok"
ips.pip_install = (lambda *a, **k: None) if ok else failed
ips.pip_install_try = lambda *a, **k: ok
sys.exit(not ips._overlay_local_core_package(sys.argv[3], "checkout", strict = sys.argv[4] == "strict"))
"""


def _package(folder, where):
    for part in ("", "backend", "backend/utils"):
        (folder / part).mkdir(parents = True, exist_ok = True)
        (folder / part / "__init__.py").write_text(f"WHERE = {where!r}\n")


def _npm_files(studio):
    (studio / NPM_FILE).parent.mkdir(parents = True, exist_ok = True)
    (studio / NPM_FILE).write_text("")


def _link(link, target):
    if os.name == "nt":  # a junction needs no privilege
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory = True)


class _Env:
    """Studio's environment after the released package was replaced by an editable checkout."""

    def __init__(self, tmp_path):
        self.cwd = tmp_path
        venv.create(tmp_path / "env", with_pip = False)
        self.python = tmp_path / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        site = self.run("import sysconfig; print(sysconfig.get_path('purelib'))").stdout.strip()
        self.studio = Path(site) / "studio"
        self.checkout = tmp_path / "checkout" / "studio"
        _package(self.checkout, "checkout")
        _npm_files(self.studio)

    def run(self, code, *args):
        clean = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        return subprocess.run(
            [str(self.python), "-c", code, *args],
            env = clean,
            cwd = self.cwd,
            capture_output = True,
            text = True,
        )

    def overlay(
        self,
        result = "ok",
        name = "unsloth",
        strict = "strict",
    ):
        return self.run(OVERLAY, str(ROOT / "studio"), result, name, strict)

    def where(self, editable = True):
        code = EDITABLE.format(init = str(self.checkout / "__init__.py"), folder = str(self.checkout))
        done = self.run((code if editable else "") + WHERE)
        return done.stdout.strip() or done.stderr.strip().splitlines()[-1]


@pytest.fixture
def env(tmp_path):
    return _Env(tmp_path)


@pytest.mark.parametrize("strict", ["strict", "repair"])
def test_the_checkout_is_found_again_and_so_is_a_release_after_it(env, strict):
    assert env.where() == "ModuleNotFoundError: No module named 'studio.backend.utils'"
    done = env.overlay(strict = strict)
    assert done.returncode == 0, done.stderr
    assert not env.studio.exists() and env.where() == "checkout"
    assert env.overlay(strict = strict).returncode == 0 and env.where() == "checkout"
    # Back to the released package: its files, then setup's npm files in it.
    _package(env.studio, "release")
    _npm_files(env.studio)
    assert env.where(editable = False) == "release"
    # And to the checkout once more.
    for file in env.studio.rglob("__init__.py"):
        file.unlink()
    assert env.overlay(strict = strict).returncode == 0 and env.where() == "checkout"


@pytest.mark.parametrize("strict", ["strict", "repair"])
def test_a_failed_overlay_removes_nothing(env, strict):
    assert env.overlay("failed", strict = strict).returncode == 1
    assert (env.studio / NPM_FILE).is_file()


def test_another_package_removes_nothing(env):
    assert env.overlay(name = "unsloth-zoo").returncode == 0
    assert (env.studio / NPM_FILE).is_file()


def test_a_real_package_stays(env):
    _package(env.studio, "release")
    assert env.overlay().returncode == 0
    assert (env.studio / NPM_FILE).is_file() and env.where() == "release"


@pytest.mark.parametrize("record", [f"studio/{NPM_FILE},,\n".encode(), b"\xff"])
def test_files_that_another_distribution_may_own_stay(env, record):
    info = env.studio.parent / "other-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: other\nVersion: 1.0\n")
    (info / "RECORD").write_bytes(record)
    assert env.overlay().returncode == 0
    assert (env.studio / NPM_FILE).is_file()


def test_a_link_and_what_it_points_to_stay(env, tmp_path):
    env.studio.rename(tmp_path / "elsewhere")
    _link(env.studio, tmp_path / "elsewhere")
    assert env.overlay().returncode == 0
    assert os.path.lexists(env.studio) and (tmp_path / "elsewhere" / NPM_FILE).is_file()


def test_a_link_inside_the_leftover_is_not_followed(env, tmp_path):
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "file").write_text("")
    _link(env.studio / "link", tmp_path / "mine")
    assert env.overlay().returncode == 0
    assert not env.studio.exists() and (tmp_path / "mine" / "file").is_file()


def test_outside_an_environment_nothing_is_removed(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "studio"))
    import install_python_stack as ips

    (tmp_path / "studio").mkdir()
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    monkeypatch.setattr(ips.sysconfig, "get_path", lambda name: str(tmp_path))
    ips._remove_leftover_studio_package()
    assert (tmp_path / "studio").is_dir()
