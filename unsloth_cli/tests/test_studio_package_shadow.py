# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An install broken by an `update --local` from before #25350: the bare site-packages/studio must not hide the checkout."""

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _run(tmp_path, code, *, leftovers):
    """Run *code* the way an editable install does: site-packages is searched before the checkout's finder."""
    site = tmp_path / "site-packages"
    site.mkdir()
    if leftovers:
        validator = site / "studio" / "backend" / "core" / "data_recipe" / "oxc-validator"
        (validator / "node_modules" / "oxc-parser").mkdir(parents = True)
    prelude = f"""
import importlib.util, sys
from importlib.machinery import PathFinder
from pathlib import Path

REPO = {str(REPO)!r}
sys.path = [p for p in sys.path if p not in ("", REPO)]
sys.path.insert(0, {str(site)!r})


class EditableFinder:
    @classmethod
    def find_spec(cls, name, path = None, target = None):
        if name in ("studio", "unsloth_cli"):
            return PathFinder.find_spec(name, [REPO])


class PathFinderWithoutRelease(PathFinder):
    # A released unsloth on the machine running the tests must not take part.
    @classmethod
    def find_spec(cls, name, path = None, target = None):
        if path is None and name in ("studio", "unsloth_cli"):
            path = [p for p in sys.path if p == {str(site)!r} or not (Path(p) / name / "__init__.py").is_file()]
        return super().find_spec(name, path, target)


sys.meta_path = [PathFinderWithoutRelease if f is PathFinder else f for f in sys.meta_path]
sys.meta_path.append(EditableFinder)
"""
    return subprocess.run(
        [sys.executable, "-I", "-c", prelude + code],
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 120,
    )


def test_the_leftovers_hide_the_checkout_without_the_cli(tmp_path):
    # Guards the two tests below: if Python stopped behaving this way they would prove nothing.
    result = _run(tmp_path, "import studio.backend.utils", leftovers = True)
    assert "No module named 'studio.backend.utils'" in result.stderr


@pytest.mark.parametrize("leftovers", [True, False], ids = ["leftovers", "clean"])
def test_every_command_module_loads_from_the_checkout(tmp_path, leftovers):
    code = """
from pathlib import Path
import unsloth_cli
import unsloth_cli.commands.start
import studio.backend.utils.pid_records as records
assert Path(records.__file__).is_relative_to(REPO), records.__file__
print("LOADED")
"""
    result = _run(tmp_path, code, leftovers = leftovers)
    assert result.returncode == 0, result.stderr
    assert "LOADED" in result.stdout


def test_a_complete_installed_studio_is_left_alone(tmp_path):
    installed = tmp_path / "site-packages" / "studio"
    code = f"""
import importlib, os
os.makedirs({str(installed)!r}, exist_ok = True)
open(os.path.join({str(installed)!r}, "__init__.py"), "w").close()
importlib.invalidate_caches()
spec = importlib.util.spec_from_file_location("sp", REPO + "/unsloth_cli/_studio_package.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.use_own_studio_package() is False
import studio
assert studio.__file__.startswith({str(installed)!r}), studio.__file__
print("KEPT")
"""
    result = _run(tmp_path, code, leftovers = False)
    assert result.returncode == 0, result.stderr
    assert "KEPT" in result.stdout
