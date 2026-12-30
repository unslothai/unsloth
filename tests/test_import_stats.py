# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import importlib.machinery
import importlib.util
import inspect
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

UNSLOTH = Path(__file__).resolve().parents[1] / "unsloth"


@pytest.fixture
def stats(monkeypatch):
    package = types.ModuleType("_unsloth_import_stats_test")
    package.__path__ = [str(UNSLOTH)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    module = importlib.import_module(f"{package.__name__}._import_stats")
    external = sys.modules["_frozen_importlib_external"]
    original, finders = external._path_stat, list(sys.meta_path)
    yield module
    external._path_stat = original
    sys.meta_path[:] = finders
    for name in [x for x in sys.modules if x.startswith(package.__name__)]:
        del sys.modules[name]


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A site-packages folder with a package of ten modules, and the paths importlib asks the disk for."""
    folder = tmp_path / "site-packages"
    package = folder / "stat_probe"
    package.mkdir(parents = True)
    (package / "__init__.py").write_text("")
    for index in range(10):
        (package / f"m{index}.py").write_text(f"VALUE = {index}\n")
    external, asked = sys.modules["_frozen_importlib_external"], []
    real = external._path_stat
    monkeypatch.setattr(external, "_path_stat", lambda path: asked.append(str(path)) or real(path))
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    yield types.SimpleNamespace(package = package, asked = asked)
    for name in [x for x in sys.modules if x.startswith("stat_probe")]:
        del sys.modules[name]


def _import_ten(site):
    del site.asked[:]
    values = [importlib.import_module(f"stat_probe.m{index}").VALUE for index in range(10)]
    assert values == list(range(10))
    return sum(str(site.package) in x for x in site.asked)


def test_a_module_costs_one_stat_instead_of_three(stats, site):
    importlib.import_module("stat_probe")
    stock = _import_ten(site)
    for name in [x for x in sys.modules if x.startswith("stat_probe")]:
        del sys.modules[name]
    token = stats.install()
    importlib.import_module("stat_probe")
    fewer = _import_ten(site)
    stats.uninstall(token)
    assert stock >= 30 and fewer <= 12, (stock, fewer)


def test_a_compiled_package_is_found_and_a_plain_one_asked_once(stats, site):
    suffix = importlib.machinery.EXTENSION_SUFFIXES[-1]
    compiled = site.package.parent / "stat_compiled"
    compiled.mkdir()
    (compiled / f"__init__{suffix}").write_bytes(b"")
    token = stats.install()
    del site.asked[:]
    assert importlib.util.find_spec("stat_compiled").origin.endswith(suffix)
    assert importlib.util.find_spec("stat_probe").origin.endswith("__init__.py")
    assert not [x for x in site.asked if x.endswith(suffix) and "stat_probe" in x]
    with pytest.raises(FileNotFoundError):
        sys.modules["_frozen_importlib_external"]._path_stat(
            os.path.join(str(site.package), f"__init__{suffix}")
        )
    stats.uninstall(token)


def test_a_package_installed_meanwhile_is_found(stats, site):
    token = stats.install()
    importlib.import_module("stat_probe.m0")
    assert importlib.util.find_spec("stat_probe.late") is None
    (site.package / "late.py").write_text("VALUE = 'late'\n")
    importlib.invalidate_caches()
    assert importlib.import_module("stat_probe.late").VALUE == "late"
    stats.uninstall(token)


def test_folders_outside_the_installed_packages_are_read_again(stats, tmp_path, monkeypatch):
    # The working folder: compiled models are written and imported there.
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.syspath_prepend(str(work))
    token = stats.install()
    assert importlib.util.find_spec("stat_written_now") is None
    (work / "stat_written_now.py").write_text("VALUE = 1\n")
    os.utime(work, ns = (1, 1))
    assert importlib.util.find_spec("stat_written_now") is not None
    (work / "stat_written_now.py").write_text("VALUE = 22\n")
    asked = sys.modules["_frozen_importlib_external"]._path_stat
    assert asked(str(work / "stat_written_now.py")).st_size == len("VALUE = 22\n")
    stats.uninstall(token)


def test_the_stock_function_is_back_at_the_end_and_after_a_failed_import(stats, monkeypatch):
    external = sys.modules["_frozen_importlib_external"]
    stock = external._path_stat
    token = stats.install()
    assert external._path_stat is token is not stock
    assert stats.install() is None  # nested: the outer one stays
    stats.uninstall(None)
    assert external._path_stat is token
    stats.uninstall(token)
    assert external._path_stat is stock
    owner = types.ModuleType("_unsloth_import_that_fails")
    monkeypatch.setitem(sys.modules, owner.__name__, owner)
    stats.install(owner)
    monkeypatch.delitem(sys.modules, owner.__name__)
    external._path_stat(str(UNSLOTH))
    assert external._path_stat is stock


def _utils():
    utils = types.ModuleType("torch._library.utils")
    exec(
        "import inspect, sys\n"
        "def get_source(stacklevel: int) -> str:\n"
        "    frame = inspect.getframeinfo(sys._getframe(stacklevel))\n"
        "    source = f'{frame.filename}:{frame.lineno}'\n"
        "    return source\n",
        vars(utils),
    )
    return utils


def test_operators_keep_their_source_without_a_walk_over_all_modules(stats, monkeypatch):
    utils = _utils()
    stock = utils.get_source
    stats._cheap_op_source(utils)
    assert utils.get_source is not stock
    both = lambda: (stock(2), utils.get_source(2))
    here, cheap = both()
    assert here == cheap and here.startswith(__file__)
    nowhere = {"both": both}
    exec("pair = both()", nowhere)
    assert nowhere["pair"][0] == nowhere["pair"][1]
    monkeypatch.setattr(inspect, "modulesbyfile", {})
    monkeypatch.setattr(inspect, "_filesbymodname", {})
    utils.get_source(1)
    assert len(inspect._filesbymodname) == 0
    assert inspect.getmodule(sys._getframe()) is sys.modules[__name__]
    assert len(inspect._filesbymodname) == 0


def test_another_get_source_is_left_alone(stats):
    utils = types.ModuleType("torch._library.utils")
    utils.get_source = other = lambda stacklevel, more = 0: "elsewhere"
    stats._cheap_op_source(utils)
    assert utils.get_source is other


def test_both_finders_are_installed_side_by_side(stats, monkeypatch):
    index = sys.modules[stats.run_after_import.__module__]
    wanted = {index._TARGET, stats._TORCH_UTILS}
    for name in wanted:
        monkeypatch.delitem(sys.modules, name, raising = False)
    monkeypatch.setattr(sys, "meta_path", [])
    stats.uninstall(stats.install())
    index.install()
    index.install()
    assert {x.target for x in sys.meta_path} == wanted and len(sys.meta_path) == 2


def test_the_installed_torch_is_recognised():
    pytest.importorskip("torch")
    code = (
        "import importlib, sys, types\n"
        "package = types.ModuleType('u'); package.__path__ = [sys.argv[1]]; sys.modules['u'] = package\n"
        "stats = importlib.import_module('u._import_stats'); token = stats.install()\n"
        "import torch\n"
        "assert torch._library.utils.get_source is stats._get_source\n"
        "stats.uninstall(token)\n"
        "torch.library.define('unsloth_probe::op', '(Tensor x) -> Tensor')\n"
        "torch.library.register_fake('unsloth_probe::op', lambda x: x)\n"
        "print(torch._library.simple_registry.singleton.find('unsloth_probe::op').fake_impl.kernel.source)\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, str(UNSLOTH)],
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    assert run.stdout.strip().endswith("<string>:8")
