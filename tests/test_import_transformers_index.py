# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The names transformers finds by reading every model file at import are kept between starts, and read again when any
of those files changed. In fresh processes, on a small stand-in package and on the installed transformers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "unsloth" / "_import_transformers_index.py"

_SCRIPT = r"""
import importlib.util, json, sys, time
from pathlib import Path
index, how = sys.argv[1:3]
if how != "without":
    spec = importlib.util.spec_from_file_location("index", index)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.install()
    module.install()
import builtins
read = []
stock_open = builtins.open
def counting(path, *args, **kwargs):
    if "models" in Path(str(path)).parts and str(path).endswith(".py"):
        read.append(str(path))
    return stock_open(path, *args, **kwargs)
builtins.open = counting
import transformers
from transformers.utils import import_utils
models = Path(transformers.__file__).parent / "models"
plain = lambda found: [[sorted(k), [[m, sorted(n)] for m, n in v.items()]] for k, v in found.items()]
listed = import_utils.define_import_structure(models, prefix = "models")
assert import_utils.define_import_structure(models, prefix = "models") is listed
finders = sum(type(x).__name__ == "_Finder" for x in sys.meta_path)
print("RESULT " + json.dumps(dict(
    names = [plain(listed), plain(import_utils.define_import_structure(str(models / "__init__.py")))],
    read = len(read), finders = finders, public = sorted(dir(transformers)))))
"""


_SCAN = """
from functools import lru_cache
from pathlib import Path

@lru_cache
def define_import_structure(module_path, prefix = None):
    folder = Path(module_path)
    folder = folder.parent if folder.is_file() else folder
    found = {frozenset(): {}, frozenset({"torch"}): {}}
    for path in sorted(folder.glob("*/*_*.py")):
        names = {}
        with open(path, encoding = "utf-8") as file:
            exec(file.read(), names)
        backends = frozenset({"torch"} if path.name.startswith("modeling_") else ())
        name = f"{path.parent.name}.{path.stem}"
        found[backends][f"{prefix}.{name}" if prefix else name] = set(names["__all__"])
    return found
"""


@pytest.fixture
def package(tmp_path):
    """A small `transformers` whose scan returns what the real one does."""
    site = tmp_path / "site"
    models = site / "transformers" / "models"
    (site / "transformers" / "utils").mkdir(parents = True)
    (site / "transformers" / "utils" / "__init__.py").write_text("")
    (site / "transformers" / "utils" / "import_utils.py").write_text(_SCAN)
    (site / "transformers" / "__init__.py").write_text("")
    for model in ("one", "two"):
        (models / model).mkdir(parents = True)
        (models / model / f"configuration_{model}.py").write_text(f'__all__ = ["{model}Config"]\n')
        (models / model / f"modeling_{model}.py").write_text(
            f'__all__ = [\n    "{model}Model",\n    "{model}Head",\n]\n'
        )
    (models / "__init__.py").write_text("")
    return site, models


def _run(
    site,
    tmp_path,
    how = "with",
    cache = None,
    **env,
):
    cache = str(cache or tmp_path / "cache")
    env = dict(os.environ, PYTHONPATH = str(site), XDG_CACHE_HOME = cache, **env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(INDEX), how],
        env = env,
        cwd = tmp_path,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        timeout = 600,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    line = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT ") :])


def _stored(tmp_path):
    return list((tmp_path / "cache" / "unsloth" / "import_index").glob("*"))


def test_the_list_is_kept_and_a_changed_file_is_seen(package, tmp_path):
    site, models = package
    scan = _run(site, tmp_path, "without")
    assert scan["read"] == 8 and _stored(tmp_path) == []
    first = _run(site, tmp_path)
    second = _run(site, tmp_path)
    assert first["names"] == second["names"] == scan["names"]
    assert (first["read"], second["read"], first["finders"]) == (8, 0, 1)
    assert [x.suffix for x in _stored(tmp_path)] == [".json"]

    changed = models / "two" / "modeling_two.py"
    changed.write_text('__all__ = ["twoModel", "twoOther"]\n')
    assert (
        _run(site, tmp_path)["names"] == _run(site, tmp_path, "without")["names"] != scan["names"]
    )

    # Same size, only the modification time tells.
    before = changed.stat()
    changed.write_text('__all__ = ["twoModel", "twoOthex"]\n')
    os.utime(changed, ns = (before.st_atime_ns, before.st_mtime_ns + 1_000_000))
    assert "twoOthex" in json.dumps(_run(site, tmp_path)["names"])

    (models / "three").mkdir()
    (models / "three" / "configuration_three.py").write_text('__all__ = ["threeConfig"]\n')
    assert "threeConfig" in json.dumps(_run(site, tmp_path)["names"])
    assert _run(site, tmp_path)["read"] == 0
    assert len(_stored(tmp_path)) == 1


def test_a_bad_or_unwritable_store_and_the_switch_fall_back_to_the_scan(package, tmp_path):
    site, _ = package
    scan = _run(site, tmp_path)
    store = _stored(tmp_path)[0]
    for text in ("", "{", "[]", '{"signature": 1}'):
        store.write_text(text)
        found = _run(site, tmp_path)
        assert found["names"] == scan["names"] and found["read"] == 8
    assert _run(site, tmp_path)["read"] == 0
    off = _run(site, tmp_path, UNSLOTH_IMPORT_INDEX = "0")
    assert off["read"] == 8 and off["finders"] == 0 and off["names"] == scan["names"]
    # The folder cannot be made: its parent is a file.
    (tmp_path / "file").write_text("")
    blocked = _run(site, tmp_path, cache = tmp_path / "file")
    assert blocked["names"] == scan["names"] and blocked["read"] == 8


def test_the_installed_transformers_lists_the_same_names(tmp_path):
    site = os.environ.get("PYTHONPATH", "")
    scan = _run(site, tmp_path, "without")
    first, second = _run(site, tmp_path), _run(site, tmp_path)
    assert first == {**scan, "read": first["read"], "finders": 1}
    assert second["names"] == scan["names"] and second["public"] == scan["public"]
    assert second["read"] < scan["read"] / 20
