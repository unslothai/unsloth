# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import ast
import importlib.metadata as metadata
import importlib.util
import os
import pathlib
import subprocess
import sys
import textwrap
import threading
import time

import pytest

_UNSLOTH = pathlib.Path(__file__).resolve().parents[1] / "unsloth"
_REPO = _UNSLOTH.parent

pytestmark = pytest.mark.skipif(
    not hasattr(metadata, "packages_distributions"),
    reason = "importlib.metadata.packages_distributions needs Python 3.10",
)


def _load(name = "_unsloth_import_metadata_cache_under_test"):
    spec = importlib.util.spec_from_file_location(name, _UNSLOTH / "_import_metadata_cache.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cache_module():
    original = metadata.packages_distributions
    module = _load()
    try:
        yield module
    finally:
        metadata.packages_distributions = original


@pytest.fixture
def counted(monkeypatch):
    """Must be installed before the cache so the cache wraps it."""
    real = metadata.packages_distributions
    calls = []

    def scan():
        calls.append(1)
        return real()

    monkeypatch.setattr(metadata, "packages_distributions", scan)
    return calls


def _write_dist(site, name, top_level):
    dist_info = site / f"{name}-1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    (dist_info / "top_level.txt").write_text(top_level + "\n")


def _bump_mtime(path):
    # Some filesystems keep coarse mtimes; force a visible change.
    stat = os.stat(path)
    os.utime(path, ns = (stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))


def test_repeat_call_reuses_the_scan_and_matches_it(cache_module, counted):
    token = cache_module.install()
    first = metadata.packages_distributions()
    second = metadata.packages_distributions()
    assert len(counted) == 1
    cache_module.uninstall(token)
    reference = metadata.packages_distributions()
    assert first == second == reference
    assert list(first) == list(second) == list(reference)


def test_the_cheap_scan_answers_as_python_does(cache_module, tmp_path, monkeypatch):
    if not hasattr(metadata, "_top_level_inferred"):
        pytest.skip(reason = "Python 3.10 reads top_level.txt only, so nothing is inferred")
    site = tmp_path / "site"
    site.mkdir()
    _write_dist(site, "declared", "declared_a\ndeclared_b")

    def inferred(
        name,
        files,
        on_disk,
        header = "Name: {}\n",
    ):
        info = f"{name}-1.0.dist-info"
        for file in [*on_disk, f"{info}/METADATA"]:
            (site / file).parent.mkdir(parents = True, exist_ok = True)
            (site / file).write_text("")
        (site / info / "METADATA").write_text(
            f"Metadata-Version: 2.1\n{header.format(name)}Version: 1.0\n\nName: body\n"
        )
        if files is not None:
            (site / info / "RECORD").write_text(
                "".join(f"{x},,\n" for x in [*files, f"{info}/METADATA"])
            )

    many = [f"many/m{index}.py" for index in range(200)]
    inferred("many", many, many)
    inferred(
        "single", ["single_file.py", "ext.cpython-313-x86_64-linux-gnu.so"], ["single_file.py"]
    )
    inferred("missing", ["gone/a.py", "gone/b.py", "half/a.py", "half/b.py"], ["half/b.py"])
    inferred(
        "odd",
        [
            "odd/data.json",
            "../../bin/odd",
            '"with,comma/x.py"',
            "a.b/c.py",
            "./dot_a/x.py",
            "./dot_b/x.py",
        ],
        ["odd/data.json", "with,comma/x.py", "a.b/c.py", "dot_a/x.py", "dot_b/x.py"],
    )
    inferred("no-record", None, ["no_record/a.py"])
    inferred("shouting", ["shout/a.py"], ["shout/a.py"], header = "NAME:   {}\n")
    inferred("folded", ["folded/a.py"], ["folded/a.py"], header = "Name:\n {}\n")
    monkeypatch.setattr(sys, "path", [str(site)])
    metadata.MetadataPathFinder.invalidate_caches()
    stock = metadata.packages_distributions()
    looked = []
    real = pathlib.Path.exists
    monkeypatch.setattr(
        pathlib.Path, "exists", lambda path, **k: looked.append(path) or real(path, **k)
    )
    token = cache_module.install()
    assert metadata.packages_distributions() == stock
    cache_module.uninstall(token)
    assert {"declared_a", "many", "single_file", "half", "shout", "dot_a", "dot_b"} <= set(stock)
    skips = sys.version_info >= (3, 12)
    assert ("gone" in stock) is not skips
    assert sum("many" in x.parts for x in looked) == skips, "one file stands for its folder"


def test_callers_get_independent_copies(cache_module, counted):
    cache_module.install()
    first = metadata.packages_distributions()
    key = next(iter(first))
    first[key].append("mutated")
    first["__unsloth_injected__"] = ["x"]
    second = metadata.packages_distributions()
    assert "mutated" not in second[key]
    assert "__unsloth_injected__" not in second
    assert len(counted) == 1


def test_new_distribution_on_sys_path_is_seen(cache_module, counted, tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    monkeypatch.syspath_prepend(str(site))
    cache_module.install()
    assert "unsloth_cache_probe_pkg" not in metadata.packages_distributions()
    _write_dist(site, "unsloth-cache-probe", "unsloth_cache_probe_pkg")
    _bump_mtime(site)
    after = metadata.packages_distributions()
    assert after["unsloth_cache_probe_pkg"] == ["unsloth-cache-probe"]
    assert len(counted) == 2


def test_removed_distribution_is_dropped(cache_module, counted, tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    _write_dist(site, "unsloth-cache-gone", "unsloth_cache_gone_pkg")
    monkeypatch.syspath_prepend(str(site))
    cache_module.install()
    assert "unsloth_cache_gone_pkg" in metadata.packages_distributions()
    for child in (site / "unsloth-cache-gone-1.0.dist-info").iterdir():
        child.unlink()
    (site / "unsloth-cache-gone-1.0.dist-info").rmdir()
    _bump_mtime(site)
    assert "unsloth_cache_gone_pkg" not in metadata.packages_distributions()
    assert len(counted) == 2


def test_sys_path_change_rescans(cache_module, counted, tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    _write_dist(site, "unsloth-cache-late", "unsloth_cache_late_pkg")
    cache_module.install()
    assert "unsloth_cache_late_pkg" not in metadata.packages_distributions()
    monkeypatch.syspath_prepend(str(site))
    assert metadata.packages_distributions()["unsloth_cache_late_pkg"] == ["unsloth-cache-late"]
    assert len(counted) == 2


def test_new_distribution_finder_rescans(cache_module, counted, monkeypatch):
    class Finder:
        def find_spec(self, *args, **kwargs):
            return None

        def find_distributions(self, context = None):
            return iter(())

    cache_module.install()
    metadata.packages_distributions()
    monkeypatch.setattr(sys, "meta_path", sys.meta_path + [Finder()])
    metadata.packages_distributions()
    assert len(counted) == 2


def test_a_plain_import_hook_does_not_rescan(cache_module, counted, monkeypatch):
    # unsloth_zoo adds a modeling-module finder between the transformers and TRL scans.
    class ImportOnly:
        def find_spec(self, *args, **kwargs):
            return None

    cache_module.install()
    metadata.packages_distributions()
    monkeypatch.setattr(sys, "meta_path", [ImportOnly()] + sys.meta_path)
    metadata.packages_distributions()
    assert len(counted) == 1


def test_uninstall_restores_and_forgets(cache_module, counted):
    before = metadata.packages_distributions
    token = cache_module.install()
    assert metadata.packages_distributions is token
    metadata.packages_distributions()
    cache_module.uninstall(token)
    assert metadata.packages_distributions is before
    assert token._unsloth_metadata_cache[0] is None
    cache_module.uninstall(None)


def test_uninstall_leaves_a_later_wrapper_in_place(cache_module, counted):
    token = cache_module.install()

    def outer():
        return token()

    metadata.packages_distributions = outer
    cache_module.uninstall(token)
    assert metadata.packages_distributions is outer
    metadata.packages_distributions()
    metadata.packages_distributions()
    assert len(counted) == 2


def test_a_reference_kept_past_the_window_reaches_the_original(cache_module, counted):
    token = cache_module.install()
    bound = metadata.packages_distributions
    bound()
    cache_module.uninstall(token)
    bound()
    bound()
    assert len(counted) == 3
    assert token._unsloth_metadata_cache[0] is None


def _fake_owner(monkeypatch, name = "_unsloth_metadata_owner_under_test"):
    import types

    owner = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, owner)
    return owner


def test_a_failed_import_does_not_leave_the_wrapper(cache_module, counted, monkeypatch):
    # Simulates a failed `import unsloth`: no uninstall, and the module left sys.modules.
    real = metadata.packages_distributions
    owner = _fake_owner(monkeypatch)
    token = cache_module.install(owner)
    metadata.packages_distributions()
    metadata.packages_distributions()
    assert len(counted) == 1
    del sys.modules[owner.__name__]
    assert metadata.packages_distributions is token
    metadata.packages_distributions()  # first call after the failure restores the original
    assert metadata.packages_distributions is real
    assert len(counted) == 2
    token()
    assert len(counted) == 3


def test_retrying_a_failed_import_does_not_stack(cache_module, counted, monkeypatch):
    real = metadata.packages_distributions
    first = _fake_owner(monkeypatch)
    cache_module.install(first)
    del sys.modules[first.__name__]
    second = _fake_owner(monkeypatch)
    token = cache_module.install(second)
    assert token.__wrapped__ is real
    metadata.packages_distributions()
    metadata.packages_distributions()
    assert len(counted) == 1
    cache_module.uninstall(token)
    assert metadata.packages_distributions is real


def test_inner_failure_inside_an_outer_window(cache_module, counted, monkeypatch):
    # Studio's worker window is open; unsloth's import inside it raises.
    real = metadata.packages_distributions
    outer = cache_module.install()
    inner_module = _load("_unsloth_import_metadata_cache_inner_fail")
    owner = _fake_owner(monkeypatch)
    inner = inner_module.install(owner)
    assert inner.__wrapped__ is outer
    del sys.modules[owner.__name__]
    cache_module.uninstall(outer)  # inner is still on top
    assert metadata.packages_distributions is inner
    metadata.packages_distributions()
    assert metadata.packages_distributions is real
    assert len(counted) == 1


def test_nested_scopes_share_the_outer_scan(cache_module, counted):
    outer = cache_module.install()
    metadata.packages_distributions()
    inner_module = _load("_unsloth_import_metadata_cache_inner")
    inner = inner_module.install()
    metadata.packages_distributions()
    inner_module.uninstall(inner)
    assert metadata.packages_distributions is outer
    cache_module.uninstall(outer)
    assert len(counted) == 1


def test_concurrent_callers_agree(cache_module, counted):
    cache_module.install()
    reference = metadata.packages_distributions()
    results, errors = [], []

    def worker():
        try:
            for _ in range(5):
                results.append(metadata.packages_distributions())
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target = worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert all(result == reference for result in results)
    assert len(counted) == 1


def test_unreadable_entries_do_not_break_it(cache_module, counted, monkeypatch):
    monkeypatch.setattr(
        sys, "path", sys.path + [os.path.join(os.sep, "nonexistent-unsloth-dir"), ""]
    )
    cache_module.install()
    assert metadata.packages_distributions() == metadata.packages_distributions()
    assert len(counted) == 1


def test_helper_is_stdlib_only():
    tree = ast.parse((_UNSLOTH / "_import_metadata_cache.py").read_text(encoding = "utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Studio loads this file by path: no relative imports"
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names)


def test_init_installs_first_and_removes_last():
    source = (_UNSLOTH / "__init__.py").read_text(encoding = "utf-8")
    tree = ast.parse(source)
    calls = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert "_install_metadata_cache" in calls and "_uninstall_metadata_cache" in calls
    lines = source.splitlines()
    install = next(i for i, l in enumerate(lines) if "_install_metadata_cache(sys.modules" in l)
    uninstall = next(i for i, l in enumerate(lines) if "_uninstall_metadata_cache(" in l)
    first_import = next(
        i
        for i, l in enumerate(lines)
        if l.startswith(("from .", "import "))
        and "_import_gc" not in l
        and "_import_metadata_cache" not in l
        and not l.startswith("import os")
    )
    assert install < first_import, "must be in place before transformers / TRL can be imported"
    # Only the gc threshold restore (stdlib only) may be imported after the uninstall.
    later = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and node.lineno - 1 > uninstall
        and not _inside_function(tree, node)
        and not (isinstance(node, ast.ImportFrom) and node.module == "_import_gc")
    ]
    assert not later, f"must stay in place for the whole import: imports after it on lines {later}"


def _inside_function(tree, target):
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        and any(child is target for child in ast.walk(node))
        for node in ast.walk(tree)
    )


_COUNT_SCRIPT = textwrap.dedent(
    """
    import importlib.metadata as md, json, sys
    real = md.packages_distributions
    calls = []
    def scan():
        calls.append(1)
        return real()
    md.packages_distributions = scan
    import unsloth
    restored = md.packages_distributions is scan
    import importlib.util
    print("R12COUNT " + json.dumps({"scans": len(calls), "restored": restored,
        "trl": "trl" in sys.modules, "transformers": "transformers" in sys.modules}))
    """
)


_FAILED_IMPORT_SCRIPT = textwrap.dedent(
    """
    import importlib.metadata as md, json, sys
    real = md.packages_distributions
    sys.modules["unsloth_zoo"] = None  # any failure partway through unsloth/__init__.py
    try:
        import unsloth
        failed = False
    except ImportError:
        failed = True
    md.packages_distributions()
    print("R12FAIL " + json.dumps({"failed": failed, "restored": md.packages_distributions is real}))
    """
)


def test_import_unsloth_that_raises_gives_the_function_back():
    env = dict(os.environ, PYTHONWARNINGS = "ignore", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_REPO), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-c", _FAILED_IMPORT_SCRIPT],
        env = env,
        cwd = str(_REPO),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    lines = [l for l in result.stdout.splitlines() if l.startswith("R12FAIL ")]
    assert lines, (result.returncode, result.stderr[-4000:])
    import json

    report = json.loads(lines[-1].split(" ", 1)[1])
    assert report == {"failed": True, "restored": True}, report


def _scan_callers_at_import():
    found = 0
    for name in ("transformers.utils.import_utils", "trl.import_utils"):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            continue
        if spec is None or not spec.origin or not os.path.isfile(spec.origin):
            continue
        with open(spec.origin, encoding = "utf-8") as fh:
            for line in fh:
                if not line[:1].isspace() and "packages_distributions()" in line:
                    found += 1
                    break
    return found


def _has_accelerator():
    try:
        import torch
        return bool(
            torch.cuda.is_available() or (hasattr(torch, "xpu") and torch.xpu.is_available())
        )
    except Exception:
        return False


def test_import_unsloth_scans_distributions_at_most_once():
    if _scan_callers_at_import() < 2:
        pytest.skip(
            reason = "transformers < 5 / TRL < 1 do not call packages_distributions() at import"
        )
    env = dict(os.environ, PYTHONWARNINGS = "ignore", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
    # conftest.py disables CPU fallback; a GPU-less child needs it to import.
    if not _has_accelerator():
        env.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_REPO), env.get("PYTHONPATH")]))
    started = time.time()
    result = subprocess.run(
        [sys.executable, "-c", _COUNT_SCRIPT],
        env = env,
        cwd = str(_REPO),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    lines = [l for l in result.stdout.splitlines() if l.startswith("R12COUNT ")]
    assert lines, (result.returncode, result.stderr[-4000:], time.time() - started)
    import json

    report = json.loads(lines[-1].split(" ", 1)[1])
    assert report["transformers"] and report["trl"], report
    assert report["scans"] == 1, report
    assert report["restored"], report
