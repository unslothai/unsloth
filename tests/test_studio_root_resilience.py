"""Unsloth install-root inference must not crash under hostile filesystem conditions (PermissionError/OSError swallowed; custom root kept when resolve() fails)."""

from __future__ import annotations

import importlib.util
import sys
import textwrap
import types
from pathlib import Path
from unittest import mock

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
STORAGE_ROOTS = REPO_ROOT / "studio" / "backend" / "utils" / "paths" / "storage_roots.py"
LLAMA_CPP = REPO_ROOT / "studio" / "backend" / "core" / "inference" / "llama_cpp.py"


# storage_roots.py imports `loggers` from studio/backend, so put it on sys.path explicitly.
_BACKEND = REPO_ROOT / "studio" / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def _backend_imports(monkeypatch):
    """storage_roots imports the backend's `loggers` and `utils` by bare name. Another test can leave a
    different `utils` in sys.modules (tests/utils, once a test module put tests/ on sys.path), and that
    one then answers `from utils.native_path_leases import ...`. Drop the foreign ones for this test."""
    monkeypatch.syspath_prepend(str(_BACKEND))
    for name in list(sys.modules):
        if name.split(".")[0] not in ("utils", "loggers"):
            continue
        file = getattr(sys.modules[name], "__file__", None)
        if not file or not Path(file).resolve().is_relative_to(_BACKEND.resolve()):
            monkeypatch.delitem(sys.modules, name)


def _load(name: str, path: Path, monkeypatch):
    _backend_imports(monkeypatch)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_a_foreign_utils_left_by_another_test_does_not_answer(tmp_path, monkeypatch):
    # The xdist worker state behind #15159's red: tests/utils registered as the top-level `utils`.
    foreign = tmp_path / "utils"
    foreign.mkdir()
    (foreign / "__init__.py").write_text("", encoding = "utf-8")
    stale = types.ModuleType("utils")
    stale.__file__ = str(foreign / "__init__.py")
    stale.__path__ = [str(foreign)]
    for name in [n for n in sys.modules if n.split(".")[0] in ("utils", "loggers")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "utils", stale)
    sys.modules.pop("sr_foreign", None)
    mod = _load("sr_foreign", STORAGE_ROOTS, monkeypatch)
    assert callable(mod._infer_studio_home_from_venv)
    assert sys.modules["utils"] is not stale


def test_infer_studio_home_swallows_permission_error(tmp_path, monkeypatch):
    candidate = tmp_path / "fake_root"
    venv = candidate / "unsloth_studio"
    venv.mkdir(parents = True)
    monkeypatch.setattr(sys, "prefix", str(venv))
    sys.modules.pop("sr_perm", None)
    mod = _load("sr_perm", STORAGE_ROOTS, monkeypatch)
    with mock.patch.object(Path, "is_file", side_effect = PermissionError("denied")):
        assert mod._infer_studio_home_from_venv() is None


def test_infer_studio_home_refuses_the_docker_app_dir(tmp_path, monkeypatch):
    """Inference must decline the Docker app dir, else studio.db and auth/ land in the container layer."""
    app = tmp_path / "unsloth-studio-app"
    venv = app / "unsloth_studio"
    venv.mkdir(parents = True)
    (app / "share").mkdir()
    (app / "share" / "studio.conf").write_text("")
    home = tmp_path / "unsloth-studio"
    home.mkdir()
    (home / "unsloth_studio").symlink_to(venv)
    monkeypatch.setattr(sys, "prefix", str(home / "unsloth_studio"))
    sys.modules.pop("sr_app_dir", None)
    mod = _load("sr_app_dir", STORAGE_ROOTS, monkeypatch)
    monkeypatch.delenv("UNSLOTH_STUDIO_APP", raising = False)
    assert mod._infer_studio_home_from_venv() == app, "sentinel-gated inference broke"
    monkeypatch.setenv("UNSLOTH_STUDIO_APP", str(app))
    assert mod._infer_studio_home_from_venv() is None
    # Any other app dir is not a match, so a bare-metal install keeps its inference.
    monkeypatch.setenv("UNSLOTH_STUDIO_APP", str(tmp_path / "elsewhere"))
    assert mod._infer_studio_home_from_venv() == app


def test_studio_root_does_not_crash_on_permission_error(tmp_path, monkeypatch):
    """studio_root() falls through to the legacy default on a restricted filesystem."""
    candidate = tmp_path / "fake_root"
    venv = candidate / "unsloth_studio"
    venv.mkdir(parents = True)
    monkeypatch.setattr(sys, "prefix", str(venv))
    monkeypatch.delenv("UNSLOTH_STUDIO_HOME", raising = False)
    monkeypatch.delenv("STUDIO_HOME", raising = False)
    sys.modules.pop("sr_studio_perm", None)
    mod = _load("sr_studio_perm", STORAGE_ROOTS, monkeypatch)
    with mock.patch.object(Path, "is_file", side_effect = OSError("ebusy")):
        result = mod.studio_root()
    assert result == Path.home() / ".unsloth" / "studio"


def _method_body(src: str, name: str) -> str:
    """Whole method body (def to next sibling def at the same indent)."""
    start = src.index(f"def {name}")
    indent = " " * (start - src.rfind("\n", 0, start) - 1)
    nxt = src.find(f"\n{indent}def ", start + 1)
    return src[start : nxt if nxt != -1 else len(src)]


def test_kill_orphan_catches_oserror_from_studio_root():
    """Cleanup must not crash when studio_root() raises. _kill_orphaned_servers
    resolves the install root through the shared _resolved_studio_root_and_is_legacy()
    classifier, which swallows (ImportError, OSError, ValueError) on the probe."""
    src = LLAMA_CPP.read_text(encoding = "utf-8")
    assert "LlamaCppBackend._resolved_studio_root_and_is_legacy()" in _method_body(
        src, "_kill_orphaned_servers"
    ), "_kill_orphaned_servers must resolve the root via _resolved_studio_root_and_is_legacy()"
    classifier = _method_body(src, "_resolved_studio_root_and_is_legacy")
    assert "studio_root as _sr" in classifier, "classifier must probe studio_root()"
    assert "except (OSError, ValueError):" in classifier, "inner resolve() probe must be guarded"
    assert "except (ImportError, OSError, ValueError):" in classifier, (
        "_resolved_studio_root_and_is_legacy must catch (ImportError, OSError, ValueError) "
        "from studio_root()"
    )


def _exec_search_roots_block(
    home: Path,
    studio_root_value: Path,
    resolve_raises: bool,
    master: Path | None = None,
) -> list[Path]:
    """Run _find_llama_server_binary's search_roots derivation -- plus the shared
    _resolved_studio_root_and_is_legacy() classifier it delegates to -- with a
    controlled studio_root() and resolve(), without importing the heavy module."""
    src = LLAMA_CPP.read_text(encoding = "utf-8")
    # End at the next sibling def so a docstring mentioning a decorator cannot truncate it.
    helper_start = src.index("def _resolved_studio_root_and_is_legacy")
    indent = " " * (helper_start - src.rfind("\n", 0, helper_start) - 1)
    nxt_def = src.find(f"\n{indent}def ", helper_start + 1)
    nxt_dec = src.find(f"\n{indent}@", helper_start + 1)
    sibling = [idx for idx in (nxt_def, nxt_dec) if idx != -1]
    helper_end = min(sibling) if sibling else len(src)
    helper = textwrap.dedent(src[helper_start:helper_end])
    block_start = src.index('legacy_llama = Path.home() / ".unsloth" / "llama.cpp"')
    block_end = src.index("for unsloth_home in search_roots:", block_start)
    block = textwrap.dedent(" " * 8 + src[block_start:block_end])
    fake_module = type(sys)("fake_storage_roots")
    fake_module.studio_root = lambda: studio_root_value
    fake_module.unsloth_home = lambda: master
    sys.modules["utils.paths.storage_roots"] = fake_module
    try:
        original_resolve = Path.resolve

        def _resolve(self, *a, **k):
            if resolve_raises:
                raise OSError("ebusy")
            return original_resolve(self, *a, **k)

        with (
            mock.patch.object(Path, "home", classmethod(lambda cls: home)),
            mock.patch.object(Path, "resolve", _resolve),
        ):
            ns: dict = {"Path": Path}
            exec(helper, ns)  # noqa: S102  -- defines _resolved_studio_root_and_is_legacy
            ns["LlamaCppBackend"] = type(
                "LlamaCppBackend",
                (),
                {
                    "_resolved_studio_root_and_is_legacy": staticmethod(
                        ns["_resolved_studio_root_and_is_legacy"]
                    )
                },
            )
            exec(block, ns)  # noqa: S102  -- defines search_roots
        return ns["search_roots"]
    finally:
        sys.modules.pop("utils.paths.storage_roots", None)


def test_search_roots_keeps_custom_when_resolve_fails(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    custom = tmp_path / "custom_studio"
    custom.mkdir()
    roots = _exec_search_roots_block(home = home, studio_root_value = custom, resolve_raises = True)
    # On resolve() failure the fallback is direct equality, so the custom root must remain.
    assert custom / "llama.cpp" in roots, f"custom root dropped on resolve() failure: {roots}"
    assert (
        home / ".unsloth" / "llama.cpp"
    ) not in roots, f"legacy llama path must not appear in custom-mode search_roots: {roots}"


def test_search_roots_follow_the_master_root(tmp_path):
    # llama.cpp is a sibling of studio/ there; a failing resolve() must not drop the master root.
    home = tmp_path / "home"
    home.mkdir()
    master = tmp_path / "portable"
    roots = _exec_search_roots_block(
        home = home,
        studio_root_value = master / "studio",
        resolve_raises = True,
        master = master,
    )
    assert roots == [master / "llama.cpp"]


def test_search_roots_default_mode_uses_legacy_only(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    legacy = home / ".unsloth" / "studio"
    legacy.mkdir(parents = True)
    roots = _exec_search_roots_block(home = home, studio_root_value = legacy, resolve_raises = False)
    assert roots == [home / ".unsloth" / "llama.cpp"]


def test_the_windows_shim_may_be_the_cmd_alone(tmp_path, monkeypatch):
    """Where Smart App Control is on, install.ps1 writes bin/unsloth.cmd and no unsloth.exe."""
    sys.modules.pop("sr_cmd_shim", None)
    mod = _load("sr_cmd_shim", STORAGE_ROOTS, monkeypatch)
    home = tmp_path / "home"
    (home / "unsloth_studio").mkdir(parents = True)
    (home / "bin").mkdir()
    monkeypatch.setattr(sys, "prefix", str(home / "unsloth_studio"))
    monkeypatch.setattr(mod, "os", types.SimpleNamespace(name = "nt", environ = {}))
    assert mod._infer_studio_home_from_venv_uncached() is None
    (home / "bin" / "unsloth.cmd").write_text("@echo off", encoding = "utf-8")
    assert mod._infer_studio_home_from_venv_uncached() == home
