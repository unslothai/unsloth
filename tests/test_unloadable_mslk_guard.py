# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An installed mslk whose library does not load must not fail `import unsloth`.

Kaggle's T4 image ships a cu130 torch; installing xFormers from the cu128 index beside it brings
mslk 1.1.1+cu128, whose mslk.so needs libnvrtc.so.12. torchao 0.18 imports mslk unguarded once
find_spec finds it (reached from `import transformers`), so the OSError ended the import.
CPU only: a fake mslk raises the same error.
"""

import ast
import importlib
import importlib.util
import sys
import warnings
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_ERROR = "libnvrtc.so.12: cannot open shared object file: No such file or directory"


def _guard():
    source = (_ROOT / "unsloth" / "import_fixes.py").read_text(encoding = "utf-8")
    node = next(
        (
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.FunctionDef) and n.name == "disable_unloadable_mslk"
        ),
        None,
    )
    assert node is not None, "unsloth/import_fixes.py has no disable_unloadable_mslk"
    namespace = {"sys": sys, "importlib": importlib, "warnings": warnings}
    exec(compile(ast.Module([node], []), "import_fixes.py", "exec"), namespace)
    return namespace["disable_unloadable_mslk"]


def _torchao_is_mslk_available():
    # torchao 0.18.0 torchao/utils.py, verbatim apart from is_fbcode().
    has_mslk = importlib.util.find_spec("mslk") is not None
    if not has_mslk:
        return False

    import mslk  # noqa: F401

    return True


@pytest.fixture
def fake_mslk(tmp_path, monkeypatch):
    def make(body):
        pkg = tmp_path / "mslk"
        pkg.mkdir()
        (pkg / "__init__.py").write_text(body, encoding = "utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
        importlib.invalidate_caches()

    for name in [n for n in sys.modules if n == "mslk" or n.startswith("mslk.")]:
        monkeypatch.delitem(sys.modules, name)
    yield make
    for name in [n for n in sys.modules if n == "mslk" or n.startswith("mslk.")]:
        sys.modules.pop(name, None)


def test_unloadable_mslk_crashes_torchao_without_the_guard(fake_mslk):
    fake_mslk(f"raise OSError({_ERROR!r})\n")
    with pytest.raises(OSError, match = "libnvrtc"):
        _torchao_is_mslk_available()


def test_unloadable_mslk_reads_as_absent(fake_mslk):
    fake_mslk(f"raise OSError({_ERROR!r})\n")
    with pytest.warns(UserWarning, match = "install-kernels xformers"):
        assert _guard()() is True
    assert _torchao_is_mslk_available() is False
    # xFormers 0.0.36+ catches ImportError and reports itself unusable; Unsloth then uses SDPA.
    with pytest.raises(ImportError):
        import mslk  # noqa: F401


def test_loadable_mslk_is_left_alone(fake_mslk):
    fake_mslk("__version__ = '1.1.1'\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _guard()() is False
    assert _torchao_is_mslk_available() is True
    assert sys.modules["mslk"].__version__ == "1.1.1"


def test_absent_mslk_is_a_no_op(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None)
    monkeypatch.delitem(sys.modules, "mslk", raising = False)
    assert _guard()() is False
    assert "mslk" not in sys.modules


def test_guard_runs_before_anything_imports_transformers():
    source = (_ROOT / "unsloth" / "_gpu_init.py").read_text(encoding = "utf-8")
    call = source.index("\ndisable_unloadable_mslk()")
    for later in (
        "\nfix_torchao_without_torch_distributed()",
        "\ndisable_torchao_if_torch_too_old()",
        "\ncheck_transformers_dependency_versions()",
        "\ncheck_fbgemm_gpu_version()",
        "    import unsloth_zoo",
    ):
        assert call < source.index(later), later
