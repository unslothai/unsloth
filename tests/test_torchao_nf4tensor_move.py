# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _make_torchao(root: Path, *, old: bool, new: bool):
    pkg = root / "torchao"
    (pkg / "dtypes").mkdir(parents = True, exist_ok = True)
    (pkg / "__init__.py").write_text("__version__ = '0.18.0'\n", encoding = "utf-8")
    (pkg / "dtypes" / "__init__.py").write_text("", encoding = "utf-8")
    if old:
        (pkg / "dtypes" / "nf4tensor.py").write_text(
            "WHICH = 'old'\ndef to_nf4(x): return x\n", encoding = "utf-8"
        )
    if new:
        d = pkg / "quantization" / "quantize_" / "workflows" / "nf4"
        d.mkdir(parents = True, exist_ok = True)
        for part in (
            pkg / "quantization",
            pkg / "quantization" / "quantize_",
            pkg / "quantization" / "quantize_" / "workflows",
            d,
        ):
            (part / "__init__.py").write_text("", encoding = "utf-8")
        (d / "nf4_tensor.py").write_text(
            "WHICH = 'new'\ndef to_nf4(x): return x\n", encoding = "utf-8"
        )
    return pkg


def _run(root: Path, body: str):
    """Loaded by path in a subprocess so unsloth's GPU init never runs."""
    script = textwrap.dedent(f"""
        import sys, importlib.util
        sys.path.insert(0, {str(root)!r})
        spec = importlib.util.spec_from_file_location(
            "_if", {str(ROOT / "unsloth" / "import_fixes.py")!r})
        _if = importlib.util.module_from_spec(spec)
        sys.modules["_if"] = _if
        spec.loader.exec_module(_if)
    """) + textwrap.dedent(body)
    return subprocess.run(
        [sys.executable, "-c", script], capture_output = True, text = True, timeout = 180
    )


def test_the_new_layout_is_reachable_under_the_old_name(tmp_path):
    _make_torchao(tmp_path, old = False, new = True)
    r = _run(
        tmp_path,
        """
        _if.fix_torchao_nf4tensor_move()
        import torchao.dtypes.nf4tensor as m
        print("RESOLVED", m.WHICH, hasattr(m, "to_nf4"))
    """,
    )
    assert "RESOLVED new True" in r.stdout, (r.stdout, r.stderr[-2000:])


def test_without_the_fix_that_import_fails(tmp_path):
    _make_torchao(tmp_path, old = False, new = True)
    r = _run(
        tmp_path,
        """
        try:
            import torchao.dtypes.nf4tensor
            print("UNEXPECTEDLY OK")
        except ModuleNotFoundError as e:
            print("EXPECTED FAILURE", e)
    """,
    )
    assert "EXPECTED FAILURE" in r.stdout, (r.stdout, r.stderr[-2000:])


def test_an_older_torchao_still_gets_its_own_module(tmp_path):
    _make_torchao(tmp_path, old = True, new = True)
    r = _run(
        tmp_path,
        """
        _if.fix_torchao_nf4tensor_move()
        import torchao.dtypes.nf4tensor as m
        print("RESOLVED", m.WHICH)
    """,
    )
    assert "RESOLVED old" in r.stdout, (r.stdout, r.stderr[-2000:])


def test_neither_layout_still_raises(tmp_path):
    _make_torchao(tmp_path, old = False, new = False)
    r = _run(
        tmp_path,
        """
        _if.fix_torchao_nf4tensor_move()
        try:
            import torchao.dtypes.nf4tensor
            print("UNEXPECTEDLY OK")
        except ModuleNotFoundError:
            print("STILL RAISES")
    """,
    )
    assert "STILL RAISES" in r.stdout, (r.stdout, r.stderr[-2000:])


def test_it_is_idempotent(tmp_path):
    _make_torchao(tmp_path, old = False, new = True)
    r = _run(
        tmp_path,
        """
        import sys
        before = len(sys.meta_path)
        for _ in range(5):
            _if.fix_torchao_nf4tensor_move()
        print("ADDED", len(sys.meta_path) - before)
    """,
    )
    assert "ADDED 1" in r.stdout, (r.stdout, r.stderr[-2000:])


def test_no_torchao_means_no_finder(tmp_path):
    """site-packages is pruned, as tmp_path cannot hide an installed torchao."""
    r = _run(
        tmp_path,
        """
        import sys
        sys.path = [p for p in sys.path
                    if "site-packages" not in p and "dist-packages" not in p]
        import importlib
        importlib.invalidate_caches()
        assert importlib.util.find_spec("torchao") is None, "torchao still visible"
        before = len(sys.meta_path)
        _if.fix_torchao_nf4tensor_move()
        print("ADDED", len(sys.meta_path) - before)
    """,
    )
    assert "ADDED 0" in r.stdout, (r.stdout, r.stderr[-2000:])


def test_it_does_not_import_torchao_eagerly(tmp_path):
    _make_torchao(tmp_path, old = False, new = True)
    r = _run(
        tmp_path,
        """
        import sys
        _if.fix_torchao_nf4tensor_move()
        print("LOADED", "torchao.dtypes.nf4tensor" in sys.modules)
    """,
    )
    assert "LOADED False" in r.stdout, (r.stdout, r.stderr[-2000:])


def test_it_is_wired_into_the_init_sequence():
    src = (ROOT / "unsloth" / "_gpu_init.py").read_text(encoding = "utf-8")
    assert "fix_torchao_nf4tensor_move," in src, "not imported"
    assert "fix_torchao_nf4tensor_move()" in src, "not called"


def test_the_real_environment_is_left_alone():
    # Run in a child: once unsloth is imported the alias makes the new layout read as old.
    p = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
            import importlib.util, os, sys
            if importlib.util.find_spec("torchao") is None:
                print("SKIP torchao not installed"); raise SystemExit
            import torchao
            old = os.path.join(os.path.dirname(torchao.__file__),
                               "dtypes", "nf4tensor.py")
            if not os.path.isfile(old):
                print("SKIP this torchao already uses the new layout"); raise SystemExit
            spec = importlib.util.spec_from_file_location("_if_real", sys.argv[1])
            mod = importlib.util.module_from_spec(spec)
            sys.modules["_if_real"] = mod
            spec.loader.exec_module(mod)
            mod.fix_torchao_nf4tensor_move()
            import torchao.dtypes.nf4tensor as m
            print("FILE", getattr(m, "__file__", ""))
        """),
            str(ROOT / "unsloth" / "import_fixes.py"),
        ],
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    if "SKIP " in p.stdout:
        pytest.skip(p.stdout.split("SKIP ", 1)[1].strip())
    line = [l for l in p.stdout.splitlines() if l.startswith("FILE ")]
    assert line, p.stdout + p.stderr
    assert "quantize_" not in line[0], line[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_the_relocated_module_keeps_its_own_specification(tmp_path):
    """The shipped module needs its own __spec__, or reload runs the alias's no-op loader."""
    _make_torchao(tmp_path, old = False, new = True)
    r = _run(
        tmp_path,
        """
        import importlib.util
        NEW = "torchao.quantization.quantize_.workflows.nf4.nf4_tensor"
        _if.fix_torchao_nf4tensor_move()
        import torchao.dtypes.nf4tensor as m
        print("SPEC", m.__spec__.name)
        print("FINDSPEC", importlib.util.find_spec(NEW).name)
        print("SAME", sys.modules[NEW] is m)
    """,
    )
    new = "torchao.quantization.quantize_.workflows.nf4.nf4_tensor"
    assert f"SPEC {new}" in r.stdout, (r.stdout, r.stderr[-2000:])
    assert f"FINDSPEC {new}" in r.stdout, (r.stdout, r.stderr[-2000:])
    assert "SAME True" in r.stdout, (r.stdout, r.stderr[-2000:])


def test_the_mlx_branch_installs_the_alias_too():
    """MLX skips _gpu_init.py, so its branch is checked from source."""
    import ast

    src = (ROOT / "unsloth" / "__init__.py").read_text(encoding = "utf-8")
    branch = [
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.If)
        and any(getattr(x, "id", None) == "_IS_MLX" for x in ast.walk(n.test))
    ]
    assert branch, "the _IS_MLX branch moved; this test needs updating"
    body = ast.get_source_segment(src, branch[0])
    assert "fix_torchao_nf4tensor_move" in body
    assert "fix_torchao_torch_symbol_skew" in body
