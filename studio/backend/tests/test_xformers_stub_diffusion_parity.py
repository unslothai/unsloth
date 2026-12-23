# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stubs for xformers and torchao must load at module scope, before diffusers imports them on sight."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest

from core import _torchao_stub
from core._torchao_stub import (
    hide_xformers_built_for_another_torch,
    install_torchao_windows_rocm_stub,
    install_xformers_windows_rocm_stub,
)

_BACKEND = Path(__file__).resolve().parent.parent
_CORE = _BACKEND / "core"
_INSTALLS = frozenset(
    {
        install_xformers_windows_rocm_stub.__name__,
        hide_xformers_built_for_another_torch.__name__,
        install_torchao_windows_rocm_stub.__name__,
    }
)

_DIFFUSION_MODULES = [
    _CORE / "inference" / "diffusion.py",
    _CORE / "training" / "diffusion_train_common.py",
]

_ENTRY_POINT = _BACKEND / "run.py"
_STUB_MODULE = "core._torchao_stub"
_ML_ROOTS = frozenset({"diffusers", "peft", "torch", "torchao", "transformers", "xformers"})
# Must run before the installers: sets env vars torch reads for thread pools.
_PRE_STUB = frozenset({"utils.cpu_threads"})


def _import_roots(node) -> set[str]:
    """Top-level package names a module-scope import statement pulls in."""
    if isinstance(node, ast.Import):
        return {alias.name.split(".")[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom) and node.module and node.module != _STUB_MODULE:
        if node.module in _PRE_STUB:
            return set()
        return {node.module.split(".")[0]}
    return set()


def _reaches_torch(root: str) -> bool:
    return root in _ML_ROOTS or (_BACKEND / root).is_dir() or (_BACKEND / f"{root}.py").is_file()


def _module_level_installs(tree) -> set[str]:
    """Names of the stub installers called as bare module-scope statements."""
    found = set()
    for node in tree.body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        func = node.value.func
        if isinstance(func, ast.Name) and func.id in _INSTALLS:
            found.add(func.id)
    return found


@pytest.mark.parametrize("path", _DIFFUSION_MODULES, ids = lambda p: p.name)
def test_diffusion_modules_install_both_stubs_at_module_scope(path):
    tree = ast.parse(path.read_text(encoding = "utf-8"))

    assert _module_level_installs(tree) == _INSTALLS, (
        f"{path.relative_to(_BACKEND)} must call every import guard at module scope, before the "
        "lazy `import diffusers` calls below them."
    )


@pytest.mark.parametrize("path", _DIFFUSION_MODULES, ids = lambda p: p.name)
def test_diffusion_modules_install_before_any_torch_reaching_import(path):
    """Module scope alone is not the invariant: a sibling imported above the installs can pull
    torchao in first, and a stub only seeds names nothing has imported yet."""
    installed: set[str] = set()
    for node in ast.parse(path.read_text(encoding = "utf-8")).body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Name) and func.id in _INSTALLS:
                installed.add(func.id)
            continue
        for root in _import_roots(node):
            if root in _ML_ROOTS:
                assert installed == _INSTALLS, (
                    f"{path.relative_to(_BACKEND)}:{node.lineno} imports {root} before installing "
                    f"{sorted(_INSTALLS - installed)}."
                )


def test_the_entry_point_installs_both_stubs_before_its_first_heavy_import():
    installed: set[str] = set()
    for node in ast.parse(_ENTRY_POINT.read_text(encoding = "utf-8")).body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Name) and func.id in _INSTALLS:
                installed.add(func.id)
            continue
        for root in _import_roots(node):
            if _reaches_torch(root):
                assert installed == _INSTALLS, (
                    f"run.py:{node.lineno} imports {root} before installing "
                    f"{sorted(_INSTALLS - installed)}; a stub set after the first import that "
                    "reaches torchao or xformers is a no-op."
                )

    assert installed == _INSTALLS, "run.py must call every import guard at module scope"


def _is_stub_key(name: str) -> bool:
    # A leftover torchao stub makes a later importorskip a silent no-op.
    return any(name == p or name.startswith(p + ".") for p in ("xformers", "torchao"))


@pytest.fixture
def on_windows_rocm(monkeypatch):
    """Force the Windows-ROCm probe on, and leave sys.modules / sys.meta_path as found."""
    monkeypatch.setattr(_torchao_stub, "_is_windows_rocm", lambda: True)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    saved = {k: v for k, v in sys.modules.items() if _is_stub_key(k)}
    for name in saved:
        del sys.modules[name]
    yield
    for name in [k for k in sys.modules if _is_stub_key(k)]:
        del sys.modules[name]
    sys.modules.update(saved)


def test_xformers_is_stubbed_on_windows_rocm(on_windows_rocm):
    install_xformers_windows_rocm_stub()

    import xformers  # noqa: F401
    import xformers.ops  # noqa: F401
    import xformers.ops.fmha  # noqa: F401

    for name in ("xformers", "xformers.ops", "xformers.ops.fmha"):
        assert sys.modules[name]._unsloth_stub is _torchao_stub._STUB_SENTINEL, name


def test_a_real_xformers_is_left_alone(on_windows_rocm, monkeypatch):
    import types

    real = types.ModuleType("xformers")
    monkeypatch.setitem(sys.modules, "xformers", real)

    install_xformers_windows_rocm_stub()

    assert sys.modules["xformers"] is real


def test_no_stub_off_windows_rocm(monkeypatch):
    monkeypatch.setattr(_torchao_stub, "_is_windows_rocm", lambda: False)
    monkeypatch.delitem(sys.modules, "xformers", raising = False)

    install_xformers_windows_rocm_stub()

    assert "xformers" not in sys.modules


_BROKEN_XFORMERS_PROBE = """
import importlib.util, json, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from core._torchao_stub import hide_xformers_built_for_another_torch
hide_xformers_built_for_another_torch()
out = {"visible": importlib.util.find_spec("xformers") is not None}
try:
    import xformers.ops
    out["import"] = "ok"
except Exception as exc:
    out["import"] = type(exc).__name__
if importlib.util.find_spec("diffusers") is not None:
    from diffusers.utils import is_xformers_available
    out["diffusers_sees_xformers"] = is_xformers_available()
print(json.dumps(out))
"""


def _fake_xformers(root: Path, torch_requirement: str) -> Path:
    """An xformers whose ops import fails as 0.0.35's does on torch 2.6, declaring ``torch_requirement``."""
    pkg = root / "xformers"
    (pkg / "ops").mkdir(parents = True)
    (pkg / "__init__.py").write_text("")
    (pkg / "ops" / "__init__.py").write_text(
        "raise ImportError(\"cannot import name 'GroupName' from 'torch.distributed.distributed_c10d'\")\n"
    )
    dist = root / "xformers-0.0.35.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: xformers\nVersion: 0.0.35\nRequires-Dist: {torch_requirement}\n"
    )
    return root


def _probe_broken_xformers(tmp_path, torch_requirement):
    import json
    import subprocess
    from importlib.metadata import PackageNotFoundError, version

    try:
        version("torch")
    except PackageNotFoundError:
        pytest.skip("the check compares against the installed torch's metadata")
    site = _fake_xformers(tmp_path, torch_requirement)
    result = subprocess.run(
        [sys.executable, "-c", _BROKEN_XFORMERS_PROBE, str(site), str(_BACKEND)],
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1]), result.stderr


def test_an_xformers_requiring_a_newer_torch_looks_uninstalled(tmp_path):
    seen, stderr = _probe_broken_xformers(tmp_path, "torch>=999")

    assert seen["visible"] is False
    assert seen["import"] == "ModuleNotFoundError"
    assert seen.get("diffusers_sees_xformers", False) is False
    assert "requires torch>=999" in stderr


def test_an_xformers_whose_torch_requirement_holds_is_left_visible(tmp_path):
    seen, stderr = _probe_broken_xformers(tmp_path, "torch>=1")

    assert seen["visible"] is True
    assert seen["import"] == "ImportError"
    assert "requires torch" not in stderr


def test_an_already_imported_xformers_is_not_replaced(monkeypatch):
    real = types.ModuleType("xformers")
    monkeypatch.setitem(sys.modules, "xformers", real)
    monkeypatch.setattr(
        "utils.wheel_utils.xformers_torch_requirement_unmet",
        lambda: ("0.0.35", ">=2.10", "2.6.0+cu124"),
    )

    hide_xformers_built_for_another_torch()

    assert sys.modules["xformers"] is real


def test_the_finder_is_registered_once(on_windows_rocm):
    install_xformers_windows_rocm_stub()
    install_torchao_windows_rocm_stub()
    install_xformers_windows_rocm_stub()

    finders = [f for f in sys.meta_path if isinstance(f, _torchao_stub._StubSubpackageFinder)]
    assert len(finders) == 1


def test_no_stub_survives_this_module():
    """The fixture must hand sys.modules back clean: a leaked torchao stub is silently accepted by a later importorskip."""
    for name in ("xformers", "torchao", "torchao.quantization"):
        assert not _torchao_stub.is_stubbed(name), name


def _target(dtype = None):
    """A device target. Both guards reject a stub BEFORE looking at the dtype, so the decline tests need no torch."""
    return type("T", (), {"device": "cuda", "dtype": dtype})()


def _bf16_target():
    torch = pytest.importorskip("torch")
    return _target(torch.bfloat16)


def test_dense_quant_declines_a_stubbed_torchao(on_windows_rocm):
    """The stub's quantize_ is a no-op, so the smoke probe passes on a still-dense Linear and the transformer gets MARKED quantised."""
    from core.inference.diffusion_transformer_quant import dense_transformer_supported

    install_torchao_windows_rocm_stub()
    assert dense_transformer_supported(_target()) is False


def test_dense_quant_still_allowed_without_the_stub(on_windows_rocm):
    """The positive control: the guard must reject the stub, not the whole path."""
    from core.inference.diffusion_transformer_quant import dense_transformer_supported
    assert dense_transformer_supported(_bf16_target()) is True


@pytest.mark.parametrize("mode", ["int8", "fp8_dynamic", "nvfp4"])
def test_te_quant_declines_a_stubbed_torchao(on_windows_rocm, mode):
    """Same no-op, same false report, on the text encoders. ROCm answers device "cuda" and a capability pair, so nothing else catches it."""
    from core.inference.diffusion_precision import te_quant_supported

    install_torchao_windows_rocm_stub()
    assert te_quant_supported(_target(), mode) is False


def test_layerwise_fp8_te_still_works_under_the_stub(on_windows_rocm):
    """Plain fp8 is a torch cast with no torchao in it, so the guard must not take it away."""
    from core.inference.diffusion_precision import te_quant_supported

    target = _bf16_target()
    install_torchao_windows_rocm_stub()
    import torch

    assert te_quant_supported(target, "fp8") is hasattr(torch, "float8_e4m3fn")


@pytest.mark.parametrize("mode", ["fp8", "mxfp8"])
def test_dit_training_refuses_dense_precision_under_the_stub(on_windows_rocm, mode):
    """_apply_fp8_training / _apply_mxfp8_training call the stub, get None and return True, so the run would report fp8 while training bf16."""
    pytest.importorskip("torch")
    from core.training.diffusion_dit_trainer import _resolve_base_precision

    install_torchao_windows_rocm_stub()
    cfg = type("C", (), {"base_precision": mode, "mixed_precision": "bf16"})()
    with pytest.raises(ValueError, match = "Windows-ROCm stub"):
        _resolve_base_precision(cfg, None, "cuda")


@pytest.mark.parametrize("mode", ["fp8", "mxfp8"])
def test_the_preflight_refuses_the_stub_too(on_windows_rocm, mode, monkeypatch):
    """The child's guard fires after _free_gpu_for_diffusion_training() has already unloaded residents, so the preflight must reject it first."""
    pytest.importorskip("torch")
    from core.training.diffusion_dit_trainer import _resolve_base_precision
    from core.training import diffusion_train_common as dtc
    from core.training.diffusion_train_common import training_precision_preflight_error

    install_torchao_windows_rocm_stub()
    cfg = type("C", (), {"base_precision": mode, "mixed_precision": "bf16"})()
    with pytest.raises(ValueError, match = "Windows-ROCm stub"):
        _resolve_base_precision(cfg, None, "cuda")

    # Pin earlier gates, or on CPU runners they answer first and the stub gate is skipped.
    import torch

    monkeypatch.setattr(dtc, "bf16_unsupported_reason", lambda _f: None)
    monkeypatch.setattr(dtc, "dit_accelerator_missing_reason", lambda _f: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    # A real DiT family name, or the gate block is skipped.
    reason = training_precision_preflight_error("flux.1", mode)
    assert reason and "Windows-ROCm stub" in reason, (
        f"the child refuses {mode} under the stub but the preflight does not, so a start would "
        "evict resident GPU models and only then fail"
    )


@pytest.mark.parametrize(
    "dist_version, hip_line, expected",
    [
        # AMD's Windows build has no "rocm" tag, so only hip answers.
        ("2.8.0a0+gitfc14c65", "hip: Optional[str] = '6.4.50101-9a6572ae7'", True),
        ("2.9.1+rocm7.2.1", "hip: Optional[str] = '7.2.1'", True),
        ("2.9.0+rocmsdk20251116", "hip: Optional[str] = None", True),
        ("2.9.1+cu128", "hip: Optional[str] = None", False),
        ("2.9.1", "hip: Optional[str] = None", False),
    ],
)
def test_rocm_is_detected_off_disk_without_importing_torch(
    monkeypatch, tmp_path, dist_version, hip_line, expected
):
    """A rocm tag is sufficient but not necessary, so the version alone cannot decide. The fake torch raises on import, proving none happens."""
    pkg = tmp_path / "torch"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        'raise ImportError("DLL load failed while importing _C: amdhip64.dll not found")\n'
    )
    (pkg / "version.py").write_text(f"from typing import Optional\n{hip_line}\n")

    monkeypatch.setattr(
        _torchao_stub.importlib.util,
        "find_spec",
        lambda name: types.SimpleNamespace(origin = str(pkg / "__init__.py")),
    )
    monkeypatch.delitem(sys.modules, "torch", raising = False)
    monkeypatch.setattr(
        "importlib.metadata.version",
        lambda name: dist_version if name == "torch" else "0",
    )
    monkeypatch.setattr(sys, "platform", "win32")

    assert _torchao_stub._is_windows_rocm() is expected
    assert "torch" not in sys.modules


_ROCM_WHEELS = [("7.2.1", "2.9.1+rocm7.2.1"), (None, "2.10.0a0+rocm7.10.0a20251116")]


@pytest.mark.parametrize("hip,version", _ROCM_WHEELS)
def test_xformers_is_never_selected_on_a_rocm_target(monkeypatch, hip, version):
    """The one check standing between an API-supplied attention_backend="xformers" and a stub that
    returns None mid-denoise. diffusers' own probe is metadata-based, so it believes the stub is
    usable and will not refuse the backend itself."""
    torch = pytest.importorskip("torch")

    from core.inference.diffusion_attention import select_attention_backend

    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch, "__version__", version)
    rocm = _target()
    for speed in (True, False):
        assert select_attention_backend(rocm, "xformers", speed_active = speed) is None
        assert select_attention_backend(rocm, "auto", speed_active = speed) != "_native_cudnn"
    # Since #18924 an aiter pick is honoured only where diffusers has a usable local aiter backend; without one it
    # runs the auto pick. The runner's diffusers decides which, so pin both.
    import core.inference.diffusion_attention as attention

    monkeypatch.setattr(attention, "_diffusers_aiter_usable", lambda: True)
    assert select_attention_backend(rocm, "aiter", speed_active = True) == "aiter"
    monkeypatch.setattr(attention, "_diffusers_aiter_usable", lambda: False)
    assert select_attention_backend(rocm, "aiter", speed_active = True) == select_attention_backend(
        rocm, "auto", speed_active = True
    )


def _metadata_free_version(name: str) -> str:
    """transformers 5's version for a package with no dist-info."""
    import importlib
    return getattr(importlib.import_module(name), "__version__", "N/A")


@pytest.mark.parametrize(
    "install, name",
    [
        (install_torchao_windows_rocm_stub, "torchao"),
        (install_xformers_windows_rocm_stub, "xformers"),
    ],
)
def test_a_stub_reports_a_version_every_minimum_rejects(on_windows_rocm, install, name):
    """Neither package has dist-info on Windows ROCm, so this is the version transformers 5 reads."""
    from packaging.version import Version

    install()
    version = _metadata_free_version(name)
    assert Version(version) < Version("0.0.1"), version


def test_transformers_reads_the_torchao_stub_as_unavailable(on_windows_rocm, monkeypatch):
    transformers = pytest.importorskip("transformers")
    import importlib.metadata

    from packaging.version import Version

    if Version(transformers.__version__).major < 5:
        pytest.skip("transformers 4.x reads torchao once, at its own import")

    # Hide torchao's dist-info as on Windows ROCm, or a real install answers.
    real_version = importlib.metadata.version

    def no_torchao_metadata(name):
        if name.lower().startswith("torchao"):
            raise importlib.metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", no_torchao_metadata)
    install_torchao_windows_rocm_stub()
    import_utils = pytest.importorskip("transformers.utils.import_utils")
    probe = import_utils.is_torchao_available
    clear = getattr(probe, "cache_clear", lambda: None)
    clear()
    try:
        assert probe() is False
    finally:
        clear()


_MSLK_XFORMERS_PROBE = """
import importlib.util, json, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
mode = sys.argv[3]
if mode == "absent":
    # Block any host mslk while still keeping tmp site's xformers discoverable.
    real_find_spec = importlib.util.find_spec
    def _find_spec(name, package = None):
        if name == "mslk" or name.startswith("mslk."):
            return None
        return real_find_spec(name, package)
    importlib.util.find_spec = _find_spec
elif mode == "disabled":
    sys.modules["mslk"] = None
from core._torchao_stub import hide_xformers_built_for_another_torch
hide_xformers_built_for_another_torch()
out = {"visible": importlib.util.find_spec("xformers") is not None}
try:
    import xformers.ops
    out["import"] = "ok"
except Exception as exc:
    out["import"] = type(exc).__name__
import os
from core.inference.diffusion_attention import _ensure_backend_package
os.environ["UNSLOTH_DIFFUSION_ATTENTION_INSTALL"] = "auto"
out["refusal"] = _ensure_backend_package("xformers") if not out["visible"] else None
print(json.dumps(out))
"""


@pytest.mark.parametrize("mode", ["absent", "disabled", "present"])
def test_xformers_requiring_mslk_is_hidden_when_mslk_is_unavailable(tmp_path, mode):
    import json
    import subprocess
    from importlib.metadata import PackageNotFoundError, version

    try:
        version("torch")
    except PackageNotFoundError:
        pytest.skip(reason = "needs torch: the check reads the installed torch's version metadata")

    site = _fake_xformers(tmp_path, "torch>=1\nRequires-Dist: mslk")
    # PyPI mslk==0.0.0 placeholder has only dist-info and no mslk module; "present" adds one.
    mslk_dist = site / "mslk-0.0.0.dist-info"
    mslk_dist.mkdir()
    (mslk_dist / "METADATA").write_text("Metadata-Version: 2.1\nName: mslk\nVersion: 0.0.0\n")
    if mode == "present":
        (site / "mslk").mkdir()
        (site / "mslk" / "__init__.py").write_text("__version__ = '1.3.0'\n")

    result = subprocess.run(
        [sys.executable, "-c", _MSLK_XFORMERS_PROBE, str(site), str(_BACKEND), mode],
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert result.returncode == 0, result.stderr
    seen = json.loads(result.stdout.strip().splitlines()[-1])
    if mode in ("absent", "disabled"):
        assert seen["visible"] is False
        assert seen["import"] == "ModuleNotFoundError"
        assert "unsloth install-kernels xformers" in seen["refusal"]
    else:
        assert seen["visible"] is True
        assert seen["import"] == "ImportError"
    # The hide is silent: a startup line would only replace xFormers' own warning.
    assert "xformers" not in result.stderr.lower()


def test_hiding_xformers_also_tells_a_diffusers_that_is_already_loaded(monkeypatch):
    """It looks for xformers once, at its own import; a later lazy import of its attention code then failed with
    "import of xformers halted"."""
    import importlib.util

    from utils import wheel_utils

    loaded = types.ModuleType("diffusers.utils.import_utils")
    loaded._xformers_available = True
    monkeypatch.setitem(sys.modules, "diffusers.utils.import_utils", loaded)
    monkeypatch.setattr(_torchao_stub, "_xformers_hidden_reason", None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(
        wheel_utils, "xformers_torch_requirement_unmet", lambda: ("0.0.1", "==1.0", "2.0")
    )
    monkeypatch.setitem(sys.modules, "xformers", None)
    monkeypatch.delitem(sys.modules, "xformers")
    hide_xformers_built_for_another_torch()
    assert sys.modules["xformers"] is None
    assert loaded._xformers_available is False
