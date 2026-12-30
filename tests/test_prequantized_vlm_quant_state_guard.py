# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest
import tomllib
from packaging.requirements import Requirement

_ROOT = Path(__file__).resolve().parent.parent
_IMPORT_FIXES_PATH = _ROOT / "unsloth" / "import_fixes.py"
_PYPROJECT_PATH = _ROOT / "pyproject.toml"

# These only document the window and check pyproject; the detector never reads them.
BROKEN_RELEASES = ["5.4.0", "5.5.0", "5.5.1", "5.5.2", "5.5.3", "5.5.4"]
GOOD_RELEASES = ["4.57.6", "5.2.0", "5.3.0", "5.6.0", "5.6.2", "5.14.1", "5.17.0"]


def _load_import_fixes():
    spec = importlib.util.spec_from_file_location(
        "unsloth_import_fixes_quant_state_under_test", _IMPORT_FIXES_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope = "module")
def import_fixes():
    return _load_import_fixes()


def _install(
    monkeypatch,
    *,
    conversion_mapping = None,
    core_model_loading = None,
):
    fake = types.ModuleType("transformers")
    # `from transformers import X` falls back to sys.modules, so pin every submodule.
    for name, submodule in (
        ("conversion_mapping", conversion_mapping),
        ("core_model_loading", core_model_loading),
    ):
        if submodule is not None:
            setattr(fake, name, submodule)
        monkeypatch.setitem(sys.modules, f"transformers.{name}", submodule)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    return fake


def _module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _build_4x(monkeypatch):
    _install(monkeypatch)


def _build_pre_recursion(monkeypatch):
    _install(
        monkeypatch,
        conversion_mapping = _module("transformers.conversion_mapping"),
        core_model_loading = _module("transformers.core_model_loading"),
    )


def _build_broken(monkeypatch):
    def extract_weight_conversions_for_model(model):
        return []

    class WeightTransform:
        pass

    class PrefixChange:
        pass

    _install(
        monkeypatch,
        conversion_mapping = _module(
            "transformers.conversion_mapping",
            extract_weight_conversions_for_model = extract_weight_conversions_for_model,
        ),
        core_model_loading = _module(
            "transformers.core_model_loading",
            WeightTransform = WeightTransform,
            PrefixChange = PrefixChange,
        ),
    )


def _build_fixed_model_prefix(monkeypatch):
    def extract_weight_conversions_for_model(model, model_prefix = ""):
        return []

    _install(
        monkeypatch,
        conversion_mapping = _module(
            "transformers.conversion_mapping",
            extract_weight_conversions_for_model = extract_weight_conversions_for_model,
        ),
        core_model_loading = _module("transformers.core_model_loading"),
    )


def _build_fixed_with_submodel_prefix(monkeypatch):
    def extract_weight_conversions_for_model(model):
        return []

    class PrefixChange:
        def with_submodel_prefix(self, prefix):
            return self

    _install(
        monkeypatch,
        conversion_mapping = _module(
            "transformers.conversion_mapping",
            extract_weight_conversions_for_model = extract_weight_conversions_for_model,
        ),
        core_model_loading = _module("transformers.core_model_loading", PrefixChange = PrefixChange),
    )


def _build_fixed_scope_prefix(monkeypatch):
    def extract_weight_conversions_for_model(model):
        return []

    class WeightTransform:
        scope_prefix = None

    _install(
        monkeypatch,
        conversion_mapping = _module(
            "transformers.conversion_mapping",
            extract_weight_conversions_for_model = extract_weight_conversions_for_model,
        ),
        core_model_loading = _module(
            "transformers.core_model_loading", WeightTransform = WeightTransform
        ),
    )


def _build_broken_without_core_model_loading(monkeypatch):
    """Not observed upstream; covers a split of the two modules."""

    def extract_weight_conversions_for_model(model):
        return []

    _install(
        monkeypatch,
        conversion_mapping = _module(
            "transformers.conversion_mapping",
            extract_weight_conversions_for_model = extract_weight_conversions_for_model,
        ),
        core_model_loading = None,
    )


def _build_fixed_without_core_model_loading(monkeypatch):
    def extract_weight_conversions_for_model(model, model_prefix = ""):
        return []

    _install(
        monkeypatch,
        conversion_mapping = _module(
            "transformers.conversion_mapping",
            extract_weight_conversions_for_model = extract_weight_conversions_for_model,
        ),
        core_model_loading = None,
    )


def _build_no_transformers(monkeypatch):
    for name in (
        "transformers",
        "transformers.conversion_mapping",
        "transformers.core_model_loading",
    ):
        monkeypatch.setitem(sys.modules, name, None)


DEFECTIVE_BUILDS = [_build_broken, _build_broken_without_core_model_loading]
HEALTHY_BUILDS = [
    _build_4x,
    _build_pre_recursion,
    _build_fixed_model_prefix,
    _build_fixed_with_submodel_prefix,
    _build_fixed_scope_prefix,
    _build_fixed_without_core_model_loading,
    _build_no_transformers,
]


@pytest.mark.parametrize("build", DEFECTIVE_BUILDS, ids = lambda b: b.__name__)
def test_defective_build_is_detected(import_fixes, monkeypatch, build):
    build(monkeypatch)
    assert import_fixes._transformers_rescopes_submodule_prefix_renamings() is False
    assert import_fixes._transformers_drops_prequantized_vlm_quant_state() is True


@pytest.mark.parametrize("build", HEALTHY_BUILDS, ids = lambda b: b.__name__)
def test_healthy_build_is_not_flagged(import_fixes, monkeypatch, build):
    build(monkeypatch)
    assert import_fixes._transformers_rescopes_submodule_prefix_renamings() is True
    assert import_fixes._transformers_drops_prequantized_vlm_quant_state() is False


def test_an_unrecognisable_build_is_left_alone(import_fixes, monkeypatch):
    class Hostile:
        def __getattr__(self, name):
            raise RuntimeError("no introspection here")

    _install(
        monkeypatch,
        conversion_mapping = _module(
            "transformers.conversion_mapping",
            extract_weight_conversions_for_model = Hostile(),
        ),
        core_model_loading = _module("transformers.core_model_loading"),
    )
    assert import_fixes._transformers_drops_prequantized_vlm_quant_state() is False


def test_the_detector_never_reads_a_version(import_fixes, monkeypatch):
    """Main was 5.3.0.dev0 when broken and 5.6.0.dev0 when fixed."""
    for reported in ("5.3.0.dev0", "5.6.0.dev0", "5.17.0", "4.57.6", "not-a-version"):
        monkeypatch.setattr(
            import_fixes, "importlib_version", lambda name, reported = reported: reported
        )
        _build_broken(monkeypatch)
        assert import_fixes._transformers_drops_prequantized_vlm_quant_state() is True
        _build_fixed_scope_prefix(monkeypatch)
        assert import_fixes._transformers_drops_prequantized_vlm_quant_state() is False


def test_a_git_main_build_carrying_the_defect_is_warned(import_fixes, monkeypatch, caplog):
    monkeypatch.setattr(import_fixes, "importlib_version", lambda name: "5.3.0.dev0")
    monkeypatch.delenv("UNSLOTH_SKIP_TRANSFORMERS_QUANT_STATE_CHECK", raising = False)
    _build_broken(monkeypatch)
    with caplog.at_level(logging.WARNING):
        import_fixes.check_transformers_prequantized_vlm_quant_state()
    assert "quant_state" in caplog.text


def test_a_fixed_nightly_is_not_told_it_is_broken(import_fixes, monkeypatch, caplog):
    monkeypatch.setattr(import_fixes, "importlib_version", lambda name: "5.6.0.dev0")
    monkeypatch.delenv("UNSLOTH_SKIP_TRANSFORMERS_QUANT_STATE_CHECK", raising = False)
    _build_fixed_scope_prefix(monkeypatch)
    with caplog.at_level(logging.WARNING):
        import_fixes.check_transformers_prequantized_vlm_quant_state()
    assert "quant_state" not in caplog.text


def _uninstall_runtime_repair(import_fixes, monkeypatch):
    try:
        from transformers import conversion_mapping
    except Exception:
        return

    current = conversion_mapping.get_model_conversion_mapping
    while getattr(current, import_fixes._COMPOSITE_PREFIX_RENAMING_FLAG, False):
        unwrapped = getattr(current, "__wrapped__", None)
        if unwrapped is None:
            break
        current = unwrapped
    monkeypatch.setattr(conversion_mapping, "get_model_conversion_mapping", current)


def test_warning_names_the_cause_and_the_remedy(import_fixes, monkeypatch, caplog):
    monkeypatch.setattr(import_fixes, "importlib_version", lambda name: "5.5.4")
    monkeypatch.delenv("UNSLOTH_SKIP_TRANSFORMERS_QUANT_STATE_CHECK", raising = False)
    # Uninstall first: the stand-in conversion_mapping lacks get_model_conversion_mapping.
    _uninstall_runtime_repair(import_fixes, monkeypatch)
    _build_broken(monkeypatch)
    with caplog.at_level(logging.WARNING):
        import_fixes.check_transformers_prequantized_vlm_quant_state()
    text = caplog.text
    assert "5.5.4" in text
    assert "quant_state" in text
    assert "not be regenerated" in text.lower()
    assert "transformers>=5.6.0" in text
    assert "--no-deps" in text


def test_warning_silent_on_a_healthy_build(import_fixes, monkeypatch, caplog):
    monkeypatch.setattr(import_fixes, "importlib_version", lambda name: "5.17.0")
    monkeypatch.delenv("UNSLOTH_SKIP_TRANSFORMERS_QUANT_STATE_CHECK", raising = False)
    _build_fixed_scope_prefix(monkeypatch)
    with caplog.at_level(logging.WARNING):
        import_fixes.check_transformers_prequantized_vlm_quant_state()
    assert "quant_state" not in caplog.text


def test_env_var_silences_the_warning(import_fixes, monkeypatch, caplog):
    monkeypatch.setattr(import_fixes, "importlib_version", lambda name: "5.5.4")
    monkeypatch.setenv("UNSLOTH_SKIP_TRANSFORMERS_QUANT_STATE_CHECK", "1")
    _build_broken(monkeypatch)
    with caplog.at_level(logging.WARNING):
        import_fixes.check_transformers_prequantized_vlm_quant_state()
    assert "quant_state" not in caplog.text


def test_missing_transformers_never_raises(import_fixes, monkeypatch, caplog):
    def _boom(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(import_fixes, "importlib_version", _boom)
    monkeypatch.delenv("UNSLOTH_SKIP_TRANSFORMERS_QUANT_STATE_CHECK", raising = False)
    _build_no_transformers(monkeypatch)
    with caplog.at_level(logging.WARNING):
        import_fixes.check_transformers_prequantized_vlm_quant_state()
    assert "quant_state" not in caplog.text


def test_the_check_is_warn_only(import_fixes, monkeypatch):
    monkeypatch.delenv("UNSLOTH_SKIP_TRANSFORMERS_QUANT_STATE_CHECK", raising = False)
    for build in DEFECTIVE_BUILDS + HEALTHY_BUILDS:
        build(monkeypatch)
        assert import_fixes.check_transformers_prequantized_vlm_quant_state() is None


def _transformers_requirements():
    data = tomllib.loads(_PYPROJECT_PATH.read_text(encoding = "utf-8"))
    found = []
    for group in (data.get("project", {}).get("optional-dependencies", {}) or {}).values():
        for raw in group:
            try:
                req = Requirement(raw)
            except Exception:
                continue
            if req.name == "transformers":
                found.append(req)
    for raw in data.get("project", {}).get("dependencies", []) or []:
        try:
            req = Requirement(raw)
        except Exception:
            continue
        if req.name == "transformers":
            found.append(req)
    return found


def test_pyproject_still_allows_a_working_version():
    """unsloth_zoo caps transformers at 5.5.0 and Gemma 4 needs >= 5.5.0, so never exclude it."""
    reqs = _transformers_requirements()
    assert reqs, "no transformers requirement found in pyproject.toml"
    for req in reqs:
        assert any(
            req.specifier.contains(version, prereleases = True) for version in GOOD_RELEASES
        ), f"pyproject leaves no working transformers at all: {req}"
        assert req.specifier.contains("5.5.0", prereleases = True), (
            f"pyproject excludes 5.5.0 while unsloth_zoo still caps transformers at "
            f"5.5.0 and Gemma 4 requires >= 5.5.0, so this resolves backwards: {req}"
        )


def test_the_check_runs_after_the_torchaudio_guard():
    """The probe imports transformers: disable_torchaudio_if_cuda_mismatched must run first."""
    import ast

    source = (_ROOT / "unsloth" / "_gpu_init.py").read_text(encoding = "utf-8")
    order = []
    for node in ast.parse(source).body:
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
        ):
            order.append(node.value.func.id)
    assert "disable_torchaudio_if_cuda_mismatched" in order, order
    assert "check_transformers_prequantized_vlm_quant_state" in order, order
    assert order.index("check_transformers_prequantized_vlm_quant_state") > order.index(
        "disable_torchaudio_if_cuda_mismatched"
    ), "the quant_state check imports transformers and must not precede the torchaudio guard"


def test_warning_is_silent_once_the_runtime_repair_is_installed(import_fixes, monkeypatch, caplog):
    import logging as _logging

    monkeypatch.setattr(import_fixes, "importlib_version", lambda name: "5.5.4")
    monkeypatch.delenv("UNSLOTH_SKIP_TRANSFORMERS_QUANT_STATE_CHECK", raising = False)
    transformers = pytest.importorskip("transformers")
    conversion_mapping = pytest.importorskip("transformers.conversion_mapping")
    del transformers

    import_fixes.fix_transformers_composite_prefix_renaming()
    installed = getattr(
        conversion_mapping.get_model_conversion_mapping,
        import_fixes._COMPOSITE_PREFIX_RENAMING_FLAG,
        False,
    )
    if not installed:
        pytest.skip("this transformers is outside the defect window, so the repair declines")
    with caplog.at_level(_logging.WARNING):
        import_fixes.check_transformers_prequantized_vlm_quant_state()
    assert "quant_state" not in caplog.text


def test_the_check_is_called_once_and_after_the_repair():
    """Run after the composite prefix repair, since a logged warning cannot be retracted."""
    import ast

    source = (_ROOT / "unsloth" / "_gpu_init.py").read_text(encoding = "utf-8")
    order = [
        node.value.func.id
        for node in ast.parse(source).body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
    ]
    assert order.count("check_transformers_prequantized_vlm_quant_state") == 1, (
        "the quant_state check must be called exactly once; a call before the repair warns "
        "about a version the repair then fixes"
    )
    assert order.index("check_transformers_prequantized_vlm_quant_state") > order.index(
        "fix_transformers_composite_prefix_renaming"
    ), "the check reads the live attribute, so it has to run after the repair installs"


def _install_repaired(monkeypatch, import_fixes, flag_name):
    _build_broken(monkeypatch)
    import sys as _sys

    conversion_mapping = _sys.modules["transformers.conversion_mapping"]

    def get_model_conversion_mapping(model):
        return []

    setattr(get_model_conversion_mapping, getattr(import_fixes, flag_name), True)
    conversion_mapping.get_model_conversion_mapping = get_model_conversion_mapping


@pytest.mark.parametrize(
    "flag_name",
    ["_COMPOSITE_PREFIX_RENAMING_FLAG", "_ZOO_COMPOSITE_PREFIX_RENAMING_FLAG"],
)
def test_either_repair_silences_the_warning(import_fixes, monkeypatch, caplog, flag_name):
    """When unsloth_zoo installs first, only the zoo mark is on the function."""
    monkeypatch.setattr(import_fixes, "importlib_version", lambda name: "5.5.4")
    monkeypatch.delenv("UNSLOTH_SKIP_TRANSFORMERS_QUANT_STATE_CHECK", raising = False)
    _install_repaired(monkeypatch, import_fixes, flag_name)
    with caplog.at_level(logging.WARNING):
        import_fixes.check_transformers_prequantized_vlm_quant_state()
    assert "quant_state" not in caplog.text


def test_an_unmarked_wrapper_does_not_count_as_repaired(import_fixes, monkeypatch, caplog):
    monkeypatch.setattr(import_fixes, "importlib_version", lambda name: "5.5.4")
    monkeypatch.delenv("UNSLOTH_SKIP_TRANSFORMERS_QUANT_STATE_CHECK", raising = False)
    _build_broken(monkeypatch)
    import sys as _sys

    _sys.modules["transformers.conversion_mapping"].get_model_conversion_mapping = lambda model: []
    with caplog.at_level(logging.WARNING):
        import_fixes.check_transformers_prequantized_vlm_quant_state()
    assert "quant_state" in caplog.text
