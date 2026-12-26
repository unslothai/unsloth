# SPDX-License-Identifier: AGPL-3.0-only
"""The backfill must check the MRO, or it shadows an inherited default."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
IMPORT_FIXES = REPO_ROOT / "unsloth" / "import_fixes.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_import_fixes_dataclass_under_test", IMPORT_FIXES
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MODULE = _load_module()
_backfill_dataclass_defaults = _MODULE._backfill_dataclass_defaults
_transformers_configs_are_kw_only = _MODULE._transformers_configs_are_kw_only
ifx = _MODULE


def test_an_inherited_default_is_not_shadowed():
    class Base:
        window: int = 7

    class Child(Base):
        window: int

    assert _backfill_dataclass_defaults(Child) == []
    assert Child.window == 7


def test_a_genuinely_new_field_is_still_backfilled():
    class Base:
        window: int = 7

    class Child(Base):
        vision_config: object

    assert _backfill_dataclass_defaults(Child) == ["vision_config"]
    assert Child.vision_config is None


def test_an_inherited_method_of_the_same_name_counts_too():
    class Base:
        def helper(self):
            return 1

    class Child(Base):
        helper: object

    assert _backfill_dataclass_defaults(Child) == []
    assert Child().helper() == 1


class _KwOnlyConfig:
    """Stands in for transformers 5.5.1+, whose hook passes kw_only=True."""

    def __init_subclass__(cls, **kwargs):
        _fake_dataclass(cls, kw_only = True)


class _OrderedConfig:
    """Stands in for 5.4.0 to 5.5.0, whose hook does not."""

    def __init_subclass__(cls, **kwargs):
        _fake_dataclass(cls)


def _fake_dataclass(cls, **kwargs):
    return cls


def _config_without_readable_source():
    namespace = {}
    exec(
        compile(
            "class Config:\n    def __init_subclass__(cls, **kwargs):\n        pass\n",
            "<unsloth-test-no-source-on-disk>",
            "exec",
        ),
        namespace,
    )
    return namespace["Config"]


def _pretend_transformers_is(monkeypatch, version):
    module = types.ModuleType("transformers")
    module.__version__ = version
    monkeypatch.setitem(sys.modules, "transformers", module)


def test_the_source_beats_the_version_fallback(monkeypatch):
    _pretend_transformers_is(monkeypatch, "5.4.0")
    assert _transformers_configs_are_kw_only(_KwOnlyConfig) is True
    _pretend_transformers_is(monkeypatch, "5.5.1")
    assert _transformers_configs_are_kw_only(_OrderedConfig) is False


def test_unreadable_source_on_5_5_1_stands_down(monkeypatch):
    _pretend_transformers_is(monkeypatch, "5.5.1")
    assert _transformers_configs_are_kw_only(_config_without_readable_source())


def test_unreadable_source_falls_back_to_probing_the_behaviour(monkeypatch):
    monkeypatch.setattr(
        ifx,
        "_transformers_needs_bare_annotation_fix",
        lambda: True,
    )
    assert not _transformers_configs_are_kw_only(_config_without_readable_source())
    monkeypatch.setattr(
        ifx,
        "_transformers_needs_bare_annotation_fix",
        lambda: False,
    )
    assert _transformers_configs_are_kw_only(_config_without_readable_source())


def test_the_probe_answers_from_the_class_not_the_version(monkeypatch):
    for version in ("5.4.0", "5.5.0", "5.5.0.post1", "4.57.6", "9.9.9"):
        _pretend_transformers_is(monkeypatch, version)
        assert ifx._transformers_needs_bare_annotation_fix() is False, version


def test_the_probe_detects_a_config_that_raises(monkeypatch):
    class Raising:
        def __init_subclass__(cls, **kwargs):
            raise TypeError("non-default argument follows default argument")

    module = types.ModuleType("transformers.configuration_utils")
    module.PretrainedConfig = Raising
    monkeypatch.setitem(sys.modules, "transformers.configuration_utils", module)
    assert ifx._transformers_needs_bare_annotation_fix() is True


def test_an_unreadable_version_does_not_raise(monkeypatch):
    for version in ("not-a-version", "", None):
        _pretend_transformers_is(monkeypatch, version)
        assert _transformers_configs_are_kw_only(_config_without_readable_source()), repr(version)
    monkeypatch.setitem(sys.modules, "transformers", None)
    assert _transformers_configs_are_kw_only(_config_without_readable_source())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
