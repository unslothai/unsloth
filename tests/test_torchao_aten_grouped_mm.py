# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from unsloth import import_fixes as IF  # noqa: E402


def test_a_present_op_is_reported_as_present():
    assert IF._torch_op_is_missing("aten", "mm") is False


def test_an_absent_op_is_reported_as_missing():
    assert IF._torch_op_is_missing("aten", "_unsloth_definitely_not_an_op") is True


def test_an_op_in_an_unknown_namespace_is_missing():
    assert IF._torch_op_is_missing("unsloth_no_such_namespace", "_grouped_mm") is True


def test_a_non_attribute_error_means_do_not_touch_it(monkeypatch):
    class Exploding:
        def __getattr__(self, item):
            raise RuntimeError("something else entirely")

    monkeypatch.setattr(torch.ops, "aten", Exploding(), raising = False)
    assert IF._torch_op_is_missing("aten", "_grouped_mm") is False


@pytest.mark.skipif(
    not hasattr(torch.ops.aten, "_grouped_mm"),
    reason = "this torch is missing the op; see the live test",
)
def test_it_does_nothing_when_torch_already_has_the_op():
    before = torch.ops.aten._grouped_mm
    assert IF._ensure_aten_grouped_mm("detail") is False
    assert torch.ops.aten._grouped_mm is before


@pytest.mark.skipif(
    not hasattr(torch.ops.aten, "_grouped_mm"),
    reason = "this torch is missing the op; see the live test",
)
def test_the_real_operator_still_works_afterwards():
    IF._ensure_aten_grouped_mm("detail")
    assert callable(torch.ops.aten._grouped_mm)
    assert "offs" in str(torch.ops.aten._grouped_mm.default._schema)


def test_it_never_registers_twice(monkeypatch):
    monkeypatch.setattr(IF, "_aten_grouped_mm_library", object())
    assert IF._ensure_aten_grouped_mm("detail") is False


def test_the_placeholder_schema_matches_upstream():
    s = IF._ATEN_GROUPED_MM_SCHEMA
    assert s.startswith("_grouped_mm(Tensor self, Tensor mat2")
    for kwarg in ("Tensor? offs=None", "Tensor? bias=None", "ScalarType? out_dtype=None"):
        assert kwarg in s, kwarg
    assert s.endswith("-> Tensor")


def test_the_schema_parses_as_a_real_torch_schema():
    """A private namespace leaves aten alone on a healthy machine."""
    lib = torch.library.Library("unsloth_schema_probe", "FRAGMENT")
    try:
        lib.define(IF._ATEN_GROUPED_MM_SCHEMA)
        assert hasattr(torch.ops.unsloth_schema_probe, "_grouped_mm")
    finally:
        del lib


def test_the_placeholder_refuses_to_compute_rather_than_guessing():
    lib = torch.library.Library("unsloth_refuse_probe", "FRAGMENT")
    try:
        lib.define(IF._ATEN_GROUPED_MM_SCHEMA)

        def _refuse(
            self,
            mat2,
            offs = None,
            bias = None,
            out_dtype = None,
        ):
            raise RuntimeError("Unsloth: placeholder, cannot be used")

        lib.impl("_grouped_mm", _refuse, "CompositeExplicitAutograd")
        a = torch.ones(4, 4)
        b = torch.ones(1, 4, 4)
        with pytest.raises(RuntimeError, match = "placeholder"):
            torch.ops.unsloth_refuse_probe._grouped_mm(a, b)
    finally:
        del lib


def test_the_subprocess_fix_covers_the_op_too():
    """vLLM's inspector child skips in-process patches."""
    src = IF._subprocess_sitecustomize_source()
    assert "torch.ops.aten._grouped_mm" in src
    assert "_grouped_mm(Tensor self, Tensor mat2" in src
    assert "CompositeExplicitAutograd" in src


def test_the_subprocess_fix_keeps_the_library_alive():
    """A torch.library.Library deregisters its schema once collected."""
    src = IF._subprocess_sitecustomize_source()
    assert "global _ATEN_LIBRARY" in src
    assert "_ATEN_LIBRARY = None" in src


def test_the_generated_sitecustomize_is_valid_python():
    import ast
    ast.parse(IF._subprocess_sitecustomize_source())


def test_the_subprocess_fix_never_aborts_interpreter_startup():
    src = IF._subprocess_sitecustomize_source()
    tail = src[src.index("_chain_to_the_real_sitecustomize()") :]
    assert "try:" in tail and "except Exception:" in tail


def test_the_symbol_fix_reports_the_op_as_one_of_its_patches():
    import inspect

    src = inspect.getsource(IF.fix_torchao_torch_symbol_skew)
    assert "_ensure_aten_grouped_mm" in src
    assert 'patched.append("aten::_grouped_mm")' in src


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
