# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""--quantization is checked before the checkpoint load, and several quants share one load."""

import ast
import sys
import types
from pathlib import Path

import typer
from typer.testing import CliRunner

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


class _FakeBackend:
    def __init__(self):
        self.loaded = False
        self.gguf_kwargs = None

    def load_checkpoint(self, **kwargs):
        self.loaded = True
        return True, "loaded"

    def export_gguf(self, **kwargs):
        self.gguf_kwargs = kwargs
        return True, "exported", "/tmp/out"

    def export_merged_model(self, **kwargs):
        return True, "exported", "/tmp/out"


def _run(monkeypatch, fmt, *args):
    from unsloth_cli.commands import export as export_mod

    backend = _FakeBackend()
    fake_core = types.SimpleNamespace(ExportBackend = lambda: backend)
    monkeypatch.setitem(sys.modules, "studio.backend.core.export", fake_core)
    app = typer.Typer()
    app.command()(export_mod.export)
    result = CliRunner().invoke(app, ["/tmp/ckpt", "/tmp/out", "--format", fmt, *args])
    return result, backend


def test_default_quant_is_q4_k_m(monkeypatch):
    result, backend = _run(monkeypatch, "gguf")
    assert result.exit_code == 0, result.output
    assert backend.gguf_kwargs["quantization_method"] == "Q4_K_M"


def test_single_quant_is_passed_as_a_string(monkeypatch):
    result, backend = _run(monkeypatch, "gguf", "-q", "Q8_0")
    assert result.exit_code == 0, result.output
    assert backend.gguf_kwargs["quantization_method"] == "Q8_0"


def test_several_quants_share_one_load(monkeypatch):
    result, backend = _run(monkeypatch, "gguf", "-q", "q4_k_m", "-q", "q8_0,q5_k_m", "-q", "q8_0")
    assert result.exit_code == 0, result.output
    assert backend.gguf_kwargs["quantization_method"] == ["Q4_K_M", "Q8_0", "Q5_K_M"]


def test_invalid_quant_fails_before_loading(monkeypatch):
    result, backend = _run(monkeypatch, "gguf", "-q", "q4_km")
    assert result.exit_code == 2
    assert "Invalid quantization 'q4_km'" in result.stderr
    assert not backend.loaded


def test_q3_k_xs_fails_before_loading(monkeypatch):
    # llama-quantize no longer accepts q3_k_xs (renamed to iq3_xs in llama.cpp)
    result, backend = _run(monkeypatch, "gguf", "-q", "q4_k_m,Q3_K_XS")
    assert result.exit_code == 2
    assert "Invalid quantization 'q3_k_xs'" in result.stderr
    assert not backend.loaded


def test_imatrix_quant_fails_before_loading(monkeypatch):
    result, backend = _run(monkeypatch, "gguf", "-q", "iq2_xxs")
    assert result.exit_code == 2
    assert "importance matrix" in result.stderr
    assert not backend.loaded


def test_quantization_without_gguf_warns_and_still_exports(monkeypatch):
    result, backend = _run(monkeypatch, "merged-16bit", "-q", "q8_0")
    assert result.exit_code == 0, result.output
    assert "only applies to --format gguf" in result.stderr
    assert backend.loaded and backend.gguf_kwargs is None


def test_merged_export_without_quantization_still_works(monkeypatch):
    result, backend = _run(monkeypatch, "merged-16bit")
    assert result.exit_code == 0, result.output


def _dict_keys(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return [key.value for key in node.value.keys]
    raise AssertionError(f"{name} not found in unsloth/save.py")


def test_quant_names_match_the_gguf_exporter():
    """The CLI copies save.py's names (importing it needs torch); they must not drift apart."""
    from unsloth_cli.commands.export import GGUF_IMATRIX_QUANTS, GGUF_QUANTS

    source = (_REPO_ROOT / "unsloth" / "save.py").read_text(encoding = "utf-8")
    tree = ast.parse(source)
    assert GGUF_QUANTS == _dict_keys(tree, "ALLOWED_QUANTS")
    assert GGUF_IMATRIX_QUANTS == _dict_keys(tree, "IMATRIX_QUANTS")
