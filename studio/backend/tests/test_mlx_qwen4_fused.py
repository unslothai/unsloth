# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""oMLX's fused Qwen4 runtime (studio/backend/vendor/omlx_qwen4_exp) served as mlx_vlm.models.qwen4_exp.

On CPU MLX the Metal / NAX kernels cannot run, so these check registration, the opt-out, that both pack layouts load,
and that the vendored model's logits match the compat layer over mlx-vlm's own qwen4_exp within float32 rounding
(1e-4; the fused Metal kernels and the gathered-QSA prefill sum in another order), with the same top-1 token."""

from __future__ import annotations

import ast
import importlib
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm.models.qwen4_exp")

from mlx.utils import tree_flatten  # noqa: E402

from core.inference import mlx_qwen4_moe as Q  # noqa: E402

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_mlx_qwen4_moe import (  # noqa: E402
    _as_mlx_lm_layout,
    _save_tiny_mlx_vlm,
    test_mlx_vlm_processor_from_tokenizer_compat_without_remote_code as _processor_check,
)

_VENDOR = Path(__file__).resolve().parent.parent / "vendor" / "omlx_qwen4_exp"
_PACKAGE = "mlx_vlm.models.qwen4_exp"
_FUSION_LOG = "mlx_vlm.models.qwen4_exp.qwen4_exp"


def _serve(monkeypatch, fused: bool):
    monkeypatch.setenv(Q.FUSED_ENV, "1" if fused else "0")
    assert Q.patch_qwen4_moe()["mlx_vlm"] is True
    package = sys.modules[_PACKAGE]
    assert Q._is_fused(package) is fused
    return package


@pytest.fixture(autouse = True)
def _fused_after(monkeypatch):
    yield
    monkeypatch.delenv(Q.FUSED_ENV, raising = False)
    Q.patch_qwen4_moe()


def test_served_by_default_and_opt_out_restores_mlx_vlm(monkeypatch):
    import mlx_vlm.models
    import mlx_vlm.utils as V

    monkeypatch.delenv(Q.FUSED_ENV, raising = False)
    assert Q.fused_qwen4_enabled()
    Q.patch_qwen4_moe()
    fused = sys.modules[_PACKAGE]
    assert Q._is_fused(fused)
    assert Path(fused.__file__).parent == _VENDOR
    assert mlx_vlm.models.qwen4_exp is fused
    assert importlib.import_module(_PACKAGE + ".language").__file__.startswith(str(_VENDOR))
    assert V.MODEL_REMAPPING["qwen4_moe"] == "qwen4_exp"
    assert getattr(V.get_model_and_args, "_unsloth_qwen4_fused", False)
    assert V.get_model_and_args({"model_type": "qwen4_moe"})[0] is fused
    # No oMLX install: every omlx.* import is served from the vendored _omlx package.
    assert not any(name == "omlx" or name.startswith("omlx.") for name in sys.modules)

    for value in ("0", "false", "off"):
        monkeypatch.setenv(Q.FUSED_ENV, value)
        assert not Q.fused_qwen4_enabled()
    stock = _serve(monkeypatch, False)
    assert not Path(stock.__file__).is_relative_to(_VENDOR)
    assert mlx_vlm.models.qwen4_exp is stock
    assert importlib.import_module(_PACKAGE + ".config").__file__.startswith(
        str(Path(stock.__file__).parent)
    )
    assert V.get_model_and_args({"model_type": "qwen4_moe"})[0] is stock
    # Switching back reuses the loaded vendored package; repeated patching is idempotent.
    assert _serve(monkeypatch, True) is fused
    assert _serve(monkeypatch, True) is fused


def test_a_broken_vendored_package_falls_back_to_mlx_vlm(monkeypatch, tmp_path):
    stock = _serve(monkeypatch, False)
    cached = Q._VLM_PACKAGES.pop(True, None)
    (tmp_path / "__init__.py").write_text("raise ImportError('broken on purpose')\n")
    monkeypatch.setattr(Q, "_FUSED_DIR", tmp_path)
    try:
        monkeypatch.setenv(Q.FUSED_ENV, "1")
        assert Q.patch_qwen4_moe()["mlx_vlm"] is True
        assert sys.modules[_PACKAGE] is stock
    finally:
        if cached is not None:
            Q._VLM_PACKAGES[True] = cached


def test_vendored_sources_import_no_omlx():
    offenders = []
    for path in _VENDOR.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding = "utf-8"))):
            names = (
                [node.module or ""]
                if isinstance(node, ast.ImportFrom) and not node.level
                else [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else []
            )
            offenders += [f"{path.name}:{node.lineno}" for n in names if n.split(".")[0] == "omlx"]
    assert not offenders


@pytest.mark.skipif(mx.metal.is_available(), reason = "checks the non-Metal fallbacks")
def test_metal_and_nax_paths_are_off_without_metal(monkeypatch):
    _serve(monkeypatch, True)
    shims = importlib.import_module(_PACKAGE + "._omlx.shims")
    qsa_nax = importlib.import_module(_PACKAGE + ".qsa_nax")
    attn_fused = importlib.import_module(_PACKAGE + ".attn_fused")
    assert shims.is_nax_available() is False
    assert qsa_nax.nax_available() is False
    assert not shims.attention_fast.is_native_available()
    assert not shims.sparse_index_fast.has_symbol("qsa_topk_indices")
    assert attn_fused.ready(mx.bfloat16, 16, 2, 256, 64, 3) is False


@pytest.fixture(scope = "module")
def packs(tmp_path_factory):
    """Tiny packs saved by the compat layer over mlx-vlm's own qwen4_exp, in both layouts, with and without PLE."""
    env = pytest.MonkeyPatch()
    env.setenv(Q.FUSED_ENV, "0")
    Q.patch_qwen4_moe()
    root = tmp_path_factory.mktemp("qwen4_fused")
    _save_tiny_mlx_vlm(root / "vlm")
    _as_mlx_lm_layout(root / "vlm", root / "lm")
    _save_tiny_mlx_vlm(root / "vlm_no_ple", ple_layer_ids = [])
    _as_mlx_lm_layout(root / "vlm_no_ple", root / "lm_no_ple")
    env.undo()
    return root


_IDS = np.random.default_rng(6).integers(2, 512, (1, 24))


def _full(model):
    out = model.language_model(mx.array(_IDS))
    return np.array(getattr(out, "logits", out).astype(mx.float32))


def _cached(model, steps = 4):
    """Prefill all but the last `steps` tokens, then decode those one at a time."""
    lm = model.language_model
    cache = lm.make_cache()
    split = _IDS.shape[1] - steps
    rows = [lm(mx.array(_IDS[:, :split]), cache = cache)]
    rows += [lm(mx.array(_IDS[:, i : i + 1]), cache = cache) for i in range(split, _IDS.shape[1])]
    rows = [getattr(r, "logits", r)[:, -1].astype(mx.float32) for r in rows]
    return np.array(mx.stack(rows, axis = 1))


@pytest.mark.parametrize("pack", ["vlm", "lm", "vlm_no_ple", "lm_no_ple"])
def test_fused_logits_equal_the_mlx_vlm_path(monkeypatch, caplog, packs, pack):
    from mlx_vlm.utils import load_model

    _serve(monkeypatch, False)
    stock = load_model(packs / pack)
    ref_full, ref_cached = _full(stock), _cached(stock)
    assert np.isfinite(ref_full).all()

    _serve(monkeypatch, True)
    with caplog.at_level(logging.INFO, logger = _FUSION_LOG):
        fused = load_model(packs / pack)
    assert type(fused).__module__ == _PACKAGE + ".qwen4_exp"
    # The load-time fusions ran (compiled decode paths for every hyper-connection) and fell back cleanly.
    assert any("compiled decode paths" in r.getMessage() for r in caplog.records)
    # Float32 rounding only: on Metal the fused kernels reduce in another order (max abs diff ~3e-5), and through the
    # cache the vendored gathered-QSA prefill (prompt past indexer_budget) does on CPU too.
    full = _full(fused)
    np.testing.assert_allclose(full, ref_full, rtol = 1e-4, atol = 1e-4)
    assert (full.argmax(-1) == ref_full.argmax(-1)).all()
    out = _cached(fused)
    np.testing.assert_allclose(out, ref_cached, rtol = 1e-4, atol = 1e-4)
    assert (out.argmax(-1) == ref_cached.argmax(-1)).all()
    np.testing.assert_allclose(out[:, -1], ref_full[:, -1], rtol = 1e-4, atol = 1e-4)


def test_mlx_lm_layout_quantization_aliases(monkeypatch, packs):
    from mlx_vlm.utils import load_model

    _serve(monkeypatch, True)
    model = load_model(packs / "lm")
    inject = "language_model.model.layers.0.attn_hyper_connection.block_inject_weight"
    assert model.quantization_path_aliases(inject) == (
        "model.layers.0.attn_hyper_connection.input_mix_weight_down",
    )
    shard = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.3"
    assert model.quantization_path_aliases(shard) == (
        "model.layers.1.ple.ple_embedding.ngram_embedding.3",
    )
    assert model.quantization_path_aliases("language_model.model.layers.0.mlp.gate") == ()


def test_replayed_sanitize_and_merged_save_reload(monkeypatch, packs, tmp_path):
    from mlx_vlm.utils import load_model, save_weights

    _serve(monkeypatch, True)
    model = load_model(packs / "lm_no_ple")
    ref = _full(model)
    # unsloth-zoo replays sanitize on a loaded model; it must only rename.
    model.sanitize(dict(tree_flatten(model.parameters())))
    np.testing.assert_array_equal(_full(model), ref)
    save_weights(tmp_path / "saved", model)
    shutil.copy(packs / "lm_no_ple" / "config.json", tmp_path / "saved")
    np.testing.assert_array_equal(_full(load_model(tmp_path / "saved")), ref)


def test_processor_still_reads_tokenizer_compat(monkeypatch, tmp_path):
    _serve(monkeypatch, False)
    _serve(monkeypatch, True)
    _processor_check(tmp_path)
