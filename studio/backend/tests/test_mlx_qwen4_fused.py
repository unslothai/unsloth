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
    native = sys.modules.get("mlx_vlm.models.qwen4_moe") if Q._has_native_qwen4_moe() else None
    assert V.get_model_and_args({"model_type": "qwen4_moe"})[0] is (native or stock)
    # Switching back reuses the loaded vendored package; repeated patching is idempotent.
    assert _serve(monkeypatch, True) is fused
    assert _serve(monkeypatch, True) is fused


def test_studio_skips_the_fused_runtime_the_bare_patch_serves(monkeypatch, packs):
    import mlx_vlm.utils as V
    from core.inference.mlx_model_support import install_mlx_model_aliases

    monkeypatch.delenv(Q.FUSED_ENV, raising = False)
    install_mlx_model_aliases()
    assert not Q._is_fused(sys.modules[_PACKAGE])
    for value, fused in (("1", True), ("0", False)):
        monkeypatch.setenv(Q.FUSED_ENV, value)
        install_mlx_model_aliases()
        assert Q._is_fused(sys.modules[_PACKAGE]) is fused
    # A model card's patch_qwen4_moe(), on an mlx-vlm without its own qwen4_moe.
    monkeypatch.delenv(Q.FUSED_ENV)
    monkeypatch.setattr(
        V, "MODEL_REMAPPING", {k: v for k, v in V.MODEL_REMAPPING.items() if k != "qwen4_moe"}
    )
    for name in Q._NATIVE_MODULES:
        monkeypatch.setitem(sys.modules, name, None)
    assert not Q._has_native_qwen4_moe()
    assert Q.patch_qwen4_moe()["mlx_vlm"] is True
    assert Q._is_fused(sys.modules[_PACKAGE])
    loaded = sys.modules[type(V.load_model(packs / "vlm")).__module__]
    assert Path(loaded.__file__).resolve().is_relative_to(Q._FUSED_DIR)


def test_native_families_stay_on_mlx_vlm_qwen4_exp_while_fused_is_served(monkeypatch):
    import mlx_vlm.utils as V

    if not Q._has_native_qwen4_moe():
        pytest.skip("installed mlx-vlm has no native qwen4_moe")
    _serve(monkeypatch, True)
    stock = Q._VLM_PACKAGES[False]
    for name in ("mlx_vlm.models.qwen4_moe", "mlx_vlm.models.qwen4_moe_text"):
        assert importlib.import_module(name).Model.sanitize.__wrapped__ is (
            stock[_PACKAGE + ".qwen4_exp"].Model.sanitize.__wrapped__
        )
    assert importlib.import_module(_PACKAGE + ".ple_storage") is stock[_PACKAGE + ".ple_storage"]
    assert V.get_model_and_args({"model_type": "qwen4_moe"})[0] is sys.modules[_PACKAGE]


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


@pytest.mark.parametrize("pack", ["lm_no_ple", "lm"])
def test_replayed_sanitize_and_merged_save_reload(monkeypatch, packs, tmp_path, pack):
    from mlx_vlm.utils import load_model, save_weights

    _serve(monkeypatch, True)
    # Joined PLE shards (hosts of 192 GB or more) save as one table no build reads back.
    qwen4_exp = importlib.import_module("mlx_vlm.models.qwen4_exp.qwen4_exp")
    monkeypatch.setattr(qwen4_exp, "fuse_resident_ple_embeddings", lambda model: 0)
    model = load_model(packs / pack)
    ref = _full(model)
    # unsloth-zoo replays sanitize on a loaded model; it must only rename.
    model.sanitize(dict(tree_flatten(model.parameters())))
    np.testing.assert_array_equal(_full(model), ref)
    save_weights(tmp_path / "saved", model)
    shutil.copy(packs / pack / "config.json", tmp_path / "saved")
    np.testing.assert_array_equal(_full(load_model(tmp_path / "saved")), ref)


def test_processor_still_reads_tokenizer_compat(monkeypatch, tmp_path):
    _serve(monkeypatch, False)
    _serve(monkeypatch, True)
    _processor_check(tmp_path)


def _zoo(name):
    """An unsloth_zoo module, or skip; off macOS unsloth_zoo initialises torch unless told not to."""
    import os

    skip_init = "UNSLOTH_ZOO_DISABLE_GPU_INIT"
    if "unsloth_zoo" in sys.modules or skip_init in os.environ:
        return pytest.importorskip(name)
    os.environ[skip_init] = "1"
    try:
        return pytest.importorskip(name)
    finally:
        os.environ.pop(skip_init, None)


def _gated_residual(package):
    """A quantized hyper-connection block in the geometry the fused kernels take (4 streams, 64-aligned widths)."""
    import mlx.nn as nn

    language = importlib.import_module(_PACKAGE + ".language")
    from types import SimpleNamespace

    config = SimpleNamespace(hidden_size = 64, hc_count = 4, hc_lowrank = 64, rms_norm_eps = 1e-6)
    module = language.Qwen4ExpGatedResidual(config)
    nn.quantize(module, group_size = 64, bits = 4)
    module.set_dtype(mx.bfloat16)
    return module


def _zoo_generation_classes():
    """The QuantizedLinear subclasses unsloth-zoo swaps in for a generation, or stand-ins named like them."""
    import mlx.nn as nn

    classes = []
    try:
        zoo = _zoo("unsloth_zoo.mlx.inference")
        route = getattr(zoo, "_NAX_QMM_ROUTE", None)
        nax = zoo._nax_qmm_classes(
            *((route,) if route is not None else ()),
            nn.QuantizedLinear.__call__,
            nn.QuantizedEmbedding.as_linear,
        )
        classes += [nax[nn.QuantizedLinear]] if nax else []
        dense = zoo._dense_qmm_class(nn.QuantizedLinear.__call__)
        classes += [dense] if dense is not None else []
    except (pytest.skip.Exception, Exception):  # noqa: BLE001
        pass
    if not classes:
        classes = [
            type(
                "_NaxSmallMQuantizedLinear",
                (nn.QuantizedLinear,),
                {
                    "__module__": "unsloth_zoo.mlx.inference",
                    "_unsloth_nax_qmm_native": nn.QuantizedLinear,
                },
            )
        ]
    return classes


def test_fused_kernels_keep_zoo_generation_scope_projections(monkeypatch):
    """Studio holds unsloth-zoo's generation scopes around every request, and on GPUs with NAX its NAX scope swaps each
    eligible QuantizedLinear's class for its own subclass until the request ends. The fused hyper-connection layout
    check (and the exact hybrid projection) must still take those projections, or Studio decodes on the canonical
    path while plain mlx-vlm runs the kernels."""
    import mlx.nn as nn

    package = _serve(monkeypatch, True)
    hc_fused = importlib.import_module(_PACKAGE + ".hc_fused")
    hc_projection = importlib.import_module(_PACKAGE + ".hc_projection")
    module = _gated_residual(package)
    module.__dict__.pop("_omlx_hc_layout", None)
    assert hc_fused._check_static_layout(module) == mx.bfloat16
    down, inject = module.input_mix_weight_down, module.block_inject_weight
    stock_hybrid = hc_projection.compatible_projections(down, inject)
    for scoped in _zoo_generation_classes():
        assert scoped.__module__.startswith("unsloth_zoo.")
        for projection in (down, inject):
            projection.__class__ = scoped
        assert hc_fused._check_static_layout(module) == mx.bfloat16
        assert hc_projection.stock_quantized_linear(down)
        assert hc_projection.compatible_projections(down, inject) == stock_hybrid
        for projection in (down, inject):
            projection.__class__ = nn.QuantizedLinear
    # Any other subclass may compute something else, so it still refuses.
    foreign = type("Lora", (nn.QuantizedLinear,), {})
    down.__class__ = foreign
    assert not hc_projection.stock_quantized_linear(down)
    assert hc_fused._check_static_layout(module) is False
    down.__class__ = nn.QuantizedLinear
    assert hc_fused._check_static_layout(module) == mx.bfloat16


@pytest.mark.parametrize("layout", ["vlm", "lm"])
def test_zoo_norm_offset_replay_measures_no_shift(monkeypatch, tmp_path, layout):
    """unsloth-zoo replays a loaded checkpoint's sanitize on probes whose 1-D floats are all 0, then all 1, to find
    norm offsets a sanitizer adds (loader._restore_reapplied_offsets on load, the norm offsets an export subtracts).
    On the all-ones probe the vendored centering check sees a ones-centered checkpoint and logs that it canonicalized
    it ("median 1.0000"), but that output is the probe's: the measured offset is none, so zoo restores and subtracts
    nothing and the served norms are the real sanitize's. An mlx-lm-layout source is never replayed on load (its keys
    are not native); its measured shift is the mlx-lm fold sanitize undoes."""
    import copy

    import mlx.core as mx

    utils = _zoo("unsloth_zoo.mlx.utils")
    from mlx_vlm.utils import load_model

    _serve(monkeypatch, False)
    layer_types = ["linear_attention"] * 3 + ["indexed_attention"]
    _save_tiny_mlx_vlm(tmp_path / "vlm", num_hidden_layers = 8, layer_types = layer_types * 2)
    if layout == "lm":
        _as_mlx_lm_layout(tmp_path / "vlm", tmp_path / "lm")
    _serve(monkeypatch, True)
    model = load_model(tmp_path / layout)
    weights = dict(mx.load(str(tmp_path / layout / "model.safetensors")))
    served = dict(tree_flatten(model.parameters()))
    sanitized = copy.copy(model).sanitize(dict(weights))
    anchor = "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight"
    np.testing.assert_array_equal(
        np.array(sanitized[anchor].astype(mx.float32)), np.array(served[anchor].astype(mx.float32))
    )
    offsets = utils._mlx_measure_norm_offsets(
        lambda probe: copy.copy(model).sanitize(probe), weights
    )
    if layout == "vlm":
        # The load-time replay case: every key already native.
        assert offsets == {}
    else:
        # mlx-lm stores each Qwen4ExpRMSNorm as 1 + weight, which sanitize unfolds: a real, measured shift.
        assert offsets and set(offsets.values()) == {-1.0}
        assert "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight" in offsets
