# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4's native MTP head (mtp.* tensors in a qwen4_moe pack) drafting through Studio's MLX speculative path.

On CPU MLX: the head is found and built for a qwen4_moe target under the vendored (fused) runtime and mlx-vlm's own
qwen4_exp, in both pack layouts, and greedy speculative output equals greedy output without a drafter. The drafter and
verify level is driven as Studio's MLX engine drives it (resolve_speculation, build_draft, SpeculativeDraft.prepare,
then mlx-vlm's generate_step with the draft); a full engine load needs Metal for its memory pricing."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm.models.qwen4_exp")
pytest.importorskip("mlx_vlm.speculative.drafters.qwen4_exp_mtp")

_SKIP_INIT = "UNSLOTH_ZOO_DISABLE_GPU_INIT"
if "unsloth_zoo" not in sys.modules and _SKIP_INIT not in os.environ:
    # Off macOS, unsloth_zoo initialises torch unless told not to; its MLX modules need none of it.
    os.environ[_SKIP_INIT] = "1"
    try:
        pytest.importorskip("unsloth_zoo.mlx.speculative")
    finally:
        os.environ.pop(_SKIP_INIT, None)
else:
    pytest.importorskip("unsloth_zoo.mlx.speculative")

import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from core.inference import mlx_qwen4_moe as Q  # noqa: E402
from core.inference import mlx_speculative as MS  # noqa: E402

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_mlx_qwen4_moe import _as_mlx_lm_layout, _save_tiny_mlx_vlm  # noqa: E402

_PACKAGE = "mlx_vlm.models.qwen4_exp"
_DRAFTER = "mlx_vlm.speculative.drafters.qwen4_exp_mtp"


def _serve(monkeypatch, fused: bool):
    monkeypatch.setenv(Q.FUSED_ENV, "1" if fused else "0")
    assert Q.patch_qwen4_moe()["mlx_vlm"] is True
    assert Q._is_fused(sys.modules[_PACKAGE]) is fused


@pytest.fixture(autouse = True)
def _fused_after(monkeypatch):
    yield
    monkeypatch.delenv(Q.FUSED_ENV, raising = False)
    Q.patch_qwen4_moe()


def _add_mtp_head(pack: Path):
    """Appends a random 8-bit Qwen4 MTP head as mtp.* tensors, with mtp.* quantization entries, as the released
    oQ4e-mtp packs store it."""
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp import Model, ModelConfig

    config = json.loads((pack / "config.json").read_text())
    config["text_config"]["mtp_num_hidden_layers"] = 1
    mx.random.seed(11)
    head = Model(
        ModelConfig.from_dict({"model_type": "qwen4_exp_mtp", "text_config": config["text_config"]})
    )
    eight = {"group_size": 32, "bits": 8, "mode": "affine"}
    nn.quantize(
        head,
        group_size = 32,
        bits = 8,
        class_predicate = lambda p, m: hasattr(m, "to_quantized")
        and not p.endswith("mlp.gate")
        and m.weight.shape[-1] % 32 == 0,
    )
    weights = dict(mx.load(str(pack / "model.safetensors")))
    weights.update(("mtp." + k, v) for k, v in tree_flatten(head.parameters()))
    for path, module in head.named_modules():
        if "scales" in module:
            config["quantization"]["mtp." + path] = eight
    mx.save_safetensors(str(pack / "model.safetensors"), weights, metadata = {"format": "mlx"})
    (pack / "config.json").write_text(json.dumps(config))


@pytest.fixture(scope = "module")
def packs(tmp_path_factory):
    env = pytest.MonkeyPatch()
    env.setenv(Q.FUSED_ENV, "0")
    Q.patch_qwen4_moe()
    root = tmp_path_factory.mktemp("qwen4_mtp")
    # The tiny packs draw random weights: seed them so the rigged greedy run is the same whatever ran before.
    mx.random.seed(5)
    np.random.seed(5)
    _save_tiny_mlx_vlm(root / "plain")
    _as_mlx_lm_layout(root / "plain", root / "lm")
    _save_tiny_mlx_vlm(root / "vlm")
    _add_mtp_head(root / "vlm")
    _add_mtp_head(root / "lm")
    env.undo()
    return root


@pytest.mark.parametrize("fused", [True, False])
def test_drafter_registered_for_qwen4_moe(monkeypatch, fused):
    from mlx_vlm.speculative.drafters.mtp_split import MTP_SPLITTERS

    _serve(monkeypatch, fused)
    for model_type in Q.QWEN4_MOE_MODEL_TYPES:
        assert MTP_SPLITTERS[model_type] == MTP_SPLITTERS["qwen4_exp"]
    # The drafter is built on mlx-vlm's own qwen4_exp modules under either runtime.
    stock = sys.modules[_PACKAGE] if not fused else Q._VLM_PACKAGES[False][_PACKAGE]
    assert not Q._is_fused(stock)
    drafter = sys.modules[_DRAFTER + ".qwen4_exp_mtp"]
    assert drafter.QSAKVCache is stock.language.QSAKVCache
    assert (
        sys.modules[_DRAFTER + ".split"].convert_qwen4_exp_fp8_weights.__module__
        == _PACKAGE + ".fp8"
    )

    head = type("Head", (), {"args": type("Args", (), {"hc_count": 2})()})()
    check = drafter.Qwen4ExpMTPDraftModel.validate_target_compatibility

    def target(model_type, hc_count = 2):
        args = type("Args", (), {"model_type": model_type, "hc_count": hc_count})()
        return type("Target", (), {"language_model": type("LM", (), {"args": args})()})()

    for model_type in ("qwen4_moe", "qwen4_moe_text", "qwen4_exp_text"):
        check(head, target(model_type))
    with pytest.raises(ValueError, match = "hc_count"):
        check(head, target("qwen4_moe_text", hc_count = 4))
    with pytest.raises(ValueError, match = "Qwen4-Exp target"):
        check(head, target("llama"))


@pytest.mark.parametrize("fused", [True, False])
def test_a_pack_without_a_head_does_not_speculate(monkeypatch, packs, fused):
    from mlx_vlm.utils import load_model
    from unsloth_zoo.mlx.speculative import has_native_mtp_head, native_mtp_drafter

    _serve(monkeypatch, fused)
    plain = packs / "plain"
    assert not has_native_mtp_head(plain)
    assert native_mtp_drafter(str(plain), load_model(plain)) is None
    resolution = MS.resolve_speculation(
        "auto", None, model_dir = str(plain), target_name = "unsloth/tiny"
    )
    assert resolution == MS.SpecResolution("auto") and not resolution.speculative


def _rig_output_table(model):
    """One live row in a dense output table: the target and the head each pick token 7 or 0 by the sign of one
    projection, so drafts are accepted in part and rejected in part and every round takes both commit paths."""
    lm = model.language_model
    table = np.zeros((lm.args.vocab_size, lm.args.hidden_size), np.float32)
    table[7] = np.random.default_rng(3).standard_normal(lm.args.hidden_size)
    lm.lm_head = nn.Linear(lm.args.hidden_size, lm.args.vocab_size, bias = False)
    lm.lm_head.weight = mx.array(table).astype(mx.bfloat16)


def _greedy(
    model,
    ids,
    draft = None,
    tokens = 40,
):
    import importlib

    from unsloth_zoo.mlx.generate import SamplingParams

    kwargs = {}
    if draft is not None:
        draft.prepare(ids[0].tolist(), SamplingParams(temperature = 0.0), [])
        kwargs = {"draft_model": draft, "draft_kind": draft.draft_kind}
    ar = importlib.import_module("mlx_vlm.generate.ar")
    steps = ar.generate_step(
        ids, model, None, None, max_tokens = tokens, sampler = lambda x: mx.argmax(x, axis = -1), **kwargs
    )
    return [int(token) for token, _ in steps]


@pytest.mark.parametrize("fused", [True, False], ids = ["fused", "mlx_vlm"])
@pytest.mark.parametrize("pack", ["vlm", "lm"])
def test_greedy_speculative_output_equals_plain(monkeypatch, packs, fused, pack):
    from mlx_vlm.utils import load_model
    from unsloth_zoo.mlx.speculative import has_native_mtp_head

    _serve(monkeypatch, fused)
    path = packs / pack
    model = load_model(path)
    # The target drops the head's tensors; the drafter reads them from the checkpoint.
    assert type(model).__module__ == _PACKAGE + ".qwen4_exp"
    assert not any(k.startswith("mtp.") for k, _ in tree_flatten(model.parameters()))
    assert has_native_mtp_head(path)
    _rig_output_table(model)

    resolution = MS.resolve_speculation(
        "auto", None, model_dir = str(path), target_name = "unsloth/tiny"
    )
    assert resolution.sources == (MS.DrafterSource("mtp", str(path), True),)
    draft, kind, reason, _ = MS.build_draft(
        model, resolution, fits = lambda source: (True, None), draft_n_max = 3
    )
    assert (kind, reason) == ("mtp", None)
    assert type(draft.drafter.model).__name__ == "Qwen4ExpMTPDraftModel"

    ids = mx.array(np.random.default_rng(1).integers(2, 512, (1, 30)))
    plain = _greedy(model, ids)
    assert len(set(plain)) > 1 or plain[0] == 7
    assert _greedy(model, ids, draft) == plain
    assert 0 < draft.draft_n_accepted < draft.draft_n


def test_drafter_sizing_on_the_fused_target(monkeypatch, packs):
    """Studio prices an auto drafter before it attaches (mlx_memory._drafter_sizing): a weightless fused target and
    the lazily built head probed at two prompt lengths."""
    from core.inference import mlx_memory

    _serve(monkeypatch, True)
    config = json.loads((packs / "vlm" / "config.json").read_text())
    # CPU MLX gathers experts in float32 only.
    weight_bytes, plan, _ = mlx_memory._drafter_sizing(
        config, mx.float32, (str(packs / "vlm"), True)
    )
    assert weight_bytes > 0 and plan


@pytest.mark.parametrize("fused", [True, False])
def test_drafter_sizing_materializes_no_target_weights(monkeypatch, packs, fused):
    """The sizing target is weightless: its forward must stay lazy. The fused runtime commits its first layers
    eagerly (async_eval per layer), which outside weightless_forward evaluated the random target weights in full,
    tens of GB for a released pack, before the drafter attached."""
    from core.inference import mlx_memory

    _serve(monkeypatch, fused)
    config = json.loads((packs / "vlm" / "config.json").read_text())
    target = sum(
        v.nbytes for _, v in tree_flatten(mlx_memory._whole_model(config, mx.float32).parameters())
    )
    mx.clear_cache()
    mx.reset_peak_memory()
    base = mx.get_active_memory()
    weight_bytes, plan, _ = mlx_memory._drafter_sizing(
        config, mx.float32, (str(packs / "vlm"), True)
    )
    grown = mx.get_peak_memory() - base
    assert weight_bytes > 0 and plan
    # Only the head's own checkpoint tensors are read.
    assert grown <= 2 * weight_bytes < target, (grown, weight_bytes, target)


def test_mtp_quantization_entries_are_drafter_relative():
    quantization = {
        "group_size": 64,
        "bits": 4,
        "mtp.fc_embedding": {"group_size": 64, "bits": 8},
        "language_model.mtp.layers.0.self_attn.q_proj": {"group_size": 64, "bits": 8},
        "language_model.model.layers.0.mlp.gate": False,
    }
    remapped = Q._remap_mtp_quantization(quantization)
    assert remapped["fc_embedding"] == {"group_size": 64, "bits": 8}
    assert remapped["layers.0.self_attn.q_proj"] == {"group_size": 64, "bits": 8}
    # Everything already there stays, including the pack's own default and non-mtp entries.
    assert {k: remapped[k] for k in quantization} == quantization
    assert Q._remap_mtp_quantization(None) is None


@pytest.mark.parametrize("fused", [True, False])
def test_a_head_quantized_apart_from_the_pack_default_loads(monkeypatch, packs, fused):
    """The tiny packs default to 4-bit and carry an 8-bit head: the splitter must build the drafter at the head's bits."""
    import importlib

    from mlx_vlm.speculative.drafters.mtp_split import MTP_SPLITTERS

    _serve(monkeypatch, fused)
    path = packs / "vlm"
    config = json.loads((path / "config.json").read_text())
    assert config["quantization"]["bits"] == 4
    assert any(
        k.startswith("mtp.") and v["bits"] == 8
        for k, v in config["quantization"].items()
        if isinstance(v, dict)
    )
    module, name = MTP_SPLITTERS["qwen4_moe"].split(":")
    splitter = getattr(importlib.import_module(module), name)()
    head = splitter.load(path, source_config = config)
    head = head[0] if isinstance(head, tuple) else head
    bits = {m.bits for _, m in head.named_modules() if hasattr(m, "bits")}
    assert bits == {8}
