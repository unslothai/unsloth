# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib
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
    # Off macOS, unsloth_zoo initialises torch unless told not to.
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

from test_mlx_qwen4_moe import _as_mlx_lm_layout, _save_tiny_mlx_vlm, _tiny_tokenizer_json  # noqa: E402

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
    # Tiny packs draw random weights; seed them so the greedy run is reproducible.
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
    stock = sys.modules[_PACKAGE] if not fused else Q._VLM_PACKAGES[False][_PACKAGE]
    assert not Q._is_fused(stock)
    drafter = sys.modules[_DRAFTER + ".qwen4_exp_mtp"]
    assert drafter.QSAKVCache is stock.language.QSAKVCache
    assert (
        importlib.import_module(_DRAFTER + ".split").convert_qwen4_exp_fp8_weights.__module__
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
    with pytest.raises(ValueError, match = "MTP requires a Qwen4-Exp"):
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
    """Rigged so both models pick token 7 or 0: drafts are partly accepted and rejected."""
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


@pytest.mark.parametrize("width, spans", [(1, [1]), (6, [6]), (9, [5, 4]), (17, [6, 6, 5])])
def test_fused_verify_block_logits_equal_serial_decode(monkeypatch, packs, width, spans):
    """Multi-row and one-row decode differ at the last bit; the rigged table hides it."""
    import mlx_vlm.speculative.common as common
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.utils import load_model

    _serve(monkeypatch, True)
    verify_forward = common.verify_forward
    model = load_model(packs / "vlm")
    if mx.metal.is_available():
        # Row-exact kernels serve bfloat16/float16 rows.
        model.set_dtype(mx.bfloat16)
    lm = model.language_model
    shims = sys.modules[_PACKAGE + "._omlx.shims"]
    prompt = mx.array(np.random.default_rng(1).integers(2, 512, (1, 30)))
    block = mx.array(np.random.default_rng(2).integers(2, 512, (1, width)))
    calls = []
    native = type(lm).__call__

    def recorded(self, inputs, *args, **kwargs):
        calls.append(inputs.shape[1])
        return native(self, inputs, *args, **kwargs)

    monkeypatch.setattr(type(lm), "__call__", recorded)

    def prefilled():
        cache = make_prompt_cache(lm)
        mx.eval(lm(prompt, cache = cache).logits)
        return cache

    after = mx.array([[7]])
    serial_cache = prefilled()
    calls.clear()
    serial = mx.concatenate(
        [lm(block[:, i : i + 1], cache = serial_cache).logits[:, -1:] for i in range(block.shape[1])],
        axis = 1,
    )
    cache = prefilled()
    calls.clear()
    out, transaction = verify_forward(lm, block, cache)
    # Every chunk is two rows or more; an 8-row stride would leave a one-row tail.
    assert calls == spans, calls
    assert not shims.is_row_exact_armed()
    mx.eval(serial, out.logits)
    assert out.logits.shape == serial.shape
    assert mx.array_equal(out.logits, serial), float(mx.abs(out.logits - serial).max())
    transaction.commit(width)
    next_verified = lm(after, cache = cache).logits
    next_serial = lm(after, cache = serial_cache).logits
    assert mx.array_equal(next_verified, next_serial), float(
        mx.abs(next_verified - next_serial).max()
    )


def test_row_exact_quantized_linear_rows_equal_one_row_calls(monkeypatch):
    _serve(monkeypatch, True)
    shims = sys.modules[_PACKAGE + "._omlx.shims"]
    shims.install_row_exact_linear()
    linear = nn.QuantizedLinear(512, 256, bias = False, group_size = 64, bits = 4)
    x = mx.random.normal((1, 5, 512), key = mx.random.key(0))
    one_row = mx.concatenate([linear(x[:, i : i + 1]) for i in range(5)], axis = 1)
    with shims.row_exact_verify():
        assert shims.is_row_exact_armed()
        armed = linear(x)
    assert not shims.is_row_exact_armed()
    assert mx.array_equal(armed, one_row)
    assert mx.array_equal(
        linear(x),
        mx.quantized_matmul(
            x, linear.weight, linear.scales, linear.biases, transpose = True, group_size = 64, bits = 4
        ),
    )
    call = nn.QuantizedLinear.__call__
    assert call._unsloth_exact_route_of is not None and not hasattr(call, "__wrapped__")


def test_drafter_sizing_on_the_fused_target(monkeypatch, packs):
    from core.inference import mlx_memory

    _serve(monkeypatch, True)
    config = json.loads((packs / "vlm" / "config.json").read_text())
    # CPU MLX gathers experts in float32 only.
    weight_bytes, plan, _ = mlx_memory._drafter_sizing(
        config, mx.float32, (str(packs / "vlm"), True)
    )
    assert weight_bytes > 0 and plan


@pytest.mark.parametrize("settled", [(), (True,), (False,)])
def test_drafter_sizing_passes_fast_verify_and_the_checkpoint_format(monkeypatch, packs, settled):
    from core.inference import mlx_memory
    from unsloth_zoo.mlx import speculative

    _serve(monkeypatch, True)
    config = json.loads((packs / "vlm" / "config.json").read_text())
    built, native = [], speculative.native_mtp_drafter

    def record(path, target, **kwargs):
        built.append((target._config, kwargs))
        return native(path, target, **kwargs)

    monkeypatch.setattr(speculative, "native_mtp_drafter", record)
    mlx_memory._drafter_sizing(config, mx.float32, (str(packs / "vlm"), True, *settled))
    decision = {"fast_verify": settled[0]} if settled else {}
    assert built == [(config, {"lazy": True, **decision})]


@pytest.mark.parametrize("fused", [True, False])
def test_drafter_sizing_materializes_no_target_weights(monkeypatch, packs, fused):
    """The fused runtime's async_eval would materialize the target outside weightless_forward."""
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
    assert grown <= 2 * weight_bytes < target, (grown, weight_bytes, target)


@pytest.fixture(scope = "module")
def wide_pack(tmp_path_factory):
    env = pytest.MonkeyPatch()
    env.setenv(Q.FUSED_ENV, "0")
    Q.patch_qwen4_moe()
    path = tmp_path_factory.mktemp("qwen4_mtp_wide") / "vlm"
    mx.random.seed(5)
    np.random.seed(5)
    _save_tiny_mlx_vlm(
        path,
        ngram_vocab_size_base = 200003,
        num_experts = 64,
        moe_intermediate_size = 128,
        vocab_size = 4096,
    )
    _add_mtp_head(path)
    _tiny_tokenizer_json(path / "tokenizer.json")
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|im_end|>"})
    )
    env.undo()
    return path


def _evaluating_probes(monkeypatch):
    """CPU MLX skips Metal's forced-evaluation paths, so evaluate the probed caches here."""
    from core.inference import mlx_memory

    entries = mlx_memory._entries

    def evaluated(cache, *args, **kwargs):
        mx.eval([leaf.state for entry in cache for leaf in mlx_memory._sub_caches(entry)])
        return entries(cache, *args, **kwargs)

    monkeypatch.setattr(mlx_memory, "_entries", evaluated)


def _peak_of(run):
    import gc

    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    base = mx.get_active_memory()
    out = run()
    return out, mx.get_peak_memory() - base


def test_weightless_towers_hold_no_weights(monkeypatch, wide_pack):
    from core.inference import mlx_memory

    _serve(monkeypatch, True)
    config = json.loads((wide_pack / "config.json").read_text())
    for build in (
        lambda: mlx_memory._whole_model(config, mx.bfloat16),
        *(b for b, _, _ in mlx_memory._probe_models(config, mx.bfloat16)),
    ):
        tower = build()
        logical = sum(v.nbytes for _, v in tree_flatten(tower.parameters()))
        _, grown = _peak_of(lambda: mx.eval(tower.parameters()))
        assert logical > 32 * 2**20 and grown < logical / 50, (grown, logical)
        assert not any(type(m) is nn.Embedding for _, m in tower.named_modules())
        moduli = [
            m.ngram_heads_vocab_sizes
            for _, m in tower.named_modules()
            if hasattr(m, "ngram_heads_vocab_sizes")
        ]
        assert moduli and all(bool((x > 1).all()) for x in moduli)


def test_mtp_sizing_peak_stays_near_the_target_probe_when_forwards_evaluate(monkeypatch, wide_pack):
    from core.inference import mlx_memory

    _serve(monkeypatch, True)
    _evaluating_probes(monkeypatch)
    config = json.loads((wide_pack / "config.json").read_text())
    checkpoint = sum(f.stat().st_size for f in wide_pack.glob("*.safetensors"))
    source = (str(wide_pack), True)
    mlx_memory._probe(config, mx.float32, mlx_memory._PROBE_LONG, None)
    mlx_memory._drafter_sizing(config, mx.float32, source)
    _, off = _peak_of(lambda: mlx_memory._probe(config, mx.float32, mlx_memory._PROBE_LONG, None))
    (weight_bytes, plan, _), on = _peak_of(
        lambda: mlx_memory._drafter_sizing(config, mx.float32, source)
    )
    assert weight_bytes > 0 and plan
    assert off < checkpoint / 2 and on < checkpoint / 2, (off, on, checkpoint)
    assert on <= 1.5 * off + 2 * weight_bytes, (on, off, weight_bytes)


def test_engine_mtp_load_peak_stays_near_the_plain_load(monkeypatch, wide_pack):
    import gc

    from core.inference import mlx_inference as MI
    from core.inference import mlx_memory
    from utils.models.model_config import ModelConfig

    _serve(monkeypatch, True)
    _evaluating_probes(monkeypatch)
    monkeypatch.setattr(mlx_memory, "_runtime_dtype", lambda: mx.float32)
    if not mx.metal.is_available():
        # CPU MLX reports no Metal budget, and an unpriced drafter never attaches under auto.
        monkeypatch.setattr(MI, "mlx_memory_budget", lambda **_: 64 * 2**30)

    def load(mode):
        mlx_memory._clear_sizing_cache()  # a remembered size would skip the probes this test is about
        backend = MI.MLXInferenceBackend()
        _, peak = _peak_of(
            lambda: backend.load_model(
                ModelConfig.from_identifier(str(wide_pack)),
                max_seq_length = 2048,
                speculative_type = mode,
            )
        )
        kind = dict(backend.models.get(backend.active_model_name, {})).get("spec_drafter_kind")
        backend.unload_model(backend.active_model_name)
        del backend
        gc.collect()
        return peak, kind

    load("off")
    # A single load can peak higher on a busy macOS machine (seen once: 1.33x), so the smallest of three
    # counts. A real copy of the weights shows in all three.
    offs = [load("off") for _ in range(3)]
    ons = [load("auto") for _ in range(3)]
    assert {kind for _, kind in offs} == {None} and {kind for _, kind in ons} == {"mtp"}
    off, on = min(peak for peak, _ in offs), min(peak for peak, _ in ons)
    assert on <= 1.25 * off, (ons, offs)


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
    assert {k: remapped[k] for k in quantization} == quantization
    assert Q._remap_mtp_quantization(None) is None


@pytest.mark.parametrize("fused", [True, False])
def test_a_head_quantized_apart_from_the_pack_default_loads(monkeypatch, packs, fused):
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
