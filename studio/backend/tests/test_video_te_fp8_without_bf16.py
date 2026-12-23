# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""T4 and RTX 20 cards have no bf16. LTX-2.3 still takes its hosted fp8 text encoder there: the weights stay fp8
and widen to the dtype the family computes in. CPU, tiny encoders."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("diffusers")

import core.inference.diffusion_precision as prec  # noqa: E402
import core.inference.diffusion_te_prequant as tpq  # noqa: E402
import core.inference.prequant_safetensors as ps  # noqa: E402
from core.inference import video as V  # noqa: E402
from core.inference.video_families import detect_video_family  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_video_te_quant_default import _umt5  # noqa: E402

FP8 = torch.float8_e4m3fn
T4 = types.SimpleNamespace(device = "cuda", dtype = torch.float16)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(tpq.TE_FP8_NO_BF16_ENV, raising = False)
    monkeypatch.setattr(tpq, "_no_bf16_card_tested", lambda target: target is T4)


def _family(name):
    return detect_video_family("", override = name)


def _settle(
    fam,
    target,
    scheme = None,
):
    return V.settle_video_te_quant(fam, scheme, base = fam.base_repo, speed_mode = None, target = target)


def _sources(fam, target, mode):
    return tpq.te_prequant_sources_for_base(fam, fam.base_repo, te_quant_mode = mode, target = target)


def test_plan_and_loader_take_the_hosted_fp8_encoder():
    fam = _family("ltx-2")
    scheme, auto, dropped = _settle(fam, T4)
    assert (str(scheme), auto, dropped) == ("fp8", True, False)
    assert "FP8" in _sources(fam, T4, scheme)["text_encoder"].filename
    assert "text_encoder" in _sources(fam, T4, "fp8")


def test_other_cards_other_families_and_the_switch_keep_the_full_encoder(monkeypatch):
    other = types.SimpleNamespace(device = "cuda", dtype = torch.float16)  # AMD, GTX 16
    mps = types.SimpleNamespace(device = "mps", dtype = torch.float16)
    fam = _family("ltx-2")
    for target in (other, mps):
        assert _settle(fam, target)[2] and not _sources(fam, target, "fp8")
    for name in ("hunyuanvideo-1.5", "wan2.2-ti2v-5b", "wan2.1-t2v-1.3b"):
        assert _settle(_family(name), T4)[2]
    assert not prec.te_quant_supported(T4, "fp8")  # the general rule is not loosened
    monkeypatch.setenv(tpq.TE_FP8_NO_BF16_ENV, "0")
    assert _settle(fam, T4)[2] and not _sources(fam, T4, "fp8")


@pytest.mark.parametrize("kind", ["pipeline", "gguf"])
@pytest.mark.parametrize(
    "scheme, custom, runs", [("fp8", False, True), ("fp8", True, False), ("int8", False, False)]
)
def test_a_request_the_loader_cannot_serve_is_refused_before_the_download(
    monkeypatch, kind, scheme, custom, runs
):
    monkeypatch.delenv("UNSLOTH_DIFFUSION_ALLOW_PRECISION_FALLBACK", raising = False)
    fam = _family("ltx-2")
    base = "someone/ltx2-finetune" if custom else fam.base_repo
    repos = (
        dict(checkpoint_repo = base)
        if kind == "pipeline"
        else dict(checkpoint_repo = "unsloth/LTX-2.3-GGUF", base_repo = base)
    )
    monkeypatch.setattr(V, "resolve_diffusion_device_target", lambda **kwargs: T4)
    check = lambda: V.assert_video_precision_available(  # noqa: E731
        fam, model_kind = kind, text_encoder_quant = scheme, **repos
    )
    assert (
        bool(tpq.te_prequant_sources_for_base(fam, base, te_quant_mode = scheme, target = T4)) == runs
    )
    if runs:
        check()
    else:
        with pytest.raises(RuntimeError, match = "text_encoder_quant"):
            check()


def test_the_hosted_file_is_priced_as_stored(monkeypatch):
    monkeypatch.setattr(tpq, "te_prequant_sources_confirmed", lambda *a, **k: True)
    fam = _family("ltx-2")
    scale = tpq.te_prequant_budget_scale(
        fam, te_quant_mode = _settle(fam, T4)[0], target = T4, base = fam.base_repo
    )
    assert scale == tpq.TE_PREQUANT_BUDGET_SCALE


def test_a_hosted_fp8_encoder_answers_an_explicit_request_on_a_t4():
    enc = torch.nn.Linear(2, 2)
    setattr(enc, tpq.TE_PREQUANT_SCHEME_ATTR, "fp8")
    pipe = types.SimpleNamespace(text_encoder = enc)
    out = prec.quantize_text_encoders(pipe, T4, mode = "fp8", family = "ltx-2")
    assert out.mode == "fp8" and out.status == prec.RESOLVED_APPLIED
    dense = types.SimpleNamespace(text_encoder = torch.nn.Linear(2, 2))
    assert prec.quantize_text_encoders(dense, T4, mode = "fp8", family = "ltx-2").mode is None


def _gemma3():
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration

    torch.manual_seed(0)
    text = dict(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 3, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 16, query_pre_attn_scalar = 16, sliding_window = 8, pad_token_id = 0,
    )  # fmt: skip
    vision = dict(
        hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2, image_size = 16,
        patch_size = 8, vision_use_head = False,
    )  # fmt: skip
    config = Gemma3Config(text_config = text, vision_config = vision, mm_tokens_per_image = 1)
    return Gemma3ForConditionalGeneration(config).eval()


def _hosted(
    tmp_path,
    model,
    base,
    component = "text_encoder",
):
    """The hosted layout: Linear weights fp8, everything else bf16."""
    from safetensors.torch import save_file

    linears = {
        f"{n}.weight"
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and not n.endswith((".wo", "lm_head"))
    }
    state = {
        k: (v.to(FP8) if k in linears else v.to(torch.bfloat16) if v.is_floating_point() else v)
        .clone()
        .contiguous()
        for k, v in model.state_dict().items()
    }
    meta = {"scheme": "fp8", "component": component, "base_model_id": base}
    meta["te_class"] = type(model).__name__
    header = {
        ps.UNSLOTH_FORMAT_KEY: tpq.TE_PREQUANT_FORMAT,
        ps.UNSLOTH_METADATA_KEY: json.dumps(meta),
        "tensor_names": json.dumps(sorted(state)),
        **{n: json.dumps({"_type": "Tensor"}) for n in state},
    }
    path = tmp_path / "te-FP8.safetensors"
    save_file(state, str(path), metadata = header)
    model.config.save_pretrained(tmp_path / component)
    return path, state


@pytest.mark.parametrize("make, dtype", [(_gemma3, torch.float32), (_umt5, torch.float16)])
def test_the_weights_stay_fp8_and_compute_as_the_widened_ones(monkeypatch, tmp_path, make, dtype):
    monkeypatch.setenv(tpq.ALLOW_LOCAL_PREQUANT_PATH_ENV, str(tmp_path))
    monkeypatch.setattr(tpq, "_keeps_bf16_weights_mapped", lambda: True)
    want = make()
    path, state = _hosted(tmp_path, want, str(tmp_path))
    got = tpq.load_prequant_text_encoder(
        str(tmp_path),
        "text_encoder",
        tpq.TePrequantSource(kind = "path", location = str(path)),
        dtype = dtype,
        scheme = "fp8",
        local_files_only = True,
    )
    assert got is not None and got.dtype == dtype
    assert sum(m.weight.dtype == FP8 for m in got.modules() if type(m) is torch.nn.Linear) > 5
    # the same stored values, widened up front as the full encoder is loaded
    want.load_state_dict(
        {k: v.float() if v.is_floating_point() else v for k, v in state.items()}, strict = True
    )
    want = want.to(dtype)
    if dtype is torch.float16:  # T5 keeps its last projection in float32
        for name, module in want.named_modules():
            if name.endswith(".wo"):
                module.float()
    ids = torch.arange(1, 13).reshape(1, -1)
    with torch.no_grad():
        a = want(input_ids = ids, output_hidden_states = True).hidden_states
        b = got(input_ids = ids, output_hidden_states = True).hidden_states
    assert a[-1].dtype == b[-1].dtype == dtype and torch.equal(a[-1], b[-1])
    assert all((x - y).abs().max() < 1e-6 for x, y in zip(a, b))
