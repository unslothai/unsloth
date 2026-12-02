# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""HunyuanImage-2.1 text trim on a tiny real diffusers transformer (CPU, fp32): the padded Qwen2.5-VL columns and an
empty ByT5 stream are dropped and the image output is unchanged (mask-equivalent)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")
hy = pytest.importorskip("diffusers.models.transformers.transformer_hunyuanimage")

from core.inference import diffusion_hunyuanimage_text_trim as trim  # noqa: E402

TEXT_LEN = 300  # stands in for the pipeline's 1000 Qwen2.5-VL rows (bucket 128)
GLYPH_LEN = 20  # stands in for ByT5's 128
TEXT_DIM = 24
GLYPH_DIM = 12


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(trim.TEXT_TRIM_ENV, raising = False)


def _model(seed = 0):
    torch.manual_seed(seed)
    model = hy.HunyuanImageTransformer2DModel(
        in_channels = 4,
        out_channels = 4,
        num_attention_heads = 2,
        attention_head_dim = 16,
        num_layers = 1,
        num_single_layers = 1,
        num_refiner_layers = 1,
        patch_size = (1, 1),
        text_embed_dim = TEXT_DIM,
        text_embed_2_dim = GLYPH_DIM,
        rope_axes_dim = (8, 8),
    )
    return model.eval()


def _mask(valid_per_row, total):
    """Right-padded masks as the tokenizers return them (int64)."""
    mask = torch.zeros(len(valid_per_row), total, dtype = torch.int64)
    for row, valid in enumerate(valid_per_row):
        mask[row, :valid] = 1
    return mask


def _inputs(
    valid = (37,),
    glyphs = (0,),
    seed = 1,
):
    g = torch.Generator().manual_seed(seed)
    batch = len(valid)
    mask_2 = _mask(glyphs, GLYPH_LEN)
    states_2 = torch.randn(batch, GLYPH_LEN, GLYPH_DIM, generator = g)
    # the pipeline's empty glyph stream is zeros with a zero mask
    states_2 = states_2 * mask_2[..., None]
    return dict(
        hidden_states = torch.randn(batch, 4, 4, 4, generator = g),
        timestep = torch.full((batch,), 500.0),
        encoder_hidden_states = torch.randn(batch, TEXT_LEN, TEXT_DIM, generator = g),
        encoder_attention_mask = _mask(valid, TEXT_LEN),
        encoder_hidden_states_2 = states_2,
        encoder_attention_mask_2 = mask_2,
        return_dict = False,
    )


def _run(model, kwargs):
    with torch.no_grad():
        return model(**kwargs)[0]


def _seen(model):
    """Text lengths each forward actually received (after the pre-hook)."""
    seen = []

    def hook(module, args, kwargs):
        seen.append(
            (
                int(kwargs["encoder_hidden_states"].shape[1]),
                int(kwargs["encoder_hidden_states_2"].shape[1]),
            )
        )

    model.register_forward_pre_hook(
        hook, with_kwargs = True
    )  # registered after the trim: runs after it
    return seen


def _installed(model):
    pipe = type("P", (), {})()
    pipe.transformer = model
    assert trim.install_for_pipe(pipe)
    return pipe


def test_bucket_length():
    assert trim.bucket_length(37, 1000) == 128
    assert trim.bucket_length(128, 1000) == 128
    assert trim.bucket_length(129, 1000) == 256
    assert trim.bucket_length(990, 1000) == 1000
    assert trim.bucket_length(0, 1000) == 128


def test_plain_prompt_drops_padding_and_the_empty_glyph_stream():
    model = _model()
    kwargs = _inputs(valid = (37,), glyphs = (0,))
    want = _run(model, kwargs)
    _installed(model)
    seen = _seen(model)
    calls = trim.call_count()
    got = _run(model, kwargs)
    assert seen == [(128, 0)]
    assert trim.call_count() == calls + 1
    assert torch.allclose(got, want, rtol = 0, atol = 1e-5), float((got - want).abs().max())


def test_glyph_prompt_keeps_its_glyph_stream():
    model = _model()
    kwargs = _inputs(valid = (60,), glyphs = (7,))
    want = _run(model, kwargs)
    _installed(model)
    seen = _seen(model)
    got = _run(model, kwargs)
    assert seen == [(128, GLYPH_LEN)]
    assert torch.allclose(got, want, rtol = 0, atol = 1e-5), float((got - want).abs().max())


def test_batch_keeps_the_union_of_valid_columns_and_matches_each_solo_render():
    model = _model()
    kwargs = _inputs(valid = (20, 150), glyphs = (0, 0))
    want = _run(model, kwargs)
    _installed(model)
    seen = _seen(model)
    got = _run(model, kwargs)
    assert seen == [(256, 0)]  # 150 valid in row 1: the shorter row keeps masked columns
    assert torch.allclose(got, want, rtol = 0, atol = 1e-5), float((got - want).abs().max())


def test_column_zero_padding_everywhere_runs_untrimmed():
    # the refiner lets every query see key 0: a left-padded mask must keep its columns where they are
    model = _model()
    kwargs = _inputs(valid = (37,), glyphs = (5,))
    kwargs["encoder_attention_mask"] = kwargs["encoder_attention_mask"].flip(1)
    _installed(model)
    seen = _seen(model)
    _run(model, kwargs)
    assert seen == [(TEXT_LEN, GLYPH_LEN)]


def test_cfg_branch_of_a_glyph_render_keeps_the_glyph_stream():
    """The unconditional branch has no glyph, but its conditional sibling of the same step did: both keep the
    stream so the CFG router can stack the pair."""
    model = _model()
    cond = _inputs(valid = (60,), glyphs = (7,))
    uncond = _inputs(valid = (9,), glyphs = (0,), seed = 2)
    uncond["hidden_states"] = cond["hidden_states"]  # same latents object within a step
    _installed(model)
    seen = _seen(model)
    _run(model, cond)
    _run(model, uncond)
    assert seen == [(128, GLYPH_LEN), (128, GLYPH_LEN)]
    # next step (new latents): an unconditional-only call drops it again
    nxt = _inputs(valid = (9,), glyphs = (0,), seed = 3)
    _run(model, nxt)
    assert seen[-1] == (128, 0)


def test_quantized_glyph_projection_keeps_the_glyph_stream():
    class NotPlainLinear(torch.nn.Linear):
        pass

    model = _model()
    proj = model.context_embedder_2
    for name, child in list(proj.named_children()):
        if type(child) is torch.nn.Linear:
            new = NotPlainLinear(child.in_features, child.out_features, bias = child.bias is not None)
            new.load_state_dict(child.state_dict())
            setattr(proj, name, new)
    _installed(model)
    seen = _seen(model)
    _run(model, _inputs(valid = (37,), glyphs = (0,)))
    assert seen == [(128, GLYPH_LEN)]


def test_env_off_and_explicit_off_keep_the_padded_rows(monkeypatch):
    model = _model()
    pipe = _installed(model)
    seen = _seen(model)
    monkeypatch.setenv(trim.TEXT_TRIM_ENV, "0")
    _run(model, _inputs())
    assert seen == [(TEXT_LEN, GLYPH_LEN)]
    monkeypatch.delenv(trim.TEXT_TRIM_ENV)
    assert trim.install_for_pipe(pipe, explicit_off = True) is False
    assert not trim.installed(model)
    _run(model, _inputs())
    assert seen[-1] == (TEXT_LEN, GLYPH_LEN)


def test_other_classes_are_left_alone():
    pipe = type("P", (), {})()
    pipe.transformer = torch.nn.Linear(2, 2)
    assert trim.install_for_pipe(pipe) is False


def test_plan_is_read_once_per_prompt(monkeypatch):
    model = _model()
    kwargs = _inputs(valid = (37,), glyphs = (0,))
    _installed(model)
    columns = []
    real = trim._columns
    monkeypatch.setattr(trim, "_columns", lambda mask: columns.append(1) or real(mask))
    for _ in range(3):
        _run(model, kwargs)
    assert columns == [1]


def test_capture_safe_merge_takes_an_empty_glyph_stream():
    from core.inference.diffusion_capture_safe import merge_text_streams

    states = torch.randn(1, 5, 4)
    mask = torch.tensor([[True, True, True, False, False]])
    states_2 = torch.randn(1, 0, 4)
    mask_2 = torch.zeros(1, 0, dtype = torch.bool)
    merged, merged_mask = merge_text_streams(states, mask, states_2, mask_2)
    assert torch.equal(merged, states) and torch.equal(merged_mask, mask)


def test_registered_as_a_load_patch_for_the_hunyuanimage_class():
    from core.inference.diffusion_autoopt import patches as ap

    spec = next(s for s in ap.specs(ap.STAGE_LOAD) if s.name == "hunyuanimage_text_trim")
    assert spec.classes == ("HunyuanImageTransformer2DModel",)
    assert spec.env == trim.TEXT_TRIM_ENV


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU (CUDA or ROCm)")
@pytest.mark.parametrize("glyphs", [0, 7])
def test_bf16_on_the_device_stays_within_the_padded_calls_error(glyphs):
    """On the device's own bf16 attention kernels: the trimmed call is no further from the fp32 padded reference than
    the padded bf16 call is (plus a small margin), so the trim stays inside the bf16 floor."""
    ref_model = _model().to("cuda")
    kwargs = {
        k: (v.to("cuda") if torch.is_tensor(v) else v)
        for k, v in _inputs(valid = (37,), glyphs = (glyphs,)).items()
    }
    ref = _run(ref_model, kwargs).float()
    model = _model().to("cuda", torch.bfloat16)
    kw16 = {
        k: (v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in kwargs.items()
    }
    padded = _run(model, kw16).float()
    _installed(model)
    seen = _seen(model)
    trimmed = _run(model, kw16).float()
    assert seen == [(128, 0 if glyphs == 0 else GLYPH_LEN)]
    err_padded = float((padded - ref).abs().max())
    err_trimmed = float((trimmed - ref).abs().max())
    assert err_trimmed <= 1.5 * err_padded + 1e-3, (err_trimmed, err_padded)
