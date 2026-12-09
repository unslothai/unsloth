# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.2 klein FP8 keeps the timestep conditioning (modulations, timestep embedder, final norm) and the text
projection in bf16, the layers BFL's own fp8 checkpoint keeps bf16. fp8 only: int8 tokens, the hosted int8 files'
validation and the automatic scheme order are unchanged; the stale hosted fp8 file is refused (quantised at load).
CPU only, no network."""

from __future__ import annotations

import os

import pytest

import core.inference.diffusion_transformer_quant as tq

FAMILY = "flux.2-klein"
KEEP = ("modulation", "timestep_embed", "norm_out", "context_embedder")
# Flux2Transformer2DModel Linears (diffusers names) the keep-list reaches, and block Linears it must not.
KEPT = (
    "time_guidance_embed.timestep_embedder.linear_2",
    "double_stream_modulation_img.linear",
    "double_stream_modulation_txt.linear",
    "single_stream_modulation.linear",
    "norm_out.linear",
    "context_embedder",
)
QUANTISED = (
    "transformer_blocks.0.attn.to_q",
    "transformer_blocks.0.attn.add_q_proj",
    "transformer_blocks.0.attn.to_out.0",
    "transformer_blocks.0.ff.linear_in",
    "transformer_blocks.0.ff_context.linear_out",
    "single_transformer_blocks.0.attn.to_qkv_mlp_proj",
    "single_transformer_blocks.0.attn.to_out",
)
# exclude_name_tokens recorded in the hosted unsloth/FLUX.2-klein-4B-FP8 files.
HOSTED_INT8 = [
    "norm",
    "_mod",
    "modulation",
    "timestep_embed",
    "guidance_embed",
    "time_text_embed",
    "pooled",
    "time_embed",
]
HOSTED_FP8: list[str] = []


def test_imports_own_tree():
    root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    assert os.path.realpath(tq.__file__).startswith(root + os.sep), tq.__file__


def test_family_declares_the_fp8_keep_list():
    from core.inference.diffusion_families import detect_family
    for repo in ("black-forest-labs/FLUX.2-klein-4B", "black-forest-labs/FLUX.2-klein-9B"):
        fam = detect_family(repo)
        assert fam is not None and fam.name == FAMILY
        assert fam.profile.fp8_exclude_tokens == KEEP
        assert fam.profile.quant_exclude_tokens == ()


def test_fp8_excludes_the_conditioning_linears_only():
    tokens = tq.exclude_tokens_for_scheme("fp8", FAMILY)
    assert tuple(tokens) == KEEP
    assert tq.exclude_tokens_for_scheme("fp8", FAMILY, baked = True) == tokens
    hit = lambda name: any(t in name for t in tokens)  # noqa: E731 - make_filter_fn's substring rule
    assert all(hit(n) for n in KEPT)
    assert not any(hit(n) for n in QUANTISED)


def test_filter_fn_keeps_them_dense():
    torch = pytest.importorskip("torch")
    fn = tq.make_filter_fn(512, exclude_name_tokens = tq.exclude_tokens_for_scheme("fp8", FAMILY))
    lin = torch.nn.Linear(3072, 3072, bias = False, device = "meta", dtype = torch.bfloat16)
    assert not any(fn(lin, n) for n in KEPT)
    assert all(fn(lin, n) for n in QUANTISED)


@pytest.mark.parametrize("scheme", ["int8", "mxfp8", "nvfp4"])
def test_other_schemes_unchanged(scheme):
    tokens = tq.exclude_tokens_for_scheme(scheme, FAMILY)
    assert "context_embedder" not in tokens and "norm_out" not in tokens
    if scheme == "int8":
        assert set(tokens) <= set(
            HOSTED_INT8
        )  # the hosted int8 / int8 ConvRot files still validate
    else:
        assert tokens == ()


def test_other_families_fp8_unchanged():
    for family in ("flux.1", "flux.2-dev", "z-image", "qwen-image-2.1", None):
        assert not set(KEEP) & set(tq.exclude_tokens_for_scheme("fp8", family)), family


def _hosted_fp8(excludes):
    # The hosted unsloth/FLUX.2-klein-4B-FP8.safetensors header, read off the Hub.
    from core.inference.diffusion_prequant import PREQUANT_FORMAT
    return {
        "format": PREQUANT_FORMAT,
        "metadata": {
            "scheme": "fp8",
            "base_model_id": "black-forest-labs/FLUX.2-klein-4B",
            "min_features": 512,
            "exclude_name_tokens": list(excludes),
            "family": FAMILY,
            "quantized_param_count": 106,
            "fp8_granularity": "per_row",
            "fast_accum": False,
        },
    }


def _validate(
    ckpt,
    offline,
    monkeypatch,
    scheme = "fp8",
):
    import core.inference.diffusion_prequant as pq
    monkeypatch.setattr(pq, "hub_offline", lambda: offline)
    return pq._validate_checkpoint(
        ckpt,
        scheme,
        "black-forest-labs/FLUX.2-klein-4B",
        None,
        min_features = 512,
        metadata_only = True,
    )


def test_stale_hosted_fp8_file_is_refused_online(monkeypatch):
    """Online the loader quantises the bf16 weights instead of the file built before the keep-list."""
    assert not _validate(_hosted_fp8(HOSTED_FP8), False, monkeypatch)
    assert _validate(_hosted_fp8(KEEP), False, monkeypatch)  # a rebuilt file loads


def test_stale_hosted_fp8_file_still_loads_offline(monkeypatch):
    """Offline the dense shards may be absent: the older build runs as it did before, never a failed load."""
    assert _validate(_hosted_fp8(HOSTED_FP8), True, monkeypatch)


def test_local_files_only_load_takes_the_stale_file_too(monkeypatch):
    import core.inference.diffusion_prequant as pq
    token = pq._LOCAL_FILES_ONLY.set(True)
    try:
        assert _validate(_hosted_fp8(HOSTED_FP8), False, monkeypatch)
    finally:
        pq._LOCAL_FILES_ONLY.reset(token)


def test_offline_leniency_covers_only_the_fp8_keep_list(monkeypatch):
    stale = _hosted_fp8(HOSTED_FP8)
    stale["metadata"]["family"] = (
        "flux.3-klein"  # its all-scheme exclusions guard more than accuracy
    )
    assert not _validate(stale, True, monkeypatch)
    int8 = _hosted_fp8(["norm"])
    int8["metadata"]["scheme"] = "int8"
    del int8["metadata"]["fp8_granularity"]
    assert not _validate(int8, True, monkeypatch, scheme = "int8")


@pytest.mark.parametrize("cap", [(8, 6), (8, 9), (9, 0), (10, 0), (12, 0)])
def test_auto_still_leads_with_int8(cap):
    order = tq._auto_scheme_order(FAMILY, "cuda", cap)
    assert order[0] == "int8", order
