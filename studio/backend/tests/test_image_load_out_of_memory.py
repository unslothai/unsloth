# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""System memory runs out while a quantised part of an image model loads: an error, never the full-size download.
Full-size files on disk still load. A missing quantised file, or a full graphics card (the full-size denoiser may still run
offloaded), still falls back to the download."""

from __future__ import annotations

import pytest

from core.inference import diffusion_prequant as prequant

from . import test_diffusion_pipeline_prequant as image
from .test_video_load_host_memory import ABSENT, CLEAR, SHORT, _no_file, _raises

CARD = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
image_runtime = image.fake_runtime


@pytest.mark.parametrize(
    "exc, cached, stops",
    [
        (SHORT[0], False, True),
        (SHORT[2], False, True),
        (SHORT[0], True, False),
        (CARD, False, False),
        (ABSENT, False, False),
    ],
)
def test_an_image_load_never_downloads_the_full_size_denoiser_for_it(
    image_runtime, monkeypatch, exc, cached, stops
):
    import core.inference.diffusion_te_prequant as te

    real = prequant.load_prequantized_transformer
    backend, spy = image._load_backend(monkeypatch)
    monkeypatch.setattr(prequant, "load_prequantized_transformer", real)
    monkeypatch.setattr(te, "_dense_component_cached", lambda *_a, **_k: cached)
    _no_file(monkeypatch, exc)
    if not stops:
        image._load(backend)
        assert spy.restored
        return
    with pytest.raises(RuntimeError, match = CLEAR.format("denoiser")):
        image._load(backend)
    assert spy.restored == []


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("exc", [SHORT[0], ABSENT])
def test_an_image_text_encoder_stops_unless_the_full_size_one_is_on_disk(monkeypatch, exc, cached):
    import core.inference.diffusion_te_prequant as te
    from core.inference.diffusion_families import detect_family

    source = te.TePrequantSource(kind = "repo", location = "unsloth/x", filename = "x-fp8.safetensors")
    monkeypatch.setattr(
        te, "te_prequant_sources_for_base", lambda *_a, **_k: {"text_encoder": source}
    )
    monkeypatch.setattr(te, "_resolve_checkpoint_path", _raises(exc))
    monkeypatch.setattr(te, "_dense_component_cached", lambda *_a, **_k: cached)
    load = lambda: te.te_prequant_pipe_kwargs(
        detect_family("Tongyi-MAI/Z-Image-Turbo"),
        "Tongyi-MAI/Z-Image-Turbo",
        te_quant_mode = "fp8",
        target = None,
        dtype = None,
    )
    if exc is ABSENT or cached:
        assert load() == {}
    else:
        with pytest.raises(RuntimeError, match = CLEAR.format("text encoder")):
            load()


@pytest.mark.parametrize("cached", [False, True])
def test_the_hidream_llama_stops_unless_it_is_on_disk(monkeypatch, cached):
    import core.inference.diffusion_hidream as hidream
    import core.inference.diffusion_precision as precision
    import core.inference.diffusion_te_prequant as te

    from .test_diffusion_te_prequant import _fam, _hidream_transformers_stub, _target

    opened: list = []
    _hidream_transformers_stub(monkeypatch, opened)
    monkeypatch.setattr(precision, "te_quant_supported", lambda *_a: True)
    monkeypatch.setattr(precision, "_cast_fp8", lambda *_a: None)
    monkeypatch.setattr(te, "_resolve_checkpoint_path", _raises(SHORT[0]))
    monkeypatch.setattr(te, "_dense_component_cached", lambda *_a, **_k: cached)
    fam = _fam(
        te_prequant_repos = (("fp8", "text_encoder_4", "unsloth/HiDream-I1-Full-FP8"),),
        name = "hidream-i1",
    )
    load = lambda: hidream.hidream_te4_kwargs(
        None, None, fam = fam, te_quant_mode = "fp8", target = _target()
    )
    if cached:
        load()
    else:
        with pytest.raises(RuntimeError, match = CLEAR.format("text encoder")):
            load()
    assert any(call[0] == "llama_from_pretrained" for call in opened) is cached


@pytest.mark.parametrize("load", ["fp16", "h3_image_radeon"])
def test_the_native_int8_reads_name_the_shortage(monkeypatch, load):
    from core.inference import diffusion_denoiser_prequant as seeds
    from core.inference import diffusion_fp16_hosted_int8 as fp16
    from core.inference import diffusion_minimax_h3_image_rdna as rdna
    from core.inference import diffusion_rocm_hosted_int8 as rocm

    if load == "fp16":
        source = prequant.PrequantSource(kind = "repo", location = "unsloth/x", filename = "x.pt")
        monkeypatch.setattr(fp16, "_official_hub_base", lambda *_a: True)
        monkeypatch.setattr(seeds, "denoiser_prequant_source", lambda *_a, **_k: source)
        monkeypatch.setattr(rocm, "load_rocm_hosted_transformer", _raises(SHORT[0]))
        run = lambda: fp16.fp16_card_hosted_int8_transformer(
            image.types.SimpleNamespace(name = "qwen-image"),
            image.types.SimpleNamespace(dtype = "float16"),
            object,
            base = "org/x",
            config_source = "org/x",
            hf_token = None,
            cache_dir = None,
        )
    else:
        monkeypatch.setattr(rdna, "_resolve_hosted_path", _raises(SHORT[0]))
        run = lambda: rdna.load_h3_image_rdna_transformer(
            "unsloth/MiniMax-H3-Image",
            device = "cpu",
            hf_token = None,
            cache_dir = None,
            local_files_only = False,
        )
    with pytest.raises(RuntimeError, match = CLEAR.format("denoiser")):
        run()
