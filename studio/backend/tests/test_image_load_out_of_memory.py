# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""System memory runs out while a quantised part of an image model loads: an error, never the full-size download.
Full-size files on disk still load. A missing quantised file, or a full graphics card (the full-size denoiser may still run
offloaded), still falls back to the download."""

from __future__ import annotations

import pytest

from core.inference import diffusion_prequant as prequant

from . import test_diffusion_pipeline_prequant as image
from .test_video_load_host_memory import (
    ABSENT,
    CLEAR,
    NATIVE,
    PAGE_FILE,
    SHORT,
    _native_file,
    _no_file,
    _raises,
    _Skeleton,
)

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
@pytest.mark.parametrize("at", ["resolve", "header"])
def test_the_native_int8_reads_name_the_shortage(monkeypatch, tmp_path, load, at):
    """The first read is the header, and it already maps the whole file."""
    from core.inference import diffusion_denoiser_prequant as seeds
    from core.inference import diffusion_fp16_hosted_int8 as fp16
    from core.inference import diffusion_minimax_h3_image_rdna as rdna
    from core.inference import diffusion_rocm_hosted_int8 as rocm

    if at == "header":
        path = _native_file(monkeypatch, tmp_path, PAGE_FILE, {"unsloth_metadata": "{}"})
        resolve = lambda *_a, **_k: path
    else:
        resolve = _raises(SHORT[0])
    if load == "fp16":
        source = prequant.PrequantSource(kind = "repo", location = "unsloth/x", filename = "x.pt")
        monkeypatch.setattr(fp16, "_official_hub_base", lambda *_a: True)
        monkeypatch.setattr(seeds, "denoiser_prequant_source", lambda *_a, **_k: source)
        monkeypatch.setattr(rocm, "rocm_convrot_source", lambda _s: source)
        monkeypatch.setattr(rocm, "_is_convrot_safetensors", lambda _n: True)
        monkeypatch.setattr(prequant, "_resolve_checkpoint_path", resolve)
        run = lambda: fp16.fp16_card_hosted_int8_transformer(
            image.types.SimpleNamespace(name = "qwen-image"),
            image.types.SimpleNamespace(dtype = "float16"),
            _Skeleton,
            base = "org/x",
            config_source = "org/x",
            hf_token = None,
            cache_dir = None,
        )
    else:
        monkeypatch.setattr(rdna, "_resolve_hosted_path", resolve)
        run = lambda: rdna.load_h3_image_rdna_transformer(
            "unsloth/MiniMax-H3-Image",
            device = "cpu",
            hf_token = None,
            cache_dir = None,
            local_files_only = False,
        )
    with pytest.raises(RuntimeError, match = CLEAR.format("denoiser")):
        run()


CUDA = image.types.SimpleNamespace(device = "cuda", dtype = None)
FLUX = image.types.SimpleNamespace(name = "flux.1-dev")


@NATIVE
def test_this_pcs_own_native_image_copy_stops_and_is_kept(monkeypatch, tmp_path, exc, stops):
    import core.inference.diffusion_native_cache as native_cache
    from core.inference.diffusion import DiffusionBackend

    spec = {"scheme": "int8"}
    path = _native_file(monkeypatch, tmp_path, exc, None)
    rejected = []
    monkeypatch.setattr(native_cache, "native_spec", lambda *_a, **_k: spec)
    monkeypatch.setattr(native_cache, "lookup", lambda *_a, **_k: path)
    monkeypatch.setattr(
        native_cache, "_header_metadata", lambda _p: {"spec": spec, "component": "transformer"}
    )
    monkeypatch.setattr(native_cache._cache, "verify_entry", lambda *_a, **_k: True)
    monkeypatch.setattr(native_cache._cache, "note_rejected", lambda *a: rejected.append(a))
    read = lambda: DiffusionBackend._native_quant_from_cache(
        FLUX, _Skeleton, "int8", CUDA, base = "org/x", source_base = "org/x"
    )
    if stops:
        with pytest.raises(RuntimeError, match = CLEAR.format("denoiser")):
            read()
    else:
        assert read() is None
    assert bool(rejected) is not stops


@pytest.mark.parametrize(
    "exc, stops", [(PAGE_FILE, True), (MemoryError(), True), (CARD, False), (ABSENT, False)]
)
def test_the_piece_by_piece_build_does_not_go_on_to_the_whole_denoiser(monkeypatch, exc, stops):
    """A full graphics card still does: that load quantises in system memory."""
    torch = pytest.importorskip("torch")
    import core.inference.diffusion_native_cache as native_cache
    from core.inference.diffusion import DiffusionBackend

    monkeypatch.setattr(native_cache, "_dense_shards", _raises(exc))
    build = lambda: DiffusionBackend._native_quant_build_streamed(
        FLUX, _Skeleton, "int8", CUDA, torch.bfloat16, source_base = "org/x"
    )
    if stops:
        with pytest.raises(RuntimeError, match = CLEAR.format("denoiser")):
            build()
    else:
        assert build() is None


@pytest.mark.parametrize("at", ["digest", "read"])
@pytest.mark.parametrize("exc, kept", [(PAGE_FILE, True), (MemoryError(), True), (CARD, False)])
def test_a_shortage_does_not_condemn_the_saved_torchao_copy(monkeypatch, tmp_path, at, exc, kept):
    """The full-size files it was built from are on disk, so the load goes on with them and the copy stays."""
    import hashlib
    import json

    import core.inference.diffusion_prequant_cache as cache

    monkeypatch.setenv(cache.ENV_DIR, str(tmp_path))
    entry = tmp_path / ("d" * 32)
    entry.mkdir()
    path = entry / cache.FILE_NAME
    path.write_bytes(b"x")
    digest = hashlib.sha256(b"x").hexdigest()
    (entry / cache.MANIFEST_NAME).write_text(json.dumps({"sha256": digest}))
    if at == "digest":
        monkeypatch.setattr(cache.hashlib, "sha256", _raises(exc))
    else:
        monkeypatch.setattr(prequant, "_read_prequant_for", _raises(exc))
    rejected = []
    monkeypatch.setattr(cache, "note_rejected", lambda *a: rejected.append(a))
    source = prequant.PrequantSource(kind = "path", location = str(path), filename = None)
    out = prequant.load_prequantized_transformer(
        object, "org/x", source, device = "cpu", dtype = None, scheme = "int8"
    )
    assert out is None
    assert bool(rejected) is not kept


def test_a_full_page_file_does_not_hide_a_quantized_files_header(monkeypatch, tmp_path):
    """Hidden, a saved copy was thrown away and a cached text encoder counted as unusable."""
    from core.inference.prequant_safetensors import (
        UNSLOTH_FORMAT_KEY,
        UNSLOTH_METADATA_KEY,
        read_prequant_header,
    )

    metadata = {UNSLOTH_FORMAT_KEY: "f", UNSLOTH_METADATA_KEY: '{"scheme": "int8"}'}
    path = _native_file(monkeypatch, tmp_path, PAGE_FILE, metadata)
    assert read_prequant_header(path) == {"format": "f", "metadata": {"scheme": "int8"}}
    _native_file(monkeypatch, tmp_path, RuntimeError("damaged"), metadata)
    assert read_prequant_header(path) is None
