# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""System memory runs out while a quantised part of a video model loads: an error, never the bigger full-size download.
Any other fault keeps the full-size fallback."""

from __future__ import annotations

import contextlib
import queue
import sys
import types

import pytest

from core.inference import diffusion_prequant as prequant
from core.inference import video as video_mod
from core.inference.video import VideoBackend
from core.inference.video_denoiser_prequant import (
    denoiser_prequant_pipe_kwargs,
    denoiser_prequant_sources,
)
from core.inference.video_families import (
    _FAMILIES,
    video_family_prequant_repo,
    video_family_prequant_schemes,
)

from .test_video_backend import _FakeWanPipelineSingle, fake_runtime  # noqa: F401

SHORT = [
    RuntimeError("Die Auslagerungsdatei ist zu klein. (os error 1455)"),
    RuntimeError("[enforce fail at alloc_cpu.cpp:121] DefaultCPUAllocator: not enough memory"),
    MemoryError(),
]
ABSENT = FileNotFoundError("404: no such file on the Hub")
CLEAR = "system memory .* ran out .* quantized {} .* was not downloaded"
A14B = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"

SEEDED = [
    (fam, scheme)
    for fam in _FAMILIES
    # MiniMax-H3 loads in its own path (test_video_load_stop).
    if not fam.name.startswith("minimax-h3")
    for scheme in video_family_prequant_schemes(fam)
    if video_family_prequant_repo(fam, scheme, fam.base_repo)
    and denoiser_prequant_sources(fam, scheme, fam.base_repo)
]


def _raises(exc):
    def run(*_a, **_k):
        raise exc

    return run


def _no_file(monkeypatch, exc):
    monkeypatch.setattr(prequant, "hosted_prequant_refusal", lambda *_a, **_k: None)
    monkeypatch.setattr(prequant, "_resolve_checkpoint_path", _raises(exc))


def _seed(monkeypatch, fam, scheme):
    diffusers = types.ModuleType("diffusers")
    setattr(diffusers, fam.transformer_class, object)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    return denoiser_prequant_pipe_kwargs(
        fam, fam.base_repo, scheme = scheme, dtype = None, device = "cpu"
    )


def test_wan_and_ltx_are_covered():
    names = {fam.name for fam, _scheme in SEEDED}
    assert {"wan2.2-t2v-a14b", "wan2.2-ti2v-5b", "ltx-2"} <= names


@pytest.mark.parametrize("fam, scheme", SEEDED, ids = lambda v: getattr(v, "name", v))
def test_every_family_stops_when_its_quantised_denoiser_does_not_fit(monkeypatch, fam, scheme):
    _no_file(monkeypatch, SHORT[0])
    with pytest.raises(RuntimeError, match = CLEAR.format("denoiser")) as caught:
        _seed(monkeypatch, fam, scheme)
    assert "os error 1455" in str(caught.value)


@pytest.mark.parametrize("fam, scheme", SEEDED, ids = lambda v: getattr(v, "name", v))
def test_every_family_still_falls_back_for_a_missing_file(monkeypatch, fam, scheme):
    _no_file(monkeypatch, ABSENT)
    assert _seed(monkeypatch, fam, scheme) == {}


def _load_a14b(monkeypatch, exc):
    """The whole load, up to the file read. Returns the ``from_pretrained`` calls, each of which reads the full-size
    experts."""
    import core.inference.video_denoiser_prequant as seeds

    _no_file(monkeypatch, exc)
    source = prequant.PrequantSource(kind = "repo", location = "unsloth/x", filename = "x.pt")
    monkeypatch.setattr(
        seeds,
        "denoiser_prequant_sources",
        lambda *_a, **_k: {"transformer": source, "transformer_2": source},
    )
    monkeypatch.setattr(video_mod, "dense_transformer_supported", lambda _t: True)
    monkeypatch.setattr(
        "core.inference.diffusion_transformer_quant.dense_transformer_supported", lambda _t: True
    )
    monkeypatch.setattr(video_mod, "_video_auto_denoiser_scheme", lambda _f, **_k: "fp8")
    monkeypatch.setattr(video_mod, "quantize_transformer", lambda *_a, **_k: "fp8")
    opened = []
    real = _FakeWanPipelineSingle.from_pretrained.__func__

    def _open(cls, base, **kwargs):
        opened.append(kwargs)
        return real(cls, base, **kwargs)

    monkeypatch.setattr(_FakeWanPipelineSingle, "from_pretrained", classmethod(_open))
    call = lambda: VideoBackend().load_pipeline(
        A14B, model_kind = "pipeline", transformer_quant = "fp8"
    )
    return opened, call


@pytest.mark.parametrize("exc", SHORT, ids = ["page_file", "cpu_allocator", "memory_error"])
def test_a_wan_a14b_load_never_opens_the_full_size_experts(fake_runtime, monkeypatch, exc):  # noqa: F811
    opened, load = _load_a14b(monkeypatch, exc)
    with pytest.raises(RuntimeError, match = CLEAR.format("denoiser")):
        load()
    assert opened == []


def test_a_wan_a14b_load_opens_them_for_a_missing_file(fake_runtime, monkeypatch):  # noqa: F811
    opened, load = _load_a14b(monkeypatch, ABSENT)
    load()
    assert len(opened) == 1 and "transformer" not in opened[0]


# torch's own text on Windows when a private file mapping does not fit the page file.
PAGE_FILE = RuntimeError("Couldn't open shared file mapping: <torch_1>, error code: <1455>")


def _native_file(monkeypatch, tmp_path, exc, metadata):
    """A real safetensors file whose mapping fails with ``exc``, as ``safe_open`` meets it."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    from safetensors.torch import save_file

    path = tmp_path / "x.safetensors"
    save_file({"a": torch.zeros(4)}, str(path), metadata = metadata)
    monkeypatch.setattr(torch.UntypedStorage, "from_file", _raises(exc))
    return str(path)


class _Skeleton:
    load_config = staticmethod(lambda *_a, **_k: {})

    @staticmethod
    def from_config(_config):
        import torch
        return torch.nn.Module()


NATIVE = pytest.mark.parametrize(
    "exc, stops", [(PAGE_FILE, True), (MemoryError(), True), (RuntimeError("damaged"), False)]
)


@NATIVE
def test_this_pcs_own_native_copy_stops_and_is_kept(monkeypatch, tmp_path, exc, stops):
    import core.inference.diffusion_native_cache as native_cache

    fam = next(f for f in _FAMILIES if f.name == "wan2.2-t2v-a14b")
    spec = {"scheme": "int8"}
    path = _native_file(monkeypatch, tmp_path, exc, None)
    monkeypatch.setitem(
        sys.modules, "diffusers", types.SimpleNamespace(WanTransformer3DModel = _Skeleton)
    )
    rejected = []
    monkeypatch.setattr(native_cache, "lookup", lambda *_a, **_k: path)
    monkeypatch.setattr(
        native_cache, "_header_metadata", lambda _p: {"spec": spec, "component": "transformer"}
    )
    monkeypatch.setattr(native_cache._cache, "verify_entry", lambda *_a, **_k: True)
    monkeypatch.setattr(native_cache._cache, "note_rejected", lambda *a: rejected.append(a))
    read = lambda: video_mod._read_native_quant_from_cache(
        fam, spec, base = A14B, source = A14B, config_kwargs = {}
    )
    if stops:
        with pytest.raises(RuntimeError, match = CLEAR.format("denoiser")):
            read()
    else:
        assert read() == {}
    assert bool(rejected) is not stops


@NATIVE
def test_the_hosted_native_read_stops_too(monkeypatch, tmp_path, exc, stops):
    """The first read is the header, and it already maps the whole file."""
    import core.inference.video_denoiser_prequant as seeds

    fam = next(f for f in _FAMILIES if f.name == "wan2.2-t2v-a14b")
    path = _native_file(monkeypatch, tmp_path, exc, {"unsloth_metadata": "{}"})
    monkeypatch.setitem(
        sys.modules, "diffusers", types.SimpleNamespace(WanTransformer3DModel = _Skeleton)
    )
    source = prequant.PrequantSource(kind = "repo", location = "unsloth/x", filename = "x.safetensors")
    monkeypatch.setattr(
        seeds, "denoiser_prequant_sources", lambda *_a, **_k: {"transformer": source}
    )
    monkeypatch.setattr(prequant, "_resolve_checkpoint_path", lambda *_a, **_k: path)
    read = lambda: video_mod._read_native_quant_from_hosted(
        fam, {"scheme": "int8"}, base = A14B, source = A14B, config_kwargs = {}
    )
    if stops:
        with pytest.raises(RuntimeError, match = CLEAR.format("denoiser")):
            read()
    else:
        assert read() == {}


@pytest.mark.parametrize("exc, reads", [(PAGE_FILE, 1), (ABSENT, 2)])
def test_the_full_size_ltx_25_encoder_is_not_fetched_again_from_the_hub(exc, reads):
    from core.inference import video_ltx25_te_worker as worker

    opened = []

    def _from_pretrained(repo, **_k):
        opened.append(repo)
        raise exc

    model = types.SimpleNamespace(from_pretrained = _from_pretrained)
    with pytest.raises(type(exc)):
        worker._load_dense({"repo": "/staged", "hub_repo": "org/x"}, model, None, {})
    assert len(opened) == reads


@pytest.mark.parametrize("exc, stops", [(SHORT[0], True), (ABSENT, False)])
def test_the_ltx_23_denoiser_stops_too(monkeypatch, exc, stops):
    from core.inference import video_ltx2

    _no_file(monkeypatch, exc)
    monkeypatch.setattr(video_ltx2, "ltx23_source_file_verified", lambda _p: True)
    load = lambda: video_ltx2.load_ltx23_prequant_transformer(
        next(f for f in _FAMILIES if f.name == "ltx-2"),
        "fp8",
        "ltx-2.3-22b-distilled.safetensors",
        config_repo = "Lightricks/LTX-2",
        device = "cpu",
        dtype = None,
    )
    if stops:
        with pytest.raises(RuntimeError, match = CLEAR.format("denoiser")):
            load()
    else:
        assert load() is None


@pytest.mark.parametrize("exc, stops", [(SHORT[0], True), (ABSENT, False)])
def test_the_text_encoder_stops_too(fake_runtime, monkeypatch, exc, stops):  # noqa: F811
    import core.inference.diffusion_te_prequant as te

    source = te.TePrequantSource(kind = "repo", location = "unsloth/x", filename = "x-fp8.safetensors")
    monkeypatch.setattr(
        te, "te_prequant_sources_for_base", lambda *_a, **_k: {"text_encoder": source}
    )
    monkeypatch.setattr(te, "_resolve_checkpoint_path", _raises(exc))
    opened = []
    real = _FakeWanPipelineSingle.from_pretrained.__func__

    def _open(cls, base, **kwargs):
        opened.append(kwargs)
        return real(cls, base, **kwargs)

    monkeypatch.setattr(_FakeWanPipelineSingle, "from_pretrained", classmethod(_open))
    load = lambda: VideoBackend().load_pipeline(
        A14B, model_kind = "pipeline", text_encoder_quant = "fp8"
    )
    if stops:
        with pytest.raises(RuntimeError, match = CLEAR.format("text encoder")):
            load()
        assert opened == []
    else:
        # The fake card has no fp8 cast, so the load refuses after the full-size encoder was opened.
        with contextlib.suppress(RuntimeError):
            load()
        assert len(opened) == 1 and "text_encoder" not in opened[0]


@pytest.mark.parametrize("exc, stops", [(SHORT[0], True), (ABSENT, False)])
def test_the_ltx_25_text_encoder_worker_stops_too(monkeypatch, exc, stops):
    transformers = pytest.importorskip("transformers")
    from core.inference import video_ltx25_te_worker as worker

    dense = []

    def _dense(*_a):
        dense.append(1)
        raise ValueError("the full-size encoder was opened")

    monkeypatch.setattr(transformers, "__version__", "5.10.1")
    monkeypatch.setattr(
        transformers, "Gemma4UnifiedForConditionalGeneration", object, raising = False
    )
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_k: object())
    monkeypatch.setattr(worker, "_activate_sidecar", lambda _venv: None)
    monkeypatch.setattr(worker, "_load_hosted", _raises(exc))
    monkeypatch.setattr(worker, "_load_dense", _dense)
    replies = queue.Queue()
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16 = "bfloat16"))
        worker.run_text_encoder_worker(
            cmd_queue = queue.Queue(),
            resp_queue = replies,
            config = {"repo": "org/x", "te_quant": "int8", "te_prequant": {"repo": "org/y"}},
        )
    error = replies.get_nowait()["error"]
    assert bool(dense) is not stops
    assert ("ran out while reading the quantized text encoder" in error) is stops


def test_the_h3_denoiser_on_a_radeon_card_stops_with_the_same_text(monkeypatch):
    from core.inference import video_minimax_h3_rdna as rdna

    _no_file(monkeypatch, SHORT[0])
    source = prequant.PrequantSource(
        kind = "repo", location = "unsloth/x", filename = "MiniMax-H3-INT8-ConvRot.safetensors"
    )
    with pytest.raises(RuntimeError, match = CLEAR.format("denoiser")):
        rdna.load_h3_video_rdna_transformer(
            object,
            "unsloth/MiniMax-H3",
            source,
            config_source = "unsloth/MiniMax-H3",
            subfolder = "transformer",
            device = "cpu",
            hf_token = None,
            cache_dir = None,
            local_files_only = False,
        )
