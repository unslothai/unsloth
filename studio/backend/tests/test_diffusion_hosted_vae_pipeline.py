# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys

import pytest

from core.inference.diffusion import DiffusionBackend
from ._whole_model_files import write_whole
from .test_diffusion_backend import (
    _FakePipeline,
    _FakeTransformer,
    _force_cuda_target,
    fake_runtime as fake_runtime,
)


@pytest.mark.parametrize(
    "token,hub_token,expected",
    [
        (False, None, False),
        (None, None, "omitted"),
        ("test-token", None, "test-token"),
        (None, False, False),
    ],
    ids = ["anonymous-direct", "ambient", "explicit", "anonymous-worker"],
)
def test_hosted_vae_staged_fallback_keeps_pipeline_token(
    fake_runtime, monkeypatch, token, hub_token, expected
):
    import huggingface_hub
    from core.inference import diffusion as dmod
    from core.inference import diffusion_te_prequant

    class ReachedPipeline(BaseException):
        pass

    backend = DiffusionBackend()
    _force_cuda_target(backend, monkeypatch)
    diffusers = sys.modules["diffusers"]
    monkeypatch.setattr(diffusers, "QwenImage21Pipeline", _FakePipeline, raising = False)
    monkeypatch.setattr(diffusers, "QwenImage21Transformer2DModel", _FakeTransformer, raising = False)
    monkeypatch.setattr(dmod, "prefer_ungated_mirror", lambda base, *_a: base)
    monkeypatch.setattr(diffusion_te_prequant, "te_prequant_mirror_path", lambda *_a, **_k: None)
    seen = []

    def download(repo, filename, **kwargs):
        seen.append((filename, kwargs.get("token", "omitted")))
        raise FileNotFoundError(filename)

    def construct(base, **kwargs):
        seen.append(("pipeline", kwargs.get("token", "omitted")))
        raise ReachedPipeline

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(_FakePipeline, "from_pretrained", construct)
    with pytest.raises(ReachedPipeline):
        backend.load_pipeline(
            "Qwen/Qwen-Image-2.1",
            model_kind = "pipeline",
            hf_token = token,
            _hub_token = hub_token,
            speed_mode = "off",
            text_encoder_quant = "off",
            transformer_quant = "off",
        )
    assert (
        "vae/qwen_image_2.1_vae_bf16.safetensors",
        None if expected == "omitted" else expected,
    ) in seen
    assert seen[-1] == ("pipeline", expected)


@pytest.mark.parametrize("supplied", [False, True])
def test_gguf_assembly_uses_cached_vae_unless_supplied(
    fake_runtime, monkeypatch, tmp_path, supplied
):
    from core.inference import diffusion as dmod

    backend = DiffusionBackend()
    _force_cuda_target(backend, monkeypatch)
    diffusers = sys.modules["diffusers"]
    monkeypatch.setattr(diffusers, "QwenImage21Pipeline", _FakePipeline, raising = False)
    monkeypatch.setattr(diffusers, "QwenImage21Transformer2DModel", _FakeTransformer, raising = False)
    monkeypatch.setattr(dmod, "prefer_ungated_mirror", lambda base, *_a: base)
    monkeypatch.setattr(
        dmod, "te_prequant_pipe_kwargs", lambda *a, **kw: {"vae": "custom"} if supplied else {}
    )
    calls = []

    def inject(fam, base, **kw):
        calls.append((base, kw["kind"], kw["dense_staged"], kw["hf_token"], kw["config_source"]))
        return {"vae": "cached"}

    monkeypatch.setattr(dmod, "hosted_vae_pipe_kwargs", inject)
    write_whole(tmp_path / "model.gguf")
    base = "Qwen/Qwen-Image-2.1"
    backend.load_pipeline(
        str(tmp_path),
        base_repo = base,
        family_override = "qwen-image-2.1",
        gguf_filename = "model.gguf",
        _base_local_dir = str(tmp_path),
        _hosted_vae_planned = not supplied,
        _hub_token = False,
        speed_mode = "off",
        text_encoder_quant = "off",
        transformer_quant = "off",
    )
    assert calls == ([] if supplied else [(base, "gguf", False, False, str(tmp_path))])
    assert _FakePipeline.last["vae"] == ("custom" if supplied else "cached")


@pytest.mark.parametrize("prequant", [False, True])
def test_gguf_quantized_transformer_also_supplies_vae(
    fake_runtime, monkeypatch, tmp_path, prequant
):
    from types import SimpleNamespace

    from core.inference import diffusion as dmod
    from core.inference import diffusion_prequant_cache
    from core.inference.diffusion_families import detect_family

    base = "Qwen/Qwen-Image-2.1"
    target = SimpleNamespace(device = "cpu", dtype = "bfloat16")
    source = SimpleNamespace(kind = "hub") if prequant else None
    monkeypatch.setattr(dmod, "_planned_quant_scheme", lambda *a, **k: "int8")
    monkeypatch.setattr(dmod, "resolve_prequant_source", lambda *a, **k: source)
    monkeypatch.setattr(dmod, "load_prequantized_transformer", lambda *a, **k: object())
    monkeypatch.setattr(dmod, "te_prequant_pipe_kwargs", lambda *a, **k: {})
    monkeypatch.setattr(dmod, "quantize_transformer", lambda *a, **k: "int8")
    monkeypatch.setattr(diffusion_prequant_cache, "save_runtime_quant", lambda *a, **k: None)
    DiffusionBackend()._load_dense_quant_pipeline(
        SimpleNamespace(from_pretrained = lambda *a, **k: object()),
        _FakePipeline,
        base,
        target.device,
        target.dtype,
        None,
        target,
        "int8",
        base_local_dir = str(tmp_path),
        fetch_base = base,
        fam = detect_family(base),
        local_files_only = True,
        supply_vae = lambda kwargs: kwargs.update(vae = "cached"),
    )
    assert _FakePipeline.last["vae"] == "cached"
