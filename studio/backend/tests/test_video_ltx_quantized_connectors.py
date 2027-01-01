# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")

import core.inference.diffusion_comfy_quant as cq  # noqa: E402
import core.inference.diffusion_grouped_int8 as gi  # noqa: E402
import core.inference.video as vid  # noqa: E402
from core.inference import video_ltx2, video_ltx25  # noqa: E402

from . import test_video_batch_ltx25 as tiny  # noqa: E402
from .test_video_backend import _FakeTransformer, fake_runtime  # noqa: E402, F401
from .test_video_batch_ltx25 import saved  # noqa: E402, F401
from .test_video_comfy_quant import _conf, _cos, _int8, _save  # noqa: E402

DIT = "model.diffusion_model."
CONNECTOR = DIT + "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q"
FORMATS = [gi.ASYM_W4A8, gi.W6A8, "int8_tensorwise", "float8_e4m3fn"]


def _quantized(name: str, weight, fmt: str) -> dict:
    if fmt in gi.GROUPED_BITS:
        parts = gi.quantize_grouped(weight.float(), fmt, group_size = 16, rotation = 16)
        return {
            **{f"{name}.weight{suffix}": value for suffix, value in _suffixes(parts).items()},
            f"{name}.comfy_quant": gi.declaration_tensor(gi.grouped_declaration(fmt, 16, 16)),
        }
    if fmt == "int8_tensorwise":
        codes, scale = _int8(weight)
    else:
        scale = weight.float().abs().amax().reshape(1)
        codes = (weight.float() / scale).to(torch.float8_e4m3fn)
    return {
        f"{name}.weight": codes,
        f"{name}.weight_scale": scale,
        f"{name}.comfy_quant": _conf(format = fmt),
    }


def _suffixes(parts: dict) -> dict:
    return {key.removeprefix(".weight"): value for key, value in parts.items()}


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_component_beside_the_dit_becomes_plain_weights(tmp_path, fmt):
    torch.manual_seed(0)
    weight, dit = torch.randn(64, 32), torch.randn(64, 32)
    tensors = {
        **_quantized(CONNECTOR, weight, fmt),
        **_quantized(DIT + "transformer_blocks.0.attn1.to_q", dit, fmt),
        CONNECTOR + ".bias": torch.ones(64),
    }
    path = _save(tmp_path / "ltx.safetensors", tensors)
    scan = cq.refuse_comfy_quant(path)
    assert len(scan.layers) == 2
    state = {k: v for k, v in tensors.items() if k.startswith(CONNECTOR)}

    def beside(key):
        return not video_ltx2.ltx23_is_dit_key(key)

    assert cq.widen_component(state, path, scan, beside, torch.bfloat16) == 1
    assert sorted(state) == [CONNECTOR + ".bias", CONNECTOR + ".weight"]
    assert state[CONNECTOR + ".weight"].dtype == torch.bfloat16
    assert _cos(state[CONNECTOR + ".weight"], weight) > 0.98
    assert list(cq.scan_part(scan, video_ltx2.ltx23_is_dit_key).layers) == [
        DIT + "transformer_blocks.0.attn1.to_q"
    ]


def test_connectors_with_the_older_scale_names_are_widened_too(tmp_path):
    weight = torch.randn(64, 32)
    parts = _quantized(CONNECTOR, weight, "float8_e4m3fn")
    tensors = {
        CONNECTOR + ".weight": parts[CONNECTOR + ".weight"],
        CONNECTOR + ".scale_weight": parts[CONNECTOR + ".weight_scale"],
        CONNECTOR + ".scale_input": torch.ones(1),
        DIT + "scaled_fp8": torch.zeros(2, dtype = torch.float8_e4m3fn),
    }
    path = _save(tmp_path / "ltx.safetensors", tensors)
    state = {k: v for k, v in tensors.items() if k.startswith(CONNECTOR)}
    scan = cq.refuse_comfy_quant(path)
    assert cq.widen_component(state, path, scan, lambda key: True, torch.bfloat16) == 1
    assert list(state) == [CONNECTOR + ".weight"]
    assert _cos(state[CONNECTOR + ".weight"], weight) > 0.98


def test_a_stop_and_a_full_host_end_the_widening_and_plain_connectors_stay(tmp_path, monkeypatch):
    from core.inference import diffusion_single_file_converters as conv, diffusion_small_host

    tensors = {
        **_quantized(CONNECTOR, torch.randn(64, 32), "int8_tensorwise"),
        DIT + "audio_embeddings_connector.x.weight": torch.randn(4, 4),
    }
    path = _save(tmp_path / "ltx.safetensors", tensors)
    scan = cq.refuse_comfy_quant(path)

    def widen(keep):
        state = dict(tensors)
        count = cq.widen_component(state, path, scan, keep, torch.bfloat16)
        return count, state

    count, state = widen(lambda key: "audio" in key)
    assert count == 0 and all(state[k] is v for k, v in tensors.items())

    def stop():
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(cq, "raise_if_load_stopped", stop)
        with pytest.raises(InterruptedError):
            widen(lambda key: True)
    monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda: (1024, 0))
    monkeypatch.setattr(conv, "HOST_RAM_CHECK_MIN_MIB", 0)
    with pytest.raises(conv.HostRamShortfallError):
        widen(lambda key: True)


def test_the_plan_counts_the_connectors_at_their_loaded_size(tmp_path, monkeypatch):
    layers = {CONNECTOR: 1024, DIT + "transformer_blocks.0.attn1.to_q": 1024}
    tensors = {}
    for name, dim in layers.items():
        tensors.update(_quantized(name, torch.randn(dim, dim), gi.ASYM_W4A8))
    path = _save(tmp_path / "ltx.safetensors", tensors)
    monkeypatch.setattr(vid, "comfy_int8_backend", lambda *a, **k: "native")
    target = types.SimpleNamespace(device = "cuda", torch_device = None, dtype = torch.bfloat16)

    def mib(family):
        return vid._video_comfy_resident_mib(
            types.SimpleNamespace(name = family, comfy_key_map = None),
            "base/repo",
            target,
            path,
            cq.refuse_comfy_quant(path),
        )

    assert (mib("ltx-2"), mib("ltx-2.5")) == (3, 2)


def _rename_back(name: str) -> str:
    for new, old in (
        ("video_connector.", "video_embeddings_connector."),
        ("audio_connector.", "audio_embeddings_connector."),
        ("transformer_blocks", "transformer_1d_blocks"),
        ("audio_text_proj_in", "text_embedding_projection.audio_aggregate_embed"),
        ("video_text_proj_in", "text_embedding_projection.video_aggregate_embed"),
        ("norm_q", "q_norm"),
        ("norm_k", "k_norm"),
    ):
        name = name.replace(new, old)
    return DIT + name


@pytest.fixture
def published(monkeypatch, tmp_path):
    pipe = tiny._tiny_ltx25([])
    config = {k: v for k, v in pipe.connectors.config.items() if not k.startswith("_")}
    monkeypatch.setattr(video_ltx2, "_CONNECTORS_CONFIG", config)
    tensors, plain = {DIT + "proj_out.bias": torch.zeros(4)}, {}
    for name, value in pipe.connectors.state_dict().items():
        stem = name.removesuffix(".weight")
        if name.endswith("weight") and value.dim() == 2 and ".attn1.to_q" in name:
            parts = _quantized(_rename_back(stem), value, gi.ASYM_W4A8)
            tensors.update(parts)
            book = parts.get(_rename_back(stem) + ".weight_codebook")
            plain[name] = gi.dequant_grouped(
                parts[_rename_back(stem) + ".weight"],
                parts[_rename_back(stem) + ".weight_s_rel"],
                parts[_rename_back(stem) + ".weight_s_channel"],
                book,
                16,
                4,
                16,
                torch.float32,
            )
        else:
            tensors[_rename_back(name)] = value
            plain[name] = value
    return pipe, _save(tmp_path / "ltx-2.3-22b-distilled-w4a8.safetensors", tensors), plain


def _assembled_23(monkeypatch, pipe, path):
    import diffusers

    class _Pipeline(types.SimpleNamespace):
        load_config = staticmethod(
            lambda *a, **k: {
                "scheduler": ["diffusers", "_Part"],
                "tokenizer": ["diffusers", "_Part"],
            }
        )

    monkeypatch.setattr(diffusers, "LTX2Pipeline", _Pipeline)
    monkeypatch.setattr(
        diffusers,
        "_Part",
        types.SimpleNamespace(from_pretrained = lambda *a, **k: None),
        raising = False,
    )
    monkeypatch.setattr(video_ltx2, "load_ltx23_vae", lambda *a, **k: None)
    monkeypatch.setattr(
        video_ltx2, "load_ltx23_audio_vae_and_vocoder", lambda *a, **k: (None, None)
    )
    monkeypatch.setattr(video_ltx2, "_load_extras_file", lambda *a, **k: {})
    return video_ltx2.load_ltx23_pipeline(
        path,
        base_repo = "Lightricks/LTX-2",
        torch_dtype = torch.float32,
        is_gguf = False,
        text_encoder = object(),
        transformer_override = pipe.transformer,
        comfy_scan = cq.refuse_comfy_quant(path),
    )


def test_a_file_with_quantized_connectors_draws_as_its_plain_weights_do(
    published,
    monkeypatch,
    saved,  # noqa: F811
):
    import numpy as np

    pipe, path, plain = published
    assert sum(cq.refuse_comfy_quant(path).counts().values()) == 2
    with monkeypatch.context() as patch:
        connectors = _assembled_23(patch, pipe, path).connectors
    for name, value in connectors.state_dict().items():
        assert torch.allclose(value, plain[name].float(), atol = 1e-6), name
    monkeypatch.setenv(video_ltx25.TWO_STAGE_ENV, "0")

    def clip(video_id, load):
        backend = tiny._backend(monkeypatch, [])
        load(backend._state.pipe.connectors)
        backend.begin_generate(video_id = video_id, prompt = "a red boat", seed = 3, **tiny._SHAPE)
        tiny._wait_idle(backend)
        return np.asarray(tiny._clip(saved, video_id)[0])

    want = clip("plain", lambda c: c.load_state_dict(plain))
    got = clip("file", lambda c: c.load_state_dict(connectors.state_dict()))
    assert got.size and np.array_equal(got, want)
    assert not np.array_equal(got, clip("zero", lambda c: [p.data.zero_() for p in c.parameters()]))


def test_the_ltx25_single_file_parts_take_quantized_connectors(published, monkeypatch, tmp_path):
    pipe, path, plain = published
    monkeypatch.setattr(video_ltx25, "ltx25_companion_path", lambda *a, **k: "none")
    read = video_ltx25._read_tensors
    monkeypatch.setattr(
        video_ltx25, "_read_tensors", lambda p, keep: {} if p == "none" else read(p, keep)
    )

    class _Built(Exception):
        pass

    def stop(cls, config, state, rename, dtype, *a):
        raise _Built(video_ltx2._apply_rename(state, rename))

    monkeypatch.setattr(video_ltx2, "_build_from_config", stop)
    with pytest.raises(_Built) as built:
        video_ltx25.assemble_ltx25_single_file_pipeline(
            object(),
            path,
            base = "Lightricks/LTX-2.5",
            torch_dtype = torch.float32,
            hf_token = None,
            comfy_scan = cq.refuse_comfy_quant(path),
        )
    state = built.value.args[0]
    assert sorted(state) == sorted(plain)
    assert all(torch.allclose(state[k], plain[k].float(), atol = 1e-6) for k in plain)


@pytest.fixture(params = [True, False])
def ltx25_file(request, tmp_path):
    weight = torch.randn(64, 32)
    tensors = {DIT + "proj_out.bias": torch.zeros(4), CONNECTOR + ".weight": weight}
    if request.param:
        tensors.update(_quantized(CONNECTOR, weight, "int8_tensorwise"))
    _save(tmp_path / "ltx-2.5-22b-distilled.safetensors", tensors)
    return tmp_path, [[CONNECTOR] if request.param else None]


# ltx25_file comes first: fake_runtime replaces torch.
def test_a_load_on_a_single_file_base_hands_the_quantized_layers_on(
    ltx25_file,
    fake_runtime,  # noqa: F811
    monkeypatch,
):
    folder, want = ltx25_file
    handed = []

    def assemble(transformer, path, **kwargs):
        scan = kwargs.get("comfy_scan")
        handed.append(scan and list(scan.layers))
        raise RuntimeError("assembled")

    monkeypatch.setattr(video_ltx25, "assemble_ltx25_single_file_pipeline", assemble)
    for loader in ("load_ltx25_transformer", "load_ltx25_comfy_transformer"):
        monkeypatch.setattr(video_ltx25, loader, lambda *a, **k: _FakeTransformer())
    with pytest.raises(RuntimeError, match = "assembled"):
        vid.VideoBackend().load_pipeline(
            str(folder),
            gguf_filename = "ltx-2.5-22b-distilled.safetensors",
            model_kind = "single_file",
            base_repo = "Lightricks/LTX-2.5",
            family_override = "ltx-2.5",
        )
    assert handed == want
