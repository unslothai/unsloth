# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LoRAs on a GGUF of LTX-2.x: refused before, now kept beside the packed layers. The clip test renders a tiny real
LTX-2.5 pipeline through the real VideoBackend; the load test runs the real ``load_pipeline`` with stand-in files."""

from __future__ import annotations

import sys
import types

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
gguf = pytest.importorskip("gguf")
pytest.importorskip("peft")
gguf_utils = pytest.importorskip("diffusers.quantizers.gguf.utils")
from safetensors.torch import save_file  # noqa: E402

import core.inference.video as video_mod  # noqa: E402
from core.inference import video_lora  # noqa: E402
from core.inference.video_families import detect_video_family  # noqa: E402

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_video_batch_ltx25 as ltx  # noqa: E402
from test_video_backend import (  # noqa: E402, F401 - fixtures by name
    _FakePipe,
    _FakeTransformer,
    _pin_video_fetch_to_the_named_repo,
    fake_runtime,
)
from test_video_batch_ltx25 import saved  # noqa: E402, F401
import test_video_lora_ltx2_layouts as layouts  # noqa: E402
from test_video_lora_ltx2_layouts import (  # noqa: E402
    _FAMILY,
    PUBLISHED,
    _linear_shapes,
    _models,
    _published,
    _write_lora,
)

T = gguf.GGMLQuantizationType
SWITCH = "UNSLOTH_VIDEO_GGUF_LORA"


@pytest.fixture(autouse = True)
def _defaults(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)
    # Q8_0 packs 32 values to a block, so the denoiser is wider than the merge tests' one.
    for name, value in (
        ("attention_head_dim", 32),
        ("cross_attention_dim", 64),
        ("audio_attention_head_dim", 16),
        ("audio_cross_attention_dim", 32),
    ):
        monkeypatch.setitem(layouts._SMALL_T, name, value)


def _pack(module, dtype = torch.float32):
    """``module`` as a GGUF load holds it: every Linear a GGUFLinear, Q8_0 where the width allows it, else plain."""
    for name, lin in list(module.named_modules()):
        if type(lin) is not torch.nn.Linear:
            continue
        packed = gguf_utils.GGUFLinear(
            lin.in_features, lin.out_features, bias = lin.bias is not None, compute_dtype = dtype
        )
        packed.weight, packed.bias = lin.weight, lin.bias
        if lin.in_features % 32 == 0:
            raw = gguf.quants.quantize(lin.weight.detach().float().numpy(), T.Q8_0)
            packed.weight = gguf_utils.GGUFParameter(
                torch.from_numpy(raw.copy()), requires_grad = False, quant_type = T.Q8_0
            )
        parent, _, leaf = name.rpartition(".")
        setattr(module.get_submodule(parent), leaf, packed)
    return module


def _dense(layer):
    w = layer.weight
    if isinstance(w, gguf_utils.GGUFParameter):
        return torch.from_numpy(gguf.quants.dequantize(w.as_tensor().numpy(), T.Q8_0))
    return w.float()


def _family(name):
    return detect_video_family("", override = name)


def _attach(*args, **kwargs):
    return video_lora.bake_into_module_(*args, packed = True, **kwargs)


class _Planned(Exception):
    """The plan got past the LoRA checks."""


def _plan(monkeypatch):
    def planned(*_a, **_k):
        raise _Planned

    monkeypatch.setattr(video_mod, "_detect_load_family", lambda *a, **k: _family("ltx-2.5"))
    monkeypatch.setattr(video_mod, "_assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr("core.inference.video_minimax_h3.is_h3_native", planned)
    video_mod.VideoBackend().download_plan(
        "unsloth/LTX-2.5-GGUF",
        gguf_filename = "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf",
        model_kind = "gguf",
        loras = [{"id": "some/repo", "weight": 1}],
    )


# ---- who may load what -------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ltx-2.5", "ltx-2"])
def test_an_ltx_gguf_takes_loras(name):
    assert video_lora.load_refusal(_family(name), "gguf", None, [("a", 1.0)]) is None


def test_other_loads_refuse_as_before(monkeypatch):
    ltx25 = _family("ltx-2.5")
    assert "single-file" in video_lora.load_refusal(ltx25, "single_file", None)
    for name in ("wan2.2-ti2v-5b", "minimax-h3"):
        assert "GGUF" in video_lora.load_refusal(_family(name), "gguf", None)
    monkeypatch.setenv(SWITCH, "0")
    assert "GGUF" in video_lora.load_refusal(ltx25, "gguf", None)


# ---- the branch itself -------------------------------------------------------------------------


@pytest.mark.parametrize("source", PUBLISHED)
def test_every_published_layout_lands_on_the_packed_layers(tmp_path, source):
    """Base output plus the LoRA's own delta on each denoiser layer; connector parts merge as in the dense build."""
    entry = _published()[source]
    family = _FAMILY[entry["version"]]
    dit, connectors = _models(entry["version"])
    shapes, ref = _linear_shapes(dit, connectors, entry["modules"])
    path = tmp_path / "published.safetensors"
    st = _write_lora(path, entry["modules"], shapes, metadata = entry["metadata"] or None)
    dense_dit, dense_connectors = _models(entry["version"])
    files = [(str(path), 0.5)]
    video_lora.bake_into_module_(dense_dit, files, family = family, connectors = dense_connectors)
    _pack(dit)
    layers = dict(dit.named_modules())
    assert (
        sum(
            isinstance(m.weight, gguf_utils.GGUFParameter)
            for m in layers.values()
            if hasattr(m, "weight")
        )
        > 20
    )
    assert _attach(dit, files, family = family, connectors = connectors) == len(entry["modules"])
    for k, v in connectors.state_dict().items():
        assert torch.equal(v, dense_connectors.state_dict()[k]), k
    now = dict(dit.named_modules())
    for m in entry["modules"]:
        comp, name = ref[f"{m}.lora_A.weight"]
        if comp != "transformer":
            continue
        base, layer = layers[name], now[name]
        assert layer.base_layer is base  # still packed
        delta = 0.5 * st[f"{m}.lora_B.weight"] @ st[f"{m}.lora_A.weight"]
        x = torch.randn(2, 3, base.in_features)
        with torch.no_grad():
            want = base(x) + torch.nn.functional.linear(x, delta)
            torch.testing.assert_close(layer(x), want, rtol = 1e-4, atol = 1e-5)


def test_the_sum_is_added_into_the_packed_layers_output(tmp_path):
    dit, connectors = _models("2.5")
    name = "transformer_blocks.0.attn1.to_q"
    layer = dit.get_submodule(name)
    st = {
        f"transformer.{name}.lora_A.weight": torch.randn(2, layer.in_features),
        f"transformer.{name}.lora_B.weight": torch.randn(layer.out_features, 2),
    }
    save_file(st, str(tmp_path / "a.safetensors"))
    _pack(dit, torch.bfloat16)
    _attach(dit, [(str(tmp_path / "a.safetensors"), 1.0)], family = "ltx-2.5")
    adapted, made = dit.get_submodule(name), []
    real = adapted.base_layer.forward
    adapted.base_layer.forward = lambda x: made.append(real(x)) or made[-1]
    x = torch.randn(4, layer.in_features, dtype = torch.bfloat16)
    with torch.no_grad():
        assert adapted(x) is made[0]
    assert adapted.lora_A[video_lora.SIDE_BRANCH_ADAPTER].weight.dtype == torch.bfloat16
    # an offload hook on a factor runs only when the factor is called
    from diffusers.hooks import HookRegistry, ModelHook

    seen = []

    class Onload(ModelHook):
        def pre_forward(self, module, *args, **kwargs):
            seen.append(1)
            return args, kwargs

    factor = adapted.lora_B[video_lora.SIDE_BRANCH_ADAPTER]
    HookRegistry.check_if_exists_or_initialize(factor).register_hook(Onload(), "onload")
    with torch.no_grad():
        adapted(x)
    assert seen == [1]


def test_adapters_of_different_ranks_add_up(tmp_path):
    from core.inference import diffusion_lora_memory

    dit, _connectors = _models("2.5")
    names = [f"transformer_blocks.0.attn1.{n}" for n in ("to_q", "to_k")]
    files, delta = [], {n: 0 for n in names}
    for i, (rank, weight, adapted) in enumerate(((2, 1.0, names), (5, -0.5, names[1:]))):
        st = {}
        for name in adapted:
            layer = dit.get_submodule(name)
            a, b = torch.randn(rank, layer.in_features), torch.randn(layer.out_features, rank)
            st[f"transformer.{name}.lora_A.weight"], st[f"transformer.{name}.lora_B.weight"] = a, b
            delta[name] = delta[name] + weight * b @ a
        files.append((str(tmp_path / f"{i}.safetensors"), weight))
        save_file(st, files[-1][0])
    _pack(dit)
    assert _attach(dit, files, family = "ltx-2.5") == 2
    assert not any(p.is_meta for p in dit.parameters())
    for name, rank in zip(names, (2, 7)):
        layer = dit.get_submodule(name)
        assert layer.r == {video_lora.SIDE_BRANCH_ADAPTER: rank}
        x = torch.randn(3, layer.in_features)
        with torch.no_grad():
            want = layer.base_layer(x) + torch.nn.functional.linear(x, delta[name])
            torch.testing.assert_close(layer(x), want, rtol = 1e-4, atol = 1e-4)
            torch.testing.assert_close(
                super(type(layer), layer).forward(x), want, rtol = 1e-4, atol = 1e-4
            )
    # the forward's working memory is priced from the real ranks
    out = dit.get_submodule(names[1]).out_features
    assert diffusion_lora_memory._widest_layer_bytes_per_token(dit, 4) == (2 * out + 7) * 4


@pytest.mark.parametrize("broken", ["shape", "layer"])
def test_a_lora_of_another_model_changes_nothing(tmp_path, broken):
    dit, connectors = _models("2.5")
    entry = _published()[
        "Lightricks/LTX-2.5-Diffusers:ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
    ]
    shapes, _ref = _linear_shapes(dit, connectors, entry["modules"])
    path = tmp_path / "bad.safetensors"
    if broken == "shape":
        first = next(m for m in entry["modules"] if "connector" not in m)
        shapes[first] = (shapes[first][0] + 1, shapes[first][1])
    st = _write_lora(path, entry["modules"], shapes)
    if broken == "layer":
        st["transformer_blocks.0.nope.lora_A.weight"] = torch.zeros(2, 8)
        st["transformer_blocks.0.nope.lora_B.weight"] = torch.zeros(8, 2)
        save_file(st, str(path))
    _pack(dit)
    names = [n for n, _ in dit.named_modules()]
    before = {k: v.clone() for k, v in connectors.state_dict().items()}
    with pytest.raises(ValueError, match = "LoRA"):
        _attach(dit, [(str(path), 1.0)], family = "ltx-2.5", connectors = connectors)
    assert [n for n, _ in dit.named_modules()] == names
    assert all(torch.equal(v, before[k]) for k, v in connectors.state_dict().items())


def test_q_k_v_with_a_lora_still_share_their_int8_input():
    from core.inference import diffusion_gguf_w8a8 as w8

    attn = torch.nn.Module()
    for name in ("to_q", "to_k", "to_v"):
        wrapped = torch.nn.Module()
        wrapped.base_layer = torch.nn.Linear(4, 4)
        setattr(wrapped.base_layer, w8._MARK, 1)
        attn.add_module(name, wrapped)
    w8._mark_shared(attn)
    kept = [getattr(getattr(attn, n).base_layer, w8._KEEP) for n in ("to_q", "to_k", "to_v")]
    assert kept == [True, True, False]


def test_the_factors_are_priced_in_the_dtype_they_run_in(tmp_path):
    from core.inference.video_gguf_lora import resident_mib

    path = str(tmp_path / "a.safetensors")
    factors = {f"x.lora_{side}.weight": torch.zeros(1024, 1024) for side in "AB"}
    save_file({**factors, "x.alpha": torch.tensor(1.0)}, path)
    assert resident_mib([path], torch.bfloat16) == 4
    assert resident_mib([path, path], torch.float32) == 16  # a card without bf16
    assert resident_mib([str(tmp_path / "missing.safetensors")], torch.bfloat16) == 0


# ---- a LoRA of another model -------------------------------------------------------------------


@pytest.mark.parametrize(
    "layer, fits",
    [
        ("diffusion_model.transformer_blocks.3.audio_attn1.to_q", True),
        ("transformer.transformer_blocks.3.ff.net.0.proj", True),
        ("diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q", True),
        ("lora_unet_transformer_blocks_0_attn1_to_k", True),
        ("diffusion_model.blocks.0.self_attn.q", False),  # Wan
        ("transformer.transformer_blocks.0.attn.to_q", False),  # FLUX, Qwen-Image
        ("transformer.single_transformer_blocks.0.attn.to_q", False),
        ("lora_unet_double_blocks_0_img_attn_proj", False),
    ],
)
def test_a_lora_of_another_model_ends_the_plan(monkeypatch, layer, fits):
    """The page plans before it downloads: the header alone refuses it."""
    from core.inference import diffusion_lora

    keys = [f"{layer}.lora_{side}.weight" for side in ("down", "up")]
    monkeypatch.setattr(diffusion_lora, "lora_sources", lambda *a, **k: [("some/repo", "x")])
    monkeypatch.setattr(diffusion_lora, "lora_file_keys", lambda *a, **k: keys)
    with pytest.raises(_Planned if fits else ValueError, match = None if fits else "different model"):
        _plan(monkeypatch)


@pytest.mark.parametrize("source", PUBLISHED)
def test_no_published_ltx_lora_reads_as_another_models(source):
    keys = [f"{m}.lora_A.weight" for m in _published()[source]["modules"]]
    assert video_lora._not_ltx2_module(keys) is None


def test_an_unreadable_header_is_left_to_the_load(monkeypatch):
    from core.inference import diffusion_lora

    def offline(*_a, **_k):
        raise OSError("no network")

    monkeypatch.setattr(diffusion_lora, "lora_sources", offline)
    with pytest.raises(_Planned):
        _plan(monkeypatch)


# ---- the backend -------------------------------------------------------------------------------


def _ltx_lora(tmp_path, dit, scale):
    g = torch.Generator().manual_seed(3)
    st = {}
    for name, lin in dit.named_modules():
        if name.startswith("transformer_blocks.") and isinstance(lin, torch.nn.Linear):
            key = f"diffusion_model.{name}"
            st[f"{key}.lora_A.weight"] = torch.randn(4, lin.in_features, generator = g) * scale
            st[f"{key}.lora_B.weight"] = torch.randn(lin.out_features, 4, generator = g) * scale
    path = tmp_path / "style.safetensors"
    save_file(st, str(path))
    return str(path)


def test_a_clip_of_the_packed_model_shows_the_lora(monkeypatch, saved, tmp_path):  # noqa: F811
    """The clip with the LoRA beside the packed layers is the clip of the same weights with the LoRA merged."""
    import numpy as np
    from core.inference import video_ltx25

    monkeypatch.setenv(video_ltx25.TWO_STAGE_ENV, "1")
    real = ltx._ltx2_modules()
    wide = dict(attention_head_dim = 32, cross_attention_dim = 64)

    def modules():
        got = types.SimpleNamespace(**vars(real))
        got.transformer = lambda **k: real.transformer(**{**k, **wide})
        return got

    monkeypatch.setattr(ltx, "_ltx2_modules", modules)
    fam = _family("ltx-2.5")
    backend = ltx._backend(monkeypatch, [])
    pipe = backend._state.pipe
    path = _ltx_lora(tmp_path, pipe.transformer, 0.2)
    baked = (("style", path, 1.0, None),)
    _pack(pipe.transformer.transformer_blocks)
    merged = ltx._backend(monkeypatch, [])
    with torch.no_grad():  # the packed values, dense
        for name, layer in pipe.transformer.transformer_blocks.named_modules():
            if isinstance(layer, gguf_utils.GGUFLinear):
                block = merged._state.pipe.transformer.transformer_blocks.get_submodule(name)
                block.weight.copy_(_dense(layer))
    ltx._solo(backend, "a cat on a sofa", 11, "plain")
    specs = [("style", 1.0)]
    video_mod.VideoBackend._bake_video_loras(pipe, baked, specs, fam = fam, packed = True)
    video_mod.VideoBackend._bake_video_loras(merged._state.pipe, baked, specs, fam = fam)
    ltx._solo(backend, "a cat on a sofa", 11, "beside")
    ltx._solo(merged, "a cat on a sofa", 11, "merged")
    clips = {k: ltx._clip(saved, k)[0].astype(np.int16) for k in ("plain", "beside", "merged")}
    apart = lambda a, b: float(np.abs(clips[a] - clips[b]).mean())  # noqa: E731
    assert apart("plain", "merged") > 1
    assert apart("beside", "merged") < 0.05
    status = backend.status()
    assert status["baked_loras"] == ["style"] and status["lora_fuse"] == "side_branch"
    assert status["baked_lora_specs"] == [{"id": "style", "weight": 1.0}]


@pytest.mark.parametrize("loras", [None, [("style", 0.8)]])
def test_a_real_gguf_load_attaches_them(fake_runtime, monkeypatch, tmp_path, loras):  # noqa: F811
    from core.inference import video_ltx25, video_ltx25_qk_rope, video_ltx25_stg_gates

    monkeypatch.setattr(video_ltx25_qk_rope, "install_ltx2_fused_qk_rope", lambda *a, **k: 0)
    monkeypatch.setattr(video_ltx25_stg_gates, "install_ltx2_stg_gates", lambda *a, **k: 0)
    monkeypatch.setattr(video_mod, "apply_memory_plan", lambda *a, **k: ("none", False))
    dit = _FakeTransformer()
    monkeypatch.setattr(_FakePipe, "transformer", dit, raising = False)
    monkeypatch.setattr(video_ltx25, "load_ltx25_transformer", lambda *a, **k: dit)
    monkeypatch.setattr(video_ltx25, "load_latent_upsampler", lambda *a, **k: None)
    path = str(tmp_path / "style.safetensors")
    monkeypatch.setattr(video_lora, "resolve", lambda specs, **k: (("style", path, 0.8, None),))
    asked = []

    def attach(module, files, **kwargs):
        asked.append((module is dit, list(files), kwargs["family"], kwargs["packed"]))
        return 1

    monkeypatch.setattr(video_lora, "bake_into_module_", attach)
    (tmp_path / "ltx-2.5-22b-distilled-Q4_K_M.gguf").write_bytes(b"weights")
    backend = video_mod.VideoBackend()
    status = backend.load_pipeline(
        str(tmp_path),
        gguf_filename = "ltx-2.5-22b-distilled-Q4_K_M.gguf",
        base_repo = "Lightricks/LTX-2.5-Diffusers",
        family_override = "ltx-2.5",
        loras = loras,
    )
    assert status["loaded"] and status["model_kind"] == "gguf" and status["lora_refusal"] is None
    assert asked == ([(True, [(path, 0.8)], "ltx-2.5", True)] if loras else [])
    assert status["baked_loras"] == (["style"] if loras else [])
    # a memory peak measured without the LoRA, or with another one, is not read for a load with it
    assert video_mod._memory_levers_key(backend._state).get("loras") == ("style" if loras else None)
