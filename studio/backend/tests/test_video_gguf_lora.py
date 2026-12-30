# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import json
import sys
import types

from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("stand_in_model_files")

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
gguf = pytest.importorskip("gguf")
pytest.importorskip("peft")
gguf_utils = pytest.importorskip("diffusers.quantizers.gguf.utils")
from safetensors.torch import save_file  # noqa: E402

import core.inference.video as video_mod  # noqa: E402
from core.inference import video_gguf_lora, video_lora  # noqa: E402
from core.inference.video_families import detect_video_family  # noqa: E402
from utils.account_context import OWNER, AccountContext, run_as  # noqa: E402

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
    """As a GGUF load holds it: each Linear is a GGUFLinear, Q8_0 where the width allows."""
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


def _plan(
    monkeypatch,
    family = "ltx-2.5",
    repo = "unsloth/LTX-2.5-GGUF",
    filename = "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf",
):
    def planned(*_a, **_k):
        raise _Planned

    monkeypatch.setattr(video_mod, "_detect_load_family", lambda *a, **k: _family(family))
    monkeypatch.setattr(video_mod, "_assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr("core.inference.video_minimax_h3.is_h3_native", planned)
    video_mod.VideoBackend().download_plan(
        repo,
        gguf_filename = filename,
        model_kind = "gguf",
        loras = [{"id": "some/repo", "weight": 1}],
    )


@pytest.mark.parametrize(
    "name",
    ["ltx-2.5", "ltx-2", "wan2.2-ti2v-5b", "wan2.1-t2v-1.3b", "wan2.1-t2v-14b"],
)
def test_an_ltx_or_wan_gguf_takes_loras(name):
    assert video_lora.load_refusal(_family(name), "gguf", None, [("a", 1.0)]) is None


def test_a_two_expert_wan_gguf_takes_catalog_pairs_and_refuses_single_loras():
    moe = _family("wan2.2-t2v-a14b")
    assert video_lora.load_refusal(moe, "gguf", None) is None
    for pair in ("lightx2v/Wan2.2-Distill-Loras", "lightx2v/Wan2.2-Lightning"):
        assert video_lora.load_refusal(moe, "gguf", None, [(pair, 1.0)]) is None
    assert "needs a pair" in video_lora.load_refusal(moe, "gguf", None, [("someone/solo", 1.0)])


def test_other_loads_refuse_as_before(monkeypatch):
    ltx25 = _family("ltx-2.5")
    wan5b = _family("wan2.2-ti2v-5b")
    assert "single-file" in video_lora.load_refusal(ltx25, "single_file", None)
    assert "single-file" in video_lora.load_refusal(wan5b, "single_file", None)
    for name in ("minimax-h3", "hunyuanvideo-1.5", "hunyuanvideo-1.5-720p"):
        assert "GGUF" in video_lora.load_refusal(_family(name), "gguf", None)
    monkeypatch.setenv(SWITCH, "0")
    assert "GGUF" in video_lora.load_refusal(ltx25, "gguf", None)
    assert "GGUF" in video_lora.load_refusal(wan5b, "gguf", None)


@pytest.mark.parametrize("source", PUBLISHED)
def test_every_published_layout_lands_on_the_packed_layers(tmp_path, source):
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
        assert layer.base_layer is base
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
    with torch.no_grad():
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
    Path(path).write_bytes(b"factors")
    monkeypatch.setattr(video_lora, "resolve", lambda specs, **k: (("style", path, 0.8, None),))
    asked = []

    def attach(module, files, **kwargs):
        asked.append((module is dit, list(files), kwargs["family"], kwargs["packed"]))
        monkeypatch.setattr(module, video_lora.SIDE_BRANCH_ATTR, 1, raising = False)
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
    assert status["lora_strength_in_place"] is bool(loras)
    assert (status["baked_lora_files"], status["switchable_loras"]) == (
        {},
        ["style"] if loras else [],
    )
    names = ("baked_loras", "baked_lora_specs", "baked_lora_files", "switchable_loras")
    seen = {
        account.username: run_as(account, backend.status)
        for account in (OWNER, AccountContext("a" * 32, "alice"))
    }
    assert {k: seen[OWNER.username][k] for k in names} == {k: status[k] for k in names}
    hidden = "another account's LoRA"
    assert {k: seen["alice"][k] for k in names} == {
        "baked_loras": [hidden] if loras else [],
        "baked_lora_specs": [],
        "baked_lora_files": {},
        "switchable_loras": [],
    }
    assert video_mod._memory_levers_key(backend._state).get("loras") == ("style" if loras else None)


def _tiny_wan_dit():
    return diffusers.WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 2,
        attention_head_dim = 16,
        in_channels = 4,
        out_channels = 4,
        text_dim = 32,
        freq_dim = 16,
        ffn_dim = 64,
        num_layers = 2,
        cross_attn_norm = True,
        qk_norm = "rms_norm_across_heads",
        rope_max_seq_len = 32,
    ).eval()


def test_wan_layouts_and_nonblock_projections_land_on_packed_layers(tmp_path):
    g = torch.Generator().manual_seed(5)
    dit = _tiny_wan_dit()
    dense = _tiny_wan_dit()
    dense.load_state_dict(dit.state_dict())
    mapping = {
        "diffusion_model.blocks.0.self_attn.q": "blocks.0.attn1.to_q",
        "diffusion_model.blocks.0.cross_attn.v": "blocks.0.attn2.to_v",
        "diffusion_model.blocks.0.ffn.0": "blocks.0.ffn.net.0.proj",
        "lora_unet_blocks_1_self_attn_o": "blocks.1.attn1.to_out.0",
        "lora_unet_blocks_1_ffn_2": "blocks.1.ffn.net.2",
        "diffusion_model.time_projection.1": "condition_embedder.time_proj",
        "diffusion_model.text_embedding.0": "condition_embedder.text_embedder.linear_1",
        "lora_unet__blocks_1_cross_attn_k": "blocks.1.attn2.to_k",
        "lora_unet__time_embedding_0": "condition_embedder.time_embedder.linear_1",
        "lora_unet_time_embedding_2": "condition_embedder.time_embedder.linear_2",
        "lora_unet_head_head": "proj_out",
    }
    st = {}
    for raw, target in mapping.items():
        lin = dit.get_submodule(target)
        st[f"{raw}.lora_down.weight"] = torch.randn(4, lin.in_features, generator = g) * 0.1
        st[f"{raw}.lora_up.weight"] = torch.randn(lin.out_features, 4, generator = g) * 0.1
    lora_path = str(tmp_path / "wan_all.safetensors")
    save_file(st, lora_path)

    _pack(dit)
    with torch.no_grad():
        for name, layer in dit.named_modules():
            if isinstance(layer, gguf_utils.GGUFLinear):
                dense.get_submodule(name).weight.copy_(_dense(layer))

    plain_dit = copy.deepcopy(dense)
    files = [(lora_path, 0.75)]
    assert _attach(dit, files, family = "wan2.2-ti2v-5b") == len(mapping)
    assert video_lora.bake_into_module_(dense, files, family = "wan2.2-ti2v-5b") == len(mapping)

    hidden = torch.randn(1, 4, 1, 8, 8, generator = g)
    timestep = torch.tensor([500])
    enc = torch.randn(1, 6, 32, generator = g)
    with torch.no_grad():
        plain = plain_dit(hidden, timestep, enc).sample
        got = dit(hidden, timestep, enc).sample
        want = dense(hidden, timestep, enc).sample
    # diffusers itself unpacks Q8_0 in float16, which alone moves this output by 6e-4.
    assert (want - plain).abs().max() > 0.05
    torch.testing.assert_close(got, want, rtol = 1e-3, atol = 2e-3)


def test_the_row_padding_wrapper_and_a_packed_wan_layer(tmp_path):
    from core.inference.diffusion_quant_pad import PadToMinM, wrap_small_m_linears

    g = torch.Generator().manual_seed(7)
    dit = _pack(_tiny_wan_dit())
    assert wrap_small_m_linears(dit, [n for n, _ in dit.named_modules()]) == ()
    target, other = "blocks.0.attn1.to_q", "blocks.0.attn2.to_k"
    st = {}
    for name in (target, other):
        lin = dit.get_submodule(name)
        st[f"{name}.lora_A.weight"] = torch.randn(4, lin.in_features, generator = g) * 0.1
        st[f"{name}.lora_B.weight"] = torch.randn(lin.out_features, 4, generator = g) * 0.1
    lora_path = str(tmp_path / "two.safetensors")
    save_file(st, lora_path)
    inputs = (torch.randn(1, 4, 1, 8, 8, generator = g), torch.tensor([500]))
    enc = torch.randn(1, 6, 32, generator = g)

    def run():
        with torch.no_grad():
            return dit(*inputs, enc).sample

    plain = run()
    attn = dit.blocks[0].attn1
    attn.to_q = PadToMinM(attn.to_q)
    with pytest.raises(ValueError, match = "PadToMinM"):
        _attach(dit, [(lora_path, 1.0)], family = "wan2.2-ti2v-5b")
    assert not any(hasattr(m, "lora_A") for m in dit.modules())
    attn.to_q = attn.to_q.inner
    torch.testing.assert_close(run(), plain, rtol = 0, atol = 0)

    assert _attach(dit, [(lora_path, 1.0)], family = "wan2.2-ti2v-5b") == 2
    adapted = run()
    assert (adapted - plain).abs().max() > 1e-3
    attn.to_q = PadToMinM(attn.to_q, pad_to = 64)
    torch.testing.assert_close(run(), adapted, rtol = 1e-5, atol = 1e-6)


@pytest.mark.parametrize(
    "layer, fits",
    [
        ("diffusion_model.blocks.3.self_attn.q", True),
        ("transformer.blocks.3.ffn.net.0.proj", True),
        ("lora_unet_blocks_0_cross_attn_k", True),
        ("diffusion_model.time_projection.1", True),
        ("lora_unet_head_head", True),
        ("lora_unet__blocks_0_cross_attn_k", True),
        ("lora_unet__time_projection_1", True),
        ("diffusion_model.transformer_blocks.3.audio_attn1.to_q", False),  # LTX-2
        ("transformer.transformer_blocks.0.attn.to_q", False),  # FLUX / Qwen / HV1.5
        ("transformer.single_transformer_blocks.0.attn.to_q", False),
        ("lora_unet_double_blocks_0_img_attn_proj", False),
        ("blocks.0.attn.qkv_proj", False),  # MiniMax-H3
    ],
)
def test_a_lora_of_another_model_ends_a_wan_plan(monkeypatch, layer, fits):
    from core.inference import diffusion_lora

    keys = [f"{layer}.lora_{side}.weight" for side in ("down", "up")]
    monkeypatch.setattr(diffusion_lora, "lora_sources", lambda *a, **k: [("some/repo", "x")])
    monkeypatch.setattr(diffusion_lora, "lora_file_keys", lambda *a, **k: keys)
    with pytest.raises(_Planned if fits else ValueError, match = None if fits else "different model"):
        _plan(
            monkeypatch,
            family = "wan2.2-ti2v-5b",
            repo = "unsloth/Wan2.2-TI2V-5B-GGUF",
            filename = "Wan2.2-TI2V-5B-Q4_K_M.gguf",
        )


def _tiny_wan_backend(monkeypatch, kind = "gguf"):
    import pickle
    from core.inference import diffusion_attention

    class _WanTok:
        model_max_length = 16

        def __call__(
            self,
            text,
            max_length = 16,
            **_,
        ):
            prompts = [text] if isinstance(text, str) else list(text)
            ids = torch.zeros(len(prompts), max_length, dtype = torch.long)
            mask = torch.zeros(len(prompts), max_length, dtype = torch.long)
            for row, p in enumerate(prompts):
                codes = [1 + (ord(c) % 90) for c in (p or "")][:max_length] or [1]
                ids[row, : len(codes)] = torch.tensor(codes, dtype = torch.long)
                mask[row, : len(codes)] = 1
            return types.SimpleNamespace(input_ids = ids, attention_mask = mask)

    class _WanTE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(128, 32)

        @property
        def dtype(self):
            return self.embed.weight.dtype

        @property
        def device(self):
            return self.embed.weight.device

        def forward(
            self,
            input_ids,
            attention_mask = None,
            **_,
        ):
            return types.SimpleNamespace(last_hidden_state = self.embed(input_ids))

    torch.manual_seed(0)
    dit = _tiny_wan_dit()
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLWan(
        base_dim = 16,
        z_dim = 4,
        dim_mult = [1, 1],
        num_res_blocks = 1,
        attn_scales = [],
        temperal_downsample = [False],
        latents_mean = [0.0] * 4,
        latents_std = [1.0] * 4,
        dropout = 0.0,
    ).eval()
    sched = diffusers.UniPCMultistepScheduler(
        beta_end = 0.02,
        beta_schedule = "linear",
        beta_start = 0.0001,
        flow_shift = 5.0,
        lower_order_final = True,
        num_train_timesteps = 1000,
        predict_x0 = True,
        prediction_type = "flow_prediction",
        solver_order = 2,
        solver_type = "bh2",
        use_flow_sigmas = True,
    )
    pipe = diffusers.WanPipeline(
        tokenizer = _WanTok(),
        text_encoder = _WanTE(),
        vae = vae,
        scheduler = sched,
        transformer = dit,
    )
    pipe.set_progress_bar_config(disable = True)

    monkeypatch.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
    monkeypatch.setattr(video_mod, "validate_video_request_shape", lambda *a, **k: None)
    backend = video_mod.VideoBackend()
    backend._state = video_mod._VideoLoadState(
        pipe = pipe,
        family = _family("wan2.2-ti2v-5b"),
        repo_id = "unsloth/Wan2.2-TI2V-5B-GGUF",
        base_repo = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        gguf_filename = "Wan2.2-TI2V-5B-Q8_0.gguf",
        device = "cpu",
        dtype = "float32",
        kind = kind,
    )
    backend._encode_mp4 = lambda frames, fps, audio, pipe, **kw: pickle.dumps((frames, audio))
    return backend


def test_a_wan_gguf_clip_through_videobackend_matches_the_merged_clip(
    monkeypatch,
    saved,
    tmp_path,  # noqa: F811
):
    import numpy as np

    fam = _family("wan2.2-ti2v-5b")
    backend = _tiny_wan_backend(monkeypatch)
    pipe = backend._state.pipe
    g = torch.Generator().manual_seed(9)
    st = {}
    native_leaves = {
        "attn1.to_q": "self_attn.q",
        "attn1.to_k": "self_attn.k",
        "attn1.to_v": "self_attn.v",
        "attn1.to_out.0": "self_attn.o",
        "attn2.to_q": "cross_attn.q",
        "attn2.to_k": "cross_attn.k",
        "attn2.to_v": "cross_attn.v",
        "attn2.to_out.0": "cross_attn.o",
        "ffn.net.0.proj": "ffn.0",
        "ffn.net.2": "ffn.2",
    }
    for idx in range(len(pipe.transformer.blocks)):
        for leaf, raw in native_leaves.items():
            lin = pipe.transformer.get_submodule(f"blocks.{idx}.{leaf}")
            key = f"diffusion_model.blocks.{idx}.{raw}"
            st[f"{key}.lora_down.weight"] = torch.randn(4, lin.in_features, generator = g) * 0.25
            st[f"{key}.lora_up.weight"] = torch.randn(lin.out_features, 4, generator = g) * 0.25
    path = str(tmp_path / "wan_style.safetensors")
    save_file(st, path)
    baked = (("wan_style", path, 1.0, None),)

    _pack(pipe.transformer.blocks)
    merged = _tiny_wan_backend(monkeypatch, kind = "pipeline")
    with torch.no_grad():
        for name, layer in pipe.transformer.blocks.named_modules():
            if isinstance(layer, gguf_utils.GGUFLinear):
                merged._state.pipe.transformer.blocks.get_submodule(name).weight.copy_(
                    _dense(layer)
                )

    shape = dict(width = 32, height = 32, num_frames = 5, steps = 3, guidance = 1.0, fps = 24)
    backend.begin_generate(prompt = "a red fox in snow", seed = 7, video_id = "plain", **shape)
    ltx._wait_idle(backend)

    specs = [("wan_style", 1.0)]
    video_mod.VideoBackend._bake_video_loras(pipe, baked, specs, fam = fam, packed = True)
    video_mod.VideoBackend._bake_video_loras(merged._state.pipe, baked, specs, fam = fam)

    for tag, run in (("beside", backend), ("merged", merged)):
        run.begin_generate(prompt = "a red fox in snow", seed = 7, video_id = tag, **shape)
        ltx._wait_idle(run)

    clips = {k: np.asarray(saved[k][0][0], dtype = np.int16) for k in ("plain", "beside", "merged")}
    apart = lambda a, b: float(np.abs(clips[a] - clips[b]).mean())  # noqa: E731
    assert apart("plain", "merged") > 1.0
    assert apart("beside", "merged") < 0.05
    status = backend.status()
    assert status["lora_refusal"] is None
    assert status["baked_loras"] == ["wan_style"] and status["lora_fuse"] == "side_branch"


def test_a_two_expert_wan_gguf_load_attaches_and_prices_both_experts(
    fake_runtime,
    monkeypatch,
    tmp_path,  # noqa: F811
):
    pair_id = "lightx2v/Wan2.2-Distill-Loras"
    sys.modules["torch"].float32.itemsize = 4
    sys.modules["torch"].bfloat16.itemsize = 2
    monkeypatch.setattr(video_mod, "apply_memory_plan", lambda *a, **k: ("none", False))

    high_lora = str(tmp_path / "high_lora.safetensors")
    low_lora = str(tmp_path / "low_lora.safetensors")
    # 1024x1024 A + B = 8 MiB in fp32; 1024x512 A + B = 4 MiB in fp32.
    save_file(
        {f"x.lora_{side}.weight": torch.zeros(1024, 1024) for side in "AB"},
        high_lora,
    )
    save_file(
        {f"y.lora_{side}.weight": torch.zeros(1024, 512) for side in "AB"},
        low_lora,
    )
    monkeypatch.setattr(
        video_lora,
        "resolve",
        lambda specs, **k: (("distill", high_lora, 1.0, low_lora),),
    )

    priced_dense_mib = []
    real_plan = video_mod.plan_diffusion_memory

    def spy_plan(**kwargs):
        priced_dense_mib.append(kwargs.get("model_dense_mib"))
        return real_plan(**kwargs)

    monkeypatch.setattr(video_mod, "plan_diffusion_memory", spy_plan)

    attached = []

    def attach(module, files, **kwargs):
        attached.append((module, list(files), kwargs["family"], kwargs["packed"]))
        return 1

    monkeypatch.setattr(video_lora, "bake_into_module_", attach)

    high_gguf = tmp_path / "HighNoise" / "Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf"
    low_gguf = tmp_path / "LowNoise" / "Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf"
    high_gguf.parent.mkdir()
    low_gguf.parent.mkdir()
    high_gguf.write_bytes(b"h" * (2 * 1024 * 1024))
    low_gguf.write_bytes(b"l" * (2 * 1024 * 1024))

    plain_backend = video_mod.VideoBackend()
    plain_backend.load_pipeline(
        str(tmp_path),
        gguf_filename = "LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf",
        base_repo = "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        family_override = "wan2.2-t2v-a14b",
    )
    plain_mib = priced_dense_mib[-1]
    priced_dense_mib.clear()

    backend = video_mod.VideoBackend()
    # LowNoise on purpose: load_pipeline puts HighNoise in transformer and LowNoise in transformer_2.
    status = backend.load_pipeline(
        str(tmp_path),
        gguf_filename = "LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf",
        base_repo = "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        family_override = "wan2.2-t2v-a14b",
        loras = [(pair_id, 1.0)],
    )
    lora_mib = priced_dense_mib[-1]
    pipe = backend._state.pipe
    assert status["loaded"] and status["model_kind"] == "gguf" and status["lora_refusal"] is None
    assert pipe.transformer is not pipe.transformer_2
    assert attached == [
        (pipe.transformer, [(high_lora, 1.0)], "wan2.2-t2v-a14b", True),
        (pipe.transformer_2, [(low_lora, 1.0)], "wan2.2-t2v-a14b", True),
    ]
    from core.inference.video_gguf_lora import resident_mib

    dtype = getattr(torch, backend._state.dtype)
    only_high = resident_mib([high_lora], dtype)
    both = resident_mib([high_lora, low_lora], dtype)
    assert both > only_high > 0
    assert lora_mib - plain_mib == both
    assert status["defaults"]["steps"] == 4 and status["defaults"]["guidance"] == 1.0
    assert video_mod._memory_levers_key(backend._state).get("loras") == pair_id


REQUEST = ("unsloth/LTX-2.5-GGUF", "Q4_K_M")
_LAYERS = [
    "transformer_blocks.0.attn1.to_q",
    "transformer_blocks.0.attn1.to_k",
    "transformer_blocks.0.ff.net.0.proj",
    "proj_out",
]


def _factor_file(
    tmp_path,
    dit,
    name,
    rank,
    dtype,
    scale = None,
    names = _LAYERS,
):
    g = torch.Generator().manual_seed(rank)
    st, metadata = {}, None
    for n in names:
        layer = dit.get_submodule(n)
        a, b = (rank, layer.in_features), (layer.out_features, rank)
        st[f"transformer.{n}.lora_A.weight"] = torch.randn(a, generator = g).to(dtype)
        st[f"transformer.{n}.lora_B.weight"] = torch.randn(b, generator = g).to(dtype)
        if scale == "alpha":
            st[f"transformer.{n}.alpha"] = torch.tensor(3.7)
    if scale == "patterns":
        config = {
            "r": 7,
            "lora_alpha": 5,
            "rank_pattern": {names[0]: rank},
            "alpha_pattern": {names[0]: 11, names[-1]: 1.3},
            "use_rslora": True,
        }
        metadata = {"lora_adapter_metadata": json.dumps(config)}
    path = tmp_path / f"{name}.safetensors"
    save_file(st, str(path), metadata = metadata)
    if scale == "sidecar":
        sidecar = {"lora_rank": rank, "lora_alpha": 3}
        path.with_suffix(".json").write_text(json.dumps(sidecar), encoding = "utf-8")
    return str(path)


def _loaded(
    dit,
    connectors,
    files,
    request = REQUEST,
):
    pipe = types.SimpleNamespace(transformer = dit, connectors = connectors)
    specs, baked = _asked(files)
    fam = _family("ltx-2.5")
    video_mod.VideoBackend._bake_video_loras(pipe, baked, specs, fam = fam, packed = True)
    recorded = video_lora.record_packed_source(pipe, request, specs, [e[1] for e in baked])
    assert recorded == video_lora.strength_in_place(pipe)
    return pipe


def _asked(files):
    specs = [(Path(path).stem, w) for path, w in files]
    return specs, tuple((i, path, w, None) for (i, w), (path, _w) in zip(specs, files) if w)


def _factors(dit):
    return {
        f"{n}.{side}": getattr(m, f"lora_{side}")[video_lora.SIDE_BRANCH_ADAPTER].weight
        for n, m in dit.named_modules()
        if hasattr(m, "lora_B")
        for side in "AB"
    }


def _same_bits(got, want):
    assert got.keys() == want.keys()
    for k, w in want.items():
        assert got[k].dtype == w.dtype and torch.equal(got[k], w), k


def _change(
    monkeypatch,
    backend,
    files,
    request = REQUEST,
):
    paths = {Path(path).stem: path for path, _w in files}
    monkeypatch.setattr(
        video_lora, "resolve", lambda specs, **k: tuple((i, paths[i], w, None) for i, w in specs)
    )
    asked = {"loras": _asked(files)[0], "_lora_request": request}
    return backend._change_lora_strength(_family("ltx-2.5"), asked, None)


def _resident(pipe):
    backend = video_mod.VideoBackend()
    backend._state = types.SimpleNamespace(pipe = pipe, h3_task = None, family = _family("ltx-2.5"))
    return backend


@pytest.mark.parametrize("scale", [None, "alpha", "patterns", "sidecar"])
@pytest.mark.parametrize("stored", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("compute", ["bfloat16", "float16", "float32"])
def test_a_new_strength_is_the_fresh_load_bit_for_bit(
    monkeypatch, tmp_path, compute, stored, scale
):
    dtype = getattr(torch, compute)
    dit, connectors = _models("2.5")
    one = _factor_file(tmp_path, dit, "one", 3, getattr(torch, stored), scale)
    two = _factor_file(tmp_path, dit, "two", 5, torch.float32, None, _LAYERS[1:3])
    _pack(dit, dtype)

    def files(first, second):
        return [(one, first), (two, second)]

    def fresh(*weights):
        other, more = _models("2.5")
        return _factors(_loaded(_pack(other, dtype), more, files(*weights)).transformer)

    pipe = _loaded(dit, connectors, files(1.0, 0.35))
    backend = _resident(pipe)
    held = _factors(dit)
    where = {k: p.data_ptr() for k, p in held.items()}
    _same_bits(held, fresh(1.0, 0.35))
    for weights in ((0.5, 0.35), (0.5, -0.8), (1.3, 0.1), (0.07, 1.9), (1.3, 0.35)):
        assert _change(monkeypatch, backend, files(*weights))
        now = _factors(dit)
        _same_bits(now, fresh(*weights))
        # Same parameters in the same storage: nothing compiled, pinned or captured goes stale.
        assert all(now[k] is held[k] and now[k].data_ptr() == where[k] for k in held)
    assert _change(monkeypatch, backend, files(0.0, 0.6))
    want = fresh(0.0, 0.6)
    now = _factors(dit)
    for n in _LAYERS:
        b = now[f"{n}.B"]
        assert not b[:, :3].any()
        assert n not in _LAYERS[1:3] or torch.equal(b[:, 3:], want[f"{n}.B"])
    assert not _change(monkeypatch, backend, files(0.0, 0.6))
    switched = {k: v.clone() for k, v in now.items()}
    assert _change(monkeypatch, backend, files(1.3, 0.6))
    assert _change(monkeypatch, backend, files(1.3, 0.6)[1:])
    _same_bits(_factors(dit), switched)
    assert not _change(monkeypatch, backend, files(1.3, 0.6)[::-1])
    three = _factor_file(tmp_path, dit, "three", 3, torch.float32)
    assert not _change(monkeypatch, backend, [(three, 1.0), (two, 0.6)])
    assert _change(monkeypatch, backend, files(1.3, 0.35))
    _same_bits(_factors(dit), fresh(1.3, 0.35))


def test_a_clip_after_a_new_strength_is_the_fresh_loads_clip(monkeypatch, saved, tmp_path):  # noqa: F811
    from core.inference import video_ltx25

    monkeypatch.setenv(video_ltx25.TWO_STAGE_ENV, "1")
    real = ltx._ltx2_modules()
    wide = dict(attention_head_dim = 32, cross_attention_dim = 64)

    def modules():
        got = types.SimpleNamespace(**vars(real))
        got.transformer = lambda **k: real.transformer(**{**k, **wide})
        return got

    monkeypatch.setattr(ltx, "_ltx2_modules", modules)

    dit = ltx._backend(monkeypatch, [])._state.pipe.transformer
    path = _ltx_lora(tmp_path, dit, 0.2)

    def loaded(strength, path = path):
        backend = ltx._backend(monkeypatch, [])
        pipe = backend._state.pipe
        _pack(pipe.transformer.transformer_blocks)
        if strength:
            specs, baked = _asked([(path, strength)])
            fam = _family("ltx-2.5")
            backend._bake_video_loras(pipe, baked, specs, fam = fam, packed = True)
            assert video_lora.record_packed_source(pipe, REQUEST, specs, [path])
        return backend

    def clip(backend, name):
        ltx._solo(backend, "a cat on a sofa", 11, name)
        return ltx._clip(saved, name)

    def same(a, b):
        return all((x is None and y is None) or (x == y).all() for x, y in zip(a, b))

    backend = loaded(1.0)
    first = clip(backend, "first")
    for strength in (0.4, 0.0, 1.3):
        assert _change(monkeypatch, backend, [(path, strength)])
        got = clip(backend, f"changed{strength}")
        assert same(got, clip(loaded(strength), f"fresh{strength}")), strength
        assert not same(got, first)
    assert _change(monkeypatch, backend, [])
    pipe = backend._state.pipe
    held = [m for m in pipe.transformer.modules() if hasattr(m, "lora_A")]
    factors = [(m.lora_A, m.lora_B) for m in held]
    for m in held:
        m.lora_A = m.lora_B = torch.nn.ModuleDict()
    assert held and same(clip(backend, "left out"), clip(loaded(0.0), "never had it"))
    for m, (a, b) in zip(held, factors):
        m.lora_A, m.lora_B = a, b
    assert _change(monkeypatch, backend, [(path, 1.0)])
    assert same(clip(backend, "back"), first)
    vars(backend._state).update(kind = "gguf", offload_policy = "streaming")
    monkeypatch.setattr(video_lora, "refuse_unusable_loras", lambda *a, **k: None)
    layers = [
        n for n, m in dit.named_modules() if isinstance(m, torch.nn.Linear) and ".attn1." in n
    ]
    other = _factor_file(tmp_path, dit, "other", 6, torch.float16, None, layers)
    assert _change(monkeypatch, backend, [(other, 0.1)])
    got = clip(backend, "another LoRA")
    assert same(got, clip(loaded(0.1, other), "loaded with it")) and not same(got, first)
    assert _change(monkeypatch, backend, [(path, 1.0)])
    assert same(clip(backend, "back again"), first)


def test_strengths_that_also_sit_elsewhere_still_load_the_model(monkeypatch, tmp_path):
    from core.inference import diffusion_layer_split_plan

    def pipe(names = _LAYERS):
        dit, connectors = _models("2.5")
        whole = torch.nn.ModuleDict({"connectors": connectors})
        path = tmp_path / "a.safetensors"
        st = {}
        for n in names:
            layer = (whole if n.startswith("connectors.") else dit).get_submodule(n)
            st[f"transformer.{n}.lora_A.weight"] = torch.randn(2, layer.in_features)
            st[f"transformer.{n}.lora_B.weight"] = torch.randn(layer.out_features, 2)
        save_file(st, str(path))
        return _loaded(_pack(dit), connectors, [(str(path), 1.0)])

    held = pipe()
    assert video_lora.strength_in_place(held)
    connector = next(
        f"connectors.{n}"
        for n, m in _models("2.5")[1].named_modules()
        if isinstance(m, torch.nn.Linear)
    )
    merged = pipe([*_LAYERS, connector])
    assert video_lora.lora_fuse_status(merged) == "side_branch"
    assert not video_lora.strength_in_place(merged)
    path = str(tmp_path / "a.safetensors")
    assert not _change(monkeypatch, _resident(merged), [(path, 0.5)])

    def again():
        delattr(held, video_lora.SIDE_BRANCH_SOURCE_ATTR)
        specs, _baked = _asked([(path, 1.0)])
        return video_lora.record_packed_source(held, REQUEST, specs, [path])

    assert again()
    held.transformer._unsloth_cfg_router = object()
    assert not again()
    del held.transformer._unsloth_cfg_router
    setattr(held, video_lora.SIDE_BRANCH_SOURCE_ATTR, None)
    with monkeypatch.context() as m:
        m.setattr(diffusion_layer_split_plan, "is_layer_split", lambda pipe: pipe is held)
        assert not again()
    setattr(held, video_lora.SIDE_BRANCH_SOURCE_ATTR, None)
    Path(path).unlink()
    assert not again()


def test_the_layers_of_the_lora_left_out_are_not_computed(monkeypatch, tmp_path):
    dit, connectors = _models("2.5")
    one = _factor_file(tmp_path, dit, "one", 3, torch.float32, None, _LAYERS[:2])
    two = _factor_file(tmp_path, dit, "two", 5, torch.float32, None, _LAYERS[1:3])
    pipe = _loaded(_pack(dit), connectors, [(one, 1.0), (two, 0.5)])
    resets = []
    monkeypatch.setattr("core.inference.diffusion_cuda_graph.reset_all", resets.append)

    def skipped(files):
        assert _change(monkeypatch, _resident(pipe), files)
        return [n for n in _LAYERS if getattr(dit.get_submodule(n), "disable_adapters", False)]

    assert skipped([(one, 0.7), (two, 0.5)]) == [] and not resets
    assert skipped([(one, 0.7)]) == [_LAYERS[2]] and len(resets) == 1
    assert skipped([(one, 0.4)]) == [_LAYERS[2]] and len(resets) == 1
    assert skipped([(two, 0.5)]) == [_LAYERS[0]] and len(resets) == 2
    assert skipped([]) == list(_LAYERS[:3])
    assert skipped([(one, 0.7), (two, 0.5)]) == [] and len(resets) == 4


def test_a_lora_switched_off_keeps_its_memory_price(monkeypatch, tmp_path):
    dit, connectors = _models("2.5")
    path = _factor_file(tmp_path, dit, "one", 3, torch.float32)
    pipe = _loaded(_pack(dit), connectors, [(path, 1.0)])
    backend = _resident(pipe)
    backend._state.kind = "gguf"

    def key():
        return video_mod._memory_levers_key(backend._state).get("loras")

    assert key() == "one"
    assert _change(monkeypatch, backend, [(path, 0.4)]) and key() == "one"
    assert _change(monkeypatch, backend, [(path, 0.0)]) and key() == "one|off"
    assert _change(monkeypatch, backend, [(path, 1.0)]) and key() == "one"
    assert _change(monkeypatch, backend, []) and key() == "one|off"


def test_leaving_it_out_loads_the_model_where_that_is_the_faster_one(monkeypatch, tmp_path):
    """Ryzen AI Max: only a GGUF without a LoRA runs its attention in INT8."""
    from core.inference import diffusion_gguf_w8a8 as w8
    from core.inference import diffusion_int8_attention as int8_attention
    from core.inference import diffusion_int8_attention_dispatch as dispatch

    card = types.SimpleNamespace(torch_device = "cuda:0")
    path = None
    for arch, whole, stays in (
        ("gfx1151", True, False),
        ("gfx1151", False, True),
        ("", True, True),
    ):
        monkeypatch.setattr(int8_attention, "_gfx_arch", lambda index, arch = arch: arch)
        monkeypatch.setattr(dispatch, "sys", types.SimpleNamespace(platform = "linux"))
        dit, connectors = _models("2.5")
        path = path or _factor_file(tmp_path, dit, "one", 3, torch.float32)
        pipe = _loaded(_pack(dit), connectors, [(path, 1.0)])
        setattr(dit, w8._WHOLE, whole)
        assert video_lora.record_packed_source(pipe, REQUEST, [("one", 1.0)], [path], target = card)
        backend = _resident(pipe)
        assert video_lora.switchable_loras(pipe) == (["one"] if stays else [])
        assert _change(monkeypatch, backend, [(path, 0.4)])
        assert _change(monkeypatch, backend, []) is stays
        assert backend._keeps_loras(None) is stays


def _wan_file(tmp_path, dit, name, seed):
    g = torch.Generator().manual_seed(seed)
    st = {}
    for raw, target in (
        ("blocks.0.self_attn.q", "blocks.0.attn1.to_q"),
        ("blocks.1.ffn.0", "blocks.1.ffn.net.0.proj"),
        ("time_projection.1", "condition_embedder.time_proj"),
    ):
        lin = dit.get_submodule(target)
        key = f"diffusion_model.{raw}"
        st[f"{key}.lora_down.weight"] = torch.randn(4, lin.in_features, generator = g) * 0.3
        st[f"{key}.lora_up.weight"] = torch.randn(lin.out_features, 4, generator = g) * 0.3
    path = str(tmp_path / f"{name}.safetensors")
    save_file(st, path)
    return path


def test_a_wan_gguf_with_one_denoiser_changes_in_place(monkeypatch, saved, tmp_path):  # noqa: F811
    import numpy as np

    fam = _family("wan2.2-ti2v-5b")
    path = _wan_file(tmp_path, _tiny_wan_dit(), "style", 9)

    def loaded(strength):
        backend = _tiny_wan_backend(monkeypatch)
        pipe = backend._state.pipe
        _pack(pipe.transformer.blocks)
        if strength:
            specs, baked = _asked([(path, strength)])
            backend._bake_video_loras(pipe, baked, specs, fam = fam, packed = True)
            assert video_lora.record_packed_source(pipe, REQUEST, specs, [path])
        return backend

    def clip(backend, name):
        shape = dict(width = 32, height = 32, num_frames = 5, steps = 3, guidance = 1.0, fps = 24)
        backend.begin_generate(prompt = "a red fox in snow", seed = 7, video_id = name, **shape)
        ltx._wait_idle(backend)
        return np.asarray(saved[name][0][0])

    backend = loaded(1.0)
    first = clip(backend, "first")
    for strength in (0.4, 0.0, 1.3):
        assert _change(monkeypatch, backend, [(path, strength)])
        fresh = loaded(strength)
        if strength:
            _same_bits(
                _factors(backend._state.pipe.transformer), _factors(fresh._state.pipe.transformer)
            )
        got = clip(backend, f"changed{strength}")
        assert np.array_equal(got, clip(fresh, f"fresh{strength}")), strength
        assert not np.array_equal(got, first)


@pytest.mark.parametrize("case", ["pair", "sampler"])
def test_a_wan_lora_with_a_second_half_or_a_sampler_loads_again(monkeypatch, tmp_path, case):
    """In place, the low-noise expert would keep the old strength, and 0 would keep the 4-step sampler."""
    pair_id = "lightx2v/Wan2.2-Distill-Loras"
    pair = case == "pair"
    fam = _family("wan2.2-t2v-a14b" if pair else "wan2.2-ti2v-5b")
    high, low = _pack(_tiny_wan_dit()), _pack(_tiny_wan_dit())
    paths = [_wan_file(tmp_path, _tiny_wan_dit(), n, i) for i, n in enumerate(("high", "low"))]
    pipe = types.SimpleNamespace(
        transformer = high,
        transformer_2 = low if pair else None,
        scheduler = diffusers.UniPCMultistepScheduler(use_flow_sigmas = True, flow_shift = 5.0),
    )
    lora_id = "style" if pair else pair_id
    specs = [(lora_id, 1.0)]
    baked = ((lora_id, paths[0], 1.0, paths[1] if pair else None),)
    video_mod.VideoBackend._bake_video_loras(pipe, baked, specs, fam = fam, packed = True)
    assert _factors(high) and bool(_factors(low)) is pair
    assert not video_lora.record_packed_source(pipe, REQUEST, specs, [paths[0]])
    assert not video_lora.strength_in_place(pipe) and video_lora.switchable_loras(pipe) == []
    # What the page is told is as before: attached, at its strength.
    assert video_lora.baked_lora_specs(pipe) == [{"id": lora_id, "weight": 1.0}]


def test_a_cast_denoiser_loads_again(monkeypatch, tmp_path):
    dit, connectors = _models("2.5")
    path = _factor_file(tmp_path, dit, "one", 3, torch.float32)
    pipe = _loaded(_pack(dit, torch.bfloat16), connectors, [(path, 1.0)])
    layer = dit.get_submodule(_LAYERS[0])
    layer.to(torch.float32)
    before = {k: v.clone() for k, v in _factors(dit).items()}
    assert not _change(monkeypatch, _resident(pipe), [(path, 0.3)])
    _same_bits(_factors(dit), before)


def test_the_factors_are_read_as_stored_and_one_layer_at_a_time(monkeypatch, tmp_path):
    dit, connectors = _models("2.5")
    path = _factor_file(tmp_path, dit, "one", 3, torch.bfloat16)
    _pack(dit, torch.bfloat16)
    pipe = _loaded(dit, connectors, [(path, 1.0)])
    read, widened = [], []
    real_read, real_stack = video_lora.read_deltas, video_lora._stacked_b

    def reading(*args, **kwargs):
        read.append(real_read(*args, **kwargs))
        return read[-1]

    def stacking(terms):
        widened.append([bool(p.any()) for k, p in _factors(dit).items() if k.endswith("B")])
        return real_stack(terms)

    monkeypatch.setattr(video_lora, "read_deltas", reading)
    monkeypatch.setattr(video_lora, "_stacked_b", stacking)
    for k, p in _factors(dit).items():
        if k.endswith("B"):
            p.data.zero_()
    assert _change(monkeypatch, _resident(pipe), [(path, 0.3)])
    assert {t.dtype for terms in read[0].values() for a, b, _s in terms for t in (a, b)} == {
        torch.bfloat16
    }
    assert [sum(row) for row in widened] == [0, 1, 2, 3]


def test_another_gguf_is_not_a_strength_change(monkeypatch, tmp_path):
    backend = video_mod.VideoBackend()
    asked = []
    monkeypatch.setattr(backend, "validate_load_request", lambda *a, **k: _family("ltx-2.5"))
    monkeypatch.setattr(video_mod, "refuse_without_guardrail_access", lambda *a, **k: None)
    monkeypatch.setattr(video_mod, "assert_video_precision_available", lambda *a, **k: None)
    monkeypatch.setattr(video_mod, "_ltx23_prequant_serves_on_card", lambda *a, **k: False)
    monkeypatch.setattr(video_mod, "auto_cuda_ordinal_for_load", lambda: None)
    monkeypatch.setattr(backend, "_run_load", lambda **k: asked.append(k["_lora_request"]))
    monkeypatch.setattr(
        video_mod,
        "account_thread",
        lambda target, kwargs, daemon: types.SimpleNamespace(start = lambda: target(**kwargs)),
    )
    monkeypatch.setattr(backend, "status", lambda: {})

    def request(name, base = "Lightricks/LTX-2.5-Diffusers"):
        backend._loading = None
        backend.begin_load(
            str(tmp_path),
            gguf_filename = name,
            model_kind = "gguf",
            base_repo = base,
            loras = [{"id": "a", "weight": 1.0}],
        )
        return asked[-1]

    for name in ("a-Q4_K_M.gguf", "a-Q6_K.gguf"):
        (tmp_path / name).write_bytes(b"weights")
    first = request("a-Q4_K_M.gguf")
    assert request("a-Q4_K_M.gguf") == first
    assert request("a-Q6_K.gguf") != first
    assert request("a-Q4_K_M.gguf", base = str(tmp_path)) != first
    (tmp_path / "a-Q4_K_M.gguf").write_bytes(b"new weights")
    assert request("a-Q4_K_M.gguf") != first
    file = tmp_path / "a-Q6_K.gguf"
    for name in (file.name, None):
        mark = video_mod._local_file_mark(str(file), name)
        assert mark and mark == video_mod._local_file_mark(str(tmp_path), file.name)
    assert video_mod._local_file_mark("unsloth/LTX-2.5-GGUF", file.name) is None
    assert video_mod._local_file_mark(str(tmp_path), None) is None


@pytest.mark.parametrize("rocm", [False, True])
def test_full_strength_factors_stay_in_their_file_and_still_take_a_new_strength(
    monkeypatch, tmp_path, rocm
):
    from safetensors.torch import save_file

    monkeypatch.setattr(
        "core.inference.rocm_shared_mapping.shared_mapping_wanted", lambda *_a: rocm
    )
    g = torch.Generator().manual_seed(0)
    state = {
        "diffusion_model.proj.lora_A.weight": torch.randn(4, 32, generator = g).bfloat16(),
        "diffusion_model.proj.lora_B.weight": torch.randn(16, 4, generator = g).bfloat16(),
    }
    path = tmp_path / "one.safetensors"
    save_file(state, str(path))
    before = path.read_bytes()

    def build(strength):
        module = torch.nn.Module()
        module.proj = torch.nn.Linear(32, 16, bias = False, dtype = torch.bfloat16)
        torch.nn.init.zeros_(module.proj.weight)
        deltas = video_lora.read_deltas([(str(path), strength)], family = "ltx-2.5", as_stored = True)
        read = [t.data_ptr() for t in deltas["proj"][0][:2]]
        video_gguf_lora.attach_(module, deltas)
        name = video_lora.SIDE_BRANCH_ADAPTER
        held = [module.proj.lora_A[name].weight, module.proj.lora_B[name].weight]
        return module, held, [t.data_ptr() for t in held] == read

    module, held, same_pages = build(1.0)
    assert same_pages is not rocm
    assert torch.equal(held[0], state["diffusion_model.proj.lora_A.weight"])
    assert torch.equal(held[1], state["diffusion_model.proj.lora_B.weight"])
    assert build(0.5)[2] is False
    video_lora.rescale_side_branch_(module, [(str(path), 0.5)], family = "ltx-2.5")
    x = torch.randn(2, 32, generator = g).bfloat16()
    with torch.no_grad():
        assert torch.equal(module.proj(x), build(0.5)[0].proj(x))
    assert path.read_bytes() == before
