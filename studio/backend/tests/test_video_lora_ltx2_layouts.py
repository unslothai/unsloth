# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2 / LTX-2.3 / LTX-2.5 video LoRAs in the original ltx-core layout (the Lightricks releases, ltx-trainer and the
community trainers) bake into the diffusers denoiser and text connectors. The module names come from the real
published safetensors headers (tests/fixtures/ltx2_lora_module_names.json, block indices folded to 0) and are baked
into one-layer LTX2 models with the released configs' structure flags."""

from __future__ import annotations

import inspect
import json
import re
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
from safetensors.torch import save_file  # noqa: E402

from core.inference import video_lora  # noqa: E402

try:
    from diffusers import LTX2VideoTransformer3DModel
    from diffusers.loaders.lora_pipeline import LTX2LoraLoaderMixin
    try:
        from diffusers import LTX2TextConnectors
    except ImportError:
        from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors
except Exception:  # noqa: BLE001 - diffusers without LTX-2
    pytest.skip("diffusers has no LTX-2 models", allow_module_level = True)

FIXTURE = Path(__file__).parent / "fixtures" / "ltx2_lora_module_names.json"
RANK = 2
KEYS_ENV = "UNSLOTH_VIDEO_LTX2_LORA_KEYS"

_SMALL_T = dict(
    num_layers = 1,
    num_attention_heads = 2,
    attention_head_dim = 8,
    in_channels = 4,
    out_channels = 4,
    cross_attention_dim = 16,
    audio_num_attention_heads = 2,
    audio_attention_head_dim = 4,
    audio_in_channels = 4,
    audio_out_channels = 4,
    audio_cross_attention_dim = 8,
    caption_channels = 8,
)
_SMALL_C = dict(
    caption_channels = 8,
    text_proj_in_factor = 2,
    video_connector_num_attention_heads = 2,
    video_connector_attention_head_dim = 8,
    video_connector_num_layers = 1,
    video_connector_num_learnable_registers = 4,
    audio_connector_num_attention_heads = 2,
    audio_connector_attention_head_dim = 4,
    audio_connector_num_layers = 1,
    audio_connector_num_learnable_registers = 4,
)
# The structure flags of the released transformer/ and connectors/ configs (Lightricks/LTX-2, diffusers/LTX-2.3-Diffusers,
# Lightricks/LTX-2.5-Diffusers); every width is shrunk.
_V23_T = dict(
    gated_attn = True,
    cross_attn_mod = True,
    audio_gated_attn = True,
    audio_cross_attn_mod = True,
    perturbed_attn = True,
    use_prompt_embeddings = False,
)
_V23_C = dict(
    video_gated_attn = True,
    audio_gated_attn = True,
    per_modality_projections = True,
    proj_bias = True,
    video_hidden_dim = 16,
    audio_hidden_dim = 8,
)
_FLAGS = {
    "2.0": ({}, {}),
    "2.3": (_V23_T, _V23_C),
    "2.5": (
        {
            **_V23_T,
            "ff_bias": False,
            "audio_ff_bias": True,
            "use_keyframes_abs_pos_embedding": True,
            "use_prompt_adaln_single": True,
        },
        _V23_C,
    ),
}
_FAMILY = {"2.0": "ltx-2", "2.3": "ltx-2", "2.5": "ltx-2.5"}


def _models(version, dtype = torch.float32):
    t_flags, c_flags = _FLAGS[version]
    # diffusers <= 0.41 (Studio's Python 3.10 pin) predates the LTX-2.3 / 2.5 structure flags.
    for cls, flags in ((LTX2VideoTransformer3DModel, t_flags), (LTX2TextConnectors, c_flags)):
        absent = set(flags) - set(inspect.signature(cls.__init__).parameters)
        if absent:
            pytest.skip(f"diffusers {diffusers.__version__} {cls.__name__} lacks {sorted(absent)}")
    torch.manual_seed(0)
    transformer = LTX2VideoTransformer3DModel(**{**_SMALL_T, **t_flags}).to(dtype).eval()
    connectors = LTX2TextConnectors(**{**_SMALL_C, **c_flags}).to(dtype).eval()
    return transformer, connectors


def _published():
    return json.loads(FIXTURE.read_text(encoding = "utf-8"))


def _write_lora(
    path,
    modules,
    shapes,
    *,
    metadata = None,
    seed = 0,
):
    """A random rank-2 LoRA under the given (original-layout) module names; ``shapes``: module -> (out, in)."""
    g = torch.Generator().manual_seed(seed)
    st = {}
    for name in modules:
        out_f, in_f = shapes[name]
        st[f"{name}.lora_A.weight"] = torch.randn(RANK, in_f, generator = g) * 0.1
        st[f"{name}.lora_B.weight"] = torch.randn(out_f, RANK, generator = g) * 0.1
    save_file(st, str(path), metadata = metadata)
    return st


def _reference_modules(keys):
    """Original key -> (component, diffusers module) the reference way: diffusers' LTX-2 LoRA converter, with the
    connector blocks it sends to ``transformer.*`` renamed as its checkpoint converter does (convert_ltx2_to_diffusers)."""
    out = {}
    for src in keys:
        converted = LTX2LoraLoaderMixin.lora_state_dict({src: torch.zeros(1)})
        (key,) = [k for k in converted if k.startswith(("transformer.", "connectors."))]
        hit = re.match(
            r"transformer\.(video|audio)_embeddings_connector\.transformer_1d_blocks\.(.*)$", key
        )
        if hit:
            key = f"connectors.{hit.group(1)}_connector.transformer_blocks.{hit.group(2)}"
        comp, _, rest = key.partition(".")
        out[src] = (comp, rest.rsplit(".lora_", 1)[0])
    return out


def _linear_shapes(transformer, connectors, modules):
    """Shapes of the diffusers Linear each original module name maps to (via the reference mapping)."""
    keys = [f"{m}.lora_A.weight" for m in modules]
    ref = _reference_modules(keys)
    mods = {
        "transformer": dict(transformer.named_modules()),
        "connectors": dict(connectors.named_modules()),
    }
    shapes = {}
    for m, k in zip(modules, keys):
        comp, name = ref[k]
        layer = mods[comp].get(name)
        assert isinstance(
            layer, torch.nn.Linear
        ), f"{m} -> {comp}.{name} is not a Linear of the LTX-2 model"
        shapes[m] = (layer.out_features, layer.in_features)
    return shapes, ref


@pytest.fixture(autouse = True)
def _keys_on(monkeypatch):
    monkeypatch.delenv(KEYS_ENV, raising = False)


PUBLISHED = sorted(_published())


@pytest.mark.parametrize("source", PUBLISHED)
def test_published_layout_bakes_like_the_reference_mapping(tmp_path, source):
    """Every module of a published LoRA lands on the diffusers Linear the reference mapping names, with W + B @ A."""
    entry = _published()[source]
    family = _FAMILY[entry["version"]]
    transformer, connectors = _models(entry["version"])
    modules = entry["modules"]
    shapes, ref = _linear_shapes(transformer, connectors, modules)
    path = tmp_path / "published.safetensors"
    st = _write_lora(path, modules, shapes, metadata = entry["metadata"] or None)
    before = {
        "transformer": {k: v.clone() for k, v in transformer.state_dict().items()},
        "connectors": {k: v.clone() for k, v in connectors.state_dict().items()},
    }

    merged = video_lora.bake_into_module_(
        transformer, [(str(path), 1.0)], family = family, connectors = connectors
    )

    assert merged == len(modules)
    expected = {comp: dict(state) for comp, state in before.items()}
    for m in modules:
        comp, name = ref[f"{m}.lora_A.weight"]
        a, b = st[f"{m}.lora_A.weight"], st[f"{m}.lora_B.weight"]
        expected[comp][f"{name}.weight"] = expected[comp][f"{name}.weight"] + b @ a
    for comp, module in (("transformer", transformer), ("connectors", connectors)):
        for k, v in module.state_dict().items():
            torch.testing.assert_close(
                v, expected[comp][k], rtol = 1e-5, atol = 1e-6, msg = f"{comp}.{k}"
            )
    touched = {ref[f"{m}.lora_A.weight"][0] for m in modules}
    assert bool(getattr(connectors, video_lora.LORAS_BAKED_ATTR, False)) == (
        "connectors" in touched
    )


def test_published_lora_scales_like_diffusers_and_ltx_core(tmp_path):
    """Lightricks files carry top-level lora_alpha == lora_rank and no adapter config: neither diffusers nor ltx-core
    reads them, so the bake scales by the request weight alone."""
    entry = _published()["Lightricks/LTX-2.3:ltx-2.3-22b-distilled-lora-384.safetensors"]
    assert entry["metadata"] == {"lora_alpha": "384", "lora_rank": "384"}
    transformer, connectors = _models("2.3")
    shapes, _ref = _linear_shapes(transformer, connectors, entry["modules"])
    path = tmp_path / "lora.safetensors"
    _write_lora(path, entry["modules"], shapes, metadata = {"lora_alpha": "7", "lora_rank": "2"})
    deltas = video_lora.read_deltas([(str(path), 0.5)], family = "ltx-2")
    assert {s for terms in deltas.values() for (_a, _b, s) in terms} == {0.5}


def test_ltx2_names_bake_into_a_real_ltx2_pipeline_like_diffusers_peft(tmp_path):
    """Numerical parity with diffusers' own loader on an LTX-2.0 layout (DiT + text_embedding_projection, the keys its
    converter handles): PEFT fuse of the same file gives the same merged weights."""
    peft = pytest.importorskip("peft")  # noqa: F841
    entry = _published()["Lightricks/LTX-2:ltx-2-19b-distilled-lora-384.safetensors"]
    transformer, connectors = _models("2.0")
    shapes, _ref = _linear_shapes(transformer, connectors, entry["modules"])
    path = tmp_path / "ltx2.safetensors"
    _write_lora(path, entry["modules"], shapes)
    ours_t, ours_c = _models("2.0")
    video_lora.bake_into_module_(ours_t, [(str(path), 1.0)], family = "ltx-2", connectors = ours_c)

    class _Pipe(LTX2LoraLoaderMixin):
        hf_device_map = None

        @property
        def components(self):
            return {"transformer": self.transformer, "connectors": self.connectors}

    pipe = _Pipe()
    pipe.transformer, pipe.connectors = transformer, connectors
    pipe.load_lora_weights(str(path), adapter_name = "ref")
    pipe.fuse_lora(components = ["transformer", "connectors"])
    pipe.unload_lora_weights()
    for ours, ref in ((ours_t, transformer), (ours_c, connectors)):
        theirs = ref.state_dict()
        for k, v in ours.state_dict().items():
            torch.testing.assert_close(v, theirs[k], rtol = 1e-5, atol = 1e-6, msg = k)


def test_connector_deltas_are_refused_without_the_connectors(tmp_path):
    """A caller that hands over only the denoiser gets a refusal, never a silently dropped connector delta."""
    entry = _published()[
        "Lightricks/LTX-2.5-Diffusers:ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
    ]
    transformer, connectors = _models("2.5")
    shapes, _ref = _linear_shapes(transformer, connectors, entry["modules"])
    path = tmp_path / "ltx25.safetensors"
    _write_lora(path, entry["modules"], shapes)
    before = {k: v.clone() for k, v in transformer.state_dict().items()}
    with pytest.raises(ValueError, match = "also adapts the LTX-2 text connectors"):
        video_lora.bake_into_module_(transformer, [(str(path), 1.0)], family = "ltx-2.5")
    for k, v in transformer.state_dict().items():
        assert torch.equal(v, before[k]), k


@pytest.mark.parametrize("broken", ["transformer", "connectors"])
def test_a_bad_delta_in_either_component_changes_no_weight(tmp_path, broken):
    """Both components are checked before either is written: one mis-shaped delta leaves both untouched."""
    entry = _published()[
        "Lightricks/LTX-2.5-Diffusers:ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
    ]
    transformer, connectors = _models("2.5")
    modules = entry["modules"]
    shapes, ref = _linear_shapes(transformer, connectors, modules)
    victim = next(m for m in modules if ref[f"{m}.lora_A.weight"][0] == broken)
    shapes[victim] = (shapes[victim][0] + 1, shapes[victim][1])
    path = tmp_path / "bad.safetensors"
    _write_lora(path, modules, shapes)
    before = [{k: v.clone() for k, v in m.state_dict().items()} for m in (transformer, connectors)]
    with pytest.raises(ValueError, match = "LoRA for"):
        video_lora.bake_into_module_(
            transformer, [(str(path), 1.0)], family = "ltx-2.5", connectors = connectors
        )
    for module, state in zip((transformer, connectors), before):
        for k, v in module.state_dict().items():
            assert torch.equal(v, state[k]), k
        assert not getattr(module, video_lora.LORAS_BAKED_ATTR, False)


def test_studio_trained_ltx2_lora_bakes_byte_identically_with_the_kill_switch(
    tmp_path, monkeypatch
):
    """Studio's trainer saves diffusers names with a <stem>.json alpha sidecar: the same deltas and the same bf16
    weights with the LTX-2 key mapping on or off."""
    transformer, _connectors = _models("2.5", torch.bfloat16)
    names = [
        "transformer_blocks.0.attn1.to_q",
        "transformer_blocks.0.attn1.to_out.0",
        "transformer_blocks.0.audio_attn2.to_k",
        "transformer_blocks.0.ff.net.0.proj",
        "proj_in",
        "time_embed.linear",
    ]
    layers = dict(transformer.named_modules())
    shapes = {n: (layers[n].out_features, layers[n].in_features) for n in names}
    path = tmp_path / "studio_ltx25.safetensors"
    g = torch.Generator().manual_seed(3)
    st = {}
    for n in names:
        st[f"transformer.{n}.lora_A.weight"] = torch.randn(RANK, shapes[n][1], generator = g)
        st[f"transformer.{n}.lora_B.weight"] = torch.randn(shapes[n][0], RANK, generator = g)
    save_file(st, str(path))
    path.with_suffix(".json").write_text(
        json.dumps({"lora_rank": RANK, "lora_alpha": 5}), encoding = "utf-8"
    )

    runs = {}
    for env in ("1", "0"):
        monkeypatch.setenv(KEYS_ENV, env)
        deltas = video_lora.read_deltas([(str(path), 0.7)], family = "ltx-2.5")
        module, connectors = _models("2.5", torch.bfloat16)
        video_lora.bake_into_module_(
            module, [(str(path), 0.7)], family = "ltx-2.5", connectors = connectors
        )
        runs[env] = (deltas, module.state_dict(), connectors)
    (d_on, w_on, c_on), (d_off, w_off, _c) = runs["1"], runs["0"]
    assert sorted(d_on) == sorted(d_off) == sorted(names)
    for m in names:
        ((a1, b1, s1),), ((a0, b0, s0),) = d_on[m], d_off[m]
        assert s1 == s0 == pytest.approx(0.7 * 5 / RANK)
        assert torch.equal(a1, a0) and torch.equal(b1, b0)
    for k, v in w_on.items():
        assert torch.equal(v, w_off[k]), k
    assert not getattr(c_on, video_lora.LORAS_BAKED_ATTR, False)


def test_kill_switch_restores_the_denoiser_only_names(tmp_path, monkeypatch):
    """UNSLOTH_VIDEO_LTX2_LORA_KEYS=0: an official layout is refused before any weight changes, as before."""
    entry = _published()["Lightricks/LTX-2.3:ltx-2.3-22b-distilled-lora-384.safetensors"]
    transformer, connectors = _models("2.3")
    shapes, _ref = _linear_shapes(transformer, connectors, entry["modules"])
    path = tmp_path / "ltx23.safetensors"
    _write_lora(path, entry["modules"], shapes)
    monkeypatch.setenv(KEYS_ENV, "0")
    assert not video_lora.ltx2_lora_keys_enabled("ltx-2")
    before = {k: v.clone() for k, v in transformer.state_dict().items()}
    with pytest.raises(ValueError, match = r"does not have \(adaln_single"):
        video_lora.bake_into_module_(transformer, [(str(path), 1.0)], family = "ltx-2")
    for k, v in transformer.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_other_families_and_foreign_names_are_unchanged():
    assert not video_lora.ltx2_lora_keys_enabled("wan2.2-ti2v-5b")
    assert not video_lora.ltx2_lora_keys_enabled(None)
    # diffusers names pass through; a Wan module stays foreign and is refused by the bake's layer check
    for name in (
        "transformer_blocks.3.attn1.to_q",
        "time_embed.linear",
        "blocks.0.self_attn.q",
        "proj_in",
    ):
        assert video_lora.ltx2_module_name(name) == name
    assert video_lora.ltx2_module_name("adaln_single.linear") == "time_embed.linear"
    assert video_lora.ltx2_module_name("audio_adaln_single.emb.timestep_embedder.linear_1") == (
        "audio_time_embed.emb.timestep_embedder.linear_1"
    )
    assert video_lora.ltx2_module_name("text_embedding_projection.video_aggregate_embed") == (
        "connectors.video_text_proj_in"
    )
    assert (
        video_lora.ltx2_module_name("audio_embeddings_connector.transformer_1d_blocks.7.ff.net.2")
        == "connectors.audio_connector.transformer_blocks.7.ff.net.2"
    )


def test_foreign_lora_on_ltx2_is_still_refused(tmp_path):
    transformer, connectors = _models("2.3")
    path = tmp_path / "wan.safetensors"
    save_file(
        {
            "diffusion_model.blocks.0.self_attn.q.lora_A.weight": torch.zeros(RANK, 16),
            "diffusion_model.blocks.0.self_attn.q.lora_B.weight": torch.zeros(16, RANK),
        },
        str(path),
    )
    with pytest.raises(ValueError, match = "trained for a different model"):
        video_lora.bake_into_module_(
            transformer, [(str(path), 1.0)], family = "ltx-2", connectors = connectors
        )


def test_backend_bakes_ltx25_connectors_and_skips_their_cast_cache(tmp_path):
    from core.inference import diffusion_cast_cache as CC
    from core.inference.video import VideoBackend
    from core.inference.video_families import detect_video_family

    entry = _published()[
        "Lightricks/LTX-2.5-Diffusers:ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
    ]
    transformer, connectors = _models("2.5", torch.bfloat16)
    shapes, _ref = _linear_shapes(transformer, connectors, entry["modules"])
    path = tmp_path / "ltx25.safetensors"
    _write_lora(path, entry["modules"], shapes)
    pipe = types.SimpleNamespace(transformer = transformer, connectors = connectors)
    fam = detect_video_family("", override = "ltx-2.5")
    merged = VideoBackend._bake_video_loras(
        pipe,
        (("distilled", str(path), 1.0),),
        [{"id": "distilled", "weight": 1.0}],
        fam = fam,
        target = types.SimpleNamespace(device = "cpu"),
    )
    assert merged == len(entry["modules"])
    assert getattr(connectors, video_lora.LORAS_BAKED_ATTR, False)
    assert video_lora.baked_lora_names(pipe) == ["distilled"]

    # A LoRA-merged component is never written as the base model's cast.
    names = CC._state_names(connectors)
    cand = CC.CastCandidate(
        component = "connectors",
        library = "diffusers",
        class_name = "LTX2TextConnectors",
        cls = LTX2TextConnectors,
        dtype = torch.bfloat16,
        source = str(tmp_path),
        shards = [],
        config_path = "",
        key = "k",
        parts = {},
        names = names,
    )
    seen = []
    logger = types.SimpleNamespace(info = lambda fmt, msg: seen.append(msg), warning = lambda *a: None)
    assert CC.save(cand, connectors, logger = logger) is None
    assert any("LoRA merged" in m for m in seen), seen


def test_read_deltas_keeps_16_bit_factors_as_stored(tmp_path):
    """No up-front fp32 copy of a multi-GB distilled LoRA: bf16 factors reach the bake as stored."""
    path = tmp_path / "bf16.safetensors"
    save_file(
        {
            "diffusion_model.patchify_proj.lora_A.weight": torch.randn(RANK, 4).bfloat16(),
            "diffusion_model.patchify_proj.lora_B.weight": torch.randn(8, RANK).bfloat16(),
        },
        str(path),
    )
    ((a, b, _scale),) = video_lora.read_deltas([(str(path), 1.0)], family = "ltx-2", as_stored = True)[
        "proj_in"
    ]
    assert a.dtype == b.dtype == torch.bfloat16


# The 26 module names (block indices folded to 0) of a published kohya-layout LTX-2.5 LoRA, from its header:
# CQdesign/LTX-2.5-CQ-Video-and-Image-Enhancer-LoRAs:ltx2.5-CQ-enhancer-lora-V2.safetensors (lora_down / lora_up,
# a scalar .alpha per module, rank 65, no metadata).
_KOHYA_LTX25_PUBLISHED = [
    f"lora_unet_transformer_blocks_0_{attn}_{proj}"
    for attn in (
        "attn1",
        "attn2",
        "audio_attn1",
        "audio_attn2",
        "audio_to_video_attn",
        "video_to_audio_attn",
    )
    for proj in ("to_q", "to_k", "to_v", "to_out_0")
] + ["lora_unet_transformer_blocks_0_ff_net_0_proj", "lora_unet_transformer_blocks_0_ff_net_2"]


def _write_kohya(path, flat_modules, shapes, alpha):
    """A kohya-layout file: ``<flat>.lora_down.weight`` / ``.lora_up.weight`` and a scalar ``.alpha``."""
    g = torch.Generator().manual_seed(1)
    st = {}
    for flat, (out_f, in_f) in zip(flat_modules, shapes):
        st[f"{flat}.lora_down.weight"] = torch.randn(RANK, in_f, generator = g) * 0.1
        st[f"{flat}.lora_up.weight"] = torch.randn(out_f, RANK, generator = g) * 0.1
        st[f"{flat}.alpha"] = torch.tensor(float(alpha))
    save_file(st, str(path))
    return st


@pytest.mark.parametrize("source", PUBLISHED)
def test_kohya_spelling_of_published_layouts_bakes_like_the_reference_mapping(tmp_path, source):
    """Every published module, spelled the kohya way (``lora_unet_`` + dots as underscores), lands on the same diffusers
    Linear as its dotted name, scaled by alpha / rank."""
    entry = _published()[source]
    family = _FAMILY[entry["version"]]
    transformer, connectors = _models(entry["version"])
    modules = entry["modules"]
    shapes, ref = _linear_shapes(transformer, connectors, modules)
    # kohya spells the module path without the checkpoint's ``diffusion_model.`` prefix
    flat = ["lora_unet_" + m.removeprefix("diffusion_model.").replace(".", "_") for m in modules]
    path = tmp_path / "kohya.safetensors"
    st = _write_kohya(path, flat, [shapes[m] for m in modules], alpha = 1.0)
    before = {
        "transformer": {k: v.clone() for k, v in transformer.state_dict().items()},
        "connectors": {k: v.clone() for k, v in connectors.state_dict().items()},
    }

    merged = video_lora.bake_into_module_(
        transformer, [(str(path), 1.0)], family = family, connectors = connectors
    )

    assert merged == len(modules)
    expected = {comp: dict(state) for comp, state in before.items()}
    for m, f in zip(modules, flat):
        comp, name = ref[f"{m}.lora_A.weight"]
        a, b = st[f"{f}.lora_down.weight"], st[f"{f}.lora_up.weight"]
        expected[comp][f"{name}.weight"] = expected[comp][f"{name}.weight"] + (1.0 / RANK) * (b @ a)
    for comp, module in (("transformer", transformer), ("connectors", connectors)):
        for k, v in module.state_dict().items():
            torch.testing.assert_close(
                v, expected[comp][k], rtol = 1e-5, atol = 1e-6, msg = f"{comp}.{k}"
            )


def test_published_kohya_ltx25_lora_bakes_into_the_denoiser(tmp_path):
    """The real kohya LTX-2.5 layout (the CQ enhancer's 26 block modules) bakes onto the diffusers block Linears."""
    transformer, connectors = _models("2.5")
    layers = dict(transformer.named_modules())
    dotted = [video_lora.ltx2_kohya_module(f) for f in _KOHYA_LTX25_PUBLISHED]
    assert None not in dotted
    shapes = [(layers[d].out_features, layers[d].in_features) for d in dotted]
    path = tmp_path / "cq.safetensors"
    st = _write_kohya(path, _KOHYA_LTX25_PUBLISHED, shapes, alpha = RANK)
    before = {k: v.clone() for k, v in transformer.state_dict().items()}

    merged = video_lora.bake_into_module_(
        transformer, [(str(path), 0.8)], family = "ltx-2.5", connectors = connectors
    )

    assert merged == len(_KOHYA_LTX25_PUBLISHED)
    after = transformer.state_dict()
    for f, d in zip(_KOHYA_LTX25_PUBLISHED, dotted):
        want = before[f"{d}.weight"] + 0.8 * (
            st[f"{f}.lora_up.weight"] @ st[f"{f}.lora_down.weight"]
        )
        torch.testing.assert_close(after[f"{d}.weight"], want, rtol = 1e-5, atol = 1e-6, msg = d)
    assert not getattr(connectors, video_lora.LORAS_BAKED_ATTR, False)


def test_kohya_names_spell_back_whole_or_not_at_all():
    assert video_lora.ltx2_kohya_module(
        "lora_unet_transformer_blocks_12_audio_to_video_attn_to_out_0"
    ) == ("transformer_blocks.12.audio_to_video_attn.to_out.0")
    assert video_lora.ltx2_kohya_module(
        "lora_unet_adaln_single_emb_timestep_embedder_linear_2"
    ) == ("adaln_single.emb.timestep_embedder.linear_2")
    assert video_lora.ltx2_module_name("lora_unet_av_ca_a2v_gate_adaln_single_linear") == (
        "av_cross_attn_video_a2v_gate.linear"
    )
    assert video_lora.ltx2_module_name(
        "lora_unet_video_embeddings_connector_transformer_1d_blocks_3_attn1_to_gate_logits"
    ) == ("connectors.video_connector.transformer_blocks.3.attn1.to_gate_logits")
    # Unknown or partial spellings stay as they are (the bake then refuses them as layers the model lacks).
    for name in (
        "lora_unet_blocks_0_self_attn_q",
        "lora_unet_transformer_blocks_0_attn1",
        "transformer_blocks.0.x",
    ):
        assert video_lora.ltx2_kohya_module(name) is None


def test_kill_switch_keeps_refusing_kohya_ltx2_names(tmp_path, monkeypatch):
    transformer, connectors = _models("2.5")
    layers = dict(transformer.named_modules())
    shapes = [
        (layers[d].out_features, layers[d].in_features)
        for d in map(video_lora.ltx2_kohya_module, _KOHYA_LTX25_PUBLISHED)
    ]
    path = tmp_path / "cq.safetensors"
    _write_kohya(path, _KOHYA_LTX25_PUBLISHED, shapes, alpha = RANK)
    monkeypatch.setenv(KEYS_ENV, "0")
    before = {k: v.clone() for k, v in transformer.state_dict().items()}
    with pytest.raises(ValueError, match = r"does not have \(lora_unet_transformer_blocks_"):
        video_lora.bake_into_module_(transformer, [(str(path), 1.0)], family = "ltx-2.5")
    for k, v in transformer.state_dict().items():
        assert torch.equal(v, before[k]), k
