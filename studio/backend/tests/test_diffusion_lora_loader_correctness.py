# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import signal
import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("safetensors")
diffusers = pytest.importorskip("diffusers")

from safetensors.torch import save_file  # noqa: E402

from core.inference import diffusion_lora_files as lf  # noqa: E402
from core.inference.diffusion_torchao_patches import install_peft_torchao_dispatch_guard  # noqa: E402

install_peft_torchao_dispatch_guard()  # PEFT asks the newest torchao for classes it no longer has

RANK = 4
FLUX3 = "flux.3-klein"


def _pipe(mixin_name, model):
    mixin = getattr(diffusers.loaders, mixin_name, None)
    if mixin is None:
        pytest.skip(f"this diffusers has no {mixin_name}")

    class Pipe(mixin):
        hf_device_map = None
        text_encoder = None

        @property
        def components(self):
            return {"transformer": self.transformer}

    pipe = Pipe()
    pipe.transformer = model
    return pipe


def _model(name, **kwargs):
    cls = getattr(diffusers, name, None)
    if cls is None:
        pytest.skip(f"this diffusers has no {name}")
    torch.manual_seed(0)
    return cls(**kwargs)


def zimage():
    return _pipe(
        "ZImageLoraLoaderMixin",
        _model(
            "ZImageTransformer2DModel",
            dim = 32,
            n_layers = 1,
            n_refiner_layers = 1,
            n_heads = 2,
            n_kv_heads = 2,
            cap_feat_dim = 16,
            in_channels = 4,
            axes_dims = [4, 6, 6],
            axes_lens = [16, 16, 16],
        ),
    )


def qwen():
    return _pipe(
        "QwenImageLoraLoaderMixin",
        _model(
            "QwenImageTransformer2DModel",
            num_layers = 1,
            attention_head_dim = 8,
            num_attention_heads = 2,
            joint_attention_dim = 16,
            in_channels = 4,
            out_channels = 4,
            axes_dims_rope = (2, 2, 4),
        ),
    )


def qwen21():
    return _pipe(
        "QwenImageLoraLoaderMixin",
        _model(
            "QwenImage21Transformer2DModel",
            num_layers = 1,
            attention_head_dim = 8,
            num_attention_heads = 2,
            context_in_dim = 16,
            in_channels = 4,
            out_channels = 4,
            axes_dims_rope = (2, 2, 4),
        ),
    )


def flux3():
    return _pipe(
        "Flux3LoraLoaderMixin",
        _model(
            "Flux3Transformer2DModel",
            in_channels = 4,
            cond_in_channels = 4,
            num_layers = 1,
            num_single_layers = 1,
            attention_head_dim = 8,
            num_attention_heads = 2,
            joint_attention_dim = 16,
            timestep_channels = 16,
            axes_dims_rope = (2, 2, 2, 2),
        ),
    )


def flux1():
    return _pipe(
        "FluxLoraLoaderMixin",
        _model(
            "FluxTransformer2DModel",
            patch_size = 1,
            in_channels = 4,
            num_layers = 1,
            num_single_layers = 1,
            attention_head_dim = 8,
            num_attention_heads = 2,
            joint_attention_dim = 16,
            pooled_projection_dim = 8,
            axes_dims_rope = (2, 2, 4),
        ),
    )


def _pair(in_f, out_f, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(RANK, in_f, generator = g), torch.randn(out_f, RANK, generator = g)


def _save(
    tmp_path,
    state,
    name = "lora.safetensors",
):
    path = tmp_path / name
    save_file({k: v.contiguous() for k, v in state.items()}, str(path))
    return str(path)


def _adapters(pipe, name = "x"):
    """{module: (lora_A, lora_B, scaling)} for every PEFT-wrapped layer under name."""
    out = {}
    for module_name, module in pipe.transformer.named_modules():
        lora_a = getattr(module, "lora_A", None)
        if isinstance(lora_a, torch.nn.ModuleDict) and name in lora_a:
            out[module_name] = (
                lora_a[name].weight.detach().clone(),
                module.lora_B[name].weight.detach().clone(),
                module.scaling[name],
            )
    return out


def _assert_same(got, want):
    assert sorted(got) == sorted(want)
    for module in want:
        a0, b0, s0 = want[module]
        a1, b1, s1 = got[module]
        assert torch.equal(a1, a0), module
        assert torch.equal(b1, b0), module
        assert s1 == s0, module


class _Deadline:
    def __init__(self, seconds):
        self.seconds = seconds

    def __enter__(self):
        def _expired(*_args):
            raise TimeoutError(f"the load did not return within {self.seconds} s")

        self.previous = signal.signal(signal.SIGALRM, _expired)
        signal.alarm(self.seconds)
        return self

    def __exit__(self, *exc):
        signal.alarm(0)
        signal.signal(signal.SIGALRM, self.previous)
        return False


_FOREIGN = {
    "z-image": (zimage, 32),
    "qwen-image": (qwen, 16),
    "qwen-image-2.1": (qwen21, 16),
    FLUX3: (flux3, 16),
}


@pytest.mark.parametrize("family", sorted(_FOREIGN))
def test_a_file_naming_no_layer_raises(tmp_path, family):
    factory, width = _FOREIGN[family]
    a, b = _pair(width, width, 1)
    path = _save(tmp_path, {"unet.down.0.lora_A.weight": a, "unet.down.0.lora_B.weight": b})
    pipe = factory()
    with pytest.raises(ValueError, match = "none of its LoRA keys"):
        lf.load_adapter(pipe, path, "x", family)
    assert _adapters(pipe) == {}


def _diffusers_file(family):
    if family == "z-image":
        return zimage, {
            "transformer.layers.0.attention.to_q": (32, 32),
            "transformer.layers.0.feed_forward.w1": (32, None),
        }
    if family == "qwen-image":
        return qwen, {
            "transformer.transformer_blocks.0.attn.to_q": (16, 16),
            "transformer.transformer_blocks.0.img_mlp.net.0.proj": (16, None),
        }
    if family == "qwen-image-2.1":
        return qwen21, {
            "transformer.transformer_blocks.0.attn.to_q": (16, 16),
            "transformer.transformer_blocks.0.img_mlp.gate_layer": (16, 48),
        }
    return flux3, {
        "transformer.single_transformer_blocks.0.attn.to_q": (16, 16),
        "transformer.norm_out.linear": (16, 32),
    }


@pytest.mark.parametrize("family", sorted(_FOREIGN))
def test_a_diffusers_file_loads_as_diffusers_loads_it(tmp_path, family):
    factory, modules = _diffusers_file(family)
    probe = factory().transformer
    state = {}
    for i, (stem, (in_f, out_f)) in enumerate(modules.items()):
        out_f = out_f or int(probe.get_submodule(stem[len("transformer.") :]).weight.shape[0])
        a, b = _pair(in_f, out_f, 10 + i)
        state[f"{stem}.lora_A.weight"], state[f"{stem}.lora_B.weight"] = a, b
    path = _save(tmp_path, state)
    want = factory()
    want.load_lora_weights(path, adapter_name = "x")
    got = factory()
    lf.load_adapter(got, path, "x", family)
    _assert_same(_adapters(got), _adapters(want))
    assert len(_adapters(got)) == len(modules)


@pytest.mark.parametrize("scale", [1.0, 0.5])
@pytest.mark.parametrize("spelling", ["dotted_lora_down", "mixed"])
@pytest.mark.parametrize("family", ["qwen-image", "qwen-image-2.1", "z-image", FLUX3])
def test_other_spellings_of_diffusers_layer_names_load_every_layer(
    tmp_path, family, spelling, scale
):
    factory, modules = _diffusers_file(family)
    probe = factory().transformer
    state, want = {}, {}
    for i, (stem, (in_f, out_f)) in enumerate(sorted(modules.items())):
        module = stem[len("transformer.") :]
        out_f = out_f or int(probe.get_submodule(module).weight.shape[0])
        a, b = _pair(in_f, out_f, 10 + i)
        down, up = ("lora_A", "lora_B") if i == 0 else ("lora.down", "lora.up")
        if spelling == "dotted_lora_down":
            down, up = "lora_down", "lora_up"
        state[f"{stem}.{down}.weight"], state[f"{stem}.{up}.weight"] = a, b
        if spelling == "dotted_lora_down" or scale != 1.0:
            state[f"{stem}.alpha"] = torch.tensor(scale * RANK)
        want[module] = scale * (b @ a)
    pipe = factory()
    lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
    got = {name: s * (b @ a) for name, (a, b, s) in _adapters(pipe).items()}
    assert sorted(got) == sorted(want)
    for name in want:
        torch.testing.assert_close(got[name], want[name], rtol = 1e-4, atol = 1e-5)


@pytest.mark.parametrize("missing", ["up", "down"])
@pytest.mark.parametrize("spelling", ["lora_A", "lora.down", "mixed"])
@pytest.mark.parametrize("family", sorted(_FOREIGN))
def test_a_layer_with_one_of_its_two_matrices_is_left_out(tmp_path, family, spelling, missing):
    factory, modules = _diffusers_file(family)
    probe = factory().transformer
    state = {}
    whole, half = sorted(modules)
    for i, stem in enumerate((whole, half)):
        in_f, out_f = modules[stem]
        out_f = out_f or int(probe.get_submodule(stem[len("transformer.") :]).weight.shape[0])
        a, b = _pair(in_f, out_f, 10 + i)
        dotted = spelling == "lora.down" or (spelling == "mixed" and i == 1)
        down, up = ("lora.down", "lora.up") if dotted else ("lora_A", "lora_B")
        if stem == whole or missing == "up":
            state[f"{stem}.{down}.weight"] = a
        if stem == whole or missing == "down":
            state[f"{stem}.{up}.weight"] = b
    pipe = factory()
    lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
    assert list(_adapters(pipe)) == [whole[len("transformer.") :]]
    assert not [n for n, p in pipe.transformer.named_parameters() if p.is_meta]


def test_a_file_without_a_whole_layer_is_refused(tmp_path):
    factory, modules = _diffusers_file("qwen-image")
    state = {f"{stem}.lora_A.weight": _pair(16, 1, i)[0] for i, stem in enumerate(modules)}
    pipe = factory()
    with pytest.raises(lf.LoraFileError, match = "lacks one of its two matrices"):
        lf.load_adapter(pipe, _save(tmp_path, state), "x", "qwen-image")
    assert _adapters(pipe) == {}


def test_leaving_a_layer_out_keeps_the_strength_in_the_metadata(tmp_path):
    factory, modules = _diffusers_file("qwen-image")
    whole, half = sorted(modules)
    a, b = _pair(*modules[whole], 10)
    state = {f"{whole}.lora_A.weight": a, f"{whole}.lora_B.weight": b}
    state[f"{half}.lora_A.weight"] = _pair(16, 1, 11)[0]
    config = {
        "transformer.r": RANK,
        "transformer.lora_alpha": RANK // 2,
        "transformer.target_modules": [k[len("transformer.") :] for k in (whole, half)],
    }
    path = str(tmp_path / "lora.safetensors")
    save_file(state, path, metadata = {"lora_adapter_metadata": json.dumps(config)})
    pipe = factory()
    lf.load_adapter(pipe, path, "x", "qwen-image")
    ((name, (_a, _b, scale)),) = _adapters(pipe).items()
    assert name == whole[len("transformer.") :]
    assert scale == pytest.approx((RANK // 2) / RANK)


def _sdxl():
    pipe = _pipe(
        "StableDiffusionXLLoraLoaderMixin",
        _model(
            "UNet2DConditionModel",
            sample_size = 8,
            in_channels = 4,
            out_channels = 4,
            layers_per_block = 1,
            block_out_channels = (32,),
            down_block_types = ("DownBlock2D",),
            up_block_types = ("UpBlock2D",),
            cross_attention_dim = 16,
            attention_head_dim = 8,
            use_linear_projection = True,
        ),
    )
    pipe.unet, pipe.text_encoder_2 = pipe.transformer, None
    return pipe


_SDXL_BLOCK = "mid_block.attentions.0.transformer_blocks.0"


@pytest.mark.parametrize(
    "peft_named, by_path",
    [("mid_block.attentions.0.proj_in", False), (f"{_SDXL_BLOCK}.ff.net.0.proj", True)],
)
def test_an_sdxl_file_diffusers_saves_in_two_spellings_keeps_its_strength(
    tmp_path, monkeypatch, peft_named, by_path
):
    pipe = _sdxl()
    state, want = {}, {}
    names = {
        peft_named: ("lora_A", "lora_B"),
        f"{_SDXL_BLOCK}.attn1.to_q": ("lora.down", "lora.up"),
    }
    for i, (module, (down, up)) in enumerate(names.items()):
        out_f, in_f = pipe.unet.get_submodule(module).weight.shape
        a, b = _pair(in_f, out_f, 40 + i)
        state[f"unet.{module}.{down}.weight"], state[f"unet.{module}.{up}.weight"] = a, b
        want[module] = 0.5 * (b @ a)
    config = {"unet.r": RANK, "unet.lora_alpha": RANK // 2, "unet.target_modules": list(names)}
    path = str(tmp_path / "sdxl.safetensors")
    save_file(state, path, metadata = {"lora_adapter_metadata": json.dumps(config)})
    seen = []
    real = lf._load_lora_weights
    monkeypatch.setattr(lf, "_load_lora_weights", lambda p, s, n: (seen.append(s), real(p, s, n)))
    lf.load_adapter(pipe, path, "x", "sdxl")
    assert (seen == [path]) is by_path
    got = {name: s * (b @ a) for name, (a, b, s) in _adapters(pipe).items()}
    assert sorted(got) == sorted(want)
    for name in want:
        torch.testing.assert_close(got[name], want[name], rtol = 1e-4, atol = 1e-5)


@pytest.mark.parametrize(
    "family,factory,component,stem",
    [
        ("sdxl", _sdxl, "unet", f"{_SDXL_BLOCK}.attn1.to_q"),
        ("z-image", zimage, "transformer", "layers.0.attention.to_q"),
    ],
)
def test_training_dropout_stays_off_during_inference(tmp_path, family, factory, component, stem):
    pipe = factory()
    model = getattr(pipe, component).eval()
    out_f, in_f = model.get_submodule(stem).weight.shape
    a, b = _pair(in_f, out_f, 7)
    config = {"r": RANK, "lora_alpha": RANK // 2, "target_modules": [stem], "lora_dropout": 0.1}
    saved = {f"{component}.{key}": value for key, value in config.items()}
    down, up = ("lora.down", "lora.up") if component == "unet" else ("lora_A", "lora_B")
    path = str(tmp_path / "trained.safetensors")
    save_file(
        {f"{component}.{stem}.{down}.weight": a, f"{component}.{stem}.{up}.weight": b},
        path,
        metadata = {"lora_adapter_metadata": json.dumps(saved)},
    )
    lf.load_adapter(pipe, path, "style", family)
    lf.set_adapter_weights(pipe, ["style"], [1.0])
    layer = model.get_submodule(stem)
    with torch.inference_mode():
        x = torch.ones(8, in_f)
        want = layer.get_base_layer()(x) + 0.5 * ((x @ a.T) @ b.T)
        before = torch.get_rng_state()
        first = layer(x)
        assert torch.equal(first, layer(x))
        assert torch.equal(before, torch.get_rng_state())
        torch.testing.assert_close(first, want)
    assert type(layer.lora_dropout["style"]) is torch.nn.Identity


def _tiny_clip():
    transformers = pytest.importorskip("transformers")
    config = transformers.CLIPTextConfig(
        vocab_size = 32,
        hidden_size = 16,
        intermediate_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        max_position_embeddings = 8,
    )
    return transformers.CLIPTextModel(config)


@pytest.mark.parametrize("spelling", ["lora_linear_layer", "peft"])
def test_a_respelled_sdxl_file_keeps_each_text_encoders_strength(tmp_path, spelling):
    pipe = _sdxl()
    pipe.text_encoder, pipe.text_encoder_2 = _tiny_clip(), _tiny_clip()
    names = {
        "unet.mid_block.attentions.0.proj_in": ("lora_A", "lora_B"),
        f"unet.{_SDXL_BLOCK}.attn1.to_q": ("lora.down", "lora.up"),
    }
    state, meta = {}, {}
    for i, (stem, (down, up)) in enumerate(names.items()):
        out_f, in_f = pipe.unet.get_submodule(stem[len("unet.") :]).weight.shape
        state[f"{stem}.{down}.weight"], state[f"{stem}.{up}.weight"] = _pair(in_f, out_f, 60 + i)
    down, up = ("lora_A", "lora_B")
    if spelling == "lora_linear_layer":
        down, up = "lora_linear_layer.down", "lora_linear_layer.up"
    want = {}
    for i, (root, alpha) in enumerate((("text_encoder", 1), ("text_encoder_2", 8))):
        name = next(n for n, _ in getattr(pipe, root).named_modules() if n.endswith("q_proj"))
        a, b = _pair(16, 16, 70 + i)
        state[f"{root}.{name}.{down}.weight"], state[f"{root}.{name}.{up}.weight"] = a, b
        meta |= {f"{root}.r": RANK, f"{root}.lora_alpha": alpha}
        meta[f"{root}.target_modules"] = ["q_proj"]
        want[root] = (name, alpha / RANK * (b @ a))
    path = str(tmp_path / "sdxl.safetensors")
    save_file(state, path, metadata = {"lora_adapter_metadata": json.dumps(meta)})
    lf.load_adapter(pipe, path, "x", "sdxl")
    assert len(_adapters(pipe)) == 2
    for root, (name, delta) in want.items():
        layer = getattr(pipe, root).get_submodule(name)
        got = layer.scaling["x"] * (layer.lora_B["x"].weight @ layer.lora_A["x"].weight)
        torch.testing.assert_close(got.detach(), delta, rtol = 1e-4, atol = 1e-5)


@pytest.mark.parametrize("family", ["z-image", "krea-2", "ideogram-4"])
def test_a_mixed_dora_file_keeps_its_magnitudes_and_strength(tmp_path, family):
    pipe = zimage()
    modules = ["layers.0.attention.to_q", "layers.0.feed_forward.w1"]
    state, want = {}, {}
    for i, module in enumerate(modules):
        out_f, in_f = pipe.transformer.get_submodule(module).weight.shape
        down, up = ("lora_A", "lora_B") if i == 0 else ("lora.down", "lora.up")
        a, b = _pair(in_f, out_f, 50 + i)
        stem = f"transformer.{module}"
        state[f"{stem}.{down}.weight"], state[f"{stem}.{up}.weight"] = a, b
        state[f"{stem}.alpha"] = torch.tensor(RANK / 2)
        state[f"{stem}.lora_magnitude_vector"] = torch.arange(1.0, out_f + 1)
        want[module] = 0.5 * (b @ a)
    lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
    got = _adapters(pipe)
    assert sorted(got) == modules
    for module, (a, b, s) in got.items():
        torch.testing.assert_close(s * (b @ a), want[module], rtol = 1e-4, atol = 1e-5)
        layer = pipe.transformer.get_submodule(module)
        magnitude = layer.lora_magnitude_vector["x"].weight
        assert torch.equal(magnitude, state[f"transformer.{module}.lora_magnitude_vector"])


@pytest.mark.parametrize(
    "keys, misread",
    [
        (["transformer.a.lora_down.weight"], True),
        (["transformer.a.lora_A.weight", "transformer.b.lora.down.weight"], True),
        (["transformer.b.lora.down.weight", "transformer.a.lora_A.weight"], False),
        (["b.lora.down.weight", "a.lora_A.weight", "a.alpha"], False),
        (["diffusion_model.a.lora_down.weight", "diffusion_model.a.alpha"], False),
        (["lora_unet_a.lora_down.weight", "lora_unet_a.alpha"], False),
        (["text_encoder.a.lora_A.weight", "unet.b.lora.down.weight"], False),
        (["transformer.a.lora_A.weight"], False),
    ],
)
def test_only_files_diffusers_misreads_are_respelled(keys, misread):
    assert lf._diffusers_misreads(keys) is misread


def flux2():
    return _pipe(
        "Flux2LoraLoaderMixin",
        _model(
            "Flux2Transformer2DModel",
            patch_size = 1,
            in_channels = 4,
            num_layers = 1,
            num_single_layers = 1,
            attention_head_dim = 16,
            num_attention_heads = 2,
            joint_attention_dim = 32,
            timestep_guidance_channels = 16,
            axes_dims_rope = (4, 4, 4, 4),
        ),
    )


def ideogram4():
    return _pipe(
        "Ideogram4LoraLoaderMixin",
        _model(
            "Ideogram4Transformer2DModel",
            in_channels = 16,
            num_layers = 1,
            attention_head_dim = 16,
            num_attention_heads = 2,
            intermediate_size = 32,
            adaln_dim = 16,
            llm_features_dim = 16,
            mrope_section = (4, 2, 2),
        ),
    )


def lumina2():
    return _pipe(
        "Lumina2LoraLoaderMixin",
        _model(
            "Lumina2Transformer2DModel",
            sample_size = 8,
            in_channels = 4,
            hidden_size = 32,
            num_layers = 1,
            num_refiner_layers = 1,
            num_attention_heads = 2,
            num_kv_heads = 2,
            multiple_of = 8,
            axes_dim_rope = (4, 4, 8),
            axes_lens = (16, 16, 16),
            cap_feat_dim = 16,
        ),
    )


def hidream():
    return _pipe(
        "HiDreamImageLoraLoaderMixin",
        _model(
            "HiDreamImageTransformer2DModel",
            patch_size = 2,
            in_channels = 4,
            out_channels = 4,
            num_layers = 1,
            num_single_layers = 1,
            attention_head_dim = 8,
            num_attention_heads = 2,
            caption_channels = [16, 16],
            text_emb_dim = 16,
            num_routed_experts = 2,
            num_activated_experts = 2,
            axes_dims_rope = (4, 2, 2),
            max_resolution = (32, 32),
            llama_layers = (0,),
        ),
    )


_OWN_NAMES = {
    "chroma": flux1,
    "flux.1": flux1,
    "flux.2-dev": flux2,
    "flux.2-klein": flux2,
    FLUX3: flux3,
    "hidream-i1": hidream,
    "ideogram-4": ideogram4,
    "lumina-2": lumina2,
    "qwen-image": qwen,
    "qwen-image-2.1": qwen21,
    "qwen-image-edit": qwen,
    "qwen-image-layered": qwen,
    "sdxl": _sdxl,
    "z-image": zimage,
}


def _own_names_file(pipe, spelling, alpha, family):
    root = "unet" if family == "sdxl" else "transformer"
    down, up = spelling
    state, want = {}, {}
    for i, (module, layer) in enumerate(pipe.transformer.named_modules()):
        if not isinstance(layer, torch.nn.Linear) or ".0." not in module:
            continue
        a, b = _pair(layer.in_features, layer.out_features, i)
        stem = f"{root}.{module}"
        state[f"{stem}.{down}.weight"], state[f"{stem}.{up}.weight"] = a, b
        state[f"{stem}.alpha"] = torch.tensor(alpha)
        want[module] = (alpha or RANK) / RANK * (b @ a)
    return state, want


def _assert_changes(pipe, want):
    got = {name: s * (b @ a) for name, (a, b, s) in _adapters(pipe).items()}
    assert sorted(got) == sorted(want)
    for name in want:
        torch.testing.assert_close(got[name], want[name], rtol = 1e-4, atol = 1e-5)


@pytest.mark.parametrize("alpha", [0.0, 2.0, 8.0])
@pytest.mark.parametrize("spelling", [("lora_A", "lora_B"), ("lora.down", "lora.up")])
@pytest.mark.parametrize("family", sorted(_OWN_NAMES))
def test_diffusers_names_with_alpha_reach_every_layer_at_their_strength(
    tmp_path, family, spelling, alpha
):
    pipe = _OWN_NAMES[family]()
    state, want = _own_names_file(pipe, spelling, alpha, family)
    assert len(want) > 3
    lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
    _assert_changes(pipe, want)


@pytest.mark.parametrize("family", ["flux.2-klein", "qwen-image", "z-image"])
def test_text_encoder_layers_with_alpha_do_not_stop_the_transformer(tmp_path, family):
    pipe = _OWN_NAMES[family]()
    state, want = _own_names_file(pipe, ("lora_A", "lora_B"), 2.0, family)
    stem = "text_encoder.layers.0.self_attn.q_proj"
    state[f"{stem}.lora_A.weight"], state[f"{stem}.lora_B.weight"] = _pair(16, 16, 90)
    state[f"{stem}.alpha"] = torch.tensor(2.0)
    lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
    _assert_changes(pipe, want)


@pytest.mark.parametrize("missing", [0, 1])
@pytest.mark.parametrize("spelling", [("lora_A", "lora_B"), ("lora.down", "lora.up")])
@pytest.mark.parametrize(
    "family", ["flux.2-klein", "qwen-image", "qwen-image-2.1", "sdxl", "z-image"]
)
def test_half_a_layer_with_alpha_does_not_stop_the_whole_ones(tmp_path, family, spelling, missing):
    pipe = _OWN_NAMES[family]()
    state, want = _own_names_file(pipe, spelling, 2.0, family)
    module = next(iter(want))
    del want[module]
    root = "unet" if family == "sdxl" else "transformer"
    del state[f"{root}.{module}.{spelling[missing]}.weight"]
    lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
    _assert_changes(pipe, want)


def test_an_sdxl_file_with_alpha_scales_each_text_encoder(tmp_path):
    pipe = _sdxl()
    pipe.text_encoder, pipe.text_encoder_2 = _tiny_clip(), _tiny_clip()
    state, want = _own_names_file(pipe, ("lora_A", "lora_B"), 2.0, "sdxl")
    encoders = {}
    for i, (root, alpha) in enumerate((("text_encoder", 1.0), ("text_encoder_2", 8.0))):
        name = next(n for n, _ in getattr(pipe, root).named_modules() if n.endswith("q_proj"))
        a, b = _pair(16, 16, 70 + i)
        state[f"{root}.{name}.lora_A.weight"], state[f"{root}.{name}.lora_B.weight"] = a, b
        state[f"{root}.{name}.alpha"] = torch.tensor(alpha)
        encoders[root] = (name, alpha / RANK * (b @ a))
    lf.load_adapter(pipe, _save(tmp_path, state), "x", "sdxl")
    _assert_changes(pipe, want)
    for root, (name, delta) in encoders.items():
        layer = getattr(pipe, root).get_submodule(name)
        got = layer.scaling["x"] * (layer.lora_B["x"].weight @ layer.lora_A["x"].weight)
        torch.testing.assert_close(got.detach(), delta, rtol = 1e-4, atol = 1e-5)


def test_a_picture_with_diffusers_names_and_alpha_is_the_picture_of_the_reference_names(
    tmp_path, monkeypatch
):
    if not hasattr(diffusers, "QwenImage21Pipeline"):
        pytest.skip("this diffusers has no Qwen-Image-2.1")
    from test_diffusion_cache_root_change_offline import _tiny_qwen21

    from core.inference import diffusion, diffusion_lora

    monkeypatch.setattr(diffusion_lora, "loras_dir", lambda: tmp_path)
    monkeypatch.setattr(diffusion_lora, "_scan_folder_roots", lambda: [])
    root = tmp_path / "Qwen-Image-2.1-Turbo"
    pipe = _tiny_qwen21()
    pipe.save_pretrained(str(root))
    stem = "transformer_blocks.0.attn.to_q"
    rows, cols = pipe.transformer.get_submodule(stem).weight.shape
    a, b = _pair(cols, rows, 7)
    for name, prefix in (("prefixed", "transformer"), ("reference", "diffusion_model")):
        _save(
            tmp_path,
            {
                f"{prefix}.{stem}.lora_A.weight": a,
                f"{prefix}.{stem}.lora_B.weight": b,
                f"{prefix}.{stem}.alpha": torch.tensor(2.0),
            },
            f"{name}.safetensors",
        )

    backend = diffusion.DiffusionBackend()
    monkeypatch.setattr(backend, "_pick_device_and_dtype", lambda *a, **k: ("cpu", torch.float32))

    def picture(loras):
        return backend.generate(
            prompt = "snow", width = 256, height = 256, steps = 2, guidance = 1.0, seeds = [70], loras = loras
        )["images"][0].tobytes()

    try:
        backend.load_pipeline(str(root), model_kind = "pipeline", local_files_only = True)
        plain = picture([])
        reference = picture([("reference", 1.0)])
        assert reference != plain
        assert picture([("prefixed", 1.0)]) == reference
        assert picture([]) == plain
    finally:
        backend.unload()


def _flux2_file(lead, spelling, alpha, native):
    down, up = spelling
    pipe = flux2()
    file, want = {}, {}

    def put(stem, modules, i):
        layers = [pipe.transformer.get_submodule(m) for m in modules]
        a, b = _pair(layers[0].in_features, sum(x.out_features for x in layers), 500 + i)
        file[f"{lead}{stem}.{down}.weight"], file[f"{lead}{stem}.{up}.weight"] = a, b
        if alpha is not None:
            file[f"{lead}{stem}.alpha"] = torch.tensor(alpha)
        for module, rows in zip(modules, b.split([x.out_features for x in layers])):
            want[module] = (alpha or RANK) / RANK * (rows @ a)

    block, single = "transformer_blocks.0", "single_transformer_blocks.0"
    names = {
        "double_blocks.0.img_attn.qkv": [f"{block}.attn.to_{c}" for c in "qkv"],
        "double_blocks.0.txt_attn.qkv": [f"{block}.attn.add_{c}_proj" for c in "qkv"],
        "double_blocks.0.img_mlp.2": [f"{block}.ff.linear_out"],
        "single_blocks.0.linear1": [f"{single}.attn.to_qkv_mlp_proj"],
        "single_blocks.0.linear2": [f"{single}.attn.to_out"],
        "double_stream_modulation_img.lin": ["double_stream_modulation_img.linear"],
        "img_in": ["x_embedder"],
        "final_layer.linear": ["proj_out"],
    }
    if not native:
        names = {module: [module] for modules in names.values() for module in modules}
    for i, (stem, modules) in enumerate(names.items()):
        put(stem, modules, i)
    return pipe, file, want


@pytest.mark.parametrize("alpha", [None, 0.0, 2.0, 8.0])
@pytest.mark.parametrize("spelling", [("lora_A", "lora_B"), ("lora_down", "lora_up")])
@pytest.mark.parametrize(
    "lead, native",
    [("diffusion_model.", True), ("base_model.model.", True), ("", True), ("", False)],
)
@pytest.mark.parametrize("family", ["flux.2-klein", "flux.2-dev"])
def test_every_flux2_spelling_reaches_every_layer(tmp_path, family, lead, native, spelling, alpha):
    pipe, file, want = _flux2_file(lead, spelling, alpha, native)
    lf.load_adapter(pipe, _save(tmp_path, file), "x", family)
    _assert_changes(pipe, want)


@pytest.mark.parametrize("lead", ["diffusion_model.", "base_model.model.", ""])
@pytest.mark.parametrize("spelling", [("lora_A", "lora_B"), ("lora_down", "lora_up")])
def test_a_native_flux2_file_gives_the_last_norm_its_halves_in_diffusers_order(
    tmp_path, lead, spelling
):
    pipe, file, want = _flux2_file(lead, spelling, None, True)
    layer = pipe.transformer.norm_out.linear
    a, b = _pair(layer.in_features, layer.out_features, 77)
    stem = f"{lead}final_layer.adaLN_modulation.1"
    file[f"{stem}.{spelling[0]}.weight"], file[f"{stem}.{spelling[1]}.weight"] = a, b
    shift, scale = (b @ a).chunk(2)
    want["norm_out.linear"] = torch.cat((scale, shift))
    lf.load_adapter(pipe, _save(tmp_path, file), "x", "flux.2-klein")
    _assert_changes(pipe, want)


def test_a_flux2_file_diffusers_reads_loads_by_path(tmp_path, monkeypatch):
    seen = []
    real = lf._load_lora_weights
    monkeypatch.setattr(lf, "_load_lora_weights", lambda p, s, n: (seen.append(s), real(p, s, n)))
    for lead, native in (("diffusion_model.", True), ("transformer.", False)):
        pipe, file, want = _flux2_file(lead, ("lora_A", "lora_B"), None, native)
        path = _save(tmp_path, file)
        lf.load_adapter(pipe, path, "x", "flux.2-klein")
        _assert_changes(pipe, want)
        assert seen.pop() == path


_OWN = ["transformer.a.lora_A.weight", "transformer.a.lora_B.weight"]


@pytest.mark.parametrize(
    "family, keys, misread",
    [
        ("qwen-image", [*_OWN, "transformer.a.alpha"], True),
        ("sdxl", ["unet.a.lora.down.weight", "unet.a.lora.up.weight", "unet.a.alpha"], True),
        ("qwen-image", [*_OWN, "text_encoder.b.alpha"], True),
        ("flux.1", [*_OWN, "transformer.a.alpha"], False),
        ("chroma", [*_OWN, "transformer.a.alpha"], False),
        ("flux.1", [*_OWN, "transformer.b.lora_A.weight", "transformer.b.alpha"], True),
        ("chroma", ["transformer.proj_out.lora_A.weight", "transformer.proj_out.alpha"], True),
        ("qwen-image", _OWN, False),
        ("qwen-image", [*_OWN, "transformer.b.alpha"], False),
        ("qwen-image", [*_OWN, "transformer.b.lora_A.weight", "transformer.b.alpha"], True),
        ("qwen-image", ["diffusion_model.a.lora_A.weight", "diffusion_model.a.alpha"], False),
        ("qwen-image", ["lora_unet_a.lora_down.weight", "lora_unet_a.alpha"], False),
    ],
)
def test_only_alphas_diffusers_misreads_are_folded_in(family, keys, misread):
    assert lf._alpha_misread(keys, family) is misread


_KOHYA_Q = {
    "z-image": (zimage, "lora_unet_layers_0_attention_to_q", 32),
    "qwen-image": (qwen, "lora_unet_transformer_blocks_0_attn_to_q", 16),
}


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason = "_Deadline needs SIGALRM")
@pytest.mark.parametrize("family", sorted(_KOHYA_Q))
@pytest.mark.parametrize("alpha", [-4.0, float("nan")])
def test_an_unusable_alpha_raises_at_once(tmp_path, family, alpha):
    """diffusers' converter halves a negative scale forever."""
    factory, stem, width = _KOHYA_Q[family]
    a, b = _pair(width, width, 2)
    path = _save(
        tmp_path,
        {
            f"{stem}.lora_down.weight": a,
            f"{stem}.lora_up.weight": b,
            f"{stem}.alpha": torch.tensor(alpha),
        },
    )
    pipe = factory()
    start = time.perf_counter()
    with _Deadline(10), pytest.raises(ValueError, match = "alpha"):
        lf.load_adapter(pipe, path, "x", family)
    assert time.perf_counter() - start < 5.0
    assert _adapters(pipe) == {}


@pytest.mark.parametrize("family", sorted(_KOHYA_Q))
def test_a_positive_alpha_loads_as_diffusers_loads_it(tmp_path, family):
    factory, stem, width = _KOHYA_Q[family]
    a, b = _pair(width, width, 3)
    path = _save(
        tmp_path,
        {
            f"{stem}.lora_down.weight": a,
            f"{stem}.lora_up.weight": b,
            f"{stem}.alpha": torch.tensor(2.0),
        },
    )
    want = factory()
    want.load_lora_weights(path, adapter_name = "x")
    got = factory()
    lf.load_adapter(got, path, "x", family)
    _assert_same(_adapters(got), _adapters(want))
    assert len(_adapters(got)) == 1


def _flux1_mixture(alpha):
    stem = "lora_transformer_transformer_blocks_0_attn_to_q"
    a, b = _pair(16, 16, 4)
    state = {f"{stem}.lora_down.weight": a, f"{stem}.lora_up.weight": b}
    if alpha is not None:
        state[f"{stem}.alpha"] = torch.tensor(float(alpha))
    return state


def test_a_kohya_file_without_alpha_loads_at_alpha_equal_rank(tmp_path):
    """diffusers' FLUX.1 mixture converter raises KeyError without .alpha; a missing alpha means alpha = rank."""
    path = _save(tmp_path, _flux1_mixture(None), "no_alpha.safetensors")
    ref = _save(tmp_path, _flux1_mixture(RANK), "alpha_rank.safetensors")
    want = flux1()
    want.load_lora_weights(ref, adapter_name = "x")
    got = flux1()
    lf.load_adapter(got, path, "x", "flux.1")
    _assert_same(_adapters(got), _adapters(want))
    assert len(_adapters(got)) == 1


def test_a_kohya_file_with_alpha_loads_by_path(tmp_path, monkeypatch):
    path = _save(tmp_path, _flux1_mixture(2.0))
    seen = []
    real = lf._load_lora_weights
    monkeypatch.setattr(lf, "_load_lora_weights", lambda p, s, n: (seen.append(s), real(p, s, n)))
    want = flux1()
    want.load_lora_weights(path, adapter_name = "x")
    got = flux1()
    lf.load_adapter(got, path, "x", "flux.1")
    assert seen == [path]
    _assert_same(_adapters(got), _adapters(want))


_ALPHAS = {
    "none": lambda i, name: None,
    "some": lambda i, name: 2.0 if i % 3 else None,
    "one": lambda i, name: 2.0 if i == 1 else None,
    "outer": lambda i, name: 2.0 if "_blocks." in name else 8.0,
}


@pytest.mark.parametrize("saved", [None, 6.0])
@pytest.mark.parametrize("alphas", sorted(_ALPHAS))
@pytest.mark.parametrize("spelling", [("lora_A", "lora_B"), ("lora.down", "lora.up")])
@pytest.mark.parametrize("family", sorted(_OWN_NAMES))
def test_a_layer_without_alpha_keeps_its_own_strength(tmp_path, family, spelling, alphas, saved):
    pipe = _OWN_NAMES[family]()
    root = "unet" if family == "sdxl" else "transformer"
    state, want = {}, {}
    for i, (module, layer) in enumerate(pipe.transformer.named_modules()):
        if not isinstance(layer, torch.nn.Linear):
            continue
        a, b = _pair(layer.in_features, layer.out_features, i)
        stem = f"{root}.{module}"
        state[f"{stem}.{spelling[0]}.weight"], state[f"{stem}.{spelling[1]}.weight"] = a, b
        alpha = _ALPHAS[alphas](len(want), module)
        if alpha is not None:
            state[f"{stem}.alpha"] = torch.tensor(alpha)
        want[module] = (alpha or saved or RANK) / RANK * (b @ a)
    settings = {
        f"{root}.r": RANK,
        f"{root}.lora_alpha": saved,
        f"{root}.target_modules": sorted(want),
    }
    path = tmp_path / "lora.safetensors"
    metadata = {"lora_adapter_metadata": json.dumps(settings)} if saved else None
    save_file(state, str(path), metadata = metadata)
    lf.load_adapter(pipe, str(path), "x", family)
    _assert_changes(pipe, want)


def flux1_guided():
    return _pipe(
        "FluxLoraLoaderMixin",
        _model(
            "FluxTransformer2DModel",
            patch_size = 1,
            in_channels = 4,
            num_layers = 1,
            num_single_layers = 1,
            attention_head_dim = 8,
            num_attention_heads = 2,
            joint_attention_dim = 16,
            pooled_projection_dim = 8,
            axes_dims_rope = (2, 2, 4),
            guidance_embeds = True,
        ),
    )


_FLUX1_BLOCKS = {
    f"double_blocks.0.{side}_{old}": [f"transformer_blocks.0.{new}" for new in names]
    for side, old, names in (
        ("img", "attn.qkv", ("attn.to_q", "attn.to_k", "attn.to_v")),
        ("img", "attn.proj", ("attn.to_out.0",)),
        ("img", "mlp.0", ("ff.net.0.proj",)),
        ("img", "mod.lin", ("norm1.linear",)),
        ("txt", "attn.qkv", ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj")),
        ("txt", "mlp.2", ("ff_context.net.2",)),
    )
} | {"single_blocks.0.linear2": ["single_transformer_blocks.0.proj_out"]}
_FLUX1_OUTER = {
    "img_in": ["x_embedder"],
    "txt_in": ["context_embedder"],
    "time_in.in_layer": ["time_text_embed.timestep_embedder.linear_1"],
    "time_in.out_layer": ["time_text_embed.timestep_embedder.linear_2"],
    "vector_in.in_layer": ["time_text_embed.text_embedder.linear_1"],
    "guidance_in.in_layer": ["time_text_embed.guidance_embedder.linear_1"],
    "final_layer.linear": ["proj_out"],
    "final_layer.adaLN_modulation.1": ["norm_out.linear"],
}


def _flux1_native_file(pipe, names, lead, spelling, alphas):
    state, want = {}, {}
    for i, (native, modules) in enumerate(names.items()):
        layers = [pipe.transformer.get_submodule(m) for m in modules]
        a, b = _pair(layers[0].in_features, sum(m.out_features for m in layers), i)
        stem = lead + (native.replace(".", "_") if lead == "lora_unet_" else native)
        state[f"{stem}.{spelling[0]}.weight"], state[f"{stem}.{spelling[1]}.weight"] = a, b
        alpha = _ALPHAS[alphas](i, native)
        if alpha is not None:
            state[f"{stem}.alpha"] = torch.tensor(alpha)
        up = torch.cat(b.chunk(2)[::-1]) if "adaLN" in native else b
        for module, part in zip(modules, up.chunk(len(modules))):
            want[module] = (alpha or RANK) / RANK * (part @ a)
    return state, want


@pytest.mark.parametrize("alphas", sorted(_ALPHAS))
@pytest.mark.parametrize("outer", [False, True])
@pytest.mark.parametrize(
    "lead, spelling",
    [
        ("lora_unet_", ("lora_down", "lora_up")),
        *(
            (lead, spelling)
            for lead in ("diffusion_model.", "base_model.model.", "")
            for spelling in (("lora_A", "lora_B"), ("lora_down", "lora_up"))
        ),
    ],
)
@pytest.mark.parametrize("family", ["flux.1", "flux.1-kontext", "chroma"])
def test_original_flux1_names_reach_every_layer(tmp_path, family, lead, spelling, outer, alphas):
    pipe = flux1_guided()
    names = _FLUX1_BLOCKS | (_FLUX1_OUTER if outer else {})
    state, want = _flux1_native_file(pipe, names, lead, spelling, alphas)
    lf.load_adapter(pipe, _save(tmp_path, state), "x", family)
    _assert_changes(pipe, want)


@pytest.mark.parametrize("alphas", ["some", "outer"])
@pytest.mark.parametrize("lead", ["lora_unet_", "diffusion_model.", "base_model.model.", ""])
@pytest.mark.parametrize("family", ["flux.1", "chroma"])
def test_original_flux1_names_with_alphas_and_saved_settings_load(tmp_path, family, lead, alphas):
    pipe = flux1_guided()
    state, want = _flux1_native_file(pipe, _FLUX1_BLOCKS, lead, ("lora_down", "lora_up"), alphas)
    saved = {"r": RANK, "lora_alpha": RANK, "target_modules": sorted(want)}
    saved = json.dumps({f"transformer.{k}": v for k, v in saved.items()})
    path = str(tmp_path / "lora.safetensors")
    save_file(state, path, metadata = {"format": "pt", "lora_adapter_metadata": saved})
    lf.load_adapter(pipe, path, "x", family)
    _assert_changes(pipe, want)


def test_original_flux1_names_beside_a_loaded_lora(tmp_path):
    pipe = flux1_guided()
    for name in ("x", "y"):
        state, want = _flux1_native_file(
            pipe, _FLUX1_BLOCKS | _FLUX1_OUTER, "diffusion_model.", ("lora_A", "lora_B"), "some"
        )
        lf.load_adapter(pipe, _save(tmp_path, state, f"{name}.safetensors"), name, "flux.1")
        got = {n: s * (b @ a) for n, (a, b, s) in _adapters(pipe, name).items()}
        assert sorted(got) == sorted(want)


def test_a_flux1_file_diffusers_reads_whole_loads_by_path(tmp_path, monkeypatch):
    seen = []
    real = lf._load_lora_weights
    monkeypatch.setattr(lf, "_load_lora_weights", lambda p, s, n: (seen.append(s), real(p, s, n)))
    for lead in ("lora_unet_", "diffusion_model."):
        pipe = flux1_guided()
        state, want = _flux1_native_file(
            pipe, _FLUX1_BLOCKS, lead, ("lora_down", "lora_up"), "outer"
        )
        path = _save(tmp_path, state)
        lf.load_adapter(pipe, path, "x", "flux.1")
        _assert_changes(pipe, want)
        assert seen.pop() == path


def test_outer_flux1_layers_of_another_variant_are_left_out(tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(lf.logger, "warning", lambda text, *args: said.append(text % args))
    pipe = flux1_guided()
    state, want = _flux1_native_file(
        pipe, _FLUX1_BLOCKS | _FLUX1_OUTER, "diffusion_model.", ("lora_A", "lora_B"), "some"
    )
    state["diffusion_model.img_in.lora_A.weight"] = torch.randn(RANK, 24)
    pipe = flux1()
    lf.load_adapter(pipe, _save(tmp_path, state), "x", "flux.1")
    del want["x_embedder"], want["time_text_embed.guidance_embedder.linear_1"]
    _assert_changes(pipe, want)
    assert pipe.transformer.config.in_channels == 4
    assert any("guidance_embedder" in line and "x_embedder" in line for line in said)


# BFL checkpoint module names of the tiny FLUX.3 model, one per diffusers Linear.
_FLUX3_BFL = (
    "time_in.in_layer",
    "time_in.out_layer",
    "emb_in.image",
    "emb_in.image_cond",
    "txt_in",
    "early_stream_modulations.image.lin",
    "early_stream_modulations.image_cond.lin",
    "early_stream_modulations.txt.lin",
    "single_stream_modulations.image.lin",
    "single_stream_modulations.image_cond.lin",
    "single_stream_modulations.txt.lin",
    "final_layer.image.linear",
    "final_layer.image.adaLN_modulation.1",
) + tuple(
    f"{block}.{leaf}"
    for block in (
        "content_mode_blocks.image.0",
        "content_mode_blocks.image_cond.0",
        "txt_mode_blocks.0",
        "single_blocks.0",
    )
    for leaf in ("q_proj", "k_proj", "v_proj", "attn_out", "mlp_in", "mlp_out")
)


def test_flux3_bfl_names_map_as_the_diffusers_checkpoint_converter_maps_them():
    from diffusers.loaders.single_file_utils import (
        convert_flux3_transformer_checkpoint_to_diffusers,
    )

    linears = {n for n, m in flux3().transformer.named_modules() if isinstance(m, torch.nn.Linear)}
    mapped = set()
    for stem in _FLUX3_BFL:
        (key,) = convert_flux3_transformer_checkpoint_to_diffusers(
            {stem + ".weight": torch.zeros(2, 1)}
        )
        target, swap = lf.flux3_module_name(stem)
        assert target == key[: -len(".weight")], stem
        assert swap == stem.endswith("adaLN_modulation.1"), stem
        mapped.add(target)
    assert mapped == linears


def _flux3_adapter():
    pipe = flux3()
    out = {}
    for i, stem in enumerate(_FLUX3_BFL):
        target, _ = lf.flux3_module_name(stem)
        weight = pipe.transformer.get_submodule(target).weight
        out[stem] = _pair(int(weight.shape[1]), int(weight.shape[0]), 100 + i)
    return out


def _flux3_expected(pairs, scale = 1.0):
    """Diffusers names: B scaled, norm_out rows swapped from [shift; scale] to [scale; shift]."""
    out = {}
    for stem, (a, b) in pairs.items():
        target, swap = lf.flux3_module_name(stem)
        b = (b.float() * scale).to(b.dtype) if scale != 1.0 else b
        if swap:
            shift, sc = b.chunk(2, dim = 0)
            b = torch.cat([sc, shift], dim = 0)
        out[f"transformer.{target}.lora_A.weight"] = a
        out[f"transformer.{target}.lora_B.weight"] = b
    return out


def _load_expected(tmp_path, state):
    path = _save(tmp_path, state, "expected.safetensors")
    pipe = flux3()
    pipe.load_lora_weights(path, adapter_name = "x")
    return _adapters(pipe)


@pytest.mark.parametrize(
    "layout", ["bfl", "bfl_kohya_suffix", "kohya", "kohya_no_alpha", "kohya_zero_alpha"]
)
def test_flux3_non_diffusers_files_reach_every_layer(tmp_path, layout):
    pairs = _flux3_adapter()
    alpha = 2.0
    state = {}
    for stem, (a, b) in pairs.items():
        if layout == "bfl":
            state[f"diffusion_model.{stem}.lora_A.weight"] = a
            state[f"diffusion_model.{stem}.lora_B.weight"] = b
            continue
        lead = (
            f"diffusion_model.{stem}"
            if layout == "bfl_kohya_suffix"
            else "lora_unet_" + stem.replace(".", "_")
        )
        state[f"{lead}.lora_down.weight"] = a
        state[f"{lead}.lora_up.weight"] = b
        if layout == "kohya_zero_alpha":
            state[f"{lead}.alpha"] = torch.tensor(0.0)  # kohya reads 0 as alpha = rank
        elif layout != "kohya_no_alpha":
            state[f"{lead}.alpha"] = torch.tensor(alpha)
    path = _save(tmp_path, state)
    scale = 1.0 if layout in ("bfl", "kohya_no_alpha", "kohya_zero_alpha") else alpha / RANK
    want = _load_expected(tmp_path, _flux3_expected(pairs, scale))
    got = flux3()
    lf.load_adapter(got, path, "x", FLUX3)
    _assert_same(_adapters(got), want)
    assert len(want) == len(_FLUX3_BFL)


_FLUX3_BLOCKS = [stem[: -len("q_proj")] for stem in _FLUX3_BFL if stem.endswith("q_proj")]


def _flux3_fused_file(
    lead,
    spelling,
    alpha = None,
):
    down, up = spelling
    file, pairs = {}, {}

    def put(stem, a, b):
        name = "lora_unet_" + stem.replace(".", "_") if lead == "lora_unet_" else lead + stem
        file[f"{name}.{down}.weight"], file[f"{name}.{up}.weight"] = a, b
        if alpha is not None:
            file[f"{name}.alpha"] = torch.tensor(alpha)

    for i, block in enumerate(_FLUX3_BLOCKS):
        a, b = _pair(16, 48, 200 + i)
        put(block + "qkv", a, b)
        for name, rows in zip("qkv", b.chunk(3)):
            pairs[f"{block}{name}_proj"] = (a.clone(), rows.clone())
        for j, (leaf, in_f, out_f) in enumerate((("attn_out", 16, 16), ("mlp_in", 16, 96))):
            pairs[block + leaf] = _pair(in_f, out_f, 300 + 10 * i + j)
            put(block + leaf, *pairs[block + leaf])
    return file, pairs


@pytest.mark.parametrize("family", ["flux.3-klein", "flux.3-klein-base"])
@pytest.mark.parametrize("alpha", [None, 0.0, 2.0, 8.0])
@pytest.mark.parametrize(
    "lead, spelling",
    [
        ("diffusion_model.", ("lora_down", "lora_up")),
        ("diffusion_model.", ("lora_A", "lora_B")),
        ("model.diffusion_model.", ("lora_A", "lora_B")),
        ("lora_unet_", ("lora_down", "lora_up")),
    ],
)
def test_a_flux3_qkv_layer_is_the_same_adapter_as_separate_layers(
    tmp_path, lead, spelling, alpha, family
):
    file, pairs = _flux3_fused_file(lead, spelling, alpha)
    want = _load_expected(tmp_path, _flux3_expected(pairs, (alpha or RANK) / RANK))
    pipe = flux3()
    lf.load_adapter(pipe, _save(tmp_path, file), "x", family)
    got = _adapters(pipe)
    _assert_same(got, want)
    assert len(want) == 5 * len(_FLUX3_BLOCKS)
    for i, block in enumerate(_FLUX3_BLOCKS):
        a, b = _pair(16, 48, 200 + i)
        layers = [got[lf.flux3_module_name(f"{block}{name}_proj")[0]] for name in "qkv"]
        whole = torch.cat([up for _, up, _ in layers]) @ layers[0][0]
        assert torch.equal(whole, ((alpha or RANK) / RANK * b) @ a)


@pytest.mark.parametrize("alpha, rslora", [(8, False), (8, True), (0, False)])
@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("lead", ["diffusion_model.", "model.diffusion_model."])
def test_flux3_alpha_pattern_in_the_names_of_the_file_sets_the_strength(
    tmp_path, lead, fused, alpha, rslora
):
    a, b = _pair(16, 48, 95)
    block = "single_blocks.0."
    layers = {"qkv": b} if fused else {f"{c}_proj": rows for c, rows in zip("qkv", b.chunk(3))}
    file = {}
    for layer, up in layers.items():
        file[f"{lead}{block}{layer}.lora_A.weight"] = a.clone()
        file[f"{lead}{block}{layer}.lora_B.weight"] = up.contiguous()
    patterns = {block + layer: alpha for layer in layers}
    config = {"r": RANK, "lora_alpha": RANK, "use_rslora": rslora, "alpha_pattern": patterns}
    saved = json.dumps({f"transformer.{k}": v for k, v in config.items()})
    path = str(tmp_path / "lora.safetensors")
    save_file(file, path, metadata = {"format": "pt", "lora_adapter_metadata": saved})
    pipe = flux3()
    lf.load_adapter(pipe, path, "x", FLUX3)
    scale = alpha / RANK ** (0.5 if rslora else 1)
    want = {
        f"single_transformer_blocks.0.attn.to_{c}": scale * rows @ a
        for c, rows in zip("qkv", b.chunk(3))
    }
    _assert_changes(pipe, want)


def test_a_flux3_file_with_qkv_and_separate_layers_loads_both(tmp_path):
    file, pairs = _flux3_fused_file("diffusion_model.", ("lora_down", "lora_up"), 2.0)
    block = "single_blocks.0."
    for part in ("lora_down.weight", "lora_up.weight", "alpha"):
        del file[f"diffusion_model.{block}qkv.{part}"]
    for name, target in zip("qkv", ("to_q", "to_k", "to_v")):
        a, b = pairs[f"{block}{name}_proj"]
        stem = f"transformer.single_transformer_blocks.0.attn.{target}"
        file[f"{stem}.lora_A.weight"], file[f"{stem}.lora_B.weight"] = a, b
        file[f"{stem}.alpha"] = torch.tensor(2.0)
    want = _load_expected(tmp_path, _flux3_expected(pairs, 2.0 / RANK))
    pipe = flux3()
    lf.load_adapter(pipe, _save(tmp_path, file), "x", FLUX3)
    _assert_same(_adapters(pipe), want)


@pytest.mark.parametrize(
    "other",
    [
        "diffusion_model.single_blocks.0.k_proj.lora_A.weight",
        "diffusion_model.single_blocks.0.k_proj.lora_down.weight",
        "transformer.single_transformer_blocks.0.attn.to_k.lora_A.weight",
    ],
)
def test_a_flux3_layer_adapted_twice_is_refused(tmp_path, other):
    a, b = _pair(16, 48, 92)
    stem = "diffusion_model.single_blocks.0.qkv"
    up = other.replace("lora_A", "lora_B").replace("lora_down", "lora_up")
    file = {f"{stem}.lora_A.weight": a, f"{stem}.lora_B.weight": b, other: a.clone()}
    file[up] = b[:16].clone()
    with pytest.raises(lf.LoraFileError, match = "already adapts"):
        lf.load_adapter(flux3(), _save(tmp_path, file), "x", FLUX3)


def test_a_flux3_qkv_layer_that_is_not_three_equal_parts_is_refused(tmp_path):
    a, b = _pair(16, 46, 93)
    stem = "diffusion_model.single_blocks.0.qkv"
    path = _save(tmp_path, {f"{stem}.lora_A.weight": a, f"{stem}.lora_B.weight": b})
    with pytest.raises(lf.LoraFileError, match = "46 rows cannot be split"):
        lf.load_adapter(flux3(), path, "x", FLUX3)


def test_flux3_bfl_file_diffusers_already_maps_loads_by_path(tmp_path, monkeypatch):
    pairs = {k: v for k, v in _flux3_adapter().items() if k.startswith("single_blocks.")}
    state = {}
    for stem, (a, b) in pairs.items():
        state[f"diffusion_model.{stem}.lora_A.weight"] = a
        state[f"diffusion_model.{stem}.lora_B.weight"] = b
    path = _save(tmp_path, state)
    seen = []
    real = lf._load_lora_weights
    monkeypatch.setattr(lf, "_load_lora_weights", lambda p, s, n: (seen.append(s), real(p, s, n)))
    want = flux3()
    want.load_lora_weights(path, adapter_name = "x")
    got = flux3()
    lf.load_adapter(got, path, "x", FLUX3)
    assert seen == [path]
    _assert_same(_adapters(got), _adapters(want))


def test_flux3_kohya_name_of_no_layer_raises(tmp_path):
    a, b = _pair(16, 16, 5)
    path = _save(
        tmp_path,
        {
            "lora_unet_single_blocks_7_q_proj.lora_down.weight": a,
            "lora_unet_single_blocks_7_q_proj.lora_up.weight": b,
        },
    )
    with pytest.raises(ValueError, match = "single_blocks_7_q_proj"):
        lf.load_adapter(flux3(), path, "x", FLUX3)


_QWEN21_MODULES = (
    ("transformer_blocks.0.attn.to_q", 16, 16),
    ("transformer_blocks.0.attn.to_out.0", 16, 16),
    ("transformer_blocks.0.img_mlp.gate_layer", 16, 48),
    ("transformer_blocks.0.img_mlp.proj", 16, 48),
    ("transformer_blocks.0.img_mlp.out", 48, 16),
    ("txt_in.in_layer", None, None),
    ("modulation.1", None, None),
)


def _qwen21_pairs():
    model = qwen21().transformer
    out = {}
    for i, (stem, in_f, out_f) in enumerate(_QWEN21_MODULES):
        weight = model.get_submodule(stem).weight
        out[stem] = _pair(int(weight.shape[1]), int(weight.shape[0]), 200 + i)
    return out


def _kohya_state(pairs, lead, alpha):
    state = {}
    for stem, (a, b) in pairs.items():
        name = lead(stem)
        state[f"{name}.lora_down.weight"] = a
        state[f"{name}.lora_up.weight"] = b
        state[f"{name}.alpha"] = torch.tensor(alpha)
    return state


def test_qwen21_musubi_file_reaches_gate_layer(tmp_path):
    """diffusers splits img_mlp_gate_layer into img_mlp.gate.layer, so that layer was dropped."""
    pairs = _qwen21_pairs()
    path = _save(tmp_path, _kohya_state(pairs, lambda s: "lora_unet_" + s.replace(".", "_"), 2.0))
    ref = _save(
        tmp_path, _kohya_state(pairs, lambda s: "diffusion_model." + s, 2.0), "dotted.safetensors"
    )
    want = qwen21()
    want.load_lora_weights(ref, adapter_name = "x")
    assert len(_adapters(want)) == len(pairs)
    got = qwen21()
    lf.load_adapter(got, path, "x", "qwen-image-2.1")
    _assert_same(_adapters(got), _adapters(want))


def test_qwen21_kohya_file_diffusers_already_maps_loads_by_path(tmp_path, monkeypatch):
    pairs = {k: v for k, v in _qwen21_pairs().items() if ".attn." in k}
    path = _save(tmp_path, _kohya_state(pairs, lambda s: "lora_unet_" + s.replace(".", "_"), 2.0))
    seen = []
    real = lf._load_lora_weights
    monkeypatch.setattr(lf, "_load_lora_weights", lambda p, s, n: (seen.append(s), real(p, s, n)))
    want = qwen21()
    want.load_lora_weights(path, adapter_name = "x")
    got = qwen21()
    lf.load_adapter(got, path, "x", "qwen-image-2.1")
    assert seen == [path]
    _assert_same(_adapters(got), _adapters(want))
    assert len(_adapters(got)) == len(pairs)


@pytest.mark.parametrize("family", sorted(_KOHYA_Q))
def test_a_zero_alpha_loads_as_kohya_reads_it(tmp_path, family):
    factory, stem, width = _KOHYA_Q[family]
    a, b = _pair(width, width, 2)
    loaded = []
    for alpha in (0.0, float(a.shape[0])):
        path = _save(
            tmp_path,
            {
                f"{stem}.lora_down.weight": a,
                f"{stem}.lora_up.weight": b,
                f"{stem}.alpha": torch.tensor(alpha),
            },
            name = f"lora_{int(alpha)}.safetensors",
        )
        pipe = factory()
        lf.load_adapter(pipe, path, "x", family)
        loaded.append(_adapters(pipe))
    assert loaded[0] and loaded[0].keys() == loaded[1].keys()
    for k, (a0, b0, s0) in loaded[0].items():
        a1, b1, s1 = loaded[1][k]
        assert torch.equal(a0, a1) and torch.equal(b0, b1) and s0 == s1


@pytest.mark.parametrize("subset", ["musubi_rename", "diffusers_maps"])
def test_qwen21_zero_alpha_loads_as_kohya_reads_it(tmp_path, subset):
    pairs = _qwen21_pairs()
    if subset == "diffusers_maps":
        pairs = {k: v for k, v in pairs.items() if ".attn." in k}
    loaded = []
    for alpha in (0.0, float(RANK)):
        state = _kohya_state(pairs, lambda s: "lora_unet_" + s.replace(".", "_"), alpha)
        path = _save(tmp_path, state, f"lora_{int(alpha)}.safetensors")
        pipe = qwen21()
        lf.load_adapter(pipe, path, "x", "qwen-image-2.1")
        loaded.append(_adapters(pipe))
    assert len(loaded[1]) == len(pairs)
    _assert_same(loaded[0], loaded[1])
    assert all(s != 0 for _, _, s in loaded[0].values())


def test_flux3_model_prefixed_bfl_file_attaches(tmp_path):
    """diffusers converts only diffusion_model. keys, so model.diffusion_model. ones are renamed."""
    pairs = {k: v for k, v in _flux3_adapter().items() if k.startswith("single_blocks.")}
    state, ref = {}, {}
    for stem, (a, b) in pairs.items():
        for out, lead in ((state, "model.diffusion_model."), (ref, "diffusion_model.")):
            out[f"{lead}{stem}.lora_A.weight"] = a
            out[f"{lead}{stem}.lora_B.weight"] = b
    path = _save(tmp_path, state)
    want = flux3()
    want.load_lora_weights(_save(tmp_path, ref, "ref.safetensors"), adapter_name = "x")
    assert len(_adapters(want)) == len(pairs)
    got = flux3()
    lf.load_adapter(got, path, "x", FLUX3)
    _assert_same(_adapters(got), _adapters(want))


@pytest.mark.parametrize("alpha", [8, 0])
@pytest.mark.parametrize("family", ["flux.1", "chroma", "flux.2-klein"])
def test_saved_settings_in_the_names_of_the_file_set_the_strength(tmp_path, family, alpha):
    pipe = flux2() if family == "flux.2-klein" else flux1()
    layer = pipe.transformer.transformer_blocks[0].attn.to_q
    a, b = _pair(layer.in_features, 3 * layer.out_features, 95)
    name = "double_blocks.0.img_attn.qkv"
    file = {
        f"diffusion_model.{name}.lora_A.weight": a,
        f"diffusion_model.{name}.lora_B.weight": b,
    }
    config = {
        "r": RANK,
        "lora_alpha": RANK,
        "target_modules": [name],
        "alpha_pattern": {name: alpha},
    }
    saved = json.dumps({f"transformer.{k}": v for k, v in config.items()})
    path = str(tmp_path / "lora.safetensors")
    save_file(file, path, metadata = {"format": "pt", "lora_adapter_metadata": saved})
    lf.load_adapter(pipe, path, "x", family)
    want = {
        f"transformer_blocks.0.attn.to_{c}": alpha / RANK * rows @ a
        for c, rows in zip("qkv", b.chunk(3))
    }
    _assert_changes(pipe, want)
