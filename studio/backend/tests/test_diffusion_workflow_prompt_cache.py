# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hires fix, Detailer, Transform and Inpaint reuse the prompt their base render already encoded."""

from __future__ import annotations

import ast
import base64
import functools
import inspect
import io
import logging
import re
import textwrap
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")
Image = pytest.importorskip("PIL.Image")

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_families as families  # noqa: E402
from core.inference import diffusion_prompt_cache as prompt_cache  # noqa: E402
from core.inference.diffusion_qwen_vl_mm_types import forward_mm_token_type_ids  # noqa: E402
from core.inference.diffusion_te_lean import lean_text_encode  # noqa: E402

from .test_diffusion_prompt_cache_rows import VOCAB, _qwen3, _Tokenizer  # noqa: E402

SIDE = 256
WORKFLOWS = [
    (family.name, workflow)
    for family in families._FAMILIES
    for workflow, name in (
        ("img2img", family.img2img_pipeline_class),
        ("inpaint", family.inpaint_pipeline_class),
    )
    if name
]


_KNOWN = ("padding", "max_length", "truncation", "return_tensors")


class _Tok(_Tokenizer):
    model_max_length = 16
    added_tokens_encoder = {"<pad>": 0, "<extra_id_0>": 1, "<extra_id_1>": 2}

    def __call__(self, text, **kwargs):
        kwargs = {k: v for k, v in kwargs.items() if k in _KNOWN}
        out = super().__call__(text, **kwargs)
        # CLIP pools at the highest id.
        out["input_ids"][:, -1] = VOCAB - 1
        return out

    def tokenize(self, text):
        return text.split()

    def batch_decode(self, ids):
        return [""] * len(ids)


def _clip(cls, width = 32):
    config = transformers.CLIPTextConfig(
        vocab_size = VOCAB,
        hidden_size = width,
        intermediate_size = 48,
        num_hidden_layers = 3,
        num_attention_heads = 4,
        projection_dim = width,
        max_position_embeddings = 77,
        eos_token_id = VOCAB - 1,
    )
    return cls(config).eval()


def _kl_vae(channels, **config):
    return diffusers.AutoencoderKL(
        latent_channels = channels,
        block_out_channels = (8, 8, 8, 8),
        down_block_types = ("DownEncoderBlock2D",) * 4,
        up_block_types = ("UpDecoderBlock2D",) * 4,
        layers_per_block = 1,
        norm_num_groups = 4,
        **config,
    ).eval()


def _parts(family):
    flow = diffusers.FlowMatchEulerDiscreteScheduler
    if family == "flux.1":
        dit = diffusers.FluxTransformer2DModel(
            patch_size = 1,
            in_channels = 16,
            num_layers = 1,
            num_single_layers = 1,
            attention_head_dim = 16,
            num_attention_heads = 2,
            joint_attention_dim = 32,
            pooled_projection_dim = 32,
            axes_dims_rope = (4, 6, 6),
        )
        t5 = transformers.T5Config(
            vocab_size = VOCAB, d_model = 32, d_ff = 48, d_kv = 8, num_layers = 2, num_heads = 4
        )
        return diffusers.FluxPipeline, dict(
            scheduler = flow(),
            vae = _kl_vae(4, shift_factor = 0.1),
            text_encoder = _clip(transformers.CLIPTextModel),
            tokenizer = _Tok(),
            text_encoder_2 = transformers.T5EncoderModel(t5).eval(),
            tokenizer_2 = _Tok(),
            transformer = dit.eval(),
        )
    if family == "flux.2-klein":
        dit = diffusers.Flux2Transformer2DModel(
            patch_size = 1,
            in_channels = 16,
            num_layers = 1,
            num_single_layers = 1,
            attention_head_dim = 16,
            num_attention_heads = 2,
            joint_attention_dim = 96,
            timestep_guidance_channels = 16,
            mlp_ratio = 2.0,
            axes_dims_rope = (4, 4, 4, 4),
        )
        vae = diffusers.AutoencoderKLFlux2(
            block_out_channels = (8, 8, 8, 8),
            layers_per_block = 1,
            latent_channels = 4,
            norm_num_groups = 4,
            sample_size = SIDE,
        )
        return diffusers.Flux2KleinPipeline, dict(
            scheduler = flow(),
            vae = vae.eval(),
            text_encoder = _qwen3(layers = 28),
            tokenizer = _Tokenizer(),
            transformer = dit.eval(),
            is_distilled = True,
        )
    if family == "z-image":
        dit = diffusers.ZImageTransformer2DModel(
            in_channels = 4,
            dim = 48,
            n_layers = 1,
            n_refiner_layers = 1,
            n_heads = 2,
            n_kv_heads = 2,
            cap_feat_dim = 32,
            axes_dims = [8, 8, 8],
            axes_lens = [512, 64, 64],
        )
        return diffusers.ZImagePipeline, dict(
            scheduler = flow(shift = 3.0),
            vae = _kl_vae(4, scaling_factor = 0.36, shift_factor = 0.11),
            text_encoder = _qwen3(causal = False),
            tokenizer = _Tokenizer(),
            transformer = dit.eval(),
        )
    if family == "qwen-image":
        dit = diffusers.QwenImageTransformer2DModel(
            patch_size = 2,
            in_channels = 16,
            out_channels = 4,
            num_layers = 1,
            attention_head_dim = 16,
            num_attention_heads = 2,
            joint_attention_dim = 32,
            axes_dims_rope = (4, 6, 6),
        )
        vae = diffusers.AutoencoderKLQwenImage(
            base_dim = 8,
            z_dim = 4,
            dim_mult = [1, 1, 1, 1],
            num_res_blocks = 1,
            latents_mean = [0.0] * 4,
            latents_std = [1.0] * 4,
        )
        return diffusers.QwenImagePipeline, dict(
            scheduler = flow(use_dynamic_shifting = True),
            vae = vae.eval(),
            text_encoder = _qwen_vl(),
            tokenizer = _LongTok(),
            transformer = dit.eval(),
        )
    unet = diffusers.UNet2DConditionModel(
        sample_size = SIDE // 8,
        block_out_channels = (8, 16),
        layers_per_block = 1,
        norm_num_groups = 4,
        down_block_types = ("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types = ("CrossAttnUpBlock2D", "UpBlock2D"),
        attention_head_dim = (2, 4),
        use_linear_projection = True,
        addition_embed_type = "text_time",
        addition_time_embed_dim = 8,
        transformer_layers_per_block = (1, 1),
        projection_class_embeddings_input_dim = 80,
        cross_attention_dim = 64,
    )
    return diffusers.StableDiffusionXLPipeline, dict(
        scheduler = diffusers.EulerDiscreteScheduler(),
        vae = _kl_vae(4),
        text_encoder = _clip(transformers.CLIPTextModel),
        tokenizer = _Tok(),
        text_encoder_2 = _clip(transformers.CLIPTextModelWithProjection),
        tokenizer_2 = _Tok(),
        unet = unet.eval(),
    )


class Qwen2_5_VLTiny(transformers.Qwen3ForCausalLM):
    def forward(
        self,
        *args,
        mm_token_type_ids = None,
        **kwargs,
    ):
        assert mm_token_type_ids is None, "a prompt without pictures"
        return super().forward(*args, **kwargs)


def _qwen_vl():
    encoder = _qwen3()
    encoder.__class__ = Qwen2_5_VLTiny
    return encoder


class _LongTok(_Tokenizer):
    """Keeps enough tokens for the template Qwen-Image cuts off the front."""

    def _ids(self, text):
        return [1] * 40 + super()._ids(text)


def _register(self, **kwargs):
    for name, module in kwargs.items():
        self.register_to_config(**{name: (type(module).__module__, type(module).__name__)})
        setattr(self, name, module)


@pytest.fixture
def engine(monkeypatch):
    # The stub tokenizers are no transformers class.
    monkeypatch.setattr(diffusers.DiffusionPipeline, "register_modules", _register)

    def build(name):
        torch.manual_seed(0)
        cls, parts = _parts(name)
        pipe = cls(**parts)
        pipe.set_progress_bar_config(disable = True)
        lean_text_encode(pipe)
        assert forward_mm_token_type_ids(pipe) is (name == "qwen-image")
        prompt_cache.install(pipe, identity = {"family": name, "repo": "r"})
        built = D.DiffusionBackend()
        family = next(f for f in families._FAMILIES if f.name == name)
        built._state = D._LoadState(pipe, family, "r/m", "r/m", "cpu", "float32", False)
        encodes = built.encodes = []
        for part in ("text_encoder", "text_encoder_2"):
            module = getattr(pipe, part, None)
            if module is not None:
                module.register_forward_pre_hook(lambda _m, _a, part = part: encodes.append(part))
        return built

    return build


def _b64(array, mode):
    data = io.BytesIO()
    Image.fromarray(array, mode).save(data, "PNG")
    return base64.b64encode(data.getvalue()).decode()


def _render(
    engine,
    workflow = None,
    **kw,
):
    if workflow is not None:
        rng = np.random.default_rng(0)
        kw["init_image"] = _b64(rng.integers(0, 255, (SIDE, SIDE, 3), dtype = np.uint8), "RGB")
        kw["strength"] = 0.6
    if workflow == "inpaint":
        mask = np.zeros((SIDE, SIDE), dtype = np.uint8)
        mask[64:160, 64:192] = 255
        kw["mask_image"] = _b64(mask, "L")
    call = dict(prompt = "a red fox", steps = 3, guidance = 3.0, width = SIDE, height = SIDE, seed = 5)
    call["negative_prompt"] = "blurry"
    before = len(engine.encodes)
    out = engine.generate(**{**call, "live_preview": False, **kw})
    return np.asarray(out["images"][0].convert("RGB")), len(engine.encodes) - before


@pytest.mark.parametrize("family,workflow", WORKFLOWS)
def test_a_workflow_reuses_the_prompt_of_the_base_render(engine, family, workflow):
    alone, encoded = _render(engine(family), workflow)
    assert encoded > 0

    built = engine(family)
    _picture, base = _render(built)
    assert base > 0
    after, again = _render(built, workflow)
    assert again == 0, f"{family} {workflow} encoded the same prompt again"
    assert np.array_equal(after, alone)
    assert after.std() > 0

    changed, encoded = _render(built, workflow, prompt = "a green owl")
    assert encoded > 0 and not np.array_equal(changed, alone)


def test_the_base_render_reuses_the_prompt_of_a_workflow(engine):
    want, _ = _render(engine("sdxl"))
    built = engine("sdxl")
    _render(built, "img2img")
    got, encoded = _render(built)
    assert encoded == 0 and np.array_equal(got, want)


@pytest.mark.parametrize(
    "change", [None, "wrapper", "tokenizer", "embeddings", "encoder", "lora", "diffusers"]
)
def test_a_workflow_that_encodes_differently_keeps_its_own_entries(engine, monkeypatch, change):
    built = engine("qwen-image")
    base = built._state.pipe
    aux = built._workflow_pipe(built._state, "QwenImageImg2ImgPipeline", "img2img")
    call = dict(prompt = "a red fox", device = torch.device("cpu"))
    helper = base._get_qwen_prompt_embeds

    @functools.wraps(helper)
    def doubled(*args, **kwargs):
        embeds, mask = helper(*args, **kwargs)
        return embeds * 2, mask

    if change == "wrapper":
        base._get_qwen_prompt_embeds = doubled
    elif change == "tokenizer":
        aux.tokenizer = _LongTok()
    elif change == "embeddings":
        aux.__dict__["_unsloth_embeddings"] = (("style", "fingerprint"),)
    elif change == "encoder":
        aux.text_encoder = _qwen_vl()
    elif change == "diffusers":
        monkeypatch.setattr(diffusers, "__version__", "99.0")
    want = aux.encode_prompt.__wrapped__(**call)
    base.encode_prompt(**call)
    if change == "lora":
        base._unsloth_loras = (("style", "/x/style.safetensors", 1.0),)
    misses = prompt_cache.cache_for(aux).stats["misses"]
    got = aux.encode_prompt(**call)
    assert prompt_cache.cache_for(aux).stats["misses"] == misses + (change is not None)
    assert torch.equal(got[0], want[0])


def _source(fn):
    return ast.dump(ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(fn)))))


def _assert_same_function(a, b, seen):
    """Same code, defaults, helpers and constants, whatever the comments."""
    a, b = inspect.unwrap(a), inspect.unwrap(b)
    if a is b or (a, b) in seen:
        return
    seen.add((a, b))
    assert _source(a) == _source(b), a.__qualname__
    assert (a.__defaults__, a.__kwdefaults__) == (b.__defaults__, b.__kwdefaults__)
    codes = [a.__code__]
    for code in codes:
        codes.extend(c for c in code.co_consts if inspect.iscode(c))
    for name in {name for code in codes for name in code.co_names}:
        x, y = a.__globals__.get(name), b.__globals__.get(name)
        if inspect.isfunction(x) and inspect.isfunction(y):
            _assert_same_function(x, y, seen)
        elif not (isinstance(x, logging.Logger) and isinstance(y, logging.Logger)):
            assert x is y or x == y, (a.__qualname__, name)


def _assert_same_encode(first, second):
    """Both pipes' encode_prompt run the same code on the same values, down to every ``self`` read."""
    mixin = diffusers.loaders.TextualInversionLoaderMixin
    methods, seen, todo = set(), set(), ["encode_prompt"]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        a, b = (inspect.getattr_static(type(pipe), name, None) for pipe in (first, second))
        if a is None and b is None:
            assert getattr(first, name) == getattr(second, name), name
            continue
        # FluxPipeline alone expands textual inversion tokens, and an embedding in use is never shared.
        if name == "maybe_convert_prompt" and None in (a, b):
            continue
        if a is b and a is inspect.getattr_static(diffusers.DiffusionPipeline, name, None):
            continue
        a, b = (getattr(f, "fget", None) or getattr(f, "__func__", f) for f in (a, b))
        _assert_same_function(a, b, set())
        methods.add(name)
        fn = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(a)))).body[0]
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                bare = [arg for arg in node.args if getattr(arg, "id", None) == "self"]
                if bare:
                    assert node.func.id == "isinstance", ast.unparse(node)
                    kind = inspect.unwrap(a).__globals__[node.args[1].id]
                    assert kind is mixin or isinstance(first, kind) == isinstance(second, kind)
            elif isinstance(node, ast.Attribute) and getattr(node.value, "id", None) == "self":
                if isinstance(node.ctx, ast.Load):
                    todo.append(node.attr)
    return methods


@pytest.mark.parametrize(
    "first,workflow",
    [(first, name) for first, names in prompt_cache._SAME_ENCODE.items() for name in names],
)
def test_every_listed_pair_encodes_alike_in_this_diffusers(engine, first, workflow):
    family = next(f.name for f in families._FAMILIES if f.pipeline_class == first)
    base = engine(family)._state.pipe
    cls = getattr(diffusers, workflow)
    extra = {"controlnet": torch.nn.Module()} if "ControlNet" in workflow else {}
    methods = _assert_same_encode(base, cls(**{**_shared(base, cls), **extra}))
    helpers = {name for name in methods if name.startswith("_")} - {"_extract_masked_hidden"}
    assert helpers <= {*prompt_cache._ENCODE_METHODS, "_prepare_text_ids", "_maybe_convert_prompt"}


def _shared(pipe, cls):
    wanted = inspect.signature(cls.__init__).parameters
    parts = {**pipe.components, "is_distilled": True}
    return {name: value for name, value in parts.items() if name in wanted}


def test_the_pinned_diffusers_were_compared():
    pins = Path(prompt_cache.__file__).parents[2] / "requirements" / "diffusers-pin.txt"
    pinned = re.findall(r"^diffusers==(\S+)", pins.read_text(encoding = "utf-8"), re.MULTILINE)
    # In 0.36.0 (Python 3.9 only) QwenImageControlNetPipeline encodes differently: nothing is shared there.
    assert set(pinned) == {"0.36.0"} | (set(pinned) & set(prompt_cache._SAME_ENCODE_DIFFUSERS))
