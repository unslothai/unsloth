# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Z-Image prompt over 512 tokens keeps its end, up to 1024 tokens and inside the model's rotary table."""

import os
from types import SimpleNamespace

import pytest

from core.inference import mlx_diffusion_backend as mlx_backend
from core.inference.diffusion_text_length import ZIMAGE_LONG_PROMPTS_ENV, zimage_kwarg

PARAMS = {"max_sequence_length": None}


@pytest.fixture(autouse = True)
def _default_switch(monkeypatch):
    monkeypatch.delenv(ZIMAGE_LONG_PROMPTS_ENV, raising = False)


def _tokenizer():
    """One id per word; the chat template adds two."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(
        models.WordLevel({"pad": 0, "unknown": 1, "blue": 2, "red": 3}, unk_token = "unknown")
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object = raw,
        pad_token = "pad",
        unk_token = "unknown",
        chat_template = "{{ 'user ' + messages[0]['content'] + ' assistant' }}",
    )


def _pipe(positions = 1536):
    config = SimpleNamespace(axes_lens = [positions, 512, 512])
    return SimpleNamespace(transformer = SimpleNamespace(config = config), tokenizer = _tokenizer())


@pytest.mark.parametrize(
    "tokens, positions, expected",
    [
        (512, 1536, None),
        (513, 1536, 544),
        (563, 1536, 576),
        (1024, 1536, 1024),
        (3000, 1536, 1024),
        (3000, 1024, 992),
        (3000, 512, None),
    ],
)
def test_window_grows_only_for_a_longer_prompt(tokens, positions, expected):
    call = {"prompt": "blue " * (tokens - 2)}
    assert zimage_kwarg("z-image", _pipe(positions), PARAMS, call) == expected


def test_longest_active_prompt_decides(monkeypatch):
    pipe, long = _pipe(), "red " * 600
    assert zimage_kwarg("z-image", pipe, PARAMS, {"prompt": ["blue", long]}) == 608
    call = {"prompt": "blue", "negative_prompt": long}
    assert zimage_kwarg("z-image", pipe, PARAMS, {**call, "guidance_scale": 0.0}) is None
    assert zimage_kwarg("z-image", pipe, PARAMS, {**call, "guidance_scale": 4.0}) == 608
    assert zimage_kwarg("flux.1", pipe, PARAMS, {"prompt": long}) is None
    assert zimage_kwarg("z-image", pipe, {}, {"prompt": long}) is None
    assert zimage_kwarg("z-image", SimpleNamespace(), PARAMS, {"prompt": long}) is None
    monkeypatch.setenv(ZIMAGE_LONG_PROMPTS_ENV, "0")
    assert zimage_kwarg("z-image", pipe, PARAMS, {"prompt": long}) is None


def _recording_pipe():
    ZImageTransformer2DModel = type("ZImageTransformer2DModel", (), {})
    pipe, seen = _pipe(), []
    config, pipe.transformer = pipe.transformer.config, ZImageTransformer2DModel()
    pipe.transformer.config = config

    def encode(**kwargs):
        seen.append((len(kwargs["prompt"]), kwargs["max_sequence_length"]))
        guided = kwargs["do_classifier_free_guidance"]
        return list(kwargs["prompt"]), list(kwargs["negative_prompt"]) if guided else []

    pipe.encode_prompt = encode
    return pipe, seen


@pytest.mark.parametrize("armed", [False, True])
@pytest.mark.parametrize("rows_pair", [False, True])
def test_each_picture_of_a_shared_call_keeps_its_own_window(armed, rows_pair):
    from core.inference import diffusion_zimage_cfg_split as split

    pipe, seen = _recording_pipe()
    setattr(pipe.transformer, split._ARMED_ATTR, armed)
    long = "red " * 600
    call = {"prompt": ["blue", long], "do_classifier_free_guidance": False}
    with split.render(pipe, 2, rows_pair = rows_pair):
        assert pipe.encode_prompt(**call, max_sequence_length = 608) == (["blue", long], [])
        pipe.encode_prompt(**call, max_sequence_length = 512)
    alone = armed and rows_pair
    assert seen == [(1, 512), (1, 608)] + ([(1, 512)] * 2 if alone else [(2, 512)])


def test_a_long_negative_prompt_widens_every_guided_row():
    from core.inference.diffusion_zimage_cfg_split import render

    pipe, seen = _recording_pipe()
    call = {"prompt": ["blue", "red " * 700], "negative_prompt": ["red " * 600] * 2}
    with render(pipe, 2):
        got = pipe.encode_prompt(**call, do_classifier_free_guidance = True, max_sequence_length = 704)
    assert got == (call["prompt"], call["negative_prompt"])
    assert seen == [(1, 608), (1, 704)]


def test_mac_engine_widens_its_window_per_prompt(monkeypatch):
    seen = []
    tokenizer = SimpleNamespace(tokenizer = _tokenizer(), max_length = 512)

    def encode(**_kwargs):
        seen.append(tokenizer.max_length)
        return object()

    table = SimpleNamespace(shape = (1024, 16, 2))
    model = SimpleNamespace(
        tokenizers = {"z_image": tokenizer},
        transformer = SimpleNamespace(rope_embedder = SimpleNamespace(freqs_cis = [table])),
        text_encoder = object(),
        _encode_prompts = encode,
    )
    monkeypatch.setattr(mlx_backend, "release_text_encoder_enabled", lambda: False)
    mlx_backend.MfluxRuntime().cache_text_encodings(model)
    long = "red " * 600
    for prompt, negative, guidance in (
        (long, None, 0.0),
        ("blue", long, 0.0),
        ("blue", long, 4.0),
        (long * 3, None, 0.0),
        ("red", None, 4.0),
    ):
        model._encode_prompts(prompt = prompt, negative_prompt = negative, guidance = guidance)
    assert seen == [608, 512, 608, 992, 512]


def _real_diffusers():
    """The installed diffusers. conftest's ``healthy_diffusers`` stand-in imports too, but has no classes to build."""
    required = os.environ.get("UNSLOTH_TINY_Z_IMAGE_REQUIRE") == "1"
    try:
        import diffusers
    except ImportError:
        if required:
            raise
        pytest.skip("diffusers is not installed")
    if diffusers.__spec__ is None:
        assert not required, "diffusers is not installed, only its stand-in"
        pytest.skip("diffusers is not installed, only its stand-in")
    return diffusers


def _save_tiny_z_image(tmp_path):
    torch = pytest.importorskip("torch")
    diffusers = _real_diffusers()
    if torch.cuda.is_available() or torch.backends.mps.is_available():
        pytest.skip(reason = "the tiny pipeline compares token ids on the CPU path only")
    from transformers import Qwen3Config, Qwen3Model

    with torch.random.fork_rng(devices = []), torch.no_grad():
        torch.manual_seed(42)
        transformer = diffusers.ZImageTransformer2DModel(
            all_patch_size = (2,),
            all_f_patch_size = (1,),
            in_channels = 16,
            dim = 32,
            n_layers = 2,
            n_refiner_layers = 1,
            n_heads = 2,
            n_kv_heads = 2,
            cap_feat_dim = 16,
            axes_dims = [8, 4, 4],
            axes_lens = [1536, 512, 512],
        )
        transformer.x_pad_token.fill_(1)
        transformer.cap_pad_token.fill_(1)
        vae = diffusers.AutoencoderKL(
            down_block_types = ["DownEncoderBlock2D"] * 4,
            up_block_types = ["UpDecoderBlock2D"] * 4,
            block_out_channels = [32] * 4,
            latent_channels = 16,
            shift_factor = 0.1159,
            scaling_factor = 0.3611,
        )
        encoder = Qwen3Model(
            Qwen3Config(
                hidden_size = 16,
                intermediate_size = 16,
                num_hidden_layers = 2,
                num_attention_heads = 2,
                num_key_value_heads = 2,
                head_dim = 8,
                vocab_size = 4,
                max_position_embeddings = 2048,
            )
        )
        root = tmp_path / "Z-Image-Turbo"
        diffusers.ZImagePipeline(
            diffusers.FlowMatchEulerDiscreteScheduler(), vae, encoder, _tokenizer(), transformer
        ).save_pretrained(root)

    return root


def test_backend_encodes_the_end_of_a_long_prompt(tmp_path):
    from core.inference.diffusion import DiffusionBackend

    root = _save_tiny_z_image(tmp_path)
    backend = DiffusionBackend()
    backend.load_pipeline(repo_id = str(root), family_override = "z-image", local_files_only = True)
    seen = []

    def observe(_module, _args, kwargs):
        seen.append(kwargs["input_ids"][0].tolist())

    try:
        with backend._state.pipe.text_encoder.register_forward_pre_hook(observe, with_kwargs = True):
            size = {"width": 256, "height": 256, "steps": 2, "guidance": 0.0}
            for prompt in ("blue " * 520 + "red", "blue " * 520 + "blue", "blue"):
                backend.generate(prompt = prompt, seed = 98, **size)
            several = ["red", "red " * 600]
            backend.generate(prompt = several[0], prompts = several, seeds = [98, 98], **size)
    finally:
        backend.unload()
    assert [len(row) for row in seen] == [544, 544, 512, 512, 608]
    assert [row[521] for row in seen[:2]] == [3, 2]
