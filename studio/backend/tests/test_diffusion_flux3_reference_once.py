# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A multi-image FLUX.3 edit VAE-encodes its references once per request (the engine runs one modular call per
image), and every image is bit-identical to today's. Tiny random FLUX.3, CPU fp32."""

import contextlib

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
transformers = pytest.importorskip("transformers")

from core.inference import diffusion_flux3 as f3  # noqa: E402

if not f3.flux3_available():
    pytest.skip("this diffusers build has no FLUX.3", allow_module_level = True)

REPO = "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration"
try:
    from huggingface_hub import constants as _hub_constants
    _HUB_CACHE = _hub_constants.HF_HUB_CACHE
except Exception:  # noqa: BLE001 - no hub: the fixtures skip
    _HUB_CACHE = None
SIZE = 64
STEPS = 2
SEEDS = [11, 22, 33, 44]


def _tiny_pipe(distilled: bool):
    from huggingface_hub import snapshot_download
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
    from diffusers.models.transformers.transformer_flux3 import Flux3Transformer2DModel

    try:
        path = snapshot_download(REPO, local_files_only = True, cache_dir = _HUB_CACHE)
    except Exception as exc:  # noqa: BLE001 - LocalEntryNotFoundError and friends
        pytest.skip(f"{REPO} not in the Hub cache: {exc}")
    torch.manual_seed(0)
    config = transformers.Qwen3VLConfig.from_pretrained(path)
    config.text_config.num_hidden_layers = 32
    text_encoder = transformers.Qwen3VLForConditionalGeneration(config).eval()
    processor = transformers.AutoProcessor.from_pretrained(path)
    transformer = Flux3Transformer2DModel(
        in_channels = 128,
        cond_in_channels = 128,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 32,
        num_attention_heads = 2,
        joint_attention_dim = 8 * config.text_config.hidden_size,
        timestep_channels = 16,
        axes_dims_rope = (8, 8, 8, 8),
        flow_map = distilled,
    ).eval()
    vae = AutoencoderKLFlux2(
        block_out_channels = (32, 32, 32, 32),
        layers_per_block = 1,
        norm_num_groups = 8,
        latent_channels = 32,
    ).eval()
    pipe = f3.flux3_pipeline_class()(
        transformer = transformer,
        vae = vae,
        text_encoder = text_encoder,
        tokenizer = processor,
        scheduler = FlowMatchEulerDiscreteScheduler(),
        blocks_class_name = f3.FLUX3_DISTILLED_BLOCKS if distilled else f3.FLUX3_BASE_BLOCKS,
    )
    pipe.set_progress_bar_config(disable = True)
    encodes: list = []
    vae.encoder.register_forward_pre_hook(lambda _m, args: encodes.append(tuple(args[0].shape)))
    pipe._test_encodes = encodes
    return pipe


@pytest.fixture(scope = "module")
def distilled():
    return _tiny_pipe(True)


@pytest.fixture(scope = "module")
def base():
    return _tiny_pipe(False)


def _reference(seed: int = 0, size: tuple = (80, 72)) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype = np.uint8))


def _scope():
    # Before the fix there is no scope: the request runs as it always did.
    scope = getattr(f3, "flux3_reference_scope", None)
    return scope() if scope is not None else contextlib.nullcontext()


def _render(pipe, seeds, image, **kwargs):
    if not pipe.is_distilled:
        kwargs.setdefault("guidance_scale", 3.0)
        kwargs.setdefault("negative_prompt", "")
    out = pipe(
        prompt = "make it blue",
        image = image,
        generator = [torch.Generator().manual_seed(s) for s in seeds],
        height = SIZE,
        width = SIZE,
        num_inference_steps = STEPS,
        output_type = "np",
        **kwargs,
    )
    return [np.asarray(img) for img in out.images]


def _engine_request(
    pipe,
    image,
    seeds = SEEDS,
    scoped = True,
    **kwargs,
):
    """What ``DiffusionBackend.generate`` does for a FLUX.3 request: one modular call per image (one chunk each),
    the same reference objects in every call."""
    pipe._test_encodes.clear()
    with _scope() if scoped else contextlib.nullcontext():
        images = [_render(pipe, [seed], image, **kwargs)[0] for seed in seeds]
    return images, list(pipe._test_encodes)


@pytest.mark.parametrize("variant", ["distilled", "base"])
def test_request_encodes_one_reference_once(variant, request):
    pipe = request.getfixturevalue(variant)
    ref = _reference()
    stock, stock_encodes = _engine_request(pipe, ref, scoped = False)
    assert len(stock_encodes) == len(SEEDS)
    reused, encodes = _engine_request(pipe, ref)
    assert len(encodes) == 1
    for a, b in zip(stock, reused):
        assert np.array_equal(a, b)


def test_request_encodes_every_reference_once(distilled):
    refs = [_reference(1), _reference(2, (64, 96))]
    stock, stock_encodes = _engine_request(distilled, refs, scoped = False)
    assert len(stock_encodes) == 2 * len(SEEDS)
    reused, encodes = _engine_request(distilled, refs)
    assert encodes == stock_encodes[:2]
    for a, b in zip(stock, reused):
        assert np.array_equal(a, b)


def test_single_image_request_is_unchanged(distilled):
    ref = _reference(3)
    stock, stock_encodes = _engine_request(distilled, ref, seeds = [7], scoped = False)
    reused, encodes = _engine_request(distilled, ref, seeds = [7])
    assert len(stock_encodes) == len(encodes) == 1
    assert np.array_equal(stock[0], reused[0])


def test_one_call_rendering_rows_alone_encodes_once(distilled, monkeypatch):
    # rows the call cannot batch render one modular call each, inside one pipeline call
    monkeypatch.setenv(f3.BATCH_ROWS_ENV, "0")
    ref = _reference(4)
    distilled._test_encodes.clear()
    images = _render(distilled, SEEDS[:3], ref)
    assert len(distilled._test_encodes) == 1
    solo, _ = _engine_request(distilled, ref, seeds = SEEDS[:3], scoped = False)
    for a, b in zip(images, solo):
        assert np.array_equal(a, b)


def test_another_reference_is_encoded_again(distilled):
    a, b = _reference(5), _reference(6)
    distilled._test_encodes.clear()
    with _scope():
        out_a = _render(distilled, [1], a)[0]
        out_b = _render(distilled, [1], b)[0]
        out_a2 = _render(distilled, [1], a)[0]
    assert len(distilled._test_encodes) == 2
    assert np.array_equal(out_a, out_a2)
    assert np.array_equal(out_b, _engine_request(distilled, b, seeds = [1], scoped = False)[0][0])


def test_a_vae_change_mid_request_encodes_again(distilled, monkeypatch):
    ref = _reference(7)
    vae = distilled.vae
    # tiling runs the encoder once per tile: count whole encodes
    calls: list = []
    stock = type(vae).encode

    def counted(self, *args, **kwargs):
        calls.append(1)
        return stock(self, *args, **kwargs)

    monkeypatch.setattr(type(vae), "encode", counted)
    try:
        with _scope():
            _render(distilled, [1], ref)
            vae.enable_tiling()
            _render(distilled, [2], ref)
            with torch.no_grad():
                vae.bn.running_mean.add_(0.5)
            moved = _render(distilled, [3], ref)[0]
            _render(distilled, [4], ref)
        assert len(calls) == 3
        assert np.array_equal(moved, _engine_request(distilled, ref, seeds = [3], scoped = False)[0][0])
    finally:
        vae.disable_tiling()
        with torch.no_grad():
            vae.bn.running_mean.sub_(0.5)


def test_scope_ends_with_the_request(distilled):
    ref = _reference(8)
    _engine_request(distilled, ref, seeds = [1, 2])
    distilled._test_encodes.clear()
    _render(distilled, [1], ref)
    assert len(distilled._test_encodes) == 1


def test_kill_switch_encodes_every_call(distilled, monkeypatch):
    monkeypatch.setenv(
        getattr(f3, "REFERENCE_REUSE_ENV", "UNSLOTH_DIFFUSION_FLUX3_REFERENCE_REUSE"), "0"
    )
    _, encodes = _engine_request(distilled, _reference(9), seeds = [1, 2, 3])
    assert len(encodes) == 3


def test_text_to_image_encodes_nothing(distilled):
    distilled._test_encodes.clear()
    with _scope():
        _render(distilled, [1, 2], None)
    assert distilled._test_encodes == []


def test_scope_reaches_the_render_thread(distilled, monkeypatch):
    # the engine opens the scope on its own thread; each chunk's pipeline call runs on the render thread
    from core.inference import diffusion_render_thread as render_thread

    monkeypatch.setattr(render_thread, "enabled", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)
    ref = _reference(10)
    distilled._test_encodes.clear()
    with _scope():
        out = [
            render_thread.run("diffusion", lambda s = s: _render(distilled, [s], ref)[0])
            for s in (1, 2)
        ]
    assert len(distilled._test_encodes) == 1
    stock, _ = _engine_request(distilled, ref, seeds = [1, 2], scoped = False)
    for a, b in zip(stock, out):
        assert np.array_equal(a, b)


def test_grad_enabled_caller_still_reuses(distilled):
    ref = _reference(11)
    distilled._test_encodes.clear()
    with torch.enable_grad(), _scope():
        for s in (1, 2):
            _render(distilled, [s], ref)
    assert len(distilled._test_encodes) == 1
