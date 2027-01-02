# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import numpy as np
import pytest
from PIL import Image, ImageDraw

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from core.inference import diffusion_flux3 as f3  # noqa: E402
from core.inference import diffusion_flux3_redraw as redraw_mod  # noqa: E402

if not f3.flux3_available():
    pytest.skip("this diffusers build has no FLUX.3", allow_module_level = True)

from test_diffusion_backend import fake_runtime  # noqa: E402, F401
from test_diffusion_flux3_reference_once import _reference, _tiny_pipe  # noqa: E402

W, H, STEPS = 96, 64, 8


@pytest.fixture(scope = "module")
def distilled():
    return _tiny_pipe(True)


@pytest.fixture(scope = "module")
def base():
    return _tiny_pipe(False)


def _mask(*box):
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).rectangle(box, fill = 255)
    return mask


def _draw(
    pipe,
    seeds = (5,),
    image = None,
    **kwargs,
):
    if not pipe.is_distilled:
        kwargs.setdefault("guidance_scale", 3.0)
    seen = []
    timesteps = []

    def step(_pipe, _i, t, tensors):
        timesteps.append(float(t))
        seen.append(tensors["latents"].clone())
        return tensors

    out = pipe(
        prompt = "a cup",
        image = image,
        generator = [torch.Generator().manual_seed(s) for s in seeds],
        height = H,
        width = W,
        num_inference_steps = STEPS,
        output_type = kwargs.pop("output_type", "np"),
        callback_on_step_end = step,
        **kwargs,
    )
    return [np.asarray(im) for im in out.images], seen, timesteps


@pytest.mark.parametrize("variant", ["distilled", "base"])
def test_strength_enters_the_schedule_of_create_partway(variant, request):
    pipe = request.getfixturevalue(variant)
    picture = _reference(3, (W, H))
    plain, _, full = _draw(pipe)
    whole, _, _ = _draw(pipe, image = picture, strength = 1.0)
    assert np.array_equal(plain[0], whole[0])
    _, _, part = _draw(pipe, image = picture, strength = 0.5)
    assert part == full[4:]
    again, _, _ = _draw(pipe)
    assert np.array_equal(plain[0], again[0])


@pytest.mark.parametrize("variant", ["distilled", "base"])
def test_inpaint_keeps_the_latents_outside_the_mask(variant, request):
    pipe = request.getfixturevalue(variant)
    picture = _reference(4, (W, H))
    _, seen, _ = _draw(pipe, image = picture, strength = 0.8, mask_image = _mask(33, 17, 46, 30))
    clean = redraw_mod.encode_picture(pipe.modular_pipeline(), picture).flatten(2).transpose(1, 2)
    same = (seen[-1] == clean.to(seen[-1].dtype)).all(-1)[0].reshape(H // 16, W // 16)
    changed = [tuple(x) for x in (~same).nonzero().tolist()]
    assert changed == [(1, 2)]


class _Words(torch.nn.Identity):
    device = torch.device("cpu")
    dtype = torch.float32


@pytest.fixture(scope = "module", params = ["distilled", "base"])
def wordless(request):
    """The real pipeline with a tiny transformer and VAE; no text model, so nothing comes from the Hub."""
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
    from diffusers import Flux3Transformer2DModel

    distilled = request.param == "distilled"
    torch.manual_seed(0)
    transformer = Flux3Transformer2DModel(
        in_channels = 128,
        cond_in_channels = 128,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 32,
        num_attention_heads = 2,
        joint_attention_dim = 64,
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
        text_encoder = _Words(),
        tokenizer = _Words(),
        scheduler = FlowMatchEulerDiscreteScheduler(),
        blocks_class_name = f3.FLUX3_DISTILLED_BLOCKS if distilled else f3.FLUX3_BASE_BLOCKS,
    )
    pipe.set_progress_bar_config(disable = True)
    pipe.encode_prompt = lambda **_kwargs: torch.ones(1, 80, 64)
    return pipe


@pytest.mark.parametrize("size", [(32, 32), (256, 48), (48, 320), (W, H)])
@pytest.mark.parametrize("tool", ["transform", "inpaint", "upscale", "extend"])
def test_a_picture_with_a_side_under_64_pixels_is_redrawn(wordless, tool, size):
    picture, mask = _reference(7, size), Image.new("L", size, 0)
    mask.paste(255, (0, 0, 16, 16))
    fields = {
        "transform": {},
        "inpaint": {"mask_image": mask},
        "upscale": {"upscaling": True},
        "extend": {"extending": True, "mask_image": mask},
    }[tool]
    out = wordless(
        prompt = "a cup",
        image = picture,
        width = size[0],
        height = size[1],
        strength = 0.5,
        num_inference_steps = STEPS,
        generator = torch.Generator().manual_seed(5),
        **fields,
        **({} if wordless.is_distilled else {"guidance_scale": 3.0}),
    )
    assert out.images[0].size == size


@pytest.mark.parametrize("size", [(64, 64), (W, H), (512, 80), (2048, 2048)])
def test_the_picture_is_read_as_the_models_own_processor_reads_it(wordless, size):
    picture = _reference(8, size)
    own, _ = wordless.modular_pipeline().image_processor.preprocess(picture, resize_mode = "fill")
    exact = redraw_mod._image_processor().preprocess(picture, height = size[1], width = size[0])
    assert torch.equal(own, exact)


def test_rows_and_single_images_agree(distilled):
    picture, mask = _reference(5, (W, H)), _mask(16, 16, 60, 40)
    both, _, _ = _draw(distilled, (1, 2), picture, strength = 0.8, mask_image = mask)
    for seed, got in zip((1, 2), both):
        alone, _, _ = _draw(distilled, (seed,), picture, strength = 0.8, mask_image = mask)
        assert np.abs(got - alone[0]).max() < 1e-3


def test_only_masked_changes_nothing_outside_its_box(distilled):
    picture, mask = _reference(6, (W, H)), _mask(40, 20, 55, 35)
    out, _, _ = _draw(
        distilled,
        image = picture,
        strength = 1.0,
        mask_image = mask,
        padding_mask_crop = 8,
        output_type = "pil",
    )
    moved = np.abs(out[0].astype(int) - np.asarray(picture)).max(-1) > 0
    assert out[0].shape == (H, W, 3)
    left, top, right, bottom = redraw_mod.Flux3Redraw(
        picture, strength = 1.0, mask = mask, padding = 8
    ).box
    assert moved[24:32, 44:52].any()
    moved[top:bottom, left:right] = False
    assert (right - left, bottom - top) != (W, H) and not moved.any()


def test_thin_and_blurred_marks_are_redrawn():
    line = _mask(20, 0, 20, H)
    assert redraw_mod.mask_tokens(line).sum(0).tolist() == [0, 4, 0, 0, 0, 0]
    faint = line.point(lambda v: 40 if v else 0)
    assert redraw_mod.mask_tokens(faint).sum() == 4


def test_upscale_starts_lower_than_transform():
    picture = _reference(7, (W, H))
    low = redraw_mod.Flux3Redraw(picture, strength = 0.35, upscaling = True).sigmas(16, 16.0)
    usual = redraw_mod.Flux3Redraw(picture, strength = 0.35).sigmas(16, 16.0)
    assert usual[0] == pytest.approx(5 / 16) or usual[0] == pytest.approx(6 / 16)
    assert low[0] < 0.1 and len(low) >= 1


class _Flux3Call:
    def __init__(self):
        self.scheduler = None
        self.calls = []

    def __call__(
        self,
        prompt = None,
        image = None,
        height = None,
        width = None,
        num_inference_steps = 16,
        generator = None,
        num_images_per_prompt = 1,
        callback_on_step_end = None,
        strength = None,
        mask_image = None,
        padding_mask_crop = None,
        upscaling = False,
        extending = False,
    ):
        from types import SimpleNamespace
        self.calls.append(
            dict(
                prompt = prompt,
                size = (width, height),
                steps = num_inference_steps,
                strength = strength,
                mask = mask_image is not None,
                crop = padding_mask_crop,
                upscaling = upscaling,
                extending = extending,
            )
        )
        return SimpleNamespace(images = [Image.new("RGB", (width, height), "red")])


@pytest.fixture
def flux3_backend(fake_runtime, tmp_path):
    from core.inference.diffusion_families import detect_family
    from test_diffusion_backend import _loaded_backend

    backend = _loaded_backend(tmp_path)
    object.__setattr__(backend._state, "family", detect_family("", override = "flux.3-klein"))
    object.__setattr__(backend._state, "pipe", _Flux3Call())
    return backend


def _b64(image):
    import base64
    import io

    buf = io.BytesIO()
    image.save(buf, format = "PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.mark.parametrize(
    "fields, workflow, sent",
    [
        (dict(strength = 0.6), "img2img", dict(strength = 0.6, mask = False, upscaling = False)),
        (dict(mask = True, strength = 0.8), "inpaint", dict(strength = 0.8, mask = True, crop = None)),
        (dict(mask = True), "inpaint", dict(strength = 0.8, extending = False)),
        (dict(mask = True, extending = True, strength = 1.0), "inpaint", dict(extending = True)),
        (dict(mask = True, inpaint_only_masked = True), "inpaint", dict(crop = 32)),
        (dict(upscale = 2.0), "upscale", dict(strength = 0.35, upscaling = True, size = (192, 128))),
        (dict(), "reference", dict(strength = None, mask = False)),
        (dict(workflow = "edit"), "edit", dict(strength = None, mask = False)),
        (dict(extra = True, strength = 0.6), "reference", dict(strength = None)),
    ],
)
def test_each_tool_runs_on_the_loaded_pipeline(flux3_backend, fields, workflow, sent):
    fields = dict(fields)
    if fields.pop("mask", False):
        fields["mask_image"] = _b64(_mask(16, 16, 60, 40))
    if fields.pop("extra", False):
        fields["reference_images"] = [_b64(_reference(9, (W, H)))]
    out = flux3_backend.generate(
        prompt = "a cup", steps = 16, seed = 5, init_image = _b64(_reference(8, (W, H))), **fields
    )
    assert out["workflow"] == workflow
    call = flux3_backend._state.pipe.calls[-1]
    assert {k: call[k] for k in sent} == sent
    assert call["prompt"] in ("a cup", ["a cup"])
    assert redraw_mod.EXTEND_TASK.rstrip(" .") not in repr(
        {k: v for k, v in out.items() if k != "images"}
    )


@pytest.mark.parametrize("family", ["flux.3-klein", "flux.3-klein-base"])
def test_the_loaded_model_offers_what_the_model_list_promises(flux3_backend, family, monkeypatch):
    from core.inference import diffusion_engine_router as router
    from core.inference.diffusion import possible_workflows
    from core.inference.diffusion_families import detect_family

    fam = detect_family("", override = family)
    object.__setattr__(flux3_backend._state, "family", fam)
    status = flux3_backend.status()
    monkeypatch.setattr(router, "host_runs_gguf_native_only", lambda: False)
    for repo in (fam.base_repo, f"unsloth/{fam.base_repo.split('/')[-1]}-GGUF"):
        assert set(possible_workflows(repo)) == set(status["workflows"])
    assert {"img2img", "inpaint", "outpaint", "upscale"} < set(status["workflows"])
    assert status["supports_inpaint_only_masked"] is True
    monkeypatch.setattr(router, "host_runs_gguf_native_only", lambda: True)
    assert ("inpaint" in possible_workflows(fam.base_repo)) is fam.sd_cpp_init_image


@pytest.mark.parametrize("only_native", [True, False])
def test_the_model_list_promises_no_reference_that_the_native_engine_lacks(
    monkeypatch, only_native
):
    from core.inference import diffusion_engine_router as router
    from core.inference.diffusion import possible_workflows

    monkeypatch.setattr(router, "host_runs_gguf_native_only", lambda: only_native)
    klein_2 = possible_workflows("unsloth/FLUX.2-klein-4B-GGUF")
    assert "txt2img" in klein_2 and ("reference" in klein_2) is not only_native
    for repo in ("unsloth/flux-3-image-klein-GGUF", "unsloth/Qwen-Image-2.1-GGUF"):
        assert {"edit", "reference"} < set(possible_workflows(repo))


def test_only_extend_shows_the_picture_as_a_reference(distilled, monkeypatch):
    picture, mask = _reference(9, (W, H)), _mask(64, 0, W, H)
    seen = []
    usual = redraw_mod.Flux3Redraw.reference

    def reference(self):
        seen.append(usual(self))
        return seen[-1]

    monkeypatch.setattr(redraw_mod.Flux3Redraw, "reference", reference)
    drawn, _, _ = _draw(distilled, image = picture, strength = 1.0, mask_image = mask)
    extended, _, _ = _draw(distilled, image = picture, strength = 1.0, mask_image = mask, extending = True)
    _draw(distilled, image = picture, strength = 0.35, upscaling = True)
    assert [im and im.size for im in seen] == [None, (64, 64), None]
    assert not np.array_equal(drawn[0], extended[0])


def test_extend_tells_the_model_its_task_and_keeps_the_users_words(distilled, monkeypatch):
    picture, mask = _reference(9, (W, H)), _mask(64, 0, W, H)
    asked = []
    encode = type(distilled).encode_prompt

    def encode_prompt(
        self,
        prompt = None,
        **kwargs,
    ):
        asked.append(prompt)
        return encode(self, prompt = prompt, **kwargs)

    monkeypatch.setattr(type(distilled), "encode_prompt", encode_prompt)
    common = dict(image = picture, strength = 1.0, mask_image = mask)
    _draw(distilled, **common, extending = True)
    _draw(distilled, **common)
    words = (
        "Replace the streaks at the edges with a natural continuation of the scene, as if the camera "
        "had seen more of it, and show there: a cup."
    )
    assert asked in ([words, "a cup"], [[words], ["a cup"]])


def test_the_memory_guard_prices_the_reference_a_redraw_has():
    from core.inference import diffusion as d
    from core.inference.diffusion_families import detect_family

    fam = detect_family("", override = "flux.3-klein")
    seen = ((1536, 1024), 1536, 1024)
    price = lambda extending: d._guard_condition_pixels(
        fam, True, 0, None, None, seen, redraw_mod.reference_pixels(1536, 1024, extending)
    )
    assert price(False) == 0
    assert price(True) == int(768 * 512 * fam.condition_pixel_weight)
    assert price(True) < d._guard_condition_pixels(fam, True, 0, None, None, seen)
    assert (
        d._flux3_guard_denoise_mib(fam, None, None, True, 0, 1536, 1024, 1, source_pixels = 0) is None
    )


def test_an_only_masked_render_goes_back_in_the_colours_around_it():
    from core.inference.diffusion_mask import redraw_in_box

    source = Image.new("RGB", (256, 192), (90, 120, 150))
    mask = Image.new("L", source.size, 0)
    ImageDraw.Draw(mask).ellipse((96, 64, 160, 128), fill = 255)
    drawn = Image.new("RGB", source.size, (108, 120, 150))
    ImageDraw.Draw(drawn).ellipse((112, 80, 144, 112), fill = (20, 200, 30))
    out = np.asarray(redraw_in_box(drawn, source, mask, (64, 32, 192, 160))).astype(int)
    was = np.asarray(source).astype(int)
    far = np.ones(was.shape[:2], bool)
    far[32:160, 64:192] = False
    assert (out[far] == was[far]).all()
    assert out[96, 128, 1] - out[96, 128, 0] > 100
    beside = out[96, 98:104]
    assert np.abs(beside - was[0, 0]).max() <= 6
