# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers", minversion = "0.42")
pytest.importorskip("transformers")

_TESTS = str(Path(__file__).resolve().parent)
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

from core.inference import diffusion as d, diffusion_families, stop_pacing  # noqa: E402

STEPS = 2


@pytest.fixture(autouse = True)
def _few_threads(monkeypatch):
    from core.inference import diffusion_attention

    # real probe answers would leak into the fake-torch tests of a later file
    monkeypatch.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
    threads = torch.get_num_threads()
    torch.set_num_threads(min(2, threads))
    yield
    torch.set_num_threads(threads)


def _png(color):
    out = io.BytesIO()
    Image.new("RGB", (256, 256), color).save(out, format = "PNG")
    return base64.b64encode(out.getvalue()).decode()


def _qwen21():
    from core.inference import diffusion_qwenimage21_te as te
    from test_diffusion_cache_root_change_offline import _tiny_qwen21

    pipe = _tiny_qwen21()
    # lift the fixture's 64x64 pixel cap so the 256 px test images keep their size
    pipe.processor.image_processor.size = {"shortest_edge": 1024, "longest_edge": 2048**2}
    specials = ["image_pad", "video_pad", "vision_start", "vision_end", "im_start", "im_end"]
    pipe.processor.tokenizer.add_special_tokens(
        {"additional_special_tokens": [f"<|{name}|>" for name in specials]}
    )
    for config in (pipe.text_encoder.config, pipe.text_encoder.model.config):
        config.image_token_id, config.video_token_id = 2, 3
        config.vision_start_token_id, config.vision_end_token_id = 4, 5
    te.skip_text_encoder_kv_cache(pipe)
    te.select_final_hidden_state(pipe)
    return pipe


def _flux3():
    from test_diffusion_flux3_reference_once import _tiny_pipe
    return _tiny_pipe(True)


def _ideogram46():
    from test_diffusion_ideogram4_6 import (
        _require_diffusers,
        _require_qwen3_vl,
        _tiny_pipeline,
        _vendored,
    )

    _require_diffusers()
    _require_qwen3_vl()
    transformer, pipeline = _vendored()
    return _tiny_pipeline(pipeline, transformer)


def _flux2_klein():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from test_diffusion_ideogram4_6 import _qwen_tokenizer

    torch.manual_seed(0)
    transformer = diffusers.Flux2Transformer2DModel(
        patch_size = 1,
        in_channels = 128,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 16,
        num_attention_heads = 2,
        joint_attention_dim = 48,
        timestep_guidance_channels = 32,
        axes_dims_rope = (4, 4, 4, 4),
        guidance_embeds = False,
    )
    vae = diffusers.AutoencoderKLFlux2(
        block_out_channels = (8, 8, 8, 8), layers_per_block = 1, norm_num_groups = 4
    )
    text_encoder = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 28,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 8,
            vocab_size = 64,
        )
    )
    tokenizer = _qwen_tokenizer()
    tokenizer.pad_token = "<unk>"
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    return diffusers.Flux2KleinPipeline(
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(),
        vae = vae.eval(),
        text_encoder = text_encoder.eval(),
        tokenizer = tokenizer,
        transformer = transformer.eval(),
    )


FAMILIES = {
    "qwen-image-2.1": _qwen21,
    "flux.2-klein": _flux2_klein,
    "flux.3-klein": _flux3,
    "ideogram-4.6": _ideogram46,
}


@pytest.fixture(scope = "module", params = sorted(FAMILIES))
def tiny(request):
    pipe = FAMILIES[request.param]()
    pipe.set_progress_bar_config(disable = True)
    return request.param, pipe


def _backend(name, pipe):
    family = next(f for f in diffusion_families._FAMILIES if f.name == name)
    backend = d.DiffusionBackend()
    backend._state = d._LoadState(
        pipe = pipe,
        family = family,
        repo_id = family.base_repo,
        base_repo = family.base_repo,
        device = "cpu",
        dtype = "float32",
        cpu_offload = False,
        kind = "pipeline",
    )
    return backend


@pytest.mark.parametrize(
    ("where", "enabled"),
    [
        ("prompt", True),
        ("first reference", True),
        ("last reference", True),
        ("last step", True),
        ("first reference", False),
    ],
)
def test_stopped_edit_ends_before_the_next_part(monkeypatch, tiny, where, enabled):
    monkeypatch.delenv("UNSLOTH_IMAGE_STOP", raising = False)
    if not enabled:
        monkeypatch.setenv("UNSLOTH_IMAGE_STOP", "0")
    monkeypatch.setenv("UNSLOTH_REFERENCE_VAE_CACHE", "0")
    name, pipe = tiny
    backend = _backend(name, pipe)
    calls, stop = [], []
    stop_at = {
        "prompt": ("prompt", 1),
        "first reference": ("reference", 1),
        "last reference": ("reference", 3),
        "last step": ("step", STEPS),
    }[where]

    def edit():
        calls.clear()
        return backend.generate(
            prompt = "make it blue",
            width = 256,
            height = 256,
            steps = STEPS,
            guidance = 1.0,
            seeds = [70],
            workflow = "reference" if name == "flux.2-klein" else "edit",
            init_image = _png("red"),
            reference_images = [_png("blue"), _png("green")],
        )["images"][0]

    def observe(part):
        def before(_module, _args):
            calls.append(part)
            if stop and (part, calls.count(part)) == stop_at:
                assert backend.cancel_generate()
                stop.clear()

        return before

    language = getattr(pipe.text_encoder, "model", pipe.text_encoder)
    language = getattr(language, "language_model", language)
    handles = []
    for part, module in (
        ("prompt", language.layers[0]),
        ("reference", pipe.vae.encoder),
        (
            "step",
            pipe.transformer.single_transformer_blocks[0]
            if name == "flux.3-klein"
            else pipe.transformer,
        ),
        ("decode", pipe.vae.decoder),
    ):
        handles.append(module.register_forward_pre_hook(observe(part)))
    try:
        expected = edit().tobytes()
        full = list(calls)
        assert [c for c in full if c != "prompt"] == ["reference"] * 3 + ["step"] * STEPS + [
            "decode"
        ]
        hooks, decode = len(pipe.vae.encoder._forward_pre_hooks), vars(pipe.vae).get("decode")

        stop.append(1)
        with pytest.raises(RuntimeError) as error:
            edit()
        assert str(error.value) == d.DIFFUSION_CANCELLED_MSG
        if enabled:
            last = [i for i, part in enumerate(full) if part == stop_at[0]][stop_at[1] - 1]
            done = [part for part in full[: last + 1] if part != "prompt"]
            assert [part for part in calls if part != "prompt"] == done
        else:
            assert calls.count("reference") == 3 and "step" in calls
            assert "decode" in calls or name == "flux.3-klein"
        assert len(pipe.vae.encoder._forward_pre_hooks) == hooks
        assert vars(pipe.vae).get("decode") is decode
        assert edit().tobytes() == expected
    finally:
        for handle in handles:
            handle.remove()


def test_stop_of_another_user_in_the_batch_leaves_the_render_running(tiny):
    import threading

    from utils.account_context import AccountContext, bind_account, reset_account

    name, pipe = tiny
    backend = _backend(name, pipe)
    rider, stops = threading.Event(), []

    def edit():
        return backend.generate(
            prompt = "make it blue",
            width = 256,
            height = 256,
            steps = STEPS,
            guidance = 1.0,
            seeds = [71],
            workflow = "reference" if name == "flux.2-klein" else "edit",
            init_image = _png("yellow"),
        )["images"][0]

    expected = edit().tobytes()
    token = bind_account(AccountContext("b" * 32, "bob"))
    try:
        riding = backend.generation_rider(rider)
        riding.__enter__()
    finally:
        reset_account(token)

    def stop(_module, _args):
        stops.append(backend.cancel_generate(expected_account = "b" * 32))

    handles = [
        module.register_forward_pre_hook(stop) for module in (pipe.transformer, pipe.vae.decoder)
    ]
    try:
        assert edit().tobytes() == expected
    finally:
        riding.__exit__(None, None, None)
        for handle in handles:
            handle.remove()
    assert stops and all(stops) and rider.is_set()


def test_scope_frees_offloaded_components_and_restores_the_pipeline():
    import threading

    class Pipe:
        freed = 0
        vae = type("Vae", (), {"encoder": torch.nn.Identity(), "decode": lambda self, z: z})()

        def progress_bar(self, total = None):
            return "bar"

        def maybe_free_model_hooks(self):
            self.freed += 1

    pipe, cancel = Pipe(), threading.Event()
    with stop_pacing.image_stop_scope(pipe, cancel):
        assert pipe.progress_bar(total = 2) == "bar" and pipe.vae.decode(3) == 3
    assert pipe.freed == 0
    x = torch.zeros(1)
    parts = (lambda: pipe.vae.encoder(x), lambda: pipe.progress_bar(), lambda: pipe.vae.decode(x))
    for part in parts:
        cancel.clear()
        with pytest.raises(stop_pacing.StopRequested), stop_pacing.image_stop_scope(pipe, cancel):
            cancel.set()
            part()
    assert pipe.freed == 3
    assert not pipe.vae.encoder._forward_pre_hooks
    assert "progress_bar" not in vars(pipe) and "decode" not in vars(pipe.vae)
