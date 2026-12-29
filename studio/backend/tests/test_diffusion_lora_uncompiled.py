# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A real LoRA file on a real compiled denoiser: the picture of a fresh model with it, and back."""

from __future__ import annotations

import threading
import types

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("peft")

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_bg_compile as bg  # noqa: E402
from core.inference import diffusion_lora_uncompiled as lu  # noqa: E402
from core.inference import diffusion_speed as dspeed  # noqa: E402
from core.inference import diffusion_step_skip as skip  # noqa: E402


def _unet_pipe():
    torch.manual_seed(0)
    unet = diffusers.UNet2DConditionModel(
        sample_size = 8,
        in_channels = 4,
        out_channels = 4,
        layers_per_block = 1,
        block_out_channels = (32, 64),
        down_block_types = ("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types = ("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim = 24,
        attention_head_dim = 8,
        norm_num_groups = 8,
    ).eval()
    vae = diffusers.AutoencoderKL(
        block_out_channels = (32,), layers_per_block = 1, latent_channels = 4, norm_num_groups = 8
    ).eval()
    pipe = diffusers.StableDiffusionPipeline(
        vae, None, None, unet, None, None, None, requires_safety_checker = False
    )

    def draw():
        g = torch.Generator().manual_seed(1)
        latents = unet(
            torch.randn(1, 4, 8, 8, generator = g),
            torch.tensor([10]),
            torch.randn(1, 3, 24, generator = g),
        ).sample
        return vae.decode(latents).sample

    return pipe, unet, "sdxl", draw


def _flux_pipe():
    torch.manual_seed(0)
    dit = diffusers.FluxTransformer2DModel(
        patch_size = 1,
        in_channels = 4,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 16,
        num_attention_heads = 2,
        joint_attention_dim = 32,
        pooled_projection_dim = 32,
        axes_dims_rope = [4, 4, 8],
    ).eval()
    pipe = diffusers.FluxPipeline(None, None, None, None, None, None, dit)

    def draw():
        g = torch.Generator().manual_seed(1)
        return dit(
            hidden_states = torch.randn(1, 16, 4, generator = g),
            encoder_hidden_states = torch.randn(1, 8, 32, generator = g),
            pooled_projections = torch.randn(1, 32, generator = g),
            timestep = torch.tensor([0.5]),
            img_ids = torch.zeros(16, 3),
            txt_ids = torch.zeros(8, 3),
        ).sample

    return pipe, dit, "flux.1", draw


_BUILD = {"unet": _unet_pipe, "flux": _flux_pipe}


def _lora_file(kind, folder) -> str:
    from safetensors.torch import save_file

    prefix = "unet" if kind == "unet" else "transformer"
    module = _BUILD[kind]()[1]
    g = torch.Generator().manual_seed(2)
    tensors = {}
    for name, part in module.named_modules():
        if name.endswith(("attn1.to_q", "attn1.to_v", "attn2.to_k", "attn.to_q", "attn.to_v")):
            tensors[f"{prefix}.{name}.lora_A.weight"] = torch.randn(
                2, part.in_features, generator = g
            )
            tensors[f"{prefix}.{name}.lora_B.weight"] = torch.randn(
                part.out_features, 2, generator = g
            )
    assert tensors
    path = str(folder / f"{kind}.safetensors")
    save_file(tensors, path)
    return path


def _state(pipe, family, **over):
    values = dict(
        pipe = pipe,
        family = types.SimpleNamespace(name = family),
        repo_id = "r",
        base_repo = "b",
        device = "cpu",
        dtype = "float32",
        cpu_offload = False,
        kind = "pipeline",
        speed_mode = "default",
        resolved = {"speed_mode": {"value": "default", "reason": "requested"}},
    )
    return D._LoadState(**{**values, **over})


@pytest.mark.parametrize("fuse", [False, True])
@pytest.mark.parametrize("kind", ["unet", "flux"])
def test_the_lora_picture_is_the_one_of_a_model_never_compiled(kind, fuse, tmp_path, monkeypatch):
    path = _lora_file(kind, tmp_path)
    monkeypatch.setattr(
        D.DiffusionBackend, "_resolve_lora_set", lambda self, specs, **kw: (("style", path, 0.8),)
    )
    # Fused projections multiply Q, K and V at once, which may round differently on a CPU.
    exact = 0.0 if not fuse else 1e-5
    backend, cancel = D.DiffusionBackend(), threading.Event()
    with torch.no_grad():
        fresh_pipe, _module, family, fresh = _BUILD[kind]()
        plain = fresh()
        backend._apply_loras(_state(fresh_pipe, family), [("style", 0.8)], cancel)
        with_lora = fresh()
        assert not torch.allclose(with_lora, plain, atol = 1e-3)

        pipe, module, family, draw = _BUILD[kind]()
        if fuse:
            assert dspeed._fuse_qkv(pipe, None) is True
        torch._dynamo.reset()
        ran: list = []
        graphs: list = []

        def count(graph, _inputs):
            graphs.append(1)
            return lambda *args: ran.append(1) or graph.forward(*args)

        module.compile(backend = count)
        state = _state(
            pipe, family, speed_optims = ("compiled", "tf32") + (("fused_qkv",) if fuse else ())
        )
        compiled = draw()
        torch.testing.assert_close(compiled, plain, atol = exact, rtol = 0)

        def eager():
            token = bg._FORCE_EAGER.set(True)
            restore = bg.gate_compiled_eager([module])
            try:
                return draw()
            finally:
                restore()
                bg._FORCE_EAGER.reset(token)

        built = len(graphs)
        for _turn in range(2):
            lu.pause(state, D.logger)
            assert lu.paused(state) and not lu.compiled(state)
            assert state.speed_optims == ("tf32",)
            parts = [*module.modules(), *(pipe.vae.modules() if pipe.vae is not None else ())]
            assert not any("Fused" in type(getattr(m, "processor", None)).__name__ for m in parts)
            backend._apply_loras(state, [("style", 0.8)], cancel)
            assert torch.equal(eager(), with_lora)
            backend._apply_loras(state, None, cancel)
            assert not any(lu.resume(state, None, D.logger).values())
            assert lu.compiled(state) and not lu.paused(state)
            assert state.resolved["speed_mode"]["reason"] == "requested"
            ran.clear()
            assert torch.equal(draw(), compiled)
            assert ran and len(graphs) == built
    torch._dynamo.reset()


def test_the_static_skip_of_auto_waits_and_a_requested_one_stays():
    for auto in (True, False):
        pipe, module, family, _draw = _flux_pipe()
        settings = {**skip.static_skip_settings({}), "auto": auto}
        assert skip.install_static_step_skip(pipe, settings = settings) == lu.TC_STATIC
        layer = skip._find(pipe)
        entry = {"value": lu.TC_STATIC, "reason": "every 2"}
        state = _state(
            pipe,
            family,
            speed_optims = ("compiled",),
            transformer_cache = lu.TC_STATIC,
            resolved = {"transformer_cache": dict(entry)},
        )
        lu.pause(state, D.logger)
        assert layer.armed is not auto
        assert (state.transformer_cache is None) is auto
        assert (state.resolved["transformer_cache"]["value"] == "off") is auto
        lu.resume(state, None, D.logger)
        assert layer.armed is True and state.transformer_cache == lu.TC_STATIC
        assert state.resolved["transformer_cache"] == entry


def test_a_background_compile_ends_before_the_lora_and_is_armed_again_after():
    pipe, _module, family, _draw = _flux_pipe()
    closed: list = []
    job = types.SimpleNamespace(close = lambda: closed.append(1))
    state = _state(pipe, family, speed_optims = ("compiled",), bg_compile = job)
    lu.pause(state, D.logger)
    assert closed == [1] and state.bg_compile is None
    assert lu.resume(state, None, D.logger)["background"] is True


def test_the_status_names_only_what_came_back(monkeypatch):
    pipe, _module, family, _draw = _flux_pipe()
    padded: list = []
    monkeypatch.setattr(lu, "_fuse_qkv", lambda pipe, logger: False)
    monkeypatch.setattr(lu, "_pad_rocm_weights", lambda *a, **kw: padded.append(kw["rearm"]))
    state = _state(pipe, family, speed_optims = ("compiled", "fused_qkv", "rocm_weight_pitch"))
    lu.pause(state, D.logger)
    lu.resume(state, None, D.logger)
    assert set(state.speed_optims) == {"compiled", "rocm_weight_pitch"} and padded == [True]
