# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Images page sampler choice and the v-prediction markers of single-file SDXL checkpoints."""

from __future__ import annotations

import types

import pytest

diffusers = pytest.importorskip("diffusers")

from core.inference.diffusion_sampler import (
    apply_checkpoint_prediction_type,
    build_scheduler,
    checkpoint_prediction_overrides,
    sampler_label,
    sampler_options,
)
from core.inference.image_gallery import _params_text

# stabilityai/stable-diffusion-xl-base-1.0 scheduler/scheduler_config.json
_SDXL = dict(
    beta_end = 0.012,
    beta_schedule = "scaled_linear",
    beta_start = 0.00085,
    clip_sample = False,
    interpolation_type = "linear",
    num_train_timesteps = 1000,
    prediction_type = "epsilon",
    sample_max_value = 1.0,
    set_alpha_to_one = False,
    skip_prk_steps = True,
    steps_offset = 1,
    timestep_spacing = "leading",
    trained_betas = None,
    use_karras_sigmas = False,
)


def _sdxl(**overrides):
    return diffusers.EulerDiscreteScheduler.from_config({**_SDXL, **overrides})


def test_sdxl_offers_the_popular_samplers():
    options = {o["id"]: o["schedule_types"] for o in sampler_options(_sdxl())}
    assert list(options) == ["default", "euler", "euler_a", "dpmpp_2m", "dpmpp_2m_sde"]
    assert options["dpmpp_2m"] == ["automatic", "uniform", "karras", "exponential"]
    assert options["euler_a"] == ["automatic", "uniform"]


def test_flow_matching_offers_nothing():
    assert sampler_options(diffusers.FlowMatchEulerDiscreteScheduler()) == []
    assert sampler_options(None) == []


def test_flow_configured_dpm_offers_nothing():
    flow_dpm = diffusers.DPMSolverMultistepScheduler(
        use_flow_sigmas = True, prediction_type = "flow_prediction"
    )
    assert sampler_options(flow_dpm) == []


def test_uniform_clears_an_inherited_lu_schedule():
    dpm = diffusers.DPMSolverMultistepScheduler.from_config({**_SDXL, "use_lu_lambdas": True})
    built, _ = build_scheduler(dpm, "dpmpp_2m", "uniform")
    assert built.config.use_lu_lambdas is False
    assert built.config.use_karras_sigmas is False


def test_default_keeps_the_shipped_scheduler():
    assert build_scheduler(_sdxl(), None, None) == (None, None)
    assert build_scheduler(_sdxl(), "default", "automatic") == (None, None)


@pytest.mark.parametrize(
    "sampler, schedule, cls, algorithm, flags",
    [
        ("dpmpp_2m", "automatic", "DPMSolverMultistepScheduler", "dpmsolver++", "karras"),
        ("dpmpp_2m_sde", None, "DPMSolverMultistepScheduler", "sde-dpmsolver++", "exponential"),
        ("dpmpp_2m", "uniform", "DPMSolverMultistepScheduler", "dpmsolver++", "uniform"),
        ("euler", "karras", "EulerDiscreteScheduler", None, "karras"),
        ("default", "exponential", "EulerDiscreteScheduler", None, "exponential"),
    ],
)
def test_build_scheduler(sampler, schedule, cls, algorithm, flags):
    built, resolved = build_scheduler(_sdxl(use_karras_sigmas = True), sampler, schedule)
    assert type(built).__name__ == cls
    assert resolved == flags
    assert built.config.use_karras_sigmas is (flags == "karras")
    assert built.config.use_exponential_sigmas is (flags == "exponential")
    if algorithm:
        assert built.config.algorithm_type == algorithm


def test_euler_a_automatic_keeps_the_config_spacing():
    built, resolved = build_scheduler(_sdxl(), "euler_a", None)
    assert type(built).__name__ == "EulerAncestralDiscreteScheduler"
    assert resolved is None
    assert built.config.timestep_spacing == "leading"


def test_prediction_settings_carry_over():
    vpred = _sdxl(
        prediction_type = "v_prediction",
        rescale_betas_zero_snr = True,
        timestep_spacing = "trailing",
    )
    for sampler in ("euler_a", "dpmpp_2m", "dpmpp_2m_sde"):
        built, _ = build_scheduler(vpred, sampler, None)
        assert built.config.prediction_type == "v_prediction"
        assert built.config.rescale_betas_zero_snr is True
        assert built.config.timestep_spacing == "trailing"


def test_zero_snr_automatic_avoids_exponential():
    vpred = _sdxl(prediction_type = "v_prediction", rescale_betas_zero_snr = True)
    built, resolved = build_scheduler(vpred, "dpmpp_2m_sde", "automatic")
    assert resolved == "karras"
    assert built.config.use_karras_sigmas is True
    assert build_scheduler(vpred, "dpmpp_2m_sde", "exponential")[1] == "exponential"


@pytest.mark.parametrize("sampler", ["dpmpp_2m", "dpmpp_2m_sde"])
def test_zero_snr_karras_runs_every_step_without_a_pipeline_begin_index(sampler):
    # The SDXL ControlNet pipeline never calls set_begin_index; the duplicate first timestep overran.
    torch = pytest.importorskip("torch")
    vpred = _sdxl(
        prediction_type = "v_prediction", rescale_betas_zero_snr = True, timestep_spacing = "trailing"
    )
    built, _ = build_scheduler(vpred, sampler, "karras")
    built.set_timesteps(28)
    assert built.timesteps[0] == built.timesteps[1]
    sample = torch.randn(1, 4, 8, 8)
    generator = torch.Generator().manual_seed(0)
    for t in built.timesteps:
        sample = built.step(torch.zeros_like(sample), t, sample, generator = generator).prev_sample
    assert torch.isfinite(sample).all()


def test_unavailable_choices_are_refused():
    with pytest.raises(ValueError, match = "does not apply"):
        build_scheduler(_sdxl(), "euler_a", "karras")
    with pytest.raises(ValueError, match = "not available"):
        build_scheduler(diffusers.FlowMatchEulerDiscreteScheduler(), "euler", None)
    with pytest.raises(ValueError, match = "Unknown sampler"):
        build_scheduler(_sdxl(), "lms", None)


def _checkpoint(path, *markers):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    tensors = {"model.diffusion_model.input_blocks.0.0.weight": torch.zeros(2)}
    tensors.update({m: torch.zeros(0) for m in markers})
    save_file(tensors, str(path))
    return str(path)


def test_vpred_ztsnr_markers(tmp_path):
    pipe = types.SimpleNamespace(scheduler = _sdxl())
    path = _checkpoint(tmp_path / "noob.safetensors", "v_pred", "ztsnr")
    assert apply_checkpoint_prediction_type(pipe, path) is True
    config = pipe.scheduler.config
    assert type(pipe.scheduler).__name__ == "EulerDiscreteScheduler"
    assert config.prediction_type == "v_prediction"
    assert config.rescale_betas_zero_snr is True
    assert config.timestep_spacing == "trailing"
    assert apply_checkpoint_prediction_type(pipe, path) is False


def test_vpred_marker_without_ztsnr(tmp_path):
    path = _checkpoint(tmp_path / "vpred.safetensors", "v_pred")
    assert checkpoint_prediction_overrides(path) == {"prediction_type": "v_prediction"}


def test_unmarked_and_unreadable_checkpoints_keep_epsilon(tmp_path):
    pipe = types.SimpleNamespace(scheduler = _sdxl())
    plain = _checkpoint(tmp_path / "sdxl.safetensors")
    assert apply_checkpoint_prediction_type(pipe, plain) is False
    junk = tmp_path / "junk.safetensors"
    junk.write_bytes(b"not a safetensors file")
    assert apply_checkpoint_prediction_type(pipe, str(junk)) is False
    assert apply_checkpoint_prediction_type(pipe, None) is False
    assert pipe.scheduler.config.prediction_type == "epsilon"


def _meta(**extra):
    return dict(
        prompt = "a cat", steps = 25, guidance = 7, seed = 1, width = 1024, height = 1024, model = "m", **extra
    )


def test_parameters_text_names_the_sampler():
    text = _params_text(_meta(sampler = "dpmpp_2m", schedule_type = "karras"))
    assert "Steps: 25, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 7," in text
    assert "Sampler" not in _params_text(_meta())
    assert "Schedule type" not in _params_text(_meta(sampler = "euler_a"))


def test_route_refuses_a_sampler_the_engine_cannot_run():
    """Route forwarding follows the engine signature and refuses choices an engine cannot accept."""
    from routes.inference import _sampler_kwargs

    def native_generate(*, prompt):
        return None

    def diffusers_generate(
        *,
        prompt,
        sampler = None,
        schedule_type = None,
    ):
        return None

    assert _sampler_kwargs(native_generate, None, None) == {}
    assert _sampler_kwargs(native_generate, "default", "automatic") == {}
    with pytest.raises(ValueError, match = "not supported on the loaded engine"):
        _sampler_kwargs(native_generate, "dpmpp_2m", None)
    assert _sampler_kwargs(diffusers_generate, "euler", "karras") == {
        "sampler": "euler",
        "schedule_type": "karras",
    }


def _flow_euler(**kw):
    return diffusers.FlowMatchEulerDiscreteScheduler(**kw)


def test_flow_solvers_hidden_unless_the_checkpoint_was_gated():
    assert sampler_options(_flow_euler(shift = 3.0)) == []
    options = sampler_options(_flow_euler(shift = 3.0), flow_solvers = True)
    assert [o["id"] for o in options] == ["default", "unipc_2m"]
    assert all(o["schedule_types"] == ["automatic"] for o in options)
    assert [o["id"] for o in sampler_options(_sdxl(), flow_solvers = True)][-1] == "dpmpp_2m_sde"
    assert sampler_options(_flow_euler(stochastic_sampling = True), flow_solvers = True) == []


def test_flow_solver_allow_list_reads_the_upstream_id():
    from core.inference.diffusion_sampler import flow_solvers_allowed

    assert flow_solvers_allowed("Qwen/Qwen-Image-2.1")
    assert flow_solvers_allowed(None, "qwen/qwen-image-2.1")
    assert not flow_solvers_allowed("Qwen/Qwen-Image-2.1-Turbo")
    assert not flow_solvers_allowed(None, "")


def test_flow_solver_refused_without_the_gate_or_with_a_schedule():
    with pytest.raises(ValueError, match = "not available"):
        build_scheduler(_flow_euler(), "unipc_2m", None)
    with pytest.raises(ValueError, match = "does not apply"):
        build_scheduler(_flow_euler(), "unipc_2m", "karras", flow_solvers = True)
    with pytest.raises(ValueError, match = "not available"):
        build_scheduler(_flow_euler(), "dpmpp_2m", None, flow_solvers = True)
    with pytest.raises(ValueError, match = "not available"):
        build_scheduler(_sdxl(), "unipc_2m", None, flow_solvers = True)
    assert build_scheduler(_flow_euler(), "default", None, flow_solvers = True) == (None, None)


def test_flow_solver_keeps_the_resident_grid_and_signature():
    import inspect

    torch = pytest.importorskip("torch")
    resident = _flow_euler(use_dynamic_shifting = True, base_shift = 0.5, max_shift = 1.15)
    built, resolved = build_scheduler(resident, "unipc_2m", "automatic", flow_solvers = True)
    assert resolved is None
    assert isinstance(built, diffusers.FlowMatchEulerDiscreteScheduler)
    assert built.config == resident.config
    assert {"sigmas", "mu"} <= set(inspect.signature(built.set_timesteps).parameters)
    sigmas = [1.0 - i / 20 for i in range(20)]
    resident.set_timesteps(sigmas = sigmas, mu = 0.69)
    built.set_timesteps(sigmas = sigmas, mu = 0.69)
    assert torch.equal(built.sigmas, resident.sigmas)
    assert torch.equal(built.timesteps, resident.timesteps)


def _gaussian_flow(torch, dims = 2048):
    g = torch.Generator().manual_seed(0)
    mu = torch.randn(1, dims, generator = g) * 0.5
    c = torch.rand(1, dims, generator = g) * 0.9 + 0.1
    eps = torch.randn(1, dims, generator = g)

    def velocity(x, s):
        s = float(s)
        x0 = mu + (1 - s) * c**2 / ((1 - s) ** 2 * c**2 + s**2) * (x - (1 - s) * mu)
        return (x - x0) / max(s, 1e-12)

    return eps, mu + c * eps, velocity


def _solve(sched, eps, velocity, **set_kw):
    sched.set_timesteps(**set_kw)
    x = eps.clone()
    for i, t in enumerate(sched.timesteps):
        x = sched.step(velocity(x, sched.sigmas[i]), t, x, return_dict = False)[0]
    return x


def test_flow_unipc_matches_diffusers_on_the_same_grid():
    torch = pytest.importorskip("torch")
    from core.inference.diffusion_flow_solvers import flow_multistep

    eps, _exact, velocity = _gaussian_flow(torch)
    for kind, ref in (
        (
            "unipc_2m",
            diffusers.UniPCMultistepScheduler(
                solver_type = "bh2",
                predict_x0 = True,
                solver_order = 2,
                prediction_type = "flow_prediction",
                use_flow_sigmas = True,
                flow_shift = 3.0,
                final_sigmas_type = "zero",
            ),
        ),
        (
            "dpmpp_2m",
            diffusers.DPMSolverMultistepScheduler(
                algorithm_type = "dpmsolver++",
                solver_order = 2,
                prediction_type = "flow_prediction",
                use_flow_sigmas = True,
                flow_shift = 3.0,
                final_sigmas_type = "zero",
            ),
        ),
    ):
        ref.set_timesteps(20)
        grid = ref.sigmas[:-1].tolist()
        x_ref = eps.clone()
        for i, t in enumerate(ref.timesteps):
            x_ref = ref.step(velocity(x_ref, ref.sigmas[i]), t, x_ref, return_dict = False)[0]
        x = _solve(flow_multistep(_flow_euler(), kind), eps, velocity, sigmas = grid)
        assert torch.allclose(x, x_ref, atol = 1e-5), kind


def test_flow_unipc_beats_euler_at_fewer_steps_on_a_shifted_grid():
    torch = pytest.importorskip("torch")
    eps, exact, velocity = _gaussian_flow(torch)

    def err(sched, n):
        sigmas = [1.0 - i * (1.0 - 1.0 / n) / (n - 1) for i in range(n)]
        x = _solve(sched, eps, velocity, sigmas = sigmas, mu = 0.69)
        return float(((x - exact) ** 2).mean().sqrt())

    euler_25 = err(_flow_euler(use_dynamic_shifting = True), 25)
    built, _ = build_scheduler(
        _flow_euler(use_dynamic_shifting = True), "unipc_2m", None, flow_solvers = True
    )
    assert err(built, 21) < euler_25 / 2


def test_flow_solver_keeps_a_subclass_schedule_and_restarts_per_render():
    torch = pytest.importorskip("torch")

    class Shifted(diffusers.FlowMatchEulerDiscreteScheduler):
        def set_timesteps(
            self,
            num_inference_steps = None,
            device = None,
            sigmas = None,
            **kwargs,
        ):
            if sigmas is None:
                t = [1.0 - i / num_inference_steps for i in range(num_inference_steps)]
                sigmas = [5 * x / (1 + 4 * x) for x in t]
            super().set_timesteps(device = device, sigmas = sigmas)

    built, _ = build_scheduler(Shifted(), "unipc_2m", None, flow_solvers = True)
    assert type(built).__mro__[1] is Shifted
    eps, _exact, velocity = _gaussian_flow(torch)
    first = _solve(built, eps, velocity, num_inference_steps = 12)
    again = _solve(built, eps, velocity, num_inference_steps = 12)
    assert torch.equal(first, again)
    assert len(built.sigmas) == 13
    assert sampler_label("unipc_2m") == "UniPC 2M"


def test_flow_solver_survives_the_shift_rebuild():
    torch = pytest.importorskip("torch")
    from core.inference.diffusion_flow_shift import scheduler_with_flow_shift

    built, _ = build_scheduler(
        _flow_euler(use_dynamic_shifting = True, shift_terminal = 0.02),
        "unipc_2m",
        None,
        flow_solvers = True,
    )
    shifted = scheduler_with_flow_shift(built, 3.0)
    assert shifted is not built and type(shifted) is type(built)
    assert shifted._unsloth_flow_inner is not built._unsloth_flow_inner
    eps, _exact, velocity = _gaussian_flow(torch)
    assert torch.isfinite(_solve(shifted, eps, velocity, num_inference_steps = 12)).all()


def _qwen_default_grid(n):
    # QwenImage21Pipeline's default grid; sigma 1 survives the mu shift.
    return [1.0 - i * (1.0 - 1.0 / n) / (n - 1) for i in range(n)]


def test_flow_unipc_keeps_the_sigma_one_endpoint_out_of_its_solve(monkeypatch):
    torch = pytest.importorskip("torch")
    solve = torch.linalg.solve
    bad = []

    def checked(a, b, *args, **kwargs):
        out = solve(a, b, *args, **kwargs)
        if not (torch.isfinite(a).all() and torch.isfinite(b).all() and torch.isfinite(out).all()):
            bad.append(a)
        return out

    monkeypatch.setattr(torch.linalg, "solve", checked)
    built, _ = build_scheduler(
        _flow_euler(use_dynamic_shifting = True), "unipc_2m", None, flow_solvers = True
    )
    eps, _exact, velocity = _gaussian_flow(torch)
    x = _solve(built, eps, velocity, sigmas = _qwen_default_grid(21), mu = 0.69)
    inner = built._unsloth_flow_inner
    assert float(built.sigmas[0]) == 1.0
    assert float(inner.sigmas[0]) == float(torch.tensor(1.0 - 1e-6, dtype = torch.float32))
    assert torch.equal(inner.sigmas[1:], built.sigmas[1:].float())
    assert not bad
    assert torch.isfinite(x).all()


def test_flow_unipc_grid_off_the_endpoint_is_passed_through_unchanged():
    torch = pytest.importorskip("torch")
    for grid in (
        [0.999] + _qwen_default_grid(13)[1:],
        [1.0 - 1.1e-6] + _qwen_default_grid(13)[1:],
        [0.8, 0.6, 0.4, 0.2],
    ):
        built, _ = build_scheduler(_flow_euler(), "unipc_2m", None, flow_solvers = True)
        built.set_timesteps(sigmas = grid)
        assert torch.equal(built._unsloth_flow_inner.sigmas, built.sigmas.float()), grid


def test_flow_dpmpp_grid_is_not_moved_off_the_endpoint():
    pytest.importorskip("torch")
    from core.inference.diffusion_flow_solvers import flow_multistep

    built = flow_multistep(_flow_euler(), "dpmpp_2m")
    built.set_timesteps(sigmas = _qwen_default_grid(9))
    assert float(built._unsloth_flow_inner.sigmas[0]) == 1.0


def test_flow_unipc_matches_diffusers_on_a_grid_that_starts_at_sigma_one():
    torch = pytest.importorskip("torch")
    from core.inference.diffusion_flow_solvers import flow_multistep

    eps, _exact, velocity = _gaussian_flow(torch)
    ref = diffusers.UniPCMultistepScheduler(
        solver_type = "bh2",
        predict_x0 = True,
        solver_order = 2,
        prediction_type = "flow_prediction",
        use_flow_sigmas = True,
        flow_shift = 3.0,
        final_sigmas_type = "zero",
    )
    ref.set_timesteps(8)
    # Diffusers moved its own first sigma off 1; hand the wrapper the unprotected grid.
    assert 0.0 < 1.0 - float(ref.sigmas[0]) <= 2e-6
    grid = [1.0] + ref.sigmas[1:-1].tolist()
    x_ref = eps.clone()
    for i, t in enumerate(ref.timesteps):
        x_ref = ref.step(velocity(x_ref, ref.sigmas[i]), t, x_ref, return_dict = False)[0]
    x = _solve(flow_multistep(_flow_euler(), "unipc_2m"), eps, velocity, sigmas = grid)
    assert torch.allclose(x, x_ref, atol = 1e-5)
