# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Wan 2.2 A14B: each expert stage runs CFG from its own scale (guidance_scale_2 was dropped at guidance <= 1).

CPU only: a tiny random two-expert WanPipeline whose transformers record every forward."""

import ast
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference.video_wan_cfg import (  # noqa: E402
    needs_stage_cfg,
    request_uses_cfg,
    wan_stage_cfg,
)

STEPS = 6
BOUNDARY_RATIO = 0.5


class _Tokenizer:
    """Deterministic stand-in for the UMT5 tokenizer: ids from the characters, padded to max_length."""

    def __call__(
        self,
        text,
        max_length = 16,
        **_,
    ):
        ids = torch.zeros(len(text), max_length, dtype = torch.long)
        mask = torch.zeros(len(text), max_length, dtype = torch.long)
        for row, prompt in enumerate(text):
            codes = [1 + (ord(c) % 90) for c in prompt][:max_length]
            ids[row, : len(codes)] = torch.tensor(codes, dtype = torch.long)
            mask[row, : len(codes)] = 1
        return type("Tok", (), {"input_ids": ids, "attention_mask": mask})()


class _TextEncoder(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.embed = torch.nn.Embedding(128, dim)

    @property
    def dtype(self):
        return self.embed.weight.dtype

    @property
    def device(self):
        return self.embed.weight.device

    def forward(
        self,
        input_ids,
        mask = None,
    ):
        return type("Out", (), {"last_hidden_state": self.embed(input_ids)})()


def _transformer():
    from diffusers import WanTransformer3DModel
    return WanTransformer3DModel(
        patch_size = (1, 2, 2),
        num_attention_heads = 2,
        attention_head_dim = 12,
        in_channels = 16,
        out_channels = 16,
        text_dim = 32,
        freq_dim = 256,
        ffn_dim = 32,
        num_layers = 1,
        cross_attn_norm = True,
        qk_norm = "rms_norm_across_heads",
        rope_max_seq_len = 32,
    )


@pytest.fixture(scope = "module")
def pipe():
    from diffusers import FlowMatchEulerDiscreteScheduler, WanPipeline

    torch.manual_seed(0)
    pipeline = WanPipeline(
        tokenizer = _Tokenizer(),
        text_encoder = _TextEncoder(32),
        vae = None,
        scheduler = FlowMatchEulerDiscreteScheduler(shift = 3.0),
        transformer = _transformer(),
        transformer_2 = _transformer(),
        boundary_ratio = BOUNDARY_RATIO,
    )
    pipeline.set_progress_bar_config(disable = True)
    return pipeline


def _record(pipe):
    """Per step and stage: how many forwards ran, and whether any saw the negative prompt's embeddings."""
    calls = []
    handles = []
    for stage, module in (("high", pipe.transformer), ("low", pipe.transformer_2)):

        def hook(
            _module,
            _args,
            kwargs,
            stage = stage,
        ):
            calls.append((stage, float(kwargs["timestep"].flatten()[0])))

        handles.append(module.register_forward_pre_hook(hook, with_kwargs = True))
    return calls, handles


def _render(pipe, guidance, guidance_2, *, staged):
    calls, handles = _record(pipe)
    cls = type(pipe)
    try:
        with wan_stage_cfg(pipe, guidance, guidance_2) if staged else _null():
            latents = pipe(
                prompt = "a red fox in snow",
                negative_prompt = "blurry",
                height = 16,
                width = 16,
                num_frames = 1,
                num_inference_steps = STEPS,
                guidance_scale = guidance,
                guidance_scale_2 = guidance_2,
                generator = torch.Generator().manual_seed(7),
                output_type = "latent",
                max_sequence_length = 16,
            ).frames
    finally:
        for handle in handles:
            handle.remove()
    assert type(pipe) is cls
    assert "_unsloth_wan_stage_cfg" not in pipe.__dict__
    per_step = {}
    for stage, t in calls:
        per_step.setdefault((stage, t), 0)
        per_step[(stage, t)] += 1
    return latents, per_step


class _null:
    def __enter__(self):
        return False

    def __exit__(self, *exc):
        return False


def _passes(per_step, stage):
    return sorted({count for (s, _), count in per_step.items() if s == stage})


def test_low_noise_guidance_applies_when_high_noise_is_unguided(pipe):
    guided, steps = _render(pipe, 1.0, 3.5, staged = True)
    unguided, _ = _render(pipe, 1.0, 1.0, staged = True)
    # CFG only in the low-noise expert: one forward per high-noise step, two per low-noise step.
    assert _passes(steps, "high") == [1]
    assert _passes(steps, "low") == [2]
    assert not torch.equal(guided, unguided)


def test_stock_diffusers_drops_the_low_noise_scale(pipe):
    # The defect this fixes: without the gate a 1.0 / 3.5 request renders exactly as 1.0 / 1.0.
    stock, steps = _render(pipe, 1.0, 3.5, staged = False)
    unguided, _ = _render(pipe, 1.0, 1.0, staged = False)
    assert _passes(steps, "low") == [1]
    assert torch.equal(stock, unguided)


def test_high_noise_guidance_only_skips_the_low_noise_uncond_pass(pipe):
    staged, steps = _render(pipe, 3.5, 1.0, staged = True)
    stock, stock_steps = _render(pipe, 3.5, 1.0, staged = False)
    assert _passes(steps, "high") == [2] and _passes(steps, "low") == [1]
    assert _passes(stock_steps, "low") == [2]
    # A scale of 1 is the conditional prediction: dropping the uncond pass only changes rounding.
    torch.testing.assert_close(staged, stock, rtol = 1e-4, atol = 1e-5)


@pytest.mark.parametrize("scales", [(1.0, 1.0), (0.5, 1.0), (3.5, 3.5), (5.0, 2.0)])
def test_same_side_scales_are_unchanged(pipe, scales):
    with wan_stage_cfg(pipe, *scales) as engaged:
        assert engaged is False
    staged, steps = _render(pipe, *scales, staged = True)
    stock, stock_steps = _render(pipe, *scales, staged = False)
    assert steps == stock_steps
    assert torch.equal(staged, stock)


def test_single_expert_pipeline_is_left_alone():
    holder = type("P", (), {"config": type("C", (), {"boundary_ratio": None})()})()
    with wan_stage_cfg(holder, 1.0, 3.5) as engaged:
        assert engaged is False


def test_request_cfg_counts_either_scale():
    assert needs_stage_cfg(1.0, 3.5) and needs_stage_cfg(3.5, 1.0)
    assert not needs_stage_cfg(3.5, 2.0) and not needs_stage_cfg(1.0, None)
    assert request_uses_cfg(1.0, 3.5) and request_uses_cfg(3.5, None)
    assert not request_uses_cfg(1.0, 1.0) and not request_uses_cfg(1.0, None)


def test_video_render_enters_the_stage_gate_with_guidance_scale_2():
    """The render's cfg2 branch is what engages the gate (and the calibration key counts guidance_2)."""
    source = (Path(__file__).resolve().parents[1] / "core" / "inference" / "video.py").read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "fam.cfg2_kwarg" in ast.unparse(node.test):
            body = ast.unparse(ast.Module(body = node.body, type_ignores = []))
            assert "wan_stage_cfg(pipe, guidance, guidance_2)" in body
            break
    else:
        pytest.fail("no cfg2_kwarg branch in video.py")
    assert source.count("_request_uses_cfg(fam, guidance, guidance_2)") == 2
