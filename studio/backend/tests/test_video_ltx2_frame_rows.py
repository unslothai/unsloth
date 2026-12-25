# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An LTX-2.x clip with a start frame keeps one modulation row per latent frame, not one per token: the same clip in
about the memory of a clip without a start frame (2 GiB less at 1280x704 and 121 frames)."""

from __future__ import annotations

import sys
import weakref
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_video_batch_ltx25 as base  # noqa: E402
import test_video_batch_ltx25_i2v as i2v  # noqa: E402

saved = base.saved
stages = base.stages
backend = i2v.backend
_ENV = "UNSLOTH_LTX2_FRAME_ROWS"
_FRAMES = 5  # latent frames of the tiny 9-frame clip


def _block_rows(pipe) -> list:
    """(modulation rows, video tokens) of every block call."""
    seen: list = []
    for block in pipe.transformer.transformer_blocks:
        block.register_forward_pre_hook(
            lambda _m, _a, kw: seen.append((kw["temb"].shape[1], kw["hidden_states"].shape[1])),
            with_kwargs = True,
        )
    return seen


def _clip(backend, video_id, first_frame):
    i2v._solo(backend, "a cat on a sofa", 11, video_id, first_frame)
    assert not backend._gen.get("error"), backend._gen


def test_a_start_frame_clip_holds_one_row_per_frame(backend, saved, stages, monkeypatch):
    import numpy as np

    seen = _block_rows(backend._state.pipe)
    _clip(backend, "rows", i2v.RED)
    layers = len(backend._state.pipe.transformer.transformer_blocks)
    assert len(seen) == layers * (8 + (3 if stages == "two_stage" else 0))
    assert {rows for rows, _ in seen} == {_FRAMES}
    assert all(tokens > _FRAMES for _, tokens in seen)
    for block in backend._state.pipe.transformer.transformer_blocks:
        assert "get_mod_params" not in block.__dict__

    monkeypatch.setenv(_ENV, "0")
    seen.clear()
    _clip(backend, "per-token", i2v.RED)
    assert all(rows == tokens for rows, tokens in seen)
    (frames, audio), (old_frames, old_audio) = (base._clip(saved, v) for v in ("rows", "per-token"))
    # One level: a CPU may round a row of the timestep layers by its place in the batch.
    assert np.abs(frames.astype(np.int16) - old_frames.astype(np.int16)).max() <= 1
    assert np.abs(audio - old_audio).max() < 1e-4


def test_a_clip_without_a_start_frame_is_untouched(backend, saved, stages):
    seen = _block_rows(backend._state.pipe)
    _clip(backend, "text", None)
    assert {rows for rows, _ in seen} == {1}


def test_ltx2_start_frames_take_it_too(backend, saved):
    import dataclasses

    from core.inference.video_families import detect_video_family

    ltx2 = detect_video_family("Lightricks/LTX-2")
    backend._state = dataclasses.replace(backend._state, family = ltx2, repo_id = "tiny/ltx2")
    seen = _block_rows(backend._state.pipe)
    _clip(backend, "ltx2", i2v.RED)
    assert seen and {rows for rows, _ in seen} == {_FRAMES}


def _dit(dtype):
    return base._tiny_ltx25([]).transformer.to(dtype)


def _call(dit, timestep, batch, cross):
    g = torch.Generator().manual_seed(3)
    dtype = dit.dtype
    frames, height, width = 3, 2, 4
    draw = lambda *shape: torch.randn(*shape, generator = g).to(dtype)  # noqa: E731
    sigma = torch.full((batch,), 700.0)
    with torch.inference_mode():
        return dit(
            hidden_states = draw(batch, 24, 4),
            audio_hidden_states = draw(batch, 5, 4),
            encoder_hidden_states = draw(batch, 6, base._CAPTION),
            audio_encoder_hidden_states = draw(batch, 6, base._CAPTION),
            timestep = timestep,
            audio_timestep = sigma,
            sigma = sigma,
            audio_sigma = sigma,
            num_frames = frames,
            height = height,
            width = width,
            audio_num_frames = 5,
            use_cross_timestep = cross,
            return_dict = False,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize(
    "cross", [True, False]
)  # False: LTX-2.0 also modulates the sound attention per token
def test_one_forward_gives_the_same_result(dtype, batch, cross):
    from core.inference import video_ltx2_frame_rows as rows

    dit = _dit(dtype)
    timestep = torch.full((batch, 24), 700.0)
    timestep[:, :8] = 35.0
    old = _call(dit, timestep, batch, cross)
    with rows.frame_rows(dit):
        new = _call(dit, timestep, batch, cross)
    for a, b in zip(old, new):
        assert torch.allclose(a, b, atol = 2e-2 if dtype is torch.bfloat16 else 1e-5)


def test_timesteps_that_differ_inside_a_frame_stay_per_token():
    from core.inference import video_ltx2_frame_rows as rows

    dit = _dit(torch.float32)
    timestep = torch.full((1, 24), 700.0)
    timestep[:, 3] = 35.0
    old = _call(dit, timestep, 1, True)
    with rows.frame_rows(dit):
        new = _call(dit, timestep, 1, True)
    assert all(torch.equal(a, b) for a, b in zip(old, new))


def test_compiled_blocks_keep_their_input():
    from core.inference import video_ltx2_frame_rows as rows

    dit = _dit(torch.float32)
    dit.transformer_blocks[0]._compiled_call_impl = dit.transformer_blocks[0]._call_impl
    assert not rows.frame_rows_apply(dit)
    with rows.frame_rows(dit):
        assert "get_mod_params" not in dit.transformer_blocks[0].__dict__


def test_blocks_compiled_below_their_offload_hooks_keep_their_input():
    """A streamed load moves the compiled call into the hook and clears ``_compiled_call_impl``."""
    dit = _dit(torch.float32)  # First: skips where Diffusers is missing.
    from diffusers.hooks import HookRegistry, ModelHook

    from core.inference import video_ltx2_frame_rows as rows

    block = dit.transformer_blocks[0]
    registry = HookRegistry.check_if_exists_or_initialize(block)
    registry.register_hook(ModelHook(), "group_offloading")
    assert rows.frame_rows_apply(dit)
    ref = registry._fn_refs[0]
    ref.forward = torch.compile(ref.forward, backend = "eager")
    assert getattr(block, "_compiled_call_impl", None) is None
    assert not rows.frame_rows_apply(dit)


def test_a_compiled_clip_does_not_share_the_smaller_learned_peak(backend, saved, monkeypatch):
    """The first clip renders eagerly while its blocks compile; the next, compiled one needs the full table again."""
    import dataclasses

    from core.inference import video_stream_residency

    keys: list = []
    real = video_stream_residency.calibration_key

    def key(*args, **kwargs):
        keys.append(kwargs["first_frame"])
        return real(*args, **kwargs)

    monkeypatch.setattr(video_stream_residency, "calibration_key", key)
    monkeypatch.setattr(video_stream_residency, "arm_request", lambda *a, **k: None)
    monkeypatch.setattr(video_stream_residency, "applies", lambda *a, **k: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (2**36, 2**36))
    real_state = backend._state
    blocks = real_state.pipe.transformer.transformer_blocks

    def render(video_id, first_frame):
        # The key is only built for a streamed load on a card; the clip itself may stop there.
        backend._state = dataclasses.replace(
            real_state, device = "cuda", offload_policy = "group", vram_floor_mib = 1
        )
        i2v._solo(backend, "a cat on a sofa", 11, video_id, first_frame)
        backend._state = real_state

    render("eager", i2v.RED)
    for block in blocks:
        block._compiled_call_impl = block._call_impl
    render("compiled", i2v.RED)
    render("text", None)
    assert keys == ["rows", True, False]


@pytest.mark.parametrize("error", [RuntimeError, torch.cuda.OutOfMemoryError])
def test_nothing_stays_behind_after_a_failed_clip(backend, saved, error):
    dit = backend._state.pipe.transformer
    hooked = [dit, *(getattr(dit, name) for name in ("time_embed", "av_cross_attn_video_a2v_gate"))]
    count = lambda: [len(m._forward_pre_hooks) + len(m._forward_hooks) for m in hooked]  # noqa: E731
    seen: list = []

    def fail(_module, _args, _kwargs):
        seen.append("get_mod_params" in dit.transformer_blocks[0].__dict__)
        raise error("stopped here")

    handle = dit.transformer_blocks[-1].register_forward_pre_hook(fail, with_kwargs = True)
    before = count()
    i2v._solo(backend, "a cat on a sofa", 11, "fails", i2v.RED)
    handle.remove()
    assert seen and all(seen) and backend._gen.get("error")
    assert count() == before
    assert all("get_mod_params" not in block.__dict__ for block in dit.transformer_blocks)


def test_a_block_that_does_something_else_with_a_row_raises():
    from core.inference.video_ltx2_frame_rows import FrameRows

    x, value = torch.randn(1, 24, 4), torch.randn(1, 3, 4)
    rows, table = FrameRows(value), value.repeat_interleave(8, dim = 1)
    assert torch.equal(x * (1 + rows) + rows, x * (1 + table) + table)
    assert torch.equal(rows * x, table * x)
    for other in (
        lambda: x - rows,
        lambda: x / rows,
        lambda: rows + x,
        lambda: rows[:, :1],
        lambda: rows.to(x.dtype),
        lambda: torch.addcmul(x, x, rows),
        lambda: torch.cat([x, rows], dim = 1),
        lambda: x[:, :20] * rows,
    ):
        with pytest.raises((TypeError, AttributeError, RuntimeError)):
            other()


def test_a_denoiser_with_a_second_card_replica_keeps_its_input():
    """The replica gets the same inputs without the hooks, and declines a denoiser that carries any."""
    import types

    from core.inference import video_ltx2_frame_rows as rows

    dit = _dit(torch.float32)
    assert rows.frame_rows_apply(dit)
    dit.__dict__["forward"] = types.SimpleNamespace(_unsloth_cfg_router_layer = True)
    assert not rows.frame_rows_apply(dit)


def _peak_mib(dit, start: bool) -> float:
    """Highest live bytes of one forward at LTX-2.5's real widths, on meta tensors (sizes only)."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    frames, height, width, sound, text = 16, 22, 40, 126, 1024
    tokens = frames * height * width
    new = lambda *shape, dtype = torch.bfloat16: torch.zeros(*shape, dtype = dtype, device = "meta")  # noqa: E731
    call = dict(
        hidden_states = new(1, tokens, 128),
        audio_hidden_states = new(1, sound, 128),
        encoder_hidden_states = new(1, text, 4096),
        audio_encoder_hidden_states = new(1, text, 2048),
        timestep = new(*((1, tokens) if start else (1,)), dtype = torch.float32),
        audio_timestep = new(1, dtype = torch.float32),
        sigma = new(1, dtype = torch.float32),
        audio_sigma = new(1, dtype = torch.float32),
        video_coords = new(1, 3, tokens, 2, dtype = torch.float32),
        audio_coords = new(1, 1, sound, 2, dtype = torch.float32),
    )
    held = [*dit.parameters(), *dit.buffers(), *call.values()]
    known = {t.untyped_storage()._cdata: 0 for t in held}
    live = [0, 0]

    class Count(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            out = func(*args, **(kwargs or {}))
            for t in tree_leaves(out):
                if not isinstance(t, torch.Tensor) or t.untyped_storage()._cdata in known:
                    continue
                storage = t.untyped_storage()
                known[storage._cdata] = storage.nbytes()
                live[0] += storage.nbytes()
                live[1] = max(live)
                weakref.finalize(storage, drop, storage._cdata)
            return out

    def drop(key):
        live[0] -= known.pop(key, 0)

    with torch.inference_mode(), Count():
        dit(
            **call,
            num_frames = frames,
            height = height,
            width = width,
            audio_num_frames = sound,
            use_cross_timestep = True,
            return_dict = False,
        )
    return live[1] / 2**20


def test_a_start_frame_costs_little_memory_at_the_default_size(monkeypatch):
    base._ltx2_modules()
    from core.inference import video_ltx25

    config = {k: v for k, v in video_ltx25.LTX25_TRANSFORMER_CONFIG.items() if k[0] != "_"}
    from diffusers import LTX2VideoTransformer3DModel

    with torch.device("meta"):
        dit = LTX2VideoTransformer3DModel(**{**config, "num_layers": 2}).to(torch.bfloat16).eval()
    plain = _peak_mib(dit, start = False)
    # Meta tensors hold no values, so the per-frame check cannot read them: its answer is the real one.
    real = torch.Tensor.__bool__
    monkeypatch.setattr(
        torch.Tensor, "__bool__", lambda t: True if t.device.type == "meta" else real(t)
    )
    pipe = type("Pipe", (), {"transformer": dit})()
    try:
        from core.inference.video_ltx2_frame_rows import frame_rows
    except ImportError:
        import contextlib
        frame_rows = contextlib.nullcontext
    with frame_rows(pipe.transformer):
        start = _peak_mib(dit, start = True)
    assert start - plain < 200, f"{plain:.0f} MiB without, {start:.0f} MiB with a start frame"
