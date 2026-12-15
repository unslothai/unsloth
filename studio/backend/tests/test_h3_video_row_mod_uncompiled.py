# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video: an uncompiled denoiser takes the per-row AdaLN kernels (video_minimax_h3_rowmod), as H3-Image
does outside its compile; a compiled load and speed "off" keep the stock block forward."""

from __future__ import annotations

import sys
import textwrap
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

_VIDEO = _BACKEND / "core" / "inference" / "video.py"
_START = "# Uncompiled blocks: AdaLN rows read through the index"
_END = 'speed_optims += ("h3_row_mod",)'


def _snippet() -> str:
    src = _VIDEO.read_text(encoding = "utf-8")
    assert _START in src, "video.py never installs video_minimax_h3_rowmod on the H3 video denoiser"
    i = src.index(_START)
    j = src.index(_END, i) + len(_END)
    start = src.rindex("\n", 0, i) + 1
    return textwrap.dedent(src[start:j]).replace(
        "from .video_minimax_h3_rowmod", "from core.inference.video_minimax_h3_rowmod"
    )


def _run(monkeypatch, *, speed, optims):
    from core.inference import video_minimax_h3_rowmod as R
    from core.inference.diffusion_speed import SPEED_OFF

    seen = []

    def fake_install(transformer, logger = None):
        seen.append(transformer)
        return 3

    monkeypatch.setattr(R, "install", fake_install)
    denoiser = object()
    ns = {
        "effective_speed": speed,
        "SPEED_OFF": SPEED_OFF,
        "speed_optims": tuple(optims),
        "pipe": types.SimpleNamespace(transformer_ref = denoiser),
        "denoiser_component": "transformer_ref",
        "logger": None,
    }
    exec(compile(_snippet(), str(_VIDEO), "exec"), ns)  # noqa: S102
    return seen, ns["speed_optims"], denoiser


def test_h3_video_installs_row_mod_after_the_speed_layer_before_the_first_forward():
    src = _VIDEO.read_text(encoding = "utf-8")
    assert _START in src
    i = src.index(_START)
    h3 = src.rindex("autoopt.run_speed_layer(", 0, i)
    assert src.rindex("compile_blocks_below_offload_hooks(", 0, i) > h3
    assert i < src.index("_engage_video_expandable(target)", i)
    assert i < src.index("arm_graphs_after_placement(", i)


@pytest.mark.parametrize("speed", ["eager", "default", "max"])
def test_uncompiled_h3_video_load_installs_row_mod_on_the_render_denoiser(monkeypatch, speed):
    pytest.importorskip("torch")
    seen, optims, denoiser = _run(monkeypatch, speed = speed, optims = ("int8_gemm", "h3_strided_attn"))
    assert seen == [denoiser]
    assert optims[-1] == "h3_row_mod"


def test_compiled_h3_video_load_keeps_the_stock_block(monkeypatch):
    pytest.importorskip("torch")
    seen, optims, _ = _run(monkeypatch, speed = "default", optims = ("compiled", "int8_gemm"))
    assert seen == []
    assert "h3_row_mod" not in optims


def test_speed_off_keeps_the_stock_block(monkeypatch):
    pytest.importorskip("torch")
    seen, optims, _ = _run(monkeypatch, speed = "off", optims = ())
    assert seen == []
    assert "h3_row_mod" not in optims


def test_nothing_installed_reports_no_lever(monkeypatch):
    pytest.importorskip("torch")
    from core.inference import video_minimax_h3_rowmod as R

    _snippet()
    monkeypatch.setattr(R, "install", lambda transformer, logger = None: 0)
    ns = {
        "effective_speed": "eager",
        "SPEED_OFF": "off",
        "speed_optims": (),
        "pipe": types.SimpleNamespace(transformer = object()),
        "denoiser_component": "transformer",
        "logger": None,
    }
    exec(compile(_snippet(), str(_VIDEO), "exec"), ns)  # noqa: S102
    assert ns["speed_optims"] == ()


def test_the_video_denoiser_blocks_are_the_stock_body_the_kernel_replaces(monkeypatch):
    """Every block of the video transformer class the loader builds is what install() swaps (the block H3-Image
    proves bit-exact); the kill switch keeps them stock."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    mod = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _minimax_h3_video_tiny as tiny
    from core.inference import video_minimax_h3_rowmod as R

    model = mod.MiniMaxH3Transformer3DModel(**tiny.TINY_TRANSFORMER).eval()
    blocks = list(model.transformer_blocks)
    assert blocks and all(R.matches_stock_block(b) for b in blocks)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv(R.ROW_MOD_ENV, "0")
    assert R.install(model) == 0
    monkeypatch.delenv(R.ROW_MOD_ENV)
    assert R.install(model) == len(blocks)
    assert all(b.__dict__.get(R._FORWARD_MARK) for b in blocks)
    assert R.uninstall(model) == len(blocks)


class _Store:
    def __init__(self):
        self.put_calls = []

    def get(self, index, slot):
        return None

    def put(self, index, slot, value):
        self.put_calls.append((index, slot, value))


def _exact_launchers(monkeypatch, R):
    monkeypatch.setattr(R, "_launch_modulate", R.reference_modulate)
    monkeypatch.setattr(R, "_launch_gated", R.reference_gated_residual)


@pytest.mark.parametrize("where", ["exact", "timing"])
@pytest.mark.parametrize("oom", [True, False])
def test_a_failing_cold_probe_keeps_stock_math_and_is_not_stored(monkeypatch, where, oom):
    """The optional cold check never fails a render: an OOM from its own tensors or a launch / timing error in
    either phase gives a stock verdict that is not persisted."""
    torch = pytest.importorskip("torch")
    from core.inference import video_minimax_h3_rowmod as R

    _exact_launchers(monkeypatch, R)
    err = torch.OutOfMemoryError("probe") if oom else RuntimeError("probe")

    def boom(*a, **k):
        raise err

    if where == "exact":
        monkeypatch.setattr(R, "_launch_gated", boom)
    else:
        monkeypatch.setattr(R, "_race_ms", boom)
    store = _Store()
    monkeypatch.setattr(R, "_STORE", store)
    got = R._persisted_check(0, "cpu", torch.float32, 16)
    assert got == {"exact": False, "use": False, "ms": {}}
    assert store.put_calls == []


def test_a_clean_cold_probe_is_still_raced_and_stored(monkeypatch):
    torch = pytest.importorskip("torch")
    from core.inference import video_minimax_h3_rowmod as R

    _exact_launchers(monkeypatch, R)
    times = iter([1.0, 0.5])
    monkeypatch.setattr(R, "_race_ms", lambda fn, reps = 7: next(times))
    monkeypatch.setattr(R, "race_clear", lambda a, b: True)
    store = _Store()
    monkeypatch.setattr(R, "_STORE", store)
    got = R._persisted_check(0, "cpu", torch.float32, 16)
    assert got == {"exact": True, "use": True, "ms": {"stock": 1.0, "fused": 0.5}}
    assert len(store.put_calls) == 1


def test_a_failed_cold_probe_is_retried_at_the_next_install(monkeypatch):
    torch = pytest.importorskip("torch")
    import contextlib
    from core.inference import video_minimax_h3_rowmod as R

    monkeypatch.setattr(R, "_VERDICTS", {})
    monkeypatch.setattr(R, "_ERRORED", set())
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    calls = []

    def check(device, dtype, dim):
        calls.append(dim)
        if len(calls) == 1:
            R._CHECK_ERRORS[0] += 1
            return {"exact": False, "use": False, "ms": {}}
        return {"exact": True, "use": True, "ms": {"stock": 1.0, "fused": 0.5}}

    monkeypatch.setattr(R, "_check", check)
    monkeypatch.setattr(R, "_STORE", _Store())
    x = torch.zeros(1, 2, 16)
    assert R.verdict(x)["use"] is False
    assert R.verdict(x)["use"] is False and len(calls) == 1
    R.install(None)
    assert R.verdict(x)["use"] is True and len(calls) == 2
    R.install(None)
    assert R.verdict(x)["use"] is True and len(calls) == 2


@pytest.mark.parametrize("op", ["modulate", "gated"])
def test_a_failing_fused_launch_behind_a_stored_winner_falls_back_to_stock(monkeypatch, op):
    torch = pytest.importorskip("torch")
    from core.inference import video_minimax_h3_rowmod as R

    monkeypatch.setattr(R, "_ERRORED", set())
    x = torch.randn(1, 4, 16)
    t = torch.randn(3, 16)
    idx = torch.tensor([0, 1, 2, 0])
    key = (0, x.dtype, 16)
    monkeypatch.setattr(
        R, "_VERDICTS", {key: {"exact": True, "use": True, "ms": {"stock": 1.0, "fused": 0.5}}}
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(R, "_eligible", lambda *a: True)
    monkeypatch.setattr(R, "_rows", lambda t: 4)

    def boom(*a):
        raise RuntimeError("cold JIT")

    monkeypatch.setattr(R, "_launch_modulate", boom)
    monkeypatch.setattr(R, "_launch_gated", boom)
    if op == "modulate":
        got, want = R.modulate(x, t, t, idx), R.reference_modulate(x, t, t, idx)
    else:
        got, want = R.gated_residual(x, t, x, idx), R.reference_gated_residual(x, t, x, idx)
    assert torch.equal(got, want)
    assert R._VERDICTS[key]["use"] is False and key in R._ERRORED

    def oom(*a):
        raise torch.OutOfMemoryError("render")

    R._VERDICTS[key] = {"exact": True, "use": True, "ms": {"stock": 1.0, "fused": 0.5}}
    monkeypatch.setattr(R, "_launch_modulate", oom)
    with pytest.raises(torch.OutOfMemoryError):
        R.modulate(x, t, t, idx)


def test_streamed_group_offloaded_h3_blocks_install_row_mod_below_hooks_and_uninstall(monkeypatch):
    """Uncompiled streamed MiniMax-H3 video blocks carry Diffusers group_offloading hooks on block.forward;
    install() must bind _row_mod_block_forward below the hook chain, run bit-identically, honor its kill switch,
    leave externally wrapped forwards untouched, and restore cleanly on uninstall()."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    mod = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
    hooks = pytest.importorskip("diffusers.hooks")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _minimax_h3_video_tiny as tiny
    from core.inference import video_minimax_h3_rowmod as R

    torch.manual_seed(7)
    model = mod.MiniMaxH3Transformer3DModel(**tiny.TINY_TRANSFORMER).eval()
    blocks = list(model.transformer_blocks)
    assert blocks

    # Attach real Diffusers block_level group_offloading hooks (CPU -> CPU) so every block has "forward" in __dict__
    hooks.apply_group_offloading(
        model,
        onload_device = torch.device("cpu"),
        offload_device = torch.device("cpu"),
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    assert all("forward" in b.__dict__ for b in blocks)

    # Synthetic block call inputs for bit-exact parity check
    dim = int(tiny.TINY_TRANSFORMER["attention_head_dim"]) * int(
        tiny.TINY_TRANSFORMER["num_attention_heads"]
    )
    temb_dim = int(blocks[0].adaln_proj.linear.in_features)
    seq = 6
    x = torch.randn(1, seq, dim)
    temb = torch.randn(2, temb_dim)
    idx = torch.tensor([0, 1, 2, 0, 1, 2], dtype = torch.long)
    rotary_emb = model.rope(torch.zeros(seq, 3, dtype = torch.long))
    with torch.no_grad():
        want = [b(x, temb, idx, rotary_emb).clone() for b in blocks]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # Install binds below Diffusers offload hooks on every streamed block
    assert R.install(model) == len(blocks)
    assert all(b.__dict__.get(R._FORWARD_MARK) for b in blocks)
    assert all(R._HOOK_TARGET_ATTR in b.__dict__ for b in blocks)

    # Verify both the offload hook AND _row_mod_block_forward actually execute and remain bit-identical
    mod_calls = [0]
    real_modulate = R.modulate

    def spy_modulate(*a, **k):
        mod_calls[0] += 1
        return real_modulate(*a, **k)

    monkeypatch.setattr(R, "modulate", spy_modulate)
    with torch.no_grad():
        got = [b(x, temb, idx, rotary_emb) for b in blocks]
    assert mod_calls[0] == 2 * len(blocks)
    for g, w in zip(got, want):
        assert torch.equal(g, w)

    # Uninstall restores original fn_ref.forward while keeping Diffusers offload hooks intact
    assert R.uninstall(model) == len(blocks)
    assert all(R._FORWARD_MARK not in b.__dict__ for b in blocks)
    assert all(R._HOOK_TARGET_ATTR not in b.__dict__ for b in blocks)
    assert all("forward" in b.__dict__ for b in blocks)
    mod_calls[0] = 0
    with torch.no_grad():
        after = [b(x, temb, idx, rotary_emb) for b in blocks]
    assert mod_calls[0] == 0
    for a, w in zip(after, want):
        assert torch.equal(a, w)

    # Kill switch skips hooked blocks
    monkeypatch.setenv(R.ROW_MOD_STREAMED_ENV, "0")
    assert R.install(model) == 0
    monkeypatch.delenv(R.ROW_MOD_STREAMED_ENV)

    # An external wrapper placed on top of the Diffusers hook must be left untouched
    saved_outer = blocks[0].forward
    blocks[0].forward = lambda *a, **k: saved_outer(*a, **k)
    assert R.install(model) == len(blocks) - 1
    assert R._FORWARD_MARK not in blocks[0].__dict__
    assert R.uninstall(model) == len(blocks) - 1


def test_uninstall_after_the_offload_hook_was_removed_leaves_no_row_op_forward(monkeypatch):
    """Removing a block's offload hook hands the row-op forward (bound below it) back to the block; uninstall()
    must still clear it, so the block runs its class forward again."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    mod = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
    hooks = pytest.importorskip("diffusers.hooks")
    from diffusers.hooks import group_offloading as go

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _minimax_h3_video_tiny as tiny
    from core.inference import video_minimax_h3_rowmod as R

    model = mod.MiniMaxH3Transformer3DModel(**tiny.TINY_TRANSFORMER).eval()
    blocks = list(model.transformer_blocks)
    hooks.apply_group_offloading(
        model,
        onload_device = torch.device("cpu"),
        offload_device = torch.device("cpu"),
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert R.install(model) == len(blocks)
    blocks[0]._diffusers_hook.remove_hook(go._GROUP_OFFLOADING, recurse = False)
    assert getattr(blocks[0].__dict__.get("forward"), "__func__", None) is R._row_mod_block_forward
    assert R.uninstall(model) == len(blocks)
    assert "forward" not in blocks[0].__dict__
    assert all("forward" in b.__dict__ for b in blocks[1:])


def test_a_fifty_block_streamed_h3_denoiser_engages_every_block_below_its_hooks(
    monkeypatch, caplog
):
    """The shipped H3 video denoiser has 50 blocks; every one carries a group_offloading hook when it streams."""
    import logging

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    mod = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
    hooks = pytest.importorskip("diffusers.hooks")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _minimax_h3_video_tiny as tiny
    from core.inference import video_minimax_h3_rowmod as R

    model = mod.MiniMaxH3Transformer3DModel(**{**tiny.TINY_TRANSFORMER, "num_layers": 50}).eval()
    hooks.apply_group_offloading(
        model,
        onload_device = torch.device("cpu"),
        offload_device = torch.device("cpu"),
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    log = logging.getLogger("h3_rowmod_test")
    with caplog.at_level(logging.INFO, logger = "h3_rowmod_test"):
        assert R.install(model, logger = log) == 50
    assert "on 50 blocks (50 below offload hooks)" in caplog.text
    assert R.uninstall(model) == 50
    monkeypatch.setenv(R.ROW_MOD_STREAMED_ENV, "0")
    assert R.install(model) == 0
