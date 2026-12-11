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
