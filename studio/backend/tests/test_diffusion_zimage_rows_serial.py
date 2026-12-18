# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A multi-image Z-Image request on a one-card load whose concurrent requests render one at a time (request_batching
serial) renders one image per call, like FLUX.3 (#21506): each image is then the single request's render, on the
batch-1 graphs. Two-card loads keep the batched call their row split spreads. CPU only."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_families as families  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402

JOBS = [("a", 1), ("a", 2), ("a", 3), ("a", 4)]
SERIAL = {"mode": "serial", "reason": "resident weights"}


def _family(name):
    return next(f for f in families._FAMILIES if f.name == name)


class _Backend:
    def __init__(self, policy):
        self.policy = policy

    def request_batching(self):
        return self.policy


class _Pipe:
    """Weak-referenceable, like a real pipeline; no transformer, so no Z-Image CFG split."""


def _rows_alone(
    policy,
    pipe = None,
    name = "z-image",
):
    state = SimpleNamespace(family = _family(name), pipe = pipe if pipe is not None else _Pipe())
    return D.DiffusionBackend._flux3_rows_alone(_Backend(policy), state)


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DIFFUSION_ZIMAGE_ROWS_SERIAL", raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_FLUX3_ROWS_SERIAL", raising = False)
    monkeypatch.setattr(D.batch_idle_race, "racing", lambda: False)
    # the CPU suite stands in for a one-card NVIDIA load; the device gate has its own tests below
    monkeypatch.setattr(D, "_zimage_rows_nvidia", lambda pipe: True, raising = False)


def test_serial_one_card_zimage_renders_one_image_per_call():
    rows_alone = len(JOBS) > 1 and _rows_alone(SERIAL)
    assert rows_alone
    # what generate() then hands the pipeline: one (prompt, seed) per call instead of one 4-row call
    chunks = D._generation_chunks(_family("z-image"), JOBS, 4, rows_alone = rows_alone)
    assert chunks == [[j] for j in JOBS]
    assert D._generation_chunks(_family("z-image"), JOBS, 4) == [JOBS]


@pytest.mark.parametrize("mode", ["measured", "compiled_sizes", "any"])
def test_loads_that_batch_requests_keep_the_batched_call(mode):
    assert not _rows_alone({"mode": mode, "reason": "x"})


def test_races_and_kill_switch_keep_rows(monkeypatch):
    from core.inference import diffusion_cuda_graph as cuda_graph

    with cuda_graph.batch_rows(4):
        assert not _rows_alone(SERIAL)
    monkeypatch.setattr(D.batch_idle_race, "racing", lambda: True)
    assert not _rows_alone(SERIAL)
    monkeypatch.setattr(D.batch_idle_race, "racing", lambda: False)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_ZIMAGE_ROWS_SERIAL", "0")
    assert not _rows_alone(SERIAL)
    # the FLUX.3 switch is FLUX.3's own
    monkeypatch.delenv("UNSLOTH_DIFFUSION_ZIMAGE_ROWS_SERIAL")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_FLUX3_ROWS_SERIAL", "0")
    assert _rows_alone(SERIAL)


def test_two_card_zimage_keeps_the_batched_call(monkeypatch):
    pipe = _Pipe()
    assert _rows_alone(SERIAL, pipe)
    mg._PLACEMENTS[pipe] = {"primary": "cuda:0", "secondary": "cuda:1", "moved": ["text_encoder"]}
    try:
        assert not _rows_alone(SERIAL, pipe)
    finally:
        mg._PLACEMENTS.pop(pipe, None)
    mg._CFG_ROUTERS[pipe] = object()
    try:
        assert not _rows_alone(SERIAL, pipe)
    finally:
        mg._CFG_ROUTERS.pop(pipe, None)


def test_one_card_zimage_with_the_cfg_split_armed_renders_rows_alone(monkeypatch):
    # "diffusion.zimage_cfg_split: armed" is logged on every one-card load (RTX 4090 / 5090): it is not a second card
    monkeypatch.setattr(D, "zimage_cfg_split_status", lambda p: {"armed": True}, raising = False)
    pipe = _Pipe()
    assert D._zimage_rows_spread(pipe) is False
    assert _rows_alone(SERIAL, pipe)


def test_other_families_are_untouched():
    for name in ("flux.2-klein", "qwen-image-2.1"):
        if any(f.name == name for f in families._FAMILIES):
            assert not _rows_alone(SERIAL, name = name)


def test_a_one_row_call_draws_the_single_render_noise():
    """A row alone is called with ``generator=[g]`` and one image: diffusers draws the same latents as the single
    render's ``generator=g`` (so each image equals the N1 render of its seed)."""
    import torch

    randn_tensor = pytest.importorskip("diffusers.utils.torch_utils").randn_tensor

    shape = (1, 16, 32, 32)
    solo = randn_tensor(shape, generator = torch.Generator().manual_seed(7), dtype = torch.float32)
    row = randn_tensor(shape, generator = [torch.Generator().manual_seed(7)], dtype = torch.float32)
    assert torch.equal(solo, row)


def _torch_stub(
    monkeypatch,
    *,
    hip,
    cuda,
    device,
    version = "2.9.0+cu128",
):
    import torch

    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    param = SimpleNamespace(device = SimpleNamespace(type = device))
    pipe = _Pipe()
    pipe.transformer = SimpleNamespace(parameters = lambda: iter([param]))
    # a stub transformer has no Z-Image CFG split to report: only the device gate decides here
    monkeypatch.setattr(D, "_zimage_rows_spread", lambda pipe, guided = True: False, raising = False)
    return pipe


@pytest.mark.parametrize(
    "hip, cuda, device, expected",
    [
        (None, True, "cuda", True),  # NVIDIA CUDA: rows one per call
        ("6.4", True, "cuda", False),  # ROCm (gfx1151): no measurement, batched call kept
        ("", True, "cuda", False),  # AMD SDK / Radeon wheel: hip unset, rocm in the version tag
        (None, False, "mps", False),  # Apple MPS: batched call kept
        (None, True, "cpu", False),  # a CPU-placed denoiser: batched call kept
    ],
)
def test_rows_alone_is_limited_to_nvidia_cuda(monkeypatch, hip, cuda, device, expected):
    monkeypatch.undo()
    monkeypatch.delenv("UNSLOTH_DIFFUSION_ZIMAGE_ROWS_SERIAL", raising = False)
    monkeypatch.setattr(D.batch_idle_race, "racing", lambda: False)
    version = "2.9.0+rocm7.0" if hip == "" else "2.9.0+cu128"
    pipe = _torch_stub(monkeypatch, hip = hip or None, cuda = cuda, device = device, version = version)
    assert D._zimage_rows_nvidia(pipe) is expected
    assert _rows_alone(SERIAL, pipe = pipe) is expected


def test_a_pipe_without_a_transformer_keeps_the_batched_call(monkeypatch):
    monkeypatch.undo()
    assert D._zimage_rows_nvidia(_Pipe()) is False
