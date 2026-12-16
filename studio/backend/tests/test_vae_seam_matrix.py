# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""VAE split-decode routes x device branches on CPU (``_seam_cells``); ``fast`` cells run on every PR, the rest are ``slow``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

sys.path.insert(0, str(Path(__file__).resolve().parent))

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _seam_cells as S  # noqa: E402


def _has(module: str, attr: str = "") -> bool:
    import importlib
    try:
        mod = importlib.import_module(f"core.inference.{module}")
    except ImportError:
        return False
    return not attr or hasattr(mod, attr)


# Live bugs: strict xfail until the fix is in the tree; keyed on its presence, so either landing order stays green.
_MPS_FIXED = _has("diffusion_vae_strips", "_put")
_VIDEO_FIXED = _has("video_vae_seamfree_tiles")
KNOWN_BAD = {
    ("full_map_strips", br): "unsloth#23730 (MPS strip corruption), fixed by #23753"
    for br in ("mps_bf16_readfault", "mps_bf16_writefault", "mps_fp16_writefault")
    if not _MPS_FIXED
}
KNOWN_BAD_FAMILY = {
    # diffusers' stock video tiles seam, as the Qwen-Image VAEs had before #12696 / #12736.
    (
        "video_tiles",
        fam,
    ): f"{fam}: diffusers' stock video tiles seam (fixed by video_vae_seamfree_tiles)"
    for fam in ("wan21_a14b", "wan22_5b_cosmos3", "hv15")
    if not _VIDEO_FIXED
}


def _known_bad(cell):
    return KNOWN_BAD.get((cell.route, cell.branch)) or KNOWN_BAD_FAMILY.get(
        (cell.route, cell.family)
    )


def _param(cell):
    marks = [] if cell.fast else [pytest.mark.slow]
    reason = _known_bad(cell)
    if reason:
        marks.append(pytest.mark.xfail(reason = reason, strict = True))
    return pytest.param(cell, id = cell.id, marks = marks)


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (
        "UNSLOTH_FLUX_VAE_FULL_MAP", "UNSLOTH_FLUX_VAE_STRIPS", "UNSLOTH_DIFFUSION_VAE_WIDE_TILES",
        "UNSLOTH_DIFFUSION_VAE_MAX_TILE", "UNSLOTH_VIDEO_VAE_WIDE_TILES", "UNSLOTH_VIDEO_VAE_UNTILED",
        "UNSLOTH_DIFFUSION_VAE_CANVAS", "UNSLOTH_VIDEO_VAE_MPS_PERTAP", "UNSLOTH_VIDEO_VAE_ROCM_PERTAP",
    ):  # fmt: skip
        monkeypatch.delenv(name, raising = False)


def _shard(cells):
    import os

    spec = os.environ.get("SEAM_SHARD", "").strip()
    if not spec:
        return cells
    i, n = (int(x) for x in spec.split("/"))
    return [c for k, c in enumerate(cells) if k % n == i]


@pytest.mark.parametrize("cell", [_param(c) for c in _shard(S.matrix())])
def test_split_decode_matches_the_whole_map(cell, monkeypatch):
    res = S.run_cell(cell, monkeypatch)
    if res.skipped:
        pytest.skip(res.skipped)
    assert S.engaged(cell, res), f"the route under test did not run: {res.route} {res.note}"
    v = res.verdict
    assert v.ok, f"{cell.id}: {'; '.join(v.why)} (route {res.route}; {res.note})"


def test_the_mps_fault_model_reaches_the_band_reads_and_writes(monkeypatch):
    """The emulated Metal defect must hit main's strip path (else the MPS cells prove nothing about #23730)."""
    cell = S.Cell(
        "kl_flux1_zimage", "full_map_strips", "mps_bf16_readfault", (40, 56, S.STRIPS_FORCED)
    )
    res = S.run_cell(cell, monkeypatch)
    assert res.route in ("full_map_strips", "stock_whole_forward")
    if res.route == "full_map_strips":
        assert res.fault_hits > 0


def test_fake_device_reports_the_device_and_keeps_cpu_data(monkeypatch):
    import _seam_harness as H

    conv = torch.nn.Conv2d(3, 4, 3)
    with H.fake_device("mps", monkeypatch) as _:
        H.to_fake(conv, "mps")
        x = H.to_fake(torch.randn(1, 3, 8, 8), "mps")
        y = conv(x)
        e = torch.empty(2, device = y.device)
        assert y.device.type == "mps" and y.is_mps and conv.weight.device.type == "mps"
        assert e.device.type == "mps" and bool(torch.isnan(e).all())
    assert torch.equal(
        H.plain(y), torch.nn.functional.conv2d(H.plain(x), H.plain(conv.weight), H.plain(conv.bias))
    )


def test_the_checks_catch_a_seam_and_an_unwritten_band():
    import _seam_harness as H

    ref = torch.randn(1, 3, 64, 64)
    seam = ref.clone()
    seam[..., 32, :] += 0.5
    band = ref.clone()
    band[..., 40:48, :] = float("nan")
    assert H.check(ref.clone(), ref, tol = 1e-6).ok
    assert not H.check(seam, ref, tol = 1.0, line_tol = 0.1).ok
    assert not H.check(band, ref, tol = 1.0).ok
