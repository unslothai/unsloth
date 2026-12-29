# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2 / 2.3 VAE decode without tile seams (video_ltx2_vae_tiles) and the ltx-2 untiled estimate."""

from __future__ import annotations

import os
import types

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
if not hasattr(diffusers, "AutoencoderKLLTX2Video"):
    pytest.skip("diffusers without LTX-2", allow_module_level = True)

from core.inference import video_ltx2_vae_tiles as vt  # noqa: E402
from core.inference import video_vae_untiled as U  # noqa: E402

GIB = 2**30


def _ltx_vae():
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLLTX2Video(
        in_channels = 3,
        out_channels = 3,
        latent_channels = 8,
        block_out_channels = (8, 8, 8, 8),
        decoder_block_out_channels = (8, 16, 32),
        layers_per_block = (1, 1, 1, 1, 1),
        decoder_layers_per_block = (1, 1, 1, 1),
        spatial_compression_ratio = 32,
        temporal_compression_ratio = 8,
    ).eval()
    assert vae.spatial_compression_ratio == 32
    return vae


def _line_error(x, ref):
    d = (x - ref).abs().mean(1)[0]
    return max(float(d.mean(1).max()), float(d.mean(2).max()))


def _decode(vae, z, *args, **kwargs):
    with torch.no_grad():
        return vae.decode(z, *args, return_dict = False, **kwargs)[0]


@pytest.fixture
def free(monkeypatch):
    """Set the free bytes the planner sees."""
    box = {"bytes": 0}
    monkeypatch.setattr(vt, "_free_bytes", lambda device: box["bytes"])
    monkeypatch.delenv(vt.WIDE_TILES_ENV, raising = False)
    monkeypatch.delenv(U.UNTILED_ENV, raising = False)
    return box


def test_tight_memory_tiles_have_no_seam_lines(free, monkeypatch):
    vae = _ltx_vae()
    z = torch.randn(1, 8, 2, 22, 38, generator = torch.Generator().manual_seed(1))
    vae.use_tiling = False
    untiled = _decode(vae, z)
    vae.enable_tiling()
    stock = _decode(vae, z)
    free["bytes"] = 0
    assert vt.install(vae)
    wide = _decode(vae, z)
    assert vae._unsloth_last_decode_tile == (16, 16)
    assert wide.shape == untiled.shape == stock.shape
    stock_err, wide_err = _line_error(stock, untiled), _line_error(wide, untiled)
    assert stock_err > 3 * wide_err, (stock_err, wide_err)
    monkeypatch.setenv(vt.WIDE_TILES_ENV, "0")
    assert torch.equal(_decode(vae, z), stock)


def test_whole_latent_fits_decodes_untiled(free, monkeypatch):
    vae = _ltx_vae()
    z = torch.randn(1, 8, 2, 16, 24, generator = torch.Generator().manual_seed(2))
    vae.use_tiling = False
    untiled = _decode(vae, z)
    vae.enable_tiling()
    assert vt.install(vae)
    free["bytes"] = 1000 * GIB
    assert torch.equal(_decode(vae, z), untiled)
    assert vae._unsloth_last_decode_tile == (16, 24)
    assert vae._unsloth_wide_tiles_stats["untiled"] == 1
    monkeypatch.setenv(U.UNTILED_ENV, "0")
    _decode(vae, z)
    assert vae._unsloth_last_decode_tile != (16, 24)


def test_more_free_memory_means_fewer_larger_tiles(free, monkeypatch):
    vae = _ltx_vae()
    monkeypatch.setattr(vt, "_itemsize", lambda vae: 2)
    z = torch.zeros(1, 128, 16, 22, 38)
    for fused in (False, True):
        vae._unsloth_vae_fused_installed = int(fused)
        sizes = []
        for gib in (0, 4, 6, 7, 9, 12, 20):
            tile = vt.plan_tiles(vae, z, free = gib * GIB)
            n = len(vt.tile_starts(22, tile[0])) * len(vt.tile_starts(38, tile[1]))
            need = vt.tile_bytes(121, *tile, fused = fused) * vt._MARGIN + vt._MARGIN_BYTES
            accum = 0 if n == 1 else 4 * 3 * 121 * 704 * 1216
            if tile != (16, 16):
                assert need + accum <= gib * GIB
            sizes.append(n)
        assert sizes == sorted(sizes, reverse = True) and sizes[0] > 1 and sizes[-1] == 1, sizes


def test_temb_and_causal_reach_every_tile(free):
    vae = _ltx_vae()
    vae.enable_tiling()
    assert vt.install(vae)
    seen = []
    decoder = vae.decoder
    forward = decoder.forward

    def spy(
        x,
        temb = None,
        causal = None,
    ):
        seen.append((temb, causal))
        return forward(x, temb, causal = causal)

    decoder.forward = spy
    temb = torch.tensor([0.05])
    _decode(vae, torch.randn(1, 8, 1, 16, 40), temb, causal = False)
    assert len(seen) > 1 and all(t is temb and c is False for t, c in seen)


@pytest.mark.parametrize(
    "error",
    [
        lambda: torch.cuda.OutOfMemoryError("fake"),
        # CPU tiles plan from host RAM; Windows refuses past its commit limit with this, not an OOM type
        lambda: RuntimeError(
            "[enforce fail at alloc_cpu.cpp:117] data. DefaultCPUAllocator: not enough memory: "
            "you tried to allocate 123 bytes."
        ),
        # Linux / macOS: posix_memalign's ENOMEM
        lambda: RuntimeError(
            "[enforce fail at alloc_cpu.cpp:127] err == 0. DefaultCPUAllocator: can't allocate memory: "
            "you tried to allocate 123 bytes. Error code 12 (Cannot allocate memory)"
        ),
    ],
    ids = ["cuda", "cpu_allocator", "posix_allocator"],
)
def test_oom_retries_in_stock_size_tiles(free, monkeypatch, error):
    vae = _ltx_vae()
    z = torch.randn(1, 8, 1, 22, 38)
    vae.enable_tiling()
    assert vt.install(vae)
    free["bytes"] = 1000 * GIB
    calls = []
    real = vt._decode_tiles

    def flaky(
        vae_,
        z_,
        temb,
        causal,
        th,
        tw,
        fp32_accum = True,
    ):
        calls.append((th, tw, fp32_accum))
        if len(calls) == 1:
            raise error()
        return real(vae_, z_, temb, causal, th, tw, fp32_accum)

    monkeypatch.setattr(vt, "_decode_tiles", flaky)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    out = _decode(vae, z)
    assert calls == [(22, 38, True), (16, 16, False)] and out.shape[-2:] == (704, 1216)
    assert vae._unsloth_wide_tiles_stats["oom_fallback"] == 1


@pytest.mark.parametrize("free_bytes, fp32_accum", [(0, False), (None, False), (1000 * GIB, True)])
def test_fp32_accumulator_only_when_budgeted(free, monkeypatch, free_bytes, fp32_accum):
    vae = _ltx_vae().to(torch.bfloat16)
    z = torch.randn(1, 8, 1, 22, 38, dtype = torch.bfloat16)
    vae.enable_tiling()
    assert vt.install(vae)
    free["bytes"] = free_bytes
    monkeypatch.setenv(U.UNTILED_ENV, "0")
    seen = []
    zeros = torch.zeros

    def spy(*args, **kwargs):
        seen.append(kwargs.get("dtype"))
        return zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", spy)
    out = _decode(vae, z)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()
    assert (torch.float32 if fp32_accum else torch.bfloat16) in seen
    assert (torch.bfloat16 if fp32_accum else torch.float32) not in seen


def test_repeat_tiled_decode_reuses_its_blend_weights(free, monkeypatch):
    vae = _ltx_vae()
    z = torch.randn(1, 8, 2, 22, 38, generator = torch.Generator().manual_seed(1))
    vae.enable_tiling()
    free["bytes"] = 0
    assert vt.install(vae)
    real, calls = vt.axis_weights, []
    monkeypatch.setattr(vt, "axis_weights", lambda *a: calls.append(a) or real(*a))
    first = _decode(vae, z)
    assert vae._unsloth_last_decode_tile == (16, 16) and len(calls) == 2
    second = _decode(vae, z)
    assert len(calls) == 2 and torch.equal(first, second)
    for (starts, tile, length, scale, _t, device), got in zip(
        calls, vae.__dict__[vt._WEIGHTS_ATTR].values()
    ):
        want = real(starts, tile, length, scale, torch, device)
        assert all(torch.equal(a, b) and a.device == b.device for a, b in zip(got, want))
    vt.uninstall(vae)
    assert vt._WEIGHTS_ATTR not in vae.__dict__


def test_install_is_scoped_idempotent_and_reversible(monkeypatch):
    monkeypatch.delenv(vt.WIDE_TILES_ENV, raising = False)
    vae = _ltx_vae()
    assert vt.install(vae) and vt.install(vae)
    assert "tiled_decode" in vae.__dict__
    vt.uninstall(vae)
    assert "tiled_decode" not in vae.__dict__
    monkeypatch.setenv(vt.WIDE_TILES_ENV, "0")
    assert not vt.install(_ltx_vae())
    monkeypatch.delenv(vt.WIDE_TILES_ENV)
    assert not vt.install(
        diffusers.AutoencoderKLWan(base_dim = 8, z_dim = 4, dim_mult = [1, 1], num_res_blocks = 1)
    )


@pytest.mark.parametrize("length", list(range(1, 130)))
def test_tile_layout_full_tiles_and_weights_sum_to_one(length):
    for tile in sorted({16, 20, 24, 32, max(16, length - 1)}):
        starts = vt.tile_starts(length, tile)
        if length > tile:
            assert starts[0] == 0 and starts[-1] + tile == length
            assert all(tile - (b - a) >= vt.OVERLAP_LATENTS for a, b in zip(starts, starts[1:]))
        weights = vt.axis_weights(starts, tile, length, 4, torch, "cpu")
        total = torch.zeros(length * 4, dtype = torch.float64)
        for s, w in zip(starts, weights):
            total[s * 4 : s * 4 + w.numel()] += w.double()
        assert torch.allclose(total, torch.ones_like(total), atol = 1e-6)


MEASURED = {
    (768, 512, 25): 1011,
    (768, 512, 121): 4755,
    (1216, 704, 49): 4239,
    (1216, 704, 121): 10352,
    (896, 896, 121): 9708,
    (1216, 704, 241): 20541,
}


@pytest.mark.parametrize("shape,peak", list(MEASURED.items()))
def test_ltx2_untiled_estimate_covers_measured_peaks(shape, peak):
    w, h, frames = shape
    latent = (1, 128, (frames - 1) // 8 + 1, h // 32, w // 32)
    need = U.untiled_decode_bytes("ltx-2", latent, itemsize = 2)
    assert need is not None and peak * 2**20 <= need <= 1.2 * peak * 2**20
    assert vt.tile_bytes(frames, h // 32, w // 32) == need
    assert U.untiled_decode_bytes("ltx-2", latent, itemsize = 4) == 2 * need


class _FakeLTX:
    def __init__(self):
        self.decoder = torch.nn.Conv3d(1, 1, 1).to(torch.bfloat16)
        self.use_tiling = True
        self.calls = []

    def decode(
        self,
        z,
        temb = None,
        return_dict = False,
    ):
        self.calls.append((self.use_tiling, temb))
        return ("tiled" if self.use_tiling else "untiled",)


def test_resident_ltx2_decodes_untiled_when_it_fits(monkeypatch):
    import types

    monkeypatch.delenv(U.UNTILED_ENV, raising = False)
    monkeypatch.setenv(
        U.STICKY_PLAN_ENV, "0"
    )  # the gate itself, per call (a kept plan would repeat the first)
    z = torch.zeros(1, 128, 16, 22, 38)
    need = U.untiled_decode_bytes("ltx-2", tuple(z.shape), itemsize = 2)
    vae = _FakeLTX()
    monkeypatch.setattr(U, "_free_bytes", lambda device: 100 * GIB)
    assert U.install_untiled_decode(types.SimpleNamespace(vae = vae), "ltx-2")
    assert vae.decode(z, "t", return_dict = False) == ("untiled",) and vae.calls == [(False, "t")]
    monkeypatch.setattr(U, "_free_bytes", lambda device: int(need * 1.25 + 2 * GIB) - 1)
    assert vae.decode(z, "t") == ("tiled",)


def test_video_load_installs_wide_tiles_on_every_tiling_load():
    src = open(os.path.join(os.path.dirname(vt.__file__), "video.py"), encoding = "utf-8").read()
    tiling = src.index("pipe.vae.enable_tiling()")
    install = src.index("from .video_ltx2_vae_tiles import install")
    resident = src.index("from .video_vae_untiled import install_untiled_decode")
    assert tiling < install < resident


def test_axis_weights_share_the_image_tile_blend(monkeypatch):
    calls = []
    monkeypatch.setattr(vt, "_axis_weights", lambda *args: calls.append(args) or "weights")
    assert vt.axis_weights([0, 22], 16, 38, 4, torch, "mps") == "weights"
    assert calls == [([0, 22], 16, 38, 4, torch, "mps", vt.MARGIN_LATENTS, vt.RAMP_LATENTS)]


def _old_tiles(vae, z, th, tw, monkeypatch):
    monkeypatch.setattr(vt, "_host_band_output", lambda *a: False)
    with torch.no_grad():
        return vt._decode_tiles(vae, z, None, False, th, tw, True)


@pytest.mark.parametrize(
    "shape, tile",
    [
        ((1, 8, 2, 22, 38), (22, 16)),  # one row of tiles: column bands
        ((1, 8, 1, 30, 38), (16, 16)),  # 3 x 4 tiles, rows 14-15 shared by three tiles
        ((1, 8, 1, 30, 22), (16, 22)),  # one column of tiles: row bands
        ((2, 8, 1, 22, 38), (16, 22)),  # batch 2, 2 x 2 tiles
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_banded_output_is_bit_identical_to_the_full_accumulator(monkeypatch, shape, tile, dtype):
    vae = _ltx_vae().to(dtype)
    z = torch.randn(*shape, generator = torch.Generator().manual_seed(3)).to(dtype)
    ref = _old_tiles(vae, z, *tile, monkeypatch)
    monkeypatch.setattr(vt, "_host_band_output", lambda *a: True)
    zeros, seen = torch.zeros, []

    def spy(*args, **kwargs):
        seen.append(tuple(args[0]) if args and isinstance(args[0], tuple) else args)
        return zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", spy)
    to_host, moved = vt._to_host, []
    monkeypatch.setattr(
        vt, "_to_host", lambda c, t, *a: moved.append(c.is_contiguous()) or to_host(c, t, *a)
    )
    with torch.no_grad():
        out = vt._decode_tiles(vae, z, None, False, *tile, True)
    hs, ws = vt.tile_starts(shape[-2], tile[0]), vt.tile_starts(shape[-1], tile[1])
    assert all(moved) and len(moved) == len(hs if len(hs) > 1 else ws) - 1
    assert out.dtype == ref.dtype and out.shape == ref.shape
    assert torch.equal(out, ref)
    assert seen and len(set(seen)) == 1  # one band shape per band, never the clip
    band = seen[0]
    h, w = ref.shape[-2:]
    assert band[:3] == tuple(ref.shape[:3])
    assert (band[-2] < h and band[-1] == w) or (band[-2] == h and band[-1] < w)


def test_banded_output_needs_a_discrete_card_host_room_and_the_switch(monkeypatch):
    import core.inference.diffusion_memory as dm
    import core.inference.host_pinning as hp

    vae = _ltx_vae()
    cpu_z = torch.zeros(1, 8, 16, 22, 40)

    class _Z:
        shape, device = cpu_z.shape, torch.device("cuda", 0)

    monkeypatch.delenv(vt.BANDED_OUTPUT_ENV, raising = False)
    monkeypatch.setattr(hp, "device_is_integrated", lambda device = None: False)
    monkeypatch.setattr(dm, "_allocatable_host_memory_mib", lambda keep_mib = 0: 64 * 1024)
    assert vt._host_band_output(vae, _Z(), 32, 2)
    assert not vt._host_band_output(vae, cpu_z, 32, 2)
    monkeypatch.setenv(vt.BANDED_OUTPUT_ENV, "0")
    assert not vt._host_band_output(vae, _Z(), 32, 2)
    monkeypatch.delenv(vt.BANDED_OUTPUT_ENV)
    # 0.61 GiB clip: below reserve + clip
    monkeypatch.setattr(dm, "_allocatable_host_memory_mib", lambda keep_mib = 0: 4 * 1024 + 600)
    assert not vt._host_band_output(vae, _Z(), 32, 2)
    monkeypatch.setattr(dm, "_allocatable_host_memory_mib", lambda keep_mib = 0: None)
    assert not vt._host_band_output(vae, _Z(), 32, 2)
    monkeypatch.setattr(dm, "_allocatable_host_memory_mib", lambda keep_mib = 0: 64 * 1024)
    monkeypatch.setattr(hp, "device_is_integrated", lambda device = None: True)
    assert not vt._host_band_output(vae, _Z(), 32, 2)
    monkeypatch.setattr(hp, "device_is_integrated", lambda device = None: False)
    monkeypatch.setattr(torch.version, "hip", "6.4", raising = False)
    assert not vt._host_band_output(vae, _Z(), 32, 2)


def test_unbudgeted_decode_never_bands(monkeypatch):
    vae = _ltx_vae().to(torch.bfloat16)
    z = torch.randn(1, 8, 1, 22, 38).to(torch.bfloat16)
    monkeypatch.setattr(vt, "_host_band_output", lambda *a: True)
    monkeypatch.setattr(
        vt, "_decode_bands", lambda *a: pytest.fail("banded without an fp32 accumulator")
    )
    with torch.no_grad():
        out = vt._decode_tiles(vae, z, None, False, 16, 16, False)
    assert out.dtype == torch.bfloat16


def test_banded_pricing_picks_fewer_wider_tiles_and_lowers_admission(monkeypatch):
    import core.inference.diffusion_memory as dm
    import core.inference.host_pinning as hp

    vae = _ltx_vae()
    vae.enable_tiling()
    assert vt.install(vae)
    vae._unsloth_vae_fused_installed = 1
    monkeypatch.setattr(vt, "_itemsize", lambda _vae: 2)
    monkeypatch.setattr(vt, "frame_chunked", lambda *a, **k: True)
    monkeypatch.setattr(vt, "_final_stage_chunks", lambda *a, **k: True)
    monkeypatch.setattr(vt, "chunk_workspace_mib", lambda *a, **k: 403.2)
    monkeypatch.setattr(hp, "device_is_integrated", lambda device = None: False)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 64 * 1024)
    monkeypatch.setattr(vt, "_expandable_segments_live", lambda: True)
    monkeypatch.delenv(vt.BANDED_OUTPUT_ENV, raising = False)
    monkeypatch.delenv(vt.BANDED_PRICE_ENV, raising = False)
    monkeypatch.delenv(U.UNTILED_ENV, raising = False)

    cuda_dev = torch.device("cuda", 0)

    class _Z:
        def __init__(self, shape, device):
            self.shape = shape
            self.device = device

    z_704 = _Z((1, 128, 31, 22, 40), cuda_dev)
    tile_banded = vt.plan_tiles(vae, z_704, free = int(7.5 * GIB))
    assert tile_banded == (22, 24)
    assert len(vt.tile_starts(22, tile_banded[0])) * len(vt.tile_starts(40, tile_banded[1])) == 2

    monkeypatch.setenv(vt.BANDED_PRICE_ENV, "0")
    tile_full = vt.plan_tiles(vae, z_704, free = int(7.5 * GIB))
    assert tile_full == (22, 19)
    assert len(vt.tile_starts(22, tile_full[0])) * len(vt.tile_starts(40, tile_full[1])) == 3

    monkeypatch.delenv(vt.BANDED_PRICE_ENV, raising = False)
    z_1088 = _Z((1, 128, 31, 34, 60), cuda_dev)
    t_b, ok_b = vt._plan(vae, z_1088, free = 9 * GIB)
    tiles_b = len(vt.tile_starts(34, t_b[0])) * len(vt.tile_starts(60, t_b[1]))
    assert ok_b and tiles_b <= 8
    price_banded = vt.admission_decode_mib(
        vae, width = 1920, height = 1088, frames = 241, free_mib = 9 * 1024, device = cuda_dev
    )
    monkeypatch.setenv(vt.BANDED_PRICE_ENV, "0")
    t_f, ok_f = vt._plan(vae, z_1088, free = 9 * GIB)
    tiles_f = len(vt.tile_starts(34, t_f[0])) * len(vt.tile_starts(60, t_f[1]))
    assert ok_f and tiles_f >= 18 and tiles_b * 2 <= tiles_f
    price_full = vt.admission_decode_mib(
        vae, width = 1920, height = 1088, frames = 241, free_mib = 9 * 1024, device = cuda_dev
    )
    assert price_banded is not None and price_full is not None
    # 6 GiB on 1920x1088x241: bands reach only the floor tile, so admission prices it as main.
    monkeypatch.delenv(vt.BANDED_PRICE_ENV, raising = False)
    price_6g_banded = vt.admission_decode_mib(
        vae, width = 1920, height = 1088, frames = 241, free_mib = 6 * 1024, device = cuda_dev
    )
    monkeypatch.setenv(vt.BANDED_PRICE_ENV, "0")
    price_6g_full = vt.admission_decode_mib(
        vae, width = 1920, height = 1088, frames = 241, free_mib = 6 * 1024, device = cuda_dev
    )
    assert price_6g_banded is not None and price_6g_full is not None
    assert price_6g_banded == price_6g_full
    monkeypatch.delenv(vt.BANDED_PRICE_ENV, raising = False)
    price_20g_banded = vt.admission_decode_mib(
        vae, width = 1920, height = 1088, frames = 241, free_mib = 20 * 1024, device = cuda_dev
    )
    monkeypatch.setenv(vt.BANDED_PRICE_ENV, "0")
    price_20g_full = vt.admission_decode_mib(
        vae, width = 1920, height = 1088, frames = 241, free_mib = 20 * 1024, device = cuda_dev
    )
    assert price_20g_banded is not None and price_20g_full is not None
    assert price_20g_full > price_20g_banded + 2500

    monkeypatch.delenv(vt.BANDED_PRICE_ENV, raising = False)
    assert vt.plan_tiles(
        vae, _Z((1, 128, 31, 22, 40), torch.device("cpu")), free = int(7.5 * GIB)
    ) == (22, 19)
    monkeypatch.setenv(vt.BANDED_OUTPUT_ENV, "0")
    assert vt.plan_tiles(vae, z_704, free = int(7.5 * GIB)) == (22, 19)
    monkeypatch.delenv(vt.BANDED_OUTPUT_ENV, raising = False)
    monkeypatch.setattr(hp, "device_is_integrated", lambda device = None: True)
    assert vt.plan_tiles(vae, z_704, free = int(7.5 * GIB)) == (22, 19)

    monkeypatch.setattr(hp, "device_is_integrated", lambda device = None: False)
    monkeypatch.setattr(vt, "_expandable_segments_live", lambda: False)
    assert vt.plan_tiles(vae, z_704, free = int(7.5 * GIB)) == (22, 19)


def test_band_pricing_counts_last_band_beside_full_clip_output():
    band, peak = vt._band_accum_and_handoff(1, 241, 34, 60, 34, 19, 32, 2)
    full = 2 * 3 * 241 * 34 * 32 * 60 * 32
    assert band == 4 * 3 * 241 * 34 * 32 * 19 * 32
    assert peak >= band + full


def test_banded_pricing_keeps_a_reserved_memory_margin(monkeypatch):
    import core.inference.diffusion_memory as dm
    import core.inference.host_pinning as hp

    vae = _ltx_vae()
    vae.enable_tiling()
    assert vt.install(vae)
    vae._unsloth_vae_fused_installed = 1
    monkeypatch.setattr(vt, "_itemsize", lambda _vae: 2)
    monkeypatch.setattr(vt, "frame_chunked", lambda *a, **k: True)
    monkeypatch.setattr(vt, "_final_stage_chunks", lambda *a, **k: True)
    monkeypatch.setattr(hp, "device_is_integrated", lambda device = None: False)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 64 * 1024)
    monkeypatch.setattr(vt, "_expandable_segments_live", lambda: True)
    for env in (vt.BANDED_OUTPUT_ENV, vt.BANDED_PRICE_ENV, U.UNTILED_ENV):
        monkeypatch.delenv(env, raising = False)

    class _Z:
        shape = (1, 128, 31, 22, 40)
        device = torch.device("cuda", 0)

    assert vt._BANDED_RESERVE_MARGIN_BYTES >= 256 * 2**20
    tile = vt.plan_tiles(vae, _Z(), free = 6 * GIB)
    th, tw = tile
    band, handoff = vt._band_accum_and_handoff(1, 241, 22, 40, th, tw, 32, 2)
    need = vt.tile_bytes(241, th, tw, 1, 2, True, True) * vt._MARGIN + vt._MARGIN_BYTES
    assert max(need + band, handoff) + vt._BANDED_RESERVE_MARGIN_BYTES <= 6 * GIB
    assert tile == (22, 16)
    monkeypatch.setattr(vt, "_BANDED_RESERVE_MARGIN_BYTES", 0)
    assert vt.plan_tiles(vae, _Z(), free = 6 * GIB) == (22, 19)
    monkeypatch.setattr(vt, "_BANDED_RESERVE_MARGIN_BYTES", 256 * 2**20)
    monkeypatch.setenv(vt.BANDED_PRICE_ENV, "0")
    assert vt.plan_tiles(vae, _Z(), free = 6 * GIB) == (16, 19)
    monkeypatch.delenv(vt.BANDED_PRICE_ENV, raising = False)
    z_1088 = _Z()
    z_1088.shape = (1, 128, 31, 34, 60)
    banded_plan = vt._plan(vae, z_1088, free = 6 * GIB)
    monkeypatch.setenv(vt.BANDED_PRICE_ENV, "0")
    assert banded_plan == vt._plan(vae, z_1088, free = 6 * GIB) == ((16, 16), False)


class _Mac:
    """Fake Metal: ``free`` GiB left of a 96 GiB working set, ``ram`` GiB of RAM available, ``shared`` for a chat worker."""

    def __init__(
        self,
        monkeypatch,
        free = 60,
        ram = 90,
        shared = None,
        torch_version = "2.14.1",
    ):
        import types

        import core.inference.gpu_residency as gr
        import psutil

        self.free, self.ram, self.shared, self.budget = free, ram, shared, 96
        self.cached = self.flushes = 0
        for name in (U.MPS_FREE_PROBE_ENV, "PYTORCH_MPS_HIGH_WATERMARK_RATIO", U.UNTILED_ENV):
            monkeypatch.delenv(name, raising = False)
        mps = types.SimpleNamespace(
            recommended_max_memory = lambda: self.budget * GIB,
            driver_allocated_memory = lambda: int((96 - self.free + self.cached) * GIB),
            empty_cache = self._flush,
        )
        monkeypatch.setattr(torch, "mps", mps)
        monkeypatch.setattr(torch.backends, "mps", types.SimpleNamespace(is_available = lambda: True))
        monkeypatch.setattr(torch, "__version__", torch_version)
        monkeypatch.setattr(
            psutil,
            "virtual_memory",
            lambda: types.SimpleNamespace(available = self.ram * GIB, total = 128 * GIB),
        )
        monkeypatch.setattr(
            gr,
            "shared_metal_headroom_bytes",
            lambda: None if self.shared is None else self.shared * GIB,
        )

    def _flush(self):
        self.cached, self.flushes = 0, self.flushes + 1


class _MpsLatent:
    device = torch.device("mps")
    is_cuda = False

    def __init__(self, *shape):
        self.shape = shape


def test_mps_free_memory_is_the_smallest_reading(monkeypatch):
    mac = _Mac(monkeypatch, free = 60, ram = 52)
    assert U._free_bytes(torch.device("mps")) == U._free_bytes("mps:0") == 52 * GIB
    mac.ram, mac.shared = 90, 30
    assert U._free_bytes("mps") == 30 * GIB
    mac.shared, mac.free = None, -4
    assert U._free_bytes("mps") == 0
    mac.free, mac.budget = 60, 0  # no Metal limit to read: RAM alone is no answer
    assert U._free_bytes("mps") is None
    mac.budget = 96
    monkeypatch.setenv(U.MPS_FREE_PROBE_ENV, "0")
    assert U._free_bytes("mps") is None


def test_ltx2_tiles_grow_with_a_macs_free_memory(monkeypatch):
    vae = _ltx_vae().to(torch.bfloat16)
    mac = _Mac(monkeypatch)
    clip = _MpsLatent(1, 128, 16, 22, 40)  # 1280x704x121

    def plan(free):
        mac.free = free
        return vt._plan(vae, clip)

    assert plan(60) == ((22, 40), True)  # one pass instead of eight 16 x 16 tiles
    assert plan(26) == ((22, 24), True)
    assert plan(6) == ((16, 16), False)
    mac.free, mac.ram = 60, 6
    assert vt._plan(vae, clip) == ((16, 16), False)
    mac.ram = 90
    monkeypatch.setattr(torch, "__version__", "2.15.0")  # Metal convolutions hold less there
    assert plan(20) == ((22, 40), True)
    monkeypatch.setenv(U.MPS_FREE_PROBE_ENV, "0")
    assert plan(60) == ((16, 16), False)


def test_ltx2_repeat_clip_keeps_its_tiles_when_torch_holds_cached_metal_memory(monkeypatch):
    vae = _ltx_vae().to(torch.bfloat16)
    mac = _Mac(monkeypatch, free = 60)
    clip = _MpsLatent(1, 128, 16, 22, 40)
    assert vt._plan(vae, clip) == ((22, 40), True)
    assert mac.flushes == 0  # one pass fits as it is: the cache stays for the decode
    mac.cached = 50
    assert vt._plan(vae, clip) == ((22, 40), True)
    assert mac.flushes == 1
    monkeypatch.setenv(U.MPS_FREE_PROBE_ENV, "0")
    assert vt._plan(vae, clip) == ((16, 16), False)
    assert mac.flushes == 1


def test_ltx2_tile_that_ran_out_of_metal_memory_is_not_tried_again(monkeypatch):
    vae = _ltx_vae().to(torch.bfloat16)
    vae.enable_tiling()
    assert vt.install(vae)
    _Mac(monkeypatch)
    calls = []

    def decode(
        vae_,
        z_,
        temb,
        causal,
        th,
        tw,
        fp32_accum = True,
    ):
        calls.append((th, tw))
        if th * tw > 256:
            raise RuntimeError("MPS backend out of memory")
        return torch.zeros(1, 3, 9, 64, 64)

    monkeypatch.setattr(vt, "_decode_tiles", decode)
    monkeypatch.setattr(vt, "clear_partial_decode", lambda *a: None)
    clip = _MpsLatent(1, 128, 16, 22, 40)
    vt.tiled_decode(vae, clip, return_dict = False)
    assert calls == [(22, 40), (16, 16)]
    assert vt._plan(vae, clip)[0] != (22, 40)
    assert vt._plan(vae, _MpsLatent(1, 128, 4, 22, 40)) == (
        (22, 40),
        True,
    )  # a shorter clip still fits
    vt.uninstall(vae)
    assert vt._plan(vae, clip) == ((22, 40), True)


def test_hunyuanvideo15_floor_tile_is_priced_on_a_mac(monkeypatch):
    import types

    from core.inference import video_vae_seamfree_tiles as W

    monkeypatch.delenv(W.PRICE_ENV, raising = False)
    mac = _Mac(monkeypatch, free = 12)
    vae = type("AutoencoderKLHunyuanVideo15", (), {})()
    vae.spatial_compression_ratio = 16
    vae.tile_latent_min_height = vae.tile_latent_min_width = 16
    vae.config = types.SimpleNamespace(temporal_compression_ratio = 4, scale_factor_spatial = 16)
    conv = torch.nn.Conv3d(128, 3, 1).to(torch.bfloat16)
    vae.decoder = types.SimpleNamespace(
        conv_out = types.SimpleNamespace(conv = conv),
        parameters = conv.parameters,
        modules = conv.modules,
    )
    clip = _MpsLatent(1, 32, 31, 44, 80)
    assert W.floor_tile_cannot_fit(vae, clip)
    mac.free = 40
    assert not W.floor_tile_cannot_fit(vae, clip)
    mac.cached = 28
    assert not W.floor_tile_cannot_fit(vae, clip)
    assert mac.cached == 0


def test_ltx25_te_worker_hands_back_its_metal_cache(monkeypatch):
    import types

    import core.inference.diffusion_device as dd
    from core.inference import video_ltx25_te_worker as worker

    events = []
    monkeypatch.setattr(dd, "mps_synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(
        torch, "mps", types.SimpleNamespace(empty_cache = lambda: events.append("empty"))
    )
    monkeypatch.delenv(worker.MPS_EMPTY_CACHE_ENV, raising = False)
    worker._empty_accelerator_cache("mps")
    assert events == ["sync", "empty"]
    monkeypatch.setenv(worker.MPS_EMPTY_CACHE_ENV, "0")
    worker._empty_accelerator_cache("mps")
    worker._empty_accelerator_cache("cpu")
    assert events == ["sync", "empty"]


def test_a_full_mac_still_hands_back_its_metal_memory(monkeypatch):
    from core.inference import diffusion_device as dd
    from core.inference import video_ltx25_te_worker as worker

    def full():
        raise RuntimeError("MPS backend out of memory")

    emptied = []
    monkeypatch.setattr(dd, "mps_synchronize", full)
    monkeypatch.setattr(torch, "mps", types.SimpleNamespace(empty_cache = lambda: emptied.append(1)))
    monkeypatch.delenv(worker.MPS_EMPTY_CACHE_ENV, raising = False)
    worker._empty_accelerator_cache("mps")
    assert emptied == [1]
