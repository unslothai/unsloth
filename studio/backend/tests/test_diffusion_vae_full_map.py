# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""KL VAEs on diffusers' Decoder (FLUX.2 / FLUX.3 and AutoencoderKL: FLUX.1, Z-Image, HiDream, Lumina-2, Chroma,
SDXL) decode a would-be-tiled latent with whole-map GroupNorm stats (diffusion_vae_strips.full_map_decode, torch
fallback off CUDA): tiles cut from a large latent take their own stats and shift colour (2048 px FLUX.3 Klein: 25.6 dB
vs the untiled decode). Eligibility is read off the structure, so a new family on the same pieces qualifies. CPU, tiny
random VAEs."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion_vae_strips as strips  # noqa: E402
from core.inference import diffusion_vae_tiling as vt  # noqa: E402

LATENT = 48  # > the tiny VAEs' 32-latent stock tile, so diffusers tiles it
FULL_MAP_ENV = "UNSLOTH_FLUX_VAE_FULL_MAP"


def _flux2(seed: int = 0):
    cls = getattr(diffusers, "AutoencoderKLFlux2", None)
    if cls is None:
        pytest.skip("diffusers without AutoencoderKLFlux2")
    torch.manual_seed(seed)
    vae = cls(
        in_channels = 3,
        out_channels = 3,
        down_block_types = ("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types = ("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels = (32, 64),
        layers_per_block = 1,
        latent_channels = 8,
        norm_num_groups = 8,
        sample_size = 64,
    ).eval()
    # Random GroupNorm affines and a latent with a strong spatial trend: per-tile stats then differ from the map's.
    with torch.no_grad():
        for m in vae.modules():
            if isinstance(m, torch.nn.GroupNorm):
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.5, 0.5)
    return vae


def _latent(c: int = 8, side: int = LATENT):
    g = torch.Generator().manual_seed(1)
    ramp = torch.linspace(-2, 2, side).view(1, 1, side, 1)
    return torch.randn(1, c, side, side, generator = g) + ramp


def _decode(vae, z, tiled: bool):
    vae.use_tiling = tiled
    with torch.no_grad():
        return vae.decode(z, return_dict = False)[0]


@pytest.fixture
def roomy(monkeypatch):
    """A host reading with room for the whole-map decode (CPU: the planner's host budget)."""
    monkeypatch.setattr(vt, "_host_free_mib", lambda vae, z: (64 * 1024.0, 1.0))
    monkeypatch.delenv(FULL_MAP_ENV, raising = False)
    monkeypatch.delenv(vt.MAX_TILE_ENV, raising = False)


@pytest.mark.parametrize("tile_budget", [None, 32 * 32])
def test_tiled_flux2_decode_matches_the_untiled_decode(roomy, monkeypatch, tile_budget):
    """Tiled FLUX.2 decode matches the untiled one at any tile budget, incl. a 32-latent one."""
    if tile_budget:
        monkeypatch.setattr(vt, "decode_tile_budget", lambda vae, z: tile_budget)
    vae = _flux2()
    vae.enable_tiling()
    assert vt.install(vae)
    z = _latent()
    ref = _decode(vae, z, tiled = False)
    out = _decode(vae, z, tiled = True)
    assert torch.allclose(out, ref, atol = 2e-5, rtol = 0), float((out - ref).abs().max())


def test_stock_tiles_shift_the_flux2_decode(roomy, monkeypatch):
    """The defect the whole-map decode removes: diffusers' tiles of the same latent differ from the untiled decode."""
    monkeypatch.setenv(FULL_MAP_ENV, "0")
    monkeypatch.setattr(
        vt, "decode_tile_budget", lambda vae, z: 32 * 32
    )  # a low-memory card's tiles
    vae = _flux2()
    vae.enable_tiling()
    vt.install(vae)
    z = _latent()
    ref = _decode(vae, z, tiled = False)
    out = _decode(vae, z, tiled = True)
    assert "_unsloth_vae_full_map_calls" not in vae.__dict__
    assert float((out - ref).abs().max()) > 1e-2


def test_kill_switch_keeps_the_tiles(roomy, monkeypatch):
    monkeypatch.setenv(FULL_MAP_ENV, "0")
    vae = _flux2()
    vae.enable_tiling()
    assert not strips.full_map_ok(vae)
    assert vt.full_map_decode(vae, _latent()) is None


def test_no_room_keeps_the_tiles(monkeypatch):
    monkeypatch.delenv(FULL_MAP_ENV, raising = False)
    monkeypatch.setattr(vt, "_host_free_mib", lambda vae, z: (1.0, 1.0))
    vae = _flux2()
    vae.enable_tiling()
    assert vt.full_map_decode(vae, _latent()) is None
    monkeypatch.setattr(vt, "_host_free_mib", lambda vae, z: None)
    assert vt.full_map_decode(vae, _latent()) is None


def test_an_untiled_decode_is_untouched(roomy):
    """A latent under the stock tile never reaches the tiled path: bit-identical to diffusers."""
    vae = _flux2()
    z = _latent(side = 24)
    ref = _decode(vae, z, tiled = False)
    vae.enable_tiling()
    vt.install(vae)
    out = _decode(vae, z, tiled = True)
    assert torch.equal(out, ref)
    assert "_unsloth_vae_full_map_calls" not in vae.__dict__


def _kl(post_quant: bool = True, seed: int = 0):
    """AutoencoderKL as FLUX.1 / Z-Image / HiDream / Lumina-2 (no post_quant_conv) or SDXL (with one) build it."""
    torch.manual_seed(seed)
    vae = diffusers.AutoencoderKL(
        down_block_types = ("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types = ("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels = (32, 64),
        latent_channels = 4,
        norm_num_groups = 8,
        sample_size = 64,
        use_quant_conv = post_quant,
        use_post_quant_conv = post_quant,
    ).eval()
    with torch.no_grad():
        for m in vae.modules():
            if isinstance(m, torch.nn.GroupNorm):
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.5, 0.5)
    return vae


@pytest.mark.parametrize("post_quant", [False, True])
@pytest.mark.parametrize("tile_budget", [None, 32 * 32])
def test_tiled_autoencoder_kl_decode_matches_the_untiled_decode(
    roomy, monkeypatch, post_quant, tile_budget
):
    """AutoencoderKL shares FLUX.2's Decoder, so its whole-map decode equals the untiled one."""
    if tile_budget:
        monkeypatch.setattr(vt, "decode_tile_budget", lambda vae, z: tile_budget)
    vae = _kl(post_quant)
    assert strips.full_map_ok(vae)
    vae.enable_tiling()
    assert vt.install(vae)
    z = _latent(c = 4)
    ref = _decode(vae, z, tiled = False)
    out = _decode(vae, z, tiled = True)
    assert vae.__dict__.get("_unsloth_vae_full_map_calls") == 1
    assert torch.allclose(out, ref, atol = 2e-5, rtol = 0), float((out - ref).abs().max())
    if tile_budget:  # the low-memory tiles it replaces shift colour
        monkeypatch.setenv(FULL_MAP_ENV, "0")
        assert float((_decode(vae, z, tiled = True) - ref).abs().max()) > 1e-2


_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def test_off_mps_the_strip_band_reads_and_writes_are_the_plain_view_and_copy(roomy, monkeypatch):
    """The MPS band helpers (unsloth#23730) leave every other device on the plain view and copy: the bf16 many-strip
    CPU decode is bit-identical to one with the helpers replaced by ``narrow`` / ``copy_``."""
    monkeypatch.setattr(strips, "STRIP_ELEMS", 1 << 14)
    x = torch.randn(1, 8, 12, 6).to(torch.bfloat16).contiguous(memory_format = torch.channels_last)
    band = strips._rows(x, 5, 4)
    assert band.data_ptr() == x.narrow(2, 5, 4).data_ptr() and band.stride() == x.stride()
    dst = x.narrow(2, 5, 4)
    strips._put(dst, torch.ones(1, 8, 4, 6))
    assert dst.dtype == torch.bfloat16 and bool((x[:, :, 5:9] == 1).all())
    vae = _kl().to(torch.bfloat16)
    vae.enable_tiling()
    assert vt.install(vae)
    z = _latent(c = 4).to(torch.bfloat16)
    out = _decode(vae, z, tiled = True)
    monkeypatch.setattr(strips, "_dense", lambda t: t)
    monkeypatch.setattr(strips, "_put", lambda dst, v: dst.copy_(v))
    plain = _decode(vae, z, tiled = True)
    assert vae.__dict__.get("_unsloth_vae_full_map_calls") == 2
    assert torch.equal(out, plain)


@pytest.mark.skipif(not _MPS, reason = "needs Apple MPS")
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_mps_strip_band_reads_and_writes_match_cpu_past_row_0(dtype):
    """unsloth#23730: on MPS a dtype-converting read or write of a channels-last row band that does not start at row 0
    went wrong (torch 2.10 / 2.11 read, 2.14 write). The helpers match CPU at every offset."""
    dt = getattr(torch, dtype)
    c, h, w = 64, 40, 24
    src = torch.randn(1, c, h, w).to(dt)
    cpu = torch.empty((1, h, w, c), dtype = dt).permute(0, 3, 1, 2).copy_(src)
    mps = torch.empty((1, h, w, c), dtype = dt, device = "mps").permute(0, 3, 1, 2).copy_(src.to("mps"))
    for a in range(0, h, 7):
        n = min(h, a + 7) - a
        assert torch.equal(
            strips._rows(mps, a, n).float().cpu(), strips._rows(cpu, a, n).float()
        ), a
        v = torch.randn(1, c, n, w)
        strips._put(cpu.narrow(2, a, n), v)
        strips._put(mps.narrow(2, a, n), v.to("mps"))
        assert torch.equal(mps.cpu(), cpu), a


@pytest.mark.skipif(not _MPS, reason = "needs Apple MPS")
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("side", [(48, 48), (112, 168)])
def test_a_16_bit_mps_decode_in_many_strips_matches_the_untiled_decode(
    roomy, monkeypatch, dtype, side
):
    """unsloth#23730: on MPS only the strip at row 0 came out right (Z-Image 896 x 1344: one good band, then noise and
    gray). A many-strip decode (the low-memory path), incl. a Z-Image-shaped 112 x 168 latent, matches the untiled one."""
    monkeypatch.setenv(vt.MPS_STOCK_DECODE_ENV, "0")
    monkeypatch.setattr(strips, "_SELF_CHECK", {})
    monkeypatch.setattr(strips, "STRIP_ELEMS", 1 << 14)
    dt = getattr(torch, dtype)
    vae = _kl(post_quant = False).to("mps", dt)
    vae.enable_tiling()
    assert vt.install(vae)
    hl, wl = side
    g = torch.Generator().manual_seed(1)
    z = (torch.randn(1, 4, hl, wl, generator = g) + torch.linspace(-2, 2, hl).view(1, 1, hl, 1)).to(
        "mps", dt
    )
    ref = _decode(vae, z, tiled = False).float().cpu()
    out = _decode(vae, z, tiled = True).float().cpu()
    assert vae.__dict__.get("_unsloth_vae_full_map_calls") == 1
    assert strips._SELF_CHECK == {("mps", 0, f"torch.{dtype}"): True}
    err = float((out - ref).abs().max())
    assert err < 0.05 * float(ref.abs().max()), err


@pytest.mark.skipif(not _MPS, reason = "needs Apple MPS")
def test_mps_decodes_the_whole_map_in_the_stock_forward_when_it_fits(roomy):
    """On MPS a would-be-tiled decode that fits runs the VAE's own forward over the whole map (no row bands)."""
    vae = _kl(post_quant = False).to("mps", torch.bfloat16)
    vae.enable_tiling()
    assert vt.install(vae)
    z = _latent(c = 4).to("mps", torch.bfloat16)
    ref = _decode(vae, z, tiled = False).float().cpu()
    out = _decode(vae, z, tiled = True).float().cpu()
    assert vae.__dict__.get("_unsloth_vae_stock_whole_calls") == 1
    assert "_unsloth_vae_full_map_calls" not in vae.__dict__
    assert float((out - ref).abs().max()) < 0.05 * float(ref.abs().max())


def test_the_strip_self_check_runs_once_per_device_and_dtype_and_passes_on_cpu(roomy, monkeypatch):
    """Off CUDA the first whole-map strip decode checks the strips against the stock forward on a small latent in
    several strips at non-zero row offsets, once per (device, dtype)."""
    monkeypatch.setattr(strips, "_SELF_CHECK", {})
    runs = []
    real = strips._self_check_run

    def counted(decoder, z):
        steps = []
        real_steps = strips._steps

        def spy(rows, elems):
            steps.append((rows, real_steps(rows, elems)))
            return steps[-1][1]

        monkeypatch.setattr(strips, "_steps", spy)
        try:
            out = real(decoder, z)
        finally:
            monkeypatch.setattr(strips, "_steps", real_steps)
        runs.append(steps)
        return out

    monkeypatch.setattr(strips, "_self_check_run", counted)
    vae = _kl()
    vae.enable_tiling()
    assert vt.install(vae)
    z = _latent(c = 4)
    ref = _decode(vae, z, tiled = False)
    for _ in range(2):
        out = _decode(vae, z, tiled = True)
        assert torch.allclose(out, ref, atol = 2e-5, rtol = 0)
    assert vae._unsloth_vae_full_map_calls == 2
    assert len(runs) == 1 and strips._SELF_CHECK == {("cpu", None, "torch.float32"): True}
    # the last stage (conv_out over the full-resolution map) ran in at least three strips
    rows, step = runs[0][-1]
    assert -(-rows // step) >= 3, runs[0]


def test_a_strip_decode_that_misreads_row_bands_is_caught_and_switched_off(
    roomy, monkeypatch, caplog
):
    """The #23730 failure mode (every band past row 0 read wrong) fails the self-check: the strips go off for that
    device and dtype with one warning, and the decode takes the tiles instead of a corrupt whole map."""
    import logging

    monkeypatch.setattr(strips, "_SELF_CHECK", {})
    real_rows = strips._rows
    monkeypatch.setattr(
        strips, "_rows", lambda x, a, n: real_rows(x, a, n) * 0 if a else real_rows(x, a, n)
    )
    logger = logging.getLogger("test_strip_self_check")
    vae = _kl()
    vae.enable_tiling()
    assert vt.install(vae, logger = logger)
    z = _latent(c = 4)
    with caplog.at_level(logging.WARNING, logger = logger.name):
        for _ in range(2):
            out = _decode(vae, z, tiled = True)
    assert "_unsloth_vae_full_map_calls" not in vae.__dict__
    assert strips._SELF_CHECK == {("cpu", None, "torch.float32"): False}
    assert sum("does not match the stock decode" in r.getMessage() for r in caplog.records) == 1
    monkeypatch.setattr(strips, "_rows", real_rows)
    monkeypatch.setenv(FULL_MAP_ENV, "0")
    assert torch.equal(out, _decode(vae, z, tiled = True))  # what the tiles give


def test_the_stock_whole_map_forward_equals_the_untiled_decode_and_falls_back_to_strips_on_oom(
    roomy, monkeypatch
):
    """The MPS default (forced here on CPU): the stock forward over the whole map, the untiled decode's result; an OOM
    in it falls back to the strips."""
    monkeypatch.setattr(strips, "_SELF_CHECK", {})
    monkeypatch.setattr(vt, "_stock_whole_first", lambda z: True)
    vae = _kl()
    vae.enable_tiling()
    assert vt.install(vae)
    z = _latent(c = 4)
    ref = _decode(vae, z, tiled = False)
    out = _decode(vae, z, tiled = True)
    assert (
        vae._unsloth_vae_stock_whole_calls == 1
        and "_unsloth_vae_full_map_calls" not in vae.__dict__
    )
    assert torch.allclose(out, ref, atol = 2e-5, rtol = 0), float((out - ref).abs().max())

    def oom(vae, z):
        raise torch.OutOfMemoryError("MPS backend out of memory")

    monkeypatch.setattr(vt, "_stock_whole", oom)
    out = _decode(vae, z, tiled = True)
    assert vae._unsloth_vae_full_map_calls == 1
    assert torch.allclose(out, ref, atol = 2e-5, rtol = 0), float((out - ref).abs().max())


def test_a_decoder_with_non_power_of_two_widths_decodes_the_whole_map(roomy, monkeypatch):
    """MOSS-Image's FLUX.2-class VAE has a 96 / 192 / 384-channel decoder: the Triton primitives need power-of-two
    channels, the torch fallback does not, so it still decodes the whole map (before, its tiles shifted colour)."""
    monkeypatch.setattr(vt, "decode_tile_budget", lambda vae, z: 32 * 32)
    cls = getattr(diffusers, "AutoencoderKLFlux2", None)
    if cls is None:
        pytest.skip("diffusers without AutoencoderKLFlux2")
    torch.manual_seed(0)
    vae = cls(
        in_channels = 3,
        out_channels = 3,
        down_block_types = ("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types = ("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels = (32, 64),
        decoder_block_out_channels = (24, 48),
        layers_per_block = 1,
        latent_channels = 8,
        norm_num_groups = 8,
        sample_size = 64,
    ).eval()
    with torch.no_grad():
        for m in vae.modules():
            if isinstance(m, torch.nn.GroupNorm):
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.5, 0.5)
    assert not strips.decoder_ok(vae.decoder) and strips.full_map_ok(vae)
    vae.enable_tiling()
    assert vt.install(vae)
    z = _latent()
    ref = _decode(vae, z, tiled = False)
    out = _decode(vae, z, tiled = True)
    assert vae.__dict__.get("_unsloth_vae_full_map_calls") == 1
    assert torch.allclose(out, ref, atol = 2e-5, rtol = 0), float((out - ref).abs().max())


def test_a_vae_whose_decode_differs_keeps_its_tiles(roomy, monkeypatch):
    """Strips apply by structure, not class name: a KL VAE with an extra step keeps its tiles."""

    class ScaledKL(diffusers.AutoencoderKL):
        def _decode(
            self,
            z,
            return_dict = True,
        ):
            return super()._decode(z * 2.0, return_dict = return_dict)

    torch.manual_seed(0)
    vae = ScaledKL(
        down_block_types = ("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types = ("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels = (32, 64),
        latent_channels = 4,
        norm_num_groups = 8,
        sample_size = 64,
    ).eval()
    assert not strips.full_map_ok(vae)
    assert strips.full_map_ok(_kl())  # the same pieces with the stock decode do


def test_a_renamed_copy_of_the_kl_vae_qualifies(roomy):
    """A new family whose VAE class is a copy of AutoencoderKL under another name (diffusers' "Copied from") gets the
    whole-map decode without being listed anywhere."""

    class NewFamilyVAE(diffusers.AutoencoderKL):
        def _decode(
            self,
            z,
            return_dict = True,
        ):
            if self.use_tiling and (
                z.shape[-1] > self.tile_latent_min_size or z.shape[-2] > self.tile_latent_min_size
            ):
                return self.tiled_decode(z, return_dict = return_dict)

            if self.post_quant_conv is not None:
                z = self.post_quant_conv(z)

            dec = self.decoder(z)

            if not return_dict:
                return (dec,)

            return DecoderOutput(sample = dec)

    from diffusers.models.autoencoders.vae import DecoderOutput  # noqa: F401 - the copied body's name

    torch.manual_seed(0)
    vae = NewFamilyVAE(
        down_block_types = ("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types = ("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels = (32, 64),
        latent_channels = 4,
        norm_num_groups = 8,
        sample_size = 64,
    ).eval()
    assert strips.full_map_ok(vae)


def _fixture_classes():
    import json
    from pathlib import Path

    data = json.loads(
        (Path(__file__).resolve().parent / "fixtures" / "vae_tile_configs.json").read_text(
            encoding = "utf-8"
        )
    )["families"]
    return {name: entry["config"] for name, entry in data.items()}


# VAE classes the whole-map strips do not reproduce yet, with what they need; a family on any other class must qualify.
NOT_YET_EXACT = {
    "AutoencoderKLQwenImage": "causal Conv3d decoder with per-pixel RMS norm: needs the 3D strip decode",
    "AutoencoderKLQwenImage21": "Qwen-Image family decoder: needs the 3D strip decode",
    "AutoencoderKLHunyuanImage": "32x decoder with its own blocks: needs its strip decode",
    "AutoencoderKLMiniMaxH3Image": "decodes with the release's own tiles (a ViT decoder trained at that tile)",
    "AutoencoderKLMiniMaxH3": "decodes with the release's own tiles (a ViT decoder trained at that tile)",
    "AutoencoderKLWan": "video VAE: needs the 3D strip decode",
    "AutoencoderKLLTX2Video": "video VAE: needs the 3D strip decode",
    "AutoencoderKLHunyuanVideo15": "video VAE: needs the 3D strip decode",
}


def test_every_family_vae_decodes_the_whole_map_or_says_why_not():
    """Each family's real VAE config (the seam guard's pinned vae/config.json), built on the meta device: a class the
    rule reads as eligible must be, and any other is listed in NOT_YET_EXACT with the reason. A new family on a
    KL Decoder needs no entry anywhere; one on new pieces fails here until it is either reproduced or listed."""
    seen = {}
    for family, config in _fixture_classes().items():
        name = config["_class_name"]
        cls = getattr(diffusers, name, None)
        if cls is None:
            continue  # this diffusers has no such class: the family cannot load here either
        kwargs = {k: v for k, v in config.items() if not k.startswith("_")}
        try:
            with torch.device("meta"):
                vae = cls.from_config(kwargs)
        except Exception as exc:  # noqa: BLE001
            pytest.fail(f"{family}: {name} did not build from its pinned config: {exc}")
        seen[family] = (name, strips.full_map_ok(vae))
    assert seen, "no family VAE built"
    for family, (name, ok) in seen.items():
        assert ok or name in NOT_YET_EXACT, (family, name)
        assert not (
            ok and name in NOT_YET_EXACT
        ), f"{name} now qualifies: drop it from NOT_YET_EXACT ({family})"
    for name in ("AutoencoderKL", "AutoencoderKLFlux2"):
        assert any(n == name and ok for n, ok in seen.values()), name


@pytest.mark.parametrize("in_bias", [False, True])
def test_torch_group_stats_match_group_norm(in_bias):
    norm = torch.nn.GroupNorm(8, 64, eps = 1e-6)
    x = torch.randn(1, 64, 37, 23) * 3 + 1
    bias = torch.randn(64) if in_bias else None
    mean, rstd = strips._stats_torch(x, norm, bias)
    xb = x + bias.view(1, -1, 1, 1) if in_bias else x
    g = xb.reshape(8, -1)
    assert torch.allclose(mean, g.mean(1), atol = 1e-5)
    assert torch.allclose(rstd, torch.rsqrt(g.var(1, unbiased = False) + 1e-6), rtol = 1e-4)


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg, *a):
        self.lines.append(("info", msg % a))

    def warning(self, msg, *a):
        self.lines.append(("warning", msg % a))

    debug = info


def test_a_peak_just_over_the_budget_keeps_main_s_tiles_and_says_so_once(monkeypatch):
    """Memory just under the whole-map need keeps main's tiles bit for bit, with one warning."""
    monkeypatch.delenv(FULL_MAP_ENV, raising = False)
    monkeypatch.setattr(vt, "decode_tile_budget", lambda vae, z: 32 * 32)
    vae = _flux2()
    vae.enable_tiling()
    log = _Log()
    vt.install(vae, log)
    z = _latent()
    need = strips.full_map_decode_mib(vae, z)
    monkeypatch.setattr(vt, "_host_free_mib", lambda vae, z: (need / vt.FREE_FRACTION - 1.0, 1.0))
    first = _decode(vae, z, tiled = True)
    _decode(vae, z, tiled = True)
    assert "_unsloth_vae_full_map_calls" not in vae.__dict__
    monkeypatch.setenv(FULL_MAP_ENV, "0")
    assert torch.equal(first, _decode(vae, z, tiled = True))
    warned = [m for lvl, m in log.lines if lvl == "warning" and "decodes in tiles" in m]
    assert len(warned) == 1 and "exceeds" in warned[0], log.lines
    # a hair over: the whole map, logged once as engaged
    monkeypatch.delenv(FULL_MAP_ENV)
    monkeypatch.setattr(vt, "_host_free_mib", lambda vae, z: (need / vt.FREE_FRACTION + 1.0, 1.0))
    _decode(vae, z, tiled = True)
    _decode(vae, z, tiled = True)
    assert vae._unsloth_vae_full_map_calls == 2
    assert len([m for lvl, m in log.lines if "decodes the whole map" in m]) == 1


@pytest.mark.parametrize("limited", [True, False])
def test_a_small_ryzen_ai_pc_decodes_the_whole_map_when_it_fits_at_all(monkeypatch, limited):
    """2048 px on a 32 GB PC: 4,682 MiB needed, 5,994 free. The tiles asked for 4.5 GiB in one piece and ran out."""
    from core.inference import diffusion_vae_oom as oom
    from core.inference import rocm_card_room

    monkeypatch.delenv(FULL_MAP_ENV, raising = False)
    monkeypatch.setattr(rocm_card_room, "_RAM_LIMITED", [1] if limited else [])
    released = []
    monkeypatch.setattr(oom, "_empty_cache", lambda *a: released.append(1))
    vae = _flux2()
    vt.install(vae)
    assert oom.install(vae)
    z = _latent()
    need = strips.full_map_decode_mib(vae, z)
    monkeypatch.setattr(vt, "_host_free_mib", lambda vae, z: (need * 5994 / 4682, 1.0))
    _decode(vae, z, tiled = True)
    assert vae.__dict__.get("_unsloth_vae_full_map_calls", 0) == int(limited)
    assert bool(released) is limited  # before the decode
    monkeypatch.setattr(vt, "_host_free_mib", lambda vae, z: (need - 1.0, 1.0))
    _decode(vae, z, tiled = True)
    assert vae.__dict__.get("_unsloth_vae_full_map_calls", 0) == int(limited)  # tiles

    def full(vae, z):
        raise torch.OutOfMemoryError("full")

    tiles = _decode(vae, z, tiled = True)
    monkeypatch.setattr(vt, "_host_free_mib", lambda vae, z: (need * 5994 / 4682, 1.0))
    monkeypatch.setattr(strips, "full_map_decode", full)
    assert torch.equal(_decode(vae, z, tiled = True), tiles)


@pytest.mark.parametrize("frames, gives_back", [(None, True), (1, True), (9, False)])
def test_only_a_picture_gives_the_cache_back_before_its_decode(monkeypatch, frames, gives_back):
    from core.inference import diffusion_vae_oom as oom
    from core.inference import rocm_card_room

    monkeypatch.setattr(rocm_card_room, "_RAM_LIMITED", [1])
    released = []
    monkeypatch.setattr(oom, "_empty_cache", lambda *a: released.append(1))
    vae = types.SimpleNamespace(_decode = lambda z: z, decode = lambda z: vae._decode(z))
    assert oom.install(vae)
    vae.decode(torch.zeros(1, 4, *([] if frames is None else [frames]), 2, 2))
    assert bool(released) is gives_back


def test_the_mid_block_attention_is_chunked_where_no_fused_kernel_takes_it(roomy, monkeypatch):
    """No fused SDPA for VAE head dim on ROCm/MPS: whole-map decode runs chunked, still exact."""
    from core.inference import diffusion_vae_attn_chunked as chunked

    calls = []
    real = chunked.chunked_sdpa
    monkeypatch.setattr(chunked, "fused_sdpa_available", lambda q, k, v: False)
    monkeypatch.setattr(chunked, "score_budget_bytes", lambda default_mb = 0: 64 * 1024)
    monkeypatch.setattr(chunked, "half_math_enabled", lambda: False, raising = False)
    monkeypatch.setattr(chunked, "_half_math_call", lambda q: False)
    monkeypatch.setattr(chunked, "chunked_sdpa", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(vt, "decode_tile_budget", lambda vae, z: 32 * 32)
    vae = _flux2()
    vae.enable_tiling()
    vt.install(vae)
    z = _latent()
    ref = _decode(vae, z, tiled = False)
    out = _decode(vae, z, tiled = True)
    assert vae._unsloth_vae_full_map_calls == 1 and calls
    assert torch.allclose(out, ref, atol = 2e-5, rtol = 0), float((out - ref).abs().max())


def test_a_failing_kernel_path_still_decodes_the_whole_map(roomy, monkeypatch):
    """The Triton strip kernels raise (a card / Triton build they fail on): the whole map decodes in torch ops instead of
    falling back to colour-shifting tiles, and the next request skips the failing kernels."""
    monkeypatch.setattr(vt, "decode_tile_budget", lambda vae, z: 32 * 32)
    raised = []
    real = strips._stats

    def kernel_stats(
        x,
        norm,
        in_bias = None,
    ):
        if not strips._portable():
            raised.append(1)
            raise RuntimeError("triton: no kernel image for this device")
        return real(x, norm, in_bias)

    monkeypatch.setattr(strips, "_kernels_ok", lambda decoder, z: True)
    monkeypatch.setattr(strips, "_stats", kernel_stats)
    vae = _flux2()
    vae.enable_tiling()
    vt.install(vae)
    z = _latent()
    ref = _decode(vae, z, tiled = False)
    for _ in range(2):
        out = _decode(vae, z, tiled = True)
        assert torch.allclose(out, ref, atol = 2e-5, rtol = 0), float((out - ref).abs().max())
    assert vae._unsloth_vae_full_map_calls == 2 and len(raised) == 1


@pytest.fixture
def short_card(monkeypatch):
    """A decoder whose whole decode asks for more than the card has, as MIOpen's conv workspace does at 1024 px."""
    from core.inference import diffusion_vae_oom as oom

    monkeypatch.setattr(vt, "_free_mib", lambda *_a: (8000.0, 1.0))

    def setup(vae, tiling = True):
        vt.install(vae)
        asked = []

        def whole(z, *_a, **_k):
            asked.append(tuple(z.shape))
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 4.50 GiB")

        vae.decoder.register_forward_pre_hook(lambda _m, args: whole(*args))
        assert oom.install(vae)
        vae.use_tiling = tiling
        return asked

    return setup


@pytest.mark.parametrize("tiling", [True, False])
@pytest.mark.parametrize("side", [32, 24])
def test_a_latent_of_one_tile_that_runs_out_of_memory_decodes_in_strips(short_card, tiling, side):
    """1024 px on an 8 GB Radeon card: the tiled decode is the whole decode there, so every retry failed the same."""
    z = _latent(side = side)
    whole = _decode(_flux2(), z, tiled = False)
    vae = _flux2()
    asked = short_card(vae, tiling)
    with torch.no_grad():
        got = vae.decode(z, return_dict = False)[0]
    assert torch.allclose(got, whole, atol = 2e-4)
    assert vae._unsloth_vae_oom_stats["recovered_by"] == "strips"
    tries = len(asked)
    with torch.no_grad():
        again = vae.decode(z).sample
    assert torch.equal(again, got)
    assert len(asked) == tries  # the next picture goes there at once
    assert vae.use_tiling is tiling


def test_a_latent_the_tiles_can_cut_keeps_the_ladder(short_card):
    from core.inference import diffusion_vae_oom as oom

    vae = _flux2()
    short_card(vae)
    assert not oom._one_tile(vae, _latent())
    assert oom._one_tile(vae, _latent(side = 32))
    assert [s[0] for s in oom._ladder_steps(True, True)] == ["freed", "offload"]
    assert [s[0] for s in oom._ladder_steps(True, True, one_tile = True)] == [
        "freed",
        "offload",
        "strips",
    ]
    assert [s[0] for s in oom._ladder_steps(False, True, one_tile = True)] == [
        "freed",
        "tiled",
        "offload",
        "strips",
    ]
    assert [s[0] for s in oom._ladder_steps(False, True)] == ["freed", "tiled", "offload"]


def test_a_whole_decode_that_fits_never_takes_the_strips(monkeypatch):
    from core.inference import diffusion_vae_oom as oom

    z = _latent(side = 32)
    want = _decode(_flux2(), z, tiled = False)
    vae = _flux2()
    vt.install(vae)
    assert oom.install(vae)
    monkeypatch.setattr(oom, "_strip_decode", lambda *_a: pytest.fail("strips"))
    assert torch.equal(_decode(vae, z, tiled = True), want)


@pytest.mark.parametrize("saved", [True, False])
def test_the_strips_come_after_the_streamed_weights_and_get_them_back(
    short_card, monkeypatch, saved
):
    """A picture the streamed VAE weights save keeps its pixels; else the strips find the weights on the card."""
    from core.inference import diffusion_vae_oom as oom

    order, z = [], _latent(side = 32)
    want = _decode(_flux2(), z, tiled = False)
    vae = _flux2()

    def offload(self):
        order.append("offload")
        self.vae_offloaded = True
        self.log.append(oom.Change("vae_offload", lambda: order.append("back")))
        if saved:
            vae.decoder._forward_pre_hooks.clear()
        return True

    monkeypatch.setattr(oom.DecodeSession, "offload_vae", offload)
    strips_decode = oom._strip_decode
    monkeypatch.setattr(
        oom, "_strip_decode", lambda *a: order.append("strips") or strips_decode(*a)
    )
    short_card(vae)
    with torch.no_grad():
        got = vae.decode(z, return_dict = False)[0]
    assert order == (["offload", "back"] if saved else ["offload", "back", "strips"])
    assert torch.equal(got, want) if saved else torch.allclose(got, want, atol = 2e-4)


def test_known_strips_free_the_card_again_when_the_pipeline_is_back_on_it(short_card, monkeypatch):
    """The memo skips the ladder, so the strips have to move the rest of the model themselves."""
    from core.inference import diffusion_vae_oom as oom

    z, free, released = _latent(side = 32), [1.0], []
    vae = _flux2()
    asked = short_card(vae)
    monkeypatch.setattr(vt, "_free_mib", lambda *_a: (free[0], 1.0))

    def free_others(self, _pipe):
        if self.freed:
            return 0
        self.freed = True
        released.append(True)
        free[0] = 8000.0
        self.log.append(oom.Change("moved:unet", lambda: free.__setitem__(0, 1.0)))
        return 1

    monkeypatch.setattr(oom.DecodeSession, "free_others", free_others)
    with torch.no_grad():
        first = vae.decode(z).sample
        tries = len(asked)
        for picture in (2, 3):
            assert torch.equal(vae.decode(z).sample, first)
            assert len(released) == picture and free == [1.0]
    assert len(asked) == tries


def test_known_strips_that_fail_climb_the_whole_ladder(short_card, monkeypatch):
    from core.inference import diffusion_vae_oom as oom

    z = _latent(side = 32)
    vae = _flux2()
    short_card(vae)
    with torch.no_grad():
        first = vae.decode(z).sample
        strips_decode, calls = oom._strip_decode, []

        def once(*args):
            calls.append(True)
            if len(calls) == 1:
                raise RuntimeError("out of memory: the row strips do not fit either")
            return strips_decode(*args)

        monkeypatch.setattr(oom, "_strip_decode", once)
        assert torch.equal(vae.decode(z).sample, first)
    assert len(calls) == 2


def test_strips_run_under_model_offload_and_not_under_streamed_weights():
    """Model offload hooks the VAE itself and has it whole on the card during a decode."""
    from types import SimpleNamespace

    from core.inference import diffusion_vae_oom as oom

    vae = _flux2()
    session = oom.DecodeSession(vae, torch.device("cpu"))
    vae._hf_hook = SimpleNamespace()
    assert session.return_vae()
    vae.decoder.conv_in._diffusers_hook = SimpleNamespace(hooks = {"group_offloading": object()})
    assert not session.return_vae()
    del vae.decoder.conv_in._diffusers_hook
    assert not oom.DecodeSession(vae, torch.device("meta")).return_vae()
