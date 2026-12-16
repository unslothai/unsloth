# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The seam matrix cells: tiny random-weight VAEs per family, the split-decode routes Studio installs on them, and the
device branches each route has (CPU, MPS, ROCm, CUDA), forced on CPU tensors by ``_seam_harness``.

Each family's VAE keeps its real config's structure (class, compression ratio, block / stage counts, attention,
padding mode, causal flags, stock tile geometry) with the widths shrunk, fp32 weights from a fixed seed. Real configs
read: SDXL / Z-Image / FLUX.1 (AutoencoderKL), FLUX.2 klein (AutoencoderKLFlux2), Qwen-Image / Krea-2
(AutoencoderKLQwenImage), Qwen-Image-2.1, HunyuanImage-2.1, Wan2.2-TI2V-5B, LTX-2 / LTX-2.5, HunyuanVideo-1.5,
MiniMax-H3 (image and video).

A cell is ``run_cell(cell, mp) -> Result``; ``mp`` is a pytest MonkeyPatch the cell's forcing lives in.
"""

from __future__ import annotations

import contextlib
import copy
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

import _seam_harness as H

diffusers = None


def _diffusers():
    global diffusers
    if diffusers is None:
        import diffusers as d
        diffusers = d
    return diffusers


def _cls(name: str):
    cls = getattr(_diffusers(), name, None)
    if cls is None:
        raise _Skip(f"diffusers without {name}")
    return cls


class _Skip(Exception):
    pass


def _random_norms(vae: Any) -> Any:
    """Random GroupNorm / RMS affines: per-tile statistics then differ from the map's, as with real weights."""
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for m in vae.modules():
            if isinstance(m, torch.nn.GroupNorm) and m.weight is not None:
                m.weight.copy_(torch.rand(m.weight.shape, generator = g) + 0.5)
                m.bias.copy_(torch.rand(m.bias.shape, generator = g) - 0.5)
    return vae


# --- families -------------------------------------------------------------------------------------------------------


def kl_flux1(sample_size: int = 64):
    """FLUX.1 / Z-Image / HiDream / Lumina-2: AutoencoderKL, 16 latent channels, no quant convs, 4 stages, 8x."""
    torch.manual_seed(0)
    return _random_norms(
        _cls("AutoencoderKL")(
            in_channels = 3,
            out_channels = 3,
            down_block_types = ("DownEncoderBlock2D",) * 4,
            up_block_types = ("UpDecoderBlock2D",) * 4,
            block_out_channels = (8, 16, 16, 16),
            layers_per_block = 1,
            latent_channels = 16,
            norm_num_groups = 4,
            sample_size = sample_size,
            use_quant_conv = False,
            use_post_quant_conv = False,
        ).eval()
    )


def kl_sdxl(sample_size: int = 64):
    """SDXL / SD: AutoencoderKL with quant convs, 4 latent channels, 8x."""
    torch.manual_seed(0)
    return _random_norms(
        _cls("AutoencoderKL")(
            in_channels = 3,
            out_channels = 3,
            down_block_types = ("DownEncoderBlock2D",) * 4,
            up_block_types = ("UpDecoderBlock2D",) * 4,
            block_out_channels = (8, 16, 16, 16),
            layers_per_block = 1,
            latent_channels = 4,
            norm_num_groups = 4,
            sample_size = sample_size,
        ).eval()
    )


def flux2(sample_size: int = 64):
    """FLUX.2 / Klein / FLUX.3 image: AutoencoderKLFlux2, 32 latent channels, quant convs, 8x."""
    torch.manual_seed(0)
    return _random_norms(
        _cls("AutoencoderKLFlux2")(
            in_channels = 3,
            out_channels = 3,
            down_block_types = ("DownEncoderBlock2D",) * 4,
            up_block_types = ("UpDecoderBlock2D",) * 4,
            block_out_channels = (8, 16, 16, 16),
            layers_per_block = 1,
            latent_channels = 32,
            norm_num_groups = 4,
            sample_size = sample_size,
        ).eval()
    )


def qwen_image():
    """Qwen-Image / Qwen-Image-Edit / Krea-2: AutoencoderKLQwenImage (Wan 2.1 lineage), 8x, stock 32 / 8 latents."""
    torch.manual_seed(0)
    return _cls("AutoencoderKLQwenImage")(
        base_dim = 8,
        z_dim = 4,
        dim_mult = [1, 2, 4, 4],
        num_res_blocks = 1,
        attn_scales = [],
        temperal_downsample = [False, True, True],
        latents_mean = [0.0] * 4,
        latents_std = [1.0] * 4,
    ).eval()


def qwen_image21():
    """Qwen-Image-2.1: AutoencoderKLQwenImage21, 16x, stock 16 / 4 latents."""
    torch.manual_seed(0)
    return _cls("AutoencoderKLQwenImage21")(
        base_dim = 8,
        decoder_base_dim = 8,
        z_dim = 4,
        dim_mult = [1, 2, 4, 4, 4],
        num_res_blocks = 1,
        attn_scales = [],
        temperal_downsample = [False, True, True, True],
        in_channels = 3,
        out_channels = 3,
        latents_mean = [0.0] * 4,
        latents_std = [1.0] * 4,
    ).eval()


def hunyuan_image():
    """HunyuanImage-2.1: AutoencoderKLHunyuanImage, 32x, stock 12 / 3 latents."""
    torch.manual_seed(0)
    return _cls("AutoencoderKLHunyuanImage")(
        in_channels = 3,
        out_channels = 3,
        latent_channels = 8,
        block_out_channels = (32,) * 6,
        layers_per_block = 1,
        spatial_compression_ratio = 32,
        sample_size = 384,
    ).eval()


IMAGE_FAMILIES: dict[str, Callable] = {
    "kl_flux1_zimage": kl_flux1,
    "kl_sdxl": kl_sdxl,
    "flux2_klein": flux2,
    "qwen_image_krea2": qwen_image,
    "qwen_image21": qwen_image21,
    "hunyuan_image21": hunyuan_image,
}
KL_FAMILIES = ("kl_flux1_zimage", "kl_sdxl", "flux2_klein")


def _latent_channels(vae: Any) -> int:
    cfg = vae.config
    return int(getattr(cfg, "latent_channels", None) or getattr(cfg, "z_dim", None))


def image_latent(
    vae: Any,
    h: int,
    w: int,
    seed: int = 1,
) -> torch.Tensor:
    """A latent with a spatial trend (so per-tile statistics differ from the whole map's) plus noise."""
    g = torch.Generator().manual_seed(seed)
    c = _latent_channels(vae)
    ramp = torch.linspace(-1.5, 1.5, h).view(h, 1) + torch.linspace(-1, 1, w).view(1, w)
    z = torch.randn(1, c, h, w, generator = g) + ramp
    if type(vae).__name__.startswith("AutoencoderKLQwenImage"):
        z = z.unsqueeze(2)
    return z


# --- branches -------------------------------------------------------------------------------------------------------


@dataclass(frozen = True)
class Branch:
    name: str
    device: Optional[str] = None  # None: plain CPU tensors
    fault: Optional[str] = None
    dtype: torch.dtype = torch.float32
    rocm: Optional[str] = None
    capability: tuple = (8, 9)
    env: tuple = ()


BRANCHES = {
    "cpu": Branch("cpu"),
    "cpu_bf16": Branch("cpu_bf16", dtype = torch.bfloat16),
    "mps_bf16": Branch("mps_bf16", "mps", dtype = torch.bfloat16),
    "mps_fp16": Branch("mps_fp16", "mps", dtype = torch.float16),
    # the Metal conversion defect of unsloth#23730 (torch 2.10 / 2.11: reads; 2.14: writes)
    "mps_bf16_readfault": Branch("mps_bf16_readfault", "mps", "read", torch.bfloat16),
    "mps_bf16_writefault": Branch("mps_bf16_writefault", "mps", "write", torch.bfloat16),
    "mps_fp16_writefault": Branch("mps_fp16_writefault", "mps", "write", torch.float16),
    "rocm_bf16": Branch("rocm_bf16", "cuda", dtype = torch.bfloat16, rocm = "7.2.0"),
    "rocm_win_bf16": Branch(
        "rocm_win_bf16", "cuda", dtype = torch.bfloat16, rocm = "7.14.0", env = (("_platform", "win32"),)
    ),
    "cuda_sm89_bf16": Branch("cuda_sm89_bf16", "cuda", dtype = torch.bfloat16, capability = (8, 9)),
    "cuda_sm75_fp16": Branch("cuda_sm75_fp16", "cuda", dtype = torch.float16, capability = (7, 5)),
}


@dataclass
class Result:
    verdict: Optional[H.Verdict]
    route: str = ""
    seconds: float = 0.0
    note: str = ""
    fault_hits: int = 0
    skipped: Optional[str] = None

    def row(self) -> dict:
        d = {
            "route_taken": self.route,
            "seconds": round(self.seconds, 2),
            "note": self.note,
            "fault_hits": self.fault_hits,
        }
        if self.skipped:
            d.update({"ok": None, "why": f"skipped: {self.skipped}"})
        elif self.verdict is not None:
            d.update(self.verdict.row())
        return d


@dataclass(frozen = True)
class Cell:
    family: str
    route: str
    branch: str
    size: tuple
    fast: bool = False
    env: tuple = ()  # extra (name, value) env for the cell

    @property
    def id(self) -> str:
        size = "x".join(str(s) for s in self.size)
        extra = "".join(f"-{k.split('_')[-1].lower()}{v}" for k, v in self.env)
        return f"{self.family}-{self.route}-{self.branch}-{size}{extra}"


def _decode(vae: Any, z: Any, tiled: bool) -> Any:
    vae.use_tiling = tiled
    with torch.no_grad():
        return vae.decode(z, return_dict = False)[0]


def _ref_fp32(build: Callable, z: Any) -> torch.Tensor:
    vae = build()
    return _decode(vae, z, tiled = False).float()


def _baseline_err(build: Callable, z: Any, ref: torch.Tensor, dtype: torch.dtype) -> float:
    """The same-dtype stock untiled decode's own error vs fp32: the rounding floor a split route is measured against."""
    if dtype == torch.float32:
        return 0.0
    vae = build().to(dtype)
    out = _decode(vae, z.to(dtype), tiled = False).float()
    return float((out - ref).abs().max())


@contextlib.contextmanager
def _branch(b: Branch, mp: Any):
    for k, v in b.env:
        if k == "_platform":
            import sys
            mp.setattr(sys, "platform", v)
        else:
            mp.setenv(k, v)
    if b.device == "cuda":
        from core.inference import diffusion_vae_fused as fused

        # the Triton kernels need a real card: the CUDA branch's routing and torch math run, the kernels do not
        mp.setattr(fused, "runtime_ok", lambda: False)
    with H.fake_device(b.device, mp, fault = b.fault, rocm = b.rocm, capability = b.capability) as log:
        yield log


# --- image routes ---------------------------------------------------------------------------------------------------

# Tolerances, as a fraction of the reference's max |pixel|:
# exact routes (whole-map strips, rows, frame cache, per-tap, chunked attention): the same-dtype untiled rounding x 4
# plus 1e-5; overlap-blend tile routes: the measured line / max error of main's tiles on these VAEs with a 2x margin.
EXACT_ABS = 1e-5
# Seam bound of an overlap-blend tile route, worst row / column mean |err| as a fraction of max |ref|: the image wide
# tiles on the Qwen-Image VAEs measure 0.0017 to 0.0024 here (stock tiles 0.02 to 0.09). Decoders with GroupNorm
# normalise each tile over itself (a colour shift no tiling removes; Studio decodes them whole-map where it fits), so
# their tiles are held to half the stock tiles' line error instead.
TILE_LINE_TOL = 0.004


def _group_norm(vae: Any) -> bool:
    return any(isinstance(m, torch.nn.GroupNorm) for m in vae.decoder.modules())


# A GroupNorm decoder normalises each tile with that tile's own statistics, so no tiling reaches the whole-map decode:
# Studio's wide tiles measure 0.40 to 0.56 of the stock tiles' line error on these families, a reverted tile fix 1.0.
GROUP_NORM_TILE_RATIO = 0.7
# Without GroupNorm a tile can match the whole map away from its edges: an absolute bound, and at most half of stock.
LOCAL_TILE_RATIO = 0.5


def _tile_line_tol(stock: Any, stock_line: float, local_bound: float) -> float:
    """The line error a seam-free tiled decode may show, given the stock tiles' line error on the same latent."""
    if _group_norm(stock):
        return GROUP_NORM_TILE_RATIO * stock_line
    return min(local_bound, LOCAL_TILE_RATIO * stock_line)


def local(vae: Any) -> Any:
    """Zero every attention block's output projection (the block becomes its residual): a decoder with a finite
    receptive field, so a tile decode CAN match the whole map away from its edges and a seam is the tiling's fault.
    Global attention differs per tile by design; the whole-map routes keep it."""
    with torch.no_grad():
        for m in vae.modules():
            name = type(m).__name__
            if "Attention" in name or "AttnBlock" in name:
                out = getattr(m, "proj", None) or getattr(m, "proj_out", None)
                if out is None:
                    to_out = getattr(m, "to_out", None)
                    out = to_out[0] if to_out is not None else None
                if out is not None:
                    out.weight.zero_()
                    if out.bias is not None:
                        out.bias.zero_()
    return vae


def _install_image(vae: Any, route: str, mp: Any) -> None:
    from core.inference import diffusion_vae_strips as strips
    from core.inference import diffusion_vae_tiling as vt

    vae.enable_tiling()
    if route == "full_map_strips":
        mp.delenv(strips.FULL_MAP_ENV, raising = False)
        mp.delenv(vt.MAX_TILE_ENV, raising = False)
    elif route == "wide_tiles":
        # the low-memory tiers' tiles: whole-map strips off, the floor tile (a card with no room to grow them)
        mp.setenv(strips.FULL_MAP_ENV, "0")
        mp.setattr(vt, "decode_tile_budget", lambda vae, z: 0)
    vt.install(vae)


def _on_branch(b: Branch, mp: Any, vae: Any, z: Any, run: Callable) -> tuple:
    t0 = time.perf_counter()
    with _branch(b, mp) as log:
        if b.device:
            H.to_fake(vae, b.device)
            zz = H.to_fake(z.to(b.dtype), b.device)
        else:
            zz = z.to(b.dtype)
        out = run(vae, zz)
    return H.plain(out).float(), time.perf_counter() - t0, log.reads + log.writes


def run_image(cell: Cell, mp: Any) -> Result:
    from core.inference import diffusion_vae_strips as strips
    from core.inference import diffusion_vae_tiling as vt

    b = BRANCHES[cell.branch]
    tiles = cell.route == "wide_tiles"
    base_build = IMAGE_FAMILIES[cell.family]
    build = (lambda: local(base_build())) if tiles else base_build
    h, w, *rest = cell.size
    strip_elems = rest[0] if rest else None
    for k, v in cell.env:
        mp.setenv(k, v)
    z = image_latent(build(), h, w)
    ref = _ref_fp32(build, z)
    scale = float(ref.abs().max())
    base = _baseline_err(build, z, ref, b.dtype)
    if strip_elems:
        mp.setattr(strips, "STRIP_ELEMS", int(strip_elems))
    if cell.route == "full_map_strips":
        # a host / device reading with room for the whole map (CPU and MPS read the host; CUDA the card)
        mp.setattr(
            vt,
            "_host_free_mib",
            lambda vae, z: (64 * 1024.0, 1.0) if z.device.type in ("cpu", "mps") else None,
        )
    vae = build().to(b.dtype)
    _install_image(vae, cell.route, mp)
    out, dt, hits = _on_branch(b, mp, vae, z, lambda v, zz: _decode(v, zz, tiled = True))
    route = _image_route_taken(vae)
    note = f"baseline {base:.3g}, ref max {scale:.3g}"
    if not tiles:
        tol = 4 * base + EXACT_ABS * scale
        v = H.check(out, ref, tol = tol, line_tol = tol)
    else:
        # the stock tiles of the same latent, same dtype: what a reverted tile fix decodes
        stock = build().to(b.dtype)
        stock.enable_tiling()
        stock_out = _decode(stock, z.to(b.dtype), tiled = True).float()
        stock_line = H.line_error(stock_out, ref)
        line_tol = _tile_line_tol(stock, stock_line, TILE_LINE_TOL * scale + 4 * base)
        v = H.check(out, ref, tol = math.inf, line_tol = line_tol, seam_k = math.inf)
        note += f", stock tiles line error {stock_line:.3g}"
    return Result(v, route, dt, note, hits)


def _image_route_taken(vae: Any) -> str:
    d = vae.__dict__
    if d.get("_unsloth_vae_stock_whole_calls"):
        return "stock_whole_forward"
    if d.get("_unsloth_vae_full_map_calls"):
        return "full_map_strips"
    tile = d.get("_unsloth_last_decode_tile")
    if tile is not None:
        return f"wide_tiles {tile[0]}x{tile[1]}"
    return "stock" if d.get("_unsloth_wide_tiles") else "stock (not installed)"


# --- image routes that do not tile -------------------------------------------------------------------------------


def run_rows(cell: Cell, mp: Any) -> Result:
    """diffusion_vae_rows: a multi-image Qwen-Image decode one image (or ``chunk``) at a time equals the batched one."""
    from core.inference import diffusion_vae_rows as R

    b = BRANCHES[cell.branch]
    build = IMAGE_FAMILIES[cell.family]
    batch, h, w, chunk = cell.size
    z = torch.cat([image_latent(build(), h, w, seed = 1 + i) for i in range(batch)])
    vae = build().to(b.dtype)
    with torch.no_grad():
        ref = build().decode(z, return_dict = False)[0].float()
        base = float((vae.decode(z.to(b.dtype), return_dict = False)[0].float() - ref).abs().max())

    def rows(v, zz):
        with torch.no_grad():
            return R.decode_rows(v.decode, v, (zz,), {"return_dict": False}, chunk)[0]

    out, dt, hits = _on_branch(b, mp, vae, z, rows)
    tol = 4 * base + EXACT_ABS * float(ref.abs().max())
    return Result(
        H.check(out, ref, tol = tol), f"rows chunk {chunk}", dt, f"baseline {base:.3g}", hits
    )


def run_frame_cache(cell: Cell, mp: Any) -> Result:
    """diffusion_vae_frame_cache: the single-frame decode with no feat cache is bitwise the stock decode."""
    from core.inference import diffusion_vae_frame_cache as FC

    b = BRANCHES[cell.branch]
    build = {**IMAGE_FAMILIES, **VIDEO_FAMILIES}[cell.family]
    h, w = cell.size
    probe = build()
    z = image_latent(probe, h, w) if cell.family in IMAGE_FAMILIES else video_latent(probe, 1, h, w)
    ref = _ref_fp32(build, z)
    base = _baseline_err(build, z, ref, b.dtype)
    vae = build().to(b.dtype)
    if not FC.install(vae):
        return Result(None, skipped = "frame cache not installed on this class")
    out, dt, hits = _on_branch(b, mp, vae, z, lambda v, zz: _decode(v, zz, tiled = False))
    tol = 4 * base + EXACT_ABS * float(ref.abs().max())
    return Result(H.check(out, ref, tol = tol), "frame_cache", dt, f"baseline {base:.3g}", hits)


def run_attn_chunked(cell: Cell, mp: Any) -> Result:
    """diffusion_vae_attn_chunked: query-chunked mid-block attention (ROCm / MPS, no fused kernel) equals stock."""
    import types as _types

    from core.inference import diffusion_vae_attn_chunked as AC

    b = BRANCHES[cell.branch]
    build = {**IMAGE_FAMILIES, **VIDEO_FAMILIES}[cell.family]
    h, w, budget_mb = cell.size
    probe = build()
    z = image_latent(probe, h, w) if cell.family in IMAGE_FAMILIES else video_latent(probe, 2, h, w)
    ref = _ref_fp32(build, z)
    base = _baseline_err(build, z, ref, b.dtype)
    vae = build().to(b.dtype)
    backend = "mps" if b.device == "mps" else "rocm"
    mp.setattr(AC, "fused_sdpa_available", lambda q, k, v: False)
    mp.setattr(AC, "MPS_SCORE_BUDGET_MB", budget_mb, raising = False)
    mp.setattr(AC, "DEFAULT_SCORE_BUDGET_MB", budget_mb, raising = False)
    mp.delenv(getattr(AC, "VAE_ATTN_CHUNK_ENV", "UNSLOTH_VAE_ATTN_CHUNK"), raising = False)
    if backend == "rocm":
        mp.setattr(torch.version, "hip", b.rocm or "7.2.0", raising = False)
    n = AC.install(vae, _types.SimpleNamespace(backend = backend, device = b.device or "cuda"))
    if not n:
        return Result(None, skipped = "attention chunking not installed (no attention block / gate)")
    out, dt, hits = _on_branch(b, mp, vae, z, lambda v, zz: _decode(v, zz, tiled = False))
    scale = float(ref.abs().max())
    tol = 4 * base + EXACT_ABS * scale
    return Result(
        H.check(out, ref, tol = tol, line_tol = tol), f"attn_chunked {n} modules", dt, "", hits
    )


def _h3_image_vae():
    from core.inference.diffusion_minimax_h3_image import vae_class

    torch.manual_seed(0)
    vae = vae_class()(
        latent_channels = 8,
        block_out_channels = (16, 32),
        layers_per_block = 1,
        spatial_downsample_factors = (2, 2),
        temporal_downsample_factors = (1, 1),
        norm_num_groups = 8,
        decoder_num_layers = 2,
        decoder_num_attention_heads = 2,
        decoder_attention_head_dim = 16,
        decoder_num_register_tokens = 2,
        decoder_ffn_mult = 2,
        latents_mean = (0.0,) * 8,
        latents_std = (1.0,) * 8,
    ).eval()
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, p in vae.named_parameters():
            if name.endswith("scale1") or name.endswith("scale2"):
                p.copy_(torch.randn(p.shape, generator = g) * 0.5)
            elif name.endswith("bias"):
                p.copy_(torch.randn(p.shape, generator = g) * 0.1)
    # 4x with 16 px tiles and >= 4 px overlaps (the released 256 / 64 px grid, shrunk with the ratio)
    vae.tile_sample_min_height = vae.tile_sample_min_width = 16
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = 4
    return vae


def run_h3_canvas(cell: Cell, mp: Any) -> Result:
    """diffusion_vae_canvas (H3-Image): the composited canvas, one tile or a tile batch per call, equals the
    overlap-add of the raw tiles (fp64 oracle) everywhere, the four-tile corners included."""
    from core.inference import diffusion_vae_canvas as C

    b = BRANCHES[cell.branch]
    h, w, *rest = cell.size
    batch = rest[0] if rest else None
    for name in (C.CANVAS_ENV, C.TILE_BATCH_ENV, C.TILE_GRAPHS_ENV, C.HALF_ENV):
        mp.delenv(name, raising = False)
    if batch:
        mp.setenv(C.TILE_BATCH_ENV, str(batch))
    mp.setenv(C.TILE_GRAPHS_ENV, "0")
    vae = _h3_image_vae().to(b.dtype)
    g = torch.Generator().manual_seed(1)
    z = torch.randn(1, 8, h, w, generator = g).to(b.dtype)
    plan = C.layout(vae, z)
    if plan is None:
        return Result(None, skipped = "canvas layout not covered")
    (ys, yl, _), (xs, xl, _), r = plan
    with torch.no_grad():
        tiles = [
            [
                vae.decoder(
                    vae.post_quant_conv(z[..., a // r : (a + la) // r, c // r : (c + lc) // r])
                )
                for c, lc in zip(xs, xl)
            ]
            for a, la in zip(ys, yl)
        ]
        ref = C.oracle_stitch(tiles, plan[0], plan[1]).float()
    vae.enable_tiling()
    C.install(vae, "cuda" if b.device == "cuda" else "cpu", speed = True, half = False)
    out, dt, hits = _on_branch(b, mp, vae, z, lambda v, zz: _decode(v, zz, tiled = True))
    scale = float(ref.abs().max())
    tol = EXACT_ABS * scale * (1 if b.dtype == torch.float32 else 300)
    stats = vae.__dict__.get("_unsloth_canvas_stats") or {}
    return Result(
        H.check(out, ref, tol = tol, line_tol = tol),
        f"canvas tiles={stats.get('tiles')} batch={stats.get('batch')}",
        dt,
        "",
        hits,
    )


# --- video families ---------------------------------------------------------------------------------------------------


def wan21():
    """Wan2.1 / Wan2.2-A14B: AutoencoderKLWan, 8x, causal 3D, no patchify (stock 256 / 192 px tiles: 32 / 24 latents)."""
    torch.manual_seed(0)
    return _cls("AutoencoderKLWan")(
        base_dim = 8, z_dim = 4, dim_mult = [1, 2, 4, 4], num_res_blocks = 1, attn_scales = [],
        temperal_downsample = [False, True, True],
    ).eval()  # fmt: skip


def wan22_5b():
    """Wan2.2-TI2V-5B (and Cosmos3, same VAE geometry): AutoencoderKLWan, 16x with a 2x2 patchify, residual
    up/down blocks (stock 256 / 192 px tiles: 16 / 12 latents, a 4-latent blend)."""
    torch.manual_seed(0)
    return _cls("AutoencoderKLWan")(
        base_dim = 8, decoder_base_dim = 16, z_dim = 8, dim_mult = [1, 2, 4, 4], num_res_blocks = 1, attn_scales = [],
        temperal_downsample = [False, True, True], is_residual = True, patch_size = 2, scale_factor_spatial = 16,
        in_channels = 12, out_channels = 12,
    ).eval()  # fmt: skip


def ltx2():
    """LTX-2: AutoencoderKLLTX2Video, 32x spatial / 8x temporal, 3 decoder stages, non-causal reflect-padded decoder."""
    torch.manual_seed(0)
    return _cls("AutoencoderKLLTX2Video")(
        in_channels = 3, out_channels = 3, latent_channels = 8, block_out_channels = (8, 8, 8, 8),
        decoder_block_out_channels = (8, 16, 32), layers_per_block = (1, 1, 1, 1, 1),
        decoder_layers_per_block = (1, 1, 1, 1), spatial_compression_ratio = 32, temporal_compression_ratio = 8,
        decoder_causal = False, decoder_spatial_padding_mode = "reflect",
    ).eval()  # fmt: skip


def hv15():
    """HunyuanVideo-1.5: AutoencoderKLHunyuanVideo15, 16x spatial / 4x temporal (stock 256 px tiles = 16 latents,
    a 4-latent blend)."""
    torch.manual_seed(0)
    return _random_norms(
        _cls("AutoencoderKLHunyuanVideo15")(
            in_channels = 3, out_channels = 3, latent_channels = 8, block_out_channels = (32, 32, 32, 32, 32),
            layers_per_block = 1, spatial_compression_ratio = 16, temporal_compression_ratio = 4,
        ).eval()
    )  # fmt: skip


VIDEO_FAMILIES: dict[str, Callable] = {
    "wan21_a14b": wan21,
    "wan22_5b_cosmos3": wan22_5b,
    "ltx2": ltx2,
    "hv15": hv15,
}


def video_latent(
    vae: Any,
    frames: int,
    h: int,
    w: int,
    seed: int = 1,
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    c = _latent_channels(vae)
    ramp = (torch.linspace(-1.5, 1.5, h).view(h, 1) + torch.linspace(-1, 1, w).view(1, w)).view(
        1, 1, 1, h, w
    )
    return torch.randn(1, c, frames, h, w, generator = g) + ramp


def _vdecode(vae: Any, z: Any) -> Any:
    with torch.no_grad():
        return vae.decode(z, return_dict = False)[0]


# Worst row / column mean |err| as a fraction of max |ref|: the image wide tiles' bound (Qwen-Image, measured 0.0017 to
# 0.0024 here), LTX-2's own wide tiles measured 0.0048 at the 16-latent floor (2x margin; it must also halve stock's).
VIDEO_LINE_TOL = {"ltx2": 0.01}


def run_video_tiles(cell: Cell, mp: Any) -> Result:
    """The tiled video decode Studio runs (video.py enables tiling on every video load; LTX-2 gets wide tiles, the rest
    keep diffusers' stock tiles): line / seam error vs the untiled decode of a finite-receptive-field copy."""
    from core.inference import video_ltx2_vae_tiles as LT
    from core.inference import video_vae_untiled as U

    b = BRANCHES[cell.branch]
    base_build = VIDEO_FAMILIES[cell.family]
    build = lambda: local(base_build())  # noqa: E731
    frames, h, w, *rest = cell.size
    sub = rest[0] if rest else ""
    z = video_latent(build(), frames, h, w)
    ref = _ref_fp32(build, z)
    scale = float(ref.abs().max())
    base = _baseline_err(build, z, ref, b.dtype)
    vae = build().to(b.dtype)
    vae.enable_tiling()
    mp.delenv(LT.WIDE_TILES_ENV, raising = False)
    mp.delenv(U.UNTILED_ENV, raising = False)
    route = "stock tiles"
    try:  # Wan / Cosmos3 / HV1.5 seam-free tiles, where this tree has them (video.py installs them after LTX-2's)
        from core.inference import video_vae_seamfree_tiles as VW
    except ImportError:
        VW = None
    if VW is not None and VW.install(vae):
        route = "seam-free tiles"
    elif LT.install(vae):
        route = "ltx2 wide tiles"
        mp.setattr(LT, "_free_bytes", lambda device: 0)  # tight memory: the floor tiles
        if sub == "bands":
            mp.setattr(LT, "_host_band_output", lambda vae, z, ratio, itemsize: True)
        if sub == "fp32accum":
            mp.setenv(LT.DEVICE_STRIPS_ENV, "0")
    out, dt, hits = _on_branch(b, mp, vae, z, _vdecode)
    tile = vae.__dict__.get("_unsloth_last_decode_tile")
    if tile is not None:
        route += f" {tile[0]}x{tile[1]}"
    note = f"baseline {base:.3g}, ref max {scale:.3g}"
    # the stock tiles of the same latent: what a decode without Studio's tiles gives
    stock = build().to(b.dtype)
    stock.enable_tiling()
    stock_line = H.line_error(_vdecode(stock, z.to(b.dtype)).float(), ref)
    note += f", stock tiles line error {stock_line:.3g}"
    line_tol = _tile_line_tol(
        stock, stock_line, VIDEO_LINE_TOL.get(cell.family, TILE_LINE_TOL) * scale + 4 * base
    )
    v = H.check(out, ref, tol = math.inf, line_tol = line_tol, seam_k = math.inf)
    return Result(v, route + (f" [{sub}]" if sub else ""), dt, note, hits)


def run_mps_pertap(cell: Cell, mp: Any) -> Result:
    """video_vae_mps_pertap: Conv3d as per-tap Conv2d on MPS (every call below torch 2.14), with the temporal
    chunking forced to split, equals the stock decode."""
    from core.inference import video_vae_mps_pertap as P

    b = BRANCHES[cell.branch]
    build = VIDEO_FAMILIES[cell.family]
    frames, h, w, chunk = cell.size
    z = video_latent(build(), frames, h, w)
    ref = _ref_fp32(build, z)
    base = _baseline_err(build, z, ref, b.dtype)
    mp.delenv(P.PERTAP_ENV, raising = False)
    if b.device != "mps":
        mp.setattr(P, "ENGAGE_DEVICE_TYPES", ("cpu",))
    if chunk:
        import functools
        mp.setattr(P, "pertap_conv3d", functools.partial(P.pertap_conv3d, chunk_bytes = int(chunk)))
    vae = build().to(b.dtype)
    n = P.install(vae, torch_version = "2.13.0")
    out, dt, hits = _on_branch(b, mp, vae, z, lambda v, zz: _decode(v, zz, tiled = False))
    calls = P.pertap_calls(vae)
    if not calls:
        return Result(None, "not engaged", dt, f"per-tap never engaged ({n} convs wrapped)", hits)
    scale = float(ref.abs().max())
    tol = 4 * base + EXACT_ABS * scale
    return Result(
        H.check(out, ref, tol = tol, line_tol = tol), f"mps_pertap {calls} calls", dt, "", hits
    )


def run_rocm_pertap(cell: Cell, mp: Any) -> Result:
    """video_vae_rocm_pertap (Windows ROCm): decoder Conv3d as per-tap Conv2d, every call (size gate at 0)."""
    import sys

    from core.inference import video_vae_rocm_pertap as P

    b = BRANCHES[cell.branch]
    build = VIDEO_FAMILIES[cell.family]
    frames, h, w = cell.size
    z = video_latent(build(), frames, h, w)
    ref = _ref_fp32(build, z)
    base = _baseline_err(build, z, ref, b.dtype)
    mp.delenv(P.PERTAP_ENV, raising = False)
    mp.setattr(P, "ENGAGE_BYTES", 0)
    mp.setattr(P.sys, "platform", "win32")
    mp.setattr(torch.version, "hip", "7.14.60850", raising = False)
    if b.device != "cuda":
        mp.setattr(P, "ENGAGE_DEVICE_TYPES", ("cpu",))
    vae = build().to(b.dtype)
    n = P.install(vae)
    if not n:
        return Result(None, skipped = "rocm per-tap not installed on this class")
    out, dt, hits = _on_branch(b, mp, vae, z, lambda v, zz: _decode(v, zz, tiled = False))
    calls = P.pertap_calls(vae)
    if not calls:
        return Result(None, "not engaged", dt, f"per-tap never engaged ({n} convs wrapped)", hits)
    scale = float(ref.abs().max())
    tol = 4 * base + EXACT_ABS * scale
    return Result(
        H.check(out, ref, tol = tol, line_tol = tol), f"rocm_pertap {calls} calls", dt, "", hits
    )


def run_hv15_mask(cell: Cell, mp: Any) -> Result:
    """video_hv15_vae: the vectorised causal mask decodes as the stock loop does."""
    import types as _types

    from core.inference import video_hv15_vae as HV

    b = BRANCHES[cell.branch]
    frames, h, w = cell.size
    z = video_latent(hv15(), frames, h, w)
    ref = _ref_fp32(hv15, z)
    base = _baseline_err(hv15, z, ref, b.dtype)
    vae = hv15().to(b.dtype)
    n = HV.install_vectorised_causal_mask(_types.SimpleNamespace(vae = vae))
    if not n:
        return Result(None, skipped = "stock HV1.5 mask body changed upstream: not patched")
    out, dt, hits = _on_branch(b, mp, vae, z, lambda v, zz: _decode(v, zz, tiled = False))
    tol = 4 * base + EXACT_ABS * float(ref.abs().max())
    return Result(H.check(out, ref, tol = tol), f"hv15 mask x{n}", dt, f"baseline {base:.3g}", hits)


def run_wan_multigpu(cell: Cell, mp: Any) -> Result:
    """video_vae_multigpu: the Wan tiled decode with its spatial tiles split across two devices (both CPU here) is
    bitwise the stock tiled decode."""
    from core.inference import video_vae_multigpu as vm
    from core.inference.diffusion_multigpu import build_replica

    build = VIDEO_FAMILIES[cell.family]
    frames, h, w = cell.size
    vae = build()
    vae.enable_tiling()
    z = video_latent(vae, frames, h, w)
    with torch.no_grad():
        ref = vae.tiled_decode(z, return_dict = False)[0]
        t0 = time.perf_counter()
        with H.fake_device(None, mp):
            replica = build_replica(vae, torch.device("cpu"))
            out = vm.split_tiled_decode(vae, z, torch.device("cpu"), replica = replica)
        dt = time.perf_counter() - t0
    return Result(H.check(out, ref, tol = 0.0), "wan split tiles", dt)


ROUTES: dict[str, Callable[[Cell, Any], Result]] = {
    "full_map_strips": run_image,
    "wide_tiles": run_image,
    "rows": run_rows,
    "frame_cache": run_frame_cache,
    "attn_chunked": run_attn_chunked,
    "h3_canvas": run_h3_canvas,
    "video_tiles": run_video_tiles,
    "mps_pertap": run_mps_pertap,
    "rocm_pertap": run_rocm_pertap,
    "hv15_mask": run_hv15_mask,
    "wan_multigpu": run_wan_multigpu,
}


def run_cell(cell: Cell, mp: Any) -> Result:
    try:
        return ROUTES[cell.route](cell, mp)
    except _Skip as exc:
        return Result(None, skipped = str(exc))


# --- the matrix -------------------------------------------------------------------------------------------------------

STRIPS_FORCED = (
    1 << 12
)  # elements per strip: every stage of the tiny decoders runs in several strips
_KL_BRANCHES = (
    "cpu", "cpu_bf16", "mps_bf16", "mps_fp16", "mps_bf16_readfault", "mps_bf16_writefault", "mps_fp16_writefault",
    "rocm_bf16", "cuda_sm89_bf16", "cuda_sm75_fp16",
)  # fmt: skip
_TILE_BRANCHES = ("cpu", "cpu_bf16", "mps_bf16", "rocm_bf16", "cuda_sm89_bf16")


def matrix() -> list:
    cells = []
    add = cells.append
    # whole-map row strips (KL family): many strips, an odd size, an extreme aspect
    for fam in KL_FAMILIES:
        for br in _KL_BRANCHES:
            for size in (
                (40, 56, STRIPS_FORCED),
                (33, 47, STRIPS_FORCED * 2),
                (16, 120, STRIPS_FORCED),
            ):
                fast = (
                    fam == "kl_flux1_zimage"
                    and size[0] == 40
                    and br in ("cpu", "mps_bf16_readfault", "mps_bf16_writefault", "rocm_bf16")
                )
                add(
                    Cell(
                        fam,
                        "full_map_strips",
                        br,
                        size,
                        fast = fast
                        or (fam == "flux2_klein" and size[0] == 40 and br == "mps_fp16_writefault"),
                    )
                )
    # wide tiles (every image VAE): just over one tile, odd, extreme aspect
    for fam in IMAGE_FAMILIES:
        # HunyuanImage-2.1 in bf16 takes about an hour per cell on a CPU without native bf16: fp32 only
        for br in _TILE_BRANCHES if fam != "hunyuan_image21" else ("cpu",):
            # the forced device branches decode the same tiles as cpu_bf16 (identical numbers): one size each
            for size in (
                ((40, 56), (33, 71), (24, 100)) if br in ("cpu", "cpu_bf16") else ((40, 56),)
            ):
                fast = (
                    br == "cpu" and size == (40, 56) and fam in ("qwen_image_krea2", "qwen_image21")
                )
                add(Cell(fam, "wide_tiles", br, size, fast = fast))
    for fam in ("qwen_image_krea2", "qwen_image21"):
        for br in ("cpu", "mps_bf16"):
            add(Cell(fam, "rows", br, (3, 24, 24, 1), fast = br == "cpu" and fam == "qwen_image21"))
            add(Cell(fam, "rows", br, (5, 16, 24, 2)))
            add(Cell(fam, "frame_cache", br, (24, 40), fast = br == "cpu" and fam == "qwen_image21"))
    add(Cell("wan22_5b_cosmos3", "frame_cache", "cpu", (16, 24)))
    for fam in ("kl_flux1_zimage", "flux2_klein", "qwen_image_krea2", "wan21_a14b"):
        for br in ("rocm_bf16", "mps_bf16", "mps_fp16"):
            add(
                Cell(
                    fam,
                    "attn_chunked",
                    br,
                    (24, 40, 0),
                    fast = fam == "kl_flux1_zimage" and br == "mps_bf16",
                )
            )
    for br in ("cpu", "mps_bf16", "cuda_sm89_bf16"):
        for size in ((6, 9), (10, 5), (3, 12)):
            add(Cell("h3_image", "h3_canvas", br, size, fast = br == "cpu" and size == (6, 9)))
        add(Cell("h3_image", "h3_canvas", br, (6, 9, 3), fast = br == "cuda_sm89_bf16"))
    # video: LTX-2 wide tiles per accumulation path, then the stock tiles every other video VAE keeps
    for br, size in (
        ("cpu", (2, 22, 38)), ("cpu", (2, 22, 38, "fp32accum")), ("cpu_bf16", (2, 40, 38)),
        ("cpu_bf16", (2, 40, 38, "bands")), ("cpu_bf16", (3, 18, 60)), ("mps_bf16", (2, 40, 38)),
        ("cuda_sm89_bf16", (2, 40, 38)), ("cuda_sm89_bf16", (2, 40, 38, "bands")),
    ):  # fmt: skip
        add(Cell("ltx2", "video_tiles", br, size, fast = br == "cpu" and len(size) == 3))
    for fam in ("wan21_a14b", "wan22_5b_cosmos3", "hv15"):
        # MPS: Wan2.1 alone (the 5B's bf16 decode, and HV1.5's stock bf16 tiles on the forced MPS branch, run for over
        # an hour on a CPU runner; HV1.5's MPS branch is covered by its per-tap and causal-mask cells)
        for br in ("cpu", "mps_bf16") if fam == "wan21_a14b" else ("cpu",):
            add(
                Cell(
                    fam,
                    "video_tiles",
                    br,
                    (2, 40, 56),
                    fast = br == "cpu" and fam == "wan22_5b_cosmos3",
                )
            )
    for fam, size in (
        ("wan21_a14b", (3, 16, 16)),
        ("wan22_5b_cosmos3", (3, 16, 16)),
        ("ltx2", (2, 8, 8)),
        ("hv15", (2, 8, 8)),
    ):
        for chunk in (0, 4096):
            add(
                Cell(
                    fam,
                    "mps_pertap",
                    "mps_bf16",
                    (*size, chunk),
                    fast = fam == "wan21_a14b" and chunk,
                )
            )
        add(Cell(fam, "mps_pertap", "mps_fp16", (*size, 4096)))
    add(Cell("ltx2", "rocm_pertap", "rocm_win_bf16", (2, 8, 8), fast = True))
    add(Cell("ltx2", "rocm_pertap", "rocm_win_bf16", (3, 12, 20)))
    add(Cell("hv15", "hv15_mask", "cpu", (2, 8, 8), fast = True))
    add(Cell("hv15", "hv15_mask", "mps_bf16", (2, 8, 8)))
    for fam in ("wan21_a14b", "wan22_5b_cosmos3"):
        add(Cell(fam, "wan_multigpu", "cpu", (2, 40, 56), fast = fam == "wan21_a14b"))
    return cells


FAST = [c for c in matrix() if c.fast]


# The route a cell must have taken (a silent fallback to another decode proves nothing about the route under test).
ENGAGED = {
    "full_map_strips": ("full_map_strips", "stock_whole_forward"),
    "wide_tiles": ("wide_tiles",),
    "rows": ("rows",),
    "frame_cache": ("frame_cache",),
    "attn_chunked": ("attn_chunked",),
    "h3_canvas": ("canvas tiles",),
    "mps_pertap": ("mps_pertap",),
    "rocm_pertap": ("rocm_pertap",),
    "hv15_mask": ("hv15 mask",),
    "wan_multigpu": ("wan split",),
    "video_tiles": ("ltx2 wide tiles", "seam-free tiles", "stock tiles"),
}


def engaged(cell: Cell, result: Result) -> bool:
    return result.route.startswith(ENGAGED[cell.route])


def run_report(cells: list, out_dir: str) -> int:
    """Run ``cells`` (each in its own MonkeyPatch), print one line per cell, write results.json and table.md."""
    import json
    import pytest

    os.makedirs(out_dir, exist_ok = True)
    rows, fails = [], 0
    t_all = time.perf_counter()
    for cell in cells:
        t0 = time.perf_counter()
        with pytest.MonkeyPatch.context() as mp:
            try:
                res = run_cell(cell, mp)
                row = res.row()
                if res.skipped is None and not engaged(cell, res):
                    row.update(
                        ok = False, why = f"route not engaged ({res.route}); {row.get('why', '')}"
                    )
            except Exception as exc:  # noqa: BLE001
                row = {"ok": False, "why": f"error: {type(exc).__name__}: {exc}"[:400]}
        row.update(id = cell.id, family = cell.family, route = cell.route, branch = cell.branch,
                   size = list(cell.size), fast = cell.fast, wall = round(time.perf_counter() - t0, 2))  # fmt: skip
        fails += row.get("ok") is False
        rows.append(row)
        print(json.dumps(row), flush = True)
    total = time.perf_counter() - t_all
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"cells": rows, "seconds": total, "torch": torch.__version__}, f, indent = 1)
    with open(os.path.join(out_dir, "table.md"), "w") as f:
        f.write(
            "| family | route | branch | size | verdict | route taken | max err | line err | tol | why |\n"
        )
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            verdict = {True: "PASS", False: "FAIL", None: "SKIP"}[r.get("ok")]
            f.write(
                f"| {r['family']} | {r['route']} | {r['branch']} | {'x'.join(map(str, r['size']))} | {verdict} | "
                f"{r.get('route_taken', '')} | {r.get('max_err', ''):.3g} | {r.get('line_err', ''):.3g} | "
                f"{r.get('tol', ''):.3g} | {r.get('why', '')} |\n"
                if isinstance(r.get("max_err"), float)
                else f"| {r['family']} | {r['route']} | {r['branch']} | {'x'.join(map(str, r['size']))} | {verdict} | "
                f"{r.get('route_taken', '')} |  |  |  | {r.get('why', '')} |\n"
            )
    print(f"cells {len(rows)} failed {fails} seconds {total:.0f}", flush = True)
    return fails


if __name__ == "__main__":
    import argparse
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [here, os.path.dirname(here)]
    ap = argparse.ArgumentParser(
        description = "Run the VAE seam matrix and write results.json / table.md"
    )
    ap.add_argument("--out", required = True)
    ap.add_argument("--fast", action = "store_true")
    ap.add_argument("--only", default = "", help = "comma-separated substrings of cell ids")
    a = ap.parse_args()
    todo = FAST if a.fast else matrix()
    if a.only:
        keys = a.only.split(",")
        todo = [c for c in todo if any(k in c.id for k in keys)]
    run_report(todo, a.out)
