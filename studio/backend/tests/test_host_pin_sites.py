# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Page-locks must ask host_pinning_allowed. Source only: CI has no diffusers."""

from __future__ import annotations

import ast
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]


# No own gate: reached only through one, or exempt for the reason given.
_REACHED_THROUGH_A_GATE = {
    ("core/inference/diffusion_fast_load.py", "_ring_copy"): "fast_upload",
    ("core/inference/diffusion_minimax_h3_image_te_read.py", "_page_locked"): "wanted",
    ("core/inference/video_minimax_h3_vae_hosted.py", "_PinnedRoom.empty"): "_pin_while_reading",
    (
        "core/inference/diffusion_memory.py",
        "install_torchao_v1_int8_pin_ops._pinned",
    ): "torchao's pin op: runs when a gated site pins",
    ("core/inference/diffusion_memory.py", "_RegisteredHostBuffer.register"): "_fast_pin_supported",
    (
        "core/inference/diffusion_memory.py",
        "_GroupPinner._fast_result",
    ): "_background_pin_enabled / use_stream",
    (
        "core/inference/diffusion_memory.py",
        "_GroupPinner._run",
    ): "_background_pin_enabled / use_stream",
    (
        "core/inference/diffusion_memory.py",
        "_background_pin_one",
    ): "_GroupPinner._run only (see test_the_group_pin_helper_is_reached_only_through_the_group_pinner)",
    (
        "core/inference/diffusion_offload_prefetch.py",
        "GroupPrefetcher._issue",
    ): "streamed groups only (use_stream)",
    (
        "core/inference/diffusion_pinned_arena.py",
        "_alloc_slab",
    ): "group offload with use_stream only",
    (
        "core/inference/diffusion_pinned_arena.py",
        "PinnedArena.pin_plain",
    ): "group offload with use_stream only",
    (
        "core/inference/diffusion_segment.py",
        "_HostWeights._repack",
    ): "MaskSegmenter park passes pin=",
    (
        "core/inference/diffusion_small_host.py",
        "_EncoderPrefetcher._ensure_stage",
    ): "install_encoder_prefetch",
    (
        "core/inference/video_minimax_h3_te.py",
        "pin_module_in_place",
    ): "h3_te_pin_allowed / stream_h3_text_encoder",
    (
        "core/inference/video_minimax_h3_te.py",
        "_pinned_arena",
    ): "pin_module_in_place",
    (
        "core/inference/video_minimax_h3_residency.py",
        "_pin_host_tensor",
    ): "_H3BlockPinner._run only, built by defer_streamed_block_pins behind _background_pin_enabled / "
    "_fast_pin_supported / h3_te_pin_allowed (the admit too), all on the target device",
    ("core/inference/diffusion_lora_fuse.py", "fuse"): "_host_backup_pinned",
    (
        "core/inference/diffusion_adaln_precompute.py",
        "_pin",
    ): "_host_pinner returns it only after host_pinning_allowed(device); _same_kind only off _pageable",
    (
        "core/inference/diffusion_adaln_precompute.py",
        "_group_host_copy",
    ): "streamed groups only (use_stream)",
    (
        "core/inference/diffusion_int8_attention.py",
        "_check_sinks",
    ): "exempt: a few KiB of int32 counts read back without a stall",
    (
        "core/inference/diffusion_minimax_h3_image.py",
        "HostParked._to_host",
    ): "park_on_host callers pass pin=host_pinning_allowed(device)",
    (
        "core/inference/diffusion_minimax_h3_image.py",
        "_pinned_bytes",
    ): "exempt: one buffer the size of the largest encoder tensor; the direct copy hangs on gfx1151 too",
    (
        "core/inference/diffusion_tp2.py",
        "HostSwap._bufs",
    ): "pin_memory=self.pin, set in __init__ from host_pinning_allowed on both cards",
    (
        "core/inference/diffusion_transformer_quant.py",
        "_upload_staged",
    ): "_hop_each: staged = host_pinning_allowed(work)",
    (
        "core/inference/video_ltx2_vae_tiles.py",
        "_to_host",
    ): "_decode_bands only, behind _host_band_output's device_is_integrated(device)",
    (
        "core/training/diffusion_gc_budget.py",
        "_to_host",
    ): "StepReplay.record passes pin=host_pinning_allowed(self.device)",
    (
        "core/training/diffusion_te_stream.py",
        "_Registered.__init__",
    ): "TextEncoderStreamer pins only within pin_budget, 0 unless host_pinning_allowed(device)",
    (
        "core/inference/diffusion_memory.py",
        "wsl2_pin_headroom",
    ): "held only while weights pin (_GroupPinner, pinned_arena_for_group_offload), freed after; WSL2 has no iGPU CUDA",
    (
        "core/inference/diffusion_offload_prefetch.py",
        "_pin_or_pageable",
    ): "streamed groups only (use_stream)",
    (
        "core/inference/diffusion_staging_slots.py",
        "_page_locked",
    ): "GroupPrefetcher._issue only: streamed groups (use_stream)",
    ("core/inference/diffusion_preview.py", "_device_map.upload"): "exempt: tiny, async preview",
    (
        "core/inference/diffusion_rocm_weight_pitch.py",
        "_host_buffer",
    ): "exempt: Windows only, one buffer the size of the largest layer; pageable uploads keep ~4 GiB of RAM",
    (
        "core/inference/diffusion_preview.py",
        "LatentPreviewer.__init__",
    ): "exempt: tiny, async preview",
}


def _parsed(paths, *names):
    for path in sorted(paths):
        text = path.read_text(encoding = "utf-8")
        if any(name in text for name in names):
            yield path, ast.parse(text)


def _pin_sites():
    for path, tree in _parsed((BACKEND / "core").rglob("*.py"), "pin_memory", "cudaHostRegister"):
        rel = path.relative_to(BACKEND).as_posix()

        def visit(node, chain):
            for child in ast.iter_child_nodes(node):
                here = chain
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    here = chain + [child]
                if isinstance(child, ast.Call):
                    func = child.func
                    hit = isinstance(func, ast.Attribute) and func.attr in (
                        "pin_memory",
                        "cudaHostRegister",
                    )
                    for kw in child.keywords:
                        if kw.arg == "pin_memory" and not (
                            isinstance(kw.value, ast.Constant) and kw.value.value is False
                        ):
                            hit = True
                    if hit:
                        yield rel, ".".join(n.name for n in here), here, child.lineno
                yield from visit(child, here)

        yield from visit(tree, [])


def test_every_pinning_site_asks_the_integrated_gpu_predicate_or_is_reached_through_one():
    ungated = []
    for rel, qualname, chain, line in _pin_sites():
        funcs = [n for n in chain if not isinstance(n, ast.ClassDef)]
        if any("host_pinning_allowed" in ast.unparse(n) for n in funcs):
            continue
        if (rel, qualname) in _REACHED_THROUGH_A_GATE:
            continue
        ungated.append(f"{rel}:{line} {qualname}")
    assert not ungated, "pinning without asking host_pinning_allowed: " + ", ".join(ungated)


def test_the_group_pin_helper_is_reached_only_through_the_group_pinner():
    tree = ast.parse((BACKEND / "core/inference/diffusion_memory.py").read_text(encoding = "utf-8"))
    users = []

    def visit(node, chain):
        for child in ast.iter_child_nodes(node):
            here = chain
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                here = chain + [child.name]
            if isinstance(child, ast.Name) and child.id == "_background_pin_one":
                users.append(".".join(here))
            visit(child, here)

    visit(tree, [])
    assert users and set(users) == {"_GroupPinner._run"}, users


def test_every_cuda_group_offload_stream_asks_the_predicate():
    # diffusers pins every streamed group's host copy.
    loose = []
    for path, tree in _parsed((BACKEND / "core" / "inference").glob("*.py"), "use_stream"):
        for node in ast.walk(tree):
            value = None
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "use_stream" for t in node.targets
            ):
                value = node.value
            elif isinstance(node, ast.keyword) and node.arg == "use_stream":
                value = node.value
            if value is None:
                continue
            text = ast.unparse(value)
            if "'cuda'" in text and "host_pinning_allowed" not in text and "pinning" not in text:
                loose.append(f"{path.name}:{getattr(value, 'lineno', '?')} {text}")
    assert not loose, loose


def test_the_h3_block_pin_helper_is_reached_only_through_the_gated_deferral():
    tree = ast.parse(
        (BACKEND / "core/inference/video_minimax_h3_residency.py").read_text(encoding = "utf-8")
    )
    funcs = {
        n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    def users(name):
        return sorted(
            f
            for f, node in funcs.items()
            if f != name and any(isinstance(x, ast.Name) and x.id == name for x in ast.walk(node))
        )

    assert users("_pin_host_tensor") == [
        "_h3_block_pinner_cls",
        "_host_copy_of",
        "_repin_leaves_in",
        "_run",
        "compact_host_slabs",
    ]
    assert users("_h3_block_pinner_cls") == ["defer_streamed_block_pins"]
    assert users("_host_copy_of") == ["rebuild_host_copy"]
    assert users("_repin_leaves_in") == ["compact_host_slabs"]
    for gated in ("rebuild_host_copy", "compact_host_slabs"):
        assert "host_pinning_allowed(getattr(g" in ast.unparse(funcs[gated]) or (
            "host_pinning_allowed(getattr(group" in ast.unparse(funcs[gated])
        )
    gate = ast.unparse(funcs["defer_streamed_block_pins"])
    for asked in (
        "_background_pin_enabled(device)",
        "_fast_pin_supported(device)",
        "h3_te_pin_allowed(group_payload_bytes(lazy[0]), device)",
    ):
        assert asked in gate
    assert gate.index("_fast_pin_supported(device)") < gate.index("_h3_block_pinner_cls()")


def test_only_deviceless_sites_ask_the_predicate_without_a_device():
    # Every other site knows its onload target; asking the current device there misclassifies mixed hosts.
    allowed = {
        # probes and keys the current device by contract
        ("core/inference/diffusion_memory.py", "_offload_cost_measurements"),
        # asked while planning, before the load has picked its device object
        ("core/inference/diffusion_memory.py", "torchao_stream_staged"),
        # runs on the loading thread, which _device_target already pinned to the load's card
        ("core/inference/video.py", "_video_offload_vram_floor_mib"),
        # device == "cuda" (the current device) is checked first
        ("core/training/diffusion_dit_trainer.py", "_build_latent_cache"),
        ("core/training/diffusion_dit_trainer.py", "_load_warm_conditioning"),
        ("core/training/diffusion_dit_trainer.py", "_pin_caption_embeds"),
        ("core/training/diffusion_h3_trainer.py", "_train_h3"),
        ("core/training/diffusion_lora_trainer.py", "_build_sdxl_latent_cache"),
    }
    bare = set()
    for path, tree in _parsed((BACKEND / "core").rglob("*.py"), "host_pinning_allowed"):
        rel = path.relative_to(BACKEND).as_posix()
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "host_pinning_allowed"
                    and not node.args
                    and not node.keywords
                ):
                    bare.add((rel, fn.name))
    assert bare <= allowed, sorted(bare - allowed)
