# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A load that finds no denoiser on the disk must be asked about before the loaded model goes. Three places judge that:
the check of the load route, the download plan, and the load itself. They must agree for every setting on every card."""

from __future__ import annotations

import itertools
import shutil
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_memory as dm  # noqa: E402
from core.inference import diffusion_transformer_quant as tq  # noqa: E402
from core.inference import rocm_bf16  # noqa: E402
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402
from test_image_plan_outgoing_ram import (  # noqa: E402,F401
    BASE_FILES,
    GIB,
    INT8,
    INT8_FILES,
    SHARDS,
    pc,
)
from test_media_files_not_here import _snapshot  # noqa: E402

FP8 = "Z-Image-Turbo-FP8.safetensors"
HOSTED = {"int8": INT8, "fp8": FP8}
KLEIN, KLEIN_FP8 = "black-forest-labs/flux-3-image-klein", "unsloth/flux-3-image-klein-FP8"
KLEIN_HOSTED = {
    "int8": "flux-3-image-klein-INT8-ConvRot.safetensors",
    "fp8": "flux-3-image-klein-FP8.safetensors",
}
TURBO, BASE = (
    "Tongyi-MAI/Z-Image-Turbo",
    "Tongyi-MAI/Z-Image",
)  # nobody hosts an 8-bit file of the second
SPEEDS = (None, "off", "eager", "max")
QUANTS = (None, "int8", "fp8", "none")
# backend, dtype, GB, kind of memory, gfx or CUDA capability, Windows
CARDS = {
    "nvidia": ("cuda", torch.bfloat16, 32, "discrete_vram", (8, 9), False),
    "t4": ("cuda", torch.float16, 15, "discrete_vram", (7, 5), False),
    "ryzen_ai_max": ("rocm", torch.bfloat16, 96, "unified_memory", "gfx1151", False),
    "ryzen_ai_max_windows": ("rocm", torch.bfloat16, 96, "unified_memory", "gfx1151", True),
    "radeon": ("rocm", torch.bfloat16, 32, "discrete_vram", "gfx1201", False),
    # These read klein's INT8 file, and the smaller two stream it; other Radeons build INT8 from the 16-bit file.
    "radeon_16gb": ("rocm", torch.bfloat16, 16, "discrete_vram", "gfx1201", False),
    "radeon_12gb": ("rocm", torch.bfloat16, 12, "discrete_vram", "gfx1201", False),
    "radeon_8gb": ("rocm", torch.bfloat16, 8, "discrete_vram", "gfx1200", False),
    "rx_7700_xt": ("rocm", torch.bfloat16, 12, "discrete_vram", "gfx1101", False),
    "no_card": ("cpu", torch.float32, 64, "system_memory", None, False),
}


@pytest.fixture
def pick(pc, monkeypatch, tmp_path):  # noqa: F811
    from huggingface_hub import constants

    patch, backend_cls = monkeypatch.setattr, D.DiffusionBackend
    disk: set[str] = set()
    pc.free = 48 * GIB
    patch(
        D, "_release_failed_load_memory", lambda *a, **k: None
    )  # a full collection for each refusal
    patch(dm, "_host_ram_capacity_mib", lambda: 64 * GIB)
    patch(D, "hub_cache_dir", lambda: str(tmp_path / "hub"))
    patch(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    for name in (FP8, *KLEIN_HOSTED.values()):
        monkeypatch.setitem(INT8_FILES, name, 6_200_000_000)
    patch(
        backend_cls, "_hub_file_is_cached", staticmethod(lambda repo, name, *a, **k: name in disk)
    )
    patch(
        backend_cls, "_files_already_cached", lambda self, repo, files, *a, **k: set(files) & disk
    )
    patch(backend_cls, "_prefetch_files", lambda self, *a, **k: None)
    patch(backend_cls, "_te_prequant_plan_files", staticmethod(lambda *a, **k: {}))
    patch(backend_cls, "declared_footprint_shortfall", lambda self, *a, **k: None)
    patch(D, "prefer_ungated_mirror", lambda base, *a, **k: base)
    patch(D, "gguf_is_released_model", lambda *a, **k: True)
    for name in ("flux2_pick_compatible", "flux3_pick_compatible", "pick_is_not_speech"):
        patch(D, f"assert_{name}", lambda *a, **k: None)

    def on(card):
        backend, dtype, gib, kind, arch, windows = CARDS[card]
        device, rocm = "cpu" if backend == "cpu" else "cuda", backend == "rocm"
        gpu = device == "cuda"
        target = DiffusionDeviceTarget(
            device = device,
            dtype = dtype,
            backend = backend,
            vendor = "amd" if rocm else "nvidia" if gpu else None,
            supports_model_cpu_offload = gpu,
            supports_default_torch_compile = gpu,
            supports_pinned_transfer = gpu,
            ordinal = 0 if gpu else None,
        )
        memory = dm.DeviceMemory(backend, device, kind, (gib - 1) * GIB, gib * GIB)
        patch(D, "resolve_diffusion_device_target", lambda **_k: target)
        patch(backend_cls, "_target_for_ordinal", lambda *_a, **_k: target)
        for module in (D, dm):
            patch(module, "snapshot_device_memory", lambda _t: memory)
        if rocm:
            from core.inference import diffusion_layer_split_plan as split

            props = types.SimpleNamespace(gcnArchName = arch, total_memory = gib << 30)
            patch(split, "_rocm_card_unified", lambda _ordinal: kind == "unified_memory")
            patch(torch.cuda, "get_device_properties", lambda index = None: props)
            patch(torch.cuda, "current_device", lambda: 0)
        for module in (D, tq):
            patch(module, "dense_transformer_supported", lambda _t: card == "nvidia")
        patch(dm, "is_rocm_torch", lambda _t: rocm)
        patch(tq, "torch_is_rocm", lambda: rocm)
        patch(tq, "is_stubbed", lambda _name: False)
        patch(rocm_bf16, "_device_gfx_arch", lambda *_a: arch)
        for name in ("_capability", "_target_capability"):
            patch(tq, name, lambda *_a, **_k: arch)
        patch(tq, "rocm_rdna_w8a8_ready", lambda ordinal = None: True)
        patch(tq, "_rdna_compile_tier_proven", lambda _t: not windows)
        patch(tq, "_rdna_triton_w8a8_ready", lambda _t: windows)
        patch(D, "compile_eligible", lambda *_a, **_k: gpu and not windows)
        if windows:
            patch(tq, "_sys", types.SimpleNamespace(platform = "win32", modules = {}))

    def files(model, *names):
        shutil.rmtree(tmp_path / "hub", ignore_errors = True)
        disk.clear()
        disk.update({*(BASE_FILES.keys() - SHARDS), *names, "model-Q4_K_M.gguf"})
        ready = {*HOSTED.values(), *KLEIN_HOSTED.values()}
        _snapshot(tmp_path / "hub", model, *(disk - ready - {"model-Q4_K_M.gguf"}))
        if disk & ready:
            repo = KLEIN_FP8 if model == KLEIN else "unsloth/Z-Image-Turbo-FP8"
            _snapshot(tmp_path / "hub", repo, *(disk & ready))

    def ask(model, kind, **settings):
        """(the route's check misses files, the plan offers them, why the load stops before the old model goes)"""
        what = dict(repo_id = model, model_kind = "pipeline")
        if kind == "gguf":
            repo = f"unsloth/{model.split('/')[1]}-GGUF"
            what = dict(repo_id = repo, gguf_filename = "model-Q4_K_M.gguf", model_kind = "gguf")
            what["base_repo"] = model
        backend = D.DiffusionBackend()
        named = {k: v for k, v in what.items() if k not in ("repo_id", "model_kind")}
        lacks = backend.lacks_denoiser_files(
            detect_family(model), what["repo_id"], kind = kind, **named, **settings
        )
        plan = backend.download_plan(**what, **settings)
        offered = {name for entry in plan["entries"] for name in entry["files"]}
        reached = []
        backend.load_pipeline = lambda **_k: reached.append(True)
        backend._state = types.SimpleNamespace(pipe = None)
        backend._loading = D._LoadingState(repo_id = what["repo_id"], base_repo = None)
        backend._load_token = 7
        backend._run_load(_load_token = 7, local_files_only = True, **what, **settings)
        error = None if reached else backend._loading.error
        return lacks, bool(offered & {*SHARDS, *HOSTED.values(), *KLEIN_HOSTED.values()}), error

    return types.SimpleNamespace(on = on, files = files, ask = ask)


# An 8-bit build of a GGUF needs a newer NVIDIA card: elsewhere the route refuses it at once.
@pytest.mark.parametrize(
    "card, model, kind",
    [
        *((card, TURBO, "pipeline") for card in CARDS),
        *((card, KLEIN, "pipeline") for card in CARDS if card.startswith(("radeon", "rx"))),
        *(("nvidia", m, "gguf") for m in (TURBO, BASE)),
    ],
)
def test_the_check_the_plan_and_the_load_agree(pick, card, model, kind):
    pick.on(card)
    wrong, stopped = [], 0
    ready = {TURBO: HOSTED, KLEIN: KLEIN_HOSTED}.get(model)
    for have in [(), ("int8",), ("fp8",)] if ready else [()]:
        pick.files(model, *(ready[scheme] for scheme in have))
        for speed, quant in itertools.product(SPEEDS, QUANTS):
            lacks, offered, error = pick.ask(model, kind, speed_mode = speed, transformer_quant = quant)
            missing = error is not None and "not on this computer" in error
            stopped += missing
            if error is not None and not missing or not lacks == offered == missing:
                wrong.append((have, speed, quant, lacks, offered, error))
    assert not wrong
    assert stopped


@pytest.mark.parametrize("card", ["nvidia", "ryzen_ai_max"])
def test_with_the_16_bit_weights_here_nothing_is_asked(pick, card):
    pick.on(card)
    pick.files(TURBO, INT8, *SHARDS)
    for speed, quant in itertools.product(SPEEDS, (None, "int8", "none")):
        assert pick.ask(TURBO, "pipeline", speed_mode = speed, transformer_quant = quant) == (
            False,
            False,
            None,
        )


@pytest.mark.parametrize(
    "card, enough",
    [("radeon_16gb", True), ("radeon_12gb", True), ("radeon_8gb", True), ("rx_7700_xt", False)],
)
def test_the_int8_file_of_klein_is_all_a_small_radeon_needs(pick, card, enough):
    pick.on(card)
    pick.files(KLEIN, KLEIN_HOSTED["int8"])
    for quant in (None, "int8"):
        lacks, offered, error = pick.ask(KLEIN, "pipeline", transformer_quant = quant)
        assert (lacks, offered, error is None) == (not enough, not enough, enough), quant


def test_the_settings_that_lost_the_model(pick):
    """Speed Off with INT8 by hand on a GGUF, and Speed Eager after Automatic ran from the INT8 file on a Radeon."""
    pick.on("nvidia")
    pick.files(BASE)
    said = "Z-Image-GGUF needs files that are not on this computer for these settings. Nothing was unloaded."
    for quant in ("int8", "fp8"):
        lacks, offered, error = pick.ask(BASE, "gguf", speed_mode = "off", transformer_quant = quant)
        assert lacks and offered and error.startswith(said)
    assert pick.ask(BASE, "gguf", speed_mode = "off") == (False, False, None)
    pick.on("ryzen_ai_max")
    pick.files(TURBO, INT8)
    assert pick.ask(TURBO, "pipeline") == (False, False, None)
    lacks, offered, error = pick.ask(TURBO, "pipeline", speed_mode = "eager")
    assert lacks and offered and "Nothing was unloaded" in error
