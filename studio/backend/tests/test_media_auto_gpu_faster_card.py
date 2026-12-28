# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_device as dd  # noqa: E402
from core.inference.diffusion_families import _FAMILIES as IMAGE_FAMILIES  # noqa: E402
from core.inference.video_families import _FAMILIES as VIDEO_FAMILIES  # noqa: E402
from utils.hardware import hardware as hw  # noqa: E402
from utils.hardware import nvidia  # noqa: E402

GIB = 1024**3
FAMILIES = {f.name: f for f in (*IMAGE_FAMILIES, *VIDEO_FAMILIES)}
# name: (compute capability, GB, memory GB/s, SM x GHz)
CARDS = {
    "2080Ti": ((7, 5), 11, 616.0, 105.1),
    "3060": ((8, 6), 12, 360.0, 49.8),
    "3080Ti": ((8, 6), 12, 912.1, 133.2),
    "3090": ((8, 6), 24, 936.1, 139.0),
    "4060": ((8, 9), 8, 272.0, 59.0),
    "4070": ((8, 9), 12, 504.2, 113.9),
    "4070TiS": ((8, 9), 16, 672.3, 172.3),
    "4090": ((8, 9), 24, 1008.1, 322.6),
    "5060": ((12, 0), 8, 448.0, 74.9),
    "5070": ((12, 0), 12, 672.0, 120.6),
    "5060Ti": ((12, 0), 16, 448.0, 92.6),
    "5080": ((12, 0), 16, 960.0, 219.8),
}


@pytest.fixture
def pc(monkeypatch):
    from routes import inference as routes

    patch = monkeypatch.setattr
    host = types.SimpleNamespace(names = [], used = [], probes = 0, widths = {})

    def rows(_spec = None):
        return {
            "available": True,
            "devices": [
                {
                    "index": i,
                    "vram_total_gb": float(CARDS[n][1]),
                    "vram_used_gb": u,
                    "pcie_link_width": host.widths.get(n, 16),
                    "pcie_link_gen": 5 if CARDS[n][0] >= (12, 0) else 4,
                }
                for i, (n, u) in enumerate(zip(host.names, host.used))
            ],
        }

    def speeds():
        host.probes += 1
        return {i: CARDS[n][2:] for i, n in enumerate(host.names)}

    def target(*, ordinal = None):
        return dd.DiffusionDeviceTarget(
            device = "cuda",
            dtype = torch.bfloat16,
            backend = "cuda",
            vendor = "nvidia",
            supports_model_cpu_offload = True,
            supports_default_torch_compile = True,
            supports_pinned_transfer = True,
            ordinal = ordinal,
        )

    def mem_get_info(o):
        total = CARDS[host.names[o]][1]
        return int((total - host.used[o]) * GIB), int(total * GIB)

    patch(
        nvidia,
        "get_compute_capabilities",
        lambda: {i: CARDS[n][0] for i, n in enumerate(host.names)},
    )
    patch(nvidia, "get_cuda_card_speeds", lambda **_kw: speeds())
    patch(hw, "_cuda_cards_identical", lambda ids = None: len({host.names[i] for i in ids}) == 1)
    patch(hw, "IS_ROCM", False)
    patch(hw, "get_device", lambda: hw.DeviceType.CUDA)
    patch(hw, "get_parent_visible_gpu_ids", lambda: list(range(len(host.names))))
    patch(hw, "_nvidia_mig_gpu_indices_or_none", lambda: set())
    patch(hw, "_cuda_instance_ids_active", lambda: False)
    patch(hw, "_cuda_order_matches_smi", lambda: True)
    patch(hw, "_integrated_cuda_rows", lambda ids: ({}, "index"))
    patch(hw, "_get_parent_visible_gpu_spec", lambda: {"numeric_ids": list(range(len(host.names)))})
    patch(hw, "_smi_visible_utilization", rows)
    patch(hw, "resolve_requested_gpu_ids", lambda ids, **_k: list(ids))
    for module in (dd, D):
        patch(module, "resolve_diffusion_device_target", target)
    patch(dd, "auto_cuda_ranking_possible_cached", lambda: True)
    patch(dd, "auto_cuda_ranking_possible", lambda: True)
    patch(dd, "_outgoing_vram_bytes", dict)
    patch(dd, "_PINNED_AWAY_FROM_ZERO", False)
    patch(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_RANK_FASTER", raising = False)

    def pick(
        names,
        used,
        model = "flux.3-klein",
        gpu_ids = None,
        **request,
    ):
        host.names, host.used = names.split("+"), list(used)
        load = {}
        if hasattr(dd, "card_rule"):
            fam = FAMILIES[model]
            request = types.SimpleNamespace(**{"model_path": fam.base_repo, **request})
            load = {"request": request, "fam": fam}
        ordinal = asyncio.run(routes._selected_gpu_ordinal(gpu_ids, **load))
        return host.names[ordinal or 0]

    pick.host = host
    return pick


@pytest.mark.parametrize(
    "names, used, card",
    [
        ("5060+3090", (0.9, 0.1), "3090"),
        ("5060Ti+3090", (0.9, 0.1), "3090"),
        ("4060+3090", (0.9, 0.1), "3090"),
        ("5080+4090", (0.9, 0.1), "4090"),
        ("5060Ti+4090", (0.1, 0.9), "4090"),
    ],
)
def test_a_newer_small_card_in_the_first_slot_does_not_rule_out_the_big_one(pc, names, used, card):
    assert pc(names, used) == card


@pytest.mark.parametrize(
    "names, used, card",
    [
        ("3090+4090", (0.1, 0.1), "4090"),
        ("3090+4090", (0.1, 1.5), "4090"),
        ("5060Ti+5080", (0.1, 1.2), "5080"),
    ],
)
def test_the_faster_of_two_cards_with_the_same_room_wins(pc, names, used, card):
    assert pc(names, used) == card


@pytest.mark.parametrize(
    "names, used, card",
    [
        ("4090+3090", (1.5, 0.1), "4090"),
        ("4070TiS+3090", (0.9, 0.1), "4070TiS"),
        ("5070+3090", (0.9, 0.1), "5070"),
        ("4070+3090", (0.9, 0.1), "4070"),
        ("5060Ti+3090", (0.1, 12.0), "5060Ti"),
        ("3090+4090", (0.1, 8.0), "3090"),
        ("3090+5080", (0.1, 0.1), "3090"),
        ("3060+2080Ti", (0.1, 0.1), "3060"),
        ("3060+3090", (0.1, 0.1), "3090"),
        ("3090+3090", (0.1, 0.1), "3090"),
    ],
)
def test_other_pairs_keep_their_card(pc, names, used, card):
    assert pc(names, used) == card


@pytest.mark.parametrize(
    "names, used, model, card",
    [
        ("3080Ti+3060", (0.9, 0.1), "flux.3-klein", "3060"),
        ("3080Ti+3060", (0.9, 0.1), "qwen-image-2.1", "3060"),
        ("3080Ti+3060", (0.9, 0.1), "z-image", "3060"),
        ("3090+4090", (0.1, 1.5), "qwen-image-edit", "3090"),
        ("5060Ti+3090", (0.9, 0.1), "qwen-image-edit", "5060Ti"),
        ("3090+4090", (0.1, 1.5), "minimax-h3", "3090"),
        ("3080Ti+3060", (0.9, 0.1), "wan2.1-t2v-1.3b", "3080Ti"),
        ("3060+4070", (0.1, 0.9), "wan2.1-t2v-1.3b", "4070"),
        ("3090+4090", (0.1, 1.5), "krea-2", "4090"),
        ("3090+4090", (0.1, 1.5), "wan2.2-ti2v-5b", "4090"),
        ("5060+3090", (0.9, 0.1), "qwen-image-edit", "3090"),
        ("5060+3090", (0.9, 0.1), "sdxl", "3090"),
    ],
)
def test_a_model_cut_across_both_cards_keeps_the_slower_card_first(pc, names, used, model, card):
    assert pc(names, used, model) == card


def test_16_bit_weights_are_sized_as_such(pc):
    used = (0.1, 1.5)
    assert pc("3090+4090", used, "krea-2", transformer_quant = "none") == "3090"
    assert pc("3090+4090", used, "krea-2", gguf_filename = "krea-2-BF16.gguf") == "3090"
    assert pc("3090+4090", used, "krea-2", gguf_filename = "krea-2-Q4_K_M.gguf") == "4090"
    assert pc("3090+4090", used, "krea-2", model_path = "/models/krea-2.safetensors") == "3090"


def test_the_plan_and_the_load_size_the_same_klein(pc):
    pair, used = "4070TiS+5080", (0.1, 1.5)
    hub = "black-forest-labs/FLUX.2-klein-9B"
    folder = "/hf/models--black-forest-labs--FLUX.2-klein-9B/snapshots/0a1b"
    for path in (hub, folder, "unsloth/FLUX.2-klein-9B"):
        assert pc(pair, used, "flux.2-klein", model_path = path) == "4070TiS"
    gguf = {
        "model_path": "unsloth/FLUX.2-klein-9B-GGUF",
        "gguf_filename": "flux-2-klein-9b-Q8_0.gguf",
    }
    assert pc(pair, used, "flux.2-klein", **gguf) == "4070TiS"
    assert pc(pair, used, "flux.2-klein") == "5080"


def _gguf(repo, name):
    return {"model_path": f"unsloth/{repo}-GGUF", "gguf_filename": name}


Q21_Q4 = _gguf("Qwen-Image-2.1", "qwen-image-2.1-Q4_K_M.gguf")
KLEIN_Q4 = _gguf("flux-3-image-klein", "flux-3-image-klein-UD-Q4_K_XL.gguf")
ZIMAGE_Q4 = _gguf("Z-Image-Turbo", "z-image-turbo-Q4_K_M.gguf")
LTX_Q4 = _gguf("LTX-2.5", "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf")
MID, SMALL, BIG = ("5060Ti+5080", (0.1, 0.9)), ("3060+5070", (0.1, 0.9)), ("3090+4090", (0.1, 1.5))


@pytest.mark.parametrize(
    "pair, model, pick, card",
    [
        (MID, "qwen-image-2.1", Q21_Q4, "5080"),
        (MID, "qwen-image-2.1", _gguf("Qwen-Image-2.1", "qwen-image-2.1-Q8_0.gguf"), "5060Ti"),
        (MID, "qwen-image-2.1", _gguf("Qwen-Image-2.1", "qwen-image-2.1-BF16.gguf"), "5060Ti"),
        (MID, "qwen-image-2.1", _gguf("Qwen-Image-2.1", "qwen-image-2.1-mine.gguf"), "5060Ti"),
        (MID, "qwen-image-2.1", {}, "5060Ti"),
        # Cut over both cards: the planner has no measured working memory for its reference pictures.
        (MID, "flux.2-klein", _gguf("FLUX.2-klein-9B", "flux-2-klein-9b-Q4_K_M.gguf"), "5060Ti"),
        (SMALL, "flux.3-klein", KLEIN_Q4, "5070"),
        (SMALL, "flux.3-klein", {}, "3060"),
        # A name cannot tell how many layers stay dense: too close to call before the download.
        (SMALL, "z-image", ZIMAGE_Q4, "3060"),
        (SMALL, "z-image", _gguf("Z-Image-Turbo", "z-image-turbo-Q4_0.gguf"), "3060"),
        (BIG, "ltx-2", _gguf("LTX-2.3", "distilled/ltx-2.3-22b-distilled-UD-Q2_K.gguf"), "3090"),
        # With the RTX 5070 first the planner would stream it, on the RTX 3060 it stays resident.
        (SMALL, "qwen-image-2.1", Q21_Q4, "3060"),
        # Too large for both cards together: it streams on either.
        (MID, "ltx-2.5", LTX_Q4, "5080"),
        (SMALL, "ltx-2.5", LTX_Q4, "5070"),
        (SMALL, "ltx-2.5", {}, "3060"),
        # Cut over both cards, which the RTX 3090 has to lead.
        (BIG, "ltx-2.5", LTX_Q4, "3090"),
        (BIG, "qwen-image", _gguf("Qwen-Image-2512", "qwen-image-2512-Q4_K_M.gguf"), "3090"),
        (BIG, "flux.2-dev", _gguf("FLUX.2-dev", "flux2-dev-Q4_K_M.gguf"), "3090"),
    ],
)
def test_a_gguf_is_sized_by_its_bits_before_the_download(pc, pair, model, pick, card):
    assert pc(*pair, model, **pick) == card


def test_a_lora_keeps_a_tight_gguf_on_the_card_with_more_room(pc):
    lora = {"loras": [types.SimpleNamespace(id = "x", weight = 1.0)]}
    assert pc(*SMALL, "flux.3-klein", **KLEIN_Q4, **lora) == "3060"
    assert pc(*SMALL, "ltx-2.5", **LTX_Q4, **lora) == "5070"  # streams either way


def test_a_third_card_can_make_room_for_a_cut(pc):
    assert pc("3060+5070", (0.1, 0.9), "ltx-2.5", **LTX_Q4) == "5070"
    assert pc("3060+5070+3060", (0.1, 0.9, 0.1), "ltx-2.5", **LTX_Q4) == "3060"


def _weigh(monkeypatch, file, size):
    """``file`` reads as ``size`` bytes: a real one that large fills a Windows disk, which has no sparse truncate."""
    from core.inference import diffusion_memory

    file.touch()
    monkeypatch.setattr(
        diffusion_memory,
        "file_size_mib",
        lambda path: int(size) >> 20 if str(path) == str(file) else None,
    )


@pytest.mark.parametrize("where", ["folder", "file", "hub"])
def test_a_gguf_on_disk_is_sized_by_its_file(pc, monkeypatch, tmp_path, where):
    from core.inference import gpu_residency

    file = tmp_path / Q21_Q4["gguf_filename"]
    pick = {
        "folder": {"model_path": str(tmp_path), "gguf_filename": file.name},
        "file": {"model_path": str(file)},
        "hub": Q21_Q4,
    }[where]
    if where == "hub":
        monkeypatch.setattr(gpu_residency, "_cached_pick", lambda *_a: str(file))
    for size, card in ((4.2e9, "5080"), (7.64e9, "5060Ti")):
        _weigh(monkeypatch, file, size)
        assert pc(*MID, "qwen-image-2.1", **pick) == card


@pytest.mark.parametrize("name, size, card", [("Q4_K_M", 3.85e9, "5070"), ("Q4_0", 4.59e9, "3060")])
def test_a_z_image_gguf_moves_once_its_file_is_known(pc, monkeypatch, tmp_path, name, size, card):
    file = tmp_path / f"z-image-turbo-{name}.gguf"
    _weigh(monkeypatch, file, size)
    assert pc(*SMALL, "z-image", model_path = str(tmp_path), gguf_filename = file.name) == card


# Real file sizes in GB beside their names.
@pytest.mark.parametrize(
    "fam, repo, name, size",
    [
        ("z-image", "Z-Image-Turbo", "z-image-turbo-Q3_K_S.gguf", 3.95),
        ("z-image", "Z-Image-Turbo", "z-image-turbo-Q4_1.gguf", 4.85),
        ("z-image", "Z-Image-Turbo", "z-image-turbo-BF16.gguf", 12.31),
        ("flux.3-klein", "flux-3-image-klein", "flux-3-image-klein-UD-Q2_K_XL.gguf", 2.62),
        ("flux.3-klein", "flux-3-image-klein", "flux-3-image-klein-UD-Q4_K_XL.gguf", 3.93),
        ("qwen-image-2.1", "Qwen-Image-2.1", "qwen-image-2.1-Q3_K_S.gguf", 2.72),
        ("qwen-image-2.1", "Qwen-Image-2.1", "qwen-image-2.1-Q5_K_S.gguf", 4.5),
        ("qwen-image-2.1", "Qwen-Image-2.1", "qwen-image-2.1-Q6_K_XL.gguf", 6.72),
        ("ltx-2", "LTX-2.3", "ltx-2.3-22b-dev-UD-Q2_K.gguf", 9.5),
        ("flux.2-dev", "FLUX.2-dev", "flux2-dev-BF16.gguf", 64.45),
    ],
)
def test_the_guess_from_a_name_brackets_the_real_file(monkeypatch, fam, repo, name, size):
    from core.inference import diffusion_device, diffusion_memory, gpu_residency
    from core.inference.diffusion_families import _FAMILIES
    from core.inference.video_families import _FAMILIES as _VIDEO

    family = next(f for f in (*_FAMILIES, *_VIDEO) if f.name == fam)
    request = types.SimpleNamespace(**_gguf(repo, name))
    monkeypatch.setattr(gpu_residency, "_cached_pick", lambda *_a: None)
    guess = diffusion_device.card_rule(request, family)
    monkeypatch.setattr(gpu_residency, "_cached_pick", lambda *_a: name)
    monkeypatch.setattr(diffusion_memory, "file_size_mib", lambda _p: int(size * 1e9) >> 20)
    real = diffusion_device.card_rule(request, family)
    assert guess["need_mib"] >= real["need_mib"]
    assert guess["split_mib"] <= real["split_mib"]


def test_both_experts_of_a_wan_a14b_gguf_count(pc, monkeypatch, tmp_path):
    file = tmp_path / "Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf"
    pick = {"model_path": str(tmp_path), "gguf_filename": file.name}
    for size, card in ((4.0e9, "3060"), (9.65e9, "5070")):
        _weigh(monkeypatch, file, size)
        assert pc(*SMALL, "wan2.2-t2v-a14b", **pick) == card


@pytest.mark.parametrize("model, pick", [("ltx-2.5", LTX_Q4), ("minimax-h3-image", {})])
def test_a_streamed_model_does_not_move_to_a_slower_slot(pc, model, pick):
    assert pc(*MID, model, **pick) == "5080"
    pc.host.widths["5080"] = 4
    assert pc(*MID, model, **pick) == "5060Ti"
    assert pc(*MID, "qwen-image-2.1", **Q21_Q4) == "5080"  # resident


@pytest.mark.parametrize("on, card", [("1", "5080"), ("0", "5060Ti")])
def test_nvfp4_is_sized_as_4_bit(pc, monkeypatch, on, card):
    monkeypatch.setenv("UNSLOTH_NVFP4_DIFFUSION", on)
    used, model = (0.1, 1.2), "hunyuanvideo-1.5-720p"
    assert pc("5060Ti+5080", used, model, transformer_quant = "nvfp4") == card
    assert pc("5060Ti+5080", used, model) == "5060Ti"


H3_GGUF = _gguf("MiniMax-H3", "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf")


@pytest.mark.parametrize(
    "names, used, model, pick, ram_gib, card",
    [
        ("5060Ti+5080", (0.1, 1.2), "minimax-h3-image", {}, 28, "5080"),
        ("3060+3080Ti", (0.1, 0.9), "minimax-h3-image", {}, 28, "3080Ti"),
        ("5060Ti+5080", (0.1, 1.2), "minimax-h3", H3_GGUF, 28, "5080"),
        # An older second card is not used, so RAM must hold the text encoder.
        ("3090+4090", (0.1, 1.5), "minimax-h3-image", {}, 52, "4090"),
        ("3090+4090", (0.1, 1.5), "minimax-h3-image", {}, 28, "3090"),
        ("3090+4090", (0.1, 1.5), "minimax-h3-image", {"transformer_quant": "none"}, 52, "3090"),
        ("3090+4090", (0.1, 1.5), "minimax-h3", H3_GGUF, 52, "4090"),
        ("3090+4090", (0.1, 1.5), "minimax-h3", H3_GGUF, 28, "3090"),
        # The full video model is cut over both cards.
        ("5060Ti+5080", (0.1, 1.2), "minimax-h3", {}, 52, "5060Ti"),
        # Unchanged: equal cards, a busy card, too little room, 8 GB beside 24 GB.
        ("3090+3090", (0.1, 1.5), "minimax-h3-image", {}, 52, "3090"),
        ("3090+4090", (0.1, 8.0), "minimax-h3-image", {}, 52, "3090"),
        ("3090+5080", (0.1, 0.1), "minimax-h3-image", {}, 52, "3090"),
        ("4060+3090", (0.9, 0.1), "minimax-h3-image", {}, 28, "3090"),
    ],
)
def test_a_loader_that_never_cuts_streams_on_the_faster_card(
    pc, monkeypatch, names, used, model, pick, ram_gib, card
):
    from core.inference import diffusion_memory

    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: ram_gib * 1024)
    monkeypatch.setattr(
        diffusion_memory, "_allocatable_host_memory_mib", lambda keep_mib = 0: ram_gib * 1024
    )
    assert pc(names, used, model, **pick) == card


def test_the_first_download_check_of_a_switch_plans_for_that_card(pc, monkeypatch):
    from core.inference import media_locality
    from core.inference.media_model_index import MediaModelPick

    cards = []
    planner = types.SimpleNamespace(download_plan = lambda *_a, **kw: cards.append(kw["gpu_ordinal"]))
    monkeypatch.setattr(media_locality, "planners_for", lambda *_a: [planner])
    pc("3090+4090", (0.1, 1.5))
    repo = FAMILIES["krea-2"].base_repo
    assert media_locality.missing_download_bytes("diffusion", MediaModelPick(repo, repo)) == 0
    assert cards == [1]


def test_the_model_list_checks_each_pick_on_the_card_it_would_load_on(pc):
    from core.inference.media_locality import catalog_gpu_ranker
    from core.inference.media_model_index import MediaModelPick

    pc("3090+4090", (0.1, 1.5))
    card = catalog_gpu_ranker()
    repos = [FAMILIES[name].base_repo for name in ("krea-2", "qwen-image-edit")]
    assert [card("diffusion", MediaModelPick(r, r)) for r in repos] == [1, 0]
    pc("3090+3090", (0.1, 0.9))
    assert catalog_gpu_ranker()("diffusion", MediaModelPick(repos[0], repos[0])) is None


def test_a_hanging_speed_reading_is_not_repeated_for_every_load(monkeypatch):
    import subprocess

    waits = []

    def hang(argv, **kw):
        waits.append(kw["timeout"])
        raise subprocess.TimeoutExpired(argv, kw["timeout"])

    monkeypatch.setattr(nvidia.subprocess, "run", hang)
    monkeypatch.setattr(nvidia, "_CUDA_CARD_SPEED_CACHE", {})
    monkeypatch.setattr(nvidia, "_cuda_card_speed_retry_at", 0.0)
    assert nvidia.get_cuda_card_speeds(timeout = 5) == {}
    assert nvidia.get_cuda_card_speeds(timeout = 5) == {}
    assert waits == [5]


def test_cards_ticked_by_hand_are_ranked_as_before(pc):
    assert pc("3090+4090", (0.1, 1.5), gpu_ids = [0, 1]) == "3090"
    assert pc("3090+4090", (0.1, 1.5), gpu_ids = [1]) == "4090"


@pytest.mark.parametrize("quant", ["fp8", "nvfp4", "mxfp8"])
def test_a_precision_the_older_card_refuses_stays_on_the_newer_one(pc, quant):
    assert pc("5060Ti+3090", (0.9, 0.1), transformer_quant = quant) == "5060Ti"
    assert pc("5060Ti+3090", (0.9, 0.1), transformer_quant = "auto") == "3090"
    assert pc("3090+4090", (0.1, 1.5), transformer_quant = quant) == "4090"
    assert pc("5060Ti+3090", (0.9, 0.1), gguf_filename = f"x-{quant}.safetensors") == "5060Ti"
    assert pc("5060Ti+3090", (0.9, 0.1), model_path = f"unsloth/x-{quant.upper()}") == "5060Ti"


def test_identical_cards_are_not_probed_for_speed(pc):
    assert pc("3090+3090", (0.1, 0.9)) == "3090"
    assert pc.host.probes == 0


def test_unknown_speeds_and_the_switch_keep_the_older_rule(pc, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_RANK_FASTER", "0")
    assert pc("5060+3090", (0.9, 0.1)) == "5060"
    monkeypatch.delenv("UNSLOTH_DIFFUSION_RANK_FASTER")
    monkeypatch.setattr(nvidia, "get_cuda_card_speeds", lambda **_kw: {})
    assert pc("5060+3090", (0.9, 0.1)) == "5060"


def test_begin_load_takes_the_card_the_route_ranked(pc):
    pc("5060+3090", (0.9, 0.1))
    assert dd.auto_cuda_ordinal_for_load() == 1


@pytest.mark.parametrize(
    "owner, repo", [("diffusion", "flux.3-klein"), ("video", "wan2.2-ti2v-5b")]
)
def test_an_api_model_switch_takes_the_card_the_page_takes(pc, owner, repo):
    from core.inference.media_locality import plan_gpu_ordinal
    from core.inference.media_model_index import MediaModelPick

    pc("3090+4090", (0.1, 1.5))
    repo = FAMILIES[repo].base_repo
    assert plan_gpu_ordinal(owner, MediaModelPick(model_id = repo, model_path = repo)) == 1


@pytest.mark.parametrize("quant, card", [("auto", "3090"), ("fp8", "5060Ti")])
def test_the_images_page_loads_on_that_card(pc, monkeypatch, quant, card):
    import threading

    import core.inference.diffusion_engine_router as router
    from core.inference import gpu_arbiter as arb
    from core.inference import hub_replay
    from models.inference import DiffusionLoadRequest
    from routes import inference as routes

    backend, loads, started = D.DiffusionBackend(), [], threading.Event()
    patch = monkeypatch.setattr

    def run_load(_self, **kw):
        loads.append(kw["gpu_ordinal"])
        started.set()

    patch(D, "get_diffusion_backend", lambda: backend)
    patch(arb, "_owner", None)
    patch(arb, "_residents", {})
    patch(router, "predict_engine", lambda *_a, **_k: "diffusers")
    patch(router, "active_engine_name", lambda: "diffusers")
    patch(router, "engine_for", lambda _name: backend)
    patch(router, "select_and_activate_engine", lambda *_a, **_k: backend)
    patch(router, "begin_load_on", lambda _engine, start: start())
    patch(router, "annotate_status", lambda status: status)
    patch(D.DiffusionBackend, "preflight_base_access", lambda *_a, **_k: None)
    patch(D.DiffusionBackend, "assert_precision_available", lambda *_a, **_k: None)
    patch(D.DiffusionBackend, "_run_load", run_load)
    patch(hub_replay, "enabled", lambda: False)
    patch(routes, "_guard_diffusion_load_against_training", lambda: None)
    patch(routes, "_require_resolved_image_base_access", lambda *_a, **_k: None)
    patch("core.inference.diffusion_hub_evidence.prefetch_for_pick", lambda *_a, **_k: None)
    patch("core.inference.diffusion_compat.assert_pick_is_not_speech", lambda *_a, **_k: None)

    pc("5060Ti+3090", (0.9, 0.1))
    request = DiffusionLoadRequest(
        model_path = "Tongyi-MAI/Z-Image-Turbo", model_kind = "pipeline", transformer_quant = quant
    )
    asyncio.run(routes.load_diffusion_model_gated(request, "u"))
    assert started.wait(10)
    assert [pc.host.names[o] for o in loads] == [card]
