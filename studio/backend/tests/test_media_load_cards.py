# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import asyncio
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_device as dd  # noqa: E402
from core.inference import media_locality  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402
from core.inference.gpu_arbiter import DIFFUSION, VIDEO  # noqa: E402
from core.inference.video_families import detect_video_family  # noqa: E402
from .test_media_auto_gpu_faster_card import pc  # noqa: E402, F401
from utils.hardware import hardware as hw  # noqa: E402

IMAGE_ROWS = [
    "unsloth/Z-Image-Turbo",
    "unsloth/Z-Image-Turbo-GGUF",
    "black-forest-labs/flux-3-image-klein",
    "unsloth/Qwen-Image-2.1",
    "unsloth/Qwen-Image-2512",
    "unsloth/Qwen-Image-Edit-2511",
    "unsloth/Krea-2-Turbo",
    "unsloth/FLUX.1-dev-GGUF",
    "ideogram-ai/ideogram-4-fp8",
    "unsloth/sdxl-turbo",
]
VIDEO_ROWS = [
    "MiniMaxAI/MiniMax-H3",
    "unsloth/LTX-2.5-GGUF",
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
]


def _list(
    host,
    names,
    used,
    owner = DIFFUSION,
    rows = IMAGE_ROWS,
    **settings,
):
    host.names, host.used = names.split("+"), list(used)
    answer = media_locality.load_cards(owner, rows, settings)
    return answer, {row: answer["cards"].get(row, answer["card"]) for row in rows}


@pytest.mark.parametrize(
    "names, used",
    [
        ("4060+3090", (0.9, 0.1)),
        ("5080+4090", (0.9, 0.1)),
        ("5060Ti+3090", (0.9, 0.1)),
        ("3090+5080", (0.9, 0.1)),
        ("3090+4060", (0.9, 0.1)),
        ("3060+3090", (0.9, 15.0)),
        ("3080Ti+3060", (0.9, 0.1)),
        ("3090+3090", (0.9, 0.1)),
        ("4060+3090+5080", (0.9, 0.1, 0.1)),
    ],
)
@pytest.mark.parametrize("settings", [{}, {"transformer_quant": "none"}, {"speed_mode": "off"}])
def test_the_list_names_the_card_the_load_route_takes(pc, names, used, settings):  # noqa: F811
    for owner, rows, detect in (
        (DIFFUSION, IMAGE_ROWS, detect_family),
        (VIDEO, VIDEO_ROWS, detect_video_family),
    ):
        _, listed = _list(pc.host, names, used, owner, rows, **settings)
        for row, card in listed.items():
            file = f"{row.split('/')[1]}-Q4_K_M.gguf" if row.endswith("-GGUF") else None
            request = types.SimpleNamespace(model_path = row, gguf_filename = file, **settings)
            from routes import inference as routes

            load = asyncio.run(routes._selected_gpu_ordinal(None, request = request, fam = detect(row)))
            dd._PLANNED_ORDINAL.set(dd._UNPLANNED)
            # Two equal cards give one verdict, so the list does not rank them.
            assert pc.host.names[card] == pc.host.names[load or 0], row


def test_a_small_card_in_the_first_slot_is_not_the_card_of_the_list(pc):  # noqa: F811
    answer, listed = _list(pc.host, "4060+3090", (0.9, 0.1))
    assert answer["card"] == 1
    # Stored FP8 stays on the newer card.
    assert {row for row, card in listed.items() if card == 0} == {"ideogram-ai/ideogram-4-fp8"}


def test_asking_for_the_list_logs_no_load(pc, monkeypatch):  # noqa: F811
    import loggers

    lines = []
    monkeypatch.setattr(
        loggers, "get_logger", lambda *_a: types.SimpleNamespace(info = lambda *a: lines.append(a))
    )
    assert _list(pc.host, "3090+4090", (0.1, 0.9))[0]["card"] == 0
    assert set(_list(pc.host, "3090+4090", (0.1, 0.9))[1].values()) == {0, 1}
    assert lines == []


GGUF_ROWS = {
    DIFFUSION: [
        "flux-3-image-klein",
        "Z-Image-Turbo",
        "Qwen-Image-2.1",
        "Qwen-Image-2512",
        "FLUX.2-dev",
    ],
    VIDEO: ["LTX-2.5", "MiniMax-H3"],
}


@pytest.mark.parametrize(
    "names, used, faster",
    [
        (
            "5060Ti+5080",
            (0.1, 0.9),
            {"flux-3-image-klein", "Z-Image-Turbo", "Qwen-Image-2.1", "LTX-2.5"},
        ),
        ("3060+5070", (0.1, 0.9), {"flux-3-image-klein", "LTX-2.5", "FLUX.2-dev"}),
        ("3090+4090", (0.1, 1.5), {"flux-3-image-klein", "Z-Image-Turbo", "Qwen-Image-2.1"}),
    ],
)
def test_a_gguf_row_is_sized_as_its_load(pc, monkeypatch, names, used, faster):  # noqa: F811
    from core.inference import diffusion_memory
    from routes import inference as routes
    import loggers

    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 28 * 1024)
    lines = []
    moved = set()
    for owner, models in GGUF_ROWS.items():
        rows = [f"unsloth/{model}-GGUF" for model in models]
        with monkeypatch.context() as quiet:
            quiet.setattr(
                loggers,
                "get_logger",
                lambda *_a: types.SimpleNamespace(info = lambda *a: lines.append(a)),
            )
            _, listed = _list(pc.host, names, used, owner, rows)
        detect = detect_family if owner == DIFFUSION else detect_video_family
        for model, row in zip(models, rows):
            file = "minimax_h3_fl2va_pruned" if model == "MiniMax-H3" else model.lower()
            request = types.SimpleNamespace(model_path = row, gguf_filename = f"{file}-Q4_K_M.gguf")
            load = asyncio.run(routes._selected_gpu_ordinal(None, request = request, fam = detect(row)))
            dd._PLANNED_ORDINAL.set(dd._UNPLANNED)
            assert listed[row] == (load or 0), row
            if listed[row] == 1:
                moved.add(model)
    assert lines == []
    assert moved - {"MiniMax-H3"} == faster


def test_two_rows_can_take_different_cards(pc):  # noqa: F811
    _, listed = _list(pc.host, "5080+4090", (0.9, 0.1))
    assert listed["unsloth/Krea-2-Turbo"] == 1
    assert listed["unsloth/Qwen-Image-Edit-2511"] == 0
    _, dense = _list(pc.host, "5080+4090", (0.9, 0.1), transformer_quant = "none")
    assert dense["unsloth/Krea-2-Turbo"] == 0


def test_cards_are_named_as_the_gpu_list_numbers_them(pc, monkeypatch):  # noqa: F811
    monkeypatch.setattr(hw, "get_parent_visible_gpu_ids", lambda: [1, 0])
    assert _list(pc.host, "4060+3090", (0.9, 0.1))[0]["card"] == 1


def test_an_unreadable_card_order_gives_no_answer(pc, monkeypatch):  # noqa: F811
    monkeypatch.setattr(hw, "_cuda_order_matches_smi", lambda: False)
    assert _list(pc.host, "4060+3090", (0.9, 0.1))[0] == {"card": None, "cards": {}}


def test_paths_are_not_looked_up(pc, monkeypatch):  # noqa: F811
    asked = []
    monkeypatch.setattr(
        media_locality, "_pick_card_rule", lambda _owner, pick, _settings: asked.append(pick) or {}
    )
    _list(
        pc.host, "4060+3090", (0.9, 0.1), rows = ["/etc/passwd", "../../a", "../a", "C:\\x\\y", "a/b"]
    )
    assert [pick.model_path for pick in asked if pick] == ["a/b"]


def test_the_route_passes_the_page_settings(monkeypatch):
    from routes import inference as routes
    from utils import torch_warmup

    monkeypatch.setattr(torch_warmup, "gate_torch_stack_import", lambda *_a: True)
    monkeypatch.setattr(media_locality, "load_cards", lambda *args: args)
    request = routes.MediaLoadCardsRequest(kind = "video", models = ["a/b"], speed_mode = "off")
    owner, models, settings = asyncio.run(routes.media_load_cards(request, "me"))
    assert (owner, models, settings["speed_mode"]) == (VIDEO, ["a/b"], "off")


@pytest.mark.parametrize("old, expected", [(True, {"0", "1"}), (False, set())])
def test_system_info_names_the_cards_only_where_they_differ(monkeypatch, old, expected):
    from core.inference import diffusion_transformer_quant, media_row_speed

    source = (Path(__file__).resolve().parents[1] / "main.py").read_text(encoding = "utf-8")
    node = next(
        n
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.FunctionDef) and n.name == "_probe_media_cards"
    )
    namespace: dict = {}
    exec(ast.get_source_segment(source, node), namespace)  # noqa: S102
    device = types.ModuleType("core.inference.diffusion_device")
    device.resolve_diffusion_device_target = lambda ordinal = None: ordinal
    device.physical_gpu_id_for_ordinal = lambda ordinal: ordinal
    monkeypatch.setitem(sys.modules, "core.inference.diffusion_device", device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    new = lambda ordinal: ordinal == 1 or not old  # noqa: E731
    monkeypatch.setattr(diffusion_transformer_quant, "dense_quant_host_capable", new)
    monkeypatch.setattr(
        diffusion_transformer_quant, "auto_scheme_candidates_cached", lambda _target: ["int8"]
    )
    monkeypatch.setattr(
        media_row_speed, "slow_media_rows", lambda target: {"a/b": False} if new(target) else {}
    )
    cards = namespace["_probe_media_cards"]()
    assert set(cards) == expected
    if old:
        assert cards["0"]["dense_quant_schemes"] == []
        assert cards["1"]["slow_media_rows"] == {"a/b": False}
