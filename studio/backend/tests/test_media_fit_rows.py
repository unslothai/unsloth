# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The model picker offers a model on the cards it was run on."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
_MAIN = (_BACKEND / "main.py").read_text(encoding = "utf-8")
_GIB = 2**30 / 1e9
_IMAGE = "minimaxai/minimax-h3-image"
_LTX = "lightricks/ltx-2.5-diffusers"
_TURBO = "qwen/qwen-image-2.1-turbo"


def _route(
    nvidia: bool = True,
    *names: str,
    pool: float | None = None,
) -> dict:
    node = next(
        n
        for n in ast.walk(ast.parse(_MAIN))
        if isinstance(n, ast.FunctionDef) and n.name == "_diffusers_offload_tiers"
    )
    namespace: dict = {"_nvidia_backend": lambda: nvidia}
    exec(ast.get_source_segment(_MAIN, node), namespace)  # noqa: S102 -- the real body
    devices = [{"name": n, "memory_total_gb": pool} for n in names]
    return namespace["_diffusers_offload_tiers"]({"devices": devices})


@pytest.fixture(autouse = True)
def _linux(monkeypatch):
    import utils.paths.path_utils as paths

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(paths, "_is_wsl", lambda: False)
    monkeypatch.delenv("UNSLOTH_H3_DIFFUSERS_WIDE_TIERS", raising = False)


def test_the_system_route_publishes_the_measured_rows():
    tiers = _route()
    assert [(t["gpu_gb"], t["system_ram_gb"]) for t in tiers[_IMAGE]] == [
        (11.5, 28.0),
        (15.5, 24.0),
    ]
    assert [(t["gpu_gb"], t["system_ram_gb"]) for t in tiers[_LTX]] == [(22.0, 50.0)]
    assert all(t["requires_dense_quant"] for t in tiers[_IMAGE] + tiers[_LTX])
    assert tiers[_LTX][0]["requires_quantised_streaming"] is True


@pytest.mark.parametrize("used_gib", [0.3, 1.0, 1.5])
def test_the_load_admits_every_card_the_image_rows_offer(used_gib):
    import core.inference.diffusion_minimax_h3_image as h3i
    for tier in _route()[_IMAGE]:
        cards = [
            c
            for c in (11.94, 12.0, 15.93, 16.0, 22.5, 24.0, 32.0, 40.0, 48.0, 80.0)
            if c >= tier["gpu_gb"]
        ]
        for card in cards:
            host = tier["system_ram_gb"] * _GIB
            plan = h3i.plan_placement(
                vram_gb = (card - used_gib) * _GIB,
                host_gb = host,
                dit_gb = h3i.dit_gb_for("int8"),
                te_gb = h3i.te_gb_for("int8"),
                inflight = h3i.stream_inflight(),
                te_mapped = True,
            )
            assert plan.te_mapped or plan.te_kept_on_host, card
            assert plan.host_need_gb <= host, card


def test_unmeasured_hosts_keep_the_catalog_rows(monkeypatch):
    import utils.paths.path_utils as paths

    assert _IMAGE not in _route(nvidia = False)
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "win32")
        assert _IMAGE not in _route() and _LTX not in _route()
    with monkeypatch.context() as m:
        m.setattr(paths, "_is_wsl", lambda: True)
        assert _IMAGE not in _route() and _LTX not in _route()
    monkeypatch.setenv("UNSLOTH_H3_DIFFUSERS_WIDE_TIERS", "0")
    assert _route() == {}


def test_radeon_cards_get_the_rows_of_their_own_chip(monkeypatch):
    import utils.hardware.amd as amd
    from utils.hardware import hardware

    monkeypatch.setattr(hardware, "IS_ROCM", True)
    for chips, expected in (
        (["gfx1200", "gfx1036"], {_IMAGE: (15.5, 27.0), _TURBO: (15.5, 27.0)}),
        (["gfx1201"], {_IMAGE: (31.0, 29.0), _LTX: (31.0, 110.0)}),
        (["gfx1036", "gfx1201", "gfx1201"], {_IMAGE: (31.0, 29.0), _LTX: (31.0, 110.0)}),
        (["gfx1100"], {}),
        (["gfx1100", "gfx1200"], {}),
        (["gfx1200", "gfx1201"], {}),
        (["gfx1200", ""], {}),
        ([], {}),
        (None, {}),
    ):
        monkeypatch.setattr(amd, "amd_kfd_gpu_gfx_targets", lambda chips = chips: chips)
        tiers = {k: v for k, v in _route(nvidia = False).items() if k in (_IMAGE, _TURBO, _LTX)}
        assert {k: (t["gpu_gb"], t["system_ram_gb"]) for k, (t,) in tiers.items()} == expected
        for (tier,) in tiers.values():
            assert tier["requires_dense_quant"] is False
            assert tier["requires_quantised_streaming"] is False


@pytest.mark.parametrize(
    "chips, ram_gib, wsl, offered",
    [
        (["gfx1200", "gfx1036"], 30.7, False, [27.0]),
        (["gfx1201"], 30.7, False, [27.0]),
        (["gfx1201"], 62.7, False, []),  # the usual row counts there
        (["gfx1200"], 125.0, False, []),
        (["gfx1200"], 23.4, False, []),
        (["gfx1200"], 30.7, True, []),
        (["gfx1100"], 30.7, False, []),
        (["gfx1151"], 30.7, False, []),
    ],
)
def test_h3_video_is_offered_on_16_gb_rx_9000_cards(monkeypatch, chips, ram_gib, wsl, offered):
    import utils.hardware.amd as amd
    import utils.paths.path_utils as paths
    from utils.hardware import hardware

    _pc(monkeypatch, "Linux", ram_gib)
    monkeypatch.setattr(hardware, "IS_ROCM", True)
    monkeypatch.setattr(paths, "_is_wsl", lambda: wsl)
    monkeypatch.setattr(amd, "amd_kfd_gpu_gfx_targets", lambda: chips)
    usual, *rows = _route(nvidia = False)["minimaxai/minimax-h3"]
    assert (usual["gpu_gb"], usual["system_ram_gb"]) == (14.0, 38.0)
    rows = [t for t in rows if not t.get("shared_memory")]
    assert [t["system_ram_gb"] for t in rows] == offered
    assert all(t["gpu_gb"] == 15.5 and not t["requires_quantised_streaming"] for t in rows)


@pytest.mark.parametrize("card_gib, offered", [(15.9, True), (31.9, False), (0.0, True)])
def test_h3_video_is_not_offered_on_a_32_gb_card_that_the_load_refuses(
    monkeypatch, card_gib, offered
):
    import core.inference.media_fit_rows as rows_module
    import utils.hardware.amd as amd
    import utils.paths.path_utils as paths
    from utils.hardware import hardware

    _pc(monkeypatch, "Linux", 30.7)
    monkeypatch.setattr(hardware, "IS_ROCM", True)
    monkeypatch.setattr(paths, "_is_wsl", lambda: False)
    monkeypatch.setattr(amd, "amd_kfd_gpu_gfx_targets", lambda: ["gfx1201"])
    rows = rows_module.measured_fit_tiers(card_gib = card_gib)
    assert ("minimaxai/minimax-h3" in rows) is offered


def _pc(monkeypatch, system: str, ram_gib: float) -> None:
    import platform

    import core.inference.video_minimax_h3 as h3

    monkeypatch.setattr(sys, "platform", {"Windows": "win32", "Linux": "linux"}[system])
    monkeypatch.setattr(platform, "system", lambda: system)
    for reading in ("h3_host_total_bytes", "h3_host_capacity_bytes"):
        monkeypatch.setattr(h3, reading, lambda *_a: int(ram_gib * 2**30))


def _shared(
    *names: str,
    repo: str = "minimaxai/minimax-h3",
    pool: float | None = None,
) -> list:
    rows = _route(False, *names, pool = pool).get(repo) or []
    return [(t["gpu_gb"], t["system_ram_gb"]) for t in rows if t.get("shared_memory")]


def test_a_ryzen_ai_max_gets_the_rows_it_was_run_on(monkeypatch):
    import utils.hardware.amd as amd
    import utils.paths.path_utils as paths
    from utils.hardware import hardware

    _pc(monkeypatch, "Linux", 124.9)
    monkeypatch.setattr(hardware, "IS_ROCM", True)
    chips: list = []
    monkeypatch.setattr(amd, "amd_kfd_gpu_gfx_targets", lambda: chips or None)
    for found, rows in (
        (["gfx1151"], [(72.0, 0.0)]),
        (["gfx1150"], []),
        (["gfx1151", "gfx1201"], []),  # a card beside it: the load goes there
        (["gfx1201"], []),
    ):
        chips[:] = found
        assert _shared() == _shared(repo = _IMAGE) == _shared(repo = _LTX) == rows
    chips.clear()
    with monkeypatch.context() as m:
        assert _shared("Radeon 8060S Graphics") == [(72.0, 0.0)]
        m.setattr(paths, "_is_wsl", lambda: True)
        assert _shared("Radeon 8060S Graphics") == []
    _pc(monkeypatch, "Windows", 127.15)  # no chip file there, only the names
    assert _shared("AMD Radeon(TM) 8060S Graphics") == [(72.0, 0.0)]
    assert _shared("AMD Radeon(TM) 8060S Graphics", "AMD Radeon RX 9070 XT") == []
    assert _shared("AMD Radeon(TM) 890M Graphics") == [] and _shared() == []
    monkeypatch.setenv("UNSLOTH_H3_DIFFUSERS_WIDE_TIERS", "0")
    assert _shared("AMD Radeon(TM) 8060S Graphics") == []
    monkeypatch.delenv("UNSLOTH_H3_DIFFUSERS_WIDE_TIERS")
    monkeypatch.setattr(hardware, "IS_ROCM", False)
    assert _shared("AMD Radeon(TM) 8060S Graphics") == []


@pytest.mark.parametrize(
    "system, ram_gib, offered",
    [
        ("Windows", 127.15, True),  # 0.5 GB set aside in the firmware
        ("Windows", 63.6, True),  # 64 GB set aside
        ("Windows", 31.8, False),  # 96 GB set aside: the GPU has 107.9 GiB
        ("Linux", 31.1, True),  # the same PC: that load keeps nothing in RAM
        ("Linux", 15.0, False),
    ],
)
def test_no_row_where_the_load_refuses_for_ram(monkeypatch, system, ram_gib, offered):
    import core.inference.video_minimax_h3 as h3
    from utils.hardware import hardware

    monkeypatch.setattr(hardware, "IS_ROCM", True)
    _pc(monkeypatch, system, ram_gib)
    name = "AMD Radeon(TM) 8060S Graphics"
    for repo in ("minimaxai/minimax-h3", _IMAGE, _LTX):
        assert bool(_shared(name, repo = repo)) == offered
    refusal = h3.h3_diffusers_preload_host_shortfall(whole_set_resident = system != "Windows")
    assert (refusal is None) == offered


@pytest.mark.parametrize(
    "system, pool, offered",
    [
        ("Windows", 76.8, True),
        ("Windows", 78.5, True),
        ("Windows", 80.0, False),  # Auto would load bf16
        ("Windows", 96.0, False),
        ("Linux", 108.0, True),
    ],
)
def test_ltx25_only_where_a_click_loads_int8(monkeypatch, system, pool, offered):
    from utils.hardware import hardware

    monkeypatch.setattr(hardware, "IS_ROCM", True)
    _pc(monkeypatch, system, 95.0)
    name = "AMD Radeon(TM) 8060S Graphics"
    assert bool(_shared(name, repo = _LTX, pool = pool)) == offered
    assert _shared(name, pool = pool) and _shared(name, repo = _IMAGE, pool = pool)


@pytest.mark.parametrize(
    "system, name, pool, offered",
    [
        ("Windows", "AMD Radeon(TM) 8060S Graphics", 107.9, True),
        ("Windows", "AMD Radeon(TM) 8060S Graphics", 87.0, False),  # not run there
        ("Windows", "AMD Radeon(TM) 890M Graphics", 107.9, False),
        ("Linux", "AMD Radeon(TM) 8060S Graphics", 20.0, True),
    ],
)
def test_ltx25_where_windows_keeps_32_gb_of_128(monkeypatch, system, name, pool, offered):
    from utils.hardware import hardware

    monkeypatch.setattr(hardware, "IS_ROCM", True)
    _pc(monkeypatch, system, 31.8)
    rows = _shared(name, repo = _LTX, pool = pool)
    assert bool(rows) == offered
    if system == "Windows":
        assert not _shared(name, pool = pool) and not _shared(name, repo = _IMAGE, pool = pool)
        assert not offered or rows == [(100.0, 0.0)]


def test_a_failing_row_reader_keeps_the_video_rows(monkeypatch):
    import core.inference.media_fit_rows as rows

    def broken(nvidia = False):
        raise OSError

    monkeypatch.setattr(rows, "measured_fit_tiers", broken)
    assert list(_route()) == ["minimaxai/minimax-h3"]


def test_the_polled_route_never_imports_torch():
    code = (
        "import sys; from core.inference.media_fit_rows import measured_fit_tiers as f;"
        "f(nvidia = True); assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd = _BACKEND, check = True, timeout = 120)
