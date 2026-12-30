# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_auto_fit_target_trim import GIB, B, _fit_target, _launch, windows_cuda  # noqa: E402, F401

from core.inference import llama_cpp as lc  # noqa: E402

TOTAL, CUDA_FREE = 12282, 11246
ALONE = 11705


@pytest.fixture
def small_card(monkeypatch, windows_cuda):  # noqa: F811
    monkeypatch.setattr(windows_cuda, "get_cuda_free_mib", lambda: [CUDA_FREE])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv(lc._CUDA_FIT_COUNTS_OTHERS_ENV, raising = False)
    return windows_cuda


def _left(cmd, free):
    return float(_fit_target(cmd) or 1024) - max(0, CUDA_FREE - free)


@pytest.mark.parametrize("held", [2048, 4096, 6144])
def test_fit_counts_another_process_on_a_small_card(tmp_path, small_card, held):
    free = ALONE - held
    _b, cmd = _launch(tmp_path, [(0, free, TOTAL)], 25 * GIB)
    assert _left(cmd, free) == 1024


def test_a_model_alone_on_a_small_card_keeps_its_launch(tmp_path, monkeypatch, small_card):
    _b, now = _launch(tmp_path, [(0, ALONE, TOTAL)], 25 * GIB)
    monkeypatch.setenv(lc._CUDA_FIT_COUNTS_OTHERS_ENV, "0")
    _b, old = _launch(tmp_path, [(0, ALONE, TOTAL)], 25 * GIB)
    assert _fit_target(now) is None and _fit_target(old) is None


def test_the_switch_restores_the_old_margin(tmp_path, monkeypatch, small_card):
    monkeypatch.setenv(lc._CUDA_FIT_COUNTS_OTHERS_ENV, "0")
    monkeypatch.setattr(small_card, "get_cuda_free_mib", lambda: pytest.fail("unexpected probe"))
    _b, cmd = _launch(tmp_path, [(0, 5561, TOTAL)], 25 * GIB)
    assert _fit_target(cmd) is None


@pytest.mark.parametrize("gap, raised", [(512, False), (513, True)])
def test_a_small_card_changes_only_past_half_the_margin(tmp_path, small_card, gap, raised):
    _b, cmd = _launch(tmp_path, [(0, CUDA_FREE - gap, TOTAL)], 25 * GIB)
    assert _fit_target(cmd) == (str(1024 + gap) if raised else None)


CACHE = ["llama-server", "--fit", "on", "--fit-target", "6024", "--moe-cache-mib", "auto"]
OWN = lc._CUDA_FIT_OWN_CONTEXT_MIB


def test_an_expert_cache_leaves_room_for_its_own_cuda_context():
    assert _fit_target(lc._cuda_own_context_argv(CACHE, OWN)) == str(6024 + OWN)
    twice = [*CACHE[:3], "--fit-target", "1", *CACHE[3:]]
    assert lc._cuda_own_context_argv(twice, OWN) == lc._cuda_own_context_argv(CACHE, OWN)


@pytest.mark.parametrize(
    "cmd, own",
    [(CACHE, 0), (CACHE[:-2], OWN), ([*CACHE[:-1], "0"], OWN), ([*CACHE[:3], *CACHE[5:]], OWN)],
)
def test_other_launches_stay_as_they_are(cmd, own):
    assert lc._cuda_own_context_argv(cmd, own) == cmd


@pytest.mark.parametrize(
    "sms, own",
    [
        (14, 200),
        (20, 216),  # RTX 4050 Laptop
        (24, 228),  # RTX 4060
        (36, 261),  # RTX 5060 Ti
        (48, 295),
        (70, 356),
        (125, 510),
        (128, OWN),
        (170, OWN),  # RTX 5090
        (192, OWN),
        (0, OWN),
        (None, OWN),
    ],
)
def test_the_own_context_grows_with_the_chip(monkeypatch, sms, own):
    assert lc._cuda_own_context_room_mib(9000, 0, sms) == own
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert lc._cuda_own_context_room_mib(9000, 0, sms) == lc._CUDA_FIT_OWN_CONTEXT_WSL_MIB


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_small_chip_beside_another_program_keeps_more_of_its_cache(tmp_path):
    import _launch_plan_harness as harness

    cards = {"v6": (6141 - 1036, 3800, 20, 216), "v8": (8152 - 1036, 5608, 24, 228)}
    profiles = {}
    for vram, (cuda, free, sms, _own) in cards.items():
        card = {"free_mib": free, "cuda_free_mib": cuda}
        profiles |= {
            vram: {**card, "cuda_sm_count": sms},
            f"{vram}big": {**card, "cuda_sm_count": 170},
        }
        profiles |= {f"{vram}none": card}
    cell = "cuda-win|qwen4_35b_a3b_q4kxl|{}|g4|r64|{}{}"
    kinds = ("", "big", "none")
    sizes = {"v6": "v06", "v8": "v08"}
    cells = [cell.format(sizes[v], v, k) for v in cards for k in kinds]
    [plans] = harness.plan_variants(tmp_path, [(cells, {"CUDA_VISIBLE_DEVICES": "0"})], profiles)
    for vram, (_cuda, _free, _sms, own) in cards.items():
        small, big, unknown = (plans[cell.format(sizes[vram], vram, k)] for k in kinds)
        assert big[2] == unknown[2] and small[0]["env_added"] == big[0]["env_added"]
        assert float(_fit_target(big[2])) - float(_fit_target(small[2])) == OWN - own
        assert [a for a in small[2] if a != _fit_target(small[2])] == [
            a for a in big[2] if a != _fit_target(big[2])
        ]


@pytest.mark.parametrize("wsl", [False, True])
@pytest.mark.parametrize("pending", [0, 768])
@pytest.mark.parametrize("free", [1, 1512, 2048, 2300, 2560, 9000])
def test_the_own_context_never_takes_the_floor_left_for_placement(
    monkeypatch, small_card, free, pending, wsl
):
    monkeypatch.setattr(lc, "_is_wsl", lambda: wsl)
    full = lc._CUDA_FIT_OWN_CONTEXT_WSL_MIB if wsl else OWN
    extra = lc._windows_cuda_fit_extra_mib(TOTAL, free, 0, [], pending)
    own = lc._cuda_own_context_room_mib(free, pending)
    assert CUDA_FREE - (1024 + pending + extra + own) >= lc._VRAM_FLOOR_RESERVE_MIB
    assert own == full or free < 1024 + pending + lc._VRAM_FLOOR_RESERVE_MIB + full


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_an_expert_cache_launch_and_its_text_only_retry_keep_the_floor(tmp_path):
    import _launch_plan_harness as harness

    cuda = 8152 - 1036
    profiles = {f"busy{free}": {"free_mib": free, "cuda_free_mib": cuda} for free in (5608, 1512)}
    cells = [f"cuda-win|qwen4_35b_a3b_q4kxl|v8|g4|r64|{p}" for p in profiles]
    run = (cells, {"CUDA_VISIBLE_DEVICES": "0"}, {"LAUNCH_PLAN_TEXTONLY_RETRY": "1"})
    [plans] = harness.plan_variants(tmp_path, [run], profiles)
    for argv in ("argv", "retry_argv"):
        launched = [plans[c][0][argv] for c in cells]
        assert all("--moe-cache-mib" in a for a in launched)
        assert [cuda - float(_fit_target(a)) for a in launched] == [5608 - 1024 - OWN, 512]


REFUSED = [
    "E common_fit_check_shortfall: the model does not fit at this context size: CUDA0 is 220 MiB "
    "short of its free memory target",
    "E common_fit_refuses_load: not loading the model: CUDA0 is 220 MiB short",
]


def _spawned(
    tmp_path,
    *,
    refuses_above,
    output = REFUSED,
    total = TOTAL,
):
    import _sidecar_fit_helpers as h

    backend, gguf = h.placement._backend(tmp_path, vulkan = False, memory = [(0, 3000, total)])
    backend.probe_server_capabilities = lambda _binary = None: dict(h.CAPS)
    backend._get_gguf_size_bytes = lambda _path: 25 * GIB

    def fits(cmd):
        return float(_fit_target(cmd) or 1024) <= refuses_above

    return h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: fits(cmd),
        crash = lambda i, cmd: None if fits(cmd) else 1,
        stdout = lambda i, cmd: () if fits(cmd) else output,
    )


def test_a_launch_the_margin_refuses_gets_the_old_margin(tmp_path, small_card):
    cmds = _spawned(tmp_path, refuses_above = 1024)
    assert cmds.loaded is True
    assert [_fit_target(c) for c in cmds] == [str(1024 + CUDA_FREE - 3000), "1024"]
    first, last = ([a for a in c if a != _fit_target(c)] for c in cmds)
    assert first == last


def test_a_launch_that_fits_is_not_repeated(tmp_path, small_card):
    assert len(_spawned(tmp_path, refuses_above = 1e9)) == 1


@pytest.mark.parametrize("case", ["other_crash", "switch_off"])
def test_only_a_refusal_withdraws_the_margin(tmp_path, monkeypatch, small_card, case):
    total, output = TOTAL, ["error: unknown model architecture"]
    if case == "switch_off":
        monkeypatch.setenv(lc._CUDA_FIT_COUNTS_OTHERS_ENV, "0")
        total, output = 16303, REFUSED
    cmds = _spawned(tmp_path, refuses_above = 0, output = output, total = total)
    assert {_fit_target(c) for c in cmds if _fit_target(c)} == {str(1024 + CUDA_FREE - 3000)}


@pytest.mark.parametrize("total, cuda_free", [(TOTAL, CUDA_FREE), (24456, 22994)])
def test_wsl_counts_another_process_on_every_card(
    tmp_path,
    monkeypatch,
    windows_cuda,  # noqa: F811
    total,
    cuda_free,
):
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: False))
    monkeypatch.setattr(windows_cuda, "get_cuda_free_mib", lambda: [cuda_free])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    free = cuda_free - 5000
    _b, linux = _launch(tmp_path, [(0, free, total)], 40 * GIB)
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    _b, wsl = _launch(tmp_path, [(0, free, total)], 40 * GIB)
    assert float(_fit_target(linux) or 1024) <= 1024
    assert _fit_target(wsl) == "6024"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_launch_measured_in_wsl(tmp_path):
    import _launch_plan_harness as harness

    card = {"free_mib": 13834, "cuda_free_mib": 30927}
    profiles = {"wsl": {**card, "wsl": True}, "linux": card}
    cells = [f"cuda-linux|qwen4_35b_a3b_q4kxl|v32|g4|r64|{p}" for p in profiles]
    [plans] = harness.plan_variants(tmp_path, [(cells, {"CUDA_VISIBLE_DEVICES": "0"})], profiles)
    wsl, linux = (plans[c][2] for c in cells)
    assert "--moe-cache-mib" in wsl
    assert _fit_target(wsl) == str(1024 + 30927 - 13834 + 704)
    assert float(_fit_target(linux) or 1024) <= 1024
