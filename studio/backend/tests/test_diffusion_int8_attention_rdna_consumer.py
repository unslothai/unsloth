# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import time
import types

import pytest
import torch

from core.inference import diffusion_int8_attention as I
from core.inference import diffusion_int8_attention_dispatch as D

Q21 = "QwenImage21Transformer2DModel"


def _fake_rocm(monkeypatch, arch):
    from core.inference import rocm_bf16

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 0))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda *a, **k: types.SimpleNamespace(gcnArchName = arch)
    )
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda *a, **k: True)


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1100"])
def test_consumer_rdna_runs_the_gfx1201_head_dim_128_config(monkeypatch, arch):
    # the long-call tile is measured on gfx1201 only
    short = I.select_config(I.ROCM_KERNEL_CONFIGS["gfx1201"][128], 4301)
    _fake_rocm(monkeypatch, arch)
    assert I.device_config(0, 128) == short
    assert I.device_config(0, 64) is None
    _fake_rocm(monkeypatch, arch + ":sramecc-:xnack-")
    assert I.device_config(0, 128) == short


KLEIN = "Flux3Transformer2DModel"
ZIMAGE = "ZImageTransformer2DModel"
AUTO = {"gfx1200": frozenset({Q21, KLEIN, ZIMAGE}), "gfx1100": frozenset({Q21, KLEIN})}


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1100"])
def test_consumer_rdna_linux_auto_races_only_the_measured_models(arch):
    assert D.ROCM_AUTO_DITS[(arch, "linux")] == AUTO[arch]
    assert "Krea2Transformer2DModel" not in D.ROCM_AUTO_DITS[(arch, "linux")]
    assert (arch, "win32") not in D.ROCM_AUTO_DITS


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1100"])
def test_rocm_auto_dits_reads_consumer_rdna(monkeypatch, arch):
    monkeypatch.delenv(D.ROCM_CONSUMER_KLEIN_ENV, raising = False)
    monkeypatch.setattr(I, "_gfx_arch", lambda index: arch)
    monkeypatch.setattr(D.sys, "platform", "linux")
    assert D.rocm_auto_dits(0) == AUTO[arch]
    # Windows reads the Linux row: the race on the card decides there.
    monkeypatch.setattr(D.sys, "platform", "win32")
    assert D.rocm_auto_dits(0) == AUTO[arch]
    monkeypatch.setenv(D.ROCM_WINDOWS_CARDS_ENV, "0")
    assert D.rocm_auto_dits(0) == frozenset()


@pytest.mark.parametrize(
    "arch, extra",
    [
        ("gfx1101", frozenset()),
        ("gfx1030", frozenset()),
        ("gfx1151", frozenset({"MOSSImageTransformer", Q21})),
    ],
)
def test_other_radeons_keep_their_own_windows_row(monkeypatch, arch, extra):
    monkeypatch.setattr(I, "_gfx_arch", lambda index: arch)
    monkeypatch.setattr(D.sys, "platform", "win32")
    assert D.rocm_auto_dits(0) == extra


def test_a_windows_row_of_its_own_wins_over_the_linux_row(monkeypatch):
    monkeypatch.setattr(I, "_gfx_arch", lambda index: "gfx1201")
    monkeypatch.setattr(D.sys, "platform", "win32")
    monkeypatch.setitem(D.ROCM_AUTO_DITS, ("gfx1201", "win32"), frozenset({Q21}))
    assert D.rocm_auto_dits(0) == frozenset({Q21})


class _Strided:
    _unsloth_int8 = False
    _unsloth_int8_min_tokens = 0


def _klein():
    def attn():
        return types.SimpleNamespace(
            processor = _Strided(), heads = 24, to_out = [types.SimpleNamespace(in_features = 24 * 128)]
        )

    layers = [attn(), attn()]
    dit = type(
        KLEIN, (), {"modules": lambda self: list(layers), "named_modules": lambda self: []}
    )()
    return types.SimpleNamespace(transformer = dit, components = {"transformer": dit}), layers


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    "int8_ms, switch, taken",
    [(3.4, None, True), (6.5, None, False), (3.4, "0", False)],
    ids = ["int8 wins", "int8 loses", "switched off"],
)
def test_a_radeon_card_on_windows_races_klein_at_the_load(
    monkeypatch, arch, int8_ms, switch, taken
):
    """From the call a load makes to the flags its attention reads; only the kernel's own check is replaced."""
    from core.inference import diffusion_attention as A
    from core.inference import diffusion_flux3_attn

    _fake_rocm(monkeypatch, arch)
    monkeypatch.delenv(I.INT8_ATTENTION_ENV, raising = False)
    if switch is not None:
        monkeypatch.setenv(D.ROCM_WINDOWS_CARDS_ENV, switch)
    monkeypatch.setattr(D.sys, "platform", "win32")
    monkeypatch.setattr(A, "_apply_attention_backend", lambda *a, **k: None)
    monkeypatch.setattr(diffusion_flux3_attn, "ensure_strided_processors", lambda *a, **k: 2)
    monkeypatch.setattr(I, "int8_attention_op", lambda: None)
    monkeypatch.setattr(I, "_secondary_cards", lambda *a, **k: ())
    monkeypatch.setattr(I, "_adopt_verdict", lambda *a, **k: None)
    monkeypatch.setattr(I, "_persist_verdict", lambda *a, **k: None)
    monkeypatch.setattr(I, "_VERDICTS", {})
    monkeypatch.setattr(torch.cuda, "device", lambda index: contextlib.nullcontext())
    raced = []

    def check(device, dtype, heads, head_dim, incumbent, timed, impl):
        raced.append((heads, head_dim, timed, impl))
        ms = {4096: {"incumbent": 6.0, "int8": int8_ms}, 1024: {"incumbent": 0.4, "int8": 0.3}}
        wins = int8_ms < I.RACE_MARGIN * 6.0
        return {"ok": True, "impl": impl, "ms": ms, "min_tokens": 0 if wins else None}

    monkeypatch.setattr(I, "_check", check)
    monkeypatch.setattr(D, "_race_wins", lambda *a, **k: False)
    pipe, layers = _klein()
    target = types.SimpleNamespace(
        device = "cuda", torch_device = "cuda:0", dtype = torch.bfloat16, backend = "rocm"
    )
    engaged = A.apply_attention_backend(pipe, "native", target = target, requested = None)
    assert [bool(a.processor._unsloth_int8) for a in layers] == [taken] * 2
    assert (engaged == I.BACKEND) is taken
    assert bool(raced) is (switch is None)
    assert all(row == (24, 128, True, "triton") for row in raced)


class _ProcessDied(BaseException):
    pass


@pytest.fixture
def windows_start(monkeypatch, tmp_path):
    """Calls the card check as a fresh Studio start does, on the real store in a temporary folder."""
    from core.inference import diffusion_probe_cache as P

    monkeypatch.setattr(P, "_cache_file", lambda: tmp_path / "probe.json")
    monkeypatch.setattr(P, "fingerprint", lambda card: {"card": card})
    monkeypatch.delenv("UNSLOTH_DIFFUSION_PROBE_CACHE", raising = False)
    checks = []

    def start(
        outcome,
        arch = "gfx1201",
        platform = "win32",
        forced = False,
        fresh = True,
    ):
        _fake_rocm(monkeypatch, arch)
        monkeypatch.setattr(D.sys, "platform", platform)
        if fresh:
            monkeypatch.setattr(I, "_PERSISTED", [None])
            monkeypatch.setattr(D, "_FINISHED_CHECKS", set())

        def check(*args):
            checks.append(arch)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        monkeypatch.setattr(D, "_checked_floor", check)
        before = len(checks)
        try:
            floor = D._card_floor(
                "cuda:0", torch.bfloat16, 24, 128, None, "dispatch:native", forced, False
            )[1]
        except BaseException as exc:  # noqa: BLE001
            floor = type(exc)
        return floor, len(checks) > before

    return start


_WON = ({"ok": True, "min_tokens": 0}, 1024)
_LOST = ({"ok": True, "min_tokens": None}, None)
_FAILED = ({"ok": False, "failed": True}, None)


@pytest.mark.parametrize("broken", [_ProcessDied(), RuntimeError("device lost"), _FAILED])
@pytest.mark.parametrize("arch", ["gfx1100", "gfx1200", "gfx1201"])
def test_a_check_that_broke_on_windows_is_not_repeated(windows_start, monkeypatch, arch, broken):
    assert windows_start(broken, arch)[1]
    assert windows_start(_WON, arch) == (None, False)
    assert windows_start(_WON, arch, forced = True) == (1024, True)
    now = time.time()
    monkeypatch.setattr("time.time", lambda: now + 8 * 86400)
    assert windows_start(_WON, arch) == (1024, True)


@pytest.mark.parametrize("first", [_WON, _LOST, torch.OutOfMemoryError("full")])
def test_a_check_that_ended_on_windows_runs_again(windows_start, first):
    assert windows_start(first)[1]
    assert windows_start(_WON) == (1024, True)
    assert windows_start(_WON, fresh = False) == (1024, True)


@pytest.mark.parametrize("arch, platform", [("gfx1201", "linux"), ("gfx1151", "win32")])
def test_measured_cards_keep_no_mark(windows_start, arch, platform):
    assert windows_start(_ProcessDied(), arch, platform)[1]
    assert windows_start(_WON, arch, platform) == (1024, True)


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1100"])
def test_consumer_klein_kill_switch_keeps_qwen_image_21(monkeypatch, arch, value):
    monkeypatch.setenv(D.ROCM_CONSUMER_KLEIN_ENV, value)
    monkeypatch.setattr(I, "_gfx_arch", lambda index: arch)
    monkeypatch.setattr(D.sys, "platform", "linux")
    assert D.rocm_auto_dits(0) == AUTO[arch] - {KLEIN}


def test_consumer_klein_kill_switch_leaves_the_r9700_table(monkeypatch):
    monkeypatch.setenv(D.ROCM_CONSUMER_KLEIN_ENV, "0")
    monkeypatch.setattr(I, "_gfx_arch", lambda index: "gfx1201")
    monkeypatch.setattr(D.sys, "platform", "linux")
    assert KLEIN in D.rocm_auto_dits(0)
