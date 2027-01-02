# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_metal_explicit_context_guard as g  # noqa: E402

import utils.hardware.hardware as hardware  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402

GIB, MIB = 1024**3, 1024**2
GEMMA, NEMO = ("gemma4", 30, "mtp"), ("nemochonk", 40, "none")


def _rule(
    profile = GEMMA,
    gib = 128,
    step = 1382,
    **change,
):
    available = gib * 1024 - 5120
    args = dict(
        ceiling = 262144,
        price = lambda c: 15226 + step * (c // 65536 - 1),
        total = gib * 1024,
        available = available,
        budget = int(0.85 * min(0.75 * gib * 1024, available)),
        host = 10816,
        pressure = 1,
    )
    return lc._apple_long_ctx(profile, **{**args, **change})


@pytest.mark.parametrize(
    "gib, ctx", [(32, 65536), (36, 65536), (48, 65536), (64, 262144), (96, 262144), (128, 262144)]
)
def test_a_larger_mac_gets_a_longer_context(gib, ctx):
    assert _rule(gib = gib) == ctx


def test_other_open_programs_make_it_shorter():
    assert _rule(gib = 64, available = 60416 - 6144) == 131072
    assert _rule(gib = 64, available = 60416 - 20480) == 65536


def test_one_saved_chat_counts_where_old_ones_give_way():
    # Per 65,536 tokens, MiB: one chat of NemoChonk 720 and 810 for its rewind points.
    nemo = dict(
        profile = NEMO,
        step = 720,
        gib = 64,
        host = 8192 + 1024 + 4 * 810,
    )
    one = lambda c: 810 + 720 * c / 65536
    price = lambda c: 24000 + 720 * (c // 65536 - 1)
    fits = lambda ctx, kept: price(65536) + max(price(ctx) - price(65536), 896 * (ctx // 65536 - 1))
    for ctx in (131072, 262144):
        need = fits(ctx, 0) + 2048 + 1024 + 4 * 810 + 0.2 * 64 * 1024
        for chat, store in (
            (None, 8192),
            (one, one(ctx)),
            (lambda c: 0, 1024),
            (lambda c: 1e9, 8192),
        ):
            for more, got in ((1, ctx), (-1, ctx // 2)):
                room = dict(available = need + store + more, budget = 90000, price = price)
                result = _rule(**nemo, **room, ceiling = ctx, one_chat = chat)
                assert result == (got if ctx == 131072 or more > 0 else 131072)


@pytest.mark.parametrize("give_way, ctx", [(True, 262144), (False, 131072)])
def test_a_server_that_drops_old_chats_gets_the_longer_context(mac, monkeypatch, give_way, ctx):
    mac.state.update(total = 64 * GIB, available = 60 * GIB)
    monkeypatch.setattr(lc, "_mac_saved_chats_give_way", lambda binary: give_way)
    assert mac.start() == ctx


@pytest.mark.parametrize(
    "platform, reads, switch, typed, want",
    [
        ("darwin", True, None, None, True),
        ("darwin", False, None, None, False),
        ("darwin", True, "0", None, False),
        ("darwin", True, "never", None, False),
        ("darwin", True, None, "0", False),
        ("linux", True, None, None, False),
    ],
)
def test_old_chats_give_way_only_where_the_server_can(
    tmp_path, monkeypatch, platform, reads, switch, typed, want
):
    server = tmp_path / "llama-server"
    server.write_bytes(b"\0LLAMA_SERVER_RAM_GUARD_MAC\0" if reads else b"\0nothing\0")
    monkeypatch.setattr(lc.sys, "platform", platform)
    for name, value in (
        ("UNSLOTH_MAC_SAVED_CHATS_GIVE_WAY", switch),
        ("LLAMA_SERVER_RAM_GUARD_MAC", typed),
    ):
        monkeypatch.delenv(name, raising = False)
        if value:
            monkeypatch.setenv(name, value)
    assert lc._mac_saved_chats_give_way(str(server)) is want


def test_the_drafter_and_the_work_memory_are_counted():
    # Measured: 262,144 tokens took 10,383 MiB more than 65,536.
    reserve = 0.2 * 128 * 1024
    need = 15226 + 3072 + 3 * 3712 + 2048 + 10816
    assert 3 * lc._APPLE_LONG_CTX[GEMMA][2] >= 10383
    assert _rule(available = need + reserve + 1) == 262144
    assert _rule(available = need + reserve - 1) == 131072


@pytest.mark.parametrize(
    "change",
    [
        dict(pressure = 2),
        dict(pressure = 4),
        dict(pressure = None),
        dict(available = 0),
        dict(available = 60000),
        dict(budget = 0),
        dict(price = lambda c: 15226),
        dict(price = lambda c: 0),
        dict(ceiling = 131071),
        dict(profile = ("gemma4", 30, "none")),
        dict(profile = ("gemma4", 48, "mtp")),
    ],
)
def test_a_mac_without_room_or_an_unmeasured_model_keeps_65536(change):
    assert _rule(**change) == 65536


@pytest.fixture
def mac(tmp_path, monkeypatch):
    state = dict(pressure = 1, total = 128 * GIB, available = 120 * GIB, layers = 40)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total = state["total"], available = state["available"]),
    )
    monkeypatch.setattr(lc, "_apple_idle_models_bytes", lambda *a: 0)
    monkeypatch.setattr(lc, "_apple_wired_headroom_bytes", lambda: 100 * GIB)
    monkeypatch.setattr(hardware, "_metal_recommended_working_set_bytes", lambda: 107 * GIB)
    monkeypatch.setattr(
        lc,
        "_apple_sysctl",
        lambda name, as_str = False: state["pressure"] if "pressure" in name else None,
    )
    probe = lc.LlamaCppBackend.probe_server_capabilities.__func__
    monkeypatch.setattr(
        lc.LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {**probe(cls, binary), "supports_kv_unified": True}),
    )

    def start(n_ctx = 0, **intent):
        backend = lc.LlamaCppBackend()
        backend._architecture, backend._n_layers = "nemochonk", state["layers"]
        backend._host_ram_budget_mib = lambda: state["available"] // MIB
        backend._ctx_checkpoint_bytes = lambda *a, **k: 64 * MIB
        got = g._launch(
            tmp_path,
            monkeypatch,
            n_ctx = n_ctx,
            backend = backend,
            real_fit = True,
            budget_bytes = 85 * GIB,
            wired_bytes = 100 * GIB,
            weights_bytes = 26 * GIB,
            kv_per_token = 10240,
            ckpt_bytes = 1,
            **{"n_parallel": 4, "n_parallel_from_default": True, **intent},
        )
        return int(g._ctx_values(got["cmd"])[-1])

    return SimpleNamespace(state = state, start = start)


def test_the_launch_gets_the_longer_context(mac):
    assert mac.start() == 262144
    assert mac.start(extra_args = ["--metrics"]) == 262144
    assert mac.start(extra_args = ["--cache-ram", "65536"]) == 65536
    assert mac.start(extra_args = ["-cram", "-1"]) == 65536


@pytest.mark.parametrize(
    "change", [dict(pressure = 2), dict(total = 48 * GIB), dict(layers = 41), dict(available = 30 * GIB)]
)
def test_the_launch_keeps_65536(mac, change):
    mac.state.update(change)
    assert mac.start() == 65536


@pytest.mark.parametrize(
    "output",
    [
        "",
        "ggml_metal_buffer_init: error: failed to allocate buffer, size = 16384.00 MiB",
        "llama_init_from_model: failed to initialize the context: failed to allocate compute buffers",
        "error loading model: unable to allocate Metal buffer",
        "kIOGPUCommandBufferCallbackErrorOutOfMemory",
    ],
)
@pytest.mark.parametrize("always", [False, True])
def test_a_failed_start_goes_back_to_todays_launch_at_once(mac, monkeypatch, output, always):
    load = lc.LlamaCppBackend.load_model

    def start():
        launches = []

        def load_model(self, *args, **kwargs):
            def healthy(*_args, **_kwargs):
                if not always and g._ctx_values(launches[-1])[-1] == "65536":
                    return True
                self._stdout_lines = [output]
                return False

            self._wait_for_health = healthy
            return load(self, *args, **kwargs)

        monkeypatch.setattr(lc.LlamaCppBackend, "load_model", load_model)
        error = None
        try:
            mac.start(launches = launches)
        except RuntimeError as exc:
            error = str(exc).split("\n")[0]
        own = {"--port", "--api-key-file"}
        return [
            [a for before, a in zip(["", *cmd], cmd) if before not in own] for cmd in launches
        ], error

    longer, error = start()
    assert not any(vars(lc._METAL_CONTEXT_PLAN).values())
    monkeypatch.setattr(lc, "_METAL_LONG_CTX", False)
    today, today_error = start()
    assert g._ctx_values(longer[0])[-1] == "262144"
    assert longer[1:] == today and error == today_error
    assert bool(error) == always


def test_a_cancelled_load_is_not_started_again(mac, monkeypatch):
    launches, load = [], lc.LlamaCppBackend.load_model

    def load_model(self, *args, **kwargs):
        def healthy(*_args, **_kwargs):
            self._cancel_event.set()
            return False

        self._wait_for_health = healthy
        return load(self, *args, **kwargs)

    monkeypatch.setattr(lc.LlamaCppBackend, "load_model", load_model)
    with contextlib.suppress(Exception):
        mac.start(launches = launches)
    assert [g._ctx_values(cmd)[-1] for cmd in launches] == ["262144"]


def test_a_chosen_context_or_other_settings_are_left_alone(mac, monkeypatch):
    assert mac.start(n_ctx = 32768) == 32768
    assert mac.start(extra_args = ["--ubatch-size", "256"]) == 65536
    assert mac.start(n_parallel = 2) == 65536
    monkeypatch.setattr(lc, "_METAL_LONG_CTX", False)
    assert mac.start() == 65536
