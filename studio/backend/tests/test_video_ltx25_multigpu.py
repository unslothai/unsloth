# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pickle
import queue
import types

import pytest
import torch

from core.inference import video_ltx25 as L
from core.inference import video_ltx25_te_worker as W


def _fake_cards(monkeypatch, uuids):
    chosen = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(uuids))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(uuid = uuids[i])
    )
    monkeypatch.setattr(torch.cuda, "set_device", lambda i: chosen.append(i))
    return chosen


def test_worker_binds_the_card_the_server_named(monkeypatch):
    chosen = _fake_cards(monkeypatch, ["GPU-a", "GPU-b"])
    config = {"device": "cuda:1", "bind_device": True, "device_uuid": "GPU-b"}
    W._bind_device(config)
    assert chosen == [1] and config["device"] == "cuda:1"


def test_worker_resolves_the_card_by_uuid_when_its_order_differs(monkeypatch):
    chosen = _fake_cards(monkeypatch, ["GPU-b", "GPU-a"])
    config = {"device": "cuda:1", "bind_device": True, "device_uuid": "GPU-b"}
    W._bind_device(config)
    assert chosen == [0] and config["device"] == "cuda:0"
    config = {"device": "cuda:1", "bind_device": True, "device_uuid": "GPU-z"}
    W._bind_device(config)
    assert chosen[-1] == 1 and config["device"] == "cuda:1"


def test_worker_binds_nothing_without_the_lever(monkeypatch):
    chosen = _fake_cards(monkeypatch, ["GPU-a", "GPU-b"])
    for config in (
        {"device": "cuda:1"},
        {"device": "cuda:1", "bind_device": False, "device_uuid": "GPU-b"},
        {"device": "cpu", "bind_device": True},
        {"device": "mps", "bind_device": True},
    ):
        before = dict(config)
        W._bind_device(config)
        assert config == before
    assert chosen == []


@pytest.mark.parametrize("bind", [False, True])
def test_start_text_encoder_hands_the_card_to_the_worker(monkeypatch, bind):
    monkeypatch.setattr(L, "ensure_text_encoder_sidecar", lambda: "/nonexistent/.venv_t5_510")
    monkeypatch.setattr(L.Ltx25TextEncoderClient, "start", lambda self: None)
    monkeypatch.setattr(L, "_cuda_device_uuid", lambda device: f"uuid-of-{device}")
    client = L.start_text_encoder(
        repo = "Lightricks/LTX-2.5-Diffusers",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cuda:1",
        dtype = "bfloat16",
        resident = True,
        budget_mib = 12000,
        bind_device = bind,
    )
    assert client.config["device"] == "cuda:1" and client.config["budget_mib"] == 12000
    if bind:
        assert client.config["bind_device"] is True
        assert client.config["device_uuid"] == "uuid-of-cuda:1"
    else:
        assert "bind_device" not in client.config and "device_uuid" not in client.config
    assert pickle.loads(pickle.dumps(client.config)) == client.config


def test_cuda_device_uuid_is_none_off_cuda():
    assert L._cuda_device_uuid("cpu") is None
    assert L._cuda_device_uuid("cuda") is None
    assert L._cuda_device_uuid("not a device") is None


def test_a_load_error_read_by_a_placement_preview_reaches_the_load(monkeypatch):
    import queue

    client = L.Ltx25TextEncoderClient(
        repo = "r",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cuda:1",
        dtype = "bfloat16",
        resident = False,
        venv_dir = "/x",
    )
    client._cmd, client._resp = queue.Queue(), queue.Queue()
    client._proc = types.SimpleNamespace(is_alive = lambda: False, exitcode = 1)
    client._resp.put({"type": "error", "error": "encoder not in the cache", "cache_miss": True})
    for _ in range(2):  # the preview swallows the first, the load's own wait must still see it
        with pytest.raises(L.TextEncoderWorkerError) as err:
            client.wait_ready()
        assert "not in the cache" in str(err.value) and err.value.cache_miss


@pytest.mark.parametrize(
    "platform, resident, weights_mib, readable, handed",
    [
        ("win32", True, 32_000, True, {"windows_free_mib": 124_000, "server_takes_mib": 74_240}),
        ("win32", True, None, True, {}),
        ("win32", True, 32_000, False, {}),
        ("win32", False, 32_000, True, {}),
        ("linux", True, 32_000, True, {}),
    ],
)
def test_the_worker_learns_what_the_server_takes_beside_it(
    monkeypatch, platform, resident, weights_mib, readable, handed
):
    from core.inference import windows_free_pages

    def status():
        if not readable:
            raise OSError("GlobalMemoryStatusEx failed")
        return 100_000, 124_000

    monkeypatch.setattr(windows_free_pages, "_memory_status_mib", status)
    monkeypatch.setattr(L, "ensure_text_encoder_sidecar", lambda: "/nonexistent/.venv_t5_510")
    monkeypatch.setattr(L.Ltx25TextEncoderClient, "start", lambda self: None)
    monkeypatch.setattr(L.sys, "platform", platform)
    client = L.start_text_encoder(
        repo = "Lightricks/LTX-2.5-Diffusers",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cuda:0",
        dtype = "bfloat16",
        resident = resident,
        server_weights_mib = weights_mib,
    )
    assert {k: v for k, v in client.config.items() if k in _HANDED} == handed


_HANDED = ("windows_free_mib", "server_takes_mib")


@pytest.mark.parametrize(
    "free_mib, own, encoder_mib, waits",
    [
        (77_000, 90 << 30, 12_493, True),  # 32 GB of RAM beside 96 GB for the GPU
        # each weight counts once: a file view goes before its copy comes
        (90_000, 90 << 30, 12_493, False),
        (90_000, 90 << 30, 22_792, True),  # no ready-made INT8 file: the full encoder is read
        # both models do not fit there: as on a GPU that shares the RAM
        (77_000, 60 << 30, 12_493, None),
        (77_000, None, 12_493, None),
    ],
)
def test_the_encoder_waits_for_the_server_where_windows_cannot_promise_both(
    monkeypatch, free_mib, own, encoder_mib, waits
):
    from core.inference import windows_free_pages

    monkeypatch.setattr(windows_free_pages, "_memory_status_mib", lambda: (20_000, free_mib))
    monkeypatch.setattr("utils.hardware.rocm_windows_apu_own_free_bytes", lambda *_a: own)
    monkeypatch.setattr(L, "ensure_text_encoder_sidecar", lambda: "/nonexistent/.venv_t5_510")
    monkeypatch.setattr(L.Ltx25TextEncoderClient, "start", lambda self: None)
    monkeypatch.setattr(L.sys, "platform", "win32")
    client = L.start_text_encoder(
        repo = "Lightricks/LTX-2.5-Diffusers",
        hf_token = None,
        cache_dir = None,
        local_files_only = True,
        device = "cuda:0",
        dtype = "bfloat16",
        resident = True,
        te_quant = "int8",
        server_weights_mib = 50_000,
        encoder_weights_mib = encoder_mib,
    )
    assert client.config.get("wait_for_server") == waits
    assert client.config.get("read_only_views") == (None if waits is None else True)
    assert client.config["server_takes_mib"] == 10_240 + 50_000 * (2 if waits is None else 1)
    client._cmd, client._resp = queue.Queue(), queue.Queue()
    client._proc = types.SimpleNamespace(is_alive = lambda: True, exitcode = None)
    client._resp.put({"type": "ready"})
    client.wait_ready()
    assert ([client._cmd.get_nowait()] if waits else []) == ([{"type": "load"}] if waits else [])
    assert client._cmd.empty()


def test_the_servers_share_is_the_plan_without_the_encoder():
    # The plan counts the encoder at full size where INT8 has to be made from it.
    for encoder in (12_493, 22_792):
        plan = types.SimpleNamespace(
            estimates = {"model_dense_mib": 40_000 + encoder, "text_encoder_dense_mib": encoder}
        )
        assert L.server_weights_mib(plan) == 40_000
        assert L.encoder_weights_mib(plan) == encoder
    for estimates in (
        {},
        {"model_dense_mib": None, "text_encoder_dense_mib": 12_493},
        {"model_dense_mib": 46_000, "text_encoder_dense_mib": None},
        {"model_dense_mib": 9_000, "text_encoder_dense_mib": 12_493},
        None,
    ):
        assert L.server_weights_mib(types.SimpleNamespace(estimates = estimates)) is None
