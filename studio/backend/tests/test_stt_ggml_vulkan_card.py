# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import types

import pytest

import core.inference.llama_cpp as llama_cpp
import core.inference.stt_ggml_sidecar as ggml
from core.inference import gpu_residency


def _row(
    index,
    name,
    is_igpu,
    type_known = True,
):
    return {"index": index, "name": name, "is_igpu": is_igpu, "type_known": type_known}


CHIP = _row(0, "AMD Radeon(TM) Graphics", True)
CARD = _row(1, "AMD Radeon RX 6700 XT", False)


@pytest.fixture
def host(tmp_path, monkeypatch):
    binary = tmp_path / "whisper-server"
    binary.write_bytes(b"")
    state = types.SimpleNamespace(rows = [CHIP, CARD], backend = "vulkan", probed = 0, env = None)

    class Process:
        pid = 4321
        poll = staticmethod(lambda: None)
        terminate = staticmethod(lambda: None)
        wait = staticmethod(lambda timeout = None: 0)

        def __init__(self, command, **kwargs):
            state.command, state.env = command, kwargs["env"]

    def probe(asked):
        assert asked == str(binary)
        state.probed += 1
        return state.rows

    for name in ("GGML_VK_VISIBLE_DEVICES", "WHISPER_ARG_DEVICE", "UNSLOTH_AUDIO_DEVICE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(ggml, "_CARD_INSTEAD_OF_IGPU", {}, raising = False)
    monkeypatch.setattr(ggml, "_whisper_install_marker", lambda binary: {"backend": state.backend})
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_run_vulkan_probe", staticmethod(probe))
    monkeypatch.setattr(ggml, "ensure_engine_available", lambda: str(binary))
    monkeypatch.setattr(ggml, "_supports_request_path", lambda binary: False)
    monkeypatch.setattr(ggml, "_cached_model_path", lambda model: "/tmp/ggml.bin")
    monkeypatch.setattr(ggml, "_training_active", lambda: False)
    own = types.SimpleNamespace(**{**vars(ggml.subprocess), "Popen": Process})
    monkeypatch.setattr(ggml, "subprocess", own)
    monkeypatch.setattr(ggml, "adopt_pid", lambda pid: None)
    monkeypatch.setattr(ggml, "forget_pid", lambda pid: None)
    monkeypatch.setattr(
        ggml.GgmlSttSidecar, "_wait_for_server", staticmethod(lambda *args, **kwargs: None)
    )
    return state


def _card(device = "gpu"):
    sidecar = ggml.GgmlSttSidecar()
    sidecar.load("small", device = device)
    sidecar.unload()


@pytest.mark.parametrize(
    "rows, device",
    [
        ([CHIP, CARD], "1"),
        ([CHIP], None),
        ([_row(0, "AMD Radeon RX 9070 XT", False), _row(1, "AMD Radeon", False)], None),
        ([_row(0, "AMD Radeon RX 6700 XT", False), _row(1, "AMD Radeon", True)], None),
        ([CHIP, {**CARD, "type_known": False}], None),
        ([], None),
    ],
    ids = ["chip first", "chip alone", "two cards", "card first", "unknown kinds", "no answer"],
)
def test_dictation_leaves_the_integrated_gpu_when_there_is_a_card(host, rows, device):
    host.rows = rows
    _card()
    assert host.env.get("WHISPER_ARG_DEVICE") == device


def test_the_cards_are_asked_for_once(host):
    _card()
    _card()
    assert host.probed == 1 and host.env["WHISPER_ARG_DEVICE"] == "1"


@pytest.mark.parametrize("backend", ["cpu", "cuda", "rocm", "metal", None])
def test_other_packages_start_as_before(host, backend):
    host.backend = backend
    _card()
    assert "WHISPER_ARG_DEVICE" not in host.env and host.probed == 0


def test_dictation_on_the_processor_asks_for_no_card(host):
    _card("cpu")
    assert "--no-gpu" in host.command and host.probed == 0


@pytest.mark.parametrize("name", ["GGML_VK_VISIBLE_DEVICES", "WHISPER_ARG_DEVICE"])
def test_a_card_chosen_by_the_user_stays(host, monkeypatch, name):
    monkeypatch.setenv(name, "0")
    _card()
    assert host.env.get("WHISPER_ARG_DEVICE") == ("0" if name == "WHISPER_ARG_DEVICE" else None)
    assert host.probed == 0


@pytest.mark.parametrize("free, yields", [(300, True), (11000, False)])
def test_auto_looks_at_the_card_dictation_runs_on(monkeypatch, tmp_path, free, yields):
    import routes.training_vram as training_vram
    import utils.hardware.hardware as hardware
    from core.inference.audio_device import stt_auto_yields_gpu

    monkeypatch.setattr(hardware, "get_parent_visible_gpu_ids", lambda: [])
    monkeypatch.setattr(
        gpu_residency,
        "_free_mib_by_gpu",
        lambda: ({1: {"free_mib": free, "total_mib": 12272}}, None),
    )
    monkeypatch.setattr(
        training_vram, "summarize_resident_chat", lambda: {"any": True, "loading": False}
    )
    monkeypatch.setattr(llama_cpp, "_serving_backends_snapshot", lambda: [])
    assert stt_auto_yields_gpu("auto", tmp_path) is yields


CHIP_ROWS = [{"unified": True}, {"free_mib": 20000, "total_mib": 32000, "apu_pool": True}]


@pytest.mark.parametrize("chip", CHIP_ROWS, ids = ["unified", "pool"])
@pytest.mark.parametrize(
    "rows, free, yields",
    [([CHIP, CARD], 300, True), ([CHIP, CARD], 11000, False), ([CHIP], 300, False)],
    ids = ["card full", "card free", "not pinned"],
)
def test_auto_ignores_the_chip_when_pytorch_lists_it_first(
    host, monkeypatch, chip, rows, free, yields
):
    import routes.training_vram as training_vram
    import utils.hardware.hardware as hardware

    host.rows = rows
    memory = {0: chip, 1: {"free_mib": free, "total_mib": 12272}}
    monkeypatch.setattr(hardware, "get_parent_visible_gpu_ids", lambda: [0, 1])
    monkeypatch.setattr(gpu_residency, "_free_mib_by_gpu", lambda: (memory, None))
    monkeypatch.setattr(
        training_vram, "summarize_resident_chat", lambda: {"any": True, "loading": False}
    )
    monkeypatch.setattr(llama_cpp, "_serving_backends_snapshot", lambda: [])
    monkeypatch.setattr("core.inference.audio_device._loaded_weights_mib", lambda paths: 500)
    _card("auto")
    assert ("--no-gpu" in host.command) is yields
