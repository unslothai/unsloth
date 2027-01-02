# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GTX 10 beside an RTX card: the engines have no code for the old card, so nothing may start on it."""

import json
import types

import pytest

from core.inference import audio_cpp_server, stt_ggml_sidecar, stt_mtmd_sidecar
from core.inference import diffusion_device as dd
from core.inference.llama_cpp import LlamaCppBackend
from core.rag.embed_llama_server import LlamaServerBackend
from utils.hardware import hardware as hw
from utils.hardware import mig, nvidia

GTX, RTX, RTX50 = (
    ("NVIDIA GeForce GTX 1080 Ti", "6.1"),
    ("NVIDIA GeForce RTX 3060", "8.6"),
    ("NVIDIA GeForce RTX 5070", "12.0"),
)
SMS = ["75", "80", "86", "89"]


@pytest.fixture
def pc(tmp_path, monkeypatch):
    server = tmp_path / "llama.cpp" / "build" / "bin" / "llama-server"
    server.parent.mkdir(parents = True)
    server.write_text("", encoding = "utf-8")

    def make(
        *cards,
        sms = SMS,
        mask = None,
        order = "PCI_BUS_ID",
    ):
        (tmp_path / "llama.cpp" / "UNSLOTH_PREBUILT_INFO.json").write_text(
            json.dumps({"backend": "cuda", "supported_sms": sms}), encoding = "utf-8"
        )
        rows = {
            i: {
                "index": str(i),
                "uuid": f"GPU-{i}{i}",
                "name": name,
                "compute_cap": cap,
                "memory.free": "9000",
                "memory.total": "11264",
            }
            for i, (name, cap) in enumerate(cards)
        }
        monkeypatch.setattr(
            nvidia,
            "query_rows",
            lambda fields, **_k: [
                [r.get(f, "[N/A]") for f in fields.split(",")] for r in rows.values()
            ],
        )
        nvidia._uuid_mask_cache.clear()
        for name, value in (("CUDA_VISIBLE_DEVICES", mask), ("CUDA_DEVICE_ORDER", order)):
            monkeypatch.delenv(name, raising = False)
            if value is not None:
                monkeypatch.setenv(name, value)
        return str(server)

    monkeypatch.setattr(mig, "visible_devices", lambda **_k: None)
    monkeypatch.setattr(LlamaCppBackend, "_mig_snapshot_rows", staticmethod(lambda: None))
    monkeypatch.setattr(
        LlamaCppBackend, "_child_runtime_is_hip", staticmethod(lambda env = None: False)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda: str(server))
    )
    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda b = None: False))
    return make


@pytest.mark.parametrize(
    ("cards", "mask", "kept"),
    [
        ((GTX, RTX), None, [1]),
        ((RTX, GTX), None, [0]),
        ((RTX, GTX, RTX), None, [0, 2]),
        ((RTX, GTX, RTX), "2,1,0", [2, 0]),
        ((GTX, RTX), "GPU-11,GPU-00", [1]),
        # nothing to leave out
        ((GTX, RTX), "1", []),
        ((GTX, RTX), "0", []),
        ((RTX,), None, []),
        ((RTX, RTX), None, []),
        ((GTX,), None, []),
    ],
)
def test_the_cards_the_build_has_code_for(pc, cards, mask, kept):
    binary = pc(*cards, mask = mask)
    assert LlamaCppBackend._cuda_sm_survivors(binary) == kept
    assert LlamaCppBackend._arch_gate_survivors(binary) == kept
    assert nvidia.cards_with_capability((7, 5)) == kept


def test_a_build_without_card_list_or_a_mig_card_leaves_nothing_out(pc, monkeypatch):
    assert LlamaCppBackend._cuda_sm_survivors(pc(GTX, RTX, sms = [])) == []
    binary = pc(GTX, RTX)
    monkeypatch.setattr(LlamaCppBackend, "_mig_snapshot_rows", staticmethod(lambda: []))
    monkeypatch.setattr(mig, "visible_devices", lambda **_k: [])
    assert LlamaCppBackend._cuda_sm_survivors(binary) == []
    assert nvidia.cards_with_capability((7, 5)) == []


def _mask(env):
    return env.get("CUDA_DEVICE_ORDER"), env.get("CUDA_VISIBLE_DEVICES")


@pytest.mark.parametrize("order", ["PCI_BUS_ID", None, "FASTEST_FIRST"])
def test_embeddings_and_dictation_start_on_the_new_card(pc, order, tmp_path):
    binary = pc(GTX, RTX, order = order)
    assert _mask(
        LlamaServerBackend._build_env(
            LlamaServerBackend.__new__(LlamaServerBackend), binary, use_gpu = True
        )
    ) == ("PCI_BUS_ID", "1")
    assert _mask(stt_mtmd_sidecar._llama_server_child_env(binary)) == ("PCI_BUS_ID", "1")
    env = {}
    audio_cpp_server._leave_out_old_cards(env)
    assert _mask(env) == ("PCI_BUS_ID", "1")

    whisper = tmp_path / "whisper.cpp" / "build" / "bin" / "whisper-server"
    whisper.parent.mkdir(parents = True)
    whisper.write_text("", encoding = "utf-8")
    (whisper.parent / "libggml-cuda.so").write_text("", encoding = "utf-8")
    (whisper.parent / "ggml-cuda.dll").write_text("", encoding = "utf-8")
    marker = stt_ggml_sidecar._whisper_install_marker
    try:
        stt_ggml_sidecar._whisper_install_marker = lambda _b: {"linked_from": binary}
        assert _mask(stt_ggml_sidecar._whisper_server_child_env(str(whisper))) == (
            "PCI_BUS_ID",
            "1",
        )
    finally:
        stt_ggml_sidecar._whisper_install_marker = marker


@pytest.mark.parametrize("cards", [(RTX,), (RTX, RTX50), (GTX,)])
def test_other_pcs_get_no_mask(pc, cards):
    binary = pc(*cards, sms = ["75", "86", "89", "120"])
    assert "CUDA_VISIBLE_DEVICES" not in stt_mtmd_sidecar._llama_server_child_env(binary)
    env = {}
    audio_cpp_server._leave_out_old_cards(env)
    assert env == {}


def test_diffusion_gemma_starts_on_the_new_card(pc, monkeypatch):
    monkeypatch.delenv("DG_GPU", raising = False)
    pc(GTX, RTX)
    assert LlamaCppBackend._diffusion_gpu_arg(None) == "1"
    assert LlamaCppBackend._diffusion_gpu_arg([0]) == "0"
    pc(RTX, RTX)
    assert LlamaCppBackend._diffusion_gpu_arg(None) == "0"


def test_the_old_card_picked_by_hand_gets_a_plain_answer(pc):
    binary = pc(GTX, RTX)
    assert LlamaCppBackend._cuda_sm_gate_error(binary, [0]) == (
        "GPU 0 (NVIDIA GeForce GTX 1080 Ti) is too old for this PC's llama.cpp build, which runs on GPU 1 "
        "(NVIDIA GeForce RTX 3060). No build has code for both. Choose GPU 1 (NVIDIA GeForce RTX 3060) or let "
        "Unsloth pick the GPU."
    )
    assert LlamaCppBackend._cuda_sm_gate_error(binary, [1]) is None
    # Alone, the card needs its own build: the update installs it.
    assert "sm_61" in LlamaCppBackend._cuda_sm_gate_error(pc(GTX), [0])


def test_the_gpu_list_marks_the_card(pc):
    import main

    def flagged(*cards):
        pc(*cards)
        devices = [{"index": i, "index_kind": "physical"} for i in range(len(cards))]
        main._flag_nvidia_gpus_without_llama_kernels(devices)
        return [d["index"] for d in devices if d.get("no_llama_kernels")]

    assert flagged(GTX, RTX) == [0]
    assert flagged(RTX, RTX) == []
    assert flagged(GTX) == []


@pytest.fixture
def media(pc, monkeypatch):
    def make(*cards, torch = True):
        pc(*cards)
        rows = [
            {
                "index": i,
                "vram_total_gb": 11.0 if cap == "6.1" else 8.0,
                "memory_total_gb": 11.0,
                "vram_used_gb": 0.5,
            }
            for i, (_name, cap) in enumerate(cards)
        ]
        monkeypatch.setattr(hw, "IS_ROCM", False)
        monkeypatch.setattr(hw, "get_parent_visible_gpu_ids", lambda: list(range(len(cards))))
        monkeypatch.setattr(hw, "_cuda_instance_ids_active", lambda: False)
        monkeypatch.setattr(hw, "_cuda_order_matches_smi", lambda: True)
        monkeypatch.setattr(hw, "_integrated_cuda_rows", lambda _ids: ({}, "index"))
        monkeypatch.setattr(hw, "_nvidia_mig_gpu_indices_or_none", set)
        monkeypatch.setattr(hw, "_get_parent_visible_gpu_spec", dict)
        monkeypatch.setattr(hw, "_smi_visible_utilization", lambda _s: {"devices": rows})
        monkeypatch.setattr(dd, "_outgoing_vram_bytes", dict)
        monkeypatch.setattr(dd, "torchless_cuda_cards", lambda: None if torch else rows)
        monkeypatch.setattr(dd, "auto_cuda_ranking_possible", lambda: len(cards) > 1)
        monkeypatch.setattr(dd, "_torch_absent", lambda: not torch)
        monkeypatch.setattr(
            dd, "resolve_diffusion_device_target", lambda **_k: types.SimpleNamespace(device = "cuda")
        )

    return make


@pytest.mark.parametrize("torch", [True, False], ids = ["pytorch", "no-pytorch"])
@pytest.mark.parametrize(("cards", "card"), [((GTX, RTX), 1), ((GTX, RTX50), 1), ((RTX, GTX), 0)])
def test_pictures_go_to_the_new_card_even_with_less_memory(media, torch, cards, card):
    media(*cards, torch = torch)
    assert dd.auto_cuda_ordinal_for_load() == card
    old = 1 - card
    with pytest.raises(
        ValueError, match = f"GPU {old} is too old for the native image and video engine"
    ):
        dd.refuse_card_older_than_engine(old)
    dd.refuse_card_older_than_engine(card)
    assert dd.rank_cuda_ordinals([0, 1])[-1] == old


@pytest.mark.parametrize("torch", [True, False], ids = ["pytorch", "no-pytorch"])
@pytest.mark.parametrize("cards", [(GTX,), (GTX, GTX), (RTX, RTX), (RTX, RTX50)])
def test_pictures_on_other_pcs_leave_out_no_card(media, torch, cards):
    media(*cards, torch = torch)
    assert dd.cuda_ordinals_older_than_engine() == set()
    dd.refuse_card_older_than_engine(0)


@pytest.mark.parametrize(
    ("args", "env", "size", "mask"),
    [
        ([], {}, 1024, "1"),
        # Too big for the card: llama.cpp's own fit places the layers.
        ([], {}, 1 << 40, "1"),
        # A mask renumbers the cards, so a device the person named must keep its number.
        (["--device", "CUDA1"], {}, 1 << 40, None),
        ([], {"LLAMA_ARG_DEVICE": "CUDA1"}, 1 << 40, None),
    ],
)
def test_a_chat_model_starts_on_the_new_card(pc, monkeypatch, tmp_path, args, env, size, mask):
    import test_gpu_arch_gate_os_matrix_7624 as gate

    binary = pc(GTX, RTX)
    launch, capture = tmp_path / "launch", {}
    (launch / "build" / "bin").mkdir(parents = True)
    (launch / "build" / "bin" / "llama-server").write_text("", encoding = "utf-8")
    monkeypatch.setattr(
        LlamaCppBackend,
        "_installed_llama_cuda_sms",
        staticmethod(lambda _b = None: frozenset(map(int, SMS))),
    )
    monkeypatch.setattr(LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda: binary))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    gate._apply_os(monkeypatch, "linux")
    torch = gate._fake_torch(
        [gate._device(name = card[0], free_mib = 9000) for card in (GTX, RTX)], vendor = "nvidia"
    )
    launches = gate._run_auto_load(
        monkeypatch,
        launch,
        torch,
        None,
        returncode = None,
        env_extra = env,
        model_bytes = size,
        intent_kwargs = {"extra_args": args} if args else None,
        capture = capture,
    )
    launches = [env for cmd, env in launches if "llama-server" in cmd[0] and "-m" in cmd]
    assert launches, capture.get("error")
    assert launches[0].get("CUDA_VISIBLE_DEVICES") == mask
