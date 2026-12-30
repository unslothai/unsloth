# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.inference import audio_cpp_server as srv  # noqa: E402
from core.inference import audio_device  # noqa: E402
from core.inference import llama_cpp  # noqa: E402
from core.inference import stt_audiocpp_sidecar as ac_stt  # noqa: E402
from core.inference import stt_ggml_sidecar as ggml_stt  # noqa: E402
from core.inference import stt_mtmd_sidecar as mtmd_stt  # noqa: E402
from core.inference import stt_sidecar  # noqa: E402
from routes.training_vram import _stt_sidecar_holds_no_vram  # noqa: E402
from test_audio_cpp_models import _snapshot, hub  # noqa: E402, F401
from test_audio_inputs import wav_bytes  # noqa: E402
from test_stt_audiocpp_details import (  # noqa: E402, F401
    PARAKEET,
    TRANSCRIBE,
    fake,
    side,
    source,
)


@pytest.fixture(autouse = True)
def _neutral_env(monkeypatch):
    for var in (
        "UNSLOTH_AUDIO_DEVICE",
        "GGML_VK_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
    ):
        monkeypatch.delenv(var, raising = False)


def _fake_hw(
    monkeypatch,
    *,
    device_type = "CUDA",
    is_rocm = False,
    devices = None,
    seen = None,
    cuda_info = None,
    rocm_unified = False,
    forbid_mem_get_info = False,
):
    import utils.hardware as hw
    from utils.hardware import gpu_query
    from utils.hardware import hardware as hw_mod
    from utils.hardware import nvidia

    class _NoopCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(hw, "get_device", lambda: getattr(hw.DeviceType, device_type))
    monkeypatch.setattr(hw, "IS_ROCM", is_rocm)
    monkeypatch.setattr(gpu_query, "fresh_reads", lambda: _NoopCtx())

    def _util(*, no_context = False):
        if seen is not None:
            seen["no_context"] = no_context
        return {"devices": list(devices or [])}

    monkeypatch.setattr(hw, "get_visible_gpu_utilization", _util)
    monkeypatch.setattr(
        nvidia,
        "cuda_device_info_or_torch",
        lambda _torch_mod = None: (
            [("", False, 16 * 1024**3, "RTX")] if cuda_info is None else cuda_info
        ),
    )

    class _FakeMod:
        @staticmethod
        def get_device_properties(_ordinal):
            return object()

        @staticmethod
        def mem_get_info(_ordinal):
            if forbid_mem_get_info:
                raise AssertionError("mem_get_info must not be called")
            return (0, 0)

    monkeypatch.setattr(hw_mod, "_torch_get_device_module", lambda: (_FakeMod, "cuda"))
    monkeypatch.setattr(hw_mod, "_rocm_props_are_positively_unified", lambda _props: rocm_unified)


def test_stt_device_preference_and_forces_cpu(monkeypatch):
    assert audio_device.stt_device_preference(None) == "auto"
    assert audio_device.stt_device_preference("GPU") == "gpu"
    assert audio_device.stt_device_preference("cuda") == "gpu"
    assert audio_device.stt_device_preference("ram") == "cpu"
    assert audio_device.stt_device_forces_cpu("cpu") is True
    assert audio_device.stt_device_forces_cpu("auto") is False
    monkeypatch.setenv("UNSLOTH_AUDIO_DEVICE", "cpu")
    assert audio_device.stt_device_preference(None) == "cpu"
    assert audio_device.stt_device_forces_cpu(None) is True


def test_stt_model_weight_bytes_files_dirs_and_fallback(tmp_path):
    f1 = tmp_path / "model.gguf"
    f1.write_bytes(b"x" * 100)
    f2 = tmp_path / "mmproj.gguf"
    f2.write_bytes(b"y" * 50)
    assert audio_device.stt_model_weight_bytes(f1, f2) == 150

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "weights.safetensors").write_bytes(b"w" * 200)
    (pkg / "config.json").write_bytes(b"{}" * 50)
    (pkg / "readme.txt").write_bytes(b"r" * 50)
    (pkg / "sample.wav").write_bytes(b"a" * 50)
    assert audio_device.stt_model_weight_bytes(pkg) == 200

    missing = tmp_path / "missing.gguf"
    assert audio_device.stt_model_weight_bytes(missing, fallback_bytes = 4096) == 4096
    assert audio_device.stt_model_weight_bytes(missing, fallback_bytes = 0) == 0


def test_stt_auto_required_vram_mib():
    assert audio_device.stt_auto_required_vram_mib(0) == 0
    assert audio_device.stt_auto_required_vram_mib(640 * 1024 * 1024) == 1984
    assert audio_device.stt_auto_required_vram_mib(1200 * 1024 * 1024) == 2824


def test_stt_target_gpu_free_mib_skips_darwin_cpu_metal_unified_and_errors(monkeypatch):
    monkeypatch.setattr(audio_device.sys, "platform", "darwin")
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda") is None

    monkeypatch.setattr(audio_device.sys, "platform", "linux")
    assert audio_device.stt_target_gpu_free_mib(backend = "cpu") is None
    assert audio_device.stt_target_gpu_free_mib(backend = "metal") is None

    _fake_hw(
        monkeypatch,
        devices = [
            {
                "visible_ordinal": 0,
                "vram_total_gb": 32.0,
                "vram_used_gb": 4.0,
                "unified_memory": True,
            }
        ],
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda") is None

    _fake_hw(
        monkeypatch,
        devices = [
            {
                "visible_ordinal": 0,
                "vram_total_gb": 16.0,
                "vram_used_gb": 12.0,
                "shared_memory": True,
            }
        ],
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda") is None

    # Real get_visible_gpu_utilization() shapes carry no unified_memory/shared_memory keys.
    monkeypatch.setattr(audio_device.sys, "platform", "linux")
    _fake_hw(
        monkeypatch,
        is_rocm = False,
        devices = [{"visible_ordinal": 0, "vram_total_gb": 64.0, "vram_used_gb": 62.0}],
        cuda_info = [("", True, 64 * 1024**3, "GB10")],
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda") is None

    _fake_hw(
        monkeypatch,
        is_rocm = False,
        devices = [
            {
                "visible_ordinal": 0,
                "vram_total_gb": 64.0,
                "vram_dedicated_gb": 8.0,
                "vram_used_gb": 62.0,
            }
        ],
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda") is None

    # Mixed integrated + discrete under FASTEST_FIRST cannot safely join ordinals -> fail open.
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    _fake_hw(
        monkeypatch,
        is_rocm = False,
        devices = [{"visible_ordinal": 0, "vram_total_gb": 16.0, "vram_used_gb": 14.5}],
        cuda_info = [
            ("", True, 64 * 1024**3, "GB10"),
            ("", False, 16 * 1024**3, "RTX"),
        ],
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda") is None
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising = False)

    import utils.hardware as hw
    from core.inference.llama_cpp import LlamaCppBackend

    def _boom(*_args, **_kwargs):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(hw, "get_device", _boom)
    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda _b = None: False))
    monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory", staticmethod(_boom))
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda") is None


def test_stt_target_gpu_free_mib_windows_rocm_avoids_mem_get_info(monkeypatch):
    import utils.hardware as hw
    from utils.hardware import gpu_query
    from utils.hardware import hardware as hw_mod

    class _NoopCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(audio_device.sys, "platform", "win32")
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "IS_ROCM", True)
    monkeypatch.setattr(gpu_query, "fresh_reads", lambda: _NoopCtx())
    monkeypatch.setattr(hw_mod, "_get_parent_visible_gpu_spec", lambda: {"numeric_ids": [0]})
    monkeypatch.setattr(
        hw,
        "get_visible_gpu_utilization",
        lambda **_kw: (_ for _ in ()).throw(
            AssertionError("must bypass get_visible_gpu_utilization")
        ),
    )

    class _FakeMod:
        @staticmethod
        def get_device_properties(_ordinal):
            return object()

        @staticmethod
        def mem_get_info(_ordinal):
            raise AssertionError("mem_get_info must not be called")

    monkeypatch.setattr(hw_mod, "_torch_get_device_module", lambda: (_FakeMod, "cuda"))

    # APU: must return None BEFORE calling _rocm_windows_per_device_vram or mem_get_info.
    monkeypatch.setattr(hw_mod, "_rocm_props_are_positively_unified", lambda _props: True)
    monkeypatch.setattr(
        hw_mod,
        "_rocm_windows_per_device_vram",
        lambda _ids: (_ for _ in ()).throw(AssertionError("must skip PDH/mem_get_info on APU")),
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "hip") is None

    # Discrete RX 7900 GRE: reads PDH counters without mem_get_info.
    monkeypatch.setattr(hw_mod, "_rocm_props_are_positively_unified", lambda _props: False)
    monkeypatch.setattr(
        hw_mod,
        "_rocm_windows_per_device_vram",
        lambda _ids: (
            [{"visible_ordinal": 0, "total_gb": 16.0, "used_gb": 14.0}],
            14.0,
        ),
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "hip") == 2048

    # Empty _rocm_windows_per_device_vram must NOT fall through to hardware.py _torch_get_per_device_info.
    from core.inference.llama_cpp import LlamaCppBackend

    monkeypatch.setattr(hw_mod, "_rocm_windows_per_device_vram", lambda _ids: ([], None))
    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda _b = None: False))
    monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory", staticmethod(lambda _b = None: []))
    assert audio_device.stt_target_gpu_free_mib(backend = "hip") is None


def test_stt_target_gpu_free_mib_context_flags_and_vulkan_binary(monkeypatch):
    seen = {}
    monkeypatch.setattr(audio_device.sys, "platform", "linux")
    _fake_hw(
        monkeypatch,
        is_rocm = True,
        devices = [{"visible_ordinal": 0, "vram_total_gb": 16.0, "vram_used_gb": 13.0}],
        seen = seen,
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "hip") == 3072
    assert seen["no_context"] is True

    seen.clear()
    _fake_hw(
        monkeypatch,
        is_rocm = False,
        devices = [{"visible_ordinal": 0, "vram_total_gb": 24.0, "vram_used_gb": 20.0}],
        seen = seen,
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda") == 4096
    assert seen["no_context"] is True

    # ROCm/CUDA llama-server + Vulkan audio.cpp: probe must receive audio.cpp binary directly.
    from core.inference.llama_cpp import LlamaCppBackend

    probe_calls = []

    def _vk_probe(binary = None):
        probe_calls.append(binary)
        if binary == "/bin/audiocpp":
            return [
                {"index": 0, "free_mib": 10000, "total_mib": 12000, "is_igpu": False},
                {"index": 1, "free_mib": 1500, "total_mib": 16384, "is_igpu": False},
            ]
        return []

    monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(_vk_probe))
    assert (
        audio_device.stt_target_gpu_free_mib(
            backend = " VULKAN ", binary = "/bin/audiocpp", vulkan_device_index = 1
        )
        == 1500
    )
    assert probe_calls == ["/bin/audiocpp"]

    # An iGPU Vulkan row must answer None directly without falling back to utils.hardware.
    hw_called = []
    monkeypatch.setattr(
        "utils.hardware.get_device",
        lambda: hw_called.append(True) or (_ for _ in ()).throw(AssertionError()),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_run_vulkan_probe",
        staticmethod(
            lambda _binary = None: [
                {"index": 1, "free_mib": 1500, "total_mib": 16384, "is_igpu": True},
            ]
        ),
    )
    assert (
        audio_device.stt_target_gpu_free_mib(
            backend = "vulkan", binary = "/bin/audiocpp", vulkan_device_index = 1
        )
        is None
    )
    assert hw_called == []

    # Empty explicit-binary Vulkan probe must NOT retry with binary=None (llama-server).
    empty_probe_calls = []

    def _empty_vk_probe(binary = None):
        empty_probe_calls.append(binary)
        if binary is None:
            raise AssertionError("must not fall back to llama-server Vulkan probe")
        return []

    monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(_empty_vk_probe))
    _fake_hw(
        monkeypatch,
        devices = [{"visible_ordinal": 0, "vram_total_gb": 16.0, "vram_used_gb": 14.5}],
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "vulkan", binary = "/bin/audiocpp") == 1536
    assert empty_probe_calls == ["/bin/audiocpp"]

    # Static-linked Vulkan binary with empty utils.hardware must NOT enter _get_gpu_memory fallback.
    _fake_hw(monkeypatch, device_type = "CPU", devices = [])
    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda _b = None: False))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_get_gpu_memory",
        staticmethod(
            lambda _b = None: (_ for _ in ()).throw(AssertionError("must not query CUDA/ROCm"))
        ),
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "vulkan", binary = "/bin/audiocpp") is None

    _fake_hw(
        monkeypatch,
        devices = [{"visible_ordinal": 0, "vram_total_gb": 16.0, "vram_used_gb": 14.5}],
    )
    assert (
        audio_device.stt_target_gpu_free_mib(
            backend = "vulkan", binary = "/bin/audiocpp", vulkan_device_index = 1
        )
        is None
    )

    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "1")
    assert audio_device.stt_target_gpu_free_mib(backend = "vulkan", binary = "/bin/audiocpp") is None

    monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert audio_device.stt_target_gpu_free_mib(backend = "vulkan", binary = "/bin/audiocpp") is None


def test_stt_target_gpu_free_mib_fallback_skips_torch_igpu_and_vulkan(monkeypatch):
    from core.inference.llama_cpp import LlamaCppBackend

    _fake_hw(monkeypatch, device_type = "CPU", devices = [])
    seen = {}

    def _get_gpu_memory(binary = None):
        seen["skip_torch"] = llama_cpp._GPU_MEMORY_SKIP_TORCH.get()
        seen["binary"] = binary
        return [(0, 4000, 0), (1, 1500, 16384)]

    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda _b = None: False))
    monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory", staticmethod(_get_gpu_memory))
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda", binary = "/bin/llama-server") == 1500
    assert seen == {"skip_torch": True, "binary": "/bin/llama-server"}

    # Integrated CUDA GPU widened to total_mib > 0 must be excluded on fallback.
    _fake_hw(
        monkeypatch,
        device_type = "CPU",
        devices = [],
        cuda_info = [("", True, 64 * 1024**3, "GB10")],
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_get_gpu_memory",
        staticmethod(lambda _b = None: [(0, 4000, 65536)]),
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda", binary = "/bin/llama-server") is None

    # Mixed integrated + discrete CUDA GPUs skip GPU 0 under PCI_BUS_ID, fail open under FASTEST_FIRST.
    _fake_hw(
        monkeypatch,
        device_type = "CPU",
        devices = [],
        cuda_info = [
            ("", True, 64 * 1024**3, "GB10"),
            ("", False, 16 * 1024**3, "RTX"),
        ],
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_get_gpu_memory",
        staticmethod(lambda _b = None: [(0, 4000, 65536), (1, 1500, 16384)]),
    )
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda", binary = "/bin/llama-server") == 1500

    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda", binary = "/bin/llama-server") is None
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising = False)

    # Vulkan llama-server must not be queried as fallback for a CUDA caller.
    called = []
    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda _b = None: True))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_get_gpu_memory",
        staticmethod(lambda _b = None: called.append(True) or [(0, 500, 16384)]),
    )
    assert audio_device.stt_target_gpu_free_mib(backend = "cuda") is None
    assert called == []


def test_stt_auto_uses_cpu_decision(monkeypatch):
    monkeypatch.setattr(audio_device, "stt_target_gpu_free_mib", lambda **_kw: 1200)
    assert audio_device.stt_auto_uses_cpu(0) is False
    assert audio_device.stt_auto_uses_cpu(640 * 1024 * 1024, model_label = "parakeet") is True
    assert audio_device.stt_auto_uses_cpu(100 * 1024 * 1024) is False

    monkeypatch.setattr(audio_device, "stt_target_gpu_free_mib", lambda **_kw: None)
    assert audio_device.stt_auto_uses_cpu(1200 * 1024 * 1024) is False


def _resize_parakeet_weight(hub, size_bytes: int) -> None:
    snap = _snapshot(hub)
    path = snap / "Parakeet-TDT-0.6B-v3-GGUF" / "parakeet-tdt-0.6b-v3-q8_0.gguf"
    with open(path, "r+b") as f:
        f.truncate(size_bytes)


def test_audiocpp_auto_uses_cpu_when_vram_tight_and_gpu_overrides(fake, side, hub, monkeypatch):
    _resize_parakeet_weight(hub, int(1.2 * 1024**3))
    free = {"mib": 1200}
    seen = {}

    def _probe(**kw):
        seen.update(kw)
        return free["mib"]

    monkeypatch.setattr(
        srv, "select_backend", lambda _b, force_cpu: "cpu" if force_cpu else "vulkan"
    )
    monkeypatch.setattr(srv, "vulkan_amd_device", lambda _b: 1)
    monkeypatch.setattr(audio_device, "stt_target_gpu_free_mib", _probe)
    monkeypatch.setattr(ac_stt, "runtime_runs_on_cpu", lambda: False)

    side.transcribe(wav_bytes(1.0), PARAKEET, "en")
    assert seen["backend"] == "vulkan"
    assert seen["vulkan_device_index"] == 1
    assert seen["binary"]

    # Sticky Auto: even after VRAM frees up, a later device="auto" or None keeps CPU until GPU/unload.
    free["mib"] = 16000
    side.load(PARAKEET, device = "auto")
    side.transcribe(wav_bytes(1.0), PARAKEET, "en")
    assert [s["backend"] for s in fake.starts] == ["cpu"]
    assert side.device == "cpu"
    assert side._gpu_disabled is True
    assert _stt_sidecar_holds_no_vram(side) is True

    side.load(PARAKEET, device = "gpu")
    assert [s["backend"] for s in fake.starts] == ["cpu", "vulkan"]
    assert side.device == "vulkan"
    assert side._gpu_disabled is False

    side.unload()
    assert side._device_preference is None
    assert side._cpu_fallback is False


def test_audiocpp_auto_stays_on_gpu_when_vram_ample(fake, side, hub, monkeypatch):
    _resize_parakeet_weight(hub, int(1.2 * 1024**3))
    monkeypatch.setattr(audio_device, "stt_target_gpu_free_mib", lambda **_kw: 8192)
    monkeypatch.setattr(ac_stt, "runtime_runs_on_cpu", lambda: False)

    side.transcribe(wav_bytes(1.0), PARAKEET, "en")
    assert [s["backend"] for s in fake.starts] == ["cuda"]
    assert side.device == "cuda"


def test_audiocpp_auto_skips_vram_check_for_disk_expert_moe(fake, side, source, monkeypatch):
    monkeypatch.setattr(ac_stt, "offload_options", lambda _model: ["disk_experts", "pin_experts"])
    monkeypatch.setattr(audio_device, "stt_target_gpu_free_mib", lambda **_kw: 100)
    monkeypatch.setattr(ac_stt, "runtime_runs_on_cpu", lambda: False)
    (fake.root / "gpu_fits.txt").write_text("offloaded")

    side.transcribe_path(source, TRANSCRIBE, "en")
    assert [s["backend"] for s in fake.starts] == ["cuda", "cuda"]
    assert side.device == "cuda"


def test_audiocpp_auto_training_flips_mid_probe(fake, side, hub, monkeypatch):
    _resize_parakeet_weight(hub, int(1.2 * 1024**3))
    training = {"active": False}
    monkeypatch.setattr(ac_stt, "_training_active", lambda: training["active"])
    monkeypatch.setattr(ac_stt, "runtime_runs_on_cpu", lambda: False)

    def _probe_then_train(*_args, **_kwargs):
        training["active"] = True
        return False

    monkeypatch.setattr(audio_device, "stt_auto_uses_cpu", _probe_then_train)
    side.load(PARAKEET, device = "auto")
    assert [s["backend"] for s in fake.starts] == ["cpu"]
    assert side._cpu_fallback is False

    training["active"] = False
    cancel_event = threading.Event()

    def _probe_then_cancel(*_args, **_kwargs):
        cancel_event.set()
        return False

    monkeypatch.setattr(audio_device, "stt_auto_uses_cpu", _probe_then_cancel)
    side.unload()
    with pytest.raises(ac_stt.SttLoadCancelledError):
        side.load(PARAKEET, device = "auto", request_cancel_event = cancel_event)
    assert side.is_loading() is False


def test_ggml_auto_adds_no_gpu_when_vram_tight_and_gpu_overrides(tmp_path, monkeypatch):
    model_path = tmp_path / "whisper.bin"
    with open(model_path, "wb") as f:
        f.truncate(1200 * 1024 * 1024)
    monkeypatch.setattr(ggml_stt, "ensure_engine_available", lambda: "/bin/whisper-server")
    monkeypatch.setattr(ggml_stt, "resolve_ggml_model_id", lambda m: m or "small")
    monkeypatch.setattr(ggml_stt, "_supports_request_path", lambda _b: False)
    monkeypatch.setattr(ggml_stt, "_whisper_install_marker", lambda _b: {"backend": "vulkan"})
    monkeypatch.setattr(ggml_stt, "_training_active", lambda: False)
    monkeypatch.setattr(ggml_stt, "adopt_pid", lambda _pid: None)
    monkeypatch.setattr(ggml_stt, "forget_pid", lambda _pid: None)
    monkeypatch.setattr(ggml_stt, "is_process_shutting_down", lambda: False)
    monkeypatch.setattr(ggml_stt, "_whisper_server_child_env", lambda _b: dict(os.environ))
    seen = {}
    free = {"mib": 1200}

    def _probe(**kw):
        seen.update(kw)
        return free["mib"]

    monkeypatch.setattr(audio_device, "stt_target_gpu_free_mib", _probe)

    commands = []

    class _FakeProc:
        pid = 12345

        def poll(self):
            return None

        def terminate(self):
            pass

        def kill(self):
            pass

        def wait(self, timeout = None):
            return 0

    monkeypatch.setattr(
        ggml_stt.subprocess,
        "Popen",
        lambda cmd, **_kw: commands.append(list(cmd)) or _FakeProc(),
    )
    sidecar = ggml_stt.GgmlSttSidecar(keep_alive_seconds = 60.0)
    monkeypatch.setattr(sidecar, "_ensure_model_downloaded", lambda _m: str(model_path))
    monkeypatch.setattr(sidecar, "_wait_for_server", lambda *_a, **_kw: None)
    monkeypatch.setattr(sidecar, "_schedule_idle_unload_locked", lambda: None)

    sidecar.load("small", device = "auto")
    assert seen["backend"] == "vulkan"
    assert seen["binary"] == "/bin/whisper-server"
    assert "--no-gpu" in commands[-1]
    assert sidecar._gpu_disabled is True
    assert sidecar._cpu_fallback is True
    assert _stt_sidecar_holds_no_vram(sidecar) is True

    sidecar.load("small", device = None)
    assert len(commands) == 1

    sidecar.load("small", device = "gpu")
    assert len(commands) == 2
    assert "--no-gpu" not in commands[-1]
    assert sidecar._gpu_disabled is False
    assert sidecar._cpu_fallback is False

    with sidecar._lock:
        sidecar._release_locked()
    assert sidecar._device_preference is None
    assert sidecar._gpu_disabled is None
    assert sidecar._cpu_fallback is False


def test_ggml_auto_training_flips_mid_probe(tmp_path, monkeypatch):
    model_path = tmp_path / "whisper.bin"
    with open(model_path, "wb") as f:
        f.truncate(1200 * 1024 * 1024)
    training = {"active": False}
    monkeypatch.setattr(ggml_stt, "ensure_engine_available", lambda: "/bin/whisper-server")
    monkeypatch.setattr(ggml_stt, "resolve_ggml_model_id", lambda m: m or "small")
    monkeypatch.setattr(ggml_stt, "_supports_request_path", lambda _b: False)
    monkeypatch.setattr(ggml_stt, "_whisper_install_marker", lambda _b: {"backend": "cuda"})
    monkeypatch.setattr(ggml_stt, "_training_active", lambda: training["active"])
    monkeypatch.setattr(ggml_stt, "adopt_pid", lambda _pid: None)
    monkeypatch.setattr(ggml_stt, "forget_pid", lambda _pid: None)
    monkeypatch.setattr(ggml_stt, "is_process_shutting_down", lambda: False)
    monkeypatch.setattr(ggml_stt, "_whisper_server_child_env", lambda _b: dict(os.environ))

    def _probe_then_train(*_args, **_kwargs):
        training["active"] = True
        return False

    monkeypatch.setattr(audio_device, "stt_auto_uses_cpu", _probe_then_train)
    commands = []

    class _FakeProc:
        pid = 12346

        def poll(self):
            return None

        def terminate(self):
            pass

        def kill(self):
            pass

        def wait(self, timeout = None):
            return 0

    monkeypatch.setattr(
        ggml_stt.subprocess,
        "Popen",
        lambda cmd, **_kw: commands.append(list(cmd)) or _FakeProc(),
    )
    sidecar = ggml_stt.GgmlSttSidecar(keep_alive_seconds = 60.0)
    monkeypatch.setattr(sidecar, "_ensure_model_downloaded", lambda _m: str(model_path))
    monkeypatch.setattr(sidecar, "_wait_for_server", lambda *_a, **_kw: None)
    monkeypatch.setattr(sidecar, "_schedule_idle_unload_locked", lambda: None)

    sidecar.load("small", device = "auto")
    assert "--no-gpu" in commands[-1]
    assert sidecar._cpu_fallback is False

    # Mid-probe cancellation raises SttLoadCancelledError and clears loading state.
    training["active"] = False
    cancel_event = threading.Event()

    def _probe_then_cancel(*_args, **_kwargs):
        cancel_event.set()
        return False

    monkeypatch.setattr(audio_device, "stt_auto_uses_cpu", _probe_then_cancel)
    with sidecar._lock:
        sidecar._release_locked()
    with pytest.raises(ggml_stt.SttLoadCancelledError):
        sidecar.load("small", device = "auto", request_cancel_event = cancel_event)
    assert sidecar.is_loading() is False


def test_ggml_markerless_vulkan_detects_backend(tmp_path, monkeypatch):
    model_path = tmp_path / "whisper.bin"
    with open(model_path, "wb") as f:
        f.truncate(1200 * 1024 * 1024)
    monkeypatch.setattr(ggml_stt, "ensure_engine_available", lambda: "/bin/whisper-server")
    monkeypatch.setattr(ggml_stt, "resolve_ggml_model_id", lambda m: m or "small")
    monkeypatch.setattr(ggml_stt, "_supports_request_path", lambda _b: False)
    monkeypatch.setattr(ggml_stt, "_whisper_install_marker", lambda _b: None)
    monkeypatch.setattr(ggml_stt, "_training_active", lambda: False)
    monkeypatch.setattr(ggml_stt, "adopt_pid", lambda _pid: None)
    monkeypatch.setattr(ggml_stt, "forget_pid", lambda _pid: None)
    monkeypatch.setattr(ggml_stt, "is_process_shutting_down", lambda: False)
    monkeypatch.setattr(ggml_stt, "_whisper_server_child_env", lambda _b: dict(os.environ))
    monkeypatch.setattr(
        llama_cpp.LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda _b = None: True)
    )
    seen = {}
    free = {"mib": 1200}

    def _probe(**kw):
        seen.update(kw)
        return free["mib"]

    monkeypatch.setattr(audio_device, "stt_target_gpu_free_mib", _probe)

    class _FakeProc:
        pid = 12347

        def poll(self):
            return None

    monkeypatch.setattr(ggml_stt.subprocess, "Popen", lambda _cmd, **_kw: _FakeProc())
    sidecar = ggml_stt.GgmlSttSidecar(keep_alive_seconds = 60.0)
    monkeypatch.setattr(sidecar, "_ensure_model_downloaded", lambda _m: str(model_path))
    monkeypatch.setattr(sidecar, "_wait_for_server", lambda *_a, **_kw: None)
    monkeypatch.setattr(sidecar, "_schedule_idle_unload_locked", lambda: None)

    sidecar.load("small", device = "auto")
    assert seen["backend"] == "vulkan"
    assert seen["binary"] == "/bin/whisper-server"


def test_mtmd_auto_uses_cpu_when_vram_tight_and_gpu_overrides(tmp_path, monkeypatch):
    model_path = tmp_path / "mtmd.gguf"
    mmproj_path = tmp_path / "mmproj.gguf"
    with open(model_path, "wb") as f:
        f.truncate(900 * 1024 * 1024)
    with open(mmproj_path, "wb") as f:
        f.truncate(300 * 1024 * 1024)
    monkeypatch.setattr(mtmd_stt, "_training_active", lambda: False)
    monkeypatch.setattr(mtmd_stt, "adopt_pid", lambda _pid: None)
    monkeypatch.setattr(mtmd_stt, "is_process_shutting_down", lambda: False)
    monkeypatch.setattr(mtmd_stt, "_reap", lambda _p: None)
    monkeypatch.setattr(mtmd_stt, "_llama_server_child_env", lambda _b: dict(os.environ))
    monkeypatch.setattr(llama_cpp, "_llama_server_api_key_enabled", lambda: False)
    monkeypatch.setattr(
        llama_cpp.LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda _b = None: True)
    )
    seen = {}
    free = {"mib": 1200}

    def _probe(**kw):
        seen.update(kw)
        return free["mib"]

    monkeypatch.setattr(audio_device, "stt_target_gpu_free_mib", _probe)

    commands = []

    class _FakeProc:
        pid = 23456

        def poll(self):
            return None

    monkeypatch.setattr(
        mtmd_stt.subprocess,
        "Popen",
        lambda cmd, **_kw: commands.append(list(cmd)) or _FakeProc(),
    )
    sidecar = mtmd_stt.MtmdSttSidecar(keep_alive_seconds = 60.0)
    monkeypatch.setattr(
        sidecar, "_ensure_model_downloaded", lambda _m: (str(model_path), str(mmproj_path))
    )
    monkeypatch.setattr(sidecar, "_wait_for_server", lambda *_a, **_kw: True)
    monkeypatch.setattr(sidecar, "_read_server_context", lambda *_a, **_kw: 4096)
    monkeypatch.setattr(sidecar, "_schedule_idle_unload_locked", lambda: None)

    sidecar._load_locked(
        "m", "/bin/llama-server", path_revision = 1, device = "auto", context_length = 4096
    )
    assert seen["backend"] == "vulkan"
    assert seen["binary"] == "/bin/llama-server"
    assert commands[-1][commands[-1].index("-ngl") + 1] == "0"
    assert "--no-mmproj-offload" in commands[-1]
    assert sidecar._gpu_disabled is True
    assert sidecar._cpu_fallback is True

    sidecar._load_locked("m", "/bin/llama-server", path_revision = 1, device = None)
    assert len(commands) == 1

    sidecar._load_locked("m", "/bin/llama-server", path_revision = 1, device = "gpu")
    assert len(commands) == 2
    assert commands[-1][commands[-1].index("-ngl") + 1] == "99"
    assert "--no-mmproj-offload" not in commands[-1]
    assert sidecar._gpu_disabled is False
    assert sidecar._cpu_fallback is False

    # auto (fallback) -> cpu -> auto after VRAM frees up must clear _cpu_fallback and return to GPU.
    sidecar._release_locked()
    free["mib"] = 1200
    sidecar._load_locked(
        "m", "/bin/llama-server", path_revision = 1, device = "auto", context_length = 4096
    )
    assert sidecar._cpu_fallback is True
    sidecar._load_locked(
        "m", "/bin/llama-server", path_revision = 1, device = "cpu", context_length = 4096
    )
    assert sidecar._cpu_fallback is False
    free["mib"] = 16000
    sidecar._load_locked(
        "m", "/bin/llama-server", path_revision = 1, device = "auto", context_length = 4096
    )
    assert len(commands) == 4
    assert commands[-1][commands[-1].index("-ngl") + 1] == "99"
    assert sidecar._cpu_fallback is False

    sidecar._release_locked()
    assert sidecar._device_preference is None
    assert sidecar._cpu_fallback is False


def test_mtmd_auto_training_and_cancel_mid_probe(tmp_path, monkeypatch):
    model_path = tmp_path / "mtmd.gguf"
    mmproj_path = tmp_path / "mmproj.gguf"
    with open(model_path, "wb") as f:
        f.truncate(900 * 1024 * 1024)
    with open(mmproj_path, "wb") as f:
        f.truncate(300 * 1024 * 1024)
    training = {"active": False}
    monkeypatch.setattr(mtmd_stt, "_training_active", lambda: training["active"])
    monkeypatch.setattr(mtmd_stt, "adopt_pid", lambda _pid: None)
    monkeypatch.setattr(mtmd_stt, "is_process_shutting_down", lambda: False)
    monkeypatch.setattr(mtmd_stt, "_reap", lambda _p: None)
    monkeypatch.setattr(mtmd_stt, "_llama_server_child_env", lambda _b: dict(os.environ))
    monkeypatch.setattr(llama_cpp, "_llama_server_api_key_enabled", lambda: False)
    monkeypatch.setattr(
        llama_cpp.LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda _b = None: False)
    )

    def _probe_then_train(*_args, **_kwargs):
        training["active"] = True
        return False

    monkeypatch.setattr(audio_device, "stt_auto_uses_cpu", _probe_then_train)
    commands = []

    class _FakeProc:
        pid = 23457

        def poll(self):
            return None

    monkeypatch.setattr(
        mtmd_stt.subprocess,
        "Popen",
        lambda cmd, **_kw: commands.append(list(cmd)) or _FakeProc(),
    )
    sidecar = mtmd_stt.MtmdSttSidecar(keep_alive_seconds = 60.0)
    monkeypatch.setattr(
        sidecar, "_ensure_model_downloaded", lambda _m: (str(model_path), str(mmproj_path))
    )
    monkeypatch.setattr(sidecar, "_wait_for_server", lambda *_a, **_kw: True)
    monkeypatch.setattr(sidecar, "_read_server_context", lambda *_a, **_kw: 4096)
    monkeypatch.setattr(sidecar, "_schedule_idle_unload_locked", lambda: None)

    sidecar._load_locked(
        "m", "/bin/llama-server", path_revision = 1, device = "auto", context_length = 4096
    )
    assert commands[-1][commands[-1].index("-ngl") + 1] == "0"
    assert "--no-mmproj-offload" in commands[-1]
    assert sidecar._cpu_fallback is False
    assert sidecar._loading is False

    training["active"] = False
    cancel_event = threading.Event()

    def _probe_then_cancel(*_args, **_kwargs):
        cancel_event.set()
        return False

    monkeypatch.setattr(audio_device, "stt_auto_uses_cpu", _probe_then_cancel)
    with pytest.raises(mtmd_stt.SttLoadCancelledError):
        sidecar._load_locked(
            "m",
            "/bin/llama-server",
            path_revision = 1,
            device = "auto",
            context_length = 4096,
            request_cancel_event = cancel_event,
        )
    assert sidecar._loading is False


def test_whisper_auto_uses_cpu_when_vram_tight_and_gpu_overrides(tmp_path, monkeypatch):
    weights = tmp_path / "model.safetensors"
    with open(weights, "wb") as f:
        f.truncate(1200 * 1024 * 1024)
    import torch

    monkeypatch.setattr(stt_sidecar.sys, "platform", "linux")
    monkeypatch.setattr(stt_sidecar, "ensure_stt_available", lambda: None)
    monkeypatch.setattr(stt_sidecar, "resolve_model_id", lambda m: m or "small")
    monkeypatch.setattr(stt_sidecar, "_training_active", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "6.2.0")
    seen = {}
    free = {"mib": 1200}

    def _probe(**kw):
        seen.update(kw)
        return free["mib"]

    monkeypatch.setattr(audio_device, "stt_target_gpu_free_mib", _probe)

    sidecar = stt_sidecar.WhisperSttSidecar(keep_alive_seconds = 60.0)
    builds = []
    monkeypatch.setattr(
        sidecar, "_build_model", lambda _p, device, _dtype, _c: builds.append(device) or object()
    )
    monkeypatch.setattr(sidecar, "_release_engine_locked", lambda: True)
    monkeypatch.setattr(sidecar, "_schedule_idle_unload_locked", lambda: None)
    monkeypatch.setattr(
        sidecar,
        "_ensure_model_downloaded",
        lambda _m, use_resident = True: stt_sidecar._CachedSttSnapshot(
            path = None if (sidecar._engine is not None and use_resident) else tmp_path,
            is_multilingual = True,
        ),
    )

    sidecar.load("small", device = "auto")
    assert seen["backend"] == "hip"
    assert builds == ["cpu"]
    assert sidecar._device == "cpu"

    sidecar.load("small", device = None)
    assert builds == ["cpu"]

    sidecar.load("small", device = "gpu")
    assert builds == ["cpu", "cuda"]
    assert sidecar._device == "cuda"


def test_whisper_auto_skips_vram_probe_when_training_darwin_or_cpu_torch(tmp_path, monkeypatch):
    weights = tmp_path / "model.safetensors"
    with open(weights, "wb") as f:
        f.truncate(1200 * 1024 * 1024)
    import torch

    monkeypatch.setattr(stt_sidecar, "ensure_stt_available", lambda: None)
    monkeypatch.setattr(stt_sidecar, "resolve_model_id", lambda m: m or "small")
    monkeypatch.setattr(
        audio_device,
        "stt_auto_uses_cpu",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("probe must be skipped")),
    )

    sidecar = stt_sidecar.WhisperSttSidecar(keep_alive_seconds = 60.0)
    monkeypatch.setattr(sidecar, "_build_model", lambda *_a, **_kw: object())
    monkeypatch.setattr(sidecar, "_release_engine_locked", lambda: True)
    monkeypatch.setattr(sidecar, "_schedule_idle_unload_locked", lambda: None)
    monkeypatch.setattr(
        sidecar,
        "_ensure_model_downloaded",
        lambda _m, use_resident = True: stt_sidecar._CachedSttSnapshot(
            path = tmp_path, is_multilingual = True
        ),
    )

    monkeypatch.setattr(stt_sidecar.sys, "platform", "linux")
    monkeypatch.setattr(stt_sidecar, "_training_active", lambda: True)
    sidecar.load("small", device = "auto")

    sidecar._engine = None
    monkeypatch.setattr(stt_sidecar, "_training_active", lambda: False)
    monkeypatch.setattr(stt_sidecar.sys, "platform", "darwin")
    sidecar.load("small", device = "auto")

    sidecar._engine = None
    monkeypatch.setattr(stt_sidecar.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    sidecar.load("small", device = "auto")
