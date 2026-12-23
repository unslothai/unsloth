# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Focused integration tests for explicit GGUF GPU placement."""

from __future__ import annotations

import dataclasses
import os
import struct
import subprocess
import sys
import threading
import types
from pathlib import Path
from unittest.mock import patch

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)


def _stub_module(name: str, **attrs):
    if name in sys.modules:
        return
    try:
        __import__(name)
        return
    except Exception:
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module


_stub_module("loggers", get_logger = lambda name: __import__("logging").getLogger(name))
_stub_module("structlog", get_logger = lambda *a, **k: __import__("logging").getLogger("stub"))
_stub_module(
    "jwt",
    decode = lambda *a, **k: {},
    ExpiredSignatureError = type("ExpiredSignatureError", (Exception,), {}),
    InvalidTokenError = type("InvalidTokenError", (Exception,), {}),
)
if "httpx" not in sys.modules:
    try:
        import httpx  # noqa: F401
    except Exception:
        module = types.ModuleType("httpx")
        for name in (
            "ConnectError",
            "TimeoutException",
            "ReadTimeout",
            "ReadError",
            "RemoteProtocolError",
            "CloseError",
        ):
            setattr(module, name, type(name, (Exception,), {}))
        module.Timeout = type("Timeout", (), {"__init__": lambda self, *a, **k: None})
        module.Client = type(
            "Client",
            (),
            {
                "__init__": lambda self, **kwargs: None,
                "__enter__": lambda self: self,
                "__exit__": lambda self, *args: None,
            },
        )
        sys.modules["httpx"] = module

from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend, _loader_path_var
import core.inference.llama_cpp as llama_cpp_module

_REAL_POPEN = subprocess.Popen


def _write_gguf(path: Path, architecture: str = "llama") -> Path:
    def string(value: str) -> bytes:
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    metadata = string("general.architecture") + struct.pack("<I", 8) + string(architecture)
    path.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 0, 1) + metadata)
    return path


# Placement reads the host's total RAM (the pinned-host share, #19231). Pin one host so a launch decides the same on a
# 16 GB runner as on a large one; the tests about host RAM set their own after this.
_PINNED_HOST_TOTAL_MIB = 256 * 1024


@pytest.fixture(autouse = True)
def _pinned_host_ram(monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: _PINNED_HOST_TOTAL_MIB)
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_memory_limit_mib", staticmethod(lambda: None))


# iGPU budgets are capped by available host RAM (#24261); pin it so runner RAM can't shift picks.
_PINNED_HOST_AVAILABLE_MIB = 240 * 1024


@pytest.fixture(autouse = True)
def _pinned_host_available_ram(monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend,
        "_available_system_memory_mib",
        staticmethod(lambda: _PINNED_HOST_AVAILABLE_MIB),
    )


def _backend(tmp_path: Path, *, vulkan: bool, memory):
    backend = LlamaCppBackend()
    gguf = _write_gguf(tmp_path / "model.gguf")
    backend._get_gpu_memory = lambda _binary = None, **_kw: list(memory)
    backend._get_gpu_free_memory = lambda _binary = None, **_kw: [
        (index, free) for index, free, _total in memory
    ]
    backend._read_gguf_metadata = lambda _path: None
    backend._can_estimate_kv = lambda: False
    backend._get_gguf_size_bytes = lambda _path: 1024
    backend._mmproj_vram_bytes = lambda _path: 0
    backend._resolve_launch_mmproj_path = lambda **kwargs: None
    backend._apu_ram_shortfall_message = lambda *args, **kwargs: None
    # Host-RAM preflight off by default; the tests about it restore the real one.
    backend._launch_host_shortfall_message = lambda *args, **kwargs: None
    backend._amd_apu_wants_unified_memory = lambda *args, **kwargs: False
    backend._find_llama_server_binary = lambda include_denied = False: "/fake/llama-server"
    backend._is_vulkan_backend = lambda _binary = None: vulkan
    backend._wait_for_health = lambda timeout, **_kw: True
    backend._detect_audio_type_strict = lambda: None
    backend._apply_detected_audio = lambda _detected: True
    backend._record_server_pid = lambda _pid: None
    backend._clear_server_pid = lambda: None
    return backend, gguf


# Synthetic compute buffer per micro-batch token: a fixed base plus a cost per slot past the first.
SLOT_COMPUTE_BASE_BYTES_PER_TOKEN = 92 * 1024
SLOT_COMPUTE_EXTRA_SLOT_BYTES_PER_TOKEN = 1116 * 1024


def _install_slot_scaled_compute(backend):
    """Use a synthetic per-slot cost to exercise slot reduction on dense fixtures."""

    def compute(
        *,
        n_ubatch = None,
        n_parallel = 1,
        **_kwargs,
    ):
        ub = max(1, int(backend._DEFAULT_N_UBATCH if n_ubatch is None else n_ubatch))
        extra_slots = max(0, int(n_parallel) - 1)
        return ub * (
            SLOT_COMPUTE_BASE_BYTES_PER_TOKEN
            + extra_slots * SLOT_COMPUTE_EXTRA_SLOT_BYTES_PER_TOKEN
        )

    backend._estimate_compute_buffer_bytes = compute
    return backend


def _backend_non_vulkan(
    *args,
    vulkan = False,
    **kwargs,
):
    """_backend on a non-vulkan host."""
    return _backend(*args, vulkan = vulkan, **kwargs)


def _launch(
    backend,
    gguf,
    model_identifier = "test",
    **load_kwargs,
):
    captured = {}

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return _REAL_POPEN(cmd, **kwargs)
        captured["cmd"] = list(cmd)
        captured["env"] = kwargs.get("env") or dict(os.environ)
        return type(
            "Process",
            (),
            {
                "pid": 2**31 - 1,
                "stdout": (),
                "poll": lambda self: None,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: 0,
                "kill": lambda self: None,
            },
        )()

    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        assert backend.load_model(
            GgufLoadIntent(
                gguf_path = str(gguf),
                model_identifier = model_identifier,
                **load_kwargs,
            )
        )
    return captured


def _launch_auto_8k(
    *args,
    n_ctx = 8192,
    speculative_type = "auto",
    **kwargs,
):
    """Passing n_ctx = 0 means Auto context; the 8192 named here is only the cap target, not a request."""
    return _launch(*args, n_ctx = n_ctx, speculative_type = speculative_type, **kwargs)


def _launch_auto_spec(
    *args,
    n_ctx = 4096,
    n_parallel = 4,
    speculative_type = "auto",
    **kwargs,
):
    """_launch with the 4k/4-slot auto-speculative load the placement cases share."""
    return _launch(
        *args, n_ctx = n_ctx, n_parallel = n_parallel, speculative_type = speculative_type, **kwargs
    )


def _launch_warns(backend, gguf, **load_kwargs):
    """A spilling load launches with a warning rather than raising, so assert the advisory itself."""
    captured = _launch(backend, gguf, **load_kwargs)
    assert "does not fit in GPU memory" in (backend.last_load_warning or "")
    return captured


def test_vulkan_selection_uses_ordinals_and_owns_device_flags(tmp_path):
    backend, gguf = _backend(
        tmp_path,
        vulkan = True,
        memory = [(0, 10_000, 16_000), (1, 8_000, 16_000)],
    )
    backend._select_gpus = lambda *args, **kwargs: ([1], False)

    result = _launch(
        backend,
        gguf,
        gpu_ids = [0, 1],
        extra_args = ["--device", "Vulkan0", "--main-gpu", "0", "--top-k", "5"],
    )

    cmd = result["cmd"]
    assert cmd[cmd.index("--device") + 1] == "Vulkan1"
    assert cmd.count("--device") == 1
    assert "--main-gpu" not in cmd
    assert cmd[cmd.index("--top-k") + 1] == "5"
    assert backend.requested_gpu_ids == [0, 1]
    assert backend.gpu_ids == [1]


@pytest.mark.parametrize(
    "gpu_ids,extra_args,expected_draft,user_device_survives",
    [
        (None, None, "Vulkan1", False),
        (None, ["--device", "Vulkan1", "-dev=Vulkan0"], "Vulkan0", True),
        ([1], ["--device", "Vulkan1", "-dev=Vulkan0"], "Vulkan1", False),
    ],
)
def test_vulkan_fit_and_mtp_drafter_follow_placement_owner(
    tmp_path, gpu_ids, extra_args, expected_draft, user_device_survives
):
    backend, gguf = _backend(
        tmp_path,
        vulkan = True,
        memory = [(0, 24_000, 0), (1, 8_000, 16_000)],
    )
    planned = []

    def fallback(_model_size, gpus, *args, **kwargs):
        planned.append(list(gpus))
        return None, True

    backend._select_gpus = fallback
    backend.probe_server_capabilities = lambda _binary = None: {
        "mtp_token": "draft-mtp",
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    backend._resolve_launch_mtp_path = lambda **_kwargs: "/fake/mtp.gguf"
    result = _launch(
        backend,
        gguf,
        mtp_draft_path = "/fake/mtp.gguf",
        speculative_type = "mtp",
        gpu_ids = gpu_ids,
        extra_args = extra_args,
    )

    assert planned
    assert all(gpus == [(1, 8_000)] for gpus in planned)
    cmd = result["cmd"]
    assert cmd[cmd.index("--device") + 1] == "Vulkan1"
    assert cmd[cmd.index("--spec-draft-device") + 1] == expected_draft
    assert ("-dev=Vulkan0" in cmd) is user_device_survives


@pytest.mark.parametrize("use_fit", [False, True])
def test_dspark_composed_argv_respects_placement_fit_decision(tmp_path, use_fit):
    backend, gguf = _backend_non_vulkan(tmp_path, memory = [(0, 24_000, 24_000)])
    sidecar = tmp_path / "dspark-model-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    backend._select_gpus = lambda *args, **kwargs: (None, True) if use_fit else ([0], False)
    backend.probe_server_capabilities = lambda _binary = None: {
        "supports_dspark": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }

    result = _launch(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        speculative_type = "dspark",
    )

    cmd = result["cmd"]
    assert cmd.count("--fit") == 1
    assert cmd[cmd.index("--fit") + 1] == ("on" if use_fit else "off")
    # --fit on only skips the sidecar's memory reserve; it still loads the drafter.
    assert cmd[cmd.index("--model-draft") + 1] == str(sidecar)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_dspark_keeps_a_user_fit_flag(tmp_path):
    """The sidecar loads under either --fit value, so Unsloth must not rewrite a user's --fit."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 24_000, 24_000)])
    sidecar = tmp_path / "dspark-model-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    backend._select_gpus = lambda *args, **kwargs: ([0], False)
    backend.probe_server_capabilities = lambda _binary = None: {
        "supports_dspark": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }

    result = _launch(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        speculative_type = "dspark",
        extra_args = ["--fit", "on", "--top-k", "5"],
        gpu_ids = [0],
    )

    cmd = result["cmd"]
    assert cmd[len(cmd) - 1 - cmd[::-1].index("--fit") + 1] == "on"
    assert cmd[cmd.index("--top-k") + 1] == "5"
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"


def test_pass_through_dspark_loads_under_an_auto_fit_placement(tmp_path):
    """Manual + Auto layers emits --fit on; a user --spec-type returns early and nothing rewrites
    the placement; llama.cpp only skips the sidecar reserve under --fit, still loads it."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 24_000, 24_000)])
    sidecar = tmp_path / "dspark-model-Q8_0.gguf"
    sidecar.write_bytes(b"draft")

    result = _launch(
        backend,
        gguf,
        gpu_memory_mode = "manual",
        gpu_layers = -1,
        extra_args = ["--spec-type", "draft-dspark", "--model-draft", str(sidecar)],
    )

    cmd = result["cmd"]
    assert cmd.count("--fit") == 1
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"


def test_cuda_selection_uses_visibility_and_removes_environment_placement(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_DEVICE", "CUDA0")
    monkeypatch.setenv("LLAMA_ARG_MAIN_GPU", "0")
    backend, gguf = _backend_non_vulkan(
        tmp_path,
        memory = [(0, 10_000, 16_000), (1, 8_000, 16_000)],
    )
    backend._select_gpus = lambda *args, **kwargs: ([1], False)

    result = _launch(backend, gguf, gpu_ids = [1])

    assert result["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert "LLAMA_ARG_DEVICE" not in result["env"]
    assert "LLAMA_ARG_MAIN_GPU" not in result["env"]


def test_backend_detection_accepts_versioned_vulkan_soname(tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    prefix = "" if sys.platform == "win32" else "lib"
    extension = "dll" if sys.platform == "win32" else "so"
    (lib_dir / f"{prefix}ggml-vulkan.{extension}.0").write_bytes(b"x")

    with patch("core.inference.llama_cpp._llama_lib_dir", return_value = lib_dir):
        assert LlamaCppBackend._is_vulkan_backend(str(binary)) is True
        assert LlamaCppBackend._backend_lacks_gpu_lib(str(binary)) is False


def test_cpu_only_detection_requires_a_proven_split_library_layout(tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    prefix = "" if sys.platform == "win32" else "lib"
    extension = "dll" if sys.platform == "win32" else "so"
    (lib_dir / f"{prefix}ggml-cpu.{extension}").write_bytes(b"x")

    with patch("core.inference.llama_cpp._llama_lib_dir", return_value = lib_dir):
        assert LlamaCppBackend._backend_lacks_gpu_lib(str(binary)) is True

    (lib_dir / f"{prefix}ggml-vulkan.{extension}").write_bytes(b"x")
    with patch("core.inference.llama_cpp._llama_lib_dir", return_value = lib_dir):
        assert LlamaCppBackend._backend_lacks_gpu_lib(str(binary)) is False


def test_diffusion_does_not_reinterpret_vulkan_ordinals(tmp_path):
    gguf = _write_gguf(tmp_path / "diffusion.gguf", "diffusion-gemma")
    backend = LlamaCppBackend()
    backend._find_llama_server_binary = lambda include_denied = False: "/fake/llama-server"
    backend._is_vulkan_backend = lambda _binary = None: True
    backend._get_gpu_memory = lambda _binary = None, **_kw: [(1, 8_000, 8_000)]
    backend._download_gguf = lambda **kwargs: str(gguf)
    backend._read_gguf_metadata = lambda _path: setattr(backend, "_is_diffusion", True)
    backend._start_diffusion_server = lambda **kwargs: pytest.fail(
        "Vulkan ordinal reached the CUDA diffusion runner"
    )

    with pytest.raises(ValueError, match = "no defined mapping"):
        backend.load_model(
            GgufLoadIntent(
                hf_repo = "renamed/model",
                hf_variant = "Q4_K_M",
                model_identifier = "renamed/model",
                speculative_type = "off",
                gpu_ids = [1],
            )
        )


def _hybrid_mtp_backend(
    tmp_path: Path,
    *,
    partial_offload: bool,
    memory = None,
):
    backend, gguf = _backend_non_vulkan(
        tmp_path,
        memory = [(0, 12 * 1024, 12 * 1024)] if memory is None else memory,
    )

    def read_metadata(_path):
        backend._nextn_predict_layers = 1
        backend._n_layers = 65
        backend._n_kv_heads = 4
        backend._n_heads = 24
        backend._embedding_length = 5120
        backend._kv_key_length = 256
        backend._kv_value_length = 256
        backend._full_attention_interval = 4
        backend._ssm_inner_size = 6144
        backend._ssm_state_size = 128
        backend._ssm_group_count = 16
        backend._ssm_conv_kernel = 4

    backend._read_gguf_metadata = read_metadata
    placement = (None, True) if partial_offload else ([0], False)
    backend._select_gpus = lambda *args, **kwargs: placement
    backend._select_gpus_split_aware = lambda *args, **kwargs: placement
    backend.probe_server_capabilities = lambda _binary = None: {
        "mtp_token": "draft-mtp",
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    return backend, gguf


def test_auto_disables_embedded_hybrid_mtp_under_partial_offload(tmp_path):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = True)

    result = _launch_auto_spec(backend, gguf)

    cmd = result["cmd"]
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert "draft-mtp" not in cmd
    assert "ngram-mod" not in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "none"
    assert backend.spec_fallback_reason == "mtp_partial_offload"


def test_forced_embedded_hybrid_mtp_survives_partial_offload(tmp_path):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = True)

    result = _launch_auto_spec(backend, gguf, speculative_type = "mtp")

    cmd = result["cmd"]
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert backend.spec_fallback_reason is None


def test_auto_keeps_embedded_hybrid_mtp_when_fully_offloaded(tmp_path):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = False)

    result = _launch_auto_spec(backend, gguf)

    cmd = result["cmd"]
    assert cmd[cmd.index("--fit") + 1] == "off"
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert backend.spec_fallback_reason is None


def test_auto_disables_embedded_hybrid_mtp_with_manual_partial_layers(tmp_path):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = False)

    result = _launch_auto_spec(backend, gguf, gpu_memory_mode = "manual", gpu_layers = 42)

    cmd = result["cmd"]
    assert cmd[cmd.index("--gpu-layers") + 1] == "42"
    assert cmd[cmd.index("--fit") + 1] == "off"
    assert cmd[cmd.index("--spec-type") + 1] == "none"
    assert backend.spec_fallback_reason == "mtp_partial_offload"


@pytest.mark.parametrize("gpu_layers", [0, 66])
def test_auto_keeps_embedded_hybrid_mtp_without_manual_partial_layers(tmp_path, gpu_layers):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = False)

    result = _launch_auto_spec(backend, gguf, gpu_memory_mode = "manual", gpu_layers = gpu_layers)

    cmd = result["cmd"]
    assert cmd[cmd.index("--gpu-layers") + 1] == str(gpu_layers)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert backend.spec_fallback_reason is None


def test_auto_keeps_embedded_hybrid_mtp_without_a_gpu(tmp_path):
    # No GPU probed: nothing to partially offload and rollback copies cost no VRAM.
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = True, memory = [])

    result = _launch_auto_spec(backend, gguf)

    cmd = result["cmd"]
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert "draft-mtp" in cmd[cmd.index("--spec-type") + 1]
    assert backend.spec_fallback_reason is None


def test_auto_keeps_embedded_hybrid_mtp_when_the_device_selection_is_cpu(tmp_path):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = True)

    result = _launch_auto_spec(backend, gguf, extra_args = ["--device", "none"])

    cmd = result["cmd"]
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert "draft-mtp" in cmd[cmd.index("--spec-type") + 1]
    assert backend.spec_fallback_reason is None


def test_a_hand_pinned_device_is_gpu_evidence_when_the_probe_found_none(tmp_path):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = True, memory = [])

    result = _launch_auto_spec(
        backend,
        gguf,
        extra_args = ["--device", "Vulkan0", "--gpu-layers", "42"],
    )

    cmd = result["cmd"]
    assert cmd[cmd.index("--device") + 1] == "Vulkan0"
    assert cmd[cmd.index("--spec-type") + 1] == "none"
    assert backend.spec_fallback_reason == "mtp_partial_offload"


def test_partial_offload_stand_down_records_the_draft_depth_it_decided_at(tmp_path):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = True)

    result = _launch_auto_spec(backend, gguf, spec_draft_n_max = 3)

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "none"
    assert backend.spec_fallback_reason == "mtp_partial_offload"
    # Nothing drafts, but the depth priced the partial placement, so it is recorded for reloads.
    assert "--spec-draft-n-max" not in cmd
    assert backend.spec_draft_n_max == 3


def test_manual_auto_layers_is_not_evidence_of_partial_offload(tmp_path):
    # Manual mode empties the probed GPU set, so its --fit on is the start value, not a finding.
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = True)

    result = _launch_auto_spec(backend, gguf, gpu_memory_mode = "manual", gpu_layers = -1)

    cmd = result["cmd"]
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert "draft-mtp" in cmd[cmd.index("--spec-type") + 1]
    assert backend.spec_fallback_reason is None


def test_manual_auto_layers_still_reads_a_pass_through_layer_count(tmp_path):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = True)

    result = _launch_auto_spec(
        backend,
        gguf,
        gpu_memory_mode = "manual",
        gpu_layers = -1,
        extra_args = ["--gpu-layers", "42"],
    )

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "none"
    assert backend.spec_fallback_reason == "mtp_partial_offload"


def test_auto_disables_embedded_hybrid_mtp_for_final_partial_layer_override(tmp_path):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = False)

    result = _launch_auto_spec(backend, gguf, extra_args = ["--gpu-layers", "42"])

    cmd = result["cmd"]
    assert cmd[-2:] == ["--gpu-layers", "42"]
    assert cmd[cmd.index("--spec-type") + 1] == "none"
    assert backend.spec_fallback_reason == "mtp_partial_offload"


def test_auto_reports_the_binary_not_the_placement_when_the_build_lacks_mtp(tmp_path):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = True)
    backend.probe_server_capabilities = lambda _binary = None: {
        "mtp_token": None,
        "mtp_probe_inconclusive": False,
        "supports_ngram_mod": False,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }

    result = _launch_auto_spec(backend, gguf)

    cmd = result["cmd"]
    assert "--spec-type" not in cmd
    assert "--spec-default" in cmd
    assert backend.spec_fallback_reason == "binary_no_mtp"


def test_auto_classifies_placement_on_the_device_flags_the_child_gets(tmp_path):
    # gpu_ids owns placement, so the stale --device none is stripped before classification.
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = True)

    result = _launch_auto_spec(backend, gguf, gpu_ids = [0], extra_args = ["--device", "none"])

    cmd = result["cmd"]
    assert "--device" not in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "none"
    assert backend.spec_fallback_reason == "mtp_partial_offload"


_DFLASH_CUDA_DEPTH = llama_cpp_module._DFLASH_DRAFT_N_MAX_RESIDENT["cuda"]


def _hybrid_reserve_backend(tmp_path: Path, *, caps = None):
    """Hybrid Mamba on a 24 GB card, with only target rollback state affecting MTP cost."""
    gb = 1024**3
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 24_576, 24_576)])
    sidecar = tmp_path / "dflash-model-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    backend._get_gguf_size_bytes = lambda path: 0 if str(path) == str(sidecar) else 8 * gb
    backend._can_estimate_kv = lambda: True
    backend._compute_buffer_ctx_bytes = lambda *args, **kwargs: 0
    backend._estimate_compute_buffer_bytes = lambda **kwargs: 1
    backend._mtp_draft_kv_bytes = lambda *args, **kwargs: 0
    backend._mtp_draft_compute_bytes = lambda *args, **kwargs: 0
    backend._select_gpus = lambda *args, **kwargs: ([0], False)
    backend._select_gpus_split_aware = lambda *args, **kwargs: ([0], False)

    def read_metadata(_path):
        backend._nextn_predict_layers = 1
        backend._n_layers = 65
        backend._n_kv_heads = 4
        backend._n_heads = 24
        backend._embedding_length = 5120
        backend._kv_key_length = 256
        backend._kv_value_length = 256
        backend._full_attention_interval = 4
        backend._ssm_inner_size = 6144
        backend._ssm_state_size = 128
        backend._ssm_group_count = 16
        backend._ssm_conv_kernel = 4

    backend._read_gguf_metadata = read_metadata
    backend.probe_server_capabilities = lambda _binary = None: (
        caps
        or {
            "mtp_token": "draft-mtp",
            "supports_dflash": True,
            "supports_ngram_mod": True,
            "spec_draft_n_max_flag": "--spec-draft-n-max",
            # Or the launch clamps the four slots to one and shrinks the per-slot state.
            "supports_kv_unified": True,
        }
    )
    return backend, gguf, sidecar


def _recorded_mtp_reserve(backend, gguf, **load_kwargs):
    """The bytes the fit was asked to hold back for speculation."""
    charged, _fns = _recorded_mtp_reserve_and_callbacks(backend, gguf, **load_kwargs)
    return charged


def _recorded_mtp_reserve_std(
    *args,
    extra_args = ["--spec-type", "draft-mtp"],
    n_ctx = 8192,
    n_parallel = 4,
    speculative_type = "auto",
    **kwargs,
):
    """_recorded_mtp_reserve for the forced draft-mtp 8k/4-slot load."""
    return _recorded_mtp_reserve(
        *args,
        extra_args = extra_args,
        n_ctx = n_ctx,
        n_parallel = n_parallel,
        speculative_type = speculative_type,
        **kwargs,
    )


def _recorded_mtp_reserve_and_callbacks(backend, gguf, **load_kwargs):
    """The reserve the fit saw, plus the callback objects it was handed."""
    charged = []
    callbacks = []
    _fit = backend._fit_context_to_vram

    def recording_fit(requested, *args, **kwargs):
        fn = kwargs.get("mtp_overhead_fn")
        callbacks.append(fn)
        charged.append(0 if fn is None else int(fn(requested) or 0))
        return _fit(requested, *args, **kwargs)

    backend._fit_context_to_vram = recording_fit
    _launch(backend, gguf, **load_kwargs)
    assert charged, "the fit never ran, so this proves nothing"
    return charged, callbacks


def test_a_cpu_pinned_drafter_still_pays_the_hybrid_target_rollback(tmp_path):
    # -ngld 0 offloads only the drafter; rollback snapshots and verify rows stay on the GPU.
    backend, gguf, sidecar = _hybrid_reserve_backend(tmp_path)
    # DFlash prices its own default depth on discrete CUDA (test_dflash_draft_n_max.py).
    backend._mtp_draft_gpu_backend = lambda binary = None: "cuda"
    depth = _DFLASH_CUDA_DEPTH

    charged = _recorded_mtp_reserve_std(
        backend,
        gguf,
        dflash_draft_path = str(sidecar),
        speculative_type = "dflash",
        extra_args = ["--spec-draft-ngl", "0"],
    )

    rollback = backend._mamba_recurrent_state_bytes(n_parallel = 4) * depth
    assert rollback > 0
    assert set(charged) == {rollback + backend._spec_verify_rows_bytes(4, depth)}


def test_the_cpu_drafter_reserve_still_reprices_per_slot_candidate(tmp_path):
    # A callback without _np / _n_ubatch raises TypeError, silently swallowed into --fit on.
    backend, gguf, sidecar = _hybrid_reserve_backend(tmp_path)
    backend._mtp_draft_gpu_backend = lambda binary = None: "cuda"
    depth = _DFLASH_CUDA_DEPTH

    _charged, callbacks = _recorded_mtp_reserve_and_callbacks(
        backend,
        gguf,
        dflash_draft_path = str(sidecar),
        speculative_type = "dflash",
        n_ctx = 8192,
        n_parallel = 4,
        extra_args = ["--spec-draft-ngl", "0"],
    )

    fn = callbacks[0]
    assert fn is not None
    for slots in (1, 2, 4):
        assert fn(8192, _np = slots, _n_ubatch = 512) == (
            backend._mamba_recurrent_state_bytes(n_parallel = slots) * depth
            + backend._spec_verify_rows_bytes(slots, depth)
        )
    assert fn(2048, _np = 4, _n_ubatch = 512) == fn(131072, _np = 4, _n_ubatch = 512)


@pytest.mark.parametrize(
    ("spec_type", "pays_rollback"),
    [("draft-dflash", True), ("draft-eagle3", True), ("draft-simple", False)],
)
def test_a_pass_through_drafter_pays_the_rollback_its_type_calls_for(
    tmp_path, spec_type, pays_rollback
):
    # need_n_rs_seq lists every draft type except draft-simple.
    backend, gguf, sidecar = _hybrid_reserve_backend(tmp_path)

    charged = _recorded_mtp_reserve(
        backend,
        gguf,
        speculative_type = "auto",
        n_ctx = 8192,
        n_parallel = 4,
        extra_args = [
            "--spec-type",
            spec_type,
            "--model-draft",
            str(sidecar),
            "--spec-draft-n-max",
            "2",
        ],
    )

    rollback = backend._mamba_recurrent_state_bytes(n_parallel = 4) * 2
    assert rollback > 0
    assert set(charged) == {rollback if pays_rollback else 0}


@pytest.mark.parametrize("requested_depth", [None, 2])
def test_a_pass_through_spec_block_budgets_the_depth_the_build_defaults_to(
    tmp_path, requested_depth, monkeypatch
):
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    # Extras own the spec block, so no --spec-draft-n-max is emitted: the build default runs.
    backend, gguf, _sidecar = _hybrid_reserve_backend(
        tmp_path,
        caps = {
            "mtp_token": "draft-mtp",
            "supports_ngram_mod": True,
            "spec_draft_n_max_flag": "--spec-draft-n-max",
            "spec_draft_n_max_default": 16,
            "supports_kv_unified": True,
        },
    )
    charged = _recorded_mtp_reserve_std(backend, gguf, spec_draft_n_max = requested_depth)

    base = backend._mamba_recurrent_state_bytes(n_parallel = 4)
    assert base > 0
    assert set(charged) == {16 * base}


def test_a_legacy_build_inherits_its_own_draft_depth_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    # Legacy builds spell it --draft-max / LLAMA_ARG_DRAFT_MAX.
    backend, gguf, _sidecar = _hybrid_reserve_backend(
        tmp_path,
        caps = {
            "mtp_token": "draft-mtp",
            "supports_ngram_mod": True,
            "spec_draft_n_max_flag": "--draft-max",
            "spec_draft_n_max_default": 8,
            "supports_kv_unified": True,
        },
    )
    monkeypatch.setenv("LLAMA_ARG_DRAFT_MAX", "32")

    charged = _recorded_mtp_reserve_std(backend, gguf)

    base = backend._mamba_recurrent_state_bytes(n_parallel = 4)
    assert base > 0
    assert set(charged) == {32 * base}


def test_a_post_rename_build_ignores_the_legacy_depth_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    backend, gguf, _sidecar = _hybrid_reserve_backend(
        tmp_path,
        caps = {
            "mtp_token": "draft-mtp",
            "supports_ngram_mod": True,
            "spec_draft_n_max_flag": "--spec-draft-n-max",
            "spec_draft_n_max_default": 16,
            "supports_kv_unified": True,
        },
    )
    monkeypatch.delenv("LLAMA_ARG_SPEC_DRAFT_N_MAX", raising = False)
    monkeypatch.setenv("LLAMA_ARG_DRAFT_MAX", "32")

    charged = _recorded_mtp_reserve_std(backend, gguf)

    base = backend._mamba_recurrent_state_bytes(n_parallel = 4)
    assert base > 0
    assert set(charged) == {16 * base}


def test_an_unreadable_help_budgets_the_deepest_shipped_draft_depth(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MTP_ROLLBACK_RESERVE", "on")
    backend, gguf, _sidecar = _hybrid_reserve_backend(
        tmp_path,
        caps = {
            "mtp_token": "draft-mtp",
            "supports_ngram_mod": True,
            "spec_draft_n_max_flag": "--spec-draft-n-max",
            "supports_kv_unified": True,
        },
    )

    charged = _recorded_mtp_reserve_std(backend, gguf)

    base = backend._mamba_recurrent_state_bytes(n_parallel = 4)
    assert base > 0
    assert set(charged) == {LlamaCppBackend._UNKNOWN_SPEC_DRAFT_N_MAX * base}


def test_an_explicit_pin_the_probe_cannot_see_is_not_a_partial_verdict(tmp_path):
    # Planner branches need a non-empty probe, so this --fit on is the default, not a finding.
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = True, memory = [])

    result = _launch_auto_spec(backend, gguf, gpu_ids = [0])

    cmd = result["cmd"]
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert backend.spec_fallback_reason != "mtp_partial_offload"


def test_an_unseen_pin_with_a_concrete_layer_count_still_stands_down(tmp_path):
    backend, gguf = _hybrid_mtp_backend(tmp_path, partial_offload = True, memory = [])

    result = _launch_auto_spec(backend, gguf, gpu_ids = [0], extra_args = ["--gpu-layers", "42"])

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "none"
    assert backend.spec_fallback_reason == "mtp_partial_offload"


def _tight_vram_backend(tmp_path: Path, *, drafter_gb: float):
    """Stubs the fit terms so only the drafter's reserve decides whether it clears the pin budget."""
    gb = 1024**3
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 24_576, 24_576)])
    sidecar = tmp_path / "dspark-model-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    backend._get_gguf_size_bytes = lambda path: (
        int(drafter_gb * gb) if str(path) == str(sidecar) else 16 * gb
    )
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda *args, **kwargs: 1 * gb
    backend._compute_buffer_ctx_bytes = lambda *args, **kwargs: 0
    # Positive, or the fit swaps in its 5 GB flat reserve.
    backend._estimate_compute_buffer_bytes = lambda **kwargs: 1
    backend._mtp_draft_kv_bytes = lambda *args, **kwargs: 0
    backend._estimate_mtp_overhead_bytes = lambda *args, **kwargs: int(drafter_gb * gb)
    backend._fit_context_to_vram = lambda requested, *args, **kwargs: requested
    backend._select_gpus = lambda *args, **kwargs: ([0], False)
    backend._select_gpus_split_aware = lambda *args, **kwargs: ([0], False)
    backend.probe_server_capabilities = lambda _binary = None: {
        "supports_dspark": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    return backend, gguf, sidecar


def _tight_embedded_mtp_backend(tmp_path: Path, monkeypatch, *, architecture: str, floor: int):
    """Embedded MLA head (8 GB at 8192) that misses the 24 GB card at 8192 and fits at half."""
    gb = 1024**3
    backend, gguf, _sidecar = _tight_vram_backend(tmp_path, drafter_gb = 0.0)

    def read_metadata(_path):
        backend._nextn_predict_layers = 1
        backend._kv_lora_rank = 512
        backend._architecture = architecture
        backend._context_length = 8192

    backend._read_gguf_metadata = read_metadata
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, *args, **kwargs: int(8 * gb * n_ctx / 8192)
    backend._fit_context_to_vram = lambda requested, *args, mtp_engaged = False, **kwargs: (
        requested // 2 if mtp_engaged else requested
    )
    backend.probe_server_capabilities = lambda _binary = None: {
        "mtp_token": "draft-mtp",
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    monkeypatch.setattr(llama_cpp_module, "_FAST_MTP_MIN_CTX", floor)
    return backend, gguf


def test_auto_shrinks_context_to_keep_a_fast_mla_mtp_head(tmp_path, monkeypatch):
    """Auto pays context for a NextN-only head instead of dropping it."""
    backend, gguf = _tight_embedded_mtp_backend(
        tmp_path, monkeypatch, architecture = "glm5-next", floor = 4096
    )

    result = _launch_auto_8k(backend, gguf, n_ctx = 0)

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert cmd[cmd.index("-c") + 1] == "4096"
    assert backend.spec_fallback_reason != "drafter_no_vram"


@pytest.mark.parametrize(
    "architecture, floor",
    [
        ("glm5-next", 8192),  # the context that keeps the head is below the floor
        ("deepseek2", 4096),  # not a NextN-only head: the usual drop
    ],
)
def test_auto_still_drops_mla_mtp_past_the_floor_or_off_the_list(
    tmp_path, monkeypatch, architecture, floor
):
    backend, gguf = _tight_embedded_mtp_backend(
        tmp_path, monkeypatch, architecture = architecture, floor = floor
    )
    monkeypatch.setenv("UNSLOTH_MLA_MTP_ENABLED", "1")

    result = _launch_auto_8k(backend, gguf, n_ctx = 0)

    cmd = result["cmd"]
    assert "draft-mtp" not in cmd
    assert cmd[cmd.index("-c") + 1] == "8192"
    assert backend.spec_fallback_reason == "drafter_no_vram"


@pytest.mark.parametrize("floor, kept", [(4096, True), (8192, False)])
def test_a_dspark_sidecar_on_a_fast_mla_target_pays_context_down_to_the_floor(
    tmp_path, monkeypatch, floor, kept
):
    backend, gguf = _tight_embedded_mtp_backend(
        tmp_path, monkeypatch, architecture = "glm5-next", floor = floor
    )
    sidecar = tmp_path / "dspark-model-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    caps = backend.probe_server_capabilities()
    backend.probe_server_capabilities = lambda _binary = None: {**caps, "supports_dspark": True}

    result = _launch_auto_8k(backend, gguf, n_ctx = 0, dspark_draft_path = str(sidecar))

    cmd = result["cmd"]
    if kept:
        assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
        assert cmd[cmd.index("-c") + 1] == "4096"
        assert backend.spec_fallback_reason != "drafter_no_vram"
    else:
        assert "draft-dspark" not in cmd and "draft-mtp" not in cmd
        assert cmd[cmd.index("-c") + 1] == "8192"
        assert backend.spec_fallback_reason == "drafter_no_vram"


def test_auto_drops_the_drafter_when_only_the_target_fits(tmp_path):
    """Auto drops a drafter that does not fit rather than shrinking the context or offloading with --fit."""
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 12.0)

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar))

    cmd = result["cmd"]
    assert "--model-draft" not in cmd
    assert "draft-dspark" not in cmd
    assert cmd[cmd.index("-c") + 1] == "8192"
    assert backend.spec_fallback_reason == "drafter_no_vram"
    # Names the resolved drafter, and keeps its path so a repeat Apply dedupes.
    assert backend.spec_drafter_kind == "dspark"
    assert backend.mtp_draft_path == str(sidecar)


def _per_slot_mtp_backend(tmp_path: Path, *, gb_per_slot: float):
    """The tight card with an embedded head whose reserve is all per-slot state."""
    gb = 1024**3
    backend, gguf, _sidecar = _tight_vram_backend(tmp_path, drafter_gb = 0.0)

    def read_metadata(_path):
        backend._nextn_predict_layers = 1
        backend._context_length = 8192

    backend._read_gguf_metadata = read_metadata
    backend._estimate_mtp_overhead_bytes = (
        lambda n_ctx, *args, _np = None, n_parallel = None, **kwargs: int(
            gb_per_slot * gb * int(_np or n_parallel or 1)
        )
    )
    backend.probe_server_capabilities = lambda _binary = None: {
        "mtp_token": "draft-mtp",
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
        "supports_kv_unified": True,
    }
    return backend, gguf


def _launch_default_slots(
    backend,
    gguf,
    *,
    n_parallel = 4,
    **kwargs,
):
    return _launch_auto_8k(
        backend, gguf, n_ctx = 0, n_parallel = n_parallel, n_parallel_from_default = True, **kwargs
    )


def _launched(result, flag: str) -> Optional[str]:
    cmd = result["cmd"]
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


@pytest.mark.parametrize("gb_per_slot, slots", [(1.5, "3"), (2.0, "2"), (5.0, "1")])
def test_auto_drops_serving_slots_before_the_drafter(tmp_path, gb_per_slot, slots):
    """#8872: the largest slot count that holds the drafter at the same context."""
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = gb_per_slot)

    result = _launch_default_slots(backend, gguf)

    assert _launched(result, "--spec-type") == "draft-mtp"
    assert _launched(result, "--parallel") == slots
    assert _launched(result, "-c") == "8192"
    assert backend.spec_fallback_reason is None


@pytest.mark.parametrize("n_parallel", [4, 1])
def test_auto_drops_the_drafter_when_one_slot_cannot_hold_it(tmp_path, n_parallel):
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = 7.0)

    result = _launch_default_slots(backend, gguf, n_parallel = n_parallel)

    assert _launched(result, "--spec-type") != "draft-mtp"
    assert _launched(result, "--parallel") == str(n_parallel)
    assert backend.spec_fallback_reason == "drafter_no_vram"


def test_a_chosen_slot_count_is_kept_and_the_drafter_dropped(tmp_path):
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = 2.0)

    result = _launch_auto_8k(backend, gguf, n_ctx = 0, n_parallel = 4)

    assert _launched(result, "--spec-type") != "draft-mtp"
    assert _launched(result, "--parallel") == "4"
    assert backend.spec_fallback_reason == "drafter_no_vram"


def test_a_wider_subset_holding_the_drafter_does_not_justify_the_cut(tmp_path):
    """Fewer slots fit the drafter at full context only across both cards, but the walk
    takes the first card that holds it at any context, here a few hundred tokens."""
    gb, mib = 1024**3, 1024 * 1024
    backend, gguf = _backend(
        tmp_path, vulkan = False, memory = [(0, 24_576, 24_576), (1, 24_576, 24_576)]
    )

    def read_metadata(_path):
        backend._nextn_predict_layers = 1
        backend._context_length = 8192

    def fit(
        requested,
        budget_mib,
        base,
        *args,
        mtp_engaged = False,
        mtp_overhead_fn = None,
        **kw,
    ):
        ctx = requested
        while ctx > 0:
            drafter = mtp_overhead_fn(ctx) if mtp_engaged and mtp_overhead_fn else 0
            if (base + gb + drafter) / mib <= budget_mib:
                return ctx
            ctx -= 256
        return 0

    backend._read_gguf_metadata = read_metadata
    backend._get_gguf_size_bytes = lambda _path: 16 * gb
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda *args, **kwargs: gb
    backend._compute_buffer_ctx_bytes = lambda *args, **kwargs: 0
    backend._estimate_compute_buffer_bytes = lambda **kwargs: 1
    backend._mtp_draft_kv_bytes = lambda *args, **kwargs: 0
    backend._estimate_mtp_overhead_bytes = (
        lambda n_ctx, *args, _np = None, n_parallel = None, **kwargs: int(
            1.5 * gb * int(_np or n_parallel or 1) + 24 * gb * n_ctx / 8192
        )
    )
    backend._fit_context_to_vram = fit
    backend.probe_server_capabilities = lambda _binary = None: {
        "mtp_token": "draft-mtp",
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
        "supports_kv_unified": True,
    }

    result = _launch_default_slots(backend, gguf)

    assert _launched(result, "--spec-type") != "draft-mtp"
    assert _launched(result, "--parallel") == "4"
    assert _launched(result, "-c") == "8192"
    assert backend.spec_fallback_reason == "drafter_no_vram"


@pytest.mark.parametrize("extras", [["--parallel", "4"], ["-np=4"]])
def test_a_slot_count_in_the_extras_is_kept(tmp_path, extras):
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = 2.0)

    result = _launch_default_slots(backend, gguf, extra_args = extras)

    assert _launched(result, "--spec-type") != "draft-mtp"
    assert _launched(result, "--parallel") == "4"
    assert backend.spec_fallback_reason == "drafter_no_vram"


def _launch_with_failing_drafter(
    backend,
    gguf,
    *,
    refuses_unified_kv = False,
    n_ctx = 0,
):
    cmds = []

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return _REAL_POPEN(cmd, **kwargs)
        cmds.append(list(cmd))
        return type(
            "Process",
            (),
            {
                "pid": 2**31 - 1,
                "stdout": (),
                "poll": lambda self: None,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: 0,
                "kill": lambda self: None,
            },
        )()

    def fake_health(timeout = None, **_kw):
        backend._stdout_lines = []
        if "draft-mtp" in cmds[-1]:
            return False
        return not (refuses_unified_kv and "--kv-unified" in cmds[-1])

    backend._wait_for_health = fake_health
    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        assert backend.load_model(
            GgufLoadIntent(
                gguf_path = str(gguf),
                model_identifier = "test",
                n_ctx = n_ctx,
                n_parallel = 4,
                n_parallel_from_default = True,
                speculative_type = "auto",
            )
        )
    return cmds


def test_a_drafterless_retry_that_fails_at_the_restored_slots_runs_as_cut(tmp_path):
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = 5.0)

    cmds = _launch_with_failing_drafter(backend, gguf, refuses_unified_kv = True)

    assert [c[c.index("--parallel") + 1] for c in cmds] == ["1", "4", "1"]
    assert "--kv-unified" not in cmds[-1] and "draft-mtp" not in cmds[-1]
    assert backend.effective_parallel_slots == 1


@pytest.mark.parametrize(
    "refuses_unified_kv, ctxs", [(False, ["7424", "8192"]), (True, ["7424", "8192", "7424"])]
)
def test_the_restored_slots_relaunch_at_their_own_context(tmp_path, refuses_unified_kv, ctxs):
    gb = 1024**3
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = 0.0)
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, *args, **kwargs: int(
        6.2 * gb * n_ctx / 8192
    )
    backend._fit_context_to_vram = lambda requested, *args, mtp_engaged = False, **kwargs: (
        min(requested, 7424) if mtp_engaged else requested
    )

    cmds = _launch_with_failing_drafter(backend, gguf, refuses_unified_kv = refuses_unified_kv)

    assert [c[c.index("-c") + 1] for c in cmds] == ctxs
    assert backend._effective_context_length == int(ctxs[-1])
    if not refuses_unified_kv:
        assert backend._max_context_length == 8192


def test_the_restored_slots_reprice_the_published_plan(tmp_path):
    """Other loads place against this plan, so it is the restored count's, not the cut's."""
    gb = 1024**3
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = 2.0)
    backend._estimate_kv_cache_bytes = lambda *args, n_parallel = 1, **kwargs: (
        gb // 4 * int(n_parallel or 1)
    )

    cmds = _launch_with_failing_drafter(backend, gguf)

    assert [c[c.index("--parallel") + 1] for c in cmds] == ["2", "4"]
    assert sum(backend._planned_vram_mib.values()) == (16 * gb + gb) // (1024 * 1024)


def test_an_explicit_context_restores_its_ceiling(tmp_path):
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = 2.0)

    cmds = _launch_with_failing_drafter(backend, gguf, n_ctx = 8192)

    assert [c[c.index("--parallel") + 1] for c in cmds] == ["2", "4"]
    assert [c[c.index("-c") + 1] for c in cmds] == ["8192", "8192"]
    assert backend._max_context_length == backend._effective_context_length == 8192


def test_an_env_slot_count_does_not_block_the_cut(tmp_path, monkeypatch):
    """The launch scrubs LLAMA_ARG_N_PARALLEL, so it never reaches the server."""
    monkeypatch.setenv("LLAMA_ARG_N_PARALLEL", "4")
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = 2.0)

    result = _launch_default_slots(backend, gguf)

    assert _launched(result, "--spec-type") == "draft-mtp"
    assert _launched(result, "--parallel") == "2"


def test_a_drafter_that_fails_to_start_gives_its_slots_back(tmp_path):
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = 2.0)
    cmds = []

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return _REAL_POPEN(cmd, **kwargs)
        cmds.append(list(cmd))
        return type(
            "Process",
            (),
            {
                "pid": 2**31 - 1,
                "stdout": (),
                "poll": lambda self: None,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: 0,
                "kill": lambda self: None,
            },
        )()

    def fake_health(timeout = None, **_kw):
        backend._stdout_lines = []
        return "draft-mtp" not in cmds[-1]

    backend._wait_for_health = fake_health
    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        assert backend.load_model(
            GgufLoadIntent(
                gguf_path = str(gguf),
                model_identifier = "test",
                n_ctx = 0,
                n_parallel = 4,
                n_parallel_from_default = True,
                speculative_type = "auto",
            )
        )

    first, retry = cmds[0], cmds[-1]
    assert first[first.index("--parallel") + 1] == "2"
    assert "draft-mtp" not in retry and "--spec-default" in retry
    assert retry[retry.index("--parallel") + 1] == "4"
    assert "--kv-unified" in retry
    assert backend.effective_parallel_slots == 4


def test_a_placement_abandoned_after_the_cut_gives_the_slots_back(tmp_path):
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = 2.0)

    def boom(*_args, **_kwargs):
        raise RuntimeError("placement bug")

    backend._fit_derived_load_mode = boom
    result = _launch_default_slots(backend, gguf)

    assert _launched(result, "--fit") == "on"
    assert _launched(result, "--parallel") == "4"
    assert _launched(result, "--spec-type") != "draft-mtp"
    assert backend.spec_fallback_reason == "drafter_no_vram"


def test_a_chosen_count_does_not_dedupe_against_slots_cut_for_the_drafter(tmp_path):
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = 2.0)
    result = _launch_default_slots(backend, gguf)
    assert _launched(result, "--parallel") == "2"

    chosen = GgufLoadIntent(
        gguf_path = str(gguf),
        model_identifier = "test",
        n_ctx = 0,
        n_parallel = 4,
        speculative_type = "auto",
    )
    default = dataclasses.replace(chosen, n_parallel_from_default = True)
    assert backend._runtime_matches_intent(default, None)
    assert not backend._runtime_matches_intent(chosen, None)
    # A diffusion runtime that replaced it ignores slot counts altogether.
    backend._is_diffusion = True
    assert backend._runtime_matches_intent(chosen, None) == backend._runtime_matches_intent(
        default, None
    )


@pytest.mark.parametrize("ctx_with_drafter, keeps", [(7424, True), (6144, False)])
def test_one_slot_may_trim_a_little_auto_context(tmp_path, ctx_with_drafter, keeps):
    """Draft KV grows with context, so one slot can still need a few percent of it."""
    gb = 1024**3
    backend, gguf = _per_slot_mtp_backend(tmp_path, gb_per_slot = 0.0)
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, *args, **kwargs: int(
        6.2 * gb * n_ctx / 8192
    )
    backend._fit_context_to_vram = lambda requested, *args, mtp_engaged = False, **kwargs: (
        min(requested, ctx_with_drafter) if mtp_engaged else requested
    )

    result = _launch_default_slots(backend, gguf)

    if keeps:
        assert _launched(result, "--spec-type") == "draft-mtp"
        assert _launched(result, "--parallel") == "1"
        assert _launched(result, "-c") == str(ctx_with_drafter)
    else:
        assert _launched(result, "--spec-type") != "draft-mtp"
        assert _launched(result, "--parallel") == "4"
        assert _launched(result, "-c") == "8192"


def test_auto_keeps_a_drafter_that_fits(tmp_path):
    """The drop is scoped to the shortfall: with room for both, nothing changes."""
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 1.5)

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar))

    cmd = result["cmd"]
    assert cmd[cmd.index("--model-draft") + 1] == str(sidecar)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_forcing_the_drafter_overrides_the_vram_drop(tmp_path):
    """Only Auto is checked; an explicit drafter choice launches it and context reduction pays."""
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 12.0)

    result = _launch_auto_8k(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        speculative_type = "dspark",
    )

    cmd = result["cmd"]
    assert cmd[cmd.index("--model-draft") + 1] == str(sidecar)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def _spilled_moe_backend(
    tmp_path: Path,
    *,
    card_mib: int,
    moe: bool = True,
    architecture: str = "inkling2_loop",
    loop_count: Optional[int] = 2,
    kv_gb: float = 1.0,
    n_cards: int = 1,
):
    """A 16 GB Inkling 2 Mini target with 15 GB of routed experts and a 1 GB DSpark reserve on cards that cannot hold it."""
    gb = 1024**3
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 1.0)
    cards = [(i, card_mib, card_mib) for i in range(n_cards)]
    backend._get_gpu_memory = lambda _binary = None, **_kw: list(cards)
    backend._get_gpu_free_memory = lambda _binary = None, **_kw: [(i, f) for i, f, _t in cards]
    backend._select_gpus = lambda *args, **kwargs: (None, True)
    backend._select_gpus_split_aware = lambda *args, **kwargs: (None, True)
    backend._estimate_kv_cache_bytes = lambda *args, **kwargs: int(kv_gb * gb)
    # A discrete card on any host: a Mac's GPU is unified memory, which the check leaves alone.
    backend._discrete_gpu_for_expert_spill = lambda *args, **kwargs: True

    def read_metadata(_path):
        backend._n_layers = 24
        backend._n_experts = 128 if moe else None
        backend._architecture = architecture
        backend._loop_count = loop_count

    backend._read_gguf_metadata = read_metadata
    backend._gguf_tensor_scan = lambda _path: (None, {}, 15 * gb if moe else 0)
    caps = backend.probe_server_capabilities()
    backend.probe_server_capabilities = lambda _binary = None: {
        **caps,
        "supports_fit_target": True,
        "supports_ngram_mod": True,
        # Keeps the requested slot count instead of the one-slot fallback.
        "supports_kv_unified": True,
    }
    return backend, gguf, sidecar


def test_auto_drops_a_sidecar_that_leaves_a_spilled_moe_few_experts(tmp_path):
    """#21204: on a 10 GB card the GPU keeps under half of the experts even without the drafter."""
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 10 * 1024)

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar))

    cmd = result["cmd"]
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert "--model-draft" not in cmd
    assert "draft-dspark" not in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert backend.spec_fallback_reason == "drafter_moe_spill"
    # Same bookkeeping as the fits-alone drop, so a repeat Apply dedupes.
    assert backend.spec_drafter_kind == "dspark"
    assert backend.mtp_draft_path == str(sidecar)


def test_auto_drops_a_sidecar_on_a_shallow_spill_too(tmp_path):
    """#21204: UD-IQ3_XXS keeping 86% of its experts decoded 0.44x of off with DSpark on an L4."""
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 16 * 1024)

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar))

    cmd = result["cmd"]
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert backend.spec_fallback_reason == "drafter_moe_spill"


def _dsv41_spilled_backend(
    tmp_path: Path,
    monkeypatch,
    *,
    available_gib: int = 236,
    card_mib: int = 32607,
    free_mib: int = 30_000,
):
    """DeepSeek-V4.1-Flash-1214 UD-IQ1_S, 120 GB of routed experts, its DSpark, one ``card_mib`` card, 241 GiB host."""
    gb = 1024**3
    monkeypatch.setattr(llama_cpp_module.sys, "platform", "linux")
    for key in list(os.environ):
        if key.startswith(("LLAMA_MOE_CACHE", "UNSLOTH_MOE", "UNSLOTH_DSV41")):
            monkeypatch.delenv(key)
    backend, gguf, sidecar = _spilled_moe_backend(
        tmp_path, card_mib = card_mib, architecture = "deepseek41", loop_count = None
    )
    target = gguf.rename(tmp_path / llama_cpp_module._DSV41_EXPERT_FIRST_MODEL)
    sidecar = sidecar.rename(tmp_path / llama_cpp_module._DSV41_EXPERT_FIRST_DRAFT)
    backend._get_gguf_size_bytes = lambda path: (1 * gb if str(path) == str(sidecar) else 125 * gb)
    backend._gguf_tensor_scan = lambda _path: (None, {}, 120 * gb)
    backend._estimate_mtp_overhead_bytes = lambda *args, **kwargs: 9 * gb

    def read_metadata(_path):
        backend._n_layers = 40
        backend._n_experts = 384
        backend._expert_used_count = 6
        backend._architecture = "deepseek41"
        backend._loop_count = None
        backend._context_length = 1048576

    backend._read_gguf_metadata = read_metadata
    caps = backend.probe_server_capabilities()
    backend.probe_server_capabilities = lambda _binary = None: {
        **caps,
        "fit_measures_borrowed_drafts": True,
        "supports_moe_cache_auto": True,
    }
    backend._mtp_draft_gpu_backend = lambda *args, **kwargs: "cuda"
    # A desktop session holds some VRAM: free sits under the 31 GiB floor, the card's total does not.
    backend._get_gpu_memory = lambda _binary = None, **_kw: [(0, free_mib, card_mib)]
    backend._get_gpu_free_memory = lambda _binary = None, **_kw: [(0, free_mib)]
    # MemTotal 241 GiB; MemAvailable at plan time sits under the 240 GiB floor.
    backend._host_memory_capacity_mib = lambda: 241 * 1024
    backend._available_system_memory_mib = lambda: available_gib * 1024
    return backend, target, sidecar


def _launch_dsv41(backend, gguf, sidecar, **kwargs):
    kwargs.setdefault("speculative_type", "auto")
    return _launch(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        n_ctx = 0,
        n_parallel = 4,
        n_parallel_from_default = True,
        **kwargs,
    )["cmd"]


def test_auto_drops_dspark_for_dsv41_experts_on_a_32gb_card(tmp_path, monkeypatch):
    backend, gguf, sidecar = _dsv41_spilled_backend(tmp_path, monkeypatch)

    cmd = _launch_dsv41(backend, gguf, sidecar)

    assert "--model-draft" not in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert cmd[cmd.index("--ubatch-size") + 1] == "1024"
    assert backend.spec_fallback_reason == "drafter_moe_spill"


def test_auto_drops_dspark_for_dsv41_experts_on_a_24gb_card(tmp_path, monkeypatch):
    backend, gguf, sidecar = _dsv41_spilled_backend(
        tmp_path, monkeypatch, card_mib = 24564, free_mib = 23_700
    )

    cmd = _launch_dsv41(backend, gguf, sidecar)

    assert "--model-draft" not in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert backend.spec_fallback_reason == "drafter_moe_spill"


def test_dsv41_24g_kill_switch_keeps_dspark(tmp_path, monkeypatch):
    backend, gguf, sidecar = _dsv41_spilled_backend(
        tmp_path, monkeypatch, card_mib = 24564, free_mib = 23_700
    )
    monkeypatch.setenv("UNSLOTH_DSV41_EXPERT_FIRST_24G", "0")

    cmd = _launch_dsv41(backend, gguf, sidecar)

    assert cmd[cmd.index("--model-draft") + 1] == str(sidecar)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"


@pytest.mark.parametrize("case", ["kill_switch", "explicit_dspark"])
def test_dsv41_expert_first_leaves_dspark_otherwise(tmp_path, monkeypatch, case):
    backend, gguf, sidecar = _dsv41_spilled_backend(tmp_path, monkeypatch)
    if case == "kill_switch":
        monkeypatch.setenv("UNSLOTH_DSV41_EXPERT_FIRST", "0")
    spec = "dspark" if case == "explicit_dspark" else "auto"

    cmd = _launch_dsv41(backend, gguf, sidecar, speculative_type = spec)

    assert cmd[cmd.index("--model-draft") + 1] == str(sidecar)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"


@pytest.mark.parametrize(
    "ctx, switch, spec, free, available, veto, drop",
    [
        (131072, "1", "auto", 32111, 241, False, True),
        (160000, "1", "auto", 32111, 241, False, True),
        (160768, "1", "auto", 32202, 500, False, True),
        (131072, None, "auto", 32111, 241, False, True),
        (160000, None, "auto", 32111, 241, False, True),
        (131072, "0", "auto", 32111, 241, False, False),
        (131072, "off", "auto", 32111, 241, False, False),
        (131072, "junk", "auto", 32111, 241, False, True),
        (131072, "1", "dspark", 32111, 241, False, False),
        (131072, "1", "auto", 32111, 241, True, False),
        (131072, "1", "auto", 30000, 241, False, False),
        (131072, "1", "auto", 32111, 229, False, False),
        (130816, "1", "auto", 32111, 241, False, False),
        (161024, "1", "auto", 32111, 241, False, False),
    ],
)
def test_dsv41_fixed_context_auto_spec(
    tmp_path, monkeypatch, ctx, switch, spec, free, available, veto, drop
):
    backend, gguf, sidecar = _dsv41_spilled_backend(tmp_path, monkeypatch, available_gib = available)
    caps = backend.probe_server_capabilities()
    backend.probe_server_capabilities = lambda _binary = None: {**caps, "supports_fit_ctx": True}
    backend._get_gpu_memory = lambda _binary = None, **_kw: [(0, free, 32607)]
    backend._get_gpu_free_memory = lambda _binary = None, **_kw: [(0, free)]
    if switch is not None:
        monkeypatch.setenv("UNSLOTH_DSV41_FIXED_EXPERT_FIRST", switch)
    if veto:
        monkeypatch.setenv("UNSLOTH_DSV41_EXPERT_FIRST", "0")

    cmd = _launch(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        speculative_type = spec,
        n_ctx = ctx,
        n_parallel = 4,
        n_parallel_from_default = True,
    )["cmd"]

    assert cmd[cmd.index("-c") + 1] == str(ctx)
    assert cmd[cmd.index("--fit-ctx") + 1] == str(ctx)
    if drop:
        assert "--model-draft" not in cmd
        assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
        assert cmd[cmd.index("--ubatch-size") + 1] == "1024"
        assert backend.spec_fallback_reason == "drafter_moe_spill"
    else:
        assert cmd[cmd.index("--model-draft") + 1] == str(sidecar)
        assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"


@pytest.mark.parametrize(
    "ctx, env_kv, spec, free, total, available, drop",
    [
        (131072, {}, "auto", 23700, 24564, 241, True),
        (163840, {}, "auto", 24109, 24564, 241, True),
        (189440, {}, "auto", 24124, 24576, 251, True),
        (189696, {}, "auto", 24124, 24576, 251, False),
        (131072, {"UNSLOTH_DSV41_FIXED_EXPERT_FIRST": "0"}, "auto", 24109, 24564, 241, False),
        (131072, {"UNSLOTH_DSV41_EXPERT_FIRST_24G": "0"}, "auto", 24109, 24564, 241, False),
        (131072, {}, "dspark", 24109, 24564, 241, False),
        (131072, {}, "auto", 22000, 24564, 241, False),
        (131072, {}, "auto", 24109, 24564, 229, False),
    ],
)
def test_dsv41_24g_fixed_context_auto_spec(
    tmp_path, monkeypatch, ctx, env_kv, spec, free, total, available, drop
):
    backend, gguf, sidecar = _dsv41_spilled_backend(
        tmp_path, monkeypatch, available_gib = available, card_mib = total, free_mib = free
    )
    caps = backend.probe_server_capabilities()
    backend.probe_server_capabilities = lambda _binary = None: {**caps, "supports_fit_ctx": True}
    for k, v in env_kv.items():
        monkeypatch.setenv(k, v)

    cmd = _launch(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        speculative_type = spec,
        n_ctx = ctx,
        n_parallel = 4,
        n_parallel_from_default = True,
    )["cmd"]

    assert cmd[cmd.index("-c") + 1] == str(ctx)
    assert cmd[cmd.index("--fit-ctx") + 1] == str(ctx)
    if drop:
        assert "--model-draft" not in cmd
        assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
        assert backend.spec_fallback_reason == "drafter_moe_spill"
    else:
        assert cmd[cmd.index("--model-draft") + 1] == str(sidecar)
        assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"


@pytest.mark.parametrize(
    "switch, extras, spec, drop",
    [
        (None, ["--seed", "42"], "auto", True),
        ("1", ["--seed", "42"], "auto", True),
        ("1", ["-t", "8", "-tb", "16", "--temp=0.7", "--top-k", "20"], "auto", True),
        ("1", ["--seed", "42", "--cache-type-k", "f16"], "auto", False),
        ("1", ["--seed", "42"], "dspark", False),
        ("0", ["--seed", "42"], "auto", False),
    ],
)
def test_dspark_spill_preserves_extra_args(tmp_path, monkeypatch, switch, extras, spec, drop):
    if switch is None:
        monkeypatch.delenv("UNSLOTH_DSPARK_SPILL_EXTRAS", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_DSPARK_SPILL_EXTRAS", switch)
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 10 * 1024)
    cmd = _launch_auto_8k(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        extra_args = extras,
        speculative_type = spec,
    )["cmd"]
    assert ("--model-draft" not in cmd) is drop
    assert backend.spec_fallback_reason == ("drafter_moe_spill" if drop else None)
    start = cmd.index(extras[0])
    assert cmd[start : start + len(extras)] == extras


def test_dsv41_seed_keeps_expert_first(tmp_path, monkeypatch):
    backend, gguf, sidecar = _dsv41_spilled_backend(tmp_path, monkeypatch)
    monkeypatch.delenv("UNSLOTH_DSPARK_SPILL_EXTRAS", raising = False)
    cmd = _launch_dsv41(backend, gguf, sidecar, extra_args = ["--seed", "42"])
    assert "--model-draft" not in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert cmd[cmd.index("--ubatch-size") + 1] == "1024"
    assert cmd[cmd.index("--seed") + 1] == "42"


def test_a_target_that_fits_keeps_its_sidecar(tmp_path):
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 24 * 1024)

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar))

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_a_chosen_sidecar_on_a_spilled_moe_is_kept(tmp_path):
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 10 * 1024)

    result = _launch_auto_8k(
        backend, gguf, dspark_draft_path = str(sidecar), speculative_type = "dspark"
    )

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_a_spilled_dense_target_keeps_its_sidecar(tmp_path):
    """Dense layers on the CPU are read once per verify batch, so the expert gate does not apply."""
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 10 * 1024, moe = False)

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar))

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_a_spilled_moe_outside_inkling_2_keeps_its_sidecar(tmp_path):
    """The cut was measured on Inkling 2 Mini only."""
    backend, gguf, sidecar = _spilled_moe_backend(
        tmp_path, card_mib = 10 * 1024, architecture = "deepseek4"
    )

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar))

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_a_spilled_inkling_2_small_keeps_its_sidecar(tmp_path):
    """Small is the unlooped inkling2 layout; the cut was measured on Mini."""
    backend, gguf, sidecar = _spilled_moe_backend(
        tmp_path, card_mib = 10 * 1024, architecture = "inkling2", loop_count = None
    )

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar))

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_the_visit_indexed_mini_layout_is_gated_too(tmp_path):
    """Mini's legacy GGUF is inkling2 with loop keys."""
    backend, gguf, sidecar = _spilled_moe_backend(
        tmp_path, card_mib = 10 * 1024, architecture = "inkling2", loop_count = 2
    )

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar))

    assert "draft-dspark" not in result["cmd"]
    assert backend.spec_fallback_reason == "drafter_moe_spill"


@pytest.mark.parametrize(
    "how, dropped",
    [
        ("default", False),
        # The later spill raise only lowers the share, so the bound priced at 512 still holds.
        ("spill_raise", False),
        ("user_ubatch", True),
    ],
)
def test_the_share_is_bounded_at_the_micro_batch_set_before_the_check(
    tmp_path, monkeypatch, how, dropped
):
    """At 14 GB the experts look resident enough at 512 and not at a user-set 2048."""
    monkeypatch.setattr(llama_cpp_module, "_SIDECAR_SPILL_MIN_RESIDENT_SHARE", 0.65)
    mib = 1024 * 1024
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 14 * 1024)
    # A compute buffer of 1 MiB per micro-batch row: 0.5 GB at 512, 2 GB at 2048.
    backend._estimate_compute_buffer_bytes = lambda n_ubatch = None, **kw: (n_ubatch or 512) * mib
    if how == "spill_raise":
        monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "on")
    batch = {"n_batch": 2048, "n_ubatch": 2048} if how == "user_ubatch" else {}

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar), **batch)

    cmd = result["cmd"]
    assert ("draft-dspark" not in cmd) is dropped
    assert backend.spec_fallback_reason == ("drafter_moe_spill" if dropped else None)


def test_a_unified_memory_gpu_leaves_the_sidecar_alone(tmp_path):
    """A ROCm APU or integrated CUDA GPU has no host-RAM experts to stream."""
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 10 * 1024)
    backend._discrete_gpu_for_expert_spill = lambda *args, **kwargs: False

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar))

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_a_two_device_spill_leaves_the_sidecar_alone(tmp_path):
    """Per-device placement can spill differently from a pooled figure, so only one card is priced."""
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 6 * 1024, n_cards = 2)

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar))

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_a_selected_igpu_beside_the_card_leaves_the_sidecar_alone(tmp_path):
    """A discrete card plus a Vulkan iGPU (total 0) launches two devices, so the single-card estimate does not apply."""
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 10 * 1024)
    cards = [(0, 10 * 1024, 10 * 1024), (1, 4 * 1024, 0)]
    backend._get_gpu_memory = lambda _binary = None, **_kw: list(cards)
    backend._get_gpu_free_memory = lambda _binary = None, **_kw: [(i, f) for i, f, _t in cards]
    backend._is_vulkan_backend = lambda _binary = None: True

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar), gpu_ids = [0, 1])

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


@pytest.mark.parametrize(
    "extra_args, env",
    [
        (["--fit-target", "8192"], {}),
        (["--rpc", "10.0.0.2:50052"], {}),
        (["--cache-type-k", "f16", "--cache-type-v", "q4_0"], {}),
        (["--flash-attn", "auto"], {}),
        ([], {"LLAMA_ARG_FIT_TARGET": "8192"}),
        ([], {"LLAMA_ARG_RPC": "10.0.0.2:50052"}),
    ],
)
def test_pass_through_llama_server_settings_leave_the_sidecar_alone(
    tmp_path, monkeypatch, extra_args, env
):
    """Pass-through flags and LLAMA_ARG_* env can change any term the estimate prices."""
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 10 * 1024)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar), extra_args = extra_args)

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_a_micro_batch_above_the_priced_context_leaves_the_sidecar_alone(tmp_path):
    """Auto context prices the spill at 8192, where llama.cpp caps a 32768 micro-batch."""
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 10 * 1024)
    backend._context_length = 131072

    result = _launch_auto_8k(
        backend,
        gguf,
        n_ctx = 0,
        dspark_draft_path = str(sidecar),
        n_batch = 32768,
        n_ubatch = 32768,
    )

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_a_spill_that_fewer_slots_remove_keeps_the_sidecar(tmp_path):
    """Slot KV, not weights, is what spills: the slot pass puts the target on the 24 GB card."""
    gb = 1024**3
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 24 * 1024)
    backend._estimate_kv_cache_bytes = lambda *args, n_parallel = 1, **kwargs: (n_parallel * gb // 2)
    # The real selectors, so the slot pass can find a count that fits.
    del backend._select_gpus, backend._select_gpus_split_aware

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar), n_parallel = 32)

    cmd = result["cmd"]
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None
    assert cmd[cmd.index("--fit") + 1] == "off"
    assert int(cmd[cmd.index("--parallel") + 1]) < 32


def test_an_embedded_mtp_head_is_dropped_too(tmp_path):
    """An embedded MTP head also costs KV and a verify graph, so the drop must strip draft-mtp flags."""
    backend, gguf, _sidecar = _tight_vram_backend(tmp_path, drafter_gb = 12.0)
    backend._read_gguf_metadata = lambda _path: setattr(backend, "_nextn_predict_layers", 1)
    backend.probe_server_capabilities = lambda _binary = None: {
        "mtp_token": "draft-mtp",
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }

    result = _launch(backend, gguf, speculative_type = "auto", n_ctx = 8192)

    cmd = result["cmd"]
    assert "draft-mtp" not in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert cmd[cmd.index("-c") + 1] == "8192"
    assert backend.spec_fallback_reason == "drafter_no_vram"


def test_the_vram_drop_does_not_emit_ngram_mod_on_a_build_without_it(tmp_path):
    """Gate ngram-mod on the capability: an older --spec-type enum aborts on it rather than ignoring it."""
    backend, gguf, _sidecar = _tight_vram_backend(tmp_path, drafter_gb = 12.0)
    backend._read_gguf_metadata = lambda _path: setattr(backend, "_nextn_predict_layers", 1)
    backend.probe_server_capabilities = lambda _binary = None: {
        "mtp_token": "draft-mtp",
        "supports_ngram_mod": False,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }

    result = _launch(backend, gguf, speculative_type = "auto", n_ctx = 8192)

    cmd = result["cmd"]
    assert "ngram-mod" not in cmd
    assert "--spec-type" not in cmd
    assert "draft-mtp" not in cmd
    assert cmd[cmd.index("-c") + 1] == "8192"
    assert backend.spec_fallback_reason == "drafter_no_vram"


def test_a_standalone_model_draft_in_extras_is_not_auto_dropped(tmp_path):
    """Standalone --model-draft loads regardless of spec type and is the user's choice; never auto-drop."""
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 12.0)
    user_draft = tmp_path / "my-drafter.gguf"
    user_draft.write_bytes(b"draft")

    result = _launch_auto_8k(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        extra_args = ["--model-draft", str(user_draft)],
    )

    cmd = result["cmd"]
    assert "ngram-mod" not in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_a_busy_second_gpu_does_not_condemn_a_drafter_the_first_one_holds(tmp_path):
    """Probe the ranked subsets placement uses; a pooled budget can refuse a drafter one GPU holds."""
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 5.0)
    backend._get_gpu_memory = lambda _binary = None: [
        (0, 24_576, 24_576),
        (1, 800, 24_576),
    ]
    backend._get_gpu_free_memory = lambda _binary = None: [(0, 24_576), (1, 800)]

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar))

    cmd = result["cmd"]
    assert cmd[cmd.index("--model-draft") + 1] == str(sidecar)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_a_cpu_offloaded_sidecar_releases_the_byte_accurate_reserve(tmp_path):
    """-ngld 0 keeps a separate sidecar in host RAM, so its byte-accurate GPU reserve must be released."""
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 12.0)
    backend._nextn_predict_layers = 1
    backend.probe_server_capabilities = lambda _binary = None: {
        "supports_dspark": True,
        "supports_mtp": True,
        "mtp_token": "mtp",
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    charged = []
    _fit = backend._fit_context_to_vram

    def recording_fit(requested, *args, **kwargs):
        fn = kwargs.get("mtp_overhead_fn")
        charged.append(0 if fn is None else int(fn(requested) or 0))
        return _fit(requested, *args, **kwargs)

    backend._fit_context_to_vram = recording_fit

    _launch_auto_8k(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        extra_args = ("--spec-draft-ngl", "0"),
    )

    assert charged, "the fit never ran, so this proves nothing"
    assert set(charged) == {backend._spec_verify_rows_bytes(1, 3)}


def test_an_mla_model_keeps_the_reason_that_actually_dropped_its_drafter(tmp_path):
    """MLA/DSA MTP is slower than no speculation, so the policy drop must be the reason reported."""
    backend, gguf, _sidecar = _tight_vram_backend(tmp_path, drafter_gb = 12.0)
    backend._nextn_predict_layers = 1
    backend._kv_lora_rank = 512
    backend.probe_server_capabilities = lambda _binary = None: {
        "supports_mtp": True,
        "mtp_token": "mtp",
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }

    result = _launch(backend, gguf, speculative_type = "auto", n_ctx = 8192)

    cmd = result["cmd"]
    assert "draft-mtp" not in cmd
    assert cmd[cmd.index("--spec-type") + 1] == "ngram-mod"
    assert backend.spec_fallback_reason == "mla_mtp_disabled"


def test_tensor_parallel_keeps_its_own_sizing(tmp_path):
    """_plan_tensor_parallel reserves a per-device tensor buffer on geometry this
    layer-split probe does not model, so under tensor mode the probe stands down
    rather than decide the drafter's fate on numbers that are not that load's."""
    # Two cards hold the 16 GB target only together, so a layer-split probe would drop the drafter.
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 12.0)
    backend._get_gpu_memory = lambda _binary = None: [
        (0, 12_288, 12_288),
        (1, 12_288, 12_288),
    ]
    backend._get_gpu_free_memory = lambda _binary = None: [(0, 12_288), (1, 12_288)]
    backend._tensor_split_aborts = lambda *args, **kwargs: False

    result = _launch_auto_8k(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        tensor_parallel = True,
    )

    assert backend.spec_fallback_reason != "drafter_no_vram"
    assert "--model-draft" in result["cmd"]


def test_a_tensor_request_that_aborted_before_is_probed_as_the_layer_load_it_is(tmp_path):
    """A --split-mode tensor abort recorded earlier means a layer split, which reserves the Auto drafter."""
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 12.0)
    backend._tensor_split_aborts = lambda *args, **kwargs: True

    result = _launch_auto_8k(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        tensor_parallel = True,
    )

    cmd = result["cmd"]
    assert "--split-mode" not in cmd
    assert "--model-draft" not in cmd
    assert cmd[cmd.index("-c") + 1] == "8192"
    assert backend.spec_fallback_reason == "drafter_no_vram"


def test_a_single_gpu_tensor_request_is_probed_as_the_layer_load_it_is(tmp_path):
    """Tensor needs 2+ GPUs, so a one-card request runs as a layer split and must be probed."""
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 12.0)
    backend._tensor_split_aborts = lambda *args, **kwargs: False

    result = _launch_auto_8k(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        tensor_parallel = True,
    )

    cmd = result["cmd"]
    assert "--split-mode" not in cmd
    assert "--model-draft" not in cmd
    assert cmd[cmd.index("-c") + 1] == "8192"
    assert backend.spec_fallback_reason == "drafter_no_vram"


@pytest.mark.parametrize(
    "n_gpus, model_gb, aborts, load_kwargs",
    [
        # One row per strip site in load_model, not per drop reason.
        (2, 1, True, {}),  # a recorded --split-mode tensor abort
        (1, 1, False, {}),  # fewer than 2 GPUs clear the compute-buffer reserve
        (2, 80, False, {}),  # pooled VRAM cannot hold the weights
        (2, 1, False, {"gpu_memory_mode": "manual"}),  # Auto layers: --fit owns memory
        # gpu_ids pin: without one the guard passes only because torch is absent here.
        (2, 1, False, {"gpu_memory_mode": "manual", "gpu_layers": 20, "gpu_ids": [0]}),
    ],
)
def test_a_dropped_tensor_request_launches_as_a_layer_split(
    tmp_path, n_gpus, model_gb, aborts, load_kwargs
):
    """A downgraded tensor load must launch as a layer split, with no --split-mode tensor left in extras."""
    backend, gguf = _backend_non_vulkan(
        tmp_path,
        memory = [(i, 24_000, 24_000) for i in range(n_gpus)],
    )
    backend._tensor_split_aborts = lambda *args, **kwargs: aborts
    # _backend stubs the weights at 1 KB; only a real size trips the pooled-VRAM case.
    backend._get_gguf_size_bytes = lambda _path: model_gb * 1024**3

    cmd = _launch(
        backend,
        gguf,
        tensor_parallel = True,
        extra_args = ["--split-mode", "tensor", "--tensor-split", "3,1", "--top-k", "5"],
        **load_kwargs,
    )["cmd"]

    assert backend.tensor_parallel is False
    assert "--top-k" in cmd
    # --tensor-split rides with the mode, so it must be stripped with --split-mode.
    assert "--split-mode" not in cmd
    assert "--tensor-split" not in cmd


def test_the_probe_prices_the_drafter_at_a_context_the_weakest_card_can_hold(tmp_path):
    """Compute buffers replicate per GPU in a layer split; _every_gpu_holds_reserve caps to the smallest."""
    mib = 1024**2
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 1.0)
    backend._read_gguf_metadata = lambda _path: setattr(backend, "_context_length", 8192)
    backend._get_gpu_memory = lambda _binary = None: [
        (0, 19_588, 19_588),
        (1, 1_546, 1_546),
    ]
    backend._get_gpu_free_memory = lambda _binary = None: [(0, 19_588), (1, 1_546)]
    backend._compute_buffer_ctx_bytes = lambda n_ctx, *args, **kwargs: n_ctx * 83_886
    backend._estimate_mtp_overhead_bytes = lambda ctx, *args, **kwargs: ctx * 94_371
    assert 1024 + 8192 * 83_886 / mib > 1_546 * 0.97
    assert 1024 + 5888 * 83_886 / mib <= 1_546 * 0.97

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar), n_ctx = 0)

    cmd = result["cmd"]
    assert cmd[cmd.index("--model-draft") + 1] == str(sidecar)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-dspark"
    assert backend.spec_fallback_reason is None


def test_the_drop_actually_releases_the_reserve_the_fit_charges(tmp_path):
    """Clearing _mtp_will_engage alone is not enough; _fit_context_to_vram still charges _mtp_bytes."""
    gb = 1024**3
    mib = 1024**2
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 24_576, 24_576)])
    sidecar = tmp_path / "dspark-model-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    backend._get_gguf_size_bytes = lambda path: 6 * gb if str(path) == str(sidecar) else 16 * gb
    backend._read_gguf_metadata = lambda _path: setattr(backend, "_context_length", 8192)
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda ctx, *args, **kwargs: int(ctx * 0.5 * mib)
    backend._compute_buffer_ctx_bytes = lambda *args, **kwargs: 0
    backend._estimate_compute_buffer_bytes = lambda **kwargs: 1
    backend._mtp_draft_kv_bytes = lambda *args, **kwargs: 0
    backend._estimate_mtp_overhead_bytes = lambda *args, **kwargs: 6 * gb
    backend.probe_server_capabilities = lambda _binary = None: {
        "supports_dspark": True,
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar), n_ctx = 0)

    cmd = result["cmd"]
    # 16 GB + 4 GB KV at 8192 fits the 23.3 GB budget; + 6 GB does not.
    assert "--model-draft" not in cmd
    assert backend.spec_fallback_reason == "drafter_no_vram"
    assert cmd[cmd.index("-c") + 1] == "8192"
    assert cmd[cmd.index("--fit") + 1] == "off"


def _replayed_context_mtp_backend(tmp_path: Path):
    gb = 1024**3
    backend, gguf = _backend(
        tmp_path, vulkan = False, memory = [(0, 45_914, 46_080), (1, 8_032, 8_176)]
    )

    def read_metadata(_path):
        backend._nextn_predict_layers = 1
        backend._context_length = 262_144

    backend._read_gguf_metadata = read_metadata
    backend._get_gguf_size_bytes = lambda _path: 31 * gb
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *args, **kwargs: n_ctx * 106_000
    backend._compute_buffer_ctx_bytes = lambda *args, **kwargs: 0
    backend._estimate_compute_buffer_bytes = lambda **kwargs: 1
    backend._mtp_draft_kv_bytes = lambda *args, **kwargs: 0
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, *args, **kwargs: n_ctx * 20_000
    backend.probe_server_capabilities = lambda _binary = None: {
        "mtp_token": "draft-mtp",
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    return backend, gguf


def _launched_ctx(result) -> int:
    return int(result["cmd"][result["cmd"].index("-c") + 1])


def _replayed_auto_context(tmp_path: Path) -> int:
    backend, gguf = _replayed_context_mtp_backend(tmp_path)
    auto = _launch(backend, gguf, n_ctx = 0, n_parallel = 4, speculative_type = "auto")
    assert backend.spec_fallback_reason == "drafter_no_vram"
    assert auto["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    return _launched_ctx(auto)


def test_forcing_the_drafter_refits_a_context_replayed_from_auto(tmp_path):
    replayed = _replayed_auto_context(tmp_path)
    backend, gguf = _replayed_context_mtp_backend(tmp_path)
    fresh = _launch(backend, gguf, n_ctx = 0, n_parallel = 4, speculative_type = "mtp")

    backend, gguf = _replayed_context_mtp_backend(tmp_path)
    result = _launch(
        backend,
        gguf,
        n_ctx = replayed,
        max_seq_length_auto_derived = True,
        n_parallel = 4,
        speculative_type = "mtp",
    )

    assert _launched_ctx(fresh) < replayed
    assert _launched_ctx(result) == _launched_ctx(fresh)
    assert result["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert result["cmd"][result["cmd"].index("--spec-type") + 1] == "draft-mtp"
    assert backend._requested_n_ctx == _launched_ctx(result)


def test_a_replayed_context_gets_the_slot_refit_of_a_fresh_drafter_load(tmp_path):
    def slot_bound_backend():
        backend, gguf = _replayed_context_mtp_backend(tmp_path)
        backend._get_gpu_memory = lambda _binary = None, **_kw: [(0, 45_914, 46_080)]
        backend._get_gpu_free_memory = lambda _binary = None, **_kw: [(0, 45_914)]
        backend._estimate_kv_cache_bytes = lambda n_ctx, *args, **kwargs: n_ctx * 16_000
        backend._estimate_mtp_overhead_bytes = (
            lambda n_ctx, *args, _np = None, n_parallel = None, **kwargs: n_ctx * 5_000
            + int(_np or n_parallel or 4) * 3 * 1024**3
        )
        caps = backend.probe_server_capabilities()
        backend.probe_server_capabilities = lambda _binary = None: {
            **caps,
            "supports_kv_unified": True,
        }
        return backend, gguf

    backend, gguf = slot_bound_backend()
    auto = _launch(backend, gguf, n_ctx = 0, n_parallel = 4, speculative_type = "auto")
    assert backend.spec_fallback_reason == "drafter_no_vram"
    backend, gguf = slot_bound_backend()
    fresh = _launch(backend, gguf, n_ctx = 0, n_parallel = 4, speculative_type = "mtp")

    backend, gguf = slot_bound_backend()
    result = _launch(
        backend,
        gguf,
        n_ctx = _launched_ctx(auto),
        max_seq_length_auto_derived = True,
        n_parallel = 4,
        speculative_type = "mtp",
    )

    assert fresh["cmd"][fresh["cmd"].index("--parallel") + 1] != "4"
    assert _launched_ctx(fresh) > 8192
    assert _launched_ctx(result) == _launched_ctx(fresh)
    assert (
        result["cmd"][result["cmd"].index("--parallel") + 1]
        == (fresh["cmd"][fresh["cmd"].index("--parallel") + 1])
    )


def test_a_drafter_forced_through_extra_args_also_refits(tmp_path):
    replayed = _replayed_auto_context(tmp_path)
    backend, gguf = _replayed_context_mtp_backend(tmp_path)
    fresh = _launch(backend, gguf, n_ctx = 0, n_parallel = 4, speculative_type = "mtp")

    backend, gguf = _replayed_context_mtp_backend(tmp_path)
    result = _launch(
        backend,
        gguf,
        n_ctx = replayed,
        max_seq_length_auto_derived = True,
        n_parallel = 4,
        speculative_type = "auto",
        extra_args = ["--spec-type", "draft-mtp"],
    )

    assert _launched_ctx(result) == _launched_ctx(fresh) < replayed
    assert result["env"]["CUDA_VISIBLE_DEVICES"] == "0"


def test_forcing_the_drafter_keeps_a_ctx_size_passed_through_extra_args(tmp_path):
    replayed = _replayed_auto_context(tmp_path)
    backend, gguf = _replayed_context_mtp_backend(tmp_path)

    result = _launch(
        backend,
        gguf,
        n_ctx = replayed,
        max_seq_length_auto_derived = True,
        n_parallel = 4,
        speculative_type = "mtp",
        extra_args = ["-c", str(replayed)],
    )

    assert _launched_ctx(result) == replayed


def test_forcing_the_drafter_keeps_a_typed_context(tmp_path):
    replayed = _replayed_auto_context(tmp_path)
    backend, gguf = _replayed_context_mtp_backend(tmp_path)

    result = _launch(backend, gguf, n_ctx = replayed, n_parallel = 4, speculative_type = "mtp")

    assert _launched_ctx(result) == replayed
    assert backend._requested_n_ctx == replayed


def test_a_cpu_offloaded_sidecar_is_not_probed_because_a_head_also_exists(tmp_path):
    """A separate sidecar wins over an embedded head, so a CPU-pinned one is exempt from the probe."""
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 12.0)
    backend._read_gguf_metadata = lambda _path: setattr(backend, "_nextn_predict_layers", 1)

    result = _launch_auto_8k(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        extra_args = ["--spec-draft-ngl", "0"],
    )

    assert backend.spec_fallback_reason != "drafter_no_vram"
    assert "--model-draft" in result["cmd"]


def test_a_cpu_offloaded_sidecar_reserves_no_gpu_despite_an_embedded_head(tmp_path):
    """A CPU-pinned sidecar must also release _mtp_reserves_gpu, or the context shrinks for nothing."""
    backend, gguf, sidecar = _tight_vram_backend(tmp_path, drafter_gb = 12.0)

    def _meta(_path):
        backend._nextn_predict_layers = 1
        backend._context_length = 8192

    backend._read_gguf_metadata = _meta
    reserved = []
    backend._fit_context_to_vram = lambda requested, *a, **k: (
        reserved.append(k.get("mtp_engaged")) or requested
    )

    _launch_auto_8k(
        backend,
        gguf,
        dspark_draft_path = str(sidecar),
        n_ctx = 0,
        extra_args = ["--spec-draft-ngl", "0"],
    )

    assert reserved, "the fit never ran"
    assert not any(reserved), f"mtp_engaged should be False throughout, got {reserved}"


def _shrink_to_hold_both_backend(
    tmp_path, *, model_gb, native_ctx, kv_mib_per_tok, mtp_mib_per_tok
):
    """Stubs _estimate_mtp_overhead_bytes, so only kv_mib_per_tok and mtp_mib_per_tok set what fits."""
    gb = 1024**3
    backend, gguf = _backend(
        tmp_path, vulkan = False, memory = [(0, 24_576, 24_576), (1, 24_576, 24_576)]
    )
    sidecar = tmp_path / "dspark-model-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    backend._get_gguf_size_bytes = lambda path: (
        8 * gb if str(path) == str(sidecar) else int(model_gb * gb)
    )
    backend._read_gguf_metadata = lambda _path: setattr(backend, "_context_length", native_ctx)
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda ctx, *a, **k: int(ctx * kv_mib_per_tok * 1024**2)
    backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
    backend._estimate_compute_buffer_bytes = lambda **k: 1
    backend._mtp_draft_kv_bytes = lambda *a, **k: 0
    backend._estimate_mtp_overhead_bytes = lambda ctx, *a, **k: int(ctx * mtp_mib_per_tok * 1024**2)
    backend.probe_server_capabilities = lambda _binary = None: {
        "supports_dspark": True,
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    return backend, gguf, sidecar


def test_a_subset_that_can_shrink_to_hold_both_is_where_the_decision_lands(tmp_path):
    """A shrinkable subset that holds both is the placement taken, even at a smaller context."""
    backend, gguf, sidecar = _shrink_to_hold_both_backend(
        tmp_path,
        model_gb = 14,
        native_ctx = 32_768,
        kv_mib_per_tok = 0.25,
        mtp_mib_per_tok = 0.25,
    )

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar), n_ctx = 0)

    cmd = result["cmd"]
    assert "--model-draft" not in cmd
    assert backend.spec_fallback_reason == "drafter_no_vram"
    assert cmd[cmd.index("-c") + 1] == "32768"
    assert result["env"].get("CUDA_VISIBLE_DEVICES") == "0"


def test_widening_beats_shrinking_below_the_fit_floor(tmp_path):
    """Below the fit floor no shrink is offered, so the loop widens to the two-card subset instead."""
    backend, gguf, sidecar = _shrink_to_hold_both_backend(
        tmp_path,
        model_gb = 16,
        native_ctx = 8192,
        kv_mib_per_tok = 0.5,
        mtp_mib_per_tok = 0.75,
    )

    result = _launch_auto_8k(backend, gguf, dspark_draft_path = str(sidecar), n_ctx = 0)

    cmd = result["cmd"]
    assert "--model-draft" in cmd
    assert backend.spec_fallback_reason is None
    assert cmd[cmd.index("-c") + 1] == "8192"
    assert result["env"].get("CUDA_VISIBLE_DEVICES") == "0,1"


def _restore_host_guard(backend):
    """Put the real preflight back on a harness that stubs it off by default."""
    backend._launch_host_shortfall_message = LlamaCppBackend._launch_host_shortfall_message.__get__(
        backend
    )
    return backend


def _offload_backend(tmp_path, *, gguf_gb, free_mib, avail_mib, monkeypatch, **kwargs):
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, free_mib, 6141)])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(gguf_gb * 1024**3)
    # No subset holds the model, so --fit on owns placement and spills to host RAM.
    backend._select_gpus = lambda *args, **kw: (None, True)
    for name, value in kwargs.items():
        setattr(backend, name, value)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail_mib)
    )
    return backend, gguf


def _offload_backend_std(
    *args,
    avail_mib = 10_000,
    free_mib = 4877,
    gguf_gb = 13.3,
    **kwargs,
):
    """_offload_backend with the standard 13.3 GB weights against a 4877 MiB free budget."""
    return _offload_backend(
        *args, avail_mib = avail_mib, free_mib = free_mib, gguf_gb = gguf_gb, **kwargs
    )


def test_weights_larger_than_vram_plus_ram_still_load_with_a_warning(tmp_path, monkeypatch):
    """A 13.3 GB GGUF on a 6 GB card and 10 GB host still loads, paging from disk, with a warning."""
    backend, gguf = _offload_backend_std(tmp_path, monkeypatch = monkeypatch)

    _launch_warns(backend, gguf)


def test_the_same_load_on_a_large_ram_host_still_launches(tmp_path, monkeypatch):
    """Deliberate CPU offload stays supported; only a shortfall refuses."""
    backend, gguf = _offload_backend_std(tmp_path, avail_mib = 64_000, monkeypatch = monkeypatch)

    assert "--fit" in _launch(backend, gguf)["cmd"]


def test_free_vram_offsets_the_charge(tmp_path, monkeypatch):
    """With a card big enough, VRAM credit offsets the charge, so only the shortfall is charged."""
    backend, gguf = _offload_backend_std(tmp_path, free_mib = 20_000, monkeypatch = monkeypatch)

    assert "--fit" in _launch(backend, gguf)["cmd"]


@pytest.mark.parametrize(
    "memory",
    [
        [(0, 12 * 1024, 0)],
        [(0, 12 * 1024, 0), (1, 12 * 1024, 0)],
    ],
    ids = ["one-shared-device", "two-shared-devices"],
)
def test_vulkan_igpu_shared_memory_is_not_counted_twice(tmp_path, monkeypatch, memory):
    """Shared Vulkan rows and host RAM describe one pool."""
    backend, gguf = _backend_non_vulkan(tmp_path, vulkan = True, memory = memory)
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: 20 * 1024**3
    backend._select_gpus = lambda *args, **kwargs: (None, True)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 14 * 1024)
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))

    _launch_warns(backend, gguf)


def test_vulkan_igpu_heap_can_hold_weights_missing_from_host_available(tmp_path, monkeypatch):
    """A firmware carve-out remains usable when host-available RAM is low."""
    backend, gguf = _backend_non_vulkan(tmp_path, vulkan = True, memory = [(0, 107 * 1024, 0)])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(16.5 * 1024**3)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 13 * 1024)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 32 * 1024)
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))

    assert _launch(backend, gguf)["cmd"]


@pytest.mark.parametrize(
    "gguf_mib,admitted",
    [(4096, True), (8192, True), (8256, False), (8704, False), (9216, False)],
    ids = ["4-gib", "8-gib", "8.06-gib", "8.5-gib", "9-gib"],
)
def test_vulkan_igpu_backing_bound_preserves_placement_and_host_headroom(
    tmp_path, monkeypatch, gguf_mib, admitted
):
    """The raw planner reading never lets host-backed credit lose system headroom."""
    backend, gguf = _backend(tmp_path, vulkan = True, memory = [(0, 15 * 1024, 0)])
    _restore_host_guard(backend)
    backend._get_gpu_memory = lambda _binary = None, **_kw: (
        LlamaCppBackend._get_gpu_free_memory_vulkan(_binary)
    )
    backend._get_gguf_size_bytes = lambda _path: gguf_mib * 1024**2
    monkeypatch.setattr(
        LlamaCppBackend,
        "_run_vulkan_probe",
        staticmethod(
            lambda _binary = None: [
                {
                    "index": 0,
                    "free_mib": 16 * 1024,
                    "is_igpu": True,
                    "total_mib": 16 * 1024,
                    "name": "Vulkan0",
                }
            ]
        ),
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 10 * 1024)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 16 * 1024)
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))

    if not admitted:
        _launch_warns(backend, gguf)
        return

    cmd = _launch(backend, gguf)["cmd"]
    assert cmd[cmd.index("-ngl") + 1] == "-1"
    assert cmd[cmd.index("--fit") + 1] == "off"
    assert cmd[cmd.index("--device") + 1] == "Vulkan0"


@pytest.mark.parametrize(
    "placement",
    [
        {"gpu_memory_mode": "manual", "gpu_layers": 0},
        {"gpu_memory_mode": "manual", "gpu_layers": 8},
        {"extra_args": ["--device", "none"]},
        {"extra_args": ["-ngl", "0"]},
    ],
    ids = ["manual-zero-offload", "manual-partial-offload", "device-none", "extras-zero-offload"],
)
def test_vulkan_igpu_heap_is_not_credited_to_a_host_resident_launch(
    tmp_path, monkeypatch, placement
):
    """Only a full GPU offload may credit the shared heap."""
    backend, gguf = _backend(tmp_path, vulkan = True, memory = [(0, 107 * 1024, 0)])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(16.5 * 1024**3)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 13 * 1024)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 32 * 1024)
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))

    _launch_warns(backend, gguf, **placement)


def test_a_device_pin_decides_whether_the_shared_heap_is_reachable(tmp_path, monkeypatch):
    """Only a selected shared device contributes its heap."""

    def _mixed():
        backend, gguf = _backend(
            tmp_path, vulkan = True, memory = [(0, 6 * 1024, 8 * 1024), (1, 94641, 0)]
        )
        _restore_host_guard(backend)
        backend._get_gguf_size_bytes = lambda _path: 30 * 1024**3
        # gpu_layers=33 fully offloads this 32-layer model.
        backend._n_layers = 32
        return backend, gguf

    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 13 * 1024)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 32 * 1024)
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))
    manual = {"gpu_memory_mode": "manual", "gpu_layers": 33}

    backend, gguf = _mixed()
    _launch_warns(backend, gguf, extra_args = ["--device", "Vulkan0"], **manual)

    backend, gguf = _mixed()
    assert _launch(backend, gguf, extra_args = ["--device", "Vulkan1"], **manual)["cmd"]


def test_an_unselected_card_does_not_shrink_what_the_shared_heap_must_hold(tmp_path, monkeypatch):
    """Only selected cards reduce the bytes assigned to the shared heap."""
    backend, gguf = _backend(
        tmp_path, vulkan = True, memory = [(0, 24 * 1024, 24 * 1024), (1, 10 * 1024, 0)]
    )
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: 30 * 1024**3
    backend._n_layers = 32
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 4 * 1024)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 32 * 1024)
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))

    _launch_warns(
        backend,
        gguf,
        gpu_memory_mode = "manual",
        gpu_layers = 33,
        extra_args = ["--device", "Vulkan1"],
    )


@pytest.mark.parametrize(
    "split",
    [{"tensor_split": [1.0, 0.0]}, {"extra_args": ["--tensor-split", "1,0"]}],
    ids = ["picker-share", "user-flag"],
)
def test_an_explicit_tensor_split_leaves_the_shared_heap_uncredited(tmp_path, monkeypatch, split):
    """An ambiguous tensor split must not credit a shared heap."""
    backend, gguf = _backend(tmp_path, vulkan = True, memory = [(0, 6 * 1024, 8 * 1024), (1, 94641, 0)])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: 30 * 1024**3
    backend._n_layers = 32
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 4 * 1024)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 32 * 1024)
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))

    _launch_warns(
        backend,
        gguf,
        gpu_memory_mode = "manual",
        gpu_layers = 33,
        gpu_ids = [0, 1],
        **split,
    )


def test_auto_tensor_parallel_honors_user_tensor_split_when_planner_returns_none(tmp_path):
    """Auto tensor planning that picks an even split must emit the user's per-GPU ratio, not drop it."""
    backend, gguf = _backend_non_vulkan(
        tmp_path,
        memory = [(0, 24_000, 24_000), (1, 24_000, 24_000)],
    )
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda *args, **kwargs: 0
    backend._compute_buffer_ctx_bytes = lambda *args, **kwargs: 0
    backend._get_gguf_size_bytes = lambda _path: 1 * 1024**3
    backend._TENSOR_PARALLEL_BUFFER_RESERVE_MIB = 256

    cmd = _launch(
        backend,
        gguf,
        gpu_memory_mode = "auto",
        tensor_parallel = True,
        tensor_split = [3, 1],
        gpu_ids = [0, 1],
        n_ctx = 4096,
    )["cmd"]

    assert backend.tensor_parallel is True
    assert "--split-mode" in cmd
    assert cmd[cmd.index("--split-mode") + 1] == "tensor"
    assert "--tensor-split" in cmd
    assert cmd[cmd.index("--tensor-split") + 1] == "3,1"


def test_auto_tensor_parallel_drops_user_split_when_it_exceeds_budget(tmp_path):
    """Auto drops a user ratio that overshoots a GPU's budget, even when an even split fits."""
    backend, gguf = _backend_non_vulkan(
        tmp_path,
        memory = [(0, 16_000, 16_000), (1, 16_000, 16_000)],
    )
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda *args, **kwargs: 0
    backend._compute_buffer_ctx_bytes = lambda *args, **kwargs: 0
    backend._get_gguf_size_bytes = lambda _path: 25 * 1024**3
    backend._TENSOR_PARALLEL_BUFFER_RESERVE_MIB = 256

    cmd = _launch(
        backend,
        gguf,
        gpu_memory_mode = "auto",
        tensor_parallel = True,
        tensor_split = [3, 1],
        gpu_ids = [0, 1],
        n_ctx = 4096,
    )["cmd"]

    assert backend.tensor_parallel is True
    assert cmd[cmd.index("--split-mode") + 1] == "tensor"
    assert "--tensor-split" not in cmd


def test_auto_tensor_parallel_records_split_for_reload_matching(tmp_path):
    """Record the requested ratio, normalized, not the emitted list; see _auto_split_fingerprint."""
    backend, gguf = _backend_non_vulkan(
        tmp_path,
        memory = [(0, 24_000, 24_000), (1, 24_000, 24_000)],
    )
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda *args, **kwargs: 0
    backend._compute_buffer_ctx_bytes = lambda *args, **kwargs: 0
    backend._get_gguf_size_bytes = lambda _path: 1 * 1024**3
    backend._TENSOR_PARALLEL_BUFFER_RESERVE_MIB = 256

    _launch(
        backend,
        gguf,
        gpu_memory_mode = "auto",
        tensor_parallel = True,
        tensor_split = [3, 1],
        gpu_ids = [0, 1],
        n_ctx = 4096,
    )

    assert backend._auto_tensor_split == (0.75, 0.25)
    assert backend.tensor_split == [0.75, 0.25]

    def _intent(split):
        return GgufLoadIntent(
            gguf_path = str(gguf),
            model_identifier = "test",
            gpu_memory_mode = "auto",
            tensor_parallel = True,
            tensor_split = split,
            gpu_ids = [0, 1],
            n_ctx = 4096,
        )

    assert backend.adopt_load_intent_if_matched(_intent([3, 1])) is True
    assert backend.adopt_load_intent_if_matched(_intent([6, 2])) is True
    assert backend.adopt_load_intent_if_matched(_intent([1, 3])) is False

    intent_same = GgufLoadIntent(
        model_identifier = "test",
        gpu_memory_mode = "auto",
        tensor_parallel = True,
        tensor_split = (3, 1),
        gpu_ids = (0, 1),
        n_ctx = 4096,
    )
    intent_changed = GgufLoadIntent(
        model_identifier = "test",
        gpu_memory_mode = "auto",
        tensor_parallel = True,
        tensor_split = (1, 3),
        gpu_ids = (0, 1),
        n_ctx = 4096,
    )
    assert backend._runtime_matches_intent(intent_same, None) is True
    assert backend._runtime_matches_intent(intent_changed, None) is False


def _mixed_vulkan(tmp_path, monkeypatch, memory):
    """A 30 GiB GGUF on a host with 4 GiB of RAM left, full manual offload."""
    backend, gguf = _backend(tmp_path, vulkan = True, memory = memory)
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: 30 * 1024**3
    backend._n_layers = 32
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 4 * 1024)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 32 * 1024)
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))
    return backend, gguf


@pytest.mark.parametrize(
    "extras",
    [["--split-mode", "none", "--main-gpu", "0"], ["-sm", "none"]],
    ids = ["with-main-gpu", "bare"],
)
def test_split_mode_none_leaves_a_second_device_heap_uncredited(tmp_path, monkeypatch, extras):
    """Split mode none cannot select a shared heap among multiple devices."""
    backend, gguf = _mixed_vulkan(tmp_path, monkeypatch, [(0, 6 * 1024, 8 * 1024), (1, 94641, 0)])

    _launch_warns(
        backend,
        gguf,
        gpu_memory_mode = "manual",
        gpu_layers = 33,
        extra_args = ["--device", "Vulkan0,Vulkan1", *extras],
    )


def test_an_unpinned_launch_beside_a_discrete_card_leaves_the_heap_uncredited(
    tmp_path, monkeypatch
):
    """llama.cpp drops integrated GPUs when its own device list finds a discrete one."""
    backend, gguf = _mixed_vulkan(tmp_path, monkeypatch, [(0, 94641, 0), (1, 6 * 1024, 8 * 1024)])

    _launch_warns(backend, gguf, gpu_memory_mode = "manual", gpu_layers = 33)


def test_a_pin_still_reaches_the_heap_beside_a_discrete_card(tmp_path, monkeypatch):
    """Naming the shared device puts it back in llama.cpp's list."""
    backend, gguf = _mixed_vulkan(tmp_path, monkeypatch, [(0, 94641, 0), (1, 6 * 1024, 8 * 1024)])

    assert _launch(
        backend,
        gguf,
        gpu_memory_mode = "manual",
        gpu_layers = 33,
        extra_args = ["--device", "Vulkan0"],
    )["cmd"]


def test_split_mode_none_still_credits_a_lone_shared_device(tmp_path, monkeypatch):
    """A lone shared device remains reachable under split mode none."""
    backend, gguf = _mixed_vulkan(tmp_path, monkeypatch, [(0, 94641, 0)])

    assert _launch(
        backend,
        gguf,
        gpu_memory_mode = "manual",
        gpu_layers = 33,
        extra_args = ["--split-mode", "none"],
    )["cmd"]


def test_vulkan_igpu_heap_does_not_bypass_a_cgroup_limit(tmp_path, monkeypatch):
    """A shared Vulkan heap remains subject to the process cgroup limit."""
    backend, gguf = _backend_non_vulkan(tmp_path, vulkan = True, memory = [(0, 64 * 1024, 0)])
    _restore_host_guard(backend)
    backend._apu_ram_shortfall_message = LlamaCppBackend._apu_ram_shortfall_message
    backend._get_gguf_size_bytes = lambda _path: 20 * 1024**3
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 64 * 1024)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: 8 * 1024)
    )

    _launch(backend, gguf)
    assert "unified-memory APU" in (backend.last_load_warning or "")


def test_a_card_resident_model_is_not_refused_by_a_container_ceiling(tmp_path, monkeypatch):
    """A card-resident model is independent of the cgroup memory budget."""
    backend, gguf = _offload_backend(
        tmp_path,
        gguf_gb = 23.4,
        free_mib = 24 * 1024,
        avail_mib = 1024,
        monkeypatch = monkeypatch,
    )
    backend._apu_ram_shortfall_message = LlamaCppBackend._apu_ram_shortfall_message
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: 1024))

    assert _launch(backend, gguf)["cmd"]


def test_unknown_available_ram_abstains(tmp_path, monkeypatch):
    backend, gguf = _offload_backend_std(tmp_path, avail_mib = None, monkeypatch = monkeypatch)

    assert _launch(backend, gguf)["cmd"]


def test_an_unsized_model_abstains(tmp_path, monkeypatch):
    """A GGUF whose size cannot be read leaves nothing to price."""
    backend, gguf = _offload_backend_std(tmp_path, monkeypatch = monkeypatch)
    backend._get_gguf_size_bytes = lambda _path: (_ for _ in ()).throw(OSError("stat failed"))

    assert _launch(backend, gguf)["cmd"]


@pytest.mark.parametrize(
    "extra_args",
    [
        ["-ngl", "0"],
        ["--mlock"],
        ["--no-mmap"],
        ["--device", "none"],
        ["--no-kv-offload"],
    ],
    ids = ["zero-layers", "mlock", "no-mmap", "cpu-device", "cpu-kv"],
)
def test_placement_flags_never_turn_an_allowed_load_into_a_refusal(
    tmp_path, monkeypatch, extra_args
):
    """Placement flags could only add refusals if read, so the floor leaves them out."""
    backend, gguf = _offload_backend_std(tmp_path, avail_mib = 64_000, monkeypatch = monkeypatch)

    assert _launch(backend, gguf, extra_args = extra_args)["cmd"]


def test_the_guard_reads_the_model_the_child_opens(tmp_path, monkeypatch):
    """Size from the argv path, not the planner's pick: a rewritten -m is priced as launched."""
    seen = []
    backend, gguf = _offload_backend_std(tmp_path, monkeypatch = monkeypatch)
    real_size = backend._get_gguf_size_bytes

    def _record(path):
        seen.append(str(path))
        return real_size(path)

    backend._get_gguf_size_bytes = _record
    _launch_warns(backend, gguf)

    assert str(gguf) in seen


def test_the_env_escape_is_now_a_no_op_that_only_silences_the_warning(tmp_path, monkeypatch):
    """UNSLOTH_ALLOW_HOST_OFFLOAD now only silences the warning; both arms must still load."""
    warned, gguf = _offload_backend_std(tmp_path, monkeypatch = monkeypatch)
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)
    assert "--fit" in _launch(warned, gguf)["cmd"]
    assert "does not fit in GPU memory" in (warned.last_load_warning or "")

    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    allowed, gguf2 = _offload_backend_std(allowed_dir, monkeypatch = monkeypatch)
    monkeypatch.setenv("UNSLOTH_ALLOW_HOST_OFFLOAD", "1")
    assert "--fit" in _launch(allowed, gguf2)["cmd"]
    assert allowed.last_load_warning is None


def test_a_wildly_oversized_model_still_loads(tmp_path, monkeypatch):
    """A shortfall must never refuse a load; the cost is reported, not enforced, however large the gap."""
    backend, gguf = _offload_backend(
        tmp_path,
        gguf_gb = 67.6,
        free_mib = 14_848,
        avail_mib = 51_000,
        monkeypatch = monkeypatch,
    )
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)

    assert _launch(backend, gguf)["cmd"], "the oversized load never spawned llama-server"
    assert "does not fit in GPU memory" in (backend.last_load_warning or "")


# Upstream mmaps only for mmap/mmap+mlock/auto; `none`/`mlock` read every byte into a buffer.
_UNMAPPED_ARGV = [
    ["--no-mmap"],
    ["--load-mode", "none"],
    ["--load-mode=none"],
    ["--no-direct-io"],
]
_UNMAPPED_IDS = ["no-mmap", "load-mode-none", "load-mode-none-equals", "no-direct-io"]


@pytest.mark.parametrize("extra_args", _UNMAPPED_ARGV, ids = _UNMAPPED_IDS)
def test_an_oversized_unmapped_load_is_remapped_instead_of_refused(
    tmp_path, monkeypatch, extra_args
):
    """Launch with pageable argv and a warning naming the override, not a silent undo."""
    backend, gguf = _offload_backend_std(tmp_path, monkeypatch = monkeypatch)
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)

    cmd = _launch(backend, gguf, extra_args = extra_args)["cmd"]

    assert cmd, "the unmapped oversized load never spawned llama-server"
    assert not _unmapped_tokens(cmd), f"the child still loads unmapped: {cmd}"
    assert "memory mapping instead" in (backend.last_load_warning or "")


@pytest.mark.parametrize("extra_args", _UNMAPPED_ARGV, ids = _UNMAPPED_IDS)
def test_an_unmapped_load_that_fits_is_left_exactly_as_asked(tmp_path, monkeypatch, extra_args):
    """The control. Same request on a host with room: no shortfall, so nothing is
    overridden and no warning is invented. Loading unmapped is a legitimate choice."""
    backend, gguf = _offload_backend_std(tmp_path, avail_mib = 64_000, monkeypatch = monkeypatch)

    cmd = _launch(backend, gguf, extra_args = extra_args)["cmd"]

    assert _unmapped_tokens(cmd) == list(
        extra_args
    ), f"the fitting load lost the mode it asked for: {cmd}"
    assert backend.last_load_warning is None


@pytest.mark.parametrize("keep_lock", [False, True], ids = ["default", "kill-switch"])
def test_the_override_maps_a_lock_and_drops_it_unless_kept(tmp_path, monkeypatch, keep_lock):
    """`mlock` is unmapped too, and also says "keep this in RAM". Locking a load larger than
    the RAM left is an OOM kill (mmap+mlock pins every page), so the override maps it
    unlocked; UNSLOTH_OVERSIZED_KEEP_MLOCK=1 carries the lock onto mmap+mlock as before."""
    backend, gguf = _offload_backend_std(tmp_path, monkeypatch = monkeypatch)
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)
    if keep_lock:
        monkeypatch.setenv("UNSLOTH_OVERSIZED_KEEP_MLOCK", "1")
    else:
        monkeypatch.delenv("UNSLOTH_OVERSIZED_KEEP_MLOCK", raising = False)

    cmd = _launch(backend, gguf, extra_args = ["--load-mode", "mlock"])["cmd"]

    assert cmd, "the unmapped oversized load never spawned llama-server"
    _modes = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--load-mode" and i + 1 < len(cmd)]
    assert _modes == (["mmap+mlock"] if keep_lock else ["mmap"]), cmd
    assert "memory mapping instead" in (backend.last_load_warning or "")
    assert ("without the lock" in (backend.last_load_warning or "")) is not keep_lock


def test_the_override_reaches_the_env_twin_llama_cpp_reads_first(tmp_path, monkeypatch):
    """llama.cpp reads LLAMA_ARG_* before argv, so the env twin of the override must be set too."""
    backend, gguf = _offload_backend_std(tmp_path, monkeypatch = monkeypatch)
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)
    monkeypatch.setenv("LLAMA_ARG_NO_MMAP", "1")

    launched = _launch(backend, gguf)

    assert launched["cmd"], "the unmapped oversized load never spawned llama-server"
    assert "LLAMA_ARG_NO_MMAP" not in launched["env"]
    assert "memory mapping instead" in (backend.last_load_warning or "")


def _override_log(monkeypatch):
    """Collect the pageable-override log line. structlog, so caplog cannot see it."""
    import core.inference.llama_cpp as llama_cpp

    lines = []
    monkeypatch.setattr(
        llama_cpp.logger,
        "warning",
        lambda msg, *a, **kw: lines.append(msg % a if a else msg),
    )
    return lines


@pytest.mark.parametrize("extra_args", _UNMAPPED_ARGV, ids = _UNMAPPED_IDS)
def test_the_warning_opt_out_never_disables_the_pageable_override(
    tmp_path, monkeypatch, extra_args
):
    """UNSLOTH_ALLOW_HOST_OFFLOAD only silences the warning; the pageable override must still apply."""
    backend, gguf = _offload_backend_std(tmp_path, monkeypatch = monkeypatch)
    monkeypatch.setenv("UNSLOTH_ALLOW_HOST_OFFLOAD", "1")
    logged = _override_log(monkeypatch)

    cmd = _launch(backend, gguf, extra_args = extra_args)["cmd"]

    assert cmd, "the unmapped oversized load never spawned llama-server"
    assert not _unmapped_tokens(cmd), f"the opt-out left the child loading unmapped: {cmd}"
    assert backend.last_load_warning is None
    assert [line for line in logged if "Overriding the unmapped load mode" in line], logged


@pytest.mark.parametrize("extra_args", _UNMAPPED_ARGV, ids = _UNMAPPED_IDS)
def test_the_opt_out_on_a_fitting_unmapped_load_changes_nothing(tmp_path, monkeypatch, extra_args):
    """With the opt-out set and room to run, the load stays as asked and logs no override."""
    backend, gguf = _offload_backend_std(tmp_path, avail_mib = 64_000, monkeypatch = monkeypatch)
    monkeypatch.setenv("UNSLOTH_ALLOW_HOST_OFFLOAD", "1")
    logged = _override_log(monkeypatch)

    cmd = _launch(backend, gguf, extra_args = extra_args)["cmd"]

    assert _unmapped_tokens(cmd) == list(extra_args), f"the fitting load lost its mode: {cmd}"
    assert backend.last_load_warning is None
    assert not [line for line in logged if "Overriding the unmapped load mode" in line], logged


def _apu_backend(tmp_path, *, gguf_gb, avail_mib, monkeypatch):
    """On a ROCm APU the GPU pool is system RAM, so only the APU preflight sees the shortfall."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 60_000, 60_000)])
    backend._get_gguf_size_bytes = lambda _path: int(gguf_gb * 1024**3)
    backend._amd_apu_wants_unified_memory = lambda *_a, **_kw: True
    backend._apu_ram_shortfall_message = LlamaCppBackend._apu_ram_shortfall_message
    # Nothing pinned, so the preflight re-asks the gate; no marker here, so it abstains.
    backend._arch_gate_survivors = lambda _binary = None: []
    backend._select_gpus = lambda *args, **kw: (None, True)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail_mib)
    )
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)
    return backend, gguf


def _windows_apu_backend(
    tmp_path,
    monkeypatch,
    *,
    carve_gb,
    pal_pool_gb,
    model_gb,
    ple_gb,
    used_gb = 0.5,
):
    """Strix Halo on Windows: 21 GB of RAM left to Windows, the rest a BIOS carve-out."""
    import utils.hardware.hardware as hw

    backend, gguf = _apu_backend(
        tmp_path, gguf_gb = model_gb, avail_mib = 21 * 1024, monkeypatch = monkeypatch
    )
    backend._read_gguf_metadata = lambda _path: setattr(backend, "_n_layers", 48)
    named = {"token_embd.weight": int(0.6 * 1024**3), "output.weight": int(0.6 * 1024**3)}
    if ple_gb:
        named["per_layer_token_embd.weight"] = int(ple_gb * 1024**3)
    named["blk.0.ffn_up_exps.weight"] = int(model_gb * 1024**3) - sum(named.values())
    backend._gguf_tensor_scan = lambda _path: ("qwen4exp", dict(named), 0)
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(supports_load_mode = True, supports_lazy_mode = True, lazy_mode_flag = "--lazy-mode")
    monkeypatch.setattr(LlamaCppBackend, "probe_server_capabilities", lambda *a, **k: caps)
    monkeypatch.setattr(llama_cpp_module.sys, "platform", "win32")
    # PAL's HIP total adds part of the shared heap, so it must never be read as the carve-out.
    monkeypatch.setattr(
        LlamaCppBackend,
        "_rocm_selected_pool_mib",
        staticmethod(lambda _gpu_indices = None: int(pal_pool_gb * 1024)),
    )
    backend._windows_apu_gpu_used_bytes = lambda: (None if used_gb is None else used_gb * 1024**3)
    record = {
        "name": "AMD Radeon(TM) 8060S Graphics",
        "dedicated_memory_bytes": int(carve_gb * 1024**3),
    }
    monkeypatch.setattr(
        hw,
        "_windows_amd_adapter_records_by_luid",
        lambda vendor_id = None, distinguish_failure = False: (
            {1: record} if vendor_id == hw._AMD_PCI_VENDOR_ID else {}
        ),
    )
    return backend, gguf


_W96 = dict(carve_gb = 96, pal_pool_gb = 107.87)


@pytest.mark.parametrize(
    "setup, extra_args, keeps_none",
    [
        (dict(_W96, model_gb = 97.12, ple_gb = 36.4), ["-lzm", "on-direct", "-ngl", "49"], True),
        (dict(_W96, model_gb = 97.12, ple_gb = 36.4), ["-lzm", "on", "-ngl", "49"], True),
        (dict(_W96, model_gb = 62, ple_gb = 0), ["-ngl", "49"], True),
        # A resident table stays in Windows RAM however many layers go to the GPU.
        (dict(_W96, model_gb = 97.12, ple_gb = 36.4), ["-lzm", "off", "-ngl", "49"], False),
        # A 32 GB carve-out under an 89 GB HIP total: the overflow lands in shared Windows RAM.
        (dict(carve_gb = 32, pal_pool_gb = 89.465, model_gb = 62, ple_gb = 0), ["-ngl", "49"], False),
        (dict(_W96, model_gb = 62, ple_gb = 0), ["-ngl", "24"], False),
        # Another workload holds 60 GiB of the carve-out, or its occupancy is unreadable.
        (dict(_W96, model_gb = 62, ple_gb = 0, used_gb = 60), ["-ngl", "49"], False),
        (dict(_W96, model_gb = 62, ple_gb = 0, used_gb = None), ["-ngl", "49"], False),
        (
            dict(_W96, model_gb = 62, ple_gb = 0),
            ["-ngl", "49", "--split-mode", "none", "--main-gpu", "-1"],
            False,
        ),
    ],
    ids = [
        "on_direct",
        "lazy_on",
        "dense",
        "lazy_off",
        "carve32",
        "partial",
        "occupied",
        "occupancy_unknown",
        "cpu_child",
    ],
)
def test_windows_rocm_apu_full_offload_prices_the_carve_out_apart_from_ram(
    tmp_path, monkeypatch, setup, extra_args, keeps_none
):
    """#17605: weights in a Strix Halo carve-out are not Windows RAM, so --load-mode none stays."""
    backend, gguf = _windows_apu_backend(tmp_path, monkeypatch, **setup)

    cmd = _launch(backend, gguf, extra_args = ["--load-mode", "none", "--fit", "off", *extra_args])[
        "cmd"
    ]

    assert (_unmapped_tokens(cmd) == ["--load-mode", "none"]) is keeps_none, cmd
    assert ("unified-memory APU" in (backend.last_load_warning or "")) is not keeps_none


@pytest.mark.parametrize(
    "dedicated, shared, expected",
    [
        ([("luid_0x1_phys_0", 2.0 * 1024**3)], [("luid_0x1_phys_0", 1.0 * 1024**3)], 3.0 * 1024**3),
        ([("luid_0x1_phys_0", 1024.0)], [], 64 * 1024**2),
        (None, [], None),
        ([], [], None),
    ],
    ids = ["busy", "idle_under_floor", "unreadable", "no_adapters"],
)
def test_windows_apu_gpu_used_bytes(monkeypatch, dedicated, shared, expected):
    import utils.hardware.hardware as hw
    monkeypatch.setattr(
        hw,
        "_rocm_windows_perf_counter_vram_by_adapter",
        lambda counter = "Dedicated Usage": dedicated if counter == "Dedicated Usage" else shared,
    )
    assert LlamaCppBackend._windows_apu_gpu_used_bytes() == expected


@pytest.mark.parametrize(
    "env_name", ["GGML_CUDA_ENABLE_UNIFIED_MEMORY", "UNSLOTH_ENABLE_UNIFIED_MEMORY"]
)
def test_windows_rocm_apu_managed_memory_gets_no_carve_out_credit(tmp_path, monkeypatch, env_name):
    """Managed allocations are host-backed, so they sit in Windows RAM whatever the carve-out."""
    backend, gguf = _windows_apu_backend(tmp_path, monkeypatch, **_W96, model_gb = 62, ple_gb = 0)
    monkeypatch.setenv(env_name, "1")

    cmd = _launch(backend, gguf, extra_args = ["--load-mode", "none", "--fit", "off", "-ngl", "49"])[
        "cmd"
    ]

    assert not _unmapped_tokens(cmd), cmd


@pytest.mark.parametrize(
    "gpu_layers, n_cpu_moe, keeps_none",
    [(99, 0, True), (-1, 0, False), (99, 48, False)],
    ids = ["manual_all", "manual_auto_is_fitter", "manual_cpu_moe"],
)
def test_windows_rocm_apu_manual_placement_matches_the_launch(
    tmp_path, monkeypatch, gpu_layers, n_cpu_moe, keeps_none
):
    """Manual -1 is the fitter's call and CPU experts stay in RAM, so neither earns the credit."""
    backend, gguf = _windows_apu_backend(tmp_path, monkeypatch, **_W96, model_gb = 62, ple_gb = 0)

    def metadata(_path):
        backend._n_layers, backend._n_experts = 48, 128

    backend._read_gguf_metadata = metadata
    cmd = _launch(
        backend,
        gguf,
        extra_args = ["--load-mode", "none"],
        gpu_memory_mode = "manual",
        gpu_layers = gpu_layers,
        n_cpu_moe = n_cpu_moe,
    )["cmd"]

    assert (_unmapped_tokens(cmd) == ["--load-mode", "none"]) is keeps_none, cmd


@pytest.mark.parametrize("extra_args", _UNMAPPED_ARGV, ids = _UNMAPPED_IDS)
def test_an_oversized_unmapped_apu_load_is_paged_before_it_launches(
    tmp_path, monkeypatch, extra_args
):
    """The APU shortfall is the condition that drives the override, not whichever guard worded it first."""
    backend, gguf = _apu_backend(
        tmp_path, gguf_gb = 64.6, avail_mib = 46 * 1024, monkeypatch = monkeypatch
    )

    cmd = _launch(backend, gguf, extra_args = extra_args)["cmd"]

    assert cmd, "the unmapped oversized APU load never spawned llama-server"
    assert not _unmapped_tokens(cmd), f"the APU child still loads unmapped: {cmd}"
    assert "unified-memory APU" in (backend.last_load_warning or "")
    assert "memory mapping instead" in (backend.last_load_warning or "")


@pytest.mark.parametrize("extra_args", _UNMAPPED_ARGV, ids = _UNMAPPED_IDS)
def test_an_unmapped_apu_load_that_fits_is_left_exactly_as_asked(tmp_path, monkeypatch, extra_args):
    """Control: no shortfall on a fitting APU, so the mode stays and no warning is added."""
    backend, gguf = _apu_backend(
        tmp_path, gguf_gb = 64.6, avail_mib = 92 * 1024, monkeypatch = monkeypatch
    )

    cmd = _launch(backend, gguf, extra_args = extra_args)["cmd"]

    assert _unmapped_tokens(cmd) == list(extra_args), f"the fitting APU load lost it: {cmd}"
    assert backend.last_load_warning is None


_GiB = 1024**3
# The DeepSeek-V4.1-Flash UD-IQ1_S Engram table: 256 x 768022850 IQ4_NL rows.
_DEEPSEEK41_TABLE = 110_595_290_400


def _igpu_backend(
    tmp_path,
    monkeypatch,
    *,
    avail_mib,
    gguf_gb = 216.97,
    table = _DEEPSEEK41_TABLE,
    igpu = True,
    load_mode_auto = True,
):
    """An integrated CUDA SoC (RTX Spark N1X, DGX Spark): both auto modes resolve off."""
    backend, gguf = _apu_backend(
        tmp_path, gguf_gb = gguf_gb, avail_mib = avail_mib, monkeypatch = monkeypatch
    )
    backend._lazy_auto_resolves_off = lambda **_kw: igpu
    backend._gguf_tensor_scan = lambda _path: (
        "deepseek41",
        {
            "per_layer_token_embd.weight": table,
            "blk.0.ffn_up_exps.weight": int(gguf_gb * _GiB) - table,
        },
        0,
    )
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(
        supports_load_mode = True,
        supports_load_mode_auto = load_mode_auto,
        supports_lazy_mode = True,
        lazy_mode_flag = "--lazy-mode",
    )
    monkeypatch.setattr(LlamaCppBackend, "probe_server_capabilities", lambda *a, **k: caps)
    return backend, gguf


from core.inference.llama_server_args import resolve_effective_load_state  # noqa: E402


@pytest.mark.parametrize(
    "extra_args, env",
    [(["--no-mmap"], {}), ([], {"LLAMA_ARG_NO_MMAP": "1"}), (["--load-mode=none"], {})],
    ids = ["no-mmap", "env-no-mmap", "load-mode-none-equals"],
)
def test_every_unmapped_selector_on_an_igpu_ends_up_mapped(tmp_path, monkeypatch, extra_args, env):
    """Removing the selector is not enough there: the mode the child resolves must be pageable."""
    backend, gguf = _igpu_backend(tmp_path, monkeypatch, avail_mib = 17 * 1024)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    launched = _launch(backend, gguf, extra_args = extra_args)

    assert (
        resolve_effective_load_state(launched["cmd"], launched["env"], auto_unmapped = True)[1]
        is False
    )
    assert "was set to load without memory mapping" in (backend.last_load_warning or "")


def _modes(cmd, flag):
    return [cmd[i + 1] for i, tok in enumerate(cmd) if tok == flag and i + 1 < len(cmd)]


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_an_oversized_igpu_load_left_on_auto_is_mapped_and_streams_its_table(
    tmp_path, monkeypatch, platform
):
    """On an iGPU auto is none, so a 217 GB model on auto read its 103 GiB table into one buffer."""
    monkeypatch.setattr(
        llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: platform == "win32"
    )
    backend, gguf = _igpu_backend(tmp_path, monkeypatch, avail_mib = 17 * 1024)
    logged = _override_log(monkeypatch)

    cmd = _launch(backend, gguf)["cmd"]

    assert _modes(cmd, "--load-mode") == ["mmap"], cmd
    assert _modes(cmd, "--lazy-mode") == ["on"], cmd
    assert resolve_effective_load_state(cmd, {}, auto_unmapped = True)[1] is False
    windows = platform == "win32"
    assert _modes(cmd, "--fit-target")[-1:] == (["16384"] if windows else []), cmd
    warning = backend.last_load_warning or ""
    assert warning.endswith(
        " Unsloth turned on memory mapping, which llama.cpp leaves off by default on this "
        "integrated GPU."
    ), warning
    assert "was set to load without memory mapping" not in warning
    override = [line for line in logged if "Overriding the unmapped load mode" in line]
    assert override and "Lookup tables: --lazy-mode on." in override[0], logged
    assert ("GPU headroom: --fit-target 16384." in override[0]) is windows, override
    assert backend._memory_state == (False, False)


def test_an_igpu_load_that_fits_keeps_llama_cpps_default(tmp_path, monkeypatch):
    """The control: room to run, so nothing is overridden; none is the faster load on an iGPU."""
    backend, gguf = _igpu_backend(tmp_path, monkeypatch, avail_mib = 400 * 1024)

    cmd = _launch(backend, gguf)["cmd"]

    assert "--load-mode" not in cmd and "--lazy-mode" not in cmd, cmd
    assert "--fit-target" not in cmd, cmd
    assert backend.last_load_warning is None


@pytest.mark.parametrize(
    "igpu, load_mode_auto",
    [(False, True), (True, False)],
    ids = ["discrete-gpu-auto-is-mmap", "build-without-auto"],
)
def test_auto_is_left_alone_where_it_already_maps(tmp_path, monkeypatch, igpu, load_mode_auto):
    """A device with mmap support, or a build whose default is mmap everywhere, already pages."""
    backend, gguf = _igpu_backend(
        tmp_path, monkeypatch, avail_mib = 17 * 1024, igpu = igpu, load_mode_auto = load_mode_auto
    )

    cmd = _launch(backend, gguf)["cmd"]

    assert "--load-mode" not in cmd and "--lazy-mode" not in cmd, cmd
    assert "--fit-target" not in cmd, cmd
    assert "memory mapping instead" not in (backend.last_load_warning or "")


def test_a_user_lazy_mode_survives_the_igpu_override(tmp_path, monkeypatch):
    """The mapping is owed, the lazy mode is the user's: only an unset one is restored."""
    backend, gguf = _igpu_backend(tmp_path, monkeypatch, avail_mib = 17 * 1024)

    cmd = _launch(backend, gguf, extra_args = ["--lazy-mode", "off"])["cmd"]

    assert _modes(cmd, "--load-mode") == ["mmap"], cmd
    assert _modes(cmd, "--lazy-mode") == ["off"], cmd


def test_a_user_fit_target_survives_the_igpu_override(tmp_path, monkeypatch):
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    backend, gguf = _igpu_backend(tmp_path, monkeypatch, avail_mib = 17 * 1024)

    cmd = _launch(backend, gguf, extra_args = ["--fit-target", "4096"])["cmd"]

    assert _modes(cmd, "--load-mode") == ["mmap"], cmd
    assert _modes(cmd, "--fit-target") == ["4096"], cmd


@pytest.mark.parametrize(
    "argv, env, user, expected",
    [
        (["--fit", "on"], {}, [], ["--fit-target", "16384"]),
        (["--fit", "on", "--fit-target", "3072"], {}, [], ["--fit-target", "18432"]),
        (["--fit", "off"], {}, [], []),
        (["--fit", "on", "--fit-target", "1024,2048"], {}, [], []),
        (["--fit", "on", "--fit-target", "4096"], {}, ["--fit-target", "4096"], []),
        (["--fit", "on"], {"LLAMA_ARG_FIT_TARGET": "2048"}, [], []),
        (["--fit", "on", "--device", "Vulkan0,Vulkan1"], {}, [], []),
        (["--fit", "on"], {"LLAMA_ARG_DEVICE": "Vulkan0,Vulkan1"}, [], []),
        (["--fit", "on", "--device", "Vulkan0,none"], {}, [], ["--fit-target", "16384"]),
        (["--fit", "on", "--rpc", "host:50052"], {}, [], []),
    ],
    ids = [
        "default",
        "adds-to-studio-margin",
        "fitter-off",
        "per-device-list",
        "user-argv",
        "user-env",
        "mixed-device-list",
        "mixed-device-env",
        "one-device-and-cpu",
        "rpc",
    ],
)
def test_the_igpu_fit_headroom(monkeypatch, argv, env, user, expected):
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    assert LlamaCppBackend._paged_fit_headroom_flags(argv, env, user) == expected
    assert LlamaCppBackend._paged_fit_headroom_flags(argv, env, user, gpu_count = 2) == []
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: False)
    assert LlamaCppBackend._paged_fit_headroom_flags(argv, env, user) == []


def test_the_igpu_fit_headroom_survives_the_per_device_margin(tmp_path, monkeypatch):
    """A non-default budget spells --fit-target per device at spawn; that rewrite keeps the headroom."""
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    monkeypatch.setattr(llama_cpp_module, "_active_vram_fraction", lambda: 0.9)
    monkeypatch.setattr(LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", True)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    backend, gguf = _igpu_backend(tmp_path, monkeypatch, avail_mib = 17 * 1024)
    LlamaCppBackend.probe_server_capabilities()["supports_fit_target"] = True

    cmd = _launch(backend, gguf)["cmd"]

    assert _modes(cmd, "--load-mode") == ["mmap"], cmd
    assert (
        float(_modes(cmd, "--fit-target")[-1]) > llama_cpp_module._IGPU_PAGED_FIT_HEADROOM_MIB
    ), cmd


@pytest.mark.parametrize(
    "is_vulkan_backend, gpu_id, expected",
    [(False, 0, "2868"), (False, 1, "16384"), (True, 0, "16384")],
    ids = ["integrated-cuda", "other-device", "vulkan-index-collision"],
)
def test_paged_fit_target_on_windows_integrated_cuda(
    monkeypatch, is_vulkan_backend, gpu_id, expected
):
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    monkeypatch.setattr(LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", True)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "_INTEGRATED_CUDA_IDS", {LlamaCppBackend._integrated_cuda_mask_key(): {0}}
    )

    # llama.cpp reads 18 GiB free. The Studio row has already subtracted its 1 GiB reserve.
    headroom = LlamaCppBackend._paged_fit_headroom_mib(
        [(gpu_id, 17 * 1024, 18 * 1024)], set(), is_vulkan_backend = is_vulkan_backend
    )
    flags = LlamaCppBackend._paged_fit_headroom_flags(
        ["--fit", "on"], {}, [], headroom_mib = headroom
    )

    assert flags == ["--fit-target", expected]


def _vulkan_carve_out_igpu_backend(
    tmp_path,
    monkeypatch,
    *,
    carve_out_mib,
    row_free_mib,
    used_mib = 0,
):
    """#18001: Radeon 780M on Windows with a 16 GiB carve-out; Vulkan reads 23161 MiB free."""
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    backend, gguf = _backend(tmp_path, vulkan = True, memory = [(0, row_free_mib, 0)])
    backend._get_gguf_size_bytes = lambda _path: int(6.24 * _GiB)
    backend._launch_host_shortfall_message = lambda *a, **k: "About 7 GB of this model ..."
    backend._lazy_auto_resolves_off = lambda **_kw: True
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(supports_load_mode = True, supports_load_mode_auto = True, supports_fit_target = True)
    monkeypatch.setattr(LlamaCppBackend, "probe_server_capabilities", lambda *a, **k: caps)
    carve_out = None if carve_out_mib is None else carve_out_mib * 1024 * 1024
    monkeypatch.setattr(
        LlamaCppBackend, "_igpu_dedicated_memory_bytes", staticmethod(lambda *_a, **_k: carve_out)
    )
    used = None if used_mib is None else used_mib * 1024 * 1024
    monkeypatch.setattr(LlamaCppBackend, "_igpu_dedicated_used_bytes", staticmethod(lambda: used))
    return backend, gguf


@pytest.mark.parametrize(
    "carve_out_mib, row_free_mib, used_mib, headroom",
    [
        (16 * 1024, 22137, 300, 23161 - (16 * 1024 - 300)),
        (16 * 1024, 14336, 8 * 1024, 15360 - 8 * 1024),
        (512, 22137, 300, llama_cpp_module._IGPU_PAGED_FIT_HEADROOM_MIB),
        (96 * 1024, 120 * 1024, 300, llama_cpp_module._IGPU_PAGED_FIT_HEADROOM_MIB),
        (None, 22137, 300, llama_cpp_module._IGPU_PAGED_FIT_HEADROOM_MIB),
        (16 * 1024, 22137, None, llama_cpp_module._IGPU_PAGED_FIT_HEADROOM_MIB),
        (24 * 1024, 22137, 0, 0),
    ],
    ids = [
        "780m-16g-carve-out",
        "carve-out-half-occupied",
        "auto-carve-out",
        "strix-halo-96g",
        "unreadable-carve-out",
        "unreadable-usage",
        "all-carve-out",
    ],
)
def test_the_paging_headroom_never_starves_the_carve_out(
    tmp_path, monkeypatch, carve_out_mib, row_free_mib, used_mib, headroom
):
    """A flat 15 GiB margin left a 780M's fit 7 GiB of its 16 GiB carve-out."""
    backend, gguf = _vulkan_carve_out_igpu_backend(
        tmp_path,
        monkeypatch,
        carve_out_mib = carve_out_mib,
        row_free_mib = row_free_mib,
        used_mib = used_mib,
    )
    logged = _override_log(monkeypatch)

    # The reporter's Manual mode with Auto layers hands placement to --fit.
    cmd = _launch(backend, gguf, gpu_memory_mode = "manual")["cmd"]

    assert _modes(cmd, "--load-mode") == ["mmap"], cmd
    assert any("Overriding the unmapped load mode" in line for line in logged), logged
    # The spawn passes only the last --fit-target, the one llama.cpp uses (#24472).
    margins = [float(v) for v in _modes(cmd, "--fit-target")]
    assert len(margins) == 1, cmd
    if not headroom:
        return
    assert margins[-1] >= headroom + llama_cpp_module._VRAM_FLOOR_RESERVE_MIB, cmd
    if carve_out_mib == 16 * 1024 and used_mib is not None:
        # llama.cpp fits into its raw free reading minus the last margin: the free carve-out.
        fits = row_free_mib + 1024 - margins[-1]
        assert carve_out_mib - used_mib - 1024 <= fits <= carve_out_mib - used_mib


def test_the_paging_headroom_cap_reads_only_a_lone_windows_vulkan_igpu(monkeypatch):
    full = llama_cpp_module._IGPU_PAGED_FIT_HEADROOM_MIB
    headroom = LlamaCppBackend._paged_fit_headroom_mib
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    monkeypatch.setattr(
        LlamaCppBackend, "_igpu_dedicated_memory_bytes", staticmethod(lambda *_a, **_k: 16 * _GiB)
    )
    monkeypatch.setattr(LlamaCppBackend, "_igpu_dedicated_used_bytes", staticmethod(lambda: 0))
    assert headroom([(0, 22137)], {0}) == 23161 - 16 * 1024
    assert headroom([(0, 22137)], set()) == full
    assert headroom([(0, 22137), (1, 8000)], {0}) == full
    assert headroom([], {0}) == full
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: False)
    assert headroom([(0, 22137)], {0}) == full
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)

    def unreadable(*_a, **_k):
        raise OSError("registry")

    monkeypatch.setattr(LlamaCppBackend, "_igpu_dedicated_memory_bytes", staticmethod(unreadable))
    assert headroom([(0, 22137)], {0}) == full

    flags = LlamaCppBackend._paged_fit_headroom_flags
    assert flags(["--fit", "on"], {}, [], headroom_mib = 0) == []
    pair = flags(["--fit", "on", "--fit-target", "512"], {}, [], headroom_mib = 6777)
    assert pair == ["--fit-target", "7289"]
    added = LlamaCppBackend._margins_with_paged_headroom({0: 512.0}, pair, headroom_mib = 6777)
    assert added == {0: 7289.0}
    cmd = ["-m", "x.gguf", "--fit-target", "512", *pair]
    withdrawn = LlamaCppBackend._withdraw_paged_headroom(cmd, added, pair, headroom_mib = 6777)
    assert withdrawn == (["-m", "x.gguf", "--fit-target", "512"], {0: 512.0})


@pytest.mark.parametrize(
    "gguf_gib, oversized",
    [(6.24, False), (11.3, False), (21.0, True)],
    ids = ["gemma-12b", "gpt-oss-20b", "past-the-pool"],
)
def test_a_fit_owned_vulkan_igpu_load_credits_what_the_fitter_can_place(
    tmp_path, monkeypatch, gguf_gib, oversized
):
    """#18001: Manual mode with Auto layers (--fit on) priced a 780M's whole model as host RAM."""
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    backend, gguf = _backend(tmp_path, vulkan = True, memory = [(0, 22137, 0)])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(gguf_gib * _GiB)
    backend._lazy_auto_resolves_off = lambda **_kw: True
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(supports_load_mode = True, supports_load_mode_auto = True, supports_fit_target = True)
    monkeypatch.setattr(LlamaCppBackend, "probe_server_capabilities", lambda *a, **k: caps)
    monkeypatch.setattr(LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 7843))
    monkeypatch.setattr(LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 15992))
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))
    monkeypatch.setattr(
        LlamaCppBackend, "_igpu_dedicated_memory_bytes", staticmethod(lambda *_a, **_k: 16 * _GiB)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_igpu_dedicated_used_bytes", staticmethod(lambda: 300 * 1024 * 1024)
    )
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)

    cmd = _launch(backend, gguf, gpu_memory_mode = "manual")["cmd"]

    warning = backend.last_load_warning or ""
    if oversized:
        assert _modes(cmd, "--load-mode") == ["mmap"], cmd
        assert "does not fit in GPU memory" in warning, warning
    else:
        assert _modes(cmd, "--load-mode") == [], cmd
        assert "does not fit in GPU memory" not in warning, warning


@pytest.mark.parametrize(
    "argv, env, expected",
    [
        (["--fit", "on"], {}, True),
        (["--fit", "on", "-ngl", "-1"], {}, True),
        (["--fit", "on", "-ngl", "20"], {}, False),
        (["--fit", "on"], {"LLAMA_ARG_N_GPU_LAYERS": "0"}, False),
        (["--fit", "on"], {"LLAMA_ARG_N_GPU_LAYERS": "20"}, False),
        (["--fit", "on"], {"LLAMA_ARG_N_GPU_LAYERS": "all"}, True),
        (["--fit", "on"], {"LLAMA_ARG_N_GPU_LAYERS": "auto"}, True),
        (["--fit", "off"], {}, False),
        (["--fit", "on", "--device", "none"], {}, False),
    ],
)
def test_the_fitter_owns_igpu_placement_only_without_a_layer_cap(argv, env, expected):
    backend = LlamaCppBackend()
    backend._n_layers = 48
    assert backend._fit_may_place_every_layer(argv, env) is expected


def test_a_per_device_fit_target_charges_the_igpu_its_largest_margin(monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_igpu_backed_usable_mib", staticmethod(lambda f: f))
    backend = LlamaCppBackend()
    backend._n_layers = 48
    rows = [(0, 8000), (1, 22137)]
    argv = ["--fit", "on", "--device", "Vulkan0,Vulkan1", "--fit-target", "512,23000"]
    pool, _bytes = backend._shared_heap_budget(rows, {1}, 10 * _GiB, argv, {})
    assert pool == max(0, 22137 + 1024 - 23000)
    pool, _bytes = backend._shared_heap_budget(rows, {1}, 10 * _GiB, ["--fit", "on"], {})
    assert pool == 0
    pool, _bytes = backend._shared_heap_budget(
        [(1, 22137)], {1}, 10 * _GiB, ["--fit", "on", "--fit-target", "512"], {}
    )
    assert pool == 22137


def test_the_igpu_dedicated_usage_is_read_for_the_carve_out_adapter(monkeypatch):
    import utils.hardware.hardware as hw

    luid = (0x1 << 32) | 0xAD4C
    records = {luid: {"name": "AMD Radeon 780M Graphics", "dedicated_memory_bytes": 16 * _GiB}}
    samples = [
        ("luid_0x00000001_0x0000AD4C_phys_0", 2 * _GiB),
        ("luid_0x00000000_0x00001111_phys_0", 5 * _GiB),
    ]
    monkeypatch.setattr(hw, "_windows_amd_adapter_records_by_luid", lambda *_a, **_k: records)
    monkeypatch.setattr(hw, "_rocm_windows_perf_counter_vram_by_adapter", lambda *_a: samples)
    assert LlamaCppBackend._igpu_dedicated_used_bytes() == 2 * _GiB
    monkeypatch.setattr(hw, "_rocm_windows_perf_counter_vram_by_adapter", lambda *_a: None)
    assert LlamaCppBackend._igpu_dedicated_used_bytes() is None
    monkeypatch.setattr(hw, "_rocm_windows_perf_counter_vram_by_adapter", lambda *_a: samples)
    two = {luid: records[luid], luid + 1: records[luid]}
    monkeypatch.setattr(hw, "_windows_amd_adapter_records_by_luid", lambda *_a, **_k: two)
    assert LlamaCppBackend._igpu_dedicated_used_bytes() is None


def test_a_retry_off_the_igpu_withdraws_the_paging_headroom():
    """The arch-crash respawn on a discrete sibling must not keep the iGPU's 15 GiB margin."""
    import inspect

    headroom = ["--fit-target", "16384"]
    cmd = ["-m", "x.gguf", "--fit-target", "1024", "--load-mode", "mmap", *headroom]
    added = LlamaCppBackend._margins_with_paged_headroom({0: 1024.0, 1: 2048.0}, headroom)
    assert added == {0: 16384.0, 1: 17408.0}
    out, margins = LlamaCppBackend._withdraw_paged_headroom(cmd, added, headroom)
    assert out == ["-m", "x.gguf", "--fit-target", "1024", "--load-mode", "mmap"]
    assert margins == {0: 1024.0, 1: 2048.0}
    assert LlamaCppBackend._withdraw_paged_headroom(cmd, None, []) == (cmd, None)

    src = inspect.getsource(LlamaCppBackend.load_model)
    retry = src[src.index("_retry_auto_unmapped = self._auto_load_mode_unmapped(") :]
    withdraw = retry.index("if _paged_headroom and not _retry_auto_unmapped:")
    assert withdraw < retry.index("self._page_an_oversized_unmapped_load(")
    assert "auto_unmapped = _retry_auto_unmapped" in retry


def _hip_apu(
    monkeypatch,
    *,
    free_mib,
    carve_mib = 512,
    used_mib = 0,
    unified = frozenset({0}),
    shared_cap_mib = None,
    listed = "apu",
):
    """A Windows ROCm APU that llama-server lists with ``free_mib`` (PAL adds the shared heap)."""
    if listed == "apu":
        name = "AMD Radeon(TM) 8060S Graphics"
        listed = [("ROCm0", f"{name} ({free_mib + 151} MiB, {free_mib} MiB free)")]
    calls = []
    monkeypatch.setattr(
        LlamaCppBackend,
        "_run_list_device_rows",
        staticmethod(lambda binary, env = None, timeout = 30: calls.append(timeout) or listed),
    )
    monkeypatch.setattr(LlamaCppBackend, "_LISTED_ROCM_FREE", None)
    monkeypatch.setattr(llama_cpp_module.sys, "platform", "win32")
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set(unified))
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_igpu_dedicated_memory_bytes",
        staticmethod(lambda *_a, **_kw: None if carve_mib is None else carve_mib * 1024**2),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_windows_apu_gpu_used_bytes",
        staticmethod(lambda: None if used_mib is None else used_mib * 1024**2),
    )
    monkeypatch.setattr(LlamaCppBackend, "_WINDOWS_APU_CARVE_OUT_FREE", None)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_windows_hip_apu_shared_cap_free_mib",
        staticmethod(lambda: shared_cap_mib),
    )
    for name in (
        "GGML_CUDA_ENABLE_UNIFIED_MEMORY",
        "UNSLOTH_ENABLE_UNIFIED_MEMORY",
        "UNSLOTH_DISABLE_UNIFIED_MEMORY",
    ):
        monkeypatch.delenv(name, raising = False)
    return calls


def test_the_unbacked_part_of_a_strix_halo_hip_reading(monkeypatch):
    """#18316: 110079 MiB HIP free on a 64 GB machine with 54335 MiB available."""
    _hip_apu(monkeypatch, free_mib = 110_079)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 54_335)
    )
    assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server") == (
        110_079 - 54_335 - 512,
        54_335 + 512,
    )
    # A reading RAM can back, a second device, a discrete card, or another OS: no lift.
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 120_000)
    )
    assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server") == (0, 110_079)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 54_335)
    )
    assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0, 1], "llama-server") == (0, None)
    assert LlamaCppBackend._rocm_apu_unbacked_free_mib([1], "llama-server") == (0, None)
    monkeypatch.setattr(LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: None))
    assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server") == (0, None)
    monkeypatch.setattr(llama_cpp_module.sys, "platform", "linux")
    assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server") == (0, None)


def test_an_unreadable_carve_out_keeps_the_plain_headroom(monkeypatch):
    """128 GB Strix Halo with a 96 GiB carve-out: unknown must not count as none."""
    _hip_apu(monkeypatch, free_mib = 110_301, carve_mib = 98_128)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 4_603)
    )
    assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server") == (
        110_301 - 4_603 - 98_128,
        4_603 + 98_128,
    )
    _hip_apu(monkeypatch, free_mib = 110_301, carve_mib = None)
    assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server") == (0, None)


def test_a_used_carve_out_backs_nothing(monkeypatch):
    """Dedicated memory another model holds is not free."""
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 54_335)
    )
    _hip_apu(monkeypatch, free_mib = 110_079, carve_mib = 8 * 1024, used_mib = 6 * 1024)
    backed = 54_335 + 2 * 1024
    assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server") == (
        110_079 - backed,
        backed,
    )
    _hip_apu(monkeypatch, free_mib = 110_079, carve_mib = 8 * 1024, used_mib = None)
    assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server") == (0, None)


@pytest.mark.parametrize(
    "name, child_env",
    [
        ("UNSLOTH_ENABLE_UNIFIED_MEMORY", {}),
        ("GGML_CUDA_ENABLE_UNIFIED_MEMORY", {}),
        # Studio's own choice reaches the child's environment only.
        (None, {"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"}),
    ],
)
def test_managed_memory_keeps_the_plain_headroom(monkeypatch, name, child_env):
    _hip_apu(monkeypatch, free_mib = 110_079, shared_cap_mib = 35_000)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 54_335)
    )
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    if name:
        monkeypatch.setenv(name, "1")
        assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server") == (0, None)
    assert LlamaCppBackend._paged_fit_headroom_with_lift(
        ["--fit", "on"],
        child_env,
        [],
        [(0, 53_311)],
        15_360,
        binary = "llama-server",
        is_vulkan_backend = False,
    ) == (["--fit-target", "16384"], 15_360)


@pytest.mark.parametrize("carve_mib", [512, None], ids = ["carve-out", "unreadable-carve-out"])
def test_the_lift_stays_under_the_windows_hip_shared_cap(monkeypatch, carve_mib):
    """WDDM fails HIP launches past the shared cap (#24653), however much RAM is free."""
    _hip_apu(monkeypatch, free_mib = 110_079, carve_mib = carve_mib, shared_cap_mib = 35_000)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 54_335)
    )
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    flags, _ = LlamaCppBackend._paged_fit_headroom_with_lift(
        ["--fit", "on"],
        {},
        [],
        [(0, 33_976)],
        15_360,
        binary = "llama-server",
        is_vulkan_backend = False,
    )
    assert 110_079 - int(flags[-1]) == 35_000 - 16_384


@pytest.mark.parametrize(
    "avail_mib, margin_mib", [(1024, 1024), (2048, 1688), (3072, 1792), (4096, 1894)]
)
def test_low_ram_still_leaves_the_fitter_something(monkeypatch, avail_mib, margin_mib):
    """The margin load_model already set is outside the headroom, so the cap counts it."""
    _hip_apu(monkeypatch, free_mib = 110_079)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail_mib)
    )
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    argv = ["--fit", "on", "--fit-target", str(margin_mib)]
    flags, _ = LlamaCppBackend._paged_fit_headroom_with_lift(
        argv, {}, [], [(0, avail_mib - 512)], 15_360, binary = "llama-server", is_vulkan_backend = False
    )
    left = avail_mib + 512 - margin_mib
    assert 110_079 - int(flags[-1]) == left - left // 2 > 0


def test_the_lift_uses_llama_cpps_reading_not_pytorchs(monkeypatch):
    """gfx1151, Windows 11: PyTorch's HIP read 78470 MiB free, the llama.cpp build 100303."""
    import types

    calls = _hip_apu(monkeypatch, free_mib = 100_303, carve_mib = 126, shared_cap_mib = 66_788)
    cuda = types.SimpleNamespace(mem_get_info = lambda *_a: (78_470 * 1024**2, 78_631 * 1024**2))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda = cuda))
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 36_443)
    )
    backed = 36_443 + 126
    for _ in range(2):
        assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server") == (
            100_303 - backed,
            backed,
        )
    # One short spawn, then the cached reading; a new GPU mask is another key.
    assert calls == [10.0]
    LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server", {"HIP_VISIBLE_DEVICES": "0"})
    assert len(calls) == 2


@pytest.mark.parametrize(
    "listed",
    [
        None,
        [],
        [("ROCm0", "AMD Radeon(TM) 8060S Graphics")],
        [("ROCm0", "AMD Radeon(TM) 8060S Graphics (100575 MiB, 0 MiB free)")],
        [("Vulkan0", "AMD Radeon(TM) 8060S Graphics (100575 MiB, 100303 MiB free)")],
        [
            ("ROCm0", "AMD Radeon(TM) 8060S Graphics (100575 MiB, 100303 MiB free)"),
            ("ROCm1", "AMD Radeon RX 9070 XT (16304 MiB, 16152 MiB free)"),
        ],
    ],
    ids = ["failed", "empty", "no-memory", "zero-free", "not-rocm", "two-devices"],
)
def test_no_llama_cpp_reading_keeps_the_plain_headroom(tmp_path, monkeypatch, listed):
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    backend, gguf = _igpu_backend(tmp_path, monkeypatch, avail_mib = 17 * 1024)
    _hip_apu(monkeypatch, free_mib = 110_079, shared_cap_mib = 35_000, listed = listed)

    cmd = _launch(backend, gguf)["cmd"]

    assert _modes(cmd, "--fit-target")[-1:] == ["16384"], cmd


def test_the_unbacked_lift_rides_on_the_paging_headroom(monkeypatch):
    """Launch and retry both take the flag and the headroom their margins carry from one helper."""
    import inspect

    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    probes = []
    monkeypatch.setattr(
        LlamaCppBackend,
        "_rocm_apu_unbacked_free_mib",
        staticmethod(lambda ids, _binary, _env: probes.append(list(ids)) or (55_232, 54_847)),
    )
    lift = LlamaCppBackend._paged_fit_headroom_with_lift
    rows = [(0, 100_000)]
    assert lift(["--fit", "on"], {}, [], rows, 15_360, binary = "x", is_vulkan_backend = False) == (
        ["--fit-target", str(16_384 + 55_232)],
        15_360 + 55_232,
    )
    assert probes == [[0]]
    assert lift(["--fit", "on"], {}, [], rows, 15_360, binary = "x", is_vulkan_backend = True) == (
        ["--fit-target", "16384"],
        15_360,
    )
    assert lift(["--fit", "off"], {}, [], rows, 15_360, binary = "x", is_vulkan_backend = False) == (
        [],
        15_360,
    )
    assert probes == [[0]]

    src = inspect.getsource(LlamaCppBackend.load_model)
    for closure in ("def _launch_fit_headroom(", "def _retry_fit_headroom("):
        body = src[src.index(closure) :]
        assert body.index("self._paged_fit_headroom_with_lift(") < body.index("return _")
    assert "fit_headroom_flags = _launch_fit_headroom" in src
    assert "fit_headroom_flags = _retry_fit_headroom" in src


def test_an_unattributable_carve_out_says_why_the_lift_is_off(monkeypatch):
    """Two AMD/Intel adapters in the DirectX registry: no lift, but one line saying so."""
    _hip_apu(monkeypatch, free_mib = 110_079, carve_mib = None)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 54_335)
    )
    lines = []
    monkeypatch.setattr(llama_cpp_module.logger, "info", lambda msg, *a, **k: lines.append(msg))
    assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server") == (0, None)
    assert len(lines) == 1 and "carve-out is unreadable" in lines[0]
    lines.clear()
    _hip_apu(monkeypatch, free_mib = 16 * 1024, carve_mib = None)
    assert LlamaCppBackend._rocm_apu_unbacked_free_mib([0], "llama-server") == (0, None)
    assert lines == []


@pytest.mark.parametrize(
    "avail_mib, headroom_mib",
    # With 12 GiB backed, the full 16 GiB margin would leave the fitter nothing.
    [(54_335, 15_360), (12 * 1024 - 512, 11 * 512)],
    ids = ["reporter", "low-ram"],
)
def test_a_paged_windows_rocm_apu_load_keeps_llama_cpps_fitter_inside_ram(
    tmp_path, monkeypatch, avail_mib, headroom_mib
):
    """#18316: the child's fitter must be left only what RAM can back, not 110 GiB less 16 GiB."""
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    backend, gguf = _igpu_backend(tmp_path, monkeypatch, avail_mib = avail_mib)
    _hip_apu(monkeypatch, free_mib = 110_079)

    cmd = _launch(backend, gguf)["cmd"]

    assert _modes(cmd, "--load-mode") == ["mmap"], cmd
    # What llama.cpp may fill: the backed memory less its own margin and the paging headroom.
    budget = 110_079 - int(_modes(cmd, "--fit-target")[-1])
    assert budget == avail_mib + 512 - 1024 - headroom_mib > 0, cmd


@pytest.mark.parametrize("extra_args", [["--fit", "off"], ["--fit-target", "4096"]])
def test_no_hip_probe_when_the_launch_takes_no_paging_margin(tmp_path, monkeypatch, extra_args):
    """The HIP read can open a context in this process; skip it when no margin is added."""
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    backend, gguf = _igpu_backend(tmp_path, monkeypatch, avail_mib = 17 * 1024)
    _hip_apu(monkeypatch, free_mib = 110_079)
    probes = []
    real = LlamaCppBackend._rocm_apu_unbacked_free_mib
    monkeypatch.setattr(
        LlamaCppBackend,
        "_rocm_apu_unbacked_free_mib",
        staticmethod(lambda ids, *rest: probes.append(list(ids)) or real(ids, *rest)),
    )

    _launch(backend, gguf, extra_args = extra_args)

    assert probes == []


def test_a_paged_apu_load_ram_can_back_keeps_the_plain_headroom(tmp_path, monkeypatch):
    monkeypatch.setattr(llama_cpp_module, "_paged_load_needs_fit_headroom", lambda: True)
    backend, gguf = _igpu_backend(tmp_path, monkeypatch, avail_mib = 40 * 1024)
    _hip_apu(monkeypatch, free_mib = 36 * 1024)

    cmd = _launch(backend, gguf)["cmd"]

    assert _modes(cmd, "--fit-target")[-1:] == ["16384"], cmd


def test_an_igpu_model_without_a_table_is_only_mapped(tmp_path, monkeypatch):
    backend, gguf = _igpu_backend(tmp_path, monkeypatch, avail_mib = 17 * 1024, table = 0)

    cmd = _launch(backend, gguf)["cmd"]

    assert _modes(cmd, "--load-mode") == ["mmap"], cmd
    assert "--lazy-mode" not in cmd, cmd


def test_an_explicit_none_on_an_igpu_also_streams_the_table(tmp_path, monkeypatch):
    """The rewrite of a user's none keeps its wording and gains the lazy read on an iGPU."""
    backend, gguf = _igpu_backend(tmp_path, monkeypatch, avail_mib = 17 * 1024)

    launched = _launch(backend, gguf, extra_args = ["--load-mode", "none"])
    cmd = launched["cmd"]

    assert not _unmapped_tokens(cmd), cmd
    assert _modes(cmd, "--load-mode")[-1:] == ["mmap"], cmd
    assert resolve_effective_load_state(cmd, launched["env"], auto_unmapped = True)[1] is False
    assert _modes(cmd, "--lazy-mode") == ["on"], cmd
    assert "was set to load without memory mapping" in (backend.last_load_warning or "")


def _unmapped_tokens(cmd):
    """The tokens in ``cmd`` that select a mode llama.cpp does not mmap."""
    out = []
    for i, token in enumerate(cmd):
        if token in ("--no-mmap", "-no-mmap", "--no-direct-io", "-ndio"):
            out.append(token)
        elif token in ("--load-mode", "-lm") and i + 1 < len(cmd):
            if cmd[i + 1].strip().lower() in ("none", "mlock"):
                out.extend([token, cmd[i + 1]])
        elif token.split("=", 1)[0] in ("--load-mode", "-lm") and "=" in token:
            if token.split("=", 1)[1].strip().lower() in ("none", "mlock"):
                out.append(token)
    return out


def _load_intent(gguf, **kwargs):
    return GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", **kwargs)


def _host_totals(
    monkeypatch,
    backend,
    *,
    vram_total_mib,
    ram_total_mib,
    vram_free_mib = None,
):
    """Pins physical ceilings and a low free-VRAM figure for a card the resident model holds."""
    free = vram_total_mib if vram_free_mib is None else vram_free_mib
    backend._get_gpu_memory = lambda _binary = None, **_kw: [(0, free, vram_total_mib)]
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: ram_total_mib)
    )


def test_the_route_precheck_refuses_before_the_gpu_handoff(tmp_path, monkeypatch):
    """Refuse in the route before acquire_for(CHAT) evicts a pipeline or cancels generations."""
    backend, gguf = _offload_backend(
        tmp_path, gguf_gb = 100, free_mib = 20_000, avail_mib = 10_000, monkeypatch = monkeypatch
    )
    _host_totals(monkeypatch, backend, vram_total_mib = 24_000, ram_total_mib = 32_000)

    verdict = backend.host_offload_warning_for_intent(_load_intent(gguf))
    assert verdict is not None and "does not fit in GPU memory" in verdict


def test_the_route_precheck_credits_capacity_the_handoff_is_about_to_reclaim(tmp_path, monkeypatch):
    """Precheck credits the VRAM and RAM the handoff reclaims; physical totals, not free, bound launch."""
    backend, gguf = _offload_backend(
        tmp_path, gguf_gb = 30, free_mib = 900, avail_mib = 3_000, monkeypatch = monkeypatch
    )
    # The model being replaced still holds the 900 MiB VRAM and 3 GB RAM shortfall.
    _host_totals(
        monkeypatch, backend, vram_total_mib = 24_000, ram_total_mib = 64_000, vram_free_mib = 900
    )

    assert backend.host_offload_warning_for_intent(_load_intent(gguf)) is None


def test_the_route_precheck_only_refuses_what_the_launch_would(tmp_path, monkeypatch):
    """Abstains on undownloaded repos or unreadable probe data; never refuses a load launch would allow."""
    backend, gguf = _offload_backend(
        tmp_path, gguf_gb = 100, free_mib = 20_000, avail_mib = 10_000, monkeypatch = monkeypatch
    )
    _host_totals(monkeypatch, backend, vram_total_mib = 24_000, ram_total_mib = 32_000)

    assert backend.host_offload_warning_for_intent(_load_intent(gguf, hf_repo = "org/repo")) is None
    # iGPU or MIG/vGPU reports total 0: ceiling unknown.
    backend._get_gpu_memory = lambda _binary = None, **_kw: [(0, 20_000, 0)]
    assert backend.host_offload_warning_for_intent(_load_intent(gguf)) is None
    backend._get_gpu_memory = lambda _binary = None, **_kw: []
    assert backend.host_offload_warning_for_intent(_load_intent(gguf)) is None
    _host_totals(monkeypatch, backend, vram_total_mib = 24_000, ram_total_mib = None)
    assert backend.host_offload_warning_for_intent(_load_intent(gguf)) is None
    _host_totals(monkeypatch, backend, vram_total_mib = 24_000, ram_total_mib = 32_000)
    monkeypatch.setenv("UNSLOTH_ALLOW_HOST_OFFLOAD", "1")
    assert backend.host_offload_warning_for_intent(_load_intent(gguf)) is None


def test_the_route_precheck_ignores_a_gpu_llama_server_cannot_run(tmp_path, monkeypatch):
    """An uncovered iGPU's total-0 row silenced the warning for the whole host; llama-server never uses it."""
    backend, gguf = _offload_backend(
        tmp_path, gguf_gb = 100, free_mib = 20_000, avail_mib = 10_000, monkeypatch = monkeypatch
    )
    _host_totals(monkeypatch, backend, vram_total_mib = 24_000, ram_total_mib = 32_000)
    rows = {
        False: [(0, 24_000, 24_000), (1, 24_000, 24_000), (2, 35_926, 0)],
        True: [(0, 24_000, 24_000), (1, 24_000, 24_000)],
    }
    backend._get_gpu_memory = lambda _binary = None, *, for_llama_server = False: rows[for_llama_server]

    verdict = backend.host_offload_warning_for_intent(_load_intent(gguf))
    assert verdict is not None and "does not fit in GPU memory" in verdict


def test_the_route_precheck_skips_the_gpu_probe_when_the_file_fits_in_ram(tmp_path, monkeypatch):
    """A GGUF within RAM less headroom cannot warn, so the route skips the GPU probe."""
    backend, gguf = _offload_backend(
        tmp_path, gguf_gb = 4, free_mib = 20_000, avail_mib = 10_000, monkeypatch = monkeypatch
    )
    _host_totals(monkeypatch, backend, vram_total_mib = 24_000, ram_total_mib = 32_000)
    calls = []

    def probe(_binary = None, **_kw):
        calls.append(_binary)
        return [(0, 24_000, 24_000)]

    backend._get_gpu_memory = probe
    assert backend.host_offload_warning_for_intent(_load_intent(gguf)) is None
    assert calls == []
    # -m is last-wins at launch.
    big = tmp_path / "big.gguf"
    big.write_bytes(b"x")
    backend._get_gguf_size_bytes = lambda path: int((100 if path == str(big) else 4) * 1024**3)
    verdict = backend.host_offload_warning_for_intent(
        _load_intent(gguf, extra_args = ["-m", str(big)])
    )
    assert verdict is not None and calls == ["/fake/llama-server"]


@pytest.mark.parametrize("ram_total_mib", [32_000, 8_000, 1_000])
@pytest.mark.parametrize(
    "rows",
    [
        [],
        [(0, 1, 1)],
        [(0, 20_000, 24_000)],
        [(0, 20_000, 24_000), (1, 7_000, 8_192)],
        [(0, 20_000, 0)],
        [(0, 20_000, 24_000), (1, 9_000, 0)],
        "raise",
    ],
    ids = [
        "no_gpu",
        "one_mib_gpu",
        "one_gpu",
        "multi_gpu",
        "igpu_or_mig_total_0",
        "mixed_total_0",
        "probe_fails",
    ],
)
def test_the_route_precheck_answers_as_the_full_preflight(
    tmp_path, monkeypatch, rows, ram_total_mib
):
    """The skip only ever returns what the probing path returns, at and around the edge."""
    backend, gguf = _offload_backend(
        tmp_path, gguf_gb = 1, free_mib = 20_000, avail_mib = 10_000, monkeypatch = monkeypatch
    )
    _host_totals(monkeypatch, backend, vram_total_mib = 24_000, ram_total_mib = ram_total_mib)

    def probe(_binary = None, **_kw):
        if rows == "raise":
            raise RuntimeError("probe failed")
        return list(rows)

    backend._get_gpu_memory = probe
    other = tmp_path / "other.gguf"
    other.write_bytes(b"x")
    mib = 1024 * 1024
    edge = (ram_total_mib - 2048) * mib
    sizes = [0, 1, 512 * mib, edge - 1, edge, edge + 1, edge + mib + 1, edge + 1024 * mib]
    sizes = [s for s in (*sizes, 3 * edge + 7, 100 * 1024**3) if s >= 0]
    full = LlamaCppBackend._host_offload_fits_without_gpus
    warned = 0
    for opt_out in (False, True):
        if opt_out:
            monkeypatch.setenv("UNSLOTH_ALLOW_HOST_OFFLOAD", "1")
        else:
            monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)
        for override_model in (False, True):
            target = str(other if override_model else gguf)
            extra = ["-m", str(other)] if override_model else None
            for size in sizes:
                for discount in (0, size // 3):
                    backend._lazy_read_host_bytes = lambda *_a, _d = discount, **_k: _d
                    backend._get_gguf_size_bytes = lambda path, _s = size: (
                        _s if path == target else 1
                    )
                    monkeypatch.setattr(
                        LlamaCppBackend, "_host_offload_fits_without_gpus", lambda *_a, **_k: False
                    )
                    expected = backend.host_offload_warning_for_intent(
                        _load_intent(gguf, extra_args = extra)
                    )
                    monkeypatch.setattr(LlamaCppBackend, "_host_offload_fits_without_gpus", full)
                    got = backend.host_offload_warning_for_intent(
                        _load_intent(gguf, extra_args = extra)
                    )
                    assert got == expected, (opt_out, override_model, size, discount)
                    warned += expected is not None
    # Else the grid compares only Nones.
    if rows in ([(0, 1, 1)], [(0, 20_000, 24_000)], [(0, 20_000, 24_000), (1, 7_000, 8_192)]):
        assert warned


def test_an_arch_gated_cpu_launch_prices_the_whole_model(tmp_path, monkeypatch):
    """The arch gate masks every card, so abstaining would load an oversized GGUF from RAM unguarded."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(13.3 * 1024**3)
    backend._select_gpus = lambda *args, **kw: (None, True)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 10_000)
    )

    assert (
        backend._launch_host_shortfall_message(
            ["llama-server", "-m", str(gguf)], [], child_has_no_gpu = True
        )
        is not None
    )


def test_a_masked_off_child_takes_no_vram_credit(tmp_path, monkeypatch):
    """Zero-offload masks the child off probed cards, so their VRAM must not offset a spill."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 20_000, 24_000)])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(13.3 * 1024**3)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 10_000)
    )
    argv = ["llama-server", "-m", str(gguf)]

    assert backend._launch_host_shortfall_message(argv, [(0, 20_000)]) is None
    assert (
        backend._launch_host_shortfall_message(argv, [(0, 20_000)], child_has_no_gpu = True)
        is not None
    )


def test_an_unprobed_pool_still_abstains_when_nothing_was_masked(tmp_path, monkeypatch):
    """Abstain on an empty pool unless the launch masked the child off every card."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(13.3 * 1024**3)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 10_000)
    )

    assert backend._launch_host_shortfall_message(["llama-server", "-m", str(gguf)], []) is None


def test_a_gpu_less_host_running_a_cpu_only_build_still_abstains(tmp_path, monkeypatch):
    """A GPU-less host with a CPU-only build must not charge GPU memory for a model it can load in RAM."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(7.5 * 1024**3)
    backend._select_gpus = lambda *args, **kw: (None, True)
    backend._binary_ships_no_gpu_backend = lambda _binary = None, _env = None: True
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 9_216)
    )

    assert _launch(backend, gguf)["cmd"]


def test_a_gpu_less_host_still_abstains_on_a_zero_offload_request(tmp_path, monkeypatch):
    """gpu_layers=0 is a request, not a probe, so an empty pool must not charge the whole model."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(7.5 * 1024**3)
    backend._select_gpus = lambda *args, **kw: (None, True)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 9_216)
    )

    assert _launch(backend, gguf, gpu_memory_mode = "manual", gpu_layers = 0)["cmd"]


def test_a_cpu_only_build_takes_no_vram_credit(tmp_path, monkeypatch):
    """No cuda/hip/vulkan backend means the enumerated cards are unreachable, so credit no VRAM."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 16_384, 24_000)])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: 20 * 1024**3
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 8_192)
    )
    argv = ["llama-server", "-m", str(gguf)]

    # 20 GiB - 16 GiB free VRAM reads as a 4 GiB spill an 8 GiB host can hold.
    assert backend._launch_host_shortfall_message(argv, [(0, 16_384)]) is None
    assert (
        backend._launch_host_shortfall_message(argv, [(0, 16_384)], child_has_no_gpu = True)
        is not None
    )


def test_an_unknown_backend_layout_keeps_its_vram_credit(tmp_path):
    """Fails open on an unknown layout, so a custom GPU build is never refused as CPU-only."""
    assert LlamaCppBackend._binary_ships_no_gpu_backend("/nonexistent/llama-server") is False


def test_the_launch_reports_a_cpu_only_build_to_the_guard(tmp_path, monkeypatch):
    """Call site must pass the CPU-only build state, or a 20 GiB model reads as a fittable 4 GiB spill."""
    gpu_build, gguf = _offload_backend(
        tmp_path, gguf_gb = 20, free_mib = 16_384, avail_mib = 8_192, monkeypatch = monkeypatch
    )
    gpu_build._binary_ships_no_gpu_backend = lambda _binary = None, _env = None: False
    assert _launch(gpu_build, gguf)["cmd"]

    cpu_dir = tmp_path / "cpu"
    cpu_dir.mkdir()
    cpu_build, gguf2 = _offload_backend(
        cpu_dir,
        gguf_gb = 20,
        free_mib = 16_384,
        avail_mib = 8_192,
        monkeypatch = monkeypatch,
    )
    cpu_build._binary_ships_no_gpu_backend = lambda _binary = None, _env = None: True
    _launch(cpu_build, gguf2)
    assert "About 20 GB of this model runs from system RAM" in (cpu_build.last_load_warning or "")


def test_an_empty_gpu_pool_abstains(tmp_path, monkeypatch):
    """_get_gpu_memory swallows a failed probe as [], so an empty pool cannot be told
    from a host with no GPU. Pricing the full model there would refuse a load that
    llama-server's own enumeration can still place on a card."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(13.3 * 1024**3)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 10_000)
    )

    assert _launch(backend, gguf)["cmd"]


@pytest.mark.parametrize("accelerator", ["sycl", "opencl", "musa", "cann"])
def test_a_non_cuda_accelerator_build_keeps_its_vram_credit(tmp_path, accelerator):
    """_installed_ggml_backends reads only cuda, hip and vulkan, so other accelerators looked CPU-only."""
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    prefix = "" if sys.platform == "win32" else "lib"
    extension = "dll" if sys.platform == "win32" else "so"
    (lib_dir / f"{prefix}ggml-cpu.{extension}").write_bytes(b"x")
    (lib_dir / f"{prefix}ggml-{accelerator}.{extension}").write_bytes(b"x")

    with patch("core.inference.llama_cpp._llama_lib_dir", return_value = lib_dir):
        assert LlamaCppBackend._binary_ships_no_gpu_backend(str(binary)) is False
        # The narrower pre-existing helper is what misreads this layout.
        assert LlamaCppBackend._backend_lacks_gpu_lib(str(binary)) is True


def test_a_genuinely_cpu_only_layout_is_still_recognised(tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    prefix = "" if sys.platform == "win32" else "lib"
    extension = "dll" if sys.platform == "win32" else "so"
    (lib_dir / f"{prefix}ggml-cpu.{extension}").write_bytes(b"x")
    (lib_dir / f"{prefix}ggml-base.{extension}").write_bytes(b"x")

    with patch("core.inference.llama_cpp._llama_lib_dir", return_value = lib_dir):
        assert LlamaCppBackend._binary_ships_no_gpu_backend(str(binary)) is True


@pytest.mark.parametrize(
    "libs,sycl_only",
    [
        (("cpu", "base", "sycl"), True),
        (("cpu", "base", "sycl", "cuda"), False),
        (("cpu", "base", "sycl", "vulkan"), False),
        (("cpu", "base", "cuda"), False),
        (("cpu", "base"), False),
    ],
)
def test_sycl_build_is_not_sized_from_nvidia_or_amd_probes(tmp_path, libs, sycl_only):
    """#17787: a SYCL llama-server on a host with an NVIDIA card was planned against nvidia-smi."""
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    prefix = "" if sys.platform == "win32" else "lib"
    extension = "dll" if sys.platform == "win32" else "so"
    for lib in libs:
        (lib_dir / f"{prefix}ggml-{lib}.{extension}").write_bytes(b"x")

    class VendorProbeReached(Exception):
        pass

    def vendor_probe(*_a, **_kw):
        raise VendorProbeReached

    from utils.hardware import mig

    with (
        patch("core.inference.llama_cpp._llama_lib_dir", return_value = lib_dir),
        patch.object(mig, "visible_devices", side_effect = vendor_probe),
        patch.object(LlamaCppBackend, "_get_gpu_free_memory_vulkan", return_value = []),
    ):
        assert LlamaCppBackend._is_sycl_only_backend(str(binary)) is sycl_only
        if sycl_only:
            assert LlamaCppBackend._get_gpu_memory(str(binary)) == []
            assert LlamaCppBackend._get_gpu_memory(str(binary), for_llama_server = True) == []
        elif "vulkan" not in libs:
            with pytest.raises(VendorProbeReached):
                LlamaCppBackend._get_gpu_memory(str(binary))


def test_an_rpc_launch_abstains(tmp_path, monkeypatch):
    """--rpc layers land on remote devices this cannot size, so local refusal would block it."""
    backend, gguf = _offload_backend_std(tmp_path, monkeypatch = monkeypatch)
    argv = ["llama-server", "-m", str(gguf)]

    assert backend._launch_host_shortfall_message(argv, [(0, 4877)]) is not None
    assert (
        backend._launch_host_shortfall_message([*argv, "--rpc", "10.0.0.2:50052"], [(0, 4877)])
        is None
    )
    assert backend._launch_host_shortfall_message([*argv, "--rpc", "  "], [(0, 4877)]) is not None


def test_an_rpc_env_launch_abstains(tmp_path, monkeypatch):
    """llama.cpp reads LLAMA_ARG_RPC as the environment twin of --rpc, so the guard has
    to see the child environment or it refuses the same distributed launch."""
    backend, gguf = _offload_backend_std(tmp_path, monkeypatch = monkeypatch)
    argv = ["llama-server", "-m", str(gguf)]

    assert backend._launch_host_shortfall_message(argv, [(0, 4877)], {}) is not None
    assert (
        backend._launch_host_shortfall_message(
            argv, [(0, 4877)], {"LLAMA_ARG_RPC": "10.0.0.2:50052"}
        )
        is None
    )


def test_an_external_backend_path_keeps_its_vram_credit(tmp_path):
    """GGML_BACKEND_PATH points the child at plugins outside the lib directory, so a
    cpu-only layout beside the binary is no longer proof the child cannot offload."""
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"x")
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    prefix = "" if sys.platform == "win32" else "lib"
    extension = "dll" if sys.platform == "win32" else "so"
    (lib_dir / f"{prefix}ggml-cpu.{extension}").write_bytes(b"x")

    with patch("core.inference.llama_cpp._llama_lib_dir", return_value = lib_dir):
        assert LlamaCppBackend._binary_ships_no_gpu_backend(str(binary), {}) is True
        assert (
            LlamaCppBackend._binary_ships_no_gpu_backend(
                str(binary), {"GGML_BACKEND_PATH": "/opt/ggml-cuda"}
            )
            is False
        )


def test_a_paravirtual_metal_launch_prices_the_whole_model(tmp_path, monkeypatch):
    """Paravirtual Metal rewrites to --gpu-layers 0 --device none, so abstaining hid a CPU-only launch."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(13.3 * 1024**3)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 10_000)
    )
    argv = ["llama-server", "-m", str(gguf), "--gpu-layers", "0", "--device", "none"]

    assert backend._launch_host_shortfall_message(argv, [], {}) is None
    assert backend._launch_host_shortfall_message(argv, [], {}, child_has_no_gpu = True) is not None


def test_the_launched_load_mode_is_recorded_in_the_memory_state(tmp_path, monkeypatch):
    """Record the emitted --load-mode in _memory_state; 'none' reserves RAM, so Apply must relaunch it."""
    import utils.model_memory_settings as mm
    from core.inference.llama_server_args import memory_state_satisfies_settings

    monkeypatch.setattr(mm, "get_model_memory_settings", lambda: (False, False))
    monkeypatch.setattr(mm, "get_keep_resident", lambda: False)
    monkeypatch.setattr(mm, "get_no_ram_reserve", lambda: False)
    monkeypatch.setattr(mm, "should_mlock", lambda: False)

    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps["supports_load_mode"] = True
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 40000, 48000)])
    with patch.object(LlamaCppBackend, "probe_server_capabilities", lambda *a, **k: caps):
        captured = _launch(backend, gguf, load_mode = "none")

    assert captured["cmd"][captured["cmd"].index("--load-mode") + 1] == "none"
    # (mlock, reserves_ram)
    assert backend._memory_state == (False, True)

    monkeypatch.setattr(mm, "get_no_ram_reserve", lambda: True)
    assert (
        memory_state_satisfies_settings(
            backend._memory_state,
            backend._memory_policy_active,
            backend._memory_mlock_applicable,
        )
        is False
    )


def test_a_fit_derived_load_mode_is_recorded_too(tmp_path, monkeypatch):
    """A fit-chosen 'none' load mode is recorded the same way, since it reserves host RAM too."""
    import utils.model_memory_settings as mm
    from core.inference.llama_server_args import memory_state_satisfies_settings

    monkeypatch.setattr(mm, "get_model_memory_settings", lambda: (False, False))
    monkeypatch.setattr(mm, "get_keep_resident", lambda: False)
    monkeypatch.setattr(mm, "get_no_ram_reserve", lambda: False)
    monkeypatch.setattr(mm, "should_mlock", lambda: False)

    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps["supports_load_mode"] = True
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 40000, 48000)])
    with (
        patch.object(LlamaCppBackend, "probe_server_capabilities", lambda *a, **k: caps),
        patch.object(LlamaCppBackend, "_fit_derived_load_mode", return_value = "none"),
    ):
        captured = _launch(backend, gguf)

    assert captured["cmd"][captured["cmd"].index("--load-mode") + 1] == "none"
    assert backend._fit_load_mode_flags == ["--load-mode", "none"]
    assert backend._memory_state == (False, True)

    monkeypatch.setattr(mm, "get_no_ram_reserve", lambda: True)
    assert (
        memory_state_satisfies_settings(
            backend._memory_state,
            backend._memory_policy_active,
            backend._memory_mlock_applicable,
        )
        is False
    )


def _tensor_backend(tmp_path):
    backend, gguf = _backend_non_vulkan(
        tmp_path,
        memory = [(0, 24_000, 24_000), (1, 24_000, 24_000)],
    )
    backend._tensor_split_aborts = lambda *args, **kwargs: False
    return backend, gguf


@pytest.mark.parametrize("kv_type", ["q8_0", "q4_0"])
def test_tensor_mode_emits_the_requested_quantized_kv(tmp_path, kv_type):
    """--split-mode tensor runs a quantized KV cache, so q8_0 and q4_0 must both pass verbatim."""
    backend, gguf = _tensor_backend(tmp_path)

    cmd = _launch(backend, gguf, tensor_parallel = True, cache_type_kv = kv_type)["cmd"]

    assert cmd[cmd.index("--split-mode") + 1] == "tensor"
    assert cmd[cmd.index("--cache-type-k") + 1] == kv_type
    assert cmd[cmd.index("--cache-type-v") + 1] == kv_type
    assert backend.cache_type_kv == kv_type


def test_an_unknown_kv_type_is_still_refused_in_tensor_mode(tmp_path):
    """_valid_cache_types drops unknown KV types (no flag, no abort); tensor mode does not widen it."""
    backend, gguf = _tensor_backend(tmp_path)

    cmd = _launch(backend, gguf, tensor_parallel = True, cache_type_kv = "q3_K")["cmd"]

    assert cmd[cmd.index("--split-mode") + 1] == "tensor"
    assert "--cache-type-k" not in cmd
    assert "--cache-type-v" not in cmd
    assert backend.cache_type_kv is None


def test_tensor_mode_keeps_an_inherited_quantized_kv_env(tmp_path, monkeypatch):
    """Tensor env scrub keeps an inherited LLAMA_ARG_CACHE_TYPE_K/_V, which placement prices."""
    monkeypatch.setenv("LLAMA_ARG_CACHE_TYPE_K", "q8_0")
    monkeypatch.setenv("LLAMA_ARG_CACHE_TYPE_V", "q8_0")
    monkeypatch.setenv("LLAMA_ARG_TENSOR_SPLIT", "9,1")
    backend, gguf = _tensor_backend(tmp_path)
    planned = {}
    real_plan = backend._plan_tensor_parallel

    with patch.object(
        backend,
        "_plan_tensor_parallel",
        side_effect = lambda *a, **kw: planned.update(kw) or real_plan(*a, **kw),
    ):
        captured = _launch(backend, gguf, tensor_parallel = True)
    env, cmd = captured["env"], captured["cmd"]

    assert env["LLAMA_ARG_CACHE_TYPE_K"] == "q8_0"
    assert env["LLAMA_ARG_CACHE_TYPE_V"] == "q8_0"
    assert "LLAMA_ARG_TENSOR_SPLIT" not in env
    assert planned["cache_type_kv"] == "q8_0"
    # Budget-only adoption: the env stays the source of truth for the child.
    assert "--cache-type-k" not in cmd
    assert "--cache-type-v" not in cmd


@pytest.mark.parametrize("extra_args", _UNMAPPED_ARGV, ids = _UNMAPPED_IDS)
def test_the_opt_out_silences_the_apu_advisory_and_keeps_the_override(
    tmp_path, monkeypatch, extra_args
):
    """The opt-out drops the APU advisory, not the pageable rewrite; the verdict is read before the
    opt-out, so only the recording is suppressed."""
    backend, gguf = _apu_backend(
        tmp_path, gguf_gb = 64.6, avail_mib = 46 * 1024, monkeypatch = monkeypatch
    )
    monkeypatch.setenv("UNSLOTH_ALLOW_HOST_OFFLOAD", "1")
    logged = _override_log(monkeypatch)

    cmd = _launch(backend, gguf, extra_args = extra_args)["cmd"]

    assert cmd, "the unmapped oversized APU load never spawned llama-server"
    assert not _unmapped_tokens(cmd), f"the opt-out left the APU child unmapped: {cmd}"
    assert backend.last_load_warning is None, (
        "UNSLOTH_ALLOW_HOST_OFFLOAD is documented as silencing the warning, but the "
        f"APU advisory came back: {backend.last_load_warning}"
    )
    assert [line for line in logged if "Overriding the unmapped load mode" in line], logged


def test_the_opt_out_leaves_a_fitting_apu_load_alone(tmp_path, monkeypatch):
    """Control: nothing to say or override, so the requested mode survives with no warning."""
    backend, gguf = _apu_backend(
        tmp_path, gguf_gb = 64.6, avail_mib = 92 * 1024, monkeypatch = monkeypatch
    )
    monkeypatch.setenv("UNSLOTH_ALLOW_HOST_OFFLOAD", "1")

    cmd = _launch(backend, gguf, extra_args = ["--no-mmap"])["cmd"]

    assert _unmapped_tokens(cmd) == ["--no-mmap"], cmd
    assert backend.last_load_warning is None


def _apu_and_discrete_shortfall_backend(tmp_path, monkeypatch, *, avail_mib):
    """Both APU and discrete guards may flag one shortfall; _record_load_warning keeps only the first."""
    backend, gguf = _offload_backend_std(
        tmp_path,
        avail_mib = avail_mib,
        monkeypatch = monkeypatch,
        _amd_apu_wants_unified_memory = lambda *_a, **_kw: True,
        _apu_ram_shortfall_message = LlamaCppBackend._apu_ram_shortfall_message,
        # Nothing pinned, so the preflight re-asks the gate; no marker, so it abstains.
        _arch_gate_survivors = lambda _binary = None: [],
    )
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)
    return backend, gguf


def _host_guard_spy(backend):
    """Records the discrete host guard's return, so a test can confirm it fired, not assume."""
    seen = []
    real = backend._launch_host_shortfall_message

    def _spy(*args, **kwargs):
        message = real(*args, **kwargs)
        seen.append(message)
        return message

    backend._launch_host_shortfall_message = _spy
    return seen


@pytest.mark.parametrize("extra_args", _UNMAPPED_ARGV, ids = _UNMAPPED_IDS)
def test_the_override_note_reaches_the_warning_the_route_returns(tmp_path, monkeypatch, extra_args):
    """Append the override note to the first recorded warning; _record_load_warning drops later ones."""
    backend, gguf = _apu_and_discrete_shortfall_backend(tmp_path, monkeypatch, avail_mib = 10_000)
    seen = _host_guard_spy(backend)

    cmd = _launch(backend, gguf, extra_args = extra_args)["cmd"]

    assert cmd, "the unmapped oversized load never spawned llama-server"
    assert not _unmapped_tokens(cmd), f"the child still loads unmapped: {cmd}"
    assert any(msg and "does not fit in GPU memory" in msg for msg in seen), seen
    warning = backend.last_load_warning or ""
    assert "unified-memory APU" in warning, warning
    assert (
        "memory mapping instead" in warning
    ), f"the override never reached the warning the route returns: {warning}"


def test_the_note_is_appended_once_when_only_the_launch_guard_warned(tmp_path, monkeypatch):
    """With no APU notice to amend, the note arrives once, through the launch guard."""
    backend, gguf = _offload_backend_std(tmp_path, monkeypatch = monkeypatch)
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)

    _launch(backend, gguf, extra_args = ["--no-mmap"])

    warning = backend.last_load_warning or ""
    assert "does not fit in GPU memory" in warning
    assert warning.count("memory mapping instead") == 1, warning


# The APU preflight charges the CPU-pinned projector; the text-only retry must drop that charge.
_PROJECTOR_ABORT_OUT = (
    "srv    load_model: loading model 'model.gguf'\nclip.cpp:4391: Unknown projector type\n"
)


def _apu_pinned_projector_backend(tmp_path, monkeypatch, *, gguf_gb, mmproj_gb, avail_mib):
    """Weights alone fit an APU's RAM, but overflow once the pinned vision projector is added."""
    backend, gguf = _apu_backend(
        tmp_path, gguf_gb = gguf_gb, avail_mib = avail_mib, monkeypatch = monkeypatch
    )
    mmproj = _write_gguf(tmp_path / "mmproj.gguf", architecture = "clip")
    backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)
    backend._mmproj_vram_bytes = lambda _path: int(mmproj_gb * 1024**3)
    return backend, gguf


def _launch_with_text_only_fallback(backend, gguf, **load_kwargs):
    """Every spawn still carrying --mmproj aborts on the projector; the text-only retry comes up healthy."""
    captured = {"cmds": []}

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return _REAL_POPEN(cmd, **kwargs)
        captured["cmds"].append(list(cmd))
        captured["cmd"] = list(cmd)
        captured["env"] = kwargs.get("env") or dict(os.environ)
        return type(
            "Process",
            (),
            {
                "pid": 2**31 - 1,
                "stdout": (),
                "poll": lambda self: None,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: 0,
                "kill": lambda self: None,
            },
        )()

    def fake_health(timeout = None, **_kw):
        launched = captured["cmds"][-1] if captured["cmds"] else []
        if "--mmproj" in launched:
            backend._stdout_lines = _PROJECTOR_ABORT_OUT.splitlines()
            return False
        backend._stdout_lines = []
        return True

    backend._wait_for_health = fake_health

    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        assert backend.load_model(
            GgufLoadIntent(
                gguf_path = str(gguf),
                model_identifier = "test",
                is_vision = True,
                **load_kwargs,
            )
        )
    return captured


@pytest.mark.parametrize("unmapped", [False, True], ids = ["pageable", "unmapped"])
def test_the_text_only_fallback_reprices_the_projector_it_dropped(tmp_path, monkeypatch, unmapped):
    """Text-only fallback reprices the dropped projector; the advisory must describe the child serving."""
    backend, gguf = _apu_pinned_projector_backend(
        tmp_path, monkeypatch, gguf_gb = 40.0, mmproj_gb = 8.0, avail_mib = 46 * 1024
    )
    extra_args = ["--no-mmproj-offload"] + (["--no-mmap"] if unmapped else [])

    captured = _launch_with_text_only_fallback(backend, gguf, extra_args = extra_args)

    assert "--mmproj" in captured["cmds"][0], captured["cmds"][0]
    assert "--mmproj" not in captured["cmds"][-1], captured["cmds"][-1]
    warning = backend.last_load_warning or ""
    assert (
        "unified-memory APU" not in warning
    ), f"the response still warns about a shortfall the resident model does not have: {warning}"
    if unmapped:
        assert "memory mapping instead" in warning, warning
    else:
        assert backend.last_load_warning is None, warning


def _ram_falls_once_a_server_starts(backend, monkeypatch, before_mib, after_mib):
    """Free RAM as the host reports it: however often a load reads it, it only falls once a server runs."""
    started = []
    backend._record_server_pid = started.append
    monkeypatch.setattr(
        LlamaCppBackend,
        "_available_system_memory_mib",
        staticmethod(lambda: after_mib if started else before_mib),
    )


def test_the_reprice_reads_the_pool_the_preflight_saw_not_the_one_the_model_is_in(
    tmp_path, monkeypatch
):
    """Reprice against RAM free before the weights loaded, not the post-load pool, or it warns falsely."""
    backend, gguf = _apu_pinned_projector_backend(
        tmp_path, monkeypatch, gguf_gb = 40.0, mmproj_gb = 8.0, avail_mib = 46 * 1024
    )
    # 46 GB free until a server starts, 6 GB once its weights are resident.
    _ram_falls_once_a_server_starts(backend, monkeypatch, 46 * 1024, 6 * 1024)

    _launch_with_text_only_fallback(backend, gguf, extra_args = ["--no-mmproj-offload"])

    assert backend.last_load_warning is None, (
        "the reprice charged the weights against a pool they are already occupying, so "
        f"a model that started fine still warns it does not fit: {backend.last_load_warning}"
    )


def test_a_projector_the_weights_alone_still_outgrow_keeps_its_warning(tmp_path, monkeypatch):
    """Weights alone outgrow the APU, so the advisory stays even when the projector is dropped."""
    backend, gguf = _apu_pinned_projector_backend(
        tmp_path, monkeypatch, gguf_gb = 64.6, mmproj_gb = 8.0, avail_mib = 46 * 1024
    )

    _launch_with_text_only_fallback(backend, gguf, extra_args = ["--no-mmproj-offload"])

    assert "unified-memory APU" in (backend.last_load_warning or "")


def _load_rejected(backend, intent, **load_kwargs):
    """A load expected to stand down early: the caller asserts only the server left behind."""
    try:
        return backend.load_model(intent, **load_kwargs)
    except (RuntimeError, ValueError, FileNotFoundError):
        return False


def test_a_rejected_load_leaves_the_resident_advisory_alone(tmp_path, monkeypatch):
    """A rejected load must keep the resident advisory, since that oversized model is still paging."""
    backend, gguf = _apu_backend(
        tmp_path, gguf_gb = 64.6, avail_mib = 46 * 1024, monkeypatch = monkeypatch
    )

    resident = _launch(backend, gguf)
    assert resident["cmd"]
    warned = backend.last_load_warning
    assert "unified-memory APU" in (warned or "")

    backend._llama_update_in_progress = True
    assert not _load_rejected(
        backend, GgufLoadIntent(gguf_path = str(gguf), model_identifier = "other")
    )
    backend._llama_update_in_progress = False
    assert backend.last_load_warning == warned, (
        "the update refusal retired the advisory of a server it never touched: "
        f"{backend.last_load_warning}"
    )

    cancelled = threading.Event()
    cancelled.set()
    assert not _load_rejected(
        backend,
        GgufLoadIntent(gguf_path = str(gguf), model_identifier = "other"),
        load_cancel_event = cancelled,
    )
    assert (
        backend.last_load_warning == warned
    ), f"the cancelled load retired the resident advisory: {backend.last_load_warning}"

    assert backend.load_model(GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test"))
    assert (
        backend.last_load_warning == warned
    ), f"already_loaded answered with no memory_warning: {backend.last_load_warning}"


# The CPU replay runs --gpu-layers 0 --device none, so it must be priced against host RAM.
def _vulkan_cpu_replay_backend(tmp_path, monkeypatch, *, gguf_gb, free_mib, avail_mib):
    """Vulkan hard-crashes at startup on a discrete card, so the CPU replay is priced against RAM."""
    backend, gguf = _backend(tmp_path, vulkan = True, memory = [(0, free_mib, free_mib)])
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(gguf_gb * 1024**3)
    backend._select_gpus = lambda *_a, **_kw: (None, True)
    backend.probe_server_capabilities = lambda _binary: {"found": True}
    # The real _prepare_cpu_fallback_launch and _cpu_isolated_replay run: the replay argv is real.
    backend._cpu_isolated_binary = lambda _binary: "/fake/llama-server"
    backend._llama_server_env_for_binary = lambda _binary, **_kwargs: {_loader_path_var(): ""}
    backend._record_server_pid = lambda _pid: None
    backend._clear_server_pid = lambda: None
    monkeypatch.setattr(
        LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda _binary = None: True)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_vulkan_prebuilt_was_auto_selected", staticmethod(lambda _binary: True)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail_mib)
    )
    # A Vulkan host is never Apple Silicon; on a Mac runner the Metal budget would size the context instead.
    monkeypatch.setattr(
        LlamaCppBackend, "_apple_metal_memory_budget_bytes", staticmethod(lambda: 0)
    )
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)
    return backend, gguf


def _launch_with_vulkan_cpu_replay(
    backend,
    gguf,
    *,
    crash = True,
    **load_kwargs,
):
    """A broken Vulkan: GPU launches die by signal, and only the --device none replay survives."""
    captured = {"cmds": []}

    def _is_cpu_replay(cmd):
        return "--device" in cmd and cmd[cmd.index("--device") + 1] == "none"

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return _REAL_POPEN(cmd, **kwargs)
        rc = -11 if (crash and not _is_cpu_replay(list(cmd))) else None
        captured["cmds"].append(list(cmd))
        captured["env"] = kwargs.get("env") or dict(os.environ)
        return type(
            "Process",
            (),
            {
                "pid": 2**31 - 1,
                "stdout": (),
                "returncode": rc,
                "poll": lambda self: rc,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: rc,
                "kill": lambda self: None,
            },
        )()

    def fake_health(timeout = None, **_kw):
        if crash and not _is_cpu_replay(captured["cmds"][-1] if captured["cmds"] else []):
            backend._stdout_lines = ["ggml_vulkan: Device memory allocation failed"]
            return False
        backend._stdout_lines = []
        return True

    backend._wait_for_health = fake_health

    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        assert backend.load_model(
            GgufLoadIntent(
                gguf_path = str(gguf),
                model_identifier = "test",
                **load_kwargs,
            )
        )
    if crash:
        assert len(captured["cmds"]) > 1, captured["cmds"]
        assert backend._cpu_fallback_reason == "vulkan_startup_crash"
        assert _is_cpu_replay(captured["cmds"][-1]), captured["cmds"][-1]
    return captured


def test_a_model_that_fits_vram_but_not_ram_is_warned_once_it_lands_on_cpu(tmp_path, monkeypatch):
    """A Vulkan crash replays 20 GB on CPU from a 12 GB host; memory_warning was still null."""
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 24 * 1024, avail_mib = 12 * 1024
    )

    _launch_with_vulkan_cpu_replay(backend, gguf)

    warning = backend.last_load_warning or ""
    assert (
        "runs from system RAM" in warning
    ), f"the CPU-only child pages the whole model from disk and says nothing about it: {warning!r}"
    assert "About 20 GB" in warning, warning


def test_a_gpu_placement_warning_does_not_survive_onto_the_cpu_child(tmp_path, monkeypatch):
    """A GPU spill warning must not carry onto the CPU child, which holds the whole model in RAM."""
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 8 * 1024, avail_mib = 13 * 1024
    )

    _launch_with_vulkan_cpu_replay(backend, gguf)

    warning = backend.last_load_warning or ""
    assert (
        "About 20 GB" in warning
    ), f"the CPU-only child still reports the dead GPU placement's spill: {warning!r}"
    assert "About 12 GB" not in warning, warning


def test_a_vulkan_load_that_never_falls_back_keeps_its_own_advisory(tmp_path, monkeypatch):
    """The control. Same host and same model as above, but the GPU launch comes up:
    nothing is replayed, so the advisory is the GPU placement's own spill, untouched."""
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 8 * 1024, avail_mib = 13 * 1024
    )

    captured = _launch_with_vulkan_cpu_replay(backend, gguf, crash = False)

    assert len(captured["cmds"]) == 1, captured["cmds"]
    assert backend._cpu_fallback_reason is None
    warning = backend.last_load_warning or ""
    assert "About 12 GB" in warning, warning
    assert "About 20 GB" not in warning, warning


def test_the_cpu_reprice_carries_the_pageable_override_note_it_did_not_revert(
    tmp_path, monkeypatch
):
    """The CPU replay is built from the remapped argv and env, so the pageable override note stays true."""
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 8 * 1024, avail_mib = 13 * 1024
    )

    captured = _launch_with_vulkan_cpu_replay(backend, gguf, extra_args = ["--no-mmap"])

    replay = captured["cmds"][-1]
    assert not _unmapped_tokens(replay), f"the CPU child loads unmapped: {replay}"
    warning = backend.last_load_warning or ""
    assert "About 20 GB" in warning, warning
    assert warning.count("memory mapping instead") == 1, warning


@pytest.mark.parametrize("extra_args", _UNMAPPED_ARGV, ids = _UNMAPPED_IDS)
def test_a_replay_that_loses_its_vram_is_repaged_before_it_spawns(
    tmp_path, monkeypatch, extra_args
):
    """A replay that loses its VRAM is priced and repaged before spawn, since unmapped it would OOM-kill."""
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 24 * 1024, avail_mib = 12 * 1024
    )

    captured = _launch_with_vulkan_cpu_replay(backend, gguf, extra_args = extra_args)

    gpu_attempt, replay = captured["cmds"][0], captured["cmds"][-1]
    assert _unmapped_tokens(gpu_attempt) == list(
        extra_args
    ), f"the fitting GPU launch lost the mode it asked for: {gpu_attempt}"
    assert not _unmapped_tokens(
        replay
    ), f"the CPU replay holds the whole model in host RAM unmapped: {replay}"
    warning = backend.last_load_warning or ""
    assert "About 20 GB" in warning, warning
    assert warning.count("memory mapping instead") == 1, warning
    assert backend._memory_state == (False, False), backend._memory_state


@pytest.mark.parametrize("extra_args", _UNMAPPED_ARGV, ids = _UNMAPPED_IDS)
def test_a_replay_the_host_can_actually_hold_keeps_the_mode_it_was_asked_for(
    tmp_path, monkeypatch, extra_args
):
    """Control: the same crash, but a 64 GB host holds all 20 GB, so no override or warning is invented."""
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 24 * 1024, avail_mib = 64 * 1024
    )

    captured = _launch_with_vulkan_cpu_replay(backend, gguf, extra_args = extra_args)

    replay = captured["cmds"][-1]
    assert _unmapped_tokens(replay) == list(
        extra_args
    ), f"the CPU replay lost the mode the user asked for: {replay}"
    assert backend.last_load_warning is None, backend.last_load_warning


def test_the_opt_out_silences_the_replay_warning_without_licensing_the_oom(tmp_path, monkeypatch):
    """UNSLOTH_ALLOW_HOST_OFFLOAD is warning-scoped, the same contract the main launch
    path holds it to: it hides the message, it does not hand the child a load it cannot
    complete. So the replay is still repaged and the override is still logged."""
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 24 * 1024, avail_mib = 12 * 1024
    )
    monkeypatch.setenv("UNSLOTH_ALLOW_HOST_OFFLOAD", "1")

    captured = _launch_with_vulkan_cpu_replay(backend, gguf, extra_args = ["--no-mmap"])

    assert not _unmapped_tokens(captured["cmds"][-1]), captured["cmds"][-1]
    assert backend.last_load_warning is None, backend.last_load_warning


@pytest.mark.parametrize("keep_lock", [False, True], ids = ["default", "kill-switch"])
def test_an_effective_lock_on_the_replay_override_maps_unlocked_unless_kept(
    tmp_path, monkeypatch, keep_lock
):
    """Reached through this rung: an oversized --load-mode mlock maps without the lock, since
    locking more than the RAM left is an OOM kill; UNSLOTH_OVERSIZED_KEEP_MLOCK=1 keeps
    mmap+mlock as before."""
    if keep_lock:
        monkeypatch.setenv("UNSLOTH_OVERSIZED_KEEP_MLOCK", "1")
    else:
        monkeypatch.delenv("UNSLOTH_OVERSIZED_KEEP_MLOCK", raising = False)
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 24 * 1024, avail_mib = 12 * 1024
    )

    captured = _launch_with_vulkan_cpu_replay(backend, gguf, extra_args = ["--load-mode", "mlock"])

    replay = captured["cmds"][-1]
    assert not _unmapped_tokens(replay), replay
    assert ("mmap+mlock" in replay) is keep_lock, replay
    assert "--mlock" not in replay, replay


def test_a_shadowed_lock_is_not_resurrected_by_the_replay_override(tmp_path, monkeypatch):
    """The other half of that rule. "--mlock --no-mmap" already runs unlocked, so
    dropping only the selector would page-lock the whole oversized mapping into the RAM
    this override exists to keep pageable."""
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 24 * 1024, avail_mib = 12 * 1024
    )

    captured = _launch_with_vulkan_cpu_replay(backend, gguf, extra_args = ["--mlock", "--no-mmap"])

    replay = captured["cmds"][-1]
    assert not _unmapped_tokens(replay), replay
    assert "--mlock" not in replay and "mmap+mlock" not in replay, replay


def test_the_cpu_reprice_reads_the_pool_the_preflight_saw_not_the_one_the_model_is_in(
    tmp_path, monkeypatch
):
    """Reprice the CPU replay against RAM free before it loaded, not the post-load pool."""
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 24 * 1024, avail_mib = 24 * 1024
    )
    # 24 GB free until a server starts, 4 GB once the 20 GB of weights are resident.
    _ram_falls_once_a_server_starts(backend, monkeypatch, 24 * 1024, 4 * 1024)

    _launch_with_vulkan_cpu_replay(backend, gguf)

    assert backend.last_load_warning is None, (
        "the reprice charged the weights against a pool they already occupy, so a model "
        f"that started fine still warns it does not fit: {backend.last_load_warning!r}"
    )


@pytest.mark.parametrize("extra_args", _UNMAPPED_ARGV, ids = _UNMAPPED_IDS)
def test_an_unmapped_load_is_priced_against_the_cards_the_pin_left_it(
    tmp_path, monkeypatch, extra_args
):
    """An unmapped load is priced against only the cards the pin leaves reachable, not the summed pool."""
    backend, gguf = _backend(
        tmp_path, vulkan = False, memory = [(0, 20_000, 24_576), (1, 20_000, 24_576)]
    )
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(25 * 1024**3)
    backend._select_gpus = lambda *args, **kw: ([0], False)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 3_000)
    )
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)

    result = _launch(backend, gguf, extra_args = extra_args)
    cmd = result["cmd"]

    assert cmd, "the pinned unmapped load never spawned llama-server"
    assert not _unmapped_tokens(
        cmd
    ), f"the child still loads unmapped, priced against a card the pin hid: {cmd}"
    assert "memory mapping instead" in (backend.last_load_warning or "")


def test_a_pinned_load_that_fits_the_card_it_got_keeps_its_mode(tmp_path, monkeypatch):
    """A pinned load that fits its card keeps its mode; never reapply CUDA_VISIBLE_DEVICES here."""
    backend, gguf = _backend(
        tmp_path, vulkan = False, memory = [(0, 20_000, 24_576), (1, 20_000, 24_576)]
    )
    _restore_host_guard(backend)
    backend._get_gguf_size_bytes = lambda _path: int(8 * 1024**3)
    backend._select_gpus = lambda *args, **kw: ([0], False)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 3_000)
    )
    monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)

    cmd = _launch(backend, gguf, extra_args = ["--no-mmap"])["cmd"]

    assert _unmapped_tokens(cmd) == ["--no-mmap"], f"the fitting load lost its mode: {cmd}"
    assert backend.last_load_warning is None


def test_a_restored_cpu_fallback_is_priced_against_host_ram(tmp_path, monkeypatch):
    """A restored cpu_fallback load is priced against host RAM, since no crash ever warned about it."""
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 4_000, avail_mib = 12_000
    )
    backend._get_gpu_memory = lambda _binary = None, **_kw: []
    backend._get_gpu_free_memory = lambda _binary = None, **_kw: []

    _launch_with_vulkan_cpu_replay(backend, gguf, crash = False, cpu_fallback = True)

    warning = backend.last_load_warning or ""
    assert (
        "20 GB" in warning
    ), f"a restored CPU-only session reported nothing about paging the model: {warning!r}"


def test_a_restored_cpu_fallback_the_host_can_hold_says_nothing(tmp_path, monkeypatch):
    """Control: a host with room has no shortfall, so no advisory is invented."""
    backend, gguf = _vulkan_cpu_replay_backend(
        tmp_path, monkeypatch, gguf_gb = 20.0, free_mib = 4_000, avail_mib = 64_000
    )
    backend._get_gpu_memory = lambda _binary = None, **_kw: []
    backend._get_gpu_free_memory = lambda _binary = None, **_kw: []

    _launch_with_vulkan_cpu_replay(backend, gguf, crash = False, cpu_fallback = True)

    assert backend.last_load_warning is None


def _write_mtp_drafter(path: Path, *, with_token_embd: bool) -> Path:
    import numpy as np
    from gguf import GGUFWriter

    writer = GGUFWriter(str(path), "qwen35")
    names = ["output.weight", "blk.64.nextn.eh_proj.weight"]
    if with_token_embd:
        names += ["token_embd.weight", "output_norm.weight"]
    for name in names:
        writer.add_tensor(name, np.zeros((2, 2), dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _headless_mtp_backend(tmp_path):
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 24_000, 24_000)])
    backend._select_gpus = lambda *args, **kwargs: ([0], False)
    backend.probe_server_capabilities = lambda _binary = None: {
        "mtp_token": "draft-mtp",
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    return backend, gguf


def test_an_mtp_drafter_llama_server_cannot_load_is_dropped(tmp_path):
    """Dropped before the launch it would abort, and recorded so Apply does not reload."""
    backend, gguf = _headless_mtp_backend(tmp_path)
    drafter = _write_mtp_drafter(tmp_path / "mtp-model.gguf", with_token_embd = False)

    cmd = _launch(backend, gguf, mtp_draft_path = str(drafter), speculative_type = "mtp")["cmd"]

    assert "--model-draft" not in cmd
    assert str(drafter) not in cmd
    assert backend.mtp_draft_path is None
    assert backend.mtp_draft_suppressed_path == str(drafter)


def test_an_advanced_argument_drafter_survives_the_unloadable_drop(tmp_path):
    """A user-named --model-draft must survive the unloadable drop, or the load reads as drafterless."""
    backend, gguf = _headless_mtp_backend(tmp_path)
    bad = _write_mtp_drafter(tmp_path / "mtp-model.gguf", with_token_embd = False)
    good = _write_mtp_drafter(tmp_path / "user-draft.gguf", with_token_embd = True)

    cmd = _launch(
        backend,
        gguf,
        mtp_draft_path = str(bad),
        speculative_type = "mtp",
        extra_args = ["--model-draft", str(good)],
    )["cmd"]

    assert cmd[-2:] == ["--model-draft", str(good)]
    assert "draft-mtp" in cmd
    assert "--spec-default" not in cmd
    assert "ngram-mod" not in cmd
    assert backend.mtp_draft_suppressed_path is None
    assert backend.spec_fallback_reason is None


def test_a_drafter_carrying_its_own_embeddings_still_reaches_the_command(tmp_path):
    """The control for the drop above: same load, one tensor different."""
    backend, gguf = _headless_mtp_backend(tmp_path)
    drafter = _write_mtp_drafter(tmp_path / "mtp-model.gguf", with_token_embd = True)

    cmd = _launch(backend, gguf, mtp_draft_path = str(drafter), speculative_type = "mtp")["cmd"]

    assert cmd[cmd.index("--model-draft") + 1] == str(drafter)
    assert backend.mtp_draft_path == str(drafter)
    assert backend.mtp_draft_suppressed_path is None


def _recording_compute_backend(
    tmp_path,
    monkeypatch,
    *,
    build = 10909,
):
    """Dense backend on one 24 GB card with real compute terms; records what the loader asks."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 24_576, 24_576)])

    def read(_path):
        backend._architecture = "qwen3"
        backend._vocab_size = 151936
        backend._embedding_length = 4096
        backend._feed_forward_length = 12288
        backend._n_layers = 36
        backend._n_heads = 32
        backend._n_kv_heads = 8
        backend._kv_key_length = 128
        backend._kv_value_length = 128
        backend._context_length = 40960

    backend._read_gguf_metadata = read
    backend._get_gguf_size_bytes = lambda _path: 4 * 1024**3
    del backend._can_estimate_kv  # the real one, now that the dims are set
    backend.probe_server_capabilities = lambda _binary = None: {
        "supports_kv_unified": True,
        "supports_flash_attn": True,
        "flash_attn_takes_value": True,
    }
    monkeypatch.setattr(
        LlamaCppBackend, "probe_build_number", classmethod(lambda cls, binary = None: build)
    )
    calls = {"ctx": [], "flat": [], "kv": []}
    real_ctx = backend._compute_buffer_ctx_bytes
    real_flat = backend._estimate_compute_buffer_bytes
    real_kv = backend._estimate_kv_cache_bytes

    def ctx(*args, **kwargs):
        calls["ctx"].append(kwargs.get("flash_attn", True))
        return real_ctx(*args, **kwargs)

    def flat(**kwargs):
        calls["flat"].append(backend._reserves_micro_batch_outputs)
        return real_flat(**kwargs)

    def kv(*args, **kwargs):
        calls["kv"].append(kwargs.get("flash_attn", True))
        return real_kv(*args, **kwargs)

    backend._compute_buffer_ctx_bytes = ctx
    backend._estimate_compute_buffer_bytes = flat
    backend._estimate_kv_cache_bytes = kv
    return backend, gguf, calls


@pytest.mark.parametrize(
    "extra_args,expected",
    [([], True), (["--flash-attn", "off"], False), (["-fa", "off", "--flash-attn", "on"], True)],
)
def test_the_loader_prices_the_attention_mode_it_launches(
    tmp_path, monkeypatch, extra_args, expected
):
    """Compute and KV both price the launch's attention mode, from one resolved state."""
    backend, gguf, calls = _recording_compute_backend(tmp_path, monkeypatch)

    assert _launch(backend, gguf, n_ctx = 0, n_parallel = 4, extra_args = extra_args)["cmd"]

    assert calls["ctx"], "the fit never priced the context term"
    assert set(calls["ctx"]) == {expected}
    assert calls["kv"], "the fit never priced the KV cache"
    assert set(calls["kv"]) == {expected}, (
        f"the KV cache was priced with flash_attn {sorted(set(map(str, calls['kv'])))} "
        f"while the compute buffers were priced {expected}: one load, two answers"
    )


@pytest.mark.parametrize("build,expected", [(9415, True), (10909, False), (None, False)])
def test_the_loader_prices_the_output_rows_of_its_build(tmp_path, monkeypatch, build, expected):
    backend, gguf, calls = _recording_compute_backend(tmp_path, monkeypatch, build = build)

    assert _launch(backend, gguf, n_ctx = 0, n_parallel = 4)["cmd"]

    assert calls["flat"], "the fit never priced the flat compute buffer"
    assert set(calls["flat"]) == {expected}


# MoE experts in host RAM: the larger prompt micro-batch.

_GIB = 1024**3


def _moe_backend(
    tmp_path,
    *,
    size_gib,
    memory,
    moe = True,
):
    """A placement fixture whose GGUF reads as MoE (or dense) at ``size_gib``."""
    backend, gguf = _backend(tmp_path, vulkan = False, memory = memory)
    backend._get_gguf_size_bytes = lambda _path: int(size_gib * _GIB)
    backend._n_layers = 40
    backend._n_experts = 256 if moe else None
    backend._leading_dense_block_count = 0
    return backend, gguf


def _ubatch_values(cmd):
    return [cmd[i + 1] for i, tok in enumerate(cmd) if tok in ("--ubatch-size", "-ub")]


def _batch_values(cmd):
    return [cmd[i + 1] for i, tok in enumerate(cmd) if tok in ("--batch-size", "-b")]


@pytest.fixture
def _discrete_linux_host(monkeypatch):
    monkeypatch.setattr(llama_cpp_module, "_metal_capable_host", lambda: False)
    for name in (
        "LLAMA_ARG_BATCH",
        "LLAMA_ARG_UBATCH",
        "LLAMA_ARG_N_CPU_MOE",
        "LLAMA_ARG_CPU_MOE",
        "UNSLOTH_MOE_CACHE",
        "UNSLOTH_MOE_SPILL_UBATCH",
    ):
        monkeypatch.delenv(name, raising = False)


_SPILLED = dict(size_gib = 20, memory = [(0, 8_000, 16_000)])
_EIGHT_GIB_CARD = [(0, 8_000, 16_000)]
# 20 GiB with 15 GiB of experts keeps ~53% of the experts resident here: inside the band.
_IN_BAND_CARD = [(0, 20_000, 32_000)]
_RESIDENT = dict(size_gib = 1, memory = [(0, 40_000, 48_000)])


def test_spilled_moe_experts_raise_the_micro_batch(tmp_path, _discrete_linux_host):
    backend, gguf = _moe_backend(tmp_path, **_SPILLED)
    cmd = _launch(backend, gguf)["cmd"]

    assert "--fit" in cmd and cmd[cmd.index("--fit") + 1] == "on", cmd
    assert _ubatch_values(cmd) == ["2048"], cmd
    # No -b: llama.cpp's default batch (2048) already holds the micro-batch.
    assert all(int(b) >= 2048 for b in _batch_values(cmd)), cmd
    assert backend._n_ubatch == 2048
    # The dedupe still compares against what the user asked for: nothing.
    assert backend.requested_n_ubatch is None


def test_a_fully_resident_moe_keeps_the_default_micro_batch(tmp_path, _discrete_linux_host):
    backend, gguf = _moe_backend(tmp_path, **_RESIDENT)
    cmd = _launch(backend, gguf)["cmd"]

    assert cmd[cmd.index("--fit") + 1] == "off", cmd
    assert _ubatch_values(cmd) == [] and _batch_values(cmd) == [], cmd
    assert backend._n_ubatch == backend._DEFAULT_N_UBATCH


def test_a_spilled_dense_model_keeps_the_default_micro_batch(tmp_path, _discrete_linux_host):
    backend, gguf = _moe_backend(tmp_path, moe = False, **_SPILLED)
    cmd = _launch(backend, gguf)["cmd"]

    assert cmd[cmd.index("--fit") + 1] == "on", cmd
    assert _ubatch_values(cmd) == [] and _batch_values(cmd) == [], cmd


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--cpu-moe"],
        ["-ncmoe", "12"],
        ["-ot", r"blk\.\d+\.ffn_.*_exps\.=CPU"],
    ],
    ids = ["cmoe", "ncmoe", "ot_exps"],
)
def test_pass_through_expert_offload_raises_the_micro_batch(
    tmp_path, _discrete_linux_host, extra_args
):
    # Fits on the card, so only the pass-through puts experts in host RAM.
    backend, gguf = _moe_backend(tmp_path, **_RESIDENT)
    cmd = _launch(backend, gguf, extra_args = extra_args)["cmd"]

    assert _ubatch_values(cmd) == ["2048"], cmd


def test_an_inherited_expert_offload_raises_the_micro_batch(
    tmp_path, _discrete_linux_host, monkeypatch
):
    monkeypatch.setenv("LLAMA_ARG_N_CPU_MOE", "20")
    backend, gguf = _moe_backend(tmp_path, **_RESIDENT)
    cmd = _launch(backend, gguf)["cmd"]

    assert _ubatch_values(cmd) == ["2048"], cmd


@pytest.mark.parametrize(
    "extra_args, env, expect_ub",
    [
        (["-ot", r"blk\.\d+\.ffn_.*_exps\.=CUDA0"], {}, []),
        ([r"--override-tensor=token_embd\.weight=CUDA0"], {}, []),
        ([], {"LLAMA_ARG_OVERRIDE_TENSOR": r"blk\.\d+\.ffn_.*_exps\.=CUDA0"}, []),
        (["-ot", r"blk\.1\.ffn_.*_exps\.=CUDA0,blk\.2\.ffn_.*_exps\.=CPU"], {}, ["2048"]),
        ([], {"LLAMA_ARG_OVERRIDE_TENSOR": r"blk\.\d+\.ffn_.*_exps\.=CPU"}, ["2048"]),
    ],
    ids = ["ot_gpu", "ot_gpu_inline", "env_ot_gpu", "ot_mixed", "env_ot_cpu"],
)
def test_an_override_raises_the_micro_batch_only_when_it_targets_the_host(
    tmp_path, _discrete_linux_host, monkeypatch, extra_args, env, expect_ub
):
    # A resident model, so --fit stays off and only the override can move experts.
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    backend, gguf = _moe_backend(tmp_path, **_RESIDENT)
    cmd = _launch(backend, gguf, extra_args = extra_args)["cmd"]

    assert cmd[cmd.index("--fit") + 1] == "off", cmd
    assert _ubatch_values(cmd) == expect_ub, cmd


@pytest.mark.parametrize(
    "extra_args, env, expect_ub",
    [
        (["--device", "none"], {}, []),
        (["-dev", "none"], {}, []),
        (["--device", "cpu"], {}, []),
        (["--device=none"], {}, []),
        ([], {"LLAMA_ARG_DEVICE": "none"}, []),
        ([], {"LLAMA_ARG_DEVICE": "cpu"}, []),
        # argv beats the env twin, so this one still runs on the GPU.
        (["--device", "CUDA0"], {"LLAMA_ARG_DEVICE": "none"}, ["2048"]),
    ],
    ids = ["dev_none", "dev_short", "dev_cpu", "dev_inline", "env_none", "env_cpu", "argv_wins"],
)
def test_a_user_cpu_device_keeps_the_default_micro_batch(
    tmp_path, _discrete_linux_host, monkeypatch, extra_args, env, expect_ub
):
    # Spilled, so the raise would otherwise fire: on the CPU there is nothing to stream.
    monkeypatch.delenv("LLAMA_ARG_DEVICE", raising = False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    backend, gguf = _moe_backend(tmp_path, **_SPILLED)
    cmd = _launch(backend, gguf, extra_args = extra_args)["cmd"]

    assert _ubatch_values(cmd) == expect_ub, cmd


@pytest.mark.parametrize(
    "load_kwargs, env, expect_ub, expect_b",
    [
        (dict(extra_args = ["-ub", "1024"]), {}, ["1024"], []),
        (dict(extra_args = ["--ubatch-size=256"]), {}, ["--ubatch-size=256"], []),
        (dict(extra_args = ["-b", "1024"]), {}, [], ["1024"]),
        (dict(n_ubatch = 1024), {}, ["1024"], []),
        (dict(n_batch = 4096), {}, [], ["4096"]),
        ({}, {"LLAMA_ARG_UBATCH": "256"}, [], []),
        ({}, {"LLAMA_ARG_BATCH": "1024"}, [], []),
    ],
    ids = ["argv_ub", "argv_ub_inline", "argv_b", "field_ub", "field_b", "env_ub", "env_b"],
)
def test_a_user_batch_pair_wins_over_the_expert_spill_raise(
    tmp_path, _discrete_linux_host, monkeypatch, load_kwargs, env, expect_ub, expect_b
):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    backend, gguf = _moe_backend(tmp_path, **_SPILLED)
    cmd = _launch(backend, gguf, **load_kwargs)["cmd"]

    if expect_ub == ["--ubatch-size=256"]:
        assert "--ubatch-size=256" in cmd and _ubatch_values(cmd) == [], cmd
    else:
        assert _ubatch_values(cmd) == expect_ub, cmd
    assert _batch_values(cmd) == expect_b, cmd
    assert "2048" not in _ubatch_values(cmd)


@pytest.mark.parametrize(
    "required, n_batch, expect_ub, expect_b",
    [
        # A small projector floor: the spill raise is the larger, so it wins.
        (1024, None, ["2048"], []),
        # A floor at the default batch: one flag, no duplicate.
        (4096, None, ["2048"], []),
        # The user's batch lets the projector floor exceed 2048: it is kept, not lowered.
        (4096, 8192, ["4096"], ["8192"]),
    ],
    ids = ["spill_beats_small_floor", "floor_capped_at_batch", "floor_above_2048_kept"],
)
def test_a_projector_micro_batch_floor_is_respected(
    tmp_path, _discrete_linux_host, monkeypatch, required, n_batch, expect_ub, expect_b
):
    monkeypatch.setattr(llama_cpp_module, "_launch_required_ubatch", lambda *a, **k: required)
    backend, gguf = _moe_backend(tmp_path, **_SPILLED)
    cmd = _launch(backend, gguf, n_batch = n_batch)["cmd"]

    assert _ubatch_values(cmd) == expect_ub, cmd
    assert _batch_values(cmd) == expect_b, cmd


def test_a_cpu_only_host_keeps_the_default_micro_batch(tmp_path, _discrete_linux_host):
    backend, gguf = _moe_backend(tmp_path, size_gib = 20, memory = [])
    cmd = _launch(backend, gguf)["cmd"]

    assert _ubatch_values(cmd) == [] and _batch_values(cmd) == [], cmd


def test_unified_memory_keeps_the_default_micro_batch(tmp_path, _discrete_linux_host):
    backend, gguf = _moe_backend(tmp_path, **_SPILLED)
    backend._amd_apu_wants_unified_memory = lambda *args, **kwargs: True
    cmd = _launch(backend, gguf)["cmd"]

    assert _ubatch_values(cmd) == [], cmd


def test_apple_silicon_keeps_the_default_micro_batch(tmp_path, _discrete_linux_host, monkeypatch):
    monkeypatch.setattr(llama_cpp_module, "_metal_capable_host", lambda: True)
    backend, gguf = _moe_backend(tmp_path, **_SPILLED)
    assert backend._discrete_gpu_for_expert_spill(None, [(0, 8_000)], set()) is False


def test_manual_pinned_layers_keep_the_default_micro_batch(tmp_path, _discrete_linux_host):
    backend, gguf = _moe_backend(tmp_path, **_SPILLED)
    cmd = _launch(backend, gguf, gpu_memory_mode = "manual", gpu_layers = 40, n_cpu_moe = 20)["cmd"]

    assert "--n-cpu-moe" in cmd, cmd
    assert _ubatch_values(cmd) == [], cmd


def test_the_spill_planner_is_priced_at_the_raised_micro_batch(
    tmp_path, _discrete_linux_host, monkeypatch
):
    """The compute buffer grows with micro-batch, so the planner keeps fewer experts on GPU."""
    seen = {}

    def capture(self, inputs, **_kwargs):
        seen["inputs"] = dict(inputs or {})
        return None

    monkeypatch.setattr(LlamaCppBackend, "_planned_tensor_spill", capture)

    def run(**load_kwargs):
        backend, gguf = _moe_backend(tmp_path, **_SPILLED)
        backend._can_estimate_kv = lambda: True
        backend._estimate_kv_cache_bytes = lambda *a, **k: _GIB
        backend._estimate_compute_buffer_bytes = (
            lambda *, n_ubatch = None, **_k: (n_ubatch or 512) * 400 * 1024
        )
        backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
        cmd = _launch(backend, gguf, **load_kwargs)["cmd"]
        return cmd, seen.pop("inputs")

    cmd, raised = run()
    assert _ubatch_values(cmd) == ["2048"], cmd
    assert raised["compute_buffer_flat"] == 2048 * 400 * 1024

    cmd, pinned = run(n_ubatch = 512)
    assert _ubatch_values(cmd) == ["512"], cmd
    assert pinned["compute_buffer_flat"] == 512 * 400 * 1024


def test_the_load_mode_fit_prices_the_drafter_at_the_raised_micro_batch(
    tmp_path, _discrete_linux_host
):
    """Drafter reserve grows with micro-batch; load-mode RAM fit prices it at the raised value."""
    backend, gguf = _moe_backend(tmp_path, **_SPILLED)
    backend.probe_server_capabilities = lambda _binary = None: {
        "mtp_token": "draft-mtp",
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    backend._resolve_launch_mtp_path = lambda **_k: "/fake/mtp.gguf"
    priced = []
    estimate = LlamaCppBackend._estimate_mtp_overhead_bytes

    def price(self, ctx, **kwargs):
        value = estimate(self, ctx, **kwargs)
        priced.append((kwargs.get("n_ubatch"), value))
        return value

    charged = []
    fit = LlamaCppBackend._fit_derived_load_mode

    def load_mode(self, **kwargs):
        charged.append((kwargs.get("mtp_bytes"), priced[-1]))
        return fit(self, **kwargs)

    backend._estimate_mtp_overhead_bytes = price.__get__(backend)
    backend._fit_derived_load_mode = load_mode.__get__(backend)
    cmd = _launch(
        backend, gguf, mtp_draft_path = "/fake/mtp.gguf", speculative_type = "mtp", n_ctx = 131072
    )["cmd"]

    assert _ubatch_values(cmd) == ["2048"], cmd
    mtp_bytes, (n_ubatch, value) = charged[-1]
    assert mtp_bytes > 0 and mtp_bytes == value
    assert n_ubatch == 2048


def test_the_cpu_replay_hands_back_the_default_micro_batch():
    backend = LlamaCppBackend()
    argv = ["llama-server", "-m", "x.gguf", "--ubatch-size", "2048", "--jinja"]
    assert backend._undo_moe_spill_batch(argv) == argv

    backend._moe_spill_batch_tokens = (["--ubatch-size", "2048"], [])
    assert backend._undo_moe_spill_batch(argv) == ["llama-server", "-m", "x.gguf", "--jinja"]

    # A projector floor that was raised further goes back to the floor, not to nothing.
    backend._moe_spill_batch_tokens = (["--ubatch-size", "2048"], ["--ubatch-size", "1024"])
    assert _ubatch_values(backend._undo_moe_spill_batch(argv)) == ["1024"]


def test_the_fit_on_retry_keeps_one_micro_batch_flag():
    backend = LlamaCppBackend()
    backend._spill_plan_flags = ["-ngl", "-1", "--fit", "off", "-ot", "exps=CPU"]
    argv = ["llama-server", "--ubatch-size", "2048", *backend._spill_plan_flags]
    retry = backend._drop_tensor_spill(argv, "test")

    assert retry[-2:] == ["--fit", "on"]
    assert _ubatch_values(retry) == ["2048"]


def test_the_spill_raise_helper_only_raises():
    from core.inference.llama_cpp import _moe_spill_batch_ubatch

    on = dict(n_moe_layers = 40, experts_on_host = True, discrete_gpu = True, user_named_batch = False)
    assert _moe_spill_batch_ubatch(None, None, **on) == (None, 2048)
    assert _moe_spill_batch_ubatch(None, 1024, **on) == (None, 2048)
    assert _moe_spill_batch_ubatch(None, 4096, **on) == (None, 4096)
    # An unnamed batch below the target grows with it (llama.cpp caps ubatch at batch).
    assert _moe_spill_batch_ubatch(1024, None, **on) == (2048, 2048)
    for off in ("experts_on_host", "discrete_gpu"):
        assert _moe_spill_batch_ubatch(None, None, **{**on, off: False}) == (None, None)
    assert _moe_spill_batch_ubatch(None, None, **{**on, "user_named_batch": True}) == (None, None)
    assert _moe_spill_batch_ubatch(None, None, **{**on, "n_moe_layers": 0}) == (None, None)


# MoE experts in host RAM: --moe-cache-mib auto, and lazily read tables.

_MOE_CACHE = ["--moe-cache-mib", "auto"]


def _has_moe_cache(cmd):
    return any(cmd[i : i + 2] == _MOE_CACHE for i in range(len(cmd) - 1))


def _write_help_binary(tmp_path, name, help_text):
    script = tmp_path / name
    script.write_text("#!/bin/sh\ncat <<'HELP'\n" + help_text + "\nHELP\n")
    script.chmod(0o755)
    return str(script)


_HELP_BASE = (
    "-m,   --model FNAME                    model path\n"
    "--load-mode MODE                       how to load the model\n"
)


@pytest.mark.skipif(sys.platform == "win32", reason = "shell script stands in for llama-server")
@pytest.mark.parametrize(
    "extra_help, cache, auto, lazy",
    [
        ("", False, False, False),
        (
            "--moe-cache-mib N                      GPU cache size in MiB for the MoE experts "
            "kept in the CPU (default: 0, disabled)\n",
            True,
            False,
            False,
        ),
        (
            "--moe-cache-mib N|auto                 GPU cache size in MiB for the MoE experts "
            "kept in the CPU, or auto to size it from free VRAM (default: 0, disabled)\n"
            "-lzm, --lazy-mode MODE                 on-demand reading of certain tensors\n",
            True,
            True,
            True,
        ),
        ("--tensor-read-lazy MODE                on-demand reading\n", False, False, True),
    ],
    ids = ["old_build", "upstream_cache", "fork_auto", "pre_rename_lazy"],
)
def test_the_probe_reads_the_moe_cache_and_lazy_mode_flags(
    tmp_path, monkeypatch, extra_help, cache, auto, lazy
):
    monkeypatch.setattr(LlamaCppBackend, "_capability_cache", {})
    binary = _write_help_binary(
        tmp_path, f"llama-server-{cache}{auto}{lazy}", _HELP_BASE + extra_help
    )
    caps = LlamaCppBackend.probe_server_capabilities(binary)

    assert caps["help_probe_ok"] is True
    assert (
        caps["supports_moe_cache"],
        caps["supports_moe_cache_auto"],
        caps["supports_lazy_mode"],
    ) == (
        cache,
        auto,
        lazy,
    )
    assert caps["lazy_mode_flag"] == (
        ("--tensor-read-lazy" if "--tensor-read-lazy" in extra_help else "--lazy-mode")
        if lazy
        else None
    )


def test_a_failed_probe_advertises_no_moe_cache():
    caps = LlamaCppBackend.probe_server_capabilities("/nonexistent/llama-server")
    assert not caps["supports_moe_cache_auto"] and not caps["supports_lazy_mode"]


_CACHE_CAPS_ON = dict(
    supports_load_mode = True,
    # The 8 GiB --cache-ram default is charged to the cache's RAM admission.
    supports_cache_ram = True,
    supports_moe_cache = True,
    supports_moe_cache_auto = True,
    supports_lazy_mode = True,
)


@pytest.fixture
def _moe_cache_host(monkeypatch, _discrete_linux_host):
    import utils.hardware as hardware
    import utils.model_memory_settings as mm

    # A discrete CUDA host on every runner: macOS CI is Apple Silicon.
    monkeypatch.setattr(hardware, "is_apple_silicon", lambda: False)

    monkeypatch.setattr(mm, "get_model_memory_settings", lambda: (False, False))
    monkeypatch.setattr(mm, "get_keep_resident", lambda: False)
    monkeypatch.setattr(mm, "get_no_ram_reserve", lambda: False)
    monkeypatch.setattr(mm, "should_mlock", lambda: False)
    for name in (
        "LLAMA_ARG_MOE_CACHE_MIB",
        "LLAMA_ARG_OVERRIDE_TENSOR",
        "LLAMA_ARG_N_GPU_LAYERS",
        "LLAMA_ARG_DEVICE",
        "LLAMA_ARG_FIT",
        "LLAMA_ARG_LOAD_MODE",
        "LLAMA_ARG_MMAP",
        "LLAMA_ARG_NO_MMAP",
        "LLAMA_ARG_LAZY_MODE",
        "LLAMA_ARG_CACHE_RAM",
        "LLAMA_ARG_N_CPU_FFN",
        "LLAMA_ARG_RPC",
    ):
        monkeypatch.delenv(name, raising = False)


def _cache_launch(
    tmp_path,
    *,
    caps = None,
    moe = True,
    spilled = True,
    gpus = 1,
    ram_gib = 256,
    expert_gib = 15,
    lazy = None,
    arch = "qwen3moe",
    size_gib = None,
    memory = None,
    host_guard = False,
    **load_kwargs,
):
    """One MoE or dense launch, priced so the fit can answer none; host_guard restores RAM preflight."""
    if memory is None:
        memory = (
            [(i, _IN_BAND_CARD[0][1], _IN_BAND_CARD[0][2]) for i in range(gpus)]
            if spilled
            else [(i, 40_000, 48_000) for i in range(gpus)]
        )
    if size_gib is None:
        size_gib = 20 if spilled else 1
    backend, gguf = _moe_backend(tmp_path, size_gib = size_gib, memory = memory, moe = moe)
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda *a, **k: _GIB // 4
    backend._available_system_memory_mib = lambda: int(ram_gib * 1024)
    backend._gguf_tensor_scan = lambda _path: (
        arch,
        dict(lazy or {}),
        int(expert_gib * _GIB) if moe else 0,
    )
    full_caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    full_caps.update(_CACHE_CAPS_ON if caps is None else caps)
    backend.probe_server_capabilities = lambda _binary = None: full_caps
    if host_guard:
        _restore_host_guard(backend)
    cmd = _launch(backend, gguf, **load_kwargs)["cmd"]
    return backend, cmd


def _load_mode(cmd):
    values = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--load-mode"]
    return values[-1] if values else None


def test_a_spilled_moe_on_one_gpu_loading_pinned_gets_the_cache(tmp_path, _moe_cache_host):
    backend, cmd = _cache_launch(tmp_path)

    assert cmd[cmd.index("--fit") + 1] == "on", cmd
    assert _load_mode(cmd) == "none", cmd
    assert _has_moe_cache(cmd), cmd
    assert cmd.count("--moe-cache-mib") == 1
    # Next to the expert-spill micro-batch, which it never replaces.
    assert _ubatch_values(cmd) == ["2048"], cmd
    assert backend._moe_cache_flags == _MOE_CACHE


def _cpu_share(cmd):
    values = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--moe-cache-cpu-share"]
    return values


@pytest.mark.parametrize(
    "cell, env, extra, want",
    [
        ("default", None, None, []),
        ("env_auto", "auto", None, []),
        ("env_on", "on", None, ["1"]),
        ("env_one", "1", None, ["1"]),
        ("env_off", "off", None, []),
        ("env_zero", "0", None, []),
        ("env_half", "0.5", None, ["0.5"]),
        ("env_garbage", "abc", None, []),
        ("env_inf", "inf", None, []),
        ("env_negative", "-1", None, []),
        ("env_above_one", "2", None, []),
        ("env_nan", "nan", None, []),
        ("user_share_kept", None, ["--moe-cache-cpu-share", "0.25"], ["0.25"]),
        ("user_env_share_kept", None, None, []),
    ],
)
def test_the_cache_computes_decode_misses_on_the_cpu_only_on_request(
    tmp_path, _moe_cache_host, monkeypatch, cell, env, extra, want
):
    if cell == "user_env_share_kept":
        monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_CPU_SHARE", "0.25")
    else:
        monkeypatch.delenv("LLAMA_ARG_MOE_CACHE_CPU_SHARE", raising = False)
    if env is None:
        monkeypatch.delenv("UNSLOTH_MOE_CACHE_CPU_SHARE", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_MOE_CACHE_CPU_SHARE", env)
    kwargs = dict(extra_args = extra) if extra else {}
    backend, cmd = _cache_launch(
        tmp_path, caps = dict(_CACHE_CAPS_ON, supports_moe_cache_cpu_share = True), **kwargs
    )

    assert _has_moe_cache(cmd), cmd
    assert _cpu_share(cmd) == want, cmd
    ours = [] if extra or not want else ["--moe-cache-cpu-share", want[0]]
    assert backend._moe_cache_flags == _MOE_CACHE + ours


@pytest.mark.parametrize("kind", ["rocm", "vulkan", "metal", "unified", "sycl"])
def test_no_cpu_share_off_discrete_cuda(tmp_path, _moe_cache_host, monkeypatch, kind):
    monkeypatch.setenv("UNSLOTH_MOE_CACHE_CPU_SHARE", "on")
    monkeypatch.setattr(LlamaCppBackend, "_mtp_draft_gpu_backend", lambda self, binary = None: kind)
    backend, cmd = _cache_launch(
        tmp_path, caps = dict(_CACHE_CAPS_ON, supports_moe_cache_cpu_share = True)
    )
    assert _has_moe_cache(cmd), cmd
    assert _cpu_share(cmd) == [], cmd
    assert backend._moe_cache_flags == _MOE_CACHE


@pytest.mark.parametrize("gen", ["1", "3", "4", "5"])
def test_cpu_share_default_ignores_the_pcie_link(tmp_path, _moe_cache_host, monkeypatch, gen):
    from utils.hardware import gpu_query

    monkeypatch.delenv("LLAMA_ARG_MOE_CACHE_CPU_SHARE", raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_CACHE_CPU_SHARE", raising = False)
    calls = []
    real = gpu_query.run_nvidia_smi

    def _smi(args, *a, **k):
        if any("pcie.link" in str(x) for x in args):
            calls.append(args)
            return subprocess.CompletedProcess(args, 0, stdout = f"{gen}, 16, 16\n", stderr = "")
        return real(args, *a, **k)

    monkeypatch.setattr(gpu_query, "run_nvidia_smi", _smi)
    backend, cmd = _cache_launch(
        tmp_path, caps = dict(_CACHE_CAPS_ON, supports_moe_cache_cpu_share = True)
    )
    assert _has_moe_cache(cmd), cmd
    assert _cpu_share(cmd) == [], cmd
    assert backend._moe_cache_flags == _MOE_CACHE
    assert calls == []


def test_no_cpu_share_without_the_flag_or_without_the_cache(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_CACHE_CPU_SHARE", raising = False)
    _, cmd = _cache_launch(tmp_path)
    assert _has_moe_cache(cmd) and _cpu_share(cmd) == [], cmd
    _, cmd = _cache_launch(
        tmp_path, gpus = 2, caps = dict(_CACHE_CAPS_ON, supports_moe_cache_cpu_share = True)
    )
    assert not _has_moe_cache(cmd) and _cpu_share(cmd) == [], cmd


@pytest.mark.parametrize(
    "cell, kwargs",
    [
        ("dense", dict(moe = False)),
        ("no_spill", dict(spilled = False)),
        ("two_gpus", dict(gpus = 2)),
        # 15 GiB experts + 8 GiB prompt cache > 16 GiB RAM; the 20 GiB load alone fits.
        ("ram_cannot_pin_experts", dict(ram_gib = 24)),
        ("ram_cannot_pin_anything", dict(ram_gib = 8)),
        (
            "old_build",
            dict(
                caps = dict(_CACHE_CAPS_ON, supports_moe_cache = False, supports_moe_cache_auto = False)
            ),
        ),
        ("upstream_build_no_auto", dict(caps = dict(_CACHE_CAPS_ON, supports_moe_cache_auto = False))),
        ("user_mmap", dict(load_mode = "mmap")),
        ("user_mmap_extra", dict(extra_args = ["--load-mode", "mmap"])),
        ("manual_layers", dict(gpu_memory_mode = "manual", gpu_layers = 40)),
    ],
    ids = lambda v: v if isinstance(v, str) else "",
)
def test_the_moe_cache_stays_off(tmp_path, _moe_cache_host, cell, kwargs):
    backend, cmd = _cache_launch(tmp_path, **kwargs)

    assert not _has_moe_cache(cmd) and "--moe-cache-mib" not in cmd, (cell, cmd)
    assert backend._moe_cache_flags == []
    if cell == "ram_cannot_pin_experts":
        # Pinned without the cache: the cache never demotes a pinned load.
        assert _load_mode(cmd) == "none", cmd
    if cell == "ram_cannot_pin_anything":
        assert _load_mode(cmd) is None, cmd


@pytest.mark.parametrize(
    "extra_args",
    [
        ["-ot", r"blk\.\d+\.ffn_.*_exps\.=CPU"],
        ["--override-tensor", "exps=CUDA0"],
        ["-ngl", "30"],
        ["--n-gpu-layers", "99"],
        ["-cmoe"],
        ["--cpu-moe"],
        ["--n-cpu-moe", "10"],
        ["--moe-cache-mib", "4096"],
        ["--fit", "off"],
        ["--device", "CUDA0"],
        ["--tensor-split", "1,0"],
        ["-ncffn", "1"],
        ["--n-cpu-ffn=1"],
        ["--rpc", "127.0.0.1:50052"],
    ],
    ids = [
        "ot",
        "override_tensor",
        "ngl",
        "n_gpu_layers",
        "cmoe",
        "cpu_moe",
        "n_cpu_moe",
        "user_cache",
        "fit_off",
        "device",
        "tensor_split",
        "ncffn",
        "n_cpu_ffn_equals",
        "rpc",
    ],
)
def test_a_user_placement_flag_keeps_the_moe_cache_off(tmp_path, _moe_cache_host, extra_args):
    _backend, cmd = _cache_launch(tmp_path, extra_args = extra_args)

    assert not _has_moe_cache(cmd), cmd
    if "--moe-cache-mib" in extra_args:
        assert cmd.count("--moe-cache-mib") == 1 and cmd[cmd.index("--moe-cache-mib") + 1] == "4096"


@pytest.mark.parametrize(
    "name, value",
    [
        ("LLAMA_ARG_MOE_CACHE_MIB", "2048"),
        ("LLAMA_ARG_N_GPU_LAYERS", "20"),
        ("LLAMA_ARG_OVERRIDE_TENSOR", "exps=CPU"),
        ("LLAMA_ARG_FIT", "off"),
        ("LLAMA_ARG_N_CPU_FFN", "1"),
        ("LLAMA_ARG_RPC", "127.0.0.1:50052"),
    ],
)
def test_an_inherited_placement_keeps_the_moe_cache_off(
    tmp_path, _moe_cache_host, monkeypatch, name, value
):
    monkeypatch.setenv(name, value)
    _backend, cmd = _cache_launch(tmp_path)

    assert not _has_moe_cache(cmd), cmd


def test_the_resident_expert_share():
    share = llama_cpp_module._moe_resident_expert_share

    assert share(None, 15 * _GIB) is None
    assert share(3 * _GIB, 0) is None
    assert share(3 * _GIB, None) is None
    assert share(3 * _GIB, 15 * _GIB) == pytest.approx(0.8)
    assert share(-_GIB, 15 * _GIB) == 1.0
    assert share(30 * _GIB, 15 * _GIB) == 0.0


@pytest.mark.parametrize(
    "resident_share, admitted",
    [
        # L4, gemma-4-26B-A4B UD-Q4_K_XL under the --fit split at 8 / 12 / 16 GB.
        (0.197, False),
        (0.23, False),
        (0.25, True),
        # Inkling-2-Mini UD-Q4_K_M at 200K on 16 GB: the cache decodes 1.6-3.0x the split.
        (0.33, True),
        (0.35, True),
        (0.494, True),
        (0.527, True),
        (0.745, True),
        (0.75, True),
        (0.791, False),
        (0.824, False),
        (1.0, False),
        (None, False),
    ],
)
def test_the_cache_band(resident_share, admitted):
    admits = llama_cpp_module._moe_cache_share_admits

    assert admits(resident_share, drafter = False) is admitted
    assert admits(resident_share, drafter = True) is admitted
    # The switch overrides the band both ways, unknown share included.
    assert admits(resident_share, drafter = False, switch = "on") is True
    assert admits(resident_share, drafter = True, switch = "off") is False


def test_the_drafter_gate_is_one_constant(monkeypatch):
    admits = llama_cpp_module._moe_cache_share_admits
    monkeypatch.setattr(llama_cpp_module, "_MOE_CACHE_WITH_DRAFTER", False)

    assert admits(0.5, drafter = False) is True
    assert admits(0.5, drafter = True) is False
    assert admits(0.5, drafter = True, switch = "on") is True


@pytest.mark.parametrize(
    "before, after, kept",
    [
        # The 2048 buffer costs 14% of resident experts at 8 GB, 6% at 12 GB and 4% at 16 GB.
        (0.23, 0.197, False),
        (0.527, 0.494, True),
        (0.824, 0.791, True),
        # Nothing spills at the default micro-batch: the raise would only push experts off.
        (1.0, 0.95, False),
        (1.0, 1.0, False),
        # Unpriceable keeps today's raise.
        (None, None, True),
        (0.5, None, True),
        (0.0, 0.0, True),
    ],
)
def test_the_spill_raise_keeps_the_resident_experts(before, after, kept):
    keeps = llama_cpp_module._moe_spill_raise_keeps_experts

    assert keeps(before, after) is kept
    assert keeps(before, after, switch = "on") is True
    assert keeps(before, after, switch = "off") is False


@pytest.mark.parametrize(
    "raw, switch",
    [
        (None, "auto"),
        ("", "auto"),
        ("auto", "auto"),
        ("bogus", "auto"),
        ("1", "on"),
        (" ON ", "on"),
        ("force", "on"),
        ("0", "off"),
        ("Off", "off"),
        ("never", "off"),
    ],
)
def test_the_moe_switches(raw, switch):
    env = {} if raw is None else {"UNSLOTH_MOE_CACHE": raw}

    assert llama_cpp_module._moe_switch("UNSLOTH_MOE_CACHE", env) == switch


@pytest.mark.parametrize(
    "free_mib, cached",
    # Share of experts the --fit split keeps resident on a 20 GiB model: ~14%, ~53% or ~79%.
    [(14_000, False), (20_000, True), (24_000, False)],
    ids = ["below_band_split", "in_band_cache", "above_band_split"],
)
def test_the_resident_share_picks_cache_or_split(tmp_path, _moe_cache_host, free_mib, cached):
    backend, cmd = _cache_launch(tmp_path, memory = [(0, free_mib, 32_000)])

    assert cmd[cmd.index("--fit") + 1] == "on", cmd
    assert _load_mode(cmd) == "none", cmd
    assert _has_moe_cache(cmd) is cached, cmd
    assert backend._moe_cache_flags == (_MOE_CACHE if cached else [])
    # The flat compute-buffer estimate here costs the raise nothing, so it stays.
    assert _ubatch_values(cmd) == ["2048"], cmd


def test_an_unpriceable_share_keeps_the_split(tmp_path, _moe_cache_host):
    # A larger pass-through --parallel was never priced, so the share is unknown.
    backend, cmd = _cache_launch(tmp_path, extra_args = ["--parallel", "4"])

    assert not _has_moe_cache(cmd), cmd
    assert backend._moe_cache_flags == []


def test_a_smaller_pass_through_parallel_keeps_the_split(tmp_path, _moe_cache_host):
    # Priced at 4 slots, launched with 1: the share would be understated, so it is unknown.
    caps = dict(_CACHE_CAPS_ON, supports_kv_unified = True)
    backend, cmd = _cache_launch(tmp_path, caps = caps, n_parallel = 4)
    assert cmd[cmd.index("--parallel") + 1] == "4", cmd
    assert _has_moe_cache(cmd), cmd

    backend, cmd = _cache_launch(tmp_path, caps = caps, n_parallel = 4, extra_args = ["--parallel", "1"])
    assert not _has_moe_cache(cmd), cmd
    assert backend._moe_cache_flags == []
    # The same value as Studio's is still priced.
    backend, cmd = _cache_launch(tmp_path, caps = caps, n_parallel = 4, extra_args = ["-np", "4"])
    assert _has_moe_cache(cmd), cmd


@pytest.mark.parametrize(
    "extra_args, env",
    [
        (["--fit-ctx", "4096"], {}),
        (["-fitc=65536"], {}),
        ([], {"LLAMA_ARG_FIT_CTX": "4096"}),
    ],
    ids = ["argv", "short_equals", "env"],
)
def test_a_pass_through_fit_ctx_keeps_the_split(
    tmp_path, _moe_cache_host, monkeypatch, extra_args, env
):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    backend, cmd = _cache_launch(tmp_path, extra_args = extra_args)

    assert not _has_moe_cache(cmd), cmd
    assert backend._moe_cache_flags == []


def test_a_fit_ctx_equal_to_studios_still_prices_the_share(tmp_path, _moe_cache_host, monkeypatch):
    caps = dict(_CACHE_CAPS_ON, supports_fit_ctx = True)
    _backend, cmd = _cache_launch(tmp_path, caps = caps, n_ctx = 8192)
    assert cmd[cmd.index("--fit-ctx") + 1] == "8192", cmd
    assert _has_moe_cache(cmd), cmd

    _backend, cmd = _cache_launch(tmp_path, caps = caps, n_ctx = 8192, extra_args = ["--fit-ctx", "8192"])
    assert _has_moe_cache(cmd), cmd
    # Studio's emitted --fit-ctx beats an inherited one.
    monkeypatch.setenv("LLAMA_ARG_FIT_CTX", "4096")
    _backend, cmd = _cache_launch(tmp_path, caps = caps, n_ctx = 8192)
    assert _has_moe_cache(cmd), cmd
    _backend, cmd = _cache_launch(tmp_path, caps = caps, n_ctx = 8192, extra_args = ["--fit-ctx", "4096"])
    assert not _has_moe_cache(cmd), cmd


@pytest.mark.parametrize(
    "switch, free_mib, cached",
    [
        ("on", 24_000, True),
        ("on", 14_000, True),
        ("off", 20_000, False),
        ("auto", 20_000, True),
        ("bogus", 24_000, False),
    ],
)
def test_the_cache_switch_overrides_the_band(
    tmp_path, _moe_cache_host, monkeypatch, switch, free_mib, cached
):
    monkeypatch.setenv("UNSLOTH_MOE_CACHE", switch)
    backend, cmd = _cache_launch(tmp_path, memory = [(0, free_mib, 32_000)])

    assert _has_moe_cache(cmd) is cached, cmd
    assert backend._moe_cache_flags == (_MOE_CACHE if cached else [])


def test_the_cache_switch_on_still_needs_an_eligible_launch(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_CACHE", "on")

    _backend, cmd = _cache_launch(tmp_path, gpus = 2)
    assert not _has_moe_cache(cmd), cmd
    _backend, cmd = _cache_launch(tmp_path, ram_gib = 24)
    assert not _has_moe_cache(cmd), cmd
    _backend, cmd = _cache_launch(tmp_path, extra_args = ["--moe-cache-mib", "0"])
    assert cmd.count("--moe-cache-mib") == 1 and cmd[cmd.index("--moe-cache-mib") + 1] == "0"


def _ubatch_sized_compute_buffer(monkeypatch, raise_cost_gib):
    """A compute buffer that grows by ``raise_cost_gib`` from the default micro-batch
    to the expert-spill one, like gemma-4's 364 -> 616 MiB (plus host share)."""

    def estimate(
        self,
        *,
        n_ubatch = None,
        n_parallel = 1,
        per_device_tensor = False,
        **_kw,
    ):
        base = _GIB // 2
        if n_ubatch is not None and int(n_ubatch) >= 2048:
            return base + int(raise_cost_gib * _GIB)
        return base

    monkeypatch.setattr(LlamaCppBackend, "_estimate_compute_buffer_bytes", estimate)


@pytest.mark.parametrize(
    "free_mib, ubatch, cached",
    [
        # ~25% resident, the full raise costs ~27% and no cache would serve it: the smaller raise
        # (only the full one grows this compute buffer) keeps the experts, split.
        (11_000, "1536", False),
        # ~44% resident, the full raise would cost ~15%, but the expert cache serves what it evicts.
        (14_000, "2048", True),
        # ~70% resident, the raise costs ~10% or less: raised, and 63% is in the band.
        (18_000, "2048", True),
        # ~83% resident, the raise costs ~8%: raised, 77% is above the band, so split.
        (20_000, "2048", False),
    ],
    ids = ["tight_split", "tight_cache", "roomy_cache", "roomy_split"],
)
def test_the_spill_raise_is_priced_against_the_resident_experts(
    tmp_path, _moe_cache_host, monkeypatch, free_mib, ubatch, cached
):
    monkeypatch.setattr(llama_cpp_module, "_MOE_SPILL_CACHE_MIN_KEPT", 0.5)
    _ubatch_sized_compute_buffer(monkeypatch, 1.0)
    backend, cmd = _cache_launch(tmp_path, memory = [(0, free_mib, 32_000)])

    assert _ubatch_values(cmd) == [ubatch], cmd
    assert backend._moe_spill_batch_restore is not None
    assert _has_moe_cache(cmd) is cached, cmd


def test_no_raise_when_neither_a_smaller_one_nor_the_cache_keeps_the_experts(
    tmp_path, _moe_cache_host, monkeypatch
):
    _ubatch_sized_compute_buffer(monkeypatch, 1.0)
    monkeypatch.setattr(llama_cpp_module, "_MOE_SPILL_PARTIAL_N_UBATCHES", ())
    backend, cmd = _cache_launch(tmp_path, memory = [(0, 11_000, 32_000)])

    assert _ubatch_values(cmd) == [], cmd
    assert backend._moe_spill_batch_restore is None
    assert not _has_moe_cache(cmd), cmd


@pytest.mark.parametrize("partials, ubatch", [((1536, 1024), ["1536"]), ((), [])])
def test_a_raise_the_cache_would_serve_falls_back_when_ram_cannot_pin_it(
    tmp_path, _moe_cache_host, monkeypatch, partials, ubatch
):
    # The tight_cache plan, on a host whose RAM cannot pin the experts: no cache serves the raise.
    monkeypatch.setattr(llama_cpp_module, "_MOE_SPILL_PARTIAL_N_UBATCHES", partials)
    _ubatch_sized_compute_buffer(monkeypatch, 1.0)
    backend, cmd = _cache_launch(tmp_path, memory = [(0, 14_000, 32_000)], ram_gib = 24)

    assert not _has_moe_cache(cmd), cmd
    assert _ubatch_values(cmd) == ubatch, cmd
    assert (backend._moe_spill_batch_restore is not None) is bool(ubatch)


@pytest.mark.parametrize(
    "load_kwargs",
    [dict(load_mode = "mmap"), dict(extra_args = ["--load-mode", "mmap"])],
    ids = ["setting", "extras"],
)
@pytest.mark.parametrize("partials, ubatch", [((1536, 1024), "1536"), ((), "512")])
def test_a_raise_the_cache_would_serve_falls_back_on_an_mmap_load(
    tmp_path, _moe_cache_host, monkeypatch, load_kwargs, partials, ubatch
):
    monkeypatch.setattr(llama_cpp_module, "_MOE_SPILL_CACHE_MIN_KEPT", 0.5)
    # The tight_cache plan under mmap: the cache is pinned-only, so it never serves the raise.
    monkeypatch.setattr(llama_cpp_module, "_MOE_SPILL_PARTIAL_N_UBATCHES", partials)
    _ubatch_sized_compute_buffer(monkeypatch, 1.0)
    backend, cmd = _cache_launch(tmp_path, memory = [(0, 14_000, 32_000)], **load_kwargs)

    assert not _has_moe_cache(cmd), cmd
    assert _ubatch_values(cmd)[0] == ubatch, cmd
    assert "--ubatch-size" in backend._moe_spill_batch_tokens[0], backend._moe_spill_batch_tokens
    assert ubatch in backend._moe_spill_batch_tokens[0]


@pytest.mark.parametrize("partials, fallback", [((1536, 1024), "1536"), ((), "512")])
def test_a_retry_that_drops_the_cache_drops_the_raise_it_kept(
    tmp_path, _moe_cache_host, monkeypatch, partials, fallback
):
    monkeypatch.setattr(llama_cpp_module, "_MOE_SPILL_CACHE_MIN_KEPT", 0.5)
    # The tight_cache plan keeps 2048 only on the cache; a retry without the cache must not.
    monkeypatch.setattr(llama_cpp_module, "_MOE_SPILL_PARTIAL_N_UBATCHES", partials)
    _ubatch_sized_compute_buffer(monkeypatch, 1.0)
    backend, cmd = _cache_launch(tmp_path, memory = [(0, 14_000, 32_000)])
    assert _has_moe_cache(cmd) and _ubatch_values(cmd) == ["2048"], cmd

    tokens_before = repr(backend._moe_spill_batch_tokens)
    retry = backend._drop_moe_cache(cmd, "retry")
    assert not _has_moe_cache(retry), retry
    assert _ubatch_values(retry) == [fallback], retry
    # Pure: a caller may discard the result.
    assert repr(backend._moe_spill_batch_tokens) == tokens_before
    # The CPU replay still finds and undoes the raise after the swap.
    assert _ubatch_values(backend._undo_moe_spill_batch(retry)) == []


@pytest.mark.parametrize("mode", ["pinned", "mmap", "retry"])
def test_a_partial_raise_kept_on_the_cache_room_falls_back_without_the_cache(
    tmp_path, _moe_cache_host, monkeypatch, mode
):
    # Qwen4: -ub 1024 keeps 80-90% of the cache's room, which fails the uncached 10% loss bound.
    monkeypatch.setattr(LlamaCppBackend, "_moe_cache_on_any_spill", lambda self, path: True)
    monkeypatch.setattr(llama_cpp_module, "_MOE_SPILL_PARTIAL_N_UBATCHES", (1024,))

    def estimate(
        self,
        *,
        n_ubatch = None,
        **_kw,
    ):
        ub = int(n_ubatch or 512)
        return _GIB // 2 + int((3.0 if ub >= 2048 else 1.0 if ub >= 1024 else 0) * _GIB)

    monkeypatch.setattr(LlamaCppBackend, "_estimate_compute_buffer_bytes", estimate)
    load = dict(load_mode = "mmap") if mode == "mmap" else {}
    backend, cmd = _cache_launch(tmp_path, memory = [(0, 14_000, 32_000)], **load)
    if mode == "retry":
        assert _has_moe_cache(cmd) and _ubatch_values(cmd) == ["1024"], cmd
        cmd = backend._drop_moe_cache(cmd, "retry")

    assert _has_moe_cache(cmd) is (mode == "pinned"), cmd
    assert _ubatch_values(cmd) == (["1024"] if mode == "pinned" else ["512"]), cmd


def _qwen4_dflash_drafter():
    """The Qwen4-35B-A3B DFlash Q8_0 sidecar, dims read off its published GGUF header."""
    db = LlamaCppBackend.__new__(LlamaCppBackend)
    for attr in (
        "_context_length",
        "_kv_lora_rank",
        "_sliding_window_pattern",
        "_ssm_inner_size",
        "_ssm_state_size",
        "_ssm_group_count",
        "_ssm_conv_kernel",
        "_full_attention_interval",
        "_key_length_mla",
        "_n_kv_heads_by_layer",
        "_kv_key_length_swa",
        "_kv_value_length_swa",
        "_indexer_key_length",
        "_compress_ratios",
        "_shared_kv_layers",
        "_nextn_predict_layers",
    ):
        setattr(db, attr, None)
    for attr, value in dict(
        _architecture = "dflash",
        _n_layers = 5,
        _n_heads = 16,
        _n_kv_heads = 2,
        _embedding_length = 2048,
        _kv_key_length = 128,
        _kv_value_length = 128,
        _feed_forward_length = 6144,
        _sliding_window = 2048,
        _vocab_size = 248320,
    ).items():
        setattr(db, attr, value)
    return db


@pytest.mark.parametrize(
    "drafter, draft_ub_priced, ubatch",
    [
        # The drafter's prompt graph grows with -ub: on this 16 GB card, 2048 and 1536 break the cache-room rule.
        (True, True, ["1024"]),
        (True, False, ["2048"]),
        (False, True, ["2048"]),
    ],
    ids = ["dflash", "dflash_unpriced_ub", "no_drafter"],
)
def test_a_spilled_qwen4_prices_the_dflash_prompt_graph_in_the_raise(
    tmp_path, _moe_cache_host, monkeypatch, drafter, draft_ub_priced, ubatch
):
    def estimate(
        self,
        *,
        n_ubatch = None,
        **_kw,
    ):
        ub = int(n_ubatch or 512)
        return _GIB // 2 + int(0.6 * _GIB * max(0, ub - 512) / 1536)

    monkeypatch.setattr(LlamaCppBackend, "_estimate_compute_buffer_bytes", estimate)
    draft = tmp_path / "dflash-Qwen4-35B-A3B-Q8_0.gguf"
    draft.write_bytes(b"draft")
    db = _qwen4_dflash_drafter()
    monkeypatch.setattr(
        LlamaCppBackend,
        "_draft_backend_for",
        lambda self, path: db if str(path) == str(draft) else None,
    )
    if not draft_ub_priced:
        priced = LlamaCppBackend._mtp_draft_compute_bytes
        monkeypatch.setattr(
            LlamaCppBackend,
            "_mtp_draft_compute_bytes",
            lambda self, n_ctx, **kw: priced(self, n_ctx, **{**kw, "n_ubatch": 512}),
        )
    real_moe_backend = _moe_backend

    def moe_backend(*args, **kwargs):
        backend, gguf = real_moe_backend(*args, **kwargs)
        main = backend._get_gguf_size_bytes
        backend._get_gguf_size_bytes = lambda path: (
            431_124_544 if str(path) == str(draft) else main(path)
        )
        return backend, gguf

    monkeypatch.setattr(sys.modules[__name__], "_moe_backend", moe_backend)
    spec = dict(speculative_type = "dflash", dflash_draft_path = str(draft)) if drafter else {}
    caps = dict(
        _CACHE_CAPS_ON,
        supports_dflash = True,
        supports_fit_target = True,
        supports_fit_ctx = True,
        spec_draft_n_max_flag = "--spec-draft-n-max",
    )
    _backend, cmd = _cache_launch(
        tmp_path,
        caps = caps,
        arch = "qwen4exp",
        size_gib = 19.5,
        expert_gib = 17,
        memory = [(0, 15_500, 16_311)],
        n_ctx = 65536,
        model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
        **spec,
    )

    assert ("draft-dflash" in cmd) is drafter, cmd
    assert _has_moe_cache(cmd), cmd
    assert _ubatch_values(cmd) == ubatch, cmd


@pytest.mark.parametrize(
    "cache_switch, cached",
    # Raise costs ~5% of experts (under the 10% rule), so it stays with or without the cache.
    [("auto", True), ("off", False)],
    ids = ["cache_takes_the_raise", "split_takes_the_raise"],
)
def test_a_cache_launch_keeps_a_raise_the_resident_rule_allows(
    tmp_path, _moe_cache_host, monkeypatch, cache_switch, cached
):
    _ubatch_sized_compute_buffer(monkeypatch, 0.4)
    monkeypatch.setenv("UNSLOTH_MOE_CACHE", cache_switch)
    backend, cmd = _cache_launch(tmp_path, memory = [(0, 15_000, 32_000)])

    assert _ubatch_values(cmd) == ["2048"], cmd
    assert backend._moe_spill_batch_restore is not None
    assert _has_moe_cache(cmd) is cached, cmd


@pytest.mark.parametrize(
    "free_mib, ubatch",
    [(11_000, ["1120"]), (14_000, ["2048"]), (18_000, ["2048"])],
    ids = ["tight_split", "tight_cache", "roomy"],
)
def test_a_skipped_raise_keeps_the_projector_micro_batch(
    tmp_path, _moe_cache_host, monkeypatch, free_mib, ubatch
):
    """gemma-4's vision projector needs -ub 1120; a skipped 2048 raise must hand it back."""
    monkeypatch.setattr(llama_cpp_module, "_MOE_SPILL_CACHE_MIN_KEPT", 0.5)
    monkeypatch.setattr(llama_cpp_module, "_launch_required_ubatch", lambda *a, **k: 1120)
    monkeypatch.setattr(llama_cpp_module, "_MOE_SPILL_PARTIAL_N_UBATCHES", ())
    _ubatch_sized_compute_buffer(monkeypatch, 1.0)
    _backend, cmd = _cache_launch(tmp_path, memory = [(0, free_mib, 32_000)])

    assert _ubatch_values(cmd) == ubatch, cmd


def test_the_v0_1_905_workaround_args_are_honoured(tmp_path, _moe_cache_host):
    """``--moe-cache-mib 0 -ub 512``, the workaround users ran on v0.1.906."""
    backend, cmd = _cache_launch(tmp_path, extra_args = ["--moe-cache-mib", "0", "-ub", "512"])

    assert backend._moe_cache_flags == []
    assert cmd.count("--moe-cache-mib") == 1 and cmd[cmd.index("--moe-cache-mib") + 1] == "0"
    assert _ubatch_values(cmd) == ["512"], cmd


def test_the_spill_ubatch_switch(tmp_path, _moe_cache_host, monkeypatch):
    _ubatch_sized_compute_buffer(monkeypatch, 1.0)

    # Auto skips the raise at 11,000 MiB free and keeps it at 18,000 (see above).
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "on")
    _backend, cmd = _cache_launch(tmp_path, memory = [(0, 11_000, 32_000)])
    assert _ubatch_values(cmd) == ["2048"], cmd

    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "off")
    _backend, cmd = _cache_launch(tmp_path, memory = [(0, 18_000, 32_000)])
    assert _ubatch_values(cmd) == [], cmd


def test_both_switches_on_restore_the_ungated_launch(tmp_path, _moe_cache_host, monkeypatch):
    """v0.1.906: the cache and the 2048 micro-batch on any eligible spill."""
    _ubatch_sized_compute_buffer(monkeypatch, 1.0)
    monkeypatch.setenv("UNSLOTH_MOE_CACHE", "on")
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "on")
    # Auto launches neither here (25% resident, a costly raise).
    _backend, cmd = _cache_launch(tmp_path, memory = [(0, 11_000, 32_000)])

    assert _has_moe_cache(cmd) and _ubatch_values(cmd) == ["2048"], cmd


def test_both_switches_off_restore_the_v0_1_905_launch(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_CACHE", "off")
    monkeypatch.setenv("UNSLOTH_MOE_SPILL_UBATCH", "off")
    _backend, cmd = _cache_launch(tmp_path)

    assert not _has_moe_cache(cmd) and _ubatch_values(cmd) == [], cmd
    assert _batch_values(cmd) in ([], ["2048"]), cmd


@pytest.mark.parametrize(
    "extra_args, ubatch",
    [(["-ub", "1024"], ["1024"]), (["-b", "4096"], [])],
    ids = ["user_ubatch", "user_batch"],
)
def test_a_user_batch_pair_wins_and_the_band_still_decides(
    tmp_path, _moe_cache_host, extra_args, ubatch
):
    backend, cmd = _cache_launch(tmp_path, extra_args = extra_args)

    assert _ubatch_values(cmd) == ubatch, cmd
    assert backend._moe_spill_batch_restore is None
    assert _has_moe_cache(cmd), cmd
    _backend, cmd = _cache_launch(tmp_path, extra_args = extra_args, memory = [(0, 24_000, 32_000)])
    assert not _has_moe_cache(cmd), cmd


def test_an_unsized_inherited_projector_skips_the_cache_not_the_placement(
    tmp_path, _moe_cache_host, monkeypatch
):
    # An unsized LLAMA_ARG_MMPROJ_URL leaves the fit's model size unknown.
    monkeypatch.setenv("LLAMA_ARG_MMPROJ_URL", "https://example.invalid/mmproj.gguf")
    warnings = _override_log(monkeypatch)
    backend, cmd = _cache_launch(tmp_path)

    assert not any("GPU selection failed" in line for line in warnings), warnings
    assert not _has_moe_cache(cmd) and backend._moe_cache_flags == []


def test_the_moe_cache_eligibility_gates(tmp_path, _moe_cache_host):
    backend, _gguf = _moe_backend(tmp_path, **_SPILLED)
    on = dict(
        caps = _CACHE_CAPS_ON,
        gpu_memory_mode = "auto",
        use_fit = True,
        experts_on_host = True,
        discrete_gpu = True,
        gpu_indices = [0],
        detected_gpus = [(0, 8_000), (1, 8_000)],
        is_vulkan_backend = False,
        tensor_parallel = False,
        extra_args = [],
        env = {},
    )
    assert backend._moe_cache_auto_eligible(**on) is True
    for off in (
        dict(use_fit = False),
        dict(experts_on_host = False),
        dict(discrete_gpu = False),
        dict(is_vulkan_backend = True),
        dict(tensor_parallel = True),
        dict(gpu_memory_mode = "manual"),
        dict(gpu_indices = [0, 1]),
        dict(gpu_indices = None),
        dict(caps = {}),
        dict(extra_args = ["--fit", "off"]),
        dict(env = {"LLAMA_ARG_FIT": "off"}),
    ):
        assert backend._moe_cache_auto_eligible(**{**on, **off}) is False, off
    assert backend._moe_cache_auto_eligible(
        **{**on, "gpu_indices": None, "detected_gpus": [(0, 8_000)]}
    )
    backend._n_experts = None
    assert backend._moe_cache_auto_eligible(**on) is False


def test_every_retry_drops_the_moe_cache_first():
    backend = LlamaCppBackend()
    argv = ["llama-server", "-m", "x.gguf", "--fit", "on", "--load-mode", "none", *_MOE_CACHE]
    # Not this launch's: a user's identical flag is theirs.
    assert backend._drop_moe_cache(argv, "test") == argv

    backend._moe_cache_flags = list(_MOE_CACHE)
    assert backend._drop_moe_cache(argv, "test") == argv[:-2]
    # The CPU replay hands back the uncached argv as well.
    assert backend._drop_moe_cache(argv[:-2], "test") == argv[:-2]


@pytest.mark.parametrize(
    "crash_line, retried",
    [
        (
            "llama_init_from_model: failed to initialize the context: MoE cache is too small to hold the experts of one token",
            True,
        ),
        (
            "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4096.00 MiB on device 0: cudaMalloc failed: out of memory",
            True,
        ),
        ("error: unknown model architecture: 'foo'", False),
        # Logged on every healthy cache setup: a later failure is not the cache's.
        (
            "common_fit_params: moe cache auto: 12288 MiB, 96 experts resident\n"
            "llama_moe_cache_init: MoE cache size = 12288.00 MiB\n"
            "error: unknown model architecture: 'foo'",
            False,
        ),
        (
            "llama_moe_cache_init: MoE cache size = 12288.00 MiB\n"
            "llama-moe-cache.cpp:412: GGML_ABORT: the MoE cache is too small for the "
            "experts selected in layer 7",
            True,
        ),
        ("failed to allocate the MoE cache buffers", True),
    ],
    ids = ["cache_error", "cuda_oom", "unrelated", "info_lines_then_unrelated", "abort", "alloc"],
)
def test_a_cache_crash_retries_once_without_the_cache(
    tmp_path, _moe_cache_host, crash_line, retried
):
    spawned = []

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return _REAL_POPEN(cmd, **kwargs)
        spawned.append(list(cmd))
        crashed = len(spawned) == 1
        return type(
            "Process",
            (),
            {
                "pid": 100 + len(spawned),
                "stdout": iter([crash_line + "\n"]) if crashed else iter(()),
                "returncode": 1 if crashed else None,
                "poll": lambda self: 1 if crashed else None,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: 1 if crashed else 0,
                "kill": lambda self: None,
            },
        )()

    backend, gguf = _moe_backend(tmp_path, size_gib = 20, memory = _IN_BAND_CARD)
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda *a, **k: _GIB // 4
    backend._available_system_memory_mib = lambda: 256 * 1024
    backend._gguf_tensor_scan = lambda _path: ("qwen3moe", {}, 15 * _GIB)
    full_caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    full_caps.update(_CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary = None: full_caps

    def health(timeout, **_kw):
        if len(spawned) == 1:
            backend._stdout_lines = [crash_line]
            return False
        return True

    backend._wait_for_health = health
    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        try:
            backend.load_model(GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test"))
        except Exception:
            pass

    assert _has_moe_cache(spawned[0]), spawned[0]
    if retried:
        assert len(spawned) >= 2 and not _has_moe_cache(spawned[1]), spawned
        assert _without_cache(spawned[0]) == spawned[1]
    else:
        assert len(spawned) < 2 or spawned[1] != _without_cache(spawned[0])


def test_a_compute_buffer_failure_retries_at_the_default_ubatch(
    tmp_path, _moe_cache_host, monkeypatch
):
    """The raised micro-batch's compute buffer did not fit: same launch at the default first."""
    _ubatch_sized_compute_buffer(monkeypatch, 0.4)
    crash_line = "llama_init_from_model: failed to initialize the context: failed to allocate compute pp buffers"
    spawned = []

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return _REAL_POPEN(cmd, **kwargs)
        spawned.append(list(cmd))
        crashed = len(spawned) == 1
        return type(
            "Process",
            (),
            {
                "pid": 100 + len(spawned),
                "stdout": iter([crash_line + "\n"]) if crashed else iter(()),
                "returncode": 1 if crashed else None,
                "poll": lambda self: 1 if crashed else None,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: 1 if crashed else 0,
                "kill": lambda self: None,
            },
        )()

    backend, gguf = _moe_backend(tmp_path, size_gib = 20, memory = [(0, 15_000, 32_000)])
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda *a, **k: _GIB // 4
    backend._available_system_memory_mib = lambda: 256 * 1024
    backend._gguf_tensor_scan = lambda _path: ("qwen3moe", {}, 15 * _GIB)
    full_caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    full_caps.update(_CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary = None: full_caps

    def health(timeout, **_kw):
        if len(spawned) == 1:
            backend._stdout_lines = [crash_line]
            return False
        return True

    backend._wait_for_health = health
    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        try:
            backend.load_model(GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test"))
        except Exception:
            pass

    assert _ubatch_values(spawned[0]) == ["2048"], spawned[0]
    assert len(spawned) >= 2, spawned
    assert _ubatch_values(spawned[1]) == [], spawned[1]
    # Only the micro-batch changes: the expert cache and the rest of the launch stay.
    assert _has_moe_cache(spawned[1]), spawned[1]


@pytest.mark.parametrize(
    "raise_cost_gib, ubatch",
    [(0.3, ["2048"]), (1.5, ["1024"]), (6.0, [])],
    ids = ["full_fits", "smaller_fits", "none_fits"],
)
def test_an_unpriced_raise_is_priced_against_the_card(
    tmp_path, _moe_cache_host, monkeypatch, raise_cost_gib, ubatch
):
    """No resident-share price (manual layers, several cards): the raise's extra compute buffer
    must fit a slice of the card; the largest micro-batch that does wins."""

    def estimate(
        self,
        *,
        n_ubatch = None,
        n_parallel = 1,
        per_device_tensor = False,
        **_kw,
    ):
        ub = int(n_ubatch or 512)
        return _GIB // 2 + int(raise_cost_gib * _GIB * max(0, ub - 512) / 1536)

    monkeypatch.setattr(LlamaCppBackend, "_estimate_compute_buffer_bytes", estimate)
    monkeypatch.setattr(llama_cpp_module, "_moe_resident_expert_share", lambda *a, **k: None)
    _backend, cmd = _cache_launch(tmp_path, memory = [(0, 8_000, 32_000)])

    assert _ubatch_values(cmd) == ubatch, cmd


def test_no_raise_pushes_the_dense_weights_off_the_card(tmp_path, _moe_cache_host, monkeypatch):
    """Nothing resident before or after reads as no loss; the raise must still leave the dense
    weights room (a 1M context's ub 2048 buffer did not, and the load failed)."""

    def estimate(
        self,
        *,
        n_ubatch = None,
        n_parallel = 1,
        per_device_tensor = False,
        **_kw,
    ):
        ub = int(n_ubatch or 512)
        return _GIB // 2 + int(3 * _GIB * max(0, ub - 512) / 1536)

    monkeypatch.setattr(LlamaCppBackend, "_estimate_compute_buffer_bytes", estimate)
    _backend, cmd = _cache_launch(tmp_path, memory = [(0, 6_000, 32_000)])

    assert _ubatch_values(cmd) == [], cmd


def _without_cache(cmd):
    for i in range(len(cmd) - 1):
        if cmd[i : i + 2] == _MOE_CACHE:
            return cmd[:i] + cmd[i + 2 :]
    return list(cmd)


# Qwen3.8-Flash-Next IQ1_S (arch qwen4exp), sizes from its GGUF header.
_QWEN38_TOTAL = int(67.55 * _GIB)
_QWEN38_PLE = int(26.82 * _GIB)  # per_layer_token_embd.weight, TENSOR_READ_LAZY
_QWEN38_EXPERTS = int(37.11 * _GIB)


class _RamStub:
    """Only what the load-mode predicate touches."""

    def __init__(self, avail_mib):
        self._avail_mib = avail_mib

    def _available_system_memory_mib(self):
        return self._avail_mib

    def _amd_apu_wants_unified_memory(self, gpu_indices = None):
        return False

    _fits_without_paging = LlamaCppBackend._fits_without_paging
    _unified_pool_gpu_ids = LlamaCppBackend._unified_pool_gpu_ids
    _FIT_LOAD_MODE = LlamaCppBackend._FIT_LOAD_MODE


def _qwen38_mode(
    lazy_bytes,
    host_only_bytes = 0,
    monkeypatch = None,
):
    # 16 GiB card (15.5 free, 1 GiB margin), 30 GiB RAM available, 0.5 GiB KV + compute.
    return LlamaCppBackend._fit_derived_load_mode(
        _RamStub(30 * 1024),
        model_size = _QWEN38_TOTAL,
        kv_cache_bytes = _GIB // 2,
        compute_buffer_flat = _GIB // 2,
        host_only_bytes = host_only_bytes,
        gpus = [(0, int(15.5 * 1024))],
        gpu_indices = [0],
        fit_margin_mib = 1024,
        lazy_read_bytes = lazy_bytes,
        extra_args = [],
        env = {},
    )


def test_a_lazily_read_table_is_not_pinned_ram(monkeypatch):
    import utils.hardware as hardware

    monkeypatch.setattr(hardware, "is_apple_silicon", lambda: False)
    # 67.55 + 1 GiB against 14.5 GiB of VRAM leaves 54 GiB for 28 GiB of RAM: mmap.
    assert _qwen38_mode(0) is None
    # Without the 26.82 GiB table: 41.7 GiB, 27.2 GiB of RAM, which fits pinned.
    assert _qwen38_mode(_QWEN38_PLE) == LlamaCppBackend._FIT_LOAD_MODE
    # The cache needs all 37.11 GiB of experts pinned: pinned without it.
    assert _qwen38_mode(_QWEN38_PLE, host_only_bytes = _QWEN38_EXPERTS) is None


@pytest.mark.parametrize(
    "arch, size, extra_args, env, expected",
    [
        ("qwen4exp", _QWEN38_PLE, [], {}, _QWEN38_PLE),
        ("gemma4", _QWEN38_PLE, [], {}, _QWEN38_PLE),
        # Another architecture's table of the same name is read like any tensor.
        ("qwen3moe", _QWEN38_PLE, [], {}, 0),
        # At or under 4 GiB, auto loads it normally; explicit "on" modes read it lazily anyway.
        ("qwen4exp", 4 * _GIB, [], {}, 0),
        ("qwen4exp", 4 * _GIB, ["-lzm", "on"], {}, 4 * _GIB),
        ("qwen4exp", 4 * _GIB, ["-lzm", "on-direct"], {}, 4 * _GIB),
        ("qwen4exp", _QWEN38_PLE, ["-lzm", "off"], {}, 0),
        ("qwen4exp", _QWEN38_PLE, ["--lazy-mode=off"], {}, 0),
        ("qwen4exp", _QWEN38_PLE, [], {"LLAMA_ARG_LAZY_MODE": "off"}, 0),
        # Last wins over the env twin.
        (
            "qwen4exp",
            _QWEN38_PLE,
            ["--lazy-mode", "auto"],
            {"LLAMA_ARG_LAZY_MODE": "off"},
            _QWEN38_PLE,
        ),
    ],
    ids = [
        "qwen4exp",
        "gemma4",
        "other_arch",
        "under_4gib",
        "on",
        "on_direct",
        "lzm_off",
        "inline_off",
        "env_off",
        "argv_beats_env",
    ],
)
def test_lazy_table_bytes(arch, size, extra_args, env, expected):
    backend = LlamaCppBackend()
    backend._gguf_tensor_scan = lambda _path: (arch, {"per_layer_token_embd.weight": size}, 0)
    caps = {"supports_lazy_mode": True}
    got = backend._lazy_read_host_bytes("/m.gguf", caps = caps, extra_args = extra_args, env = env)
    assert got == expected
    # A build without lazy reads loads every tensor.
    assert backend._lazy_read_host_bytes("/m.gguf", caps = {}, extra_args = extra_args, env = env) == 0


def _write_tensor_gguf(path, architecture, tensors):
    """A GGUF with real tensor infos (name, dims, ggml_type) and F32 data packed back to back."""

    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 1)
    header += string("general.architecture") + struct.pack("<I", 8) + string(architecture)
    offset = 0
    for name, dims, ggml_type in tensors:
        header += string(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        header += struct.pack("<I", ggml_type) + struct.pack("<Q", offset)
        n = 1
        for d in dims:
            n *= d
        offset += -(-n * 4 // 32) * 32
    header += b"\0" * (-len(header) % 32)
    path.write_bytes(header + b"\0" * offset)
    return path


def test_the_header_scan_sums_shards(tmp_path):
    f32 = 0
    _write_tensor_gguf(
        tmp_path / "m-00001-of-00002.gguf",
        "qwen4exp",
        [
            ("per_layer_token_embd.weight", (8, 4), f32),
            ("blk.0.ffn_up_exps.weight", (4, 4, 2), f32),
        ],
    )
    _write_tensor_gguf(
        tmp_path / "m-00002-of-00002.gguf",
        "",
        [("blk.1.ffn_down_exps.weight", (4, 4, 2), f32), ("blk.1.attn_q.weight", (4, 4), f32)],
    )
    backend = LlamaCppBackend()
    arch, named, experts = backend._gguf_tensor_scan(str(tmp_path / "m-00001-of-00002.gguf"))

    assert arch == "qwen4exp"
    assert named == {"per_layer_token_embd.weight": 8 * 4 * 4}
    assert experts == 2 * 4 * 4 * 2 * 4
    # A missing shard reads as unknown, which discounts nothing.
    (tmp_path / "m-00002-of-00002.gguf").unlink()
    assert LlamaCppBackend()._gguf_tensor_scan(str(tmp_path / "m-00001-of-00002.gguf")) is None


def test_a_resident_table_that_crowds_out_the_pinned_experts_is_read_lazily_for_the_cache(
    tmp_path, _moe_cache_host
):
    """RAM fits either the table or pinned experts: read the table lazily (no --lazy-mode off)."""
    lazy = {"per_layer_token_embd.weight": 8 * _GIB}
    # 32 GiB with 20 GiB of experts on the 20,000 MiB card: pinning the experts needs
    # 20 + 8 (prompt cache) beside the 8 GiB table, more than 34 GiB of RAM.
    shape = dict(lazy = lazy, arch = "qwen4exp", size_gib = 32, expert_gib = 20)
    backend, cmd = _cache_launch(tmp_path, ram_gib = 34, **shape)

    assert _has_moe_cache(cmd), cmd
    assert cmd.count("--moe-cache-mib") == 1
    assert _load_mode(cmd) == "none", cmd
    assert "--lazy-mode" not in cmd and backend._lazy_mode_flags == [], cmd
    assert backend._moe_cache_flags == _MOE_CACHE

    # With the RAM for both, the table stays resident beside the pinned cache.
    backend, cmd = _cache_launch(tmp_path, ram_gib = 256, **shape)
    assert _has_moe_cache(cmd) and _load_mode(cmd) == "none", cmd
    assert cmd[cmd.index("--lazy-mode") + 1] == "off", cmd
    assert backend._lazy_mode_flags == ["--lazy-mode", "off"]

    # Too little RAM even with a lazy table: no cache; the table matches a build without one.
    no_cache = dict(_CACHE_CAPS_ON, supports_moe_cache = False, supports_moe_cache_auto = False)
    reference, reference_cmd = _cache_launch(tmp_path, ram_gib = 26, caps = no_cache, **shape)
    backend, cmd = _cache_launch(tmp_path, ram_gib = 26, **shape)
    assert not _has_moe_cache(cmd), cmd
    assert backend._lazy_mode_flags == reference._lazy_mode_flags, (cmd, reference_cmd)
    assert ("--lazy-mode" in cmd) == ("--lazy-mode" in reference_cmd), (cmd, reference_cmd)


@pytest.mark.parametrize(
    "cell, kwargs, env",
    [
        ("setting", dict(load_mode = "mmap"), {}),
        ("extra_args", dict(extra_args = ["--load-mode", "mmap"]), {}),
        ("env", {}, {"LLAMA_ARG_LOAD_MODE": "mmap"}),
    ],
    ids = lambda v: v if isinstance(v, str) else "",
)
def test_a_user_mmap_keeps_the_resident_table_when_the_cache_stays_off(
    tmp_path, _moe_cache_host, monkeypatch, cell, kwargs, env
):
    """The lazy table is only worth it for the cache: a user's mmap keeps the cache off
    (it needs a pinned load), so --lazy-mode off and the resident table must stay."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    lazy = {"per_layer_token_embd.weight": 8 * _GIB}
    shape = dict(lazy = lazy, arch = "qwen4exp", size_gib = 32, expert_gib = 20)
    backend, cmd = _cache_launch(tmp_path, ram_gib = 34, **shape, **kwargs)

    assert not _has_moe_cache(cmd), (cell, cmd)
    assert backend._moe_cache_flags == []
    assert cmd[cmd.index("--lazy-mode") + 1] == "off", (cell, cmd)
    assert backend._lazy_mode_flags == ["--lazy-mode", "off"]


def test_the_launch_discounts_the_lazy_table(tmp_path, _moe_cache_host):
    """A 20 GiB MoE fits 8 GiB VRAM and 12 GiB RAM only if the lazy 12 GiB table is excluded."""
    plain = _cache_launch(
        tmp_path,
        ram_gib = 12,
        caps = dict(_CACHE_CAPS_ON, supports_moe_cache_auto = False),
        memory = _EIGHT_GIB_CARD,
    )[1]
    assert _load_mode(plain) is None, plain

    lazy = {"per_layer_token_embd.weight": 12 * _GIB}
    no_auto = dict(_CACHE_CAPS_ON, supports_moe_cache_auto = False)
    card = dict(memory = _EIGHT_GIB_CARD)
    _b, cmd = _cache_launch(tmp_path, ram_gib = 12, lazy = lazy, caps = no_auto, **card)
    assert _load_mode(cmd) is None, "qwen3moe does not mark the table lazy"

    # The prompt cache is off so only the table decides: a pinned load has to leave room for the
    # cache it would grow into, and 12 GiB cannot hold the 8 GiB default beside the weights.
    _b, cmd = _cache_launch(
        tmp_path, ram_gib = 12, lazy = lazy, arch = "qwen4exp", caps = no_auto, cache_ram = 0, **card
    )
    assert _load_mode(cmd) == "none", cmd
    # And "-lzm off" makes it an ordinary tensor again.
    _b, cmd = _cache_launch(
        tmp_path,
        ram_gib = 12,
        lazy = lazy,
        arch = "qwen4exp",
        caps = no_auto,
        extra_args = ["-lzm", "off"],
        **card,
    )
    assert _load_mode(cmd) is None, cmd


@pytest.mark.parametrize("ram_gib, cached", [(60, True), (40, False)])
def test_the_cache_admission_counts_the_experts_once(
    tmp_path, _moe_cache_host, monkeypatch, ram_gib, cached
):
    """Counting experts twice (model_size plus RAM) refused a 60 GiB host; the RAM admission decides."""
    monkeypatch.setenv("UNSLOTH_MOE_CACHE", "on")
    backend, cmd = _cache_launch(
        tmp_path,
        size_gib = _QWEN38_TOTAL / _GIB,
        memory = [(0, 24_000, 24_576)],
        ram_gib = ram_gib,
        expert_gib = _QWEN38_EXPERTS / _GIB,
        lazy = {"per_layer_token_embd.weight": _QWEN38_PLE},
        arch = "qwen4exp",
    )

    # Pinned either way: the cache never demotes a pinned load.
    assert _load_mode(cmd) == "none", cmd
    assert _has_moe_cache(cmd) is cached, cmd
    assert backend._moe_cache_flags == (_MOE_CACHE if cached else [])


@pytest.mark.parametrize("ram_gib, cached", [(45, False), (60, True)])
def test_qwen38_on_a_16gib_card_launches_pinned_past_the_host_guard(
    tmp_path, _moe_cache_host, monkeypatch, ram_gib, cached
):
    """Qwen3.8-Flash-Next IQ1_S on one 16 GiB card, end to end with the real host-RAM
    preflight. The fit leaves the 26.82 GiB lazy table out and picks "none"; the
    preflight charged the whole 67.55 GiB file, read a shortfall, and the pageable
    rewrite took the pinned mode (and with it the cache) back out. Forced on: ~13% of
    the experts stay resident, below the band, so auto keeps the split here."""
    monkeypatch.setenv("UNSLOTH_MOE_CACHE", "on")
    backend, cmd = _cache_launch(
        tmp_path,
        size_gib = _QWEN38_TOTAL / _GIB,
        memory = [(0, 15_500, 16_384)],
        ram_gib = ram_gib,
        expert_gib = _QWEN38_EXPERTS / _GIB,
        lazy = {"per_layer_token_embd.weight": _QWEN38_PLE},
        arch = "qwen4exp",
        host_guard = True,
    )

    assert _load_mode(cmd) == "none", cmd
    assert _has_moe_cache(cmd) is cached, cmd
    assert backend.last_load_warning is None, backend.last_load_warning


def test_the_host_guard_still_charges_a_table_read_in_full(tmp_path, _moe_cache_host):
    """Under "-lzm off" the table is an ordinary tensor: the same host is short."""
    _backend, cmd = _cache_launch(
        tmp_path,
        size_gib = _QWEN38_TOTAL / _GIB,
        memory = [(0, 15_500, 16_384)],
        ram_gib = 45,
        expert_gib = _QWEN38_EXPERTS / _GIB,
        lazy = {"per_layer_token_embd.weight": _QWEN38_PLE},
        arch = "qwen4exp",
        host_guard = True,
        extra_args = ["-lzm", "off"],
    )

    assert _load_mode(cmd) is None and not _has_moe_cache(cmd), cmd


def test_an_igpu_only_child_gets_no_auto_lazy_discount(tmp_path, _moe_cache_host, monkeypatch):
    """Without mmap, llama.cpp turns lazy auto off, so an iGPU child gets no lazy discount."""
    monkeypatch.setattr(LlamaCppBackend, "_lazy_auto_resolves_off", lambda self, **_kw: True)
    lazy = {"per_layer_token_embd.weight": 12 * _GIB}
    no_auto = dict(_CACHE_CAPS_ON, supports_moe_cache_auto = False)

    card = dict(memory = _EIGHT_GIB_CARD)
    _b, cmd = _cache_launch(tmp_path, ram_gib = 12, lazy = lazy, arch = "qwen4exp", caps = no_auto, **card)
    assert _load_mode(cmd) is None, cmd
    # An explicit "on" is read lazily on any device (prompt cache off, as above).
    _b, cmd = _cache_launch(
        tmp_path,
        ram_gib = 12,
        lazy = lazy,
        arch = "qwen4exp",
        caps = no_auto,
        extra_args = ["-lzm", "on"],
        cache_ram = 0,
        **card,
    )
    assert _load_mode(cmd) == "none", cmd


@pytest.mark.parametrize(
    "vulkan, gpu_indices, shared, rocm_unified, cuda_integrated, expected",
    [
        (False, [0], set(), set(), set(), False),
        (True, [0], {0}, set(), set(), True),
        # llama.cpp drops an iGPU from its default list once a discrete GPU is seen.
        (True, None, {1}, set(), set(), False),
        (False, [0], set(), {0}, set(), True),
        (False, [0, 1], set(), {0}, set(), False),
        (False, [0], set(), set(), {0}, True),
        (False, None, set(), set(), {0, 1}, True),
        (True, [0, 1], {1}, set(), set(), True),
        (True, [0, 1], set(), set(), set(), False),
        (True, [0, 1], {0, 1}, set(), set(), True),
        (True, None, set(), set(), set(), False),
        (True, None, {0, 1}, set(), set(), True),
        (False, [0, 1], set(), set(), {1}, False),
        (False, [0, 1], set(), set(), set(), False),
        (False, None, set(), set(), set(), False),
        (False, None, set(), set(), {1}, False),
    ],
    ids = [
        "discrete",
        "vulkan_igpu",
        "vulkan_mixed_default",
        "rocm_apu",
        "rocm_mixed",
        "cuda_soc",
        "cuda_soc_unpinned",
        "vulkan_mixed_explicit",
        "vulkan_all_discrete_explicit",
        "vulkan_all_integrated_explicit",
        "vulkan_discrete_default",
        "vulkan_all_integrated_default",
        "cuda_mixed_mask",
        "cuda_all_discrete_explicit",
        "cuda_discrete_default",
        "cuda_mixed_default",
    ],
)
def test_lazy_auto_resolves_off_only_where_llama_cpp_does(
    monkeypatch, vulkan, gpu_indices, shared, rocm_unified, cuda_integrated, expected
):
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set(rocm_unified))
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: set(cuda_integrated))
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_resolve_visible_physical_ids", staticmethod(lambda: [0, 1])
    )
    got = LlamaCppBackend()._lazy_auto_resolves_off(
        gpu_indices = gpu_indices,
        detected_gpus = [(0, 8_000), (1, 8_000)],
        shared_gpu_ids = shared,
        is_vulkan_backend = vulkan,
    )
    assert got is expected

    backend = LlamaCppBackend()
    backend._gguf_tensor_scan = lambda _path: (
        "qwen4exp",
        {"per_layer_token_embd.weight": _QWEN38_PLE},
        0,
    )
    caps = {"supports_lazy_mode": True}
    auto = backend._lazy_read_host_bytes("/m.gguf", caps = caps, env = {}, auto_resolves_off = got)
    on = backend._lazy_read_host_bytes(
        "/m.gguf", caps = caps, extra_args = ["-lzm", "on"], env = {}, auto_resolves_off = got
    )
    assert (auto, on) == ((0 if expected else _QWEN38_PLE), _QWEN38_PLE)


def _mixed_cuda_soc_host(monkeypatch):
    """A discrete card (0) beside an integrated SoC GPU (1) on a CUDA build."""
    for name, value in (
        ("_rocm_unified_memory_gpu_ids", set()),
        ("_integrated_cuda_gpu_ids", {1}),
        ("_integrated_cuda_probe_is_free", True),
        ("_resolve_visible_physical_ids", [0, 1]),
    ):
        monkeypatch.setattr(LlamaCppBackend, name, staticmethod(lambda value = value: value))


def _mixed_cuda_launch(
    tmp_path,
    ram_gib = 12,
    memory = ((0, 8_000, 16_000), (1, 1_000, 1_000)),
    **kw,
):
    return _cache_launch(
        tmp_path,
        ram_gib = ram_gib,
        lazy = {"per_layer_token_embd.weight": 12 * _GIB},
        arch = "qwen4exp",
        caps = dict(_CACHE_CAPS_ON, supports_moe_cache_auto = False),
        memory = list(memory),
        **kw,
    )


def _apu_qwen38(
    tmp_path,
    monkeypatch,
    *,
    gguf_gb,
    avail_gib,
    memory,
    apu_ids = (0,),
):
    backend, gguf = _apu_backend(
        tmp_path, gguf_gb = gguf_gb, avail_mib = avail_gib * 1024, monkeypatch = monkeypatch
    )
    backend._get_gpu_memory = lambda *_a, **_kw: list(memory)
    backend._get_gpu_free_memory = lambda *_a, **_kw: [(i, f) for i, f, _t in memory]
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set(apu_ids))
    )
    backend._gguf_tensor_scan = lambda _path: (
        "qwen4exp",
        {"per_layer_token_embd.weight": _QWEN38_PLE},
        0,
    )
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(_CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary = None: caps
    return backend, gguf


@pytest.mark.parametrize(
    "load_kwargs",
    [dict(), dict(gpu_ids = [0, 1])],
    ids = ["default_selection", "picker_mask"],
)
def test_a_mixed_cuda_host_keeps_the_lazy_discount_through_the_preflight(
    tmp_path, _moe_cache_host, monkeypatch, load_kwargs
):
    """No --device list. The prompt cache is off so only the lazy discount decides the pin."""
    _mixed_cuda_soc_host(monkeypatch)
    backend, cmd = _mixed_cuda_launch(tmp_path, host_guard = True, cache_ram = 0, **load_kwargs)
    assert _load_mode(cmd) == "none", cmd
    assert backend.last_load_warning is None, backend.last_load_warning


def test_an_explicit_device_list_naming_an_igpu_turns_lazy_auto_off(monkeypatch):
    """A real --device list is used as given, iGPU included, so ANY integrated device turns auto off."""
    _mixed_cuda_soc_host(monkeypatch)
    off = LlamaCppBackend()._lazy_auto_resolves_off
    kw = dict(
        gpu_indices = [0, 1],
        detected_gpus = [(0, 8_000), (1, 1_000)],
        shared_gpu_ids = set(),
        is_vulkan_backend = False,
    )
    assert off(**kw) is False
    for extra_args, env, want in (
        (["--device", "CUDA0,CUDA1"], {}, True),
        ([], {"LLAMA_ARG_DEVICE": "CUDA0,CUDA1"}, True),
        (["-dev", "CUDA1"], {}, True),
        (["--device", "CUDA0"], {}, False),
        (["--device", "CUDA0"], {"CUDA_VISIBLE_DEVICES": "1"}, True),
        (["--device", "none"], {}, False),
    ):
        assert off(**kw, extra_args = extra_args, env = env) is want, (extra_args, env)
    vk = dict(kw, is_vulkan_backend = True, shared_gpu_ids = {1})
    assert off(**vk) is True
    assert off(**dict(vk, gpu_indices = None)) is False
    assert off(**vk, device_list = False) is False
    dev = ["--device", "Vulkan0,Vulkan1"]
    assert off(**vk, device_list = False, extra_args = dev, env = {}) is True


def test_an_explicit_pick_reaches_every_lazy_decision(tmp_path, _moe_cache_host, monkeypatch):
    """gpu_ids becomes the child's selection, so every lazy decision of the fit must see it."""
    _mixed_cuda_soc_host(monkeypatch)
    seen = []
    real = LlamaCppBackend._lazy_auto_resolves_off

    def spy(self, **kw):
        seen.append(kw.get("gpu_indices"))
        return real(self, **kw)

    monkeypatch.setattr(LlamaCppBackend, "_lazy_auto_resolves_off", spy)
    _mixed_cuda_launch(tmp_path, gpu_ids = [0, 1])
    assert seen, "no lazy decision ran"
    assert all(sel is not None and set(sel) <= {0, 1} for sel in seen), seen


def test_split_mode_none_checks_only_the_main_device(monkeypatch):
    """-sm none keeps only devices[main_gpu] of the model list (src/llama.cpp llama_prepare_model_devices)."""
    _mixed_cuda_soc_host(monkeypatch)
    off = LlamaCppBackend()._lazy_auto_resolves_off
    vk = dict(
        gpu_indices = None,
        detected_gpus = [(0, 8_000), (1, 1_000)],
        shared_gpu_ids = {1},
        is_vulkan_backend = True,
        env = {},
    )
    dev = ["--device", "Vulkan0,Vulkan1"]
    assert off(**vk, extra_args = dev) is True
    assert off(**vk, extra_args = [*dev, "-sm", "none"]) is False
    assert off(**vk, extra_args = [*dev, "-sm", "none", "-mg", "1"]) is True
    assert off(**vk, extra_args = [*dev, "--split-mode", "none", "-mg", "-1"]) is False
    pick = dict(vk, extra_args = ["-sm", "none"])
    assert off(**dict(pick, gpu_indices = [0, 1])) is False
    assert off(**dict(pick, gpu_indices = [1, 0])) is True
    cuda = dict(
        vk, is_vulkan_backend = False, shared_gpu_ids = set(), env = {"LLAMA_ARG_SPLIT_MODE": "none"}
    )
    assert off(**cuda, extra_args = ["--device", "CUDA1,CUDA0"]) is True
    assert off(**cuda, extra_args = ["--device", "CUDA0,CUDA1"]) is False


def test_the_apu_guard_reads_the_childs_device_list(tmp_path, monkeypatch):
    """APU 0 beside a discrete card 1, the user naming the APU with --device ROCm0."""
    monkeypatch.setattr(
        LlamaCppBackend, "_resolve_visible_physical_ids", staticmethod(lambda: [0, 1])
    )
    backend, gguf = _apu_qwen38(
        tmp_path,
        monkeypatch,
        gguf_gb = 64.6,
        avail_gib = 46,
        memory = [(0, 60_000, 60_000), (1, 8_000, 8_000)],
    )

    cmd = _launch(backend, gguf, extra_args = ["--load-mode", "none", "--device", "ROCm0"])["cmd"]

    assert "unified-memory APU" in (backend.last_load_warning or ""), backend.last_load_warning
    assert not _unmapped_tokens(cmd), cmd


def test_the_arch_crash_retry_prices_ram_against_its_own_mask():
    """The retry's RAM checks run after its mask / device / split rewrites and see the retry argv and env."""
    import inspect

    src = inspect.getsource(LlamaCppBackend.load_model)
    retry = src[src.index("_retry_wants_unified = self._amd_apu_wants_unified_memory(") :]
    retry = retry[: retry.index('label = "-archfallback"')]
    host = retry.index("_retry_host_msg = self._launch_host_shortfall_message(")
    apu = retry.index("_retry_apu_msg = self._apu_ram_shortfall_message(")
    for rewrite in (
        "self._emit_child_gpu_visibility(",
        "_widen_pin_ids_for_companion_devices(",
        "self._clear_split_placement_env(env)",
        "self._without_tensor_split(cmd)",
    ):
        assert retry.index(rewrite) < min(host, apu), rewrite
    lazy = retry[retry.rindex("self._lazy_auto_resolves_off(", 0, apu) : apu]
    assert "extra_args = cmd" in lazy and "env = env" in lazy, lazy
    kill = retry.index("self._kill_process()")
    assert retry.index("_retry_host_avail_mib = self._available_system_memory_mib()") < kill
    assert "avail_mib = _retry_host_avail_mib" in retry[host:]


def test_tensor_mode_checks_every_visible_device(monkeypatch):
    """--split-mode tensor builds one Meta device from every visible GPU, mmap only if all members support it (ggml-backend-meta.cpp)."""
    _mixed_cuda_soc_host(monkeypatch)
    off = LlamaCppBackend()._lazy_auto_resolves_off
    cuda = dict(
        gpu_indices = None,
        detected_gpus = [(0, 8_000), (1, 1_000)],
        shared_gpu_ids = set(),
        is_vulkan_backend = False,
    )
    assert off(**cuda) is False
    assert off(**cuda, tensor_parallel = True) is True
    assert off(**cuda, extra_args = ["-sm", "tensor"], env = {}) is True
    assert off(**cuda, extra_args = [], env = {"LLAMA_ARG_SPLIT_MODE": "tensor"}) is True
    assert off(**cuda, extra_args = ["-sm", "tensor"], env = {}, tensor_parallel = False) is False
    assert off(**dict(cuda, gpu_indices = [0]), tensor_parallel = True) is False
    vk = dict(cuda, is_vulkan_backend = True, shared_gpu_ids = {1})
    assert off(**vk, device_list = False) is False
    assert off(**vk, device_list = False, extra_args = ["--split-mode", "tensor"], env = {}) is True


def test_a_mixed_tensor_launch_prices_the_lazy_table(tmp_path, _moe_cache_host, monkeypatch):
    """Manual tensor parallelism over a discrete card and an integrated SoC, asking for --load-mode none."""
    _mixed_cuda_soc_host(monkeypatch)
    monkeypatch.setattr(
        LlamaCppBackend, "_effective_gpu_count", staticmethod(lambda gpu_indices = None: 2)
    )
    kwargs = dict(
        ram_gib = 6,
        memory = [(0, 8_000, 16_000), (1, 8_000, 8_000)],
        host_guard = True,
        gpu_memory_mode = "manual",
        gpu_layers = 20,
        load_mode = "none",
    )
    backend, layer = _mixed_cuda_launch(tmp_path, **kwargs)
    assert _load_mode(layer) == "none", layer
    assert backend.last_load_warning is None, backend.last_load_warning
    backend, cmd = _mixed_cuda_launch(tmp_path, tensor_parallel = True, **kwargs)
    assert cmd[cmd.index("--split-mode") + 1] == "tensor", cmd
    assert _load_mode(cmd) is None, cmd
    assert backend.last_load_warning, cmd


_VK_ROWS_STRIX_HALO = [
    {"index": 0, "name": "AMD Radeon RX 7900 XTX (RADV NAVI31)"},
    {"index": 1, "name": "AMD Radeon 8060S Graphics (RADV GFX1151)"},
]


@pytest.mark.parametrize(
    "model_gib, host_gib, gpu_ids, device, fit",
    [
        (34, 110, None, "Vulkan1", "off"),
        (14, 110, None, "Vulkan0", "off"),
        (34, 12, None, "Vulkan0", "on"),
        (34, 110, [0], "Vulkan0", "on"),
        (34, 110, [0, 1], "Vulkan0,Vulkan1", "off"),
    ],
)
def test_vulkan_auto_can_use_a_large_integrated_gpu(
    tmp_path, monkeypatch, model_gib, host_gib, gpu_ids, device, fit
):
    backend, gguf = _backend(
        tmp_path, vulkan = True, memory = [(0, 23 * 1024, 24 * 1024), (1, 99 * 1024, 0)]
    )
    backend._gguf_read_bytes = lambda _path, **_kw: model_gib * 1024**3
    backend._run_vulkan_probe = lambda _binary = None: _VK_ROWS_STRIX_HALO
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: host_gib * 1024)
    )
    cmd = _launch(backend, gguf, n_ctx = 32768, gpu_ids = gpu_ids, speculative_type = "off")["cmd"]
    assert _modes(cmd, "--device") == [device]
    assert _modes(cmd, "--fit") == [fit]
    if fit == "off":
        assert _modes(cmd, "-ngl") == ["-1"]


@pytest.mark.parametrize(
    "second_discrete, host_weights_gib, extra_args, igpu_name",
    [
        (True, 0, [], "AMD Radeon(TM) 8060S Graphics"),
        (False, 16, [], "AMD Radeon(TM) 8060S Graphics"),
        (False, 0, ["--n-cpu-moe", "12"], "AMD Radeon(TM) 8060S Graphics"),
        (False, 0, ["--device", "Vulkan0"], "AMD Radeon(TM) 8060S Graphics"),
        (False, 0, ["--device-draft", "Vulkan0"], "AMD Radeon(TM) 8060S Graphics"),
        (False, 0, ["--mmproj-device", "Vulkan0"], "AMD Radeon(TM) 8060S Graphics"),
        (False, 0, ["-ot", "ffn_.*=Vulkan0"], "AMD Radeon(TM) 8060S Graphics"),
        (False, 0, ["--override-tensor=blk\\.1\\..*=Vulkan0"], "AMD Radeon(TM) 8060S Graphics"),
        (False, 0, [], "AMD Radeon(TM) Graphics"),
        (False, 0, [], "Intel(R) UHD Graphics 770"),
    ],
)
def test_vulkan_auto_keeps_the_discrete_pool(
    tmp_path, second_discrete, host_weights_gib, extra_args, igpu_name
):
    discrete = [(0, 23 * 1024, 24 * 1024)]
    if second_discrete:
        discrete.append((2, 23 * 1024, 24 * 1024))
    rows = [*discrete, (1, 99 * 1024, 0)]
    backend, gguf = _backend(tmp_path, vulkan = True, memory = rows)
    backend._gguf_read_bytes = lambda _path, **_kw: 34 * 1024**3
    backend._run_vulkan_probe = lambda _binary = None: [{"index": 1, "name": igpu_name}]
    backend._igpu_backed_usable_mib = lambda free: free
    backend._gguf_tensor_scan = lambda _: (
        "llama",
        {"token_embd.weight": host_weights_gib * 1024**3, "output.weight": 1},
        0,
    )
    assert backend._vulkan_auto_gpu_memory(rows, str(gguf), extra_args) == discrete


def test_vulkan_auto_keeps_the_discrete_pool_for_an_env_tensor_pin(tmp_path, monkeypatch):
    rows = [(0, 23 * 1024, 24 * 1024), (1, 99 * 1024, 0)]
    backend, gguf = _backend(tmp_path, vulkan = True, memory = rows)
    backend._gguf_read_bytes = lambda _path, **_kw: 34 * 1024**3
    backend._run_vulkan_probe = lambda _binary = None: _VK_ROWS_STRIX_HALO
    backend._igpu_backed_usable_mib = lambda free: free
    backend._gguf_tensor_scan = lambda _: None
    assert backend._vulkan_auto_gpu_memory(rows, str(gguf), [])[0][0] == 1
    monkeypatch.setenv("LLAMA_ARG_OVERRIDE_TENSOR", "ffn_.*=Vulkan0")
    assert backend._vulkan_auto_gpu_memory(rows, str(gguf), []) == rows[:1]


def test_vulkan_auto_pool_does_not_flip_with_free_dgpu_memory(tmp_path):
    for free_gib in (10, 23):
        rows = [(0, free_gib * 1024, 24 * 1024), (1, 99 * 1024, 0)]
        backend, gguf = _backend(tmp_path, vulkan = True, memory = rows)
        backend._gguf_read_bytes = lambda _path, **_kw: 14 * 1024**3
        backend._run_vulkan_probe = lambda _binary = None: _VK_ROWS_STRIX_HALO
        backend._igpu_backed_usable_mib = lambda free: free
        assert backend._vulkan_auto_gpu_memory(rows, str(gguf), []) == rows[:1]


def test_a_device_list_still_sees_an_auto_filtered_vulkan_igpu(monkeypatch):
    import inspect

    off = LlamaCppBackend()._lazy_auto_resolves_off
    kw = dict(
        gpu_indices = None,
        detected_gpus = [(0, 8_000)],
        shared_gpu_ids = set(),
        is_vulkan_backend = True,
        extra_args = ["--device", "Vulkan0,Vulkan1"],
        env = {},
    )
    assert off(**kw) is False
    assert off(**kw, integrated_gpu_ids = {1}) is True
    assert off(**dict(kw, extra_args = ["--device", "Vulkan0"]), integrated_gpu_ids = {1}) is False
    src = inspect.getsource(LlamaCppBackend.load_model)
    assert src.index("_vulkan_igpu_ids = (") < src.index("_gpu_mem = self._vulkan_auto_gpu_memory(")
    assert src.count("integrated_gpu_ids = _vulkan_igpu_ids") == 10


def test_the_oversized_readings_share_their_preflights_ram_snapshot():
    """Under the opt-out the oversized reading re-prices the shortfall with its neighbouring preflight's RAM figure."""
    import inspect

    src = inspect.getsource(LlamaCppBackend.load_model)
    for name, snapshot in (
        ("def _launch_is_oversized()", "avail_mib = _preflight_avail_mib"),
        ("def _retry_is_oversized()", "avail_mib = _retry_host_avail_mib"),
    ):
        body = src[src.index(name) :]
        body = body[: body.index("self._page_an_oversized_unmapped_load(")]
        assert snapshot in body, (name, body)


@pytest.mark.parametrize("lazy_args, warned", [(["-lzm", "on"], False), ([], True)])
def test_the_apu_guard_prices_only_resident_weights(tmp_path, monkeypatch, lazy_args, warned):
    """A 64.6 GiB model with a 26.82 GiB table on an APU with 46 GiB of RAM. "-lzm on"
    leaves the table on disk, so the unmapped load fits; auto is off on an APU, so the
    whole file loads and the guard still warns and remaps."""
    backend, gguf = _apu_backend(
        tmp_path, gguf_gb = 64.6, avail_mib = 46 * 1024, monkeypatch = monkeypatch
    )
    monkeypatch.setattr(LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0}))
    backend._gguf_tensor_scan = lambda _path: (
        "qwen4exp",
        {"per_layer_token_embd.weight": _QWEN38_PLE},
        0,
    )
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(_CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary = None: caps

    cmd = _launch(backend, gguf, extra_args = ["--load-mode", "none", *lazy_args])["cmd"]

    assert ("unified-memory APU" in (backend.last_load_warning or "")) is warned
    assert bool(_unmapped_tokens(cmd)) is not warned, cmd


@pytest.mark.parametrize("memory", [[(0, 60_000, 60_000)], []], ids = ["probed", "failed_probe"])
def test_a_failed_gpu_probe_keeps_the_apu_guard_pricing_the_table(tmp_path, monkeypatch, memory):
    """An empty inventory on a ROCm APU still launches a HIP child, where auto is off, so the guard charges the table."""
    backend, gguf = _apu_qwen38(tmp_path, monkeypatch, gguf_gb = 73.45, avail_gib = 58, memory = memory)

    cmd = _launch(backend, gguf, extra_args = ["--load-mode", "none"])["cmd"]

    assert "unified-memory APU" in (backend.last_load_warning or "")
    assert not _unmapped_tokens(cmd), cmd


@pytest.mark.parametrize(
    "flag, extra_args, env, expected",
    [
        ("--lazy-mode", ["-lzm", "off"], {}, 0),
        ("--lazy-mode", [], {"LLAMA_ARG_LAZY_MODE": "off"}, 0),
        # The old spelling's env twin is not read by a renamed build.
        ("--lazy-mode", [], {"LLAMA_ARG_TENSOR_READ_LAZY": "off"}, _QWEN38_PLE),
        ("--tensor-read-lazy", ["--tensor-read-lazy", "off"], {}, 0),
        ("--tensor-read-lazy", [], {"LLAMA_ARG_TENSOR_READ_LAZY": "off"}, 0),
        # Nor the new one's by a build from before the rename.
        ("--tensor-read-lazy", [], {"LLAMA_ARG_LAZY_MODE": "off"}, _QWEN38_PLE),
    ],
    ids = [
        "new_flag",
        "new_env",
        "new_ignores_old_env",
        "old_flag",
        "old_env",
        "old_ignores_new_env",
    ],
)
def test_only_the_probed_lazy_spelling_is_honoured(flag, extra_args, env, expected):
    backend = LlamaCppBackend()
    backend._gguf_tensor_scan = lambda _path: (
        "qwen4exp",
        {"per_layer_token_embd.weight": _QWEN38_PLE},
        0,
    )
    caps = {"supports_lazy_mode": True, "lazy_mode_flag": flag}
    got = backend._lazy_read_host_bytes("/m.gguf", caps = caps, extra_args = extra_args, env = env)
    assert got == expected


def _write_writer_gguf(
    path,
    tensors,
    *,
    split_max_tensors = 0,
):
    """``tensors``: (name, numpy array, raw ggml type or None) each, written by
    gguf-py's own writer, split llama.cpp-style when ``split_max_tensors`` is set."""
    import gguf

    writer = gguf.GGUFWriter(path, "qwen4exp", split_max_tensors = split_max_tensors)
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_array("tokenizer.ggml.tokens", ["a", "b", "<c>"])
    for name, array, raw_dtype in tensors:
        writer.add_tensor(name, array, raw_dtype = raw_dtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_the_header_scan_reads_writer_output(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    gguf = pytest.importorskip("gguf")
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

    q8 = GGMLQuantizationType.Q8_0
    q8_block, q8_bytes = GGML_QUANT_SIZES[q8]
    # Q8_0 rows of 64 elements: two blocks each, stored as raw bytes.
    q8_rows = np.zeros((4, 2 * q8_bytes), dtype = np.uint8)
    tensors = [
        ("per_layer_token_embd.weight", np.zeros((8, 16), dtype = np.float32), None),
        ("blk.0.ffn_up_exps.weight", np.zeros((2, 4, 32), dtype = np.float16), None),
        ("blk.0.attn_q.weight", np.zeros((4, 32), dtype = np.float32), None),
        ("blk.1.ffn_down_exps.weight", q8_rows, q8),
    ]
    _write_writer_gguf(tmp_path / "m.gguf", tensors, split_max_tensors = 2)
    shards = sorted(p.name for p in tmp_path.glob("*.gguf"))
    assert shards == ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"], shards
    first = str(tmp_path / shards[0])
    expected_experts = 2 * 4 * 32 * 2 + 4 * 64 // q8_block * q8_bytes

    arch, named, experts = LlamaCppBackend()._gguf_tensor_scan(first)
    assert arch == "qwen4exp"
    assert named == {"per_layer_token_embd.weight": 8 * 16 * 4}
    assert experts == expected_experts

    # Unknown quant type: sized from the next offset / end of file, within one alignment.
    monkeypatch.delitem(GGML_QUANT_SIZES, q8)
    monkeypatch.delitem(GGML_QUANT_SIZES, GGMLQuantizationType.F16)
    _arch, named, experts = LlamaCppBackend()._gguf_tensor_scan(first)
    assert named == {"per_layer_token_embd.weight": 8 * 16 * 4}
    assert expected_experts <= experts < expected_experts + 2 * gguf.GGUF_DEFAULT_ALIGNMENT

    # A missing shard reads as unknown, which discounts nothing.
    (tmp_path / shards[1]).unlink()
    assert LlamaCppBackend()._gguf_tensor_scan(first) is None


def test_the_header_scan_refuses_what_it_cannot_parse(tmp_path):
    path = _write_tensor_gguf(
        tmp_path / "v1.gguf", "qwen4exp", [("per_layer_token_embd.weight", (8, 4), 0)]
    )
    data = bytearray(path.read_bytes())
    # GGUF v1 used 32-bit counts: nothing is read from it.
    data[4:8] = struct.pack("<I", 1)
    path.write_bytes(bytes(data))
    assert LlamaCppBackend._gguf_scan_tensor_bytes(str(path)) == (None, {}, 0)

    # An unknown KV value type has no size to skip, so the scan gives up.
    header = struct.pack("<IIQQ", 0x46554747, 3, 0, 1)
    header += struct.pack("<Q", 3) + b"odd" + struct.pack("<I", 99) + b"\0" * 8
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(header)
    with pytest.raises(ValueError):
        LlamaCppBackend._gguf_scan_tensor_bytes(str(bad))
    assert LlamaCppBackend()._gguf_tensor_scan(str(bad)) is None


# Discrete before integrated (#7624): a unified-memory APU's "free" is system RAM.
_APU = (0, 60_000, 0)
_DGPU = (1, 16_000, 16_384)


def _mixed_host_launch(
    tmp_path,
    monkeypatch,
    memory,
    *,
    gguf_gb,
    path,
    rocm = (),
    cuda = (),
    setup = None,
    native = 131_072,
    **kw,
):
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set(rocm))
    )
    # The carve-out query reads torch's devices; a GPU-less host answers None (unknown) and so does this one.
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_selected_pool_mib", staticmethod(lambda gpu_indices = None: None)
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_INTEGRATED_CUDA_IDS",
        {LlamaCppBackend._integrated_cuda_mask_key(): set(cuda)},
    )
    backend, gguf = _backend(tmp_path, vulkan = False, memory = memory)
    backend._get_gguf_size_bytes = lambda _path: int(gguf_gb * 1024**3)
    if path != "filesize":
        backend._can_estimate_kv = lambda: True
        backend._estimate_kv_cache_bytes = lambda ctx, *a, **k: int(ctx) * 64 * 1024
        backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
        backend._estimate_compute_buffer_bytes = lambda **k: 1

        def read_metadata(_path):
            backend._context_length = native

        backend._read_gguf_metadata = read_metadata
        kw["n_ctx"] = 0 if path == "auto_ctx" else 8192
    if setup is not None:
        setup(backend)
    return _launch(backend, gguf, **kw)["env"].get("CUDA_VISIBLE_DEVICES")


@pytest.mark.parametrize("path", ["filesize", "auto_ctx", "explicit_ctx"])
@pytest.mark.parametrize(
    "memory, rocm, cuda, expected",
    [
        ([_APU, _DGPU], {0}, (), "1"),
        ([(0, 60_000, 65_536), _DGPU], {0}, (), "1"),
        ([(0, 16_000, 16_384), (1, 60_000, 0)], {1}, (), "0"),
        ([_APU, _DGPU], (), {0}, "1"),
    ],
    ids = ["rocm_apu_total0", "rocm_apu_total", "apu_second", "cuda_integrated"],
)
def test_auto_placement_prefers_a_discrete_gpu_that_holds_the_model(
    tmp_path, monkeypatch, memory, rocm, cuda, expected, path
):
    # Auto context: at a native context the dGPU holds in full (it would cap 131K, which the
    # APU holds, and then the base walk wins: see the Auto-context tests below).
    got = _mixed_host_launch(
        tmp_path,
        monkeypatch,
        memory,
        gguf_gb = 8,
        path = path,
        rocm = rocm,
        cuda = cuda,
        native = 32_768,
    )
    assert got == expected


@pytest.mark.parametrize("path", ["filesize", "auto_ctx", "explicit_ctx"])
@pytest.mark.parametrize(
    "memory, rocm, gguf_gb, gpu_ids, expected",
    [
        # Homogeneous hosts: most usable VRAM wins, as before.
        ([(0, 10_000, 16_384), (1, 16_000, 16_384)], (), 8, None, "1"),
        ([_APU, (1, 30_000, 0)], {0, 1}, 8, None, "0"),
        ([_APU, _DGPU], {0}, 20, None, "0"),
        # User pick / mask leaving only the APU.
        ([_APU, _DGPU], {0}, 8, [0], "0"),
        ([_APU, _DGPU], {0}, 8, [0, 1], "0"),
        ([_APU], {0}, 8, None, "0"),
    ],
    ids = ["discrete_only", "integrated_only", "only_apu_fits", "pick_apu", "pick_both", "mask_apu"],
)
def test_discrete_first_leaves_other_placements_alone(
    tmp_path, monkeypatch, memory, rocm, gguf_gb, gpu_ids, expected, path
):
    kw = {"gpu_ids": gpu_ids} if gpu_ids is not None else {}
    got = _mixed_host_launch(
        tmp_path, monkeypatch, memory, gguf_gb = gguf_gb, path = path, rocm = rocm, **kw
    )
    assert got == expected


def test_select_gpus_discrete_tier_keeps_a_spread_request_spread():
    gib = 1024**3
    gpus = [(0, 60_000), (1, 16_000)]
    total = {0: 0, 1: 16_384}
    # min_gpus=2 but one discrete GPU: both count.
    assert LlamaCppBackend._select_gpus(
        8 * gib, gpus, total_by_idx = total, min_gpus = 2, integrated = frozenset({0})
    ) == ([0, 1], False)
    assert LlamaCppBackend._select_gpus(
        8 * gib, gpus, total_by_idx = total, integrated = frozenset({0})
    ) == ([1], False)
    assert LlamaCppBackend._select_gpus(8 * gib, gpus, total_by_idx = total) == ([0], False)


def _mixed_drafter_launch(
    tmp_path,
    monkeypatch,
    *,
    speculative_type,
    slots = 1,
    apu_free = 60_000,
):
    """14 GiB target and a sidecar drafter; the dGPU holds the target alone at native context."""
    gb, mib = 1024**3, 1024 * 1024
    monkeypatch.setattr(LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0}))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_INTEGRATED_CUDA_IDS",
        {LlamaCppBackend._integrated_cuda_mask_key(): set()},
    )
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, apu_free, 0), (1, 24_576, 24_576)])
    sidecar = tmp_path / "dspark-model-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    backend._get_gguf_size_bytes = lambda path: (
        int(0.5 * gb) if str(path) == str(sidecar) else 14 * gb
    )
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda ctx, *a, **k: int(ctx) * mib // 4
    backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
    backend._estimate_compute_buffer_bytes = lambda **k: 1
    backend._mtp_draft_kv_bytes = lambda *a, **k: 0
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, *a, **k: int(n_ctx) * mib // 4

    def read_metadata(_path):
        backend._context_length = 32_768

    backend._read_gguf_metadata = read_metadata
    backend.probe_server_capabilities = lambda _binary = None: {
        "supports_dspark": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    kw = {"dspark_draft_path": str(sidecar)} if speculative_type == "auto" else {}
    if slots > 1:
        caps = backend.probe_server_capabilities()
        backend.probe_server_capabilities = lambda *a, **k: dict(caps, supports_kv_unified = True)
        backend._estimate_mtp_overhead_bytes = lambda ctx, *a, n_parallel = slots, **k: int(
            0.6 * gb * n_parallel
        )
        kw.update(n_parallel = slots, n_parallel_from_default = True)
    result = _launch(backend, gguf, n_ctx = 0, speculative_type = speculative_type, **kw)
    cmd = result["cmd"]
    return result["env"].get("CUDA_VISIBLE_DEVICES"), int(cmd[cmd.index("-c") + 1]), cmd


@pytest.mark.parametrize("slots", [1, 4])
def test_the_drafter_probe_does_not_give_up_what_the_base_walk_keeps(tmp_path, monkeypatch, slots):
    # The APU holds target and drafter at full context and every default slot, so the discrete tier
    # does not win; the launch matches the pick before issue 14372.
    _dev, ctx_off, _cmd = _mixed_drafter_launch(tmp_path, monkeypatch, speculative_type = "off")
    dev, ctx, cmd = _mixed_drafter_launch(
        tmp_path, monkeypatch, speculative_type = "auto", slots = slots
    )
    assert dev == "0"
    assert ctx == ctx_off == 32_768
    assert "--model-draft" in cmd
    assert int(cmd[cmd.index("--parallel") + 1]) == slots


def test_the_drafter_probe_keeps_the_placement_with_more_slots(tmp_path, monkeypatch):
    # Slot count decides: neither card holds the drafter at four slots; the APU keeps three and the
    # dGPU one, matching the pick before issue 14372.
    dev, ctx, cmd = _mixed_drafter_launch(
        tmp_path, monkeypatch, speculative_type = "auto", slots = 4, apu_free = 26_000
    )
    assert dev == "0"
    assert ctx == 32_768
    assert "--model-draft" in cmd
    assert int(cmd[cmd.index("--parallel") + 1]) == 3
    # Where both keep the same single slot, the tier still wins.
    dev, _ctx, cmd = _mixed_drafter_launch(
        tmp_path, monkeypatch, speculative_type = "auto", slots = 4, apu_free = 25_000
    )
    assert dev == "1"
    assert int(cmd[cmd.index("--parallel") + 1]) == 1


def test_cuda_integrated_ids_join_pci_rows_only_under_pci_bus_order(tmp_path, monkeypatch):
    # Under FASTEST_FIRST, PCI rows and CUDA ordinals differ, so the tier stands down.
    monkeypatch.setattr(LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", True)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising = False)
    memory = [_APU, _DGPU]
    assert (
        _mixed_host_launch(tmp_path, monkeypatch, memory, gguf_gb = 8, path = "filesize", cuda = {0})
        == "0"
    )
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert (
        _mixed_host_launch(tmp_path, monkeypatch, memory, gguf_gb = 8, path = "filesize", cuda = {0})
        == "1"
    )


def test_split_aware_discrete_tier_falls_back_to_the_base_pick():
    # Two dGPUs pool at the single-device rate, not as a split; the APU alone holds the model.
    mib = 1024 * 1024
    gpus = [(0, 12_000), (1, 12_000), (2, 21_000)]
    kw = dict(usable_fraction = 1.0, split_extra_bytes = 2_000 * mib)
    base = LlamaCppBackend._select_gpus_split_aware(20_480 * mib, gpus, **kw)
    assert base == ([2], False)
    assert (
        LlamaCppBackend._select_gpus_split_aware(
            20_480 * mib, gpus, integrated = frozenset({2}), **kw
        )
        == base
    )
    # A discrete split that holds it at the split rate still wins.
    assert LlamaCppBackend._select_gpus_split_aware(
        16_000 * mib, gpus, integrated = frozenset({2}), **kw
    ) == ([0, 1], False)


def test_discrete_tier_subset_is_not_charged_host_checkpoints(tmp_path, monkeypatch):
    # Checkpoints live in host RAM: only a unified-memory GPU's "VRAM" pays for them.
    seen = []
    real_fit = LlamaCppBackend._fit_context_to_vram

    def spy(
        self,
        requested,
        available_mib,
        *a,
        ctx_checkpoints = 0,
        **k,
    ):
        seen.append((available_mib, ctx_checkpoints))
        return real_fit(self, requested, available_mib, *a, ctx_checkpoints = ctx_checkpoints, **k)

    def setup(backend):
        backend._rollback_state_bytes = lambda *a, **k: 0
        backend._amd_apu_wants_unified_memory = lambda ids = None, *a, **k: 0 in (ids or [0])
        backend.probe_server_capabilities = lambda _binary = None: {
            "ctx_checkpoints_flag": "--ctx-checkpoints"
        }

    monkeypatch.setattr(LlamaCppBackend, "_fit_context_to_vram", spy)
    got = _mixed_host_launch(
        tmp_path,
        monkeypatch,
        [_APU, _DGPU],
        gguf_gb = 8,
        path = "auto_ctx",
        rocm = {0},
        setup = setup,
        ctx_checkpoints = 32,
        native = 32_768,
    )
    assert got == "1"
    # The APU candidate makes the pool pay; the dGPU-only subset does not.
    dgpu = [ckpts for budget, ckpts in seen if budget < 16_384]
    assert dgpu and all(ckpts == 0 for ckpts in dgpu)


def _host_projector_launch(tmp_path, monkeypatch, memory, rocm, gguf_gb):
    """Explicit 8K vision load whose 3 GiB projector the user keeps on the CPU."""
    gb = 1024**3

    def setup(backend):
        mmproj = tmp_path / "mmproj.gguf"
        mmproj.write_bytes(b"GGUF")
        backend._mmproj_vram_bytes = lambda _path: 3 * gb
        backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)

    return _mixed_host_launch(
        tmp_path,
        monkeypatch,
        memory,
        gguf_gb = gguf_gb,
        path = "explicit_ctx",
        rocm = rocm,
        setup = setup,
        is_vision = True,
        extra_args = ["--no-mmproj-offload"],
    )


def test_explicit_ctx_discrete_tier_is_not_charged_a_host_projector(tmp_path, monkeypatch):
    # The projector sits in host RAM: the APU pool pays for it, the dGPU does not.
    assert _host_projector_launch(tmp_path, monkeypatch, [_APU, _DGPU], {0}, 13) == "1"


def test_explicit_ctx_host_projector_control_without_integrated_gpu(tmp_path, monkeypatch):
    # No unified-memory GPU: the larger dGPU wins exactly as before the discrete tier.
    memory = [(0, 60_000, 65_536), _DGPU]
    assert _host_projector_launch(tmp_path, monkeypatch, memory, (), 13) == "0"


def test_slot_search_discrete_tier_is_not_charged_host_checkpoints():
    # Two slots fit the dGPU; 16 checkpoints only fit the APU's host-RAM pool.
    mib = 1024 * 1024
    backend = LlamaCppBackend()
    backend._estimate_compute_buffer_bytes = lambda **k: 1
    backend._estimate_kv_cache_bytes = lambda ctx, *a, n_parallel = 1, ctx_checkpoints = 0, **k: (
        n_parallel * 1_000 * mib + ctx_checkpoints * 500 * mib
    )
    gpus = [(0, 60_000), (1, 16_000)]
    total = {0: 0, 1: 16_384}
    kw = dict(include_requested = True, ctx_checkpoints = 16)
    args = (2, 8192, gpus, total, 10_000 * mib, None, 1.0, 0, 1)
    assert backend._slots_that_fit_on_gpu(*args, integrated = frozenset({0}), **kw) == (
        [1],
        False,
        2,
    )
    # Control: no integrated GPU prices every candidate with the checkpoints, as before.
    assert backend._slots_that_fit_on_gpu(*args, **kw) == ([0], False, 2)


@pytest.mark.parametrize("path", ["filesize", "explicit_ctx"])
def test_host_projector_is_not_charged_to_the_discrete_tier(tmp_path, monkeypatch, path):
    # Both the file-size and explicit paths drop the host-RAM projector for the dGPU.
    gb = 1024**3
    # The file-size path carries a larger flat overhead, so a smaller model.
    gguf_gb = 9.5 if path == "filesize" else 13

    def setup(backend):
        mmproj = tmp_path / "mmproj.gguf"
        mmproj.write_bytes(b"GGUF")
        backend._mmproj_vram_bytes = lambda _path: 3 * gb
        backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)

    def launch(memory, rocm):
        return _mixed_host_launch(
            tmp_path,
            monkeypatch,
            memory,
            gguf_gb = gguf_gb,
            path = path,
            rocm = rocm,
            setup = setup,
            is_vision = True,
            extra_args = ["--no-mmproj-offload"],
        )

    assert launch([_APU, _DGPU], {0}) == "1"
    # Control: no integrated GPU, the larger card wins as before.
    assert launch([(0, 60_000, 65_536), _DGPU], ()) == "0"


def test_slot_refit_on_narrowed_dgpus_drops_host_only_terms():
    # The re-fit runs on the dGPU the reduction chose: no checkpoints, no host projector.
    mib = 1024 * 1024
    backend = LlamaCppBackend()
    backend._estimate_compute_buffer_bytes = lambda **k: 1
    backend._estimate_kv_cache_bytes = lambda ctx, *a, n_parallel = 1, ctx_checkpoints = 0, **k: (
        n_parallel * 1_000 * mib + ctx_checkpoints * 500 * mib
    )
    dgpu = [(1, 16_000)]
    total = {0: 0, 1: 16_384}
    kw = dict(include_requested = True, exact = True)
    args = (2, 8192, dgpu, total, 10_000 * mib, None, 1.0, 0, 1)
    integ = frozenset({0})
    assert backend._slots_that_fit_on_gpu(*args, ctx_checkpoints = 16, integrated = integ, **kw) == (
        [1],
        False,
        2,
    )
    assert backend._slots_that_fit_on_gpu(
        2,
        8192,
        dgpu,
        total,
        14_500 * mib,
        None,
        1.0,
        0,
        1,
        integrated = integ,
        discrete_host_only_bytes = 2_000 * mib,
        **kw,
    ) == ([1], False, 2)
    # Controls: no integrated GPU prices every term, as before.
    assert backend._slots_that_fit_on_gpu(*args, ctx_checkpoints = 16, **kw) == (None, True, 2)
    assert backend._slots_that_fit_on_gpu(
        2,
        8192,
        dgpu,
        total,
        14_500 * mib,
        None,
        1.0,
        0,
        1,
        discrete_host_only_bytes = 2_000 * mib,
        **kw,
    ) == (None, True, 2)


def test_drafter_slot_search_keeps_the_discrete_placement_checkpoint_free(tmp_path, monkeypatch):
    # The recorded dGPU placement is re-priced at fewer slots without host checkpoints.
    gb, mib = 1024**3, 1024 * 1024
    monkeypatch.setattr(LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0}))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_INTEGRATED_CUDA_IDS",
        {LlamaCppBackend._integrated_cuda_mask_key(): set()},
    )
    # The APU is too small to hold the drafter's reserve beside the target.
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 2_000, 0), (1, 24_576, 24_576)])
    backend._get_gguf_size_bytes = lambda _path: 14 * gb
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda ctx, *a, n_parallel = 1, ctx_checkpoints = 0, **k: (
        int(ctx) * mib // 16 * n_parallel + ctx_checkpoints * 64 * mib
    )
    backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
    backend._estimate_compute_buffer_bytes = lambda **k: 1
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, *a, _np = None, n_parallel = None, **k: int(
        3 * gb * int(_np or n_parallel or 1)
    )
    backend._rollback_state_bytes = lambda *a, **k: 0
    backend._amd_apu_wants_unified_memory = lambda ids = None, *a, **k: 0 in (ids or [0])

    def read_metadata(_path):
        backend._nextn_predict_layers = 1
        backend._context_length = 32_768

    backend._read_gguf_metadata = read_metadata
    backend.probe_server_capabilities = lambda _binary = None: {
        "mtp_token": "draft-mtp",
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
        "supports_kv_unified": True,
        "ctx_checkpoints_flag": "--ctx-checkpoints",
    }
    seen = []
    real_fit = LlamaCppBackend._fit_context_to_vram

    def spy(
        self,
        *a,
        n_parallel = 1,
        mtp_engaged = False,
        ctx_checkpoints = 0,
        **k,
    ):
        seen.append((n_parallel, mtp_engaged, ctx_checkpoints))
        return real_fit(
            self,
            *a,
            n_parallel = n_parallel,
            mtp_engaged = mtp_engaged,
            ctx_checkpoints = ctx_checkpoints,
            **k,
        )

    monkeypatch.setattr(LlamaCppBackend, "_fit_context_to_vram", spy)
    _launch_default_slots(backend, gguf, ctx_checkpoints = 32)
    reduced = [c for n, m, c in seen if m and n < 4]
    assert reduced, seen
    assert any(c for _n, _m, c in seen), "the APU pool should still pay checkpoints"
    assert reduced[0] == 0, seen


def _shared_host_launch(tmp_path, monkeypatch, memory, rocm, path):
    def setup(backend):
        backend._other_planned_vram_mib = lambda: {1: 0}

    return _mixed_host_launch(
        tmp_path,
        monkeypatch,
        memory,
        gguf_gb = 8,
        path = path,
        rocm = rocm,
        setup = setup,
        native = 32_768,
    )


@pytest.mark.parametrize("path", ["filesize", "auto_ctx", "explicit_ctx"])
@pytest.mark.parametrize(
    "memory, rocm, expected",
    [
        # Only the shared dGPU holds it among discrete cards; base preference applies to all.
        ([_APU, (1, 16_000, 16_384), (2, 4_000, 4_096)], {0}, "0"),
        # An unshared dGPU that fits still wins over the unshared APU.
        ([_APU, (1, 16_000, 16_384), (2, 16_000, 16_384)], {0}, "2"),
        # Control: no integrated GPU, base pick.
        ([(0, 60_000, 65_536), (1, 16_000, 16_384), (2, 4_000, 4_096)], (), "0"),
    ],
    ids = ["shared_dgpu_only", "unshared_dgpu", "no_igpu_control"],
)
def test_discrete_tier_respects_the_shared_card_preference(
    tmp_path, monkeypatch, memory, rocm, expected, path
):
    assert _shared_host_launch(tmp_path, monkeypatch, memory, rocm, path) == expected


def test_select_gpus_discrete_tier_skips_shared_dgpus():
    gib = 1024**3
    gpus = [(0, 60_000), (1, 16_000), (2, 4_000)]
    total = {0: 0, 1: 16_384, 2: 4_096}
    kw = dict(total_by_idx = total, shared = frozenset({1}))
    base = LlamaCppBackend._select_gpus(8 * gib, gpus, **kw)
    assert base == ([0], False)
    assert LlamaCppBackend._select_gpus(8 * gib, gpus, integrated = frozenset({0}), **kw) == base
    assert (
        LlamaCppBackend._select_gpus_split_aware(8 * gib, gpus, integrated = frozenset({0}), **kw)
        == base
    )


def test_projector_preflight_does_not_count_an_apu_as_private_vram(tmp_path, monkeypatch):
    # APU room is not private VRAM; moving the projector to host lets the dGPU hold the model.
    gb = 1024**3

    def setup(backend):
        mmproj = tmp_path / "mmproj.gguf"
        mmproj.write_bytes(b"GGUF")
        backend._mmproj_vram_bytes = lambda _path: 3 * gb
        backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)

    def launch(memory, rocm):
        return _mixed_host_launch(
            tmp_path,
            monkeypatch,
            memory,
            gguf_gb = 13,
            path = "explicit_ctx",
            rocm = rocm,
            setup = setup,
            is_vision = True,
        )

    assert launch([(0, 60_000, 65_536), _DGPU], {0}) == "1"
    # Control: the same big card as a dGPU keeps the projector there, as before.
    assert launch([(0, 60_000, 65_536), _DGPU], ()) == "0"


@pytest.mark.parametrize("shared, expected_gpu, pinned", [(True, "0", False), (False, "1", True)])
def test_projector_preflight_skips_a_shared_dgpu_like_placement(
    tmp_path, monkeypatch, shared, expected_gpu, pinned
):
    # Placement takes the unshared APU, where pinning the projector frees nothing.
    gb = 1024**3
    mmproj = tmp_path / "mmproj.gguf"
    mmproj.write_bytes(b"GGUF")
    monkeypatch.setattr(LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0}))
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, 60_000, 65_536), _DGPU])
    backend._get_gguf_size_bytes = lambda _path: 13 * gb
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda ctx, *a, **k: int(ctx) * 64 * 1024
    backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
    backend._estimate_compute_buffer_bytes = lambda **k: 1

    def read_metadata(_path):
        backend._context_length = 131_072

    backend._read_gguf_metadata = read_metadata
    backend._mmproj_vram_bytes = lambda _path: 3 * gb
    backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)
    if shared:
        backend._other_planned_vram_mib = lambda: {1: 0}
    out = _launch(backend, gguf, n_ctx = 8192, is_vision = True)
    assert out["env"].get("CUDA_VISIBLE_DEVICES") == expected_gpu
    assert ("--no-mmproj-offload" in out["cmd"]) is pinned


def _mixed_auto_backend(
    tmp_path,
    monkeypatch,
    memory,
    gguf_gb,
    rocm = (0,),
):
    """Auto context at a 32K native context; checkpoints cost 512 MiB each on unified memory."""
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set(rocm))
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_INTEGRATED_CUDA_IDS",
        {LlamaCppBackend._integrated_cuda_mask_key(): set()},
    )
    backend, gguf = _backend(tmp_path, vulkan = False, memory = memory)
    backend._get_gguf_size_bytes = lambda _p: int(gguf_gb * 1024**3)
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda ctx, *a, ctx_checkpoints = 0, **k: (
        int(ctx) * 64 * 1024 + int(ctx_checkpoints or 0) * 512 * 1024**2
    )
    backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
    backend._estimate_compute_buffer_bytes = lambda **k: 1
    backend._amd_apu_wants_unified_memory = lambda ids = None, *a, **k: bool(
        set(ids or [i for i, _f, _t in memory]) & set(rocm)
    )
    backend.probe_server_capabilities = lambda *a, **k: {
        "ctx_checkpoints_flag": "--ctx-checkpoints"
    }

    def read_metadata(_path):
        backend._context_length = 32_768

    backend._read_gguf_metadata = read_metadata
    return backend, gguf


def test_a_cap_from_the_discrete_preference_is_not_a_shortfall(tmp_path, monkeypatch):
    # Auto takes the APU at full context since the capped dGPU context falls below the discrete
    # floor; a load beside other models then reports no shortfall.
    backend, gguf = _mixed_auto_backend(tmp_path, monkeypatch, [_APU, _DGPU], 14)
    result = _launch(backend, gguf, n_ctx = 0, refuse_partial_gpu_fit = True)
    assert result["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert _launched_ctx(result) == 32_768


@pytest.mark.parametrize(
    "memory, rocm",
    [
        ([(0, 16_000, 16_384), (1, 15_000, 16_384)], ()),
        ([(0, 15_000, 0), _DGPU], (0,)),
    ],
    ids = ["homogeneous", "apu_caps_too"],
)
def test_a_real_vram_cap_still_refuses_a_partial_fit(tmp_path, monkeypatch, memory, rocm):
    from core.inference.llama_cpp import GpuMemoryShortError

    backend, gguf = _mixed_auto_backend(tmp_path, monkeypatch, memory, 14, rocm = rocm)
    with pytest.raises(GpuMemoryShortError) as exc:
        _launch(backend, gguf, n_ctx = 0, refuse_partial_gpu_fit = True)
    assert exc.value.capped


def test_the_context_ceiling_covers_a_discrete_auto_launch(tmp_path, monkeypatch):
    # Host-RAM checkpoints are not charged to the dGPU Auto picks, so the ceiling omits them.
    memory = [(0, 16_000, 16_384), (1, 1_000, 0)]
    backend, gguf = _mixed_auto_backend(tmp_path, monkeypatch, memory, 11, rocm = (1,))
    result = _launch(backend, gguf, n_ctx = 0, ctx_checkpoints = 6)
    assert result["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert _launched_ctx(result) <= backend.max_context_length
    assert _launched_ctx(result) <= backend.vram_fit_context_length


@pytest.mark.parametrize("apu_free, gguf_gb", [(8_000, 13), (10_000, 13.5), (8_000, 12.5)])
def test_a_capped_dgpu_first_shortfall_matches_a_host_without_an_apu(
    tmp_path, monkeypatch, apu_free, gguf_gb
):
    # The dGPU ranks first either way, so the shortfall answer must not depend on the APU.
    from core.inference.llama_cpp import GpuMemoryShortError

    def outcome(memory, rocm):
        backend, gguf = _mixed_auto_backend(tmp_path, monkeypatch, memory, gguf_gb, rocm = rocm)
        try:
            result = _launch(backend, gguf, n_ctx = 0, refuse_partial_gpu_fit = True)
        except GpuMemoryShortError as exc:
            return ("short", exc.capped)
        return (result["env"]["CUDA_VISIBLE_DEVICES"], _launched_ctx(result))

    mixed = outcome([(0, apu_free, 0), _DGPU], (0,))
    assert mixed == outcome([(0, apu_free, 16_384), _DGPU], ())


@pytest.mark.parametrize("flag", [["--device", "ROCm0"], ["--main-gpu", "0"]])
def test_a_user_device_flag_keeps_host_ram_off_the_dgpu_budget(tmp_path, monkeypatch, flag):
    # The flag only turns off the discrete-first pick: the dGPU the base pick lands on
    # still holds no host-RAM checkpoints, so the context matches the flagless load.
    memory = [(0, 16_000, 16_384), (1, 1_000, 0)]

    def launch(**kw):
        backend, gguf = _mixed_auto_backend(tmp_path, monkeypatch, memory, 11, rocm = (1,))
        result = _launch(backend, gguf, n_ctx = 0, ctx_checkpoints = 6, **kw)
        return result["env"]["CUDA_VISIBLE_DEVICES"], _launched_ctx(result)

    assert launch(extra_args = flag) == launch() == ("0", 32_768)


def test_the_context_ceiling_holds_a_dgpu_tier_to_each_cards_reserve(tmp_path, monkeypatch):
    # An iGPU ranked between two dGPUs: the dGPU-only tier pools a small second card, which Auto
    # caps to its replicated reserve; the published ceiling must apply the same cap.
    memory = [(0, 12_000, 16_384), (1, 300, 0), (2, 2_000, 2_200)]
    backend, gguf = _mixed_auto_backend(tmp_path, monkeypatch, memory, 11, rocm = (1,))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_every_gpu_holds_reserve",
        staticmethod(lambda usable, reserve: len(list(usable)) < 2),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_cap_ctx_to_per_device_reserve",
        staticmethod(lambda ctx, usable, fn, min_ctx = 8192, **_kw: min(ctx, 12_288)),
    )
    result = _launch(backend, gguf, n_ctx = 0)
    assert result["env"]["CUDA_VISIBLE_DEVICES"] == "0,2"
    assert _launched_ctx(result) == 12_288
    assert backend.max_context_length == 12_288


@pytest.mark.parametrize("flag", [None, ["--device", "ROCm0"], ["--main-gpu", "0"]])
def test_the_context_ceiling_starts_at_a_forced_gpu_floor(tmp_path, monkeypatch, flag):
    # A retry that must stay multi-GPU never takes a dGPU-only subset, so its checkpoint-free
    # context must not set the published ceiling, with or without an explicit device pick.
    memory = [(0, 1_500, 0), _DGPU]
    backend, gguf = _mixed_auto_backend(tmp_path, monkeypatch, memory, 11)
    kw = {"extra_args": flag} if flag else {}
    result = _launch(
        backend, gguf, n_ctx = 0, ctx_checkpoints = 6, preserve_multi_gpu_on_layer = True, **kw
    )
    assert result["env"]["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert _launched_ctx(result) < 32_768
    assert backend.max_context_length == _launched_ctx(result)


@pytest.mark.parametrize("path", ["filesize", "auto_ctx", "explicit_ctx"])
@pytest.mark.parametrize("how", ["argv", "env", "main_gpu"])
def test_a_user_device_selection_keeps_the_base_placement(tmp_path, monkeypatch, path, how):
    # A user device flag names ordinals of the pinned mask; re-pinning would retarget ROCm0.
    monkeypatch.delenv("LLAMA_ARG_DEVICE", raising = False)
    kw = {}
    if how == "argv":
        kw["extra_args"] = ["--device", "ROCm0"]
    elif how == "main_gpu":
        kw["extra_args"] = ["--main-gpu", "0"]
    else:
        monkeypatch.setenv("LLAMA_ARG_DEVICE", "ROCm0")
    got = _mixed_host_launch(
        tmp_path, monkeypatch, [_APU, _DGPU], gguf_gb = 8, path = path, rocm = {0}, **kw
    )
    assert got == "0"


@pytest.mark.parametrize("path", ["filesize", "auto_ctx", "explicit_ctx"])
def test_an_unmappable_mask_keeps_the_base_placement(tmp_path, monkeypatch, path):
    # UUID tokens cannot be mapped back, so ordinal 1 would name physical GPU 1, which is hidden.
    import torch

    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising = False)
    monkeypatch.setattr(sys, "platform", "linux")
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-aaaaaaaaaaaaaaaa,GPU-bbbbbbbbbbbbbbbb")
    assert LlamaCppBackend._visibility_mask_is_unmappable()
    captured = {}
    real_launch = _launch

    def keep_env(*a, **k):
        captured.update(real_launch(*a, **k))
        return captured

    monkeypatch.setitem(globals(), "_launch", keep_env)
    _mixed_host_launch(tmp_path, monkeypatch, [_APU, _DGPU], gguf_gb = 8, path = path, rocm = {0})
    assert captured["env"].get("ROCR_VISIBLE_DEVICES") != "1"


def _native_ctx_mixed_launch(
    tmp_path,
    monkeypatch,
    memory,
    *,
    gguf_gb,
    native,
    rocm = (0,),
    **kw,
):
    """Auto context on an APU + dGPU host at a given native context: (mask, launched -c)."""
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set(rocm))
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_INTEGRATED_CUDA_IDS",
        {LlamaCppBackend._integrated_cuda_mask_key(): set()},
    )
    backend, gguf = _backend(tmp_path, vulkan = False, memory = memory)
    backend._get_gguf_size_bytes = lambda _p: int(gguf_gb * 1024**3)
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda ctx, *a, **k: int(ctx) * 64 * 1024
    backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
    backend._estimate_compute_buffer_bytes = lambda **k: 1
    backend._read_gguf_metadata = lambda _p: setattr(backend, "_context_length", native)
    result = _launch(backend, gguf, **kw)
    return result["env"].get("CUDA_VISIBLE_DEVICES"), _launched_ctx(result), backend


@pytest.mark.parametrize("apu_second", [False, True])
def test_auto_context_does_not_trade_most_of_the_context_for_the_dgpu(
    tmp_path, monkeypatch, apu_second
):
    # 13 GiB on a 16 GB dGPU leaves room for a few thousand tokens; the APU pool holds the
    # native 131K. The discrete tier only wins while it keeps 32K (#7624 follow-up).
    apu, dgpu = (0, 100_000, 0), (1, 16_000, 16_384)
    memory, rocm = (
        ([apu, dgpu], (0,)) if not apu_second else ([(0, 16_000, 16_384), (1, 100_000, 0)], (1,))
    )
    mask, ctx, _b = _native_ctx_mixed_launch(
        tmp_path, monkeypatch, memory, gguf_gb = 13, native = 131_072, rocm = rocm, n_ctx = 0
    )
    assert mask == ("0" if not apu_second else "1")
    assert ctx == 131_072


def test_auto_context_does_not_trade_half_the_context_for_the_dgpu(tmp_path, monkeypatch):
    # 8 GiB on the 16 GB dGPU holds well over 32K but not the native 131K the APU holds:
    # any context the dGPU gives up is context the host had before #14372, so the APU wins.
    mask, ctx, backend = _native_ctx_mixed_launch(
        tmp_path, monkeypatch, [(0, 100_000, 0), _DGPU], gguf_gb = 8, native = 131_072, n_ctx = 0
    )
    assert (mask, ctx) == ("0", 131_072)
    assert backend.max_context_length == 131_072


def test_auto_context_keeps_a_dgpu_that_holds_the_base_context(tmp_path, monkeypatch):
    # The dGPU holds the full native 32K the APU would give: the dGPU wins (speed).
    mask, ctx, backend = _native_ctx_mixed_launch(
        tmp_path, monkeypatch, [(0, 100_000, 0), _DGPU], gguf_gb = 8, native = 32_768, n_ctx = 0
    )
    assert (mask, ctx) == ("1", 32_768)
    assert backend.max_context_length == 32_768


@pytest.mark.parametrize("apu_total", [0, 131_072])
@pytest.mark.parametrize("dgpu", [(7_600, 8_192), (11_000, 12_288)])
def test_auto_discrete_preference_keeps_native_context(tmp_path, monkeypatch, apu_total, dgpu):
    # The post-merge review's spoof: 6 GiB, native 131072, 64 KiB/token, 256 MiB compute,
    # four slots. The dGPU capped to ~10K or ~62K before; the APU holds all of it.
    backend, gguf = _mixed_auto_backend(
        tmp_path, monkeypatch, [(0, *dgpu), (1, 100_000, apu_total)], 6, rocm = (1,)
    )
    backend._read_gguf_metadata = lambda _p: setattr(backend, "_context_length", 131_072)
    backend._estimate_compute_buffer_bytes = lambda **k: 256 * 1024**2
    backend.probe_server_capabilities = lambda *a, **k: {"supports_kv_unified": True}
    result = _launch(
        backend,
        gguf,
        n_ctx = 0,
        n_parallel = 4,
        speculative_type = "off",
        refuse_partial_gpu_fit = True,
    )
    assert _launched_ctx(result) == 131_072
    assert result["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert _launched(result, "--parallel") == "4"
    assert _launched(result, "-ngl") == "-1"


def test_auto_context_keeps_a_dgpu_holding_a_short_native_context(tmp_path, monkeypatch):
    # A model whose whole native context fits the dGPU still goes there.
    mask, ctx, _b = _native_ctx_mixed_launch(
        tmp_path, monkeypatch, [(0, 100_000, 0), _DGPU], gguf_gb = 13, native = 8_192, n_ctx = 0
    )
    assert (mask, ctx) == ("1", 8_192)


def test_an_explicit_context_is_not_moved_by_the_auto_context_floor(tmp_path, monkeypatch):
    # The floor is an Auto rule: an explicit 8K that the dGPU holds stays there.
    mask, ctx, _b = _native_ctx_mixed_launch(
        tmp_path, monkeypatch, [(0, 100_000, 0), _DGPU], gguf_gb = 13, native = 131_072, n_ctx = 8_192
    )
    assert (mask, ctx) == ("1", 8_192)


def test_the_auto_context_floor_leaves_hosts_without_an_apu_alone(tmp_path, monkeypatch):
    # Two discrete cards: no tier, so the small-card cap is the base walk's own answer.
    mask, ctx, _b = _native_ctx_mixed_launch(
        tmp_path,
        monkeypatch,
        [(0, 16_000, 16_384), (1, 10_000, 16_384)],
        gguf_gb = 13,
        native = 131_072,
        rocm = (),
        n_ctx = 0,
    )
    assert mask == "0"
    assert ctx < 32_768


def _explicit_pick_backend(
    tmp_path,
    monkeypatch,
    *,
    checkpoints_per_slot = False,
    mask = None,
    memory = ((0, 15_000, 16_384), (1, 1_000, 0)),
    apu = 1,
):
    """A dGPU at ordinal 0 and a 1 GB APU at ordinal 1, 11 GiB model, 32K context."""
    for var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising = False)
    if mask is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {apu})
    )
    monkeypatch.setattr(LlamaCppBackend, "_INTEGRATED_CUDA_IDS", {})
    monkeypatch.setattr(LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(lambda *a: False))
    monkeypatch.setattr(LlamaCppBackend, "_other_planned_vram_mib", lambda self: {})
    backend, gguf = _backend(tmp_path, vulkan = False, memory = list(memory))
    backend._get_gguf_size_bytes = lambda _p: 11 * 1024**3
    backend._can_estimate_kv = lambda: True
    if checkpoints_per_slot:
        backend._estimate_kv_cache_bytes = lambda ctx, *a, n_parallel = 1, ctx_checkpoints = 0, **k: (
            int(ctx) * 64 * 1024 + int(ctx_checkpoints) * 512 * 1024**2 * int(n_parallel)
        )
    else:
        backend._estimate_kv_cache_bytes = lambda ctx, *a, **k: int(ctx) * 64 * 1024
    backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
    backend._query_server_props = lambda *a, **k: None
    backend._read_gguf_metadata = lambda _p: setattr(backend, "_context_length", 32_768)
    return backend, gguf


@pytest.mark.parametrize("how", ["argv", "env"])
def test_an_explicit_device_pick_keeps_a_host_projector_off_the_dgpu(tmp_path, monkeypatch, how):
    # --no-mmproj-offload keeps the 4 GiB projector in host RAM: with the discrete tier off
    # for the explicit pick, the dGPU subset must still not be charged for it.
    monkeypatch.delenv("LLAMA_ARG_DEVICE", raising = False)
    backend, gguf = _explicit_pick_backend(tmp_path, monkeypatch)
    proj = _write_gguf(tmp_path / "mmproj.gguf")
    backend._resolve_launch_mmproj_path = lambda **k: str(proj)
    backend._mmproj_vram_bytes = lambda _p: 4 * 1024**3
    backend._estimate_compute_buffer_bytes = lambda **k: 1
    backend.probe_server_capabilities = lambda *a, **k: {"supports_no_mmproj_offload": True}
    extra = ["--no-mmproj-offload"]
    if how == "argv":
        extra = ["--device", "ROCm0", *extra]
    else:
        monkeypatch.setenv("LLAMA_ARG_DEVICE", "ROCm0")
    result = _launch(
        backend,
        gguf,
        n_ctx = 32_768,
        is_vision = True,
        n_parallel = 1,
        refuse_partial_gpu_fit = True,
        extra_args = extra,
    )
    cmd = result["cmd"]
    assert result["env"].get("CUDA_VISIBLE_DEVICES") == "0"
    assert cmd[cmd.index("--fit") + 1] == "off"


def test_an_explicit_device_pick_keeps_host_checkpoints_off_the_dgpu_slots(tmp_path, monkeypatch):
    # Six host-RAM checkpoints per slot: with or without them the slot search lands on the
    # dGPU at two slots, fully resident, as it did before the explicit pick turned the tier off.
    def launch(ckpts):
        backend, gguf = _explicit_pick_backend(tmp_path, monkeypatch, checkpoints_per_slot = True)
        _install_slot_scaled_compute(backend)
        backend._amd_apu_wants_unified_memory = lambda ids = None, *a, **k: 1 in (ids or [0, 1])
        backend.probe_server_capabilities = lambda *a, **k: {
            "ctx_checkpoints_flag": "--ctx-checkpoints",
            "supports_kv_unified": True,
        }
        result = _launch(
            backend,
            gguf,
            n_ctx = 32_768,
            n_parallel = 4,
            n_batch = 512,
            n_ubatch = 512,
            ctx_checkpoints = ckpts,
            extra_args = ["--device", "ROCm0"],
        )
        cmd = result["cmd"]
        return (
            result["env"].get("CUDA_VISIBLE_DEVICES"),
            cmd[cmd.index("--fit") + 1],
            cmd[cmd.index("--parallel") + 1],
        )

    assert launch(6) == launch(0) == ("0", "off", "2")


def test_an_explicit_pick_discounts_only_a_vetted_dgpu_subset():
    # The selector discounts host-only bytes only on a subset load_model vetted for ordinal safety;
    # anything else (or no vetting at all) pays the full price, exactly as without the accounting.
    gib = 1024**3
    full, discrete = 14 * gib, 12 * gib
    gpus = [(0, 13_500), (1, 1_000)]
    kw = dict(total_by_idx = {0: 16_384, 1: 0}, integrated = frozenset({1}), prefer_discrete = False)
    vetted = frozenset({frozenset({0}), frozenset({0, 1})})
    assert LlamaCppBackend._select_gpus(
        full, gpus, discrete_size_bytes = discrete, discount_prefixes = vetted, **kw
    ) == ([0], False)
    assert LlamaCppBackend._select_gpus(full, gpus, discrete_size_bytes = discrete, **kw)[1] is True
    only_both = frozenset({frozenset({0, 1})})
    assert (
        LlamaCppBackend._select_gpus(
            full, gpus, discrete_size_bytes = discrete, discount_prefixes = only_both, **kw
        )[1]
        is True
    )


def test_an_explicit_pick_tries_each_discounted_card_before_spreading():
    # The APU ranks first but cannot hold the full footprint; the discounted dGPU fits alone, so it
    # wins.
    gib = 1024**3
    full, discrete = 14 * gib, 12 * gib
    gpus = [(0, 13_000), (1, 14_000)]
    kw = dict(
        total_by_idx = {0: 16_384, 1: 0},
        integrated = frozenset({1}),
        prefer_discrete = False,
        usable_fraction = 1.0,
        discrete_size_bytes = discrete,
    )
    vetted = frozenset({frozenset({0}), frozenset({0, 1})})
    assert LlamaCppBackend._select_gpus(full, gpus, discount_prefixes = vetted, **kw) == ([0], False)
    assert LlamaCppBackend._select_gpus(full, gpus, **kw) == ([0, 1], False)
    assert LlamaCppBackend._select_gpus(
        full, gpus, discount_prefixes = frozenset({frozenset({0, 1})}), **kw
    ) == ([0, 1], False)


def _host_projector_explicit_launch(tmp_path, monkeypatch, *, extra, **layout):
    backend, gguf = _explicit_pick_backend(tmp_path, monkeypatch, **layout)
    proj = _write_gguf(tmp_path / "mmproj.gguf")
    backend._resolve_launch_mmproj_path = lambda **k: str(proj)
    backend._mmproj_vram_bytes = lambda _p: 4 * 1024**3
    backend._estimate_compute_buffer_bytes = lambda **k: 1
    backend.probe_server_capabilities = lambda *a, **k: {"supports_no_mmproj_offload": True}
    result = _launch(
        backend,
        gguf,
        n_ctx = 32_768,
        is_vision = True,
        n_parallel = 1,
        extra_args = [*extra, "--no-mmproj-offload"],
    )
    cmd = result["cmd"]
    return result["env"].get("CUDA_VISIBLE_DEVICES"), cmd[cmd.index("--fit") + 1]


def test_a_reordered_mask_keeps_the_users_card_under_the_host_discount(tmp_path, monkeypatch):
    # Mask 1,0 maps ordinal 0 to physical 1: a discount pins the dGPU there, but no discount narrows
    # onto it when the APU occupies that slot.
    dgpu_first = dict(memory = ((0, 1_000, 0), (1, 15_000, 16_384)), apu = 0, mask = "1,0")
    assert _host_projector_explicit_launch(
        tmp_path, monkeypatch, extra = ["--main-gpu", "0"], **dgpu_first
    ) == ("1", "off")
    apu_first = dict(memory = ((0, 15_000, 16_384), (1, 1_000, 0)), apu = 1, mask = "1,0")
    mask, _fit = _host_projector_explicit_launch(
        tmp_path, monkeypatch, extra = ["--main-gpu", "0"], **apu_first
    )
    assert mask != "0"


@pytest.mark.parametrize(
    "extra",
    [["--main-gpu", "1"], ["--device", "ROCm1"], ["--device", "ROCm0,ROCm1"]],
)
def test_a_flag_naming_the_second_ordinal_keeps_both_cards(tmp_path, monkeypatch, extra):
    # The user's flags reach ordinal 1, so a discounted launch on ordinal 0 alone would leave
    # their device pointing at nothing (or another card): the discount needs the whole prefix.
    mask, _fit = _host_projector_explicit_launch(tmp_path, monkeypatch, extra = extra)
    assert mask != "0"


def test_the_explicit_device_ordinals_needed_reads_flags_and_env(monkeypatch):
    from core.inference.llama_cpp import _explicit_device_ordinals_needed as need

    for var in ("LLAMA_ARG_DEVICE", "LLAMA_ARG_MAIN_GPU", "LLAMA_ARG_TENSOR_SPLIT"):
        monkeypatch.delenv(var, raising = False)
    assert need([]) == 0
    assert need(["--device", "ROCm0"]) == 1
    assert need(["--device", "Vulkan0,Vulkan2"]) == 3
    assert need(["--device", "none"]) is None
    assert need(["--device", "NONE"]) is None
    assert need(["-mg", "1"]) == 2
    assert need(["--tensor-split", "3,1"]) == 2
    assert need(["--device", "weird"]) is None
    monkeypatch.setenv("LLAMA_ARG_MAIN_GPU", "2")
    assert need([]) == 3
    assert need(["--main-gpu", "0"]) == 1
    monkeypatch.delenv("LLAMA_ARG_MAIN_GPU")
    monkeypatch.setenv("LLAMA_ARG_DEVICE", "none")
    assert need([]) is None


@pytest.mark.parametrize("via_env", [False, True])
def test_a_cpu_only_device_pick_gets_no_host_discount(tmp_path, monkeypatch, via_env):
    # "--device none" (or LLAMA_ARG_DEVICE=none) runs the child on the CPU, like "--device cpu":
    # no GPU subset may be priced lighter, so the load is not pinned onto the dGPU.
    if via_env:
        monkeypatch.setenv("LLAMA_ARG_DEVICE", "none")
    extra = [] if via_env else ["--device", "none"]
    assert _host_projector_explicit_launch(tmp_path, monkeypatch, extra = extra) == (None, "on")
    monkeypatch.delenv("LLAMA_ARG_DEVICE", raising = False)
    assert _host_projector_explicit_launch(tmp_path, monkeypatch, extra = ["--device", "ROCm0"]) == (
        "0",
        "off",
    )


def test_the_checkpoint_discount_removes_only_the_checkpoints():
    # kv(ckpts) - kv(0) is evaluated at the same context, so the dGPU is spared the host
    # snapshots and nothing else: the slot count matches a load with no checkpoints at all.
    from .test_ctx_checkpoint_host_budget import QWEN38_27B

    mib = 1024 * 1024
    backend = LlamaCppBackend()
    for key, value in QWEN38_27B.items():
        setattr(backend, key, value)
    backend._estimate_compute_buffer_bytes = lambda **k: 1
    assert backend._estimate_kv_cache_bytes(32_768, "f16", n_parallel = 1) > 0
    total = {0: 0, 1: 16_384}
    for free in (13_000, 14_000, 15_000):
        args = (8, 32_768, [(1, free)], total, 12_000 * mib, "f16", 1.0, 0, 1)
        kw = dict(include_requested = True, integrated = frozenset({0}))
        with_ckpts = backend._slots_that_fit_on_gpu(*args, ctx_checkpoints = 8, **kw)
        without = backend._slots_that_fit_on_gpu(*args, ctx_checkpoints = 0, **kw)
        assert with_ckpts == without
    assert without[1] is False and without[2] < 8


@pytest.mark.parametrize(
    "note, expected",
    [
        (
            llama_cpp_module._PAGEABLE_AUTO_OVERRIDE_NOTE,
            llama_cpp_module._PAGEABLE_AUTO_OVERRIDE_TEXT_ONLY_NOTICE,
        ),
        (
            llama_cpp_module._PAGEABLE_OVERRIDE_NOTE,
            llama_cpp_module._PAGEABLE_OVERRIDE_TEXT_ONLY_NOTICE,
        ),
    ],
    ids = ["igpu-auto", "user-none"],
)
def test_the_text_only_notice_keeps_who_chose_the_unmapped_mode(note, expected):
    """The iGPU note must not claim the user asked for an unmapped load."""
    backend = LlamaCppBackend()
    apu_msg = "This model needs about 70 GB but only about 60 GB of memory is available."
    backend._last_load_warning = apu_msg + note
    backend._reprice_after_dropping_pinned_projector(
        apu_msg = apu_msg,
        host_msg = None,
        model_size = 50 * 1024**3,
        pinned_bytes = 2 * 1024**3,
        avail_mib = 60 * 1024,
    )
    assert backend._last_load_warning == expected


# Issue 21809: six 16 GB cards and a 30 GiB load.
_SIX_V100 = [(i, 15_900, 16_384) for i in range(6)]


def test_select_gpus_takes_the_fewest_cards_unless_every_card_is_asked_for():
    gpus = [(i, free) for i, free, _t in _SIX_V100]
    kw = {
        "total_by_idx": {i: t for i, _f, t in _SIX_V100},
        "per_device_overhead_bytes": LlamaCppBackend._PIPELINE_PER_DEVICE_OVERHEAD_MIB * 1024**2,
    }
    assert LlamaCppBackend._select_gpus(30 * 1024**3, gpus, **kw) == ([0, 1, 2], False)
    assert LlamaCppBackend._select_gpus(30 * 1024**3, gpus, min_gpus = 6, **kw) == (
        [0, 1, 2, 3, 4, 5],
        False,
    )


def _six_card_launch(
    tmp_path,
    monkeypatch,
    *,
    use_all,
    auto_ctx = False,
    **kw,
):
    if use_all is None:
        monkeypatch.delenv("UNSLOTH_GGUF_USE_ALL_GPUS", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_GGUF_USE_ALL_GPUS", use_all)
    backend, gguf = _backend(tmp_path, vulkan = False, memory = _SIX_V100)
    backend._get_gguf_size_bytes = lambda _path: 30 * 1024**3
    if auto_ctx:
        backend._can_estimate_kv = lambda: True
        backend._estimate_kv_cache_bytes = lambda ctx, *a, **k: int(ctx) * 256 * 1024
        backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
        backend._estimate_compute_buffer_bytes = lambda **k: 1

        def read_metadata(_path):
            backend._context_length = 262_144

        backend._read_gguf_metadata = read_metadata
    import core.inference.llama_cpp as llama_cpp

    lines = []
    real_info = llama_cpp.logger.info

    def info(msg, *a, **k):
        lines.append(msg % a if a and isinstance(msg, str) else str(msg))
        return real_info(msg, *a, **k)

    monkeypatch.setattr(llama_cpp.logger, "info", info)
    result = _launch(backend, gguf, n_ctx = 0 if auto_ctx else 8192, **kw)
    return backend, result, lines


@pytest.mark.parametrize("auto_ctx", [False, True], ids = ["filesize", "auto_ctx"])
def test_auto_keeps_the_fewest_cards_by_default_and_says_so(tmp_path, monkeypatch, auto_ctx):
    _b, result, lines = _six_card_launch(tmp_path, monkeypatch, use_all = None, auto_ctx = auto_ctx)
    pin = result["env"]["CUDA_VISIBLE_DEVICES"].split(",")
    assert pin == ["0", "1", "2"] if not auto_ctx else 1 < len(pin) < 6
    notes = [line for line in lines if "Auto placement chose" in line]
    assert notes == [
        f"Auto placement chose {len(pin)} of 6 GPU(s) (the fewest that hold the model and "
        "context); set UNSLOTH_GGUF_USE_ALL_GPUS=1 or GPU Memory = Manual to use all."
    ], lines


@pytest.mark.parametrize("auto_ctx", [False, True], ids = ["filesize", "auto_ctx"])
def test_use_all_gpus_env_spreads_auto_over_every_card(tmp_path, monkeypatch, auto_ctx):
    _b0, base, _l = _six_card_launch(tmp_path, monkeypatch, use_all = "0", auto_ctx = auto_ctx)
    backend, result, lines = _six_card_launch(tmp_path, monkeypatch, use_all = "1", auto_ctx = auto_ctx)
    assert result["env"]["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5"
    assert any("UNSLOTH_GGUF_USE_ALL_GPUS=1: Auto placement uses all 6" in l for l in lines)
    assert not [line for line in lines if "Auto placement chose" in line]
    assert backend.layer_preserves_tensor_intent is False
    if auto_ctx:
        assert _launched_ctx(result) > _launched_ctx(base)


def test_use_all_gpus_env_stays_inside_the_picker_selection(tmp_path, monkeypatch):
    _b, result, _l = _six_card_launch(tmp_path, monkeypatch, use_all = "1", gpu_ids = [1, 3, 4, 5])
    assert sorted(result["env"]["CUDA_VISIBLE_DEVICES"].split(",")) == ["1", "3", "4", "5"]


@pytest.mark.parametrize("cache_type_kv,keeps", [(None, True), ("f16", False)])
def test_the_spill_share_is_priced_at_the_auto_kv_step_type(
    tmp_path, monkeypatch, cache_type_kv, keeps
):
    """Auto may step f16 KV to q8_0 after the check; a user-set type is never stepped."""
    monkeypatch.setattr(llama_cpp_module, "_SIDECAR_SPILL_MIN_RESIDENT_SHARE", 0.65)
    backend, gguf, sidecar = _spilled_moe_backend(tmp_path, card_mib = 14 * 1024)
    backend._estimate_kv_cache_bytes = lambda ctx, kv = None, *a, **k: int(
        (2 if (kv or "f16") == "q8_0" else 4) * 1024**3
    )
    backend._kv_step_head_dims_ok = lambda: True

    cmd = _launch_auto_8k(
        backend, gguf, dspark_draft_path = str(sidecar), cache_type_kv = cache_type_kv
    )["cmd"]

    assert (cmd[cmd.index("--spec-type") + 1] == "draft-dspark") is keeps
    assert backend.spec_fallback_reason == (None if keeps else "drafter_moe_spill")


def _flashnext_spill(tmp_path, card_mib):
    backend, gguf, drafter = _spilled_moe_backend(
        tmp_path, card_mib = card_mib, architecture = "qwen4exp", loop_count = None
    )
    caps = backend.probe_server_capabilities()
    backend.probe_server_capabilities = lambda _binary = None: {
        **caps,
        "supports_mtp": True,
        "mtp_token": "draft-mtp",
    }
    return backend, gguf, drafter


def _launch_flashnext(backend, gguf, drafter, **kwargs):
    kwargs.setdefault("model_identifier", "unsloth/Qwen3.8-Flash-Next-GGUF")
    return _launch_auto_8k(backend, gguf, mtp_draft_path = str(drafter), **kwargs)


def test_auto_drops_the_mtp_drafter_of_a_deeply_spilled_flash_next(tmp_path):
    backend, gguf, drafter = _flashnext_spill(tmp_path, 10 * 1024)

    cmd = _launch_flashnext(backend, gguf, drafter)["cmd"]

    assert cmd[cmd.index("--fit") + 1] == "on"
    assert "--model-draft" not in cmd
    assert "draft-mtp" not in cmd
    assert backend.spec_fallback_reason == "drafter_moe_spill"


def test_a_resident_share_over_the_floor_keeps_the_drafter(tmp_path, monkeypatch):
    monkeypatch.setattr(llama_cpp_module, "_FLASHNEXT_SPILL_MTP_MIN_RESIDENT_SHARE", 0.05)
    backend, gguf, drafter = _flashnext_spill(tmp_path, 10 * 1024)

    cmd = _launch_flashnext(backend, gguf, drafter)["cmd"]

    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert backend.spec_fallback_reason is None


def test_a_chosen_mtp_on_a_spilled_flash_next_is_kept(tmp_path):
    backend, gguf, drafter = _flashnext_spill(tmp_path, 10 * 1024)

    cmd = _launch_flashnext(backend, gguf, drafter, speculative_type = "mtp")["cmd"]

    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert backend.spec_fallback_reason is None


def test_a_flash_next_that_fits_keeps_its_drafter(tmp_path):
    backend, gguf, drafter = _flashnext_spill(tmp_path, 24 * 1024)

    cmd = _launch_flashnext(backend, gguf, drafter)["cmd"]

    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert backend.spec_fallback_reason is None


@pytest.mark.parametrize(
    "architecture, model_identifier",
    [
        ("qwen4exp", "unsloth/Qwen4-35B-A3B-GGUF"),
        ("deepseek4", "unsloth/Qwen3.8-Flash-Next-GGUF"),
    ],
)
def test_the_drop_is_limited_to_flash_next(tmp_path, architecture, model_identifier):
    backend, gguf, drafter = _spilled_moe_backend(
        tmp_path, card_mib = 10 * 1024, architecture = architecture, loop_count = None
    )
    caps = backend.probe_server_capabilities()
    backend.probe_server_capabilities = lambda _binary = None: {
        **caps,
        "supports_mtp": True,
        "mtp_token": "draft-mtp",
    }

    cmd = _launch_flashnext(backend, gguf, drafter, model_identifier = model_identifier)["cmd"]

    assert backend.spec_fallback_reason != "drafter_moe_spill"
    assert "--model-draft" in cmd
