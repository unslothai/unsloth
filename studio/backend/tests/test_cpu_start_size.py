# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import core.inference.sd_cpp_backend as bk
from core.inference.diffusion_families import detect_family
from core.inference.sd_cpp_args import SdCppModelFiles
from core.inference.sd_cpp_backend import SdCppDiffusionBackend, _SdState

LOOKED_AT = ("flux.2-klein", "flux.3-klein", "minimax-h3-image", "qwen-image-2.1", "z-image")


def _loaded(family: str, device: str) -> SdCppDiffusionBackend:
    backend = SdCppDiffusionBackend(engine = object())
    fam = detect_family(family)
    backend._state = _SdState(
        repo_id = "unsloth/some-image-GGUF",
        base_repo = fam.base_repo,
        family = fam,
        device = device,
        files = SdCppModelFiles(diffusion_model = "/m.gguf", vae = "/v.safetensors", llm = "/l.gguf"),
        vae_format = fam.sd_cpp_vae_format,
        sampling_method = fam.sd_cpp_sampling_method,
        flow_shift = fam.sd_cpp_flow_shift,
        mode = "oneshot",
    )
    return backend


@pytest.fixture(autouse = True)
def _no_switch(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DIFFUSION_CPU_START_SIZE", raising = False)


def _load(monkeypatch, build):
    backend = SdCppDiffusionBackend(
        engine = types.SimpleNamespace(binary = "/b/sd-cli", version = lambda **_: "x")
    )
    monkeypatch.setattr(backend, "_resolve_engine", lambda: backend._engine)
    monkeypatch.setattr(backend, "_asset_specs", lambda *a, **k: [])
    monkeypatch.setattr(backend, "_set_expected_bytes", lambda *a, **k: None)
    monkeypatch.setattr(
        backend,
        "_fetch_assets",
        lambda *a, **k: {"diffusion_model": "/m/k.gguf", "vae": "/m/v.sft", "llm": "/m/l.gguf"},
    )
    monkeypatch.setattr(
        bk, "resolve_diffusion_device_target", lambda: types.SimpleNamespace(device = "cpu")
    )
    monkeypatch.setattr(bk, "_installed_accelerator_of", lambda _binary: build)
    monkeypatch.setattr(bk, "sd_cpp_listed_device", lambda _binary: (build, None))
    fam = detect_family("flux.2-klein")
    backend._load_token = 1
    backend._run_load(
        repo_id = "unsloth/FLUX.2-klein-4B-GGUF",
        gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf",
        base = fam.base_repo,
        fam = fam,
        hf_token = None,
        _load_token = 1,
    )
    return backend.status()


@pytest.mark.parametrize(
    "build, expected", [("cpu", {"width": 512, "height": 512}), ("vulkan", None)]
)
def test_a_real_load_on_a_cpu_torch_answers_by_where_it_renders(monkeypatch, build, expected):
    """PyTorch sees no card on either host; only the load knows the Vulkan one."""
    status = _load(monkeypatch, build)
    assert status["loaded"] and status["device"] == build
    assert status["default_size"] == expected


@pytest.mark.parametrize(
    "torch, chip, virtual, device",
    [
        (None, True, False, "mps"),
        (None, True, True, "cpu"),
        (None, False, False, "cpu"),
        (object(), True, False, "cpu"),
    ],
)
def test_a_mac_without_pytorch_answers_for_its_graphics_chip(
    monkeypatch, torch, chip, virtual, device
):
    """The engine drew on Metal, but the load was called a processor's and started at 512 x 512."""
    args = bk.sd_cpp_args_mod
    monkeypatch.setattr(args, "torch_spec", lambda: torch, raising = False)
    monkeypatch.setattr(args, "apple_silicon_machine", lambda: chip)
    monkeypatch.setattr(args, "metal_is_paravirtual", lambda: virtual)
    status = _load(monkeypatch, "cpu")
    assert status["device"] == device
    assert (status["default_size"] is None) is (device == "mps")


@pytest.mark.parametrize("family", LOOKED_AT)
def test_the_native_status_names_the_cpu_start_size(family):
    assert _loaded(family, "cpu").status()["default_size"] == {"width": 512, "height": 512}


@pytest.mark.parametrize("device", ["vulkan", "cuda", "rocm", "mps"])
def test_a_card_keeps_the_usual_size(device):
    assert _loaded("flux.2-klein", device).status()["default_size"] is None


@pytest.mark.parametrize(
    "device, expected", [("cpu", {"width": 512, "height": 512}), ("cuda", None), ("mps", None)]
)
def test_the_pytorch_engine_names_it_too(device, expected):
    from core.inference.diffusion import DiffusionBackend, _LoadState

    backend = DiffusionBackend()
    fam = detect_family("flux.2-klein")
    backend._state = _LoadState(
        types.SimpleNamespace(), fam, "r", fam.base_repo, device, "float32", False, kind = "pipeline"
    )
    assert backend.status()["default_size"] == expected


def test_a_family_nobody_looked_at_keeps_the_usual_size():
    assert _loaded("flux.1", "cpu").status()["default_size"] is None


def test_the_switch_turns_it_off(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CPU_START_SIZE", "0")
    assert _loaded("flux.2-klein", "cpu").status()["default_size"] is None


def test_the_status_route_passes_it_on():
    from models.inference import DiffusionStatusResponse
    answer = DiffusionStatusResponse(**_loaded("flux.2-klein", "cpu").status())
    assert answer.default_size == {"width": 512, "height": 512}


@pytest.mark.parametrize(
    "family, device, body, expected",
    [
        ("flux.2-klein", "cpu", {}, (512, 512)),
        ("flux.2-klein", "cpu", {"width": 1024, "height": 1024}, (1024, 1024)),
        ("flux.2-klein", "vulkan", {}, (1024, 1024)),
        ("minimax-h3-image", "cpu", {}, (512, 512)),
        ("minimax-h3-image", "vulkan", {}, (2048, 2048)),
    ],
)
def test_the_generate_route_starts_a_cpu_load_at_the_smaller_size(
    family, device, body, expected, monkeypatch, tmp_path
):
    from core.inference import diffusion_engine_router
    from models.inference import DiffusionGenerateRequest
    from routes import inference
    from state import active_generations

    backend = _loaded(family, device)
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("the size is known")

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(inference, "_enabled_agent_skills", lambda: [], raising = False)
    monkeypatch.setattr(backend, "generate", generate)
    monkeypatch.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: backend)
    active_generations.reset_for_tests()
    request = DiffusionGenerateRequest(prompt = "x", steps = 4, guidance = 1.0, **body)
    try:
        asyncio.run(inference._generate_diffusion_image_core(request))
    except Exception:  # noqa: BLE001 - only the size the engine was handed is under test
        pass
    finally:
        active_generations.reset_for_tests()
    assert calls, "the engine was never called"
    assert (calls[0]["width"], calls[0]["height"]) == expected


def test_the_chat_tool_offers_the_smaller_size():
    from core.inference.generate_image_tool import _snap_size, generate_image_schema

    status = _loaded("flux.2-klein", "cpu").status()
    schema = generate_image_schema(status)["function"]
    assert "512x512" in schema["description"]
    assert schema["parameters"]["properties"]["width"]["description"].endswith("Default 512.")
    assert _snap_size({}, status) == (512, 512)
    assert _snap_size({"width": 1024, "height": 768}, status) == (1024, 768)
