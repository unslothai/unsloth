# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Without a GPU, Studio trains on Unsloth's CPU backend; the chat and export workers must load the result there too."""

import ast
import os
import queue
import threading
import types
from pathlib import Path

import pytest

import utils.hardware.hardware as hw
from _stub_unsloth import stubbed_unsloth

_CORE = Path(__file__).resolve().parent.parent / "core"


def _host(monkeypatch, reason, established):
    monkeypatch.delenv("UNSLOTH_FORCE_CPU", raising = False)
    # The official Docker image exports this when it starts without a GPU.
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    monkeypatch.setattr(hw, "detect_hardware", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "DEVICE", hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "CHAT_ONLY_REASON", reason)
    monkeypatch.setattr(hw, "_CPU_TRAINING_REASON", established)


def _backend_choice():
    return os.environ.get("UNSLOTH_FORCE_CPU"), os.environ.get("UNSLOTH_ALLOW_CPU")


def _chat_worker_choice(monkeypatch, model = "org/m"):
    """The two variables as they are when the chat worker makes its backend."""
    pytest.importorskip("transformers")
    from core.inference import native_audio, worker

    for name, answer in {
        "is_apple_silicon": False,
        "apply_gpu_ids": None,
        "_recorded_local_base": (None, False),
        "_hub_targets_are_local": True,
        "_activate_transformers_version": None,
        "_run_security_gates": True,
        "_ensure_ssm_kernels": True,
        "_handle_load": None,
    }.items():
        monkeypatch.setattr(worker, name, lambda *a, _answer = answer, **k: _answer)
    with stubbed_unsloth():
        from core.inference import inference

    seen = []

    def backend(*_args, **_kwargs):
        seen.append(_backend_choice())
        raise RuntimeError("stop here")

    monkeypatch.setattr(inference, "InferenceBackend", backend)
    monkeypatch.setattr(native_audio, "NativeAudioBackend", backend)
    monkeypatch.setattr(native_audio, "is_native_audio_model", lambda name: name == "org/audio")
    responses = queue.Queue()
    worker.run_inference_process(
        cmd_queue = queue.Queue(),
        resp_queue = responses,
        cancel_event = threading.Event(),
        config = {"model_name": model},
    )
    assert seen, [responses.get_nowait() for _ in range(responses.qsize())]
    return seen[0]


def test_the_chat_worker_takes_the_cpu_backend_where_studio_trains_on_it(monkeypatch):
    _host(monkeypatch, "no_gpu", "no_gpu")
    assert _chat_worker_choice(monkeypatch) == ("1", None)


@pytest.mark.parametrize(
    "reason, established",
    [
        (None, None),
        ("torch_cpu_build", "no_gpu"),
        ("torch_cuda_unavailable", "no_gpu"),
        ("no_gpu", None),
    ],
)
def test_the_chat_worker_changes_nothing_on_other_hosts(monkeypatch, reason, established):
    _host(monkeypatch, reason, established)
    assert _chat_worker_choice(monkeypatch) == (None, "1")


def test_a_native_audio_worker_keeps_its_environment(monkeypatch):
    _host(monkeypatch, "no_gpu", "no_gpu")
    assert _chat_worker_choice(monkeypatch, "org/audio") == (None, "1")


@pytest.mark.parametrize(
    "file, function, first_unsloth_import",
    [
        ("training/worker.py", "run_training_process", "_activate_transformers_version("),
        ("export/worker.py", "run_export_process", "from core.export.export import ExportBackend"),
        (
            "inference/worker.py",
            "run_inference_process",
            "from core.inference.inference import InferenceBackend",
        ),
    ],
)
def test_every_worker_chooses_before_it_imports_unsloth(file, function, first_unsloth_import):
    source = (_CORE / file).read_text(encoding = "utf-8")
    body = next(
        ast.get_source_segment(source, node)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == function
    )
    choice = body.find("_hw.use_cpu_backend_without_a_gpu()")
    assert choice != -1
    assert body.find(first_unsloth_import, choice) != -1


class _Loader:
    def __init__(self):
        self.loaded = []

    def from_pretrained(self, **kwargs):
        self.loaded.append(kwargs["model_name"])
        return types.SimpleNamespace(generate = None), types.SimpleNamespace(image_processor = 1)

    def for_inference(self, _model):
        pass


@pytest.mark.parametrize("cpu_backend", [True, False])
def test_chat_loads_the_text_part_of_a_vision_model_on_the_cpu_backend(monkeypatch, cpu_backend):
    pytest.importorskip("transformers")
    with stubbed_unsloth():
        from core.inference import inference
        from utils.models import diffusion_lm

    text, vision = _Loader(), _Loader()
    monkeypatch.setattr(inference, "FastLanguageModel", text)
    monkeypatch.setattr(inference, "FastVisionModel", vision)
    monkeypatch.setattr(
        inference, "unsloth", types.SimpleNamespace(_IS_CPU_BACKEND = cpu_backend), raising = False
    )
    monkeypatch.setattr(diffusion_lm, "diffusion_lm_profile_for_model", lambda *a, **k: None)
    monkeypatch.setattr(diffusion_lm, "loaded_diffusion_profile", lambda _model: None)
    for name in ("_offload_kwargs_for_fit", "_load_in_4bit_kwargs"):
        monkeypatch.setattr(inference, name, lambda *a, **k: {})
    monkeypatch.setattr(inference, "_refuse_without_generate", lambda *a: None)
    monkeypatch.setattr(inference, "get_device_map", lambda _ids: "sequential")
    monkeypatch.setattr(inference, "disable_lfm3_triton_conv_where_unsupported", lambda *a: None)
    monkeypatch.setattr(inference, "runtime_context_length", lambda *a: 512)
    monkeypatch.setattr(inference, "_truncates_past_window", lambda _model: False)
    monkeypatch.setattr(inference, "is_deepseek_ocr", lambda _model: False)
    backend = inference.InferenceBackend()
    monkeypatch.setattr(backend, "_resolve_chat_eos", lambda _name: None)
    monkeypatch.setattr(backend, "_load_chat_template_info", lambda _name: None)
    config = types.SimpleNamespace(
        identifier = "org/adapter",
        path = "/adapter",
        base_model = "org/vision-base",
        is_local = True,
        is_lora = True,
        is_vision = True,
        is_audio = False,
        audio_type = None,
        has_audio_input = False,
    )
    assert backend.load_model(config, load_in_4bit = False)
    entry = backend.models["org/adapter"]
    assert (text.loaded, vision.loaded) == (
        (["/adapter"], []) if cpu_backend else ([], ["/adapter"])
    )
    assert entry["is_vision"] is not cpu_backend
    assert bool(entry.get("vision_needs_gpu")) is cpu_backend
    assert ("processor" in entry) is not cpu_backend


@pytest.mark.parametrize("cpu_backend", [True, False])
def test_export_loads_the_text_part_of_a_vision_model_on_the_cpu_backend(
    monkeypatch, tmp_path, cpu_backend
):
    pytest.importorskip("torch")
    import test_export_audio_vlm_loads_as_vision as export_load

    load_module = export_load._load_module

    def load(name, path, patch):
        module = load_module(name, path, patch)
        if path == "core/export/export.py":
            patch.setattr(module, "_IS_CPU_BACKEND", cpu_backend, raising = False)
        return module

    monkeypatch.setattr(export_load, "_load_module", load)
    backend, text, vision, _fast = export_load._load(monkeypatch, tmp_path, None, True)
    assert (len(text.calls), len(vision.calls)) == ((1, 0) if cpu_backend else (0, 1))
    assert backend.is_vision is not cpu_backend


def test_a_picture_for_a_text_only_load_names_the_missing_gpu():
    from core.inference.orchestrator import _mirrored_model_entry
    from routes.inference import _no_images_detail

    entry = _mirrored_model_entry({"is_vision": False, "vision_needs_gpu": True}, "org/m")
    assert "only on a GPU" in _no_images_detail(entry)
    for other in ({}, _mirrored_model_entry({"is_vision": False}, "org/m")):
        assert _no_images_detail(other) == (
            "Image provided but current model is text-only. Load a vision model."
        )
