# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The fake lemond runs as a .py binary on Studio's Python, so these run on Windows too."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.inference import npu_backend as nb

_FAKE = Path(__file__).parent / "fixtures" / "fake_lemond.py"


class _Installer:
    def installed_lemond(self, root):
        return _FAKE

    def install(
        self,
        root,
        cancel = None,
    ):
        return _FAKE


@pytest.fixture
def npu(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LEMOND_ONNX", "1")
    monkeypatch.setattr(nb, "_installer_module", lambda: _Installer())
    monkeypatch.setattr(nb, "onnx_platform", lambda: True)
    monkeypatch.setattr(
        nb,
        "detect_amd_npu",
        lambda: {"present": True, "supported": True, "family": "XDNA2", "name": "NPU Strix"},
    )
    backend = nb.LemonadeNpuBackend(root = tmp_path / "lemonade")
    yield backend
    backend.shutdown()


def _requests(backend) -> list[dict]:
    path = backend.root / "cache" / "requests.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding = "utf-8").splitlines()]


def _by_id(backend) -> dict[str, nb.NpuModel]:
    return {model.id: model for model in backend.catalog()}


def test_the_catalog_lists_onnx_hybrid_and_npu_models_beside_fastflowlm(npu):
    models = _by_id(npu)
    hybrid = models["Qwen3-4B-Hybrid"]
    assert hybrid.recipe == nb.ONNX_RECIPE
    assert hybrid.execution == "hybrid"
    assert hybrid.hf_repo == "amd/Qwen3-4B-awq-quant-onnx-ryzenai-1.7-hybrid"
    assert hybrid.display_name == "Qwen3-4B-awq-quant-onnx-ryzenai-1.7-hybrid"
    assert hybrid.reasoning and not hybrid.uses_flm
    assert hybrid.size_gb == 5.17 and hybrid.memory_needed_gb is not None
    assert models["Llama-3.2-1B-Instruct-NPU"].execution == "npu"
    # GGUF already runs on the CPU; an ONNX CPU build is not an NPU model.
    assert "Qwen2.5-0.5B-Instruct-CPU" not in models
    assert models["qwen3-0.6b-FLM"].recipe == nb.FLM_RECIPE
    assert models["qwen3-0.6b-FLM"].execution == "npu"


def test_the_json_names_the_recipe_and_where_it_runs(npu):
    row = _by_id(npu)["Qwen3-4B-Hybrid"].to_json()
    assert row["recipe"] == "ryzenai-llm"
    assert row["execution"] == "hybrid"
    assert row["model_path"] == "lemonade:Qwen3-4B-Hybrid"


def test_the_catalog_lists_ryzen_ai_19_repos(npu):
    model = _by_id(npu)["Qwen3-1.7B-NPU"]
    assert model.recipe == nb.ONNX_RECIPE
    assert model.execution == "npu"
    assert model.display_name == "Qwen3-1.7B_rai_1.9.0_npu"
    list(npu.download("Qwen3-1.7B-NPU"))
    assert (
        npu.model_path_for_name("amd/Qwen3-1.7B_rai_1.9.0_npu", start_runtime = True)
        == "lemonade:Qwen3-1.7B-NPU"
    )


def test_onnx_models_stay_hidden_where_ryzenai_server_does_not_run(npu, monkeypatch):
    monkeypatch.setattr(nb, "onnx_platform", lambda: False)
    assert all(model.uses_flm for model in npu.catalog())


def test_lemond_pulls_an_onnx_model_without_clearing_it_first(npu):
    events = list(npu.download("Qwen3-4B-Hybrid"))
    assert events[-1] == {"event": "complete", "model": "Qwen3-4B-Hybrid", "percent": 100}
    # lemond's progress is relayed: Studio has no FastFlowLM manifest for these files.
    assert any(event.get("percent") == 40 for event in events)
    paths = [request["path"] for request in _requests(npu)]
    assert "/v1/delete" not in paths
    assert _by_id(npu)["Qwen3-4B-Hybrid"].downloaded


def test_the_first_onnx_load_installs_ryzenai_server_then_loads_with_lemonds_context(npu):
    list(npu.download("Qwen3-4B-Hybrid"))
    model = npu.load("Qwen3-4B-Hybrid", flm_args = "--pmode turbo")
    assert model.recipe == nb.ONNX_RECIPE
    requests = _requests(npu)
    installs = [r["body"] for r in requests if r["path"] == "/v1/install"]
    assert installs == [{"recipe": "ryzenai-llm", "backend": "npu", "stream": False}]
    loads = [r["body"] for r in requests if r["path"] == "/v1/load"]
    # Auto uses lemond's default context; FastFlowLM's args never reach it.
    assert loads == [{"model_name": "Qwen3-4B-Hybrid", "save_options": False}]
    assert npu.loaded_context_length == 4096
    resident = npu.resident()
    assert resident is not None and resident.flm_args is None
    assert resident.fitted_context_length is None
    upstream = npu.upstream()
    assert upstream.model == "Qwen3-4B-Hybrid"
    assert upstream.public_model == "lemonade:Qwen3-4B-Hybrid"
    assert upstream.supports_reasoning is True
    assert upstream.context_length == 4096
    assert npu.status()["state"] != "installing_onnx"


def test_the_npu_stays_ready_while_ryzenai_server_installs(npu, monkeypatch):
    from core.inference.lemonade_server import LemonadeServer

    list(npu.download("Qwen3-4B-Hybrid"))
    seen = []
    real = LemonadeServer.request

    def request(self, method, path, *args, **kwargs):
        if path == "/v1/install":
            seen.append(npu.status())
        return real(self, method, path, *args, **kwargs)

    monkeypatch.setattr(LemonadeServer, "request", request)
    npu.load("Qwen3-4B-Hybrid")
    assert [(s["state"], s["ready"]) for s in seen] == [("installing_onnx", True)]


def test_lemond_pulls_into_the_models_folder_set_after_startup(npu, tmp_path, monkeypatch):
    from utils import hf_cache_settings

    hub = tmp_path / "moved" / "hub"

    class _Paths:
        def child_env(self, base = None):
            return {**(base or {}), "HF_HUB_CACHE": str(hub)}

    monkeypatch.setattr(hf_cache_settings, "get_hf_cache_paths", lambda: _Paths())
    npu.catalog()
    seen = (npu.root / "cache" / "hf_hub_cache.txt").read_text(encoding = "utf-8")
    assert seen == str(hub)


def test_a_pinned_context_is_passed_and_held_to_a_reported_limit(npu):
    list(npu.download("Llama-3.2-1B-Instruct-NPU"))
    npu.load("Llama-3.2-1B-Instruct-NPU", 2048)
    loads = [r["body"] for r in _requests(npu) if r["path"] == "/v1/load"]
    assert loads[-1]["ctx_size"] == 2048
    assert npu.loaded_context_length == 2048
    limited = nb.NpuModel(
        id = "x",
        checkpoint = "amd/x-onnx-ryzenai-npu",
        size_gb = 1.0,
        downloaded = True,
        labels = ("chat",),
        max_context_length = 3072,
        recipe = nb.ONNX_RECIPE,
    )
    assert nb.LemonadeNpuBackend._context_for(limited, None, 8192) == (3072, None)
    assert nb.LemonadeNpuBackend._context_for(limited, None, None) == (None, None)


def test_a_failed_ryzenai_server_install_is_reported_and_loads_nothing(npu, monkeypatch):
    # The fake reads its env at start, so set both before the first request.
    monkeypatch.setenv("FAKE_LEMOND_DOWNLOADED", '["Qwen3-4B-Hybrid"]')
    monkeypatch.setenv("FAKE_LEMOND_ONNX_INSTALL_ERROR", "download of ryzenai-server.zip failed")
    with pytest.raises(nb.NpuError, match = "ryzenai-server.zip failed"):
        npu.load("Qwen3-4B-Hybrid")
    assert npu.resident() is None
    assert "/v1/load" not in [r["path"] for r in _requests(npu)]


def test_switching_from_an_onnx_model_to_fastflowlm_unloads_it(npu, monkeypatch):
    list(npu.download("Qwen3-4B-Hybrid"))
    list(npu.download("qwen3-0.6b-FLM"))
    npu.load("Qwen3-4B-Hybrid")
    npu.load("qwen3-0.6b-FLM", 4096)
    assert npu.loaded_model.id == "qwen3-0.6b-FLM"
    paths = [r["path"] for r in _requests(npu)]
    assert paths.count("/v1/unload") == 1
    flm_load = [r["body"] for r in _requests(npu) if r["path"] == "/v1/load"][-1]
    assert flm_load["ctx_size"] == 4096


def test_clearing_npu_models_deletes_onnx_downloads_too(npu):
    list(npu.download("Qwen3-4B-Hybrid"))
    deleted, errors = npu.delete_downloaded()
    assert errors == [] and deleted == 1
    deletes = [r["body"] for r in _requests(npu) if r["path"] == "/v1/delete"]
    assert deletes == [{"model_name": "Qwen3-4B-Hybrid"}]
    assert not _by_id(npu)["Qwen3-4B-Hybrid"].downloaded


def test_the_hugging_face_name_resolves_to_the_onnx_model(npu):
    path = npu.model_path_for_name(
        "amd/Qwen3-4B-awq-quant-onnx-ryzenai-1.7-hybrid", start_runtime = True
    )
    assert path == "lemonade:Qwen3-4B-Hybrid"
    assert (
        npu.model_path_for_name("Qwen3-4B-awq-quant-onnx-ryzenai-1.7-hybrid", start_runtime = True)
        == "lemonade:Qwen3-4B-Hybrid"
    )


@pytest.mark.parametrize(
    "name, expected",
    [
        ("amd/Qwen3-4B-awq-quant-onnx-ryzenai-1.7-hybrid", True),
        ("amd/Llama-3.2-1B-Instruct-onnx-ryzenai-npu", True),
        ("Qwen3-4B-awq-quant-onnx-ryzenai-1.7-hybrid", True),
        ("amd/Llama-3.2-1B-Instruct_rai_1.9.0_npu", True),
        ("Llama-3.2-1B-Instruct_rai_1.9.0_npu", True),
        ("someone/Llama-3.2-1B-Instruct_rai_1.9.0_npu", False),
        ("amd/Qwen2.5-0.5B-Instruct-quantized_int4-float16-cpu-onnx", False),
        ("someone/Qwen3-4B-onnx-ryzenai-1.7-hybrid", False),
        ("unsloth/Qwen3-4B-GGUF", False),
        ("FastFlowLM/Qwen3-4B-NPU2", True),
    ],
)
def test_which_onnx_names_are_tried_as_npu_names(name, expected, monkeypatch):
    monkeypatch.setattr(nb, "onnx_platform", lambda: True)
    assert nb.looks_like_npu_display_name(name) is expected


@pytest.mark.parametrize(
    "name",
    [
        "amd/Qwen3-4B-awq-quant-onnx-ryzenai-1.7-hybrid",
        "Qwen3-4B-awq-quant-onnx-ryzenai-1.7-hybrid",
        "amd/Llama-3.2-1B-Instruct_rai_1.9.0_npu",
        "Llama-3.2-1B-Instruct_rai_1.9.0_npu",
    ],
)
def test_onnx_names_are_not_npu_names_off_windows(name, monkeypatch):
    monkeypatch.setattr(nb, "onnx_platform", lambda: False)
    assert nb.looks_like_npu_display_name(name) is False


@pytest.mark.parametrize("name", ["my-model-hybrid", "Qwen3-4B-Hybrid", "llama-3-instruct-hybrid"])
def test_other_hybrid_names_stay_off_the_npu(name, monkeypatch):
    monkeypatch.setattr(nb, "onnx_platform", lambda: True)
    assert nb.looks_like_npu_display_name(name) is False


@pytest.mark.parametrize(
    "checkpoint, expected",
    [
        ("amd/Qwen3-8B-awq-quant-onnx-ryzenai-1.7-hybrid", "hybrid"),
        ("amd/Gemma-3-4b-it-mm-onnx-ryzenai-npu", "npu"),
        ("amd/Llama-3.2-1B-Instruct_rai_1.9.0_npu", "npu"),
        ("amd/Phi-3-mini-4k-instruct_int4_float16_onnx_cpu", None),
    ],
)
def test_onnx_execution(checkpoint, expected):
    assert nb.onnx_execution(checkpoint) == expected


def test_onnx_rows_offer_no_image_input(npu):
    rows = [
        {
            "id": "Gemma-3-4b-it-mm-NPU",
            "recipe": nb.ONNX_RECIPE,
            "checkpoint": "amd/Gemma-3-4b-it-mm-onnx-ryzenai-npu",
            "labels": ["chat", "vision"],
            "size": 4.0,
        }
    ]
    (model,) = npu._onnx_models(rows, None)
    assert model.labels == ("chat",) and not model.vision
    assert _by_id(npu)["gemma3-4b-FLM"].vision


def test_a_cancel_during_the_ryzenai_server_install_is_a_cancel(npu, monkeypatch):
    from core.inference.lemonade_server import LemonadeServer, LemonadeUnavailable

    list(npu.download("Qwen3-4B-Hybrid"))
    real = LemonadeServer.request

    def request(self, method, path, *args, **kwargs):
        if path == "/v1/install":
            npu._load_cancelled.set()
            raise LemonadeUnavailable("lemond stopped")
        return real(self, method, path, *args, **kwargs)

    monkeypatch.setattr(LemonadeServer, "request", request)
    with pytest.raises(nb.NpuLoadCancelled):
        npu.load("Qwen3-4B-Hybrid")


@pytest.mark.parametrize("recipe, always_on", [(nb.ONNX_RECIPE, True), (nb.FLM_RECIPE, False)])
def test_onnx_reasoning_is_always_on(recipe, always_on):
    from routes import inference as routes

    model = nb.NpuModel(
        id = "m",
        checkpoint = "amd/Qwen3-4B-awq-quant-onnx-ryzenai-1.7-hybrid",
        size_gb = 5.0,
        downloaded = True,
        labels = ("chat", "reasoning"),
        max_context_length = None,
        recipe = recipe,
    )
    resident = nb.NpuResident(
        model = model,
        context_length = 4096,
        requested_context_length = None,
        base_url = "http://127.0.0.1:1",
        api_key = "key",
    )
    response = routes._npu_load_response(resident, "loaded")
    assert response.supports_reasoning is True
    assert response.reasoning_always_on is always_on


def _server(tmp_path):
    from core.inference.lemonade_server import LemonadeServer
    root = tmp_path / "lemonade"
    return LemonadeServer(
        _FAKE, cache_dir = root / "cache", config_dir = root / "config", flm_model_dir = root / "flm"
    )


def test_windows_keeps_onnx_models_in_a_short_folder_and_moves_earlier_ones(tmp_path, monkeypatch):
    server = _server(tmp_path)
    old = tmp_path / "lemonade" / "cache" / "models"
    (old / "models--amd--x_rai_1.9.0_npu").mkdir(parents = True)
    monkeypatch.setattr("sys.platform", "linux")
    assert server._pick_models_dir() == old
    monkeypatch.setattr("sys.platform", "win32")
    assert server._pick_models_dir() == tmp_path / "oga"
    assert (tmp_path / "oga" / "models--amd--x_rai_1.9.0_npu").is_dir() and not old.exists()
    server._write_config()
    config = json.loads((tmp_path / "lemonade" / "config" / "config.json").read_text("utf-8"))
    assert config["models_dir"] == str(tmp_path / "oga")


def test_a_model_whose_paths_are_too_long_for_ryzenai_server_keeps_the_loaded_one(npu, monkeypatch):
    model_id = "Llama-3.2-1B-Instruct-NPU"
    list(npu.download(model_id))
    list(npu.download("Qwen3-1.7B-NPU"))
    npu.load(model_id)
    folder = npu._server.models_dir / "models--amd--Qwen3-1.7B_rai_1.9.0_npu"
    folder.mkdir(parents = True, exist_ok = True)
    file = folder / "model.onnx"
    file.write_text("x", encoding = "utf-8")
    # Undone before the fixture's teardown, which stops the server the platform's own way.
    with monkeypatch.context() as patch:
        patch.setattr("sys.platform", "win32")
        patch.setattr(nb, "_WINDOWS_PATH_LIMIT", len(str(file)) + 1)
        assert npu.loadable_model("Qwen3-1.7B-NPU").id == "Qwen3-1.7B-NPU"
        patch.setattr(nb, "_WINDOWS_PATH_LIMIT", len(str(file)))
        for refused in (npu.loadable_model, npu.load):
            with pytest.raises(nb.NpuError, match = "UNSLOTH_STUDIO_HOME"):
                refused("Qwen3-1.7B-NPU")
        assert npu.loaded_model.id == model_id
