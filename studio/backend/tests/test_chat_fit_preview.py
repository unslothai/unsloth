# SPDX-License-Identifier: AGPL-3.0-only

import asyncio

import pytest

from core.inference import gpu_residency
from models.inference import ChatFitPreviewRequest, EstimateMemoryResponse
from routes import inference
from utils import multi_model_settings
from utils.hardware import hardware


@pytest.mark.parametrize("mode, expected", [("fit", 8192), ("always", 8192), ("off", None)])
def test_chat_fit_prices_one_gpu_and_keeps_profile_preference(monkeypatch, mode, expected):
    mib = 1024**2
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: mode)
    monkeypatch.setattr(hardware, "get_parent_visible_gpu_ids", lambda: [2, 3])
    monkeypatch.setattr(gpu_residency, "chat_load_in_flight", lambda: False)
    monkeypatch.setattr(
        gpu_residency,
        "_free_mib_by_gpu",
        lambda: ({2: {"free_mib": 5000}, 3: {"free_mib": 10000}}, None),
    )
    monkeypatch.setattr(gpu_residency, "_media_records", lambda: {})

    async def estimate(request, *_args):
        assert request.gpu_layers == 999
        return EstimateMemoryResponse(
            available = True,
            layer_count = 20,
            n_ctx = request.n_ctx,
            n_parallel = request.n_parallel,
            cache_type_kv = request.cache_type_kv,
            total_bytes = 4400 * mib,
            gpu_bytes = 4400 * mib,
        )

    monkeypatch.setattr(inference, "estimate_memory", estimate)
    request = ChatFitPreviewRequest(
        model_path = "org/model",
        gguf_variant = "Q4_K_M",
        profiles = [
            {"gpu_id": 0, "n_ctx": 16384, "n_parallel": 2, "cache_type_kv": "f16"},
            {"gpu_id": 1, "n_ctx": 8192, "n_parallel": 2, "cache_type_kv": "q8_0"},
            {"gpu_id": 3, "n_ctx": 4096, "n_parallel": 2, "cache_type_kv": "q8_0"},
        ],
    )
    result = asyncio.run(inference.preview_chat_fit(request, None, "owner"))
    assert [row.verdict for row in result.candidates] == ["short", "fits", "unknown"]
    assert (result.recommended.n_ctx if result.recommended else None) == expected


def test_chat_fit_refuses_to_recommend_while_chat_is_loading(monkeypatch):
    monkeypatch.setattr(multi_model_settings, "get_multi_model_mode", lambda: "fit")
    monkeypatch.setattr(gpu_residency, "_free_mib_by_gpu", lambda: (None, "gpu_unknown"))
    monkeypatch.setattr(gpu_residency, "chat_load_in_flight", lambda: True)

    async def estimate(_request, *_args):
        return EstimateMemoryResponse(available = False, reason = "not_downloaded")

    monkeypatch.setattr(inference, "estimate_memory", estimate)
    request = ChatFitPreviewRequest(
        model_path = "org/model",
        gguf_variant = "Q4_K_M",
        profiles = [{"gpu_id": 0, "n_ctx": 4096, "n_parallel": 2, "cache_type_kv": "q8_0"}],
    )
    result = asyncio.run(inference.preview_chat_fit(request, None, "owner"))
    assert result.recommended is None
    assert result.candidates[0].reason == "chat_load_in_flight"
