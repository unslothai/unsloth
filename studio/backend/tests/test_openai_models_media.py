# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import routes.inference as inf  # noqa: E402
from auth.authentication import get_current_subject  # noqa: E402
from core.inference import local_model_resolver as resolver  # noqa: E402
from core.inference import media_model_index as mmi  # noqa: E402
from core.inference.media_model_index import MediaModelPick  # noqa: E402
from utils.api_errors import install_api_error_handlers  # noqa: E402
from core.inference import media_locality


class _Info:
    def __init__(
        self,
        id,
        display_name,
        model_id = None,
        path = None,
        task = None,
        is_gguf = True,
    ):
        self.id = id
        self.display_name = display_name
        self.model_id = model_id
        self.path = path or id
        self.task = task
        self.is_gguf = is_gguf


class _FakeLlama:
    is_loaded = False
    model_identifier = None
    context_length = None
    max_context_length = None
    native_context_length = None
    _is_audio = False
    _audio_type = None


class _FakeUnsloth:
    active_model_name = None
    models: dict = {}
    context_length = None
    max_seq_length = None


def _media_index(monkeypatch, picks_by_task):
    """Stand in for the media index the generation routes resolve against."""
    inf._MEDIA_PICK_CACHE.update(at = None, picks = {})
    monkeypatch.setattr(media_locality, "missing_download_bytes", lambda owner, pick: 0)
    monkeypatch.setattr(
        mmi,
        "available_media_model_ids",
        lambda task: sorted(p.model_id for p in picks_by_task.get(task, [])),
    )
    monkeypatch.setattr(
        mmi,
        "resolve_local_media_model",
        lambda name, *, task: next(
            (p for p in picks_by_task.get(task, []) if p.model_id == name), None
        ),
    )


def _catalog(
    monkeypatch,
    infos,
    resident = None,
    picks = None,
):
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: _FakeLlama())
    monkeypatch.setattr(inf, "get_inference_backend", lambda: _FakeUnsloth())

    async def _fake_catalog():
        return infos

    monkeypatch.setattr(inf, "_cached_local_catalog", _fake_catalog)
    monkeypatch.setattr(
        resolver,
        "local_servable_model",
        lambda info: (info.is_gguf, ("Q8_0",) if info.is_gguf else ()),
    )
    monkeypatch.setattr(inf, "_resolves_to_resident", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(inf, "_resident_media_status", lambda task: (resident or {}).get(task))
    monkeypatch.setattr(inf, "_stt_model_objects", lambda created, catalog_at = None: [])
    _media_index(monkeypatch, picks if picks is not None else _PICKS)


_INFOS = [
    _Info("/data/models/Qwen3-Q4.gguf", "Qwen3-Q4", task = "text-generation"),
    _Info(
        "models--unsloth--Z-Image-Turbo-GGUF",
        "Z-Image-Turbo",
        model_id = "unsloth/Z-Image-Turbo-GGUF",
        path = "/hf/models--unsloth--Z-Image-Turbo-GGUF/snapshots/abc",
        task = "text-to-image",
    ),
    _Info(
        "models--Lightricks--LTX-2",
        "LTX-2",
        model_id = "Lightricks/LTX-2",
        path = "/hf/models--Lightricks--LTX-2/snapshots/def",
        task = "text-to-video",
        is_gguf = False,
    ),
    _Info("/data/models/Unsupported.gguf", "Unsupported", task = "image-diffusion-unsupported"),
]


_PICKS = {
    "text-to-image": [
        MediaModelPick(
            "unsloth/Z-Image-Turbo-GGUF",
            "/hf/models--unsloth--Z-Image-Turbo-GGUF/snapshots/abc",
            "z-image-turbo-Q8_0.gguf",
            "gguf",
        )
    ],
    "text-to-video": [
        MediaModelPick("Lightricks/LTX-2", "/hf/models--Lightricks--LTX-2/snapshots/def")
    ],
}


def test_media_models_list_with_task_and_residency(monkeypatch):
    resident = {
        "text-to-image": {
            "loaded": True,
            "repo_id": "unsloth/z-image-turbo-gguf",
            "gguf_variant": "Q8_0",
            "model_kind": "gguf",
        }
    }
    _catalog(monkeypatch, _INFOS, resident)

    data = asyncio.run(inf._openai_catalog_objects())
    ids = {m["id"]: m for m in data}

    image = ids["unsloth/Z-Image-Turbo-GGUF"]
    assert image["task"] == "text-to-image" and image["loaded"] is True
    assert image["quant"] == "Q8_0" and image["display_name"] == "Z-Image-Turbo"
    assert image["object"] == "model" and image["owned_by"] == inf._OWNED_BY
    video = ids["Lightricks/LTX-2"]
    assert video["task"] == "text-to-video" and video["loaded"] is False
    assert "quant" not in video
    assert "Unsupported" not in ids
    assert "task" not in ids["Qwen3-Q4"] and ids["Qwen3-Q4"]["quant"] == "Q8_0"
    assert [m["id"] for m in data].count("unsloth/Z-Image-Turbo-GGUF") == 1
    blob = json.dumps(data)
    assert "/hf/" not in blob and "/data/" not in blob


def test_media_models_report_the_on_disk_quant_when_not_loaded(monkeypatch):
    _catalog(monkeypatch, _INFOS)
    ids = {m["id"]: m for m in asyncio.run(inf._openai_catalog_objects())}
    assert ids["unsloth/Z-Image-Turbo-GGUF"]["loaded"] is False
    assert ids["unsloth/Z-Image-Turbo-GGUF"]["quant"] == "Q8_0"


def test_resident_media_model_matches_by_path(monkeypatch):
    resident = {
        "text-to-video": {"loaded": True, "repo_id": "/hf/models--Lightricks--LTX-2/snapshots/def"}
    }
    _catalog(monkeypatch, _INFOS, resident)
    ids = {m["id"]: m for m in asyncio.run(inf._openai_catalog_objects())}
    assert ids["Lightricks/LTX-2"]["loaded"] is True
    assert sum(1 for m in ids.values() if m.get("task") == "text-to-video") == 1


def test_a_resident_sibling_quant_is_not_reported_as_the_indexed_build(monkeypatch):
    """Same repo, different weights: the indexed build is Q8_0 and Q4_K_M is resident."""
    resident = {
        "text-to-image": {
            "loaded": True,
            "repo_id": "unsloth/z-image-turbo-gguf",
            "gguf_variant": "Q4_K_M",
            "model_kind": "gguf",
        }
    }
    _catalog(monkeypatch, _INFOS, resident)
    ids = {m["id"]: m for m in asyncio.run(inf._openai_catalog_objects())}
    assert ids["unsloth/Z-Image-Turbo-GGUF"]["loaded"] is False
    assert ids["unsloth/Z-Image-Turbo-GGUF"]["quant"] == "Q8_0"


def test_ambiguous_same_token_media_builds_are_not_both_loaded(monkeypatch):
    picks = {
        "text-to-image": [
            MediaModelPick(
                "image-a",
                "/srv/models",
                "image-a-IQ4_XS-3.53bpw.gguf",
                "gguf",
                ambiguous = True,
            ),
            MediaModelPick(
                "image-b",
                "/srv/models",
                "image-b-IQ4_XS-3.97bpw.gguf",
                "gguf",
                ambiguous = True,
            ),
        ]
    }
    resident = {
        "text-to-image": {
            "loaded": True,
            "repo_id": "/srv/models",
            "gguf_variant": "IQ4_XS",
            "model_kind": "gguf",
        }
    }
    _catalog(monkeypatch, [], resident, picks = picks)

    models = asyncio.run(inf._openai_catalog_objects())
    assert {model["id"]: model["loaded"] for model in models} == {
        "image-a": False,
        "image-b": False,
    }


def test_a_standalone_gguf_resident_is_matched_by_its_load_directory(monkeypatch):
    """A standalone GGUF is resident under its parent directory, so match by load path or it shows twice."""
    pick = MediaModelPick("z-image", "/srv/models", "z-image-Q4_K_M.gguf", "gguf")
    resident = {
        "text-to-image": {
            "loaded": True,
            "repo_id": "/srv/models",
            "gguf_variant": "Q4_K_M",
            "dtype": "gguf",
            "model_kind": "gguf",
        }
    }
    _catalog(monkeypatch, [], resident, picks = {"text-to-image": [pick]})
    data = asyncio.run(inf._openai_catalog_objects())
    assert [m["id"] for m in data] == ["z-image"]
    assert data[0]["loaded"] is True and data[0]["quant"] == "Q4_K_M"
    assert "/srv/" not in json.dumps(data)


def test_media_index_keeps_same_quant_custom_builds(tmp_path, monkeypatch):
    names = ["alpha-Q4_K_M.gguf", "beta-Q4_K_M.gguf"]
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    info = _Info("local-image", "Local Image", path = str(tmp_path), task = "text-to-image")
    monkeypatch.setattr(mmi, "_loader_can_open", lambda *_args: True)

    picks = {}
    assert mmi._add_gguf_picks(picks, info, (info.id,), tmp_path, tmp_path)

    assert picks["local-image:q4_k_m"].gguf_filename == names[0]
    assert picks["local-image:beta-q4_k_m"].gguf_filename == names[1]

    marked = mmi._mark_ambiguous_builds(picks)
    beta = marked["local-image:beta-q4_k_m"]
    assert beta.ambiguous
    assert mmi.satisfied_by(
        {
            "loaded": True,
            "repo_id": str(tmp_path),
            "gguf_variant": "Q4_K_M",
            "gguf_filename": names[1],
            "model_kind": "gguf",
        },
        "local-image:beta-q4_k_m",
        beta,
    )


def test_media_index_keeps_the_legacy_fallback_quant_alias(tmp_path, monkeypatch):
    filename = "flux1-dev-fp16.gguf"
    (tmp_path / filename).write_bytes(b"x")
    info = _Info("local-image", "Local Image", path = str(tmp_path), task = "text-to-image")
    monkeypatch.setattr(mmi, "_loader_can_open", lambda *_args: True)

    picks = {}
    assert mmi._add_gguf_picks(picks, info, (info.id,), tmp_path, tmp_path)

    assert picks["local-image:flux1-dev-fp16"].gguf_filename == filename
    assert picks["local-image:fp16"].gguf_filename == filename


def test_legacy_media_alias_does_not_replace_a_current_exact_key(tmp_path, monkeypatch):
    legacy = "flux1-dev-fp16.gguf"
    exact = "fp16.gguf"
    for filename in (legacy, exact):
        (tmp_path / filename).write_bytes(b"x")
    info = _Info("local-image", "Local Image", path = str(tmp_path), task = "text-to-image")
    monkeypatch.setattr(mmi, "_loader_can_open", lambda *_args: True)

    picks = {}
    assert mmi._add_gguf_picks(picks, info, (info.id,), tmp_path, tmp_path)

    assert picks["local-image:flux1-dev-fp16"].gguf_filename == legacy
    assert picks["local-image:fp16"].gguf_filename == exact


def test_media_bare_id_matches_variantless_local_file_ranking(tmp_path, monkeypatch):
    alpha = "alpha-Q4_K_M.gguf"
    beta = "beta-Q4_K_M-00001-of-00002.gguf"
    (tmp_path / alpha).write_bytes(b"x" * 100)
    (tmp_path / beta).write_bytes(b"x" * 60)
    (tmp_path / "beta-Q4_K_M-00002-of-00002.gguf").write_bytes(b"x" * 60)
    info = _Info("local-image", "Local Image", path = str(tmp_path), task = "text-to-image")
    monkeypatch.setattr(mmi, "_loader_can_open", lambda *_args: True)

    picks = {}
    assert mmi._add_gguf_picks(picks, info, (info.id,), tmp_path, tmp_path)

    assert picks["local-image"].gguf_filename == alpha


def test_a_larger_sibling_build_does_not_override_the_preferred_media_quant(tmp_path, monkeypatch):
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"x" * 50)
    (tmp_path / "alpha-F16.gguf").write_bytes(b"x" * 100)
    (tmp_path / "beta-F16.gguf").write_bytes(b"x" * 120)
    info = _Info("local-image", "Local Image", path = str(tmp_path), task = "text-to-image")
    monkeypatch.setattr(mmi, "_loader_can_open", lambda *_args: True)

    picks = {}
    assert mmi._add_gguf_picks(picks, info, (info.id,), tmp_path, tmp_path)

    assert picks["local-image"].gguf_filename == "model-Q4_K_M.gguf"


def test_a_media_build_stem_survives_its_sibling_removal(tmp_path, monkeypatch):
    (tmp_path / "alpha-Q4_K_M.gguf").write_bytes(b"x" * 100)
    (tmp_path / "beta-Q4_K_M.gguf").write_bytes(b"x" * 90)
    info = _Info("local-image", "Local Image", path = str(tmp_path), task = "text-to-image")
    monkeypatch.setattr(mmi, "_loader_can_open", lambda *_args: True)
    picks = {}
    assert mmi._add_gguf_picks(picks, info, (info.id,), tmp_path, tmp_path)
    assert picks["local-image:beta-q4_k_m"].gguf_filename == "beta-Q4_K_M.gguf"

    (tmp_path / "alpha-Q4_K_M.gguf").unlink()
    picks = {}
    assert mmi._add_gguf_picks(picks, info, (info.id,), tmp_path, tmp_path)

    assert picks["local-image:beta-q4_k_m"].gguf_filename == "beta-Q4_K_M.gguf"


def test_quant_directory_siblings_share_the_media_default_scope(tmp_path, monkeypatch):
    quant_dir = tmp_path / "Q4_K_M"
    quant_dir.mkdir()
    alpha = "Q4_K_M/alpha-Q4_K_M.gguf"
    beta = "Q4_K_M/beta-Q4_K_M.gguf"
    (tmp_path / alpha).write_bytes(b"x" * 100)
    (tmp_path / beta).write_bytes(b"x" * 120)
    info = _Info("local-image", "Local Image", path = str(tmp_path), task = "text-to-image")
    monkeypatch.setattr(mmi, "_loader_can_open", lambda *_args: True)
    monkeypatch.setattr(
        "utils.models.model_config.detect_gguf_model", lambda *_args: str(tmp_path / beta)
    )

    picks = {}
    assert mmi._add_gguf_picks(picks, info, (info.id,), tmp_path, tmp_path)

    assert picks["local-image"].gguf_filename == beta


def test_edit_only_checkpoints_are_not_offered_for_text_to_image(monkeypatch):
    """Edit-only checkpoints are tagged text-to-image but have no txt2img workflow, so the switch
    and /v1/images/generations refuse them."""
    edit = MediaModelPick("org/qwen-image-edit", "/hf/edit")
    plain = MediaModelPick("org/plain-image", "/hf/plain")
    monkeypatch.setattr(
        media_locality, "is_edit_only", lambda pick: pick.model_id == "org/qwen-image-edit"
    )
    _catalog(monkeypatch, [], picks = {"text-to-image": [edit, plain]})
    ids = [m["id"] for m in asyncio.run(inf._openai_catalog_objects())]
    assert ids == ["org/plain-image"]


def test_the_media_scan_is_reused_across_requests_in_one_catalog_window(monkeypatch):
    """Each media index runs its own collect_local_models walk on a short TTL, so
    resolving them per request made a cached /v1/models pay two extra full scans."""
    calls = []

    def _ids(task):
        calls.append(task)
        return []

    monkeypatch.setattr(mmi, "available_media_model_ids", _ids)
    monkeypatch.setattr(mmi, "resolve_local_media_model", lambda name, *, task: None)
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: _FakeLlama())
    monkeypatch.setattr(inf, "get_inference_backend", lambda: _FakeUnsloth())
    monkeypatch.setattr(inf, "_resident_media_status", lambda task: None)
    monkeypatch.setattr(inf, "_stt_model_objects", lambda created, catalog_at = None: [])
    inf._MEDIA_PICK_CACHE.update(at = None, picks = {})

    async def _cat():
        return []

    monkeypatch.setattr(inf, "_cached_local_catalog", _cat)
    monkeypatch.setattr(inf, "_CATALOG_CACHE", {"at": 1234.0, "models": []})

    for _ in range(3):
        asyncio.run(inf._openai_catalog_objects())
    assert calls == list(inf._MEDIA_MODEL_TASKS), calls

    inf._CATALOG_CACHE["at"] = 5678.0
    asyncio.run(inf._openai_catalog_objects())
    assert calls == list(inf._MEDIA_MODEL_TASKS) * 2, calls


def test_concurrent_media_requests_share_one_catalog_rebuild(monkeypatch):
    calls = []
    ready = threading.Barrier(2)

    def _ids(task):
        calls.append(task)
        time.sleep(0.02)
        return []

    monkeypatch.setattr(mmi, "available_media_model_ids", _ids)
    monkeypatch.setattr(mmi, "resolve_local_media_model", lambda name, *, task: None)
    inf._MEDIA_PICK_CACHE.update(at = None, picks = {})

    def _build():
        ready.wait()
        return inf._validated_media_picks(1234.0)

    with ThreadPoolExecutor(max_workers = 2) as pool:
        results = [future.result() for future in (pool.submit(_build), pool.submit(_build))]

    assert results == [{task: [] for task in inf._MEDIA_MODEL_TASKS}] * 2
    assert calls == list(inf._MEDIA_MODEL_TASKS)


def test_only_ids_the_media_resolver_accepts_are_listed(monkeypatch):
    """Only ids the media resolver accepts may be listed, or the route answers model_not_found."""
    resident = {
        "text-to-image": {
            "loaded": True,
            "repo_id": "/srv/models/half-pulled",
            "gguf_variant": "Q4_K_M",
        }
    }
    _catalog(monkeypatch, _INFOS, resident, picks = {})
    data = asyncio.run(inf._openai_catalog_objects())
    assert [m for m in data if m.get("task") in ("text-to-image", "text-to-video")] == []
    assert "half-pulled" not in json.dumps(data)


def test_media_model_with_missing_companions_is_not_advertised(monkeypatch):
    image = _PICKS["text-to-image"][0]
    _catalog(monkeypatch, _INFOS, picks = {"text-to-image": [image]})
    monkeypatch.setattr(
        media_locality,
        "missing_download_bytes",
        lambda owner, pick: 9_000 if pick is image else 0,
    )
    inf._MEDIA_PICK_CACHE.update(at = None, picks = {})

    data = asyncio.run(inf._openai_catalog_objects())
    assert [model for model in data if model.get("task") == "text-to-image"] == []


def test_loaded_non_gguf_media_stays_listed_when_discovery_misses_it(monkeypatch):
    from core.inference.gpu_arbiter import DIFFUSION
    from core.inference.media_auto_switch import resident_answers_media_request

    resident = {
        "text-to-image": {
            "loaded": True,
            "repo_id": "black-forest-labs/FLUX.1-dev",
            "model_kind": "pipeline",
        }
    }
    _catalog(monkeypatch, [], resident, picks = {})
    (model,) = asyncio.run(inf._openai_catalog_objects())
    assert model["id"] == "black-forest-labs/FLUX.1-dev"
    assert model["task"] == "text-to-image" and model["loaded"] is True
    assert resident_answers_media_request(resident["text-to-image"], model["id"], owner = DIFFUSION)


def test_edit_only_resident_missing_from_discovery_is_not_advertised(monkeypatch):
    resident = {
        "text-to-image": {
            "loaded": True,
            "repo_id": "org/qwen-image-edit",
            "model_kind": "pipeline",
            "workflows": ["edit"],
        }
    }
    _catalog(monkeypatch, [], resident, picks = {})
    assert asyncio.run(inf._openai_catalog_objects()) == []


def _stt(
    monkeypatch,
    *,
    whisper = True,
    mtmd = True,
    downloaded = ("small",),
    mtmd_downloaded = (),
    whisper_loaded = None,
    mtmd_loaded = None,
):
    from core.inference import stt_ggml_sidecar, stt_mtmd_sidecar, stt_sidecar

    monkeypatch.setattr(stt_ggml_sidecar, "is_available", lambda: False)
    monkeypatch.setattr(stt_sidecar, "is_available", lambda model = None: whisper)
    monkeypatch.setattr(stt_mtmd_sidecar, "is_available", lambda: mtmd)
    monkeypatch.setattr(stt_sidecar, "is_model_downloaded", lambda m: m in downloaded)
    monkeypatch.setattr(stt_mtmd_sidecar, "is_model_downloaded", lambda m: m in mtmd_downloaded)
    monkeypatch.setattr(
        stt_sidecar, "get_stt_sidecar", lambda: SimpleNamespace(loaded_model = whisper_loaded)
    )
    monkeypatch.setattr(
        stt_mtmd_sidecar, "get_mtmd_stt_sidecar", lambda: SimpleNamespace(loaded_model = mtmd_loaded)
    )
    monkeypatch.setattr(inf, "_downloaded_custom_stt_ids", lambda catalog_at: ())


def test_stt_models_list_downloaded_and_loaded(monkeypatch):
    _stt(
        monkeypatch,
        downloaded = ("small",),
        mtmd_downloaded = ("qwen3-asr-0.6b",),
        whisper_loaded = "org/whisper-custom",
    )
    objects = inf._stt_model_objects(7)
    assert [(o["id"], o["loaded"]) for o in objects] == [
        ("unsloth/whisper-small", False),
        ("qwen3-asr-0.6b", False),
        ("org/whisper-custom", True),
    ]
    assert all(o["task"] == "automatic-speech-recognition" and o["created"] == 7 for o in objects)
    assert {o["id"]: o.get("quant") for o in objects} == {
        "unsloth/whisper-small": None,
        "qwen3-asr-0.6b": "Q8_0",
        "org/whisper-custom": None,
    }


def test_stt_rows_name_their_workflows(monkeypatch):
    _stt(
        monkeypatch,
        downloaded = ("small", "large-v3-turbo"),
        mtmd_downloaded = ("qwen3-asr-0.6b",),
        whisper_loaded = "org/whisper-custom",
    )
    assert {o["id"]: o["audio_workflows"] for o in inf._stt_model_objects(7)} == {
        "unsloth/whisper-small": ["transcribe", "translate"],
        "unsloth/whisper-large-v3-turbo": ["transcribe"],
        "qwen3-asr-0.6b": ["transcribe"],
        "org/whisper-custom": ["transcribe"],
    }


def test_curated_stt_alias_reports_canonical_loaded_id(monkeypatch):
    _stt(monkeypatch, downloaded = ("small",), whisper_loaded = "small")
    assert [(o["id"], o["loaded"]) for o in inf._stt_model_objects(7)] == [
        ("unsloth/whisper-small", True)
    ]


def test_downloaded_custom_whisper_model_remains_listed_after_unload(monkeypatch):
    _stt(monkeypatch, downloaded = ())
    monkeypatch.setattr(
        inf, "_downloaded_custom_stt_ids", lambda catalog_at: ("org/whisper-custom",)
    )
    assert [(o["id"], o["loaded"]) for o in inf._stt_model_objects(7, 12.0)] == [
        ("org/whisper-custom", False)
    ]


def test_custom_stt_scan_keeps_only_complete_servable_whisper_repos(monkeypatch):
    from core.inference import stt_sidecar
    from hub.services.models import cache_inventory

    calls = []
    rows = [
        {"repo_id": "org/whisper-ready", "task": "automatic-speech-recognition"},
        {
            "repo_id": "org/whisper-partial",
            "task": "automatic-speech-recognition",
            "partial": True,
        },
        {"repo_id": "org/qwen-asr", "task": "automatic-speech-recognition"},
        {"repo_id": "org/chat", "task": "text-generation"},
    ]
    monkeypatch.setattr(
        cache_inventory,
        "_scan_cached_models",
        lambda: calls.append(True) or rows,
    )
    monkeypatch.setattr(
        stt_sidecar,
        "is_model_downloaded",
        lambda model_id: model_id == "org/whisper-ready",
    )
    inf._CUSTOM_STT_CACHE.update(at = None, ids = ())

    assert inf._downloaded_custom_stt_ids(22.0) == ("org/whisper-ready",)
    assert inf._downloaded_custom_stt_ids(22.0) == ("org/whisper-ready",)
    assert len(calls) == 1


def test_concurrent_custom_stt_requests_share_one_inventory_scan(monkeypatch):
    from hub.services.models import cache_inventory

    calls = []
    ready = threading.Barrier(2)

    def _scan():
        calls.append(True)
        time.sleep(0.02)
        return []

    monkeypatch.setattr(cache_inventory, "_scan_cached_models", _scan)
    inf._CUSTOM_STT_CACHE.update(at = None, ids = ())

    def _build():
        ready.wait()
        return inf._downloaded_custom_stt_ids(1234.0)

    with ThreadPoolExecutor(max_workers = 2) as pool:
        results = [future.result() for future in (pool.submit(_build), pool.submit(_build))]

    assert results == [(), ()]
    assert calls == [True]


@pytest.mark.parametrize("whisper", [True, False])
def test_a_whisper_id_cached_only_for_whisper_cpp_is_advertised(monkeypatch, whisper):
    """/v1/audio/transcriptions serves the whisper.cpp copy, with or without Transformers."""
    from core.inference import stt_ggml_sidecar

    _stt(monkeypatch, whisper = whisper, downloaded = ())
    monkeypatch.setattr(stt_ggml_sidecar, "is_available", lambda: True)
    monkeypatch.setattr(
        stt_ggml_sidecar,
        "_cached_model_path",
        lambda m: "/x" if m in ("small", "large-v3-turbo") else None,
    )
    monkeypatch.setattr(
        stt_ggml_sidecar,
        "get_ggml_stt_sidecar",
        lambda: SimpleNamespace(loaded_model = "large-v3-turbo"),
    )
    assert [(o["id"], o["loaded"]) for o in inf._stt_model_objects(3)] == [
        ("unsloth/whisper-small", False),
        ("unsloth/whisper-large-v3-turbo", True),
    ]
    monkeypatch.setattr(stt_ggml_sidecar, "is_available", lambda: False)
    assert inf._stt_model_objects(3) == []


def test_whisper_rows_need_the_transformers_runtime(monkeypatch):
    """WhisperSttSidecar.load() calls ensure_stt_available(), which the route maps to 501."""
    _stt(monkeypatch, whisper = False, downloaded = ("small", "tiny"))
    assert inf._stt_model_objects(3) == []
    _stt(monkeypatch, whisper = True, downloaded = ("small", "tiny"))
    assert [o["id"] for o in inf._stt_model_objects(3)] == [
        "unsloth/whisper-tiny",
        "unsloth/whisper-small",
    ]


def test_mlx_stt_rows_are_listed_without_the_whisper_runtime(monkeypatch):
    from core.inference import stt_mlx, stt_sidecar

    mlx_repo = "org/qwen-asr"
    _stt(monkeypatch, whisper = False, downloaded = ("small",), whisper_loaded = mlx_repo)
    monkeypatch.setattr(stt_mlx, "mlx_stt_available", lambda: True)
    monkeypatch.setattr(stt_sidecar, "is_available", lambda model = None: model == mlx_repo)
    monkeypatch.setattr(
        inf, "_downloaded_custom_stt_ids", lambda at: (mlx_repo, "org/whisper-custom")
    )
    rows = inf._stt_model_objects(1)
    assert [(row["id"], row["loaded"], row["audio_workflows"]) for row in rows] == [
        (mlx_repo, True, ["transcribe"])
    ]


def test_mtmd_models_are_hidden_when_their_runtime_is_missing(monkeypatch):
    """Qwen3-ASR runs only on llama-server; without it, /v1/audio/transcriptions returns 501."""
    _stt(
        monkeypatch,
        mtmd = False,
        downloaded = ("small",),
        mtmd_downloaded = ("qwen3-asr-0.6b", "qwen3-asr-1.7b"),
    )
    assert [o["id"] for o in inf._stt_model_objects(3)] == ["unsloth/whisper-small"]

    _stt(
        monkeypatch,
        mtmd = True,
        downloaded = ("small",),
        mtmd_downloaded = ("qwen3-asr-0.6b", "qwen3-asr-1.7b"),
    )
    assert [o["id"] for o in inf._stt_model_objects(3)] == [
        "unsloth/whisper-small",
        "qwen3-asr-0.6b",
        "qwen3-asr-1.7b",
    ]


def test_stt_probe_failure_hides_nothing_else(monkeypatch):
    from core.inference import stt_sidecar

    def _boom():
        raise RuntimeError("no sidecar")

    monkeypatch.setattr(stt_sidecar, "get_stt_sidecar", _boom)
    assert inf._stt_model_objects(1) == []


def test_stt_models_join_the_catalog(monkeypatch):
    _catalog(
        monkeypatch,
        [_Info("/data/models/small.gguf", "small", task = "text-generation")],
    )
    monkeypatch.setattr(
        inf,
        "_stt_model_objects",
        lambda created, catalog_at = None: [
            {
                "id": "unsloth/whisper-small",
                "object": "model",
                "created": created,
                "owned_by": inf._OWNED_BY,
                "task": "automatic-speech-recognition",
                "loaded": False,
            }
        ],
    )
    ids = {m["id"]: m for m in asyncio.run(inf._openai_catalog_objects())}
    assert ids["unsloth/whisper-small"]["task"] == "automatic-speech-recognition"
    assert "task" not in ids["small"]


def test_stt_gguf_repository_is_not_advertised_as_chat(monkeypatch):
    repo = _Info(
        "models--unslothai--Qwen3-ASR-0.6B-GGUF",
        "Qwen3-ASR-0.6B-GGUF",
        model_id = "unslothai/Qwen3-ASR-0.6B-GGUF",
        task = "automatic-speech-recognition",
    )
    _catalog(monkeypatch, [repo], picks = {})
    monkeypatch.setattr(
        inf,
        "_stt_model_objects",
        lambda created, catalog_at = None: [
            {
                "id": "qwen3-asr-0.6b",
                "object": "model",
                "created": created,
                "owned_by": inf._OWNED_BY,
                "task": "automatic-speech-recognition",
                "loaded": False,
            }
        ],
    )

    ids = {model["id"]: model for model in asyncio.run(inf._openai_catalog_objects())}
    assert "unslothai/Qwen3-ASR-0.6B-GGUF" not in ids
    assert ids["qwen3-asr-0.6b"]["task"] == "automatic-speech-recognition"


def test_loaded_tts_model_is_tagged(monkeypatch):
    class _Tts(_FakeLlama):
        is_loaded = True
        model_identifier = "/srv/models/orpheus-3b-Q4.gguf"
        _is_audio = True
        _audio_type = "snac"

    class _Chat(_FakeLlama):
        is_loaded = True
        model_identifier = "/srv/models/qwen3-Q4.gguf"

    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: _Tts())
    monkeypatch.setattr(inf, "get_inference_backend", lambda: _FakeUnsloth())
    (entry,) = inf._openai_model_objects()
    assert entry["id"] == "orpheus-3b-Q4" and entry["task"] == "text-to-speech"
    assert entry["audio_workflows"] == ["speak"]

    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: _Chat())
    (entry,) = inf._openai_model_objects()
    assert entry["id"] == "qwen3-Q4" and "task" not in entry
    assert "audio_workflows" not in entry


@pytest.mark.parametrize(
    ("info", "task", "workflows"),
    [
        (
            {"audio_type": "audiocpp_tts", "audio_workflows": ["speak", "clone"]},
            "text-to-speech",
            ["speak", "clone"],
        ),
        (
            {"audio_type": "audiocpp_music", "audio_workflows": ["music"]},
            "text-to-speech",
            ["music"],
        ),
        # Listed with no task, a resident separation model looked like a chat model.
        (
            {"audio_type": "audiocpp_sep", "audio_workflows": ["separate"]},
            "audio-to-audio",
            ["separate"],
        ),
        ({"audio_type": "csm"}, "text-to-speech", ["speak"]),
    ],
)
def test_resident_audio_models_carry_task_and_workflows(monkeypatch, info, task, workflows):
    unsloth = type(
        "_Audio",
        (_FakeUnsloth,),
        {"active_model_name": "org/audio", "models": {"org/audio": {"is_audio": True, **info}}},
    )
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: _FakeLlama())
    monkeypatch.setattr(inf, "get_inference_backend", lambda: unsloth())
    (entry,) = inf._openai_model_objects()
    assert entry["task"] == task
    assert entry["audio_workflows"] == workflows


def test_audio_input_models_are_not_tagged_text_to_speech(monkeypatch):
    """Only what /v1/audio/speech can serve gets the text-to-speech tag; whisper and csm must not."""
    monkeypatch.setattr(inf, "get_inference_backend", lambda: _FakeUnsloth())
    for audio_type in ("whisper", "audio_vlm", "csm"):
        gguf = type(
            "_Gguf",
            (_FakeLlama,),
            {
                "is_loaded": True,
                "model_identifier": f"/srv/models/{audio_type}-Q4.gguf",
                "_is_audio": False,
                "_audio_type": audio_type,
            },
        )
        monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda gguf = gguf: gguf())
        (entry,) = inf._openai_model_objects()
        assert "task" not in entry, f"{audio_type} advertised as {entry.get('task')}"

    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: _FakeLlama())
    for audio_type, is_audio in (("audio_vlm", False), ("whisper", True)):
        unsloth = type(
            "_Unsloth",
            (_FakeUnsloth,),
            {
                "active_model_name": f"org/{audio_type}-model",
                "models": {
                    f"org/{audio_type}-model": {"is_audio": is_audio, "audio_type": audio_type}
                },
            },
        )
        monkeypatch.setattr(inf, "get_inference_backend", lambda unsloth = unsloth: unsloth())
        (entry,) = inf._openai_model_objects()
        assert "task" not in entry, f"{audio_type} advertised as {entry.get('task')}"

    unsloth = type(
        "_Tts",
        (_FakeUnsloth,),
        {
            "active_model_name": "unsloth/csm-1b",
            "models": {"unsloth/csm-1b": {"is_audio": True, "audio_type": "csm"}},
        },
    )
    monkeypatch.setattr(inf, "get_inference_backend", lambda: unsloth())
    (entry,) = inf._openai_model_objects()
    assert entry["task"] == "text-to-speech"

    unsloth.models["unsloth/csm-1b"]["is_mlx"] = True
    (entry,) = inf._openai_model_objects()
    assert "task" not in entry


def test_a_dedicated_separation_repo_keeps_its_task_and_workflows(monkeypatch):
    repo = _Info(
        "models--someone--htdemucs-GGUF",
        "htdemucs-GGUF",
        model_id = "someone/htdemucs-GGUF",
        task = "audio-to-audio",
    )
    _catalog(monkeypatch, [repo], picks = {})
    monkeypatch.setattr(
        inf,
        "_audio_cpp_speech_model_objects",
        lambda created: [
            {
                "id": "someone/htdemucs-GGUF",
                "object": "model",
                "created": created,
                "owned_by": inf._OWNED_BY,
                "task": "audio-to-audio",
                "loaded": False,
                "audio_workflows": ["separate"],
            }
        ],
    )

    ids = {model["id"]: model for model in asyncio.run(inf._openai_catalog_objects())}
    assert ids["someone/htdemucs-GGUF"]["task"] == "audio-to-audio"
    assert ids["someone/htdemucs-GGUF"]["audio_workflows"] == ["separate"]


def test_downloaded_tts_model_is_not_advertised_without_switch_support(monkeypatch):
    tts = _Info(
        "models--unsloth--csm-1b",
        "csm-1b",
        model_id = "unsloth/csm-1b",
        task = "text-to-speech",
        is_gguf = False,
    )
    _catalog(monkeypatch, [tts], picks = {})
    assert asyncio.run(inf._openai_catalog_objects()) == []


def test_resident_media_status(monkeypatch):
    import core.inference.media_keepwarm as mk

    monkeypatch.setattr(mk, "engine_if_imported", lambda owner: None)
    assert inf._resident_media_status("text-to-image") is None
    monkeypatch.setattr(
        mk, "engine_if_imported", lambda owner: SimpleNamespace(status = lambda: {"loaded": False})
    )
    assert inf._resident_media_status("text-to-video") is None
    loaded = {"loaded": True, "repo_id": "unsloth/LTX-2.3-GGUF"}
    monkeypatch.setattr(
        mk, "engine_if_imported", lambda owner: SimpleNamespace(status = lambda: loaded)
    )
    assert inf._resident_media_status("text-to-video") == loaded

    def _boom():
        raise RuntimeError("cuda")

    monkeypatch.setattr(mk, "engine_if_imported", lambda owner: SimpleNamespace(status = _boom))
    assert inf._resident_media_status("text-to-image") is None


def test_engine_if_imported_stays_out_of_torch(monkeypatch):
    import core.inference.media_keepwarm as mk
    from core.inference.gpu_arbiter import DIFFUSION, VIDEO

    for name in (
        "core.inference.diffusion",
        "core.inference.sd_cpp_backend",
        "core.inference.video",
    ):
        monkeypatch.delitem(sys.modules, name, raising = False)
    assert mk.engine_if_imported(DIFFUSION) is None
    assert mk.engine_if_imported(VIDEO) is None


def test_classified_catalog_tags_task(monkeypatch):
    from hub.services.models import catalog_classification

    class _Model(BaseModel):
        id: str
        task: Optional[str] = None
        audio_type: Optional[str] = None

    monkeypatch.setattr(
        catalog_classification,
        "_local_model_classification",
        lambda model: ("text-to-speech", "csm"),
    )
    plain = object()
    tagged, kept, passthrough = inf._classified_catalog(
        [_Model(id = "a"), _Model(id = "b", task = "text-generation"), plain]
    )
    assert tagged.task == "text-to-speech" and tagged.audio_type == "csm"
    assert kept.task == "text-generation"
    assert passthrough is plain


def test_retrieve_and_list_media_models_over_http(monkeypatch):
    _catalog(monkeypatch, _INFOS)
    app = FastAPI()
    install_api_error_handlers(app)
    app.include_router(inf.router, prefix = "/v1")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    client = TestClient(app)

    listing = client.get("/v1/models").json()
    assert listing["object"] == "list"
    assert {m["id"]: m.get("task") for m in listing["data"]} == {
        "Qwen3-Q4": None,
        "unsloth/Z-Image-Turbo-GGUF": "text-to-image",
        "Lightricks/LTX-2": "text-to-video",
    }
    model = client.get("/v1/models/unsloth/Z-Image-Turbo-GGUF").json()
    assert model["task"] == "text-to-image" and model["loaded"] is False
    assert client.get("/v1/models/nope/missing").status_code == 404
