# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Scan and load routes are faked, so the switch's ordering runs without torch, weights or a GPU."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import time
import types
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import core.inference.gpu_arbiter as arb
import core.inference.media_auto_switch as mas
import core.inference.media_keepwarm as mk
import core.inference.media_locality as locality
import core.inference.media_model_index as index
import core.inference.media_switch_backends as backends
import core.inference.media_switch_errors as errors
import routes.models as models_route
import utils.openai_auto_switch_settings as settings
from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference.openai_auto_download import preferred_quant
from utils.api_errors import install_api_error_handlers
from routes.video import router as video_router
import core.inference.diffusion as diffusion_module
import core.inference.diffusion_families as families
import core.inference.llama_keepwarm as chat
import core.inference.media_keepwarm as keepwarm
import core.inference.video as video_module


def _a_real_video_family(name = "wan2.2-ti2v-5b"):
    """A real VideoFamily: a bare stub would fail on an unrelated AttributeError for any new field."""
    from core.inference.video_families import detect_video_family

    fam = detect_video_family("", override = name)
    assert fam is not None, f"the video family registry no longer has {name!r}"
    return fam


def _video_load_backend(**overrides):
    """A real VideoBackend with only the overridden methods replaced; unknown override names fail loudly."""
    from core.inference.video import VideoBackend

    unknown = sorted(name for name in overrides if not hasattr(VideoBackend, name))
    assert not unknown, f"not part of the video backend's surface: {unknown}"

    backend = VideoBackend()
    for name, impl in overrides.items():
        setattr(backend, name, impl)
    return backend


def _info(
    model_id,
    path,
    *,
    task,
    display_name = None,
    model_format = None,
    source = "models_dir",
):
    """One local-model scan row, in the shape ``collect_local_models`` returns."""
    return types.SimpleNamespace(
        id = model_id,
        model_id = model_id,
        display_name = display_name or model_id,
        path = str(path),
        model_format = model_format,
        source = source,
        task = task,
    )


def _gguf_info(
    *args,
    model_format = "gguf",
    **kwargs,
):
    """_info for a GGUF model entry."""
    return _info(*args, model_format = model_format, **kwargs)


def _gguf_image_info(
    *args,
    model_format = "gguf",
    source = "hf_cache",
    task = mas.IMAGE_TASK,
    **kwargs,
):
    """_info for a cached GGUF image model."""
    return _info(*args, model_format = model_format, source = source, task = task, **kwargs)


def _hf_cache_repo(root, repo_id, *, files):
    """Entries must be symlinks into blobs/ under the repo root; both bugs need that layout."""
    sha = "a" * 40
    repo_dir = root / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / sha
    blobs = repo_dir / "blobs"
    snapshot.mkdir(parents = True)
    blobs.mkdir(parents = True)
    (repo_dir / "refs").mkdir(parents = True)
    (repo_dir / "refs" / "main").write_text(sha)
    for index, name in enumerate(files):
        blob = blobs / f"blob{index}"
        blob.write_bytes(b"\0")
        (snapshot / name).symlink_to(blob)
    return repo_dir, snapshot


@pytest.fixture(autouse = True)
def _clean_index():
    mas.invalidate_index()
    yield
    mas.invalidate_index()


@pytest.fixture
def catalog(monkeypatch):
    """An empty local-model catalog the tests fill, with the task read off each row."""
    rows: list = []
    monkeypatch.setattr(models_route, "collect_local_models", lambda root, **kwargs: list(rows))
    monkeypatch.setattr(models_route, "_local_model_task", lambda info: info.task)
    return rows


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(settings, "get_media_auto_switch_enabled", lambda: True)


@pytest.fixture
def takes_the_gpu(monkeypatch):
    """Pins load_takes_the_gpu to True in both bindings, so results don't depend on a host GPU."""
    monkeypatch.setattr(backends, "load_takes_the_gpu", lambda: True)
    monkeypatch.setattr(mas, "load_takes_the_gpu", lambda: True)


def test_a_diffusers_directory_resolves_as_a_kindless_pick(flux):
    pick = mas.resolve_local_media_model("black-forest-labs/FLUX.1-dev", task = mas.IMAGE_TASK)

    assert pick == mas.MediaModelPick("black-forest-labs/FLUX.1-dev", str(flux))


def test_a_gguf_repo_resolves_bare_and_per_quant(catalog, tmp_path):
    repo = tmp_path / "flux-gguf"
    repo.mkdir()
    (repo / "model_index.json").write_text("{}")
    for quant in ("Q4_K_M", "Q8_0"):
        (repo / f"flux1-dev-{quant}.gguf").write_bytes(b"\0")
    catalog.append(_info("city96/FLUX.1-dev-gguf", repo, task = mas.IMAGE_TASK))

    qualified = mas.resolve_local_media_model("city96/FLUX.1-dev-gguf:Q8_0", task = mas.IMAGE_TASK)
    assert qualified.gguf_filename == "flux1-dev-Q8_0.gguf"
    assert qualified.model_kind == "gguf"
    assert qualified.model_path == str(repo)
    assert qualified.model_id == "city96/FLUX.1-dev-gguf"
    assert mas.available_media_model_ids(mas.IMAGE_TASK) == ["city96/FLUX.1-dev-gguf"]

    bare = mas.resolve_local_media_model("city96/FLUX.1-dev-gguf", task = mas.IMAGE_TASK)
    assert bare.gguf_filename == f"flux1-dev-{preferred_quant(['Q4_K_M', 'Q8_0'])}.gguf"


def test_a_cached_gguf_repo_resolves_to_its_repo_id(catalog, tmp_path):
    # Snapshot entries symlink into blobs/, which the loader's containment check refuses.
    repo_dir, _snapshot = _hf_cache_repo(
        tmp_path, "unsloth/Z-Image-Turbo-GGUF", files = ["z-image-turbo-Q4_K_S.gguf"]
    )
    catalog.append(_gguf_image_info("unsloth/Z-Image-Turbo-GGUF", repo_dir))

    pick = mas.resolve_local_media_model("unsloth/Z-Image-Turbo-GGUF", task = mas.IMAGE_TASK)

    assert pick.model_path == "unsloth/Z-Image-Turbo-GGUF"
    assert pick.gguf_filename == "z-image-turbo-Q4_K_S.gguf"


def test_a_cached_pipeline_resolves_to_its_snapshot_directory(catalog, tmp_path):
    # The scan reports the repo root, which has no model_index.json; the pipeline is one level down.
    repo_dir, snapshot = _hf_cache_repo(
        tmp_path, "Tongyi-MAI/Z-Image-Turbo", files = ["model_index.json"]
    )
    catalog.append(
        _info("Tongyi-MAI/Z-Image-Turbo", repo_dir, task = mas.IMAGE_TASK, source = "hf_cache")
    )

    pick = mas.resolve_local_media_model("Tongyi-MAI/Z-Image-Turbo", task = mas.IMAGE_TASK)

    assert pick.model_path == str(snapshot)
    assert pick.gguf_filename is None and pick.model_kind is None


def test_a_standalone_gguf_resolves_to_its_directory(catalog, tmp_path):
    weights = tmp_path / "z-image-Q4_K_M.gguf"
    weights.write_bytes(b"\0")
    catalog.append(_info("z-image", weights, task = mas.IMAGE_TASK, model_format = "gguf"))

    pick = mas.resolve_local_media_model("z-image", task = mas.IMAGE_TASK)

    assert pick == mas.MediaModelPick("z-image", str(tmp_path), "z-image-Q4_K_M.gguf", "gguf")


def test_the_index_is_keyed_by_task(catalog, tmp_path):
    clip = tmp_path / "wan"
    clip.mkdir()
    (clip / "model_index.json").write_text("{}")
    (clip / "model_index.json").write_text("{}")
    catalog.append(_info("unsloth/Wan2.2", clip, task = mas.VIDEO_TASK))

    assert mas.resolve_local_media_model("unsloth/Wan2.2", task = mas.VIDEO_TASK) is not None
    assert mas.resolve_local_media_model("unsloth/Wan2.2", task = mas.IMAGE_TASK) is None


def test_one_scan_fills_both_task_indexes(catalog, monkeypatch, tmp_path):
    import core.inference.media_model_index as mmi

    for name, task in (("flux", mas.IMAGE_TASK), ("wan", mas.VIDEO_TASK), ("sd", mas.IMAGE_TASK)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model_index.json").write_text("{}")
        catalog.append(_info(f"org/{name}", tmp_path / name, task = task))
    weights = tmp_path / "z-image-Q4_K_M.gguf"
    weights.write_bytes(b"\0")
    catalog.append(_info("z-image", weights, task = mas.IMAGE_TASK, model_format = "gguf"))
    catalog.append(_info("org/llm", tmp_path, task = None))
    scans = []
    rows = models_route.collect_local_models
    monkeypatch.setattr(
        models_route,
        "collect_local_models",
        lambda root, **kw: (scans.append(1), rows(root, **kw))[1],
    )

    resolved = []
    resolve = mmi._resolve_load_dir
    monkeypatch.setattr(
        mmi, "_resolve_load_dir", lambda path: (resolved.append(path.name), resolve(path))[1]
    )

    assert mas.available_media_model_ids(mas.IMAGE_TASK) == ["org/flux", "org/sd", "z-image"]
    assert sorted(resolved) == ["flux", "sd", "z-image-Q4_K_M.gguf"]
    assert mas.available_media_model_ids(mas.VIDEO_TASK) == ["org/wan"]
    assert len(scans) == 1
    assert resolved[3:] == ["wan"]
    mmi.invalidate_index()
    assert mas.available_media_model_ids(mas.VIDEO_TASK) == ["org/wan"]
    assert len(scans) == 2
    mmi.invalidate_index()
    scans.clear()
    for task in (mas.IMAGE_TASK, mas.VIDEO_TASK):
        alone = mmi._mark_ambiguous_builds(mmi._build_index(task))
        assert mmi._cached_index(task) == alone
    # one walk per fresh build, and one shared by both cached lookups
    assert len(scans) == 3


def test_what_the_index_refuses_to_advertise(catalog, tmp_path):
    half = tmp_path / "half"
    half.mkdir()
    (half / "model_index.json").write_text("{}")
    partial = _info("org/half", half, task = mas.IMAGE_TASK)
    partial.partial = True
    catalog.append(partial)

    ambiguous = tmp_path / "two-checkpoints"
    ambiguous.mkdir()
    for name in ("a.safetensors", "b.safetensors"):
        (ambiguous / name).write_bytes(b"\0")
    catalog.append(_info("org/ambiguous", ambiguous, task = mas.IMAGE_TASK))

    local = tmp_path / "local-only"
    local.mkdir()
    (local / "model_index.json").write_text("{}")
    by_path = _info(str(local), local, task = mas.IMAGE_TASK, display_name = "Local Only")
    by_path.model_id = None
    catalog.append(by_path)

    for name in ("someone/else", "", "org/half", "org/ambiguous", str(local)):
        assert mas.resolve_local_media_model(name, task = mas.IMAGE_TASK) is None
    assert mas.resolve_local_media_model("Local Only", task = mas.IMAGE_TASK) is not None
    assert mas.available_media_model_ids(mas.IMAGE_TASK) == ["Local Only"]


class _FakeMediaBackend:
    def __init__(
        self,
        repo_id = None,
        gguf_variant = None,
        model_kind = None,
        h3_task = None,
    ):
        self.repo_id = repo_id
        self.gguf_variant = gguf_variant
        self.model_kind = model_kind
        self.h3_task = h3_task
        self.loading: tuple[str, ...] = ()
        self.active = False
        self.phase = "ready" if repo_id else None
        self.missing_bytes = 0

    def status(self):
        return {
            "loaded": self.repo_id is not None,
            "repo_id": self.repo_id,
            "base_repo": None,
            "gguf_variant": self.gguf_variant,
            "model_kind": self.model_kind,
            "h3_task": self.h3_task,
        }

    def loading_repo_ids(self):
        return self.loading

    def generate_progress(self):
        return {"active": self.active}

    def load_progress(self):
        return {"phase": self.phase}

    def download_plan(self, model_path, **kwargs):
        return {"total_bytes": self.missing_bytes}


@pytest.fixture
def backend(monkeypatch):
    fake = _FakeMediaBackend()
    monkeypatch.setattr(mas, "backend_for", lambda owner: fake)
    # The real planner resolves the engine router and reaches the Hub; this suite is offline.
    monkeypatch.setattr(locality, "planners_for", lambda owner, pick: [fake])
    return fake


@pytest.fixture
def loads(monkeypatch, backend):
    """Record every load the switch starts, and bring the fake up as the loader would."""
    started: list = []

    async def _start(
        owner,
        pick,
        current_subject,
        hf_token = None,
    ):
        started.append((owner, pick))
        backend.repo_id = pick.model_path
        # The real backends publish extract_quant_token, not the lister label.
        backend.gguf_variant = index.published_token(pick) or None
        backend.model_kind = pick.model_kind
        backend.h3_task = None
        backend.phase = "ready"
        mk.note_load_origin(owner, pick.model_path, user_action = False)

    monkeypatch.setattr(mas, "_start_load", _start)
    return started


@pytest.fixture
def flux(catalog, tmp_path):
    """A local FLUX pipeline in the catalog: the stand-in target for most switch tests."""
    pipeline = tmp_path / "my-flux"
    pipeline.mkdir()
    (pipeline / "model_index.json").write_text("{}")
    catalog.append(_info("black-forest-labs/FLUX.1-dev", pipeline, task = mas.IMAGE_TASK))
    return pipeline


@pytest.fixture
def cached_gguf(catalog, tmp_path):
    """A GGUF repo in the HF cache, whose snapshot entries are symlinks into blobs/."""
    repo, _snapshot = _hf_cache_repo(tmp_path, "city96/FLUX.1-dev-gguf", files = ["f-Q4_K_M.gguf"])
    catalog.append(_gguf_image_info("city96/FLUX.1-dev-gguf", repo))
    return repo


@pytest.fixture
def two_bpw(catalog, tmp_path):
    """Two builds of one quant, which the backend's published token cannot tell apart."""
    for bpw in ("3.53", "3.97"):
        (tmp_path / f"z-IQ4_XS-{bpw}bpw.gguf").write_bytes(b"\0")
        catalog.append(
            _gguf_info(
                f"z-IQ4_XS-{bpw}bpw",
                tmp_path / f"z-IQ4_XS-{bpw}bpw.gguf",
                task = mas.IMAGE_TASK,
            )
        )
    return tmp_path


@pytest.fixture
def hidream(catalog, tmp_path):
    """A local HiDream pipeline, whose Llama encoder lives outside its own directory."""
    pipeline = tmp_path / "hidream"
    pipeline.mkdir()
    (pipeline / "model_index.json").write_text("{}")
    catalog.append(_info("HiDream-ai/HiDream-I1-Dev", pipeline, task = mas.IMAGE_TASK))
    return pipeline


@pytest.fixture
def h3_modular(catalog, tmp_path):
    """A dense MiniMax-H3 directory, which carries modular_model_index.json instead."""
    modular = tmp_path / "h3"
    modular.mkdir()
    (modular / "modular_model_index.json").write_text("{}")
    catalog.append(_info("MiniMaxAI/MiniMax-H3", modular, task = mas.VIDEO_TASK))
    return modular


def _client(router, prefix):
    """A TestClient over one router, with the error handlers the real app installs."""
    app = FastAPI()
    install_api_error_handlers(app)
    app.include_router(router, prefix = prefix)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    # The caller-class dependency uses the same bearer scheme, so leaving it live makes a bare app 401.
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    return TestClient(app)


def _switch(
    name,
    *,
    owner = arb.DIFFUSION,
    openai_errors = True,
):
    return asyncio.run(
        mas.maybe_auto_switch_media_model(
            name,
            owner = owner,
            current_subject = "test-user",
            openai_errors = openai_errors,
        )
    )


def test_the_switch_is_inert_unless_it_is_on_and_named(catalog, enabled, loads, monkeypatch):
    _switch(None)
    _switch("   ")
    monkeypatch.setattr(settings, "get_media_auto_switch_enabled", lambda: False)
    _switch("someone/else")
    assert loads == []


def test_an_unresolvable_name_is_refused_and_lists_what_is_downloaded(flux, enabled, loads):
    with pytest.raises(HTTPException) as excinfo:
        _switch("someone/else")

    assert excinfo.value.status_code == 404
    error = excinfo.value.detail["error"]
    assert error["code"] == "model_not_found"
    assert error["param"] == "model"
    assert "black-forest-labs/FLUX.1-dev" in error["message"]
    assert loads == []


def test_a_video_refusal_carries_a_plain_detail(catalog, enabled, loads):
    with pytest.raises(HTTPException) as excinfo:
        _switch("someone/else", owner = arb.VIDEO, openai_errors = False)

    assert isinstance(excinfo.value.detail, str)


@pytest.mark.parametrize("takes_the_gpu, evicts", [(True, True), (True, False), (False, True)])
def test_a_chat_tools_key_switches_media_only_when_the_chat_model_stays(
    flux, enabled, loads, monkeypatch, takes_the_gpu, evicts
):
    from dataclasses import replace

    from utils.account_context import OWNER, run_as

    key = replace(OWNER, via_api_key = True, load_policy = "beside_only")
    monkeypatch.setattr(backends, "load_takes_the_gpu", lambda: takes_the_gpu)
    monkeypatch.setattr(mas, "load_takes_the_gpu", lambda: takes_the_gpu)
    monkeypatch.setattr(arb, "would_evict", lambda owner, **_kw: evicts)
    problem, refused = "", takes_the_gpu and evicts
    try:
        run_as(key, _switch, "black-forest-labs/FLUX.1-dev")
    except HTTPException as exc:
        problem = exc.headers["X-Unsloth-Problem"]
    assert problem.startswith("needs_user_load kind=image") == refused and len(loads) == 1 - refused


@pytest.mark.parametrize(
    "key_policy, parent_counted, chats, switched",
    [
        ("beside_only", True, 1, True),  # the one counted chat is the caller's own
        ("beside_only", True, 2, False),  # another chat is still busy
        (
            "beside_only",
            False,
            1,
            False,
        ),  # an external-provider parent is not counted: the 1 is someone else
        ("any", True, 1, False),
    ],
)
def test_a_chat_tools_switch_does_not_wait_on_the_chat_that_called_it(
    flux, enabled, loads, monkeypatch, key_policy, parent_counted, chats, switched
):
    from dataclasses import replace

    from core.inference import load_policy
    from utils.account_context import OWNER, run_as

    key = replace(OWNER, via_api_key = True, load_policy = key_policy, key_id = 41)
    if parent_counted:
        load_policy.note_counted_parent(41)
    monkeypatch.setattr(backends, "load_takes_the_gpu", lambda: True)
    monkeypatch.setattr(mas, "load_takes_the_gpu", lambda: True)
    monkeypatch.setattr(mas, "_DRAIN_WAIT_S", 0.2)
    monkeypatch.setattr(arb, "would_evict", lambda owner, **_kw: False)
    monkeypatch.setattr(chat, "other_inference_request_count", lambda **kw: chats)
    try:
        run_as(key, _switch, "black-forest-labs/FLUX.1-dev")
        problem = ""
    except HTTPException as exc:
        problem = (exc.headers or {}).get("X-Unsloth-Problem", str(exc.detail))
    finally:
        load_policy.forget_counted_parent(41)
    assert (len(loads) == 1) == switched, problem


def test_a_chat_model_that_lands_before_the_gates_still_refuses_a_chat_tools_switch(
    flux, enabled, loads, monkeypatch, takes_the_gpu
):
    from dataclasses import replace

    from utils.account_context import OWNER, run_as

    key = replace(OWNER, via_api_key = True, load_policy = "beside_only")
    # The precheck sees no chat model; one is resident by the time the media gates are held.
    checks: list = []
    monkeypatch.setattr(
        arb, "would_evict", lambda owner, **_kw: checks.append(owner) or len(checks) > 1
    )
    with pytest.raises(HTTPException) as excinfo:
        run_as(key, _switch, "black-forest-labs/FLUX.1-dev")
    assert excinfo.value.headers["X-Unsloth-Problem"].startswith("needs_user_load kind=image")
    assert loads == [] and len(checks) == 2


@pytest.mark.parametrize("resident", ["repo id", "path"])
def test_a_resident_model_is_not_reloaded(flux, enabled, backend, loads, resident):
    backend.repo_id = "black-forest-labs/FLUX.1-dev" if resident == "repo id" else str(flux)

    _switch("black-forest-labs/FLUX.1-dev")

    assert loads == []


def test_a_different_model_is_loaded_before_the_request_proceeds(flux, enabled, backend, loads):
    backend.repo_id = "Qwen/Qwen-Image"

    _switch("black-forest-labs/FLUX.1-dev")

    assert [pick.model_id for _owner, pick in loads] == ["black-forest-labs/FLUX.1-dev"]
    assert mk.loaded_by_user_action(arb.DIFFUSION) is False


def test_a_busy_backend_is_not_swapped_out_from_under_its_generation(
    flux, enabled, backend, loads, monkeypatch
):
    monkeypatch.setattr(mas, "_DRAIN_WAIT_S", 0.0)
    backend.repo_id = "Qwen/Qwen-Image"
    backend.active = True

    with pytest.raises(HTTPException) as excinfo:
        _switch("black-forest-labs/FLUX.1-dev")

    assert excinfo.value.status_code == 409
    assert excinfo.value.headers["Retry-After"] == "15"
    assert loads == []


def test_a_load_still_running_at_the_deadline_asks_for_a_retry(flux, enabled, backend, monkeypatch):
    monkeypatch.setattr(mas, "_SWITCH_BUDGET_S", 0.0)

    async def _start(
        owner,
        pick,
        current_subject,
        hf_token = None,
    ):
        backend.phase = "downloading"

    monkeypatch.setattr(mas, "_start_load", _start)

    with pytest.raises(HTTPException) as excinfo:
        _switch("black-forest-labs/FLUX.1-dev")

    assert excinfo.value.status_code == 503
    assert excinfo.value.headers["Retry-After"] == "15"


def test_a_failed_load_surfaces_its_error(flux, enabled, backend, monkeypatch):
    async def _start(
        owner,
        pick,
        current_subject,
        hf_token = None,
    ):
        backend.phase = "error"
        backend.load_progress = lambda: {"phase": "error", "error": "not enough VRAM"}

    monkeypatch.setattr(mas, "_start_load", _start)

    with pytest.raises(HTTPException) as excinfo:
        _switch("black-forest-labs/FLUX.1-dev")

    assert excinfo.value.status_code == 503
    assert "not enough VRAM" in excinfo.value.detail["error"]["message"]


def test_a_companion_base_repo_does_not_count_as_serving(
    catalog, enabled, tmp_path, backend, loads
):
    # A GGUF borrows the full pipeline as its encoder/VAE base, so the pipeline must load separately.
    pipeline = tmp_path / "flux-dev"
    pipeline.mkdir()
    (pipeline / "model_index.json").write_text("{}")
    catalog.append(_info("black-forest-labs/FLUX.1-dev", pipeline, task = mas.IMAGE_TASK))
    backend.repo_id = "city96/FLUX.1-dev-gguf"

    _switch("black-forest-labs/FLUX.1-dev")

    assert [pick.model_id for _owner, pick in loads] == ["black-forest-labs/FLUX.1-dev"]


def test_the_video_route_switches_before_it_touches_the_backend(monkeypatch):
    calls: list = []

    async def _switch_stub(
        requested_model,
        *,
        owner,
        current_subject,
        openai_errors,
        hf_token = None,
        before_switch = None,
    ):
        calls.append((requested_model, owner, openai_errors, hf_token))

    monkeypatch.setattr(mas, "maybe_auto_switch_media_model", _switch_stub)

    class _Backend:
        def begin_generate(self, **kwargs):
            return None

    monkeypatch.setattr(video_module, "get_video_backend", lambda: _Backend())

    resp = _client(video_router, "/api/inference").post(
        "/api/inference/video/generate",
        json = {"prompt": "a sloth", "model": "unsloth/Wan2.2"},
        headers = {"X-Unsloth-HF-Token": "hf_abc"},
    )

    assert resp.status_code == 200
    assert calls == [("unsloth/Wan2.2", arb.VIDEO, False, "hf_abc")]


def test_a_sibling_loose_gguf_is_not_treated_as_already_serving(
    catalog, enabled, tmp_path, backend, loads
):
    # Loose .gguf files share their folder as model_path, so path alone would match a sibling.
    for quant in ("Q4_K_M", "Q8_0"):
        (tmp_path / f"z-image-{quant}.gguf").write_bytes(b"\0")
        catalog.append(
            _gguf_info(
                f"z-image-{quant}",
                tmp_path / f"z-image-{quant}.gguf",
                task = mas.IMAGE_TASK,
            )
        )
    backend.repo_id = str(tmp_path)
    backend.gguf_variant = "Q4_K_M"
    backend.model_kind = "gguf"

    _switch("z-image-Q8_0")

    assert [pick.gguf_filename for _owner, pick in loads] == ["z-image-Q8_0.gguf"]
    loads.clear()
    _switch("z-image-Q8_0")
    assert loads == []


@pytest.mark.parametrize(
    ("plan", "fragment"),
    [
        ({"total_bytes": 4_300_000_000}, "4.3 GB"),
        # Planners coerce unknown sibling sizes to zero, so bytes alone would read a fetch as nothing.
        ({"total_bytes": 0, "entries": [{"repo_id": "x", "files": ["a"], "bytes": 0}]}, ""),
        ({"total_bytes": 0, "entries": [], "incompatible_reason": "needs the 32B base"}, ""),
    ],
)
def test_a_pick_the_plan_cannot_clear_is_refused_rather_than_downloaded(
    cached_gguf, enabled, backend, loads, plan, fragment
):
    backend.download_plan = lambda model_path, **kw: plan

    with pytest.raises(HTTPException) as excinfo:
        _switch("city96/FLUX.1-dev-gguf")

    assert excinfo.value.status_code == 409
    assert excinfo.value.detail["error"]["code"] == "model_not_downloaded"
    assert fragment in excinfo.value.detail["error"]["message"]
    assert loads == []


def test_a_request_queued_on_the_switch_lock_does_not_block_the_drain(
    flux, enabled, backend, loads, monkeypatch
):
    # Counting a queued request as work to drain made two concurrent requests both 409.
    backend.repo_id = "Qwen/Qwen-Image"
    monkeypatch.setattr(mas, "_DRAIN_WAIT_S", 0.5)
    monkeypatch.setattr(
        mk,
        "other_request_count",
        lambda owner, current_request_counted = False, count_pending = True: 1,
    )
    monkeypatch.setattr(backends, "waiter_count", lambda owner: 2)

    _switch("black-forest-labs/FLUX.1-dev")

    assert [pick.model_id for _owner, pick in loads] == ["black-forest-labs/FLUX.1-dev"]


def test_the_drain_and_the_load_share_one_budget(flux, enabled, backend, monkeypatch):
    # Separate budgets exceeded the ~100s tunnel window, so the drain and load share one budget.
    monkeypatch.setattr(mas, "_SWITCH_BUDGET_S", 0.6)
    monkeypatch.setattr(mas, "_DRAIN_WAIT_S", 30.0)
    busy_until = [True]

    def _busy(_backend):
        was = busy_until[0]
        busy_until[0] = False
        return was

    monkeypatch.setattr(backends, "backend_busy", _busy)

    async def _start(
        owner,
        pick,
        current_subject,
        hf_token = None,
    ):
        backend.phase = "downloading"

    monkeypatch.setattr(mas, "_start_load", _start)

    began = time.monotonic()
    with pytest.raises(HTTPException) as excinfo:
        _switch("black-forest-labs/FLUX.1-dev")

    assert excinfo.value.status_code == 503
    assert time.monotonic() - began < 2.0


def test_a_load_that_lands_while_draining_is_not_repeated(flux, enabled, backend, loads):
    # A retry may take the lock while the earlier load runs; without a recheck it tears it down.
    backend.repo_id = "Qwen/Qwen-Image"
    backend.loading = ("black-forest-labs/FLUX.1-dev",)

    async def _drain_lands_the_model(_owner, _backend, _deadline, **kwargs):
        backend.loading = ()
        backend.repo_id = str(flux)
        return True

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mas, "drain", _drain_lands_the_model)
        _switch("black-forest-labs/FLUX.1-dev")

    assert loads == []


def test_a_replacement_load_is_not_reported_as_the_requested_model(
    flux, enabled, backend, monkeypatch
):
    # A user load between polls supersedes ours, so 'something is resident' is not success.

    async def _start(
        owner,
        pick,
        current_subject,
        hf_token = None,
    ):
        backend.repo_id = "Qwen/Qwen-Image"
        backend.phase = "ready"

    monkeypatch.setattr(mas, "_start_load", _start)

    with pytest.raises(HTTPException) as excinfo:
        _switch("black-forest-labs/FLUX.1-dev")

    assert excinfo.value.status_code == 503
    assert "replaced" in excinfo.value.detail["error"]["message"]


def test_the_download_plan_asks_the_engine_that_will_load_the_pick(cached_gguf, monkeypatch):
    pick = mas.resolve_local_media_model("city96/FLUX.1-dev-gguf", task = mas.IMAGE_TASK)
    asked: list = []

    class _Planner:
        def download_plan(self, model_path, **kwargs):
            asked.append((model_path, kwargs))
            return {"total_bytes": 7}

    monkeypatch.setattr(locality, "planners_for", lambda owner, p: [_Planner()])

    assert mas.missing_download_bytes(arb.DIFFUSION, pick) == 7
    assert [model_path for model_path, _kwargs in asked] == [pick.model_path]
    # The probe stays on so bytes are counted over the same file list the load will fetch.
    assert asked[0][1]["memory_verdict"] is False
    assert "allow_device_probe" not in asked[0][1]


def test_the_load_runs_on_the_card_the_locality_check_planned(
    cached_gguf, enabled, backend, monkeypatch
):
    # Free VRAM moves between the check and the load; re-ranking there could pick a card whose
    # automatic precision wants an artifact the check never confirmed was cached.
    import itertools

    from core.inference import diffusion_device as dd
    from routes import inference as routes

    monkeypatch.setattr(
        dd, "resolve_diffusion_device_target", lambda: types.SimpleNamespace(device = "cuda")
    )
    ranks = itertools.chain([1, 1], itertools.repeat(0))
    monkeypatch.setattr(dd, "resolve_auto_cuda_ordinal", lambda: next(ranks))
    monkeypatch.setattr(dd, "auto_cuda_ranking_possible", lambda: True)
    planned: list = []
    backend.download_plan = lambda model_path, **kw: planned.append(kw["gpu_ordinal"]) or {
        "total_bytes": 0
    }
    loaded: list = []

    async def _start(
        owner,
        pick,
        current_subject,
        hf_token = None,
    ):
        loaded.append(await routes._selected_gpu_ordinal(None))
        backend.repo_id, backend.model_kind = pick.model_path, pick.model_kind
        backend.gguf_variant = index.published_token(pick) or None
        backend.phase = "ready"

    monkeypatch.setattr(mas, "_start_load", _start)
    _switch("city96/FLUX.1-dev-gguf")

    assert loaded and loaded == planned[-1:]
    # The pin does not outlive the switch.
    assert locality.planned_gpu_ordinal() == (False, None)


def test_two_bpw_builds_of_one_quant_are_not_confused(two_bpw, enabled, backend, loads):
    # The published token collapses IQ4_XS bpw variants, so a resident sibling is never assumed ours.
    backend.repo_id = str(two_bpw)
    backend.gguf_variant = "IQ4_XS"
    backend.model_kind = "gguf"

    _switch("z-IQ4_XS-3.97bpw")
    assert [pick.gguf_filename for _owner, pick in loads] == ["z-IQ4_XS-3.97bpw.gguf"]

    loads.clear()
    _switch("z-IQ4_XS-3.97bpw")
    assert [pick.gguf_filename for _owner, pick in loads] == ["z-IQ4_XS-3.97bpw.gguf"]


def test_an_unverifiable_download_plan_refuses_rather_than_loading(
    catalog, enabled, tmp_path, backend, loads, monkeypatch
):
    # The video planner reports zero bytes when its metadata call failed, so zero means unknown.
    repo, _snapshot = _hf_cache_repo(tmp_path, "unsloth/Wan2.2-GGUF", files = ["wan-Q4_K_M.gguf"])
    catalog.append(_gguf_image_info("unsloth/Wan2.2-GGUF", repo, task = mas.VIDEO_TASK))
    monkeypatch.setattr(
        backend, "download_plan", lambda model_path, **kw: {"total_bytes": 0, "plan_failed": True}
    )

    with pytest.raises(HTTPException) as excinfo:
        _switch("unsloth/Wan2.2-GGUF", owner = arb.VIDEO, openai_errors = False)

    assert excinfo.value.status_code == 409
    assert "Could not verify" in excinfo.value.detail
    assert loads == []


def test_an_exact_resident_match_does_not_need_the_index(catalog, enabled, backend, loads):
    # A failed scan caches an empty index briefly; the exactly named loaded model must stay servable.
    backend.repo_id = "black-forest-labs/FLUX.1-dev"

    _switch("black-forest-labs/FLUX.1-dev")

    assert loads == []


def test_an_alias_two_models_share_resolves_to_neither(catalog, tmp_path):
    # Cached repos advertise their last component, so org-a/model and org-b/model collide.
    for org in ("org-a", "org-b"):
        pipeline = tmp_path / org
        pipeline.mkdir()
        (pipeline / "model_index.json").write_text("{}")
        row = _info(f"{org}/model", pipeline, task = mas.IMAGE_TASK, display_name = "model")
        catalog.append(row)

    assert mas.resolve_local_media_model("model", task = mas.IMAGE_TASK) is None
    assert mas.resolve_local_media_model("org-a/model", task = mas.IMAGE_TASK) is not None
    assert mas.resolve_local_media_model("org-b/model", task = mas.IMAGE_TASK) is not None
    assert mas.available_media_model_ids(mas.IMAGE_TASK) == ["org-a/model", "org-b/model"]


def test_the_exact_resident_shortcut_never_answers_for_a_gguf(
    catalog, enabled, tmp_path, backend, loads
):
    # A bare id means the preferred quant, so a resident non-preferred quant must not serve it.
    repo = tmp_path / "flux-gguf"
    repo.mkdir()
    (repo / "model_index.json").write_text("{}")
    for quant in ("Q4_K_M", "Q8_0"):
        (repo / f"flux1-dev-{quant}.gguf").write_bytes(b"\0")
    catalog.append(_info("city96/FLUX.1-dev-gguf", repo, task = mas.IMAGE_TASK))
    backend.repo_id = "city96/FLUX.1-dev-gguf"
    backend.gguf_variant = "Q8_0"
    backend.model_kind = "gguf"

    _switch("city96/FLUX.1-dev-gguf")

    preferred = preferred_quant(["Q4_K_M", "Q8_0"])
    if preferred != "Q8_0":
        assert [p.gguf_filename for _o, p in loads] == [f"flux1-dev-{preferred}.gguf"]


def test_a_bare_single_file_directory_is_planned_as_the_load_reads_it(
    catalog, tmp_path, monkeypatch
):
    # Load routes treat such a directory as single_file and resolve that family's companions.
    checkpoint = tmp_path / "solo"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"\0")
    catalog.append(_info("some/solo", checkpoint, task = mas.IMAGE_TASK))
    pick = mas.resolve_local_media_model("some/solo", task = mas.IMAGE_TASK)
    seen: list = []

    class _Planner:
        def download_plan(self, model_path, **kwargs):
            seen.append((kwargs.get("gguf_filename"), kwargs.get("model_kind")))
            return {"total_bytes": 0, "entries": []}

    monkeypatch.setattr(locality, "planners_for", lambda owner, p: [_Planner()])
    monkeypatch.setattr(locality, "plan_gpu_ordinal", lambda: None)

    assert mas.missing_download_bytes(arb.DIFFUSION, pick) == 0
    assert seen == [("model.safetensors", "single_file")]


def test_a_local_pipeline_is_complete_without_asking_the_hub(flux, enabled, backend, loads):
    def _explode(model_path, **kwargs):
        raise AssertionError("a local flux must not be planned against the Hub")

    backend.download_plan = _explode

    _switch("black-forest-labs/FLUX.1-dev")

    assert [pick.model_id for _owner, pick in loads] == ["black-forest-labs/FLUX.1-dev"]


def test_paths_differing_only_in_case_are_different_models(
    catalog, enabled, tmp_path, backend, loads
):
    # Case-sensitive filesystems allow Foo and foo side by side, so paths must not be case-folded.
    for name in ("Foo", "foo"):
        directory = tmp_path / name
        if not directory.exists():
            directory.mkdir()
        (directory / f"{name}-Q4_K_M.gguf").write_bytes(b"\0")
        catalog.append(_info(f"org/{name}", directory, task = mas.IMAGE_TASK, model_format = "gguf"))
    upper = mas.resolve_local_media_model("org/Foo", task = mas.IMAGE_TASK)
    lower = mas.resolve_local_media_model("org/foo", task = mas.IMAGE_TASK)
    if upper is None or lower is None or upper.model_path == lower.model_path:
        pytest.skip("this filesystem folds case, so the two models cannot coexist")
    assert not upper.ambiguous and not lower.ambiguous
    backend.repo_id = lower.model_path
    backend.gguf_variant = "Q4_K_M"
    backend.model_kind = "gguf"

    _switch("org/Foo")

    assert [pick.model_path for _owner, pick in loads] == [upper.model_path]


def test_a_native_prediction_also_verifies_the_diffusers_fallback(cached_gguf, monkeypatch):
    # predict_engine assumes sd.cpp when installable, while activation may fall back to diffusers.
    pick = mas.resolve_local_media_model("city96/FLUX.1-dev-gguf", task = mas.IMAGE_TASK)

    class _Planner:
        def __init__(self, missing):
            self.missing = missing

        def download_plan(self, model_path, **kwargs):
            return {"total_bytes": self.missing, "entries": []}

    monkeypatch.setattr(locality, "planners_for", lambda owner, p: [_Planner(0), _Planner(9_000)])

    assert mas.missing_download_bytes(arb.DIFFUSION, pick) == 9_000


def test_a_cache_tree_inside_a_scan_folder_still_loads_by_repo_id(catalog, tmp_path):
    # Rows rewritten to source custom keep snapshot symlinks, which the containment check refuses.
    repo, _snapshot = _hf_cache_repo(
        tmp_path, "unsloth/Z-Image-Turbo-GGUF", files = ["z-Q4_K_S.gguf"]
    )
    catalog.append(_gguf_image_info("unsloth/Z-Image-Turbo-GGUF", repo, source = "custom"))

    pick = mas.resolve_local_media_model("unsloth/Z-Image-Turbo-GGUF", task = mas.IMAGE_TASK)

    assert pick.model_path == "unsloth/Z-Image-Turbo-GGUF"


def test_the_native_fallback_is_only_verified_when_a_binary_must_be_installed(monkeypatch):
    from core.inference.sd_cpp_engine import ENGINE_SD_CPP

    pick = mas.MediaModelPick("x/y", "x/y", "y-Q4_K_M.gguf", "gguf")
    monkeypatch.setattr(mas, "backend_for", lambda owner: object())
    router = __import__("core.inference.diffusion_engine_router", fromlist = ["x"])
    families = __import__("core.inference.diffusion_families", fromlist = ["x"])
    monkeypatch.setattr(families, "detect_family_for_pick", lambda *a, **k: object())
    monkeypatch.setattr(router, "predict_engine", lambda fam, model_kind = None, **_k: ENGINE_SD_CPP)
    monkeypatch.setattr(router, "engine_for", lambda name: name)

    monkeypatch.setattr(router, "native_binary_installed", lambda: True)
    assert locality.planners_for(arb.DIFFUSION, pick) == [ENGINE_SD_CPP]

    monkeypatch.setattr(router, "native_binary_installed", lambda: False)
    assert len(locality.planners_for(arb.DIFFUSION, pick)) == 2


def test_load_setup_that_stalls_returns_inside_the_budget(flux, enabled, backend, monkeypatch):
    # Preflight and first-run sd.cpp install run under the admission gate, so they must be bounded.
    monkeypatch.setattr(mas, "_SWITCH_BUDGET_S", 0.3)

    async def _stalls(
        owner,
        pick,
        current_subject,
        hf_token = None,
    ):
        await asyncio.sleep(5)

    monkeypatch.setattr(mas, "_start_load", _stalls)

    began = time.monotonic()
    with pytest.raises(HTTPException) as excinfo:
        _switch("black-forest-labs/FLUX.1-dev")

    assert excinfo.value.status_code == 503
    assert time.monotonic() - began < 3.0


def test_a_modular_pipeline_index_is_discoverable(h3_modular):
    # A dense MiniMax-H3 directory carries modular_model_index.json, which the video loader opens.
    assert mas.resolve_local_media_model("MiniMaxAI/MiniMax-H3", task = mas.VIDEO_TASK) is not None


@pytest.mark.parametrize("resident", ["repo id", "path"])
def test_a_resident_h3_reference_partition_does_not_answer_a_plain_request(
    h3_modular, enabled, backend, loads, resident
):
    # An auto-load takes the default keyframe denoiser, so a resident ref2va is a different build.
    backend.repo_id = "MiniMaxAI/MiniMax-H3" if resident == "repo id" else str(h3_modular)
    backend.h3_task = "ref2va"

    _switch("MiniMaxAI/MiniMax-H3", owner = arb.VIDEO, openai_errors = False)

    assert [pick.model_id for _owner, pick in loads] == ["MiniMaxAI/MiniMax-H3"]


def test_a_bare_id_takes_a_root_variant_over_a_qualified_one(catalog, tmp_path):
    # A plain local load always takes the root, so a bare id must not pick a subdirectory build.
    repo = tmp_path / "flux-gguf"
    (repo / "distilled").mkdir(parents = True)
    (repo / "flux1-Q4_K_M.gguf").write_bytes(b"\0")
    (repo / "distilled" / "flux1-Q8_0.gguf").write_bytes(b"\0")
    catalog.append(_info("city96/FLUX.1-dev-gguf", repo, task = mas.IMAGE_TASK))

    bare = mas.resolve_local_media_model("city96/FLUX.1-dev-gguf", task = mas.IMAGE_TASK)

    assert bare.gguf_filename == "flux1-Q4_K_M.gguf"


def test_setup_keeps_the_gate_and_lock_after_the_caller_gives_up(
    flux, enabled, backend, monkeypatch
):
    # Shielding alone let the caller unwind mid-setup, so an orphaned switch could cut a generation.

    started = asyncio.Event()
    release = asyncio.Event()

    async def _slow_setup(
        owner,
        pick,
        current_subject,
        hf_token = None,
    ):
        started.set()
        await release.wait()

    async def _drive():
        # Warm the path first: a cold scan alone can exceed the shrunken 0.3s budget.
        warmed = asyncio.Event()

        async def _quick_setup(
            owner,
            pick,
            current_subject,
            hf_token = None,
        ):
            warmed.set()

        monkeypatch.setattr(mas, "_start_load", _quick_setup)
        with contextlib.suppress(HTTPException):
            await mas.maybe_auto_switch_media_model(
                "black-forest-labs/FLUX.1-dev",
                owner = arb.DIFFUSION,
                current_subject = "test-user",
                openai_errors = True,
            )
        assert warmed.is_set(), (
            "the warm pass never reached _start_load at the production budget, so the "
            "timed run below cannot be measuring what this test is about"
        )

        monkeypatch.setattr(mas, "_SWITCH_BUDGET_S", 0.3)
        monkeypatch.setattr(mas, "_start_load", _slow_setup)
        task = asyncio.ensure_future(
            mas.maybe_auto_switch_media_model(
                "black-forest-labs/FLUX.1-dev",
                owner = arb.DIFFUSION,
                current_subject = "test-user",
                openai_errors = True,
            )
        )
        with pytest.raises(HTTPException) as excinfo:
            await task
        assert excinfo.value.status_code == 503
        assert started.is_set()
        assert keepwarm._TRACKERS[arb.DIFFUSION].gate.locked()
        assert mas.switch_lock(arb.DIFFUSION).locked()
        release.set()
        for _ in range(200):
            await asyncio.sleep(0.01)
            if not keepwarm._TRACKERS[arb.DIFFUSION].gate.locked():
                break
        assert not keepwarm._TRACKERS[arb.DIFFUSION].gate.locked()
        assert not mas.switch_lock(arb.DIFFUSION).locked()

    asyncio.run(_drive())


def test_a_request_parked_on_the_held_gate_does_not_abort_the_switch(
    flux, enabled, backend, loads, monkeypatch
):
    # A newcomer blocked on the gate is counted pending and must not abort an idle switch.
    backend.repo_id = "Qwen/Qwen-Image"
    tracker = mk._TRACKERS[arb.DIFFUSION]
    monkeypatch.setattr(tracker, "_pending", 1)

    _switch("black-forest-labs/FLUX.1-dev")

    assert [pick.model_id for _owner, pick in loads] == ["black-forest-labs/FLUX.1-dev"]


def test_a_ref2va_checkpoint_expects_its_own_partition(catalog, enabled, tmp_path, backend, loads):
    # The native backend publishes ref2va for a minimax_h3_ref2va denoiser.
    (tmp_path / "minimax_h3_ref2va-Q4_K_M.gguf").write_bytes(b"\0")
    catalog.append(
        _gguf_info(
            "minimax_h3_ref2va-Q4_K_M",
            tmp_path / "minimax_h3_ref2va-Q4_K_M.gguf",
            task = mas.VIDEO_TASK,
        )
    )
    backend.repo_id = str(tmp_path)
    backend.gguf_variant = "Q4_K_M"
    backend.model_kind = "gguf"
    backend.h3_task = "ref2va"

    _switch("minimax_h3_ref2va-Q4_K_M", owner = arb.VIDEO, openai_errors = False)

    assert loads == []


def test_a_local_video_pipeline_is_still_planned(h3_modular, enabled, backend, loads):
    # A local MiniMax-H3 modular pipeline pulls a hosted conditioner, so on-disk is not complete.
    backend.missing_bytes = 27_000_000_000

    with pytest.raises(HTTPException) as excinfo:
        _switch("MiniMaxAI/MiniMax-H3", owner = arb.VIDEO, openai_errors = False)

    assert excinfo.value.status_code == 409
    assert loads == []


def test_every_backend_call_the_video_route_makes_exists_on_the_backend():
    """Route calls to backend.<name> must exist on VideoBackend; mocked route tests would never notice."""
    import ast
    import inspect

    import routes.video as video_route
    from core.inference.video import VideoBackend

    tree = ast.parse(inspect.getsource(video_route))
    asked = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "backend"
        and isinstance(node.ctx, ast.Load)
    }
    assert asked, "no backend calls found -- the route was restructured, so this guard is blind"
    missing = sorted(name for name in asked if not hasattr(VideoBackend, name))
    assert not missing, f"routes/video.py calls backend methods that do not exist: {missing}"


def test_the_video_load_route_records_provenance_without_raising(monkeypatch):
    # Both load routes call provenance positionally, so signature drift 500s every load.

    backend = _video_load_backend(
        validate_load_request = lambda *a, **k: _a_real_video_family(),
        begin_load = lambda *a, **k: {"loaded": False, "repo_id": None},
    )
    monkeypatch.setattr(video_module, "get_video_backend", lambda: backend)
    monkeypatch.setattr(video_module, "resolve_video_model_kind", lambda *a, **k: "gguf")
    monkeypatch.setattr(video_module, "assert_video_precision_available", lambda *a, **k: None)
    monkeypatch.setattr("routes.video._guard_video_load_against_training", lambda: None)
    monkeypatch.setattr("routes.video._selected_gpu_ordinal", _async_none)
    import core.inference.diffusion_device as device_module

    monkeypatch.setattr(
        device_module,
        "resolve_diffusion_device_target",
        lambda: types.SimpleNamespace(device = "cpu"),
    )

    resp = _client(video_router, "/api/inference").post(
        "/api/inference/video/load",
        json = {
            "model_path": "unsloth/Wan2.2-GGUF",
            "gguf_filename": "wan-Q4_K_M.gguf",
            "model_kind": "gguf",
        },
    )

    assert resp.status_code == 200, resp.text
    assert mk.loaded_by_user_action(arb.VIDEO, "unsloth/Wan2.2-GGUF", "Q4_K_M") is True


async def _async_none(*args, **kwargs):
    return None


async def _lock_is_held(owner):
    return mas.switch_lock(owner).locked()


@pytest.mark.parametrize("busy", ["other media backend", "chat"])
def test_a_switch_waits_for_work_the_gpu_handoff_would_cancel(
    flux, enabled, backend, loads, monkeypatch, takes_the_gpu, busy
):
    # The arbiter's cross-owner handoff unloads whoever holds the GPU, cancelling their work.
    monkeypatch.setattr(mas, "_DRAIN_WAIT_S", 0.3)
    if busy == "chat":
        monkeypatch.setattr(backends, "chat_busy", lambda *a, **k: True)
    else:
        monkeypatch.setattr(backends, "other_backend_busy", lambda owner: True)

    with pytest.raises(HTTPException) as excinfo:
        _switch("black-forest-labs/FLUX.1-dev")

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_local_hidream_is_refused_while_its_encoder_is_incomplete(
    hidream, enabled, backend, loads, monkeypatch
):
    # HiDream loads a separate ~16 GB encoder repo, so a directory on disk is not complete.
    monkeypatch.setattr(locality, "encoder_repo_complete", lambda repo_id: False)

    with pytest.raises(HTTPException) as excinfo:
        _switch("HiDream-ai/HiDream-I1-Dev")

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_local_hidream_is_accepted_once_its_encoder_is_cached(
    hidream, enabled, backend, loads, monkeypatch
):
    monkeypatch.setattr(locality, "encoder_repo_complete", lambda repo_id: True)

    def _explode(model_path, **kwargs):
        raise AssertionError("a local pipeline must not be planned against the Hub")

    backend.download_plan = _explode

    _switch("HiDream-ai/HiDream-I1-Dev")

    assert [pick.model_id for _owner, pick in loads] == ["HiDream-ai/HiDream-I1-Dev"]


def test_a_cpu_load_does_not_wait_on_chat_or_the_other_backend(
    flux, enabled, backend, loads, monkeypatch
):
    # A CPU diffusion load frees ownership, so nothing is evicted; patch both bindings.
    monkeypatch.setattr(backends, "load_takes_the_gpu", lambda: False)
    monkeypatch.setattr(mas, "load_takes_the_gpu", lambda: False)
    monkeypatch.setattr(backends, "chat_busy", lambda *a, **k: True)
    monkeypatch.setattr(backends, "other_backend_busy", lambda owner: True)
    monkeypatch.setattr(mk._TRACKERS[arb.VIDEO], "_inflight", 1)

    _switch("black-forest-labs/FLUX.1-dev")

    assert [pick.model_id for _owner, pick in loads] == ["black-forest-labs/FLUX.1-dev"]


def test_a_stalled_gate_does_not_pin_the_switch_lock(
    flux, enabled, backend, monkeypatch, takes_the_gpu
):
    # Gate acquisition precedes the non-cancellable phase so the lock cannot outlive the budget.

    monkeypatch.setattr(mas, "_SWITCH_BUDGET_S", 0.4)
    keepwarm._TRACKERS[arb.VIDEO].gate.acquire()
    try:
        began = time.monotonic()
        with pytest.raises(HTTPException) as excinfo:
            _switch("black-forest-labs/FLUX.1-dev")
        assert excinfo.value.status_code == 503
        assert time.monotonic() - began < 3.0
        # The lock is per running loop, so its release is asserted inside one.
        assert not asyncio.run(_lock_is_held(arb.DIFFUSION))
    finally:
        keepwarm._TRACKERS[arb.VIDEO].gate.release()


def test_two_switches_on_different_backends_do_not_refuse_each_other(
    flux, enabled, backend, loads, monkeypatch
):
    # Each switcher is counted on its own backend, so without discounting both saw the other as busy.
    backend.repo_id = "Qwen/Qwen-Image"
    monkeypatch.setattr(mas, "_DRAIN_WAIT_S", 0.5)
    monkeypatch.setattr(mk._TRACKERS[arb.VIDEO], "_inflight", 1)

    with mas.note_switcher(arb.VIDEO):
        _switch("black-forest-labs/FLUX.1-dev")

    assert [pick.model_id for _owner, pick in loads] == ["black-forest-labs/FLUX.1-dev"]


def test_the_ltx23_extras_check_names_the_exact_companions(tmp_path, monkeypatch):
    # The extras repo also holds checkpoints, so any weight file proves nothing about the companions.
    import core.inference.video_ltx2 as ltx2
    import core.inference.video_families as video_families

    checkpoint = tmp_path / "generic-Q4_K_M.gguf"
    checkpoint.write_bytes(b"\0")
    pick = mas.MediaModelPick("local/ltx", str(tmp_path), checkpoint.name, "gguf")
    monkeypatch.setattr(
        video_families, "detect_video_family", lambda *a, **k: types.SimpleNamespace(name = "ltx-2")
    )
    monkeypatch.setattr(ltx2, "is_ltx23_checkpoint", lambda path: True)
    monkeypatch.setattr(ltx2, "ltx23_extras_files", lambda path: ("a.safetensors", "b.safetensors"))
    asked: list = []

    def _holds(repo_id, files):
        asked.append(tuple(files))
        return False

    monkeypatch.setattr(families, "cache_holds_files", _holds)

    assert locality.hidden_ltx23_extras(arb.VIDEO, pick) is True
    assert asked == [("a.safetensors", "b.safetensors")]


def test_the_chat_probe_counts_a_parked_switcher_once(monkeypatch):
    # A waiter is marked inside its own switch, so counting both double-discounts it.
    monkeypatch.setattr(chat, "other_inference_request_count", lambda **kw: 2)
    with mas.note_switcher(arb.DIFFUSION), mas.note_switcher(arb.VIDEO):
        with mas.note_waiter(arb.VIDEO):
            assert backends.chat_busy() is True


def test_a_sharded_encoder_without_its_index_is_incomplete(monkeypatch):
    # One shard and no index is an interrupted pull of an always-sharded repo.

    monkeypatch.setattr(families, "_upstream_is_cached", lambda *a, **k: True)
    monkeypatch.setattr(locality, "_cached_snapshot_file", lambda repo, name: None)

    assert locality.encoder_repo_complete("unsloth/Meta-Llama-3.1-8B-Instruct") is False
    assert locality.encoder_repo_complete("org/unsharded-encoder") is True


def test_an_edit_only_single_file_directory_is_refused(catalog, enabled, tmp_path, backend, loads):
    # The load route treats the directory as single_file, so the guard must see that filename.
    directory = tmp_path / "mystuff"
    directory.mkdir()
    (directory / "qwen_image_edit_2509_fp8.safetensors").write_bytes(b"\0")
    catalog.append(_info("local/edit", directory, task = mas.IMAGE_TASK))
    backend.repo_id = "Qwen/Qwen-Image"

    with pytest.raises(HTTPException) as excinfo:
        _switch("local/edit")

    assert excinfo.value.status_code == 400
    assert loads == []


def test_a_model_unloaded_during_resolution_is_not_reported_as_resident(
    flux, enabled, backend, loads, monkeypatch
):
    # The pre-resolution snapshot can be a budget old, so an idle unload must not cause a 503.
    backend.repo_id = str(flux)
    original = mas.resolve_local_media_model

    def _unload_midway(name, *, task):
        backend.repo_id = None
        return original(name, task = task)

    monkeypatch.setattr(mas, "resolve_local_media_model", _unload_midway)

    _switch("black-forest-labs/FLUX.1-dev")

    assert [pick.model_id for _owner, pick in loads] == ["black-forest-labs/FLUX.1-dev"]


def test_the_images_route_switches_before_it_checks_what_is_loaded(monkeypatch):
    import core.inference.image_gallery as gallery_module
    from routes.inference import router

    calls: list = []

    async def _switch_stub(
        requested_model,
        *,
        owner,
        current_subject,
        openai_errors,
        hf_token = None,
        before_switch = None,
    ):
        calls.append((requested_model, owner, openai_errors, hf_token))

    monkeypatch.setattr(mas, "maybe_auto_switch_media_model", _switch_stub)

    class _Backend:
        is_loaded = True

        def status(self):
            return {"loaded": True, "repo_id": "unsloth/Z-Image-Turbo-GGUF", "base_repo": None}

        def generate(self, **kwargs):
            return {"images": [object()], "seed": 1, "repo_id": "unsloth/Z-Image-Turbo-GGUF"}

    backend = _Backend()
    monkeypatch.setattr(diffusion_module, "get_diffusion_backend", lambda: backend)
    monkeypatch.setattr(
        gallery_module,
        "save",
        lambda image, meta: {
            **meta,
            "id": "img0",
            "url": "/api/inference/images/gallery/img0/file",
        },
    )

    resp = _client(router, "/v1").post(
        "/v1/images/generations",
        json = {"prompt": "p", "size": "256x256", "model": "black-forest-labs/FLUX.1-dev"},
        headers = {"X-Unsloth-HF-Token": "hf_abc"},
    )

    assert resp.status_code == 200
    assert calls == [("black-forest-labs/FLUX.1-dev", arb.DIFFUSION, True, "hf_abc")]


def test_a_lone_unlabelled_gguf_is_not_reloaded_on_every_request(
    catalog, enabled, tmp_path, backend, loads
):
    # An unlabelled file and the backend both publish an empty quant token, so they match.
    checkpoint = tmp_path / "plain.gguf"
    checkpoint.write_bytes(b"\0")
    catalog.append(_info("local/plain", checkpoint, task = mas.IMAGE_TASK, model_format = "gguf"))

    _switch("local/plain")
    _switch("local/plain")

    assert [pick.model_id for _owner, pick in loads] == ["local/plain"]


def test_a_setup_refusal_after_the_caller_gives_up_is_not_reported_as_unretrieved(
    flux, enabled, backend, monkeypatch, caplog
):
    # Setup keeps running after the budget and may raise, so its exception must be consumed.
    monkeypatch.setattr(mas, "_SWITCH_BUDGET_S", 0.3)
    release = asyncio.Event()

    async def _refuses_late(
        owner,
        pick,
        current_subject,
        hf_token = None,
    ):
        await release.wait()
        raise HTTPException(status_code = 409, detail = "busy")

    monkeypatch.setattr(mas, "_start_load", _refuses_late)

    async def _drive():
        with pytest.raises(HTTPException) as excinfo:
            await mas.maybe_auto_switch_media_model(
                "black-forest-labs/FLUX.1-dev",
                owner = arb.DIFFUSION,
                current_subject = "test-user",
                openai_errors = True,
            )
        assert excinfo.value.status_code == 503
        release.set()
        for _ in range(200):
            await asyncio.sleep(0.01)
            if not mas.switch_lock(arb.DIFFUSION).locked():
                break

    with caplog.at_level(logging.ERROR, logger = "asyncio"):
        asyncio.run(_drive())
        gc.collect()

    assert "never retrieved" not in caplog.text


def test_a_pre_switch_refusal_evicts_nothing(flux, enabled, backend, loads):
    seen: list = []

    def _refuse(pick):
        seen.append(pick.model_id)
        raise HTTPException(status_code = 422, detail = "no")

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(
            mas.maybe_auto_switch_media_model(
                "black-forest-labs/FLUX.1-dev",
                owner = arb.DIFFUSION,
                current_subject = "test-user",
                openai_errors = True,
                before_switch = _refuse,
            )
        )

    assert excinfo.value.status_code == 422
    assert seen == ["black-forest-labs/FLUX.1-dev"]
    assert loads == []


@pytest.mark.parametrize(
    ("pick", "request_body", "status", "fragment"),
    [
        (
            ("unsloth/Wan2.2-T2V-A14B-GGUF", None),
            {"width": 512, "height": 512},
            422,
            "not a supported resolution",
        ),
        (
            ("unsloth/MiniMax-H3-GGUF", "ref2va/minimax_h3_ref2va-Q4_K_M.gguf"),
            {"first_frame": "data:image/png;base64,AAAA"},
            400,
            "Ref2VA partition",
        ),
    ],
)
def test_the_video_route_refuses_what_the_target_cannot_serve(
    monkeypatch, pick, request_body, status, fragment
):
    # begin_generate would refuse too, but only after evicting the resident model and loading.

    generated: list = []
    path, filename = pick

    async def _switch_stub(
        requested_model,
        *,
        before_switch = None,
        **kwargs,
    ):
        before_switch(index.MediaModelPick(requested_model, path, filename, "gguf"))

    monkeypatch.setattr(mas, "maybe_auto_switch_media_model", _switch_stub)

    class _Backend:
        def begin_generate(self, **kwargs):
            generated.append(kwargs)

    monkeypatch.setattr(video_module, "get_video_backend", lambda: _Backend())

    resp = _client(video_router, "/api/inference").post(
        "/api/inference/video/generate",
        json = {"prompt": "a sloth", "model": path, **request_body},
    )

    assert resp.status_code == status
    assert fragment in resp.json()["detail"]
    assert generated == []


def test_an_encoder_missing_its_config_is_incomplete(monkeypatch):
    # The encoder is built from the whole repo, so missing config.json still reaches the Hub.

    monkeypatch.setattr(families, "_upstream_is_cached", lambda *a, **k: True)
    monkeypatch.setattr(locality, "_cached_snapshot_file", lambda repo, name: None)
    held: list = []
    monkeypatch.setattr(families, "cache_holds_files", lambda repo, names: held == names)

    held = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    assert locality.encoder_repo_complete("org/unsharded-encoder") is True
    held = ["config.json"]
    assert locality.encoder_repo_complete("org/unsharded-encoder") is False


def test_a_generically_named_ltx23_checkpoint_is_still_header_checked(
    catalog, enabled, tmp_path, backend, loads, monkeypatch
):
    import core.inference.video_ltx2 as ltx2
    from core.inference.video_families import detect_video_family

    checkpoint = tmp_path / "model-Q4_K_M.gguf"
    checkpoint.write_bytes(b"\0")
    catalog.append(_info("local/generic", checkpoint, task = mas.VIDEO_TASK, model_format = "gguf"))
    monkeypatch.setattr(video_module, "_picked_gguf_arch", lambda repo_id, gguf_filename: "ltxv")
    monkeypatch.setattr(ltx2, "is_ltx23_checkpoint", lambda path: True)
    monkeypatch.setattr(ltx2, "ltx23_extras_files", lambda path: ("vae.safetensors",))
    monkeypatch.setattr(
        "core.inference.diffusion_families.cache_holds_files", lambda repo, names: False
    )
    assert detect_video_family("local/generic") is None

    with pytest.raises(HTTPException) as excinfo:
        _switch("local/generic", owner = arb.VIDEO, openai_errors = False)

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_pipeline_is_planned_by_its_index_not_its_directory_name(
    catalog, enabled, tmp_path, backend, loads, monkeypatch
):
    # detect_family_for_pick reads model_index.json before any name-based guess.
    pipeline = tmp_path / "flux.1"
    pipeline.mkdir()
    (pipeline / "model_index.json").write_text('{"_class_name": "HiDreamImagePipeline"}')
    catalog.append(_info("local/flux.1", pipeline, task = mas.IMAGE_TASK))
    monkeypatch.setattr(locality, "encoder_repo_complete", lambda repo_id: False)

    with pytest.raises(HTTPException) as excinfo:
        _switch("local/flux.1")

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_gguf_the_loader_cannot_open_is_not_advertised(catalog, tmp_path):
    # Scan a non-active HF cache by snapshot path; never unwrap to a repo id, or it re-downloads.
    _repo_dir, snapshot = _hf_cache_repo(
        tmp_path, "unsloth/Z-Image-Turbo-GGUF", files = ["z-image-turbo-Q4_K_S.gguf"]
    )
    catalog.append(_gguf_image_info("unsloth/Z-Image-Turbo-GGUF", snapshot))

    assert mas.resolve_local_media_model("unsloth/Z-Image-Turbo-GGUF", task = mas.IMAGE_TASK) is None
    assert mas.available_media_model_ids(mas.IMAGE_TASK) == []


def test_a_cpu_switch_does_not_hold_the_gates_it_cannot_evict_behind(
    flux, enabled, backend, loads, monkeypatch
):
    # A CPU load takes no GPU ownership, so it must not wait on or hold chat's lifecycle gate.

    monkeypatch.setattr(backends, "load_takes_the_gpu", lambda: False)
    monkeypatch.setattr(mas, "load_takes_the_gpu", lambda: False)
    held: list = []

    def _gate():
        held.append(True)
        raise AssertionError("a cpu switch must not wait on the chat lifecycle gate")

    monkeypatch.setattr(chat, "inference_lifecycle_gate", _gate)

    _switch("black-forest-labs/FLUX.1-dev")

    assert [pick.model_id for _owner, pick in loads] == ["black-forest-labs/FLUX.1-dev"]
    assert held == []


@contextlib.contextmanager
def _chat_loading():
    """A chat load in flight, as the real one shows it: chat's load lock held."""
    assert chat._load_lock.acquire(blocking = False)
    try:
        yield
    finally:
        chat._load_lock.release()


@pytest.mark.parametrize("openai_errors", [False, True])
def test_always_refuses_behind_a_chat_load_without_waiting(
    flux, enabled, takes_the_gpu, backend, loads, monkeypatch, openai_errors
):
    # Under Always the chat load's GPUs aren't known yet, so it overlaps every card: the switch
    # answers the retryable 409 at once instead of queueing on chat's gate behind the load.
    import core.inference.gpu_residency as residency

    monkeypatch.setattr(residency, "current_policy", lambda: "always")
    # The chat load has claimed the GPU.
    monkeypatch.setattr(arb, "_owner", arb.CHAT)
    monkeypatch.setattr(arb, "_residents", {arb.CHAT: None})

    def _gate():
        raise AssertionError("an Always switch must not wait behind a chat load")

    monkeypatch.setattr(chat, "inference_lifecycle_gate", _gate)

    with _chat_loading():
        began = time.monotonic()
        with pytest.raises(HTTPException) as excinfo:
            _switch("black-forest-labs/FLUX.1-dev", openai_errors = openai_errors)
        elapsed = time.monotonic() - began

    assert excinfo.value.status_code == 409
    assert excinfo.value.headers["Retry-After"] == "15"
    detail = excinfo.value.detail
    if openai_errors:
        assert detail["error"]["code"] == "gpu_busy"
    else:
        assert detail["error"] == "gpu_busy"
        assert detail["retry_after"] == 15
        assert isinstance(detail["message"], str)
        assert set(detail) == {"error", "message", "retry_after"}
        assert "is set to Always" not in detail["message"]
        assert "is set to keep loaded" not in detail["message"]
    assert loads == []
    assert elapsed < 5.0
    # The switch's locks went back with the refusal.
    assert not asyncio.run(_lock_is_held(arb.DIFFUSION))


def test_fit_keeps_todays_wait_behind_a_chat_load(
    flux, enabled, takes_the_gpu, backend, loads, monkeypatch
):
    # Only Always refuses: under fit the switch still queues on chat's lifecycle gate, and a
    # load that holds it past the budget ends in today's 503.
    import core.inference.gpu_residency as residency

    monkeypatch.setattr(residency, "current_policy", lambda: "fit")
    monkeypatch.setattr(mas, "_SWITCH_BUDGET_S", 0.4)
    assert chat._lifecycle_lock.acquire(blocking = False)
    try:
        with _chat_loading():
            with pytest.raises(HTTPException) as excinfo:
                _switch("black-forest-labs/FLUX.1-dev")
    finally:
        chat._lifecycle_lock.release()

    assert excinfo.value.status_code == 503
    assert loads == []


@pytest.mark.parametrize("claim", [{}, {arb.CHAT: frozenset({0})}])
def test_always_waits_behind_a_cpu_or_placed_chat_load(
    flux, enabled, takes_the_gpu, backend, loads, monkeypatch, claim
):
    # A CPU chat load never claims the GPU, and one on known GPUs is checked for overlap by the
    # arbiter, so the switch queues on chat's gate as under fit instead of answering the 409.
    import core.inference.gpu_residency as residency

    monkeypatch.setattr(residency, "current_policy", lambda: "always")
    monkeypatch.setattr(arb, "_owner", arb.CHAT if claim else None)
    monkeypatch.setattr(arb, "_residents", dict(claim))
    monkeypatch.setattr(mas, "_SWITCH_BUDGET_S", 0.4)
    assert chat._lifecycle_lock.acquire(blocking = False)
    try:
        with _chat_loading():
            with pytest.raises(HTTPException) as excinfo:
                _switch("black-forest-labs/FLUX.1-dev")
    finally:
        chat._lifecycle_lock.release()

    assert excinfo.value.status_code == 503
    assert loads == []


def test_cpu_switch_ignores_a_chat_load_under_always(flux, enabled, backend, loads, monkeypatch):
    # A CPU load evicts nothing on the GPU, so a chat load there is no reason to refuse it.
    import core.inference.gpu_residency as residency

    monkeypatch.setattr(backends, "load_takes_the_gpu", lambda: False)
    monkeypatch.setattr(mas, "load_takes_the_gpu", lambda: False)
    monkeypatch.setattr(residency, "current_policy", lambda: "always")

    with _chat_loading():
        _switch("black-forest-labs/FLUX.1-dev")

    assert [pick.model_id for _owner, pick in loads] == ["black-forest-labs/FLUX.1-dev"]


@pytest.mark.parametrize("api", [False, True])
@pytest.mark.parametrize(
    "size, explicit, refusal",
    [((512, 64), False, "1:4 to 4:1"), ((4097, 16), True, "4096px"), ((512, 64), True, None)],
)
def test_ltx25_start_frame_checked_before_switch(
    api, size, explicit, refusal, catalog, enabled, tmp_path, backend, loads, monkeypatch
):
    import base64
    import io
    from PIL import Image
    from routes import video as routes

    target = "unsloth/LTX-2.5-GGUF"
    repo, _ = _hf_cache_repo(
        tmp_path, target, files = ["ltx-2.5-22b-distilled-transformer-Q4_K_M.gguf"]
    )
    catalog.append(_gguf_image_info(target, repo, task = mas.VIDEO_TASK))
    backend.repo_id = "other/resident"
    state = types.SimpleNamespace(family = _a_real_video_family("ltx-2.5"), h3_task = None)
    engine = _video_load_backend(generation_snapshot = lambda: (backend.status(), state))
    engine._state = state
    monkeypatch.setattr(video_module, "get_video_backend", lambda: engine)
    opened = []
    original_open = Image.open

    def count_open(*args, **kwargs):
        opened.append(1)
        return original_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", count_open)
    if not refusal:

        def reserve(**kw):
            assert kw.get("decoded_reference_images") is None
            return {"width": 768, "height": 512}

        monkeypatch.setattr(engine, "begin_generate", reserve)
        monkeypatch.setattr(routes, "_remember_job", lambda job: None)
        monkeypatch.setattr(routes, "_note_generation_account", lambda: None)

    buf = io.BytesIO()
    Image.new("RGB", size).save(buf, format = "PNG")
    image = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    body = {"prompt": "waves", "model": target}
    if api:
        body["input_reference"] = {"image_url": image}
        if explicit:
            body["size"] = "768x512"
        resp = _client(routes.openai_router, "/v1").post("/v1/videos", json = body)
    else:
        body["first_frame"] = image
        if explicit:
            body.update(width = 768, height = 512)
        resp = _client(video_router, "/api/inference").post(
            "/api/inference/video/generate", json = body
        )
    if refusal:
        assert resp.status_code == 400 and refusal in resp.text, resp.text
        if api:
            assert resp.json()["error"]["param"] == "input_reference"
        assert not loads and backend.repo_id == "other/resident"
        assert len(opened) == 1
    else:
        assert resp.status_code == 200 and len(loads) == 1, resp.text


def test_the_video_route_refuses_a_flow_control_the_target_does_not_expose(monkeypatch):
    generated: list = []

    async def _switch_stub(
        requested_model,
        *,
        before_switch = None,
        **kwargs,
    ):
        before_switch(index.MediaModelPick(requested_model, "Lightricks/LTX-Video-2", None, None))

    monkeypatch.setattr(mas, "maybe_auto_switch_media_model", _switch_stub)

    class _Backend:
        def begin_generate(self, **kwargs):
            generated.append(kwargs)

    monkeypatch.setattr(video_module, "get_video_backend", lambda: _Backend())

    resp = _client(video_router, "/api/inference").post(
        "/api/inference/video/generate",
        json = {
            "prompt": "a sloth",
            "model": "Lightricks/LTX-Video-2",
            "audio_flow_shift": 3.0,
        },
    )

    assert resp.status_code == 400
    assert "audio_flow_shift" in resp.json()["detail"]
    assert generated == []


def test_an_incomplete_local_pipeline_is_refused_before_the_resident_model_goes(
    catalog, enabled, tmp_path, backend, loads
):
    # A half-copied pipeline still has model_index.json, so check that every component has weights.
    pipeline = tmp_path / "z-image"
    (pipeline / "vae").mkdir(parents = True)
    (pipeline / "vae" / "config.json").write_text("{}")
    (pipeline / "model_index.json").write_text(
        '{"_class_name": "ZImagePipeline", "vae": ["diffusers", "AutoencoderKL"],'
        ' "transformer": ["diffusers", "ZImageTransformer2DModel"]}'
    )
    catalog.append(_info("Tongyi-MAI/Z-Image-Turbo", pipeline, task = mas.IMAGE_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("Tongyi-MAI/Z-Image-Turbo")

    assert excinfo.value.status_code == 409
    assert excinfo.value.detail["error"]["code"] == "model_not_downloaded"
    assert loads == []


def test_a_complete_local_pipeline_still_needs_no_plan(catalog, enabled, tmp_path, backend, loads):
    pipeline = tmp_path / "z-image"
    for component in ("vae", "transformer"):
        (pipeline / component).mkdir(parents = True)
        (pipeline / component / "config.json").write_text("{}")
        (pipeline / component / "model.safetensors").write_bytes(b"\0")
    (pipeline / "model_index.json").write_text(
        '{"_class_name": "ZImagePipeline", "vae": ["diffusers", "AutoencoderKL"],'
        ' "transformer": ["diffusers", "ZImageTransformer2DModel"],'
        ' "safety_checker": [null, null]}'
    )
    catalog.append(_info("Tongyi-MAI/Z-Image-Turbo", pipeline, task = mas.IMAGE_TASK))

    def _explode(model_path, **kwargs):
        raise AssertionError("a complete local pipeline must not be planned against the Hub")

    backend.download_plan = _explode

    _switch("Tongyi-MAI/Z-Image-Turbo")

    assert [pick.model_id for _owner, pick in loads] == ["Tongyi-MAI/Z-Image-Turbo"]


def test_a_sharded_component_missing_a_shard_is_refused(catalog, enabled, tmp_path, backend, loads):
    # The component's own weight index names a missing shard, which from_pretrained would fetch.
    pipeline = tmp_path / "z-image"
    (pipeline / "transformer").mkdir(parents = True)
    (pipeline / "transformer" / "config.json").write_text("{}")
    (pipeline / "transformer" / "model-00001-of-00002.safetensors").write_bytes(b"\0")
    (pipeline / "transformer" / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a": "model-00001-of-00002.safetensors",'
        ' "b": "model-00002-of-00002.safetensors"}}'
    )
    (pipeline / "model_index.json").write_text(
        '{"_class_name": "ZImagePipeline",'
        ' "transformer": ["diffusers", "ZImageTransformer2DModel"]}'
    )
    catalog.append(_info("Tongyi-MAI/Z-Image-Turbo", pipeline, task = mas.IMAGE_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("Tongyi-MAI/Z-Image-Turbo")

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_native_h3_target_refuses_an_audio_shift_sd_cpp_cannot_apply(monkeypatch):
    # A MiniMax-H3 GGUF always loads via sd.cpp with a fixed audio shift, known before the switch.

    generated: list = []

    async def _switch_stub(
        requested_model,
        *,
        before_switch = None,
        **kwargs,
    ):
        before_switch(
            index.MediaModelPick(
                requested_model,
                "unsloth/MiniMax-H3-GGUF",
                "minimax_h3_fl2va-Q4_K_M.gguf",
                "gguf",
            )
        )

    monkeypatch.setattr(mas, "maybe_auto_switch_media_model", _switch_stub)

    class _Backend:
        def begin_generate(self, **kwargs):
            generated.append(kwargs)

    monkeypatch.setattr(video_module, "get_video_backend", lambda: _Backend())

    resp = _client(video_router, "/api/inference").post(
        "/api/inference/video/generate",
        json = {
            "prompt": "a sloth",
            "model": "unsloth/MiniMax-H3-GGUF",
            "audio_flow_shift": 4.0,
        },
    )

    assert resp.status_code == 400
    assert "Diffusers engine" in resp.json()["detail"]
    assert generated == []


def test_a_load_route_refusal_still_carries_the_openai_envelope(monkeypatch):
    # The internal load route raises plain HTTPException; /v1 must still answer in OpenAI shape.
    from routes.inference import router as images_router

    async def _refuses(requested_model, **kwargs):
        raise HTTPException(status_code = 400, detail = "'x/y' is not a supported diffusion model.")

    monkeypatch.setattr(mas, "maybe_auto_switch_media_model", _refuses)

    resp = _client(images_router, "/v1").post(
        "/v1/images/generations",
        json = {"prompt": "p", "size": "256x256", "model": "x/y"},
    )

    assert resp.status_code == 400
    assert resp.json()["error"]["message"] == "'x/y' is not a supported diffusion model."


def test_a_component_holding_only_its_config_is_refused(catalog, enabled, tmp_path, backend, loads):
    pipeline = tmp_path / "z-image"
    (pipeline / "transformer").mkdir(parents = True)
    (pipeline / "transformer" / "config.json").write_text("{}")
    (pipeline / "model_index.json").write_text(
        '{"_class_name": "ZImagePipeline",'
        ' "transformer": ["diffusers", "ZImageTransformer2DModel"]}'
    )
    catalog.append(_info("Tongyi-MAI/Z-Image-Turbo", pipeline, task = mas.IMAGE_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("Tongyi-MAI/Z-Image-Turbo")

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_weightless_component_is_still_accepted(catalog, enabled, tmp_path, backend, loads):
    # Schedulers and processors ship no weights; tokenizers ship none but need their vocabulary.
    pipeline = tmp_path / "z-image"
    (pipeline / "scheduler").mkdir(parents = True)
    (pipeline / "scheduler" / "scheduler_config.json").write_text("{}")
    (pipeline / "tokenizer").mkdir(parents = True)
    (pipeline / "tokenizer" / "tokenizer_config.json").write_text("{}")
    (pipeline / "tokenizer" / "vocab.json").write_text("{}")
    (pipeline / "model_index.json").write_text(
        '{"_class_name": "ZImagePipeline", "scheduler": ["diffusers", "FlowMatchEulerScheduler"],'
        ' "tokenizer": ["transformers", "Qwen2Tokenizer"]}'
    )
    catalog.append(_info("Tongyi-MAI/Z-Image-Turbo", pipeline, task = mas.IMAGE_TASK))

    _switch("Tongyi-MAI/Z-Image-Turbo")

    assert [pick.model_id for _owner, pick in loads] == ["Tongyi-MAI/Z-Image-Turbo"]


def test_a_tokenizer_without_its_vocabulary_is_refused(catalog, enabled, tmp_path, backend, loads):
    # tokenizer_config.json alone builds no tokenizer; from_pretrained would fetch the vocabulary.
    pipeline = tmp_path / "z-image"
    (pipeline / "tokenizer").mkdir(parents = True)
    (pipeline / "tokenizer" / "tokenizer_config.json").write_text("{}")
    (pipeline / "model_index.json").write_text(
        '{"_class_name": "ZImagePipeline", "tokenizer": ["transformers", "Qwen2Tokenizer"]}'
    )
    catalog.append(_info("Tongyi-MAI/Z-Image-Turbo", pipeline, task = mas.IMAGE_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("Tongyi-MAI/Z-Image-Turbo")

    assert excinfo.value.status_code == 409
    assert loads == []


def test_an_incomplete_local_video_pipeline_is_refused_too(
    catalog, enabled, tmp_path, backend, loads
):
    # The video planner omits base files when the local path exists, so check completeness here.
    pipeline = tmp_path / "wan"
    (pipeline / "transformer").mkdir(parents = True)
    (pipeline / "transformer" / "config.json").write_text("{}")
    (pipeline / "model_index.json").write_text(
        '{"_class_name": "WanPipeline", "transformer": ["diffusers", "WanTransformer3DModel"]}'
    )
    catalog.append(_info("Wan-AI/Wan2.2-T2V-A14B", pipeline, task = mas.VIDEO_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("Wan-AI/Wan2.2-T2V-A14B", owner = arb.VIDEO, openai_errors = False)

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_single_file_hidream_still_checks_its_encoder(
    catalog, enabled, tmp_path, backend, loads, monkeypatch
):
    # A standalone checkpoint skipped the encoder check, but single-file assembly loads the Llama repo.
    directory = tmp_path / "hidream-i1-dev"
    directory.mkdir()
    (directory / "hidream-i1-dev.safetensors").write_bytes(b"\0")
    catalog.append(_info("HiDream-ai/HiDream-I1-Dev", directory, task = mas.IMAGE_TASK))
    monkeypatch.setattr(locality, "encoder_repo_complete", lambda repo_id: False)

    with pytest.raises(HTTPException) as excinfo:
        _switch("HiDream-ai/HiDream-I1-Dev")

    assert excinfo.value.status_code == 409
    assert excinfo.value.detail["error"]["code"] == "model_not_downloaded"
    assert loads == []


def test_a_native_h3_target_refuses_max_reference_sizing(monkeypatch):
    # sd.cpp scales every reference to the output pixel area, so 'max' needs Diffusers.

    generated: list = []

    async def _switch_stub(
        requested_model,
        *,
        before_switch = None,
        **kwargs,
    ):
        before_switch(
            index.MediaModelPick(
                requested_model,
                "unsloth/MiniMax-H3-GGUF",
                "ref2va/minimax_h3_ref2va-Q4_K_M.gguf",
                "gguf",
            )
        )

    monkeypatch.setattr(mas, "maybe_auto_switch_media_model", _switch_stub)

    class _Backend:
        def begin_generate(self, **kwargs):
            generated.append(kwargs)

    monkeypatch.setattr(video_module, "get_video_backend", lambda: _Backend())

    resp = _client(video_router, "/api/inference").post(
        "/api/inference/video/generate",
        json = {
            "prompt": "a sloth",
            "model": "unsloth/MiniMax-H3-GGUF",
            "reference_images": ["data:image/png;base64,AAAA"],
            "reference_image_size": "max",
        },
    )

    assert resp.status_code == 400
    assert "Diffusers engine" in resp.json()["detail"]
    assert generated == []


def test_a_modular_component_the_index_keeps_locally_is_checked(
    catalog, enabled, tmp_path, backend, loads
):
    # A modular entry is [library, class, spec]; one with no source is a local subfolder.
    modular = tmp_path / "h3"
    (modular / "transformer").mkdir(parents = True)
    (modular / "transformer" / "config.json").write_text("{}")
    (modular / "modular_model_index.json").write_text(
        '{"transformer": ["diffusers", "MiniMaxH3Transformer3DModel", {}],'
        ' "text_encoder": ["transformers", "Qwen3VLModel",'
        ' {"pretrained_model_name_or_path": "unsloth/MiniMax-H3"}]}'
    )
    catalog.append(_info("MiniMaxAI/MiniMax-H3", modular, task = mas.VIDEO_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("MiniMaxAI/MiniMax-H3", owner = arb.VIDEO, openai_errors = False)

    assert excinfo.value.status_code == 409
    assert loads == []


@pytest.mark.parametrize("cached", [True, False])
def test_a_hosted_modular_component_is_checked_against_the_cache(
    catalog, enabled, tmp_path, backend, loads, monkeypatch, cached
):
    # load_components pulls each repo the modular index names, so hosted ones must be cached.

    cache = tmp_path / "hub"
    component = cache / "models--unsloth--MiniMax-H3" / "snapshots" / ("a" * 40) / "vae"
    if cached:
        component.mkdir(parents = True)
        (component / "config.json").write_text("{}")
        (component / "model.safetensors").write_bytes(b"\0")
    monkeypatch.setattr(diffusion_module, "hub_cache_dir", lambda: str(cache))

    modular = tmp_path / "h3"
    modular.mkdir()
    (modular / "modular_model_index.json").write_text(
        '{"vae": ["diffusers", "AutoencoderKLMiniMaxH3",'
        ' {"pretrained_model_name_or_path": "unsloth/MiniMax-H3", "subfolder": "vae"}]}'
    )
    catalog.append(_info("MiniMaxAI/MiniMax-H3", modular, task = mas.VIDEO_TASK))

    if cached:
        _switch("MiniMaxAI/MiniMax-H3", owner = arb.VIDEO, openai_errors = False)
        assert [pick.model_id for _owner, pick in loads] == ["MiniMaxAI/MiniMax-H3"]
        return

    with pytest.raises(HTTPException) as excinfo:
        _switch("MiniMaxAI/MiniMax-H3", owner = arb.VIDEO, openai_errors = False)
    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_cached_single_checkpoint_the_loader_cannot_open_is_not_advertised(catalog, tmp_path):
    # One checkpoint makes both routes use single_file, whose containment check fails blob symlinks.
    _repo_dir, snapshot = _hf_cache_repo(
        tmp_path, "unsloth/Z-Image-Turbo", files = ["z-image-turbo.safetensors"]
    )
    catalog.append(_info("unsloth/Z-Image-Turbo", snapshot, task = mas.IMAGE_TASK, source = "hf_cache"))

    assert mas.resolve_local_media_model("unsloth/Z-Image-Turbo", task = mas.IMAGE_TASK) is None


def test_a_stalled_load_probe_still_answers_inside_the_budget(flux, enabled, backend, monkeypatch):
    # load_progress can stall, so time it in the loop: asyncio.run joins the executor.
    monkeypatch.setattr(mas, "_SWITCH_BUDGET_S", 0.4)

    async def _start(
        owner,
        pick,
        current_subject,
        hf_token = None,
    ):
        backend.phase = "downloading"
        backend.load_progress = lambda: time.sleep(3) or {"phase": "downloading"}

    monkeypatch.setattr(mas, "_start_load", _start)

    async def _drive():
        began = time.monotonic()
        with pytest.raises(HTTPException) as excinfo:
            await mas.maybe_auto_switch_media_model(
                "black-forest-labs/FLUX.1-dev",
                owner = arb.DIFFUSION,
                current_subject = "test-user",
                openai_errors = True,
            )
        assert excinfo.value.status_code == 503
        assert time.monotonic() - began < 2.0

    asyncio.run(_drive())


def test_setup_that_never_registers_gives_the_gates_back(flux, enabled, backend, monkeypatch):
    # A first-run native install takes minutes, so it must not hold the admission gates.

    monkeypatch.setattr(mas, "_SWITCH_BUDGET_S", 0.3)
    monkeypatch.setattr(mas, "_SETUP_GRACE_S", 0.5)
    release = asyncio.Event()

    async def _never_registers(
        owner,
        pick,
        current_subject,
        hf_token = None,
    ):
        await release.wait()

    monkeypatch.setattr(mas, "_start_load", _never_registers)

    async def _drive():
        with pytest.raises(HTTPException) as excinfo:
            await mas.maybe_auto_switch_media_model(
                "black-forest-labs/FLUX.1-dev",
                owner = arb.DIFFUSION,
                current_subject = "test-user",
                openai_errors = True,
            )
        assert excinfo.value.status_code == 503
        for _ in range(200):
            await asyncio.sleep(0.01)
            if not keepwarm._TRACKERS[arb.DIFFUSION].gate.locked():
                break
        assert not keepwarm._TRACKERS[arb.DIFFUSION].gate.locked()
        assert not mas.switch_lock(arb.DIFFUSION).locked()
        release.set()

    asyncio.run(_drive())


def test_a_superseded_snapshot_does_not_vouch_for_the_active_one(
    catalog, enabled, tmp_path, backend, loads, monkeypatch
):
    # refs/main is what from_pretrained resolves, so an older complete snapshot does not count.

    cache = tmp_path / "hub"
    repo = cache / "models--unsloth--MiniMax-H3"
    old = repo / "snapshots" / ("a" * 40) / "vae"
    old.mkdir(parents = True)
    (old / "config.json").write_text("{}")
    (old / "model.safetensors").write_bytes(b"\0")
    (repo / "snapshots" / ("b" * 40)).mkdir(parents = True)
    (repo / "refs").mkdir(parents = True)
    (repo / "refs" / "main").write_text("b" * 40)
    monkeypatch.setattr(diffusion_module, "hub_cache_dir", lambda: str(cache))

    modular = tmp_path / "h3"
    modular.mkdir()
    (modular / "modular_model_index.json").write_text(
        '{"vae": ["diffusers", "AutoencoderKLMiniMaxH3",'
        ' {"pretrained_model_name_or_path": "unsloth/MiniMax-H3", "subfolder": "vae"}]}'
    )
    catalog.append(_info("MiniMaxAI/MiniMax-H3", modular, task = mas.VIDEO_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("MiniMaxAI/MiniMax-H3", owner = arb.VIDEO, openai_errors = False)

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_root_level_hosted_component_needs_more_than_one_shard(
    catalog, enabled, tmp_path, backend, loads, monkeypatch
):
    # _upstream_is_cached accepts a lone weight file, which an interrupted sharded pull leaves.

    cache = tmp_path / "hub"
    snapshot = cache / "models--unsloth--MiniMax-H3-VAE" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"\0")
    (snapshot / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a": "model-00001-of-00002.safetensors",'
        ' "b": "model-00002-of-00002.safetensors"}}'
    )
    monkeypatch.setattr(diffusion_module, "hub_cache_dir", lambda: str(cache))

    modular = tmp_path / "h3"
    modular.mkdir()
    (modular / "modular_model_index.json").write_text(
        '{"vae": ["diffusers", "AutoencoderKLMiniMaxH3",'
        ' {"pretrained_model_name_or_path": "unsloth/MiniMax-H3-VAE"}]}'
    )
    catalog.append(_info("MiniMaxAI/MiniMax-H3", modular, task = mas.VIDEO_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("MiniMaxAI/MiniMax-H3", owner = arb.VIDEO, openai_errors = False)

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_split_gguf_missing_a_shard_is_not_advertised(catalog, tmp_path):
    # The loader opens sibling shards implicitly, so half a split set must be refused up front.
    (tmp_path / "z-image-Q4_K_M-00001-of-00002.gguf").write_bytes(b"\0")
    catalog.append(
        _gguf_info(
            "z-image",
            tmp_path / "z-image-Q4_K_M-00001-of-00002.gguf",
            task = mas.IMAGE_TASK,
        )
    )

    assert mas.resolve_local_media_model("z-image", task = mas.IMAGE_TASK) is None

    (tmp_path / "z-image-Q4_K_M-00002-of-00002.gguf").write_bytes(b"\0")
    mas.invalidate_index()

    assert mas.resolve_local_media_model("z-image", task = mas.IMAGE_TASK) is not None


def test_a_split_gguf_with_an_empty_shard_is_not_advertised(catalog, tmp_path):
    # An empty shard fails the load like a missing one, so the bare id takes the whole quant.
    repo = tmp_path / "flux-gguf"
    repo.mkdir()
    (repo / "model_index.json").write_text("{}")
    (repo / "flux1-dev-Q8_0.gguf").write_bytes(b"\0")
    (repo / "flux1-dev-Q4_K_M-00001-of-00002.gguf").write_bytes(b"\0")
    (repo / "flux1-dev-Q4_K_M-00002-of-00002.gguf").write_bytes(b"")
    catalog.append(_info("city96/FLUX.1-dev-gguf", repo, task = mas.IMAGE_TASK))

    assert preferred_quant(["Q4_K_M", "Q8_0"]) == "Q4_K_M"
    pinned = mas.resolve_local_media_model("city96/FLUX.1-dev-gguf:Q4_K_M", task = mas.IMAGE_TASK)
    assert pinned is None
    bare = mas.resolve_local_media_model("city96/FLUX.1-dev-gguf", task = mas.IMAGE_TASK)
    assert bare.gguf_filename == "flux1-dev-Q8_0.gguf"


def test_a_pinned_component_revision_is_the_one_checked(
    catalog, enabled, tmp_path, backend, loads, monkeypatch
):
    # ComponentSpec.load fetches a pinned revision, so a complete default snapshot does not count.

    cache = tmp_path / "hub"
    repo = cache / "models--unsloth--MiniMax-H3"
    main = repo / "snapshots" / ("a" * 40) / "vae"
    main.mkdir(parents = True)
    (main / "config.json").write_text("{}")
    (main / "model.safetensors").write_bytes(b"\0")
    (repo / "refs").mkdir(parents = True)
    (repo / "refs" / "main").write_text("a" * 40)
    monkeypatch.setattr(diffusion_module, "hub_cache_dir", lambda: str(cache))

    modular = tmp_path / "h3"
    modular.mkdir()
    (modular / "modular_model_index.json").write_text(
        '{"vae": ["diffusers", "AutoencoderKLMiniMaxH3",'
        ' {"pretrained_model_name_or_path": "unsloth/MiniMax-H3", "subfolder": "vae",'
        ' "revision": "' + "c" * 40 + '"}]}'
    )
    catalog.append(_info("MiniMaxAI/MiniMax-H3", modular, task = mas.VIDEO_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("MiniMaxAI/MiniMax-H3", owner = arb.VIDEO, openai_errors = False)

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_pinned_component_variant_needs_its_own_weights(
    catalog, enabled, tmp_path, backend, loads, monkeypatch
):
    # from_pretrained requests the named variant's files with no fallback to default weights.

    cache = tmp_path / "hub"
    component = cache / "models--unsloth--MiniMax-H3" / "snapshots" / ("a" * 40) / "vae"
    component.mkdir(parents = True)
    (component / "config.json").write_text("{}")
    (component / "diffusion_pytorch_model.safetensors").write_bytes(b"\0")
    monkeypatch.setattr(diffusion_module, "hub_cache_dir", lambda: str(cache))

    modular = tmp_path / "h3"
    modular.mkdir()
    (modular / "modular_model_index.json").write_text(
        '{"vae": ["diffusers", "AutoencoderKLMiniMaxH3",'
        ' {"pretrained_model_name_or_path": "unsloth/MiniMax-H3", "subfolder": "vae",'
        ' "variant": "fp16"}]}'
    )
    catalog.append(_info("MiniMaxAI/MiniMax-H3", modular, task = mas.VIDEO_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("MiniMaxAI/MiniMax-H3", owner = arb.VIDEO, openai_errors = False)

    assert excinfo.value.status_code == 409

    (component / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"\0")
    mas.invalidate_index()
    loads.clear()

    _switch("MiniMaxAI/MiniMax-H3", owner = arb.VIDEO, openai_errors = False)

    assert [pick.model_id for _owner, pick in loads] == ["MiniMaxAI/MiniMax-H3"]


def test_a_local_component_source_is_checked_without_a_subfolder(
    catalog, enabled, tmp_path, backend, loads
):
    empty = tmp_path / "vae-src"
    empty.mkdir()
    modular = tmp_path / "h3"
    modular.mkdir()
    (modular / "modular_model_index.json").write_text(
        '{"vae": ["diffusers", "AutoencoderKLMiniMaxH3",'
        ' {"pretrained_model_name_or_path": "' + str(empty) + '"}]}'
    )
    catalog.append(_info("MiniMaxAI/MiniMax-H3", modular, task = mas.VIDEO_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("MiniMaxAI/MiniMax-H3", owner = arb.VIDEO, openai_errors = False)

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_shard_index_declaring_nothing_is_not_proof(catalog, enabled, tmp_path, backend, loads):
    # An empty weight_map names no shard, so the index alone must not mean complete.
    pipeline = tmp_path / "z-image"
    (pipeline / "transformer").mkdir(parents = True)
    (pipeline / "transformer" / "config.json").write_text("{}")
    (pipeline / "transformer" / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    (pipeline / "model_index.json").write_text(
        '{"_class_name": "ZImagePipeline",'
        ' "transformer": ["diffusers", "ZImageTransformer2DModel"]}'
    )
    catalog.append(_info("Tongyi-MAI/Z-Image-Turbo", pipeline, task = mas.IMAGE_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("Tongyi-MAI/Z-Image-Turbo")

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_cached_split_gguf_missing_a_shard_is_not_advertised(catalog, tmp_path, monkeypatch):
    # An active cache loads by repo id and planners check only the first shard, so check splits here.

    repo_dir, snapshot = _hf_cache_repo(
        tmp_path,
        "unsloth/Z-Image-Turbo-GGUF",
        files = ["z-image-Q4_K_M-00001-of-00002.gguf"],
    )
    monkeypatch.setattr(diffusion_module, "hub_cache_dir", lambda: str(tmp_path))
    catalog.append(_gguf_image_info("unsloth/Z-Image-Turbo-GGUF", repo_dir))

    assert mas.resolve_local_media_model("unsloth/Z-Image-Turbo-GGUF", task = mas.IMAGE_TASK) is None

    (snapshot / "z-image-Q4_K_M-00002-of-00002.gguf").write_bytes(b"\0")
    mas.invalidate_index()

    assert (
        mas.resolve_local_media_model("unsloth/Z-Image-Turbo-GGUF", task = mas.IMAGE_TASK) is not None
    )


def test_chat_admitted_before_the_gate_still_stops_the_switch(
    flux, enabled, backend, loads, monkeypatch, takes_the_gpu
):
    # A chat request admitted after the outer drain's last probe would be killed by the GPU handoff.

    monkeypatch.setattr(mas, "_DRAIN_WAIT_S", 0.3)
    outer = {"done": False}

    def _counted(current_request_counted = True, *, include_pending = True):
        return 1 if outer["done"] else 0

    def _pass_outer_drain(owner, backend_obj, deadline, **kwargs):
        if kwargs.get("count_pending", True):
            outer["done"] = True
        return _real_drain(owner, backend_obj, deadline, **kwargs)

    _real_drain = mas.drain
    monkeypatch.setattr(chat, "other_inference_request_count", _counted)
    monkeypatch.setattr(mas, "drain", _pass_outer_drain)

    with pytest.raises(HTTPException) as excinfo:
        _switch("black-forest-labs/FLUX.1-dev")

    assert excinfo.value.status_code == 409
    assert loads == []


def test_a_scheduler_without_its_config_is_refused(catalog, enabled, tmp_path, backend, loads):
    pipeline = tmp_path / "z-image"
    (pipeline / "scheduler").mkdir(parents = True)
    (pipeline / "scheduler" / "README.md").write_text("hello")
    (pipeline / "model_index.json").write_text(
        '{"_class_name": "ZImagePipeline", "scheduler": ["diffusers", "FlowMatchEulerScheduler"]}'
    )
    catalog.append(_info("Tongyi-MAI/Z-Image-Turbo", pipeline, task = mas.IMAGE_TASK))

    with pytest.raises(HTTPException) as excinfo:
        _switch("Tongyi-MAI/Z-Image-Turbo")

    assert excinfo.value.status_code == 409
    assert loads == []


def test_two_h3_partitions_of_one_quant_are_told_apart(catalog, enabled, tmp_path, backend, loads):
    # Both denoisers share a quant token, but status publishes h3_task for partition_matches.
    for partition in ("fl2va", "ref2va"):
        name = f"minimax_h3_{partition}-Q4_K_M.gguf"
        (tmp_path / name).write_bytes(b"\0")
        catalog.append(
            _gguf_info(f"minimax_h3_{partition}-Q4_K_M", tmp_path / name, task = mas.VIDEO_TASK)
        )
    backend.repo_id = str(tmp_path)
    backend.gguf_variant = "Q4_K_M"
    backend.model_kind = "gguf"
    backend.h3_task = "ref2va"

    _switch("minimax_h3_ref2va-Q4_K_M", owner = arb.VIDEO, openai_errors = False)

    assert loads == []


def _capture_begin_load(monkeypatch, route):
    """Record the local_files_only begin_load is called with, for either media route."""
    seen: list = []

    def _begin_load(*a, **k):
        seen.append(k.get("local_files_only"))
        return {"loaded": False, "repo_id": None}

    if route == "images":
        import core.inference.diffusion_engine_router as router_module

        class _Backend:
            def validate_load_request(self, *a, **k):
                return types.SimpleNamespace(name = "z-image", base_repo = None)

            begin_load = staticmethod(_begin_load)

        monkeypatch.setattr(router_module, "select_and_activate_engine", lambda *a, **k: _Backend())
        monkeypatch.setattr(router_module, "get_active_diffusion_engine", lambda: _Backend())
    else:
        backend = _video_load_backend(
            validate_load_request = lambda *a, **k: _a_real_video_family(),
            begin_load = _begin_load,
        )
        monkeypatch.setattr(video_module, "get_video_backend", lambda: backend)
        monkeypatch.setattr(video_module, "resolve_video_model_kind", lambda *a, **k: "gguf")
        monkeypatch.setattr(video_module, "assert_video_precision_available", lambda *a, **k: None)
        monkeypatch.setattr("routes.video._guard_video_load_against_training", lambda: None)
        monkeypatch.setattr("routes.video._selected_gpu_ordinal", _async_none)
    return seen


@pytest.mark.parametrize("user_initiated", [False, True])
def test_only_a_load_nobody_asked_for_is_kept_off_the_hub(monkeypatch, user_initiated):
    from models.inference import VideoLoadRequest
    from routes.video import load_video_model_gated

    seen = _capture_begin_load(monkeypatch, "video")
    import core.inference.diffusion_device as device_module

    monkeypatch.setattr(
        device_module,
        "resolve_diffusion_device_target",
        lambda: types.SimpleNamespace(device = "cpu"),
    )

    asyncio.run(
        load_video_model_gated(
            VideoLoadRequest(model_path = "unsloth/Wan2.2-GGUF", gguf_filename = "wan-Q4_K_M.gguf"),
            "test-user",
            user_initiated = user_initiated,
        )
    )

    assert seen == [not user_initiated]


def test_a_non_h3_sibling_stays_in_the_ambiguity_group(catalog, enabled, tmp_path, backend, loads):
    # H3 and other-family builds sharing a dir and quant token look identical to status.
    for name in ("minimax_h3_fl2va-Q4_K_M.gguf", "wan-Q4_K_M.gguf"):
        (tmp_path / name).write_bytes(b"\0")
        catalog.append(_gguf_info(name.removesuffix(".gguf"), tmp_path / name, task = mas.VIDEO_TASK))
    backend.repo_id = str(tmp_path)
    backend.gguf_variant = "Q4_K_M"
    backend.model_kind = "gguf"
    backend.h3_task = "fl2va"

    _switch("wan-Q4_K_M", owner = arb.VIDEO, openai_errors = False)

    assert [pick.gguf_filename for _owner, pick in loads] == ["wan-Q4_K_M.gguf"]


async def _until(predicate, *, timeout = 5.0):
    """Wait for a real condition rather than guessing a sleep length."""
    limit = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < limit, "condition never held"
        await asyncio.sleep(0.01)


def test_a_media_request_parked_on_a_gate_is_not_read_as_running_chat_work(monkeypatch):
    # Media routes also count on chat's counter; a request blocked between gates is not chat work.

    class _Backend:
        def status(self):
            return {"loaded": True, "repo_id": "resident/model"}

        def loading_repo_ids(self):
            return []

        def generate_progress(self):
            return {"active": False}

    monkeypatch.setattr(backends, "load_takes_the_gpu", lambda: True)
    monkeypatch.setattr(backends, "other_backend_busy", lambda owner: False)
    monkeypatch.setattr(backends, "backend_for", lambda owner: _Backend())
    monkeypatch.setattr(mas, "backend_for", lambda owner: _Backend())
    monkeypatch.setattr(mas, "satisfied_by", lambda status, name, pick: False)

    started: list = []

    async def _start_load(owner, pick, subject, token):
        started.append(pick)

    async def _require_local(*args, **kwargs):
        return None

    monkeypatch.setattr(mas, "_start_load", _start_load)
    monkeypatch.setattr(mas, "_require_local", _require_local)

    pick = index.MediaModelPick("org/target", "/models/target", None, None)
    image = mk._TRACKERS[arb.DIFFUSION]
    video = mk._TRACKERS[arb.VIDEO]

    async def _app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def _scenario():
        chat._note_pending()
        chat._note_start()
        image.note_pending()
        image.note_start()
        assert video.gate.acquire(blocking = False)
        newcomer = None
        try:
            switcher = asyncio.ensure_future(
                mas._gated_start_load(
                    arb.DIFFUSION,
                    "org/target",
                    pick,
                    "test-user",
                    [],
                    time.monotonic() + 30.0,
                    kind = "image",
                    openai_errors = True,
                    hf_token = None,
                    takes_the_gpu = True,
                )
            )
            await _until(lambda: image.gate.locked())

            newcomer = asyncio.ensure_future(
                chat.LlamaKeepWarmMiddleware(_app)(
                    {
                        "type": "http",
                        "method": "POST",
                        "path": "/v1/images/generations",
                        "headers": [(b"authorization", b"Bearer token")],
                    },
                    None,
                    lambda message: asyncio.sleep(0),
                )
            )
            await _until(lambda: chat._inflight + chat._pending > 1)

            assert image.outstanding(count_pending = False) == 1
            assert backends.chat_busy(False) is False

            video.gate.release()
            assert await asyncio.wait_for(switcher, 10) is False
        finally:
            with contextlib.suppress(RuntimeError):
                video.gate.release()
            if newcomer is not None:
                newcomer.cancel()
                with contextlib.suppress(BaseException):
                    await newcomer

    try:
        asyncio.run(_scenario())
    finally:
        chat._inflight = chat._pending = 0
        for tracker in mk._TRACKERS.values():
            tracker._inflight = tracker._pending = 0

    assert [entry.model_id for entry in started] == ["org/target"]


def test_a_downloaded_retired_flux3_copy_switches_to_the_base_it_copies(
    catalog, enabled, backend, loads, tmp_path
):
    # unsloth/flux-3-image-klein is a retired full copy that the load route redirects to its BFL base (fetched from the
    # -FP8 mirror). The switch has to prove THAT load is cached, and recognise the base it publishes as resident.
    snapshot = tmp_path / "flux3-copy"
    snapshot.mkdir()
    (snapshot / "modular_model_index.json").write_text("{}")
    catalog.append(_info("unsloth/flux-3-image-klein", snapshot, task = mas.IMAGE_TASK))
    planned: list = []

    def _plan(model_path, **kwargs):
        planned.append(model_path)
        return {"total_bytes": backend.missing_bytes}

    backend.download_plan = _plan
    base = "black-forest-labs/flux-3-image-klein"
    backend.missing_bytes = 5_000
    with pytest.raises(HTTPException) as excinfo:
        _switch("unsloth/flux-3-image-klein")
    assert excinfo.value.status_code == 409 and loads == []
    assert planned and set(planned) == {base}

    backend.missing_bytes = 0
    _switch("unsloth/flux-3-image-klein")
    assert [(p.model_id, p.model_path, p.model_kind) for _owner, p in loads] == [
        (base, base, "pipeline")
    ]
    # Resident as the base: the same request is answered without another load.
    _switch("unsloth/flux-3-image-klein")
    assert len(loads) == 1


def test_a_complete_downloaded_retired_flux3_copy_switches_to_itself(
    catalog, enabled, backend, loads, tmp_path
):
    # A copy complete on disk loads from disk (the load route keeps it too): its base's mirror may not be cached, and
    # offline it could not be fetched, so the switch neither plans nor waits for it.
    snapshot = tmp_path / "models--unsloth--flux-3-image-klein" / "snapshots" / "abc"
    for name, data in {
        "modular_model_index.json": '{"_class_name": "Flux3ModularPipeline"}',
        "text_encoder/config.json": "{}",
        "text_encoder/model.safetensors": "x",
        "text_encoder/processor_config.json": "{}",
        "text_encoder/tokenizer.json": "{}",
        "transformer/config.json": "{}",
        "transformer/diffusion_pytorch_model.safetensors": "x",
        "vae/config.json": "{}",
        "vae/diffusion_pytorch_model.safetensors": "x",
    }.items():
        (snapshot / name).parent.mkdir(parents = True, exist_ok = True)
        (snapshot / name).write_text(data)
    catalog.append(_info("unsloth/flux-3-image-klein", snapshot, task = mas.IMAGE_TASK))
    planned: list = []

    def _plan(model_path, **kwargs):
        planned.append(model_path)
        return {"total_bytes": 5_000}

    backend.download_plan = _plan
    _switch("unsloth/flux-3-image-klein")
    assert [(p.model_id, p.model_path) for _owner, p in loads] == [
        ("unsloth/flux-3-image-klein", str(snapshot))
    ]
    assert "black-forest-labs/flux-3-image-klein" not in planned


def test_a_retired_flux3_copy_name_reloads_the_mirror_that_replaced_it(
    catalog, enabled, backend, loads, tmp_path
):
    # Picking the retired copy now stages its base's -FP8 mirror, so a later API request still naming the copy must find
    # that download rather than answer model_not_found.
    snapshot = tmp_path / "flux3-fp8"
    snapshot.mkdir()
    (snapshot / "modular_model_index.json").write_text("{}")
    catalog.append(_info("unsloth/flux-3-image-klein-FP8", snapshot, task = mas.IMAGE_TASK))
    _switch("unsloth/flux-3-image-klein")
    base = "black-forest-labs/flux-3-image-klein"
    assert [(p.model_id, p.model_path, p.model_kind) for _owner, p in loads] == [
        (base, base, "pipeline")
    ]
    # The base, resident (as the Images page loads it), answers the copy's name without a reload.
    _switch("unsloth/flux-3-image-klein")
    assert len(loads) == 1
    # A name with no retired mapping still refuses.
    with pytest.raises(HTTPException) as excinfo:
        _switch("unsloth/not-a-model")
    assert excinfo.value.status_code == 404


def test_scan_folder_retains_the_native_media_alias(tmp_path, monkeypatch):
    from hub.services.models import local_inventory

    native = tmp_path / "omlx"
    checkpoint = native / "publisher" / "FLUX.1-dev"
    checkpoint.mkdir(parents = True)
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "flux1-dev.safetensors").write_bytes(b"weights")
    empty = tmp_path / "empty"
    roots = local_inventory._LocalInventorySources(
        empty, empty, empty, (), (), (), (), omlx_dirs = (native,)
    )
    monkeypatch.setattr(local_inventory, "_local_inventory_sources", lambda: roots)
    monkeypatch.setattr("storage.studio_db.list_scan_folders", lambda: [{"path": str(checkpoint)}])
    monkeypatch.chdir(tmp_path)
    pick = mas.resolve_local_media_model("publisher/FLUX.1-dev", task = mas.IMAGE_TASK)
    assert pick is not None
    assert pick.model_path == str(checkpoint)


def test_media_repo_prefers_active_cache_across_formats(catalog, tmp_path):
    repo = "unsloth/Z-Image-Turbo"
    inactive_repo, inactive_snapshot = _hf_cache_repo(
        tmp_path / "inactive", repo, files = ["model_index.json"]
    )
    active_repo, active_snapshot = _hf_cache_repo(
        tmp_path / "active", repo, files = ["z-image-turbo-Q4_K_M.gguf"]
    )
    active = _gguf_image_info(repo, active_repo)
    active.active_cache = True
    catalog.extend(
        [
            _info(repo, inactive_repo, task = mas.IMAGE_TASK, source = "hf_cache"),
            active,
        ]
    )
    pick = mas.resolve_local_media_model(repo, task = mas.IMAGE_TASK)
    assert pick is not None and pick.gguf_filename == "z-image-turbo-Q4_K_M.gguf"

    (active_snapshot / "z-image-turbo-Q4_K_M.gguf").unlink()
    mas.invalidate_index()
    pick = mas.resolve_local_media_model(repo, task = mas.IMAGE_TASK)
    assert pick is not None and pick.model_path == str(inactive_snapshot)


def test_media_quants_survive_native_root_deduplication(tmp_path, monkeypatch):
    from hub.services.models import local_inventory

    roots = (tmp_path / "first", tmp_path / "second")
    for root, quant in zip(roots, ("Q4_K_M", "Q8_0")):
        checkpoint = root / "publisher" / "Z-Image-Turbo"
        checkpoint.mkdir(parents = True)
        (checkpoint / f"z-image-turbo-{quant}.gguf").write_bytes(b"weights")
    empty = tmp_path / "empty"
    sources = local_inventory._LocalInventorySources(
        empty, empty, empty, (), (), (), (), omlx_dirs = roots
    )
    monkeypatch.setattr(local_inventory, "_local_inventory_sources", lambda: sources)
    monkeypatch.setattr("storage.studio_db.list_scan_folders", list)
    monkeypatch.chdir(tmp_path)
    folded = []
    rows = models_route.collect_local_models(tmp_path / "models", folded = folded)
    assert len(rows) == len(folded) == 1
    name = "publisher/Z-Image-Turbo"
    for root, quant in zip(roots, ("Q4_K_M", "Q8_0")):
        pick = mas.resolve_local_media_model(f"{name}:{quant}", task = mas.IMAGE_TASK)
        assert pick is not None and Path(pick.model_path).is_relative_to(root)
    bare = mas.resolve_local_media_model(name, task = mas.IMAGE_TASK)
    assert bare is not None and bare.model_path == rows[0].path


def test_media_scan_folder_symlink_keeps_its_own_alias(tmp_path, monkeypatch):
    from hub.services.models import local_inventory

    parent = tmp_path / "links"
    weights = tmp_path / "weights"
    checkpoint = weights / "z-image-turbo"
    parent.mkdir()
    checkpoint.mkdir(parents = True)
    (checkpoint / "z-image-turbo-Q4_K_M.gguf").write_bytes(b"weights")
    try:
        (parent / "alias").symlink_to(checkpoint, target_is_directory = True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    empty = tmp_path / "empty"
    sources = local_inventory._LocalInventorySources(empty, empty, empty, (), (), (), ())
    monkeypatch.setattr(local_inventory, "_local_inventory_sources", lambda: sources)
    monkeypatch.setattr(
        "storage.studio_db.list_scan_folders",
        lambda: [{"path": str(parent)}, {"path": str(weights)}],
    )
    monkeypatch.chdir(tmp_path)
    folded = []
    models_route.collect_local_models(tmp_path / "models", folded = folded)
    assert any(row.display_name == "alias" for row in folded)
    pick = mas.resolve_local_media_model("alias:Q4_K_M", task = mas.IMAGE_TASK)
    assert pick is not None
    assert Path(pick.model_path).resolve() == checkpoint


def test_a_folded_active_cache_copy_still_wins_when_loadable(tmp_path, monkeypatch):
    repo = "stabilityai/stable-diffusion-xl-base-1.0"
    inactive_repo, _ = _hf_cache_repo(tmp_path / "inactive", repo, files = ["model_index.json"])
    active_repo, active_snapshot = _hf_cache_repo(
        tmp_path / "active", repo, files = ["model_index.json"]
    )
    listed = _info(repo, inactive_repo, task = mas.IMAGE_TASK, source = "hf_cache")
    active = _info(repo, active_repo, task = mas.IMAGE_TASK, source = "hf_cache")
    active.active_cache, active.partial = True, True

    def collect(
        root,
        folded = None,
        **_kwargs,
    ):
        if folded is not None:
            folded.append(active)
        return [listed]

    monkeypatch.setattr(models_route, "collect_local_models", collect)
    monkeypatch.setattr(models_route, "_local_model_task", lambda info: info.task)
    mas.invalidate_index()

    pick = mas.resolve_local_media_model(repo, task = mas.IMAGE_TASK)
    assert pick is not None and pick.model_path == str(active_snapshot)


@pytest.mark.parametrize("owner, media", [(arb.DIFFUSION, "image"), (arb.VIDEO, "video")])
def test_an_unload_by_token_stops_a_switch_load_still_in_preflight(monkeypatch, owner, media):
    from core.inference import chat_swap_kv, media_auto_switch

    evicted = []

    async def scenario():
        entered, go = asyncio.Event(), asyncio.Event()

        async def slow_setup(owner, pick, subject, hf_token, load_token):
            entered.set()
            await go.wait()
            chat_swap_kv.run_unless_load_cancelled("cancelled", evicted.append, "chat")

        monkeypatch.setattr(media_auto_switch, "_start_load", slow_setup)
        load = asyncio.ensure_future(
            media_auto_switch._start_named_load(owner, None, "s", None, "mine")
        )
        await entered.wait()
        account = chat_swap_kv._account_id()
        assert chat_swap_kv.cancel_preparing_loads(media, account, load_token = "other") == 0
        assert chat_swap_kv.cancel_preparing_loads(media, account, load_token = "mine") == 1
        go.set()
        with pytest.raises(RuntimeError, match = "cancelled"):
            await load

    asyncio.run(scenario())
    assert evicted == []
