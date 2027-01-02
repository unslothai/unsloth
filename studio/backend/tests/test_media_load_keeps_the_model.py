# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import json
import threading
import types

import httpx
import pytest

from core.inference import diffusion as diffusion_mod
from core.inference import files_not_here, hub_reachability
from core.inference import video as video_mod

BASE = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
MIRROR = "unsloth/Wan2.2-TI2V-5B-FP8"
OLD, NEW = "a" * 40, "b" * 40
WEIGHTS = "transformer/diffusion_pytorch_model.safetensors"
FILES = {
    "model_index.json": json.dumps(
        {
            "_class_name": "WanPipeline",
            "scheduler": ["diffusers", "UniPCMultistepScheduler"],
            "transformer": ["diffusers", "WanTransformer3DModel"],
        }
    ),
    "scheduler/scheduler_config.json": "{}",
    "transformer/config.json": "{}",
    WEIGHTS: "x",
}


def _answer(status):
    request = httpx.Request("GET", "https://huggingface.co/x")
    return httpx.HTTPStatusError(
        str(status), request = request, response = httpx.Response(status, request = request)
    )


def _put(root, repo, revision, names):
    for name in names:
        path = root / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(FILES[name])


@pytest.fixture
def hub(tmp_path, monkeypatch):
    from huggingface_hub import constants

    monkeypatch.delenv("UNSLOTH_DIFFUSION_NO_MIRROR", raising = False)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "1")
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (0.0,) * 5)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("utils.hf_cache_settings.active_hf_hub_cache", lambda: str(tmp_path))
    state = types.SimpleNamespace(root = tmp_path, listing = None, failures = {}, asked = [])

    def info(self, repo, **_kw):
        if state.listing is not None:
            raise state.listing
        siblings = [
            types.SimpleNamespace(rfilename = name, size = len(text), lfs = None, blob_id = None)
            for name, text in FILES.items()
        ]
        return types.SimpleNamespace(sha = NEW, siblings = siblings)

    def fetch(
        repo,
        name,
        token,
        revision = None,
        **_kw,
    ):
        path = (
            tmp_path / f"models--{repo.replace('/', '--')}" / "snapshots" / (revision or NEW) / name
        )
        if not path.is_file():
            state.asked.append(name)
            if state.failures.get(name, 0):
                state.failures[name] -= 1
                raise _answer(503)
            _put(tmp_path, repo, revision or NEW, [name])
        return str(path)

    monkeypatch.setattr("huggingface_hub.HfApi.model_info", info)
    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", fetch)
    yield state


def _video(loaded = True):
    backend = video_mod.VideoBackend()
    backend._state = types.SimpleNamespace(repo_id = "other/model", pipe = None) if loaded else None
    return backend


def _pull(backend, **kw):
    return backend._predownload_base(BASE, None, "pipeline", **kw)


def test_a_file_that_fails_stops_the_load_after_one_more_try(hub):
    hub.failures = {WEIGHTS: 9}
    with pytest.raises(httpx.HTTPStatusError):
        _pull(_video(), fetch_repo = MIRROR, revision = NEW)
    assert hub.asked.count(WEIGHTS) == 2


def test_a_file_that_fails_once_is_fetched_again(hub):
    hub.failures = dict.fromkeys(FILES, 1)
    assert _pull(_video(), fetch_repo = MIRROR, revision = NEW).endswith(NEW)


def test_with_nothing_loaded_the_load_goes_on_as_before(hub):
    hub.failures = {WEIGHTS: 9}
    assert _pull(_video(loaded = False), fetch_repo = MIRROR, revision = NEW) is None
    assert hub.asked.count(WEIGHTS) == 1


def test_an_older_copy_does_not_stand_in_for_the_pinned_one(hub):
    _put(hub.root, MIRROR, OLD, FILES)
    hub.failures = {WEIGHTS: 9}
    with pytest.raises(httpx.HTTPStatusError):
        _pull(_video(), fetch_repo = MIRROR, revision = NEW)
    assert _pull(_video(), fetch_repo = MIRROR) is None


@pytest.mark.parametrize(
    "here, answer, stops",
    [
        ([], 503, True),
        ([], 429, True),
        ([name for name in FILES if name != WEIGHTS], 503, True),
        (list(FILES), 503, False),
        (["transformer/config.json"], 503, False),
        ([], 404, False),
    ],
)
def test_a_listing_that_fails_stops_only_a_load_that_lacks_files(hub, here, answer, stops):
    _put(hub.root, BASE, OLD, here)
    hub.listing = _answer(answer)
    if stops:
        with pytest.raises(httpx.HTTPStatusError):
            _pull(_video())
    else:
        assert _pull(_video()) is None


def test_a_component_this_load_does_not_read_is_not_missing(hub):
    _put(hub.root, BASE, OLD, [name for name in FILES if name != WEIGHTS])
    hub.listing = _answer(503)
    assert _pull(_video(), skip_transformer_weights = True) is None


def test_the_model_stays_loaded_when_a_video_load_cannot_download(hub, monkeypatch):
    hub.failures = {WEIGHTS: 9}
    backend = _video()
    kept, loads = backend._state, []
    monkeypatch.setattr(
        video_mod,
        "resolve_diffusion_device_target",
        lambda **kw: types.SimpleNamespace(device = "cpu"),
    )
    monkeypatch.setattr(backend, "load_pipeline", lambda **kw: loads.append(kw))
    backend._loading = video_mod._VideoLoadingState(repo_id = BASE, base_repo = BASE)
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        text_encoder_quant = "none",
        transformer_quant = "none",
        _load_token = backend._load_token,
    )
    assert not loads and backend._state is kept
    assert backend.load_progress()["phase"] == "error"


@pytest.mark.parametrize("loaded", [True, False])
@pytest.mark.parametrize("full_weights_here", [True, False])
@pytest.mark.parametrize("failures", [0, 1, 2, 9])
def test_a_hosted_denoiser_that_fails(hub, loaded, full_weights_here, failures):
    _put(hub.root, BASE, OLD, FILES if full_weights_here else ["transformer/config.json"])
    errors = [_answer(503)] * failures + [None]
    calls = []

    def fetch():
        calls.append(1)
        return errors[len(calls) - 1]

    @hub_reachability.no_answer_is_no_file()
    def run():
        files_not_here.fetch_denoiser_or_stop(
            fetch, lambda: loaded, (BASE,), ("transformer",), MIRROR, threading.Event()
        )

    if failures == 9 and not full_weights_here:
        with pytest.raises(hub_reachability.HubSilentError, match = MIRROR):
            run()
        assert len(calls) == 7
    else:
        run()
        assert len(calls) == (1 if full_weights_here else failures + 1)


@pytest.mark.parametrize("loaded", [True, False])
def test_another_failure_stops_only_a_load_that_would_unload_a_model(hub, loaded):
    calls = []

    def fetch():
        calls.append(1)
        return ValueError("damaged")

    with pytest.raises(ValueError) if loaded else contextlib.nullcontext():
        files_not_here.fetch_denoiser_or_stop(
            fetch, lambda: loaded, (BASE,), ("transformer",), MIRROR, threading.Event()
        )
    assert len(calls) == (2 if loaded else 1)


def test_a_hosted_denoiser_that_is_not_there_leaves_the_full_weights(hub):
    calls = []
    files_not_here.fetch_denoiser_or_stop(
        lambda: calls.append(1) or _answer(404),
        lambda: True,
        (BASE,),
        ("transformer",),
        MIRROR,
        threading.Event(),
    )
    assert len(calls) == 1


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("loaded", [True, False])
def test_images_stop_when_the_hosted_denoiser_cannot_be_fetched(hub, monkeypatch, loaded, overlap):
    backend = diffusion_mod.DiffusionBackend()
    backend._state = types.SimpleNamespace() if loaded else None
    monkeypatch.setattr(diffusion_mod, "_hosted_fetch_overlap_enabled", lambda: overlap)
    hub.failures = {"Model-INT8.safetensors": 9}
    token = diffusion_mod._HOSTED_PREFETCH_FILES.set(
        (("unsloth/Model-FP8", "Model-INT8.safetensors", 5), ())
    )

    @hub_reachability.no_answer_is_no_file()
    def run():
        backend._prefetch_files(
            "org/Model",
            None,
            "org/Model",
            ["model_index.json"],
            None,
            cancel_event = threading.Event(),
            fetch_base = "org/Model",
        )

    try:
        with pytest.raises(hub_reachability.HubSilentError):
            run()
    finally:
        diffusion_mod._HOSTED_PREFETCH_FILES.reset(token)


@pytest.mark.parametrize("loaded", [True, False])
def test_video_stops_when_the_hosted_denoiser_cannot_be_fetched(hub, monkeypatch, loaded):
    from core.inference.diffusion_prequant import PrequantSource

    backend = _video(loaded)
    loads = []
    source = PrequantSource("repo", MIRROR, "Wan2.2-TI2V-5B-INT8.safetensors")
    hub.failures = {"Wan2.2-TI2V-5B-INT8.safetensors": 9, "Wan2.2-TI2V-5B-INT8.pt": 9}
    monkeypatch.setattr(
        video_mod,
        "resolve_diffusion_device_target",
        lambda **kw: types.SimpleNamespace(device = "cpu"),
    )
    monkeypatch.setattr(backend, "_denoiser_prequant_verified", lambda *a, **k: True)
    monkeypatch.setattr(backend, "_denoiser_prequant_source_list", lambda *a, **k: [source])
    monkeypatch.setattr(backend, "load_pipeline", lambda **kw: loads.append(kw))
    backend._loading = video_mod._VideoLoadingState(repo_id = BASE, base_repo = BASE)
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        text_encoder_quant = "none",
        transformer_quant = "int8",
        _load_token = backend._load_token,
    )
    assert not loads


def test_a_twin_that_does_not_exist_does_not_hide_a_failed_download(hub, monkeypatch):
    from core.inference.diffusion_prequant import PrequantSource

    errors = {".safetensors": _answer(503), ".pt": _answer(404)}

    def fetch(repo, name, token, **_kw):
        raise next(error for suffix, error in errors.items() if name.endswith(suffix))

    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", fetch)
    source = PrequantSource("repo", MIRROR, "W-INT8.safetensors", ("W-INT8.pt",))
    failed = _video()._fetch_denoiser_prequant([source], None, scheme = "int8")
    assert failed is errors[".safetensors"]


def test_a_local_folder_with_the_full_weights_needs_no_hosted_denoiser(hub, tmp_path):
    folder = tmp_path / "Wan2.2-TI2V-5B-Diffusers"
    for name in FILES:
        (folder / name).parent.mkdir(parents = True, exist_ok = True)
        (folder / name).write_text(FILES[name])
    files_not_here.fetch_denoiser_or_stop(
        lambda: _answer(503),
        lambda: True,
        (str(folder),),
        ("transformer",),
        MIRROR,
        threading.Event(),
    )
