# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json

import pytest

import core.inference.diffusion as diffusion_module
import core.inference.gpu_arbiter as gpu_arbiter
import core.inference.video as video_module
from test_diffusion_routes import _FakeBackend, client as image_client  # noqa: F401
from test_video_routes import _ample_cpu_host_ram  # noqa: F401 -- fixture
from test_video_routes import _FakeBackend as _FakeVideo, client as video_client  # noqa: F401

KLEIN, WAN = "unsloth/FLUX.2-klein-4B", "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
EXACT = [{"speed_mode": "off"}, {"memory_mode": "balanced"}, {"memory_mode": "low_vram"}]
COMMIT = "a" * 40


@pytest.fixture
def cache(monkeypatch, tmp_path):
    from huggingface_hub import constants

    monkeypatch.setattr(diffusion_module, "hub_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    hosted: list[str] = []
    monkeypatch.setattr(
        diffusion_module, "denoiser_prequant_cached", lambda fam, scheme, **_kw: scheme in hosted
    )
    monkeypatch.setattr(
        video_module.VideoBackend,
        "_denoiser_prequant_verified",
        lambda self, fam, scheme, *_a, **_kw: scheme in hosted,
    )
    return tmp_path, hosted


def _snapshot(
    root,
    repo,
    *files,
    ref = True,
):
    entry = root / f"models--{repo.replace('/', '--')}"
    folder = entry / "snapshots" / COMMIT
    for name in ("model_index.json", "transformer/config.json", *files):
        (folder / name).parent.mkdir(parents = True, exist_ok = True)
        (folder / name).write_bytes(b"{}")
    if ref:
        (entry / "refs").mkdir()
        (entry / "refs" / "main").write_text(COMMIT)
    return folder


def _image_lacks(**settings):
    from core.inference.diffusion_families import detect_family
    return diffusion_module.DiffusionBackend().lacks_denoiser_files(
        detect_family(KLEIN), KLEIN, **{"kind": "pipeline", **settings}
    )


def _video_lacks(repo = WAN, **settings):
    fam = video_module.detect_video_family(repo)
    return video_module.VideoBackend().lacks_denoiser_files(
        fam, repo, **{"kind": "pipeline", **settings}
    )


@pytest.mark.parametrize("settings", [*EXACT, {"cpu_offload": True}])
def test_after_an_int8_load_the_settings_that_need_the_16_bit_weights_lack_them(cache, settings):
    root, hosted = cache
    _snapshot(root, KLEIN)
    hosted.append("int8")
    assert _image_lacks(**settings)
    folder = root / f"models--{KLEIN.replace('/', '--')}" / "snapshots" / COMMIT
    (folder / "transformer/diffusion_pytorch_model.safetensors").write_bytes(b"x")
    assert not _image_lacks(**settings)


def test_balanced_takes_the_int8_file_where_the_load_streams_it(cache, monkeypatch):
    root, hosted = cache
    _snapshot(root, KLEIN)
    hosted.append("int8")
    monkeypatch.setattr(
        diffusion_module.DiffusionBackend,
        "_pipeline_planned_denoiser_scheme",
        lambda self, fam, **kw: "int8" if kw["local_files_only"] else None,
    )
    assert not _image_lacks(memory_mode = "balanced")


def test_a_named_precision_needs_its_own_file_or_the_16_bit_weights(cache, monkeypatch):
    root, hosted = cache
    _snapshot(root, KLEIN)
    hosted.append("int8")
    monkeypatch.setattr(
        diffusion_module.DiffusionBackend,
        "_pipeline_planned_denoiser_scheme",
        lambda self, fam, **kw: kw["transformer_quant"],
    )
    assert not _image_lacks(transformer_quant = "int8")
    assert _image_lacks(transformer_quant = "fp8")
    assert _image_lacks(transformer_quant = "none")


@pytest.mark.parametrize("quant", [None, "int8"])
@pytest.mark.parametrize("planned, lacks", [("int8", False), (None, True), ("fp8", True)])
def test_with_a_lora_the_loads_own_plan_decides(cache, monkeypatch, quant, planned, lacks):
    root, hosted = cache
    _snapshot(root, KLEIN)
    hosted.append("int8")
    asked = []
    monkeypatch.setattr(
        diffusion_module.DiffusionBackend,
        "_pipeline_planned_denoiser_scheme",
        lambda self, fam, **kw: asked.append((kw["loras"], kw["local_files_only"])) or planned,
    )
    monkeypatch.setattr(
        diffusion_module, "fp16_card_hosted_int8_planned_scheme", lambda *_a, **_kw: None
    )
    assert _image_lacks(transformer_quant = quant, loras = [("sketch", 1.0)]) is lacks
    assert asked == [([("sketch", 1.0)], True)]


def test_a_float16_card_reads_the_int8_file_for_an_int8_pick_under_any_memory_setting(
    cache, monkeypatch
):
    root, hosted = cache
    _snapshot(root, KLEIN)
    hosted.append("int8")
    asked = []
    monkeypatch.setattr(
        diffusion_module,
        "fp16_card_hosted_int8_planned_scheme",
        lambda fam, target, quant, **kw: (
            asked.append(quant) or (None if quant is None and kw["forces_offload"] else "int8")
        ),
    )
    assert not _image_lacks(transformer_quant = "int8", memory_mode = "low_vram")
    assert asked == ["int8"]
    # Automatic takes the 16-bit weights there once the model is offloaded.
    assert _image_lacks(memory_mode = "low_vram")


def test_a_missing_shard_is_missing_and_an_unknown_file_name_is_not(cache):
    root, _hosted = cache
    index = "transformer/diffusion_pytorch_model.safetensors.index.json"
    folder = _snapshot(root, KLEIN, index, "transformer/one.safetensors")
    shards = {"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}
    (folder / index).write_text(json.dumps(shards))
    assert _image_lacks()
    (folder / "transformer/two.safetensors").write_bytes(b"x")
    assert not _image_lacks()
    (folder / index).unlink()
    assert not _image_lacks()


def test_doubt_leaves_the_load_as_it_was(cache, tmp_path):
    root, _hosted = cache
    assert not _image_lacks()
    _snapshot(root, KLEIN, ref = False)
    assert not _image_lacks()
    assert not _image_lacks(kind = "gguf")
    assert not _image_lacks(transformer_prequant_path = "/models/own.safetensors")


def test_a_precision_chosen_for_a_gguf_needs_the_hosted_file_or_the_full_weights(cache):
    root, hosted = cache
    folder = _snapshot(root, KLEIN)

    def lacks(quant, **more):
        return _image_lacks(
            kind = "gguf",
            base_repo = KLEIN,
            gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf",
            transformer_quant = quant,
            **more,
        )

    assert not lacks("auto") and not lacks("none")
    assert lacks("int8") and lacks("fp8")
    hosted.append("int8")
    assert not lacks("int8") and lacks("fp8")
    assert lacks("int8", loras = [("a/lora", 1.0)])
    (folder / "transformer/diffusion_pytorch_model.safetensors").write_bytes(b"x")
    assert not lacks("fp8") and not lacks("int8", loras = [("a/lora", 1.0)])


def test_a_video_model_needs_both_of_its_denoisers(cache):
    root, hosted = cache
    name = "diffusion_pytorch_model.safetensors"
    folder = _snapshot(root, WAN, f"transformer/{name}")
    assert _video_lacks(speed_mode = "off")
    (folder / "transformer_2").mkdir()
    (folder / "transformer_2" / name).write_bytes(b"x")
    assert not _video_lacks(speed_mode = "off")
    (folder / "transformer" / name).unlink()
    hosted.append("fp8")
    assert _video_lacks(speed_mode = "off")


def _entries(size = 7_751_109_744):
    files = ["transformer/diffusion_pytorch_model.safetensors"]
    return [{"repo_id": KLEIN, "files": files, "bytes": size, "gguf_filename": None}]


def _backend(
    base,
    lacks = True,
    plan = None,
):
    class Backend(base):
        def lacks_denoiser_files(self, fam, repo_id, **kwargs):
            self.asked = kwargs
            return lacks

        def download_plan(self, model_path, **kwargs):
            self.last_plan_kwargs = dict(kwargs)
            if isinstance(plan, Exception):
                raise plan
            return plan or {"entries": _entries(), "total_bytes": 7_751_109_744}

    return Backend()


@pytest.fixture(params = ["images", "video"])
def route(request, monkeypatch):
    kind = request.param
    http = request.getfixturevalue("image_client" if kind == "images" else "video_client")
    model = KLEIN if kind == "images" else "Lightricks/LTX-2"
    evicted: list = []
    monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.CHAT)
    monkeypatch.setitem(gpu_arbiter._EVICTORS, gpu_arbiter.CHAT, lambda: evicted.append(True))

    def load(
        lacks = True,
        plan = None,
        **body,
    ):
        backend = _backend(_FakeBackend if kind == "images" else _FakeVideo, lacks, plan)
        module = diffusion_module if kind == "images" else video_module
        name = "get_diffusion_backend" if kind == "images" else "get_video_backend"
        monkeypatch.setattr(module, name, lambda: backend)
        answer = http.post(
            f"/api/inference/{kind}/load",
            json = {"model_path": model, "model_kind": "pipeline", "local_files_only": True, **body},
        )
        return answer, backend

    return load, evicted


def test_the_load_is_refused_with_the_size_before_anything_goes(route):
    load, evicted = route
    answer, backend = load(speed_mode = "off")
    assert answer.status_code == 409
    assert "7.8 GB" in answer.json()["detail"]
    assert answer.headers["x-unsloth-refusal"] == "files-not-here"
    assert answer.headers["x-unsloth-problem"].startswith("needs_download kind=")
    assert evicted == [] and not getattr(backend, "last_load_kwargs", None)
    assert backend.asked["speed_mode"] == backend.last_plan_kwargs["speed_mode"] == "off"


@pytest.mark.parametrize("plan", [OSError("offline"), {"entries": [], "plan_failed": True}])
def test_without_the_hub_it_is_refused_without_a_size(route, plan):
    load, evicted = route
    answer, _backend = load(plan = plan)
    assert answer.status_code == 409 and " GB" not in answer.json()["detail"]
    assert evicted == []


@pytest.mark.parametrize(
    "case",
    [
        {"lacks": False},
        {"plan": {"entries": [], "total_bytes": 0}},
        {"local_files_only": False},
    ],
)
def test_a_load_that_has_or_may_fetch_its_files_goes_on(route, case):
    load, _evicted = route
    answer, backend = load(**case)
    assert answer.status_code == 200, answer.text
    assert backend.last_load_kwargs


class _Answer(Exception):
    def __init__(self, status):
        super().__init__(status)
        self.response = type("Response", (), {"status_code": status})()


def _hub_says(monkeypatch, answer):
    from core.inference import hub_reachability

    asked: list = []

    def model_info(api, repo_id, **_kw):
        asked.append(repo_id)
        if isinstance(answer, Exception):
            raise answer

    monkeypatch.setattr(hub_reachability, "model_info", model_info)
    return asked


FAILED_PLANS = [{"entries": [], "plan_failed": True}, ValueError("no plan")]


@pytest.mark.parametrize("plan", FAILED_PLANS)
@pytest.mark.parametrize("answer", [_Answer(503), _Answer(429), ConnectionError("no network")])
def test_a_load_that_may_download_is_refused_while_the_hub_does_not_answer(
    route, monkeypatch, plan, answer
):
    load, evicted = route
    asked = _hub_says(monkeypatch, answer)
    reply, backend = load(plan = plan, local_files_only = False)
    assert reply.status_code == 409 and "does not answer" in reply.json()["detail"]
    assert evicted == [] and not getattr(backend, "last_load_kwargs", None)
    assert len(asked) == 1


@pytest.mark.parametrize("plan", FAILED_PLANS)
@pytest.mark.parametrize("answer", [None, _Answer(404), _Answer(403)])
def test_another_failure_of_the_plan_leaves_a_downloading_load_as_it_was(
    route, monkeypatch, plan, answer
):
    load, _evicted = route
    _hub_says(monkeypatch, answer)
    reply, backend = load(plan = plan, local_files_only = False)
    assert reply.status_code == 200, reply.text
    assert backend.last_load_kwargs


@pytest.mark.parametrize(
    ("size", "said"),
    [(7_751_109_744, "7.8 GB of files"), (30_610_136, "30.6 MB of files"), (None, "needs files")],
)
def test_the_size_is_said_in_a_readable_unit(size, said):
    from core.inference.files_not_here import FilesNotHereError
    assert said in str(FilesNotHereError("image", KLEIN, size))


def test_an_answer_nobody_can_give_leaves_the_load_as_it_was(route, monkeypatch):
    load, _evicted = route
    broken = property(lambda self: (_ for _ in ()).throw(RuntimeError("no answer")))
    base = _FakeBackend, _FakeVideo
    for cls in base:
        monkeypatch.setattr(cls, "asked", broken, raising = False)
    answer, _backend = load()
    assert answer.status_code == 200, answer.text


def test_a_precision_too_large_for_the_card_is_refused_before_anything_goes(
    image_client, monkeypatch
):
    evicted: list = []
    monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.CHAT)
    monkeypatch.setitem(gpu_arbiter._EVICTORS, gpu_arbiter.CHAT, lambda: evicted.append(True))
    backend = _backend(_FakeBackend, lacks = False)
    monkeypatch.setattr(diffusion_module, "get_diffusion_backend", lambda: backend)
    body = {
        "model_path": "unsloth/Z-Image-GGUF",
        "gguf_filename": "z-image-Q4_K_M.gguf",
        "transformer_quant": "int8",
    }
    asked: list = []
    said = "transformer_quant='int8' could not be used: too large. Set Precision to Auto."

    def refusal(fam, repo_id, **pick):
        asked.append({**pick, "repo_id": repo_id})
        return said

    backend.precision_refusal_before_unload = refusal
    answer = image_client.post("/api/inference/images/load", json = body)
    assert answer.status_code == 409 and answer.json()["detail"] == said
    assert evicted == [] and not getattr(backend, "last_load_kwargs", None)
    assert asked[0]["gguf_filename"] == body["gguf_filename"] and asked[0]["kind"] == "gguf"
    backend.precision_refusal_before_unload = lambda *a, **k: None
    answer = image_client.post("/api/inference/images/load", json = body)
    assert answer.status_code == 200, answer.text
