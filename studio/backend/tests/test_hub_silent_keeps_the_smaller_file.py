# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Real from ``_run_load`` to the files asked for; replaced: the Hub, the graphics card and ``load_pipeline``."""

from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
import types

import httpx
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
pytest.importorskip("diffusers")

from core.inference import diffusion as diffusion_mod  # noqa: E402
from core.inference import diffusion_memory, diffusion_te_prequant, hub_reachability  # noqa: E402
from core.inference import video as video_mod  # noqa: E402
from core.inference.diffusion_device import DiffusionDeviceTarget  # noqa: E402

# conftest.py takes them away.
REAL_PAUSES = getattr(hub_reachability, "PAUSES_SECONDS", ())
COMMIT = "a" * 40
KLEIN, KLEIN_INT8 = "unsloth/FLUX.2-klein-4B", "unsloth/FLUX.2-klein-4B-FP8"
KLEIN3, KLEIN3_INT8 = "unsloth/flux-3-image-klein", "unsloth/flux-3-image-klein-FP8"
WAN, WAN_INT8 = "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "unsloth/Wan2.2-TI2V-5B-FP8"
DIT = "transformer/diffusion_pytorch_model.safetensors"
TE = "text_encoder/model.safetensors"


def _model(
    kind,
    upstream = None,
    **components,
):
    parts = {name: ["diffusers", cls] for name, cls in components.items()}
    index = "modular_model_index.json" if upstream else "model_index.json"
    if upstream:
        for name, spec in parts.items():
            spec.append({"pretrained_model_name_or_path": upstream, "subfolder": name})
    files = {index: json.dumps({"_class_name": kind, **parts})}
    for name in parts:
        weights = "model" if name.startswith("text_encoder") else "diffusion_pytorch_model"
        files |= {f"{name}/config.json": "{}", f"{name}/{weights}.safetensors": "x"}
    return files


KLEIN3_TE = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors"
REPOS = {
    KLEIN: _model(
        "Flux2KleinPipeline",
        transformer = "Flux2Transformer2DModel",
        text_encoder = "Qwen3ForCausalLM",
        vae = "AutoencoderKLFlux2",
    ),
    KLEIN_INT8: {"FLUX.2-klein-4B-INT8-ConvRot.safetensors": "x"},
    KLEIN3: _model(
        "Flux3DistilledModularPipeline",
        upstream = "black-forest-labs/flux-3-image-klein",
        transformer = "Flux3Transformer2DModel",
        text_encoder = "Qwen3VLForConditionalGeneration",
        vae = "AutoencoderKLFlux2",
    ),
    KLEIN3_INT8: {"flux-3-image-klein-INT8-ConvRot.safetensors": "x", KLEIN3_TE: "x"},
    WAN: _model(
        "WanPipeline",
        transformer = "WanTransformer3DModel",
        text_encoder = "UMT5EncoderModel",
        vae = "AutoencoderKLWan",
    ),
}
# A fine-tune whose name does not tell which of the two klein sizes it is.
TUNE, TUNE_BASE = "Granddyser/biglove-klein2", "unsloth/FLUX.2-klein-base-9B"
REPOS[TUNE] = {"bigLove_klein2.gguf": "x"}
REPOS[TUNE_BASE] = REPOS[KLEIN]
CARDS = {TUNE: {"base_model": "black-forest-labs/FLUX.2-klein-base-9B"}}
WAN_FILES = {
    "Wan2.2-TI2V-5B-INT8.pt": "x",
    "Wan2.2-TI2V-5B-text_encoder-FP8.safetensors": "x",
}


def _error(status):
    request = httpx.Request("GET", "https://huggingface.co/x")
    if not isinstance(status, int):
        return status("no answer", request = request)
    response = httpx.Response(status, request = request)
    if status in (401, 404):
        from huggingface_hub.errors import RepositoryNotFoundError
        return RepositoryNotFoundError(str(status), response = response)
    if status == 403:
        from huggingface_hub.errors import GatedRepoError
        return GatedRepoError("403", response = response)
    return httpx.HTTPStatusError(str(status), request = request, response = response)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    from huggingface_hub import constants

    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "1")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("utils.hf_cache_settings.active_hf_hub_cache", lambda: str(tmp_path))
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (0.0,) * 5, raising = False)
    monkeypatch.setattr(diffusion_te_prequant, "_confirmed_cache", {})
    monkeypatch.setattr(diffusion_te_prequant, "_unanswered", set())
    hub_reachability.note_hub_success()
    state = types.SimpleNamespace(
        listings = {}, files = {}, asked = [], listed = [], fetched = [], repos = set()
    )

    def fails(table, key):
        status, times = table.get(key, (0, 0))
        if times:
            table[key] = (status, times - 1)
            raise _error(status)

    from huggingface_hub.errors import LocalEntryNotFoundError

    def put(repo, names):
        root = tmp_path / f"models--{repo.replace('/', '--')}"
        (root / "refs").mkdir(parents = True, exist_ok = True)
        (root / "refs" / "main").write_text(COMMIT)
        for name in names:
            path = root / "snapshots" / COMMIT / name
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_text(REPOS[repo][name])
        return root / "snapshots" / COMMIT

    def info(self, repo, **_kw):
        state.listed.append(repo)
        fails(state.listings, repo)
        siblings = [
            types.SimpleNamespace(rfilename = name, size = len(text), lfs = None, blob_id = None)
            for name, text in REPOS[repo].items()
        ]
        return types.SimpleNamespace(
            id = repo, sha = COMMIT, siblings = siblings, gated = False, cardData = CARDS.get(repo)
        )

    def fetch(
        repo,
        name,
        token = None,
        **_kw,
    ):
        state.asked.append(name)
        state.repos.add(repo)
        cached = put(repo, []) / name
        if cached.is_file():
            return str(cached)
        state.fetched.append(name)
        if _kw.get("local_files_only"):
            raise LocalEntryNotFoundError(name)
        fails(state.files, name)
        if name not in REPOS[repo]:
            raise _error(404)
        return str(put(repo, [name]) / name)

    def no_header(*_a, **_kw):
        raise _error(503)

    state.put = put
    monkeypatch.setitem(REPOS, WAN_INT8, {**REPOS[WAN], **WAN_FILES})
    monkeypatch.setattr("huggingface_hub.HfApi.model_info", info)
    monkeypatch.setattr("huggingface_hub.get_hf_file_metadata", no_header)
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda repo_id, filename, **_kw: fetch(repo_id, filename)
    )
    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", fetch)
    yield state
    hub_reachability.note_hub_success()


@pytest.fixture
def card(monkeypatch, request):
    params = getattr(getattr(request.node, "callspec", None), "params", {})
    total = 32_768 if params.get("repo") == WAN else 16_384
    memory = diffusion_memory.DeviceMemory("cuda", "cuda", "discrete_vram", total - 600, total)
    target = DiffusionDeviceTarget(
        device = "cuda",
        dtype = torch.bfloat16,
        backend = "cuda",
        vendor = "nvidia",
        supports_model_cpu_offload = True,
        supports_default_torch_compile = True,
        supports_pinned_transfer = True,
    )
    replaced = {
        "resolve_diffusion_device_target": target,
        "snapshot_device_memory": memory,
        "dense_transformer_supported": True,
        "diffusion_device_scope": contextlib.nullcontext(),
        "select_transformer_quant_scheme": "int8",
        "auto_scheme_candidates": ["int8"],
        "_pipeline_quant_uncompilable_reason": None,
        "_auto_keeps_bf16_reason": None,
        "native_quant_scheme": None,
        "start_probe_table_prewarm": None,
        "join_probe_table_prewarm": None,
    }
    for module in list(sys.modules.values()):
        if getattr(module, "__name__", "").startswith("core.inference"):
            for name in replaced.keys() & vars(module).keys():
                monkeypatch.setattr(module, name, lambda *_a, _value = replaced[name], **_k: _value)


def _backend(monkeypatch, repo):
    backend = (video_mod.VideoBackend if repo == WAN else diffusion_mod.DiffusionBackend)()
    told: list[dict] = []

    def load_pipeline(**kw):
        told.append(kw)
        backend._state = types.SimpleNamespace(repo_id = repo, pipe = None)

    monkeypatch.setattr(backend, "load_pipeline", load_pipeline)
    monkeypatch.setattr(backend, "_kernels_beside_download", lambda *a, **k: None, raising = False)
    return backend, told


def _load(monkeypatch, repo, **settings):
    backend, told = _backend(monkeypatch, repo)
    backend.begin_load(repo, **settings)
    end = time.monotonic() + 120
    while (seen := backend.load_progress())["phase"] not in ("ready", "error"):
        assert time.monotonic() < end
        time.sleep(0.02)
    return (told[0] if told else None), seen.get("error")


def _plan(repo, **settings):
    backend = (video_mod.VideoBackend if repo == WAN else diffusion_mod.DiffusionBackend)()
    plan = backend.download_plan(repo, **settings)
    return {name for entry in plan["entries"] for name in entry["files"]}, plan.get("plan_failed")


PICKS = [
    (KLEIN, KLEIN_INT8, "FLUX.2-klein-4B-INT8-ConvRot.safetensors", {}),
    (KLEIN3, KLEIN3_INT8, "flux-3-image-klein-INT8-ConvRot.safetensors", {}),
    (WAN, WAN_INT8, "Wan2.2-TI2V-5B-INT8.pt", {"transformer_quant": "int8"}),
]


@pytest.mark.parametrize("silent", [0, 1, 4])
@pytest.mark.parametrize("repo, hosted, int8, settings", PICKS)
def test_a_late_answer_still_loads_int8(
    hub, card, monkeypatch, repo, hosted, int8, settings, silent
):
    hub.listings[hosted] = (503, silent)
    told, error = _load(monkeypatch, repo, **settings)
    assert told is not None and error is None
    assert int8 in hub.asked and DIT not in hub.asked


@pytest.mark.parametrize("repo, hosted, int8, settings", PICKS)
def test_without_an_answer_the_load_says_so(hub, card, monkeypatch, repo, hosted, int8, settings):
    hub.listings[hosted] = (503, 10_000)
    told, error = _load(monkeypatch, repo, **settings)
    assert told is None and "Hugging Face does not answer now" in error and hosted in error
    assert not {DIT, TE, int8} & set(hub.asked)


@pytest.mark.parametrize("repo, hosted, int8, settings", PICKS)
def test_the_download_button_fetches_what_the_load_reads(hub, card, repo, hosted, int8, settings):
    files, failed = _plan(repo, **settings)
    assert int8 in files and DIT not in files and not failed
    asked = hub.listed.count(hosted)
    hub.listings[hosted] = (503, 10_000)
    files, failed = _plan(repo, **settings)
    assert failed and (repo != WAN or not files)
    assert hub.listed.count(hosted) <= 2 * asked


def test_the_download_button_does_not_fetch_the_16_bit_encoder(hub, card, monkeypatch):
    monkeypatch.setattr(diffusion_te_prequant, "te_candidate_is_readable", lambda name: bool(name))
    files, failed = _plan(KLEIN3)
    assert KLEIN3_TE in files and TE not in files and not failed
    monkeypatch.setattr(diffusion_te_prequant, "_confirmed_cache", {})
    monkeypatch.setattr(diffusion_te_prequant, "_unanswered", set())
    hub.listings[KLEIN3_INT8] = (503, 10_000)
    assert _plan(KLEIN3)[1]
    assert _plan(KLEIN3)[1]
    hub.listings.pop(KLEIN3_INT8)
    files, failed = _plan(KLEIN3)
    assert not failed and KLEIN3_TE in files and TE not in files


def test_a_load_right_after_a_plan_without_an_answer_asks_for_the_encoder(hub, card, monkeypatch):
    monkeypatch.setattr(diffusion_te_prequant, "te_candidate_is_readable", lambda name: bool(name))
    hub.listings[KLEIN3_INT8] = (503, 1)
    assert _plan(KLEIN3)[1]
    told, error = _load(monkeypatch, KLEIN3)
    assert error is None and KLEIN3_TE in hub.asked and not {DIT, TE} & set(hub.asked)


@pytest.mark.parametrize("status", [401, 403, 404])
@pytest.mark.parametrize("repo, hosted, int8, settings", PICKS[:2])
def test_a_file_that_is_refused_keeps_the_16_bit_way(
    hub, card, monkeypatch, repo, hosted, int8, settings, status
):
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (600.0,) * 5, raising = False)
    hub.listings[hosted] = (status, 10_000)
    told, error = _load(monkeypatch, repo, **settings)
    assert told is not None and error is None and DIT in hub.asked
    assert hub.listed.count(hosted) <= 2


def _dropped(path):
    def fetch(
        *_a,
        local_files_only = False,
        **_kw,
    ):
        if local_files_only:
            return path
        raise _error(httpx.RemoteProtocolError)

    return fetch


@pytest.mark.parametrize("part", ["model", "model, with Cancel", "encoder"])
def test_the_load_step_reads_the_file_on_the_disk_after_a_dropped_connection(
    hub, tmp_path, monkeypatch, part
):
    from core.inference import diffusion_prequant

    path = str(hub.put(KLEIN3_INT8, REPOS[KLEIN3_INT8]) / KLEIN3_TE)
    monkeypatch.setattr("utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", _dropped(path))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _dropped(path))
    monkeypatch.setattr(diffusion_te_prequant, "te_candidate_is_readable", lambda name: bool(name))
    if part == "encoder":
        source = diffusion_te_prequant.TePrequantSource("repo", KLEIN3_INT8, KLEIN3_TE)
        found = diffusion_te_prequant._resolve_checkpoint_path(
            source, None, cache_dir = str(tmp_path)
        )
    else:
        source = diffusion_prequant.PrequantSource("repo", KLEIN3_INT8, KLEIN3_TE)
        cancel = {"cancel_event": threading.Event()} if "Cancel" in part else {}
        found = diffusion_prequant._resolve_checkpoint_path(source, None, str(tmp_path), **cancel)
    assert found == path


def test_the_minimax_h3_encoder_is_read_from_the_disk_after_a_dropped_connection(
    tmp_path, monkeypatch
):
    from core.inference import video_minimax_h3_te

    opened = []
    monkeypatch.setattr(
        "utils.hf_xet_fallback.hf_hub_download_with_xet_fallback", _dropped("the file")
    )
    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained",
        lambda *a, **k: opened.append("config"),
    )
    video_minimax_h3_te.load_h3_quantized_text_encoder("unsloth/MiniMax-H3", "int8", dtype = None)
    assert opened == ["config"]  # comes after the file


@pytest.mark.parametrize("silent", [0, 3, 10_000])
def test_a_fine_tune_gets_the_files_of_its_own_base(hub, card, monkeypatch, silent):
    hub.listings[TUNE] = (503, silent)
    tune = {"gguf_filename": "bigLove_klein2.gguf", "family_override": "flux.2-klein"}
    told, error = _load(monkeypatch, TUNE, **tune)
    assert (told is None) is bool(error) is (silent > 5)
    assert told is None or told["base_repo"] == CARDS[TUNE]["base_model"]
    assert hub.repos <= {TUNE, TUNE_BASE} and KLEIN not in hub.listed


def test_the_download_button_waits_for_the_card_of_a_fine_tune(hub, card):
    tune = {"gguf_filename": "bigLove_klein2.gguf", "family_override": "flux.2-klein"}
    assert not _plan(TUNE, **tune)[1]
    hub.listings[TUNE] = (503, 1)
    assert _plan(TUNE, **tune)[1]


def test_a_fine_tune_on_the_disk_needs_no_card(hub, card, monkeypatch):
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (600.0,) * 5, raising = False)
    hub.put(TUNE, REPOS[TUNE])
    hub.listings = dict.fromkeys(REPOS, (503, 10_000))
    _load(monkeypatch, TUNE, gguf_filename = "bigLove_klein2.gguf", family_override = "flux.2-klein")


def test_an_fp8_pick_is_asked_for_again(hub, card, monkeypatch):
    monkeypatch.setitem(REPOS[KLEIN_INT8], "FLUX.2-klein-4B-FP8.safetensors", "x")
    monkeypatch.setattr(diffusion_mod, "select_transformer_quant_scheme", lambda *a, **k: "fp8")
    hub.listings[KLEIN_INT8] = (503, 3)
    told, error = _load(monkeypatch, KLEIN, transformer_quant = "fp8")
    assert told["_pipeline_prequant_planned"] == "fp8" and DIT not in hub.asked


@pytest.mark.parametrize("repo, hosted, int8, settings", PICKS)
def test_a_download_that_breaks_off_is_started_again(
    hub, card, monkeypatch, repo, hosted, int8, settings
):
    hub.files[int8] = (503, 3)
    told, error = _load(monkeypatch, repo, **settings)
    assert told is not None and error is None
    assert hub.asked.count(int8) == 4 and DIT not in hub.asked


@pytest.mark.parametrize("repo, hosted, int8, settings", PICKS)
def test_a_download_that_never_answers_stops_the_load(
    hub, card, monkeypatch, repo, hosted, int8, settings
):
    hub.files[int8] = (503, 10_000)
    told, error = _load(monkeypatch, repo, **settings)
    assert told is None and "Hugging Face does not answer now" in error and DIT not in hub.asked


@pytest.mark.parametrize(
    "repo, encoder, settings",
    [
        (KLEIN3, KLEIN3_TE, {}),
        (WAN, "Wan2.2-TI2V-5B-text_encoder-FP8.safetensors", {"transformer_quant": "int8"}),
    ],
)
@pytest.mark.parametrize("silent", [3, 10_000])
def test_the_text_encoder_is_asked_for_again(
    hub, card, monkeypatch, repo, encoder, settings, silent
):
    monkeypatch.setattr(diffusion_te_prequant, "te_candidate_is_readable", lambda name: bool(name))
    hub.files[encoder] = (503, silent)
    told, error = _load(monkeypatch, repo, **settings)
    assert encoder in hub.asked and TE not in hub.asked
    assert (told is None) is (silent > 5) and bool(error) is (silent > 5)


@pytest.mark.parametrize("here", ["int8", "16 bit"])
@pytest.mark.parametrize("fault", [503, httpx.ReadTimeout, httpx.ConnectError, "offline"])
@pytest.mark.parametrize("repo, hosted, int8, settings", PICKS)
def test_with_the_files_here_a_load_never_waits(
    hub, card, monkeypatch, repo, hosted, int8, settings, here, fault
):
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (600.0,) * 5, raising = False)
    hosted_encoder = repo != KLEIN and here == "int8"
    base = WAN_INT8 if repo == WAN else repo
    hub.put(
        base,
        [
            name
            for name in REPOS[base]
            if here == "16 bit" or not (name == DIT or (hosted_encoder and name == TE))
        ],
    )
    if here == "int8":
        hub.put(
            hosted,
            [
                name
                for name in REPOS[hosted]
                if name.endswith((".pt", ".safetensors")) and "/" not in name
            ],
        )
    elif repo == WAN:
        for name in WAN_FILES:
            (hub.put(WAN_INT8, []) / name).unlink()
    if fault == "offline":
        monkeypatch.setattr(hub_reachability, "offline_mode", lambda: True)
    else:
        hub.listings = dict.fromkeys(REPOS, (fault, 10_000))
    told, error = _load(monkeypatch, repo, **settings)
    assert error is None and not {DIT, TE} & set(hub.fetched)
    planned = told.get("_pipeline_prequant_planned") or told.get("_denoiser_prequant_skipped")
    assert bool(planned) is (here == "int8")


@pytest.mark.parametrize("repo, hosted, int8, settings", PICKS)
def test_the_page_shows_the_wait_and_cancel_ends_it(
    hub, card, monkeypatch, repo, hosted, int8, settings
):
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (60.0,) * 5)
    hub.listings[hosted] = (503, 10_000)
    backend, told = _backend(monkeypatch, repo)
    backend.begin_load(repo, **settings)
    cancel = backend._cancel_event
    end = time.monotonic() + 60
    while not backend.load_progress().get("waiting_for_hub"):
        assert time.monotonic() < end
        time.sleep(0.02)
    assert backend.load_progress()["phase"] == "downloading"
    backend.unload()
    assert not backend.load_progress().get("waiting_for_hub")
    while hub_reachability.waiting_for_answer(cancel):
        assert time.monotonic() < end
        time.sleep(0.02)
    assert not told and not {DIT, TE, int8} & set(hub.asked)


@pytest.mark.parametrize("silent", [3, 10_000])
@pytest.mark.parametrize("repo, hosted, int8, settings", PICKS)
def test_an_ordinary_file_is_asked_for_again(
    hub, card, monkeypatch, repo, hosted, int8, settings, silent
):
    vae = "vae/diffusion_pytorch_model.safetensors"
    hub.files[vae] = (httpx.RemoteProtocolError, silent)
    told, error = _load(monkeypatch, repo, **settings)
    assert DIT not in hub.asked and (told is None) is (silent > 5)
    if silent > 5:
        assert "Hugging Face does not answer now" in error and "16-bit" not in error
    else:
        assert error is None and hub.asked.count(vae) == 4


def test_two_downloads_at_once_show_the_wait_and_stop_together(hub, card, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS", "2")
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (60.0,) * 5)
    hub.files["vae/diffusion_pytorch_model.safetensors"] = (503, 10_000)
    backend, told = _backend(monkeypatch, KLEIN)
    backend.begin_load(KLEIN)
    end = time.monotonic() + 30
    while not backend.load_progress().get("waiting_for_hub"):
        assert time.monotonic() < end
        time.sleep(0.02)
    cancel = backend._cancel_event
    backend.unload()
    while hub_reachability.waiting_for_answer(cancel):
        assert time.monotonic() < end
        time.sleep(0.02)
    assert not told


@pytest.mark.parametrize("why", ["local files only", "offline"])
@pytest.mark.parametrize("repo, hosted, int8, settings", PICKS)
def test_a_load_kept_off_the_hub_never_waits(
    hub, card, monkeypatch, repo, hosted, int8, settings, why
):
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (600.0,) * 5)
    hub.listings = dict.fromkeys(REPOS, (httpx.ConnectError, 10_000))
    if why == "offline":
        monkeypatch.setattr(hub_reachability, "offline_mode", lambda: True)
        hub.files = dict.fromkeys(REPOS[repo], (httpx.ConnectError, 10_000))
        told, error = _load(monkeypatch, repo, **settings)
    else:
        told, error = _load(monkeypatch, repo, local_files_only = True, **settings)
    assert "Hugging Face does not answer now" not in (error or "")


def test_a_file_here_is_not_asked_for_while_the_hub_gives_no_answer(hub, card, monkeypatch):
    from core.inference import hub_pause

    monkeypatch.setattr(hub_pause, "_pauses", {})
    hub_pause.note_failure("anyone", hub_pause.FILES, httpx.ReadTimeout("no answer"))
    hub.put(KLEIN, [name for name in REPOS[KLEIN] if name != DIT])
    hub.put(KLEIN_INT8, REPOS[KLEIN_INT8])
    told, error = _load(monkeypatch, KLEIN)
    assert error is None and told["_pipeline_prequant_planned"] == "int8"
    assert hub.listed == [] and hub.fetched == []


def test_the_pauses_outlast_a_minute_of_errors_and_end(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", REAL_PAUSES)
    monkeypatch.setattr(hub_reachability.time, "monotonic", lambda: now[0])
    cancel = threading.Event()
    monkeypatch.setattr(cancel, "wait", lambda s: now.__setitem__(0, now[0] + s))

    def asked(
        takes,
        until,
        download = False,
    ):
        now[0] = 0.0

        def ask():
            now[0] += takes.pop(0) if isinstance(takes, list) else takes
            if now[0] < until:
                raise _error(503)
            return now[0]

        return hub_reachability.until_answered(
            ask, cancel, hub_reachability.hub_unanswered, download
        )

    assert asked(0.1, 60) < 65
    assert asked([600, 1, 1], 602, True) < 620
    with pytest.raises(httpx.HTTPStatusError):
        asked(30, 10_000)
    assert now[0] < 130


@pytest.mark.parametrize(
    "error, unanswered",
    [
        (_error(503), True),
        (_error(429), True),
        (_error(404), False),
        (_error(403), False),
        (httpx.RemoteProtocolError("Server disconnected without sending a response."), True),
        (
            type("DownloadTransportError", (type("DownloadStallError", (RuntimeError,), {}),), {})(
                "x"
            ),
            True,
        ),
        (OSError(28, "No space left on device"), False),
        (PermissionError("denied"), False),
    ],
)
def test_what_counts_as_no_answer(error, unanswered):
    assert hub_reachability.download_unanswered(error) is unanswered


def test_fp16_card_plan_refuses_16_bit_when_hosted_int8_is_silent(hub, card, monkeypatch):
    from core.inference.diffusion_prequant import PrequantSource

    source = PrequantSource(
        kind = "repo",
        location = KLEIN_INT8,
        filename = "FLUX.2-klein-4B-INT8-ConvRot.safetensors",
    )
    monkeypatch.setattr(
        diffusion_mod.DiffusionBackend, "_pipeline_planned_denoiser_scheme", lambda *a, **k: None
    )
    monkeypatch.setattr(
        diffusion_mod.DiffusionBackend, "_fp16_hosted_int8_source", lambda *a, **k: source
    )
    hub.listings[KLEIN_INT8] = (503, 10_000)
    _files, failed = _plan(KLEIN)
    assert failed


@pytest.mark.parametrize("which", ["te_prequant", "h3_te"])
def test_video_parallel_cancel_ends_encoder_wait_immediately(hub, monkeypatch, which):
    from core.inference.diffusion_te_prequant import TePrequantSource
    from core.inference.video_minimax_h3_te import h3_te_quant_filename

    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (60.0,) * 5)
    monkeypatch.setattr(diffusion_te_prequant, "te_candidate_is_readable", lambda name: bool(name))
    target_file = (
        "Wan2.2-TI2V-5B-text_encoder-FP8.safetensors"
        if which == "te_prequant"
        else h3_te_quant_filename("int8")
    )
    hub.files[target_file] = (503, 10_000)
    backend = video_mod.VideoBackend()
    pool_stop = threading.Event()
    caught: list[BaseException] = []

    def run():
        with hub_reachability.no_answer_is_no_file():
            hub_reachability.needs_answer_unless(lambda: False, backend._cancel_event)
            try:
                if which == "te_prequant":
                    src = TePrequantSource(kind = "repo", location = WAN_INT8, filename = target_file)
                    backend._fetch_te_prequant({"text_encoder": src}, None, cancel_event = pool_stop)
                else:
                    backend._fetch_h3_te_quant("int8", None, cancel_event = pool_stop)
            except BaseException as exc:  # noqa: BLE001
                caught.append(exc)

    thread = threading.Thread(target = run)
    thread.start()
    end = time.monotonic() + 10
    while not hub_reachability.waiting_for_answer(backend._cancel_event):
        assert time.monotonic() < end
        time.sleep(0.01)
    started = time.monotonic()
    pool_stop.set()
    thread.join(timeout = 5)
    assert not thread.is_alive() and time.monotonic() - started < 2.0 and caught


def test_cached_h3_te_hub_files_uses_local_copy_when_hub_is_silent(hub, monkeypatch):
    from huggingface_hub import HfApi

    from core.inference.video_minimax_h3_te import h3_te_quant_filename, h3_te_quant_source

    repo, filename = h3_te_quant_source("int8"), h3_te_quant_filename("int8")
    monkeypatch.setitem(REPOS, repo, {filename: "x" * 17})
    hub.put(repo, [filename])
    monkeypatch.setattr(hub_reachability, "PAUSES_SECONDS", (600.0,) * 5)
    hub.listings[repo] = (503, 10_000)
    with hub_reachability.no_answer_is_no_file():
        hub_reachability.needs_answer_unless(lambda: False)
        got_repo, got_files = video_mod.VideoBackend._h3_te_quant_hub_files("int8", HfApi())
        assert hub_reachability.silence() is None
    assert got_repo == repo and got_files == [(filename, 17)]
