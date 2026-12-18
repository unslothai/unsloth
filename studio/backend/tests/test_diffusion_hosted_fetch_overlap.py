# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cold image loads stage hosted denoiser, hosted text-encoder, hosted BF16 VAE, GGUF and companion files side by side
through ``diffusion_download_pool.run_downloads`` outside ``DiffusionBackend._lock``, so per-stream Xet caps overlap
and UI Cancel / Unload preempts multi-GB hosted text-encoder downloads before ``load_pipeline`` evicts a resident model."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from core.inference import diffusion as dmod
from core.inference import diffusion_download_pool
from core.inference.diffusion import DiffusionBackend, _LoadingState
from utils import hf_xet_fallback

BASE = "Qwen/Qwen-Image-2.1"
GGUF_REPO = "unsloth/Qwen-Image-2.1-GGUF"
GGUF_FILE = "qwen-image-2.1-Q4_K_M.gguf"
HOSTED_REPO = "unsloth/Qwen-Image-2.1-FP8"
DIT_FILE = "Qwen-Image-2.1-INT8-ConvRot.safetensors"
TE_FILE = "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors"
VAE_FILE = "Qwen-Image-2.1-vae-BF16.safetensors"
OVERLAP_ENV = "UNSLOTH_DIFFUSION_HOSTED_FETCH_OVERLAP"
MEET_S = 1.5
START_S = 2.0
# Liveness bound only; cold-worker imports delay the first download by seconds.
FIRST_START_S = 60.0
REAL_DOWNLOAD_WORKERS = diffusion_download_pool.download_workers


def _stub_run_load(
    monkeypatch,
    *,
    base: str = BASE,
    base_files: tuple[str, ...] = ("model_index.json", "scheduler/scheduler_config.json"),
    base_bytes: int = 300,
    dit_prequant = None,
    te_files = None,
    vae_files = None,
    reused_components: tuple[str, ...] = (),
    cache: dict | None = None,
    file_bytes: dict | None = None,
) -> None:
    cache_map = cache if cache is not None else {}
    files_map = file_bytes if file_bytes is not None else {}
    te_plan = (
        {"text_encoder": (HOSTED_REPO, [(TE_FILE, 900)])} if te_files is None else dict(te_files)
    )
    vae_plan = {} if vae_files is None else dict(vae_files)

    def plan_te(*_a, **kw):
        reused_out = kw.get("reused_out")
        if reused_out is not None:
            reused_out.update(reused_components)
        return dict(te_plan)

    monkeypatch.setattr(dmod, "_resolve_base_repo", lambda *a, **k: base)
    monkeypatch.setattr(DiffusionBackend, "_te_prequant_plan_files", staticmethod(plan_te))
    monkeypatch.setattr(
        DiffusionBackend, "_hosted_vae_plan_files", lambda self, *a, **k: dict(vae_plan)
    )
    monkeypatch.setattr(DiffusionBackend, "_te_fp16_pick", lambda self, *a, **k: (None, ()))
    monkeypatch.setattr(
        DiffusionBackend, "_pipeline_planned_denoiser_scheme", lambda self, *a, **k: None
    )
    monkeypatch.setattr(
        DiffusionBackend, "_dit_prequant_plan_source", lambda self, *a, **k: dit_prequant
    )
    monkeypatch.setattr(
        DiffusionBackend, "declared_footprint_shortfall", lambda self, *a, **k: None
    )
    monkeypatch.setattr(dmod, "_assert_base_repo_accessible", lambda *a, **k: None)
    monkeypatch.setattr(dmod, "prefer_ungated_mirror", lambda repo, *a, **k: repo)
    monkeypatch.setattr(dmod, "assert_flux2_pick_compatible", lambda *a, **k: None)
    monkeypatch.setattr(dmod, "assert_flux3_pick_compatible", lambda *a, **k: None)
    monkeypatch.setattr(dmod, "assert_pick_is_not_speech", lambda *a, **k: None)
    monkeypatch.setattr(dmod, "_pick_cached_while_hub_unreachable", lambda *a, **k: False)
    monkeypatch.setattr(
        DiffusionBackend,
        "_estimate_download_bytes",
        staticmethod(lambda *a, **k: (base_bytes, list(base_files))),
    )
    monkeypatch.setattr(
        DiffusionBackend, "_cache_bytes", staticmethod(lambda repo: cache_map.get(repo, 0))
    )
    monkeypatch.setattr(
        DiffusionBackend,
        "_cache_file_bytes",
        staticmethod(lambda repo, name: files_map.get((repo, name), 0)),
    )


def test_pipeline_hosted_denoiser_encoder_and_vae_download_side_by_side(monkeypatch, tmp_path):
    monkeypatch.delenv(OVERLAP_ENV, raising = False)
    monkeypatch.delenv(diffusion_download_pool.WORKERS_ENV, raising = False)
    monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(3, n))
    _stub_run_load(
        monkeypatch,
        dit_prequant = (HOSTED_REPO, DIT_FILE, 700),
        te_files = {"text_encoder": (HOSTED_REPO, [(TE_FILE, 900)])},
        vae_files = {"vae": (HOSTED_REPO, [(VAE_FILE, 250)])},
    )

    barrier = threading.Barrier(3)
    lock = threading.Lock()
    met: dict[str, bool] = {}
    events: dict[str, threading.Event] = {}
    downloaded_before_load: list[tuple[str, str]] = []
    snap = tmp_path / "snapshots" / ("a" * 40)

    def fake_download(
        repo_id,
        filename,
        _token = None,
        *,
        cancel_event = None,
        **_kw,
    ):
        if filename in (DIT_FILE, TE_FILE, VAE_FILE):
            try:
                barrier.wait(timeout = MEET_S)
                ok = True
            except threading.BrokenBarrierError:
                ok = False
            with lock:
                met[filename] = ok
                events[filename] = cancel_event
                downloaded_before_load.append((repo_id, filename))
        path = snap / filename
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"ok")
        return str(path)

    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", fake_download)

    backend = DiffusionBackend()
    load_cancel = threading.Event()
    backend._load_token = 7
    backend._loading = _LoadingState(repo_id = BASE, base_repo = None)
    seen: dict = {}

    def fake_load_pipeline(self, **kw):
        seen["before_load"] = list(downloaded_before_load)
        seen["staged_dir"] = kw.get("_base_local_dir")
        seen["repo_ids"] = self.loading_repo_ids()

    monkeypatch.setattr(DiffusionBackend, "load_pipeline", fake_load_pipeline)
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        _load_token = 7,
        _cancel_event = load_cancel,
    )

    assert met == {DIT_FILE: True, TE_FILE: True, VAE_FILE: True}
    assert set(seen["before_load"]) == {
        (HOSTED_REPO, DIT_FILE),
        (HOSTED_REPO, TE_FILE),
        (HOSTED_REPO, VAE_FILE),
    }
    for name in (DIT_FILE, TE_FILE, VAE_FILE):
        assert events[name] is not None and events[name] is not load_cancel
    assert seen["staged_dir"] == str(snap)
    assert HOSTED_REPO in seen["repo_ids"]


def test_gguf_hosted_encoder_overlaps_and_cancel_preempts_before_evicting_resident_model(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(OVERLAP_ENV, raising = False)
    monkeypatch.delenv(diffusion_download_pool.WORKERS_ENV, raising = False)
    monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(3, n))
    _stub_run_load(
        monkeypatch,
        base_files = ("model_index.json",),
        te_files = {"text_encoder": (HOSTED_REPO, [(TE_FILE, 900)])},
    )

    started = threading.Barrier(3)
    first_started = threading.Event()
    stopped: dict[str, threading.Event] = {}
    gguf_delta_flags: list[bool] = []
    lock_held_during_te: list[bool] = []
    backend = DiffusionBackend()
    resident_state = SimpleNamespace(family = "qwen_image_2_1", pipe = object())
    backend._state = resident_state
    load_cancel = threading.Event()
    backend._load_token = 7
    backend._loading = _LoadingState(repo_id = GGUF_REPO, gguf_filename = GGUF_FILE, base_repo = None)

    def fake_download(
        _repo_id,
        filename,
        _token = None,
        *,
        cancel_event = None,
        **kw,
    ):
        if filename == GGUF_FILE:
            gguf_delta_flags.append(bool(kw.get("gguf_header_delta")))
        if filename in (GGUF_FILE, TE_FILE):
            if filename == TE_FILE:
                lock_held_during_te.append(backend._lock.locked())
            first_started.set()
            started.wait(timeout = START_S)
            assert cancel_event is not None and cancel_event.wait(timeout = 10)
            stopped[filename] = cancel_event
            raise RuntimeError("Cancelled")
        path = tmp_path / filename
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"{}")
        return str(path)

    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", fake_download)
    load_called: list[bool] = []
    monkeypatch.setattr(
        DiffusionBackend, "load_pipeline", lambda self, **_kw: load_called.append(True)
    )

    def cancel_when_both_running() -> None:
        first_started.wait(timeout = FIRST_START_S)
        try:
            started.wait(timeout = START_S)
        except threading.BrokenBarrierError:
            pass
        load_cancel.set()

    canceller = threading.Thread(target = cancel_when_both_running, daemon = True)
    canceller.start()
    backend._run_load(
        repo_id = GGUF_REPO,
        gguf_filename = GGUF_FILE,
        model_kind = "gguf",
        _load_token = 7,
        _cancel_event = load_cancel,
    )
    canceller.join(timeout = 5)

    assert gguf_delta_flags == [True]
    assert lock_held_during_te == [False]
    assert set(stopped) == {GGUF_FILE, TE_FILE}
    assert stopped[GGUF_FILE] is stopped[TE_FILE] and stopped[TE_FILE] is not load_cancel
    assert not load_called
    assert backend._state is resident_state
    assert backend._loading.error == "Cancelled"


def test_shared_artifact_repo_progress_never_double_counts_overlapped_downloads(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(OVERLAP_ENV, raising = False)
    monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(2, n))
    # Unrelated cached sibling (950 B) + cold DiT (700 B) + cold TE (900 B) in the same repo; base is 300 B.
    cache = {BASE: 300, HOSTED_REPO: 950}
    file_bytes: dict[tuple[str, str], int] = {}
    _stub_run_load(
        monkeypatch,
        base_files = ("model_index.json",),
        base_bytes = 300,
        dit_prequant = (HOSTED_REPO, DIT_FILE, 700),
        te_files = {"text_encoder": (HOSTED_REPO, [(TE_FILE, 900)])},
        cache = cache,
        file_bytes = file_bytes,
    )

    both_started = threading.Barrier(2)
    dit_landed = threading.Event()
    sampled: list[tuple[str, int, int]] = []
    backend = DiffusionBackend()
    backend._load_token = 7
    backend._loading = _LoadingState(repo_id = BASE, base_repo = None)

    def fake_download(
        _repo_id,
        filename,
        _token = None,
        **_kw,
    ):
        if filename == DIT_FILE:
            both_started.wait(timeout = START_S)
            file_bytes[(HOSTED_REPO, DIT_FILE)] = 700
            cache[HOSTED_REPO] = 950 + 700 + 200  # DiT 700 done + TE 200 in-flight .incomplete
            dit_landed.set()
        elif filename == TE_FILE:
            both_started.wait(timeout = START_S)
            assert dit_landed.wait(timeout = START_S)
            p = backend.load_progress()
            sampled.append((p["phase"], p["bytes_downloaded"], p["bytes_total"]))
            file_bytes[(HOSTED_REPO, TE_FILE)] = 900
            cache[HOSTED_REPO] = 950 + 700 + 900
        path = tmp_path / filename
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"x")
        return str(path)

    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", fake_download)
    monkeypatch.setattr(
        DiffusionBackend,
        "load_pipeline",
        lambda self, **_kw: sampled.append(
            (
                self.load_progress()["phase"],
                self.load_progress()["bytes_downloaded"],
                self.load_progress()["bytes_total"],
            )
        ),
    )
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        _load_token = 7,
        _cancel_event = threading.Event(),
    )
    assert sampled == [("downloading", 300 + 700 + 200, 1900), ("finalizing", 1900, 1900)]


@pytest.mark.parametrize(
    "env",
    [
        (OVERLAP_ENV, "0"),
        (diffusion_download_pool.WORKERS_ENV, "1"),
    ],
)
def test_kill_switches_preserve_serial_hosted_then_base_order(monkeypatch, tmp_path, env):
    monkeypatch.delenv(OVERLAP_ENV, raising = False)
    monkeypatch.delenv(diffusion_download_pool.WORKERS_ENV, raising = False)
    monkeypatch.setenv(*env)
    if env[0] == diffusion_download_pool.WORKERS_ENV:
        monkeypatch.setattr(diffusion_download_pool, "download_workers", REAL_DOWNLOAD_WORKERS)
    else:
        monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(3, n))
    _stub_run_load(
        monkeypatch,
        base_files = ("model_index.json",),
        dit_prequant = (HOSTED_REPO, DIT_FILE, 700),
        te_files = {"text_encoder": (HOSTED_REPO, [(TE_FILE, 900)])},
    )

    events: list[str] = []
    seen_cancels: list[threading.Event] = []

    def fake_download(
        _repo_id,
        filename,
        _token = None,
        *,
        cancel_event = None,
        **_kw,
    ):
        tag = {DIT_FILE: "dit", TE_FILE: "te", "model_index.json": "base"}[filename]
        events.append(f"{tag}_start")
        seen_cancels.append(cancel_event)
        path = tmp_path / filename
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"{}")
        events.append(f"{tag}_end")
        return str(path)

    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", fake_download)
    monkeypatch.setattr(DiffusionBackend, "load_pipeline", lambda self, **_kw: None)

    backend = DiffusionBackend()
    load_cancel = threading.Event()
    backend._load_token = 7
    backend._loading = _LoadingState(repo_id = BASE, base_repo = None)
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        _load_token = 7,
        _cancel_event = load_cancel,
    )
    assert events == ["dit_start", "dit_end", "te_start", "te_end", "base_start", "base_end"]
    assert all(ev is load_cancel for ev in seen_cancels)


def test_reused_encoder_snapshot_is_not_refetched_and_online_hosted_vae_reuses_previous_root(
    monkeypatch, tmp_path
):
    from huggingface_hub import constants
    from core.inference import diffusion_hosted_vae as hv
    from core.inference.diffusion_te_prequant import TE_PREQUANT_MIRROR_ENV

    monkeypatch.delenv(OVERLAP_ENV, raising = False)
    monkeypatch.delenv(TE_PREQUANT_MIRROR_ENV, raising = False)
    monkeypatch.setattr(diffusion_download_pool, "download_workers", lambda n: min(3, n))
    _stub_run_load(
        monkeypatch,
        base_files = ("model_index.json",),
        te_files = {"text_encoder": (HOSTED_REPO, [(TE_FILE, 900)])},
        reused_components = ("text_encoder",),
    )

    fetched_names: list[str] = []

    def fake_download(
        _repo_id,
        filename,
        _token = None,
        **_kw,
    ):
        fetched_names.append(filename)
        path = tmp_path / filename
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"{}")
        return str(path)

    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", fake_download)
    monkeypatch.setattr(DiffusionBackend, "load_pipeline", lambda self, **_kw: None)

    backend = DiffusionBackend()
    backend._load_token = 7
    backend._loading = _LoadingState(repo_id = BASE, base_repo = None)
    backend._run_load(
        repo_id = BASE,
        model_kind = "pipeline",
        _load_token = 7,
        _cancel_event = threading.Event(),
    )
    assert TE_FILE not in fetched_names
    assert fetched_names == ["model_index.json"]

    # Online hosted_vae_pipe_kwargs after a cache-folder change reuses the file staged in the previous root.
    previous, active = tmp_path / "previous_hub", tmp_path / "active_hub"
    repo_dir = previous / ("models--" + HOSTED_REPO.replace("/", "--"))
    rev = "b" * 40
    (repo_dir / "refs").mkdir(parents = True)
    (repo_dir / "refs" / "main").write_text(rev)
    staged_vae = repo_dir / "snapshots" / rev / VAE_FILE
    staged_vae.parent.mkdir(parents = True)
    staged_vae.write_bytes(b"vae-bytes")
    active.mkdir(parents = True)

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(previous))
    import huggingface_hub

    hub_calls: list[tuple[str, str, str | None]] = []
    real_hf_download = huggingface_hub.hf_hub_download

    def spy_hf_download(repo_id, filename, **kw):
        hub_calls.append((repo_id, filename, kw.get("cache_dir")))
        if kw.get("cache_dir") is None:
            return str(staged_vae)
        return real_hf_download(repo_id, filename, **kw)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", spy_hf_download)
    monkeypatch.setattr(hv, "_vae_config", lambda *a, **k: {"_class_name": "AutoencoderKL"})
    monkeypatch.setattr(hv, "_build_hosted_vae", lambda path, *_a, **_k: ("built", path))

    fam = SimpleNamespace(hosted_bf16_vae = ((BASE, HOSTED_REPO, VAE_FILE),))
    import torch

    out = hv.hosted_vae_pipe_kwargs(
        fam,
        BASE,
        kind = "pipeline",
        dtype = torch.bfloat16,
        cache_dir = str(active),
        local_files_only = False,
    )
    assert out == {"vae": ("built", str(staged_vae))}
    assert hub_calls == [(HOSTED_REPO, VAE_FILE, None)]


@pytest.mark.parametrize("case", ["unchanged", "changed", "disabled", "no_digest"])
def test_online_layered_load_reuses_only_verified_encoder_bytes(monkeypatch, tmp_path, case):
    """A checkpoint-only plan leaves the warm shared encoder to an online Hub read at assembly."""
    import hashlib

    import huggingface_hub as hf
    import torch
    from huggingface_hub import constants, file_download

    base = "Qwen/Qwen-Image-Layered"
    repo = "unsloth/Qwen-Image-FP8"
    name = "Qwen-Image-text_encoder-FP8.safetensors"
    root = tmp_path / "hub"
    folder = root / "models--unsloth--Qwen-Image-FP8"
    old = folder / "snapshots" / ("a" * 40) / name
    current = folder / "snapshots" / ("b" * 40) / name
    old.parent.mkdir(parents = True)
    old.write_bytes(b"previous" if case == "changed" else b"selected")
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text("a" * 40)
    digest = hashlib.sha256(b"selected").hexdigest()
    sibling = SimpleNamespace(
        rfilename = name,
        size = 8,
        lfs = None if case == "no_digest" else {"sha256": digest},
    )

    def listing(self, repo_id, **kwargs):
        assert repo_id == repo
        return SimpleNamespace(sha = "b" * 40, siblings = [sibling])

    plan_te = DiffusionBackend._te_prequant_plan_files
    _stub_run_load(monkeypatch, base = base, base_files = ())
    monkeypatch.setattr(DiffusionBackend, "_te_prequant_plan_files", staticmethod(plan_te))
    target = SimpleNamespace(device = "cuda", backend = "rocm", dtype = torch.bfloat16)
    monkeypatch.setattr(dmod, "resolve_diffusion_device_target", lambda **kw: target)
    monkeypatch.setattr(dmod, "hub_cache_dir", lambda: str(root))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(root))
    monkeypatch.setattr(hf.HfApi, "model_info", listing)
    monkeypatch.setattr(file_download, "are_symlinks_supported", lambda root: False)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_REUSE_TE_SNAPSHOT", "0" if case == "disabled" else "1")
    seen = []

    def fetch(repo_id, filename, *args, **kwargs):
        seen.append((repo_id, filename, current.is_file()))
        return str(old)

    monkeypatch.setattr(hf_xet_fallback, "hf_hub_download_with_xet_fallback", fetch)
    backend = DiffusionBackend()
    monkeypatch.setattr(backend, "load_pipeline", lambda **kw: None)
    backend._load_token = 7
    backend._loading = _LoadingState(repo_id = base, base_repo = None)
    backend._run_load(
        repo_id = base, model_kind = "pipeline", _load_token = 7, _cancel_event = threading.Event()
    )
    assert seen == [(repo, name, case == "unchanged")]
    if case == "unchanged":
        assert current.read_bytes() == b"selected"
    assert (folder / "refs" / "main").read_text() == "a" * 40
