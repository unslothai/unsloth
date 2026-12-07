# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An image load's files download a few at a time: results keep their order, a cancel or an error stops the rest
and surfaces as itself, ``UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS=1`` is the old serial loop, the Xet RAM check bounds
the count, and the sd.cpp progress bar counts the files still downloading."""

from __future__ import annotations

import threading
import time
import types

import pytest

from core.inference import diffusion_download_pool as pool
from core.inference.diffusion_download_pool import WORKERS_ENV, download_workers, run_downloads
from utils import hf_xet_fallback as xet_module

# Taken before the autouse fixture swaps it out.
REAL_XET_PARALLEL_WORKERS = xet_module.xet_parallel_workers


def _cancelled():
    return RuntimeError("Cancelled")


@pytest.fixture(autouse = True)
def _no_ram_cap(monkeypatch):
    """The RAM check has its own tests; everywhere else the asked count stands."""
    import utils.hf_xet_fallback as xet

    monkeypatch.delenv(WORKERS_ENV, raising = False)
    monkeypatch.setattr(xet, "xet_parallel_workers", lambda wanted, cache_dir = None: wanted)


# ---------------------------------------------------------------------------- the pool


def test_results_keep_task_order_when_later_tasks_finish_first():
    finished: list[int] = []

    def task(i, delay):
        def run(_event):
            time.sleep(delay)
            finished.append(i)
            return f"path-{i}"

        return run

    delays = [0.3, 0.2, 0.1, 0.0]
    out = run_downloads(
        [task(i, d) for i, d in enumerate(delays)],
        cancel = threading.Event(),
        cancelled = _cancelled,
        workers = 4,
    )
    assert out == ["path-0", "path-1", "path-2", "path-3"]
    assert finished[0] == 3, "the tasks really overlapped"


def test_tasks_run_concurrently_up_to_the_worker_count():
    live = 0
    peak = 0
    lock = threading.Lock()

    def run(_event):
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.1)
        with lock:
            live -= 1
        return None

    run_downloads([run] * 7, cancel = threading.Event(), cancelled = _cancelled, workers = 3)
    assert peak == 3


def test_cancel_mid_batch_stops_running_downloads_and_never_starts_queued_ones():
    cancel = threading.Event()
    started: list[int] = []
    stopped: list[int] = []
    lock = threading.Lock()
    both_running = threading.Barrier(2)

    def task(i):
        def run(event):
            with lock:
                started.append(i)
            both_running.wait(5)
            if i == 0:
                cancel.set()  # the user unloads while the first files download
            # A download returns RuntimeError("Cancelled") once its event is set, as the Xet fallback does.
            assert event.wait(5), "the running download was never told to stop"
            with lock:
                stopped.append(i)
            raise RuntimeError("Cancelled")

        return run

    with pytest.raises(RuntimeError, match = "Cancelled"):
        run_downloads([task(i) for i in range(6)], cancel = cancel, cancelled = _cancelled, workers = 2)
    assert sorted(started) == [0, 1], "queued files must not start after the cancel"
    assert sorted(stopped) == sorted(started), "every running download was stopped and waited for"


def test_cancel_before_any_task_raises_the_callers_cancel_error():
    cancel = threading.Event()
    cancel.set()
    ran: list[int] = []

    class Stop(Exception):
        pass

    with pytest.raises(Stop):
        run_downloads(
            [lambda e: ran.append(1)] * 3, cancel = cancel, cancelled = lambda: Stop("x"), workers = 3
        )
    assert ran == []


def test_an_error_surfaces_as_itself_and_stops_the_siblings_without_cancelling_the_load():
    cancel = threading.Event()
    boom = OSError(28, "No space left on device")
    sibling_stopped = threading.Event()
    queued_ran: list[int] = []

    def failing(_event):
        time.sleep(0.05)
        raise boom

    def long_download(event):
        assert event.wait(5), "a sibling of a failed file kept downloading"
        sibling_stopped.set()
        raise RuntimeError("Cancelled")

    def queued(_event):
        queued_ran.append(1)
        return "never"

    with pytest.raises(OSError) as caught:
        run_downloads(
            [long_download, failing, queued, queued], cancel = cancel, cancelled = _cancelled, workers = 2
        )
    assert caught.value is boom, "the original exception, not our own stop"
    assert caught.value.errno == 28
    assert sibling_stopped.is_set()
    assert queued_ran == []
    assert not cancel.is_set(), "an error must not mark the load cancelled"


def test_tasks_keep_the_callers_context(monkeypatch):
    """The account a load acts for is a ContextVar; a pool thread must still see it."""
    from utils.account_context import current_account_id

    seen = run_downloads(
        [lambda e: current_account_id()] * 3,
        cancel = threading.Event(),
        cancelled = _cancelled,
        workers = 3,
    )
    assert seen == [current_account_id()] * 3


def test_one_worker_is_the_serial_loop():
    """workers=1: tasks in order on the calling thread, each handed the load's own event, cancel checked before
    each, so an unset env behaves exactly as before."""
    cancel = threading.Event()
    calls: list[tuple] = []

    def task(i):
        def run(event):
            calls.append(
                (i, event is cancel, threading.current_thread() is threading.main_thread())
            )
            if i == 1:
                cancel.set()
            return i

        return run

    with pytest.raises(RuntimeError, match = "Cancelled"):
        run_downloads([task(i) for i in range(4)], cancel = cancel, cancelled = _cancelled, workers = 1)
    assert calls == [(0, True, True), (1, True, True)]


# ---------------------------------------------------------------------------- worker count


@pytest.mark.parametrize(
    "raw, files, expected",
    [
        (None, 5, pool.DEFAULT_WORKERS),
        ("1", 5, 1),
        ("2", 5, 2),
        ("6", 5, 5),
        ("99", 20, pool.MAX_WORKERS),
        ("0", 5, pool.DEFAULT_WORKERS),
        ("-3", 5, pool.DEFAULT_WORKERS),
        ("many", 5, pool.DEFAULT_WORKERS),
        (None, 1, 1),
        ("4", 0, 1),
    ],
)
def test_worker_count_from_env(monkeypatch, raw, files, expected):
    if raw is not None:
        monkeypatch.setenv(WORKERS_ENV, raw)
    assert download_workers(files) == expected


def test_the_default_count_is_bounded_by_the_xet_ram_check(monkeypatch):
    import utils.hf_xet_fallback as xet

    asked: list[int] = []
    monkeypatch.setattr(
        xet, "xet_parallel_workers", lambda wanted, cache_dir = None: (asked.append(wanted), 1)[1]
    )
    assert download_workers(10) == 1
    assert asked == [pool.DEFAULT_WORKERS]
    # An explicit count is the user's call.
    monkeypatch.setenv(WORKERS_ENV, "4")
    assert download_workers(10) == 4


def test_a_failing_ram_check_falls_back_to_serial(monkeypatch):
    import utils.hf_xet_fallback as xet

    def broken(*_a, **_k):
        raise OSError("no /proc")

    monkeypatch.setattr(xet, "xet_parallel_workers", broken)
    assert download_workers(10) == 1


def _tuning(total_gb, available_gb, limit_gb):
    gb = 1_000_000_000
    profile = types.SimpleNamespace(
        total_ram_bytes = total_gb * gb, available_ram_bytes = available_gb * gb
    )
    return types.SimpleNamespace(
        system_profile = lambda cache_dir = None: profile,
        xet_env_overrides = lambda profile, fail_fast = True: {
            "HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT": str(limit_gb * gb)
        },
        MIN_XET_RAM_BYTES = 4 * gb,
    )


@pytest.mark.parametrize(
    "available_gb, limit_gb, expected",
    [
        (50, 7, 3),  # a 55 GB host: three 7 GB buffers plus the 4 GB floor fit
        (14, 2, 3),  # 16 GB host with most of it free
        (9, 2, 2),
        (6, 2, 1),  # small host: serial, as before
        (3, 1, 1),  # below the floor
    ],
)
def test_xet_parallel_workers_keeps_every_buffer_inside_free_ram(
    monkeypatch, available_gb, limit_gb, expected
):
    for name in (
        "UNSLOTH_DISABLE_XET",
        "UNSLOTH_STABLE_DOWNLOADS",
        "HF_HUB_DISABLE_XET",
        "HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(
        xet_module, "_load_optional", lambda name: _tuning(64, available_gb, limit_gb)
    )
    monkeypatch.setattr(xet_module, "_live_reserved_locked", lambda: 0)
    assert REAL_XET_PARALLEL_WORKERS(3) == expected


def test_xet_parallel_workers_counts_running_downloads_promises(monkeypatch):
    xet, real = xet_module, REAL_XET_PARALLEL_WORKERS
    monkeypatch.delenv("HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT", raising = False)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising = False)
    monkeypatch.setattr(xet, "_load_optional", lambda name: _tuning(64, 50, 7))
    monkeypatch.setattr(xet, "_live_reserved_locked", lambda: 30 * 1_000_000_000)
    assert real(3) == 2


def test_xet_parallel_workers_takes_a_larger_buffer_from_the_environment(monkeypatch):
    xet, real = xet_module, REAL_XET_PARALLEL_WORKERS
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising = False)
    monkeypatch.setenv("HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT", str(20 * 1_000_000_000))
    monkeypatch.setattr(xet, "_load_optional", lambda name: _tuning(64, 50, 7))
    monkeypatch.setattr(xet, "_live_reserved_locked", lambda: 0)
    assert real(3) == 2


def test_xet_parallel_workers_does_not_cap_http_or_guess_without_the_zoo(monkeypatch):
    xet, real = xet_module, REAL_XET_PARALLEL_WORKERS
    monkeypatch.setattr(xet, "_load_optional", lambda name: None)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising = False)
    for name in ("UNSLOTH_DISABLE_XET", "UNSLOTH_STABLE_DOWNLOADS", "UNSLOTH_FORCE_XET"):
        monkeypatch.delenv(name, raising = False)
    assert real(3) == 1, "unknown Xet sizing: stay serial"
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")
    assert real(3) == 3, "HTTP keeps no Xet buffers"


# ---------------------------------------------------------------------------- sd.cpp _fetch_assets


_SD_ASSETS = [
    ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf", "diffusion_model"),
    ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf", "llm"),
    ("unsloth/FLUX.1-schnell", "ae.safetensors", "vae"),
]


def _native(
    monkeypatch,
    tmp_path,
    delays = None,
    fail = None,
):
    import utils.hf_xet_fallback as xet
    from core.inference import sd_cpp_backend as sd

    monkeypatch.setattr(sd, "_fetch_repo_map", lambda assets, tok: {r: r for r, _f, _k in assets})
    calls: list[tuple[str, str]] = []
    events: list[threading.Event] = []

    def _download(repo_id, filename, token, **kwargs):
        calls.append((repo_id, filename))
        events.append(kwargs["cancel_event"])
        time.sleep((delays or {}).get(filename, 0))
        if fail and filename == fail[0]:
            raise fail[1]
        path = tmp_path / filename
        path.write_bytes(b"x" * (len(filename)))
        return str(path)

    monkeypatch.setattr(xet, "hf_hub_download_with_xet_fallback", _download)
    backend = sd.SdCppDiffusionBackend(engine = None)
    backend._loading = sd._SdLoading(repo_id = _SD_ASSETS[0][0], base_repo = "")
    return backend, calls, events


def test_sd_cpp_fetch_parallel_matches_serial(monkeypatch, tmp_path):
    backend, calls, _events = _native(
        monkeypatch, tmp_path, delays = {"z-image-turbo-Q4_K_M.gguf": 0.2}
    )
    parallel = backend._fetch_assets(list(_SD_ASSETS), None)
    assert list(parallel) == ["diffusion_model", "llm", "vae"]
    assert sorted(calls) == sorted((r, f) for r, f, _k in _SD_ASSETS)
    assert backend._loading.downloaded_bytes == sum(len(f) for _r, f, _k in _SD_ASSETS)

    monkeypatch.setenv(WORKERS_ENV, "1")
    backend, calls, events = _native(monkeypatch, tmp_path)
    cancel = threading.Event()
    serial = backend._fetch_assets(list(_SD_ASSETS), None, cancel_event = cancel)
    assert serial == parallel
    assert calls == [(r, f) for r, f, _k in _SD_ASSETS], "one worker keeps the old call order"
    assert all(e is cancel for e in events), "one worker hands the load's own event, as before"


def test_sd_cpp_fetch_surfaces_the_failing_file(monkeypatch, tmp_path):
    err = PermissionError("403 for ae.safetensors")
    backend, _calls, _events = _native(monkeypatch, tmp_path, fail = ("ae.safetensors", err))
    with pytest.raises(PermissionError) as caught:
        backend._fetch_assets(list(_SD_ASSETS), None)
    assert caught.value is err


def test_sd_cpp_fetch_cancelled_before_start_raises_sdcpp_cancelled(monkeypatch, tmp_path):
    from core.inference.sd_cpp_backend import SdCppCancelled

    backend, calls, _events = _native(monkeypatch, tmp_path)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(SdCppCancelled):
        backend._fetch_assets(list(_SD_ASSETS), None, cancel_event = cancel)
    assert calls == []


# ---------------------------------------------------------------------------- diffusers _prefetch_files


def test_diffusers_prefetch_parallel_keeps_the_snapshot_root(monkeypatch, tmp_path):
    import utils.hf_xet_fallback as xet
    from core.inference.diffusion import DiffusionBackend

    monkeypatch.setenv("UNSLOTH_DIFFUSION_NO_MIRROR", "1")
    snap = tmp_path / "models--base--repo" / "snapshots" / "abc"
    calls: list[tuple[str, str]] = []
    delays = {"model.gguf": 0.2, "text_encoder/model.safetensors": 0.1}

    def _download(repo_id, filename, token, **kwargs):
        calls.append((repo_id, filename))
        time.sleep(delays.get(filename, 0))
        return (
            str(tmp_path / "gguf" / filename)
            if filename.endswith(".gguf")
            else str(snap / filename)
        )

    monkeypatch.setattr(xet, "hf_hub_download_with_xet_fallback", _download)
    files = [
        "model_index.json",
        "text_encoder/model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    ]
    root = DiffusionBackend()._prefetch_files(
        "unsloth/X-GGUF", "model.gguf", "base/repo", list(files), None
    )
    assert root == str(snap)
    assert sorted(calls) == sorted(
        [("unsloth/X-GGUF", "model.gguf")] + [("base/repo", f) for f in files]
    )

    calls.clear()
    monkeypatch.setenv(WORKERS_ENV, "1")
    assert DiffusionBackend()._prefetch_files(
        "unsloth/X-GGUF", "model.gguf", "base/repo", list(files), None
    ) == str(snap)
    assert calls == [("unsloth/X-GGUF", "model.gguf")] + [("base/repo", f) for f in files]


def test_diffusers_prefetch_split_roots_still_return_none(monkeypatch, tmp_path):
    import utils.hf_xet_fallback as xet
    from core.inference.diffusion import DiffusionBackend

    monkeypatch.setenv("UNSLOTH_DIFFUSION_NO_MIRROR", "1")

    def _download(repo_id, filename, token, **kwargs):
        root = "a" if filename == "model_index.json" else "b"
        return str(tmp_path / root / filename)

    monkeypatch.setattr(xet, "hf_hub_download_with_xet_fallback", _download)
    assert (
        DiffusionBackend()._prefetch_files(
            str(tmp_path), None, "base/repo", ["model_index.json", "vae/x.safetensors"], None
        )
        is None
    )


# ---------------------------------------------------------------------------- sd.cpp progress


def _partial(root, repo, name, nbytes):
    blob = root / f"models--{repo.replace('/', '--')}" / "blobs" / name
    blob.parent.mkdir(parents = True, exist_ok = True)
    blob.write_bytes(b"\0" * nbytes)
    return blob


def test_sd_cpp_progress_sums_files_downloading_together(monkeypatch, tmp_path):
    from core.inference import diffusion as dmod
    from core.inference import sd_cpp_backend as sd
    from huggingface_hub import constants as hf_constants

    monkeypatch.setattr(dmod, "hub_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
    key_a, key_b, key_c = "a" * 64, "b" * 64, "c" * 40
    backend = sd.SdCppDiffusionBackend(engine = None)
    loading = sd._SdLoading(repo_id = "r/gguf", base_repo = "", expected_bytes = 1000)
    # Stale partial of the encoder from an earlier killed process: not this load's bytes.
    stale = _partial(tmp_path, "r/te", f"{key_b}.0badf00d.incomplete", 50)
    loading.inflight_baseline = {str(stale): 50}
    loading.inflight_files = {
        ("r/gguf", "dit.gguf"): (key_a, 300),
        ("r/te", "te.gguf"): (key_b, 600),
        ("r/vae", "ae.safetensors"): (key_c, 100),
    }
    backend._loading = loading
    assert backend.load_progress()["bytes_downloaded"] == 0

    # Two files land bytes at once; an unrelated partial in the same repo is not counted.
    _partial(tmp_path, "r/gguf", f"{key_a}.incomplete", 120)
    live = _partial(tmp_path, "r/te", f"{key_b}.12345678.incomplete", 200)
    _partial(tmp_path, "r/te", f"{'d' * 64}.incomplete", 999)
    progress = backend.load_progress()
    assert progress["phase"] == "downloading"
    assert progress["bytes_downloaded"] == 120 + 200

    # The encoder lands: its partial goes before its size is added, and the bar must not step back.
    live.unlink()
    assert backend.load_progress()["bytes_downloaded"] == 320
    with backend._lock:
        loading.inflight_files.pop(("r/te", "te.gguf"))
        loading.downloaded_bytes += 600
    assert backend.load_progress()["bytes_downloaded"] == 600 + 120

    # The VAE lands (its blob is whole on disk) before its download call returns: it counts already.
    landed = _partial(tmp_path, "r/vae", key_c, 100)
    assert backend.load_progress()["bytes_downloaded"] == 600 + 120 + 100
    landed.unlink()

    # A partial larger than its file is capped at the file's size.
    _partial(tmp_path, "r/vae", f"{key_c}.incomplete", 5000)
    assert backend.load_progress()["bytes_downloaded"] == 600 + 120 + 100


def test_sd_cpp_progress_moves_during_a_parallel_fetch(monkeypatch, tmp_path):
    """End to end through _fetch_assets: the bar reads in-flight bytes while two downloads are still running, and
    finishes at the expected total."""
    import utils.hf_xet_fallback as xet
    from core.inference import diffusion as dmod
    from core.inference import sd_cpp_backend as sd
    from huggingface_hub import constants as hf_constants

    cache = tmp_path / "hub"
    monkeypatch.setattr(dmod, "hub_cache_dir", lambda: str(cache))
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(sd, "_fetch_repo_map", lambda assets, tok: {r: r for r, _f, _k in assets})
    sizes = {"dit.gguf": 400, "te.gguf": 600}
    keys = {"dit.gguf": "1" * 64, "te.gguf": "2" * 64}
    assets = [("r/gguf", "dit.gguf", "diffusion_model"), ("r/te", "te.gguf", "llm")]
    halfway = threading.Barrier(3)
    release = threading.Event()

    def _download(repo_id, filename, token, **kwargs):
        part = _partial(cache, repo_id, f"{keys[filename]}.incomplete", sizes[filename] // 2)
        halfway.wait(5)
        assert release.wait(5)
        blob = part.with_name(keys[filename])
        part.rename(blob)
        blob.write_bytes(b"\0" * sizes[filename])
        return str(blob)

    monkeypatch.setattr(xet, "hf_hub_download_with_xet_fallback", _download)
    backend = sd.SdCppDiffusionBackend(engine = None)
    backend._loading = sd._SdLoading(repo_id = "r/gguf", base_repo = "", expected_bytes = 1000)
    backend._loading.inflight_files = {(repo, fn): (keys[fn], sizes[fn]) for repo, fn, _k in assets}
    out: dict = {}
    worker = threading.Thread(target = lambda: out.update(backend._fetch_assets(assets, None)))
    worker.start()
    halfway.wait(5)
    mid = backend.load_progress()
    release.set()
    worker.join(10)
    assert mid["bytes_downloaded"] == 500, "both half-written files count while they download"
    assert 0.49 < mid["fraction"] < 0.51
    end = backend.load_progress()
    assert end["bytes_downloaded"] == 1000
    assert end["phase"] == "finalizing"
    assert set(out) == {"diffusion_model", "llm"}


def test_picked_component_files_download_together(monkeypatch, tmp_path):
    import core.inference.diffusion as D
    import core.inference.diffusion_comfy_components as C
    import utils.hf_xet_fallback as xet

    monkeypatch.setenv(WORKERS_ENV, "3")
    live = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def _download(repo_id, filename, token, **kwargs):
        assert isinstance(kwargs["cancel_event"], threading.Event)
        with lock:
            live["now"] += 1
            live["peak"] = max(live["peak"], live["now"])
        time.sleep(0.2)
        with lock:
            live["now"] -= 1
        return str(tmp_path / filename)

    seen = {}

    def _plan(**kwargs):
        refs = [types.SimpleNamespace(repo_id = "o/r", filename = f) for f in ("a", "b", "c")]
        seen["paths"] = kwargs["resolve_hub_all"](refs)
        return None

    monkeypatch.setattr(xet, "hf_hub_download_with_xet_fallback", _download)
    monkeypatch.setattr(D, "_component_index", lambda *a, **k: {})
    monkeypatch.setattr(C, "plan_component_overrides", _plan)
    fam = types.SimpleNamespace(name = "flux")
    D.DiffusionBackend()._plan_component_overrides(fam, "o/dit", "o/base", ["o/r/a"], "o/r/c", None)
    assert seen["paths"] == [str(tmp_path / f) for f in ("a", "b", "c")]
    assert live["peak"] == 3
