# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from core.inference.lookup_tables import LAZY_READ_AUTO_MIN_BYTES
from hub.services.models import cache_inventory, gguf_variants as gv
from hub.utils import gguf as hub_gguf, gguf_lookup_tables as glt, inventory_scan

GIB = 1 << 30
REPO = "org/Slow-GGUF"


class _Info(SimpleNamespace):
    """Weakly referenced by the listing cache, like ModelInfo."""


@pytest.fixture
def hub(tmp_path, monkeypatch):
    calls = []

    class _Api:
        def __init__(
            self,
            token = None,
            **_kw,
        ):
            pass

        def model_info(self, repo_id, **_kw):
            calls.append(repo_id)
            size = 2 * LAZY_READ_AUTO_MIN_BYTES
            return _Info(
                id = repo_id,
                sha = "a" * 40,
                tags = ["gguf"],
                gguf = {"architecture": "qwen4exp"},
                siblings = [
                    SimpleNamespace(rfilename = f"Slow-{q}.gguf", size = size, lfs = None)
                    for q in ("Q4_K_M", "Q8_0")
                ],
            )

    cache = tmp_path / "hub"
    cache.mkdir()
    monkeypatch.setattr("huggingface_hub.HfApi", _Api)
    monkeypatch.setattr("hub.utils.hf_cache_state.hf_cache_roots", lambda *a, **k: [cache])
    hub_gguf._hub_listings.clear()
    yield SimpleNamespace(calls = calls, cache = cache)
    hub_gguf._hub_listings.clear()


def _cached_repo(
    cache,
    repo_id,
    blob = "b" * 64,
):
    repo = cache / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo / "snapshots" / ("c" * 40)
    for folder in (repo / "blobs", repo / "refs", snapshot):
        folder.mkdir(parents = True)
    (repo / "refs" / "main").write_text(snapshot.name)
    (repo / "blobs" / blob).write_bytes(b"GGUF")
    (snapshot / "Slow-Q4_K_M.gguf").symlink_to(repo / "blobs" / blob)
    return repo


async def _details_done():
    held = gv._extras_inflight[asyncio.get_running_loop()]
    await asyncio.wait([task for _base, task in held.values()])


def test_slow_details_arrive_behind_the_list(hub, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(gv, "_EXTRAS_WAIT_S", 0.2)
    monkeypatch.setattr(gv, "_host_streams_lookup_tables", lambda: release.wait(30))
    monkeypatch.setattr(gv, "_listing_lazy_mode", lambda: "auto")
    monkeypatch.setattr(glt, "remote_lookup_info", lambda *a, **k: ("qwen4exp", 7 * GIB))

    async def run():
        first = await gv.get_gguf_variants_response(REPO)
        release.set()
        await _details_done()
        return first, await gv.get_gguf_variants_response(REPO)

    first, second = asyncio.run(run())
    assert first.extras_pending
    assert [v.size_bytes for v in first.variants] == [2 * LAZY_READ_AUTO_MIN_BYTES] * 2
    assert not second.extras_pending
    assert [v.lookup_table_bytes for v in second.variants] == [7 * GIB] * 2
    assert hub.calls == [REPO]


def test_details_slower_than_the_wait_every_time_still_arrive(hub, monkeypatch):
    runs = []

    async def slow(answer, *_a, **_k):
        runs.append(1)
        await asyncio.sleep(0.2)
        return answer

    monkeypatch.setattr(gv, "_EXTRAS_WAIT_S", 0.02)
    monkeypatch.setattr(gv, "_with_lookup_tables", slow)

    async def run():
        first = await gv.get_gguf_variants_response(REPO)
        await _details_done()
        second = await gv.get_gguf_variants_response(REPO)
        return first, second, gv._extras_inflight[asyncio.get_running_loop()]

    first, second, held = asyncio.run(run())
    assert first.extras_pending and not second.extras_pending
    assert len(runs) == 1
    assert not held


def test_ten_models_opened_quickly_do_not_block_a_list(hub, monkeypatch):
    release = threading.Event()
    disk_pool = ThreadPoolExecutor(4)
    monkeypatch.setattr(gv, "_DISK_LISTING_POOL", disk_pool)
    monkeypatch.setattr(gv, "_EXTRAS_WAIT_S", 0.05)
    monkeypatch.setattr(gv, "_host_streams_lookup_tables", lambda: release.wait(30) and False)

    async def run():
        try:
            answers = await asyncio.gather(
                *(gv.get_gguf_variants_response(f"org/M{i}-GGUF") for i in range(10))
            )
            await asyncio.wait_for(gv.listing_thread(True, int), 5)
        finally:
            release.set()
        await _details_done()
        return answers

    answers = asyncio.run(run())
    disk_pool.shutdown()
    assert all(a.extras_pending and len(a.variants) == 2 for a in answers)
    assert sum(t.name.startswith("gguf-details") for t in threading.enumerate()) <= 4


def test_failed_details_leave_a_complete_list(hub, monkeypatch):
    async def broken(*_a, **_k):
        raise RuntimeError("no details")

    monkeypatch.setattr(gv, "_with_lookup_tables", broken)
    answer = asyncio.run(gv.get_gguf_variants_response(REPO))
    assert len(answer.variants) == 2
    assert not answer.extras_pending


def test_the_list_reads_no_other_cached_repo(hub, monkeypatch):
    _cached_repo(hub.cache, REPO)
    _cached_repo(hub.cache, "org/Other-GGUF")
    walked = []
    real = inventory_scan._recover_repo_dropped_by_scan
    monkeypatch.setattr(
        inventory_scan,
        "_recover_repo_dropped_by_scan",
        lambda repo_dir, **kw: walked.append(repo_dir.name) or real(repo_dir, **kw),
    )
    monkeypatch.setattr(
        inventory_scan, "_compute_all_hf_cache_scans", lambda: pytest.fail("walked every repo")
    )
    blobs = gv._local_main_gguf_blobs_by_quant(REPO)
    assert blobs == {"q4_k_m": {"Slow-Q4_K_M.gguf": {"b" * 64}}}
    assert walked == ["models--org--Slow-GGUF"]


def test_one_repo_reads_like_the_full_scan(hub, monkeypatch):
    repo = _cached_repo(hub.cache, REPO)
    _cached_repo(hub.cache, "org/Other-GGUF")
    (repo / "refs" / "gone").write_text("d" * 40)
    inventory_scan.invalidate_hf_cache_scans()
    monkeypatch.setattr(inventory_scan, "hf_cache_roots", lambda *a, **k: [hub.cache])
    full = [
        info
        for scan in cache_inventory.all_hf_cache_scans()
        for info in scan.repos
        if info.repo_id == REPO
    ]
    own = cache_inventory.cached_model_repo_infos(REPO)
    assert len(full) == len(own) == 1
    assert cache_inventory._repo_gguf_blob_map(own[0]) == cache_inventory._repo_gguf_blob_map(
        full[0]
    )
    inventory_scan.invalidate_hf_cache_scans()


def test_lists_opened_together_probe_the_host_once(monkeypatch):
    probes = []

    def probe():
        probes.append(1)
        time.sleep(0.05)
        return SimpleNamespace(lookup_tables_stream_by_default = lambda: True)

    monkeypatch.setattr(gv, "_lookup_host_streams", [None, 0.0])
    monkeypatch.setattr("routes.inference.get_llama_cpp_backend", probe)
    threads = [threading.Thread(target = gv._host_streams_lookup_tables) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(probes) == 1


def test_the_local_blobs_hold_a_standalone_engram_table(hub):
    """The update check needs the table on disk: a `.gguf_file` is not a `.gguf`."""
    repo = _cached_repo(hub.cache, REPO)
    snapshot = repo / "snapshots" / ("c" * 40)
    table = "engram/Slow-engram-Q5_1.gguf_file"
    (repo / "blobs" / ("e" * 64)).write_bytes(b"GGUF")
    (snapshot / "engram").mkdir()
    (snapshot / table).symlink_to(repo / "blobs" / ("e" * 64))
    inventory_scan.invalidate_hf_cache_scans()
    blobs = gv._local_main_gguf_blobs_by_quant(REPO)
    assert blobs["q4_k_m"][table] == {"e" * 64}
    # Other callers of the blob map keep their GGUF-only view.
    own = cache_inventory.cached_model_repo_infos(REPO)
    assert table not in cache_inventory._repo_gguf_blob_map(own[0], include_companions = True)
    inventory_scan.invalidate_hf_cache_scans()
