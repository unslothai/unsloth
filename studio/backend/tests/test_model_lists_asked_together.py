# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import builtins
import io
import json
import os
import random
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import pytest

from hub.services.models import cache_inventory
from hub.utils import inventory_scan, partial_verdict_cache
from utils import hidden_models, scan_listing
from utils import scan_memo as scan_memo_module
from utils.scan_memo import scan_memo

BACKEND = Path(__file__).resolve().parents[1]
CONFIG = {"architectures": ["LlamaForCausalLM"], "model_type": "llama"}


def _repo(
    hub: Path,
    name: str,
    config: dict = CONFIG,
) -> Path:
    repo, commit = hub / f"models--org--{name}", "c" * 40
    snapshot = repo / "snapshots" / commit
    snapshot.mkdir(parents = True)
    (repo / "blobs").mkdir()
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(commit)
    (snapshot / "config.json").write_text(json.dumps(config))
    (snapshot / "model.safetensors").write_bytes(b"weights")
    return snapshot


@pytest.fixture
def hub(monkeypatch, tmp_path):
    folder = tmp_path / "hub"
    folder.mkdir()
    monkeypatch.setattr(inventory_scan, "hf_cache_roots", lambda: [folder])
    inventory_scan.invalidate_hf_cache_scans(sizes = False)
    partial_verdict_cache.invalidate()
    yield folder
    inventory_scan.invalidate_hf_cache_scans(sizes = False)


def _cached_models() -> dict[str, dict]:
    response = asyncio.run(cache_inventory.list_cached_models_response())
    assert response["scan_confirmed"]
    return {row["repo_id"]: row for row in response["cached"]}


async def _scan(name: str, factory):
    return await inventory_scan.shared_scan({}, (name,), factory)


def test_scans_of_different_lists_run_in_turn():
    running, most, order = 0, 0, []

    async def main():
        async def scan(name):
            nonlocal running, most
            running += 1
            most = max(most, running)
            await asyncio.sleep(0.02)
            running -= 1
            order.append(name)
            return name

        names = ("local", "models", "gguf")
        return await asyncio.gather(*(_scan(name, lambda name = name: scan(name)) for name in names))

    assert asyncio.run(main()) == ["local", "models", "gguf"] == order
    assert most == 1
    assert inventory_scan._last_scan_turn == {}


def test_a_scan_that_hangs_holds_up_the_others_only_for_a_while(monkeypatch):
    monkeypatch.setattr(inventory_scan, "_SCAN_TURN_SECONDS", 0.05)

    async def main():
        forever = asyncio.Event()

        async def quick():
            return "ready"

        stuck = asyncio.create_task(_scan("local", forever.wait))
        await asyncio.sleep(0)
        others = asyncio.gather(_scan("models", quick), _scan("gguf", quick))
        assert await asyncio.wait_for(others, 5) == ["ready", "ready"]
        assert not stuck.done()
        forever.set()
        await stuck

    asyncio.run(main())
    assert inventory_scan._last_scan_turn == {}


def test_several_scans_that_hang_hold_up_a_waiting_one_only_once(monkeypatch):
    monkeypatch.setattr(inventory_scan, "_SCAN_TURN_SECONDS", 0.5)

    async def main():
        forever = asyncio.Event()

        async def quick():
            return "ready"

        stuck = [asyncio.create_task(_scan(name, forever.wait)) for name in "abcd"]
        await asyncio.sleep(0)
        started = time.monotonic()
        assert await asyncio.wait_for(_scan("models", quick), 9) == "ready"
        assert time.monotonic() - started < 1.2
        assert not any(task.done() for task in stuck)
        # All of them have had their turn by now, so a later request waits for none.
        started = time.monotonic()
        assert await asyncio.wait_for(_scan("gguf", quick), 9) == "ready"
        assert time.monotonic() - started < 0.4
        forever.set()
        await asyncio.gather(*stuck)

    asyncio.run(main())
    assert inventory_scan._last_scan_turn == {} == inventory_scan._flight_turns


def test_a_scan_that_is_cancelled_lets_the_next_one_go():
    async def main():
        forever = asyncio.Event()

        async def quick():
            return "ready"

        flights: dict = {}
        running = asyncio.create_task(inventory_scan.shared_scan(flights, ("a",), forever.wait))
        await asyncio.sleep(0)
        waiting = asyncio.create_task(inventory_scan.shared_scan(flights, ("b",), forever.wait))
        await asyncio.sleep(0)
        last = asyncio.create_task(_scan("models", quick))
        await asyncio.sleep(0)
        for flight in list(flights.values()):
            flight.cancel()
        assert await asyncio.wait_for(last, 2) == "ready"
        await asyncio.gather(running, waiting, return_exceptions = True)

    asyncio.run(main())
    assert inventory_scan._last_scan_turn == {} == inventory_scan._flight_turns


def test_a_request_that_joins_a_waiting_scan_sees_what_changed_before_it_asked(tmp_path):
    path = tmp_path / "config.json"
    path.write_bytes(b"old")

    async def main():
        flights: dict = {}
        go = asyncio.Event()

        async def first():
            scan_listing.scan_bytes(path)
            await go.wait()

        async def second():
            return scan_listing.scan_bytes(path)

        async def ask(name, factory):
            with scan_memo():
                return await inventory_scan.shared_scan(flights, (name,), factory)

        tasks = [asyncio.create_task(ask("a", first)), asyncio.create_task(ask("b", second))]
        await asyncio.sleep(0.05)
        path.write_bytes(b"newer")
        tasks.append(asyncio.create_task(ask("b", second)))
        await asyncio.sleep(0.05)
        go.set()
        return await asyncio.gather(*tasks)

    assert asyncio.run(main())[1:] == [b"newer", b"newer"]
    assert scan_memo_module._shared == {} and scan_memo_module._open_scopes == 0


def test_accounts_that_ask_at_once_each_get_their_own_lists(hub, monkeypatch, tmp_path):
    from auth import policy
    from hub.services.models import account_access as access
    from utils.account_context import OWNER, AccountContext, arun_as, run_as

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: True)
    monkeypatch.setattr(access, "_public_repos", {})
    monkeypatch.setattr(access, "repo_is_public", lambda *a: False)
    alice, bob = AccountContext("a" * 32, "alice"), AccountContext("b" * 32, "bob")
    for name in ("Alice", "Bob"):
        _repo(hub, name)
        with open(_repo(hub, f"{name}-GGUF") / "model-Q4_K_M.gguf", "wb") as weights:
            weights.write(b"GGUF" + bytes(64))
    for account, name in ((alice, "Alice"), (bob, "Bob")):
        run_as(account, access.record_model_grant, f"org/{name}")
        run_as(account, access.record_model_grant, f"org/{name}-GGUF")

    async def main():
        lists = (
            cache_inventory.list_cached_models_response,
            cache_inventory.list_cached_gguf_response,
        )
        return await asyncio.gather(
            *(arun_as(who, ask()) for ask in lists for who in (alice, bob, OWNER))
        )

    models, gguf = [], []
    for index, answer in enumerate(asyncio.run(main())):
        (models if index < 3 else gguf).append({row["repo_id"] for row in answer["cached"]})
    assert [names & {"org/Alice", "org/Bob"} for names in models] == [
        {"org/Alice"},
        {"org/Bob"},
        {"org/Alice", "org/Bob"},
    ]
    assert gguf == [{"org/Alice-GGUF"}, {"org/Bob-GGUF"}, {"org/Alice-GGUF", "org/Bob-GGUF"}]


def test_a_scan_that_fails_lets_the_next_one_go():
    async def main():
        async def fails():
            raise OSError("gone")

        async def quick():
            return "ready"

        return await asyncio.wait_for(
            asyncio.gather(_scan("local", fails), _scan("models", quick), return_exceptions = True), 2
        )

    failed, ready = asyncio.run(main())
    assert isinstance(failed, OSError) and ready == "ready"


def test_the_small_files_of_a_model_are_read_once_per_list(hub, monkeypatch):
    for index in range(3):
        _repo(hub, f"Model{index}")
    assert len(_cached_models()) == 3
    inventory_scan.invalidate_hf_cache_scans(sizes = False)

    read: Counter = Counter()
    real = builtins.open

    def counted(file, *args, **kwargs):
        if not isinstance(file, int):
            read[os.fspath(file)] += 1
        return real(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counted)
    monkeypatch.setattr(io, "open", counted)
    assert len(_cached_models()) == 3
    monkeypatch.undo()

    small = {
        path: count
        for path, count in read.items()
        if Path(path).name in ("config.json", "main") and Path(path).is_file()
    }
    assert sum(path.endswith("config.json") for path in small) == 3
    # huggingface_hub reads refs/main once more, in its own scan.
    assert all(count == (1 if path.endswith("config.json") else 2) for path, count in small.items())


def test_a_changed_config_shows_on_the_next_request(hub):
    snapshot = _repo(hub, "Model")
    assert not _cached_models()["org/Model"].get("quant_method")
    (snapshot / "config.json").write_text(
        json.dumps({**CONFIG, "quantization_config": {"quant_method": "bitsandbytes"}})
    )
    assert _cached_models()["org/Model"]["quant_method"] == "bitsandbytes"


def test_a_scan_uses_what_another_one_read_after_it_was_asked(tmp_path):
    path = tmp_path / "config.json"
    path.write_bytes(b"old")
    late, early, go = threading.Event(), threading.Event(), threading.Event()
    seen = {}

    def asked_early():
        with scan_memo():
            early.set()
            assert go.wait(9)
            seen["early"] = scan_listing.scan_bytes(path), scan_listing.scan_stat(path).st_size
            seen["names"] = [entry.name for entry in scan_listing.folder_entries(tmp_path)]

    def asked_late():
        with scan_memo():
            seen["late"] = scan_listing.scan_bytes(path), scan_listing.scan_stat(path).st_size
        late.set()

    first = threading.Thread(target = asked_early)
    first.start()
    assert early.wait(9)
    with scan_memo():
        assert scan_listing.scan_bytes(path) == b"old"
        assert scan_listing.scan_stat(path).st_size == 3
        scan_listing.folder_entries(tmp_path)
        path.write_bytes(b"newer")
        (tmp_path / "added").touch()
        # Asked after the change: it must read again, whatever the others have.
        threading.Thread(target = asked_late).start()
        assert late.wait(9)
        assert scan_listing.scan_bytes(path) == b"old"
        inventory_scan.invalidate_scan_memos()
        assert scan_listing.scan_bytes(path) == b"newer"
        path.write_bytes(b"newest!")
        go.set()
        first.join(9)
    assert seen["late"] == (b"newer", 5)
    # Read by the others since it was asked, so as new as its own lookup could have been.
    assert seen["early"] == (b"newer", 7)
    assert set(seen["names"]) == {"config.json", "added"}
    assert scan_memo_module._shared == {} and scan_memo_module._open_scopes == 0


def test_scan_text_reads_like_pathlib(tmp_path):
    path = tmp_path / "config.json"
    for data in (b"", b"a\r\nb\rc\n", "\ufeff{}".encode(), "\u00fc\u2028".encode()):
        path.write_bytes(data)
        with scan_memo():
            assert scan_listing.scan_text(path) == path.read_text(encoding = "utf-8")
            assert scan_listing.scan_text(path) == path.read_text(encoding = "utf-8")
    path.write_bytes(b"\xff")
    with pytest.raises(UnicodeDecodeError):
        scan_listing.scan_text(path)
    with scan_memo(), pytest.raises(FileNotFoundError):
        scan_listing.scan_text(tmp_path / "missing")


def test_scan_bytes_never_keeps_a_cut_or_a_large_file(tmp_path, monkeypatch):
    monkeypatch.setattr(scan_listing, "_KEPT_FILE_BYTES", 8)
    path = tmp_path / "file"
    path.write_bytes(b"123456")
    with scan_memo():
        assert scan_listing.scan_bytes(path, 3) == b"123"
        assert scan_listing.scan_bytes(path) == b"123456"
        path.write_bytes(b"abcdef")
        assert scan_listing.scan_bytes(path) == b"123456"
        assert scan_listing.scan_bytes(path, 3) == b"123"
    with scan_memo():
        path.write_bytes(b"123456789")
        assert scan_listing.scan_bytes(path) == b"123456789"
        path.write_bytes(b"987654321")
        assert scan_listing.scan_bytes(path) == b"987654321"


def test_the_hidden_repositories_are_collected_once_per_scan(monkeypatch):
    calls = []
    real = hidden_models.decision_api_repo_ids
    monkeypatch.setattr(hidden_models, "decision_api_repo_ids", lambda: calls.append(1) or real())
    with scan_memo():
        assert not any(hidden_models.is_hidden_model(f"org/model-{index}") for index in range(9))
        assert hidden_models.is_hidden_model("ggml-org/models")
    assert len(calls) == 1
    hidden_models.is_hidden_model("org/model")
    assert len(calls) == 2


def test_a_hidden_repository_is_found_in_a_path_as_before():
    def before(value: str, repo_ids: set[str]) -> bool:
        parts = [part for part in value.lower().replace("\\", "/").split("/") if part]
        for repo_id in repo_ids:
            owner, name = repo_id.split("/", 1)
            if f"models--{owner}--{name}" in parts:
                return True
            if any(
                parts[index] == owner and parts[index + 1] == name
                for index in range(len(parts) - 1)
            ):
                return True
        return False

    rng = random.Random(7)
    words = ("a", "b", "a-", "-b", "a--b", "--", "models", "models--a", "b--a", "Org")
    ids = {f"{x}/{y}".lower() for x in words for y in words if rng.random() < 0.3}
    found = 0
    for _ in range(4000):
        parts = [rng.choice(words) for _ in range(rng.randint(1, 4))]
        if rng.random() < 0.5:
            parts.append("models--" + "--".join(rng.choices(words, k = rng.randint(1, 3))))
        value = rng.choice(("/", "\\", "//")).join(parts)
        some = set(rng.sample(sorted(ids), 6))
        assert hidden_models._path_contains_repo_id(value, some) is before(value, some), value
        found += before(value, some)
    assert 200 < found < 3800


def test_the_chat_architectures_come_without_the_whole_gguf_package():
    pytest.importorskip("gguf")
    code = (
        "import sys; from utils.gguf_archs import llama_cpp_architectures as names; found = names();"
        "assert 'gguf' not in sys.modules, 'the whole package was imported';"
        "from gguf.constants import MODEL_ARCH_NAMES;"
        "assert found == {name.lower() for name in MODEL_ARCH_NAMES.values()} and 'llama' in found"
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd = BACKEND,
        env = {**os.environ, "PYTHONPATH": str(BACKEND)},
        capture_output = True,
        text = True,
        encoding = "utf-8",
    )
    assert run.returncode == 0, run.stderr
