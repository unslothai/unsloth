# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Evals task list: lm_eval stays off Studio's import path, and its task index (minutes of
CPU for ~15k YAML files) is built once and never on the event loop."""

import asyncio
import importlib.util
import sys
import threading
import time

import pytest

from routes import benchmark as benchmark_routes


@pytest.fixture
def broken_lm_eval(tmp_path, monkeypatch):
    pkg = tmp_path / "lm_eval"
    (pkg / "tasks").mkdir(parents = True)
    (pkg / "__init__.py").write_text("")
    (pkg / "tasks" / "__init__.py").write_text("raise RuntimeError('broken lm_eval install')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    saved = {k: v for k, v in sys.modules.items() if k == "lm_eval" or k.startswith("lm_eval.")}
    for name in saved:
        del sys.modules[name]
    yield
    for name in [k for k in sys.modules if k == "lm_eval" or k.startswith("lm_eval.")]:
        del sys.modules[name]
    sys.modules.update(saved)


def test_a_broken_lm_eval_install_does_not_stop_studio_importing_the_routes(broken_lm_eval):
    spec = importlib.util.spec_from_file_location(
        "_routes_benchmark_broken_lm_eval", benchmark_routes.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert "mmlu" in [t.id for t in module._get_task_cache()]


@pytest.fixture
def cold_cache(monkeypatch):
    # The import-time warmup shares the lock and the cache; with lm_eval installed it is still building.
    benchmark_routes._warmup.join(timeout = 900)
    assert not benchmark_routes._warmup.is_alive()
    monkeypatch.setattr(benchmark_routes, "_task_cache", None)


def _slow_build(record):
    def build():
        record.append(threading.get_ident())
        time.sleep(0.3)
        return list(benchmark_routes._CURATED_TASKS)

    return build


def test_requests_racing_the_warmup_build_the_task_index_once(monkeypatch, cold_cache):
    calls = []
    monkeypatch.setattr(benchmark_routes, "_build_task_cache", _slow_build(calls))

    threads = [threading.Thread(target = benchmark_routes._get_task_cache) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(calls) == 1


def test_listing_tasks_builds_the_index_off_the_event_loop(monkeypatch, cold_cache):
    built_on = []
    monkeypatch.setattr(benchmark_routes, "_build_task_cache", _slow_build(built_on))

    async def list_tasks():
        loop_thread = threading.get_ident()
        response = await benchmark_routes.list_benchmark_tasks(current_subject = "owner")
        return loop_thread, response

    loop_thread, response = asyncio.run(list_tasks())

    assert built_on and built_on[0] != loop_thread
    assert "mmlu" in [t.id for t in response.tasks]
