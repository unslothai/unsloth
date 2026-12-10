# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Server log lines for a load from a local run folder: no transformers major guessed in the parent,
and no Hub repo-id warning for a Windows (or POSIX) path."""

import threading
import time
import types
from types import SimpleNamespace

import pytest

from core.inference import orchestrator as orch_mod
from core.inference.orchestrator import InferenceOrchestrator
import routes.models as models_route

WINDOWS_RUN = (
    "C:\\work\\studio_home\\outputs\\unsloth_Qwen3-0.6B__project-t0179-qwen3-lora_1796584404"
)


def test_spawn_log_does_not_guess_a_transformers_major(monkeypatch):
    orchestrator = InferenceOrchestrator.__new__(InferenceOrchestrator)
    orchestrator._stop_ledger = None
    orchestrator._pending_teardowns = None
    orchestrator.__dict__.update(
        loading_models = set(), active_model_name = None, models = {}, _proc = None, _resp_queue = object()
    )
    cancel_event = threading.Event()
    spawned = {"value": False}
    lines = []
    monkeypatch.setattr(
        orch_mod,
        "logger",
        types.SimpleNamespace(
            info = lambda msg, *a, **_k: lines.append(msg % a if a else msg),
            warning = lambda *_a, **_k: None,
            debug = lambda *_a, **_k: None,
            error = lambda *_a, **_k: None,
            exception = lambda *_a, **_k: None,
        ),
    )
    monkeypatch.setattr(orch_mod, "prepare_gpu_selection", lambda *_a, **_k: ([], "auto"))
    monkeypatch.setattr(orch_mod, "get_device", lambda: SimpleNamespace(value = "cpu"))
    # The default tier is transformers 5.5.4 on Python 3.10+, yet not a "transformers 5" tier.
    monkeypatch.setattr("utils.transformers_version.needs_transformers_5", lambda _model: False)
    monkeypatch.setattr("utils.transformers_version.sidecar_swap_kind", lambda: None)
    monkeypatch.setattr(orchestrator, "_ensure_subprocess_alive", lambda: spawned["value"])
    monkeypatch.setattr(
        orchestrator,
        "_spawn_subprocess",
        lambda _config: spawned.__setitem__("value", True) or cancel_event.set(),
    )
    monkeypatch.setattr(orchestrator, "_read_resp", lambda timeout = 1: time.sleep(timeout) or None)
    monkeypatch.setattr(orchestrator, "_shutdown_subprocess", lambda timeout = 5: True)
    orchestrator.load_model(SimpleNamespace(identifier = WINDOWS_RUN), load_cancel_event = cancel_event)
    spawn_lines = [line for line in lines if line.startswith("Spawning fresh inference subprocess")]
    assert spawn_lines, lines
    for line in spawn_lines:
        assert "transformers 4.x" not in line and "transformers 5.x" not in line, line
        assert "attempt 1/3" in line


@pytest.mark.parametrize(
    "path",
    [WINDOWS_RUN, "C:/work/studio_home/outputs/run", "/home/me/studio/outputs/run"],
)
def test_local_run_folder_is_not_sized_as_a_hub_repo(monkeypatch, path):
    warnings = []
    monkeypatch.setattr(
        models_route.logger, "warning", lambda msg, *a, **_k: warnings.append(str(msg))
    )

    class _NoHub:
        def __init__(self, *_a, **_k):
            pass

        def repo_info(self, repo_id, **_k):
            raise AssertionError(f"Hub asked about a local path: {repo_id}")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _NoHub)
    assert models_route._get_model_size_bytes(path) is None
    assert warnings == []
