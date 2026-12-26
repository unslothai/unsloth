# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Named runtime-specific flag/version caches (all probe responses are fake)."""
from types import SimpleNamespace
import pytest

from test_llama_runtime_profiles import registry_db, signed_owner
from test_gguf_runtime_planning import _register, _resolve


def test_selected_help_and_version_caches_isolate_two_identical_version_strings(tmp_path, registry_db, signed_owner, monkeypatch):
    from core.inference.llama_cpp import LlamaCppBackend as backend
    aid, _ = _register(tmp_path, "A")
    bid, _ = _register(tmp_path, "B")
    a, b = backend.resolve_selected_runtime(aid), backend.resolve_selected_runtime(bid)
    calls = []
    monkeypatch.setattr(backend, "_find_llama_server_binary", staticmethod(lambda: pytest.fail("Default discovery used")))
    def fake(runtime, args):
        calls.append((runtime.key.profile_id, tuple(args)))
        if args == ("--version",):
            stdout = "version: 12345\n"
        else:
            stdout = "--reasoning-budget N  set budget\n" if runtime.key.profile_id == aid else "--threads N  set threads\n"
        return SimpleNamespace(returncode = 0, stdout = stdout, stderr = "")
    monkeypatch.setattr(backend, "_run_selected_probe", staticmethod(fake))
    caps_b = backend.probe_server_capabilities(runtime = b)
    caps_a = backend.probe_server_capabilities(runtime = a)
    assert caps_a["supports_reasoning_budget"] and not caps_b["supports_reasoning_budget"]
    assert backend.probe_build_number(runtime = a) == 12345
    assert backend.probe_build_number(runtime = b) == 12345
    assert backend.probe_server_capabilities(runtime = a)["supports_reasoning_budget"]
    assert backend.probe_build_number(runtime = b) == 12345
    assert calls == [(bid, ("--help",)), (aid, ("--help",)), (aid, ("--version",)), (bid, ("--version",))]


def test_inflight_probe_revocation_does_not_publish_result(tmp_path, registry_db, signed_owner, monkeypatch):
    from core.inference.llama_cpp import LlamaCppBackend as backend
    from utils import llama_runtime_profiles as profiles
    pid, _ = _register(tmp_path)
    runtime = backend.resolve_selected_runtime(pid)
    def fake(snapshot, args):
        profiles.LocalRuntimeApprovals().unregister(pid, 1)
        return SimpleNamespace(returncode = 0, stdout = "--reasoning-budget N  set budget\n", stderr = "")
    monkeypatch.setattr(backend, "_run_selected_probe", staticmethod(fake))
    monkeypatch.setattr(backend, "_find_llama_server_binary", staticmethod(lambda: pytest.fail("Default fallback")))
    before = set(backend._capability_cache)
    with pytest.raises(RuntimeError, match = "unavailable|changed"):
        backend.probe_server_capabilities(runtime = runtime)
    assert set(backend._capability_cache) == before
