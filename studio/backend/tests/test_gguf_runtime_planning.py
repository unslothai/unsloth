# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Selected runtime planning with synthetic native headers, no probes or model loads."""

from pathlib import Path
import pytest

from test_llama_runtime_profiles import registry_db, signed_owner, _native_server
from utils import llama_runtime_profiles as profiles
from utils import llama_cpp_path_settings as stock


def _register(tmp_path, label = "Alternate"):
    root = tmp_path / label
    binary = _native_server(root / stock.llama_server_binary_name())
    approvals = profiles.LocalRuntimeApprovals()
    preview = approvals.preview("session", str(root), label, profiles.read_registry()["revision"])
    pid = approvals.confirm(
        "session", preview.reference, lambda _: profiles.ProbeEvidence("ready", 123)
    )
    return pid, binary


def _resolve(selected, *, finder = lambda: pytest.fail("global finder called for named runtime")):
    from utils.llama_runtime_resolution import resolve_runtime
    return resolve_runtime(
        selected,
        find_default = finder,
        launch_path = lambda path: path,
        binary_revision = lambda path: (str(path), Path(path).stat().st_mtime_ns) if path else (),
        library_dir = lambda path: Path(path).parent,
    )


def test_named_resolves_exact_approved_binary_without_global_discovery(
    tmp_path, registry_db, signed_owner
):
    pid, binary = _register(tmp_path)
    resolved = _resolve(pid)
    assert resolved.executable == str(binary.resolve())
    assert resolved.library_dir == str(binary.parent.resolve())
    assert resolved.key.profile_id == pid
    assert resolved.key.approval_generation == 1
    assert resolved.public_revision == _resolve(pid).public_revision
    assert str(binary) not in repr(resolved)
    assert str(binary) not in resolved.public_revision
    assert not resolved.allows_stock_recovery


def test_changed_named_bytes_and_revoked_profile_never_fall_back(
    tmp_path, registry_db, signed_owner
):
    pid, binary = _register(tmp_path)
    data = binary.read_bytes()
    binary.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(RuntimeError, match = "changed"):
        _resolve(pid)
    binary.write_bytes(data)
    profiles.LocalRuntimeApprovals().unregister(pid, 1)
    with pytest.raises(RuntimeError, match = "unavailable"):
        _resolve(pid)


def test_named_pin_and_generation_change_during_verification_fail_closed(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    pid, binary = _register(tmp_path)
    monkeypatch.setenv("LLAMA_SERVER_PATH", "operator-pin")
    with pytest.raises(RuntimeError, match = "pin"):
        _resolve(pid)
    monkeypatch.delenv("LLAMA_SERVER_PATH")
    inspect = profiles.inspect_local_bundle

    def revoke(path):
        result = inspect(path)
        profiles.LocalRuntimeApprovals().unregister(pid, 1)
        return result

    monkeypatch.setattr(profiles, "inspect_local_bundle", revoke)
    with pytest.raises(RuntimeError, match = "unavailable|changed"):
        _resolve(pid)


def test_default_uses_stock_discovery_and_explicit_missing_state(tmp_path, monkeypatch):
    binary = _native_server(tmp_path / stock.llama_server_binary_name())
    resolved = _resolve("default", finder = lambda: str(binary))
    assert resolved.executable == str(binary)
    assert resolved.allows_stock_recovery and resolved.key.profile_id == "default"
    missing = _resolve(None, finder = lambda: None)
    assert missing.executable is None and missing.library_dir is None
    assert missing.allows_stock_recovery
    assert resolved.public_revision != missing.public_revision


def test_backend_factory_keeps_named_discovery_separate_and_private_intent(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import LlamaCppBackend, GgufLoadIntent
    from models.inference import LoadRequest
    from routes.inference import _gguf_request_intent
    from dataclasses import replace

    pid, binary = _register(tmp_path)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda: pytest.fail("stock finder used")),
    )
    resolved = LlamaCppBackend.resolve_selected_runtime(pid)
    assert resolved.executable == str(binary.resolve())
    request = LoadRequest(model_path = "org/model", llama_runtime_id = pid)
    request._resolved_llama_runtime = resolved
    intent = _gguf_request_intent(
        GgufLoadIntent(model_identifier = "org/model"),
        request,
        chat_template_override = None,
        extra_args = None,
        gpu_ids = None,
        n_parallel = 1,
    )
    assert intent.runtime is resolved
    assert replace(intent, n_ctx = 8192).runtime is resolved
    assert str(binary) not in repr(intent)
    assert (
        "runtime" not in request.model_dump()
        and "_resolved_llama_runtime" not in request.model_dump()
    )
    assert request.model_dump()["llama_runtime_id"] == pid


def test_replay_only_public_runtime_id_and_saved_settings_win():
    from models.inference import LoadRequest
    from routes.inference import _REPLAY_LOAD_FIELDS, _replay_load_kwargs

    assert "llama_runtime_id" in _REPLAY_LOAD_FIELDS
    assert (
        "runtime" not in _REPLAY_LOAD_FIELDS
        and "_resolved_llama_runtime" not in _REPLAY_LOAD_FIELDS
    )
    kwargs = _replay_load_kwargs(
        {"kwargs": {"llama_runtime_id": "default", "max_seq_length": 4096}},
        {"llama_runtime_id": "default"},
    )
    assert set(kwargs) <= {"llama_runtime_id", "max_seq_length"}


def test_selected_gpu_placement_uses_named_binary_not_stock(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    import asyncio
    from types import SimpleNamespace
    from core.inference.llama_cpp import LlamaCppBackend
    from routes import inference as routes
    from utils import hardware
    from utils.hardware import hardware as hw

    pid, binary = _register(tmp_path)
    runtime = LlamaCppBackend.resolve_selected_runtime(pid)
    seen = []
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda: pytest.fail("global discovery used")),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_is_vulkan_backend",
        staticmethod(lambda path: seen.append(("backend", path)) or True),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "selected_vulkan_device_ordinals",
        staticmethod(lambda snapshot: seen.append(("devices", snapshot.executable)) or {0}),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_get_gpu_memory",
        staticmethod(lambda *args, **kw: pytest.fail("unqualified capacity probe")),
    )
    monkeypatch.setattr(
        routes, "get_llama_cpp_backend", lambda: LlamaCppBackend.__new__(LlamaCppBackend)
    )
    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType.CPU)
    monkeypatch.setattr(hw, "resolve_requested_gpu_ids", lambda ids, **kwargs: ids)
    monkeypatch.setattr(
        hw, "current_gpu_index_kind", lambda is_vulkan: "vulkan" if is_vulkan else "physical"
    )
    assert asyncio.run(
        routes._resolve_gguf_gpu_ids_for_request(
            SimpleNamespace(), [0], diffusion_kind = False, runtime = runtime
        )
    ) == ([0], True)
    assert asyncio.run(routes._override_gpu_ids_still_resolve([0], "vulkan", runtime = runtime))
    assert seen == [
        ("backend", str(binary)),
        ("devices", str(binary)),
        ("backend", str(binary)),
        ("devices", str(binary)),
    ]


def test_internal_load_refuses_named_runtime_before_any_model_work(monkeypatch):
    import asyncio
    from fastapi import HTTPException
    from models.inference import LoadRequest
    from routes import inference
    from core.inference import npu_backend

    monkeypatch.setattr(
        npu_backend, "is_npu_model_path", lambda path: pytest.fail("entered model selection")
    )
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            inference._load_model_impl(
                LoadRequest(
                    model_path = "org/model", llama_runtime_id = "00000000-0000-4000-8000-000000000001"
                ),
                None,
                "owner",
            )
        )
    assert exc.value.status_code == 409


def test_request_plan_reuses_snapshot_and_checks_revision_before_model_work(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    import asyncio
    from fastapi import HTTPException
    from models.inference import LoadRequest, ValidateModelRequest
    from routes import inference
    from core.inference.llama_cpp import LlamaCppBackend

    pid, _ = _register(tmp_path)
    runtime = _resolve(pid)
    calls = []
    monkeypatch.setattr(
        LlamaCppBackend,
        "resolve_selected_runtime",
        classmethod(lambda cls, selected: calls.append(selected) or runtime),
    )
    request = LoadRequest(
        model_path = "org/model",
        llama_runtime_id = pid,
        expected_llama_runtime_revision = runtime.public_revision,
    )
    assert asyncio.run(inference._capture_request_runtime(request)) is runtime
    copied = request.model_copy(update = {"gpu_ids": [0]})
    assert asyncio.run(inference._capture_request_runtime(copied)) is runtime
    assert calls == [pid]
    # Validation is a separate HTTP request, not a shared cached object.
    validate = ValidateModelRequest(
        model_path = "org/model", llama_runtime_id = pid, expected_llama_runtime_revision = "0" * 64
    )
    with pytest.raises(HTTPException) as exc:
        asyncio.run(inference._capture_request_runtime(validate))
    assert exc.value.status_code == 409
    assert validate._resolved_llama_runtime is None
    assert calls == [pid, pid]
    profiles.LocalRuntimeApprovals().unregister(pid, 1)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(inference._capture_request_runtime(copied))
    assert exc.value.status_code == 409
    # Omitted legacy request does not invoke discovery or new authority checks.
    assert (
        asyncio.run(inference._capture_request_runtime(LoadRequest(model_path = "org/model"))) is None
    )


def test_runtime_match_is_full_key_and_legacy_never_matches_named(
    tmp_path, registry_db, signed_owner
):
    from dataclasses import replace
    from utils.llama_runtime_resolution import runtime_matches

    first, _ = _register(tmp_path, "A")
    second, _ = _register(tmp_path, "B")
    a, b = _resolve(first), _resolve(second)
    assert runtime_matches(a, _resolve(first))
    assert not runtime_matches(a, b)
    assert not runtime_matches(a, replace(a, key = replace(a.key, approval_generation = 2)))
    assert not runtime_matches(a, replace(a, key = replace(a.key, binary_revision = ("changed",))))
    assert not runtime_matches(a, None)
    assert not runtime_matches(None, a)
    assert runtime_matches(None, None)
    profiles.LocalRuntimeApprovals().unregister(first, profiles.read_registry()["revision"])
    assert not runtime_matches(a, a)


def test_resident_adoption_and_cross_account_components_refuse_different_runtime_first(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend

    first, _ = _register(tmp_path, "A")
    second, _ = _register(tmp_path, "B")
    a, b = _resolve(first), _resolve(second)
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._last_load_intent = GgufLoadIntent(model_identifier = "org/model", runtime = a)
    monkeypatch.setattr(
        backend,
        "matches_load_source",
        lambda intent: pytest.fail("different runtime reached model matching"),
    )
    candidate = GgufLoadIntent(model_identifier = "org/model", runtime = b)
    assert not backend.adopt_load_intent_if_matched(candidate)
    assert not backend.components_match_intent(candidate)
    candidate = GgufLoadIntent(model_identifier = "org/model")
    assert not backend.adopt_load_intent_if_matched(candidate)
    assert not backend.components_match_intent(candidate)


def test_named_resident_binary_drift_check_never_uses_stock_finder(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend

    pid, binary = _register(tmp_path)
    runtime = LlamaCppBackend.resolve_selected_runtime(pid)
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._last_load_intent = GgufLoadIntent(model_identifier = "org/model", runtime = runtime)
    backend._launch_binary_revision = runtime.key.binary_revision
    backend._spec_fallback_reason = "binary_no_mtp"
    backend._spec_drafter_kind = "mtp"
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda: pytest.fail("stock finder used by named resident")),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, *a, **kw: pytest.fail("stale or unchanged resident probed")),
    )
    assert not backend._binary_changed_since_launch()
    assert not backend.spec_binary_fallback_can_retry()
    backend._launch_binary_revision = ()
    assert backend._binary_changed_since_launch()
    backend._launch_binary_revision = runtime.key.binary_revision
    data = binary.read_bytes()
    binary.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    assert backend._binary_changed_since_launch()
    assert not backend.spec_binary_fallback_can_retry()


def test_selected_kv_pricing_uses_selected_capabilities_and_conservative_rows(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import LlamaCppBackend
    from routes import inference as ri
    from test_memory_estimate import _write_gguf, _GQA_FIELDS

    pid, _ = _register(tmp_path)
    selected = _resolve(pid)
    gguf = _write_gguf(tmp_path, "qwen3", _GQA_FIELDS)
    seen = []
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda: pytest.fail("stock finder used in selected pricing")),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "reserves_micro_batch_outputs",
        classmethod(
            lambda cls, *a, **kw: pytest.fail("trusted upstream version for a foreign build")
        ),
    )

    def caps(cls, *args, **kwargs):
        assert kwargs.get("runtime") is selected
        seen.append(selected)
        return {"found": True, "supports_kv_unified": False, "supports_flash_attn": False}

    monkeypatch.setattr(LlamaCppBackend, "probe_server_capabilities", classmethod(caps))
    result = ri._gguf_runtime_bytes(gguf, 4096, n_parallel = 2, selected_runtime = selected)
    assert result.kv_estimable and result.n_parallel == 1
    assert len(seen) == 3
    gb = ri._estimate_gguf_kv_gb(gguf, 4096, n_parallel = 2, selected_runtime = selected)
    assert gb > 0 and len(seen) == 6


def test_selected_file_pricing_cache_separates_runtime_identity_and_subtraction(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from types import SimpleNamespace
    from routes import inference as ri

    first, _ = _register(tmp_path, "A")
    second, _ = _register(tmp_path, "B")
    a, b = _resolve(first), _resolve(second)
    weight = tmp_path / "model.gguf"
    weight.write_bytes(b"synthetic")
    cfg = SimpleNamespace(identifier = "local/model", gguf_file = str(weight))
    seen = []

    def required(config, **kw):
        chosen = kw["selected_runtime"]
        seen.append(("required", chosen))
        return 5 if chosen is a else 9

    def kv(*args, **kw):
        chosen = kw["selected_runtime"]
        seen.append(("kv", chosen))
        return 1 if chosen is a else 2

    monkeypatch.setattr(ri, "_estimate_gguf_required_gb", required)
    monkeypatch.setattr(ri, "_estimate_gguf_kv_gb", kv)
    monkeypatch.setattr(ri, "_estimate_files_cache", {})
    assert ri._gguf_resident_file_gb(cfg, selected_runtime = a) == 4
    assert ri._gguf_resident_file_gb(cfg, selected_runtime = b) == 7
    assert ri._gguf_resident_file_gb(cfg, selected_runtime = a) == 4
    assert seen == [
        ("required", a),
        ("kv", a),
        ("required", b),
        ("kv", b),
        ("required", a),
        ("kv", a),
    ]


def test_selected_draft_depth_uses_exact_cache_key_without_discovery(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import LlamaCppBackend
    from routes import inference as ri

    first, _ = _register(tmp_path, "A")
    second, _ = _register(tmp_path, "B")
    a, b = (
        LlamaCppBackend.resolve_selected_runtime(first),
        LlamaCppBackend.resolve_selected_runtime(second),
    )
    monkeypatch.delenv("LLAMA_ARG_SPEC_DRAFT_N_MAX", raising = False)
    monkeypatch.delenv("LLAMA_ARG_DRAFT_MAX", raising = False)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda: pytest.fail("stock discovery")),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, *a, **kw: pytest.fail("unexpected native probe")),
    )
    key = LlamaCppBackend._selected_probe_cache_key(a.executable, a)
    monkeypatch.setattr(
        LlamaCppBackend, "_capability_cache", {key: {"spec_draft_n_max_default": 7}}
    )
    assert ri._build_default_spec_draft_n_max(selected_runtime = a) == 7
    assert (
        ri._build_default_spec_draft_n_max(selected_runtime = b)
        == LlamaCppBackend._UNKNOWN_SPEC_DRAFT_N_MAX
    )

    # Library-only mutation must invalidate the cached depth even if the executable is untouched.
    Path(a.library_dir, "unexpected.dll").write_bytes(b"changed")
    assert (
        ri._build_default_spec_draft_n_max(selected_runtime = a)
        == LlamaCppBackend._UNKNOWN_SPEC_DRAFT_N_MAX
    )


def test_named_required_price_uses_selected_capabilities_and_refuses_unavailable(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from types import SimpleNamespace
    from core.inference.llama_cpp import LlamaCppBackend
    from routes import inference as ri
    from test_memory_estimate import _write_gguf, _GQA_FIELDS

    pid, _ = _register(tmp_path)
    selected = _resolve(pid)
    gguf = _write_gguf(tmp_path, "qwen3", _GQA_FIELDS)
    caps = {
        "found": True,
        "help_probe_ok": True,
        "supports_kv_unified": True,
        "supports_flash_attn": False,
        "supports_dspark": True,
    }
    seen = []

    def probe(cls, *args, **kw):
        assert kw.get("runtime") is selected
        seen.append(selected)
        return caps

    monkeypatch.setattr(LlamaCppBackend, "probe_server_capabilities", classmethod(probe))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda: pytest.fail("stock finder used by selected estimate")),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_dspark_auto_build_allowed",
        classmethod(lambda cls, *a, **kw: pytest.fail("trusted stock build numbering")),
    )
    cfg = SimpleNamespace(identifier = "local/model", gguf_file = gguf, is_gguf = True)
    required = ri._estimate_gguf_required_gb(cfg, max_seq_length = 4096, selected_runtime = selected)
    assert required is not None and required > 0
    assert seen
    caps["help_probe_ok"] = False
    assert (
        ri._estimate_gguf_required_gb(cfg, max_seq_length = 4096, selected_runtime = selected) is None
    )
    with pytest.raises(RuntimeError, match = "memory estimate unavailable"):
        ri._gguf_runtime_bytes(gguf, 4096, selected_runtime = selected)


def test_selected_device_list_memo_is_full_identity_and_visibility(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from types import SimpleNamespace
    from core.inference import llama_cpp as lc

    cls = lc.LlamaCppBackend
    first, _ = _register(tmp_path, "A")
    second, _ = _register(tmp_path, "B")
    a, b = cls.resolve_selected_runtime(first), cls.resolve_selected_runtime(second)
    seen = []
    monkeypatch.setattr(
        cls, "_find_llama_server_binary", staticmethod(lambda: pytest.fail("stock finder"))
    )

    def fake(
        runtime,
        args,
        *,
        visibility_env = None,
    ):
        assert args == ("--list-devices",)
        seen.append((runtime.key.profile_id, dict(visibility_env or {})))
        return SimpleNamespace(
            returncode = 0,
            stdout = "Available devices:\n  Vulkan0: synthetic GPU\n"
            if runtime is a
            else "Available devices:\n  Vulkan1: synthetic GPU\n",
            stderr = "",
        )

    monkeypatch.setattr(cls, "_run_selected_probe", staticmethod(fake))
    with lc._load_probe_memo_scope():
        lc._arm_load_probe_memo()
        assert cls._enumerated_gpu_devices(runtime = a, env = {"GGML_VK_VISIBLE_DEVICES": "0"}) == [
            "Vulkan0"
        ]
        assert cls._enumerated_gpu_devices(runtime = b, env = {"GGML_VK_VISIBLE_DEVICES": "0"}) == [
            "Vulkan1"
        ]
        assert cls._enumerated_gpu_devices(runtime = a, env = {"GGML_VK_VISIBLE_DEVICES": "0"}) == [
            "Vulkan0"
        ]
        assert cls._enumerated_gpu_devices(runtime = a, env = {"GGML_VK_VISIBLE_DEVICES": "1"}) == [
            "Vulkan0"
        ]
        assert seen == [
            (first, {"GGML_VK_VISIBLE_DEVICES": "0"}),
            (second, {"GGML_VK_VISIBLE_DEVICES": "0"}),
            (first, {"GGML_VK_VISIBLE_DEVICES": "1"}),
        ]
        profiles.LocalRuntimeApprovals().unregister(first, profiles.read_registry()["revision"])
        with pytest.raises(RuntimeError, match = "unavailable|changed"):
            cls._enumerated_gpu_devices(runtime = a, env = {"GGML_VK_VISIBLE_DEVICES": "0"})


def test_selected_device_probe_overlays_only_visibility_not_caller_secrets(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from types import SimpleNamespace
    from core.inference.llama_cpp import LlamaCppBackend as cls
    from utils import llama_runtime_probe

    pid, _ = _register(tmp_path)
    a = cls.resolve_selected_runtime(pid)
    seen = []
    monkeypatch.setattr(
        cls,
        "_llama_server_env_for_binary",
        staticmethod(
            lambda binary, **kw: {
                "PATH": "approved-base",
                "CUDA_VISIBLE_DEVICES": "0",
                "GGML_VK_VISIBLE_DEVICES": "0",
            }
        ),
    )

    def fake(runtime, args, env):
        seen.append(dict(env))
        return SimpleNamespace(
            returncode = 0, stdout = "Available devices:\n  Vulkan0: mock\n", stderr = ""
        )

    monkeypatch.setattr(llama_runtime_probe, "run_selected_probe", fake)
    cls._run_selected_probe(
        a,
        ("--list-devices",),
        visibility_env = {"GGML_VK_VISIBLE_DEVICES": "1", "PATH": "foreign", "HF_TOKEN": "secret"},
    )
    assert seen == [{"PATH": "approved-base", "GGML_VK_VISIBLE_DEVICES": "1"}]


def test_selected_pin_presence_does_not_load_foreign_libraries_for_capacity(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    import asyncio
    from types import SimpleNamespace
    from fastapi import HTTPException
    from core.inference.llama_cpp import LlamaCppBackend as cls
    from routes import inference as ri
    from utils import hardware
    from utils.hardware import hardware as hw

    pid, _ = _register(tmp_path)
    a = cls.resolve_selected_runtime(pid)
    monkeypatch.setattr(
        cls, "_find_llama_server_binary", staticmethod(lambda: pytest.fail("stock discovery"))
    )
    monkeypatch.setattr(cls, "_is_vulkan_backend", staticmethod(lambda path: True))
    monkeypatch.setattr(
        cls,
        "_get_gpu_memory",
        staticmethod(lambda *args, **kw: pytest.fail("unqualified library memory probe")),
    )
    monkeypatch.setattr(
        cls,
        "_run_selected_probe",
        staticmethod(
            lambda runtime, args, **kw: SimpleNamespace(
                returncode = 0,
                stdout = "Available devices:\n  Vulkan1: synthetic GPU\n  Vulkan2: llvmpipe\n",
                stderr = "",
            )
        ),
    )
    monkeypatch.setattr(ri, "get_llama_cpp_backend", lambda: cls.__new__(cls))
    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType.CPU)
    monkeypatch.setattr(hw, "resolve_requested_gpu_ids", lambda ids, **kwargs: ids)
    monkeypatch.setattr(
        hw, "current_gpu_index_kind", lambda is_vulkan: "vulkan" if is_vulkan else "physical"
    )
    assert asyncio.run(
        ri._resolve_gguf_gpu_ids_for_request(
            SimpleNamespace(), [1], diffusion_kind = False, runtime = a
        )
    ) == ([1], True)
    assert asyncio.run(ri._override_gpu_ids_still_resolve([1], "vulkan", runtime = a))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            ri._resolve_gguf_gpu_ids_for_request(
                SimpleNamespace(), [2], diffusion_kind = False, runtime = a
            )
        )
    assert exc.value.status_code == 400
    assert not asyncio.run(ri._override_gpu_ids_still_resolve([2], "vulkan", runtime = a))


def test_saved_named_runtime_is_resolved_before_gpu_pin_and_never_drops_pin(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    import asyncio
    from fastapi import HTTPException
    from models.inference import LoadRequest
    from core.inference import local_model_resolver as resolver
    from core.inference.llama_cpp import LlamaCppBackend
    from routes import inference as ri
    from utils import openai_auto_switch_settings as settings

    pid, _ = _register(tmp_path)
    runtime = LlamaCppBackend.resolve_selected_runtime(pid)
    row = {
        "llama_runtime_id": pid,
        "gpu_ids": [0],
        "gpu_index_kind": "vulkan",
        "kv_cache_dtype": "q8_0",
    }
    monkeypatch.setattr(resolver, "resolve_trusted_cached_local_gguf", lambda ref: None)
    monkeypatch.setattr(resolver, "resolve_local_gguf", lambda ref: None)
    monkeypatch.setattr(resolver, "local_target_is_gguf", lambda *a: True)
    monkeypatch.setattr(settings, "resolve_override_for_load", lambda *a: ("org/model", row))
    # Exercise the private planning integration without enabling production named execution.
    monkeypatch.setattr(ri, "_deny_unintegrated_runtime", lambda value: None)
    seen = []
    monkeypatch.setattr(
        LlamaCppBackend,
        "resolve_selected_runtime",
        classmethod(lambda cls, selected: seen.append(("runtime", selected)) or runtime),
    )
    present = True

    async def pin(
        ids,
        kind,
        *,
        runtime = None,
    ):
        seen.append(("pin", runtime, ids, kind))
        return present

    monkeypatch.setattr(ri, "_override_gpu_ids_still_resolve", pin)
    request = LoadRequest(model_path = "org/model", use_saved_settings = True)
    filled = asyncio.run(ri._with_saved_settings(request))
    assert filled.llama_runtime_id == pid and filled._resolved_llama_runtime is runtime
    assert filled.gpu_ids == [0] and filled.cache_type_kv == "q8_0"
    assert filled.expected_gpu_index_kind == "vulkan"
    assert seen == [("runtime", pid), ("pin", runtime, [0], "vulkan")]
    present = False
    with pytest.raises(HTTPException) as exc:
        asyncio.run(ri._with_saved_settings(request))
    assert exc.value.status_code == 409
    # An explicit Default wins, even if the saved named build is unavailable.
    seen.clear()
    explicit = LoadRequest(
        model_path = "org/model", use_saved_settings = True, llama_runtime_id = "default"
    )
    result = asyncio.run(ri._with_saved_settings(explicit))
    assert result.llama_runtime_id == "default" and result.gpu_ids is None
    assert seen == [("pin", None, [0], "vulkan")]


def test_saved_named_choice_for_non_gguf_never_silently_falls_back(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    import asyncio
    from fastapi import HTTPException
    from models.inference import LoadRequest
    from core.inference import local_model_resolver as resolver
    from routes import inference as ri
    from utils import openai_auto_switch_settings as settings

    pid, _ = _register(tmp_path)
    monkeypatch.setattr(resolver, "resolve_trusted_cached_local_gguf", lambda ref: None)
    monkeypatch.setattr(resolver, "resolve_local_gguf", lambda ref: None)
    monkeypatch.setattr(resolver, "local_target_is_gguf", lambda *a: False)
    monkeypatch.setattr(
        settings, "resolve_override_for_load", lambda *a: ("org/model", {"llama_runtime_id": pid})
    )
    request = LoadRequest(model_path = "org/model", use_saved_settings = True)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(ri._with_saved_settings(request))
    assert exc.value.status_code in (400, 409)


def test_approved_candidate_native_probe_adapter_is_exact_bounded_and_non_model(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from types import SimpleNamespace
    from routes import llama_runtime_profiles as route
    from core.inference.llama_cpp import LlamaCppBackend
    from utils import llama_runtime_probe

    binary = _native_server(tmp_path / "candidate" / stock.llama_server_binary_name())
    candidate = profiles.inspect_local_bundle(str(binary.parent))
    seen = []
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda: pytest.fail("stock discovery")),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_llama_server_env_for_binary",
        staticmethod(lambda executable, **kw: {"PATH": "approved-base"}),
    )

    def fake(runtime, args, env):
        from utils import llama_cpp_update

        assert not llama_cpp_update._operation_lock.locked()
        assert runtime.executable == str(binary.resolve())
        assert runtime.library_dir == str(binary.parent.resolve())
        assert not runtime.allows_stock_recovery
        assert env == {"PATH": "approved-base"}
        seen.append(args)
        output = {
            ("--version",): "version: 1 (source)\n",
            ("--help",): "  -m, --model MODEL\n  --host HOST\n  --port PORT\n",
            ("--list-devices",): "Available devices:\n  Vulkan0: synthetic GPU\n",
        }[args]
        return SimpleNamespace(returncode = 0, stdout = output, stderr = "")

    monkeypatch.setattr(llama_runtime_probe, "run_selected_probe", fake)
    result = route._probe_local_candidate(candidate)
    assert result.record() == {"state": "ready", "build": None, "device_count": 1}
    assert seen == [("--version",), ("--help",), ("--list-devices",)]
    # The same candidate is invalid after any dependency changes, even before approval is published.
    binary.write_bytes(binary.read_bytes() + b"changed")
    seen.clear()
    with pytest.raises(RuntimeError, match = "changed|unavailable"):
        route._probe_local_candidate(candidate)
    assert seen == []


def test_candidate_probe_stops_on_midprobe_change_or_incomplete_help(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from types import SimpleNamespace
    from routes import llama_runtime_profiles as route
    from core.inference.llama_cpp import LlamaCppBackend
    from utils import llama_runtime_probe

    binary = _native_server(tmp_path / "candidate" / stock.llama_server_binary_name())
    candidate = profiles.inspect_local_bundle(str(binary.parent))
    monkeypatch.setattr(
        LlamaCppBackend, "_llama_server_env_for_binary", staticmethod(lambda executable, **kw: {})
    )
    seen = []
    changed = False

    def fake(runtime, args, env):
        seen.append(args)
        if changed:
            binary.write_bytes(binary.read_bytes() + b"changed")
        output = "version: 12345\n" if args == ("--version",) else "unrelated help"
        return SimpleNamespace(returncode = 0, stdout = output, stderr = "")

    monkeypatch.setattr(llama_runtime_probe, "run_selected_probe", fake)
    with pytest.raises(RuntimeError, match = "help|validation"):
        route._probe_local_candidate(candidate)
    assert seen == [("--version",), ("--help",)]
    changed = True
    seen.clear()
    with pytest.raises(RuntimeError, match = "changed|unavailable"):
        route._probe_local_candidate(candidate)
    assert seen == [("--version",)]


def test_candidate_probe_rechecks_credential_before_each_native_command(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from routes import llama_runtime_profiles as route
    from core.inference.llama_cpp import LlamaCppBackend
    from utils import llama_runtime_probe

    binary = _native_server(tmp_path / "candidate" / stock.llama_server_binary_name())
    candidate = profiles.inspect_local_bundle(str(binary.parent))
    monkeypatch.setattr(
        LlamaCppBackend, "_llama_server_env_for_binary", staticmethod(lambda executable, **kw: {})
    )
    calls = []

    def fake(runtime, args, env):
        calls.append(args)
        return SimpleNamespace(returncode = 0, stdout = "version: 12345\n", stderr = "")

    monkeypatch.setattr(llama_runtime_probe, "run_selected_probe", fake)

    @contextmanager
    def guard():
        if calls:
            raise PermissionError("credential revoked")
        yield

    with pytest.raises(PermissionError, match = "revoked"):
        route._probe_local_candidate(candidate, credential_guard = guard)
    assert calls == [("--version",)]


def test_catalog_admission_uses_stock_maintenance_exclusion_without_mutating_stock(monkeypatch):
    from threading import Lock
    from routes import llama_runtime_profiles as route
    from utils import llama_cpp_update as stock_update

    lock = Lock()
    monkeypatch.setattr(stock_update, "_operation_lock", lock)
    monkeypatch.setattr(stock_update, "_job_lock", Lock())
    job = {"state": "idle", "marker": "unchanged"}
    monkeypatch.setattr(stock_update, "_job", job)
    monkeypatch.setattr(
        stock_update, "_run_llama_phase", lambda *a, **kw: pytest.fail("stock update invoked")
    )
    with route._managed_admission_guard():
        assert lock.locked()
        assert job == {"state": "idle", "marker": "unchanged"}
    assert not lock.locked()
    with lock:
        with pytest.raises(RuntimeError, match = "stock|maintenance"):
            with route._managed_admission_guard():
                pytest.fail("admitted during stock update")
    job["state"] = stock_update._JOB_RUNNING
    with pytest.raises(RuntimeError, match = "stock|maintenance"):
        with route._managed_admission_guard():
            pytest.fail("admitted with active stock job")
    assert not lock.locked() and job["marker"] == "unchanged"


def test_selected_runtime_info_is_nonexecuting_and_flags_are_selected_only(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    import asyncio
    from fastapi import HTTPException
    from core.inference.llama_cpp import LlamaCppBackend as cls
    from routes import inference as ri, llama_runtime_profiles as rr

    pid, binary = _register(tmp_path)
    expected = cls.resolve_selected_runtime(pid)
    monkeypatch.setattr(rr, "RUNTIME_PROFILES_ENABLED", True)
    monkeypatch.setattr(
        ri,
        "get_llama_cpp_backend",
        lambda: pytest.fail("named detail initialized resident backend"),
    )
    monkeypatch.setattr(
        cls, "_find_llama_server_binary", staticmethod(lambda: pytest.fail("stock finder"))
    )
    seen = []

    def caps(cls, *args, **kw):
        selected = kw.get("runtime")
        assert selected is not None and selected.key == expected.key
        seen.append(selected.public_revision)
        return {
            "found": True,
            "help_probe_ok": True,
            "flags": {"--top-k": str(binary), "bad flag": "secret"},
            "switch_flags": ["--top-k", "bad flag"],
            "supports_kv_unified": False,
        }

    monkeypatch.setattr(cls, "probe_server_capabilities", classmethod(caps))
    monkeypatch.setattr(ri, "_resolve_parallel_slots", lambda *a, **kw: 4)
    info = asyncio.run(ri.get_llama_runtime_info(llama_runtime_id = pid, current_subject = "test"))
    assert (
        info["llama_runtime_id"] == pid
        and info["llama_runtime_revision"] == expected.public_revision
    )
    assert str(binary) not in str(info) and seen == []
    managed = asyncio.run(
        ri.get_llama_flags(managed_only = True, llama_runtime_id = pid, current_subject = "test")
    )
    assert not managed.probe_ok and seen == []
    result = asyncio.run(ri.get_llama_flags(llama_runtime_id = pid, current_subject = "test"))
    assert (
        result.llama_runtime_revision == expected.public_revision and result.llama_runtime_id == pid
    )
    assert result.default_parallel_slots == 1 and result.parallel_slots_clamped and result.probe_ok
    assert set(result.flags) == {"--top-k"} and str(binary) not in result.model_dump_json()
    assert seen == [expected.public_revision]
    with pytest.raises(HTTPException) as exc:
        asyncio.run(ri.get_llama_runtime_info(llama_runtime_id = str(binary), current_subject = "test"))
    assert exc.value.status_code == 422


def test_named_resident_public_identity_and_status_do_not_probe_default(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from types import SimpleNamespace
    from core.inference.llama_cpp import LlamaCppBackend, GgufLoadIntent
    from routes import inference as ri

    pid, binary = _register(tmp_path)
    runtime = LlamaCppBackend.resolve_selected_runtime(pid)
    backend = SimpleNamespace(
        last_load_intent = GgufLoadIntent(model_identifier = "org/model", runtime = runtime),
        is_loaded = True,
        _runtime_launch_capabilities = {"supports_mtp": True},
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda: pytest.fail("stock finder")),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, *a, **kw: pytest.fail("status executed native probe")),
    )
    fields = ri._resident_runtime_identity_fields(backend)
    assert fields == {
        "llama_runtime_id": pid,
        "llama_runtime_revision": runtime.public_revision,
        "llama_runtime_stale": False,
    }
    assert str(binary) not in str(fields)
    assert ri._probe_llama_cpp_status(backend) == (True, {})
    profiles.LocalRuntimeApprovals().unregister(pid, profiles.read_registry()["revision"])
    assert ri._resident_runtime_identity_fields(backend) == {**fields, "llama_runtime_stale": True}
    assert ri._probe_llama_cpp_status(backend) == (True, {})


def test_validate_resident_hint_rejects_same_weights_different_runtime(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from types import SimpleNamespace
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend
    from routes import inference as ri
    from models.inference import ValidateModelRequest

    a, _ = _register(tmp_path, "A")
    b, _ = _register(tmp_path, "B")
    ra, rb = (
        LlamaCppBackend.resolve_selected_runtime(a),
        LlamaCppBackend.resolve_selected_runtime(b),
    )
    backend = SimpleNamespace(
        last_load_intent = GgufLoadIntent(model_identifier = "org/model", runtime = ra), is_loaded = True
    )
    monkeypatch.setattr(ri, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(ri, "_resolves_to_resident", lambda *a, **kw: True)
    opts = dict(
        model_identifier = "org/model",
        config = SimpleNamespace(gguf_file = "model.gguf"),
        is_gguf = True,
        native_grant_backed = False,
    )
    request = ValidateModelRequest(model_path = "org/model", llama_runtime_id = b)
    request._resolved_llama_runtime = rb
    assert not ri._validated_target_is_resident(request, **opts)
    request = ValidateModelRequest(model_path = "org/model", llama_runtime_id = a)
    request._resolved_llama_runtime = ra
    assert ri._validated_target_is_resident(request, **opts)


def test_selected_probe_rejects_unreviewed_backend_plugin_override(tmp_path):
    from utils.llama_runtime_probe import selected_probe_environment

    selected = tmp_path / "selected"
    selected.mkdir()
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "ggml-vulkan.dll").write_bytes(b"synthetic")
    with pytest.raises(RuntimeError, match = "plugin|backend"):
        selected_probe_environment(
            {"GGML_BACKEND_PATH": str(foreign / "ggml-vulkan.dll")},
            selected,
            (selected, foreign),
            (),
            tmp_path / "scratch",
        )
    plugin = selected / "ggml-vulkan.dll"
    plugin.write_bytes(b"synthetic")
    env = selected_probe_environment(
        {"GGML_BACKEND_PATH": str(plugin)}, selected, (selected, foreign), (), tmp_path / "scratch"
    )
    assert env["GGML_BACKEND_PATH"] == str(plugin.resolve())


def test_selected_launch_preparation_preserves_model_argv_and_approved_environment(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    import os
    from core.inference.llama_cpp import LlamaCppBackend
    from utils import llama_runtime_probe

    pid, binary = _register(tmp_path)
    runtime = LlamaCppBackend.resolve_selected_runtime(pid)
    selected = binary.parent
    other = tmp_path / "foreign"
    other.mkdir()
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    model = tmp_path / "weights.gguf"
    projector = tmp_path / "mmproj.gguf"
    base = {
        "PATH": os.pathsep.join(map(str, (other, sdk))),
        "HF_TOKEN": "secret",
        "HOME": str(tmp_path),
        "LLAMA_ARG_CTX_SIZE": "4096",
        "GGML_VK_VISIBLE_DEVICES": "1",
        "LD_PRELOAD": "foreign",
    }
    monkeypatch.setattr(
        llama_runtime_probe, "_native_search_roots", lambda env, dir: ((selected, sdk), (other,))
    )
    args = [str(binary.resolve()), "-m", str(model), "--mmproj", str(projector), "--port", "9001"]
    cmd, env = LlamaCppBackend._prepare_selected_spawn(runtime, args, base)
    assert list(cmd) == args and cmd is not args
    assert env["PATH"].split(os.pathsep) == [str(selected.resolve()), str(sdk.resolve())]
    assert env["LLAMA_ARG_CTX_SIZE"] == "4096" and env["GGML_VK_VISIBLE_DEVICES"] == "1"
    assert env["HOME"] == str(tmp_path) and "HF_TOKEN" not in env and "LD_PRELOAD" not in env
    assert base["HF_TOKEN"] == "secret" and str(other) in base["PATH"]
    with pytest.raises(RuntimeError, match = "executable|runtime"):
        LlamaCppBackend._prepare_selected_spawn(
            runtime, [str(other / "llama-server.exe"), *args[1:]], base
        )
    binary.write_bytes(binary.read_bytes() + b"changed")
    with pytest.raises(RuntimeError, match = "changed|unavailable"):
        LlamaCppBackend._prepare_selected_spawn(runtime, args, base)


def test_core_selects_exact_named_launch_binary_without_stock_finder(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend as cls

    pid, binary = _register(tmp_path)
    runtime = cls.resolve_selected_runtime(pid)
    monkeypatch.setattr(
        cls,
        "_find_llama_server_binary",
        staticmethod(lambda: pytest.fail("stock discovery on named launch")),
    )
    intent = GgufLoadIntent(model_identifier = "org/model", runtime = runtime)
    assert cls._launch_binary_for_intent(intent) == str(binary.resolve())
    binary.write_bytes(binary.read_bytes() + b"changed")
    with pytest.raises(RuntimeError, match = "changed|unavailable"):
        cls._launch_binary_for_intent(intent)
    monkeypatch.setattr(cls, "_find_llama_server_binary", staticmethod(lambda: "stock"))
    monkeypatch.setattr(
        cls,
        "_exec_path_for_launch",
        staticmethod(lambda value: "actual-stock" if value == "stock" else None),
    )
    assert (
        cls._launch_binary_for_intent(GgufLoadIntent(model_identifier = "org/model"))
        == "actual-stock"
    )


def test_core_direct_named_load_fails_closed_until_launch_integration_ready(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend as cls

    pid, _ = _register(tmp_path)
    runtime = cls.resolve_selected_runtime(pid)
    backend = cls(manages_processes = False)
    monkeypatch.setattr(
        cls, "_find_llama_server_binary", staticmethod(lambda: pytest.fail("stock discovery"))
    )
    monkeypatch.setattr(
        backend, "_kill_process", lambda: pytest.fail("resident was killed before named readiness")
    )
    with pytest.raises(RuntimeError, match = "named|Named"):
        backend.load_model(GgufLoadIntent(model_identifier = "org/model", runtime = runtime))


def test_late_twin_never_substitutes_other_named_runtime(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from types import SimpleNamespace
    from core.inference import model_slots
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend
    from routes import inference as ri

    a, _ = _register(tmp_path, "A")
    b, _ = _register(tmp_path, "B")
    ra, rb = (
        LlamaCppBackend.resolve_selected_runtime(a),
        LlamaCppBackend.resolve_selected_runtime(b),
    )

    def slot(runtime, name = "org/model"):
        llama = SimpleNamespace(
            is_loaded = True,
            model_identifier = name,
            hf_variant = "Q4_K_M",
            _gguf_load_identity = ("same-weights",),
            last_load_intent = GgufLoadIntent(model_identifier = name, runtime = runtime),
        )
        return model_slots.ExtraSlot(llama, None, "owner")

    first = slot(ra)
    candidate = slot(rb)
    monkeypatch.setattr(model_slots, "slots", [first, candidate])
    monkeypatch.setattr(
        ri,
        "get_llama_cpp_backend",
        lambda: (
            model_slots.routed_slot.get().llama
            if model_slots.routed_slot.get()
            else SimpleNamespace(is_loaded = False)
        ),
    )
    assert ri._served_twice(candidate) == (False, None)
    assert ri._served_runtime_collision(candidate) is True
    candidate.llama.model_identifier = "other/alias"
    assert ri._served_runtime_collision(candidate) is True  # identical verified weights under alias
    candidate.llama.model_identifier = "org/model"
    candidate.llama.last_load_intent = GgufLoadIntent(model_identifier = "org/model", runtime = ra)
    assert ri._served_twice(candidate) == (True, first)
    assert not ri._served_runtime_collision(candidate)


def test_unpublished_named_slot_is_not_routable_or_reservable(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from core.inference import model_slots

    slot = model_slots.ExtraSlot(SimpleNamespace(is_loaded = True), None, "owner")
    slot.runtime_pending = True
    monkeypatch.setattr(model_slots, "slots", [slot])
    monkeypatch.setattr(model_slots, "visible", lambda: [slot])

    def satisfies(_):
        return model_slots.routed_slot.get() is slot

    assert asyncio.run(model_slots.route("model", satisfies)) is None
    assert slot.refs == 0 and not model_slots.reserve(slot)
    slot.runtime_pending = False
    assert asyncio.run(model_slots.route("model", satisfies)) is slot


@pytest.mark.parametrize("enabled", [True, False])
def test_fresh_api_name_with_saved_named_choice_cannot_serve_stock_resident(
    tmp_path, registry_db, signed_owner, monkeypatch, enabled
):
    from fastapi import HTTPException
    from routes import inference as ri
    from utils import openai_auto_switch_settings as settings
    from test_openai_auto_switch import _wired, _FakeBackend, _run_hook

    pid, _ = _register(tmp_path)
    backend, rec = _wired(
        monkeypatch,
        _FakeBackend("org/A-GGUF", "Q4_K_M"),
        ("org/A-GGUF", "Q4_K_M", "org/A-GGUF"),
        enabled = enabled,
    )
    row = {"llama_runtime_id": pid}
    monkeypatch.setattr(settings, "get_model_overrides", lambda: {"org/A-GGUF": row})
    monkeypatch.setattr(
        settings, "resolve_override_for_load", lambda *args, **kw: ("org/A-GGUF", row)
    )
    claims = []
    monkeypatch.setattr(ri, "_claim_slot_for_non_preview", lambda *a, **kw: claims.append(True))
    with pytest.raises(HTTPException) as exc:
        _run_hook("org/A-GGUF")
    assert exc.value.status_code == 409 and not claims and rec.calls == []


def test_fresh_api_named_selection_does_not_reuse_wrong_runtime_when_switch_off(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from fastapi import HTTPException
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend
    from routes import inference as ri
    from utils import openai_auto_switch_settings as settings
    from test_openai_auto_switch import _wired, _FakeBackend, _run_hook

    a, _ = _register(tmp_path, "A")
    b, _ = _register(tmp_path, "B")
    runtime_a = LlamaCppBackend.resolve_selected_runtime(a)
    backend, rec = _wired(
        monkeypatch,
        _FakeBackend("org/A-GGUF", "Q4_K_M"),
        ("org/A-GGUF", "Q4_K_M", "org/A-GGUF"),
        enabled = False,
    )
    backend.last_load_intent = GgufLoadIntent(model_identifier = "org/A-GGUF", runtime = runtime_a)
    row = {"llama_runtime_id": b}
    monkeypatch.setattr(settings, "get_model_overrides", lambda: {"org/A-GGUF": row})
    monkeypatch.setattr(
        settings, "resolve_override_for_load", lambda *args, **kw: ("org/A-GGUF", row)
    )
    monkeypatch.setattr(ri, "_deny_unintegrated_runtime", lambda value: None)
    claims = []
    monkeypatch.setattr(ri, "_claim_slot_for_non_preview", lambda *a, **kw: claims.append(True))
    with pytest.raises(HTTPException) as exc:
        _run_hook("org/A-GGUF")
    assert exc.value.status_code == 409 and not claims and rec.calls == []


def test_fresh_api_switches_to_saved_named_runtime_but_continuation_keeps_its_build(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend
    from core.inference import llama_keepwarm
    from routes import inference as ri
    from utils import openai_auto_switch_settings as settings
    from utils.account_context import current_account_id
    from test_openai_auto_switch import _wired, _FakeBackend, _run_hook

    a, _ = _register(tmp_path, "A")
    b, _ = _register(tmp_path, "B")
    ra, rb = (
        LlamaCppBackend.resolve_selected_runtime(a),
        LlamaCppBackend.resolve_selected_runtime(b),
    )
    backend, rec = _wired(
        monkeypatch,
        _FakeBackend("org/A-GGUF", "Q4_K_M"),
        ("org/A-GGUF", "Q4_K_M", "org/A-GGUF"),
        enabled = True,
    )
    backend.last_load_intent = GgufLoadIntent(model_identifier = "org/A-GGUF", runtime = ra)
    row = {"llama_runtime_id": b}
    monkeypatch.setattr(settings, "get_model_overrides", lambda: {"org/A-GGUF": row})
    monkeypatch.setattr(
        settings, "resolve_override_for_load", lambda *args, **kw: ("org/A-GGUF", row)
    )
    monkeypatch.setattr(ri, "_deny_unintegrated_runtime", lambda value: None)
    monkeypatch.setattr(ri, "_uses_chat_model", lambda *a: True)
    monkeypatch.setattr(llama_keepwarm, "loaded_account", lambda *a: current_account_id())
    _run_hook("org/A-GGUF")
    assert rec.calls == []
    monkeypatch.setattr(ri, "_uses_chat_model", lambda *a: False)
    _run_hook("org/A-GGUF")
    assert len(rec.calls) == 1 and rec.calls[0].llama_runtime_id == b
    assert rec.calls[0]._resolved_llama_runtime.key == rb.key


def test_fresh_api_saved_runtime_change_during_selection_refuses_before_claim(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from fastapi import HTTPException
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend
    from routes import inference as ri
    from utils import openai_auto_switch_settings as settings
    from test_openai_auto_switch import _wired, _FakeBackend, _run_hook

    a, _ = _register(tmp_path, "A")
    b, _ = _register(tmp_path, "B")
    ra = LlamaCppBackend.resolve_selected_runtime(a)
    backend, rec = _wired(
        monkeypatch,
        _FakeBackend("org/A-GGUF", "Q4_K_M"),
        ("org/A-GGUF", "Q4_K_M", "org/A-GGUF"),
        enabled = True,
    )
    backend.last_load_intent = GgufLoadIntent(model_identifier = "org/A-GGUF", runtime = ra)
    monkeypatch.setattr(
        settings, "get_model_overrides", lambda: {"org/A-GGUF": {"llama_runtime_id": a}}
    )
    calls = []

    def resolve(*args, **kw):
        calls.append(args)
        return "org/A-GGUF", {"llama_runtime_id": a if len(calls) == 1 else b}

    monkeypatch.setattr(settings, "resolve_override_for_load", resolve)
    monkeypatch.setattr(ri, "_deny_unintegrated_runtime", lambda value: None)
    claims = []
    monkeypatch.setattr(ri, "_claim_slot_for_non_preview", lambda *a, **kw: claims.append(True))
    with pytest.raises(HTTPException) as exc:
        _run_hook("org/A-GGUF")
    assert exc.value.status_code == 409 and rec.calls == [] and claims == []


@pytest.mark.parametrize("revision_kind", ["same", "changed", "missing", "stock"])
def test_named_kv_resume_requires_original_runtime_revision(
    tmp_path, registry_db, signed_owner, revision_kind
):
    from core.inference import llama_keepwarm as kw
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend
    from test_openai_auto_switch import _seed_kv_manifest, _FakeBackend

    pid, _ = _register(tmp_path / "runtime")
    runtime = LlamaCppBackend.resolve_selected_runtime(pid)
    state_file, manifest = _seed_kv_manifest(tmp_path)
    backend = _FakeBackend("org/model", "Q4_K_M")
    backend._gguf_path = manifest["gguf"]
    backend._slot_save_binary = manifest["binary"]
    backend.last_load_intent = GgufLoadIntent(model_identifier = "org/model", runtime = runtime)
    if revision_kind == "same":
        manifest["llama_runtime_revision"] = runtime.public_revision
    elif revision_kind == "changed":
        manifest["llama_runtime_revision"] = "0" * 64
    elif revision_kind == "stock":
        backend.last_load_intent = None
        manifest["llama_runtime_revision"] = runtime.public_revision
    restored = []
    backend.restore_slots_for_resume = lambda m: restored.append(m)
    kw.restore_kv_resume(backend, manifest)
    assert bool(restored) == (revision_kind == "same")
    assert not state_file.exists()


def test_stock_update_snapshot_keeps_actual_named_revision_not_saved_choice(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from types import SimpleNamespace
    from core.inference import llama_keepwarm as kw, model_slots, gpu_arbiter
    from core.inference.llama_cpp import LlamaCppBackend, GgufLoadIntent
    from utils import llama_cpp_update as update

    pid, _ = _register(tmp_path)
    runtime = LlamaCppBackend.resolve_selected_runtime(pid)
    backend = SimpleNamespace(
        is_loaded = True,
        model_identifier = "org/model",
        last_load_intent = GgufLoadIntent(model_identifier = "org/model", runtime = runtime),
        replay_launch = {"max_seq_length": 4096},
    )
    monkeypatch.setattr(model_slots, "slots", [])
    monkeypatch.setattr(gpu_arbiter, "owner_account", lambda _: None)
    monkeypatch.setattr(kw, "loaded_identity", lambda: ("org/model", None, "org/model"))
    snap = update._capture_reload_snapshot(backend)
    assert snap.exact_runtime == (pid, runtime.public_revision)
    assert "llama_runtime_id" not in snap.launch["kwargs"]
    assert str(runtime.executable) not in repr(snap)


@pytest.mark.parametrize("revoked", [False, True])
def test_exact_named_restore_keeps_original_runtime_over_saved_choice(
    tmp_path, registry_db, signed_owner, monkeypatch, revoked
):
    import asyncio
    from fastapi import HTTPException
    from core.inference import llama_keepwarm as kw, model_slots
    from core.inference.chat_media_swap import StudioChat, ChatSnapshot
    from core.inference.llama_cpp import LlamaCppBackend, GgufLoadIntent
    from routes import inference as ri
    from utils import openai_auto_switch_settings as settings
    from test_openai_auto_switch import _wired, _FakeBackend

    a, _ = _register(tmp_path, "A")
    b, _ = _register(tmp_path, "B")
    original = LlamaCppBackend.resolve_selected_runtime(a)
    backend, rec = _wired(monkeypatch, _FakeBackend(), None)
    monkeypatch.setattr(model_slots, "slots", [])
    monkeypatch.setattr(ri, "_deny_unintegrated_runtime", lambda _: None)
    row = {"llama_runtime_id": b}
    monkeypatch.setattr(
        settings, "resolve_override_for_load", lambda *args, **kw: ("org/model-GGUF", row)
    )

    async def record(
        request,
        *args,
        load_cancel_event = None,
        **kwargs,
    ):
        value = await rec(request, *args, **kwargs)
        backend.last_load_intent = GgufLoadIntent(
            model_identifier = request.model_path, runtime = request._resolved_llama_runtime
        )
        return value

    monkeypatch.setattr(ri, "_load_model_impl", record)
    snap = ChatSnapshot(
        identity = ("org/model-GGUF", "Q4_K_M", "org/model-GGUF"),
        launch = {"kwargs": {}, "cpu_fallback": False},
        exact_runtime = (a, original.public_revision),
    )
    if revoked:
        profiles.LocalRuntimeApprovals().unregister(a, profiles.read_registry()["revision"])
    try:
        if revoked:
            with pytest.raises(HTTPException) as exc:
                asyncio.run(StudioChat("owner").reload(snap, None))
            assert exc.value.status_code == 409 and not rec.calls
        else:
            asyncio.run(StudioChat("owner").reload(snap, None))
            assert len(rec.calls) == 1
            assert rec.calls[0].llama_runtime_id == a
            assert rec.calls[0].expected_llama_runtime_revision == original.public_revision
            assert row["llama_runtime_id"] == b
    finally:
        kw.note_model_unloaded()


@pytest.mark.parametrize(
    "is_gguf,audio_cpp,diffusion",
    [(False, None, False), (True, object(), False), (True, None, True), (True, None, None)],
)
def test_named_validate_proves_chat_format_without_stock_requirement(
    tmp_path, registry_db, signed_owner, monkeypatch, is_gguf, audio_cpp, diffusion
):
    import asyncio
    from types import SimpleNamespace
    from fastapi import HTTPException
    from routes import inference as ri
    from models.inference import ValidateModelRequest

    pid, _ = _register(tmp_path)
    monkeypatch.setattr(ri, "_deny_unintegrated_runtime", lambda _: None)
    monkeypatch.setattr(
        ri,
        "_resolve_model_identifier_for_request",
        lambda *a, **k: ("org/model-GGUF", "model", False),
    )
    config = SimpleNamespace(is_gguf = is_gguf, audio_cpp = audio_cpp)
    captured = []
    monkeypatch.setattr(
        ri.ModelConfig, "from_identifier", lambda **kw: captured.append(kw) or config
    )
    monkeypatch.setattr(ri, "_require_resolved_base_access", lambda _: None)
    monkeypatch.setattr(ri, "_refuse_missing_adapter_base", lambda _: None)
    monkeypatch.setattr(ri, "_classify_diffusion_gguf", lambda _: diffusion)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            ri.validate_model(
                ValidateModelRequest(model_path = "org/model-GGUF", llama_runtime_id = pid),
                current_subject = "owner",
            )
        )
    assert exc.value.status_code == 400
    assert "GGUF chat model" in str(exc.value.detail)
    assert len(captured) == 1 and captured[0]["require_llama_server"] is False


@pytest.mark.parametrize("eligible, revoked", [(False, False), (True, False), (True, True)])
def test_validate_named_host_before_pricing(
    tmp_path, registry_db, signed_owner, monkeypatch, eligible, revoked
):
    import asyncio
    from types import SimpleNamespace
    from fastapi import HTTPException
    from routes import inference as ri
    from models.inference import ValidateModelRequest
    from utils.prebuilt import runtime_qualification as q

    pid, _ = _register(tmp_path)
    monkeypatch.setattr(ri, "_deny_unintegrated_runtime", lambda _: None)
    monkeypatch.setattr(ri.LlamaCppBackend, "_NAMED_RUNTIME_LAUNCH_READY", True)
    monkeypatch.setattr(
        ri,
        "_resolve_model_identifier_for_request",
        lambda *a, **kw: ("org/model-GGUF", "model", False),
    )
    config = SimpleNamespace(is_gguf = True, audio_cpp = None)
    monkeypatch.setattr(ri.ModelConfig, "from_identifier", lambda **kw: config)
    monkeypatch.setattr(ri, "_require_resolved_base_access", lambda _: None)
    monkeypatch.setattr(ri, "_refuse_missing_adapter_base", lambda _: None)
    monkeypatch.setattr(ri, "_classify_diffusion_gguf", lambda _: False)
    monkeypatch.setattr(ri, "_needs_absent_torch", lambda *a: False)
    release = object()
    calls = []
    current_release = [release]
    monkeypatch.setattr(q, "managed_release_for_runtime", lambda runtime: current_release[0])

    def host(actual):
        assert actual is release
        calls.append("host")
        if not eligible:
            raise RuntimeError("Exact runtime device and driver qualification is unavailable")
        if revoked:
            current_release[0] = None

    monkeypatch.setattr(q, "require_host", host)

    def pricing(*a, **kw):
        calls.append("pricing")
        raise HTTPException(status_code = 418, detail = "pricing reached")

    monkeypatch.setattr(ri, "_resolve_inherited_extra_args", pricing)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            ri.validate_model(
                ValidateModelRequest(model_path = "org/model-GGUF", llama_runtime_id = pid),
                current_subject = "owner",
            )
        )
    assert exc.value.status_code == (418 if eligible and not revoked else 409)
    assert calls == (["host", "pricing"] if eligible and not revoked else ["host"])


@pytest.mark.parametrize("enabled, named", [(True, True), (False, True), (True, False)])
def test_named_host_preflight_rejects_missing_release_only_when_enabled(
    monkeypatch, enabled, named
):
    import asyncio
    from fastapi import HTTPException
    from routes import inference as ri
    from models.inference import ValidateModelRequest
    from utils.prebuilt import runtime_qualification as q

    req = ValidateModelRequest(
        model_path = "model",
        llama_runtime_id = "00000000-0000-4000-8000-000000000001" if named else "default",
    )
    monkeypatch.setattr(ri.LlamaCppBackend, "_NAMED_RUNTIME_LAUNCH_READY", enabled)
    called = []
    monkeypatch.setattr(
        q, "managed_release_for_runtime", lambda runtime: called.append(runtime) or None
    )
    monkeypatch.setattr(
        q, "require_host", lambda _: pytest.fail("missing release cannot confer host authority")
    )
    if enabled and named:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(ri._validate_named_host(req))
        assert exc.value.status_code == 409 and len(called) == 1
    else:
        asyncio.run(ri._validate_named_host(req))
        assert not called


def test_queued_named_request_rechecks_bundle_before_slot(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    import asyncio
    from models.inference import LoadRequest
    from fastapi import HTTPException
    from routes import inference as ri

    pid, binary = _register(tmp_path)
    request = LoadRequest(model_path = "org/model-GGUF", llama_runtime_id = pid)
    asyncio.run(ri._capture_request_runtime(request))
    # Only a dependency changed; the executable metadata and registry are unchanged.
    (binary.parent / "new-library.dll").write_bytes(b"changed")
    with pytest.raises(HTTPException) as exc:
        asyncio.run(ri._capture_request_runtime(request, verify_named_bytes = True))
    assert exc.value.status_code == 409


def test_invalid_named_chat_format_is_refused_before_selecting_any_slot(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    import asyncio
    from fastapi import HTTPException
    from types import SimpleNamespace
    from routes import inference as ri
    from models.inference import LoadRequest

    pid, _ = _register(tmp_path)
    monkeypatch.setattr(ri, "_deny_unintegrated_runtime", lambda _: None)
    monkeypatch.setattr(ri, "_is_decision_folder", lambda *a: False)
    monkeypatch.setattr(
        ri, "_resolve_model_identifier_for_request", lambda *a, **k: ("org/model", "model", False)
    )
    monkeypatch.setattr(
        ri.ModelConfig, "from_identifier", lambda **kw: SimpleNamespace(is_gguf = False)
    )
    monkeypatch.setattr(ri, "_require_resolved_base_access", lambda _: None)
    monkeypatch.setattr(ri, "_refuse_missing_adapter_base", lambda _: None)

    async def slot(_):
        pytest.fail("named format must be proven before selecting or evicting slots")

    monkeypatch.setattr(ri, "_select_load_slot", slot)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            ri.load_model_gated(
                LoadRequest(model_path = "org/model", llama_runtime_id = pid), None, "owner"
            )
        )
    assert exc.value.status_code == 400 and "GGUF chat model" in str(exc.value.detail)


@pytest.mark.parametrize("tamper_kind", ["source", "bundle", "host"])
def test_named_preparation_keeps_one_metadata_resolution_and_lease_across_retries(
    tmp_path, registry_db, signed_owner, monkeypatch, tamper_kind
):
    import asyncio
    from contextlib import ExitStack
    from fastapi import HTTPException
    from types import SimpleNamespace
    from routes import inference as ri
    from models.inference import LoadRequest
    from utils.models.model_config import ModelConfig

    pid, binary = _register(tmp_path)
    weight = tmp_path / "model.gguf"
    weight.write_bytes(b"GGUF" + b"0" * 64)
    config = ModelConfig(
        identifier = str(weight),
        display_name = "model",
        path = str(weight),
        is_local = True,
        is_cached = True,
        is_vision = False,
        is_lora = False,
        is_gguf = True,
        gguf_file = str(weight),
    )
    counts = {"metadata": 0, "lease": 0, "materialize": 0, "release": 0}

    def resolve(**kwargs):
        counts["metadata"] += 1
        assert kwargs["require_llama_server"] is False
        return config

    async def lease(request, *, operation, stack):
        counts["lease"] += 1
        stack.callback(lambda: counts.__setitem__("release", counts["release"] + 1))
        return None

    def materialize(*args, **kw):
        counts["materialize"] += 1
        return str(weight), "model", True

    def verify(*args, **kw):
        assert kw["consume"] is False
        return SimpleNamespace(canonical_path = weight)

    monkeypatch.setattr(ri.ModelConfig, "from_identifier", resolve)
    monkeypatch.setattr(ri, "_lease_ollama_model_ref", lease)
    monkeypatch.setattr(ri, "_resolve_model_identifier_for_request", materialize)
    monkeypatch.setattr(ri, "verify_native_path_lease", verify)
    monkeypatch.setattr(ri, "_require_resolved_base_access", lambda _: None)
    monkeypatch.setattr(ri, "_refuse_missing_adapter_base", lambda _: None)
    monkeypatch.setattr(ri, "_classify_diffusion_gguf", lambda _: False)
    request = LoadRequest(model_path = "model", native_path_lease = "fixture", llama_runtime_id = pid)
    from utils.prebuilt import runtime_qualification as q

    host_ok = [True]
    host_checks = []
    release = object()
    monkeypatch.setattr(ri.LlamaCppBackend, "_NAMED_RUNTIME_LAUNCH_READY", True)
    monkeypatch.setattr(q, "managed_release_for_runtime", lambda runtime: release)

    def host(actual):
        assert actual is release
        host_checks.append("host")
        if not host_ok[0]:
            raise RuntimeError("qualification unavailable")

    monkeypatch.setattr(q, "require_host", host)
    capture = ri._capture_request_runtime
    checks = []

    async def counted(request, *, verify_named_bytes = False):
        checks.append(verify_named_bytes)
        return await capture(request, verify_named_bytes = verify_named_bytes)

    monkeypatch.setattr(ri, "_capture_request_runtime", counted)

    async def check():
        with ExitStack() as stack:
            prepared = ri._NamedLoadPreparation(stack)
            await ri._prepare_named_load(request, None, prepared)
            assert checks == [True, True]
            await ri._prepare_named_load(
                request.model_copy(update = {"gpu_layers": 1}), None, prepared
            )
            assert checks == [True, True, True]
            assert host_checks == ["host", "host"]
            assert prepared.config is config and prepared.identifier == str(weight)
            assert counts == {"metadata": 1, "lease": 1, "materialize": 1, "release": 0}
            from test_openai_auto_switch import _FakeBackend

            monkeypatch.setattr(ri, "_deny_unintegrated_runtime", lambda _: None)
            monkeypatch.setattr(ri, "get_llama_cpp_backend", lambda: _FakeBackend())
            monkeypatch.setattr(
                ri, "get_inference_backend", lambda: SimpleNamespace(active_model_name = None)
            )
            monkeypatch.setattr(ri, "_careful_after_pc_restart", lambda request, *a: request)
            monkeypatch.setattr(
                ri, "resolve_effective_chat_template_override", lambda *a, **k: None
            )
            monkeypatch.setattr(ri, "_resolve_inherited_extra_args", lambda *a, **k: None)

            async def placement(actual, *a, **kw):
                assert actual.gguf_file == str(weight)
                raise HTTPException(status_code = 418, detail = "Proof reached placement")

            monkeypatch.setattr(ri, "_prepare_load_placement", placement)
            with pytest.raises(HTTPException) as placement_result:
                await ri._load_model_impl(request, None, "owner", _named_preparation = prepared)
            assert placement_result.value.status_code == 418
            assert host_checks == ["host", "host"]
            assert counts == {"metadata": 1, "lease": 1, "materialize": 1, "release": 0}
            with pytest.raises(HTTPException) as changed:
                await ri._prepare_named_load(
                    request.model_copy(update = {"model_path": "another"}), None, prepared
                )
            assert changed.value.status_code == 409
            if tamper_kind == "host":
                host_ok[0] = False

                async def slot(_):
                    pytest.fail("host failure must precede slot selection")

                monkeypatch.setattr(ri, "_select_load_slot", slot)
                with pytest.raises(HTTPException) as changed:
                    await ri.load_model_gated(request, None, "owner", _named_preparation = prepared)
                assert "device and driver qualification" in changed.value.detail
            else:
                if tamper_kind == "source":
                    weight.write_bytes(b"changed")
                else:
                    (binary.parent / "unexpected.dll").write_bytes(b"changed")
                with pytest.raises(HTTPException) as changed:
                    await ri._check_named_load_preparation(request, prepared)
            assert changed.value.status_code == 409
        assert counts["release"] == 1

    asyncio.run(check())


@pytest.mark.parametrize("request_class", ["LoadRequest", "ValidateModelRequest"])
@pytest.mark.parametrize("matches", [True, False])
def test_named_explicit_gpu_namespace_validated_before_slot(request_class, matches, monkeypatch):
    import asyncio
    from fastapi import HTTPException
    from types import SimpleNamespace
    from models import inference as schemas
    from routes import inference as ri

    req = getattr(schemas, request_class)(
        model_path = "model",
        llama_runtime_id = "00000000-0000-4000-8000-000000000001",
        gpu_ids = [0],
        expected_gpu_index_kind = "vulkan",
    )
    runtime = object()
    req._resolved_llama_runtime = runtime
    monkeypatch.setattr(ri, "_classify_diffusion_gguf", lambda _: False)
    calls = []

    async def resolve(ids, kind, *, runtime):
        calls.append((ids, kind, runtime))
        return matches

    monkeypatch.setattr(ri, "_override_gpu_ids_still_resolve", resolve)
    config = SimpleNamespace(is_gguf = True)
    if matches:
        asyncio.run(ri._validate_named_chat_config(config, req))
    else:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(ri._validate_named_chat_config(config, req))
        assert exc.value.status_code == 409
    assert calls == [([0], "vulkan", runtime)]


def test_named_preparation_signature_binds_requested_gpu_namespace():
    from models.inference import LoadRequest
    from routes import inference as ri

    req = LoadRequest(
        model_path = "model",
        llama_runtime_id = "00000000-0000-4000-8000-000000000001",
        gpu_ids = [0],
        expected_gpu_index_kind = "vulkan",
    )
    sig = ri._named_preparation_signature(req)
    assert sig != ri._named_preparation_signature(req.model_copy(update = {"gpu_ids": [1]}))
    assert sig != ri._named_preparation_signature(
        req.model_copy(update = {"expected_gpu_index_kind": "physical"})
    )


def test_named_gpu_replay_preserves_namespace_only_with_same_pin():
    from routes.inference import _REPLAY_LOAD_FIELDS, _replay_load_kwargs

    assert "expected_gpu_index_kind" in _REPLAY_LOAD_FIELDS
    launch = {
        "kwargs": {"gpu_ids": [3], "expected_gpu_index_kind": "vulkan", "tensor_split": [1.0]}
    }
    assert _replay_load_kwargs(launch, {})["expected_gpu_index_kind"] == "vulkan"
    overridden = _replay_load_kwargs(launch, {"gpu_ids": [1]})
    assert "expected_gpu_index_kind" not in overridden
    assert "tensor_split" not in overridden
    cpu = _replay_load_kwargs({**launch, "cpu_fallback": True}, {})
    assert "gpu_ids" not in cpu and "expected_gpu_index_kind" not in cpu


def test_named_pin_requires_explicit_namespace(monkeypatch):
    import asyncio
    from fastapi import HTTPException
    from models.inference import LoadRequest
    from routes import inference as ri

    req = LoadRequest(
        model_path = "model", llama_runtime_id = "00000000-0000-4000-8000-000000000001", gpu_ids = [0]
    )
    with pytest.raises(HTTPException) as exc:
        asyncio.run(ri._validate_named_gpu_namespace(req))
    assert exc.value.status_code == 409


def test_named_resident_gpu_namespace_comes_from_observed_launch(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from types import SimpleNamespace
    from dataclasses import replace
    from core.inference.llama_cpp import LlamaCppBackend, GgufLoadIntent
    from routes import inference as ri
    from models.inference import InferenceStatusResponse, LoadResponse

    pid, _ = _register(tmp_path)
    runtime = LlamaCppBackend.resolve_selected_runtime(pid)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda: pytest.fail("stock lookup")),
    )
    intent = GgufLoadIntent(
        model_identifier = "org/model",
        runtime = runtime,
        gpu_ids = (3,),
        gpu_ids_are_vulkan_ordinals = True,
        expected_gpu_index_kind = "vulkan",
    )
    backend = SimpleNamespace(last_load_intent = intent, is_loaded = True, requested_gpu_ids = [3])
    assert ri._resident_named_gpu_index_kind(backend) == "vulkan"
    for other in [
        replace(intent, expected_gpu_index_kind = None),
        replace(intent, gpu_ids = (1,)),
        replace(intent, runtime = None),
        replace(intent, gpu_ids_are_vulkan_ordinals = False),
    ]:
        backend.last_load_intent = other
        assert ri._resident_named_gpu_index_kind(backend) is None
    backend.last_load_intent = intent
    backend.is_loaded = False
    assert ri._resident_named_gpu_index_kind(backend) is None
    assert "requested_gpu_index_kind" in InferenceStatusResponse.model_fields
    assert "requested_gpu_index_kind" in LoadResponse.model_fields


@pytest.mark.parametrize("kind", ["physical", "cuda_device"])
def test_named_non_vulkan_pin_does_not_borrow_host_mapping(
    tmp_path, registry_db, signed_owner, monkeypatch, kind
):
    import asyncio
    from types import SimpleNamespace
    from fastapi import HTTPException
    from core.inference.llama_cpp import LlamaCppBackend as cls, GgufLoadIntent
    from routes import inference as ri
    from utils import hardware
    from utils.hardware import hardware as hw

    pid, _ = _register(tmp_path)
    runtime = cls.resolve_selected_runtime(pid)
    monkeypatch.setattr(cls, "_is_vulkan_backend", staticmethod(lambda binary: False))
    monkeypatch.setattr(cls, "_backend_lacks_gpu_lib", lambda *args: False)
    monkeypatch.setattr(ri, "get_llama_cpp_backend", lambda: cls.__new__(cls))
    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType.CUDA)
    monkeypatch.setattr(hw, "resolve_requested_gpu_ids", lambda ids, **kw: ids)
    monkeypatch.setattr(hw, "current_gpu_index_kind", lambda _: kind)
    # A host index alone proves nothing about the selected runtime's device.
    assert not asyncio.run(ri._override_gpu_ids_still_resolve([0], kind, runtime = runtime))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            ri._resolve_gguf_gpu_ids_for_request(
                SimpleNamespace(), [0], diffusion_kind = False, runtime = runtime
            )
        )
    assert exc.value.status_code == 409
    backend = cls(manages_processes = False)
    monkeypatch.setattr(
        backend,
        "_kill_process",
        lambda: pytest.fail("resident was killed before placement verification"),
    )
    monkeypatch.setattr(cls, "_NAMED_RUNTIME_LAUNCH_READY", True)
    with pytest.raises(RuntimeError, match = "physical"):
        backend.load_model(
            GgufLoadIntent(
                model_identifier = "org/model",
                runtime = runtime,
                gpu_ids = (0,),
                expected_gpu_index_kind = kind,
            )
        )


def test_explicit_selected_device_inventory_is_revision_bound_and_non_stock(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    import asyncio
    from fastapi import HTTPException
    from core.inference.llama_cpp import LlamaCppBackend as cls
    from routes import inference as ri, llama_runtime_profiles as rr

    pid, binary = _register(tmp_path)
    runtime = cls.resolve_selected_runtime(pid)
    monkeypatch.setattr(rr, "RUNTIME_PROFILES_ENABLED", True)
    monkeypatch.setattr(
        cls, "_find_llama_server_binary", staticmethod(lambda: pytest.fail("stock finder"))
    )
    monkeypatch.setattr(
        ri, "get_llama_cpp_backend", lambda: pytest.fail("resident backend touched")
    )
    monkeypatch.setattr(
        cls, "_is_vulkan_backend", staticmethod(lambda path: path == runtime.executable)
    )
    seen = []
    monkeypatch.setattr(
        cls,
        "selected_vulkan_device_ordinals",
        staticmethod(lambda selected: seen.append(selected.key) or {2, 0}),
    )

    async def get(id = pid, revision = runtime.public_revision):
        return await ri.get_llama_runtime_devices(
            llama_runtime_id = id, expected_llama_runtime_revision = revision, current_subject = "test"
        )

    for id, rev, status in [
        ("default", runtime.public_revision, 422),
        (str(binary), runtime.public_revision, 422),
        (pid, "0" * 64, 409),
    ]:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(get(id, rev))
        assert exc.value.status_code == status
    assert not seen
    result = asyncio.run(get())
    assert result.model_dump() == {
        "llama_runtime_id": pid,
        "llama_runtime_revision": runtime.public_revision,
        "index_kind": "vulkan",
        "ordinals": [0, 2],
        "availability": "verified",
    }
    assert seen == [runtime.key]
    monkeypatch.setattr(cls, "_is_vulkan_backend", staticmethod(lambda path: False))
    result = asyncio.run(get())
    assert (
        result.availability == "mapping_unverified"
        and result.ordinals == []
        and result.index_kind is None
    )
    assert seen == [runtime.key]


def test_selected_device_inventory_discards_changed_revision_and_probe_failure(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    import asyncio
    from fastapi import HTTPException
    from core.inference.llama_cpp import LlamaCppBackend as cls
    from routes import inference as ri, llama_runtime_profiles as rr

    pid, binary = _register(tmp_path)
    runtime = cls.resolve_selected_runtime(pid)
    monkeypatch.setattr(rr, "RUNTIME_PROFILES_ENABLED", True)
    monkeypatch.setattr(cls, "_is_vulkan_backend", staticmethod(lambda path: True))

    def get():
        return asyncio.run(
            ri.get_llama_runtime_devices(
                llama_runtime_id = pid,
                expected_llama_runtime_revision = runtime.public_revision,
                current_subject = "test",
            )
        )

    monkeypatch.setattr(cls, "selected_vulkan_device_ordinals", staticmethod(lambda _: None))
    result = get()
    assert result.availability == "probe_unavailable" and result.ordinals == []

    def changed(_):
        binary.write_bytes(binary.read_bytes() + b"changed")
        return {0}

    monkeypatch.setattr(cls, "selected_vulkan_device_ordinals", staticmethod(changed))
    with pytest.raises(HTTPException) as exc:
        get()
    assert exc.value.status_code == 409 and str(binary) not in str(exc.value.detail)


def test_named_resident_gpu_plan_is_unknown_to_shared_eviction_and_repo_pin(monkeypatch):
    from types import SimpleNamespace
    from core.inference import model_slots
    from routes import inference as ri
    from models.inference import LoadRequest

    runtime = SimpleNamespace(allows_stock_recovery = False)
    llama = SimpleNamespace(
        is_active = True,
        is_loaded = True,
        _planned_vram_mib = {0: 6000},
        _gpu_ids = [0],
        _requested_gpu_ids = [0],
        last_load_intent = SimpleNamespace(runtime = runtime),
    )
    slot = model_slots.ExtraSlot(llama, SimpleNamespace(active_model_name = None), "owner")
    monkeypatch.setattr(model_slots, "visible", lambda: [slot])
    # Unknown footprint is an idle one-at-a-time candidate, never a proof of disjoint cards.
    assert model_slots.eviction_victims(None, 2000, [2], discrete = True) == [slot]
    monkeypatch.setattr(ri, "_loaded_satisfies", lambda _: True)
    monkeypatch.setattr(ri, "get_llama_cpp_backend", lambda: llama)
    assert ri._gpus_of_loaded_repo("org/model", None) is None
    assert not ri._active_model_holds_none_of(SimpleNamespace(discrete = True, gpu_indices = [2]))
    request = LoadRequest(
        model_path = "org/model",
        gguf_variant = "Q4_K_M",
        llama_runtime_id = "00000000-0000-4000-8000-000000000001",
    )
    monkeypatch.setattr(ri, "_repo_loaded_beside", lambda *a: True)
    monkeypatch.setattr(ri, "_gpus_of_loaded_repo", lambda *a: [0])
    assert ri._pin_quant_beside_its_repo(request, slot) is None


@pytest.mark.parametrize("tamper", ["none", "before", "during", "memo"])
def test_production_selected_device_probe_has_one_full_check_per_native_boundary(
    tmp_path, registry_db, signed_owner, monkeypatch, tamper
):
    from types import SimpleNamespace
    from core.inference import llama_cpp as lc
    from utils import llama_runtime_probe

    cls = lc.LlamaCppBackend
    pid, binary = _register(tmp_path)
    runtime = cls.resolve_selected_runtime(pid)
    monkeypatch.setattr(cls, "_NAMED_RUNTIME_LAUNCH_READY", True)
    monkeypatch.setattr(cls, "_llama_server_env_for_binary", staticmethod(lambda *a, **k: {}))
    original = cls._assert_selected_runtime_current
    events = []

    def verify(cls, rt):
        events.append("verify")
        return original(rt)

    monkeypatch.setattr(cls, "_assert_selected_runtime_current", classmethod(verify))

    def change():
        data = binary.read_bytes()
        binary.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))

    def fake(rt, args, env):
        events.append("native")
        if tamper == "during":
            change()
        return SimpleNamespace(
            returncode = 0, stdout = "Available devices:\n  Vulkan0: mock\n", stderr = ""
        )

    monkeypatch.setattr(llama_runtime_probe, "run_selected_probe", fake)
    with lc._load_probe_memo_scope():
        lc._arm_load_probe_memo()
        if tamper == "before":
            change()
        if tamper in ("before", "during"):
            with pytest.raises(RuntimeError, match = "changed"):
                cls._enumerated_gpu_devices(runtime = runtime)
            assert events == (["verify"] if tamper == "before" else ["verify", "native", "verify"])
            return
        assert cls._enumerated_gpu_devices(runtime = runtime) == ["Vulkan0"]
        assert events == ["verify", "native", "verify"]
        if tamper == "memo":
            change()
            with pytest.raises(RuntimeError, match = "changed"):
                cls._enumerated_gpu_devices(runtime = runtime)
        else:
            assert cls._enumerated_gpu_devices(runtime = runtime) == ["Vulkan0"]
        assert events == ["verify", "native", "verify", "verify"]


@pytest.mark.parametrize("tamper", ["none", "during"])
def test_production_selected_spawn_rechecks_bytes_after_nonexecuting_env_plan(
    tmp_path, registry_db, signed_owner, monkeypatch, tamper
):
    from core.inference.llama_cpp import LlamaCppBackend as cls
    from utils import llama_runtime_probe

    pid, binary = _register(tmp_path)
    runtime = cls.resolve_selected_runtime(pid)
    monkeypatch.setattr(cls, "_NAMED_RUNTIME_LAUNCH_READY", True)
    original = cls._assert_selected_runtime_current
    events = []

    def verify(cls, rt):
        events.append("verify")
        return original(rt)

    monkeypatch.setattr(cls, "_assert_selected_runtime_current", classmethod(verify))

    def env(rt, base):
        events.append("plan")
        if tamper == "during":
            data = binary.read_bytes()
            binary.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        return {}

    monkeypatch.setattr(llama_runtime_probe, "selected_launch_environment", env)
    args = [runtime.executable, "--help"]
    if tamper == "during":
        with pytest.raises(RuntimeError, match = "changed"):
            cls._prepare_selected_spawn(runtime, args, {})
    else:
        assert cls._prepare_selected_spawn(runtime, args, {}) == (args, {})
    assert events == ["plan", "verify"]


def test_production_pricing_batches_only_one_calculation_and_rechecks_new_ones(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import LlamaCppBackend as cls
    from routes import inference as ri
    from test_memory_estimate import _write_gguf, _GQA_FIELDS

    pid, binary = _register(tmp_path)
    selected = cls.resolve_selected_runtime(pid)
    gguf = _write_gguf(tmp_path, "qwen3", _GQA_FIELDS)
    monkeypatch.setattr(cls, "_NAMED_RUNTIME_LAUNCH_READY", True)
    seen = []

    def caps(cls, *args, **kwargs):
        assert kwargs["runtime"] is selected
        cls._assert_selected_runtime_current(selected)
        seen.append(selected)
        return {
            "found": True,
            "help_probe_ok": True,
            "mtp_probe_inconclusive": False,
            "supports_kv_unified": False,
            "supports_flash_attn": False,
        }

    monkeypatch.setattr(cls, "probe_server_capabilities", classmethod(caps))
    r = ri._gguf_runtime_bytes(gguf, 4096, n_parallel = 2, selected_runtime = selected)
    assert r.kv_estimable and r.n_parallel == 1
    assert len(seen) == 1
    assert ri._gguf_runtime_bytes(gguf, 4096, n_parallel = 2, selected_runtime = selected) == r
    assert len(seen) == 2
    data = binary.read_bytes()
    binary.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(RuntimeError, match = "memory estimate unavailable"):
        ri._gguf_runtime_bytes(gguf, 4096, n_parallel = 2, selected_runtime = selected)
    assert len(seen) == 2


def test_planning_capability_reader_refetches_visibility_inconclusive_and_never_survives_authority_change(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import LlamaCppBackend as cls

    pid, _ = _register(tmp_path)
    selected = cls.resolve_selected_runtime(pid)
    monkeypatch.setattr(cls, "_NAMED_RUNTIME_LAUNCH_READY", True)
    seen = []

    def fetch():
        cls._assert_selected_runtime_current(selected)
        seen.append(1)
        return {
            "found": True,
            "help_probe_ok": True,
            "mtp_probe_inconclusive": len(seen) == 1,
            "flags": {"-x": "x"},
        }

    reader = cls._planning_capability_reader(selected, fetch)
    assert reader()["mtp_probe_inconclusive"]
    caps = reader()
    assert not caps["mtp_probe_inconclusive"]
    caps["flags"]["-x"] = "mutated"
    assert reader()["flags"]["-x"] == "x" and len(seen) == 2
    monkeypatch.setattr(cls, "_device_visibility_key", staticmethod(lambda env: ("changed",)))
    assert not reader()["mtp_probe_inconclusive"] and len(seen) == 3
    profiles.LocalRuntimeApprovals().unregister(pid, profiles.read_registry()["revision"])
    with pytest.raises(RuntimeError, match = "unavailable|changed"):
        reader()


def test_same_region_capability_snapshot_cannot_authorize_mutated_spawn(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import LlamaCppBackend as cls
    from utils import llama_runtime_probe

    pid, binary = _register(tmp_path)
    selected = cls.resolve_selected_runtime(pid)
    monkeypatch.setattr(cls, "_NAMED_RUNTIME_LAUNCH_READY", True)
    calls = []

    def fetch():
        cls._assert_selected_runtime_current(selected)
        calls.append(1)
        return {"found": True, "help_probe_ok": True, "mtp_probe_inconclusive": False}

    reader = cls._planning_capability_reader(selected, fetch)
    reader()
    data = binary.read_bytes()
    binary.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    # The local capability is planning data only, not permission to execute.
    reader()
    assert len(calls) == 1
    monkeypatch.setattr(llama_runtime_probe, "selected_launch_environment", lambda *_: {})
    with pytest.raises(RuntimeError, match = "changed"):
        cls._prepare_selected_spawn(selected, [selected.executable, "--help"], {})
    with pytest.raises(RuntimeError, match = "changed"):
        cls._planning_capability_reader(selected, fetch)()


def test_argv_assembly_batches_adjacent_only():
    import ast
    import inspect
    from core.inference import llama_cpp as lc

    tree = ast.parse(inspect.getsource(lc))
    load = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "load_model"
    )
    readers = [
        n
        for n in ast.walk(load)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_argv_caps" for t in n.targets)
    ]
    assert len(readers) == 1
    consumers = [
        n
        for n in ast.walk(load)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_argv_caps"
    ]
    assert len(consumers) == 2 and all(readers[0].lineno < n.lineno for n in consumers)


def test_production_resolver_uses_catalog_helper_and_retains_final_registry_guard(
    tmp_path, registry_db, signed_owner, monkeypatch
):
    from core.inference.llama_cpp import LlamaCppBackend as cls
    from utils.prebuilt import runtime_qualification as q

    pid, _ = _register(tmp_path)
    original = cls.resolve_selected_runtime(pid)
    seen = []

    def inspect(key):
        seen.append(key)
        candidate = profiles.inspect_local_bundle(key.canonical_root)
        profiles.LocalRuntimeApprovals().unregister(pid, profiles.read_registry()["revision"])
        return candidate

    monkeypatch.setattr(q, "inspect_catalog_bound_runtime", inspect, raising = False)
    monkeypatch.setattr(cls, "_NAMED_RUNTIME_LAUNCH_READY", True)
    with pytest.raises(RuntimeError, match = "unavailable|changed"):
        cls.resolve_selected_runtime(pid)
    assert seen == [original.key.approved_key]


@pytest.mark.parametrize("prepared_retry", [False, True])
@pytest.mark.parametrize("tamper", [False, True])
def test_qualified_named_preparation_rechecks_once_before_slot(
    tmp_path, registry_db, signed_owner, monkeypatch, prepared_retry, tamper
):
    import asyncio
    from contextlib import ExitStack
    from fastapi import HTTPException
    from models.inference import LoadRequest
    from routes import inference as ri

    pid, binary = _register(tmp_path)
    request = LoadRequest(model_path = "org/model-GGUF", llama_runtime_id = pid)
    asyncio.run(ri._capture_request_runtime(request))
    if tamper:
        (binary.parent / "new-library.dll").write_bytes(b"changed")
    monkeypatch.setattr(ri, "_deny_unintegrated_runtime", lambda _: None)
    monkeypatch.setattr(ri.LlamaCppBackend, "_NAMED_RUNTIME_LAUNCH_READY", True)
    capture = ri._capture_request_runtime
    checks, events = [], []

    async def counted(req, *, verify_named_bytes = False):
        checks.append(verify_named_bytes)
        return await capture(req, verify_named_bytes = verify_named_bytes)

    async def prepare(
        req,
        _fastapi,
        prepared,
        *,
        background = False,
    ):
        events.append("prepare")
        assert bool(prepared.config) == prepared_retry
        await ri._capture_request_runtime(req, verify_named_bytes = True)

    async def slot(_req):
        events.append("slot")
        raise HTTPException(status_code = 418, detail = "slot reached")

    monkeypatch.setattr(ri, "_capture_request_runtime", counted)
    monkeypatch.setattr(ri, "_prepare_named_load", prepare)
    monkeypatch.setattr(ri, "_select_load_slot", slot)
    with ExitStack() as stack:
        prepared = ri._NamedLoadPreparation(stack) if prepared_retry else None
        if prepared is not None:
            prepared.config = object()
        with pytest.raises(HTTPException) as exc:
            asyncio.run(ri.load_model_gated(request, None, "owner", _named_preparation = prepared))
    assert exc.value.status_code == (409 if tamper else 418)
    assert checks == [True]
    assert events == (["prepare"] if tamper else ["prepare", "slot"])
