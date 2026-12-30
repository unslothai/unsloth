# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import inspect
import json
import os
import struct
import sys
import types as _types
from importlib.util import find_spec as _find_spec
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

_loggers_stub = _types.ModuleType("loggers")
_loggers_stub.get_logger = lambda name: __import__("logging").getLogger(name)
sys.modules.setdefault("loggers", _loggers_stub)

_structlog_stub = _types.ModuleType("structlog")
_structlog_stub.get_logger = lambda *a, **k: __import__("logging").getLogger("stub")
sys.modules.setdefault("structlog", _structlog_stub)

# Check sys.modules before find_spec, which raises on a spec-less stub.
if "httpx" not in sys.modules and _find_spec("httpx") is None:
    _httpx_stub = _types.ModuleType("httpx")
    for _exc in (
        "ConnectError",
        "TimeoutException",
        "ReadTimeout",
        "ReadError",
        "RemoteProtocolError",
        "CloseError",
    ):
        setattr(_httpx_stub, _exc, type(_exc, (Exception,), {}))
    _httpx_stub.Timeout = type("T", (), {"__init__": lambda s, *a, **k: None})
    _httpx_stub.Response = type("Response", (), {})
    _httpx_stub.Client = type(
        "C",
        (),
        {
            "__init__": lambda s, **kw: None,
            "__enter__": lambda s: s,
            "__exit__": lambda s, *a: None,
        },
    )
    sys.modules["httpx"] = _httpx_stub

import pytest

from core.inference.llama_cpp import (
    GgufLoadIntent,
    LlamaCppBackend,
    _GPU_OFFLOAD_OVERRIDE_FLAGS,
    _THREAD_OVERRIDE_FLAGS,
    _backfill_usage_from_timings,
    _build_ngram_mod_flags,
    _build_reasoning_budget_flags,
    _canonicalize_spec_mode,
    _extra_args_set_any_flag,
    _extra_args_set_spec_type,
    _is_mtp_model_name,
    _kv_unified_from_args,
    _TARGET_KV_EXCLUDES_NEXTN_ARCHS,
    _arch_has_fast_mla_mtp,
    _mla_mtp_auto_enabled,
    _swa_full_from_args_or_env,
)
from core.inference import llama_cpp as mod
import subprocess as _subprocess


def _matches(backend: LlamaCppBackend, **kwargs) -> bool:
    return backend.adopt_load_intent_if_matched(GgufLoadIntent(**kwargs))


def _matches_mtp(
    *args,
    cache_type_kv = None,
    chat_template_override = None,
    extra_args = None,
    gguf_path = None,
    hf_variant = "Q4_K_M",
    is_vision = False,
    model_identifier = "unsloth/Qwen3.6-27B-MTP-GGUF",
    n_ctx = 8192,
    speculative_type = None,
    **kwargs,
):
    return _matches(
        *args,
        cache_type_kv = cache_type_kv,
        chat_template_override = chat_template_override,
        extra_args = extra_args,
        gguf_path = gguf_path,
        hf_variant = hf_variant,
        is_vision = is_vision,
        model_identifier = model_identifier,
        n_ctx = n_ctx,
        speculative_type = speculative_type,
        **kwargs,
    )


_GGUF_MAGIC = 0x46554747
_VTYPE_STRING = 8
_VTYPE_UINT32 = 4


def _enc_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _enc_kv_string(key: str, value: str) -> bytes:
    return _enc_string(key) + struct.pack("<I", _VTYPE_STRING) + _enc_string(value)


def _enc_kv_uint32(key: str, value: int) -> bytes:
    return _enc_string(key) + struct.pack("<I", _VTYPE_UINT32) + struct.pack("<I", value)


def _write_minimal_gguf(
    path: Path,
    *,
    arch: str,
    nextn: int | None,
    extra_uint32: dict[str, int] | None = None,
    nextn_first: bool = False,
) -> Path:
    extra_uint32 = dict(extra_uint32 or {})
    arch_entry = _enc_kv_string("general.architecture", arch)
    nextn_entry = (
        _enc_kv_uint32(f"{arch}.nextn_predict_layers", nextn) if nextn is not None else b""
    )
    body = nextn_entry + arch_entry if nextn_first else arch_entry + nextn_entry
    kv_count = 1 + int(nextn is not None)
    for k, v in extra_uint32.items():
        body += _enc_kv_uint32(k, v)
        kv_count += 1
    header = struct.pack("<IIQQ", _GGUF_MAGIC, 3, 0, kv_count)
    path.write_bytes(header + body)
    return path


@pytest.mark.parametrize(
    "identifier",
    [
        "unsloth/Qwen3.6-27B-MTP-GGUF",
        "unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
        "unsloth/qwen3.6-27b-mtp-gguf",
        "unsloth/Qwen3.6-27B-Mtp-GGUF",
        "unsloth/Qwen3.6-27B-MTP-GGUF:UD-Q4_K_XL",
    ],
)
def test_is_mtp_model_name_detects_marker_in_identifier(identifier):
    assert _is_mtp_model_name(identifier) is True


@pytest.mark.parametrize(
    "identifier",
    [
        "unsloth/Qwen3-27B-GGUF",
        "unsloth/Llama-3.1-8B-Instruct-GGUF",
        "google/gemma-3-4b-it",
        "mtp-research/foo",
        "MTPower/bar",
    ],
)
def test_is_mtp_model_name_does_not_overmatch(identifier):
    assert _is_mtp_model_name(identifier) is False


def test_is_mtp_model_name_handles_none():
    assert _is_mtp_model_name(None) is False
    assert _is_mtp_model_name(None, None) is False
    assert _is_mtp_model_name("", "") is False


@pytest.mark.parametrize("flag", ["--swa-full", "--swa_full"])
def test_swa_full_detects_llama_cpp_long_flag_spellings(flag):
    assert _swa_full_from_args_or_env([flag], {}) is True


@pytest.mark.parametrize("value", ["on", "enabled", "true", "1"])
def test_swa_full_detects_llama_cpp_env_truth_values(value):
    assert _swa_full_from_args_or_env([], {"LLAMA_ARG_SWA_FULL": value}) is True


@pytest.mark.parametrize("value", ["", "off", "yes", "TRUE", " true ", "0"])
def test_swa_full_rejects_values_llama_cpp_treats_as_false(value):
    assert _swa_full_from_args_or_env([], {"LLAMA_ARG_SWA_FULL": value}) is False


def test_swa_full_cli_wins_when_env_is_false():
    assert _swa_full_from_args_or_env(["--swa-full"], {"LLAMA_ARG_SWA_FULL": "0"}) is True


@pytest.mark.parametrize("flag", ["--kv-unified", "--kv_unified", "-kvu"])
def test_kv_unified_detects_enable_aliases(flag):
    assert _kv_unified_from_args([flag]) is True


@pytest.mark.parametrize("flag", ["--no-kv-unified", "--no_kv_unified", "-no-kvu"])
def test_kv_unified_detects_disable_aliases(flag):
    assert _kv_unified_from_args(["--kv-unified", flag]) is False


def test_kv_unified_uses_environment_before_cli():
    assert _kv_unified_from_args([], env = {"LLAMA_ARG_KV_UNIFIED": "true"}) is True
    assert _kv_unified_from_args([], default = True, env = {"LLAMA_ARG_KV_UNIFIED": "false"}) is True
    assert _kv_unified_from_args(["--kv-unified"], env = {"LLAMA_ARG_KV_UNIFIED": "false"}) is True


def test_is_mtp_model_name_detects_marker_in_filename(tmp_path):
    gguf = tmp_path / "Qwen3.6-27B-MTP-Q4_K_M.gguf"
    gguf.write_bytes(b"")
    assert _is_mtp_model_name("local-model", str(gguf)) is True


def test_is_mtp_model_name_filename_case_insensitive(tmp_path):
    gguf = tmp_path / "qwen3.6-35b-a3b-mtp-q4_k_m.gguf"
    gguf.write_bytes(b"")
    assert _is_mtp_model_name(None, str(gguf)) is True


def test_is_mtp_model_name_ignores_non_mtp_filename(tmp_path):
    gguf = tmp_path / "Qwen3.6-27B-Q4_K_M.gguf"
    gguf.write_bytes(b"")
    assert _is_mtp_model_name("local-model", str(gguf)) is False


class _FakeProcess:
    def terminate(self):
        pass

    def wait(self, timeout = None):
        return 0

    def kill(self):
        pass

    def poll(self):
        return 0


def _mtp_backend(**overrides):
    backend = LlamaCppBackend()
    backend._process = _FakeProcess()
    backend._healthy = True
    backend._model_identifier = "unsloth/Qwen3.6-27B-MTP-GGUF"
    backend._hf_variant = "Q4_K_M"
    backend._requested_n_ctx = 8192
    backend._cache_type_kv = None
    backend._speculative_type = "draft-mtp"
    backend._requested_spec_mode = "auto"
    backend._chat_template_override = None
    backend._is_vision = False
    backend._extra_args = None
    backend._extra_args_source = None
    backend._gguf_path = None
    for key, value in overrides.items():
        setattr(backend, key, value)
    return backend


def _ngram_mod_backend(
    *args,
    _spec_draft_n_max = None,
    _speculative_type = "ngram-mod",
    **kwargs,
):
    return _mtp_backend(
        *args, _spec_draft_n_max = _spec_draft_n_max, _speculative_type = _speculative_type, **kwargs
    )


def _mtp_backend_default(
    *args,
    _speculative_type = "default",
    **kwargs,
):
    return _mtp_backend(*args, _speculative_type = _speculative_type, **kwargs)


def test_already_in_target_state_matches_when_request_omits_spec_for_mtp_model():
    backend = _mtp_backend()
    assert _matches_mtp(backend) is True


def test_already_in_target_state_matches_when_request_uses_default_for_mtp_model():
    backend = _mtp_backend()
    assert _matches_mtp(backend, speculative_type = "default") is True


def test_already_in_target_state_auto_request_matches_auto_backend_for_non_mtp_model():
    # The short-circuit compares requested intent, not the resolved emission.
    backend = _mtp_backend_default(_model_identifier = "unsloth/Qwen3.6-27B-GGUF")
    assert _matches_mtp(backend, model_identifier = "unsloth/Qwen3.6-27B-GGUF") is True


def test_forced_dspark_without_a_sidecar_stops_reloading():
    """drafter_not_found with an absent sidecar is permanent, so reloading would repeat on every Apply."""
    backend = _mtp_backend_default(
        _model_identifier = "unsloth/Qwen3-7B-GGUF",
        _requested_spec_mode = "dspark",
        _spec_fallback_reason = "drafter_not_found",
        _spec_drafter_kind = "dspark",
        _dspark_sidecar_absent = True,
    )
    assert (
        _matches_mtp(
            backend,
            model_identifier = "unsloth/Qwen3-7B-GGUF",
            speculative_type = "dspark",
        )
        is True
    )


def test_forced_dspark_retries_when_the_fetch_failed_rather_than_the_repo():
    """The repo publishes a sidecar but the download failed, so the next Apply must retry."""
    backend = _mtp_backend_default(
        _model_identifier = "unsloth/DeepSeek-V4-Flash-0731-GGUF",
        _requested_spec_mode = "dspark",
        _spec_fallback_reason = "drafter_not_found",
        _spec_drafter_kind = "dspark",
        _dspark_sidecar_absent = False,
    )
    assert (
        _matches_mtp(
            backend,
            model_identifier = "unsloth/DeepSeek-V4-Flash-0731-GGUF",
            speculative_type = "dspark",
        )
        is False
    )


def test_mtp_without_a_drafter_still_reloads_to_retry_the_fetch():
    backend = _mtp_backend_default(
        _model_identifier = "unsloth/gemma-4-12b-it-GGUF",
        _requested_spec_mode = "mtp",
        _spec_fallback_reason = "drafter_not_found",
        _spec_drafter_kind = "mtp",
    )
    assert (
        _matches_mtp(
            backend,
            model_identifier = "unsloth/gemma-4-12b-it-GGUF",
            speculative_type = "mtp",
        )
        is False
    )


def test_auto_resolved_dspark_reuses_its_server_instead_of_reloading(tmp_path):
    """Auto stays "auto" while the DSpark sidecar sits in the drafter field; the MTP field is None."""
    sidecar = tmp_path / "dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    backend = _mtp_backend(
        _model_identifier = "unsloth/DeepSeek-V4-Flash-0731-GGUF",
        _speculative_type = "draft-dspark",
        _mtp_draft_path = str(sidecar),
    )
    assert (
        _matches_mtp(
            backend,
            model_identifier = "unsloth/DeepSeek-V4-Flash-0731-GGUF",
            dspark_draft_path = str(sidecar),
            compare_mtp_draft = True,
        )
        is True
    )


def test_already_in_target_state_explicit_off_still_mismatches_mtp_backend():
    backend = _mtp_backend()
    assert _matches_mtp(backend, speculative_type = "off") is False


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--spec-type", "none"],
        ["--spec-type", "ngram-mod"],
        ["--spec-type", "draft-mtp"],
        ["--spec-type=none"],
        ["--top-k", "20", "--spec-type", "ngram-simple", "--seed", "42"],
        ["--spec-default"],
    ],
)
def test_extra_args_set_spec_type_detects_user_override(extra_args):
    assert _extra_args_set_spec_type(extra_args) is True


@pytest.mark.parametrize(
    "extra_args",
    [
        None,
        [],
        ["--spec-draft-n-max", "4"],
        ["--spec-ngram-mod-n-match", "32"],
        ["--draft-max", "32"],
        ["--top-k", "20", "--seed", "42"],
    ],
)
def test_extra_args_set_spec_type_passes_on_non_spec_type_args(extra_args):
    assert _extra_args_set_spec_type(extra_args) is False


@pytest.mark.parametrize(
    "extra_args",
    [
        ["-ngl", "12"],
        ["--gpu-layers", "12"],
        ["--n-gpu-layers=12"],
        ["-fit", "off"],
        ["--fit=off"],
    ],
)
def test_extra_args_detect_gpu_offload_overrides(extra_args):
    assert _extra_args_set_any_flag(extra_args, _GPU_OFFLOAD_OVERRIDE_FLAGS) is True


@pytest.mark.parametrize("extra_args", [["-t", "8"], ["--threads=8"]])
def test_extra_args_detect_thread_overrides(extra_args):
    assert _extra_args_set_any_flag(extra_args, _THREAD_OVERRIDE_FLAGS) is True


def test_windows_full_offload_flags_use_current_llama_server_args():
    src = inspect.getsource(LlamaCppBackend.load_model)
    stale_checkpoint_flag = "--checkpoint-" + "every-n-tokens"
    assert '"--cache-ram"' in src
    assert '"--no-cache-prompt"' not in src
    assert stale_checkpoint_flag not in src


# Never inject --no-cache-prompt (it kills prefix reuse); detecting or honouring it is fine.
_NO_CACHE_PROMPT_FLAG = "--no-cache-prompt"
_LIST_MUTATORS = frozenset({"append", "extend", "insert"})


def _has_flag_literal(node: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Constant) and n.value == _NO_CACHE_PROMPT_FLAG for n in ast.walk(node)
    )


def _no_cache_prompt_injections(source: str, filename: str) -> list[tuple[str, int]]:
    hits: list[tuple[str, int]] = []
    for node in ast.walk(ast.parse(source, filename = filename)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _LIST_MUTATORS
            and any(_has_flag_literal(a) for a in node.args)
        ) or (
            isinstance(node, ast.AugAssign)
            and isinstance(node.op, ast.Add)
            and _has_flag_literal(node.value)
        ):
            hits.append((filename, node.lineno))
    return hits


def test_unsloth_never_injects_no_cache_prompt_into_any_command():
    root = Path(_BACKEND_DIR)
    files = [p for p in root.rglob("*.py") if "tests" not in p.relative_to(root).parts]
    violations: list[tuple[str, int]] = []
    for path in files:
        try:
            source = path.read_text(encoding = "utf-8")
            # Either half of the flag stays in the text if split over two literals; parsing is slow.
            if _NO_CACHE_PROMPT_FLAG[:8] in source or _NO_CACHE_PROMPT_FLAG[8:] in source:
                violations += _no_cache_prompt_injections(source, str(path))
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
    assert files, "no backend source files were scanned"
    assert violations == [], (
        "Unsloth must never add --no-cache-prompt to a llama-server command "
        "(it disables prompt-prefix reuse); detecting or honouring a user-supplied "
        f"one is fine. Offending sites: {violations}"
    )


def test_load_model_sets_threads_once():
    src = inspect.getsource(LlamaCppBackend.load_model)
    assert src.count('cmd.extend(["--threads", str(') == 1


def test_llama_cpp_annotations_stay_python39_safe():
    src = inspect.getsource(LlamaCppBackend.generate_chat_completion)
    helper_src = inspect.getsource(_extra_args_set_any_flag)
    assert "Generator[str | dict" not in src
    assert "set[str] | frozenset[str]" not in helper_src


def test_already_in_target_state_user_spec_type_override_matches_clean_backend():
    backend = _mtp_backend(
        _speculative_type = None,
        _requested_spec_mode = None,
        _extra_args = ["--spec-type", "none"],
    )
    assert _matches_mtp(backend, extra_args = ["--spec-type", "none"]) is True


def test_already_in_target_state_local_file_mtp_match(tmp_path):
    gguf = tmp_path / "Qwen3.6-35B-A3B-MTP-Q4_K_M.gguf"
    gguf.write_bytes(b"")
    backend = _mtp_backend(
        _model_identifier = "local-qwen-mtp",
        _gguf_path = str(gguf),
        _hf_variant = None,
    )
    assert (
        _matches_mtp(
            backend,
            gguf_path = str(gguf),
            model_identifier = "local-qwen-mtp",
            hf_variant = None,
        )
        is True
    )


def test_already_in_target_state_vision_mtp_match():
    backend = _mtp_backend(_is_vision = True)
    assert _matches_mtp(backend, is_vision = True) is True


def test_already_in_target_state_vision_mtp_default_matches():
    backend = _mtp_backend(_is_vision = True)
    assert _matches_mtp(backend, speculative_type = "default", is_vision = True) is True


def test_already_in_target_state_vision_off_matches_vision_backend():
    # Vision loads drop speculative decoding at the route level (req -> "off").
    backend = _mtp_backend(
        _model_identifier = "unsloth/Qwen3-VL-4B-Instruct-GGUF",
        _is_vision = True,
        _speculative_type = None,
        _requested_spec_mode = "off",
    )
    assert (
        _matches_mtp(
            backend,
            model_identifier = "unsloth/Qwen3-VL-4B-Instruct-GGUF",
            speculative_type = "off",
            is_vision = True,
        )
        is True
    )


@pytest.mark.parametrize(
    "arch, nextn",
    [
        ("qwen35", 1),
        ("qwen35moe", 1),
        ("qwen3moe", 2),
        ("hypothetical_future_arch", 4),
    ],
)
def test_read_gguf_metadata_captures_nextn_predict_layers(tmp_path, arch, nextn):
    gguf = _write_minimal_gguf(
        tmp_path / "model.gguf",
        arch = arch,
        nextn = nextn,
        extra_uint32 = {f"{arch}.block_count": 4},
    )
    backend = LlamaCppBackend()
    backend._read_gguf_metadata(str(gguf))
    assert backend._nextn_predict_layers == nextn


def test_read_gguf_metadata_captures_nextn_before_architecture(tmp_path):
    gguf = _write_minimal_gguf(
        tmp_path / "reversed.gguf",
        arch = "qwen35",
        nextn = 1,
        nextn_first = True,
    )
    backend = LlamaCppBackend()
    backend._read_gguf_metadata(str(gguf))
    assert backend._architecture == "qwen35"
    assert backend._nextn_predict_layers == 1


def test_read_gguf_metadata_leaves_nextn_unset_for_non_mtp_arch(tmp_path):
    gguf = _write_minimal_gguf(
        tmp_path / "model.gguf",
        arch = "qwen3",
        nextn = None,
        extra_uint32 = {"qwen3.block_count": 4},
    )
    backend = LlamaCppBackend()
    backend._read_gguf_metadata(str(gguf))
    assert backend._nextn_predict_layers is None


def test_read_gguf_metadata_zero_nextn_is_falsy(tmp_path):
    gguf = _write_minimal_gguf(
        tmp_path / "model.gguf",
        arch = "qwen35",
        nextn = 0,
        extra_uint32 = {"qwen35.block_count": 4},
    )
    backend = LlamaCppBackend()
    backend._read_gguf_metadata(str(gguf))
    assert backend._nextn_predict_layers == 0
    assert bool(backend._nextn_predict_layers) is False


def test_unload_resets_nextn_predict_layers():
    backend = LlamaCppBackend()
    backend._nextn_predict_layers = 1
    backend.unload_model()
    assert backend._nextn_predict_layers is None


def _make_fake_llama_server(path: Path, help_text: str) -> Path:
    path.write_text(f"#!/usr/bin/env bash\ncat <<'EOF'\n{help_text}\nEOF\n")
    path.chmod(0o755)
    return path


# Fixed whole second so revisions differ only in sub-second mtime.
_FIXED_MTIME_SECOND = 1_700_000_000


def _pin_mtime(path: Path, *, nanos: int) -> Path:
    stamp = _FIXED_MTIME_SECOND * 1_000_000_000 + nanos
    os.utime(path, ns = (stamp, stamp))
    return path


_NEEDS_BASH = pytest.mark.skipif(
    sys.platform == "win32",
    reason = "fake llama-server is a bash stub; Windows has no direct executor",
)


def _clear_caps_cache():
    with LlamaCppBackend._capability_cache_lock:
        LlamaCppBackend._capability_cache.clear()
        LlamaCppBackend._capability_retry_after.clear()
        LlamaCppBackend._reasoning_budget_value_cache.clear()


@_NEEDS_BASH
def test_probe_server_capabilities_detects_draft_mtp(tmp_path):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type none,draft-simple,draft-eagle3,draft-mtp,"
        "ngram-simple,ngram-map-k,ngram-map-k4v,ngram-mod,ngram-cache",
    )
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["found"] is True
    assert caps["mtp_token"] == "draft-mtp"
    assert caps["supports_mtp"] is True


@_NEEDS_BASH
def test_probe_server_capabilities_detects_dspark(tmp_path):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type none,draft-mtp,draft-dspark,ngram-mod",
    )
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["supports_dspark"] is True


_DFLASH_SPEC_HELP = "--spec-type none,draft-mtp,draft-dflash,ngram-mod"
# Same length as the DFlash help so only sub-second mtime differs.
_PRE_DFLASH_SPEC_HELP = "--spec-type none,draft-mtp,ngram-mod".ljust(len(_DFLASH_SPEC_HELP))


@_NEEDS_BASH
def test_probe_server_capabilities_rereads_a_binary_replaced_in_the_same_second(tmp_path):
    """An in-place update within the same second must not get the old build's cached capabilities."""
    binary = _make_fake_llama_server(tmp_path / "llama-server", _PRE_DFLASH_SPEC_HELP)
    _pin_mtime(binary, nanos = 100_000)
    _clear_caps_cache()
    assert LlamaCppBackend.probe_server_capabilities(str(binary))["supports_dflash"] is False

    before = binary.stat().st_size
    _make_fake_llama_server(binary, _DFLASH_SPEC_HELP)
    _pin_mtime(binary, nanos = 900_000)
    assert binary.stat().st_size == before
    assert LlamaCppBackend.probe_server_capabilities(str(binary))["supports_dflash"] is True


@_NEEDS_BASH
def test_probe_server_capabilities_gates_known_broken_dspark_prebuilt(tmp_path, monkeypatch):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type none,draft-mtp,draft-dspark,ngram-mod",
    )
    monkeypatch.setattr(
        "utils.llama_cpp_freshness.read_install_marker",
        lambda _binary: {"release_tag": "b10265-mix-89aa77b"},
    )
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["supports_dspark"] is False
    assert caps["supports_mtp"] is True


def test_dspark_release_gate_covers_the_whole_broken_window():
    """Prebuilts from the llama.cpp#26531 regression until its #26577 fix abort on DSpark load."""
    broken = LlamaCppBackend._dspark_release_is_broken
    assert broken("b10259-mix-abc1234") and broken("b10268-mix-abc1234")
    assert not broken("b10258-mix-abc1234")
    assert not broken("b10269-mix-abc1234")
    assert not broken(None) and not broken("")


@_NEEDS_BASH
def test_probe_server_capabilities_uses_binary_library_env(tmp_path, monkeypatch):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type none,mtp,ngram-simple\n",
    )
    captured = {}

    monkeypatch.setattr(
        "core.inference.llama_cpp.child_env_without_native_path_secret",
        lambda: {
            "LD_LIBRARY_PATH": "/already-there",
            "DYLD_LIBRARY_PATH": "/already-inherited",
            "LLAMA_ARG_DEVICE": "MTL0",
            "LLAMA_ARG_OVERRIDE_TENSOR": ".*=MTL0",
        },
    )
    monkeypatch.setattr("core.inference.llama_cpp.sys.platform", "darwin")

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env")
        return _types.SimpleNamespace(
            stdout = "--spec-type none,mtp,ngram-simple\n", stderr = "", returncode = 0
        )

    monkeypatch.setattr("core.inference.llama_cpp.subprocess.run", fake_run)

    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))

    assert caps["found"] is True
    assert caps["supports_mtp"] is True
    assert captured["cmd"] == [str(fake), "--help"]
    assert captured["env"] is not None
    assert captured["env"]["GGML_METAL_DEVICES"] == "0"
    assert not any(name.startswith("LLAMA_ARG_") for name in captured["env"])
    # macOS probe needs DYLD_LIBRARY_PATH; dyld ignores LD_LIBRARY_PATH.
    dyld_dirs = captured["env"]["DYLD_LIBRARY_PATH"].split(os.pathsep)
    assert str(fake.parent) in dyld_dirs
    assert "/already-inherited" in dyld_dirs
    assert captured["env"]["LD_LIBRARY_PATH"] == "/already-there"


def _make_vendored_cuda_runtime(tmp_path: Path, runtime_line: str = "cuda13") -> tuple[Path, Path]:
    binary_dir = tmp_path / "llama.cpp" / "build" / "bin"
    binary_dir.mkdir(parents = True)
    marker = binary_dir.parent.parent / "UNSLOTH_PREBUILT_INFO.json"
    marker.write_text(json.dumps({"runtime_line": runtime_line}))

    major = runtime_line.removeprefix("cuda")
    runtime_dir = tmp_path / "ollama" / f"cuda_v{major}"
    runtime_dir.mkdir(parents = True)
    cudart_payload = runtime_dir / f"libcudart.so.{major}.0"
    cublas_payload = runtime_dir / f"libcublas.so.{major}.0"
    cudart_payload.write_bytes(b"")
    cublas_payload.write_bytes(b"")
    (runtime_dir / f"libcudart.so.{major}").symlink_to(cudart_payload.name)
    (runtime_dir / f"libcublas.so.{major}").symlink_to(cublas_payload.name)
    return binary_dir, runtime_dir


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "LD_LIBRARY_PATH is Linux-only")
def test_llama_server_env_appends_vendored_cuda_runtime(tmp_path, monkeypatch):
    import utils.prebuilt.runtime_libs as runtime_libs
    from utils.llama_cpp_freshness import reset_caches

    binary_dir, runtime_dir = _make_vendored_cuda_runtime(tmp_path)
    binary = binary_dir / "llama-server"
    binary.write_bytes(b"")
    python_cuda_dir = tmp_path / "site-packages" / "nvidia" / "cublas" / "lib"
    python_cuda_dir.mkdir(parents = True)

    monkeypatch.setattr(
        "core.inference.llama_cpp.child_env_without_native_path_secret",
        lambda: {"LD_LIBRARY_PATH": "/already-there"},
    )
    monkeypatch.setattr("core.inference.llama_cpp._wsl_system_rocm_lib_dirs", lambda: [])
    monkeypatch.setattr(
        "core.inference.llama_cpp._native_linux_system_rocm_lib_dirs", lambda _binary_dir: []
    )
    monkeypatch.setattr(
        "glob.glob",
        lambda pattern: (
            [str(python_cuda_dir)] if pattern.replace("\\", "/").endswith("nvidia/cu*/lib") else []
        ),
    )

    def _loader_dirs(roots: tuple[tuple[Path, str], ...]) -> list[str]:
        monkeypatch.setattr(runtime_libs, "_VENDORED_CUDA_ROOTS", roots)
        monkeypatch.setattr(runtime_libs, "_loader_already_provides_runtime", lambda _major: False)
        reset_caches()
        env = LlamaCppBackend._llama_server_env_for_binary(str(binary))
        reset_caches()
        return env["LD_LIBRARY_PATH"].split(os.pathsep)

    absent = _loader_dirs(((tmp_path / "nonexistent", "cuda_v{major}"),))
    present = _loader_dirs(((tmp_path / "ollama", "cuda_v{major}"),))

    vendored = str(runtime_dir.resolve())
    assert vendored not in absent
    assert present == [*absent, vendored]
    assert present.index(str(binary_dir.resolve())) < present.index(vendored)
    assert present.index(str(python_cuda_dir)) < present.index(vendored)
    assert present.index("/already-there") < present.index(vendored)


@_NEEDS_BASH
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "LD_LIBRARY_PATH is Linux-only")
def test_llama_server_env_keeps_vendored_runtime_off_a_resolvable_runtime(tmp_path, monkeypatch):
    import utils.prebuilt.runtime_libs as runtime_libs
    from utils.llama_cpp_freshness import reset_caches

    binary_dir, runtime_dir = _make_vendored_cuda_runtime(tmp_path)
    binary = binary_dir / "llama-server"
    binary.write_bytes(b"")
    monkeypatch.setattr(
        "core.inference.llama_cpp.child_env_without_native_path_secret",
        lambda: {"LD_LIBRARY_PATH": "/already-there"},
    )
    monkeypatch.setattr("core.inference.llama_cpp._wsl_system_rocm_lib_dirs", lambda: [])
    monkeypatch.setattr(
        "core.inference.llama_cpp._native_linux_system_rocm_lib_dirs", lambda _binary_dir: []
    )
    monkeypatch.setattr("glob.glob", lambda _pattern: [])
    monkeypatch.setattr(
        runtime_libs, "_VENDORED_CUDA_ROOTS", ((tmp_path / "ollama", "cuda_v{major}"),)
    )
    monkeypatch.setattr(runtime_libs, "_loader_already_provides_runtime", lambda _major: True)

    reset_caches()
    env = LlamaCppBackend._llama_server_env_for_binary(str(binary))
    reset_caches()

    assert str(runtime_dir.resolve()) not in env["LD_LIBRARY_PATH"].split(os.pathsep)


@_NEEDS_BASH
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "LD_LIBRARY_PATH is Linux-only")
def test_llama_server_env_resolves_marker_through_binary_symlink(tmp_path, monkeypatch):
    import utils.prebuilt.runtime_libs as runtime_libs
    from utils.llama_cpp_freshness import reset_caches

    install_bin, runtime_dir = _make_vendored_cuda_runtime(tmp_path)
    target = install_bin / "llama-server"
    target.write_bytes(b"")
    external = tmp_path / "external"
    external.mkdir()
    symlink = external / "llama-server"
    symlink.symlink_to(target)

    monkeypatch.setattr("core.inference.llama_cpp.child_env_without_native_path_secret", dict)
    monkeypatch.setattr("core.inference.llama_cpp._wsl_system_rocm_lib_dirs", lambda: [])
    monkeypatch.setattr(
        "core.inference.llama_cpp._native_linux_system_rocm_lib_dirs", lambda _binary_dir: []
    )
    monkeypatch.setattr("glob.glob", lambda _pattern: [])
    monkeypatch.setattr(
        runtime_libs, "_VENDORED_CUDA_ROOTS", ((tmp_path / "ollama", "cuda_v{major}"),)
    )
    monkeypatch.setattr(runtime_libs, "_loader_already_provides_runtime", lambda _major: False)

    reset_caches()
    env = LlamaCppBackend._llama_server_env_for_binary(str(symlink))
    reset_caches()

    assert str(runtime_dir.resolve()) in env["LD_LIBRARY_PATH"].split(os.pathsep)


@_NEEDS_BASH
def test_probe_server_capabilities_does_not_disable_devices_off_macos(tmp_path, monkeypatch):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type none,mtp,ngram-simple\n",
    )
    captured = {}
    monkeypatch.setattr("core.inference.llama_cpp.child_env_without_native_path_secret", dict)
    monkeypatch.setattr("core.inference.llama_cpp.sys.platform", "linux")

    def fake_run(_cmd, **kwargs):
        captured["env"] = kwargs.get("env")
        return _types.SimpleNamespace(
            stdout = "--spec-type none,mtp,ngram-simple\n", stderr = "", returncode = 0
        )

    monkeypatch.setattr("core.inference.llama_cpp.subprocess.run", fake_run)
    _clear_caps_cache()
    LlamaCppBackend.probe_server_capabilities(str(fake))

    assert "GGML_METAL_DEVICES" not in captured["env"]


@_NEEDS_BASH
def test_probe_server_capabilities_detects_renamed_mtp(tmp_path):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type [none|mtp|ngram-cache|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod]",
    )
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["mtp_token"] == "mtp"
    assert caps["supports_mtp"] is True


@_NEEDS_BASH
def test_probe_server_capabilities_reports_outdated_binary(tmp_path):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type none,ngram-simple,ngram-mod",
    )
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["found"] is True
    assert caps["mtp_token"] is None
    assert caps["supports_mtp"] is False
    assert caps["mtp_probe_inconclusive"] is False


@_NEEDS_BASH
def test_probe_server_capabilities_detects_reasoning_budget_flags(tmp_path):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        # Column 0, as llama-server prints flags.
        "--reasoning-budget N\n--reasoning-budget-message MESSAGE\n",
    )
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["supports_reasoning_budget"] is True
    assert caps["supports_reasoning_budget_message"] is True
    assert caps["reasoning_budget_probe_inconclusive"] is False


@_NEEDS_BASH
def test_probe_server_capabilities_reports_missing_reasoning_budget_flags(tmp_path):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--gpu-layers N\n",
    )
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["supports_reasoning_budget"] is False
    assert caps["supports_reasoning_budget_message"] is False
    assert caps["reasoning_budget_probe_inconclusive"] is False


@_NEEDS_BASH
def test_probe_ignores_indented_flag_references_in_descriptions(tmp_path):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--gpu-layers N\n  --reasoning-budget is unavailable on this legacy build\n",
    )
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["supports_reasoning_budget"] is False


def test_reasoning_budget_capability_gate_allows_defaults_on_old_binary(monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(
            lambda cls, binary = None: {
                "supports_reasoning_budget": False,
                "supports_reasoning_budget_message": False,
                "reasoning_budget_probe_inconclusive": False,
            }
        ),
    )
    caps = LlamaCppBackend.validate_reasoning_budget_capabilities(
        "/old/llama-server",
        extra_args = None,
        reasoning_budget = -1,
        reasoning_budget_message = "",
    )
    assert caps["supports_reasoning_budget"] is False
    assert _build_reasoning_budget_flags(caps, -1, "") == []


def test_reasoning_budget_command_flags_follow_capabilities():
    caps = {
        "supports_reasoning_budget": True,
        "supports_reasoning_budget_message": True,
    }
    assert _build_reasoning_budget_flags(caps, -1, "") == []
    assert _build_reasoning_budget_flags(caps, 64, "  PAD  ") == [
        "--reasoning-budget",
        "64",
        "--reasoning-budget-message",
        "  PAD  ",
    ]


@_NEEDS_BASH
def test_reasoning_budget_capability_gate_rejects_legacy_positive_range(tmp_path, monkeypatch):
    fake = tmp_path / "llama-server"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == "--reasoning-budget" && "$2" != "0" && "$2" != "-1" ]]; then\n'
        "  exit 1\n"
        "fi\n"
        "printf '%s\\n' '--reasoning-budget N' '--reasoning-budget-message TEXT'\n"
    )
    fake.chmod(0o755)
    _clear_caps_cache()

    with pytest.raises(ValueError, match = "does not accept positive reasoning budgets"):
        LlamaCppBackend.validate_reasoning_budget_capabilities(
            str(fake),
            extra_args = None,
            reasoning_budget = 512,
            reasoning_budget_message = "",
        )
    with pytest.raises(ValueError, match = "does not accept positive reasoning budgets"):
        LlamaCppBackend.validate_reasoning_budget_capabilities(
            str(fake),
            extra_args = ["--reasoning-budget", "512"],
            reasoning_budget = -1,
            reasoning_budget_message = "",
        )
    # The env default does not gate: no Studio control clears it, llama-server validates it.
    monkeypatch.setenv("LLAMA_ARG_THINK_BUDGET", "512")
    LlamaCppBackend.validate_reasoning_budget_capabilities(
        str(fake),
        extra_args = None,
        reasoning_budget = -1,
        reasoning_budget_message = "",
    )
    monkeypatch.delenv("LLAMA_ARG_THINK_BUDGET")
    LlamaCppBackend.validate_reasoning_budget_capabilities(
        str(fake),
        extra_args = None,
        reasoning_budget = 0,
        reasoning_budget_message = "",
    )


@pytest.mark.parametrize(
    "kwargs,missing_flag",
    [
        ({"reasoning_budget": 64}, "--reasoning-budget"),
        ({"reasoning_budget_message": "Conclude"}, "--reasoning-budget-message"),
        (
            {"extra_args": ["--reasoning-budget", "-1"]},
            "--reasoning-budget",
        ),
    ],
)
def test_reasoning_budget_capability_gate_rejects_explicit_old_binary(
    monkeypatch, kwargs, missing_flag
):
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(
            lambda cls, binary = None: {
                "supports_reasoning_budget": False,
                "supports_reasoning_budget_message": False,
                "reasoning_budget_probe_inconclusive": False,
            }
        ),
    )
    request = {
        "extra_args": None,
        "reasoning_budget": -1,
        "reasoning_budget_message": "",
        **kwargs,
    }
    with pytest.raises(ValueError, match = missing_flag):
        LlamaCppBackend.validate_reasoning_budget_capabilities("/old/llama-server", **request)


def test_reasoning_budget_capability_gate_ignores_env_on_unprobeable_binary(monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(
            lambda cls, binary = None: {
                "supports_reasoning_budget": False,
                "supports_reasoning_budget_message": False,
                "reasoning_budget_probe_inconclusive": True,
            }
        ),
    )
    monkeypatch.setenv("LLAMA_ARG_THINK_BUDGET", "512")
    monkeypatch.setenv("LLAMA_ARG_THINK_BUDGET_MESSAGE", "Wrap up.")
    LlamaCppBackend.validate_reasoning_budget_capabilities(
        "/custom/llama-server",
        extra_args = None,
        reasoning_budget = -1,
        reasoning_budget_message = "",
    )


def test_positive_budget_probe_drops_inherited_llama_env(monkeypatch):
    """llama-server reads LLAMA_ARG_* before argv, so a stale value would look like binary rejection."""
    import core.inference.llama_cpp as llama_cpp_module

    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(
            lambda cls, binary = None: {
                "supports_reasoning_budget": True,
                "supports_reasoning_budget_message": True,
            }
        ),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_llama_server_env_for_binary",
        staticmethod(
            lambda binary: {
                "PATH": "/usr/bin",
                "LLAMA_ARG_PORT": "junk",
                "LLAMA_ARG_THINK_BUDGET": "512",
            }
        ),
    )
    seen = {}

    def _run(cmd, **kwargs):
        seen["env"] = dict(kwargs["env"])
        return _types.SimpleNamespace(returncode = 0, stdout = "", stderr = "")

    monkeypatch.setattr(llama_cpp_module.subprocess, "run", _run)
    caps = LlamaCppBackend.validate_reasoning_budget_capabilities(
        "/custom/llama-server",
        extra_args = None,
        reasoning_budget = 512,
        reasoning_budget_message = "",
    )
    assert caps["supports_reasoning_budget_value:512"] is True
    assert not [name for name in seen["env"] if name.startswith("LLAMA_ARG_")]
    assert seen["env"]["PATH"] == "/usr/bin"


def test_reasoning_budget_capability_gate_rejects_inconclusive_probe(monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(
            lambda cls, binary = None: {
                "supports_reasoning_budget": False,
                "supports_reasoning_budget_message": False,
                "reasoning_budget_probe_inconclusive": True,
            }
        ),
    )
    with pytest.raises(ValueError, match = "could not verify"):
        LlamaCppBackend.validate_reasoning_budget_capabilities(
            "/custom/llama-server",
            extra_args = None,
            reasoning_budget = 64,
            reasoning_budget_message = "",
        )


def test_explicit_reasoning_budget_rejects_local_diffusion_before_kill(tmp_path, monkeypatch):
    gguf = tmp_path / "diffusion.gguf"
    gguf.write_bytes(b"GGUF")
    backend = LlamaCppBackend()
    monkeypatch.setattr(backend, "_find_llama_server_binary", lambda *args, **kwargs: "/fake")
    monkeypatch.setattr(backend, "_gguf_path_is_diffusion", lambda *args, **kwargs: True)
    monkeypatch.setattr(backend, "_kill_process", lambda: pytest.fail("killed before rejection"))

    with pytest.raises(ValueError, match = "DiffusionGemma"):
        backend.load_model(
            GgufLoadIntent(
                gguf_path = str(gguf),
                model_identifier = "owner/DiffusionGemma-GGUF",
                reasoning_budget = 64,
            )
        )


@_NEEDS_BASH
def test_probe_server_capabilities_reads_mtp_from_multiline_help(tmp_path):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type TYPE\n"
        "                                        speculative decoding type\n"
        "                                        (none,draft-simple,draft-mtp,ngram-mod)\n",
    )
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["mtp_token"] == "draft-mtp"
    assert caps["supports_mtp"] is True
    assert caps["mtp_probe_inconclusive"] is False


@_NEEDS_BASH
def test_probe_server_capabilities_empty_help_fails_open(tmp_path):
    fake = tmp_path / "llama-server"
    fake.write_text("#!/usr/bin/env bash\nexit 0\n")
    fake.chmod(0o755)
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["found"] is True
    assert caps["mtp_token"] is None
    assert caps["supports_mtp"] is False
    assert caps["mtp_probe_inconclusive"] is True


@_NEEDS_BASH
def test_probe_server_capabilities_no_spec_type_is_definitive(tmp_path):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--gpu-layers N\n  GPU layers to offload\n",
    )
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["found"] is True
    assert caps["mtp_token"] is None
    assert caps["supports_mtp"] is False
    assert caps["mtp_probe_inconclusive"] is False


@_NEEDS_BASH
def test_probe_server_capabilities_failed_help_with_output_is_inconclusive(tmp_path):
    fake = tmp_path / "llama-server"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = "--help" ]; then\n'
        "  echo 'illegal instruction'\n"
        "  exit 1\n"
        "fi\n"
    )
    fake.chmod(0o755)
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["found"] is True
    assert caps["supports_mtp"] is False
    assert caps["mtp_probe_inconclusive"] is True


@_NEEDS_BASH
def test_probe_server_capabilities_crash_on_help_fails_open(tmp_path):
    fake = tmp_path / "llama-server"
    fake.write_text("#!/usr/bin/env bash\nkill -SEGV $$\n")
    fake.chmod(0o755)
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["found"] is True
    assert caps["mtp_token"] is None
    assert caps["supports_mtp"] is False
    assert caps["mtp_probe_inconclusive"] is True


def test_mtp_token_from_spec_help_prefers_draft_mtp():
    assert (
        LlamaCppBackend._mtp_token_from_spec_help("--spec-type none,draft-mtp,mtp,ngram-mod")
        == "draft-mtp"
    )
    assert LlamaCppBackend._mtp_token_from_spec_help("--spec-type [none|mtp|ngram-cache]") == "mtp"
    assert LlamaCppBackend._mtp_token_from_spec_help("--spec-type none,ngram-mod") is None
    assert LlamaCppBackend._mtp_token_from_spec_help("prompt cache") is None


def test_probe_server_capabilities_handles_missing_binary():
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities("/no/such/llama-server")
    assert caps["found"] is False
    assert caps["supports_mtp"] is False
    assert caps["mtp_probe_inconclusive"] is True
    assert caps["supports_cache_ram"] is False
    assert caps["supports_ctx_checkpoints"] is False
    assert caps["supports_no_cache_prompt"] is False


_POST_RENAME_HELP = """\
--spec-draft-n-max N                    number of tokens to draft for speculative decoding (default: 16)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MAX)
--spec-draft-n-min N                    minimum number of draft tokens to use for speculative decoding (default: 0)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MIN)
--spec-draft-p-min, --draft-p-min P     minimum speculative decoding probability (greedy) (default: 0.75)
                                        (env: LLAMA_ARG_SPEC_DRAFT_P_MIN)
--spec-ngram-mod-n-min N                minimum number of ngram tokens (default: 48)
--spec-ngram-mod-n-max N                maximum number of ngram tokens (default: 64)
--spec-ngram-mod-n-match N              ngram-mod lookup length (default: 24)
--spec-type none,draft-simple,draft-mtp,ngram-mod                                        comma-separated list of types of speculative decoding to use
                                        (env: LLAMA_ARG_SPEC_TYPE)
--draft, --draft-n, --draft-max N       the argument has been removed. use --spec-draft-n-max or --spec-ngram-mod-n-max
                                        (env: LLAMA_ARG_DRAFT_MAX)
--draft-min, --draft-n-min N            the argument has been removed. use --spec-draft-n-min or --spec-ngram-mod-n-min
                                        (env: LLAMA_ARG_DRAFT_MIN)
--spec-ngram-size-n N                   the argument has been removed. use the respective --spec-ngram-*-size-n or --spec-ngram-mod-n-match
"""

_LEGACY_HELP = """\
--draft, --draft-n, --draft-max N       number of tokens to draft for speculative decoding (default: 8)
                                        (env: LLAMA_ARG_DRAFT_MAX)
--draft-min, --draft-n-min N            minimum number of draft tokens to use for speculative decoding (default: 0)
                                        (env: LLAMA_ARG_DRAFT_MIN)
--spec-ngram-size-n N                   ngram lookup length (default: 24)
--spec-type none,ngram-mod,ngram-simple                                        comma-separated list of types of speculative decoding to use
"""

_CACHE_FLAGS_HELP = """\
--cache-ram N                           store prompt cache in RAM (default: 0)
--ctx-checkpoints N                     number of context checkpoints (default: 0)
--no-cache-prompt                       do not reuse prompt cache
"""


@_NEEDS_BASH
def test_probe_detects_post_rename_ngram_mod_flavor(tmp_path):
    fake = _make_fake_llama_server(tmp_path / "llama-server", _POST_RENAME_HELP)
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["found"] is True
    assert caps["ngram_mod_flavor"] == "new"
    assert caps["supports_ngram_mod"] is True
    assert caps["spec_draft_n_max_flag"] == "--spec-draft-n-max"
    # A pass-through --spec-type runs at this depth; the Hybrid Mamba rollback scales by it.
    assert caps["spec_draft_n_max_default"] == 16


@_NEEDS_BASH
def test_probe_detects_legacy_ngram_mod_flavor(tmp_path):
    fake = _make_fake_llama_server(tmp_path / "llama-server", _LEGACY_HELP)
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["found"] is True
    assert caps["ngram_mod_flavor"] == "legacy"
    assert caps["supports_ngram_mod"] is True
    assert caps["spec_draft_n_max_flag"] == "--draft-max"


@_NEEDS_BASH
def test_probe_ignores_removal_stub_descriptions(tmp_path):
    fake = _make_fake_llama_server(tmp_path / "llama-server", _POST_RENAME_HELP)
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["ngram_mod_flavor"] == "new"


@_NEEDS_BASH
def test_probe_no_ngram_mod_on_minimal_binary(tmp_path):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type none\n--threads N\n",
    )
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["ngram_mod_flavor"] is None
    assert caps["supports_ngram_mod"] is False


@_NEEDS_BASH
def test_probe_detects_windows_cache_flags(tmp_path):
    fake = _make_fake_llama_server(tmp_path / "llama-server", _CACHE_FLAGS_HELP)
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["supports_cache_ram"] is True
    assert caps["supports_ctx_checkpoints"] is True
    assert caps["supports_no_cache_prompt"] is True


@_NEEDS_BASH
def test_probe_reports_windows_cache_flags_absent_for_older_binary(tmp_path):
    fake = _make_fake_llama_server(tmp_path / "llama-server", "--threads N\n")
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["supports_cache_ram"] is False
    assert caps["supports_ctx_checkpoints"] is False
    assert caps["supports_no_cache_prompt"] is False


@_NEEDS_BASH
def test_probe_detects_slot_save_path(tmp_path):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--slot-save-path PATH  path to save slot kv cache\n--threads N\n",
    )
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["supports_slot_save"] is True


@_NEEDS_BASH
def test_probe_reports_slot_save_absent_for_older_binary(tmp_path):
    fake = _make_fake_llama_server(tmp_path / "llama-server", "--threads N\n")
    _clear_caps_cache()
    caps = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps["supports_slot_save"] is False


def test_build_ngram_mod_flags_new():
    flags = _build_ngram_mod_flags({"ngram_mod_flavor": "new"})
    assert flags == [
        "--spec-ngram-mod-n-match",
        "24",
        "--spec-ngram-mod-n-min",
        "48",
        "--spec-ngram-mod-n-max",
        "64",
    ]


def test_build_ngram_mod_flags_legacy():
    flags = _build_ngram_mod_flags({"ngram_mod_flavor": "legacy"})
    assert flags == ["--spec-ngram-size-n", "24", "--draft-min", "48", "--draft-max", "64"]


def test_build_ngram_mod_flags_legacy_chain_omits_shared_draft_range():
    flags = _build_ngram_mod_flags({"ngram_mod_flavor": "legacy"}, chain_with_mtp = True)
    assert flags == ["--spec-ngram-size-n", "24"]


def test_build_ngram_mod_flags_empty_when_unsupported():
    assert _build_ngram_mod_flags({"ngram_mod_flavor": None}) == []
    assert _build_ngram_mod_flags(None) == []
    assert _build_ngram_mod_flags({}) == []


def test_build_ngram_mod_flags_respects_custom_values():
    flags = _build_ngram_mod_flags({"ngram_mod_flavor": "new"}, n_match = 16, n_min = 24, n_max = 32)
    assert flags == [
        "--spec-ngram-mod-n-match",
        "16",
        "--spec-ngram-mod-n-min",
        "24",
        "--spec-ngram-mod-n-max",
        "32",
    ]


@_NEEDS_BASH
def test_probe_server_capabilities_caches_by_mtime(tmp_path):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type none,ngram-mod",
    )
    _clear_caps_cache()
    caps1 = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps1["supports_mtp"] is False

    import os
    import time

    _make_fake_llama_server(
        fake,
        "--spec-type none,draft-mtp,ngram-mod",
    )
    new_mtime = int(time.time()) + 2
    os.utime(fake, (new_mtime, new_mtime))
    caps2 = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert caps2["mtp_token"] == "draft-mtp"
    assert caps2["supports_mtp"] is True


def _draft_n_max_matches(
    backend,
    requested,
    *,
    speculative_type = None,
):
    return _matches_mtp(backend, speculative_type = speculative_type, spec_draft_n_max = requested)


def test_already_in_target_state_matches_when_draft_n_max_unset():
    assert _draft_n_max_matches(_mtp_backend(_spec_draft_n_max = None), None)


def test_already_in_target_state_clears_explicit_draft_n_max_to_default():
    assert not _draft_n_max_matches(_mtp_backend(_spec_draft_n_max = 4), None)


def test_already_in_target_state_sets_draft_n_max_from_default():
    assert not _draft_n_max_matches(_mtp_backend(_spec_draft_n_max = None), 4)


def test_already_in_target_state_matches_when_draft_n_max_equals_backend():
    assert _draft_n_max_matches(_mtp_backend(_spec_draft_n_max = 4), 4)


def test_mtp_draft_n_max_mismatch_survives_active_runtime_state():
    assert not _draft_n_max_matches(_mtp_backend(_spec_draft_n_max = 4), 8, speculative_type = "mtp")


def test_auto_promoted_mtp_draft_n_max_change_forces_reload():
    assert not _draft_n_max_matches(_mtp_backend(_spec_draft_n_max = 4), 8)


@pytest.mark.parametrize(
    ("saved_draft_n_max", "expected_match"),
    [(8, True), (4, False), (None, False)],
)
def test_mtp_draft_n_max_compares_saved_runtime_fallback_intent(saved_draft_n_max, expected_match):
    backend = _mtp_backend(
        _requested_spec_mode = "mtp",
        _speculative_type = None,
        _spec_draft_n_max = None,
        _spec_fallback_reason = "runtime_error",
        _last_load_intent = GgufLoadIntent(
            model_identifier = "unsloth/Qwen3.6-27B-MTP-GGUF",
            spec_draft_n_max = saved_draft_n_max,
        ),
    )
    assert _draft_n_max_matches(backend, 8, speculative_type = "mtp") is expected_match


def test_mtp_draft_n_max_ignored_when_binary_lacks_mtp():
    backend = _mtp_backend_default(
        _requested_spec_mode = "mtp",
        _spec_draft_n_max = None,
        _spec_fallback_reason = "binary_no_mtp",
    )
    assert _draft_n_max_matches(backend, 8, speculative_type = "mtp")


@pytest.mark.parametrize(
    ("decided_at", "requested", "expected_match"),
    [(2, 1, False), (2, 2, True), (None, 1, False), (1, 1, True)],
)
def test_partial_offload_stand_down_follows_the_draft_depth(decided_at, requested, expected_match):
    # The depth priced the partial placement; unrecorded, it compares to 0 and reloads forever.
    backend = _mtp_backend(
        _requested_spec_mode = "auto",
        _speculative_type = "none",
        _spec_draft_n_max = decided_at,
        _spec_fallback_reason = "mtp_partial_offload",
    )
    assert _draft_n_max_matches(backend, requested) is expected_match


@pytest.mark.parametrize(
    ("decided_at", "requested", "expected_match"),
    [(None, 1, False), (None, None, True), (2, 2, True), (2, 1, False)],
)
def test_gemma_cache_drafter_drop_follows_the_draft_depth(decided_at, requested, expected_match):
    # The depth priced the drafter's reserve against the cache floor, so a new depth must replan.
    backend = _mtp_backend(
        _requested_spec_mode = "auto",
        _speculative_type = None,
        _spec_draft_n_max = decided_at,
        _spec_fallback_reason = "drafter_moe_spill",
        _spec_mtp_dropped_for_cache = True,
    )
    assert _draft_n_max_matches(backend, requested) is expected_match


def test_already_in_target_state_draft_n_max_ignored_when_not_mtp():
    backend = _ngram_mod_backend(_requested_spec_mode = "ngram")
    assert _draft_n_max_matches(backend, 8, speculative_type = "ngram-mod")


# Sub-3B dense models regress with MTP, so load_model uses ngram-mod; reload-skip must match.


def _patch_probe(monkeypatch, ngram_supported):
    fake = {
        "found": True,
        "mtp_token": "draft-mtp",
        "supports_mtp": True,
        "ngram_mod_flavor": "new" if ngram_supported else None,
        "supports_ngram_mod": bool(ngram_supported),
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: fake),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        classmethod(lambda cls: "/fake/llama-server"),
    )


def test_already_in_target_state_sub_3b_falls_back_to_ngram_mod_when_supported(monkeypatch):
    _patch_probe(monkeypatch, ngram_supported = True)
    backend = _ngram_mod_backend(_model_identifier = "unsloth/Qwen3.5-0.8B-MTP-GGUF")
    assert _matches_mtp(backend, model_identifier = "unsloth/Qwen3.5-0.8B-MTP-GGUF") is True


def test_already_in_target_state_sub_3b_falls_back_to_off_when_no_ngram(monkeypatch):
    _patch_probe(monkeypatch, ngram_supported = False)
    backend = _ngram_mod_backend(
        _model_identifier = "unsloth/Qwen3.5-0.8B-MTP-GGUF",
        _speculative_type = None,
    )
    assert _matches_mtp(backend, model_identifier = "unsloth/Qwen3.5-0.8B-MTP-GGUF") is True


def test_already_in_target_state_4b_mtp_request_promotes_as_before(monkeypatch):
    _patch_probe(monkeypatch, ngram_supported = True)
    backend = _ngram_mod_backend(
        _model_identifier = "unsloth/Qwen3.5-4B-MTP-GGUF",
        _speculative_type = "draft-mtp",
    )
    assert _matches_mtp(backend, model_identifier = "unsloth/Qwen3.5-4B-MTP-GGUF") is True


def test_already_in_target_state_2b_falls_back_to_ngram_below_threshold(monkeypatch):
    _patch_probe(monkeypatch, ngram_supported = True)
    backend = _ngram_mod_backend(_model_identifier = "unsloth/Qwen3.5-2B-MTP-GGUF")
    assert _matches_mtp(backend, model_identifier = "unsloth/Qwen3.5-2B-MTP-GGUF") is True


def test_backfill_usage_from_timings_fills_when_completion_tokens_zero():
    out = _backfill_usage_from_timings(
        {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        {"prompt_n": 42, "predicted_n": 128, "predicted_per_second": 100.0},
    )
    assert out["completion_tokens"] == 128
    assert out["prompt_tokens"] == 42
    assert out["total_tokens"] == 170


def test_backfill_usage_from_timings_fills_when_usage_missing():
    out = _backfill_usage_from_timings(
        None,
        {"prompt_n": 42, "predicted_n": 128, "predicted_per_second": 100.0},
    )
    assert out["completion_tokens"] == 128
    assert out["prompt_tokens"] == 42
    assert out["total_tokens"] == 170


def test_backfill_usage_from_timings_preserves_real_usage():
    real = {"prompt_tokens": 50, "completion_tokens": 200, "total_tokens": 250}
    out = _backfill_usage_from_timings(real, {"predicted_n": 999, "prompt_n": 999})
    assert out is real
    assert out["completion_tokens"] == 200


def test_backfill_usage_from_timings_passthrough_when_timings_empty():
    assert _backfill_usage_from_timings(None, None) is None
    assert _backfill_usage_from_timings(None, {}) is None
    usage = {"completion_tokens": 0}
    assert _backfill_usage_from_timings(usage, {"prompt_ms": 5.0}) is usage


@pytest.mark.parametrize(
    "value, expected",
    [
        ("auto", "auto"),
        ("mtp", "mtp"),
        ("dspark", "dspark"),
        ("ngram", "ngram"),
        ("mtp+ngram", "mtp+ngram"),
        ("off", "off"),
        ("ngram-simple", "ngram-simple"),
        ("default", "auto"),
        ("draft-mtp", "mtp"),
        ("draft-dspark", "dspark"),
        ("ngram-mod", "ngram"),
        ("none", "off"),
        ("disable", "off"),
        ("disabled", "off"),
        ("ngram-mod,draft-mtp", "mtp+ngram"),
        ("draft-mtp,ngram-mod", "mtp+ngram"),
        ("draft-mtp,mtp", "mtp"),
        ("ngram-mod,ngram", "ngram"),
        ("  AUTO  ", "auto"),
        ("MTP", "mtp"),
        ("MTP+Ngram", "mtp+ngram"),
        (None, None),
        ("", None),
        ("   ", None),
        (42, None),
        (True, None),
        ("bogus", "auto"),
    ],
)
def test_canonicalize_spec_mode(value, expected):
    assert _canonicalize_spec_mode(value) == expected


def _resolver_backend(
    monkeypatch,
    *,
    ngram_supported = True,
    mtp_token = "draft-mtp",
    mtp_probe_inconclusive = False,
):
    fake = {
        "found": True,
        "mtp_token": mtp_token,
        "supports_mtp": bool(mtp_token),
        "supports_dspark": True,
        "mtp_probe_inconclusive": mtp_probe_inconclusive,
        "ngram_mod_flavor": "new" if ngram_supported else None,
        "supports_ngram_mod": bool(ngram_supported),
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: fake),
    )
    backend = LlamaCppBackend()
    backend._nextn_predict_layers = None
    return backend


def _vulkan_devices(monkeypatch, names):
    rows = [
        {"index": i, "name": n, "is_igpu": "8060S" in n, "type_known": True, "free_bytes": 8 << 30}
        for i, n in enumerate(names)
    ]
    monkeypatch.setattr(
        LlamaCppBackend, "_run_vulkan_probe", staticmethod(lambda binary = None: rows)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda binary = None: bool(names))
    )


def _flags_dict(flags):
    out = {}
    i = 0
    while i < len(flags):
        token = flags[i]
        if i + 1 < len(flags) and not flags[i + 1].startswith("--"):
            out[token] = flags[i + 1]
            i += 2
        else:
            out[token] = True
            i += 1
    return out


_MTP_MODEL = "unsloth/Qwen3.6-27B-MTP-GGUF"
_NON_MTP_MODEL = "unsloth/Qwen3-7B-Instruct-GGUF"
_SUB_3B_MTP_MODEL = "unsloth/Qwen3.5-0.8B-MTP-GGUF"


@pytest.mark.parametrize(
    "requested, gpus, model, expect_spec_type, expect_n_max, expect_ngram_knobs",
    [
        ("auto", True, _MTP_MODEL, "draft-mtp", "2", False),
        ("auto", False, _MTP_MODEL, "ngram-mod,draft-mtp", "3", True),
        ("auto", True, _NON_MTP_MODEL, None, None, False),
        ("auto", False, _NON_MTP_MODEL, None, None, False),
        ("auto", True, _SUB_3B_MTP_MODEL, "ngram-mod", None, True),
        ("auto", False, _SUB_3B_MTP_MODEL, "ngram-mod", None, True),
        ("mtp", True, _MTP_MODEL, "draft-mtp", "2", False),
        ("mtp", False, _MTP_MODEL, "draft-mtp", "3", False),
        ("mtp", True, _SUB_3B_MTP_MODEL, "draft-mtp", "2", False),
        ("mtp", True, _NON_MTP_MODEL, None, None, False),
        ("ngram", True, _MTP_MODEL, "ngram-mod", None, True),
        ("ngram", False, _MTP_MODEL, "ngram-mod", None, True),
        ("ngram", True, _NON_MTP_MODEL, "ngram-mod", None, True),
        ("mtp+ngram", True, _MTP_MODEL, "ngram-mod,draft-mtp", "2", True),
        ("mtp+ngram", False, _MTP_MODEL, "ngram-mod,draft-mtp", "3", True),
        ("mtp+ngram", True, _SUB_3B_MTP_MODEL, "ngram-mod,draft-mtp", "2", True),
        ("mtp+ngram", True, _NON_MTP_MODEL, "ngram-mod", None, True),
        ("off", True, _MTP_MODEL, None, None, False),
        ("off", False, _MTP_MODEL, None, None, False),
        ("default", True, _MTP_MODEL, "draft-mtp", "2", False),
        ("draft-mtp", True, _MTP_MODEL, "draft-mtp", "2", False),
        ("ngram-mod", True, _MTP_MODEL, "ngram-mod", None, True),
        ("ngram-mod,draft-mtp", False, _MTP_MODEL, "ngram-mod,draft-mtp", "3", True),
        ("ngram-simple", True, _MTP_MODEL, "ngram-simple", None, False),
    ],
)
def test_build_speculative_flags_matrix(
    monkeypatch, requested, gpus, model, expect_spec_type, expect_n_max, expect_ngram_knobs
):
    backend = _resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = requested,
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = model,
        model_path = None,
        gpus = gpus,
        binary = "/fake/llama-server",
    )
    parsed = _flags_dict(flags)
    if expect_spec_type is None:
        assert "--spec-type" not in parsed
    else:
        assert parsed.get("--spec-type") == expect_spec_type
    if expect_n_max is None:
        assert "--spec-draft-n-max" not in parsed
    else:
        assert parsed.get("--spec-draft-n-max") == expect_n_max
    if expect_ngram_knobs:
        assert "--spec-ngram-mod-n-match" in parsed
        assert "--spec-ngram-mod-n-min" in parsed
        assert "--spec-ngram-mod-n-max" in parsed
    else:
        assert "--spec-ngram-mod-n-match" not in parsed


def test_build_speculative_flags_legacy_mtp_ngram_has_one_draft_max(monkeypatch):
    caps = {
        "found": True,
        "mtp_token": "mtp",
        "supports_mtp": True,
        "supports_dspark": False,
        "mtp_probe_inconclusive": False,
        "ngram_mod_flavor": "legacy",
        "supports_ngram_mod": True,
        "spec_draft_n_max_flag": "--draft-max",
    }
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: caps),
    )
    backend = LlamaCppBackend()
    backend._nextn_predict_layers = 1
    flags = backend._build_speculative_flags(
        speculative_type = "mtp+ngram",
        spec_draft_n_max = 2,
        extra_args = None,
        model_identifier = _MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    draft_max_positions = [i for i, flag in enumerate(flags) if flag == "--draft-max"]
    assert len(draft_max_positions) == 1
    assert flags[draft_max_positions[0] + 1] == "2"
    assert "--draft-min" not in flags


def test_forced_ngram_without_binary_support_skips_spec(monkeypatch):
    backend = _resolver_backend(monkeypatch, ngram_supported = False)
    flags = backend._build_speculative_flags(
        speculative_type = "ngram",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _NON_MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert "--spec-type" not in flags
    assert backend.speculative_type is None
    assert backend.requested_spec_mode == "ngram"
    # Unrecorded, the reload comparator dedupes and an update never reaches the process.
    assert backend._spec_fallback_reason == "binary_outdated"


def test_forced_ngram_stand_down_reloads_once_the_binary_changes(monkeypatch):
    backend = _resolver_backend(monkeypatch, ngram_supported = False)
    backend._build_speculative_flags(
        speculative_type = "ngram",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _NON_MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    backend._launch_binary_revision = "before-the-update"
    monkeypatch.setattr(type(backend), "_binary_changed_since_launch", lambda self: False)
    assert not backend.spec_binary_fallback_can_retry()
    monkeypatch.setattr(type(backend), "_binary_changed_since_launch", lambda self: True)
    assert backend.spec_binary_fallback_can_retry()


def test_forced_ngram_with_binary_support_emits_spec(monkeypatch):
    backend = _resolver_backend(monkeypatch, ngram_supported = True)
    flags = backend._build_speculative_flags(
        speculative_type = "ngram",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _NON_MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert _flags_dict(flags).get("--spec-type") == "ngram-mod"
    assert backend.speculative_type == "ngram-mod"


def test_build_speculative_flags_user_extra_args_owns_spec_type(monkeypatch):
    backend = _resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = ["--spec-type", "ngram-mod"],
        model_identifier = _MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert flags == []
    assert backend.requested_spec_mode is None
    assert backend.speculative_type is None


def test_build_speculative_flags_dspark_requires_sidecar_and_leaves_fit_to_placement(
    monkeypatch, tmp_path
):
    backend = _resolver_backend(monkeypatch)
    sidecar = tmp_path / "dspark-model-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    flags = backend._build_speculative_flags(
        speculative_type = "dspark",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/DeepSeek-V4-Flash-0731-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        dspark_draft_path = str(sidecar),
    )
    parsed = _flags_dict(flags)
    assert "--fit" not in parsed
    assert parsed["--model-draft"] == str(sidecar)
    assert parsed["--spec-type"] == "draft-dspark"
    assert parsed["--spec-draft-n-max"] == "3"


@pytest.mark.parametrize(
    "architecture, requested, expected",
    [
        ("inkling2", None, "2"),
        ("inkling2_loop", None, "2"),
        ("inkling2", 3, "3"),
        ("deepseek4", None, "3"),
        (None, None, "3"),
    ],
)
def test_build_speculative_flags_dspark_default_depth_by_architecture(
    monkeypatch, tmp_path, architecture, requested, expected
):
    # Inkling 2 drafts 2 by default.
    backend = _resolver_backend(monkeypatch)
    backend._architecture = architecture
    sidecar = tmp_path / "dspark-model-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    flags = backend._build_speculative_flags(
        speculative_type = "dspark",
        spec_draft_n_max = requested,
        extra_args = None,
        model_identifier = "unsloth/Inkling-2-Mini-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        dspark_draft_path = str(sidecar),
    )
    assert _flags_dict(flags)["--spec-draft-n-max"] == expected


def test_build_speculative_flags_dspark_missing_sidecar_falls_back(monkeypatch):
    backend = _resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = "dspark",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/DeepSeek-V4-Flash-0731-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert flags == ["--spec-default"]
    assert backend.spec_fallback_reason == "drafter_not_found"


def test_build_speculative_flags_dspark_blames_the_binary_not_the_missing_sidecar(monkeypatch):
    backend = _resolver_backend(monkeypatch)
    caps = LlamaCppBackend.probe_server_capabilities()
    caps["supports_dspark"] = False
    flags = backend._build_speculative_flags(
        speculative_type = "dspark",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/DeepSeek-V4-Flash-0731-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        dspark_draft_path = None,
    )
    assert flags == ["--spec-default"]
    assert backend.spec_fallback_reason == "binary_no_mtp"


def test_auto_defaults_to_dspark_when_a_sidecar_is_available(monkeypatch, tmp_path):
    backend = _resolver_backend(monkeypatch)
    sidecar = tmp_path / "dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/DeepSeek-V4-Flash-0731-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        dspark_draft_path = str(sidecar),
    )
    parsed = _flags_dict(flags)
    assert parsed["--spec-type"] == "draft-dspark"
    assert parsed["--model-draft"] == str(sidecar)
    assert parsed["--spec-draft-n-max"] == "3"
    assert backend.spec_fallback_reason is None
    # Request stays 'auto' so the reuse check compares like with like.
    assert backend.requested_spec_mode == "auto"


def test_auto_keeps_mtp_for_a_separate_drafter_model(monkeypatch, tmp_path):
    backend = _resolver_backend(monkeypatch)
    drafter = tmp_path / "mtp-gemma-4-12b-it-Q8_0.gguf"
    drafter.write_bytes(b"draft")
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/gemma-4-12b-it-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        mtp_draft_path = str(drafter),
        dspark_draft_path = None,
    )
    parsed = _flags_dict(flags)
    assert parsed["--spec-type"] == "draft-mtp"
    assert parsed["--model-draft"] == str(drafter)
    assert backend.spec_fallback_reason is None


def test_auto_keeps_embedded_mtp(monkeypatch):
    backend = _resolver_backend(monkeypatch)
    backend._nextn_predict_layers = 1
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/Qwen3.5-4B-MTP-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        dspark_draft_path = None,
    )
    parsed = _flags_dict(flags)
    assert parsed["--spec-type"] == "draft-mtp"
    assert backend.spec_fallback_reason is None


@pytest.mark.parametrize(
    ("mode", "expected_spec_type"),
    [
        ("auto", "draft-mtp"),
        ("mtp", "draft-mtp"),
        ("mtp+ngram", "ngram-mod,draft-mtp"),
    ],
)
def test_embedded_mtp_ignores_discovered_root_sidecar(
    monkeypatch, tmp_path, mode, expected_spec_type
):
    backend = _resolver_backend(monkeypatch)
    backend._nextn_predict_layers = 1
    sidecar = tmp_path / "mtp-RVN.gguf"
    sidecar.write_bytes(b"draft")

    flags = backend._build_speculative_flags(
        speculative_type = mode,
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "0bserverx/Qwen3.8-27B-GGUF",
        model_path = str(tmp_path / "RVN-Q6_K-mtp.gguf"),
        gpus = True,
        binary = "/fake/llama-server",
        mtp_draft_path = str(sidecar),
        dspark_draft_path = None,
    )

    parsed = _flags_dict(flags)
    assert parsed["--spec-type"] == expected_spec_type
    assert "--model-draft" not in parsed
    assert backend.spec_fallback_reason is None


def test_auto_does_not_promote_dspark_on_a_binary_that_cannot_run_it(monkeypatch, tmp_path):
    """An incapable binary still has the cached sidecar reported, so DSpark promotion is capability-gated."""
    backend = _resolver_backend(monkeypatch)
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(
            lambda cls, binary = None: {
                "found": True,
                "mtp_token": "draft-mtp",
                "supports_mtp": True,
                "supports_dspark": False,
                "mtp_probe_inconclusive": False,
                "ngram_mod_flavor": "new",
                "supports_ngram_mod": True,
                "spec_draft_n_max_flag": "--spec-draft-n-max",
            }
        ),
    )
    sidecar = tmp_path / "dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/DeepSeek-V4-Flash-0731-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        dspark_draft_path = str(sidecar),
    )
    assert "draft-dspark" not in _flags_dict(flags).get("--spec-type", "")
    assert backend.speculative_type != "draft-dspark"


def test_build_speculative_flags_dspark_engages_under_auto_fit(monkeypatch, tmp_path):
    """Under --fit on, the sidecar borrows target tensors, skips the reserve, and still loads."""
    backend = _resolver_backend(monkeypatch)
    sidecar = tmp_path / "dspark-model-Q8_0.gguf"
    sidecar.write_bytes(b"draft")
    flags = backend._build_speculative_flags(
        speculative_type = "dspark",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/DeepSeek-V4-Flash-0731-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        dspark_draft_path = str(sidecar),
        dspark_fit_sized = False,
    )
    assert flags[flags.index("--spec-type") + 1] == "draft-dspark"
    assert flags[flags.index("--model-draft") + 1] == str(sidecar)
    assert backend.speculative_type == "draft-dspark"
    assert backend.spec_fallback_reason is None


@pytest.mark.parametrize("mode", ["auto", "mtp", "dspark", "ngram", "mtp+ngram", "off"])
def test_build_speculative_flags_round_trips_requested_mode(monkeypatch, mode):
    backend = _resolver_backend(monkeypatch)
    backend._build_speculative_flags(
        speculative_type = mode,
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert backend.requested_spec_mode == mode


def test_build_speculative_flags_user_draft_n_max_override(monkeypatch):
    backend = _resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = 5,
        extra_args = None,
        model_identifier = _MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-draft-n-max") == "5"
    assert backend.spec_draft_n_max == 5


def test_build_speculative_flags_mtp_token_missing_emits_spec_default(monkeypatch):
    # --spec-default (CLI beats env) stops an inherited LLAMA_ARG_SPEC_TYPE=draft-mtp.
    backend = _resolver_backend(monkeypatch, mtp_token = None)
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert "--spec-type" not in flags
    assert "--spec-default" in flags
    assert backend.speculative_type == "default"
    assert backend.requested_spec_mode == "mtp"
    assert backend.spec_fallback_reason == "binary_no_mtp"


def test_forced_mtp_on_non_mtp_model_defaults_back(monkeypatch):
    # llama-server aborts on draft-mtp without a head.
    backend = _resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _NON_MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert "--spec-type" not in flags
    assert "--spec-default" in flags
    assert backend.speculative_type == "default"
    assert backend.requested_spec_mode == "mtp"


def test_forced_mtp_ngram_on_non_mtp_model_keeps_ngram(monkeypatch):
    backend = _resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = "mtp+ngram",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _NON_MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-type") == "ngram-mod"
    assert backend.speculative_type == "ngram-mod"
    assert backend.requested_spec_mode == "mtp+ngram"


# Auto drops embedded MTP for MLA models (kv_lora_rank set): llama.cpp's MLA MTP is slower.
_GLM_MLA_MODEL = "unsloth/GLM-5.2-GGUF"


def _mla_resolver_backend(
    monkeypatch,
    *,
    ngram_supported = True,
    kv_lora_rank = 512,
    nextn = 1,
):
    backend = _resolver_backend(monkeypatch, ngram_supported = ngram_supported)
    backend._nextn_predict_layers = nextn
    backend._kv_lora_rank = kv_lora_rank
    return backend


@pytest.mark.parametrize("gpus", [True, False])
def test_auto_mla_embedded_mtp_falls_back_to_ngram(monkeypatch, gpus):
    backend = _mla_resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _GLM_MLA_MODEL,
        model_path = None,
        gpus = gpus,
        binary = "/fake/llama-server",
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-type") == "ngram-mod"
    assert "--spec-draft-n-max" not in parsed
    assert "--spec-ngram-mod-n-match" in parsed
    assert backend.speculative_type == "ngram-mod"
    assert backend.requested_spec_mode == "auto"
    assert backend.spec_fallback_reason == "mla_mtp_disabled"
    assert backend.spec_draft_n_max is None


def test_auto_mla_embedded_mtp_no_ngram_disables_spec(monkeypatch):
    backend = _mla_resolver_backend(monkeypatch, ngram_supported = False)
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _GLM_MLA_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert "--spec-type" not in flags
    assert backend.speculative_type is None
    assert backend.requested_spec_mode == "auto"
    assert backend.spec_fallback_reason == "mla_mtp_disabled"


def test_auto_non_mla_embedded_mtp_keeps_draft_mtp(monkeypatch):
    backend = _mla_resolver_backend(monkeypatch, kv_lora_rank = None)
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-type") == "draft-mtp"
    assert parsed.get("--spec-draft-n-max") == "2"
    assert backend.speculative_type == "draft-mtp"
    assert backend.spec_fallback_reason is None


def test_auto_mla_embedded_head_ignores_separate_drafter(monkeypatch):
    # Embedded NextN wins: -md would replace the head and bypass MLA's gate.
    backend = _mla_resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _GLM_MLA_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        mtp_draft_path = "/fake/mtp-draft.gguf",
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-type") == "ngram-mod"
    assert "--model-draft" not in parsed
    assert backend.speculative_type == "ngram-mod"
    assert backend.spec_fallback_reason == "mla_mtp_disabled"


def test_auto_non_mtp_mla_model_unaffected(monkeypatch):
    backend = _mla_resolver_backend(monkeypatch, nextn = None)
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/GLM-4.7-Flash-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert "--spec-default" in flags
    assert "ngram-mod" not in flags
    assert backend.speculative_type == "default"
    assert backend.spec_fallback_reason is None


@pytest.mark.parametrize(
    "mode, expect_spec_type, expect_n_max",
    [
        ("mtp", "draft-mtp", "2"),
        ("mtp+ngram", "ngram-mod,draft-mtp", "2"),
    ],
)
def test_forced_mtp_on_mla_still_engages(monkeypatch, mode, expect_spec_type, expect_n_max):
    backend = _mla_resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = mode,
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _GLM_MLA_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-type") == expect_spec_type
    assert parsed.get("--spec-draft-n-max") == expect_n_max
    assert backend.speculative_type == "draft-mtp"
    assert backend.requested_spec_mode == mode
    assert backend.spec_fallback_reason is None


def test_env_flag_reenables_auto_mla_mtp(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MLA_MTP_ENABLED", "1")
    backend = _mla_resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _GLM_MLA_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-type") == "draft-mtp"
    assert backend.speculative_type == "draft-mtp"
    assert backend.spec_fallback_reason is None


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", "TRUE", "On"])
def test_mla_mtp_auto_enabled_truthy_values(monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_MLA_MTP_ENABLED", value)
    assert _mla_mtp_auto_enabled() is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off", "", "  ", "bogus"])
def test_mla_mtp_auto_disabled_default_and_falsy(monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_MLA_MTP_ENABLED", value)
    assert _mla_mtp_auto_enabled() is False


def test_mla_mtp_auto_disabled_when_unset(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MLA_MTP_ENABLED", raising = False)
    assert _mla_mtp_auto_enabled() is False


def test_read_gguf_metadata_captures_kv_lora_rank(tmp_path):
    gguf = _write_minimal_gguf(
        tmp_path / "model.gguf",
        arch = "glm-dsa",
        nextn = 1,
        extra_uint32 = {
            "glm-dsa.block_count": 4,
            "glm-dsa.attention.kv_lora_rank": 512,
            # Both MLA head lengths must be present: since #24377 a rank alone is priced as plain K/V.
            "glm-dsa.attention.key_length_mla": 192,
            "glm-dsa.attention.value_length_mla": 128,
        },
    )
    backend = LlamaCppBackend()
    backend._read_gguf_metadata(str(gguf))
    assert backend._nextn_predict_layers == 1
    assert backend._kv_lora_rank == 512


def test_read_gguf_metadata_qwen_mtp_has_no_kv_lora_rank(tmp_path):
    gguf = _write_minimal_gguf(
        tmp_path / "model.gguf",
        arch = "qwen35moe",
        nextn = 1,
        extra_uint32 = {"qwen35moe.block_count": 4},
    )
    backend = LlamaCppBackend()
    backend._read_gguf_metadata(str(gguf))
    assert backend._nextn_predict_layers == 1
    assert backend._kv_lora_rank is None


def test_reload_skip_auto_mla_ngram_is_idempotent():
    backend = _mtp_backend(
        _model_identifier = _GLM_MLA_MODEL,
        _speculative_type = "ngram-mod",
        _requested_spec_mode = "auto",
    )
    assert _matches_mtp(backend, model_identifier = _GLM_MLA_MODEL, speculative_type = "auto") is True


def test_reload_forced_mtp_bounces_auto_mla():
    backend = _mtp_backend(
        _model_identifier = _GLM_MLA_MODEL,
        _speculative_type = "ngram-mod",
        _requested_spec_mode = "auto",
    )
    assert _matches_mtp(backend, model_identifier = _GLM_MLA_MODEL, speculative_type = "mtp") is False


# glm5next matches the MLA gate, but its MTP is faster, not slower.
_GLM5NEXT_MODEL = "unsloth/GLM-5.3-Flash-GGUF"


def test_auto_glm5next_keeps_draft_mtp(monkeypatch):
    backend = _mla_resolver_backend(monkeypatch)
    backend._architecture = "glm5next"
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _GLM5NEXT_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-type") == "draft-mtp"
    assert backend.speculative_type == "draft-mtp"
    assert backend.spec_fallback_reason != "mla_mtp_disabled"


def test_auto_glm5next_hyphenated_arch_keeps_draft_mtp(monkeypatch):
    # "glm5-next" is the upstream name, as rewritten GLM-5.3-Flash shards carry it.
    backend = _mla_resolver_backend(monkeypatch)
    backend._architecture = "glm5-next"
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _GLM5NEXT_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert _flags_dict(flags).get("--spec-type") == "draft-mtp"
    assert backend.speculative_type == "draft-mtp"
    assert backend.spec_fallback_reason != "mla_mtp_disabled"


def test_auto_glm_dsa_mtp_still_gated(monkeypatch):
    # Only the NextN-only archs are exempt: glm-dsa keeps the duplicated target KV.
    backend = _mla_resolver_backend(monkeypatch)
    backend._architecture = "glm-dsa"
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _GLM_MLA_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert _flags_dict(flags).get("--spec-type") != "draft-mtp"
    assert backend.spec_fallback_reason == "mla_mtp_disabled"


def test_arch_has_fast_mla_mtp_is_case_and_space_tolerant():
    assert _arch_has_fast_mla_mtp("glm5next")
    assert _arch_has_fast_mla_mtp("  GLM5Next  ")
    assert _arch_has_fast_mla_mtp("glm5-next")
    assert _arch_has_fast_mla_mtp(" GLM5-Next ")
    assert not _arch_has_fast_mla_mtp("glm-dsa")
    assert not _arch_has_fast_mla_mtp(None)
    assert not _arch_has_fast_mla_mtp("")


def test_glm5next_target_kv_excludes_nextn():
    # Both ports filter il < n_layer() && !is_recr(il), so blk.45 gets no target KV.
    assert "glm5next" in _TARGET_KV_EXCLUDES_NEXTN_ARCHS
    assert "glm5-next" in _TARGET_KV_EXCLUDES_NEXTN_ARCHS


_GEMMA_DRAFTER = "/snap/mtp-gemma-4-it.gguf"

# Size via _extract_model_size_b (active > effective > total: E2B->2, A3B->3).
_REAL_REPO_MATRIX = [
    # repo, drafter, auto_spec, auto_ngram_knobs
    ("unsloth/Qwen3.5-0.8B-MTP-GGUF", None, "ngram-mod", True),
    ("unsloth/Qwen3.5-2B-MTP-GGUF", None, "ngram-mod", True),
    ("unsloth/Qwen3.5-4B-MTP-GGUF", None, "draft-mtp", False),
    ("unsloth/Qwen3.5-9B-MTP-GGUF", None, "draft-mtp", False),
    ("unsloth/Qwen3.5-27B-MTP-GGUF", None, "draft-mtp", False),
    ("unsloth/Qwen3.5-35B-A3B-MTP-GGUF", None, "draft-mtp", False),
    ("unsloth/Qwen3.5-122B-A10B-MTP-GGUF", None, "draft-mtp", False),
    ("unsloth/Qwen3.5-397B-A17B-MTP-GGUF", None, "draft-mtp", False),
    ("unsloth/Qwen3.5-0.8B-GGUF", None, None, False),
    ("unsloth/Qwen3.5-2B-GGUF", None, None, False),
    ("unsloth/Qwen3.5-4B-GGUF", None, None, False),
    ("unsloth/Qwen3.5-9B-GGUF", None, None, False),
    # E2B is 2B but ships a separate drafter -> exempt from the sub-3B drop.
    ("unsloth/gemma-4-E2B-it-GGUF", _GEMMA_DRAFTER, "draft-mtp", False),
    ("unsloth/gemma-4-E4B-it-GGUF", _GEMMA_DRAFTER, "draft-mtp", False),
    ("unsloth/gemma-4-12b-it-GGUF", _GEMMA_DRAFTER, "draft-mtp", False),
    ("unsloth/gemma-4-26B-A4B-it-GGUF", _GEMMA_DRAFTER, "draft-mtp", False),
    ("unsloth/gemma-4-31B-it-GGUF", _GEMMA_DRAFTER, "draft-mtp", False),
    ("unsloth/gemma-4-E2B-it-qat-GGUF", _GEMMA_DRAFTER, "draft-mtp", False),
    ("unsloth/gemma-4-E4B-it-qat-GGUF", _GEMMA_DRAFTER, "draft-mtp", False),
    ("unsloth/gemma-4-12b-it-qat-GGUF", _GEMMA_DRAFTER, "draft-mtp", False),
    ("unsloth/gemma-4-26B-A4B-it-qat-GGUF", _GEMMA_DRAFTER, "draft-mtp", False),
    ("unsloth/gemma-4-31B-it-qat-GGUF", _GEMMA_DRAFTER, "draft-mtp", False),
]


def _resolve_real(monkeypatch, repo, drafter, mode):
    backend = _resolver_backend(monkeypatch)
    if "qwen" in repo.lower() and "-mtp" in repo.lower():
        backend._nextn_predict_layers = 1
    flags = backend._build_speculative_flags(
        speculative_type = mode,
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = repo,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        mtp_draft_path = drafter,
    )
    return backend, flags, _flags_dict(flags)


@pytest.mark.parametrize(
    "repo, drafter, auto_spec, auto_ngram_knobs",
    _REAL_REPO_MATRIX,
    ids = [r[0].split("/")[-1] for r in _REAL_REPO_MATRIX],
)
def test_real_repo_auto_routing(monkeypatch, repo, drafter, auto_spec, auto_ngram_knobs):
    backend, flags, parsed = _resolve_real(monkeypatch, repo, drafter, "auto")
    if auto_spec is None:
        assert "--spec-type" not in parsed
        assert "--spec-default" in flags
        assert backend.speculative_type == "default"
    elif auto_spec == "draft-mtp":
        assert parsed.get("--spec-type") == "draft-mtp"
        assert parsed.get("--spec-draft-n-max") == "2"
        assert backend.speculative_type == "draft-mtp"
        assert (
            (parsed.get("--model-draft") == drafter) if drafter else ("--model-draft" not in parsed)
        )
    else:
        assert parsed.get("--spec-type") == "ngram-mod"
        assert "--model-draft" not in parsed
        assert backend.speculative_type == "ngram-mod"
    if auto_ngram_knobs:
        assert "--spec-ngram-mod-n-match" in parsed
    assert backend.requested_spec_mode == "auto"


@pytest.mark.parametrize(
    "repo, drafter",
    [(r[0], r[1]) for r in _REAL_REPO_MATRIX],
    ids = [r[0].split("/")[-1] for r in _REAL_REPO_MATRIX],
)
def test_real_repo_off_emits_nothing(monkeypatch, repo, drafter):
    backend, flags, _ = _resolve_real(monkeypatch, repo, drafter, "off")
    assert flags == []
    assert backend.speculative_type is None
    assert backend.requested_spec_mode == "off"


@pytest.mark.parametrize(
    "repo, drafter",
    [(r[0], r[1]) for r in _REAL_REPO_MATRIX],
    ids = [r[0].split("/")[-1] for r in _REAL_REPO_MATRIX],
)
def test_real_repo_forced_mtp_never_aborts(monkeypatch, repo, drafter):
    backend, flags, parsed = _resolve_real(monkeypatch, repo, drafter, "mtp")
    is_real_mtp = _is_mtp_model_name(repo) or bool(drafter)
    if is_real_mtp:
        assert parsed.get("--spec-type") == "draft-mtp"
        assert backend.speculative_type == "draft-mtp"
        assert (
            (parsed.get("--model-draft") == drafter) if drafter else ("--model-draft" not in parsed)
        )
    else:
        assert "--spec-type" not in parsed
        assert "--spec-default" in flags
        assert backend.speculative_type == "default"
    assert backend.requested_spec_mode == "mtp"


def test_sub3b_gemma_separate_drafter_engages_mtp(monkeypatch):
    backend = _resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/gemma-4-E2B-it-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        mtp_draft_path = "/snap/mtp-gemma-4-E2B-it.gguf",
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-type") == "draft-mtp"
    assert parsed.get("--model-draft") == "/snap/mtp-gemma-4-E2B-it.gguf"
    assert "--spec-ngram-mod-n-match" not in parsed
    assert backend.speculative_type == "draft-mtp"


@pytest.mark.parametrize("name", ["unsloth/Qwen3.5-2B-MTP-GGUF", "/exports/Qwen3.5-2B-Q8_0.gguf"])
@pytest.mark.parametrize("keeps", [False, True])
def test_a_sub3b_embedded_head_runs_only_where_the_plan_kept_it(monkeypatch, keeps, name):
    backend = _resolver_backend(monkeypatch)
    backend._nextn_predict_layers = 1
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = name,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        mtp_draft_path = None,
        small_mtp_n_max = 1 if keeps else None,
        auto_ngram_match = 64 if keeps else None,
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-type") == ("ngram-mod,draft-mtp" if keeps else "ngram-mod")
    assert parsed.get("--spec-draft-n-max") == ("1" if keeps else None)
    assert backend.speculative_type == ("draft-mtp" if keeps else "ngram-mod")
    assert "--model-draft" not in parsed


SMALL = "unsloth/Qwen3.5-2B-MTP-GGUF"
_ARC, _GEFORCE = "Intel(R) Arc(tm) A770 Graphics", "NVIDIA GeForce RTX 3060"


@pytest.mark.parametrize(
    "card, names, pays",
    [
        ("cuda", [], False),
        ("rocm", [], True),
        ("unified", [], True),
        ("vulkan", ["AMD Radeon RX 7600 (RADV NAVI33)"], False),
        ("vulkan", ["AMD Radeon(TM) 8060S Graphics"], False),
        ("vulkan", ["AMD Radeon RX 7600", _GEFORCE], False),
        ("vulkan", [_ARC], False),
        ("vulkan", [_GEFORCE], False),
        ("sycl", [], False),
        ("metal", [], False),
    ],
)
def test_small_models_draft_with_their_head_on_rocm(monkeypatch, card, names, pays):
    backend = _resolver_backend(monkeypatch)
    reads = {
        ("libllama", "LLAMA_MTP_KV_WINDOW"),
        ("libllama-common", "LLAMA_MTP_PROMPT_TAIL"),
        ("libllama-common", "LLAMA_SPEC_LONG_ROWS"),
    }
    has = lambda _dir, globs, name: (globs[0].split(".")[0], name) in reads
    monkeypatch.setattr(mod, "_lib_reads_env", has)
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: card)
    chip = "gfx1030" if card == "rocm" else "gfx1151"
    monkeypatch.setattr(backend, "_rocm_arch_by_physical_id", lambda: {0: chip})
    monkeypatch.setattr(backend, "_rocm_usable_gpu_ids", lambda binary = None: {0})
    monkeypatch.setattr(backend, "_get_gpu_memory", lambda *_a, **_k: [(0, 8000, 8192)])
    _vulkan_devices(monkeypatch, names)
    assert backend._small_mtp_pays(SMALL, "/fake/llama-server") is pays
    assert not backend._small_mtp_pays(SMALL, "/fake/llama-server", gpus = False)
    for name in tuple(reads):
        reads.remove(name)
        assert not backend._small_mtp_pays(SMALL, "/fake/llama-server")
        reads.add(name)
    monkeypatch.setenv("UNSLOTH_SMALL_MODEL_MTP", "0")
    assert not backend._small_mtp_pays(SMALL, "/fake/llama-server")


@pytest.mark.parametrize(
    "name, card, chip, run",
    [
        ("unsloth/Qwen3.5-0.8B-MTP-GGUF", "unified", "gfx1151", (2, "128", "16")),
        (SMALL, "unified", "gfx1151", (2, "192", "0")),
        ("/exports/Qwen3.5-2B-Q8_0.gguf", "unified", "gfx1151", (2, "192", "0")),
        (None, "unified", "gfx1151", (2, "128", "16")),
        (SMALL, "unified", "gfx1150", None),
        (SMALL, "unified", None, None),
        (SMALL, "rocm", "gfx1030", (1, "128", "16")),
        (SMALL, "rocm", "gfx1103", None),  # Radeon 780M, which PyTorch takes for a card
        (SMALL, "rocm", "gfx1150", None),
        ("unsloth/Qwen3.5-0.8B-MTP-GGUF", "rocm", "gfx1030", None),
        (None, "rocm", "gfx1030", None),
        (SMALL, "cuda", None, None),
    ],
)
def test_the_small_head_drafts_as_measured(monkeypatch, name, card, chip, run):
    backend = LlamaCppBackend()
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: card)
    monkeypatch.setattr(backend, "_rocm_arch_by_physical_id", lambda: {0: chip} if chip else {})
    monkeypatch.setattr(backend, "_rocm_usable_gpu_ids", lambda binary = None: {0} if chip else set())
    monkeypatch.setattr(backend, "_get_gpu_memory", lambda *_a, **_k: [(0, 8000, 8192)])
    setup = backend._small_mtp_setup(name)
    if run is None:
        assert setup is None
        return
    drafts, env = setup
    assert (drafts, env["LLAMA_SPEC_LONG_ROWS"], env["LLAMA_SPEC_EXTEND"]) == run
    assert env["LLAMA_MTP_PROMPT_TAIL"] == "512"


@pytest.mark.parametrize(
    "rows, listed, kept",
    [
        ([(0, 8000, 8192)], ["AMD Radeon RX 7600"], True),
        (
            [(0, 8000, 8192)],
            ["AMD Radeon(TM) Graphics"],
            False,
        ),  # graphics built into the processor
        ([(0, 8000, 0)], [], False),  # shares the RAM
        ([(0, 15000, 0), (1, 8000, 8192)], ["AMD Radeon(TM) Graphics", "AMD Radeon RX 7600"], True),
        ([], ["AMD Radeon(TM) 890M Graphics"], False),
    ],
)
def test_without_rocm_pytorch_only_a_separate_radeon_keeps_the_head(
    monkeypatch, rows, listed, kept
):
    backend = LlamaCppBackend()
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: "rocm")
    monkeypatch.setattr(backend, "_rocm_arch_by_physical_id", dict)
    monkeypatch.setattr(backend, "_get_gpu_memory", lambda *_a, **_k: rows)
    inventory = [{"index": i, "name": n} for i, n in enumerate(listed)]
    monkeypatch.setattr(backend, "hip_device_inventory", lambda *_a, **_k: inventory)
    assert (backend._small_mtp_setup(SMALL) is not None) is kept


@pytest.mark.parametrize(
    "ctx, slots, free, fits",
    [
        (0, 4, 8000, True),
        (0, 4, 5000, False),
        (8192, 4, 5000, True),
        (0, 1, 5000, True),
        (0, 4, 0, False),
    ],
)
def test_the_small_head_never_costs_context_or_chats(monkeypatch, ctx, slots, free, fits):
    backend = LlamaCppBackend()
    backend._context_length = 65536
    monkeypatch.setattr(backend, "_get_gguf_size_bytes", lambda _p: 1 << 30)
    monkeypatch.setattr(
        backend, "_estimate_kv_cache_bytes", lambda n, *_a, n_parallel, **_k: n * n_parallel << 14
    )
    monkeypatch.setattr(backend, "_estimate_mtp_overhead_bytes", lambda n, **_k: n << 11)
    monkeypatch.setattr(backend, "_estimate_compute_buffer_bytes", lambda **_k: 0)
    monkeypatch.setattr(backend, "_compute_buffer_ctx_bytes", lambda *_a, **_k: 0)
    monkeypatch.setattr("core.inference.llama_cpp._metal_capable_host", lambda: False)
    args = ("m.gguf", None, ctx, None, slots, 512)
    assert backend._small_mtp_fits(*args, float(free)) is fits
    monkeypatch.setattr(backend, "_get_gpu_memory", lambda **_k: [(0, 10, 2000), (1, 10, 24576)])
    assert backend._small_mtp_fits(*args)
    deep = lambda n, *, spec_draft_n_max, **_k: n * (spec_draft_n_max - 1) << 11
    monkeypatch.setattr(backend, "_estimate_mtp_overhead_bytes", deep)
    assert backend._small_mtp_fits(*args, float(free)) is fits
    assert backend._small_mtp_fits(*args, float(free), draft_n_max = 2) is fits
    assert not backend._small_mtp_fits(*args, float(free), draft_n_max = 400)
    wide = lambda n, *, draft_cache_type_k, **_k: n << (40 if draft_cache_type_k == "f32" else 11)
    monkeypatch.setattr(backend, "_estimate_mtp_overhead_bytes", wide)
    assert backend._small_mtp_fits(*args, float(free)) is fits
    assert not backend._small_mtp_fits(*args, float(free), draft_cache_type = "f32")
    monkeypatch.setattr(backend, "_spec_verify_output_bytes", lambda **_k: 8 << 30)
    assert not backend._small_mtp_fits(*args, float(free))
    monkeypatch.setattr(backend, "_spec_verify_output_bytes", lambda **_k: 0)
    monkeypatch.setattr(backend, "_estimate_mtp_overhead_bytes", lambda n, **_k: None)
    assert not backend._small_mtp_fits(*args, float(free))


@pytest.mark.parametrize(
    "args, env, stands_down",
    [
        ([], {}, False),
        (["--ctx-size", "8192", "--spec-draft-n-max", "3", "-b", "1024"], {}, False),
        (["-ngl", "10"], {}, True),
        (["--n-gpu-layers=all"], {}, True),
        (["--device", "none"], {}, True),
        (["-ot", "blk=CPU"], {}, True),
        (["--no-kv-offload"], {}, True),
        (["-fa", "off"], {}, True),
        (["--spec-type", "none"], {}, True),
        (["--spec-draft-ngl", "0"], {}, True),
        ([], {"LLAMA_ARG_N_GPU_LAYERS": "10"}, True),
        ([], {"LLAMA_ARG_DEVICE": "none"}, True),
        (["-ctkd", "f32"], {}, True),
        ([], {"LLAMA_ARG_CACHE_TYPE_K": "q4_0"}, True),
        ([], {"LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "f32"}, True),
        ([], {"LLAMA_ARG_UBATCH": "2048"}, True),
    ],
)
def test_typed_placement_starts_a_small_model_without_its_head(args, env, stands_down):
    assert mod._small_mtp_stands_down(args, env) is stands_down


def test_the_small_head_leaves_256_mib_free(monkeypatch):
    backend = LlamaCppBackend()
    monkeypatch.setattr("core.inference.llama_cpp._active_vram_fraction", lambda: 1.0)
    monkeypatch.setattr("core.inference.llama_cpp._vram_reserve_floor_mib", lambda *_a, **_k: 100.0)
    monkeypatch.setattr(backend, "_get_gpu_memory", lambda **_k: [(0, 10, 6144)])
    monkeypatch.setattr(backend, "_estimate_mtp_overhead_bytes", lambda *_a, **_k: 1)
    room = []
    monkeypatch.setattr(
        backend, "_built_mtp_head_fits", lambda *a, **_k: room.append(a[-1]) or True
    )
    assert backend._small_mtp_fits("m.gguf", None, 4096, None, 1, 512)
    assert room == [6144 - 256]


def test_auto_mode_drops_mtp_exempts_separate_drafter():
    from core.inference.llama_cpp import _auto_mode_drops_mtp

    assert _auto_mode_drops_mtp("auto", 2.0) is True
    assert _auto_mode_drops_mtp("auto", 2.0, has_separate_drafter = True) is False
    assert _auto_mode_drops_mtp("auto", 2.0, small_pays = True) is False
    assert _auto_mode_drops_mtp("auto", 4.0) is False
    assert _auto_mode_drops_mtp("mtp", 2.0) is False


def test_spec_fallback_reason_set_when_binary_lacks_mtp(monkeypatch):
    backend = _resolver_backend(monkeypatch, mtp_token = None)
    backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert backend.spec_fallback_reason == "binary_no_mtp"


def test_spec_fallback_reason_none_when_mtp_probe_inconclusive(monkeypatch):
    backend = _resolver_backend(
        monkeypatch,
        mtp_token = None,
        mtp_probe_inconclusive = True,
    )
    backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert backend.spec_fallback_reason is None


def test_spec_fallback_reason_none_when_mtp_engages(monkeypatch):
    backend = _resolver_backend(monkeypatch)
    backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert backend.speculative_type == "draft-mtp"
    assert backend.spec_fallback_reason is None


def test_spec_fallback_reason_reset_on_off(monkeypatch):
    backend = _resolver_backend(monkeypatch, mtp_token = None)
    backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert backend.spec_fallback_reason == "binary_no_mtp"
    backend._build_speculative_flags(
        speculative_type = "off",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _MTP_MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert backend.spec_fallback_reason is None


def test_is_gemma_mtp_family():
    from core.inference.llama_cpp import _is_gemma_mtp_family

    assert _is_gemma_mtp_family("unsloth/gemma-4-E4B-it-GGUF") is True
    assert _is_gemma_mtp_family("unsloth/gemma-4-12b-it-GGUF") is True
    assert _is_gemma_mtp_family("unsloth/gemma-3n-E2B-it-GGUF") is False
    assert _is_gemma_mtp_family("unsloth/Qwen3.5-35B-A3B-MTP-GGUF") is False
    assert _is_gemma_mtp_family("unsloth/llama-3-8b") is False


def test_gemma_3n_without_drafter_is_not_mtp(monkeypatch):
    backend = _resolver_backend(monkeypatch)
    backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/gemma-3n-E4B-it-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        mtp_draft_path = None,
    )
    assert backend.spec_fallback_reason is None


def test_spec_fallback_reason_drafter_not_found(monkeypatch):
    backend = _resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/gemma-4-E4B-it-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        mtp_draft_path = None,
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-type") == "ngram-mod"
    assert backend.speculative_type == "ngram-mod"
    assert backend.spec_fallback_reason == "drafter_not_found"


def test_is_gemma_mtp_name_none_safe():
    from core.inference.llama_cpp import _is_gemma_mtp_family, _is_gemma_mtp_name

    assert _is_gemma_mtp_family(None) is False
    assert _is_gemma_mtp_name(None, "/models/gemma-4-E4B-it-Q4_K_M.gguf") is True
    assert _is_gemma_mtp_name("unsloth/Qwen3.5-4B-MTP-GGUF", None) is False


@pytest.mark.parametrize("mode", ["mtp", "mtp+ngram"])
def test_forced_mtp_gemma_without_drafter_falls_back(monkeypatch, mode):
    backend = _resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = mode,
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "unsloth/gemma-4-E4B-it-GGUF",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        mtp_draft_path = None,
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-type") == "ngram-mod"
    assert "--model-draft" not in parsed
    assert backend.spec_fallback_reason == "drafter_not_found"


def test_local_gemma_gguf_without_identifier_falls_back(monkeypatch):
    backend = _resolver_backend(monkeypatch)
    flags = backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = None,
        model_path = "/models/gemma-4-E4B-it-Q4_K_M.gguf",
        gpus = True,
        binary = "/fake/llama-server",
        mtp_draft_path = None,
    )
    parsed = _flags_dict(flags)
    assert parsed.get("--spec-type") == "ngram-mod"
    assert backend.spec_fallback_reason == "drafter_not_found"


def _drafter_not_found_kwargs():
    return dict(
        model_identifier = "unsloth/gemma-4-E4B-it-GGUF",
        hf_variant = "Q4_K_M",
        n_ctx = 8192,
        cache_type_kv = None,
        speculative_type = "auto",
        chat_template_override = None,
        extra_args = None,
        is_vision = False,
        gguf_path = None,
    )


def test_already_in_target_state_retries_after_hf_drafter_not_found():
    backend = _mtp_backend(
        _model_identifier = "unsloth/gemma-4-E4B-it-GGUF",
        _speculative_type = "ngram-mod",
        _spec_fallback_reason = "drafter_not_found",
        _mtp_draft_path = None,
        _gguf_path = None,
    )
    assert _matches(backend, **_drafter_not_found_kwargs()) is False
    ok = _mtp_backend(_model_identifier = "unsloth/gemma-4-E4B-it-GGUF", _gguf_path = None)
    assert _matches(ok, **_drafter_not_found_kwargs()) is True


def _binary_fallback_kwargs():
    return dict(
        model_identifier = "unsloth/Muse-Glimmer-30B-GGUF",
        hf_variant = "Q4_K_M",
        n_ctx = 8192,
        cache_type_kv = None,
        speculative_type = "auto",
        chat_template_override = None,
        extra_args = None,
        is_vision = False,
        gguf_path = None,
    )


def _stood_down_backend(**overrides):
    state = dict(
        _model_identifier = "unsloth/Muse-Glimmer-30B-GGUF",
        _speculative_type = "default",
        _spec_fallback_reason = "binary_no_mtp",
        _gguf_path = None,
    )
    state.update(overrides)
    return _mtp_backend(**state)


def _fake_caps(monkeypatch, **capabilities):
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: dict(capabilities)),
    )


@pytest.mark.parametrize(
    ("kind", "capability"),
    [("dflash", "supports_dflash"), ("dspark", "supports_dspark"), ("mtp", "supports_mtp")],
)
def test_already_in_target_state_reloads_once_the_binary_can_run_the_drafter(
    monkeypatch, kind, capability
):
    _fake_caps(monkeypatch, **{capability: True})
    backend = _stood_down_backend(_spec_drafter_kind = kind)
    assert _matches(backend, **_binary_fallback_kwargs()) is False


@pytest.mark.parametrize("kind", ["dflash", "dspark", "mtp"])
def test_already_in_target_state_keeps_deduping_while_the_binary_still_cannot(monkeypatch, kind):
    _fake_caps(
        monkeypatch,
        supports_dflash = False,
        supports_dspark = False,
        supports_mtp = False,
    )
    backend = _stood_down_backend(_spec_drafter_kind = kind)
    assert _matches(backend, **_binary_fallback_kwargs()) is True


def test_already_in_target_state_asks_about_the_drafter_that_actually_stood_down(monkeypatch):
    """All kinds record "binary_no_mtp", so the check must use the drafter kind, not only the reason."""
    _fake_caps(monkeypatch, supports_mtp = True, supports_dspark = False, supports_dflash = False)
    backend = _stood_down_backend(_spec_drafter_kind = "dspark")
    assert _matches(backend, **_binary_fallback_kwargs()) is True


def test_already_in_target_state_never_reprobes_a_binary_nothing_has_touched(tmp_path, monkeypatch):
    """Runs on every Apply, and a cold-cache probe spawns `llama-server --help`, so it must stay cheap."""
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"unchanged build")
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda **_kwargs: str(binary)),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: pytest.fail("an untouched binary was reprobed")),
    )
    backend = _stood_down_backend(_spec_drafter_kind = "dflash")
    backend._launch_binary_revision = LlamaCppBackend._binary_revision(str(binary))

    assert _matches(backend, **_binary_fallback_kwargs()) is True


def test_already_in_target_state_sits_out_an_install_still_in_flight(tmp_path, monkeypatch):
    """Mid-install the binary is unreadable; that must not count as a new build and tear the server down."""
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"old build")
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda **_kwargs: str(binary)),
    )
    backend = _stood_down_backend(
        _spec_fallback_reason = "binary_outdated",
        _spec_drafter_kind = "mtp",
    )
    backend._launch_binary_revision = LlamaCppBackend._binary_revision(str(binary))

    binary.unlink()
    assert LlamaCppBackend._binary_revision(str(binary)) == ()
    assert _matches(backend, **_binary_fallback_kwargs()) is True


def test_already_in_target_state_reloads_when_the_crashed_binary_was_replaced(
    tmp_path, monkeypatch
):
    """No --help flag advertises architectures, so binary_outdated must compare the file itself."""
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"old build")
    _pin_mtime(binary, nanos = 100_000)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda **_kwargs: str(binary)),
    )
    backend = _stood_down_backend(
        _spec_fallback_reason = "binary_outdated",
        _spec_drafter_kind = "mtp",
    )
    backend._launch_binary_revision = LlamaCppBackend._binary_revision(str(binary))
    assert _matches(backend, **_binary_fallback_kwargs()) is True

    # Same path, size and second: only the sub-second mtime differs.
    binary.write_bytes(b"new build")
    _pin_mtime(binary, nanos = 900_000)
    assert _matches(backend, **_binary_fallback_kwargs()) is False


def test_diffusion_load_clears_the_previous_models_spec_fallback():
    """Diffusion returns before _build_speculative_flags, which alone clears a stale stand-down."""
    src = inspect.getsource(LlamaCppBackend.load_model)
    diffusion = src.find("if self._is_diffusion:")
    assert diffusion != -1
    start = src.find("return self._start_diffusion_server", diffusion)
    assert start != -1
    assert "self._spec_fallback_reason = None" in src[diffusion:start]
    assert "self._spec_drafter_kind = None" in src[diffusion:start]
    # DFlash discovery runs before the diffusion metadata read, so a sidecar failure can set it.
    assert "self._dflash_retry_needed = False" in src[diffusion:start]


def test_already_in_target_state_settles_a_dflash_listing_that_never_answered():
    """A permanent listing error never sets _dflash_retry_needed, so it must not relaunch."""
    backend = _mtp_backend_default(
        _model_identifier = "unsloth/Muse-Glimmer-30B-GGUF",
        _gguf_path = None,
        _spec_fallback_reason = "drafter_not_found",
        _spec_drafter_kind = "dflash",
        _dflash_sidecar_absent = False,
        _dflash_retry_needed = False,
    )
    assert _matches(backend, **_binary_fallback_kwargs()) is True


def test_already_in_target_state_reloads_after_a_dflash_fetch_that_dropped():
    """Under Auto a lost sidecar leaves no fallback reason, so only the retry flag can trigger a reload."""
    backend = _mtp_backend_default(
        _model_identifier = "unsloth/Muse-Glimmer-30B-GGUF",
        _gguf_path = None,
    )
    assert _matches(backend, **_binary_fallback_kwargs()) is True

    backend._dflash_retry_needed = True
    assert _matches(backend, **_binary_fallback_kwargs()) is False


_MODERN_DRAFT_NGL_HELP = """usage: llama-server [options]

--spec-draft-ngl N                      layers to offload for the draft model
--parallel N                            number of parallel sequences
"""

_LEGACY_DRAFT_NGL_HELP = """usage: llama-server [options]

-ngld, --gpu-layers-draft N             layers to offload for the draft model
--parallel N                            number of parallel sequences
"""


@_NEEDS_BASH
def test_probe_reports_the_draft_ngl_alias_the_build_actually_has(tmp_path):
    """--spec-draft-ngl exists only from llama.cpp b8955; older servers refuse to start with it."""
    modern = _make_fake_llama_server(tmp_path / "modern", _MODERN_DRAFT_NGL_HELP)
    _clear_caps_cache()
    assert LlamaCppBackend.probe_server_capabilities(str(modern))["spec_draft_ngl_flag"] == (
        "--spec-draft-ngl"
    )

    legacy = _make_fake_llama_server(tmp_path / "legacy", _LEGACY_DRAFT_NGL_HELP)
    _clear_caps_cache()
    assert LlamaCppBackend.probe_server_capabilities(str(legacy))["spec_draft_ngl_flag"] == (
        "--gpu-layers-draft"
    )


@_NEEDS_BASH
def test_probe_reports_no_draft_ngl_flag_when_the_build_has_neither(tmp_path):
    neither = _make_fake_llama_server(tmp_path / "neither", "usage: llama-server\n\n--parallel N\n")
    _clear_caps_cache()
    assert LlamaCppBackend.probe_server_capabilities(str(neither))["spec_draft_ngl_flag"] is None


@_NEEDS_BASH
def test_a_code_integrity_block_escalates_the_retry_window(tmp_path, monkeypatch):
    """Windows reports a code-integrity block as an NTSTATUS return code from subprocess.run."""
    import types as _types

    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type none,draft-mtp,ngram-mod",
    )
    _clear_caps_cache()
    now = [100.0]
    calls = []

    def _run(cmd, **kwargs):
        calls.append(cmd)
        return _types.SimpleNamespace(stdout = "", stderr = "", returncode = 0xC0E90002)

    monkeypatch.setattr("core.inference.llama_cpp.subprocess.run", _run)
    monkeypatch.setattr("core.inference.llama_cpp.time.monotonic", lambda: now[0])

    first = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert first["mtp_probe_inconclusive"] is True
    assert len(calls) == 1

    now[0] += LlamaCppBackend._CAPABILITY_PROBE_RETRY_SECONDS + 1
    LlamaCppBackend.probe_server_capabilities(str(fake))
    assert len(calls) == 2

    now[0] += LlamaCppBackend._CAPABILITY_PROBE_RETRY_SECONDS + 1
    LlamaCppBackend.probe_server_capabilities(str(fake))
    assert len(calls) == 2, "a confirmed block must not be re-probed on the flat window"

    now[0] += 2 * LlamaCppBackend._CAPABILITY_PROBE_RETRY_SECONDS + 1
    LlamaCppBackend.probe_server_capabilities(str(fake))
    assert len(calls) == 3


@_NEEDS_BASH
def test_inconclusive_probe_retries_after_a_bounded_cache_window(tmp_path, monkeypatch):
    """A timeout must not be cached forever, nor make every caller wait again (#8317)."""
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type none,draft-mtp,ngram-mod",
    )
    _clear_caps_cache()
    now = [100.0]
    calls = []

    def _run(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) <= 2:
            raise _subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 10))
        return _types.SimpleNamespace(
            stdout = "--spec-type none,draft-mtp,ngram-mod\n",
            stderr = "",
            returncode = 0,
        )

    monkeypatch.setattr("core.inference.llama_cpp.subprocess.run", _run)
    monkeypatch.setattr("core.inference.llama_cpp.time.monotonic", lambda: now[0])
    first = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert first["mtp_probe_inconclusive"] is True
    assert first["supports_mtp"] is False

    second = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert second is first
    assert len(calls) == 1

    now[0] += LlamaCppBackend._CAPABILITY_PROBE_RETRY_SECONDS + 1
    retried = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert retried["mtp_probe_inconclusive"] is True
    assert len(calls) == 2
    assert LlamaCppBackend.probe_server_capabilities(str(fake)) is retried
    assert len(calls) == 2

    # A timeout is transient: the window stays flat, only a block doubles.
    now[0] += LlamaCppBackend._CAPABILITY_PROBE_RETRY_SECONDS + 1
    recovered = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert recovered["mtp_probe_inconclusive"] is False
    assert recovered["supports_mtp"] is True
    assert len(calls) == 3
    assert LlamaCppBackend.probe_server_capabilities(str(fake)) is recovered
    assert len(calls) == 3


@_NEEDS_BASH
def test_concurrent_timeout_cannot_overwrite_a_successful_probe(tmp_path, monkeypatch):
    import threading as _threading

    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type none,draft-mtp,ngram-mod",
    )
    _clear_caps_cache()
    barrier = _threading.Barrier(2)
    assignment_lock = _threading.Lock()
    success_published = _threading.Event()
    call_ids = []
    results = []

    def _run(cmd, **kwargs):
        with assignment_lock:
            call_id = len(call_ids)
            call_ids.append(call_id)
        barrier.wait(timeout = 2)
        if call_id == 0:
            return _types.SimpleNamespace(
                stdout = "--spec-type none,draft-mtp,ngram-mod\n",
                stderr = "",
                returncode = 0,
            )
        assert success_published.wait(timeout = 2)
        raise _subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 10))

    def _probe():
        result = LlamaCppBackend.probe_server_capabilities(str(fake))
        results.append(result)
        if not result["mtp_probe_inconclusive"]:
            success_published.set()

    monkeypatch.setattr("core.inference.llama_cpp.subprocess.run", _run)
    threads = [_threading.Thread(target = _probe) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout = 3)

    assert not any(thread.is_alive() for thread in threads)
    assert len(call_ids) == 2
    assert len(results) == 2
    assert all(result["supports_mtp"] for result in results)
    cached = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert cached["supports_mtp"] is True
    assert cached["mtp_probe_inconclusive"] is False


@_NEEDS_BASH
def test_a_conclusive_probe_is_never_expired_by_the_retry_window(tmp_path, monkeypatch):
    fake = _make_fake_llama_server(
        tmp_path / "llama-server",
        "--spec-type none,draft-mtp,ngram-mod",
    )
    _clear_caps_cache()
    now = [100.0]
    calls = []

    def _run(cmd, **kwargs):
        calls.append(cmd)
        return _types.SimpleNamespace(
            stdout = "--spec-type none,draft-mtp,ngram-mod\n",
            stderr = "",
            returncode = 0,
        )

    monkeypatch.setattr("core.inference.llama_cpp.subprocess.run", _run)
    monkeypatch.setattr("core.inference.llama_cpp.time.monotonic", lambda: now[0])

    first = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert first["supports_mtp"] is True
    assert len(calls) == 1

    now[0] += LlamaCppBackend._CAPABILITY_PROBE_RETRY_SECONDS * 100
    again = LlamaCppBackend.probe_server_capabilities(str(fake))
    assert again is first
    assert len(calls) == 1, "a conclusive probe must not be re-run once cached"


@_NEEDS_BASH
def test_a_hanging_binary_is_probed_once_per_model_load(tmp_path, monkeypatch):
    fake = _make_fake_llama_server(tmp_path / "llama-server", "--spec-type none,draft-mtp")
    _clear_caps_cache()
    now = [100.0]
    calls = []

    def _run(cmd, **kwargs):
        calls.append(cmd)
        raise _subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 10))

    monkeypatch.setattr("core.inference.llama_cpp.subprocess.run", _run)
    monkeypatch.setattr("core.inference.llama_cpp.time.monotonic", lambda: now[0])

    # 7 = probe_server_capabilities call sites a single load reaches.
    for _ in range(7):
        LlamaCppBackend.probe_server_capabilities(str(fake))
    assert len(calls) == 1, f"expected one --help per load, got {len(calls)}"


@_NEEDS_BASH
def test_a_missing_binary_is_not_cached_so_it_is_seen_as_soon_as_it_lands(tmp_path):
    binary = tmp_path / "llama-server"
    _clear_caps_cache()

    absent = LlamaCppBackend.probe_server_capabilities(str(binary))
    assert absent["found"] is False
    assert LlamaCppBackend._capability_cache == {}

    _make_fake_llama_server(binary, "--spec-type none,draft-mtp,ngram-mod")
    present = LlamaCppBackend.probe_server_capabilities(str(binary))
    assert present["found"] is True
    assert present["supports_mtp"] is True


def _inconclusive_fallback_backend():
    """_spec_fallback_reason stays None so the UI banner is suppressed."""
    return _mtp_backend_default(
        _spec_fallback_reason = None,
        _capability_probe_inconclusive = True,
        _gguf_path = None,
    )


def _same_settings_apply():
    """Reuse needs the fixture's identifier, or the speculative branch never runs."""
    return dict(
        model_identifier = "unsloth/Qwen3.6-27B-MTP-GGUF",
        hf_variant = "Q4_K_M",
        n_ctx = 8192,
        cache_type_kv = None,
        speculative_type = "auto",
        chat_template_override = None,
        extra_args = None,
        is_vision = False,
        gguf_path = None,
    )


def _stub_caps(monkeypatch, **caps):
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: caps),
    )


def _stub_found_caps(
    *args,
    found = True,
    mtp_probe_inconclusive = False,
    **kwargs,
):
    return _stub_caps(*args, found = found, mtp_probe_inconclusive = mtp_probe_inconclusive, **kwargs)


def test_apply_reloads_once_an_inconclusive_probe_starts_answering(monkeypatch):
    _stub_found_caps(monkeypatch, mtp_token = "draft-mtp", supports_mtp = True)
    assert _matches(_inconclusive_fallback_backend(), **_same_settings_apply()) is False


def test_apply_still_dedupes_while_the_probe_keeps_hanging(monkeypatch):
    _stub_found_caps(
        monkeypatch,
        mtp_token = None,
        supports_mtp = False,
        mtp_probe_inconclusive = True,
    )
    assert _matches(_inconclusive_fallback_backend(), **_same_settings_apply()) is True


def test_apply_reloads_once_even_when_the_build_turns_out_to_have_no_mtp(monkeypatch):
    _stub_found_caps(monkeypatch, mtp_token = None, supports_mtp = False)
    assert _matches(_inconclusive_fallback_backend(), **_same_settings_apply()) is False
    settled = _mtp_backend(_speculative_type = "default", _gguf_path = None)
    assert settled._capability_probe_inconclusive is False
    assert _matches(settled, **_same_settings_apply()) is True


def test_a_slot_clamp_from_an_inconclusive_probe_is_also_retried(monkeypatch):
    # An inconclusive probe also reports --kv-unified absent, clamping n_parallel to 1.
    _stub_found_caps(
        monkeypatch,
        mtp_token = "draft-mtp",
        supports_mtp = True,
        supports_kv_unified = True,
    )
    clamped = _mtp_backend_default(
        _capability_probe_inconclusive = True,
        _requested_n_parallel = 4,
        _gguf_path = None,
    )
    assert _matches(clamped, n_parallel = 4, **_same_settings_apply()) is False


def test_the_probe_marker_is_committed_only_once_the_runtime_is_replaced():
    source = inspect.getsource(mod)
    tree = ast.parse(source)
    load_model = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "load_model"
    )

    writes = [
        node.lineno
        for node in ast.walk(load_model)
        for target in getattr(node, "targets", [])
        if isinstance(node, ast.Assign)
        and isinstance(target, ast.Attribute)
        and target.attr == "_capability_probe_inconclusive"
    ]
    assert len(writes) == 1, f"expected one commit-point write, found {len(writes)}"

    diffusion_returns = [
        node.lineno
        for node in ast.walk(load_model)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "_start_diffusion_server"
    ]
    assert diffusion_returns, "the diffusion early return moved; re-pin this test"
    assert writes[0] > max(diffusion_returns), (
        "the marker is written before the diffusion early return, so a diffusion runner "
        "would carry it and be reloaded once the probe recovers"
    )


def test_a_diffusion_runtime_is_never_reloaded_by_the_capability_recovery(monkeypatch):
    _stub_found_caps(monkeypatch, mtp_token = "draft-mtp", supports_mtp = True)
    diffusion = _mtp_backend_default(
        _capability_probe_inconclusive = True,
        _is_diffusion = True,
        _gguf_path = None,
    )
    assert _matches(diffusion, **_same_settings_apply()) is True
    assert _matches(_inconclusive_fallback_backend(), **_same_settings_apply()) is False


def test_unload_clears_the_capability_marker():
    backend = _mtp_backend(_capability_probe_inconclusive = True)
    backend._process = None
    backend.unload_model()
    assert backend._capability_probe_inconclusive is False


def test_a_diffusion_load_never_pays_for_the_capability_probe():
    load_model = next(
        node
        for node in ast.walk(ast.parse(inspect.getsource(mod)))
        if isinstance(node, ast.FunctionDef) and node.name == "load_model"
    )
    # In-load probes go through the _launch_caps helper, so count it and direct calls.
    probe_calls = [
        node.lineno
        for node in ast.walk(load_model)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "probe_server_capabilities")
            or (isinstance(node.func, ast.Name) and node.func.id == "_launch_caps")
        )
    ]
    diffusion_return = max(
        node.lineno
        for node in ast.walk(load_model)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "_start_diffusion_server"
    )
    # Probes above the diffusion return must each be guarded by the feature that needs them.
    guarded = {
        node.lineno
        for branch in ast.walk(load_model)
        if isinstance(branch, ast.If)
        for node in ast.walk(branch)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "probe_server_capabilities")
            or (isinstance(node.func, ast.Name) and node.func.id == "_launch_caps")
        )
    }
    helper_body = {
        node.lineno
        for fn in ast.walk(load_model)
        if isinstance(fn, ast.FunctionDef) and fn.name == "_launch_caps"
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
    }
    unconditional = [
        ln
        for ln in probe_calls
        if ln < diffusion_return and ln not in guarded and ln not in helper_body
    ]
    assert unconditional == [], (
        f"unguarded probe calls above the diffusion return: {unconditional}; a diffusion "
        "load must not pay for a capability it never consumes"
    )


def test_the_marker_comes_from_the_launch_snapshot_not_a_probe_after_startup():
    """A probe after startup would let a degraded server dedupe forever."""
    load_model = next(
        node
        for node in ast.walk(ast.parse(inspect.getsource(mod)))
        if isinstance(node, ast.FunctionDef) and node.name == "load_model"
    )

    commit = next(
        node
        for node in ast.walk(load_model)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Attribute) and t.attr == "_capability_probe_inconclusive"
            for t in node.targets
        )
    )
    assert isinstance(commit.value, ast.Name), (
        "the marker is computed at the commit point; it must be pinned from the snapshot "
        "that built the launch command instead"
    )

    health_waits = [
        node.lineno
        for node in ast.walk(load_model)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_starts_with_checked_files"
    ]
    pins = [
        node.lineno
        for node in ast.walk(load_model)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == commit.value.id for t in node.targets)
    ]
    assert pins, "the pinned local vanished; re-pin this test"
    assert health_waits, "the startup health wait moved; re-pin this test"
    assert min(pins) < min(health_waits), (
        "the capability snapshot is pinned after the startup wait, so a slow load can "
        "still record a probe that is not the one the server was launched with"
    )


def test_a_later_successful_probe_cannot_erase_an_earlier_degrading_one():
    load_model = next(
        node
        for node in ast.walk(ast.parse(inspect.getsource(mod)))
        if isinstance(node, ast.FunctionDef) and node.name == "load_model"
    )
    helper = next(
        (
            node
            for node in ast.walk(load_model)
            if isinstance(node, ast.FunctionDef) and node.name == "_launch_caps"
        ),
        None,
    )
    assert helper is not None, "the accumulating probe helper vanished; re-pin this test"

    assigns = [
        node
        for node in ast.walk(helper)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "_launch_probe_inconclusive" for t in node.targets
        )
    ]
    assert assigns, "the helper no longer records the probe state"
    for node in assigns:
        assert isinstance(node.value, ast.Constant) and node.value.value is True, (
            "the helper assigns the probe result directly; a later conclusive probe would "
            "then erase an earlier degrading one"
        )

    outside = [
        node.lineno
        for node in ast.walk(load_model)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "_launch_probe_inconclusive" for t in node.targets
        )
        and not (helper.lineno <= node.lineno <= (helper.end_lineno or helper.lineno))
    ]
    assert (
        len(outside) == 1
    ), f"expected only the initialisation outside the helper, found {outside}"


def test_the_accumulator_latches_across_probes():
    state = {"inconclusive": False}

    def launch_caps(caps):
        if caps.get("mtp_probe_inconclusive"):
            state["inconclusive"] = True
        return caps

    launch_caps({"mtp_probe_inconclusive": True})
    launch_caps({"mtp_probe_inconclusive": False})
    assert state["inconclusive"] is True, "a later success must not erase the earlier guess"


def test_the_dspark_pre_download_gate_latches_into_the_launch_accumulator():
    tree = ast.parse(inspect.getsource(mod))
    download = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_download_dspark"
    )
    direct = [
        node.lineno
        for node in ast.walk(download)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "probe_server_capabilities"
    ]
    assert direct == [], (
        f"_download_dspark probes directly at {direct}; route it through the caller's "
        "accumulator so a guess there is not forgotten"
    )

    load_model = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "load_model"
    )
    call = next(
        node
        for node in ast.walk(load_model)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_download_dspark"
    )
    passed = {
        kw.value.id
        for kw in call.keywords
        if kw.arg == "caps_probe" and isinstance(kw.value, ast.Name)
    }
    assert passed == {
        "_launch_caps"
    }, "load_model must hand _download_dspark the accumulating probe helper"


def test_the_dspark_gate_uses_the_probe_it_is_given():
    from core.inference.llama_cpp import LlamaCppBackend

    signature = inspect.signature(LlamaCppBackend._download_dspark)
    default = signature.parameters["caps_probe"].default
    assert default is None, "caps_probe must stay optional for the standalone callers"

    seen = []

    def probe(binary):
        seen.append(binary)
        return {"supports_dspark": False, "mtp_probe_inconclusive": True}

    server = LlamaCppBackend.__new__(LlamaCppBackend)
    result = LlamaCppBackend._download_dspark(
        server,
        hf_repo = "unsloth/does-not-matter",
        near_path = None,
        binary = "/nonexistent/llama-server",
        caps_probe = probe,
    )
    assert seen == ["/nonexistent/llama-server"], "the injected probe was not consulted"
    assert result is None


def _write_head_only_drafter(path, *, with_token_embd: bool):
    import numpy as np
    from gguf import GGUFWriter

    writer = GGUFWriter(str(path), "qwen35")
    names = ["output.weight", "blk.64.nextn.eh_proj.weight"]
    if with_token_embd:
        names.insert(0, "token_embd.weight")
    for name in names:
        writer.add_tensor(name, np.zeros((2, 2), dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_repairing_an_unloadable_drafter_in_place_reloads(tmp_path):
    sidecar = _write_head_only_drafter(tmp_path / "mtp-model.gguf", with_token_embd = False)
    backend = _mtp_backend(
        _speculative_type = "ngram-mod",
        _requested_spec_mode = "auto",
        _spec_fallback_reason = "drafter_unloadable",
        _spec_drafter_kind = "mtp",
        _mtp_draft_path = None,
        _mtp_draft_suppressed_path = str(sidecar),
        _mtp_draft_suppressed_reason = "unloadable",
    )
    # Still head-only: a reload would drop the drafter again.
    assert _matches_mtp(backend, mtp_draft_path = str(sidecar), compare_mtp_draft = True) is True

    _write_head_only_drafter(tmp_path / "mtp-model.gguf", with_token_embd = True)
    assert _matches_mtp(backend, mtp_draft_path = str(sidecar), compare_mtp_draft = True) is False


def test_repairing_a_paravirtually_suppressed_drafter_does_not_reload(tmp_path):
    sidecar = _write_head_only_drafter(tmp_path / "mtp-model.gguf", with_token_embd = True)
    backend = _mtp_backend(
        _speculative_type = "ngram-mod",
        _requested_spec_mode = "auto",
        _spec_fallback_reason = "drafter_not_found",
        _spec_drafter_kind = "mtp",
        _mtp_draft_path = None,
        _mtp_draft_suppressed_path = str(sidecar),
        _mtp_draft_suppressed_reason = "paravirtual",
    )
    assert _matches_mtp(backend, mtp_draft_path = str(sidecar), compare_mtp_draft = True) is True


def test_a_drafter_dropped_as_unloadable_does_not_reload_to_refetch_it():
    """Refetching returns the same file, so the retry rule must stand down."""
    sidecar = "/cache/snapshots/abc/mtp-gemma-4-12b-it.gguf"
    backend = _mtp_backend(
        _model_identifier = "unsloth/gemma-4-12b-it-GGUF",
        _speculative_type = "ngram-mod",
        _requested_spec_mode = "auto",
        _spec_fallback_reason = "drafter_not_found",
        _spec_drafter_kind = "mtp",
        _mtp_draft_path = None,
        _mtp_draft_suppressed_path = sidecar,
    )
    assert (
        _matches(
            backend,
            gguf_path = None,
            model_identifier = "unsloth/gemma-4-12b-it-GGUF",
            hf_variant = "Q4_K_M",
            n_ctx = 8192,
            cache_type_kv = None,
            speculative_type = "auto",
            chat_template_override = None,
            extra_args = None,
            is_vision = False,
            mtp_draft_path = sidecar,
            compare_mtp_draft = True,
        )
        is True
    )


def test_positive_budget_probe_uses_resolved_launch_path(monkeypatch):
    import core.inference.llama_cpp as llama_cpp_module

    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary: {"supports_reasoning_budget": True}),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_exec_path_for_launch",
        staticmethod(lambda binary: "/runtime/bin/llama-server"),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_llama_server_env_for_binary",
        staticmethod(lambda binary: {}),
    )

    def run(cmd, **kwargs):
        return _types.SimpleNamespace(returncode = 0 if cmd[0] == "/runtime/bin/llama-server" else 1)

    monkeypatch.setattr(llama_cpp_module.subprocess, "run", run)
    caps = LlamaCppBackend.validate_reasoning_budget_capabilities(
        "/runtime/llama-server",
        extra_args = None,
        reasoning_budget = 32,
        reasoning_budget_message = "",
    )
    assert caps["supports_reasoning_budget_value:32"] is True


def test_positive_budget_probe_runs_once_per_binary_and_budget(tmp_path, monkeypatch):
    """Caps are a fresh copy on --fit-target builds: one spawn per (binary, budget, build)."""
    import core.inference.llama_cpp as llama_cpp_module

    binary = tmp_path / "llama-server"
    binary.write_bytes(b"v1")
    monkeypatch.setattr(LlamaCppBackend, "_reasoning_budget_value_cache", {}, raising = False)
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(
            lambda cls, binary = None: {
                "supports_reasoning_budget": True,
                "supports_reasoning_budget_message": True,
                "supports_fit_target": True,
            }
        ),
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_llama_server_env_for_binary", staticmethod(lambda binary: {})
    )
    spawned = []

    def _run(cmd, **kwargs):
        spawned.append(cmd[2])
        return _types.SimpleNamespace(returncode = 0 if cmd[2] == "512" else 1, stdout = "", stderr = "")

    monkeypatch.setattr(llama_cpp_module.subprocess, "run", _run)

    def _validate(budget):
        return LlamaCppBackend.validate_reasoning_budget_capabilities(
            str(binary),
            extra_args = None,
            reasoning_budget = budget,
            reasoning_budget_message = "",
        )

    for _ in range(3):
        assert _validate(512)["supports_reasoning_budget_value:512"] is True
    assert spawned == ["512"]
    for _ in range(2):
        with pytest.raises(ValueError, match = "does not accept positive reasoning budgets"):
            _validate(64)
    assert spawned == ["512", "64"]
    binary.write_bytes(b"v2 build")
    assert _validate(512)["supports_reasoning_budget_value:512"] is True
    assert spawned == ["512", "64", "512"]


def test_positive_budget_probe_error_is_not_remembered(tmp_path, monkeypatch):
    import core.inference.llama_cpp as llama_cpp_module

    binary = tmp_path / "llama-server"
    binary.write_bytes(b"v1")
    monkeypatch.setattr(LlamaCppBackend, "_reasoning_budget_value_cache", {}, raising = False)
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {"supports_reasoning_budget": True}),
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_llama_server_env_for_binary", staticmethod(lambda binary: {})
    )
    outcomes = [llama_cpp_module.subprocess.TimeoutExpired("llama-server", 10), -11, 0xC0000005, 0]

    def _run(cmd, **kwargs):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _types.SimpleNamespace(returncode = outcome, stdout = "", stderr = "")

    monkeypatch.setattr(llama_cpp_module.subprocess, "run", _run)
    kwargs = dict(extra_args = None, reasoning_budget = 256, reasoning_budget_message = "")
    for _ in range(3):
        with pytest.raises(ValueError):
            LlamaCppBackend.validate_reasoning_budget_capabilities(str(binary), **kwargs)
    caps = LlamaCppBackend.validate_reasoning_budget_capabilities(str(binary), **kwargs)
    assert caps["supports_reasoning_budget_value:256"] is True
    assert outcomes == []
