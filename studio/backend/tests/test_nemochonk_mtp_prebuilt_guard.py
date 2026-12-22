# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_llama_cpp_placement import _hybrid_reserve_backend, _launch  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402
import utils.llama_cpp_freshness as freshness  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

_MODEL = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"
_BAD = {"published_repo": "unslothai/llama.cpp", "release_tag": "b13171-mix-8dc11a8"}
_R14_1 = {"published_repo": "unslothai/llama.cpp", "release_tag": "b13171-mix-0000000"}
_NEXT = {"published_repo": "unslothai/llama.cpp", "release_tag": "b13500-mix-0000000"}
_FIX_LINE = b"%s: NemoChonk MTP draft context keeps its indexer cache\n"


@pytest.fixture(autouse = True)
def _auto_mtp_policy_on(monkeypatch):
    # These cases cover the crash gate; the speed policy (Auto ngram-mod by default) is in test_nemochonk_auto_mtp_policy.py.
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_AUTO_MTP", "1")


def _install(
    monkeypatch,
    marker,
    *,
    fixed_lib = False,
):
    monkeypatch.setattr(freshness, "read_install_marker", lambda _binary: marker)
    monkeypatch.setattr(lc, "_llama_lib_has_nemochonk_mtp_fix", lambda _binary: fixed_lib)


def _resolver(
    monkeypatch,
    *,
    arch = "nemochonk",
    ngram = True,
):
    caps = {
        "found": True,
        "mtp_token": "draft-mtp",
        "supports_mtp": True,
        "mtp_probe_inconclusive": False,
        "ngram_mod_flavor": "new" if ngram else None,
        "supports_ngram_mod": ngram,
        "spec_draft_n_max_flag": "--spec-draft-n-max",
    }
    monkeypatch.setattr(
        LlamaCppBackend, "probe_server_capabilities", classmethod(lambda cls, binary = None: caps)
    )
    backend = LlamaCppBackend()
    backend._nextn_predict_layers = 1
    backend._kv_lora_rank = None
    backend._architecture = arch
    return backend


def _flags(
    backend,
    mode = "auto",
    **kw,
):
    return backend._build_speculative_flags(
        speculative_type = mode,
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        **kw,
    )


def _spec(
    backend,
    mode = "auto",
    **kw,
):
    flags = _flags(backend, mode, **kw)
    return flags[flags.index("--spec-type") + 1] if "--spec-type" in flags else None


@pytest.mark.parametrize("key", ["release_tag", "binary_release_tag", "tag"])
def test_auto_drops_mtp_on_the_broken_release(monkeypatch, key):
    _install(monkeypatch, {key: "b13171-mix-8dc11a8"})
    backend = _resolver(monkeypatch)
    assert _spec(backend) == "ngram-mod"
    assert backend.speculative_type == "ngram-mod"
    assert backend.spec_fallback_reason == "binary_outdated"


def test_auto_without_ngram_mod_runs_no_speculation(monkeypatch):
    _install(monkeypatch, _BAD)
    backend = _resolver(monkeypatch, ngram = False)
    assert _spec(backend) is None
    assert backend.spec_fallback_reason == "binary_outdated"


@pytest.mark.parametrize("marker", [_BAD, _NEXT, {"release_tag": "b13500-mix-abcdef1"}])
def test_auto_keeps_mtp_when_libllama_has_the_fix(monkeypatch, marker):
    _install(monkeypatch, marker, fixed_lib = True)
    backend = _resolver(monkeypatch)
    assert _spec(backend) == "draft-mtp"
    assert backend.spec_fallback_reason is None


@pytest.mark.parametrize(
    "marker",
    [
        _NEXT,
        {"release_tag": "b13600-mix-1234abc"},
        {"published_repo": "unslothai/llama.cpp", "release_tag": "custom"},
    ],
)
def test_auto_drops_mtp_on_fork_prebuilts_without_the_fix(monkeypatch, marker):
    _install(monkeypatch, marker)
    backend = _resolver(monkeypatch)
    assert _spec(backend) == "ngram-mod"
    assert backend.spec_fallback_reason == "binary_outdated"


@pytest.mark.parametrize(
    "marker",
    [
        None,
        {},
        {"upstream_tag": "b13171-mix-8dc11a8"},
        {"tag": "b13500"},
        {
            "published_repo": "unslothai/llama.cpp",
            "binary_repo": "ggml-org/llama.cpp",
            "binary_release_tag": "b13500",
        },
    ],
)
def test_auto_keeps_mtp_on_upstream_and_source_builds(monkeypatch, marker):
    _install(monkeypatch, marker)
    backend = _resolver(monkeypatch)
    assert _spec(backend) == "draft-mtp"
    assert backend.spec_fallback_reason is None


def test_fixed_release_allowlist_overrides_a_missing_marker(monkeypatch):
    _install(monkeypatch, _NEXT)
    monkeypatch.setattr(lc, "_NEMOCHONK_MTP_FIXED_RELEASES", frozenset({"b13500-mix-0000000"}))
    backend = _resolver(monkeypatch)
    assert _spec(backend) == "draft-mtp"


@pytest.mark.parametrize(("fixed_lib", "spec_type"), [(True, "draft-mtp"), (False, "ngram-mod")])
def test_auto_attaches_the_separate_mtp_drafter_only_with_the_fix(
    tmp_path, monkeypatch, fixed_lib, spec_type
):
    """The NemoChonk GGUFs carry no head (no nextn_predict_layers); MTP runs from the root mtp-*.gguf."""
    drafter = tmp_path / "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
    drafter.write_bytes(b"GGUF")
    _install(monkeypatch, _NEXT, fixed_lib = fixed_lib)
    backend = _resolver(monkeypatch)
    backend._nextn_predict_layers = 0
    flags = _flags(backend, mtp_draft_path = str(drafter))
    assert flags[flags.index("--spec-type") + 1] == spec_type
    if fixed_lib:
        assert flags[flags.index("--model-draft") + 1] == str(drafter)
    else:
        assert "--model-draft" not in flags


def _fake_install(tmp_path, lib_bytes):
    install = tmp_path / "llama.cpp"
    install.mkdir(parents = True)
    server = install / "llama-server"
    server.write_text("#!/bin/sh\n")
    server.chmod(0o755)
    (install / "libllama.so").write_bytes(b"\x7fELF" + lib_bytes)
    return str(server)


@pytest.mark.parametrize(
    ("lib_bytes", "expected"),
    [
        (b"x\0" + _FIX_LINE + b"\0y", True),
        (b"x\0create_memory: indexer cache\0y", False),
    ],
)
def test_libllama_marker_scan(tmp_path, lib_bytes, expected):
    assert lc._llama_lib_has_nemochonk_mtp_fix(_fake_install(tmp_path, lib_bytes)) is expected


def test_libllama_marker_scan_fails_closed():
    assert lc._llama_lib_has_nemochonk_mtp_fix(None) is False
    assert lc._llama_lib_has_nemochonk_mtp_fix("/nonexistent/dir/llama-server") is False


def test_real_libllama_with_the_marker_keeps_mtp(tmp_path, monkeypatch):
    monkeypatch.setattr(freshness, "read_install_marker", lambda _binary: _NEXT)
    binary = _fake_install(tmp_path, b"x\0" + _FIX_LINE + b"\0")
    backend = _resolver(monkeypatch)
    monkeypatch.setattr(backend, "_exec_path_for_launch", lambda b: b)
    assert backend._auto_mtp_crashes_prebuilt(binary) is False
    unmarked = _fake_install(tmp_path / "next", b"x\0")
    assert backend._auto_mtp_crashes_prebuilt(unmarked) is True
    monkeypatch.setattr(freshness, "read_install_marker", lambda _binary: _BAD)
    other = _fake_install(tmp_path / "old", b"x\0")
    assert backend._auto_mtp_crashes_prebuilt(other) is True


@pytest.mark.parametrize(
    ("mode", "spec_type"), [("mtp", "draft-mtp"), ("mtp+ngram", "ngram-mod,draft-mtp")]
)
def test_forced_mtp_still_engages_on_an_affected_prebuilt(monkeypatch, mode, spec_type):
    _install(monkeypatch, _BAD)
    backend = _resolver(monkeypatch)
    assert _spec(backend, mode) == spec_type
    assert backend.spec_fallback_reason is None


def test_other_mtp_archs_keep_mtp_on_an_affected_prebuilt(monkeypatch):
    _install(monkeypatch, _BAD)
    backend = _resolver(monkeypatch, arch = "qwen35moe")
    assert _spec(backend) == "draft-mtp"
    assert backend.spec_fallback_reason is None


def _auto_fit(
    tmp_path,
    monkeypatch,
    marker,
    *,
    fixed_lib = False,
):
    _install(monkeypatch, marker, fixed_lib = fixed_lib)
    backend, gguf, _sidecar = _hybrid_reserve_backend(tmp_path)
    read_metadata = backend._read_gguf_metadata

    def nemochonk_metadata(path):
        read_metadata(path)
        backend._architecture = "nemochonk"

    backend._read_gguf_metadata = nemochonk_metadata
    charged = []
    fit = backend._fit_context_to_vram

    def recording_fit(requested, *args, **kwargs):
        fn = kwargs.get("mtp_overhead_fn")
        charged.append(0 if fn is None else int(fn(requested) or 0))
        return fit(requested, *args, **kwargs)

    backend._fit_context_to_vram = recording_fit
    cmd = _launch(
        backend, gguf, model_identifier = _MODEL, n_ctx = 8192, n_parallel = 4, speculative_type = "auto"
    )["cmd"]
    assert charged, "the fit never ran, so this proves nothing"
    return cmd, charged


def test_fit_reserves_no_mtp_when_auto_drops_it(tmp_path, monkeypatch):
    cmd, charged = _auto_fit(tmp_path, monkeypatch, _BAD)
    assert "draft-mtp" not in " ".join(cmd)
    assert set(charged) == {0}


def test_fit_reserves_no_mtp_on_the_next_release_without_the_marker(tmp_path, monkeypatch):
    cmd, charged = _auto_fit(tmp_path, monkeypatch, _NEXT)
    assert "draft-mtp" not in " ".join(cmd)
    assert set(charged) == {0}


def test_fit_still_reserves_mtp_on_a_fixed_release(tmp_path, monkeypatch):
    cmd, charged = _auto_fit(tmp_path, monkeypatch, _NEXT, fixed_lib = True)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert max(charged) > 0


def test_only_the_r14_release_is_listed():
    assert lc._NEMOCHONK_MTP_BROKEN_RELEASES == frozenset({"b13171-mix-8dc11a8"})
    assert lc._NEMOCHONK_MTP_FIXED_RELEASES == frozenset()


def test_newer_base_with_only_the_rollback_line_keeps_auto_mtp(tmp_path, monkeypatch):
    # Upstream bases from b13487 on carry the crash fix in new code, without the fork's own line.
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP")
    monkeypatch.setattr(freshness, "read_install_marker", lambda _binary: _NEXT)
    rollback = b"%s: NemoChonk GDP layers roll back rejected drafts in place\n"
    binary = _fake_install(tmp_path, b"x\0" + rollback)
    backend = _resolver(monkeypatch)
    monkeypatch.setattr(backend, "_exec_path_for_launch", lambda b: b)
    assert lc._llama_lib_has_nemochonk_mtp_fix(binary) is False
    assert backend._auto_mtp_crashes_prebuilt(binary) is False
    assert backend._auto_mtp_slower_than_ngram(binary) is False
