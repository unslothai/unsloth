# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""NemoChonk draft-mtp is slower than no speculation on current llama.cpp, so Auto keeps ngram-mod."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import core.inference.llama_cpp as lc  # noqa: E402
from test_nemochonk_mtp_prebuilt_guard import _R14_1, _install, _resolver, _spec  # noqa: E402

_FIXED = {"published_repo": "unslothai/llama.cpp", "release_tag": "b13171-mix-ed41b12"}


@pytest.mark.parametrize("marker", [_FIXED, _R14_1, {}])
def test_auto_keeps_ngram_mod_on_a_fixed_build(monkeypatch, marker):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    _install(monkeypatch, marker, fixed_lib = True)
    backend = _resolver(monkeypatch)
    assert _spec(backend) == "ngram-mod"
    assert backend.spec_fallback_reason == "mla_mtp_disabled"


def test_auto_without_ngram_mod_runs_no_speculation(monkeypatch):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    _install(monkeypatch, _FIXED, fixed_lib = True)
    backend = _resolver(monkeypatch, ngram = False)
    assert _spec(backend) is None
    assert backend.spec_fallback_reason == "mla_mtp_disabled"


@pytest.mark.parametrize("value", ["1", "true", "on"])
def test_env_restores_auto_mtp(monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_AUTO_MTP", value)
    _install(monkeypatch, _FIXED, fixed_lib = True)
    backend = _resolver(monkeypatch)
    assert _spec(backend) == "draft-mtp"
    assert backend.spec_fallback_reason is None


@pytest.mark.parametrize(
    ("mode", "spec_type"), [("mtp", "draft-mtp"), ("mtp+ngram", "ngram-mod,draft-mtp")]
)
def test_forced_mtp_still_engages(monkeypatch, mode, spec_type):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    _install(monkeypatch, _FIXED, fixed_lib = True)
    backend = _resolver(monkeypatch)
    assert _spec(backend, mode) == spec_type


@pytest.mark.parametrize("arch", ["qwen4exp", "qwen35moe", "deepseek41"])
def test_other_archs_are_untouched(monkeypatch, arch):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    backend = _resolver(monkeypatch, arch = arch)
    assert backend._auto_mtp_slower_than_ngram() is False


def test_policy_helper(monkeypatch):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    assert lc._slow_arch_mtp_auto_enabled() is False
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_AUTO_MTP", "0")
    assert lc._slow_arch_mtp_auto_enabled() is False
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_AUTO_MTP", "1")
    assert lc._slow_arch_mtp_auto_enabled() is True


@pytest.mark.parametrize("marker", [_FIXED, _R14_1, {}])
def test_auto_keeps_mtp_when_libllama_has_the_rollback(monkeypatch, marker):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    _install(monkeypatch, marker, fixed_lib = True)
    monkeypatch.setattr(lc, "_llama_lib_has_nemochonk_rollback", lambda _binary: True)
    backend = _resolver(monkeypatch)
    assert _spec(backend) == "draft-mtp"
    assert backend.spec_fallback_reason is None


def test_rollback_marker_matches_the_pin_log_line(tmp_path):
    lib = tmp_path / "libllama.so"
    lib.write_bytes(
        b"\x00junk\x00%s: NemoChonk GDP layers roll back rejected drafts in place\n\x00"
    )
    assert lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE)
    lib.write_bytes(b"\x00NemoChonk MTP draft context keeps its indexer cache\x00")
    assert not lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE)


def test_rollback_probe_failure_keeps_ngram_mod(monkeypatch):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    backend = _resolver(monkeypatch)

    def boom(*_a, **_k):
        raise OSError("no binary")

    monkeypatch.setattr(backend, "_exec_path_for_launch", boom)
    assert backend._auto_mtp_slower_than_ngram("/fake/llama-server") is True


@pytest.mark.parametrize("has_line", [True, False])
def test_auto_reads_the_rollback_line_from_libllama(monkeypatch, tmp_path, has_line):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    _install(monkeypatch, _FIXED, fixed_lib = True)
    line = b"NemoChonk GDP layers roll back rejected drafts in place" if has_line else b"other"
    (tmp_path / "libllama.so").write_bytes(b"\x00" + line + b"\x00")
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda _binary: tmp_path)
    backend = _resolver(monkeypatch)
    monkeypatch.setattr(backend, "_find_llama_server_binary", lambda **_k: "/fake/llama-server")
    assert _spec(backend) == ("draft-mtp" if has_line else "ngram-mod")


_FILE = "/m/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"


def _on(
    monkeypatch,
    chip,
    platform = "darwin",
    file = _FILE,
    **kw,
):
    monkeypatch.setattr(lc, "_llama_lib_has_nemochonk_rollback", lambda _binary: True)
    backend = _resolver(monkeypatch, **kw)
    backend._gguf_path = file
    monkeypatch.setattr(lc.sys, "platform", platform)
    monkeypatch.setattr(lc, "_apple_sysctl", lambda *_a, **_k: chip)
    return backend


@pytest.mark.parametrize("chip", ["Apple M5", "Apple M5 Pro", "Apple M5 Max"])
def test_auto_leaves_the_drafter_out_on_an_m5(monkeypatch, chip):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    _install(monkeypatch, _FIXED, fixed_lib = True)
    backend = _on(monkeypatch, chip)
    assert _spec(backend) == "ngram-mod"
    assert backend.spec_fallback_reason == "mla_mtp_disabled"
    assert _spec(_on(monkeypatch, chip), "mtp") == "draft-mtp"
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_AUTO_MTP", "1")
    assert _spec(_on(monkeypatch, chip)) == "draft-mtp"


@pytest.mark.parametrize(
    ("chip", "kw"),
    [
        ("Apple M4 Max", {}),
        ("Apple M3 Ultra", {}),
        ("Apple M50", {}),
        (None, {}),
        ("Apple M5 Max", {"platform": "linux"}),
        ("Apple M5 Max", {"arch": "qwen4exp"}),
        ("Apple M5 Max", {"file": _FILE.replace("UD-IQ2_XXS", "UD-Q4_K_XL")}),
        ("Apple M5 Max", {"file": _FILE.replace("Nano-95B-A7B", "Flash-422B-A24B")}),
        ("Apple M5 Max", {"file": None}),
    ],
)
def test_other_chips_models_and_files_keep_the_drafter(monkeypatch, chip, kw):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    backend = _on(monkeypatch, chip, **kw)
    assert backend._auto_mtp_slower_than_ngram("/fake/llama-server") is False


@pytest.mark.parametrize(
    ("file", "reason"),
    [
        (_FILE, "Apple M5"),
        (_FILE.replace("UD-IQ2_XXS", "UD-Q4_K_XL"), "no recurrent-state rollback"),
    ],
)
def test_the_log_names_what_made_auto_leave_the_drafter_out(monkeypatch, file, reason):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_AUTO_MTP", raising = False)
    _install(monkeypatch, _FIXED, fixed_lib = True)
    backend = _on(monkeypatch, "Apple M5 Max", file = file)
    monkeypatch.setattr(lc, "_llama_lib_has_nemochonk_rollback", lambda _binary: False)
    lines = []
    monkeypatch.setattr(
        lc.logger, "info", lambda msg, *a, **_k: lines.append(msg % a if a else msg)
    )
    assert _spec(backend) == "ngram-mod"
    assert any(reason in line for line in lines if "slower than no speculation" in line)
