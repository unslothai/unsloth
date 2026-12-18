# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto skips NemoChonk draft-mtp on the b13171-mix prebuilts that crash on it; no GPU or binary."""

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
_NEWER = {"published_repo": "unslothai/llama.cpp", "release_tag": "b13200-mix-0123abc"}


def _install(monkeypatch, marker, build):
    monkeypatch.setattr(freshness, "read_install_marker", lambda _binary: marker)
    monkeypatch.setattr(
        LlamaCppBackend, "probe_build_number", classmethod(lambda cls, binary = None: build)
    )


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


def _spec(backend, mode = "auto"):
    flags = backend._build_speculative_flags(
        speculative_type = mode,
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = _MODEL,
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    return flags[flags.index("--spec-type") + 1] if "--spec-type" in flags else None


@pytest.mark.parametrize(
    ("marker", "build"),
    [
        (_BAD, 13171),
        (_BAD, None),  # --version probe failed: the tag still names the bad build
        ({"published_repo": "unslothai/llama.cpp"}, None),  # unknown build counts as affected
        ({"upstream_tag": "b13146-mix-b2e591c"}, 13146),  # bundle-only marker, older mix
    ],
)
def test_auto_drops_mtp_on_an_affected_prebuilt(monkeypatch, marker, build):
    _install(monkeypatch, marker, build)
    backend = _resolver(monkeypatch)
    assert _spec(backend) == "ngram-mod"
    assert backend.speculative_type == "ngram-mod"
    assert backend.spec_fallback_reason == "binary_outdated"


def test_auto_without_ngram_mod_runs_no_speculation(monkeypatch):
    _install(monkeypatch, _BAD, 13171)
    backend = _resolver(monkeypatch, ngram = False)
    assert _spec(backend) is None
    assert backend.spec_fallback_reason == "binary_outdated"


@pytest.mark.parametrize(
    ("marker", "build"),
    [
        (_NEWER, 13200),
        (None, 13171),  # upstream ggml-org build: no Unsloth marker
        (None, None),
    ],
)
def test_auto_keeps_mtp_on_newer_or_upstream_builds(monkeypatch, marker, build):
    _install(monkeypatch, marker, build)
    backend = _resolver(monkeypatch)
    assert _spec(backend) == "draft-mtp"
    assert backend.spec_fallback_reason is None


@pytest.mark.parametrize(
    ("mode", "spec_type"), [("mtp", "draft-mtp"), ("mtp+ngram", "ngram-mod,draft-mtp")]
)
def test_forced_mtp_still_engages_on_an_affected_prebuilt(monkeypatch, mode, spec_type):
    _install(monkeypatch, _BAD, 13171)
    backend = _resolver(monkeypatch)
    assert _spec(backend, mode) == spec_type
    assert backend.spec_fallback_reason is None


def test_other_mtp_archs_keep_mtp_on_an_affected_prebuilt(monkeypatch):
    _install(monkeypatch, _BAD, 13171)
    backend = _resolver(monkeypatch, arch = "qwen35moe")
    assert _spec(backend) == "draft-mtp"
    assert backend.spec_fallback_reason is None


def _auto_fit(tmp_path, monkeypatch, marker, build):
    """(argv, MTP reserves the fit saw) for an Auto NemoChonk launch."""
    _install(monkeypatch, marker, build)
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
    cmd, charged = _auto_fit(tmp_path, monkeypatch, _BAD, 13171)
    assert "draft-mtp" not in " ".join(cmd)
    assert set(charged) == {0}


def test_fit_still_reserves_mtp_on_a_newer_prebuilt(tmp_path, monkeypatch):
    cmd, charged = _auto_fit(tmp_path, monkeypatch, _NEWER, 13200)
    assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
    assert max(charged) > 0


def test_last_bad_build_constant():
    assert lc._NEMOCHONK_MTP_LAST_BAD_PREBUILT_BUILD == 13171
