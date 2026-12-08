# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A DFlash sidecar drafts its own default depth when nothing names one: 3 on discrete CUDA (resident or with
the routed experts spilled to host RAM), 5 on an integrated SoC ("unified"), 3 on every backend not measured
yet, always clamped to the drafter's trained block size - 1. Before, a DFlash load fell through to the MTP depth
rule (2 for Qwen4). A user depth still wins, and MTP loads keep the MTP rule."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_drafter_launch_flags import _backend as _flags_backend  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402


def _gguf_str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _dflash_gguf(path: Path, block_size = 8) -> str:
    """A header-only GGUF v3 with general.architecture = dflash and, unless None, dflash.block_size."""
    kvs = [_gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("dflash")]
    if block_size is not None:
        kvs.append(_gguf_str("dflash.block_size") + struct.pack("<II", 4, block_size))
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
    return str(path)


def _depth(flags):
    return int(flags[flags.index("--spec-draft-n-max") + 1])


def _dflash_flags(
    monkeypatch,
    tmp_path,
    *,
    backend_kind,
    spilled = False,
    spec_draft_n_max = None,
    block_size = 8,
):
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: backend_kind)
    drafter = _dflash_gguf(tmp_path / "dflash-Qwen4-test-Q8_0.gguf", block_size)
    flags = backend._build_speculative_flags(
        speculative_type = "dflash",
        spec_draft_n_max = spec_draft_n_max,
        extra_args = None,
        model_identifier = "org/qwen4-test-gguf",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
        dflash_draft_path = drafter,
        spilled = spilled,
    )
    return backend, flags


def test_the_measured_depths():
    assert lc._DFLASH_DRAFT_N_MAX_RESIDENT == {"cuda": 3, "unified": 5}
    assert lc._DFLASH_DRAFT_N_MAX_SPILLED == 3
    assert lc._DFLASH_DRAFT_N_MAX_FALLBACK == 3


@pytest.mark.parametrize(
    "backend_kind, spilled, expected",
    [
        ("cuda", False, 3),
        ("cuda", True, 3),
        ("unified", False, 5),
        ("rocm", False, 3),
        ("vulkan", False, 3),
        ("metal", False, 3),
        ("sycl", False, 3),
        ("rocm", True, 3),
    ],
)
def test_the_launch_drafts_the_class_depth(monkeypatch, tmp_path, backend_kind, spilled, expected):
    backend, flags = _dflash_flags(
        monkeypatch, tmp_path, backend_kind = backend_kind, spilled = spilled
    )
    assert "draft-dflash" in flags
    assert _depth(flags) == expected
    assert backend._speculative_type == "draft-dflash"


@pytest.mark.parametrize("block_size, expected", [(4, 3), (2, 1), (8, 5), (16, 5), (None, 5)])
def test_the_depth_is_clamped_to_the_block(tmp_path, block_size, expected):
    drafter = _dflash_gguf(tmp_path / "dflash-x-Q8_0.gguf", block_size)
    assert lc._dflash_default_draft_n_max(drafter, backend = "unified", spilled = False) == expected


def test_the_clamp_reaches_the_launch(monkeypatch, tmp_path):
    _backend, flags = _dflash_flags(monkeypatch, tmp_path, backend_kind = "unified", block_size = 4)
    assert _depth(flags) == 3


def test_an_unreadable_drafter_keeps_the_class_depth(tmp_path):
    bad = tmp_path / "dflash-x-Q8_0.gguf"
    bad.write_bytes(b"not a gguf")
    assert lc._dflash_block_size(str(bad)) is None
    assert lc._dflash_default_draft_n_max(str(bad), backend = "cuda", spilled = False) == 3
    assert lc._dflash_default_draft_n_max(None, backend = "unified", spilled = False) == 5


def test_the_block_size_is_read_from_the_header(tmp_path):
    assert lc._dflash_block_size(_dflash_gguf(tmp_path / "dflash-x-Q8_0.gguf", 8)) == 8


@pytest.mark.parametrize("backend_kind", ["cuda", "unified", "metal"])
def test_a_user_depth_wins(monkeypatch, tmp_path, backend_kind):
    _backend, flags = _dflash_flags(
        monkeypatch, tmp_path, backend_kind = backend_kind, spec_draft_n_max = 7
    )
    assert _depth(flags) == 7


def test_mtp_loads_keep_the_mtp_rule(monkeypatch):
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    backend._nextn_predict_layers = 1  # an embedded MTP head
    called = []
    monkeypatch.setattr(lc, "_dflash_default_draft_n_max", lambda *a, **k: called.append(1) or 99)
    flags = backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "org/qwen4-test-gguf",
        model_path = None,
        gpus = True,
        binary = "/fake/llama-server",
    )
    assert "draft-mtp" in flags
    assert _depth(flags) == lc._QWEN4_MTP_DRAFT_N_MAX
    assert not called


def test_cpu_only_keeps_the_mtp_rule(monkeypatch, tmp_path):
    backend = _flags_backend(monkeypatch)
    backend._architecture = "qwen4exp"
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: "cuda")
    flags = backend._build_speculative_flags(
        speculative_type = "dflash",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "org/qwen4-test-gguf",
        model_path = None,
        gpus = False,
        binary = "/fake/llama-server",
        dflash_draft_path = _dflash_gguf(tmp_path / "dflash-Qwen4-test-Q8_0.gguf"),
    )
    assert "draft-dflash" in flags
    assert _depth(flags) == lc._QWEN4_MTP_DRAFT_N_MAX


@pytest.mark.parametrize("backend_kind, expected", [("cuda", 3), ("unified", 5)])
def test_the_fit_prices_the_dflash_depth(monkeypatch, tmp_path, backend_kind, expected):
    """load_model reserves the drafter at the depth the child drafts, not the MTP rule's 2."""
    import _sidecar_fit_helpers as h  # noqa: PLC0415

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)
    backend, gguf = h.cuda_backend(tmp_path, draft_key = "dflash")
    backend._architecture = "qwen4exp"
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary = None: backend_kind)
    priced = []

    def estimate(
        n_ctx,
        spec_draft_n_max = None,
        **kw,
    ):
        priced.append(spec_draft_n_max)
        return 1024

    backend._estimate_mtp_overhead_bytes = estimate
    cmd = h.placement._launch(
        backend,
        gguf,
        speculative_type = "dflash",
        dflash_draft_path = _dflash_gguf(tmp_path / "dflash-Qwen4-test-Q8_0.gguf"),
        model_identifier = "org/qwen4-test-gguf",
    )["cmd"]
    assert "draft-dflash" in cmd
    assert priced and set(priced) == {expected}
    assert _depth(cmd) == expected
