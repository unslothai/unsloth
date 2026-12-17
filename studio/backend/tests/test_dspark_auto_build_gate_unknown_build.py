# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto DSpark on a source-built llama-server that reports no build number.

llama.cpp stamps "version: 0 (unknown)" when git is missing at configure time (a source tarball) and
build 1 for a --depth 1 clone; neither may read as a pre-fix build."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_mtp_detection import LlamaCppBackend  # noqa: E402 (stubs are installed on import)

import core.inference.llama_cpp as llama_cpp  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason = "the fake llama-server is a shell script"
)


def _fake_server(
    root: Path,
    version_line: str,
    gpu: str = "cuda",
) -> Path:
    binary = root / "llama-server"
    binary.write_text(
        "#!/bin/sh\n"
        f"echo '{version_line}' >&2\n"
        "echo 'built with GNU 13.3.0 for Linux x86_64' >&2\n"
    )
    binary.chmod(0o755)
    for name in ("base", "cpu", gpu):
        (root / f"libggml-{name}.so").write_bytes(b"")
    return binary


def _auto_wins(binary: Path) -> bool:
    return LlamaCppBackend()._dspark_wins_auto(
        binary = str(binary),
        dspark_draft_path = "/fake/dspark-model-Q8_0.gguf",
        spec_canon = "auto",
        extra_args = None,
        caps = lambda binary: {"supports_dspark": True},
    )


@pytest.mark.parametrize(
    "version_line",
    ["version: 0 (unknown)", "version: 1 (a1b2c3d)"],
    ids = ["build0_commit_unknown", "shallow_clone_build1"],
)
@pytest.mark.parametrize("gpu", ["cuda", "hip", "vulkan"])
def test_source_build_without_a_build_number_keeps_auto_dspark(
    monkeypatch, tmp_path, version_line, gpu
):
    monkeypatch.delenv("GGML_BACKEND_PATH", raising = False)
    binary = _fake_server(tmp_path, version_line, gpu)
    assert LlamaCppBackend.probe_build_number(str(binary)) is None
    assert LlamaCppBackend._dspark_auto_build_allowed(str(binary)) is True
    assert _auto_wins(binary) is True


def test_a_known_pre_fix_build_is_still_gated(monkeypatch, tmp_path):
    monkeypatch.delenv("GGML_BACKEND_PATH", raising = False)
    binary = _fake_server(tmp_path, "version: 12776 (ef2df21)")
    assert LlamaCppBackend.probe_build_number(str(binary)) == 12776
    assert _auto_wins(binary) is False


def test_a_known_fixed_build_keeps_auto_dspark(monkeypatch, tmp_path):
    monkeypatch.delenv("GGML_BACKEND_PATH", raising = False)
    binary = _fake_server(tmp_path, f"version: {llama_cpp._DSPARK_AUTO_MIN_BUILD} (034de92)")
    assert _auto_wins(binary) is True
