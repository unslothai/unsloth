# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The DiffusionGemma runner lookup, and the load error that names what it could not find."""

from __future__ import annotations

import os
import sys
import types as _types
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

_loggers_stub = _types.ModuleType("loggers")
_loggers_stub.get_logger = lambda name: __import__("logging").getLogger(name)
sys.modules.setdefault("loggers", _loggers_stub)

_structlog_stub = _types.ModuleType("structlog")
_structlog_stub.get_logger = lambda *a, **k: __import__("logging").getLogger("stub")
sys.modules.setdefault("structlog", _structlog_stub)

import httpx  # noqa: F401

from core.inference.llama_cpp import LlamaCppBackend

_NAME = "llama-diffusion-gemma-visual-server" + (".exe" if os.name == "nt" else "")
_SERVER = "llama-server" + (".exe" if os.name == "nt" else "")
_SHIM = (["python", "-m", "shim"], None)


def _backend(
    monkeypatch,
    install,
    *,
    shim = _SHIM,
    server = None,
):
    """llama-server at the install root unless ``server`` says where it is."""
    monkeypatch.delenv("DG_VISUAL_BIN", raising = False)
    monkeypatch.delenv("UNSLOTH_DG_SHIM", raising = False)
    server = server or install / "llama-server"
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda include_denied = False: str(server)),
    )
    monkeypatch.setattr(LlamaCppBackend, "_find_diffusion_shim", staticmethod(lambda: shim))
    return LlamaCppBackend()


def _place(path: Path) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text("")
    return path


@pytest.mark.parametrize("rel", [_NAME, f"build/bin/{_NAME}", f"build/bin/Release/{_NAME}"])
def test_binary_is_found_in_every_install_layout(monkeypatch, tmp_path, rel):
    binary = _place(tmp_path / rel)
    assets = _backend(monkeypatch, tmp_path)._find_diffusion_assets()
    assert assets == (_SHIM[0], str(binary), None)


def test_missing_binary_names_it_and_every_path_searched(monkeypatch, tmp_path):
    backend = _backend(monkeypatch, tmp_path)
    assert backend._find_diffusion_assets() is None
    msg = backend._diffusion_assets_missing_message()
    for searched in (
        tmp_path / _NAME,
        tmp_path / "build" / "bin" / _NAME,
        tmp_path / "build" / "bin" / "Release" / _NAME,
    ):
        assert str(searched) in msg
    assert "shim" not in msg


@pytest.mark.parametrize(
    "server_rel, expected_rel",
    [
        ("build/bin/llama-server", "build/bin"),  # source build
        ("build/bin/Release/llama-server.exe", "build/bin/Release"),  # Windows install
    ],
)
def test_missing_binary_suggests_the_directory_llama_server_runs_from(
    monkeypatch, tmp_path, server_rel, expected_rel
):
    server = _place(tmp_path / server_rel)
    msg = _backend(monkeypatch, tmp_path, server = server)._diffusion_assets_missing_message()
    assert f"place it at {tmp_path / expected_rel / _NAME}," in msg


def test_missing_binary_follows_the_prebuilt_root_symlink_into_build_bin(monkeypatch, tmp_path):
    real = _place(tmp_path / "build" / "bin" / _SERVER)
    try:
        (tmp_path / _SERVER).symlink_to(real)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    msg = _backend(monkeypatch, tmp_path)._diffusion_assets_missing_message()
    assert f"place it at {tmp_path / 'build' / 'bin' / _NAME}," in msg


def test_missing_shim_names_only_the_shim(monkeypatch, tmp_path):
    _place(tmp_path / "build" / "bin" / _NAME)
    backend = _backend(monkeypatch, tmp_path, shim = None)
    assert backend._find_diffusion_assets() is None
    msg = backend._diffusion_assets_missing_message()
    assert "shim is missing" in msg
    assert _NAME not in msg


def test_dg_visual_bin_that_is_not_a_file_is_reported_without_a_fallback(monkeypatch, tmp_path):
    _place(tmp_path / "build" / "bin" / _NAME)
    backend = _backend(monkeypatch, tmp_path)
    bogus = tmp_path / "nowhere" / _NAME
    monkeypatch.setenv("DG_VISUAL_BIN", str(bogus))
    assert backend._find_diffusion_assets() is None
    assert f"DG_VISUAL_BIN is set to {bogus}, which is not a file" in (
        backend._diffusion_assets_missing_message()
    )


def test_nothing_found_reports_both_parts(monkeypatch, tmp_path):
    backend = _backend(monkeypatch, tmp_path, shim = None)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_find_llama_server_binary",
        staticmethod(lambda include_denied = False: None),
    )
    bogus = tmp_path / "shim.py"
    monkeypatch.setenv("UNSLOTH_DG_SHIM", str(bogus))
    msg = backend._diffusion_assets_missing_message()
    assert "no llama.cpp install with llama-server was found" in msg
    assert "; the DiffusionGemma shim is missing" in msg
    assert f"(UNSLOTH_DG_SHIM={bogus} is not a file)" in msg


def test_relative_dg_visual_bin_reaches_the_runner_verbatim(monkeypatch, tmp_path):
    backend = _backend(monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    _place(tmp_path / _NAME)
    monkeypatch.setenv("DG_VISUAL_BIN", f"./{_NAME}")
    assert backend._find_diffusion_assets()[1] == f"./{_NAME}"


@pytest.mark.parametrize("real_rel", ["build/bin", "build/bin/Release"])
def test_missing_binary_looks_past_a_root_wrapper_script(monkeypatch, tmp_path, real_rel):
    # No-symlink hosts get a shell wrapper at the root that execs the real llama-server.
    _place(tmp_path / _SERVER)
    _place(tmp_path / real_rel / _SERVER)
    msg = _backend(monkeypatch, tmp_path)._diffusion_assets_missing_message()
    assert f"place it at {tmp_path / real_rel / _NAME}," in msg


def test_assets_that_appear_after_the_failed_lookup_ask_for_a_retry(monkeypatch, tmp_path):
    _place(tmp_path / "build" / "bin" / _NAME)
    msg = _backend(monkeypatch, tmp_path)._diffusion_assets_missing_message()
    assert msg.endswith("it is present now, so retry the load.")


def test_an_unreadable_shim_still_reports_the_missing_binary(monkeypatch, tmp_path):
    backend = _backend(monkeypatch, tmp_path)

    def _denied():
        raise PermissionError("denied")

    monkeypatch.setattr(LlamaCppBackend, "_find_diffusion_shim", staticmethod(_denied))
    msg = backend._diffusion_assets_missing_message()
    assert "binary is missing" in msg and "shim is missing" in msg


def test_a_load_without_the_binary_raises_the_specific_message(monkeypatch, tmp_path):
    backend = _backend(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match = "binary is missing from the llama.cpp install"):
        backend._start_diffusion_server(
            model_path = "m",
            gguf_path = None,
            hf_repo = None,
            hf_variant = None,
            model_identifier = "m",
            n_ctx = 0,
            extra_args = None,
        )
