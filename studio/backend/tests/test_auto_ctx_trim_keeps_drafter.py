# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto trims a Studio-chosen context a little so the drafter fits, instead of dropping it.

L4 (22.5 GB), Qwen4-35B-A3B UD-IQ4_XS: the model fit at Auto's 65536 but the MTP head
missed its budget by about 0.1 GB, so Auto served n-gram only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402, I001
from test_llama_cpp_placement import (  # noqa: F401, E402 -- fixtures by name
    _discrete_linux_host,
    _moe_cache_host,
    _pinned_host_ram,
)
import test_embedded_mtp_ctx_and_reasoning_slots as embedded  # noqa: E402
import test_spilled_moe_auto_context as spilled  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402

GIB = 1024**3
_AUTO_CTX = 65536


def _info_lines(monkeypatch) -> list[str]:
    lines: list[str] = []
    real = lc.logger.info

    def info(msg, *args, **kwargs):
        try:
            lines.append(str(msg) % args if args else str(msg))
        except (TypeError, ValueError):
            lines.append(str(msg))
        return real(msg, *args, **kwargs)

    monkeypatch.setattr(lc.logger, "info", info)
    return lines


def _qwen4_like_head(tmp_path, monkeypatch, *, ctx_with: int):
    """Embedded (non-MLA) MTP head whose largest fitting context is ``ctx_with``; Auto alone: 64K."""
    backend, gguf = embedded._embedded_qwen35(tmp_path, monkeypatch, ctx_with = ctx_with)
    read = backend._read_gguf_metadata

    def read_64k(path):
        read(path)
        backend._context_length = _AUTO_CTX

    backend._read_gguf_metadata = read_64k
    # Keep the real fast-MTP floor (the helper pins it for its 8K model).
    monkeypatch.setattr(lc, "_FAST_MTP_MIN_CTX", 65536)
    return backend, gguf


def test_the_small_trim_rule():
    pays = lc._embedded_mtp_pays_ctx
    file_pays = lc._drafter_file_pays_ctx
    assert lc._DRAFTER_TRIM_CTX_FLOOR == 32768
    for fn in (pays, file_pays):
        # 64K Auto context, drafter misses by a little: trim, keep the drafter.
        assert fn(65536, 64000)
        assert fn(65536, 56064)
        # Over the share bound: dropped as before.
        assert not fn(65536, 49152)
        # The floor: a small trim never goes under 32K.
        assert fn(36864, 32768)
        assert not fn(36864, 32512)
        # Under the floor nothing is trimmed.
        assert not fn(32768, 32512) and fn(32768, 32768)
    # A drafter file still pays any share down to the 64K floor.
    assert file_pays(171008, 108288)
    assert not pays(171008, 108288)


@pytest.mark.parametrize("ctx_with", [64000, 62464, 56064])
def test_an_l4_like_small_miss_trims_the_auto_context_and_keeps_the_head(
    tmp_path, monkeypatch, ctx_with
):
    backend, gguf = _qwen4_like_head(tmp_path, monkeypatch, ctx_with = ctx_with)
    lines = _info_lines(monkeypatch)
    cmd = placement._launch_auto_8k(backend, gguf, n_ctx = 0, n_parallel = 1)["cmd"]
    assert embedded._spec(cmd) == "draft-mtp", cmd
    assert spilled._last_value(cmd, "-c") == str(ctx_with), cmd
    assert backend.spec_fallback_reason != "drafter_no_vram"
    want = f"Auto: context reduced from {_AUTO_CTX} to {ctx_with} so the embedded MTP head fits"
    assert any(want in line for line in lines), lines


@pytest.mark.parametrize("ctx_with", [49152, 32768])
def test_a_big_miss_still_drops_the_head(tmp_path, monkeypatch, ctx_with):
    backend, gguf = _qwen4_like_head(tmp_path, monkeypatch, ctx_with = ctx_with)
    cmd = placement._launch_auto_8k(backend, gguf, n_ctx = 0, n_parallel = 1)["cmd"]
    assert "draft-mtp" not in cmd, cmd
    assert spilled._last_value(cmd, "-c") == str(_AUTO_CTX), cmd
    assert backend.spec_fallback_reason == "drafter_no_vram"


def test_a_user_typed_context_is_never_shrunk(tmp_path, monkeypatch):
    backend, gguf = _qwen4_like_head(tmp_path, monkeypatch, ctx_with = 64000)
    cmd = placement._launch_auto_8k(backend, gguf, n_ctx = _AUTO_CTX, n_parallel = 1)["cmd"]
    assert "draft-mtp" not in cmd, cmd
    assert spilled._last_value(cmd, "-c") == str(_AUTO_CTX), cmd


def test_a_resident_head_keeps_the_full_auto_context(tmp_path, monkeypatch):
    backend, gguf = _qwen4_like_head(tmp_path, monkeypatch, ctx_with = _AUTO_CTX)
    lines = _info_lines(monkeypatch)
    cmd = placement._launch_auto_8k(backend, gguf, n_ctx = 0, n_parallel = 1)["cmd"]
    assert embedded._spec(cmd) == "draft-mtp", cmd
    assert spilled._last_value(cmd, "-c") == str(_AUTO_CTX), cmd
    assert not any("context reduced from" in line for line in lines), lines


# Sidecar drafters (MTP file, DSpark; DFlash shares the predicate): card sized so the target
# alone takes the whole 64K Auto context and the drafter misses it by a small margin.
_SMALL_MISS_CARD_MIB = 15_100


def _sidecar(tmp_path, kind, drafter_gib):
    return embedded._drafter_file_backend(
        tmp_path,
        card_mib = _SMALL_MISS_CARD_MIB,
        native = _AUTO_CTX,
        drafter_gib = drafter_gib,
        drafter_per_token = 0,
        kind = kind,
    )


@pytest.mark.parametrize("kind", ["dspark", "mtp_sidecar"])
def test_a_sidecar_small_miss_trims_the_auto_context(tmp_path, kind):
    (tmp_path / "alone").mkdir()
    (tmp_path / "drafter").mkdir()
    alone, gguf, _ = _sidecar(tmp_path / "alone", kind, 0.1)
    ctx_alone = int(
        placement._launched(placement._launch_auto_8k(alone, gguf, n_ctx = 0, n_parallel = 1), "-c")
    )
    assert ctx_alone == _AUTO_CTX
    backend, gguf, drafter = _sidecar(tmp_path / "drafter", kind, 0.1)
    result = placement._launch_auto_8k(backend, gguf, n_ctx = 0, n_parallel = 1, **drafter)
    ctx = int(placement._launched(result, "-c"))
    assert embedded._drafter_kept(backend, result, kind), result["cmd"]
    assert backend.spec_fallback_reason != "drafter_no_vram"
    assert ctx_alone * (1 - lc._EMBEDDED_MTP_CTX_LOSS_MAX) <= ctx < ctx_alone


@pytest.mark.parametrize("kind", ["dspark", "mtp_sidecar"])
def test_a_sidecar_big_miss_is_still_dropped(tmp_path, kind):
    backend, gguf, drafter = _sidecar(tmp_path, kind, 3.0)
    result = placement._launch_auto_8k(backend, gguf, n_ctx = 0, n_parallel = 1, **drafter)
    assert not embedded._drafter_kept(backend, result, kind), result["cmd"]
    assert int(placement._launched(result, "-c")) == _AUTO_CTX
    assert backend.spec_fallback_reason == "drafter_no_vram"


@pytest.mark.parametrize("kind", ["dspark", "mtp_sidecar"])
def test_a_sidecar_user_typed_context_is_never_shrunk(tmp_path, kind):
    backend, gguf, drafter = _sidecar(tmp_path, kind, 0.1)
    result = placement._launch_auto_8k(backend, gguf, n_ctx = _AUTO_CTX, n_parallel = 1, **drafter)
    assert not embedded._drafter_kept(backend, result, kind), result["cmd"]
    assert int(placement._launched(result, "-c")) == _AUTO_CTX
