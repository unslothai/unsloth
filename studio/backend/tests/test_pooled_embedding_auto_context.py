# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#22358: a mean-pooled embedding GGUF with a 262144 native context, loaded on Auto beside
other models. Its batch is sized to the context, so Auto must not plan the native one."""

from __future__ import annotations

import io
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_placement import LlamaCppBackend, _backend, _launch  # noqa: E402
from core.inference.llama_cpp import (  # noqa: E402
    _POOLED_AUTO_MAX_CTX,
    GpuMemoryShortError,
    _pooled_auto_ctx_cap,
)

_NATIVE_CTX = 262144
_ARCH = "gemma-embedding"
# 16,453 MiB free on a 24 GB card, as in the report.
_FREE = [(0, 16_453, 24_463)]


def _kv(buf: io.BytesIO, key: str, value, vtype: int) -> None:
    raw = key.encode()
    buf.write(struct.pack("<Q", len(raw)))
    buf.write(raw)
    buf.write(struct.pack("<I", vtype))
    if vtype == 4:
        buf.write(struct.pack("<I", value))
    elif vtype == 9:
        # Array of strings: the vocabulary.
        buf.write(struct.pack("<I", 8))
        buf.write(struct.pack("<Q", value))
        for i in range(value):
            token = str(i).encode()
            buf.write(struct.pack("<Q", len(token)))
            buf.write(token)
    else:
        text = value.encode()
        buf.write(struct.pack("<Q", len(text)))
        buf.write(text)


def _write_embedding_gguf(path: Path, pooling_type: int) -> Path:
    entries = [
        ("general.architecture", _ARCH, 8),
        (f"{_ARCH}.block_count", 24, 4),
        (f"{_ARCH}.context_length", _NATIVE_CTX, 4),
        (f"{_ARCH}.embedding_length", 768, 4),
        (f"{_ARCH}.feed_forward_length", 1152, 4),
        (f"{_ARCH}.attention.head_count", 3, 4),
        (f"{_ARCH}.attention.head_count_kv", 1, 4),
        (f"{_ARCH}.attention.key_length", 256, 4),
        (f"{_ARCH}.attention.value_length", 256, 4),
        (f"{_ARCH}.attention.sliding_window", 512, 4),
        (f"{_ARCH}.pooling_type", pooling_type, 4),
        ("tokenizer.ggml.tokens", 262144, 9),
    ]
    buf = io.BytesIO()
    buf.write(struct.pack("<I", 0x46554747))
    buf.write(struct.pack("<I", 3))
    buf.write(struct.pack("<Q", 0))
    buf.write(struct.pack("<Q", len(entries)))
    for key, value, vtype in entries:
        _kv(buf, key, value, vtype)
    path.write_bytes(buf.getvalue())
    return path


def _load(
    tmp_path,
    *,
    pooling_type = 1,
    memory = None,
    **load_kwargs,
):
    backend, _ = _backend(tmp_path, vulkan = False, memory = _FREE if memory is None else memory)
    gguf = _write_embedding_gguf(tmp_path / "embed.gguf", pooling_type)
    # Real header read and estimators; only the file size is stubbed (0.25 GB of weights).
    backend._read_gguf_metadata = lambda path: LlamaCppBackend._read_gguf_metadata(backend, path)
    backend._can_estimate_kv = lambda: LlamaCppBackend._can_estimate_kv(backend)
    backend._get_gguf_size_bytes = lambda _path: 250 * 1024**2
    return _launch(backend, gguf, **load_kwargs)


def _flag(cmd, name):
    return int(cmd[cmd.index(name) + 1]) if name in cmd else None


@pytest.mark.parametrize("refuse", [True, False])
def test_auto_context_loads_beside_others_with_the_batch_at_the_context(tmp_path, refuse):
    # Before: refused "needs 0.4 GB at 8192, 16.1 GB free", or launched -b/-ub 262144 --fit on.
    cmd = _load(tmp_path, n_ctx = 0, refuse_partial_gpu_fit = refuse)["cmd"]
    assert _flag(cmd, "-c") == _POOLED_AUTO_MAX_CTX
    assert _flag(cmd, "--batch-size") == _POOLED_AUTO_MAX_CTX
    assert _flag(cmd, "--ubatch-size") == _POOLED_AUTO_MAX_CTX
    assert cmd[cmd.index("--fit") + 1] == "off"


def test_a_typed_context_still_sizes_the_batch_to_itself(tmp_path):
    cmd = _load(
        tmp_path,
        n_ctx = 16384,
        refuse_partial_gpu_fit = True,
        memory = [(0, 80_000, 81_920)],
    )["cmd"]
    assert _flag(cmd, "-c") == 16384
    assert _flag(cmd, "--batch-size") == 16384
    assert _flag(cmd, "--ubatch-size") == 16384


def test_last_pooling_keeps_the_native_auto_context(tmp_path):
    cmd = _load(tmp_path, pooling_type = 3, n_ctx = 0, refuse_partial_gpu_fit = True)["cmd"]
    assert _flag(cmd, "-c") == _NATIVE_CTX
    assert _flag(cmd, "--ubatch-size") is None


@pytest.mark.parametrize("pooling_type, expected_ctx", [(1, _POOLED_AUTO_MAX_CTX), (3, None)])
def test_metal_auto_context_keeps_the_ceiling(tmp_path, monkeypatch, pooling_type, expected_ctx):
    # Metal plans its own Auto context (65536 here); a mean-pooled batch sized to 8192 keeps it.
    monkeypatch.setattr(
        LlamaCppBackend, "_apple_metal_memory_budget_bytes", staticmethod(lambda: 16 * 1024**3)
    )
    cmd = _load(tmp_path, pooling_type = pooling_type, n_ctx = 0, memory = [])["cmd"]
    if expected_ctx is None:
        assert _flag(cmd, "-c") > _POOLED_AUTO_MAX_CTX
        assert _flag(cmd, "--ubatch-size") is None
    else:
        assert _flag(cmd, "-c") == expected_ctx
        assert _flag(cmd, "--batch-size") == expected_ctx
        assert _flag(cmd, "--ubatch-size") == expected_ctx


def test_a_refusal_prices_what_the_verdict_priced(tmp_path):
    # A typed 32768 context with 3 GB free cannot fit its one 32768-token micro-batch; the copy
    # must say it needs more than is free, and report a real shortfall.
    with pytest.raises(GpuMemoryShortError) as exc:
        _load(
            tmp_path,
            n_ctx = 32768,
            refuse_partial_gpu_fit = True,
            memory = [(0, 3_000, 24_463)],
        )
    assert exc.value.short_mib > 0
    message = str(exc.value)
    need_gb = float(message.split("needs about ")[1].split(" GB")[0])
    free_gb = float(message.split("and ")[1].split(" GB is free")[0])
    assert need_gb > free_gb


@pytest.mark.parametrize(
    "pooling_type, native, n_batch, n_ubatch, extras, env, expected",
    [
        (1, _NATIVE_CTX, None, None, None, {}, _POOLED_AUTO_MAX_CTX),
        (2, 32768, None, None, None, {}, _POOLED_AUTO_MAX_CTX),
        # One side named: Studio still sizes the other to the context.
        (1, _NATIVE_CTX, 4096, None, None, {}, _POOLED_AUTO_MAX_CTX),
        # Both named: the user's batch, so no ceiling.
        (1, _NATIVE_CTX, 4096, 4096, None, {}, 0),
        (1, _NATIVE_CTX, None, None, ["-b", "4096", "-ub", "4096"], {}, 0),
        (
            1,
            _NATIVE_CTX,
            None,
            None,
            None,
            {"LLAMA_ARG_BATCH": "4096", "LLAMA_ARG_UBATCH": "4096"},
            0,
        ),
        # At or under the ceiling, or unknown: nothing to cap.
        (1, _POOLED_AUTO_MAX_CTX, None, None, None, {}, 0),
        (1, 2048, None, None, None, {}, 0),
        (1, None, None, None, None, {}, 0),
        # LAST splits micro-batches; NONE and RANK are not sized either.
        (3, _NATIVE_CTX, None, None, None, {}, 0),
        (0, _NATIVE_CTX, None, None, None, {}, 0),
        (None, _NATIVE_CTX, None, None, None, {}, 0),
    ],
)
def test_pooled_auto_ctx_cap(pooling_type, native, n_batch, n_ubatch, extras, env, expected):
    assert _pooled_auto_ctx_cap(pooling_type, native, n_batch, n_ubatch, extras, env) == expected
