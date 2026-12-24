# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A pass-through LoRA keeps the Metal embedding / lookup table discount unless it targets those tables (#24685)."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

# A sibling test may put this directory on sys.path and import this file top-level.
try:
    from ._sparse_file import extend_sparse
except ImportError:
    from _sparse_file import extend_sparse

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_lookup_table_fit import PLE, _apple_backend, _apple_discount  # noqa: E402, I001
from test_metal_explicit_context_guard import (  # noqa: E402, I001
    _FIT_MIN_CTX,
    _GIB,
    _MIB,
    _backend_with_embeddings,
)
from test_metal_explicit_context_guard import (  # noqa: E402, I001
    TestInputEmbeddingsLeftInTheFileMapping as _Embd,
)
from core.inference import llama_cpp as lc  # noqa: E402

QWEN4_PLE = int(11.52 * _GIB)
ADAPTER_BYTES = 22 * _MIB
STYLE_LORA = [
    f"blk.{i}.{kind}.weight.{ab}"
    for i in range(28)
    for kind in ("attn_output", "ssm_out")
    for ab in ("lora_a", "lora_b")
]


def _gguf_string(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _write_adapter(
    path: Path,
    tensor_names,
    *,
    size = ADAPTER_BYTES,
) -> str:
    """A GGUF v3 header like convert_lora_to_gguf.py writes; the data section is zero padding."""
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensor_names), 2)
    out += _gguf_string("general.type") + struct.pack("<I", 8) + _gguf_string("adapter")
    out += _gguf_string("adapter.lora.alpha") + struct.pack("<If", 6, 32.0)
    for offset, name in enumerate(tensor_names):
        out += _gguf_string(name) + struct.pack("<IQQIQ", 2, 2048, 32, 0, offset * 4096)
    path.write_bytes(out)
    with open(path, "r+b") as f:
        extend_sparse(f, size)
    return str(path)


@pytest.fixture(autouse = True)
def _fresh_header_cache():
    lc._adapter_file_hits_lookup_tables.cache_clear()
    yield
    lc._adapter_file_hits_lookup_tables.cache_clear()


class TestHeaderRead:
    def test_attention_and_ssm_targets_leave_the_tables_alone(self, tmp_path):
        path = _write_adapter(tmp_path / "style.gguf", STYLE_LORA)
        assert lc._sidecar_adapters_hit_lookup_tables(["--lora", path]) is False

    @pytest.mark.parametrize("target", ["token_embd.weight", PLE, "per_layer_token_embd.0.weight"])
    def test_an_embedding_target_is_seen(self, tmp_path, target):
        names = [*STYLE_LORA, f"{target}.lora_a", f"{target}.lora_b"]
        path = _write_adapter(tmp_path / "embd.gguf", names)
        assert lc._sidecar_adapters_hit_lookup_tables(["--lora-scaled", f"{path}:0.5"]) is True

    def test_any_adapter_of_several_counts(self, tmp_path):
        clean = _write_adapter(tmp_path / "a.gguf", STYLE_LORA)
        embd = _write_adapter(tmp_path / "b.gguf", ["token_embd.weight.lora_a"])
        assert lc._sidecar_adapters_hit_lookup_tables(["--lora", f"{clean},{embd}"]) is True

    @pytest.mark.parametrize("payload", [b"", b"NOPE" + b"\0" * 64, b"GGUF" + struct.pack("<I", 1)])
    def test_an_unreadable_adapter_fails_closed(self, tmp_path, payload):
        path = tmp_path / "bad.gguf"
        path.write_bytes(payload)
        assert lc._sidecar_adapters_hit_lookup_tables(["--lora", str(path)]) is True

    def test_a_missing_adapter_fails_closed(self, tmp_path):
        assert lc._sidecar_adapters_hit_lookup_tables(["--lora", str(tmp_path / "x.gguf")])

    def test_truncated_tensor_table_fails_closed(self, tmp_path):
        path = tmp_path / "cut.gguf"
        full = _write_adapter(tmp_path / "full.gguf", STYLE_LORA, size = 0)
        path.write_bytes(Path(full).read_bytes()[:200])
        assert lc._sidecar_adapters_hit_lookup_tables(["--lora", str(path)]) is True


class TestProbeDiscount:
    """``_metal_demand_paged_embedding_bytes``: the llama-fit-params derived discount."""

    DISCOUNT = 3 * _GIB - 2 * _MIB

    def _bytes(
        self,
        monkeypatch,
        extra_args = None,
    ):
        backend = _backend_with_embeddings(monkeypatch, embd = 3 * _GIB)
        return backend._metal_demand_paged_embedding_bytes(
            "/models/model.gguf",
            extra_args,
            binary = "/fake/llama-server",
            requested_load_mode = None,
            supports_load_mode = True,
            settings = (False, False),
            layers_fixed = False,
            mtp_may_engage = False,
            env = {},
        )

    def test_no_adapter_is_unchanged(self, monkeypatch):
        assert self._bytes(monkeypatch) == self.DISCOUNT

    def test_a_lora_off_the_tables_keeps_it_and_is_charged(self, monkeypatch, tmp_path):
        path = _write_adapter(tmp_path / "style.gguf", STYLE_LORA)
        assert self._bytes(monkeypatch, ["--lora", path]) == self.DISCOUNT - ADAPTER_BYTES

    def test_a_control_vector_keeps_it_and_is_charged(self, monkeypatch, tmp_path):
        path = _write_adapter(tmp_path / "cv.gguf", [f"direction.{i}" for i in range(1, 29)])
        assert self._bytes(monkeypatch, ["--control-vector", path]) == self.DISCOUNT - ADAPTER_BYTES

    @pytest.mark.parametrize("target", ["token_embd.weight", PLE])
    def test_a_lora_on_the_tables_drops_it(self, monkeypatch, tmp_path, target):
        path = _write_adapter(tmp_path / "embd.gguf", [f"{target}.lora_a", f"{target}.lora_b"])
        assert self._bytes(monkeypatch, ["--lora", path]) == 0


class TestLookupTableDiscount:
    """``_apple_lookup_table_discount``: the lazily read Qwen4 PLE table on a 48 GiB Mac."""

    def _discount(self, extra_args = ()):
        backend = _apple_backend("qwen4exp", {PLE: QWEN4_PLE}, avail_gib = 44)
        got = _apple_discount(
            backend,
            caps = {"supports_lazy_mode": True},
            extra_args = extra_args,
            model_size_fit = int(36.24 * _GIB),
            budget_gib = 36,
        )
        return got, backend._apple_lazy_flags

    def test_no_adapter_is_unchanged(self):
        assert self._discount() == (QWEN4_PLE, [])

    def test_the_style_lora_keeps_the_table_off_unified_memory(self, tmp_path):
        path = _write_adapter(tmp_path / "style.gguf", STYLE_LORA)
        assert self._discount(["--lora", path]) == (QWEN4_PLE - ADAPTER_BYTES, [])

    def test_a_lora_on_the_table_drops_it(self, tmp_path):
        path = _write_adapter(tmp_path / "ple.gguf", [f"{PLE}.lora_a", f"{PLE}.lora_b"])
        assert self._discount(["--lora", path]) == (0, [])

    def test_an_unreadable_adapter_drops_it(self, tmp_path):
        assert self._discount(["--lora", str(tmp_path / "missing.gguf")]) == (0, [])

    def test_adapter_bytes_count_against_making_the_table_resident(self, tmp_path):
        from test_lookup_table_fit import FLASH_NEXT_PLE

        def run(extra_args):
            backend = _apple_backend("qwen4exp", {PLE: FLASH_NEXT_PLE}, avail_gib = 119)
            got = _apple_discount(backend, extra_args = extra_args, budget_gib = 86)
            return got, backend._apple_lazy_flags

        assert run([]) == (0, ["--lazy-mode", "off"])
        path = _write_adapter(tmp_path / "big.gguf", STYLE_LORA, size = 2 * _GIB)
        assert run(["--lora", path]) == (FLASH_NEXT_PLE - 2 * _GIB, [])


class TestPublishedCeiling:
    """End to end through the Metal context guard: the 6 GiB embedding discount and a LoRA."""

    def _launched(
        self,
        tmp_path,
        monkeypatch,
        extra_args = None,
    ):
        return _Embd._launched(_Embd(), tmp_path, monkeypatch, n_ctx = 32768, extra_args = extra_args)

    def test_a_style_lora_publishes_the_same_ceiling_less_its_bytes(self, tmp_path, monkeypatch):
        bare, launched, bare_cmd = self._launched(tmp_path, monkeypatch)
        path = _write_adapter(tmp_path / "style.gguf", STYLE_LORA)
        with_lora, launched_lora, cmd = self._launched(tmp_path, monkeypatch, ["--lora", path])
        assert launched == launched_lora == "32768"
        assert 32768 < with_lora <= bare
        assert (
            _Embd._fit_tokens(cmd)[:4]
            == _Embd._fit_tokens(bare_cmd)[:4]
            == [
                "-ngl",
                "-1",
                "--fit",
                "off",
            ]
        )

    @pytest.mark.parametrize("target", ["token_embd.weight", PLE])
    def test_a_lora_on_the_embeddings_keeps_them_charged(self, tmp_path, monkeypatch, target):
        path = _write_adapter(tmp_path / "embd.gguf", [f"{target}.lora_a", f"{target}.lora_b"])
        published, _, _ = self._launched(tmp_path, monkeypatch, ["--lora", path])
        assert published == _FIT_MIN_CTX
