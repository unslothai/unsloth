# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DeepSeek-V4.1-Flash UD-IQ1_S (217 GB) on an M5 Max with 128 GB, llama.cpp b13171, Auto context.

Studio's llama-fit-params probe failed every load ("n_gpu_layers already set by user to 999, abort",
exit 1), although the fit prints the full-offload breakdown before it refuses. Then, with the 103 GB
Engram table outside the working set, 115.72 GB of weights were still charged to 110100 MiB of Metal
memory, so Auto fell to 8192 and a 12844-token prompt was rejected; the same load ran a 32768 context.
The routed experts page from the file mapping, as on any unified-memory GPU: size the context from
the dense part.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_metal_explicit_context_guard as g  # noqa: E402

from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

GIB = 1024**3
MIB = 1024**2
# The M5 Max fit-params run: initial full-offload breakdown, then the pinned -ngl refusal.
PROBE_OUTPUT = """0.00.080.988 I common_params_fit_impl: getting device memory data for initial parameters:
0.00.146.978 I common_memory_breakdown_print: | memory breakdown [MiB]  |  total     free      self    model   context   compute    unaccounted |
0.00.146.982 I common_memory_breakdown_print: |   - MTL0 (Apple M5 Max) | 110100 = 110100 + (117296 = 116191 +     220 +     884) +     -117295 |
0.00.146.982 I common_memory_breakdown_print: |   - Host                |                    106107 = 105989 +       0 +     117                |
0.00.271.332 I common_params_fit_impl: projected to use 125067 MiB of device memory vs. 110100 MiB of free device memory
0.05.031.452 W operator(): failed to fit params to free device memory: n_gpu_layers already set by user to 999, abort
0.05.031.569 I common_fit_params: fitting params to free memory took 0.08 seconds
0.05.031.570 E llama_fit_params: failed to fit CLI arguments to free memory, exiting...
"""

posix_only = pytest.mark.skipif(sys.platform == "win32", reason = "shell script stands in")


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for k in ("UNSLOTH_METAL_PROBE_ACCEPT_ABORT", "UNSLOTH_APPLE_SPILLED_MOE_CTX"):
        monkeypatch.delenv(k, raising = False)


def _probe(tmp_path, rc):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "llama-server").write_text("")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    out = tmp_path / "out.txt"
    out.write_text(PROBE_OUTPUT)
    probe = bin_dir / "llama-fit-params"
    probe.write_text(f'#!/bin/sh\ncat "{out}" >&2\nexit {rc}\n')
    probe.chmod(0o755)
    return str(bin_dir / "llama-server"), str(model)


@posix_only
def test_the_pinned_ngl_refusal_still_yields_the_measurement(tmp_path):
    binary, model = _probe(tmp_path, 1)
    backend = LlamaCppBackend()
    assert backend._metal_measured_model_mib(binary, model) == (116191, 105989, 2)
    assert backend._metal_probe_failure is None


@posix_only
def test_probe_kill_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_METAL_PROBE_ACCEPT_ABORT", "0")
    binary, model = _probe(tmp_path, 1)
    backend = LlamaCppBackend()
    assert backend._metal_measured_model_mib(binary, model) is None
    assert "exited with code 1" in backend._metal_probe_failure


_NAMED = {
    "per_layer_token_embd.weight": int(103.0 * GIB),
    "token_embd.weight": int(0.51 * GIB),
    "output.weight": int(0.51 * GIB),
}


def _mac(
    tmp_path,
    monkeypatch,
    n_ctx = 0,
):
    backend = LlamaCppBackend()
    backend._n_experts = 256
    backend._gguf_tensor_scan = lambda _p: ("deepseek41", dict(_NAMED), int(106 * GIB))
    # The Engram table and input embeddings stay in the CPU mapping (Studio already discounts them).
    backend._metal_demand_paged_embedding_bytes = lambda *a, **k: int(103.5 * GIB)
    backend._apple_lookup_table_discount = lambda embd, *a, **k: embd
    got = g._launch(
        tmp_path,
        monkeypatch,
        n_ctx = n_ctx,
        backend = backend,
        real_fit = True,
        budget_bytes = 110_100 * MIB,
        weights_bytes = int(217.9 * GIB),
        kv_per_token = 4 * 3200,
        native = 1_048_576,
    )
    return int(g._ctx_values(got["cmd"])[-1])


def test_a_spilled_moe_on_metal_sizes_auto_from_the_resident_part(tmp_path, monkeypatch):
    assert _mac(tmp_path, monkeypatch) > 32768


def test_apple_spilled_moe_kill_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_APPLE_SPILLED_MOE_CTX", "0")
    assert _mac(tmp_path, monkeypatch) == 8192


def test_an_explicit_context_is_unchanged(tmp_path, monkeypatch):
    assert _mac(tmp_path, monkeypatch, n_ctx = 32768) == 32768
