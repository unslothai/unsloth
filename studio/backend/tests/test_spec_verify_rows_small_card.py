# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402, I001
from test_llama_cpp_placement import _discrete_linux_host, _pinned_host_ram  # noqa: F401, E402

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
VOCAB = 248320
FREE_3070 = (7861, 7839)
TOTAL_3070 = 8192

WEIGHTS_MIB = 2766.74
RS_MIB = 201.0
# Device memory past the logged buffers (CUDA context, cuBLAS workspace).
RUNTIME_MIB = 192.3
F16_KV_BYTES_PER_CELL = 8 * 4 * (256 + 256) * 2  # 8 attention layers, 4 KV heads, K+V 256 each
Q8_KV_BYTES_PER_CELL = F16_KV_BYTES_PER_CELL * 34 // 64
KQ_MASK_BYTES_PER_CELL = 512 * 2
DEQUANT_BYTES_PER_CELL = 4 * (256 + 256) * 2
OUTPUT_PHASE_MIB = 268.3
SPEC_ROWS_MIB = 247.2
ATTN_PHASE_REST_MIB = 63.0


def _measured_device_mib(ctx: int, kv_type, spec: bool) -> float:
    quant = kv_type == "q8_0"
    kv = ctx * (Q8_KV_BYTES_PER_CELL if quant else F16_KV_BYTES_PER_CELL) / MIB
    output_phase = OUTPUT_PHASE_MIB + (SPEC_ROWS_MIB if spec else 0.0)
    attention_phase = (ctx * DEQUANT_BYTES_PER_CELL / MIB if quant else 0.0) + ATTN_PHASE_REST_MIB
    compute = ctx * KQ_MASK_BYTES_PER_CELL / MIB + max(output_phase, attention_phase)
    return WEIGHTS_MIB + kv + RS_MIB + compute + RUNTIME_MIB


def test_measured_model_reproduces_the_3070_logs():
    assert _measured_device_mib(131072, None, True) == pytest.approx(7899.6, abs = 1)
    assert _measured_device_mib(195584, "q8_0", True) == pytest.approx(7425, abs = 1)
    assert _measured_device_mib(131072, None, True) > FREE_3070[0]


def _qwen35_4b(backend):
    backend._architecture = "qwen35"
    backend._context_length = 262144
    backend._n_layers = 32
    backend._n_heads = 16
    backend._n_kv_heads = 4
    backend._embedding_length = 2560
    backend._feed_forward_length = 9216
    backend._kv_key_length = 256
    backend._kv_value_length = 256
    backend._full_attention_interval = 4
    backend._ssm_conv_kernel = 4
    backend._ssm_group_count = 16
    backend._ssm_inner_size = 4096
    backend._ssm_state_size = 128
    backend._ssm_time_step_rank = 32
    backend._vocab_size = VOCAB
    backend._supports_reasoning = True
    return backend


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch, _discrete_linux_host):
    for name in (
        "UNSLOTH_KV_STEP",
        "LLAMA_ARG_CACHE_TYPE_K",
        "LLAMA_ARG_CACHE_TYPE_V",
        "LLAMA_ARG_FLASH_ATTN",
        "LLAMA_ARG_CTX_SIZE",
        "LLAMA_ARG_SPEC_TYPE",
    ):
        monkeypatch.delenv(name, raising = False)


def _backend(tmp_path):
    return _qwen35_4b(LlamaCppBackend())


def test_ngram_verify_rows_follow_the_output_limit():
    backend = _qwen35_4b(LlamaCppBackend())
    rows = backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 4, spec_draft_n_max = 64)
    # 4 slots x 65 verified tokens = 260 rows; the plain plan already holds 4.
    assert rows == pytest.approx(VOCAB * 4 * (260 - 4) * backend._COMPUTE_BUFFER_SAFETY, rel = 1e-6)
    assert rows / MIB >= SPEC_ROWS_MIB
    capped = backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 16, spec_draft_n_max = 64)
    assert capped == pytest.approx(
        VOCAB * 4 * (512 - 16) * backend._COMPUTE_BUFFER_SAFETY, rel = 1e-6
    )
    assert backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 4) == 0
    backend._reserves_micro_batch_outputs = True
    assert backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 4, spec_draft_n_max = 64) == 0


def test_rows_add_to_f16_compute_and_reuse_the_quantized_kv_copy():
    backend = _qwen35_4b(LlamaCppBackend())
    rows = backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 4, spec_draft_n_max = 64)
    kw = dict(n_parallel = 4, flash_attn = True)
    f16 = backend._compute_buffer_ctx_bytes(131072, 512, None, **kw)
    f16_spec = backend._compute_buffer_ctx_bytes(131072, 512, None, spec_rows_bytes = rows, **kw)
    assert f16_spec - f16 == rows
    q8 = backend._compute_buffer_ctx_bytes(195584, 512, "q8_0", **kw)
    q8_spec = backend._compute_buffer_ctx_bytes(195584, 512, "q8_0", spec_rows_bytes = rows, **kw)
    assert q8_spec == q8
    small = backend._compute_buffer_ctx_bytes(16384, 512, "q8_0", **kw)
    small_spec = backend._compute_buffer_ctx_bytes(16384, 512, "q8_0", spec_rows_bytes = rows, **kw)
    assert small_spec - small == rows - 16384 * DEQUANT_BYTES_PER_CELL
    # Layer split keeps the rows on top: KV copy is per device, logits on the last one.
    split = backend._compute_buffer_ctx_bytes(195584, 512, "q8_0", layer_split = True, **kw)
    split_spec = backend._compute_buffer_ctx_bytes(
        195584, 512, "q8_0", layer_split = True, spec_rows_bytes = rows, **kw
    )
    assert split_spec - split == rows


def _plan(
    tmp_path,
    free_mib,
    speculative_type = "auto",
):
    tmp_path.mkdir(parents = True, exist_ok = True)
    backend, gguf = placement._backend(tmp_path, vulkan = False, memory = [(0, free_mib, TOTAL_3070)])
    backend._get_gguf_size_bytes = lambda _path: 2912109728
    backend._read_gguf_metadata = lambda _path: _qwen35_4b(backend)
    del backend._can_estimate_kv
    caps = {
        **backend.probe_server_capabilities(),
        "supports_kv_unified": True,
        "supports_flash_attn": True,
        "supports_ngram_mod": True,
        "ngram_mod_flavor": "new",
    }
    backend.probe_server_capabilities = lambda _binary = None: caps
    result = placement._launch(
        backend,
        gguf,
        model_identifier = "unsloth/Qwen3.5-4B-GGUF",
        n_ctx = 0,
        n_parallel = 4,
        speculative_type = speculative_type,
    )
    cmd = result["cmd"]

    def flag(name):
        return cmd[len(cmd) - 1 - cmd[::-1].index(name) + 1] if name in cmd else None

    return cmd, int(flag("-c")), flag("--cache-type-k"), flag("--cache-type-v")


@pytest.mark.parametrize("free_mib", FREE_3070)
def test_spec_default_plan_fits_the_3070(tmp_path, free_mib):
    cmd, ctx, k, v = _plan(tmp_path, free_mib)

    assert "--spec-default" in cmd, cmd
    assert cmd[cmd.index("--fit") + 1] == "off", cmd
    assert k == v, cmd
    assert _measured_device_mib(ctx, k, spec = True) <= free_mib, (ctx, k, cmd)


def test_both_3070_fixtures_plan_the_same_launch(tmp_path):
    plans = [_plan(tmp_path / str(free), free)[1:] for free in FREE_3070]

    (ctx_a, k_a, _), (ctx_b, k_b, _) = plans
    assert k_a == k_b, plans
    assert abs(ctx_a - ctx_b) <= 2048, plans


def test_without_speculative_decoding_the_rows_are_not_charged(tmp_path):
    _, ctx_off, k_off, _ = _plan(tmp_path / "off", FREE_3070[0], speculative_type = "off")
    _, ctx_on, k_on, _ = _plan(tmp_path / "on", FREE_3070[0])

    assert _measured_device_mib(ctx_off, k_off, spec = False) <= FREE_3070[0]
    if k_off == k_on:
        assert ctx_off > ctx_on
