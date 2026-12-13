# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dense hybrid NextN Auto spill: q8_0 KV when it spills fewer layers, and the embedded MTP head stays on."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_kv_step_auto_planner as kvstep  # noqa: E402, I001
from test_kv_step_auto_planner import _clean_kv_env  # noqa: F401, E402
from test_llama_cpp_placement import _discrete_linux_host, _pinned_host_ram  # noqa: F401, E402

import core.inference.llama_cpp as lc  # noqa: E402

# Qwen3.8-27B UD-Q4_K_XL on a 16 GB RTX 5060 Ti: f16 and q8_0 both hold the 32K floor only by spilling.
_PLANS = {None: 32768, "q8_0": 32768}
_SPILLS = {None: True, "q8_0": True}


def _pick(
    spill_mib,
    plans = _PLANS,
    spills = _SPILLS,
    target = 131072,
):
    return lc._kv_step_pick(
        plans.get,
        target,
        ("q8_0",),
        spills_at = spills.get,
        resident_floor = 32768,
        spill_mib_at = None if spill_mib is None else spill_mib.get,
    )[0]


@pytest.mark.parametrize(
    "spill_mib, picked",
    [
        (None, None),  # no spill sizes (every non dense-hybrid model): unchanged
        ({None: 4300.0, "q8_0": 3500.0}, "q8_0"),  # q8_0 spills less: step
        ({None: 4300.0, "q8_0": 4300.0}, None),  # same spill: keep f16
        ({None: 4300.0, "q8_0": 4400.0}, None),  # more spill: keep f16
        ({None: None, "q8_0": 3500.0}, None),  # f16 spill unknown: keep f16
        ({None: 4300.0, "q8_0": None}, None),  # q8_0 spill unknown: keep f16
    ],
)
def test_the_less_spill_step_truth_table(spill_mib, picked):
    assert _pick(spill_mib) == picked


def test_the_less_spill_step_never_trades_context():
    plans = {None: 32768, "q8_0": 24576}
    assert _pick({None: 4300.0, "q8_0": 3500.0}, plans = plans) is None


def test_the_less_spill_step_leaves_a_resident_f16_alone():
    spills = {None: False, "q8_0": False}
    assert _pick({None: 0.0, "q8_0": 0.0}, spills = spills) is None


def _hybrid_27b(tmp_path, *, moe_layers = 0):
    """Qwen3.8-27B-like dense hybrid (GDN + attention every 4th layer) with one NextN layer, 16.4 GB of weights."""
    backend, gguf = kvstep._dense_backend(
        tmp_path,
        weights_gib = 16.4,
        native_ctx = 262144,
        architecture = "qwen35",
        head = 256,
        memory = [(0, 15_846, 16_311)],
    )
    read = backend._read_gguf_metadata

    def read_hybrid(path):
        read(path)
        backend._n_layers = 65
        backend._n_heads = 24
        backend._n_kv_heads = 4
        backend._embedding_length = 5120
        backend._nextn_predict_layers = 1
        backend._full_attention_interval = 4
        backend._ssm_inner_size = 6144
        backend._ssm_state_size = 128
        backend._ssm_group_count = 16
        backend._ssm_conv_kernel = 4
        backend._supports_reasoning = True

    backend._read_gguf_metadata = read_hybrid
    caps = dict(lc.LlamaCppBackend.probe_server_capabilities.__func__(lc.LlamaCppBackend, None))
    caps.update(
        {
            "mtp_token": "draft-mtp",
            "supports_ngram_mod": True,
            "spec_draft_n_max_flag": "--spec-draft-n-max",
        }
    )
    backend.probe_server_capabilities = lambda _binary = None: caps
    return backend, gguf


def _launch(tmp_path, **kwargs):
    backend, gguf = _hybrid_27b(tmp_path)
    cmd = kvstep.placement._launch(
        backend,
        gguf,
        n_ctx = 0,
        n_parallel = 4,
        n_parallel_from_default = True,
        speculative_type = "auto",
        **kwargs,
    )["cmd"]
    return backend, cmd


def test_a_spilled_dense_hybrid_steps_kv_and_keeps_mtp(tmp_path, monkeypatch):
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 40 * 1024)
    )
    backend, cmd = _launch(tmp_path)
    assert kvstep._flag(cmd, "--fit") == "on", cmd
    assert kvstep._kv(cmd) == ("q8_0", "q8_0"), cmd
    assert kvstep._flag(cmd, "--spec-type") == "draft-mtp", cmd
    assert kvstep._flag(cmd, "--spec-draft-n-max") == str(lc._SPILLED_DENSE_MTP_DRAFT_N_MAX), cmd
    assert backend.spec_fallback_reason is None


@pytest.mark.parametrize(
    "switch, supported, override, expected",
    [
        (None, True, None, "128"),
        ("1", True, None, "128"),
        ("0", True, None, None),
        ("off", True, None, None),
        (None, False, None, None),
        (None, True, "64", None),
    ],
)
def test_dense_mtp_prompt_width(tmp_path, monkeypatch, switch, supported, override, expected):
    if switch is None:
        monkeypatch.delenv("UNSLOTH_DENSE_MTP_SMALL_UBATCH", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_DENSE_MTP_SMALL_UBATCH", switch)
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 40 * 1024)
    )
    monkeypatch.delenv("LLAMA_ARG_SPEC_DRAFT_N_UBATCH", raising = False)
    if override:
        monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_N_UBATCH", override)
    backend, gguf = _hybrid_27b(tmp_path)
    backend.probe_server_capabilities()["supports_spec_draft_n_ubatch"] = supported
    monkeypatch.setattr(backend, "_mtp_draft_gpu_backend", lambda binary: "cuda")
    cmd = kvstep.placement._launch(
        backend,
        gguf,
        n_ctx = 0,
        n_parallel = 4,
        n_parallel_from_default = True,
        speculative_type = "auto",
    )["cmd"]
    assert kvstep._flag(cmd, "--spec-draft-n-ubatch") == expected, cmd
    assert kvstep._flag(cmd, "--spec-draft-n-max") == "1"
    assert kvstep._flag(cmd, "--ubatch-size") is None


def test_the_kv_step_switch_restores_the_stand_down(tmp_path, monkeypatch):
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 40 * 1024)
    )
    monkeypatch.setenv("UNSLOTH_KV_STEP", "off")
    backend, cmd = _launch(tmp_path)
    assert kvstep._kv(cmd) == (None, None), cmd
    assert kvstep._flag(cmd, "--spec-type") == "none", cmd
    assert backend.spec_fallback_reason == "mtp_partial_offload"


def test_a_user_kv_type_is_never_overridden(tmp_path, monkeypatch):
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 40 * 1024)
    )
    backend, cmd = _launch(tmp_path, cache_type_kv = "f16")
    assert kvstep._kv(cmd) == ("f16", "f16"), cmd
    assert kvstep._flag(cmd, "--spec-type") == "none", cmd
    assert backend.spec_fallback_reason == "mtp_partial_offload"
