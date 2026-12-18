# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The big-ubatch pins: Qwen4's compact QSA indexer and Inkling 2's slots without the KQ mask keep the ub-scaled
compute terms flat in the context, so the resident micro-batch raise no longer costs Auto context."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_inkling_resident_ubatch import (  # noqa: E402
    _QWEN4_ID,
    _cuda_rows,  # noqa: F401 - fixture
    _inkling_host,  # noqa: F401 - fixture
    _inkling_launch,
    _inkling_log,  # noqa: F401 - fixture
    _proven_cards,
)
from test_llama_cpp_placement import (  # noqa: E402
    _discrete_linux_host,  # noqa: F401 - fixture
    _moe_cache_host,  # noqa: F401 - fixture
    _ubatch_values,
)
import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

_COMPACT = "LLAMA_QSA_COMPACT_INDEXER"
_ALLFIT = "LLAMA_QSA_COMPACT_ALLFIT"
_SEQS = "LLAMA_INKLING_BANDED_CAUSAL_SEQS"


@pytest.fixture
def _lib(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: tmp_path)
    for name in (_COMPACT, _SEQS, "UNSLOTH_QWEN4_QSA_COMPACT", "UNSLOTH_INKLING_CAUSAL_SEQS"):
        monkeypatch.delenv(name, raising = False)

    def write(*names):
        (tmp_path / "libllama.so").write_bytes(b"x\0" + b"".join(n.encode() + b"\0" for n in names))

    return write


def _qwen4() -> LlamaCppBackend:
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._architecture = "qwen4exp"
    backend._indexer_key_length = 128
    backend._compress_ratios = [0, 0, 0, 4] * 10 + [4]
    backend._n_layers = 41
    backend._nextn_predict_layers = 1
    return backend


@pytest.mark.parametrize(
    "env, marker, on",
    [
        ({}, True, True),
        ({}, False, False),
        ({"UNSLOTH_QWEN4_QSA_COMPACT": "off"}, True, False),
        ({_COMPACT: "1"}, False, True),
        ({_COMPACT: "0"}, True, False),
        # llama.cpp takes only "1".
        ({_COMPACT: "true"}, True, False),
    ],
)
def test_compact_indexer_follows_the_marker_the_switch_and_the_user(_lib, env, marker, on):
    _lib(*((_ALLFIT,) if marker else ()))
    assert lc._qsa_compact_indexer("/x/llama-server", env) is on


def test_compact_indexer_needs_the_allfit_fix_not_only_the_indexer(_lib):
    # #684 alone reads LLAMA_QSA_COMPACT_INDEXER but changes the text through the all-fit graph.
    _lib(_COMPACT)
    assert not lc._qsa_compact_indexer("/x/llama-server", {})


@pytest.mark.parametrize("ub", [512, 2048, 4096])
def test_compact_indexer_drops_the_pool_mask_and_score_rates(ub):
    dense = _qwen4()
    compact = _qwen4()
    compact._qsa_compact = True
    slack = (
        LlamaCppBackend._QSA_CTX_COMPUTE_SLACK_PER_SLOT
        + LlamaCppBackend._QSA_CTX_COMPUTE_SLACK_PER_CELL
    )
    assert dense._qsa_compute_bytes_per_cell(ub) == -(-(6 * ub + 516) // 4) + 4 + slack
    assert compact._qsa_compute_bytes_per_cell(ub) == -(-(ub // 6 + 516) // 4) + 4 + slack
    # Flat in ub up to a score chunk: under 300 B per cell even at ub 4096 (dense: 6.3 KB).
    assert compact._qsa_compute_bytes_per_cell(ub) < 400


def test_the_pinned_draft_micro_batch(_lib):
    caps = {"supports_spec_draft_n_ubatch": True}
    backend = _qwen4()
    assert backend._qwen4_pinned_draft_n_ubatch(caps, [], {}) is None
    backend._qsa_compact = True
    assert backend._qwen4_pinned_draft_n_ubatch(caps, [], {}) == 512
    assert backend._qwen4_pinned_draft_n_ubatch({}, [], {}) is None
    assert backend._qwen4_pinned_draft_n_ubatch(caps, ["--spec-draft-n-ubatch", "64"], {}) is None
    assert (
        backend._qwen4_pinned_draft_n_ubatch(caps, [], {"LLAMA_ARG_SPEC_DRAFT_N_UBATCH": "256"})
        is None
    )


@pytest.mark.parametrize(
    "env, marker, on",
    [
        ({}, True, True),
        ({}, False, False),
        ({"UNSLOTH_INKLING_CAUSAL_SEQS": "off"}, True, False),
        ({_SEQS: "1"}, False, True),
        ({_SEQS: "0"}, True, False),
        # llama.cpp reads it with atoi.
        ({_SEQS: " 2"}, False, True),
        ({_SEQS: "on"}, True, False),
    ],
)
def test_inkling_causal_seqs_follows_the_marker_the_switch_and_the_user(_lib, env, marker, on):
    _lib(*((_SEQS,) if marker else ()))
    assert lc._inkling2_causal_seqs("/x/llama-server", env) is on


def _inkling(causal_seqs: bool) -> LlamaCppBackend:
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._architecture = "inkling2"
    backend._sliding_window = 0
    backend._inkling2_banded_support = lc._Inkling2BandedSupport(
        "cuda", banded_pos = True, multi_seq_dense = True
    )
    backend._inkling2_seqs = causal_seqs
    return backend


@pytest.mark.parametrize("ub", [512, 1024, 2048])
def test_inkling_slots_price_keys_not_the_mask(ub):
    n_ctx = 312576
    n_kv = lc._pad_kv_cells(n_ctx)
    flat = LlamaCppBackend._INKLING2_BANDED_POS_BYTES_PER_UB * ub
    masked = _inkling(False)._inkling2_banded_pos_reserve_bytes(n_ctx, ub, n_parallel = 4)
    keys = _inkling(True)._inkling2_banded_pos_reserve_bytes(n_ctx, ub, n_parallel = 4)
    assert masked == 2 * ub * n_kv + flat
    # The keys path has its own per-ub remainder, measured on a 5090 (61 KiB per token at ub 1024).
    assert keys == 16 * n_kv + LlamaCppBackend._INKLING2_CAUSAL_SEQS_BYTES_PER_UB * ub
    assert (
        LlamaCppBackend._INKLING2_CAUSAL_SEQS_BYTES_PER_UB
        < LlamaCppBackend._INKLING2_BANDED_POS_BYTES_PER_UB
    )
    # One slot takes the existing single-sequence path: unchanged.
    assert _inkling(True)._inkling2_banded_pos_reserve_bytes(n_ctx, ub, n_parallel = 1) == _inkling(
        False
    )._inkling2_banded_pos_reserve_bytes(n_ctx, ub, n_parallel = 1)


def test_pinned_flags_per_architecture():
    q = _qwen4()
    assert not q._resident_ubatch_pinned(1)
    # Qwen4 decodes slower at ub 1024: its pins only widen the ub 512 context.
    q._qsa_compact = True
    q._moe_reduce_inplace = True
    assert not q._resident_ubatch_pinned(1)
    assert _inkling(True)._resident_ubatch_pinned(4)
    assert not _inkling(True)._resident_ubatch_pinned(1)
    assert not _inkling(False)._resident_ubatch_pinned(4)


def _compact_build(
    monkeypatch,
    on: bool = True,
    moe_inplace: bool = True,
):
    monkeypatch.setattr(lc, "_qsa_compact_indexer", lambda *a, **k: on)
    monkeypatch.setattr(lc, "_cuda_moe_reduce_inplace", lambda *a, **k: moe_inplace)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_installed_ggml_backends",
        staticmethod(lambda binary = None: frozenset({"cuda"})),
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_llama_server_runs_on_rocm", staticmethod(lambda binary = None: False)
    )


def _auto_qwen4(
    tmp_path,
    raise_cost_mib = 384,
    **kwargs,
):
    return _inkling_launch(
        tmp_path,
        arch = "qwen4exp",
        model_identifier = _QWEN4_ID,
        memory = ((0, 40_000, 48_000),),
        raise_cost_mib = raise_cost_mib,
        n_ctx = 0,
        kv_per_cell = 48 * 1024,
        **{"qsa_layers": True, **kwargs},
    )


def _ctx(cmd):
    return int(cmd[cmd.index("-c") + 1])


def test_a_pinned_qwen4_keeps_512_when_the_raise_costs_context(
    tmp_path, _inkling_host, _inkling_log, _discrete_linux_host, monkeypatch
):
    # No proven row-list card: before the pins the raise kept 512 here.
    _proven_cards(monkeypatch, set())
    _compact_build(monkeypatch, on = False)
    (tmp_path / "off").mkdir()
    _backend, kept = _auto_qwen4(tmp_path / "off", raise_cost_mib = 32)
    _compact_build(monkeypatch, on = True)
    (tmp_path / "on").mkdir()
    backend, cmd = _auto_qwen4(tmp_path / "on", raise_cost_mib = 32)

    assert _ubatch_values(kept) == [], kept
    assert backend._qsa_compact
    # The largest micro-batch that fits at today's context, never below it.
    # Here the raise costs more than the pins free at today's context: 512 stays, with the context
    # the pins priced (the golden launch table holds the real models' raises).
    assert _ubatch_values(cmd) == [], cmd
    assert _ctx(cmd) >= _ctx(kept), (_ctx(cmd), _ctx(kept))
    assert any("keeping --ubatch-size 512" in line for line in _inkling_log), _inkling_log


@pytest.mark.parametrize("raise_cost_mib", [32, 384, 2048, 8192])
def test_a_pinned_raise_never_costs_auto_context(
    tmp_path, _inkling_host, _inkling_log, _discrete_linux_host, monkeypatch, raise_cost_mib
):
    _proven_cards(monkeypatch, set())
    _compact_build(monkeypatch, on = False)
    (tmp_path / "off").mkdir()
    _backend, today = _auto_qwen4(tmp_path / "off", raise_cost_mib = raise_cost_mib)
    _compact_build(monkeypatch, on = True)
    (tmp_path / "on").mkdir()
    _backend, cmd = _auto_qwen4(tmp_path / "on", raise_cost_mib = raise_cost_mib)
    assert _ctx(cmd) >= _ctx(today), (raise_cost_mib, _ctx(cmd), _ctx(today), cmd)


@pytest.mark.parametrize("moe_inplace", [False, True])
def test_a_pinned_qwen4_keeps_512(
    tmp_path, _inkling_host, _inkling_log, _discrete_linux_host, monkeypatch, moe_inplace
):
    _proven_cards(monkeypatch, set())
    _compact_build(monkeypatch, on = True, moe_inplace = moe_inplace)
    backend, cmd = _auto_qwen4(tmp_path, raise_cost_mib = 32)
    assert backend._qsa_compact and backend._moe_reduce_inplace is moe_inplace
    assert _ubatch_values(cmd) == [], cmd


def test_a_spilled_qwen4_plans_as_today(
    tmp_path, _inkling_host, _inkling_log, _discrete_linux_host, monkeypatch
):
    # Experts in host RAM: the compact indexer's context would take VRAM from the expert cache.
    _proven_cards(monkeypatch, set())
    _compact_build(monkeypatch, on = False)
    (tmp_path / "off").mkdir()
    _backend, today = _auto_qwen4(tmp_path / "off", size_gib = 60)
    _compact_build(monkeypatch, on = True)
    (tmp_path / "on").mkdir()
    backend, cmd = _auto_qwen4(tmp_path / "on", size_gib = 60)
    assert not backend._qsa_compact and not backend._moe_reduce_inplace
    assert _ctx(cmd) == _ctx(today), (cmd, today)


@pytest.mark.parametrize(
    "env, marker, on",
    [
        ({}, True, True),
        ({}, False, False),
        ({"UNSLOTH_MOE_REDUCE_INPLACE": "off"}, True, False),
        ({"GGML_CUDA_MOE_REDUCE_INPLACE": "1"}, False, True),
        ({"GGML_CUDA_MOE_REDUCE_INPLACE": "0"}, True, False),
    ],
)
def test_moe_reduce_inplace_follows_the_marker_the_switch_and_the_user(
    tmp_path, monkeypatch, env, marker, on
):
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: tmp_path)
    names = [b"GGML_CUDA_MOE_REDUCE_INPLACE"] if marker else []
    (tmp_path / "libggml-cuda.so").write_bytes(b"x\0" + b"".join(n + b"\0" for n in names))
    assert lc._cuda_moe_reduce_inplace("llama-server", env) is on


def test_the_switch_turns_the_compact_indexer_off(
    tmp_path, _inkling_host, _discrete_linux_host, monkeypatch
):
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: tmp_path)
    (tmp_path / "libllama.so").write_bytes(b"x\0" + _ALLFIT.encode() + b"\0")
    monkeypatch.setattr(
        LlamaCppBackend,
        "_installed_ggml_backends",
        staticmethod(lambda binary = None: frozenset({"cuda"})),
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_llama_server_runs_on_rocm", staticmethod(lambda binary = None: False)
    )
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_COMPACT", "off")
    (tmp_path / "off").mkdir()
    backend, _cmd = _auto_qwen4(tmp_path / "off")
    assert not backend._qsa_compact
    monkeypatch.delenv("UNSLOTH_QWEN4_QSA_COMPACT")
    (tmp_path / "on").mkdir()
    backend, _cmd = _auto_qwen4(tmp_path / "on")
    assert backend._qsa_compact


def test_rocm_keeps_the_dense_indexer(tmp_path, _inkling_host, _discrete_linux_host, monkeypatch):
    _compact_build(monkeypatch, on = True)
    monkeypatch.setattr(
        LlamaCppBackend, "_llama_server_runs_on_rocm", staticmethod(lambda binary = None: True)
    )
    backend, _cmd = _auto_qwen4(tmp_path)
    assert not backend._qsa_compact


def test_a_previous_inkling_load_leaves_no_pin_behind(
    tmp_path, _inkling_host, _inkling_log, _discrete_linux_host, monkeypatch
):
    # One backend serves every load: Inkling's causal_seqs must not reprice the next model's slots.
    _proven_cards(monkeypatch, set())
    _compact_build(monkeypatch, on = False)
    (tmp_path / "clean").mkdir()
    _backend, today = _auto_qwen4(tmp_path / "clean")
    load = LlamaCppBackend.load_model

    def after_inkling(self, *args, **kwargs):
        self._inkling2_seqs = True
        return load(self, *args, **kwargs)

    monkeypatch.setattr(LlamaCppBackend, "load_model", after_inkling)
    (tmp_path / "stale").mkdir()
    backend, cmd = _auto_qwen4(tmp_path / "stale")
    assert not backend._inkling2_seqs
    assert _ctx(cmd) == _ctx(today), (cmd, today)
