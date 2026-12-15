# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A llama.cpp with ggml-org/llama.cpp#33007 attends to one Qwen4 slot's QSA selection through K/V row lists, so its
reserve holds no cell-wide KQ mask; the QSA scorer scratch stays. Only a plan named as one proven card takes it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402
from test_inkling_resident_ubatch import _cuda_rows  # noqa: E402, F401 -- fixture by name
from test_llama_cpp_placement import (  # noqa: E402, F401 -- fixtures by name
    _discrete_linux_host,
    _moe_cache_host,
    _pinned_host_ram,
)

_CTX = 600_000


@pytest.fixture(autouse = True)
def _pci_ids(monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", True)


def _qwen4(kv_rows: bool, card: int = 0) -> LlamaCppBackend:
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._architecture = "qwen4exp"
    backend._embedding_length = 2048
    backend._vocab_size = 248320
    backend._indexer_key_length = 128
    backend._compress_ratios = [0, 0, 0, 4] * 10 + [4]
    backend._n_layers = 41
    backend._nextn_predict_layers = 1
    backend._qsa_kv_rows_ids = frozenset({card}) if kv_rows else frozenset()
    return backend


def _ctx_bytes(
    kv_rows,
    ub,
    card = 0,
    **kw,
):
    kw.setdefault("flash_attn", True)
    kw.setdefault("n_parallel", 1)
    kw.setdefault("rows_gpu_ids", [card])
    return _qwen4(kv_rows, card)._compute_buffer_ctx_bytes(_CTX, ub, None, **kw)


@pytest.mark.parametrize("card", [0, 1])
@pytest.mark.parametrize("ub", [512, 2048])
def test_one_proven_card_drops_only_the_kq_mask(ub, card):
    # The f16 mask is 2 bytes per cell per ub token; the QSA scorer scratch is unchanged.
    assert _ctx_bytes(False, ub, card) - _ctx_bytes(True, ub, card) == 2 * ub * _CTX
    assert _ctx_bytes(True, ub) == _qwen4(True)._qsa_compute_bytes_per_cell(ub, n_parallel = 1) * _CTX


@pytest.mark.parametrize(
    "kw",
    [
        dict(n_parallel = 2),
        dict(flash_attn = False),
        dict(layer_split = True),
        dict(rows_gpu_ids = None),
        dict(rows_gpu_ids = [0, 1]),
        dict(rows_gpu_ids = [1]),
        dict(pci_indices = False),
        dict(qsa_layers = False),
    ],
)
def test_unproven_or_unmeasured_plans_keep_the_mask(monkeypatch, kw):
    kw = dict(kw)
    if "pci_indices" in kw:
        monkeypatch.setattr(LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", kw.pop("pci_indices"))
    if not kw.pop("qsa_layers", True):
        monkeypatch.setattr(LlamaCppBackend, "_qsa_compute_bytes_per_cell", lambda self, *a, **k: 0)
    assert _ctx_bytes(True, 2048, **kw) == _ctx_bytes(False, 2048, **kw)


@pytest.mark.parametrize(
    "content, env, expected",
    [
        (b"...indexer_sel_rows...", {}, True),
        # llama.cpp checks only that the variable is set.
        (b"...indexer_sel_rows...", {"LLAMA_KV_ROWS_DISABLE": "0"}, False),
        (b"...qsa_allfit_mask...", {}, False),
    ],
)
def test_the_marker_probe(tmp_path, content, env, expected):
    (tmp_path / "libllama.so.1").write_bytes(content)
    assert lc._llama_lib_has_qsa_kv_rows(tmp_path, env) is expected


@pytest.mark.parametrize(
    "caps, sms, expected",
    [
        ({0: 89, 1: 86}, frozenset({75, 80, 86, 89}), {0, 1}),
        # A V100 has no Turing MMA; an unreadable card is absent from caps.
        ({0: 89, 1: 70}, frozenset({70, 75, 80, 86, 89}), {0}),
        # An Ada card running a legacy bundle built for sm_50 / sm_61 runs sm_61 code.
        ({0: 89}, frozenset({50, 52, 60, 61}), set()),
        # An unknown SM list proves nothing about the bundle.
        ({0: 89}, None, set()),
    ],
)
def test_row_lists_need_proven_turing_mma_per_card(monkeypatch, caps, sms, expected):
    monkeypatch.setattr(LlamaCppBackend, "_cuda_compute_caps", classmethod(lambda cls: caps))
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_llama_cuda_sms", staticmethod(lambda binary = None: sms)
    )
    got = LlamaCppBackend._cuda_ids_running_at_least("/x/llama-server", lc._QSA_KV_ROWS_MIN_SM)
    assert got == frozenset(expected)


@pytest.mark.parametrize("ids, mask_dropped", [([0], True), ([0, 1], False), (None, False)])
def test_the_embedded_mtp_head_drops_the_mask_only_on_one_proven_card(ids, mask_dropped):
    rows = _qwen4(True)._mtp_draft_compute_bytes(_CTX, n_ubatch = 2048, rows_gpu_ids = ids)
    mask = _qwen4(False)._mtp_draft_compute_bytes(_CTX, n_ubatch = 2048, rows_gpu_ids = ids)
    assert mask - rows == (2 * 2048 * _CTX if mask_dropped else 0)


@pytest.mark.parametrize("gpus, named", [((0, 1), False), ((0,), True)])
def test_the_planner_names_the_embedded_mtp_heads_card(tmp_path, _cuda_rows, gpus, named):
    import test_llama_cpp_placement as placement
    import test_qwen4_mtp_draft_depth as depth

    backend, gguf = depth._qwen4_reserve_backend(tmp_path, ())
    memory = [(0, 24_576, 24_576), (1, 24_576, 24_576)]
    backend._get_gpu_memory = lambda _binary = None, **_kw: list(memory)
    backend._get_gpu_free_memory = lambda _binary = None, **_kw: [(i, f) for i, f, _t in memory]
    backend._select_gpus = lambda *a, **k: (list(gpus), False)
    backend._select_gpus_split_aware = lambda *a, **k: (list(gpus), False)
    seen = set()

    def draft_compute(*_a, **kw):
        ids = kw.get("rows_gpu_ids")
        seen.add(None if ids is None else tuple(ids))
        return 0

    backend._mtp_draft_compute_bytes = draft_compute
    placement._launch(
        backend, gguf, model_identifier = depth.Q4, n_ctx = 0, n_parallel = 1, speculative_type = "mtp"
    )
    assert seen, "the embedded MTP head was never priced"
    assert ((0,) in seen) is named, seen
    assert not any(ids is not None and len(ids) == 1 and ids != (0,) for ids in seen), seen
