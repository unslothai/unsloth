# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto and a model whose only drafter is a DFlash sidecar (unsloth/Muse-Glimmer-1.5-30B-GGUF: no MTP head, root
dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf). _AUTO_DFLASH_ONLY_DRAFTER_DEFAULT (on, measured archs) /
UNSLOTH_AUTO_DFLASH_ONLY_DRAFTER."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _sidecar_fit_helpers as h  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402
from test_mtp_drafter_companion import (  # noqa: E402
    _dflash_fetch_during_auto_load,
    _gguf_header,
    _qwen4_spill_load,
)

GLIMMER_BYTES = 14_610_000_000  # Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
SWITCH = "UNSLOTH_AUTO_DFLASH_ONLY_DRAFTER"


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)
    monkeypatch.delenv("UNSLOTH_AUTO_DFLASH", raising = False)


def _glimmer_files(
    tmp_path,
    nextn = None,
    arch = "muse-glimmer",
):
    kv = {"general.name": "Muse-Glimmer-1.5-30B", f"{arch}.block_count": 48}
    if nextn is not None:
        kv[f"{arch}.nextn_predict_layers"] = nextn
    return {
        "model": _gguf_header(tmp_path / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", arch, kv),
        "dflash": _gguf_header(tmp_path / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "dflash", {}),
    }


def _glimmer_load(
    monkeypatch,
    tmp_path,
    *,
    free_mib = 32_000,
    backend_kind = "cuda",
    switch = None,
    default = None,
    nextn = None,
    arch = "muse-glimmer",
    **kwargs,
):
    if switch is not None:
        monkeypatch.setenv(SWITCH, switch)
    if default is not None:
        monkeypatch.setattr(lc, "_AUTO_DFLASH_ONLY_DRAFTER_DEFAULT", default)
    monkeypatch.setattr(
        LlamaCppBackend, "_get_gguf_size_bytes", staticmethod(lambda _path: GLIMMER_BYTES)
    )
    monkeypatch.setattr(lc, "_host_pinned_input_bytes", lambda *_a, **_k: 0)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_get_gpu_free_memory",
        staticmethod(lambda _binary = None, **_kw: [(0, free_mib)]),
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_mtp_draft_gpu_backend", lambda self, _binary = None: backend_kind
    )
    files = _glimmer_files(tmp_path, nextn, arch)
    return _dflash_fetch_during_auto_load(
        monkeypatch,
        supports_dspark = False,
        supports_dflash = True,
        dspark_cached = None,
        model_file = files["model"],
        dflash_file = files["dflash"],
        **kwargs,
    )


@pytest.mark.parametrize(
    "raw, default, arch, expected",
    [
        (None, False, "muse-glimmer", False),
        (None, True, "muse-glimmer", True),
        (None, True, "llama", False),  # default covers measured archs only
        ("", True, "muse-glimmer", True),
        ("auto", True, "muse-glimmer", True),
        ("1", False, "muse-glimmer", True),
        ("on", False, "llama", True),  # the switch covers any arch
        ("0", True, "muse-glimmer", False),
        ("off", True, "muse-glimmer", False),
    ],
)
def test_the_only_drafter_switch(monkeypatch, raw, default, arch, expected):
    if raw is not None:
        monkeypatch.setenv(SWITCH, raw)
    monkeypatch.setattr(lc, "_AUTO_DFLASH_ONLY_DRAFTER_DEFAULT", default)
    assert lc._auto_dflash_only_drafter_enabled(arch) is expected


def test_the_default_ships_on_for_muse_glimmer_only():
    assert lc._AUTO_DFLASH_ONLY_DRAFTER_DEFAULT is True
    assert lc._AUTO_DFLASH_ONLY_DRAFTER_ARCHS == frozenset({"muse-glimmer"})


# Device = 14.61 GB + 1 GiB KV floor = 15.68 GB; x1.1 = 17.25 GB, + 2.5 GiB drafter room = 19.94 GB, so the
# resident edge sits near 19.01k MiB free (a 16 GB card, 16.3k MiB, stays on ngram-mod).
@pytest.mark.parametrize(
    "free_mib, backend_kind, switch, default, expected",
    [
        (32_000, "cuda", None, None, True),  # shipped default: on
        (32_000, "cuda", None, False, False),  # default turned off
        (32_000, "cuda", "1", False, True),  # switch beats the default
        (24_000, "cuda", None, True, True),
        (19_100, "cuda", None, True, True),
        (18_900, "cuda", None, True, False),  # no room for the drafter beside the margin
        (16_303, "cuda", None, True, False),  # 16 GB card
        (12_000, "cuda", None, True, False),  # spills
        (32_000, "cuda", "0", True, False),  # env beats the default
        (32_000, "rocm", None, True, False),
        (32_000, "vulkan", None, True, False),
        (32_000, "metal", None, True, False),
        (32_000, "unified", None, True, False),
    ],
    ids = [
        "shipped_default",
        "default_off",
        "env_on",
        "24gb",
        "edge_in",
        "edge_out",
        "16gb",
        "spill",
        "env_off",
        "rocm",
        "vulkan",
        "metal",
        "unified",
    ],
)
def test_auto_fetches_and_uses_dflash_only_where_it_is_resident_on_cuda(
    monkeypatch, tmp_path, free_mib, backend_kind, switch, default, expected
):
    seen = _glimmer_load(
        monkeypatch,
        tmp_path,
        free_mib = free_mib,
        backend_kind = backend_kind,
        switch = switch,
        default = default,
    )
    assert seen["dflash_fetched"] is expected
    assert seen["dflash_promoted"] is expected


@pytest.mark.parametrize("switch, expected", [(None, False), ("1", True)])
def test_an_unmeasured_arch_needs_the_switch(monkeypatch, tmp_path, switch, expected):
    seen = _glimmer_load(monkeypatch, tmp_path, arch = "llama", switch = switch)
    assert seen["dflash_fetched"] is expected
    assert seen["dflash_promoted"] is expected


def test_auto_dflash_off_still_wins_over_the_switch(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_AUTO_DFLASH", "0")
    seen = _glimmer_load(monkeypatch, tmp_path, default = True)
    assert seen["dflash_fetched"] is False
    assert seen["dflash_promoted"] is False


def test_an_mtp_sidecar_keeps_auto_on_mtp(monkeypatch, tmp_path):
    seen = _glimmer_load(
        monkeypatch, tmp_path, default = True, mtp_draft_path = "/cache/snap/mtp-model-Q8_0.gguf"
    )
    assert seen["dflash_fetched"] is False
    assert seen["dflash_promoted"] is False


def test_an_embedded_mtp_head_keeps_auto_on_mtp(monkeypatch, tmp_path):
    seen = _glimmer_load(monkeypatch, tmp_path, default = True, nextn = 1)
    assert seen["dflash_fetched"] is False
    assert seen["dflash_promoted"] is False


@pytest.mark.parametrize(
    "free_mib, expected",
    [(24_000, True), (31_300, False), (15_800, False)],
    ids = ["mild_spill", "resident", "heavy_spill"],
)
def test_the_qwen4_spill_rule_is_unchanged_with_the_switch_on(
    monkeypatch, tmp_path, free_mib, expected
):
    monkeypatch.setenv(SWITCH, "1")
    seen = _qwen4_spill_load(monkeypatch, tmp_path, free_mib = free_mib)
    assert seen["dflash_fetched"] is expected
    assert seen["dflash_promoted"] is expected


@pytest.mark.parametrize("default", [False, True])
def test_a_cached_sidecar_auto_skips_logs_ngram_mod_not_keeping_mtp(monkeypatch, tmp_path, default):
    files = _glimmer_files(tmp_path)
    seen = _glimmer_load(
        monkeypatch,
        tmp_path,
        free_mib = 12_000 if default else 32_000,
        default = default,
        gguf_path = files["model"],
        dflash_draft_path = files["dflash"],
    )
    assert seen["dflash_promoted"] is False
    assert not any("keeping MTP" in m for m in seen["log"])
    assert any(m.startswith("Auto: no MTP head, so using %s") for m in seen["log"])


def test_a_model_with_mtp_still_logs_keeping_mtp(monkeypatch, tmp_path):
    files = _glimmer_files(tmp_path, nextn = 1)
    seen = _glimmer_load(
        monkeypatch,
        tmp_path,
        nextn = 1,
        gguf_path = files["model"],
        dflash_draft_path = files["dflash"],
    )
    assert any("Auto: keeping MTP" in m for m in seen["log"])
    assert not any("no MTP head" in m for m in seen["log"])


def _launch(
    monkeypatch,
    tmp_path,
    *,
    switch,
    vulkan = False,
    memory = h.ONE,
):
    if switch is not None:
        monkeypatch.setenv(SWITCH, switch)
    backend, gguf = h.cuda_backend(tmp_path, memory = memory, vulkan = vulkan, draft_key = "dflash")
    backend.probe_server_capabilities = lambda _binary = None: dict(h.CAPS, supports_ngram_mod = True)
    draft = h.sidecar(tmp_path, "dflash")
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, c: True,
        speculative_type = "auto",
        dflash_draft_path = draft,
    )
    assert cmds, "no llama-server launch"
    return backend, cmds[-1], draft


def test_launch_with_the_switch_off_runs_ngram_mod(monkeypatch, tmp_path):
    backend, cmd, _draft = _launch(monkeypatch, tmp_path, switch = "0")
    assert "--spec-default" in cmd
    assert h.last(cmd, "--model-draft") is None
    assert h.last(cmd, "--spec-type") is None
    assert backend._speculative_type == "default"
    assert backend.spec_drafter_kind == "ngram"


def test_launch_with_the_switch_on_runs_dflash(monkeypatch, tmp_path):
    backend, cmd, draft = _launch(monkeypatch, tmp_path, switch = "1")
    assert h.last(cmd, "--spec-type") == "draft-dflash"
    assert h.last(cmd, "--model-draft") == draft
    assert "--spec-default" not in cmd
    assert backend.spec_drafter_kind == "dflash"


def test_launch_on_vulkan_keeps_ngram_mod_with_the_switch_on(monkeypatch, tmp_path):
    backend, cmd, _draft = _launch(monkeypatch, tmp_path, switch = "1", vulkan = True)
    assert h.last(cmd, "--spec-type") != "draft-dflash"
    assert h.last(cmd, "--model-draft") is None


MIB = 1024 * 1024
# Muse Glimmer 1.5 + dflash Q4_K_M on an RTX PRO 6000 (-c 196096, 4 slots, -b 2048 -ub 512), CUDA0 buffers.
MEASURED_DRAFT_MODEL = 1784.23 * MIB
MEASURED_DRAFT_KV = 165.00 * MIB
MEASURED_DRAFT_COMPUTE = 62.37 * MIB
MEASURED_LAYER_INPUT = 260.00 * MIB
MEASURED_TARGET_COMPUTE_GROWTH = (695.71 - 456.31) * MIB
MEASURED_DFLASH_GPU = (
    MEASURED_DRAFT_MODEL
    + MEASURED_DRAFT_KV
    + MEASURED_DRAFT_COMPUTE
    + MEASURED_LAYER_INPUT
    + MEASURED_TARGET_COMPUTE_GROWTH
)


def _muse_dflash2_backend(
    monkeypatch,
    tmp_path,
    selector = True,
):
    kv = {"dflash.block_size": 16, "dflash.target_layers": [2, 14, 26, 38, 50]}
    if selector:
        kv["dflash.selector_rank"] = 256
    draft = _gguf_header(tmp_path / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "dflash", kv)
    backend = LlamaCppBackend()
    backend._architecture = "muse-glimmer"
    backend._embedding_length = 6656
    backend._vocab_size = 202048
    backend._kv_lora_rank = None
    monkeypatch.setattr(backend, "_mtp_draft_kv_bytes", lambda *_a, **_k: int(MEASURED_DRAFT_KV))
    db = LlamaCppBackend.__new__(LlamaCppBackend)
    db._architecture = "dflash"
    db._compute_activation_width = lambda: 79872
    db._embedding_length = 6656
    db._vocab_size = 202048
    db._n_heads = 32
    db._kv_key_length = 128
    db._qsa_compute_bytes_per_cell = lambda *_a, **_k: 0
    monkeypatch.setattr(backend, "_draft_backend_for", lambda _path: db)
    return backend, draft


def _dflash_gpu_reserve(
    backend,
    draft,
    n_parallel = 4,
    n_ubatch = 512,
):
    """What the plan charges the GPU for the drafter: the reserve plus the separately charged floor."""
    return (
        backend._estimate_mtp_overhead_bytes(
            196096,
            spec_draft_n_max = 3,
            drafter_path = draft,
            draft_weights_bytes = 1_750_000_000,
            n_parallel = n_parallel,
            mtp_keeps_target_ctx = False,
            target_rollback = False,
            n_ubatch = n_ubatch,
        )
        + backend._MTP_DRAFT_COMPUTE_BYTES
    )


def test_the_dflash2_reserve_matches_the_measured_muse_load(monkeypatch, tmp_path):
    backend, draft = _muse_dflash2_backend(monkeypatch, tmp_path)
    reserve = _dflash_gpu_reserve(backend, draft)
    # Never under the measured 2511 MiB, and no more than 160 MiB over it (was ~3.1 GiB).
    assert MEASURED_DFLASH_GPU <= reserve <= MEASURED_DFLASH_GPU + 160 * MIB


def test_the_dflash2_reserve_scales_with_slots_and_batch(monkeypatch, tmp_path):
    backend, draft = _muse_dflash2_backend(monkeypatch, tmp_path)
    four = _dflash_gpu_reserve(backend, draft)
    # Draft rows are (block + 1) per sequence; four more slots also verify four more rows sets.
    assert _dflash_gpu_reserve(backend, draft, n_parallel = 8) - four == pytest.approx(
        MEASURED_DRAFT_COMPUTE + backend._spec_verify_rows_bytes(4, 3), abs = MIB
    )
    # The layer-input buffer follows a ubatch past the default 2048 batch.
    assert _dflash_gpu_reserve(backend, draft, n_ubatch = 4096) - four == pytest.approx(
        MEASURED_LAYER_INPUT, abs = MIB
    )


def test_a_dflash_drafter_without_a_selector_keeps_the_old_price(monkeypatch, tmp_path):
    (tmp_path / "v2").mkdir()
    (tmp_path / "v1").mkdir()
    backend, dflash2 = _muse_dflash2_backend(monkeypatch, tmp_path / "v2")
    _backend, dflash1 = _muse_dflash2_backend(monkeypatch, tmp_path / "v1", selector = False)
    assert lc._dflash2_draft_shape(dflash2) == (16, 5)
    assert lc._dflash2_draft_shape(dflash1) is None
    kw = dict(n_parallel = 4, spec_draft_n_max = 3, nextn_only = False)
    old = backend._mtp_draft_compute_bytes(196096, drafter_path = dflash1, **kw)
    assert old >= backend._DFLASH_DRAFT_COMPUTE_BYTES
    assert old != backend._mtp_draft_compute_bytes(196096, drafter_path = dflash2, **kw)


def test_a_qwen4_target_keeps_the_old_dflash2_price(monkeypatch, tmp_path):
    backend, draft = _muse_dflash2_backend(monkeypatch, tmp_path)
    kw = dict(n_parallel = 4, spec_draft_n_max = 3, nextn_only = False)
    muse = backend._mtp_draft_compute_bytes(196096, drafter_path = draft, **kw)
    backend._architecture = "qwen4exp"
    qwen4 = backend._mtp_draft_compute_bytes(196096, drafter_path = draft, **kw)
    assert qwen4 != muse
    assert qwen4 >= backend._DFLASH_DRAFT_COMPUTE_BYTES
