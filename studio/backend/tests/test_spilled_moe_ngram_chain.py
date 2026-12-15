# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ngram-mod chained with MTP drafts short when a MoE's routed experts spill to host RAM."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_drafter_launch_flags import _backend  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402

QWEN4 = "unsloth/Qwen4-35B-A3B-GGUF"


def _flags(
    monkeypatch,
    mode,
    *,
    spilled,
    moe = True,
    gpus = True,
    flavor = "new",
    **kwargs,
):
    backend = _backend(monkeypatch)
    backend.probe_server_capabilities()["ngram_mod_flavor"] = flavor
    backend._architecture = "qwen4exp"
    backend._nextn_predict_layers = 1
    monkeypatch.setattr(type(backend), "n_moe_layers", property(lambda self: 40 if moe else 0))
    return backend._build_speculative_flags(
        speculative_type = mode,
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = QWEN4,
        model_path = None,
        gpus = gpus,
        binary = "/fake/llama-server",
        spilled = spilled,
        **kwargs,
    )


def _value(flags, name):
    return int(flags[flags.index(name) + 1]) if name in flags else None


def test_a_spilled_moe_caps_the_chained_ngram_draft(monkeypatch):
    monkeypatch.delenv(lc._SPILLED_MOE_NGRAM_N_MAX_ENV, raising = False)
    flags = _flags(monkeypatch, "mtp+ngram", spilled = True)
    assert flags[flags.index("--spec-type") + 1] == "ngram-mod,draft-mtp", flags
    cap = lc._SPILLED_MOE_NGRAM_N_MAX_DEFAULT
    assert _value(flags, "--spec-ngram-mod-n-max") == cap, flags
    assert _value(flags, "--spec-ngram-mod-n-min") == min(48, cap), flags


@pytest.mark.parametrize("flavor", ["legacy", None])
def test_no_cap_is_logged_when_the_build_cannot_apply_it(monkeypatch, flavor):
    monkeypatch.delenv(lc._SPILLED_MOE_NGRAM_N_MAX_ENV, raising = False)
    logged = []
    monkeypatch.setattr(lc.logger, "info", lambda msg, *args, **kw: logged.append(msg))
    flags = _flags(monkeypatch, "mtp+ngram", spilled = True, flavor = flavor)
    assert "--spec-ngram-mod-n-max" not in flags, flags
    assert not [m for m in logged if "ngram-mod drafts at most" in m], logged


@pytest.mark.parametrize("spilled,moe", [(False, True), (True, False)], ids = ["resident", "dense"])
def test_a_resident_or_dense_launch_keeps_ngram_mods_draft(monkeypatch, spilled, moe):
    monkeypatch.delenv(lc._SPILLED_MOE_NGRAM_N_MAX_ENV, raising = False)
    flags = _flags(monkeypatch, "mtp+ngram", spilled = spilled, moe = moe)
    assert _value(flags, "--spec-ngram-mod-n-max") == 64, flags
    assert _value(flags, "--spec-ngram-mod-n-min") == 48, flags


def test_a_cpu_drafter_alone_keeps_ngram_mods_draft(monkeypatch):
    # --spec-draft-device cpu sets spilled; the target's experts stay resident.
    monkeypatch.delenv(lc._SPILLED_MOE_NGRAM_N_MAX_ENV, raising = False)
    flags = _flags(monkeypatch, "mtp+ngram", spilled = True, target_spilled = False)
    assert _value(flags, "--spec-ngram-mod-n-max") == 64, flags
    assert _value(flags, "--spec-ngram-mod-n-min") == 48, flags


@pytest.mark.parametrize(
    "raw,expected",
    [("off", 64), ("16", 16), ("2", 2), ("0", 64), ("100", 64), ("-3", None), ("junk", None)],
)
def test_the_cap_follows_its_switch(monkeypatch, raw, expected):
    monkeypatch.setenv(lc._SPILLED_MOE_NGRAM_N_MAX_ENV, raw)
    flags = _flags(monkeypatch, "mtp+ngram", spilled = True)
    want = lc._SPILLED_MOE_NGRAM_N_MAX_DEFAULT if expected is None else expected
    assert _value(flags, "--spec-ngram-mod-n-max") == want, flags
    assert _value(flags, "--spec-ngram-mod-n-min") == min(48, want), flags


def test_auto_never_chains_ngram_on_a_spilled_moe(monkeypatch):
    flags = _flags(
        monkeypatch,
        None,
        spilled = True,
        embedded_mtp_partial_offload = True,
        embedded_mtp_spill_keeps = True,
    )
    assert flags[flags.index("--spec-type") + 1] == "draft-mtp", flags
    assert "--spec-ngram-mod-n-max" not in flags, flags
