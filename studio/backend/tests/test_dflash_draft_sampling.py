# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A DFlash2 launch of Muse Glimmer samples its drafts like an MTP launch: at T > 0 the target checks
them by rejection sampling, so the reply keeps its distribution and more drafts are kept."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dflash_ngram_chain as chain  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402

_FLAG = "--spec-draft-sampling"


def _dflash2_gguf(path: Path, selector = True) -> str:
    kvs = [
        chain._gguf_str("general.architecture") + struct.pack("<I", 8) + chain._gguf_str("dflash"),
        chain._gguf_str("dflash.block_size") + struct.pack("<II", 4, 8),
        chain._gguf_str("dflash.target_layers") + struct.pack("<IIQ5I", 9, 4, 5, 1, 9, 17, 25, 33),
    ]
    if selector:
        kvs.append(chain._gguf_str("dflash.selector_rank") + struct.pack("<II", 4, 256))
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
    return str(path)


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for name in (
        lc._DFLASH_DRAFT_SAMPLING_ENV,
        lc._SPEC_DRAFT_SAMPLING_ENV,
        "LLAMA_ARG_SPEC_DRAFT_SAMPLING",
        chain.CHAIN_ENV,
        lc._DFLASH_DRAFT_N_MAX_ENV,
        lc._DFLASH_MUSE_DEEP_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)


def _launch(
    monkeypatch,
    tmp_path,
    *,
    selector = True,
    supported = True,
    **kw,
):
    monkeypatch.setattr(chain, "_dflash_gguf", lambda path: _dflash2_gguf(path, selector))
    real = chain._flags_backend

    def _backend(mp):
        backend = real(mp)
        caps = dict(backend.probe_server_capabilities("/fake/llama-server"))
        caps["supports_spec_draft_sampling"] = supported
        mp.setattr(
            lc.LlamaCppBackend,
            "probe_server_capabilities",
            classmethod(lambda cls, binary = None: caps),
        )
        return backend

    monkeypatch.setattr(chain, "_flags_backend", _backend)
    return chain._flags(monkeypatch, tmp_path, **kw)[1]


def _mode(flags):
    return flags[flags.index(_FLAG) + 1] if _FLAG in flags else None


@pytest.mark.parametrize("backend_kind", ["cuda", "rocm", "vulkan", "metal"])
def test_muse_samples_its_drafts(monkeypatch, tmp_path, backend_kind):
    flags = _launch(monkeypatch, tmp_path, backend_kind = backend_kind)
    wanted = "ngram-mod,draft-dflash" if backend_kind in ("cuda", "rocm") else "draft-dflash"
    assert chain._spec_type(flags) == wanted
    assert _mode(flags) == "probabilistic"
    assert flags.count(_FLAG) == 1


def test_only_the_new_flag_is_added(monkeypatch, tmp_path):
    with monkeypatch.context() as mp:
        on = _launch(mp, tmp_path)
    monkeypatch.setenv(lc._DFLASH_DRAFT_SAMPLING_ENV, "greedy")
    off = _launch(monkeypatch, tmp_path)
    assert _FLAG not in off
    i = on.index(_FLAG)
    assert on[:i] + on[i + 2 :] == off


@pytest.mark.parametrize("value", ["greedy", "0", "off", "false"])
def test_kill_switch(monkeypatch, tmp_path, value):
    monkeypatch.setenv(lc._DFLASH_DRAFT_SAMPLING_ENV, value)
    assert _mode(_launch(monkeypatch, tmp_path)) is None


def test_the_general_switch_still_wins(monkeypatch, tmp_path):
    monkeypatch.setenv(lc._SPEC_DRAFT_SAMPLING_ENV, "greedy")
    assert _mode(_launch(monkeypatch, tmp_path)) is None


def test_an_older_build_launches_as_before(monkeypatch, tmp_path):
    assert _mode(_launch(monkeypatch, tmp_path, supported = False)) is None


def test_a_first_generation_drafter_launches_as_before(monkeypatch, tmp_path):
    assert _mode(_launch(monkeypatch, tmp_path, selector = False)) is None


def test_a_user_choice_wins(monkeypatch, tmp_path):
    flags = _launch(monkeypatch, tmp_path, extra_args = [_FLAG, "greedy"])
    assert "probabilistic" not in flags


@pytest.mark.parametrize(
    "arch, raw, wanted",
    [
        ("muse-glimmer", None, True),
        ("qwen4exp", None, False),
        ("qwen4exp", "1", True),
        ("gemma4", "1", False),
        (None, None, False),
    ],
)
def test_targets(tmp_path, arch, raw, wanted):
    drafter = _dflash2_gguf(tmp_path / "dflash-x-Q8_0.gguf")
    env = {} if raw is None else {lc._DFLASH_DRAFT_SAMPLING_ENV: raw}
    assert lc._dflash_samples_its_drafts(arch, drafter, env) is wanted
