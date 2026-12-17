# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A llama.cpp whose fit ladder prices the drafter itself ("fit ladder v1" builds) got
Studio's flat DSpark reserve on top ("--fit-target 10729" at 1M). That fit then refused to load
("not loading the model: ... short of its free memory target"), and Studio's retry dropped
speculative decoding, so DSpark was silently lost while the release build kept it.

Now: such a build gets no sidecar reserve, and a fit refusal with Studio's reserve in place retries
once without the reserve, keeping the drafter, before speculative decoding is given up."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _sidecar_fit_helpers as h  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402

REFUSAL = (
    "common_fit_check_shortfall: the model does not fit at this context size: CUDA0 is 9001 MiB "
    "short of its free memory target with the fewest layers it can hold",
    "common_fit_refuses_load: not loading the model: CUDA0 is 9001 MiB short of its free memory "
    "target with the fewest layers it can hold",
)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for k in (
        "UNSLOTH_FIT_LADDER_SKIPS_SIDECAR_RESERVE",
        "UNSLOTH_SIDECAR_RESERVE_REFUSAL_RETRY",
        "LLAMA_FIT_SIDECAR_SPILL",
    ):
        monkeypatch.delenv(k, raising = False)


def _ladder_build(monkeypatch, present = True):
    real = lc._fitter_has_marker

    def has_marker(binary, markers):
        if markers == getattr(lc, "_FIT_LADDER_MARKERS", (b"fit ladder v1",)):
            return present
        if markers == lc._FIT_SPILLS_SIDECARS_MARKERS:
            return False
        return real(binary, markers)

    monkeypatch.setattr(lc, "_fitter_has_marker", has_marker)


def _spec_type(cmd):
    return h.last(cmd, "--spec-type")


def test_release_build_keeps_the_sidecar_reserve(tmp_path, monkeypatch):
    _ladder_build(monkeypatch, present = False)
    backend, gguf = h.cuda_backend(tmp_path)
    cmd = h.dspark(backend, gguf, tmp_path)
    assert h.margin(cmd) >= 8 * 1024
    assert _spec_type(cmd) == "draft-dspark"


def test_fit_ladder_build_gets_no_sidecar_reserve(tmp_path, monkeypatch):
    _ladder_build(monkeypatch)
    backend, gguf = h.cuda_backend(tmp_path)
    cmd = h.dspark(backend, gguf, tmp_path)
    assert h.margin(cmd) < 4096
    assert _spec_type(cmd) == "draft-dspark"


@pytest.mark.parametrize(
    "key, value",
    [("UNSLOTH_FIT_LADDER_SKIPS_SIDECAR_RESERVE", "0"), ("LLAMA_FIT_SIDECAR_SPILL", "0")],
)
def test_kill_switches_keep_the_reserve(tmp_path, monkeypatch, key, value):
    _ladder_build(monkeypatch)
    monkeypatch.setenv(key, value)
    backend, gguf = h.cuda_backend(tmp_path)
    cmd = h.dspark(backend, gguf, tmp_path)
    assert h.margin(cmd) >= 8 * 1024


def _refused_then_loads(tmp_path):
    backend, gguf = h.cuda_backend(tmp_path)
    return h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: i > 0,
        crash = lambda i, cmd: 1 if i == 0 else None,
        stdout = lambda i, cmd: REFUSAL if i == 0 else (),
        speculative_type = "dspark",
        dspark_draft_path = h.sidecar(tmp_path),
    )


def test_fit_refusal_retries_without_the_reserve_and_keeps_dspark(tmp_path, monkeypatch):
    _ladder_build(monkeypatch, present = False)
    cmds = _refused_then_loads(tmp_path)
    assert len(cmds) == 2, cmds
    assert h.margin(cmds[0]) >= 8 * 1024
    assert _spec_type(cmds[1]) == "draft-dspark"
    assert h.margin(cmds[1]) < 4096


def test_refusal_retry_kill_switch_drops_speculative_decoding(tmp_path, monkeypatch):
    _ladder_build(monkeypatch, present = False)
    monkeypatch.setenv("UNSLOTH_SIDECAR_RESERVE_REFUSAL_RETRY", "0")
    cmds = _refused_then_loads(tmp_path)
    assert len(cmds) == 2, cmds
    assert _spec_type(cmds[1]) != "draft-dspark"


def test_other_start_failures_still_drop_speculative_decoding(tmp_path, monkeypatch):
    _ladder_build(monkeypatch, present = False)
    backend, gguf = h.cuda_backend(tmp_path)
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: i > 0,
        crash = lambda i, cmd: 1 if i == 0 else None,
        stdout = lambda i, cmd: ("failed to create llama_context",) if i == 0 else (),
        speculative_type = "dspark",
        dspark_draft_path = h.sidecar(tmp_path),
    )
    assert len(cmds) == 2, cmds
    assert _spec_type(cmds[1]) != "draft-dspark"


def _vision_213_first_spawn(tmp_path):
    """First argv of the discussion-213 manual --fit load: 217 GB, mmproj-F16, DSpark, 1M, RTX 3090."""
    backend, gguf = h.cuda_backend(tmp_path, memory = ((0, 24_142, 24_576),))
    mmproj = tmp_path / "mmproj-F16.gguf"
    mmproj.write_bytes(b"clip")
    backend._resolve_launch_mmproj_path = lambda **_kw: str(mmproj)
    backend._mmproj_vram_bytes = lambda _path: 926 * h.MIB
    backend._get_gguf_size_bytes = lambda path: (
        8 * h.GIB
        if "dspark" in str(path)
        else (926 * h.MIB if "mmproj" in str(path) else 217 * h.GIB)
    )
    caps = dict(h.CAPS, supports_no_mmproj_offload = True)
    backend.probe_server_capabilities = lambda _binary = None: dict(caps)
    cmds = h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: True,
        n_ctx = 1040768,
        is_vision = True,
        dspark_draft_path = h.sidecar(tmp_path),
        **h.MANUAL_AUTO,
    )
    return cmds[0]


@pytest.mark.parametrize("ladder", [False, True])
def test_fit_ladder_build_leaves_the_projector_to_llama_cpp(tmp_path, monkeypatch, ladder):
    """The ladder prices the projector and the drafter: the discussion-213 manual --fit load keeps
    only the plain margin on a ladder build, and the CPU pin plus reserve on a release build."""
    _ladder_build(monkeypatch, present = ladder)
    cmd = _vision_213_first_spawn(tmp_path)
    assert ("--no-mmproj-offload" in cmd) is not ladder, cmd[-8:]
    assert (h.margin(cmd) >= 8 * 1024) is not ladder
    assert _spec_type(cmd) == "draft-dspark"
