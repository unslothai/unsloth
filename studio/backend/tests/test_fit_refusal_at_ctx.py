# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A llama.cpp fit that refuses the asked context ("the model does not fit at this context size",
then "not loading the model") exits at load with no GPU allocation error. A context Studio picked is
halved and retried; a typed one is kept and the load fails with llama.cpp's reason."""

from __future__ import annotations

import pytest

import core.inference.llama_cpp as lc

from . import _sidecar_fit_helpers as h

FITS = 131072
REFUSAL = [
    "E common_fit_params: the model does not fit at this context size: 1015 MiB short on CUDA0 at n_ubatch 64",
    "E common_init_from_params: not loading the model: 1015 MiB short on CUDA0 at n_ubatch 64",
    "E srv    load_model: failed to load model, '/m/model.gguf'",
]


@pytest.fixture(autouse = True)
def _studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    monkeypatch.delenv("UNSLOTH_FIT_REFUSAL_HALVES_CTX", raising = False)


def _ctx(cmd):
    return int(cmd[cmd.index("-c") + 1])


def _load(tmp_path, *, extra_args = None):
    backend, gguf = h.cuda_backend(tmp_path, memory = [(0, 400_000, 400_000)])
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **kw: n_ctx * 1024
    backend._context_length = 1048576
    return h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: _ctx(cmd) <= FITS,
        crash = lambda i, cmd: None if _ctx(cmd) <= FITS else 1,
        stdout = lambda i, cmd: () if _ctx(cmd) <= FITS else REFUSAL,
        n_ctx = 1048576,
        max_seq_length_auto_derived = True,
        extra_args = extra_args,
    )


def test_the_helper_halves_on_a_fit_refusal():
    out = "\n".join(REFUSAL)
    assert lc._halved_ctx_after_oom(["-c", "1048576"], out, lambda _o: False) == 524288


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FIT_REFUSAL_HALVES_CTX", "0")
    out = "\n".join(REFUSAL)
    assert lc._halved_ctx_after_oom(["-c", "1048576"], out, lambda _o: False) is None


def test_a_studio_context_the_fit_refuses_is_halved(tmp_path):
    cmds = _load(tmp_path)
    assert cmds and _ctx(cmds[0]) > FITS
    assert cmds.loaded is True
    assert _ctx(cmds[-1]) <= FITS


def test_a_typed_context_the_fit_refuses_is_kept(tmp_path):
    cmds = _load(tmp_path, extra_args = ["-c", "1048576"])
    assert cmds
    assert all(_ctx(c) == 1048576 for c in cmds)
