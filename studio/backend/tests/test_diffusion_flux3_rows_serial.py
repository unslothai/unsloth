# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A multi-image FLUX.3 request renders one image per modular call wherever concurrent requests render one at a
time (request_batching serial): each image is then the single request's render. CPU only."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.inference import diffusion as D  # noqa: E402
from core.inference import diffusion_families as families  # noqa: E402
from core.inference.diffusion_flux3 import (  # noqa: E402
    FLUX3_KLEIN_BASE_FAMILY_NAME,
    FLUX3_KLEIN_FAMILY_NAME,
)

JOBS = [("a", 1), ("a", 2), ("b", 3), ("a", 4)]


def _family(name):
    return next(f for f in families._FAMILIES if f.name == name)


class _Backend:
    """Just what ``_flux3_rows_alone`` reads: ``request_batching``."""

    def __init__(self, policy):
        self.policy = policy

    def request_batching(self):
        if isinstance(self.policy, Exception):
            raise self.policy
        return self.policy


def _rows_alone(policy, name = FLUX3_KLEIN_FAMILY_NAME):
    return D.DiffusionBackend._flux3_rows_alone(
        _Backend(policy), SimpleNamespace(family = _family(name))
    )


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DIFFUSION_FLUX3_ROWS_SERIAL", raising = False)
    monkeypatch.setattr(D.batch_idle_race, "racing", lambda: False)


def test_rows_alone_chunks_one_image_per_call():
    for name in (FLUX3_KLEIN_FAMILY_NAME, FLUX3_KLEIN_BASE_FAMILY_NAME):
        assert D._generation_chunks(_family(name), JOBS, 1, rows_alone = True) == [[j] for j in JOBS]
        # unchanged without it: one batched modular call per text window
        assert D._generation_chunks(_family(name), JOBS, 1) == [JOBS]


@pytest.mark.parametrize("name", [FLUX3_KLEIN_FAMILY_NAME, FLUX3_KLEIN_BASE_FAMILY_NAME])
def test_serial_load_renders_rows_alone(name):
    assert _rows_alone({"mode": "serial", "reason": "resident weights"}, name)


@pytest.mark.parametrize("mode", ["measured", "compiled_sizes", "any"])
def test_loads_that_batch_requests_keep_the_batched_call(mode):
    assert not _rows_alone({"mode": mode, "reason": "x"})


def test_unreadable_policy_or_nothing_loaded_keeps_the_batched_call():
    assert not _rows_alone(None)
    assert not _rows_alone(RuntimeError("boom"))


def test_idle_race_and_kill_switch_keep_rows(monkeypatch):
    monkeypatch.setattr(D.batch_idle_race, "racing", lambda: True)
    assert not _rows_alone({"mode": "serial", "reason": "x"})
    monkeypatch.setattr(D.batch_idle_race, "racing", lambda: False)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_FLUX3_ROWS_SERIAL", "0")
    assert not _rows_alone({"mode": "serial", "reason": "x"})


def test_explicit_batch_race_keeps_rows():
    from core.inference import diffusion_cuda_graph as cuda_graph
    with cuda_graph.batch_rows(4):
        assert not _rows_alone({"mode": "serial", "reason": "x"})
    with cuda_graph.batch_rows(1):
        assert _rows_alone({"mode": "serial", "reason": "x"})


def test_other_families_are_untouched():
    other = _family("flux.2-klein")
    backend = _Backend({"mode": "serial", "reason": "x"})
    assert not D.DiffusionBackend._flux3_rows_alone(backend, SimpleNamespace(family = other))
    assert not D.DiffusionBackend._flux3_rows_alone(backend, SimpleNamespace(family = None))


def test_generate_passes_rows_alone_only_for_several_jobs():
    import inspect
    src = inspect.getsource(D.DiffusionBackend.generate)
    assert "rows_alone = len(jobs) > 1 and self._flux3_rows_alone(state, guidance)" in src
