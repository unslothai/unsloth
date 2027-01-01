# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("unsloth")

from unsloth import _windows_openmp_wait as wait
from unsloth.models import _gc_train_scope as scope


class _OpenMP:
    def __init__(self):
        self.ms, self.said = 200, []

    def kmp_get_blocktime(self):
        return self.ms

    def kmp_set_blocktime(self, ms):
        self.ms = ms
        self.said.append(ms)


def _trainer(train):
    trainer = type("Trainer", (), {"train": train})
    assert scope.patch_trainer_train_gc_scope(trainer)
    return trainer()


def test_training_shortens_the_wait_and_puts_it_back(monkeypatch):
    openmp, seen = _OpenMP(), []
    monkeypatch.setattr(wait, "_openmp", lambda: openmp)
    monkeypatch.setattr(sys, "platform", "win32")
    inner = _trainer(lambda self: seen.append(openmp.ms))
    outer = _trainer(lambda self: (inner.train(), seen.append(openmp.ms)))
    outer.train()
    assert seen == [1, 1] and openmp.said == [1, 200]


def test_a_stopped_training_puts_it_back(monkeypatch):
    openmp = _OpenMP()
    monkeypatch.setattr(wait, "_openmp", lambda: openmp)
    monkeypatch.setattr(sys, "platform", "win32")

    def train(self):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _trainer(train).train()
    assert openmp.ms == 200


@pytest.mark.parametrize("openmp", [None, object()])
def test_without_intels_openmp_training_goes_on(monkeypatch, openmp):
    monkeypatch.setattr(wait, "_openmp", lambda: openmp)
    with wait.short_openmp_wait():
        ran = True
    assert ran


@pytest.mark.parametrize("name", ["KMP_BLOCKTIME", "OMP_WAIT_POLICY"])
def test_the_users_own_wait_stays(monkeypatch, name):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("looked for OpenMP"))
    monkeypatch.setenv(name, "200")
    assert wait._openmp() is None


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_only_windows_with_an_nvidia_card(monkeypatch, platform):
    for name in ("KMP_BLOCKTIME", "OMP_WAIT_POLICY"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: platform != "win32")
    assert wait._openmp() is None
