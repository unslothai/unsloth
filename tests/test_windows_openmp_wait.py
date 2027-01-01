# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("unsloth")

from unsloth import _windows_openmp_wait as wait
from unsloth.models import _batch_prefetch as prefetch


class _OpenMP:
    def __init__(self):
        self.ms = 200

    def kmp_get_blocktime(self):
        return self.ms

    def kmp_set_blocktime(self, ms):
        self.ms = ms


@pytest.fixture
def openmp(monkeypatch):
    library = _OpenMP()
    monkeypatch.setattr(wait, "_openmp", lambda: library)
    monkeypatch.setattr(sys, "platform", "win32")
    return library


class _Rows(torch.utils.data.Dataset):
    def __len__(self):
        return 12

    def __getitem__(self, i):
        return torch.tensor([i])


@pytest.mark.parametrize("ahead", [False, True])
def test_only_making_a_batch_has_the_short_wait(openmp, ahead):
    """Here and on the thread that makes batches ahead; the steps in between keep the old wait."""
    made = []

    def collate(rows):
        made.append(openmp.ms)
        return torch.stack(rows)

    loader = torch.utils.data.DataLoader(_Rows(), batch_size = 2, collate_fn = collate)
    run = prefetch._Run("on" if ahead else "auto", 2, on_cpu = True)
    assert prefetch.attach(loader, run)
    got = []
    for batch in loader:
        run.iterator.wait_idle()
        assert openmp.ms == 200
        got.append(batch)
    run.close()
    assert made == [1] * 6
    assert torch.equal(torch.cat(got).flatten(), torch.arange(12))


def test_a_batch_that_fails_puts_the_wait_back(openmp):
    with pytest.raises(KeyboardInterrupt), wait.short_openmp_wait():
        assert openmp.ms == 1
        raise KeyboardInterrupt
    assert openmp.ms == 200


@pytest.mark.parametrize("library", [None, object()])
def test_without_intels_openmp_batches_are_made_all_the_same(monkeypatch, library):
    monkeypatch.setattr(wait, "_openmp", lambda: library)
    with wait.short_openmp_wait():
        ran = True
    assert ran


@pytest.fixture
def fresh():
    wait._openmp.cache_clear()
    yield wait._openmp
    wait._openmp.cache_clear()


@pytest.mark.parametrize("name", ["KMP_BLOCKTIME", "OMP_WAIT_POLICY"])
def test_the_users_own_wait_stays(monkeypatch, fresh, name):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("looked for OpenMP"))
    monkeypatch.setenv(name, "200")
    assert fresh() is None


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_only_windows_with_an_nvidia_card(monkeypatch, fresh, platform):
    for name in ("KMP_BLOCKTIME", "OMP_WAIT_POLICY"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: platform != "win32")
    assert fresh() is None
