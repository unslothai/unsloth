# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
from types import SimpleNamespace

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
    monkeypatch.setattr(wait, "STATS", {"switches": 0})
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP", raising = False)
    return library


class _Rows(torch.utils.data.Dataset):
    def __len__(self):
        return 12

    def __getitem__(self, i):
        return torch.tensor([i])


def _trainer(*devices):
    class Trainer:
        args = SimpleNamespace(device = torch.device("cuda"))
        model = SimpleNamespace(
            parameters = lambda: [SimpleNamespace(device = torch.device(d)) for d in devices]
        )

    return Trainer()


def _batches(
    openmp,
    trainer,
    ahead = False,
):
    """The wait while each batch was made. Between batches it is always the old one."""
    made = []

    def collate(rows):
        made.append(openmp.ms)
        return torch.stack(rows)

    loader = torch.utils.data.DataLoader(_Rows(), batch_size = 2, collate_fn = collate)
    run = prefetch._Run("on" if ahead else "auto", 2, on_cpu = True, trainer = trainer)
    assert prefetch.attach(loader, run)
    got = []
    for batch in loader:
        run.iterator.wait_idle()
        assert openmp.ms == 200
        got.append(batch)
    run.close()
    assert torch.equal(torch.cat(got).flatten(), torch.arange(12))
    return made


@pytest.mark.parametrize("ahead", [False, True])
def test_only_making_a_batch_has_the_short_wait(openmp, ahead):
    """Here and on the thread that makes batches ahead."""
    assert _batches(openmp, _trainer("cuda", "cuda"), ahead) == [1] * 6
    assert wait.STATS["switches"] == 7  # six batches, and the look that finds the end


@pytest.mark.parametrize(
    "where", ["switch", "engine", "weight", "disk", "cpu training", "no trainer"]
)
def test_steps_that_compute_in_ram_run_as_before(openmp, monkeypatch, where):
    trainer = _trainer("cuda", {"weight": "cpu", "disk": "meta"}.get(where, "cuda"))
    if where == "switch":
        monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP", "1")
    elif where == "engine":
        trainer._unsloth_cpu_optimizer_step = object()
    elif where == "cpu training":
        trainer.args = SimpleNamespace(device = torch.device("cpu"))
    assert _batches(openmp, None if where == "no trainer" else trainer) == [200] * 6
    assert wait.STATS["switches"] == 0


def test_the_question_waits_for_the_optimizer(openmp):
    """Training makes the optimizer after this is installed and before its first batch."""
    trainer = _trainer("cuda")
    run = prefetch._Run("auto", 2, trainer = trainer)
    assert run.short_wait is None
    trainer._unsloth_cpu_optimizer_step = object()
    prefetch._short_openmp_wait(run)
    assert run.short_wait is False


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
