# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import gc
import inspect
import sys
import weakref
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


@pytest.mark.skipif(sys.platform != "win32", reason = "Intel's OpenMP comes with PyTorch for Windows")
def test_the_library_pytorch_loaded_takes_the_wait(monkeypatch, fresh):
    for name in ("KMP_BLOCKTIME", "OMP_WAIT_POLICY"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    library = fresh()
    if library is None:
        pytest.skip("this PyTorch uses another OpenMP")
    before = library.kmp_get_blocktime()
    assert before > wait.WAIT_MS
    with pytest.raises(ValueError), wait.short_openmp_wait():
        assert library.kmp_get_blocktime() == wait.WAIT_MS
        raise ValueError
    assert library.kmp_get_blocktime() == before


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)

    def forward(
        self,
        x,
        labels = None,
    ):
        out = self.layer(x)
        return {"loss": ((out - labels) ** 2).mean(), "logits": out}


def test_each_training_and_evaluation_asks_its_own_trainer(monkeypatch, tmp_path):
    import transformers.trainer as module

    library = _OpenMP()
    monkeypatch.setattr(wait, "_openmp", lambda: library)
    monkeypatch.setattr(prefetch, "sys", SimpleNamespace(platform = "win32", modules = sys.modules))
    monkeypatch.setenv("UNSLOTH_BATCH_PREFETCH", "1")  # auto leaves CPU training alone
    monkeypatch.setattr(module, "skip_first_batches", module.skip_first_batches)
    asked, made, fail = [], [], []
    on_card = [True]
    monkeypatch.setattr(
        prefetch, "_steps_stay_on_the_card", lambda t: asked.append(id(t)) or on_card[0]
    )

    class Trainer(module.Trainer):
        train = inspect.unwrap(module.Trainer.train)
        evaluation_loop = inspect.unwrap(module.Trainer.evaluation_loop)
        _unsloth_batch_prefetch = False

    prefetch.install(Trainer)

    def collate(rows):
        made.append(library.ms)
        if fail:
            raise ValueError("a broken picture")
        x = torch.stack(rows).float()
        return {"x": x, "labels": x}

    trainer = Trainer(
        model = _Net(),
        args = module.TrainingArguments(
            output_dir = str(tmp_path),
            use_cpu = True,
            report_to = "none",
            save_strategy = "no",
            remove_unused_columns = False,
            disable_tqdm = True,
            per_device_train_batch_size = 2,
            num_train_epochs = 1,
        ),
        train_dataset = _Rows(),
        eval_dataset = _Rows(),
        data_collator = collate,
    )
    for run in (trainer.train, trainer.evaluate, trainer.train):
        made.clear()
        run()
        assert made and set(made) == {wait.WAIT_MS} and library.ms == 200
    assert asked == [id(trainer)] * 3

    on_card[0] = False
    made.clear()
    trainer.train()
    assert set(made) == {200}

    on_card[0] = True
    fail.append(True)
    with pytest.raises(ValueError, match = "a broken picture"):
        trainer.train()
    assert made[-1] == wait.WAIT_MS and library.ms == 200

    held = prefetch._Run("auto", 1, trainer = trainer)
    gone = weakref.ref(trainer)
    del trainer, run
    gc.collect()
    assert gone() is None and held.trainer() is None
