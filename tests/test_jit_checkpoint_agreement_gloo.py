# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""enable_jit_checkpoint on two ranks (gloo, CPU): a SIGTERM that reaches the ranks a moment apart must still make
every rank save at the same check. transformers' own callback acts on each rank's flag alone (the control case
below saves at different checks, which hangs a real run inside the collective save). _jit_checkpoint.py is loaded
on its own (no GPU); the save itself is stubbed to record where it ran."""

import importlib.util
import multiprocessing
import os
import types
from pathlib import Path

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_layout_agree_gloo import _spawn  # noqa: E402

jit = pytest.importorskip("transformers.trainer_jit_checkpoint")

HOOKS = ("on_step_begin", "on_pre_optimizer_step", "on_step_end")


@pytest.fixture(autouse = True)
def _keep_signal_handlers():
    """Trainers built here may never reach on_train_end, so restore the process's signal handlers after each test."""
    import signal

    names = [n for n in ("SIGTERM", "SIGUSR1") if hasattr(signal, n)]
    saved = {n: signal.getsignal(getattr(signal, n)) for n in names}
    yield
    for n, handler in saved.items():
        if handler is not None:
            signal.signal(getattr(signal, n), handler)


def _module():
    path = Path(__file__).resolve().parents[1] / "unsloth/models/_jit_checkpoint.py"
    spec = importlib.util.spec_from_file_location("_test_jit_checkpoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _trainer():
    callback = jit.JITCheckpointCallback()
    trainer = types.SimpleNamespace(args = types.SimpleNamespace(enable_jit_checkpoint = True))
    callback.set_trainer(trainer)
    trainer.callback_handler = types.SimpleNamespace(callbacks = [object(), callback])
    return trainer, callback


def _drive(
    callback,
    flip_at,
    checks = 12,
):
    """Returns check indices where a checkpoint was written; SIGTERM fires just before flip_at."""
    manager = callback.jit_manager
    saved = []

    def execute():
        manager.is_checkpoint_requested = False
        saved.append(index[0])

    manager.execute_jit_checkpoint = execute
    index = [0]
    control = types.SimpleNamespace(should_training_stop = False, should_save = False)
    for i in range(checks):
        index[0] = i
        if i == flip_at:
            manager._enable_checkpoint()
        getattr(callback, HOOKS[i % len(HOOKS)])(None, None, control)
    return saved


def _worker(rank, world, port, out, agree):
    import datetime

    import torch.distributed as dist

    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 60)
    )
    try:
        trainer, callback = _trainer()
        if agree:
            assert _module().install_jit_checkpoint_agreement(trainer)
        out.put(
            (rank, _drive(callback, flip_at = 4 + rank))
        )  # rank 1 hears the signal one check later
        dist.barrier()  # a rank that leaves first can close the group while its peer is still joining
    finally:
        dist.destroy_process_group()


def _run(agree):
    results = dict(_spawn(_worker, agree))
    assert sorted(results) == [0, 1]
    return results


def test_ranks_save_at_the_same_check():
    out = _run(agree = True)
    assert out[0] == out[1] == [4]


def test_control_transformers_alone_saves_at_different_checks():
    out = _run(agree = False)
    assert out[0] == [4] and out[1] == [5]


def test_single_process_keeps_transformers_behaviour():
    trainer, callback = _trainer()
    assert _module().install_jit_checkpoint_agreement(trainer)
    assert _drive(callback, flip_at = 3) == [3]


def test_second_train_call_can_checkpoint_again():
    trainer, callback = _trainer()
    assert _module().install_jit_checkpoint_agreement(trainer)
    assert _drive(callback, flip_at = 2) == [2]
    assert _drive(callback, flip_at = 5) == []  # same run: already checkpointed
    callback.on_train_begin(None, None, None)
    assert _drive(callback, flip_at = 1) == [1]


def test_sigterm_before_train_begin_still_checkpoints():
    # transformers alone saves at the first check when the timer fired before train() reached on_train_begin.
    trainer, callback = _trainer()
    assert _module().install_jit_checkpoint_agreement(trainer)
    callback.jit_manager._enable_checkpoint()
    callback.on_train_begin(None, None, None)
    assert _drive(callback, flip_at = None) == [0]


def test_off_without_the_flag_or_by_env(monkeypatch):
    m = _module()
    trainer, _ = _trainer()
    trainer.args.enable_jit_checkpoint = False
    assert m.install_jit_checkpoint_agreement(trainer) is False
    trainer, _ = _trainer()
    monkeypatch.setenv("UNSLOTH_JIT_CHECKPOINT_AGREE", "0")
    assert m.install_jit_checkpoint_agreement(trainer) is False


def _drive_signal(
    callback,
    signal_at,
    checks = 12,
):
    import signal

    manager = callback.jit_manager
    saved = []

    def execute():
        manager.is_checkpoint_requested = False
        saved.append(index[0])

    manager.execute_jit_checkpoint = execute
    index = [0]
    control = types.SimpleNamespace(should_training_stop = False, should_save = False)
    for i in range(checks):
        index[0] = i
        if i == signal_at:
            os.kill(os.getpid(), signal.SIGUSR1)
        getattr(callback, HOOKS[i % len(HOOKS)])(None, None, control)
        if saved and control.should_training_stop:
            break
    return saved


def _sigusr1_worker(rank, world, port, out, _unused):
    import datetime

    import torch.distributed as dist

    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 60)
    )
    try:
        trainer, callback = _trainer()
        assert _module().install_jit_checkpoint_agreement(trainer)
        out.put((rank, _drive_signal(callback, signal_at = 3 if rank == 0 else None)))
    finally:
        dist.destroy_process_group()


sigusr1 = pytest.mark.skipif(
    not hasattr(__import__("signal"), "SIGUSR1"), reason = "no SIGUSR1 on this platform"
)


@sigusr1
def test_sigusr1_on_one_rank_saves_on_every_rank_at_the_same_check():
    results = dict(_spawn(_sigusr1_worker, None))
    assert results == {0: [3], 1: [3]}


@sigusr1
def test_sigusr1_single_process_saves_then_stops_and_restores_the_handler():
    import signal

    assert signal.getsignal(signal.SIGUSR1) is signal.SIG_DFL
    trainer, callback = _trainer()
    assert _module().install_jit_checkpoint_agreement(trainer)
    try:
        assert signal.getsignal(signal.SIGUSR1) is not signal.SIG_DFL
        assert _drive_signal(callback, signal_at = 2) == [2]
        assert _drive_signal(callback, signal_at = 1) == []
    finally:
        callback.on_train_end(None, None, None)
    assert signal.getsignal(signal.SIGUSR1) is signal.SIG_DFL


@sigusr1
def test_sigusr1_keeps_an_existing_handler_and_the_kill_switch(monkeypatch):
    import signal

    seen = []
    previous = signal.signal(signal.SIGUSR1, lambda *a: seen.append(1))
    try:
        mine = signal.getsignal(signal.SIGUSR1)
        trainer, callback = _trainer()
        assert _module().install_jit_checkpoint_agreement(trainer)
        assert signal.getsignal(signal.SIGUSR1) is mine
        assert _drive_signal(callback, signal_at = 2) == [] and seen == [1]
        callback.on_train_end(None, None, None)
        assert signal.getsignal(signal.SIGUSR1) is mine
    finally:
        signal.signal(signal.SIGUSR1, previous)
    monkeypatch.setenv("UNSLOTH_JIT_CHECKPOINT_SIGUSR1", "0")
    trainer, callback = _trainer()
    assert _module().install_jit_checkpoint_agreement(trainer)
    assert signal.getsignal(signal.SIGUSR1) is signal.SIG_DFL


@sigusr1
def test_sigusr1_reaches_the_trainer_that_is_training():
    import signal

    first, first_cb = _trainer()
    assert _module().install_jit_checkpoint_agreement(first)
    second, second_cb = _trainer()
    assert _module().install_jit_checkpoint_agreement(second)
    second_cb.on_train_begin(None, None, None)
    assert _drive_signal(first_cb, signal_at = None) == []
    assert _drive_signal(second_cb, signal_at = 2) == [2]
    second_cb.on_train_end(None, None, None)
    assert signal.getsignal(signal.SIGUSR1) is signal.SIG_DFL
    first_cb.on_train_begin(None, None, None)
    assert _drive_signal(first_cb, signal_at = 1) == [1]
    second_cb.on_train_end(None, None, None)
    assert signal.getsignal(signal.SIGUSR1) is not signal.SIG_DFL
    first_cb.on_train_end(None, None, None)
    assert signal.getsignal(signal.SIGUSR1) is signal.SIG_DFL


@sigusr1
def test_sigusr1_keeps_a_native_handler():
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1)
    try:
        trainer, callback = _trainer()
        assert _module().install_jit_checkpoint_agreement(trainer)
        assert getattr(callback, "_unsloth_sigusr1_handler", None) is None
        assert signal.getsignal(signal.SIGUSR1) is signal.SIG_DFL
    finally:
        faulthandler.unregister(signal.SIGUSR1)
