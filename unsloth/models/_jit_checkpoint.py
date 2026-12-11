# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TrainingArguments(enable_jit_checkpoint = True) on more than one rank: every rank saves at the same step.

transformers' JITCheckpointCallback (trainer_jit_checkpoint.py) arms a 3 s timer on SIGTERM and checks a per-rank
flag at on_step_begin / on_pre_optimizer_step / on_step_end / on_epoch_end. A scheduler signals each rank on its
own, so the timers fire at slightly different times. When one rank's flag flips before a check and another's after
it, the first rank enters _save_checkpoint (collective under DDP, FSDP2 and native FSDP2) while the second runs the
next step's collectives: the job hangs and leaves a checkpoint with only the incomplete sentinel. Measured on
2x T4 (native FSDP2): 21-36 ms between the two signals was enough.

Here the timer only marks the request as pending, and every check first takes the maximum of the pending flags
over all ranks (one int all_reduce on a CPU gloo group; every rank reaches the same checks in the same order), so
either every rank saves at that check or none does. A single process keeps transformers' behaviour.

SIGUSR1 requests the same save early: Slurm's `--signal=USR1@<seconds>` sends it ahead of the time limit.
"""

import os
import signal
import threading

import torch

__all__ = ["install_jit_checkpoint_agreement"]

_PENDING = "_unsloth_jit_pending"
_HOOKS = ("on_step_begin", "on_pre_optimizer_step", "on_step_end", "on_epoch_end")


def _world():
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
        return None
    return dist


def _agreement_group(dist):
    """CPU gloo group: host-side vote, no device sync; collective creation is fine at install."""
    if "gloo" in str(dist.get_backend()).lower():
        return None
    try:
        return dist.new_group(backend = "gloo")
    except Exception:
        return None


def _any_rank(dist, flag, group):
    device = "cpu"
    if group is None:
        backend = str(dist.get_backend()).lower()
        if "nccl" in backend and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        elif "xccl" in backend and hasattr(torch, "xpu") and torch.xpu.is_available():
            device = torch.device("xpu", torch.xpu.current_device())
    t = torch.tensor([1 if flag else 0], dtype = torch.int32, device = device)
    dist.all_reduce(t, op = dist.ReduceOp.MAX, group = group)
    return bool(t.item())


def _agree(manager):
    if getattr(manager, "_unsloth_jit_done", False):
        # After one agreed checkpoint training stops; later timers (another rank's signal, a repeat)
        # must not start another; all ranks set the flag at the same check and skip the vote.
        manager.is_checkpoint_requested = False
        return
    pending = bool(getattr(manager, _PENDING, False))
    dist = _world()
    if dist is not None:
        pending = _any_rank(dist, pending, getattr(manager, "_unsloth_jit_group", None))
    if pending:
        setattr(manager, _PENDING, False)
        manager._unsloth_jit_done = True
        manager.is_checkpoint_requested = True
    else:
        manager.is_checkpoint_requested = False


def _patch_manager(manager):
    if getattr(manager, "_unsloth_jit_agreement", False):
        return
    setattr(manager, _PENDING, False)
    dist = _world()
    manager._unsloth_jit_group = _agreement_group(dist) if dist is not None else None

    def _enable_checkpoint():
        # Timer only sets a flag; it applies at a check all ranks reach, so no rank acts alone.
        setattr(manager, _PENDING, True)

    manager._enable_checkpoint = _enable_checkpoint
    manager._unsloth_jit_agreement = True


def _sigusr1_wanted():
    return (
        hasattr(signal, "SIGUSR1")
        and os.environ.get("UNSLOTH_JIT_CHECKPOINT_SIGUSR1", "1").strip().lower()
        not in ("0", "false", "no", "off")
        and threading.current_thread() is threading.main_thread()
    )


def _os_sigusr1_is_default():
    """Python reports SIG_DFL for handlers set outside it (faulthandler.register, C extensions): ask the OS."""
    try:
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno = True)
        old = ctypes.create_string_buffer(
            512
        )  # >= sizeof(struct sigaction); sa_handler comes first
        if libc.sigaction(int(signal.SIGUSR1), None, old) != 0:
            return True
        return ctypes.c_void_p.from_buffer(old).value in (None, 0)
    except Exception:
        return True


def _install_sigusr1(callback):
    if not _sigusr1_wanted():
        return False
    try:
        current = signal.getsignal(signal.SIGUSR1)
        if current is getattr(callback, "_unsloth_sigusr1_handler", None):
            return True
        # Look through a leftover handler from an earlier Trainer.
        previous = getattr(current, "_unsloth_jit_previous", current)
        if previous is not signal.SIG_DFL:
            return False
        if current is signal.SIG_DFL and not _os_sigusr1_is_default():
            return False

        def _sigusr1_handler(signum, frame):
            manager = getattr(callback, "jit_manager", None)
            if manager is not None and not getattr(manager, "_unsloth_jit_done", False):
                manager._enable_checkpoint()

        _sigusr1_handler._unsloth_jit_previous = previous
        signal.signal(signal.SIGUSR1, _sigusr1_handler)
        callback._unsloth_sigusr1_handler = _sigusr1_handler
        return True
    except (ValueError, OSError):
        return False


def _restore_sigusr1(callback):
    handler = getattr(callback, "_unsloth_sigusr1_handler", None)
    callback._unsloth_sigusr1_handler = None
    if handler is None:
        return
    try:
        if signal.getsignal(signal.SIGUSR1) is handler:
            signal.signal(signal.SIGUSR1, handler._unsloth_jit_previous)
    except (ValueError, OSError):
        pass


def _wrap_hook(callback, name):
    original = getattr(callback, name, None)
    if original is None or getattr(original, "_unsloth_jit_agreement", False):
        return

    def hook(*args, **kwargs):
        manager = getattr(callback, "jit_manager", None)
        if manager is not None:
            _agree(manager)
        return original(*args, **kwargs)

    hook._unsloth_jit_agreement = True
    hook.__wrapped__ = original
    setattr(callback, name, hook)


def _wrap_train_begin(callback):
    original = callback.on_train_begin
    if getattr(original, "_unsloth_jit_agreement", False):
        return

    def on_train_begin(*args, **kwargs):
        # A later train() call on the same Trainer starts with no checkpoint taken. Only a request left by a
        # run that already checkpointed is stale: a SIGTERM heard before this train() still has to save.
        manager = getattr(callback, "jit_manager", None)
        if manager is not None:
            if getattr(manager, "_unsloth_jit_done", False):
                setattr(manager, _PENDING, False)
            manager._unsloth_jit_done = False
        _install_sigusr1(callback)
        return original(*args, **kwargs)

    on_train_begin._unsloth_jit_agreement = True
    setattr(callback, "on_train_begin", on_train_begin)


def _wrap_train_end(callback):
    original = getattr(callback, "on_train_end", None)
    if original is None or getattr(original, "_unsloth_jit_agreement", False):
        return

    def on_train_end(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            _restore_sigusr1(callback)

    on_train_end._unsloth_jit_agreement = True
    setattr(callback, "on_train_end", on_train_end)


def install_jit_checkpoint_agreement(trainer):
    """Called after Trainer.__init__. True when a JIT checkpoint callback was made rank-agreed."""
    if os.environ.get("UNSLOTH_JIT_CHECKPOINT_AGREE", "1") == "0":
        return False
    args = getattr(trainer, "args", None)
    if not getattr(args, "enable_jit_checkpoint", False):
        return False
    try:
        from transformers.trainer_jit_checkpoint import JITCheckpointCallback
    except Exception:
        return False
    handler = getattr(trainer, "callback_handler", None)
    done = False
    for callback in list(getattr(handler, "callbacks", None) or []):
        if not isinstance(callback, JITCheckpointCallback):
            continue
        manager = getattr(callback, "jit_manager", None)
        if manager is None:
            continue
        _patch_manager(manager)
        for name in _HOOKS:
            _wrap_hook(callback, name)
        _wrap_train_begin(callback)
        _wrap_train_end(callback)
        _install_sigusr1(callback)
        done = True
    return done
