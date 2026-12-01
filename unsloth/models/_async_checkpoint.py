# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_ASYNC_CHECKPOINT=1: a Trainer checkpoint's large files are written by a background thread.

Trainer._save_checkpoint runs as usual, but the model weights (safetensors / pytorch_model*.bin shards) and
optimizer.pt are only copied to host memory while training waits; a background thread writes them, then
trainer_state.json, then runs the checkpoint rotation. The copy finishes before _save_checkpoint returns, so the
next optimizer step cannot change what is written.

- Each deferred file is written to `<name>.unsloth-tmp` and renamed, so a file is either whole or absent.
- trainer_state.json is renamed in last, and older checkpoints are rotated out only after the new one is complete,
  so a crash while writing never removes the last complete checkpoint.
- The next save, the last step of the run, loading the best model and train() returning wait for the writer; a
  writer error is raised there. The run's final checkpoint is written synchronously (nothing is left to overlap).
- The host copy is plain pageable memory (no pinned buffer), at most UNSLOTH_ASYNC_CHECKPOINT_RAM_FRACTION (0.5) of
  the available RAM when the save starts. A file that does not fit is written synchronously, as before.
- One process, or DDP (only the writing rank defers). FSDP, DeepSpeed, tensor / pipeline / expert parallel,
  native FSDP2 and push_to_hub keep the synchronous save.
"""

import copy
import os
import threading
import time

import torch

__all__ = [
    "async_checkpoint_enabled",
    "install_async_checkpoint",
    "wait_for_async_checkpoint",
    "ASYNC_CHECKPOINT_STATS",
]

_ENV = "UNSLOTH_ASYNC_CHECKPOINT"
_RAM_ENV = "UNSLOTH_ASYNC_CHECKPOINT_RAM_FRACTION"
_TMP = ".unsloth-tmp"
_INSTALLED = "_unsloth_async_checkpoint"
_PENDING = "_unsloth_async_checkpoint_pending"
_DEFERRED_TORCH_FILES = ("optimizer.pt", "pytorch_model.bin", "adapter_model.bin")

ASYNC_CHECKPOINT_STATS = {
    "deferred_saves": 0,
    "deferred_files": 0,
    "sync_files": 0,
    "snapshot_s": 0.0,  # training stalled: the save call, including the host copies
    "write_s": 0.0,  # background: file writes, rename, rotation
    "last_stall_s": 0.0,
    "last_write_s": 0.0,
}


def async_checkpoint_enabled():
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _ram_budget():
    """Bytes the host copies of one checkpoint may take; None when available RAM is unknown (then sync)."""
    try:
        fraction = float(os.environ.get(_RAM_ENV, "0.5"))
    except ValueError:
        fraction = 0.5
    available = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    if available is None:
        try:
            import psutil
            available = psutil.virtual_memory().available
        except Exception:
            return None
    return int(max(0.0, min(fraction, 0.9)) * available)


def _sharded(trainer):
    """True when the save involves more than one rank's copy of the model (kept synchronous)."""
    args = getattr(trainer, "args", None)
    if (
        getattr(trainer, "is_fsdp_enabled", False)
        or getattr(trainer, "is_deepspeed_enabled", False)
        or trainer.__dict__.get("_unsloth_tensor_parallel")
        or getattr(args, "push_to_hub", False)
    ):
        return True
    # Tensor / pipeline / expert parallel trainers replace these per instance.
    for name in ("_save_optimizer_and_scheduler", "save_model", "_save"):
        if name in trainer.__dict__:
            return True
    model = getattr(trainer, "model", None)
    if not isinstance(model, torch.nn.Module):
        return True
    import sys

    package = __package__ or "unsloth.models"
    for module, check in (
        ("ep_native", "is_expert_parallel"),
        ("tp_native", "is_tensor_parallel"),
        ("pp_native", "is_pipeline_parallel"),
        ("fsdp2_native", "is_native_fsdp2"),
    ):
        loaded = sys.modules.get(f"{package}.{module}")
        if loaded is not None and getattr(loaded, check, lambda m: False)(model):
            return True
    return False


def _host_copy(tensor):
    out = torch.empty(tensor.shape, dtype = tensor.dtype, device = "cpu")
    out.copy_(tensor.detach())
    return out


def _tensors(obj, found, seen):
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        found[id(obj)] = obj
    elif isinstance(obj, dict):
        for value in obj.values():
            _tensors(value, found, seen)
    elif isinstance(obj, (list, tuple, set)):
        for value in obj:
            _tensors(value, found, seen)


def _snapshot(obj):
    """Deep copy with every tensor copied to host memory (aliases stay aliases); (copy, bytes)."""
    found = {}
    _tensors(obj, found, set())
    memo = {key: _host_copy(tensor) for key, tensor in found.items()}
    nbytes = sum(t.numel() * t.element_size() for t in memo.values())
    return copy.deepcopy(obj, memo), nbytes


def _nbytes(obj):
    found = {}
    _tensors(obj, found, set())
    return sum(t.numel() * t.element_size() for t in found.values())


def _inside(path, directory):
    try:
        path = os.path.abspath(os.fspath(path))
    except TypeError:
        return False  # a file object
    return path.startswith(os.path.abspath(directory) + os.sep)


def _atomic(write, path):
    temp = path + _TMP
    write(temp)
    os.replace(temp, path)


class _Deferral:
    """Within one _save_checkpoint call: large writes into output_dir become host copies + queued writes."""

    def __init__(self, trainer, output_dir):
        self.trainer = trainer
        self.output_dir = output_dir
        self.budget = _ram_budget()
        self.used = 0
        self.jobs = []
        self.rotate = None
        self.state_json = None

    def _fits(self, nbytes):
        if self.budget is None or self.used + nbytes > self.budget:
            return False
        self.used += nbytes
        return True

    def __enter__(self):
        import sys

        import safetensors.torch as st

        self._patched = []
        real_safe = st.save_file
        real_save = torch.save

        def save_file(
            tensors,
            filename,
            metadata = None,
            *args,
            **kwargs,
        ):
            if not _inside(filename, self.output_dir) or not self._fits(_nbytes(tensors)):
                ASYNC_CHECKPOINT_STATS["sync_files"] += 1
                return real_safe(tensors, filename, metadata, *args, **kwargs)
            snap = {key: _host_copy(value) for key, value in tensors.items()}
            path = os.fspath(filename)
            self.jobs.append(
                lambda: _atomic(lambda t: real_safe(snap, t, metadata, *args, **kwargs), path)
            )

        def save(obj, f, *args, **kwargs):
            if (
                not _inside(f, self.output_dir)
                or os.path.basename(os.fspath(f)) not in _DEFERRED_TORCH_FILES
                and not os.path.basename(os.fspath(f)).startswith("pytorch_model-")
                or not self._fits(_nbytes(obj))
            ):
                if _inside(f, self.output_dir):
                    ASYNC_CHECKPOINT_STATS["sync_files"] += 1
                return real_save(obj, f, *args, **kwargs)
            snap, _ = _snapshot(obj)
            path = os.fspath(f)
            self.jobs.append(lambda: _atomic(lambda t: real_save(snap, t, *args, **kwargs), path))

        self._patch(st, "save_file", save_file)
        self._patch(torch, "save", save)
        # Bound at import by `from safetensors.torch import save_file as safe_save_file`.
        for name in (
            "transformers.modeling_utils",
            "transformers.trainer",
            "peft.utils.save_and_load",
        ):
            module = sys.modules.get(name)
            for attr in ("safe_save_file", "safe_save"):
                if module is not None and getattr(module, attr, None) is real_safe:
                    self._patch(module, attr, save_file)
        trainer = self.trainer
        state = getattr(trainer, "state", None)

        def recorder(real):
            def rotate(*args, **kwargs):
                self.rotate = (real, args, kwargs)

            return rotate

        # transformers 4.x: Trainer._rotate_checkpoints; 5.x: trainer_utils.rotate_checkpoints.
        if hasattr(trainer, "_rotate_checkpoints"):
            self._patch(
                trainer, "_rotate_checkpoints", recorder(trainer._rotate_checkpoints), instance = True
            )
        trainer_module = sys.modules.get(type(trainer).__module__)
        for module in {sys.modules.get("transformers.trainer"), trainer_module}:
            real = getattr(module, "rotate_checkpoints", None) if module is not None else None
            if callable(real):
                self._patch(module, "rotate_checkpoints", recorder(real))
        if state is not None:
            real_json = type(state).save_to_json

            def save_to_json(json_path):
                if not _inside(json_path, self.output_dir):
                    return real_json(state, json_path)
                temp = os.fspath(json_path) + _TMP
                real_json(
                    state, temp
                )  # the state as of this step, renamed in once the files are written
                self.state_json = (temp, os.fspath(json_path))

            self._patch(state, "save_to_json", save_to_json, instance = True)
        return self

    def _patch(
        self,
        owner,
        name,
        value,
        instance = False,
    ):
        had = name in owner.__dict__ if instance else True
        self._patched.append(
            (
                owner,
                name,
                owner.__dict__.get(name) if instance else getattr(owner, name),
                had,
                instance,
            )
        )
        setattr(owner, name, value)

    def __exit__(self, *exc):
        for owner, name, value, had, instance in reversed(self._patched):
            if instance and not had:
                try:
                    delattr(owner, name)
                except AttributeError:
                    pass
            else:
                setattr(owner, name, value)
        return False


def _writer(trainer, deferral):
    def run():
        start = time.time()
        try:
            for job in deferral.jobs:
                job()
            if deferral.state_json is not None:
                os.replace(*deferral.state_json)
            if deferral.rotate is not None:
                real, args, kwargs = deferral.rotate
                real(*args, **kwargs)
        except BaseException as exc:
            trainer.__dict__[_PENDING][1] = exc
        finally:
            ASYNC_CHECKPOINT_STATS["write_s"] += time.time() - start
            ASYNC_CHECKPOINT_STATS["last_write_s"] = time.time() - start

    thread = threading.Thread(target = run, name = "unsloth-async-checkpoint", daemon = False)
    trainer.__dict__[_PENDING] = [thread, None]
    thread.start()


def wait_for_async_checkpoint(trainer):
    """Blocks until the trainer's background checkpoint write is done; raises its error, if any."""
    pending = trainer.__dict__.pop(_PENDING, None)
    if pending is None:
        return
    pending[0].join()
    if pending[1] is not None:
        raise RuntimeError(
            "Unsloth: the background checkpoint write failed (UNSLOTH_ASYNC_CHECKPOINT=1)."
        ) from pending[1]


def _final_step(trainer):
    state = getattr(trainer, "state", None)
    control = getattr(trainer, "control", None)
    max_steps = getattr(state, "max_steps", 0) or 0
    return bool(getattr(control, "should_training_stop", False)) or (
        max_steps > 0 and getattr(state, "global_step", 0) >= max_steps
    )


def _callback(trainer):
    from transformers import TrainerCallback
    class _AsyncCheckpointDrain(TrainerCallback):
        """Training ends after this step: the end-of-training code (best model load, save_total_limit=1 cleanup,
        callbacks) must see every checkpoint complete."""

        def on_step_end(self, args, state, control, **kwargs):
            if _final_step(trainer) or control.should_training_stop:
                wait_for_async_checkpoint(trainer)

        def on_train_end(self, args, state, control, **kwargs):
            wait_for_async_checkpoint(trainer)

    return _AsyncCheckpointDrain()


def install_async_checkpoint(trainer):
    """Called after Trainer.__init__. True when this trainer's checkpoints are written in the background."""
    if not async_checkpoint_enabled() or trainer.__dict__.get(_INSTALLED):
        return False
    original_save = trainer._save_checkpoint
    original_train = trainer.train
    original_best = getattr(trainer, "_load_best_model", None)

    def _save_checkpoint(model, trial, *args, **kwargs):
        wait_for_async_checkpoint(trainer)
        # The last checkpoint of a run is written as before: nothing is left to overlap it with.
        if _sharded(trainer) or _final_step(trainer):
            return original_save(model, trial, *args, **kwargs)
        from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

        run_dir = trainer._get_output_dir(trial = trial)
        output_dir = os.path.join(run_dir, f"{PREFIX_CHECKPOINT_DIR}-{trainer.state.global_step}")
        start = time.time()
        with _Deferral(trainer, output_dir) as deferral:
            result = original_save(model, trial, *args, **kwargs)
        ASYNC_CHECKPOINT_STATS["snapshot_s"] += time.time() - start
        ASYNC_CHECKPOINT_STATS["last_stall_s"] = time.time() - start
        if deferral.jobs or deferral.state_json is not None or deferral.rotate is not None:
            ASYNC_CHECKPOINT_STATS["deferred_saves"] += 1
            ASYNC_CHECKPOINT_STATS["deferred_files"] += len(deferral.jobs)
            _writer(trainer, deferral)
        return result

    def train(*args, **kwargs):
        try:
            result = original_train(*args, **kwargs)
        except BaseException:
            try:
                wait_for_async_checkpoint(trainer)
            except Exception:
                pass  # train()'s own error is the one to see
            raise
        wait_for_async_checkpoint(trainer)
        return result

    trainer._save_checkpoint = _save_checkpoint
    trainer.train = train
    if original_best is not None:

        def _load_best_model(*args, **kwargs):
            wait_for_async_checkpoint(trainer)
            return original_best(*args, **kwargs)

        trainer._load_best_model = _load_best_model
    trainer.add_callback(_callback(trainer))
    trainer.__dict__[_INSTALLED] = True
    return True
