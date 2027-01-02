# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
import os
import threading
import time

import torch

if __name__.startswith("unsloth."):
    from unsloth._cgroup_path import cgroup_path_in_mount
else:

    def cgroup_path_in_mount(root, relative):
        return relative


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
    "snapshot_s": 0.0,  # training stall: the whole save call, host copies included
    "write_s": 0.0,
    "last_stall_s": 0.0,
    "last_write_s": 0.0,
}


def async_checkpoint_enabled():
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _ram_budget():
    try:
        fraction = float(os.environ.get(_RAM_ENV, "0.5"))
    except ValueError:
        fraction = 0.5
    available = None
    try:
        with open("/proc/meminfo", encoding = "utf-8") as f:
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
    headroom = _cgroup_headroom()
    if headroom is not None:
        available = min(available, headroom)
    return int(max(0.0, min(fraction, 0.9)) * available)


def _read_int(path):
    try:
        with open(path, encoding = "utf-8") as f:
            text = f.read().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def _inactive_file(directory, key):
    try:
        with open(os.path.join(directory, "memory.stat"), encoding = "utf-8") as f:
            for line in f:
                name, _, value = line.partition(" ")
                if name == key and value.strip().isdigit():
                    return int(value)
    except OSError:
        pass
    return 0


def _cgroup_headroom(proc_cgroup = "/proc/self/cgroup", root = "/sys/fs/cgroup"):
    """Tightest cgroup memory headroom up the tree, or None; containers otherwise report the host's MemAvailable."""
    try:
        with open(proc_cgroup, encoding = "utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    candidates = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        if parts[0] == "0" and parts[1] == "":
            base, files = root, ("memory.max", "memory.current", "inactive_file")
        elif "memory" in parts[1].split(","):
            base = os.path.join(root, "memory")
            files = ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file")
        else:
            continue
        path = cgroup_path_in_mount(base, parts[2]).strip("/")
        while True:
            directory = os.path.join(base, path) if path else base
            limit = _read_int(os.path.join(directory, files[0]))
            usage = _read_int(os.path.join(directory, files[1]))
            # cgroup v1 reports "no limit" as a huge page-aligned number.
            if limit is not None and usage is not None and limit < 1 << 60:
                usage -= min(usage, _inactive_file(directory, files[2]))
                candidates.append(max(0, limit - usage))
            if not path:
                break
            path = os.path.dirname(path)
    return min(candidates) if candidates else None


def _sharded(trainer):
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
        if name in trainer.__dict__ and trainer.__dict__[name] is not trainer.__dict__.get(
            "_unsloth_layout_save"
        ):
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
    # MTP head is stitched into saved shards after save_pretrained returns.
    save = sys.modules.get(f"{package.rsplit('.', 1)[0]}.save")
    attached = getattr(save, "_attached_mtp_head", None)
    if attached is not None and attached(model) is not None:
        return True
    # lora_init.write_fast_pissa_markers hashes the adapter file right after save_pretrained.
    return any(getattr(module, "_unsloth_fast_pissa", None) for module in model.modules())


def _inner_tensors(tensor):
    """Inner tensors of a traceable subclass (torchao OptimState4bit / 8bit), else None."""
    if type(tensor) in (torch.Tensor, torch.nn.Parameter):
        return None
    flatten = getattr(tensor, "__tensor_flatten__", None)
    unflatten = getattr(type(tensor), "__tensor_unflatten__", None)
    if flatten is None or unflatten is None:
        return None
    try:
        names, context = flatten()
        return {name: getattr(tensor, name) for name in names}, context
    except Exception:
        return None


def _host_copy(tensor):
    inner = _inner_tensors(tensor)
    if inner is not None:
        # A dense copy would save quantized optimizer state 3-7x larger and resume it as plain fp32.
        inner, context = inner
        inner = {name: _host_copy(value) for name, value in inner.items()}
        return type(tensor).__tensor_unflatten__(inner, context, tensor.size(), tensor.stride())
    out = torch.empty(tensor.shape, dtype = tensor.dtype, device = "cpu")
    out.copy_(tensor.detach())
    return out


def _tensor_nbytes(tensor):
    inner = _inner_tensors(tensor)
    if inner is not None:
        return sum(_tensor_nbytes(value) for value in inner[0].values())
    return tensor.numel() * tensor.element_size()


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
    found = {}
    _tensors(obj, found, set())
    memo = {key: _host_copy(tensor) for key, tensor in found.items()}
    nbytes = sum(_tensor_nbytes(t) for t in memo.values())
    return copy.deepcopy(obj, memo), nbytes


def _nbytes(obj):
    found = {}
    _tensors(obj, found, set())
    return sum(_tensor_nbytes(t) for t in found.values())


def _inside(path, directory):
    try:
        path = os.path.abspath(os.fspath(path))
    except TypeError:
        return False
    return path.startswith(os.path.abspath(directory) + os.sep)


def _atomic(write, path):
    temp = path + _TMP
    write(temp)
    os.replace(temp, path)


class _Deferral:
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
        # These modules bound save_file at import; patch their names too.
        for name in (
            "transformers.modeling_utils",
            "transformers.trainer",
            "peft.peft_model",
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

        # transformers 4.x: Trainer method; 5.x: module-level rotate_checkpoints.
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
                real_json(state, temp)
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


def _step_of(path):
    tail = os.path.basename(os.path.normpath(os.fspath(path))).rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else -1


def _rotate_up_to(trainer, deferral):
    """Rotate only folders up to this step; under DDP another rank may already be writing a newer one."""
    real, args, kwargs = deferral.rotate
    limit = _step_of(deferral.output_dir)

    def only_older(sort):
        return lambda *a, **k: [c for c in sort(*a, **k) if _step_of(c) <= limit]

    # Safe: training joins this thread before the main thread sorts or rotates checkpoints.
    namespace = getattr(real, "__globals__", None)
    if namespace is not None and callable(namespace.get("sort_checkpoints")):
        sort = namespace["sort_checkpoints"]
        namespace["sort_checkpoints"] = only_older(sort)
        try:
            return real(*args, **kwargs)
        finally:
            namespace["sort_checkpoints"] = sort
    had = "_sorted_checkpoints" in trainer.__dict__
    saved = trainer.__dict__.get("_sorted_checkpoints")
    trainer._sorted_checkpoints = only_older(trainer._sorted_checkpoints)
    try:
        return real(*args, **kwargs)
    finally:
        if had:
            trainer._sorted_checkpoints = saved
        else:
            del trainer._sorted_checkpoints


def _quarantine(output_dir):
    """Rename an incomplete checkpoint folder so get_last_checkpoint and checkpoint-* globs skip it."""
    directory = os.path.normpath(os.fspath(output_dir))
    if not os.path.isdir(directory):
        return
    parent, name = os.path.split(directory)
    target = os.path.join(parent, f"unsloth-incomplete-{name}")
    suffix = 1
    while os.path.exists(target):
        target = os.path.join(parent, f"unsloth-incomplete-{name}-{suffix}")
        suffix += 1
    try:
        os.replace(directory, target)
    except OSError:
        pass  # the write error is the one to report


def _writer(trainer, deferral):
    # Keeps its own reference: wait_for_async_checkpoint pops _PENDING before join().
    pending = [None, None]

    def run():
        start = time.time()
        complete = False
        try:
            for job in deferral.jobs:
                job()
            if deferral.state_json is not None:
                os.replace(*deferral.state_json)
                complete = True
            if deferral.rotate is not None:
                _rotate_up_to(trainer, deferral)
        except BaseException as exc:
            pending[1] = exc
            # Only the rank that owns trainer_state.json renames; a failed rotation leaves a complete folder.
            if deferral.state_json is not None and not complete:
                _quarantine(deferral.output_dir)
        finally:
            ASYNC_CHECKPOINT_STATS["write_s"] += time.time() - start
            ASYNC_CHECKPOINT_STATS["last_write_s"] = time.time() - start

    pending[0] = threading.Thread(target = run, name = "unsloth-async-checkpoint", daemon = False)
    trainer.__dict__[_PENDING] = pending
    pending[0].start()


def wait_for_async_checkpoint(trainer):
    pending = trainer.__dict__.pop(_PENDING, None)
    if pending is None:
        return
    pending[0].join()
    if pending[1] is not None:
        raise RuntimeError(
            "Unsloth: the background checkpoint write failed (UNSLOTH_ASYNC_CHECKPOINT=1)."
        ) from pending[1]


_INERT_ON_SAVE = {
    "TrackioCallback",
    "SwanLabCallback",
    "UnslothMFUCallback",
    "_RecordTier",
    "EvalLossEarlyStopping",
    "_AsyncCheckpointDrain",
}


def _value(x):
    return str(getattr(x, "value", x)).lower()


def _reads_checkpoint(callback):
    from transformers import TrainerCallback

    cls = type(callback)
    if getattr(cls, "on_save", None) is TrainerCallback.on_save or cls.__name__ in _INERT_ON_SAVE:
        return False
    if "_unsloth_inert_on_save" in vars(cls):  # not inherited: a subclass may read the weights
        return False
    a = lambda name: getattr(callback, name, None)
    known = {
        "WandbCallback": lambda: _value(a("_log_model")) == "checkpoint",
        "MLflowCallback": lambda: bool(a("_log_artifacts")),
        "NeptuneCallback": lambda: bool(a("_should_upload_checkpoint")),
        "ClearMLCallback": lambda: bool(a("_log_model")),
        "FlyteCallback": lambda: bool(a("sync_checkpoints")),
        "DVCLiveCallback": lambda: _value(a("_log_model")) == "all",
        "MergeModelCallback": lambda: bool(a("merge_at_every_checkpoint")),
    }.get(cls.__name__)
    return True if known is None else known()


def _checkpoint_readers(trainer):
    handler = getattr(trainer, "callback_handler", None)
    return any(_reads_checkpoint(cb) for cb in getattr(handler, "callbacks", ()))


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
        def on_step_end(self, args, state, control, **kwargs):
            if _final_step(trainer) or control.should_training_stop:
                wait_for_async_checkpoint(trainer)

        def on_log(self, args, state, control, **kwargs):
            # The end-of-training log runs before save_total_limit=1 deletes non-best checkpoints.
            if _final_step(trainer):
                wait_for_async_checkpoint(trainer)

        def on_train_end(self, args, state, control, **kwargs):
            wait_for_async_checkpoint(trainer)

    return _AsyncCheckpointDrain()


def install_async_checkpoint(trainer):
    if not async_checkpoint_enabled() or trainer.__dict__.get(_INSTALLED):
        return False
    original_save = trainer._save_checkpoint
    original_train = trainer.train
    original_best = getattr(trainer, "_load_best_model", None)

    def _save_checkpoint(model, trial, *args, **kwargs):
        wait_for_async_checkpoint(trainer)
        if _sharded(trainer) or _final_step(trainer) or _checkpoint_readers(trainer):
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
