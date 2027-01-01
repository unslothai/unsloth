# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Builds the next batches on a background thread; accelerate, devices and collectives stay on the main thread."""

import contextlib
import contextvars
import functools
import os
import random
import sys
import threading
import time
import weakref
from collections import deque

import torch

# The thread competes with the main thread, which launches the step from Python: 17 to 28 ms per small batch, measured.
MIN_WAIT_SHARE = 0.01
MIN_WAIT_SECONDS = 0.025  # per batch
WAITING_STEPS = 3  # in a row: one slow read is no reason to start
MAX_RAM_SHARE = 0.1
IDLE_SECONDS = 30.0
_WATCHED_BATCHES = 64
_POLL_SECONDS = 0.5  # timed waits: on Windows an untimed one cannot be interrupted by Ctrl+C

STATS = {"ahead": 0, "inline": 0, "threads": 0, "verdict": None}
_THREAD = threading.local()


def finished_by_trainer(collator):
    return any(owner is collator for owner in getattr(_THREAD, "owners", ()))


def _mode():
    value = os.environ.get("UNSLOTH_BATCH_PREFETCH", "auto").strip().lower()
    return {"0": "off", "false": "off", "off": "off", "1": "on", "true": "on", "on": "on"}.get(
        value, "auto"
    )


def _steps_stay_on_the_card(trainer):
    """False when a step computes in RAM, where a shorter wait has no proven gain: AdamW there, or a weight that is not
    on the GPU. Asked at the first batch, when the optimizer is made."""
    from ..optimizers.cpu_offload_step import cpu_optimizer_step_enabled

    if cpu_optimizer_step_enabled() or _on_cpu(trainer):
        return False
    if getattr(trainer, "_unsloth_cpu_optimizer_step", None) is not None:
        return False
    return all(p.device.type == "cuda" for p in trainer.model.parameters())


def _short_openmp_wait(run):
    """CPU threads that prepared pictures would spin through the next steps on Windows."""
    if sys.platform != "win32":
        return contextlib.nullcontext()
    if run.short_wait is None:
        trainer = run.trainer and run.trainer()
        run.short_wait = trainer is not None and _steps_stay_on_the_card(trainer)
    if not run.short_wait:
        return contextlib.nullcontext()
    from .._windows_openmp_wait import short_openmp_wait

    return short_openmp_wait()


def _rng_marks(with_torch = True):
    marks = [hash(random.getstate())]
    if with_torch:
        marks.append(hash(torch.get_rng_state().numpy().tobytes()))
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        name, keys, *rest = numpy.random.get_state()
        marks.append(hash((name, keys.tobytes(), *rest)))
    return marks


def _host_bytes(batch):
    if isinstance(batch, torch.Tensor):
        return batch.numel() * batch.element_size()
    if hasattr(batch, "values"):
        return sum(_host_bytes(v) for v in batch.values())
    if isinstance(batch, (list, tuple)):
        return sum(_host_bytes(v) for v in batch)
    if isinstance(batch, (bytes, str)):
        return len(batch)
    if hasattr(batch, "getbands"):  # a PIL image
        return batch.width * batch.height * len(batch.getbands())
    return int(getattr(batch, "nbytes", 0))


_TOKENIZER_LOCK = threading.RLock()


def guard_tokenizers():
    """A fast tokenizer keeps its settings between calls: threads must not interleave them, so one call at a time."""
    from transformers import PreTrainedTokenizerFast as cls
    for name in ("_batch_encode_plus", "_encode_plus", "_decode"):
        original = getattr(cls, name, None)
        if original is None or getattr(original, "_unsloth_one_at_a_time", False):
            continue

        def encode(
            self,
            *args,
            _original = original,
            **kwargs,
        ):
            with _TOKENIZER_LOCK:
                return _original(self, *args, **kwargs)

        functools.update_wrapper(encode, original)
        encode._unsloth_one_at_a_time = True
        setattr(cls, name, encode)


class _Run:
    def __init__(
        self,
        mode,
        depth,
        on_cpu = False,
        trainer = None,
    ):
        self.trainer = trainer and weakref.ref(trainer)
        self.short_wait = None
        self.mode = mode
        self.most = self.depth = max(1, depth)
        self.on_cpu = on_cpu
        self.engaged = False
        self.refused = None
        self.last_step = False
        self.waited = 0.0
        self.waiting_steps = 0
        self.batches = self.batches_before = 0
        self.largest = 0
        self.step_began = None
        self.iterator = None

    def note_inline(self, seconds, batch, drew):
        self.batches += 1
        self.waited += seconds
        self.note(batch, drew)
        if self.mode == "on" and self.batches >= 2:
            self.engage()

    def note(self, batch, drew):
        self.largest = max(self.largest, _host_bytes(batch))
        if drew and self.refused is None:
            # The trainer draws from (and gradient checkpointing rewinds) the same generators during a step.
            self.refused = "the dataset or collator draws random numbers"
        if self.engaged:
            self.fit()

    def fit(self):
        try:
            import psutil
            room = psutil.virtual_memory().available * MAX_RAM_SHARE
            self.depth = min(self.most, int(room // max(self.largest, 1)))
        except Exception:
            self.depth = self.most

    def engage(self):
        if self.engaged or self.refused is not None:
            return
        self.fit()
        if self.depth < 1:
            self.refused = "too little free RAM"
            return
        guard_tokenizers()
        self.engaged = True

    def step_end(self, last_step = False):
        now = time.perf_counter()
        self.last_step = last_step
        if self.iterator is not None:
            self.iterator.wait_idle()
        if self.step_began is not None and not self.engaged and self.mode == "auto":
            step = now - self.step_began
            taken = self.batches - self.batches_before
            waits = self.waited >= max(MIN_WAIT_SECONDS * taken, MIN_WAIT_SHARE * step)
            self.waiting_steps = self.waiting_steps + 1 if waits and taken else 0
            if self.waiting_steps >= WAITING_STEPS:
                self.engage()
        STATS["verdict"] = self.refused or ("ahead" if self.engaged else "inline")
        self.waited = 0.0
        self.batches_before = self.batches
        self.step_began = now

    def close(self):
        self.last_step = True
        if self.iterator is not None:
            self.iterator.close()
            self.iterator = None


class _Raised:
    __slots__ = ("error",)

    def __init__(self, error):
        self.error = error


class BatchesAhead:
    def __init__(
        self,
        source,
        run,
        owners = (),
        pin = False,
    ):
        self._source = source
        self._run = run
        self._owners = owners
        self._pin = pin
        self._ready = deque()
        self._changed = threading.Condition()
        self._working = False
        self._thread = None
        self._began = False
        self._stop = False
        self._ended = False

    def __iter__(self):
        return self

    def __len__(self):
        return len(self._source)

    def __next__(self):
        with self._changed:
            self._start()
            while not self._ready and self._working:
                self._changed.wait(_POLL_SECONDS)
            item = self._ready.popleft() if self._ready else None
            self._start()
        if item is None:
            return self._inline()
        if isinstance(item, _Raised):
            raise item.error
        STATS["ahead"] += 1
        finished = item
        for owner in self._owners:
            finished = owner._unsloth_finish_batch(finished)
        return item if finished is item else self._pinned(finished)

    def _inline(self):
        if self._ended:
            raise StopIteration
        run = self._run
        # The first batch of an epoch seeds the shuffle: always here, on the main thread, at the same point.
        watch = self._began and run.batches < _WATCHED_BATCHES
        marks = _rng_marks() if watch else None
        began = time.perf_counter()
        try:
            with _short_openmp_wait(run):
                batch = next(self._source)
        except BaseException:
            self._ended = True
            raise
        spent = time.perf_counter() - began
        STATS["inline"] += 1
        run.note_inline(spent, batch, watch and marks != _rng_marks())
        self._began = True
        return batch

    def _full(self):
        run = self._run
        return self._ended or self._stop or run.refused is not None or len(self._ready) >= run.depth

    def _start(self):
        run = self._run
        if not run.engaged or run.last_step or not self._began or self._working or self._full():
            return
        self._working = True
        if self._thread is None:
            # A new thread would start on device 0 and open a context there: pin it to this rank's device.
            device = torch.cuda.current_device() if torch.cuda.is_initialized() else None
            # Studio keeps the account a run belongs to in a context variable.
            self._thread = threading.Thread(
                target = contextvars.copy_context().run,
                args = (self._produce, device),
                name = "unsloth-batch-prefetch",
                daemon = True,
            )
            STATS["threads"] += 1
            self._thread.start()
        else:
            self._changed.notify_all()

    def _produce(self, device):
        _THREAD.owners = self._owners
        if device is not None:
            torch.cuda.set_device(device)
        run = self._run
        while True:
            with self._changed:
                if self._full():
                    self._working = False
                    self._changed.notify_all()
                    if not (self._ended or self._stop):
                        self._changed.wait(IDLE_SECONDS)
                    if not self._working:
                        self._thread = None
                        return
                    continue
            try:
                # A CPU step draws from torch's generator itself, so there only the other two tell.
                marks = _rng_marks(not run.on_cpu)
                with _short_openmp_wait(run):
                    item = next(self._source)
                run.note(item, marks != _rng_marks(not run.on_cpu))
            except BaseException as error:
                item = _Raised(error)
            with self._changed:
                self._ended = isinstance(item, _Raised)
                self._ready.append(item)
                self._changed.notify_all()

    def wait_idle(self):
        with self._changed:
            while self._working:
                self._changed.wait(_POLL_SECONDS)

    def close(self, timeout = 10.0):
        with self._changed:
            self._stop = True
            self._ready.clear()
            thread = self._thread
            self._changed.notify_all()
        until = time.monotonic() + timeout
        while thread is not None and thread.is_alive() and time.monotonic() < until:
            thread.join(_POLL_SECONDS)

    def _pinned(self, batch):
        if not self._pin:
            return batch
        from torch.utils.data._utils.pin_memory import pin_memory
        return pin_memory(batch)


def _torch_loader(loader):
    inner = getattr(loader, "base_dataloader", None)
    return loader if inner is None else inner  # not `or`: a loader over a stream has no truth value


def _inner_loader(loader):
    from torch.utils.data import DataLoader

    inner = _torch_loader(loader)
    if (
        not isinstance(inner, DataLoader)
        or getattr(inner, "num_workers", 0)
        or hasattr(
            inner, "state_dict"
        )  # a stateful loader saves its position, which would be ahead
        or getattr(loader, "prefetched_batches", None) is not None
    ):
        return None
    return inner


def _collators_with_a_last_part(collator):
    owners = []
    for _ in range(8):
        if collator is None:
            break
        if callable(getattr(collator, "_unsloth_finish_batch", None)):
            owners.insert(0, collator)
        inner = getattr(collator, "__wrapped__", None)
        collator = getattr(collator, "data_collator", None) if inner is None else inner
    return owners


def attach(loader, run):
    inner = _inner_loader(loader)
    if inner is None:
        return False
    original = type(inner)._get_iterator
    owners = _collators_with_a_last_part(inner.collate_fn)

    def _get_iterator():
        source = original(inner)
        if run.iterator is not None:
            run.iterator.close()
        pin = bool(getattr(source, "_pin_memory", False))
        run.iterator = BatchesAhead(source, run, owners, pin)
        return run.iterator

    inner._get_iterator = _get_iterator
    inner._unsloth_prefetch_run = run
    return True


def detach(loader):
    inner = _torch_loader(loader)
    for name in ("_get_iterator", "_unsloth_prefetch_run"):
        getattr(inner, "__dict__", {}).pop(name, None)


def _callback(run):
    from transformers import TrainerCallback
    class BatchPrefetchCallback(TrainerCallback):
        loader = None

        def on_train_begin(
            self,
            args,
            state,
            control,
            train_dataloader = None,
            **kwargs,
        ):
            run.close()
            run.last_step = False
            if self.loader is not None:
                detach(self.loader)
            self.loader = train_dataloader if attach(train_dataloader, run) else None

        def on_step_end(self, args, state, control, **kwargs):
            run.step_end(0 < state.max_steps <= state.global_step + 1)

        def on_train_end(self, args, state, control, **kwargs):
            run.close()

    return BatchPrefetchCallback()


def _evaluation_callback(run):
    from transformers import TrainerCallback
    class EvaluationBatchPrefetchCallback(TrainerCallback):
        def on_prediction_step(self, args, state, control, **kwargs):
            # The thread is idle from here to the next batch: compute_metrics may use the tokenizer then.
            run.step_end()

    return EvaluationBatchPrefetchCallback()


def _wanted(trainer):
    mode = _mode()
    args = getattr(trainer, "args", None)
    if mode == "off" or args is None or getattr(args, "dataloader_num_workers", 0):
        return None
    if mode == "auto" and getattr(getattr(args, "device", None), "type", "cpu") == "cpu":
        return None
    return mode


def _on_cpu(trainer):
    return getattr(getattr(trainer.args, "device", None), "type", "cpu") == "cpu"


def _evaluation_with_prefetch(evaluation_loop):
    @functools.wraps(evaluation_loop)
    def evaluation_loop_with_prefetch(self, dataloader, *args, **kwargs):
        mode = _wanted(self)
        if (
            mode is None
            or getattr(self, "callback_handler", None) is None
            or hasattr(_torch_loader(dataloader), "_unsloth_prefetch_run")
        ):
            return evaluation_loop(self, dataloader, *args, **kwargs)
        run = _Run(mode, 1, on_cpu = _on_cpu(self), trainer = self)
        if not attach(dataloader, run):
            return evaluation_loop(self, dataloader, *args, **kwargs)
        callback = _evaluation_callback(run)
        callbacks = self.callback_handler.callbacks
        callbacks.insert(0, callback)
        try:
            return evaluation_loop(self, dataloader, *args, **kwargs)
        finally:
            run.close()
            detach(dataloader)
            if callback in callbacks:
                callbacks.remove(callback)

    evaluation_loop_with_prefetch._unsloth_batch_prefetch = True
    return evaluation_loop_with_prefetch


def install(Trainer = None):
    import transformers.trainer as module

    Trainer = Trainer or module.Trainer
    if getattr(Trainer, "_unsloth_batch_prefetch", False):
        return
    train = Trainer.train

    @functools.wraps(train)
    def train_with_prefetch(self, *args, **kwargs):
        mode = _wanted(self)
        if mode is None or getattr(self, "callback_handler", None) is None:
            return train(self, *args, **kwargs)
        run = _Run(
            mode,
            int(getattr(self.args, "gradient_accumulation_steps", 1) or 1),
            on_cpu = _on_cpu(self),
            trainer = self,
        )
        callback = _callback(run)
        callbacks = self.callback_handler.callbacks
        callbacks.insert(0, callback)  # first: the others then find the thread idle
        try:
            return train(self, *args, **kwargs)
        finally:
            run.close()
            if callback.loader is not None:
                detach(callback.loader)
            if callback in callbacks:
                callbacks.remove(callback)

    Trainer.train = train_with_prefetch
    Trainer.evaluation_loop = _evaluation_with_prefetch(Trainer.evaluation_loop)
    Trainer._unsloth_batch_prefetch = True

    skip = getattr(module, "skip_first_batches", None)
    if skip is None:
        return

    @functools.wraps(skip)
    def skip_first_batches(dataloader, num_batches = 0):
        resumed = skip(dataloader, num_batches)
        run = getattr(dataloader, "_unsloth_prefetch_run", None)
        if run is not None and resumed is not dataloader:
            attach(resumed, run)
        return resumed

    module.skip_first_batches = skip_first_batches
