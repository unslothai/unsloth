# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Prepares the next step's batches on a background thread while the GPU trains the current step.

It replaces the iterator of the train dataloader's inner torch DataLoader, so everything around it (accelerate's
end-of-epoch flags, device placement, collectives across ranks) stays on the main thread, in the same order.
The thread takes over only once a step was measured to wait for its batch; until then, and for text that is
tokenized already, nothing changes. UNSLOTH_BATCH_PREFETCH=0 turns it off, 1 starts it at the second batch."""

import functools
import os
import random
import sys
import threading
import time
from collections import deque

import torch

MIN_WAIT_SHARE = 0.01  # of an optimizer step
MIN_WAIT_SECONDS = 0.005
MAX_RAM_SHARE = 0.1  # of the free host RAM, for all batches prepared ahead
IDLE_SECONDS = 30.0  # an idle thread ends; the next batch taken starts a new one
_WATCHED_BATCHES = 64  # checked for draws from the global random generators
_POLL_SECONDS = 0.5  # timed waits: on Windows an untimed one cannot be interrupted by Ctrl+C

STATS = {"ahead": 0, "inline": 0, "threads": 0, "verdict": None}
_THREAD = threading.local()


def finished_by_trainer(collator):
    """True on the thread for a collator that must leave its last part to its `_unsloth_finish_batch`, which then runs
    on the main thread as the trainer takes the batch: at the same moment as without the thread."""
    return any(owner is collator for owner in getattr(_THREAD, "owners", ()))


def _mode():
    value = os.environ.get("UNSLOTH_BATCH_PREFETCH", "auto").strip().lower()
    return {"0": "off", "false": "off", "off": "off", "1": "on", "true": "on", "on": "on"}.get(
        value, "auto"
    )


def _rng_marks():
    """Cheap fingerprint of the global CPU generators a dataset or collator may draw from."""
    marks = [hash(random.getstate()), hash(torch.get_rng_state().numpy().tobytes())]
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
    return 0


_TOKENIZER_LOCK = threading.RLock()


def guard_tokenizers():
    """A fast tokenizer keeps its padding and truncation settings between calls: when a loss tokenizes with other
    settings while the thread does, one of them gets the other's rows. One call at a time, settings included."""
    from transformers import PreTrainedTokenizerFast as cls

    # Transformers 4 has both encoders, 5 the second. Decoding fails while another thread changes the settings.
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
    """One training run: decides whether to prefetch, how many batches, and owns the live iterator."""

    def __init__(self, mode, depth):
        self.mode = mode
        self.depth = max(1, depth)
        self.engaged = False
        self.refused = None
        self.last_step = False
        self.waited = 0.0
        self.batches = 0
        self.largest = 0
        self.step_began = None
        self.iterator = None

    def note_inline(self, seconds, batch, drew):
        self.batches += 1
        self.waited += seconds
        self.largest = max(self.largest, _host_bytes(batch))
        if drew and self.refused is None:
            # The trainer draws from (and gradient checkpointing rewinds) the same generators during a step.
            self.refused = "the dataset or collator draws random numbers"
        if self.mode == "on" and self.batches >= 2:
            self.engage()

    def engage(self):
        if self.engaged or self.refused is not None:
            return
        try:
            import psutil
            room = psutil.virtual_memory().available * MAX_RAM_SHARE
            fits = int(room // max(self.largest, 1))
        except Exception:
            fits = self.depth
        if fits < 1:
            self.refused = "too little free RAM"
            return
        self.depth = min(self.depth, fits)
        guard_tokenizers()
        self.engaged = True

    def step_end(self, state):
        """End of an optimizer step: the thread is idle afterwards, so callbacks, logging, evaluation and
        saving may use the processor. The next thing the trainer does is take these batches, so it costs no time."""
        now = time.perf_counter()
        # The last step takes what is ready; nothing is prepared for a step that never comes.
        self.last_step = 0 < state.max_steps <= state.global_step + 1
        if self.iterator is not None:
            self.iterator.wait_idle()
        if self.step_began is not None and not self.engaged and self.mode == "auto":
            step = now - self.step_began
            if self.waited >= max(MIN_WAIT_SECONDS, MIN_WAIT_SHARE * step):
                self.engage()
        STATS["verdict"] = self.refused or ("ahead" if self.engaged else "inline")
        self.waited = 0.0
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
    """Iterator over a DataLoader iterator: inline until its run engages, then up to run.depth batches ahead."""

    def __init__(
        self,
        source,
        run,
        owners = (),
        pin = False,
    ):
        self._source = source
        self._run = run
        self._owners = owners  # collators with a last part, innermost first
        self._pin = pin
        self._ready = deque()
        self._changed = threading.Condition()
        self._working = False  # the thread is collating, or will without another signal
        self._thread = None
        self._began = False  # the first batch is out
        self._stop = False
        self._ended = False  # the source raised (StopIteration included): it is never asked again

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
            return self._inline()  # the thread is idle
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
            batch = next(self._source)
        except BaseException:
            self._ended = True
            raise
        spent = time.perf_counter() - began
        STATS["inline"] += 1
        run.note_inline(spent, batch, watch and marks != _rng_marks())
        self._began = True
        return batch

    def _start(self):
        """Holding the lock: let the thread fill the free places."""
        run = self._run
        if not run.engaged or run.last_step or self._ended or self._stop or not self._began:
            return
        if self._working or len(self._ready) >= run.depth:
            return
        self._working = True
        if self._thread is None:
            # A new thread starts on device 0: on another rank, pinning would open a context there.
            device = torch.cuda.current_device() if torch.cuda.is_initialized() else None
            self._thread = threading.Thread(
                target = self._produce, args = (device,), name = "unsloth-batch-prefetch", daemon = True
            )
            STATS["threads"] += 1
            self._thread.start()
        else:
            self._changed.notify_all()

    def _produce(self, device):
        _THREAD.owners = self._owners
        if device is not None:
            torch.cuda.set_device(device)
        while True:
            with self._changed:
                if self._ended or self._stop or len(self._ready) >= self._run.depth:
                    self._working = False
                    self._changed.notify_all()
                    if not (self._ended or self._stop):
                        self._changed.wait(IDLE_SECONDS)
                    if not self._working:
                        self._thread = None
                        return
                    continue
            try:
                item = next(self._source)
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
        """The thread ends after the batch it is on; a source that hangs is not waited for."""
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
    """The torch DataLoader that builds the batches in this process, or None."""
    from torch.utils.data import DataLoader

    inner = _torch_loader(loader)
    if (
        not isinstance(inner, DataLoader)
        or getattr(inner, "num_workers", 0)
        or hasattr(
            inner, "state_dict"
        )  # a stateful loader saves its position, which would be ahead
        or getattr(loader, "prefetched_batches", None)
        is not None  # FastSentenceTransformer's own thread
    ):
        return None
    return inner


def _collators_with_a_last_part(collator):
    """Innermost first. Wrappers hold the next one as `__wrapped__` (functools.wraps) or `data_collator` (transformers)."""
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
            run.step_end(state)

        def on_train_end(self, args, state, control, **kwargs):
            run.close()

    return BatchPrefetchCallback()


def _wanted(trainer):
    mode = _mode()
    args = getattr(trainer, "args", None)
    if mode == "off" or args is None or getattr(args, "dataloader_num_workers", 0):
        return None
    if mode == "auto" and getattr(getattr(args, "device", None), "type", "cpu") == "cpu":
        return None  # nothing to hide the work behind: both would compete for the same cores
    return mode


def install(Trainer = None):
    """Wraps Trainer.train and the resume helper once."""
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
        run = _Run(mode, int(getattr(self.args, "gradient_accumulation_steps", 1) or 1))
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
    Trainer._unsloth_batch_prefetch = True

    skip = getattr(module, "skip_first_batches", None)
    if skip is None:
        return

    @functools.wraps(skip)
    def skip_first_batches(dataloader, num_batches = 0):
        """Resuming inside an epoch builds a new loader: it keeps the prefetch of the one it replaces."""
        resumed = skip(dataloader, num_batches)
        run = getattr(dataloader, "_unsloth_prefetch_run", None)
        if run is not None and resumed is not dataloader:
            attach(resumed, run)
        return resumed

    module.skip_first_batches = skip_first_batches
