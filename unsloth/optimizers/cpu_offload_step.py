# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_CPU_OPTIMIZER_STEP=1: single-GPU bfloat16 full finetuning steps AdamW on the CPU while backward runs.

Each contiguous bfloat16 weight with at least 4096 elements keeps a host master copy and its AdamW moments in
pinned memory, all bfloat16 (8 bytes of host RAM per weight with the gradient buffer). As soon as its gradient is
final (a post-accumulate-grad hook on the micro-batch that steps), the gradient is copied to the host on a side
stream and freed on the GPU, a CPU worker thread steps it with unsloth_zoo's stochastically rounded CPU AdamW, and
the updated weight is copied back on a second side stream, ordered after every use of the weight in this backward
by a CUDA event. optimizer.step() (wrapped outermost) hands over the remaining gradients, waits for the worker and
makes the compute stream wait on the copies back (no device synchronize). Smaller weights (and float32 ones) stay on
the GPU and are stepped by the optimizer itself.

The step is zoo's native single pass (unsloth_zoo #3001: no RNG call, the GIL released, so backward's Python keeps
running), else zoo's eager table step where it cannot be built. Its noise is a hash of (seed, step, weight index,
chunk), so updates below half a bfloat16 spacing are kept in expectation, as the GPU stochastic rounding step keeps
them, and a resume draws alike. UNSLOTH_CPU_OPTIMIZER_STEP_MASTER=bf16_sr is the one master mode (the default);
UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 turns the CPU step off with the rest of stochastic rounding.

max_grad_norm clips by the global norm, estimated while gradients arrive as optimizers/auto_fit.py does: this
step's sum of squares so far times the previous step's total over the previous step's sum for the same
tensors, never below the norm seen so far. The coefficient reaches the CPU step as the kernel's grad_scale. The
first step (and the first after a checkpoint load) keeps every gradient until optimizer.step() and clips with the
exact norm; so does every weight whose gradient did not pass through a hook.

UNSLOTH_CPU_OPTIMIZER_STEP_THREADS sets the worker's threads (default: measured on the first optimizer steps,
physical cores minus one against every logical CPU minus one).
"""

import math
import os
import queue
import threading
import time
import types
import weakref

import torch

__all__ = [
    "cpu_optimizer_step_enabled",
    "cpu_step_threads",
    "CpuStepEngine",
    "CpuStepHandle",
    "CpuOptimizerStep",
    "install_cpu_optimizer_step",
]

_ENV = "UNSLOTH_CPU_OPTIMIZER_STEP"
_ON = ("1", "true", "yes", "on")
_OFF = ("0", "false", "no", "off")
MIN_NUMEL = 4096
_MOMENTS = ("exp_avg", "exp_avg_sq")
_MARK = "_unsloth_updates_in_backward"  # read by the GA planners (utils/token_budget.py, models/_layer_major_ga.py)


def cpu_optimizer_step_enabled():
    return os.environ.get(_ENV, "0").strip().lower() in _ON


def _master_mode():
    """bf16_sr, the one master mode (UNSLOTH_CPU_OPTIMIZER_STEP_MASTER, the default), or None for any other value."""
    value = os.environ.get(_ENV + "_MASTER", "").strip().lower()
    return "bf16_sr" if value in ("", "bf16_sr", "sr") else None


def _zoo_sr():
    """unsloth_zoo's CPU stochastic rounding AdamW (zoo #2993 eager, #3001 native), or None on an older zoo."""
    try:
        from unsloth_zoo.cpu import stochastic_rounding as sr
    except Exception:
        return None
    if not all(
        hasattr(sr, name) for name in ("_step_bf16_weight", "_CHUNK", "_period", "_slice_size")
    ):
        return None
    return sr


def _native():
    """zoo's native step, or None (Windows, no compiler, UNSLOTH_CPU_SR_NATIVE=0): read per call, as zoo does."""
    try:
        from unsloth_zoo.cpu.stochastic_rounding_native import native_sr_available, native_sr_step
    except Exception:
        return None
    return native_sr_step if native_sr_available() else None


class _ZooWeight:
    """A host master as zoo's eager per-weight step reads it (.detach(), .grad)."""

    __slots__ = ("_weight", "grad")

    def __init__(self, weight, grad):
        self._weight, self.grad = weight, grad

    def detach(self):
        return self._weight


class _ZooOptimizer:
    """What zoo's eager per-weight step reads off its optimizer: state by weight, grad_scale, scratch buffers."""

    def __init__(self):
        self.state = {}
        self.grad_scale = None


def _thread_override():
    """UNSLOTH_CPU_OPTIMIZER_STEP_THREADS as a positive count, else None (unset, 0 or not a plain number)."""
    value = os.environ.get(_ENV + "_THREADS", "").strip()
    if not (value.isascii() and value.isdigit()):
        return None
    return int(value) or None


def cpu_step_threads():
    """Physical cores this process may run on, minus one for the training loop's own thread."""
    override = _thread_override()
    if override is not None:
        return override
    try:
        logical = len(os.sched_getaffinity(0))
    except Exception:
        logical = os.cpu_count() or 1
    per_core = 1
    try:
        import psutil
        cores, threads = psutil.cpu_count(logical = False), psutil.cpu_count()
        if cores and threads and threads >= cores:
            per_core = max(1, round(threads / cores))
    except Exception:
        pass
    return max(1, logical // per_core - 1)


def _float(x):
    return float(x.item()) if torch.is_tensor(x) else float(x)


def _host_number(x):
    """x as a Python float when reading it costs no device sync (a number or a one-element CPU tensor), else None."""
    if torch.is_tensor(x):
        if x.device.type != "cpu" or x.numel() != 1:
            return None
        return float(x.item())
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def adam_kind(optimizer, group):
    """'adamw' (decoupled decay, or no decay: zoo's step), 'adam' (L2 decay) or None. Exactly torch's Adam / AdamW:
    a subclass may change the update."""
    if type(optimizer) not in (torch.optim.Adam, torch.optim.AdamW):
        return None
    if (
        group.get("amsgrad")
        or group.get("maximize")
        or group.get("differentiable")
        or group.get("capturable")
    ):
        return None
    betas = group.get("betas", (0.9, 0.999))
    try:
        if len(betas) != 2:
            return None
    except TypeError:
        return None
    values = [group.get("lr"), group.get("eps", 1e-8), group.get("weight_decay", 0) or 0, *betas]
    if any(_host_number(v) is None for v in values):
        return None  # a CUDA tensor hyperparameter would synchronize on every weight
    decoupled = group.get("decoupled_weight_decay", None)
    if decoupled is None:  # torch < 2.7: the class decides
        decoupled = isinstance(optimizer, torch.optim.AdamW)
    if decoupled or _float(group.get("weight_decay", 0) or 0) == 0:
        return "adamw"
    return "adam"


def hyperparameters(optimizer, group):
    kind = adam_kind(optimizer, group)
    beta1, beta2 = group.get("betas", (0.9, 0.999))
    return dict(
        kind = kind,
        lr = _float(group["lr"]),
        beta1 = _float(beta1),
        beta2 = _float(beta2),
        eps = _float(group.get("eps", 1e-8)),
        weight_decay = _float(group.get("weight_decay", 0) or 0),
    )


def _pinned(shape, dtype):
    try:
        return torch.empty(shape, dtype = dtype, device = "cpu", pin_memory = True)
    except RuntimeError:
        return torch.empty(shape, dtype = dtype, device = "cpu")


def _host_zeros(shape, dtype):
    return _pinned(shape, dtype).zero_()


class _Slot:
    __slots__ = (
        "param",
        "master",
        "grad",
        "exp_avg",
        "exp_avg_sq",
        "step",
        "coef",
        "h2d_done",
        "busy",
        "index",
        "version",
    )


class CpuStepHandle:
    """The weights one step_async() call handed to the CPU worker."""

    def __init__(self, engine, slots):
        self.engine, self.slots = engine, slots

    def wait(self):
        """Block until the worker has stepped and enqueued the copy back of every weight of this handle."""
        self.engine._wait(self.slots)

    def wait_into_gpu(self, stream = None):
        """wait(), then make `stream` (default: the current stream) wait for the copies back, without blocking
        the host on the GPU."""
        self.wait()
        events = [s.h2d_done for s in self.slots if s.h2d_done is not None]
        if not events:
            return
        stream = stream if stream is not None else torch.cuda.current_stream(self.engine.device)
        for event in events:
            stream.wait_event(event)


class CpuStepEngine:
    """Host-side stochastically rounded AdamW for bfloat16 CUDA weights: pinned bfloat16 master / moments per weight,
    one worker thread, two copy streams.

    Contract of step_async(params, grads, hparams, coef = None):
    - every gradient is final and every use of its weight on the current stream is already enqueued;
    - the caller may drop its references to the gradients right after (their memory is kept for the copy);
    - a weight may not be handed in again before the previous handle holding it was waited on;
    - coef (a 0-d float32 CUDA tensor or None) scales the gradients of this call (clipping).
    The weights' GPU storage is written on the engine's h2d stream; wait_into_gpu() orders that before the next
    use. hparams are hyperparameters() of the weight's group, read at the call (LR schedules apply). A weight
    written on the GPU since its last copy back (a model checkpoint load) is copied into its master first."""

    def __init__(
        self,
        device = None,
        threads = None,
        seed = 3407,
    ):
        self._zoo = _zoo_sr()
        if self._zoo is None:
            raise RuntimeError(
                "Unsloth: the CPU optimizer step needs unsloth_zoo's CPU stochastic rounding step."
            )
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        # Explicit (argument or UNSLOTH_CPU_OPTIMIZER_STEP_THREADS): used as is. Else measured on the first steps.
        override = int(threads) if threads else _thread_override()
        self.threads = override or cpu_step_threads()
        self._tune = override is None
        self.thread_rates = {}
        self._trials = self._trial_counts() if self._tune else []
        self._trial, self._window, self._seen, self._elements, self._busy = -1, None, 0, 0, 0.0
        self.master_mode = "bf16_sr"
        self.seed = 3407 if seed is None else int(seed)
        self._zoo_shim = _ZooOptimizer()
        self.sr_native_updates = 0
        self.sr_eager_updates = 0
        self.master_resyncs = 0
        self.slots = {}
        self.d2h = torch.cuda.Stream(self.device)
        self.h2d = torch.cuda.Stream(self.device)
        self._queue = queue.Queue()
        self._cond = threading.Condition()
        self._error = None
        self.updates = 0
        self.cpu_seconds = 0.0
        # The worker holds only a weak reference between jobs: an engine nobody uses is collected and its
        # finalizer stops the worker, releasing the pinned buffers.
        self._thread = threading.Thread(
            target = CpuStepEngine._worker,
            args = (weakref.ref(self), self._queue),
            name = "unsloth-cpu-adamw",
            daemon = True,
        )
        self._thread.start()
        self._finalizer = weakref.finalize(self, self._queue.put, None)

    # ---- per-weight host buffers
    def slot(
        self,
        p,
        state = None,
    ):
        s = self.slots.get(id(p))
        if s is not None and s.param() is p:
            return s
        if p.dtype != torch.bfloat16 or not p.is_contiguous():
            raise ValueError(
                f"Unsloth: the CPU optimizer step takes contiguous bfloat16 weights, not {p.dtype}."
            )
        s = _Slot()
        s.param = weakref.ref(p)
        s.master = _pinned(p.shape, p.dtype)
        s.master.copy_(p.detach())
        s.grad = _pinned(p.shape, p.dtype)
        s.exp_avg = _host_zeros(p.shape, p.dtype)
        s.exp_avg_sq = _host_zeros(p.shape, p.dtype)
        s.step = torch.zeros((), dtype = torch.float32, device = "cpu")
        s.coef = _pinned((1,), torch.float32)
        s.h2d_done = None
        s.busy = False
        s.version = p._version
        # zoo's noise key: slots are made in the optimizer's parameter order, so a resume draws alike.
        s.index = len(self.slots)
        if state:
            self.load_state(s, state)
        self.slots[id(p)] = s
        return s

    def _fence(self, s):
        """Wait for the previous copy back, which still reads the master."""
        if s.h2d_done is not None:
            s.h2d_done.synchronize()

    def reset_state(self, s):
        self._wait([s])
        s.exp_avg.zero_()
        s.exp_avg_sq.zero_()
        s.step.zero_()

    def load_state(self, s, state):
        """Adopt a stock torch Adam / AdamW state entry (any device, any float dtype)."""
        self._wait([s])
        for key in _MOMENTS:
            value = state.get(key)
            if torch.is_tensor(value):
                getattr(s, key).copy_(value.detach().reshape(s.master.shape))
        step = state.get("step")
        if step is not None:
            s.step.fill_(_float(step))

    def state_of(self, s):
        """The stock torch AdamW entry for this weight (host tensors)."""
        return {
            "step": s.step.clone(),
            "exp_avg": s.exp_avg.clone(),
            "exp_avg_sq": s.exp_avg_sq.clone(),
        }

    def resync_master(self, p):
        s = self.slots.get(id(p))
        if s is not None:
            self._wait([s])
            self._fence(s)
            s.master.copy_(p.detach())
            s.version = p._version

    # ---- stepping
    def step_async(
        self,
        params,
        grads,
        hparams,
        coef = None,
    ):
        params, grads = list(params), list(grads)
        if len(params) != len(grads):
            raise ValueError("Unsloth: step_async needs one gradient per weight.")
        # A weight seen for the first time copies its master here, on the current stream (blocking).
        slots = [self.slot(p) for p in params]
        if any(s.busy for s in slots):
            raise RuntimeError(
                "Unsloth: a weight was handed to the CPU optimizer step twice in one step."
            )
        # Dense bfloat16 gradients, made on the compute stream before the copy stream starts reading.
        grads = [g.detach() for g in grads]
        grads = [g if g.dtype == torch.bfloat16 else g.to(torch.bfloat16) for g in grads]
        grads = [g if g.is_contiguous() else g.contiguous() for g in grads]
        stale = [(s, p) for s, p in zip(slots, params) if p._version != s.version]
        for s, _ in stale:
            self._fence(s)
        compute = torch.cuda.current_stream(self.device)
        ready = torch.cuda.Event()
        ready.record(compute)
        self.d2h.wait_event(ready)
        with torch.cuda.stream(self.d2h):
            for (
                s,
                p,
            ) in stale:  # written on the GPU since the last copy back (a model checkpoint load)
                s.master.copy_(p.detach(), non_blocking = True)
                p.record_stream(self.d2h)
                s.version = p._version
                self.master_resyncs += 1
            for s, g in zip(slots, grads):
                s.grad.copy_(g, non_blocking = True)
                g.record_stream(self.d2h)
                if coef is not None:
                    s.coef.copy_(coef.detach().reshape(1), non_blocking = True)
        if coef is not None:
            # Made on the compute stream and dropped by the caller: keep its memory until this copy ran.
            coef.record_stream(self.d2h)
        copied = torch.cuda.Event()
        copied.record(self.d2h)
        with self._cond:
            for s in slots:
                s.busy = True
        if isinstance(hparams, dict):
            hparams = [hparams] * len(slots)
        self._queue.put((slots, list(hparams), copied, ready, coef is not None))
        return CpuStepHandle(self, slots)

    def _trial_counts(self):
        """Thread counts tried on the real steps: physical cores - 1 and every logical CPU - 1, larger first."""
        try:
            logical = len(os.sched_getaffinity(0))
        except Exception:
            logical = os.cpu_count() or 1
        return sorted({self.threads, max(1, logical - 1)}, reverse = True)

    @staticmethod
    def _worker(ref, jobs):
        engine = ref()
        if engine is None:
            return
        torch.set_num_threads(engine._trials[0] if engine._trials else engine.threads)
        del engine
        while True:
            item = jobs.get()
            if item is None:
                return
            engine = ref()
            if engine is None:
                return
            try:
                engine._process(item)
            finally:
                del engine

    def _process(self, item):
        # Unless set, the thread count is measured on the training's own updates, one optimizer step's worth of
        # weights per count after a warm-up step (zoo's op loading, first-touch pages). A microbenchmark timed during
        # the first backward competes with the training thread and read the larger count as slow: on Colab L4
        # (6 cores / 12 threads, Qwen3-1.7B) it picked 5 threads in some runs, 0.74 s per optimizer phase against
        # 0.48 s at 11. The larger count is kept unless the smaller is clearly faster.
        slots, hparams, copied, ready, has_coef = item
        try:
            copied.synchronize()
            start = time.perf_counter()
            native = _native()
            with torch.no_grad():
                for s, hp in zip(slots, hparams):
                    self._step_one(s, hp, has_coef, native)
            elapsed = time.perf_counter() - start
            self.cpu_seconds += elapsed
            self.h2d.wait_event(ready)
            with torch.cuda.device(self.device), torch.cuda.stream(self.h2d), torch.no_grad():
                for s in slots:
                    p = s.param()
                    if p is not None:
                        p.copy_(s.master, non_blocking = True)
                        s.version = p._version
                    done = torch.cuda.Event()
                    done.record(self.h2d)
                    s.h2d_done = done
            self._tune_threads(slots, elapsed)
        except BaseException as exc:  # surfaced by the next wait
            self._error = exc
        finally:
            with self._cond:
                for s in slots:
                    s.busy = False
                self._cond.notify_all()

    def _tune_threads(self, slots, elapsed):
        trials = self._trials
        if not trials:
            return
        self._window = self._window or max(1, len(self.slots))
        self._seen += len(slots)
        if self._trial >= 0:
            self._elements += sum(s.master.numel() for s in slots)
            self._busy += elapsed
        if self._seen < self._window:
            return
        if self._trial >= 0:
            self.thread_rates[trials[self._trial]] = self._elements / max(self._busy, 1e-9) / 1e9
        self._trial, self._seen, self._elements, self._busy = self._trial + 1, 0, 0, 0.0
        if self._trial < len(trials):
            torch.set_num_threads(trials[self._trial])
            return
        best = trials[0]
        for count in trials[1:]:
            if self.thread_rates[count] > self.thread_rates[best] * 1.1:
                best = count
        self.threads = best
        torch.set_num_threads(best)
        self._trials = []

    def _step_one(self, s, hp, has_coef, native):
        self._fence(s)
        scale = None
        if has_coef:
            c = float(s.coef[0])
            if c < 1.0 / torch.finfo(torch.float32).max:
                s.grad.mul_(
                    c
                )  # 1 / c overflows (a zero coefficient from an overflowing norm): scale directly
            elif c != 1.0:
                scale = torch.tensor(1.0 / c, dtype = torch.float32, device = "cpu")
        group = dict(
            lr = hp["lr"],
            betas = (hp["beta1"], hp["beta2"]),
            eps = hp["eps"],
            weight_decay = hp["weight_decay"],
            amsgrad = False,
            maximize = False,
        )
        if native is not None:
            self.sr_native_updates += 1
        else:
            self.sr_eager_updates += 1
        self._sr_step(
            s.master, s.grad, s.exp_avg, s.exp_avg_sq, s.step, s.index, group, scale, native
        )
        self.updates += 1

    def _sr_step(self, master, grad, exp_avg, exp_avg_sq, step, index, group, scale, native):
        """One stochastically rounded AdamW update of a bfloat16 master, bit for bit zoo's CPU trainer."""
        sr = self._zoo
        if native is not None:
            step.add_(1)
            native(
                [master],
                [grad],
                [exp_avg],
                [exp_avg_sq],
                [],
                [step],
                [index],
                group,
                scale,
                self.seed,
                sr._CHUNK,
                sr._period(),
                sr._slice_size(),
            )
            return
        local = _ZooWeight(master, grad)
        shim = self._zoo_shim
        shim.grad_scale = scale
        shim.state = {local: {"step": step, "exp_avg": exp_avg, "exp_avg_sq": exp_avg_sq}}
        try:
            sr._step_bf16_weight(shim, local, index, group, self.seed)  # increments the step itself
        finally:
            shim.state = {}

    def _wait(self, slots = None):
        with self._cond:
            while any(s.busy for s in (slots if slots is not None else self.slots.values())):
                self._cond.wait()
        if self._error is not None:
            exc, self._error = self._error, None
            raise exc

    def wait_all(self, stream = None):
        self._wait()
        if stream is not None:
            stream.wait_stream(self.h2d)

    def close(self, timeout = 60):
        """Stop the worker after the queued jobs and wait for it and for the last copies back."""
        self._queue.put(None)
        if self._thread is not threading.current_thread():
            self._thread.join(timeout)
        self.h2d.synchronize()
        self._finalizer.detach()


def _innermost(optimizer):
    while isinstance(getattr(optimizer, "optimizer", None), torch.optim.Optimizer):
        optimizer = optimizer.optimizer
    return optimizer


def _shared_params(model):
    """Weights that may receive more than one gradient callback per backward: tied (one tensor under two names) or
    in a module registered twice (one layer run in two places, e.g. two reentrant checkpoints)."""
    if model is None:
        return set()
    seen = {}
    for _, p in model.named_parameters(remove_duplicate = False):
        seen[id(p)] = seen.get(id(p), 0) + 1
    shared = {k for k, v in seen.items() if v > 1}
    uses = {}
    modules = {}
    for _, module in model.named_modules(remove_duplicate = False):
        uses[id(module)] = uses.get(id(module), 0) + 1
        modules[id(module)] = module
    for key, count in uses.items():
        if count > 1:
            shared.update(id(p) for p in modules[key].parameters())
    return shared


def _select_owned(
    optimizer,
    model = None,
    min_numel = MIN_NUMEL,
):
    """(weight, group) pairs the CPU step takes: contiguous bfloat16 CUDA weights of at least min_numel elements in
    an AdamW-shaped group of exactly torch's Adam / AdamW, used once in the model."""
    shared = _shared_params(model)
    owned = []
    for group in optimizer.param_groups:
        if adam_kind(optimizer, group) != "adamw":  # zoo's step is AdamW (or Adam without L2 decay)
            continue
        for p in group["params"]:
            if (
                p.requires_grad
                and p.device.type == "cuda"
                and p.numel() >= min_numel
                and p.dtype == torch.bfloat16
                and p.is_contiguous()
                and type(p) in (torch.Tensor, torch.nn.Parameter)
                and id(p) not in shared
            ):
                owned.append((p, group))
    return owned


def _norms(grads):
    """float32 norms of the gradients, each on its own device."""
    try:
        return list(torch._foreach_norm(grads, 2, dtype = torch.float32))
    except (TypeError, RuntimeError):
        return [g.float().norm(2) for g in grads]


class CpuOptimizerStep:
    """Moves the AdamW step of `optimizer`'s large bfloat16 CUDA weights to the CPU, overlapped with backward (see the
    module docstring). `is_final()` says whether this backward's gradients step (gradient accumulation)."""

    def __init__(
        self,
        optimizer,
        max_grad_norm = 0.0,
        is_final = None,
        model = None,
        min_numel = MIN_NUMEL,
        threads = None,
        seed = 3407,
    ):
        optimizer = _innermost(optimizer)
        self.optimizer = optimizer
        self.max_grad_norm = float(max_grad_norm or 0.0)
        self.is_final = is_final or (lambda: True)
        owned = _select_owned(optimizer, model, min_numel)
        devices = {p.device for p, _ in owned}
        if len(devices) > 1:
            raise ValueError("Unsloth: the CPU optimizer step needs every weight on one GPU.")
        self.owned = {id(p): p for p, _ in owned}
        self._where = None
        self._where_key = None
        self.engine = (
            CpuStepEngine(next(iter(devices)), threads = threads, seed = seed) if owned else None
        )
        for p, _ in owned:
            # A state the optimizer already holds (resumed before this was installed) moves to the host.
            self.engine.slot(p, optimizer.state.pop(p, None))
        self._dispatched = set()
        self._flushed = False
        self._seen = None
        self._prev_seen = None
        self._cur_sq = {}
        self._prev_sq = {}
        self._prev_total = None
        self._total = None
        self.hook_steps = 0
        self.late_steps = 0
        self.steps = 0
        self.adopted_states = 0
        self._handles = []
        self._overrides = []
        if self.engine is None:
            return
        ref = weakref.ref(self)

        def hook(p):
            this = ref()
            if this is not None:
                this._ready(p)

        for p, _ in owned:
            self._handles.append(p.register_post_accumulate_grad_hook(hook))
        self._wrap_step()
        self._wrap_state_dict()
        optimizer._unsloth_cpu_optimizer_step = self

    def _override(self, name, function):
        optimizer = self.optimizer
        self._overrides.append((name, optimizer.__dict__.get(name, _MISSING)))
        setattr(optimizer, name, types.MethodType(function, optimizer))

    def _wrap_step(self):
        """Outermost step: hands over the remaining gradients and waits for the copies back before the optimizer's
        own step (and Unsloth's GPU rounding wrapper, which steps groups of the remaining weights) runs, then starts
        the next step's bookkeeping. Every public step finalizes, whichever weights still have a gradient."""
        optimizer = self.optimizer
        original_step = optimizer.step
        original_zero_grad = optimizer.zero_grad
        ref = weakref.ref(self)

        def step(_optimizer, closure = None):
            this = ref()
            if this is None or this.engine is None:
                return original_step() if closure is None else original_step(closure)
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            this._pre_step()
            result = original_step()
            total = this._total
            this._new_step()
            this._total = (
                total  # the step's norm stays readable (logging) until the next gradients arrive
            )
            return loss if closure is not None else result

        def zero_grad(_optimizer, *args, **kwargs):
            result = original_zero_grad(*args, **kwargs)
            this = ref()
            if this is not None and this._dispatched and not this._flushed:
                this._new_step()  # an abandoned backward: the next one starts a fresh step
            return result

        self._override("step", step)
        self._override("zero_grad", zero_grad)

    def _group(self, p):
        """p's group as the optimizer holds it now: trainers and wrappers may rebuild param_groups after this was
        installed, and the LR scheduler writes the live dicts."""
        groups = self.optimizer.param_groups
        key = (id(groups), tuple(id(g) for g in groups))
        if self._where is None or self._where_key != key:
            self._where = {id(q): g for g in groups for q in g["params"]}
            self._where_key = key
        return self._where[id(p)]

    # ---- clipping (the estimate of optimizers/auto_fit.py, one weight at a time)
    def _new_step(self):
        self._dispatched = set()
        self._flushed = False
        self._seen = None
        self._prev_seen = None
        self._cur_sq = {}
        self._total = None

    def _account(self, grads, keys):
        device = self.engine.device
        squares = [n * n for n in _norms([g.detach() for g in grads])]
        squares = [q if q.device == device else q.to(device) for q in squares]
        total = torch.stack(squares).sum()
        self._seen = total if self._seen is None else self._seen + total
        if self._prev_total is not None:
            prev = torch.stack([self._prev_sq.get(k, q) for k, q in zip(keys, squares)]).sum()
            self._prev_seen = prev if self._prev_seen is None else self._prev_seen + prev
        for k, q in zip(keys, squares):
            self._cur_sq[k] = q

    def _coef(self, total, limit):
        return torch.clamp(limit / (total.float().sqrt() + 1e-6), max = 1.0)

    def _estimate(self):
        seen = self._seen
        if self._prev_total is None or self._prev_seen is None:
            return seen
        ratio = self._prev_total / self._prev_seen.clamp_min(1e-30)
        usable = (self._prev_seen > 0) & torch.isfinite(self._prev_total) & torch.isfinite(ratio)
        return torch.where(usable, torch.maximum(seen, seen * ratio), seen)

    def _adopt(self, p):
        """A state the optimizer received for an owned weight by a route other than its load_state_dict (a stock
        Optimizer.load_state_dict call, portable resume) moves into the weight's slot."""
        state = self.optimizer.state.get(p)
        if state:
            s = self.engine.slot(p)
            self.engine.resync_master(p)
            self.engine.reset_state(s)
            self.engine.load_state(s, state)
            self.optimizer.state.pop(p, None)
            self._prev_total = None
            self.adopted_states += 1

    # ---- hooks
    def _ready(self, p):
        if self.engine is None or p.grad is None or not self.is_final():
            return
        if p.grad.is_sparse:
            raise RuntimeError(
                "Unsloth: the CPU optimizer step (like AdamW) does not support sparse gradients."
            )
        if self._flushed:
            self._new_step()
        self._adopt(p)
        if self.max_grad_norm > 0 and self._prev_total is None:
            return  # first step: wait for the exact norm at optimizer.step()
        if id(p) in self._dispatched:
            raise RuntimeError(
                "Unsloth: UNSLOTH_CPU_OPTIMIZER_STEP stepped a weight that then received a second gradient "
                "in the same step (a weight reused across checkpointed blocks). Set UNSLOTH_CPU_OPTIMIZER_STEP=0."
            )
        grad = p.grad
        self._account([grad], [id(p)])
        coef = self._coef(self._estimate(), self.max_grad_norm) if self.max_grad_norm > 0 else None
        self.engine.step_async([p], [grad], hyperparameters(self.optimizer, self._group(p)), coef)
        self._dispatched.add(id(p))
        self.hook_steps += 1
        p.grad = None

    def flush(self, max_norm = None):
        """Hand every remaining large gradient to the CPU, clipped by the exact global norm, clip the GPU-stepped
        gradients the same way, and return the step's total norm. Idempotent within a step. max_norm = inf (a
        norm-only query) measures without clipping and keeps the configured limit."""
        if self.engine is None:
            return None
        if self._flushed:
            return (
                self._total.sqrt()
                if self._total is not None
                else torch.zeros((), device = self.engine.device)
            )
        limit = self.max_grad_norm if max_norm is None else float(max_norm or 0.0)
        if max_norm is not None and math.isfinite(limit):
            self.max_grad_norm = limit
        clip = 0 < limit < math.inf
        owned = [p for p in self.owned.values() if p.grad is not None]
        for p in owned:
            if p.grad.is_sparse:
                raise RuntimeError(
                    "Unsloth: the CPU optimizer step (like AdamW) does not support sparse gradients."
                )
            self._adopt(p)
        small = [
            p
            for g in self.optimizer.param_groups
            for p in g["params"]
            if p.grad is not None and id(p) not in self.owned
        ]
        rest = owned + small
        if rest:
            self._account([p.grad for p in rest], [id(p) for p in rest])
        total = self._seen
        coef = self._coef(total, limit) if (clip and total is not None) else None
        for p in owned:
            self.engine.step_async(
                [p], [p.grad], hyperparameters(self.optimizer, self._group(p)), coef
            )
            self._dispatched.add(id(p))
            self.late_steps += 1
            p.grad = None
        if coef is not None and small:
            for g in (p.grad for p in small):
                g.mul_(coef.to(device = g.device, dtype = g.dtype))
        if total is not None:
            self._prev_sq, self._prev_total = self._cur_sq, total.detach()
        self._total = total
        self._flushed = True
        self.steps += 1
        return total.sqrt() if total is not None else torch.zeros((), device = self.engine.device)

    def _pre_step(self):
        self.flush()
        if self.engine is not None:
            self.engine.wait_all(torch.cuda.current_stream(self.engine.device))

    def total_norm(self):
        return self._total.sqrt() if self._total is not None else torch.tensor(0.0)

    # ---- checkpoints in the stock torch AdamW format
    def _saved_ids(self, saved_groups):
        """id(live weight) -> its id in a state dict's param_groups (torch pairs them by position)."""
        out = {}
        for live, saved in zip(self.optimizer.param_groups, saved_groups or []):
            for p, key in zip(live["params"], saved.get("params", [])):
                out[id(p)] = key
        return out

    def _wrap_state_dict(self):
        optimizer = self.optimizer
        original_save = optimizer.state_dict
        original_load = optimizer.load_state_dict
        ref = weakref.ref(self)

        def state_dict(_optimizer, *args, **kwargs):
            this = ref()
            result = original_save(*args, **kwargs)
            if this is None or this.engine is None:
                return result
            this.engine.wait_all()
            ids = this._saved_ids(result.get("param_groups"))
            state = dict(result.get("state", {}))
            for key in this.owned:
                s = this.engine.slots.get(key)
                if s is not None and key in ids and _float(s.step) > 0:
                    state[ids[key]] = this.engine.state_of(s)
            result["state"] = state
            return result

        def load_state_dict(_optimizer, state_dict, *args, **kwargs):
            this = ref()
            if this is None or this.engine is None or not isinstance(state_dict, dict):
                return original_load(state_dict, *args, **kwargs)
            return this._load(original_load, state_dict, *args, **kwargs)

        self._override("state_dict", state_dict)
        self._override("load_state_dict", load_state_dict)

    def _load(self, load, state_dict, *args, **kwargs):
        """The CPU weights' entries go to their slots; `load` (the optimizer's own load) takes the rest."""
        self.engine.wait_all()
        ids = self._saved_ids(state_dict.get("param_groups"))
        mine = {ids[k]: k for k in self.owned if k in ids}
        state = dict(state_dict.get("state", {}))
        taken = {i: state.pop(i) for i in list(state) if i in mine}
        result = load(dict(state_dict, state = state), *args, **kwargs)
        for key, p in self.owned.items():
            if adam_kind(self.optimizer, self._group(p)) != "adamw":
                raise RuntimeError(
                    "Unsloth: the loaded optimizer groups use options the CPU optimizer step does not reproduce "
                    "(amsgrad, maximize, L2 decay or device hyperparameters). Set UNSLOTH_CPU_OPTIMIZER_STEP=0."
                )
        for saved_id, key in mine.items():
            p = self.owned[key]
            s = self.engine.slot(p)
            self.engine.resync_master(p)
            self.engine.reset_state(s)
            if saved_id in taken:
                self.engine.load_state(s, taken[saved_id])
        self._prev_total = None  # the next step measures its norm exactly again
        return result

    def load_on_host(self, load, state_dict):
        """models/portable_resume.py: a name-keyed resume loads through the optimizer class (bypassing the instance
        load_state_dict) with every moment kept on the host; the CPU weights' moments go straight into their pinned
        slots instead of through the GPU."""
        if self.engine is None:
            return load(state_dict)
        return self._load(load, state_dict)

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        optimizer = self.optimizer
        for name, previous in reversed(self._overrides):
            if previous is _MISSING:
                optimizer.__dict__.pop(name, None)
            else:
                optimizer.__dict__[name] = previous
        self._overrides = []
        if optimizer.__dict__.get("_unsloth_cpu_optimizer_step") is self:
            del optimizer.__dict__["_unsloth_cpu_optimizer_step"]
        if self.engine is not None:
            self.engine.wait_all()
            self.engine.close()


_MISSING = object()


def _wrap_clip(trainer):
    """accelerator.clip_grad_norm_ routes to the trainer's current CPU step (looked up per call: a new optimizer
    replaces it), installed once."""
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is None or getattr(accelerator.clip_grad_norm_, "_unsloth_cpu_step", False):
        return
    original = accelerator.clip_grad_norm_
    owner = weakref.ref(trainer)

    def clip_grad_norm_(
        parameters,
        max_norm,
        norm_type = 2,
        *args,
        **kwargs,
    ):
        trainer = owner()
        this = (
            getattr(trainer, "_unsloth_cpu_optimizer_step", None) if trainer is not None else None
        )
        if this is None or this.engine is None or float(norm_type) != 2.0:
            return original(parameters, max_norm, norm_type, *args, **kwargs)
        return this.flush(max_norm)

    clip_grad_norm_.__wrapped__ = original
    clip_grad_norm_._unsloth_cpu_step = True
    accelerator.clip_grad_norm_ = clip_grad_norm_


def _world_size():
    try:
        size = int(os.environ.get("WORLD_SIZE", "1") or 1)
    except ValueError:
        size = 1
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            size = max(size, dist.get_world_size())
    except Exception:
        pass
    return size


def _rocm():
    return bool(getattr(torch.version, "hip", None)) or "rocm" in str(torch.__version__).lower()


def _blocker(trainer, optimizer):
    """Why the CPU step may not engage for this trainer (None: it may)."""
    args = getattr(trainer, "args", None)
    from .state_offload import optimizer_state_offload_enabled

    if os.environ.get("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "1").strip().lower() in _OFF:
        return "UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 (the CPU step rounds stochastically)"
    if optimizer_state_offload_enabled():
        return "UNSLOTH_OFFLOAD_OPTIMIZER_STATE is on (its own offload of the same state)"
    if getattr(trainer, "is_deepspeed_enabled", False) or getattr(
        trainer, "is_fsdp_enabled", False
    ):
        return "DeepSpeed / FSDP"
    if _world_size() > 1 or int(getattr(args, "n_gpu", 1) or 1) > 1:
        return "distributed or multi-GPU training"
    model = getattr(trainer, "model", None)
    if isinstance(model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
        return "DataParallel / DistributedDataParallel"
    try:
        from .auto_fit import _scaler_active
    except Exception:
        _scaler_active = None
    if getattr(args, "fp16", False) or (_scaler_active is not None and _scaler_active(trainer)):
        return "fp16 mixed precision (the GradScaler unscales and skips steps)"
    if getattr(args, "enable_jit_checkpoint", False):
        return (
            "enable_jit_checkpoint (a checkpoint taken mid-step would hold partly stepped weights)"
        )
    if getattr(args, "auto_find_batch_size", False):
        return "auto_find_batch_size (a retry after running out of memory would start from partly stepped weights)"
    if model is not None and any(
        getattr(m, "_unsloth_block_swap", None) is not None for m in model.modules()
    ):
        return "block swap (offload_layers) rebinds the weights' storage"
    marked = (
        trainer.__dict__.get("_unsloth_cpu_step_marked", False)
        if hasattr(trainer, "__dict__")
        else False
    )
    if (getattr(trainer, _MARK, False) and not marked) or hasattr(optimizer, "_kind"):
        return "the auto-fit in-backward step is engaged (set UNSLOTH_AUTO_FIT_OPTIMIZER=0)"
    inner = _innermost(optimizer)
    if type(inner) not in (torch.optim.Adam, torch.optim.AdamW):
        return f"{type(inner).__name__} is not torch Adam / AdamW"
    if not torch.cuda.is_available() or _rocm():
        return "no CUDA device"
    if _master_mode() is None:
        return (
            f"{_ENV}_MASTER={os.environ.get(_ENV + '_MASTER')} is not bf16_sr (the one master mode)"
        )
    if _zoo_sr() is None:
        return "this unsloth_zoo has no CPU stochastic rounding step (update unsloth_zoo)"
    if len({p.device for p, _ in _select_owned(inner, model)}) > 1:
        return "the model's weights are split across GPUs"
    return None


_PRINTED = False


def install_cpu_optimizer_step(trainer):
    """Engage the CPU step once the trainer's optimizer is final (inside create_scheduler)."""
    if not cpu_optimizer_step_enabled():
        return False
    create_scheduler = trainer.create_scheduler
    if getattr(create_scheduler, "_unsloth_cpu_step", False):
        return True

    def _create_scheduler_cpu_step(*args, **kwargs):
        global _PRINTED
        scheduler = create_scheduler(*args, **kwargs)
        optimizer = kwargs.get("optimizer", args[1] if len(args) > 1 else None)
        optimizer = optimizer if optimizer is not None else getattr(trainer, "optimizer", None)
        if optimizer is None:
            return scheduler
        previous = getattr(trainer, "_unsloth_cpu_optimizer_step", None)
        if previous is not None:
            if previous.optimizer is _innermost(optimizer):
                return scheduler
            previous.close()  # a new optimizer (another train() / model_init): retire the old step's hooks
            trainer._unsloth_cpu_optimizer_step = None
        reason = _blocker(trainer, optimizer)
        if reason is not None:
            print(f"Unsloth: {_ENV}=1 ignored: {reason}.")
            return scheduler

        def is_final():
            # Read per call: accelerate's sync flag, and a token-budget batch split into chunks (several backwards
            # under one sync) steps only after its last chunk.
            accelerator = getattr(trainer, "accelerator", None)
            state = getattr(accelerator, "gradient_state", None)
            return bool(getattr(state, "sync_gradients", True)) and not trainer.__dict__.get(
                "_unsloth_token_budget_partial", False
            )

        wrapper = CpuOptimizerStep(
            optimizer,
            max_grad_norm = getattr(trainer.args, "max_grad_norm", 0.0) or 0.0,
            is_final = is_final,
            model = getattr(trainer, "model", None),
            seed = getattr(trainer.args, "seed", None),
        )
        trainer._unsloth_cpu_optimizer_step = wrapper
        if wrapper.engine is None:
            return scheduler
        # The GA planners treat updates during backward as a reason to keep micro-batches whole.
        setattr(trainer, _MARK, True)
        trainer._unsloth_cpu_step_marked = True
        _wrap_clip(trainer)
        if not _PRINTED:
            _PRINTED = True
            threads = (
                "threads measured on the first steps"
                if wrapper.engine._tune
                else f"{wrapper.engine.threads} threads"
            )
            print(
                f"Unsloth: AdamW steps {len(wrapper.owned)} bfloat16 weights on the CPU during backward ({threads}, "
                f"stochastic rounding; {_ENV}=1). The other trained weights stay on the GPU optimizer."
            )
        return scheduler

    _create_scheduler_cpu_step._unsloth_cpu_step = True
    trainer.create_scheduler = _create_scheduler_cpu_step
    return True
