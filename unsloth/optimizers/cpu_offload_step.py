# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_CPU_OPTIMIZER_STEP=1: single-GPU full finetuning steps AdamW on the CPU while backward runs.

Each weight with at least 4096 elements keeps a host master copy and its AdamW moments in pinned memory. As
soon as its gradient is final (a post-accumulate-grad hook on the micro-batch that steps), the gradient is
copied to the host on a side stream and freed on the GPU, a CPU worker thread steps it with torch's fused CPU
AdamW, and the updated weight is copied back on a second side stream, ordered after every use of the weight
in this backward by a CUDA event. optimizer.step() waits for the worker and makes the compute stream wait on
those copies (no device synchronize). Smaller weights stay on the GPU and are stepped by the optimizer itself.

max_grad_norm clips by the global norm, estimated while gradients arrive as optimizers/auto_fit.py does: this
step's sum of squares so far times the previous step's total over the previous step's sum for the same
tensors, never below the norm seen so far. The coefficient reaches the CPU step as the fused kernel's
grad_scale. The first step keeps every gradient until optimizer.step() and clips with the exact norm; so does
every weight whose gradient did not pass through a hook.

UNSLOTH_CPU_OPTIMIZER_STEP_MASTER = fp32 (default) keeps float32 master weights and moments on the host (a
bfloat16 model then gets float32 AdamW precision, not the bfloat16 stochastic rounding step), = param keeps
them in the weight's dtype (half the host memory, round-to-nearest updates), = bf16_sr keeps a bfloat16 weight's
master and moments in bfloat16 too but steps them with unsloth_zoo's stochastically rounded CPU AdamW (the native
single pass, which releases the GIL, else zoo's eager table step), so updates below half a bfloat16 spacing are
kept in expectation as on the GPU path. UNSLOTH_CPU_OPTIMIZER_STEP_THREADS
sets the worker's torch threads (default: physical cores in this process's affinity minus one).

CpuStepEngine is also the CPU half for UNSLOTH_OFFLOAD_OPTIMIZER_STATE_CPU_FRACTION (optimizers/state_offload.py):
step_async() hands it weights whose gradients are final, CpuStepHandle.wait_into_gpu() orders their updated
weights before the next use on a stream.
"""

import os
import queue
import threading
import time
import weakref

import torch

__all__ = [
    "cpu_optimizer_step_enabled",
    "cpu_step_threads",
    "CpuStepEngine",
    "CpuStepHandle",
    "CpuOptimizerStep",
    "install_cpu_optimizer_step",
    "cpu_fraction_setting",
    "auto_cpu_fraction",
    "split_for_cpu",
]

_ENV = "UNSLOTH_CPU_OPTIMIZER_STEP"
_FRACTION_ENV = "UNSLOTH_OFFLOAD_OPTIMIZER_STATE_CPU_FRACTION"
_ON = ("1", "true", "yes", "on")
MIN_NUMEL = 4096
_MOMENTS = ("exp_avg", "exp_avg_sq")


def cpu_optimizer_step_enabled():
    return os.environ.get(_ENV, "0").strip().lower() in _ON


def _master_mode():
    value = os.environ.get(_ENV + "_MASTER", "fp32").strip().lower()
    if value in ("bf16_sr", "sr", "param_sr"):
        return "bf16_sr"
    return "param" if value in ("param", "bf16", "same") else "fp32"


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


def cpu_step_threads():
    """Physical cores this process may run on, minus one for the training loop's own thread."""
    value = os.environ.get(_ENV + "_THREADS", "").strip()
    if value.isdigit() and int(value) > 0:
        return int(value)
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


def adam_kind(optimizer, group):
    """'adamw' (decoupled decay), 'adam' (L2 decay) or None when the fused CPU kernel does not reproduce it."""
    if not isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        return None
    if group.get("amsgrad") or group.get("maximize") or group.get("differentiable"):
        return None
    betas = group.get("betas", (0.9, 0.999))
    try:
        if len(betas) != 2 or any(torch.is_tensor(b) and b.numel() != 1 for b in betas):
            return None
    except TypeError:
        return None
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


class _Slot:
    __slots__ = (
        "param",
        "master",
        "grad",
        "grad32",
        "stage",
        "exp_avg",
        "exp_avg_sq",
        "step",
        "coef",
        "h2d_done",
        "busy",
        "sr",
        "index",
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
    """Host-side AdamW for CUDA weights: pinned master / moments per weight, one worker thread, two copy streams.

    Contract of step_async(params, grads, hparams, coef = None):
    - every gradient is final and every use of its weight on the current stream is already enqueued;
    - the caller may drop its references to the gradients right after (their memory is kept for the copy);
    - a weight may not be handed in again before the previous handle holding it was waited on;
    - coef (a 0-d float32 CUDA tensor or None) scales the gradients of this call (clipping).
    The weights' GPU storage is written on the engine's h2d stream; wait_into_gpu() orders that before the next
    use. hparams are hyperparameters() of the weight's group, read at the call (LR schedules apply)."""

    def __init__(
        self,
        device = None,
        threads = None,
        master = None,
        seed = 3407,
    ):
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        # Explicit (argument or UNSLOTH_CPU_OPTIMIZER_STEP_THREADS): used as is. Else measured once in the worker:
        # physical cores - 1 vs every logical CPU - 1 (SMT siblings can lose on this bandwidth-bound step).
        fixed = threads or os.environ.get(_ENV + "_THREADS", "").strip().isdigit()
        self.threads = int(threads) if threads else cpu_step_threads()
        self._tune = not fixed
        self.thread_rates = {}
        self.master_mode = master or _master_mode()
        self.seed = int(seed)
        self._zoo = _zoo_sr() if self.master_mode == "bf16_sr" else None
        self._zoo_shim = _ZooOptimizer()
        self.sr_native_updates = 0
        self.sr_eager_updates = 0
        self.slots = {}
        self.d2h = torch.cuda.Stream(self.device)
        self.h2d = torch.cuda.Stream(self.device)
        self._queue = queue.Queue()
        self._cond = threading.Condition()
        self._error = None
        self.updates = 0
        self.cpu_seconds = 0.0
        self._found_inf = torch.zeros(1, dtype = torch.float32)
        self._thread = threading.Thread(target = self._run, name = "unsloth-cpu-adamw", daemon = True)
        self._thread.start()
        weakref.finalize(self, self._queue.put, None)

    # ---- per-weight host buffers
    def slot(
        self,
        p,
        state = None,
    ):
        s = self.slots.get(id(p))
        if s is not None and s.param() is p:
            return s
        s = _Slot()
        s.param = weakref.ref(p)
        # bf16_sr: stochastic rounding needs a bfloat16 weight and zoo's step; anything else keeps a float32 master.
        sr = self.master_mode == "bf16_sr" and p.dtype == torch.bfloat16 and self._zoo is not None
        wide = self.master_mode == "fp32" or (self.master_mode == "bf16_sr" and not sr)
        dtype = torch.float32 if wide and p.dtype.is_floating_point else p.dtype
        s.master = _pinned(p.shape, dtype)
        s.master.copy_(p.detach())
        s.grad = _pinned(p.shape, p.dtype)
        s.grad32 = None if dtype == p.dtype else torch.empty(p.shape, dtype = dtype)
        s.stage = None if dtype == p.dtype else _pinned(p.shape, p.dtype)
        s.exp_avg = torch.zeros(p.shape, dtype = dtype, pin_memory = s.master.is_pinned())
        s.exp_avg_sq = torch.zeros(p.shape, dtype = dtype, pin_memory = s.master.is_pinned())
        s.step = torch.zeros((), dtype = torch.float32)
        s.coef = _pinned((1,), torch.float32)
        s.h2d_done = None
        s.busy = False
        s.sr = sr
        # zoo's noise key: slots are made in the optimizer's parameter order, so a resume draws alike.
        s.index = len(self.slots)
        if state:
            self.load_state(s, state)
        self.slots[id(p)] = s
        return s

    def load_state(self, s, state):
        """Adopt a stock torch Adam / AdamW state entry (any device, any float dtype)."""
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
            s.master.copy_(p.detach())

    # ---- stepping
    def step_async(
        self,
        params,
        grads,
        hparams,
        coef = None,
    ):
        # A weight seen for the first time copies its master here, on the current stream (blocking).
        slots = [self.slot(p) for p in params]
        compute = torch.cuda.current_stream(self.device)
        ready = torch.cuda.Event()
        ready.record(compute)
        self.d2h.wait_event(ready)
        with torch.cuda.stream(self.d2h):
            for s, g in zip(slots, grads):
                if s.busy:
                    raise RuntimeError(
                        "Unsloth: a weight was handed to the CPU optimizer step twice in one step."
                    )
                s.grad.copy_(g.detach(), non_blocking = True)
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

    def _pick_threads(self):
        try:
            logical = len(os.sched_getaffinity(0))
        except Exception:
            logical = os.cpu_count() or 1
        n = 4 << 20
        step = torch.zeros(())
        native = None
        if self.master_mode == "bf16_sr" and self._zoo is not None:
            # Time the step this engine runs: zoo's native bfloat16 op scales differently from torch's fp32 kernel
            # (Colab L4, 6 cores / 12 threads: 11 threads 0.48 s vs 5 threads 0.73 s per optimizer phase at 1.7B).
            try:
                from unsloth_zoo.cpu.stochastic_rounding_native import (
                    native_sr_available,
                    native_sr_step,
                )
                if native_sr_available():
                    native = native_sr_step
            except Exception:
                native = None
        if native is not None:
            sr = self._zoo
            p = (torch.randn(n) * 0.05).to(torch.bfloat16)
            g = (torch.randn(n) * 1e-3).to(torch.bfloat16)
            m, v = torch.zeros_like(p), torch.zeros_like(p)
            group = dict(
                lr = 1e-5,
                betas = (0.9, 0.999),
                eps = 1e-8,
                weight_decay = 0.0,
                amsgrad = False,
                maximize = False,
            )

            def one():
                step.add_(1)
                native(
                    [p],
                    [g],
                    [m],
                    [v],
                    [],
                    [step],
                    [0],
                    group,
                    None,
                    0,
                    sr._CHUNK,
                    sr._period(),
                    sr._slice_size(),
                )

            one()  # loads (or builds) the op outside the timing
        else:
            p, g = torch.randn(n), torch.randn(n) * 1e-3
            m, v = torch.zeros(n), torch.zeros(n)

            def one():
                step.add_(1)
                torch._fused_adamw_(
                    [p],
                    [g],
                    [m],
                    [v],
                    [],
                    [step],
                    lr = 1e-5,
                    beta1 = 0.9,
                    beta2 = 0.999,
                    weight_decay = 0.0,
                    eps = 1e-8,
                    amsgrad = False,
                    maximize = False,
                )

        for count in sorted({self.threads, max(1, logical - 1)}):
            torch.set_num_threads(count)
            times = []
            for _ in range(5 if native is not None else 3):
                start = time.perf_counter()
                one()
                times.append(time.perf_counter() - start)
            self.thread_rates[count] = n / sorted(times)[len(times) // 2] / 1e9
        # The smaller count unless the larger one is clearly faster (noise on a shared host). zoo's native op the
        # other way round: timed during the first backward it competes with the training thread and reads slow
        # at the larger count, which then wins in the steady state (L4: 11 threads 0.48 s, 5 threads 0.74 s).
        counts = sorted(self.thread_rates, reverse = native is not None)
        best = counts[0]
        for count in counts[1:]:
            if self.thread_rates[count] > self.thread_rates[best] * 1.1:
                best = count
        self.threads = best

    def _run(self):
        if self._tune:
            try:
                self._pick_threads()
            except Exception:
                pass
        torch.set_num_threads(self.threads)
        while True:
            item = self._queue.get()
            if item is None:
                return
            slots, hparams, copied, ready, has_coef = item
            try:
                copied.synchronize()
                start = time.perf_counter()
                with torch.no_grad():
                    for s, hp in zip(slots, hparams):
                        self._step_one(s, hp, has_coef)
                self.cpu_seconds += time.perf_counter() - start
                self.h2d.wait_event(ready)
                with torch.cuda.device(self.device), torch.cuda.stream(self.h2d), torch.no_grad():
                    for s in slots:
                        p = s.param()
                        if p is not None:
                            p.copy_(s.stage if s.stage is not None else s.master, non_blocking = True)
                        done = torch.cuda.Event()
                        done.record(self.h2d)
                        s.h2d_done = done
            except BaseException as exc:  # surfaced by the next wait
                self._error = exc
            finally:
                with self._cond:
                    for s in slots:
                        s.busy = False
                    self._cond.notify_all()

    def _step_one(self, s, hp, has_coef):
        if s.h2d_done is not None:
            # The previous step's copy back still reads master / stage.
            s.h2d_done.synchronize()
        grad = s.grad
        if s.grad32 is not None:
            s.grad32.copy_(grad)
            grad = s.grad32
        scale = None
        if has_coef:
            c = float(s.coef[0])
            if c != 1.0:
                scale = torch.tensor(1.0 / c, dtype = torch.float32)
        if s.sr and hp["kind"] == "adamw":
            self._step_sr(s, hp, grad, scale)
            return
        s.step.add_(1)
        fn = torch._fused_adamw_ if hp["kind"] == "adamw" else torch._fused_adam_
        fn(
            [s.master],
            [grad],
            [s.exp_avg],
            [s.exp_avg_sq],
            [],
            [s.step],
            lr = hp["lr"],
            beta1 = hp["beta1"],
            beta2 = hp["beta2"],
            weight_decay = hp["weight_decay"],
            eps = hp["eps"],
            amsgrad = False,
            maximize = False,
            grad_scale = scale,
            found_inf = self._found_inf if scale is not None else None,
        )
        if s.stage is not None:
            s.stage.copy_(s.master)
        self.updates += 1

    def _step_sr(self, s, hp, grad, scale):
        """zoo's stochastically rounded AdamW on the bfloat16 master and moments, bit for bit zoo's CPU trainer."""
        group = dict(
            lr = hp["lr"],
            betas = (hp["beta1"], hp["beta2"]),
            eps = hp["eps"],
            weight_decay = hp["weight_decay"],
            amsgrad = False,
            maximize = False,
        )
        sr = self._zoo
        native = False
        try:
            from unsloth_zoo.cpu.stochastic_rounding_native import (
                native_sr_available,
                native_sr_step,
            )
            native = native_sr_available()
        except Exception:
            pass
        if native:
            s.step.add_(1)
            native_sr_step(
                [s.master],
                [grad],
                [s.exp_avg],
                [s.exp_avg_sq],
                [],
                [s.step],
                [s.index],
                group,
                scale,
                self.seed,
                sr._CHUNK,
                sr._period(),
                sr._slice_size(),
            )
            self.sr_native_updates += 1
        else:
            local = _ZooWeight(s.master, grad)
            shim = self._zoo_shim
            shim.grad_scale = scale
            shim.state = {local: {"step": s.step, "exp_avg": s.exp_avg, "exp_avg_sq": s.exp_avg_sq}}
            try:
                sr._step_bf16_weight(
                    shim, local, s.index, group, self.seed
                )  # increments the step itself
            finally:
                shim.state = {}
            self.sr_eager_updates += 1
        self.updates += 1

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

    def close(self):
        self._queue.put(None)


def cpu_fraction_setting():
    """UNSLOTH_OFFLOAD_OPTIMIZER_STATE_CPU_FRACTION: None (off), 'auto', or a float in (0, 1]."""
    value = os.environ.get(_FRACTION_ENV, "").strip().lower()
    if value in ("", "0", "0.0", "off", "false", "no"):
        return None
    if value == "auto":
        return "auto"
    try:
        f = float(value)
    except ValueError:
        return None
    return min(f, 1.0) if f > 0 else None


def _measure_rates(
    device,
    master = "fp32",
    threads = None,
):
    """(pinned H2D GB/s, CPU fused AdamW Gparam/s) measured once on this host."""
    n = 16 << 20
    host = _pinned((n,), torch.float32)
    dev = torch.empty(n, dtype = torch.float32, device = device)
    dev.copy_(host, non_blocking = True)
    torch.cuda.synchronize(device)
    t = time.perf_counter()
    for _ in range(3):
        dev.copy_(host, non_blocking = True)
    torch.cuda.synchronize(device)
    pcie = 3 * n * 4 / (time.perf_counter() - t) / 1e9
    del dev
    dtype = torch.float32 if master == "fp32" else torch.bfloat16
    p, g = torch.randn(n, dtype = dtype), torch.randn(n, dtype = dtype) * 1e-3
    m, v, step = torch.zeros_like(p), torch.zeros_like(p), torch.zeros((), dtype = torch.float32)
    rates = {}

    def bench():
        previous = torch.get_num_threads()
        torch.set_num_threads(threads or cpu_step_threads())
        try:
            ts = []
            for _ in range(3):
                start = time.perf_counter()
                step.add_(1)
                torch._fused_adamw_(
                    [p],
                    [g],
                    [m],
                    [v],
                    [],
                    [step],
                    lr = 1e-5,
                    beta1 = 0.9,
                    beta2 = 0.999,
                    weight_decay = 0.0,
                    eps = 1e-8,
                    amsgrad = False,
                    maximize = False,
                )
                ts.append(time.perf_counter() - start)
            rates["cpu"] = n / sorted(ts)[1] / 1e9
        finally:
            torch.set_num_threads(previous)

    worker = threading.Thread(target = bench)
    worker.start()
    worker.join()
    return pcie, rates["cpu"]


def auto_cpu_fraction(
    device,
    state_bytes_per_param,
    param_bytes_per_param = 0,
    master = "fp32",
    threads = None,
    rates = None,
):
    """Fraction f of the weights the CPU should step so it finishes with the copies: the GPU stream moves
    state_bytes_per_param each way per weight, the CPU half moves only its gradient and weight
    (param_bytes_per_param each way) over the same link, and steps at the measured CPU rate. f solves
    f / cpu = ((1 - f) * state + f * param) / pcie. Returns (f, {"pcie_GBps", "cpu_Gparam_s"})."""
    pcie, cpu = rates if rates is not None else _measure_rates(device, master, threads)
    state, param = float(state_bytes_per_param), float(param_bytes_per_param)
    if cpu <= 0 or pcie <= 0 or state <= 0:
        return 0.0, {"pcie_GBps": round(pcie, 2), "cpu_Gparam_s": round(cpu, 3)}
    fraction = (state / pcie) / (1.0 / cpu + (state - param) / pcie)
    return min(max(fraction, 0.0), 1.0), {
        "pcie_GBps": round(pcie, 2),
        "cpu_Gparam_s": round(cpu, 3),
    }


def split_for_cpu(
    params,
    fraction,
    min_numel = MIN_NUMEL,
):
    """The weights (>= min_numel elements) that hold about `fraction` of all elements, largest first."""
    eligible = sorted((p for p in params if p.numel() >= min_numel), key = lambda p: -p.numel())
    target = fraction * sum(p.numel() for p in params)
    chosen, total = [], 0
    for p in eligible:
        if total >= target:
            break
        if total + p.numel() <= target * 1.25:
            chosen.append(p)
            total += p.numel()
    if not chosen and eligible and target > 0:
        chosen = [eligible[-1]]
    return chosen


def _innermost(optimizer):
    while isinstance(getattr(optimizer, "optimizer", None), torch.optim.Optimizer):
        optimizer = optimizer.optimizer
    return optimizer


class CpuOptimizerStep:
    """Moves the AdamW step of `optimizer`'s large CUDA weights to the CPU, overlapped with backward (see the
    module docstring). `is_final()` says whether this backward's gradients step (gradient accumulation)."""

    def __init__(
        self,
        optimizer,
        max_grad_norm = 0.0,
        is_final = None,
        model = None,
        min_numel = MIN_NUMEL,
        threads = None,
        master = None,
        seed = 3407,
    ):
        optimizer = _innermost(optimizer)
        self.optimizer = optimizer
        self.max_grad_norm = float(max_grad_norm or 0.0)
        self.is_final = is_final or (lambda: True)
        shared = set()
        if model is not None:
            seen = {}
            for _, p in model.named_parameters(remove_duplicate = False):
                seen[id(p)] = seen.get(id(p), 0) + 1
            shared = {k for k, v in seen.items() if v > 1}
        owned, devices = [], set()
        for group in optimizer.param_groups:
            if adam_kind(optimizer, group) is None:
                continue
            for p in group["params"]:
                if (
                    p.requires_grad
                    and p.device.type == "cuda"
                    and p.numel() >= min_numel
                    and p.dtype.is_floating_point
                    and type(p) in (torch.Tensor, torch.nn.Parameter)
                    and id(p) not in shared
                ):
                    owned.append((p, group))
                    devices.add(p.device)
        if len(devices) > 1:
            raise ValueError("Unsloth: the CPU optimizer step needs every weight on one GPU.")
        self.owned = {id(p): p for p, _ in owned}
        self._where = None
        self._where_key = None
        self.engine = (
            CpuStepEngine(next(iter(devices)), threads = threads, master = master, seed = seed)
            if owned
            else None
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
        self._handles = []
        ref = weakref.ref(self)

        def hook(p):
            this = ref()
            if this is not None:
                this._ready(p)

        for p, _ in owned:
            self._handles.append(p.register_post_accumulate_grad_hook(hook))
        self._handles.append(
            optimizer.register_step_pre_hook(lambda *a, **k: ref() and ref()._pre_step())
        )
        if model is not None and owned:
            # A step that runs no hooked call (every gradient was on the CPU) still orders the copies back
            # before the next forward reads the weights.
            def before_forward(module, args):
                this = ref()
                if this is not None and this.engine is not None:
                    this.engine.wait_all(torch.cuda.current_stream(this.engine.device))

            self._handles.append(model.register_forward_pre_hook(before_forward))
        self._wrap_state_dict()
        optimizer._unsloth_cpu_optimizer_step = self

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
        norms = torch._foreach_norm([g.detach() for g in grads], 2)
        squares = [n.float() * n.float() for n in norms]
        total = torch.stack(squares).sum()
        self._seen = total if self._seen is None else self._seen + total
        if self._prev_total is not None:
            prev = torch.stack([self._prev_sq.get(k, q) for k, q in zip(keys, squares)]).sum()
            self._prev_seen = prev if self._prev_seen is None else self._prev_seen + prev
        for k, q in zip(keys, squares):
            self._cur_sq[k] = q

    def _coef(self, total):
        return torch.clamp(self.max_grad_norm / (total.float().sqrt() + 1e-6), max = 1.0)

    def _estimate(self):
        seen = self._seen
        if self._prev_total is None or self._prev_seen is None:
            return seen
        ratio = self._prev_total / self._prev_seen.clamp_min(1e-30)
        return torch.where(self._prev_seen > 0, torch.maximum(seen, seen * ratio), seen)

    # ---- hooks
    def _ready(self, p):
        if self.engine is None or p.grad is None or not self.is_final():
            return
        if self._flushed:
            self._new_step()
        if self.max_grad_norm > 0 and self._prev_total is None:
            return  # first step: wait for the exact norm at optimizer.step()
        if id(p) in self._dispatched:
            raise RuntimeError(
                "Unsloth: UNSLOTH_CPU_OPTIMIZER_STEP stepped a weight that then received a second gradient "
                "in the same step (a weight reused across checkpointed blocks). Set UNSLOTH_CPU_OPTIMIZER_STEP=0."
            )
        grad = p.grad
        coef = None
        if self.max_grad_norm > 0:
            self._account([grad], [id(p)])
            coef = self._coef(self._estimate())
        else:
            self._account([grad], [id(p)])
        self.engine.step_async([p], [grad], hyperparameters(self.optimizer, self._group(p)), coef)
        self._dispatched.add(id(p))
        self.hook_steps += 1
        p.grad = None

    def flush(self, max_norm = None):
        """Hand every remaining large gradient to the CPU, clipped by the exact global norm, clip the GPU-stepped
        gradients the same way, and return the step's total norm. Idempotent within a step."""
        if self.engine is None:
            return None
        owned = [p for p in self.owned.values() if p.grad is not None]
        if self._flushed and owned:
            self._new_step()  # gradients again after a flush: a new step that no hook saw
        if self._flushed:
            return self._total.sqrt() if self._total is not None else None
        if max_norm is not None:
            self.max_grad_norm = float(max_norm or 0.0)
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
        coef = self._coef(total) if (self.max_grad_norm > 0 and total is not None) else None
        for p in owned:
            self.engine.step_async(
                [p], [p.grad], hyperparameters(self.optimizer, self._group(p)), coef
            )
            self._dispatched.add(id(p))
            self.late_steps += 1
            p.grad = None
        if coef is not None and small:
            grads = [p.grad for p in small]
            try:
                torch._foreach_mul_(grads, coef)
            except (TypeError, RuntimeError):
                for g in grads:
                    g.mul_(coef.to(g.dtype))
        if total is not None:
            self._prev_sq, self._prev_total = self._cur_sq, total.detach()
        self._total = total
        self._flushed = True
        self.steps += 1
        return total.sqrt() if total is not None else None

    def _pre_step(self):
        self.flush()
        if self.engine is not None:
            self.engine.wait_all(torch.cuda.current_stream(self.engine.device))

    def total_norm(self):
        return self._total.sqrt() if self._total is not None else torch.tensor(0.0)

    # ---- checkpoints in the stock torch AdamW format
    def _index_of(self):
        index, out = 0, {}
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                out[id(p)] = index
                index += 1
        return out

    def _wrap_state_dict(self):
        optimizer = self.optimizer
        original_save = optimizer.state_dict
        original_load = optimizer.load_state_dict
        ref = weakref.ref(self)

        def state_dict(*args, **kwargs):
            this = ref()
            result = original_save(*args, **kwargs)
            if this is None or this.engine is None:
                return result
            this.engine.wait_all()
            index = this._index_of()
            state = dict(result.get("state", {}))
            for key, p in this.owned.items():
                s = this.engine.slots.get(key)
                if s is not None and _float(s.step) > 0:
                    state[index[key]] = this.engine.state_of(s)
            result["state"] = state
            return result

        def load_state_dict(state_dict, *args, **kwargs):
            this = ref()
            if this is None or this.engine is None or not isinstance(state_dict, dict):
                return original_load(state_dict, *args, **kwargs)
            this.engine.wait_all()
            index = this._index_of()
            mine = {index[k]: k for k in this.owned}
            state = dict(state_dict.get("state", {}))
            taken = {i: state.pop(i) for i in list(state) if i in mine}
            result = original_load(dict(state_dict, state = state), *args, **kwargs)
            for i, entry in taken.items():
                p = this.owned[mine[i]]
                s = this.engine.slot(p)
                s.master.copy_(p.detach())
                this.engine.load_state(s, entry)
            for key in set(mine.values()) - {mine[i] for i in taken}:
                this.engine.resync_master(this.owned[key])
            this._prev_total = None  # the next step measures its norm exactly again
            return result

        optimizer.state_dict = state_dict
        optimizer.load_state_dict = load_state_dict

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        if self.engine is not None:
            self.engine.wait_all()
            self.engine.close()


def _wrap_clip(trainer, wrapper):
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is None:
        return
    original = accelerator.clip_grad_norm_
    ref = weakref.ref(wrapper)

    def clip_grad_norm_(
        parameters,
        max_norm,
        norm_type = 2,
        *args,
        **kwargs,
    ):
        this = ref()
        if this is None or this.engine is None or float(norm_type) != 2.0:
            return original(parameters, max_norm, norm_type, *args, **kwargs)
        return this.flush(max_norm)

    clip_grad_norm_.__wrapped__ = original
    accelerator.clip_grad_norm_ = clip_grad_norm_


def _blocker(trainer, optimizer):
    args = getattr(trainer, "args", None)
    from .state_offload import optimizer_state_offload_enabled

    if optimizer_state_offload_enabled():
        return "UNSLOTH_OFFLOAD_OPTIMIZER_STATE is on (its own offload of the same state)"
    if getattr(trainer, "is_deepspeed_enabled", False) or getattr(
        trainer, "is_fsdp_enabled", False
    ):
        return "DeepSpeed / FSDP"
    if int(os.environ.get("WORLD_SIZE", "1") or 1) > 1:
        return "distributed training"
    if getattr(args, "fp16", False):
        return "fp16 mixed precision (the GradScaler unscales and skips steps)"
    if getattr(trainer, "_unsloth_updates_in_backward", False) or hasattr(optimizer, "_kind"):
        return "the auto-fit in-backward step is engaged (set UNSLOTH_AUTO_FIT_OPTIMIZER=0)"
    inner = _innermost(optimizer)
    if not isinstance(inner, (torch.optim.Adam, torch.optim.AdamW)):
        return f"{type(inner).__name__} is not torch Adam / AdamW"
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
        return "no CUDA device"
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
        if (
            optimizer is None
            or getattr(_innermost(optimizer), "_unsloth_cpu_optimizer_step", None) is not None
        ):
            return scheduler
        reason = _blocker(trainer, optimizer)
        if reason is not None:
            print(f"Unsloth: {_ENV}=1 ignored: {reason}.")
            return scheduler
        accelerator = getattr(trainer, "accelerator", None)
        state = getattr(accelerator, "gradient_state", None)
        is_final = (
            (lambda: bool(getattr(state, "sync_gradients", True))) if state is not None else None
        )
        wrapper = CpuOptimizerStep(
            optimizer,
            max_grad_norm = getattr(trainer.args, "max_grad_norm", 0.0) or 0.0,
            is_final = is_final,
            model = getattr(trainer, "model", None),
            seed = getattr(trainer.args, "seed", 3407),
        )
        trainer._unsloth_cpu_optimizer_step = wrapper
        _wrap_clip(trainer, wrapper)
        if not _PRINTED and wrapper.engine is not None:
            _PRINTED = True
            print(
                f"Unsloth: AdamW steps {len(wrapper.owned)} weights on the CPU during backward "
                f"({wrapper.engine.threads} threads, {wrapper.engine.master_mode} master; {_ENV}=1)."
            )
        return scheduler

    _create_scheduler_cpu_step._unsloth_cpu_step = True
    trainer.create_scheduler = _create_scheduler_cpu_step
    return True
