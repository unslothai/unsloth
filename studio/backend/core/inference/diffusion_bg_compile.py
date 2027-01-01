# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dense denoisers compile in the background while renders run eager; any failure falls back to inline compile."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import hashlib
import inspect
import json
import logging
import os
import re
import sys
import threading
import time
import weakref
from _thread import get_ident as _thread_ident
from pathlib import Path
from typing import Any, Callable, Optional
from .diffusion_compiling import install as install_thread_compiling

_ENV = "UNSLOTH_DIFFUSION_BG_COMPILE"
OFFLOADED_ENV = "UNSLOTH_DIFFUSION_BG_COMPILE_OFFLOADED"
# 0 compiles a Radeon denoiser inside the third image, its compile check included.
ROCM_ENV = "UNSLOTH_DIFFUSION_ROCM_BG_COMPILE"
YIELD_ENV = "UNSLOTH_DIFFUSION_BG_COMPILE_YIELD"
# Seconds of compile a render lets run before it pauses it; unset = this load's fastest eager render.
SLICE_ENV = "UNSLOTH_DIFFUSION_BG_COMPILE_SLICE_S"
_SLICE_MAX_S = 30.0
# A longer gap between two yield points means a block graph compiled; cached calls take milliseconds.
_GRAPH_SEGMENT_S = 0.25
_MAX_SAMPLES = 4

# ContextVars, not thread-locals: diffusion_render_thread.run copies the caller's context to its thread.
_FORCE_EAGER: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_diffusion_force_eager", default = False
)
_NO_CAPTURE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_diffusion_no_capture", default = False
)
_NO_RECORD: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_diffusion_no_record", default = False
)
_AUXILIARY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_diffusion_auxiliary_pass", default = False
)
# The BackgroundCompile whose thread this is (set only on that thread): yield_point's target.
_ACTIVE: contextvars.ContextVar[Optional["BackgroundCompile"]] = contextvars.ContextVar(
    "unsloth_diffusion_bg_active", default = None
)


class _Closed(BaseException):
    """Raised at a yield point once the compile is closed (unload): ends the paused replay."""


def enabled() -> bool:
    raw = (os.environ.get(_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def offloaded_enabled() -> bool:
    raw = (os.environ.get(OFFLOADED_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def yield_enabled() -> bool:
    raw = (os.environ.get(YIELD_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def rocm_enabled() -> bool:
    raw = (os.environ.get(ROCM_ENV) or "").strip().lower()
    return enabled() and raw not in ("0", "false", "no", "off")


WARM_POOL_ENV = "UNSLOTH_DIFFUSION_BG_COMPILE_WARM_POOL"
_POOL_WARMED = False


def warm_compile_pool(logger: Any = None) -> bool:
    global _POOL_WARMED
    if _POOL_WARMED or not enabled():
        return False
    raw = (os.environ.get(WARM_POOL_ENV) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    _POOL_WARMED = True
    try:
        from . import diffusion_compile_config
        from torch._inductor.async_compile import AsyncCompile

        diffusion_compile_config.apply()
        try:
            from . import diffusion_compile_workers
            diffusion_compile_workers.install()
        except Exception as exc:  # noqa: BLE001
            if logger is not None:
                logger.debug("diffusion.bg_compile: PyTorch's own compile workers: %s", exc)
        AsyncCompile.warm_pool()
        AsyncCompile.wakeup()
    except Exception as exc:  # noqa: BLE001 - the compile warms its own pool as before
        if logger is not None:
            logger.debug("diffusion.bg_compile: compile pool warm-up skipped: %s", exc)
        return False
    if logger is not None:
        logger.info(
            "diffusion.bg_compile: inductor compile workers starting ahead of the deferred compile"
        )
    return True


PREWARM_ENV = "UNSLOTH_DIFFUSION_DEFERRED_PREWARM"
_PREWARM_LOCK = threading.Lock()
_PREWARM_THREAD: Optional[threading.Thread] = None


def prewarm_enabled() -> bool:
    raw = (os.environ.get(PREWARM_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _triton_key_fn() -> Optional[Callable[[], Any]]:
    try:
        from triton.runtime.cache import triton_key
    except Exception:  # noqa: BLE001 - another Triton layout
        try:
            from triton.compiler.compiler import triton_key
        except Exception:  # noqa: BLE001 - no Triton
            return None
    return triton_key if callable(triton_key) else None


_TRITON_KEY_THREAD: Optional[threading.Thread] = None


def start_triton_key(logger: Any = None) -> bool:
    global _TRITON_KEY_THREAD
    if not prewarm_enabled() or _triton_key_fn() is None:
        return False
    with _PREWARM_LOCK:
        if _TRITON_KEY_THREAD is not None:
            return False
        thread = threading.Thread(
            target = warm_triton_key, args = (logger,), name = "unsloth-triton-key", daemon = True
        )
        thread.start()
        _TRITON_KEY_THREAD = thread
    return True


def join_triton_key(timeout: float = 30.0) -> None:
    """Wait for the key thread, outside the lock: the key thread calls this too and takes the same lock."""
    with _PREWARM_LOCK:
        thread = _TRITON_KEY_THREAD
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout)


def warm_triton_key(logger: Any = None) -> bool:
    """Fill Triton's per-process triton_key() cache, which the first JIT pays even on a warm disk cache."""
    join_triton_key()
    fn = _triton_key_fn()
    if fn is None:
        return False
    t0 = time.perf_counter()
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - the first JIT call computes it as before
        if logger is not None:
            logger.debug("diffusion.bg_compile: triton key warm-up skipped: %s", exc)
        return False
    if logger is not None:
        logger.info("diffusion.bg_compile: triton key ready in %.2f s", time.perf_counter() - t0)
    return True


def warm_inductor_key(logger: Any = None) -> bool:
    """Fill inductor's per-process torch_key() cache, which the first compile pays otherwise."""
    try:
        from torch._inductor.codecache import torch_key
    except Exception:  # noqa: BLE001 - another torch layout: the first compile computes it as before
        return False
    try:
        torch_key()
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.debug("diffusion.bg_compile: inductor key warm-up skipped: %s", exc)
        return False
    return True


def warm_engage_imports(logger: Any = None) -> int:
    def _zoo_patch_utils() -> None:
        # Import only: the UNSLOTH_IS_PRESENT retry lives in diffusion_patch_backend._helpers().
        import unsloth_zoo.temporary_patches.utils  # noqa: F401

    def _vae_kernels() -> None:
        from . import diffusion_vae_fused
        diffusion_vae_fused._kernels()

    done = 0
    steps: list[Callable[[], Any]] = [_zoo_patch_utils, _vae_kernels]
    for step in steps:
        try:
            step()
            done += 1
        except Exception as exc:  # noqa: BLE001 - the 3rd image does this inline as before
            if logger is not None:
                logger.debug("diffusion.bg_compile: engage warm-up step skipped: %s", exc)
    return done


def warm_fx_interpreter_shim(logger: Any = None, *, import_missing: bool = True) -> bool:
    """Call before a compile thread exists: the first _dummy_gm() patches nn.Module.__call__ process-wide."""
    if not import_missing and "torch._inductor.loop_body" not in sys.modules:
        return False
    try:
        from torch._inductor import loop_body
    except Exception:  # noqa: BLE001 - another torch layout
        return False
    fn = getattr(getattr(loop_body, "InterpreterShim", None), "_dummy_gm", None)
    if not callable(fn):
        return False
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - the compile thread builds it on first use as before
        if logger is not None:
            logger.debug("diffusion.bg_compile: fx shim warm-up skipped: %s", exc)
        return False
    return True


def start_deferred_prewarm(logger: Any = None) -> bool:
    global _PREWARM_THREAD
    if not prewarm_enabled():
        return warm_compile_pool(logger)
    with _PREWARM_LOCK:
        if _PREWARM_THREAD is not None:
            return False

        def run() -> None:
            t0 = time.perf_counter()
            warm_compile_pool(logger)
            try:
                # Imported here so that kick() can fill the fx shim cache without paying for the import.
                import torch._inductor.loop_body  # noqa: F401
            except Exception:  # noqa: BLE001 - another torch layout
                pass
            warm_triton_key(logger)
            warm_inductor_key(logger)
            n = warm_engage_imports(logger)
            if logger is not None:
                logger.info(
                    "diffusion.bg_compile: deferred profile warm-up done in %.2f s (%d import steps)",
                    time.perf_counter() - t0,
                    n,
                )

        warm_fx_interpreter_shim(logger, import_missing = False)
        _PREWARM_THREAD = threading.Thread(target = run, name = "unsloth-deferred-prewarm", daemon = True)
        _PREWARM_THREAD.start()
    return True


def wait_prewarm(timeout: Optional[float] = 60.0) -> bool:
    """Join the warm-up before the profile engages, to avoid a second pool start or key hash."""
    with _PREWARM_LOCK:
        thread = _PREWARM_THREAD
    if thread is None or thread is threading.current_thread():
        return True
    thread.join(timeout)
    return not thread.is_alive()


def slice_seconds(eager_render_s: Optional[float]) -> float:
    raw = (os.environ.get(SLICE_ENV) or "").strip()
    value: Optional[float] = None
    if raw:
        try:
            value = float(raw)
        except ValueError:
            value = None
    if value is None:
        value = eager_render_s if isinstance(eager_render_s, (int, float)) else 0.0
    if value != value:  # NaN
        value = 0.0
    return max(0.0, min(_SLICE_MAX_S, float(value)))


IDLE_ENV = "UNSLOTH_DIFFUSION_BG_COMPILE_IDLE_ONLY"
IDLE_GRACE_ENV = "UNSLOTH_DIFFUSION_BG_COMPILE_IDLE_S"
# Resume delay after a render: covers sending the response and a back-to-back client's next request.
_IDLE_GRACE_S = 1.0
_IDLE_GRACE_MAX_S = 60.0
# Compile thread's innermost frame unchanged this long = blocked without the GIL: the render stops waiting.
_FREEZE_QUIET_S = 0.02
_FREEZE_POLL_S = 0.002


def _innermost(ident: Optional[int]) -> Optional[tuple]:
    frame = sys._current_frames().get(ident) if ident is not None else None
    if frame is None:
        return None
    return (id(frame.f_code), frame.f_lasti, id(frame))


def idle_only_enabled() -> bool:
    """Per-block compiles run only while no render runs (default); =0 lets a render run a compile slice."""
    raw = (os.environ.get(IDLE_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def idle_grace_seconds() -> float:
    raw = (os.environ.get(IDLE_GRACE_ENV) or "").strip()
    try:
        value = float(raw) if raw else _IDLE_GRACE_S
    except ValueError:
        value = _IDLE_GRACE_S
    if value != value:  # NaN
        value = _IDLE_GRACE_S
    return max(0.0, min(_IDLE_GRACE_MAX_S, value))


STARVED_ENV = "UNSLOTH_DIFFUSION_BG_COMPILE_STARVED_S"
# Limits scale with compile seconds / saved share of a render, so per-block compiles get far more.
_STARVED_S = 40.0
_STARVED_WARM_S = 25.0
_STARVED_BLOCKS_S = 1000.0


def starved_limit_seconds(per_block: bool = False, warm: bool = False) -> float:
    raw = (os.environ.get(STARVED_ENV) or "").strip()
    try:
        value = float(raw) if raw else None
    except ValueError:
        value = None
    if value is None or value != value:
        if per_block:
            return _STARVED_BLOCKS_S
        return _STARVED_WARM_S if warm else _STARVED_S
    return value if value > 0 else float("inf")


# Mid-trace freeze (sys.monitoring, 3.12+) of the compile thread only, in torch's compile, never under a lock.
_FREEZE_TOOL_IDS = (4, 3)
_FREEZE_TOOL: list = [None]  # None = not tried, False = unavailable, else the tool id
_FREEZE_TARGET: list = [None]
# Job frozen mid-trace now (_FREEZE_TARGET is cleared by then): what _CompileLockProxy thaws.
_FROZEN_JOB: list = [None]
_FREEZE_LOCK = threading.Lock()
_FREEZE_MAX_DEPTH = 5000
# Frames here may hold a lock a render (or the compile pool) takes: never park there.
_FREEZE_DENY_ROOTS = frozenset(
    {
        "logging",
        "importlib",
        "_frozen_importlib",
        "_frozen_importlib_external",
        "zipimport",
        "threading",
        "_threading_local",
        "concurrent",
        "multiprocessing",
        "queue",
        "subprocess",
        "selectors",
        "asyncio",
        "socket",
        "ssl",
        "warnings",
        "tqdm",
        "structlog",
        "rich",
        "filelock",
        "weakref",
        "_weakrefset",
        "gc",
    }
)
# torch._inductor.async_compile is left out because it takes no lock; compile_worker holds the pool's locks.
_FREEZE_DENY_MODULES = (
    "torch._logging",
    "torch._inductor.compile_worker",
    "torch._inductor.autotune_process",
    "torch.utils._filelock",
    "core.inference.diffusion_compile_config",
    __name__,
)
# Studio frames are refused only inside their own lock-holding code.
_STUDIO_ROOTS = ("core.", "studio.")
_LOCKISH = re.compile(r"lock|LOCK|_IDLE\b|_cv\b|hold_off_capture|held_work|capture_hold")
# code -> True (bare acquire: whole function) or (first, last) line spans of lock-holding ``with`` blocks
_LOCK_CODE: dict = {}


def _lock_spans(code: Any) -> Any:
    hit = _LOCK_CODE.get(code)
    if hit is not None:
        return hit
    try:
        import ast
        import inspect
        import textwrap

        lines, first = inspect.getsourcelines(code)
        tree = ast.parse(textwrap.dedent("".join(lines)))
        spans = []
        bare = False
        for node in ast.walk(tree):
            if isinstance(node, (ast.With, ast.AsyncWith)):
                if any(_LOCKISH.search(ast.unparse(item.context_expr)) for item in node.items):
                    spans.append(
                        (node.lineno + first - 1, (node.end_lineno or node.lineno) + first - 1)
                    )
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("acquire", "capture_hold")
            ):
                bare = True
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "capture_hold"
            ):
                bare = True
        hit = True if bare else tuple(spans)
    except Exception:  # noqa: BLE001 - no source: assume it may hold one
        hit = True
    _LOCK_CODE[code] = hit
    return hit


def _holds_lock(frame: Any) -> bool:
    spans = _lock_spans(frame.f_code)
    if spans is True:
        return True
    if not spans:
        return False
    line = frame.f_lineno or 0
    return any(a <= line <= b for a, b in spans)


# Park only inside the compile: outside it runs eager Studio / diffusers code whose locks no list can name.
_FREEZE_INSIDE = ("torch._dynamo.", "torch._inductor.", "torch._functorch.")
# Beside a later size's compile, compiled pictures run: a guard check frozen there would hang them.
# Python that dynamo's cache lookup calls has only eval_frame below it, so that root is left out.
_FREEZE_INSIDE_LATER = ("torch._dynamo.convert_frame", "torch._inductor.", "torch._functorch.")


def _blocks_compiled_calls(frame: Any) -> Optional[str]:
    name, code = frame.f_globals.get("__name__"), frame.f_code
    if name == "torch._dynamo.guards":
        if code.co_name in ("check", "check_verbose") or "<locals>" in code.co_qualname:
            return "a guard check"
    elif name == "torch.fx._symbolic_trace" and "_is_fx_tracing_flag" in frame.f_globals:
        return "an fx trace"  # below torch 2.14 this flag is process-wide and makes every compiled call raise
    return None


def _global_module_hooks() -> int:
    """Inductor's flop counter hooks every module of the process for a moment: a compiled picture would compile the hook."""
    hooks = sys.modules.get("torch.nn.modules.module")
    return len(getattr(hooks, "_global_forward_pre_hooks", ())) + len(
        getattr(hooks, "_global_forward_hooks", ())
    )


FREEZE_ENV = "UNSLOTH_DIFFUSION_BG_COMPILE_FREEZE"


def freeze_enabled() -> bool:
    raw = (os.environ.get(FREEZE_ENV) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return idle_only_enabled() and _freeze_tool() is not None


def _freeze_tool() -> Optional[int]:
    tool = _FREEZE_TOOL[0]
    if tool is not None:
        return tool or None
    with _FREEZE_LOCK:
        if _FREEZE_TOOL[0] is not None:
            return _FREEZE_TOOL[0] or None
        _FREEZE_TOOL[0] = False
        mon = getattr(sys, "monitoring", None)
        if mon is None:
            return None
        try:
            # dynamo would try to trace the callback when it fires between two compiled frames.
            from torch._dynamo.eval_frame import skip_code
            for fn in (
                _on_py_start,
                _disarm_stop,
                _set_stop_events,
                _freeze_safe,
                _freeze_refusal,
                _frame_refusal,
                _blocks_compiled_calls,
                _global_module_hooks,
                _holds_lock,
                _lock_spans,
                _compile_lock_owned,
                BackgroundCompile._maybe_freeze,
                BackgroundCompile._park,
            ):
                skip_code(fn.__code__)
        except Exception:  # noqa: BLE001 - no skip hook: park at block boundaries only
            return None
        for tool_id in _FREEZE_TOOL_IDS:
            try:
                mon.use_tool_id(tool_id, "unsloth-diffusion-bg-compile")
            except Exception:  # noqa: BLE001 - id held by a profiler / debugger
                continue
            try:
                mon.register_callback(tool_id, mon.events.PY_START, _on_py_start)
            except Exception:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    mon.free_tool_id(tool_id)
                continue
            _FREEZE_TOOL[0] = tool_id
            return tool_id
        return None


def _set_freeze_events(on: bool) -> None:
    tool = _FREEZE_TOOL[0]
    if not tool:
        return
    mon = sys.monitoring
    with contextlib.suppress(Exception):
        mon.set_events(tool, mon.events.PY_START if on else 0)


# Calls where torch expects an error itself; a compile ended at one unwinds as after that error.
_STOP_POINTS = (
    ("torch._dynamo.symbolic_convert", "InstructionTranslatorBase.step"),
    ("torch.fx.interpreter", "Interpreter.run_node"),
    ("torch._inductor.graph", "GraphLowering.run_node"),
    ("torch._inductor.scheduler", "Scheduler.create_scheduler_node"),
    ("torch._inductor.scheduler", "Scheduler.can_fuse"),
    ("torch._inductor.codecache", "LambdaFuture.result"),
)
_STOP_TARGET: list = [None]
_STOP_CODES: list = [frozenset()]
_STOP_LOCK = threading.Lock()


def _stop_codes() -> frozenset:
    codes = set()
    for name, path in _STOP_POINTS:
        found: Any = sys.modules.get(name)
        for part in path.split("."):
            found = getattr(found, part, None)
        code = getattr(inspect.unwrap(found), "__code__", None) if callable(found) else None
        if code is not None:
            codes.add(code)
    return frozenset(codes)


def _set_stop_events(on: bool) -> None:
    mon = sys.monitoring
    for code in _STOP_CODES[0]:
        with contextlib.suppress(Exception):
            mon.set_local_events(_FREEZE_TOOL[0], code, mon.events.PY_START if on else 0)


def _arm_stop(job: Any) -> None:
    if _freeze_tool() is None:
        return
    # The lock: a stop that fires while its events still go on would leave the later ones on.
    with _STOP_LOCK:
        if _STOP_TARGET[0] is None and not job._stop_sent:
            _STOP_CODES[0] = _stop_codes()
            _STOP_TARGET[0] = job
            _set_stop_events(True)


def _disarm_stop(job: Any) -> bool:
    with _STOP_LOCK:
        if _STOP_TARGET[0] is not job:
            return False
        _STOP_TARGET[0] = None
        _set_stop_events(False)
        return True


def _on_py_start(code: Any, offset: int) -> Any:
    ending = _STOP_TARGET[0]
    if ending is not None and _thread_ident() == ending._tid and code in _STOP_CODES[0]:
        # Once per job: the clean-up of the compile passes these calls too.
        ending._stop_sent = True
        if _disarm_stop(ending):
            raise _Closed()
    bg = _FREEZE_TARGET[0]
    if bg is None or _thread_ident() != bg._tid:
        return None
    bg._maybe_freeze()
    return None


def _frame_refusal(frame: Any) -> Optional[str]:
    name = frame.f_globals.get("__name__") or ""
    if name.partition(".")[0] in _FREEZE_DENY_ROOTS:
        return name
    for deny in _FREEZE_DENY_MODULES:
        if name == deny or name.startswith(deny + "."):
            return name
    if name.startswith(_STUDIO_ROOTS) and _holds_lock(frame):
        return f"{name}:{frame.f_code.co_name}"
    return None


def _freeze_refusal(
    frame: Any,
    memo: Optional[dict] = None,
    later: bool = False,
) -> Optional[str]:
    """None when the compile thread may park at frame, else why not; memo caches per-frame verdicts."""
    chain = []
    depth = 0
    run_code = BackgroundCompile._run.__code__
    roots = _FREEZE_INSIDE_LATER if later else _FREEZE_INSIDE
    refusal: Optional[str] = None
    inside = False
    f = frame
    while True:
        if f is None:
            refusal = "not the compile thread"
            break
        if depth >= _FREEZE_MAX_DEPTH:
            refusal = "stack depth"
            break
        if memo is not None:
            hit = memo.get(id(f))
            if hit is not None and hit[0] is f:
                refusal, inside = hit[1], hit[2]
                break
        if f.f_code is run_code:
            break
        chain.append(f)
        f = f.f_back
        depth += 1
    for g in reversed(chain):
        if refusal is None:
            refusal = (_blocks_compiled_calls(g) if later else None) or _frame_refusal(g)
        if not inside:
            inside = (g.f_globals.get("__name__") or "").startswith(roots)
        if memo is not None:
            memo[id(g)] = (g, refusal, inside)
    if refusal is None and not inside:
        return "outside the compile"
    return refusal


def _stack_summary(frame: Any, limit: int) -> str:
    where = []
    while frame is not None and len(where) < limit:
        where.append(f"{frame.f_globals.get('__name__', '?')}:{frame.f_code.co_name}")
        frame = frame.f_back
    return " < ".join(where)


def _freeze_safe(frame: Any) -> bool:
    return _freeze_refusal(frame) is None


class _CompileLockProxy:
    """dynamo's compile_lock, but a thread blocked on it thaws a frozen compile that would hold it forever."""

    _unsloth_bg_proxy = True

    def __init__(self, lock: Any) -> None:
        self._lock = lock

    def acquire(
        self,
        blocking: bool = True,
        timeout: float = -1,
    ) -> bool:
        if self._lock.acquire(False):
            return True
        if not blocking:
            return False
        deadline = None if timeout is None or timeout < 0 else time.perf_counter() + timeout
        with _WAITERS_LOCK:
            _LOCK_WAITERS[0] += 1
        try:
            while True:
                for bg in {
                    id(j): j for j in (_FROZEN_JOB[0], _FREEZE_TARGET[0]) if j is not None
                }.values():
                    bg._thaw_for_lock()
                if self._lock.acquire(True, 0.05):
                    return True
                if deadline is not None and time.perf_counter() >= deadline:
                    return False
        finally:
            with _WAITERS_LOCK:
                _LOCK_WAITERS[0] -= 1

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc: Any) -> None:
        self._lock.release()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lock, name)


# Threads blocked on dynamo's compile_lock: the compile thread never freezes holding it while one waits.
_LOCK_WAITERS: list = [0]
_WAITERS_LOCK = threading.Lock()
_COMPILE_LOCK: list = [None]


def _compile_lock_owned() -> bool:
    lock = _COMPILE_LOCK[0]
    if lock is None:
        return False
    try:
        return bool(lock._is_owned())
    except Exception:  # noqa: BLE001 - assume held: never freeze on it while a thread waits
        return True


def _install_compile_lock_proxy() -> bool:
    try:
        from torch._dynamo import convert_frame
    except Exception:  # noqa: BLE001
        return False
    lock = getattr(convert_frame, "compile_lock", None)
    if lock is None:
        return False
    if getattr(lock, "_unsloth_bg_proxy", False):
        _COMPILE_LOCK[0] = lock._lock
        return True
    try:
        _COMPILE_LOCK[0] = lock
        convert_frame.compile_lock = _CompileLockProxy(lock)
    except Exception:  # noqa: BLE001
        return False
    return True


def yield_point() -> None:
    """Call before a guarded compiled block runs: parks a background compile between block graphs on request."""
    bg = _ACTIVE.get()
    if bg is not None:
        bg._yield_point()


FLOAT_SEEDS_ENV = "UNSLOTH_DIFFUSION_BG_COMPILE_FLOAT_SEEDS"
FLOAT_SEEDS_FILE = "bg_compile_float_specializations.json"
_FLOAT_SEEDS_VERSION = 1
_SYMFLOAT_NAME = re.compile(r"^zf\d+$")


def float_seeds_enabled() -> bool:
    raw = (os.environ.get(FLOAT_SEEDS_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _tensorify_state() -> Any:
    """dynamo's set of SymFloat names to specialise on a (re)trace, or None on a torch without it."""
    try:
        from torch._dynamo.symbolic_convert import TensorifyState
    except Exception:  # noqa: BLE001 - older / newer torch: nothing to seed
        return None
    names = getattr(TensorifyState, "force_specializations", None)
    if not isinstance(names, set) or not callable(getattr(TensorifyState, "specialize", None)):
        return None
    return TensorifyState


def _code_digest(code: Any) -> str:
    """Nested code objects go by their own digest: their repr contains an address."""
    h = hashlib.sha256(code.co_code)
    for const in code.co_consts:
        if hasattr(const, "co_code"):
            h.update(_code_digest(const).encode("utf-8"))
        else:
            h.update(repr(const).encode("utf-8"))
    return h.hexdigest()


def _code_signature(module: Any) -> Optional[str]:
    try:
        import torch

        from .diffusion_block_graph import repeated_blocks

        parts = [str(torch.__version__), type(module).__qualname__]
        for cls in sorted({type(b) for b in repeated_blocks(module)}, key = lambda c: c.__qualname__):
            code = getattr(getattr(cls, "forward", None), "__code__", None)
            if code is None:
                return None
            name = getattr(code, "co_qualname", code.co_name)
            parts.append(f"{cls.__module__}.{cls.__qualname__}:{name}:{_code_digest(code)}")
        if len(parts) < 3:
            return None
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    except Exception:  # noqa: BLE001 - no signature, no seeds
        return None


def _modules_signature(modules: Any) -> Optional[str]:
    modules = list(modules) if isinstance(modules, (list, tuple)) else [modules]
    sigs = [_code_signature(m) for m in modules]
    if not sigs or any(s is None for s in sigs):
        return None
    return sigs[0] if len(sigs) == 1 else hashlib.sha256("|".join(sigs).encode("utf-8")).hexdigest()


def _read_float_seeds(path: Path, signature: str) -> set:
    try:
        data = json.loads(path.read_text(encoding = "utf-8"))
    except Exception:  # noqa: BLE001 - missing / torn file: learn again
        return set()
    if not isinstance(data, dict) or data.get("version") != _FLOAT_SEEDS_VERSION:
        return set()
    if data.get("signature") != signature:
        return set()
    names = data.get("names")
    if not isinstance(names, list):
        return set()
    return {n for n in names if isinstance(n, str) and _SYMFLOAT_NAME.match(n)}


def _write_float_seeds(path: Path, signature: str, names: set) -> bool:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        path.parent.mkdir(parents = True, exist_ok = True)
        tmp.write_text(
            json.dumps(
                {"version": _FLOAT_SEEDS_VERSION, "signature": signature, "names": sorted(names)},
                indent = 1,
            ),
            encoding = "utf-8",
        )
        os.replace(tmp, path)
        return True
    except Exception:  # noqa: BLE001 - bookkeeping for the next load only
        with contextlib.suppress(Exception):
            tmp.unlink()
        return False


FLOAT_SEED_DEFAULTS_ENV = "UNSLOTH_DIFFUSION_FLOAT_SEED_DEFAULTS"
# Only repeat blocks: never change one block's trace.
_LAYER_COUNT_KEYS = frozenset({"num_layers", "num_single_layers", "n_layers", "n_refiner_layers"})
# Recorded on CUDA (torch 2.13, diffusers 0.42.1); SymFloat ids hash the source name, not sizes.
_FLOAT_SEED_DEFAULTS: dict[str, str] = {
    # FLUX.2-klein-4B, FLUX.2-klein-base-4B
    "5dd2ab806177446849627b4464e399c23085a03960a47640163a005ead876c76": (
        "zf0 zf12 zf21 zf40 zf58 zf70 zf71 zf88 zf89 zf90 zf91"
    ),
    # FLUX.2-klein-9B, FLUX.2-klein-base-9B
    "ed77982ae6d06d727fa45f55b8a9b54d1cfefd714faf4c49661d0c40d45c25cf": (
        "zf0 zf12 zf21 zf40 zf58 zf70 zf71 zf88 zf89 zf90 zf91"
    ),
    # FLUX.2-dev
    "08155a26395df986bc2ebe6a03764b3853aea472ce7071d970a2b6d26e78128d": (
        "zf0 zf12 zf21 zf40 zf58 zf70 zf71 zf88 zf89 zf90 zf91"
    ),
    # FLUX.1-dev, FLUX.1-Krea-dev, FLUX.1-Kontext-dev
    "f9da488bd5a25610cba88496c39c38734d14c11e72e3f0688d40379c0995cdc7": (
        "zf7 zf9 zf12 zf21 zf22 zf40 zf65 zf70 zf71 zf79 zf88 zf90 zf92"
    ),
    # FLUX.1-schnell
    "b96ece9558717c01650c7eb9c9c4107bbc0d362cb67ac73edef2d20b96abfa80": (
        "zf7 zf9 zf12 zf21 zf22 zf40 zf65 zf70 zf71 zf79 zf88 zf90 zf92"
    ),
    # Qwen-Image, Qwen-Image-2512
    "117a3c53808c528a69646ef6779e6c14e0006d00b744ad2933141adb4dc3e100": (
        "zf14 zf17 zf21 zf28 zf35 zf51 zf63 zf71 zf72 zf88 zf90"
    ),
    # Z-Image-Turbo, Z-Image
    "dca7906be5a3ff641e546d2701df36ac68e154b101afcf9ed7b9c7834002611c": "zf5 zf28 zf34 zf60 zf61 zf88 zf93",
    # Wan2.1-T2V-1.3B-Diffusers
    "e167abbacdd33d070a5afb4db4fab562d48e6947d66516c81e5d82b6e4a33deb": (
        "zf12 zf13 zf14 zf30 zf34 zf50 zf54 zf63 zf75 zf88"
    ),
    # Wan2.2-T2V-A14B-Diffusers
    "1964c3258a9e85943eff4f23607798c2b87f1507cba02c4c2ec9426a56c41393": (
        "zf12 zf13 zf14 zf30 zf34 zf50 zf54 zf63 zf75 zf88"
    ),
    # Wan2.2-TI2V-5B-Diffusers
    "1bd1ee540edd9dcab8d689c2b48cfb729b19901aaee45bbf67a5b885e176d191": (
        "zf12 zf13 zf14 zf30 zf34 zf50 zf54 zf63 zf75 zf87"
    ),
}


def float_seed_defaults_enabled() -> bool:
    raw = (os.environ.get(FLOAT_SEED_DEFAULTS_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _source_digest(fn: Any) -> str:
    """Source digest (stable across Python builds), else bytecode."""
    import inspect

    fn = getattr(fn, "__func__", fn)
    try:
        return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()
    except Exception:  # noqa: BLE001 - no source (C ext / generated): bytecode, or nothing
        code = getattr(fn, "__code__", None)
        return _code_digest(code) if code is not None else f"<{type(fn).__qualname__}>"


def _callable_id(fn: Any) -> str:
    fn = getattr(fn, "__func__", fn)
    return f"{getattr(fn, '__module__', '')}.{getattr(fn, '__qualname__', type(fn).__qualname__)}"


def _traced_code(fn: Any) -> list:
    """Includes the module-level functions fn calls by name, so swapping either moves the key."""
    fn = getattr(fn, "__func__", fn)
    out = [f"{_callable_id(fn)}:{_source_digest(fn)}"]
    code = getattr(fn, "__code__", None)
    scope = getattr(fn, "__globals__", None) or {}
    for name in sorted(set(getattr(code, "co_names", ()) or ())):
        ref = scope.get(name)
        if callable(ref) and not isinstance(ref, type) and hasattr(ref, "__code__"):
            out.append(f"{name}={_callable_id(ref)}")
    return out


def _block_layout(block: Any) -> list:
    out = []
    for name, sub in block.named_modules():
        proc = getattr(sub, "processor", None)
        out.append(
            [
                name,
                _callable_id(type(sub)),
                _traced_code(type(sub).forward),
                []
                if proc is None
                else [_callable_id(type(proc))] + _traced_code(type(proc).__call__),
                "forward" in vars(sub),
            ]
        )
    return out


def _default_float_seed_key(module: Any) -> Optional[str]:
    try:
        import diffusers
        import torch

        from .diffusion_block_graph import repeated_blocks

        config = getattr(module, "config", None)
        if not isinstance(config, dict) or getattr(module, "peft_config", None):
            return None
        config = {
            k: v
            for k, v in config.items()
            if not str(k).startswith("_") and k not in _LAYER_COUNT_KEYS
        }
        first: dict = {}
        for block in repeated_blocks(module):
            first.setdefault(type(block), block)
        if not first:
            return None
        parts = [
            ".".join(str(torch.__version__).split("+", 1)[0].split(".")[:2]),
            str(diffusers.__version__),
            _callable_id(type(module)),
            json.dumps(config, sort_keys = True, default = str),
        ]
        for cls in sorted(first, key = _callable_id):
            parts.append(json.dumps(_block_layout(first[cls])))
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
    except Exception:  # noqa: BLE001 - no key, no defaults
        return None


def _default_float_seeds(modules: Any) -> set:
    if not float_seed_defaults_enabled() or not _FLOAT_SEED_DEFAULTS:
        return set()
    names: set = set()
    for module in list(modules) if isinstance(modules, (list, tuple)) else [modules]:
        names.update(_FLOAT_SEED_DEFAULTS.get(_default_float_seed_key(module) or "", "").split())
    return {n for n in names if _SYMFLOAT_NAME.match(n)}


def _seed_floats(modules: Any, seed_dir: Optional[Path]) -> tuple[Optional[tuple], int]:
    """Pre-seed the names this key learned, else the built-in ones; returns (keep state, names added)."""
    if seed_dir is None or not float_seeds_enabled():
        return None, 0
    try:
        state = _tensorify_state()
        signature = _modules_signature(modules)
        if state is None or signature is None:
            return None, 0
        path = Path(seed_dir) / FLOAT_SEEDS_FILE
        before = set(state.force_specializations)
        seeds = _read_float_seeds(path, signature)
        builtin = False
        if not seeds:
            seeds = _default_float_seeds(modules)
            builtin = bool(seeds)
        for name in sorted(seeds - before):
            state.specialize(name)
        return (state, path, signature, before, seeds, builtin), len(seeds - before)
    except Exception:  # noqa: BLE001 - no seeds: the compile restarts as before
        return None, 0


def _keep_floats(seeded: Optional[tuple]) -> int:
    if seeded is None:
        return 0
    state, path, signature, before, seeds, builtin = seeded
    try:
        names = {
            n for n in set(state.force_specializations) - before if _SYMFLOAT_NAME.match(str(n))
        }
        names |= seeds & set(state.force_specializations)
        if names and (names != seeds or builtin):
            _write_float_seeds(path, signature, names)
        return len(names - seeds)
    except Exception:  # noqa: BLE001 - bookkeeping only
        return 0


class InlineFloatSeeds:
    """Call seed at denoise entry and keep at decode entry, so only the denoiser's names are saved."""

    def __init__(
        self,
        modules: Any,
        seed_dir: Any,
        *,
        logger: Any = None,
    ) -> None:
        self.modules = list(modules) if isinstance(modules, (list, tuple)) else [modules]
        self.seed_dir = Path(seed_dir) if seed_dir else None
        self.logger = logger
        self.float_seeds = 0
        self.float_seeds_learned = 0
        self.float_seeds_builtin = False
        self.seeded = False
        self.kept = False
        self._seeds: Optional[tuple] = None

    def seed(self) -> int:
        if self.seeded:
            return 0
        self.seeded = True
        self._seeds, self.float_seeds = _seed_floats(self.modules, self.seed_dir)
        self.float_seeds_builtin = bool(self._seeds and self._seeds[5])
        if self.float_seeds and self.logger is not None:
            with contextlib.suppress(Exception):
                self.logger.info(
                    "diffusion.float_seeds: %d %sfloat specialisation(s) pre-seeded for the %s compile",
                    self.float_seeds,
                    "built-in " if self.float_seeds_builtin else "",
                    "/".join(type(m).__name__ for m in self.modules),
                )
        return self.float_seeds

    def keep(self) -> None:
        if not self.seeded or self.kept:
            return
        self.kept = True
        self.float_seeds_learned = _keep_floats(self._seeds)
        self._seeds = None
        self.modules = []

    def done(self) -> bool:
        return self.kept

    def describe(self) -> dict:
        return {"float_seeds": self.float_seeds, "float_seeds_learned": self.float_seeds_learned}


def float_seed_dits(pipe: Any) -> list:
    try:
        from .diffusion_speed import _guarded_dits

        dits = []
        for dit in _guarded_dits(pipe):
            kwargs = getattr(dit, "_unsloth_regional_compile_kwargs", None)
            if isinstance(kwargs, dict) and kwargs.get("dynamic") is True:
                dits.append(dit)
        return dits
    except Exception:  # noqa: BLE001 - no seeds, main's compile
        return []


@contextlib.contextmanager
def seed_before_first_forward(float_seeds: Any):
    """Also seeds at the first DiT forward, for a loop that opens no progress bar."""
    handles = []

    def _pre(*_args: Any) -> None:
        float_seeds.seed()

    try:
        for module in list(getattr(float_seeds, "modules", None) or ()):
            with contextlib.suppress(Exception):
                handles.append(module.register_forward_pre_hook(_pre))
        yield
    finally:
        for handle in handles:
            with contextlib.suppress(Exception):
                handle.remove()


def load_time_enabled() -> bool:
    """Opt-in: render 1 eager and render 2 compiled would break "same seed twice repeats"."""
    raw = (os.environ.get(_ENV) or "").strip().lower()
    return raw in ("1", "true", "yes", "on", "all")


def eager_forced() -> bool:
    """True inside a generation that must not touch the compiled callable (its compile is still in flight)."""
    return _FORCE_EAGER.get()


def capture_suppressed() -> bool:
    """True on the background compile thread: run compiled, never record a CUDA graph."""
    return _NO_CAPTURE.get()


@contextlib.contextmanager
def no_capture():
    """No CUDA graph in two-card splits: a recording waits out the other thread's hold."""
    token = _NO_CAPTURE.set(True)
    try:
        yield
    finally:
        _NO_CAPTURE.reset(token)


@contextlib.contextmanager
def no_record():
    token = _NO_RECORD.set(True)
    try:
        yield
    finally:
        _NO_RECORD.reset(token)


def auxiliary() -> bool:
    return _AUXILIARY.get()


@contextlib.contextmanager
def auxiliary_pass():
    """Detailer crops: eager, uncaptured; per-box sizes recompile and exhaust the graph cap."""
    tokens = (_AUXILIARY.set(True), _NO_RECORD.set(True), _FORCE_EAGER.set(True))
    try:
        yield
    finally:
        _FORCE_EAGER.reset(tokens[2])
        _NO_RECORD.reset(tokens[1])
        _AUXILIARY.reset(tokens[0])


def gate_compiled_eager(modules: Any) -> Callable[[], None]:
    """Without this gate, force_eager misses the compiled U-Net that graph wrappers still call."""
    installed: list = []
    for module in modules or ():
        inner = getattr(module, "_compiled_call_impl", None)
        if inner is None:
            continue
        eager = getattr(module, "_call_impl", None)
        if eager is None:
            continue

        def gate(
            *args: Any,
            _inner: Any = inner,
            _eager: Any = eager,
            **kwargs: Any,
        ) -> Any:
            if _FORCE_EAGER.get():
                return _eager(*args, **kwargs)
            return _inner(*args, **kwargs)

        try:
            module._compiled_call_impl = gate
        except Exception:  # noqa: BLE001 - not a settable module
            continue
        installed.append((module, gate, inner))

    def restore() -> None:
        for module, gate, inner in installed:
            try:
                if getattr(module, "_compiled_call_impl", None) is gate:
                    module._compiled_call_impl = inner
            except Exception:  # noqa: BLE001
                pass
        installed.clear()

    return restore


@contextlib.contextmanager
def force_eager(on: bool = True):
    token = _FORCE_EAGER.set(bool(on))
    try:
        yield
    finally:
        _FORCE_EAGER.reset(token)


NEW_SIZES_ENV = "UNSLOTH_DIFFUSION_UNET_COMPILE_NEW_SIZES"


def size_key(args: tuple, kwargs: dict) -> tuple:
    named = dict(zip(("sample", "timestep", "encoder_hidden_states"), args))
    named.update(kwargs)
    return tuple(
        tuple(getattr(named.get(name), "shape", ())) for name in ("sample", "encoder_hidden_states")
    )


_SIZE_PICTURES = 3
# SDXL adds 13 versions of one block per size; past 256 of them the whole model drops to eager.
_MAX_SIZES = 16


class PictureSizes:
    """A new picture size runs uncompiled at once, compiles later while no render runs, and no render waits."""

    def __init__(
        self,
        module: Any,
        first: Any = None,
        logger: Any = None,
        seed_dir: Any = None,
        resident: bool = True,
    ) -> None:
        self.module = module
        self.logger = logger
        self.seed_dir = seed_dir
        # Under offload a compile keeps the denoiser on the card: the next render would wait for it.
        self.resident = resident
        self._job = first
        self._compiled: set = set()
        self._given_up: set = set()
        self._pictures: dict = {}
        self._told = False

    def _collect(self) -> None:
        job = self._job
        if job is None or job.pending():
            return
        self._job = None
        if job.state == "done":
            self._compiled |= job.sizes
        else:
            self._given_up |= job.sizes

    def compiles(
        self,
        key: tuple,
        learns: bool = False,
    ) -> bool:
        self._collect()
        if (learns and self._room()) or not self._compiled:
            self._compiled.add(key)
        return key in self._compiled

    def _room(self) -> bool:
        waiting = len(self._job.samples) if self._job is not None else 0
        # A failed compile may have left versions behind.
        return len(self._compiled) + len(self._given_up) + waiting < _MAX_SIZES

    def due(self, key: tuple) -> bool:
        if not self.resident or key in self._given_up:
            return False
        if self._job is not None and self._job.state != "recording":
            return False
        return self._room() and self._pictures.get(key, 0) + 1 >= _SIZE_PICTURES

    def record(self, key: tuple, args: tuple, kwargs: dict) -> None:
        if self._job is None:
            self._job = BackgroundCompile(self.module, logger = self.logger, seed_dir = self.seed_dir)
            self._job.later = True
        # Hires fix keeps its refine pass out of the first compile only.
        token = _NO_RECORD.set(False)
        try:
            self._job._record(self.module, args, kwargs)
        finally:
            _NO_RECORD.reset(token)
        if self._job.state == "failed":
            self._job = None
            self._given_up.add(key)

    def drawn(self, keys: Any) -> Any:
        for key in keys:
            self._pictures[key] = self._pictures.get(key, 0) + 1
        job = self._job
        return job if job is not None and job.state == "recording" and job.samples else None

    def render(self, learns: bool = False) -> "_SizeRender":
        return _SizeRender(self, learns)


class _SizeRender:
    def __init__(self, sizes: PictureSizes, learns: bool) -> None:
        self.sizes = sizes
        self.learns = learns
        self._eager: dict = {}
        self._token = _FORCE_EAGER.set(_FORCE_EAGER.get())
        self._handle = sizes.module.register_forward_pre_hook(self._before, with_kwargs = True)

    @property
    def eager(self) -> bool:
        return any(self._eager.values())

    def _before(self, _module: Any, args: tuple, kwargs: dict) -> None:
        sizes, key = self.sizes, size_key(args, kwargs)
        # Once per render: a compile that ends beside it must not switch its later steps.
        eager = self._eager.get(key)
        first_call = eager is None
        if first_call:
            eager = self._eager[key] = not sizes.compiles(key, self.learns)
        _FORCE_EAGER.set(eager)
        if not eager or not first_call:
            return
        if sizes.due(key):
            sizes.record(key, args, kwargs)
        if not sizes._told and sizes.logger is not None:
            sizes._told = True
            sizes.logger.info(
                "diffusion.speed: this picture size is not compiled yet, so it runs uncompiled instead of waiting; "
                "from its picture %d on it compiles while no picture is made (%s=1 compiles inside the picture)",
                _SIZE_PICTURES,
                NEW_SIZES_ENV,
            )

    def finished(self) -> Any:
        return self.sizes.drawn([key for key, eager in self._eager.items() if eager])

    def close(self) -> None:
        self._handle.remove()
        _FORCE_EAGER.reset(self._token)


def picture_sizes(
    module: Any,
    first: Any,
    backend: Any,
    logger: Any = None,
    *,
    seed_dir: Any = None,
    resident: bool = True,
) -> Any:
    raw = (os.environ.get(NEW_SIZES_ENV) or "").strip().lower()
    # No first job: background compiles are off, or this load (quantised, step cache) compiles inline.
    if raw in ("1", "true", "yes", "on") or backend != "cuda" or first is None:
        return None
    if not getattr(module, "_unsloth_bg_yield", False):
        return None
    return PictureSizes(module, first, logger, seed_dir, resident)


def recording(module: Any) -> bool:
    """Callers that reshape compiled calls must reshape a recording one too, or its graph is never run."""
    if not eager_forced() or _NO_RECORD.get():
        return False
    for hook in tuple((getattr(module, "_forward_pre_hooks", None) or {}).values()):
        owner = getattr(hook, "__self__", None)
        if (
            isinstance(owner, BackgroundCompile)
            and owner.module is module
            and owner.wants_samples()
        ):
            return True
    return False


def _cuda_graph_helpers() -> tuple[Callable, Callable, Callable]:
    from .diffusion_cuda_graph import graph_key
    return _flatten_sample, _rebuild_sample, graph_key


# Plain state objects in a call are recorded as fresh instances of cloned tensors.
OBJECTS_ENV = "UNSLOTH_DIFFUSION_BG_COMPILE_OBJECTS"
_OBJECT_DEPTH = 3
# A call holding a larger state object keeps compiling on the render.
_OBJECT_MAX_BYTES = 1 << 30


def _objects_enabled() -> bool:
    raw = (os.environ.get(OBJECTS_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _plain_state(obj: Any) -> Optional[dict]:
    import torch

    if isinstance(obj, (torch.nn.Module, torch.Tensor, type)) or callable(obj):
        return None
    cls = type(obj)
    if str(cls.__module__).split(".")[0] in ("builtins", "torch") or hasattr(cls, "__slots__"):
        return None
    state = getattr(obj, "__dict__", None)
    return state if isinstance(state, dict) else None


def _flatten_sample(
    obj: Any,
    out: list,
    depth: int = 0,
    budget: Optional[list] = None,
) -> tuple:
    import torch

    if budget is None:
        budget = [0]
    if torch.is_tensor(obj):
        out.append(obj)
        return ("t", len(out) - 1)
    if isinstance(obj, (list, tuple)):
        return ("l", isinstance(obj, tuple), [_flatten_sample(o, out, depth, budget) for o in obj])
    if isinstance(obj, dict):
        return ("d", [(k, _flatten_sample(v, out, depth, budget)) for k, v in obj.items()])
    if isinstance(obj, (int, float, bool, str, bytes)) or obj is None:
        return ("v", obj)
    state = _plain_state(obj) if _objects_enabled() and depth < _OBJECT_DEPTH else None
    if state is None:
        raise TypeError(f"cannot make a static buffer for a {type(obj).__name__} in the call tree")
    first = len(out)
    spec = (
        "o",
        type(obj),
        [(k, _flatten_sample(v, out, depth + 1, budget)) for k, v in state.items()],
    )
    held = budget[1] if len(budget) > 1 else None
    if held is not None:
        held.update(range(first, len(out)))
    if depth == 0:
        # The outermost slice holds every nested tensor: charging each level would count a tensor twice.
        budget[0] += sum(t.numel() * t.element_size() for t in out[first:])
    if budget[0] > _OBJECT_MAX_BYTES:
        raise TypeError(
            f"{type(obj).__name__} holds {budget[0] >> 20} MiB, above the {_OBJECT_MAX_BYTES >> 20} MiB a sample copies"
        )
    return spec


def _rebuild_sample(spec: tuple, tensors: list) -> Any:
    kind = spec[0]
    if kind == "t":
        return tensors[spec[1]]
    if kind == "l":
        values = [_rebuild_sample(s, tensors) for s in spec[2]]
        return tuple(values) if spec[1] else values
    if kind == "d":
        return {k: _rebuild_sample(s, tensors) for k, s in spec[1]}
    if kind == "o":
        obj = object.__new__(spec[1])
        for k, s in spec[2]:
            obj.__dict__[k] = _rebuild_sample(s, tensors)
        return obj
    return spec[1]


def _capture_armed(module: Any) -> bool:
    """Whether a live CUDA-graph wrapper sits on module: forward slot for a DiT, compiled slot for a U-Net."""
    try:
        from .diffusion_cuda_graph import GraphedForward, _outer_layer
    except Exception:  # noqa: BLE001
        return False
    candidates = [getattr(module, "_compiled_call_impl", None), module.__dict__.get("forward")]
    gate = candidates[0]
    pair = getattr(gate, "_unsloth_bg_inner", None)
    if pair is not None:
        candidates.append(pair)
    try:
        outer = _outer_layer(module)
        if outer is not None:
            candidates.append(getattr(outer, "inner", None))
            # A static skip fronting a whole-compiled U-Net holds its graphed compiled call.
            candidates.append(getattr(outer, "compiled_call", None))
    except Exception:  # noqa: BLE001
        pass
    return any(
        isinstance(c, GraphedForward) and c.enabled and not c.poisoned and not c.bypassed
        for c in candidates
    )


_STANCE_POLL_S = 0.05
_STANCE_RETRIES = 3


def _stance_mark() -> tuple:
    """(process_stance entries so far, whether one is held now)."""
    try:
        from .diffusion_batch_race import stance_mark
        return stance_mark()
    except Exception:  # noqa: BLE001
        return (0, False)


# Every armed denoiser: a process-wide set_stance must stay off while any of them compiles.
_INSTANCES: "weakref.WeakSet[BackgroundCompile]" = weakref.WeakSet()
# A WeakSet iterates in Python, so an unlocked add from a load raises mid-scan.
_INSTANCES_LOCK = threading.Lock()


def any_compiling() -> bool:
    with _INSTANCES_LOCK:
        armed = list(_INSTANCES)
    for bg in armed:
        try:
            if getattr(bg, "stopped_while_held", False) and bg._pause_depth:
                continue
            if bg.compiling():
                return True
        except Exception:  # noqa: BLE001 - unknown: today's call
            continue
    return False


class BackgroundCompile:
    """One armed denoiser: records eager inputs, then compiles from them on a daemon thread."""

    def __init__(
        self,
        module: Any,
        *,
        logger: Any = None,
        max_samples: int = _MAX_SAMPLES,
        seed_dir: Any = None,
    ) -> None:
        self.module = module
        self.logger = logger
        self.seed_dir = Path(seed_dir) if seed_dir else None
        self.float_seeds = 0
        self.float_seeds_learned = 0
        self.max_samples = int(max_samples)
        self.samples: list[tuple] = []
        self._keys: set = set()
        self._handle: Any = None
        self._gate: Optional[tuple] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._stop_sent = False
        # Ended early for a LoRA: the caller arms a new compile once no LoRA is on.
        self.stopped = False
        # recording -> compiling -> done | failed
        self.state = "recording"
        self.error: Optional[str] = None
        self.compile_s: Optional[float] = None
        self.eager_generations = 0
        self.sizes: set = set()
        self._cv = threading.Condition(threading.Lock())
        self._pause_depth = 0
        self._parked = False
        # Bumped when the last pause is released: a parked thread leaves on it even if a new pause is held.
        self._release_epoch = 0
        self.pauses = 0
        self.paused_s = 0.0
        self.yield_points = 0
        # _owe_graph: one graph per resume, so back-to-back renders cannot starve the compile.
        self.graph_s: Optional[float] = None
        self._last_yield: Optional[float] = None
        self._owe_graph = False
        # Idle-only: a pause stops the compile; it resumes idle_grace_seconds() after the last render.
        self.idle = idle_only_enabled()
        # A render that meets this compile waits for its end instead of pausing it.
        self.waits = False
        # A further size of a compiled load: renders neither wait for it nor turn eager.
        self.later = False
        self._module_hooks = 0
        self._idle_grace_s = idle_grace_seconds()
        self._release_at = 0.0
        self.held_s = 0.0
        self._held_from: Optional[float] = None
        # A render starting later than this left the compile idle time: not back to back.
        self._gap_at = float("inf")
        self._tid: Optional[int] = None
        self._freeze_ok = False
        self._frozen = False
        self._thaw = False
        self.freezes = 0
        self.pause_wait_s = 0.0
        self.thaws = 0
        self._thaw_where: Optional[str] = None
        self._refusals: dict = {}
        # frame verdicts for _freeze_refusal; holds frames, so cleared on every resume
        self._frame_memo: dict = {}
        self._freezes_at_pause = 0
        self._pause_t0 = 0.0
        self._stopped_after: Optional[float] = None
        self._stopped_how = ""
        # A frozen compile holds dynamo's compile_lock: freeze only once the proxy that thaws it is in place.
        self._lock_proxy = False
        with _INSTANCES_LOCK:
            _INSTANCES.add(self)

    def yields(self) -> bool:
        return bool(getattr(self.module, "_unsloth_bg_yield", False)) and yield_enabled()

    def stoppable(self) -> bool:
        return self.yields() or (self.idle and freeze_enabled())

    def _boundary(self) -> None:
        if not self.idle:
            return
        if self._pause_depth or time.perf_counter() < self._release_at:
            self._park(frozen = False)
        if self._closed.is_set():
            raise _Closed()

    def pause(
        self,
        cancel: Any = None,
        budget_s: float = 0.0,
        poll_s: float = 0.05,
        freeze: bool = False,
    ) -> tuple[float, bool]:
        """Returns (seconds waited, paused); when paused is True the caller MUST resume()."""
        t0 = time.perf_counter()
        thread = self._thread
        if thread is None or thread is threading.current_thread() or not thread.is_alive():
            return 0.0, False
        if self.idle:
            return self._pause_now(thread, cancel, freeze, t0), True
        # Ask one graph_s early: the pause lands after the block graph in flight.
        budget = max(0.0, float(budget_s or 0.0))
        lead = self.graph_s if self.graph_s is not None else budget
        deadline = t0 + (0.0 if self._pause_depth else max(0.0, budget - lead))
        while thread.is_alive() and not (cancel is not None and cancel.is_set()):
            left = deadline - time.perf_counter()
            if left <= 0:
                break
            thread.join(min(poll_s * 5, left))
        if not thread.is_alive():
            return time.perf_counter() - t0, False
        with self._cv:
            self._pause_depth += 1
            self.pauses += 1
            self._cv.notify_all()
            while thread.is_alive() and not self._parked:
                if cancel is not None and cancel.is_set():
                    break
                self._cv.wait(poll_s)
        return time.perf_counter() - t0, True

    def _pause_now(self, thread: Any, cancel: Any, freeze: bool, t0: float) -> float:
        with self._cv:
            self._pause_depth += 1
            self.pauses += 1
            nested = self._pause_depth > 1
            if not nested:
                self._freeze_ok = (
                    bool(freeze) and self._lock_proxy and self._tid is not None and freeze_enabled()
                )
                self._freezes_at_pause = self.freezes
                self._refusals = {}
                self._pause_t0 = t0
                if t0 >= self._gap_at:
                    self.held_s = 0.0
                self._held_from = t0 if self._parked else None
                self._stopped_after = None
                if self._freeze_ok and not self._parked:
                    _FREEZE_TARGET[0] = self
                    _set_freeze_events(True)
            self._cv.notify_all()
            if not nested:
                # A compile blocked without the GIL costs the render nothing; if it may not be frozen, wait until it parks.
                last = _innermost(thread.ident)
                quiet_since = time.perf_counter()
                while thread.is_alive() and not self._parked:
                    if cancel is not None and cancel.is_set():
                        break
                    self._cv.wait(_FREEZE_POLL_S)
                    now = time.perf_counter()
                    here = _innermost(thread.ident)
                    if here != last:
                        last, quiet_since = here, now
                    elif (
                        self._freeze_ok
                        and now - quiet_since >= _FREEZE_QUIET_S
                        and not self._blocks_pictures(thread.ident)
                    ):
                        break
        waited = time.perf_counter() - t0
        self.pause_wait_s += waited
        return waited

    def resume(self) -> None:
        with self._cv:
            self._pause_depth = max(0, self._pause_depth - 1)
            if not self._pause_depth:
                self._release_epoch += 1
                if self.idle:
                    self._count_held(time.perf_counter())
                    self._frame_memo = {}
                    self._release_at = self._gap_at = time.perf_counter() + self._idle_grace_s
                    if (
                        self._freeze_ok
                        and self.freezes == self._freezes_at_pause
                        and not self._parked
                    ):
                        self._log_unfrozen()
                    elif self.logger is not None and (self._stopped_after or 0.0) > 0.1:
                        self.logger.info(
                            "diffusion.bg_compile: the compile stopped %.2f s into the render (%s); refusals %s",
                            self._stopped_after,
                            self._stopped_how,
                            sorted(self._refusals.items(), key = lambda kv: -kv[1])[:6],
                        )
                    if self._thaw_where is not None and self.logger is not None:
                        self.logger.info(
                            "diffusion.bg_compile: a render needed dynamo's compile lock while the compile held it "
                            "(%d thaw(s)); first from %s",
                            self.thaws,
                            self._thaw_where,
                        )
                        self._thaw_where = None
                    self._thaw = False
                    if not self._frozen:
                        # never stopped: leave no event on for later renders
                        self._disarm_freeze()
                else:
                    # the next pause() waits for a fresh park, after the block graph this release owes
                    self._parked = False
            self._cv.notify_all()

    def starved(self, warm: bool = False) -> bool:
        if self.later or not self.idle or self.held_s < starved_limit_seconds(self.yields(), warm):
            return False
        # Under a held pause or stance the compile cannot run: waiting for it could hang.
        return (
            time.perf_counter() < self._gap_at and not self._pause_depth and not _stance_mark()[1]
        )

    def finish(self, cancel: Any = None) -> float:
        with self._cv:
            if not self._pause_depth:
                self._release_at = 0.0
            self._cv.notify_all()
        waited = self.wait(cancel)
        # A cancelled wait is no idle time: the next back-to-back render waits for the rest.
        self._gap_at = time.perf_counter() + self._idle_grace_s
        return waited

    def _count_held(self, now: float) -> None:
        if self._held_from is not None:
            self.held_s += now - self._held_from
            self._held_from = None

    def _log_unfrozen(self) -> None:
        if self.logger is None:
            return
        try:
            frame = sys._current_frames().get(self._tid)
            where = []
            while frame is not None and len(where) < 12:
                where.append(f"{frame.f_globals.get('__name__', '?')}:{frame.f_code.co_name}")
                frame = frame.f_back
            top = sorted(self._refusals.items(), key = lambda kv: -kv[1])[:6]
            others = []
            names = {t.ident: t.name for t in threading.enumerate()}
            for ident, f in sys._current_frames().items():
                if ident in (self._tid, _thread_ident()):
                    continue
                chain = []
                while f is not None and len(chain) < 40:
                    chain.append(f"{f.f_globals.get('__name__', '?')}:{f.f_code.co_name}")
                    f = f.f_back
                if any(c.startswith(_FREEZE_INSIDE) for c in chain):
                    others.append(f"[{names.get(ident, ident)}] " + " < ".join(chain[:8]))
            self.logger.info(
                "diffusion.bg_compile: the compile did not stop during this render (thawed %d, refusals %s); at %s; "
                "other compile threads: %s",
                self.thaws,
                top,
                " < ".join(where),
                " || ".join(others) or "none",
            )
        except Exception:  # noqa: BLE001 - diagnostic only
            pass

    def _disarm_freeze(self) -> None:
        if _FREEZE_TARGET[0] is self:
            _set_freeze_events(False)
            _FREEZE_TARGET[0] = None

    def _thaw_for_lock(self) -> None:
        """Another thread waits on dynamo's compile_lock: a compile frozen holding it must run on to release it."""
        if _thread_ident() == self._tid:
            return
        with self._cv:
            if self._frozen and not self._thaw:
                self.thaws += 1
                if self._thaw_where is None:
                    self._thaw_where = _stack_summary(sys._getframe(2), 14)
                self._thaw = True
                if self._pause_depth and self._freeze_ok:
                    _FREEZE_TARGET[0] = self
                    _set_freeze_events(True)
                self._cv.notify_all()

    def _blocks_pictures(self, ident: Optional[int]) -> bool:
        if not self.later:
            return False
        if _global_module_hooks() > self._module_hooks:
            return True
        frame = sys._current_frames().get(ident)
        while frame is not None:
            if _blocks_compiled_calls(frame):
                return True
            frame = frame.f_back
        return False

    def _maybe_freeze(self) -> None:
        if not self._pause_depth or self._parked or self._closed.is_set() or not self._freeze_ok:
            return
        if _LOCK_WAITERS[0] and _compile_lock_owned():
            return  # a thread waits on compile_lock: finish the frame that holds it first
        self._thaw = False
        frame = sys._getframe(2)  # _maybe_freeze <- _on_py_start <- the function that just started
        memo = self._frame_memo
        if len(memo) > 200_000:
            memo.clear()
        if self.later and _global_module_hooks() > self._module_hooks:
            why: Optional[str] = "a hook on every module"
        else:
            why = _freeze_refusal(frame, memo, self.later)
        if why is not None:
            self._refusals[why] = self._refusals.get(why, 0) + 1
            return
        self._park(frozen = True)

    def _park(self, frozen: bool) -> None:
        now = time.perf_counter()
        with self._cv:
            if not self._pause_depth and now >= self._release_at:
                return
            if frozen:
                self._frozen = True
                self.freezes += 1
                _FROZEN_JOB[0] = self
                self._disarm_freeze()
            self._parked = True
            if self._pause_depth and self._held_from is None:
                self._held_from = now
            if self._pause_depth and self._stopped_after is None:
                self._stopped_after = now - self._pause_t0
                self._stopped_how = "frozen" if frozen else "block boundary"
            self._cv.notify_all()
            try:
                while not self._closed.is_set() and not (frozen and self._thaw):
                    if self._pause_depth:
                        self._cv.wait(0.5)
                        continue
                    left = self._release_at - time.perf_counter()
                    if left <= 0:
                        break
                    self._cv.wait(left)
            finally:
                self._parked = False
                self._frozen = False
                if _FROZEN_JOB[0] is self:
                    _FROZEN_JOB[0] = None
                if not frozen:
                    self._thaw = False
                end = time.perf_counter()
                self._count_held(end)  # a thaw or close under a held pause
                self.paused_s += end - now
                self._last_yield = end

    def _yield_point(self) -> None:
        if self._closed.is_set():
            raise _Closed()
        if not self.yields():
            return  # a transformer never parks between its blocks, it is frozen instead
        self.yield_points += 1
        now = time.perf_counter()
        if self._last_yield is not None and now - self._last_yield > _GRAPH_SEGMENT_S:
            seg = now - self._last_yield
            self.graph_s = seg if self.graph_s is None else 0.5 * (self.graph_s + seg)
            self._owe_graph = False
        self._last_yield = now
        if self.idle:
            if self._pause_depth or time.perf_counter() < self._release_at:
                self._park(frozen = False)
                if self._closed.is_set():
                    raise _Closed()
            return
        if not self._pause_depth or self._owe_graph:
            return
        with self._cv:
            if not self._pause_depth:
                return
            self._parked = True
            self._cv.notify_all()
            epoch = self._release_epoch
            try:
                while self._release_epoch == epoch and not self._closed.is_set():
                    self._cv.wait(0.5)
            finally:
                self._parked = False
                end = time.perf_counter()
                self.paused_s += end - now
                self._last_yield = end
                self._owe_graph = True
        if self._closed.is_set():
            raise _Closed()

    def install(self) -> bool:
        try:
            self._install_gate()
            self._handle = self.module.register_forward_pre_hook(self._record, with_kwargs = True)
            return True
        except Exception as exc:  # noqa: BLE001 - no hook, no background compile
            self._finish("failed", f"pre-hook: {type(exc).__name__}: {exc}")
            self._remove_gate()
            return False

    def _install_gate(self) -> None:
        inner = getattr(self.module, "_compiled_call_impl", None)
        if inner is None:
            return
        eager = self.module._call_impl

        def gate(*args: Any, **kwargs: Any) -> Any:
            if _FORCE_EAGER.get():
                return eager(*args, **kwargs)
            return inner(*args, **kwargs)

        gate._unsloth_bg_gate = True  # type: ignore[attr-defined]
        gate._unsloth_bg_inner = inner  # type: ignore[attr-defined]
        self.module._compiled_call_impl = gate
        self._gate = (gate, inner)

    def _remove_gate(self) -> None:
        pair, self._gate = self._gate, None
        if pair is None or self.module is None:
            return
        gate, inner = pair
        try:
            if getattr(self.module, "_compiled_call_impl", None) is gate:
                self.module._compiled_call_impl = inner
        except Exception:  # noqa: BLE001
            pass

    def _record(self, module: Any, args: tuple, kwargs: dict) -> None:
        if (
            not eager_forced()
            or _NO_RECORD.get()
            or len(self.samples) >= self.max_samples
            or self.state != "recording"
        ):
            return None
        try:
            import torch

            _flatten, _rebuild, graph_key = _cuda_graph_helpers()
            key = graph_key((args, kwargs))
            if key in self._keys:
                return None
            live: list = []
            held: set = set()
            spec = _flatten((args, kwargs), live, 0, [0, held])
            if _capture_armed(module):
                # Dynamo guards on inference-ness: only tensors inside a state object keep the one they arrived with.
                clones = []
                for index, t in enumerate(live):
                    with torch.inference_mode(index in held and t.is_inference()):
                        clones.append(torch.empty_like(t))
                for dst, src in zip(clones, live):
                    dst.copy_(src)
            else:
                clones = [t.detach().clone() for t in live]
            self._keys.add(key)
            self.sizes.add(size_key(args, kwargs))
            self.samples.append(
                (
                    spec,
                    clones,
                    bool(torch.is_inference_mode_enabled()),
                    bool(torch.is_grad_enabled()),
                    torch.cuda.current_device() if torch.cuda.is_available() else None,
                )
            )
        except Exception as exc:  # noqa: BLE001 - an uncloneable tree just means no background compile
            self.state = "failed"
            self.error = f"record: {type(exc).__name__}: {exc}"
            # Not _finish: removing the running hook mid-dispatch would mutate the dict torch iterates.
            self.samples = []
            if self.logger is not None:
                self.logger.info(
                    "diffusion.bg_compile: %s cannot be recorded (%s); the next render compiles inline",
                    type(module).__name__,
                    self.error,
                )
        return None

    def wants_samples(self) -> bool:
        return (
            self.state == "recording"
            and len(self.samples) < self.max_samples
            and self._handle is not None
        )

    def _remove_hook(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass

    def pending(self) -> bool:
        return self.state in ("recording", "compiling")

    def note_eager_generation(self) -> None:
        self.eager_generations += 1

    def compiling(self) -> bool:
        thread = self._thread
        return self.state == "compiling" and thread is not None and thread.is_alive()

    def wait(
        self,
        cancel: Any = None,
        poll_s: float = 0.25,
    ) -> float:
        t0 = time.perf_counter()
        thread = self._thread
        if thread is None or thread is threading.current_thread():
            return 0.0
        while thread.is_alive():
            if cancel is not None and cancel.is_set():
                break
            thread.join(poll_s)
        return time.perf_counter() - t0

    def stop(self, cancel: Any = None) -> float:
        self.stopped = True
        self._end_early()
        waited = self.wait(cancel)
        self._ended()
        return waited

    def _end_early(self) -> None:
        self._closed.set()
        if self.compiling():
            _arm_stop(self)
        with self._cv:
            self._cv.notify_all()

    def _ended(self) -> None:
        if not self.compiling():
            _disarm_stop(self)  # the compile had ended before the events were on

    def kick(self) -> bool:
        with self._lock:
            if self.state == "compiling":
                return True
            if self.state != "recording":
                self._remove_hook()
                return False
            if not self.samples:
                # The generation never reached the denoiser (cancelled / failed early): keep recording.
                return False
            # Before the thread starts: the compiled trace must not contain the hook.
            self._remove_hook()
            self.state = "compiling"
            self._module_hooks = _global_module_hooks()
            if self.idle:
                self._release_at = time.perf_counter() + self._idle_grace_s
                self._lock_proxy = (
                    self.stoppable() and freeze_enabled() and _install_compile_lock_proxy()
                )
            # Before the thread starts: its first fx trace would patch nn.Module under a concurrent render.
            warm_fx_interpreter_shim(self.logger)
            # Before the thread starts, so its compile session is counted
            install_thread_compiling()
            self._thread = threading.Thread(
                target = self._run, name = "unsloth-diffusion-bg-compile", daemon = True
            )
            self._thread.start()
            return True

    def abandon(self, reason: str) -> bool:
        """Give up while still recording; False once a compile started or ended."""
        with self._lock:
            if self.state != "recording":
                return False
            self._finish("failed", reason)
            return True

    def _finish(
        self,
        state: str,
        error: Optional[str] = None,
    ) -> None:
        self.state = state
        self.error = error
        self.samples = []
        self._remove_hook()

    def _run(self) -> None:
        t0 = time.perf_counter()
        token = _NO_CAPTURE.set(True)
        _ACTIVE.set(self)
        self._tid = threading.get_ident()
        try:
            import torch

            from . import diffusion_compile_config
            from .rocm_card_room import card_room

            # torch 2.12+ keeps compile config per context: a fresh thread would miss the recorded knobs.
            diffusion_compile_config.apply()
            seeds = self._seed_floats()
            _flatten, _rebuild, graph_key = _cuda_graph_helpers()
            try:
                for spec, clones, inference, grad, device in list(self.samples):
                    self._boundary()
                    if self._closed.is_set():
                        self._finish("failed", "closed before the compile finished")
                        return
                    if device is not None:
                        torch.cuda.set_device(device)
                    args, kwargs = _rebuild(spec, clones)
                    # Past the gate: a frame of this module on the stack refuses every freeze.
                    call = self._gate[1] if self._gate is not None else self.module
                    # Inline, as the freeze refuses helper frames; a call that overlaps a stance ran eager and is redone.
                    for _attempt in range(_STANCE_RETRIES):
                        self._wait_out_stance()
                        before = _stance_mark()
                        mode = torch.inference_mode() if inference else torch.set_grad_enabled(grad)
                        with card_room(device, logger = self.logger), mode:
                            try:
                                call(*args, **kwargs)
                            except _Closed:
                                self._leave_ended_forward(args, kwargs)
                                raise
                        after = _stance_mark()
                        # a stance taken after the wait and dropped during the call still ran it eager
                        if not before[1] and not after[1] and after[0] == before[0]:
                            break
                    else:
                        raise RuntimeError(
                            "a torch.compile stance overlapped every compile attempt"
                        )
                    if torch.cuda.is_available():
                        from .diffusion_cuda_graph import synchronize_outside_capture
                        synchronize_outside_capture()
                self._boundary()
            finally:
                # Before _finish: a render may start as soon as the state leaves "compiling".
                self._offload()
            self.compile_s = time.perf_counter() - t0
            self._keep_floats(seeds)
            self._finish("done")
            if self.logger is not None:
                self.logger.info(
                    "diffusion.bg_compile: %s compiled in the background in %.1f s%s%s; the next render runs compiled",
                    type(self.module).__name__,
                    self.compile_s,
                    f" ({self.float_seeds} float specialisation(s) pre-seeded)"
                    if self.float_seeds
                    else "",
                    f" (paused {self.pauses}x for renders, {self.paused_s:.1f} s, compiling "
                    f"{self.compile_s - self.paused_s:.1f} s)"
                    if self.pauses
                    else "",
                )
        except _Closed:
            self.compile_s = time.perf_counter() - t0
            self._finish("failed", "closed before the compile finished")
        except BaseException as exc:  # noqa: BLE001 - never kills the process; the next render compiles inline
            self.compile_s = time.perf_counter() - t0
            self._finish(
                "failed",
                f"{type(exc).__name__}: {str(exc).splitlines()[0][:300] if str(exc) else ''}",
            )
            if self.logger is not None:
                self.logger.warning(
                    "diffusion.bg_compile: background compile of %s failed after %.1f s (%s); the next render "
                    "compiles inline",
                    type(self.module).__name__,
                    self.compile_s,
                    self.error,
                )
            exc.__traceback__ = None
        finally:
            _disarm_stop(self)
            _NO_CAPTURE.reset(token)
            _ACTIVE.set(None)
            with self._cv:
                self._disarm_freeze()
                self._cv.notify_all()

    def _wait_out_stance(self) -> None:
        """Parked (a render's pause returns at once) while a stance or a pause is held."""
        if not _stance_mark()[1]:
            return
        with self._cv:
            self._parked = True
            self._cv.notify_all()
        try:
            while _stance_mark()[1] or self._pause_depth:
                if self._closed.wait(_STANCE_POLL_S):
                    raise _Closed()
        finally:
            with self._cv:
                self._parked = False

    def _leave_ended_forward(self, args: tuple, kwargs: dict) -> None:
        """_Closed is no Exception: torch skips the always_call hooks that put back what a pre-hook set."""
        hooks = self.module._forward_hooks
        for key in list(self.module._forward_hooks_always_called):
            with_kwargs = key in self.module._forward_hooks_with_kwargs
            try:
                hooks[key](self.module, args, *([kwargs] if with_kwargs else ()), None)
            except Exception as exc:  # noqa: BLE001
                if self.logger is not None:
                    self.logger.warning(
                        "diffusion.bg_compile: a hook of the ended compile failed: %s", exc
                    )

    def _offload_groups_of_an_ended_forward(self) -> None:
        from .diffusion_memory import _offload_groups
        from .diffusion_offload_prefetch import module_prefetchers

        ends = [functools.partial(p.end, aborted = True) for p in module_prefetchers(self.module)]
        ends += [
            group.offload_
            for group in _offload_groups(self.module)
            if getattr(group, "_unsloth_prefetcher", None) is None
        ]
        for end in ends:
            try:
                end()
            except Exception as exc:  # noqa: BLE001
                if self.logger is not None:
                    self.logger.warning(
                        "diffusion.bg_compile: offload after the ended compile failed: %s", exc
                    )

    def _offload(self) -> None:
        """Under model offload nothing else offloads the denoiser before the next render's text encoder loads."""
        if self._closed.is_set():
            self._offload_groups_of_an_ended_forward()
        hook = getattr(self.module, "_hf_hook", None)
        if hook is None:
            return
        try:
            from accelerate.hooks import CpuOffload
            if isinstance(hook, CpuOffload):
                hook.init_hook(self.module)
        except Exception as exc:  # noqa: BLE001 - the denoiser stays resident, as before
            if self.logger is not None:
                self.logger.debug("diffusion.bg_compile: offload after the compile failed: %s", exc)

    def _seed_floats(self) -> Optional[tuple]:
        seeded, self.float_seeds = _seed_floats(self.module, self.seed_dir)
        return seeded

    def _keep_floats(self, seeded: Optional[tuple]) -> None:
        self.float_seeds_learned = _keep_floats(seeded)

    def close(self, timeout: Optional[float] = None) -> None:
        self._end_early()
        self._remove_hook()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            if self.logger is not None:
                self.logger.info(
                    "diffusion.bg_compile: ending the background compile before unloading"
                )
            thread.join(timeout)
        self._ended()
        if self.pending():
            self._finish("failed", "closed")
        # Unload uninstalls the CUDA-graph layer by identity: the gate in front of it goes first.
        self._remove_gate()
        self.module = None

    def describe(self) -> dict:
        return {
            "state": self.state,
            "samples": len(self.samples),
            "compile_s": None if self.compile_s is None else round(self.compile_s, 2),
            "eager_generations": self.eager_generations,
            "pauses": self.pauses,
            "paused_s": round(self.paused_s, 2),
            "float_seeds": self.float_seeds,
            "idle_only": self.idle,
            "held_s": round(self.held_s, 3),
            "freezes": self.freezes,
            "thaws": self.thaws,
            "pause_wait_s": round(self.pause_wait_s, 3),
            "error": self.error,
        }


def stop_between(modules: Any, halt: Callable[..., None]) -> Callable[[], None]:
    """Wraps a compiled module's call: a hook would become part of the graph and force a recompile."""
    undo: list = []
    active = [True]
    for module in modules or ():
        inner = getattr(module, "_compiled_call_impl", None)
        if inner is None:
            with contextlib.suppress(AttributeError):
                halt._unsloth_stop_hook = True
            # first, so a stopped block has not onloaded its weights yet
            undo.append(module.register_forward_pre_hook(halt, prepend = True).remove)
            continue

        @functools.wraps(inner)
        def call(
            *args: Any,
            _inner: Any = inner,
            **kwargs: Any,
        ) -> Any:
            if active:
                halt()
            return _inner(*args, **kwargs)

        module._compiled_call_impl = call

        def restore(
            _module: Any = module,
            _call: Any = call,
            _inner: Any = inner,
        ) -> None:
            if _module._compiled_call_impl is _call:
                _module._compiled_call_impl = _inner

        undo.append(restore)

    def restore_all() -> None:
        active.clear()
        while undo:
            undo.pop()()

    return restore_all


# Int8 models with LoRAs baked in at load only: a dense one would reload for its first LoRA.
AFTER_LOAD_ENV = "UNSLOTH_DIFFUSION_COMPILE_AFTER_LOAD"
_AFTER_LOAD_IDLE_S = 1.0
_AFTER_LOAD_POLL_S = 0.25
_AFTER_LOAD_TRIES = 3
_AFTER_LOAD_PASS = threading.Lock()


def wait_after_load_pass(timeout: float = 10.0) -> None:
    """Each turn stops the pass again: a render it starts now would wait for the slot the teardown holds."""
    from . import diffusion_batch_idle_race as batch_idle_race

    deadline = time.monotonic() + timeout
    while not _AFTER_LOAD_PASS.acquire(timeout = 0.05):
        if time.monotonic() >= deadline:
            return
        batch_idle_race.activity()
    _AFTER_LOAD_PASS.release()


def after_load_enabled() -> bool:
    raw = (os.environ.get(AFTER_LOAD_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


@contextlib.contextmanager
def quiet_block_errors():
    """A request ends the pass with an exception, whose traceback diffusers logs once per pipeline block."""
    from .diffusion_batch_idle_race import may_compile

    def keep(_record: Any) -> bool:
        return not may_compile()

    log = logging.getLogger("diffusers.modular_pipelines.modular_pipeline")
    log.addFilter(keep)
    try:
        yield
    finally:
        log.removeFilter(keep)


def nvidia_traces_after_load(target: Any, engaged: Optional[str]) -> bool:
    """Even with every kernel cached, a new process still traces a quantised denoiser's blocks in the first image."""
    # Not beside the rule for Radeon: any edit to that file makes every install check its kernels again.
    from .diffusion_transformer_quant import _rocm_cuda
    return bool(engaged) and getattr(target, "device", None) == "cuda" and not _rocm_cuda(target)


# Measured on an RX 9060 XT only; gfx1201 (RX 9070, R9700) was not run.
RADEON_TRACE_AFTER_LOAD_ARCHS = frozenset({"gfx1200"})


def radeon_traces_after_load(target: Any, engaged: Optional[str]) -> bool:
    from .diffusion_transformer_quant import TQ_INT8, _rocm_cuda
    if engaged != TQ_INT8 or not _rocm_cuda(target):
        return False
    try:
        import torch

        from .rocm_bf16 import _device_gfx_arch

        arch = _device_gfx_arch(torch, getattr(target, "ordinal", None))
        return arch in RADEON_TRACE_AFTER_LOAD_ARCHS
    except Exception:  # noqa: BLE001
        return False


def after_load(
    backend: Any,
    state: Any,
    logger: Any = None,
) -> Optional[threading.Thread]:
    if not after_load_enabled():
        return None
    ref = weakref.ref(state)
    del state

    def one_pass() -> bool:
        live = ref()
        return live is None or bool(backend.after_load_pass(live))

    def run() -> None:
        quiet_since = time.monotonic()
        tries = 0
        while tries < _AFTER_LOAD_TRIES:
            time.sleep(_AFTER_LOAD_POLL_S)
            live = ref()
            ready = None if live is None else backend.after_load_ready(live)
            del live
            if ready is None:
                return
            if not ready:
                quiet_since = time.monotonic()
            elif time.monotonic() - quiet_since >= _AFTER_LOAD_IDLE_S:
                tries += 1
                with _AFTER_LOAD_PASS:
                    # Caught in here: the error's frames hold the model.
                    try:
                        done = one_pass()
                    except Exception as exc:  # noqa: BLE001 - the images compile as they did
                        done = True
                        if logger is not None:
                            logger.warning(
                                "diffusion.bg_compile: the pass after the load stopped: %s: %s",
                                type(exc).__name__,
                                exc,
                            )
                if done:
                    return
                quiet_since = time.monotonic()

    from utils.account_context import account_thread

    # As the account that loaded the model: its LoRA files are looked up again for the pass.
    thread = account_thread(target = run, name = "unsloth-compile-after-load", daemon = True)
    thread.start()
    return thread


def select_module(
    pipe: Any,
    *,
    speed_optims: Any,
    default_tier: bool,
    quantized: bool,
    gguf: bool,
    step_cache: bool,
    device: Any,
    backend: Any,
    denoiser_hooked: bool,
) -> Any:
    """Not torchao (very slow eager), GGUF (compiles only its dequant) or a step cache (toggles graphs per step)."""
    if not enabled():
        return None
    if "compiled" not in tuple(speed_optims or ()) or not default_tier:
        return None
    if quantized or gguf or step_cache or (denoiser_hooked and not offloaded_enabled()):
        return None
    if device != "cuda" or (backend == "rocm" and (denoiser_hooked or not rocm_enabled())):
        return None
    try:
        from .diffusion_cuda_graph import _denoiser_modules
        modules = _denoiser_modules(pipe)
    except Exception:  # noqa: BLE001
        return None
    if len(modules) != 1:
        return None
    from .diffusion_tp2 import is_installed

    # Replays rebuild the KV cache objects TPStack keys its per-card caches on, and share its comm buffers.
    return None if is_installed(modules[0]) else modules[0]


def arm(
    module: Any,
    *,
    logger: Any = None,
    seed_dir: Any = None,
    waits: bool = False,
) -> Optional[BackgroundCompile]:
    """With waits, a render waits for the whole compile, so back-to-back renders cannot starve it."""
    if module is None or not enabled():
        return None
    bg = BackgroundCompile(module, logger = logger, seed_dir = seed_dir)
    if waits:
        bg.waits, bg.idle = True, False
    if not bg.install():
        return None
    return bg
