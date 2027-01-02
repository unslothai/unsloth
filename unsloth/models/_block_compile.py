# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Compiles each decoder layer for training; UNSLOTH_BLOCK_COMPILE=0 or UNSLOTH_COMPILE_DISABLE turns it off."""

import contextlib
import functools
import importlib
import inspect
import itertools
import math
import os
import re
import statistics
import sys
import threading
import time
import types
import warnings
import weakref
from collections import UserDict, deque
from collections.abc import Mapping

import torch

try:
    from ..out_of_memory import is_out_of_memory, out_of_memory_errors
except ImportError:  # loaded by its path, without the package

    def is_out_of_memory(error):
        return isinstance(error, torch.cuda.OutOfMemoryError)

    def out_of_memory_errors():
        return torch.cuda.OutOfMemoryError


try:
    from ..rocm_build import is_rocm_torch
except ImportError:
    import importlib.util as _importlib_util

    _spec = _importlib_util.spec_from_file_location(
        "_unsloth_rocm_build",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rocm_build.py"),
    )
    _rocm_build = _importlib_util.module_from_spec(_spec)
    _spec.loader.exec_module(_rocm_build)
    is_rocm_torch = _rocm_build.is_rocm_torch

try:
    from ._short_conv_pass import shifted_rows_options
except ImportError:

    def shifted_rows_options(layers):
        return {}


__all__ = ["patch_block_compile", "get_block_compile_stats", "reset_block_compile_stats"]

_MARK = "_unsloth_block_compiled"


def _deferred_compile(error):
    """A fail_on_recompile stance refused the compile: the caller must retry, the toolchain is not broken."""
    return isinstance(error, RuntimeError) and "torch.compile stance is 'fail_on_recompile'" in str(
        error
    )


# No max_autotune: it multiplies first-step compile time for every block.
_COMPILE_OPTIONS = {
    "epilogue_fusion": True,
    "shape_padding": True,
    "triton.cudagraphs": False,
}


def _emulate_precision_casts_supported():
    try:
        import torch._inductor.config as inductor_config
    except Exception:
        return False
    return hasattr(inductor_config, "emulate_precision_casts")


# Keep eager's bf16 / fp16 rounding between fused ops, else no-grad and grad blocks give different logps.
if (
    os.environ.get("UNSLOTH_BLOCK_EMULATE_PRECISION_CASTS", "1").strip() != "0"
    and _emulate_precision_casts_supported()
):
    _COMPILE_OPTIONS["emulate_precision_casts"] = True


def _fixed_sum_blocks_supported():
    try:
        import torch._inductor.config as inductor_config
    except Exception:
        return False
    return hasattr(inductor_config, "dynamic_scale_rblock")


# Inductor times two block sizes, so a DPO policy and its reference could round apart.
if (
    os.environ.get("UNSLOTH_BLOCK_FIXED_SUM_BLOCKS", "1").strip() != "0"
    and _fixed_sum_blocks_supported()
):
    _COMPILE_OPTIONS["dynamic_scale_rblock"] = False


_BLOCK_STATS = {}
_WARNED_CAUSES = set()
_STATS_GEN = [0]


def _class_stats(name):
    return _BLOCK_STATS.setdefault(
        name,
        {
            "compiled": 0,
            "in_parts": 0,
            "fallback": 0,
            "skipped": 0,
            "recompile_limit": 0,
            "compile_error": 0,
            "causes": {},
        },
    )


def _count_layer(
    layer,
    verdict,
    cause = None,
):
    gen, previous = layer.__dict__.get("_unsloth_block_counted", (None, None))
    if gen != _STATS_GEN[0]:
        previous = None
    elif previous == verdict:
        return
    stats = _class_stats(type(layer).__name__)
    if previous is not None:
        stats[previous] -= 1
    stats[verdict] += 1
    layer.__dict__["_unsloth_block_counted"] = (_STATS_GEN[0], verdict)
    if cause is not None:
        stats["causes"][cause] = stats["causes"].get(cause, 0) + 1


def _runs_in_parts(function):
    """True if Dynamo tried `function` (innermost tried wrapper) but holds no graph; False if torch can't tell."""
    try:
        from torch._dynamo import eval_frame
        from torch._dynamo.convert_frame import input_codes

        entries = getattr(eval_frame, "_get_total_cache_entry_count", None) or (
            lambda code: len(eval_frame._debug_get_cache_entry_list(code))
        )
        held = None
        while function is not None:
            code = getattr(function, "__code__", None)
            if code is not None and code in input_codes:
                held = entries(code)
            function = getattr(function, "__wrapped__", None)
        return held == 0
    except Exception:
        return False


_IN_PARTS_CAUSE = (
    "Dynamo left the layer itself out of its graphs (TORCH_LOGS=graph_breaks shows where)"
)


def _note_in_parts(layer):
    name = type(layer).__name__
    _count_layer(layer, "in_parts", _IN_PARTS_CAUSE)
    if (name, "in_parts") not in _WARNED_CAUSES:
        _WARNED_CAUSES.add((name, "in_parts"))
        print(
            f"Unsloth: {name} could not be compiled as one region, only its parts were. Results do not change. "
            "TORCH_LOGS=graph_breaks shows where it stopped."
        )


def _cudagraph_tree_error(e):
    """A runtime error raised inside torch's cudagraph trees, not a failed compile."""
    if is_out_of_memory(e) or _backend_compile_failed(e):
        return False
    tb = e.__traceback__
    while tb is not None:
        name = tb.tb_frame.f_code.co_filename.replace("\\", "/")
        if name.endswith("_inductor/cudagraph_trees.py"):
            return True
        tb = tb.tb_next
    return False


def _failure_cause(e):
    inner = getattr(e, "inner_exception", None) if _backend_compile_failed(e) else None
    error = inner if isinstance(inner, BaseException) else e
    text = str(error).strip()
    first = text.splitlines()[0][:200] if text else ""
    name = type(error).__name__
    return f"{name}: {first}" if first else name


_BLOCK_CODES = {}


def _note_recompile_limit(
    code,
    limit_type,
    piece = None,
    reason = None,
):
    # The running block comes first: classes share a code when a decorator wraps their forwards.
    names = {_RUNNING_BLOCK[0]} if _RUNNING_BLOCK[0] is not None else _BLOCK_CODES.get(code)
    if not names:
        return None
    new = [name for name in sorted(names) if code not in _FULL_BLOCKS.setdefault(name, set())]
    for name in new:
        _FULL_BLOCKS[name].add(code)
        _class_stats(name)["recompile_limit"] += 1
        cause = f"Dynamo {limit_type}"
        if (name, cause) not in _WARNED_CAUSES:
            _WARNED_CAUSES.add((name, cause))
            print(
                f"Unsloth: Warning: {name} block compile hit the {cause}; calls that need another "
                "compiled version run the stock (eager) forward from now on, which is slower. "
                "UNSLOTH_BLOCK_COMPILE_RECOMPILE_LIMIT raises the limit."
            )
            if reason:
                reason = " ".join(reason.split("User stack trace")[0].split())
                print(f"Unsloth: a compiled version did not fit because of: {reason[:300]}")
    return _COMPILE if _forward_ran_compiled(piece or code) else None


_RUNNING_BLOCK = [None]
_RUNNING_SIZE = [None]  # its (batch, sequence length)
_RUNNING_LAYER = [None]

# Block: codes at the recompile limit. A checkpoint recompute must run each piece the way its forward ran.
_FULL_BLOCKS = {}
_COMPILE = "compile"
# On torch's record of a checkpoint call: the pieces its forward ran stock.
_RAN_STOCK = "_unsloth_ran_stock"


def _track_saved_tensor_hooks():
    """torch < 2.8 cannot read the active saved tensor hooks: list them per thread."""
    from torch.utils import checkpoint

    base, running = torch.autograd.graph.saved_tensors_hooks, threading.local()

    def track(cls):
        enter, leave = cls.__enter__, cls.__exit__

        @functools.wraps(enter)
        def __enter__(self):
            out = enter(self)
            entered = running.__dict__.setdefault("entered", [])
            # The base class's wrapper may have noted it already.
            if not entered or entered[-1] is not self:
                entered.append(self)
                self.__dict__["_unsloth_entered_on"] = entered
            return out

        @functools.wraps(leave)
        def __exit__(self, *args):
            # Another thread may leave it (a generator closed by gc): take it off the list it went on.
            entered = self.__dict__.pop("_unsloth_entered_on", ())
            for i in range(len(entered) - 1, -1, -1):
                if entered[i] is self:
                    del entered[i]
                    break
            return leave(self, *args)

        cls.__enter__, cls.__exit__ = __enter__, __exit__

    def top(ignore_is_tracing = False):
        entered = running.__dict__.get("entered")
        return (entered[-1].pack_hook, entered[-1].unpack_hook) if entered else None

    track(base)
    for name in ("_checkpoint_hook", "_recomputation_hook"):
        cls = getattr(checkpoint, name, None)
        if cls is not None and "__enter__" in cls.__dict__:
            track(cls)
    base._unsloth_top = staticmethod(top)
    return top


_top_saved_tensor_hooks = (
    getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    or getattr(torch.autograd.graph.saved_tensors_hooks, "_unsloth_top", None)
    or _track_saved_tensor_hooks()
)


def _checkpoint_call():
    """torch's record of the running non-reentrant checkpoint call, and whether this is its recompute."""
    try:
        pack = _top_saved_tensor_hooks(False)[0]
        pack = getattr(pack, "_torchdynamo_orig_callable", pack)
        if pack.__module__ != "torch.utils.checkpoint":
            return None, False
        cells = dict(zip(pack.__code__.co_freevars, pack.__closure__))
        if "target_frame_ref" in cells:
            return cells["target_frame_ref"].cell_contents(), True
        return cells["frame"].cell_contents, False
    except Exception:
        return None, False


def _piece(code, values, closure):
    """Decorated forwards share the decorator's code: the function in its closure tells them apart."""
    args = values.get("args")
    module = values.get("self", args[0] if isinstance(args, tuple) and args else None)
    inner = []
    for cell in closure or ():
        try:
            inner.append(getattr(cell.cell_contents, "__code__", None))
        except ValueError:  # empty cell
            inner.append(None)
    return code, id(module), tuple(inner)


def _forward_ran_compiled(piece):
    """In a recompute: whether the forward ran this piece compiled. A forward notes that it runs the piece stock."""
    call, recompute = _checkpoint_call()
    if call is None:
        return False
    if recompute:
        return piece not in call.__dict__.get(_RAN_STOCK, ())
    call.__dict__.setdefault(_RAN_STOCK, set()).add(piece)
    return False


def _marks_of(obj, found):
    if isinstance(obj, torch.Tensor):
        marks = getattr(obj, "_dynamo_weak_dynamic_indices", None)
        flag = getattr(obj, "_has_dynamo_dim_marking", None)
        found.append((obj, None if marks is None else set(marks), flag))
        if hasattr(obj, "__tensor_flatten__"):
            for name in obj.__tensor_flatten__()[0]:
                _marks_of(getattr(obj, name), found)
    elif isinstance(obj, (tuple, list)):
        for o in obj:
            _marks_of(o, found)
    elif isinstance(obj, (dict, UserDict)):
        for o in obj.values():
            _marks_of(o, found)


def _is_block_frame(frame):
    """The block's own frame, already marked. Sub-modules can share its code via a decorator, so match the class name."""
    names = _BLOCK_CODES.get(frame.f_code)
    if not names:
        return False
    values = frame.f_locals
    args = values.get("args")
    module = values.get("self", args[0] if isinstance(args, tuple) and args else None)
    return type(module).__name__ in names


def _tensors_in(values, own):
    """The tensors a piece works on, without the weights and tables of its layer."""
    for value in values:
        if isinstance(value, torch.Tensor):
            if id(value) not in own and not isinstance(value, torch.nn.Parameter):
                yield value
        elif isinstance(value, (tuple, list)):
            yield from _tensors_in(value, own)
        elif isinstance(value, dict):
            yield from _tensors_in(value.values(), own)
        elif isinstance(value, UserDict):
            yield value


@contextlib.contextmanager
def _piece_marked_dynamic(frame):
    """Marks batch and length in the inputs of a piece behind a graph break, which lack the block's own marks.

    They come off after the compile: newer torch guards on them, and one left on a weight changes the recompute's graph."""
    found = []
    if _RUNNING_SIZE[0] is not None and not _is_block_frame(frame):
        try:
            batch, seq_len = _RUNNING_SIZE[0]
            layer = _RUNNING_LAYER[0]
            own = {id(t): t.shape for t in (*layer.parameters(), *layer.buffers())}
            sizes = set().union(*own.values())  # weights that the piece unpacked have them too
            named = dict(frame.f_locals)
            inputs = list(_tensors_in(named.values(), own))
            _marks_of(inputs, found)

            def plain(size, is_input):
                if size not in sizes:
                    return inputs
                return [t for t in inputs if not isinstance(t, torch.Tensor) or is_input(t)]

            first = lambda t: t.dim() > 1 and t.shape[0] in (1, batch)
            _mark_seq_dynamic(seq_len, plain(seq_len, first), batch)
            if _DYNAMIC_BATCH and batch > 1:
                _mark_batch_dynamic(batch, plain(batch, lambda t: seq_len in t.shape[1:]))
            # Experts and MLPs work on [batch * length, width].
            rows = batch * seq_len
            _mark_batch_dynamic(rows, plain(rows, lambda t: t.grad_fn is not None))
            for kwargs in (named, *(v for v in named.values() if type(v) is dict)):
                _mark_packed_dynamic(kwargs, seq_len)
        except Exception:
            pass
    try:
        yield
    finally:
        for tensor, marks, flag in found:
            for name, value in (
                ("_dynamo_weak_dynamic_indices", marks),
                ("_has_dynamo_dim_marking", flag),
            ):
                if value is not None:
                    setattr(tensor, name, value)
                elif hasattr(tensor, name):
                    delattr(tensor, name)


def _refuse_at_limit():
    """At the limit, run one frame and all it calls stock, once; Dynamo's own refusal is final for the code."""
    try:
        from torch._dynamo import eval_frame
        from torch._dynamo.types import ConvertFrameReturn, FrameAction, FrameExecStrategy

        choose = eval_frame._callback_from_stance
        stock = FrameExecStrategy(FrameAction.DEFAULT, FrameAction.SKIP)
        ConvertFrameReturn(frame_exec_strategy = stock, apply_to_code = False)
    except Exception:
        return
    if getattr(choose, "_unsloth_block_blocks", None) is _FULL_BLOCKS:
        return

    def refused(frame):
        return frame.f_code in _FULL_BLOCKS.get(
            _RUNNING_BLOCK[0], ()
        ) and not _forward_ran_compiled(_piece(frame.f_code, frame.f_locals, frame.closure))

    @functools.wraps(choose)
    def callback_from_stance(callback):
        callback = choose(callback)
        if _RUNNING_BLOCK[0] is None or not callable(callback):
            return callback
        at_limit = getattr(callback, "_unsloth_at_limit", None)
        if at_limit is None:

            def at_limit(frame, *args, **kwargs):
                if not refused(frame):
                    with _piece_marked_dynamic(frame):
                        result = callback(frame, *args, **kwargs)
                    # Compiled, or a frame Dynamo runs stock for a reason of its own, or the first one at the limit.
                    if result.guarded_code is not None or not refused(frame):
                        return result
                return ConvertFrameReturn(frame_exec_strategy = stock, apply_to_code = False)

            at_limit._torchdynamo_orig_backend = callback  # part of the graph cache's key
            callback._unsloth_at_limit = at_limit
        return at_limit

    callback_from_stance._unsloth_block_blocks = _FULL_BLOCKS
    eval_frame._callback_from_stance = callback_from_stance

    reset = torch._dynamo.reset

    @functools.wraps(reset)
    def reset_blocks(*args, **kwargs):
        _FULL_BLOCKS.clear()
        return reset(*args, **kwargs)

    torch._dynamo.reset = reset_blocks


def _stance_at_limit():
    """No checkpoint to compare with: only graphs that exist run compiled."""
    try:
        # Another stance is the caller's choice.
        if torch._dynamo.eval_frame._stance.stance == "default" and _checkpoint_call()[0] is None:
            return torch.compiler.set_stance("eager_on_recompile")
    except Exception:
        pass
    return contextlib.nullcontext()


def _recompute_runs_stock(layer, forward):
    """A recompute must run stock if its forward did; force_eager would also stop compiled functions inside."""
    call, recompute = _checkpoint_call()
    if not recompute or call is None:
        return False
    piece = _piece(getattr(forward, "__code__", None), {"self": layer}, forward.__closure__)
    return piece in call.__dict__.get(_RAN_STOCK, ())


# Layer -> weak reference to its last forward; as a layer attribute it would break pickling.
_PENDING_FORWARD = weakref.WeakKeyDictionary()
_SECOND_FORWARD = "_unsloth_second_forward"
_SAVED_AT_BACKWARD = "_unsloth_saved_at_backward"


def _saved_tensors(call):
    return sum(holder() is not None for holder in call.weak_holders)


def _awaits_backward(call):
    needed = call.__dict__.get(_SAVED_AT_BACKWARD)
    if needed is None:
        needed = len(call.weak_holders) if any(call.is_recomputed.values()) else 1
    # retain_graph keeps all that the backward found; a traceback can keep a few.
    return _saved_tensors(call) >= needed


def _second_forward_runs_stock(layer):
    """Stock from a second forward before backward: torch < 2.10 tries the last graph first."""
    call, recompute = _checkpoint_call()
    if call is None:
        return False
    if recompute:
        call.__dict__[_SAVED_AT_BACKWARD] = _saved_tensors(call)
    elif _SECOND_FORWARD not in call.__dict__:
        pending = _PENDING_FORWARD.get(layer)
        pending = pending() if pending is not None else None
        call.__dict__[_SECOND_FORWARD] = (
            pending is not None and pending is not call and _awaits_backward(pending)
        )
        if not call.__dict__[_SECOND_FORWARD]:
            _PENDING_FORWARD[layer] = weakref.ref(call)
        else:
            _warn_second_forward(type(layer).__name__)
    return call.__dict__.get(_SECOND_FORWARD, False)


def _warn_second_forward(name):
    if (name, _SECOND_FORWARD) in _WARNED_CAUSES:
        return
    _WARNED_CAUSES.add((name, _SECOND_FORWARD))
    print(
        f"Unsloth: {name} runs more than once before the backward pass. With non-reentrant gradient checkpointing, "
        f"torch {torch.__version__} can compile only the first of these passes; the others run uncompiled, which is "
        "slower. torch >= 2.10 compiles all of them."
    )


def _note_suppressed_error(error):
    """Count a compile error Dynamo suppresses while a block runs; nothing else sees it."""
    name = _RUNNING_BLOCK[0]
    if name is None or not isinstance(error, Exception):
        return
    try:
        from torch._dynamo.exc import Unsupported, UserError
    except Exception:
        Unsupported = UserError = ()
    if isinstance(error, (Unsupported, UserError)):
        return  # graph break or user error, not a failed compile
    stats = _class_stats(name)
    stats["compile_error"] += 1
    cause = _failure_cause(error)
    stats["causes"][cause] = stats["causes"].get(cause, 0) + 1
    if (name, "compile_error") not in _WARNED_CAUSES:
        _WARNED_CAUSES.add((name, "compile_error"))
        print(
            f"Unsloth: Warning: {name} block failed to recompile for new input shapes ({cause}); "
            "Dynamo runs those shapes with the stock (eager) forward, without the compiled speedup. "
            "get_block_compile_stats() counts them under compile_error."
        )


def _watch_suppressed_errors():
    """Dynamo formats its WON'T CONVERT message only where it suppresses an error: note it there."""
    try:
        from torch._dynamo import convert_frame
    except Exception:
        return
    formatter = getattr(convert_frame, "format_error_msg", None)
    if formatter is None:
        return
    notes = getattr(formatter, "_unsloth_block_notes", None)
    if notes is not None:
        if _note_suppressed_error not in notes:
            notes.append(_note_suppressed_error)
        return
    notes = [_note_suppressed_error]

    @functools.wraps(formatter)
    def format_error_msg(*args, **kwargs):
        for note in notes:
            try:
                note(args[0] if args else kwargs.get("exc"))
            except Exception:
                pass
        return formatter(*args, **kwargs)

    format_error_msg._unsloth_block_notes = notes
    convert_frame.format_error_msg = format_error_msg


def _watch_recompile_limit(cls, original):
    """Counts the eager fallback Dynamo takes past its recompile limit; the first-call checks never see it."""
    _watch_suppressed_errors()
    code = getattr(original, "__code__", None)
    if code is None:
        return
    _BLOCK_CODES.setdefault(code, set()).add(cls.__name__)
    try:
        from torch._dynamo import convert_frame
    except Exception:
        return
    for name in ("exceeds_recompile_limit", "exceeds_cache_size_limit"):
        check = getattr(convert_frame, name, None)
        if check is None:
            continue
        notes = getattr(check, "_unsloth_block_notes", None)
        if notes is not None:
            if _note_recompile_limit not in notes:
                notes.append(_note_recompile_limit)
            continue
        notes = [_note_recompile_limit]

        @functools.wraps(check)
        def watched(
            *args,
            _check = check,
            _notes = notes,
            **kwargs,
        ):
            result = _check(*args, **kwargs)
            verdicts = []
            try:
                if result[0]:
                    caller = sys._getframe(1).f_locals
                    code = caller.get("code")
                    piece = _piece(code, caller.get("locals") or {}, caller.get("closure"))
                    for note in _notes:
                        verdicts.append(
                            note(code, result[1], piece, caller.get("recompile_reason"))
                        )
            except Exception:
                pass
            if _COMPILE in verdicts:
                return False, ""
            return result

        watched._unsloth_block_notes = notes
        setattr(convert_frame, name, watched)
    _refuse_at_limit()


def get_block_compile_stats():
    return {
        name: {**stats, "causes": dict(stats["causes"])} for name, stats in _BLOCK_STATS.items()
    }


def reset_block_compile_stats():
    _BLOCK_STATS.clear()
    _WARNED_CAUSES.clear()
    _STATS_GEN[0] += 1


def _strict_dynamo():
    """Some torch builds (AMD's ROCm torch 2.11) have no suppress_errors flag."""
    config = torch._dynamo.config
    return (
        config.patch(suppress_errors = False)
        if hasattr(config, "suppress_errors")
        else contextlib.nullcontext()
    )


def _cudagraph_mode():
    value = os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS", "auto").strip().lower()
    if value == "1":
        return "on"
    return "auto" if value in ("", "auto") else "off"


# torch 2.10 and 2.12 fail the C++ wrapper probe, so auto mode starts at 2.14.
_CPP_WRAPPER_MIN_TORCH = "2.14.0"


_CPP_WRAPPER_AUTO_GPUS = (
    (re.compile(r"\bL4\b"), "2.14.0"),
    (re.compile(r"\bA100\b"), "2.15.0"),
)


def _cpp_wrapper_reason():
    """Why blocks keep Inductor's Python wrapper (None: they use the C++ one)."""
    value = os.environ.get("UNSLOTH_BLOCK_CPP_WRAPPER", "auto").strip().lower()
    if value in ("0", "false", "no", "off"):
        return "UNSLOTH_BLOCK_CPP_WRAPPER=0"
    try:
        import torch._inductor.config as inductor_config
        if not hasattr(inductor_config, "cpp_wrapper"):
            return "this torch has no Inductor C++ wrapper"
    except Exception:
        return "Inductor unavailable"
    if value == "1":
        return None
    if is_rocm_torch(torch) or getattr(torch.version, "cuda", None) is None:
        return "not an NVIDIA CUDA build"
    if sys.platform != "linux":
        return "not Linux"
    from packaging.version import Version

    if Version(torch.__version__.split("+")[0]) < Version(_CPP_WRAPPER_MIN_TORCH):
        return f"torch < {_CPP_WRAPPER_MIN_TORCH}"
    try:
        if not torch.cuda.is_available():
            return "no CUDA device"
    except Exception:
        return "no CUDA device"
    # Inductor builds with $CXX, else g++ on Linux; asking Inductor itself may try to install one.
    import shutil

    if shutil.which(os.environ.get("CXX") or "g++") is None:
        return "no C++ compiler"
    try:
        name = torch.cuda.get_device_name() or ""
    except Exception:
        name = ""
    torch_version = Version(torch.__version__.split("+")[0])
    for pattern, min_torch in _CPP_WRAPPER_AUTO_GPUS:
        if pattern.search(name):
            if torch_version < Version(min_torch):
                return f"auto mode on {name} needs torch >= {min_torch}"
            return None
    return f"auto mode is only on for GPUs measured to gain (NVIDIA L4, A100), not {name or 'this GPU'}"


_CPP_WRAPPER_REASON = _cpp_wrapper_reason()
# Calls per layer of a block class before its C++ region is built.
try:
    _CPP_WRAPPER_AFTER = max(0, int(os.environ.get("UNSLOTH_BLOCK_CPP_WRAPPER_AFTER", "2000")))
except ValueError:
    _CPP_WRAPPER_AFTER = 2000
if os.environ.get("UNSLOTH_BLOCK_CPP_WRAPPER", "").strip() == "1":
    _CPP_WRAPPER_AFTER = 0
# Auto mode needs this many optimizer steps left to win back the cold C++ build.
try:
    _CPP_WRAPPER_MIN_REMAINING = max(
        0, int(os.environ.get("UNSLOTH_BLOCK_CPP_WRAPPER_MIN_REMAINING", "700"))
    )
except ValueError:
    _CPP_WRAPPER_MIN_REMAINING = 700


def _cpp_wrapper_steps_left():
    try:
        from ._gc_train_scope import active_trainer_state
        state = active_trainer_state()
    except Exception:
        return None
    max_steps = getattr(state, "max_steps", 0) or 0
    if max_steps <= 0:
        return None
    return max(0, max_steps - (getattr(state, "global_step", 0) or 0))


# regions: block classes given a C++ wrapper region; fallbacks: classes whose C++ build failed.
CPP_WRAPPER_STATS = {"regions": 0, "fallbacks": 0}
# A marker in Inductor's cache dir lets a later run on that warm cache skip both auto gates.
_CPP_WRAPPER_WARM = os.environ.get("UNSLOTH_BLOCK_CPP_WRAPPER_WARM", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
CPP_WRAPPER_WARM_STATS = {"admitted": 0, "markers": 0}


def _cpp_wrapper_marker_dir():
    try:
        from torch._inductor.runtime.cache_dir_utils import cache_dir
    except Exception:
        try:
            from torch._inductor.utils import cache_dir
        except Exception:
            return None
    try:
        return os.path.join(cache_dir(), "unsloth_block_cpp_wrapper")
    except Exception:
        return None


def _cpp_wrapper_marker(cls, original, compile_options, layer, hidden_states):
    try:
        from torch._inductor import config as inductor_config

        # Without the FX graph cache every process rebuilds the C++ region cold: no warm start.
        if not compile_options.get("fx_graph_cache", inductor_config.fx_graph_cache):
            return None
    except Exception:
        return None
    root = _cpp_wrapper_marker_dir()
    if root is None:
        return None
    import hashlib

    device = hidden_states.device
    try:
        name = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    except Exception:
        name = device.type
    # Another model size, dtype or LoRA config of this class compiles new artifacts.
    try:
        params = sorted(
            (n, tuple(p.shape), str(p.dtype), p.requires_grad) for n, p in layer.named_parameters()
        )
    except Exception:
        params = None
    try:
        import transformers
        tf_version = transformers.__version__
    except Exception:
        tf_version = ""
    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        source = ""
    key = repr(
        (
            torch.__version__,
            getattr(torch.version, "cuda", None),
            getattr(torch.version, "git_version", None),
            name,
            getattr(cls, "__module__", ""),
            getattr(cls, "__qualname__", cls.__name__),
            tf_version,
            hashlib.sha256(source.encode()).hexdigest(),
            sorted((str(k), repr(v)) for k, v in compile_options.items()),
            params,
            str(hidden_states.dtype),
        )
    )
    return os.path.join(root, hashlib.sha256(key.encode()).hexdigest()[:32] + ".built")


def _cpp_wrapper_write_marker(path):
    if path is None:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok = True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding = "utf-8") as f:
            f.write("ok\n")
        os.replace(tmp, path)
        CPP_WRAPPER_WARM_STATS["markers"] += 1
    except Exception:
        pass  # a read-only cache dir only loses the warm start


# Non-empty once the C++ wrapper probe failed: no block of the process uses the C++ wrapper after that.
_CPP_WRAPPER_BROKEN = []
_CPP_WRAPPER_PROBED = {}
# Running out of memory says nothing about the toolchain: the block class probes again, up to this many times.
_CPP_WRAPPER_PROBE_OOM = "out of memory while building"
_CPP_WRAPPER_PROBE_OOM_RETRIES = 3


def _install_cpp_wrapper_param_fix():
    """torch >= 2.14 lazy C++ launch looks up kernels by name only: each lookup must follow that kernel's own save."""
    try:
        from torch._inductor.runtime import triton_lazy_compile as lazy
        from torch._inductor.codecache import CudaKernelParamCache
    except Exception:
        return False
    original = getattr(lazy, "run_triton_kernel_with_autotune", None)
    cache = getattr(CudaKernelParamCache, "cache", None)
    if original is None or not isinstance(cache, dict):
        return False
    if getattr(original, "_unsloth_saves_params", False):
        return True

    def run_triton_kernel_with_autotune(pending_kernels, kernel_name, stream, args):
        kernel = pending_kernels.get(kernel_name) if isinstance(pending_kernels, dict) else None
        if (
            kernel is not None
            and not hasattr(kernel, "launchers")
            and callable(getattr(kernel, "result", None))
        ):
            kernel = kernel.result()
        launchers = getattr(kernel, "launchers", None)
        # Only when run() will save (every launcher stores its cubin), else the lookup would find nothing.
        if launchers is not None and all(getattr(l, "store_cubin", False) for l in launchers):
            if hasattr(kernel, "_cached_launcher"):
                kernel._cached_launcher = (
                    None  # run() takes the path that saves this kernel's params
                )
            cache.pop(kernel_name, None)
        return original(pending_kernels, kernel_name, stream, args)

    run_triton_kernel_with_autotune._unsloth_saves_params = True
    lazy.run_triton_kernel_with_autotune = run_triton_kernel_with_autotune
    return True


def _softcapped_attention(layer):
    cached = layer.__dict__.get("_unsloth_softcapped")
    if cached is not None:
        return cached
    attn = getattr(layer, "self_attn", None)
    cap = _config_get(attn, "attn_logit_softcapping")
    if cap is None:
        config = getattr(attn, "config", None)
        if config is None:
            config = getattr(layer, "config", None)
        cap = _config_get(config, "attn_logit_softcapping")
    if cap is not None:
        _rank0_note(
            "cpp_wrapper_softcap",
            "Unsloth: keeping Inductor's Python wrapper for softcapped attention "
            "to avoid memory growth during training.",
        )
    layer.__dict__["_unsloth_softcapped"] = cap is not None
    return cap is not None


def _as_checkpoint_replay():
    """Set the replay state in a checkpoint's first pass: MoE / packed GGUF layers guard on it, else recompile."""
    zoo = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    frame = getattr(getattr(zoo, "_GC_ROUTING_TLS", None), "frame", None)
    marker = getattr(zoo, "_gradient_checkpoint_recompute_marker", None)
    if frame is None or frame.replaying or marker is None:
        return contextlib.nullcontext()
    return marker()


def _cpp_wrapper_probe_fn(x, w):
    return (torch.nn.functional.silu(x @ w) * x).float().square().sum()


def _cpp_wrapper_probe(device):
    """Probe forward and backward early: a block's backward builds at loss.backward(), too late to fall back."""
    key = (device.type, device.index)
    if _CPP_WRAPPER_BROKEN:
        return _CPP_WRAPPER_BROKEN[0]
    if key not in _CPP_WRAPPER_PROBED:
        why = None
        if not _install_cpp_wrapper_param_fix():
            why = "this torch has no lazy C++ wrapper kernel launch"
            _CPP_WRAPPER_PROBED[key] = why
            _CPP_WRAPPER_BROKEN.append(why)
            CPP_WRAPPER_STATS["fallbacks"] += 1
            return why
        try:
            fn = torch.compile(
                _cpp_wrapper_probe_fn, fullgraph = True, dynamic = True, options = {"cpp_wrapper": True}
            )
            with (
                torch.inference_mode(False),
                torch.enable_grad(),
                torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
            ):
                for rows in (16, 24):
                    base = torch.arange(rows * 32, device = device, dtype = torch.float32)
                    x = (base.view(rows, 32).sin() * 0.1).requires_grad_()
                    w = (
                        torch.arange(32 * 32, device = device, dtype = torch.float32).view(32, 32).cos()
                        * 0.1
                    )
                    w.requires_grad_()
                    gx, gw = torch.autograd.grad(fn(x, w), (x, w))
                    if not (torch.isfinite(gx).all() and torch.isfinite(gw).all()):
                        why = "non-finite probe gradients"
                        break
        except out_of_memory_errors():
            raise
        except Exception as e:
            if _deferred_compile(e):
                raise  # a layer-major window may not compile: not a broken toolchain
            if is_out_of_memory(getattr(e, "inner_exception", None)):
                return _CPP_WRAPPER_PROBE_OOM  # not a broken toolchain: not cached
            why = (str(e).strip().splitlines() or [type(e).__name__])[0][:200]
        _CPP_WRAPPER_PROBED[key] = why
        if why is not None:
            _CPP_WRAPPER_BROKEN.append(why)
            CPP_WRAPPER_STATS["fallbacks"] += 1
    return _CPP_WRAPPER_PROBED[key]


# Per-block CUDA graphs only pay off for static shapes on a launch-bound step.
_CUDAGRAPH_MODE = _cudagraph_mode()
if _CUDAGRAPH_MODE == "on":
    _COMPILE_OPTIONS["triton.cudagraphs"] = True
# Each shape records its own graph set; past the cap graphs go off and the pool is released.
try:
    _CUDAGRAPH_MAX_SHAPES = max(0, int(os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_MAX_SHAPES", "2")))
except ValueError:
    _CUDAGRAPH_MAX_SHAPES = 2


# off: why graphs went off (None = on); ours / built: compile ids; managers: CUDA index to tree manager.
# pool: pools released so far (a graphed region belongs to one pool); run: training runs so far; shapes: in this pool.
def _new_cudagraph_state():
    return {
        "off": None,
        "release": None,
        "pool": 0,
        "run": 0,
        "shapes": set(),
        "ours": set(),
        "built": set(),
        "managers": {},
        "recorded_by": weakref.WeakSet(),  # the blocks whose graphs the pool holds
        "notes": set(),
        "auto": _new_auto_state(),
        "kept": weakref.WeakSet(),
        "gc_kinds": weakref.WeakSet(),
        "shared_kv_writes": 0,
        "plan": _new_shape_plan(),
        "kept_tokens": 0,
        "outside": {},
        "refused": set(),
        "pool_sizes": (None, {}),  # per card, after that many allocator segments
        "pool_bytes": (None, {}),
    }


# first: layer that starts a pass at a shape; uses: passes per shape; kept_layers: blocks not recomputed.
def _new_shape_plan():
    return {
        "first": {},
        "uses": {},
        "seen": 0,
        "layers": weakref.WeakSet(),
        "saved_per_token": 0.0,
        "kept_layers": weakref.WeakSet(),
        "measured": (weakref.WeakSet(), weakref.WeakSet()),
        "shortest": math.inf,
    }


# first: the layer whose call starts a forward pass; passes: forward passes at one batch shape on one device.
def _new_auto_state():
    return {
        "ddp": None,
        "phase": "probe",
        "first": None,
        "shape": None,
        "device": None,
        "passes": 0,
        "host": [],
        "gpu": [],
        "decision": None,
        "why": None,
        "moe": False,
        "blocks": 0,
        "clock": _new_clock(),
    }


def _new_clock():
    """Seconds of whole training passes before graphs ("plain", per shape). Then passes that replay graphs ("graphs":
    their share of those) or whose layers all run without them ("beside"), and per shape how many seconds "more"."""
    return {
        "open": None,
        "marks": deque(),
        "uses": {},
        "plain": {},
        "graphs": [],
        "more": {"graphs": {}, "beside": {}},
        "before": {"graphs": 0.0, "beside": 0.0},  # seconds all these passes took before graphs
        "replayed": False,
        "done": False,
    }


_CUDAGRAPH_STATE = _new_cudagraph_state()


# Right-pads micro batches to length buckets for fewer graph sets; UNSLOTH_BLOCK_CUDAGRAPHS_BUCKETS=0 disables.
_BUCKET_MIN = 64
_WRAPPED_CLASSES = weakref.WeakSet()
try:
    _BUCKETS_PER_OCTAVE = int(os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_BUCKETS", "4") or 4)
except ValueError:
    _BUCKETS_PER_OCTAVE = 4
_BUCKETS_PER_OCTAVE = max(0, min(_BUCKETS_PER_OCTAVE, 64))
# Max pad tokens per bucket step (0 = uncapped).
try:
    _BUCKET_MAX_STEP = int(os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_BUCKET_MAX_STEP", "256") or 0)
except ValueError:
    _BUCKET_MAX_STEP = 256
_BUCKET_MAX_STEP = max(0, _BUCKET_MAX_STEP)
_BUCKET_MAX_SHAPES = 32
# skipped: micro batches left as they were (packed rows, a 4-D mask, unknown layout).
BUCKET_STATS = {
    "padded": 0,
    "packed": 0,
    "converted": 0,
    "extra_tokens": 0,
    "kept": 0,
    "skipped": 0,
    "router_cut": 0,
}
_PACKED_GRAPHS = os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_PACKED", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_HF_PACKED_GRAPHS = os.environ.get(
    "UNSLOTH_BLOCK_CUDAGRAPHS_HF_PACKED", "1"
).strip().lower() not in ("0", "false", "no", "off")
_PACK_PADDED = os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_PACK_PADDED", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
_DOC_BUCKET_MIN = 4


def packed_rows_lose_graphs():
    """Padded rows may get CUDA graphs on this GPU while packed ones never do (no flash varlen)."""
    return graph_buckets_wanted() and not _packed_rows_graphable_here()


def packed_row_bucket():
    """Bucket of the rows DPO / KTO pack inside the model; no padding in auto mode on several ranks."""
    if not (_PACKED_GRAPHS and graph_buckets_wanted() and _packed_rows_graphable_here()):
        return int
    if (
        _CUDAGRAPH_MODE == "auto"
        and _auto_world() > 1
        and not (_pipeline_session() and _pair_rows())
    ):
        return int
    return graph_bucket_length


def graph_doc_bucket(count):
    count = int(count)
    if count <= _DOC_BUCKET_MIN:
        return _DOC_BUCKET_MIN
    return 1 << (count - 1).bit_length()


def graph_bucket_length(length):
    length = int(length)
    if _BUCKETS_PER_OCTAVE <= 0 or length <= 0:
        return length
    if length <= _BUCKET_MIN:
        return _BUCKET_MIN
    top = 1 << (length - 1).bit_length()  # next power of two >= length
    step = max(top // (2 * _BUCKETS_PER_OCTAVE), 1)
    if _BUCKET_MAX_STEP > 0:
        step = min(step, _BUCKET_MAX_STEP)
    return -(-length // step) * step


def _bucketed_shape(shape):
    """A packed row's 4-D key adds its cu_seqlens length (doc bucket + 1)."""
    return (
        _BUCKETS_PER_OCTAVE > 0
        and len(shape) in (3, 4)
        and shape[1] > 1
        and graph_bucket_length(shape[1]) == shape[1]
        and (len(shape) == 3 or graph_doc_bucket(shape[3] - 1) == shape[3] - 1)
    )


def packed_graph_layout(total):
    return (
        _PACKED_GRAPHS
        and graph_buckets_wanted()
        and not _quiet_layout()
        and graph_bucket_length(total) == total
    )


def _shape_cap(shape):
    return (
        max(_CUDAGRAPH_MAX_SHAPES, _BUCKET_MAX_SHAPES)
        if _bucketed_shape(shape)
        else _CUDAGRAPH_MAX_SHAPES
    )


def graph_buckets_wanted():
    if _BUCKETS_PER_OCTAVE <= 0 or not _WRAPPED_CLASSES or _CUDAGRAPH_STATE["off"] is not None:
        return False
    if _CUDAGRAPH_MODE == "on":
        return True
    session = _pipeline_session()
    if session is not None:
        return _pipeline_pads(session)
    if _quiet_probe() and _CUDAGRAPH_STATE["auto"].get("began"):
        return False
    return (
        _CUDAGRAPH_MODE == "auto"
        and _CUDAGRAPH_STATE["auto"]["phase"] != "off"
        and _auto_platform_reason() is None
        # Context parallel turns auto graphs off at the first probed block: do not pad the batches before it.
        and _auto_cp_reason() is None
    )


def _quiet_layout():
    """Like _quiet_probe, but lasts until the loader is asked again after the verdict: a row's layout must not change."""
    auto = _CUDAGRAPH_STATE["auto"]
    return (
        _CUDAGRAPH_MODE == "auto"
        and auto["moe"]
        and auto["phase"] == "probe"
        and not auto["ddp"]
        and not auto.get("collated", False)
    )


def _quiet_probe():
    """Before the verdict, one process with MoE blocks: no padding once a block ran, no static packed layout."""
    return _quiet_layout() and _CUDAGRAPH_STATE["auto"]["decision"] != "on"


def moe_packed_layout_ok():
    return _CUDAGRAPH_MODE != "auto" or _auto_world() <= 1


def _pack_padded_without_graphs():
    """Keep packing padded rows after auto mode turns graphs off, if packed rows all run the compiled varlen block."""
    if not (_PACK_PADDED and _PACKED_GRAPHS and _WRAPPED_CLASSES):
        return False
    if _quiet_probe():
        return True
    stats = getattr(sys.modules.get(_DISPATCH_MODULE), "PACKED_BLOCK_STATS", None)
    return bool(stats) and stats.get("compiled", 0) > 0 and stats.get("eager", 0) == 0


ROWS_LONGEST_IS_PADDING = set()

_BUCKET_PACKED_KEYS = (
    "packed_seq_lengths",
    "cu_seq_lens_q",
    "cu_seq_lens_k",
    "cu_seqlens",
    "max_length_q",
)


def _padded_to_packed(
    inputs,
    ids,
    mask,
    ignore_index = -100,
):
    if ids.shape[0] < 2 or inputs.get("shift_labels") is not None or mask.is_floating_point():
        return None
    batch, length = ids.shape
    keep = mask.bool()
    lengths = keep.sum(1)
    if (lengths == 0).any() or not torch.equal(
        keep, torch.arange(length, device = mask.device)[None, :] < lengths[:, None]
    ):
        return None
    out = {}
    for key, value in inputs.items():
        if key == "attention_mask":
            continue
        if isinstance(value, torch.Tensor) and tuple(value.shape) == (batch, length):
            out[key] = value[keep].unsqueeze(0)
        elif isinstance(value, torch.Tensor) and (
            (value.dim() >= 2 and length in value.shape[1:])
            or (value.dim() >= 1 and value.shape[0] == batch)
        ):
            return None
        else:
            out[key] = value
    out["position_ids"] = torch.cat(
        [torch.arange(int(n), dtype = torch.long, device = ids.device) for n in lengths.tolist()]
    ).unsqueeze(0)
    out["packed_seq_lengths"] = lengths.to(torch.int32)
    labels = out.get("labels")
    if isinstance(labels, torch.Tensor):
        try:
            from unsloth.utils.packing import mask_packed_boundary_labels
        except Exception:
            return None
        out["labels"] = mask_packed_boundary_labels(
            labels, out["packed_seq_lengths"], ignore_index = ignore_index
        )
    return out


_PACKED_FLASH_DEVICE = {}


def _packed_rows_graphable_here():
    """False where static packed graphs (flash varlen, NVIDIA sm80+) never run: bucketing only adds pad tokens."""
    try:
        if not torch.cuda.is_available():
            return True
        if is_rocm_torch(torch):
            return False
        index = torch.cuda.current_device()
        if index not in _PACKED_FLASH_DEVICE:
            _PACKED_FLASH_DEVICE[index] = (
                torch.cuda.get_device_capability(index)[0] >= 8
                and getattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)()
            )
        return _PACKED_FLASH_DEVICE[index]
    except Exception:
        return True


def _packed_rows_never_static(model):
    """True if any stock layer lacks a static layout; padding would recompile every layer with graphs off."""
    auto, module = _CUDAGRAPH_STATE["auto"], sys.modules.get(_PACKED_MODULE)
    if module is None:
        return False
    known, wrapped = auto.get("stock_layers"), len(_WRAPPED_CLASSES)
    if known is None or known[0]() is not model or known[1] != wrapped:
        known = auto["stock_layers"] = weakref.ref(model), wrapped, _stock_layer_configs(model)
    return any(
        config is None
        or not module._static_enabled(getattr(config, "_attn_implementation", None), moe)
        for config, moe in known[2]
    )


def _stock_layer_configs(model):
    configs = {}
    for layer, _ in _layers(model):
        original = getattr(type(layer).forward, "_unsloth_block_original", None)
        if original is None or layer.__dict__.get("_unsloth_block_mode") == _OFF:
            continue
        if (getattr(original, "__module__", None) or "").startswith("unsloth.models."):
            continue  # packed by prepare_packed_block
        config = getattr(getattr(layer, "self_attn", None), "config", None)
        # Not auto["moe"]: the last loaded model's, unset in mode "on".
        moe = in_moe_model(layer)
        configs[id(config), moe] = config, moe
    return list(configs.values())


def _router_aux_loss_on(model, inputs):
    """TRL sets output_router_logits in compute_loss, after bucketing, so aux_loss_enabled is the earlier signal."""
    trainer = _TRAINER[0]() if _TRAINER[0] is not None else None
    if inputs.get("output_router_logits") or getattr(trainer, "aux_loss_enabled", False):
        return True
    config = getattr(model, "config", None)
    configs = [config]
    try:
        configs.append(config.get_text_config())
    except Exception:
        pass
    return any(bool(getattr(c, "output_router_logits", False)) for c in configs if c is not None)


# Must equal moe_router_aux.ROUTER_REAL_KEY.
_ROUTER_REAL_KEY = "_unsloth_router_real_tokens"
_MOE_AUX_BUCKETS = os.environ.get(
    "UNSLOTH_BLOCK_CUDAGRAPHS_MOE_AUX_BUCKETS", "1"
).strip().lower() not in ("0", "false", "no", "off")


def _router_mask_cuts_pad(model):
    """True when packed router mask hooks cut the logits to the real tokens: no pad document in the aux loss."""
    if not _MOE_AUX_BUCKETS or not isinstance(model, torch.nn.Module):
        return False
    if not model.__dict__.get("_unsloth_packed_rows_hook", False):
        return False
    router = sys.modules.get("unsloth.models.moe_router_aux")
    enabled = getattr(router, "_packed_mask_enabled", None)
    return (
        enabled is not None
        and getattr(router, "ROUTER_REAL_KEY", None) == _ROUTER_REAL_KEY
        and bool(enabled())
        and not router._cp_active()  # its own loss drops the count
    )


def bucket_training_inputs(
    model,
    inputs,
    training = None,
    pack_padded = False,
    ignore_index = -100,
):
    """Pass pack_padded only if the trainer allows packing; training=True for train batches fetched in eval mode."""
    try:
        if not isinstance(inputs, Mapping):
            return inputs
        wanted = graph_buckets_wanted()
        if not wanted and not _pack_padded_without_graphs():
            return inputs
        if training is None:
            training = getattr(model, "training", False)
        if not training:
            return inputs
        ids = inputs.get("input_ids")
        mask = inputs.get("attention_mask")
        if (
            pack_padded
            and _PACK_PADDED
            and _PACKED_GRAPHS
            and isinstance(ids, torch.Tensor)
            and ids.dim() == 2
            and isinstance(mask, torch.Tensor)
            and tuple(mask.shape) == tuple(ids.shape)
            and not any(inputs.get(k) is not None for k in _BUCKET_PACKED_KEYS)
        ):
            converted = _padded_to_packed(inputs, ids, mask, ignore_index)
            if converted is not None:
                BUCKET_STATS["converted"] += 1
                inputs = converted
                ids, mask = inputs["input_ids"], None
        if not wanted:
            return inputs
        lengths = inputs.get("packed_seq_lengths")
        packed = (
            _PACKED_GRAPHS
            and isinstance(lengths, torch.Tensor)
            and lengths.dim() == 1
            and lengths.numel() > 0
            and not lengths.is_floating_point()
            and isinstance(ids, torch.Tensor)
            and ids.dim() == 2
            and ids.shape[0] == 1
            and mask is None
            and isinstance(inputs.get("position_ids"), torch.Tensor)
            and inputs.get("cu_seqlens") is None
        )
        if (
            packed
            and _CUDAGRAPH_MODE == "auto"
            and _auto_world() > 1
            and _dist_packed_refusal() is not None
        ):
            # These rows never get graphs (_auto_observe): padding would only add tokens.
            BUCKET_STATS["kept"] += 1
            return inputs
        if packed and (
            not _packed_rows_graphable_here()
            or _quiet_probe()  # also the rows fetched before the first block ran
            or _packed_rows_never_static(model)
        ):
            BUCKET_STATS["kept"] += 1
            return inputs
        router_real = None
        if packed and _router_aux_loss_on(model, inputs):
            if _quiet_probe() or not _router_mask_cuts_pad(model):
                BUCKET_STATS["kept"] += 1
                return inputs
            router_real = int(ids.shape[1])
        if not packed and (
            not isinstance(ids, torch.Tensor)
            or ids.dim() != 2
            or not isinstance(mask, torch.Tensor)
            or tuple(mask.shape) != tuple(ids.shape)
            or any(inputs.get(k) is not None for k in _BUCKET_PACKED_KEYS)
        ):
            BUCKET_STATS["skipped"] += 1
            return inputs
        batch, length = ids.shape
        target = graph_bucket_length(length)
        # The fast forward truncates input_ids past max_seq_length but not labels; packed rows are exempt.
        limit = None if packed else getattr(model, "max_seq_length", None)
        if target <= length or (isinstance(limit, int) and 0 < limit < target):
            BUCKET_STATS["kept"] += 1
            return inputs
        extra = target - length
        out = dict(inputs)
        for key, value in inputs.items():
            if (
                not isinstance(value, torch.Tensor)
                or value.dim() < 2
                or tuple(value.shape[:2]) != (batch, length)
            ):
                if (
                    isinstance(value, torch.Tensor)
                    and value.dim() >= 2
                    and length in value.shape[1:]
                ):
                    # A seq-sized tensor in an unknown layout (4-D masks): keep the batch as is.
                    BUCKET_STATS["skipped"] += 1
                    return inputs
                continue
            if value.dim() != 2:
                BUCKET_STATS["skipped"] += 1
                return inputs
            if key in ("labels", "shift_labels"):
                fill = ignore_index
            elif key == "input_ids":
                pad = getattr(getattr(model, "config", None), "pad_token_id", None)
                fill = pad if isinstance(pad, int) and pad >= 0 else 0
            elif key == "seq_idx" and packed:
                tail = (value[:, -1:] + 1).expand(batch, extra)
                out[key] = torch.cat([value, tail], dim = 1)
                continue
            elif key == "position_ids" and packed:
                tail = torch.arange(extra, device = value.device, dtype = value.dtype).expand(
                    batch, extra
                )
                out[key] = torch.cat([value, tail], dim = 1)
                continue
            elif key == "position_ids":
                tail = value[:, -1:] + torch.arange(
                    1, extra + 1, device = value.device, dtype = value.dtype
                )
                out[key] = torch.cat([value, tail], dim = 1)
                continue
            else:
                fill = 0
            out[key] = torch.nn.functional.pad(value, (0, extra), value = fill)
        if packed:
            if int(lengths.sum()) != length:
                # A tail already outside the documents (pad_to_multiple_of): keep the row as it is.
                BUCKET_STATS["skipped"] += 1
                return inputs
            out["packed_seq_lengths"] = torch.cat([lengths, lengths.new_tensor([extra])])
            row = tuple(out["packed_seq_lengths"].tolist())
            if extra > max(row[:-1]):
                ROWS_LONGEST_IS_PADDING.add(row)
            for key in ("cu_seq_lens_q", "cu_seq_lens_k"):
                cu = inputs.get(key)
                if isinstance(cu, torch.Tensor) and cu.dim() == 1 and cu.numel() > 0:
                    if int(cu[-1]) != length:
                        BUCKET_STATS["skipped"] += 1
                        return inputs
                    # Trailing empty documents (collator round-up) move behind the pad document.
                    real = int((cu != length).sum()) + 1
                    new = torch.cat([cu[:real], cu.new_tensor([target])])
                    out[key] = torch.cat([new, new[-1:].expand(cu.numel() + 1 - new.numel())])
            for key in ("max_length_q", "max_length_k"):
                if isinstance(inputs.get(key), int):
                    out[key] = max(inputs[key], extra)
            if router_real is not None:
                # The router mask's pre-hook pops this and cuts the logits to the first tokens.
                out[_ROUTER_REAL_KEY] = router_real
                BUCKET_STATS["router_cut"] += 1
            BUCKET_STATS["packed"] += 1
        BUCKET_STATS["padded"] += 1
        BUCKET_STATS["extra_tokens"] += batch * extra
        return out
    except Exception:
        BUCKET_STATS["skipped"] += 1
        return inputs


def _added_label(trainer, batch):
    from unsloth.models.fused_label_smoothing import ignore_index_in_force

    labels = batch.get("labels") if isinstance(batch, Mapping) else None
    index = ignore_index_in_force(trainer, labels)
    # Trainer counts labels != -100 and hands that count to a custom loss: more of another label would change it.
    if index != -100 and callable(getattr(trainer, "compute_loss_func", None)):
        return None
    return index


# A (0, width) tensor in a batch padded for graphs under NEFTune: Accelerate also accepts it where it joins batches.
NOISE_WIDTH_KEY = "_unsloth_width_before_graphs"


def _noise_counts_our_padding(trainer):
    """NEFTune divides its noise by the width of a batch. True where the width before padding cannot reach the step."""
    from ..trainer import _dispatches_batches, _is_streaming_dataset

    args = trainer.args
    if getattr(args, "torch_compile", False):
        return True  # one more compile per noise level
    if getattr(trainer, "_unsloth_pipeline_parallel", None) is not None:
        return True  # as for the rows that stages make (pp_env._to_graph_length)
    # Rank 0 joins the batches of all ranks there, each of another width.
    return getattr(args, "world_size", 1) > 1 and (
        _dispatches_batches(args) or _is_streaming_dataset(getattr(trainer, "train_dataset", None))
    )


def _with_noise_of_rows(training_step):
    @functools.wraps(training_step)
    def step(self, model, inputs, *args, **kwargs):
        before = inputs.pop(NOISE_WIDTH_KEY, None) if isinstance(inputs, dict) else None
        embeddings = None if before is None else self.model.get_input_embeddings()
        alpha = getattr(embeddings, "neftune_noise_alpha", None)
        if alpha is None:
            return training_step(self, model, inputs, *args, **kwargs)
        embeddings.neftune_noise_alpha = alpha * math.sqrt(
            inputs["input_ids"].shape[1] / before.shape[1]
        )
        try:
            return training_step(self, model, inputs, *args, **kwargs)
        finally:
            embeddings.neftune_noise_alpha = alpha

    step._unsloth_keeps_noise = True
    return step


def _keep_noise_of_rows(trainer):
    """Graph padding must not weaken the NEFTune noise of a training step."""
    owner = next(c for c in type(trainer).__mro__ if "training_step" in vars(c))
    if not getattr(owner.training_step, "_unsloth_keeps_noise", False):
        owner.training_step = _with_noise_of_rows(owner.training_step)
    # One set on the trainer before now (run_report, tp_native) still calls the method as it was. Later ones call
    # this one, and auto_fit._drop_previous must find its own on top.
    own = vars(trainer).get("training_step")
    if own is not None and not vars(trainer).get("_unsloth_noise_kept"):
        step = _with_noise_of_rows(lambda self, *args, **kwargs: own(*args, **kwargs))
        trainer.training_step = types.MethodType(step, trainer)
    trainer._unsloth_noise_kept = True


def _adds_noise_now(trainer):
    """Only inside train(): Unsloth's trainers set alpha at init, and the hook handle outlives the hook."""
    return hasattr(trainer, "neftune_hook_handle") and (
        getattr(trainer.model.get_input_embeddings(), "neftune_noise_alpha", None) is not None
    )


class _BucketCollator:
    """Pads nothing in DataLoader workers, which hold a stale copy of the graph state."""

    _unsloth_bucket_collator = True
    _noise = False

    def __init__(self, inner, trainer):
        self.inner = inner
        self._trainer = weakref.ref(trainer)

    def __call__(self, features, *args, **kwargs):
        batch = self.inner(features, *args, **kwargs)
        prefetch = sys.modules.get("unsloth.models._batch_prefetch")
        if prefetch is not None and prefetch.finished_by_trainer(self):
            return batch  # padded when the trainer takes it, by the graph state of that moment
        return self._unsloth_finish_batch(batch)

    def _unsloth_finish_batch(self, batch):
        trainer = self._trainer()
        if trainer is None or torch.utils.data.get_worker_info() is not None:
            return batch
        auto = _CUDAGRAPH_STATE["auto"]
        auto["collated"] = auto["decision"] == "on"
        ignore_index = _added_label(trainer, batch)
        if ignore_index is None:
            BUCKET_STATS["kept"] += 1
            return batch
        padded = bucket_training_inputs(
            getattr(trainer, "model", None),
            batch,
            training = True,
            # Set by the Unsloth SFT trainer from its packing verdict; other trainers never pack.
            pack_padded = getattr(getattr(trainer, "args", None), "_unsloth_pack_padded_ok", False)
            is True,
            ignore_index = ignore_index,
        )
        # Packed rows carry their lengths, which packing._raise_packed_neftune_alpha reads. Only the steps of train()
        # take this key out again.
        if (
            self._noise
            and padded is not batch
            and padded.get("packed_seq_lengths") is None
            and _adds_noise_now(trainer)
        ):
            ids = batch["input_ids"]
            padded[NOISE_WIDTH_KEY] = ids.new_empty((0, ids.shape[1]))
        return padded

    def __getattr__(self, name):
        if name in ("inner", "_trainer"):
            raise AttributeError(name)
        return getattr(self.inner, name)


def install_bucket_collator(trainer):
    """The caller restores `trainer.data_collator` once the dataloader is built."""
    try:
        _TRAINER[0] = weakref.ref(trainer)
        trainer._unsloth_batches_bucketed = False
        _auto_new_run()
        collator = getattr(trainer, "data_collator", None)
        args = getattr(trainer, "args", None)
        noise = bool(getattr(args, "neftune_noise_alpha", None))
        if (
            _BUCKETS_PER_OCTAVE <= 0
            or _CUDAGRAPH_MODE == "off"
            or collator is None
            or getattr(collator, "_unsloth_bucket_collator", False)
            or (getattr(collator, "padding_free", False) and not _PACKED_GRAPHS)
            or int(getattr(args, "dataloader_num_workers", 0) or 0) > 0
            # Stages that take a batch apart pad the rows that they make (pipeline_row_length).
            or getattr(trainer, "_unsloth_pipeline_parallel", None) is not None
            and not getattr(trainer, "_unsloth_stages_share_batch", False)
            or noise
            and _noise_counts_our_padding(trainer)
        ):
            return False
        bucketed = _BucketCollator(collator, trainer)
        if noise:
            _keep_noise_of_rows(trainer)
            bucketed._noise = True
        trainer.data_collator = bucketed
        trainer._unsloth_batches_bucketed = True
        return True
    except Exception:
        return False


_PACKED_NOTE = (
    "Unsloth: UNSLOTH_BLOCK_CUDAGRAPHS=1 does not apply to packed / padding-free rows (their total "
    "length changes every step, so a graph would be recorded per step); blocks run without CUDA graphs."
)
_SHAPES_NOTE = (
    "Unsloth: block CUDA graphs turned off: more than {} distinct batch shapes (variable padded "
    "lengths). Pad every batch to one length (padding='max_length') to keep them, or raise "
    "UNSLOTH_BLOCK_CUDAGRAPHS_MAX_SHAPES."
)


_MIXED_KEEP_NOTE = (
    "Unsloth: block CUDA graphs turned off: some decoder layers keep their activations while others "
    "recompute them (UNSLOTH_BLOCK_CUDAGRAPHS_MIXED_KEEP=off)."
)


# Which layer kind graphs when kept and recomputed layers mix; "kept" crashed on L4 when forced on.
_MIXED_GRAPHS = os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_MIXED_KEEP", "recompute").strip().lower()
if _MIXED_GRAPHS not in ("kept", "recompute", "off"):
    _MIXED_GRAPHS = "recompute"


def _gc_kind(layer):
    if not layer.training:
        return None
    state = layer.__dict__
    if state.get("_unsloth_skip_checkpoint", False):
        return "kept"
    if getattr(layer, "gradient_checkpointing", False):
        return "recompute"
    # gradient_checkpointing_enable(every_n_layers) marks the layers it leaves out (their flag reads False).
    return "kept" if state.get("_unsloth_every_n_skip", False) else None


def _gc_peers(layer):
    """The registered blocks of this layer's model, else every block seen so far."""
    seen = _CUDAGRAPH_STATE["gc_kinds"]
    seen.add(layer)
    refs = _BLOCK_PEERS.get(layer)
    return [m for m in (ref() for ref in refs) if m is not None] if refs else list(seen)


def _checkpoint_keep_mixed(layer):
    """Reads every registered peer, not just the blocks seen."""
    try:
        layers = _gc_peers(layer)
        kinds = {_gc_kind(layer)}
        for m in layers:
            kinds.add(_gc_kind(m))
            if "kept" in kinds and "recompute" in kinds:
                return True
    except TypeError:
        pass
    return False


def _mixed_keep_plain(layer):
    """Layers of the graphed kind only register, which avoids an O(layers) scan."""
    if _gc_kind(layer) != _MIXED_GRAPHS:
        return _checkpoint_keep_mixed(layer)
    try:
        _CUDAGRAPH_STATE["gc_kinds"].add(layer)
    except TypeError:
        pass
    return False


_PACKED_STOCK_NOTE = (
    "Unsloth: packed / padding-free rows run each transformer block uncompiled; only unpacked "
    "batches use the compiled blocks. Without flash varlen (T4, V100, Windows), UNSLOTH_PACKED_BLOCK_EFFICIENT=1 "
    "compiles them too (faster on small models; can raise peak memory)."
)


def _rank0_note(key, message):
    state = _CUDAGRAPH_STATE
    if key in state["notes"]:
        return
    state["notes"].add(key)
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return
    except Exception:
        pass
    print(message, flush = True)


def _graphs_off(reason, message):
    """Every block runs its graphs-off copy from now on; the pool is released at a later call."""
    if _CUDAGRAPH_STATE["off"] is None:
        _CUDAGRAPH_STATE["off"] = reason
        _CUDAGRAPH_STATE["auto"].pop("pending", None)
        _rank0_note("off", message)


def _note_first_graph():
    """Prints the "graphs on" line only once a graph really was recorded."""
    message = _CUDAGRAPH_STATE["auto"].pop("pending", None)
    if message is not None:
        _rank0_note("auto", message)


def _tree_manager(device):
    if device is None:
        return None
    try:
        from torch._inductor import cudagraph_trees
        return cudagraph_trees.get_manager(device, create_if_none_exists = False)
    except Exception:
        return None


def _only_parameters_static(inner_compile):
    """Backward static inputs are parameters and buffers only: a plain recompute moves saved activations each step."""
    names = set()

    def compile(gm, example_inputs, **kwargs):
        static = kwargs.get("static_input_idxs") or ()
        inputs = [n.name for n in gm.graph.nodes if n.op == "placeholder"]
        if not kwargs.get("is_backward", False):
            names.update(inputs[i] for i in static)
        else:
            kwargs["static_input_idxs"] = [i for i in static if inputs[i] in names]
        return inner_compile(gm, example_inputs, **kwargs)

    return compile


def _block_backend(options, recomputed = False):
    """Notes each compile id it builds, so foreign regions behind a graph break are not counted as ours."""
    try:
        from torch._guards import CompileContext

        if recomputed:
            from torch._inductor.compile_fx import compile_fx, compile_fx_inner

        pool = _CUDAGRAPH_STATE["pool"]

        class _BlockInductor(torch._TorchCompileInductorWrapper):
            graph_pool = pool

            def __eq__(self, other):
                # torch < 2.13: an equal backend gets the code compiled before, here for a released pool.
                return super().__eq__(other) and getattr(other, "graph_pool", pool) == pool

            def __call__(
                self,
                *args,
                options = None,
                **kwargs,
            ):
                # options were already applied by the constructor.
                _CUDAGRAPH_STATE["built"].add(CompileContext.current_compile_id())
                if recomputed:
                    patches = {**self.config, **(kwargs.pop("config_patches", None) or {})}
                    # The disk cache ignores `inner`: limit 127 (default 128) keeps this backward apart from an ordinary region's.
                    patches.setdefault("triton.cudagraph_unexpected_rerecord_limit", 127)
                    inner = _only_parameters_static(compile_fx_inner)
                    return compile_fx(*args, inner_compile = inner, config_patches = patches)
                return super().__call__(*args, **kwargs)

        return _BlockInductor(None, options, None)
    except Exception:
        return None


def _graphed_call(compiled, device, *args, **kwargs):
    """Records the compile ids of tree functions this block built, so release knows the pool is ours."""
    managers = _CUDAGRAPH_STATE["managers"]
    manager = managers.get(device)
    if manager is None and device not in _CUDAGRAPH_STATE["outside"]:
        try:
            _CUDAGRAPH_STATE["outside"][device] = _outside_torch(device)
        except Exception:
            pass
    if manager is None:
        # The manager may predate the first block call (another region made it).
        manager = _tree_manager(device)
        if manager is not None:
            managers[device] = manager
    before = len(manager.ids_to_funcs) if manager is not None else 0
    out = _mark_block_outputs(compiled(*args, **kwargs))
    if manager is None:
        manager = _tree_manager(device)
        if manager is None:
            return out
        managers[device] = manager
    if len(manager.ids_to_funcs) > before:
        built = _CUDAGRAPH_STATE["built"]
        cids = (manager.id_to_compile_id.get(i) for i in list(manager.ids_to_funcs)[before:])
        _CUDAGRAPH_STATE["ours"].update(cid for cid in cids if cid is not None and cid in built)
    return out


_BLOCK_NODE = "_unsloth_graphed_block"


def _note_kept_backward(out):
    """Track a kept layer's graphed call until its backward starts: its saved tensors live in the pool until then."""
    import torch.utils._pytree as pytree

    for x in pytree.tree_leaves(out):
        node = x.grad_fn if torch.is_tensor(x) else None
        if node is None:
            continue
        kept = _CUDAGRAPH_STATE["kept"]
        try:
            kept.add(node)
        except TypeError:
            return out
        ref = weakref.ref(node)

        def started(grad_outputs):
            n = ref()
            if n is not None:
                kept.discard(n)

        node.register_prehook(started)
        return out
    return out


def _kept_backward_manager(hidden_states):
    """A recompute's backward graph clears the tree's one pending flag, which would free kept layers' activations."""
    if not _CUDAGRAPH_STATE["kept"] or torch._C._current_graph_task_id() == -1:
        return None
    device = hidden_states.device.index if hidden_states.is_cuda else None
    manager = _CUDAGRAPH_STATE["managers"].get(device)
    if manager is None or not hasattr(manager, "running_forwards_with_pending_backwards"):
        return None
    return manager


def _mark_block_outputs(out):
    """Tag a graphed block's autograd nodes, so a later block's input gradient check can stop there."""
    import torch.utils._pytree as pytree

    for x in pytree.tree_leaves(out):
        if torch.is_tensor(x) and x.grad_fn is not None:
            x.grad_fn.metadata[_BLOCK_NODE] = True
    return out


def _pool_release_verdict(managers, ours):
    """ "foreign": another torch.compile region records into the tree, and resetting would break it."""
    for manager in managers:
        if any(cid is None or cid not in ours for cid in manager.id_to_compile_id.values()):
            return "foreign"
    for manager in managers:
        if manager.running_forwards_with_pending_backwards:
            return "pending"
        if manager.live_cudagraph_pool_storages_in_curr_execution():
            return "pending"
    return "ok"


def _release_graph_pool():
    """Reset only when every tree function is ours: a foreign one called afterwards fails."""
    state = _CUDAGRAPH_STATE
    if state["release"] is not None:
        return
    try:
        from torch._inductor import cudagraph_trees
        containers = cudagraph_trees.get_obj(cudagraph_trees.local, "tree_manager_containers")
        managers = [c.tree_manager for c in list(containers.values()) if c.tree_manager is not None]
    except Exception:
        state["release"] = "kept"
        return
    if not managers:
        state["release"] = "done"  # nothing was recorded
        return
    verdict = _pool_release_verdict(managers, state["ours"])
    if verdict == "pending":
        return
    if verdict == "foreign":
        state["release"] = "kept"
        _rank0_note(
            "kept",
            "Unsloth: block CUDA graphs are off; their memory pool stays allocated because another "
            "compiled region records into the same CUDA graph tree.",
        )
        return
    devices = sorted(state["managers"])
    before = sum(torch.cuda.memory_reserved(d) for d in devices)
    cudagraph_trees.reset_cudagraph_trees()
    state["pool"] += 1
    state["kept_tokens"] = 0
    state["shapes"].clear()
    state["outside"].clear()
    torch.cuda.empty_cache()
    freed = before - sum(torch.cuda.memory_reserved(d) for d in devices)
    state["release"] = "done"
    state["managers"].clear()
    state["recorded_by"].clear()
    _rank0_note(
        "released",
        f"Unsloth: released the block CUDA graph pool ({max(freed, 0) / 2**30:.2f} GiB reserved freed).",
    )


def free_graph_pool(why):
    """False when there is no pool or it cannot be released."""
    state = _CUDAGRAPH_STATE
    if state["off"] is not None or not state["managers"]:
        return False
    _graphs_off("memory", f"Unsloth: block CUDA graphs turned off: {why}.")
    _release_graph_pool()
    return state["release"] == "done"


# Block calls outside training steps (the packed-row self-check) never decide CUDA graphs.
_AUTO_QUIET = [0]
_QUIET_STOCK = [False]


@contextlib.contextmanager
def graphs_quiet(stock = False):
    """stock: nothing runs compiled, except in a plain graphs_quiet() inside."""
    before = _QUIET_STOCK[0]
    _AUTO_QUIET[0] += 1
    _QUIET_STOCK[0] = stock
    try:
        with (
            contextlib.nullcontext()
            if stock == before
            else torch.compiler.set_stance("force_eager" if stock else "default")
        ):
            yield
    finally:
        _AUTO_QUIET[0] -= 1
        _QUIET_STOCK[0] = before


def compiled_block_kinds(model):
    kinds = {}
    for module in model.modules():
        if type(module) in _WRAPPED_CLASSES and module.__dict__.get("_unsloth_block_mode") != _OFF:
            kinds.setdefault((type(module), _layer_kind(module)), module)
    return list(kinds.values())


_HF_FLASH_KWARGS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")


def _hf_static_varlen(layer, hidden_states, kwargs):
    """Static varlen inputs must join the kwargs before the trial, the graph decision and the graph key."""
    if not (_PACKED_GRAPHS and _HF_PACKED_GRAPHS):
        return kwargs
    # Auto mode never records graphs on ROCm: joining there only raises the first step's peak memory.
    if _CUDAGRAPH_MODE != "on" and is_rocm_torch(torch):
        return kwargs
    module = sys.modules.get(_PACKED_MODULE)
    if getattr(module, "BLOCK_VARLEN_KWARG", None) != _HF_VARLEN_KWARG:
        return kwargs
    try:
        varlen = module.block_varlen_kwargs(layer, hidden_states, kwargs)
    except Exception:
        return kwargs
    if varlen is None:
        return kwargs
    if not isinstance(varlen, tuple) or any(
        getattr(layer, name, None) is not None for name in ("linear_attn", "mamba", "mixer")
    ):
        # What _run would add: joined here once instead of looked up again per call.
        return {**kwargs, _HF_VARLEN_KWARG: varlen}
    # Only flash attention reads these; kept on some rows only, they make dynamo compile every layer kind again.
    out = {k: v for k, v in kwargs.items() if k not in _HF_FLASH_KWARGS}
    out[_HF_VARLEN_KWARG] = varlen
    return out


def _hf_packed_graphable(kwargs):
    """packed_seq_lengths may stay: the attention wrapper needs it for dtype handling."""
    static = getattr(sys.modules.get(_PACKED_MODULE), "block_varlen_static", None)
    return (
        _PACKED_GRAPHS
        and _HF_PACKED_GRAPHS
        and static is not None
        and static(kwargs.get(_HF_VARLEN_KWARG))
        and all(kwargs.get(k) is None for k in ("cu_seq_lens_q", "cu_seq_lens_k", "cu_seqlens"))
    )


def _packed_graphable(kwargs):
    if kwargs.get(_HF_VARLEN_KWARG) is not None:
        return _hf_packed_graphable(kwargs)
    prepared = kwargs.get(_PACKED_BLOCK_KWARG)
    if (
        not _PACKED_GRAPHS
        or not isinstance(prepared, tuple)
        or len(prepared) != 2
        or kwargs.get("packed_seq_lengths") is not None
        or kwargs.get("cu_seqlens") is not None
    ):
        return False
    static = getattr(sys.modules.get(_DISPATCH_MODULE), "packed_row_static", None)
    return static is not None and static(prepared[0])


def _graph_key(hidden_states, kwargs):
    shape = tuple(hidden_states.shape)
    prepared = kwargs.get(_PACKED_BLOCK_KWARG)
    if prepared is None:
        prepared = kwargs.get(_HF_VARLEN_KWARG)
    if isinstance(prepared, tuple) and len(prepared) == 2 and isinstance(prepared[0], torch.Tensor):
        return shape + (prepared[0].shape[0],)
    return shape


def _packed_kwargs(kwargs):
    get = kwargs.get
    return (
        get("packed_seq_lengths") is not None
        or get(_PACKED_BLOCK_KWARG) is not None
        or get(_HF_VARLEN_KWARG) is not None
        or get("cu_seq_lens_q") is not None
        or get("cu_seq_lens_k") is not None
        or get("cu_seqlens") is not None
    )


def _grad_side_inputs(args, kwargs):
    """Only hidden_states is guarded (_CloneGrad): another input's grad sits in pool memory the next replay overwrites."""
    stack, seen = [*args, *kwargs.values()], set()
    while stack:
        value = stack.pop()
        if isinstance(value, torch.Tensor):
            if value.requires_grad:
                return True
        elif isinstance(value, (tuple, list, Mapping)) and id(value) not in seen:
            seen.add(id(value))
            stack.extend(value.values() if isinstance(value, Mapping) else value)
    return False


_SHARED_KV_KWARG = "shared_kv_states"


def _shared_kv_entries(shared):
    if not isinstance(shared, Mapping) and not (
        hasattr(shared, "items") and hasattr(shared, "update")
    ):
        return None
    entries = []
    try:
        items = list(shared.items())
    except Exception:
        return None
    for key, value in items:
        if key == _SHARED_KV_LEAVES_KEY:
            continue  # unsloth_zoo's reentrant-checkpoint leaves, not K/V
        values = value if isinstance(value, (tuple, list)) else (value,)
        if not all(v is None or isinstance(v, torch.Tensor) for v in values):
            return None
        entries.append((key, value))
    return entries


def _shared_kv_before(kwargs):
    shared = kwargs.get(_SHARED_KV_KWARG)
    entries = _shared_kv_entries(shared) if shared is not None else None
    return None if entries is None else (shared, dict(entries))


def _shared_kv_out_of_pool(before):
    """Copy K/V out of graph pool memory: under checkpointing the next generation frees it."""
    if before is None:
        return
    shared, seen = before
    wrote = False
    for key, value in _shared_kv_entries(shared) or ():
        if key in seen and seen[key] is value:
            continue
        shared[key] = _clone_outputs(value)
        wrote = True
    if wrote:
        _CUDAGRAPH_STATE["shared_kv_writes"] = _CUDAGRAPH_STATE.get("shared_kv_writes", 0) + 1


# Bumped on every module / parameter registration (PEFT add_adapter), so cached parameter lists are rebuilt.
_PARAMS_GEN = [None]


def _bump_params_gen(*args):
    _PARAMS_GEN[0] += 1


def _watch_registrations():
    if _PARAMS_GEN[0] is not None:
        return
    from torch.nn.modules import module as nn_module

    names = (
        "register_module_module_registration_hook",
        "register_module_parameter_registration_hook",
    )
    registers = [getattr(nn_module, name, None) for name in names]
    if any(register is None for register in registers):
        _PARAMS_GEN[0] = False
        return
    _PARAMS_GEN[0] = 0
    for register in registers:
        register(_bump_params_gen)


def _block_params(layer):
    d = layer.__dict__
    params = d.get("_unsloth_block_params")
    _watch_registrations()
    gen = _PARAMS_GEN[0]
    if params is None or (gen is not False and d.get("_unsloth_block_params_gen") != gen):
        params = d["_unsloth_block_params"] = list(layer.parameters())
        d["_unsloth_block_params_gen"] = gen
    return params


def _trainable(layer):
    return any(p.requires_grad for p in _block_params(layer))


# The grad-mode trial before a checkpointed block's first no-grad call stands in for the recompute.
_IN_TRIAL = [False]


def _same(tensor):
    return tensor


def _detached(tensor):
    # Returning the input itself would make a gc-invisible cycle that keeps trial forwards alive.
    return tensor.detach()


def _layer_records():
    lists = []
    try:
        from transformers.utils.output_capturing import _active_collector
        collected = _active_collector.get()
    except Exception:
        collected = None
    if isinstance(collected, dict):
        lists += [v for v in collected.values() if type(v) is list]
    lists += [
        host.router_logits for host in list(ROUTER_COLLECTORS) if host.router_logits is not None
    ]
    # First-pass expert routing that a checkpoint recompute reuses, in call order.
    routing = getattr(
        sys.modules.get("unsloth_zoo.gradient_checkpointing"), "_GC_ROUTING_TLS", None
    )
    frame = getattr(routing, "frame", None)
    if frame is not None and not frame.replaying:
        lists += [frame.entries, frame.selections]
    return [(values, len(values)) for values in lists]


def _is_capture_wrapper(fn):
    # functools.wraps copies __qualname__, not the code object's.
    code = getattr(fn, "__code__", None)
    qual = getattr(code, "co_qualname", None)
    if qual is None:
        qual = "make_capture_wrapper" if getattr(code, "co_name", "") == "wrapped_forward" else ""
    return hasattr(fn, "__wrapped__") and "make_capture_wrapper" in qual


def _wrapper_records(layer):
    found = {}
    for module in layer.modules():
        fn = getattr(module, "forward", None)
        while _is_capture_wrapper(fn):
            cells = dict(zip(fn.__code__.co_freevars, fn.__closure__ or ()))
            cell = cells.get("collected_outputs")
            if cell is not None and isinstance(cell.cell_contents, dict):
                found[id(cell.cell_contents)] = cell.cell_contents
            fn = fn.__wrapped__
    return [(values, dict(values)) for values in found.values()]


class _Attempt:
    def __init__(self, layer, hidden_states):
        self.records = _layer_records()
        self.wrapper_records = _wrapper_records(layer)
        self.device = hidden_states.device if hidden_states.is_cuda else None
        self.cpu = torch.get_rng_state()
        self.cuda = None if self.device is None else torch.cuda.get_rng_state(self.device)

    def undo(self):
        for values, length in self.records:
            del values[length:]
        for values, before in self.wrapper_records:
            values.clear()
            values.update(before)
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state(self.cuda, self.device)


@contextlib.contextmanager
def _no_output_capture(layer):
    """Hide the trial from transformers output recording: an extra router_logits entry skews the aux loss."""
    swapped = []
    for module in layer.modules():
        # Not the instance dict: transformers 4.x capture wrappers may sit behind a class-level forward.
        fn = getattr(module, "forward", None)
        if _is_capture_wrapper(fn):
            swapped.append((module, fn))
            module.forward = fn.__wrapped__
    # The collector stays live and is trimmed after: hiding it (None) compiles a graph no real call reuses.
    lists = _layer_records()
    try:
        yield
    finally:
        for values, length in lists:
            del values[length:]
        for module, fn in swapped:
            module.forward = fn


# output_hidden_states hands block outputs to the caller, who may keep them past the generation.
_HIDDEN_STATES_EXPOSED = [False]


ROUTER_COLLECTORS = weakref.WeakSet()
_NO_SCRATCH = contextlib.nullcontext()


@contextlib.contextmanager
def _router_scratch(layer):
    """Dynamo guards a real list's length, so use a scratch list; recomputes must keep the forward's layout."""
    recompute = torch._C._current_graph_task_id() != -1
    hosts = [(host, host.router_logits) for host in list(ROUTER_COLLECTORS)]
    if not recompute:
        layer.__dict__["_unsloth_block_router_layout"] = {
            id(host): real is not None for host, real in hosts
        }
    layout = layer.__dict__.get("_unsloth_block_router_layout") or {}
    for host, real in hosts:
        host.router_logits = [] if layout.get(id(host), real is not None) else None
    try:
        yield
    finally:
        for host, real in hosts:
            captured, host.router_logits = host.router_logits, real
            if real is not None and captured and not recompute and not _IN_TRIAL[0]:
                real.extend(captured)


def _note_hidden_states_exposed(module, args, kwargs):
    want = kwargs.get("output_hidden_states")
    if want is None:
        want = getattr(getattr(module, "config", None), "output_hidden_states", False)
    _HIDDEN_STATES_EXPOSED[0] = bool(want)


def _watch_hidden_states(model):
    modules = dict(model.named_modules())
    lists = {id(layer_list) for layer_list in _layer_lists(model)}
    owners = [model]
    for name, module in modules.items():
        if id(module) in lists and "." in name:
            owners.append(modules[name.rsplit(".", 1)[0]])
    for owner in owners:
        if not owner.__dict__.get("_unsloth_watch_hidden_states", False):
            owner.__dict__["_unsloth_watch_hidden_states"] = True
            owner.register_forward_pre_hook(_note_hidden_states_exposed, with_kwargs = True)


def _pool_outputs_stay_valid(layer, hidden_states):
    """Grad-mode calls outside backward leave a forward pending, so their outputs stay valid in the pool."""
    return (
        not _IN_TRIAL[0]
        and not _HIDDEN_STATES_EXPOSED[0]
        and torch.is_grad_enabled()
        and torch._C._current_graph_task_id() == -1
        and (hidden_states.requires_grad or _trainable(layer))
    )


def _input_grad_must_leave_pool(hidden_states):
    """True when the input grad outlives its generation: a leaf .grad or a checkpoint backward."""
    if not hidden_states.requires_grad:
        return False
    node = hidden_states.grad_fn
    if node is None:
        return True  # leaf: its .grad would be pool memory
    # (node, fresh): fresh once the path passed an op whose backward allocates its input gradient.
    stack, seen = [(node, False)], 0
    while stack:
        node, fresh = stack.pop()
        seen += 1
        if seen > 32:
            return True
        name = type(node).__name__
        if name.startswith("CompiledFunction") and node.metadata.get(_BLOCK_NODE, False):
            continue  # the previous block's region: its own call decided its input gradient
        if isinstance(node, torch.autograd.function.BackwardCFunction):
            forward_cls = getattr(node, "_forward_cls", None)
            if not (isinstance(forward_cls, type) and issubclass(forward_cls, _CloneGrad)):
                return True  # a checkpoint (or other Python autograd Function) may recompute first
        if name == "AccumulateGrad" and not fresh:
            return True  # a view / add of a leaf (inputs_embeds = param.view(...)) keeps the pool gradient
        allocates = name.startswith(_ALLOCATING_BACKWARD)
        for i, (n, _) in enumerate(node.next_functions):
            if n is None:
                continue
            edge_fresh = fresh or allocates
            if allocates and i == 0 and name.startswith(_ADDITIVE_BACKWARD):
                # addmm/baddbmm pass grad through unless broadcast, which gets new storage.
                full = 3 if name.startswith("Baddbmm") else 2
                variable = getattr(n, "variable", None)
                edge_fresh = fresh or (variable is not None and variable.dim() < full)
            stack.append((n, edge_fresh))
    return False


_ADDITIVE_BACKWARD = ("AddmmBackward", "BaddbmmBackward")


# Backward ops that allocate fresh storage for the input gradient (not a view, add or cat).
_ALLOCATING_BACKWARD = (
    "MmBackward",
    "AddmmBackward",
    "BmmBackward",
    "BaddbmmBackward",
    "MulBackward",
    "DivBackward",
    "EmbeddingBackward",
    "EmbeddingDenseBackward",
    "NativeLayerNormBackward",
    "FusedRmsNormBackward",
    "SoftmaxBackward",
    "SiluBackward",
    "GeluBackward",
    "IndexBackward",
    "SliceBackward",
    "SelectBackward",
    "ConvolutionBackward",
)


class _CloneGrad(torch.autograd.Function):
    """Identity; backward copies the input gradient out of the CUDA graph pool."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad.clone()


# The grad-mode view must carry these dim markings, or a later marked input fails a guard.
_DIM_MARK_ATTRS = (
    "_dynamo_dynamic_indices",
    "_dynamo_weak_dynamic_indices",
    "_dynamo_unbacked_indices",
    "_dynamo_strict_unbacked_indices",
    "_dynamo_static_indices",
    "_dynamo_dynamic_range",
    "_dynamo_hint_overrides",
    "_dynamo_shape_ids",
    "_dynamo_unbacked_bounds",
    "_specialize_on",
    "_has_dynamo_dim_marking",
)


def _clone_grad(x, clone = True):
    # Always a view: Dynamo guards a view's base, so a plain input after a view recompiles.
    out = _CloneGrad.apply(x) if clone else x.view_as(x)
    for name in _DIM_MARK_ATTRS:
        value = getattr(x, name, None)
        if value is not None:
            setattr(out, name, value.copy() if hasattr(value, "copy") else value)
    return out


def _clone_outputs(out):
    import torch.utils._pytree as pytree
    return pytree.tree_map(lambda x: x.clone() if torch.is_tensor(x) else x, out)


def _drop_pool_grad_fns(out):
    """Replays return the same tensors for good: a leftover grad_fn would pin that recompute's inputs."""
    import torch.utils._pytree as pytree
    for x in pytree.tree_leaves(out):
        if torch.is_tensor(x) and x.grad_fn is not None and not x._is_view():
            x.detach_()


def _pool_grad_hook(param):
    ref = weakref.ref(param)

    def hook(grad):
        # Pool released (graphs off, no graphed backward pending): the gradient is fresh memory.
        if _CUDAGRAPH_STATE["release"] == "done":
            return None
        p = ref()
        if grad is None or p is None or p.grad is not None:
            return None
        return grad.clone()

    return hook


def _param_grads_out_of_pool(layer):
    """Hooks copy a first .grad out of pool memory; each grad-mode call rechecks requires_grad, as PEFT flips it."""
    if not torch.is_grad_enabled():
        return
    hooked = layer.__dict__.get("_unsloth_block_grad_hooks")
    if not isinstance(hooked, dict):
        hooked = layer.__dict__["_unsloth_block_grad_hooks"] = {}
    for param in _block_params(layer):
        if param.requires_grad:
            seen = hooked.get(id(param))
            if seen is None or seen[0]() is not param:
                handle = param.register_hook(_pool_grad_hook(param))
                hooked[id(param)] = (weakref.ref(param), handle)


def _drop_param_grad_hooks(layer):
    hooked = layer.__dict__.pop("_unsloth_block_grad_hooks", None)
    if isinstance(hooked, dict):
        for _, handle in hooked.values():
            handle.remove()


def _graphed_backward_pending():
    """True while any cudagraph tree may still replay a backward (unknown counts as pending)."""
    try:
        from torch._inductor import cudagraph_trees
        containers = cudagraph_trees.get_obj(cudagraph_trees.local, "tree_manager_containers")
        for c in list(containers.values()):
            m = c.tree_manager
            if m is not None and (
                m.running_forwards_with_pending_backwards
                or m.live_cudagraph_pool_storages_in_curr_execution()
            ):
                return True
    except Exception:
        return True
    return False


def _after_graphs_off(layer):
    """Free the pool once no graphed backward is pending, then drop this layer's grad copy hooks."""
    if _CUDAGRAPH_STATE["off"] is None:
        return
    if _CUDAGRAPH_STATE["release"] is None:
        _release_graph_pool()
    session = _CUDAGRAPH_STATE["auto"]["ddp"]
    release = _CUDAGRAPH_STATE["release"]
    if (
        session
        and session.get("kept")
        and (release == "done" or (release == "kept" and not _graphed_backward_pending()))
    ):
        # "kept" skips _pool_release_verdict's pending check: a pending backward still reads these addresses.
        session["kept"] = False
        _keep_gathered(session, False)
    if _CUDAGRAPH_STATE["release"] == "done" and "_unsloth_block_grad_hooks" in layer.__dict__:
        _drop_param_grad_hooks(layer)


def _in_nonreentrant_checkpoint():
    """Non-reentrant checkpoint frees recomputed inputs mid graph recording, which cudagraph trees refuse."""
    if _IN_TRIAL[0] == "nonreentrant":
        return True
    try:
        hooks = _top_saved_tensor_hooks(False)
    except Exception:
        return False
    # The trial's own hook pair is only pushed inside a non-reentrant checkpoint.
    return bool(hooks) and (
        getattr(hooks[0], "__module__", None) == "torch.utils.checkpoint"
        or (hooks[0] is _detached and hooks[1] is _same)
    )


# Non-reentrant checkpoint: grad-mode forward and backward take graphs, not the recompute (frees inputs early).
_NONREENTRANT_GRAPHS = (
    os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_NONREENTRANT", "auto").strip().lower()
)


def _nonreentrant_graphs(layer):
    if _NONREENTRANT_GRAPHS in ("0", "false", "no", "off"):
        return False
    return _NONREENTRANT_GRAPHS != "auto" or in_moe_model(layer)


def _nonreentrant_refuses(layer):
    return _in_nonreentrant_checkpoint() and (
        not _nonreentrant_graphs(layer)
        or bool(_IN_TRIAL[0])
        or not torch.is_grad_enabled()
        or torch._C._current_graph_task_id() != -1
    )


# 16-bit/NF4 MoE: graph grad-mode only (no-grad gave NaN). Auto needs zoo's GEMM; torch's copies to host.
_MOE_GRAPHS_MODE = os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_MOE", "auto").strip().lower()
_MOE_GRAPHS = _MOE_GRAPHS_MODE not in ("0", "false", "no", "off")
_MOE_GRAPHS_FORCE = _MOE_GRAPHS_MODE in ("1", "true", "yes", "on", "force")
_MOE_GRAPHS_4BIT = os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_MOE_4BIT", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
# Diagnosis only: graph the no-grad pass too.
_MOE_NO_GRAD_GRAPHS = os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_MOE_NO_GRAD", "0").strip() == "1"
_MOE_GRAPHS_MIN_TORCH = "2.13"
_MOE_GRAPHS_PROVEN_CAPS = ((8, 0), (8, 6), (8, 9), (12, 0))
# GPU capabilities where graphed NF4 experts were measured exact.
_MOE_4BIT_PROVEN_CAPS = ((8, 0), (8, 6), (8, 9), (12, 0))
_MOE_TRITON_KINDS = ("lora", "many", "mid", "few")


def _moe_layer(layer):
    moe = layer.__dict__.get("_unsloth_block_graphs_moe")
    if moe is None:
        # "experts" child: transformers 4.57 DeepSeek-V2 / V3, GLM4-MoE have no num_experts.
        moe = any(
            _experts_of(m) is not None
            or m._modules.get("experts") is not None
            or (hasattr(m, "num_experts") and hasattr(m, "experts"))
            for m in layer.modules()
        )
        layer.__dict__["_unsloth_block_graphs_moe"] = moe
    return moe


def in_moe_model(layer):
    """Includes a MoE model's dense blocks: left out, one ends every block's graphs."""
    return _moe_layer(layer) or any(map(_moe_layer, _block_peers(layer)))


def _nf4_expert_stack(tensor):
    """A frozen bitsandbytes NF4 stack of experts ([E, a, b] before packing)."""
    if type(tensor).__name__ != "Params4bit" or tensor.requires_grad:
        return False
    state = getattr(tensor, "quant_state", None)
    if state is None or getattr(state, "quant_type", None) != "nf4":
        return False
    shape = getattr(tensor, "_original_shape", None) or getattr(state, "shape", None)
    return shape is not None and len(shape) == 3


def _moe_expert_kind(layer):
    """ "16bit", "nf4" (some stacks NF4, the rest 16-bit) or None (other quantized experts)."""
    kind = layer.__dict__.get("_unsloth_block_graphs_moe_kind", False)
    if kind is False:
        kind = "16bit"
        for module in layer.modules():
            if _experts_of(module) is None and module._modules.get("experts") is None:
                continue
            for tensor in (*module.parameters(), *module.buffers()):
                if _nf4_expert_stack(tensor):
                    kind = "nf4"
                elif (
                    type(tensor).__name__ in ("Params4bit", "Int8Params")
                    or not tensor.is_floating_point()
                    or tensor.element_size() < 2
                    or hasattr(tensor, "quant_state")
                ):
                    kind = None
                    break
            if kind is None:
                break
        layer.__dict__["_unsloth_block_graphs_moe_kind"] = kind
    return kind


def _moe_4bit_reason(layer):
    why = layer.__dict__.get("_unsloth_block_graphs_moe_4bit", False)
    if why is False:
        why = _moe_4bit_reason_uncached()
        layer.__dict__["_unsloth_block_graphs_moe_4bit"] = why
    return why


def _moe_4bit_reason_uncached():
    if not _MOE_GRAPHS_4BIT:
        return "quantized MoE experts"
    env = os.environ.get
    chunk = env("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "0").strip()
    if (
        # Selective / chunked dequant plan from host token counts.
        env("UNSLOTH_MOE_SELECTIVE_DEQUANT", "0").strip() == "1"
        or (chunk.isdigit() and int(chunk) > 0)
        # The traced expert cache decodes eagerly behind a graph break on every call.
        or env("UNSLOTH_MOE_EXPERT_CACHE_TRACED", "0").strip() == "1"
        # The pinned replay reads free memory on every replay.
        or env("UNSLOTH_MOE_GC_REPLAY_PIN", "0").strip() == "1"
        # In-op fused / dequant choice: a cudagraph-unsafe op that may read group bounds on the host.
        or (
            env("UNSLOTH_MOE_NF4_FUSED", "").strip().lower() == "auto"
            and env("UNSLOTH_MOE_NF4_AUTO_IN_OP", "1").strip() != "0"
        )
    ):
        return "quantized MoE experts (host-planned dequant)"
    return None


def _moe_graphs_static_reason(layer):
    if not _moe_layer(layer):
        return None
    if not _MOE_GRAPHS:
        return "MoE layer"
    from packaging.version import Version

    if Version(torch.__version__.split("+")[0]) < Version(_MOE_GRAPHS_MIN_TORCH):
        return "MoE layer"
    kind = _moe_expert_kind(layer)
    if kind is None:
        return "quantized MoE experts"
    if kind == "nf4":
        why = _moe_4bit_reason(layer)
        if why is not None:
            return why
    if not _MOE_GRAPHS_FORCE:
        return _moe_gemm_reason(layer)
    return None


def _moe_expert_device(layer):
    for module in layer.modules():
        if _experts_of(module) is None and module._modules.get("experts") is None:
            continue
        for tensor in (*module.parameters(), *module.buffers()):
            return tensor.device
    return None


def _moe_gemm_reason(layer):
    why = layer.__dict__.get("_unsloth_block_graphs_moe_gemm", False)
    if why is False:
        why = _moe_gemm_reason_uncached(layer)
        layer.__dict__["_unsloth_block_graphs_moe_gemm"] = why
    return why


def _moe_fused_experts(layer):
    found = False
    for module in layer.modules():
        child = module._modules.get("experts")
        if child is None:
            continue
        experts = _experts_of(child)
        stacks = experts._parameters if experts is not None else {}
        if not any(
            stacks.get(name) is not None
            and (stacks[name].dim() == 3 or _nf4_expert_stack(stacks[name]))
            for name in ("gate_up_proj", "down_proj")
        ):
            return False
        found = True
    return found


def _moe_gemm_reason_uncached(layer):
    if not _moe_fused_experts(layer):
        return "MoE layer (per-expert loop)"
    device = _moe_expert_device(layer)
    if device is None or device.type != "cuda" or is_rocm_torch(torch):
        return "MoE layer"
    index = device.index if device.index is not None else torch.cuda.current_device()
    cap = tuple(torch.cuda.get_device_capability(index))
    if cap not in _MOE_GRAPHS_PROVEN_CAPS:
        return f"MoE layer (sm_{cap[0]}{cap[1]} unproven)"
    if _moe_expert_kind(layer) == "nf4" and cap not in _MOE_4BIT_PROVEN_CAPS:
        return f"quantized MoE experts (sm_{cap[0]}{cap[1]} unproven)"
    try:
        from unsloth_zoo.temporary_patches import moe_utils
    except Exception:
        return "MoE layer"
    rows = getattr(moe_utils, "_triton_grouped_mm_max_rows", None)
    backend = getattr(moe_utils, "select_moe_backend", None)
    if rows is None or backend is None:
        return "MoE layer"
    try:
        if backend() != "grouped_mm":
            return "MoE layer (MoE backend)"
        if any(rows(index, kind) == 0 for kind in _MOE_TRITON_KINDS):
            return "MoE layer (torch grouped GEMM)"
    except Exception:
        return "MoE layer"
    for module in layer.modules():
        if _experts_of(module) is None and module._modules.get("experts") is None:
            continue
        for name, param in module.named_parameters():
            if param.requires_grad and "lora_" not in name:
                return "MoE layer (trainable experts)"
    return None


def _graphs_unsafe_moe(layer, note = True):
    if not _moe_layer(layer):
        return False
    why = _moe_graphs_static_reason(layer)
    if why is None and (_MOE_NO_GRAD_GRAPHS or torch.is_grad_enabled()):
        return False
    if note:
        if why is None:
            _rank0_note(
                "moe_no_grad",
                "Unsloth: block CUDA graphs skip MoE layers in no-grad calls (the first pass of gradient "
                "checkpointing); their grad-mode calls and recomputes use graphs.",
            )
        else:
            _rank0_note(
                "moe",
                "Unsloth: block CUDA graphs skip MoE layers; they run compiled without graphs.",
            )
    return True


def _graphs_unsafe_tensor_parallel(layer, note = True):
    """Tensor parallel gradients live in graph memory the next replay reuses, so the optimizer step raises."""
    split = layer.__dict__.get("_unsloth_block_graphs_tp")
    if split is None:
        split = any("_unsloth_tp_kind" in m.__dict__ for m in layer.modules())
        layer.__dict__["_unsloth_block_graphs_tp"] = split
    if split and note:
        _rank0_note(
            "tensor_parallel",
            "Unsloth: block CUDA graphs do not support tensor parallel layers (UNSLOTH_BLOCK_CUDAGRAPHS=1 is "
            "ignored); they run compiled without graphs.",
        )
    return split


def _graphs_unsafe_int8(layer, note = True):
    """bitsandbytes int8 layers run behind graph breaks that split a block into many small, slower graphs."""
    int8 = layer.__dict__.get("_unsloth_block_graphs_int8")
    if int8 is None:
        # _parameters, not .weight: a packed GGUF linear's weight property dequantizes the projection.
        int8 = any(
            type(m).__name__ == "Linear8bitLt"
            or type(m._parameters.get("weight")).__name__ == "Int8Params"
            for m in layer.modules()
        )
        layer.__dict__["_unsloth_block_graphs_int8"] = int8
    if int8 and note:
        _rank0_note(
            "int8",
            "Unsloth: block CUDA graphs skip bitsandbytes 8-bit layers (no faster with graphs); they run "
            "compiled without graphs. load_in_8bit = 'int8' (Unsloth's int8 base) can take graphs.",
        )
    return int8


@functools.lru_cache(maxsize = None)
def _cut_graphs_keep_results():
    """Older unsloth_zoo lacks the module: 4-bit DoRA with graphs trained with a NaN loss there."""
    try:
        from unsloth_zoo.inductor_partition_outputs import patch_inductor_partition_outputs
        return bool(patch_inductor_partition_outputs())
    except Exception:
        return False


def _nf4_base(module):
    weight = getattr(module._modules.get("base_layer"), "_parameters", {}).get("weight")
    return getattr(getattr(weight, "quant_state", None), "quant_type", None) == "nf4"


def _packed_base(module):
    """Reads _parameters, not .weight: a packed GGUF linear's weight property unpacks the projection."""
    base = module._modules.get("base_layer")
    weight = getattr(base, "_parameters", {}).get("weight")
    return (
        weight is None
        or getattr(weight, "quant_state", None) is not None
        or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        or "_unsloth_fp8_lora" in base.__dict__
    )


def _dora_modules(layer):
    """The LoRA modules of `layer` whose active adapter is DoRA."""
    d = layer.__dict__
    _watch_registrations()
    gen = _PARAMS_GEN[0]
    gen_seen, modules = d.get("_unsloth_block_lora_modules", (None, None))
    if modules is None or gen is False or gen_seen != gen:  # adapters can still be added
        modules = [m for m in layer.modules() if "lora_magnitude_vector" in m._modules]
        d["_unsloth_block_lora_modules"] = (gen, modules)
    return [
        m
        for m in modules
        if any(name in m._modules["lora_magnitude_vector"] for name in m.active_adapters)
    ]


def _dora_block_input(layer, hidden_states):
    """PEFT leaves DoRA output on bitsandbytes layers in float32 under autocast, which no varlen kernel takes."""
    device = hidden_states.device.type
    if (
        torch.is_autocast_enabled(device)
        and torch.get_autocast_dtype(device) is torch.bfloat16
        and any(type(m).__name__ in ("Linear4bit", "Linear8bitLt") for m in _dora_modules(layer))
    ):
        return hidden_states.to(torch.bfloat16)
    return hidden_states


def _graphs_unsafe_dora(layer, note = True):
    """NF4 DoRA needs unsloth_zoo to keep the pieces of a cut graph apart."""
    packed = [m for m in _dora_modules(layer) if _packed_base(m)]
    nf4 = bool(packed) and all(map(_nf4_base, packed))
    if not packed or (nf4 and _cut_graphs_keep_results()):
        return False
    if note:
        _rank0_note(
            "dora",
            "Unsloth: block CUDA graphs with DoRA on 4-bit weights need a newer unsloth_zoo "
            "(pip install --upgrade unsloth_zoo); these blocks run compiled without graphs."
            if nf4
            else "Unsloth: block CUDA graphs do not support DoRA on packed GGUF, FP8, NVFP4 or 8-bit weights "
            "(UNSLOTH_BLOCK_CUDAGRAPHS=1 is ignored); these blocks run compiled without graphs.",
        )
    return True


def _flex_block_mask_call(
    args,
    kwargs,
    note = True,
):
    """BlockMask index tensors are rebuilt per step, so graphs would re-record without a cap."""
    for value in (*args, *kwargs.values()):
        if type(value).__name__ == "BlockMask":
            if note:
                _rank0_note(
                    "flex",
                    "Unsloth: block CUDA graphs skip flex attention blocks; they run compiled without graphs.",
                )
            return True
    return False


_AUTO_WARMUP_PASSES = 2
_AUTO_MEASURE_CALLS = 4
_AUTO_COMPILE_PASSES = 8  # a step of many micro-batches is timed from here on
_AUTO_SLEEP_CYCLES = 20_000_000  # ~10-15 ms: the block's launches queue behind it
_AUTO_RATIO_SM80 = 1.0
_AUTO_RATIO_OLDER = 1.2
try:
    _AUTO_RATIO = float(os.environ["UNSLOTH_BLOCK_CUDAGRAPHS_AUTO_RATIO"])
except (KeyError, ValueError):
    _AUTO_RATIO = None


def _auto_ratio(device):
    """Launch / GPU time ratio at or above which auto mode turns graphs on."""
    if _AUTO_RATIO is not None:
        return _AUTO_RATIO
    if _pipeline_session():
        return _PIPELINE_RATIO_PAIRS if _pair_rows() else _PIPELINE_RATIO
    try:
        major = torch.cuda.get_device_capability(device)[0]
    except Exception:
        return _AUTO_RATIO_OLDER
    return _AUTO_RATIO_SM80 if major >= 8 else _AUTO_RATIO_OLDER


# Torch 2.13+ gives the graphed region its own recompile bucket (isolate_recompiles).
_AUTO_MIN_TORCH = "2.13"
# The graph pool reserves extra memory: keep graphs off without this much free.
_AUTO_FREE_GB = 2.0
_AUTO_FREE_FRACTION = 0.10
try:
    _GRAPH_FREE_GB = float(os.environ["UNSLOTH_BLOCK_CUDAGRAPHS_FREE_GB"])
except (KeyError, ValueError):
    _GRAPH_FREE_GB = None


_MEMORY_NOTE = (
    "Unsloth: block CUDA graphs turned off: free GPU memory fell under the graph pool margin before "
    "recording another batch shape; the pool is released and training continues without graphs."
)


def _graph_memory_ok(device, growth = 0):
    if getattr(device, "type", None) != "cuda":
        return True
    try:
        free, total = torch.cuda.mem_get_info(device)
        reserved, allocated = (
            torch.cuda.memory_reserved(device),
            torch.cuda.memory_allocated(device),
        )
        idle = max(reserved - allocated - graph_pool_bytes(device), 0)
    except Exception:
        return True
    return free + idle - growth >= _graph_memory_need(total)


def _graph_memory_need(total):
    if _GRAPH_FREE_GB is not None:
        return _GRAPH_FREE_GB * 2**30
    return max(_AUTO_FREE_GB * 2**30, _AUTO_FREE_FRACTION * total)


# The pool holds what kept layers save for backward; batch shapes share it, so the largest counts.
_POOL_MARGIN = 1.25


def _measure_saved(layer, hidden_states, call):
    """Notes the bytes a grad-mode call leaves for backward; once per block, as allocator reads are costly."""
    kept = torch._C._current_graph_task_id() == -1
    if (
        _CUDAGRAPH_STATE["auto"]["phase"] != "probe"
        or _IN_TRIAL[0]
        or not torch.is_grad_enabled()
        or not hidden_states.is_cuda
        or hidden_states.dim() != 3
        # A non-reentrant checkpoint drops what its first forward saves.
        or (kept and _in_nonreentrant_checkpoint())
    ):
        return call()
    plan, device = _CUDAGRAPH_STATE["plan"], hidden_states.device
    tokens = max(1, hidden_states.shape[0] * hidden_states.shape[1])
    if layer in plan["measured"][kept] and tokens >= plan["shortest"]:
        return call()
    plan["measured"][kept].add(layer)
    plan["shortest"] = min(plan["shortest"], tokens)
    before = torch.cuda.memory_allocated(device)
    try:
        return call()
    finally:
        # Also when a checkpoint ends its recompute by raising.
        saved = torch.cuda.memory_allocated(device) - before
        plan["saved_per_token"] = max(plan["saved_per_token"], saved / tokens)
        if kept:
            plan["kept_layers"].add(layer)


def _graph_pool_bytes(shapes, most_kept = math.inf):
    plan = _CUDAGRAPH_STATE["plan"]
    if not shapes or plan["saved_per_token"] <= 0:
        return 0
    outputs, kept = 4 * len(plan["layers"]), max(1, len(plan["kept_layers"]))
    held = max(
        tokens * (plan["saved_per_token"] * (kept if tokens <= most_kept else 1) + outputs * hidden)
        for tokens, hidden in ((shape[0] * shape[1], shape[2]) for shape in shapes)
    )
    decoded = max(map(_decoded_expert_bytes, plan["layers"]), default = 0)
    return _POOL_MARGIN * (held + decoded)


def _pool_verdict(layer, shape, device):
    state = _CUDAGRAPH_STATE
    recomputed = _gc_kind(layer) == "recompute" or _checkpoint_keep_mixed(layer)
    asked = state["pool"], state["run"], shape, recomputed
    if asked in state["refused"]:
        return "plain"
    planned = _planned_room(layer) is not None
    if not _graph_memory_ok(device) and not planned:
        return "off"
    growth = _graph_pool_bytes({shape}, 0 if recomputed else math.inf) - graph_pool_bytes(device)
    if _graph_memory_ok(device, max(0, growth)):
        return "graphs"
    if not planned:
        return "off"  # the kept layers were chosen without the pool, so only a freed one makes room
    state["refused"].add(asked)
    return "plain"


def _decoded_expert_bytes(layer):
    """Bytes a block's NF4 expert stacks take in 16 bit: they are decoded inside the graphs, so in the pool."""
    if not _moe_layer(layer) or _moe_expert_kind(layer) != "nf4":
        return 0
    total = 0
    for tensor in layer.parameters():
        if _nf4_expert_stack(tensor):
            shape = getattr(tensor, "_original_shape", None) or tensor.quant_state.shape
            total += 2 * math.prod(shape)
    return total


_WORTH_MARGIN = 1.5


def _outside_torch(card):
    free, total = torch.cuda.mem_get_info(card)
    return total - free - torch.cuda.memory_reserved(card)


def _segments_moved(card):
    """Counts up with the memory the allocator takes or returns: without that no pool changed its size. Expandable
    segments grow in place, so their number says nothing."""
    reserved = torch.cuda.memory_stats_as_nested_dict(card)["reserved_bytes"]["all"]
    return reserved["allocated"], reserved["freed"]


def _pool_sizes(state):
    """Bytes per card. A snapshot of the allocator takes over a millisecond: too long for every batch that records."""
    moved = (state["pool"], *map(_segments_moved, state["managers"]))
    if state["pool_sizes"][0] != moved:
        pools, sizes = {tuple(m.cuda_graphs_thread_pool) for m in state["managers"].values()}, {}
        for segment in torch.cuda.memory_snapshot():
            if tuple(segment.get("segment_pool_id", (0, 0))) in pools:
                card = segment.get("device", 0)
                sizes[card] = sizes.get(card, 0) + segment["total_size"]
        state["pool_sizes"] = moved, sizes
    return state["pool_sizes"][1]


def _graph_memory(device):
    state = _CUDAGRAPH_STATE
    if not state["managers"] or not torch.cuda.is_available():
        return 0, 0
    recorded = (state["pool"], state["release"], _GRAPH_COSTS["graphs"])
    if state["pool_bytes"][0] != recorded:
        held = {}
        if state["release"] != "done":
            try:
                held = {
                    card: (
                        size,
                        max(0, _outside_torch(card) - state["outside"].get(card, math.inf)),
                    )
                    for card, size in _pool_sizes(state).items()
                }
            except Exception:
                held = {}
        state["pool_bytes"] = recorded, held
    held = state["pool_bytes"][1]
    if not held:
        return 0, 0
    if not isinstance(device, int):
        device = getattr(device, "index", None)
    return held.get(torch.cuda.current_device() if device is None else device, (0, 0))


def graph_pool_bytes(device = None):
    return _graph_memory(device)[0]


def graph_driver_bytes(device = None):
    return _graph_memory(device)[1]


def kept_layers_replay(tokens, room = None):
    state = _CUDAGRAPH_STATE
    if _CUDAGRAPH_MODE == "off" or state["off"] is not None:
        return False
    if _CUDAGRAPH_MODE == "auto" and state["auto"]["phase"] != "on":
        return False
    if room is None or room == math.inf:
        return True
    # the pool never shrinks: batches up to the longest recorded kept one need no room
    return tokens <= min(state["auto"].get("worth", math.inf), max(room, state["kept_tokens"]))


def _planned_room(layer):
    room = getattr(sys.modules.get("unsloth.models._utils"), "graph_pool_room", None)
    return None if room is None or layer is None else room(layer)


def _kept_batch_stays_plain(layer, hidden_states):
    if (
        _gc_kind(layer) != "kept"
        or not torch.is_grad_enabled()
        or torch._C._current_graph_task_id() != -1
        or hidden_states.dim() != 3
    ):
        return False
    return not kept_layers_replay(
        hidden_states.shape[0] * hidden_states.shape[1], _planned_room(layer)
    )


def drop_graphs_after_oom():
    state = _CUDAGRAPH_STATE
    state["kept"].clear()
    for manager in state["managers"].values():
        if hasattr(manager, "running_forwards_with_pending_backwards"):
            manager.running_forwards_with_pending_backwards = False
    return free_graph_pool("a step ran out of GPU memory, and it runs again without them")


# Graphs must save more than compiling plus this many times recording; 0 ignores the run's length.
try:
    _SHAPE_PAYBACK = max(0.0, float(os.environ["UNSLOTH_BLOCK_CUDAGRAPHS_PAYBACK"]))
except (KeyError, ValueError):
    _SHAPE_PAYBACK = 1.3
# Seconds a replay saves (forward and backward) per second launches outlast the GPU.
_SAVING_PER_LAUNCH = 1.2
# RTX 30 (8, 6) MoE runs must also pay by a second estimate, which weighs launch against GPU time.
_MOE_CAREFUL_CAPS = ((8, 6),)
_MOE_STEP_LAUNCH, _MOE_STEP_GPU = 1.6, 2.4
_MOE_RECOMPUTED_SHARE = 0.5
# Per graph (warmup and capture) before this run has timed its own; the key is _FAST_RECORD.
_GRAPH_SECONDS = {True: 0.012, False: 0.036}
_MOE_GRAPH_SECONDS = 0.15  # many more kernels per block
# MoE costs in block launches, so a slower CPU scales them alike.
_MOE_GRAPH_LAUNCHES = 10
_MOE_COMPILE_LAUNCHES = 4500
# Compiling the graphed blocks, as a share of the seconds compiled so far. On a warm cache those say little: it
# still took 1600 to 2700 block launches.
_GRAPH_COMPILE_SHARE = 0.6
_COMPILE_LAUNCHES = 2000
_SHORT_RUN_PASSES = 32  # passes a run of several shapes may watch before the verdict
_LENGTHS_PASSES, _LENGTHS_TIMED = (
    16,
    6,
)  # the same for dense blocks in one process, and how many it needs timed
# Graphs stay only if the passes that replay them take at most this share of the time they took without.
_GAIN_SHARE, _GAIN_PASSES, _GAIN_PLAIN = 0.95, 12, 3
_SHORT_RUN_WHY = "this run is too short to pay for recording graphs"
_NO_GAIN_NOTE = (
    "Unsloth: block CUDA graphs turned off: training steps took {:.0%} of their time without graphs, "
    "so the memory goes back to training."
)
_FORWARDS_UNKNOWN = 240  # forward passes assumed left without a Trainer
_GRAPH_COSTS = {"compile": 0.0, "earlier": 0.0, "started": None, "graphs": 0, "seconds": 0.0}
_TRAINER = [None]


def _watch_compile_time():
    """Sums compile seconds through dynamo's callbacks; graph captures count separately."""
    if getattr(_watch_compile_time, "on", False):
        return
    try:
        from torch._dynamo.callback import CallbackTrigger, callback_handler

        def started(args):
            if args.callback_trigger is not CallbackTrigger.CUDAGRAPH_RECORDING:
                _GRAPH_COSTS["started"] = time.perf_counter()

        def ended(args):
            t, _GRAPH_COSTS["started"] = _GRAPH_COSTS["started"], None
            if t is not None:
                _GRAPH_COSTS["compile"] += time.perf_counter() - t

        callback_handler.register_start_callback(started)
        callback_handler.register_end_callback(ended)
        _watch_compile_time.on = True
    except Exception:
        pass


# torch scans all earlier outputs per capture; these lookups by data pointer must return the same answers.
_FAST_RECORD = os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_FAST_RECORD", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_PATH_POINTERS = [
    None,
    None,
]  # the node being recorded (weak) and its ancestors' outputs by data pointer


def _path_pointers(node):
    ref, index = _PATH_POINTERS
    if ref is None or ref() is not node:
        index = {}
        for depth, refs in enumerate(node.path_weakrefs[:-1]):
            for i, ref in enumerate(refs):
                if ref is not None:
                    index.setdefault(ref.data_ptr(), []).append((depth, i))
        _PATH_POINTERS[:] = weakref.ref(node), index
    return index


def _path_outputs_at(node, tensor):
    """(depth, index) of every output on the node's path at the tensor's data pointer, in path order."""
    pointer = tensor.untyped_storage().data_ptr()
    yield from _path_pointers(node).get(pointer, ())
    for i, ref in enumerate(node.path_weakrefs[-1] if node.path_weakrefs else ()):
        if ref is not None and ref.data_ptr() == pointer:
            yield len(node.path_weakrefs) - 1, i


def _is_recorded_tensor(self, t):
    return next(_path_outputs_at(self, t), None) is not None


def _live_recorded_alias(self, t):
    for depth, i in _path_outputs_at(self, t):
        if self.path_weakrefs[depth][i]() is not None:
            return depth, i
    return None


def _same_path_lookups(node_type, wrapper):
    tensors = [torch.empty(8) for _ in range(6)]
    node = object.__new__(node_type)
    node.path_weakrefs = [
        [wrapper(tensors[0]), None, wrapper(tensors[1])],
        [wrapper(tensors[1]), wrapper(tensors[2])],
        [wrapper(tensors[3])],
    ]
    gone = tensors[2].data_ptr()
    del tensors[2]
    probes = [*tensors, tensors[0][2:], torch.empty(8)]
    recorded, alias = (
        node_type._is_cuda_graph_recorded_tensor,
        node_type._is_alias_of_live_recorded_tensor,
    )
    dead = types.SimpleNamespace(
        untyped_storage = lambda: types.SimpleNamespace(data_ptr = lambda: gone)
    )
    same = all(
        recorded(node, t) == _is_recorded_tensor(node, t)
        and alias(node, t) == _live_recorded_alias(node, t)
        for t in [*probes, dead]
    )
    _PATH_POINTERS[:] = None, None
    return same


def _install_fast_path_lookups():
    if not _FAST_RECORD:
        return
    try:
        from torch._inductor.cudagraph_trees import CUDAGraphNode, StorageWeakRefWrapper
        if _same_path_lookups(CUDAGraphNode, StorageWeakRefWrapper):
            CUDAGraphNode._is_cuda_graph_recorded_tensor = _is_recorded_tensor
            CUDAGraphNode._is_alias_of_live_recorded_tensor = _live_recorded_alias
    except Exception:
        pass


def _watch_graph_captures():
    if getattr(_watch_graph_captures, "on", False):
        return
    try:
        from torch._inductor.cudagraph_trees import CUDAGraphTreeManager as manager

        def timed(method, captured):
            @functools.wraps(method)
            def wrapper(*args, **kwargs):
                t = time.perf_counter()
                try:
                    out = method(*args, **kwargs)
                    if captured:
                        _note_first_graph()
                    return out
                finally:
                    _GRAPH_COSTS["seconds"] += time.perf_counter() - t
                    _GRAPH_COSTS["graphs"] += captured
                    _PATH_POINTERS[:] = None, None

            return wrapper

        record, warmup = manager.record_function, manager.run_eager
        manager.record_function, manager.run_eager = timed(record, 1), timed(warmup, 0)
        _watch_graph_captures.on = True
        _install_fast_path_lookups()
    except Exception:
        pass


def steps_left(state):
    return int(state.max_steps) - int(state.global_step) if state.max_steps > 0 else None


def _forwards_left():
    """Forward passes the running Trainer still has (None: no Trainer, or its length is unknown)."""
    trainer = _TRAINER[0]() if _TRAINER[0] is not None else None
    try:
        steps = steps_left(trainer.state) or 0
        merged = sys.modules.get("unsloth.models._merged_accumulation")
        per_step = merged._calls_per_step(trainer) if merged is not None else None
        per_step = per_step or int(trainer.args.gradient_accumulation_steps)
        if _pipeline_session() and _sft_rows():
            per_step = 1
        return steps * max(1, per_step) if steps > 0 else None
    except Exception:
        return None


def _too_short_for_moe_graphs(auto):
    """Graphs cannot pay even at zero GPU time and one batch shape; both sides count block launches."""
    left, blocks = _forwards_left(), auto["blocks"]
    if left is None or not blocks or _SHAPE_PAYBACK <= 0:
        return False
    cost = _MOE_COMPILE_LAUNCHES + _SHAPE_PAYBACK * 2 * blocks * _MOE_GRAPH_LAUNCHES
    return left * blocks * _SAVING_PER_LAUNCH <= cost


def _batches_get_bucketed():
    trainer = _TRAINER[0]() if _TRAINER[0] is not None else None
    return _BUCKETS_PER_OCTAVE > 0 and getattr(trainer, "_unsloth_batches_bucketed", False) is True


def _padded_key(hidden_states, kwargs):
    """_graph_key of this call once the collator pads its batches; the pad document counts too."""
    shape = _graph_key(hidden_states, kwargs)
    if len(shape) < 3 or not _batches_get_bucketed():
        return shape
    length = graph_bucket_length(shape[1])
    if len(shape) == 4:
        docs = graph_doc_bucket(shape[3] - 1 + (length > shape[1]))
        return (shape[0], length, shape[2], docs + 1)
    limit = getattr(getattr(_TRAINER[0](), "model", None), "max_seq_length", None)
    if isinstance(limit, int) and 0 < limit < length and not _packed_kwargs(kwargs):
        return shape
    return (shape[0], length, *shape[2:])


def _packed_row_can_be_static(hidden_states, kwargs):
    """A packed MoE row that gets the static layout once padded to a bucket."""
    prepared = kwargs.get(_PACKED_BLOCK_KWARG)
    if prepared is None:
        enabled = getattr(sys.modules.get(_PACKED_MODULE), "_static_enabled", None)
        if not _HF_PACKED_GRAPHS or enabled is None or not enabled("sdpa", True):
            return False
        # A flex block has no varlen inputs before its row is static.
        prepared = kwargs.get(_HF_VARLEN_KWARG, ())
    if not (_PACKED_GRAPHS and isinstance(prepared, tuple) and _batches_get_bucketed()):
        return False
    return _packed_rows_graphable_here()


def _batch_not_padded_yet(auto, hidden_states, kwargs):
    """The loader still hands out batches built before the verdict: graphs start at the first padded one."""
    packed = _packed_kwargs(kwargs)
    if _graph_key(hidden_states, kwargs) == auto["shape_now"] and (
        not packed or _packed_graphable(kwargs)
    ):
        return False
    auto["late"] = auto.get("late", 0) + 1
    trainer = _TRAINER[0]() if _TRAINER[0] is not None else None
    steps = getattr(getattr(trainer, "args", None), "gradient_accumulation_steps", 1)
    if auto["late"] > 2 * max(1, int(steps or 1)) + 8:
        why = "packed / padding-free rows" if packed else "batches are not padded to bucket lengths"
        _auto_off(auto, why)
    return True


def _shapes_to_expect(uses):
    """Counts every bucket between the shortest and the longest length seen."""
    lengths = [shape[1] for shape in uses]
    length, longest, count = min(lengths), max(lengths), 1
    while length < longest:
        following = graph_bucket_length(length + 1)
        if following <= length:
            break
        length, count = following, count + 1
    return max(len(uses), count)


def _note_shape_use(layer, shape):
    """Counts a block call before the verdict (not a checkpoint recompute, not the trial)."""
    if _IN_TRIAL[0] or torch._C._current_graph_task_id() != -1:
        return
    plan = _CUDAGRAPH_STATE["plan"]
    first = plan["first"].get(shape)
    # Distinct layers, not calls between two starts: while kept layers are planned a shape can start at the last.
    plan["layers"].add(layer)
    if first is None or first() is None:
        plan["first"][shape] = weakref.ref(layer)
    elif first() is not layer:
        return
    plan["seen"] += 1
    plan["uses"][shape] = plan["uses"].get(shape, 0) + 1


def _graphs_per_block(layer):
    """Forward and backward; a MoE block that a checkpoint may replay splits its forward at the routing op."""
    if not _moe_layer(layer):
        return 2
    zoo = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    one = _MOE_ONE_GRAPH and getattr(zoo, "moe_routing_op_unused", None) is not None
    return 2 if one and _gc_kind(layer) != "recompute" else 3


# Auto mode: graphs go off once recorded again this many times over what the shapes need. 0: never.
try:
    _RERECORD_LIMIT = max(0.0, float(os.environ["UNSLOTH_BLOCK_CUDAGRAPHS_RERECORDS"]))
except (KeyError, ValueError):
    _RERECORD_LIMIT = 2.0
_RERECORD_NOTE = (
    "Unsloth: block CUDA graphs turned off: they were recorded again on most steps, which costs more than replaying "
    "them saves. The blocks run compiled without graphs."
)


def _recorded_again(layer, shapes):
    plan = _CUDAGRAPH_STATE["plan"]
    captured = _GRAPH_COSTS["graphs"]
    # Captures of an earlier run in this process do not count.
    before = plan.setdefault("captured_before", captured)
    if not _RERECORD_LIMIT or not shapes or plan.get("captured") == captured:
        return False
    plan["captured"] = captured
    needed = _graphs_per_block(layer) * len(shapes) * max(1, len(plan["layers"]))
    return captured - before > _RERECORD_LIMIT * needed


def _shape_gain(shape):
    """(seconds the rest of the run saves by replaying `shape`, seconds recording it costs on every rank)."""
    plan = _CUDAGRAPH_STATE["plan"]
    left = _forwards_left()
    if left is None:
        left = max(_FORWARDS_UNKNOWN, plan["seen"])
    blocks, layer = len(plan["layers"]), plan["first"][shape]()
    if _CUDAGRAPH_STATE["auto"]["moe"] and layer is not None and not _moe_layer(layer):
        # DeepSeek, GLM: leading dense blocks, then MoE.
        layer = next(filter(_moe_layer, plan["layers"]), layer)
    moe = layer is not None and _moe_layer(layer)
    uses = plan["uses"].get(shape, 0)
    if len(plan["uses"]) > 1:
        # A few passes overrate the shapes they happen to hold, and one seen once may never come back.
        uses = uses - 0.5 if uses > 1 else 0
    uses = left * uses / max(1, plan["seen"])
    if _GRAPH_COSTS["graphs"] >= 2 * blocks:
        each = _GRAPH_COSTS["seconds"] / _GRAPH_COSTS["graphs"]
    else:
        launch = _CUDAGRAPH_STATE["auto"].get("launch")
        each = _MOE_GRAPH_SECONDS if launch is None else _MOE_GRAPH_LAUNCHES * launch
        if not moe:
            each = _GRAPH_SECONDS[_FAST_RECORD]
    saved = blocks * _CUDAGRAPH_STATE["auto"].get("saving", 0.0)
    if _lengths_alone(_CUDAGRAPH_STATE["auto"]):
        fixed, whole = _seconds_beyond_gpu()
        saved = min(saved, fixed)
        if saved < (1 - _GAIN_SHARE) * whole:
            saved = 0.0  # training_pass_ended() would turn the graphs off again
    # Two of the uses are the warmup and the capture.
    gain = max(0.0, uses - 2) * saved
    return gain, (_graphs_per_block(layer) if moe else 2) * blocks * each * _ranks_waiting()


def _recomputed_share():
    layers = list(_CUDAGRAPH_STATE["plan"]["layers"])
    return sum(_gc_kind(layer) == "recompute" for layer in layers) / max(1, len(layers))


def _ranks_waiting():
    """Ranks whose batch shapes differ record at different steps, and the others wait each time."""
    return max(1, _auto_world()) if len(_CUDAGRAPH_STATE["plan"]["uses"]) > 1 else 1


def _run_pays_for_graphs():
    if _SHAPE_PAYBACK <= 0:
        return True
    auto, uses = _CUDAGRAPH_STATE["auto"], _CUDAGRAPH_STATE["plan"]["uses"]
    gains, costs = zip(*map(_shape_gain, uses))
    recording = sum(costs)
    compiling = _GRAPH_COMPILE_SHARE * max(_GRAPH_COSTS["compile"], _GRAPH_COSTS["earlier"])
    if compiling:
        compiling = max(compiling, _COMPILE_LAUNCHES * auto.get("launch", 0.0))
    if auto["moe"] and "launch" in auto:
        recording *= _shapes_to_expect(uses) / len(uses)
        compiling = max(compiling, _MOE_COMPILE_LAUNCHES * auto["launch"])
        if auto.get("packed_recompute"):
            compiling *= 2  # a static packed row's plain recompute: a second new region
        careful = auto.get("careful")
        if careful is not None:
            recomputed = _recomputed_share()
            careful *= 1 - (1 - _MOE_RECOMPUTED_SHARE) * recomputed
            gains = [gain * careful for gain in gains]
            if recomputed and not auto.get("packed_recompute"):
                compiling *= 2  # a block that later keeps its activations compiles again
    return sum(gains) > _SHAPE_PAYBACK * recording + compiling * _ranks_waiting()


def _lengths_alone(auto):
    """One process trains dense blocks on rows of several lengths."""
    lengths = len(_CUDAGRAPH_STATE["plan"]["uses"]) > 1
    return lengths and not auto["moe"] and not auto["ddp"] and _step_now() is not None


def _gpu_mark(device):
    mark = torch.cuda.Event(enable_timing = True)
    mark.record(torch.cuda.current_stream(device))
    return mark


def _gpu_seconds(start, end):
    """None until the GPU has passed both marks; never waits."""
    return start.elapsed_time(end) / 1e3 if end.query() else None


def _clock_starts(auto, shape):
    """Marks the GPU at a training pass's last first-block call, until training_pass_ended()."""
    clock = auto["clock"]
    graphs = auto["phase"] == "on"
    clock["open"], clock["replayed"] = None, False
    if _SHAPE_PAYBACK <= 0 or (graphs and not clock["plain"]):  # graphs asked for, or no Trainer
        clock["done"] = True
    if clock["done"]:
        auto["lead"] = None
        return
    if graphs:
        clock["uses"][shape] = clock["uses"].get(shape, 0) + 1
        if clock["uses"][shape] <= 2:  # the warmup and the capture
            return
    elif auto["passes"] <= _AUTO_WARMUP_PASSES or _keep_plan_unsettled():
        return
    try:
        mark = _gpu_mark(auto["device"])
    except Exception:
        clock["done"] = True
        return
    clock["open"] = (shape, graphs, mark, _GRAPH_COSTS["compile"], _GRAPH_COSTS["graphs"])


def training_pass_ended():
    """After a training pass's backward: compares the passes that replay graphs with those before them."""
    auto = _CUDAGRAPH_STATE["auto"]
    clock = auto["clock"]
    started, clock["open"] = clock["open"], None
    if clock["done"] or started is None or _CUDAGRAPH_STATE["off"] is not None:
        return
    shape, graphs, mark, compiled, recorded = started
    try:
        if (compiled, recorded) == (_GRAPH_COSTS["compile"], _GRAPH_COSTS["graphs"]):
            if graphs:
                graphs = "graphs" if clock["replayed"] else "beside"
            clock["marks"].append((shape, graphs, mark, _gpu_mark(auto["device"])))
        while clock["marks"]:
            shape, graphs, start, end = clock["marks"][0]
            seconds = _gpu_seconds(start, end)
            if seconds is None:
                break
            clock["marks"].popleft()
            if graphs:
                if shape in clock["plain"]:
                    before = statistics.median(clock["plain"][shape])
                    clock["before"][graphs] += before
                    clock["more"][graphs].setdefault(shape, []).append(seconds - before)
                    if graphs == "graphs":
                        clock["graphs"].append(seconds / before)
            else:
                clock["plain"].setdefault(shape, []).append(seconds)
    except Exception:
        clock["done"] = True
        return
    replayed, beside = clock["graphs"], clock["more"]["beside"]
    timed = len(replayed) + sum(map(len, beside.values()))
    if len(replayed) < _GAIN_PASSES and timed < 4 * _GAIN_PASSES:
        return
    clock["done"] = True
    short, long = clock["before"]["graphs"], clock["before"]["beside"]
    if beside:
        # Passes beside the graphs gain nothing, but the pool may leave the longest ones fewer kept layers.
        share = 1 + _seconds_more(clock["more"]["graphs"]) / (short or 1.0)
        lost = max(0.0, _seconds_more(beside))
    else:
        cut = _GAIN_PASSES // 6  # a busy host slows a pass now and then
        share, lost = statistics.fmean(sorted(replayed)[cut:-cut]), 0.0
    steps = (share * short + long + lost) / (short + long)
    if share + lost / (short or 1.0) > _GAIN_SHARE:
        _graphs_off("no gain", _NO_GAIN_NOTE.format(steps))
    else:
        _auto_note(f"Unsloth: with CUDA graphs training steps take {steps:.0%} of their time.")


def _seconds_more(passes):
    """A shape's median leaves out the passes a busy host slowed."""
    return sum(len(more) * statistics.median_low(more) for more in passes.values())


def _plain_passes_missing(auto, needed = _GAIN_PLAIN):
    clock = auto["clock"]
    timed = sum(map(len, clock["plain"].values()))
    return not clock["done"] and 0 < timed + len(clock["marks"]) and timed < needed


def _seconds_beyond_gpu():
    """(seconds of a training pass that do not grow with its tokens, seconds of the whole pass): GPU time grows with
    them, launches do not. A launch timed beside other work on the host looks longer than in the passes themselves."""
    plain = _CUDAGRAPH_STATE["auto"]["clock"]["plain"]
    passes = sorted((math.prod(shape[:2]), s) for shape, times in plain.items() for s in times)
    slopes = [
        (long - short) / (more - few)
        for (few, short), (more, long) in itertools.combinations(passes, 2)
        if more >= 1.5 * few  # lengths that are closer differ by less than two equal passes do
    ]
    if not slopes:
        return math.inf, 0.0
    token = max(0.0, statistics.median(slopes))
    fixed = statistics.median(s - token * tokens for tokens, s in passes)
    return fixed, statistics.median(s for _, s in passes)


def _auto_restart_probe(auto):
    learned = "detail saving launch careful shapes note pending late collated wary tokens worth step quiet compiled"
    learned += " sampled lead"
    for key in learned.split():
        auto.pop(key, None)
    auto.update(first = None, shape = None, device = None, passes = 0, decision = None)
    auto["host"].clear()
    auto["gpu"].clear()
    auto["clock"] = _new_clock()
    _CUDAGRAPH_STATE["plan"] = _new_shape_plan()


# Failures of the graph itself: the same blocks would fail again.
_LASTING_OFF = ("ddp", "graph error", "graph compile")
# The earlier run paid for recordings that did not last: the next one first watches _SHORT_RUN_PASSES passes.
_COSTLY_OFF = ("shapes", "recorded again", "no gain")


def _graphs_on_again():
    """Undoes _graphs_off once its pool is freed; the graphed regions compile anew for the next pool."""
    state = _CUDAGRAPH_STATE
    _release_graph_pool()
    if state["release"] != "done":
        return False
    state["run"] += 1
    state["off"] = None
    state["release"] = None
    state["ours"].clear()
    state["notes"].difference_update({"off", "auto", "released"})
    return True


def _room_for_a_second_pool(card):
    try:
        free, total = torch.cuda.mem_get_info(card)
        pool = graph_pool_bytes(card)
        idle = torch.cuda.memory_reserved(card) - torch.cuda.memory_allocated(card) - pool
    except Exception:
        return False
    return free + max(idle, 0) >= 2 * pool + _graph_memory_need(total)


def _pool_of_another_model():
    """No block of the model that trains now recorded: the graphs stay only while their model lives and both fit."""
    state = _CUDAGRAPH_STATE
    blocks = state["recorded_by"]
    if not state["shapes"]:
        return False
    model = getattr(_TRAINER[0](), "model", None)
    if blocks and (
        not isinstance(model, torch.nn.Module) or any(m in blocks for m in model.modules())
    ):
        return False
    return not blocks or not all(map(_room_for_a_second_pool, state["managers"]))


def _pool_can_go():
    """Another compiled region in the same tree keeps the pool, and so does a backward that is still to come."""
    state = _CUDAGRAPH_STATE
    return _pool_release_verdict(list(state["managers"].values()), state["ours"]) == "ok"


def _pool_is_spent():
    """Earlier runs left more shapes in the pool than one run may record, or another model's; it can be freed."""
    shapes = _CUDAGRAPH_STATE["shapes"]
    full = len(shapes) > max(map(_shape_cap, shapes), default = 0)
    return (full or _pool_of_another_model()) and _pool_can_go()


def _auto_new_run():
    """A refusal binds one run, as in a new process: asking again costs a few timed passes."""
    state = _CUDAGRAPH_STATE
    auto = state["auto"]
    off = state["off"]
    alone = _auto_world() <= 1
    if _CUDAGRAPH_MODE == "on" and alone and off is None and _pool_of_another_model():
        if _pool_can_go():
            _graphs_on_again()
    if _CUDAGRAPH_MODE != "auto" or auto["ddp"]:
        return
    if not alone:
        # Every rank agreed: only the too-short verdict ends with its run.
        if off is not None or auto["why"] != _SHORT_RUN_WHY:
            return
    else:
        state["run"] += 1
    renew = off is not None or (alone and _pool_is_spent())
    if renew and (off in _LASTING_OFF or not _graphs_on_again()):
        return
    if renew or auto["phase"] == "off":
        _auto_restart_probe(auto)
        auto.update(phase = "probe", why = None)
        auto["wary"] = off in _COSTLY_OFF


def _auto_note(message):
    if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        _rank0_note("auto", message)


def _auto_off(auto, why):
    auto["phase"] = "off"
    auto["why"] = why
    auto["first"] = None
    auto.pop("pending", None)
    _auto_note(f"Unsloth: block CUDA graphs stay off ({why}).")


# UNSLOTH_BLOCK_CUDAGRAPHS_DDP: same on all ranks, set before import. A refusing rank votes 0, never skips.
_AUTO_DDP = os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_DDP", "1").strip() != "0"
_AUTO_DDP_RECHECK = 64
_AUTO_DDP_MAX_PROBES = 64  # synced forwards a rank may still be probing before graphs stay off
_AUTO_DDP_NOTE = "Unsloth: block CUDA graphs turned off on every DDP rank ({})."
_AUTO_FSDP2 = os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2", "1").strip() != "0"
# Each rank records its own row lengths; the others wait in the gradient all_reduce, never for a graph.
_AUTO_DIST_PACKED = os.environ.get(
    "UNSLOTH_BLOCK_CUDAGRAPHS_DIST_PACKED", "1"
).strip().lower() not in ("0", "false", "no", "off")
# ZeRO-0/1/2 reduce gradients in hooks after each block's backward, outside any capture.
_AUTO_DEEPSPEED = os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_DEEPSPEED", "1").strip() != "0"
_DISABLE_DYNAMO = (
    getattr(getattr(torch, "compiler", None), "disable", None) or torch._dynamo.disable
)
# DDP wrapper -> its agreement session; outside the module tree, so torch.save(ddp) never sees it.
_AUTO_DDP_SESSIONS = weakref.WeakKeyDictionary()


def _auto_world():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
    except Exception:
        return 2  # unreadable: treat as distributed (graphs stay off)
    return 1


def _auto_is_cuda(hidden_states):
    return hidden_states.is_cuda


def _dynamo_callback_active():
    """True if a compile frame callback is set; can differ by rank after recompile fallbacks."""
    try:
        from torch._C._dynamo import eval_frame
        return eval_frame.get_eval_frame_callback() is not None
    except Exception:
        return False


def _dtensor_type():
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        try:
            from torch.distributed._tensor import DTensor
        except Exception:
            return ()
    return DTensor


def _fsdp2_type():
    try:
        from torch.distributed.fsdp import FSDPModule
    except Exception:
        try:
            from torch.distributed._composable.fsdp import FSDPModule
        except Exception:
            return ()
    return FSDPModule


def _auto_cp_reason():
    """Context parallelism runs collectives in attention."""
    cp = sys.modules.get("unsloth.context_parallel")
    if cp is not None and getattr(cp, "get_cp_manager", lambda: None)() is not None:
        return "context parallel"
    for name in (
        "torch.distributed.tensor.experimental._context_parallel._attention",
        "torch.distributed.tensor.experimental._attention",
    ):
        native = sys.modules.get(name)
        if native is None:
            continue
        if torch.nn.functional.scaled_dot_product_attention in getattr(
            native, "_replaced_functions", ()
        ):
            return "context parallel"
        ops = getattr(native, "custom_ops", None)
        if ops:
            dispatcher = getattr(_dtensor_type(), "_op_dispatcher", None)
            handlers = getattr(dispatcher, "_custom_op_handlers", None) or {}
            if any(op in handlers for op in ops):
                return "context parallel"
    return None


def _has_dtensor(params):
    dtensor = _dtensor_type()
    return bool(dtensor) and any(isinstance(p, dtensor) for p in params)


def _compiled_inside_ddp(ddp):
    """A disabled region in a compiled module can leave one rank eager."""
    return _compiled_module(ddp.module)


def _compiled_module(module):
    optimized = getattr(getattr(torch, "_dynamo", None), "OptimizedModule", None)
    forward = module.__dict__.get("forward")
    return (
        (optimized is not None and isinstance(module, optimized))
        or getattr(module, "_compiled_call_impl", None) is not None
        or hasattr(forward, "_torchdynamo_orig_callable")
    )


def _auto_ddp_local_reason(ddp):
    """Why this rank can never turn graphs on (None: it may); a vote of 0 reaches all ranks."""
    if _CUDAGRAPH_MODE != "auto":
        return "UNSLOTH_BLOCK_CUDAGRAPHS is not auto"
    if not _enabled():
        return "block compilation disabled"
    module = ddp.module
    if not any(getattr(getattr(m, "forward", None), _MARK, False) for m in module.modules()):
        return "no compiled blocks in the DDP module"
    param = next(module.parameters(), None)
    if param is None or not _auto_is_cuda(param):
        return "not a CUDA device"
    why = _auto_platform_reason()
    if why is not None:
        return why
    if _compiled_inside_ddp(ddp):
        return "torch.compile inside the DDP wrapper"
    fsdp2 = _fsdp2_type()
    if fsdp2 and any(isinstance(m, fsdp2) for m in module.modules()):
        return "FSDP2 module"
    if _has_dtensor(module.parameters()):
        return "DTensor weights (FSDP2 / tensor parallel)"
    return None


def _auto_ddp_vote_device(ddp):
    """Module's parameter device for NCCL, never the ambient current device; CPU for gloo."""
    import torch.distributed as dist

    backend = str(dist.get_backend(ddp.process_group)).lower()
    device = getattr(ddp, "device", None)
    if not isinstance(device, torch.device):
        param = next(ddp.module.parameters(), None)
        device = param.device if param is not None else torch.device("cpu")
    if device.type == "cuda" and device.index is not None and "nccl" in backend:
        return device
    return torch.device("cpu")


def _auto_ddp_enroll(ddp):
    """Must run on every rank right after a DDP wrapper is built."""
    world = _auto_world()
    if world <= 1:
        return
    auto = _CUDAGRAPH_STATE["auto"]
    group = getattr(ddp, "process_group", None)
    try:
        partial = group is None or group.size() != world
    except Exception:
        partial = True
    if partial:
        # The same answer on every member of the group: no hook, no vote, graphs off.
        _auto_ddp_veto(auto, "DDP over part of the ranks")
        return
    try:
        why = _auto_ddp_local_reason(ddp)
    except Exception:
        why = "DDP layout unavailable"
    members = weakref.WeakSet()
    try:
        members.update(ddp.module.modules())
        device = _auto_ddp_vote_device(ddp)
    except Exception:
        why = why or "DDP layout unavailable"
        device = torch.device("cpu")
    try:
        import torch.distributed as dist
        rank = dist.get_rank(group)
        # Vote buffer is allocated here so a local failure cannot strand the other ranks.
        vote = torch.zeros(4, dtype = torch.int64, device = device)
    except Exception:
        why = why or "DDP layout unavailable"
        rank, vote = None, None
    session = {
        "owner": weakref.ref(ddp),
        "auto": auto,
        "members": members,
        "admitted": weakref.WeakKeyDictionary(),  # layer -> the parameter list checked for DTensors
        "owned": weakref.WeakKeyDictionary(),  # layer -> its last forward call ran in the owner
        "why": why,
        "device": device,
        "rank": rank,
        "vote": vote,
        "count": 0,
        "next": 1,
        "interval": 1,
        "done": False,
        "switching": False,
    }
    _AUTO_DDP_SESSIONS[ddp] = session
    # Hook the wrapper, not ddp.module: compiling ddp.module on one rank would trace the hook away.
    if _auto_ddp_pre_forward not in ddp._forward_pre_hooks.values():
        ddp.register_forward_pre_hook(_auto_ddp_pre_forward)
    previous = auto["ddp"]
    auto["ddp"] = session  # a previous session retires: it votes 0 at its next forward, if any
    if previous:
        return  # a re-wrapped model keeps the agreed state; the first vote confirms it
    if auto["phase"] == "on":
        _auto_ddp_veto(auto, "process group started after graphs went on")
    elif auto["first"] is not None and auto["phase"] == "probe":
        # A probe started in one process: start again inside DDP.
        _auto_restart_probe(auto)


def _join_enabled(ddp):
    return bool(getattr(getattr(ddp, "_join_config", None), "enable", False))


def _auto_ddp_pre_forward(ddp, args):
    # Plain function, so torch.save can pickle it; compiled forwards never vote.
    if torch.compiler.is_compiling():
        return
    _auto_ddp_step(ddp, _dynamo_callback_active())


@_DISABLE_DYNAMO
def _auto_ddp_step(ddp, compiling):
    if getattr(ddp, "_delay_all_reduce_all_params", False) or getattr(
        ddp, "_use_python_reducer", False
    ):
        return  # no DDP forward of ours to own (the same on every rank): no vote
    session = _AUTO_DDP_SESSIONS.get(ddp)
    if session is None or session["done"]:
        return
    session["switching"] = False
    auto = session["auto"]
    live = _CUDAGRAPH_STATE["auto"] is auto and auto["ddp"] is session
    if _join_enabled(ddp):
        # No vote or count under join: joined ranks shadow only DDP's collectives, and schedules must stay aligned.
        if live:
            _auto_ddp_veto(auto, "DDP join (uneven inputs)")
        return
    if not (torch.is_grad_enabled() and ddp.require_backward_grad_sync):
        return
    if compiling:
        # No vote and no count: another rank may be replaying a graph that never runs this hook.
        if live:
            _auto_ddp_veto(auto, "torch.compile around the DDP model")
        return
    session["count"] += 1
    if session["count"] >= session["next"]:
        _auto_ddp_agree(auto, session, ddp, live)


def _sft_rows():
    """Rows DPO / KTO / GRPO pack inside the model can sit on a bucket length by chance: only SFT's count."""
    trainer = _TRAINER[0]() if _TRAINER[0] is not None else None
    return any(c.__name__.endswith("SFTTrainer") for c in type(trainer).__mro__)


_PAIR_TRAINERS = ("DPOTrainer", "KTOTrainer", "ORPOTrainer", "CPOTrainer")


def stages_replay_pairs(trainer):
    """Trainers whose own step, run by the last stage, may replay graphs over the stages (GRPO's may not)."""
    names = (c.__name__.lstrip("_").removeprefix("Unsloth") for c in type(trainer).__mro__)
    return any(name in _PAIR_TRAINERS for name in names)


def _pair_rows():
    return stages_replay_pairs(_TRAINER[0]() if _TRAINER[0] is not None else None)


def _dist_packed_refusal():
    """Why packed rows on several ranks get no graphs whatever their layout (None: they may)."""
    auto = _CUDAGRAPH_STATE["auto"]
    session = auto["ddp"]
    if not session:
        return "distributed, not DDP"
    kind = session.get("kind", "DDP")
    # The last stage of a pipeline packs for all stages: the rows of DPO have a bucket length there, as in one process.
    chosen = kind in ("DDP", "FSDP2", "PP") and _sft_rows() or kind == "PP" and _pair_rows()
    if not _AUTO_DIST_PACKED or auto["moe"] or not chosen:
        return f"packed / padding-free rows under {kind}"
    return session["why"]


def _auto_ddp_veto(auto, why):
    """This rank's graphs off now; the other ranks follow at the next agreement."""
    if auto["phase"] == "on":
        auto["why"] = auto["why"] or why
        session = auto["ddp"] or {}
        note = _AUTO_DDP_NOTE.replace("DDP", session.get("kind", "DDP"))
        _graphs_off("ddp", note.format(why))
    elif auto["phase"] != "off":
        _auto_off(auto, why)


def _auto_ddp_agree(auto, session, ddp, live):
    import torch.distributed as dist

    count = session["count"]
    flag = 0
    if live:
        try:
            why = session["why"] or _auto_cp_reason()
            if why is None and session.get("kind") == "FSDP2":
                if _compiled_module(ddp):
                    why = "torch.compile of the FSDP2 model"
            elif why is None and session.get("kind") != "PP" and _compiled_inside_ddp(ddp):
                why = "torch.compile inside the DDP wrapper"
            if why is not None:
                _auto_ddp_veto(auto, why)
        except Exception:
            # Every enrolled rank has to reach the collective: a local failure is a veto, not a skip.
            _auto_ddp_veto(auto, "distributed")
        if auto["phase"] == "off" or _CUDAGRAPH_STATE["off"] is not None:
            flag = 0
        elif auto["phase"] == "on":
            flag = 3
        elif auto["decision"] == "on":
            flag = 2
        else:
            flag = 1
    # Outside the try: a local failure must raise, else the other ranks' collective is skipped.
    group = session["group"] if "group" in session else ddp.process_group
    world = group.size()
    rank = session["rank"]
    vote = session["vote"]
    if rank is None:
        rank = dist.get_rank(group)
    if vote is None:
        vote = session["vote"] = torch.zeros(4, dtype = torch.int64, device = session["device"])
    for i, value in enumerate((flag * world + rank, count, -count, -flag)):
        vote[i] = value  # in place: no allocation at vote time
    try:
        dist.all_reduce(vote, op = dist.ReduceOp.MIN, group = group)
        low, lowest, negative_highest, negative_top = vote.tolist()
    except Exception:
        if live:
            _auto_ddp_veto(auto, "DDP agreement failed")
        session["done"] = True
        return
    agreed, vetoing = divmod(low, world)
    if lowest != -negative_highest:
        agreed, why = 0, "DDP vote counters differed among participating ranks"
    elif agreed == 0:
        if vetoing == rank:
            why = auto["why"] or f"graphs off here: {_CUDAGRAPH_STATE['off']}"
        else:
            why = f"rank {vetoing}: graphs off there"
    elif agreed == 1 and -negative_top == 3:
        agreed, why = 0, "graphs on in some ranks while another still probes"
    elif agreed == 1 and count >= _AUTO_DDP_MAX_PROBES:
        agreed, why = 0, f"a rank still probing after {count} forwards"
    if agreed == 0:
        if live:
            _auto_ddp_veto(auto, why)
        session["done"] = True
        return
    if agreed >= 2:
        if auto["phase"] == "probe":
            auto["phase"] = "on"
            auto["first"] = None
            session["switching"] = True  # this forward's blocks check the probed shape once more
            if session.get("keep") is not None:
                session["kept"] = True
                _keep_gathered(session, True)
            auto["pending"] = (
                auto.get("note", "Unsloth: block CUDA graphs on.")
                + f" (every {session.get('kind', 'DDP')} rank agreed)"
            )
        session["next"] = count + session["interval"]
        session["interval"] = min(session["interval"] * 2, max(1, _AUTO_DDP_RECHECK))
    else:
        session["next"] = count + 1


def _fsdp2_param_groups(module):
    fsdp2 = _fsdp2_type()
    out = []
    for m in module.modules() if fsdp2 else ():
        if not isinstance(m, fsdp2):
            continue
        try:
            state = m._get_fsdp_state()
        except Exception:
            continue
        groups = getattr(state, "_fsdp_param_groups", None)
        if groups is None:
            groups = [getattr(state, "_fsdp_param_group", None)]
        out.extend(g for g in groups if g is not None)
    return out


def _auto_fsdp2_local_reason(root):
    if _CUDAGRAPH_MODE != "auto":
        return "UNSLOTH_BLOCK_CUDAGRAPHS is not auto"
    if not _enabled():
        return "block compilation disabled"
    if not any(getattr(getattr(m, "forward", None), _MARK, False) for m in root.modules()):
        return "no compiled blocks in the FSDP2 model"
    param = next(root.parameters(), None)
    if param is None or not _auto_is_cuda(param):
        return "not a CUDA device"
    why = _auto_platform_reason()
    if why is not None:
        return why
    if _compiled_module(root):
        return "torch.compile of the FSDP2 model"
    return None


def _keep_gathered(session, on):
    keep = session["keep"]
    if isinstance(keep, weakref.WeakMethod):
        keep = keep()
    if keep is not None:
        keep(on)


def _auto_fsdp2_enroll(
    root,
    group,
    why = None,
    keep = None,
    device = None,
):
    if not _AUTO_FSDP2:
        return
    world = _auto_world()
    if world <= 1:
        return
    auto = _CUDAGRAPH_STATE["auto"]
    try:
        partial = group is None or group.size() != world
    except Exception:
        partial = True
    if partial:
        # Identical on every rank, or the collectives mismatch.
        _auto_ddp_veto(auto, why or "FSDP2 over part of the ranks")
        return
    try:
        why = why or _auto_fsdp2_local_reason(root)
    except Exception:
        why = "FSDP2 layout unavailable"
    members = weakref.WeakSet()
    try:
        members.update(root.modules())
        groups = _fsdp2_param_groups(root)
        import torch.distributed as dist

        backend = str(dist.get_backend(group)).lower()
        if device is None:
            param = next(root.parameters(), None)
            device = param.device if param is not None else torch.device("cpu")
        device = torch.device(device)
        if not (device.type == "cuda" and device.index is not None and "nccl" in backend):
            device = torch.device("cpu")
    except Exception:
        why = why or "FSDP2 layout unavailable"
        groups = []
        device = torch.device("cpu")
    try:
        import torch.distributed as dist
        rank = dist.get_rank(group)
        vote = torch.zeros(4, dtype = torch.int64, device = device)
    except Exception:
        why = why or "FSDP2 layout unavailable"
        rank, vote = None, None
    if isinstance(keep, types.MethodType):
        keep = weakref.WeakMethod(keep)
    # `groups` and a bound-method `keep` must be weak, or they keep the model this session is filed under alive.
    session = {
        "kind": "FSDP2",
        "owner": weakref.ref(root),
        "auto": auto,
        "members": members,
        "admitted": weakref.WeakKeyDictionary(),
        "owned": weakref.WeakKeyDictionary(),
        "why": why,
        "device": device,
        "group": group,
        "groups": [weakref.ref(g) for g in groups],
        "rank": rank,
        "vote": vote,
        "count": 0,
        "next": 1,
        "interval": 1,
        "done": False,
        "switching": False,
        "active": 0,
        "keep": keep,
        "kept": False,
    }
    _AUTO_DDP_SESSIONS[root] = session
    if _auto_fsdp2_pre_forward not in root._forward_pre_hooks.values():
        root.register_forward_pre_hook(_auto_fsdp2_pre_forward)
        try:
            root.register_forward_hook(_auto_fsdp2_post_forward, always_call = True)
        except TypeError:  # pragma: no cover - torch without always_call
            root.register_forward_hook(_auto_fsdp2_post_forward)
    previous = auto["ddp"]
    auto["ddp"] = session
    if previous:
        return
    if auto["phase"] == "on":
        _auto_ddp_veto(auto, "process group started after graphs went on")
    elif auto["first"] is not None and auto["phase"] == "probe":
        _auto_restart_probe(auto)


def _auto_fsdp2_pre_forward(root, args):
    if torch.compiler.is_compiling():
        return
    _auto_fsdp2_step(root, _dynamo_callback_active())


def _auto_fsdp2_post_forward(root, args, output):
    session = _AUTO_DDP_SESSIONS.get(root)
    if session is not None and session["active"] > 0:
        session["active"] -= 1


def _fsdp2_grad_sync(session):
    return all(getattr(g(), "reduce_grads", True) is not False for g in session["groups"])


@_DISABLE_DYNAMO
def _auto_fsdp2_step(root, compiling):
    session = _AUTO_DDP_SESSIONS.get(root)
    if session is None:
        return
    if not session["done"]:
        auto = session["auto"]
        live = _CUDAGRAPH_STATE["auto"] is auto and auto["ddp"] is session
        session["switching"] = False
        # Only grad-synced training forwards vote: their reduce-scatter is a collective every rank runs.
        if torch.is_grad_enabled() and root.training and _fsdp2_grad_sync(session):
            if compiling:
                if live:
                    _auto_ddp_veto(auto, "torch.compile around the FSDP2 model")
            else:
                session["count"] += 1
                if session["count"] >= session["next"]:
                    _auto_ddp_agree(auto, session, root, live)
    session["active"] += 1


# Launch/GPU on 2 RTX 3060s: 1.9 gained nothing (stages keep weights decoded; graphs decode again); 3+ cut a step 28-40%.
_PIPELINE_RATIO = 2.5
_PIPELINE_RATIO_PAIRS = 2.0  # DPO / KTO: 2.1 took 20% off, 1.4 nothing


def _pipeline_session():
    session = _CUDAGRAPH_STATE["auto"]["ddp"]
    if not session or session.get("kind") != "PP":
        return None
    trainer = _TRAINER[0]() if _TRAINER[0] is not None else None
    if trainer is None:
        return session
    ours = getattr(trainer, "_unsloth_pipeline_parallel", None) is session["owner"]()
    return session if ours and not _pipeline_uncompiled(trainer) else None


def _pipeline_uncompiled(trainer):
    # Set by pp_env._compile_long_runs on every stage or none: too few steps left to compile, so none to record.
    return bool(getattr(trainer, "_unsloth_compile_from_steps", 0))


def _pipeline_pads(session):
    # Must change at a vote only: every stage lays out the batch itself, and all need the same row length.
    return session["why"] is None and not session["done"] and session["count"] > 1


def pipeline_row_length(length):
    session = _pipeline_session()
    if _CUDAGRAPH_MODE != "auto" or session is None or not _pipeline_pads(session):
        return length
    return graph_bucket_length(length)


def _pipeline_local_reason(layers, device):
    if not _enabled():
        return "block compilation disabled"
    if not layers:
        return "no compiled blocks in this stage"
    if device.type != "cuda":
        return "not a CUDA device"
    if not _packed_rows_graphable_here():
        return "no flash attention for packed rows"
    return _auto_platform_reason()


def _pipeline_low_memory(device):
    """The first step runs unpadded and shows its peak: a stage near its limit then refuses for all (_auto_decide's rule)."""
    try:
        free, total = torch.cuda.mem_get_info(device)
    except Exception:
        return "free memory unknown"
    try:
        free += max(0, torch.cuda.memory_reserved(device) - torch.cuda.max_memory_allocated(device))
    except Exception:
        pass
    return f"{free / 2**30:.1f} GiB free" if free < _graph_memory_need(total) else None


def _pipeline_enroll(stage):
    import torch.distributed as dist

    auto = _CUDAGRAPH_STATE["auto"]
    device, group, why = torch.device(stage.device), stage.group, None
    backend = str(dist.get_backend(group)).lower()
    layers = []
    try:
        modules = list(stage.model.modules())
        layers = [m for m in modules if getattr(getattr(m, "forward", None), _MARK, False)]
        why = _pipeline_local_reason(layers, device)
        _set_block_peers(layers)
        auto["blocks"] = len(layers)
    except Exception:
        modules, why = [], "pipeline layout unavailable"
    session = {
        "kind": "PP",
        "owner": weakref.ref(stage),
        "auto": auto,
        "members": weakref.WeakSet(modules),
        "admitted": weakref.WeakKeyDictionary(),
        "owned": weakref.WeakKeyDictionary(),
        "why": why,
        "device": device if "nccl" in backend else torch.device("cpu"),
        "cuda": device,
        "group": group,
        "rank": dist.get_rank(group),
        "vote": None,
        "count": 0,
        "next": 1,
        "interval": 1,
        "done": False,
        "switching": False,
        "active": 0,
        "ran": False,
    }
    _AUTO_DDP_SESSIONS[stage] = session
    auto["ddp"] = session
    if auto["first"] is not None and auto["phase"] == "probe":
        _auto_restart_probe(auto)
    return session


@_DISABLE_DYNAMO
def pipeline_step_begins(stage, trainer = None):
    """Collective: every stage calls it each step, before its rows are padded."""
    world = _auto_world()
    if (
        _CUDAGRAPH_MODE != "auto"
        or not _AUTO_DDP
        or _pipeline_uncompiled(trainer)
        or world < 2
        or world != stage.num_stages
        or getattr(getattr(stage, "spec", None), "multi", False)
    ):
        return
    if trainer is not None:
        _TRAINER[0] = weakref.ref(trainer)
    session = _AUTO_DDP_SESSIONS.get(stage)
    auto = _CUDAGRAPH_STATE["auto"]
    if session is None:
        session = _pipeline_enroll(stage)
    if session["done"] or (session["count"] and not session["ran"]):
        return  # a batch that only waited for its accumulation window is no step
    session["ran"] = session["switching"] = False
    session["count"] += 1
    if session["count"] >= session["next"]:
        live = auto is session["auto"] and auto["ddp"] is session
        if live and session["count"] > 1 and auto["phase"] == "probe" and not auto["decision"]:
            why = _pipeline_low_memory(session["cuda"])
            if why is not None:
                _auto_ddp_veto(auto, why)
        _auto_ddp_agree(session["auto"], session, stage, live)


@contextlib.contextmanager
def pipeline_schedule_step(
    stage,
    micro_batches,
    trains = True,
):
    """With several micro-batches under way a block runs again before its backward: graphs would overwrite.
    `trains` is False for a pass without a backward, like DPO's reference."""
    session = _AUTO_DDP_SESSIONS.get(stage)
    if session is not None:
        session["ran"] = True
    if (
        session is None
        or session is not _pipeline_session()
        or session["count"] < 2
        or micro_batches != 1
    ):
        yield
        return
    session["active"] += 1
    session["reads"] = not trains
    try:
        yield
    finally:
        session["active"] -= 1
        session["reads"] = False


_NOT_OURS = object()


def _backend_compile_failed(e):
    """BackendCompilerFailed or a subclass (InductorError on torch 2.7+)."""
    return any(c.__name__ == "BackendCompilerFailed" for c in type(e).__mro__)


def _ddp_stock_phase(session, layer, phase, tracing):
    """None when traced (the enclosing graph owns the call) or outside the owning forward (no foreign veto)."""
    if tracing:
        return None
    if phase not in ("probe", "on") or not layer.training:
        return phase
    why = _auto_ddp_call_reason(session, layer)
    if why is _NOT_OURS:
        return None
    if why is not None:
        _auto_ddp_veto(_CUDAGRAPH_STATE["auto"], why)
        return _CUDAGRAPH_STATE["auto"]["phase"]
    return phase


def _auto_ddp_admit(session, layer):
    if session.get("kind") == "FSDP2":
        if layer not in session["admitted"]:
            if _has_dtensor(layer.parameters()):
                return "DTensor weights (tensor parallel)"
            session["admitted"][layer] = True
        return _auto_cp_reason()
    params = _block_params(layer)
    if session["admitted"].get(layer) is not params:
        # First call, or the parameter list changed since (a registration bumped the cache).
        if _has_dtensor(params):
            return "DTensor weights (FSDP2 / tensor parallel)"
        session["admitted"][layer] = params
    return _auto_cp_reason()


def _auto_ddp_call_reason(session, layer):
    """None (may take part), a veto reason, or _NOT_OURS (outside the DDP forward)."""
    owner = session["owner"]()
    if owner is None:
        return _NOT_OURS
    if torch._C._current_graph_task_id() != -1:
        # Checkpoint recompute: graphs only if the last forward ran in the owning DDP forward.
        if session["owned"].get(layer, False):
            return _auto_ddp_admit(session, layer)
        return _NOT_OURS
    hooked = session.get("kind") in ("FSDP2", "DeepSpeed", "PP")
    if not (session["active"] if hooked else _DDP._get_active_ddp_module() is owner):
        session["owned"][layer] = False
        return _NOT_OURS
    if layer not in session["members"]:
        return f"block outside the {session.get('kind', 'DDP')} module"
    session["owned"][layer] = True
    return _auto_ddp_admit(session, layer)


def _auto_platform_reason():
    if is_rocm_torch(torch):
        return "ROCm"
    if not torch.cuda.is_available():
        return "no CUDA device"
    from packaging.version import Version

    if Version(torch.__version__.split("+")[0]) < Version(_AUTO_MIN_TORCH):
        return f"torch < {_AUTO_MIN_TORCH}"
    return None


def _auto_static_reason(layer, hidden_states):
    if not _auto_is_cuda(hidden_states):
        return "not a CUDA tensor"
    why = _auto_platform_reason()
    if why is not None:
        return why
    why = _auto_distributed_reason(layer)
    if why is not None:
        return why
    total = trainable = 0
    for p in layer.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    if total and trainable * 2 > total:
        # Full finetuning copies every block weight grad per step.
        return "full finetuning"
    return None


def _auto_distributed_reason(layer):
    if _auto_world() <= 1:
        return None
    session = _CUDAGRAPH_STATE["auto"]["ddp"]
    if not session:
        return "distributed, not DDP" if _AUTO_DDP else "distributed"
    return session["why"]


_NONREENTRANT_WHY = "non-reentrant checkpointing"
_KEEP_PLAN_WAIT_PASSES = 4


def _keep_plan_unsettled():
    pending = getattr(sys.modules.get("unsloth.models._utils"), "checkpoint_skip_pending", None)
    return pending is not None and pending()


def _keep_plan_pending(auto, layer, outside):
    """Non-reentrant checkpointing checkpoints every layer until the keep planner runs; wait for it."""
    if not _keep_plan_unsettled():
        return False
    if not outside and auto["first"] is not None and auto["first"]() is layer:
        auto["plan_waits"] = auto.get("plan_waits", 0) + 1
    return auto.get("plan_waits", 0) <= _KEEP_PLAN_WAIT_PASSES


def _auto_call_reason(layer, hidden_states, args, kwargs):
    later = False
    if _packed_kwargs(kwargs) and not _packed_graphable(kwargs):
        auto = _CUDAGRAPH_STATE["auto"]
        quiet = auto["moe"] and not auto["ddp"]
        later = quiet and _packed_row_can_be_static(hidden_states, kwargs)
        if not later:
            return "packed / padding-free rows"
    if _grad_side_inputs(args, kwargs):
        return "a side input takes a gradient"
    if _in_nonreentrant_checkpoint() and (not _nonreentrant_graphs(layer) or _auto_world() > 1):
        return _NONREENTRANT_WHY
    if _MIXED_GRAPHS == "off" and _checkpoint_keep_mixed(layer):
        return "some layers keep activations, others recompute them"
    why = _moe_graphs_static_reason(layer)
    if why is not None:
        return why
    if _graphs_unsafe_int8(layer, note = False):
        return "8-bit layer"
    if _graphs_unsafe_dora(layer, note = False):
        return "DoRA on packed weights"
    if _graphs_unsafe_tensor_parallel(layer, note = False):
        return "tensor parallel"
    if (
        _flex_block_mask_call(args, kwargs, note = False)
        and not _hf_packed_graphable(kwargs)
        and not later
    ):
        return "flex attention"
    return None


def _auto_block_device(hidden_states):
    return hidden_states.device


def _times_this_pass(auto):
    """Launches beside the compiler look up to 5 times slower, as if graphs paid: none in the first step is timed, nor
    in a pass that compiles or follows one that did."""
    if auto["passes"] <= _AUTO_WARMUP_PASSES:
        return False
    step = _step_now()
    if step is None or auto["ddp"]:  # several ranks time the same pass
        return True
    if step == auto["step"] and auto["passes"] <= _AUTO_COMPILE_PASSES:
        return False
    if auto["quiet"] and _GRAPH_COSTS["compile"] == auto["compiled"]:
        return True
    if auto["passes"] > _SHORT_RUN_PASSES:
        _auto_off(auto, "every pass so far compiled something, so the layers could not be timed")
    return False


def _step_now():
    trainer = _TRAINER[0]() if _TRAINER[0] is not None else None
    return getattr(getattr(trainer, "state", None), "global_step", None)


def _auto_observe(layer, hidden_states, args, kwargs):
    """Returns "graphs", "plain", or "measure" (plain, timed)."""
    auto = _CUDAGRAPH_STATE["auto"]
    if auto["phase"] == "off":
        return "plain"
    auto["began"] = True
    session = auto["ddp"]
    if session:
        why = _auto_ddp_call_reason(session, layer)
        if why is _NOT_OURS:
            return "plain"
        if why is None and layer.training and _packed_kwargs(kwargs):
            why = _dist_packed_refusal()
            if why is None and not _packed_graphable(kwargs):
                why = f"packed / padding-free rows under {session.get('kind', 'DDP')}"
        if why is not None:
            _auto_ddp_veto(auto, why)
            return "plain"
    if auto["phase"] == "on":
        if session:
            shape = _graph_key(hidden_states, kwargs)
            # Padded length buckets are fine here, as in one process.
            if (
                session["switching"]
                and shape != auto["shape"]
                and not (_bucketed_shape(shape) and _bucketed_shape(auto["shape"]))
            ):
                _auto_ddp_veto(auto, "batch shape changed at the DDP switch")
                return "plain"
        elif (_AUTO_DDP or _AUTO_FSDP2 or _AUTO_DEEPSPEED) and _auto_world() > 1:
            # Graphs went on in one process, then a process group came up without a DDP model.
            _auto_ddp_veto(auto, "distributed, not DDP")
            return "plain"
        lead = auto.get("lead")
        if lead is not None and lead() is layer and layer.training:
            if not _IN_TRIAL[0] and torch._C._current_graph_task_id() == -1:
                _clock_starts(auto, _graph_key(hidden_states, kwargs))
        return "graphs"
    outside = _IN_TRIAL[0] or torch._C._current_graph_task_id() != -1
    if auto["first"] is None:
        if outside:
            return "plain"  # the trial / a recompute before any forward pass was seen
        why = _auto_static_reason(layer, hidden_states)
        if why is not None:
            _auto_off(auto, why)
            return "plain"
        auto["moe"] = auto["moe"] or _moe_layer(layer)
        if _quiet_probe() and _too_short_for_moe_graphs(auto):
            _auto_off(auto, _SHORT_RUN_WHY)
            return "plain"
        auto["first"] = weakref.ref(layer)
        key = _padded_key if auto["moe"] and not session else _graph_key
        auto["shape"] = key(hidden_states, kwargs)
        auto["device"] = _auto_block_device(hidden_states)
    why = _auto_call_reason(layer, hidden_states, args, kwargs)
    key = _padded_key if auto["moe"] and not session else _graph_key
    shape = auto["shape_now"] = key(hidden_states, kwargs)
    if why is None and shape != auto["shape"]:
        # Bucketed lengths are a few known shapes: keep probing across them.
        if not (_bucketed_shape(shape) and _bucketed_shape(auto["shape"])):
            why = "batch shape changed"
        else:
            seen = auto.setdefault("shapes", {auto["shape"]})
            seen.add(shape)
            if len(seen) > _BUCKET_MAX_SHAPES:
                why = "too many bucketed shapes"
    if why is None and _auto_block_device(hidden_states) != auto["device"]:
        # A device_map split: timing and free memory are only read on one device.
        why = "blocks on several devices"
    if (
        why == _NONREENTRANT_WHY or (why is None and _in_nonreentrant_checkpoint())
    ) and _keep_plan_pending(auto, layer, outside):
        return (
            "plain"  # no auto-off: the run path refuses this call too; kept layers may graph later
        )
    if why is not None:
        _auto_off(auto, why)
        return "plain"
    if outside:
        return "plain"
    if auto["decision"] != "on":
        _note_shape_use(layer, shape)
    if session and session.get("reads"):
        return "plain"  # the reference pass of DPO launches less: only what trains decides
    if not torch.is_grad_enabled() and _pipeline_session() and _pair_rows():
        # Checkpointed layers are not timed with pairs: no padding either, unless the plan may still keep them.
        if auto["first"]() is layer and not auto["passes"] and not _keep_plan_unsettled():
            _auto_ddp_veto(auto, "pairs with checkpointed layers over several stages")
        return "plain"
    if auto["first"]() is layer:  # a new forward pass
        if auto["decision"] == "on":
            if session:
                return "plain"  # the DDP hook turns graphs on, in one forward for every rank
            if auto["moe"] and _batch_not_padded_yet(auto, hidden_states, kwargs):
                return "plain"
            if _plain_passes_missing(auto):
                _clock_starts(auto, shape)
                return "plain"
            auto["phase"] = "on"
            auto["lead"], auto["first"] = auto["first"], None
            _clock_starts(auto, shape)
            return "graphs"
        auto["passes"] += 1
        auto.setdefault("step", _step_now())
        compiled = _GRAPH_COSTS["compile"]
        auto["quiet"], auto["compiled"] = auto.get("compiled") == compiled, compiled
        auto["packed_recompute"] = _packed_kwargs(kwargs) and _in_nonreentrant_checkpoint()
        if auto.get("detail") and auto["decision"] is None:
            _auto_settle(auto)
        if not session and layer.training and auto["phase"] == "probe":
            _clock_starts(auto, shape)
    if (
        len(auto["host"]) < _AUTO_MEASURE_CALLS
        and (session or _sample_here(auto, layer))
        and _times_this_pass(auto)
    ):
        if auto["moe"] and not _moe_layer(layer):
            return "plain"
        if not session:
            auto["sampled"] = (auto["passes"], 1 + _samples_now(auto))
            auto["clock"]["open"] = None  # the timed call waits for the GPU
        return "measure"
    return "plain"


def _samples_now(auto):
    passes, taken = auto.get("sampled", (0, 0))
    return taken if passes == auto["passes"] else 0


def _sample_here(auto, layer):
    """A Trainer's samples come from several batches, two each (one at several lengths), and every second pass stays
    untimed."""
    if _step_now() is None:
        return True
    blocks = _CUDAGRAPH_STATE["plan"]["layers"]
    if len(blocks) > 1 and auto["first"]() is layer:
        return False  # its caches are cold
    taken = _samples_now(auto)
    if not taken:
        return auto["passes"] - auto.get("sampled", (0, 0))[0] > 1
    return taken < (1 if len(_CUDAGRAPH_STATE["plan"]["uses"]) > 1 else 2)


def _auto_decide(auto, device):
    # Medians: one slow sample on a busy host must not decide.
    host, gpu = (len(auto[k]) * statistics.median(auto[k]) for k in ("host", "gpu"))
    ratio = host / max(gpu, 1e-9)
    detail = f"block launch {host * 1e3 / len(auto['host']):.2f} ms vs GPU {gpu * 1e3 / len(auto['gpu']):.2f} ms"
    auto["ratio"] = ratio
    if ratio < _auto_ratio(device):
        _auto_off(auto, f"GPU-bound: {detail}")
        return
    try:
        free, total = torch.cuda.mem_get_info(device)
    except Exception:
        _auto_off(auto, "free memory unknown")
        return
    need = _graph_memory_need(total)
    if free < need:
        _auto_off(auto, f"{free / 2**30:.1f} GiB free")
        return
    # Per block and forward pass, median: the first timed call can include one-off setup.
    host, gpu = statistics.median(auto["host"]), statistics.median(auto["gpu"])
    auto["saving"] = _SAVING_PER_LAUNCH * max(0.0, host - gpu)
    auto["launch"] = host
    if _AUTO_RATIO is None and auto.get("tokens"):
        auto["worth"] = _WORTH_MARGIN * statistics.median(auto["tokens"]) * host / max(gpu, 1e-9)
        auto["worth"] /= _auto_ratio(device)
    auto["careful"] = (
        _careful_share(host, gpu) if auto["moe"] and _careful_moe_device(device) else None
    )
    auto["detail"] = detail
    _auto_settle(auto)


def _careful_moe_device(device):
    try:
        return tuple(torch.cuda.get_device_capability(device)) in _MOE_CAREFUL_CAPS
    except Exception:
        return True


def _careful_share(host, gpu):
    """How much of the estimated saving the second MoE estimate leaves, 0 to 1."""
    saving = _SAVING_PER_LAUNCH * (host - gpu)
    if saving <= 0:
        return 0.0
    return min(1.0, max(0.0, _MOE_STEP_LAUNCH * host - _MOE_STEP_GPU * gpu) / saving)


def _auto_settle(auto):
    """One shape is judged at once; several are watched first, to show how often each recurs."""
    detail = auto["detail"]
    plan = _CUDAGRAPH_STATE["plan"]
    lengths = _lengths_alone(auto)
    watched = plan["seen"] >= (_LENGTHS_PASSES if lengths else _SHORT_RUN_PASSES)
    if lengths and _plain_passes_missing(auto, _LENGTHS_TIMED):
        watched = plan["seen"] >= _SHORT_RUN_PASSES
    if not _run_pays_for_graphs():
        if (len(plan["uses"]) == 1 or watched) and _forwards_left():
            _auto_off(auto, _SHORT_RUN_WHY)
        return
    careful = auto.get("wary") or (lengths or _quiet_probe()) and _SHAPE_PAYBACK > 0
    if careful and not watched:
        return  # watching is free here; the shapes to come price the recording
    room = _planned_room(auto["first"] and auto["first"]())
    pool = _graph_pool_bytes(plan["uses"], math.inf if room is None else room)
    if not pool and any(map(_moe_layer, plan["layers"])):
        # The margin alone only covers a dense model's pool.
        _auto_off(auto, "the graph pool of these MoE blocks could not be estimated")
        return
    if not _graph_memory_ok(auto["device"], pool):
        _auto_off(auto, f"no room for a graph pool of about {pool / 2**30:.1f} GiB")
        return
    auto["decision"] = "on"
    auto["note"] = (
        f"Unsloth: block CUDA graphs on (one batch shape, {detail}). "
        "UNSLOTH_BLOCK_CUDAGRAPHS=0 keeps them off."
    )
    if not auto["ddp"]:
        auto["pending"] = auto["note"]  # DDP: once every rank agreed


def _auto_time(call, device):
    """The sleep lets launches queue behind it; host and GPU are None when timing is unavailable."""
    try:
        guard = torch.cuda.device(device)
    except Exception:
        return call(), None, None
    with guard:
        try:
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing = True)
            end = torch.cuda.Event(enable_timing = True)
            torch.cuda._sleep(_AUTO_SLEEP_CYCLES)
            start.record()
        except Exception:
            return call(), None, None
        t0 = time.perf_counter()
        out = call()
        host = time.perf_counter() - t0
        try:
            end.record()
            end.synchronize()
            return out, host, start.elapsed_time(end) / 1e3
        except Exception:
            return out, None, None


def _auto_measure(call, hidden_states):
    auto = _CUDAGRAPH_STATE["auto"]
    out, host, gpu = _auto_time(call, hidden_states.device)
    if auto["phase"] != "probe" or auto["decision"] is not None:
        return out
    if host is None or gpu is None:
        _auto_off(auto, "timing unavailable")
        return out
    if not auto["ddp"] and _GRAPH_COSTS["compile"] != auto.get("compiled", _GRAPH_COSTS["compile"]):
        return out  # this call compiled
    auto["host"].append(host)
    auto["gpu"].append(gpu)
    auto.setdefault("tokens", []).append(max(1, math.prod(hidden_states.shape[:-1])))
    if len(auto["host"]) >= _AUTO_MEASURE_CALLS:
        _auto_decide(auto, hidden_states.device)
    return out


def _note_block_mask_call(layer, args, kwargs):
    flex = _flex_block_mask_call(args, kwargs)
    seen = layer.__dict__.get("_unsloth_block_flex_only")
    if seen is False or seen is flex:
        return flex
    # None -> True on a first BlockMask call; True -> False (sticky) on a call without one.
    layer.__dict__["_unsloth_block_flex_only"] = flex
    observer = layer.__dict__.get("_unsloth_block_flex_observer")
    if observer is not None and (flex or seen is True):
        observer(layer)
    return flex


def _ddp_optimizer_mode():
    # optimize_ddp splits graphs only for "ddp_optimizer" (or True); see convert_frame.py.
    getter = getattr(torch._dynamo.utils, "get_optimize_ddp_mode", None) or getattr(
        torch._dynamo.config, "_get_optimize_ddp_mode", None
    )
    if getter is not None:
        return getter() == "ddp_optimizer"
    return getattr(torch._dynamo.config, "optimize_ddp", False) is True


try:
    from torch.nn.parallel import DistributedDataParallel as _DDP
except Exception:
    _DDP = None


def _install_ddp_enrollment():
    if not _AUTO_DDP or _DDP is None:
        return
    init = _DDP.__init__
    if getattr(init, "_unsloth_block_ddp_enroll", False):
        return

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        _auto_ddp_enroll(self)

    __init__._unsloth_block_ddp_enroll = True
    _DDP.__init__ = __init__


_install_ddp_enrollment()


def _auto_deepspeed_local_reason(engine):
    """Why this DeepSpeed engine never takes part (None: it may); the same answer on every rank."""
    if _CUDAGRAPH_MODE != "auto":
        return "UNSLOTH_BLOCK_CUDAGRAPHS is not auto"
    if not _enabled():
        return "block compilation disabled"
    module = engine.module
    if not any(getattr(getattr(m, "forward", None), _MARK, False) for m in module.modules()):
        return "no compiled blocks in the DeepSpeed model"
    param = next(module.parameters(), None)
    if param is None or not _auto_is_cuda(param):
        return "not a CUDA device"
    why = _auto_platform_reason()
    if why is not None:
        return why
    # ZeRO-3 gathers weights inside the block.
    if int(engine.zero_optimization_stage()) not in (0, 1, 2):
        return "DeepSpeed ZeRO-3"
    offload = getattr(engine, "zero_offload_optimizer", lambda: None)()
    if (
        offload is not None
        and str(getattr(offload, "device", "none")).split(".")[-1].lower() != "none"
    ):
        return "DeepSpeed optimizer offload"
    if type(engine).__name__ == "PipelineEngine" or getattr(engine, "pipeline_parallelism", False):
        return "pipeline parallel"
    if int(getattr(engine, "mp_world_size", 1) or 1) > 1:
        return "DeepSpeed model parallel"
    if int(getattr(engine, "sequence_parallel_size", 1) or 1) > 1:
        return "DeepSpeed sequence parallel"
    if getattr(engine, "_is_compiled", False) or _compiled_module(module):
        return "torch.compile of the DeepSpeed engine"
    if _has_dtensor(module.parameters()):
        return "DTensor weights (tensor parallel)"
    return None


def _auto_deepspeed_enroll(engine):
    """Must run on every rank right after accelerate builds a DeepSpeed engine."""
    if not _AUTO_DEEPSPEED:
        return
    world = _auto_world()
    if world <= 1:
        return
    auto = _CUDAGRAPH_STATE["auto"]
    import torch.distributed as dist

    try:
        group = getattr(engine, "seq_data_parallel_group", None) or getattr(
            engine, "data_parallel_group", None
        )
        group = group if group is not None else dist.group.WORLD
        partial = dist.get_world_size(group) != world
    except Exception:
        group, partial = None, True
    if partial:
        _auto_ddp_veto(auto, "DeepSpeed over part of the ranks")
        return
    try:
        why = _auto_deepspeed_local_reason(engine)
    except Exception:
        why = "DeepSpeed layout unavailable"
    members = weakref.WeakSet()
    try:
        members.update(engine.module.modules())
        backend = str(dist.get_backend(group)).lower()
        param = next(engine.module.parameters(), None)
        device = param.device if param is not None else torch.device("cpu")
        if not (device.type == "cuda" and device.index is not None and "nccl" in backend):
            device = torch.device("cpu")
        rank = dist.get_rank(group)
        vote = torch.zeros(4, dtype = torch.int64, device = device)
    except Exception:
        why = why or "DeepSpeed layout unavailable"
        device, rank, vote = torch.device("cpu"), None, None
    session = {
        "kind": "DeepSpeed",
        "owner": weakref.ref(engine),
        "auto": auto,
        "members": members,
        "admitted": weakref.WeakKeyDictionary(),
        "owned": weakref.WeakKeyDictionary(),
        "why": why,
        "device": device,
        "group": group,
        "rank": rank,
        "vote": vote,
        "count": 0,
        "next": 1,
        "interval": 1,
        "done": False,
        "switching": False,
        "active": 0,
    }
    _AUTO_DDP_SESSIONS[engine] = session
    if _auto_deepspeed_pre_forward not in engine._forward_pre_hooks.values():
        engine.register_forward_pre_hook(_auto_deepspeed_pre_forward)
        try:
            engine.register_forward_hook(_auto_fsdp2_post_forward, always_call = True)
        except TypeError:  # pragma: no cover - torch without always_call
            engine.register_forward_hook(_auto_fsdp2_post_forward)
    previous = auto["ddp"]
    auto["ddp"] = session
    if previous:
        return
    if auto["phase"] == "on":
        _auto_ddp_veto(auto, "process group started after graphs went on")
    elif auto["first"] is not None and auto["phase"] == "probe":
        _auto_restart_probe(auto)


def _auto_deepspeed_pre_forward(engine, args):
    if torch.compiler.is_compiling():
        return
    _auto_deepspeed_step(engine, _dynamo_callback_active())


@_DISABLE_DYNAMO
def _auto_deepspeed_step(engine, compiling):
    session = _AUTO_DDP_SESSIONS.get(engine)
    if session is None:
        return
    if not session["done"]:
        auto = session["auto"]
        live = _CUDAGRAPH_STATE["auto"] is auto and auto["ddp"] is session
        session["switching"] = False
        # Every rank runs each training micro step; no_sync (ZeRO-0/1) may be rank-local.
        if (
            torch.is_grad_enabled()
            and engine.training
            and not getattr(engine, "inside_no_sync_ctxt", False)
        ):
            if compiling:
                if live:
                    _auto_ddp_veto(auto, "torch.compile around the DeepSpeed engine")
            else:
                session["count"] += 1
                if session["count"] >= session["next"]:
                    _auto_ddp_agree(auto, session, engine, live)
    session["active"] += 1


def _install_deepspeed_enrollment():
    if not _AUTO_DEEPSPEED:
        return
    try:
        from accelerate import Accelerator
    except Exception:
        return
    prepare = getattr(Accelerator, "_prepare_deepspeed", None)
    if prepare is None or getattr(prepare, "_unsloth_block_deepspeed_enroll", False):
        return

    @functools.wraps(prepare)
    def _prepare_deepspeed(self, *args, **kwargs):
        out = prepare(self, *args, **kwargs)
        engine = getattr(getattr(self, "deepspeed_engine_wrapped", None), "engine", None)
        if isinstance(engine, torch.nn.Module) and hasattr(engine, "zero_optimization_stage"):
            _auto_deepspeed_enroll(engine)
        return out

    _prepare_deepspeed._unsloth_block_deepspeed_enroll = True
    Accelerator._prepare_deepspeed = _prepare_deepspeed


_install_deepspeed_enrollment()


def _no_ddp_graph_split():
    """DDPOptimizer splits can make non-reentrant checkpoint recomputes save different tensors (CheckpointError)."""
    try:
        if _DDP is None or _DDP._get_active_ddp_module() is None or not _ddp_optimizer_mode():
            return contextlib.nullcontext()
    except Exception:
        return contextlib.nullcontext()
    return torch._dynamo.config.patch(optimize_ddp = False)


def _isolate_supported():
    # torch 2.13+: isolate_recompiles gives each region its own cache bucket.
    try:
        params = inspect.signature(torch.compile).parameters
    except (TypeError, ValueError):
        return False
    return "isolate_recompiles" in params and "recompile_limit" in params


_ISOLATE_RECOMPILES = _isolate_supported()
# torch 2.12: a global limit raise misses the autograd thread that runs a reentrant checkpoint's recompute.
try:
    _PER_CALL_RECOMPILE_LIMIT = "recompile_limit" in inspect.signature(torch.compile).parameters
except (TypeError, ValueError):
    _PER_CALL_RECOMPILE_LIMIT = False


try:
    _set_lru_cache = torch._C._dynamo.eval_frame._set_lru_cache
except AttributeError:
    _set_lru_cache = None


@contextlib.contextmanager
def _oldest_graph_first():
    """Keeps a non-reentrant recompute on its forward's graph; dynamo tries the last used graph first."""
    previous = _set_lru_cache(False)
    try:
        yield
    finally:
        _set_lru_cache(previous is not False)


if _set_lru_cache is None:
    _oldest_graph_first = contextlib.nullcontext

_GGUF_MODULE = "unsloth.models.gguf_packed"


def _gguf_dynamic_params(layer = None):
    if layer is not None:
        active = layer.__dict__.get("_unsloth_gguf_shared_graph", False) or layer.__dict__.get(
            "_unsloth_gguf_dynamic_experts", False
        )
        if not active and "_unsloth_gguf_int8_linears" in layer.__dict__:
            gguf = sys.modules.get(_GGUF_MODULE)
            active = gguf is not None and gguf.int8_layer_dynamic(layer)
    else:
        gguf = sys.modules.get(_GGUF_MODULE)
        active = gguf is not None and getattr(gguf, "SHARED_GRAPH_ACTIVE", (False,))[0]
    if not active:
        return contextlib.nullcontext()
    if not torch._dynamo.config.force_parameter_static_shapes:
        return contextlib.nullcontext()
    return torch._dynamo.config.patch(force_parameter_static_shapes = False)


def _choose_gguf_shared_graph(compiled_layers, kinds):
    gguf = sys.modules.get(_GGUF_MODULE)
    if gguf is None or not hasattr(gguf, "choose_shared_graph"):
        return
    config = torch._dynamo.config
    for cls in dict.fromkeys(type(layer) for layer in compiled_layers):
        n = len(kinds.get(cls, ())) or 1
        if _ISOLATE_RECOMPILES:
            budget = _region_recompile_limit(n)
        else:
            name = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
            budget = max(getattr(config, name, 8), 4 * n)
        group = [layer for layer in compiled_layers if type(layer) is cls]
        mixes, shared = gguf.choose_shared_graph(group, budget, _layer_kind)
        if hasattr(gguf, "_mark_int8_layer_dims"):
            gguf._mark_int8_layer_dims(group)
        if shared and mixes:
            n_shared = sum(
                bool(layer.__dict__.get("_unsloth_gguf_shared_graph")) for layer in group
            )
            # Eligibility, not a graph count: layer kinds (full / sliding attention) still compile separately.
            note = (
                "every layer runs the type-independent GGUF ops."
                if n_shared == len(group)
                else f"{n_shared} of {len(group)} layers run the type-independent GGUF ops."
            )
            _rank0_note(
                ("gguf_shared_graph", cls.__name__),
                f"Unsloth: {cls.__name__} has {mixes} GGUF type mixes: {note}",
            )


_CLASS_MAY_SPLIT = set()


def _call_recompile_limit(cls, kinds, may_split, seen):
    """torch 2.12 fixes per-call compile kwargs at first wrap and autograd threads see the default limit."""
    if _ISOLATE_RECOMPILES or not _PER_CALL_RECOMPILE_LIMIT:
        return contextlib.nullcontext()
    config = torch._dynamo.config
    current = config.recompile_limit
    limit = _env_recompile_limit()
    if limit is None:
        split = may_split or cls in _CLASS_MAY_SPLIT
        need = 4 * max(kinds, _CLASS_KINDS.get(cls, 1)) * (2 if split else 1)
        limit = seen[0] = max(seen[0], current, need)
    if current == limit:
        return contextlib.nullcontext()
    return config.patch(recompile_limit = limit)


def _room_for_another_pool(cls, seen):
    """torch < 2.13: code compiled for released pools stays in the cache and counts toward the limit."""
    if _ISOLATE_RECOMPILES:
        return
    config = torch._dynamo.config
    name = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
    limit = max(seen[0], getattr(config, name)) + max(8, 8 * _CLASS_KINDS.get(cls, 1))
    seen[0] = limit
    setattr(config, name, limit)


def _env_recompile_limit():
    try:
        env = int(os.environ.get("UNSLOTH_BLOCK_COMPILE_RECOMPILE_LIMIT", ""))
    except ValueError:
        return None
    return env if env > 0 else None


def _region_recompile_limit(kinds):
    return _env_recompile_limit() or max(16 * kinds + 16, 32)


# gpt-oss flex masks in attn recompile per length; DeepSeek-V4.1 Inductor fails on torch 2.14.
_SKIP = {"GptOssDecoderLayer", "DeepseekV41DecoderLayer"}
_MOE_ONE_GRAPH = os.environ.get(
    "UNSLOTH_BLOCK_CUDAGRAPHS_MOE_ONE_GRAPH", "1"
).strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


@contextlib.contextmanager
def _moe_routing_op_left_out(layer):
    """Leaves zoo's host-side routing op out when no checkpoint replays the call: it would split the graph."""
    zoo = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    unused = getattr(zoo, "moe_routing_op_unused", None)
    if unused is None or not _MOE_ONE_GRAPH or not _moe_layer(layer) or not unused():
        yield
        return
    flag = zoo.MOE_ROUTING_OP_UNUSED
    previous, flag[0] = flag[0], True
    try:
        yield
    finally:
        flag[0] = previous


# Classes left eager unless UNSLOTH_BLOCK_COMPILE=1.
_SKIP_UNLESS_FORCED = set()


def _enters_cuda_stream(layer):
    """Follows __wrapped__: transformers >= 5.23 wraps forward for checkpointing."""
    fn = getattr(type(layer), "forward", None)
    for _ in range(16):
        code = getattr(fn, "__code__", None)
        if code is not None and {"cuda", "stream"} <= set(code.co_names):
            return True
        fn = getattr(fn, "__wrapped__", None)
        if fn is None:
            return False
    return False


def _fetches_weights_inside(layer):
    """compressed-tensors fetches weights outside the card inside each module, which breaks the graph."""
    return any(hasattr(module._parameters, "onload_device") for module in layer.modules())


def _enabled():
    return os.environ.get("UNSLOTH_BLOCK_COMPILE", "1") != "0" and os.environ.get(
        "UNSLOTH_COMPILE_DISABLE", "0"
    ) not in ("1", "partial")


def _zero3_partitioned(layer = None):
    # Compiled regions see ZeRO-3's empty placeholder, not the gathered weight.
    module = sys.modules.get("transformers.integrations.deepspeed")
    ref = getattr(module, "_hf_deepspeed_config_weak_ref", None)
    config = ref() if ref is not None else None
    try:
        if config is not None and config.is_zero3():
            return True
    except Exception:
        pass
    if layer is not None and "deepspeed" in sys.modules:
        # Any parameter: adapters added outside zero.Init sit next to partitioned base weights.
        return any(hasattr(param, "ds_id") for param in layer.parameters())
    return False


def _forced_float32(module):
    # Inductor drops zoo's fp16 roundings. Stamped per layer: the env var only describes the latest load.
    forced = module.__dict__.get("_unsloth_forced_float32")
    if forced is None:
        forced = os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1"
    return forced


def _writes_globals(code):
    import dis
    if any(i.opname in ("STORE_GLOBAL", "DELETE_GLOBAL") for i in dis.get_instructions(code)):
        return True
    return any(_writes_globals(c) for c in code.co_consts if isinstance(c, types.CodeType))


def _rebind_closure(fn, depth):
    """Rebuilds a wrapper on fresh cells, since Dynamo must resolve the globals of the function it closes over."""
    import dis

    cells = getattr(fn, "__closure__", None)
    # _inline_compiled's dispatch already holds the rebound original.
    if not cells or depth <= 0 or getattr(fn, "_unsloth_block_inline", False):
        return fn
    # A wrapper that rebinds its free variables (nonlocal) shares its cells: leave it alone.
    if any(i.opname in ("STORE_DEREF", "DELETE_DEREF") for i in dis.get_instructions(fn.__code__)):
        return fn
    new_cells, rebound = [], {}
    for cell in cells:
        try:
            value = cell.cell_contents
        except ValueError:
            new_cells.append(cell)
            continue
        new = _rebind_globals(value, depth - 1) if isinstance(value, types.FunctionType) else value
        if new is not value:
            new_cells.append(types.CellType(new))
            rebound[id(value)] = new
        else:
            new_cells.append(cell)
    if not rebound:
        return fn
    out = types.FunctionType(
        fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, tuple(new_cells)
    )
    out.__kwdefaults__ = fn.__kwdefaults__
    out.__dict__.update(fn.__dict__)
    # _wrap compiles a checkpoint wrapper's __wrapped__: point it at the rebound function too.
    wrapped = fn.__dict__.get("__wrapped__")
    if id(wrapped) in rebound:
        out.__wrapped__ = rebound[id(wrapped)]
    out.__qualname__ = fn.__qualname__
    out.__module__ = fn.__module__
    return out


def _rebind_globals(fn, depth = 2):
    """Dynamo finds globals via sys.modules: rebuild fn on a registered copy, unless fn writes globals."""
    if not isinstance(fn, types.FunctionType):
        return fn
    fn = _rebind_closure(fn, depth)
    g = getattr(fn, "__globals__", None)
    if g is None or _writes_globals(fn.__code__):
        return fn
    mod = sys.modules.get(g.get("__name__"))
    if mod is not None and mod.__dict__ is g:
        return fn
    name = f"unsloth_block_globals_{id(g)}"
    holder = sys.modules.get(name)
    if holder is None:
        holder = types.ModuleType(name)
        holder.__dict__.update(g)
        holder.__dict__["__name__"] = name
        sys.modules[name] = holder
    new = types.FunctionType(
        fn.__code__, holder.__dict__, fn.__name__, fn.__defaults__, fn.__closure__
    )
    new.__kwdefaults__ = fn.__kwdefaults__
    new.__dict__.update(fn.__dict__)
    new.__qualname__ = fn.__qualname__
    new.__module__ = name
    return new


def _inline_compiled(fn):
    """Blocks call the original: inlining the torch.compile wrapper fails on torch 2.13 and 2.14."""
    original = getattr(fn, "_torchdynamo_orig_callable", None)
    if (
        not isinstance(original, types.FunctionType)
        or getattr(fn, "_torchdynamo_disable", False)
        or getattr(fn, "_unsloth_block_inline", False)
    ):
        return fn
    compiled = fn
    original = _rebind_globals(original)

    @functools.wraps(original, updated = ())
    def dispatch(*args, **kwargs):
        if torch.compiler.is_compiling():
            return original(*args, **kwargs)
        return compiled(*args, **kwargs)

    dispatch._unsloth_block_inline = True
    return dispatch


def _rebind_class(cls):
    for key, value in list(cls.__dict__.items()):
        new = _inline_compiled(value) if callable(value) else value
        if isinstance(new, types.FunctionType):
            new = _rebind_globals(new)
        if new is not value:
            setattr(cls, key, new)


def _without_gaps(obj):
    """Offloaded checkpointing may recompute with dense inputs, and dynamo guards on strides: densify slices."""
    if isinstance(obj, torch.Tensor):
        gaps = (
            obj.requires_grad
            and obj.layout == torch.strided
            and not obj.is_contiguous()
            and 0 not in obj.stride()
        )
        return obj.contiguous() if gaps else obj
    if type(obj) in (tuple, list):
        new = [_without_gaps(o) for o in obj]
        return obj if all(a is b for a, b in zip(new, obj)) else type(obj)(new)
    if type(obj) is dict:
        new = {k: _without_gaps(v) for k, v in obj.items()}
        return obj if all(new[k] is obj[k] for k in obj) else new
    return obj


def _relax_strict_dynamic(obj):
    """Views drop the strict mark, so a specialized length cannot raise ConstraintViolationError."""
    if isinstance(obj, torch.Tensor):
        return obj.view(obj.shape) if getattr(obj, "_dynamo_dynamic_indices", None) else obj
    if type(obj) in (tuple, list):
        new = [_relax_strict_dynamic(o) for o in obj]
        return obj if all(a is b for a, b in zip(new, obj)) else type(obj)(new)
    if type(obj) is dict:
        new = {k: _relax_strict_dynamic(v) for k, v in obj.items()}
        return obj if all(new[k] is obj[k] for k in obj) else new
    return obj


def _mark_seq_dynamic(
    seq_len,
    obj,
    batch = None,
):
    if isinstance(obj, torch.Tensor):
        # A 2-D float tensor that is not batch-first is a RoPE cos/sin lookup table: never mark it.
        if (
            obj.dim() == 2
            and obj.is_floating_point()
            and batch is not None
            and obj.shape[0] != batch
        ):
            return
        # A 3-D float tensor's last dim is a width even when it equals seq_len.
        last = obj.dim() - 1 if obj.dim() == 3 and obj.is_floating_point() else None
        for dim, size in enumerate(obj.shape):
            if size == seq_len and dim != last:
                torch._dynamo.maybe_mark_dynamic(obj, dim)
    elif isinstance(obj, (tuple, list)):
        for o in obj:
            _mark_seq_dynamic(seq_len, o, batch)
    elif isinstance(obj, dict):
        for o in obj.values():
            _mark_seq_dynamic(seq_len, o, batch)
    elif isinstance(obj, UserDict):
        # transformers' KVSharingDict is not a dict; the last dim of its K/V is the head width.
        for value in obj.values():
            for o in value if isinstance(value, (tuple, list)) else (value,):
                if isinstance(o, torch.Tensor):
                    for dim, size in enumerate(o.shape[:-1]):
                        if size == seq_len:
                            torch._dynamo.maybe_mark_dynamic(o, dim)


def _mark_batch_dynamic(batch, obj):
    # Mark the batch dim dynamic: an uneven last training batch (size >= 2) would recompile every graph.
    if isinstance(obj, torch.Tensor):
        if obj.dim() >= 2 and obj.shape[0] == batch:
            torch._dynamo.maybe_mark_dynamic(obj, 0)
    elif isinstance(obj, (tuple, list)):
        for o in obj:
            _mark_batch_dynamic(batch, o)
    elif isinstance(obj, (dict, UserDict)):
        for o in obj.values():
            _mark_batch_dynamic(batch, o)


_DYNAMIC_BATCH = os.environ.get("UNSLOTH_BLOCK_COMPILE_DYNAMIC_BATCH", "1") != "0"
# Per-document metadata of a packed row: one entry per document (+1 for cu_seqlens).
_PACKED_LENGTH_KWARGS = ("packed_seq_lengths", "cu_seq_lens_q", "cu_seq_lens_k", "cu_seqlens")


def _mark_packed_dynamic(kwargs, seq_len = None):
    # Document count changes between packed batches; unmarked, blocks recompile.
    for key in _PACKED_LENGTH_KWARGS:
        value = kwargs.get(key)
        if isinstance(value, torch.Tensor) and value.dim() == 1:
            torch._dynamo.maybe_mark_dynamic(value, 0)
    # Qwen4 QSA int counts masks run past seq_len by alignment slots, so the match above misses them.
    mask = kwargs.get("attention_mask")
    if (
        seq_len is not None
        and isinstance(mask, torch.Tensor)
        and mask.dim() in (1, 2)
        and not mask.is_floating_point()
        and mask.dtype != torch.bool
        and mask.shape[-1] > seq_len
    ):
        torch._dynamo.maybe_mark_dynamic(mask, mask.dim() - 1)


# State of fla's opaque op: None until a GatedDeltaNet layer ran its self-check, then True / False.
_GDN_OP = [None]
# Whether packed batches (cu_seqlens) may use the op, from its self-check.
_GDN_VARLEN = [False]
# Dense self-check result; False while a packed first batch defers it.
_GDN_DENSE = [True]
_GDN_DENSE_INPUTS = [None]
_GDN_DENSE_CHECK_SHAPE = (2, 512)
# ROCm gfx11 device indices where fla's float32 kernels fault.
_GDN_FP32_FAULTS = [frozenset()]


def _rocm_fp32_fault_devices():
    if not is_rocm_torch(torch):
        return frozenset()
    try:
        return frozenset(
            index
            for index in range(torch.cuda.device_count())
            if str(torch.cuda.get_device_properties(index).gcnArchName).lower().startswith("gfx11")
        )
    except Exception:
        return frozenset()


_GDN_AUTOCAST = [os.environ.get("UNSLOTH_GDN_AUTOCAST", "1") != "0"]
# ROCm gfx10 device indices (RX 5000 / 6000), where bf16 kernels end the process (#7922).
_GDN_NO_BF16 = [frozenset()]


def _rocm_cards_without_bf16():
    if not is_rocm_torch(torch):
        return frozenset()
    try:
        # Both must agree: the self-check compares the compiled op with zoo's kernel.
        from unsloth_zoo.temporary_patches.fla_vendor import _rocm_cards_without_bf16 as cards
        return cards()
    except Exception:
        pass  # an older unsloth_zoo
    from ..device_type import arch_lacks_bf16

    def lacks_bf16(index):
        try:
            return arch_lacks_bf16(torch.cuda.get_device_properties(index).gcnArchName)
        except Exception:
            return True  # unreadable: float32 is slow, but cannot end the process

    return frozenset(index for index in range(torch.cuda.device_count()) if lacks_bf16(index))


def _gdn_fp32_faults(q):
    return (
        q.dtype == torch.float32
        and bool(_GDN_FP32_FAULTS[0])
        and q.device.type == "cuda"
        and q.device.index in _GDN_FP32_FAULTS[0]
    )


_GDN_STATS = {
    "self_check": None,
    "routed": 0,
    "op": 0,
    "fallback": 0,
    "fp32_torch": 0,
    "unrouted": 0,
    "conv_op": 0,
    "conv_torch": 0,
}
_GDN_UNROUTED_NOTE = (
    "Unsloth: Warning: {} calls fla's chunk_gated_delta_rule through a path Unsloth could not "
    "route to its compiled op; every linear-attention layer graph-breaks (slower, still correct)."
)


def _count_gdn_op(ctx = None):
    _GDN_STATS["op"] += 1


def _count_gdn_fallback(ctx = None):
    _GDN_STATS["fallback"] += 1


def _count_gdn_fp32(ctx = None):
    _GDN_STATS["fp32_torch"] += 1


def _count_conv_op(ctx = None):
    _GDN_STATS["conv_op"] += 1


def _count_conv_torch(ctx = None):
    _GDN_STATS["conv_torch"] += 1


try:
    from torch._dynamo.comptime import comptime as _comptime
except Exception:
    _comptime = None


def _count_at_trace(fn):
    # comptime adds no op or guard; an in-graph dict update would recompile.
    if _comptime is not None:
        _comptime(fn, fn)


def get_gdn_stats():
    return dict(_GDN_STATS)


def _hub_forwarded_params(fn):
    """Keywords transformers' hub-kernel wrapper passes on to fla; None if fn is not a hub call."""
    for _ in range(8):
        code = getattr(fn, "__code__", None)
        if code is not None and fn.__closure__:
            cells = dict(zip(code.co_freevars, fn.__closure__))
            if "implementation" in cells and "applicable_params" in cells:
                try:
                    return frozenset(cells["applicable_params"].cell_contents)
                except (ValueError, TypeError):
                    return None
        fn = getattr(fn, "_unsloth_undisabled", None) or getattr(fn, "__wrapped__", None)
        if fn is None:
            break
    return None


def _gdn_fp32_fn_id(original):
    # The registry keeps its callables for the process, so register only on hosts with a gfx11 GPU.
    if not (_GDN_FP32_FAULTS[0] or _rocm_fp32_fault_devices()):
        return None
    try:
        from . import _gdn_op
        return None if _gdn_op._gdn_fp32 is None else _gdn_op.fp32_fn_id(original)
    except Exception:
        return None


def _gdn_autocast_bf16(dtype, device):
    """Under bf16 autocast, fla's float32 kernels run about 100 times slower, so float32 is lowered."""
    return (
        dtype == torch.float32
        and device.type == "cuda"
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and _GDN_AUTOCAST[0]
        and device.index not in _GDN_NO_BF16[0]
    )


def _gdn_chunk_adapter(original):
    forwarded = _hub_forwarded_params(original)
    fp32_id = _gdn_fp32_fn_id(original)

    # updated = (): the original's __dict__ carries torch.compiler.disable's marker.
    @functools.wraps(original, updated = ())
    def chunk_gated_delta_rule(
        q,
        k,
        v,
        g = None,
        beta = None,
        **kwargs,
    ):
        cu_seqlens = (
            kwargs.get("cu_seqlens") if forwarded is None or "cu_seqlens" in forwarded else None
        )
        # The dtype test here keeps bf16 / fp16 blocks free of a guard on the helper.
        lowered = q.dtype == torch.float32 and _gdn_autocast_bf16(q.dtype, q.device)
        if (
            _GDN_OP[0]
            and torch.compiler.is_compiling()
            # A prefix-trie row (TRL AsyncGRPO) scans along each sample's path, not the packed order.
            and "tree_segment_parents" not in kwargs
            and kwargs.get("use_qk_l2norm_in_kernel") is True
            and (lowered or not _gdn_fp32_faults(q))
            and (_GDN_DENSE[0] if cu_seqlens is None else (_GDN_VARLEN[0] and q.shape[0] == 1))
            and all(
                value is None or value is False
                for key, value in kwargs.items()
                if key not in ("use_qk_l2norm_in_kernel", "cu_seqlens")
                and (forwarded is None or key in forwarded)
            )
        ):
            if lowered:
                # The gate g stays float32, as in a bf16 model.
                q, k, v, beta = (t.to(torch.bfloat16) for t in (q, k, v, beta))
            # Inductor pins a custom op's input strides; a sliced input fails at the next length.
            q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
            scale = q.shape[-1] ** -0.5
            _count_at_trace(_count_gdn_op)
            if cu_seqlens is None:
                out = torch.ops.unsloth.qwen3_5_gdn_chunk_v2(q, k, v, g, beta, scale)
            else:
                out = torch.ops.unsloth.qwen3_5_gdn_chunk_v2(
                    q, k, v, g, beta, scale, cu_seqlens.contiguous()
                )
            return (out[0].to(torch.float32) if lowered else out[0]), None
        if _GDN_OP[0] and torch.compiler.is_compiling():
            if (
                fp32_id is not None
                and _gdn_fp32_faults(q)
                and g is not None
                and beta is not None
                and "tree_segment_parents" not in kwargs
                and kwargs.get("use_qk_l2norm_in_kernel") is True
                and all(
                    value is None or value is False
                    for key, value in kwargs.items()
                    if key not in ("use_qk_l2norm_in_kernel", "cu_seqlens")
                    and (forwarded is None or key in forwarded)
                )
            ):
                # One opaque op, since a disabled call would break the graph.
                _count_at_trace(_count_gdn_fp32)
                # Trace-time constant: keep the forward's autograd graph only when a backward follows.
                keep = int(
                    torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, g, beta))
                )
                if cu_seqlens is None:
                    out = torch.ops.unsloth.qwen3_5_gdn_fp32_torch(q, k, v, g, beta, fp32_id, keep)
                else:
                    out = torch.ops.unsloth.qwen3_5_gdn_fp32_torch(
                        q, k, v, g, beta, fp32_id, keep, cu_seqlens
                    )
                return out, None
            _count_at_trace(_count_gdn_fallback)
        return original(q, k, v, g, beta, **kwargs)

    chunk_gated_delta_rule._unsloth_block_adapter = True
    return chunk_gated_delta_rule


def _hub_func_cell(fn):
    code = getattr(fn, "__code__", None)
    if (
        code is None
        or not fn.__closure__
        or not str(getattr(fn, "__qualname__", "")).endswith(
            "_create_func_module.<locals>.Func.forward"
        )
    ):
        return None
    cells = dict(zip(code.co_freevars, fn.__closure__))
    return cells.get("func")


def _tree_op_cell(fn):
    # GRPO's PrefixGrouper and TRL's tree patch (rl.py) wrap the kernel's module global and hold it as `op`.
    if not getattr(fn, "_unsloth_tree_recurrent", False):
        return None
    code = getattr(fn, "__code__", None)
    return dict(zip(code.co_freevars, fn.__closure__ or ())).get("op") if code else None


def _raw_fla_kernel(fn):
    return (
        callable(fn)
        and not getattr(fn, "_unsloth_block_adapter", False)
        and str(getattr(fn, "__module__", "")).endswith("fla.ops.gated_delta_rule.chunk")
    )


def _gdn_call_target(fn, depth = 6):
    for _ in range(depth):
        if getattr(fn, "_unsloth_block_adapter", False):
            return "adapter"
        defaults = getattr(fn, "__kwdefaults__", None) or {}
        # Packing's scan wrapper holds the kernel as `_orig`, its namespace probe as `_fn`.
        inner = defaults.get("_orig")
        if not callable(inner) and str(defaults.get("_name", "")).endswith(
            "chunk_gated_delta_rule"
        ):
            inner = defaults.get("_fn")
        if callable(inner):
            fn = inner
            continue
        if _raw_fla_kernel(fn):
            return "fla"
        if isinstance(fn, torch.nn.Module):
            cell = _hub_func_cell(getattr(type(fn), "forward", None))
        else:
            code = getattr(fn, "__code__", None)
            cells = dict(zip(code.co_freevars, fn.__closure__ or ())) if code is not None else {}
            cell = cells.get("implementation") or _tree_op_cell(fn)
        if cell is None:
            return None
        try:
            fn = cell.cell_contents
        except ValueError:
            return None
    return None


def _gdn_routed(gdn):
    module = sys.modules.get(type(gdn).__module__)
    targets = set()
    for space in (
        gdn.__dict__,
        gdn.__dict__.get("_kernel_funcs") or {},
        getattr(module, "__dict__", {}),
    ):
        for key, value in list(space.items()):
            if (
                isinstance(key, str)
                and key.endswith("chunk_gated_delta_rule")
                and "recurrent" not in key
            ):
                targets.add(_gdn_call_target(value))
    return "adapter" in targets and "fla" not in targets


def _route_fla_kernel():
    """Repoints namespace refs from fla's kernel to the adapter, found by gc referrers; closures are left alone"""
    import gc

    # gc.get_referrers skips frozen objects, so thaw before the walk or the op never engages.
    try:
        from ._gc_load_scope import gc_thawed
    except ImportError:  # loaded by file path
        gc_thawed = _gc_thawed_standalone
    with gc_thawed():
        return _route_fla_callers(gc)


@contextlib.contextmanager
def _gc_thawed_standalone():
    import gc

    frozen = gc.get_freeze_count() > 2048  # Python 3.12 alone reaches ~375
    if frozen:
        gc.unfreeze()
    try:
        yield
    finally:
        if frozen:
            gc.freeze()


def _route_fla_callers(gc):
    kernels = []
    for name, module in list(sys.modules.items()):
        if module is not None and name.endswith("fla.ops.gated_delta_rule.chunk"):
            fn = getattr(module, "chunk_gated_delta_rule", None)
            if callable(fn) and fn not in kernels:
                kernels.append(fn)
    if not kernels:
        return 0
    # One heap walk for all closures: a get_referrers call per cell walked the heap 110 times.
    closers = {}
    for fn in gc.get_objects():
        if type(fn) is not types.FunctionType or not fn.__closure__:
            continue
        for cell in fn.__closure__:
            try:
                closers.setdefault(id(cell.cell_contents), []).append((fn, cell))
            except ValueError:
                pass
    callers, frontier = list(kernels), list(kernels)
    for _ in range(4):
        found = []
        for inner in frontier:
            for fn, _cell in closers.get(id(inner), ()):
                if fn not in callers and not getattr(fn, "_unsloth_block_adapter", False):
                    callers.append(fn)
                    found.append(fn)
        frontier = found
        if not frontier:
            break
    routed = 0
    adapters = {}
    for caller in callers:
        if getattr(caller, "_unsloth_block_adapter", False) or _hub_func_cell(caller) is not None:
            continue
        adapter = _gdn_chunk_adapter(caller)
        adapters[id(caller)] = (caller, adapter)
        # transformers 5.25 + kernels: the hub wrapper lives only in a closure cell.
        for fn, cell in closers.get(id(caller), ()):
            if _hub_func_cell(fn) is cell and cell.cell_contents is caller:
                cell.cell_contents = adapter
                routed += 1
    for space in gc.get_referrers(*(caller for caller, _ in adapters.values())):
        if not isinstance(space, dict):
            continue
        for key, value in list(space.items()):
            caller, adapter = adapters.get(id(value), (None, None))
            if caller is None or not isinstance(key, str):
                continue
            # A packing varlen probe keeps the kernel as its `_fn` keyword default.
            if key.endswith("chunk_gated_delta_rule") or (
                key == "_fn" and str(space.get("_name", "")).endswith("chunk_gated_delta_rule")
            ):
                space[key] = adapter
                routed += 1
    return routed


def _causal_conv1d_adapter(original, depthwise_conv):
    # Inductor conv backward recompiles per length; transformers < 5.15 x= kwargs pass through.
    try:
        from ._gdn_op import conv_op_ready
    except ImportError:
        conv_op_ready = lambda *args: False
    try:
        from ._gdn_op import valid_seq_idx
    except ImportError:
        valid_seq_idx = lambda *args: False
    # SiLU runs on the fp32 accumulator: rounding to fp16 first overflows past 65504.

    @functools.wraps(original, updated = ())
    def causal_conv1d_fn(*args, **kwargs):
        named = dict(zip(("hidden_states", "weight", "bias", "activation"), args))
        x_key = "x" if "x" in kwargs else "hidden_states"
        hidden_states = named.get("hidden_states", kwargs.get(x_key))
        weight = named.get("weight", kwargs.get("weight"))
        bias = named.get("bias", kwargs.get("bias"))
        activation = named.get("activation", kwargs.get("activation"))
        # Qwen4's PLE short conv passes dilation = ngram_size; the fused op supports dilation 1 only.
        dilation = kwargs.get("dilation")
        dilation = 1 if dilation is None else dilation
        seq_idx = kwargs.get("seq_idx")
        if (
            _IN_BLOCK[0]
            and torch.compiler.is_compiling()
            and len(args) <= 4
            and hidden_states is not None
            and weight is not None
            and weight.dim() == 2
            and activation in (None, "silu", "swish")
            and type(dilation) is int
            and dilation >= 1
            and (seq_idx is None or valid_seq_idx(hidden_states, seq_idx))
            and all(kwargs.get(key) is None for key in ("cu_seqlens", "initial_states"))
            and "tree_segment_parents" not in kwargs
            and not kwargs.get("return_final_states")
        ):
            if seq_idx is None:
                if dilation == 1 and conv_op_ready(hidden_states, weight, bias, activation):
                    _count_at_trace(_count_conv_op)
                    return torch.ops.unsloth.gdn_causal_conv1d(
                        hidden_states.transpose(1, 2), weight, activation is not None
                    ).transpose(1, 2)
                _count_at_trace(_count_conv_torch)
                if dilation == 1:
                    out = depthwise_conv(hidden_states, weight)
                else:
                    out = depthwise_conv(hidden_states, weight, dilation)
            else:
                if seq_idx.device != hidden_states.device:
                    seq_idx = seq_idx.to(
                        device = hidden_states.device,
                        non_blocking = hidden_states.device.type != "cpu",
                    )
                if seq_idx.dtype not in (torch.int32, torch.int64):
                    seq_idx = seq_idx.to(torch.int64)
                if not seq_idx.is_contiguous():
                    seq_idx = seq_idx.contiguous()
                if dilation == 1 and conv_op_ready(
                    hidden_states, weight, bias, activation, seq_idx
                ):
                    _count_at_trace(_count_conv_op)
                    return torch.ops.unsloth.gdn_causal_conv1d_seq_idx(
                        hidden_states.transpose(1, 2),
                        weight,
                        seq_idx,
                        activation is not None,
                    ).transpose(1, 2)
                _count_at_trace(_count_conv_torch)
                out = depthwise_conv(hidden_states, weight, dilation, seq_idx)
            if bias is not None:
                out = out + bias[:, None]
            if activation is not None:
                out = torch.nn.functional.silu(out)
            return out.to(hidden_states.dtype)
        return original(*args, **kwargs)

    causal_conv1d_fn._unsloth_block_adapter = True
    return causal_conv1d_fn


def _namespaces(fn, depth = 3):
    seen, out, todo = set(), [], [(fn, 0)]
    while todo:
        f, d = todo.pop()
        if not isinstance(f, types.FunctionType) or id(f) in seen:
            continue
        seen.add(id(f))
        if all(f.__globals__ is not g for g in out):
            out.append(f.__globals__)
        if d >= depth:
            continue
        for cell in f.__closure__ or ():
            try:
                todo.append((cell.cell_contents, d + 1))
            except ValueError:
                pass
        for name in f.__code__.co_names:
            todo.append((f.__globals__.get(name), d + 1))
    return out


def _alias_namespace(space):
    """Dynamo reads inlined globals via sys.modules[__name__] (transformers' module here)."""
    module = (
        sys.modules.get(space.get("__name__")) if isinstance(space.get("__name__"), str) else None
    )
    alias = getattr(module, "__dict__", None)
    return alias if isinstance(alias, dict) and alias is not space else None


def _route_causal_conv(gdn):
    from ._gdn_op import _causal_depthwise_conv

    spaces = _namespaces(type(gdn).forward)
    # kernels' function module reads causal_conv1d_fn from modeling globals the compiled copy lacks.
    for space in list(spaces):
        cell = _hub_func_cell(getattr(type(space.get("causal_conv1d_forward")), "forward", None))
        try:
            home = getattr(cell.cell_contents, "__globals__", None) if cell is not None else None
        except ValueError:
            home = None
        if isinstance(home, dict) and all(home is not other for other in spaces):
            spaces.append(home)
    for space in spaces:
        fn = space.get("causal_conv1d_fn")
        if not callable(fn) or getattr(fn, "_unsloth_block_adapter", False):
            continue
        probe_defaults = (
            getattr(fn, "__kwdefaults__", None)
            if getattr(fn, "_unsloth_varlen_probe_of", None) is not None
            else None
        )
        if probe_defaults is not None:
            # Packing's varlen probe stays outermost so its boundary handshake still sees the call.
            inner = probe_defaults.get("_fn")
            if callable(inner) and not getattr(inner, "_unsloth_block_adapter", False):
                probe_defaults["_fn"] = _causal_conv1d_adapter(inner, _causal_depthwise_conv)
        else:
            space["causal_conv1d_fn"] = _causal_conv1d_adapter(fn, _causal_depthwise_conv)
        alias = _alias_namespace(space)
        if alias is not None and callable(alias.get("causal_conv1d_fn")):
            # Dynamo guards the alias binding: it must be the object the forward actually calls.
            alias["causal_conv1d_fn"] = space["causal_conv1d_fn"]


def _route_sm_count(modules = None):
    # On ROCm, Triton's hip_utils.get_device_properties is untraceable.
    for name, module in list((sys.modules if modules is None else modules).items()):
        if module is None or "fla." not in name:
            continue
        fn = getattr(module, "get_multiprocessor_count", None)
        if not callable(fn) or getattr(fn, "_unsloth_block_adapter", False):
            continue
        try:
            counts = {i: int(fn(i)) for i in range(torch.cuda.device_count())}
        except Exception:
            continue

        @functools.wraps(fn, updated = ())
        def get_multiprocessor_count(
            tensor_idx = 0,
            _original = fn,
            _counts = counts,
        ):
            count = _counts.get(tensor_idx)
            return _original(tensor_idx) if count is None else count

        get_multiprocessor_count._unsloth_block_adapter = True
        module.get_multiprocessor_count = get_multiprocessor_count


def _gdn_setup_pending(layer):
    gdn = getattr(layer, "linear_attn", None)
    if gdn is None:
        return False
    return _GDN_OP[0] is None or (
        bool(_GDN_OP[0]) and not gdn.__dict__.get("_unsloth_gdn_routed", False)
    )


def _route_gdn_instance(gdn):
    """Routes one GatedDeltaNet: transformers < 5.23 copies the chunk and conv kernels into it at __init__."""
    from ._gdn_op import _causal_depthwise_conv

    def _raw_fla(fn):
        return (
            callable(fn)
            and not getattr(fn, "_unsloth_block_adapter", False)
            and str(getattr(fn, "__module__", "")).endswith("fla.ops.gated_delta_rule.chunk")
        )

    scan = gdn.__dict__.get("chunk_gated_delta_rule")
    if callable(scan) and not getattr(scan, "_unsloth_block_adapter", False):
        _route_fla_kernel()
        scan = gdn.__dict__.get("chunk_gated_delta_rule")
        # Packing's scan wrapper injects cu_seqlens, so it stays outermost: route its `_orig` kernel instead.
        packed = (
            gdn.__dict__.get("_unsloth_varlen_wrapped", False)
            and "_unsloth_varlen_orig_scan" in gdn.__dict__
            and scan is not gdn.__dict__["_unsloth_varlen_orig_scan"]
        )
        if packed:
            defaults = getattr(scan, "__kwdefaults__", None)
            if isinstance(defaults, dict) and _raw_fla(defaults.get("_orig")):
                defaults["_orig"] = _gdn_chunk_adapter(defaults["_orig"])
        # The walk misses this kernel when an earlier walk already replaced it in fla's module.
        elif _raw_fla(scan):
            gdn.__dict__["chunk_gated_delta_rule"] = _gdn_chunk_adapter(scan)
    _route_causal_conv(gdn)
    conv = gdn.__dict__.get("causal_conv1d_fn")
    # Packing's per-instance varlen wrapper must stay outermost: it injects seq_idx the adapter reads.
    if callable(conv) and not getattr(conv, "_unsloth_block_adapter", False):
        if (
            gdn.__dict__.get("_unsloth_varlen_wrapped", False)
            and "_unsloth_varlen_orig_conv" in gdn.__dict__
            and conv is not gdn.__dict__["_unsloth_varlen_orig_conv"]
        ):
            defaults = getattr(conv, "__kwdefaults__", None)
            inner = defaults.get("_orig") if isinstance(defaults, dict) else None
            if callable(inner) and not getattr(inner, "_unsloth_block_adapter", False):
                defaults["_orig"] = _causal_conv1d_adapter(inner, _causal_depthwise_conv)
        elif not gdn.__dict__.get("_unsloth_varlen_wrapped", False):
            gdn.__dict__["causal_conv1d_fn"] = _causal_conv1d_adapter(conv, _causal_depthwise_conv)
    gdn.__dict__["_unsloth_gdn_routed"] = True


def _conv_self_check_for(hidden_states):
    try:
        from ._gdn_op import conv_self_check
        conv_self_check(hidden_states.device, hidden_states.dtype)
    except out_of_memory_errors():
        raise
    except Exception:
        pass


def _gdn_check_inputs(
    gdn,
    hidden_states,
    shape = None,
):
    heads, dk, dv = gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim
    # transformers >= 5.23 passes q / k unrepeated.
    qk_heads = getattr(gdn, "num_k_heads", heads)
    if not qk_heads or heads % qk_heads:
        qk_heads = heads
    B, T = shape if shape is not None else (hidden_states.shape[0], hidden_states.shape[1])
    dev, dt = hidden_states.device, hidden_states.dtype
    # fla's float32 kernels fault on gfx11, where a float32 check would leave the op off.
    if dt == torch.float32 and dev.type == "cuda" and dev.index in _GDN_FP32_FAULTS[0]:
        dt = torch.bfloat16
    # unsloth_zoo runs fla's own kernel in bf16 here too, so check bf16: float32 would not compare equal.
    elif _gdn_autocast_bf16(dt, dev):
        dt = torch.bfloat16

    def make_inputs():
        gen = torch.Generator(device = dev).manual_seed(0)
        r = lambda *s, dtype = dt: torch.randn(*s, device = dev, dtype = dtype, generator = gen)
        g = -torch.rand(B, T, heads, device = dev, generator = gen) * 0.1
        return (
            r(B, T, qk_heads, dk),
            r(B, T, qk_heads, dk),
            r(B, T, heads, dv),
            g,
            r(B, T, heads).sigmoid(),
        )

    return make_inputs


def _gdn_dense_pending(layer, hidden_states, kwargs):
    if not _GDN_OP[0] or _GDN_DENSE[0] or getattr(layer, "linear_attn", None) is None:
        return False
    if _packed_kwargs(kwargs) and hidden_states.shape[0] == 1:
        return False
    from ._gdn_op import dense_pending

    return dense_pending()


def _dense_check_inputs(gdn, hidden_states):
    # Bounded: the deferred check must not add a full-batch peak on top of training's.
    max_b, max_t = _GDN_DENSE_CHECK_SHAPE
    shape = (max_b, max(1, min(int(hidden_states.shape[1]), max_t)))
    return _gdn_check_inputs(gdn, hidden_states, shape)


def _check_gdn_dense(layer, hidden_states):
    try:
        from ._gdn_op import dense_ok
        make_inputs = _GDN_DENSE_INPUTS[0] or _dense_check_inputs(layer.linear_attn, hidden_states)
        _GDN_DENSE[0] = dense_ok(make_inputs)
    except out_of_memory_errors():
        raise
    except Exception:
        _GDN_DENSE[0] = False


def _check_gdn_dense_now(ctx = None):
    make_inputs = _GDN_DENSE_INPUTS[0]
    if make_inputs is None or not _GDN_OP[0] or _GDN_DENSE[0]:
        return
    try:
        from ._gdn_op import dense_ok, dense_pending
        if dense_pending():
            _GDN_DENSE[0] = dense_ok(make_inputs)
    except out_of_memory_errors():
        pass  # still pending: the next eager dense call or trace checks again
    except Exception:
        _GDN_DENSE[0] = False


_check_gdn_dense_eager = torch.compiler.disable(_check_gdn_dense_now)


def _check_gdn_dense_at_trace(layer, hidden_states, kwargs):
    # Read nothing the check changes before it runs: a stale read would guard on the old value.
    if getattr(layer, "linear_attn", None) is None or (
        _packed_kwargs(kwargs) and hidden_states.shape[0] == 1
    ):
        return
    if _comptime is not None:
        _comptime(_check_gdn_dense_now, _check_gdn_dense_now)
    else:
        _check_gdn_dense_eager()


def _prepare_gdn(
    layer,
    hidden_states,
    packed = False,
):
    """Runs eagerly, before the first trace."""
    gdn = getattr(layer, "linear_attn", None)
    if gdn is None:
        return
    if _GDN_OP[0] is not None:
        if _GDN_OP[0] and not gdn.__dict__.get("_unsloth_gdn_routed", False):
            _conv_self_check_for(hidden_states)
            _route_gdn_instance(gdn)
            if not _gdn_routed(gdn):
                _GDN_STATS["unrouted"] += 1
                _rank0_note("gdn_unrouted", _GDN_UNROUTED_NOTE.format(type(gdn).__name__))
        return
    _GDN_OP[0] = False
    _GDN_FP32_FAULTS[0] = _rocm_fp32_fault_devices()
    _GDN_NO_BF16[0] = _rocm_cards_without_bf16()
    try:
        _route_sm_count()
    except Exception:
        pass
    try:
        from ._gdn_op import _fla_ops, dense_ok, varlen_ok

        _conv_self_check_for(hidden_states)
        make_inputs = _gdn_check_inputs(gdn, hidden_states)
        if not (_fla_ops(make_inputs, packed = True) if packed else _fla_ops(make_inputs)):
            _GDN_STATS["self_check"] = False
            return
        _GDN_STATS["self_check"] = True
        _GDN_VARLEN[0] = varlen_ok()
        _GDN_DENSE[0] = dense_ok()
        if not _GDN_DENSE[0]:
            _GDN_DENSE_INPUTS[0] = _dense_check_inputs(gdn, hidden_states)
        routed = _route_fla_kernel()
        _GDN_STATS["routed"] += routed
        _GDN_OP[0] = routed > 0
        if _GDN_OP[0]:
            _route_gdn_instance(gdn)
            if not _gdn_routed(gdn):
                _GDN_STATS["unrouted"] += 1
                _rank0_note("gdn_unrouted", _GDN_UNROUTED_NOTE.format(type(gdn).__name__))
    except out_of_memory_errors():
        _GDN_OP[0] = None
        raise
    except Exception:
        _GDN_OP[0] = False


# A fresh class per PEFT forward would change the type id Dynamo guards, so each module keeps one.
_PARAMETRIZED_CLASSES = weakref.WeakKeyDictionary()


def _stable_parametrized_classes():
    try:
        from torch.nn.utils import parametrize
    except Exception:
        return
    original = getattr(parametrize, "_inject_new_class", None)
    if original is None or getattr(original, "_unsloth_stable", False):
        return

    # Eager: the swap is the graph break PEFT already takes; Dynamo must not fold the lookup.
    @torch.compiler.disable
    @functools.wraps(original)
    def _inject_new_class(module):
        cls = module.__class__
        try:
            cached = _PARAMETRIZED_CLASSES.get(module)
        except TypeError:  # not weak-referenceable / hashable
            return original(module)
        if cached is not None and cached.__bases__ == (cls,):
            module.__class__ = cached
            return
        original(module)
        try:
            _PARAMETRIZED_CLASSES[module] = module.__class__
        except TypeError:
            pass

    _inject_new_class._unsloth_stable = True
    parametrize._inject_new_class = _inject_new_class


# zoo's Gemma-4 / Muse sliding routers decline while compiling, so the block scans the mask eagerly.
_BAND_MODULE = "unsloth_zoo.temporary_patches.gemma4_banded_attention"
_FLASH_MODULE = "unsloth_zoo.temporary_patches.gemma4_flash_sliding"
_MUSE_BAND_MODULE = "unsloth_zoo.temporary_patches.muse_glimmer_banded_attention"
_MUSE_SLIDING_PREFIXES = ("MuseGlimmerText", "MuseSparkText")
_MUSE_BLOCK_SLIDING = os.environ.get("UNSLOTH_BLOCK_MUSE_SLIDING", "1").strip() != "0"
_BLOCK_SLIDING = os.environ.get("UNSLOTH_BLOCK_SLIDING", "1").strip() != "0"
_NON_DECODER_SLIDING_TAGS = ("Vision", "Audio", "Encoder", "Cross", "Merged", "NeoMME")
_NOT_PLAIN_LOGITS = (
    "attn_logit_softcapping",
    "softcap",
    "sinks",
    "s_aux",
    "rel_extent",
    "relative_attention_bias",
)
# Read by unsloth/kernels/large_head_attention.py (PLAIN_CAUSAL_ATTR): keep the name in sync.
_PLAIN_CAUSAL_ATTR = "_unsloth_plain_causal"
_BAND_CHECK = [None]


def _config_get(config, name):
    try:
        return getattr(config, name, None)
    except Exception:  # a config with per-layer values refuses the global one
        return None


def _module_sliding_window(module):
    """The window if this is a causal text attention that slides on its layer, else None."""
    name = type(module).__name__
    muse = name.startswith(_MUSE_SLIDING_PREFIXES)
    if not (_MUSE_BLOCK_SLIDING if muse else _BLOCK_SLIDING or name.startswith("Gemma4")):
        return None
    if not (name.endswith("Attention") or name.startswith("Gemma4")) or any(
        tag in name for tag in _NON_DECODER_SLIDING_TAGS
    ):
        return None
    config = getattr(module, "config", None)
    if (
        getattr(module, "is_causal", True) is not True
        or any(getattr(module, n, None) is not None for n in _NOT_PLAIN_LOGITS)
        or _config_get(config, "attn_logit_softcapping") is not None
    ):
        return None
    slides = getattr(module, "is_sliding", None)
    if slides is None:
        slides = getattr(module, "is_local_attention", None)
    kind = getattr(module, "layer_type", None) or getattr(module, "attention_type", None)
    if slides is None and kind is not None and "sliding" not in str(kind):
        return None
    if slides is not None and not slides:
        return None
    window = getattr(module, "sliding_window", None)
    # Cohere 2 sets None on its full layers; Mistral and Phi-3 keep the window on the config only.
    if window is None and (slides or not hasattr(module, "sliding_window")):
        types = _config_get(config, "layer_types")
        # Keep before the layer_idx read: it guards per layer, so no two layers would share a graph.
        if isinstance(types, (list, tuple)) and not any("sliding" in str(t) for t in types):
            return None
        index = getattr(module, "layer_idx", None)
        if _config_get(config, "use_sliding_window") is False or (
            isinstance(types, (list, tuple))
            and isinstance(index, int)
            and 0 <= index < len(types)
            and "sliding" not in str(types[index])
        ):
            return None
        window = _config_get(config, "sliding_window")
    return window if type(window) is int and window > 0 else None


def _is_block_sliding_router_module(module):
    return _module_sliding_window(module) is not None


def _gemma4_router_hook():
    """The router stays untraced: dynamo guards on its counters, and traced banded kernels break checkpoints."""
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception:
        return
    router = ALL_ATTENTION_FUNCTIONS.get("sdpa")
    if not (
        getattr(router, "_unsloth_gemma4_flash", False)
        or (_MUSE_BLOCK_SLIDING and getattr(router, "_unsloth_muse_glimmer_banded", False))
    ) or getattr(router, "_unsloth_block_band", False):
        return
    # head_dim 512 kernel lacks _ORIG_SDPA: fall back to the other zoo modules; unwrap stacked zoo sliding routers.
    plain = None
    for name in (router.__module__, _FLASH_MODULE, _MUSE_BAND_MODULE):
        plain = getattr(sys.modules.get(name), "_ORIG_SDPA", [None])[0]
        if plain is not None:
            break
    seen_plain = set()
    while (
        plain is not None
        and id(plain) not in seen_plain
        and (
            getattr(plain, "_unsloth_gemma4_flash", False)
            or getattr(plain, "_unsloth_muse_glimmer_banded", False)
        )
    ):
        seen_plain.add(id(plain))
        nxt = getattr(sys.modules.get(getattr(plain, "__module__", "")), "_ORIG_SDPA", [None])[0]
        if nxt is None or nxt is plain:
            break
        plain = nxt
    check = getattr(sys.modules.get(_BAND_MODULE), "_mask_is_plain_band", None)
    if plain is None or not callable(check):
        return
    _BAND_CHECK[0] = check

    # wraps() keeps zoo's marker, else a later load wraps this as its own fallback (endless loop).
    @functools.wraps(router)
    def sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout = 0.0,
        scaling = None,
        is_causal = None,
        **kwargs,
    ):
        if (
            _IN_BLOCK[0]
            and torch.compiler.is_compiling()
            and _is_block_sliding_router_module(module)
            and query.dim() == 4
            and query.shape[-1] <= 256
        ):
            kw_window = kwargs.get("sliding_window", None)
            window = (
                kw_window
                if (type(kw_window) is int and kw_window > 0)
                else _module_sliding_window(module)
            )
            causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
            plain_logits = (
                kwargs.get("softcap", None) is None
                and kwargs.get("s_aux", None) is None
                and kwargs.get("position_bias", None) is None
            )
            # Flags first: an `S <= window` guard on a declined flag splits the length (recompile).
            if (
                window
                and plain_logits
                and (
                    causal
                    if attention_mask is None
                    else getattr(attention_mask, "_unsloth_block_band", False) is True
                )
                and query.shape[2] == key.shape[2]
                and query.shape[2] <= window
            ):
                out = torch.nn.functional.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    dropout_p = dropout if module.training else 0.0,
                    is_causal = True,
                    scale = scaling,
                    enable_gqa = True,
                )
                return out.transpose(1, 2).contiguous(), None
            segments = getattr(attention_mask, _SEGMENTS_ATTR, None)
            if (
                segments is not None
                and not (dropout and module.training)
                and plain_logits
                and query.dtype == key.dtype == value.dtype
                and query.dtype in (torch.float16, torch.bfloat16)
                and query.shape[2] == key.shape[2]
            ):
                return _segment_attention(query, key, value, segments, window, scaling), None
            if (
                window
                and attention_mask is not None
                and getattr(attention_mask, _LONG_BAND_ATTR, False) is True
                and query.shape[2] == key.shape[2]
                and query.shape[2] > window
                and not (dropout and module.training)
                and plain_logits
                and query.dtype == key.dtype == value.dtype
                and query.dtype in (torch.float16, torch.bfloat16)
                and query.shape[-1] == key.shape[-1] == value.shape[-1]
                and query.shape[1] % key.shape[1] == 0
                and _band_kernel_checked(query)
                and _band_offsets_fit(query, key, value)
            ):
                # Masked SDPA computes all S x S scores; the interval kernel reads only each row's window.
                return _band_kernel_attention(query, key, value, window, scaling), None
            return plain(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout = dropout,
                scaling = scaling,
                is_causal = is_causal,
                **kwargs,
            )
        return router(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout = dropout,
            scaling = scaling,
            is_causal = is_causal,
            **kwargs,
        )

    sdpa_attention_forward._unsloth_block_band = True
    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa_attention_forward


# Set when the mask is the plain band, longer than the window, and the interval kernel is ready.
_LONG_BAND_ATTR = "_unsloth_block_long_band"
_BAND_KERNEL_ENV = "UNSLOTH_BLOCK_SLIDING_KERNEL"
_LH_MODULE = "unsloth.kernels.large_head_attention"


def _band_offsets_fit(query, key, value):
    lh = sys.modules.get(_LH_MODULE)
    if lh is None:  # loaded by _band_kernel_checked whenever the kernel can run
        return True
    limit = lh._INT32_MAX
    if max(query.numel(), key.numel(), value.numel()) > limit:
        return False
    return max(lh._row_span(query), lh._row_span(key), lh._row_span(value)) <= limit


def _band_kernel_attention(query, key, value, window, scaling):
    lh = sys.modules[_LH_MODULE]
    B, S = query.shape[0], query.shape[2]
    rows = torch.arange(S, device = query.device, dtype = torch.int32)
    lo = (rows - (window - 1)).clamp_min(0).expand(B, S).contiguous()
    hi = rows.expand(B, S).contiguous()
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    return lh.large_head_attention(query, key, value, lo, hi, scale).contiguous()


def _band_kernel_ready(layer, hidden_states):
    if os.environ.get(_BAND_KERNEL_ENV, "1") == "0" or hidden_states is None:
        return False
    if not hidden_states.is_cuda or is_rocm_torch(torch):
        return False
    key = str(hidden_states.device)
    cached = layer.__dict__.get("_unsloth_band_kernel_ready")
    if cached is not None and cached[0] == key:
        return cached[1]
    ready = _band_kernel_check(layer, hidden_states.device)
    if ready is None:
        return False  # transient (an OOM): not served this call, checked again on the next one
    layer.__dict__["_unsloth_band_kernel_ready"] = (key, ready)
    return ready


def _band_kernel_check(layer, device):
    head_dim = None
    for module in layer.modules():
        if _module_sliding_window(module) is not None:
            head_dim = getattr(module, "head_dim", None)
            break
    if head_dim not in (64, 128, 256):
        return False
    try:
        from unsloth.kernels import large_head_attention as lh

        if not lh._enabled() or not lh._measured_faster_on(device):
            return False
        dtypes = [torch.float16] + ([torch.bfloat16] if torch.cuda.is_bf16_supported() else [])
        verdicts = [bool(lh._self_check(device, dtype, head_dim)) for dtype in dtypes]
        # The self check returns False without caching a verdict after an OOM: no verdict for the layer either.
        if not any(verdicts) and any(
            (str(device), dtype, head_dim) not in lh._SELF_CHECK for dtype in dtypes
        ):
            return None
        return any(verdicts)
    except out_of_memory_errors():
        return None
    except Exception:
        return False


def _band_kernel_checked(query):
    lh = sys.modules.get(_LH_MODULE)
    if lh is None:
        return False
    return lh._SELF_CHECK.get((str(query.device), query.dtype, query.shape[-1]), False) is True


def _sliding_window(layer):
    window = layer.__dict__.get("_unsloth_block_window", 0)
    if window == 0:
        window = None
        for module in layer.modules():
            window = _module_sliding_window(module)
            if window is not None:
                break
        layer.__dict__["_unsloth_block_window"] = window
    return window


_INTERVALS_ATTR = "_unsloth_block_intervals"
# Whether the layer's last real mask got intervals: a rebuilt mask must keep the same graph.
_INTERVALS_SEEN = "_unsloth_block_intervals_seen"


def _block_intervals(kwargs):
    return getattr(kwargs.get(_MASK_KWARG), _INTERVALS_ATTR, None)


def _global_interval_mask(layer, hidden_states, kwargs):
    """Tags a per-call view with the key intervals of a padded Gemma-4 global mask, never the caller's mask."""
    mask = kwargs.get(_MASK_KWARG)
    attn = getattr(layer, "self_attn", None)
    if (
        mask is None
        or getattr(mask, _PLAIN_CAUSAL_ATTR, None) is not False
        or not type(attn).__name__.startswith("Gemma4")
        or getattr(attn, "head_dim", None) != 512
        or getattr(attn, "is_sliding", True)
        or mask.requires_grad
        or mask.is_inference()
        # Packed rows reach the kernel through cu_seqlens; a view would also miss its per-step cache.
        or _packed_kwargs(kwargs)
    ):
        return kwargs
    materialised = getattr(mask, _MATERIALISED_ATTR, False)
    if materialised and not (
        _seen_by_forward(layer, hidden_states, _INTERVALS_SEEN) and _layer_is_causal(layer) is True
    ):
        return kwargs
    lh = sys.modules.get(_LH_MODULE)
    # The scan costs a host sync per forward: skip it when the head_dim 512 router cannot read the bounds.
    impl = getattr(getattr(attn, "config", None), "_attn_implementation", None)
    if (
        lh is None
        or not getattr(lh, "_PATCHED", [False])[0]
        or impl not in (None, "sdpa")
        or not lh._enabled()
        or not lh._SELF_CHECK.get((str(hidden_states.device), hidden_states.dtype), False)
        or lh._is_capturing(hidden_states.device)
    ):
        return kwargs
    batch, length = hidden_states.shape[:2]
    if materialised:
        intervals = lh._dense_intervals(batch, length, True, hidden_states.device)
    else:
        rows = max(1, min(1024, (1 << 24) // max(1, mask.shape[0] * length)))
        try:
            intervals = lh.intervals_from_mask(mask, batch, length, _rows = rows)
        except out_of_memory_errors():
            return kwargs
        layer.__dict__[_INTERVALS_SEEN] = intervals is not None
    if intervals is None:
        return kwargs
    prepared = mask.view_as(mask)
    setattr(prepared, _INTERVALS_ATTR, intervals)
    return {**kwargs, _MASK_KWARG: prepared}


_SEGMENTS_ATTR = "_unsloth_block_segments"
_SEGMENTS_SEEN = "_unsloth_block_segments_seen"
_SEGMENTS_CACHE = "_unsloth_block_segments_cache"


def _segment_attention(query, key, value, segments, window, scaling):
    batch, _, length, head_dim = query.shape
    query, key, value = (
        x.transpose(1, 2).flatten(0, 1).transpose(0, 1).unsqueeze(0) for x in (query, key, value)
    )
    scale = scaling if scaling is not None else head_dim**-0.5
    out = sys.modules[_PACKED_MODULE]._flash_varlen(
        query, key, value, segments, length, scale, window
    )
    return out[0].unflatten(0, (batch, length)).contiguous()


def _padded_segments(
    mask,
    window,
    _rows = 1024,
):
    batch, heads, length, width = mask.shape
    if mask.dtype != torch.bool or heads != 1 or length != width or length < 2 or window < 2:
        return None
    # A real token is read by the next token; the last token has none, so its own key decides.
    before = mask.diagonal(offset = -1, dim1 = -2, dim2 = -1)[:, 0]
    own = mask[:, 0, -1, -1]
    real = torch.cat([before, (own & (before[:, -1] | ~before.any(-1)))[:, None]], dim = -1)
    index = torch.arange(length, device = mask.device)
    wrong = (real[:, 1:] & ~real[:, :-1]).sum(-1).add(real[:, 0]).gt(1).any()
    for start in range(0, length, _rows):
        rows = index[start : start + _rows, None]
        band = (index <= rows) & (index > rows - window)
        seen = band & real[:, None]
        other = mask[:, 0, start : start + _rows] != seen
        # A padding token keeps its own key only where it would see nothing else.
        wrong = wrong | (other & ((index != rows) | real[:, None] | seen.any(-1, True))).any()
    first = real.to(torch.uint8).argmax(-1)
    wrong, *first = torch.cat([wrong[None].to(first.dtype), first]).tolist()
    if wrong:
        return None
    cuts = {row * length + offset for row, start in enumerate(first) for offset in (0, start)}
    with torch.inference_mode(False):
        return torch.tensor(sorted(cuts | {batch * length}), dtype = torch.int32, device = mask.device)


def _sdpa_state():
    # What a caller can switch between two calls: read in every layer, so only cheap reads.
    cuda = torch.backends.cuda
    return (
        os.environ.get(_BAND_KERNEL_ENV, ""),
        torch.are_deterministic_algorithms_enabled(),
        cuda.flash_sdp_enabled(),
        cuda.cudnn_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(),
        cuda.math_sdp_enabled(),
        tuple(getattr(torch._C, "_get_sdp_priority_order", tuple)()),
    )


def _segments_supported(attn, mask, window, dtype):
    forced = os.environ.get(_BAND_KERNEL_ENV, "")
    device = mask.device
    if forced == "0" or not mask.is_cuda or is_rocm_torch(torch):
        return False
    # On sm8x / sm12x masked head_dim 256 runs the slow memory-efficient kernel; sm90 / sm100 are untimed.
    if forced != "1" and torch.cuda.get_device_capability(device)[0] not in (8, 12):
        return False
    try:
        from unsloth.utils import hf_packed_attention as packed
        from unsloth.utils.attention_dispatch import _varlen_backward_overflows_int32

        heads = packed._head_counts(attn, attn.config)
        shape = (dtype, attn.head_dim, *heads)
        batch, length = mask.shape[0], mask.shape[-1]
        return bool(
            not packed._eager_varlen_rejects(attn, {}, attn.head_dim)
            and not packed._sdpa_policy_requested(device, *shape)
            and not _varlen_backward_overflows_int32(
                2 * batch, batch * length, heads[0], attn.head_dim
            )
            and packed._varlen_in_graph(device.index, *shape, window, packed.active_flash_impl())
        )
    except out_of_memory_errors():
        return False
    except Exception:
        return False


def _segment_mask(layer, hidden_states, kwargs):
    mask = kwargs.get(_MASK_KWARG)
    attn = getattr(layer, "self_attn", None)
    if (
        mask is None
        or not _is_block_sliding_router_module(attn)
        or getattr(mask, "_unsloth_block_band", None) is not False
        or getattr(mask, _LONG_BAND_ATTR, None) is not False
        or getattr(getattr(attn, "config", None), "_attn_implementation", None)
        not in (None, "sdpa")
        or hidden_states.dtype not in (torch.float16, torch.bfloat16)
        or mask.shape[0] != hidden_states.shape[0]
        or mask.requires_grad
        or mask.is_inference()
        or _packed_kwargs(kwargs)
    ):
        return kwargs
    window = _sliding_window(layer)
    if not window:
        return kwargs
    materialised = getattr(mask, _MATERIALISED_ATTR, False)
    if materialised and not (
        _seen_by_forward(layer, hidden_states, _SEGMENTS_SEEN)
        and _layer_is_causal(layer) is True
        # Transformers drops the window only when the sequence fits in it, so a rebuilt mask is causal only then.
        and mask.shape[-1] <= window
    ):
        return kwargs
    # The layers of a step share the mask, so they share its scan until the SDPA policy changes.
    head_dim = getattr(attn, "head_dim", None)  # Dots3 Note has none
    key = (mask._version, window, hidden_states.dtype, head_dim, _sdpa_state())
    cached = getattr(mask, _SEGMENTS_CACHE, None)
    if cached is None or cached[0] != key:
        segments = None
        if _segments_supported(attn, mask, window, hidden_states.dtype):
            try:
                segments = _padded_segments(mask, window)
            except out_of_memory_errors():
                return kwargs
        if segments is not None:
            torch._dynamo.maybe_mark_dynamic(segments, 0)
        cached = (key, segments)
        setattr(mask, _SEGMENTS_CACHE, cached)
    segments = cached[1]
    if not materialised:
        layer.__dict__[_SEGMENTS_SEEN] = segments is not None
    if segments is None:
        return kwargs
    prepared = mask.view_as(mask)
    setattr(prepared, _SEGMENTS_ATTR, segments)
    return {**kwargs, _MASK_KWARG: prepared}


def _precheck_band(
    layer,
    seq_len,
    args,
    kwargs,
    hidden_states = None,
):
    # Every 4D mask gets a verdict: a missing attribute would recompile.
    check = _BAND_CHECK[0]
    if check is None:
        return
    window = _sliding_window(layer)
    for obj in (*args, *kwargs.values()):
        if isinstance(obj, torch.Tensor) and obj.dim() == 4 and not obj.requires_grad:
            if window is not None and seq_len <= window:
                try:
                    obj._unsloth_block_band = bool(check(obj, seq_len, window))
                except Exception:
                    obj._unsloth_block_band = False
            elif not hasattr(obj, "_unsloth_block_band"):
                obj._unsloth_block_band = False
            # A full-width band is plain causal.
            if window is None:
                try:
                    causal = bool(check(obj, seq_len, seq_len))
                except Exception:
                    causal = False
                setattr(obj, _PLAIN_CAUSAL_ATTR, causal)
            elif not hasattr(obj, _PLAIN_CAUSAL_ATTR):
                setattr(obj, _PLAIN_CAUSAL_ATTR, False)
            if window is not None:
                long_band = False
                if seq_len > window and _band_kernel_ready(layer, hidden_states):
                    try:
                        long_band = bool(check(obj, seq_len, window))
                    except Exception:
                        long_band = False
                setattr(obj, _LONG_BAND_ATTR, long_band)
            elif not hasattr(obj, _LONG_BAND_ATTR):
                setattr(obj, _LONG_BAND_ATTR, False)


# transformers passes None for unpadded batches; each flip between mask and None would recompile.
_MASK_KWARG = "attention_mask"
_MASK_SPEC = "_unsloth_block_mask_spec"
# Qwen4: the 2D padding mask of linear attention and n-gram layers has its own name.
_PADDING_KWARG = "conv_mask"
_PADDING_SPEC = "_unsloth_block_padding_spec"
_PADDING_REPLAY = "_unsloth_block_padding_replay"
# Layout from transformers' create_recurrent_attention_mask: a view of the batch's int64 mask.
_PADDING_DEFAULT = (2, torch.int64, None, (), True)
# unsloth_zoo sets it on Qwen4 batches without padding; only the indexed attention reads it.
_DENSE_CAUSAL_KWARG = "unsloth_qsa_dense_causal"
# Qwen4's n-gram token ids: the batch's own tensor without padding, a new one with it.
_NGRAM_IDS_KWARG = "ple_input_ids"
_MASK_FLAGS = "_unsloth_block_mask_flags"
_MASK_FLAGS_SEEN = "_unsloth_block_mask_flags_seen"
_MATERIALISED_ATTR = "_unsloth_block_materialised"
_MASK_FLAG_ATTRS = ("_unsloth_block_band", _PLAIN_CAUSAL_ATTR, _LONG_BAND_ATTR)
# Shared rebuilt masks (4D, 2D: one layer may take both); held strongly only up to this size.
_MATERIALISED = [None, None]
_MATERIALISED_KEEP_BYTES = 1 << 28


def _mask_layout(mask, seq_len):
    if not isinstance(mask, torch.Tensor) or mask.requires_grad or mask.is_floating_point():
        return None
    if mask.is_inference() or getattr(mask, "is_nested", False) or mask.shape[-1] != seq_len:
        return None
    if mask.dim() == 2:
        heads = None
    elif mask.dim() == 4 and mask.dtype == torch.bool and mask.shape[-2] == seq_len:
        heads = mask.shape[1]
    else:
        return None
    shape, stride = mask.shape, mask.stride()
    broadcast = tuple(i for i in range(mask.dim()) if stride[i] == 0 and shape[i] > 1)
    expected, step = [0] * mask.dim(), 1
    for i in reversed(range(mask.dim())):
        if i in broadcast:
            continue
        expected[i] = step
        step *= shape[i]
    if any(shape[i] > 1 and stride[i] != expected[i] for i in range(mask.dim())):
        return None
    # Dynamo also guards a view's base (transformers expands/slices its masks).
    view = mask._base is not None
    if view:
        base = mask._base
        stored = [1 if i in broadcast else shape[i] for i in range(mask.dim())]
        if list(base.shape) != stored or not base.is_contiguous():
            return None
    elif broadcast:
        return None
    return (mask.dim(), mask.dtype, heads, broadcast, view)


def _layer_is_causal(layer):
    attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
    causal = getattr(attn, "is_causal", None)
    return causal if isinstance(causal, bool) else None


def _materialise_mask(layout, causal, batch, seq_len, device):
    dim, dtype, heads, broadcast, view = layout
    key = (layout, causal, batch, seq_len, device)
    slot = 1 if dim == 2 else 0
    cached = _MATERIALISED[slot]
    if cached is not None and cached[0] == key:
        mask = cached[1] if cached[2] else cached[1]()
        if mask is not None:
            return mask
    full = (batch, seq_len) if dim == 2 else (batch, heads, seq_len, seq_len)
    stored = tuple(1 if i in broadcast else size for i, size in enumerate(full))
    if dim == 4 and causal and (2 in broadcast or 3 in broadcast):
        # A causal mask needs both token dims stored; a broadcast one (padding-only layout) keeps None.
        return None
    # Not an inference tensor: training reuses the cache and autograd may save it.
    with torch.inference_mode(False), torch.no_grad():
        if dim == 4 and causal:
            # contiguous() would keep a (1, 1, L, L) expand as a view of the 2D base, so copy into a fresh tensor.
            mask = torch.empty(stored, dtype = torch.bool, device = device)
            mask.copy_(torch.ones((seq_len, seq_len), dtype = torch.bool, device = device).tril_())
        else:
            mask = torch.ones(stored, dtype = dtype if dim == 2 else torch.bool, device = device)
        if view:
            mask = mask.expand(full)
    setattr(mask, _MATERIALISED_ATTR, True)
    keep = mask.untyped_storage().nbytes() <= _MATERIALISED_KEEP_BYTES
    _MATERIALISED[slot] = (key, mask if keep else weakref.ref(mask), keep)
    return mask


# What a block's forward decided, for its recompute: the layer may since have seen a later batch.
_MASK_REPLAY = "_unsloth_block_mask_replay"
_SEEN_RECORDS = (_INTERVALS_SEEN, _SEGMENTS_SEEN)


def _checkpoint_frame():
    """torch's record of the current non-reentrant checkpoint, the same object in forward and recompute, or None."""
    try:
        pack = _top_saved_tensor_hooks(False)[0]
        pack = getattr(pack, "__wrapped__", pack)
        if pack.__module__ != "torch.utils.checkpoint":
            return None
        held = dict(zip(pack.__code__.co_freevars, pack.__closure__))
        if "frame" in held:
            return held["frame"].cell_contents
        return held["target_frame_ref"].cell_contents()
    except Exception:
        return None


def _forward_record(layer, hidden_states):
    """Holds a forward's decisions for its recompute, which gets new input tensor objects under offload hooks."""
    frame = _checkpoint_frame()
    if frame is None:
        return hidden_states.__dict__
    return frame.__dict__.setdefault(_MASK_REPLAY, {}).setdefault(id(layer), {})


def _mask_replay(layer, hidden_states):
    if torch._C._current_graph_task_id() == -1:
        return None
    return _forward_record(layer, hidden_states).get(_MASK_REPLAY)


def _seen_by_forward(layer, hidden_states, name):
    replay = _mask_replay(layer, hidden_states)
    if replay is not None:
        return replay[2 + _SEEN_RECORDS.index(name)]
    return layer.__dict__.get(name, False)


def _same_keywords(layer, kwargs):
    """Dynamo guards on the keywords and on whether the ids are a view: make both alike with and without padding."""
    if (
        _DENSE_CAUSAL_KWARG in kwargs
        and getattr(getattr(layer, "self_attn", None), "indexer", None) is None
    ):
        kwargs = {k: v for k, v in kwargs.items() if k != _DENSE_CAUSAL_KWARG}
    ids = kwargs.get(_NGRAM_IDS_KWARG)
    if (
        isinstance(ids, torch.Tensor)
        and ids._base is None
        and getattr(layer, "ple", None) is not None
    ):
        kwargs = {**kwargs, _NGRAM_IDS_KWARG: ids.view(ids.shape)}
    return kwargs


def _normalise_padding(layer, hidden_states, kwargs):
    """All ones replace a None 2D padding mask if the batch has 2+ rows or the layer has seen a mask: shares graphs"""
    if _PADDING_KWARG not in kwargs or hidden_states.dim() != 3:
        return kwargs
    mask = kwargs[_PADDING_KWARG]
    if mask is not None:
        if not getattr(mask, _MATERIALISED_ATTR, False):
            layer.__dict__[_PADDING_SPEC] = _mask_layout(mask, hidden_states.shape[1])
        return kwargs
    default = _PADDING_DEFAULT if hidden_states.shape[0] > 1 else None
    layout = layer.__dict__.get(_PADDING_SPEC, default)
    # A recompute follows its forward, whatever batch came in between.
    if torch._C._current_graph_task_id() != -1:
        layout = _forward_record(layer, hidden_states).get(_PADDING_REPLAY, (layout,))[0]
    elif torch.is_grad_enabled() and not _IN_TRIAL[0] and _in_nonreentrant_checkpoint():
        _forward_record(layer, hidden_states)[_PADDING_REPLAY] = (layout,)
    # Packed rows never have a padding mask: their kernels read the document lengths.
    if layout is None or layout[0] != 2 or _packed_kwargs(kwargs):
        return kwargs
    mask = _materialise_mask(
        layout, None, hidden_states.shape[0], hidden_states.shape[1], hidden_states.device
    )
    return {**kwargs, _PADDING_KWARG: mask}


def _normalise_mask(layer, hidden_states, kwargs):
    if _MASK_KWARG not in kwargs or hidden_states.dim() != 3:
        return kwargs
    mask = kwargs[_MASK_KWARG]
    if mask is not None:
        if not getattr(mask, _MATERIALISED_ATTR, False):
            layout = _mask_layout(mask, hidden_states.shape[1])
            if layout is not None:
                layer.__dict__[_MASK_SPEC] = layout
            else:
                layer.__dict__.pop(_MASK_SPEC, None)
        return kwargs
    layout = layer.__dict__.get(_MASK_SPEC)
    replay = _mask_replay(layer, hidden_states)
    if replay is not None:
        layout = replay[0]
    elif torch.is_grad_enabled() and not _IN_TRIAL[0] and _in_nonreentrant_checkpoint():
        seen = (layer.__dict__.get(name, False) for name in _SEEN_RECORDS)
        _forward_record(layer, hidden_states)[_MASK_REPLAY] = (layout, None, *seen)
    if layout is None or kwargs.get("is_causal") is not None:
        return kwargs
    causal = _layer_is_causal(layer) if layout[0] == 4 else None
    if layout[0] == 4 and causal is None:
        return kwargs
    mask = _materialise_mask(
        layout, causal, hidden_states.shape[0], hidden_states.shape[1], hidden_states.device
    )
    return kwargs if mask is None else {**kwargs, _MASK_KWARG: mask}


def _settle_mask_flags(layer, kwargs, hidden_states):
    # Dynamo guards on fast-path flags: keep one only where the last real mask had it.
    mask = kwargs.get(_MASK_KWARG)
    if not isinstance(mask, torch.Tensor):
        return
    if not getattr(mask, _MATERIALISED_ATTR, False):
        flags = tuple(getattr(mask, name, None) for name in _MASK_FLAG_ATTRS)
        # A recompute decides as its forward did: nothing is added once the plain set is there.
        seen = layer.__dict__.setdefault(_MASK_FLAGS_SEEN, set())
        plain = tuple(None if flag is None else False for flag in flags)
        if flags not in seen and plain in seen:
            for name, flag in zip(_MASK_FLAG_ATTRS, flags):
                if flag:
                    setattr(mask, name, False)
            flags = plain
        seen.add(flags)
        layer.__dict__[_MASK_FLAGS] = flags
        return
    replay = _mask_replay(layer, hidden_states)
    if replay is not None and replay[1] is not None:
        for name, value in zip(_MASK_FLAG_ATTRS, replay[1]):
            if value is not None:
                setattr(mask, name, value)
        return
    flags = layer.__dict__.get(_MASK_FLAGS)
    for i, name in enumerate(_MASK_FLAG_ATTRS):
        if hasattr(mask, name):
            prior = flags[i] if flags is not None else None
            setattr(mask, name, bool(getattr(mask, name)) and prior is True)
    record = _forward_record(layer, hidden_states)
    noted = record.get(_MASK_REPLAY)
    if noted is not None and replay is None and not _IN_TRIAL[0]:
        settled = tuple(getattr(mask, name, None) for name in _MASK_FLAG_ATTRS)
        record[_MASK_REPLAY] = (noted[0], settled, *noted[2:])


# Mode of the block being traced (_SPLIT: flex_attention outside); dynamo guards on it.
_IN_BLOCK = [0]
# True only in Unsloth's own block (fullgraph=False), not in a user's fullgraph=True compile.
_IN_COMPILED_REGION = [False]
_PACKED_MODULE = "unsloth.utils.hf_packed_attention"
_DISPATCH_MODULE = "unsloth.utils.attention_dispatch"
_PACKED_BLOCK_KWARG = "_unsloth_packed_varlen"
# Must match hf_packed_attention.BLOCK_VARLEN_KWARG.
_HF_VARLEN_KWARG = "_unsloth_block_varlen"
_NO_PACKED = [False]
_OFF, _FULL, _SPLIT = 0, 1, 2
_DEMOTION = (_FULL, _SPLIT, _OFF)
_FIRST_MODE = _SPLIT if os.environ.get("UNSLOTH_BLOCK_FLEX", "inside") == "outside" else _FULL


def _training_flex_options(options):
    """Inductor's flex decoding kernel for queries < 128 fails to lower (GQA, head_dim 256): force the main one."""
    if options is None:
        return {"FORCE_USE_FLEX_ATTENTION": True}
    # torch 2.10+ rejects BACKEND together with the legacy FORCE_USE_FLEX_ATTENTION.
    if isinstance(options, dict) and not ({"FORCE_USE_FLEX_ATTENTION", "BACKEND"} & options.keys()):
        return {**options, "FORCE_USE_FLEX_ATTENTION": True}
    return options


_EFFICIENT_SDPA_BACKWARD = (
    "_scaled_dot_product_efficient_attention_backward",
    "_efficient_attention_backward",
)


def _efficient_backward_keeps_guard():
    """On CUDA torch < 2.14 the unguarded efficient backward faults on padded lengths not a multiple of 8."""
    from packaging.version import Version
    return not is_rocm_torch(torch) and Version(torch.__version__.split("+")[0]) < Version("2.14")


# Cache keys do not see the lowering, so graphs cached without the guard must be invalidated.
_EFFICIENT_BACKWARD_CACHE_TAG = "unsloth/efficient-backward-guard"


def _tag_efficient_backward_cache():
    config = getattr(torch.compiler, "config", None)
    if config is None or not isinstance(getattr(config, "cache_key_tag", None), str):
        return False
    tags = [t for t in config.cache_key_tag.split(",") if t]
    if _EFFICIENT_BACKWARD_CACHE_TAG in tags:
        return True
    value = ",".join(tags + [_EFFICIENT_BACKWARD_CACHE_TAG])
    try:
        from ..kernels.triton_launch import set_torch_config, sync_compile_cache_tag_to_workers
    except Exception:
        setattr(config, "cache_key_tag", value)
        return True
    # Every thread: a reentrant checkpoint recompiles its grad graph on autograd's device thread.
    set_torch_config(config, "cache_key_tag", value)
    sync_compile_cache_tag_to_workers()
    return True


def _attention_switches():
    """Graph guards and torch's stored-graph key ignore attention switches: math runs were served flash graphs."""
    return _sdpa_state()[2:]


_ATTENTION_CACHE_TAG = "unsloth/attention-"
_TAGGED_SWITCHES = [None]


def _tag_attention_switches(switches):
    _TAGGED_SWITCHES[0] = switches
    config = getattr(torch.compiler, "config", None)
    if config is None or not isinstance(getattr(config, "cache_key_tag", None), str):
        return
    old = [t for t in config.cache_key_tag.split(",") if t]
    tags = [t for t in old if not t.startswith(_ATTENTION_CACHE_TAG)]
    *enabled, order = switches
    default = getattr(sys.modules.get(_DISPATCH_MODULE), "_DEFAULT_SDP_ORDER", None)
    if not all(enabled) or (default is not None and order != tuple(default)):
        text = "".join(str(int(on)) for on in enabled) + "-" + "".join(str(int(b)) for b in order)
        tags.append(_ATTENTION_CACHE_TAG + text)
    if tags == old:
        return
    value = ",".join(tags)
    # The compile workers read it from there.
    os.environ["TORCH_COMPILE_CACHE_KEY_TAG"] = value
    try:
        from ..kernels.triton_launch import set_torch_config
    except Exception:
        config.cache_key_tag = value
        return
    # Every thread: a reentrant checkpoint compiles on autograd's device thread.
    set_torch_config(config, "cache_key_tag", value)


@contextlib.contextmanager
def _attention_switched_to(switches):
    """A checkpoint recompute runs after the caller's sdpa_kernel scope: it gets the switches of its forward."""
    before = _attention_switches()
    _set_attention_switches(switches)
    try:
        yield
    finally:
        _set_attention_switches(before)


def _set_attention_switches(switches):
    cuda = torch.backends.cuda
    flash, cudnn, efficient, math_, order = switches
    cuda.enable_flash_sdp(flash)
    cuda.enable_cudnn_sdp(cudnn)
    cuda.enable_mem_efficient_sdp(efficient)
    cuda.enable_math_sdp(math_)
    if order and hasattr(torch._C, "_set_sdp_priority_order"):
        torch._C._set_sdp_priority_order(list(order))


def _sdpa_alignment_without_guard():
    """In torch 2.14's SDPA lowering only, dynamic lengths take the unaligned path: no recompile per `seq_len % 8`."""
    if os.environ.get("UNSLOTH_BLOCK_SDPA_ALIGN_GUARD", "0") == "1":
        if _efficient_backward_keeps_guard():
            # Same cache key as unguarded runs: tag it or the faulting backward is served.
            _tag_efficient_backward_cache()
        return False
    try:
        import torch._inductor.lowering as lowering
        from torch._inductor.sizevars import SizeVarAllocator
        from torch._inductor.virtualized import V
    except Exception:
        return False
    original = getattr(lowering, "sdpa_constraint", None)
    table = getattr(lowering, "_maybe_layout_constraints", None)
    if original is None or not isinstance(table, dict):
        return False
    if getattr(original, "_unsloth_no_align_guard", False):
        return True
    if not hasattr(SizeVarAllocator, "statically_known_true") or not hasattr(
        SizeVarAllocator, "guard_or_false"
    ):
        return False
    guarded = set()
    if _efficient_backward_keeps_guard():
        for name in _EFFICIENT_SDPA_BACKWARD:
            packet = getattr(torch.ops.aten, name, None)
            if packet is not None and hasattr(packet, "default"):
                guarded.add(packet.default)
        _tag_efficient_backward_cache()

    @functools.wraps(original)
    def sdpa_constraint(*args, **kwargs):
        if args and getattr(args[0], "target", None) in guarded:
            return original(*args, **kwargs)
        sizevars = V.graph.sizevars
        shadowed = "guard_or_false" in sizevars.__dict__
        previous = sizevars.__dict__.get("guard_or_false")
        sizevars.guard_or_false = sizevars.statically_known_true
        try:
            return original(*args, **kwargs)
        finally:
            if shadowed:
                sizevars.guard_or_false = previous
            else:
                del sizevars.guard_or_false

    sdpa_constraint._unsloth_no_align_guard = True
    replaced = [op for op, fn in table.items() if fn is original]
    for op in replaced:
        table[op] = sdpa_constraint
    lowering.sdpa_constraint = sdpa_constraint
    return bool(replaced)


def _norm_sums_in_fixed_blocks():
    """Inductor picks the block size from loads + sums; our kernels always report 9 (one sum) or 10."""
    if _COMPILE_OPTIONS.get("dynamic_scale_rblock", True):
        return False
    try:
        import torch._inductor.config as inductor_config
        from torch._inductor.codegen.triton import TritonKernel
    except Exception:
        return False
    original = getattr(TritonKernel, "codegen_kernel", None)
    if original is None:
        return False
    if getattr(original, "_unsloth_fixed_sum_blocks", False):
        return True

    @functools.wraps(original)
    def codegen_kernel(self, *args, **kwargs):
        loads, sums = getattr(self, "num_load", 0), getattr(self, "num_reduction", 0)
        if not loads or not sums or inductor_config.dynamic_scale_rblock:
            return original(self, *args, **kwargs)
        self.num_load = max((10 if sums > 1 else 9) - sums, 0)
        try:
            return original(self, *args, **kwargs)
        finally:
            self.num_load = loads

    codegen_kernel._unsloth_fixed_sum_blocks = True
    TritonKernel.codegen_kernel = codegen_kernel
    return True


def norm_sums_in_fixed_blocks():
    if (
        os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") != "1"
        and torch.cuda.is_available()
        and _torch_supported()
    ):
        _norm_sums_in_fixed_blocks()


def _flex_split_hook():
    """Some masks do not lower inside a larger graph (torch 2.13, Gemma-4 12B): flex then compiles on its own."""
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception:
        return
    flex = ALL_ATTENTION_FUNCTIONS.get("flex_attention")
    if flex is None or getattr(flex, "_unsloth_block_split", False):
        return
    outside = torch.compiler.disable(flex)

    @functools.wraps(flex)
    def flex_attention_forward(*args, **kwargs):
        if _IN_BLOCK[0] != _OFF:
            kwargs["kernel_options"] = _training_flex_options(kwargs.get("kernel_options"))
        if _IN_BLOCK[0] == _SPLIT and torch.compiler.is_compiling():
            return outside(*args, **kwargs)
        return flex(*args, **kwargs)

    flex_attention_forward._unsloth_block_split = True
    ALL_ATTENTION_FUNCTIONS["flex_attention"] = flex_attention_forward


def _close_abandoned_contexts():
    try:
        from ._dynamo_abandoned_contexts import close_abandoned_contexts
    except ImportError:  # this file loaded on its own
        return
    close_abandoned_contexts()


def _nf4_in_blocks():
    """Blocks use Unsloth's NF4 dequantize on every GPU; outside them the bnb override keeps its per-GPU default."""
    try:
        import bitsandbytes as bnb

        from ..kernels import bnb_override as O
    except Exception:
        return
    if not O._TRACE or O._LINEAR == "0":
        return  # torch < 2.11 miscompiles the traced backward; "0" = the user's opt-out
    Linear4bit = bnb.nn.Linear4bit
    current = Linear4bit.forward
    if getattr(current, "_unsloth_block_nf4", False):
        return

    @functools.wraps(current)
    def forward(self, x, *args, **kwargs):
        # Both checkpoint halves must take one kernel, and O._linear's choice can depend on grad mode.
        bias = self.bias
        rows = x.numel() // max(x.shape[-1], 1)
        if (
            _IN_BLOCK[0]
            and torch.compiler.is_compiling()
            and not args
            and not kwargs
            and (bias is None or not bias.requires_grad)
            and rows > 1
        ):
            weight = self.weight
            quant_state = getattr(weight, "quant_state", None)
            if weight.dtype is not torch.uint8:
                # FSDP2 QLoRA packs the NF4 bytes as floats; the kernels read the uint8 view.
                weight = O._float_packed_as_uint8(weight)
            if (
                O._eligible(self, x, weight, quant_state)
                and (quant_state.dtype is not torch.bfloat16 or O._TRACE_BF16)
                # bitsandbytes' fp32 small-row kernel is more accurate.
                and not (quant_state.dtype is torch.float32 and rows < 8)
            ):
                dtype = quant_state.dtype
                bias = None if self.bias is None else self.bias.to(dtype)
                return O._linear(x.to(dtype), weight, quant_state, bias).to(x.dtype)
        return current(self, x, *args, **kwargs)

    forward._unsloth_block_nf4 = True
    Linear4bit.forward = forward


# transformers >= 5.24 layers take `cache` (it was `past_key_values`).
_CACHE_KWARGS = ("past_key_values", "past_key_value", "cache_params", "layer_past", "cache")


def _has_cache(args, kwargs):
    # transformers 4.x layers take the singular `past_key_value`, sometimes positionally.
    if any(kwargs.get(key) is not None for key in _CACHE_KWARGS):
        return True
    try:
        from transformers.cache_utils import Cache
    except Exception:
        return False
    return any(isinstance(arg, Cache) for arg in args)


def _shared_kv_scratch(layer, kwargs):
    """Dynamo guards on `shared_kv_states` being empty, but a recompute sees it filled: writers get a scratch."""
    shared = kwargs.get("shared_kv_states")
    if shared is None or not hasattr(shared, "update"):
        return kwargs, None
    attn = getattr(layer, "self_attn", None)
    if "Gemma3n" in type(attn).__name__:
        _create_gemma3n_kv_leaves(shared)
    # Readers keep the real dict.
    if attn is None or getattr(attn, "is_kv_shared_layer", False):
        return kwargs, None
    try:
        scratch = type(shared)()
    except Exception:
        return kwargs, None
    if "MistralLarge4" in type(attn).__name__:
        _create_mistral_large4_kv_state(shared)
    _carry_shared_kv_side_state(shared, scratch)
    return {**kwargs, "shared_kv_states": scratch}, (shared, scratch)


def _kv_flag_of_one_graph(layer, shared, kwargs):
    """The K/V storing flag alone splits the graphs: returns (attention, flag to run this call with) or None."""
    attn = layer.self_attn if shared is not None else None
    if _kv_role(attn) != "own":
        return None
    readers = getattr(getattr(attn, "config", None), "num_kv_shared_layers", None) != 0
    if not readers and kwargs.get("return_shared_kv_states"):
        return None
    return (attn, readers) if attn.store_full_length_kv is not readers else None


def _kv_role(attn):
    """Gemma 4 layers that own their K/V run one graph, whatever their store flag."""
    if (
        type(attn).__name__ in ("Gemma4TextAttention", "Gemma4UnifiedTextAttention")
        and getattr(attn, "is_kv_shared_layer", None) is False
    ):
        return "own"
    return getattr(attn, "is_kv_shared_layer", None), getattr(attn, "store_full_length_kv", None)


def _create_mistral_large4_kv_state(shared):
    """Create the K/V state on the real dict: on the scratch, reentrant checkpointing loses writers' K/V gradients."""
    zoo = sys.modules.get("unsloth_zoo.temporary_patches.mistral_large4")
    create = getattr(zoo, "_mistral_large4_kv_state", None)
    if create is not None and hasattr(shared, "__dict__"):
        create(shared)


# unsloth_zoo's Gemma 3n gradient leaves: a UserDict attribute (transformers 5.23+), else a dict item.
_SHARED_KV_LEAVES_KEY = "_unsloth_kv_leaves"


def _create_gemma3n_kv_leaves(shared):
    """Dynamo does not guard on an absent attribute: without this empty dict, recomputes get wrong K/V gradients."""
    state = getattr(shared, "__dict__", None)
    if state is not None:
        state.setdefault(_SHARED_KV_LEAVES_KEY, {})


def _carry_shared_kv_side_state(shared, scratch):
    """By reference: the writer's recompute must pop the shared dict's leaves, else its K/V miss readers' gradients."""
    state = getattr(shared, "__dict__", None)
    if state:
        for name, value in state.items():
            if name != "data":  # UserDict's own storage: the scratch keeps its empty one
                try:
                    setattr(scratch, name, value)
                except Exception:
                    pass
    try:
        leaves = shared.get(_SHARED_KV_LEAVES_KEY)
    except Exception:
        leaves = None
    if leaves is not None:
        scratch[_SHARED_KV_LEAVES_KEY] = leaves


def _layer_kind(layer):
    attn = (
        getattr(layer, "self_attn", None)
        or getattr(layer, "linear_attn", None)
        or getattr(layer, "cross_attn", None)
        or getattr(layer, "attention", None)
        or getattr(layer, "mixer", None)
    )
    # MLP type too: a dense layer's failure must not demote MoE layers of the same decoder class.
    mlp = None
    for name in ("mlp", "block_sparse_moe", "feed_forward", "moe", "ffn"):
        mlp = getattr(layer, name, None)
        if mlp is not None:
            break
    return (
        type(attn).__name__,
        type(mlp).__name__,
        getattr(layer, "attention_type", None),
        (
            getattr(attn, "is_sliding", None)
            if hasattr(attn, "is_sliding")
            else getattr(attn, "is_local_attention", None)
        ),
        getattr(attn, "sliding_window", None) or _module_sliding_window(attn),
        getattr(attn, "head_dim", None),
        # A layer with an extra part (Qwen4's n-gram layer) compiles another graph, which may fail alone.
        tuple(
            name
            for name, module in layer.__dict__.get("_modules", {}).items()
            if module is not None
        ),
    )


def _flex_can_leave(layer):
    return getattr(layer, "linear_attn", None) is None or any(
        getattr(layer, name, None) is not None for name in ("self_attn", "cross_attn", "attention")
    )


# Small layer groups running fewer micro-batches than this in the whole run stay eager; 0 compiles every group.
try:
    _RARE_KIND_MIN_CALLS = max(
        0, int(os.environ.get("UNSLOTH_BLOCK_COMPILE_RARE_KIND_CALLS", "2000"))
    )
except ValueError:
    _RARE_KIND_MIN_CALLS = 2000
# Larger groups are not rare: Gemma 2 alternates two attention types, so half its layers would stay eager.
_RARE_KIND_MAX_SHARE = 0.25
_RARE_KIND_CAUSE = "few layers of this kind: too short a run to win their compile back"
# layer -> (weakref to TrainerState, stays eager). Not in layer.__dict__: a weakref cannot be pickled.
_RARE_KINDS = weakref.WeakKeyDictionary()


def _guard_signature(layer):
    return (
        _layer_kind(layer),
        _kv_role(getattr(layer, "self_attn", None)),
        tuple((name, type(module)) for name, module in layer.named_modules()),
    )


def _rare_kind_stays_eager(layer):
    """True if this train() is too short to repay a small layer group's compile; an unknown run length compiles."""
    if not _RARE_KIND_MIN_CALLS:
        return False
    try:
        from ._gc_train_scope import active_trainer
        trainer = active_trainer()
    except Exception:
        return False
    state = getattr(trainer, "state", None)
    if state is None:
        return False
    known = _RARE_KINDS.get(layer)
    if known is not None and known[0]() is state:
        return known[1]
    steps = _cpp_wrapper_steps_left()
    micro = getattr(getattr(trainer, "args", None), "gradient_accumulation_steps", 1) or 1
    groups = {}
    for peer in _block_peers(layer):
        groups.setdefault(_guard_signature(peer), []).append(peer)
    largest = max(len(group) for group in groups.values())
    ref = weakref.ref(state)
    for group in groups.values():
        eager = (
            steps is not None
            and len(group) <= _RARE_KIND_MAX_SHARE * largest
            and len(group) * steps * micro < _RARE_KIND_MIN_CALLS
            # An earlier, longer train() already paid for these graphs.
            and not any(peer.__dict__.get("_unsloth_block_checked", 0) for peer in group)
        )
        for peer in group:
            _RARE_KINDS[peer] = (ref, eager)
    known = _RARE_KINDS.get(layer)
    return known is not None and known[1]


def _is_hf_checkpoint_wrapper(fn):
    """transformers >= 5.23 wraps forward not __call__; checkpoints only if type(self).forward."""
    code = getattr(fn, "__code__", None)
    return (
        code is not None
        and code.co_name == "forward_with_checkpointing"
        and callable(getattr(fn, "__wrapped__", None))
    )


# Cache arguments transformers' wrapper clears before it checkpoints, unless _can_checkpoint_with_cache.
_CHECKPOINT_CACHE_KWARGS = ("past_key_values", "cache", "layer_past")


def _checkpoint_contract(wrapper):
    """Returns (checkpoints only under grad, cache keywords it clears); transformers 5.23 also does so under no_grad."""
    code = getattr(wrapper, "__code__", None)
    if code is None:
        return True, _CHECKPOINT_CACHE_KWARGS
    names = tuple(n for n in _CHECKPOINT_CACHE_KWARGS if n in code.co_consts)
    return "is_grad_enabled" in code.co_names, names or _CHECKPOINT_CACHE_KWARGS


def _checkpointing(forward, contract = None):
    """The block's forward hides transformers' checkpoint wrapper, so checkpointing is redone here."""
    needs_grad, cache_kwargs = contract or (True, _CHECKPOINT_CACHE_KWARGS)

    @functools.wraps(forward)
    def forward_with_checkpointing(self, *args, **kwargs):
        outermost = type(self).forward is forward_with_checkpointing or (
            getattr(self.__dict__.get("forward"), "__func__", None) is forward_with_checkpointing
        )
        if (
            self.gradient_checkpointing
            and self.training
            and (not needs_grad or torch.is_grad_enabled())
            and outermost
        ):
            if kwargs.get("use_cache"):
                kwargs["use_cache"] = False
            if not getattr(self, "_can_checkpoint_with_cache", False):
                for name in cache_kwargs:
                    if kwargs.get(name) is not None:
                        kwargs[name] = None
            fn = functools.partial(forward, self, **kwargs)
            if "_unsloth_accelerate_onload" in self.__dict__:
                # The replay calls forward, not the module, so the accelerate onload hooks would not run for it.
                from ._accelerate_onload import onloaded_call
                fn = onloaded_call(self, fn)
            return self._gradient_checkpointing_func(fn, *args)
        return forward(self, *args, **kwargs)

    return forward_with_checkpointing


def _fast_lora():
    from ..kernels import fast_lora
    return fast_lora


def _skip_down_eligible(layer, original):
    try:
        return _fast_lora().block_skip_down_eligible(layer, original)
    except Exception:
        return False


# Compiling a graph without the down projection next to that of the whole layer takes 2 to 6 s. Multiply-adds left out in
# the rest of a run that repay it: 200 micro-batches of 1448 tokens with 35 recomputed layers of Qwen3-4B (RTX 3090).
_SKIP_DOWN_PAYS = 2.5e14


def _skip_down_wanted(layer, hidden_states, state):
    """The verdict of the first layer of a pass holds for the pass: a layer that comes again starts the next one."""
    own = layer.__dict__
    if own.get("_unsloth_block_checked", 0) & 4:
        return True
    turn, verdict = state["skip_down"]
    if turn == own.get("_unsloth_skip_down_turn", 0):
        verdict = _skip_down_pays(layer, hidden_states)
        turn += 1
        state["skip_down"] = turn, verdict
    own["_unsloth_skip_down_turn"] = turn
    return verdict


def _skip_down_pays(layer, hidden_states):
    down = getattr(getattr(layer, "mlp", None), "down_proj", None)
    if down is None:
        return False
    checked = layer.__dict__.get("_unsloth_block_checked", 0)
    if _keep_plan_unsettled():
        return False  # the plan may keep every layer from the next micro-batch on
    peers = _gc_peers(layer)
    again = sum(_gc_kind(peer) != "kept" for peer in peers)
    if not checked & 2 and again == len(peers):
        return True  # every layer is recomputed: the only graph a backward needs
    left = _forwards_left()
    dropout = any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in layer.mlp.modules())
    if left is None:
        return not dropout
    down = getattr(down, "base_layer", down)
    size = getattr(down, "in_features", 0) * getattr(down, "out_features", 0)
    work = left * again * hidden_states.shape[:-1].numel() * size
    # Dropout never had this graph: twice the work, so that it is a gain on faster cards too.
    return work >= _SKIP_DOWN_PAYS * (2 if dropout else 1)


_FORWARD_THREADS = [0]


def _keep_forward_thread_count():
    """Dynamo guards on the thread count, which autograd's thread may see changed: recomputes would recompile."""
    threads = torch.get_num_threads()
    if torch._C._current_graph_task_id() == -1:
        _FORWARD_THREADS[0] = threads
    elif _FORWARD_THREADS[0] not in (0, threads):
        torch.set_num_threads(_FORWARD_THREADS[0])


def _replays(layer):
    try:
        return _fast_lora()._replay_module() is layer
    except Exception:
        return False


_ROCM_MATH_CAUSE = "row too long for one math attention call on this Radeon card"


def _rocm_math_stays_eager(layer, hidden_states):
    """Radeon cards whose fused attention is refused stay eager; by shape, so a checkpoint recompute agrees."""
    if not hidden_states.is_cuda or hidden_states.dim() != 3:
        return False
    refused = getattr(sys.modules.get(_DISPATCH_MODULE), "rocm_math_needs_chunks", None)
    if refused is None:
        return False
    attention = getattr(layer, "self_attn", None)
    config = getattr(attention, "config", None)
    if getattr(config, "_attn_implementation", None) == "flex_attention":
        return False
    heads = getattr(config, "num_attention_heads", None) or getattr(attention, "num_heads", None)
    if not isinstance(heads, int):
        return False
    batch, length = hidden_states.shape[:2]
    return refused(hidden_states.device.index, batch * heads * length * length)


_SOFTCAP_DROPOUT_CAUSE = "Gemma 2 attention dropout runs uncompiled"


def _softcap_dropout_stays_eager(layer):
    return bool(getattr(getattr(layer, "self_attn", None), "attention_dropout", None))


def _without_deprecated_names(fn):
    """transformers' deprecate_kwarg decorators share one code object: one layer's graph break makes Dynamo skip all"""
    renamed = {}
    while True:
        code = getattr(fn, "__code__", None)
        inner = getattr(fn, "__wrapped__", None)
        if (
            code is None
            or code.co_name != "wrapped_func"
            or not {"old_name", "new_name"} <= set(code.co_freevars)
            or not callable(inner)
        ):
            return fn, renamed
        cells = dict(zip(code.co_freevars, fn.__closure__ or ()))
        try:
            renamed.setdefault(cells["old_name"].cell_contents, cells["new_name"].cell_contents)
        except (KeyError, ValueError):
            return fn, renamed
        fn = inner


def _with_new_names(
    kwargs,
    renamed,
    name = "forward",
):
    """What deprecate_kwarg does to a call that uses an old keyword: warn, and pass the value on under the new one."""
    kwargs = dict(kwargs)
    for old, new in renamed.items():
        if old not in kwargs:
            continue
        if not torch.compiler.is_compiling():
            hint = "" if new is None else f" Use `{new}` instead."
            warnings.warn(f"`{old}` is deprecated for `{name}`.{hint}", FutureWarning, stacklevel = 3)
        if new is not None:
            value = kwargs.pop(old)
            kwargs.setdefault(new, value)
    return kwargs


def _wrap(
    cls,
    compile_options,
    kinds = 1,
    *,
    install = True,
    may_split = False,
):
    original = getattr(cls.forward, "_unsloth_block_original", cls.forward)
    checkpoint_outside = getattr(cls.forward, "_unsloth_block_checkpoint_outside", False)
    contract = getattr(cls.forward, "_unsloth_block_checkpoint_contract", None)
    if _is_hf_checkpoint_wrapper(original):
        contract = _checkpoint_contract(original)
        original, checkpoint_outside = original.__wrapped__, True
    decorated = original
    original, renamed = _without_deprecated_names(original)
    # Host-read packed lengths / PrefixGrouper segments stay stock.
    unsloth_forward = getattr(original, "__module__", "").startswith("unsloth.models.")
    softcaps = unsloth_forward and cls.__name__ == "Gemma2DecoderLayer"
    try:
        takes_kwargs = any(
            p.kind is inspect.Parameter.VAR_KEYWORD
            for p in inspect.signature(original).parameters.values()
        )
    except (TypeError, ValueError):
        takes_kwargs = False
    isolate = {}
    if _ISOLATE_RECOMPILES:
        isolate = dict(isolate_recompiles = True, recompile_limit = _region_recompile_limit(kinds))
    conv_pass = compile_options.get("pre_grad_custom_pass")
    if not getattr(conv_pass, "waits", False):
        conv_pass = None
    graphs = bool(compile_options.get("triton.cudagraphs"))
    try:
        _WRAPPED_CLASSES.add(cls)
    except TypeError:
        pass
    backend = _block_backend(compile_options) if graphs else None
    owned = {} if backend is None else {"backend": backend}
    compiled = torch.compile(
        original, fullgraph = False, dynamic = None, options = compile_options, **owned, **isolate
    )
    _FULL_BLOCKS.pop(cls.__name__, None)
    _watch_recompile_limit(cls, original)
    try:
        from unsloth_zoo.temporary_patches.utils import UNSLOTH_DECODE_COMPILE as inline_flag
    except Exception:
        inline_flag = [False]
    try:
        from unsloth_zoo.temporary_patches.misc import output_capture_scratch as capture_scratch
    except Exception:
        capture_scratch = contextlib.nullcontext
    try:
        scratch_takes_owner = "owner" in inspect.signature(capture_scratch).parameters
    except (TypeError, ValueError):
        scratch_takes_owner = False
    # Failures are kept per layer: a recompute must not switch graph.
    state = {"reported": set(), "start": {}, "cause": {}, "skip_down": (0, False)}
    ran_stock = [False]  # a call ran the stock forward on purpose, so no graph says nothing
    auto = not graphs and _CUDAGRAPH_MODE == "auto"
    if auto:
        _watch_compile_time()
    if graphs:
        _watch_graph_captures()
        plain = torch.compile(
            original,
            fullgraph = False,
            dynamic = None,
            options = {**compile_options, "triton.cudagraphs": False},
            **isolate,
        )
    else:
        plain = compiled
    # One region per caller kind: its own backward, or a plain recompute before it.
    graphed_box = [compiled if graphs else None, None]
    graphed_pool = [_CUDAGRAPH_STATE["pool"]]
    # C++ wrapper: not with CUDA graphs, nor while auto mode times launches (thresholds assume Python wrapper).
    cpp = {
        "on": _CPP_WRAPPER_REASON is None and not graphs,
        "region": None,
        "layers": set(),
        "calls": 0,
        "probe_ooms": 0,
        "warm": None,
        "marker": None,
        "marked": False,
    }

    def cpp_wanted(self, kwargs):
        return (
            cpp["on"]
            and not _CPP_WRAPPER_BROKEN
            and not _in_nonreentrant_checkpoint()
            and (
                not auto
                or _CUDAGRAPH_STATE["auto"]["phase"] == "off"
                or (_packed_kwargs(kwargs) and not _packed_graphable(kwargs))
            )
            and not _softcapped_attention(self)
        )

    def cpp_in_use(self, hidden_states, args, kwargs, mode):
        if not cpp_wanted(self, kwargs):
            return False
        if cpp["region"] is None:
            if cpp["warm"] is None:
                cpp["marker"] = _cpp_wrapper_marker(
                    cls, original, compile_options, self, hidden_states
                )
                cpp["warm"] = bool(
                    _CPP_WRAPPER_WARM
                    and _CPP_WRAPPER_AFTER > 0
                    and cpp["marker"] is not None
                    and os.path.exists(cpp["marker"])
                )
            # Per layer seen, so a second model of the same class (or a deleted first one) still counts.
            cpp["layers"].add(id(self))
            cpp["calls"] += 1
            if not cpp["warm"] and cpp["calls"] <= _CPP_WRAPPER_AFTER * len(cpp["layers"]):
                return False
            if _CPP_WRAPPER_AFTER > 0 and not cpp["warm"]:
                left = _cpp_wrapper_steps_left()
                if left is None or left < _CPP_WRAPPER_MIN_REMAINING:
                    # Not latched: a later, longer Trainer.train in this process can still switch.
                    _rank0_note(
                        "cpp_wrapper_short_run",
                        "Unsloth: keeping Inductor's Python wrapper for the decoder blocks "
                        f"({'steps left unknown' if left is None else f'{left} steps left'}; the C++ "
                        f"wrapper's one-time build pays off from about {_CPP_WRAPPER_MIN_REMAINING}).",
                    )
                    return False
            why = _cpp_wrapper_probe(hidden_states.device)
            if why == _CPP_WRAPPER_PROBE_OOM and cpp["probe_ooms"] < _CPP_WRAPPER_PROBE_OOM_RETRIES:
                # Memory pressure, not a broken toolchain: count the calls again and probe later.
                cpp["probe_ooms"] += 1
                cpp["calls"] = 0
                return False
            if why is not None:
                cpp["on"] = False
                _rank0_note(
                    "cpp_wrapper_probe",
                    f"Unsloth: Inductor's C++ wrapper failed a forward + backward probe ({why}); "
                    "every block keeps the Python wrapper.",
                )
                return False
            CPP_WRAPPER_STATS["regions"] += 1
            if cpp["warm"]:
                CPP_WRAPPER_WARM_STATS["admitted"] += 1
                _rank0_note(
                    "cpp_wrapper_warm",
                    "Unsloth: the decoder blocks use Inductor's C++ wrapper from the first step (built "
                    "before with this compile cache). UNSLOTH_BLOCK_CPP_WRAPPER_WARM=0 waits for a long run.",
                )
            elif _CPP_WRAPPER_AFTER > 0:
                _rank0_note(
                    "cpp_wrapper",
                    "Unsloth: compiling the decoder blocks with Inductor's C++ wrapper (once, about a "
                    "minute) for faster steps. UNSLOTH_BLOCK_CPP_WRAPPER=0 keeps the Python wrapper.",
                )
            cpp["region"] = torch.compile(
                original,
                fullgraph = False,
                dynamic = None,
                options = {**compile_options, "cpp_wrapper": True},
                **isolate,
            )
        return True

    def mark(*_):
        if not cpp["marked"] and cpp["on"]:
            cpp["marked"] = True
            _cpp_wrapper_write_marker(cpp["marker"])

    def cpp_marked(self, hidden_states, *args, **kwargs):
        out = cpp["region"](self, hidden_states, *args, **kwargs)
        # The marker waits for a backward through the region: its C++ backward builds lazily there.
        if not cpp["marked"] and torch.is_grad_enabled():
            if isinstance(hidden_states, torch.Tensor) and hidden_states.requires_grad:
                hidden_states.register_hook(mark)
            else:
                first = out[0] if isinstance(out, (tuple, list)) and out else out
                grad_fn = getattr(first, "grad_fn", None)
                if grad_fn is not None:
                    grad_fn.register_hook(mark)
        return out

    def fast(self, kwargs):
        if cpp["region"] is None or not cpp_wanted(self, kwargs):
            return compiled
        return cpp["region"] if cpp["marked"] else cpp_marked

    def python_wrapper_fallback(e):
        """False when the C++ wrapper was not in use or did not cause the failure."""
        if (
            cpp["region"] is None
            or not cpp["on"]
            or not _backend_compile_failed(e)
            # An OOM wrapped by the compiler is not a failed C++ build.
            or is_out_of_memory(getattr(e, "inner_exception", None))
        ):
            return False
        cpp["on"] = False
        CPP_WRAPPER_STATS["fallbacks"] += 1
        # A build failing after a returned call (lazy backward, new shape) must not warm-start the next run.
        if cpp["marker"] is not None:
            try:
                os.remove(cpp["marker"])
            except OSError:
                pass
        first = str(e).strip().splitlines()[0][:200] if str(e).strip() else type(e).__name__
        print(
            f"Unsloth: {cls.__name__} block compile with Inductor's C++ wrapper failed ({first}); "
            "compiling it with the Python wrapper."
        )
        return True

    def graphed():
        recomputed = _in_nonreentrant_checkpoint()
        if graphed_pool[0] != _CUDAGRAPH_STATE["pool"]:
            # Their graphs lived in a released pool: calling them again fails.
            graphed_pool[0] = _CUDAGRAPH_STATE["pool"]
            graphed_box[:] = None, None
            _room_for_another_pool(cls, limit_seen)
        if graphed_box[recomputed] is None:
            _watch_graph_captures()
            options = {**compile_options, "triton.cudagraphs": True}
            backend = _block_backend(options, recomputed)
            owned = {} if backend is None else {"backend": backend}
            graphed_box[recomputed] = torch.compile(
                original,
                fullgraph = False,
                dynamic = None,
                options = options,
                **owned,
                **isolate,
            )
        return graphed_box[recomputed]

    graph_shapes = set()
    shapes_run = [
        _CUDAGRAPH_STATE["run"],
        _CUDAGRAPH_STATE["pool"],
        0,
    ]  # of this run and pool; shapes recorded before it
    limit_seen = [0]
    kv_unread = [False]  # the running call's K/V are thrown away: no copy out of the graph pool
    keep_order = [False]
    compiled_for = [None]
    switched = {}

    def region_for(switches):
        """A graph does not notice other switches: they get their own region, or run eager before torch 2.13."""
        if switches not in switched:
            switched[switches] = isolate and torch.compile(
                original,
                fullgraph = False,
                dynamic = None,
                options = {**compile_options, "triton.cudagraphs": False},
                **isolate,
            )
        return switched[switches]

    def count_shapes_for_this_run():
        """The cap binds one run; shapes of earlier runs stay known while their pool lives."""
        if shapes_run[1] != _CUDAGRAPH_STATE["pool"]:
            graph_shapes.clear()
        shapes_run[:] = _CUDAGRAPH_STATE["run"], _CUDAGRAPH_STATE["pool"], len(graph_shapes)

    def run(
        self,
        hidden_states,
        args,
        kwargs,
        mode,
        skip_down = False,
        trial = False,
    ):
        _keep_forward_thread_count()
        kwargs, shared = _shared_kv_scratch(self, kwargs)
        flag = _kv_flag_of_one_graph(self, shared, kwargs)
        if conv_pass is not None and conv_pass.waits:
            conv_pass.see(hidden_states)
        if skip_down:
            # Call scoped: only this call's tagged layer forward and fused MLP see it (no global, no thread).
            kwargs = {**kwargs, "_unsloth_skip_down": True}
        # A reentrant recompute may need another graph than its forward (shared K/V gradients): it ends keep_order.
        if _in_nonreentrant_checkpoint():
            keep_order[0] = True
        elif keep_order[0] and torch._C._current_graph_task_id() != -1:
            keep_order[0] = False
        switches = now = _attention_switches()
        if torch._C._current_graph_task_id() == -1:
            self.__dict__["_unsloth_attention_switches"] = now
        else:
            switches = self.__dict__.get("_unsloth_attention_switches", now)
        held = _kept_backward_manager(hidden_states)
        if held is not None:
            held.running_forwards_with_pending_backwards = True
        if flag is not None:
            flag[0].store_full_length_kv = kv_unread[0] = flag[1]
        try:
            with (
                _gguf_dynamic_params(self),
                _call_recompile_limit(cls, kinds, may_split, limit_seen),
                _oldest_graph_first() if keep_order[0] else contextlib.nullcontext(),
                _stance_at_limit() if cls.__name__ in _FULL_BLOCKS else contextlib.nullcontext(),
                _attention_switched_to(switches) if switches != now else contextlib.nullcontext(),
            ):
                if switches != _TAGGED_SWITCHES[0]:
                    _tag_attention_switches(switches)
                out = _run(self, hidden_states, args, kwargs, mode, switches)
        finally:
            if flag is not None:
                flag[0].store_full_length_kv, kv_unread[0] = not flag[1], False
        if held is not None and hasattr(held, "update_generation"):
            # A call outside the tree still started a dynamo generation.
            held.update_generation()
        if skip_down and not trial:
            _fast_lora().MLP_DOWN_SKIP_STATS["skipped"] += 1
        if shared is not None and flag is None:
            shared[0].update(shared[1])
        return out

    def _run(self, hidden_states, args, kwargs, mode, switches):
        previous = inline_flag[0]
        inline_flag[0] = True
        _IN_BLOCK[0] = mode
        _IN_COMPILED_REGION[0] = True
        running = _RUNNING_BLOCK[0], _RUNNING_SIZE[0], _RUNNING_LAYER[0]
        _RUNNING_BLOCK[0], _RUNNING_LAYER[0] = cls.__name__, self
        sized = hidden_states.dim() == 3 and hidden_states.shape[1] > 1
        _RUNNING_SIZE[0] = tuple(hidden_states.shape[:2]) if sized else None
        packed_module = sys.modules.get(_PACKED_MODULE)
        packed = getattr(packed_module, "IN_COMPILED_BLOCK", _NO_PACKED)
        packed_previous = packed[0]
        packed[0] = True
        hooks = _take_idle_hooks_out(self)
        try:
            if (
                takes_kwargs
                and packed_module is not None
                and kwargs.get("packed_seq_lengths") is not None
            ):
                varlen = kwargs.get(_HF_VARLEN_KWARG)
                if varlen is None:
                    varlen = packed_module.block_varlen_kwargs(self, hidden_states, kwargs)
                if varlen is not None and mode == _FULL:
                    kwargs = packed_module.with_block_varlen(kwargs, varlen)
                elif varlen is not None:
                    kwargs = {**kwargs, _HF_VARLEN_KWARG: varlen}
            # Capture hooks (router_logits) append to empty scratch lists: no guard on the layer index.
            scratch = capture_scratch(owner = self) if scratch_takes_owner else capture_scratch()
            routers = _router_scratch(self) if ROUTER_COLLECTORS else _NO_SCRATCH
            with scratch, routers, _no_ddp_graph_split():
                if cls.__name__ in _FULL_BLOCKS and _recompute_runs_stock(self, original):
                    ran_stock[0] = True
                    return original(self, hidden_states, *args, **kwargs)
                if _set_lru_cache is None and _second_forward_runs_stock(self):
                    # Its small compiled functions have the same fault: run them eager too.
                    ran_stock[0] = True
                    with torch.compiler.set_stance("force_eager"):
                        return original(self, hidden_states, *args, **kwargs)
                if compiled_for[0] is None:
                    compiled_for[0] = switches
                if switches != compiled_for[0]:
                    region = region_for(switches)
                    if region:
                        return region(self, hidden_states, *args, **kwargs)
                    ran_stock[0] = True
                    with torch.compiler.set_stance("force_eager"):
                        return original(self, hidden_states, *args, **kwargs)
                use_graphs = graphs
                if _AUTO_QUIET[0]:
                    # A setup check (tiny packed rows no bucket covers): compiled, no graphs, no verdict.
                    region = fast(self, kwargs) if plain is compiled else plain
                    return region(self, hidden_states, *args, **kwargs)
                if auto and _CUDAGRAPH_STATE["auto"]["phase"] != "off":
                    verdict = _auto_observe(self, hidden_states, args, kwargs)
                    if verdict == "measure":
                        region = fast(self, kwargs) if _quiet_probe() else compiled
                        # Not a lambda: its closure would outlive a stopped step, with the input's graph.
                        call = functools.partial(region, self, hidden_states, *args, **kwargs)
                        call = functools.partial(_measure_saved, self, hidden_states, call)
                        return _auto_measure(call, hidden_states)
                    use_graphs = verdict == "graphs"
                if (
                    use_graphs
                    and _CUDAGRAPH_STATE["off"] is None
                    and _kept_batch_stays_plain(self, hidden_states)
                ):
                    region = fast(self, kwargs) if plain is compiled else plain
                    return region(self, hidden_states, *args, **kwargs)
                if use_graphs and _CUDAGRAPH_STATE["off"] is None:
                    if shapes_run[0] != _CUDAGRAPH_STATE["run"]:
                        count_shapes_for_this_run()
                    shape = _graph_key(hidden_states, kwargs)
                    if _MIXED_GRAPHS == "off" and _checkpoint_keep_mixed(self):
                        _graphs_off("mixed keep", _MIXED_KEEP_NOTE)
                    elif (
                        auto
                        and _CUDAGRAPH_STATE["auto"]["moe"]
                        and _recorded_again(self, graph_shapes)
                    ):
                        _graphs_off("recorded again", _RERECORD_NOTE)
                    elif _packed_kwargs(kwargs) and not _packed_graphable(kwargs):
                        _graphs_off("packed", _PACKED_NOTE)
                    elif shape not in graph_shapes:
                        if len(graph_shapes) - shapes_run[2] >= _shape_cap(shape):
                            _graphs_off("shapes", _SHAPES_NOTE.format(_CUDAGRAPH_MAX_SHAPES))
                            room = "off"
                        elif graph_shapes:
                            room = _pool_verdict(self, shape, hidden_states.device)
                        else:
                            room = "graphs"
                        if room == "off" and _CUDAGRAPH_STATE["off"] is None:
                            _graphs_off("memory", _MEMORY_NOTE)
                        if room == "plain":
                            region = fast(self, kwargs) if plain is compiled else plain
                            return region(self, hidden_states, *args, **kwargs)
                        if room == "graphs":
                            graph_shapes.add(shape)
                            _CUDAGRAPH_STATE["shapes"].add(shape)
                # The flex check runs before the graphs_off read: it may set or clear it for this block.
                flex = (
                    use_graphs
                    and not _hf_packed_graphable(kwargs)
                    and _note_block_mask_call(self, args, kwargs)
                )
                side = use_graphs and _grad_side_inputs(args, kwargs)
                ddp_run = auto and bool(_CUDAGRAPH_STATE["auto"]["ddp"])
                if side and ddp_run:
                    # Plain here while the other ranks replay: publish it as a veto.
                    _auto_ddp_veto(_CUDAGRAPH_STATE["auto"], "a side input takes a gradient")
                if use_graphs and (
                    _CUDAGRAPH_STATE["off"] is not None
                    or self.__dict__.get("_unsloth_block_graphs_off", False)
                    or _nonreentrant_refuses(self)
                    or _graphs_unsafe_moe(self)
                    or _graphs_unsafe_int8(self)
                    or _graphs_unsafe_dora(self)
                    or _graphs_unsafe_tensor_parallel(self)
                    or flex
                    or side
                    or (_MIXED_GRAPHS != "off" and _mixed_keep_plain(self))
                ):
                    _after_graphs_off(self)
                    region = fast(self, kwargs) if plain is compiled else plain
                    return region(self, hidden_states, *args, **kwargs)
                if ddp_run:
                    # DDP: a veto can leave every later call plain; release the pool on those too.
                    _after_graphs_off(self)
                if use_graphs:
                    try:
                        with _moe_routing_op_left_out(self):
                            return _graphs_run(self, hidden_states, args, kwargs)
                    except Exception as e:
                        if _cudagraph_tree_error(e):
                            # The block compiled; only its CUDA graph failed: keep the compiled block and turn graphs off.
                            _graphs_off(
                                "graph error",
                                f"Unsloth: {cls.__name__} block CUDA graph failed ({_failure_cause(e)}); "
                                "blocks run compiled without CUDA graphs.",
                            )
                            return plain(self, hidden_states, *args, **kwargs)
                        # DDP: failed graph compile runs plain and votes 0, so peers never wait.
                        if (
                            not ddp_run
                            or not _backend_compile_failed(e)
                            or is_out_of_memory(getattr(e, "inner_exception", None))
                        ):
                            raise
                        _graphs_off(
                            "graph compile",
                            "Unsloth: block CUDA graph compile failed; blocks run without CUDA graphs.",
                        )
                        return plain(self, hidden_states, *args, **kwargs)
                if auto and _CUDAGRAPH_STATE["auto"]["phase"] == "probe":
                    region = fast(self, kwargs)
                    call = functools.partial(region, self, hidden_states, *args, **kwargs)
                    return _measure_saved(self, hidden_states, call)
                return fast(self, kwargs)(self, hidden_states, *args, **kwargs)
        finally:
            _put_idle_hooks_back(hooks)
            inline_flag[0] = previous
            _IN_BLOCK[0] = _OFF
            _IN_COMPILED_REGION[0] = False
            _RUNNING_BLOCK[0], _RUNNING_SIZE[0], _RUNNING_LAYER[0] = running
            packed[0] = packed_previous

    def _graphs_run(self, hidden_states, args, kwargs):
        _param_grads_out_of_pool(self)
        _CUDAGRAPH_STATE["recorded_by"].add(self)
        _CUDAGRAPH_STATE["auto"]["clock"]["replayed"] = True
        device = hidden_states.device.index
        shared_kv = None if kv_unread[0] else _shared_kv_before(kwargs)
        if _pool_outputs_stay_valid(self, hidden_states):
            if hidden_states.requires_grad:
                # Non-reentrant: the previous layer recomputes before it reads this gradient.
                hidden_states = _clone_grad(
                    hidden_states,
                    clone = _in_nonreentrant_checkpoint()
                    or _input_grad_must_leave_pool(hidden_states),
                )
            if _gc_kind(self) == "kept" and hidden_states.dim() == 3:
                tokens = hidden_states.shape[0] * hidden_states.shape[1]
                _CUDAGRAPH_STATE["kept_tokens"] = max(_CUDAGRAPH_STATE["kept_tokens"], tokens)
            out = _note_kept_backward(
                _graphed_call(graphed(), device, self, hidden_states, *args, **kwargs)
            )
        else:
            if hidden_states.requires_grad and torch.is_grad_enabled():
                hidden_states = _clone_grad(hidden_states)
            pooled = _graphed_call(graphed(), device, self, hidden_states, *args, **kwargs)
            out = _clone_outputs(pooled)
            _drop_pool_grad_fns(pooled)
        _shared_kv_out_of_pool(shared_kv)
        return out

    def _inline(self, hidden_states, args, kwargs, mode):
        previous = inline_flag[0]
        inline_flag[0] = True
        _IN_BLOCK[0] = mode
        try:
            return original(self, hidden_states, *args, **kwargs)
        finally:
            inline_flag[0] = previous
            _IN_BLOCK[0] = _OFF

    @functools.wraps(decorated)
    def forward(self, hidden_states, *args, **kwargs):
        if renamed and any([old in kwargs for old in renamed]):
            kwargs = _with_new_names(kwargs, renamed, f"{cls.__name__}.forward")
        if _QUIET_STOCK[0]:
            return original(self, hidden_states, *args, **kwargs)
        # Set only on the grad-mode trial call below: it compiles the skip graph the replay will use.
        trial = kwargs.pop("_unsloth_skip_trial", False)
        tracing = torch.compiler.is_compiling()
        mode = self.__dict__.get("_unsloth_block_mode")
        if mode is None:
            kind = _layer_kind(self)
            mode = state["start"].get(kind, _FIRST_MODE)
            if not tracing:
                self.__dict__["_unsloth_block_mode"] = mode
                if mode == _OFF and kind in state["cause"]:
                    _count_layer(self, "fallback", state["cause"][kind])
        # Only Unsloth's own layer forward has hand-written kernels on its eager path.
        if (
            unsloth_forward
            and self.training
            and mode != _OFF
            and not tracing
            and _rare_kind_stays_eager(self)
        ):
            _count_layer(self, "skipped", _RARE_KIND_CAUSE)
            return original(self, hidden_states, *args, **kwargs)
        if (
            self.training
            and mode != _OFF
            and not tracing
            and _rocm_math_stays_eager(self, hidden_states)
        ):
            _count_layer(self, "skipped", _ROCM_MATH_CAUSE)
            return original(self, hidden_states, *args, **kwargs)
        if (
            softcaps
            and self.training
            and mode != _OFF
            and not tracing
            and _softcap_dropout_stays_eager(self)
        ):
            _count_layer(self, "skipped", _SOFTCAP_DROPOUT_CAUSE)
            return original(self, hidden_states, *args, **kwargs)
        # Training only: eval logits stay bit-equal to transformers.
        stock = (
            mode == _OFF
            or not self.training
            or _has_cache(args, kwargs)
            or not _enabled()
            or _forced_float32(self)
            or _zero3_partitioned(self)
            # PrefixGrouper's int segment table would recompile at every new GRPO length.
            or kwargs.get("prefix_seg_info") is not None
        )
        # What the recompute of a layer that fell back receives: none of the changes made below for the graph.
        asked = hidden_states, args, kwargs
        if not stock and not tracing and hidden_states.dtype is torch.float32:
            hidden_states = _dora_block_input(self, hidden_states)
        if not stock and unsloth_forward and kwargs.get("packed_seq_lengths") is not None:
            # Packed lengths -> device cu_seqlens; no traceable varlen kernel keeps the stock forward.
            prepare = getattr(sys.modules.get(_DISPATCH_MODULE), "prepare_packed_block", None)
            prepared = None if tracing or prepare is None else prepare(self, hidden_states, kwargs)
            if prepared is None:
                stock = True
            else:
                kwargs = prepared
        elif (
            not stock
            and not tracing
            and takes_kwargs
            and kwargs.get("packed_seq_lengths") is not None
            and _HF_VARLEN_KWARG not in kwargs
        ):
            kwargs = _hf_static_varlen(self, hidden_states, kwargs)
        if stock and _AUTO_QUIET[0]:
            return original(self, hidden_states, *args, **kwargs)
        if stock:
            phase = _CUDAGRAPH_STATE["auto"]["phase"] if auto else None
            ddp_session = auto and _CUDAGRAPH_STATE["auto"]["ddp"]
            if ddp_session:
                phase = _ddp_stock_phase(ddp_session, self, phase, tracing)
            if (
                (graphs or phase == "on")
                and self.training
                and _CUDAGRAPH_STATE["off"] is None
                and _packed_kwargs(kwargs)
            ):
                _graphs_off("packed", _PACKED_NOTE)
            elif phase == "probe" and self.training and _packed_kwargs(kwargs):
                _auto_off(_CUDAGRAPH_STATE["auto"], "packed / padding-free rows")
            if not tracing:
                # Every later call may be stock (DDP, packed legacy rows): release here too.
                _after_graphs_off(self)
            if (
                unsloth_forward
                and self.training
                and not tracing
                and kwargs.get("packed_seq_lengths") is not None
            ):
                _rank0_note("packed_stock", _PACKED_STOCK_NOTE)
            return original(self, hidden_states, *args, **kwargs)
        if tracing:
            # Inside a user's torch.compile, dynamic marking is forbidden and the enclosing graph owns the layer.
            if _eager_setup_pending(self):
                _eager_setup(self, hidden_states)
            elif _GDN_OP[0]:
                _check_gdn_dense_at_trace(self, hidden_states, kwargs)
            return _inline(self, hidden_states, args, kwargs, mode)
        if (keep_order[0] or _in_nonreentrant_checkpoint()) and _auto_world() > 1:
            hidden_states, args, kwargs = _without_gaps((hidden_states, args, kwargs))
        if hidden_states.requires_grad and not torch.is_grad_enabled():
            # Dynamo guards on requires_grad, which the embedding hook sets for the first layer only.
            hidden_states = hidden_states.detach()
        if _experts_decision_stale(self):
            _experts_outside(self, hidden_states)
        if not self.__dict__.get("_unsloth_block_moe_warm", False):
            _warm_moe_configs(self, hidden_states)
        if _gdn_setup_pending(self):
            _prepare_gdn(
                self,
                hidden_states,
                packed = _packed_kwargs(kwargs) and hidden_states.shape[0] == 1,
            )
        elif _gdn_dense_pending(self, hidden_states, kwargs):
            _check_gdn_dense(self, hidden_states)
        trial_kwargs = kwargs
        if hidden_states.dim() == 3 and hidden_states.shape[1] > 1:
            kwargs = _normalise_mask(self, hidden_states, kwargs)
            kwargs = _same_keywords(self, kwargs)
            kwargs = _normalise_padding(self, hidden_states, kwargs)
            hidden_states, args, kwargs = _relax_strict_dynamic((hidden_states, args, kwargs))
            _precheck_band(self, hidden_states.shape[1], args, kwargs, hidden_states)
            _settle_mask_flags(self, kwargs, hidden_states)
            # The trial re-enters this forward: give it the caller's mask, not the view built below.
            trial_kwargs = kwargs
            kwargs = _global_interval_mask(self, hidden_states, kwargs)
            kwargs = _segment_mask(self, hidden_states, kwargs)
            marked = (hidden_states, args, kwargs, _block_intervals(kwargs))
            _mark_seq_dynamic(hidden_states.shape[1], marked, hidden_states.shape[0])
            if _DYNAMIC_BATCH and hidden_states.shape[0] > 1:
                _mark_batch_dynamic(hidden_states.shape[0], marked)
            _mark_packed_dynamic(kwargs, hidden_states.shape[1])
        # Bit 4 skips the MLP down projection: a checkpoint replay never reads this layer's output in backward.
        learns = torch.is_grad_enabled()
        skip_down = (
            (not learns or trial or _replays(self))
            and _skip_down_wanted(self, hidden_states, state)
            and _skip_down_eligible(self, original)
        )
        if learns:
            bit = 4 if skip_down else 2
        else:
            bit = 1
        trial_bit = 4 if bit == 1 and skip_down else 2
        checked = self.__dict__.get("_unsloth_block_checked", 0)
        nonreentrant = (
            bit == 2 and not checked & 2 and not _IN_TRIAL[0] and _in_nonreentrant_checkpoint()
        )
        # A setup check never runs backward: its trial would compile an unused backward graph.
        quiet = _AUTO_QUIET[0]
        trial_due = (bit == 1 or nonreentrant) and not checked & trial_bit and not quiet
        if bit == 1 and _packed_kwargs(kwargs) and not quiet:
            # Each packed kwargs set needs its own trial, or its replay graph compiles mid-backward.
            packed_sig = tuple(sorted(k for k, v in kwargs.items() if v is not None))
            trials = self.__dict__.setdefault("_unsloth_block_packed_trials", set())
            trial_due = trial_due or packed_sig not in trials
            trials.add(packed_sig)
        if trial_due:
            # Grad-mode trial first, so recomputes can't demote below it; detach hooks avoid non-reentrant checkpoint frames.
            devices = [hidden_states.device.index] if hidden_states.is_cuda else []
            hooks = (
                torch.autograd.graph.saved_tensors_hooks(_detached, _same)
                if nonreentrant or (bit == 1 and _in_nonreentrant_checkpoint())
                else contextlib.nullcontext()
            )
            with (
                torch.random.fork_rng(devices = devices),
                torch.enable_grad(),
                hooks,
                _no_output_capture(self),
                _as_checkpoint_replay() if bit == 1 else contextlib.nullcontext(),
            ):
                _IN_TRIAL[0] = "nonreentrant" if nonreentrant else True
                try:
                    forward(
                        self,
                        hidden_states.detach().requires_grad_(),
                        *args,
                        _unsloth_skip_trial = not nonreentrant,
                        **trial_kwargs,
                    )
                finally:
                    _IN_TRIAL[0] = False
            mode = self.__dict__["_unsloth_block_mode"]
            if mode == _OFF:
                hidden_states, args, kwargs = asked
                return original(self, hidden_states, *args, **kwargs)
            checked = self.__dict__.get("_unsloth_block_checked", 0)
        skip_down = bit == 4
        # The C++ wrapper is built after the first calls: its first call per grad mode also needs the fallback.
        cpp_bit = bit if cpp_in_use(self, hidden_states, args, kwargs, mode) else 0
        cpp_checked = self.__dict__.get("_unsloth_block_cpp_checked", 0)
        if checked & bit and cpp_checked & cpp_bit == cpp_bit:
            return run(self, hidden_states, args, kwargs, mode, skip_down, trial)
        attempt = _Attempt(self, hidden_states)
        while True:
            try:
                ran_stock[0] = False
                with _strict_dynamo():
                    out = run(self, hidden_states, args, kwargs, mode, skip_down, trial)
                self.__dict__["_unsloth_block_checked"] = checked | bit
                self.__dict__["_unsloth_block_cpp_checked"] = cpp_checked | cpp_bit
                if not ran_stock[0] and _runs_in_parts(original):
                    _note_in_parts(self)
                else:
                    _count_layer(self, "compiled")
                return out
            except out_of_memory_errors():
                raise
            except Exception as e:
                # Early stop of a non-reentrant recompute, or a forward / recompute mismatch: neither is a compile failure.
                if type(e).__name__ in ("_StopRecomputationError", "CheckpointError"):
                    raise
                # A layer-major window must not compile (fail_on_recompile): it rolls back and the standard step compiles.
                if _deferred_compile(e):
                    raise
                # An OOM while Inductor compiles or autotunes is transient, not a compile failure.
                if _backend_compile_failed(e) and is_out_of_memory(
                    getattr(e, "inner_exception", None)
                ):
                    raise
                if os.environ.get("UNSLOTH_BLOCK_COMPILE_DEBUG") == "1":
                    import traceback
                    traceback.print_exc()
                attempt.undo()
                if python_wrapper_fallback(e):
                    continue
                mode = _SPLIT if mode == _FULL and _flex_can_leave(self) else _OFF
                self.__dict__["_unsloth_block_mode"] = mode
                kind = _layer_kind(self)
                state["start"][kind] = max(
                    state["start"].get(kind, _FIRST_MODE), mode, key = _DEMOTION.index
                )
                cause = _failure_cause(e)
                if mode == _SPLIT:
                    if (cause, mode) not in state["reported"]:
                        state["reported"].add((cause, mode))
                        print(
                            f"Unsloth: {cls.__name__} block compile failed ({cause}); "
                            "retrying with flex_attention outside the block."
                        )
                    continue
                state["cause"][kind] = cause
                _count_layer(self, "fallback", cause)
                if (cls.__name__, cause) not in _WARNED_CAUSES:
                    _WARNED_CAUSES.add((cls.__name__, cause))
                    print(
                        f"Unsloth: Warning: {cls.__name__} block compile failed ({cause}); "
                        f"{cls.__name__} layers of this kind run the stock (eager) forward, without "
                        "the compiled speedup. UNSLOTH_BLOCK_COMPILE_DEBUG=1 prints the traceback."
                    )
                hidden_states, args, kwargs = asked
                return original(self, hidden_states, *args, **kwargs)

    forward._unsloth_block_original = decorated
    forward._unsloth_block_state = state
    forward._unsloth_block_checkpoint_outside = checkpoint_outside
    forward._unsloth_block_checkpoint_contract = contract
    setattr(forward, _MARK, True)
    # A new name: `forward` is also the closure the grad-mode trial above calls (the shim would recurse).
    installed = _checkpointing(forward, contract) if checkpoint_outside else forward
    if install:
        cls.forward = installed
    return installed


_TOWER_SEGMENTS = (
    "vision",
    "visual",
    "image",
    "audio",
    "speech",
    "video",
    "encoder",
    "tower",
    "projector",
    "vqmodel",
    "vq_model",
)
_LAYER_SUFFIXES = ("DecoderLayer", "Block", "Layer")
# The module holding a text decoder's layer list also holds its token embedding.
_TEXT_EMBEDDINGS = (
    "embed_tokens",
    "wte",
    "embed_in",
    "word_embeddings",
    "tok_embeddings",
    "embeddings",
)


def _gc_layer_class():
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        return None
    return GradientCheckpointingLayer


def _in_tower(name):
    return any(segment in part for part in name.lower().split(".") for segment in _TOWER_SEGMENTS)


def _is_ssm_layer(layer):
    # Traced, transformers swaps Mamba's CUDA scan kernels for a torch scan.
    for module in layer.modules():
        name = type(module).__name__
        if ("Mamba" in name and name.endswith("Mixer")) or hasattr(module, "ssm_state_size"):
            return True
    return False


def _find_layer_lists(model):
    """(ModuleList, legacy) per text decoder list; legacy = the old one-*DecoderLayer-class rule."""
    gc_layer = _gc_layer_class()
    found, prefixes = [], []
    modules = dict(model.named_modules())
    for name, module in modules.items():
        if not isinstance(module, torch.nn.ModuleList) or len(module) == 0:
            continue
        if any(name.startswith(prefix) for prefix in prefixes):
            continue
        classes = {type(m) for m in module}
        legacy = len(classes) == 1 and type(module[0]).__name__.endswith("DecoderLayer")
        if not legacy:
            parent = modules.get(name.rsplit(".", 1)[0] if "." in name else "")
            if _in_tower(name) or not any(
                getattr(parent, key, None) is not None for key in _TEXT_EMBEDDINGS
            ):
                continue
            if gc_layer is not None and all(issubclass(c, gc_layer) for c in classes):
                pass
            elif len(classes) == 1 and type(module[0]).__name__.endswith(_LAYER_SUFFIXES):
                pass  # remote code without GradientCheckpointingLayer
            else:
                continue
        found.append((module, legacy))
        prefixes.append(name + "." if name else "")
    return found


def _layer_lists(model):
    return [layer_list for layer_list, _ in _find_layer_lists(model)]


def _layers(model):
    seen, layers = set(), []
    for layer_list, legacy in _find_layer_lists(model):
        for layer in layer_list:
            if id(layer) not in seen:
                seen.add(id(layer))
                layers.append((layer, legacy))
    return layers


def _decoder_layer_classes(model):
    classes = []
    for layer, _ in _layers(model):
        if type(layer) not in classes:
            classes.append(type(layer))
    return classes


def _torch_supported():
    # torch 2.6: blocks fragmented and QLoRA grads moved vs the stock forward.
    from packaging.version import Version
    return Version(torch.__version__.split("+")[0]) >= Version("2.7")


def _experts_of(module):
    while module is not None:
        if type(module).__name__.endswith("Experts"):
            return module
        module = getattr(module, "base_layer", None)
    return None


def _lora_would_fold(experts):
    # Traced, zoo folds the LoRA delta into every expert's weights when the forward ignores the stash.
    try:
        from unsloth_zoo.temporary_patches import moe_utils as zoo_moe
        reads = zoo_moe._forward_statically_reads_stash(experts)
        if not reads and zoo_moe._interface_route_reads_stash(experts):
            reads = True
    except Exception:
        return False
    return reads is False


def _selective_dequant_requested(experts):
    # zoo's selective dequant declines in a trace; getattr of gate_up_proj on MXFP4 would dequantize it.
    try:
        chunked = int(os.environ.get("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "0")) > 0
    except ValueError:
        chunked = False
    if os.environ.get("UNSLOTH_MOE_SELECTIVE_DEQUANT", "0") != "1" and not chunked:
        return False
    return type(experts._parameters.get("gate_up_proj")).__name__ == "Params4bit"


def _keep_base_wanted(layer, experts):
    # zoo's keep-base never stores while traced; zoo without the routing frame (unsloth-zoo#3076) never engages.
    try:
        from unsloth_zoo.gradient_checkpointing import _torch_checkpoint_routing_frame  # noqa: F401
        from unsloth_zoo.temporary_patches.moe_gc_keep_base import keep_base_enabled
    except Exception:
        return False
    if not keep_base_enabled() or not getattr(layer, "gradient_checkpointing", False):
        return False
    return type(experts._parameters.get("gate_up_proj")).__name__ == "Params4bit"


def _checkpoint_plan_pending(layer, traced = False):
    utils = sys.modules.get("unsloth.models._utils")
    live = getattr(getattr(utils, "_AutoCheckpointSkip", None), "LIVE", None)
    if not live:
        return False
    try:
        return any(
            planner.kept is None
            and planner.handles
            # Its hooks no-op while compiling: under a whole-model compile it never starts, so never plans.
            and (not traced or planner.started is not None)
            and any(item is layer for item in planner.layers)
            for planner in list(live)
        )
    except Exception:
        return False


def _top_k(layer):
    for module in layer.modules():
        for name in ("top_k", "num_experts_per_tok"):
            value = getattr(module, name, None)
            if isinstance(value, int) and value > 0:
                return value
    return None


def _kept_bytes_per_layer(layer, experts, hidden_states):
    top_k = _top_k(layer)
    gate_up = experts._parameters.get("gate_up_proj")
    shape = getattr(gate_up, "_original_shape", None) or getattr(
        getattr(gate_up, "quant_state", None), "shape", None
    )
    if top_k is None or shape is None or len(shape) != 3:
        return None
    # Not from the layer input width: hyper-connection layers pass hc streams while experts see one.
    tokens = (
        hidden_states.shape[0] * hidden_states.shape[1]
        if hidden_states.dim() >= 3
        else hidden_states.shape[0]
    )
    return tokens * top_k * (shape[1] + shape[2]) * hidden_states.element_size()


def _experts_on(experts, device):
    return getattr(experts._parameters.get("gate_up_proj"), "device", device) == device


def _stores_kept_base(layer, device):
    for module in layer.modules():
        experts = _experts_of(module)
        if experts is not None and _keep_base_wanted(layer, experts):
            return _experts_on(experts, device)
    return False


def _has_experts_on(layer, device):
    found = next(filter(None, map(_experts_of, layer.modules())), None)
    return found is not None and _experts_on(found, device)


# Weak both ways: a layer must not keep its model's other layers (and their VRAM) alive.
_BLOCK_PEERS = weakref.WeakKeyDictionary()


def _set_block_peers(layers):
    refs = tuple(weakref.ref(layer) for layer in layers)
    for layer in layers:
        _BLOCK_PEERS[layer] = refs


def _block_peers(layer):
    peers = [peer for peer in (ref() for ref in _BLOCK_PEERS.get(layer, ())) if peer is not None]
    return peers or [layer]


try:
    _KEEP_BASE_MIN_SHARE = float(os.environ.get("UNSLOTH_MOE_KEEP_BASE_MIN_SHARE", "0.5"))
except ValueError:
    _KEEP_BASE_MIN_SHARE = 0.5


def _keep_base_pays(layer, experts, hidden_states):
    """Only the last layers that fit the budget reuse anything. A second set of graphs for a few of them costs more
    than it saves, so at least _KEEP_BASE_MIN_SHARE of this device's expert layers must fit."""
    if hidden_states is None or not torch.is_tensor(hidden_states) or hidden_states.dim() < 2:
        return True
    try:
        from unsloth_zoo.temporary_patches.moe_gc_keep_base import keep_base_budget_bytes

        per_layer = _kept_bytes_per_layer(layer, experts, hidden_states)
        if not per_layer:
            return True
        fits = keep_base_budget_bytes(hidden_states.device) // per_layer
        peers = _block_peers(layer)
        at = next(i for i, peer in enumerate(peers) if peer is layer)
        stores = [_stores_kept_base(peer, hidden_states.device) for peer in peers]
        with_experts = sum(_has_experts_on(peer, hidden_states.device) for peer in peers)
    except Exception:
        return True
    return (
        sum(stores[at:]) <= fits and min(fits, sum(stores)) >= _KEEP_BASE_MIN_SHARE * with_experts
    )


try:
    _KEEP_BASE_OUTSIDE_MIN_MB = float(os.environ.get("UNSLOTH_MOE_KEEP_BASE_OUTSIDE_MIN_MB", "256"))
except ValueError:
    _KEEP_BASE_OUTSIDE_MIN_MB = 256.0


def _dequant_stack_bytes(experts):
    total = 0
    for name in ("gate_up_proj", "down_proj"):
        param = experts._parameters.get(name)
        shape = getattr(param, "_original_shape", None) or getattr(
            getattr(param, "quant_state", None), "shape", None
        )
        if shape is None:
            return None
        n = 1
        for dim in shape:
            n *= int(dim)
        total += n
    return 2 * total


def _keep_base_outweighs_eager(experts):
    if _KEEP_BASE_OUTSIDE_MIN_MB <= 0:
        return True
    size = _dequant_stack_bytes(experts)
    return size is None or size >= _KEEP_BASE_OUTSIDE_MIN_MB * 2**20


def _experts_decision_stale(layer):
    state = layer.__dict__
    if not state.get("_unsloth_block_moe_done", False):
        return True
    gc = state.get("_unsloth_block_moe_gc", None)
    return gc is not None and gc != bool(getattr(layer, "gradient_checkpointing", False))


def _experts_outside(
    layer,
    hidden_states = None,
    traced = False,
):
    # At the layer's first call, after get_peft_model wrapped the experts.
    layer.__dict__["_unsloth_block_moe_done"] = True
    mode = os.environ.get("UNSLOTH_BLOCK_MOE", "auto")
    if mode == "inside":
        return
    for name, module in layer.named_modules():
        if getattr(module, "_unsloth_block_outside", False):
            continue
        experts = _experts_of(module)
        if experts is None:  # named_modules() is pre-order: the outermost wrapper comes first
            continue
        if (
            mode != "outside"
            and not _lora_would_fold(experts)
            and not _selective_dequant_requested(experts)
        ):
            layer.__dict__["_unsloth_block_moe_gc"] = bool(
                getattr(layer, "gradient_checkpointing", False)
            )
            if not _keep_base_wanted(layer, experts):
                continue
            if _checkpoint_plan_pending(layer, traced):
                # The planner may keep this layer (no recompute), so decide after the plan.
                layer.__dict__["_unsloth_block_moe_done"] = False
                continue
            if not _keep_base_pays(layer, experts, hidden_states):
                continue
            if not _keep_base_outweighs_eager(experts):
                continue
        module.forward = torch.compiler.disable(module.forward)
        for inner in module.modules():
            inner._unsloth_block_outside = True
        _mark_outside_block(layer, name)


# Layers of a class share Dynamo's cache: a subclass keeps outside-experts graphs from inside layers (#21369).
_OUTSIDE_BLOCK_CLASSES = {}
# Layer kinds per decoder class, recorded at install: sizes the torch < 2.13 cache limit on a split.
_CLASS_KINDS = {}
_OUTSIDE_PREFIX = "_ExpertsOutside_"


def _outside_block_class(cls):
    sub = _OUTSIDE_BLOCK_CLASSES.get(cls)
    if sub is None:
        # Reversible qualname: module __getattr__ rebuilds it on unpickle in a fresh process.
        qualname = _OUTSIDE_PREFIX + f"{cls.__module__}:{cls.__qualname__}".replace(
            ".", "_x2E_"
        ).replace(":", "_x3A_")
        sub = type(
            cls.__name__,
            (cls,),
            {"__module__": __name__, "__qualname__": qualname, "_unsloth_outside_of": cls},
        )
        globals()[qualname] = sub
        _OUTSIDE_BLOCK_CLASSES[cls] = sub
    return sub


def __getattr__(name):
    if name.startswith(_OUTSIDE_PREFIX):
        encoded = name[len(_OUTSIDE_PREFIX) :].replace("_x2E_", ".")
        module_name, _, qualname = encoded.partition("_x3A_")
        try:
            cls = importlib.import_module(module_name)
            for part in qualname.split("."):
                cls = getattr(cls, part)
        except Exception as error:
            raise AttributeError(name) from error
        if isinstance(cls, type):
            return _outside_block_class(cls)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _mark_outside_block(layer, experts_name):
    child = layer._modules.get(experts_name.split(".", 1)[0]) if experts_name else None
    if child is None:
        return
    cls = type(child)
    if "_unsloth_outside_of" not in cls.__dict__:
        child.__class__ = _outside_block_class(cls)
        if not _ISOLATE_RECOMPILES:
            # torch < 2.13 shares one limit per code object: the split doubles each kind's entries.
            _raise_cache_limit(2 * _CLASS_KINDS.get(type(layer), 1))


def _experts_may_move(layer):
    """Could _experts_outside move these experts? Precomputed: its bytecode scan cannot run while tracing."""
    if os.environ.get("UNSLOTH_BLOCK_MOE", "auto") == "inside":
        return False
    for module in layer.modules():
        experts = _experts_of(module)
        if experts is not None and (
            os.environ.get("UNSLOTH_BLOCK_MOE", "auto") == "outside"
            or _lora_would_fold(experts)
            or _selective_dequant_requested(experts)
            or _keep_base_wanted(layer, experts)
        ):
            return True
    return False


def _expert_lora_wrapped(module):
    """zoo stashes expert LoRA only while the LoRA wrapper's forward runs, so it is absent before the block call."""
    while module is not None:
        if not getattr(module, "disable_adapters", False) and (
            getattr(module, "parameter_name", None) in ("gate_up_proj", "down_proj")
            or type(module).__name__.startswith("MultiLora")
        ):
            return True
        module = getattr(module, "base_layer", None)
    return False


def _on_experts_interface(interface, experts):
    config = getattr(experts, "config", None)
    return (
        hasattr(getattr(type(experts), "forward", None), "__wrapped__")
        and getattr(config, "_experts_implementation", None)
        == interface.UNSLOTH_EXPERTS_IMPLEMENTATION
    )


def _moe_skips_triton(
    interface,
    experts,
    lora = False,
):
    """zoo's interface sends dense experts without expert LoRA to transformers' grouped_mm, never Triton."""
    if interface is None:
        return False
    try:
        return bool(
            not lora
            and _on_experts_interface(interface, experts)
            and interface._TRANSFORMERS_GROUPED_MM is not None
            and interface._dense_experts_without_expert_lora(experts)
            and (
                interface._TRANSFORMERS_GROUPED_MM_HAS_FALLBACK or interface._grouped_mm_supported()
            )
        )
    except Exception:
        return False


def _warm_moe_configs(layer, hidden_states):
    """Settles zoo's Triton MoE configs before the first trace; set inside it, they recompile once per run."""
    layer.__dict__["_unsloth_block_moe_warm"] = True
    if not isinstance(hidden_states, torch.Tensor):
        return
    try:
        from unsloth_zoo.temporary_patches.moe_utils import get_forward_moe_backend

        backend = get_forward_moe_backend().__globals__
        if backend["select_moe_backend"]() != "unsloth_triton":
            return
        triton_forward = backend["forward_triton_grouped_gemm"]
        interleaved = backend["_gate_up_is_interleaved"]
    except Exception:
        return
    try:
        from unsloth_zoo.temporary_patches import moe_experts_interface as interface
    except Exception:
        interface = None
    for block in layer.modules():
        wrapped = block.__dict__.get("_modules", {}).get("experts")
        experts = _experts_of(wrapped)
        if experts is None or getattr(experts, "_unsloth_moe_configs", None) is not None:
            continue
        top_k = getattr(getattr(block, "gate", None), "top_k", None) or getattr(
            block, "top_k", None
        )
        hidden_dim = getattr(experts, "hidden_dim", None)
        if not top_k or not hidden_dim:
            continue
        try:
            # Only plain 16 / 32-bit stacks reach the Triton forward as is.
            lora = _expert_lora_wrapped(wrapped) or any(
                experts.__dict__.get("_unsloth_lora_" + name) is not None
                for name in ("gate_up_proj", "down_proj")
            )
            if interleaved(experts) or _moe_skips_triton(interface, experts, lora):
                continue
            weights = [getattr(experts, name, None) for name in ("gate_up_proj", "down_proj")]
            if not all(
                type(w) in (torch.Tensor, torch.nn.Parameter)
                and w.dtype in (torch.bfloat16, torch.float16, torch.float32)
                for w in weights
            ):
                continue
            device = weights[0].device
            dtype = hidden_states.dtype
            if (
                interface is not None
                and lora
                and _on_experts_interface(interface, experts)
                and interface._dense_standard_experts(experts)
                and weights[0].dtype != dtype
                and torch.is_autocast_enabled(device.type)
            ):
                # The expert LoRA route casts activations to the stack dtype under autocast.
                dtype = weights[0].dtype
            with torch.no_grad():
                triton_forward(
                    experts,
                    torch.zeros(1, int(hidden_dim), device = device, dtype = dtype),
                    torch.zeros(1, int(top_k), device = device, dtype = torch.long),
                    torch.zeros(1, int(top_k), device = device, dtype = dtype),
                )
        except out_of_memory_errors():
            raise
        except Exception:
            pass  # the first traced call then sets them as before


def _eager_setup_pending(layer):
    return (
        not layer.__dict__.get("_unsloth_block_moe_done", False)
        and layer.__dict__.get("_unsloth_block_moe_may_move", False)
    ) or _gdn_setup_pending(layer)


@torch.compiler.disable
def _eager_setup(layer, hidden_states):
    if not layer.__dict__.get("_unsloth_block_moe_done", False):
        _experts_outside(layer, hidden_states, traced = True)
    if _gdn_setup_pending(layer):
        _prepare_gdn(layer, hidden_states)


def _raise_cache_limit(kinds):
    # 4 graphs per kind (grad x flex retry): mixed-kind classes would hit dynamo's cache limit.
    config = torch._dynamo.config
    name = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
    need = 4 * kinds
    if getattr(config, name, need) < need:
        setattr(config, name, need)


def _install_router_capture_hooks(model):
    """Install capture hooks before blocks compile (Dynamo doesn't guard them); needs zoo's collector mirror."""
    try:
        from transformers.utils import output_capturing
    except Exception:
        return 0
    registry = getattr(output_capturing, "_CAN_RECORD_REGISTRY", None)
    install = getattr(output_capturing, "maybe_install_capturing_hooks", None)
    collector = getattr(output_capturing, "CompileableContextVar", None)
    if (
        not isinstance(registry, dict)
        or install is None
        or not getattr(collector, "_unsloth_eager_mirror", False)
    ):
        return 0
    installed = 0
    # Outermost first, like transformers; skip if a descendant is hooked (no double hooks).
    for module in model.modules():
        # dict.get: transformers 5.23's registry .get expects the model, not a string (transformers#49594).
        flags = dict.get(registry, str(type(module))) or {}
        if "router_logits" not in flags or any(
            getattr(m, "_output_capturing_hooks_installed", False) for m in module.modules()
        ):
            continue
        try:
            install(module)
            installed += 1
        except Exception:
            pass
    return installed


_REPLACED_FORWARDS = {}


def _rebind_hooked_instances(model, cls, before):
    """On transformers >= 5.23, accelerate hooks' load-time _old_forward runs the stock layer: repoint it."""
    stale = _REPLACED_FORWARDS.setdefault(cls, set())
    if before is not None and before is not cls.forward:
        stale.add(before)
    rebound = 0
    for module in model.modules():
        if type(module) is not cls:
            continue
        old = module.__dict__.get("_old_forward")
        if old is not None and getattr(old, "__func__", None) in stale:
            module._old_forward = types.MethodType(cls.forward, module)
            rebound += 1
    return rebound


# Multi-card hooks make dynamo break on the per-batch packed max_length_q/k, so the layer compiles again and again.
_HOOK_SKIPPED_NUMBERS = ("max_length_q", "max_length_k")


def _hooks_leave_packed_numbers(layers):
    for layer in layers:
        for module in layer.modules():
            hook = module.__dict__.get("_hf_hook")
            if type(hook).__name__ != "AlignDevicesHook":
                continue
            keys = (
                [hook.skip_keys] if isinstance(hook.skip_keys, str) else [*(hook.skip_keys or ())]
            )
            missing = [key for key in _HOOK_SKIPPED_NUMBERS if key not in keys]
            if missing:
                # Assign a new list: accelerate may share one skip_keys list across a model's hooks.
                hook.skip_keys = keys + missing


def _skipped_keys(hook):
    keys = hook.skip_keys
    return {keys} if isinstance(keys, str) else set(keys or ())


def _note_idle_hooks(layers):
    from packaging.version import Version

    # Older Dynamo guards on the identity of every hooked forward: each layer of a split model compiles its own graph.
    old = Version(torch.__version__.split("+")[0]) < Version("2.14")
    for layer in layers:
        layer.__dict__.pop("_unsloth_idle_hooks", None)
        outer = layer.__dict__.get("_hf_hook")
        if not old or type(outer).__name__ != "AlignDevicesHook":
            continue
        inner = [
            (module, module.__dict__["_hf_hook"])
            for module in layer.modules()
            if module is not layer and "_hf_hook" in module.__dict__
        ]
        device = outer.execution_device
        # Unsloth shares the model's rotary module, which sits on the last card, with every attention.
        rotary = getattr(getattr(layer, "self_attn", None), "rotary_emb", None)
        # Any other part on another card hands its own parts inputs they still have to move.
        if any(
            getattr(hook, "execution_device", None) != device and module is not rotary
            for module, hook in inner
        ):
            continue
        idle = [
            (module, hook)
            for module, hook in inner
            if type(hook).__name__ == "AlignDevicesHook"
            and hook.execution_device == device
            and not (hook.offload or hook.io_same_device or hook.no_grad)
            and _skipped_keys(outer) <= _skipped_keys(hook)
        ]
        if idle:
            layer.__dict__["_unsloth_idle_hooks"] = idle


_HOOK_SLOTS = ("forward", "_old_forward", "_hf_hook")


def _take_idle_hooks_out(layer):
    taken = []
    for module, hook in layer.__dict__.get("_unsloth_idle_hooks", ()):
        slots = module.__dict__
        plain = slots.get("_old_forward")
        if (
            slots.get("_hf_hook") is not hook
            or type(slots.get("forward")) is not functools.partial
            or plain is None
        ):
            continue
        # Pop all three together: PEFT adds LoRA first only if the base has no hook or a whole one.
        taken.append((slots, {name: slots.pop(name) for name in _HOOK_SLOTS}))
        if getattr(plain, "__func__", None) is not type(module).forward:
            slots["forward"] = plain
    return taken


def _put_idle_hooks_back(taken):
    for slots, hooked in taken:
        slots.update(hooked)


def disable_block_compile(model):
    """Run every wrapped block of `model` eager; returns how many were switched."""
    count = 0
    for module in model.modules():
        if getattr(type(module).forward, _MARK, False):
            count += module.__dict__.get("_unsloth_block_mode") != _OFF
            module.__dict__["_unsloth_block_mode"] = _OFF
            module.__dict__["_unsloth_block_disabled"] = True
    return count


def pause_block_compile(model, on):
    """Runs the wrapped blocks of `model` eager while `on`; off gives each its earlier mode back."""
    for module in model.modules():
        if not getattr(type(module).forward, _MARK, False):
            continue
        state = module.__dict__
        if on and "_unsloth_block_paused" not in state:
            state["_unsloth_block_paused"] = state.get("_unsloth_block_mode")
            state["_unsloth_block_mode"] = _OFF
        elif not on and "_unsloth_block_paused" in state:
            mode = state.pop("_unsloth_block_paused")
            if mode is None:
                del state["_unsloth_block_mode"]
            else:
                state["_unsloth_block_mode"] = mode


def pin_compile_on_one_rank():
    """Pin False or backward guards fail; never pin True, as torch patches it to False while tracing patterns."""
    try:
        from torch.compiler import config
        entry = config._config["compile_on_one_rank"]
        if hasattr(entry, "env_value_force") and not config.compile_on_one_rank:
            entry.env_value_force = False
    except (AttributeError, ImportError, KeyError):
        pass  # older torch: no such option


def _in_distributed_session(state, layers):
    """Whether these layers already train under DDP / FSDP2 / DeepSpeed: a re-patch then keeps the earlier vote."""
    session = state["auto"]["ddp"]
    off = state["off"] is not None or state["auto"]["phase"] == "off"
    owner = session["owner"]() if session and not off else None
    return owner is not None and any(layer in session["members"] for layer in layers)


def _options_for(cls, layers):
    extra = shifted_rows_options([layer for layer in layers if type(layer) is cls])
    return {**_COMPILE_OPTIONS, **extra} if extra else _COMPILE_OPTIONS


def patch_block_compile(model):
    norm_sums_in_fixed_blocks()
    # The env fills only unstamped layers, so a re-patch keeps the stamp.
    forced = getattr(model, "_unsloth_forced_float32", None)
    env = os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1"
    layers = _layers(model)
    for layer, _ in layers:
        if forced is None:
            layer.__dict__.setdefault("_unsloth_forced_float32", env)
        else:
            layer.__dict__["_unsloth_forced_float32"] = bool(forced)
    forced = env if forced is None else forced
    if getattr(model, "_unsloth_load_env", None):
        from ._load_env import load_disables_compile
        if load_disables_compile(model):
            # Another model may have wrapped the class of these layers.
            for layer, _ in layers:
                layer.__dict__["_unsloth_block_mode"] = _OFF
            return []
    if (
        forced
        or not _enabled()
        or not torch.cuda.is_available()
        or not _torch_supported()
        or _zero3_partitioned()
    ):
        return []
    if int(os.environ.get("WORLD_SIZE") or 1) > 1:
        pin_compile_on_one_rank()
    ssm = os.environ.get("UNSLOTH_BLOCK_COMPILE_SSM", "0") == "1"
    compiled_layers = []
    gated = []
    for layer, legacy in layers:
        if type(layer).__name__ == "_PPPassThrough":
            continue
        if type(layer).__name__ in _SKIP:
            _count_layer(layer, "skipped", f"{type(layer).__name__} is not block compiled")
            continue
        if is_rocm_torch(torch) and _enters_cuda_stream(layer):
            cause = (
                f"{type(layer).__name__} is not block compiled on ROCm: its forward enters "
                "torch.cuda.stream, which crashes the compiled backward"
            )
            if cause not in gated:
                gated.append(cause)
                print(f"Unsloth: {cause}.")
            layer.__dict__["_unsloth_block_mode"] = _OFF
            _count_layer(layer, "skipped", cause)
            continue
        if (
            type(layer).__name__ in _SKIP_UNLESS_FORCED
            and os.environ.get("UNSLOTH_BLOCK_COMPILE") != "1"
        ):
            # UNSLOTH_BLOCK_COMPILE=1 still compiles it, for debugging only: the failure comes back.
            cause = (
                f"{type(layer).__name__} is not block compiled: its compiled recompute under gradient "
                "checkpointing saves tensors out of forward order (CheckpointError)"
            )
            if cause not in gated:
                gated.append(cause)
                print(f"Unsloth: {cause}.")
            # The class may already be wrapped by an earlier forced load.
            layer.__dict__["_unsloth_block_mode"] = _OFF
            _count_layer(layer, "skipped", cause)
            continue
        # Per layer, not class: NemotronHBlock holds both SSM and non-SSM layers.
        if not legacy and not ssm and _is_ssm_layer(layer):
            layer.__dict__["_unsloth_block_mode"] = _OFF
            _count_layer(layer, "skipped", "SSM layer (UNSLOTH_BLOCK_COMPILE_SSM=1 compiles it)")
            continue
        if _fetches_weights_inside(layer):
            layer.__dict__["_unsloth_block_mode"] = _OFF
            _count_layer(layer, "skipped", "compressed-tensors layer outside the card")
            continue
        compiled_layers.append(layer)
    classes = []
    for layer in compiled_layers:
        if type(layer) not in classes:
            classes.append(type(layer))
        try:
            layer.__dict__["_unsloth_block_moe_may_move"] = _experts_may_move(layer)
        except Exception:
            layer.__dict__["_unsloth_block_moe_may_move"] = True
    _set_block_peers(compiled_layers)
    if not classes:
        return []
    _install_router_capture_hooks(model)
    inner = {type(m) for layer in compiled_layers for m in layer.modules()}
    # Taken before the rebind replaces cls.forward: accelerate hooks hold the load-time forward.
    loaded = {cls: cls.forward for cls in classes}
    inner_loaded = {cls: getattr(cls, "forward", None) for cls in inner if cls not in loaded}
    for cls in inner:
        _rebind_class(cls)
    # dispatch_model also hooks submodules inside each block; their _old_forward may hold a replaced forward.
    for cls, before in inner_loaded.items():
        if before is not None and (
            getattr(cls, "forward", None) is not before or _REPLACED_FORWARDS.get(cls)
        ):
            _rebind_hooked_instances(model, cls, before)
    _flex_split_hook()
    _close_abandoned_contexts()
    _sdpa_alignment_without_guard()
    _gemma4_router_hook()
    _stable_parametrized_classes()
    if any(type(m).__name__ == "Linear4bit" for m in model.modules()):
        try:
            import bitsandbytes as bnb
            nf4, before = bnb.nn.Linear4bit, bnb.nn.Linear4bit.forward
        except Exception:
            nf4 = None
        _nf4_in_blocks()
        if nf4 is not None:
            _rebind_hooked_instances(model, nf4, before)
    _hooks_leave_packed_numbers(compiled_layers)
    _note_idle_hooks(compiled_layers)
    kinds, mixes = {}, {}
    for layer in compiled_layers:
        kinds.setdefault(type(layer), set()).add(_layer_kind(layer))
        # Dynamic 4-bit uploads keep some projections in 16-bit: each mix compiles its own graphs.
        mixes.setdefault(type(layer), set()).add(_guard_signature(layer))
    for cls, mix_set in mixes.items():
        _CLASS_KINDS[cls] = max(_CLASS_KINDS.get(cls, 1), len(mix_set))
    if not _ISOLATE_RECOMPILES:
        # Older torch: one global per-code-object limit. 2.13+ sets a limit per region in _wrap.
        _raise_cache_limit(max(len(k) for k in mixes.values()))
    _choose_gguf_shared_graph(compiled_layers, kinds)
    # Placement is decided at each layer's first call, so any class holding experts may split.
    may_split = {
        type(layer)
        for layer in compiled_layers
        if any(_experts_of(module) is not None for module in layer.modules())
    }
    _CLASS_MAY_SPLIT.update(may_split)
    # The wrap is per class: instances outside the decoder lists (T5 encoder) stay stock.
    found = {id(layer) for layer, _ in layers}
    for module in model.modules():
        if type(module) in classes and id(module) not in found:
            module.__dict__["_unsloth_block_mode"] = _OFF
    wrapped = []
    for cls in classes:
        if getattr(cls.forward, _MARK, False):
            # Wrapped by an earlier model: this model's hooks may still hold the forward from before.
            before = getattr(cls.forward, "_unsloth_block_before", None)
            if before is not None:
                _rebind_hooked_instances(model, cls, before)
            continue
        before = loaded[cls]
        options = _options_for(cls, compiled_layers)
        installed = _wrap(cls, options, len(mixes.get(cls, ())) or 1, may_split = cls in may_split)
        installed._unsloth_block_before = before
        wrapped.append(cls.__name__)
        _rebind_hooked_instances(model, cls, before)
    # FP8 layers need eager's casts; the class region already keeps them unless they were opted out.
    for layer in [] if _COMPILE_OPTIONS.get("emulate_precision_casts") else compiled_layers:
        if not any(m.__dict__.get("_unsloth_fp8_lora") is not None for m in layer.modules()):
            continue
        default = type(layer).forward
        precise = getattr(default, "_unsloth_fp8_block_forward", None)
        if precise is None:
            # FP8 dgrad amplifies elided BF16 rounding; other instances of this class keep their options.
            precise = _wrap(
                type(layer),
                {**_options_for(type(layer), compiled_layers), "emulate_precision_casts": True},
                len(mixes.get(type(layer), ())) or 1,
                install = False,
                may_split = type(layer) in may_split,
            )
            default._unsloth_fp8_block_forward = precise
        if getattr(layer.forward, "__func__", None) is not precise:
            layer.forward = types.MethodType(precise, layer)
            layer.__dict__.pop("_unsloth_block_checked", None)
            layer.__dict__.pop("_unsloth_block_packed_trials", None)
    if _COMPILE_OPTIONS.get("triton.cudagraphs") or (
        _CUDAGRAPH_MODE == "auto" and _auto_platform_reason() is None
    ):
        _watch_hidden_states(model)
    model.__dict__["_unsloth_block_compile_installed"] = True
    if _CUDAGRAPH_MODE == "auto":
        # New model decides; launch-bound first must not enable graphs; shape churn stays off.
        state = _CUDAGRAPH_STATE
        same_run = _in_distributed_session(state, compiled_layers)
        if state["off"] == "ddp":
            # DDP veto (voting 0) ends with its run; once its pool frees, a new model decides.
            _graphs_on_again()
        moe = any(map(_moe_layer, compiled_layers))
        if same_run:
            state["auto"].update(moe = moe, blocks = len(compiled_layers))
        else:
            state["auto"] = {**_new_auto_state(), "moe": moe, "blocks": len(compiled_layers)}
            state["plan"] = _new_shape_plan()
        # Blocks of an already wrapped class may reuse compiled code: keep the earlier model's compile estimate.
        earlier = max(_GRAPH_COSTS["compile"], _GRAPH_COSTS["earlier"])
        _GRAPH_COSTS.update(compile = 0.0, earlier = 0.0 if wrapped else earlier)
    if wrapped:
        print(f"Unsloth: compiling each transformer block as one region ({', '.join(wrapped)}).")
    return wrapped
