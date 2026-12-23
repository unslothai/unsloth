# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""torch 2.13 and 2.14: fall back when Triton cannot build its C helper (pytorch#196977, fixed in torch 2.15).

Those versions send an outer-product ``torch.bmm`` on a GPU, which every rotary embedding in transformers computes, to a
Triton kernel. Triton first builds a small C helper, so without a working compiler or Python.h every model died on its
first forward. torch 2.15 creates Triton's driver first and keeps the stock kernel if that fails; so does this.

Only the standard library at import: Unsloth Studio loads this file by path in processes that never import unsloth."""

import inspect
import logging
import os
import shutil
import sys
import sysconfig
import threading

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_DRIVER = {"ready": None, "log": logger}
_MARK = "_unsloth_driver_checked"


def _is_out_of_memory(exc):
    torch = sys.modules.get("torch")
    oom = getattr(torch, "OutOfMemoryError", None)
    return isinstance(exc, MemoryError) or (isinstance(oom, type) and isinstance(exc, oom))


def _what_is_missing(exc):
    cc = (os.environ.get("CC") or "").strip() or shutil.which("gcc") or shutil.which("clang")
    if sys.platform.startswith("linux"):
        if not cc or shutil.which(cc) is None:
            return "no C compiler was found; install gcc"
        include = sysconfig.get_paths().get("include") or ""
        if not os.path.isfile(os.path.join(include, "Python.h")):
            version = f"{sys.version_info[0]}.{sys.version_info[1]}"
            return f"Python.h is missing; install python{version}-dev (Fedora: python3-devel)"
        return f"the C compiler {cc} failed ({type(exc).__name__}); reinstall it"
    return f"{type(exc).__name__}: {str(exc)[:200]}"


def _driver_ready():
    """Whether a Triton kernel can start here. Asked once, when torch is about to start one, so it is no extra work."""
    ready = _DRIVER["ready"]
    if ready is not None:
        return ready
    with _LOCK:
        if _DRIVER["ready"] is None:
            try:
                from triton.runtime import driver
                driver.active
                _DRIVER["ready"] = True
            except Exception as exc:
                if _is_out_of_memory(exc):
                    raise
                _DRIVER["ready"] = False
                _DRIVER["log"].warning(
                    "Unsloth: Triton cannot build its C helper, so torch.bmm uses PyTorch's standard kernel "
                    "(same results): %s.",
                    _what_is_missing(exc),
                )
        return _DRIVER["ready"]


# What torch._dynamo.assume_constant_result sets. torch 2.13's router can be traced by torch.compile: the answer never
# changes, so the trace takes it as a constant instead of breaking the graph at the lock and guarding on the state.
_driver_ready._dynamo_marked_constant = True


def fix_torch_native_triton_fallback(log = None):
    """Give torch 2.13 / 2.14's Triton overrides the driver check of torch 2.15. True when it was needed and applied."""
    log = log or logger
    _DRIVER["log"] = log
    try:
        from torch._native import registry
    except Exception:
        return False
    try:
        if "try_initialize_runtime" in inspect.signature(registry.register_op_override).parameters:
            return False
        applied = False
        for (op_symbol, dispatch_key), graph in list(registry._graphs.items()):
            changed = False
            for node in graph:
                condition = getattr(node, "cond_fn", None)
                if (
                    node.dsl_name != "triton"
                    or node.unconditional_override
                    or not callable(condition)
                    or getattr(condition, _MARK, False)
                ):
                    continue

                def checked(
                    *args,
                    _condition = condition,
                    **kwargs,
                ):
                    return _condition(*args, **kwargs) and _driver_ready()

                setattr(checked, _MARK, True)
                node.cond_fn = checked
                changed = True
            if changed:
                registry._cleanup_and_reregister_graph(
                    op_symbol, dispatch_key, graph, filter_state = registry._filter_state
                )
                applied = True
        return applied
    except Exception as exc:
        log.debug("Unsloth: torch's native Triton overrides were left as they are: %r", exc)
        return False
