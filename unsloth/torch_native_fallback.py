# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""torch 2.13 and 2.14: fall back when Triton cannot build its C helper (pytorch#196977, fixed in torch 2.15).

They send an outer-product ``torch.bmm`` on a GPU (every rotary embedding) to a Triton kernel with no fallback.
Standard library only at import: Studio loads this file by path in processes that never import unsloth."""

import inspect
import logging
import os
import shutil
import subprocess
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
    if sys.platform.startswith("linux"):
        cc = os.environ.get("CC")
        if cc is not None and shutil.which(cc) is None:
            return f"CC={cc!r} is not a program that can run; unset CC or set it to gcc"
        cc = cc or shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            return "no C compiler was found; install gcc"
        include = sysconfig.get_paths().get("include") or ""
        if not os.path.isfile(os.path.join(include, "Python.h")):
            version = f"{sys.version_info[0]}.{sys.version_info[1]}"
            return f"Python.h is missing; install python{version}-dev (Fedora: python3-devel)"
        if isinstance(exc, subprocess.CalledProcessError):
            return f"the C compiler {cc} failed; reinstall it"
    return f"{type(exc).__name__}: {str(exc)[:200]}"


def _driver_ready():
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


# = torch._dynamo.assume_constant_result: torch 2.13 traces the router and would break the graph at the lock.
_driver_ready._dynamo_marked_constant = True


def fix_torch_native_triton_fallback(log = None):
    """Add torch 2.15's driver check to torch 2.13 / 2.14's Triton overrides. True when applied."""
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
