# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GGUF converted to INT8 at its load compiles for about 9 s the first time (FLUX.3 klein, RTX 3090). No user's load
does that: a child process compiles it on idle time, and until its compile bundle is stored the loads multiply in INT8
as they go (``diffusion_gguf_int8``). The child runs the same load, with two blocks of each kind left once the bundle's
key is taken, and renders two steps. A request kills it; what it had compiled stays in the caches on disk."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Optional

OWNER = "gguf_int8"
_SOURCES = (
    "diffusion_gguf_int8.py",
    "diffusion_gguf_int8_prepare.py",
    "diffusion_transformer_quant.py",
)
# The text encoder, the shortened model and the decode, beside the model that stays loaded.
_MIN_FREE_BYTES = 9 * 1024**3
_MIN_RAM_BYTES = 8 * 1024**3
_TIMEOUT_S = 240.0
_BLOCKS = 2
_FAILED: set = set()  # families whose child failed in this process
_CHILD = [False]  # this process is the child


def _store() -> Any:
    from .diffusion_probe_cache import Namespace
    return Namespace("gguf_int8_load", _SOURCES)


def ready(family: Any, target: Any) -> bool:
    """The compile bundle of this family's converted load is on disk, built with this PyTorch, driver and card."""
    if _CHILD[0]:
        return True
    from . import diffusion_compile_cache as compile_cache
    from .diffusion_gguf_w8a8 import _card_index

    try:
        entry = _store().get(f"cuda:{_card_index(target)}", str(family.name))
        return (
            isinstance(entry, dict)
            and entry.get("env") == compile_cache.environment_fingerprint()
            and (
                compile_cache.cache_root() / str(entry.get("key")) / compile_cache._MANIFEST_NAME
            ).is_file()
        )
    except Exception:  # noqa: BLE001 - unknown: not ready
        return False


def _room(index: int) -> bool:
    import psutil

    import torch

    from .diffusion_memory import user_budget_reserve_bytes

    free, total = torch.cuda.mem_get_info(index)
    return (
        free - user_budget_reserve_bytes(index, total) >= _MIN_FREE_BYTES
        and psutil.virtual_memory().available >= _MIN_RAM_BYTES
    )


def build(call: tuple, family: Any, target: Any, stopped: Callable[[], bool], logger: Any) -> bool:
    """Runs the child until it is through or a request comes. False: stopped, try again at the next idle time."""
    from . import diffusion_vae_prebuild as children
    from .diffusion_gguf_w8a8 import _card_index

    name, index = str(family.name), _card_index(target)
    if name in _FAILED or ready(family, target) or not _room(index):
        return True
    args, kwargs = call
    job = {
        "name": f"{name} as INT8",
        "owner": OWNER,
        "device": index,
        "family": name,
        "args": args,
        "kwargs": {
            **{k: v for k, v in kwargs.items() if k not in ("hf_token", "_gguf_as_stored")},
            "local_files_only": True,
        },
    }
    over, code, start = threading.Event(), [None], time.perf_counter()

    def on_exit(exitcode: Any) -> None:
        code[0] = exitcode
        over.set()

    if not children._spawn(job, logger, (__name__, "_child_entry"), _TIMEOUT_S, on_exit):
        return True
    while not over.wait(0.1):
        if stopped():
            children.cancel_all(OWNER)
            over.wait(10)
            if logger is not None:
                logger.info(
                    "diffusion.gguf_int8: compiling %s ahead gave way to a request after %.1f s",
                    name,
                    time.perf_counter() - start,
                )
            return False
    if not ready(family, target):
        _FAILED.add(name)
        if logger is not None:
            logger.info(
                "diffusion.gguf_int8: %s was not compiled ahead (exit %s); it multiplies in INT8 as it goes",
                name,
                code[0],
            )
    elif logger is not None:
        logger.info(
            "diffusion.gguf_int8: %s compiled ahead on idle time in %.1f s; its next load is converted to INT8",
            name,
            time.perf_counter() - start,
        )
    return True


def shorten(transformer: Any) -> int:
    """Leaves ``_BLOCKS`` blocks in each list of repeated blocks: every block of a list compiles to the same graphs."""
    import torch

    kinds, cut = set(getattr(transformer, "_repeated_blocks", ()) or ()), 0
    for module in list(transformer.modules()):
        if (
            isinstance(module, torch.nn.ModuleList)
            and len(module) > _BLOCKS
            and all(type(m).__name__ in kinds for m in module)
        ):
            cut += len(module) - _BLOCKS
            del module[_BLOCKS:]
    return cut


def _child_entry(job: dict) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"  # every file is on disk: the parent loaded them
    import torch

    from utils import hardware

    from . import diffusion
    from . import diffusion_compile_cache as compile_cache

    _CHILD[0] = True
    torch.cuda.set_device(job["device"])
    # planned like the later load: on a card that holds nothing else
    total = int(torch.cuda.mem_get_info(job["device"])[1])
    hardware.trusted_mem_get_info = lambda *_a, **_k: (int(total * 0.97), total)
    begin, seen = compile_cache.begin, []

    def begin_then_shorten(**kwargs: Any) -> Any:
        ctx = begin(**kwargs)
        if ctx is not None and kwargs.get("transformer") is not None:
            seen.append(ctx)
            shorten(kwargs["transformer"])
            torch.cuda.empty_cache()
        return ctx

    compile_cache.begin = begin_then_shorten
    backend = diffusion.DiffusionBackend()
    backend.load_pipeline(*job["args"], **job["kwargs"])
    if not seen or not backend.status().get("gguf_int8"):
        raise RuntimeError("the load did not convert the GGUF")
    _steps, guidance = backend._idle_race_defaults(backend._state)
    # two prompt lengths: a dynamic compile adds graphs for the second one it meets
    for prompt in (
        "a wooden chair in an empty room",
        "a green valley with a river and a small house",
    ):
        backend.generate(prompt = prompt, width = 1024, height = 1024, steps = 2, guidance = guidance, seed = 0)
    compile_cache.wait_for_saves(60.0)
    ctx = seen[-1]
    if not ctx.manifest_path.is_file():
        raise RuntimeError("no compile bundle was stored")
    note(job["family"], job["device"], ctx)


def note(family: str, index: int, ctx: Any) -> None:
    _store().put(f"cuda:{int(index)}", family, {"key": ctx.key, "env": ctx.env_fp})
