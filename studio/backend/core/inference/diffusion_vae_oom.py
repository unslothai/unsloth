# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""VAE decode OOM recovery; never shrinks tiles (seams). UNSLOTH_VAE_OOM_RETRY=0 disables."""

from __future__ import annotations

import functools
import gc
import os
import time
import weakref
from typing import Any, Callable, Optional

from . import decode_layers
from . import diffusion_vae_rows as vae_rows
from .diffusion_decode_segments import expandable_decode
from .diffusion_compiling import is_compiling as _thread_compiling
from .stop_pacing import StopRequested

OOM_RETRY_ENV = "UNSLOTH_VAE_OOM_RETRY"
HOST_MARGIN_MIB = 2048
BATCH_RETRY_MIB = 256
_SESSION_ATTR = "_unsloth_vae_oom_session"
_PIPE_ATTR = "_unsloth_vae_oom_pipe"


def oom_retry_disabled() -> bool:
    return os.environ.get(OOM_RETRY_ENV, "").strip().lower() in ("0", "false", "no", "off")


def _is_oom_one(exc: BaseException) -> bool:
    if any(cls.__name__ in ("OutOfMemoryError", "OutOfMemoryError_") for cls in type(exc).__mro__):
        return True
    text = str(exc).lower()
    return isinstance(exc, RuntimeError) and (
        "out of memory" in text or "tried to allocate" in text
    )


def is_oom(exc: BaseException) -> bool:
    """Walks causes and group members: torch.compile and parallel decodes can wrap an OOM."""
    seen: set = set()
    pending: list = [exc]
    while pending and len(seen) < 32:
        cur = pending.pop(0)
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if _is_oom_one(cur):
            return True
        members = getattr(cur, "exceptions", None)
        if isinstance(members, (tuple, list)):
            pending.extend(m for m in members if isinstance(m, BaseException))
        pending.extend((cur.__cause__, cur.__context__))
    return False


def tile_attrs(vae: Any) -> dict:
    out = {}
    for axis in ("size", "height", "width"):
        for kind in (
            "tile_sample_min",
            "tile_latent_min",
            "tile_sample_stride",
            "tile_sample_min_overlap",
        ):
            name = f"{kind}_{axis}"
            value = vae.__dict__.get(name, getattr(type(vae), name, None))
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                out[name] = value
    return out


def _empty_cache(device: Any) -> None:
    try:
        import torch
        kind = getattr(device, "type", None)
        if kind == "cuda":
            torch.cuda.empty_cache()
        elif kind == "mps":
            # Queued work pins Metal buffers, which empty_cache cannot free: drain the queue first.
            from .diffusion_device import mps_synchronize
            try:
                mps_synchronize()
            except Exception:  # noqa: BLE001 - the drain allocates and can OOM itself: still flush the cache
                pass
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _clear_causal_cache(vae: Any) -> None:
    try:
        clear = getattr(vae, "clear_cache", None)
        if callable(clear):
            clear()
    except Exception:  # noqa: BLE001
        pass


def _release_cache(z: Any, vae: Any = None) -> None:
    _clear_causal_cache(vae)
    gc.collect()
    _empty_cache(getattr(z, "device", None))


def drop_tracebacks(exc: Optional[BaseException]) -> Optional[BaseException]:
    """Every keeper of an exception calls this first: clearing its chain's tracebacks unpins frames and tensors."""
    seen: set = set()
    todo = [exc]
    while todo:
        e = todo.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        e.__traceback__ = None
        todo += [e.__cause__, e.__context__]
        for sub in getattr(e, "exceptions", ()) or ():
            todo.append(sub)
    return exc


def clear_partial_decode(vae: Any, z: Any = None) -> None:
    """Call before retrying a partly failed decode: drops the causal feature cache and frees blocks."""
    _release_cache(z, vae)


def _compiling() -> bool:
    try:
        return _thread_compiling()
    except Exception:  # noqa: BLE001
        return False


def _outer_gate_owns_untiled(vae: Any) -> bool:
    """Untiled gate retries tiled itself; ROCm bf16 wrappers expose it only via __wrapped__."""
    fn = vae.__dict__.get("decode")
    for _ in range(8):
        if fn is None:
            return False
        if getattr(fn, "_unsloth_untiled_decode", False):
            return True
        fn = decode_layers.next_layer(fn)
    return False


def _module_tensors(module: Any) -> list:
    return [*module.parameters(), *module.buffers()]


def _group_hooked(module: Any) -> bool:
    hooks = getattr(getattr(module, "_diffusers_hook", None), "hooks", None) or {}
    return any("group_offloading" in str(name) for name in hooks)


def _hooked(module: Any) -> bool:
    for m in module.modules():
        if getattr(m, "_hf_hook", None) is not None:
            return True
        hooks = getattr(getattr(m, "_diffusers_hook", None), "hooks", None) or {}
        if any("group_offloading" in str(name) for name in hooks):
            return True
    return False


def _whole_on(module: Any, device: Any) -> bool:
    tensors = _module_tensors(module)
    return bool(tensors) and all(t.device == device for t in tensors)


def _same_card(a: Any, b: Any) -> bool:
    """Unreadable devices count as the same card; index-less cuda is the current card."""
    try:
        import torch
        da, db = torch.device(a), torch.device(b)
    except Exception:  # noqa: BLE001
        return True
    if da.type != db.type:
        return False
    if da.index == db.index:
        return True
    if da.index is not None and db.index is not None:
        return False
    try:
        current = int(torch.cuda.current_device()) if da.type == "cuda" else 0
    except Exception:  # noqa: BLE001
        return True
    return (current if da.index is None else da.index) == (
        current if db.index is None else db.index
    )


def _graph_on(handle: Any, device: Any) -> bool:
    """An unknown card counts as on the device."""
    cards = {
        c
        for h in (
            handle,
            getattr(handle, "fallback_handle", None),
            *(getattr(handle, "graphs", None) or ()),
        )
        if h is not None
        for c in (getattr(h, "_unsloth_capture_device", None),)
        if isinstance(c, int)
    }
    if cards:
        return any(_same_card(f"cuda:{c}", device) for c in cards)
    module = getattr(handle, "module", None)
    try:
        cuda = {t.device for t in _module_tensors(module) if t.device.type == "cuda"}
    except Exception:  # noqa: BLE001
        cuda = set()
    if cuda:
        return any(_same_card(d, device) for d in cuda)
    return True


def _nbytes(module: Any) -> int:
    seen: set = set()
    total = 0
    for t in _module_tensors(module):
        if id(t) in seen:
            continue
        seen.add(id(t))
        total += int(t.numel()) * int(t.element_size())
    return total


def _host_free_mib(keep_mib: int = 0) -> Optional[int]:
    try:
        from .diffusion_memory import _allocatable_host_memory_mib
        return _allocatable_host_memory_mib(keep_mib)
    except Exception:  # noqa: BLE001
        return None


def _holds_torchao(module: Any) -> bool:
    try:
        from .diffusion_memory import _holds_torchao_weights
        return bool(_holds_torchao_weights(module))
    except Exception:  # noqa: BLE001
        return False


def _return_to(module: Any, device: Any) -> None:
    try:
        module.to(device)
    except Exception:  # noqa: BLE001 - a weight Module.to cannot move: tensor by tensor, as the offload path does
        from .diffusion_memory import _return_module_tensors
        _return_module_tensors(module, device)


def _to_host(module: Any) -> None:
    module.to("cpu")


def _placement(module: Any, device: Any) -> str:
    """Plain/torchao_resident (whole, no hooks), groups (resident offload), or managed (hooks)."""
    if getattr(module, "_unsloth_resident_room", None):
        return "groups"
    if _hooked(module):
        return "managed"
    if not _whole_on(module, device):
        return "managed"
    return "torchao_resident" if _holds_torchao(module) else "plain"


def _call_restore(restore: Callable) -> None:
    try:
        restore(strict = True)
    except TypeError as exc:
        if "strict" not in str(exc):
            raise
        restore()


_DEFERRED_ATTR = "_unsloth_vae_oom_deferred"
_RECORD_ATTR = "_unsloth_vae_oom_record"


class DeferredReturn:
    """Retries pending undos before the module runs; execution_device keeps the pipeline resolving the card."""

    no_grad = False

    def __init__(self, module: Any, device: Any, required: Any) -> None:
        self.module_ref = weakref.ref(module)
        self.execution_device = device
        self.required_checks: list = [required]
        self.pending: list = []
        self.handle = module.register_forward_pre_hook(self._pre_hook)
        self.owns_hf_hook = "_hf_hook" not in module.__dict__
        if self.owns_hf_hook:
            module._hf_hook = self
        module.__dict__[_DEFERRED_ATTR] = self

    def init_hook(self, module: Any) -> Any:
        return module

    def pre_forward(self, module: Any, *args: Any, **kwargs: Any) -> tuple:
        self.attempt()
        return args, kwargs

    def post_forward(self, module: Any, output: Any) -> Any:
        return output

    def detach_hook(self, module: Any) -> Any:
        return module

    def _pre_hook(self, module: Any, args: Any) -> None:
        self.attempt()

    @property
    def required(self) -> bool:
        """Whether the module cannot run where it is, checked on each read; a later settle can make it optional."""
        for check in self.required_checks:
            try:
                if check() if callable(check) else check:
                    return True
            except Exception:  # noqa: BLE001 - its state cannot be read: treat it as not runnable
                return True
        return False

    def add(self, label: str, undo: Callable[[], None]) -> None:
        self.pending.append((label, undo))

    def attempt(self) -> bool:
        while self.pending:
            label, undo = self.pending[0]
            try:
                undo()
            except Exception as exc:  # noqa: BLE001
                if not self.required:
                    return False
                # Keep 'out of memory' in the message for OOM handlers.
                module = self.module_ref()
                raise RuntimeError(
                    f"{type(module).__name__} ({label.split(':', 1)[-1]}) is still on the host after a VAE decode "
                    f"ran out of memory and cannot return to {self.execution_device}: "
                    + (
                        "out of memory; free GPU memory and retry"
                        if is_oom(exc)
                        else f"{type(exc).__name__}: {exc}"
                    )
                ) from exc
            self.pending.pop(0)
        self.detach()
        return True

    def detach(self) -> None:
        module = self.module_ref()
        try:
            self.handle.remove()
        except Exception:  # noqa: BLE001
            pass
        if module is None:
            return
        if self.owns_hf_hook and module.__dict__.get("_hf_hook") is self:
            del module.__dict__["_hf_hook"]
        if module.__dict__.get(_DEFERRED_ATTR) is self:
            del module.__dict__[_DEFERRED_ATTR]


def _defer(
    module: Any, device: Any, label: str, undo: Callable[[], None], required: Any, owner: Any
) -> None:
    deferred = module.__dict__.get(_DEFERRED_ATTR)
    if deferred is None:
        deferred = DeferredReturn(module, device, required)
    else:
        deferred.required_checks.append(required)
    deferred.add(label, undo)
    if owner is not None:
        record = owner.__dict__.setdefault(_RECORD_ATTR, {})
        refs = record.setdefault("deferred", [])
        if not any(r() is module for r in refs):
            refs.append(weakref.ref(module))


_FAULT: Optional[Callable[[str], None]] = None


def _fault(point: str) -> None:
    if _FAULT is not None:
        _FAULT(point)


class Change:
    """If undo fails, settle leaves a consistent working state and defer schedules the retry."""

    def __init__(self, label: str, undo: Callable[[], None], settle: Callable[[], None] = lambda: None,
                 defer: Optional[Callable[[Callable[[], None], BaseException], None]] = None,) -> None:  # fmt: skip
        self.label = label
        self.undo = undo
        self.settle = settle
        self.defer = defer

    def retry(self) -> None:
        try:
            _fault(self.label + ":undo")
            self.undo()
        except Exception:
            _fault(self.label + ":settle")
            self.settle()
            raise


class DecodeSession:
    """A Change leaves the record only once undone, or settled with a deferred way back."""

    def __init__(
        self,
        vae: Any,
        device: Any,
        logger: Any = None,
    ) -> None:
        self.vae = vae
        self.device = device
        self.logger = logger
        self.freed = False
        self.vae_offloaded = False
        self.log: list = []

    @property
    def moved(self) -> list:
        return [c.label.split(":", 1)[1] for c in self.log if c.label.startswith("moved:")]

    def _note(self, msg: str, *args: Any) -> None:
        if self.logger is not None:
            self.logger.warning(msg, *args)

    def apply(self, do: Callable[[], None], change: Change) -> bool:
        """A do that fails, possibly part way, is rolled back at once."""
        try:
            _fault(change.label + ":do")
            do()
        except Exception as exc:  # noqa: BLE001
            self._note("diffusion.vae_oom: %s failed (%s); rolled back", change.label, exc)
            self.rollback(change)
            return False
        self.log.append(change)
        return True

    def rollback(self, change: Change) -> bool:
        try:
            _fault(change.label + ":undo")
            change.undo()
            return True
        except Exception as exc:  # noqa: BLE001
            try:
                _fault(change.label + ":settle")
                change.settle()
            except Exception as exc2:  # noqa: BLE001 - the deferred return below retries from wherever it is
                self._note("diffusion.vae_oom: settling %s failed (%s)", change.label, exc2)
            if change.defer is not None:
                try:
                    change.defer(change.retry, exc)
                except Exception as exc3:  # noqa: BLE001
                    self._note("diffusion.vae_oom: deferring %s failed (%s)", change.label, exc3)
            return False

    def restore(self) -> None:
        while self.log:
            self.rollback(self.log.pop())
        self.vae_offloaded = False

    def return_vae(self) -> bool:
        if self.vae_offloaded and self.log and self.log[-1].label == "vae_offload":
            self.rollback(self.log.pop())
            self.vae_offloaded = False
        return _whole_on(self.vae, self.device) and not any(map(_group_hooked, self.vae.modules()))

    def free_others(self, pipe: Any) -> int:
        if getattr(self.device, "type", None) == "mps" and not self.freed:
            # Unified memory: moving weights to the host frees nothing, but a video GGUF's kept dense weights do.
            from .diffusion_gguf_dense_cache import release_kept
            self.freed = True
            return int(release_kept("the video decode ran out of memory") > 0)
        if self.freed or pipe is None or getattr(self.device, "type", None) != "cuda":
            return 0
        from .rocm_card_room import ram_is_limited

        if ram_is_limited():
            return 0  # the weights would take the RAM that the limit keeps free
        self.freed = True
        released = 0
        # Captured graphs pin their pool and the weights' addresses: drop them before any weight moves.
        graphs = tuple(
            h
            for h in (getattr(pipe, "_unsloth_cuda_graphs", ()) or ())
            if _graph_on(h, self.device)
        )
        if graphs:

            def reset() -> None:
                from . import diffusion_cuda_graph

                # strict: a handle that failed to reset aborts before any weight moves.
                diffusion_cuda_graph.reset_all(graphs, strict = True)

            if not self.apply(reset, Change("graphs_reset", lambda: None)):
                return 0
            released += 1
        self._hook_torchao_resident(pipe)
        released += self._release_groups(pipe)
        released += self._move_components(pipe)
        if self.moved:
            self._note(
                "diffusion.vae_oom: moved %s to the host for the decode", ", ".join(self.moved)
            )
        return released

    def _hook_torchao_resident(self, pipe: Any) -> bool:
        """Module.to breaks torchao weights: hook blocks as for an oversized request; the hooks stay afterwards."""
        transformer = getattr(pipe, "transformer", None)
        if transformer is None or _placement(transformer, self.device) != "torchao_resident":
            return False
        from . import diffusion_memory

        hooked: list = []
        torch_hooks = diffusion_memory.module_forward_hook_ids(transformer)
        device, logger = self.device, self.logger

        def do() -> None:
            hooked.append(bool(diffusion_memory.hook_resident_denoiser(pipe, device, logger)))

        def undo() -> None:
            # Installed hooks stay; without them a split transformer returns whole.
            if not (hooked and hooked[0]):
                diffusion_memory.return_torchao_denoiser(pipe, device, logger, torch_hooks)

        def settle() -> None:
            # It cannot come back whole: stream it under block offload hooks so it still runs.
            if not _group_hooked(transformer) and not diffusion_memory.hook_resident_denoiser(
                pipe, device, logger, resident = False
            ):
                raise RuntimeError("the transformer could not be streamed under offload hooks")

        def defer(retry: Callable[[], None], exc: BaseException) -> None:
            # Required until it streams under offload hooks: split with no hooks it cannot run.
            _defer(transformer, device, "torchao_hooks:transformer", retry, lambda: not _group_hooked(transformer),
                   self.vae)  # fmt: skip

        if not self.apply(do, Change("torchao_hooks", undo, settle, defer)):
            return False
        return bool(hooked and hooked[0])

    def _release_groups(self, pipe: Any) -> int:
        """Resident offload groups stream again, text encoders first, then the denoiser's blocks."""
        from . import diffusion_memory

        got: list = []
        resident = [
            m for m in (getattr(pipe, "components", {}) or {}).values() if getattr(m, "_unsloth_resident_room", None)
        ]  # fmt: skip
        # Only groups on the VAE's card free memory for its decode.
        local = [
            m for m in resident if _same_card(getattr(m, "_unsloth_resident_device", None) or self.device, self.device)
        ]  # fmt: skip
        anchor = local[0] if local else None
        if anchor is None:
            return 0
        on_card = {} if len(local) == len(resident) else {"device": self.device}

        def do() -> None:
            restore = diffusion_memory.release_resident_groups(
                pipe, 1 << 30, self.logger, reason = "a VAE decode that ran out of memory", **on_card
            )
            if restore is not None:
                got.append(restore)

        def undo() -> None:
            while got:
                # An incomplete re-pin raises, so the restore is kept until every group is resident again.
                _call_restore(got[-1])
                got.pop()

        def settle() -> None:
            restore = diffusion_memory.release_resident_groups(
                pipe, 1 << 30, self.logger, reason = "a failed re-pin", **on_card
            )
            if restore is not None:
                got.append(restore)

        def defer(retry: Callable[[], None], exc: BaseException) -> None:
            # Optional only while every group keeps its hooks: a resident / streamed mix still runs.
            _defer(
                anchor,
                self.device,
                "resident_groups",
                retry,
                lambda: not _groups_hooked(pipe),
                self.vae,
            )

        change = Change("resident_groups", undo, settle, defer)
        if not self.apply(do, change):
            return 0
        if not got:
            self.log.remove(change)
            return 0
        return 1

    def _move_components(self, pipe: Any) -> int:
        import torch

        candidates = []
        for name, comp in (getattr(pipe, "components", {}) or {}).items():
            if comp is self.vae or not isinstance(comp, torch.nn.Module):
                continue
            if _placement(comp, self.device) != "plain":
                continue
            candidates.append((_nbytes(comp), name, comp))
        candidates.sort(key = lambda c: -c[0])
        host = _host_free_mib()
        released = 0
        for size, name, comp in candidates:
            mib = size >> 20
            if host is not None and mib + HOST_MARGIN_MIB > host:
                self._note(
                    "diffusion.vae_oom: %s (%d MiB) stays on the card: host RAM is short", name, mib
                )
                continue
            if self.apply(lambda comp = comp: _to_host(comp), self._component_change(name, comp)):
                released += 1
                if host is not None:
                    host -= mib
        return released

    def _component_change(self, name: str, comp: Any) -> Change:
        device = self.device

        def settle() -> None:
            _to_host(comp)
            _empty_cache(device)

        def defer(retry: Callable[[], None], exc: BaseException) -> None:
            self._note(
                "diffusion.vae_oom: %s could not return to the card after the decode (%s); it returns before its "
                "next forward", name, exc,
            )  # fmt: skip
            _defer(comp, device, f"moved:{name}", retry, True, self.vae)

        return Change(f"moved:{name}", lambda: _return_to(comp, device), settle, defer)

    def offload_vae(self) -> bool:
        if self.vae_offloaded or getattr(self.device, "type", None) != "cuda" or _hooked(self.vae):
            return False
        vae, device = self.vae, self.device
        host, mib = _host_free_mib(), _nbytes(vae) >> 20
        if host is not None and mib + HOST_MARGIN_MIB > host:
            # the streamed copy lives in host RAM: never trade a decode OOM for a host OOM
            self._note(
                "diffusion.vae_oom: %s (%d MiB) stays on the card: host RAM is short",
                type(vae).__name__,
                mib,
            )
            return False

        settled: list = []

        def settle() -> None:
            settled.clear()
            _park_vae(vae, device)
            settled.append(True)

        def defer(retry: Callable[[], None], exc: BaseException) -> None:
            # Optional only when the VAE streams whole from the host; a split VAE must be repaired before decoding.
            streams = bool(settled) and _vae_streams(vae)
            settled.clear()
            self._note("diffusion.vae_oom: %s %s (%s); it returns at its next decode", type(vae).__name__,
                       "stays streamed from the host" if streams else "is split between host and card", exc)  # fmt: skip
            _defer(vae, device, "vae_offload", retry, lambda: not _vae_streams(vae), vae)

        change = Change("vae_offload", lambda: _remove_vae_offload(vae, device), settle, defer)
        if not self.apply(lambda: _apply_vae_offload(vae, device), change):
            return False
        self.vae_offloaded = True
        self._note(
            "diffusion.vae_oom: %s weights stream from the host for this decode", type(vae).__name__
        )
        return True


def _apply_vae_offload(vae: Any, device: Any) -> None:
    import torch
    from diffusers.hooks import apply_group_offloading
    apply_group_offloading(
        vae, onload_device = device, offload_device = torch.device("cpu"), offload_type = "leaf_level"
    )


def _remove_vae_offload(vae: Any, device: Any) -> None:
    from .diffusion_memory import _remove_group_offload_hooks
    _remove_group_offload_hooks(vae)
    _return_to(vae, device)


def _groups_hooked(pipe: Any) -> bool:
    comps = [
        m
        for m in (getattr(pipe, "components", {}) or {}).values()
        if getattr(m, "_unsloth_resident_room", None)
    ]
    return all(_group_hooked(m) for m in comps)


def _whole_on_host(module: Any) -> bool:
    tensors = [*module.parameters(), *module.buffers()]
    return all(getattr(t.device, "type", None) == "cpu" for t in tensors)


def _vae_hooked(vae: Any) -> bool:
    return _group_hooked(vae)


def _vae_streams(vae: Any) -> bool:
    return _vae_hooked(vae) and _whole_on_host(vae)


def _park_vae(vae: Any, device: Any) -> None:
    from .diffusion_memory import _remove_group_offload_hooks

    _remove_group_offload_hooks(vae)
    _to_host(vae)
    _empty_cache(device)
    _apply_vae_offload(vae, device)


def _undo_vae_offload(vae: Any, device: Any) -> None:
    try:
        _remove_vae_offload(vae, device)
    except Exception:
        _park_vae(vae, device)
        raise


def settle_deferred(module: Any, strict: bool = False) -> bool:
    """True once none are pending; strict raises when a required repair fails."""
    deferred = getattr(module, "__dict__", {}).get(_DEFERRED_ATTR)
    if deferred is None:
        return True
    try:
        return deferred.attempt()
    except Exception:  # noqa: BLE001 - still out of memory: the deferred return stays
        if strict:
            raise
        return False


def _pipe_of(vae: Any) -> Any:
    ref = vae.__dict__.get(_PIPE_ATTR)
    return ref() if callable(ref) else None


def _device_of(z: Any) -> Any:
    return getattr(z, "device", None)


def releasable_mib(vae: Any, device: Any) -> float:
    pipe = _pipe_of(vae)
    if pipe is None or getattr(device, "type", None) != "cuda":
        return 0.0
    import torch

    total = 0
    for comp in (getattr(pipe, "components", {}) or {}).values():
        if (
            comp is not vae
            and isinstance(comp, torch.nn.Module)
            and _placement(comp, device) == "plain"
        ):
            total += _nbytes(comp)
    return total / 2**20


def free_first(vae: Any, z: Any = None) -> bool:
    """Call before a cheaper OOM fallback: True if it freed anything, so the caller retries first."""
    holder = getattr(vae, "__dict__", {}).get(_SESSION_ATTR)
    if holder is None or oom_retry_disabled() or _compiling():
        return False
    session = holder.get("session")
    if session is None:
        session = holder["session"] = DecodeSession(
            vae, _device_of(z), vae.__dict__.get("_unsloth_vae_oom_logger")
        )
    if session.freed:
        return False
    _release_cache(z, vae)
    freed = bool(session.free_others(_pipe_of(vae)))
    stats = vae.__dict__.get("_unsloth_vae_oom_stats")
    if isinstance(stats, dict):
        stats["freed_first"] = stats.get("freed_first", 0) + int(freed)
    return freed


_STRIPS = "strips"


def _one_tile(vae: Any, z: Any) -> bool:
    """The latent fits one tile, so the tiled decode is the whole decode there."""
    try:
        from . import diffusion_vae_strips as strips
        from .diffusion_vae_tiling import stock_tiles

        tile = (stock_tiles(vae) or (0, 0))[0]
        return z.dim() == 4 and max(z.shape[-2:]) <= tile and strips.full_map_ok(vae)
    except Exception:  # noqa: BLE001 - not a VAE the strips know
        return False


def _strip_decode(vae: Any, z: Any, args: tuple, kwargs: dict) -> Any:
    from .diffusion_vae_tiling import full_map_decode

    return_dict = args[0] if args else kwargs.get("return_dict", True)
    out = full_map_decode(vae, z, return_dict)
    if out is None and free_first(vae, z):
        out = full_map_decode(vae, z, return_dict)
    if out is None:
        raise RuntimeError("out of memory: the row strips do not fit either")
    return out


def _ladder_steps(
    tiled_now: bool,
    can_tile: bool,
    eager_rung: bool = False,
    one_tile: bool = False,
) -> list:
    """Rungs in order; row strips come last because they round differently."""
    steps: list = [("freed", tiled_now, False, False)]
    if eager_rung:
        steps.append(("eager", tiled_now, False, True))
    if can_tile and not tiled_now:
        steps.append(("tiled", True, False, eager_rung))
    steps.append(("offload", tiled_now or can_tile, True, eager_rung))
    if one_tile:
        steps.append((_STRIPS, tiled_now, False, eager_rung))
    return steps


_STEP_TEXT = {"room": "on the whole card", "freed": "with the rest of the pipeline off the card", "eager": "on the eager path",
              "tiled": "tiled at stock tile sizes", "strips": "in row strips", "offload": "with the VAE weights streamed from the host"}  # fmt: skip


def _climb(vae: Any, session: "DecodeSession", steps: list, attempt: Callable, stats: dict, z: Any,
           logger: Any) -> tuple:  # fmt: skip
    from .rocm_card_room import give_up

    if steps and give_up(getattr(z, "device", None)):
        steps = [("room", steps[0][1], False, False), *steps]
    for name, tiled, offload_vae, eager in steps:
        _release_cache(z, vae)
        if name == "freed":
            t0 = time.perf_counter()
            freed = session.free_others(_pipe_of(vae))
            stats["free_s"] = round(time.perf_counter() - t0, 3)
            if not freed:
                continue  # nothing (more) was freed: the same decode would fail the same way
        elif offload_vae and not session.offload_vae():
            continue
        elif name == _STRIPS and not session.return_vae():
            continue
        if logger is not None:
            logger.warning("diffusion.vae_oom: %s decode ran out of memory; retrying %s", type(vae).__name__,
                           _STEP_TEXT[name])  # fmt: skip
        stats[f"{name}_retry"] = stats.get(f"{name}_retry", 0) + 1
        failed = False
        try:
            out = attempt(tiled, eager, name)
        except StopRequested:
            raise
        except Exception as exc:  # noqa: BLE001
            if not is_oom(exc) and not offload_vae:
                raise
            if not is_oom(exc) and logger is not None:
                logger.warning(
                    "diffusion.vae_oom: streamed %s decode failed (%s)", type(vae).__name__, exc
                )
            drop_tracebacks(exc)
            failed = True
        if not failed:
            return True, out, name
        stats["oom"] = stats.get("oom", 0) + 1
    return False, None, None


def _join_rows(parts: list) -> Any:
    import torch

    first = parts[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(parts)
    if isinstance(first, tuple):
        return (torch.cat([part[0] for part in parts]),)
    return type(first)(sample = torch.cat([part.sample for part in parts]))


class _BatchSplit:
    def __init__(self, vae: Any, stats: dict, logger: Any) -> None:
        self.vae, self.stats, self.logger = vae, stats, logger
        # (batch shape, pipeline ref, MiB free when it did not fit whole); dropped when any of them changes
        self.memo: Optional[tuple] = None

    def _free_mib(self, z: Any) -> Optional[float]:
        try:
            from .diffusion_vae_tiling import _free_mib
            return _free_mib(self.vae, z)[0]
        except Exception:  # noqa: BLE001
            return None

    def remembers(self, z: Any) -> bool:
        if self.memo is None:
            return False
        shape, pipe, floor = self.memo
        now = tuple(getattr(z, "shape", ()))
        if now[1:] != shape[1:] or pipe is not self.vae.__dict__.get(_PIPE_ATTR):
            self.memo = None
        elif now == shape:
            free = self._free_mib(z)
            if free is None or free > floor + BATCH_RETRY_MIB:
                self.memo = None
        return self.memo is not None and now == shape

    def decode(
        self,
        inner: Callable,
        z: Any,
        args: tuple,
        kwargs: dict,
        known: bool = False,
    ) -> Any:
        import torch

        if getattr(z, "ndim", 0) < 4 or z.shape[0] < 2:
            return None
        rows, free = int(z.shape[0]), None
        if not known:
            _release_cache(z, self.vae)
            free = self._free_mib(z)

        def row(value: Any, i: int) -> Any:
            batched = isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == rows
            return value[i : i + 1] if batched else value

        try:
            out = _join_rows(
                [
                    inner(row(z, i), *(row(a, i) for a in args), **{k: row(v, i) for k, v in kwargs.items()})
                    for i in range(rows)
                ]
            )  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            if not is_oom(exc):
                raise
            drop_tracebacks(exc)
            self.stats["oom"] += 1
            self.memo = None
            return None
        if free is not None:
            self.memo = (tuple(z.shape), self.vae.__dict__.get(_PIPE_ATTR), free)
        self.stats["recovered"] += 1
        self.stats["recovered_by"] = "one_by_one"
        if self.logger is not None:
            self.logger.info(
                "diffusion.vae_oom: %s decoded %d images one at a time (together they ran out of memory)",
                type(self.vae).__name__,
                rows,
            )
        return out


_RETRY_LAYER = "vae_oom_retry"
_SCOPE_LAYER = "vae_oom_scope"


def _scope_session(vae: Any) -> Optional[dict]:
    return vae.__dict__.get(_SESSION_ATTR)


def _close_scope(vae: Any, holder: dict, z: Any) -> None:
    vae.__dict__.pop(_SESSION_ATTR, None)
    session = holder.get("session")
    if session is None:
        return
    t0 = time.perf_counter()
    session.restore()
    stats = vae.__dict__.get("_unsloth_vae_oom_stats")
    if isinstance(stats, dict):
        stats["restore_s"] = round(time.perf_counter() - t0, 3)
    _empty_cache(_device_of(z))


def install(
    vae: Any,
    logger: Any = None,
    pipe: Any = None,
) -> bool:
    if vae is None or oom_retry_disabled():
        return False
    if pipe is not None:
        try:
            vae.__dict__[_PIPE_ATTR] = weakref.ref(pipe)
        except TypeError:
            pass
    if not callable(getattr(vae, "_decode", None)):
        return False
    if decode_layers.find(vae, "_decode", _RETRY_LAYER) is not None:
        return True
    can_tile = callable(getattr(vae, "enable_tiling", None)) and hasattr(vae, "use_tiling")
    stats = {"calls": 0, "oom": 0, "freed_retry": 0, "tiled_retry": 0, "offload_retry": 0, "recovered": 0,
             "recovered_by": None, "failed": 0}  # fmt: skip

    def make_retry(inner: Callable, layer: Any) -> Callable:
        depth = [0]
        split = _BatchSplit(vae, stats, logger)
        # (shape and pipeline ref, most MiB free) of a latent that only the strips could decode
        strip_memo: list = [(None, 0.0)]
        # the latent whose last decode ended in strips after the whole one was tried
        strip_tried: list = [None]

        def _strip_key(z: Any) -> tuple:
            return tuple(z.shape), vae.__dict__.get(_PIPE_ATTR)

        def _strips_known(z: Any) -> bool:
            key, floor = strip_memo[0]
            if key != _strip_key(z):
                return False
            free = split._free_mib(z)
            return free is not None and free <= floor + BATCH_RETRY_MIB

        def _attempt(
            z: Any,
            args: tuple,
            kwargs: dict,
            tiled: bool,
            name: str = "",
            failed_with: Optional[float] = None,
            known: bool = False,
        ) -> Any:
            if name == _STRIPS:
                free = split._free_mib(z)
                # The driver can report memory late that the failed tries gave back.
                free = max((f for f in (free, failed_with) if f is not None), default = None)
                out = _strip_decode(vae, z, args, kwargs)
                if known:
                    return out  # nothing whole was tried at this free memory
                key, floor = strip_memo[0]
                if free is not None and (key != _strip_key(z) or free > floor):
                    strip_memo[0] = (_strip_key(z), free)
                return out
            prev = bool(getattr(vae, "use_tiling", False))
            vae._unsloth_vae_oom_active = True
            try:
                if can_tile:
                    vae.use_tiling = tiled
                return inner(z, *args, **kwargs)
            finally:
                if can_tile:
                    vae.use_tiling = prev
                vae._unsloth_vae_oom_active = False

        def _decode(z: Any, *args: Any, **kwargs: Any) -> Any:
            # Pass-through when traced (no try/except in the graph) or nested (the outermost call retries).
            if _compiling() or oom_retry_disabled() or depth[0]:
                return inner(z, *args, **kwargs)
            depth[0] += 1
            holder = _scope_session(vae)
            owns = holder is None
            if owns:
                holder = {"session": None}
                vae.__dict__[_SESSION_ATTR] = holder
            try:
                if owns:
                    settle_deferred(
                        vae, strict = True
                    )  # a split VAE never decodes before it is repaired
                return _retrying(z, args, kwargs, holder)
            except BaseException as exc:
                # Nothing retries a non-OOM error, so drop the causal cache here.
                if not is_oom(exc):
                    _clear_causal_cache(vae)
                raise
            finally:
                depth[0] -= 1
                if owns:
                    _close_scope(vae, holder, z)
                    # A later rewrap drops the scope; put it back on top for the next decode.
                    ensure_outermost(vae, logger)

        def _retrying(z: Any, args: tuple, kwargs: dict, holder: dict) -> Any:
            stats["calls"] += 1
            from .rocm_card_room import ram_is_limited

            if ram_is_limited() and (z.dim() == 4 or z.shape[2] == 1):  # a picture
                # The steps leave PyTorch's cache cut up, and under this limit a 4.5 GiB block did not fit beside it.
                _empty_cache(_device_of(z))
            tiled_now = bool(getattr(vae, "use_tiling", False))
            one_tile = _one_tile(vae, z)
            steps = _ladder_steps(tiled_now, can_tile, one_tile = one_tile)
            recovered = holder.get("recovered")
            known = recovered is None and one_tile and _strips_known(z)
            free_before = None
            if one_tile and recovered is None and not known:
                # Only from the second failure in a row: another program may have taken the memory during one decode.
                if strip_tried[0] == _strip_key(z):
                    free_before = split._free_mib(z)
                strip_tried[0] = None
            if known:
                recovered = _STRIPS
            if recovered is not None:
                names = [step[0] for step in steps]
                start = names.index(recovered) if recovered in names else 0
                name, tiled = steps[start][:2]
                try:
                    return _attempt(z, args, kwargs, tiled, name, known = known)
                except Exception as exc:  # noqa: BLE001
                    if not is_oom(exc):
                        raise
                    drop_tracebacks(exc)
                    holder.setdefault("first_oom", exc)
                    stats["oom"] += 1
                if known:
                    strip_memo[0] = (None, 0.0)
                else:
                    steps = steps[start + 1 :]
            else:
                gate_owned = False
                if split.remembers(z):
                    out = split.decode(inner, z, args, kwargs, known = True)
                    if out is not None:
                        return out
                    _release_cache(z, vae)
                from .rocm_card_room import give_up

                while True:
                    try:
                        return inner(z, *args, **kwargs)
                    except Exception as exc:  # noqa: BLE001
                        if not is_oom(exc):
                            raise
                        gate_owned = not tiled_now and _outer_gate_owns_untiled(vae)
                        drop_tracebacks(exc)
                        holder.setdefault("first_oom", exc)
                        stats["oom"] += 1
                    if not give_up(getattr(z, "device", None)):
                        break
                    _release_cache(z, vae)
                    stats["room_retry"] = stats.get("room_retry", 0) + 1
                out = split.decode(inner, z, args, kwargs)
                if out is not None:
                    return out
                if gate_owned:
                    # Ladder sees OOM first: free card, retry untiled once; gate retries tiled.
                    if free_first(vae, z):
                        stats["freed_retry"] += 1
                        try:
                            out = inner(z, *args, **kwargs)
                            stats["recovered"] += 1
                            stats["recovered_by"] = "freed"
                            return out
                        except Exception as exc:  # noqa: BLE001
                            if not is_oom(exc):
                                raise
                            drop_tracebacks(exc)
                    raise holder["first_oom"]
            session = holder.get("session")
            if session is None:
                session = holder["session"] = DecodeSession(vae, _device_of(z), logger)
            ok, out, name = _climb(vae, session, steps, lambda tiled, eager, name: _attempt(z, args, kwargs, tiled, name,
                                   free_before), stats, z, logger)  # fmt: skip
            if ok:
                stats["recovered"] += 1
                stats["recovered_by"] = name
                holder["recovered"] = name
                if name == _STRIPS:
                    strip_tried[0] = _strip_key(z)
                return out
            holder["exhausted"] = True
            stats["failed"] += 1
            _release_cache(z, vae)
            first = holder.get("first_oom")
            note = ("VAE decode ran out of memory even with the rest of the pipeline and the VAE weights off the "
                    "card; free GPU memory or lower the resolution")  # fmt: skip
            if first is None:
                raise RuntimeError(note)
            if callable(getattr(first, "add_note", None)) and note not in (
                getattr(first, "__notes__", None) or ()
            ):
                first.add_note(note)
            raise first

        _decode._unsloth_vae_oom_retry = True
        _decode._unsloth_vae_oom_stats = stats
        return _decode

    decode_layers.wrap(vae, "_decode", _RETRY_LAYER, make_retry)
    vae._unsloth_vae_oom_stats = stats
    vae.__dict__["_unsloth_vae_oom_logger"] = logger
    _install_scope(vae, logger)
    if logger is not None:
        logger.info(
            "diffusion.vae_oom: %s decode recovers an out-of-memory by offloading, then tiling at stock sizes",
            type(vae).__name__,
        )
    return True


def _compiled_below(vae: Any, top: Any) -> bool:
    fn, seen = top, 0
    while fn is not None and seen < 64:
        seen += 1
        if getattr(fn, "_unsloth_compiled_decode", False) and callable(
            getattr(fn, "_unsloth_eager_decode", None)
        ):
            return True
        fn = decode_layers.next_layer(fn)
    return bool(vae.__dict__.get("_unsloth_compiled_decode", False))


# These layers must sit below the scope, so it wraps their retries, allocations and re-raised OOMs.
_BELOW_SCOPE_MARKERS = ("_unsloth_compiled_decode", "_unsloth_untiled_decode", "_unsloth_bf16_decode",
                        "_unsloth_decode_slot")  # fmt: skip


def _scope_intact(vae: Any) -> bool:
    layer = vae.__dict__.get(_RECORD_ATTR, {}).get("scope")
    if layer is None or not layer.active or layer.owner is not vae:
        return False
    fn = vae.__dict__.get("decode")
    for _ in range(32):
        if fn is None:
            break
        if fn is layer.fn:
            return True
        if any(getattr(fn, m, None) for m in _BELOW_SCOPE_MARKERS) and not getattr(
            fn, "_unsloth_vae_oom_scope", False
        ):
            return False
        fn = decode_layers.next_layer(fn)
    return False


def ensure_outermost(vae: Any, logger: Any = None) -> bool:
    """Puts the OOM scope back as the outermost decode layer; call after any rewrap of vae.decode."""
    if (
        vae is None
        or decode_layers.find(vae, "_decode", _RETRY_LAYER) is None
        or oom_retry_disabled()
    ):
        return False
    if _scope_intact(vae):
        return True
    record = vae.__dict__.setdefault(_RECORD_ATTR, {})
    decode_layers.unwrap(record.pop("scope", None))
    return _install_scope(vae, logger)


def _install_scope(vae: Any, logger: Any = None) -> bool:
    if decode_layers.find(vae, "decode", _SCOPE_LAYER) is not None:
        return True
    if not callable(getattr(vae, "decode", None)):
        return False

    def _free_dense_cache(z: Any) -> None:
        if getattr(getattr(z, "device", None), "type", None) == "mps":
            from .diffusion_gguf_dense_cache import make_room_for_decode
            make_room_for_decode(vae, z)

    def make_scope(inner: Callable, layer: Any) -> Callable:
        def _try(args: tuple, kwargs: dict, failures: list) -> tuple:
            try:
                return True, inner(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                if not is_oom(exc):
                    raise
                drop_tracebacks(exc)
                failures.append(exc)
                return False, None

        def decode(*args: Any, **kwargs: Any) -> Any:
            if _compiling() or _scope_session(vae) is not None:
                return inner(*args, **kwargs)
            _free_dense_cache(args[0] if args else kwargs.get("z"))
            chunk = vae_rows.row_chunk(vae, args[0] if args else kwargs.get("z"))
            if chunk is not None:
                return _rows(args, kwargs, chunk)
            if oom_retry_disabled():
                return inner(*args, **kwargs)
            with expandable_decode(vae, args[0] if args else kwargs.get("z")):
                return _scoped(args, kwargs)

        def _rows(args: tuple, kwargs: dict, chunk: int) -> Any:
            """One scope across all chunks: restoring the pipeline after each chunk would thrash."""
            if oom_retry_disabled():
                return vae_rows.decode_rows(inner, vae, args, kwargs, chunk)
            holder: dict = {"session": None}
            vae.__dict__[_SESSION_ATTR] = holder
            z = args[0] if args else kwargs.get("z")

            def part(*a: Any, **kw: Any) -> Any:
                # Only the session carries over: each chunk climbs its own ladder from the untiled decode.
                for key in ("first_oom", "exhausted", "recovered"):
                    holder.pop(key, None)
                with expandable_decode(vae, a[0] if a else kw.get("z")):
                    return _scoped(a, kw, holder)

            try:
                return vae_rows.decode_rows(part, vae, args, kwargs, chunk)
            finally:
                _close_scope(vae, holder, z)
                ensure_outermost(vae, logger)

        def _scoped(
            args: tuple,
            kwargs: dict,
            shared: Optional[dict] = None,
        ) -> Any:
            holder: dict = shared if shared is not None else {"session": None}
            vae.__dict__[_SESSION_ATTR] = holder
            z = args[0] if args else kwargs.get("z")
            failures: list = []
            try:
                # A split VAE must be repaired before it decodes; a failed repair raises here.
                settle_deferred(vae, strict = True)
                ok, out = _try(args, kwargs, failures)
                if ok:
                    return out
                compiled = _compiled_below(vae, inner)
                if holder.get("exhausted") and not compiled:
                    raise failures[0]  # the _decode ladder already climbed every rung for this OOM
                stats = vae.__dict__.get("_unsloth_vae_oom_stats")
                if not isinstance(stats, dict):
                    stats = {}
                stats["outer_oom"] = stats.get("outer_oom", 0) + 1
                if compiled:
                    stats["compiled_oom"] = stats.get("compiled_oom", 0) + 1
                session = holder.get("session")
                if session is None:
                    session = holder["session"] = DecodeSession(vae, _device_of(z), logger)
                can_tile = callable(getattr(vae, "enable_tiling", None)) and hasattr(
                    vae, "use_tiling"
                )
                tiled_now = bool(getattr(vae, "use_tiling", False))

                def attempt(tiled: bool, eager: bool, name: str) -> Any:
                    from . import diffusion_bg_compile  # noqa: PLC0415

                    if name == _STRIPS:
                        holder["recovered"] = _STRIPS
                    prev = bool(getattr(vae, "use_tiling", False))
                    try:
                        if can_tile:
                            vae.use_tiling = tiled
                        if eager:
                            with diffusion_bg_compile.force_eager():
                                return inner(*args, **kwargs)
                        return inner(*args, **kwargs)
                    finally:
                        if can_tile:
                            vae.use_tiling = prev

                ok, out, name = _climb(vae, session, _ladder_steps(tiled_now, can_tile, compiled, _one_tile(vae, z)), attempt, stats,
                                       z, logger)  # fmt: skip
                if not ok:
                    raise failures[0]
                stats["recovered"] = stats.get("recovered", 0) + 1
                if name == "freed" and compiled:
                    stats["recovered_by"] = "freed_compiled"
                elif name != "eager" or holder.get("recovered") is None:
                    stats["recovered_by"] = name
                else:
                    stats["recovered_by"] = holder["recovered"]
                return out
            finally:
                failures.clear()
                if shared is None:
                    _close_scope(vae, holder, z)
                    ensure_outermost(vae, logger)

        decode._unsloth_vae_oom_guard = True
        decode._unsloth_vae_oom_scope = True
        return decode

    layer = decode_layers.wrap(vae, "decode", _SCOPE_LAYER, make_scope)
    vae.__dict__.setdefault(_RECORD_ATTR, {})["scope"] = layer
    return True


def uninstall(vae: Any) -> None:
    """A deferred return the full card cannot take stays: it is its module's only way back."""
    record = vae.__dict__.get(_RECORD_ATTR, {})
    decode_layers.unwrap(record.pop("scope", None))
    for ref in record.pop("deferred", []):
        module = ref()
        if module is not None and not settle_deferred(module):
            record.setdefault("deferred", []).append(ref)
    if not record:
        vae.__dict__.pop(_RECORD_ATTR, None)
    layer = decode_layers.find(vae, "_decode", _RETRY_LAYER)
    if layer is None:
        return
    decode_layers.unwrap(layer)
    vae.__dict__.pop("_unsloth_vae_oom_stats", None)


__all__ = [
    "DecodeSession",
    "DeferredReturn",
    "clear_partial_decode",
    "drop_tracebacks",
    "ensure_outermost",
    "free_first",
    "releasable_mib",
    "settle_deferred",
    "OOM_RETRY_ENV",
    "install",
    "is_oom",
    "oom_retry_disabled",
    "tile_attrs",
    "uninstall",
]
