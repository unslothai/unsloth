# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""AdaLN modulation precompute for FLUX.1 / Qwen-Image: their modulation reads only the timestep embedding."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import os
import threading
import time
import weakref
from collections import OrderedDict
from typing import Any, Callable, Optional
from .diffusion_compiling import is_compiling as _thread_compiling
from .diffusion_load_stop import raise_if_load_stopped

ENV = "UNSLOTH_DIFFUSION_ADALN_PRECOMPUTE"
VERIFY_ENV = "UNSLOTH_DIFFUSION_ADALN_VERIFY"
TABLE_MB_ENV = "UNSLOTH_DIFFUSION_ADALN_TABLE_MB"
LORA_ENV = "UNSLOTH_DIFFUSION_ADALN_LORA"
_DEFAULT_TABLE_MB = 1024
STATE_ATTR = "_unsloth_adaln"

MODE_OFF, MODE_ON, MODE_AUTO = "off", "on", "auto"

COUNTS = {
    "installs": 0,
    "served": 0,
    "rows_computed": 0,
    "weight_passes": 0,
    "precompute_s": 0.0,
    "predicted_rows": 0,
    "verify_checks": 0,
    "cross_device": 0,
}

_SILU = "silu"  # Linear(silu(temb))
_SILU_FIRST = (
    "silu_first"  # Linear(silu(temb.chunk(2, 0)[0])): Qwen zero_cond_t text / norm_out paths
)
_SILU_CAST = "silu_cast"  # AdaLayerNormContinuous: Linear(silu(temb).to(x.dtype))
_SILU_FIRST_CAST = "silu_first_cast"


def mode() -> str:
    raw = (os.environ.get(ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return MODE_OFF
    if raw in ("1", "on", "true", "yes", "force"):
        return MODE_ON
    return MODE_AUTO


def verify_enabled() -> bool:
    return (os.environ.get(VERIFY_ENV) or "").strip().lower() in ("1", "on", "true", "yes")


def _table_budget_bytes() -> int:
    try:
        mb = int(os.environ.get(TABLE_MB_ENV) or _DEFAULT_TABLE_MB)
    except ValueError:
        mb = _DEFAULT_TABLE_MB
    return max(16, mb) * 1024 * 1024


def _torch() -> Any:
    import torch
    return torch


def _logger() -> Any:
    try:
        from loggers import get_logger
        return get_logger(__name__)
    except Exception:  # noqa: BLE001 - Studio's structured logger is optional here
        import logging
        return logging.getLogger(__name__)


class AdaLNTable(_torch().nn.Module):
    """Returns the armed row; the real module sits in ``__dict__`` so it is never placed, cast or quantised."""

    def __init__(self, orig: Any, name: str, kind: str) -> None:
        super().__init__()
        object.__setattr__(self, "_unsloth_orig", orig)
        self.site_name = name
        self.kind = kind
        self.in_features = getattr(orig, "in_features", None)
        self.out_features = getattr(orig, "out_features", None)
        self.unsloth_adaln_cur = None
        self.unsloth_adaln_ref = None  # verify mode: the input row the armed output came from

    def forward(self, x: Any) -> Any:
        cur = self.unsloth_adaln_cur
        if cur is None:
            raise RuntimeError(
                f"AdaLN precompute: {self.site_name} ran outside an armed transformer call"
            )
        if self.unsloth_adaln_ref is not None:
            torch = _torch()
            if not _thread_compiling():
                COUNTS["verify_checks"] += 1
                if x.shape != self.unsloth_adaln_ref.shape or not torch.equal(
                    x, self.unsloth_adaln_ref
                ):
                    raise RuntimeError(
                        f"AdaLN precompute: {self.site_name} input differs from the precomputed row"
                    )
        if cur.device != x.device:
            if not _thread_compiling():
                # Under compile a counter read is a value guard: every call would recompile.
                COUNTS["cross_device"] += 1
            return cur.to(x.device, non_blocking = True)
        return cur

    def extra_repr(self) -> str:
        return f"{self.site_name}, kind={self.kind}, in={self.in_features}, out={self.out_features}"


@functools.lru_cache(maxsize = 1)
def _linear_table() -> type:
    """What a stand-in is while an adapter loads: PEFT wraps only layers whose kind it knows."""

    class LinearTable(AdaLNTable, _torch().nn.Linear):
        # diffusers and PEFT take shapes and the dtype from them
        weight = property(lambda self: self._unsloth_orig.weight)
        bias = property(lambda self: self._unsloth_orig.bias)

        def _save_to_state_dict(self, destination: Any, prefix: str, keep_vars: bool) -> None:
            self._unsloth_orig._save_to_state_dict(destination, prefix, keep_vars)

    return LinearTable


class _Adapter:
    cls_names: tuple = ()
    key_names: tuple = ()

    def sites(self, model: Any) -> Optional[list]:
        raise NotImplementedError

    def temb(self, model: Any, tte: Any, inputs: dict) -> Any:
        raise NotImplementedError


class _FluxAdapter(_Adapter):
    cls_names = ("FluxTransformer2DModel",)
    key_names = ("timestep", "guidance", "pooled_projections")

    def sites(self, model: Any) -> Optional[list]:
        out = []
        for i, blk in enumerate(getattr(model, "transformer_blocks", ()) or ()):
            for attr in ("norm1", "norm1_context"):
                norm = getattr(blk, attr, None)
                if norm is None or getattr(norm, "emb", None) is not None:
                    return None
                out.append((f"transformer_blocks.{i}.{attr}.linear", norm, "linear", _SILU))
        for i, blk in enumerate(getattr(model, "single_transformer_blocks", ()) or ()):
            norm = getattr(blk, "norm", None)
            if norm is None:
                return None
            out.append((f"single_transformer_blocks.{i}.norm.linear", norm, "linear", _SILU))
        norm_out = getattr(model, "norm_out", None)
        if norm_out is None or not hasattr(norm_out, "linear"):
            return None
        out.append(("norm_out.linear", norm_out, "linear", _SILU_CAST))
        return out

    def temb(self, model: Any, tte: Any, inputs: dict) -> Any:
        dtype = inputs["_dtype"]
        timestep = inputs["timestep"].to(dtype) * 1000
        guidance = inputs.get("guidance")
        if guidance is not None:
            guidance = guidance.to(dtype) * 1000
        pooled = inputs.get("pooled_projections")
        return tte(timestep, pooled) if guidance is None else tte(timestep, guidance, pooled)


class _QwenImageAdapter(_Adapter):
    cls_names = ("QwenImageTransformer2DModel",)
    key_names = ("timestep", "guidance", "additional_t_cond")

    def sites(self, model: Any) -> Optional[list]:
        zero = bool(getattr(model, "zero_cond_t", False))
        out = []
        for i, blk in enumerate(getattr(model, "transformer_blocks", ()) or ()):
            for attr in ("img_mod", "txt_mod"):
                seq = getattr(blk, attr, None)
                if seq is None or len(seq) != 2 or type(seq[0]).__name__ != "SiLU":
                    return None
                kind = _SILU_FIRST if (zero and attr == "txt_mod") else _SILU
                out.append((f"transformer_blocks.{i}.{attr}.1", seq, "1", kind))
        norm_out = getattr(model, "norm_out", None)
        if norm_out is None or not hasattr(norm_out, "linear"):
            return None
        out.append(
            ("norm_out.linear", norm_out, "linear", _SILU_FIRST_CAST if zero else _SILU_CAST)
        )
        return out

    def temb(self, model: Any, tte: Any, inputs: dict) -> Any:
        # Mirrors QwenImageTransformer2DModel.forward op for op.
        torch = _torch()
        dtype = inputs["_dtype"]
        timestep = inputs["timestep"].to(dtype)
        if getattr(model, "zero_cond_t", False):
            timestep = torch.cat([timestep, timestep * 0], dim = 0)
        guidance = inputs.get("guidance")
        if guidance is not None:
            guidance = guidance.to(dtype) * 1000
        hs = torch.empty(1, dtype = dtype, device = timestep.device)
        extra = inputs.get("additional_t_cond")
        return tte(timestep, hs, extra) if guidance is None else tte(timestep, guidance, hs, extra)


_ADAPTERS = (_FluxAdapter(), _QwenImageAdapter())


def adapter_for(model: Any) -> Optional[_Adapter]:
    name = type(model).__name__
    for ad in _ADAPTERS:
        if name in ad.cls_names:
            return ad
    return None


def _site_input(kind: str, temb: Any, dtype: Any) -> Any:
    import torch.nn.functional as F

    if kind in (_SILU_FIRST, _SILU_FIRST_CAST):
        temb = temb.chunk(2, dim = 0)[0]
    x = F.silu(temb)
    if kind in (_SILU_CAST, _SILU_FIRST_CAST):
        x = x.to(dtype)
    return x


def _pin(t: Any) -> Any:
    try:
        return t.pin_memory()
    except Exception:  # noqa: BLE001 - subclass tensors / no CUDA: pageable
        return t


def _pageable(t: Any) -> Any:
    return t


def _host_pinner(modules: list) -> Callable[[Any], Any]:
    """One packed arena: per-tensor pin_memory() rounds each allocation up to a power of two."""
    from .host_pinning import host_pinning_allowed

    device = next(
        (t.device for m in modules for t in _tensors(m) if t.device.type != "cpu"), "cuda"
    )
    if not host_pinning_allowed(device):
        return _pageable
    try:
        from .diffusion_pinned_arena import PinnedArena, pin_arena_enabled
        if not pin_arena_enabled():
            return _pin
        arena = PinnedArena(expected_bytes = sum(_nbytes(t) for m in modules for t in _tensors(m)))
    except Exception:  # noqa: BLE001
        return _pin

    def pin(t: Any) -> Any:
        try:
            return arena.pin(t)
        except Exception:  # noqa: BLE001
            return _pin(t)

    return pin


def _tensors(mod: Any) -> list:
    return [
        t
        for m in mod.modules()
        for store in (m._parameters, m._buffers)
        for t in store.values()
        if t is not None
    ]


def _to_host(mod: Any, pin: Callable[[Any], Any]) -> int:
    torch = _torch()
    moved = 0
    for m in mod.modules():
        for store in (m._parameters, m._buffers):
            for n, t in list(store.items()):
                if t is None:
                    continue
                moved += _nbytes(t)
                host = t.detach()
                if host.device.type != "cpu":
                    host = host.to("cpu")
                host = _same_kind(t, pin(host), pin)
                store[n] = (
                    torch.nn.Parameter(host, requires_grad = False)
                    if store is m._parameters and not isinstance(host, torch.nn.Parameter)
                    else host
                )
    return moved


def _same_kind(orig: Any, pinned: Any, pin: Callable[[Any], Any]) -> Any:
    """Rewraps an arena view as ``orig``'s Parameter subclass (GGUFLinear needs it and ``quant_type``)."""
    torch = _torch()
    cls = type(orig)
    if not isinstance(orig, torch.nn.Parameter) or cls is torch.nn.Parameter or type(pinned) is cls:
        return pinned
    try:
        out = torch.Tensor._make_subclass(cls, pinned, False)
        out.__dict__.update(orig.__dict__)
        return out
    except Exception:  # noqa: BLE001 - a subclass that cannot wrap a plain view keeps its own pinned copy
        host = orig.detach().to("cpu")
        return host if pin is _pageable else _pin(host)


def _nbytes(t: Any) -> int:
    try:
        return int(t.numel()) * int(t.element_size())
    except Exception:  # noqa: BLE001
        return 0


def _param_to(t: Any, device: Any) -> Any:
    """detach() drops a Params4bit's quant_state and its .to moves that state in place, so a copy is moved."""
    import copy

    state = getattr(t, "quant_state", None)
    if state is None:
        return t.detach().to(device, non_blocking = True)
    state = copy.copy(state)
    if state.state2 is not None:
        state.state2 = copy.copy(state.state2)
    own = copy.copy(t)
    own.quant_state = state
    return own.to(device, non_blocking = True)


def _bnb_int8(mod: Any) -> bool:
    """``Linear8bitLt`` keeps its weight in a per-module ``state`` that a ``_device_clone`` would share."""
    return any(type(t).__name__ == "Int8Params" for t in _tensors(mod))


def _device_clone(mod: Any, device: Any) -> Any:
    import copy

    clone = copy.copy(mod)
    clone._parameters = {
        n: (None if t is None else _param_to(t, device)) for n, t in mod._parameters.items()
    }
    clone._buffers = {
        n: (None if t is None else t.to(device, non_blocking = True)) for n, t in mod._buffers.items()
    }
    clone._modules = {
        n: (None if c is None else _device_clone(c, device)) for n, c in mod._modules.items()
    }
    return clone


def _host_copy(mod: Any) -> Any:
    """GGUFParameter's deepcopy loses its quant_type (KeyError), so those tensors go through the memo."""
    import copy

    memo = {
        id(t): t.detach().to("cpu", copy = True)
        for t in _tensors(mod)
        if getattr(t, "quant_type", None) is not None and not hasattr(t, "quant_state")
    }
    return copy.deepcopy(mod, memo).to("cpu")


def _key_of(tensors: list) -> tuple:
    torch = _torch()
    meta = []
    flat = []
    for t in tensors:
        if t is None:
            meta.append(None)
            continue
        if not isinstance(t, torch.Tensor):
            meta.append(("py", repr(t)))
            continue
        meta.append((str(t.dtype), tuple(t.shape)))
        flat.append(t.detach().contiguous().reshape(-1).view(torch.uint8))
    digest = b""
    if flat:
        blob = torch.cat([f.to(flat[0].device) for f in flat]).cpu().numpy().tobytes()
        digest = hashlib.blake2b(blob, digest_size = 20).digest()
    return (tuple(meta), digest)


class _State:
    def __init__(self, model: Any, adapter: _Adapter, sites: list, tables: list, pipe: Any) -> None:
        self.model_ref = weakref.ref(model)
        self.adapter = adapter
        self.sites = sites  # [(name, parent, attr, kind)]
        self.stand_ins = tables
        self.pipe_ref = None
        if pipe is not None:
            try:
                self.pipe_ref = weakref.ref(pipe)
            except TypeError:
                self.pipe_ref = lambda pipe = pipe: pipe
        self.lock = threading.RLock()
        self.rows: OrderedDict = OrderedDict()  # key -> (layout id, flat tensor)
        self.row_bytes = 0
        self.layouts: dict = {}  # layout id -> (flat cur buffer, [views])
        self.armed_layout = None
        self.active = True
        self.host_bytes = 0
        self.tte_host = None
        self.reason = ""
        self._sig = None
        self.armed_ids = None  # _input_ids of the call whose rows are armed
        self.armed_refs: tuple = ()

    def inputs(self, model: Any, args: tuple, kwargs: dict) -> dict:
        sig = self._sig
        if sig is None:
            sig = self._sig = inspect.signature(type(model).forward)
        names = [n for n in sig.parameters][1:]
        bound = dict(zip(names, args))
        bound.update(kwargs)
        hs = bound.get("hidden_states")
        out = {name: bound.get(name) for name in self.adapter.key_names}
        if out.get("timestep") is None or hs is None:
            raise _Unsupported("no timestep / hidden_states in the call")
        out["_dtype"] = hs.dtype
        out["_device"] = hs.device
        return out

    def key(self, inputs: dict) -> tuple:
        return (str(inputs["_dtype"]),) + _key_of([inputs.get(n) for n in self.adapter.key_names])

    def predicted(self, inputs: dict) -> list:
        """Scheduler-step inputs; [] unless the call's timestep is provably one of them, t.expand(B).to(dtype) / 1000"""
        pipe = self.pipe_ref() if self.pipe_ref is not None else None
        sched = getattr(pipe, "scheduler", None) if pipe is not None else None
        timesteps = getattr(sched, "timesteps", None)
        ts = inputs.get("timestep")
        torch = _torch()
        if (
            timesteps is None
            or not isinstance(timesteps, torch.Tensor)
            or ts is None
            or ts.dim() != 1
        ):
            return []
        try:
            grid = timesteps.to(ts.device)
            cands = [t.expand(ts.shape[0]).to(ts.dtype) / 1000 for t in grid]
            if not cands:
                return []
            stacked = torch.stack(cands)
            hits = (stacked == ts.unsqueeze(0)).all(dim = 1).nonzero()
            if hits.numel() == 0:
                return []
            cands = cands[int(hits[0, 0]) :]
        except Exception:  # noqa: BLE001 - prediction is only an optimisation
            return []
        out = []
        for c in cands:
            d = dict(inputs)
            d["timestep"] = c
            out.append(d)
        return out

    def _embedder(self, model: Any, device: Any) -> tuple:
        tte = getattr(model, "time_text_embed")
        for p in list(tte.parameters())[:1]:
            if p.device == device or (p.device.type == device.type and device.index is None):
                return tte, None
        if self.tte_host is None:
            raise _Unsupported("the time embedder is not on the call's device")
        clone = _device_clone(self.tte_host, device)
        return clone, clone

    def compute(
        self,
        model: Any,
        pending: "OrderedDict[tuple, dict]",
        protect: tuple = (),
    ) -> None:
        torch = _torch()
        t0 = time.perf_counter()
        first = next(iter(pending.values()))
        device = first["_device"]
        tte, _tmp = self._embedder(model, device)
        tembs = {}
        with torch.no_grad():
            for key, inp in pending.items():
                tembs[key] = self.adapter.temb(model, tte, inp)
            outs: dict = {key: [] for key in pending}
            refs: dict = {key: [] for key in pending}
            keep_refs = verify_enabled()
            for (name, _parent, _attr, kind), stand in zip(self.sites, self.stand_ins):
                dev_mod = _device_clone(stand._unsloth_orig, device)
                for key, inp in pending.items():
                    x = _site_input(kind, tembs[key], inp["_dtype"])
                    y = dev_mod(x)
                    outs[key].append(y)
                    if keep_refs:
                        refs[key].append(x)
                del dev_mod
        for key in pending:
            ys = outs[key]
            outs[key] = None  # released as it is stored: one key's outputs ever held twice
            if any(y.dtype != ys[0].dtype or y.device != ys[0].device for y in ys):
                raise _Unsupported("modulation outputs mix dtypes / devices")
            layout_id = tuple((tuple(y.shape), str(y.dtype), str(y.device)) for y in ys)
            flat = torch.cat([y.reshape(-1) for y in ys])
            del ys
            self._store(key, layout_id, flat, refs[key] if keep_refs else None, protect = protect)
            del flat
            COUNTS["rows_computed"] += 1
        COUNTS["weight_passes"] += 1
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        COUNTS["precompute_s"] += time.perf_counter() - t0

    def _store(
        self,
        key: tuple,
        layout_id: tuple,
        flat: Any,
        refs: Optional[list],
        protect: tuple = (),
    ) -> None:
        old = self.rows.pop(key, None)
        if old is not None:
            self.row_bytes -= _nbytes(old[1])
        self.rows[key] = (layout_id, flat, refs)
        self.row_bytes += _nbytes(flat)
        self._evict(protect)

    def row_bytes_estimate(self, model: Any, inputs: dict) -> int:
        torch = _torch()
        batch = int(inputs["timestep"].shape[0]) if inputs["timestep"].dim() else 1
        doubled = bool(getattr(model, "zero_cond_t", False))
        size = torch.empty((), dtype = inputs["_dtype"]).element_size()
        total = 0
        for (_name, _parent, _attr, kind), stand in zip(self.sites, self.stand_ins):
            rows = 2 * batch if (doubled and kind == _SILU) else batch
            total += rows * int(stand.out_features or 0) * size
        return max(1, total)

    def make_room(self, model: Any, pending: "OrderedDict[tuple, dict]", protect: tuple) -> None:
        budget = _table_budget_bytes()
        est = self.row_bytes_estimate(model, next(iter(pending.values())))
        fit = max(len(protect), budget // est)
        for key in list(pending)[::-1]:
            if len(pending) <= fit:
                break
            if key not in protect:
                del pending[key]
        self._evict(protect, budget = max(0, budget - len(pending) * est))

    def _evict(
        self,
        protect: tuple = (),
        budget: Optional[int] = None,
    ) -> None:
        budget = _table_budget_bytes() if budget is None else budget
        if self.row_bytes <= budget:
            return
        for k in list(self.rows):
            if self.row_bytes <= budget:
                break
            if k in protect:
                continue
            _l, f, _r = self.rows.pop(k)
            self.row_bytes -= _nbytes(f)

    def _layout(self, layout_id: tuple, like: Any) -> tuple:
        lay = self.layouts.get(layout_id)
        if lay is None:
            torch = _torch()
            total = sum(int(torch.Size(s).numel()) for s, _d, _v in layout_id)
            # Not an inference tensor: later calls refill it in place outside inference_mode.
            with torch.inference_mode(False):
                buf = torch.empty(total, dtype = like.dtype, device = like.device)
            views = []
            off = 0
            for shape, _d, _v in layout_id:
                n = int(torch.Size(shape).numel())
                views.append(buf[off : off + n].view(shape))
                off += n
            lay = self.layouts[layout_id] = (buf, views)
        return lay

    def arm(self, key: tuple) -> None:
        layout_id, flat, refs = self.rows[key]
        self.rows.move_to_end(key)
        buf, views = self._layout(layout_id, flat)
        buf.copy_(flat, non_blocking = True)
        if self.armed_layout is not layout_id:
            for stand, view in zip(self.stand_ins, views):
                stand.unsloth_adaln_cur = view
            self.armed_layout = layout_id
        for i, stand in enumerate(self.stand_ins):
            stand.unsloth_adaln_ref = refs[i] if refs is not None else None
        COUNTS["served"] += 1


class _Unsupported(Exception):
    pass


def _pre_hook(model: Any, args: tuple, kwargs: dict) -> None:
    st = model.__dict__.get(STATE_ATTR)
    if st is None or not st.active:
        return None
    try:
        _serve(model, st, args, kwargs)
    except _Unsupported as exc:
        device = None
        hs = kwargs.get("hidden_states", args[0] if args else None)
        if hs is not None and hasattr(hs, "device"):
            device = hs.device
        uninstall(
            model,
            device = device,
            logger = _logger(),
            reason = f"unsupported call: {exc}",
        )
    return None


def replica_memo(module: Any, device: Any, memo: dict) -> None:
    """CFG replica gets the real modulation modules: a copied stand-in would never be armed (stale rows)."""
    import copy

    st = module.__dict__.get(STATE_ATTR)
    if st is None:
        return
    for stand in st.stand_ins:
        memo[id(stand)] = copy.deepcopy(stand._unsloth_orig).to(device)


def _input_ids(st: "_State", inputs: dict) -> Optional[tuple]:
    """None for inference tensors, so the caller always re-arms."""
    out = [str(inputs.get("_dtype"))]
    for name in st.adapter.key_names:
        t = inputs.get(name)
        is_inference = getattr(t, "is_inference", None)
        if t is not None and (not callable(is_inference) or is_inference()):
            return None
        out.append(
            None
            if t is None
            else (
                id(t),
                getattr(t, "data_ptr", lambda: 0)(),
                getattr(t, "_version", None),
                tuple(t.shape),
            )
        )
    return tuple(out)


def _arm_call(model: Any, args: tuple, kwargs: dict) -> None:
    st = model.__dict__.get(STATE_ATTR)
    if st is None or not st.active:
        return
    try:
        if (
            st.armed_ids is not None
            and _input_ids(st, st.inputs(model, args, kwargs)) == st.armed_ids
        ):
            return
    except _Unsupported:
        pass
    _pre_hook(model, args, kwargs)


def arm_call(model: Any, args: tuple, kwargs: dict) -> None:
    """Arms rows for a call that bypasses ``model.__call__`` (the CFG router's merged batch)."""
    _torch().compiler.disable(_arm_call)(model, args, kwargs)


def _serve(model: Any, st: "_State", args: tuple, kwargs: dict) -> None:
    with st.lock:
        inputs = st.inputs(model, args, kwargs)
        key = st.key(inputs)
        if key not in st.rows:
            pending: OrderedDict = OrderedDict()
            pending[key] = inputs
            for pred in st.predicted(inputs):
                pk = st.key(pred)
                if pk not in st.rows and pk not in pending:
                    pending[pk] = pred
                    COUNTS["predicted_rows"] += 1
            st.make_room(model, pending, (key,))
            st.compute(model, pending, protect = (key,))
        st.arm(key)
        st.armed_ids = _input_ids(st, inputs)
        # held while armed: a freed input's id / storage could otherwise be reused by the next step's tensor
        st.armed_refs = tuple(inputs.get(name) for name in st.adapter.key_names)


def decline_reason(
    model: Any,
    *,
    offloaded: bool,
    requested: Optional[str] = None,
    split: bool = False,
    loras: bool = True,
) -> Optional[str]:
    m = requested or mode()
    if m == MODE_OFF:
        return f"{ENV}=0"
    if model is None:
        return "no transformer"
    if split:
        # Blocks on several cards: one static row buffer cannot sit beside all of them.
        return "the denoiser is split across devices"
    if adapter_for(model) is None:
        return f"{type(model).__name__} has no per-block modulation adapter"
    if m == MODE_AUTO and not offloaded:
        return "auto: the denoiser is resident (set UNSLOTH_DIFFUSION_ADALN_PRECOMPUTE=1 to force)"
    if loras and getattr(model, "peft_config", None):
        return "LoRA adapters are attached"
    return None


def _fixed_loras(model: Any, pipe: Any) -> bool:
    """A quantized load keeps its adapter layers until reload: only their weights change, and those stay live."""
    if pipe is None or not getattr(pipe, "_unsloth_loras_baked", False):
        return False
    from .diffusion_lora_quant_merge import merged
    from .diffusion_transformer_quant import transformer_is_quantised

    if merged(pipe) or not transformer_is_quantised(model):
        return False
    # an adapter on the time embedder changes every row
    return not any(
        "base_layer" in m._modules for m in getattr(model, "time_text_embed", model).modules()
    )


def _below_adapters(site: tuple) -> tuple:
    name, parent, attr, kind = site
    mod = parent._modules.get(attr)
    while mod is not None and mod._modules.get("base_layer") is not None:
        if any((getattr(mod, "use_dora", None) or {}).values()):
            break  # DoRA reads the base weight
        name, parent, attr, mod = f"{name}.base_layer", mod, "base_layer", mod.base_layer
    return name, parent, attr, kind


# parts of the time embedder in diffusers', kohya's and the makers' names: a LoRA there changes every row
_EMBEDDER_NAMES = ("time_text_embed", "time_in", "vector_in", "guidance_in")
# only plain factors run beside a stand-in: the others read or change the base weight
_FACTORS = (
    "lora_A",
    "lora_B",
    "lora_up",
    "lora_down",
    "lora.up",
    "lora.down",
    "_lora1.",
    "_lora2.",
    ".alpha",
)


def loras_fit_beside(paths: list) -> bool:
    """Whether these files hold plain factors only, none on the time embedder."""
    from .diffusion_lora_files import _source_keys

    if os.environ.get(LORA_ENV, "").strip() == "0":
        return False
    for path in paths:
        keys = _source_keys(path)
        if not keys or not all(any(f in key for f in _FACTORS) for key in keys):
            return False
        if any(name in key for key in keys for name in _EMBEDDER_NAMES):
            return False
    return True


@contextlib.contextmanager
def takes_adapters(model: Any) -> Any:
    """Adapters that load meanwhile wrap the stand-ins; the real modulation modules stay in host memory."""
    st = getattr(model, "__dict__", {}).get(STATE_ATTR)
    if st is None or not st.active:
        yield
        return
    for stand in st.stand_ins:
        stand.__class__ = _linear_table()
    try:
        yield
    finally:
        for stand in st.stand_ins:
            stand.__class__ = AdaLNTable


def _pipe_loras(pipe: Any) -> bool:
    return bool(
        getattr(pipe, "_unsloth_loras", None) or getattr(pipe, "_unsloth_loras_baked", False)
    )


def _small_host(pipe: Any) -> bool:
    from .diffusion_small_host import SMALL_HOST_ATTR
    return bool(getattr(pipe, SMALL_HOST_ATTR, None))


def _hook_bound(module: Any) -> bool:
    """Hook-bound ``forward``: a ``_device_clone`` would still run on the host original's weights."""
    return any(
        "forward" in sub.__dict__ or "_diffusers_hook" in sub.__dict__ or "_hf_hook" in sub.__dict__
        for sub in module.modules()
    )


def installed(model: Any) -> bool:
    st = getattr(model, "__dict__", {}).get(STATE_ATTR)
    return st is not None and st.active


def install(
    model: Any,
    pipe: Any = None,
    *,
    offloaded: bool = False,
    logger: Any = None,
    requested: Optional[str] = None,
    split: bool = False,
    resident: bool = False,
) -> bool:
    """resident: the denoiser stays on the card, so LoRA modulation layers would move over (6 GiB) per prompt."""
    fixed = (
        not resident and os.environ.get(LORA_ENV, "").strip() != "0" and _fixed_loras(model, pipe)
    )
    reason = decline_reason(
        model, offloaded = offloaded, requested = requested, split = split, loras = not fixed
    )
    if reason is None and pipe is not None and not fixed and _pipe_loras(pipe):
        reason = "LoRA adapters are baked into this load"
    if reason is None and pipe is not None and _small_host(pipe):
        reason = "the small-host route keeps the denoiser memory-mapped or int8 off pinned memory"
    if reason is not None:
        if logger is not None:
            logger.info("diffusion.adaln_precompute: off (%s)", reason)
        return False
    if installed(model):
        return True
    adapter = adapter_for(model)
    sites = adapter.sites(model)
    if not sites or not hasattr(model, "time_text_embed"):
        if logger is not None:
            logger.info(
                "diffusion.adaln_precompute: off (unrecognised %s layout)", type(model).__name__
            )
        return False

    if fixed:
        sites = [_below_adapters(site) for site in sites]

    # NVFP4 per-step protected layers and hook-bound layers stay live (a row would ignore the step's mode).
    def _stays_live(mod: Any) -> bool:
        return (
            _hook_bound(mod)
            or _bnb_int8(mod)
            or mod._modules.get("base_layer") is not None
            or any(getattr(m, "protect", None) is not None for m in mod.modules())
        )

    live = [
        name
        for name, parent, attr, _kind in sites
        if _stays_live(parent._modules.get(attr) or getattr(parent, attr))
    ]
    if live:
        sites = [site for site in sites if site[0] not in set(live)]
        if logger is not None:
            logger.info(
                "diffusion.adaln_precompute: %d modulation layer(s) stay live (step-protected, hook-bound or bnb int8)",
                len(live),
            )
        if not sites:
            return False
    stands = []
    moved = 0
    pin = _host_pinner(
        [
            parent._modules[attr] if attr in parent._modules else getattr(parent, attr)
            for _n, parent, attr, _k in sites
        ]
    )
    try:
        for name, parent, attr, kind in sites:
            raise_if_load_stopped()
            orig = parent._modules[attr] if attr in parent._modules else getattr(parent, attr)
            moved += _to_host(orig, pin)
            stand = AdaLNTable(orig, name, kind)
            parent._modules[attr] = stand
            stands.append(stand)
    except BaseException:
        for (_name, parent, attr, _kind), stand in zip(sites, stands):
            parent._modules[attr] = stand._unsloth_orig
        raise
    st = _State(model, adapter, sites, stands, pipe)
    st.host_bytes = moved
    try:
        # without a host copy an offloaded call restores the stock modules
        if not _bnb_int8(model.time_text_embed):
            st.tte_host = _host_copy(model.time_text_embed)
    except Exception as exc:  # noqa: BLE001
        st.tte_host = None
        if logger is not None:
            logger.info("diffusion.adaln_precompute: no host copy of the time embedder (%s)", exc)
    model.__dict__[STATE_ATTR] = st
    # Always eager: a whole-module compile graph-breaks here instead of tracing the keyed lookup.
    torch = _torch()
    st.hook = model.register_forward_pre_hook(torch.compiler.disable(_pre_hook), with_kwargs = True)
    COUNTS["installs"] += 1
    try:
        torch = _torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    if logger is not None:
        logger.info(
            "diffusion.adaln_precompute: on (%s, %d modulation sites, %.2f GiB moved to host)",
            type(model).__name__,
            len(stands),
            moved / 2**30,
        )
    return True


def _owner_device(model: Any, site_name: str) -> Any:
    parts = site_name.split(".")[:-1]
    while True:
        prefix = ".".join(parts)
        try:
            owner = model.get_submodule(prefix) if prefix else model
        except AttributeError:
            owner = None
        if owner is not None:
            for p in owner.parameters():
                return p.device
        if not parts:
            return None
        parts.pop()


def _group_host_copy(go: Any, t: Any, low_cpu_mem_usage: bool) -> Any:
    """``ModuleGroup._to_cpu``; diffusers 0.36 (the Python < 3.10 pin) inlines it in ``_init_cpu_param_dict``."""
    to_cpu = getattr(go.ModuleGroup, "_to_cpu", None)
    if to_cpu is not None:
        return to_cpu(t, low_cpu_mem_usage)
    host = t.data.cpu()
    return host if low_cpu_mem_usage else host.pin_memory()


def _rebuild_streamed(model: Any, restored: list) -> set:
    """Returns the ids of the restored modules an offload group now owns."""
    from .diffusion_memory import TOP_GROUP_HOST_ATTR, _offload_groups

    groups = _offload_groups(model)
    if not groups:
        return set()
    from diffusers.hooks import group_offloading as go

    from .diffusion_offload_prefetch import (
        PREFETCHER_ATTR,
        _group_nbytes,
        _group_tensors,
        _packed_bytes,
        bump_placement_epoch,
    )

    owner: dict = {}
    for group in groups:
        for module in getattr(group, "modules", None) or ():
            for sub in module.modules():
                owner.setdefault(id(sub), group)
    owned: set = set()
    touched: dict = {}
    for orig in restored:
        group = owner.get(id(orig))
        if group is None:
            continue
        if getattr(group, "offload_to_disk_path", None):
            raise _Unsupported("disk-offloaded groups key their tensors by file")
        mine = {id(t) for t in list(orig.parameters()) + list(orig.buffers())}
        others = [t for t in _group_tensors(group) if id(t) not in mine]
        onloaded = any(t.device.type != "cpu" for t in others)
        # Studio's pinned / no-copy-back top-level group onloads only the tensors in this map
        top_host = getattr(group, TOP_GROUP_HOST_ATTR, None)
        for t in list(orig.parameters()) + list(orig.buffers()):
            if getattr(group, "stream", None) is not None:
                group.cpu_param_dict[t] = _group_host_copy(
                    go, t, bool(getattr(group, "low_cpu_mem_usage", False))
                )
            if isinstance(top_host, dict) and t not in top_host:
                # onload uploads the install-time host copy
                top_host[t] = t.data if t.data.device.type == "cpu" else t.data.cpu()
            if onloaded:
                t.data = t.data.to(group.onload_device)
        owned.add(id(orig))
        touched[id(group)] = group
    if not touched:
        return owned
    for sub in model.modules():
        pf = sub.__dict__.get(PREFETCHER_ATTR)
        if pf is None:
            continue
        grew = False
        for gid, group in touched.items():
            if gid not in getattr(pf, "by_id", {}):
                continue
            pf.nbytes[gid] = _group_nbytes(group)
            pf.slot_buffers.pop(gid, None)
            if pf.slot_of and gid in pf.slot_of:
                cpu = getattr(group, "cpu_param_dict", None) or {}
                need = _packed_bytes([cpu.get(t, t) for t in _group_tensors(group)])
                grew = grew or need is None or need > pf.slot_size
        largest = max(pf.nbytes.values()) if pf.nbytes else 0
        pf.window = max(int(pf.window), (pf.depth + 1) * largest)
        if grew:
            pf.disable_slots()
            pf.enable_slots()
    bump_placement_epoch()
    return owned


def _sequential_offload_hook(model: Any) -> Any:
    for sub in model.modules():
        hook = getattr(sub, "_hf_hook", None)
        for h in getattr(hook, "hooks", None) or ((hook,) if hook is not None else ()):
            if type(h).__name__ == "AlignDevicesHook" and getattr(h, "offload", False):
                return h
    return None


def uninstall(
    model: Any,
    *,
    device: Any = None,
    logger: Any = None,
    reason: str = "",
) -> bool:
    st = getattr(model, "__dict__", {}).get(STATE_ATTR)
    if st is None:
        return False
    torch = _torch()
    with st.lock:
        st.active = False
        try:
            st.hook.remove()
        except Exception:  # noqa: BLE001
            pass
        # adapters may have come between a parent and its stand-in, or left since
        sites = [_below_adapters(site) for site in st.sites]
        # targets first: once a module is back, its own host params would answer the owner lookup
        targets = [
            device if device is not None else _owner_device(model, name) for name, *_rest in sites
        ]
        restored = []
        for (name, parent, attr, _kind), stand in zip(sites, st.stand_ins):
            orig = stand._unsloth_orig
            parent._modules[attr] = orig
            restored.append(orig)
        owned = _rebuild_streamed(model, restored)
        hook = _sequential_offload_hook(model)
        for orig, target in zip(restored, targets):
            if id(orig) in owned:
                continue
            if hook is not None:
                from accelerate import cpu_offload
                cpu_offload(
                    orig,
                    execution_device = hook.execution_device,
                    offload_buffers = bool(getattr(hook, "offload_buffers", False)),
                )
                continue
            if target is not None and str(target) not in ("cpu", "meta"):
                orig.to(target)
        # recorded CUDA graphs read these buffers: they must outlive every graph of the pipe
        held = (dict(st.layouts), dict(st.rows))
        pipe = st.pipe_ref() if st.pipe_ref is not None else None
        st.rows.clear()
        st.layouts.clear()
    del model.__dict__[STATE_ATTR]
    if logger is not None:
        logger.info("diffusion.adaln_precompute: removed (%s)", reason or "requested")
    _drop_graphs_then_free(model, pipe, held, torch)
    return True


def _keep(_held: Any) -> None:
    pass


def _drop_graphs_then_free(model: Any, pipe: Any, held: tuple, torch: Any) -> None:
    """Graphs are found via the model, as a bound workflow pipe lacks the handles."""
    from .diffusion_cuda_graph import (
        _holds_graphs,
        recording_here,
        release_when_capture_idle,
        reset_all,
        wrappers_over,
    )

    handles = list(getattr(pipe, "_unsloth_cuda_graphs", ()) or ()) if pipe is not None else []
    for wrapper in wrappers_over(model):
        if not any(wrapper is h for h in handles):
            handles.append(wrapper)

    def drop(held = held) -> None:  # the default holds the buffers until this ran
        if handles:
            reset_all(handles)
            for handle in handles:
                if _holds_graphs(handle):
                    # a reset that failed: the buffers live as long as the graph that may still replay them
                    with contextlib.suppress(TypeError):
                        weakref.finalize(handle, _keep, held)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    capturing = False
    try:
        capturing = bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        pass
    if capturing or recording_here():
        release_when_capture_idle(drop)
    else:
        drop()


def bind_pipe(pipe: Any) -> None:
    model = getattr(pipe, "transformer", None)
    st = getattr(model, "__dict__", {}).get(STATE_ATTR) if model is not None else None
    if st is None:
        return
    try:
        st.pipe_ref = weakref.ref(pipe)
    except TypeError:
        st.pipe_ref = lambda pipe = pipe: pipe


def summary(model: Any) -> dict:
    st = getattr(model, "__dict__", {}).get(STATE_ATTR)
    if st is None:
        return {"active": False}
    return {
        "active": st.active,
        "sites": len(st.stand_ins),
        "host_gib": round(st.host_bytes / 2**30, 3),
        "cached_rows": len(st.rows),
        "table_mib": round(st.row_bytes / 2**20, 1),
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in COUNTS.items()},
    }
