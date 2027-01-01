# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""bnb optimizers on FSDP2: DTensors stay in param_groups and only local shards are stepped by bitsandbytes."""

import contextlib
import functools
import os
import types

import torch
import weakref

__all__ = [
    "bnb_local_shards_enabled",
    "full_cpu_state_export",
    "is_local_shard_bnb_optimizer",
    "localize_bnb_optimizer",
    "supports_local_shards",
    "rename_optimizer_state_for",
]

_BLOCKSIZE = 256  # bitsandbytes Optimizer2State 8-bit blockwise state block size
_FLAG = "_unsloth_fsdp2_local_shards"
_STATE_KEYS = ("state1", "state2")
# gnorm_vec holds the last 100 squared gradient norms of this rank's shard; unorm_vec is for max_unorm > 0.
_AUX_KEYS = {"gnorm_vec": 100, "unorm_vec": 1}
_GNORM_UNSEEDED = "_unsloth_gnorm_vec_unseeded"
_TWIN = "_unsloth_one_card_twin"
_NO_OVERRIDES = types.SimpleNamespace(
    index2config = {}, pid2config = {}, module_weight_config_triple = ()
)
_TORCH_ADAM_KEYS = {"state1": "exp_avg", "state2": "exp_avg_sq"}


def bnb_local_shards_enabled():
    """UNSLOTH_FSDP2_BNB_LOCAL=0 switches bitsandbytes Adam to torch's."""
    value = os.environ.get("UNSLOTH_FSDP2_BNB_LOCAL", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _dtensor_class():
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return None
    return DTensor


def _bnb_base_classes():
    try:
        from bitsandbytes.optim.optimizer import Optimizer1State, Optimizer2State
    except Exception:
        return None
    return Optimizer2State, Optimizer1State


# Only elementwise updates can step a shard; LAMB / LARS use a per-tensor trust ratio.
ONE_STATE_NAMES = ("lion", "momentum", "rmsprop", "adagrad")
_LOCAL_SHARD_NAMES = {"Optimizer2State": ("adam", "ademamix"), "Optimizer1State": ONE_STATE_NAMES}


def _ademamix_class():
    try:
        from bitsandbytes.optim.ademamix import AdEMAMix
    except Exception:
        return None
    return AdEMAMix


def supports_local_shards(optimizer_or_cls):
    bases = _bnb_base_classes()
    if bases is None:
        return False
    cls = optimizer_or_cls if isinstance(optimizer_or_cls, type) else type(optimizer_or_cls)
    base = next((b for b in bases if issubclass(cls, b)), None)
    if base is None:
        return False
    if not _plain_bnb_class(cls, base):
        return False
    if isinstance(optimizer_or_cls, type):
        return True
    if getattr(optimizer_or_cls, "optimizer_name", None) not in _LOCAL_SHARD_NAMES[base.__name__]:
        return False
    args = getattr(optimizer_or_cls, "args", None)
    if args is not None and int(getattr(args, "optim_bits", 32)) == 8:
        # 8-bit non-blockwise state (max1 / new_max1) is per tensor: not covered.
        return bool(getattr(args, "block_wise", True))
    return True


def _plain_bnb_class(cls, base):
    """Subclasses with their own step, like QGaLoreAdamW8bit, cannot step shards."""

    def unwrapped(fn):
        while hasattr(fn, "__wrapped__"):
            fn = fn.__wrapped__
        return fn

    ademamix = _ademamix_class()
    for klass in cls.__mro__:
        if klass is base:
            return True
        module = str(getattr(klass, "__module__", "") or "")
        if module != "bitsandbytes" and not module.startswith("bitsandbytes."):
            return False
        if klass is ademamix or vars(klass).get("_unsloth_steps_any_tensor", False):
            continue  # its init_state / update_step take any tensor
        for name in ("step", "init_state", "update_step"):
            # torch's Optimizer.__init__ rewraps the inherited step for profiling, so compare unwrapped functions.
            if name in vars(klass) and unwrapped(vars(klass)[name]) is not unwrapped(
                getattr(base, name)
            ):
                return False
    return False


@functools.lru_cache(maxsize = None)
def bnb_steps_cpu_tensors():
    """Older bitsandbytes releases require GPU inputs, so probe one step on tiny CPU parameters."""
    try:
        import bitsandbytes as bnb
        for kwargs in ({"optim_bits": 8, "min_8bit_size": 0}, {"optim_bits": 32}):
            p = torch.nn.Parameter(torch.zeros(256))
            p.grad = torch.ones(256)
            bnb.optim.AdamW([p], lr = 1e-3, **kwargs).step()
            if not torch.isfinite(p).all():
                return False
    except Exception:
        return False
    return True


def is_local_shard_bnb_optimizer(optimizer):
    return getattr(type(optimizer), _FLAG, False) is True


def _local(p, DTensor):
    """The local tensor of a DTensor parameter (shares its storage), else None."""
    if DTensor is not None and isinstance(p, DTensor):
        return p._local_tensor
    return None


def _local_grad(grad, DTensor):
    if DTensor is not None and isinstance(grad, DTensor):
        return grad._local_tensor
    return grad


# One alias per shard, so the per-weight route's caches keep hitting.
_SHARD_ALIASES = {}


def _shard_alias(local):
    if torch.compiler.is_compiling():
        # data_ptr would break the graph, and without it a rebound storage could reuse a stale alias.
        return local.detach()
    key = id(local)
    seen = _SHARD_ALIASES.get(key)
    if seen is not None and seen[0]() is local:
        alias = seen[1]
        if (
            alias.data_ptr() == local.data_ptr()
            and alias.dtype == local.dtype
            and alias.shape == local.shape
            and alias.stride() == local.stride()
            and alias.grad is None
        ):
            return alias
    alias = local.detach()

    def drop(ref, key = key):
        old = _SHARD_ALIASES.get(key)
        if old is not None and old[0] is ref:
            del _SHARD_ALIASES[key]

    _SHARD_ALIASES[key] = (weakref.ref(local, drop), alias)
    return alias


# Bounds the temporaries; blocks are independent, so chunking never changes results.
_CHUNK_BLOCKS = 16384


_ADEMAMIX_FLAT_DEVICES = ("cuda", "xpu")


@functools.lru_cache(maxsize = None)
def _ademamix_flat_absmax(device_type):
    if device_type not in _ADEMAMIX_FLAT_DEVICES:
        return False
    try:
        import bitsandbytes as bnb

        p = torch.nn.Parameter(torch.zeros(300, device = device_type))
        p.grad = torch.ones_like(p)
        opt = bnb.optim.AdEMAMix8bit([p], lr = 1e-3, min_8bit_size = 0)
        opt.step()
        flat = opt.state[p]["absmax1"].reshape(-1).float().cpu()
        return bool(flat[3] == 0 and flat[2] != 0)
    except Exception:
        _ADEMAMIX_PROBE_FAILED.add(device_type)
        return True


_ADEMAMIX_PROBE_FAILED = set()


def _ademamix_second_offset(n, blocks, device):
    """Flat absmax1 slot where AdEMAMix's second EMA starts, for n elements stepped on device."""
    if n % _BLOCKSIZE == 0 or not _ademamix_flat_absmax(torch.device(device).type):
        return blocks
    return n // _BLOCKSIZE


ADEMAMIX_FLAT_KEY = "unsloth_ademamix_absmax1_flat"


def ademamix_layout_hook(optimizer, state_dict):
    if getattr(optimizer, "optimizer_name", None) != "ademamix":
        return state_dict
    kinds = {
        getattr(p, "_local_tensor", p).device.type
        for g in optimizer.param_groups
        for p in g["params"]
    }
    flat = {bool(_ademamix_flat_absmax(kind)) for kind in kinds}
    if kinds & _ADEMAMIX_PROBE_FAILED:
        return state_dict
    if len(flat) == 1:
        state_dict[ADEMAMIX_FLAT_KEY] = flat.pop()
    return state_dict


def _ademamix_saved_offset(absmax, n, device):
    blocks = absmax.shape[1]
    if n % _BLOCKSIZE == 0:
        return blocks
    if device in ("flat", "row"):
        # Recorded wins: the flat kernel never writes the last slot, so a row-era value can linger there.
        return n // _BLOCKSIZE if device == "flat" else blocks
    if absmax.reshape(-1)[2 * blocks - 1].item() != 0:
        return blocks
    return _ademamix_second_offset(n, blocks, device)


def relayout_ademamix_state1(
    raw,
    device,
    recorded = None,
):
    codes, absmax = raw.get("state1"), raw.get("absmax1")
    if recorded is None or not torch.is_tensor(absmax) or absmax.dim() != 2 or "qmap1" not in raw:
        return None
    n, blocks = codes[0].numel(), absmax.shape[1]
    if n == 0 or n % _BLOCKSIZE == 0:
        return None
    source = _ademamix_saved_offset(absmax, n, recorded)
    target = _ademamix_second_offset(n, blocks, device)
    if source == target:
        return None
    flat = absmax.reshape(-1)
    if target == blocks:
        return dict(raw, absmax1 = torch.stack((flat[:blocks], flat[source : source + blocks])))
    # Row to flat: the kernel shares one slot between the EMAs, so requantize.
    dense = _dequantize(raw, "state1", codes.device, stepped_on = "row")
    out_codes, out_absmax = torch.empty_like(codes), torch.empty_like(absmax)
    _quantize_into(dense, raw["qmap1"], out_codes, out_absmax, device = device)
    return dict(raw, state1 = out_codes, absmax1 = out_absmax)


def _dequantize(
    raw,
    key,
    device,
    chunk_blocks = None,
    stepped_on = None,
):
    """float32 copy of a state key; `stepped_on` (default `device`) decides AdEMAMix's absmax1 layout."""
    value = raw[key]
    if value.dtype != torch.uint8:
        return value.to(device = device, dtype = torch.float32)
    index = key[-1]
    code = raw[f"qmap{index}"].to(device = device, dtype = torch.float32)
    absmax = raw[f"absmax{index}"]
    if absmax.dim() == 2:
        # AdEMAMix 8-bit state1: (2, *shape) codes, absmax1 (2, blocks), the second EMA's slots per the kernel.
        if value.shape[0] == 0 or value[0].numel() == 0:
            return value.to(device = device, dtype = torch.float32)
        blocks = absmax.shape[1]
        flat = absmax.reshape(-1)
        offset = _ademamix_saved_offset(absmax, value[0].numel(), stepped_on or device)
        rows = [
            _dequantize(
                {
                    key: value[i],
                    f"qmap{index}": code,
                    f"absmax{index}": flat[start : start + blocks],
                },
                key,
                device,
                chunk_blocks,
            )
            for i, start in enumerate((0, offset))
        ]
        return torch.stack(rows)
    flat_codes = value.reshape(-1)
    n = flat_codes.numel()
    out = torch.empty(n, dtype = torch.float32, device = device)
    step = (chunk_blocks or _CHUNK_BLOCKS) * _BLOCKSIZE
    for start in range(0, n, step):
        end = min(start + step, n)
        dst = out[start:end]
        codes = flat_codes[start:end].to(device).int()
        torch.index_select(code, 0, codes, out = dst)
        del codes
        scale = absmax[start // _BLOCKSIZE : (end + _BLOCKSIZE - 1) // _BLOCKSIZE]
        scale = scale.to(device = device, dtype = torch.float32)
        blocks, tail = divmod(end - start, _BLOCKSIZE)
        if blocks:
            dst[: blocks * _BLOCKSIZE].view(blocks, _BLOCKSIZE).mul_(scale[:blocks, None])
        if tail:
            dst[-tail:].mul_(scale[blocks])
    return out.reshape(value.shape)


def _nearest_codes(padded, sorted_code, scale):
    """Per block: nearest sorted_code index for each element, and total reconstruction error."""
    table = sorted_code.unsqueeze(0) * scale.unsqueeze(1)  # (blocks, 256), ascending per row
    hi = torch.searchsorted(table, padded.contiguous()).clamp_(max = table.shape[1] - 1)
    lo = (hi - 1).clamp_(min = 0)
    err_lo = table.gather(1, lo).sub_(padded).abs_()
    err_hi = table.gather(1, hi).sub_(padded).abs_()
    del table
    pick_lo = err_lo < err_hi
    torch.where(pick_lo, lo, hi, out = hi)
    del lo
    return hi, torch.where(pick_lo, err_lo, err_hi).sum(dim = 1)


def _v_floor_module(p):
    import sys

    mod = sys.modules.get("unsloth.optimizers.own_8bit")
    check = getattr(mod, "v_floor", None)
    return mod if check is not None and check(p) else None


def _quantize_into(
    values,
    code,
    out_codes,
    out_absmax,
    chunk_blocks = None,
    device = None,
    v_floor = False,
):
    """bnb blockwise quant to uint8 codes and one absmax per 256 elements; `device` is where the optimizer steps."""
    if out_absmax.dim() == 2:  # AdEMAMix 8-bit state1: one row per EMA
        _quantize_ademamix_into(values, code, out_codes, out_absmax, chunk_blocks, device)
        return
    device = out_codes.device
    code = code.to(device = device, dtype = torch.float32)
    flat = values.reshape(-1)
    n = flat.numel()
    if n == 0:
        return
    sorted_code, order = torch.sort(code)
    min_code = float(sorted_code[0].item())
    floor_pos = None
    if v_floor and min_code >= 0.0:
        pos = torch.nonzero(sorted_code > 0.0, as_tuple = False)
        if pos.numel() > 0:
            floor_pos = int(pos[0].item())
    order = order.to(torch.uint8)
    codes_out = out_codes.view(-1)
    step = (chunk_blocks or _CHUNK_BLOCKS) * _BLOCKSIZE
    for start in range(0, n, step):
        end = min(start + step, n)
        chunk = flat[start:end].to(device = device, dtype = torch.float32)
        blocks = (end - start + _BLOCKSIZE - 1) // _BLOCKSIZE
        if chunk.numel() != blocks * _BLOCKSIZE:  # the ragged tail block, zero padded
            chunk = torch.nn.functional.pad(chunk, (0, blocks * _BLOCKSIZE - chunk.numel()))
        padded = chunk.view(blocks, _BLOCKSIZE)
        index, scale = _quantize_blocks(padded, sorted_code, min_code)
        if floor_pos is not None:
            # Keep positive second moments off the zero code, or rare rows in a block step by m / eps.
            index = torch.where((padded > 0.0) & (index < floor_pos), floor_pos, index)
        codes_out[start:end].copy_(order[index].reshape(-1)[: end - start])
        del index
        out_absmax[start // _BLOCKSIZE : start // _BLOCKSIZE + blocks].copy_(
            scale.to(out_absmax.dtype)
        )


def _quantize_ademamix_into(values, code, out_codes, out_absmax, chunk_blocks, device):
    blocks = out_absmax.shape[1]
    n = out_codes[0].numel()
    offset = _ademamix_second_offset(n, blocks, device or out_codes.device)
    if offset == blocks:
        for i in range(2):
            _quantize_into(values[i], code, out_codes[i], out_absmax[i], chunk_blocks)
        return
    scales = torch.empty((2, blocks), dtype = out_absmax.dtype, device = out_absmax.device)
    for i in range(2):
        _quantize_into(values[i], code, out_codes[i], scales[i], chunk_blocks)
    shared = torch.maximum(scales[0, -1], scales[1, 0]).to(
        device = out_codes.device, dtype = torch.float32
    )
    sorted_code, order = torch.sort(code.to(device = out_codes.device, dtype = torch.float32))
    tail = (blocks - 1) * _BLOCKSIZE
    for value, codes in (
        (values[0].reshape(-1)[tail:], out_codes[0].view(-1)[tail:]),
        (values[1].reshape(-1)[:_BLOCKSIZE], out_codes[1].view(-1)[:_BLOCKSIZE]),
    ):
        padded = torch.nn.functional.pad(
            value.to(device = out_codes.device, dtype = torch.float32), (0, _BLOCKSIZE - value.numel())
        )
        index, _ = _nearest_codes(padded.view(1, _BLOCKSIZE), sorted_code, shared.view(1))
        codes.copy_(order[index].reshape(-1)[: value.numel()].to(torch.uint8))
    scales[0, -1] = scales[1, 0] = shared
    flat = out_absmax.view(-1)
    flat.zero_()  # the last slot is never written by the kernel
    flat[:blocks].copy_(scales[0])
    flat[offset : offset + blocks].copy_(scales[1])


def _quantize_blocks(padded, sorted_code, min_code):
    """(blocks, 256) float32 -> (index into sorted_code per element, scale per block)."""
    positive = padded.clamp(min = 0).amax(dim = 1)
    candidates = [positive]
    negative = None
    if min_code < 0:
        negative = (-padded).clamp(min = 0).amax(dim = 1)
        guess = negative / (-min_code)
        candidates += [
            guess,
            torch.nextafter(guess, torch.full_like(guess, float("inf"))),
            torch.nextafter(guess, torch.zeros_like(guess)),
        ]
    best_scale = best_index = best_err = None
    for scale in candidates:
        index, err = _nearest_codes(padded, sorted_code, scale)
        if negative is None:
            return index, scale  # the unsigned map has only one candidate
        index = index.to(torch.uint8)
        valid = (scale >= positive) & (scale * (-min_code) >= negative)
        err = torch.where(valid, err, torch.full_like(err, float("inf")))
        if best_err is None:
            best_scale, best_index, best_err = scale, index, err
            continue
        better = err < best_err
        best_scale = torch.where(better, scale, best_scale)
        best_index = torch.where(better.unsqueeze(1), index, best_index)
        best_err = torch.where(better, err, best_err)
    return best_index.long(), best_scale


def _launch_for(optimizer, base):
    """What steps all weights of a plain `base` optimizer in one launch, or None."""
    adam = issubclass(base, _bnb_base_classes()[0])
    if _is_stand_in():
        from bitsandbytes.optim.optimizer import _multi_tensor_launch
        return _multi_tensor_launch if adam else getattr(base, "_step_all", None)
    if not adam:
        return None
    try:
        from ..optimizers.own_8bit import multi_tensor_launch
    except Exception:
        return None
    params = (p for group in optimizer.param_groups for p in group["params"])
    device = next((p.device for p in params if p.device.type == "cuda"), None)
    return multi_tensor_launch(device) if device is not None else None


class _LocalShardMixin:
    _unsloth_fsdp2_local_shards = True

    def get_config(self, gindex, pindex, group):
        config = super().get_config(gindex, pindex, group)
        local = _local(group["params"][pindex], _dtensor_class())
        if local is not None:
            full = group["params"][pindex].numel()
            # One GPU picks 8-bit state for numel >= min_8bit_size: decide on the full size.
            config["min_8bit_size"] = 0 if full >= config["min_8bit_size"] else local.numel() + 1
        tensor = local if local is not None else group["params"][pindex]
        if (
            getattr(self, "optimizer_name", None) == "ademamix"
            and tensor.numel() % _BLOCKSIZE
            and _ademamix_flat_absmax(tensor.device.type)
        ):
            # Flat CUDA/XPU kernels share an absmax slot between EMAs when numel % 256 != 0: keep 32-bit.
            config["min_8bit_size"] = tensor.numel() + 1
        return config

    def _carry_v_floor(self, group, p, gindex, pindex, state, alias):
        """`alias` steps with the same floor under its second moment as p."""
        own = _v_floor_module(p)
        if own is None:
            import sys
            if (
                sys.modules.get("unsloth.optimizers.own_8bit") is not None
                and torch.is_tensor(state.get("state1"))
                and state["state1"].dtype == torch.uint8
                and callable(getattr(self, "get_config", None))
                and gindex < len(getattr(self, "param_groups", ()))
                and pindex < len(self.param_groups[gindex].get("params", ()))
            ):
                self.get_config(gindex, pindex, group)
                own = _v_floor_module(p)
        if own is not None:
            own._mark_v_floor(alias)

    def _step_in_one_launch(self):
        """Steps the local shards of all weights like one card's weights. False: nothing changed."""
        own = vars(self)
        if (
            torch.compiler.is_compiling()  # no launch takes it, and trying adds a graph break
            or any(k in own for k in ("update_step", "init_state", "get_config"))
            # Overrides of the state's kind (32-bit embeddings) are settled once the state exists.
            or any(
                set(override) - {"optim_bits", "min_8bit_size"}
                for known in (self.mng.index2config, self.mng.pid2config)
                for override in known.values()
            )
        ):
            return False
        base = next(c for c in type(self).__mro__ if not issubclass(c, _LocalShardMixin))
        launch = _launch_for(self, base)
        if launch is None:
            return False
        DTensor = _dtensor_class()
        groups, states, empty, aliases = [], {}, [], []
        try:
            for gindex, group in enumerate(self.param_groups):
                members = []
                for pindex, p in enumerate(group["params"]):
                    if p.grad is None:
                        continue
                    if len(self.state[p]) == 0:
                        self.init_state(group, p, gindex, pindex)
                    state, local = self.state[p], _local(p, DTensor)
                    if local is None:
                        members.append(p)
                        states[p] = state
                        continue
                    if local.numel() == 0:
                        empty.append(state)
                        continue
                    if not local.is_contiguous() or _GNORM_UNSEEDED in state:
                        return False
                    alias = _shard_alias(local)
                    alias.grad = _local_grad(p.grad, DTensor).detach()
                    aliases.append(alias)
                    self._carry_v_floor(group, p, gindex, pindex, state, alias)
                    members.append(alias)
                    states[alias] = state
                groups.append({**group, "params": members})
            # Keeps the launch's plans; own attributes (options, code maps) are this optimizer's.
            twin = own.get(_TWIN)
            if twin is None:
                twin = own[_TWIN] = object.__new__(base)
            vars(twin).update({k: v for k, v in own.items() if k != _TWIN})
            twin.param_groups, twin.state = groups, states
            # Its positions skip weights: an override found by position would hit another weight.
            twin.mng = _NO_OVERRIDES
            if not launch(twin):
                return False
        finally:
            for alias in aliases:
                alias.grad = None
        for state in empty:
            state["step"] += 1
        return True

    def _shard_call(
        self,
        method,
        group,
        p,
        gindex,
        pindex,
        with_grad,
        step = None,
    ):
        """Runs bitsandbytes' `method` on a plain alias of p's local shard; `step`, when given, wraps that call."""
        DTensor = _dtensor_class()
        local = _local(p, DTensor)
        plain = getattr(super(), method)
        if local is None:
            return plain(group, p, gindex, pindex)
        state = self.state.pop(p, {})
        if local.numel() == 0:
            state.setdefault("step", 0)
            if method == "update_step":
                state["step"] += 1
            self.state[p] = state
            return None
        work = local if local.is_contiguous() else local.contiguous()
        alias = _shard_alias(local) if work is local else work.detach()
        if with_grad:
            alias.grad = _local_grad(p.grad, DTensor).detach()
        self.state[alias] = state
        if method == "update_step":
            self._carry_v_floor(group, p, gindex, pindex, state, alias)
        try:
            if step is not None:
                return step(plain, group, alias, gindex, pindex)
            return plain(group, alias, gindex, pindex)
        finally:
            self.state[p] = self.state.pop(alias)
            alias.grad = None
            if work is not local:
                local.copy_(work)

    @torch.no_grad()
    def step(self, closure = None):
        """bitsandbytes' Optimizer8bit.step, but per-parameter device syncs only for paged optimizers
        (async prefetches) or off the default stream."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not self.initialized:
            self.check_overrides()
            self.to_gpu()
            self.initialized = True
        preflight = getattr(self, "_unsloth_preflight_overrides", None)
        if preflight is not None:
            preflight()
        # Unsloth's stand-in keeps paged state in GPU memory: no prefetch to wait for.
        paged = bool(getattr(self, "is_paged", False)) and not _is_stand_in()
        fence = paged or _off_default_stream(self)
        if self._step_in_one_launch():
            if fence:
                _sync_device(next(p for group in self.param_groups for p in group["params"]))
            return loss
        p = None
        for gindex, group in enumerate(self.param_groups):
            for pindex, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                if len(self.state[p]) == 0:
                    self.init_state(group, p, gindex, pindex)
                self.prefetch_state(p)
                self.update_step(group, p, gindex, pindex)
                if fence:
                    _sync_device(p)
        if fence and p is not None:
            _sync_device(p)
        return loss

    def init_state(self, group, p, gindex, pindex):
        return self._shard_call("init_state", group, p, gindex, pindex, with_grad = False)

    def _get_state_double_buffer(
        self,
        p,
        dtype = torch.float32,
    ):
        # bnb pages AdEMAMix's buffer from 100k elements with no CPU check: keep CPU buffers unpaged.
        if p.device.type == "cpu":
            return torch.zeros((2, *p.size()), dtype = dtype, device = p.device)
        return super()._get_state_double_buffer(p, dtype = dtype)

    @torch.no_grad()
    def update_step(self, group, p, gindex, pindex):
        state = self.state.get(p)
        if state and state.pop(_GNORM_UNSEEDED, False):
            # bitsandbytes fills the history only on step 1; a resumed step would clip against zeros.
            gnorm_vec = state.get("gnorm_vec")
            if gnorm_vec is not None and state.get("step", 0) >= 1 and p.grad is not None:
                grad = _local_grad(p.grad, _dtensor_class())
                gnorm_vec.copy_(
                    torch.linalg.vector_norm(grad, dtype = torch.float32)
                    .square()
                    .expand_as(gnorm_vec)
                )
        return self._shard_call("update_step", group, p, gindex, pindex, with_grad = True)

    def prefetch_state(self, p):
        if "state1" not in self.state.get(p, {}):
            return None
        return super().prefetch_state(p)

    def _aux_keys(self, group, gindex, pindex):
        """The history vectors bitsandbytes allocates for this parameter (the same on every rank)."""
        config = self.get_config(gindex, pindex, group)
        keys = []
        if config.get("percentile_clipping", 100) < 100:
            keys.append("gnorm_vec")
        if config.get("max_unorm", 0.0) > 0.0:
            keys.append("unorm_vec")
        return keys

    def _export_aux(self, p, raw, keys, out):
        """Exports rank histories as a Shard(0) DTensor, so a same-world-size resume gets its own vector back."""
        DTensor = _dtensor_class()
        local = _local(p, DTensor)
        for key in keys:
            n = _AUX_KEYS[key]
            device = (local if local is not None else p).device
            value = raw.get(key)
            if value is None:  # an empty shard never ran init_state
                value = torch.zeros((n,), dtype = torch.float32, device = device)
            value = value.detach().to(device = device, dtype = torch.float32).reshape(n).clone()
            if local is not None:
                mesh = p.device_mesh
                if mesh.ndim != 1:
                    continue  # not produced by native FSDP2 (1-D mesh); resumes from zeros
                from torch.distributed.tensor import Shard

                value = DTensor.from_local(
                    value, mesh, [Shard(0)], run_check = False, shape = (mesh.size() * n,), stride = (1,)
                )
            out[key] = value

    def _export_state(
        self,
        p,
        raw,
        slot = None,
        writer_rank = None,
    ):
        DTensor = _dtensor_class()
        local = _local(p, DTensor)
        out = {"step": int(raw.get("step", 0))}
        if slot is not None:
            group, gindex, pindex = slot
            self._export_aux(p, raw, self._aux_keys(group, gindex, pindex), out)
        if writer_rank is not None:
            out = _gather_to_cpu(out, writer_rank)
        for key in _state_keys(self):
            lead = _state_lead(self, key)
            if key in raw:
                value = _dequantize(raw, key, (local if local is not None else p).device)
            elif local is not None and local.numel() == 0:
                value = torch.zeros(
                    lead + tuple(local.shape), dtype = torch.float32, device = local.device
                )
            else:
                continue
            if local is not None:
                placements, shape, stride = p.placements, p.shape, p.stride()
                if lead:
                    # AdEMAMix state1 stacks its two moments in front: shard the parameter's dims, one further on.
                    placements = tuple(_shift_placement(x, len(lead)) for x in placements)
                    shape = torch.Size(lead + tuple(p.shape))
                    stride = torch.empty(shape, device = "meta").stride()
                value = DTensor.from_local(
                    value,
                    p.device_mesh,
                    placements,
                    run_check = False,
                    shape = shape,
                    stride = stride,
                )
            if writer_rank is None:
                out[key] = value
            else:
                # Gather each moment once decoded, so its float32 shard is freed before the next is dequantized.
                out.update(_gather_to_cpu({key: value}, writer_rank))
                del value
        return out

    def state_dict(self):
        """float32 state1 / state2 (DTensors for DTensor parameters) and an int step per parameter."""
        state_dict = torch.optim.Optimizer.state_dict(self)
        slots = [
            (p, (group, gindex, pindex))
            for gindex, group in enumerate(self.param_groups)
            for pindex, p in enumerate(group["params"])
        ]
        to_cpu = getattr(self, "_unsloth_full_cpu_export", False)
        writer_rank = getattr(self, "_unsloth_full_cpu_export_rank", 0)
        packed = _packed_gather_votes(self, slots, state_dict["state"]) if to_cpu else set()
        exported = {}
        for index, raw in state_dict["state"].items():
            if index in packed:
                exported[index] = self._gather_packed(*slots[index], raw, writer_rank)
                continue
            p, slot = slots[index]
            exported[index] = self._export_state(
                p, raw, slot, writer_rank = writer_rank if to_cpu else None
            )
        state_dict["state"] = exported
        return state_dict

    def _gather_packed(self, p, slot, raw, writer_rank):
        dist = torch.distributed
        mesh = p.device_mesh
        group = mesh.get_group(0)
        world = mesh.size()
        local = p._local_tensor
        aux = {"step": int(raw.get("step", 0))}
        self._export_aux(p, raw, self._aux_keys(*slot), aux)
        out = _gather_to_cpu(aux, writer_rank)
        keep = dist.get_rank() == writer_rank
        sizes = _shard_numels(p.shape, world)
        most = max(sizes)
        blocks = -(-most // _BLOCKSIZE)
        head = -(-most // 4) * 4  # float32 absmax and qmap after the codes need 4-byte alignment
        device = torch.device(mesh.device_type)
        n = local.numel()
        # Only the writer keeps the packets, so the other ranks need not receive them.
        writer_only = _gather_supported(
            group, device
        ) and writer_rank in dist.get_process_group_ranks(group)
        for key in _state_keys(self):
            index = key[-1]
            payload = torch.zeros(head + 4 * blocks + 4 * 256, dtype = torch.uint8, device = device)
            if n:
                payload[:n] = raw[key].reshape(-1).to(device)
                absmax = raw[f"absmax{index}"].reshape(-1).to(device, torch.float32)
                payload[head : head + 4 * absmax.numel()] = absmax.view(torch.uint8)
                qmap = raw[f"qmap{index}"].reshape(-1).to(device, torch.float32)
                payload[head + 4 * blocks :] = qmap.view(torch.uint8)
            if writer_only:
                parts = [torch.empty_like(payload) for _ in range(world)] if keep else None
                dist.gather(payload, gather_list = parts, dst = writer_rank, group = group)
            else:
                parts = [torch.empty_like(payload) for _ in range(world)]
                dist.all_gather(parts, payload, group = group)
            del payload
            if not keep:
                del parts
                out[key] = None
                continue
            full = torch.empty(p.numel(), dtype = torch.float32)
            start = 0
            # Decode block-aligned slices straight into `full`, so the float32 temporary stays at one slice.
            step = _CHUNK_BLOCKS * _BLOCKSIZE
            shard = None
            for size, part in zip(sizes, parts):
                qmap = part[head + 4 * blocks :].view(torch.float32)
                for lo in range(0, size, step):
                    hi = min(lo + step, size)
                    shard = {
                        key: part[lo:hi],
                        f"absmax{index}": part[
                            head + 4 * (lo // _BLOCKSIZE) : head + 4 * (-(-hi // _BLOCKSIZE))
                        ].view(torch.float32),
                        f"qmap{index}": qmap,
                    }
                    full[start + lo : start + hi].copy_(_dequantize(shard, key, device))
                start += size
            del parts, part, qmap, shard
            out[key] = full.view(p.shape)
        return out

    def _import_state(
        self,
        group,
        p,
        gindex,
        pindex,
        saved,
        move_to_device = True,
    ):
        DTensor = _dtensor_class()
        self.state[p] = {}
        self.init_state(group, p, gindex, pindex)
        raw = self.state[p]
        step = saved.get("step", 0)
        step = int(step.item() if torch.is_tensor(step) else step)
        if torch.is_tensor(raw.get("step")):
            raw["step"].fill_(step)  # a capturable optimizer's device counter
        else:
            raw["step"] = step
        adam = getattr(self, "optimizer_name", None) == "adam"
        for key in _state_keys(self):
            value = saved.get(key, saved.get(_TORCH_ADAM_KEYS[key]) if adam else None)
            if value is None or key not in raw:
                continue
            value = _local_grad(value, DTensor)
            target = raw[key]
            if value.shape != target.shape:
                raise ValueError(
                    f"Unsloth: optimizer state '{key}' has shape {tuple(value.shape)}, but this rank's "
                    f"shard of the parameter has shape {tuple(target.shape)}."
                )
            if target.dtype == torch.uint8:
                index = key[-1]
                _quantize_into(
                    value,
                    raw[f"qmap{index}"],
                    target,
                    raw[f"absmax{index}"],
                    device = getattr(p, "_local_tensor", p).device,
                    v_floor = key == "state2" and _v_floor_module(p) is not None,
                )
            else:
                target.copy_(value.to(device = target.device, dtype = target.dtype))
        for key in _AUX_KEYS:
            if key not in raw:
                continue
            value = saved.get(key)
            if value is not None:
                value = _local_grad(value, DTensor)
            if value is not None and value.numel() == raw[key].numel():
                raw[key].copy_(value.reshape(raw[key].shape).to(raw[key].device, raw[key].dtype))
                restored = key != "gnorm_vec" or bool(raw[key].any())
            else:
                restored = False
            # An all-zero history is no history (torch's load template hands back zeros): seed it.
            if key == "gnorm_vec" and not restored:
                raw[_GNORM_UNSEEDED] = True
        if not move_to_device:
            # Free this parameter's device state before the next init_state allocates.
            for key, value in raw.items():
                if (
                    torch.is_tensor(value)
                    and value.device.type != "cpu"
                    and not getattr(value, "is_paged", False)
                ):
                    raw[key] = value.cpu()

    def load_state_dict(
        self,
        state_dict,
        *args,
        move_to_device = True,
        **kwargs,
    ):
        """Inverse of state_dict(); also reads exp_avg / exp_avg_sq (a torch Adam checkpoint)."""
        vars(self).pop(_TWIN, None)  # its launch plans hold the old state
        saved_groups = state_dict["param_groups"]
        torch.optim.Optimizer.load_state_dict(self, {"state": {}, "param_groups": saved_groups})
        # Resolve Trainer's per-module overrides (FP32 embeddings) before init_state allocates state.
        if not self.initialized:
            self.check_overrides()
        slots = [
            (group, p, gindex, pindex)
            for gindex, group in enumerate(self.param_groups)
            for pindex, p in enumerate(group["params"])
        ]
        flat_saved = [saved_id for g in saved_groups for saved_id in g["params"]]
        slot_of = dict(zip(flat_saved, slots))
        with torch.no_grad():
            for saved_id, saved in state_dict["state"].items():
                if saved_id in slot_of:
                    self._import_state(*slot_of[saved_id], saved, move_to_device = move_to_device)


# Not methods: portable_resume calls _import_state on a plain (not localized) bitsandbytes optimizer.
def _state_keys(optimizer):
    one_state = getattr(optimizer, "optimizer_name", None) in ONE_STATE_NAMES
    return _STATE_KEYS[:1] if one_state else _STATE_KEYS


def _state_lead(optimizer, key):
    """Leading dims a state key adds in front of the parameter's: AdEMAMix keeps both EMAs in state1."""
    ademamix = getattr(optimizer, "optimizer_name", None) == "ademamix"
    return (2,) if key == "state1" and ademamix else ()


def _shift_placement(placement, by):
    """Moves a Shard / _StridedShard placement `by` dims further on; Replicate / Partial unchanged."""
    from torch.distributed.tensor import Shard

    try:
        from torch.distributed.tensor.placement_types import _StridedShard
    except ImportError:
        _StridedShard = None
    if _StridedShard is not None and isinstance(placement, _StridedShard):
        return _StridedShard(placement.dim + by, split_factor = placement.split_factor)
    if isinstance(placement, Shard):
        return Shard(placement.dim + by)
    return placement


def _shard_numels(shape, world):
    rows = shape[0] if len(shape) else 1
    per_row = 1
    for d in shape[1:]:
        per_row *= d
    chunk = -(-rows // world)
    return [max(0, min(rows, (k + 1) * chunk) - k * chunk) * per_row for k in range(world)]


def _packed_gather_local_ok(optimizer, p, raw):
    DTensor = _dtensor_class()
    local = _local(p, DTensor)
    if local is None or not isinstance(raw, dict):
        return False
    from torch.distributed.tensor import Shard

    if p.device_mesh.ndim != 1 or len(p.placements) != 1:
        return False
    if type(p.placements[0]) is not Shard or p.placements[0].dim != 0 or p.dim() == 0:
        return False
    if (
        _shard_numels(p.shape, p.device_mesh.size())[p.device_mesh.get_local_rank()]
        != local.numel()
    ):
        return False
    for key in _state_keys(optimizer):
        if _state_lead(optimizer, key):
            return False
        index = key[-1]
        value = raw.get(key)
        if value is None:
            if local.numel():
                return False
            continue
        absmax, qmap = raw.get(f"absmax{index}"), raw.get(f"qmap{index}")
        if (
            value.dtype != torch.uint8
            or value.numel() != local.numel()
            or not torch.is_tensor(absmax)
            or absmax.dim() != 1
            or absmax.numel() != -(-local.numel() // _BLOCKSIZE)
            or not torch.is_tensor(qmap)
            or qmap.numel() != 256
        ):
            return False
    return True


def _packed_gather_votes(optimizer, slots, state):
    """Indices of weights every rank can send packed; shards can differ (empty or 32-bit), so the ranks vote."""
    if os.environ.get("UNSLOTH_BNB_PACKED_EXPORT", "1") == "0":
        return set()
    dist = torch.distributed
    if not (dist.is_available() and dist.is_initialized()):
        return set()
    DTensor = _dtensor_class()
    by_mesh = []
    for index in state:
        p = slots[index][0]
        if _local(p, DTensor) is None or p.device_mesh.ndim != 1 or len(p.placements) != 1:
            continue
        flag = _packed_gather_local_ok(optimizer, p, state[index])
        for mesh, entries in by_mesh:
            if mesh is p.device_mesh or mesh == p.device_mesh:
                entries.append((index, flag))
                break
        else:
            by_mesh.append((p.device_mesh, [(index, flag)]))
    chosen = set()
    for mesh, entries in by_mesh:
        device = torch.device(mesh.device_type)
        flags = torch.tensor([int(f) for _, f in entries], dtype = torch.int32, device = device)
        dist.all_reduce(flags, op = dist.ReduceOp.MIN, group = mesh.get_group(0))
        chosen.update(i for (i, _), f in zip(entries, flags.tolist()) if f)
    return chosen


def _gather_supported(group, device):
    """Whether the group's backend has a native gather for `device` (NCCL / RCCL on GPUs, Gloo on the CPU)."""
    try:
        backend = str(torch.distributed.get_backend(group))
    except Exception:
        return False
    names = {part.split(":")[-1].strip().lower() for part in backend.split(",")}
    return ("gloo" if device.type == "cpu" else "nccl") in names and device.type in ("cpu", "cuda")


def _gather_to_cpu(entry, writer_rank = 0):
    """Mirrors torch _gather_state_dict + cpu_offload for one parameter: None except on `writer_rank`."""
    DTensor = _dtensor_class()
    dist = torch.distributed
    keep = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == writer_rank
    out = {}
    for key, value in entry.items():
        if DTensor is not None and isinstance(value, DTensor):
            from torch.distributed.tensor import Replicate

            mesh = value.device_mesh
            if value.device.type != mesh.device_type:
                value = value.to(mesh.device_type)
            value = value.redistribute(
                device_mesh = mesh, placements = [Replicate() for _ in value.placements]
            ).to_local()
            try:
                from torch.distributed._functional_collectives import AsyncCollectiveTensor
            except ImportError:
                AsyncCollectiveTensor = None
            if AsyncCollectiveTensor is not None and isinstance(value, AsyncCollectiveTensor):
                value = value.wait()
        if torch.is_tensor(value):
            value = value.to("cpu") if keep else None
        out[key] = value
    return out


@contextlib.contextmanager
def full_cpu_state_export(optimizer, writer_rank = 0):
    """Offloads each state to `writer_rank` as it is exported; every rank must enter it (collectives)."""
    if not (
        is_local_shard_bnb_optimizer(optimizer)
        or getattr(optimizer, "_unsloth_exports_local_shards", False) is True
    ):
        yield
        return
    optimizer._unsloth_full_cpu_export = True
    optimizer._unsloth_full_cpu_export_rank = int(writer_rank)
    try:
        yield
    finally:
        optimizer._unsloth_full_cpu_export = False
        optimizer._unsloth_full_cpu_export_rank = 0


def _is_stand_in():
    import bitsandbytes
    return getattr(bitsandbytes, "__unsloth_shim__", False)


def _off_default_stream(optimizer):
    devices = {p.device for group in optimizer.param_groups for p in group["params"]}
    for device in devices:
        if device.type == "cpu":
            continue
        if device.type != "cuda":
            return True
        if torch.cuda.current_stream(device) != torch.cuda.default_stream(device):
            return True
    return False


def _sync_device(p):
    try:
        from bitsandbytes.utils import sync_gpu
    except ImportError:
        sync_gpu = None
    if sync_gpu is not None:
        return sync_gpu(p)
    if p.device.type == "cuda":
        torch.cuda.synchronize()
    elif p.device.type == "xpu":
        torch.xpu.synchronize()


@functools.lru_cache(maxsize = None)
def _local_shard_class(cls):
    namespace = {"__module__": cls.__module__}
    hook_step = getattr(torch.optim.Optimizer, "profile_hook_step", None)
    if hook_step is not None:
        # The mixin's step shadows torch's hooked step: re-wrap so step hooks still run once.
        step = hook_step(_LocalShardMixin.step)
        step.hooked = True
        namespace["step"] = step
    return type(cls.__name__, (_LocalShardMixin, cls), namespace)


def localize_bnb_optimizer(optimizer):
    """Make a bitsandbytes optimizer step DTensor local shards (in-place class swap); True when converted."""
    if is_local_shard_bnb_optimizer(optimizer):
        return True
    _restore_stock_bnb_class(optimizer)
    if not supports_local_shards(optimizer):
        return False
    if any(len(s) for s in optimizer.state.values()):
        raise RuntimeError(
            "Unsloth: native FSDP2 got a bitsandbytes optimizer that already holds state for DTensor "
            "parameters; build it after `shard_model(model)` and before training."
        )
    if getattr(optimizer, "optimizer_name", None) == "ademamix":
        # probe the kernel's absmax1 layout now, not inside the first step (get_config reads it)
        for device_type in {
            getattr(p, "_local_tensor", p).device.type
            for g in optimizer.param_groups
            for p in g["params"]
        }:
            _ademamix_flat_absmax(device_type)
    optimizer.__class__ = _local_shard_class(type(optimizer))
    _rebind_scheduler_step(optimizer)
    return True


def _restore_stock_bnb_class(optimizer):
    """Undo the class swap of optimizers/flat_adamw8bit.py: its fused update takes plain tensors only."""
    base = getattr(type(optimizer), "_unsloth_flat_base", None)
    if base is None or not getattr(type(optimizer), "_unsloth_flat_adamw8bit", False):
        return False
    optimizer.__class__ = base
    vars(optimizer).pop("_unsloth_flat_plans", None)
    _rebind_scheduler_step(optimizer)
    return True


def _rebind_scheduler_step(optimizer):
    """A scheduler built before localization wrapped the old class step on the instance; repoint it."""
    wrapped = vars(optimizer).get("step")
    if wrapped is None or not getattr(wrapped, "_wrapped_by_lr_sched", False):
        return
    import weakref

    opt_ref = weakref.ref(optimizer)
    func = type(optimizer).step

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        opt = opt_ref()
        opt._opt_called = True
        return func.__get__(opt, opt.__class__)(*args, **kwargs)

    wrapper._wrapped_by_lr_sched = True
    optimizer.step = wrapper


def rename_optimizer_state_for(optimizer, full_state):
    """Renames Adam moment keys between torch and bitsandbytes, to resume across the two optimizers."""
    states = full_state.get("state") if isinstance(full_state, dict) else None
    if not isinstance(states, dict):
        return full_state
    # torch Adam's exp_avg / exp_avg_sq are bitsandbytes Adam's state1 / state2, not Lion's or AdEMAMix's.
    to_bnb = (
        is_local_shard_bnb_optimizer(optimizer)
        and getattr(optimizer, "optimizer_name", None) == "adam"
    )
    from .portable_resume import _torchao_low_bit

    to_torch = (
        isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW))
        or _torchao_low_bit(optimizer)
        # AdamWBF16 (float32 moments) keeps torch's exp_avg / exp_avg_sq names
        or (
            type(optimizer).__name__ == "AdamWBF16"
            and getattr(optimizer, "_unsloth_moment_dtype", None) == torch.float32
        )
    )
    if not (to_bnb or to_torch):
        return full_state
    renamed = False
    for entry in states.values():
        if not isinstance(entry, dict):
            continue
        for bnb_key, torch_key in _TORCH_ADAM_KEYS.items():
            if to_bnb and torch_key in entry and bnb_key not in entry:
                entry[bnb_key] = entry.pop(torch_key).float()
                renamed = True
            elif to_torch and bnb_key in entry and torch_key not in entry:
                entry[torch_key] = entry.pop(bnb_key)
                renamed = True
        step = entry.get("step")
        if to_bnb and torch.is_tensor(step):
            entry["step"] = int(step.item())
        elif to_torch and step is not None and not torch.is_tensor(step):
            entry["step"] = torch.tensor(float(step))
    if renamed:
        _align_param_group_keys(optimizer, full_state)
    return full_state


def _align_param_group_keys(optimizer, full_state):
    """Keeps shared group keys, drops saved-only ones (torch refuses them); live values fill the rest."""
    saved_groups = full_state.get("param_groups")
    live_groups = getattr(optimizer, "param_groups", None)
    if not isinstance(saved_groups, list) or not live_groups:
        return
    if len(saved_groups) != len(live_groups):
        return  # torch's loader reports the group mismatch itself
    for saved, live in zip(saved_groups, live_groups):
        if not isinstance(saved, dict):
            continue
        for key in [k for k in saved if k != "params" and k not in live]:
            del saved[key]
        for key, value in live.items():
            if key != "params" and key not in saved:
                saved[key] = value
