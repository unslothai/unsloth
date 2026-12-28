# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Float8Tensor subclass FSDP2 can shard: adds block-safe dim-0 splits and an all-gather hook torchao lacks."""

import torch

__all__ = [
    "float8_tensor_class",
    "shardable_float8_class",
    "is_shardable_float8",
    "float8_shard_problem",
    "make_float8_shardable",
    "gather_full_float8",
    "plain_float8_state",
]


def float8_tensor_class():
    try:
        from torchao.quantization import Float8Tensor
    except Exception:
        return None
    return Float8Tensor


def _rows_per_scale(qdata, scale):
    if not isinstance(scale, torch.Tensor) or scale.dim() != qdata.dim() or qdata.dim() == 0:
        return None
    rows, srows = qdata.shape[0], scale.shape[0]
    if srows <= 0 or rows % srows:
        return None
    return rows // srows


def _attrs(t):
    return (
        list(t.block_size) if t.block_size is not None else None,
        t.mm_config,
        t.act_quant_kwargs,
        t.kernel_preference,
    )


def _make(cls, qdata, scale, attrs, dtype):
    block_size, mm_config, act_quant_kwargs, kernel_preference = attrs
    if block_size is not None:
        block_size = [min(int(b), int(s)) for b, s in zip(block_size, qdata.shape)] + list(
            block_size[qdata.dim() :]
        )
    return cls(
        qdata,
        scale,
        block_size,
        mm_config,
        act_quant_kwargs,
        kernel_preference,
        dtype = dtype,
    )


def _contiguous_strides(size):
    strides = []
    acc = 1
    for s in reversed(list(size)):
        strides.insert(0, acc)
        acc *= max(int(s), 1)
    return strides


_CLASS = [None]


def shardable_float8_class():
    if _CLASS[0] is not None:
        return _CLASS[0]
    base = float8_tensor_class()
    if base is None:
        return None
    aten = torch.ops.aten
    base_dispatch = base.__dict__.get("__torch_dispatch__", None)
    if base_dispatch is None:
        for klass in base.__mro__:
            if "__torch_dispatch__" in klass.__dict__:
                base_dispatch = klass.__dict__["__torch_dispatch__"]
                break
    base_dispatch = getattr(base_dispatch, "__func__", base_dispatch)

    def _split(cls, func, args, kwargs):
        self, size = args[0], args[1]
        dim = args[2] if len(args) > 2 else kwargs.get("dim", 0)
        if dim != 0 or not isinstance(size, int):
            return NotImplemented
        r = _rows_per_scale(self.qdata, self.scale)
        if r is None or size % r:
            raise NotImplementedError(
                f"Unsloth: a dim-0 split of {size} rows would cut a float8 scale block of {r} rows"
            )
        codes = aten.split.Tensor(self.qdata, size, 0)
        scales = aten.split.Tensor(self.scale, size // r, 0)
        attrs = _attrs(self)
        return tuple(_make(cls, q, s, attrs, self.dtype) for q, s in zip(codes, scales))

    def _slice(cls, func, args, kwargs):
        self = args[0]
        dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
        start = args[2] if len(args) > 2 else kwargs.get("start", None)
        end = args[3] if len(args) > 3 else kwargs.get("end", None)
        step = args[4] if len(args) > 4 else kwargs.get("step", 1)
        if dim != 0 or step != 1:
            return NotImplemented
        rows = self.qdata.shape[0]
        start = 0 if start is None else max(0, min(int(start), rows))
        end = rows if end is None else max(start, min(int(end), rows))
        r = _rows_per_scale(self.qdata, self.scale)
        if r is None or start % r or (end % r and end != rows):
            raise NotImplementedError(
                f"Unsloth: a dim-0 slice [{start}:{end}] would cut a float8 scale block of {r} rows"
            )
        codes = aten.slice.Tensor(self.qdata, 0, start, end, 1)
        scale = aten.slice.Tensor(self.scale, 0, start // r, -(-end // r), 1)
        return _make(cls, codes, scale, _attrs(self), self.dtype)

    def _new_zeros(cls, func, args, kwargs):
        self, size = args[0], list(args[1])
        r = _rows_per_scale(self.qdata, self.scale)
        if r is None or len(size) != self.qdata.dim() or size[0] % r:
            raise NotImplementedError(
                f"Unsloth: new_zeros({size}) does not hold whole float8 scale blocks of {r} rows"
            )
        device = kwargs.get("device", None) or self.qdata.device
        codes = torch.zeros(size, dtype = self.qdata.dtype, device = device)
        scale = torch.zeros(
            [size[0] // r, *self.scale.shape[1:]], dtype = self.scale.dtype, device = device
        )
        return _make(cls, codes, scale, _attrs(self), self.dtype)

    def _copy(cls, func, args, kwargs):
        dst, src = args[0], args[1]
        if not isinstance(src, base):
            raise NotImplementedError(
                "Unsloth: copy_ into a float8 weight needs a Float8Tensor source"
            )
        dst.qdata.copy_(src.qdata)
        dst.scale.copy_(src.scale)
        return dst

    def _view(cls, func, args, kwargs):
        self, size = args[0], list(args[1])
        if size == [-1] or (len(size) == 1 and size[0] == self.numel()):
            # FSDP2's flat handle on the padded shard: with all-gather extensions it is never read.
            return _make(cls, self.qdata.view(-1), self.scale, _attrs(self), self.dtype)
        if len(size) == self.dim() and all(a == b or a == -1 for a, b in zip(size, self.shape)):
            # torchao 0.15's view recomputes the scale shape from a shortened block_size: alias instead.
            return _make(cls, self.qdata, self.scale, _attrs(self), self.dtype)
        return NotImplemented

    def _as_strided(cls, func, args, kwargs):
        self, size, stride = args[0], list(args[1]), list(args[2])
        offset = args[3] if len(args) > 3 else kwargs.get("storage_offset", 0)
        if size == list(self.shape) and stride == _contiguous_strides(size) and offset in (0, None):
            return _make(cls, self.qdata, self.scale, _attrs(self), self.dtype)
        return NotImplemented

    def _all_gather(cls, func, args, kwargs):
        # DTensor.full_tensor (get_model_state_dict): codes as bytes and scales, gathered on dim 0.
        self, group_size, group_name = args[0], args[1], args[2]
        wait = torch.ops._c10d_functional.wait_tensor.default
        codes = wait(func(self.qdata.contiguous().view(torch.uint8), group_size, group_name))
        scale = wait(func(self.scale.contiguous(), group_size, group_name))
        return _make(cls, codes.view(self.qdata.dtype), scale, _attrs(self), self.dtype)

    def _wait(cls, func, args, kwargs):
        return args[0]

    handlers = {
        aten.split.Tensor: _split,
        aten.slice.Tensor: _slice,
        aten.new_zeros.default: _new_zeros,
        aten.copy_.default: _copy,
        aten.view.default: _view,
        aten.as_strided.default: _as_strided,
    }
    c10d = getattr(torch.ops, "_c10d_functional", None)
    if c10d is not None and hasattr(c10d, "all_gather_into_tensor"):
        handlers[c10d.all_gather_into_tensor.default] = _all_gather
        handlers[c10d.wait_tensor.default] = _wait
        if hasattr(c10d, "_wrap_tensor_autograd"):
            handlers[c10d._wrap_tensor_autograd.default] = _wait

    class ShardableFloat8Tensor(base):
        @classmethod
        def __torch_dispatch__(
            cls,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            kwargs = kwargs or {}
            handler = handlers.get(func)
            if handler is not None:
                out = handler(cls, func, args, kwargs)
                if out is not NotImplemented:
                    return out
            return base_dispatch(base, func, types, args, kwargs)

        def fsdp_pre_all_gather(
            self,
            mesh,
            outer_size = None,
            outer_stride = None,
            module = None,
            mp_policy = None,
        ):
            # Codes as bytes: gloo has no float8 dtype.
            return (self.qdata.contiguous().view(torch.uint8), self.scale.contiguous()), (
                self.qdata.dtype,
                _attrs(self),
                self.dtype,
            )

        def fsdp_post_all_gather(
            self,
            all_gather_outputs,
            metadata,
            param_dtype,
            *,
            out = None,
        ):
            codes, scale = all_gather_outputs
            code_dtype, attrs, dtype = metadata
            if out is not None:
                # Later steps: FSDP2 reallocated the same output storage the weight views.
                return
            qdata = codes.view(code_dtype)
            return _make(type(self), qdata, scale, attrs, dtype), (codes, scale)

    ShardableFloat8Tensor.__module__ = __name__
    ShardableFloat8Tensor.__qualname__ = "ShardableFloat8Tensor"
    globals()["ShardableFloat8Tensor"] = ShardableFloat8Tensor
    _CLASS[0] = ShardableFloat8Tensor
    return ShardableFloat8Tensor


def is_shardable_float8(t):
    cls = _CLASS[0]
    if cls is None:
        return False
    return isinstance(getattr(t, "_local_tensor", t), cls)


def float8_shard_problem(param, world):
    if shardable_float8_class() is None:
        return "torchao has no Float8Tensor"
    base = float8_tensor_class()
    if type(param) is not base and not is_shardable_float8(param):
        return f"{type(param).__name__} is not a plain torchao Float8Tensor"
    if param.requires_grad:
        return "it is trainable"
    qdata, scale = getattr(param, "qdata", None), getattr(param, "scale", None)
    if not isinstance(qdata, torch.Tensor) or qdata.dim() not in (2, 3):
        return "only 2D / 3D weights"
    if qdata.device.type == "meta" or not qdata.is_contiguous() or not scale.is_contiguous():
        return "non-contiguous or meta codes / scales"
    if qdata.element_size() != 1:
        return f"codes of {qdata.dtype}"
    r = _rows_per_scale(qdata, scale)
    if r is None:
        return f"its scale {tuple(scale.shape)} does not tile dim 0 of {tuple(qdata.shape)}"
    world = max(int(world), 1)
    if qdata.shape[0] % (world * r):
        return f"dim 0 ({qdata.shape[0]}) is not a multiple of {world} ranks x {r} rows per scale block"
    return None


def make_float8_shardable(model, params):
    cls = shardable_float8_class()
    if cls is None or not params:
        return {}
    wanted = {id(p) for p in params}
    swapped = {}
    for module in model.modules():
        for name, p in list(module._parameters.items()):
            if p is None or id(p) not in wanted:
                continue
            new = swapped.get(id(p))
            if new is None:
                data = p if not isinstance(p, torch.nn.Parameter) else p.data
                local = _make(cls, data.qdata, data.scale, _attrs(data), data.dtype)
                new = torch.nn.Parameter(local, requires_grad = False)
                for key, value in getattr(p, "__dict__", {}).items():
                    if key.startswith("_unsloth_fsdp2"):
                        continue
                    try:
                        setattr(new, key, value)
                    except Exception:
                        pass
                swapped[id(p)] = new
            module._parameters[name] = new
    return swapped


def gather_full_float8(param, DTensor):
    local = param.to_local()
    mesh, placements = param.device_mesh, param.placements
    device = local.qdata.device
    if device.type == "cpu" and mesh.device_type != "cpu":
        module = getattr(torch, mesh.device_type)
        device = torch.device(mesh.device_type, module.current_device())
    codes = local.qdata.contiguous().view(torch.uint8).to(device)
    scale = local.scale.contiguous().to(device)
    world = 1
    for i, placement in enumerate(placements):
        if getattr(placement, "dim", None) == 0 and placement.is_shard():
            world *= mesh.size(i)

    def _full(t):
        shape = list(t.shape)
        shape[0] = shape[0] * world
        return DTensor.from_local(
            t, mesh, placements, shape = torch.Size(shape), stride = tuple(_contiguous_strides(shape))
        ).full_tensor()

    full_codes = _full(codes).view(local.qdata.dtype)
    full_scale = _full(scale)
    base = float8_tensor_class()
    return _make(base, full_codes, full_scale, _attrs(local), local.dtype)


def plain_float8_state(state):
    """Full state dict values as plain Float8Tensor: the subclass is defined lazily, so a pickle naming it fails to load."""
    if _CLASS[0] is None:
        return state
    base = float8_tensor_class()
    for k, v in state.items():
        if isinstance(v, _CLASS[0]):
            state[k] = _make(base, v.qdata, v.scale, _attrs(v), v.dtype)
    return state
