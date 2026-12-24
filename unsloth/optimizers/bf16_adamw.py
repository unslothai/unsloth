# SPDX-License-Identifier: AGPL-3.0-or-later

import math
import torch
from torch import Tensor
from typing import List

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    _BATCHED_ARGUMENTS = tuple(int(x) for x in triton.__version__.split(".")[:2]) >= (3, 3)

    @triton.jit(do_not_specialize = ["N"])
    def _adamw_tile(
        P,
        G,
        M,
        V,
        STEP,
        LR,
        N,
        SEED,
        OFFSET,
        TILE,
        B1: tl.constexpr,  # beta1
        B2: tl.constexpr,  # beta2
        EPS: tl.constexpr,  # Adam eps
        WD: tl.constexpr,  # weight decay
        BLOCK: tl.constexpr,  # elements per program
    ):
        i = TILE.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = i < N
        p = tl.load(P + i, valid, 0).to(tl.float32)
        g = tl.load(G + i, valid, 0).to(tl.float32)
        m = tl.load(M + i, valid, 0)
        v = tl.load(V + i, valid, 0)
        step = tl.load(STEP)
        lr = tl.load(LR)
        # Not m + (g - m) * (1 - B1): that cancels in fp32 for large g when B1 or B2 is 0.
        m = m * B1 + g * (1.0 - B1)
        v = v * B2 + g * g * (1.0 - B2)
        bc1 = 1.0 - tl.exp(tl.log(B1) * step.to(tl.float32))
        bc2 = 1.0 - tl.exp(tl.log(B2) * step.to(tl.float32))
        p = p * (1.0 - lr * WD) - lr * (m / bc1) / (tl.sqrt(v / bc2) + EPS)
        bits = p.to(tl.uint32, bitcast = True)
        low = bits & 65535
        upper = bits & 4294901760
        random = (
            tl.randint(tl.load(SEED).to(tl.uint64) + step.to(tl.uint64), (i + OFFSET).to(tl.uint32))
            & 65535
        )
        special = (bits & 2139095040) == 2139095040
        rounded = tl.where((random < low) & ~special, upper + 65536, upper)
        # Preserve exceptional values instead of rounding NaN payloads into infinity.
        result = tl.where(special, bits, rounded).to(tl.float32, bitcast = True)
        tl.store(P + i, result.to(tl.bfloat16), valid)
        tl.store(M + i, m, valid)
        tl.store(V + i, v, valid)

    @triton.jit(do_not_specialize = ["sizes", "offsets"])
    def _adamw_batched(
        P,
        G,
        M,
        V,
        STEP,
        SEED,
        LR,
        sizes,
        offsets,
        B1: tl.constexpr,  # beta1
        B2: tl.constexpr,  # beta2
        EPS: tl.constexpr,  # Adam eps
        WD: tl.constexpr,  # weight decay
        BLOCK: tl.constexpr,  # elements per program
    ):
        pid = tl.program_id(0).to(tl.int64)
        start = tl.full((), 0, tl.int64)
        for j in tl.static_range(len(sizes)):
            n = tl.cast(sizes[j], tl.int64)
            offset = tl.cast(offsets[j], tl.int64)
            stop = start + (n + BLOCK - 1) // BLOCK
            if (pid >= start) & (pid < stop):
                _adamw_tile(
                    P[j],
                    G[j],
                    M[j],
                    V[j],
                    STEP[j],
                    LR,
                    n,
                    SEED[j],
                    offset,
                    pid - start,
                    B1,
                    B2,
                    EPS,
                    WD,
                    BLOCK,
                )
            start = stop

    @triton.jit(do_not_specialize = ["N", "OFFSET"])
    def _adamw_single(
        P,
        G,
        M,
        V,
        STEP,
        LR,
        N,
        SEED,
        OFFSET,
        B1: tl.constexpr,  # beta1
        B2: tl.constexpr,  # beta2
        EPS: tl.constexpr,  # Adam eps
        WD: tl.constexpr,  # weight decay
        BLOCK: tl.constexpr,  # elements per program
    ):
        _adamw_tile(
            P,
            G,
            M,
            V,
            STEP,
            LR,
            N,
            SEED,
            OFFSET.to(tl.int64),
            tl.program_id(0),
            B1,
            B2,
            EPS,
            WD,
            BLOCK,
        )

    def _launch(
        p: List[Tensor],
        g: List[Tensor],
        m: List[Tensor],
        v: List[Tensor],
        step: List[Tensor],
        lr: Tensor,
        seed: List[Tensor],
        offsets: List[int],
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
    ) -> None:
        sizes = tuple(x.numel() for x in p)
        tiles = sum((n + 255) // 256 for n in sizes)
        if not tiles:
            return
        with torch.cuda.device(p[0].device):
            if not _BATCHED_ARGUMENTS:
                for pi, gi, mi, vi, si, seedi, oi, n in zip(p, g, m, v, step, seed, offsets, sizes):
                    if n:
                        _adamw_single[((n + 255) // 256,)](
                            pi,
                            gi,
                            mi,
                            vi,
                            si,
                            lr,
                            n,
                            seedi,
                            oi,
                            beta1,
                            beta2,
                            eps,
                            weight_decay,
                            256,
                            enable_fp_fusion = False,
                        )
                return
            _adamw_batched[(tiles,)](
                tuple(p),
                tuple(g),
                tuple(m),
                tuple(v),
                tuple(step),
                tuple(seed),
                lr,
                sizes,
                tuple(offsets),
                beta1,
                beta2,
                eps,
                weight_decay,
                256,
                enable_fp_fusion = False,
            )

    # Keep this fused update opaque so Inductor cannot change its rounding.
    _cuda_update = torch.library.custom_op(
        "unsloth::adamw_bf16_update", mutates_args = {"p", "m", "v"}
    )(_launch)

    @_cuda_update.register_fake
    def _fake_update(p, g, m, v, step, lr, seed, offsets, beta1, beta2, eps, weight_decay):
        return None


def _dtensor_class():
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        try:
            from torch.distributed._tensor import DTensor
        except ImportError:
            return None
    return DTensor


def _from_local_keep_device(local, mesh, placements, shape, stride):
    """DTensor.from_local, except a local shard off the mesh's device type (FSDP2 CPUOffloadPolicy keeps
    shards on the host under a GPU mesh) stays where it is; from_local would move it to the mesh device."""
    DTensor = _dtensor_class()
    if local.device.type == mesh.device_type:
        return DTensor.from_local(
            local, mesh, placements, run_check = False, shape = shape, stride = stride
        )
    try:
        from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
    except ImportError:
        from torch.distributed._tensor._dtensor_spec import DTensorSpec, TensorMeta
    spec = DTensorSpec(
        mesh,
        tuple(placements),
        tensor_meta = TensorMeta(torch.Size(shape), tuple(stride), local.dtype),
    )
    return DTensor(local, spec, requires_grad = False)


def _is_dtensor(t):
    cls = _dtensor_class()
    return cls is not None and isinstance(t, cls)


def _local(t):
    return t._local_tensor if _is_dtensor(t) else t


def _plain_parameter(p):
    return type(p) in (Tensor, torch.nn.Parameter) and p.layout == torch.strided


def _dense_parameter(p):
    """Plain strided tensor, or a DTensor whose local shard is one contiguous run (dim-0 sharding)."""
    if not _is_dtensor(p):
        return _plain_parameter(p)
    local = p._local_tensor
    if not _plain_parameter(local) or local.layout != torch.strided:
        return False
    return _shard_offset(p) is not None


_SHARD_OFFSETS = None


def _shard_offset(p):
    """Flat index of the local shard's first element in the whole tensor, None if not contiguous."""
    global _SHARD_OFFSETS
    if not _is_dtensor(p):
        # Offloaded element range of a larger weight: rounds from its own offset in that weight.
        return getattr(p, "_unsloth_flat_offset", 0)
    if _SHARD_OFFSETS is None:
        from torch.utils.weak import WeakIdKeyDictionary
        _SHARD_OFFSETS = WeakIdKeyDictionary()
    key = (tuple(p.shape), tuple(p.placements), id(p.device_mesh), tuple(p._local_tensor.shape))
    cached = _SHARD_OFFSETS.get(p)
    if cached is not None and cached[0] == key:
        return cached[1]
    offset = _compute_shard_offset(p)
    _SHARD_OFFSETS[p] = (key, offset)
    return offset


def _compute_shard_offset(p):
    try:
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
    except ImportError:
        from torch.distributed._tensor._utils import compute_local_shape_and_global_offset
    shape = tuple(p.shape)
    local_shape, offset = compute_local_shape_and_global_offset(shape, p.device_mesh, p.placements)
    if tuple(local_shape) != tuple(p._local_tensor.shape):
        return None
    if len(shape) == 0:
        return 0
    if tuple(local_shape[1:]) != shape[1:] or any(offset[1:]):
        return None
    return int(offset[0]) * math.prod(shape[1:])


def _ddp_wrapped(model):
    """True for a DistributedDataParallel wrapper, also under another wrapper's ``.module``."""
    try:
        from torch.nn.parallel import DistributedDataParallel
    except ImportError:
        return False
    seen = set()
    while model is not None and id(model) not in seen:
        if isinstance(model, DistributedDataParallel):
            return True
        seen.add(id(model))
        model = getattr(model, "module", None)
    return False


def prepare_bf16_training(model):
    params = [p for p in model.parameters() if p.requires_grad]
    if _ddp_wrapped(model) and any(p.dtype != torch.bfloat16 for p in params):
        # The dtype swap resets each parameter's AccumulateGrad node, so DDP's all-reduce hooks
        # never fire again and every rank silently steps on its own gradients.
        raise ValueError(
            "Unsloth: call prepare_bf16_training before wrapping the model in DistributedDataParallel"
        )
    for p in params:
        if (
            not _plain_parameter(p)
            or p.dtype not in (torch.float32, torch.bfloat16)
            or not p.is_contiguous()
            or p.device.type not in ("cpu", "cuda")
        ):
            raise ValueError(
                "BF16 training requires contiguous plain FP32/BF16 CPU or CUDA parameters "
                "(under FSDP2, call prepare_bf16_training before the model is sharded)"
            )
        if p.grad is not None:
            raise ValueError("Prepare BF16 training before creating gradients")
    with torch.no_grad():
        for p in params:
            p.data = p.data.to(torch.bfloat16)
    return model


_CPU_SKIP_CHUNK = 1 << 22


def _cpu_update(p, g, m, v, step, lr, seed, offset, beta1, beta2, eps, weight_decay):
    generator = torch.Generator(device = "cpu")
    # CPU generators keep only the low 32 seed bits; sr_seed holds the index in the high 32 (splitmix64).
    z = (int(seed) + int(step)) % (2**63 - 1)
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & (2**64 - 1)
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & (2**64 - 1)
    generator.manual_seed((z ^ (z >> 31)) & 0xFFFFFFFF)
    gf = g.float()
    # Not lerp_: MSVC CPU lerp rounds tail elements differently, so shards would miss unsharded bits.
    m.mul_(beta1).add_(gf * (1 - beta1))
    v.mul_(beta2).add_(gf.square() * (1 - beta2))
    t = int(step)
    value = p.float() * (1 - lr * weight_decay)
    value = value - lr * (m / (1 - beta1**t)) / ((v / (1 - beta2**t)).sqrt() + eps)
    bits = value.contiguous().view(torch.int32)
    # Skip the prefix in bounded chunks: CPU draws are sequential, so the shard must consume the same stream.
    skip = int(offset)
    while skip > 0:
        chunk = min(skip, _CPU_SKIP_CHUNK)
        torch.randint(65536, (chunk,), generator = generator, dtype = torch.int32)
        skip -= chunk
    random = torch.randint(65536, (bits.numel(),), generator = generator, dtype = torch.int32).view(
        bits.shape
    )
    upper = bits & -65536
    rounded = upper + ((random < (bits & 65535)).to(torch.int32) << 16)
    special = (bits & 2139095040) == 2139095040
    p.copy_(torch.where(special, bits, rounded).view(torch.float32))


def _moment_like(value, p):
    if not _is_dtensor(p):
        if _is_dtensor(value):
            value = value.full_tensor()
        return value.to(device = p.device, dtype = torch.float32).contiguous()
    if _is_dtensor(value):
        if value.device_mesh != p.device_mesh or tuple(value.placements) != tuple(p.placements):
            value = value.redistribute(p.device_mesh, p.placements)
        local = value._local_tensor
    else:
        local = value.reshape(-1)[_shard_offset(p) : _shard_offset(p) + _local(p).numel()]
        local = local.view(_local(p).shape)
    local = local.to(device = _local(p).device, dtype = torch.float32).contiguous()
    if local.shape != _local(p).shape:
        raise ValueError(
            f"AdamWBF16 state shard has shape {tuple(local.shape)}, but its parameter shard has "
            f"shape {tuple(_local(p).shape)}"
        )
    # Under CPUOffloadPolicy the shard stays on the host with its parameter (from_local would move it to the GPU).
    return _from_local_keep_device(local, p.device_mesh, p.placements, p.shape, p.stride())


def _loaded_moment(value, p, param_id, state_dict, key):
    """FP32 moment for `p`, placed by torch's state policy (offload swaps it during load to keep state on host)."""
    if _is_dtensor(p):
        return _moment_like(value, p)
    if _is_dtensor(value):
        value = value.full_tensor()
    value = value.to(dtype = torch.float32).contiguous()
    # 0-element FP32 stand-in on p's device: the policy keeps FP32 and only picks the device.
    stand_in = torch.empty(0, dtype = torch.float32, device = p.device)
    policy = torch.optim.Optimizer._process_value_according_to_param_policy
    out = policy(stand_in, value, param_id, state_dict["param_groups"], key)
    if out.dtype != torch.float32 or not out.is_contiguous():
        return _moment_like(value, p)
    return out


class AdamWBF16(torch.optim.Optimizer):
    _unsloth_rounds_bf16 = True

    def __init__(
        self,
        params,
        lr = 1e-3,
        betas = (0.9, 0.999),
        eps = 1e-8,
        weight_decay = 0.01,
        *,
        seed = 3407,
    ):
        if any(not math.isfinite(float(x)) or float(x) < 0 for x in (lr, eps, weight_decay)):
            raise ValueError("Invalid learning rate, epsilon or weight decay")
        if not all(0 <= b < 1 for b in betas):
            raise ValueError("Invalid Adam betas")
        super().__init__(
            params, dict(lr = lr, betas = betas, eps = eps, weight_decay = weight_decay, seed = int(seed))
        )
        self._initialize()
        self._ready = True

    def add_param_group(self, param_group):
        param_group = dict(param_group)
        values = param_group["params"]
        values = [values] if isinstance(values, Tensor) else list(values)
        param_group["params"] = values
        for p in values:
            if isinstance(p, Tensor) and not p.requires_grad and p.grad is None:
                continue
            if (
                not isinstance(p, Tensor)
                or not _dense_parameter(p)
                or p.dtype != torch.bfloat16
                or not _local(p).is_contiguous()
                or p.device.type not in ("cpu", "cuda")
                or p.numel() > 2**32
            ):
                raise ValueError(
                    "AdamWBF16 requires dense contiguous BF16 parameters with <=2**32 elements "
                    "(plain tensors or dim-0 sharded DTensors)"
                )
            if p.device.type == "cuda" and triton is None:
                raise RuntimeError("CUDA AdamWBF16 requires Triton")
        group = {**self.defaults, **param_group}
        if any(
            not math.isfinite(float(group[k])) or float(group[k]) < 0
            for k in ("lr", "eps", "weight_decay")
        ):
            raise ValueError("Invalid AdamW hyperparameters")
        if len(group["betas"]) != 2 or not all(0 <= b < 1 for b in group["betas"]):
            raise ValueError("Invalid Adam betas")
        super().add_param_group(param_group)
        if hasattr(self, "_ready"):
            self._initialize()

    # Element-wise, keyed by flat index: state offload may step a weight in ranges, bit identical.
    _unsloth_tileable_step = True
    _unsloth_moment_dtype = torch.float32

    def _unsloth_initialize_on_host(self, empty):
        """_initialize, with device weights' new state in host buffers from empty(param, key, shape, dtype)."""
        self._initialize(empty)

    def _initialize(self, empty = None):
        params = [
            p
            for group in self.param_groups
            for p in group["params"]
            if p.requires_grad or p.grad is not None
        ]
        for p in params:
            if (
                not _dense_parameter(p)
                or p.dtype != torch.bfloat16
                or not _local(p).is_contiguous()
            ):
                raise ValueError("AdamWBF16 requires contiguous plain BF16 parameters")
            if p.device.type not in ("cpu", "cuda"):
                raise ValueError("AdamWBF16 supports CPU and CUDA only")
            if p.device.type == "cuda" and triton is None:
                raise RuntimeError("CUDA AdamWBF16 requires Triton")
        index = 0
        for group in self.param_groups:
            device = torch.device("cpu")
            for p in group["params"]:
                if p.requires_grad or p.grad is not None:
                    device = p.device
                    break
            group["lr"] = torch.as_tensor(group["lr"], dtype = torch.float32, device = device)
            for p in group["params"]:
                if p.grad is None:
                    index += 1
                    continue
                state = self.state[p]
                seed = (int(group["seed"]) + (index << 32)) % (2**63 - 1)
                if (
                    not state
                    and empty is not None
                    and p.device.type != "cpu"
                    and not _is_dtensor(p)
                ):
                    state.update(
                        step = empty(p, "step", (), torch.int64).zero_(),
                        exp_avg = empty(p, "exp_avg", p.shape, torch.float32).zero_(),
                        exp_avg_sq = empty(p, "exp_avg_sq", p.shape, torch.float32).zero_(),
                        sr_seed = empty(p, "sr_seed", (), torch.int64).fill_(seed),
                    )
                if not state:
                    state.update(
                        step = torch.zeros((), device = p.device, dtype = torch.int64),
                        exp_avg = torch.zeros_like(p, dtype = torch.float32),
                        exp_avg_sq = torch.zeros_like(p, dtype = torch.float32),
                        sr_seed = torch.tensor(
                            seed,
                            device = p.device,
                            dtype = torch.int64,
                        ),
                    )
                index += 1

    @torch.no_grad()
    def step(self, closure = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                g = p.grad
                if not p.requires_grad and g is None:
                    continue
                if (
                    not _dense_parameter(p)
                    or p.dtype != torch.bfloat16
                    or not _local(p).is_contiguous()
                ):
                    raise ValueError("AdamWBF16 requires contiguous plain BF16 parameters")
                if g is not None and (
                    _is_dtensor(g) != _is_dtensor(p)
                    or not _dense_parameter(g)
                    or g.dtype != torch.bfloat16
                    or not _local(g).is_contiguous()
                    or _local(g).shape != _local(p).shape
                    or (_is_dtensor(p) and tuple(g.placements) != tuple(p.placements))
                ):
                    raise ValueError("AdamWBF16 requires dense contiguous BF16 gradients")
        if any(
            p.grad is not None and not self.state.get(p)
            for group in self.param_groups
            for p in group["params"]
        ):
            self._initialize()
        for group in self.param_groups:
            by_device = {}
            for p in group["params"]:
                if p.grad is not None:
                    by_device.setdefault(p.device, []).append(p)
            for device, params in by_device.items():
                lr = torch.as_tensor(group["lr"], dtype = torch.float32, device = device)
                torch._foreach_add_([self.state[p]["step"] for p in params], 1)
                if device.type == "cpu":
                    for p in params:
                        state = self.state[p]
                        _cpu_update(
                            _local(p),
                            _local(p.grad),
                            _local(state["exp_avg"]),
                            _local(state["exp_avg_sq"]),
                            state["step"],
                            lr,
                            state["sr_seed"],
                            _shard_offset(p),
                            *group["betas"],
                            group["eps"],
                            group["weight_decay"],
                        )
                    continue
                small, large = [], []
                for p in params:
                    (small if _local(p).numel() <= 65536 else large).append(p)
                for width, bucket in ((32, small), (8, large)):
                    for start in range(0, len(bucket), width):
                        batch = bucket[start : start + width]
                        states = [self.state[p] for p in batch]
                        update = _cuda_update if torch.compiler.is_compiling() else _launch
                        update(
                            [_local(p) for p in batch],
                            [_local(p.grad) for p in batch],
                            [_local(state["exp_avg"]) for state in states],
                            [_local(state["exp_avg_sq"]) for state in states],
                            [state["step"] for state in states],
                            lr,
                            [state["sr_seed"] for state in states],
                            [_shard_offset(p) for p in batch],
                            *group["betas"],
                            group["eps"],
                            group["weight_decay"],
                        )
                        if not torch.compiler.is_compiling():
                            torch.autograd.graph.increment_version([_local(p) for p in batch])
                            dtensors = [p for p in batch if _is_dtensor(p)]
                            if dtensors:
                                torch.autograd.graph.increment_version(dtensors)
        return loss

    def load_state_dict(self, state_dict):
        saved = state_dict
        live_seeds = [g.get("seed", self.defaults["seed"]) for g in self.param_groups]
        # torch casts every floating state tensor to its parameter's dtype (BF16 here) on its device. The FP32
        # moments are rebuilt below from the saved values, so torch gets the state without them: no discarded
        # BF16 copy of every moment (4 bytes per parameter at once, the resume's peak on a full-state load).
        light = dict(state_dict)
        light["state"] = {
            key: (
                {name: v for name, v in value.items() if name in ("step", "sr_seed")}
                if isinstance(value, dict)
                else value
            )
            for key, value in state_dict["state"].items()
        }
        super().load_state_dict(light)
        index = 0
        for group, original_group, live_seed in zip(
            self.param_groups, saved["param_groups"], live_seeds
        ):
            if "seed" not in original_group:
                group["seed"] = live_seed
            for p, old_id in zip(group["params"], original_group["params"]):
                original = saved["state"].get(old_id)
                if original is None:
                    index += 1
                    continue
                state = self.state[p]
                # The CUDA kernel indexes moments by the parameter's element count and reads step / seed as scalars,
                # so a mismatched checkpoint must fail here, not read and write out of bounds on the next step.
                for name in ("exp_avg", "exp_avg_sq"):
                    if tuple(original[name].shape) != tuple(p.shape):
                        raise ValueError(
                            f"AdamWBF16 state {name} has shape {tuple(original[name].shape)}, "
                            f"but its parameter has shape {tuple(p.shape)}"
                        )
                step = original["step"]
                if torch.is_tensor(step):
                    if step.numel() != 1:
                        raise ValueError("AdamWBF16 state step must be a single value")
                    step_tensor = step.to(device = p.device, dtype = torch.int64)
                else:
                    step_tensor = torch.tensor(int(step), device = p.device, dtype = torch.int64)
                if "sr_seed" in original:
                    seed_value = original["sr_seed"]
                    if torch.is_tensor(seed_value):
                        if seed_value.numel() != 1:
                            raise ValueError("AdamWBF16 state sr_seed must be a single value")
                        sr_seed_tensor = seed_value.to(device = p.device, dtype = torch.int64)
                    else:
                        sr_seed_tensor = torch.tensor(
                            int(seed_value), device = p.device, dtype = torch.int64
                        )
                else:
                    # Resumed from another optimizer: same seed formula as _initialize().
                    sr_seed_tensor = torch.tensor(
                        (int(group["seed"]) + (index << 32)) % (2**63 - 1),
                        device = p.device,
                        dtype = torch.int64,
                    )
                for name in ("exp_avg", "exp_avg_sq"):
                    state[name] = _loaded_moment(original[name], p, old_id, saved, name)
                state["step"] = step_tensor
                state["sr_seed"] = sr_seed_tensor
                index += 1
        self._initialize()
