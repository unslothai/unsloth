# SPDX-License-Identifier: AGPL-3.0-or-later

import math

import torch

__all__ = [
    "UnslothMuon",
    "muon_param_groups",
    "zeropower_via_newtonschulz",
]

DEFAULT_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
DEFAULT_NS_STEPS = 5
DEFAULT_EPS = 1e-7
_ADJUST_LR_FNS = (None, "original", "match_rms_adamw", "spectral_unclamped")
_MAX_STACK_BYTES = 128 << 20


def _adjust_lr(lr, adjust_lr_fn, shape):
    A, B = shape[-2:]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        ratio = math.sqrt(max(1, A / B))
    elif adjust_lr_fn == "match_rms_adamw":
        ratio = 0.2 * math.sqrt(max(A, B))
    elif adjust_lr_fn == "spectral_unclamped":
        ratio = math.sqrt(A / B)
    else:
        ratio = 1.0
    return lr * ratio


class _fp16_accumulation:
    def __init__(self, enabled):
        matmul = torch.backends.cuda.matmul
        self.enabled = enabled and hasattr(matmul, "allow_fp16_accumulation")

    def __enter__(self):
        if self.enabled:
            self.restore = torch.backends.cuda.matmul.allow_fp16_accumulation
            torch.backends.cuda.matmul.allow_fp16_accumulation = True

    def __exit__(self, *exc):
        if self.enabled:
            torch.backends.cuda.matmul.allow_fp16_accumulation = self.restore


def _zeropower_2d(
    grad,
    ns_coefficients,
    ns_steps,
    eps,
    dtype = torch.bfloat16,
    fp16_accumulate = False,
):
    a, b, c = ns_coefficients
    tall = grad.size(0) > grad.size(1)
    if dtype == torch.float16:
        # Normalize in float32 first: small momenta would flush to zero in float16.
        ortho_grad = grad.float()
        ortho_grad = (ortho_grad / ortho_grad.norm().clamp(min = eps)).half()
        if tall:
            ortho_grad = ortho_grad.T
    else:
        ortho_grad = grad.to(dtype)
        if ortho_grad is grad:
            # Clone: in-place normalize would rescale the momentum buffer (nesterov off).
            ortho_grad = ortho_grad.clone()
        if tall:
            ortho_grad = ortho_grad.T
        ortho_grad.div_(ortho_grad.norm().clamp(min = eps))
    with _fp16_accumulation(fp16_accumulate and dtype == torch.float16):
        for _ in range(ns_steps):
            gram_matrix = ortho_grad @ ortho_grad.T
            gram_update = torch.addmm(gram_matrix, gram_matrix, gram_matrix, beta = b, alpha = c)
            ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta = a)
    if tall:
        ortho_grad = ortho_grad.T
    return ortho_grad


def zeropower_via_newtonschulz(
    X,
    ns_coefficients,
    ns_steps,
    eps,
    dtype = torch.bfloat16,
    fp16_accumulate = False,
):
    if ns_steps >= 100:
        raise ValueError("Number of steps must be less than 100 for computational efficiency")
    if X.ndim not in (2, 3):
        raise ValueError("Muon orthogonalizes 2-D matrices or 3-D stacks of matrices")
    if X.ndim == 2:
        return _zeropower_2d(X, ns_coefficients, ns_steps, eps, dtype, fp16_accumulate)
    if X.size(0) == 1:
        return _zeropower_2d(
            X[0], ns_coefficients, ns_steps, eps, dtype, fp16_accumulate
        ).unsqueeze(0)
    return _zeropower_stack(
        [X], ns_coefficients, ns_steps, eps, dtype, fp16_accumulate, owned = False
    )


def _zeropower_stack(holder, ns_coefficients, ns_steps, eps, dtype, fp16_accumulate, owned):
    """Batched Newton-Schulz on holder.pop(). owned: the stack is a scratch buffer only this call holds, so it is
    normalized in place and freed as soon as possible (one stack less of workspace)."""
    X = holder.pop()
    a, b, c = ns_coefficients
    transpose = X.size(-2) > X.size(-1)
    # float16 normalizes in float32 first, so momenta below the float16 range do not flush to zero.
    Y = X.float() if dtype == torch.float16 else X.to(dtype)
    own = owned and Y is X
    del X
    norm = torch.linalg.vector_norm(Y, dim = (-2, -1), keepdim = True).clamp(min = eps)
    Y = Y.div_(norm) if own else Y / norm
    del norm
    if dtype == torch.float16:
        Y = Y.half()
    if transpose:
        Y = Y.mT
    with _fp16_accumulation(fp16_accumulate and dtype == torch.float16):
        for _ in range(ns_steps):
            A = torch.bmm(Y, Y.mT)
            B = torch.baddbmm(A, A, A, beta = b, alpha = c)
            del A
            Y = torch.baddbmm(Y, B, Y, beta = a)
            del B
    if transpose:
        Y = Y.mT
    return Y


def _orthogonalize_owned(holder, ns_coefficients, ns_steps, eps, dtype, fp16_accumulate):
    """The step's Newton-Schulz on a scratch stack (holder = [X]) nothing else references."""
    if holder[0].size(0) == 1:
        return _zeropower_2d(
            holder.pop()[0], ns_coefficients, ns_steps, eps, dtype, fp16_accumulate
        ).unsqueeze(0)
    return _zeropower_stack(
        holder, ns_coefficients, ns_steps, eps, dtype, fp16_accumulate, owned = True
    )


_BIG_MATRIX_NUMEL = 1 << 20


# GPUs with fewer SMs than this (L4: 58) ran batched bf16 Newton-Schulz of big matrices slower than one matmul per
# matrix (Qwen3-0.6B full finetune, L4: optimizer step 454-491 ms at 128 MiB stacks vs 318 ms per matrix, 339 ms at
# 8 MiB); larger ones gain from it (A100: 80 vs 105 ms, RTX PRO 6000: 59 vs 77 ms at 128 MiB).
_SMALL_GPU_SMS = 80
_SMALL_GPU_STACK_BYTES = 8 << 20
_STACK_BYTES = {}


def _stack_bytes(device):
    key = str(device)
    if key not in _STACK_BYTES:
        cap = _MAX_STACK_BYTES
        if device.type == "cuda":
            try:
                sms = torch.cuda.get_device_properties(device).multi_processor_count
                if sms < _SMALL_GPU_SMS:
                    cap = min(cap, _SMALL_GPU_STACK_BYTES)
            except Exception:
                pass
        _STACK_BYTES[key] = cap
    # _MAX_STACK_BYTES set lower (tests, a user) still wins.
    return min(_STACK_BYTES[key], _MAX_STACK_BYTES)


def _per_matrix_device(device):
    return (
        device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device)[0] < 8
    )


def _ns_dtype(device, ns_dtype):
    if ns_dtype is not None:
        return ns_dtype
    if device.type == "cpu":
        return torch.float32
    if (
        device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device)[0] < 8
    ):
        return torch.float16
    return torch.bfloat16


def _is_muon_shape(p):
    return p.ndim in (2, 3)


def _embedding_weight_ids(model):
    ids = set()
    for owner in (model, getattr(model, "module", None)):
        if owner is None:
            continue
        for getter in ("get_input_embeddings", "get_output_embeddings"):
            try:
                weight = getattr(getattr(owner, getter)(), "weight", None)
            except Exception:
                continue
            if weight is not None:
                ids.add(id(weight))
        weight = getattr(getattr(owner, "lm_head", None), "weight", None)
        if weight is not None:
            ids.add(id(weight))
    return ids


_ADAMW_NAME_HINTS = ("embed", "lm_head", "wte", "wpe", "modules_to_save")
_NORM_TYPES = (
    torch.nn.LayerNorm,
    torch.nn.GroupNorm,
    torch.nn.modules.batchnorm._NormBase,
    getattr(torch.nn, "RMSNorm", torch.nn.LayerNorm),
)


def _is_norm(module):
    return isinstance(module, _NORM_TYPES) or "norm" in type(module).__name__.lower()


def _adamw_only_ids(model, legacy = False):
    # legacy: routing from before norms and biases moved to AdamW, for old checkpoints.
    ids = set(_embedding_weight_ids(model))
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding) or (not legacy and _is_norm(module)):
            ids.update(id(p) for p in module.parameters(recurse = False))
    for name, p in model.named_parameters():
        lowered = name.lower()
        if any(hint in lowered for hint in _ADAMW_NAME_HINTS) or (
            not legacy and lowered.endswith("bias")
        ):
            ids.add(id(p))
    return ids


class _AdamwIds(frozenset):
    legacy = None


def muon_param_groups(
    model,
    weight_decay = 0.0,
    decay_parameter_names = None,
    adamw_param_ids = (),
):
    adamw_ids = set(adamw_param_ids) | _adamw_only_ids(model)
    if decay_parameter_names is not None:
        decay_parameter_names = set(decay_parameter_names)
    buckets = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        muon = _is_muon_shape(p) and id(p) not in adamw_ids
        decay = decay_parameter_names is None or name in decay_parameter_names
        buckets.setdefault((muon, decay), []).append(p)
    groups = []
    for (muon, decay), params in sorted(
        buckets.items(), key = lambda kv: (not kv[0][0], not kv[0][1])
    ):
        groups.append(
            {
                "params": params,
                "use_muon": muon,
                "weight_decay": weight_decay if decay else 0.0,
            }
        )
    return groups


class UnslothMuon(torch.optim.Optimizer):
    _unsloth_muon_sr = True

    def __init__(
        self,
        params,
        lr = 1e-3,
        weight_decay = 0.1,
        momentum = 0.95,
        nesterov = True,
        ns_coefficients = DEFAULT_NS_COEFFICIENTS,
        eps = DEFAULT_EPS,
        ns_steps = DEFAULT_NS_STEPS,
        adjust_lr_fn = "match_rms_adamw",
        adamw_betas = (0.9, 0.999),
        adamw_eps = 1e-8,
        adamw_lr = None,
        adamw_param_ids = (),
        batched = True,
        ns_dtype = None,
        ns_fp16_accumulate = False,
        require_muon = False,
    ):
        if isinstance(lr, torch.Tensor) and lr.numel() != 1:
            raise ValueError("Tensor lr must be 1-element")
        if not 0.0 <= lr:
            raise ValueError(f"Learning rate should be >= 0 but is: {lr}")
        if not 0.0 <= momentum:
            raise ValueError(f"momentum should be >= 0 but is: {momentum}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"weight decay should be >= 0 but is: {weight_decay}")
        if adjust_lr_fn not in _ADJUST_LR_FNS:
            raise ValueError(f"Adjust learning rate function {adjust_lr_fn} is not supported")
        if len(ns_coefficients) != 3:
            raise ValueError("Coefficients must be a tuple of exactly 3 values")
        if ns_steps >= 100:
            raise ValueError("Number of steps must be less than 100 for computational efficiency")
        self.batched = batched
        self.ns_dtype = ns_dtype
        self.ns_fp16_accumulate = ns_fp16_accumulate
        muon_defaults = {
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_coefficients": tuple(ns_coefficients),
            "eps": eps,
            "ns_steps": ns_steps,
            "adjust_lr_fn": adjust_lr_fn,
        }
        adamw_defaults = {
            "betas": tuple(adamw_betas),
            "eps": adamw_eps,
            "amsgrad": False,
            "maximize": False,
        }
        if adamw_lr is not None:
            adamw_defaults["lr"] = adamw_lr
        adamw_ids = set(adamw_param_ids)
        legacy_ids = getattr(adamw_param_ids, "legacy", None)
        legacy_layout = []
        self._route_defaults = {True: dict(muon_defaults), False: dict(adamw_defaults)}
        self._adamw_ids = adamw_ids

        if isinstance(params, torch.Tensor):
            raise TypeError(
                "params argument given to the optimizer should be an iterable of Tensors or dicts"
            )
        params = list(params)
        if params and not isinstance(params[0], dict):
            params = [{"params": params}]
        groups = []
        for group in params:
            group = dict(group)
            members = group.pop("params")
            members = [members] if isinstance(members, torch.Tensor) else list(members)
            if "use_muon" in group:
                split = {bool(group.pop("use_muon")): members}
                legacy_split = split
            else:
                split = {True: [], False: []}
                legacy_split = {True: [], False: []}
                for p in members:
                    split[_is_muon_shape(p) and id(p) not in adamw_ids].append(p)
                    old = legacy_ids if legacy_ids is not None else adamw_ids
                    legacy_split[_is_muon_shape(p) and id(p) not in old].append(p)
            legacy_layout += [(m, legacy_split[m]) for m in (True, False) if legacy_split.get(m)]
            for use_muon in (True, False):
                members = split.get(use_muon)
                if not members:
                    continue
                routed = dict(muon_defaults if use_muon else adamw_defaults)
                routed.update(group)
                if use_muon:
                    bad = [tuple(p.shape) for p in members if not _is_muon_shape(p)]
                    if bad:
                        raise ValueError(
                            f"Unsloth: Muon takes 2-D matrices and 3-D stacks of matrices, got shapes {bad[:4]}. "
                            "Put these parameters in a group with use_muon = False (AdamW)."
                        )
                routed["use_muon"] = use_muon
                routed["params"] = members
                groups.append(routed)
        if not groups:
            raise ValueError("optimizer got an empty parameter list")
        if require_muon and not any(group["use_muon"] for group in groups):
            raise ValueError(
                "Unsloth: optim = 'muon' found no trainable 2-D or 3-D hidden weight, so every parameter "
                "would train with AdamW. Under FSDP1 parameters arrive flattened; train on one GPU or with "
                "DDP, or pick another optim."
            )
        defaults = {"lr": lr, "weight_decay": weight_decay}
        super().__init__(groups, defaults)
        layout = [len(m) for _, m in legacy_layout]
        self._legacy_layout = (
            legacy_layout if layout != [len(g["params"]) for g in groups] else None
        )

    def __setstate__(self, state):
        super().__setstate__(state)
        self.__dict__.setdefault("batched", True)
        self.__dict__.setdefault("ns_dtype", None)
        self.__dict__.setdefault("ns_fp16_accumulate", False)
        self.__dict__.setdefault("_adamw_ids", set())
        self.__dict__.setdefault("_route_defaults", _default_routes())
        self.__dict__.setdefault("_legacy_layout", None)

    def add_param_group(self, param_group):
        routes = self.__dict__.get("_route_defaults")
        if routes is None or "use_muon" in param_group:
            if routes is not None:
                param_group = dict(param_group)
                for key, value in routes[bool(param_group["use_muon"])].items():
                    param_group.setdefault(key, value)
            super().add_param_group(param_group)
            members = param_group["params"]
            self._track_rounding([members] if isinstance(members, torch.Tensor) else members)
            return
        group = dict(param_group)
        members = group.pop("params")
        members = [members] if isinstance(members, torch.Tensor) else list(members)
        adamw_ids = self.__dict__.get("_adamw_ids", set())
        split = {True: [], False: []}
        for p in members:
            split[_is_muon_shape(p) and id(p) not in adamw_ids].append(p)
        for use_muon in (True, False):
            if split[use_muon]:
                super().add_param_group(
                    {**routes[use_muon], **group, "params": split[use_muon], "use_muon": use_muon}
                )
        self._track_rounding(members)

    def _track_rounding(self, params):
        sr = self.__dict__.get("_unsloth_sr_muon")
        if sr is not None:
            sr.track(params)

    def load_state_dict(self, state_dict):
        """Keep each group's route: torch replaces groups with saved ones, which may lack use_muon."""
        saved = [len(g["params"]) for g in state_dict["param_groups"]]
        legacy = self.__dict__.get("_legacy_layout")
        if (
            legacy
            and saved != [len(g["params"]) for g in self.param_groups]
            and saved == [len(m) for _, m in legacy]
        ):
            return self._load_legacy(state_dict, legacy)
        self._load(state_dict)

    def _load_legacy(self, state_dict, legacy):
        current = self.param_groups
        owner = {id(p): g for g in current for p in g["params"]}
        self.param_groups = []
        for use_muon, members in legacy:
            base = next(
                (owner[id(p)] for p in members if owner[id(p)]["use_muon"] == use_muon),
                owner[id(members[0])],
            )
            group = {k: v for k, v in base.items() if k != "params"}
            for key, value in self._route_defaults[use_muon].items():
                group.setdefault(key, value)
            self.param_groups.append({**group, "use_muon": use_muon, "params": list(members)})
        self._load(state_dict)
        where = {id(p): g for g in self.param_groups for p in g["params"]}
        rebuilt = []
        for g in current:
            src = next(
                (where[id(p)] for p in g["params"] if where[id(p)]["use_muon"] == g["use_muon"]),
                where[id(g["params"][0])],
            )
            new = {k: v for k, v in src.items() if k != "params"}
            if src["use_muon"] != g["use_muon"]:
                for key in self._route_defaults[src["use_muon"]]:
                    new.pop(key, None)
                new.update({k: g[k] for k in self._route_defaults[g["use_muon"]] if k in g})
            new["use_muon"], new["params"] = g["use_muon"], g["params"]
            rebuilt.append(new)
            for p in g["params"]:
                if where[id(p)]["use_muon"] != g["use_muon"]:
                    self.state.pop(p, None)
        self.param_groups = rebuilt

    def _load(self, state_dict):
        routes = [group.get("use_muon", False) for group in self.param_groups]
        saved_ids = [i for group in state_dict["param_groups"] for i in group["params"]]
        super().load_state_dict(state_dict)
        # torch casts moments to the weight dtype; CPU SR weights take the saved float32 ones back (bf16 freezes).
        sr = self.__dict__.get("_unsloth_sr_muon")
        params = [p for group in self.param_groups for p in group["params"]]
        for i, p in zip(saved_ids, params):
            if sr is None or not sr.covers(p) or p.device.type != "cpu":
                continue
            saved, state = state_dict["state"].get(i, {}), self.state.get(p, {})
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                value = saved.get(key)
                if (
                    torch.is_tensor(value)
                    and value.dtype == torch.float32
                    and torch.is_tensor(state.get(key))
                    and state[key].dtype != torch.float32
                    and value.shape == state[key].shape
                ):
                    state[key] = value.to(state[key].device, copy = True)
        defaults = self.__dict__.get("_route_defaults") or _default_routes()
        for group, use_muon in zip(self.param_groups, routes):
            use_muon = bool(group.setdefault("use_muon", use_muon))
            for key, value in defaults[use_muon].items():
                group.setdefault(key, value)

    @torch.no_grad()
    def step(self, closure = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group.get("use_muon", False):
                self._muon_group(group)
            else:
                self._adamw_group(group)
        return loss

    def _muon_group(self, group):
        params, grads, bufs = [], [], []
        for p in group["params"]:
            if p.grad is None:
                continue
            if torch.is_complex(p):
                raise RuntimeError("Muon does not support complex parameters")
            if p.grad.is_sparse:
                raise RuntimeError("Muon does not support sparse gradients")
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(
                    p.grad, memory_format = torch.preserve_format
                )
            params.append(p)
            grads.append(p.grad)
            bufs.append(state["momentum_buffer"])
        if not params:
            return
        sr = self.__dict__.get("_unsloth_sr_muon")
        sr_steps = {}
        if sr is not None and sr.active():
            for p in params:
                if sr.covers(p):
                    sr_steps[id(p)] = sr.count_step(self, p)
        lr = group["lr"]
        lr = lr.item() if isinstance(lr, torch.Tensor) else lr
        weight_decay = group["weight_decay"]
        decay = 1 - lr * weight_decay if weight_decay != 0 and lr != 0 else 1.0
        momentum = group["momentum"]
        nesterov = group["nesterov"]
        coefficients = group["ns_coefficients"]
        ns_steps = group["ns_steps"]
        eps = group["eps"]
        adjust_lr_fn = group["adjust_lr_fn"]

        fp16_acc = self.ns_fp16_accumulate
        if not self.batched or not _foreach_ok(params + grads + bufs):
            for p, g, buf in zip(params, grads, bufs):
                buf.lerp_(g, 1 - momentum)
                update = g.lerp(buf, momentum) if nesterov else buf
                dtype = _ns_dtype(update.device, self.ns_dtype)
                if update.ndim == 2:
                    update = _zeropower_2d(update, coefficients, ns_steps, eps, dtype, fp16_acc)
                else:
                    update = torch.stack(
                        [
                            _zeropower_2d(u, coefficients, ns_steps, eps, dtype, fp16_acc)
                            for u in update.unbind(0)
                        ]
                    )
                alpha = -_adjust_lr(lr, adjust_lr_fn, p.shape)
                if id(p) in sr_steps:
                    sr.update_(self, p, p.detach(), update, 0, decay, alpha, sr_steps[id(p)])
                    continue
                p.mul_(1 - lr * weight_decay)
                p.add_(update, alpha = alpha)
            return

        torch._foreach_lerp_(bufs, grads, 1 - momentum)

        buckets = {}
        for p, g, buf in zip(params, grads, bufs):
            buckets.setdefault((g.device, tuple(g.shape[-2:])), []).append((p, g, buf))
        for (device, (m, n)), members in buckets.items():
            alpha = -_adjust_lr(lr, adjust_lr_fn, (m, n))
            dtype = _ns_dtype(device, self.ns_dtype)
            stack_dtype = torch.float32 if dtype == torch.float16 else dtype
            itemsize = torch.empty((), dtype = stack_dtype).element_size()
            per_stack = max(1, _stack_bytes(device) // max(1, m * n * itemsize))
            if m * n >= _BIG_MATRIX_NUMEL and _per_matrix_device(device):
                # Pre-Ampere (T4): batched fp16 matmuls of big matrices ran slower; go per matrix.
                per_stack = 1
            pieces = []
            for p, g, buf in members:
                if g.ndim == 3 and g.size(0) > per_stack:
                    for e in range(0, g.size(0), per_stack):
                        pieces.append(
                            (
                                p[e : e + per_stack],
                                g[e : e + per_stack],
                                buf[e : e + per_stack],
                                p,
                                e * m * n,
                            )
                        )
                else:
                    pieces.append((p, g, buf, p, 0))
            members = pieces
            start = 0
            while start < len(members):
                chunk, count = [], 0
                while start < len(members):
                    k = members[start][1].numel() // (m * n)
                    if chunk and count + k > per_stack:
                        break
                    chunk.append(members[start])
                    count += k
                    start += 1
                X = torch.empty((count, m, n), dtype = stack_dtype, device = device)
                views, offset = [], 0
                for _, g, *_ in chunk:
                    k = g.numel() // (m * n)
                    views.append(X[offset : offset + k].view(g.shape))
                    offset += k
                chunk_grads = [g for _, g, *_ in chunk]
                chunk_bufs = [buf for _, _, buf, *_ in chunk]
                if not nesterov:
                    torch._foreach_copy_(views, chunk_bufs)
                elif all(g.dtype == stack_dtype for g in chunk_grads):
                    torch._foreach_copy_(views, chunk_grads)
                    torch._foreach_lerp_(views, chunk_bufs, momentum)
                else:
                    torch._foreach_copy_(
                        views, torch._foreach_lerp(chunk_grads, chunk_bufs, momentum)
                    )
                # Hand the stack over, so the Newton-Schulz holds its only reference and frees it early.
                holder = [X]
                del X, views
                O = _orthogonalize_owned(holder, coefficients, ns_steps, eps, dtype, fp16_acc)
                outs, offset = [], 0
                for _, g, *_ in chunk:
                    k = g.numel() // (m * n)
                    out = O[offset : offset + k]
                    outs.append(out[0] if g.ndim == 2 else out)
                    offset += k
                if sr_steps:
                    plain = []
                    for (p, _, _, owner, start_at), out in zip(chunk, outs):
                        if id(owner) in sr_steps:
                            sr.update_(
                                self,
                                owner,
                                p.detach(),
                                out,
                                start_at,
                                decay,
                                alpha,
                                sr_steps[id(owner)],
                            )
                        else:
                            plain.append((p, out))
                    if not plain:
                        continue
                    targets, outs = [p for p, _ in plain], [o for _, o in plain]
                else:
                    targets = [p for p, *_ in chunk]
                if weight_decay != 0 and lr != 0:
                    # 0-dim fp32 factor: on CPU a Python float would round to bf16 first.
                    factor = torch.tensor(1 - lr * weight_decay, dtype = torch.float32, device = device)
                    torch._foreach_mul_(targets, factor)
                torch._foreach_add_(targets, outs, alpha = alpha)

    def _adamw_group(self, group):
        params = [p for p in group["params"] if p.grad is not None]
        if any(p.grad.is_sparse for p in params):
            raise RuntimeError("AdamW does not support sparse gradients")
        sr = self.__dict__.get("_unsloth_sr_muon")
        if sr is not None and sr.active():
            covered = [p for p in params if sr.covers(p)]
            if covered:
                sr.adamw_(self, group, covered, self._adamw_step)
                done = {id(p) for p in covered}
                params = [p for p in params if id(p) not in done]
        self._adamw_step(group, params)

    def _adamw_step(self, group, members):
        from torch.optim.adamw import adamw

        params, grads, exp_avgs, exp_avg_sqs, steps = [], [], [], [], []
        for p in members:
            state = self.state[p]
            if len(state) == 0:
                state["step"] = torch.tensor(0.0, dtype = torch.float32)
                state["exp_avg"] = torch.zeros_like(p, memory_format = torch.preserve_format)
                state["exp_avg_sq"] = torch.zeros_like(p, memory_format = torch.preserve_format)
            for key in (
                "exp_avg",
                "exp_avg_sq",
            ):
                if state[key].dtype != p.dtype:
                    state[key] = state[key].to(p.dtype)
            params.append(p)
            grads.append(p.grad)
            exp_avgs.append(state["exp_avg"])
            exp_avg_sqs.append(state["exp_avg_sq"])
            steps.append(state["step"])
        if not params:
            return
        beta1, beta2 = group["betas"]
        adamw(
            params,
            grads,
            exp_avgs,
            exp_avg_sqs,
            [],
            steps,
            foreach = None,
            capturable = False,
            differentiable = False,
            fused = None,
            grad_scale = None,
            found_inf = None,
            has_complex = any(torch.is_complex(p) for p in params),
            amsgrad = False,
            beta1 = beta1,
            beta2 = beta2,
            lr = group["lr"],
            weight_decay = group["weight_decay"],
            eps = group["eps"],
            maximize = False,
        )


def _default_routes():
    return {
        True: {
            "momentum": 0.95,
            "nesterov": True,
            "ns_coefficients": DEFAULT_NS_COEFFICIENTS,
            "eps": DEFAULT_EPS,
            "ns_steps": DEFAULT_NS_STEPS,
            "adjust_lr_fn": "match_rms_adamw",
        },
        False: {"betas": (0.9, 0.999), "eps": 1e-8, "amsgrad": False, "maximize": False},
    }


def _foreach_ok(tensors):
    # foreach needs plain tensors; DTensor shards (FSDP2) take the per-matrix path.
    return all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in tensors)


MUON_NAME = "muon"
_MUON_PLACEHOLDER = "adamw_torch"
_MUON_MARKER = "unsloth_muon"
_TRUE_VALUES = ("1", "true", "yes")
_FALSE_VALUES = ("0", "false", "no")
_announced = False


def is_muon(optim):
    return str(getattr(optim, "value", optim)).strip().lower() == MUON_NAME


def _items(optim_args):
    return [i for i in str(optim_args or "").replace(" ", "").split(",") if i]


def _has_marker_token(args):
    return any(
        item.partition("=")[0] == _MUON_MARKER for item in _items(getattr(args, "optim_args", None))
    )


_MUON_PLACEHOLDERS = (_MUON_PLACEHOLDER, "adamw_torch_fused")


def _has_placeholder_optim(args):
    optim = getattr(args, "optim", None)
    return str(getattr(optim, "value", optim)).strip().lower() in _MUON_PLACEHOLDERS


def is_muon_marked(training_args):
    return _has_placeholder_optim(training_args) and _has_marker_token(training_args)


def _strip_marker(optim_args):
    kept = [i for i in _items(optim_args) if i.partition("=")[0] != _MUON_MARKER]
    return ",".join(kept) or None


def mark_muon(training_args):
    if not _has_marker_token(training_args):
        optim_args = getattr(training_args, "optim_args", None)
        marker = f"{_MUON_MARKER}=1"
        training_args.optim_args = f"{marker},{optim_args}" if optim_args else marker
    _patch_trainer_get_optimizer_cls_and_kwargs()
    return training_args


def unmark_muon(training_args):
    if _has_marker_token(training_args):
        training_args.optim_args = _strip_marker(training_args.optim_args)
    return training_args


def _translates(args_cls, flag):
    """True if flag's class provides args_cls.__init__; a dataclass subclass's generated one skips translation."""
    for klass in getattr(args_cls, "__mro__", ()):
        if flag in vars(klass):
            return bool(vars(klass)[flag]) and args_cls.__init__ is klass.__init__
    return False


def build_training_args(args_cls, **kwargs):
    from .adamw_4bit import is_adamw_4bit, mark_adamw_4bit

    if is_adamw_4bit(kwargs.get("optim")) and not _translates(
        args_cls, "_unsloth_accepts_adamw_flash"
    ):  # Unsloth configs translate it themselves
        return mark_adamw_4bit(args_cls(**{**kwargs, "optim": "adamw_torch"}))
    if not is_muon(kwargs.get("optim")) or _translates(args_cls, "_unsloth_accepts_muon"):
        return args_cls(**kwargs)
    return mark_muon(args_cls(**{**kwargs, "optim": _MUON_PLACEHOLDER}))


def _parse_optim_args(optim_args):
    parsed = {}
    for item in _items(optim_args):
        key, _, value = item.partition("=")
        if key == _MUON_MARKER:
            continue
        if key in ("momentum",):
            parsed[key] = float(value)
        elif key == "ns_steps":
            parsed[key] = int(value)
        elif key == "ns_dtype":
            dtypes = {
                "bf16": torch.bfloat16,
                "bfloat16": torch.bfloat16,
                "fp16": torch.float16,
                "float16": torch.float16,
                "fp32": torch.float32,
                "float32": torch.float32,
                "auto": None,
            }
            if value.lower() not in dtypes:
                raise ValueError(
                    f"Unsloth: optim = 'muon' optim_args ns_dtype={value!r} is not bf16, fp16, fp32 or auto."
                )
            parsed[key] = dtypes[value.lower()]
        elif key in ("nesterov", "batched", "ns_fp16_accumulate"):
            if value.lower() not in _TRUE_VALUES + _FALSE_VALUES:
                raise ValueError(
                    f"Unsloth: optim = 'muon' optim_args {key}={value!r} is not a boolean. "
                    "Use true / false, 1 / 0 or yes / no."
                )
            parsed[key] = value.lower() in _TRUE_VALUES
        elif key == "adjust_lr_fn":
            value = None if value.lower() in ("none", "") else value
            if value not in _ADJUST_LR_FNS:
                raise ValueError(
                    f"Unsloth: optim = 'muon' optim_args adjust_lr_fn={value!r} is not one of "
                    "original, match_rms_adamw, spectral_unclamped."
                )
            parsed[key] = value
        else:
            raise ValueError(
                f"Unsloth: optim = 'muon' does not understand optim_args key {key!r}. "
                "Supported: momentum, nesterov, ns_steps, adjust_lr_fn, batched, ns_dtype, ns_fp16_accumulate."
            )
    return parsed


def adamw_param_ids_for(model):
    ids = _AdamwIds(_adamw_only_ids(model))
    ids.legacy = frozenset(_adamw_only_ids(model, legacy = True))
    return ids


def get_muon_cls_and_kwargs(args, model):
    global _announced
    if model is None:
        raise ValueError(
            "Unsloth: optim = 'muon' needs the model to keep embeddings and lm_head on AdamW, "
            "but the trainer built the optimizer without it."
        )
    kwargs = {
        "lr": args.learning_rate,
        "weight_decay": args.weight_decay,
        "adamw_betas": (args.adam_beta1, args.adam_beta2),
        "adamw_eps": args.adam_epsilon,
        "adamw_param_ids": adamw_param_ids_for(model),
        "require_muon": True,
    }
    kwargs.update(_parse_optim_args(getattr(args, "optim_args", None)))
    if not _announced:
        _announced = True
        print(
            "Unsloth: using Muon (optim = 'muon'): Newton-Schulz orthogonalized momentum for 2-D hidden "
            "weights (LoRA A / B included) and 3-D expert stacks, AdamW for embeddings, lm_head, norms "
            f"and biases. Muon lr is scaled by adjust_lr_fn = {kwargs.get('adjust_lr_fn', 'match_rms_adamw')!r}."
        )
    return UnslothMuon, kwargs


def _patch_trainer_get_optimizer_cls_and_kwargs():
    from transformers import Trainer

    original = Trainer.__dict__["get_optimizer_cls_and_kwargs"]
    original = getattr(original, "__func__", original)
    if _wrapped_with(original, "_unsloth_muon"):
        return

    def get_optimizer_cls_and_kwargs(
        args,
        model = None,
        *other,
        **kwargs,
    ):
        if is_muon_marked(args):
            return get_muon_cls_and_kwargs(args, model)
        if _has_marker_token(args):
            import copy
            args = copy.copy(args)
            args.optim_args = _strip_marker(args.optim_args)
        return original(args, model, *other, **kwargs)

    get_optimizer_cls_and_kwargs._unsloth_muon = True
    get_optimizer_cls_and_kwargs.__wrapped__ = original
    get_optimizer_cls_and_kwargs.__doc__ = original.__doc__
    Trainer.get_optimizer_cls_and_kwargs = staticmethod(get_optimizer_cls_and_kwargs)


def _wrapped_with(fn, mark):
    seen = set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        if getattr(fn, mark, False):
            return True
        fn = getattr(fn, "__wrapped__", None)
    return False


def _patch_hf_argument_parser():
    try:
        from transformers import HfArgumentParser
    except ImportError:
        return
    original = getattr(HfArgumentParser, "_add_dataclass_arguments", None)
    if original is None or getattr(original, "_unsloth_muon", False):
        return

    def _add_dataclass_arguments(self, dtype, *args, **kwargs):
        result = original(self, dtype, *args, **kwargs)
        if not getattr(dtype, "_unsloth_accepts_muon", False):
            return result
        for action in self._actions:
            if action.dest != "optim" or not action.choices or MUON_NAME in action.choices:
                continue
            action.choices = list(action.choices) + [MUON_NAME]
            convert = action.type
            if callable(convert):
                action.type = lambda value, convert = convert: (
                    MUON_NAME if is_muon(value) else convert(value)
                )
        return result

    _add_dataclass_arguments._unsloth_muon = True
    HfArgumentParser._add_dataclass_arguments = _add_dataclass_arguments


_patch_hf_argument_parser()
