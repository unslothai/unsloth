# SPDX-License-Identifier: AGPL-3.0-or-later
"""Muon for Unsloth: torch.optim.Muon's update, batched, plus AdamW for what Muon cannot take.

torch.optim.Muon (torch >= 2.9) steps one matrix at a time: a momentum lerp, a nesterov lerp, a
bf16 cast, a norm, 15 matmuls of Newton-Schulz and two parameter updates per matrix. A LoRA model has
hundreds of small A / B matrices, so the step is launch bound. Here matrices of one shape are stacked
and orthogonalized with batched matmuls (bmm / baddbmm), and the elementwise parts use foreach ops,
so a step costs a few launches per distinct shape instead of per matrix.

The math is torch.optim.Muon's (same momentum, nesterov, coefficients, eps, ns_steps, lr adjustment,
decoupled weight decay, and the same "momentum_buffer" state key, so checkpoints load both ways).
A 3-D parameter (a stacked MoE expert weight, experts first) is a batch of matrices, each its own
Muon matrix. Parameters Muon is not meant for (embeddings, lm_head, norms, biases, anything not 2-D
or 3-D) are stepped with AdamW in the same optimizer (torch.optim.AdamW's functional step).
"""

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
# Matrices are stacked at most this many elements at a time (128 MiB in bf16), so a large model's
# Newton-Schulz workspace stays a few stacks of this size, not every matrix of a shape at once.
_MAX_STACK_NUMEL = 1 << 26


def _adjust_lr(lr, adjust_lr_fn, shape):
    """torch.optim._muon._adjust_lr, on the matrix dims (the last two) of the parameter."""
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
    """Lets cuBLAS accumulate float16 matmuls in float16 (torch >= 2.7) inside the block."""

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
    """One matrix with 2-D ops. In bf16 this is torch.optim._muon._zeropower_via_newtonschulz op for op
    (torch < 2.9 has none); it also runs on a DTensor (FSDP2 / TP shard), whose ops act on the whole matrix."""
    a, b, c = ns_coefficients
    tall = grad.size(0) > grad.size(1)
    if dtype == torch.float16:
        # Normalized in float32 first, so momenta below the float16 range do not flush to zero.
        ortho_grad = grad.float()
        ortho_grad = (ortho_grad / ortho_grad.norm().clamp(min = eps)).half()
        if tall:
            ortho_grad = ortho_grad.T
    else:
        ortho_grad = grad.to(dtype)
        if ortho_grad is grad:
            # torch normalizes in place here, which rescales a bf16 momentum buffer when nesterov is off.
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
    """Newton-Schulz orthogonalization of a matrix or a stack of matrices X (..., m, n).

    Each matrix in the stack gets its own Frobenius norm and Gram matrix. In bf16 each matrix gets
    what torch.optim.Muon computes for it: the same cast, transpose of a tall matrix, normalization
    and quintic iteration, with batched matmuls (bmm / baddbmm) in place of one mm / addmm per matrix;
    a single matrix runs torch's exact op sequence. float32 runs the same iteration in float32 (the
    CPU default: CPU bf16 matmuls are slower there and float32 is closer to the exact result).
    float16 (GPUs without bf16 tensor cores, such as the T4) normalizes in float32 before the cast,
    so small momenta do not underflow; the normalized iterates stay below about 1.5 in magnitude,
    far from the float16 range limit. ``fp16_accumulate`` lets cuBLAS accumulate float16 matmuls in
    float16 (torch >= 2.7), twice the tensor core rate of float32 accumulation on GeForce cards.
    """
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
    a, b, c = ns_coefficients
    transpose = X.size(-2) > X.size(-1)
    if dtype == torch.float16:
        Y = X.float()
        Y = (Y / torch.linalg.vector_norm(Y, dim = (-2, -1), keepdim = True).clamp(min = eps)).half()
    else:
        Y = X.to(dtype)
        Y = Y / torch.linalg.vector_norm(Y, dim = (-2, -1), keepdim = True).clamp(min = eps)
    if transpose:
        Y = Y.mT
    with _fp16_accumulation(fp16_accumulate and dtype == torch.float16):
        for _ in range(ns_steps):
            A = torch.bmm(Y, Y.mT)
            B = torch.baddbmm(A, A, A, beta = b, alpha = c)
            Y = torch.baddbmm(Y, B, Y, beta = a)
    if transpose:
        Y = Y.mT
    return Y


# Matrices this large keep the GPU busy one at a time.
_BIG_MATRIX_NUMEL = 1 << 20


def _per_matrix_device(device):
    return (
        device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device)[0] < 8
    )


def _ns_dtype(device, ns_dtype):
    """bf16 on GPUs with bf16 tensor cores (torch.optim.Muon's), float16 on older CUDA GPUs, float32 on CPU."""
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
    """Input / output embedding and lm_head weights by identity (unsloth.trainer's rule)."""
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


def _adamw_only_ids(model):
    """Ids of trainable parameters Muon must not take: input / output embeddings and lm_head by identity,
    every nn.Embedding (position, per-layer and token-type tables too) and its PEFT modules_to_save
    copy by module type, then embedding / head names. Tied weights share one id, so both names follow."""
    ids = set(_embedding_weight_ids(model))
    for module in model.modules():
        if isinstance(module, torch.nn.Embedding):
            ids.update(id(p) for p in module.parameters())
    for name, p in model.named_parameters():
        if any(hint in name.lower() for hint in _ADAMW_NAME_HINTS):
            ids.add(id(p))
    return ids


def muon_param_groups(
    model,
    weight_decay = 0.0,
    decay_parameter_names = None,
    adamw_param_ids = (),
):
    """Split a model's trainable parameters into Muon and AdamW groups (``use_muon`` set on each).

    Muon: 2-D hidden weights (LoRA A / B included) and 3-D stacked expert weights.
    AdamW: input / output embeddings and lm_head (found by identity, then by name), norms, biases,
    and every other parameter that is not 2-D or 3-D.
    """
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
    """Muon for 2-D / 3-D hidden weights, AdamW for the rest, in one optimizer.

    Groups carrying ``use_muon`` are taken as routed; other groups are split here: a 2-D or 3-D
    parameter whose id is not in ``adamw_param_ids`` goes to Muon, the rest to AdamW. ``lr`` and
    ``weight_decay`` apply to both; with ``adjust_lr_fn = "match_rms_adamw"`` (the default here) Muon
    reuses the AdamW learning rate and weight decay (Moonshot's RMS matching, as in torch.optim.Muon).
    """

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
        # None: bf16 Newton-Schulz on accelerators (torch.optim.Muon's), float32 on CPU.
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
            else:
                split = {True: [], False: []}
                for p in members:
                    split[_is_muon_shape(p) and id(p) not in adamw_ids].append(p)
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
            # FSDP1 hands over flattened 1-D parameters, which Muon cannot take.
            raise ValueError(
                "Unsloth: optim = 'muon' found no trainable 2-D or 3-D hidden weight, so every parameter "
                "would train with AdamW. Under FSDP1 parameters arrive flattened; train on one GPU or with "
                "DDP, or pick another optim."
            )
        defaults = {"lr": lr, "weight_decay": weight_decay}
        super().__init__(groups, defaults)

    def __setstate__(self, state):
        super().__setstate__(state)
        self.__dict__.setdefault("batched", True)
        self.__dict__.setdefault("ns_dtype", None)
        self.__dict__.setdefault("ns_fp16_accumulate", False)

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
        lr = group["lr"]
        lr = lr.item() if isinstance(lr, torch.Tensor) else lr
        weight_decay = group["weight_decay"]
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
                p.mul_(1 - lr * weight_decay)
                p.add_(update, alpha = -_adjust_lr(lr, adjust_lr_fn, p.shape))
            return

        torch._foreach_lerp_(bufs, grads, 1 - momentum)

        # One bucket per (device, matrix shape): every matrix in it runs the same batched Newton-Schulz.
        # The nesterov update is formed per stack, so only one stack of it is alive at a time.
        buckets = {}
        for p, g, buf in zip(params, grads, bufs):
            buckets.setdefault((g.device, tuple(g.shape[-2:])), []).append((p, g, buf))
        for (device, (m, n)), members in buckets.items():
            alpha = -_adjust_lr(lr, adjust_lr_fn, (m, n))
            per_stack = max(1, _MAX_STACK_NUMEL // max(1, m * n))
            if m * n >= _BIG_MATRIX_NUMEL and _per_matrix_device(device):
                # Pre-Ampere GPUs (T4): batched float16 matmuls of large matrices ran slower than one
                # matmul per matrix; those are compute bound anyway, so batching buys nothing there.
                per_stack = 1
            # A large expert stack is cut into slices of experts (views), so no stack outgrows the cap.
            pieces = []
            for p, g, buf in members:
                if g.ndim == 3 and g.size(0) > per_stack:
                    for e in range(0, g.size(0), per_stack):
                        pieces.append(
                            (p[e : e + per_stack], g[e : e + per_stack], buf[e : e + per_stack])
                        )
                else:
                    pieces.append((p, g, buf))
            members = pieces
            start = 0
            while start < len(members):
                # Fill a stack of up to per_stack matrices (a 3-D parameter adds all its matrices).
                chunk, count = [], 0
                while start < len(members):
                    k = members[start][1].numel() // (m * n)
                    if chunk and count + k > per_stack:
                        break
                    chunk.append(members[start])
                    count += k
                    start += 1
                dtype = _ns_dtype(device, self.ns_dtype)
                # float16 Newton-Schulz normalizes in float32 first, so the stack stays float32.
                stack_dtype = torch.float32 if dtype == torch.float16 else dtype
                X = torch.empty((count, m, n), dtype = stack_dtype, device = device)
                views, offset = [], 0
                for _, g, _ in chunk:
                    k = g.numel() // (m * n)
                    views.append(X[offset : offset + k].view(g.shape))
                    offset += k
                chunk_grads = [g for _, g, _ in chunk]
                chunk_bufs = [buf for _, _, buf in chunk]
                if not nesterov:
                    torch._foreach_copy_(views, chunk_bufs)
                elif all(g.dtype == stack_dtype for g in chunk_grads):
                    # g.lerp(buf, momentum) written straight into the stack.
                    torch._foreach_copy_(views, chunk_grads)
                    torch._foreach_lerp_(views, chunk_bufs, momentum)
                else:
                    torch._foreach_copy_(
                        views, torch._foreach_lerp(chunk_grads, chunk_bufs, momentum)
                    )
                O = zeropower_via_newtonschulz(X, coefficients, ns_steps, eps, dtype, fp16_acc)
                outs, offset = [], 0
                for _, g, _ in chunk:
                    k = g.numel() // (m * n)
                    out = O[offset : offset + k]
                    outs.append(out[0] if g.ndim == 2 else out)
                    offset += k
                targets = [p for p, _, _ in chunk]
                if weight_decay != 0 and lr != 0:
                    # A 0-dim tensor factor: with a Python float, foreach mul on CPU rounds it to the
                    # bf16 parameter dtype first, unlike Tensor.mul_ (a stronger decay).
                    decay = torch.tensor(1 - lr * weight_decay, dtype = torch.float32, device = device)
                    torch._foreach_mul_(targets, decay)
                torch._foreach_add_(targets, outs, alpha = alpha)

    def _adamw_group(self, group):
        from torch.optim.adamw import adamw

        params, grads, exp_avgs, exp_avg_sqs, steps = [], [], [], [], []
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.grad.is_sparse:
                raise RuntimeError("AdamW does not support sparse gradients")
            state = self.state[p]
            if len(state) == 0:
                state["step"] = torch.tensor(0.0, dtype = torch.float32)
                state["exp_avg"] = torch.zeros_like(p, memory_format = torch.preserve_format)
                state["exp_avg_sq"] = torch.zeros_like(p, memory_format = torch.preserve_format)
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


def _foreach_ok(tensors):
    # foreach ops want plain dense tensors; a DTensor shard (FSDP2) takes the per-matrix path.
    return all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in tensors)


# `optim = "muon"` in an Unsloth / TRL config. transformers has no Muon OptimizerNames entry, so the
# config is built with the adamw_torch placeholder plus an optim_args marker (as adamw_flash does),
# and Trainer.get_optimizer_cls_and_kwargs returns UnslothMuon for a marked config.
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


# The CPU backend swaps adamw_torch for adamw_torch_fused after the config is built.
_MUON_PLACEHOLDERS = (_MUON_PLACEHOLDER, "adamw_torch_fused")


def _has_placeholder_optim(args):
    optim = getattr(args, "optim", None)
    return str(getattr(optim, "value", optim)).strip().lower() in _MUON_PLACEHOLDERS


def is_muon_marked(training_args):
    # The mark only counts while optim is still the placeholder, so a later optim change wins.
    return _has_placeholder_optim(training_args) and _has_marker_token(training_args)


def _strip_marker(optim_args):
    kept = [i for i in _items(optim_args) if i.partition("=")[0] != _MUON_MARKER]
    return ",".join(kept) or None


def mark_muon(training_args):
    """Called after TrainingArguments.__init__ ran with the placeholder optim."""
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


def build_training_args(args_cls, **kwargs):
    """``args_cls(**kwargs)``, also taking optim = "muon" on a config class Unsloth does not patch
    (transformers.TrainingArguments, sentence-transformers'), whose OptimizerNames check rejects it."""
    if getattr(args_cls, "_unsloth_accepts_muon", False) or not is_muon(kwargs.get("optim")):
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
    """Ids of the trainable 2-D / 3-D parameters Muon must not take (embeddings, lm_head, saved copies)."""
    return frozenset(_adamw_only_ids(model))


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
    if getattr(original, "_unsloth_muon", False):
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


def _patch_hf_argument_parser():
    # HfArgumentParser turns `optim` into an OptimizerNames choice list, which has no "muon".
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
