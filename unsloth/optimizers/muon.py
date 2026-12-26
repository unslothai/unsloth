# SPDX-License-Identifier: AGPL-3.0-or-later

import contextlib
import math
import os
import sys
import threading
import zlib

import torch

__all__ = [
    "UnslothMuon",
    "fused_blocks_for",
    "muon_param_groups",
    "zeropower_via_newtonschulz",
]

DEFAULT_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
DEFAULT_NS_STEPS = 5
DEFAULT_EPS = 1e-7
# match_rms_adamw_unit (RMS 1.0, 5x match_rms_adamw): short LoRA runs measured AdamW 8-bit adapter updates at RMS 0.25-0.85.
_ADJUST_LR_FNS = (None, "original", "match_rms_adamw", "match_rms_adamw_unit", "spectral_unclamped")
_MAX_STACK_BYTES = 128 << 20


def _adjust_lr(lr, adjust_lr_fn, shape):
    A, B = shape[-2:]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        ratio = math.sqrt(max(1, A / B))
    elif adjust_lr_fn == "match_rms_adamw":
        ratio = 0.2 * math.sqrt(max(A, B))
    elif adjust_lr_fn == "match_rms_adamw_unit":
        ratio = math.sqrt(max(A, B))
    elif adjust_lr_fn == "spectral_unclamped":
        ratio = math.sqrt(A / B)
    else:
        ratio = 1.0
    return lr * ratio


# CPU float32 Gram-space Newton-Schulz: X_k = Q_k X_0 with Q_k a polynomial in X_0 X_0^T, so steps run on m x m
# matrices; fewer FLOPs at n / m >= 1.5, but slower below _GRAM_MIN_ROWS. UNSLOTH_CPU_MUON_GRAM_NS=0 disables it.
_GRAM_MIN_ASPECT = 1.5
_GRAM_MIN_ROWS = 256


def _cpu_fp32_matmul_full():
    """False when float32 CPU matmuls may run at reduced internal precision (set_float32_matmul_precision "high" /
    "medium", or a bf16 / tf32 oneDNN fp32_precision): the tensors stay float32, but the Gram recurrence amplifies
    that roundoff into updates thousands of times too large. The direct form tolerates it."""
    mkldnn = getattr(torch.backends, "mkldnn", None)
    chain = (
        getattr(getattr(mkldnn, "matmul", None), "fp32_precision", None),
        getattr(mkldnn, "fp32_precision", None),
        getattr(torch.backends, "fp32_precision", None),
    )
    if chain[0] is not None:
        # Per-backend settings ("none" inherits from the level above; the legacy setter writes them too).
        for precision in chain:
            if precision is not None and precision != "none":
                return precision == "ieee"
        return True
    try:
        return torch.get_float32_matmul_precision() == "highest"
    except RuntimeError:  # legacy and per-backend settings mixed: assume reduced
        return False


def _mixed_ns_flags():
    # oneDNN per-backend fp32_precision (torch >= 2.9); None on older torch or without oneDNN, where the opt-in keeps
    # plain float32 (and the Gram form).
    mkldnn = getattr(torch.backends, "mkldnn", None)
    flags = getattr(mkldnn, "matmul", None)
    try:
        if getattr(flags, "fp32_precision", None) is None:
            return None
        return flags if mkldnn.is_available() and mkldnn.enabled else None
    except RuntimeError:
        return None


# UnslothMuon steps with ns_dtype=None (auto) set this; an explicit float32 ns_dtype never takes the bf16 opt-in.
_AUTO_NS_DTYPE = threading.local()


@contextlib.contextmanager
def _auto_ns_dtype(enabled):
    depth = getattr(_AUTO_NS_DTYPE, "depth", 0)
    _AUTO_NS_DTYPE.depth = depth + 1 if enabled else 0
    try:
        yield
    finally:
        _AUTO_NS_DTYPE.depth = depth


# oneDNN keeps float32 matmuls with m * n * k <= 4096 in float32, batch-1 bmm included but not larger batches: below
# 17 rows a chunked and a stacked step would differ, so small matrices stay float32 (no speed to gain there anyway).
_MIXED_MIN_ROWS = 17


def _use_mixed_ns(Y, dtype):
    # Float32 tensors with bf16 matmul internals: pure bf16 tensors lose most of the update norm on low-rank gradients.
    # Untraceable checks come after _compiling().
    return (
        not _compiling()
        and getattr(_AUTO_NS_DTYPE, "depth", 0) > 0
        and Y.device.type == "cpu"
        and dtype == torch.float32
        and Y.dtype == torch.float32
        and min(Y.shape[-2:]) >= _MIXED_MIN_ROWS
        and _cpu_bf16_matmul()
        and _mixed_ns_flags() is not None
    )


_BF16_MATMULS_LOCK = threading.Lock()
_BF16_MATMULS = {"depth": 0, "restore": None}


@contextlib.contextmanager
def _cpu_bf16_matmuls(enabled):
    # Process-wide oneDNN setting: refcounted under a lock so overlapping calls (threads) restore the original value
    # once the last one exits, also on exceptions.
    if not enabled:
        yield
        return
    flags = _mixed_ns_flags()
    with _BF16_MATMULS_LOCK:
        if _BF16_MATMULS["depth"] == 0:
            restore = flags.fp32_precision
            # The getter resolves "none" to the parent's value; write "none" back so the inheritance survives.
            parent = getattr(torch.backends.mkldnn, "fp32_precision", None)
            _BF16_MATMULS["restore"] = "none" if restore == parent else restore
            flags.fp32_precision = "bf16"
        _BF16_MATMULS["depth"] += 1
    try:
        yield
    finally:
        with _BF16_MATMULS_LOCK:
            _BF16_MATMULS["depth"] -= 1
            if _BF16_MATMULS["depth"] == 0:
                flags.fp32_precision = _BF16_MATMULS["restore"]


def _use_gram_ns(Y, dtype):
    # Plain tensors only: on a Partial DTensor Gram, the in-place diagonal add would be summed across ranks.
    if (
        type(Y) is not torch.Tensor
        or Y.device.type != "cpu"
        or dtype != torch.float32
        or Y.dtype != torch.float32
    ):
        return False
    if _compiling():
        return False  # avoid shape guards; the direct form is the same iteration
    if not _cpu_fp32_matmul_full():
        return False
    m, n = Y.shape[-2:]
    if min(m, n) < _GRAM_MIN_ROWS or min(m, n) * _GRAM_MIN_ASPECT > max(m, n):
        return False
    return os.environ.get("UNSLOTH_CPU_MUON_GRAM_NS", "1") != "0"


_GRAM_RESTART_STEPS = 5


def _gram_newton_schulz(Y, ns_coefficients, ns_steps):
    """Y: (..., m, n) with m <= n, already normalized. Returns the ns_steps Newton-Schulz iterate."""
    # Restart: roundoff negative eigenvalues of A grow ~a^2 per step (low-rank gradients hit inf by step 10).
    for start in range(0, ns_steps, _GRAM_RESTART_STEPS):
        Y = _gram_ns_block(Y, ns_coefficients, min(_GRAM_RESTART_STEPS, ns_steps - start))
    return Y


def _gram_ns_block(Y, ns_coefficients, ns_steps):
    a, b, c = ns_coefficients
    A = Y @ Y.mT
    Q = None
    for k in range(ns_steps):
        P = (
            torch.baddbmm(A, A, A, beta = b, alpha = c)
            if A.ndim == 3
            else torch.addmm(A, A, A, beta = b, alpha = c)
        )
        P.diagonal(dim1 = -2, dim2 = -1).add_(a)
        Q = P if Q is None else P @ Q
        if k + 1 < ns_steps:
            # Not `A = P @ (P @ A)`: the old Gram must die before the second product allocates.
            A = P @ A
            A = P @ A
        del P
    del A  # Only Q survives into the full-width projection.
    return Q @ Y


def _no_cpu_autocast(X = None):
    # CPU autocast would round Newton-Schulz matmuls below _ns_dtype; the Gram recurrence amplifies that roundoff.
    if X is not None and X.device.type != "cpu":
        return contextlib.nullcontext()
    return torch.autocast("cpu", enabled = False)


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


# Half-Gram Newton-Schulz only on cards (by name) and bf16 short sides where it measured faster than cuBLAS; smaller
# matrices were slower (A100 1024 rows 0.47x). UNSLOTH_MUON_HALF_GRAM=0 off, =force any CUDA card.
_HALF_GRAM_MIN_ROWS = (("A100", 2048), ("L4", 2048))
_HALF_GRAM_ENV = "UNSLOTH_MUON_HALF_GRAM"
_HALF_GRAM_CALLS = {"triton": 0}
_HALF_GRAM_BROKEN = []
_HALF_GRAM_ROWS_BY_DEVICE = {}
_HALF_GRAM_PAUSED = threading.local()
_HALF_GRAM_OOM_SEEN = []
# The kernel module agreed stacks run on: a later rank-local failure elsewhere (distributed_ns, another shape) marks
# _HALF_GRAM_BROKEN on that rank only, so agreed stacks must not read it.
_HALF_GRAM_AGREED_KERNEL = []
# (count, rows, columns, device) stacks that ran out of memory: cuBLAS from then on, else tight memory retries the cold
# autotune every call.
_HALF_GRAM_OOM_SHAPES = set()


def _half_gram_shape(Y):
    return (Y.size(0) if Y.dim() == 3 else 1, Y.size(-2), Y.size(-1), str(Y.device))


def _half_gram_kernel():
    if _HALF_GRAM_BROKEN:
        return None
    try:
        if __package__:
            from . import muon_half_gram
        else:  # loaded by path (tests): the sibling file by path too
            import importlib.util
            import sys

            muon_half_gram = sys.modules.get("_unsloth_muon_half_gram")
            if muon_half_gram is None:
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "muon_half_gram.py")
                spec = importlib.util.spec_from_file_location("_unsloth_muon_half_gram", path)
                muon_half_gram = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(muon_half_gram)
                sys.modules["_unsloth_muon_half_gram"] = muon_half_gram
    except Exception as exc:  # no Triton: cuBLAS
        _HALF_GRAM_BROKEN.append(repr(exc))
        return None
    return muon_half_gram


def _half_gram_rows(device):
    """Smallest short side that takes the half-Gram on this card, or None (cuBLAS)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _HALF_GRAM_ROWS_BY_DEVICE:
        words = torch.cuda.get_device_name(index).replace("-", " ").split()
        _HALF_GRAM_ROWS_BY_DEVICE[index] = next(
            (r for name, r in _HALF_GRAM_MIN_ROWS if name in words), None
        )
    return _HALF_GRAM_ROWS_BY_DEVICE[index]


def _modes_active():
    for name in ("_len_torch_function_stack", "_len_torch_dispatch_stack"):
        length = getattr(torch._C, name, None)
        if length is not None and length() > 0:
            return True
    return False


def _on_cuda(Y):
    return Y.device.type == "cuda"


def _capturing(device):
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _half_gram_transformed():
    """Forward AD, TorchScript tracing, functorch: blind to the raw launch. CUDA autocast: cuBLAS casts every
    matmul there, the kernel would keep bf16."""
    if getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0:
        return True
    tracing = getattr(torch._C, "_get_tracing_state", None)
    if tracing is not None and tracing() is not None:
        return True
    functorch = getattr(torch._C, "_functorch", None)
    peek = getattr(functorch, "peek_interpreter_stack", None)
    if peek is not None and peek() is not None:
        return True
    return _cuda_autocast()


class _cublas_newton_schulz:
    """Newton-Schulz through cuBLAS only, e.g. the eager warmup before a CUDA graph capture (which uses cuBLAS)."""

    def __enter__(self):
        _HALF_GRAM_PAUSED.depth = getattr(_HALF_GRAM_PAUSED, "depth", 0) + 1

    def __exit__(self, *exc):
        _HALF_GRAM_PAUSED.depth -= 1


class _single_owner_newton_schulz:
    """Newton-Schulz whose result one rank computes and shares (distributed_ns): the half-Gram is safe there."""

    def __enter__(self):
        _HALF_GRAM_PAUSED.owner = getattr(_HALF_GRAM_PAUSED, "owner", 0) + 1

    def __exit__(self, *exc):
        _HALF_GRAM_PAUSED.owner -= 1


def _replica_ranks():
    """More than one rank, each running its own Newton-Schulz (DDP replicas unless distributed_ns owns it). A
    rank-local cuBLAS fallback (out of memory, compile failure) or a card outside the table on one rank would give
    replicas bitwise different updates. Only stacks all ranks agreed on (_agree_half_gram) take the half-Gram."""
    if getattr(_HALF_GRAM_PAUSED, "owner", 0):
        return False
    dist = getattr(torch, "distributed", None)
    return bool(
        dist is not None
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size() > 1
    )


_HALF_GRAM_AGREE_SLOTS = 64
_HALF_GRAM_AGREE_FIELDS = 6
# Autotuner keys (both Grams) some agreement relies on: not re-pinned for another (overlapping) group. Shapes
# sharing rows share the epilogue entry.
_HALF_GRAM_LOCKED = set()


def _half_gram_tuner_keys(key):
    nb, m, k, _ = key
    return (m, k, nb, False), (m, m, nb, True)


class _half_gram_replicas:
    def __init__(self, table, wanted):
        self.table, self.wanted = table, wanted

    def __enter__(self):
        self.outer = getattr(_HALF_GRAM_PAUSED, "replicas", None)
        _HALF_GRAM_PAUSED.replicas = self

    def __exit__(self, *exc):
        _HALF_GRAM_PAUSED.replicas = self.outer


_half_gram_key = _half_gram_shape


def _agreed_half_gram(Y):
    replicas = getattr(_HALF_GRAM_PAUSED, "replicas", None)
    if replicas is None:
        return False
    key = _half_gram_key(Y)
    verdict = replicas.table.get(key)
    if verdict is None:
        replicas.wanted.add(key)
        return False
    return verdict


def _bf16_tuner_entry(k, key):
    """Autotuner cache key k for tuner key `key` with bfloat16 operands: the Gram-space path tunes float16 entries
    under the same (rows, columns, batch, epilogue) prefix, and replicas agree on the bfloat16 tiles only."""
    return tuple(k[: len(key)]) == key and "torch.float16" not in k[len(key) :]


def _half_gram_config(kernel, key):
    syrk = kernel._syrk
    for k, config in getattr(syrk, "cache", {}).items():
        if _bf16_tuner_entry(k, key):
            for i, c in enumerate(syrk.configs):
                # A disk-cached autotune (TRITON_CACHE_AUTOTUNING) restores an equal Config, not the same object.
                if c is config or c == config:
                    return i
    return -1


def _pin_half_gram_config(kernel, key, index):
    syrk = kernel._syrk
    cache = getattr(syrk, "cache", None)
    if cache is None or not 0 <= index < len(syrk.configs):
        return False
    hits = [k for k in cache if _bf16_tuner_entry(k, key)]
    for k in hits:
        cache[k] = syrk.configs[index]
    return bool(hits)


def _probe_half_gram(key):
    nb, m, k, device = key
    device = torch.device(device)
    mode = os.environ.get(_HALF_GRAM_ENV, "1").strip().lower()
    kernel = _half_gram_kernel()
    if kernel is None:
        return 0, -1, -1
    if mode != "force":
        rows = _half_gram_rows(device)
        if rows is None or m < rows:
            return 0, -1, -1
    # A private generator: the probe must not move the training RNG streams.
    generator = torch.Generator(device = device).manual_seed(0)
    for attempt in range(2):
        try:
            X = torch.randn((nb, m, k), dtype = torch.bfloat16, device = device, generator = generator)
            X /= torch.linalg.vector_norm(X.float(), dim = (-2, -1), keepdim = True).to(X.dtype)
            box = [X]
            del X
            kernel.newton_schulz_sym(box, DEFAULT_NS_COEFFICIENTS, 1)
            del box
            break
        except torch.cuda.OutOfMemoryError:
            box = None
            kernel._drop_tuner_args()
            if attempt:
                return 0, -1, -1
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception as exc:
            kernel._drop_tuner_args()
            _HALF_GRAM_BROKEN.append(repr(exc))
            print(f"Unsloth: Muon half-Gram kernel failed ({exc!r}); using cuBLAS from now on.")
            return 0, -1, -1
    gram, gram_epilogue = _half_gram_tuner_keys(key)
    return 1, _half_gram_config(kernel, gram), _half_gram_config(kernel, gram_epilogue)


def _agree_half_gram(
    table,
    wanted,
    pg,
    device,
    cards = 0,
):
    """One all_reduce (MIN): tile configs go in as (min, -max); a stack-list hash mismatch turns every stack off.
    Returns whether every rank passed the same `cards` (stack layout inputs) and the same stack list."""
    import torch.distributed as dist

    keys = sorted(wanted, key = lambda key: (key[:3], key[3]))[:_HALF_GRAM_AGREE_SLOTS]
    wanted.clear()
    layout = zlib.crc32(repr([key[:3] for key in keys]).encode())
    fields = _HALF_GRAM_AGREE_FIELDS
    head = 5
    payload = [-layout, layout, 0, -cards, cards] + [0] * (fields * _HALF_GRAM_AGREE_SLOTS)
    for i, key in enumerate(keys):
        ok, plain, epilogue = _probe_half_gram(key)
        locked = int(any(t in _HALF_GRAM_LOCKED for t in _half_gram_tuner_keys(key)))
        payload[head + i * fields : head + (i + 1) * fields] = [
            ok,
            plain,
            -plain,
            epilogue,
            -epilogue,
            -locked,
        ]
    # A later probe can turn the kernel off on this rank only: that must turn every stack down on every rank.
    payload[2] = int(_half_gram_kernel() is not None)
    out = torch.tensor(payload, dtype = torch.int64, device = device)
    dist.all_reduce(out, op = dist.ReduceOp.MIN, group = pg)
    out = out.tolist()
    usable = -out[0] == out[1] and out[2] == 1
    kernel = _half_gram_kernel()
    for i, key in enumerate(keys):
        ok, plain, neg_plain, epilogue, neg_epilogue, neg_locked = out[
            head + i * fields : head + (i + 1) * fields
        ]
        agreed = bool(usable and ok and plain >= 0 and epilogue >= 0)
        if agreed and neg_locked and (plain != -neg_plain or epilogue != -neg_epilogue):
            agreed = False
        if agreed and (plain != -neg_plain or epilogue != -neg_epilogue):
            # Ranks tuned different tiles: every rank pins the smallest index (each holds both tuned entries).
            gram, gram_epilogue = _half_gram_tuner_keys(key)
            if not (
                _pin_half_gram_config(kernel, gram, plain)
                and _pin_half_gram_config(kernel, gram_epilogue, epilogue)
            ):
                raise RuntimeError(
                    "Unsloth: Muon half-Gram could not pin the agreed tile config; set UNSLOTH_MUON_HALF_GRAM=0."
                )
        table[key] = agreed
        if agreed:
            _HALF_GRAM_LOCKED.update(_half_gram_tuner_keys(key))
        if agreed and not _HALF_GRAM_AGREED_KERNEL:
            _HALF_GRAM_AGREED_KERNEL.append(kernel)
    return -out[3] == out[4] and -out[0] == out[1]


def _use_half_gram(Y, dtype):
    """Untraceable checks come after _compiling(): no graph break."""
    return _half_gram_gate(Y, dtype)


def _half_gram_gate(
    Y,
    dtype,
    rows_ok = None,
):
    """_use_half_gram's checks; rows_ok(Y) replaces its row gate."""
    if dtype != torch.bfloat16 or _compiling():
        return False
    mode = os.environ.get(_HALF_GRAM_ENV, "1").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    # Raw Triton: plain CUDA tensors only; no dispatch modes, autograd or transforms.
    if type(Y) is not torch.Tensor or Y.dtype != torch.bfloat16 or not _on_cuda(Y):
        return False
    if (
        torch.version.hip is not None
        or _modes_active()
        or (torch.is_grad_enabled() and Y.requires_grad)
        or getattr(_HALF_GRAM_PAUSED, "depth", 0)
        or _half_gram_transformed()
    ):
        return False
    if _capturing(Y.device):
        return False  # autotuning cannot run inside a CUDA graph capture: cuBLAS there
    if _replica_ranks():
        return bool(_agreed_half_gram(Y))
    if mode != "force":
        if rows_ok is not None:
            if not rows_ok(Y):
                return False
        else:
            rows = _half_gram_rows(Y.device)
            if rows is None or Y.size(-2) < rows:
                return False
    if _HALF_GRAM_OOM_SHAPES and _half_gram_shape(Y) in _HALF_GRAM_OOM_SHAPES:
        return False
    return _half_gram_kernel() is not None


def _half_gram_ns(box, ns_coefficients, ns_steps):
    """None (box[0] handed back) if its first iteration fails: a compile / launch failure turns the kernel off for
    this process; out of memory (a cold autotune allocates a 256 MiB flush cuBLAS never needs) falls back for
    this stack shape from then on, other shapes keep the kernel. Out of memory after the input is consumed
    propagates. Replicas: a rank-local fallback would split them, so OOM retries once, then propagates."""
    if _replica_ranks():
        kernel = _HALF_GRAM_AGREED_KERNEL[0] if _HALF_GRAM_AGREED_KERNEL else _half_gram_kernel()
        out = None
        try:
            out = kernel.newton_schulz_sym(box, ns_coefficients, ns_steps)
        except torch.cuda.OutOfMemoryError:
            if not box:
                raise
            kernel._drop_tuner_args()
        if out is None:
            # Retry outside the handler: its traceback would keep the failed Gram buffers alive.
            torch.cuda.empty_cache()
            out = kernel.newton_schulz_sym(box, ns_coefficients, ns_steps)
        _HALF_GRAM_CALLS["triton"] += 1
        return out
    shape = _half_gram_shape(box[0])
    try:
        out = _half_gram_kernel().newton_schulz_sym(box, ns_coefficients, ns_steps)
    except torch.cuda.OutOfMemoryError as exc:
        if not box:
            raise
        _HALF_GRAM_OOM_SHAPES.add(shape)
        if not _HALF_GRAM_OOM_SEEN:
            _HALF_GRAM_OOM_SEEN.append(repr(exc))
            print(
                f"Unsloth: Muon half-Gram kernel ran out of memory ({exc!r}); cuBLAS for this matrix shape from now on."
            )
        return None
    except Exception as exc:
        if not box:
            raise  # failed after the first Gram: the input is gone, so no cuBLAS retry
        _HALF_GRAM_BROKEN.append(repr(exc))
        print(f"Unsloth: Muon half-Gram kernel failed ({exc!r}); using cuBLAS from now on.")
        return None
    _HALF_GRAM_CALLS["triton"] += 1
    return out


# Gram-space Newton-Schulz on CUDA (bfloat16 stacks with n / m >= _GRAM_GPU_MIN_ASPECT, short side m on the
# half-Gram card table): every product runs on m x m symmetric matrices through the half-Gram kernel, so a 5-step
# 2048 x 6144 stack drops from ~25 m^3 to ~19 m^3 multiply-adds. float16 inside, restarted every
# _GRAM_GPU_BLOCK steps (3-step blocks: ~16 m^3, but low-rank inputs lost up to ~5% accuracy to the a^3 gain on
# float16 roundoff). On by default; UNSLOTH_MUON_GRAM_NS=0 keeps the direct path.
_GRAM_GPU_ENV = "UNSLOTH_MUON_GRAM_NS"
_GRAM_GPU_MIN_ASPECT = 1.5
_GRAM_GPU_BLOCK = 2
_GRAM_GPU_CALLS = {"triton": 0}
# Iteration counts the float16 Gram recurrence was validated for; more steps grow directions float16 cannot hold.
_GRAM_GPU_MAX_STEPS = 5


def _gram_gpu_enabled():
    """On by default; UNSLOTH_MUON_GRAM_NS=0 keeps the direct path. float16 inside: each matrix is scaled to norm ~1
    by its own power of two first (muon_half_gram._kappa), so rows many orders of magnitude below the largest and
    near-zero momenta keep an fp64-oracle error at or below the direct bfloat16 path's."""
    return os.environ.get(_GRAM_GPU_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


# Gated on stack work (count * m * m * n), not rows: a stack of MoE experts (512 / 768 x 2048) fills the card, a lone
# small matrix loses to the ~18 launches. Smallest work measured faster per card (all words of the name must match);
# unlisted cards keep the row gate.
_GRAM_GPU_MIN_WORK = (
    (("A100",), 16 << 30),
    (("L4",), 6 << 30),
    (("RTX", "PRO", "6000", "Blackwell"), 6 << 30),
)
_GRAM_GPU_MIN_SIDE = 256  # shorter sides leave the 64 to 128-row tiles mostly empty
# Stack cap for Gram-space shapes: their m x m tiles need many experts per launch (_SMALL_GPU_STACK_BYTES is 8 MB).
_GRAM_GPU_STACK_BYTES = 64 << 20
_GRAM_GPU_WORK_BY_DEVICE = {}


def _gram_gpu_min_work(device):
    """Smallest count * m * m * n that takes the Gram-space path on this card, or None (not measured: never)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _GRAM_GPU_WORK_BY_DEVICE:
        words = set(torch.cuda.get_device_name(index).replace("-", " ").split())
        _GRAM_GPU_WORK_BY_DEVICE[index] = next(
            (w for names, w in _GRAM_GPU_MIN_WORK if words.issuperset(names)), None
        )
    return _GRAM_GPU_WORK_BY_DEVICE[index]


def _gram_gpu_rows_ok(Y):
    """The Gram-space path's gate in place of the half-Gram row gate: enough work in the stack on a listed card."""
    work = _gram_gpu_min_work(Y.device)
    m, n = Y.shape[-2:]
    count = Y.size(0) if Y.dim() == 3 else 1
    return work is not None and m >= _GRAM_GPU_MIN_SIDE and count * m * m * n >= work


def _gram_stack_bytes(
    device,
    m,
    n,
    dtype,
    count = None,
):
    """Gram-space stack cap for (m, n) matrices, else 0 (the usual cap); also 0 when count cannot reach the work gate."""
    if dtype != torch.bfloat16 or device.type != "cuda" or torch.version.hip is not None:
        return 0
    lo, hi = min(m, n), max(m, n)
    if lo < _GRAM_GPU_MIN_SIDE or lo * _GRAM_GPU_MIN_ASPECT > hi or not _gram_gpu_enabled():
        return 0
    if os.environ.get(_HALF_GRAM_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return 0
    # Traced steps never take the Gram-space path (_use_gram_gpu), and Dynamo cannot trace the device queries below.
    if _compiling():
        return 0
    if getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False):
        return 0
    try:
        work = _gram_gpu_min_work(device)
        rows = _half_gram_rows(device)
        if work is not None and _half_gram_kernel() is None:
            return 0
    except Exception:
        return 0
    if work is None:
        return 0
    if count is not None:
        fits = max(1, _GRAM_GPU_STACK_BYTES // max(1, m * n * torch.bfloat16.itemsize))
        if min(count, fits) * lo * lo * hi < work:
            return 0
    # Shapes already past the row gate keep their cap: bigger stacks of them measured slower (L4 2048 x 6144 +3%).
    return _GRAM_GPU_STACK_BYTES if rows is None or lo < rows else 0


def _gram_gpu_blocks(ns_steps):
    full, rest = divmod(ns_steps, _GRAM_GPU_BLOCK)
    return (_GRAM_GPU_BLOCK,) * full + ((rest,) if rest else ())


def _gram_gpu_coefficients_ok(ns_coefficients):
    """Only the default coefficients, as plain numbers: float16 accuracy and range (the accumulator Q holds the
    product of a block's polynomials, 3.4445^2 ~ 12 here) were validated for them. Others take the direct path."""
    if ns_coefficients is None:
        return True
    try:
        a, b, c = ns_coefficients
    except (TypeError, ValueError):
        return False
    if not all(type(x) in (int, float) for x in (a, b, c)):
        return False
    return (a, b, c) == DEFAULT_NS_COEFFICIENTS


def _use_gram_gpu(
    Y,
    dtype,
    ns_steps,
    ns_coefficients = None,
):
    """Y is the wide (m <= n) normalized stack. DDP replicas keep the agreed direct half-Gram: their own autotune of
    these kernels could round differently per rank."""
    if not 0 < ns_steps <= _GRAM_GPU_MAX_STEPS or _compiling():
        return False
    # A full float16 accumulation setting would reach the float16 Q @ Y of a bfloat16 step.
    if getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False):
        return False
    if not _gram_gpu_enabled():
        return False
    if not _gram_gpu_coefficients_ok(ns_coefficients):
        return False
    m, n = Y.shape[-2:]
    if m * _GRAM_GPU_MIN_ASPECT > n or _replica_ranks():
        return False
    return _use_half_gram(Y, dtype) or _half_gram_gate(Y, dtype, rows_ok = _gram_gpu_rows_ok)


def _gram_gpu_planned_rows(device):
    """Smallest short side the memory planners price as Gram-space on this device, or None when it cannot run there
    (switched off, not CUDA, ROCm, a card off the half-Gram table)."""
    off = ("0", "false", "no", "off")
    if not _gram_gpu_enabled():
        return None
    mode = os.environ.get(_HALF_GRAM_ENV, "1").strip().lower()
    if mode in off or device.type != "cuda" or torch.version.hip is not None:
        return None
    if mode == "force":
        return 0
    try:
        rows = _half_gram_rows(device)
        if _gram_gpu_min_work(device) is not None:
            # The work gate can take stacks down to _GRAM_GPU_MIN_SIDE rows.
            rows = _GRAM_GPU_MIN_SIDE if rows is None else min(rows, _GRAM_GPU_MIN_SIDE)
        return rows
    except Exception:
        return None


def _gram_gpu_ns(box, ns_coefficients, ns_steps):
    """(result, 0), or (None, steps left) with the input or a partial iterate handed back in box for the direct path:
    a failure before the input is consumed leaves every step, one in a later Gram block (GramPartial) the steps after
    its completed blocks. Out of memory sends that matrix shape to the direct path from then on."""
    kernel = _half_gram_kernel()
    shape = _half_gram_shape(box[0])
    try:
        out = kernel.gram_newton_schulz_sym(box, ns_coefficients, _gram_gpu_blocks(ns_steps))
    except torch.cuda.OutOfMemoryError as exc:
        if not box:
            raise
        _gram_oom(shape, exc)
        return None, ns_steps
    except Exception as exc:
        if not box:
            raise
        partial = getattr(kernel, "GramPartial", None)
        if partial is not None and isinstance(exc, partial):
            if exc.oom:
                _gram_oom(shape, exc)
            else:
                _gram_broken(exc)
            return None, ns_steps - exc.steps_done
        _gram_broken(exc)
        return None, ns_steps
    _GRAM_GPU_CALLS["triton"] += 1
    return out, 0


def _gram_oom(shape, exc):
    _HALF_GRAM_OOM_SHAPES.add(shape)
    if not _HALF_GRAM_OOM_SEEN:
        _HALF_GRAM_OOM_SEEN.append(repr(exc))
        print(
            f"Unsloth: Muon Gram Newton-Schulz ran out of memory ({exc!r}); cuBLAS for this matrix shape from now on."
        )


def _gram_broken(exc):
    _HALF_GRAM_BROKEN.append(repr(exc))
    print(f"Unsloth: Muon Gram Newton-Schulz kernel failed ({exc!r}); using cuBLAS from now on.")


_FUSED_APPLY_ENV = "UNSLOTH_MUON_FUSED_APPLY"
_FUSED_APPLY_CALLS = {"triton": 0}
_FUSED_APPLY_BROKEN = []
_FUSED_APPLY_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_FUSED_APPLY_MIN_NUMEL = 1 << 18


def _fused_apply_ok(device, targets):
    if device.type != "cuda" or torch.version.hip is not None or _FUSED_APPLY_BROKEN:
        return False
    if os.environ.get(_FUSED_APPLY_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if _compiling() or _modes_active() or _capturing(device):
        return False
    return all(
        type(p) in (torch.Tensor, torch.nn.Parameter)
        and p.dtype in _FUSED_APPLY_DTYPES
        and p.ndim in (2, 3)
        and p.numel() >= _FUSED_APPLY_MIN_NUMEL
        for p in targets
    )


_STACK_APPLY_ENV = "UNSLOTH_MUON_STACK_APPLY"
_STACK_APPLY_MAX_BYTES = 64 << 20
_STACK_APPLY_CALLS = {"cast": 0, "unbind": 0}
_STACK_CAST_SKIP_DEVICES = (
    "cpu",
)  # CPU foreach loops per tensor anyway: a cast would only add a copy


def _stack_apply_on():
    return os.environ.get(_STACK_APPLY_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _stack_views(X, chunk, m, n):
    """Per-entry views of a (count, m, n) stack, in chunk order: whole 2-D entries in one unbind."""
    if X.size(0) == len(chunk) and _stack_apply_on() and all(g.ndim == 2 for _, g, *_ in chunk):
        _STACK_APPLY_CALLS["unbind"] += 1
        return X.unbind(0)
    views, offset = [], 0
    for _, g, *_ in chunk:
        k = g.numel() // (m * n)
        view = X[offset : offset + k]
        views.append(
            view[0] if g.ndim == 2 else view if view.shape == g.shape else view.view(g.shape)
        )
        offset += k
    return views


def _stack_cast_ok(chunk, O, device, sr_steps):
    if (
        device.type in _STACK_CAST_SKIP_DEVICES
        or len(chunk) < 2
        or not _stack_apply_on()
        or sr_steps
    ):
        return False
    dtype = chunk[0][0].dtype
    # Widening casts only: a narrowing (or bfloat16 to float16) cast rounds the update before the add.
    if (
        O.dtype == dtype
        or not O.is_floating_point()
        or torch.promote_types(O.dtype, dtype) != dtype
    ):
        return False
    if O.numel() * dtype.itemsize > _STACK_APPLY_MAX_BYTES:
        return False
    if not all(
        type(p) in (torch.Tensor, torch.nn.Parameter) and p.dtype == dtype for p, *_ in chunk
    ):
        return False
    if _fused_apply_ok(device, [p for p, *_ in chunk]):
        return False
    _STACK_APPLY_CALLS["cast"] += 1
    return True


def _stack_cast(O, dtype):
    try:
        return O.to(dtype, memory_format = torch.contiguous_format)
    except torch.cuda.OutOfMemoryError:
        # Optional copy: on OOM no weight has changed yet, so add the uncast stack.
        return O


def _apply_kernel():
    try:
        if __package__:
            from . import muon_apply
        else:
            import importlib.util
            muon_apply = sys.modules.get("_unsloth_muon_apply")
            if muon_apply is None:
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "muon_apply.py")
                spec = importlib.util.spec_from_file_location("_unsloth_muon_apply", path)
                muon_apply = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(muon_apply)
                sys.modules["_unsloth_muon_apply"] = muon_apply
    except Exception as exc:
        _FUSED_APPLY_BROKEN.append(repr(exc))
        return None
    return muon_apply


def _zeropower_2d(
    grad,
    ns_coefficients,
    ns_steps,
    eps,
    dtype = torch.bfloat16,
    fp16_accumulate = False,
    owned = False,
    out = None,
):
    # out: a slice to write the last Newton-Schulz step into; callers copy only when the result is not out.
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
        if ortho_grad is grad and not owned:
            # Clone: in-place normalize would rescale the momentum buffer (nesterov off).
            ortho_grad = ortho_grad.clone()
        if tall:
            ortho_grad = ortho_grad.T
        ortho_grad.div_(ortho_grad.norm().clamp(min = eps))
        if _use_gram_gpu(ortho_grad, dtype, ns_steps, ns_coefficients):
            box = [ortho_grad[None]]
            del ortho_grad
            out, ns_steps = _gram_gpu_ns(box, ns_coefficients, ns_steps)
            if out is not None:
                return out[0].T if tall else out[0]
            ortho_grad = box.pop()[0]
        if _use_half_gram(ortho_grad, dtype):
            box = [ortho_grad[None]]
            del ortho_grad
            out = _half_gram_ns(box, ns_coefficients, ns_steps)
            if out is not None:
                return out[0].T if tall else out[0]
            ortho_grad = box.pop()[0]
    mixed = ns_steps > 0 and _use_mixed_ns(ortho_grad, dtype)
    if ns_steps > 0 and not mixed and _use_gram_ns(ortho_grad, dtype):
        with _no_cpu_autocast():
            ortho_grad = _gram_newton_schulz(ortho_grad, ns_coefficients, ns_steps)
        return ortho_grad.T if tall else ortho_grad
    with (
        _fp16_accumulation(fp16_accumulate and dtype == torch.float16),
        _no_cpu_autocast(ortho_grad),
        _cpu_bf16_matmuls(mixed),
    ):
        if mixed:
            # 2-D float32 matmuls reach bf16 only above a cutoff that moves across torch versions (addmm never on 2.9);
            # batched kernels match the stacked path, so chunked and stacked steps stay bit identical.
            Y = ortho_grad[None]
            del ortho_grad
            for _ in range(ns_steps):
                A = torch.bmm(Y, Y.mT)
                B = torch.baddbmm(A, A, A, beta = b, alpha = c)
                del A
                Y = torch.baddbmm(Y, B, Y, beta = a)
                del B
            ortho_grad = Y[0]
        else:
            target = None
            # A tall weight would write through out.T, a column-major view: BLAS then runs the last product in
            # another layout and rounds differently (MKL's AVX2 path), so the slice would differ from a separate
            # 2-D step. Tall experts and non-contiguous slices (a .mT expert stack) take the copy instead.
            if (
                out is not None
                and ns_steps > 0
                and out.dtype == ortho_grad.dtype
                and not tall
                and out.is_contiguous()
            ):
                target = out
            for step in range(ns_steps):
                gram_matrix = ortho_grad @ ortho_grad.T
                gram_update = torch.addmm(gram_matrix, gram_matrix, gram_matrix, beta = b, alpha = c)
                if target is not None and step == ns_steps - 1:
                    # Not a copy afterwards: copies between experts slowed the next expert's matmuls.
                    torch.addmm(ortho_grad, gram_update, ortho_grad, beta = a, out = target)
                    return out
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
    # owned: holder holds the only reference to a scratch stack, so normalize it in place and free it early.
    X = holder.pop()
    a, b, c = ns_coefficients
    transpose = X.size(-2) > X.size(-1)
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
    if _use_gram_gpu(Y, dtype, ns_steps, ns_coefficients):
        box = [Y]
        del Y
        out, ns_steps = _gram_gpu_ns(box, ns_coefficients, ns_steps)
        if out is not None:
            return out.mT if transpose else out
        Y = box.pop()
    if _use_half_gram(Y, dtype):
        box = [Y]
        del Y
        out = _half_gram_ns(box, ns_coefficients, ns_steps)
        if out is not None:
            return out.mT if transpose else out
        Y = box.pop()
    mixed = ns_steps > 0 and _use_mixed_ns(Y, dtype)
    if ns_steps > 0 and not mixed and _use_gram_ns(Y, dtype):
        with _no_cpu_autocast():
            Y = _gram_newton_schulz(Y, ns_coefficients, ns_steps)
        return Y.mT if transpose else Y
    with (
        _fp16_accumulation(fp16_accumulate and dtype == torch.float16),
        _no_cpu_autocast(Y),
        _cpu_bf16_matmuls(mixed),
    ):
        for _ in range(ns_steps):
            A = torch.bmm(Y, Y.mT)
            B = torch.baddbmm(A, A, A, beta = b, alpha = c)
            del A
            Y = torch.baddbmm(Y, B, Y, beta = a)
            del B
    if transpose:
        Y = Y.mT
    return Y


def _owned_view(flat, count, m, n):
    # Same strides as the local result (tall stacks are transposed): strided and contiguous adds may round differently.
    return flat.view(count, n, m).mT if m > n else flat.view(count, m, n)


def _orthogonalize_owned(holder, ns_coefficients, ns_steps, eps, dtype, fp16_accumulate):
    if holder[0].size(0) == 1:
        return _zeropower_2d(
            holder.pop()[0], ns_coefficients, ns_steps, eps, dtype, fp16_accumulate, owned = True
        ).unsqueeze(0)
    return _zeropower_stack(
        holder, ns_coefficients, ns_steps, eps, dtype, fp16_accumulate, owned = True
    )


_BIG_MATRIX_NUMEL = 1 << 20


# Under 80 SMs (L4: 58) batched Newton-Schulz of big matrices was slower than per matrix.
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
    return min(_STACK_BYTES[key], _MAX_STACK_BYTES)


def _per_stack(
    device,
    m,
    n,
    dtype,
    stack_dtype,
    gram = True,
    count = None,
):
    itemsize = stack_dtype.itemsize  # no scalar tensor per bucket
    cap = _stack_bytes(device)
    if gram:
        cap = max(cap, min(_gram_stack_bytes(device, m, n, dtype, count), _MAX_STACK_BYTES))
    per_stack = max(1, cap // max(1, m * n * itemsize))
    if m * n >= _BIG_MATRIX_NUMEL and _per_matrix_device(device):
        per_stack = 1
    return per_stack


def _chunk_layout(
    grads,
    ns_dtype,
    gram = True,
):
    """gram False: the usual stack cap only (CUDA graph plans, where the Gram-space path never runs)."""
    out, buckets = [], {}
    for i, g in enumerate(grads):
        # Not dict.setdefault: torch 2.4 Dynamo graph-breaks on it.
        bucket = (g.device, tuple(g.shape[-2:]))
        if bucket not in buckets:
            buckets[bucket] = []
        buckets[bucket].append(i)
    for (device, (m, n)), members in buckets.items():
        dtype = _ns_dtype(device, ns_dtype)
        stack_dtype = torch.float32 if dtype == torch.float16 else dtype
        total = sum(grads[i].numel() // (m * n) for i in members)
        per_stack = _per_stack(device, m, n, dtype, stack_dtype, gram, total)
        usual = _per_stack(device, m, n, dtype, stack_dtype, False) if gram else per_stack
        pieces = [(i, None, grads[i].numel() // (m * n)) for i in members]
        for chunk, count in _pack(_cut(pieces, per_stack), per_stack):
            if count > usual and not _gram_stack_works(device, m, n, count):
                # The bucket passed the work gate but this packed stack does not: it would take the direct path
                # on a Gram-size workspace, so it gets the usual cap's stacks.
                for part in _pack(_cut(chunk, usual), usual):
                    out.append((*part, m, n, device, dtype, stack_dtype))
            else:
                out.append((chunk, count, m, n, device, dtype, stack_dtype))
    return out


def _cut(pieces, per):
    """(index, start or None, count) pieces of at most per matrices each."""
    out = []
    for i, e, k in pieces:
        if k <= per:
            out.append((i, e, k))
            continue
        base = e or 0
        for j in range(0, k, per):
            out.append((i, base + j, min(per, k - j)))
    return out


def _pack(pieces, per):
    """Consecutive pieces grouped into (chunk, count) stacks of at most per matrices."""
    out, start = [], 0
    while start < len(pieces):
        chunk, count = [], 0
        while start < len(pieces):
            k = pieces[start][2]
            if chunk and count + k > per:
                break
            chunk.append(pieces[start])
            count += k
            start += 1
        out.append((chunk, count))
    return out


def _gram_stack_works(device, m, n, count):
    """A stack of count (m, n) matrices clears the Gram-space work gate (only asked of Gram-cap stacks)."""
    work = _gram_gpu_min_work(device)
    lo, hi = min(m, n), max(m, n)
    return work is not None and count * lo * lo * hi >= work


def _stack_spans(size, per, usual, works):
    """(start, count) stacks over size matrices: per at a time, a Gram-cap stack below the work gate at usual."""
    out = []
    for e in range(0, size, per):
        k = min(per, size - e)
        if k > usual and not works(k):
            out.extend((e + j, min(usual, k - j)) for j in range(0, k, usual))
        else:
            out.append((e, k))
    return out


def _stacking(device, ns_dtype):
    return (
        device.type,
        _stack_bytes(device),
        _per_matrix_device(device),
        _gram_gpu_enabled()
        and os.environ.get(_HALF_GRAM_ENV, "1").strip().lower() not in ("0", "false", "no", "off"),
        str(_ns_dtype(device, ns_dtype)),
    )


def _per_matrix_device(device):
    return (
        device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device)[0] < 8
    )


def _cpu_bf16_matmul():
    # Opt-in (UNSLOTH_CPU_MUON_BF16_NS=1): bf16 matmuls inside float32 Newton-Schulz, faster on AMX / Arm BF16.
    if os.environ.get("UNSLOTH_CPU_MUON_BF16_NS", "") != "1":
        return False
    if _cpu_native_bf16():
        return True
    global _cpu_bf16_declined
    if not _cpu_bf16_declined:
        _cpu_bf16_declined = True
        print(
            "Unsloth: UNSLOTH_CPU_MUON_BF16_NS=1 ignored: this CPU has no native bf16 matmul (AMX, AVX512-BF16 or "
            "Arm BF16), where bf16 matmuls are slower than float32. Muon keeps float32 Newton-Schulz."
        )
    return False


_cpu_bf16_declined = False
_CPU_NATIVE_BF16 = {}


def _cpu_native_bf16():
    # x86 AMX / AVX512-BF16 or Arm FEAT_BF16; without them bf16 matmuls are emulated and slower than float32.
    if "value" not in _CPU_NATIVE_BF16:
        _CPU_NATIVE_BF16["value"] = _probe_cpu_native_bf16()
    return _CPU_NATIVE_BF16["value"]


def _probe_cpu_native_bf16():
    import platform

    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64", "armv8", "armv8l"):
        return _arm_bf16()
    for probe in ("_is_amx_tile_supported", "_is_avx512_bf16_supported"):
        try:
            if getattr(torch.cpu, probe)():
                return True
        except Exception:
            continue
    return False


def _arm_bf16():
    if sys.platform == "darwin":
        import subprocess
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.optional.arm.FEAT_BF16"],
                capture_output = True,
                text = True,
                timeout = 5,
            )
            return out.stdout.strip() == "1"
        except Exception:
            return False
    try:
        with open("/proc/cpuinfo", encoding = "utf-8", errors = "replace") as f:
            for line in f:
                if line.lower().startswith("features") and "bf16" in line.split(":", 1)[-1].split():
                    return True
    except OSError:
        pass
    return False  # Windows on Arm: no portable probe


def _ns_dtype(device, ns_dtype):
    if ns_dtype is not None:
        return ns_dtype
    if device.type == "cpu":
        return torch.float32  # the bf16 opt-in only lowers matmul internals, see _use_mixed_ns
    if (
        device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device)[0] < 8
    ):
        return torch.float16
    return torch.bfloat16


def _is_muon_shape(p):
    return p.ndim in (2, 3)


def _check_muon_shapes(params):
    # torch accepts (name, tensor) pairs as params.
    params = [p[1] if isinstance(p, tuple) else p for p in params]
    bad = [tuple(p.shape) for p in params if not _is_muon_shape(p)]
    if bad:
        raise ValueError(
            f"Unsloth: Muon takes 2-D matrices and 3-D stacks of matrices, got shapes {bad[:4]}. "
            "Put these parameters in a group with use_muon = False (AdamW)."
        )


def _embedding_weight_ids(model):
    ids = set()

    def add_weight(module):
        if getattr(module, "token_adapter", None) is not None:
            return
        weight = getattr(module, "weight", None)
        if weight is not None:
            ids.add(id(weight))

    for owner in (model, getattr(model, "module", None)):
        if owner is None:
            continue
        for getter in ("get_input_embeddings", "get_output_embeddings"):
            try:
                add_weight(getattr(owner, getter)())
            except Exception:
                continue
        add_weight(getattr(owner, "lm_head", None))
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


def _task_head_weight_ids(model):
    """Direct linear readouts of task models (score / classifier / qa_outputs), like lm_head an output layer."""
    ids = set()
    for module in model.modules():
        name = type(module).__name__
        for suffix, attrs in _TASK_HEADS:
            if not name.endswith(suffix):
                continue
            for attr in attrs:
                head = getattr(module, attr, None)
                # Only the model's own attribute: inner MoE router "score" layers stay on Muon.
                if isinstance(head, torch.nn.Linear):
                    ids.add(id(head.weight))
    return ids


_TASK_HEADS = (
    ("ForSequenceClassification", ("score", "classifier")),
    ("ForTokenClassification", ("score", "classifier")),
    ("ForQuestionAnswering", ("qa_outputs",)),
)


def _adamw_only_ids(
    model,
    legacy = False,
    heads = None,
):
    # legacy: routing from before norms, biases and task heads moved to AdamW; heads = False: before task heads only.
    ids = set(_embedding_weight_ids(model))
    if heads is None:
        heads = not legacy
    if heads:
        ids |= _task_head_weight_ids(model)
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


_SPLIT_FUSED_ENV = "UNSLOTH_MUON_SPLIT_FUSED"


def _split_fused_on():
    return os.environ.get(_SPLIT_FUSED_ENV, "1").strip().lower() not in _FALSE_VALUES + ("off",)


def _weight_of(module, attr):
    layer = getattr(module, attr, None)
    weight = getattr(layer, "weight", None) if isinstance(layer, torch.nn.Module) else layer
    return weight if isinstance(weight, torch.nn.Parameter) else None


def _row_blocks(sizes):
    out, start = [], 0
    for size in sizes:
        out.append(slice(start, start + size))
        start += size
    return out


def _fused_spec(module, attr, weight, config):
    shape = tuple(weight.shape)
    get = lambda key, default = None: getattr(config, key, None) or default
    if attr == "qkv_proj" and weight.ndim == 2 and "phi" in type(module).__name__.lower():
        heads = get("num_attention_heads")
        if not heads:
            return None
        kv = get("num_key_value_heads", heads)
        dim = getattr(module, "head_dim", None) or get("head_dim") or get("hidden_size", 0) // heads
        sizes = (heads * dim, kv * dim, kv * dim)
    elif attr == "kv_a_proj_with_mqa" and weight.ndim == 2:
        sizes = (get("kv_lora_rank", 0), get("qk_rope_head_dim", 0))
    elif attr == "gate_up_proj" and weight.ndim == 2:
        if shape[0] % 2:
            return None
        sizes = (shape[0] // 2, shape[0] // 2)
    elif attr == "gate_up_proj" and weight.ndim == 3:
        # Expert stacks: [E, 2I, H], or [E, H, 2I] if transposed; gate/up concatenated or interleaved.
        transposed = getattr(module, "is_transposed", None)
        if transposed is None:
            hidden = get("hidden_size")
            if not hidden or (shape[1] == hidden) == (shape[2] == hidden):
                return None
            transposed = shape[1] == hidden
        axis = 2 if transposed else 1
        if shape[axis] % 2:
            return None
        concatenated = getattr(module, "is_concatenated", None)
        if concatenated is None:
            concatenated = "gptoss" not in type(module).__name__.lower()
        if concatenated:
            return axis, _row_blocks((shape[axis] // 2, shape[axis] // 2))
        return axis, [slice(0, None, 2), slice(1, None, 2)]
    else:
        return None
    if min(sizes) <= 0 or sum(sizes) != shape[0]:
        return None
    return 0, _row_blocks(sizes)


_FUSED_ATTRS = ("qkv_proj", "gate_up_proj", "kv_a_proj_with_mqa")


def fused_blocks_for(model):
    root = getattr(model, "config", None)
    root = root.get_text_config() if hasattr(root, "get_text_config") else root
    blocks = {}
    for module in model.modules():
        config = getattr(module, "config", None) or root
        if hasattr(config, "get_text_config"):
            try:
                config = config.get_text_config()
            except Exception:
                pass
        for attr in _FUSED_ATTRS:
            weight = _weight_of(module, attr)
            if weight is None or not weight.requires_grad or weight.ndim not in (2, 3):
                continue
            spec = _fused_spec(module, attr, weight, config)
            if spec is not None:
                blocks[id(weight)] = spec
    return blocks


def gdn_blocks_for(model):
    """Q / K / V row blocks of GatedDeltaNet in_proj_qkv (Qwen3.5, Qwen3.5-MoE, Qwen4Exp).

    The layout is [key_dim | key_dim | value_dim] rows with Z in its own in_proj_z. Qwen3-Next interleaves
    q / k / v / z per key head in in_proj_qkvz, so it has no in_proj_qkv and is skipped. Kept out of
    fused_blocks_for: default_momentum_8bit reads that map, and every linear attention layer of these
    models would then turn the single-GPU 8-bit default off for the whole run.
    """
    blocks = {}
    for module in model.modules():
        if not type(module).__name__.endswith("GatedDeltaNet") or not hasattr(module, "in_proj_z"):
            continue
        weight = _weight_of(module, "in_proj_qkv")
        if weight is None or not weight.requires_grad or weight.ndim != 2:
            continue
        k, v = getattr(module, "key_dim", None), getattr(module, "value_dim", None)
        if type(k) is int and type(v) is int and min(k, v) > 0 and 2 * k + v == weight.shape[0]:
            blocks[id(weight)] = (0, _row_blocks((k, k, v)))
    return blocks


_PACKED_QKV_CLASSES = ("MptAttention", "DbrxAttention", "GPTBigCodeAttention", "GPT2Attention")


def _class_in(module, names):
    return next((c.__name__ for c in type(module).__mro__ if c.__name__ in names), None)


_SPLIT_PACKED_ENV = "UNSLOTH_MUON_SPLIT_PACKED"


def _split_packed_on():
    # Opt-in: square blocks lose the cheaper Gram Newton-Schulz (T4 whole-step: MPT/GPT-2 +3.5-4%, DBRX +15%).
    return os.environ.get(_SPLIT_PACKED_ENV, "0").strip().lower() in _TRUE_VALUES + ("on",)


def packed_blocks_for(model):
    """Skips multi-head GPTBigCode (interleaved q/k/v); not in fused_blocks_for, which the 8-bit default reads."""
    blocks = {}
    if not _split_packed_on():
        return blocks
    for module in model.modules():
        if _class_in(module, ("DbrxExpertGLU",)):
            count = getattr(module, "moe_num_experts", None)
            width = getattr(module, "ffn_hidden_size", None)
            hidden = getattr(module, "hidden_size", None)
            if not all(type(n) is int and n > 0 for n in (count, width, hidden)) or count < 2:
                continue
            for attr in ("w1", "v1", "w2"):
                weight = _weight_of(module, attr)
                if (
                    weight is not None
                    and weight.requires_grad
                    and weight.shape == (count * width, hidden)
                ):
                    blocks[id(weight)] = (0, _row_blocks((width,) * count))
            continue
        kind = _class_in(module, _PACKED_QKV_CLASSES)
        if kind is None or getattr(module, "is_cross_attention", False):
            continue
        axis = 0
        if kind == "GPT2Attention":
            axis, weight = 1, _weight_of(module, "c_attn")
            q = kv = getattr(module, "split_size", None)
        elif kind == "GPTBigCodeAttention":
            if not getattr(module, "multi_query", False):
                continue
            weight = _weight_of(module, "c_attn")
            q, kv = getattr(module, "embed_dim", None), getattr(module, "kv_dim", None)
        else:
            weight = _weight_of(module, "Wqkv")
            q = kv = getattr(module, "hidden_size", None)
            if kind == "DbrxAttention":
                heads, dim = (
                    getattr(module, "num_key_value_heads", None),
                    getattr(module, "head_dim", None),
                )
                kv = heads * dim if type(heads) is int and type(dim) is int else None
        if weight is None or not weight.requires_grad or weight.ndim != 2:
            continue
        if type(q) is int and type(kv) is int and min(q, kv) > 0:
            if weight.shape[axis] == q + 2 * kv and weight.shape[1 - axis] == q:
                blocks[id(weight)] = (axis, _row_blocks((q, kv, kv)))
    return blocks


def _block_views(t, spec):
    axis, slices = spec
    index = [slice(None)] * t.ndim
    out = []
    for s in slices:
        index[axis] = s
        out.append(t[tuple(index)])
    return out


def _spec_covers(spec, shape):
    """The blocks tile the axis exactly (a stale spec from a replaced or resized weight would skip rows)."""
    axis, slices = spec
    if axis >= len(shape):
        return False
    n = shape[axis]
    # torch 2.10 cannot trace slice.indices or sum's generator/reduce path.
    covered = 0
    for s in slices:
        covered += len(range(n)[s])
    return covered == n


def _q8_row_blocks(spec):
    return spec[0] == 0 and all(s.step in (None, 1) for s in spec[1])


def _owner_block_spec(
    p,
    spec,
    is_sr,
    eight = False,
):
    """Valid 2-D fused block spec for _owner_ns_mesh, matching _split_fused's coverage, 8-bit and SR gates."""
    if spec is None or not _spec_covers(spec, tuple(p.shape)):
        return None
    if eight and not _q8_row_blocks(spec):
        return None
    tp_parts = getattr(p, "_unsloth_tp_parts", None)
    if tp_parts is not None and len(tp_parts[1]) > 1:
        # Tensor parallel permutes the parts per rank ([g0, u0, g1, u1]): the global row blocks are not slices.
        return None
    if not all(s.step is None or s.step > 0 for s in spec[1]):
        return None
    if is_sr:
        meta = torch.empty(p.shape, device = "meta")
        if not all(v.is_contiguous() for v in _block_views(meta, spec)):
            return None
    return spec


def _local_row_slice(sl, rows, lo, hi):
    """(local slice in [0, hi - lo), first global row) where global slice `sl` overlaps [lo, hi), or (None, None)."""
    s0, s1, st = sl.indices(rows)
    if st == 1:
        o0, o1 = max(lo, s0), min(hi, s1)
        return (slice(o0 - lo, o1 - lo), o0) if o1 > o0 else (None, None)
    r0 = s0 if lo <= s0 else s0 + ((lo - s0 + st - 1) // st) * st
    r1 = min(s1, hi)
    return (slice(r0 - lo, r1 - lo, st), r0) if r0 < r1 else (None, None)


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
        distributed_ns = False,
        process_group = None,
        momentum_8bit = False,
        fused_blocks = None,
        split_fused = True,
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
        self.distributed_ns = bool(distributed_ns)
        self.process_group = process_group
        self.momentum_8bit = bool(momentum_8bit)
        self.fused_blocks = dict(fused_blocks or {}) if split_fused else {}
        # Creating an instance attribute inside the compiled step breaks torch 2.10 Dynamo.
        self._fused_views = {}
        self._ns_replicated = {}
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
        if legacy_ids is None or isinstance(legacy_ids, (set, frozenset)):
            legacy_ids = (legacy_ids,)
        legacy_layouts = [[] for _ in legacy_ids]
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
                legacy_splits = [split] * len(legacy_ids)
            else:
                split = {True: [], False: []}
                legacy_splits = [{True: [], False: []} for _ in legacy_ids]
                for p in members:
                    split[_is_muon_shape(p) and id(p) not in adamw_ids].append(p)
                    for old, legacy_split in zip(legacy_ids, legacy_splits):
                        old = old if old is not None else adamw_ids
                        legacy_split[_is_muon_shape(p) and id(p) not in old].append(p)
            for layout, legacy_split in zip(legacy_layouts, legacy_splits):
                layout += [(m, legacy_split[m]) for m in (True, False) if legacy_split.get(m)]
            for use_muon in (True, False):
                members = split.get(use_muon)
                if not members:
                    continue
                routed = dict(muon_defaults if use_muon else adamw_defaults)
                routed.update(group)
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
        sizes = [len(g["params"]) for g in groups]
        # Newest first: a checkpoint loads through the first layout whose group sizes match it.
        self._legacy_layouts = [
            layout for layout in legacy_layouts if [len(m) for _, m in layout] != sizes
        ]

    def __setstate__(self, state):
        super().__setstate__(state)
        self.__dict__.setdefault("batched", True)
        self.__dict__.setdefault("ns_dtype", None)
        self.__dict__.setdefault("ns_fp16_accumulate", False)
        self.__dict__.setdefault("distributed_ns", False)
        self.__dict__.setdefault("momentum_8bit", False)
        self.__dict__.setdefault("fused_blocks", {})
        self.__dict__.setdefault("process_group", None)
        self.__dict__.setdefault("_ns_replicated", {})
        self.__dict__.setdefault("_adamw_ids", set())
        self.__dict__.setdefault("_route_defaults", _default_routes())
        self.__dict__.setdefault("_legacy_layouts", [])

    def add_param_group(self, param_group):
        routes = self.__dict__.get("_route_defaults")
        if routes is None or "use_muon" in param_group:
            param_group = dict(param_group)
            members = param_group["params"]
            if isinstance(members, torch.Tensor):
                members = [members]
            elif not isinstance(members, (list, tuple, set)):
                # A generator would be used up by the check before the base class reads it.
                members = list(members)
            param_group["params"] = members
            if param_group.get("use_muon", False):
                _check_muon_shapes(members)
            if routes is not None:
                for key, value in routes[bool(param_group["use_muon"])].items():
                    param_group.setdefault(key, value)
            super().add_param_group(param_group)
            self._track_rounding(param_group["params"])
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
        if saved != [len(g["params"]) for g in self.param_groups]:
            for legacy in self.__dict__.get("_legacy_layouts", []):
                if saved == [len(m) for _, m in legacy]:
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
        # torch would widen the int8 codes to the weight dtype, so they are trimmed from its load (hooks run around it).
        names = ("_optimizer_load_state_dict_pre_hooks", "_optimizer_load_state_dict_post_hooks")
        hooks = {name: self.__dict__.get(name) for name in names}
        state_dict = state_dict.copy()
        for hook in list((hooks[names[0]] or {}).values()):
            result = hook(self, state_dict)
            if result is not None:
                state_dict = result
        saved_ids = [i for group in state_dict["param_groups"] for i in group["params"]]
        ids = set(saved_ids)
        trimmed = dict(state_dict)
        trimmed["state"] = {
            i: {k: v for k, v in s.items() if k not in _Q8_KEYS}
            if i in ids and isinstance(s, dict)
            else s
            for i, s in state_dict["state"].items()
        }
        for name, found in hooks.items():
            if found:
                setattr(self, name, type(found)())
        try:
            super().load_state_dict(trimmed)
        finally:
            for name, found in hooks.items():
                if found:
                    setattr(self, name, found)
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
        # A decoded 8-bit momentum (portable resume) is packed on the first step: from the saved float32, not the
        # weight-dtype copy, or the block scales move.
        if self.__dict__.get("momentum_8bit", False):
            floor = _muon_8bit_min_numel()
            muon_ids = {
                id(p)
                for group in self.param_groups
                if group.get("use_muon", False)
                for p in group["params"]
            }
            for i, p in zip(saved_ids, params):
                saved, state = state_dict["state"].get(i, {}), self.state.get(p, {})
                value, loaded = saved.get("momentum_buffer"), state.get("momentum_buffer")
                if (
                    id(p) in muon_ids
                    and torch.is_tensor(value)
                    and value.dtype == torch.float32
                    and torch.is_tensor(loaded)
                    and loaded.dtype != torch.float32
                    and value.shape == loaded.shape
                    and _q8_eligible(p, floor, sr)
                ):
                    if _is_dtensor(value) and _is_dtensor(loaded):
                        v_local, l_local = _local_of(value), _local_of(loaded)
                        if v_local.shape == l_local.shape:
                            state["momentum_buffer"] = _dtensor_from_local(
                                v_local.to(l_local.device, copy = True),
                                loaded.device_mesh,
                                loaded.placements,
                                loaded.shape,
                                loaded.stride(),
                            )
                    elif not _is_dtensor(value) and not _is_dtensor(loaded):
                        state["momentum_buffer"] = value.to(loaded.device, copy = True)
        for i, p in zip(saved_ids, params):
            saved, state = state_dict["state"].get(i, {}), self.state.get(p, {})
            for key in _Q8_KEYS:
                value = saved.get(key)
                if torch.is_tensor(value):
                    if key == "momentum_absmax":
                        from .muon_8bit import q8_row_absmax

                        # Saved before row-blocked absmax: the same blocks, one row per weight row.
                        value = q8_row_absmax(saved.get("momentum_q"), value)
                    state = self.state[p]
                    # Via torch's state policy (offload may move it); a saved-dtype stand-in keeps codes int8.
                    policy = torch.optim.Optimizer._process_value_according_to_param_policy
                    stand_in = torch.empty(0, dtype = value.dtype, device = p.device)
                    out = policy(stand_in, value.clone(), i, state_dict["param_groups"], key)
                    if out.dtype != value.dtype:
                        out = value.to(device = out.device, dtype = value.dtype)
                    state[key] = out
        defaults = self.__dict__.get("_route_defaults") or _default_routes()
        for group, use_muon in zip(self.param_groups, routes):
            use_muon = bool(group.setdefault("use_muon", use_muon))
            for key, value in defaults[use_muon].items():
                group.setdefault(key, value)
        for hook in list((hooks[names[1]] or {}).values()):
            hook(self)

    @torch.no_grad()
    def step(self, closure = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # An expert slice (or tensor parallel's) no token reached has no gradient here, but its peers exchange theirs.
        cut = not _compiling() and [
            p
            for g in self.param_groups
            if g.get("use_muon", False)
            for p in g["params"]
            if _may_miss_grad(p)
        ]
        if cut:
            from ..models.shard_axes import join_missing_grads
            join_missing_grads(cut)
        replicas = self._half_gram_replicas()
        with replicas if replicas is not None else contextlib.nullcontext():
            for group in self.param_groups:
                if group.get("use_muon", False):
                    depth = getattr(_HALF_GRAM_PAUSED, "depth", 0)
                    try:
                        with _auto_ns_dtype(self.ns_dtype is None):
                            self._muon_group(group)
                    finally:
                        _HALF_GRAM_PAUSED.depth = depth
                else:
                    self._adamw_group(group)
        if replicas is not None:
            self._agree_half_gram()
        return loss

    def _half_gram_replicas(self):
        if not _replica_ranks() or _compiling():
            return None
        state = self.__dict__.get("_half_gram_agreement")
        if state is None:
            state = self._half_gram_agreement = _half_gram_replicas({}, set())
            state.groups, state.same_cards = None, False
        return state

    def _agree_half_gram(self):
        """Replicas must call this equally often or hang. New stacks re-agree only when every replica stacks the same
        way: DDP gives each the same grads, but stack caps follow the card."""
        state = self._half_gram_agreement
        follows = getattr(self.__dict__.get("_unsloth_state_offloader"), "chunks_follow_rank", None)
        if callable(follows) and follows():
            # Per-rank chunks make stacks differ: no collective; wanted stacks go to cuBLAS, equal on every replica.
            state.table.update(dict.fromkeys(state.wanted, False))
            state.wanted.clear()
            return
        if state.groups == len(self.param_groups) and not (state.wanted and state.same_cards):
            state.wanted.clear()
            return
        state.groups = len(self.param_groups)
        mode = os.environ.get(_HALF_GRAM_ENV, "1").strip().lower()
        if mode in ("0", "false", "no", "off"):
            state.wanted.clear()
            return
        import torch.distributed as dist

        pg = self._ns_process_group()
        params = [p for group in self.param_groups for p in group["params"]]
        device = _collective_device(pg, params) if pg is not None else None
        if device is None:
            state.table.update(dict.fromkeys(state.wanted, False))
            state.wanted.clear()
            return
        cards = zlib.crc32(
            repr(sorted({_stacking(p.device, self.ns_dtype) for p in params})).encode()
        )
        same = _agree_half_gram(state.table, state.wanted, pg, device, cards)
        # Only DDP's own group proves replicas (same parameters, same grads); an explicit group may not.
        state.same_cards = same and self.process_group is None
        if dist.get_rank(pg) == 0 and any(state.table.values()):
            print(
                f"Unsloth: Muon half-Gram agreed on {sum(state.table.values())} of {len(state.table)} stacks across {dist.get_world_size(pg)} replicas."
            )

    def _muon_group(self, group):
        if not self.__dict__.get("momentum_8bit", False):
            return self._muon_params(group, group["params"], False)
        floor = _muon_8bit_min_numel()
        sr = self.__dict__.get("_unsloth_sr_muon")
        small = [p for p in group["params"] if not _q8_eligible(p, floor, sr)]
        if not small:
            return self._muon_params(group, group["params"], True)
        large = [p for p in group["params"] if _q8_eligible(p, floor, sr)]
        depth = getattr(_HALF_GRAM_PAUSED, "depth", 0)
        self._muon_params(group, small, False)
        # The small weights' graph fallback pauses half-Gram; the 8-bit weights never graph, so they keep it.
        _HALF_GRAM_PAUSED.depth = depth
        if large:
            self._muon_params(group, large, True)

    def _muon_params(self, group, members, eight):
        # Owner Newton-Schulz of 2-D row shards leaves its last reply all_to_all in flight while the local expert
        # stacks and replicated weights step, then applies it (UNSLOTH_MUON_FSDP2_OVERLAP=0 applies it first).
        # Unbatched steps stack whole expert outputs (no chunk cap) and distributed_ns gathers world-sized buffers,
        # so both keep the serial order. A compiled step skips the row-shard path, so it never defers (Dynamo on
        # torch 2.10 / 2.11 cannot trace the empty flush).
        compiling = _compiling()
        if compiling and eight and any(_is_dtensor(p) for p in members):
            # Sharded 8-bit momentum steps only through the row-shard path, which tracing skips: run it eagerly.
            # No-grad steps trace; dynamic=True falls back (Dynamo on torch 2.14/2.15 breaks on a sharded grad read).
            if not _static_shapes_traced() or any(p.grad is not None for p in members):
                return _muon_params_eager(self, group, members, eight)
        overlap = not compiling and _overlap_local_on() and self.batched and not self.distributed_ns
        deferred = _Deferred() if overlap else None
        self._muon_params_body(group, members, eight, deferred)
        if deferred is not None:
            deferred.flush()

    def _muon_params_body(self, group, members, eight, deferred):
        params, grads, bufs = [], [], []
        for p in members:
            if p.grad is None:
                continue
            if torch.is_complex(p):
                raise RuntimeError("Muon does not support complex parameters")
            if p.grad.is_sparse:
                raise RuntimeError("Muon does not support sparse gradients")
            state = self.state[p]
            if eight:
                buf = _q8_momentum(self, state, p)
            else:
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = _full_momentum(state, p.grad)
                buf = state["momentum_buffer"]
            params.append(p)
            grads.append(p.grad)
            bufs.append(buf)
        if not params:
            # Still join the layout gather with no params, or peers hang.
            self._ns_group([], [])
            return
        sr = self.__dict__.get("_unsloth_sr_muon")
        sr_steps = {}
        if sr is not None and sr.active():
            for p, buf in zip(params, bufs):
                # A DTensor rounds only on the row-shard path (each local shard at its global offset).
                if sr.covers(p) and (
                    not _is_dtensor(p)
                    or (
                        not eight
                        and (_row_sharded(p, p.grad, buf) or _side_sharded(p, p.grad, buf))
                        is not None
                    )
                ):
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
        spec_owners = params
        if not _compiling():
            rows = self._row_shards(group, params, grads, bufs, sr_steps, lr, deferred)
            if rows is not None:
                params, grads, bufs, spec_owners = rows
                if not params:
                    self._ns_group([], [])
                    return
        owners, bases = params, [0] * len(params)
        if self.__dict__.get("fused_blocks") and _split_fused_on():
            params, grads, bufs, owners, bases = self._split_fused(
                params, grads, bufs, sr_steps, spec_owners
            )
        if not sr_steps and not eight:
            graphed = self._graph_step(group, params, grads, bufs, lr, deferred)
            if graphed:
                return
            if graphed is None and _replica_ranks():
                # Graph-eligible on replicas: another rank may replay its cuBLAS capture, so step eagerly on cuBLAS
                # too (step() restores the depth).
                _HALF_GRAM_PAUSED.depth = getattr(_HALF_GRAM_PAUSED, "depth", 0) + 1
        held = [t for b in bufs for t in b[:2]] if eight else bufs
        if not self.batched or not _foreach_ok(params + grads + held):
            self._ns_group([], [])
            for p, g, buf, owner, base in zip(params, grads, bufs, owners, bases):
                if eight:
                    if not _foreach_ok([p, g]):
                        raise RuntimeError(
                            "Unsloth: Muon 8-bit momentum takes whole matrices; sharded (DTensor) weights are not supported."
                        )
                    update = _q8_update(g, buf, momentum, nesterov)
                else:
                    buf.lerp_(g, 1 - momentum)
                    update = g.lerp(buf, momentum) if nesterov else buf
                dtype = _ns_dtype(update.device, self.ns_dtype)
                if update.ndim == 2:
                    update = _zeropower_2d(update, coefficients, ns_steps, eps, dtype, fp16_acc)
                elif type(update) is torch.Tensor and update.size(0) > 0 and not _compiling():
                    # Fill the stack per expert (a list plus torch.stack held two expert updates); a scratch update,
                    # never the momentum buffer, doubles as the stack.
                    scratch = eight or nesterov
                    stack = None
                    for i in range(update.size(0)):
                        slot = None if stack is None else stack[i]
                        piece = _zeropower_2d(
                            update[i], coefficients, ns_steps, eps, dtype, fp16_acc, out = slot
                        )
                        if stack is None:
                            same = scratch and piece.dtype == update.dtype
                            stack = update if same else piece.new_empty(update.shape)
                            slot = stack[i]
                        if piece is not slot:
                            slot.copy_(piece)
                        del piece, slot
                    update = stack
                    del stack
                else:
                    update = torch.stack(
                        [
                            _zeropower_2d(u, coefficients, ns_steps, eps, dtype, fp16_acc)
                            for u in update.unbind(0)
                        ]
                    )
                alpha = -_adjust_lr(lr, adjust_lr_fn, p.shape)
                if id(owner) in sr_steps:
                    sr.update_(
                        self, owner, p.detach(), update, base, decay, alpha, sr_steps[id(owner)]
                    )
                    continue
                p.mul_(1 - lr * weight_decay)
                p.add_(update, alpha = alpha)
            return

        if not eight:
            torch._foreach_lerp_(bufs, grads, 1 - momentum)

        chunks = []
        # DDP replicas never take the Gram-space path (_use_gram_gpu), so they keep the usual cap.
        layout_gram = not _replica_ranks()
        for layout, count, m, n, device, dtype, stack_dtype in _chunk_layout(
            grads, self.ns_dtype, gram = layout_gram
        ):
            alpha = -_adjust_lr(lr, adjust_lr_fn, (m, n))
            chunk = []
            for i, e, k in layout:
                p, g, buf = params[i], grads[i], bufs[i]
                if e is None:
                    chunk.append((p, g, buf, owners[i], bases[i]))
                else:
                    piece = _q8_slice(buf, e, k) if eight else buf[e : e + k]
                    chunk.append(
                        (p[e : e + k], g[e : e + k], piece, owners[i], bases[i] + e * m * n)
                    )
            chunks.append((chunk, count, m, n, device, dtype, stack_dtype, alpha))

        ns = (coefficients, ns_steps, eps, momentum, nesterov, fp16_acc)
        apply = (lr, weight_decay, decay, sr, sr_steps)
        pg = self._ns_group(params, chunks)
        if pg is not None:
            return self._ns_owned(chunks, ns, apply, pg)
        for c in chunks:
            if _compiling():
                self._ns_apply(c, self._ns_chunk(c, ns), apply)
            else:
                self._ns_or_split(c, ns, apply)

    def _ns_or_split(
        self,
        c,
        ns,
        apply,
        advanced = False,
        retry = False,
        journal = None,
    ):
        """One stack's update; a Gram-cap stack out of memory anywhere before its weights change (the stack, the
        Nesterov temporary, Newton-Schulz) retries on the usual cap's smaller stacks, as without the Gram-space path.
        The momentum already advanced (8-bit: in the fill) is read back, never advanced twice. A retried stack out of
        memory halves again, down to one matrix, so the retry cannot stop with its momentum advanced and some of its
        weights unchanged where one more split would fit. A stack that cannot split re-raises: the same allocation
        would fail again. A failed retry restores what it wrote, so the stack is as its first attempt left it."""
        filled = [0, False]
        mark = weights = None if journal is None else len(journal)
        try:
            if journal is not None:
                # Before the stack: a backup then never sits beside the Newton-Schulz output, and one that runs out
                # of memory splits this stack like any other allocation here.
                if not advanced and isinstance(c[0][0][2], _Q8Momentum):
                    journal.extend(_host_copies(t for _, _, buf, *_ in c[0] for t in buf[:2]))
                weights = len(journal)
                journal.extend(_host_copies(p for p, *_ in c[0]))
            O = self._ns_chunk(c, ns, filled = filled, advanced = advanced)
        except torch.cuda.OutOfMemoryError:
            parts = _oom_parts(c, *filled, advanced = advanced, retry = retry)
            if parts is None:
                raise
            if mark is not None:
                # No weight changed (and no momentum, before the fill): the smaller stacks back up their own parts.
                del journal[(weights if filled[0] else mark) :]
            O = None
        if O is not None:
            self._ns_apply(c, O, apply)
            return
        # Out of the except block: its traceback no longer holds the failed stack.
        torch.cuda.empty_cache()
        advanced = advanced or filled[1]
        if journal is not None:
            for part in parts:
                self._ns_or_split(part, ns, apply, advanced = advanced, retry = True, journal = journal)
            return
        journal = []
        try:
            for part in parts:
                self._ns_or_split(part, ns, apply, advanced = advanced, retry = True, journal = journal)
        except BaseException:
            torch.cuda.empty_cache()
            with torch.no_grad():
                for t, saved in reversed(journal):
                    try:
                        t.copy_(saved)
                    except torch.cuda.OutOfMemoryError:
                        # Restore the rest; the original error is re-raised below.
                        pass
            raise
        finally:
            del journal

    def _split_fused(
        self,
        params,
        grads,
        bufs,
        sr_steps,
        spec_owners = None,
    ):
        """Per-block views of fused weights, cached so ids stay stable for CUDA graphs and replicas."""
        cache = self.__dict__.get("_fused_views")
        if cache is None:
            cache = self.__dict__["_fused_views"] = {}
        compiling = _compiling()
        if spec_owners is None:
            spec_owners = params
        out = ([], [], [], [], [])
        for p, g, buf, spec_owner in zip(params, grads, bufs, spec_owners):
            spec = self.fused_blocks.get(id(spec_owner))
            if spec_owner is not p and spec is not None and spec[0] == 0:
                # An unwrapped Shard(0) 3-D expert stack cannot split along its sharded dim 0.
                spec = None
            views = None
            q8 = isinstance(buf, _Q8Momentum)
            if q8 and spec is not None:
                if not (p.ndim == 2 and buf[1].shape[0] == p.shape[0] and _q8_row_blocks(spec)):
                    spec = None
            if (
                spec is not None
                and _foreach_ok([p, g, buf[0] if q8 else buf])
                and g.shape == p.shape == (buf[0] if q8 else buf).shape
                and _spec_covers(spec, p.shape)
            ):
                if compiling:
                    views = _block_views(p, spec)  # no data_ptr: it breaks the graph
                else:
                    hit = cache.get(id(p))
                    if (
                        hit is None
                        or hit[0] is not p
                        or hit[1] != (p.data_ptr(), p.shape, p.stride())
                    ):
                        hit = cache[id(p)] = (
                            p,
                            (p.data_ptr(), p.shape, p.stride()),
                            _block_views(p, spec),
                        )
                    views = hit[2]
                if id(p) in sr_steps and not all(v.is_contiguous() for v in views):
                    views = None  # stochastic rounding needs contiguous spans
            if views is None:
                for row, t in zip(out, (p, g, buf, p, 0)):
                    row.append(t)
                continue
            axis, slices = spec
            n, stride = p.shape[axis], p.stride(axis)
            if q8:
                # _q8_slice carries the first block offset into stochastic rounding.
                pieces = [
                    _q8_slice(buf, range(n)[s].start, v.shape[0]) for s, v in zip(slices, views)
                ]
            else:
                pieces = _block_views(buf, spec)
            for v, gv, bv, s in zip(views, _block_views(g, spec), pieces, slices):
                for row, t in zip(out, (v, gv, bv, p, range(n)[s].start * stride)):
                    row.append(t)
        return out

    def _row_shards(
        self,
        group,
        params,
        grads,
        bufs,
        sr_steps,
        lr,
        deferred = None,
    ):
        """2-D row shards go to _owner_ns, expert stacks step on their local tensors; returns the leftovers, or
        None if none. Stochastically rounded stacks step here; the rest join the regular path through their stable
        local tensors (DTensor.to_local() makes a new wrapper each call, which would defeat the CUDA graph cache)."""
        specs = {}
        for i, p in enumerate(params):
            # 8-bit momentum: (codes, absmax, seed, first block) of the local shard; its DTensor state matches p.
            q8 = isinstance(bufs[i], _Q8Momentum)
            spec = _row_sharded(p, grads[i], p if q8 else bufs[i])
            if spec is None and id(p) not in (self.__dict__.get("fused_blocks") or ()):
                spec = _side_sharded(p, grads[i], p if q8 else bufs[i])
            if spec is not None:
                specs[i] = spec
        if not specs:
            return None
        params, grads, bufs = list(params), list(grads), list(bufs)
        spec_owners = list(params)
        sharded = [params[i] for i in specs]
        drop = {i for i in specs if params[i].ndim == 2 or id(params[i]) in sr_steps}
        owned, rounded = [], []
        for i, spec in specs.items():
            if params[i].ndim == 2:
                owned.append((params[i], grads[i], bufs[i], spec))
                continue
            _SHARDED_CALLS["local_stacks"] += 1
            if id(params[i]) in sr_steps:
                rounded.append((params[i], grads[i], bufs[i], spec))
                continue
            if isinstance(bufs[i], _Q8Momentum):
                params[i], grads[i] = _local_of(params[i]), _local_of(grads[i])
            else:
                params[i], grads[i], bufs[i] = (
                    _local_of(t) for t in (params[i], grads[i], bufs[i])
                )
            if params[i].numel() == 0:
                # More ranks than experts: nothing here (torch.stack of no matrices raises).
                drop.add(i)
        keep = [i for i in range(len(params)) if i not in drop]
        held = [
            t
            for i in keep
            for t in (bufs[i][:2] if isinstance(bufs[i], _Q8Momentum) else (bufs[i],))
        ]
        if deferred is not None and not _foreach_ok(
            [t for i in keep for t in (params[i], grads[i])] + held
        ):
            # Leftover DTensors take the per-matrix fallback, which stacks whole outputs: apply the reply first.
            deferred = None
        if owned and deferred is not None:
            # Everything but the owned rows steps before the reply lands: local stacks and replicated weights.
            counts = {}
            for i, p in enumerate(params):
                local = _local_of(p) if _is_dtensor(p) else p
                if (i in specs and p.ndim == 2) or local.ndim not in (2, 3) or not local.numel():
                    continue
                key = (tuple(local.shape[-2:]), _ns_dtype(local.device, self.ns_dtype))
                counts[key] = counts.get(key, 0) + (1 if local.ndim == 2 else local.shape[0])
            deferred.local_peak = local_stacks_peak_bytes(counts)
        if owned:
            self._owner_ns(group, owned, lr, sr_steps, deferred)
        if rounded:
            self._rounded_stacks(group, rounded, lr, sr_steps)
        # Writes go to the local shards, which leaves the DTensors' own version counters unchanged.
        if deferred is None:
            _bump_versions(sharded)
        else:
            deferred.append(lambda: _bump_versions(sharded))
        return (
            [params[i] for i in keep],
            [grads[i] for i in keep],
            [bufs[i] for i in keep],
            [spec_owners[i] for i in keep],
        )

    def _rounded_stacks(self, group, items, lr, sr_steps):
        """bfloat16 expert stacks under stochastic rounding: whole matrices per rank, rounded at their global offset."""
        sr = self.__dict__["_unsloth_sr_muon"]
        momentum, nesterov = group["momentum"], group["nesterov"]
        weight_decay = group["weight_decay"]
        decay = 1 - lr * weight_decay if weight_decay != 0 and lr != 0 else 1.0
        for p, g, buf, (mesh, dim) in items:
            lp, lg, lb = _local_of(p), _local_of(g), _local_of(buf)
            lb.lerp_(lg, 1 - momentum)
            if lp.numel() == 0:
                continue
            # Without replicas each expert has one owner, so the half-Gram needs no agreement
            replicated = any(mesh.size(d) > 1 for d in range(mesh.ndim) if d != dim)
            m, n = p.shape[-2:]
            start = _row_spans(p.shape[0], mesh.size(dim))[mesh.get_local_rank(dim)][0]
            alpha = -_adjust_lr(lr, group["adjust_lr_fn"], (m, n))
            dtype = _ns_dtype(lp.device, self.ns_dtype)
            # Bounded Newton-Schulz workspace, as _chunk_layout splits stacks.
            stack_dtype = torch.float32 if dtype == torch.float16 else dtype
            per = _per_stack(
                lp.device, m, n, dtype, stack_dtype, gram = not replicated, count = lp.size(0)
            )
            usual = _per_stack(lp.device, m, n, dtype, stack_dtype, gram = False)
            device = lp.device

            def ns(e, k):
                b = lb[e : e + k]
                update = lg[e : e + k].lerp(b, momentum) if nesterov else b
                with contextlib.nullcontext() if replicated else _single_owner_newton_schulz():
                    return zeropower_via_newtonschulz(
                        update, group["ns_coefficients"], group["ns_steps"], group["eps"], dtype,
                        self.ns_fp16_accumulate,
                    )  # fmt: skip

            spans = (
                _stack_spans(lp.size(0), per, usual, lambda k: _gram_stack_works(device, m, n, k))
                if per > usual
                else [(e, min(per, lp.size(0) - e)) for e in range(0, lp.size(0), per)]
            )
            for e, k in spans:
                # The momentum advanced above: a Gram-cap stack out of memory before its weights change retries
                # on the usual cap's stacks, which read it again.
                try:
                    update = ns(e, k)
                except torch.cuda.OutOfMemoryError:
                    if k <= usual:
                        raise
                    update = None
                if update is not None:
                    sr.update_(
                        self, p, lp[e : e + k], update, (start + e) * m * n, decay, alpha,
                        sr_steps[id(p)],
                    )  # fmt: skip
                    # Not alive through the next stack's Newton-Schulz.
                    del update
                    continue
                torch.cuda.empty_cache()
                for j in range(e, e + k, usual):
                    kj = min(usual, e + k - j)
                    sr.update_(
                        self, p, lp[j : j + kj], ns(j, kj), (start + j) * m * n, decay, alpha,
                        sr_steps[id(p)],
                    )  # fmt: skip

    def _fit_rounds(self, shapes, owners, world, pg, device, stack_dtype, dtype, gather_temp):
        """Owner rounds at the configured size, split into more rounds when their buffers would not fit the free
        memory of the smallest rank (every rank must pair the same all_to_all calls, so the ranks agree on it)."""
        budget = _round_bytes()
        if not _round_guard_on() or not (
            os.environ.get(_FREE_MB_ENV, "").strip() or device.type == "cuda"
        ):
            return _owner_rounds(shapes, owners, world, stack_dtype, budget)
        key = (
            tuple(shapes), world, budget, str(stack_dtype), str(dtype), gather_temp, self.batched,
            str(self.ns_dtype), _stacking(device, self.ns_dtype), _gram_gpu_planned_rows(device),
        )  # fmt: skip
        ladder = _ROUND_LADDERS.get(key)
        if ladder is None:
            ladder = _round_ladder(
                shapes, owners, world, device, stack_dtype, dtype, gather_temp, self.batched,
                self.ns_dtype, budget,
            )  # fmt: skip
            _ROUND_LADDERS[key] = ladder
        if len(ladder) == 1:
            # Nothing to split: one weight per owner per round already.
            return ladder[0][2]
        headroom = _owner_headroom(device)
        if headroom is None:
            return ladder[0][2]
        import torch.distributed as dist

        # Peaks depend on the local stack layout, so agree on which sizes fit on every rank, not on headroom.
        fits = torch.tensor(
            [int(peak <= headroom) for _, peak, _ in ladder], dtype = torch.int32, device = device
        )
        dist.all_reduce(fits, op = dist.ReduceOp.MIN, group = pg)
        _SHARDED_CALLS["guards"] += 1
        fits = fits.tolist()
        pick = fits.index(1) if 1 in fits else len(ladder) - 1
        if pick:
            _SHARDED_CALLS["split_steps"] += 1
        return ladder[pick][2]

    def _owner_ns(
        self,
        group,
        members,
        lr,
        sr_steps,
        deferred = None,
    ):
        """Newton-Schulz once per 2-D weight on its owner rank (DTensor NS would run collectives every iteration)."""
        meshes = {}
        for p, g, buf, spec in members:
            # CPUOffloadPolicy keeps some shards on the host: group by device too.
            key = (*spec[:2], _part_of(p).device, *spec[2:])
            if key not in meshes:
                meshes[key] = []
            meshes[key].append((p, g, buf))
        for j, ((mesh, dim, host, *flip), items) in enumerate(meshes.items()):
            if j and deferred is not None:
                # Only the last mesh's reply stays in flight: the local estimate prices one.
                deferred.flush()
            turned = {"flip": True} if flip and flip[0] else {}
            self._owner_ns_mesh(group, mesh, dim, host, items, lr, sr_steps, deferred, **turned)

    def _owner_ns_mesh(
        self,
        group,
        mesh,
        dim,
        host,
        items,
        lr,
        sr_steps,
        deferred = None,
        flip = False,
    ):
        """flip: the weights are cut by columns, so their transposes are cut by rows; Newton-Schulz of the transpose is
        the transpose."""
        import torch.distributed as dist

        momentum, nesterov = group["momentum"], group["nesterov"]
        ns = (group["ns_coefficients"], group["ns_steps"], group["eps"], self.ns_fp16_accumulate)
        weight_decay = group["weight_decay"]
        pg, world, rank = mesh.get_group(dim), mesh.size(dim), mesh.get_local_rank(dim)
        shapes, whole = zip(*(_whole_shapes(p) for p, _, _ in items))
        lp = [_part_of(p) for p, _, _ in items]
        lg = [_part_of(g) for _, g, _ in items]
        eight = isinstance(items[0][2], _Q8Momentum)
        lb = [buf if eight else _part_of(buf) for _, _, buf in items]
        if flip:
            shapes = [(n, m) for m, n in shapes]
            lp, lg = [t.mT for t in lp], [t.mT for t in lg]
            lb = lb if eight else [t.mT for t in lb]
        sr = self.__dict__.get("_unsloth_sr_muon")
        # HSDP: each replica group runs the same owner Newton-Schulz, so the replicas' half-Gram rule applies there
        # (only stacks every replica agreed on); one shard group alone has a single owner per weight.
        replicated = any(mesh.size(d) > 1 for d in range(mesh.ndim) if d != dim)
        device = host
        if host.type != mesh.device_type:
            # NCCL takes device tensors only: rows travel and Newton-Schulz runs on the mesh device.
            device = torch.device(
                mesh.device_type, getattr(torch, mesh.device_type).current_device()
            )
        dtype = _ns_dtype(device, self.ns_dtype)
        stack_dtype = torch.float32 if dtype == torch.float16 else dtype
        spans = [_row_spans(m, world) for m, _ in shapes]
        for t, (m, n), span in zip(lp, shapes, spans):
            lo, hi = span[rank]
            if tuple(t.shape) != (hi - lo, n):
                raise RuntimeError(
                    f"Unsloth: Muon expected rows {lo}:{hi} of a {m} x {n} weight, "
                    f"got a local shard of shape {tuple(t.shape)}."
                )
        if not eight:
            torch._foreach_lerp_(lb, lg, 1 - momentum)
        owners = _assign_owners(shapes, world)
        gather_temp = 0
        if eight and host != device:
            gather_temp = 4  # the float32 update made on the host, then copied over
        elif not eight and nesterov and host == device and any(g.dtype != stack_dtype for g in lg):
            gather_temp = max(g.element_size() for g in lg)
        rounds = self._fit_rounds(
            shapes, owners, world, pg, device, stack_dtype, dtype, gather_temp
        )
        _SHARDED_CALLS["owner_matrices"] += sum(1 for o in owners if o == rank)
        decay = None
        if weight_decay != 0 and lr != 0:
            # 0-dim fp32 factor: on CPU a Python float would round to bf16 first.
            decay = torch.tensor(1 - lr * weight_decay, dtype = torch.float32, device = host)
        decay_value = 1 - lr * weight_decay if weight_decay != 0 and lr != 0 else 1.0
        adjust_lr_fn = group["adjust_lr_fn"]
        rounding = sr is not None and any(id(p) in sr_steps for p, _, _ in items)
        # CPU adds round by layout, so tall replies use the single-process strides; CUDA keeps contiguous rows.
        columns = host.type == "cpu" and device.type == "cpu"
        split_on = bool(self.__dict__.get("fused_blocks")) and _split_fused_on()
        block_specs = [
            _owner_block_spec(
                p, self.fused_blocks.get(id(p)) if split_on else None, id(p) in sr_steps, eight
            )
            for p, _, _ in items
        ]

        def send_rows(owned):
            order = [i for o in range(world) for i in owned[o]]
            splits = [sum(lp[i].numel() for i in owned[o]) for o in range(world)]
            recv_splits = [
                sum((spans[i][s][1] - spans[i][s][0]) * shapes[i][1] for i in owned[rank])
                for s in range(world)
            ]
            return order, splits, recv_splits

        def gather(k):
            owned = rounds[k]
            order, splits, recv_splits = send_rows(owned)
            send = torch.empty(sum(splits), dtype = stack_dtype, device = device)
            views, offset = [], 0
            for i in order:
                views.append(send[offset : offset + lp[i].numel()].view(lp[i].shape))
                offset += lp[i].numel()
            g_, b_ = [lg[i] for i in order], [lb[i] for i in order]
            if eight:
                # The momentum steps here, once per weight: the update goes straight into the send rows.
                for v, g, b in zip(views, g_, b_):
                    if v.numel() == 0:
                        continue
                    if flip:
                        v.copy_(_q8_update(g.mT, b, momentum, nesterov).mT)
                    elif host == device:
                        _q8_update(g, b, momentum, nesterov, out = v)
                    else:
                        v.copy_(_q8_update(g, b, momentum, nesterov))
            elif views:
                if not nesterov:
                    torch._foreach_copy_(views, b_)
                elif host == device and all(g.dtype == stack_dtype for g in g_):
                    torch._foreach_copy_(views, g_)
                    torch._foreach_lerp_(views, b_, momentum)
                else:
                    torch._foreach_copy_(views, torch._foreach_lerp(g_, b_, momentum))
            del views
            recv = torch.empty(sum(recv_splits), dtype = stack_dtype, device = device)
            work = dist.all_to_all_single(recv, send, recv_splits, splits, group = pg, async_op = True)
            _SHARDED_CALLS["collectives"] += 1
            return work, send, recv, owned, splits, recv_splits

        def orthogonalize(owned, box, splits, recv_splits):
            # box: the only reference to the received rows, so they are freed before the reply is built.
            recv = box.pop()
            mine = owned[rank]
            src, base = {}, 0
            for s in range(world):
                for i in mine:
                    lo, hi = spans[i][s]
                    k = (hi - lo) * shapes[i][1]
                    src[(i, s)] = recv[base : base + k].view(hi - lo, shapes[i][1])
                    base += k
            out_rows = {}
            if mine:
                units = []
                for i in mine:
                    spec = block_specs[i]
                    if spec is None:
                        units.append((i, None, shapes[i]))
                        continue
                    axis, slices = spec
                    m, n = shapes[i]
                    for sl in slices:
                        bshape = (len(range(m)[sl]), n) if axis == 0 else (m, len(range(n)[sl]))
                        units.append((i, (axis, sl), bshape))
                placeholders = [_Matrix(bshape, device) for _, _, bshape in units]
                layout = (
                    _chunk_layout(placeholders, self.ns_dtype, gram = not replicated)
                    if self.batched
                    else [
                        ([(j, None, 1)], 1, *bshape, device, dtype, stack_dtype)
                        for j, (_, _, bshape) in enumerate(units)
                    ]
                )
                full_src = {}
                for pieces, count, m, n, _, ns_dtype, sdtype in layout:
                    X = torch.empty((count, m, n), dtype = sdtype, device = device)
                    dst, srcs = [], []
                    for pos, (j, _, _) in enumerate(pieces):
                        i, sub, _ = units[j]
                        if sub is None:
                            for s in range(world):
                                lo, hi = spans[i][s]
                                if hi > lo:
                                    dst.append(X[pos, lo:hi])
                                    srcs.append(src[(i, s)])
                        elif sub[0] == 0 and sub[1].step in (None, 1):
                            b_lo, b_hi, _ = sub[1].indices(shapes[i][0])
                            for s in range(world):
                                lo, hi = spans[i][s]
                                o0, o1 = max(lo, b_lo), min(hi, b_hi)
                                if o1 > o0:
                                    dst.append(X[pos, o0 - b_lo : o1 - b_lo])
                                    srcs.append(src[(i, s)][o0 - lo : o1 - lo])
                        else:
                            if i not in full_src:
                                full_src[i] = torch.cat(
                                    [
                                        src[(i, s)]
                                        for s in range(world)
                                        if spans[i][s][1] > spans[i][s][0]
                                    ],
                                    dim = 0,
                                )
                            axis, sl = sub
                            dst.append(X[pos])
                            srcs.append(full_src[i][sl] if axis == 0 else full_src[i][:, sl])
                    if dst:
                        torch._foreach_copy_(dst, srcs)
                    del dst, srcs
                    holder = [X]
                    del X
                    with contextlib.nullcontext() if replicated else _single_owner_newton_schulz():
                        O = _orthogonalize_owned(holder, ns[0], ns[1], ns[2], ns_dtype, ns[3])
                    O = O.to(dtype)
                    for pos, (j, _, _) in enumerate(pieces):
                        i, sub, _ = units[j]
                        if sub is None:
                            out_rows[i] = O[pos]
                        else:
                            if i not in out_rows:
                                out_rows[i] = torch.empty(shapes[i], dtype = dtype, device = device)
                            axis, sl = sub
                            if axis == 0:
                                out_rows[i][sl].copy_(O[pos])
                            else:
                                out_rows[i][:, sl].copy_(O[pos])
                del full_src
            del src, recv
            back = torch.empty(sum(recv_splits), dtype = dtype, device = device)
            dst, srcs, base = [], [], 0
            for s in range(world):
                for i in mine:
                    lo, hi = spans[i][s]
                    k = (hi - lo) * shapes[i][1]
                    if k:
                        if block_specs[i] is None:
                            dst.append(
                                _reply_rows(back[base : base + k], hi - lo, *shapes[i], columns)
                            )
                        else:
                            dst.append(back[base : base + k].view(hi - lo, shapes[i][1]))
                        srcs.append(out_rows[i][lo:hi])
                    base += k
            if dst:
                torch._foreach_copy_(dst, srcs)
            del dst, srcs, out_rows
            ret = torch.empty(sum(splits), dtype = dtype, device = device)
            work = dist.all_to_all_single(ret, back, splits, recv_splits, group = pg, async_op = True)
            _SHARDED_CALLS["collectives"] += 1
            return [work, back, ret, owned]

        def apply(pending):
            # The work handle keeps its buffers alive: drop it with the reply rows once received.
            work, back, ret, owned = pending
            pending.clear()
            work.wait()
            del work, back
            if host != device:
                ret = ret.to(host)
            buckets, buckets_meta, offset = {}, {}, 0
            for i in [i for o in range(world) for i in owned[o]]:
                k = lp[i].numel()
                spec = block_specs[i]
                if spec is None:
                    key = whole[
                        i
                    ]  # the learning rate follows the whole weight, without expert padding
                    if key not in buckets:
                        buckets[key] = ([], [])
                        buckets_meta[key] = []
                    buckets_meta[key].append((i, spans[i][rank][0] * shapes[i][1]))
                    out_i = _reply_rows(
                        ret[offset : offset + k], lp[i].size(0), *shapes[i], columns
                    )
                    buckets[key][0].append(lp[i].mT if flip else lp[i])
                    buckets[key][1].append(out_i.mT if flip else out_i)
                elif k:
                    out_i = ret[offset : offset + k].view(lp[i].shape)
                    axis, slices = spec
                    m, n = shapes[i]
                    lo, hi = spans[i][rank]
                    for sl in slices:
                        if axis == 0:
                            lsl, g0 = _local_row_slice(sl, m, lo, hi)
                            if lsl is None:
                                continue
                            bshape = (len(range(m)[sl]), n)
                            t_sub, o_sub = lp[i][lsl], out_i[lsl]
                            start = g0 * n
                        else:
                            bshape = (m, len(range(n)[sl]))
                            t_sub, o_sub = lp[i][:, sl], out_i[:, sl]
                            start = lo * n
                        if bshape not in buckets:
                            buckets[bshape] = ([], [])
                            buckets_meta[bshape] = []
                        buckets_meta[bshape].append((i, start))
                        buckets[bshape][0].append(t_sub)
                        buckets[bshape][1].append(o_sub)
                offset += k
            for (m, n), (targets, outs) in buckets.items():
                alpha = -_adjust_lr(lr, adjust_lr_fn, (m, n))
                if rounding:
                    plain_targets, plain_outs = [], []
                    for (i, start), t, o in zip(buckets_meta[(m, n)], targets, outs):
                        if id(items[i][0]) in sr_steps:
                            sr.update_(
                                self, items[i][0], t, o, start, decay_value, alpha,
                                sr_steps[id(items[i][0])],
                            )  # fmt: skip
                        else:
                            plain_targets.append(t)
                            plain_outs.append(o)
                    targets, outs = plain_targets, plain_outs
                    if not targets:
                        continue
                if decay is not None:
                    torch._foreach_mul_(targets, decay)
                torch._foreach_add_(targets, outs, alpha = alpha)

        pending_gather, pending_back = gather(0), None
        for k in range(len(rounds)):
            work, send, recv, owned, splits, recv_splits = pending_gather
            pending_gather = None
            work.wait()
            # The work handle holds the send and receive buffers: free it so the rows go once used.
            del work, send
            pending_gather = gather(k + 1) if k + 1 < len(rounds) else None
            box = [recv]
            del recv
            back = orthogonalize(owned, box, splits, recv_splits)
            if pending_back is not None:
                apply(pending_back)
            pending_back = back
        _SHARDED_CALLS["rounds"] += len(rounds)
        if deferred is None or not _reply_tail_fits(device, deferred.local_peak):
            apply(pending_back)
        else:
            # The caller steps its local weights while this reply is in flight, then applies it.
            _SHARDED_CALLS["deferred_replies"] += 1
            deferred.append(lambda: apply(pending_back))

    @staticmethod
    def _ns_chunk(
        c,
        ns,
        filled = None,
        advanced = False,
    ):
        """filled: [8-bit fills started, all of them finished]; advanced: they already were (an out of memory retry)."""
        chunk, count, m, n, device, dtype, stack_dtype, _ = c
        coefficients, ns_steps, eps, momentum, nesterov, fp16_acc = ns
        X = torch.empty((count, m, n), dtype = stack_dtype, device = device)
        views = _stack_views(X, chunk, m, n)
        chunk_grads = [g for _, g, *_ in chunk]
        chunk_bufs = [buf for _, _, buf, *_ in chunk]
        if isinstance(chunk_bufs[0], _Q8Momentum):
            for view, g, buf in zip(views, chunk_grads, chunk_bufs):
                if advanced:
                    _q8_read(g, buf, momentum, nesterov, view)
                    continue
                if filled is not None:
                    # Counted before the call: the PyTorch fallback writes codes block by block, so a fill that
                    # raises may have advanced part of its momentum.
                    filled[0] += 1
                _q8_update(g, buf, momentum, nesterov, out = view)
            if filled is not None:
                filled[1] = True
        elif not nesterov:
            torch._foreach_copy_(views, chunk_bufs)
        elif all(g.dtype == stack_dtype for g in chunk_grads):
            torch._foreach_copy_(views, chunk_grads)
            torch._foreach_lerp_(views, chunk_bufs, momentum)
        else:
            torch._foreach_copy_(views, torch._foreach_lerp(chunk_grads, chunk_bufs, momentum))
        holder = [X]
        del X, views
        return _orthogonalize_owned(holder, coefficients, ns_steps, eps, dtype, fp16_acc)

    def _ns_apply(self, c, O, apply):
        chunk, _, m, n, device, _, _, alpha = c
        lr, weight_decay, decay, sr, sr_steps = apply
        targets, outs = [], []
        if _stack_cast_ok(chunk, O, device, sr_steps):
            # One cast keeps the foreach add into float32 weights one multi-tensor kernel; widening casts are exact.
            O = _stack_cast(O, chunk[0][0].dtype)
        for (p, g, _, owner, start_at), out in zip(chunk, _stack_views(O, chunk, m, n)):
            if id(owner) in sr_steps:
                sr.update_(
                    self, owner, p.detach(), out, start_at, decay, alpha, sr_steps[id(owner)]
                )
            else:
                targets.append(p)
                outs.append(out)
        if not targets:
            return
        decayed = weight_decay != 0 and lr != 0
        if _fused_apply_ok(device, targets):
            kernel = _apply_kernel()
            done = 0
            if kernel is not None:
                try:
                    for p, out in zip(targets, outs):
                        kernel.apply_(p, out, 1 - lr * weight_decay if decayed else None, alpha)
                        done += 1
                except Exception as exc:
                    # A failed launch writes nothing, so this weight and the rest take the foreach path.
                    _FUSED_APPLY_BROKEN.append(repr(exc))
                    print(
                        f"Unsloth: Muon fused weight update failed ({exc!r}); using foreach from now on."
                    )
                # Raw launches skip the autograd version bump that in-place ops do.
                _bump_versions(targets[:done])
                _FUSED_APPLY_CALLS["triton"] += done
                if done == len(targets):
                    return
                targets, outs = targets[done:], outs[done:]
        if decayed:
            # 0-dim fp32 factor: on CPU a Python float would round to bf16 first.
            factor = torch.tensor(1 - lr * weight_decay, dtype = torch.float32, device = device)
            torch._foreach_mul_(targets, factor)
        torch._foreach_add_(targets, outs, alpha = alpha)

    def _graph_step(
        self,
        group,
        params,
        grads,
        bufs,
        lr,
        deferred = None,
    ):
        if _compiling() or not self.batched or self.distributed_ns:
            return False
        device = params[0].device
        if not _graph_device(device) or torch.version.hip is not None:
            return False
        if self.__dict__.get("_unsloth_state_offloader") is not None or not _graph_enabled():
            return False
        if _capturing_on(device) or _cuda_autocast() or not _foreach_ok(params + grads + bufs):
            return False
        # float32 weights only: addcmul_ would round the 0-dim lr factor to a half-precision weight dtype.
        if any(t.device != device for t in grads) or any(p.dtype != torch.float32 for p in params):
            return False
        weight_decay = group["weight_decay"]
        key = (
            tuple(p.data_ptr() for p in params),
            tuple(b.data_ptr() for b in bufs),
            tuple((g.device, g.dtype, g.shape) for g in grads),
            group["ns_coefficients"],
            group["ns_steps"],
            group["eps"],
            weight_decay != 0,
            self.ns_dtype,
            self.ns_fp16_accumulate,
            _MAX_STACK_BYTES,
            _WORKSPACE_EPOCH,
        )
        plans = self.__dict__.setdefault("_muon_graphs", {})
        ids = tuple(map(id, params))
        plan = plans.get(ids)
        if plan is None or plan.key != key:
            _drop_plan(plans, ids)
            while len(plans) >= _GRAPH_MAX_PLANS:
                _drop_plan(plans, next(iter(plans)))
            plans[ids] = plan = _GraphPlan(key)
            # Shapes decide this identically on every replica, so these stacks always step eagerly.
            plan.failed = plan.static = _graph_sizes(grads, self.ns_dtype) is None
            return False if plan.static else None
        if plan.failed:
            return False if plan.static else None
        if plan.graph is None:
            # Building and capturing a plan allocates beyond the local step's estimate: land the reply first.
            if deferred is not None:
                deferred.flush()
            if not plan.build(params, grads, bufs, self.ns_dtype, _retained_bytes(plans)):
                return None
        momentum = group["momentum"]
        with torch.cuda.device(device):
            torch._foreach_lerp_(bufs, grads, 1 - momentum)
            decay = 1 - lr * weight_decay
            alphas = [-_adjust_lr(lr, group["adjust_lr_fn"], (c[2], c[3])) for c in plan.chunks]
            plan.set_scalars([decay] + alphas)
            ns = (
                group["ns_coefficients"],
                group["ns_steps"],
                group["eps"],
                self.ns_fp16_accumulate,
            )
            plan.step(grads, momentum, group["nesterov"], ns, weight_decay != 0)
        _bump_versions(params)
        return True

    def _ns_group(self, params, chunks):
        """The process group to split Newton-Schulz over, or None to run every stack here (DDP-replicated only).
        Stack, device and content checks follow the layout all_gather, so any disagreement steps every rank locally."""
        if not self.distributed_ns or not self.batched or self.__dict__.get("momentum_8bit", False):
            return None
        if _compiling():
            return None
        if getattr(self, "_unsloth_state_offloader", None) is not None:
            return None
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return None
        pg = self._ns_process_group()
        if pg is None or dist.get_world_size(pg) < 2:
            return None
        device = _collective_device(pg, params)
        if device is None:
            return None
        # Hooks may exist on some ranks only: mark ineligible in the exchange, don't return early.
        hooked = (
            _vetoing_hooks(self._optimizer_step_pre_hooks)
            or _vetoing_hooks(self._optimizer_step_post_hooks)
            or _global_step_hooks()
        )
        ok = (
            bool(chunks)
            and not hooked
            and _has_fp64(device)
            and all(c[4] == device for c in chunks)
        )
        layout = repr(
            [(c[1], c[2], c[3], str(c[5]), str(c[6])) for c in chunks]
            + [(tuple(p.shape), str(p.dtype)) for p in params]
        )
        # Param ids keep same-layout groups apart; cached verdicts join the exchange so all ranks recheck together.
        key = (zlib.crc32(layout.encode()) if ok else 0, len(chunks), tuple(id(p) for p in params))
        cached = self._ns_replicated.get(key)
        mine = [key[0], key[1], int(ok), 0 if cached is None else 1 + int(cached)]
        every = _all_gather(torch.tensor(mine, dtype = torch.int64, device = device), pg)
        every = every.view(-1, 4).tolist()
        if not ok or any(row[:3] != every[0][:3] for row in every):
            self._ns_replicated.clear()
            return None
        if every[0][3] == 0 or any(row[3] != every[0][3] for row in every):
            # Norms can't prove equal tensors (sign flips, permutations): compare a positional checksum.
            tensors = [t for c in chunks for p, g, buf, *_ in c[0] for t in (p, g, buf)]
            gathered = _all_gather(_content_checksum(tensors), pg).view(dist.get_world_size(pg), -1)
            self._ns_replicated[key] = bool((gathered == gathered[0]).all())
        return pg if self._ns_replicated[key] else None

    def _unsloth_chunk_unsafe(self):
        """Sharded (DTensor) Muon weights exchange rows or run collectives inside the step: every rank must step
        all of them in one call, so optimizer state offload must not step them in per-rank chunks."""
        return any(
            group.get("use_muon", False) and _is_dtensor(p)
            for group in self.param_groups
            for p in group["params"]
        )

    def _ns_process_group(self):
        """An explicit process_group, else the one DDP model's group: WORLD could join independent replica groups."""
        if self.process_group is not None:
            return self.process_group
        if "_ns_ddp_group" not in self.__dict__:
            self._ns_ddp_group = _ddp_group_of(
                [p for group in self.param_groups for p in group["params"]]
            )
        return self._ns_ddp_group

    def _ns_owned(self, chunks, ns, apply, pg):
        import torch.distributed as dist

        world, rank = dist.get_world_size(pg), dist.get_rank(pg)
        costs = [count * m * n * min(m, n) for _, count, m, n, *_ in chunks]
        owned, load = [[] for _ in range(world)], [0] * world
        for i in sorted(range(len(chunks)), key = lambda i: (-costs[i], i)):
            r = min(range(world), key = lambda r: (load[r], r))
            owned[r].append(i)
            load[r] += costs[i]
        device, dtype = chunks[0][4], chunks[0][5]
        pending = None
        for k in range(max(len(o) for o in owned)):
            O = None
            if k < len(owned[rank]):
                with _single_owner_newton_schulz():
                    O = self._ns_chunk(chunks[owned[rank][k]], ns)
            if pending is not None:
                self._ns_receive(pending, chunks, owned, apply)
                pending = None
            sizes = [
                chunks[o[k]][1] * chunks[o[k]][2] * chunks[o[k]][3] if k < len(o) else 0
                for o in owned
            ]
            size = max(sizes)
            send = torch.empty(size, dtype = dtype, device = device)
            if O is not None:
                _owned_view(send[: sizes[rank]], *O.shape).copy_(O)
                O = None
            pending = (_all_gather(send, pg, async_op = True), send, k, size, sizes)
        if pending is not None:
            self._ns_receive(pending, chunks, owned, apply)

    def _ns_receive(self, pending, chunks, owned, apply):
        (work, recv), _, k, size, sizes = pending
        work.wait()
        for r, o in enumerate(owned):
            if k < len(o):
                c = chunks[o[k]]
                O = _owned_view(recv[r * size : r * size + sizes[r]], c[1], c[2], c[3])
                self._ns_apply(c, O, apply)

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
                state["step"] = torch.tensor(0.0, dtype = torch.float32, device = "cpu")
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


_GRAPH_ENV = "UNSLOTH_MUON_CUDA_GRAPH"
_MUON_8BIT_MIN_NUMEL_ENV = "UNSLOTH_MUON_8BIT_MIN_NUMEL"
_MUON_8BIT_MIN_NUMEL = 1 << 20


def _muon_8bit_min_numel():
    raw = os.environ.get(_MUON_8BIT_MIN_NUMEL_ENV, "").strip()
    if not raw:
        return _MUON_8BIT_MIN_NUMEL
    try:
        return max(0, int(raw))
    except ValueError:
        raise ValueError(
            f"Unsloth: {_MUON_8BIT_MIN_NUMEL_ENV}={raw!r} is not an integer element count."
        ) from None


_GRAPH_SEGMENT_BYTES = 32 << 20
_GRAPH_MAX_BYTES = 64 << 20
_GRAPH_MAX_TOTAL_BYTES = 256 << 20
_GRAPH_MAX_RETAINED_BYTES = 128 << 20
_GRAPH_MAX_PLANS = 16
_graph_warned = False
_WORKSPACE_EPOCH = 0


def _retained_bytes(plans):
    return sum(p.bytes for p in plans.values() if p.graph is not None)


def _drop_plan(plans, key):
    global _WORKSPACE_EPOCH
    plan = plans.pop(key, None)
    if plan is not None and plan.graph is not None:
        # Its buffers may still be read by a replay queued on any stream: finish the device's work first.
        torch.cuda.synchronize(plan.buffer.device)
        # torch >= 2.12 frees the capture stream's cuBLAS workspaces with the graph, maybe shared by another plan.
        plan.segments = plan.buffer = None
        _WORKSPACE_EPOCH += 1


def _graph_device(device):
    return device.type == "cuda"


def _capturing_on(device):
    # The query reads the current device's stream: ask the operands' device, not the caller's.
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _cuda_autocast():
    # A replay keeps the precision of its capture: step eagerly while autocast can change the matmuls.
    try:
        return torch.is_autocast_enabled("cuda")
    except TypeError:
        return torch.is_autocast_enabled()


def _workspaces_cleared(*args, **kwargs):
    global _WORKSPACE_EPOCH
    _WORKSPACE_EPOCH += 1


def _watch_cublas_workspaces():
    # Inductor's CUDA graph trees free the cuBLAS workspaces a captured step reads by address: re-capture.
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear is None:
        return
    # One wrapper, a hook per loaded copy of this module (tests load it by path beside the package).
    hooks = getattr(clear, "_unsloth_muon_hooks", None)
    if hooks is None:
        hooks = []

        def cleared(*args, **kwargs):
            for hook in hooks:
                hook()
            return clear(*args, **kwargs)

        cleared._unsloth_muon_hooks = hooks
        try:
            torch._C._cuda_clearCublasWorkspaces = cleared
        except Exception:
            return
    hooks.append(_workspaces_cleared)


_watch_cublas_workspaces()


def _capture_stream(plan, device):
    # Claim through the decode graphs so destroying one of them never frees a live plan's stream workspaces.
    decode = sys.modules.get("unsloth.models._decode_graphs")
    if decode is not None and hasattr(decode, "capture_stream"):
        try:
            plan.claim = decode.StreamClaim()
            return decode.capture_stream(plan.claim, device)
        except Exception:
            pass
    return torch.cuda.Stream(device)


def _graph_enabled():
    return os.environ.get(_GRAPH_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _bump_versions(params):
    # A replayed graph writes the weights without bumping their autograd version counters.
    increment = getattr(torch.autograd.graph, "increment_version", None)
    if increment is None:
        return
    try:
        increment(params)
    except Exception:
        for p in params:
            try:
                increment(p)
            except Exception:
                return


def _graph_sizes(grads, ns_dtype):
    layout = _chunk_layout(grads, ns_dtype, gram = False)
    if len({str(c[6]) for c in layout}) != 1:
        return None
    stack_dtype, device = layout[0][6], layout[0][4]
    itemsize = stack_dtype.itemsize  # no scalar tensor per bucket
    segments, size = [], 0
    for c in layout:
        numel = c[1] * c[2] * c[3]
        if not segments or (size + numel) * itemsize > _GRAPH_SEGMENT_BYTES:
            segments.append([])
            size = 0
        segments[-1].append((c, size))
        size += numel
    biggest = max(sum(c[1] * c[2] * c[3] for c, _ in seg) for seg in segments)
    total = sum(c[1] * c[2] * c[3] for c in layout)
    if biggest * itemsize > _GRAPH_MAX_BYTES or total * itemsize > _GRAPH_MAX_TOTAL_BYTES:
        return None
    return stack_dtype, device, itemsize, segments, biggest


class _GraphPlan:
    def __init__(self, key):
        self.key = key
        self.graph = None
        self.failed = False
        self.static = False
        self.bytes = 0

    def build(
        self,
        params,
        grads,
        bufs,
        ns_dtype,
        retained = 0,
    ):
        sizes = _graph_sizes(grads, ns_dtype)
        if sizes is None:
            self.failed = self.static = True
            return False
        stack_dtype, device, itemsize, segments, biggest = sizes
        if retained + biggest * itemsize > _GRAPH_MAX_RETAINED_BYTES:
            self.failed = True
            return False
        self.buffer = torch.empty(biggest, dtype = stack_dtype, device = device)
        self.bytes = biggest * itemsize
        self.segments, self.chunks = [], []
        for seg in segments:
            views, buf_views, pieces, same_flags, stacks, chunks = [], [], [], [], [], []
            for (members, count, m, n, _, dtype, _), start in seg:
                X = self.buffer[start : start + count * m * n].view(count, m, n)
                same = all(grads[i].dtype == stack_dtype for i, _, _ in members)
                targets, outs, offset = [], [], 0
                for i, e, k in members:
                    g = grads[i]
                    shape = g.shape if e is None else (k,) + tuple(g.shape[1:])
                    views.append(X[offset : offset + k].view(shape))
                    buf_views.append(bufs[i] if e is None else bufs[i][e : e + k])
                    pieces.append((i, e, k))
                    same_flags.append(same)
                    targets.append(params[i] if e is None else params[i][e : e + k])
                    outs.append((offset, k, g.ndim == 2 and e is None))
                    offset += k
                chunk = (targets, outs, m, n, dtype, len(self.chunks))
                self.chunks.append(chunk)
                chunks.append(chunk)
                stacks.append(X)
            self.segments.append(
                {
                    "views": views,
                    "bufs": buf_views,
                    "pieces": pieces,
                    "same": same_flags,
                    "split": any(e is not None for _, e, _ in pieces),
                    "stacks": stacks,
                    "chunks": chunks,
                    "graph": None,
                }
            )
        self.scalars = torch.ones(1 + len(self.chunks), dtype = torch.float32, device = device)
        self.host = [
            torch.ones(1 + len(self.chunks), dtype = torch.float32, device = "cpu").pin_memory()
            for _ in range(2)
        ]
        self.events = [None, None]
        self.flip = 0
        return True

    @staticmethod
    def fill(seg, grads, momentum, nesterov):
        if not nesterov:
            torch._foreach_copy_(seg["views"], seg["bufs"])
            return
        if seg["split"]:
            pieces = [grads[i] if e is None else grads[i][e : e + k] for i, e, k in seg["pieces"]]
        else:
            pieces = [grads[i] for i, _, _ in seg["pieces"]]
        for same in (True, False):
            index = [j for j, s in enumerate(seg["same"]) if s == same]
            if not index:
                continue
            if len(index) == len(pieces):
                views, gs, bs = seg["views"], pieces, seg["bufs"]
            else:
                views = [seg["views"][j] for j in index]
                gs = [pieces[j] for j in index]
                bs = [seg["bufs"][j] for j in index]
            if same:
                torch._foreach_copy_(views, gs)
                torch._foreach_lerp_(views, bs, momentum)
            else:
                torch._foreach_copy_(views, torch._foreach_lerp(gs, bs, momentum))

    def set_scalars(self, values):
        # Pinned double buffer: the copy two steps back has finished before its host side is rewritten.
        j, self.flip = self.flip, self.flip ^ 1
        if self.events[j] is not None:
            self.events[j].synchronize()
        self.host[j].copy_(torch.tensor(values, dtype = torch.float64, device = "cpu"))
        self.scalars.copy_(self.host[j], non_blocking = True)
        if self.events[j] is None:
            self.events[j] = torch.cuda.Event()
        self.events[j].record()

    def _body(self, seg, ns, decay):
        coefficients, ns_steps, eps, fp16_acc = ns
        for X, (targets, outs, m, n, dtype, j) in zip(seg["stacks"], seg["chunks"]):
            O = _orthogonalize_owned([X], coefficients, ns_steps, eps, dtype, fp16_acc)
            updates = [O[o : o + k][0] if whole2d else O[o : o + k] for o, k, whole2d in outs]
            if decay:
                torch._foreach_mul_(targets, self.scalars[0])
            # 0-dim tensor scalars, not Python floats: the learning rate changes between replays.
            torch._foreach_addcmul_(targets, updates, [self.scalars[1 + j]] * len(updates))

    def step(self, grads, momentum, nesterov, ns, decay):
        if self.graph is None:
            return self._capture(grads, momentum, nesterov, ns, decay)
        for seg in self.segments:
            self.fill(seg, grads, momentum, nesterov)
            seg["graph"].replay()

    def _capture(self, grads, momentum, nesterov, ns, decay):
        global _graph_warned
        device = self.buffer.device
        current = torch.cuda.current_stream(device)
        pool = torch.cuda.graph_pool_handle()
        side = _capture_stream(self, device)
        done = 0
        try:
            for seg in self.segments:
                self.fill(seg, grads, momentum, nesterov)
                side.wait_stream(current)
                with torch.cuda.stream(side), _cublas_newton_schulz():
                    # Warm cuBLAS on the capture stream with copies, not the live stacks.
                    for X, chunk in zip(seg["stacks"], seg["chunks"]):
                        _orthogonalize_owned([X.clone()], ns[0], ns[1], ns[2], chunk[4], ns[3])
                current.wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph, pool = pool, stream = side, capture_error_mode = "thread_local"
                ):
                    self._body(seg, ns, decay)
                seg["graph"] = graph
                graph.replay()
                done += 1
        except torch.cuda.OutOfMemoryError:
            torch.cuda.set_stream(current)
            self.failed = True
            self.segments = self.buffer = None
            raise
        except Exception as exc:
            # torch < 2.15 skips restoring the stream when capture_end raises inside torch.cuda.graph.
            torch.cuda.set_stream(current)
            self.failed = True
            if not _graph_warned:
                _graph_warned = True
                print(f"Unsloth: Muon CUDA graph capture failed ({exc}); stepping without it.")
            torch.cuda.synchronize(device)
            # Fill only reads grads and momentum, so refilling the unreplayed segments is safe.
            with _cublas_newton_schulz() if _replica_ranks() else contextlib.nullcontext():
                for seg in self.segments[done:]:
                    self.fill(seg, grads, momentum, nesterov)
                    self._body(seg, ns, decay)
            self.segments = self.buffer = None
            return
        self.graph = True


_Q8_KEYS = ("momentum_q", "momentum_absmax")


def _compiler_disable(fn):
    # torch.compile of the step runs the 8-bit update eagerly (its seed changes every step).
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    return disable(fn) if disable is not None else fn


@_compiler_disable
def _muon_params_eager(optimizer, group, members, eight):
    return optimizer._muon_params(group, members, eight)


class _Q8Momentum(tuple):
    """(codes, absmax, seed, first block) of one weight or a slice of an expert stack."""


def _q8_eligible(p, floor, sr):
    """8-bit momentum for this weight: large enough, and for a DTensor only row shards whose 256-value blocks are
    the whole matrix's blocks (expert stacks, or 2-D rows a multiple of 256 wide), not stochastically rounded."""
    if p.numel() < floor:
        return False
    if not _is_dtensor(p):
        return True
    from .muon_8bit import BLOCK

    if sr is not None and sr.covers(p):
        return False
    if _row_sharded(p, p, p) is None:
        return False
    return p.ndim == 3 or (p.ndim == 2 and p.shape[1] % BLOCK == 0)


def _dtensor_from_local(local, mesh, placements, shape, stride):
    """DTensor.from_local, except a local shard off the mesh's device type (FSDP2 CPUOffloadPolicy keeps weights and
    gradients on the host) stays where it is, as FSDP2's own shards do; from_local would move it to the mesh device."""
    from torch.distributed.tensor import DTensor

    if local.device.type == mesh.device_type:
        return DTensor.from_local(local, mesh, placements, shape = shape, stride = stride)
    from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

    spec = DTensorSpec(
        mesh,
        tuple(placements),
        tensor_meta = TensorMeta(torch.Size(shape), tuple(stride), local.dtype),
    )
    return DTensor(local, spec, requires_grad = False)


def _q8_momentum_sharded(optimizer, state, p):
    """8-bit momentum of a row-sharded DTensor: each rank quantizes its own rows (or experts), in the same 256-value
    blocks as the whole matrix. The codes and absmax are DTensors placed like the weight; absmax is one row per
    matrix (expert stacks) or per weight row (2-D, rows a multiple of 256 wide), so the shards tile it."""
    from .muon_8bit import BLOCK, q8_blocks, q8_pack_momentum_

    mesh, dim = _row_sharded(p, p, p)
    local = _local_of(p.grad)
    nb = q8_blocks(p.shape[-2] * p.shape[-1]) if p.ndim == 3 else p.shape[1] // BLOCK
    codes, absmax = state.get("momentum_q"), state.get("momentum_absmax")
    if not (
        _is_dtensor(codes)
        and codes.shape == p.shape
        and _local_of(codes).shape == local.shape
        and _is_dtensor(absmax)
        and tuple(absmax.shape) == (p.shape[0], nb)
    ):
        lc = torch.zeros(local.shape, dtype = torch.int8, device = local.device)
        la = torch.zeros((local.shape[0], nb), dtype = torch.float32, device = local.device)
        full = state.pop("momentum_buffer", None)
        if _is_dtensor(full) and full.shape == p.shape and local.numel():
            q8_pack_momentum_(lc, la, _local_of(full))
        codes = _dtensor_from_local(lc, mesh, p.placements, p.shape, p.stride())
        absmax = _dtensor_from_local(la, mesh, p.placements, torch.Size((p.shape[0], nb)), (nb, 1))
        state["momentum_q"], state["momentum_absmax"] = codes, absmax
    step = state["momentum_8bit_step"] = int(state.get("momentum_8bit_step", 0)) + 1
    if "momentum_8bit_index" not in state:
        positions = [id(q) for group in optimizer.param_groups for q in group["params"]]
        state["momentum_8bit_index"] = (
            positions.index(id(p)) if id(p) in positions else len(positions)
        )
    index = state["momentum_8bit_index"]
    seed = (0x5EED + step * 2654435761 + index * 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF
    # Rounding keys by global block index, so each shard draws what the whole matrix would (the Triton kernel; the
    # PyTorch fallback draws per call, so its stochastic rounding follows the shard split).
    start = _row_spans(p.shape[0], mesh.size(dim))[mesh.get_local_rank(dim)][0]
    return _Q8Momentum((_local_of(codes), _local_of(absmax), seed, start * nb))


@_compiler_disable
def _q8_momentum(optimizer, state, p):
    from .muon_8bit import q8_pack_momentum_, q8_state

    if _is_dtensor(p):
        return _q8_momentum_sharded(optimizer, state, p)
    grad = p.grad
    codes = state.get("momentum_q")
    if codes is None or codes.shape != grad.shape:
        codes, absmax = q8_state(grad)
        full = state.pop("momentum_buffer", None)
        if torch.is_tensor(full) and full.shape == grad.shape:
            q8_pack_momentum_(codes, absmax, full)
        state["momentum_q"], state["momentum_absmax"] = codes, absmax
    step = state["momentum_8bit_step"] = int(state.get("momentum_8bit_step", 0)) + 1
    if "momentum_8bit_index" not in state:
        positions = [id(q) for group in optimizer.param_groups for q in group["params"]]
        state["momentum_8bit_index"] = (
            positions.index(id(p)) if id(p) in positions else len(positions)
        )
    index = state["momentum_8bit_index"]
    seed = (0x5EED + step * 2654435761 + index * 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF
    return _Q8Momentum((state["momentum_q"], state["momentum_absmax"], seed, 0))


def _full_momentum(state, grad):
    codes, absmax = state.pop("momentum_q", None), state.pop("momentum_absmax", None)
    state.pop("momentum_8bit_step", None)
    state.pop("momentum_8bit_index", None)
    if _is_dtensor(grad):
        if _is_dtensor(codes) and codes.shape == grad.shape and _is_dtensor(absmax):
            from .muon_8bit import q8_dequantize

            lg = _local_of(grad)
            values = (
                q8_dequantize(
                    _local_of(codes).to(lg.device), _local_of(absmax).to(lg.device), lg.dtype
                )
                if lg.numel()
                else torch.zeros_like(lg)
            )
            return _dtensor_from_local(
                values, grad.device_mesh, grad.placements, grad.shape, grad.stride()
            )
        return torch.zeros_like(grad, memory_format = torch.preserve_format)
    if torch.is_tensor(codes) and codes.shape == grad.shape:
        from .muon_8bit import q8_dequantize
        return q8_dequantize(codes.to(grad.device), absmax.to(grad.device), grad.dtype)
    return torch.zeros_like(grad, memory_format = torch.preserve_format)


def _q8_slice(buf, e, k):
    codes, absmax, seed, offset = buf
    return _Q8Momentum((codes[e : e + k], absmax[e : e + k], seed, offset + e * absmax.shape[1]))


@_compiler_disable
def _q8_update(
    grad,
    buf,
    momentum,
    nesterov,
    out = None,
):
    from .muon_8bit import q8_update
    codes, absmax, seed, offset = buf
    return q8_update(grad, codes, absmax, momentum, nesterov, seed, out = out, block_offset = offset)


def _static_shapes_traced():
    config = getattr(getattr(torch, "_dynamo", None), "config", None)
    return bool(getattr(config, "assume_static_by_default", True))


def _oom_parts(
    c,
    started = 0,
    done = False,
    advanced = False,
    retry = False,
):
    """The smaller stacks for a chunk that ran out of memory, or None: it cannot split (the same allocations would
    fail again), or its 8-bit fill stopped partway (some momenta may have advanced). A first failure splits to the
    usual cap; a stack already in a retry halves."""
    chunk, count, m, n, device, dtype, stack_dtype, _ = c
    if started and not done and not advanced:
        return None
    per = count // 2 if retry else _per_stack(device, m, n, dtype, stack_dtype, gram = False)
    if per < 1 or count <= per:
        return None
    return _split_chunk(c, per)


@_compiler_disable
def _q8_read(grad, buf, momentum, nesterov, out):
    """q8_update's output from momentum it already advanced, in bounded passes (no float32 copy of the stack)."""
    from .muon_8bit import q8_read

    codes, absmax, _, _ = buf
    q8_read(grad, codes, absmax, momentum, nesterov, out)


def _host_copies(tensors):
    """Copies to restore on an out of memory retry, kept in host memory since the device is short. A tensor with gaps
    (a slice of a permuted expert stack) is copied one matrix at a time: a device copy goes through a contiguous
    device buffer of the whole tensor otherwise, in both directions."""
    out = []
    for t in tensors:
        t = t.detach()
        if t.ndim > 2 and not _gapless(t):
            out += [(u, u.to("cpu", copy = True)) for u in t.unbind(0)]
        else:
            out.append((t, t.to("cpu", copy = True)))
    return out


def _gapless(t):
    """No gaps: the strides, in decreasing order, tile the storage (a permuted dense tensor copies in one piece)."""
    size = 1
    for stride, dim in sorted((st, d) for st, d in zip(t.stride(), t.shape) if d != 1):
        if stride != size:
            return False
        size *= dim
    return True


def _split_chunk(c, per):
    chunk, count, m, n, device, dtype, stack_dtype, alpha = c
    parts, cur, k_cur = [], [], 0
    for p, g, buf, owner, base in chunk:
        k = g.numel() // (m * n)
        if g.ndim == 2:
            pieces = [(p, g, buf, owner, base, 1)]
        else:
            pieces = []
            for e in range(0, k, per):
                j = min(per, k - e)
                piece = _q8_slice(buf, e, j) if isinstance(buf, _Q8Momentum) else buf[e : e + j]
                pieces.append((p[e : e + j], g[e : e + j], piece, owner, base + e * m * n, j))
        for *entry, j in pieces:
            if cur and k_cur + j > per:
                parts.append((cur, k_cur, m, n, device, dtype, stack_dtype, alpha))
                cur, k_cur = [], 0
            cur.append(tuple(entry))
            k_cur += j
    if cur:
        parts.append((cur, k_cur, m, n, device, dtype, stack_dtype, alpha))
    return parts


def _compiling():
    try:
        return torch.compiler.is_compiling()
    except Exception:
        return False


def _vetoing_hooks(hooks):
    """Any step hook not marked as an observer (it must not touch weights, grads or optimizer state on any rank).
    Unsloth's cache epoch counters are marked, so importing Unsloth no longer turns distributed_ns off."""
    return any(
        getattr(h, "_unsloth_step_observer", False) is not True for h in (hooks or {}).values()
    )


def _global_step_hooks():
    from torch.optim import optimizer as torch_optimizer
    return _vetoing_hooks(
        getattr(torch_optimizer, "_global_optimizer_pre_hooks", None)
    ) or _vetoing_hooks(getattr(torch_optimizer, "_global_optimizer_post_hooks", None))


def _collective_device(pg, params = ()):
    import torch.distributed as dist

    backend = str(dist.get_backend(pg)).lower()
    for name, kind in (("nccl", "cuda"), ("xccl", "xpu")):
        module = getattr(torch, kind, None)
        if name in backend and module is not None and module.is_available():
            # The replica's own GPU: DDP on <kind>:rank without set_device leaves every current device at 0.
            for p in params:
                if p.device.type == kind:
                    return p.device
            return torch.device(kind, module.current_device())
    if "gloo" in backend:
        return torch.device("cpu")
    return None


def _has_fp64(device):
    # _content_checksum runs in float64, which Arc A-series XPUs lack.
    return device.type != "xpu" or getattr(
        torch.xpu.get_device_properties(device), "has_fp64", True
    )


def _ddp_group_of(params):
    import gc

    from torch.nn.parallel import DistributedDataParallel

    ids = {id(p) for p in params}
    # type(), not isinstance(): isinstance reads __class__, which raises on a dead weakref.proxy in the heap.
    found = {
        id(obj): obj for obj in gc.get_objects() if issubclass(type(obj), DistributedDataParallel)
    }
    # gc.freeze() after Trainer's first step hides its DDP wrapper from gc.get_objects; ask the trainer too.
    scope = sys.modules.get("unsloth.models._gc_train_scope")
    for ref in getattr(scope, "_ACTIVE_TRAINERS", ()):
        trainer = ref()
        for obj in (getattr(trainer, "model_wrapped", None), getattr(trainer, "model", None)):
            obj = getattr(obj, "_orig_mod", obj)
            if issubclass(type(obj), DistributedDataParallel):
                found[id(obj)] = obj
    owners = [obj for obj in found.values() if ids <= _ddp_synced_param_ids(obj)]
    return owners[0].process_group if len(owners) == 1 else None


def _ddp_synced_param_ids(ddp):
    """Parameters whose gradients are averaged across the replicas. DDP-ignored weights keep rank-local gradients
    (their contents can diverge after the first replication check passed), except the towers Unsloth averages itself."""
    ignored = set(getattr(ddp, "parameters_to_ignore", None) or ())
    module = ddp.module
    synced = {id(p) for name, p in module.named_parameters() if name not in ignored}
    synced.update(id(p) for p in getattr(module, "_unsloth_ddp_tower_params", None) or ())
    return synced


_CHECKSUM_SLICE = 1 << 22


def _content_checksum(tensors):
    sums = []
    for t in tensors:
        flat = t.detach().reshape(-1)
        total = torch.zeros((), dtype = torch.float64, device = flat.device)
        for start in range(0, flat.numel(), _CHECKSUM_SLICE):
            part = flat[start : start + _CHECKSUM_SLICE].double()
            pattern = torch.arange(
                start + 1, start + 1 + part.numel(), dtype = torch.float64, device = flat.device
            )
            total += (part * torch.frac(pattern * 0.6180339887498949)).sum()
        sums.append(total)
    return torch.stack(sums)


def _all_gather(
    tensor,
    pg,
    async_op = False,
):
    import torch.distributed as dist

    world = dist.get_world_size(pg)
    out = torch.empty(world * tensor.numel(), dtype = tensor.dtype, device = tensor.device)
    if tensor.device.type == "cpu":
        work = dist.all_gather(list(out.chunk(world)), tensor, group = pg, async_op = async_op)
    else:
        work = dist.all_gather_into_tensor(out, tensor, group = pg, async_op = async_op)
    return (work, out) if async_op else out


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


_ROW_SHARD_ENV = "UNSLOTH_MUON_FSDP2_OWNER"
_ROUND_MB_ENV = "UNSLOTH_MUON_FSDP2_ROUND_MB"
_ROUND_BYTES = 256 << 20
_ROUND_GUARD_ENV = "UNSLOTH_MUON_FSDP2_ROUND_GUARD"
_FREE_MB_ENV = "UNSLOTH_MUON_FSDP2_FREE_MB"
_SHARDED_CALLS = {
    "owner_matrices": 0, "local_stacks": 0, "rounds": 0, "collectives": 0, "guards": 0,
    "split_steps": 0, "deferred_replies": 0,
}  # fmt: skip
_ROUND_LADDERS = {}


def _row_sharded(p, grad, buf):
    DTensor = getattr(sys.modules.get("torch.distributed.tensor"), "DTensor", None)
    if DTensor is None or not isinstance(p, DTensor):
        return None
    # UNSLOTH_MUON_FSDP2_OWNER=0 turns off the 2-D owner gather only: expert stacks hold whole matrices per rank,
    # and a DTensor Newton-Schulz cannot unbind them along the sharded dim.
    if p.ndim == 2 and os.environ.get(_ROW_SHARD_ENV, "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    placements = tuple(p.placements)
    for t in (grad, buf):
        if (
            not isinstance(t, DTensor)
            or t.device_mesh != p.device_mesh
            or tuple(t.placements) != placements
            or t.shape != p.shape
        ):
            return None
    sharded = [d for d, placement in enumerate(placements) if not placement.is_replicate()]
    if len(sharded) != 1:
        return None
    placement = placements[sharded[0]]
    # Exactly Shard(0): a strided shard (FSDP2 over tensor parallel) interleaves rows.
    if type(placement).__name__ != "Shard" or placement.dim != 0:
        return None
    return p.device_mesh, sharded[0]


def _expert_slice(p):
    """shard_axes.expert_slice, looked at only for a weight expert parallel tagged."""
    if _compiling() or "_unsloth_ep" not in getattr(p, "__dict__", ()):
        return None  # such a weight is never stepped compiled
    from ..models.shard_axes import expert_slice

    return expert_slice(p)


def _may_miss_grad(p):
    if not _is_dtensor(p):
        return _expert_slice(p) is not None
    return "tp" in (getattr(p.device_mesh, "mesh_dim_names", None) or ())


def _side_sharded(p, grad, buf):
    """(mesh, mesh dim, cut by columns) of a 2-D weight cut otherwise than _row_sharded takes: a DTensor cut by columns
    (tensor parallel), or an expert parallel slice. The rows (columns) of such a cut may be out of order: Newton-Schulz
    of a permuted matrix is the permuted result."""
    if p.ndim != 2:
        return None
    if not _is_dtensor(p):
        cut = _expert_slice(p)
        return None if cut is None else (cut[0], cut[1], cut[2] == 1)
    placements = tuple(p.placements)
    if any(
        not _is_dtensor(t) or t.device_mesh != p.device_mesh or tuple(t.placements) != placements
        for t in (grad, buf)
    ):
        return None
    sharded = [d for d, placement in enumerate(placements) if not placement.is_replicate()]
    if len(sharded) != 1:
        return None
    placement = placements[sharded[0]]
    if type(placement).__name__ != "Shard" or placement.dim != 1:
        return None
    return p.device_mesh, sharded[0], True


def _whole_shapes(p):
    """(shape its parts tile, shape of the weight) of a weight cut over ranks: they differ by expert padding."""
    cut = _expert_slice(p)
    return (tuple(p.shape),) * 2 if cut is None else (cut[4], cut[3])


def _part_of(t):
    return _local_of(t) if _is_dtensor(t) else t


def _is_dtensor(t):
    DTensor = getattr(sys.modules.get("torch.distributed.tensor"), "DTensor", None)
    return DTensor is not None and isinstance(t, DTensor)


def _local_of(t):
    """A DTensor's local tensor itself (to_local() returns a new wrapper on each call; ids must stay stable)."""
    local = getattr(t, "_local_tensor", None)
    return t.to_local() if local is None else local


def _reply_rows(flat, rows, m, n, columns):
    """Reply rows of an m x n weight, column-major for tall weights when columns (the single-process update layout)."""
    return flat.view(n, rows).mT if columns and m > n else flat.view(rows, n)


def _row_spans(rows, world):
    # DTensor Shard(0) splits like torch.chunk: ceil(rows / world) per rank; trailing ranks may get fewer or none.
    size = -(-rows // world)
    return [(min(r * size, rows), min((r + 1) * size, rows)) for r in range(world)]


def _assign_owners(shapes, world):
    costs = [m * n * min(m, n) for m, n in shapes]
    owners, load = [0] * len(shapes), [0] * world
    for i in sorted(range(len(shapes)), key = lambda i: (-costs[i], i)):
        r = min(range(world), key = lambda r: (load[r], r))
        owners[i] = r
        load[r] += costs[i]
    return owners


def _round_bytes():
    raw = os.environ.get(_ROUND_MB_ENV, "").strip()
    try:
        return max(1, int(float(raw) * (1 << 20))) if raw else _ROUND_BYTES
    except ValueError:
        return _ROUND_BYTES


def _owner_rounds(
    shapes,
    owners,
    world,
    dtype,
    budget = None,
):
    """Rounds of [weights per owner], at most budget (_round_bytes()) per owner (min one weight), to bound gathered
    memory."""
    budget = _round_bytes() if budget is None else budget
    itemsize = (
        getattr(dtype, "itemsize", None)
        or torch.empty((), dtype = dtype, device = "cpu").element_size()
    )
    per_rank = [[] for _ in range(world)]
    for r in range(world):
        current, size = [], 0
        for i, owner in enumerate(owners):
            if owner != r:
                continue
            nbytes = shapes[i][0] * shapes[i][1] * itemsize
            if current and size + nbytes > budget:
                per_rank[r].append(current)
                current, size = [], 0
            current.append(i)
            size += nbytes
        if current:
            per_rank[r].append(current)
    count = max(1, max(len(segments) for segments in per_rank))
    return [
        [segments[k] if k < len(segments) else [] for segments in per_rank] for k in range(count)
    ]


_OVERLAP_ENV = "UNSLOTH_MUON_FSDP2_OVERLAP"


def _overlap_local_on():
    return os.environ.get(_OVERLAP_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


class _Deferred(list):
    # Work left for after the local step, and the bytes that local step allocates (its expert stacks).
    local_peak = 0

    def flush(self):
        while self:
            self.pop(0)()


def local_stacks_peak_bytes(counts):
    """Peak Newton-Schulz bytes of the local expert stacks: {((m, n), ns dtype): matrices} -> bytes. One stack at a
    time, at most _MAX_STACK_BYTES of stack dtype: the stack, two iterates and two Gram matrices per matrix, or the
    owner NS estimate when larger (a single fp16 matrix keeps its fp32 input beside the normalized copy)."""
    peak = 0
    for ((m, n), dtype), count in counts.items():
        ns = _itemsize(dtype)
        stack = 4 if dtype == torch.float16 else ns  # fp16 NS keeps an fp32 stack
        k = min(count, max(1, _MAX_STACK_BYTES // max(1, m * n * stack)))
        s = min(m, n)
        own = k * (m * n * stack + 2 * m * n * ns + 2 * s * s * ns)
        peak = max(peak, own, _ns_stack_bytes(k, m, n, stack, ns)[0])
    return peak


def _reply_tail_fits(device, local_peak):
    """Whether the local step fits beside the last owner reply (already allocated): else it is applied first, which
    frees it. Decided per rank: deferring only moves a local wait, never a collective."""
    if not _round_guard_on():
        return True
    headroom = _owner_headroom(device)
    return headroom is None or local_peak <= headroom


def _owner_gather_on():
    return os.environ.get(_ROW_SHARD_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _round_guard_on():
    return os.environ.get(_ROUND_GUARD_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _owner_headroom(device):
    """Local free memory for the owner round buffers: CUDA free + cached-but-unused bytes, minus 10% for
    fragmentation. UNSLOTH_MUON_FSDP2_FREE_MB (set on every rank) overrides it on any device. None: no guard."""
    raw = os.environ.get(_FREE_MB_ENV, "").strip()
    if raw:
        return int(float(raw) * (1 << 20))
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return int(0.9 * (free + max(0, cached)))
    return None


def _owner_layout(mine, shapes, device, batched, ns_dtype, dtype, stack_dtype):
    """(count, m, n) of each Newton-Schulz stack the owner builds for its weights of one round (as _owner_ns_mesh)."""
    if not mine:
        return []
    if not batched:
        return [(1, *shapes[i]) for i in mine]
    placeholders = [_Matrix(shapes[i], device) for i in mine]
    return [(count, m, n) for _, count, m, n, *_ in _chunk_layout(placeholders, ns_dtype)]


def _ns_stack_bytes(
    count,
    m,
    n,
    stack,
    ns,
    gram_rows = None,
):
    """(peak, kept) bytes of one owner Newton-Schulz stack: the stack and the direct-form iteration (Y, Y Y^T,
    the polynomial, the next Y), and the orthogonalized result it keeps. fp16 NS keeps a float32 stack and makes a
    float16 copy; a single matrix also keeps its stack alive until the iteration returns."""
    mn, ss = m * n, min(m, n) ** 2
    # bfloat16 wide stacks may take the Gram-space path (_use_gram_gpu): its float16 copy of the input sits beside
    # R and B, and its block holds Y, R, B, T and Q. stack != ns is float16 NS, which never takes it.
    gram = (
        gram_rows is not None
        and stack == ns == 2
        and gram_rows <= min(m, n)
        and min(m, n) * _GRAM_GPU_MIN_ASPECT <= max(m, n)
    )
    if stack != ns:
        if count == 1:
            return stack * mn + max(
                stack * mn + ns * mn, ns * (2 * mn + 2 * ss), ns * (mn + 3 * ss)
            ), ns * mn
        return count * max((stack + ns) * mn, ns * max(mn + 2 * ss, 2 * mn + ss)), count * ns * mn
    if count == 1:
        return ns * max(3 * mn + 2 * ss, (2 * mn + 4 * ss) if gram else (2 * mn + 3 * ss)), ns * mn
    work = max(mn + 2 * ss, 2 * mn + ss, *((2 * mn + 2 * ss, mn + 4 * ss) if gram else ()))
    return count * ns * work, count * ns * mn


def _owner_round_peak(
    shapes,
    rounds,
    world,
    rank,
    layout,
    stack,
    out,
    gather_temp,
    gram_rows = None,
):
    """Peak bytes the owner rounds hold on one rank, in _owner_ns_mesh's order: the gathered round, the next round's
    send / receive buffers in flight, its Newton-Schulz stacks and kept results, the reply buffers, and the previous
    round's reply until it is applied. stack / out / gather_temp: element sizes (stack dtype, NS output dtype, the
    nesterov temporary or 0)."""
    spans = [_row_spans(m, world) for m, _ in shapes]
    local = [(spans[i][rank][1] - spans[i][rank][0]) * shapes[i][1] for i in range(len(shapes))]
    sends = [sum(local[i] for owned in r for i in owned) for r in rounds]
    recvs = [sum(shapes[i][0] * shapes[i][1] for i in r[rank]) for r in rounds]
    live = peak = 0

    def alloc(nbytes):
        nonlocal live, peak
        live += nbytes
        peak = max(peak, live)

    def gather(k):
        alloc(sends[k] * stack)
        alloc(
            sends[k] * gather_temp
        )  # nesterov lerp temporary, freed once copied into the send buffer
        alloc(-sends[k] * gather_temp)
        alloc(recvs[k] * stack)

    gather(0)
    previous = 0
    for k, owned in enumerate(rounds):
        alloc(-sends[k] * stack)
        if k + 1 < len(rounds):
            gather(k + 1)
        kept = 0
        for count, m, n in layout(owned[rank]):
            transient, result = _ns_stack_bytes(count, m, n, stack, out, gram_rows)
            alloc(transient)
            alloc(result - transient)
            kept += result
        alloc(-recvs[k] * stack)
        alloc(recvs[k] * out)
        alloc(-kept)
        alloc(sends[k] * out)
        alloc(-previous)
        previous = (recvs[k] + sends[k]) * out
    return peak


def _owner_reply_tail(shapes, rounds, world, rank, out):
    """Bytes of the last round's reply buffers (sent and received rows, NS output dtype), alive during the local
    step when it overlaps the reply."""
    if not rounds:
        return 0
    spans = [_row_spans(m, world) for m, _ in shapes]
    last = rounds[-1]
    sends = sum(
        (spans[i][rank][1] - spans[i][rank][0]) * shapes[i][1] for owned in last for i in owned
    )
    recvs = sum(shapes[i][0] * shapes[i][1] for i in last[rank])
    return (sends + recvs) * out


def _itemsize(dtype):
    return (
        getattr(dtype, "itemsize", None)
        or torch.empty((), dtype = dtype, device = "cpu").element_size()
    )


def _round_ladder(
    shapes, owners, world, device, stack_dtype, dtype, gather_temp, batched, ns_dtype, budget
):
    """[(round bytes, peak over ranks, rounds)], halving the round size until each owner sends one weight a round."""
    stack, out = _itemsize(stack_dtype), _itemsize(dtype)
    gram_rows = _gram_gpu_planned_rows(torch.device(device))

    def layout(mine):
        return _owner_layout(mine, shapes, device, batched, ns_dtype, dtype, stack_dtype)

    ladder = []
    while True:
        rounds = _owner_rounds(shapes, owners, world, stack_dtype, budget)
        peak = max(
            _owner_round_peak(shapes, rounds, world, r, layout, stack, out, gather_temp, gram_rows)
            for r in range(world)
        )
        ladder.append((budget, peak, rounds))
        if all(len(owned) <= 1 for r in rounds for owned in r) or budget <= 1:
            return ladder
        budget //= 2


def owner_gather_peak_bytes(
    shapes,
    world,
    device,
    ns_dtype = None,
    grad_dtype = None,
    nesterov = True,
    batched = True,
    reply_tail = False,
):
    """Peak per-rank bytes of the FSDP2 owner-gather rounds for 2-D Muon weights of these (full) shapes at the
    configured round size, the largest over ranks (the memory planners' price of _owner_ns_mesh). reply_tail: the
    bytes of the last round's reply instead, which stay alive while the local expert stacks step (0 when
    UNSLOTH_MUON_FSDP2_OVERLAP=0 or unbatched)."""
    shapes = [tuple(int(d) for d in s) for s in shapes if len(s) == 2]
    if world <= 1 or not shapes:
        return 0
    if not _owner_gather_on():
        return 0
    device = torch.device(device)
    dtype = _ns_dtype(device, ns_dtype)
    stack_dtype = torch.float32 if dtype == torch.float16 else dtype
    gather_temp = 0
    if nesterov and grad_dtype is not None and grad_dtype != stack_dtype:
        gather_temp = _itemsize(grad_dtype)
    owners = _assign_owners(shapes, world)
    ladder = _round_ladder(
        shapes, owners, world, device, stack_dtype, dtype, gather_temp, batched, ns_dtype,
        _round_bytes(),
    )  # fmt: skip
    if reply_tail:
        if not _overlap_local_on() or not batched:
            return 0
        out = _itemsize(dtype)
        return max(_owner_reply_tail(shapes, ladder[0][2], world, r, out) for r in range(world))
    return ladder[0][1]


class _Matrix:
    def __init__(self, shape, device):
        self.shape = torch.Size(shape)
        self.ndim = len(shape)
        self.device = device

    def numel(self):
        return math.prod(self.shape)

    def size(self, dim):
        return self.shape[dim]


def _foreach_ok(tensors):
    # foreach needs plain tensors; DTensor shards (FSDP2) take the per-matrix path.
    return all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in tensors)


MUON_NAME = "muon"
MUON_8BIT_NAME = "muon_8bit"
_MUON_PLACEHOLDER = "adamw_torch"
_MUON_MARKER = "unsloth_muon"
_TRUE_VALUES = ("1", "true", "yes")
_FALSE_VALUES = ("0", "false", "no")
_announced = False
_MUON_8BIT_DEFAULT_ENV = "UNSLOTH_MUON_8BIT_DEFAULT"


def _distributed_world():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
    except Exception:
        pass
    try:
        return int(os.environ.get("WORLD_SIZE", "1") or 1)
    except ValueError:
        return 1


def default_momentum_8bit(args, model):
    """Default-on was measured on Qwen3-0.6B/T4."""
    if os.environ.get(_MUON_8BIT_DEFAULT_ENV, "").strip().lower() in _FALSE_VALUES + ("off",):
        return False
    if model is None or getattr(model, "peft_config", None):
        return False
    if _distributed_world() > 1 or _sharded_launch(args):
        return False
    try:
        trainable = [p for p in model.parameters() if p.requires_grad]
    except Exception:
        return False
    # 8-bit momentum needs whole matrices: DTensor weights stay float32, even on one rank.
    if any(_is_dtensor(p) for p in trainable):
        return False
    if len({p.device for p in trainable}) != 1:
        return False
    floor = _muon_8bit_min_numel()
    adamw_ids = adamw_param_ids_for(model)
    large = [
        p for p in trainable if p.ndim in (2, 3) and p.numel() >= floor and id(p) not in adamw_ids
    ]
    fused = fused_blocks_for(model) if _split_fused_on() else {}
    if any(id(p) in fused for p in large):
        return False
    return any(_on_gpu(p) for p in large)


def _sharded_launch(args):
    if getattr(args, "fsdp", None) or getattr(args, "deepspeed", None):
        return True
    return any(
        os.environ.get(name, "").strip().lower() in _TRUE_VALUES
        for name in ("ACCELERATE_USE_FSDP", "ACCELERATE_USE_DEEPSPEED")
    )


def _on_gpu(p):
    return p.device.type in ("cuda", "xpu")


def resolve_momentum_8bit(
    args,
    model,
    explicit = None,
    sharded = False,
):
    if explicit is not None:
        return bool(explicit)
    if sharded:
        return False
    return default_momentum_8bit(args, model)


def is_muon(optim):
    return str(getattr(optim, "value", optim)).strip().lower() in (MUON_NAME, MUON_8BIT_NAME)


def is_muon_8bit(optim):
    return str(getattr(optim, "value", optim)).strip().lower() == MUON_8BIT_NAME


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


def mark_muon(training_args, eight_bit = False):
    if eight_bit and not any(
        item.partition("=")[0] == "momentum_8bit"
        for item in _items(getattr(training_args, "optim_args", None))
    ):
        optim_args = getattr(training_args, "optim_args", None)
        training_args.optim_args = (
            f"{optim_args},momentum_8bit=true" if optim_args else "momentum_8bit=true"
        )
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
    eight_bit = is_muon_8bit(kwargs.get("optim"))
    return mark_muon(args_cls(**{**kwargs, "optim": _MUON_PLACEHOLDER}), eight_bit = eight_bit)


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
        elif key in (
            "nesterov",
            "batched",
            "ns_fp16_accumulate",
            "distributed_ns",
            "momentum_8bit",
            "split_fused",
        ):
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
                    "original, match_rms_adamw, match_rms_adamw_unit, spectral_unclamped."
                )
            parsed[key] = value
        else:
            raise ValueError(
                f"Unsloth: optim = 'muon' does not understand optim_args key {key!r}. "
                "Supported: momentum, nesterov, ns_steps, adjust_lr_fn, batched, ns_dtype, ns_fp16_accumulate, "
                "distributed_ns, momentum_8bit, split_fused."
            )
    return parsed


def adamw_param_ids_for(model):
    ids = _AdamwIds(_adamw_only_ids(model))
    ids.legacy = (
        frozenset(_adamw_only_ids(model, heads = False)),
        frozenset(_adamw_only_ids(model, legacy = True)),
    )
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
        "fused_blocks": {
            **fused_blocks_for(model),
            **gdn_blocks_for(model),
            **packed_blocks_for(model),
        },
    }
    kwargs.update(_parse_optim_args(getattr(args, "optim_args", None)))
    if "momentum_8bit" not in kwargs and default_momentum_8bit(args, model):
        kwargs["momentum_8bit"] = True
        print(
            "Unsloth: Muon keeps 8-bit momentum for hidden weights of at least "
            f"{_muon_8bit_min_numel()} elements (full finetuning, one process). "
            "Set optim_args = 'momentum_8bit=false' or UNSLOTH_MUON_8BIT_DEFAULT=0 for float32 momentum."
        )
    if not _announced:
        _announced = True
        print(
            "Unsloth: using Muon (optim = 'muon'): Newton-Schulz orthogonalized momentum for 2-D hidden "
            "weights (LoRA A / B included) and 3-D expert stacks (fused q / k / v and gate / up blocks each on "
            "their own), AdamW for embeddings, lm_head, classifier heads, norms "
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
            action.choices = list(action.choices) + [MUON_NAME, MUON_8BIT_NAME]
            convert = action.type
            if callable(convert):
                action.type = lambda value, convert = convert: (
                    str(value).strip().lower() if is_muon(value) else convert(value)
                )
        return result

    _add_dataclass_arguments._unsloth_muon = True
    HfArgumentParser._add_dataclass_arguments = _add_dataclass_arguments


_patch_hf_argument_parser()
