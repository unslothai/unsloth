# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A card whose Triton cannot build its C helper, or Smart App Control blocks Triton: no Triton kernel starts here.

``switch_off`` then makes `import unsloth` take the route it has for a machine without Triton, once, before anything
asks for a kernel. ``install_plain_kernels`` adds PyTorch versions of the kernels that route has none for. Where Triton
works, neither changes anything."""

import atexit
import functools
import importlib.metadata
import inspect
import os
import sys
import sysconfig

import torch

from ._linux_cc import ensure_linux_c_compiler
from ._windows_refused_libraries import _try_again, came_from_refusal, is_refusal
from .torch_native_fallback import _DRIVER, REFUSED_ENV, _driver_ready, logger

IS_OFF = False

# Each already turns a kernel family (or torch.compile, which builds Triton kernels too) off.
_SWITCHES = {
    "TORCHDYNAMO_DISABLE": "1",
    "TORCH_COMPILE_DISABLE": "1",
    "UNSLOTH_COMPILE_DISABLE": "1",
    "UNSLOTH_BNB_TRITON": "0",
    "UNSLOTH_BNB_SHIM_TRITON": "0",
    "UNSLOTH_ADAMW_4BIT_TRITON": "0",
    "UNSLOTH_DECODE_FUSED_ROPE": "0",
    "UNSLOTH_FUSED_ADD_RMSNORM": "0",
    "UNSLOTH_HD512_ATTENTION": "0",
    "UNSLOTH_MULTI_LORA_TRITON": "0",
    "UNSLOTH_DORA_TRITON": "0",
}


def _real_card():
    """Counted by torch itself: a test may replace torch.cuda.is_available on a machine without a card."""
    count = getattr(torch._C, "_cuda_getDeviceCount", None)
    return count is not None and count() > 0


def _libcuda_is_linked_later():
    """As root, `import unsloth` runs ldconfig further down if Triton cannot find libcuda. No compiler is missing then."""
    if torch.version.cuda is None or getattr(os, "geteuid", lambda: 1)() != 0:
        return False
    try:
        from triton.backends.nvidia.driver import libcuda_dirs
    except Exception:
        return False
    try:
        libcuda_dirs()
    except Exception:
        return True
    return False


def _load_ptxas(arch):
    from triton.backends.nvidia import compiler

    ask = compiler.get_ptxas_version
    if inspect.signature(ask).parameters:
        ask = functools.partial(ask, arch)
    try:
        ask()
    except OSError as error:
        if not is_refusal(error):
            raise
        # Named here: Triton's own get_ptxas runs the file, so it would raise the refusal again.
        folder = os.path.join(os.path.dirname(compiler.__file__), "bin")
        exe = sysconfig.get_config_var("EXE") or ""
        file = os.path.join(folder, "ptxas-blackwell" + exe)
        if arch < 100 or not os.path.exists(file):
            file = os.path.join(folder, "ptxas" + exe)
        _try_again(ask, error, "triton", file)


def _load_compiler():
    """What the first kernel needs beside libtriton: a ptxas on NVIDIA, a code generator library on AMD."""
    if torch.version.cuda is not None:
        # Triton has a ptxas of its own for newer cards.
        cards = map(torch.cuda.get_device_capability, range(torch.cuda.device_count()))
        for arch in sorted({major * 10 + minor for major, minor in cards}):
            _load_ptxas(arch)
        return
    from triton.backends.amd import compiler

    # Releases without these two generate the code in libtriton itself.
    path, load = (getattr(compiler, n, None) for n in ("get_amd_codegen_path", "_load_amd_codegen"))
    if path is not None and load is not None:
        load(path())


def _compiler_refused():
    """The error when Smart App Control keeps that file from running, else None."""
    if sys.platform == "win32":
        try:
            _load_compiler()
        except Exception as error:
            if came_from_refusal(error):
                return error
    return None


def _too_old_for_smart_app_control():
    from .import_fixes import _smart_app_control_is_on

    if not _smart_app_control_is_on():
        return None
    try:
        version = importlib.metadata.version("triton-windows")
        if tuple(map(int, version.split(".")[:2])) >= (3, 7):
            return None
    except Exception:
        return None
    return (
        f"Triton {version} compiles a new library for each kernel, and Windows Smart App Control refuses some of "
        "them. PyTorch 2.12 or newer with triton-windows 3.7 or newer works."
    )


def _say_refused(error):
    logger.warning(
        "Unsloth: Triton cannot load, so PyTorch's standard kernels are used instead (same maths, slower, also "
        "for 4-bit): %s",
        error,
    )
    _DRIVER["ready"] = False  # torch 2.13 / 2.14's overrides ask later: said already
    if isinstance(
        error, Exception
    ):  # a too-old Triton is found again by each process, so it is not remembered
        os.environ[REFUSED_ENV] = "1"


def _refused_before():
    if os.environ.get(REFUSED_ENV) != "1":
        return False
    logger.warning(
        "Unsloth: Triton stays off because Windows refused it earlier in this session, so PyTorch's standard kernels "
        "are used (same maths, slower). Windows may allow it later: restart the program to try again."
    )
    _DRIVER["ready"] = False
    return True


def _does_not_work():
    try:
        import triton  # noqa: F401
    except Exception as error:
        if not came_from_refusal(error):
            # Not a refusal: the rest of `import unsloth` reports a broken install.
            return False
        _say_refused(error)
        return True
    # No gcc or clang: Triton builds with ziglang where that is installed (Studio's installer adds it).
    ensure_linux_c_compiler(logger, warn = False)
    if _libcuda_is_linked_later():
        return False
    if _driver_ready():
        error = _compiler_refused()
        if error is None:
            return False
        _say_refused(error)
    return True


def _tell_gptqmodel():
    """gptqmodel imported before unsloth has already noted that Triton works, and would crash at the first forward."""
    for name, module in list(sys.modules.items()):
        if module is not None and name.startswith("gptqmodel."):
            for flag, value in list(vars(module).items()):
                if value is True and flag.lower().endswith(
                    ("triton_available", "triton_dequant_available")
                ):
                    setattr(module, flag, False)


def switch_off():
    """Call before unsloth_zoo is imported. True when Triton is off."""
    global IS_OFF
    if IS_OFF or os.environ.get("TRITON_INTERPRET", "0") == "1" or not _real_card():
        return IS_OFF
    too_old = _too_old_for_smart_app_control()
    if too_old:
        _say_refused(too_old)
    elif not _refused_before() and not _does_not_work():
        return False
    IS_OFF = True
    os.environ.update(_SWITCHES)
    if "torch._dynamo" in sys.modules:
        config = torch._dynamo.config
        config.disable = True
        # torch >= 2.12 scopes it per thread; autograd's threads need the process default.
        entry = getattr(config, "_config", {}).get("disable")
        if hasattr(entry, "default"):
            entry.default = True
    saved = {n: m for n, m in sys.modules.items() if n == "triton" or n.startswith("triton.")}
    # Makes `import triton` raise ModuleNotFoundError; a refused Triton left only submodules behind.
    sys.modules.update(dict.fromkeys(saved), triton = None)
    _tell_gptqmodel()
    if "torch.utils._triton" in sys.modules:  # its answers from before are cached
        for asked in vars(torch.utils._triton).values():
            getattr(asked, "cache_clear", int)()
    # Back at exit: Triton's library prints leak notices when Python cannot tear its modules down.
    atexit.register(sys.modules.update, saved)
    return True


def rms_layernorm(
    layernorm,
    X,
    gemma = False,
    save_output = False,
    reuse_grad = False,
):
    # The kernels' roundings: normalised in fp32, rounded to W's dtype, then scaled (Gemma: all in fp32).
    W = layernorm.weight
    eps = getattr(layernorm, "variance_epsilon", None)
    x = X.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim = True) + (layernorm.eps if eps is None else eps))
    if gemma:
        return (x * (W.float() + 1.0)).to(X.dtype)
    return (x.to(W.dtype) * W).to(X.dtype)


def layernorm(module, X):
    eps = getattr(module, "variance_epsilon", None)
    bias = None if module.bias is None else module.bias.float()
    return torch.nn.functional.layer_norm(
        X.float(), (X.shape[-1],), module.weight.float(), bias, module.eps if eps is None else eps
    ).to(X.dtype)


def _rotate(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim = -1) * sin


def rope_embedding(
    Q,
    K,
    cos,
    sin,
    rope_embedding_indices = None,
):
    """Q, K: [batch, heads, seq, head_dim]; cos, sin: a [positions, head_dim] table, leading 1s allowed."""
    cos, sin = (t.reshape(-1, t.shape[-1]).to(Q.device) for t in (cos, sin))
    seq_len, q, k = Q.shape[2], Q, K
    if rope_embedding_indices is None:
        cos, sin = cos[:seq_len], sin[:seq_len]
        q, k = (
            Q.to(sin.dtype),
            K.to(sin.dtype),
        )  # like the kernel, which promotes instead with position ids
    else:
        index = rope_embedding_indices.reshape(-1, seq_len).to(cos.device, torch.long)
        cos, sin = cos[index].unsqueeze(1), sin[index].unsqueeze(1)
    return _rotate(q, cos, sin).to(Q.dtype), _rotate(k, cos, sin).to(K.dtype)


def qk_norm_rope(
    q_norm,
    k_norm,
    Q,
    K,
    cos,
    sin,
    position_ids = None,
):
    Q, K = (rms_layernorm(n, x).transpose(1, 2) for n, x in ((q_norm, Q), (k_norm, K)))
    return rope_embedding(Q, K, cos, sin, position_ids)


# Float32 values per chunked-loss step: 256 MiB, or 256 rows of Gemma's 262144 logits.
_LOSS_STEP = 1 << 26


def _row_losses(logits, labels, logit_softcapping, logit_scaling):
    x = logits.float()
    if logit_scaling:
        x = logit_scaling * x
    if logit_softcapping:
        x = logit_softcapping * torch.tanh(x / logit_softcapping)
    return torch.nn.functional.cross_entropy(x, labels, ignore_index = -100, reduction = "none")


class _ChunkedRowLosses(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, rows, *settings):
        ctx.save_for_backward(logits, labels)
        ctx.rows, ctx.settings = rows, settings
        return torch.cat(
            [_row_losses(x, y, *settings) for x, y in zip(logits.split(rows), labels.split(rows))]
        )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dlosses):
        logits, labels = ctx.saved_tensors
        dlogits = torch.empty_like(logits)
        steps = (t.split(ctx.rows) for t in (logits, labels, dlosses, dlogits))
        for x, y, dloss, out in zip(*steps):
            with torch.enable_grad():
                x = x.detach().requires_grad_(True)
                loss = _row_losses(x, y, *ctx.settings)
            out.copy_(torch.autograd.grad(loss, x, dloss)[0])
        return (dlogits, None, None, *(None for _ in ctx.settings))


def _whole_loss_fits(logits):
    """Whole-batch loss needs about 16 bytes per logit: four float32 copies for loss and gradient."""
    if logits.device.type != "cuda" or logits.numel() <= _LOSS_STEP:
        return True
    device = logits.device
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return torch.cuda.mem_get_info(device)[0] + cached >= 16 * logits.numel()


class CrossEntropyLoss:
    @staticmethod
    def apply(
        logits,
        labels,
        logit_softcapping = 0,
        logit_scaling = 0,
    ):
        labels = labels.to(logits.device, torch.long)
        if _whole_loss_fits(logits):
            return _row_losses(logits, labels, logit_softcapping, logit_scaling)
        rows = max(_LOSS_STEP // logits.shape[-1], 1)
        return _ChunkedRowLosses.apply(logits, labels, rows, logit_softcapping, logit_scaling)


def _glu(activation):
    def forward(e, g):
        return (activation(e.float()).to(g.dtype) * g).to(e.dtype)

    def backward(DW, e, g):
        # In place, like the kernels: DW becomes h = f(e) * g, e becomes DW * f(e), g becomes DW * g * f'(e).
        with torch.enable_grad():
            x = e.detach().float().requires_grad_(True)
            f = activation(x)
            slope = torch.autograd.grad(f.sum(), x)[0]
        f = f.detach().to(DW.dtype)
        h, df, de = f * g, DW * f, (DW.float() * g.float() * slope).to(DW.dtype)
        return DW.copy_(h), e.copy_(df), g.copy_(de)

    return forward, backward


def _plain_kernels():
    from .kernels import cross_entropy_loss as ce
    from .kernels import geglu, swiglu
    from .kernels import layernorm as ln
    from .kernels import qk_norm_rope as qk
    from .kernels import rms_layernorm as rms
    from .kernels import rope_embedding as rope

    gelu = torch.nn.functional.gelu
    silu, exact = _glu(torch.nn.functional.silu), _glu(gelu)
    approx = _glu(lambda x: gelu(x, approximate = "tanh"))
    return {
        rms.fast_rms_layernorm: rms_layernorm,
        ln.fast_layernorm: layernorm,
        rope.fast_rope_embedding: rope_embedding,
        qk.fast_qk_norm_rope: qk_norm_rope,
        ce.Fast_CrossEntropyLoss: CrossEntropyLoss,
        swiglu.swiglu_fg_kernel: silu[0],
        swiglu.swiglu_DWf_DW_dfg_kernel: silu[1],
        geglu.geglu_exact_forward_kernel: exact[0],
        geglu.geglu_exact_backward_kernel: exact[1],
        geglu.geglu_approx_forward_kernel: approx[0],
        geglu.geglu_approx_backward_kernel: approx[1],
    }


def install_plain_kernels():
    """Call at the end of kernels/__init__.py: the models take the kernels by name from there."""
    plain = {id(kernel): replacement for kernel, replacement in _plain_kernels().items()}
    # A kernel module that imported another one's kernel by name holds it too.
    for name, module in list(sys.modules.items()):
        if module is not None and (name + ".").startswith("unsloth.kernels."):
            for key, value in list(vars(module).items()):
                if id(value) in plain:
                    setattr(module, key, plain[id(value)])
