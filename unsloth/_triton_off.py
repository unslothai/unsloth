# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A card whose Triton cannot build its C helper (no C compiler, no Python.h), or a Windows PC that refuses one of
Triton's files (Smart App Control): no Triton kernel starts in this process.

``switch_off`` then makes `import unsloth` take the route it has for a machine without Triton, once, before anything
asks for a kernel. ``install_plain_kernels`` adds PyTorch versions of the kernels that route has none for. Where Triton
works, neither changes anything."""

import atexit
import os
import sys
import time

import torch

from .torch_native_fallback import _driver_ready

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


def _load_triton():
    import triton  # noqa: F401


def _load_compiler():
    """What a kernel's first build loads beside libtriton: ptxas.exe on NVIDIA, a code generator library on AMD."""
    if torch.version.cuda is not None:
        from triton.backends.nvidia.compiler import get_ptxas_version
        get_ptxas_version()
    else:
        from triton.backends.amd import compiler

        path = getattr(compiler, "get_amd_codegen_path", None)
        load = getattr(compiler, "_load_amd_codegen", None)
        if path is not None and load is not None:
            load(path())


def _error_on_windows(load, waits = (0.5, 1.5)):
    """None when it loads, else the error. Smart App Control often allows a file it has just refused, so try again."""
    from .bnb_shim import _no_loader_box

    for wait in (*waits, None):
        try:
            with _no_loader_box():
                load()
            return None
        except ModuleNotFoundError as error:
            return error  # not installed, or a release without that file: waiting cannot help
        except Exception as error:
            last = error
        if wait is not None:
            time.sleep(wait)
    return last


def _refused_on_windows():
    """The error when Windows lets Triton be installed but not run, else None."""
    error = _error_on_windows(_load_triton)
    if isinstance(error, ModuleNotFoundError):
        return None  # not installed: handled, and said, by the rest of `import unsloth`
    if error is None and _real_card():
        error = _error_on_windows(_load_compiler)
        if isinstance(error, (ModuleNotFoundError, AttributeError)):
            return None
    return error


def switch_off():
    """Call before unsloth_zoo is imported. True when Triton is off."""
    global IS_OFF
    if IS_OFF or os.environ.get("TRITON_INTERPRET", "0") == "1":
        return IS_OFF
    if sys.platform == "win32":
        error = _refused_on_windows()
        if error is not None:
            print(
                "Unsloth: Windows did not let Triton load, so 4-bit, 8-bit and 16-bit models run on plain PyTorch: "
                f"the same results, slower ({type(error).__name__}: {str(error)[:200]})."
            )
            return _hide_triton()
    if not _real_card():
        return False
    try:
        import triton  # noqa: F401
    except Exception:
        return False  # not installed or broken: handled, and said, by the rest of `import unsloth`
    if _libcuda_is_linked_later() or _driver_ready():
        return False
    return _hide_triton()


def _hide_triton():
    global IS_OFF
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
    sys.modules.update(
        dict.fromkeys(saved)
    )  # `import triton` raises ModuleNotFoundError from here on
    sys.modules["triton"] = None  # a refused import leaves only its submodules behind
    if "torch.utils._triton" in sys.modules:  # its answers from before are cached
        for asked in vars(torch.utils._triton).values():
            getattr(asked, "cache_clear", int)()
    # Back at exit: Triton's library prints leak notices when Python cannot tear its modules down.
    if "triton" in saved:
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


class CrossEntropyLoss:
    @staticmethod
    def apply(
        logits,
        labels,
        logit_softcapping = 0,
        logit_scaling = 0,
    ):
        x = logits.float()
        if logit_scaling:
            x = logit_scaling * x
        if logit_softcapping:
            x = logit_softcapping * torch.tanh(x / logit_softcapping)
        labels = labels.to(x.device, torch.long)
        return torch.nn.functional.cross_entropy(x, labels, ignore_index = -100, reduction = "none")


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
