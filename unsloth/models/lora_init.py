# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import copy
import functools
import inspect
import json
import os
import threading
import torch

__all__ = [
    "randomized_svd",
    "mica_basis",
    "fast_lora_init",
]

_FLOATS = (torch.float32, torch.float16, torch.bfloat16)


@contextlib.contextmanager
def _tf32(enabled):
    # On torch >= 2.9, reading allow_tf32 raises once fp32_precision was set, so prefer the new API.
    flags = torch.backends.cuda.matmul
    if hasattr(flags, "fp32_precision"):
        name, value = "fp32_precision", "tf32" if enabled else "ieee"
    else:
        name, value = "allow_tf32", enabled
    old = getattr(flags, name)
    setattr(flags, name, value)
    try:
        yield
    finally:
        setattr(flags, name, old)


_EPS32 = torch.finfo(torch.float32).eps / 2  # unit roundoff u


def _orthonormalize_(Y, shift, failures, householder):
    """In-place shifted CholeskyQR (Fukaya et al. 2020) with Rump-Ogita's shift; breakdowns go to `failures`."""
    if householder:
        Y.copy_(torch.linalg.qr(Y).Q)
        return
    m, n = Y.shape
    tiny = torch.finfo(torch.float32).tiny
    # max-abs first: vector_norm squares entries and overflows fp32 above ~1e19.
    Y.div_(Y.abs().amax(0).clamp_min_(tiny))
    Y.div_(torch.linalg.vector_norm(Y, dim = 0).clamp_min_(tiny))
    with _tf32(False):
        G = Y.mT @ Y
    if shift:
        G.diagonal().add_((2.2 * (n + 1) * n + 11.0 * (m**0.5 * n + n * (n + 1))) * _EPS32)
    R, info = torch.linalg.cholesky_ex(G, upper = True)
    failures.append(info)
    torch.linalg.solve_triangular(R, Y, upper = True, left = False, out = Y)


@functools.lru_cache(maxsize = 8)
def _sketch(N, q):
    # Seeded CPU draw: a reload re-runs this init and must rebuild the same residual on any device.
    return torch.randn(N, q, dtype = torch.float32, generator = torch.Generator().manual_seed(3407))


@torch.no_grad()
def randomized_svd(
    W,
    rank,
    n_oversamples = None,
    n_iter = 6,
    final_passes = 1,
    generator = None,
    _safe = False,
):
    """Truncated W ~= U diag(S) Vh by randomized subspace iteration (Halko et al. 2011, Alg. 4.4 + 5.1)."""
    m, n = W.shape
    A = W if m >= n else W.mT
    A = A.float()
    scale = None
    if _safe:
        # rocSOLVER's geqrf / gesvd square entries unscaled and overflow above ~1e19.
        scale = A.abs().amax().clamp_min_(torch.finfo(torch.float32).tiny)
        A = A / scale
    M, N = A.shape
    rank = min(rank, N)
    q = min(rank + (max(rank, 10) if n_oversamples is None else n_oversamples), N)
    if generator is None:
        Z = _sketch(N, q).to(A.device, A.dtype, copy = True)
    else:
        Z = torch.randn(N, q, device = A.device, dtype = A.dtype, generator = generator)
    failures = []
    # Below q = 32 one Householder QR is faster than CholeskyQR.
    householder = _safe or q < 32

    def _power(k):
        # Orthonormalize both half steps: skipping one squares cond(Y), past fp32.
        for _ in range(k):
            _orthonormalize_(Y, True, failures, householder)
            torch.matmul(A.mT, Y, out = Z)
            _orthonormalize_(Z, True, failures, householder)
            torch.matmul(A, Z, out = Y)

    with _tf32(A.is_cuda and n_iter > 1):
        Y = torch.matmul(A, Z)
        _power(n_iter - 1)
    # Last iteration in fp32 removes the TF32 error when sigma_1 / sigma_rank is large.
    _power(min(n_iter, 1))
    _orthonormalize_(Y, True, failures, householder)
    if not householder:
        for _ in range(final_passes):
            _orthonormalize_(Y, False, failures, householder)
    with _tf32(False):
        torch.matmul(A.mT, Y, out = Z)  # Z = (Q^T A)^T, N x q
    # eigh of [[0, R2], [R2^T, 0]] has eigenvalues +-sigma; the safe rerun uses LAPACK for degenerate R2.
    Q2, R2 = torch.linalg.qr(Z)
    try:
        if q < 128 or _safe:
            Ur, S, Vrh = torch.linalg.svd(R2.cpu() if _safe else R2)
            Ur, S, Vr = (x.to(R2.device) for x in (Ur[:, :rank], S[:rank], Vrh[:rank].mT))
        else:
            J = R2.new_zeros(2 * q, 2 * q)
            J[:q, q:] = R2
            J[q:, :q] = R2.mT
            L, X = torch.linalg.eigh(J)
            X = X[:, -rank:].flip(1)
            S = L[-rank:].flip(0).clamp_min_(0)
            tiny = torch.finfo(torch.float32).tiny
            Ur = X[:q].div_(torch.linalg.vector_norm(X[:q], dim = 0).clamp_min_(tiny))
            Vr = X[q:].div_(torch.linalg.vector_norm(X[q:], dim = 0).clamp_min_(tiny))
    except torch.linalg.LinAlgError:
        if _safe:
            raise
        return randomized_svd(W, rank, n_oversamples, n_iter, final_passes, generator, _safe = True)
    # A^T ~= Z Y^T = Q2 Ur S Vr^T Y^T, so A ~= (Y Vr) S (Q2 Ur)^T.
    V = Q2 @ Ur
    U = Y @ Vr
    if scale is not None:
        S = S * scale
    # cuSOLVER's Householder QR cannot fail on finite input, so skip the host sync there.
    if not _safe and (not householder or A.device.type != "cuda" or torch.version.hip is not None):
        bad = torch.stack(failures).ne(0).any() if failures else S.new_zeros((), dtype = torch.bool)
        bad = bad | ~torch.isfinite(S).all() | ~torch.isfinite(U).all() | ~torch.isfinite(V).all()
        if bad.item():
            del A, Y, Z, U, V
            return randomized_svd(
                W, rank, n_oversamples, n_iter, final_passes, generator, _safe = True
            )
    if m < n:
        return V, S, U.mT
    return U, S, V.mT


def _fast_fp64(device):
    if device.type == "cpu":
        return True
    if device.type != "cuda":
        return False
    if getattr(torch.version, "hip", None):
        return "gfx9" in getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    # Compute capabilities with full-rate fp64: P100, V100, A100, H100, B200.
    return torch.cuda.get_device_capability(device) in ((6, 0), (7, 0), (8, 0), (9, 0), (10, 0))


@torch.no_grad()
def mica_basis(W, r):
    """U[:, -r:] of W's reduced SVD via fp64 eigh of the smaller Gram matrix; lobpcg does not converge here."""
    out_features, in_features = W.shape
    A = W.to(torch.float64)
    wide = out_features <= in_features
    L, V = torch.linalg.eigh(A @ A.T if wide else A.T @ A)
    # L ascends: L[0] is the smallest divisor below.
    if L[0] <= 1e-12 * L[-1]:
        U = torch.linalg.svd(A, full_matrices = False)[0]
        return U[:, -r:].float().contiguous()
    V = V[:, :r].flip(1)
    if wide:
        return V.float().contiguous()
    U = A @ V
    U /= L[:r].flip(0).sqrt()
    return U.float().contiguous()


def _routed(base):
    # These bases need the saved original wrapper, which densifies them or refuses the init.
    return (
        type(base).__name__ == "_UnslothNVFP4Linear"
        or getattr(base, "_unsloth_compressed_tensors_fp8", False)
        or getattr(base, "_unsloth_gguf_packed_linear", False)
    )


def _pp_placeholder(weight):
    # Zero-stride stand-in for a weight that another pipeline rank reads.
    return bool(getattr(weight, "_unsloth_pp_placeholder", False))


def _check_float_weight(weight, init):
    # FSDP-QLoRA packs Params4bit into a float quant_storage: its dtype alone looks dense.
    if type(weight).__name__ in ("Params4bit", "Int8Params") or hasattr(weight, "quant_state"):
        raise TypeError(
            f"Unsloth: `init_lora_weights = {init!r}` re-runs on the base weights when an adapter is created "
            "or loaded, and they are quantized here. Load the model with `load_in_4bit = False` and "
            "`load_in_8bit = False`."
        )


def _pissa_init(self, adapter_name, init_lora_weights):
    from peft.tuners.lora.layer import transpose

    if _OWNER.get("thread") != threading.get_ident():
        return _ORIGINAL_ANY["pissa_init"](self, adapter_name, init_lora_weights)
    if _routed(self.get_base_layer()):
        return _ORIGINAL["pissa_init"](self, adapter_name, init_lora_weights)
    weight = self.get_base_layer().weight
    _check_float_weight(weight, init_lora_weights)
    dtype = weight.dtype
    r = self.r[adapter_name]
    if dtype not in _FLOATS or r > min(weight.shape) or weight.device.type == "meta":
        return _ORIGINAL["pissa_init"](self, adapter_name, init_lora_weights)
    if init_lora_weights == "pissa":
        n_iter, n_oversamples = 6, None
    else:
        parts = init_lora_weights.split("_niter_")
        if len(parts) != 2:
            return _ORIGINAL["pissa_init"](self, adapter_name, init_lora_weights)
        # Matches PEFT's svd_lowrank(q = r, niter = N).
        n_iter, n_oversamples = int(parts[-1]), 0
    if _pp_placeholder(weight):
        # Another pipeline stage owns this layer and inits it from the real weight.
        return
    if not torch.isfinite(weight).all():
        return _ORIGINAL["pissa_init"](self, adapter_name, init_lora_weights)
    _STATE["pissa"] = True
    self._unsloth_fast_pissa = getattr(self, "_unsloth_fast_pissa", set()) | {adapter_name}
    W = transpose(weight.to(torch.float32), self.fan_in_fan_out)
    U, S, Vh = randomized_svd(W, r, n_oversamples = n_oversamples, n_iter = n_iter)
    scaling = self.scaling[adapter_name]
    S.div_(scaling).sqrt_()
    lora_A = Vh.mul_(S.unsqueeze(1)).contiguous()
    lora_B = U.mul_(S).contiguous()
    self.lora_A[adapter_name].weight.data = lora_A
    self.lora_B[adapter_name].weight.data = lora_B
    W = W if W.data_ptr() != weight.data_ptr() else W.clone()
    W.addmm_(lora_B, lora_A, alpha = -scaling)
    self.get_base_layer().weight.data = transpose(W.to(dtype), self.fan_in_fan_out)


def _mica_init(self, adapter_name):
    from peft.tuners.lora.layer import transpose

    if _OWNER.get("thread") != threading.get_ident():
        return _ORIGINAL_ANY["mica_init"](self, adapter_name)
    if _routed(self.get_base_layer()):
        return _ORIGINAL["mica_init"](self, adapter_name)
    weight = self.get_base_layer().weight
    _check_float_weight(weight, "mica")
    if _pp_placeholder(weight):
        return  # another pipeline stage owns this layer
    r = self.r[adapter_name]
    if (
        self.lora_B[adapter_name].weight.device.type == "meta"
        or weight.dtype not in _FLOATS
        or r > min(weight.shape)
        or not _fast_fp64(weight.device)
    ):
        return _ORIGINAL["mica_init"](self, adapter_name)
    dtype = weight.dtype
    W = transpose(weight, self.fan_in_fan_out)
    self.lora_B[adapter_name].weight.data = mica_basis(W, r).to(dtype)
    self.lora_A[adapter_name].weight.data = torch.zeros(
        r, W.shape[1], device = weight.device, dtype = dtype
    )


_ORIGINAL = {}
# PEFT's own methods, kept past the swap: another thread calling PEFT directly must not get ours.
_ORIGINAL_ANY = {}
_OWNER = {}
_STATE = {"pissa": False}
# The swap is process-wide, so a second thread must not build layers mid-restore.
_LOCK = threading.RLock()
SIDECAR = "unsloth_lora_init.json"


def _rewrites_base(init):
    # LoRA inits that write the base weight, matched as PEFT's LoraLayer.update_layer does.
    if not isinstance(init, str):
        return False
    return (
        init.startswith(("pissa", "corda", "astra"))
        or init.lower() == "olora"
        or init in ("loftq", "lora_ga")
    )


def _below_float32(model, adapter_name):
    from peft.tuners.tuners_utils import BaseTunerLayer
    for module in model.modules():
        if not isinstance(module, BaseTunerLayer):
            continue
        for name in module.adapter_layer_names:
            layer = getattr(module, name, None)
            if not isinstance(layer, torch.nn.Module) or adapter_name not in layer:
                continue
            item = layer[adapter_name]
            params = item.parameters() if isinstance(item, torch.nn.Module) else (item,)
            if any(p.is_floating_point() and p.element_size() < 4 for p in params):
                return True
    return False


def _is_copied_peft_config(peft_config, existing):
    """The same config, or TRL 1.21's copy.copy of it with only init_lora_weights reset to True."""
    if peft_config is existing:
        return True
    if type(peft_config) is not type(existing):
        return False
    new, old = vars(peft_config), vars(existing)
    # Compare by identity: a user's own config can share target_modules or rank_pattern, but not every field.
    return (
        new.get("init_lora_weights") is True
        and new.keys() == old.keys()
        and all(new[name] is old[name] for name in new if name != "init_lora_weights")
    )


def guard_copied_adapter_init():
    """Init a copied config without rewriting the base; a copied "ref" replaces the last copy (PEFT refuses duplicates)."""
    try:
        from peft import PeftModel
    except ImportError:
        return
    original = PeftModel.add_adapter
    if getattr(original, "_unsloth_copied_init", False):
        return

    casts = "autocast_adapter_dtype" in inspect.signature(original).parameters

    @functools.wraps(original)
    def add_adapter(self, adapter_name, peft_config, *args, **kwargs):
        configs = getattr(self, "peft_config", None) or {}
        copied = any(_is_copied_peft_config(peft_config, existing) for existing in configs.values())
        if copied and _rewrites_base(getattr(peft_config, "init_lora_weights", None)):
            peft_config = copy.copy(peft_config)
            peft_config.init_lora_weights = True
        # Only a "ref" that was itself such a copy: one the user added has its own config and stays.
        is_reference = copied and adapter_name == "ref"
        if is_reference and "ref" in configs and getattr(self, "_unsloth_copied_ref", False):
            self.delete_adapter("ref")
        # PEFT below 0.19 casts only the first adapter; one kept below float32 keeps the next ones there.
        cast = not casts and hasattr(self.base_model, "_cast_adapter_dtype")
        if cast:
            cast = getattr(self, "_unsloth_load_autocast", None)
            if cast is None:
                first = next(iter(getattr(self, "peft_config", None) or ()), None)
                cast = first is None or not _below_float32(self, first)
        result = original(self, adapter_name, peft_config, *args, **kwargs)
        if cast:
            self.base_model._cast_adapter_dtype(adapter_name)
        if adapter_name == "ref":
            self._unsloth_copied_ref = is_reference
            self._unsloth_trainer_ref = False
        return result

    load = PeftModel.load_adapter
    load_signature = inspect.signature(load)

    @functools.wraps(load)
    def load_adapter(self, model_id, adapter_name, *args, **kwargs):
        if casts:
            result = load(self, model_id, adapter_name, *args, **kwargs)
        else:
            # PEFT below 0.19 does not pass this setting on to add_adapter.
            bound = load_signature.bind(self, model_id, adapter_name, *args, **kwargs)
            self._unsloth_load_autocast = bound.arguments.get("autocast_adapter_dtype", True)
            try:
                result = load(self, model_id, adapter_name, *args, **kwargs)
            finally:
                del self._unsloth_load_autocast
        if adapter_name == "ref":
            self._unsloth_trainer_ref = False
        return result

    add_adapter._unsloth_copied_init = True
    PeftModel.add_adapter, PeftModel.load_adapter = add_adapter, load_adapter


@contextlib.contextmanager
def fast_lora_init(force = False):
    """Yields a dict whose "pissa" is True once a layer took the fast path; `force` overrides the env opt-out."""
    global _STATE
    guard_copied_adapter_init()
    with _LOCK:
        if _ORIGINAL:
            yield _STATE
            return
        if not force and os.environ.get("UNSLOTH_FAST_LORA_INIT", "1") == "0":
            yield {"pissa": False}
            return
        from peft.tuners.lora.layer import LoraLayer

        swapped = []
        for name, fn in (("pissa_init", _pissa_init), ("mica_init", _mica_init)):
            original = LoraLayer.__dict__.get(name)
            if original is None:
                continue
            _ORIGINAL[name] = _ORIGINAL_ANY[name] = original
            setattr(LoraLayer, name, fn)
            swapped.append((name, original))
        # A fresh dict per swap: callers read it after the lock is released.
        _STATE = {"pissa": False}
        _OWNER["thread"] = threading.get_ident()
        try:
            yield _STATE
        finally:
            _OWNER.clear()
            for name, original in swapped:
                setattr(LoraLayer, name, original)
            _ORIGINAL.clear()


def fast_pissa_adapters(model):
    names = set()
    for module in model.modules():
        names.update(getattr(module, "_unsloth_fast_pissa", ()))
    return names


def write_fast_pissa_markers(save_directory, names):
    for name in names:
        folder = save_directory if name == "default" else os.path.join(save_directory, name)
        weights = _adapter_weights(folder)
        if weights is not None:
            # A later ordinary save into this folder leaves the marker but no digest match.
            with open(os.path.join(folder, SIDECAR), "w", encoding = "utf-8") as f:
                json.dump({"pissa": "unsloth_randomized_svd", "sha256": _sha256(weights)}, f)


def record_fast_pissa(model):
    """PEFT re-runs PiSSA on load; marked saves let Unsloth loaders use the same algorithm."""
    original = model.save_pretrained
    if getattr(original, "_unsloth_fast_pissa", False):
        return

    @functools.wraps(original)
    def save_pretrained(save_directory, *args, **kwargs):
        out = original(save_directory, *args, **kwargs)
        if kwargs.get("is_main_process", True):
            write_fast_pissa_markers(save_directory, fast_pissa_adapters(model))
        return out

    save_pretrained._unsloth_fast_pissa = True
    model.save_pretrained = save_pretrained


_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def _adapter_weights(folder):
    for name in _WEIGHT_FILES:
        if os.path.isfile(os.path.join(folder, name)):
            return os.path.join(folder, name)
    return None


def _sha256(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _marker_matches(sidecar, weights):
    with open(sidecar, encoding = "utf-8") as f:
        expected = json.load(f).get("sha256")
    return weights is not None and expected == _sha256(weights)


def adapter_used_fast_pissa(path, **hub_kwargs):
    if os.path.isdir(path):
        sidecar = os.path.join(path, SIDECAR)
        return os.path.isfile(sidecar) and _marker_matches(sidecar, _adapter_weights(path))
    from huggingface_hub import constants, hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, HFValidationError, LocalEntryNotFoundError
    from unsloth._gguf_load import _gpu_loader_utils

    hub_kwargs = {k: v for k, v in hub_kwargs.items() if v is not None}
    utils = _gpu_loader_utils()
    where = hub_kwargs.get("revision"), hub_kwargs.get("cache_dir")
    if utils is not None and utils._cached_as_missing(path, SIDECAR, *where):
        return False
    try:
        sidecar = hf_hub_download(path, SIDECAR, **hub_kwargs)
    except LocalEntryNotFoundError:
        # Offline, uncached means absent; online, an unreachable Hub must raise.
        if hub_kwargs.get("local_files_only") or constants.HF_HUB_OFFLINE:
            return False
        raise
    except (EntryNotFoundError, HFValidationError):
        return False
    for name in _WEIGHT_FILES:
        try:
            return _marker_matches(sidecar, hf_hub_download(path, name, **hub_kwargs))
        except EntryNotFoundError:
            continue
    return False


# Compiled modules skip hooks added later, which makes CorDA divide by zero.
def _calibration_functions():
    found = []
    try:
        from peft.tuners.lora import corda
        found.append((corda, "preprocess_corda"))
    except Exception:
        pass
    try:
        from peft.tuners.lora import eva
        found.append((eva, "initialize_lora_eva_weights"))
    except Exception:
        pass
    try:
        from peft.tuners.lora import loraga
        found.append((loraga, "preprocess_loraga"))
    except Exception:
        pass
    return found


def patch_peft_calibration_eager():
    import functools
    import sys
    for module, name in _calibration_functions():
        original = getattr(module, name, None)
        if original is None or getattr(original, "_unsloth_eager", False):
            continue

        @functools.wraps(original)
        def eager(
            *args,
            __original = original,
            **kwargs,
        ):
            # The tokenizer still pads left here, and labelled training forwards would drop the mask.
            model = args[0] if args else kwargs.get("model")
            masked = []
            if isinstance(model, torch.nn.Module):
                masked = [
                    m
                    for m in model.modules()
                    if not getattr(m, "_unsloth_keep_padding_mask", False)
                ]
            for m in masked:
                m._unsloth_keep_padding_mask = True
            try:
                with (
                    torch.compiler.set_stance("force_eager")
                    if hasattr(torch.compiler, "set_stance")
                    else contextlib.nullcontext()
                ):
                    return __original(*args, **kwargs)
            finally:
                for m in masked:
                    m._unsloth_keep_padding_mask = False

        eager._unsloth_eager = True
        # vars(), not getattr: getattr on lazy modules (transformers) imports submodules.
        for loaded in list(sys.modules.values()):
            if getattr(loaded, "__dict__", {}).get(name) is original:
                setattr(loaded, name, eager)
