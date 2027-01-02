# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import contextvars
import os
import functools
import re as _re
import threading as _threading
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any, Iterator, Optional

from .diffusion_load_stop import raise_if_load_stopped
from .diffusion_nvfp4_flag import nvfp4_blocked

# Bump on an on-disk layout change so old or foreign artifacts are rejected.
PREQUANT_FORMAT = "unsloth_prequant_transformer_state_dict_v1"

# v2 = rotated, which old builds must refuse; v2 must declare a rotation, v1 must not.
PREQUANT_FORMAT_ROTATED = "unsloth_prequant_transformer_state_dict_v2"

# Older builds would read it as whole-model nvfp4; v3 must declare a policy, v1/v2 must not.
PREQUANT_FORMAT_POLICY = "unsloth_prequant_transformer_state_dict_v3"

PREQUANT_FORMATS = (PREQUANT_FORMAT, PREQUANT_FORMAT_ROTATED, PREQUANT_FORMAT_POLICY)

DEFAULT_PREQUANT_COMPONENT = "transformer"


def prequant_format_for(metadata: Any) -> str:
    from .diffusion_convrot import declares_rotation
    from .diffusion_nvfp4_policy import declares_policy

    rotated = declares_rotation(metadata)
    policy = declares_policy(metadata)
    if rotated and policy:
        raise ValueError(
            "a pre-quant checkpoint cannot declare both an activation rotation and a per-layer "
            "nvfp4 policy: the format tag can only warn older builds about one of them"
        )
    if policy:
        return PREQUANT_FORMAT_POLICY
    return PREQUANT_FORMAT_ROTATED if rotated else PREQUANT_FORMAT


# Request-supplied paths load only inside an operator allowlist.
ALLOW_LOCAL_PREQUANT_PATH_ENV = "UNSLOTH_ALLOW_LOCAL_PREQUANT_PATH"

# Names as the pickle records them, plus real modules; a new scheme must add its constructors here.
_PREQUANT_SAFE_GLOBALS: tuple[tuple[str, str], ...] = (
    # int8
    ("torchao.dtypes.affine_quantized_tensor", "AffineQuantizedTensor"),
    ("torchao.dtypes.uintx.plain_layout", "PlainAQTTensorImpl"),
    ("torchao.dtypes.utils", "PlainLayout"),
    ("torchao.quantization.linear_activation_quantized_tensor", "LinearActivationQuantizedTensor"),
    ("torchao.quantization.quant_api", "_int8_symm_per_token_reduced_range_quant"),
    ("torchao.quantization.quant_primitives", "ZeroPointDomain"),
    ("torchao.quantization.quant_primitives", "MappingType"),
    # fp8
    ("torchao.quantization", "Float8Tensor"),
    ("torchao.quantization.quantize_.workflows.float8.float8_tensor", "Float8Tensor"),
    (
        "torchao.quantization.quantize_.workflows.float8.float8_tensor",
        "QuantizeTensorToFloat8Kwargs",
    ),
    ("torchao.quantization.quantize_.common.kernel_preference", "KernelPreference"),
    ("torchao.quantization.granularity", "PerRow"),
    ("torchao.quantization.granularity", "PerTensor"),
    ("torchao.float8.inference", "Float8MMConfig"),
    # mxfp8 (local bakes only); torchao registers it only on prototype import.
    ("torchao.prototype.mx_formats.mx_tensor", "MXTensor"),
    ("torchao.prototype.mx_formats.mx_tensor", "QuantizeTensorToMXKwargs"),
    ("torchao.prototype.mx_formats.config", "ScaleCalculationMode"),
    # torch.save stamps TorchVersion; without it every torchao checkpoint is refused.
    ("torch.torch_version", "TorchVersion"),
)


def _prequant_safe_globals() -> list:
    import importlib

    pairs = []
    for module, name in _PREQUANT_SAFE_GLOBALS:
        try:
            obj = getattr(importlib.import_module(module), name)
        except Exception:  # noqa: BLE001 -- a name this release does not ship is not allowed
            continue
        pairs.append((obj, f"{module}.{name}"))
    return pairs


_SAFE_GLOBALS_LOCK = _threading.Lock()
_SAFE_GLOBALS_REGISTERED: Optional[bool] = None
_RESOLVED_SAFE_GLOBALS: set = set()

_FP8_REQUIRED_GLOBALS: frozenset = frozenset(
    {
        "torchao.quantization.Float8Tensor",
        "torchao.quantization.quantize_.workflows.float8.float8_tensor."
        "QuantizeTensorToFloat8Kwargs",
        "torchao.quantization.quantize_.common.kernel_preference.KernelPreference",
        "torchao.quantization.granularity.PerRow",
        "torchao.float8.inference.Float8MMConfig",
        "torch.torch_version.TorchVersion",
    }
)

_SCHEME_REQUIRED_GLOBALS: dict = {
    "int8": frozenset(
        {
            "torchao.dtypes.affine_quantized_tensor.AffineQuantizedTensor",
            "torchao.dtypes.uintx.plain_layout.PlainAQTTensorImpl",
            "torchao.dtypes.utils.PlainLayout",
            "torchao.quantization.linear_activation_quantized_tensor."
            "LinearActivationQuantizedTensor",
            "torchao.quantization.quant_api._int8_symm_per_token_reduced_range_quant",
            "torchao.quantization.quant_primitives.ZeroPointDomain",
            "torch.torch_version.TorchVersion",
        }
    ),
    "fp8": _FP8_REQUIRED_GLOBALS,
    "mxfp8": frozenset(
        {
            "torchao.prototype.mx_formats.mx_tensor.MXTensor",
            "torchao.prototype.mx_formats.mx_tensor.QuantizeTensorToMXKwargs",
            "torchao.prototype.mx_formats.config.ScaleCalculationMode",
            "torchao.quantization.quantize_.common.kernel_preference.KernelPreference",
        }
    ),
}

NVFP4_SAFETENSORS_ONLY_MESSAGE = (
    "NVFP4 diffusion checkpoints are loaded from .safetensors only; {what} is a pickle "
    "(.pt / .pth) and is refused. Use the .safetensors NVFP4 checkpoint instead."
)


def _is_nvfp4_scheme(scheme: Any) -> bool:
    return str(scheme or "").strip().lower() == "nvfp4"


def nvfp4_pickle_name(scheme: Any, name: Optional[str]) -> bool:
    return _is_nvfp4_scheme(scheme) and str(name or "").strip().lower().endswith(_PICKLE_SUFFIXES)


def without_nvfp4_pickles(scheme: Any, names: Sequence[str]) -> list:
    return [n for n in names if n and not nvfp4_pickle_name(scheme, n)]


def _tuple_safe_globals_supported() -> bool:
    """Below torch 2.6, tuple pairs are accepted but break every weights_only load."""
    try:
        import torch
        parts = str(torch.__version__).split("+")[0].split(".")
        return (int(parts[0]), int(parts[1])) >= (2, 6)
    except Exception:  # noqa: BLE001 -- an unreadable version is not a supported one
        return False


def _register_prequant_safe_globals() -> bool:
    """Safe globals are never removed (a context exit would race other loads), so all weights_only loads see them."""
    global _SAFE_GLOBALS_REGISTERED

    if _SAFE_GLOBALS_REGISTERED is not None:
        return _SAFE_GLOBALS_REGISTERED
    with _SAFE_GLOBALS_LOCK:
        if _SAFE_GLOBALS_REGISTERED is not None:
            return _SAFE_GLOBALS_REGISTERED
        ok = False
        try:
            from core._torchao_stub import is_stubbed

            import torch

            add = getattr(torch.serialization, "add_safe_globals", None)
            # A stubbed torchao (Windows ROCm) fabricates every class, so never register it.
            if add is not None and not is_stubbed("torchao") and _tuple_safe_globals_supported():
                pairs = _prequant_safe_globals()
                resolved = {name for _obj, name in pairs}
                if "torch.torch_version.TorchVersion" in resolved and any(
                    name.startswith("torchao.") for name in resolved
                ):
                    add(pairs)
                    _RESOLVED_SAFE_GLOBALS.update(resolved)
                    # Makes unsupported forms fail here, not mid-load after planning.
                    try:
                        torch._weights_only_unpickler._get_user_allowed_globals()
                    except AttributeError:  # noqa: BLE001 -- private; absence is not a failure
                        pass
                    ok = True
        except Exception:  # noqa: BLE001 -- no allowlist means no restricted load, never a raise
            ok = False
        _SAFE_GLOBALS_REGISTERED = ok
        return ok


# 0 disables the native ROCm ConvRot read; Windows ROCm then quantises the dense shards at load.
NATIVE_CONVROT_READ_ENV = "UNSLOTH_ROCM_HOSTED_INT8_NO_TORCHAO"
_NATIVE_CONVROT_READ = contextvars.ContextVar("unsloth_prequant_native_convrot_read", default = False)


class native_convrot_read:
    def __init__(self, active: bool = True):
        self._active = bool(active)
        self._token = None

    def __enter__(self) -> "native_convrot_read":
        self._token = _NATIVE_CONVROT_READ.set(self._active)
        return self

    def __exit__(self, *exc: Any) -> None:
        _NATIVE_CONVROT_READ.reset(self._token)


def _native_convrot_readable(scheme: Optional[str], filename: Optional[str]) -> bool:
    """Inside native_convrot_read, int8 ConvRot safetensors stay readable when torchao is the Windows ROCm stub."""
    try:
        if not _NATIVE_CONVROT_READ.get():
            return False
        if (os.environ.get(NATIVE_CONVROT_READ_ENV) or "").strip().lower() in (
            "0",
            "false",
            "no",
            "off",
        ):
            return False
        if (scheme or "int8").strip().lower() != "int8":
            return False
        if not str(filename or "").lower().endswith("-convrot.safetensors"):
            return False
        from core._torchao_stub import is_stubbed

        if not is_stubbed("torchao"):
            return False
        from .prequant_safetensors import plain_safetensors_supported

        return bool(plain_safetensors_supported())
    except Exception:  # noqa: BLE001 - unanswerable keeps the torchao answer
        return False


def restricted_prequant_load_supported(
    scheme: Optional[str] = None, filename: Optional[str] = None
) -> bool:
    """Safetensors need no allowlist, but need torchao or the native ConvRot reader."""
    from .prequant_safetensors import is_safetensors_checkpoint, safetensors_scheme_supported

    if is_safetensors_checkpoint(filename):
        return safetensors_scheme_supported(scheme) or _native_convrot_readable(scheme, filename)
    if _is_nvfp4_scheme(scheme):
        return filename is None and safetensors_scheme_supported(scheme)
    if not _register_prequant_safe_globals():
        return False
    key = (scheme or "").strip().lower()
    required = _SCHEME_REQUIRED_GLOBALS.get(key)
    if required is None or required <= _RESOLVED_SAFE_GLOBALS:
        return True
    if key == "int8":
        # torchao 0.18 deleted the v1 int8 classes that hosted int8 pickles name.
        from .prequant_legacy_int8 import legacy_int8_decode_supported
        return legacy_int8_decode_supported()
    return False


def _torch_load_prequant(path: str, **kwargs: Any) -> Any:
    """Never retry unrestricted: a pickle naming any global can run code."""
    import torch

    if not _register_prequant_safe_globals():
        raise RuntimeError(
            "this torch cannot register the pre-quant constructor allowlist (needs "
            "torch.serialization.add_safe_globals with (object, name) support, i.e. >= 2.6), so "
            "a pre-quant checkpoint cannot be deserialized without allowing arbitrary pickle "
            "globals"
        )
    from .prequant_legacy_int8 import (
        legacy_int8_decode_supported,
        load_legacy_int8_pickle,
        names_legacy_int8_class,
        rebuild_stray_standins,
    )

    try:
        ckpt = torch.load(path, weights_only = True, **kwargs)
    except Exception as exc:  # noqa: BLE001 - only the deleted-int8-classes refusal is retried
        if names_legacy_int8_class(exc) and legacy_int8_decode_supported():
            return load_legacy_int8_pickle(path, **kwargs)
        raise
    return rebuild_stray_standins(ckpt)


def _load_prequant_checkpoint(
    path: str,
    *,
    scheme: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    from . import page_read_ahead
    from .prequant_safetensors import is_safetensors_checkpoint, load_prequant_safetensors

    page_read_ahead.note((path,))
    if is_safetensors_checkpoint(path):
        ckpt = load_prequant_safetensors(path, mmap = bool(kwargs.get("mmap")))
    else:
        if _is_nvfp4_scheme(scheme):
            raise ValueError(NVFP4_SAFETENSORS_ONLY_MESSAGE.format(what = repr(str(path))))
        ckpt = _torch_load_prequant(path, **kwargs)
        meta = ckpt.get("metadata") if isinstance(ckpt, dict) else None
        if isinstance(meta, dict) and _is_nvfp4_scheme(meta.get("scheme")):
            raise ValueError(NVFP4_SAFETENSORS_ONLY_MESSAGE.format(what = repr(str(path))))
    _install_fp8_unit_scale_for(ckpt)
    return ckpt


def _int8_only(ckpt: Any) -> bool:
    try:
        state_dict = ckpt.get("state_dict") if isinstance(ckpt, dict) else None
        if not isinstance(state_dict, dict):
            return False
        quantized = [
            type(v).__name__
            for v in state_dict.values()
            if type(v).__name__ not in ("Tensor", "Parameter")
        ]
        return bool(quantized) and all(name.startswith("Int8") for name in quantized)
    except Exception:  # noqa: BLE001
        return False


def _install_fp8_unit_scale(fast_accum: Optional[bool] = None) -> None:
    try:
        from .diffusion_fp8_unit_scale import install
        install(fast_accum = fast_accum)
    except Exception:  # noqa: BLE001 - never block a load on a speed path
        pass


def _install_fp8_unit_scale_for(ckpt: Any) -> None:
    meta = (ckpt.get("metadata") if isinstance(ckpt, dict) else None) or {}
    if str(meta.get("scheme") or "").lower() == "int8" or _int8_only(ckpt):
        return
    fast_accum = meta.get("fast_accum")
    _install_fp8_unit_scale(fast_accum = fast_accum if isinstance(fast_accum, bool) else None)


_PREQUANT_MMAP_ENV = "UNSLOTH_DIFFUSION_PREQUANT_MMAP"


def prequant_mmap_enabled(destination: Any, *, host_copy_follows: bool = False) -> bool:
    """A mapped host-placed module keeps the file open, so Windows cannot delete it."""
    import os
    import sys

    raw = (os.environ.get(_PREQUANT_MMAP_ENV) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if host_copy_follows and sys.platform.startswith("linux"):
        return True
    dest = str(destination or "").strip().lower()
    return bool(dest) and not dest.startswith("cpu") and dest != "meta"


def _read_prequant_for(
    path: str,
    destination: Any,
    logger: Any = None,
    *,
    host_copy_follows: bool = False,
    scheme: Optional[str] = None,
) -> Any:
    if prequant_mmap_enabled(destination, host_copy_follows = host_copy_follows):
        try:
            return _load_prequant_checkpoint(path, scheme = scheme, map_location = "cpu", mmap = True)
        except Exception as exc:  # noqa: BLE001 - retried unmapped; the real error resurfaces there
            if logger is not None:
                logger.info(
                    "diffusion.prequant: mapped read failed (%s: %s); reading the checkpoint into memory",
                    type(exc).__name__,
                    str(exc).splitlines()[0][:200] if str(exc) else "",
                )
    return _load_prequant_checkpoint(path, scheme = scheme, map_location = "cpu")


_PREQUANT_TOGGLE_TOKENS = {"1", "true", "yes", "on", "0", "false", "no", "off"}


def _allowed_prequant_roots() -> list:
    """A bare on/off value is ignored: deliberately no allow-all mode."""
    import os

    raw = (os.environ.get(ALLOW_LOCAL_PREQUANT_PATH_ENV) or "").strip()
    if not raw:
        return []
    roots = []
    for part in raw.split(os.pathsep):
        part = part.strip()
        if not part or part.lower() in _PREQUANT_TOGGLE_TOKENS:
            continue
        try:
            roots.append(os.path.realpath(os.path.expanduser(part)))
        except Exception:  # noqa: BLE001 - a bad entry is simply not allowlisted
            continue
    return roots


def _local_prequant_path_allowed(path: str) -> bool:
    """realpath first, so a symlink cannot point outside the allowed roots."""
    import os

    try:
        from .diffusion_prequant_cache import path_in_cache
        if path_in_cache(path):
            return True
    except Exception:  # noqa: BLE001 - an unanswerable check falls back to the operator allowlist
        pass
    roots = _allowed_prequant_roots()
    if not roots:
        return False
    try:
        real = os.path.realpath(os.path.expanduser(path))
    except Exception:  # noqa: BLE001
        return False
    return any(real == r or real.startswith(r + os.sep) for r in roots)


def local_prequant_path_ready(path: str) -> bool:
    """Planning must not drop dense weights for a file the load would refuse."""
    import os

    if not _local_prequant_path_allowed(path):
        return False
    return os.path.isfile(os.path.expanduser(path))


# Operator mirror roots laid out <root>/<owner>/<repo>/<filename>; names come from a family table.
PREQUANT_MIRROR_ENV = "UNSLOTH_DIFFUSION_PREQUANT_MIRROR"


def prequant_mirror_path(
    repo_id: Optional[str],
    name: Optional[str],
    readable: Any = None,
) -> Optional[str]:
    import os

    raw = (os.environ.get(PREQUANT_MIRROR_ENV) or "").strip()
    if not raw or not repo_id or not name:
        return None
    parts = [*str(repo_id).split("/"), *str(name).split("/")]
    if any(p in ("", ".", "..") or "\\" in p for p in parts):
        return None
    wanted = [parts]
    for suffix in (".pt", ".pth"):
        if parts[-1].endswith(suffix):
            sibling = parts[-1][: -len(suffix)] + ".safetensors"
            try:
                ok = readable is None or bool(readable(sibling))
            except Exception:  # noqa: BLE001 - an unanswerable question is a no
                ok = False
            if ok:
                wanted.insert(0, [*parts[:-1], sibling])
            break
    for root in raw.split(os.pathsep):
        root = root.strip()
        if not root:
            continue
        for rel in wanted:
            try:
                base = os.path.realpath(os.path.expanduser(root))
                candidate = os.path.realpath(os.path.join(base, *rel))
            except Exception:  # noqa: BLE001 - a bad root is simply not a mirror
                break
            if candidate.startswith(base.rstrip(os.sep) + os.sep) and os.path.isfile(candidate):
                return candidate
    return None


def _first_mirrored(repo_id: Optional[str], names: Sequence[str], readable: Any) -> Optional[str]:
    for name in names:
        hit = prequant_mirror_path(repo_id, name, readable)
        if hit is not None:
            return hit
    return None


# 1 downloads the safetensors file even if its pickle twin is cached.
PREFER_SAFETENSORS_ENV = "UNSLOTH_PREQUANT_PREFER_SAFETENSORS"

_PICKLE_SUFFIXES = (".pt", ".pth")
_logged_twin_choices: set = set()

COMFY_PREQUANT_TAG = "-ComfyUI"
COMFY_PREQUANT_SUFFIX = COMFY_PREQUANT_TAG + ".safetensors"
COMFY_PREQUANT_ENV = "UNSLOTH_DIFFUSION_PREQUANT_COMFY"
_ARTIFACT_SUFFIXES = (".safetensors",) + _PICKLE_SUFFIXES


def is_comfy_prequant_filename(name: Optional[str]) -> bool:
    return bool(name) and str(name).endswith(COMFY_PREQUANT_SUFFIX)


def _artifact_stem(name: Optional[str]) -> Optional[str]:
    """None for legacy transformer_<scheme>.pt names, which have no ComfyUI twin."""
    if not name or "/" in str(name):
        return None
    name = str(name)
    if name.startswith("transformer_"):
        return None
    if name.endswith(COMFY_PREQUANT_SUFFIX):
        return name[: -len(COMFY_PREQUANT_SUFFIX)] or None
    for suffix in _ARTIFACT_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)] or None
    return None


def comfy_prequant_filename(name: Optional[str]) -> Optional[str]:
    stem = _artifact_stem(name)
    if stem is None or is_comfy_prequant_filename(name):
        return None
    return stem + COMFY_PREQUANT_SUFFIX


def comfy_prequant_enabled() -> bool:
    import os
    return (os.environ.get(COMFY_PREQUANT_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


# int8 twins are bit-identical, so they lead; fp8 twins round again (per-tensor scale), so they trail.
COMFY_TWIN_LEADS = frozenset({"int8"})


def with_comfy_twins(names: Sequence[str], *, lead: bool = True) -> list:
    names = [n for n in names if n]
    out: list = []
    for index, name in enumerate(names):
        twin = comfy_prequant_filename(name)
        stem = _artifact_stem(name)
        if twin and twin not in names and twin not in out:
            if lead:
                out.append(twin)
            elif not any(_artifact_stem(n) == stem for n in names[index + 1 :]):
                out.extend(n for n in (name, twin) if n not in out)
                continue
        if name not in out:
            out.append(name)
    return out


def _hub_name_cached(
    repo_id: Optional[str], name: Optional[str], root: Optional[str]
) -> Optional[str]:
    """root None means huggingface_hub's own cache."""
    if not repo_id or not name:
        return None
    try:
        import os

        from huggingface_hub import try_to_load_from_cache
    except Exception:  # noqa: BLE001 - no cache API to ask: treat as not cached
        return None
    try:
        hit = try_to_load_from_cache(repo_id, name, cache_dir = root)
    except Exception:  # noqa: BLE001 - a malformed cache entry is not a hit
        return None
    # A known-absent file is a sentinel object, not None.
    return hit if isinstance(hit, str) and os.path.isfile(hit) else None


def _twin_cache_roots(cache_dir: Optional[str]) -> tuple:
    roots: list = []
    live = None
    try:
        from utils.hf_cache_settings import active_hf_hub_cache
        live = active_hf_hub_cache()
    except Exception:  # noqa: BLE001 - outside the Studio backend there is no live setting
        live = None
    for root in (cache_dir, live, None):
        if root not in roots:
            roots.append(root)
    return tuple(roots)


def explain_container_choice(
    repo_id: Optional[str],
    chosen: Optional[str],
    candidates: Sequence[str],
    order: Sequence[str],
    readable: Any = None,
    logger: Any = None,
) -> Optional[str]:
    try:
        if not repo_id or not chosen or not chosen.lower().endswith(_PICKLE_SUFFIXES):
            return None
        stem = chosen[: chosen.rfind(".")]
        twin = stem + ".safetensors"
        if twin not in candidates:
            return None
        try:
            twin_ok = readable is None or bool(readable(twin))
        except Exception:  # noqa: BLE001
            twin_ok = False
        if not twin_ok:
            reason = "this install cannot read the .safetensors container"
        elif twin in order and chosen in order and order.index(chosen) < order.index(twin):
            return "cached"
        else:
            reason = "the repo does not host the .safetensors twin yet"
        key = (repo_id, chosen, reason)
        if key not in _logged_twin_choices:
            _logged_twin_choices.add(key)
            log = logger
            if log is None:
                import logging
                log = logging.getLogger(__name__)
            log.info(
                "diffusion.prequant_pickle: %s: using %s instead of %s because %s",
                repo_id,
                chosen,
                twin,
                reason,
            )
        return reason
    except Exception:  # noqa: BLE001 - a log line, never a failure
        return None


def prefer_cached_pickle_twins(
    repo_id: Optional[str],
    names: Sequence[str],
    *,
    readable: Any = None,
    cache_dir: Optional[str] = None,
    logger: Any = None,
    log: bool = True,
    roots: Optional[Sequence[Optional[str]]] = None,
) -> list:
    """An uncached safetensors twin yields only to a sha256-verified cached pickle; PREFER_SAFETENSORS_ENV disables."""
    import os

    out = [n for n in names if n]
    if not repo_id or len(out) < 2:
        return out
    try:
        # Only roots the caller's download reuses, else it re-fetches the pickle.
        roots = tuple(roots) if roots is not None else _twin_cache_roots(cache_dir)

        def _cached(name: str) -> bool:
            return any(_hub_name_cached(repo_id, name, root) is not None for root in roots)

        def _ok(name: str) -> bool:
            try:
                return readable is None or bool(readable(name))
            except Exception:  # noqa: BLE001 - an unanswerable question is a no
                return False

        def _verified(name: str) -> bool:
            from .cached_weight_sha import cached_copy_matches_hub

            if _LOCAL_FILES_ONLY.get():
                return False
            token = _LOAD_HF_TOKEN.get()
            for root in roots:
                hit = _hub_name_cached(repo_id, name, root)
                if hit is not None and cached_copy_matches_hub(repo_id, name, hit, token = token):
                    return True
            return False

        prefer_safetensors = (os.environ.get(PREFER_SAFETENSORS_ENV) or "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

        def _reusable(name: str) -> bool:
            if not _ok(name) or not _cached(name):
                return False
            if name.lower().endswith(_PICKLE_SUFFIXES):
                return not prefer_safetensors and _verified(name)
            return True

        # A cached container beats an uncached one of the same artifact: never download a second copy.
        for comfy in [n for n in out if is_comfy_prequant_filename(n)]:
            stem = _artifact_stem(comfy)
            twins = [n for n in out if n != comfy and _artifact_stem(n) == stem]
            if not twins:
                continue
            hit = next((t for t in twins if _reusable(t)), None)
            if _cached(comfy):
                if hit is None and _ok(comfy) and out.index(comfy) > out.index(twins[0]):
                    out.remove(comfy)
                    out.insert(out.index(twins[0]), comfy)
                continue
            if hit is None:
                continue
            out.remove(comfy)
            out.insert(out.index(twins[-1]) + 1, comfy)
            key = (repo_id, hit, comfy)
            if log and key not in _logged_twin_choices:
                _logged_twin_choices.add(key)
                sink = logger
                if sink is None:
                    import logging
                    sink = logging.getLogger(__name__)
                sink.info(
                    "diffusion.prequant_cached_twin: %s: using the cached %s; its ComfyUI-format twin %s is "
                    "not downloaded",
                    repo_id,
                    hit,
                    comfy,
                )
        if prefer_safetensors:
            return out

        for st in [
            n
            for n in out
            if n.lower().endswith(".safetensors") and not is_comfy_prequant_filename(n)
        ]:
            stem = st[: -len(".safetensors")]
            twin = next(
                (
                    stem + suffix
                    for suffix in _PICKLE_SUFFIXES
                    if stem + suffix in out and _ok(stem + suffix) and _cached(stem + suffix)
                ),
                None,
            )
            if twin is None or _cached(st) or not _verified(twin):
                continue
            out.remove(twin)
            out.insert(out.index(st), twin)
            key = (repo_id, twin)
            if log and key not in _logged_twin_choices:
                _logged_twin_choices.add(key)
                sink = logger
                if sink is None:
                    import logging
                    sink = logging.getLogger(__name__)
                sink.info(
                    "diffusion.prequant_cached_pickle: %s: using the cached %s (sha256 matches the Hub); the "
                    "%s twin is not downloaded (set %s=1 to fetch it instead)",
                    repo_id,
                    twin,
                    st,
                    PREFER_SAFETENSORS_ENV,
                )
    except Exception:  # noqa: BLE001 - a preference, never a new failure
        return [n for n in names if n]
    return out


SAFETENSORS_TWINS_ENV = "UNSLOTH_PREQUANT_SAFETENSORS_TWINS"


def declared_safetensors_twin(name: str) -> Optional[str]:
    if "/" in name or not name.lower().endswith(_PICKLE_SUFFIXES):
        return None
    return name[: name.rfind(".")] + ".safetensors"


def with_declared_safetensors_twins(
    names: Sequence[str],
    declared: Sequence[str],
    *,
    scheme: Optional[str] = None,
) -> list:
    """Puts each safetensors twin before its declared pickle, the 404 fallback; nvfp4 ignores the env."""
    import os

    out = [n for n in names if n]
    if not _is_nvfp4_scheme(scheme) and (
        os.environ.get(SAFETENSORS_TWINS_ENV) or ""
    ).strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return out
    wanted = {n for n in declared if n}
    ordered: list = []
    for name in out:
        twin = declared_safetensors_twin(name) if name in wanted else None
        if twin and twin not in ordered:
            ordered.append(twin)
        if name not in ordered:
            ordered.append(name)
    return ordered


_LOCAL_FILES_ONLY = contextvars.ContextVar("unsloth_prequant_local_files_only", default = False)
_DOWNLOAD_FOLLOWS = contextvars.ContextVar("unsloth_prequant_download_follows", default = False)


@contextlib.contextmanager
def download_follows() -> Iterator[None]:
    token = _DOWNLOAD_FOLLOWS.set(True)
    try:
        yield
    finally:
        _DOWNLOAD_FOLLOWS.reset(token)


_LOAD_HF_TOKEN: contextvars.ContextVar = contextvars.ContextVar(
    "unsloth_prequant_hf_token", default = None
)


def scoped_local_files_only(fn: Any) -> Any:
    """Cache probes that fn reaches see its local_files_only; an outer True persists."""

    @functools.wraps(fn)
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        token = _LOCAL_FILES_ONLY.set(
            bool(kwargs.get("local_files_only")) or _LOCAL_FILES_ONLY.get()
        )
        hf_token = _LOAD_HF_TOKEN.set(kwargs.get("hf_token") or _LOAD_HF_TOKEN.get())
        try:
            return fn(*args, **kwargs)
        finally:
            _LOAD_HF_TOKEN.reset(hf_token)
            _LOCAL_FILES_ONLY.reset(token)

    return _wrapper


def hub_offline() -> bool:
    try:
        from huggingface_hub import constants
        return bool(constants.HF_HUB_OFFLINE)
    except Exception:  # noqa: BLE001 - no hub library: nothing can be downloaded either
        return True


def hub_name_known_absent(
    repo_id: Optional[str],
    name: Optional[str],
    cache_dir: Optional[str] = None,
) -> bool:
    if not repo_id or not name:
        return False
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # noqa: BLE001 - no cache API: nothing is known
        return False
    for root in _twin_cache_roots(cache_dir):
        try:
            hit = try_to_load_from_cache(repo_id, name, cache_dir = root)
        except Exception:  # noqa: BLE001 - a malformed cache entry says nothing
            continue
        # None means never asked; any other non-str is the .no_exist sentinel.
        if hit is not None and not isinstance(hit, str):
            return True
    return False


def first_cached_as_resolved(
    repo_id: Optional[str],
    names: Sequence[str],
    *,
    is_cached: Any,
    online: Optional[bool] = None,
    cache_dir: Optional[str] = None,
) -> Optional[str]:
    try:
        if online is None:
            online = not hub_offline() and not _LOCAL_FILES_ONLY.get()
        ahead: list = []
        for name in names:
            if not name:
                continue
            if not is_cached(name):
                ahead.append(name)
                continue
            if online:
                for other in ahead:
                    if not hub_name_known_absent(repo_id, other, cache_dir):
                        return None
            return name
    except Exception:  # noqa: BLE001 - a planning aid: unanswerable reads as not cached
        return None
    return None


@dataclass(frozen = True)
class PrequantSource:
    """kind is "path" (local file) or "repo" (Hub id in location); fallbacks are tried in order."""

    kind: str
    location: str
    filename: Optional[str] = None
    fallback_filenames: tuple[str, ...] = ()
    # Family-declared names are real; derived ones are guesses that may 404.
    declared_filenames: tuple[str, ...] = ()
    local_file: Optional[str] = None

    @property
    def fallback_filename(self) -> Optional[str]:
        """Other modules read it by name."""
        return self.fallback_filenames[0] if self.fallback_filenames else None

    @property
    def candidate_filenames(self) -> tuple[str, ...]:
        return tuple(n for n in (self.filename, *self.fallback_filenames) if n)


def candidate_filenames_of(source: Any) -> tuple[str, ...]:
    names = getattr(source, "candidate_filenames", None)
    if names is None:
        names = (
            getattr(source, "filename", None),
            getattr(source, "fallback_filename", None),
        )
    return tuple(n for n in names if n)


def prequant_filename(scheme: str) -> str:
    return f"transformer_{scheme}.pt"


def prequant_repo_filename(
    repo_id: str,
    scheme: str,
    suffix: str = ".pt",
    *,
    component: Optional[str] = None,
) -> str:
    model = repo_id.rsplit("/", 1)[-1]
    for drop in ("-fp8", "-int8", "-nvfp4", "-mxfp8", "-quantized"):
        if model.lower().endswith(drop):
            model = model[: -len(drop)]
            break
    part = (component or "").strip()
    if part and part != DEFAULT_PREQUANT_COMPONENT:
        return f"{model}-{part}-{scheme.upper()}{suffix}"
    return f"{model}-{scheme.upper()}{suffix}"


def derived_prequant_filenames(
    repo_id: str,
    scheme: str,
    *,
    component: Optional[str] = None,
) -> tuple[str, ...]:
    if _is_nvfp4_scheme(scheme):
        return (prequant_repo_filename(repo_id, scheme, ".safetensors", component = component),)
    names = (
        prequant_repo_filename(repo_id, scheme, ".safetensors", component = component),
        prequant_repo_filename(repo_id, scheme, ".pt", component = component),
    )
    part = (component or "").strip()
    if part and part != DEFAULT_PREQUANT_COMPONENT:
        return names
    return names + (prequant_filename(scheme),)


def resolve_prequant_source(
    fam: Any,
    scheme: str,
    *,
    path_override: Optional[str] = None,
    base_repo: Optional[str] = None,
    task: Optional[str] = None,
) -> Optional[PrequantSource]:
    """None means quantise dense."""
    if nvfp4_blocked(scheme):
        return None
    from .diffusion_own_files import is_own_file

    if is_own_file(path_override):
        if path_override.scheme != scheme:
            return None
        name = path_override.hosted_name
        return PrequantSource(
            kind = "repo",
            location = path_override.base,
            filename = name,
            declared_filenames = (name,),
            local_file = path_override,
        )
    override = (path_override or "").strip()
    if override:
        if nvfp4_pickle_name(scheme, override):
            return None
        return PrequantSource(kind = "path", location = override, filename = None)
    preferred = None
    agnostic = None
    try:
        from .diffusion_families import family_prequant_filename, family_prequant_repo

        repo_id = family_prequant_repo(fam, scheme, base_repo = base_repo)
        preferred = family_prequant_filename(fam, scheme, task = task)
        agnostic = family_prequant_filename(fam, scheme) if task else preferred
    except Exception:  # noqa: BLE001 - a bad family object must not break the load
        repo_id = None
    if repo_id:
        derived = derived_prequant_filenames(repo_id, scheme)
        # Task-specific names get no fallback: another partition's weights would load and pass every check.
        task_specific = preferred is not None and preferred != agnostic
        if task_specific:
            names = without_nvfp4_pickles(
                scheme, with_declared_safetensors_twins((preferred,), (preferred,), scheme = scheme)
            )
            if not names:
                return None
            return PrequantSource(
                kind = "repo",
                location = repo_id,
                filename = names[0],
                fallback_filenames = tuple(names[1:]),
                declared_filenames = (names[0],) if _is_nvfp4_scheme(scheme) else (preferred,),
            )
        # Declared names are default-repo files; variant repos derive their own.
        variant_repo = _is_variant_prequant_repo(fam, repo_id)
        if variant_repo and preferred:
            declared = (prequant_repo_filename(repo_id, scheme, ".safetensors"),)
        else:
            declared = (preferred,) if preferred else ()
        if _is_nvfp4_scheme(scheme):
            # Every hosted nvfp4 repo stores this exact name, so it is no guess.
            declared = tuple(without_nvfp4_pickles(scheme, declared)) or derived[:1]
        # The plain chain stays behind the rotated artifact for offline use and older caches.
        from .diffusion_transformer_quant import (
            convrot_prequant_filename,
            int8_convrot_enabled,
        )

        fam_name = getattr(fam, "name", None)
        rotated = convrot_prequant_filename(scheme, fam_name)
        hosted_rotated = hosted_convrot_filename(fam, scheme, repo_id)
        if hosted_rotated and int8_convrot_enabled(fam_name):
            declared = (hosted_rotated,) + declared
        names: list[str] = []
        for name in declared + derived:
            if name and name not in names:
                names.append(name)
        from .diffusion_transformer_quant import convrot_drops_plain_hosted

        if rotated and convrot_drops_plain_hosted(scheme, fam_name):
            # Hosted plain int8 files are unrotated: rotated file or rotate at load.
            names = [hosted_rotated] if hosted_rotated else []
            declared = tuple(names)
        names = with_declared_safetensors_twins(names, declared, scheme = scheme)
        if comfy_prequant_enabled() and _comfy_prequant_family(fam):
            names = with_comfy_twins(names, lead = scheme in COMFY_TWIN_LEADS)
        names = without_nvfp4_pickles(scheme, names)
        if names:
            hosted = PrequantSource(
                kind = "repo",
                location = repo_id,
                filename = names[0],
                fallback_filenames = tuple(names[1:]),
                declared_filenames = declared,
            )
            return _offline_local_build(fam, scheme, base_repo, task, hosted) or hosted
        if not (rotated and convrot_drops_plain_hosted(scheme, fam_name)):
            return None
    # Nothing hosted: try this machine's cache of an earlier build.
    try:
        from .diffusion_prequant_cache import lookup
        cached = lookup(
            fam,
            scheme,
            base_repo = base_repo,
            component = task if task in ("transformer_2",) else "transformer",
        )
    except Exception:  # noqa: BLE001 - a cache problem is a miss, never a failed load
        cached = None
    if cached and not nvfp4_pickle_name(scheme, cached):
        return PrequantSource(kind = "path", location = cached, filename = None)
    return None


# "0" makes an offline load without the hosted file quantise dense shards.
OFFLINE_LOCAL_BUILD_ENV = "UNSLOTH_DIFFUSION_PREQUANT_CACHE_OFFLINE"


def _offline_local_build(
    fam: Any, scheme: str, base_repo: Optional[str], task: Optional[str], hosted: PrequantSource
) -> Optional[PrequantSource]:
    """Offline, this machine's cached build avoids quantising dense shards if the hosted file is missing."""
    if (os.environ.get(OFFLINE_LOCAL_BUILD_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return None
    try:
        if not (_LOCAL_FILES_ONLY.get() or hub_offline()):
            return None
        from .diffusion_prequant_cache import CACHEABLE_SCHEMES, lookup

        if scheme not in CACHEABLE_SCHEMES:
            return None
        if cached_checkpoint_path(hosted, online = False) is not None:
            return None
        cached = lookup(
            fam,
            scheme,
            base_repo = base_repo,
            component = task if task in ("transformer_2",) else "transformer",
        )
        if not cached or nvfp4_pickle_name(scheme, cached):
            return None
        return PrequantSource(kind = "path", location = cached, filename = None)
    except Exception:  # noqa: BLE001 - a cache problem keeps the hosted source, today's behaviour
        return None


def _is_variant_prequant_repo(fam: Any, repo_id: Optional[str]) -> bool:
    key = str(repo_id or "").strip().lower()
    if not key:
        return False
    try:
        defaults = {str(r).strip().lower() for _s, r in getattr(fam, "prequant_repos", ()) or ()}
        variants = {
            str(e[2]).strip().lower()
            for e in getattr(fam, "prequant_variant_repos", ()) or ()
            if len(e) == 3
        }
    except Exception:  # noqa: BLE001 - a malformed table keeps the declared names, today's behaviour
        return False
    return key in variants and key not in defaults


def hosted_convrot_filename(fam: Any, scheme: str, repo_id: str) -> Optional[str]:
    """Ignores the ConvRot switch (loading callers must check it): cleanup needs files fetched before it was off."""
    from .diffusion_transformer_quant import (
        convrot_prequant_filename,
        convrot_prequant_repo,
        convrot_prequant_variant_repo,
    )

    fam_name = getattr(fam, "name", None)
    if _is_variant_prequant_repo(fam, repo_id) and convrot_prequant_variant_repo(
        scheme, fam_name, repo_id
    ):
        return prequant_repo_filename(repo_id, scheme, "-ConvRot.safetensors")
    rotated_repo = convrot_prequant_repo(scheme, fam_name)
    if rotated_repo and str(repo_id).strip().lower() == rotated_repo.lower():
        return convrot_prequant_filename(scheme, fam_name)
    return None


def _comfy_prequant_family(fam: Any) -> bool:
    """Image families only: their denoiser loads as one whole module."""
    try:
        from .diffusion_families import DiffusionFamily
        return isinstance(fam, DiffusionFamily)
    except Exception:  # noqa: BLE001 - no registry: keep the chain as it was
        return False


_LOCAL_PREQUANT_SCHEME: dict[tuple[str, int, int], Optional[str]] = {}


def local_prequant_scheme(path: str) -> Optional[str]:
    """A pickle recording nvfp4 reads as unknown."""
    import os

    try:
        real = os.path.expanduser(path)
        st = os.stat(real)
        # Nanoseconds: a same-size swap within one second would reuse the old scheme.
        key = (real, st.st_mtime_ns, int(st.st_size))
    except Exception:  # noqa: BLE001 -- unreadable is "unknown", handled by the caller
        return None
    if key in _LOCAL_PREQUANT_SCHEME:
        return _LOCAL_PREQUANT_SCHEME[key]
    from .prequant_safetensors import is_safetensors_checkpoint, read_prequant_header

    scheme: Optional[str] = None
    try:
        if is_safetensors_checkpoint(real):
            obj = read_prequant_header(real)
        else:
            obj = _torch_load_prequant(real, map_location = "meta", mmap = True)
        if isinstance(obj, dict) and obj.get("format") in PREQUANT_FORMATS:
            recorded = (obj.get("metadata") or {}).get("scheme")
            scheme = str(recorded) if recorded else None
        if nvfp4_pickle_name(scheme, real):
            scheme = None
    except Exception:  # noqa: BLE001 -- a checkpoint we cannot parse is "unknown", never a match
        scheme = None
    if scheme is None and is_safetensors_checkpoint(real):
        try:
            from .diffusion_comfy_quant import comfy_prequant_scheme, scan_comfy_quant
            scheme = comfy_prequant_scheme(scan_comfy_quant(real))
        except Exception:  # noqa: BLE001 -- unreadable is "unknown"
            scheme = None
    _LOCAL_PREQUANT_SCHEME[key] = scheme
    return scheme


def hosted_nvfp4_repo_ids() -> frozenset:
    """Lowercased nvfp4 repo ids from the image and video family tables."""
    from dataclasses import fields, is_dataclass

    from .diffusion_nvfp4_flag import is_nvfp4

    families: list = []
    for module in ("diffusion_families", "video_families"):
        try:
            mod = __import__(f"{__package__}.{module}", fromlist = ["_FAMILIES"])
            families.extend(getattr(mod, "_FAMILIES", ()) or ())
        except Exception:  # noqa: BLE001 - a table that fails to import names no repo
            continue
    repos = set()
    for fam in families:
        if not is_dataclass(fam):
            continue
        for field in fields(fam):
            value = getattr(fam, field.name, None)
            if not isinstance(value, tuple):
                continue
            for row in value:
                if not isinstance(row, tuple) or not row or not isinstance(row[-1], str):
                    continue
                if "/" in row[-1] and any(isinstance(x, str) and is_nvfp4(x) for x in row[:-1]):
                    repos.add(row[-1].strip().lower())
    return frozenset(repos)


_PREQUANT_PROBE_SUFFIXES = (".safetensors", ".pt", ".pth")
_NVFP4_PROBE_SUFFIXES = (".safetensors",)
_PREQUANT_PROBE_LIMIT = 16


def _cached_snapshot_dirs(repo_id: str) -> list:
    import os

    parts = repo_id.strip().strip("/").split("/")
    if len(parts) != 2 or not all(parts):
        return []
    roots = []
    try:
        from utils.hf_cache_settings import active_hf_hub_cache
        roots.append(active_hf_hub_cache())
    except Exception:  # noqa: BLE001
        pass
    try:
        from huggingface_hub import constants
        roots.append(constants.HF_HUB_CACHE)
    except Exception:  # noqa: BLE001
        pass
    found = []
    for root in dict.fromkeys(r for r in roots if r):
        snapshots = os.path.join(root, "models--" + "--".join(parts), "snapshots")
        try:
            entries = [os.path.join(snapshots, name) for name in os.listdir(snapshots)]
        except OSError:
            continue
        entries = [e for e in entries if os.path.isdir(e)]
        entries.sort(key = lambda e: os.path.getmtime(e), reverse = True)
        found.extend(entries)
    return found


def _artifacts_declare_nvfp4(folder: str) -> bool:
    import os

    from .diffusion_nvfp4_flag import is_nvfp4

    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return False
    if "model_index.json" in names:
        return False
    probed = 0
    for name in names:
        if not name.lower().endswith(_NVFP4_PROBE_SUFFIXES):
            continue
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        if is_nvfp4(local_prequant_scheme(path)):
            return True
        probed += 1
        if probed >= _PREQUANT_PROBE_LIMIT:
            break
    return False


def declares_nvfp4_checkpoint(model_path: Optional[str], filename: Optional[str] = None) -> bool:
    """Unsloth's own NVFP4 format only; another maker's NVFP4 file loads with the switch off."""
    import os

    raw = str(model_path or "").strip()
    if not raw:
        return False
    try:
        local = os.path.expanduser(raw)
        if filename and os.path.isdir(local):
            local = os.path.join(local, filename)
        if os.path.isfile(local):
            if not local.lower().endswith(_PREQUANT_PROBE_SUFFIXES):
                return False
            if local.lower().endswith(_PICKLE_SUFFIXES):
                # Never unpickled: an nvfp4 pickle is refused at load.
                stem = os.path.splitext(os.path.basename(local))[0].lower()
                return stem.endswith(("-nvfp4", "_nvfp4"))
            from .diffusion_nvfp4_flag import is_nvfp4

            return is_nvfp4(local_prequant_scheme(local))
        if os.path.isdir(local):
            if _artifacts_declare_nvfp4(local):
                return True
        else:
            key = raw.strip("/").lower()
            if key in hosted_nvfp4_repo_ids():
                return True
            if any(
                declares_nvfp4_checkpoint(snap, filename) for snap in _cached_snapshot_dirs(raw)
            ):
                return True
    except Exception:  # noqa: BLE001 - a probe that fails is "not known to be NVFP4"
        pass
    name = raw.rstrip("/\\").lower()
    return name.startswith("unsloth/") and name.endswith("-nvfp4")


# Legacy, read-only: matches only the torchao generation that wrote it.
FINGERPRINT_ALGO = "md5-packed-v1"
# Stored apart from modules: older loaders would refuse it as a v1 mismatch.
CANONICAL_FINGERPRINT_ALGO = "md5-canonical-v2"
CANONICAL_FINGERPRINT_KEY = "canonical_modules"

# Payload attributes per torchao class name, in hash order.
_FINGERPRINT_PAYLOAD: dict = {
    "NVFP4Tensor": ("qdata", "scale", "per_tensor_scale"),
    "Float8Tensor": ("qdata", "scale"),
    "Int8Tensor": (
        "qdata",
        "scale",
        "zero_point",
        "act_quant_scale",
        "act_quant_zero_point",
        "act_pre_scale",
    ),
    "MXTensor": ("qdata", "scale"),
    "LinearActivationQuantizedTensor": ("original_weight_tensor",),
    "AffineQuantizedTensor": ("tensor_impl",),
    "PlainAQTTensorImpl": ("int_data", "scale", "zero_point"),
    "HostedInt8Parts": ("qdata", "scale", "zero_point"),
}


def _packed_view(tensor: Any, torch: Any) -> Any:
    t = tensor.detach().contiguous()
    if t.dim() == 0:
        t = t.reshape(1)
    if t.dtype is not torch.uint8:
        t = t.view(torch.uint8)
    return memoryview(t.cpu().numpy().reshape(-1))


def _packed_bytes(tensor: Any, torch: Any) -> bytes:
    return _packed_view(tensor, torch).tobytes()


def _hash_packed_payload(tensor: Any, digest: Any, torch: Any) -> bool:
    names = _FINGERPRINT_PAYLOAD.get(type(tensor).__name__)
    if names is None:
        return False
    hashed = False
    for name in names:
        value = getattr(tensor, name, None)
        if value is None:
            continue
        digest.update(name.encode("utf-8"))
        if type(value).__name__ in _FINGERPRINT_PAYLOAD:
            if not _hash_packed_payload(value, digest, torch):
                return False
            hashed = True
            continue
        digest.update(_packed_view(value, torch))
        hashed = True
    return hashed


def packed_weight_fingerprint(state_dict: Any, *, select: Any = None) -> dict:
    import hashlib

    import torch

    def _digest(tensor: Any) -> Optional[str]:
        digest = hashlib.md5()
        if not _hash_packed_payload(tensor, digest, torch):
            return None
        return digest.hexdigest()

    modules, skipped = _digest_weights(state_dict, select, _digest)
    return {
        "algo": FINGERPRINT_ALGO,
        "count": len(modules),
        "modules": modules,
        "skipped": skipped,
    }


# torchao class name to (role, attr); "inner" unwraps.
_CANONICAL_PARTS: dict = {
    "LinearActivationQuantizedTensor": (("inner", "original_weight_tensor"),),
    "AffineQuantizedTensor": (("inner", "tensor_impl"),),
    "PlainAQTTensorImpl": (("q", "int_data"), ("scale", "scale"), ("zero_point", "zero_point")),
    "Int8Tensor": (
        ("q", "qdata"),
        ("scale", "scale"),
        ("zero_point", "zero_point"),
        ("act_quant_scale", "act_quant_scale"),
        ("act_quant_zero_point", "act_quant_zero_point"),
        ("act_pre_scale", "act_pre_scale"),
    ),
    "Float8Tensor": (("q", "qdata"), ("scale", "scale")),
    "NVFP4Tensor": (("q", "qdata"), ("scale", "scale"), ("per_tensor_scale", "per_tensor_scale")),
    "MXTensor": (("q", "qdata"), ("scale", "scale")),
    "HostedInt8Parts": (("q", "qdata"), ("scale", "scale"), ("zero_point", "zero_point")),
}


class HostedInt8Parts:
    __slots__ = ("qdata", "scale", "zero_point")

    def __init__(
        self,
        qdata: Any,
        scale: Any,
        zero_point: Any = None,
    ):
        self.qdata = qdata
        self.scale = scale
        self.zero_point = zero_point


_CANONICAL_ROLE_ORDER = (
    "q",
    "scale",
    "zero_point",
    "per_tensor_scale",
    "act_quant_scale",
    "act_quant_zero_point",
    "act_pre_scale",
)
_ZERO_POINT_ROLES = ("zero_point", "act_quant_zero_point")


def _canonical_parts(tensor: Any, depth: int = 0) -> Optional[dict]:
    spec = _CANONICAL_PARTS.get(type(tensor).__name__)
    if spec is None or depth > 4:
        return None
    parts: dict = {}
    for role, attr in spec:
        value = getattr(tensor, attr, None)
        if value is None:
            continue
        if role == "inner":
            inner = _canonical_parts(value, depth + 1)
            if inner is None:
                return None
            parts.update(inner)
        else:
            parts[role] = value
    return parts if "q" in parts else None


def _all_zero(value: Any, torch: Any) -> bool:
    try:
        return not bool(torch.any(value.detach() != 0))
    except Exception:  # noqa: BLE001 - unknown: hash it
        return False


def _canonical_parts_of(role: str, value: Any, torch: Any) -> tuple:
    t = value.detach()
    if role == "q":
        head = f"q:{str(t.dtype).replace('torch.', '')}:{tuple(t.shape)}".encode("utf-8")
        return head, _packed_view(t, torch)
    t = t.reshape(-1)
    if role in _ZERO_POINT_ROLES:
        t = t.to(torch.int64)
    elif t.is_floating_point() and t.dtype is not torch.float64:
        t = t.to(torch.float32)
    head = f"{role}:{str(t.dtype).replace('torch.', '')}:{t.numel()}".encode("utf-8")
    return head, _packed_view(t, torch)


def _canonical_bytes(role: str, value: Any, torch: Any) -> bytes:
    """q as stored; others flattened to float32 or int64, so bytes are stable across torchao versions."""
    head, payload = _canonical_parts_of(role, value, torch)
    return head + payload.tobytes()


def canonical_weight_digest(tensor: Any) -> Optional[str]:
    """An all-zero zero point hashes the same as none."""
    import hashlib

    import torch

    parts = _canonical_parts(tensor)
    if parts is None:
        return None
    digest = hashlib.md5()
    for role in _CANONICAL_ROLE_ORDER:
        value = parts.get(role)
        if value is None or (role in _ZERO_POINT_ROLES and _all_zero(value, torch)):
            continue
        head, payload = _canonical_parts_of(role, value, torch)
        digest.update(head)
        digest.update(payload)
    return digest.hexdigest()


FINGERPRINT_THREADS_ENV = "UNSLOTH_PREQUANT_FINGERPRINT_THREADS"
_FINGERPRINT_THREADS_DEFAULT = 8


def _fingerprint_threads() -> int:
    import os

    raw = str(os.environ.get(FINGERPRINT_THREADS_ENV, "")).strip()
    try:
        wanted = int(raw) if raw else _FINGERPRINT_THREADS_DEFAULT
    except ValueError:
        wanted = _FINGERPRINT_THREADS_DEFAULT
    return max(1, min(wanted, os.cpu_count() or 1))


def _digest_weights(state_dict: Any, select: Any, digest_of: Any) -> tuple:
    items = state_dict.items() if hasattr(state_dict, "items") else ()
    picked = [
        (key, tensor)
        for key, tensor in items
        if (key == "weight" or str(key).endswith(".weight"))
        and (select is None or select(str(key)))
    ]

    def _one(tensor: Any) -> Optional[str]:
        try:
            return digest_of(tensor)
        except Exception:  # noqa: BLE001 -- an unreadable payload is uncovered, never a raise
            return None

    tensors = [tensor for _key, tensor in picked]
    threads = min(_fingerprint_threads(), len(picked))
    if threads > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers = threads, thread_name_prefix = "prequant-fp") as pool:
            values = list(pool.map(_one, tensors))
    else:
        values = [_one(tensor) for tensor in tensors]
    modules: dict = {}
    skipped: list = []
    for (key, _tensor), value in zip(picked, values):
        if value is None:
            skipped.append(key)
        else:
            modules[key] = value
    return modules, skipped


def canonical_weight_fingerprint(state_dict: Any, *, select: Any = None) -> dict:
    modules, skipped = _digest_weights(state_dict, select, canonical_weight_digest)
    return {
        "algo": CANONICAL_FINGERPRINT_ALGO,
        "count": len(modules),
        CANONICAL_FINGERPRINT_KEY: modules,
        "skipped": skipped,
    }


_V1_INT8_PREFIXES = (
    ("original_weight_tensor", "tensor_impl", "int_data"),  # torchao <= 0.17
    ("qdata",),  # torchao >= 0.18 Int8Tensor
)


def _v1_cross_generation_match(
    tensor: Any,
    recorded: str,
    hint: Optional[list] = None,
) -> bool:
    """All layouts hash the full q and scale, so changed values still fail."""
    import hashlib

    import torch

    parts = _canonical_parts(tensor)
    if parts is None or set(parts) - {"q", "scale", "zero_point"} or "scale" not in parts:
        return False
    q, scale = parts["q"], parts["scale"].detach()
    if q.dtype is not torch.int8 or q.dim() != 2:
        return False
    zp = parts.get("zero_point")
    if zp is not None and not _all_zero(zp, torch):
        return False
    n = q.shape[0]
    scales = {"stored": scale}
    for dtype in (torch.float32, torch.bfloat16):
        if scale.dtype is not dtype:
            cast = scale.to(dtype)
            if torch.equal(cast.to(scale.dtype), scale):
                scales[str(dtype)] = cast
    zero_points = {"none": None, "int8_zeros": torch.zeros(n, 1, dtype = torch.int8)}
    if zp is not None:
        zero_points["stored"] = zp
    layouts = [
        (p, sk, zk) for p in range(len(_V1_INT8_PREFIXES)) for sk in scales for zk in zero_points
    ]
    if hint and hint[0] in layouts:
        layouts.remove(hint[0])
        layouts.insert(0, hint[0])
    q_bytes = _packed_bytes(q, torch)
    bases: dict = {}
    for layout in layouts:
        prefix, sk, zk = layout
        if prefix not in bases:
            base = hashlib.md5()
            for name in _V1_INT8_PREFIXES[prefix]:
                base.update(name.encode("utf-8"))
            base.update(q_bytes)
            bases[prefix] = base
        digest = bases[prefix].copy()
        digest.update(b"scale")
        digest.update(_packed_bytes(scales[sk], torch))
        z = zero_points[zk]
        if z is not None:
            digest.update(b"zero_point")
            digest.update(_packed_bytes(z, torch))
        if digest.hexdigest() == recorded:
            if hint is not None:
                hint[:] = [layout]
            return True
    return False


FINGERPRINT_MODE_ENV = "UNSLOTH_PREQUANT_FINGERPRINT"
FINGERPRINT_MODES = ("full", "sample", "off")
FINGERPRINT_SAMPLE_RATE = 8


def _fingerprint_mode() -> str:
    import os
    mode = (os.environ.get(FINGERPRINT_MODE_ENV) or "").strip().lower()
    return mode if mode in FINGERPRINT_MODES else "full"


def _fingerprint_sampled(fqn: str) -> bool:
    """Uses md5 because hash() is randomised per process."""
    import hashlib
    return hashlib.md5(fqn.encode("utf-8")).digest()[0] % FINGERPRINT_SAMPLE_RATE == 0


def _verified_marker(path: Any, expected: dict) -> Optional[tuple]:
    """None when the file cannot be identified; every load then checks in full."""
    import hashlib
    import json
    import os

    try:
        real = os.path.realpath(str(path))
        st = os.stat(real)
        from .diffusion_compile_cache import cache_root

        recorded = hashlib.md5(json.dumps(expected, sort_keys = True).encode("utf-8")).hexdigest()
        identity = {
            "path": real,
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "fingerprint": recorded,
        }
        name = hashlib.md5(real.encode("utf-8")).hexdigest() + ".json"
        return cache_root() / "prequant_verified" / name, identity
    except Exception:  # noqa: BLE001 -- unidentifiable: check in full
        return None


def _already_verified(marker: Optional[tuple]) -> bool:
    import json
    if marker is None:
        return False
    try:
        return json.loads(marker[0].read_text(encoding = "utf-8")) == marker[1]
    except Exception:  # noqa: BLE001 -- absent or unreadable marker: check in full
        return False


def _remember_verified(marker: Optional[tuple]) -> None:
    import json
    import os

    if marker is None:
        return
    try:
        marker[0].parent.mkdir(parents = True, exist_ok = True)
        tmp = marker[0].with_suffix(".tmp")
        tmp.write_text(json.dumps(marker[1], sort_keys = True), encoding = "utf-8")
        os.replace(tmp, marker[0])
    except Exception:  # noqa: BLE001 -- the next load just checks in full again
        pass


def _verify_packed_fingerprint(
    state_dict: Any,
    metadata: Any,
    *,
    logger: Any = None,
    path: Any = None,
) -> bool:
    """A mismatch refuses the file; a missing or uncomputable fingerprint passes."""
    block = (metadata or {}).get("fingerprint")
    block = block if isinstance(block, dict) else {}
    canonical = bool(block.get(CANONICAL_FINGERPRINT_KEY))
    expected = block.get(CANONICAL_FINGERPRINT_KEY) if canonical else block.get("modules")
    if not expected or not isinstance(expected, dict):
        return True
    mode = _fingerprint_mode()
    marker = _verified_marker(path, expected) if path is not None and mode == "full" else None
    if _already_verified(marker):
        if logger is not None:
            logger.info(
                "diffusion.prequant: fingerprint verified on an earlier load of this unchanged file (%d weights)",
                len(expected),
            )
        return True
    if mode == "off":
        if logger is not None:
            logger.debug(
                "diffusion.prequant: fingerprint check disabled (%s=off)", FINGERPRINT_MODE_ENV
            )
        return True
    try:
        select = _fingerprint_sampled if mode == "sample" else None
        if canonical:
            actual = (
                canonical_weight_fingerprint(state_dict, select = select).get(
                    CANONICAL_FINGERPRINT_KEY
                )
                or {}
            )
        else:
            actual = packed_weight_fingerprint(state_dict, select = select).get("modules") or {}
    except Exception as exc:  # noqa: BLE001 -- an uncomputable fingerprint checks nothing
        from .diffusion_native_hosted import raise_if_allocation_failure

        # Out of memory is not an uncomputable fingerprint: the load cannot proceed either.
        raise_if_allocation_failure(exc)
        _warn(logger, "fingerprint", exc)
        return True
    if not actual:
        _warn(
            logger,
            "fingerprint",
            RuntimeError(
                f"this build recognised none of the {len(expected)} quantized weights the "
                "checkpoint fingerprinted (a torchao payload rename?); loading it unverified"
            ),
        )
        return True
    checked = [k for k in expected if mode != "sample" or _fingerprint_sampled(k)]
    differing = sorted(k for k in checked if actual.get(k) != expected[k])
    reencoded = 0
    if differing and not canonical and hasattr(state_dict, "get"):
        still = []
        hint: list = []
        for key in differing:
            try:
                crossed = _v1_cross_generation_match(state_dict.get(key), expected[key], hint)
            except Exception:  # noqa: BLE001 -- not re-encodable: a real mismatch
                crossed = False
            if not crossed:
                still.append(key)
        reencoded = len(differing) - len(still)
        differing = still
    counted = mode != "sample" and len(actual) != len(expected)
    if not differing and not counted:
        if logger is not None:
            logger.info(
                "diffusion.prequant: fingerprint verified (%d of %d quantized weights, %s, %s%s)",
                len(checked),
                len(expected),
                mode,
                CANONICAL_FINGERPRINT_ALGO if canonical else FINGERPRINT_ALGO,
                f"; {reencoded} matched in another torchao generation's layout"
                if reencoded
                else "",
            )
        _remember_verified(marker)
        return True
    if logger is not None:
        logger.error(
            "diffusion.prequant: fingerprint MISMATCH (%d of %d checked weights differ, %d "
            "weights present vs %d recorded): %s. The checkpoint does not hold the bytes it was "
            "built with; falling back to the dense path",
            len(differing),
            len(checked),
            len(actual),
            len(expected),
            ", ".join(differing[:5]) or "counts only",
        )
    if path is not None:
        _DAMAGED_FILE.path = os.fspath(path)
    return False


# Per thread, so one load never shows another's refused file.
_DAMAGED_FILE = _threading.local()


def take_damaged_file_notice() -> Optional[str]:
    path, _DAMAGED_FILE.path = getattr(_DAMAGED_FILE, "path", None), None
    if path is None:
        return None
    *folders, name = os.path.normpath(path).split(os.sep)
    text = f"{name} is damaged, so the model was loaded without it."
    cached = [f[len("models--") :] for f in folders if f.startswith("models--")]
    if cached:
        repo = cached[-1].replace("--", "/", 1)
        text += f" To download it again, delete {repo} in the Model hub and load the model again."
    return text


HEADER_PROBE_ENV = "UNSLOTH_PREQUANT_HEADER_PROBE"
_HEADER_PROBE_TTL_S = 600.0
_HEADER_PROBE_MAX = 256
_HEADER_PROBE_MEMO: dict = {}
_HEADER_PROBE_SAID: dict = {}
_HEADER_PROBE_LOCK = _threading.Lock()


def _memo_get(key: Any, now: float) -> Any:
    """Caller holds the lock. "local" verdicts never expire: a changed file changes the key."""
    hit = _HEADER_PROBE_MEMO.pop(key, None)
    if hit is None:
        return None
    if key[0] != "local" and now - hit[0] >= _HEADER_PROBE_TTL_S:
        return None
    _HEADER_PROBE_MEMO[key] = hit
    return hit


def _memo_put(key: Any, value: Any, now: float) -> None:
    """Caller holds the lock."""
    _HEADER_PROBE_MEMO.pop(key, None)
    _HEADER_PROBE_MEMO[key] = value
    for old in [
        k
        for k, (at, _) in _HEADER_PROBE_MEMO.items()
        if k[0] != "local" and now - at >= _HEADER_PROBE_TTL_S
    ]:
        del _HEADER_PROBE_MEMO[old]
    while len(_HEADER_PROBE_MEMO) > _HEADER_PROBE_MAX:
        del _HEADER_PROBE_MEMO[next(iter(_HEADER_PROBE_MEMO))]


def _token_fingerprint(token: Optional[str]) -> str:
    """One-way tag, so memo keys never hold the secret."""
    if not token:
        return ""
    import hashlib

    return hashlib.sha256(str(token).encode("utf-8", "replace")).hexdigest()[:16]


def _said_first(said: Any) -> bool:
    """Caller holds the lock."""
    first = said not in _HEADER_PROBE_SAID
    _HEADER_PROBE_SAID.pop(said, None)
    _HEADER_PROBE_SAID[said] = True
    while len(_HEADER_PROBE_SAID) > _HEADER_PROBE_MAX:
        del _HEADER_PROBE_SAID[next(iter(_HEADER_PROBE_SAID))]
    return first


def _cached_snapshot_current(repo_id: str, local: str, token: Optional[str]) -> Optional[bool]:
    """None (unanswerable) keeps the cached verdict; an unrelated repo commit still matches by etag."""
    import os

    parts = os.path.normpath(local).split(os.sep)
    if len(parts) < 3 or parts[-3] != "snapshots":
        return None
    commit, name = parts[-2], parts[-1]
    blob = os.path.basename(os.path.realpath(local))
    from .prequant_header_probe import CACHED_TIMEOUT_SECONDS, hub_file_revision

    current = hub_file_revision(repo_id, name, token = token, timeout_seconds = CACHED_TIMEOUT_SECONDS)
    if current is None or current == "missing":
        return None if current is None else False
    etag, hub_commit = current
    if (etag and etag == blob) or (hub_commit and hub_commit == commit):
        return True
    if etag or hub_commit:
        return False
    return None


class _CollectWarnings:
    def __init__(self) -> None:
        self.lines: list = []

    def warning(self, fmt: str, *args: Any) -> None:
        self.lines.append(fmt % args if args else fmt)

    def info(self, *args: Any, **kwargs: Any) -> None:
        pass

    debug = info


def _probe_logger(logger: Any) -> Any:
    if logger is not None:
        return logger
    try:
        from loggers import get_logger
        return get_logger(__name__)
    except Exception:  # noqa: BLE001 - no Studio logger: the stdlib one
        import logging
        return logging.getLogger(__name__)


def hosted_prequant_refusal(
    source: Any,
    scheme: str,
    *,
    base: Optional[str] = None,
    min_features: Optional[int] = None,
    fast_accum: Optional[bool] = None,
    component: Optional[str] = None,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
    logger: Any = None,
) -> Optional[str]:
    """None means usable or unknown."""
    import os
    import time

    if (os.environ.get(HEADER_PROBE_ENV) or "").strip().lower() in ("0", "false", "no", "off"):
        return None
    if getattr(source, "kind", None) != "repo" or not scheme:
        return None
    saved_failure = getattr(_LAST_FAILURE, "text", None)
    try:
        names = [
            n
            for n in candidate_filenames_of(source)
            if restricted_prequant_load_supported(scheme, n)
        ]
        if not names:
            return None
        local = cached_checkpoint_path(source, cache_dir = cache_dir, names = names)
        # A scoped_local_files_only load is offline too: a cache miss must not query the Hub.
        offline = bool(
            local_files_only
            or _LOCAL_FILES_ONLY.get()
            or hub_offline()
            or getattr(source, "local_file", None)
        )
        if local is None and offline:
            return None
        request = (scheme, base or "", min_features, fast_accum, component or "")
        # An anonymous 401 must not stand in for the authenticated probe.
        auth = _token_fingerprint(hf_token)
        if local is not None:
            try:
                st = os.stat(local)
                key = (
                    "local" if offline else "cached",
                    os.path.realpath(local),
                    st.st_size,
                    st.st_mtime_ns,
                    request,
                    "" if offline else auth,
                )
            except OSError:
                return None
        else:
            key = ("hub", source.location, tuple(names), request, auth)
        now = time.monotonic()
        with _HEADER_PROBE_LOCK:
            hit = _memo_get(key, now)
        if hit is not None:
            return hit[1]

        from .prequant_header_probe import read_hub_checkpoint_header, read_local_checkpoint_header

        header, name = None, None
        # False when the Hub could not answer: not memoised, so the next probe retries.
        answered = True
        hub_names = names
        from .prequant_safetensors import is_safetensors_checkpoint

        # Only safetensors headers are read, so a cached pickle is not worth a HEAD.
        if local is not None and not offline and is_safetensors_checkpoint(local):
            if _cached_snapshot_current(source.location, local, hf_token) is False:
                cached_name = os.path.basename(local)
                at = names.index(cached_name) if cached_name in names else -1
                hub_names, local = (names[at:] if at >= 0 else [cached_name]), None
        if local is not None:
            header, name = read_local_checkpoint_header(local), os.path.basename(local)
        else:
            for candidate in hub_names:
                header, exists = read_hub_checkpoint_header(
                    source.location, candidate, token = hf_token
                )
                if _DOWNLOAD_FOLLOWS.get() and exists is None:
                    # Left unknown, the whole file is fetched first and refused after.
                    header, exists = read_hub_checkpoint_header(
                        source.location, candidate, token = hf_token, insist = True
                    )
                if exists is False:
                    continue
                answered = exists is not None
                name = candidate
                break
        reason = None
        if header is not None:
            collect = _CollectWarnings()
            try:
                if not isinstance(header["metadata"], dict):
                    raise ValueError("metadata is not a JSON object")
                ok = _validate_checkpoint(
                    {"format": header["format"], "metadata": header["metadata"]},
                    scheme,
                    base or "",
                    collect,
                    min_features = min_features,
                    fast_accum = fast_accum,
                    component = component,
                    metadata_only = True,
                )
            except Exception as exc:  # noqa: BLE001 - a PARSED header the loader cannot validate
                # The loader raises on it too, so this is a refusal, not "unknown".
                ok = False
                collect.lines.insert(
                    0, f"malformed checkpoint metadata ({type(exc).__name__}: {exc})"[:300]
                )
            if not ok:
                reason = (collect.lines[0] if collect.lines else "incompatible metadata").replace(
                    "diffusion.prequant: ", ""
                )
                said = (source.location, name, reason)
                with _HEADER_PROBE_LOCK:
                    first = _said_first(said)
                where = (
                    "cached file"
                    if local is not None
                    else f"{(header.get('size') or 0) / 1e9:.1f} GB file, not downloaded"
                )
                (_probe_logger(logger).warning if first else _probe_logger(logger).info)(
                    "diffusion.prequant: skipping hosted %s checkpoint %s/%s (%s; read %d header "
                    "bytes): %s; using the fallback path instead",
                    scheme,
                    source.location,
                    name,
                    where,
                    int(header.get("bytes_read") or 0),
                    reason,
                )
        with _HEADER_PROBE_LOCK:
            if answered:
                _memo_put(key, (now, reason), now)
        return reason
    except Exception:  # noqa: BLE001 - a probe that cannot answer leaves today's behaviour
        return None
    finally:
        _LAST_FAILURE.text = saved_failure


def _planning_min_features(min_features: Optional[int]) -> Optional[int]:
    if min_features is not None:
        return min_features
    try:
        from .diffusion_transformer_quant import DEFAULT_MIN_LINEAR_FEATURES
        return DEFAULT_MIN_LINEAR_FEATURES
    except Exception:  # noqa: BLE001 - no quant module: skip the check, as before
        return None


def usable_prequant_source(
    fam: Any,
    scheme: str,
    *,
    path_override: Optional[str] = None,
    base_repo: Optional[str] = None,
    local_files_only: bool = False,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    min_features: Optional[int] = None,
) -> Optional[PrequantSource]:
    """A local path counts only if the loader would accept it."""
    src = resolve_prequant_source(fam, scheme, path_override = path_override, base_repo = base_repo)
    if src is None:
        return None
    # Planners pass stand-ins; a missing attribute must not cause a dense fallback.
    candidates = (
        [src.location]
        if getattr(src, "kind", None) == "path"
        else list(candidate_filenames_of(src))
    ) or [None]
    readable = [n for n in candidates if restricted_prequant_load_supported(scheme, n)]
    if not readable:
        return None
    # Guessed safetensors names need a declaration or a cache hit: the repo may host only a .pt.
    from .prequant_safetensors import is_safetensors_checkpoint

    if src.kind == "repo" and all(is_safetensors_checkpoint(n) for n in readable):
        declared = set(getattr(src, "declared_filenames", ()) or ())
        if (
            not any(n in declared for n in readable)
            and cached_checkpoint_path(src, cache_dir = cache_dir, names = readable, online = False)
            is None
        ):
            return None
    if src.kind == "path":
        if not local_prequant_path_ready(src.location):
            return None
        if local_prequant_scheme(src.location) != scheme:
            return None
        if not _comfy_prequant_family(fam):
            # Outside the image denoiser loader, a ComfyUI-format file is refused at load.
            try:
                from .diffusion_comfy_quant import scan_comfy_quant

                from os.path import expanduser
                if scan_comfy_quant(expanduser(src.location)) is not None:
                    return None
            except Exception:  # noqa: BLE001 -- unreadable: the scheme check above already decided
                pass
    if (
        src.kind == "repo"
        and hosted_prequant_refusal(
            src,
            scheme,
            base = base_repo,
            min_features = _planning_min_features(min_features),
            hf_token = hf_token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
        )
        is not None
    ):
        return None
    return src


def _hosted_repo_on_disk(location: Optional[str], roots: Sequence[Optional[str]]) -> bool:
    if (os.environ.get(PREQUANT_MIRROR_ENV) or "").strip():
        return True
    if not location:
        return False
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name

    folder = repo_folder_name(repo_id = str(location), repo_type = "model")
    return any(
        os.path.isdir(os.path.join(root or constants.HF_HUB_CACHE, folder)) for root in roots
    )


def cached_prequant_stands_in(repo_id: str) -> bool:
    # Called from model-list scans: no probe may ask the Hub.
    local_only = _LOCAL_FILES_ONLY.set(True)
    try:
        from .diffusion_families import detect_family, family_prequant_repo
        from .diffusion_rocm_hosted_int8 import list_native_read_scope

        fam = detect_family(repo_id)
        live = next((root for root in _twin_cache_roots(None) if root), None)
        if fam is None:
            from .video_denoiser_prequant import cached_denoisers_stand_in
            return cached_denoisers_stand_in(repo_id, cache_dir = live)
        schemes = dict.fromkeys(
            [scheme for scheme, _repo in getattr(fam, "prequant_repos", ())]
            + [scheme for _base, scheme, _repo in getattr(fam, "prequant_variant_repos", ())]
        )
        for scheme in schemes:
            # Checked first: judging loadability imports torchao, taking seconds.
            if not _hosted_repo_on_disk(
                family_prequant_repo(fam, scheme, base_repo = repo_id), (live, None)
            ):
                continue
            with list_native_read_scope(fam, scheme):
                src = usable_prequant_source(
                    fam, scheme, base_repo = repo_id, local_files_only = True, cache_dir = live
                )
                # A declared name passes usable_prequant_source uncached, so prove the file is on disk.
                if (
                    src is not None
                    and src.kind == "repo"
                    and cached_checkpoint_path(
                        src, cache_dir = live, names = candidate_filenames_of(src), online = False
                    )
                ):
                    return True
    except Exception:  # noqa: BLE001 - a failed probe keeps the snapshot partial
        return False
    finally:
        _LOCAL_FILES_ONLY.reset(local_only)
    return False


def cached_hosted_files_are_the_model(repo_id: str, snapshot: Any) -> bool:
    """Whether a load by this name finds every weight on disk: the denoiser in its FP8 / INT8 repo, the rest there or
    in ``snapshot``."""
    if not cached_prequant_stands_in(repo_id):
        return False
    local_only = _LOCAL_FILES_ONLY.set(True)
    try:
        return _other_weights_cached(repo_id, snapshot)
    except Exception:  # noqa: BLE001 - a failed probe keeps the snapshot partial
        return False
    finally:
        _LOCAL_FILES_ONLY.reset(local_only)


_DENOISER_COMPONENTS = ("transformer", "transformer_2", "unet")


def _other_weights_cached(repo_id: str, snapshot: Any) -> bool:
    import json
    from pathlib import Path

    from .diffusion_families import detect_family
    from .diffusion_hidream import HIDREAM_LLAMA_REPO
    from .diffusion_hosted_vae import hosted_vae_enabled, hosted_vae_source
    from .diffusion_te_prequant import (
        _dense_component_cached,
        _local_te_path,
        hosted_text_encoder_cached,
    )
    from .media_locality import _component_present
    from .video_families import detect_video_family

    index = Path(snapshot) / "model_index.json"
    if not index.is_file():
        # Modular manifests name components in other repos: only the denoiser is judged.
        return True
    fam = detect_family(repo_id) or detect_video_family(repo_id)
    for name, entry in json.loads(index.read_text(encoding = "utf-8-sig")).items():
        if not isinstance(entry, list) or len(entry) != 2 or not entry[1]:
            continue
        if name in _DENOISER_COMPONENTS or not ("encoder" in name or "vae" in name):
            continue
        if _component_present(Path(snapshot) / name):
            continue
        if name == "vae":
            source = hosted_vae_source(fam, repo_id) if hosted_vae_enabled() else None
            if source is not None and _local_te_path(*source) is not None:
                continue
        elif hosted_text_encoder_cached(fam, repo_id, name):
            continue
        elif name == "text_encoder" and getattr(fam, "name", None) == "ltx-2.5":
            from .video_ltx25 import LTX25_TE_HOSTED_FILE, LTX25_TE_HOSTED_REPO
            if _local_te_path(LTX25_TE_HOSTED_REPO, LTX25_TE_HOSTED_FILE) is not None:
                continue
        if name == "text_encoder_4":
            # HiDream names it but takes it from the Llama repository.
            if not _dense_component_cached(HIDREAM_LLAMA_REPO, ""):
                return False
            continue
        if not _dense_component_cached(repo_id, name, twins = True):
            return False
    return True


def cached_checkpoint_path(
    source: Any,
    *,
    cache_dir: Optional[str] = None,
    names: Optional[Sequence[str]] = None,
    online: Optional[bool] = None,
) -> Optional[str]:
    roots = (cache_dir, None) if cache_dir else (None,)
    wanted = set(names) if names is not None else None

    def _readable(name: str) -> bool:
        try:
            return bool(restricted_prequant_load_supported(None, name))
        except Exception:  # noqa: BLE001 - a pure lookup that never raises, as documented above
            return True

    candidates = [
        n
        for n in candidate_filenames_of(source)
        if (wanted is None or n in wanted) and _readable(n)
    ]
    picked = getattr(source, "local_file", None)
    if picked:
        return picked if candidates and os.path.isfile(picked) else None
    location = getattr(source, "location", None)
    if getattr(source, "kind", None) == "repo":
        mirrored = _first_mirrored(location, candidates, _readable)
        if mirrored is not None:
            return mirrored
    hits: dict = {}

    def _hit(name: str) -> Optional[str]:
        if name not in hits:
            hits[name] = next(
                (
                    h
                    for h in (_cached_in_root(source, root, name) for root in roots)
                    if h is not None
                ),
                None,
            )
        return hits[name]

    ordered = prefer_cached_pickle_twins(
        location, candidates, readable = _readable, cache_dir = cache_dir, log = False
    )
    name = first_cached_as_resolved(
        location,
        ordered,
        is_cached = lambda n: _hit(n) is not None,
        online = online,
        cache_dir = cache_dir,
    )
    return _hit(name) if name else None


def _cached_in_root(
    source: Any,
    root: Optional[str],
    name: Optional[str] = None,
) -> Optional[str]:
    if source is None or getattr(source, "kind", None) != "repo":
        return None
    name = name or getattr(source, "filename", None)
    if not name:
        return None
    try:
        import os

        from huggingface_hub import try_to_load_from_cache
    except Exception:  # noqa: BLE001 - no cache API to ask: treat as not cached
        return None
    try:
        hit = try_to_load_from_cache(source.location, name, cache_dir = root)
    except Exception:  # noqa: BLE001 - a malformed cache entry is not a hit
        return None
    return hit if isinstance(hit, str) and os.path.isfile(hit) else None


def prequant_checkpoint_cached(
    source: Any,
    *,
    cache_dir: Optional[str] = None,
    online: Optional[bool] = None,
) -> bool:
    return cached_checkpoint_path(source, cache_dir = cache_dir, online = online) is not None


def _pin_kernel_preference(state_dict: Any, logger: Any = None) -> int:
    """Pins the plain-torch kernel: AUTO picks mslk, which lacks a fake impl; weights stay bit-identical."""
    try:
        from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
    except Exception:  # noqa: BLE001 -- enum moved or absent: leave the checkpoint as saved
        return 0
    pinned = 0
    for t in state_dict.values():
        if getattr(t, "kernel_preference", None) not in (None, KernelPreference.TORCH):
            try:
                t.kernel_preference = KernelPreference.TORCH
                pinned += 1
            except Exception:  # noqa: BLE001 -- frozen subclass: nothing else to try
                pass
    if pinned and logger is not None:
        logger.info("diffusion.prequant: pinned %d weights to the plain-torch fp8 kernel", pinned)
    return pinned


def _reports_rejected_cache_entry(fn: Any) -> Any:
    """A forced fp8 accumulate mismatch or a system-memory shortage must not flag the entry."""

    @functools.wraps(fn)
    def wrapper(transformer_cls: Any, base: str, source: Any, *args: Any, **kwargs: Any) -> Any:
        out = fn(transformer_cls, base, source, *args, **kwargs)
        if (
            out is None
            and getattr(source, "kind", None) == "path"
            and not _LAST_FAILURE.host_memory
        ):
            try:
                if not hosted_fast_accum_conflict(
                    str(kwargs.get("scheme") or ""), kwargs.get("fast_accum")
                ):
                    from .diffusion_prequant_cache import note_rejected
                    note_rejected(source.location, kwargs.get("logger"))
            except Exception:  # noqa: BLE001 - bookkeeping never changes the load's outcome
                pass
        return out

    return wrapper


def _engage_nvfp4_backend(
    transformer: Any,
    metadata: Any,
    device: Any,
    *,
    family: Optional[str] = None,
    base: Optional[str] = None,
    logger: Any = None,
) -> int:
    from .diffusion_nvfp4_linear import _baked_activation_scales, convert_nvfp4_backend
    from .diffusion_nvfp4_ops import select_nvfp4_backend

    if _baked_activation_scales(metadata) is None:
        # Only baked activation scales run on flashinfer; a runtime build has none.
        return 0
    converted = convert_nvfp4_backend(
        transformer, metadata, select_nvfp4_backend(device), logger = logger
    )
    if converted:
        try:
            from .diffusion_nvfp4_gate import warn_flashinfer_mismatch_once
            md = metadata if isinstance(metadata, dict) else {}
            # base can be an ungated mirror, so the checkpoint's own base goes first.
            for base_repo in dict.fromkeys(b for b in (md.get("base_model_id"), base) if b):
                if warn_flashinfer_mismatch_once(
                    family or md.get("family"), base_repo, logger, backend_active = True
                ):
                    break
        except Exception:  # noqa: BLE001 -- a warning, never a load error
            pass
    return converted


@_reports_rejected_cache_entry
def load_prequantized_transformer(
    transformer_cls: Any,
    base: str,
    source: PrequantSource,
    *,
    device: str,
    dtype: Any,
    hf_token: Optional[str] = None,
    scheme: str,
    min_features: Optional[int] = None,
    fast_accum: Optional[bool] = None,
    cache_dir: Optional[str] = None,
    prepare_model: Optional[Any] = None,
    config_subfolder: str = "transformer",
    component: Optional[str] = None,
    local_files_only: bool = False,
    logger: Any = None,
    placement_device: Optional[str] = None,
    family: Optional[str] = None,
    into: Optional[Any] = None,
    host_copy_follows: bool = False,
    cancel_event: Optional[Any] = None,
    on_host_memory_error: Optional[Any] = None,
) -> Optional[Any]:
    """Returns None on failure so the caller quantises dense. into, if given: a dense model with the same keys."""
    _LAST_FAILURE.text = None
    _LAST_FAILURE.host_memory = False
    _LAST_FAILURE.card_oom = False
    try:
        if source.kind == "path" and not _local_prequant_path_allowed(source.location):
            _warn(
                logger,
                f"{scheme}:path",
                RuntimeError(
                    "request-supplied local pre-quant path refused (loading arbitrary weights "
                    f"into the served model); set {ALLOW_LOCAL_PREQUANT_PATH_ENV} to an "
                    "allowlisted directory containing trusted checkpoints to permit it",
                ),
            )
            return None

        if source.kind == "repo":
            with download_follows():
                refusal = hosted_prequant_refusal(
                    source,
                    scheme,
                    base = base,
                    min_features = min_features,
                    fast_accum = fast_accum,
                    component = component,
                    hf_token = hf_token,
                    cache_dir = cache_dir,
                    local_files_only = local_files_only,
                    logger = logger,
                )
            if refusal is not None:
                _LAST_FAILURE.text = _ABS_PATH.sub("", f"ValueError: {refusal}")[:300]
                return None

        path = _resolve_checkpoint_path(
            source,
            hf_token,
            cache_dir,
            local_files_only = local_files_only,
            scheme = scheme,
            logger = logger,
            **({"cancel_event": cancel_event} if cancel_event is not None else {}),
        )
        if path is None:
            return None
        if source.kind == "path":
            # The manifest size check misses same-size corruption.
            from .diffusion_prequant_cache import path_in_cache, verify_entry
            if path_in_cache(path) and not verify_entry(path, logger):
                _LAST_FAILURE.text = (
                    "ValueError: local pre-quant cache entry failed its payload digest"
                )
                return None

        from .diffusion_comfy_quant import load_comfy_prequant, scan_comfy_quant

        comfy_scan = scan_comfy_quant(path)
        comfy_rotated = False
        if comfy_scan is not None:
            if into is not None:
                raise ValueError(
                    "a ComfyUI-format checkpoint cannot be loaded into an existing transformer"
                )
            if prepare_model is not None or (component and component != DEFAULT_PREQUANT_COMPONENT):
                raise ValueError(
                    "a ComfyUI-format checkpoint is only read as a whole denoiser, not as the "
                    f"{component or 'reshaped'} component"
                )
            transformer = load_comfy_prequant(
                transformer_cls,
                path,
                scheme = scheme,
                base = base,
                family = family,
                dtype = dtype,
                hf_token = hf_token,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
                fast_accum = fast_accum,
                min_features = min_features,
                config_subfolder = config_subfolder,
                logger = logger,
            )
            from .diffusion_convrot import declares_rotation, is_rotated_linear, warm_rotation_cache

            comfy_rotated = any(is_rotated_linear(m) for m in transformer.modules())
            metadata = {
                "family": family,
                "torch_dtype": str(dtype).replace("torch.", ""),
                "comfy_format": True,
            }
        else:
            ckpt = _read_prequant_for(
                path,
                placement_device or device,
                logger,
                host_copy_follows = host_copy_follows,
                scheme = scheme,
            )
            if not _validate_checkpoint(
                ckpt,
                scheme,
                base,
                logger,
                min_features = min_features,
                fast_accum = fast_accum,
                component = component,
            ):
                return None
            state_dict = ckpt["state_dict"]
            # The only check that reads the payload: corruption after the build passes the rest.
            if not _verify_packed_fingerprint(
                state_dict, ckpt.get("metadata") or {}, logger = logger, path = path
            ):
                return None
            _repair_legacy_checkpoint(ckpt, scheme, logger)
            _pin_kernel_preference(state_dict, logger)

            config = (
                None
                if into is not None
                else _load_transformer_config(
                    transformer_cls,
                    base,
                    hf_token,
                    cache_dir,
                    path,
                    config_subfolder,
                    local_files_only = local_files_only,
                )
            )
            from accelerate import init_empty_weights

            metadata = ckpt.get("metadata") or {}
            if into is not None:
                transformer = into
                _load_into_dense(transformer, state_dict, prepare_model)
            else:
                with init_empty_weights():
                    transformer = transformer_cls.from_config(config)
                if prepare_model is not None:
                    prepare_model(transformer, metadata)
                _prepare_outlier_buffers(transformer, state_dict)
                transformer.load_state_dict(state_dict, strict = True, assign = True)
            if into is None and _has_meta_tensors(transformer):
                # Non-persistent buffers stay on meta, so rebuild on CPU for real values.
                transformer = transformer_cls.from_config(config)
                # The rebuilt module needs prepare_model again or the state dict mismatches.
                if prepare_model is not None:
                    prepare_model(transformer, metadata)
                _prepare_outlier_buffers(transformer, state_dict)
                transformer.load_state_dict(state_dict, strict = True, assign = True)

            # Must follow load_state_dict and precede small-M padding, which reparents Linears.
            from .diffusion_convrot import (
                apply_activation_rotation,
                declares_rotation,
                warm_rotation_cache,
            )

            apply_activation_rotation(transformer, metadata, logger = logger)

            if scheme == "nvfp4":
                from .diffusion_nvfp4_act_quant import install_nvfp4_act_quant_patch
                install_nvfp4_act_quant_patch(logger)
                _engage_nvfp4_backend(
                    transformer,
                    metadata,
                    device,
                    family = family,
                    base = base,
                    logger = logger,
                )
            # assign=True shares the tensors: a live reference doubles the peak on unified memory.
            del state_dict
            del ckpt

        from .diffusion_fast_load import fast_upload

        with fast_upload([transformer], placement_device or device, logger = logger):
            transformer = transformer.to(placement_device or device)
        rotated_here = 0
        if comfy_scan is None and source.kind == "repo":
            from .diffusion_convrot_hosted import rotate_hosted_int8
            rotated_here = rotate_hosted_int8(
                transformer,
                scheme,
                family,
                metadata,
                device = device,
                host_copy_follows = host_copy_follows,
                logger = logger,
            )
        from .diffusion_int8_text_input import unpack_float_inputs

        unpack_float_inputs(transformer, scheme, family or metadata.get("family"), logger = logger)
        if declares_rotation(metadata) or comfy_rotated or rotated_here:
            try:
                import torch

                on = next(iter(transformer.parameters()), None)
                dtype = getattr(
                    torch, str(metadata.get("torch_dtype") or "bfloat16"), torch.bfloat16
                )
                # a host-placed module still computes on ``device``
                warm_rotation_cache(
                    transformer,
                    on.device if on is not None and placement_device is None else device,
                    dtype,
                )
            except Exception:  # noqa: BLE001
                pass
        # Without padding, quantised small-M linears raise in _int_mm.
        from .diffusion_transformer_quant import (
            apply_small_m_padding,
            apply_zero_row_guard,
            quantize_runtime_leftovers,
            quantize_streamed_weight_only,
            modulation_stays_in_file,
            MODULATION_IN_FILE_ATTR,
        )

        in_file = False
        try:
            in_file = modulation_stays_in_file(
                transformer,
                scheme,
                metadata.get("family") or family,
                metadata.get("exclude_name_tokens"),
                min_features = int(metadata.get("min_features") or min_features or 512),
                logger = logger,
            )
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - uncounted: the load goes on as before
            _warn(logger, f"{scheme}:RAM check", exc)
        # Must run before padding, which reparents Linears.
        try:
            quantize_runtime_leftovers(
                transformer,
                scheme,
                metadata.get("family") or family,
                metadata.get("exclude_name_tokens"),
                min_features = int(metadata.get("min_features") or min_features or 512),
                device = device,
                logger = logger,
            )
        except Exception as exc:  # noqa: BLE001 - optimisation only
            raise_if_load_stopped()
            _warn(logger, f"{scheme}:runtime leftovers", exc)
        if in_file:
            setattr(transformer, MODULATION_IN_FILE_ATTR, True)
            if logger is not None:
                logger.info(
                    "diffusion.prequant: the modulation layers stay in the file, RAM is short"
                )
        else:
            quantize_streamed_weight_only(
                transformer,
                scheme,
                metadata.get("family") or family,
                min_features = int(metadata.get("min_features") or min_features or 512),
                device = device,
                logger = logger,
            )

        apply_small_m_padding(transformer, scheme, metadata.get("family"), logger = logger)
        apply_zero_row_guard(transformer, scheme, metadata.get("family"), logger = logger)
        try:
            transformer.eval()
        except Exception:  # noqa: BLE001 - eval() is best-effort
            pass
        if scheme == "nvfp4":
            try:
                from .diffusion_nvfp4_linear import nvfp4_prewarm
                nvfp4_prewarm(transformer, (1,), logger = logger)
            except Exception as exc:  # noqa: BLE001 - an untuned layer still runs
                _warn(logger, f"{scheme}:prewarm", exc)
        try:
            transformer._unsloth_runtime_quant = scheme
        except Exception:  # noqa: BLE001 - marker is best-effort
            pass
        try:
            transformer._unsloth_prequant_path = path
        except Exception:  # noqa: BLE001 - marker is best-effort
            pass
        if logger is not None:
            logger.info(
                "diffusion.prequant: loaded %s checkpoint (%s) onto %s",
                scheme,
                source.kind,
                placement_device or device,
            )
        return transformer
    except PrequantIntoError:
        # Partly assigned: falling back would mix two builds.
        raise
    except Exception as exc:  # noqa: BLE001 - fall back to the dense-quantise path
        raise_if_load_stopped()
        if (cancel_event is not None and cancel_event.is_set()) or (
            isinstance(exc, RuntimeError) and str(exc) == "Cancelled"
        ):
            raise
        _warn(logger, f"{scheme}:{source.kind}", exc)
        from .diffusion_batched import is_host_memory_error, is_oom_error

        _LAST_FAILURE.host_memory = is_host_memory_error(exc)
        if on_host_memory_error is not None and _LAST_FAILURE.host_memory:
            short = on_host_memory_error(exc)
            if short is not None:
                raise short from exc
        _LAST_FAILURE.card_oom = not _LAST_FAILURE.host_memory and is_oom_error(exc)
        return None


def _entry_not_found_errors() -> tuple:
    """LocalEntryNotFoundError subclasses EntryNotFoundError, so catch it first."""
    try:
        from huggingface_hub.errors import EntryNotFoundError
    except Exception:  # noqa: BLE001 - older/newer hub layouts

        class EntryNotFoundError(Exception):  # type: ignore[no-redef]
            pass

    try:
        from huggingface_hub.errors import LocalEntryNotFoundError
    except Exception:  # noqa: BLE001

        class LocalEntryNotFoundError(EntryNotFoundError):  # type: ignore[no-redef]
            pass

    return EntryNotFoundError, LocalEntryNotFoundError


def _download_checkpoint_name(
    source: PrequantSource,
    name: str,
    hf_token: Optional[str],
    cache_dir: Optional[str],
    *,
    propagate_missing: bool,
    local_files_only: bool = False,
    cancel_event: Optional[Any] = None,
) -> str:
    """A remote 404 must propagate while another name is untried, or a stale other-root copy wins."""
    from huggingface_hub import hf_hub_download

    EntryNotFoundError, LocalEntryNotFoundError = _entry_not_found_errors()

    def _fetch(target_cache: Optional[str]) -> str:
        if cancel_event is not None:
            from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback
            return hf_hub_download_with_xet_fallback(
                source.location,
                name,
                hf_token,
                cache_dir = target_cache,
                cancel_event = cancel_event,
                # None means the other root's copy; without reuse it would re-download.
                reuse_other_cache_root = target_cache is None,
                local_files_only = local_files_only,
            )
        return hf_hub_download(
            repo_id = source.location,
            filename = name,
            token = hf_token,
            cache_dir = target_cache,
            local_files_only = local_files_only,
        )

    if cache_dir is not None and _cached_in_root(source, cache_dir, name) is None:
        elsewhere = _cached_in_root(source, None, name)
        if elsewhere is not None:
            try:
                return _fetch(None)
            except LocalEntryNotFoundError:
                return elsewhere
            except EntryNotFoundError:
                if not propagate_missing:
                    return elsewhere
                raise
            except Exception as exc:  # noqa: BLE001
                if (cancel_event is not None and cancel_event.is_set()) or (
                    isinstance(exc, RuntimeError) and str(exc) == "Cancelled"
                ):
                    raise
                return elsewhere
    from .hub_reachability import or_cached

    return or_cached(lambda: _fetch(cache_dir), lambda: _cached_in_root(source, cache_dir, name))


def _resolve_checkpoint_path(
    source: PrequantSource,
    hf_token: Optional[str],
    cache_dir: Optional[str] = None,
    *,
    local_files_only: bool = False,
    scheme: Optional[str] = None,
    logger: Any = None,
    cancel_event: Optional[Any] = None,
) -> Optional[str]:
    """Same scheme filter as the plan, else a two-container repo fetches both; local-only must not fetch."""
    if source.kind == "path":
        if nvfp4_pickle_name(scheme, source.location):
            raise ValueError(
                NVFP4_SAFETENSORS_ONLY_MESSAGE.format(what = "the local pre-quant override")
            )
        expanded = os.path.expanduser(source.location)
        return expanded if os.path.isfile(expanded) else None
    if source.kind == "repo":
        EntryNotFoundError, LocalEntryNotFoundError = _entry_not_found_errors()
        names = without_nvfp4_pickles(scheme, candidate_filenames_of(source))
        all_names = list(names)
        if scheme is not None:
            readable = [n for n in names if restricted_prequant_load_supported(scheme, n)]
            if not readable and _is_nvfp4_scheme(scheme) and names:
                raise ValueError(
                    f"the hosted nvfp4 checkpoint ({source.location}) cannot be read here: "
                    f"{_unreadable_why(scheme)}"
                )
            names = readable or names
        if not names:
            return None
        picked = getattr(source, "local_file", None)
        if picked:
            from .diffusion_own_files import own_file_on_disk
            return own_file_on_disk(picked)
        # Mirror first for every name, else an earlier name's Hub copy is downloaded.
        mirrored = _first_mirrored(
            source.location, names, lambda n: restricted_prequant_load_supported(scheme, n)
        )
        if mirrored is not None:
            return mirrored
        names = prefer_cached_pickle_twins(
            source.location,
            names,
            readable = lambda n: restricted_prequant_load_supported(scheme, n),
            cache_dir = cache_dir,
            logger = logger,
            roots = tuple(dict.fromkeys((cache_dir, None))),
        )
        for index, name in enumerate(names):
            last = index == len(names) - 1
            try:
                path = _download_checkpoint_name(
                    source,
                    name,
                    hf_token,
                    cache_dir,
                    propagate_missing = not last,
                    local_files_only = local_files_only,
                    **({"cancel_event": cancel_event} if cancel_event is not None else {}),
                )
                explain_container_choice(
                    source.location,
                    name,
                    all_names,
                    names,
                    readable = lambda n: restricted_prequant_load_supported(scheme, n),
                    logger = logger,
                )
                return path
            except LocalEntryNotFoundError:
                # Must precede its base class.
                if not local_files_only or last:
                    cached = (
                        None
                        if last
                        else cached_checkpoint_path(
                            source, cache_dir = cache_dir, names = names[index + 1 :], online = False
                        )
                    )
                    if cached is None:
                        raise
                    return cached
            except EntryNotFoundError:
                if last:
                    raise
    return None


def _config_cache_roots(checkpoint_path: str, cache_dir: Optional[str]) -> tuple:
    """The checkpoint's own root first: it may be the import-time root."""
    if cache_dir is None:
        return (None,)
    import os

    try:
        # normcase: Windows path case differences would reverse the order.
        root = os.path.normcase(os.path.realpath(cache_dir))
        real = os.path.normcase(os.path.realpath(checkpoint_path))
        under_live = real == root or real.startswith(root + os.sep)
    except Exception:  # noqa: BLE001 - an unresolvable path keeps today's order
        under_live = True
    return (cache_dir, None) if under_live else (None, cache_dir)


def _load_transformer_config(
    transformer_cls: Any,
    base: str,
    hf_token: Optional[str],
    cache_dir: Optional[str],
    checkpoint_path: str,
    subfolder: str = "transformer",
    *,
    local_files_only: bool = False,
) -> Any:
    last: Optional[BaseException] = None
    for root in _config_cache_roots(checkpoint_path, cache_dir):
        try:
            from .diffusion_families import pinned_revision_kwargs
            return transformer_cls.load_config(
                base,
                subfolder = subfolder,
                token = hf_token,
                cache_dir = root,
                local_files_only = local_files_only,
                **pinned_revision_kwargs(base),
            )
        except Exception as exc:  # noqa: BLE001 - try the other root before giving up
            last = exc
    raise last  # type: ignore[misc]


# By name: this check must not import torchao.
_FLOAT8_TENSOR_CLASS = "Float8Tensor"


def _fp8_activation_floor_present(
    state_dict: Any,
    logger: Any,
    *,
    warn: bool = True,
) -> bool:
    from .diffusion_transformer_quant import TQ_FP8
    try:
        items = state_dict.items() if hasattr(state_dict, "items") else ()
        for name, tensor in items:
            if type(tensor).__name__ != _FLOAT8_TENSOR_CLASS:
                continue
            kwargs = getattr(tensor, "act_quant_kwargs", None)
            if kwargs is None:
                continue
            if getattr(kwargs, "hp_value_lb", None):
                return True
            if not warn:
                return False
            _warn(
                logger,
                TQ_FP8,
                ValueError(
                    f"fp8 checkpoint has no activation scale floor on {name!r} "
                    "(built before activation_value_lb); a zero activation row renders black. "
                    "Rebuild it"
                ),
            )
            return False
    except Exception:  # noqa: BLE001 -- an unreadable state dict is the other checks' problem
        return True
    return True


def _fp8_kwargs_missing_floor(tensor: Any) -> Optional[Any]:
    if type(tensor).__name__ != _FLOAT8_TENSOR_CLASS:
        return None
    kwargs = getattr(tensor, "act_quant_kwargs", None)
    if kwargs is None or getattr(kwargs, "hp_value_lb", None):
        return None
    return kwargs


def _fp8_activation_floor_restorable(state_dict: Any) -> bool:
    """torchao's fp8 weight quantiser ignores hp_value_lb, so only the activation floor differs."""
    try:
        items = state_dict.items() if hasattr(state_dict, "items") else ()
        for _name, tensor in items:
            kwargs = _fp8_kwargs_missing_floor(tensor)
            if kwargs is None:
                continue
            if (
                not hasattr(kwargs, "hp_value_lb")
                or getattr(kwargs, "hp_value_ub", None) is not None
            ):
                return False
    except Exception:  # noqa: BLE001 -- cannot prove it: keep refusing
        return False
    return True


def _restore_fp8_activation_floor(state_dict: Any, logger: Any = None) -> int:
    """A pickle may share kwargs, so copy them per tensor."""
    import copy
    import dataclasses

    from .diffusion_transformer_quant import FP8_ACTIVATION_VALUE_LB

    restored = 0
    for _name, tensor in list(state_dict.items()):
        kwargs = _fp8_kwargs_missing_floor(tensor)
        if kwargs is None:
            continue
        if dataclasses.is_dataclass(kwargs) and not isinstance(kwargs, type):
            fixed = dataclasses.replace(kwargs, hp_value_lb = FP8_ACTIVATION_VALUE_LB)
        else:
            fixed = copy.copy(kwargs)
            fixed.hp_value_lb = FP8_ACTIVATION_VALUE_LB
        tensor.act_quant_kwargs = fixed
        restored += 1
    if restored and logger is not None:
        logger.info(
            "diffusion.prequant: restored the fp8 activation scale floor (%g) on %d weights built "
            "before activation_value_lb",
            FP8_ACTIVATION_VALUE_LB,
            restored,
        )
    return restored


def _repair_legacy_checkpoint(
    ckpt: Any,
    scheme: str,
    logger: Any = None,
) -> None:
    from .diffusion_nvfp4_policy import declares_policy
    from .diffusion_transformer_quant import TQ_FP8
    if scheme == TQ_FP8 or declares_policy(ckpt.get("metadata") or {}):
        _restore_fp8_activation_floor(ckpt["state_dict"], logger)


def _validate_activation_rotation(ckpt_format: Any, meta: Any, scheme: str, logger: Any) -> bool:
    """A rotation mismatch renders wrong pixels silently."""
    from .diffusion_convrot import declares_rotation, rotation_metadata_error

    rotated = declares_rotation(meta)
    tagged = ckpt_format == PREQUANT_FORMAT_ROTATED
    if rotated != tagged:
        _warn(
            logger,
            scheme,
            ValueError(
                f"checkpoint format {ckpt_format!r} and its activation rotation disagree "
                f"(declares a rotation: {rotated}); a rotated checkpoint must be tagged "
                f"{PREQUANT_FORMAT_ROTATED!r} so older builds refuse it instead of running it "
                "unrotated"
            ),
        )
        return False
    problem = rotation_metadata_error(meta)
    if problem:
        _warn(logger, scheme, ValueError(problem))
        return False
    return True


def _validate_policy(ckpt_format: Any, meta: Any, scheme: str, logger: Any) -> bool:
    from .diffusion_nvfp4_policy import (
        NVFP4_POLICY_KEY,
        declares_policy,
        policy_expected_counts,
        policy_metadata_error,
        resolve_policy,
    )
    from .diffusion_transformer_quant import TQ_NVFP4

    declared = declares_policy(meta)
    tagged = ckpt_format == PREQUANT_FORMAT_POLICY
    if declared != tagged:
        _warn(
            logger,
            scheme,
            ValueError(
                f"checkpoint format {ckpt_format!r} and its per-layer nvfp4 policy disagree "
                f"(declares a policy: {declared}); a policy checkpoint must be tagged "
                f"{PREQUANT_FORMAT_POLICY!r} so older builds refuse it instead of loading it as a "
                "whole-model artifact"
            ),
        )
        return False
    if not declared:
        return True
    problem = policy_metadata_error(meta)
    if problem:
        _warn(logger, scheme, ValueError(problem))
        return False
    block = meta.get(NVFP4_POLICY_KEY)
    if scheme != TQ_NVFP4:
        _warn(
            logger,
            scheme,
            ValueError(
                f"checkpoint declares the nvfp4 policy {block.get('policy_id')!r} but its scheme "
                f"is {scheme!r}"
            ),
        )
        return False
    policy = resolve_policy(meta.get("family"), meta.get("base_model_id"))
    if policy is None:
        _warn(
            logger,
            scheme,
            ValueError(
                f"checkpoint declares the nvfp4 policy {block.get('policy_id')!r} but this build "
                f"resolves none for family {meta.get('family')!r} on base "
                f"{meta.get('base_model_id')!r}"
            ),
        )
        return False
    declared_id = (block.get("policy_id"), int(block.get("policy_version")))
    expected_id = (policy.policy_id, int(policy.version))
    if declared_id != expected_id:
        _warn(
            logger,
            scheme,
            ValueError(
                f"checkpoint nvfp4 policy {declared_id!r} != the one this build resolves for "
                f"{meta.get('base_model_id')!r}, {expected_id!r}"
            ),
        )
        return False
    declared_counts = {str(key): int(value) for key, value in (block.get("counts") or {}).items()}
    expected_counts = policy_expected_counts(policy)
    if declared_counts != expected_counts:
        _warn(
            logger,
            scheme,
            ValueError(
                f"checkpoint nvfp4 policy {policy.policy_id!r} records {declared_counts!r}, this "
                f"build's table expects {expected_counts!r}"
            ),
        )
        return False
    return True


def hosted_fast_accum_conflict(scheme: str, fast_accum: Optional[bool]) -> bool:
    from .diffusion_transformer_quant import TQ_FP8, _resolve_fast_accum
    if fast_accum is None or scheme != TQ_FP8:
        return False
    return bool(fast_accum) != _resolve_fast_accum(None)


def _validate_checkpoint(
    ckpt: Any,
    scheme: str,
    base: str,
    logger: Any,
    min_features: Optional[int] = None,
    fast_accum: Optional[bool] = None,
    component: Optional[str] = None,
    metadata_only: bool = False,
) -> bool:
    if not isinstance(ckpt, dict) or ckpt.get("format") not in PREQUANT_FORMATS:
        _warn(logger, scheme, ValueError("unrecognised pre-quant checkpoint format"))
        return False
    if "state_dict" not in ckpt and not metadata_only:
        _warn(logger, scheme, ValueError("pre-quant checkpoint has no state_dict"))
        return False
    meta = ckpt.get("metadata") or {}
    if not _validate_activation_rotation(ckpt.get("format"), meta, scheme, logger):
        return False
    if not _validate_policy(ckpt.get("format"), meta, scheme, logger):
        return False
    if meta.get("scheme") != scheme:
        _warn(logger, scheme, ValueError(f"checkpoint scheme {meta.get('scheme')!r} != {scheme!r}"))
        return False
    from .diffusion_nvfp4_policy import declares_policy
    from .diffusion_transformer_quant import FP8_GRANULARITY, TQ_FP8

    holds_fp8 = scheme == TQ_FP8 or declares_policy(meta)
    if holds_fp8 and meta.get("fp8_granularity") != FP8_GRANULARITY:
        _warn(
            logger,
            scheme,
            ValueError(
                f"fp8 checkpoint granularity {meta.get('fp8_granularity')!r} != "
                f"{FP8_GRANULARITY!r} (stale per-tensor artifact); rebuild it"
            ),
        )
        return False
    # fp8 without the activation floor gives NaN on a zero row; checked on tensors because old metadata lacks it.
    if (
        holds_fp8
        and not metadata_only
        and not _fp8_activation_floor_present(ckpt.get("state_dict"), logger, warn = False)
    ):
        if not _fp8_activation_floor_restorable(ckpt.get("state_dict")):
            _fp8_activation_floor_present(ckpt.get("state_dict"), logger)
            return False
        if logger is not None:
            logger.info(
                "diffusion.prequant: fp8 checkpoint predates activation_value_lb; the runtime "
                "floor will be written into its weights"
            )
    ckpt_base = meta.get("base_model_id")
    if base:
        # Wrong-base keys can load strict=True, so a missing base_model_id is refused.
        if not ckpt_base:
            _warn(
                logger,
                scheme,
                ValueError(
                    f"checkpoint metadata missing base_model_id; refusing for base {base!r}"
                ),
            )
            return False
        if not _same_base_model(ckpt_base, base):
            _warn(logger, scheme, ValueError(f"checkpoint base {ckpt_base!r} != {base!r}"))
            return False
    if min_features is not None:
        ckpt_min = meta.get("min_features")
        if ckpt_min is not None and int(ckpt_min) != int(min_features):
            _warn(
                logger,
                scheme,
                ValueError(f"checkpoint min_features {ckpt_min!r} != runtime {min_features!r}"),
            )
            return False
    # A stale baked exclude set crashes denoising.
    ckpt_excludes = meta.get("exclude_name_tokens")
    if ckpt_excludes is not None:
        from .diffusion_transformer_quant import (
            exclude_tokens_for_scheme,
            fp8_accuracy_exclude_tokens,
        )

        expected = tuple(exclude_tokens_for_scheme(scheme, meta.get("family")))
        missing = (
            set(expected) - set(ckpt_excludes) if isinstance(ckpt_excludes, (list, tuple)) else None
        )
        if (
            missing
            and scheme == "fp8"
            and missing <= set(fp8_accuracy_exclude_tokens(meta.get("family")))
            and (_LOCAL_FILES_ONLY.get() or hub_offline())
        ):
            # Offline, the dense shards a re-quantise needs may be absent.
            if logger is not None:
                logger.warning(
                    "diffusion.prequant: fp8 checkpoint predates the fp8 keep-list %s; "
                    "using it offline (online loads quantise the dense weights instead)",
                    sorted(missing),
                )
        elif missing is None or missing:
            _warn(
                logger,
                scheme,
                ValueError(
                    "checkpoint built under an older exclusion list (missing "
                    f"{sorted(set(expected) - set(ckpt_excludes or ())) if isinstance(ckpt_excludes, (list, tuple)) else ckpt_excludes!r}"
                    f"): checkpoint exclude_name_tokens {ckpt_excludes!r} do not cover the runtime {expected!r}"
                ),
            )
            return False
    ckpt_weight_only = meta.get("weight_only_name_tokens")
    if ckpt_weight_only:
        from .diffusion_transformer_quant import streamed_weight_only_tokens_for_scheme
        allowed = set(streamed_weight_only_tokens_for_scheme(scheme, meta.get("family")))
        if not isinstance(ckpt_weight_only, (list, tuple)) or not set(ckpt_weight_only) <= allowed:
            _warn(
                logger,
                scheme,
                ValueError(
                    f"checkpoint stores {ckpt_weight_only!r} weight-only; this load keeps them dense"
                ),
            )
            return False
    ckpt_require_bf16 = meta.get("require_bf16")
    if ckpt_require_bf16 is not None:
        from .diffusion_transformer_quant import _REQUIRE_BF16_SCHEMES
        expected_require_bf16 = scheme in _REQUIRE_BF16_SCHEMES
        if bool(ckpt_require_bf16) != expected_require_bf16:
            _warn(
                logger,
                scheme,
                ValueError(
                    f"checkpoint require_bf16 {bool(ckpt_require_bf16)!r} != {expected_require_bf16!r}"
                ),
            )
            return False
    ckpt_divisible = meta.get("require_divisible")
    if ckpt_divisible is not None:
        from .diffusion_transformer_quant import divisible_for_scheme
        expected_divisible = divisible_for_scheme(scheme)
        if int(ckpt_divisible) != expected_divisible:
            _warn(
                logger,
                scheme,
                ValueError(
                    f"checkpoint require_divisible {ckpt_divisible!r} != {expected_divisible!r}"
                ),
            )
            return False
    elif logger is not None:
        logger.debug(
            "diffusion.prequant: checkpoint records no require_divisible (built before the "
            "field); accepting it for %s",
            scheme,
        )
    if component:
        ckpt_component = meta.get("component")
        if ckpt_component is not None and str(ckpt_component) != str(component):
            _warn(
                logger,
                scheme,
                ValueError(
                    f"checkpoint component {ckpt_component!r} != {component!r}; this is another "
                    "denoiser of the same family and would load clean and render wrong"
                ),
            )
            return False
        if ckpt_component is None and logger is not None:
            logger.debug(
                "diffusion.prequant: checkpoint records no component; accepting it for %r",
                component,
            )
    if fast_accum is not None:
        ckpt_fa = meta.get("fast_accum")
        if ckpt_fa is not None and bool(ckpt_fa) != bool(fast_accum):
            _warn(
                logger,
                scheme,
                ValueError(f"checkpoint fast_accum {ckpt_fa!r} != requested {bool(fast_accum)!r}"),
            )
            return False
    return True


_HUB_REPO_ID = _re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+")


def _same_base_model(a: str, b: str) -> bool:
    from .diffusion_families import _is_local_path, canonical_base, retired_full_copy_base

    def _canon(x: str) -> str:
        x = canonical_base(x)
        return (retired_full_copy_base(x) or x).replace("\\", "/").rstrip("/")

    def _hub(x: str) -> bool:
        return bool(_HUB_REPO_ID.fullmatch(x)) and not _is_local_path(x)

    a, b = _canon(a), _canon(b)
    if a.lower() == b.lower():
        return True
    if _hub(a) and _hub(b):
        return False
    return a.split("/")[-1].lower() == b.split("/")[-1].lower()


def _unhook_from_manager(
    manager: Any,
    module: Any,
    *,
    logger: Any = None,
    what: str,
) -> bool:
    hooks = list(getattr(manager, "model_hooks", None) or ())
    target = next((hook for hook in hooks if getattr(hook, "model", None) is module), None)
    if target is None:
        return False
    try:
        target.remove()
        # Unlist it too, else another pre_forward can evict it to CPU for good.
        for hook in hooks:
            others = getattr(getattr(hook, "hook", None), "other_hooks", None)
            if others:
                hook.hook.other_hooks = [item for item in others if item is not target]
        manager.model_hooks = [hook for hook in hooks if hook is not target]
        return True
    except Exception as exc:  # noqa: BLE001 -- the caller still places the module
        _warn(logger, what, exc)
        return False


def pin_prequantized_module(
    manager: Any,
    module: Any,
    device: Any,
    *,
    logger: Any = None,
    label: str = "pre-quantized denoiser",
) -> bool:
    """Auto-offload's mid-forward move breaks torchao storage aliasing."""
    pinned = _unhook_from_manager(manager, module, logger = logger, what = "pin:hook")
    module.to(device)
    if logger is not None:
        logger.info(
            "diffusion.prequant: %s pinned on %s (offload rotation: %s)",
            label,
            device,
            "removed" if pinned else "unchanged",
        )
    return pinned


def tensor_payload_bytes(tensor: Any) -> int:
    """torchao subclasses report their logical bf16 size, not the payload."""
    flatten = getattr(tensor, "__tensor_flatten__", None)
    if callable(flatten) and type(tensor).__name__ not in ("Tensor", "Parameter"):
        try:
            return sum(tensor_payload_bytes(getattr(tensor, name)) for name in flatten()[0])
        except Exception:  # noqa: BLE001 -- fall through to the logical size
            pass
    return int(tensor.numel()) * int(tensor.element_size())


def torchao_group_offload_supported() -> bool:
    """Group offload in older diffusers (< 0.40) half-moves torchao tensors via param.data."""
    try:
        from diffusers.hooks import apply_group_offloading  # noqa: F401
        from diffusers.hooks import group_offloading as go
    except Exception:  # noqa: BLE001 -- no group offloading at all
        return False
    from . import diffusion_go_compat as go_compat

    return go_compat.wrapper_swap_supported(go)


def _weights_pinnable(module: Any) -> bool:
    """torchao <= 0.17's v1 int8 class raises on is_pinned."""
    from itertools import chain

    seen: set = set()
    try:
        for tensor in chain(module.parameters(), module.buffers()):
            cls = type(tensor)
            if cls in seen:
                continue
            seen.add(cls)
            tensor.is_pinned()
    except Exception:  # noqa: BLE001 -- unimplemented for this subclass
        return False
    return True


def _evict_rotation_hook(manager: Any, device: Any) -> Any:
    """The manager evicts only inside a managed pre_forward, so this hook offloads rotating components."""
    import torch

    execution = torch.device(device)

    @torch.compiler.disable
    def _pre_forward(_module: Any, _args: Any) -> None:
        moved = False
        for hook in list(getattr(manager, "model_hooks", None) or ()):
            model = getattr(hook, "model", None)
            try:
                where = next(model.parameters()).device
            except Exception:  # noqa: BLE001 -- nothing to measure, nothing to move
                continue
            if where.type != execution.type:
                continue
            if execution.index is not None and where.index not in (None, execution.index):
                continue
            hook.offload()
            moved = True
        if moved and execution.type == "cuda":
            torch.cuda.empty_cache()

    return _pre_forward


def _move_groups_outside_inference_mode(module: Any) -> int:
    """torchao v1 int8 cannot be moved under inference_mode."""
    import torch

    seen: set[int] = set()
    for submodule in module.modules():
        hooks = getattr(getattr(submodule, "_diffusers_hook", None), "hooks", None) or {}
        for hook in list(hooks.values()):
            group = getattr(hook, "group", None)
            if group is None or id(group) in seen:
                continue
            seen.add(id(group))
            for name in ("onload_", "offload_"):
                move = getattr(group, name, None)
                if not callable(move):
                    continue

                def _outside(_move: Any = move) -> Any:
                    with torch.inference_mode(False), torch.no_grad():
                        return _move()

                setattr(group, name, torch.compiler.disable(_outside))
    return len(seen)


def stream_prequantized_module(
    manager: Any,
    module: Any,
    device: Any,
    *,
    logger: Any = None,
    label: str = "pre-quantized denoiser",
    defer_pin: bool = False,
) -> Optional[str]:
    """Streams via group offload; once unhooked, failure raises: a resident fallback would OOM each render."""
    if not torchao_group_offload_supported():
        return None
    import inspect

    import torch
    from diffusers.hooks import apply_group_offloading

    from .diffusion_memory import (
        DEFAULT_GROUP_BLOCKS,
        _remove_group_offload_hooks,
        _streamed_pin_plan,
        install_group_offload_buffer_restore,
        install_group_offload_hooks_eager,
    )

    onload = torch.device(device)
    if not _unhook_from_manager(manager, module, logger = logger, what = "stream:hook"):
        return None
    try:
        # assign=True leaves weights trainable, breaking group offload on Int8Tensor.
        module.requires_grad_(False)
        install_group_offload_buffer_restore()
        install_group_offload_hooks_eager()
        from .host_pinning import host_pinning_allowed

        pinning = host_pinning_allowed(onload)
        use_stream = onload.type == "cuda" and pinning and _weights_pinnable(module)
        if onload.type == "cuda" and pinning and not use_stream:
            # v1 int8 cannot be pinned, and sync copies are far slower.
            from .prequant_legacy_int8 import convert_legacy_int8_weights
            converted = convert_legacy_int8_weights(module)
            if converted:
                use_stream = _weights_pinnable(module)
                if logger is not None:
                    logger.info(
                        "diffusion.prequant: rebuilt %d v1 int8 weights as Int8Tensor for streaming",
                        converted,
                    )
        kwargs: dict[str, Any] = {
            "onload_device": onload,
            "offload_device": torch.device("cpu"),
            "offload_type": "block_level",
            "num_blocks_per_group": DEFAULT_GROUP_BLOCKS,
            "use_stream": use_stream,
        }
        params = inspect.signature(apply_group_offloading).parameters
        if use_stream:
            if "non_blocking" in params:
                kwargs["non_blocking"] = True
            if "record_stream" in params:
                kwargs["record_stream"] = True
            if "low_cpu_mem_usage" in params and defer_pin:
                kwargs["low_cpu_mem_usage"] = True
            elif "low_cpu_mem_usage" in params:
                from itertools import chain
                payload_mib = sum(
                    tensor_payload_bytes(t) for t in chain(module.parameters(), module.buffers())
                ) // (1024 * 1024)
                kwargs["low_cpu_mem_usage"] = not _streamed_pin_plan(
                    payload_mib, 0, logger, device = onload
                )[0]
        # Per-tensor pin_memory() rounds each weight to a power of two.
        from .diffusion_pinned_arena import pinned_arena_for_group_offload

        with pinned_arena_for_group_offload(
            enabled = None if use_stream and not kwargs.get("low_cpu_mem_usage") else False
        ) as arena:
            apply_group_offloading(module, **kwargs)
        if arena is not None and arena.payload_bytes:
            module._unsloth_pin_arena_bytes = (arena.payload_bytes, arena.reserved_bytes)
            if logger is not None:
                logger.info(
                    "diffusion.prequant: %s pinned once in %.2f GB of slabs (%.2f GB of weights)",
                    label,
                    arena.reserved_bytes / 1e9,
                    arena.payload_bytes / 1e9,
                )
        _move_groups_outside_inference_mode(module)
        module.register_forward_pre_hook(_evict_rotation_hook(manager, onload))
    except Exception as exc:
        _remove_group_offload_hooks(module)
        raise_if_load_stopped()
        raise RuntimeError(f"group offloading could not be set up for the {label}: {exc}") from exc
    mode = (
        ("stream_lazy" if kwargs.get("low_cpu_mem_usage") else "stream") if use_stream else "sync"
    )
    if logger is not None:
        logger.info(
            "diffusion.prequant: %s streamed block by block on %s (%s copies)",
            label,
            device,
            "overlapped" if use_stream else "synchronous",
        )
    return mode


class PrequantIntoError(RuntimeError):
    """The module is neither dense nor fully loaded."""


def _prepare_outlier_buffers(transformer: Any, state_dict: dict) -> int:
    from .diffusion_int8_gemv import prepare_outlier_buffers
    return prepare_outlier_buffers(transformer, state_dict)


def _load_into_dense(transformer: Any, state_dict: dict, prepare_model: Optional[Any]) -> None:
    """ValueError leaves the module untouched; PrequantIntoError leaves it partly assigned."""
    if prepare_model is not None:
        raise ValueError(
            "prepare_model reshapes a fresh skeleton; it cannot run on an existing transformer"
        )
    own = transformer.state_dict()
    from .diffusion_int8_gemv import OUTLIER_IDX, OUTLIER_WEIGHT

    outlier_keys = {
        k
        for k in state_dict
        if k.endswith((f".{OUTLIER_WEIGHT}", f".{OUTLIER_IDX}")) and k not in own
    }
    for name in outlier_keys:
        own[name] = state_dict[name]
    if set(own) != set(state_dict):
        missing = sorted(set(own) - set(state_dict))[:3]
        extra = sorted(set(state_dict) - set(own))[:3]
        raise ValueError(
            f"checkpoint keys differ from the transformer (missing {missing}, unexpected {extra})"
        )
    for name, tensor in state_dict.items():
        have = own[name]
        if tuple(getattr(have, "shape", ())) != tuple(getattr(tensor, "shape", ())):
            raise ValueError(
                f"checkpoint shape of {name} {tuple(tensor.shape)} != transformer {tuple(have.shape)}"
            )
    del own
    try:
        if outlier_keys:
            _prepare_outlier_buffers(transformer, state_dict)
        transformer.load_state_dict(state_dict, strict = True, assign = True)
    except Exception as exc:  # noqa: BLE001
        raise PrequantIntoError(f"{type(exc).__name__}: {exc}") from exc


def _has_meta_tensors(module: Any) -> bool:
    from itertools import chain
    try:
        return any(
            getattr(t, "is_meta", False) for t in chain(module.parameters(), module.buffers())
        )
    except Exception:  # noqa: BLE001
        return False


_LAST_FAILURE = _threading.local()
# Shorten absolute paths; no match after a word, ':' or '/', so URLs and repo ids survive.
_ABS_PATH = _re.compile(
    r"(?<![\w:/.])(?:[A-Za-z]:[\\/]|/)(?:[^\s'\"<>|:;,()\[\]\\/]+[\\/])+(?=[^\s\\/])"
)


def take_card_oom() -> bool:
    hit = bool(getattr(_LAST_FAILURE, "card_oom", False))
    _LAST_FAILURE.card_oom = False
    return hit


def _warn(logger: Any, what: str, exc: Exception) -> None:
    _LAST_FAILURE.text = _ABS_PATH.sub("", f"{type(exc).__name__}: {exc}")[:300]
    if logger is not None:
        logger.warning("diffusion.prequant: %s failed: %s", what, exc)


def last_prequant_failure() -> Optional[str]:
    text = getattr(_LAST_FAILURE, "text", None)
    _LAST_FAILURE.text = None
    return text


def _unreadable_why(scheme: str) -> str:
    try:
        import torch
        import torchao
        ao = getattr(torchao, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        return "torch or torchao is unavailable"
    if _is_nvfp4_scheme(scheme):
        return (
            f"torchao {ao} cannot rebuild an NVFP4 safetensors checkpoint (needs torchao >= 0.17 and the "
            "safetensors package); "
            "NVFP4 is never read from a .pt pickle"
        )
    if not _tuple_safe_globals_supported():
        return f"torch {torch.__version__} is older than 2.6"
    try:
        from core._torchao_stub import is_stubbed
        if is_stubbed("torchao"):
            return "torchao is not available on this platform"
    except Exception:  # noqa: BLE001
        pass
    missing = _SCHEME_REQUIRED_GLOBALS.get(scheme, frozenset()) - _RESOLVED_SAFE_GLOBALS
    if missing:
        return (
            f"torchao {ao} no longer ships {len(missing)} class(es) the checkpoint was saved with"
        )
    return f"torch {torch.__version__} / torchao {ao} cannot deserialize it"


def prequant_unreadable_reason(
    fam: Any,
    scheme: Optional[str],
    *,
    base_repo: Optional[str] = None,
    task: Optional[str] = None,
) -> Optional[str]:
    if not scheme:
        return None
    try:
        src = resolve_prequant_source(fam, scheme, base_repo = base_repo, task = task)
        if src is None or getattr(src, "kind", None) != "repo":
            return None
        from .prequant_safetensors import is_safetensors_checkpoint

        readable = [
            n for n in candidate_filenames_of(src) if restricted_prequant_load_supported(scheme, n)
        ]
        if readable and all(is_safetensors_checkpoint(n) for n in readable):
            declared = set(getattr(src, "declared_filenames", ()) or ())
            if (
                not declared.intersection(readable)
                and cached_checkpoint_path(src, names = readable, online = False) is None
            ):
                readable = []
        if readable:
            return None
        return (
            f"the hosted {scheme} checkpoint ({src.location}) cannot be read here: "
            f"{_unreadable_why(scheme)}"
        )
    except Exception:  # noqa: BLE001 - a status nicety must never break a load
        return None
