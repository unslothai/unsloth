# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Reads hosted int8 checkpoints as native Linears, since offload hooks cannot move torchao weights."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from .diffusion_load_stop import raise_if_load_stopped

NATIVE_HOSTED_ENV = "UNSLOTH_VIDEO_NATIVE_HOSTED"
_QDATA = "._weight_qdata"
_SCALE = "._weight_scale"
_ZERO_POINT = "._weight_zero_point"
# Int8Tensor payloads that would change the activation math: refused.
_ACT_PAYLOADS = (
    "._weight_act_quant_scale",
    "._weight_act_quant_zero_point",
    "._weight_act_pre_scale",
)


def native_hosted_enabled() -> bool:
    raw = (os.environ.get(NATIVE_HOSTED_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def native_hosted_family(fam: Any) -> bool:
    return bool(getattr(fam, "native_offload_from_hosted_int8", False)) and native_hosted_enabled()


def native_hosted_pickle(fam: Any) -> bool:
    """Whether fam's hosted int8 file is a torchao W8A8 pickle, which needs a real torchao to read."""
    return bool(getattr(fam, "native_offload_hosted_int8_pickle", False))


def _log(
    logger: Any,
    level: str,
    msg: str,
    tag: str = "video.native_hosted",
) -> None:
    if logger is not None:
        getattr(logger, level)("%s: %s", tag, msg)


def hosted_metadata(path: str) -> Optional[dict]:
    """``safe_open`` maps the whole file: raises when system memory cannot hold that."""
    try:
        from safetensors import safe_open
        with safe_open(str(path), framework = "pt") as handle:
            raw = (handle.metadata() or {}).get("unsloth_metadata")
        return json.loads(raw) if raw else None
    except Exception as exc:  # noqa: BLE001 - unreadable: not usable
        from .diffusion_batched import is_host_memory_error
        if is_host_memory_error(exc):
            raise
        return None


def metadata_refusal(
    meta: Any, spec: dict, *, family: Optional[str], component: str
) -> Optional[str]:
    """Why the hosted file is not the native build ``spec`` describes, or None."""
    from .diffusion_convrot import CONVROT_KIND, ROTATION_FQNS_KEY, ROTATION_GROUP_KEY, ROTATION_KEY

    if not isinstance(meta, dict):
        return "no unsloth metadata"
    if spec.get("scheme") != "int8" or not spec.get("act_int8"):
        return f"the native build is {spec.get('scheme')} (act_int8={spec.get('act_int8')}), not W8A8 int8"
    if meta.get("scheme") != "int8" or meta.get("quant_backend") != "torchao":
        return f"checkpoint scheme {meta.get('scheme')!r} / backend {meta.get('quant_backend')!r}"
    if family is not None and meta.get("family") != family:
        return f"checkpoint family {meta.get('family')!r}, not {family!r}"
    if (meta.get("component") or "transformer") != component:
        return f"checkpoint component {meta.get('component')!r}, not {component!r}"
    if str(meta.get("torch_dtype") or "bfloat16") != "bfloat16":
        return f"checkpoint dtype {meta.get('torch_dtype')!r}"
    if meta.get(ROTATION_KEY) != CONVROT_KIND:
        return f"activation rotation {meta.get(ROTATION_KEY)!r}"
    if int(meta.get(ROTATION_GROUP_KEY) or 0) != int(spec.get("rot_group") or 0):
        return f"rotation group {meta.get(ROTATION_GROUP_KEY)!r}, the native build uses {spec.get('rot_group')!r}"
    if not isinstance(meta.get(ROTATION_FQNS_KEY), (list, tuple)):
        return "no rotation fqns"
    if int(meta.get("min_features") or -1) != int(spec.get("min_features") or -2):
        return f"min_features {meta.get('min_features')!r}"
    excludes = meta.get("exclude_name_tokens")
    if not isinstance(excludes, (list, tuple)):
        return "no exclude tokens"
    if sorted(set(excludes) | {"lora_"}) != list(spec.get("exclude_name_tokens") or ()):
        return "its excluded layers differ from the native build's"
    return None


def load_native_from_hosted(
    path: str,
    transformer_cls: Any,
    config_source: str,
    *,
    spec: dict,
    family: Optional[str],
    component: str = "transformer",
    config_kwargs: Optional[dict] = None,
    base: Optional[str] = None,
    logger: Any = None,
    tag: str = "video.native_hosted",
    keep_fp32: bool = False,
    compute_dtype: Any = None,
) -> Any:
    """None means the caller falls back to the dense build; raises only a cancel or an allocation failure."""
    if not str(path).endswith(".safetensors"):
        return _load_native_from_pickle(
            path,
            transformer_cls,
            config_source,
            spec = spec,
            family = family,
            component = component,
            config_kwargs = config_kwargs,
            base = base,
            logger = logger,
            compute_dtype = compute_dtype,
        )
    try:
        import time

        import torch

        t0 = time.perf_counter()
        meta = hosted_metadata(path)
        problem = metadata_refusal(meta, spec, family = family, component = component)
        if not problem and base:
            # A fine-tune's shapes load the official codes strict=True, so refuse another base here.
            from .diffusion_prequant import _same_base_model
            ckpt_base = meta.get("base_model_id")
            if not ckpt_base or not _same_base_model(str(ckpt_base), str(base)):
                problem = f"checkpoint base {ckpt_base!r}, not {base!r}"
        if problem:
            _log(logger, "info", f"hosted int8 checkpoint not used ({problem})", tag = tag)
            return None
        from accelerate import init_empty_weights
        from safetensors.torch import load_file

        from .diffusion_convrot import ROTATION_FQNS_KEY
        from .diffusion_native_quant import native_linear_class
        from .diffusion_prequant import HostedInt8Parts, _verify_packed_fingerprint
        from .diffusion_transformer_quant import make_filter_fn

        config = transformer_cls.load_config(
            config_source, subfolder = component, **(config_kwargs or {})
        )
        with init_empty_weights(include_buffers = False):
            model = transformer_cls.from_config(config)
        group = int(spec["rot_group"])
        # Must match the runtime build's layer set.
        filter_fn = make_filter_fn(int(spec["min_features"]), tuple(spec["exclude_name_tokens"]))
        wanted = {name for name, mod in model.named_modules() if name and filter_fn(mod, name)}
        from .prequant_safetensors import UNSLOTH_ROOT_PREFIX

        state = load_file(str(path))
        # Root-level tensors are stored prefixed: the torchao unflatten splits keys on dots.
        for key in [k for k in state if k.startswith(UNSLOTH_ROOT_PREFIX)]:
            state[key[len(UNSLOTH_ROOT_PREFIX) :]] = state.pop(key)
        quantised = {key[: -len(_QDATA)] for key in state if key.endswith(_QDATA)}
        if quantised != wanted:
            _log(
                logger,
                "info",
                f"hosted int8 checkpoint not used ({len(quantised)} quantised layers, the native build makes "
                f"{len(wanted)}; e.g. {sorted(quantised ^ wanted)[:2]})",
                tag = tag,
            )
            return None
        if any(key.endswith(_ACT_PAYLOADS) for key in state):
            _log(
                logger,
                "info",
                "hosted int8 checkpoint not used (it carries static activation scales)",
                tag = tag,
            )
            return None
        modules = dict(model.named_modules())
        rotated = set(meta[ROTATION_FQNS_KEY])
        expect_rotated = {fqn for fqn in wanted if int(modules[fqn].in_features) % group == 0}
        if rotated != expect_rotated:
            _log(
                logger,
                "info",
                "hosted int8 checkpoint not used (its rotated layers differ from the native build's)",
                tag = tag,
            )
            return None
        parts: dict = {}
        for fqn in quantised:
            codes = state[fqn + _QDATA]
            scale = state[fqn + _SCALE]
            zero = state.get(fqn + _ZERO_POINT)
            lin = modules[fqn]
            shape = (int(lin.out_features), int(lin.in_features))
            if (
                codes.dtype != torch.int8
                or tuple(codes.shape) != shape
                or scale.numel() != shape[0]
                or not scale.is_floating_point()
                or (zero is not None and bool(torch.any(zero != 0)))
            ):
                _log(
                    logger,
                    "info",
                    f"hosted int8 checkpoint not used ({fqn}: unexpected payload layout)",
                    tag = tag,
                )
                return None
            parts[fqn + ".weight"] = HostedInt8Parts(codes, scale, zero)
        # Corruption after the build must not render.
        if not _verify_packed_fingerprint(parts, meta, logger = logger, path = path):
            return None
        del parts
        cls = native_linear_class()
        for fqn in sorted(quantised):
            lin = modules[fqn]
            parent_name, _, leaf = fqn.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            stand_in = torch.nn.Linear(
                int(lin.in_features),
                int(lin.out_features),
                bias = lin.bias is not None,
                device = "meta",
                dtype = compute_dtype or torch.bfloat16,
            )
            codes = state.pop(fqn + _QDATA)
            scale = state.pop(fqn + _SCALE).to(torch.float32).reshape(-1).contiguous()
            state.pop(fqn + _ZERO_POINT, None)
            setattr(
                parent,
                leaf,
                cls(
                    stand_in,
                    "int8",
                    act_int8 = True,
                    rot_group = group if fqn in rotated else 0,
                    codes = codes,
                    scale = scale,
                ),
            )
            state[fqn + ".weight_q"] = codes
            state[fqn + ".weight_scale"] = scale.view(torch.int32)
        from .prequant_safetensors import _unviewed

        # No-copy aliases: a view's base survives offload re-pointing ``.data`` and keeps the whole file mapped.
        state = {key: _unviewed(value) for key, value in state.items()}
        model.load_state_dict(state, strict = True, assign = True)
        del state
        if any(t.device.type == "meta" for t in (*model.parameters(), *model.buffers())):
            _log(logger, "warning", "hosted int8 checkpoint left meta tensors; not used", tag = tag)
            return None
        # ``keep_fp32``: float32 also where a bf16 from_pretrained keeps it (``_keep_in_fp32_modules``).
        kept = (
            set(getattr(transformer_cls, "_keep_in_fp32_modules", None) or ())
            if keep_fp32
            else set()
        )
        if any(
            p.dtype != torch.bfloat16
            and not (p.dtype == torch.float32 and kept & set(name.split(".")))
            for name, p in model.named_parameters()
            if p.is_floating_point()
        ):
            _log(
                logger, "info", "hosted int8 checkpoint not used (a non-bf16 dense tensor)", tag = tag
            )
            return None
        if compute_dtype is not None:
            _hold_in_compute_dtype(model, compute_dtype, kept)
        from .diffusion_int8_text_input import unpack_float_inputs

        unpack_float_inputs(model, "int8", family, logger = logger)
        model.eval()
        try:
            model._unsloth_runtime_quant = "int8"
            model._unsloth_runtime_quant_info = {
                "scheme": "int8",
                "native": True,
                "hosted_path": str(path),
            }
        except Exception:  # noqa: BLE001
            pass
        _log(
            logger,
            "info",
            f"read {len(quantised)} int8 ConvRot layers of {component} from the hosted checkpoint as native "
            f"Linears in {time.perf_counter() - t0:.1f} s (no dense shards, no runtime quantise)",
            tag = tag,
        )
        return model
    except Exception as exc:  # noqa: BLE001 - an unusable file falls back to the dense build
        raise_if_load_stopped()
        # Out of memory must surface: the dense load + quantise would need more.
        raise_if_allocation_failure(exc)
        _log(
            logger,
            "warning",
            f"hosted int8 read failed: {type(exc).__name__}: {str(exc)[:200]}",
            tag = tag,
        )
        return None


# PyTorch's CPU allocator raises a plain RuntimeError, not an OutOfMemory class.
_HOST_ALLOC_FAILURE = ("can't allocate memory", "cannot allocate memory", "defaultcpuallocator")


def is_allocation_failure(exc: BaseException) -> bool:
    """Whether ``exc`` or anything in its cause chain is a host or CUDA allocation failure."""
    from .diffusion_batched import is_host_memory_error, is_oom_error

    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, MemoryError) or getattr(cur, "errno", None) == 12:
            return True
        text = str(cur).lower()
        if any(marker in text for marker in _HOST_ALLOC_FAILURE):
            return True
        cur = cur.__cause__ or cur.__context__
    return is_oom_error(exc) or is_host_memory_error(exc)


def raise_if_allocation_failure(exc: BaseException) -> None:
    """Re-raise allocation failures: hosted readers must not fall back to a dense load, which needs more memory."""
    if is_allocation_failure(exc):
        raise exc


def _hold_in_compute_dtype(
    model: Any,
    compute_dtype: Any,
    kept: set,
    *,
    by_param: bool = False,
) -> None:
    """``by_param``: ``kept`` also matches parameter names, as diffusers does (Wan's ``scale_shift_table``)."""
    import torch
    for name, module in model.named_modules():
        keep = bool(kept & set(name.split("."))) if name else False
        want = torch.float32 if keep else compute_dtype
        for pname, param in list(module.named_parameters(recurse = False)):
            if by_param and not keep and pname in kept:
                if param.is_floating_point() and param.dtype != torch.float32:
                    setattr(
                        module,
                        pname,
                        torch.nn.Parameter(param.detach().to(torch.float32), requires_grad = False),
                    )
                continue
            if param.is_floating_point() and param.dtype != want:
                setattr(
                    module,
                    pname,
                    torch.nn.Parameter(param.detach().to(want), requires_grad = False),
                )
        for bname, buf in list(module.named_buffers(recurse = False)):
            if (
                buf is not None
                and buf.is_floating_point()
                and buf.dtype != want
                and bname != "rot_h"
                and bname not in getattr(module, "_non_persistent_buffers_set", ())
            ):
                module._buffers[bname] = buf.to(want)


_PICKLE_ACT_QUANT = "_int8_symm_per_token_reduced_range_quant"


def _is_zero(t: Any) -> bool:
    import torch
    return t is None or (type(t) is torch.Tensor and not bool(torch.any(t != 0)))


def int8_weight_parts(name: str, value: Any) -> Optional[tuple]:
    """(codes [n, k] int8, scale [n]) of a torchao W8A8 weight, None if plain; raises on other layouts."""
    import torch

    kind = type(value).__name__
    if type(value) in (torch.Tensor, torch.nn.Parameter):
        return None

    def bad(why: str) -> ValueError:
        return ValueError(f"hosted int8 weight {name!r} ({kind}): {why}")

    if kind == "Int8Tensor":
        qdata, scale = getattr(value, "qdata", None), getattr(value, "scale", None)
        if not _is_zero(getattr(value, "zero_point", None)):
            raise bad("asymmetric")
        if getattr(value, "act_quant_kwargs", None) is None:
            raise bad("weight-only (no activation quant)")
        granularity = getattr(value.act_quant_kwargs, "granularity", None)
        if type(granularity).__name__ != "PerRow":
            raise bad(f"activation granularity {granularity!r} is not per-token")
        for attr in ("act_quant_scale", "act_quant_zero_point", "act_pre_scale"):
            if getattr(value, attr, None) is not None:
                raise bad(f"{attr} is set")
        block = list(getattr(value, "block_size", ()) or ())
    elif kind == "LinearActivationQuantizedTensor":
        act = getattr(value, "input_quant_func", None)
        if getattr(act, "__name__", None) != _PICKLE_ACT_QUANT or getattr(
            value, "quant_kwargs", None
        ):
            raise bad("activation quant is not the per-token int8 one")
        aqt = getattr(value, "original_weight_tensor", None)
        impl = getattr(aqt, "tensor_impl", None)
        if type(getattr(impl, "_layout", None)).__name__ != "PlainLayout":
            raise bad("inner layout is not PlainLayout")
        qdata, scale = getattr(impl, "int_data", None), getattr(impl, "scale", None)
        if not _is_zero(getattr(impl, "zero_point", None)):
            raise bad("asymmetric")
        block = list(getattr(aqt, "block_size", ()) or ())
    else:
        raise bad("not an int8 W8A8 weight")
    if type(qdata) is not torch.Tensor or qdata.dtype != torch.int8 or qdata.dim() != 2:
        raise bad("codes are not a 2-D int8 tensor")
    n, k = qdata.shape
    if tuple(value.shape) != (n, k) or block != [1, k]:
        raise bad(f"block size {block} is not per-row for {(n, k)}")
    if type(scale) is not torch.Tensor or not scale.is_floating_point() or scale.numel() != n:
        raise bad("scale is not one float per output row")
    return qdata, scale.reshape(n)


def _load_native_from_pickle(
    path: str,
    transformer_cls: Any,
    config_source: str,
    *,
    spec: dict,
    family: Optional[str],
    component: str,
    config_kwargs: Optional[dict],
    base: Optional[str],
    logger: Any,
    compute_dtype: Any = None,
) -> Any:
    """Torchao W8A8 .pt reader: the resident torchao read's checks plus the runtime build's layer set; never raises."""
    try:
        import time

        import torch

        from core._torchao_stub import is_stubbed

        t0 = time.perf_counter()
        if spec.get("scheme") != "int8" or not spec.get("act_int8"):
            _log(
                logger,
                "info",
                "hosted int8 checkpoint not used (the native build is not W8A8 int8)",
            )
            return None
        if is_stubbed("torchao"):
            _log(
                logger,
                "info",
                "hosted int8 checkpoint not used (torchao is stubbed; the pickle needs it)",
            )
            return None
        from accelerate import init_empty_weights

        from . import diffusion_prequant as pq
        from .diffusion_convrot import declares_rotation
        from .diffusion_native_quant import native_linear_class
        from .diffusion_transformer_quant import make_filter_fn

        # mmap: a full read holds both experts as anonymous memory before offload pins its copies.
        ckpt = pq._read_prequant_for(str(path), "cpu", logger, host_copy_follows = True)
        if not pq._validate_checkpoint(
            ckpt,
            "int8",
            base,
            logger,
            min_features = int(spec["min_features"]),
            component = component,
        ):
            return None
        meta = ckpt.get("metadata") or {}
        if declares_rotation(meta):
            _log(
                logger,
                "info",
                "hosted int8 checkpoint not used (a rotated pickle is not read natively)",
            )
            return None
        if family is not None and meta.get("family") not in (None, family):
            _log(logger, "info", f"hosted int8 checkpoint not used (family {meta.get('family')!r})")
            return None
        state_dict = ckpt["state_dict"]
        if not pq._verify_packed_fingerprint(state_dict, meta, logger = logger, path = path):
            return None
        config = transformer_cls.load_config(
            config_source, subfolder = component, **(config_kwargs or {})
        )
        with init_empty_weights(include_buffers = False):
            model = transformer_cls.from_config(config)
        filter_fn = make_filter_fn(int(spec["min_features"]), tuple(spec["exclude_name_tokens"]))
        wanted = {name for name, mod in model.named_modules() if name and filter_fn(mod, name)}
        parts: dict = {}
        state: dict = {}
        for key, value in state_dict.items():
            got = int8_weight_parts(key, value)
            if got is None:
                state[key] = value
            elif key.endswith(".weight"):
                parts[key[: -len(".weight")]] = got
            else:
                raise ValueError(f"hosted int8 tensor {key!r} is not a Linear weight")
        if set(parts) != wanted:
            _log(
                logger,
                "info",
                f"hosted int8 checkpoint not used ({len(parts)} quantised layers, the native build makes "
                f"{len(wanted)}; e.g. {sorted(set(parts) ^ wanted)[:2]})",
            )
            return None
        del ckpt, state_dict
        modules = dict(model.named_modules())
        cls = native_linear_class()
        for fqn in sorted(parts):
            codes, scale = parts[fqn]
            lin = modules[fqn]
            if tuple(codes.shape) != (int(lin.out_features), int(lin.in_features)):
                _log(
                    logger,
                    "info",
                    f"hosted int8 checkpoint not used ({fqn}: shape {tuple(codes.shape)})",
                )
                return None
            parent_name, _, leaf = fqn.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            stand_in = torch.nn.Linear(
                int(lin.in_features),
                int(lin.out_features),
                bias = lin.bias is not None,
                device = "meta",
                dtype = compute_dtype or torch.bfloat16,
            )
            layer = cls(stand_in, "int8", act_int8 = True, rot_group = 0, codes = codes, scale = scale)
            setattr(parent, leaf, layer)
            state[fqn + ".weight_q"] = layer.weight_q
            state[fqn + ".weight_scale"] = layer.weight_scale
        model.load_state_dict(state, strict = True, assign = True)
        del state, parts
        if any(t.device.type == "meta" for t in (*model.parameters(), *model.buffers())):
            _log(logger, "warning", "hosted int8 checkpoint left meta tensors; not used")
            return None
        # The class's fp32 modules stay fp32; other non-bf16 is refused.
        keep_fp32 = set(getattr(transformer_cls, "_keep_in_fp32_modules", None) or ())
        stray = [
            name
            for name, p in model.named_parameters()
            if p.is_floating_point()
            and p.dtype != torch.bfloat16
            and not (p.dtype == torch.float32 and keep_fp32 & set(name.split(".")))
        ]
        if stray:
            _log(
                logger,
                "info",
                f"hosted int8 checkpoint not used (non-bf16 dense tensor {stray[0]})",
            )
            return None
        if compute_dtype is not None and compute_dtype != torch.bfloat16:
            _hold_in_compute_dtype(model, compute_dtype, keep_fp32, by_param = True)
        model.eval()
        try:
            model._unsloth_runtime_quant = "int8"
            model._unsloth_runtime_quant_info = {
                "scheme": "int8",
                "native": True,
                "hosted_path": str(path),
            }
        except Exception:  # noqa: BLE001
            pass
        _log(
            logger,
            "info",
            f"read {len(wanted)} int8 W8A8 layers of {component} from the hosted torchao checkpoint as native "
            f"Linears in {time.perf_counter() - t0:.1f} s (no dense shards, no runtime quantise)",
        )
        return model
    except Exception as exc:  # noqa: BLE001 - an unusable file falls back to the dense build
        raise_if_load_stopped()
        raise_if_allocation_failure(exc)
        _log(logger, "warning", f"hosted int8 read failed: {type(exc).__name__}: {str(exc)[:200]}")
        return None
