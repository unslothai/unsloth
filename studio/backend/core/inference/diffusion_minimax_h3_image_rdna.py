# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image int8 on ROCm RDNA: the hosted INT8-ConvRot DiT read as native W8A8 Linears on the RDNA Triton
kernels (``diffusion_native_w8a8_rdna``: one fused rotate + row quant, one int8 GEMM with both row scales in its
epilogue).

The torchao build of that file runs ``torch._int_mm`` per Linear on ROCm and needs a real torchao (Windows ROCm has
only Studio's stub). The file is read here with plain ``safetensors`` instead: each block Linear becomes a
``NativeWeightOnlyLinear`` over the stored codes and float32 row scales (no copy, nothing quantised at load), the
text-conditioning Linears are dequantised to bf16 as the torchao load does (``densify_conditioning_path``), and the
AdaLN curve form is installed by the same ``h3_image_prepare_prequant_model``.

gfx1151 (``ROCM_IMAGE_HOSTED_INT8_ARCHS``) and gfx1201 (``H3_IMAGE_RDNA_EXTRA_ARCHS``), bf16 only, resident and streamed
placements. gfx1200 (RX 9060 XT, 31 GB of RAM) gained under 15% and gfx1100 is not measured: both keep torchao / bf16.
Kill switches: ``UNSLOTH_H3_IMAGE_RDNA_W8A8=0`` (this route), ``UNSLOTH_H3_IMAGE_RDNA_GFX1201=0`` (gfx1151 only),
``UNSLOTH_H3_IMAGE_RDNA_STREAM=0`` (resident placements only), ``UNSLOTH_NATIVE_INT8_ACT=0``,
``UNSLOTH_NATIVE_INT8_RDNA_TRITON=0``, ``UNSLOTH_ROCM_IMAGE_HOSTED_INT8=0``, ``UNSLOTH_DIFFUSION_INT8_CONVROT=0``.
Torch-free at import."""

from __future__ import annotations

import contextlib
import os
import time
from typing import Any, Optional

H3_IMAGE_RDNA_ENV = "UNSLOTH_H3_IMAGE_RDNA_W8A8"
H3_IMAGE_RDNA_AUTO_ENV = "UNSLOTH_H3_IMAGE_RDNA_AUTO"
H3_IMAGE_RDNA_GFX1201_ENV = "UNSLOTH_H3_IMAGE_RDNA_GFX1201"
H3_IMAGE_RDNA_STREAM_ENV = "UNSLOTH_H3_IMAGE_RDNA_STREAM"
# gfx1201 (R9700 32 GB) has its own measured W8A8 tiles (diffusion_native_w8a8_rdna._ARCH_CFG). Off this route its int8
# DiT runs torchao's per-Linear torch._int_mm (2.93 s/step at 2048x2048 vs 1.40).
H3_IMAGE_RDNA_EXTRA_ARCHS = frozenset({"gfx1201"})

RDNA_H3_IMAGE_W8A8_REASON = "int8 W8A8 on the RDNA Triton kernels, read from the hosted INT8-ConvRot DiT (measured on gfx1151 and gfx1201)"
RDNA_H3_IMAGE_AUTO_REASON = (
    "auto: int8 W8A8 on the RDNA Triton kernels (faster than the bf16 DiT on gfx1151 and gfx1201)"
)
# Auto takes the route by default: on gfx1151 at 2048x2048 the bf16 DiT runs 8.3 s/step vs 6.6 on this route.
# Its LPIPS vs bf16 matches the NVIDIA int8 Auto. UNSLOTH_H3_IMAGE_RDNA_AUTO=0 opts out.
RDNA_H3_IMAGE_AUTO_MEASURED = True

_QDATA = "._weight_qdata"
_SCALE = "._weight_scale"
_ZERO_POINT = "._weight_zero_point"
_OFF = ("0", "off", "false", "no")
_ON = ("1", "on", "true", "yes")


def rdna_h3_image_enabled() -> bool:
    return (os.environ.get(H3_IMAGE_RDNA_ENV) or "").strip().lower() not in _OFF


def rdna_h3_image_auto_enabled() -> bool:
    raw = (os.environ.get(H3_IMAGE_RDNA_AUTO_ENV) or "").strip().lower()
    if raw in _OFF:
        return False
    if raw in _ON:
        return True
    return RDNA_H3_IMAGE_AUTO_MEASURED


def rdna_h3_image_stream_enabled() -> bool:
    """Whether a streamed or sequential placement may take the route (its Linears' buffers move with each block)."""
    return (os.environ.get(H3_IMAGE_RDNA_STREAM_ENV) or "").strip().lower() not in _OFF


def h3_image_rdna_archs() -> frozenset:
    """The gfx archs whose cards may read the hosted H3-Image DiT on the RDNA kernels."""
    from .diffusion_rocm_hosted_int8 import ROCM_IMAGE_HOSTED_INT8_ARCHS

    if (os.environ.get(H3_IMAGE_RDNA_GFX1201_ENV) or "").strip().lower() in _OFF:
        return ROCM_IMAGE_HOSTED_INT8_ARCHS
    return ROCM_IMAGE_HOSTED_INT8_ARCHS | H3_IMAGE_RDNA_EXTRA_ARCHS


def _switched_off() -> bool:
    return not rdna_h3_image_enabled() or rdna_shared_switched_off()


def rdna_shared_switched_off() -> bool:
    """The kill switches every hosted INT8-ConvRot read on the RDNA kernels obeys (H3-Image and H3 video), short of
    each route's own switch."""
    from .diffusion_native_quant import int8_act_disabled
    from .diffusion_native_w8a8_rdna import rdna_triton_disabled
    from .diffusion_rocm_hosted_int8 import rocm_image_hosted_int8_enabled
    from .diffusion_prequant import NATIVE_CONVROT_READ_ENV
    from .diffusion_transformer_quant import INT8_CONVROT_ENV

    if (os.environ.get(NATIVE_CONVROT_READ_ENV) or "").strip().lower() in _OFF:
        from core._torchao_stub import is_stubbed
        if is_stubbed("torchao"):
            return True
    return (
        int8_act_disabled()
        or rdna_triton_disabled()
        or not rocm_image_hosted_int8_enabled()
        or (os.environ.get(INT8_CONVROT_ENV) or "").strip().lower() in _OFF
    )


def rdna_h3_image_w8a8_reason(
    device: Any,
    dtype: Any = None,
    probe: bool = True,
) -> Optional[str]:
    """Why an int8 MiniMax-H3-Image DiT on ``device`` reads the hosted INT8-ConvRot file as native W8A8 Linears on the
    RDNA Triton kernels, else None: a ROCm card of a measured arch, bf16 compute, every kill switch on, and the
    kernels' own parity probe passed on that card (last: the only gate that touches the card). ``probe=False``
    (preflight, before eviction) skips the probe; the load probes again. Never raises."""
    try:
        if _switched_off():
            return None
    except Exception:  # noqa: BLE001 - unanswerable keeps the torchao / bf16 answer
        return None
    if not rdna_card_ready(device, dtype, probe = probe, archs = h3_image_rdna_archs()):
        return None
    return RDNA_H3_IMAGE_W8A8_REASON


def rdna_card_ready(
    device: Any,
    dtype: Any = None,
    probe: bool = True,
    archs: Optional[frozenset] = None,
) -> bool:
    """Whether ``device`` can run a hosted INT8-ConvRot DiT on the RDNA Triton kernels: a ROCm card of a measured arch
    (``archs``, default ``ROCM_IMAGE_HOSTED_INT8_ARCHS``), bf16 compute, and the kernels' own parity probe passed on that
    card (``probe=False`` skips the probe, the only gate that touches the card). Route kill switches are the caller's.
    Never raises."""
    try:
        import torch

        from .rocm_bf16 import _device_gfx_arch, is_rocm_torch

        if not is_rocm_torch(torch) or not torch.cuda.is_available():
            return False
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        if dtype is not None and dtype is not torch.bfloat16:
            return False
        from .diffusion_rocm_hosted_int8 import ROCM_IMAGE_HOSTED_INT8_ARCHS

        if _device_gfx_arch(torch, dev.index) not in (
            ROCM_IMAGE_HOSTED_INT8_ARCHS if archs is None else archs
        ):
            return False
        from . import diffusion_native_w8a8_rdna as rdna

        if probe and not rdna.prepare(dev):
            return False
        return True
    except Exception:  # noqa: BLE001 - unanswerable keeps the torchao / bf16 answer
        return False


def rdna_h3_image_auto_reason(
    device: Any,
    dtype: Any = None,
    probe: bool = True,
) -> Optional[str]:
    """Auto's int8 pick on a ROCm RDNA card when the measured route applies, else None (the fit-based pick stands).
    ``probe=False``: the download plan, before eviction (the load probes)."""
    if not rdna_h3_image_auto_enabled():
        return None
    if rdna_h3_image_w8a8_reason(device, dtype, probe = probe) is None:
        return None
    return RDNA_H3_IMAGE_AUTO_REASON


def _metadata_refusal(
    meta: Any,
    base: str,
    group: int,
    family: Optional[str] = None,
) -> Optional[str]:
    from .diffusion_convrot import (
        CONVROT_KIND,
        ROTATION_GROUP_KEY,
        ROTATION_KEY,
        rotation_metadata_error,
    )

    if family is None:
        from .diffusion_minimax_h3_image import H3_IMAGE_FAMILY_NAME as family

    if not isinstance(meta, dict):
        return "no unsloth metadata"
    if meta.get("family") != family:
        return f"checkpoint family {meta.get('family')!r}"
    if meta.get("scheme") != "int8" or meta.get("quant_backend") != "torchao":
        return f"checkpoint scheme {meta.get('scheme')!r} / backend {meta.get('quant_backend')!r}"
    if (meta.get("component") or "transformer") != "transformer":
        return f"checkpoint component {meta.get('component')!r}"
    if meta.get(ROTATION_KEY) != CONVROT_KIND:
        return f"activation rotation {meta.get(ROTATION_KEY)!r}"
    if int(meta.get(ROTATION_GROUP_KEY) or 0) != group:
        return f"rotation group {meta.get(ROTATION_GROUP_KEY)!r}, the RDNA kernels take {group}"
    rotation_problem = rotation_metadata_error(meta)
    if rotation_problem:
        return rotation_problem
    from .diffusion_prequant import _same_base_model

    ckpt_base = meta.get("base_model_id")
    if not ckpt_base or not _same_base_model(str(ckpt_base), str(base)):
        return f"checkpoint base {ckpt_base!r}, not {base!r}"
    return None


def _resolve_hosted_path(
    base: str,
    *,
    hf_token: Optional[str],
    cache_dir: Optional[str],
    local_files_only: bool,
    cancel_event: Optional[Any] = None,
    logger: Any,
) -> Optional[str]:
    from .diffusion_families import detect_family, family_prequant_filename, family_prequant_repo
    from .diffusion_minimax_h3_image import H3_IMAGE_FAMILY_NAME, hosted_prequant_available
    from .diffusion_prequant import PrequantSource, _resolve_checkpoint_path, native_convrot_read

    fam = detect_family(base) or detect_family("", override = H3_IMAGE_FAMILY_NAME)
    repo = family_prequant_repo(fam, "int8", base) if fam is not None else None
    filename = family_prequant_filename(fam, "int8") if fam is not None else None
    if not repo or not filename or not str(filename).lower().endswith("-convrot.safetensors"):
        return None
    if not hosted_prequant_available(
        repo,
        filename,
        hf_token = hf_token,
        cache_dir = cache_dir,
        local_files_only = local_files_only,
    ):
        return None
    source = PrequantSource(
        kind = "repo", location = repo, filename = filename, declared_filenames = (filename,)
    )
    # Windows ROCm: torchao is Studio's stub, and only this scope lets the resolver hand out a ConvRot file
    with native_convrot_read():
        path = _resolve_checkpoint_path(
            source,
            hf_token,
            cache_dir,
            local_files_only = local_files_only,
            scheme = "int8",
            logger = logger,
            **({"cancel_event": cancel_event} if cancel_event is not None else {}),
        )
    if path is None or not str(path).lower().endswith("-convrot.safetensors"):
        return None
    return str(path)


def load_h3_image_rdna_transformer(
    base: str,
    *,
    device: Any,
    hf_token: Optional[str],
    cache_dir: Optional[str],
    local_files_only: bool,
    keep_on_device: bool = True,
    cancel_event: Optional[Any] = None,
    lora_deltas: Optional[dict] = None,
    logger: Any = None,
) -> Optional[Any]:
    """The MiniMax-H3-Image DiT from the hosted INT8-ConvRot file, its block Linears native W8A8 probed for ``device``
    (placed on ``device`` when ``keep_on_device`` is True, else left on CPU for ``PLACE_STREAM`` / ``PLACE_SEQUENTIAL``),
    or None (the caller keeps its torchao / dense load). ``lora_deltas`` (``read_lora_deltas``) are merged into the
    codes. Raises only an allocation failure or a LoRA that does not fit the model."""
    from .diffusion_lora_quant_merge import LoraMergeError
    try:
        from accelerate import init_empty_weights

        from .diffusion_convrot import DEFAULT_CONVROT_GROUPSIZE
        from .diffusion_minimax_h3_image import (
            CONDITIONING_PREFIXES,
            QUANT_CONDITIONING_ENV,
            h3_image_prepare_prequant_model,
            native_config_transformer_class,
            native_lora_deltas,
        )
        from .diffusion_native_hosted import hosted_metadata
        from .diffusion_prequant import _load_transformer_config

        t0 = time.perf_counter()
        path = _resolve_hosted_path(
            base,
            hf_token = hf_token,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
            cancel_event = cancel_event,
            logger = logger,
        )
        if path is None:
            _log(logger, "info", "no hosted INT8-ConvRot DiT reachable")
            return None
        group = int(DEFAULT_CONVROT_GROUPSIZE)
        meta = hosted_metadata(path)
        problem = _metadata_refusal(meta, base, group)
        if problem:
            _log(logger, "info", f"hosted INT8-ConvRot DiT not used ({problem})")
            return None
        cls = native_config_transformer_class()
        config = _load_transformer_config(
            cls, base, hf_token, cache_dir, path, "transformer", local_files_only = local_files_only
        )
        with init_empty_weights(include_buffers = False):
            model = cls.from_config(config)
        h3_image_prepare_prequant_model(logger)(model, meta)
        if lora_deltas:
            try:
                lora_deltas = native_lora_deltas(
                    lora_deltas,
                    int(model.config.num_attention_heads),
                    int(model.config.attention_head_dim),
                )
            except ValueError as exc:
                raise LoraMergeError(str(exc)) from exc
        keep_conditioning_quant = os.environ.get(QUANT_CONDITIONING_ENV, "").strip() == "1"
        built = read_hosted_rdna_linears(
            model,
            path,
            meta,
            device = device,
            group = group,
            dense_prefixes = () if keep_conditioning_quant else CONDITIONING_PREFIXES,
            log = lambda level, message: _log(logger, level, message),
            logger = logger,
            share_upload = True,
            keep_on_device = keep_on_device,
            lora_deltas = lora_deltas,
        )
        if built is None:
            return None
        model, native_count, quantised_count = built
        _log(
            logger,
            "info",
            f"read the hosted INT8-ConvRot DiT as {native_count} native W8A8 Linears (RDNA Triton kernels) and "
            f"{quantised_count - native_count} dense conditioning Linears in {time.perf_counter() - t0:.1f} s",
        )
        return model
    except LoraMergeError:
        raise  # the released shards would refuse it too, after a 66 GB download
    except Exception as exc:  # noqa: BLE001 - an unusable file keeps the caller's load
        if (cancel_event is not None and cancel_event.is_set()) or (
            isinstance(exc, RuntimeError) and str(exc) == "Cancelled"
        ):
            raise
        from .diffusion_batched import raise_if_host_memory_error
        from .diffusion_native_hosted import raise_if_allocation_failure

        raise_if_host_memory_error(exc, "MiniMax-H3-Image", "denoiser")
        raise_if_allocation_failure(exc)
        _log(
            logger,
            "warning",
            f"hosted INT8-ConvRot native read failed: {type(exc).__name__}: {str(exc)[:200]}",
        )
        return None


def read_hosted_rdna_linears(
    model: Any,
    path: str,
    meta: dict,
    *,
    device: Any,
    group: int,
    dense_prefixes: tuple = (),
    log: Any,
    logger: Any = None,
    share_upload: bool = False,
    keep_on_device: bool = True,
    lora_deltas: Optional[dict] = None,
) -> Optional[tuple]:
    """Fill the empty (meta) ``model`` from the hosted INT8-ConvRot safetensors at ``path`` with plain ``safetensors``:
    each quantised Linear becomes a native W8A8 Linear over the stored codes and float32 row scales (no copy, nothing
    quantised at load), except those under ``dense_prefixes``, dequantised to bf16 (a rotated one keeps rotating its
    input, so the product is unchanged). Moved to ``device`` when ``keep_on_device`` is True, else kept on CPU with its
    native Linears probed for ``device`` so the DiT streamers move its buffers per block. Returns ``(model, native,
    quantised)``, or None with the reason passed to ``log(level, message)``. ``lora_deltas`` ({module: [(A, B, scale)]})
    are merged into the codes first. Shared by MiniMax-H3-Image and MiniMax-H3 video."""
    import torch
    from safetensors.torch import load_file

    from .diffusion_convrot import ROTATION_FQNS_KEY, _install_rotation
    from .diffusion_fast_load import fast_upload
    from .diffusion_native_quant import native_linear_class
    from .diffusion_prequant import HostedInt8Parts, _verify_packed_fingerprint
    from .prequant_safetensors import UNSLOTH_ROOT_PREFIX, _unviewed

    state = load_file(path)
    for key in [k for k in state if k.startswith(UNSLOTH_ROOT_PREFIX)]:
        state[key[len(UNSLOTH_ROOT_PREFIX) :]] = state.pop(key)
    quantised = sorted({key[: -len(_QDATA)] for key in state if key.endswith(_QDATA)})
    rotated = set(meta[ROTATION_FQNS_KEY])
    modules = dict(model.named_modules())
    parts: dict = {}
    for fqn in quantised:
        lin = modules.get(fqn)
        codes, scale = state[fqn + _QDATA], state[fqn + _SCALE]
        zero = state.get(fqn + _ZERO_POINT)
        if not isinstance(lin, torch.nn.Linear):
            log("info", f"hosted INT8-ConvRot DiT not used ({fqn} is not a Linear here)")
            return None
        shape = (int(lin.out_features), int(lin.in_features))
        if (
            codes.dtype != torch.int8
            or tuple(codes.shape) != shape
            or scale.numel() != shape[0]
            or not scale.is_floating_point()
            or (zero is not None and bool(torch.any(zero != 0)))
            or (fqn in rotated and shape[1] % group)
        ):
            log("info", f"hosted INT8-ConvRot DiT not used ({fqn}: unexpected payload layout)")
            return None
        parts[fqn + ".weight"] = HostedInt8Parts(codes, scale, zero)
    if not quantised or not rotated <= set(quantised):
        log("info", "hosted INT8-ConvRot DiT not used (rotated layers are not all quantised)")
        return None
    # The torchao load checks the same recorded digests: corruption after build must not render.
    if not _verify_packed_fingerprint(parts, meta, logger = logger, path = path):
        return None
    dev = torch.device(device)
    merged = 0
    if lora_deltas:
        from .diffusion_lora_quant_merge import merge_parts_
        merged = merge_parts_(
            parts, lora_deltas, dict.fromkeys(rotated, group), dev, dev if keep_on_device else "cpu"
        )
        for fqn in lora_deltas:
            part = parts[fqn + ".weight"]
            state[fqn + _QDATA], state[fqn + _SCALE] = part.qdata, part.scale
    del parts
    native = native_linear_class()
    dense_rotated: list = []
    native_count = 0
    for fqn in quantised:
        lin = modules[fqn]
        codes = state.pop(fqn + _QDATA)
        scale = state.pop(fqn + _SCALE).to(torch.float32).reshape(-1).contiguous()
        state.pop(fqn + _ZERO_POINT, None)
        if dense_prefixes and fqn.startswith(tuple(dense_prefixes)):
            # As ``densify_conditioning_path``: the prompt embeddings are never activation-quantised. A rotated
            # weight stays in the rotated basis and its Linear rotates the input, so the product is unchanged.
            state[fqn + ".weight"] = (codes.to(torch.float32) * scale[:, None]).to(torch.bfloat16)
            if fqn in rotated:
                dense_rotated.append(fqn)
            continue
        parent_name, _, leaf = fqn.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        stand_in = torch.nn.Linear(
            int(lin.in_features),
            int(lin.out_features),
            bias = lin.bias is not None,
            device = "meta",
            dtype = torch.bfloat16,
        )
        # The stand-in is meta, so the Linear probes the RDNA kernels on the current card: make that ``device``.
        with _on_card(torch, dev):
            linear = native(
                stand_in,
                "int8",
                act_int8 = True,
                rot_group = group if fqn in rotated else 0,
                codes = codes,
                scale = scale,
            )
        setattr(parent, leaf, linear)
        state[fqn + ".weight_q"] = codes
        state[fqn + ".weight_scale"] = scale.view(torch.int32)
        native_count += 1
    # No-copy aliases: a view's base would keep the whole file mapped.
    state = {key: _unviewed(value) for key, value in state.items()}
    model.load_state_dict(state, strict = True, assign = True)
    del state
    for fqn in dense_rotated:
        _install_rotation(model.get_submodule(fqn), group)
    if any(t.device.type == "meta" for t in (*model.parameters(), *model.buffers())):
        log("warning", "hosted INT8-ConvRot DiT left meta tensors; not used")
        return None
    if share_upload and dev.type != "cpu":
        from .diffusion_minimax_h3_image import _share_h3_image_mapped_weights
        _share_h3_image_mapped_weights([model], logger, label = "diffusion.h3_image_dit")
    if keep_on_device:
        with fast_upload([model], dev, logger = logger):
            model = model.to(dev)
    model.eval()
    try:
        model._unsloth_runtime_quant = "int8"
        model._unsloth_runtime_quant_info = {"scheme": "int8", "native": True, "rdna": True}
        model._unsloth_prequant_path = path
        model._unsloth_lora_merged_layers = merged
    except Exception:  # noqa: BLE001 - labels only
        pass
    return model, native_count, len(quantised)


def _on_card(torch: Any, dev: Any) -> Any:
    """``dev`` as the current card for a CUDA / ROCm target, else a no-op scope."""
    if dev.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.device(dev)
    return contextlib.nullcontext()


def rdna_native_qkv(transformer: Any) -> bool:
    """Whether any DiT block's Q / K / V are native W8A8 Linears on the RDNA kernels (the shared QKV quant serves)."""
    try:
        from .diffusion_int8_gemm import rdna_native_rotated
        for block in getattr(transformer, "transformer_blocks", None) or ():
            attn = getattr(block, "attn", None)
            if attn is not None and all(
                rdna_native_rotated(getattr(attn, n, None)) for n in ("to_q", "to_k", "to_v")
            ):
                return True
    except Exception:  # noqa: BLE001
        return False
    return False


def _log(logger: Any, level: str, message: str) -> None:
    if logger is not None:
        getattr(logger, level)("diffusion.minimax_h3_image.rdna: %s", message)
