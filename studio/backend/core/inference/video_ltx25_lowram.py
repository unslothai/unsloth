# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 on a GPU without native bfloat16 (T4, V100) whose host cannot hold the float32 load: the low-RAM route.

The load reads what a bfloat16 card reads (the hosted int8 DiT as native Linears, the bf16 companions, the hosted int8
Gemma 4 in the encoder worker) and runs it in float32: Linear weights stay at their stored bf16 and are cast as each
layer runs, everything else converts at load. ``UNSLOTH_DIFFUSION_SMALL_HOST=0`` keeps the float32 load (and its
refusal); ``=1`` takes the route on any fp16-only card. Must import nothing heavy at module level."""

from __future__ import annotations

import dataclasses
from typing import Any, Optional

# Video VAE, latent upsampler, audio VAE and vocoder widen to float32 (convs, no per-layer cast):
# anonymous memory; 6.34 GB Linear connectors stay bf16, mapped, read only while encoding.
_WIDENED_COMPANIONS_GB = 1.45 + 1.0 + 0.37
_CONNECTORS_GB = 6.34
# Host RAM beside the weights: two torch+CUDA processes, offload staging and page cache; calibrated
# on a Colab T4 High-RAM host at 42.8 GiB peak for 768x512x121, priced here at 42.7 GiB.
_RUNTIME_GB = 10.5
_FALLBACK_INT8_DIT_GB = 25.11
_TE_EMBED_BF16_GB = 262144 * 3840 * 2 / 1e9
# A GGUF DiT keeps its quantized blocks and dequantizes per layer (in float32 here); the route serves its companions.
_ROUTE_KINDS = ("pipeline", "gguf")
# Turing: the floor of the fp16-card int8 path (diffusion_transformer_quant._FP16_CARD_INT8_CAPS).
_MIN_CAPABILITY = (7, 5)


@dataclasses.dataclass(frozen = True)
class Ltx25LowRam:
    engaged: bool
    reason: str
    need_mib: int = 0
    total_mib: Optional[int] = None
    fp32_need_mib: int = 0
    refusal: Optional[str] = None


def lowram_ineligible(fam: Any, target: Any, *, model_kind: str) -> Optional[str]:
    """Why the route cannot serve this load whatever the host holds, else None; known before any download."""
    try:
        import torch

        from .diffusion_fp16_guard import fp16_promotes_to_fp32
        from .diffusion_small_host import small_host_disabled
        from .diffusion_transformer_quant import _capability, torch_is_rocm

        if getattr(fam, "name", None) != "ltx-2.5":
            return "not LTX-2.5"
        if model_kind not in _ROUTE_KINDS:
            return f"a {model_kind} load"
        if getattr(target, "device", None) != "cuda":
            return "not a CUDA load"
        if getattr(target, "dtype", None) is not torch.float16:
            return "the GPU runs bfloat16"
        if not fp16_promotes_to_fp32(fam):
            return "float16 is not promoted"
        if torch_is_rocm():
            return "ROCm (the hosted int8 DiT reads through the NVIDIA build)"
        cap = _capability(getattr(target, "ordinal", None))
        if cap is None or cap < _MIN_CAPABILITY:
            # The W8A8 GEMM (cuBLASLt ``torch._int_mm``) needs int8 tensor cores, as the fp16-card int8 path does.
            return f"compute capability {cap} has no int8 tensor cores (Turing or newer needed)"
        if small_host_disabled():
            return "UNSLOTH_DIFFUSION_SMALL_HOST=0"
        return None
    except Exception as exc:  # noqa: BLE001 -- unanswerable: the float32 load, as before
        return f"probe failed: {type(exc).__name__}"


def _te_embed_stays_mapped() -> bool:
    """Whether the float32 encoder keeps the bf16 input embedding mapped: Linux with the gather on (card assumed discrete)
    and the tied lm_head truncated away (a head still reading the table widens it)."""
    import sys

    from .diffusion_te_embed_host import enabled
    from .diffusion_te_truncate import truncate_enabled

    return sys.platform.startswith("linux") and enabled() and truncate_enabled()


def _int8_dit_gb(fam: Any) -> float:
    for scheme, gb in getattr(fam, "prequant_resident_gb_by_scheme", None) or ():
        if scheme == "int8":
            return float(gb)
    return _FALLBACK_INT8_DIT_GB


def lowram_need_gb(
    fam: Any,
    text_encoder_quant: Optional[str],
    base: Optional[str],
    *,
    hosted_dit: bool = True,
    dit_gb: Optional[float] = None,
) -> Optional[float]:
    """Host GB: anonymous memory (float32 conv companions, encoder's dense tensors, two processes'
    runtime) plus the larger of two mapped working sets (int8 DiT while denoising, or encoder
    int8 codes and connectors while encoding); an idle mapped set is paged out and re-read."""
    sizes = tuple(float(x) for x in (getattr(fam, "bf16_components_gb", None) or ()))
    if len(sizes) != 3:
        return None
    from .video_ltx25 import LTX25_TE_BF16_GB, LTX25_TE_INT8_GB, ltx25_te_host_gb

    te_gb = ltx25_te_host_gb(
        text_encoder_quant, base or getattr(fam, "base_repo", None), bf16_gb = sizes[1], scale = 2.0
    )
    if te_gb < sizes[1] * 2.0:
        # hosted int8 encoder: codes stay mapped, the dense tensors widen to float32
        dense = max(0.0, 2.0 * LTX25_TE_INT8_GB - LTX25_TE_BF16_GB)
        te_mapped, te_anon = LTX25_TE_INT8_GB - dense, dense * 2.0
        if _te_embed_stays_mapped():
            # the bf16 input embedding stays file-mapped, so its float32 copy (2x bf16 bytes) is not counted
            te_anon = max(0.0, te_anon - 2.0 * _TE_EMBED_BF16_GB)
    else:
        te_mapped, te_anon = 0.0, te_gb
    anon = _WIDENED_COMPANIONS_GB * 2.0 + te_anon + _RUNTIME_GB
    # the hosted int8 file, else the dense bf16 shards (explicit "none", LoRAs, the hosted read off)
    dit = dit_gb if dit_gb is not None else (_int8_dit_gb(fam) if hosted_dit else sizes[0])
    return anon + max(dit, te_mapped + _CONNECTORS_GB)


def fp32_need(
    fam: Any,
    text_encoder_quant: Optional[str],
    base: Optional[str],
    *,
    dit_gb: Optional[float] = None,
) -> Optional[tuple[int, float]]:
    """(MiB, encoder GB) of the float32 load: DiT and companions widened, plus the encoder worker at float32."""
    sizes = tuple(float(x) for x in (getattr(fam, "bf16_components_gb", None) or ()))
    if len(sizes) != 3:
        return None
    from .video_ltx25 import ltx25_te_host_gb

    te_gb = ltx25_te_host_gb(
        text_encoder_quant, base or getattr(fam, "base_repo", None), bf16_gb = sizes[1], scale = 2.0
    )
    dit = sizes[0] * 2.0 if dit_gb is None else dit_gb
    return int((dit + sizes[2] * 2.0 + te_gb) * 1e9 / 1048576), te_gb


def decide_lowram(
    fam: Any,
    target: Any,
    *,
    model_kind: str,
    text_encoder_quant: Optional[str] = None,
    base: Optional[str] = None,
    transformer_quant: Optional[str] = None,
    speed_mode: Optional[str] = None,
    loras_active: bool = False,
    resolve_te: bool = True,
) -> Ltx25LowRam:
    """Whether this LTX-2.5 load takes the low-RAM route, else a refusal; never raises. Prices the
    encoder (resolve_te; Speed off keeps dense) and the hosted int8 DiT where read."""
    skip = lowram_ineligible(fam, target, model_kind = model_kind)
    if skip:
        return Ltx25LowRam(False, skip)
    base = base or getattr(fam, "base_repo", None)
    try:
        from .diffusion_small_host import host_ram_check_disabled, host_ram_mib, small_host_forced
        from .video import _ltx25_lowram_hosted_dit, video_te_quant_request
        from .video_ltx25 import ltx25_resolve_te_request

        if resolve_te:
            text_encoder_quant = video_te_quant_request(
                fam, text_encoder_quant, base = base, speed_mode = speed_mode
            )[0]
            text_encoder_quant = ltx25_resolve_te_request(text_encoder_quant, base)
        # A GGUF DiT is the same mapped file on both loads (dequantized per layer): neither price counts it.
        gguf = model_kind == "gguf"
        gguf_dit = 0.0 if gguf else None
        hosted = not gguf and _ltx25_lowram_hosted_dit(
            fam,
            storage_target(target),
            transformer_quant = transformer_quant,
            loras_active = loras_active,
            base = base,
            speed_mode = speed_mode,
        )
        fp32 = fp32_need(fam, text_encoder_quant, base, dit_gb = gguf_dit)
        route_gb = lowram_need_gb(fam, text_encoder_quant, base, hosted_dit = hosted, dit_gb = gguf_dit)
        if fp32 is None or route_gb is None:
            return Ltx25LowRam(False, "no component sizes")
        need = int(route_gb * 1e9 / 1048576)
        total = host_ram_mib()[0]
        forced = small_host_forced()
        if not forced and (not total or fp32[0] <= int(total)):
            return Ltx25LowRam(
                False,
                "host RAM unreadable" if not total else "the float32 load fits host RAM",
                need,
                total,
                fp32[0],
            )
        # GGUF has no up-front refusal: the route only replaces a heavier float32 load, so it engages however short.
        if total and need > int(total) and not gguf and not host_ram_check_disabled():
            label = getattr(fam, "label", None) or "LTX-2.5"
            refusal = (
                f"Not enough system RAM to load this model: {label} on this GPU (no native bfloat16) needs about "
                f"{need / 1024:.1f} GB of host memory even on the low-memory route (float32 load: "
                f"{fp32[0] / 1024:.1f} GB), and {int(total) / 1024:.1f} GB is available. Load the {label} GGUF "
                f"build instead, use a bfloat16 GPU (NVIDIA Ampere or newer), or set "
                f"UNSLOTH_DIFFUSION_HOST_RAM_CHECK=0 to try anyway."
            )
            return Ltx25LowRam(
                False, "even the low-memory route does not fit", need, total, fp32[0], refusal
            )
        why = (
            "UNSLOTH_DIFFUSION_SMALL_HOST=1"
            if forced
            else f"float32 load needs ~{fp32[0]} MiB of host RAM, {total} MiB total"
        )
        return Ltx25LowRam(True, why, need, total, fp32[0])
    except Exception as exc:  # noqa: BLE001 -- unanswerable: the float32 load, as before
        return Ltx25LowRam(False, f"probe failed: {type(exc).__name__}")


def gguf_dit_dtype(kind: str, dtype: Any, engaged: bool) -> Any:
    """Dtype a GGUF DiT loads at: float32 on the route, as on the float32 load. Its F32 tensors (AdaLN tables, norms,
    biases) would otherwise round through bf16 and change the clip; the quantized blocks are not widened either way."""
    if engaged and kind == "gguf":
        import torch
        return torch.float32
    return dtype


def storage_target(target: Any) -> Any:
    """``target`` reading as a bfloat16 card: what the route plans and loads with (it computes in float32)."""
    import torch
    try:
        return dataclasses.replace(target, dtype = torch.bfloat16)
    except TypeError:
        import copy

        out = copy.copy(target)
        out.dtype = torch.bfloat16
        return out


def eager_target(target: Any) -> Any:
    """Real card with torch.compile off: casts are Python hooks and float32 compute is unmeasured
    under compile; flag keeps compile_eligible's fp16 decline true if family or card change."""
    try:
        return dataclasses.replace(target, supports_default_torch_compile = False)
    except TypeError:
        import copy

        out = copy.copy(target)
        out.supports_default_torch_compile = False
        return out


def compute_components(pipe: Any) -> list[tuple[str, Any]]:
    """(name, module) of every LTX-2.5 component this process runs (the encoder runs in its worker)."""
    import torch

    out = []
    for name in ("transformer", "connectors", "vae", "audio_vae", "vocoder"):
        mod = getattr(pipe, name, None)
        if isinstance(mod, torch.nn.Module):
            out.append((name, mod))
    upsampler = getattr(pipe, "_unsloth_ltx25_upsampler", None)
    if isinstance(upsampler, torch.nn.Module):
        out.append(("latent_upsampler", upsampler))
    return out


_CAST_HOOK = "layerwise_casting"
_WIDEN_SLICE_BYTES = 64 << 20


def _widened_on(card: Any, data: Any, dtype: Any) -> Any:
    """``data`` on ``card`` at ``dtype``, in slices: never whole on the card in both widths."""
    import torch

    if data.ndim < 2:
        return data.to(card).to(dtype)
    out = torch.empty(data.shape, dtype = dtype, device = card)
    rows = max(1, _WIDEN_SLICE_BYTES // max(1, data[0].numel() * data.element_size()))
    for at in range(0, data.shape[0], rows):
        out[at : at + rows].copy_(data[at : at + rows].to(card))
    return out


def _storage_cast_hook_class():
    """Diffusers hook: casts bf16 weights per call, restored even on error; mapping kept."""
    from diffusers.hooks.layerwise_casting import LayerwiseCastingHook

    class StorageCastHook(LayerwiseCastingHook):
        # set by ``widen_from_host_``: the call itself brings the weights over from host RAM
        card = None

        def initialize_hook(self, module: Any) -> Any:
            return module  # already at its storage dtype; no copy

        def deinitalize_hook(self, module: Any) -> Any:  # diffusers' spelling
            return module

        def pre_forward(self, module: Any, *args: Any, **kwargs: Any) -> Any:
            return args, kwargs

        def post_forward(self, module: Any, output: Any) -> Any:
            return output

        def new_forward(self, module: Any, *args: Any, **kwargs: Any) -> Any:
            stored = [
                (p, p.data)
                for p in module.parameters(recurse = False)
                if p.dtype == self.storage_dtype
                or (self.card is not None and p.device.type == "cpu")
            ]
            try:
                for p, data in stored:
                    if self.card is not None and data.device.type == "cpu":
                        p.data = _widened_on(self.card, data, self.compute_dtype)
                    else:
                        p.data = data.to(self.compute_dtype, non_blocking = self.non_blocking)
                return self.fn_ref.original_forward(*args, **kwargs)
            finally:
                for p, data in stored:
                    p.data = data

    return StorageCastHook


def upcast_compute_(pipe: Any, compute_dtype: Any) -> dict[str, int]:
    """Runs the bf16-stored pipeline in compute_dtype: Linear/conv weights stay bf16, cast per call;
    int8 codes never read; other bf16 tensors convert now; returns MiB left at bf16; eager as
    casts are Python hooks (compile_eligible declines fp16-incompatible families on fp16)."""
    import torch
    from diffusers.hooks import HookRegistry

    nn = torch.nn
    streamable = (
        nn.Linear,
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.ConvTranspose1d,
        nn.ConvTranspose2d,
        nn.ConvTranspose3d,
    )
    hook_cls = _storage_cast_hook_class()
    out: dict[str, int] = {}
    with torch.no_grad():
        for name, module in compute_components(pipe):
            kept = 0
            for sub in module.modules():
                # the type first: never touch ``weight`` on anything else
                if isinstance(sub, streamable):
                    own = [t for t in sub.parameters(recurse = False) if t.dtype == torch.bfloat16]
                    if any(t is sub._parameters.get("weight") for t in own):
                        kept += sum(t.numel() * t.element_size() for t in own)
                        registry = HookRegistry.check_if_exists_or_initialize(sub)
                        registry.register_hook(
                            hook_cls(torch.bfloat16, compute_dtype, False), _CAST_HOOK
                        )
                        continue
                for _, p in list(sub.named_parameters(recurse = False)):
                    if p.dtype == torch.bfloat16:
                        p.data = p.data.to(compute_dtype)
                for bname, b in list(sub.named_buffers(recurse = False)):
                    if b is not None and b.dtype == torch.bfloat16:
                        sub._buffers[bname] = b.to(compute_dtype)
            out[name] = kept // (1024 * 1024)
    return out


# "0" keeps the text connectors at float32 in host RAM.
CONNECTORS_BF16_ENV = "UNSLOTH_LTX2_CONNECTORS_BF16"
# "0" restores prior low-RAM / short-pin-budget connector placement without host-side widening.
LOWRAM_CONNECTORS_HOST_ENV = "UNSLOTH_LTX25_LOWRAM_CONNECTORS_HOST"


def lowram_connectors_host_enabled() -> bool:
    import os
    return (os.environ.get(LOWRAM_CONNECTORS_HOST_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def connectors_widen_from_host(module: Any) -> bool:
    """Whether ``module`` is an ``LTX2TextConnectors`` carrying bf16 CPU weights behind ``_CAST_HOOK``. Not with a LoRA
    baked in: merged weights are anonymous memory, 6 GB a short host only gets back by moving them to the card."""
    from .video_lora import LORAS_BAKED_ATTR

    if (
        not lowram_connectors_host_enabled()
        or type(module).__name__ != "LTX2TextConnectors"
        or getattr(module, LORAS_BAKED_ATTR, False)
    ):
        return False
    try:
        import torch
        for sub in module.modules():
            if not isinstance(sub, torch.nn.Linear):
                continue
            weight = sub._parameters.get("weight")
            registry = getattr(sub, "_diffusers_hook", None)
            if (
                weight is not None
                and weight.dtype == torch.bfloat16
                and weight.device.type == "cpu"
                and registry is not None
                and registry.get_hook(_CAST_HOOK) is not None
            ):
                return True
    except Exception:  # noqa: BLE001 -- unreadable module keeps default companion placement
        return False
    return False


def widened_layers(module: Any) -> list:
    """The layers ``widen_from_host_`` switched: each reads its weights from RAM or disk inside its own call."""
    if type(module).__name__ != "LTX2TextConnectors":
        return []
    out = []
    for sub in module.modules():
        registry = getattr(sub, "_diffusers_hook", None)
        hook = registry.get_hook(_CAST_HOOK) if registry is not None else None
        if getattr(hook, "card", None) is not None:
            out.append(sub)
    return out


def _exact_bf16(tensor: Any) -> Optional[Any]:
    """Float32 ``tensor`` as bfloat16, or None when a value would round (its low 16 bits are not zero)."""
    import sys

    import torch

    if sys.byteorder != "little" or not tensor.is_contiguous():
        return None
    halves = tensor.view(torch.int16).reshape(-1, 2)
    if bool(halves[:, 0].any()):
        return None
    return halves[:, 1].clone().view(torch.bfloat16).reshape(tensor.shape)


def keep_connectors_bf16_(pipe: Any) -> int:
    """Store the float32 load's text connectors at bf16 and widen each layer as it runs. Weights a LoRA changed stay
    float32. Returns the MiB kept at bf16."""
    import os

    import torch

    if (os.environ.get(CONNECTORS_BF16_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return 0
    connectors = getattr(pipe, "connectors", None)
    if type(connectors).__name__ != "LTX2TextConnectors":
        return 0
    from diffusers.hooks import HookRegistry

    from .diffusion_memory import CARD_BYTES_ATTR

    hook_cls = _storage_cast_hook_class()
    kept = 0
    layers = [
        (sub, sub._parameters.get("weight"))
        for sub in connectors.modules()
        if isinstance(sub, torch.nn.Linear)
    ]
    layers = [
        (sub, weight)
        for sub, weight in layers
        if type(weight) is torch.nn.Parameter
        and weight.dtype == torch.float32
        and weight.device.type == "cpu"
    ]
    # Smallest first: what they free covers the largest layer's second copy, so the load's RAM peak does not rise.
    layers.sort(key = lambda pair: pair[1].numel())
    with torch.no_grad():
        for sub, weight in layers:
            narrow = _exact_bf16(weight.data)
            if narrow is None:
                continue
            HookRegistry.check_if_exists_or_initialize(sub).register_hook(
                hook_cls(torch.bfloat16, torch.float32, False), _CAST_HOOK
            )
            weight.data = narrow
            setattr(weight, CARD_BYTES_ATTR, narrow.numel() * 4)
            kept += narrow.numel() * 2
    return kept // (1024 * 1024)


def widen_from_host_(pipe: Any, *, unpinned_only: bool = False) -> int:
    """After placement: group-offloaded bf16 connector layers stay in RAM and their call widens them on the card. The
    stock offload holds a layer there in both widths and, unpinned, copies it back into new RAM. ``unpinned_only`` leaves
    page-locked layers (a copy stream) as placed. Returns the count."""
    import torch

    from .diffusion_memory import _BG_PIN_ATTR, _offload_groups

    connectors = getattr(pipe, "connectors", None)
    if type(connectors).__name__ != "LTX2TextConnectors":
        return 0
    done = 0
    for group in _offload_groups(connectors):
        modules = list(getattr(group, "modules", None) or ())
        weight = getattr(modules[0], "weight", None) if len(modules) == 1 else None
        if (
            weight is None
            or weight.dtype != torch.bfloat16
            or weight.device.type != "cpu"
            or getattr(group, "offload_to_disk_path", None)
            or (unpinned_only and getattr(group, "stream", None) is not None)
        ):
            continue
        hook = modules[0]._diffusers_hook.get_hook(_CAST_HOOK)
        if hook is None:
            continue

        def onload_(
            *args: Any,
            _group: Any = group,
            _stream: Any = getattr(group, "stream", None),
            **kwargs: Any,
        ) -> None:
            pinner = getattr(_group, _BG_PIN_ATTR, None)
            if pinner is not None:
                pinner.wait(_group)
            # the layer before relies on this wait for its own copy
            if _stream is not None:
                _stream.synchronize()

        def offload_(*args: Any, **kwargs: Any) -> None:
            return None

        hook.card = group.onload_device
        group.onload_, group.offload_ = onload_, offload_
        done += 1
    return done
