# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LlamaCppBackend: KV cache VRAM estimation."""

import math

from typing import (
    Callable,
    Iterable,
    Mapping,
    Optional,
)
from core.inference.llama_server_args import (
    ctx_checkpoints_within_host_budget,
    parse_ctx_checkpoints_override,
)

import os
import re
from typing import Any, Sequence
from .binary_runtime import (
    _ggml_cuda_toolkit,
    _llama_lib_dir,
)
from .draft_args import (
    _INKLING2_BANDED_BACKENDS,
    _llama_lib_reuses_pageable_moe_cache,
)
from .hf_offline import (
    _GGUF_MAX_LAYERS,
)
from .launch_flags import (
    _DEFAULT_LLAMA_N_UBATCH,
    _INKLING2_ARCHS,
    _LOOP_VISIT_ARCHS,
    _SSM_EVERY_LAYER_ARCHS,
    _SSM_FFN_FREE_LAYER_ARCHS,
    _TARGET_KV_EXCLUDES_NEXTN_ARCHS,
    _env_ctx_checkpoints_override,
    _is_qwen4_family,
)
from .log import (
    logger,
)
from .memory_policy import (
    _ASSUMED_MAX_VOCAB,
    _CUDA_BATCH_COPY_TOOLKIT,
    _FLASHNEXT_CACHE_KV_ENV,
    _MOE_CACHE_MAPPING_ENVS,
    _MOE_CACHE_MATERIALIZE_MIN_MARGIN,
    _MTP_VRAM_RESERVE_FRAC,
    _active_vram_fraction,
    _arch_mtp_skips_target_kv_copy,
    _extra_args_set_spec_type,
    _kv_bytes_per_elem,
    _kv_cache_cell_layout,
    _moe_switch,
    _pad_kv_cells,
    _spilled_moe_auto_ctx,
    _vram_usable_mib,
)
from .moe_cache import (
    _MOE_CACHE_ALL_ENV,
    _MOE_CACHE_ALL_EXCLUDED_ARCHS,
    _MOE_CACHE_ALL_MIN_MIB,
    _MOE_CACHE_ALL_MIN_TOKEN_SETS,
    _MOE_CACHE_ANY_SPILL_ARCH,
    _MOE_CACHE_ENV,
    _MOE_CACHE_PAGEABLE_ENV,
    _MOE_PIN_FOR_CACHE_ARCHS,
    _SPILLED_MOE_MTP_SCRATCH_MIB,
)
from .placement_args import (
    ctx_checkpoints_default_for_caps,
)


class _KvCacheEstimateMixin:
    # ── KV cache VRAM estimation ─────────────────────────────────────

    def _can_estimate_kv(self) -> bool:
        """True if we have enough GGUF metadata to estimate KV cache size."""
        if self._n_layers is None:
            return False
        # MLA: kv_lora_rank suffices (K-only cache).
        if self._kv_lora_rank is not None:
            return True
        if self._kv_key_length is not None and self._kv_value_length is not None:
            return True
        # Legacy: need embedding_length + a head count (scalar or per-layer).
        return self._embedding_length is not None and (
            self._n_kv_heads is not None
            or self._n_heads is not None
            or self._n_kv_heads_by_layer is not None
        )

    def _kv_layer_weights(
        self,
        n_ctx: int,
        *,
        swa_full: bool = False,
        n_parallel: int = 1,
        kv_unified: bool = True,
        n_ubatch: Optional[int] = None,
        flash_attn: bool = True,
        cache_type_kv: Optional[str] = None,
    ) -> "list[int]":
        """Only ratios, scaled to the byte total, so cell geometry must match it (incl --swa-full); [] off the SWA path; shared-cache layers weight 0."""
        pattern = self._sliding_window_pattern
        n_layers = self._n_layers or 0
        if not pattern or n_layers <= 0:
            return []
        # Mirror _estimate_kv_cache_bytes' branch order.
        if self._kv_lora_rank is not None:
            return []
        if self._ssm_inner_size is not None and self._full_attention_interval is not None:
            return []
        swa = self._sliding_window or 0
        if swa <= 0:
            return []
        n_kv = self._n_kv_heads or self._n_heads or 1
        key_len = self._kv_key_length or 0
        val_len = self._kv_value_length or 0
        if not key_len or not val_len:
            return []
        key_len_swa = self._kv_key_length_swa or key_len
        val_len_swa = self._kv_value_length_swa or val_len
        # Same floor as _estimate_kv_cache_bytes: a bad GGUF cannot zero the vector.
        n_layers_kv = max(1, n_layers - (self._shared_kv_layers or 0))
        # Same cell layout the byte total was computed with.
        slots, streams, cells_per_stream = _kv_cache_cell_layout(n_ctx, n_parallel, kv_unified)
        full_cells = max(1, cells_per_stream * streams)
        if swa_full:
            swa_cells = full_cells
        else:
            ubatch = max(0, int(self._DEFAULT_N_UBATCH if n_ubatch is None else n_ubatch))
            swa_limit = int(swa) * (slots if kv_unified else 1) + ubatch
            swa_cells = max(1, _pad_kv_cells(min(cells_per_stream, swa_limit)) * streams)
        # With FA off llama.cpp pads every layer's V to the model-wide max, as the byte total does,
        # and floors V at f16; carry both K and V so the vector matches the total.
        bpe_k = _kv_bytes_per_elem(cache_type_kv)
        bpe_v = bpe_k if flash_attn else max(bpe_k, _kv_bytes_per_elem("f16"))
        padded_v_width = None if flash_attn else self._max_kv_value_width(val_len, val_len_swa)
        weights: list[int] = []
        for layer_idx in range(n_layers):
            if layer_idx >= n_layers_kv:
                weights.append(0)
                continue
            layer_n_kv = self._kv_heads_for_layer(layer_idx, n_kv)
            is_swa = layer_idx < len(pattern) and bool(pattern[layer_idx])
            key_bytes = layer_n_kv * (key_len_swa if is_swa else key_len) * bpe_k
            value_bytes = (
                layer_n_kv * (val_len_swa if is_swa else val_len)
                if padded_v_width is None
                else padded_v_width
            ) * bpe_v
            width = key_bytes + value_bytes
            weights.append(int(width * (swa_cells if is_swa else full_cells)))
        return weights if any(weights) else []

    def _kv_gpu_share(
        self,
        gpu_layers: int,
        n_ctx: int,
        *,
        kv_bytes: Optional[int] = None,
        **shape,
    ) -> Optional[float]:
        n_slots = self._n_layers or 0
        if n_slots <= 0:
            return None
        n_target = n_slots
        if self._target_kv_excludes_nextn():
            n_target = max(1, n_slots - (self._nextn_predict_layers or 0))
        try:
            weights = self._kv_layer_weights(n_ctx, **shape)
        except Exception:  # noqa: BLE001
            weights = []
        recurrent_mask = None
        if len(weights) != n_slots or sum(weights[:n_target]) <= 0:
            heads = getattr(self, "_n_kv_heads_by_layer", None)
            shared = int(getattr(self, "_shared_kv_layers", None) or 0)
            interval = getattr(self, "_full_attention_interval", None)
            if isinstance(heads, (list, tuple)) and len(heads) == n_slots:
                hs = [max(0, int(h or 0)) for h in heads]
                weights = self._kv_head_layer_widths(hs, **shape)
                if 0 < shared < n_slots:
                    weights[n_slots - shared :] = [0] * shared
                # Zero-head layers are recurrent, except Nemotron-H's FFN-only blocks.
                ffn = (
                    getattr(self, "_feed_forward_length_by_layer", None)
                    if getattr(self, "_architecture", None) in _SSM_FFN_FREE_LAYER_ARCHS
                    else None
                ) or []
                recurrent_mask = [
                    h == 0 and not (i < len(ffn) and (ffn[i] or 0) > 0)
                    for i, h in enumerate(hs[:n_target])
                ]
            elif self._ssm_inner_size is not None and interval:
                # Scalar-head hybrid: llama.cpp's is_recr, every interval-th layer attends.
                weights = [int((i + 1) % int(interval) == 0) for i in range(n_slots)]
                recurrent_mask = [not w for w in weights[:n_target]]
            elif shared > 0:
                allocating = max(1, n_target - shared)
                weights = [1] * allocating + [0] * (n_slots - allocating)
            else:
                return None
        weights = list(weights[:n_target]) + [0] * (n_slots - n_target)
        if sum(weights) <= 0:
            return None
        n_phys = self.n_weight_layers or n_slots
        phys = list(range(n_slots))
        start, end = getattr(self, "_loop_start", None), getattr(self, "_loop_end", None)
        if n_phys < n_slots and start is not None and end and 0 <= start < end <= n_phys:
            span, extra = end - start, n_slots - n_phys
            if getattr(self, "_architecture", None) in _LOOP_VISIT_ARCHS:
                phys = [
                    i if i < end else start + (i - end) % span if i < end + extra else i - extra
                    for i in range(n_slots)
                ]
            else:
                phys = [i if i < n_phys else start + (i - n_phys) % span for i in range(n_slots)]
        elif n_phys != n_slots:
            return None
        first_gpu = max(0, n_phys + 1 - max(0, int(gpu_layers)))
        on_gpu = [p >= first_gpu for p in phys]
        share = sum(w for w, g in zip(weights, on_gpu) if g) / sum(weights)
        if recurrent_mask and kv_bytes:
            # kv_bytes includes the fixed recurrent state, which sits on the recurrent layers.
            rec_layers = [g for g, r in zip(on_gpu[:n_target], recurrent_mask) if r]
            try:
                recurrent = int(self._rollback_state_bytes(int(shape.get("n_parallel") or 1)) or 0)
            except Exception:  # noqa: BLE001
                recurrent = 0
            if rec_layers and 0 < recurrent < kv_bytes:
                rec_share = sum(rec_layers) / len(rec_layers)
                share = (share * (kv_bytes - recurrent) + rec_share * recurrent) / kv_bytes
        return share

    def _kv_head_layer_widths(
        self,
        heads: "list[int]",
        *,
        flash_attn: bool = True,
        cache_type_kv: Optional[str] = None,
        **_shape,
    ) -> "list[float]":
        if self._kv_lora_rank is not None:
            return [float(h > 0) for h in heads]
        if self._ssm_inner_size is not None and self._full_attention_interval is not None:
            return [float(h > 0) for h in heads]
        bpe_k = _kv_bytes_per_elem(cache_type_kv)
        bpe_v = bpe_k if flash_attn else max(bpe_k, _kv_bytes_per_elem("f16"))
        key_len, val_len = self._kv_key_length, self._kv_value_length
        if key_len is not None and val_len is not None:
            pad = None if flash_attn else self._max_kv_value_width(val_len)
            return [
                h * key_len * bpe_k + (h * val_len if pad is None else pad) * bpe_v for h in heads
            ]
        v_max = max(heads or [0])
        return [h * bpe_k + (h if flash_attn else v_max) * bpe_v for h in heads]

    def _kv_heads_for_layer(self, layer_idx: int, fallback: int) -> int:
        if self._n_kv_heads_by_layer is not None and layer_idx < len(self._n_kv_heads_by_layer):
            return self._n_kv_heads_by_layer[layer_idx]
        return fallback

    def _recurrent_state_bytes(self, n_parallel: int = 1) -> int:
        """VRAM for linear-attention conv and recurrent state (per-layer KDA layout; Hybrid Mamba uses _mamba_recurrent_state_bytes); does not scale with context."""
        heads_by_layer = getattr(self, "_n_kv_heads_by_layer", None)
        n_layers_raw = getattr(self, "_n_layers", None)
        kda_head_dim = getattr(self, "_kda_head_dim", None)
        if not heads_by_layer or not n_layers_raw or not kda_head_dim:
            return 0
        n_recurrent = sum(1 for i in range(self._n_layers) if self._kv_heads_for_layer(i, 1) == 0)
        if n_recurrent == 0:
            return 0
        head_dim, n_head = self._kda_head_dim, self._n_heads or 1
        d_conv = self._ssm_conv_kernel or 4
        n_embd_r = 3 * max(0, d_conv - 1) * n_head * head_dim
        n_embd_s = head_dim * head_dim * n_head
        return int(n_recurrent * (n_embd_r + n_embd_s) * 4 * max(1, n_parallel))

    def _rollback_state_bytes(self, n_parallel: int = 1) -> int:
        """Size one target-context rollback snapshot for either recurrent family."""
        return self._mamba_recurrent_state_bytes(n_parallel) or self._recurrent_state_bytes(
            n_parallel
        )

    def _ctx_checkpoint_bytes(
        self,
        cache_type_kv: Optional[str] = None,
        *,
        swa_full: bool = False,
        flash_attn: bool = True,
    ) -> int:
        """Host bytes of one slot's context checkpoint: the recurrent state, else the SWA window."""
        recurrent = self._rollback_state_bytes(1)
        if recurrent > 0:
            return recurrent

        def kv(checkpoints: int) -> int:
            return self._estimate_kv_cache_bytes(
                1,
                cache_type_kv,
                swa_full = swa_full,
                ctx_checkpoints = checkpoints,
                flash_attn = flash_attn,
            )

        return max(0, kv(1) - kv(0))

    def _bounded_ctx_checkpoints(
        self,
        n_parallel: int,
        server_caps: Mapping[str, object],
        extra_args: Optional[Iterable[str]] = None,
        env: Optional[Mapping[str, str]] = None,
        *,
        cache_type_kv: Optional[str] = None,
        swa_full: bool = False,
        flash_attn: bool = True,
    ) -> Optional[int]:
        """Return an automatic context-checkpoint cap, or None to preserve the argv."""
        flag = server_caps.get("ctx_checkpoints_flag")
        if not flag:
            return None
        # Extras and LLAMA_ARG_CTX_CHECKPOINTS are the operator's; emitting overrules them.
        if parse_ctx_checkpoints_override(extra_args) is not None:
            return None
        if _env_ctx_checkpoints_override(env) is not None:
            return None
        per_checkpoint = self._ctx_checkpoint_bytes(
            cache_type_kv, swa_full = swa_full, flash_attn = flash_attn
        )
        if per_checkpoint <= 0:
            return None
        total_ram_mib = self._host_memory_capacity_mib()
        # This build's own default: capping against 32 would raise a build that keeps 3.
        upstream_default = ctx_checkpoints_default_for_caps(server_caps)
        bounded = ctx_checkpoints_within_host_budget(
            per_checkpoint,
            n_parallel,
            (total_ram_mib * 1024 * 1024) if total_ram_mib else None,
            upstream_default = upstream_default,
        )
        if bounded >= upstream_default:
            return None
        logger.info(
            "Capping llama-server context checkpoints at %d per slot (this build's default %d): "
            "each one snapshots %.1f MiB of this model's state, so the default "
            "would hold %.1f GiB of host RAM across %d slot(s).",
            bounded,
            upstream_default,
            per_checkpoint / (1024**2),
            upstream_default * per_checkpoint * max(1, n_parallel) / (1024**3),
            max(1, n_parallel),
        )
        return bounded

    def _moe_cache_on_any_spill(self, model_path: Optional[str]) -> bool:
        """Qwen4 takes the expert cache at any spilled share (see _MOE_CACHE_ANY_SPILL_ARCH)."""
        return self._is_qwen4_model(model_path)

    def _is_qwen4_model(self, model_path: Optional[str]) -> bool:
        """Qwen4 by name among qwen4exp models: model id, path or GGUF general.name."""
        arch = getattr(self, "_architecture", None)
        if arch is None:
            try:
                arch = (self._gguf_tensor_scan(model_path) or (None,))[0]
            except Exception:
                arch = None
        if arch != _MOE_CACHE_ANY_SPILL_ARCH:
            return False
        return _is_qwen4_family(
            (getattr(self, "_model_identifier", None), model_path),
            (
                getattr(self, "_gguf_general_name", None),
                *(getattr(self, "_gguf_general_names", None) or ()),
            ),
        )

    def _flashnext_cache_kv_applies(self, model_path: Optional[str]) -> bool:
        if _moe_switch(_FLASHNEXT_CACHE_KV_ENV) == "off" or _moe_switch(_MOE_CACHE_ENV) == "off":
            return False
        arch = getattr(self, "_architecture", None)
        if arch is None:
            try:
                arch = (self._gguf_tensor_scan(model_path) or (None,))[0]
            except Exception:
                arch = None
        if arch != _MOE_CACHE_ANY_SPILL_ARCH or self._is_qwen4_model(model_path):
            return False
        return self._moe_cache_all_moe(model_path)

    @staticmethod
    def _cuda_mapped_experts_stay_pageable(
        binary: Optional[str],
        host_expert_bytes: int,
        avail_bytes: Optional[int],
        env: Optional[Mapping[str, str]] = None,
    ) -> bool:
        """Whether a CUDA build leaves memory-mapped routed experts pageable, so prompt micro-batches
        cannot take them in the batched copy: a toolkit before 12.8, the device lookup or its copy
        into host memory turned off, or RAM too short for llama.cpp to make that copy. Unknown
        answers False (the plan measured on CUDA)."""
        view = os.environ if env is None else env
        for name in _MOE_CACHE_MAPPING_ENVS:
            match = re.match(r"[+-]?\d+", str(view.get(name) or "").strip())
            if match and int(match.group(0)) == 0:
                return True
        try:
            toolkit = _ggml_cuda_toolkit(
                _llama_lib_dir(binary or LlamaCppBackend._find_llama_server_binary())
            )
        except Exception as e:  # noqa: BLE001 -- unknown toolkit: judge RAM alone
            logger.debug(f"CUDA toolkit probe failed: {e}")
            toolkit = None
        if toolkit is not None and toolkit < _CUDA_BATCH_COPY_TOOLKIT:
            return True
        need = max(0, int(host_expert_bytes or 0))
        if not need or avail_bytes is None:
            return False
        return need + max(_MOE_CACHE_MATERIALIZE_MIN_MARGIN, need // 16) > avail_bytes

    def _moe_cache_pageable_admits(
        self,
        binary: Optional[str],
        *,
        rocm: bool,
        is_vulkan_backend: bool,
        host_expert_bytes: int,
        growth_bytes: int,
        env: Optional[Mapping[str, str]] = None,
    ) -> bool:
        """Whether the expert cache may ride a memory-mapped load (_MOE_CACHE_PAGEABLE_ENV): always
        where the experts get mapped for the batched copy, else only on a prompt reuse build.
        Vulkan, Metal and other non-CUDA builds keep their plan (no batched device copy there)."""
        if is_vulkan_backend:
            return True
        if not rocm:
            from utils.hardware import is_apple_silicon

            try:
                backends = LlamaCppBackend._installed_ggml_backends(binary)
            except Exception:  # noqa: BLE001 -- unknown build: judged as CUDA, as the plan was
                backends = frozenset()
            if is_apple_silicon() or (backends and "cuda" not in backends):
                return True
            avail = self._available_system_memory_mib()
            avail_bytes = (
                None if avail is None else max(0, int(avail) * 1024 * 1024 - max(0, growth_bytes))
            )
            if not LlamaCppBackend._cuda_mapped_experts_stay_pageable(
                binary, host_expert_bytes, avail_bytes, env
            ):
                return True
        switch = _moe_switch(_MOE_CACHE_PAGEABLE_ENV)
        if switch != "auto":
            return switch == "on"
        return _llama_lib_reuses_pageable_moe_cache(
            binary or LlamaCppBackend._find_llama_server_binary(), env
        )

    def _moe_pins_for_cache(self, model_path: Optional[str]) -> bool:
        """Whether a spilled load gets the expert cache where a plain pin is refused (pinned only
        for the cache, else memory-mapped with it): Qwen4, gemma4 and, see _moe_cache_all_moe, any other MoE."""
        if self._moe_cache_on_any_spill(model_path):
            return True
        arch = getattr(self, "_architecture", None)
        if arch is None:
            try:
                arch = (self._gguf_tensor_scan(model_path) or (None,))[0]
            except Exception:
                arch = None
        return arch in _MOE_PIN_FOR_CACHE_ARCHS or self._moe_cache_all_moe(model_path)

    def _moe_cache_all_moe(self, model_path: Optional[str]) -> bool:
        """A MoE outside Qwen4 / gemma4 (expert_count > 1, expert_used_count known) on a CUDA build: it
        takes their cache paths with the all_moe share gate. ROCm keeps the band (measured on CUDA only)."""
        if (
            _moe_switch(_MOE_CACHE_ALL_ENV) == "off"
            or (getattr(self, "_n_experts", None) or 0) <= 1
        ):
            return False
        if not getattr(self, "_expert_used_count", None):
            return False
        if self._moe_cache_on_any_spill(model_path) or getattr(
            self, "_moe_cache_follow_main", False
        ):
            return False
        arch = getattr(self, "_architecture", None)
        if arch is None:
            try:
                arch = (self._gguf_tensor_scan(model_path) or (None,))[0]
            except Exception:
                arch = None
        if arch in _MOE_PIN_FOR_CACHE_ARCHS | _MOE_CACHE_ALL_EXCLUDED_ARCHS:
            return False
        return not LlamaCppBackend._llama_server_runs_on_rocm()

    def _moe_cache_all_min_share(self, model_path: Optional[str]) -> float:
        """Smallest resident share the all_moe gate admits: a few tokens' routed experts and llama.cpp's
        smallest cache (see _MOE_CACHE_ALL_MIN_TOKEN_SETS); 1.0 (nothing) when the experts are unpriced."""
        n_experts = getattr(self, "_n_experts", None) or 0
        n_used = getattr(self, "_expert_used_count", None) or 0
        try:
            expert_bytes = (self._gguf_tensor_scan(model_path) or (None, {}, 0))[2]
        except Exception:
            expert_bytes = 0
        if n_experts <= 1 or n_used <= 0 or not expert_bytes or expert_bytes <= 0:
            return 1.0
        token_sets = _MOE_CACHE_ALL_MIN_TOKEN_SETS * min(n_used, n_experts) / n_experts
        return min(1.0, max(token_sets, _MOE_CACHE_ALL_MIN_MIB * 1024 * 1024 / expert_bytes))

    def _spilled_mtp_scratch_mib(
        self,
        model_path: Optional[str],
        spec_mode: Optional[str],
        mtp_draft_path: Optional[str],
        extra_args: Optional[Sequence[str]],
    ) -> int:
        """Device memory beyond the fitter's projection for the embedded MTP head a spilled Qwen4 keeps
        (_build_speculative_flags); 0 for every other load."""
        if (
            spec_mode not in ("auto", "mtp", "mtp+ngram")
            or not getattr(self, "_nextn_predict_layers", None)
            or mtp_draft_path
            or _extra_args_set_spec_type(extra_args)
            or not self._moe_cache_on_any_spill(model_path)
        ):
            return 0
        return _SPILLED_MOE_MTP_SCRATCH_MIB

    def _spilled_moe_context(
        self,
        model_path: Optional[str],
        floor: int,
        ceiling: int,
        subsets,
        *,
        subset_bytes: Callable[[int, Any], float],
        budget_mib: Callable[[Any], float],
        kv_bytes: Callable[[int], float],
        mtp_bytes: Callable[[int], float],
        cc_bytes: Callable[..., float],
        unloaded_expert_bytes: int = 0,
        launch_holds: Optional[Callable[[int], bool]] = None,
    ) -> int:
        if floor <= 0 or ceiling <= floor or (self._n_experts or 0) <= 1:
            return floor
        try:
            scan = self._gguf_tensor_scan(model_path)
        except Exception:
            scan = None
        # subset_bytes already dropped an unloaded embedded head, its experts included.
        experts = (int(scan[2]) if scan else 0) - max(0, int(unloaded_expert_bytes or 0))
        if experts <= 0:
            return floor
        for n_gpus, subset in subsets:
            dense = subset_bytes(n_gpus, subset) - experts
            budget = budget_mib(subset) * 1024 * 1024
            if dense <= 0 or budget <= 0:
                continue
            base = mtp_bytes(floor)
            ctx = _spilled_moe_auto_ctx(
                floor,
                ceiling,
                budget,
                dense,
                lambda c, n = n_gpus: kv_bytes(c) + mtp_bytes(c) + cc_bytes(c, n),
                lambda c, n = n_gpus, base = base: kv_bytes(c)
                + max(0, mtp_bytes(c) - base)
                + cc_bytes(c, n),
                holds = launch_holds,
            )
            if ctx > floor:
                return ctx
        return floor

    def _target_kv_excludes_nextn(self) -> bool:
        """Whether target KV skips MTP blocks: hybrid recurrent yes; other archs only if listed in _TARGET_KV_EXCLUDES_NEXTN_ARCHS; unknown keeps all."""
        if not self._nextn_predict_layers:
            return False
        if self._ssm_inner_size is not None and self._full_attention_interval is not None:
            return True
        arch = getattr(self, "_architecture", None)
        return bool(arch) and str(arch).strip().lower() in _TARGET_KV_EXCLUDES_NEXTN_ARCHS

    def _ssm_recurrent_layer_count(self, n_layers: int) -> int:
        """SSM layers of a header with no attention interval, by llama.cpp's is_recr rules."""
        arch = getattr(self, "_architecture", None)
        if arch in _SSM_EVERY_LAYER_ARCHS:
            return n_layers
        heads = getattr(self, "_n_kv_heads_by_layer", None)
        if not heads or getattr(self, "_kda_head_dim", None):
            return 0
        ffn = (
            getattr(self, "_feed_forward_length_by_layer", None)
            if arch in _SSM_FFN_FREE_LAYER_ARCHS
            else None
        ) or []
        return sum(
            1
            for i, n_kv in enumerate(heads[:n_layers])
            if n_kv == 0 and not (i < len(ffn) and ffn[i] > 0)
        )

    def _mamba_state_dims(self) -> Optional[tuple[int, int, int, int]]:
        """(recurrent layers, conv channels, d_conv, n_embd_s) of a hybrid Mamba target, or None."""
        n_layers_raw = getattr(self, "_n_layers", None)
        d_inner_raw = getattr(self, "_ssm_inner_size", None)
        d_state_raw = getattr(self, "_ssm_state_size", None)
        n_group_raw = getattr(self, "_ssm_group_count", None)
        d_conv_raw = getattr(self, "_ssm_conv_kernel", None)
        fai_raw = getattr(self, "_full_attention_interval", None)
        # Mamba1 (Jamba, Mamba) writes no group count; llama.cpp reads it as 0.
        if not all(
            value is not None
            for value in (
                n_layers_raw,
                d_inner_raw,
                d_state_raw,
                d_conv_raw,
            )
        ) or (fai_raw is not None and n_group_raw is None):
            return None
        # Exclude embedded MTP blocks: llama.cpp keeps them out of the target's n_layer.
        n_layers = max(
            0,
            int(n_layers_raw or 0) - int(getattr(self, "_nextn_predict_layers", None) or 0),
        )
        if fai_raw is not None:
            fai = int(fai_raw or 0)
            n_attn = -(-n_layers // fai) if fai > 0 else n_layers
            n_recurrent = max(0, n_layers - n_attn)
        else:
            n_recurrent = self._ssm_recurrent_layer_count(n_layers)
        if n_recurrent == 0:
            return None
        d_inner = int(d_inner_raw or 0)
        d_state = int(d_state_raw or 0)
        n_group = int(n_group_raw or 0)
        d_conv = int(d_conv_raw or 0)
        return n_recurrent, d_inner + 2 * n_group * d_state, d_conv, d_state * d_inner

    def _mamba_recurrent_state_bytes(
        self,
        n_parallel: int = 1,
        n_rs_seq: int = 0,
    ) -> int:
        """Under MTP each sequence keeps --spec-draft-n-max rollback states: 1 + n_rs_seq times the base."""
        dims = self._mamba_state_dims()
        if dims is None:
            return 0
        n_recurrent, conv_channels, d_conv, n_embd_s = dims
        n_embd_r = max(0, d_conv - 1) * conv_channels
        return int(
            n_recurrent * (n_embd_r + n_embd_s) * 4 * max(1, n_parallel) * max(1, 1 + n_rs_seq)
        )

    def _legacy_head_dim(self) -> int:
        """Head-dim fallback for GGUFs without explicit key/value dims. Reached
        only via the legacy branch of _can_estimate_kv(), so _embedding_length
        is non-None here."""
        return self._embedding_length // self._n_heads if self._n_heads else 128  # type: ignore[operator]

    def _max_kv_value_width(
        self,
        default_len: int,
        swa_len: Optional[int] = None,
    ) -> int:
        """llama.cpp's hparams.n_embd_v_gqa_max() over every model layer."""
        n_layers = self._n_layers or 1
        n_kv = self._n_kv_heads or self._n_heads or 1
        if self._sliding_window_pattern is None:
            max_len = max(default_len, swa_len or default_len)
            return max(
                self._kv_heads_for_layer(layer_idx, n_kv) * max_len for layer_idx in range(n_layers)
            )
        return max(
            self._kv_heads_for_layer(layer_idx, n_kv)
            * (
                (swa_len or default_len)
                if (
                    layer_idx < len(self._sliding_window_pattern)
                    and self._sliding_window_pattern[layer_idx]
                )
                else default_len
            )
            for layer_idx in range(n_layers)
        )

    def _indexer_kv_bytes_per_cell(self, n_attn_layers: int, bpe_k: float) -> float:
        """Per-cell indexer key bytes as llama-memory-hybrid-idx.cpp sizes them: K only, one head per
        attention layer, row doubled (raw | pooled) when any compress ratio is nonzero. 0 off qwen4exp."""
        if getattr(self, "_architecture", None) != "qwen4exp":
            return 0.0
        key_len = getattr(self, "_indexer_key_length", None)
        if not key_len or n_attn_layers <= 0:
            return 0.0
        ratios = getattr(self, "_compress_ratios", None)
        if isinstance(ratios, list):
            pooled = any(r > 0 for r in ratios)
        else:
            pooled = bool(ratios)
        return float(n_attn_layers * key_len * (2 if pooled else 1) * bpe_k)

    def _indexer_kv_bytes(
        self,
        n_ctx: int,
        cache_type_kv: Optional[str] = None,
        *,
        n_parallel: int = 1,
        kv_unified: bool = True,
    ) -> int:
        """Whole indexer key cache of the target at n_ctx, laid out like the hybrid path of
        _estimate_kv_cache_bytes (same attention layers, cells and streams)."""
        fai = getattr(self, "_full_attention_interval", None)
        if getattr(self, "_ssm_inner_size", None) is None or fai is None or n_ctx <= 0:
            return 0
        n_layers = self._n_layers or 0
        if self._target_kv_excludes_nextn():
            n_layers = max(1, n_layers - (self._nextn_predict_layers or 0))
        n_attn = -(-n_layers // fai) if fai > 0 else n_layers
        _, streams, cells_per_stream = _kv_cache_cell_layout(n_ctx, n_parallel, kv_unified)
        per_cell = self._indexer_kv_bytes_per_cell(n_attn, _kv_bytes_per_elem(cache_type_kv))
        return int(per_cell * cells_per_stream * streams)

    def _nextn_kv_bytes(
        self,
        n_ctx: int,
        bpe_k: float,
        bpe_v: float,
        *,
        n_parallel: int = 1,
        kv_unified: bool = True,
        flash_attn: bool = True,
    ) -> Optional[int]:
        """KV of the nextn (MTP) blocks alone: their attention K/V plus their indexer keys; None
        when the dims are missing."""
        nextn = self._nextn_predict_layers or 0
        n_kv = self._n_kv_heads or self._n_heads
        k_len = self._kv_key_length
        v_len = self._kv_value_length
        if not (nextn and n_kv and k_len and v_len):
            return None
        _, streams, cells_per_stream = _kv_cache_cell_layout(n_ctx, n_parallel, kv_unified)
        v_width = n_kv * v_len
        if not flash_attn:
            # The flash-attention-off launch resets a quantized V cache to f16.
            bpe_v = max(bpe_v, _kv_bytes_per_elem("f16"))
            v_width = self._max_kv_value_width(
                v_len,
                self._kv_value_length_swa,
            )
        per_cell = nextn * (n_kv * k_len * bpe_k + v_width * bpe_v)
        per_cell += self._indexer_kv_bytes_per_cell(nextn, bpe_k)
        return int(per_cell * cells_per_stream * streams)

    def _kv_step_head_dims_ok(self) -> bool:
        dims = [
            getattr(self, name, None)
            for name in (
                "_kv_key_length",
                "_kv_value_length",
                "_kv_key_length_swa",
                "_kv_value_length_swa",
                "_indexer_key_length",
            )
        ]
        if getattr(self, "_kv_key_length", None) is None or (
            getattr(self, "_kv_value_length", None) is None
            and getattr(self, "_kv_lora_rank", None) is None
        ):
            if getattr(self, "_kv_lora_rank", None) is not None:
                dims.append(self._kv_lora_rank + (getattr(self, "_key_length_mla", None) or 64))
            elif getattr(self, "_embedding_length", None) and getattr(self, "_n_heads", None):
                dims.append(self._legacy_head_dim())
            else:
                return False
        dims = [int(d) for d in dims if d]
        return bool(dims) and all(d % 32 == 0 for d in dims)

    def _estimate_kv_cache_bytes(
        self,
        n_ctx: int,
        cache_type_kv: Optional[str] = None,
        *,
        swa_full: bool = False,
        n_parallel: int = 1,
        kv_unified: bool = True,
        n_ubatch: Optional[int] = None,
        ctx_checkpoints: int = 0,
        flash_attn: bool = True,
    ) -> int:
        """Estimate KV cache VRAM for a given context length.

        5-path architecture-aware estimation:
          1. MLA      -- compressed KV latent + RoPE, K-only (no separate V)
          2. Hybrid   -- only attention layers need KV (Mamba layers don't)
          3. SWA      -- sliding-window layers use compact or full cache cells
          4. GQA      -- standard full KV with explicit key/value dimensions
          5. Legacy   -- fallback using embed // n_heads

        Server-flag knobs (mirror llama-server's CLI):
          swa_full        -- --swa-full: SWA layers cache full n_ctx (path 3->4).
          n_parallel      -- --parallel slots: controls per-slot stream padding.
          kv_unified      -- --kv-unified: one shared stream vs one per slot.
          n_ubatch        -- --ubatch-size: SWA cache's processing headroom.
          ctx_checkpoints -- --ctx-checkpoints: N snapshots per slot. An SWA
                             model snapshots its window; a hybrid recurrent one
                             snapshots its WHOLE recurrent state (see path 2).
                             They live in host RAM, never VRAM.
          flash_attn      -- False pads variable-width V tensors to the model max.

        Returns 0 if metadata is insufficient.
        """
        if not self._can_estimate_kv() or n_ctx <= 0:
            return 0

        # block_count includes MTP blocks; only _TARGET_KV_EXCLUDES_NEXTN_ARCHS keep them out of the
        # target context (priced in _mtp_draft_kv_bytes). Elsewhere subtracting would under-reserve.
        n_layers = self._n_layers  # type: ignore[assignment]
        if self._target_kv_excludes_nextn():
            n_layers = max(1, n_layers - (self._nextn_predict_layers or 0))
        # Gemma 3n/4 reuse earlier KV in the last shared_kv_layers blocks. Floor at 1.
        shared = self._shared_kv_layers or 0
        n_layers_kv = max(1, n_layers - shared)
        n_kv = self._n_kv_heads or self._n_heads or 1  # type: ignore[assignment]

        bpe_k = _kv_bytes_per_elem(cache_type_kv)
        # The FA-off retry rewrites a quantized V cache to f16; price that retry.
        bpe_v = bpe_k if flash_attn else max(bpe_k, _kv_bytes_per_elem("f16"))

        slots, streams, cells_per_stream = _kv_cache_cell_layout(n_ctx, n_parallel, kv_unified)
        total_cells = cells_per_stream * streams
        ubatch = max(
            0,
            int(self._DEFAULT_N_UBATCH if n_ubatch is None else n_ubatch),
        )

        # A hybrid snapshot is the whole recurrent state, not a context-scaled window.
        recurrent_checkpoints = slots * max(0, ctx_checkpoints) * self._rollback_state_bytes(1)

        # MLA: one latent per token/layer, no V cache; head_count_kv defaults to 1 not n_heads.
        if self._kv_lora_rank is not None:
            n_kv_mla = self._n_kv_heads or 1
            rope_dim = self._key_length_mla or 64
            key_len = self._kv_key_length or (self._kv_lora_rank + rope_dim)
            # Hybrid MLA (Kimi-K3): linear-attention layers have head_count_kv 0 and no growing cache.
            n_mla_layers = n_layers_kv
            if self._n_kv_heads_by_layer:
                attn = sum(
                    1 for i in range(n_layers_kv) if self._kv_heads_for_layer(i, n_kv_mla) > 0
                )
                n_mla_layers = max(1, attn)
            return (
                int(n_mla_layers * total_cells * n_kv_mla * key_len * bpe_k)
                + self._recurrent_state_bytes(n_parallel)
                + recurrent_checkpoints
            )

        key_len = self._kv_key_length
        val_len = self._kv_value_length

        # Path 2: hybrid Mamba/attention; only 1 in N layers has KV.
        if self._ssm_inner_size is not None and self._full_attention_interval is not None:
            fai = self._full_attention_interval
            n_attn = -(-n_layers // fai) if fai > 0 else n_layers  # ceiling division
            recurrent = self._mamba_recurrent_state_bytes(n_parallel)
            indexer = int(total_cells * self._indexer_kv_bytes_per_cell(n_attn, bpe_k))
            if key_len is not None and val_len is not None:
                v_width = n_kv * val_len if flash_attn else self._max_kv_value_width(val_len)
                return (
                    int(n_attn * total_cells * (n_kv * key_len * bpe_k + v_width * bpe_v))
                    + indexer
                    + recurrent
                    + recurrent_checkpoints
                )
            head_dim = self._legacy_head_dim()
            return (
                int(n_attn * total_cells * n_kv * 2 * head_dim * bpe_k)
                + indexer
                + recurrent
                + recurrent_checkpoints
            )

        # Path 3: sliding window. Compact SWA adds one micro-batch and pads to 256 cells; unified mode
        # has one stream, non-unified one per slot; --swa-full expands SWA to full context.
        if (
            self._sliding_window is not None
            and self._sliding_window > 0
            and key_len is not None
            and val_len is not None
        ):
            swa = self._sliding_window
            if swa_full:
                swa_cells_total = total_cells
            else:
                swa_limit = swa * (slots if kv_unified else 1) + ubatch
                swa_cells_per_stream = min(cells_per_stream, swa_limit)
                swa_cells_per_stream = _pad_kv_cells(swa_cells_per_stream)
                swa_cells_total = swa_cells_per_stream * streams
            key_len_swa = self._kv_key_length_swa or key_len
            val_len_swa = self._kv_value_length_swa or val_len
            padded_v_width = None if flash_attn else self._max_kv_value_width(val_len, val_len_swa)
            if self._sliding_window_pattern is not None:
                global_bytes = 0.0
                swa_bytes = 0.0
                checkpoint_extra_per_slot = 0.0
                # Only layers with their own KV; trailing shared layers reuse earlier caches.
                for layer_idx in range(n_layers_kv):
                    layer_n_kv = self._kv_heads_for_layer(layer_idx, n_kv)
                    is_swa = (
                        layer_idx < len(self._sliding_window_pattern)
                        and self._sliding_window_pattern[layer_idx]
                    )
                    layer_key_bytes = layer_n_kv * (key_len_swa if is_swa else key_len) * bpe_k
                    layer_value_bytes = (
                        layer_n_kv * (val_len_swa if is_swa else val_len)
                        if padded_v_width is None
                        else padded_v_width
                    ) * bpe_v
                    layer_kv_bytes = layer_key_bytes + layer_value_bytes
                    if is_swa:
                        swa_bytes += swa_cells_total * layer_kv_bytes
                        if ctx_checkpoints > 0 and not swa_full:
                            checkpoint_extra_per_slot += ctx_checkpoints * swa * layer_kv_bytes
                    else:
                        global_bytes += total_cells * layer_kv_bytes
                return int(global_bytes + swa_bytes + slots * checkpoint_extra_per_slot)
            n_global = max(1, n_layers_kv // 4)
            n_swa = n_layers_kv - n_global
            global_v_width = n_kv * val_len if padded_v_width is None else padded_v_width
            swa_v_width = n_kv * val_len_swa if padded_v_width is None else padded_v_width
            kv_per_token = n_kv * key_len * bpe_k + global_v_width * bpe_v
            kv_per_token_swa = n_kv * key_len_swa * bpe_k + swa_v_width * bpe_v
            global_bytes = n_global * total_cells * kv_per_token
            swa_bytes = n_swa * swa_cells_total * kv_per_token_swa
            checkpoint_extra_per_slot = (
                ctx_checkpoints * n_swa * swa * kv_per_token_swa
                if ctx_checkpoints > 0 and not swa_full
                else 0.0
            )
            return int(global_bytes + swa_bytes + slots * checkpoint_extra_per_slot)

        ssm_state = self._mamba_recurrent_state_bytes(n_parallel) + recurrent_checkpoints

        # Path 4: Standard GQA with explicit key/value dimensions
        if key_len is not None and val_len is not None:
            padded_v_width = None if flash_attn else self._max_kv_value_width(val_len)
            bytes_per_cell = 0.0
            for layer_idx in range(n_layers_kv):
                layer_n_kv = self._kv_heads_for_layer(layer_idx, n_kv)
                v_width = layer_n_kv * val_len if padded_v_width is None else padded_v_width
                bytes_per_cell += layer_n_kv * key_len * bpe_k + v_width * bpe_v
            return int(total_cells * bytes_per_cell) + ssm_state

        # Path 5: Legacy fallback (old GGUFs without explicit dimensions)
        head_dim = self._legacy_head_dim()
        # llama.cpp defaults head_count_kv to head_count, so a pure SSM (head_count 0) has no KV.
        layer_default = self._n_kv_heads if self._n_kv_heads is not None else (self._n_heads or 0)
        heads = [self._kv_heads_for_layer(i, layer_default) for i in range(n_layers_kv)]
        # Without flash attention V is padded to the widest layer, as on Path 4.
        v_heads = sum(heads) if flash_attn else len(heads) * max(heads)
        return int((sum(heads) * bpe_k + v_heads * bpe_v) * head_dim * total_cells) + ssm_state

    def _draft_backend_for(self, drafter_path: str) -> Optional["LlamaCppBackend"]:
        """Lightweight backend with a drafter GGUF's metadata, to size its own KV
        via _estimate_kv_cache_bytes. Cached per path; None if unreadable."""
        cache = getattr(self, "_draft_backend_cache", None)
        if cache is not None and cache[0] == drafter_path:
            return cache[1]
        db: Optional[LlamaCppBackend] = None
        try:
            db = LlamaCppBackend.__new__(LlamaCppBackend)
            for attr in (
                "_context_length",
                "_n_layers",
                "_n_kv_heads",
                "_n_heads",
                "_embedding_length",
                "_kv_key_length",
                "_kv_value_length",
                "_kv_lora_rank",
                "_sliding_window",
                "_sliding_window_pattern",
                "_ssm_inner_size",
                "_ssm_state_size",
                "_ssm_group_count",
                "_ssm_conv_kernel",
                "_full_attention_interval",
                "_key_length_mla",
                "_n_kv_heads_by_layer",
                "_kv_key_length_swa",
                "_kv_value_length_swa",
                "_indexer_key_length",
                "_compress_ratios",
                "_shared_kv_layers",
                "_nextn_predict_layers",
            ):
                setattr(db, attr, None)
            db._model_identifier = "mtp-draft"
            db._read_gguf_metadata(drafter_path)
        except Exception as e:  # unreadable drafter -> caller falls back
            logger.debug(f"Could not read drafter GGUF for MTP budget: {e}")
            db = None
        self._draft_backend_cache = (drafter_path, db)
        return db

    def _mtp_draft_kv_bytes(
        self,
        n_ctx: int,
        *,
        drafter_path: Optional[str] = None,
        draft_cache_type_k: Optional[str] = None,
        draft_cache_type_v: Optional[str] = None,
        n_parallel: int = 1,
        swa_full: bool = False,
        kv_unified: bool = True,
        n_ubatch: Optional[int] = None,
        flash_attn: bool = True,
        nextn_only: bool = True,
    ) -> Optional[int]:
        """Draft KV bytes at n_ctx from GGUF dims (separate drafter at heavier type, embedded head from main dims); None when dims missing (flat fallback).
        ``nextn_only``: MTP runs only the nextn blocks; draft-simple runs the drafter's whole trunk."""
        if n_ctx <= 0:
            return None
        bpe_k = _kv_bytes_per_elem(draft_cache_type_k)
        bpe_v = _kv_bytes_per_elem(draft_cache_type_v)
        if drafter_path:
            db = self._draft_backend_for(drafter_path)
            if db is None or not db._can_estimate_kv():
                return None
            # Gemma 4 assistant layers share the target's KV, so only drafter weights add memory.
            if getattr(db, "_architecture", None) == "gemma4-assistant":
                return 0
            heavier = draft_cache_type_k if bpe_k >= bpe_v else draft_cache_type_v
            # The sidecar header describes the whole model, but the MTP draft context holds only the nextn block.
            if (
                nextn_only
                and getattr(db, "_architecture", None) == "qwen4exp"
                and db._nextn_predict_layers
            ):
                return db._nextn_kv_bytes(
                    n_ctx,
                    bpe_k,
                    bpe_v,
                    n_parallel = n_parallel,
                    kv_unified = kv_unified,
                    flash_attn = flash_attn,
                )
            # The drafter follows the main model's slot and stream layout.
            kv = db._estimate_kv_cache_bytes(
                n_ctx,
                heavier,
                n_parallel = n_parallel,
                swa_full = swa_full,
                kv_unified = kv_unified,
                n_ubatch = n_ubatch,
                flash_attn = flash_attn,
            )
            return kv if kv > 0 else None
        # Floored at f16, so a mirrored draft type only moves the price of a separate drafter.
        f16_bpe = _kv_bytes_per_elem("f16")
        kv = self._nextn_kv_bytes(
            n_ctx,
            max(bpe_k, f16_bpe),
            max(bpe_v, f16_bpe),
            n_parallel = n_parallel,
            kv_unified = kv_unified,
            flash_attn = flash_attn,
        )
        # Off Vulkan a quantized head cache also grows the draft compute buffer by about an f16 KV
        # (A100 q4_0: KV -798 MiB, compute +896 MiB), so charge the quantized KV on top.
        if kv is not None and min(bpe_k, bpe_v) < f16_bpe and not self._is_vulkan_backend():
            kv += self._nextn_kv_bytes(
                n_ctx,
                bpe_k,
                bpe_v,
                n_parallel = n_parallel,
                kv_unified = kv_unified,
                flash_attn = flash_attn,
            )
        return kv

    def _cpu_resident_draft_bytes(
        self,
        n_ctx: int,
        *,
        drafter_path: Optional[str],
        draft_cache_type_k: Optional[str] = None,
        draft_cache_type_v: Optional[str] = None,
        n_parallel: int = 1,
        swa_full: bool = False,
        kv_unified: bool = True,
        n_ubatch: Optional[int] = None,
        flash_attn: bool = True,
        nextn_only: bool = True,
    ) -> Optional[int]:
        """A CPU-pinned drafter is charged to host RAM, since --load-mode none makes it anonymous memory; None when unpriceable so the caller abstains."""
        if not drafter_path:
            return 0
        try:
            weights = self._get_gguf_size_bytes(drafter_path)
        except Exception:
            weights = 0
        if weights <= 0:
            return None
        kv = self._mtp_draft_kv_bytes(
            n_ctx,
            drafter_path = drafter_path,
            draft_cache_type_k = draft_cache_type_k,
            draft_cache_type_v = draft_cache_type_v,
            n_parallel = n_parallel,
            swa_full = swa_full,
            kv_unified = kv_unified,
            n_ubatch = n_ubatch,
            flash_attn = flash_attn,
            nextn_only = nextn_only,
        )
        if kv is None:
            return None
        # The drafter's own context allocates its decode graph on the host here, QSA scratch included.
        db = self._draft_backend_for(drafter_path)
        ub = max(1, int(self._DEFAULT_N_UBATCH if n_ubatch is None else n_ubatch))
        qsa = (db or self)._qsa_compute_bytes_per_cell(
            ub, flash_attn = flash_attn, draft = nextn_only, n_parallel = n_parallel
        )
        return int(weights) + max(0, int(kv)) + self._MTP_DRAFT_COMPUTE_BYTES + qsa * max(0, n_ctx)

    def _estimate_mtp_overhead_bytes(
        self,
        n_ctx: int,
        *,
        spec_draft_n_max: int = 0,
        draft_cache_type_k: Optional[str] = None,
        draft_cache_type_v: Optional[str] = None,
        drafter_path: Optional[str] = None,
        draft_weights_bytes: int = 0,
        n_parallel: int = 1,
        mtp_keeps_target_ctx: bool = True,
        target_rollback: bool = True,
        swa_full: bool = False,
        kv_unified: bool = True,
        n_ubatch: Optional[int] = None,
        flash_attn: bool = True,
    ) -> Optional[int]:
        """MTP draft reserve: draft KV + drafter weights + verify state (MLA repeats target KV, hybrids add rollback); None if KV unsized, caller keeps flat fallback."""
        draft_kv = self._mtp_draft_kv_bytes(
            n_ctx,
            drafter_path = drafter_path,
            draft_cache_type_k = draft_cache_type_k,
            draft_cache_type_v = draft_cache_type_v,
            n_parallel = n_parallel,
            swa_full = swa_full,
            kv_unified = kv_unified,
            n_ubatch = n_ubatch,
            flash_attn = flash_attn,
            nextn_only = mtp_keeps_target_ctx,
        )
        weights = max(0, draft_weights_bytes)
        # MLA models under MTP keep a second f16 copy of the target KV (ctx_tgt=yes), about the size of
        # the main KV. Not charged for non-MLA MTP, separate drafters, or NextN-only contexts.
        target_ctx_copy = 0
        if (
            mtp_keeps_target_ctx
            and self._kv_lora_rank is not None
            and not _arch_mtp_skips_target_kv_copy(getattr(self, "_architecture", None))
        ):
            target_ctx_copy = self._estimate_kv_cache_bytes(
                n_ctx,
                "f16",
                n_parallel = n_parallel,
                swa_full = swa_full,
                kv_unified = kv_unified,
                n_ubatch = n_ubatch,
                flash_attn = flash_attn,
            )
        # Hybrid Mamba targets add one rollback state copy per drafted token in the target context;
        # target_rollback decides, not drafter_path.
        target_recurrent_copies = 0
        if target_rollback and spec_draft_n_max > 0:
            target_recurrent_copies = self._target_spec_state_bytes(n_parallel, spec_draft_n_max)
        spec_compute = self._mtp_draft_compute_bytes(
            n_ctx,
            drafter_path = drafter_path,
            n_ubatch = n_ubatch,
            n_parallel = n_parallel,
            spec_draft_n_max = spec_draft_n_max,
            nextn_only = mtp_keeps_target_ctx,
            flash_attn = flash_attn,
        )
        if draft_kv is None:
            total = weights + target_ctx_copy + target_recurrent_copies
            return total + spec_compute if total > 0 else None
        return draft_kv + weights + target_ctx_copy + target_recurrent_copies + spec_compute

    def _mtp_draft_compute_bytes(
        self,
        n_ctx: int,
        *,
        drafter_path: Optional[str] = None,
        n_ubatch: Optional[int] = None,
        n_parallel: int = 1,
        spec_draft_n_max: int = 0,
        nextn_only: bool = True,
        flash_attn: bool = True,
    ) -> int:
        """Draft mask and activations beyond the separately charged floor, plus target verification
        rows; uses the drafter's dimensions, or the target's for an embedded head."""
        verify_rows = self._spec_verify_rows_bytes(n_parallel, spec_draft_n_max)
        if n_ctx <= 0:
            return verify_rows
        ub = max(1, int(self._DEFAULT_N_UBATCH if n_ubatch is None else n_ubatch))
        width = self._compute_activation_width()
        db = self._draft_backend_for(drafter_path) if drafter_path else None
        if db is not None:
            draft_width = getattr(db, "_compute_activation_width", lambda: 0)()
            if draft_width > 0:
                width = draft_width + 2 * (getattr(self, "_embedding_length", None) or 0)
            if getattr(db, "_architecture", None) == "dflash" and draft_width > 0:
                # The DSpark/DFlash prompt graph grows with -ub (DeepSeek-V4.1 DSpark: 725.5 MiB at
                # 512, 2900.5 MiB at 2048).
                vocab = (
                    getattr(db, "_vocab_size", None)
                    or getattr(self, "_vocab_size", None)
                    or _ASSUMED_MAX_VOCAB
                )
                heads = (getattr(db, "_n_heads", None) or 0) * (
                    getattr(db, "_kv_key_length", None) or 0
                )
                width = max(width, 2 * vocab + 2 * heads + draft_width)
        activations = int(width * ub * 4 * self._COMPUTE_BUFFER_SAFETY)
        # The draft graph runs the indexer too: the MTP block's own rate, or a whole trunk's.
        src = db if db is not None else self
        qsa = (
            src._qsa_compute_bytes_per_cell(
                ub, flash_attn = flash_attn, draft = nextn_only, n_parallel = n_parallel
            )
            * n_ctx
        )
        spec = verify_rows + max(
            0, ub * 2 * n_ctx + qsa + activations - self._MTP_DRAFT_COMPUTE_BYTES
        )
        if getattr(db, "_architecture", None) == "dflash":
            spec = max(spec, self._DFLASH_DRAFT_COMPUTE_BYTES)
        return spec

    def _spec_verify_rows_bytes(self, n_parallel: int, spec_draft_n_max: int) -> int:
        """Target output rows for verified draft tokens, wherever the drafter runs."""
        return (
            max(1, n_parallel)
            * max(0, spec_draft_n_max)
            * self._SPEC_VERIFY_ROW_COPIES
            * (getattr(self, "_vocab_size", None) or _ASSUMED_MAX_VOCAB)
            * 4
        )

    def _mtp_reserve_note(
        self,
        reserve_bytes: int,
        *,
        n_ctx: int,
        n_parallel: int,
        n_ubatch: Optional[int],
        n_max: Optional[int],
        target_rollback: bool,
        flat_fallback: bool,
        reprice: Optional[Callable[[int, int], int]] = None,
    ) -> str:
        """Names only the dimensions that move the reserve, as judged by reprice; otherwise all of them."""
        ubatch = self._DEFAULT_N_UBATCH if n_ubatch is None else n_ubatch

        def _moves(*candidates: tuple[int, int]) -> bool:
            if reprice is None:
                return True
            try:
                # The estimator's own value, not the total: a flat fallback reports 0.
                base = reprice(n_parallel, ubatch)
                for slots, ub in candidates:
                    if reprice(slots, ub) != base:
                        return True
            except Exception:
                # Cannot answer says nothing about the dependency: keep the name.
                return True
            return False

        # Slot counts dividing the padded total price the same; the last candidate exceeds it, so moves.
        _cells = _pad_kv_cells(max(1, n_ctx)) // 256
        slots_named = _moves(
            (n_parallel + 1, ubatch),
            (n_parallel + 2, ubatch),
            (max(n_parallel + 3, n_parallel * 2), ubatch),
            (max(n_parallel + 3, _cells + 1), ubatch),
        )
        # Same padding, via the compact-SWA window: a step of one bucket always crosses.
        ubatch_named = _moves(
            (n_parallel, ubatch * 2),
            (n_parallel, max(1, ubatch // 2)),
            (n_parallel, ubatch + 256),
        )
        scales_with_n_max = bool(
            target_rollback and n_max and self._target_spec_state_bytes(n_parallel, n_max) > 0
        )
        return (
            f"MTP reserve: {reserve_bytes / (1024**3):.2f} GB "
            f"(draft KV @ {n_ctx}"
            + (f" x {n_parallel} slots" if slots_named else "")
            + (f", ubatch {ubatch}" if ubatch_named else "")
            + (f", n_max {n_max}" if scales_with_n_max else "")
            + (", flat-frac fallback" if flat_fallback else "")
            + "), "
        )

    _DEFAULT_N_UBATCH = _DEFAULT_LLAMA_N_UBATCH
    _COMPUTE_BUFFER_SAFETY = 1.10  # margin on the modelled activation width
    # Soft VRAM the modeled terms omit; charged to the fit budget on tight tiers (#6682).
    _CUDA_CONTEXT_RESERVE_BYTES = 320 * 1024 * 1024  # CUDA ctx + cuBLAS workspace (~330 MiB)
    _MMPROJ_VRAM_SAFETY = 1.4  # mmproj worst-case buffer vs file size (runtime ~1.3x)
    # Context the projector's residency is priced at: the length where fitting means no layer spills.
    _MMPROJ_FIT_FLOOR_CTX = 8192
    _MTP_DRAFT_COMPUTE_BYTES = 224 * 1024 * 1024  # MTP draft decode graph beyond its KV
    # A DFlash/DSpark draft context re-reserves a flat block graph once the drafter initialises,
    # independent of n_ctx. Measured on llama.cpp b11642, draft graph + target verify graph:
    # Nemotron 3.5 Bolt DSpark (block 8) 528.5 + 44 MiB, LiLiCorr (block 8, SWA 1024) 307 + 60 MiB.
    # The _MTP_DRAFT_COMPUTE_BYTES floor is charged beside this, so the floor is the excess over it.
    _DFLASH_DRAFT_COMPUTE_BYTES = 349 * 1024 * 1024
    # Draft depth to budget when the extras own the spec block and the probe cannot
    # read the build's own default off its --help. Shipped values are 3
    # (common_params_speculative_draft::n_max) and 16; take the deeper, since the
    # Hybrid Mamba rollback copies scale by this and under-reserving them OOMs the
    # load while over-reserving only costs context. Zero cost on any other model,
    # where the recurrent state is nil.
    _UNKNOWN_SPEC_DRAFT_N_MAX = 16
    # Vocabulary-wide float32 copies per verified draft token (logits and sampling).
    _SPEC_VERIFY_ROW_COPIES = 3
    # GGML_SCHED_MAX_COPIES input copies per device, unless pipeline parallel is disabled.
    _CTX_COMPUTE_SPLIT_MULT = 4
    # DSV4 indexer buffer the rates miss (~65.5 GiB at 1M, any KV type); else auto-fit OOMs.
    _DSV4_CTX_COMPUTE_FLAT_BYTES = 2 * 1024**3  # ctx-independent indexer scratch
    _DSV4_CTX_COMPUTE_BYTES_PER_TOK = 72000  # per token at ub=512 (~72 GiB at 1M)
    # DeepSeek-V4.1 (deepseek41): its own sparse-attention graph, far smaller than DSV4's but
    # not linear in context. Measured CUDA0 compute buffer, UD-IQ1_S with experts + Engram on
    # CPU, f16 cache: ub=512 2102 / 2198 / 3094 / 11197 MiB at 16k / 64k / 256k / 1M; ub=2048
    # 9751 / 37143 MiB at 256k / 1M. Flat + linear (rate ub-scaled) is the chord to the 1M
    # point, so it stays above every measurement (convex curve; 1M is the trained maximum).
    _DSV41_CTX_COMPUTE_FLAT_BYTES = 2 * 1024**3
    _DSV41_CTX_COMPUTE_BYTES_PER_TOK = 9600  # per token at ub=512 (~11.4 GiB at 1M)

    # Measured residual over the QSA graph terms below (llama.cpp 74e7f44, CUDA, 40- and 48-layer
    # qwen4exp shapes, 1 to 8 slots, ub 512 and 2048): ~10 B per cell per slot plus ~20 B per cell.
    _QSA_CTX_COMPUTE_SLACK_PER_SLOT = 16
    _QSA_CTX_COMPUTE_SLACK_PER_CELL = 48

    def _qsa_compute_bytes_per_cell(
        self,
        ub: int,
        *,
        flash_attn: bool = True,
        draft: bool = False,
        n_parallel: int = 1,
    ) -> int:
        """Indexer scratch per cell beyond the KQ mask; 0 unless some layer runs QSA (compress ratio > 0).

        Sized from llama.cpp's qwen4exp build_qsa_sel. Pools of ``ratio`` cells, per cell and ubatch
        token: the f16 pool mask (2 / ratio) and the f32 block scores (4 / ratio); the fused top-k
        selection mask takes the KQ mask's place at its type, so mask_rate already counts it. Per cell
        alone: the gathered f32 pooled keys (4 * key_length / ratio) and the I32 pool tables
        (4 + 4 / ratio). Graph reserve sizes the pool list for every sequence spanning the whole cache
        (cache cells / ratio * n_seq_max), so all of it scales with the slot count. The allocator reuses
        one layer's scratch for the next, so the layer and indexer head counts do not enter."""
        if getattr(self, "_architecture", None) != "qwen4exp":
            return 0
        key_len = getattr(self, "_indexer_key_length", None)
        if not key_len:
            return 0
        ratios = getattr(self, "_compress_ratios", None)
        if isinstance(ratios, list):
            # llama.cpp runs QSA per layer (compress ratio > 0): the nextn block for a draft, the trunk otherwise.
            n_trunk = (getattr(self, "_n_layers", None) or len(ratios)) - (
                getattr(self, "_nextn_predict_layers", None) or 0
            )
            ratios = ratios[n_trunk:] if draft else ratios[:n_trunk]
            ratio = max((r for r in ratios if r > 0), default = 0)
        else:
            ratio = int(ratios or 0)
        if ratio <= 0:
            return 0
        per_slot = (
            -(-(6 * ub + 4 * key_len + 4) // ratio) + 4 + self._QSA_CTX_COMPUTE_SLACK_PER_SLOT
        )
        # A non-unified cache sizes one stream's pools and stays under this; Studio launches unified.
        extra = max(1, int(n_parallel)) * per_slot + self._QSA_CTX_COMPUTE_SLACK_PER_CELL
        if not flash_attn:
            # Not measured: llama.cpp's unfused selection path builds an f32 mask plus a scatter copy.
            extra += 2 * ub
        return extra

    # Graph scratch llama.cpp adds once the routed experts run on the CPU, not tied to the context: up to
    # 435 MiB measured over the estimate below ub 2048 (40- and 48-layer qwen4exp shapes, 1 and 4 slots,
    # 32K to 256K cells); from ub 2048 the per-cell rate already covers it.
    _QSA_EXPERTS_ON_HOST_COMPUTE_BYTES = 512 * 1024 * 1024
    _QSA_EXPERTS_ON_HOST_MAX_UBATCH = 2048

    def _experts_on_host_compute_bytes(self, n_ubatch: Optional[int] = None) -> int:
        """Flat compute reserve for a placement that keeps the routed experts in host RAM; 0 off QSA."""
        ub = max(1, int(self._DEFAULT_N_UBATCH if n_ubatch is None else n_ubatch))
        if ub >= self._QSA_EXPERTS_ON_HOST_MAX_UBATCH or self._qsa_compute_bytes_per_cell(ub) <= 0:
            return 0
        return self._QSA_EXPERTS_ON_HOST_COMPUTE_BYTES

    # Inkling banded flash path, valid only with the bundled llama.cpp reserve fix: ~5.6 KiB/tok compute at ub=512; 8192 adds ~1.5x headroom.
    _INKLING_CTX_COMPUTE_BYTES_PER_TOK = 8192  # per token at ub=512
    # Dense relative-bias fallback (quantized KV disables the banded path): ~402 KiB/tok measured.
    _INKLING_CTX_COMPUTE_DENSE_BYTES_PER_TOK = 402470  # per token at ub=512
    # Inkling 2 relative bias (llama.cpp with unslothai/llama.cpp#385 and #386). Bytes per cell per ub token.
    # Banded flash path (flash attention, f16/bf16/f32 cache, head dim 64/128, ub > 32): 18 * ub per cell
    # plus a flat f32 [ub, ub, n_head] block.
    _INKLING2_BANDED_BYTES = 18
    # Dense fallback: f32 [n_kv, ub, n_head] bias, its permuted copy and an i32 [n_kv, ub] index. #385
    # chunks the rows past 2^29 elements, so this is an upper bound (exact to 32k at ub=512).
    _INKLING2_REL_BIAS_BYTES_PER_HEAD = 8
    _INKLING2_REL_INDEX_BYTES = 4
    _INKLING2_BANDED_MIN_UBATCH = 33
    # #399: iq4_nl has no f16 converter; Turing+ CUDA dequantizes q8_0/q4_0 in-tile, else f16 copy.
    _INKLING2_BANDED_QUANT_TYPES = frozenset({"q8_0", "q4_0", "q4_1", "q5_0", "q5_1"})
    _INKLING2_BANDED_TILE_TYPES = frozenset({"q8_0", "q4_0"})
    # Prompt graphs regrow the banded buffer past the reserve; fit to B200 Inkling-2-Mini at exit.
    # #399 shared-mask reserve grows 4 B/cell per ub token and leads above ~600K cells.
    _INKLING2_BANDED_RUNTIME_BYTES = 15
    _INKLING2_RUNTIME_BYTES_PER_UB = 800 * 1024
    _INKLING2_BANDED_SHARED_BYTES = 2
    _INKLING2_BANDED_SHARED_RESERVE_BYTES = 4
    # multi_seq_dense reserve, fitted to b12649-mix (_inkling2_reserve_bytes): 6 B per dense-bias
    # element, 24 B per cell per ub token, 1.75 B per chunked sliding cell, ub token and head.
    _INKLING2_DENSE_BIAS_BYTES = 6
    _INKLING2_DENSE_SWA_BYTES = 1.75
    _INKLING2_SWA_FULL_CELL_BYTES = 6
    _INKLING2_DENSE_CELL_BYTES = 24
    _INKLING2_DENSE_BLOCK_BYTES = 8
    _INKLING2_DENSE_CHUNK_ELEMS = 1 << 29
    _INKLING2_RESERVED_RUNTIME_BYTES_PER_UB = 256 * 1024
    _INKLING2_DENSE_CHUNK_MAX = 64
    _INKLING2_DENSE_TILE_ROWS = 64
    _INKLING2_SHARED_RUNTIME_BYTES_PER_UB = 1200 * 1024
    # banded_pos reserve (_inkling2_banded_pos_reserve_bytes), fitted to the fix on B200: one f16
    # KQ mask per cell and ub token, plus up to 94 KiB per ub token past the flat estimate (and
    # 48 KiB for mixed K/V types), whatever the slots, K/V type or context.
    _INKLING2_BANDED_POS_MASK_BYTES = 2
    _INKLING2_BANDED_POS_BYTES_PER_UB = 160 * 1024

    def _compute_activation_width(self) -> int:
        """Widest dense, expert or recurrent block plus per-layer embeddings, floored at 12 * n_embd."""

        def dim(name: str) -> int:
            return getattr(self, name, None) or 0

        n_embd = dim("_embedding_length")
        if n_embd <= 0:
            return 0

        widths = [12 * n_embd]
        if dim("_feed_forward_length") > 0:
            widths.append(4 * dim("_feed_forward_length"))
        n_used = dim("_expert_used_count")
        # Granite 4.0 H writes its expert width as feed_forward_length.
        n_ff_exp = dim("_expert_feed_forward_length") or (
            dim("_feed_forward_length") if dim("_n_experts") else 0
        )
        if n_used > 0 and n_ff_exp > 0:
            shared = dim("_expert_shared_feed_forward_length") or (
                n_ff_exp * dim("_expert_shared_count")
            )
            # Nemotron 3.5 routes experts through a moe_latent_size projection.
            n_embd_exp = dim("_moe_latent_size") or n_embd
            widths.append(n_used * (2 * n_embd_exp + 3 * n_ff_exp) + 3 * shared)
        inner = dim("_ssm_inner_size")
        if inner > 0:
            conv_in = inner + 2 * (dim("_ssm_group_count") or 1) * dim("_ssm_state_size")
            widths.append(4 * conv_in)
        per_layer_input = dim("_embedding_length_per_layer_input") * dim("_n_layers")
        # Attention residuals keep every block output live; a depth mix holds 3 (blocks + 1) copies.
        res_blocks = 0
        block_size = dim("_attn_res_block_size")
        if block_size > 0 and dim("_n_layers") > 0:
            res_blocks = -(-dim("_n_layers") // block_size)
            widths.append(3 * (res_blocks + 1) * n_embd)
        return max(widths) + per_layer_input + res_blocks * n_embd

    def _estimate_compute_buffer_bytes(
        self,
        *,
        n_ubatch: Optional[int] = None,
        n_parallel: int = 1,
        per_device_tensor: bool = False,
        vocab_ceiling: Optional[int] = None,
    ) -> int:
        """Per-device compute-graph bytes not growing with context; output rows min(ubatch, slots) in newer llama.cpp, else ubatch; MTP verify rows go in MTP reserve."""
        width = self._compute_activation_width()
        n_vocab = self._vocab_size or vocab_ceiling or 0
        if width <= 0 or n_vocab <= 0:
            return 0
        ub = max(
            1,
            int(self._DEFAULT_N_UBATCH if n_ubatch is None else n_ubatch),
        )
        par = max(1, int(n_parallel))
        activations = width * ub * 4
        if self.is_embedding_gguf:
            outputs = (self._embedding_length or 0) * ub * 4
        elif getattr(self, "_reserves_micro_batch_outputs", False):
            # Before llama.cpp#23861: a row for every micro-batch token, once.
            outputs = n_vocab * ub * 4
        else:
            outputs = n_vocab * min(ub, par) * 4
        swa_mask = 0
        sliding_window = self._effective_sliding_window()
        if sliding_window > 0:
            swa_mask = _pad_kv_cells(sliding_window * par + ub) * ub * 2
        # A recurrent block works on every slot's state at once.
        inner = getattr(self, "_ssm_inner_size", None) or 0
        recurrent = 0
        if inner > 0:
            state = getattr(self, "_ssm_state_size", None) or 0
            conv_in = inner + 2 * (getattr(self, "_ssm_group_count", None) or 1) * state
            recurrent = par * (inner * state + 3 * conv_in) * 4
        return int((activations + outputs + recurrent) * self._COMPUTE_BUFFER_SAFETY + swa_mask)

    def _effective_sliding_window(self) -> int:
        """The sliding window when some layer really slides, else 0. Phi-4-mini
        declares a 262144 window over a 131072 context and no pattern, which bounds
        nothing."""
        window = getattr(self, "_sliding_window", None) or 0
        if window <= 0:
            return 0
        pattern = getattr(self, "_sliding_window_pattern", None)
        if pattern is not None:
            return window if any(pattern) else 0
        context = getattr(self, "_context_length", None) or 0
        return window if not context or window < context else 0

    def _expand_loop_slots(self) -> None:
        """Expand a looped GGUF's physical layers to the cache slots llama.cpp allocates.

        The file stores each physical layer once; the core [start, end) runs `count` times and every run after
        the first gets its own slots after the physical ones (slot n_phys + k maps to start + k % (end - start)).
        Weights stay counted once (the file size); KV and state follow the slots, as for the visit-indexed layout.
        """
        start, end, count = self._loop_start, self._loop_end, self._loop_count
        n_phys = self._n_layers
        if not (
            n_phys
            and count
            and count > 1
            and start is not None
            and end
            and 0 <= start < end <= n_phys
        ):
            return
        span = end - start
        if n_phys + (count - 1) * span > _GGUF_MAX_LAYERS:
            return
        phys = list(range(n_phys)) + [start + k % span for k in range((count - 1) * span)]
        for attr in (
            "_n_kv_heads_by_layer",
            "_n_heads_by_layer",
            "_feed_forward_length_by_layer",
            "_sliding_window_pattern",
        ):
            values = getattr(self, attr, None)
            if values is not None and len(values) == n_phys:
                setattr(self, attr, [values[p] for p in phys])
        self._n_layers = len(phys)
        self._n_weight_layers = n_phys

    def _count_loop_weight_layers(self) -> None:
        """Visit-indexed looped GGUF: block_count counts slots; -ngl/-ts/--n-cpu-moe count physical
        layers (llama_model_n_layer_weights); KV keeps slots, offload drops repeats."""
        start, end, count = self._loop_start, self._loop_end, self._loop_count
        n_slots = self._n_layers
        if not (n_slots and count and count > 1 and start is not None and end and 0 <= start < end):
            return
        n_phys = n_slots - (count - 1) * (end - start)
        if end <= n_phys:
            self._n_weight_layers = n_phys

    @property
    def n_weight_layers(self) -> Optional[int]:
        """Layers -ngl / -ts / --n-cpu-moe count: the physical layers of a looped GGUF, else block_count."""
        return getattr(self, "_n_weight_layers", None) or self._n_layers

    def _inkling2_bias_heads(self) -> int:
        """Query heads of the widest full-attention layer, the layers whose bias spans the context."""
        by_layer = getattr(self, "_n_heads_by_layer", None) or []
        pattern = getattr(self, "_sliding_window_pattern", None) or []
        full = [h for i, h in enumerate(by_layer) if not (i < len(pattern) and pattern[i])]
        heads = max(full or by_layer or [0]) or getattr(self, "_n_heads", None)
        return heads or max(1, (self._embedding_length or 0) // 64)

    def _attention_dequant_width(self) -> int:
        """K+V elements per cell copied to f16 from a quantized cache, from the widest global layer (SWA does not scale with context); MLA has K only."""
        n_heads = getattr(self, "_n_heads", None)
        n_kv = getattr(self, "_n_kv_heads", None) or n_heads
        kv_lora_rank = getattr(self, "_kv_lora_rank", None)
        key_len = getattr(self, "_kv_key_length", None)
        val_len = getattr(self, "_kv_value_length", None)
        if kv_lora_rank is not None:
            rope_dim = getattr(self, "_key_length_mla", None) or 64
            return (getattr(self, "_n_kv_heads", None) or 1) * (key_len or kv_lora_rank + rope_dim)
        if key_len is None or val_len is None:
            if not (n_heads and n_kv):
                return getattr(self, "_embedding_length", None) or 0
            return 2 * n_kv * self._legacy_head_dim()
        by_layer = getattr(self, "_n_kv_heads_by_layer", None)
        pattern = (
            getattr(self, "_sliding_window_pattern", None)
            if getattr(self, "_sliding_window", None)
            else None
        )
        widest = 0
        for i, heads in enumerate(by_layer or ()):
            if not (pattern is not None and i < len(pattern) and pattern[i]):
                widest = max(widest, heads)
        return (widest or n_kv or 1) * (key_len + val_len)

    def _inkling2_banded_terms(
        self,
        n_ctx: int,
        ub: int,
        cache_type_kv: Optional[str],
        *,
        flash_attn: bool = True,
        split_extra: int = 0,
    ) -> Optional[tuple[int, int, int]]:
        """Banded scratch as (reserve, post-prompt regrowth, fixed); None off the banded path."""
        n_head = self._inkling2_bias_heads()
        head_dim = getattr(self, "_kv_key_length", None) or 128
        kv_type = (cache_type_kv or "f16").strip().lower()
        build = self._inkling2_banded()
        quantized = _kv_bytes_per_elem(kv_type) < 2.0
        if quantized:
            type_ok = build.quant_kv and kv_type in self._INKLING2_BANDED_QUANT_TYPES
        else:
            type_ok = kv_type in ("f16", "bf16", "f32")
        banded = (
            flash_attn
            and type_ok
            # Metal, Vulkan and SYCL have no banded kernel; unknown keeps the CUDA pricing.
            and (build.backend is None or build.backend in _INKLING2_BANDED_BACKENDS)
            and head_dim in (64, 128)
            and ub >= self._INKLING2_BANDED_MIN_UBATCH
        )
        if not banded:
            return None
        block = 4 * n_head * ub * ub
        if not build.quant_kv:
            reserve = (self._INKLING2_BANDED_BYTES * ub + split_extra) * n_ctx
            regrown = (
                self._INKLING2_BANDED_RUNTIME_BYTES * ub + split_extra
            ) * n_ctx + self._INKLING2_RUNTIME_BYTES_PER_UB * ub
            return reserve, regrown, block
        copy = 0
        if quantized and not (build.tile_kv and kv_type in self._INKLING2_BANDED_TILE_TYPES):
            copy = self._attention_dequant_width() * 2
        reserve = (self._INKLING2_BANDED_SHARED_RESERVE_BYTES * ub + split_extra) * n_ctx
        regrown = (
            self._INKLING2_BANDED_SHARED_BYTES * ub + split_extra
        ) * n_ctx + self._INKLING2_SHARED_RUNTIME_BYTES_PER_UB * ub
        return reserve, regrown, copy * n_ctx + block

    # Lower bound of llama.cpp's load-time Inkling 2 reserve, fitted under all Inkling-2-Mini CUDA
    # readings (ub 512-2048, 32K-1M cells) in units of Mini's activation estimate; #399 holds the
    # larger of a floor and the 4 B/cell shared mask, older builds the activations plus 16 B/cell.
    _INKLING2_FIT_ACT_MIB_PER_UB = 0.362
    _INKLING2_FIT_RESERVE_ACT_FLOOR = 1.3
    _INKLING2_FIT_RESERVE_ACT_BASE = 0.2
    _INKLING2_FIT_RESERVE_MASK_BYTES = 4
    _INKLING2_FIT_LEGACY_RESERVE_ACT = 1.2
    _INKLING2_FIT_LEGACY_RESERVE_BYTES = 16
    # Runtime floor for the margin only: the banded estimate reads under the measured runtime
    # past ~262K cells at ub 2048 (524K: 5572 vs 5836 MiB).
    _INKLING2_FIT_RUNTIME_ACT = 4.4
    _INKLING2_FIT_RUNTIME_MASK_BYTES = 2.6

    def _inkling2_dense_bias_elems(self, n_ctx: int, ub: int, n_head: int) -> int:
        """n_kv x rows of one dense-bias chunk; llama.cpp drops rows at each 2^29-element budget.
        This bound never falls as the context grows (context searches assume monotone memory)."""
        n_kv = max(1, (n_ctx + 255) // 256 * 256)
        tile = self._INKLING2_DENSE_TILE_ROWS
        tiles = -(-ub // tile)
        min_rows = min(ub, max(tile, -(-tiles // self._INKLING2_DENSE_CHUNK_MAX) * tile))
        budget = self._INKLING2_DENSE_CHUNK_ELEMS // max(1, n_head)
        return max(min(n_kv * ub, budget), n_kv * min_rows)

    def _inkling2_reserve_bytes(
        self,
        n_ctx: int,
        ub: int,
        cache_type_kv: Optional[str],
        *,
        split_extra: int = 0,
        n_parallel: int = 1,
        swa_full: bool = False,
    ) -> int:
        """multi_seq_dense scratch on the banded path; prompts only grow the CUDA pool past it."""
        n_head = self._inkling2_bias_heads()
        kv_type = (cache_type_kv or "f16").strip().lower()
        fixed = (
            self._INKLING2_DENSE_BLOCK_BYTES * n_head * ub * ub
            + self._INKLING2_RESERVED_RUNTIME_BYTES_PER_UB * ub
        )
        if n_parallel <= 1:
            # The banded mask, or a small ubatch's f32 dense bias and permuted copy over the cache.
            rows = min(ub, self._INKLING2_BANDED_MIN_UBATCH - 1)
            dense = 2 * 4 * n_head * rows
            if kv_type != "f16":
                dense += self._attention_dequant_width() * 2
            banded = (
                self._INKLING2_BANDED_SHARED_RESERVE_BYTES
                if self._inkling2_banded().quant_kv
                else self._INKLING2_BANDED_BYTES
            ) * ub
            per_cell = max(dense, banded) + split_extra
            if swa_full:
                # The sliding layers' mask and distances span the full cache too.
                per_cell += self._INKLING2_SWA_FULL_CELL_BYTES * ub
            return int(per_cell * n_ctx + fixed)
        # Several slots: chunked dense bias; a sliding cache adds its own unless smaller.
        window = self._effective_sliding_window()
        n_swa = 0
        if window > 0:
            n_swa = (
                n_ctx
                if swa_full
                else min(n_ctx, _pad_kv_cells(window * max(1, int(n_parallel)) + ub))
            )
            if n_swa * ub <= self._INKLING2_DENSE_CHUNK_ELEMS // max(1, n_head):
                n_swa = 0
        elems = self._inkling2_dense_bias_elems(n_ctx, ub, n_head)
        if n_swa:
            elems += self._inkling2_dense_bias_elems(n_swa, ub, n_head)
        return int(
            (self._INKLING2_DENSE_CELL_BYTES * ub + split_extra) * (n_ctx + n_swa)
            + self._INKLING2_DENSE_BIAS_BYTES * n_head * elems
            + self._INKLING2_DENSE_SWA_BYTES * ub * n_head * n_swa
            + fixed
        )

    def _inkling2_banded_pos_reserve_bytes(
        self,
        n_ctx: int,
        ub: int,
        *,
        split_extra: int = 0,
        swa_full: bool = False,
    ) -> int:
        """banded_pos context scratch, any slots and K/V type: f16 KQ mask over the padded cache
        (sliding layers too with --swa-full) plus per-ubatch remainder the flat estimate omits."""
        masks = 2 if swa_full and self._effective_sliding_window() > 0 else 1
        n_kv = _pad_kv_cells(n_ctx)
        return int(
            (self._INKLING2_BANDED_POS_MASK_BYTES * ub + split_extra) * n_kv * masks
            + self._INKLING2_BANDED_POS_BYTES_PER_UB * ub
        )

    def _inkling2_fit_regrowth_mib(
        self,
        n_ctx: int,
        n_ubatch: Optional[int],
        cache_type_kv: Optional[str],
        *,
        flash_attn: bool = True,
        n_parallel: int = 1,
        n_ctx_max: Optional[int] = None,
    ) -> int:
        """Buffer growth past the load-time reserve after the first prompt: runtime estimate less a
        lower bound of it; the fitter measures only the reserve, so --fit on launch keeps this
        free in --fit-target; with n_ctx_max, the largest growth over n_ctx..n_ctx_max."""
        if getattr(self, "_architecture", None) not in _INKLING2_ARCHS or n_ctx <= 0:
            return 0
        if not (self._embedding_length or 0) > 0:
            return 0
        ub = max(1, int(self._DEFAULT_N_UBATCH if n_ubatch is None else n_ubatch))
        if self._inkling2_banded_terms(n_ctx, ub, cache_type_kv, flash_attn = flash_attn) is None:
            return 0
        build = self._inkling2_banded()
        if build.banded_pos or (build.multi_seq_dense and build.build_known):
            # The reserve holds the worst-case masks (at most 18 MiB more after DSpark drafts at
            # 128K), only the CUDA pool grows; markers identify the fix without a build number.
            return math.ceil(self._INKLING2_RESERVED_RUNTIME_BYTES_PER_UB * ub / (1024 * 1024))
        # Mini's activation estimate as a fixed scale, so the growth tracks ub and context
        # like #18919's runtime term instead of a larger model's own activations.
        act = self._INKLING2_FIT_ACT_MIB_PER_UB * ub * 1024 * 1024
        legacy = not self._inkling2_banded().quant_kv
        ctxs = {n_ctx}
        if n_ctx_max and n_ctx_max > n_ctx:
            ctxs.add(n_ctx_max)
            ctxs.update(1 << k for k in range(10, 25) if n_ctx < (1 << k) < n_ctx_max)
            if not legacy:
                # Growth peaks where the shared mask overtakes the activation floor.
                knee = int(
                    (self._INKLING2_FIT_RESERVE_ACT_FLOOR - self._INKLING2_FIT_RESERVE_ACT_BASE)
                    * act
                    / (self._INKLING2_FIT_RESERVE_MASK_BYTES * ub)
                )
                if n_ctx < knee < n_ctx_max:
                    ctxs.add(knee)

        def growth(ctx: int) -> int:
            # Banded terms: an unknown build may be b12631-mix, and the dense reserve inflates it.
            reserved, regrown, fixed = self._inkling2_banded_terms(
                ctx, ub, cache_type_kv, flash_attn = flash_attn
            )
            if legacy:
                # Older builds: #18919's 18 B/cell reserve is a planner bound overtaking the 15
                # B/cell runtime rate at long contexts, so only the runtime term can grow past it.
                scratch = regrown + fixed
            else:
                scratch = max(reserved, regrown) + fixed
            runtime = max(
                act + scratch,
                self._INKLING2_FIT_RUNTIME_ACT * act
                + self._INKLING2_FIT_RUNTIME_MASK_BYTES * ub * ctx,
            )
            if legacy:
                reserve = (
                    self._INKLING2_FIT_LEGACY_RESERVE_ACT * act
                    + self._INKLING2_FIT_LEGACY_RESERVE_BYTES * ub * ctx
                )
            else:
                reserve = max(
                    self._INKLING2_FIT_RESERVE_ACT_FLOOR * act,
                    self._INKLING2_FIT_RESERVE_ACT_BASE * act
                    + self._INKLING2_FIT_RESERVE_MASK_BYTES * ub * ctx,
                )
            return math.ceil(max(0.0, runtime - reserve) / (1024 * 1024))

        return max(growth(c) for c in ctxs)

    def _compute_buffer_ctx_bytes(
        self,
        n_ctx: int,
        n_ubatch: Optional[int] = None,
        cache_type_kv: Optional[str] = None,
        *,
        layer_split: bool = False,
        flash_attn: bool = True,
        n_parallel: int = 1,
        swa_full: bool = False,
    ) -> int:
        """Per-device scratch: KQ mask, dequant; without flash attention, f32 scores and mask."""
        n_embd = self._embedding_length or 0
        if n_embd <= 0 or n_ctx <= 0:
            return 0
        ub = max(
            1,
            int(self._DEFAULT_N_UBATCH if n_ubatch is None else n_ubatch),
        )
        # One KQ mask copy, f16 with FA, f32 without. Rates below include one; a split adds copies.
        mask_rate = ub * (2 if flash_attn else 4)
        split_extra = (self._CTX_COMPUTE_SPLIT_MULT - 1) * mask_rate if layer_split else 0
        if getattr(self, "_architecture", None) == "deepseek4":
            # DSV4: flat + linear, ub-scaled, any KV type. No split_extra: 72000 already covers the mask copies.
            ub_scale = ub / self._DEFAULT_N_UBATCH
            return int(
                self._DSV4_CTX_COMPUTE_FLAT_BYTES
                + self._DSV4_CTX_COMPUTE_BYTES_PER_TOK * n_ctx * ub_scale
            )
        if getattr(self, "_architecture", None) == "deepseek41":
            # DSV4.1 sparse-attention buffer is flat + linear, ub-scaled; unlike deepseek4 its rate
            # has ~4% headroom at 1M, so a layer split adds extra mask copies like other archs.
            ub_scale = ub / self._DEFAULT_N_UBATCH
            per_tok = self._DSV41_CTX_COMPUTE_BYTES_PER_TOK * ub_scale + split_extra
            flat = self._DSV41_CTX_COMPUTE_FLAT_BYTES
            if not flash_attn:
                # Dense branch: f32 KQ scores [window + n_comp, ub, n_head]. Layer score sizes
                # differ, so the allocator fragments and keeps two copies live (one undercounts).
                n_head = getattr(self, "_n_heads", None) or max(1, n_embd // 64)
                score_rate = 2 * ub * n_head * 4
                window_cells = _pad_kv_cells(
                    self._effective_sliding_window() * max(1, int(n_parallel)) + ub
                )
                # The measured rate holds one f16 KQ mask; here it is f32.
                per_tok += score_rate + ub * 2
                flat += score_rate * window_cells
            return int(flat + per_tok * n_ctx)
        if getattr(self, "_architecture", None) == "inkling":
            ub_scale = ub / self._DEFAULT_N_UBATCH
            # A quantized KV forces the dense fallback (~402 KiB/tok); size for it so the server loads.
            if cache_type_kv and _kv_bytes_per_elem(cache_type_kv) < 2.0:
                rate = self._INKLING_CTX_COMPUTE_DENSE_BYTES_PER_TOK
            else:
                # Banded flash path (see constants): linear, ub-scaled.
                rate = self._INKLING_CTX_COMPUTE_BYTES_PER_TOK
            # Both paths allocate the mask, and 8192 has too little headroom to absorb a split.
            return int(rate * n_ctx * ub_scale + split_extra * n_ctx)
        if getattr(self, "_architecture", None) in _INKLING2_ARCHS:
            # Sliding layers' smaller bias reuses this allocation.
            n_head = self._inkling2_bias_heads()
            banded = self._inkling2_banded_terms(
                n_ctx, ub, cache_type_kv, flash_attn = flash_attn, split_extra = split_extra
            )
            if banded is not None:
                if self._inkling2_banded().banded_pos:
                    return self._inkling2_banded_pos_reserve_bytes(
                        n_ctx, ub, split_extra = split_extra, swa_full = swa_full
                    )
                if self._inkling2_banded().multi_seq_dense:
                    return self._inkling2_reserve_bytes(
                        n_ctx,
                        ub,
                        cache_type_kv,
                        split_extra = split_extra,
                        n_parallel = n_parallel,
                        swa_full = swa_full,
                    )
                reserve, regrown, fixed = banded
                return int(max(reserve, regrown) + fixed)
            per_tok = (
                mask_rate
                + split_extra
                + ub
                * (self._INKLING2_REL_BIAS_BYTES_PER_HEAD * n_head + self._INKLING2_REL_INDEX_BYTES)
            )
            if not flash_attn:
                per_tok += ub * n_head * 4
            return int(per_tok * n_ctx)
        per_tok = mask_rate + self._qsa_compute_bytes_per_cell(
            ub, flash_attn = flash_attn, n_parallel = n_parallel
        )
        if _kv_bytes_per_elem(cache_type_kv) < 2.0:
            # Quantized cache: the f16 K/V copy, independent of the micro-batch.
            per_tok += self._attention_dequant_width() * 2
        if not flash_attn:
            n_head = getattr(self, "_n_heads", None) or max(1, n_embd // 64)
            per_tok += ub * n_head * 4
            if getattr(self, "_kv_lora_rank", None) is not None:
                # MLA decompresses an f32 copy of the latent cache to attend over it.
                per_tok += self._attention_dequant_width() * 4
        # Scheduler copies replicate masks and hidden states, not dequant scratch.
        split_fixed = 0
        if layer_split:
            split_fixed = self._CTX_COMPUTE_SPLIT_MULT * n_embd * ub * 4
            sliding_window = self._effective_sliding_window()
            if sliding_window > 0:
                swa_cells = _pad_kv_cells(sliding_window * max(1, int(n_parallel)) + ub)
                split_fixed += (self._CTX_COMPUTE_SPLIT_MULT - 1) * swa_cells * mask_rate
        return int((per_tok + split_extra) * n_ctx + split_fixed)

    def _slots_that_fit_on_gpu(
        self,
        n_parallel: int,
        effective_ctx: int,
        gpus: list[tuple[int, int]],
        total_by_idx: Optional[dict[int, int]],
        base_footprint_bytes: int,
        cache_type_kv: Optional[str],
        pin_fraction: float,
        per_device_overhead_bytes: int,
        min_gpus: int,
        n_ubatch: Optional[int] = None,
        swa_full: bool = False,
        kv_unified: bool = True,
        flash_attn: bool = True,
        split_extra_bytes: int = 0,
        split_extra_for_slots: Optional[Callable[[int], int]] = None,
        ubatch_for_slots: Optional[Callable[[int], Optional[int]]] = None,
        mtp_bytes_for_slots: Optional[Callable[[int, Optional[int]], int]] = None,
        ctx_compute_for_slots: Optional[Callable[[int], int]] = None,
        ctx_checkpoints: int = 0,
        include_requested: bool = False,
        exact: bool = False,
        integrated: frozenset = frozenset(),
        discrete_host_only_bytes: int = 0,
        prefer_discrete: bool = True,
        discount_prefixes: frozenset = frozenset(),
        shared_gpu_ids: Optional[Iterable[int]] = None,
    ) -> tuple[Optional[list[int]], bool, int]:
        """Largest serving-slot count that fits fully on GPU, so Unsloth keeps the model on
        GPU (-ngl -1) instead of --fit on, which offloads layers to host and collapses decode
        ~3x (oobabooga #6718). The search runs over [1, n_parallel) by default, or over
        [1, n_parallel] when ``include_requested`` is set. ``base_footprint_bytes`` is the
        slot-independent footprint (weights + soft overhead + context-linear compute,
        minus the folded compute buffer); each candidate re-adds the slot-sized compute buffer
        and KV, then re-selects GPUs like the explicit-context path -- ``split_extra_bytes``
        included, so a multi-GPU candidate is re-checked at the split rate. Returns
        (gpu_indices, use_fit=False, slots) for the largest fitting count, else (None, True,
        n_parallel). Unit-testable with synthetic VRAM maps.
        ``exact`` stops after the first candidate, for a caller that accepts only
        ``n_parallel`` itself and would re-price every lower count just to discard it.
        ``ctx_checkpoints`` mirrors --ctx-checkpoints: N host-RAM snapshots per slot,
        passed only when the GPUs share that pool (unified memory), else 0.
        ``integrated``: the discrete-tier attempt is priced without the checkpoints and
        without ``discrete_host_only_bytes`` (e.g. a CPU-pinned projector on a shared pool);
        ``gpus`` already narrowed to discrete cards of a mixed pool are priced that way outright.
        ``prefer_discrete`` False (explicit device pick) skips the tier, keeping that pricing.
        ``ubatch_for_slots`` re-derives the micro-batch per candidate: the emitted
        --batch-size is raised to max(slots, 2), and llama.cpp caps the micro-batch
        against it, so a batch below the requested slot count shrinks as the candidates
        do. Holding it at the requested count made a fitting candidate look too big and
        dropped the load to --fit offload.
        ``mtp_bytes_for_slots(slots, ubatch)`` does the same for the MTP reserve, which is
        NOT slot-independent: compact SWA scales its window allowance by the slot count
        under kv_unified and adds one micro-batch, and an MLA target with recurrent (KDA)
        layers charges per slot. It takes the candidate micro-batch as well as the slot
        count, since a reduced candidate lowers the batch floor and so the ubatch too;
        pricing the reserve at the requested pair over-charged every candidate, so one that
        fits could be rejected and the load kept --fit. ``split_extra_for_slots(slots)``
        re-prices the split step, whose sliding-window masks also scale with slots.
        ``ctx_compute_for_slots(slots)`` adds the per-candidate context compute, which the caller
        then leaves out of ``base_footprint_bytes`` and ``per_device_overhead_bytes``."""
        for slots in range(n_parallel if include_requested else n_parallel - 1, 0, -1):
            _ub = ubatch_for_slots(slots) if ubatch_for_slots else n_ubatch
            _cc = ctx_compute_for_slots(slots) if ctx_compute_for_slots else 0
            cb = self._estimate_compute_buffer_bytes(
                n_ubatch = _ub, n_parallel = slots, per_device_tensor = False
            )
            if cb <= 0:
                cb = self._TENSOR_PARALLEL_BUFFER_RESERVE_MIB * 1024 * 1024

            def _kv(ckpts: int) -> int:
                return self._estimate_kv_cache_bytes(
                    effective_ctx,
                    cache_type_kv,
                    n_parallel = slots,
                    swa_full = swa_full,
                    kv_unified = kv_unified,
                    n_ubatch = _ub,
                    ctx_checkpoints = ckpts,
                    flash_attn = flash_attn,
                )

            kv = _kv(ctx_checkpoints)
            total = (
                base_footprint_bytes
                + _cc
                + cb
                + (mtp_bytes_for_slots(slots, _ub) if mtp_bytes_for_slots else 0)
                + kv
            )
            # Checkpoints and host-only bytes sit in host RAM, which a dGPU does not draw on.
            discrete_total = None
            if integrated and (ctx_checkpoints or discrete_host_only_bytes):
                discrete_total = (
                    total - discrete_host_only_bytes - (kv - _kv(0) if ctx_checkpoints else 0)
                )
                # Devices already narrowed to dGPUs of a mixed pool (the slot re-fit).
                if all(g[0] not in integrated for g in gpus):
                    total = discrete_total
            gpu_indices, use_fit = self._select_gpus_split_aware(
                total,
                gpus,
                usable_fraction = pin_fraction,
                total_by_idx = total_by_idx,
                per_device_overhead_bytes = per_device_overhead_bytes + _cc,
                min_gpus = min_gpus,
                split_extra_bytes = (
                    split_extra_for_slots(slots) if split_extra_for_slots else split_extra_bytes
                ),
                integrated = integrated,
                discrete_size_bytes = discrete_total,
                prefer_discrete = prefer_discrete,
                discount_prefixes = discount_prefixes,
                shared_gpu_ids = shared_gpu_ids,
            )
            if not use_fit:
                return gpu_indices, False, slots
            if exact:
                break
        return None, True, n_parallel

    def _fit_context_to_vram(
        self,
        requested_ctx: int,
        available_mib: int,
        model_size_bytes: int,
        cache_type_kv: Optional[str] = None,
        min_ctx: int = 8192,
        *,
        swa_full: bool = False,
        n_parallel: int = 1,
        kv_unified: bool = True,
        n_ubatch: Optional[int] = None,
        ctx_checkpoints: int = 0,
        flash_attn: bool = True,
        kv_on_gpu: bool = True,
        mtp_engaged: bool = False,
        # True only for an absolute budget already summed across cards.
        pooled: bool = False,
        mtp_overhead_fn: Optional[Callable[[int], int]] = None,
        compute_ctx_bytes_fn: Optional[Callable[[int], int]] = None,
        budget_frac: Optional[float] = None,
        total_mib: Optional[int] = None,
    ) -> int:
        """Return the largest context length that fits in GPU VRAM.

        Budget caps occupancy at ``_CTX_FIT_VRAM_FRACTION`` of the card: an
        absolute ``free - (1 - frac) * total`` when ``total_mib`` is given, else
        ``free * frac``. Weights alone over budget returns ``requested_ctx``.

        ``kv_on_gpu`` mirrors ``--kv-offload`` (default on); when False the KV
        cache lives in CPU RAM and the requested context is honored verbatim.
        Other keyword args mirror ``_estimate_kv_cache_bytes``; pass ``ctx_checkpoints``
        only against a unified-memory budget, since the snapshots live in host RAM.

        ``mtp_engaged`` reserves extra VRAM for the MTP draft model's KV cache +
        compute buffers, else tight tiers (e.g. 32 GB) spill to a slower path.
        """
        if not self._can_estimate_kv():
            logger.debug(
                "Skipping context fit because KV cache metadata is unavailable",
                requested_ctx = requested_ctx,
                available_mib = available_mib,
            )
            return requested_ctx

        # KV lives off-GPU: no VRAM accounting needed for the cache itself.
        if not kv_on_gpu:
            return requested_ctx

        kv_kwargs = dict(
            swa_full = swa_full,
            n_parallel = n_parallel,
            kv_unified = kv_unified,
            n_ubatch = n_ubatch,
            ctx_checkpoints = ctx_checkpoints,
            flash_attn = flash_attn,
        )

        # A byte-accurate mtp_overhead_fn supersedes the flat fraction.
        if budget_frac is None:
            flat_mtp = mtp_engaged and mtp_overhead_fn is None
            budget_frac = _active_vram_fraction() - (_MTP_VRAM_RESERVE_FRAC if flat_mtp else 0.0)
        # Absolute reserve off total when known, else fraction-of-free; clamp >=0.
        budget_mib = _vram_usable_mib(
            available_mib,
            total_mib or 0,
            budget_frac,
            pooled = pooled,
            sysmem_fallback = LlamaCppBackend._sysmem_fallback_risk(),
        )
        if total_mib is not None and total_mib > 0:
            budget_mib = max(0.0, budget_mib)
        budget_bytes = budget_mib * 1024 * 1024
        model_footprint = model_size_bytes

        def _mtp_at(ctx: int) -> int:
            return mtp_overhead_fn(ctx) if mtp_overhead_fn is not None else 0

        def _cc_at(ctx: int) -> int:
            # Context-linear compute growth; model_footprint's flat term covers only ctx -> 0.
            return compute_ctx_bytes_fn(ctx) if compute_ctx_bytes_fn is not None else 0

        kv = self._estimate_kv_cache_bytes(requested_ctx, cache_type_kv, **kv_kwargs)
        if model_footprint + kv + _mtp_at(requested_ctx) + _cc_at(requested_ctx) <= budget_bytes:
            return requested_ctx

        # Weights + compute buffer alone exceed budget -- reducing ctx can't help.
        if model_footprint >= budget_bytes:
            logger.debug(
                "Model footprint exceeds GPU budget before KV cache",
                requested_ctx = requested_ctx,
                available_mib = available_mib,
                model_size_gb = round(model_footprint / (1024**3), 2),
            )
            return requested_ctx

        # Binary search for max context that fits (KV + MTP draft reserve at that ctx)
        remaining = budget_bytes - model_footprint
        effective_min = min(min_ctx, requested_ctx)
        lo, hi = effective_min, requested_ctx
        best = effective_min
        while lo <= hi:
            mid = (lo + hi) // 2
            kv = self._estimate_kv_cache_bytes(mid, cache_type_kv, **kv_kwargs)
            if kv + _mtp_at(mid) + _cc_at(mid) <= remaining:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        # Round down to nearest 256 for alignment, never above requested_ctx
        best = (best // 256) * 256
        best = max(effective_min, best)
        best = min(best, requested_ctx)
        return best
