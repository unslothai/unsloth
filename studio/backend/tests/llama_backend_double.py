# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Optional

from models.inference import _InferenceRuntimeFields

_RUNTIME_FIELDS = frozenset(_InferenceRuntimeFields.model_fields)


class FakeLlamaCppBackend:
    is_loaded = True
    model_identifier = "test/model.gguf"
    is_vision = False
    supports_tools = False
    # None matches the real unloaded value.
    context_length: Optional[int] = None

    is_diffusion = False
    supports_reasoning = False
    reasoning_always_on = False
    reasoning_style = "enable_thinking"
    reasoning_effort_levels: list = []
    reasoning_budget = -1
    reasoning_budget_message = ""
    supports_preserve_thinking = False
    cache_type_kv_auto_stepped = False
    tensor_parallel = False
    gpu_memory_mode = "auto"
    gpu_layers = -1
    n_cpu_moe = 0
    n_moe_layers = 0
    gpu_backend_unavailable = False
    gpu_backend_error = None
    offload_overridden = False
    _is_audio = False
    _has_audio_input = False
    _has_video_input = False
    _disable_vision = False
    _vision_disabled_by_user = False
    _requested_reasoning_budget = -1
    _requested_reasoning_budget_message = ""
    reasoning_budget_without_reload = False
    requested_spec_mode = None
    requested_parallel_slots = 1
    effective_parallel_slots = 1
    requested_n_ctx = 0
    requested_extra_args = None
    spec_fallback_reason = None
    spec_drafter_kind = None
    last_load_warning = None

    def audio_tokens(self, *_args):
        return None

    def video_tokens(self, *_args):
        return None

    def __getattr__(self, name):
        """A blanket None would hide callers' defaults."""
        if name not in _RUNTIME_FIELDS:
            raise AttributeError(name)
        try:
            return object.__getattribute__(self, f"_{name}")
        except AttributeError:
            return None
