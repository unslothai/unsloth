# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Status reports the KV cache type llama-server runs, flag or not."""


def test_served_kv_reports_what_llama_server_runs_even_without_a_studio_flag():
    from types import SimpleNamespace

    from routes.inference import _served_cache_type_kv

    def backend(pair, loaded = True):
        return SimpleNamespace(is_loaded = loaded, is_diffusion = False, _effective_cache_types = pair)

    assert _served_cache_type_kv(backend(("f16", "f16"))) == "f16"
    assert _served_cache_type_kv(backend(("q8_0", "q8_0"))) == "q8_0"
    assert _served_cache_type_kv(backend(("q8_0", "f16"))) == "q8_0/f16"
    assert _served_cache_type_kv(backend(("f16", "f16"), loaded = False)) is None


def test_served_draft_kv_follows_the_flash_attention_retry():
    from types import SimpleNamespace

    from core.inference.llama_cpp import LlamaCppBackend, _launched_draft_cache_types
    from models.inference import InferenceStatusResponse
    from routes.inference import _served_cache_type_kv

    cmd = ["llama-server", "--flash-attn", "on", "--spec-type", "draft-mtp"]
    draft = ["--spec-draft-type-k", "q4_0", "--spec-draft-type-v", "q4_0"]
    assert _launched_draft_cache_types(cmd, {}) == ("f16", "f16")
    assert _launched_draft_cache_types(cmd + draft, {}) == ("q4_0", "q4_0")
    assert _launched_draft_cache_types(["llama-server", *draft], {}) is None

    pair = _launched_draft_cache_types(LlamaCppBackend._with_flash_attn_off(cmd + draft), {})
    running = SimpleNamespace(is_loaded = True, is_diffusion = False, _effective_draft_cache_types = pair)
    assert _served_cache_type_kv(running, "_effective_draft_cache_types") == "q4_0/f16"
    assert "spec_draft_cache_type_served" in InferenceStatusResponse.model_fields
