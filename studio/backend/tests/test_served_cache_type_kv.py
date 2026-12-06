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
