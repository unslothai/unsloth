# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Project Maya, recognised when a user runs it themselves. It ships as source that compiles for
20 to 40 minutes, so Studio does not install it."""

from __future__ import annotations

from .engine_specs import ServerEngine, register


class Maya(ServerEngine):
    id = "maya"
    name = "Project Maya"
    version = "attach"
    managed = False
    formats = ("gguf", "exl3")
    systems = ()
    gpu_platforms = ("cuda", "rocm")
    exact_token_count = True
    fingerprint = ("/health", lambda body: "mcp_tools" in body and "unloaded" in body)

    def support_reason(self, gpu_platform):
        return (
            "Project Maya is built from source. Start it yourself, then add it under "
            "Connections as a custom server."
        )

    def ready(self, health, get) -> bool:
        return (
            isinstance(health, dict) and health.get("status") == "ok" and not health.get("unloaded")
        )

    def count_tokens(self, post, model, body) -> int:
        return int(post("/tokenize", body)["count"])


register(Maya())
