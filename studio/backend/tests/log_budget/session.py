# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

# path: (period_seconds, provenance)
IDLE_POLLS: dict[str, tuple[float, str]] = {
    "/api/auth/status": (5.0, "measured"),
    "/api/inference/monitor": (5.0, "measured"),
    "/api/inference/images/status": (5.0, "measured"),
    "/api/inference/video/status": (5.0, "measured"),
    "/api/inference/audio/stt/status": (5.0, "measured"),
    "/api/health": (5.0, "measured"),
    "/api/inference/status": (5.0, "measured"),
    "/api/liveness": (15.0, "measured"),
    "/api/settings/remote-access": (5.0, "measured"),
    "/api/settings/cors-origins": (5.0, "declared"),
    "/api/train/runs": (20.0, "measured"),
    "/api/models/checkpoints": (20.0, "measured"),
    "/api/models/local": (20.0, "measured"),
    "/api/rag/knowledge-bases": (20.0, "measured"),
    "/api/chat/projects": (10.0, "declared"),
    "/api/chat/threads": (10.0, "declared"),
    "/api/llama/update-status": (5.0, "declared"),
    "/api/models/loras": (10.0, "declared"),
    "/api/providers/": (10.0, "declared"),
    "/api/providers/registry": (10.0, "declared"),
    "/api/settings/personalization": (10.0, "declared"),
    "/api/system": (10.0, "declared"),
    "/api/engines": (30.0, "declared"),
    "/api/inference/images/queue": (5.0, "declared"),
    "/api/chat/revision": (4.0, "declared"),
    "/api/chat/sidebar-sections": (30.0, "declared"),
    # use-benchmark-runtime-lifecycle.ts, mounted at the app root.
    "/api/benchmarks/evals/status": (5.0, "declared"),
    "/api/settings/pinned-models": (30.0, "declared"),
}

BUSY_POLLS: dict[str, tuple[float, str]] = {
    "/api/models/download-progress": (1.0, "declared"),
    "/api/models/gguf-download-progress": (1.0, "declared"),
    "/api/datasets/download-progress": (1.0, "declared"),
    "/api/inference/images/generate-progress": (0.3, "declared"),
    "/api/inference/video/generate-progress": (0.3, "declared"),
    "/api/inference/images/load-progress": (1.0, "declared"),
    "/api/inference/images/computers/load": (1.0, "declared"),
    "/api/inference/video/load-progress": (1.0, "declared"),
    "/api/inference/images/prompt-upsampler/status": (1.0, "declared"),
    "/api/train/diffusion/status": (1.5, "declared"),
    "/api/export/logs": (1.0, "declared"),
    "/api/export/status": (1.0, "declared"),
    "/api/hub/active-downloads": (1.0, "declared"),
    "/api/hub/datasets/active-downloads": (1.0, "declared"),
    "/api/hub/datasets/download-progress": (1.0, "declared"),
    "/api/hub/datasets/download-status": (1.0, "declared"),
    "/api/hub/datasets/transport-status": (1.0, "declared"),
    "/api/hub/download-progress": (1.0, "declared"),
    "/api/hub/download-status": (1.0, "declared"),
    "/api/hub/gguf-download-progress": (1.0, "declared"),
    "/api/hub/transport-status": (1.0, "declared"),
    "/api/inference/load-progress": (1.0, "declared"),
    # Suppressed: watching a log can't grow it.
    "/api/settings/debug/logs": (3.0, "declared"),
    "/api/settings/debug/logs/sources": (3.0, "declared"),
    "/api/chat/threads/{id}": (0.5, "measured"),
    "/api/chat/threads/{id}/forks": (0.5, "measured"),
    "/api/train/status": (2.0, "declared"),
    "/api/train/metrics": (2.0, "declared"),
    "/api/train/hardware": (2.0, "declared"),
}

ALL_POLLS: dict[str, tuple[float, str]] = {**IDLE_POLLS, **BUSY_POLLS}

STEADY_IDLE_SECONDS = 30 * 60
BUSY_SECONDS = 5 * 60

# Don't add entries to pass new endpoints.
KNOWN_UNCLASSIFIED_POLLS: frozenset[str] = frozenset()

# Raising these is a product decision.
STEADY_IDLE_LINE_ENVELOPE = 1170
BUSY_LINE_ENVELOPE = 195

BOOT_REQUESTS: tuple[tuple[str, str, int], ...] = (
    ("POST", "/api/auth/login", 200),
    ("GET", "/api/settings", 200),
    ("GET", "/api/models/list", 200),
    ("GET", "/api/chat/threads", 200),
    ("GET", "/api/inference/status", 401),
)
