# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib


def thread_scope(thread_id: str | None) -> str:
    return hashlib.sha256(thread_id.encode()).hexdigest() if thread_id else ""
