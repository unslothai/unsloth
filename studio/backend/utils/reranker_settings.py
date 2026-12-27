# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from utils.account_context import OWNER, run_as
from utils.bool_settings import read_bool_setting, save_bool_setting

RERANKER_SETTING_KEY = "rag_reranker_enabled"


def get_reranker_enabled() -> bool:
    return run_as(OWNER, read_bool_setting, RERANKER_SETTING_KEY, False)


def set_reranker_enabled(enabled: bool) -> None:
    run_as(
        OWNER, save_bool_setting, RERANKER_SETTING_KEY, enabled, "Reranking must be true or false."
    )
