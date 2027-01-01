# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The owner can turn off the checks that run before a model loads, for the whole installation."""

from __future__ import annotations

GGUF_CHECK = "gguf_file_check_enabled"
REMOTE_CODE_CHECK = "remote_code_check_enabled"


def model_check_enabled(check: str) -> bool:
    """On unless the owner saved it as off: an unreadable store never turns a check off."""
    from utils.account_context import OWNER, run_as
    from utils.bool_settings import read_bool_setting

    return run_as(OWNER, read_bool_setting, check, True)


def set_model_check_enabled(check: str, enabled: bool) -> None:
    from utils.account_context import OWNER, run_as
    from utils.bool_settings import save_bool_setting
    run_as(OWNER, save_bool_setting, check, enabled, "A model check is on or off.")
