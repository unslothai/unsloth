# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claude Agent opt-in (off by default); a boolean UNSLOTH_CLAUDE_AGENT overrides the saved setting."""

from __future__ import annotations

import os
from typing import Any, Optional

from utils.account_context import OWNER, run_as
from utils.bool_settings import coerce_bool, read_bool_setting, save_bool_setting

CLAUDE_AGENT_SETTING_KEY = "developer_mode_claude_agent"
CLAUDE_AGENT_ENV = "UNSLOTH_CLAUDE_AGENT"
DEFAULT_CLAUDE_AGENT_ENABLED = False


def claude_agent_env_override() -> Optional[bool]:
    raw = os.environ.get(CLAUDE_AGENT_ENV, "")
    return coerce_bool(raw) if raw.strip() else None


def get_claude_agent_setting() -> bool:
    # Installation wide, so always read from the owner's store.
    return run_as(OWNER, read_bool_setting, CLAUDE_AGENT_SETTING_KEY, DEFAULT_CLAUDE_AGENT_ENABLED)


def set_claude_agent_setting(value: Any) -> bool:
    return save_bool_setting(
        CLAUDE_AGENT_SETTING_KEY, value, "Developer mode Claude Agent must be true or false."
    )


def claude_agent_setting_enabled() -> bool:
    forced = claude_agent_env_override()
    if forced is not None:
        return forced
    return get_claude_agent_setting()
