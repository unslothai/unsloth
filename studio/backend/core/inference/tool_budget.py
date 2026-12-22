# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Used when a request leaves max_tool_calls_per_message unset; matches the Studio UI default. No
# limit: a run ends when the model answers, repeats itself or is stopped, not at a count.
DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE = 9999
