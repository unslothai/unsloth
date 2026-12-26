# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

__all__ = ["load_rollout_module"]

_DIR = os.path.dirname(os.path.abspath(__file__))


def load_rollout_module():
    """Lets the spawned child unpickle without Unsloth."""
    if _DIR not in sys.path:
        sys.path.append(_DIR)
    import _unsloth_async_grpo_rollout

    return _unsloth_async_grpo_rollout
