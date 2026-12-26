# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Forwards that ignore UNSLOTH_RETURN_HIDDEN_STATES, which unsloth_zoo's rewritten stock forwards may honour."""

import functools
import os
from unittest import mock


def ignore_flag(forward):
    @functools.wraps(forward)
    def flag_blind_forward(*args, **kwargs):
        with mock.patch.dict(os.environ, {"UNSLOTH_RETURN_HIDDEN_STATES": "0"}):
            return forward(*args, **kwargs)

    return flag_blind_forward


def flag_blind(model):
    model.forward = ignore_flag(model.forward)
    return model
