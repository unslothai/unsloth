# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""String defaults of TRL's configs must survive into Unsloth's generated ones: PRM's step_separator "\\n" became ""."""

from __future__ import annotations

import inspect

import pytest
import unsloth  # noqa: F401


def _config(name):
    import trl.trainer

    try:
        config = getattr(trl.trainer, name)
    except (AttributeError, ImportError, RuntimeError):
        try:
            import trl.experimental.prm as prm
            config = getattr(prm, name)
        except (AttributeError, ImportError):
            pytest.skip(f"this TRL has no {name}")
    # Unsloth's generated config subclasses TRL's own (and carries its name on some versions).
    assert config.__mro__[1].__name__ == name, f"{config} was not patched"
    return config


@pytest.mark.parametrize(
    "name", ["PRMConfig", "SFTConfig", "DPOConfig", "GRPOConfig", "RLOOConfig"]
)
def test_string_defaults_match_trl(name):
    config = _config(name)
    stock = {k: p.default for k, p in inspect.signature(config.__mro__[1]).parameters.items()}
    ours = {k: p.default for k, p in inspect.signature(config).parameters.items()}
    blanked = {
        k: (v, ours[k])
        for k, v in stock.items()
        if isinstance(v, str) and v and k in ours and ours[k] == ""
    }
    assert not blanked


def test_prm_step_separator_is_a_newline(tmp_path):
    config = _config("PRMConfig")
    assert config(output_dir = str(tmp_path), report_to = "none").step_separator == "\n"
