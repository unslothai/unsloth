# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""DPO on a fully trained model loads its reference model through TRL, also for classes Transformers does not have."""

import inspect
import os
import sys

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("trl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _config_classes():
    import unsloth  # noqa: F401
    from unsloth.models.deepseek_v41.configuration import DeepseekV41Config, DeepseekV41TextConfig
    from unsloth.models.nemochonk.configuration import NemoChonkConfig

    classes = [DeepseekV41Config, DeepseekV41TextConfig, NemoChonkConfig]
    try:
        from unsloth.models.longcat_lsa import _classes
        classes.append(_classes()[0])
    except ImportError:
        pass
    return classes


def test_own_config_classes_say_they_have_no_remote_code(tmp_path):
    for config_class in _config_classes():
        config = config_class()
        assert not config.auto_map, config_class.__name__
        config.save_pretrained(tmp_path)
        assert "auto_map" not in (tmp_path / "config.json").read_text(), config_class.__name__


def test_trl_builds_the_reference_model_of_deepseek_v41(tmp_path):
    import unsloth  # noqa: F401
    from trl.trainer import utils

    create = getattr(utils, "create_model_from_path", None)
    if create is None or "auto_map" not in inspect.getsource(create):
        pytest.skip(reason = "this TRL copies the model instead of loading it")
    from test_parallel_deepseek_v41_gloo import build

    model = build(lora = False)
    model.save_pretrained(tmp_path)
    reference = create(str(tmp_path), dtype = torch.float32, device_map = None)
    assert type(reference).__name__ == type(model).__name__
    got = dict(reference.named_parameters())
    assert all(torch.equal(got[name], p) for name, p in model.named_parameters())
