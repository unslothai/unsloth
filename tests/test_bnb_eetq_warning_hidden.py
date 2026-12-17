# SPDX-License-Identifier: AGPL-3.0-only
"""A bitsandbytes load whose quantised weights are all expert stacks (every nn.Linear skipped) makes transformers warn
"You are loading your model using eetq but no linear modules were found". Unsloth hides that message, on the
bitsandbytes logger only."""

import logging

import pytest
import torch

transformers = pytest.importorskip("transformers")
bnb_integration = pytest.importorskip("transformers.integrations.bitsandbytes")
pytest.importorskip("bitsandbytes")


def _records(logger_name, emit):
    seen = []

    class Collect(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    logger = logging.getLogger(logger_name)
    handler = Collect()
    logger.addHandler(handler)
    try:
        emit()
    finally:
        logger.removeHandler(handler)
    return seen


def _all_skipped():
    import unsloth  # noqa: F401  installs the filter

    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    config = transformers.BitsAndBytesConfig(load_in_4bit = True)
    bnb_integration.replace_with_bnb_linear(
        model, modules_to_not_convert = ["0"], quantization_config = config
    )
    return model


def test_all_skipped_bnb_load_prints_no_eetq_warning():
    seen = _records("transformers.integrations.bitsandbytes", _all_skipped)
    assert not [m for m in seen if "eetq" in m], seen


def test_other_bitsandbytes_messages_still_print():
    import unsloth  # noqa: F401

    logger = bnb_integration.logger
    seen = _records(logger.name, lambda: logger.warning("something else about bitsandbytes"))
    assert seen == ["something else about bitsandbytes"]
