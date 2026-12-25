# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An explicit padding_free = True that the trainer turns off names its blocker, like packing = True."""

import logging
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

trainer_module = pytest.importorskip("unsloth.trainer")
if not hasattr(trainer_module, "_patch_sft_trainer_auto_packing"):
    pytest.skip("unsloth.trainer is a shim here", allow_module_level = True)


class _TakesKwargs(nn.Module):
    def forward(
        self,
        input_ids = None,
        **kwargs,
    ):
        return None


class _StubSFTTrainer:
    def __init__(
        self,
        model = None,
        args = None,
        **kwargs,
    ):
        self.model = model
        self.args = args


def _init(
    monkeypatch,
    caplog,
    packing,
    padding_free,
    moe = False,
    pp = 2,
    compiled = False,
):
    from unsloth import parallel_capabilities as caps
    from unsloth.models import tp_env

    for name in ("enable_padding_free_metadata", "enable_sample_packing"):
        monkeypatch.setattr(trainer_module, name, lambda model, trainer: None)
    for name in ("UNSLOTH_RETURN_LOGITS", "UNSLOTH_BLOCK_COMPILE", "UNSLOTH_CP_SIZE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_PP_SIZE", str(pp))
    layout = SimpleNamespace(pp = pp, dp = 1, tp = 1, cp = 1, schedule = "1f1b")
    monkeypatch.setattr(tp_env, "env_layout", lambda: layout)
    monkeypatch.setattr(caps, "_compile_mode", lambda model: "block" if compiled else "eager")
    monkeypatch.setattr(caps, "_trainer_kind", lambda cls: "sft")
    monkeypatch.setattr(caps, "_mode", lambda model: "lora")
    monkeypatch.setattr(caps, "_torch_version", lambda: (2, 14))
    model = _TakesKwargs()
    if moe:
        model.config = SimpleNamespace(
            model_type = "qwen3_moe", num_experts = 4, _attn_implementation = "sdpa"
        )
    module = SimpleNamespace(SFTTrainer = _StubSFTTrainer)
    trainer_module._patch_sft_trainer_auto_packing(module)
    config = SimpleNamespace(packing = packing, padding_free = padding_free, max_length = 64, max_steps = 3)
    with caplog.at_level(logging.WARNING, logger = trainer_module.logger.name):
        module.SFTTrainer(model = model, args = config)
    return config


ON = [(False, True, "padding_free"), (True, None, "packing")]


@pytest.mark.parametrize("packing, padding_free, flag", ON)
@pytest.mark.parametrize("moe", [dict(), dict(moe = True), dict(moe = True, compiled = True)])
def test_explicit_request_is_kept_over_two_stages(
    monkeypatch, caplog, packing, padding_free, flag, moe
):
    config = _init(monkeypatch, caplog, packing, padding_free, **moe)
    assert getattr(config, flag) is True
    assert "ignored" not in caplog.text, caplog.text


@pytest.mark.parametrize("packing, padding_free, flag", ON)
def test_explicit_request_without_a_supported_cell_is_named(
    monkeypatch, caplog, packing, padding_free, flag
):
    config = _init(monkeypatch, caplog, packing, padding_free, moe = True, pp = 4)
    assert config.packing is False and config.padding_free is False
    assert f"{flag}=True ignored (pipeline parallel" in caplog.text, caplog.text


@pytest.mark.parametrize(
    "case, on",
    [
        (dict(), True),
        (dict(pp = 4), True),
        (dict(moe = True), True),
        (dict(moe = True, pp = 4), False),  # only padded rows ran over four stages
        (dict(moe = True, compiled = True), False),  # packed rows would turn block compile off
    ],
)
def test_auto_padding_free_never_costs_a_run_its_supported_cell(monkeypatch, caplog, case, on):
    config = _init(monkeypatch, caplog, False, None, **case)
    assert config.padding_free is on
    assert "ignored" not in caplog.text, caplog.text
