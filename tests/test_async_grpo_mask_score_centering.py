# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""The mask rewrites only the clipped PPO branch, which score centering (TRL >= 1.18) skips: init refuses the mask then."""

from __future__ import annotations

import importlib
import os
import sys
import types
import warnings

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_async_grpo_patch import (  # noqa: E402
    RL_SOURCE_PATH,
    CausalLM,
    FastBackbone,
    Peft,
    _load,
    _ppo_compute_loss,
    fake_trl,  # noqa: F401  (fixture)
)


def test_source_is_this_tree():
    assert os.path.realpath(RL_SOURCE_PATH).startswith(os.path.realpath(os.getcwd()) + os.sep)


def _patched(fake_trl, monkeypatch):
    mod, calls = fake_trl
    mod.AsyncGRPOTrainer.compute_loss = _ppo_compute_loss
    ns = _load(fast_backbone_types = (FastBackbone,))
    # Makes the init's relative import of _routing_replay reach the stub below.
    ns["__package__"] = "unsloth.models"
    replay = types.ModuleType("unsloth.models._routing_replay")
    replay.warn_routing_replay_inert = lambda name: None
    monkeypatch.setitem(sys.modules, "unsloth.models._routing_replay", replay)
    ns.setdefault("_async_grpo_gguf_merged_sync", lambda trainer, model: None)
    ns["patch_trl_async_grpo"]()
    return mod, calls, Peft(CausalLM(FastBackbone()))


def test_mask_with_explicit_score_centering_is_refused(fake_trl, monkeypatch):
    mod, calls, peft = _patched(fake_trl, monkeypatch)
    cfg = mod.AsyncGRPOConfig("o")
    cfg.score_centering = True
    with pytest.raises(ValueError, match = "score_centering = False"):
        mod.AsyncGRPOTrainer(peft, None, args = cfg, importance_sampling_mask = True)
    with pytest.raises(ValueError, match = "score_centering = False"):
        mod.AsyncGRPOTrainer(peft, None, cfg, importance_sampling_mask = True)
    with pytest.raises(ValueError, match = "score_centering = False"):
        mod.AsyncGRPOTrainer(
            peft, None, args = cfg, importance_sampling_mask = True, unsloth_sampler_kl_coef = 0.1
        )
    assert calls["init"] == []


def test_mask_with_default_score_centering_is_refused(fake_trl, monkeypatch):
    mod, calls, peft = _patched(fake_trl, monkeypatch)
    # Pins TRL >= 1.18's default (True) on the class, so configs built below inherit it.
    mod.AsyncGRPOConfig.score_centering = True
    with pytest.raises(ValueError, match = "score_centering = False"):
        mod.AsyncGRPOTrainer(peft, None, importance_sampling_mask = True)
    with pytest.raises(ValueError, match = "score_centering = False"):
        mod.AsyncGRPOTrainer(
            peft, None, args = mod.AsyncGRPOConfig("o"), importance_sampling_mask = True
        )
    assert calls["init"] == []


def test_controls_still_construct(fake_trl, monkeypatch):
    mod, calls, peft = _patched(fake_trl, monkeypatch)
    mod.AsyncGRPOConfig.score_centering = True
    plain = mod.AsyncGRPOTrainer(peft, None)
    assert "compute_loss" not in vars(plain)
    cfg = mod.AsyncGRPOConfig("o")
    cfg.score_centering = False
    masked = mod.AsyncGRPOTrainer(peft, None, args = cfg, importance_sampling_mask = True)
    assert "compute_loss" in vars(masked)
    # TRL < 1.18 has no score_centering: the mask still works there.
    del mod.AsyncGRPOConfig.score_centering
    older = mod.AsyncGRPOTrainer(peft, None, importance_sampling_mask = True)
    assert "compute_loss" in vars(older)
    assert len(calls["init"]) == 3


def test_installed_trl_centering_branch_is_untouched_by_the_mask():
    module = None
    for name in (
        "trl.trainer.async_grpo_trainer",
        "trl.experimental.async_grpo.async_grpo_trainer",
    ):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                module = importlib.import_module(name)
            break
        except Exception:
            continue
    if module is None:
        pytest.skip("needs TRL >= 1.13, which ships AsyncGRPOTrainer")
    config = getattr(module, "AsyncGRPOConfig", None)
    if config is None:
        config = importlib.import_module(
            module.__name__.replace("_trainer", "_config")
        ).AsyncGRPOConfig
    if not hasattr(config, "score_centering"):
        pytest.skip("this TRL has no score_centering")
    assert config.score_centering is True
    import inspect

    source = inspect.getsource(module.AsyncGRPOTrainer.compute_loss)
    assert "if self.args.score_centering:" in source
    assert "per_token_loss = -advantages * (weight * log_probs - correction)" in source
