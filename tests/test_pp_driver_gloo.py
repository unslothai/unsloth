# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace

import pytest
from tests.pp_gloo_train import GRPO, checkpoint, close, merged, same_logs, same_training, train


@pytest.mark.parametrize("family", ["llama", "qwen3", "gemma3_text"])
@pytest.mark.parametrize("trainer", ["dpo", "kto", "orpo"])
def test_pp2_preference_trainers_match_one_process(trainer, family, tmp_path):
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = trainer, eval = True, args = dict(gradient_accumulation_steps = 2, beta = 0.3))
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    for rank, res in enumerate(two):
        assert f"stage {rank}" in res["stage"], res["stage"]
        assert res["driver"]["steps"] >= 6, res["driver"]
    assert two[1]["driver"]["microbatches"] > two[1]["driver"]["forwards"] > 0
    same_training(two, one)
    same_logs(two, one)


@pytest.mark.parametrize("name", ["DPOTrainer", "GRPOTrainer"])
def test_the_stages_vote_on_graphs_by_the_trainer_of_the_step(name, monkeypatch):
    """A run too short to compile its layers records no graphs either, and only its trainer knows that."""
    from unsloth.models._block_compile import stages_replay_pairs
    from unsloth.models import int8_lora_stage, pp_driver, pp_env

    class Trainer:
        def training_step(
            self,
            model,
            inputs,
            num_items_in_batch = None,
        ):
            return "loss"

    Trainer.__name__ = name
    driver = SimpleNamespace(
        is_driver = True,
        replays = stages_replay_pairs(Trainer()),
        run = lambda step: step(),
        stats = {"steps": 0},
        _scaler = lambda trainer: None,
    )
    stage, trainer, asked = SimpleNamespace(), Trainer(), []
    stage.__dict__[pp_driver._DRIVER] = driver
    trainer._unsloth_pipeline_parallel = stage
    monkeypatch.setattr(int8_lora_stage, "settle", lambda *args: None)
    monkeypatch.setattr(pp_env, "_note_trained", lambda stage: None)
    monkeypatch.setattr(pp_driver, "pipeline_step_begins", lambda *args: asked.append(args))
    assert pp_driver._driver_training_step(trainer, None, {}) == "loss"
    assert asked == ([(stage, trainer)] if name == "DPOTrainer" else [])


def test_pp2_small_batches_run_whole_unless_asked(tmp_path):
    pytest.importorskip("trl")
    checkpoint("qwen3", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = "dpo", whole_passes = True)
    [one] = train(str(tmp_path), "one", path, **kw)
    whole = train(str(tmp_path), "whole", path, "pp=2", 2, **kw)
    stats = whole[1]["driver"]
    assert stats["microbatches"] == stats["forwards"] > 0, stats
    cut = train(str(tmp_path), "cut", path, "pp=2", 2, env = {"UNSLOTH_PP_MICROBATCHES": "2"}, **kw)
    stats = cut[1]["driver"]
    assert stats["microbatches"] == 2 * stats["forwards"] > 0, stats
    same_training(whole, one)
    same_training(cut, one)


@pytest.mark.parametrize("family", ["llama", "gemma3_text", "qwen3_moe"])
def test_pp2_grpo_matches_one_process(family, tmp_path):
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    [one] = train(str(tmp_path), "one", path, trainer = "grpo", args = GRPO)
    two = train(str(tmp_path), "two", path, "pp=2", 2, trainer = "grpo", args = GRPO)
    assert two[1]["driver"]["decode_steps"] > 0, two[1]["driver"]
    same_training(two, one, limit = 2e-4, loss = 1e-4)
    same_logs(two, one)


@pytest.mark.parametrize(
    "args",
    [
        {"label_smoothing_factor": 0.1},
        {"label_smoothing_factor": 0.1, "padding_free": True},
        {"loss_type": "dft"},
    ],
    ids = ["label_smoothing", "label_smoothing_packed", "dft"],
)
def test_pp2_sft_with_another_loss_matches_one_process(args, tmp_path):
    trl = pytest.importorskip("trl")
    if "loss_type" in args and "loss_type" not in trl.SFTConfig.__dataclass_fields__:
        pytest.skip(reason = "this TRL's SFTConfig has no loss_type and refuses the argument")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = "sft", args = dict(args, gradient_accumulation_steps = 2), eval = True)
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    assert two[0]["driver"]["steps"] >= 6, two[0]["driver"]
    assert two[1]["driver"]["microbatches"] > two[1]["driver"]["forwards"], two[1]["driver"]
    same_training(two, one)


@pytest.mark.parametrize(
    "family, fast", [("qwen3", ("qwen3", "FastQwen3Model")), ("llama", ("llama", "FastLlamaModel"))]
)
def test_pp2_rollouts_take_the_fast_step(family, fast, tmp_path):
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = "grpo", args = GRPO, fast = fast)
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    stats = two[1]["driver"]
    assert stats["fast_decode_steps"] == stats["decode_steps"] > 0, stats
    same_training(two, one, limit = 2e-4, loss = 1e-4)


@pytest.mark.parametrize("trainer", ["rloo", "cpo"])
def test_pp2_more_trainers_match_one_process(trainer, tmp_path):
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = {k: v for k, v in GRPO.items() if k != "beta"} if trainer == "rloo" else {}
    [one] = train(str(tmp_path), "one", path, trainer = trainer, args = args)
    two = train(str(tmp_path), "two", path, "pp=2", 2, trainer = trainer, args = args)
    same_training(two, one, limit = 2e-4, loss = 1e-4)
    same_logs(two, one)


@pytest.mark.parametrize("trainer", ["dpo", "kto"])
def test_pp2_precomputed_reference_scores_match_one_process(trainer, tmp_path):
    # TRL <= 0.29 scores the reference in get_train_dataloader, outside a training step.
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = trainer, args = dict(precompute_ref_log_probs = True))
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    same_training(two, one, limit = 3e-5)


def test_pp2_dpo_resumes_a_checkpoint_and_saves_the_one_process_adapter(tmp_path):
    pytest.importorskip("trl")
    from safetensors.torch import load_file

    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(max_steps = 4, save_strategy = "steps", save_steps = 2)
    kw = dict(trainer = "dpo", args = args, save = True)
    [one] = train(str(tmp_path), "one", path, **kw)
    whole = train(str(tmp_path), "whole", path, "pp=2", 2, **kw)
    same_training(whole, one)
    again = train(
        str(tmp_path),
        "again",
        path,
        "pp=2",
        2,
        resume = str(tmp_path / "whole_run" / "checkpoint-2"),
        **kw,
    )
    close(merged(again, "weights"), merged(whole, "weights"), 1e-6, "resumed weights")
    assert again[0]["loss"][-2:] == pytest.approx(whole[0]["loss"][-2:], abs = 1e-6)
    adapters = [
        load_file(str(tmp_path / f"{name}_saved" / "adapter_model.safetensors"))
        for name in ("whole", "one")
    ]
    close(*adapters, 2e-5, "saved adapter")


@pytest.mark.parametrize("where", ["forward", "backward"])
@pytest.mark.parametrize("trainer", ["dpo", "grpo"])
def test_an_error_on_the_last_stage_ends_the_run_and_is_shown(trainer, where, tmp_path):
    """The other stages wait for tensors: neither messaging them nor retrying the step may block."""
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    env = dict(PP_TEST_STACKS_AFTER = "240")
    args = GRPO if trainer == "grpo" else {}
    kw = dict(trainer = trainer, args = args, fail = where, env = env, timeout = 300)
    with pytest.raises(AssertionError) as failure:
        train(str(tmp_path), "two", str(tmp_path / "model"), "pp=2", 2, **kw)
    shown = str(failure.value)
    assert "CUDA out of memory (test)" in shown and "Timeout (" not in shown, shown[-3000:]


FAST_GENERATE = r"""
import types, torch, unsloth
from transformers import Qwen3Config
from unsloth.models import llama, pp_driver
config = Qwen3Config(num_hidden_layers = 4)
driver = types.SimpleNamespace(parts = types.SimpleNamespace(decoder = types.SimpleNamespace(config = config)), dropped_caches = [])
cache = pp_driver._pipeline_cache_class()(driver, 0)
cache.length = 7  # prefilled: this rank holds no keys of the other stages' layers
model = types.SimpleNamespace(config = config, dtype = torch.float32)
ids, mask = torch.arange(16).view(2, 8), torch.ones(2, 8, dtype = torch.long)
out = llama._fast_prepare_inputs_for_generation(model, ids, attention_mask = mask, past_key_values = cache)
assert out["past_key_values"] is cache
assert out["input_ids"].tolist() == [[7], [15]] and out["position_ids"].tolist() == [[7], [7]]
"""


def test_fast_generate_passes_the_pipelines_cache_on():
    # Dense models' fast GPU generate unpacks a transformers cache.
    import os
    import subprocess
    import sys

    env = dict(os.environ, UNSLOTH_ALLOW_CPU = "1", CUDA_VISIBLE_DEVICES = "")
    env.pop("UNSLOTH_FORCE_CPU", None)
    done = subprocess.run(
        [sys.executable, "-c", FAST_GENERATE], env = env, capture_output = True, text = True
    )
    assert done.returncode == 0, done.stderr[-3000:]
