# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Trainers with a loss of their own (DPO, KTO, ORPO, GRPO, ...) over two pipeline stages (models/pp_driver.py):
losses, logged metrics, every gradient and the weights equal one process. CPU gloo, fp32, tiny checkpoints."""

import pytest
import torch
from tests.pp_gloo_train import MOE, MULTIMODAL, checkpoint, close, merged, same_training, train


GRPO = dict(
    num_generations = 4,
    max_completion_length = 12,
    max_prompt_length = 64,
    temperature = 1.0,
    learning_rate = 1e-2,
    beta = 0.1,
    router_aux_loss_coef = 0.0,  # Unsloth's GRPO forms none; its one-process CPU scorer would
)


def _same_logs(
    ranks,
    one,
    limit = 1e-3,
):
    for res in ranks:
        assert len(res["log"]) == len(one["log"])
        for step, (got, want) in enumerate(zip(res["log"], one["log"])):
            for key, value in want.items():
                if step == 0 and key == "rewards/accuracies":
                    continue  # before the first update every pair ties, up to rounding
                # Unsloth's CPU scorer logs the entropy of a one-process GRPO run; several ranks do not use it.
                if (
                    isinstance(value, float)
                    and "time" not in key
                    and (key in got or key != "entropy")
                ):
                    assert got[key] == pytest.approx(value, abs = limit, rel = limit), key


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
    _same_logs(two, one)


def test_pp2_small_batches_run_whole_unless_asked(tmp_path):
    # Every micro-batch launches every layer again: a small model gains nothing from overlapping stages.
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
    # Rollouts included: the stages generate together, and the same completions come out.
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    [one] = train(str(tmp_path), "one", path, trainer = "grpo", args = GRPO)
    two = train(str(tmp_path), "two", path, "pp=2", 2, trainer = "grpo", args = GRPO)
    assert two[1]["driver"]["decode_steps"] > 0, two[1]["driver"]
    same_training(two, one, limit = 2e-4, loss = 1e-4)
    _same_logs(two, one)


@pytest.mark.parametrize(
    "trainer,family",
    [("kto", "qwen3_moe"), *(("dpo", f) for f in MOE)],
)
def test_pp2_moe_router_loss_of_preference_trainers_matches_one_process(trainer, family, tmp_path):
    # The router logits of both stages reach the trainer's own auxiliary loss, and its gradient goes back.
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    for aux in (0.5, 0.0):
        kw = dict(trainer = trainer, args = dict(router_aux_loss_coef = aux))
        [one] = train(str(tmp_path), f"one{aux}", path, **kw)
        two = train(str(tmp_path), f"two{aux}", path, "pp=2", 2, **kw)
        same_training(two, one)
        _same_logs(two, one)


def test_pp2_padding_free_moe_dpo_matches_one_process(tmp_path):
    pytest.importorskip("trl")
    checkpoint("qwen3_moe", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = "dpo", args = dict(padding_free = True, router_aux_loss_coef = 0.5))
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    assert [res["padding_free"] for res in two] == [one["padding_free"]] * 2
    same_training(two, one)
    if not one["padding_free"]:
        pytest.skip(
            reason = "one process turns padding_free off with this TRL too: only padded rows compared"
        )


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
    """Unsloth's own forwards, as on a GPU. Generate passed arguments the step did not know, so every token ran the
    whole forward on every stage, and nothing said so."""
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
    _same_logs(two, one)


@pytest.mark.parametrize("family", [f for f in MULTIMODAL if f != "gemma4_moe"])
@pytest.mark.parametrize("trainer", ["dpo", "grpo"])
def test_pp2_multimodal_checkpoints_train_on_text(trainer, family, tmp_path):
    # The wrapper embeds the tokens on the last stage; Gemma 4 E2B's per-layer inputs are looked up by every stage.
    pytest.importorskip("trl")
    pytest.importorskip("transformers.models." + family.replace("_e2b", ""))
    import transformers

    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("4.x: TRL's DPO wants a processor, and the pipeline refuses these models' loss")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(GRPO, max_completion_length = 8) if trainer == "grpo" else {}
    # The tiny Gemma 4's norms amplify rounding: fp32 differs by up to 9e-3 there, fp64 by 2e-4.
    kw = dict(trainer = trainer, args = args, double = family.startswith("gemma4"))
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    if kw["double"]:
        assert {g.dtype for g in one["grads"][1].values() if g is not None} == {torch.float64}
    assert trainer == "dpo" or two[1]["driver"]["decode_steps"] > 0, two[1]["driver"]
    same_training(two, one, limit = 1e-3 if family == "gemma4_unified" else 3e-4, loss = 1e-4)


@pytest.mark.parametrize("trainer", ["dpo", "kto"])
def test_pp2_precomputed_reference_scores_match_one_process(trainer, tmp_path):
    # TRL <= 0.29 scores the reference batch by batch in get_train_dataloader, outside a training step.
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = trainer, args = dict(precompute_ref_log_probs = True))
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    same_training(two, one, limit = 3e-5)


def test_pp2_x_ddp2_dpo_replicas_match_the_mean_of_two_batches(tmp_path):
    # DDP semantics, as without a pipeline: each replica's loss is over its own pairs, gradients are averaged.
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = "dpo", args = dict(per_device_train_batch_size = 2))
    ddp = train(str(tmp_path), "ddp", path, "dp=2", 2, **kw)
    four = train(str(tmp_path), "four", path, "pp=2,dp=2", 4, **kw)
    stages = [[r for r in four if f"stage {k}" in r["stage"]] for k in range(2)]
    assert [len(s) for s in stages] == [2, 2]
    for pair in zip(*stages):
        same_training(pair, ddp[0])
        _same_logs(pair, ddp[0])


@pytest.mark.parametrize(
    "trainer,family",
    [
        ("dpo", "llama"),
        ("dpo", "qwen3"),
        ("kto", "gemma3_text"),
        ("grpo", "llama"),
        ("grpo", "gemma3_text"),
    ],
)
def test_pp2_x_tp2_matches_one_process(trainer, family, tmp_path):
    # Both tensor parallel ranks of the last stage run the trainer's step, over the pipeline of their shards.
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = GRPO if trainer == "grpo" else dict(gradient_accumulation_steps = 2)
    [one] = train(str(tmp_path), "one", path, trainer = trainer, args = args)
    four = train(str(tmp_path), "four", path, "pp=2,tp=2", 4, trainer = trainer, args = args)
    assert trainer != "grpo" or four[-1]["driver"]["decode_steps"] > 0, four[-1]["driver"]
    same_training(four, one, limit = 2e-4 if trainer == "grpo" else 3e-5, loss = 1e-4)
    _same_logs(four, one)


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


def test_pp4_dpo_matches_one_process(tmp_path):
    # Four stages of one layer: hidden states and gradients pass through stages that neither embed nor score.
    pytest.importorskip("trl")
    checkpoint("qwen3", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    [one] = train(str(tmp_path), "one", path, trainer = "dpo")
    four = train(str(tmp_path), "four", path, "pp=4", 4, trainer = "dpo")
    same_training(four, one)
    _same_logs(four, one)


def test_pp4_grpo_matches_one_process(tmp_path):
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    [one] = train(str(tmp_path), "one", path, trainer = "grpo", args = GRPO)
    four = train(str(tmp_path), "four", path, "pp=4", 4, trainer = "grpo", args = GRPO)
    same_training(four, one, limit = 2e-4, loss = 1e-4)


@pytest.mark.parametrize("trainer", ["sft", "dpo"])
@pytest.mark.parametrize("family", MOE)
def test_pp4_moe_with_checkpointing_matches_one_process(family, trainer, tmp_path):
    # Four stages, router auxiliary loss on, every layer checkpointed, attention and experts trained.
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    kw = dict(trainer = trainer, gc = True, args = dict(router_aux_loss_coef = 0.5))
    [one] = train(str(tmp_path), "one", path, **kw)
    four = train(str(tmp_path), "four", path, "pp=4", 4, **kw)
    same_training(four, one)


@pytest.mark.parametrize("where", ["forward", "backward"])
@pytest.mark.parametrize("trainer", ["dpo", "grpo"])
def test_an_error_on_the_last_stage_ends_the_run_and_is_shown(trainer, where, tmp_path):
    """The other stages wait for tensors by then: neither the message to them nor a retry of the step may block."""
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
    # Dense models on a GPU generate through Unsloth's own path, which unpacks a transformers cache.
    import os
    import subprocess
    import sys

    env = dict(os.environ, UNSLOTH_ALLOW_CPU = "1", CUDA_VISIBLE_DEVICES = "")
    env.pop("UNSLOTH_FORCE_CPU", None)
    done = subprocess.run(
        [sys.executable, "-c", FAST_GENERATE], env = env, capture_output = True, text = True
    )
    assert done.returncode == 0, done.stderr[-3000:]
