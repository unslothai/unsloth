# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Full finetuning over two pipeline stages (UNSLOTH_PARALLEL=pp=2) with SFTTrainer and DPOTrainer: losses, every
gradient and the weights equal one process, a checkpoint resumes, and the saved model loads in one process. CPU
gloo, fp32, tiny random checkpoints."""

import os

import pytest
import torch

from tests.pp_gloo_train import checkpoint, close, merged, same_training, train


@pytest.mark.parametrize(
    "family,trainer", [("llama", "sft"), ("qwen3", "sft"), ("qwen3_moe", "sft"), ("llama", "dpo")]
)
def test_pp2_full_finetuning_matches_one_process_and_saves_one_model(family, trainer, tmp_path):
    pytest.importorskip("torch.distributed.pipelining")
    pytest.importorskip("trl")
    checkpoint(family, str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(router_aux_loss_coef = 0.0, learning_rate = 1e-3)
    if trainer == "dpo":
        args["precompute_ref_log_probs"] = True  # no second copy of the model for the reference
    kw = dict(trainer = trainer, args = args, full = True, save = True, loaded = family == "qwen3")
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    same_training(two, one, limit = 5e-5)
    import transformers

    def load(name):
        model = transformers.AutoModelForCausalLM.from_pretrained(
            str(tmp_path / name), torch_dtype = torch.float32
        )
        return dict(model.state_dict())

    close(load("two_saved"), load("one_saved"), 5e-5, "saved model")
    assert sorted(os.listdir(tmp_path / "two_saved")) == sorted(os.listdir(tmp_path / "one_saved"))


@pytest.mark.parametrize("trainer", ["sft", "dpo"])
def test_pp2_x_tp2_full_finetuning_matches_one_process_and_saves_one_model(trainer, tmp_path):
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(learning_rate = 1e-3)
    if trainer == "dpo":
        args["precompute_ref_log_probs"] = True
    kw = dict(trainer = trainer, args = args, full = True, save = True, loaded = trainer == "sft")
    [one] = train(str(tmp_path), "one", path, **kw)
    four = train(str(tmp_path), "four", path, "pp=2,tp=2", 4, **kw)
    same_training(four, one, limit = 5e-5)
    from safetensors.torch import load_file

    saved = [load_file(str(tmp_path / f"{n}_saved" / "model.safetensors")) for n in ("four", "one")]
    close(*saved, 5e-5, "saved model")


INTERLEAVED = dict(
    UNSLOTH_PP_SCHEDULE = "interleaved1f1b",
    UNSLOTH_PP_MICROBATCHES = "4",
    UNSLOTH_PP_KEEP_REPLICA = "0",
)


@pytest.mark.parametrize(
    "freeze,env",
    [(["embed_tokens", "layers.0.", "layers.1."], {}), ([], INTERLEAVED)],
    ids = ["first_stage_frozen", "two_stages_per_rank"],
)
def test_pp2_model_save_pretrained_writes_one_model(freeze, env, tmp_path):
    pytest.importorskip("trl")
    from safetensors.torch import load_file

    path = str(tmp_path / "model")
    checkpoint("llama", path)
    kw = dict(trainer = "sft", full = True, save = "model", freeze = freeze)
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, env = env, **kw)
    same_training(two, one, limit = 5e-5)
    saved = [load_file(str(tmp_path / f"{n}_saved" / "model.safetensors")) for n in ("two", "one")]
    close(*saved, 5e-5, "saved model")


@pytest.mark.parametrize("keep", ["1", "0"])
@pytest.mark.parametrize("family,freeze", [("qwen3_5", []), ("gemma4_e2b", ["embed_tokens"])])
def test_pp2_saves_the_parts_no_stage_holds(family, freeze, keep, tmp_path, monkeypatch):
    """Vision towers and Gemma 4's per-layer table, also when each rank drops the other stages."""
    pytest.importorskip("trl")
    pytest.importorskip("transformers.models." + family.removesuffix("_e2b"))
    from safetensors.torch import load_file

    from tests import _tiny_mm

    config_for = _tiny_mm.config_for

    def config(*args):
        config = config_for(*args)
        if not freeze:
            config.tie_word_embeddings = config.get_text_config().tie_word_embeddings = False
        return config

    monkeypatch.setattr(_tiny_mm, "config_for", config)
    path = str(tmp_path / "model")
    checkpoint(family, path)
    kw = dict(trainer = "sft", full = True, save = True, freeze = freeze)
    train(str(tmp_path), "one", path, **kw)
    train(str(tmp_path), "two", path, "pp=2", 2, env = dict(UNSLOTH_PP_KEEP_REPLICA = keep), **kw)
    saved = [load_file(str(tmp_path / f"{n}_saved" / "model.safetensors")) for n in ("two", "one")]
    # Gemma 4's audio tower keeps infinite clamping bounds.
    odd = {name for name, tensor in saved[1].items() if not tensor.isfinite().all()}
    assert all(torch.equal(saved[0][name], saved[1][name]) for name in odd)
    close(
        *({k: v for k, v in state.items() if k not in odd} for state in saved), 1e-3, "saved model"
    )


def test_pp2_full_finetuning_resumes_a_checkpoint(tmp_path):
    pytest.importorskip("trl")
    checkpoint("llama", str(tmp_path / "model"))
    path = str(tmp_path / "model")
    args = dict(max_steps = 4, save_strategy = "steps", save_steps = 2)
    whole = train(str(tmp_path), "whole", path, "pp=2", 2, trainer = "sft", full = True, args = args)
    again = train(
        str(tmp_path),
        "again",
        path,
        "pp=2",
        2,
        trainer = "sft",
        full = True,
        args = args,
        resume = str(tmp_path / "whole_run" / "checkpoint-2"),
    )
    close(merged(again, "weights"), merged(whole, "weights"), 1e-6, "resumed weights")
    assert again[0]["loss"][-2:] == pytest.approx(whole[0]["loss"][-2:], abs = 1e-6)
