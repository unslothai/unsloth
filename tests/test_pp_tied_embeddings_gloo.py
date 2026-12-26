# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os

import pytest
import torch
from tests.pp_gloo_train import checkpoint, close, merged, same_training, train


LLAMA_32_ROPE = dict(
    rope_type = "llama3",
    rope_theta = 500000.0,
    factor = 32.0,
    low_freq_factor = 1.0,
    high_freq_factor = 4.0,
    original_max_position_embeddings = 64,
)


@pytest.mark.parametrize("clip", [1.0, 0.0], ids = ["clip", "no_clip"])
@pytest.mark.parametrize("trainer", ["sft", "dpo"])
@pytest.mark.parametrize(
    "layout,world", [("pp=2", 2), ("pp=4", 4), ("pp=2,dp=2", 4)], ids = ["pp2", "pp4", "pp2_ddp2"]
)
def test_tied_embeddings_train_as_in_one_process(layout, world, trainer, clip, tmp_path):
    pytest.importorskip("trl")
    from safetensors.torch import load_file

    if trainer == "dpo" and "dp=2" in layout:
        pytest.skip(
            "TRL writes the reference scores of an in-memory dataset where only rank 0 finds them"
        )
    checkpoint("qwen3", str(tmp_path / "model"), tie_word_embeddings = True)
    path = str(tmp_path / "model")
    args = dict(learning_rate = 1e-3, max_grad_norm = clip, gradient_accumulation_steps = 2)
    if trainer == "dpo":
        args["precompute_ref_log_probs"] = True
    kw = dict(trainer = trainer, args = args, full = True, save = True)
    ddp = "dp=2" in layout
    one = train(str(tmp_path), "one", path, "dp=2" if ddp else "", 2 if ddp else 1, **kw)[0]
    ranks = train(str(tmp_path), "many", path, layout, world, **kw)
    last = world // (2 if ddp else 1) - 1
    first = [r for r in ranks if "stage 0" in r["stage"]]
    final = [r for r in ranks if f"stage {last}" in r["stage"]]
    embed = "model.embed_tokens.weight"
    for a, b in zip(first, final):
        assert torch.equal(a["weights"][embed], b["weights"].pop("lm_head.weight"))
        for grads in b["grads"].values():
            grad = grads.pop("lm_head.weight")
            assert not clip or grad is None
    if clip:
        norms = [[x["grad_norm"] for x in r["log"]] for r in (one, *ranks)]
        for other in norms[1:]:
            assert other == pytest.approx(norms[0], rel = 1e-5)
    else:  # no clip: tied grad and (on transformers 4.57) replica average both run after the reads
        for res in (*ranks, one):
            res["grads"] = {
                k: {n: g for n, g in v.items() if n != embed} for k, v in res["grads"].items()
            }
        for replicas in (first, final) if ddp else ():
            for k, grads in replicas[0]["grads"].items():
                other = replicas[1]["grads"][k]
                for n in grads:
                    grads[n] = other[n] = (grads[n] + other[n]) / 2
    if ddp:
        for pair in zip(first, final):
            same_training(pair, one, limit = 5e-5)
    else:
        same_training(ranks, one, limit = 5e-5)
    saved = [load_file(str(tmp_path / f"{n}_saved" / "model.safetensors")) for n in ("many", "one")]
    close(*saved, 5e-5, "saved model")
    assert sorted(os.listdir(tmp_path / "many_saved")) == sorted(os.listdir(tmp_path / "one_saved"))


@pytest.mark.parametrize("family", ["gemma3_text", "gemma4", "llama3.2"])
def test_other_tied_families_train_and_save_as_in_one_process(family, tmp_path):
    pytest.importorskip("trl")
    from safetensors.torch import load_file

    if family == "gemma4":
        pytest.importorskip("transformers.models.gemma4")
    wide = {} if family == "gemma4" else dict(tie_word_embeddings = True)
    if family == "llama3.2":
        wide["rope_scaling"] = LLAMA_32_ROPE
    path = str(tmp_path / "model")
    checkpoint(family.split("3.2")[0], path, **wide)
    kw = dict(trainer = "sft", args = dict(learning_rate = 1e-3), full = True, save = True)
    [one] = train(str(tmp_path), "one", path, **kw)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    [head] = [k for k in two[1]["weights"] if k.endswith("lm_head.weight")]
    [embed] = [k for k in two[0]["weights"] if k.endswith("embed_tokens.weight")]
    assert torch.equal(two[1]["weights"].pop(head), two[0]["weights"][embed])
    assert any(g[embed] is not None for g in one["grads"].values())
    for grads in two[1]["grads"].values():
        assert grads.pop(head) is None
    same_training(two, one, limit = 5e-5)
    saved = [load_file(str(tmp_path / f"{n}_saved" / "model.safetensors")) for n in ("two", "one")]
    close(*saved, 5e-5, "saved model")


def test_a_checkpoint_holds_one_copy_and_resumes(tmp_path):
    pytest.importorskip("trl")
    checkpoint("qwen3", str(tmp_path / "model"), tie_word_embeddings = True)
    path = str(tmp_path / "model")
    args = dict(max_steps = 4, save_strategy = "steps", save_steps = 2, optim = "adamw_8bit")
    kw = dict(trainer = "sft", full = True, args = args)
    whole = train(str(tmp_path), "whole", path, "pp=2", 2, **kw)
    folder = tmp_path / "whole_run" / "checkpoint-2"
    files = [
        torch.load(folder / "unsloth_tp" / f"rank{r:05d}.pt", weights_only = False)["trainables"]
        for r in range(2)
    ]
    assert "model.embed_tokens.weight" in files[0] and "lm_head.weight" not in files[1]
    again = train(str(tmp_path), "again", path, "pp=2", 2, resume = str(folder), **kw)
    for res in (whole, again):
        assert torch.equal(
            res[0]["weights"]["model.embed_tokens.weight"], res[1]["weights"]["lm_head.weight"]
        )
    for a, b in zip(again, whole):
        close(a["weights"], b["weights"], 1e-6, "resumed weights")


@pytest.mark.parametrize(
    "saved,resumed", [(("", 1), ("pp=2", 2)), (("pp=2", 2), ("", 1)), (("pp=2", 2), ("pp=4", 4))]
)
def test_a_checkpoint_resumes_on_another_layout(saved, resumed, tmp_path):
    pytest.importorskip("trl")
    path = str(tmp_path / "model")
    checkpoint("qwen3", path, tie_word_embeddings = True)
    args = dict(max_steps = 4, save_strategy = "steps", save_steps = 2, weight_decay = 0.01)
    kw = dict(trainer = "sft", full = True, args = args)
    whole = train(str(tmp_path), "whole", path, *saved, **kw)
    folder = str(tmp_path / "whole_run" / "checkpoint-2")
    again = train(str(tmp_path), "again", path, *resumed, resume = folder, **kw)
    for ranks in (whole, again):
        if len(ranks) > 1:
            head = ranks[-1]["weights"].pop("lm_head.weight")
            assert torch.equal(head, ranks[0]["weights"]["model.embed_tokens.weight"])
    close(merged(again, "weights"), merged(whole, "weights"), 5e-5, "resumed weights")


@pytest.mark.parametrize(
    "optim", ["sgd", "adamw_torch_fused"]
)  # the fused one unscales in its step
@pytest.mark.parametrize("clip", [1.0, 0.0], ids = ["clip", "no_clip"])
@pytest.mark.parametrize("overflow", [False, True], ids = ["finite", "overflow"])
def test_a_loss_scale_covers_both_parts_of_the_gradient(
    overflow, clip, optim, tmp_path, monkeypatch
):
    pytest.importorskip("trl")
    from tests import pp_gloo_train as g

    start = "trainer.train(resume_from_checkpoint"
    assert start in g.RUN
    part = """
if "RANK" in os.environ:
    trainer.accelerator.scaler = torch.amp.GradScaler("cpu", init_scale = 1024.0)
if cfg["overflow"] and os.environ["RANK"] == "1":
    backward = trainer.training_step
    def training_step(*args, **kwargs):
        loss = backward(*args, **kwargs)
        if trainer.state.global_step == 1:
            model.get_output_embeddings().weight.grad[0, 0] = float("inf")
        return loss
    trainer.training_step = training_step
"""
    end = "torch.save(\n    dict(\n"
    assert end in g.RUN
    run = g.RUN.replace(start, part + start, 1)
    scale = "        scale = getattr(trainer.accelerator.scaler, 'get_scale', float)(),\n"
    monkeypatch.setattr(g, "RUN", run.replace(end, end + scale, 1))
    path = str(tmp_path / "model")
    checkpoint("qwen3", path, tie_word_embeddings = True)
    kw = dict(trainer = "sft", full = True, overflow = overflow)
    kw["args"] = dict(max_grad_norm = clip, optim = optim)
    two = train(str(tmp_path), "two", path, "pp=2", 2, **kw)
    head = two[1]["weights"].pop("lm_head.weight")
    assert torch.equal(head, two[0]["weights"]["model.embed_tokens.weight"])
    assert [res["scale"] for res in two] == [512.0 if overflow else 1024.0] * 2
    assert head.isfinite().all()
    if not overflow:
        [one] = train(str(tmp_path), "one", path, **kw)
        close(merged(two, "weights"), one["weights"], 5e-5, "weights")


def test_uneven_stages_exchange_once_per_step_under_stochastic_rounding(tmp_path, monkeypatch):
    pytest.importorskip("trl")
    from tests import pp_gloo_train as g

    start, dtype = (
        "trainer.train(resume_from_checkpoint",
        'dtype = torch.float32 if cfg.get("dtype"',
    )
    end = "torch.save(\n    dict(\n"
    assert start in g.RUN and dtype in g.RUN and end in g.RUN
    count = """
from unsloth.models.pp_native import PipelineParallel
from unsloth.optimizers import bf16_stochastic_rounding as rounding
sent, rounded = [], []
def counted(owner, name, calls):
    original = getattr(owner, name)
    def call(*args, **kwargs):
        calls.append(name)
        return original(*args, **kwargs)
    setattr(owner, name, call)
counted(PipelineParallel, "send_tied_weight", sent)
counted(rounding, "_wrap_torch", rounded)
"""
    run = g.RUN.replace(dtype, 'dtype = torch.bfloat16 if cfg.get("dtype"').replace(
        start, count + start, 1
    )
    results = "        sent = len(sent), rounded = len(rounded), stepped = len(trainer.optimizer.state),\n"
    monkeypatch.setattr(g, "RUN", run.replace(end, end + results, 1))
    path = str(tmp_path / "model")
    checkpoint("qwen3", path, layers = 3, tie_word_embeddings = True)
    two = train(str(tmp_path), "two", path, "pp=2", 2, trainer = "sft", full = True, timeout = 300)
    head = two[1]["weights"].pop("lm_head.weight")
    assert head.dtype == torch.bfloat16
    assert torch.equal(head, two[0]["weights"]["model.embed_tokens.weight"])
    assert [res["sent"] for res in two] == [3, 3]
    assert all(res["rounded"] for res in two)
    assert two[0]["stepped"] != two[1]["stepped"]


def test_a_save_refuses_copies_that_differ(tmp_path, monkeypatch):
    pytest.importorskip("trl")
    from tests import pp_gloo_train as g

    line = 'if cfg.get("save"):\n'
    assert line in g.RUN
    part = (
        'if os.environ.get("RANK") == "1":\n    with torch.no_grad():\n'
        "        model.get_output_embeddings().weight[0, 0] += 1\n"
    )
    monkeypatch.setattr(g, "RUN", g.RUN.replace(line, part + line, 1))
    checkpoint("qwen3", str(tmp_path / "model"), tie_word_embeddings = True)
    with pytest.raises(AssertionError, match = "hold different values of the tied"):
        train(
            str(tmp_path),
            "two",
            str(tmp_path / "model"),
            "pp=2",
            2,
            trainer = "sft",
            full = True,
            save = True,
        )
