# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Replicas differ on purpose: their micro-batch counts must agree, or the run hangs."""

import pathlib

import pytest
import torch
from tests import pp_gloo_train
from tests.pp_gloo_train import moe_layer_modes, ran_compiled, train

pytest.importorskip("trl")
pytestmark = pytest.mark.timeout(900)

GRPO = dict(
    num_generations = 4, max_completion_length = 12, max_prompt_length = 64, temperature = 1.0, learning_rate = 1e-3,
    beta = 0.0, loss_type = "bnpo", router_aux_loss_coef = 0.0, steps_per_generation = 1,
)  # fmt: skip

# Completions follow the prompt, not the rank's seed; the widest prompts' batch ends after 3 tokens.
_ROLLOUTS = """
from unsloth.models import pp_driver
from unsloth.models.pp_env import replica_refusal
pp_driver.PipelineDriver._parts = lambda self, tokens: 2 if tokens % 8 else 4
if four:  # 4-bit experts compute in bf16, which rounds each rank's part of a sum: float32 shows the layout alone
    for name, module in list(sys.modules.items()):
        if "moe_utils" in name and hasattr(module, "moe_compute_dtype"):
            module.moe_compute_dtype = lambda hidden_states: torch.float32
rollouts = []
if kind == "grpo":
    sample = model.generate
    def generate(*args, **kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        torch.manual_seed(int((ids * torch.arange(1, ids.shape[1] + 1)).sum()))
        stop = ids.shape[1] + (3 if ids.shape[1] >= 8 else 9)
        def end(seen, scores):
            if seen.shape[1] >= stop:
                scores = torch.full_like(scores, -float("inf"))
                scores[:, 2] = 0
            return scores
        kwargs["logits_processor"] = [end]
        out = sample(*args, **kwargs)
        rollouts.append(getattr(out, "sequences", out)[:, ids.shape[1]:].tolist())
        return out
    model.__dict__["generate"] = generate
"""


def _model(
    family,
    tmp_path,
    dense = (),
):
    from tests.test_ep_x_pp_gloo import _qwen3_moe, _tokenizer, _wrapper_fixture

    path = tmp_path / "model"
    if family == "qwen3_moe":
        _qwen3_moe(path, dense)
        _tokenizer(path, 128)
    else:
        _wrapper_fixture(tmp_path, family)
        (tmp_path / family).rename(path)
        (path / "words").touch()
    return str(path)


def _adapter(tmp_path, name):
    from safetensors.torch import load_file
    return load_file(str(tmp_path / f"{name}_saved" / "adapter_model.safetensors"))


def _compare(
    tmp_path,
    monkeypatch,
    family,
    trainer,
    limit,
    args = None,
    dense = (),
    **kw,
):
    run = pp_gloo_train.RUN
    for anchor, code in (
        ("trainer.train(", _ROLLOUTS),
        (
            "times = times,",
            "rollouts = rollouts, refusal = stage and replica_refusal(stage, 'generate'), ",
        ),
    ):
        assert run.count(anchor) == 1, anchor
        run = run.replace(anchor, code + anchor)
    monkeypatch.setattr(pp_gloo_train, "RUN", run)
    path = _model(family, tmp_path, dense)
    kw = dict(trainer = trainer, save = True, rows = 24, **kw)
    args = args or {}
    [one] = train(str(tmp_path), "one", path, args = dict(args, gradient_accumulation_steps = 2), **kw)
    for on in moe_layer_modes():
        four = train(str(tmp_path), f"four{on}", path, "ep=2,pp=2", 4, args = args, compile = on, **kw)
        ran_compiled(four, on)
        # Every rank refuses to rebuild the whole model, or the others wait for it.
        assert all("UNSLOTH_EP_SIZE" in (r["refusal"] or "") for r in four)
        drivers = [r for r in four if "stage 1 / 2" in r["stage"]]
        assert len(drivers) == 2 and drivers[0]["driver"]["backwards"] > 0
        for got in drivers:
            assert got["loss"] == pytest.approx(one["loss"], abs = 10 * limit)
            norms = [[x["grad_norm"] for x in r["log"]] for r in (got, one)]
            assert norms[0] == pytest.approx(norms[1], rel = 10 * limit)
        want, have = _adapter(tmp_path, "one"), _adapter(tmp_path, f"four{on}")
        assert set(want) == set(have) and any("experts" in k for k in want)
        size = sum(float(v.double().square().sum()) for v in want.values()) ** 0.5
        apart = sum(float((have[k].double() - v.double()).square().sum()) for k, v in want.items())
        assert apart**0.5 <= limit * size, apart**0.5 / size
    return one, drivers


@pytest.mark.parametrize("bits", ["float32", "4bit"])
@pytest.mark.parametrize("family", ["qwen3_moe", "qwen4_moe", "gemma4"])
def test_grpo_matches_one_process(family, bits, tmp_path, monkeypatch):
    four = bits == "4bit"
    if four:
        pytest.importorskip("bitsandbytes")
    # Small random Gemma 4 amplifies rounding: in float32, weights moved by 1e-7 change its third norm by 16%.
    limit = 5e-4 if family == "gemma4" else 5e-6
    kw = dict(four = four, gc = four, double = family == "gemma4" and not four)
    one, drivers = _compare(tmp_path, monkeypatch, family, "grpo", limit, GRPO, **kw)
    merged = [r for pair in zip(*(d["rollouts"] for d in drivers)) for r in pair]
    assert [[t[:3] for t in r] for r in merged] == [[t[:3] for t in r] for r in one["rollouts"]]
    widths = [[len(r[0]) for r in d["rollouts"]] for d in drivers]
    assert widths[0] != widths[1], widths


def test_grpo_with_experts_in_the_first_stage_only(tmp_path, monkeypatch):
    kw = dict(dense = (1, 2, 3), timeout = 400)
    _, drivers = _compare(tmp_path, monkeypatch, "qwen3_moe", "grpo", 5e-6, GRPO, **kw)
    assert not any("experts" in name for d in drivers for name in d["weights"])
    widths = [[len(r[0]) for r in d["rollouts"]] for d in drivers]
    assert widths[0] != widths[1], widths


@pytest.mark.parametrize("coef", [0.5, 0.0], ids = ["router-loss", "no-router-loss"])
def test_dpo_matches_one_process(coef, tmp_path, monkeypatch):
    _compare(tmp_path, monkeypatch, "qwen3_moe", "dpo", 2e-6, dict(router_aux_loss_coef = coef))


def test_replicas_agree_on_the_micro_batches(monkeypatch):
    from types import SimpleNamespace

    from unsloth.models import pp_driver

    batches = [dict(input_ids = torch.zeros(4, 8)), dict(input_ids = torch.zeros(6, 8))]
    cuts = [pp_driver.plan_cuts(b, b["input_ids"].shape[0], 8, 4) for b in batches]
    assert [len(c[1]) for c in cuts] == [4, 3]
    rounds = []

    def reduce(
        tensor,
        op = None,
        group = None,
    ):
        rounds.append(tensor.tolist())
        other = [3, 2, 2][min(len(rounds), 3) - 1]
        tensor.copy_(torch.minimum(tensor, torch.tensor([other, -other])))

    monkeypatch.setattr(
        pp_driver,
        "_dist",
        lambda: SimpleNamespace(all_reduce = reduce, ReduceOp = SimpleNamespace(MIN = 0)),
    )
    driver = SimpleNamespace(stage = SimpleNamespace(device = "cpu"), drivers = None)
    agreed = pp_driver.PipelineDriver._agree_on_cuts(driver, cuts[0], batches[0], 4, 8)
    assert len(agreed[1]) == 2 and sum(agreed[1]) == 4 and len(rounds) >= 2
