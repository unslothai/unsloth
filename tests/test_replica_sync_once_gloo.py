# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""bf16 weights step one at a time with random rounding: data parallel rows of stages or tensor parallel groups still
average their gradients once per step, and split experts sum theirs once."""

import os
import sys

import pytest

from tests import pp_gloo_train as script

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ep_layout_runs import _PROBE, _run, _tokenizer  # noqa: E402

COUNT = """
import atexit
from unsloth.models import tp_native as tpn
averaged, real_average = [], tpn._dp_average
def counted_average(params, mesh):
    averaged.append(len(params))
    return real_average(params, mesh)
tpn._dp_average = counted_average
import unsloth.models.pp_env as ppe
ppe._dp_average = counted_average
atexit.register(lambda: print("AVERAGED", len(averaged), min(averaged), flush = True))
"""


@pytest.mark.parametrize("clip", [1.0, 0.0], ids = ["clip", "no_clip"])
@pytest.mark.parametrize("layout", ["pp=2,dp=2", "tp=2,dp=2"])
def test_replicas_average_once_per_step(layout, clip, tmp_path, monkeypatch):
    pytest.importorskip("trl")
    mark = "\ngrads, times = "
    assert script.RUN.count(mark) == 1
    monkeypatch.setattr(script, "RUN", script.RUN.replace(mark, COUNT + mark))
    path = str(tmp_path / "model")
    script.checkpoint("llama", path)
    kw = dict(trainer = "sft", dtype = "auto", full = True, env = dict(UNSLOTH_CPU_BF16 = "1"))
    args = dict(max_steps = 2, max_grad_norm = clip)
    ranks = script.train(str(tmp_path), "four", path, layout, 4, args = args, **kw)
    [one] = script.train(
        str(tmp_path), "one", path, args = dict(args, gradient_accumulation_steps = 2), **kw
    )
    for rank, res in enumerate(ranks):
        log = (tmp_path / f"four.{rank}.log").read_text()
        count, weights = map(int, log.split("AVERAGED ")[1].split()[:2])
        assert count == 2 and weights > 10, (rank, count, weights)
        assert res["loss"] == pytest.approx(one["loss"], abs = 5e-3)


@pytest.fixture(scope = "module")
def moe(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    import transformers

    out = tmp_path_factory.mktemp("replica_sync_moe")
    torch.manual_seed(190)
    config = transformers.Qwen3MoeConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 64,
        moe_intermediate_size = 64,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        num_experts = 4,
        num_experts_per_tok = 2,
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
        tie_word_embeddings = False,
    )
    transformers.Qwen3MoeForCausalLM(config).save_pretrained(out / "qwen3_moe")
    _tokenizer(out / "qwen3_moe", 128)
    (out / "probe.py").write_text(_PROBE)
    return out


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
@pytest.mark.parametrize("layout", ["ep=2,dp=4,pp=2", "ep=2,dp=4,tp=2"])
def test_split_experts_of_bf16_adapters_train_as_in_one_process(layout, moe):
    [one] = _run(moe, "one", 1, accumulate = 4, mode = "bf16-noaux")
    for res in _run(moe, layout, 8, layout, mode = "bf16-noaux"):
        assert res["experts"] and res["trained"] == one["trained"] == ["torch.bfloat16"]
        # Adam hides a constant factor on the gradients until they overflow, so read them after the step.
        assert len(res["grown"]) > 4 and set(res["grown"]) == {1.0}, set(res["grown"])
        assert res["loss"] == pytest.approx(one["loss"], abs = 5e-3), (res["loss"], one["loss"])
