# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _nemochonk_reference  # noqa: E402
from _ep_layout_runs import (  # noqa: E402, F401
    _launch,
    _run,
    _same_adapter,
    _tokenizer,
    pytestmark,
)
from test_ep_nemochonk_gloo import work  # noqa: E402, F401


@pytest.mark.parametrize("mode", ["experts-noaux", "loaded-experts-gc-noaux"])
def test_tp_nemochonk_matches_one_process(work, mode):  # noqa: F811
    one = _run(work, "tp_one", 1, mode = "experts-noaux", family = "nemochonk")[0]
    for got in _run(work, f"tp_{mode}", 2, "tp=2", mode = mode, family = "nemochonk"):
        assert got["loss"] == pytest.approx(one["loss"], abs = 1e-4)
        assert got["norm"][0] == pytest.approx(one["norm"][0], rel = 1e-3)
    _same_adapter(work, "tp_one", f"tp_{mode}")


_GENERATE = """
import os, sys
sys.path.insert(0, sys.argv[2])
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from unsloth import FastModel
from unsloth.models import tp_native, tp_replica

dist.init_process_group("gloo")
torch.manual_seed(0)
ids = torch.randint(5, 500, (3, 20))
mask = torch.ones_like(ids)
mask[1, :7] = 0

def load():
    model, _ = FastModel.from_pretrained(os.path.join(sys.argv[1], "model"), max_seq_length = 64,
        dtype = torch.float32, load_in_4bit = False, local_files_only = True)
    model.float()  # a CPU without bfloat16 stores weights it takes for frozen in it, and rounds their steps
    for name, p in model.named_parameters():
        p.requires_grad_("self_attn" in name and "indexer" not in name)
    return model

def step(model, optimizer):
    model.train()
    optimizer.zero_grad()
    loss = model(input_ids = ids, attention_mask = mask, labels = ids.masked_fill(mask == 0, -100)).loss
    loss.backward()
    optimizer.step()
    return loss.item()

def heads(model):
    return [(m.heads, m.o_norm.groups if hasattr(m, "o_norm") else 0) for m in model.modules() if type(m).__name__.endswith("Attention")]

one, two = models = load(), load()
tp_native.apply_tensor_parallel(two, init_device_mesh("cpu", (2,), mesh_dim_names = ("tp",))["tp"])
optimizers = [torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr = 0.05) for m in models]
whole = heads(one)
local = [(h // 2, groups // 2) for h, groups in whole]
assert heads(two) == local
for _ in range(2):  # the second round trains on what the generation put back
    a, b = map(step, models, optimizers)
    assert abs(a - b) < 1e-4
    answers = [m.eval().generate(input_ids = ids, attention_mask = mask, max_new_tokens = 8, do_sample = False, pad_token_id = 1) for m in models]
    assert torch.equal(*answers)
    assert heads(two) == local
tp_replica.gather_replica(two, "all", keep = True, what = "test")
assert heads(two) == whole
for (name, a), b in zip(one.named_parameters(), two.parameters()):
    torch.testing.assert_close(b.detach(), a.detach(), rtol = 0, atol = 1e-5, msg = name)
"""


def test_tp_nemochonk_generates_between_training_steps(tmp_path):
    """GRPO's order: each generation needs whole heads in both attentions, each step the local ones."""
    from unsloth.models.nemochonk.convert import convert_checkpoint

    params = _nemochonk_reference.params(idx_topk = 6, heads = 4)
    params["vocab_size"] = 512
    _nemochonk_reference.make(str(tmp_path / "released"), params)
    convert_checkpoint(str(tmp_path / "released"), str(tmp_path / "model"))
    _tokenizer(tmp_path / "model", 512)
    (tmp_path / "probe.py").write_text(_GENERATE)
    codes, text = _launch(tmp_path, "generate", 2, None, ["generate", "1", "-", "plain"])
    assert not any(codes), text


@pytest.mark.parametrize("name", ["q_proj", "o_proj", "qkv_conv", "decay_log"])
def test_a_plan_that_names_nemochonk_attention_is_refused(name):
    from unsloth.models import tp_native
    from unsloth.models.nemochonk.modeling import NemoChonkLinearAttention

    sizes = dict(linear_num_heads = 4, linear_key_head_dim = 8, linear_value_head_dim = 8)
    sizes.update(linear_num_householder = 2, linear_conv_kernel = 4, linear_decay_lower_bound = None)
    config = types.SimpleNamespace(hidden_size = 32, rms_norm_eps = 1e-5, **sizes)
    attention = NemoChonkLinearAttention(config, 0)
    key = f"layers.*.self_attn.{name}"
    args = ("model.layers.0.self_attn", attention)
    with pytest.raises(ValueError, match = "drop .*" + name):
        tp_native._nemochonk_attention_region(
            *args, [(key, tp_native._pattern(key), "colwise")], True, 2
        )
    region = tp_native._nemochonk_attention_region(*args, [], False, 2)
    assert region.child_params[0][2] == (32, 64, 64)  # the convolution's q, k and v channels
