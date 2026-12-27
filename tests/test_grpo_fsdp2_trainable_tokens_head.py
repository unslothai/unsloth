# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO looks at the output head before its first forward: with trained token rows FSDP2 must gather it for that."""

import ast
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _rendezvous_port import free_port  # noqa: E402

SOURCE = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
NAME = "_unsloth_grpo_head_hooked"


def _head_hooked():
    tree = ast.parse(SOURCE.read_text(encoding = "utf-8"))
    (node,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == NAME]
    scope = {"torch": torch, "os": os}
    exec(compile(ast.Module(body = [node], type_ignores = []), str(SOURCE), "exec"), scope)
    return scope[NAME]


def _model():
    import peft.tuners.lora.torchao as peft_torchao
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    # PEFT below 0.19 cannot import the newest torchao.
    peft_torchao.is_torchao_available = lambda: False
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 96,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    rows = {"lm_head": [3, 7, 90], "embed_tokens": [3, 7, 90]}
    lora = LoraConfig(r = 4, target_modules = ["q_proj"], trainable_token_indices = rows)
    model = get_peft_model(LlamaForCausalLM(config), lora)
    for name, param in model.named_parameters():
        if "trainable_tokens_delta" in name:
            param.data.add_(1.0)
    return model


def _worker(rank, port, head_unit, distill):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    dist.init_process_group("gloo", rank = rank, world_size = 2)
    try:
        ids = torch.arange(24).view(2, 12)
        plain = _model()
        want = plain(input_ids = ids).logits
        model = _model()
        mesh = init_device_mesh("cpu", (2,))
        fully_shard(model.get_base_model().model.layers[0], mesh = mesh)
        if head_unit:
            base = model.get_base_model()
            fully_shard([base.model.norm, base.lm_head], mesh = mesh)
        fully_shard(model, mesh = mesh)
        if distill:
            from test_tp_native_gloo import _import_checkout_unsloth

            _import_checkout_unsloth()
            from unsloth.models._on_policy_distillation import score_completion_logps

            mask = torch.ones(2, 6, dtype = torch.long)
            rows = (ids[:, :6], mask, ids[:, 6:], mask)
            assert torch.equal(
                score_completion_logps(model, *rows), score_completion_logps(plain, *rows)
            )
            return
        assert _head_hooked()(model) == _head_hooked()(plain)
        assert torch.equal(
            model.get_output_embeddings().weight, plain.get_output_embeddings().weight
        )
        torch.testing.assert_close(model(input_ids = ids).logits, want)
    finally:
        dist.destroy_process_group()


def _spawn(*args):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("gloo backend unavailable")
    mp.spawn(_worker, args = (free_port(), *args), nprocs = 2, join = True)


LAYOUTS = pytest.mark.parametrize("head_unit", [False, True], ids = ["native", "accelerate"])


@LAYOUTS
def test_the_head_check_works_on_a_sharded_model(head_unit):
    _spawn(head_unit, False)


@LAYOUTS
def test_on_policy_distillation_scores_a_sharded_model(head_unit):
    pytest.importorskip("unsloth_zoo")
    _spawn(head_unit, True)
