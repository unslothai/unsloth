# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Packed MoE rows with the router loss: native FSDP2 trains the gradients of plain DDP, filler left out of the loss."""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]

_CODE = r"""
import inspect, os, sys, torch, tokenizers
import unsloth
from unsloth import FastLanguageModel
from datasets import Dataset
from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM
from trl import SFTConfig, SFTTrainer

root, out, rank, V = sys.argv[1], sys.argv[2], int(os.environ["RANK"]), 128
mine = f"{root}/model{rank}"
torch.manual_seed(0)
Qwen3MoeForCausalLM(Qwen3MoeConfig(
    vocab_size = V, hidden_size = 32, intermediate_size = 64, moe_intermediate_size = 16,
    num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
    num_experts = 4, num_experts_per_tok = 2, decoder_sparse_step = 1, mlp_only_layers = [],
    output_router_logits = True, router_aux_loss_coef = 0.5, max_position_embeddings = 512, tie_word_embeddings = False,
    bos_token_id = 3, eos_token_id = 2, pad_token_id = 1,
)).save_pretrained(mine)
tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(V)}, unk_token = "t0"))
tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object = tk, unk_token = "t0", pad_token = "t1", eos_token = "t2").save_pretrained(mine)
model, tok = FastLanguageModel.from_pretrained(mine, max_seq_length = 128, dtype = torch.float32, load_in_4bit = False,
    full_finetuning = True, use_gradient_checkpointing = False, local_files_only = True)
g = torch.Generator().manual_seed(1)
# Packed into rows of 100, 90, 70 and 60 tokens: every batch of two has filler.
data = Dataset.from_list([dict(input_ids = torch.randint(4, V, (n,), generator = g).tolist()) for n in (100, 90, 70, 60)])
args = SFTConfig(output_dir = f"{out}_tr", max_length = 101, packing = True, per_device_train_batch_size = 2, max_steps = 1,
    learning_rate = 1.0, optim = "sgd", lr_scheduler_type = "constant", warmup_steps = 0, max_grad_norm = 0, logging_steps = 1,
    report_to = "none", save_strategy = "no", dataset_num_proc = 1, use_cpu = True, bf16 = False, fp16 = False)
trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = data, args = args)
start = {n: p.detach().clone() for n, p in Qwen3MoeForCausalLM.from_pretrained(mine, dtype = torch.float32).named_parameters()}
trainer.train()
full = {n: (p.full_tensor() if hasattr(p, "full_tensor") else p).detach() for n, p in trainer.model.named_parameters()}
aux = [h["aux_loss"] for h in trainer.state.log_history if "aux_loss" in h]
inner = next(m for m in trainer.model.modules() if type(m).__name__.endswith("Qwen3MoeForCausalLM"))
if rank == 0:
    torch.save(dict(start = start, grads = {n.replace("module.", ""): p for n, p in full.items()}, aux = aux, name = type(inner).__name__,
                    file = inspect.getmodule(type(inner)).__name__), out)
torch.distributed.barrier()
os._exit(0)
"""


def _train(tmp_path, layout):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_PARALLEL")}
    env.update(
        PYTHONPATH = os.pathsep.join([str(_ROOT), os.environ.get("PYTHONPATH", "")]),
        CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_CPU = "1", UNSLOTH_CPU_THREADS = "1", OMP_NUM_THREADS = "1", HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / f"cache_{layout}"), WORLD_SIZE = "2", LOCAL_WORLD_SIZE = "2",
        MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), **({"UNSLOTH_PARALLEL": "fsdp=1"} if layout == "fsdp2" else {}),
    )  # fmt: skip
    out, root = tmp_path / f"{layout}.pt", tmp_path / layout
    root.mkdir()
    ranks = [
        subprocess.Popen(
            [sys.executable, "-c", _CODE, str(root), str(out)],
            env = {**env, "RANK": str(r), "LOCAL_RANK": str(r)},
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
        )
        for r in (0, 1)
    ]
    try:
        logs = [p.communicate(timeout = 400)[0] for p in ranks]
    finally:
        for p in ranks:
            p.kill()
    assert [p.returncode for p in ranks] == [0, 0], "\n".join(log[-3000:] for log in logs)
    return torch.load(out, weights_only = False)


def test_packed_router_loss_matches_ddp(tmp_path):
    pytest.importorskip("trl")
    ddp, fsdp2 = _train(tmp_path, "ddp"), _train(tmp_path, "fsdp2")
    assert fsdp2["name"].startswith("FSDP") and not ddp["name"].startswith("FSDP")
    assert set(ddp["grads"]) == set(fsdp2["grads"]) == set(ddp["start"])
    grads = [{n: run["grads"][n] - w for n, w in run["start"].items()} for run in (ddp, fsdp2)]
    size = sum(g.double().square().sum() for g in grads[0].values()) ** 0.5
    off = sum((g - grads[1][n]).double().square().sum() for n, g in grads[0].items()) ** 0.5
    assert size > 0 and off / size < 1e-5, float(off / size)
    assert fsdp2["aux"] == pytest.approx(ddp["aux"], rel = 1e-6)  # older TRL logs none
    # Code that finds a model's helpers by its class reads this module.
    assert fsdp2["file"] == ddp["file"] == "transformers.models.qwen3_moe.modeling_qwen3_moe"


_CLASSES = r"""
import copy, io, os, pickle, sys, torch
import unsloth
from torch.distributed.fsdp import FSDPModule, fully_shard
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
from unsloth.models.fsdp2_native import _fully_shard
from unsloth.models.fsdp2_save import _class_before_fully_shard

torch.distributed.init_process_group("gloo", init_method = f"file://{sys.argv[1]}", rank = 0, world_size = 1)
mesh = torch.distributed.init_device_mesh("cpu", (1,))
model = Qwen3MoeForCausalLM(Qwen3MoeConfig(vocab_size = 16, hidden_size = 8, intermediate_size = 8, moe_intermediate_size = 8,
    num_hidden_layers = 1, num_attention_heads = 1, num_key_value_heads = 1, head_dim = 8, num_experts = 2, num_experts_per_tok = 1))
want = {k: v.clone() for k, v in model.state_dict().items()}
layer, table = model.model.layers[0], model.model.embed_tokens
for module in (layer, table, model):
    own = type(module)
    _fully_shard(fully_shard, module, mesh = mesh)
    assert isinstance(module, FSDPModule) and type(module).__name__ == "FSDP" + own.__name__
    assert own.__module__.startswith("torch.") or _class_before_fully_shard(module) is own
home = Qwen3MoeForCausalLM.__module__
assert type(model).__module__ == type(layer).__module__ == home, (type(model), type(layer))
# torch.compile skips the hook guards of classes named after torch.nn.modules.
assert not type(table).__module__.startswith("torch.nn"), type(table)
assert Qwen3MoeForCausalLM.__module__ == home and torch.nn.Embedding.__module__.startswith("torch.nn")
for whole in (pickle.dumps, lambda m: torch.save(m, io.BytesIO()), copy.deepcopy):
    try:
        whole(model)
    except (pickle.PicklingError, AttributeError, AssertionError, TypeError, RuntimeError, NotImplementedError):
        continue
    raise AssertionError("a sharded model was serialized as a whole")
state = io.BytesIO()
torch.save({k: v.full_tensor() for k, v in model.state_dict().items()}, state)
state.seek(0)
plain = Qwen3MoeForCausalLM(model.config)
assert type(plain) is Qwen3MoeForCausalLM
plain.load_state_dict(torch.load(state, weights_only = True))
assert all(torch.equal(plain.state_dict()[k], v) for k, v in want.items())
torch.distributed.destroy_process_group()
"""


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over a local file store")
def test_sharded_classes_name_the_model_file_but_not_torch_nn(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_PARALLEL")}
    env.update(
        PYTHONPATH = os.pathsep.join([str(_ROOT), os.environ.get("PYTHONPATH", "")]),
        CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_CPU = "1", OMP_NUM_THREADS = "1", HF_HUB_OFFLINE = "1",
    )  # fmt: skip
    run = subprocess.run(
        [sys.executable, "-c", _CLASSES, str(tmp_path / "store")],
        env = env,
        capture_output = True,
        text = True,
        timeout = 400,
    )
    assert run.returncode == 0, run.stderr[-3000:]
