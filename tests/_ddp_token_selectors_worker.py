# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

import importlib.util
import os
import sys

import torch
import torch.distributed as dist
import transformers
from torch import nn
from transformers import GenerationMixin, LlamaConfig, PreTrainedModel
from transformers.modeling_layers import GradientCheckpointingLayer

HELPER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "models",
    "_ddp_defaults.py",
)
STEPS = 3


class Indexer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(16, 16, bias = False)
        self.k_proj = nn.Linear(16, 16, bias = False)

    def forward(self, x):
        return (self.q_proj(x) @ self.k_proj(x).transpose(-1, -2)).topk(2, dim = -1).indices


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 16))
        self.e_score_correction_bias = nn.Parameter(torch.zeros(4))
        self.expert_bias = nn.Parameter(torch.zeros(4))

    def forward(self, x):
        scores = torch.sigmoid(x @ self.weight.T)
        index = (scores + self.e_score_correction_bias + self.expert_bias).topk(2, dim = -1).indices
        return x * scores.gather(-1, index).sum(-1, keepdim = True)


class Attention(GradientCheckpointingLayer):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(16, 16, bias = False)
        self.k_proj = nn.Linear(16, 16, bias = False)
        self.v_proj = nn.Linear(16, 16, bias = False)
        self.k_norm = nn.LayerNorm(16)
        self.indexer = Indexer()
        self.is_kv_shared_layer = self.reuses_kv = False
        self.gate = None

    def forward(self, x):
        if self.gate is not None:
            x = self.gate(x)
        if self.reuses_kv:
            return self.q_proj(x)
        scores = self.q_proj(x) @ self.k_norm(self.k_proj(x)).transpose(-1, -2)
        mask = torch.full_like(scores, -10.0).scatter(-1, self.indexer(x), 0.0)
        return torch.softmax(scores + mask, -1) @ self.v_proj(x)


class SparseForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = LlamaConfig
    supports_gradient_checkpointing = True

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(64, 16)
        self.layers = nn.ModuleList(Attention() for _ in range(2))
        self.lm_head = nn.Linear(16, 64, bias = False)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self,
        input_ids = None,
        labels = None,
        **kwargs,
    ):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = x + layer(x)
        logits = self.lm_head(x)
        loss = nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return {"loss": loss, "logits": logits}


def main(mode, out_dir):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 64, hidden_size = 16, num_hidden_layers = 2, num_attention_heads = 1)
    model = SparseForCausalLM(config)
    unused = (".indexer.",)
    if mode.startswith("router_bias"):
        for layer in model.layers:
            layer.gate = Router()
        unused += (".e_score_correction_bias", ".expert_bias")
    if mode.startswith("shared_kv"):
        model.layers[1].is_kv_shared_layer = True
        # Without a cache, older transformers versions run the layer's own weights after all.
        model.layers[1].reuses_kv = "own" not in mode
        if model.layers[1].reuses_kv:
            unused += ("layers.1.k_proj.", "layers.1.v_proj.", "layers.1.k_norm.")
    if mode.endswith("lora"):
        import peft.tuners.lora.torchao as peft_torchao
        from peft import LoraConfig, get_peft_model

        # PEFT 0.18 cannot import a newer torchao, which nothing here uses.
        peft_torchao.is_torchao_available = lambda: False
        model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "k_proj"]))
    selectors = {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if any(u in n for u in unused) and p.requires_grad
    }
    learning = {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if not any(u in n for u in unused) and p.requires_grad
    }
    assert selectors and learning
    g = torch.Generator().manual_seed(1)
    rows = [
        {"input_ids": ids, "labels": ids} for ids in torch.randint(1, 60, (16, 12), generator = g)
    ]
    args = transformers.TrainingArguments(
        output_dir = out_dir,
        per_device_train_batch_size = 2,
        max_steps = STEPS,
        learning_rate = 0.1,
        gradient_checkpointing = True,
        gradient_checkpointing_kwargs = {"use_reentrant": False},
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        dataloader_num_workers = 0,
    )
    spec = importlib.util.spec_from_file_location("_unsloth_ddp_defaults_selectors", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.unsloth_default_ddp_find_unused_parameters(args, model)
    trainer = transformers.Trainer(model = model, args = args, train_dataset = rows)
    assert module.install_unsloth_ddp_comm_defaults(trainer)
    trainer.train()
    assert trainer.model_wrapped.find_unused_parameters is False
    now = dict(model.named_parameters())
    assert all(torch.equal(now[n], p) for n, p in selectors.items()), "an unused weight moved"
    assert any(not torch.equal(now[n], p) for n, p in learning.items()), "nothing trained"
    total = torch.stack([p.detach().double().sum() for p in now.values()])
    ranks = [torch.zeros_like(total) for _ in range(dist.get_world_size())]
    dist.all_gather(ranks, total)
    assert torch.equal(ranks[0], ranks[1]), "ranks diverged"
    print("RANK_OK", flush = True)
    dist.barrier()
    sys.stderr.flush()
    # Teardown can wedge on a gloo C++ thread past the parent's timeout.
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
