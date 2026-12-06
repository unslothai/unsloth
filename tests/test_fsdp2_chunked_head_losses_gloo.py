# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Chunked / fused lm_head losses (GKD, DPO family) under accelerate FSDP2, two gloo ranks on CPU.

The models go through accelerate's real ``fsdp2_prepare_model`` (with Unsloth's hook). The chunked path
reads ``lm_head.weight`` outside ``lm_head.forward``, so ``fsdp2_gather_output_head`` gathers the root and
the head's unit first. Each case checks, on the same sharded model:
- the chunked path engaged (its call counter moved);
- loss and gradients (a trainable lm_head and a LoRA weight) match TRL's full-logits path;
- ``UNSLOTH_FSDP2_CHUNKED_HEAD=0`` and FSDP1 keep the full-logits path.
"""

from __future__ import annotations

import os
import types

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
pytest.importorskip("torch.distributed.fsdp")
pytest.importorskip("peft")
pytest.importorskip("accelerate")
pytest.importorskip("trl")

if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip("gloo backend unavailable", allow_module_level = True)

VOCAB = 96


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _causal_forward(
    self,
    input_ids,
    attention_mask = None,
    **kwargs,
):
    """Unsloth's CausalLM forward: hidden states as ``.logits`` under UNSLOTH_RETURN_HIDDEN_STATES=1."""
    from transformers.modeling_outputs import CausalLMOutputWithPast

    hidden = self.model(
        input_ids = input_ids, attention_mask = attention_mask, use_cache = False
    ).last_hidden_state
    if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
        return CausalLMOutputWithPast(logits = hidden)
    return CausalLMOutputWithPast(logits = self.lm_head(hidden))


def _tiny(seed, lora):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        vocab_size = VOCAB,
        tie_word_embeddings = False,
    )
    torch.manual_seed(seed)
    base = LlamaForCausalLM(cfg).float()
    base.forward = types.MethodType(_causal_forward, base)
    if not lora:
        base.requires_grad_(False)
        return base
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        base,
        LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = ["q_proj", "v_proj", "down_proj"],
            lora_dropout = 0.0,
            init_lora_weights = False,
        ),
    )
    # A trainable head: its gradient must reach FSDP's reduce-scatter from outside lm_head.forward.
    model.base_model.model.lm_head.weight.requires_grad_(True)
    return model


def _accelerator(rank, mesh, plugin):
    return types.SimpleNamespace(
        state = types.SimpleNamespace(fsdp_plugin = plugin),
        torch_device_mesh = mesh,
        parallelism_config = types.SimpleNamespace(fsdp_dim_names = ("dp_shard",)),
        mixed_precision = "no",
        device = torch.device("cpu"),
        is_main_process = rank == 0,
        scaler = None,
        unwrap_model = lambda m: m,
    )


def _grads(model):
    from torch.distributed.tensor import DTensor

    out = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
        out[name] = g.detach().clone()
        p.grad = None
    return out


def _compare(a, b):
    assert set(a) == set(b), (sorted(a), sorted(b))
    worst = 0.0
    for name in a:
        worst = max(worst, ((a[name] - b[name]).abs().max() / (b[name].abs().max() + 1e-12)).item())
    head = [n for n in a if n.endswith("lm_head.weight")]
    lora = [n for n in a if "lora_B" in n]
    return worst, len(head), len(lora)


def _gkd_case(rank, rr, model, teacher, accelerator):
    import inspect

    try:
        from trl.experimental.gkd.gkd_trainer import GKDTrainer
    except ImportError:
        from trl.trainer.gkd_trainer import GKDTrainer
    # Unsloth's generated trainer keeps TRL's own body as _unsloth_trl_compute_loss: the full-logits path.
    stock_loss = getattr(GKDTrainer, "_unsloth_trl_compute_loss", GKDTrainer.compute_loss)
    source = inspect.getsource(stock_loss).replace(
        "def _unsloth_trl_compute_loss(", "def compute_loss("
    )
    layout = rr._unsloth_gkd_layout(source)
    assert layout is not None and layout["shift"] == "prompt", layout

    class Trainer:
        compute_loss = stock_loss
        generalized_jsd_loss = staticmethod(GKDTrainer.generalized_jsd_loss)

    trainer = Trainer()
    trainer.__dict__.update(
        accelerator = accelerator,
        teacher_model = teacher,
        beta = 0.5,
        use_liger_gkd_loss = False,
        is_fsdp_enabled = True,
        is_deepspeed_enabled = False,
    )
    g = torch.Generator().manual_seed(10 + rank)
    ids = torch.randint(0, VOCAB, (2, 12), generator = g)
    labels = ids.clone()
    labels[:, :4] = -100
    inputs = dict(
        input_ids = ids, attention_mask = torch.ones_like(ids), labels = labels, prompts = ids[:, :4]
    )

    chunked = rr._unsloth_gkd_chunked_loss(trainer, model, inputs, None, layout)
    engaged = getattr(trainer, "_unsloth_gkd_chunked_calls", 0)
    if chunked is None:
        return dict(
            engaged = engaged,
            fallbacks = repr(getattr(trainer, "_unsloth_gkd_chunked_fallbacks", None)),
        )
    chunked.backward()
    g_chunked = _grads(model)
    stock = trainer.compute_loss(model, inputs)
    stock.backward()
    g_stock = _grads(model)
    return dict(
        engaged = engaged, loss = (chunked.item(), stock.item()), grads = _compare(g_chunked, g_stock)
    )


def _dpo_case(rank, rr, model, accelerator):
    import torch.nn.functional as F

    trainer = types.SimpleNamespace(
        accelerator = accelerator, is_fsdp_enabled = True, is_deepspeed_enabled = False
    )
    g = torch.Generator().manual_seed(20 + rank)
    ids = torch.randint(0, VOCAB, (4, 12), generator = g)  # rows 0-1 chosen, 2-3 rejected
    attention_mask = torch.ones_like(ids)
    attention_mask[1, -2:] = 0
    labels = ids[:, 1:].clone()
    loss_mask = attention_mask[:, 1:].bool()
    loss_mask[:, :3] = False  # prompt
    labels[~loss_mask] = 0

    def dpo_loss(per_token_logps):
        seq = (per_token_logps * loss_mask).sum(-1)
        return -F.logsigmoid(0.1 * (seq[:2] - seq[2:])).mean()

    chunked = rr._unsloth_dpo_chunked_head(trainer, model, {}, "concatenated_forward")
    if chunked is None:
        return dict(
            engaged = 0, fallbacks = repr(trainer.__dict__.get("_unsloth_dpo_chunked_fallbacks"))
        )
    out = rr._unsloth_dpo_model_forward(model, ids, dict(attention_mask = attention_mask), True)
    assert rr._unsloth_dpo_returns_hidden_states(trainer, chunked, out.logits)
    logps, _, _ = rr._unsloth_dpo_hidden_logps(
        trainer, chunked, out.logits[:, :-1], labels, loss_mask
    )
    loss_chunked = dpo_loss(logps)
    loss_chunked.backward()
    g_chunked = _grads(model)

    out = rr._unsloth_dpo_model_forward(model, ids, dict(attention_mask = attention_mask), False)
    logps = (
        torch.log_softmax(out.logits[:, :-1].float(), -1).gather(-1, labels[..., None]).squeeze(-1)
    )
    loss_stock = dpo_loss(logps)
    loss_stock.backward()
    g_stock = _grads(model)
    return dict(
        engaged = getattr(trainer, "_unsloth_dpo_chunked_calls", 0),
        loss = (loss_chunked.item(), loss_stock.item()),
        grads = _compare(g_chunked, g_stock),
    )


def _wrap_like_accelerate_1_13(model, mesh, fsdp2, accelerator):
    """accelerate 1.6 - 1.13: each decoder block, then the root, all with reshard_after_forward = True. The root
    holds lm_head and reshards it when the forward returns, before the chunked loss reads it."""
    from torch.distributed.fsdp import fully_shard

    for module in model.modules():
        if type(module).__name__ == "LlamaDecoderLayer":
            fully_shard(module, mesh = mesh, reshard_after_forward = True)
    fully_shard(model, mesh = mesh, reshard_after_forward = True)
    fsdp2.after_fsdp2_wrap(accelerator, model)
    return model


def _gather_case(rank, case, fsdp2, model, accelerator):
    trainer = types.SimpleNamespace(
        accelerator = accelerator, is_fsdp_enabled = True, is_deepspeed_enabled = False
    )
    if case == "disagree" and rank == 1:
        # Only this rank cannot read its head directly: every rank must still take the same path.
        model.get_output_embeddings = lambda: None
    if case == "oom":

        def unshard(*args, **kwargs):
            raise torch.OutOfMemoryError("CUDA out of memory (simulated all-gather buffer)")

        model.unshard = unshard
    try:
        return {"gathered": fsdp2.fsdp2_gather_output_head(trainer, model)}
    except Exception as e:  # noqa: BLE001
        return {"raised": type(e).__name__}


def _worker(rank, port, case, out_dir):
    if not torch.cuda.is_available():
        # Spawned ranks skip conftest, whose CUDA spoof lets `import unsloth` run on CPU-only runners.
        import importlib.util
        import pathlib

        path = pathlib.Path(__file__).resolve().parent / "conftest.py"
        spec = importlib.util.spec_from_file_location("_unsloth_tests_conftest", path)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
    torch.set_num_threads(1)
    os.environ.update(
        RANK = str(rank),
        LOCAL_RANK = str(rank),
        WORLD_SIZE = "2",
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
    )
    for key in (
        "UNSLOTH_FSDP2",
        "FSDP_VERSION",
        "ACCELERATE_USE_FSDP",
        "UNSLOTH_RETURN_HIDDEN_STATES",
    ):
        os.environ.pop(key, None)
    if case.endswith("_off"):
        os.environ["UNSLOTH_FSDP2_CHUNKED_HEAD"] = "0"
    import json

    dist.init_process_group("gloo", rank = rank, world_size = 2)
    try:
        from torch.distributed.device_mesh import init_device_mesh

        import accelerate.accelerator as accelerator_module
        from accelerate.utils import FullyShardedDataParallelPlugin
        from unsloth.models import fsdp2
        from unsloth.models import rl_replacements as rr

        mesh = init_device_mesh("cpu", (2,), mesh_dim_names = ("dp_shard",))
        fsdp1 = case.endswith("_fsdp1")
        plugin = FullyShardedDataParallelPlugin(
            fsdp_version = 1 if fsdp1 else 2,
            auto_wrap_policy = "TRANSFORMER_BASED_WRAP",
            transformer_cls_names_to_wrap = ["LlamaDecoderLayer"],
            **({} if fsdp1 else dict(reshard_after_forward = True)),
        )
        accelerator = _accelerator(rank, mesh, plugin)
        assert fsdp2.install_fsdp2_prepare_hook()

        def prepare(m):
            if case.endswith("_root_reshards"):
                return _wrap_like_accelerate_1_13(m, mesh, fsdp2, accelerator)
            return accelerator_module.fsdp2_prepare_model(accelerator, m)

        model = _tiny(0, lora = True)
        if not case.endswith("_fsdp1"):
            model = prepare(model)
        result = {}
        if case in ("oom", "disagree"):
            result = _gather_case(rank, case, fsdp2, model, accelerator)
            gathered = [None, None]
            dist.all_gather_object(gathered, result)
            result = {"ranks": gathered}
        elif case.startswith("gkd"):
            teacher = _tiny(1, lora = False)
            # accelerate's prepare_model(evaluation_mode = True) leaves GKD's teacher replicated.
            if not case.endswith(("_fsdp1", "_replicated_teacher")):
                teacher = prepare(teacher)
            result = _gkd_case(rank, rr, model, teacher, accelerator)
        else:
            result = _dpo_case(rank, rr, model, accelerator)
        if rank == 0:
            with open(os.path.join(out_dir, f"{case}.json"), "w") as f:
                json.dump(result, f)
    finally:
        dist.destroy_process_group()


def _run(case, tmp_path):
    import json

    import torch.multiprocessing as mp

    mp.spawn(_worker, args = (_free_port(), case, str(tmp_path)), nprocs = 2, join = True)
    with open(tmp_path / f"{case}.json") as f:
        return json.load(f)


@pytest.mark.parametrize(
    "case", ["gkd", "gkd_replicated_teacher", "dpo", "gkd_root_reshards", "dpo_root_reshards"]
)
def test_chunked_head_loss_matches_full_logits_under_fsdp2(case, tmp_path):
    r = _run(case, tmp_path)
    print(case, r)
    assert r["engaged"] >= 1, r
    chunked, stock = r["loss"]
    assert abs(chunked - stock) <= 1e-5 * max(1.0, abs(stock)), r
    worst, heads, loras = r["grads"]
    assert heads == 1 and loras >= 1, r
    assert worst < 1e-4, r


@pytest.mark.parametrize("case", ["gkd_off", "dpo_off", "gkd_fsdp1", "dpo_fsdp1"])
def test_kill_switch_and_fsdp1_keep_the_full_logits(case, tmp_path):
    r = _run(case, tmp_path)
    assert r["engaged"] == 0, r
    assert "loss" not in r, r


def test_ranks_agree_on_the_head_path(tmp_path):
    """One rank that cannot read its head directly sends every rank to the full-logits path, not just itself."""
    r = _run("disagree", tmp_path)
    assert r["ranks"] == [{"gathered": False}, {"gathered": False}], r


def test_an_out_of_memory_unshard_is_raised_not_swallowed(tmp_path):
    r = _run("oom", tmp_path)
    assert r["ranks"] == [{"raised": "OutOfMemoryError"}, {"raised": "OutOfMemoryError"}], r
