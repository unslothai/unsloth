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
    # TRL < 1.7 slices the completion after the prompt; TRL >= 1.7 shifts the whole sequence by one.
    from packaging.version import Version
    import trl

    expected = "prompt" if Version(trl.__version__) < Version("1.7") else "shift"
    assert layout is not None and layout["shift"] == expected, (trl.__version__, layout)

    class Trainer:
        compute_loss = stock_loss
        generalized_jsd_loss = staticmethod(GKDTrainer.generalized_jsd_loss)

    trainer = Trainer()
    trainer.__dict__.update(
        accelerator = accelerator,
        # GKDTrainer's trained model: a sharded teacher is declined by not being it.
        model = model,
        model_wrapped = model,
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
        model.get_output_embeddings = lambda: None
    if case == "oom":

        def unshard(*args, **kwargs):
            raise torch.OutOfMemoryError("CUDA out of memory (simulated all-gather buffer)")

        model.unshard = unshard
    try:
        return {"gathered": fsdp2.fsdp2_gather_output_head(trainer, model)}
    except Exception as e:  # noqa: BLE001
        return {"raised": type(e).__name__}


def _root_unsharded(model):
    from torch.distributed.tensor import DTensor
    return sorted(n for n, p in model.named_parameters() if not isinstance(p, DTensor))


def _head_step(
    rr,
    trainer,
    model,
    ids,
    kwargs,
    labels,
    chunk = True,
):
    """One DPO-style step; the head's weight must be resharded with its gradient on the shard."""
    chunked = (
        rr._unsloth_dpo_chunked_head(trainer, model, {}, "concatenated_forward") if chunk else None
    )
    out = rr._unsloth_dpo_model_forward(model, ids, kwargs, chunked is not None)
    if chunked is not None:
        mask = torch.ones_like(labels, dtype = torch.bool)
        logps, _, _ = rr._unsloth_dpo_hidden_logps(
            trainer, chunked, out.logits[:, :-1], labels, mask
        )
    else:
        logps = torch.log_softmax(out.logits[:, :-1], -1).gather(-1, labels[..., None])
    logps.mean().backward()
    weight = model.get_output_embeddings().weight
    result = dict(
        selected = chunked is not None,
        head_resharded = hasattr(weight, "to_local"),
        sharded_grad = hasattr(weight, "to_local") and weight.grad is not None,
    )
    head = weight.grad.full_tensor() if result["sharded_grad"] else None
    _grads(model)
    return result, head


def _head_step_matches_stock(rr, trainer, model, ids, kwargs, labels):
    result, head = _head_step(rr, trainer, model, ids, kwargs, labels)
    _, stock = _head_step(rr, trainer, model, ids, kwargs, labels, chunk = False)
    if head is not None:
        result["head_grad_matches"] = bool(torch.allclose(head, stock, rtol = 1e-4, atol = 1e-6))
    return result


def _guard_case(rank, case, rr, fsdp2, mesh, accelerator, prepare):
    from torch.distributed.fsdp import fully_shard

    trainer = types.SimpleNamespace(
        accelerator = accelerator, is_fsdp_enabled = True, is_deepspeed_enabled = False
    )
    g = torch.Generator().manual_seed(30 + rank)
    ids = torch.randint(0, VOCAB, (4, 12), generator = g)
    kwargs = dict(attention_mask = torch.ones_like(ids))
    labels = ids[:, 1:]
    result = {}
    if case == "head_only":
        model = _tiny(0, lora = False)
        model.lm_head.weight.requires_grad_(True)
        model = prepare(model)
        chunked = rr._unsloth_dpo_chunked_head(trainer, model, {}, "concatenated_forward")
        result["selected"] = chunked is not None
        out = rr._unsloth_dpo_model_forward(model, ids, kwargs, chunked is not None)
        if chunked is not None:
            mask = torch.ones_like(labels, dtype = torch.bool)
            logps, _, _ = rr._unsloth_dpo_hidden_logps(
                trainer, chunked, out.logits[:, :-1], labels, mask
            )
        else:
            logps = torch.log_softmax(out.logits[:, :-1], -1).gather(-1, labels[..., None])
        logps.mean().backward()
        weight = model.lm_head.weight
        result["head_resharded"] = hasattr(weight, "to_local")
        result["sharded_grad"] = hasattr(weight, "to_local") and weight.grad is not None
    elif case == "frozen_ref":
        policy = prepare(_tiny(0, lora = True))
        trainer.model = trainer.model_wrapped = policy
        ref = _tiny(1, lora = False)
        fully_shard(ref, mesh = mesh, reshard_after_forward = True)
        ref.eval()
        for _ in range(2):
            with torch.no_grad():
                chunked = rr._unsloth_dpo_chunked_head(trainer, ref, {}, "_compute_loss")
                result["selected"] = chunked is not None
                out = rr._unsloth_dpo_model_forward(ref, ids, kwargs, chunked is not None)
                if chunked is not None:
                    mask = torch.ones_like(labels, dtype = torch.bool)
                    rr._unsloth_dpo_loss_stats(
                        trainer, chunked, out.logits[:, :-1], labels, mask, ref = True
                    )
        result["unsharded"] = _root_unsharded(ref)
    elif case == "unused_trainable":
        # A trainable module the batch never reaches (a vision tower on a text batch): hidden states
        # carry no grad, yet the head trains.
        model = _tiny(0, lora = False)
        model.lm_head.weight.requires_grad_(True)
        model.vision_proj = torch.nn.Linear(8, 8)
        model = prepare(model)
        result = _head_step_matches_stock(rr, trainer, model, ids, kwargs, labels)
    elif case == "head_only_after_lora":
        # Stage 1 trains LoRA and the head, stage 2 freezes the adapters and trains the head alone.
        model = prepare(_tiny(0, lora = True))
        _head_step(rr, trainer, model, ids, kwargs, labels)
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.requires_grad_(False)
        result = _head_step_matches_stock(rr, trainer, model, ids, kwargs, labels)
    elif case == "adapter_disabled_first":
        # The first head call is a reference pass under disable_adapter (PEFT freezes the adapters there).
        model = prepare(_tiny(0, lora = True))
        trainer.model = trainer.model_wrapped = model
        with torch.no_grad(), model.disable_adapter():
            chunked = rr._unsloth_dpo_chunked_head(trainer, model, {}, "concatenated_forward")
            out = rr._unsloth_dpo_model_forward(model, ids, kwargs, chunked is not None)
            if chunked is not None:
                mask = torch.ones_like(labels, dtype = torch.bool)
                rr._unsloth_dpo_hidden_logps(trainer, chunked, out.logits[:, :-1], labels, mask)
        result = _head_step_matches_stock(rr, trainer, model, ids, kwargs, labels)
    elif case == "called_before_prepare":
        # precompute_ref_log_probs scores the train set before accelerator.prepare wraps the model.
        model = _tiny(0, lora = True)
        fsdp2.fsdp2_gather_output_head(trainer, model)
        model = prepare(model)
        result = _head_step_matches_stock(rr, trainer, model, ids, kwargs, labels)
    elif case == "declined_head":
        model = _wrap_like_accelerate_1_13(_tiny(0, lora = True), mesh, fsdp2, accelerator)
        model.base_model.model.lm_head.register_forward_hook(lambda module, args, output: None)
        chunked = rr._unsloth_dpo_chunked_head(trainer, model, {}, "concatenated_forward")
        result["selected"] = chunked is not None
        with torch.no_grad():
            rr._unsloth_dpo_model_forward(model, ids, kwargs, False)
        # Unsloth keeps the last block gathered after forward (backward starts there): only the root's own.
        result["unsharded"] = [n for n in _root_unsharded(model) if ".layers." not in n]
    return result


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

        if case.startswith("guard_"):
            result = _guard_case(rank, case[6:], rr, fsdp2, mesh, accelerator, prepare)
            if rank == 0:
                with open(os.path.join(out_dir, f"{case}.json"), "w") as f:
                    json.dump(result, f)
            return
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
            # accelerate leaves GKD's teacher replicated; a sharded one keeps TRL's loss.
            if case.endswith("_sharded_teacher"):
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


@pytest.mark.parametrize("case", ["gkd", "dpo", "gkd_root_reshards", "dpo_root_reshards"])
def test_chunked_head_loss_matches_full_logits_under_fsdp2(case, tmp_path):
    r = _run(case, tmp_path)
    print(case, r)
    assert r["engaged"] >= 1, r
    chunked, stock = r["loss"]
    assert abs(chunked - stock) <= 1e-5 * max(1.0, abs(stock)), r
    worst, heads, loras = r["grads"]
    assert heads == 1 and loras >= 1, r
    assert worst < 1e-4, r


@pytest.mark.parametrize(
    "case", ["gkd_off", "dpo_off", "gkd_fsdp1", "dpo_fsdp1", "gkd_sharded_teacher"]
)
def test_kill_switch_and_fsdp1_keep_the_full_logits(case, tmp_path):
    r = _run(case, tmp_path)
    assert r["engaged"] == 0, r
    assert "loss" not in r, r


def test_ranks_agree_on_the_head_path(tmp_path):
    r = _run("disagree", tmp_path)
    assert r["ranks"] == [{"gathered": False}, {"gathered": False}], r


def test_an_out_of_memory_unshard_is_raised_not_swallowed(tmp_path):
    r = _run("oom", tmp_path)
    assert r["ranks"] == [{"raised": "OutOfMemoryError"}, {"raised": "OutOfMemoryError"}], r


def test_a_head_only_model_reduces_the_head_gradient(tmp_path):
    r = _run("guard_head_only", tmp_path)
    assert r == {"selected": True, "head_resharded": True, "sharded_grad": True}, r


def test_a_frozen_reference_is_not_left_gathered(tmp_path):
    r = _run("guard_frozen_ref", tmp_path)
    assert r == {"selected": False, "unsharded": []}, r


def test_a_declined_head_keeps_the_root_resharded_after_forward(tmp_path):
    r = _run("guard_declined_head", tmp_path)
    assert r == {"selected": False, "unsharded": []}, r


@pytest.mark.parametrize(
    "case",
    ["unused_trainable", "head_only_after_lora", "adapter_disabled_first", "called_before_prepare"],
)
def test_the_head_gradient_reaches_the_shard(case, tmp_path):
    r = _run("guard_" + case, tmp_path)
    expected = {
        "selected": True,
        "head_resharded": True,
        "sharded_grad": True,
        "head_grad_matches": True,
    }
    assert r == expected, r
