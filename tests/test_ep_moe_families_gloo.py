# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel parity on tiny MoE families, including per-expert Linear lists."""

import importlib
import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

FAMILIES = {
    "qwen3_moe": "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
    "olmoe": "hf-internal-testing/tiny-random-OlmoeForCausalLM",
    "glm4_moe": "trl-internal-testing/tiny-Glm4MoeForCausalLM",
    # (hidden_states, router_indices, routing_weights), transposed stacks, per-expert biases
    "gpt_oss": "trl-internal-testing/tiny-GptOssForCausalLM",
    "mixtral": "hf-internal-testing/tiny-random-MixtralForCausalLM",
    "qwen2_moe": "hf-internal-testing/tiny-random-Qwen2MoeForCausalLM",
    "qwen3_next": "hf-internal-testing/tiny-random-Qwen3NextForCausalLM",
    # The tiny repo is all dense (first_k_dense_replace=3 of 2 layers).
    "deepseek_v3": dict(
        repo = "trl-internal-testing/tiny-DeepseekV3ForCausalLM",
        overrides = dict(
            first_k_dense_replace = 0,
            n_routed_experts = 8,
            n_group = 2,
            topk_group = 1,
            num_experts_per_tok = 2,
        ),
    ),
    "qwen3_5_moe": dict(
        config = dict(
            model_type = "qwen3_5_moe_text",
            vocab_size = 128,
            hidden_size = 32,
            num_hidden_layers = 2,
            layer_types = ["linear_attention", "full_attention"],
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 16,
            linear_num_key_heads = 2,
            linear_num_value_heads = 2,
            linear_key_head_dim = 8,
            linear_value_head_dim = 8,
            num_experts = 4,
            num_experts_per_tok = 2,
            moe_intermediate_size = 16,
            shared_expert_intermediate_size = 16,
        )
    ),
    "gemma4": dict(
        config = dict(
            model_type = "gemma4_text",
            vocab_size = 128,
            vocab_size_per_layer_input = 128,
            hidden_size = 32,
            hidden_size_per_layer_input = 0,
            intermediate_size = 64,
            num_hidden_layers = 2,
            layer_types = ["sliding_attention", "full_attention"],
            sliding_window = 8,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 16,
            num_kv_shared_layers = 0,
            enable_moe_block = True,
            num_experts = 4,
            top_k_experts = 2,
            moe_intermediate_size = 16,
        ),
        experts = "experts",
    ),
    # Hunyuan's default num_experts = 1 must not put it in the ep blocked-family table.
    "hunyuan_v1_moe": dict(
        config = dict(
            model_type = "hunyuan_v1_moe",
            vocab_size = 128,
            hidden_size = 32,
            intermediate_size = 16,
            num_hidden_layers = 3,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 16,
            num_experts = 64,
            moe_topk = [8, 8, 8],
            num_shared_expert = [1, 1, 1],
            pad_token_id = 0,
            use_qk_norm = True,
        )
    ),
    # unsloth_zoo trains these expert LoRA factors swapped; non-square gate_up makes the save rewrite them.
    "llama4": dict(
        config = dict(
            model_type = "llama4_text",
            vocab_size = 128,
            hidden_size = 32,
            intermediate_size = 24,
            intermediate_size_mlp = 32,
            num_hidden_layers = 2,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 16,
            num_local_experts = 4,
            num_experts_per_tok = 1,
            interleave_moe_layer_step = 1,
            use_qk_norm = True,
            pad_token_id = 0,
        ),
        experts = "feed_forward.experts",
        zoo = "llama4_moe",
        # PEFT's Linear LoRA cannot wrap Llama4Router, which returns (scores, logits).
        exclude_modules = ["router"],
    ),
    "qwen3_vl_moe": dict(
        config = dict(
            model_type = "qwen3_vl_moe",
            text_config = dict(
                vocab_size = 128,
                hidden_size = 32,
                intermediate_size = 64,
                moe_intermediate_size = 24,
                num_hidden_layers = 2,
                num_attention_heads = 2,
                num_key_value_heads = 1,
                head_dim = 16,
                num_experts = 4,
                num_experts_per_tok = 2,
                decoder_sparse_step = 1,
                pad_token_id = 0,
                rope_scaling = dict(
                    rope_type = "default", mrope_section = [2, 3, 3], mrope_interleaved = True
                ),
            ),
            vision_config = dict(
                depth = 1,
                hidden_size = 16,
                intermediate_size = 32,
                num_heads = 2,
                out_hidden_size = 32,
                deepstack_visual_indexes = [0],
            ),
        ),
        model_class = "Qwen3VLMoeForConditionalGeneration",
        zoo = "qwen3_vl_moe",
        # text-only rows: a vision LoRA would get no gradient and hold back DDP's bucket all-reduce
        exclude_modules = r".*\.visual\..*",
    ),
}
SWAPPED = ("llama4", "qwen3_vl_moe")
REFUSED = {
    "llama": "hf-internal-testing/tiny-random-LlamaForCausalLM",
}
EXPERT_LORA = dict(target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
_SEQ = (7, 5, 6, 4)

_QWEN4 = dict(
    vocab_size = 128,
    hidden_size = 32,
    num_hidden_layers = 2,
    layer_types = ["linear_attention", "full_attention"],
    full_attention_interval = 2,
    num_attention_heads = 2,
    num_key_value_heads = 1,
    head_dim = 16,
    linear_conv_kernel_dim = 4,
    linear_num_key_heads = 2,
    linear_num_value_heads = 2,
    linear_key_head_dim = 8,
    linear_value_head_dim = 8,
    num_experts = 4,
    num_experts_per_tok = 2,
    moe_intermediate_size = 16,
    shared_expert_intermediate_size = 16,
    hc_count = 4,
    hc_lowrank = 8,
    indexer_budget = 4,
    indexer_compress_ratio = 2,
    indexer_head_dim = 16,
    indexer_kv_heads = 1,
    indexer_n_heads = 2,
    ple_layer_ids = [1],
    ple_embed_dim = 32,
    heads_per_ngram = 8,
    ngram_size = 3,
    ngram_vocab_size_base = 127,
    split_ngram_parts = 4,
    make_ngram_vocab_size_divisible_by = 8,
    ple_conv_kernel_size = 4,
    mtp_num_hidden_layers = 0,
    max_position_embeddings = 64,
    bos_token_id = 1,
    eos_token_id = 2,
    pad_token_id = 0,
)
# The indexer only picks positions: a LoRA on it gets no gradient and would hold back DDP's bucket all-reduce.
_NO_INDEXER = r".*\.indexer\..*"
FAMILIES["qwen4_exp"] = dict(
    config = dict(_QWEN4, model_type = "qwen4_exp_text"), exclude_modules = _NO_INDEXER
)
FAMILIES["qwen4_moe"] = dict(
    config = dict(_QWEN4, model_type = "qwen4_moe_text"), exclude_modules = _NO_INDEXER
)


def _modules():
    from test_tp_native_oracle import build, tpn

    # test_tp_inkling2_gloo's loader importorskips Inkling 2, which would skip these families.
    from unsloth_models_loader import load_models_module
    return build, tpn, load_models_module("ep_native")


def _rows(vocab, rank):
    ids = torch.randint(
        0, vocab, (2, _SEQ[rank]), generator = torch.Generator().manual_seed(20 + rank)
    )
    labels = ids.clone()
    labels[0, :2] = -100
    return ids, labels


def _sum_loss(model, ids, labels):
    logits = model(input_ids = ids, use_cache = False).logits
    return torch.nn.functional.cross_entropy(
        logits[:, :-1].flatten(0, 1).float(),
        labels[:, 1:].flatten(),
        ignore_index = -100,
        reduction = "sum",
    )


def _family(family):
    spec = FAMILIES[family]
    return dict(spec) if isinstance(spec, dict) else dict(repo = spec)


def _local_config(tmp, rank, config):
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    path = os.path.join(tmp, f"config_{rank}")
    config = dict(config)
    if config["model_type"] not in CONFIG_MAPPING:
        raise _Skip(f"{config['model_type']} is not in this transformers")
    AutoConfig.for_model(config.pop("model_type"), **config).save_pretrained(path)
    return path


def _zoo_checkpoint_routing():
    import importlib
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_ep_conftest", os.path.join(os.path.dirname(os.path.abspath(__file__)), "conftest.py")
    )
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    importlib.import_module("unsloth_zoo.gradient_checkpointing")


def _zoo_patch(name):
    import importlib
    import importlib.util

    if name is None:
        return None
    # spawned ranks skip conftest's device spoof, which unsloth_zoo needs at import
    spec = importlib.util.spec_from_file_location(
        "_ep_conftest", os.path.join(os.path.dirname(os.path.abspath(__file__)), "conftest.py")
    )
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    swap = importlib.import_module("unsloth_zoo.temporary_patches.moe_lora_factor_swap")
    getattr(importlib.import_module(f"unsloth_zoo.temporary_patches.{name}"), f"patch_{name}")()
    swap.patch_expert_lora_factor_swap()
    if name == "llama4_moe":
        from transformers.models.llama4.modeling_llama4 import Llama4TextExperts as experts
    else:
        from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
            Qwen3VLMoeTextExperts as experts,
        )
    return bool(swap._factors_swapped(experts))


def _build(
    build,
    repo,
    overrides = None,
    experts = None,
    model_class = None,
    exclude_modules = None,
):
    lora = EXPERT_LORA
    if experts is not None:
        lora = dict(target_parameters = [f"{experts}.gate_up_proj", f"{experts}.down_proj"])
    if exclude_modules is not None:
        lora = dict(lora, exclude_modules = exclude_modules)
    model = build(repo, overrides = overrides, model_class = model_class, **lora).train()
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():  # lora_B = 0 would leave every lora_A gradient of the first step at 0
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator = g) * 0.02)
    return model


class _Skip(Exception):
    """Raised on every rank before any collective, or the other ranks hang."""


def _fused_only(tpn, model):
    blocks = tpn.moe_blocks_with_experts(model)
    if _transformers_major() < 5 and any(
        type(b._modules.get("experts")) is torch.nn.ModuleList for b in blocks
    ):
        raise _Skip("per-expert ModuleList experts here (test_ep_expert_lists_gloo covers them)")
    return model


def _transformers4_gpt_oss_contract(masked_slot = False):
    import torch.nn.functional as F
    from transformers.models.gpt_oss import modeling_gpt_oss as mod

    def router_forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(hidden_states, self.weight, self.bias)
        top_value, indices = torch.topk(logits, self.top_k, dim = -1)
        top_value = torch.nn.functional.softmax(top_value, dim = 1, dtype = top_value.dtype)
        scores = torch.zeros_like(logits).scatter_(1, indices, top_value)
        if masked_slot:
            indices = indices.clone()
            indices[::2, -1] = logits.shape[-1]
        return scores, indices

    def experts_forward(
        self,
        hidden_states,
        router_indices = None,
        routing_weights = None,
    ):
        batch_size = hidden_states.shape[0]
        hidden_states = hidden_states.reshape(-1, self.hidden_size)
        num_experts = routing_weights.shape[1]
        next_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = torch.nn.functional.one_hot(router_indices, num_classes = num_experts + 1).permute(
                2, 1, 0
            )
            hit = torch.greater(mask.sum(dim = (-1, -2)), 0).nonzero()
        for expert in hit[:]:
            expert = expert[0]
            if expert == num_experts:
                continue
            with torch.no_grad():
                _, token = torch.where(mask[expert])
            gate_up = (
                hidden_states[token] @ self.gate_up_proj[expert] + self.gate_up_proj_bias[expert]
            )
            gate, up = gate_up[..., ::2], gate_up[..., 1::2]
            gate = gate.clamp(min = None, max = self.limit)
            up = up.clamp(min = -self.limit, max = self.limit)
            out = ((up + 1) * (gate * torch.sigmoid(gate * self.alpha))) @ self.down_proj[expert]
            out = out + self.down_proj_bias[expert]
            next_states.index_add_(0, token, out * routing_weights[token, expert, None])
        return next_states.view(batch_size, -1, self.hidden_size)

    def mlp_forward(self, hidden_states):
        scores, indices = self.router(hidden_states)
        out = self.experts(hidden_states, router_indices = indices, routing_weights = scores)
        return out.reshape(hidden_states.shape), scores

    mod.GptOssTopKRouter.forward = router_forward
    mod.GptOssExperts.forward = experts_forward
    mod.GptOssMLP.forward = mlp_forward
    # Declared: on 5.x the widths alone misread this layout at top_k == E.
    mod.GptOssExperts._unsloth_routing_weights_by_expert = True


def _case_family(
    rank,
    world,
    tmp,
    repo = None,
    ep = None,
    overrides = None,
    config = None,
    experts = None,
    dense_routing = False,
    masked_slot = False,
    model_class = None,
    zoo = None,
    exclude_modules = None,
    expert_rows = None,
    checkpoint = False,
):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.nn.parallel import DistributedDataParallel

    if dense_routing:
        _transformers4_gpt_oss_contract(masked_slot)
    if expert_rows is not None:
        os.environ["UNSLOTH_EP_EXPERT_ROWS"] = str(expert_rows)
    if checkpoint:
        _zoo_checkpoint_routing()
    swapped = _zoo_patch(zoo)
    build, tpn, epn = _modules()
    if config is not None:
        repo = _local_config(tmp, rank, config)
    ep = ep or world
    if ep == world:
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    else:
        mesh = init_device_mesh("cpu", (world // ep, ep), mesh_dim_names = ("ep_rep", "ep"))
    ref = _fused_only(tpn, _build(build, repo, overrides, experts, model_class, exclude_modules))
    vocab = tpn._text_config(ref).vocab_size
    rows = [_rows(vocab, r) for r in range(world)]
    n = sum(int((lab[:, 1:] != -100).sum()) for _, lab in rows)
    for ids, lab in rows:
        (_sum_loss(ref, ids, lab) / n).backward()
    want = {k: p.grad.detach().clone() for k, p in ref.named_parameters() if p.grad is not None}
    want_loss = sum(float(_sum_loss(ref, i, lab).detach()) for i, lab in rows) / n
    want_norm = float(
        torch.nn.utils.clip_grad_norm_([p for p in ref.parameters() if p.grad is not None], 1e9)
    )

    model = _build(build, repo, overrides, experts, model_class, exclude_modules)
    if checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
        model.train()
    epn.apply_expert_parallel(model, mesh)
    epn.EP_REPLAY_STATS.update(counts_stored = 0, counts_reused = 0)
    unsorted = []
    for block in tpn.moe_blocks_with_experts(model):
        router = block._modules.get("router") or block._modules.get("gate")
        if router is not None:
            router.register_forward_hook(
                lambda m, a, out: unsorted.append(int((out[-1].diff(dim = -1) < 0).any(-1).sum()))
            )
    group = epn._mesh(model).get_group()
    # As after a load: transformers 5.0 to 5.15 order the RoPE buffers by set order, and DDP copies them by position.
    importlib.import_module("unsloth._rope_buffers").keep_rope_out_of_ddp(model)
    ddp = DistributedDataParallel(model)
    loss = _sum_loss(ddp, *rows[rank]) * world / n
    loss.backward()
    epn.ep_sync_expert_grads(model)
    value = loss.detach() / world
    dist.all_reduce(value)
    got = {
        k: (epn._gather_expert(p, group, p.grad) if getattr(p, epn._EP, None) else p.grad)
        .detach()
        .clone()
        for k, p in model.named_parameters()
        if p.grad is not None
    }
    norm = float(
        epn.ep_clip_grad_norm_(
            [p for p in model.parameters() if p.grad is not None], 1e9, group = group
        )
    )
    shard = tpn.moe_blocks_with_experts(model)[0].__dict__["_unsloth_tp_expert_shard"]
    shards = [b.__dict__["_unsloth_tp_expert_shard"] for b in tpn.moe_blocks_with_experts(model)]
    return {
        "by_expert": getattr(shard, "by_expert", None),
        "unsorted": sum(unsorted),
        "chunked_calls": sum(getattr(s, "chunked_calls", 0) for s in shards),
        "replay": dict(epn.EP_REPLAY_STATS),
        "loss": (float(value), want_loss),
        "norm": (norm, want_norm),
        "grads": (got, want),
        "per_rank": shard.per_rank,
        "experts": shard.experts,
        "blocks": len(tpn.moe_blocks_with_experts(model)),
        "ep": epn._mesh(model).size(),
        "swapped": swapped,
        "has_bias_shards": sorted(
            {
                k.rsplit(".", 1)[-1]
                for k, p in model.named_parameters()
                if getattr(p, epn._EP, None) and "bias" in k
            }
        ),
    }


def _case_bypass(rank, world, tmp, repo):
    from torch.distributed.device_mesh import init_device_mesh

    build, tpn, epn = _modules()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    model = _fused_only(tpn, _build(build, repo))
    epn.apply_expert_parallel(model, mesh)
    block = tpn.moe_blocks_with_experts(model)[0]
    ids = torch.randint(0, 50, (1, 4), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        model(input_ids = ids)
    block.forward = lambda hidden_states, *a, **k: torch.zeros_like(hidden_states)
    try:
        with torch.no_grad():
            model(input_ids = ids)
        message = None
    except RuntimeError as exc:
        message = str(exc)
    return {"message": message}


def _zoo_like_gpt_oss_decode(enable, last_expert = False):
    """last_expert routes every token to expert E - 1, a global id past this rank's local stacks."""
    from transformers.models.gpt_oss import modeling_gpt_oss as mod

    if not enable:
        return
    original = mod.GptOssMLP.forward

    def forward(self, hidden_states):
        bsz, qlen, hd = hidden_states.shape
        if qlen == 1 and not self.training:
            flat = hidden_states.reshape(-1, hd)
            router_out = self.router(
                flat
            )  # transformers 5: (logits, scores, indices); 4.x: (scores, indices)
            scores, indices = router_out[-2:]
            if last_expert:
                indices = torch.full_like(indices, self.router.num_experts - 1)
            out = type(self.experts).forward(self.experts, flat, indices, scores)
            return out.reshape(bsz, qlen, hd), scores
        return original(self, hidden_states)

    mod.GptOssMLP.forward = forward


def _case_generate(
    rank,
    world,
    tmp,
    repo,
    zoo_decode = False,
    plain_block = True,
    last_expert = False,
    whole = False,
):
    """generate under expert parallel: each rank its own prompt and max_new_tokens (rank 1 stops 3 tokens early); every
    rank's tokens equal one process' greedy decode. `whole`: each rank holds all experts and generates alone, else
    synced_gpus keeps the finished rank stepping."""
    _zoo_like_gpt_oss_decode(zoo_decode, last_expert = last_expert)
    from torch.distributed.device_mesh import init_device_mesh

    build, tpn, epn = _modules()
    from unsloth.models import ep_rollout

    if not whole:
        ep_rollout._fits = lambda *args: False
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    ref = _fused_only(tpn, _build(build, repo).eval())
    model = _build(build, repo).eval()
    if not plain_block:
        epn._BLOCK_FORWARDS.clear()
    epn.apply_expert_parallel(model, mesh)
    vocab = tpn._text_config(ref).vocab_size
    prompt = torch.randint(
        1, vocab, (1, 3 + rank), generator = torch.Generator().manual_seed(40 + rank)
    )
    kw = dict(max_new_tokens = 6 - 3 * rank, do_sample = False, pad_token_id = 0, eos_token_id = None)
    with torch.no_grad():
        want = ref.generate(input_ids = prompt, **kw)
        try:
            got = model.generate(input_ids = prompt, **kw)
        except RuntimeError as exc:
            return {"want": want, "got": None, "refused": str(exc)}
        exchanges = []
        sharded = epn._ep_experts
        epn._ep_experts = lambda *args: exchanges.append(1) or sharded(*args)
        again = model.generate(input_ids = prompt, **kw)
        ids = prompt[:, :3]
        logits = [m(input_ids = ids).logits for m in (ref, model)]
    return {
        "want": want,
        "got": got,
        "again": torch.equal(again, got),
        "exchanged": len(exchanges),
        "stats": dict(ep_rollout.STATS),
        "after": torch.allclose(*logits, atol = 1e-5),
    }


def _case_refused(rank, world, tmp, repo):
    from torch.distributed.device_mesh import init_device_mesh

    build, tpn, epn = _modules()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    model = build(repo, lora = False)
    before = {k: (id(p), tuple(p.shape)) for k, p in model.named_parameters()}
    try:
        epn.apply_expert_parallel(model, mesh)
        message = None
    except ValueError as exc:
        message = str(exc)
    after = {k: (id(p), tuple(p.shape)) for k, p in model.named_parameters()}
    return {
        "message": message,
        "unchanged": before == after,
        "is_ep": epn.is_expert_parallel(model),
    }


class _PerExpertListExperts(torch.nn.Module):
    """bitsandbytes needs a GPU for real Linear4bit, and expert parallel only reads this layout."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_local_experts
        hidden, inter = config.hidden_size, config.intermediate_size
        self.gate_up_projs = torch.nn.ModuleList(
            [torch.nn.Linear(hidden, 2 * inter) for _ in range(self.num_experts)]
        )
        self.down_projs = torch.nn.ModuleList(
            [torch.nn.Linear(inter, hidden) for _ in range(self.num_experts)]
        )
        for name in ("gate_up_proj", "gate_up_proj_bias", "down_proj", "down_proj_bias"):
            self.register_buffer(name, torch.empty(0), persistent = False)

    def forward(
        self,
        hidden_states,
        router_indices = None,
        routing_weights = None,
    ):
        raise AssertionError("never reached: the case only shards the model")


def _case_refused_per_expert_lists(rank, world, tmp, repo):
    from torch.distributed.device_mesh import init_device_mesh
    import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss

    build, tpn, epn = _modules()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    stock = gpt_oss.GptOssExperts
    gpt_oss.GptOssExperts = _PerExpertListExperts
    try:
        model = build(repo, lora = False)
    finally:
        gpt_oss.GptOssExperts = stock
    assert isinstance(model.model.layers[0].mlp.experts, _PerExpertListExperts)
    before = {k: (id(p), tuple(p.shape)) for k, p in model.named_parameters()}
    messages = []
    for call in (
        lambda: epn.ep_refuse_per_expert_lists(model),
        lambda: epn.apply_expert_parallel(model, mesh),
    ):
        try:
            call()
            messages.append(None)
        except NotImplementedError as exc:
            messages.append(str(exc))
    after = {k: (id(p), tuple(p.shape)) for k, p in model.named_parameters()}
    return {
        "messages": messages,
        "unchanged": before == after,
        "is_ep": epn.is_expert_parallel(model),
    }


_EXPORTS = (
    "save_pretrained_merged",
    "save_pretrained_gguf",
    "push_to_hub_merged",
    "push_to_hub_gguf",
)


def _case_save(
    rank,
    world,
    tmp,
    repo = None,
    overrides = None,
    config = None,
    experts = None,
    model_class = None,
    zoo = None,
    exclude_modules = None,
    lora_b_layout = None,
):
    import torch.distributed as dist
    from safetensors.torch import load_file
    from torch.distributed.device_mesh import init_device_mesh

    if lora_b_layout is not None:
        os.environ["UNSLOTH_MOE_LORA_B_LAYOUT"] = lora_b_layout
    swapped = _zoo_patch(zoo)
    build, tpn, epn = _modules()
    if config is not None:
        repo = _local_config(tmp, rank, config)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    ref = _build(build, repo, overrides, experts, model_class, exclude_modules)
    ref_dir = os.path.join(tmp, f"ref_{rank}")
    ref.save_pretrained(ref_dir)
    want = load_file(os.path.join(ref_dir, "adapter_model.safetensors"))
    sizes = {k: p.numel() for k, p in ref.named_parameters() if ".experts." in k}
    base = {k: n for k, n in sizes.items() if "lora_" not in k}
    lora = sum(n for k, n in sizes.items() if "lora_" in k)

    model = _build(build, repo, overrides, experts, model_class, exclude_modules)
    calls, whole = [], {k: p.detach().clone() for k, p in ref.named_parameters()}

    def export(attr):
        seen = dict(model.named_parameters())
        same = seen.keys() == whole.keys() and all(torch.equal(seen[k], whole[k]) for k in whole)
        calls.append((attr, same))

    for level in tpn._tp_chain(model):  # what patch_saving_functions binds on an Unsloth model
        for attr in _EXPORTS:
            setattr(level, attr, lambda *a, attr = attr, **k: export(attr))
    epn.apply_expert_parallel(model, mesh)
    received = []
    all_gather, gather = dist.all_gather, dist.gather

    def counting_all_gather(tensor_list, tensor, *args, **kwargs):
        received.append(sum(t.numel() for t in tensor_list))
        return all_gather(tensor_list, tensor, *args, **kwargs)

    def counting_gather(
        tensor,
        gather_list = None,
        *args,
        **kwargs,
    ):
        received.append(sum(t.numel() for t in gather_list or []))
        return gather(tensor, gather_list, *args, **kwargs)

    dist.all_gather, dist.gather = counting_all_gather, counting_gather
    try:
        out = os.path.join(tmp, "ep")
        model.save_pretrained(out)
    finally:
        dist.all_gather, dist.gather = all_gather, gather
    got = load_file(os.path.join(out, "adapter_model.safetensors"))
    refused = {}
    for level in tpn._tp_chain(model):
        for attr in _EXPORTS:
            try:
                getattr(level, attr)("unused")
                refused[f"{type(level).__name__}.{attr}"] = None
            except NotImplementedError as exc:
                refused[f"{type(level).__name__}.{attr}"] = str(exc)
    return {
        "received": sum(received),
        "lora": lora,
        "smallest_base": min(base.values()),
        "worst": max(float((got[k] - want[k]).abs().max()) for k in want)
        if sorted(got) == sorted(want)
        else None,
        "expert_keys": sum(1 for k in got if ".experts." in k),
        "trained_shapes": sorted(
            tuple(p.shape) for k, p in ref.named_parameters() if ".experts." in k and "lora_" in k
        ),
        "layouts": sorted(
            {
                str(tpn._lora_b_layout(w, a))
                for n, w in ref.named_modules()
                if n.endswith(".experts")
                for a in getattr(w, "lora_B", {}) or {}
            }
        ),
        "saved_shapes": sorted(tuple(t.shape) for k, t in got.items() if ".experts." in k),
        "swapped": swapped,
        "refused": refused,
        "calls": calls,
        "listed": bool(epn._lists().list_blocks(model)),
    }


def _case_lora_b_flip(rank, world, tmp, repo):
    from torch.distributed.device_mesh import init_device_mesh

    build, tpn, epn = _modules()
    assert epn._tpn() is tpn
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    real = tpn._lora_b_layout

    def make(layout):
        tpn._lora_b_layout = lambda wrapper = None, adapter = None: layout
        os.environ["UNSLOTH_MOE_LORA_B_LAYOUT"] = layout
        try:
            return epn.apply_expert_parallel(_fused_only(tpn, _build(build, repo)), mesh)
        finally:
            tpn._lora_b_layout = real
            os.environ.pop("UNSLOTH_MOE_LORA_B_LAYOUT", None)

    def load(model, directory):
        try:
            epn._load_rank_weights(model, directory)
            return None
        except ValueError as exc:
            return str(exc)

    saved = os.path.join(tmp, "ckpt")
    model = make("rank_major")
    epn._save_rank_state(model, None, saved)
    legacy = os.path.join(tmp, "legacy")
    path = epn._rank_path(legacy)
    os.makedirs(os.path.dirname(path), exist_ok = True)
    payload = torch.load(epn._rank_path(saved), weights_only = False)
    payload["layout"].pop("lora_b", None)
    torch.save(payload, path)
    flipped = make("grouped_by_expert")
    return {
        "recorded": sorted(set(epn._layout(model).get("lora_b", {}).values())),
        "same": load(make("rank_major"), saved),
        "flip": load(flipped, saved),
        "legacy_default": load(make("rank_major"), legacy),
        "legacy_flip": load(flipped, legacy),
    }


def _worker(rank, world, tmp, case, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 300),
    )
    try:
        res = globals()[case](rank, world, tmp, **kwargs)
    except _Skip as exc:
        res = {"skip": str(exc)}
    except BaseException as exc:  # pytest's Skipped / exit too: a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 600
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.2)
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(30)
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        skips = [r["skip"] for r in out if r is not None and "skip" in r]
        if skips:
            assert len(skips) == world, out
            pytest.skip(skips[0])
        return out


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_ep_family_matches_one_process(family):
    results = _spawn("_case_family", **_family(family))
    _check_family(results, 2)
    if family == "qwen3_vl_moe" and _transformers_major() >= 5:
        assert all(r["swapped"] for r in results), [r["swapped"] for r in results]
    if family == "gpt_oss":
        assert results[0]["has_bias_shards"] == ["down_proj_bias", "gate_up_proj_bias"], results[0][
            "has_bias_shards"
        ]


def test_ep_gpt_oss_dense_routing_weights_match_one_process():
    _check_family(_spawn("_case_family", repo = FAMILIES["gpt_oss"], dense_routing = True), 2)


@pytest.mark.parametrize("checkpoint", (False, True))
def test_ep_gpt_oss_masked_expert_id_matches_one_process(checkpoint):
    results = _spawn(
        "_case_family",
        repo = FAMILIES["gpt_oss"],
        dense_routing = True,
        masked_slot = True,
        checkpoint = checkpoint,
    )
    _check_family(results, 2)


@pytest.mark.parametrize("arm", ("default", "chunked", "checkpoint", "idle_rank"))
def test_ep_gpt_oss_dense_routing_weights_with_every_expert_selected(arm):
    kwargs = dict(
        repo = FAMILIES["gpt_oss"], dense_routing = True, overrides = dict(num_experts_per_tok = 4)
    )
    world = (
        3 if arm == "idle_rank" else 2
    )  # 4 experts over 3 ranks: rank 2 owns only padding experts
    if arm == "chunked":
        kwargs["expert_rows"] = 3
    if arm == "checkpoint":
        kwargs["checkpoint"] = True
    results = _spawn("_case_family", world = world, **kwargs)
    _check_family(results, world)
    for r in results:
        assert r["experts"] == 4 and r["unsorted"] > 0, r
        if arm == "chunked":
            assert r["chunked_calls"] > 0, r
        if arm == "checkpoint":
            assert r["replay"]["counts_stored"] > 0 and r["replay"]["counts_reused"] > 0, r[
                "replay"
            ]


def test_ep_three_ranks_pad_experts_and_leave_one_rank_only_padding():
    # 4 experts over 3 ranks are padded to 6, so rank 2 gets no token (the empty-receiver path).
    _check_family(_spawn("_case_family", world = 3, repo = FAMILIES["olmoe"]), 3)


def _check_family(
    results,
    world,
    ep = None,
):
    ep = ep or world
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["ep"] == ep and r["blocks"] >= 1, r
        assert r["per_rank"] == -(-r["experts"] // ep), r
        got, want = r["loss"]
        assert got == pytest.approx(want, rel = 1e-6), r["loss"]
        got, want = r["norm"]
        assert got == pytest.approx(want, rel = 1e-5), r["norm"]
        got, want = r["grads"]
        assert set(got) == set(want), sorted(set(got) ^ set(want))[:6]
        assert any(".experts." in k and "lora_" in k for k in want)
        for k in want:
            # Tokens grouped another way round differently, also in one process: about 1e-5 of the largest gradient.
            atol = max(1e-6, 5e-5 * float(want[k].abs().max()))
            torch.testing.assert_close(got[k], want[k], rtol = 1e-5, atol = atol, msg = k)


def test_ep_two_replica_groups_of_two_match_one_process():
    _check_family(_spawn("_case_family", world = 4, repo = FAMILIES["olmoe"], ep = 2), 4, ep = 2)


def test_ep_refuses_a_block_forward_that_skips_the_experts_call():
    results = _spawn("_case_bypass", repo = FAMILIES["olmoe"])
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["message"] is not None and "without calling" in r["message"], r["message"]


@pytest.mark.parametrize("whole", [True, False], ids = ["all-experts", "split-experts"])
@pytest.mark.parametrize("family", ["qwen3_moe", "gpt_oss", "olmoe"])
def test_ep_generate_with_uneven_lengths_matches_one_process(family, whole):
    results = _spawn("_case_generate", repo = FAMILIES[family], whole = whole)
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert torch.equal(r["got"], r["want"]), (r["got"], r["want"])
        assert r["again"] and r["after"]
        assert r["stats"] == ({"whole": 2, "split": 0} if whole else {"whole": 0, "split": 2})
    assert results[0]["got"].shape[1] != results[1]["got"].shape[1]
    # Where every rank holds all experts, only the forward after the generations exchanges tokens.
    layers = results[0]["exchanged"] if whole else 0
    assert [r["exchanged"] for r in results] == [layers] * 2 or not whole
    if whole:
        assert 0 < layers <= 4


def test_ep_generate_reads_all_experts_on_a_path_around_the_experts_call():
    kw = dict(zoo_decode = True, plain_block = False, last_expert = True, whole = True)
    for r in _spawn("_case_generate", repo = FAMILIES["gpt_oss"], **kw):
        assert r is not None and "error" not in r and torch.equal(r["got"], r["want"]), r


def test_ep_gpt_oss_decode_path_around_the_experts_call():
    results = _spawn("_case_generate", repo = FAMILIES["gpt_oss"], zoo_decode = True)
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["got"] is not None and torch.equal(r["got"], r["want"]), r
    results = _spawn("_case_generate", repo = FAMILIES["gpt_oss"], zoo_decode = True, plain_block = False)
    for r in results:
        assert r is not None and "without calling" in (r.get("refused") or ""), r


def test_ep_bypass_reading_a_global_expert_id_is_refused():
    results = _spawn(
        "_case_generate",
        repo = FAMILIES["gpt_oss"],
        zoo_decode = True,
        plain_block = False,
        last_expert = True,
    )
    for r in results:
        assert r is not None and "without calling" in (r.get("refused") or ""), r


@pytest.mark.parametrize("family", sorted(REFUSED))
def test_ep_refuses_models_it_cannot_shard(family):
    results = _spawn("_case_refused", repo = REFUSED[family])
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["message"] is not None and "no shardable MoE block" in r["message"], r["message"]
        assert r["unchanged"] and not r["is_ep"], r


def test_ep_shards_per_expert_linear_lists():
    """Expert parallel shards per-expert Linear lists (the load_in_4bit gpt-oss layout)."""
    results = _spawn("_case_refused_per_expert_lists", repo = FAMILIES["gpt_oss"])
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["messages"] == [None, None], r
        assert r["is_ep"] and not r["unchanged"], r


_SAVED = {}


def _saved():
    if "olmoe" not in _SAVED:
        _SAVED["olmoe"] = _spawn("_case_save", repo = FAMILIES["olmoe"])
    results = _SAVED["olmoe"]
    assert all(r is not None and "error" not in r for r in results), results
    return results


def test_ep_adapter_save_gathers_only_lora_factors_onto_rank0():
    rank0, rank1 = _saved()
    for r in (rank0, rank1):
        assert r["worst"] == 0 and r["expert_keys"] > 0, r
    assert rank1["received"] == 0, rank1
    assert rank0["received"] == rank0["lora"], rank0
    if not rank0["listed"]:
        assert rank0["lora"] < rank0["smallest_base"], rank0


def _exports_whole(results):
    rank0, *others = results
    for r in results:
        if r["listed"]:
            assert not r["calls"] and all(
                m is not None and "one module per expert" in m for m in r["refused"].values()
            ), r["refused"]
        else:
            assert r["refused"] and not any(r["refused"].values()), r["refused"]
    if not rank0["listed"]:
        assert len(rank0["calls"]) == len(rank0["refused"]), rank0["calls"]
        assert all(same for _, same in rank0["calls"]), rank0["calls"]
    assert not any(r["calls"] for r in others), others


def test_ep_exports_see_the_whole_model_without_a_trainer():
    _exports_whole(_saved())


def _case_export_fails(rank, world, tmp, repo):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    build, tpn, epn = _modules()
    model = _fused_only(tpn, _build(build, repo))
    whole = {k: p.detach().clone() for k, p in model.named_parameters()}
    fail = []

    def export(*args, **kwargs):
        if fail:
            raise OSError("disk full")
        return all(torch.equal(p, whole[k]) for k, p in model.named_parameters())

    for level in tpn._tp_chain(model):
        level.save_pretrained_merged = export
    if world == 2:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names = ("ep",))["ep"]
    else:
        mesh = init_device_mesh("cpu", (world // 2, 2), mesh_dim_names = ("ep_rep", "ep"))
    epn.apply_expert_parallel(model, mesh)
    ex = importlib.import_module(f"{epn.__package__}.ep_export")
    in_place = lambda fn, args, kwargs: kwargs.get("save_method") in ("merged_4bit_forced",) or None  # noqa: E731
    sys.modules["unsloth.save"] = SimpleNamespace(_is_in_place_merge = in_place)
    ids, labels = _rows(model.config.get_text_config().vocab_size, 0)

    def state():
        marks = [
            (n, key, id(value))
            for n, m in model.named_modules()
            for key, value in m.__dict__.items()
            if key in (epn._EP, epn._EP_REP, epn._EP_PRIOR, "_unsloth_tp_expert_shard")
            or key
            in ("save_pretrained", "push_to_hub", "num_experts", "out_features", "in_features")
        ]
        return [(n, id(p), p.detach().clone()) for n, p in model.named_parameters()], sorted(marks)

    def same(a, b):
        return a[1] == b[1] and all(
            x[:2] == y[:2] and torch.equal(x[2], y[2]) for x, y in zip(a[0], b[0], strict = True)
        )

    def step():
        model.zero_grad(set_to_none = True)
        loss = _sum_loss(model, ids, labels)
        loss.backward()
        epn.ep_sync_expert_grads(model)
        return {"loss": loss.detach()} | {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }

    def out_of_memory(name, on, after):
        real, calls = getattr(ex, name), [0]

        def broken(*args, **kwargs):
            result = real(*args, **kwargs) if after else None
            calls[0] += 1
            if rank == on and calls[0] == 2:
                raise torch.OutOfMemoryError("injected")
            return result if after else real(*args, **kwargs)

        return name, broken

    first = step()
    wanted, received = [], []  # bytes per expert stack
    for param, owners in ex._expert_items(model):
        wanted.append(sum(ex._gather_buffers(param, 2)))
        whole_stack = epn._gather_expert(param, epn._mesh(model).get_group())
        pieces = getattr(param, epn._EP)[:2] != (0, 1)
        received.append(whole_stack.numel() * whole_stack.element_size() * (1 + pieces))
    assert (
        wanted == received
        and len(set(getattr(p, epn._EP)[:2] for p, _ in ex._expert_items(model))) > 1
    )
    before, seen = state(), {}
    for case, (name, broken) in {
        "first process, before a gather": out_of_memory("_reserve", 0, False),
        "first process, after a gather": out_of_memory("_whole", 0, True),
        "its peer": out_of_memory("_whole", 1, True),
        "no room": ("_pick_device", None),
        "marks": ("_without_layout", None),
        "export": (None, None),
        "in place": (None, None),
    }.items():
        kwargs, real = {}, getattr(ex, name) if name else None
        if case == "no room":
            broken = lambda *args: dist.barrier()  # noqa: E731
        elif case == "marks":
            broken = lambda model: 1 / 0  # noqa: E731
        elif case == "export":
            fail.append(True)
        elif case == "in place":
            kwargs = dict(save_method = "merged_4bit_forced")
        if name:
            setattr(ex, name, broken)
        try:
            model.save_pretrained_merged("unused", **kwargs)
            seen[case] = None
        except Exception as exc:
            seen[case] = f"{type(exc).__name__}: {exc}"
        finally:
            fail.clear()
            if name:
                setattr(ex, name, real)
        seen[case] = (seen[case], same(before, state()))
    for module in model.modules() if rank else ():
        module._parameters = dict(reversed(module._parameters.items()))
    works = model.save_pretrained_merged("unused", save_method = "merged_16bit")
    again = step()
    return dict(
        seen = seen,
        works = works,
        after = {x[:2] for x in before[0]} == {x[:2] for x in state()[0]},
        trains = first.keys() == again.keys() and all(torch.equal(first[k], again[k]) for k in first),
        grads = len(first),
    )


@pytest.mark.parametrize("world", (2, 4))
def test_a_failed_export_ends_on_every_process_and_training_goes_on(world):
    results = _spawn("_case_export_fails", world, repo = FAMILIES["gpt_oss"])
    for rank, r in enumerate(results):
        assert r is not None and "error" not in r, results
        for case, (message, same) in r["seen"].items():
            assert message is not None and same, (rank, case, message, same)
        assert r["works"] is True and r["after"] and r["trains"] and r["grads"] > 1, r
        seen = {case: message for case, (message, _) in r["seen"].items()}
        assert "neither its GPU nor its host RAM" in seen["no room"]
        assert "merges in place" in seen["in place"]
        assert "disk full" in seen["export"] and "ZeroDivisionError" in seen["marks"]
        for case, on in (
            ("first process, before a gather", 0),
            ("first process, after a gather", 0),
            ("its peer", 1),
        ):
            assert ("injected" if rank == on else "failed on another process") in seen[case], seen


@pytest.mark.parametrize("layout", ("rank_major", "grouped_by_expert"))
@pytest.mark.parametrize("family", SWAPPED)
def test_ep_swapped_factor_family_saves_the_one_process_adapter(family, layout):
    results = _spawn("_case_save", lora_b_layout = layout, **_family(family))
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["worst"] == 0 and r["expert_keys"] > 0, r
        assert r["layouts"] == [layout], r["layouts"]
        if layout == "rank_major":
            assert (r["saved_shapes"] != r["trained_shapes"]) == r["swapped"], r
    if family == "qwen3_vl_moe" and _transformers_major() >= 5:
        assert results[0]["swapped"], results[0]
    _exports_whole(results)


def _transformers_major():
    import transformers
    return int(transformers.__version__.split(".")[0])


def test_ep_resume_refuses_another_lora_b_layout():
    results = _spawn("_case_lora_b_flip", repo = FAMILIES["olmoe"])
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        for key in ("flip", "legacy_flip"):
            assert r[key] is not None and "UNSLOTH_MOE_LORA_B_LAYOUT" in r[key], r
        assert r["same"] is None and r["legacy_default"] is None, r
        assert r["recorded"] == ["rank_major"], r


@pytest.mark.parametrize("layout", ["slot_weights", "dense_weights", "dense_every_expert"])
def test_ep_checkpoint_replay_routing_shapes(layout, monkeypatch):
    import types

    _, tpn, epn = _modules()
    seen = []

    class Stop(Exception):
        pass

    def routing(leaf, index, weights):
        seen.append((tuple(index.shape), tuple(weights.shape)))
        raise Stop

    monkeypatch.setattr(tpn, "_moe_checkpoint_routing", lambda: routing)
    E, H, T = 4, 3, 5
    K = E if layout == "dense_every_expert" else 2
    dense = layout != "slot_weights"
    probs = torch.randn(T, E).softmax(-1)
    index = probs.topk(K, dim = -1).indices
    weights = probs if dense else probs.gather(1, index).unsqueeze(0)
    shard = types.SimpleNamespace(leaf = None, experts = E, by_expert = True if dense else None)
    with pytest.raises(Stop):
        epn._ep_experts(shard, None, torch.randn(1, T, H), index.unsqueeze(0), weights)
    assert seen == [((T, K), (T, K))]


def test_ep_dense_checkpoint_replay_keeps_top_k_scores(monkeypatch, tmp_path):
    import types
    import torch.distributed as dist

    gc = pytest.importorskip("unsloth_zoo.gradient_checkpointing")
    if dist.is_initialized():
        pytest.skip("a process group is already initialized")
    _, tpn, epn = _modules()
    monkeypatch.setattr(tpn, "_moe_checkpoint_routing", lambda: gc.moe_checkpoint_routing)
    torch.manual_seed(0)
    E, H, B, S, K = 8, 4, 2, 3, 2
    T = B * S
    scale = torch.randn(E, H, dtype = torch.float64)

    def whole(x, index, weights):
        return sum(
            weights.gather(1, index[:, k : k + 1]) * x * scale[index[:, k]] for k in range(K)
        )

    def local_experts(x, index, weights):
        return weights.gather(1, index) * x * scale[index[:, 0]]

    x0 = torch.randn(B, S, H, dtype = torch.float64)
    probs = torch.randn(T, E, dtype = torch.float64).softmax(-1)
    index = probs.topk(K, dim = -1).indices
    x, w = x0.clone().requires_grad_(True), probs.clone().requires_grad_(True)
    whole(x.reshape(T, H), index, w).square().sum().backward()
    target = whole(x0.reshape(T, H), index, probs)
    leaf = torch.nn.Identity()
    shard = types.SimpleNamespace(
        experts = E,
        per_rank = E,
        leaf = leaf,
        by_expert = True,
        group = None,
        lo = 0,
        hi = E,
        ep = 1,
        calls = 0,
        swaps = [],
    )
    dist.init_process_group("gloo", init_method = f"file://{tmp_path}/init", rank = 0, world_size = 1)
    try:
        xr, wr = x0.clone().requires_grad_(True), probs.clone().requires_grad_(True)
        frame = gc._new_checkpoint_routing_frame((xr,))
        with torch.no_grad(), gc._checkpoint_routing_scope(frame, False):
            first = epn._ep_experts(shard, local_experts, xr, index.reshape(B, S, K), wr)
        [(_, kept)] = frame.entries
        assert kept.shape == (T, K)
        assert kept.untyped_storage().nbytes() == T * K * kept.element_size()
        with gc._checkpoint_routing_scope(frame, True):
            y = epn._ep_experts(shard, local_experts, xr, index.flip(-1).reshape(B, S, K), wr)
            assert frame.cursor == 1
            torch.testing.assert_close(y, first, rtol = 0, atol = 0)
            y.reshape(T, H).backward(2 * target)
    finally:
        dist.destroy_process_group()
    torch.testing.assert_close(y.detach().reshape(T, H), target)
    torch.testing.assert_close(xr.grad, x.grad)
    torch.testing.assert_close(wr.grad, w.grad)
