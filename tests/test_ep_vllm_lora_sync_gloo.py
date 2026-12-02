# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import _free_port, _import_checkout_unsloth  # noqa: E402

import transformers  # noqa: E402


def _tiny_moe():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 16,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_experts = 8,
        num_experts_per_tok = 2,
        decoder_sparse_step = 1,
        norm_topk_prob = True,
        router_aux_loss_coef = 0.0,
    )
    torch.manual_seed(0)
    return Qwen3MoeForCausalLM(config).to(dtype = torch.float32)


def _run(rank):
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model

    from unsloth.models import ep_native

    model = _tiny_moe()
    torch.manual_seed(1)
    model = get_peft_model(
        model,
        LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = ["q_proj", "v_proj"],
            target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
            init_lora_weights = False,
        ),
    )
    ep_native.apply_expert_parallel(model)
    lora = {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if ".lora_A." in n or ".lora_B." in n
    }
    gathered = ep_native.ep_full_adapter_state_dict(model)
    calls = []
    real = {
        name: getattr(dist, name) for name in ("all_gather", "gather", "all_reduce", "broadcast")
    }
    for name in real:
        setattr(dist, name, lambda *a, _n = name, **k: calls.append(_n))
    try:
        before = ep_native.EP_VLLM_SYNCS[0]
        padded = ep_native.ep_rank_local_full_lora(model, lora)
        syncs = ep_native.EP_VLLM_SYNCS[0] - before
    finally:
        for name, fn in real.items():
            setattr(dist, name, fn)
    experts = [
        n
        for n, p in model.named_parameters()
        if getattr(p, ep_native._EP, None) is not None and n in lora
    ]
    params = dict(model.named_parameters())
    live = {
        params[n].untyped_storage().data_ptr() for n in params if ".lora_A." in n or ".lora_B." in n
    }
    # vLLM scales lora_B in place, so expert tensors handed over must not alias live LoRA storage.
    alias = [n for n in experts if padded[n].untyped_storage().data_ptr() in live]
    # LoRA on attention only (qwen2_moe in vLLM: expert LoRA is not served): the sync passes the adapter through.
    torch.manual_seed(1)
    attn = get_peft_model(
        _tiny_moe(),
        LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], init_lora_weights = False),
    )
    ep_native.apply_expert_parallel(attn)
    attn_lora = {
        n: p.detach().clone()
        for n, p in attn.named_parameters()
        if ".lora_A." in n or ".lora_B." in n
    }
    before = ep_native.EP_VLLM_SYNCS[0]
    attn_out = ep_native.ep_rank_local_full_lora(attn, attn_lora)
    attn_only = {
        "tagged": sum(getattr(p, ep_native._EP, None) is not None for p in attn.parameters()),
        "same": attn_out.keys() == attn_lora.keys()
        and all(torch.equal(attn_out[k], attn_lora[k]) for k in attn_lora),
        "syncs": ep_native.EP_VLLM_SYNCS[0] - before,
    }
    return {
        "attn_only": attn_only,
        "alias": alias,
        "padded": {k: v.clone() for k, v in padded.items()},
        "gathered": {k: gathered[k].clone() for k in lora},
        "lora": lora,
        "experts": experts,
        "collectives": calls,
        "syncs": syncs,
    }


def _worker(rank, world, port, tmp):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
    )
    for key in ("UNSLOTH_EP_SIZE", "UNSLOTH_PARALLEL"):
        os.environ.pop(key, None)
    torch.set_num_threads(1)
    import torch.distributed as dist

    try:
        error = _import_checkout_unsloth()
        if error is not None:
            res = {"skip": error}
        else:
            from unsloth import context_parallel as cpm

            cpm.DEVICE_TYPE_TORCH = "cpu"
            dist.init_process_group("gloo")
            res = _run(rank)
    except Exception as e:
        import traceback
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    torch.save(res, os.path.join(tmp, f"r{rank}.pt"))


def _spawn(world = 2):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, port, tmp)) for r in range(world)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
            if p.is_alive():
                p.kill()
        results = []
        for r in range(world):
            path = os.path.join(tmp, f"r{r}.pt")
            results.append(
                torch.load(path, weights_only = False)
                if os.path.exists(path)
                else {"error": f"rank {r} died"}
            )
    if "skip" in results[0]:
        pytest.skip(f"import unsloth failed on this host: {results[0]['skip']}")
    return results


@pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason = "expert parallel needs fused MoE expert stacks (transformers >= 5)",
)
def test_ep_vllm_lora_sync_is_rank_local_and_sums_to_the_gathered_adapter():
    results = _spawn()
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["experts"], "no expert LoRA was sharded"
        assert res["collectives"] == [], (rank, res["collectives"])
        assert res["syncs"] == 1, rank
        assert res["alias"] == [], (rank, res["alias"])
    for rank, res in enumerate(results):
        assert res["attn_only"]["tagged"] > 0, rank  # the base expert stacks are still sharded
        assert res["attn_only"]["same"] and res["attn_only"]["syncs"] == 1, (rank, res["attn_only"])
    keys = results[0]["padded"].keys()
    for key in keys:
        full = results[0]["gathered"][key]
        if key in results[0]["experts"]:
            assert all(r["padded"][key].shape == full.shape for r in results), key
            assert all(not torch.equal(r["padded"][key], full) for r in results), key
            torch.testing.assert_close(
                sum(r["padded"][key] for r in results), full, rtol = 0, atol = 0, msg = key
            )
        else:
            for r in results:
                assert torch.equal(r["padded"][key], r["lora"][key]), key
