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


class _AllocatedBytes(torch.utils._python_dispatch.TorchDispatchMode):
    """Bytes of every new tensor the ops under it return (views excluded)."""

    def __enter__(self):
        self.n = 0
        return super().__enter__()

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        inputs = {
            t.untyped_storage().data_ptr()
            for t in torch.utils._pytree.tree_leaves((args, kwargs))
            if isinstance(t, torch.Tensor)
        }
        for t in torch.utils._pytree.tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() not in inputs:
                self.n += t.untyped_storage().nbytes()
        return out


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
        with _AllocatedBytes() as padded_bytes:
            padded = ep_native.ep_rank_local_full_lora(model, lora)
        syncs = ep_native.EP_VLLM_SYNCS[0] - before
        before_local = ep_native.EP_VLLM_RANK_LOCAL_SYNCS[0]
        with _AllocatedBytes() as local_bytes:
            local = ep_native.ep_rank_local_full_lora(model, lora, rank_local = True)
        local_syncs = ep_native.EP_VLLM_RANK_LOCAL_SYNCS[0] - before_local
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
    alias += [n for n in experts if local[n].untyped_storage().data_ptr() in live]
    group = ep_native._mesh(model).get_group()
    ep_rank = dist.get_group_rank(group, dist.get_rank())
    # What vLLM keeps of the padded tensor (this rank's expert block) is exactly the rank-local tensor.
    vllm_slice_matches = {}
    for n in experts:
        dim, groups, per, E, E_pad, ep = getattr(params[n], ep_native._EP)
        mine = (
            padded[n]
            .unflatten(dim, (groups, E, per))
            .narrow(dim + 1, ep_rank * (E // ep), E // ep)
            .flatten(dim, dim + 2)
        )
        vllm_slice_matches[n] = torch.equal(mine, local[n]) and torch.equal(local[n], lora[n])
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
        "local": {k: v.clone() for k, v in local.items()},
        "local_syncs": local_syncs,
        "vllm_slice_matches": vllm_slice_matches,
        "bytes": {"padded": padded_bytes.n, "local": local_bytes.n},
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


_RESULTS = {}


def _spawn(world = 2):
    if world not in _RESULTS:
        _RESULTS[world] = _spawn_ranks(world)
    return _RESULTS[world]


def _spawn_ranks(world):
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
        assert res["attn_only"]["tagged"] > 0, rank  # base expert stacks stay sharded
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


@pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason = "expert parallel needs fused MoE expert stacks (transformers >= 5)",
)
def test_ep_vllm_rank_local_lora_sync_sends_only_this_ranks_rows():
    results = _spawn()
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["local_syncs"] == 1, rank
        assert res["vllm_slice_matches"] and all(res["vllm_slice_matches"].values()), (
            rank,
            res["vllm_slice_matches"],
        )
        for key in res["local"]:
            if key not in res["experts"]:
                assert res["local"][key] is not None and torch.equal(
                    res["local"][key], res["lora"][key]
                ), key
            else:
                assert res["local"][key].shape == res["lora"][key].shape, key
        # ep = 2: the padded sync allocates the 1-GPU tensors (zeros, then cat), the rank-local one a copy of its own.
        local_bytes = sum(
            res["local"][k].numel() * res["local"][k].element_size() for k in res["experts"]
        )
        assert res["bytes"]["local"] == local_bytes, (rank, res["bytes"], local_bytes)
        assert res["bytes"]["padded"] >= 2 * 2 * local_bytes, (rank, res["bytes"], local_bytes)
