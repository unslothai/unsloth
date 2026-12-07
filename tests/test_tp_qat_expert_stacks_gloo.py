# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Full-finetuning QAT on fused MoE expert stacks under tensor parallel (gloo CPU, 2 ranks) matches one process."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torchao") is None, reason = "require torchao"
)


def _model():
    import transformers

    torch.manual_seed(0)
    cfg = transformers.Qwen3MoeConfig(
        vocab_size = 128, hidden_size = 128, intermediate_size = 128, moe_intermediate_size = 128,
        num_hidden_layers = 1, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32,
        num_experts = 4, num_experts_per_tok = 2, decoder_sparse_step = 1, mlp_only_layers = [],
        norm_topk_prob = True, router_aux_loss_coef = 0.0,
    )  # fmt: skip
    model = transformers.AutoModelForCausalLM.from_config(cfg, dtype = torch.float32)
    for name, p in model.named_parameters():
        p.requires_grad_(".experts." in name)
    return model


def _torchao_config():
    from torchao.quantization import Int4WeightOnlyConfig
    return types.SimpleNamespace(
        qat_scheme = "int4",
        base_config_and_filter_fns = [(Int4WeightOnlyConfig(group_size = 128), None)],
    )


def _grads(model, ids):
    model.zero_grad(set_to_none = True)
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    grads = {}
    for n, p in model.named_parameters():
        if p.grad is not None:
            g = p.grad
            grads[n] = (g.full_tensor() if hasattr(g, "full_tensor") else g).detach().clone()
    return float(loss.detach()), grads


def _case(rank, world):
    from torch.distributed.device_mesh import init_device_mesh

    from unsloth_models_loader import load_models_module

    tpn = load_models_module("tp_native")
    qes = load_models_module("qat_expert_stacks")
    ids = torch.randint(0, 128, (1, 32), generator = torch.Generator().manual_seed(7))
    out = {"file": tpn.__file__, "plain": _grads(_model(), ids)}
    ref = _model()
    assert qes.prepare_expert_stacks_for_qat(ref, _torchao_config()) == 2
    out["ref"] = _grads(ref, ids)
    model = _model()
    qes.prepare_expert_stacks_for_qat(model, _torchao_config())
    tpn.apply_tensor_parallel(
        model, init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))["tp"]
    )
    out["sharded"] = sorted(
        n for n, p in model.named_parameters() if ".experts." in n and tpn._is_dtensor(p)
    )
    out["tp"] = _grads(model, ids)
    # save_pretrained_torchao under TP: rank 0 alone bakes the stacks; it must keep training like the other ranks.
    trp = load_models_module("tp_replica")
    trp.tp_collective(
        model, "save_pretrained_torchao", lambda: qes.bake_trainable_expert_stacks(model)
    )
    out["after_export"] = _grads(model, ids)
    out["leftover"] = [n for m in model.modules() for n in m._parameters if n in m.__dict__]
    return out


def _worker(rank, world, tmp):
    os.environ.update(RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank))
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 60),
    )
    try:
        res = _case(rank, world)
    except BaseException as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def _spawn(world = 2):
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(reason = "this torch build has no gloo backend for the 2-rank CPU world")
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, tmp)) for r in range(world)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(300)
            if p.is_alive():
                p.terminate()
                p.join(30)
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        return out


@pytest.mark.skipif(
    not hasattr(
        importlib.import_module("transformers.models.qwen3_moe.modeling_qwen3_moe"),
        "Qwen3MoeExperts",
    ),
    reason = "transformers 4.x keeps Qwen3-MoE experts as per-expert Linears",
)
def test_tp_sharded_expert_stacks_train_with_qat_like_one_process():
    results = _spawn()
    assert all(r is not None and "error" not in r for r in results), results
    for rank, res in enumerate(results):
        assert res["file"].startswith(os.path.join(REPO, "unsloth")), (res["file"], REPO)
        assert res["sharded"] == [
            "model.layers.0.mlp.experts.down_proj",
            "model.layers.0.mlp.experts.gate_up_proj",
        ], (rank, res["sharded"])
        assert res["leftover"] == [], (rank, res["leftover"])
        assert abs(res["tp"][0] - res["ref"][0]) < 1e-5, (rank, res["tp"][0], res["ref"][0])
        for name in res["sharded"]:
            g = res["ref"][1][name]
            # QAT must move the grads, else matching the reference is vacuous.
            assert (g - res["plain"][1][name]).abs().max() > 1e-2 * g.abs().max(), (rank, name)
            for arm in ("tp", "after_export"):
                torch.testing.assert_close(
                    res[arm][1][name], g, rtol = 1e-4, atol = 1e-6, msg = f"rank {rank} {arm} {name}"
                )
        assert abs(res["after_export"][0] - res["ref"][0]) < 1e-5, (rank, res["after_export"][0])
