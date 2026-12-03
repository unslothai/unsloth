# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""UNSLOTH_EP_EXPERT_ROWS with QAT on trainable expert stacks (gloo CPU, 2 ranks, tiny Qwen3-MoE): each row chunk's
checkpoint recompute must read the fake-quantized stack Q(W) the first pass read, not the 16-bit parameter, so the
expert gradients match one experts call (also under gradient checkpointing, reentrant or not)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # gloo ranks stay on CPU

import importlib.util  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torchao") is None, reason = "require torchao"
)

ROWS = 8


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
        p.requires_grad_(".experts." in name)  # trainable stacks: fake quantized every forward
    return model


def _torchao_config():
    from torchao.quantization import Int4WeightOnlyConfig
    return types.SimpleNamespace(
        qat_scheme = "int4", base_config_and_filter_fns = [(Int4WeightOnlyConfig(group_size = 128), None)]
    )


def _expert_grads(model, ids):
    model.zero_grad(set_to_none = True)
    model(input_ids = ids, labels = ids).loss.backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _case(rank, world, tmp):
    from torch.distributed.device_mesh import DeviceMesh

    from unsloth_models_loader import load_models_module

    epn = load_models_module("ep_native")
    qes = load_models_module("qat_expert_stacks")
    out = {"file": epn.__file__}
    ids = torch.randint(0, 128, (1, 48), generator = torch.Generator().manual_seed(rank))
    mesh = DeviceMesh("cpu", torch.arange(world))
    plain = _model()  # the same experts without QAT: the gradients a 16-bit backward gives
    epn.apply_expert_parallel(plain, mesh)
    model = _model()
    assert qes.prepare_expert_stacks_for_qat(model, _torchao_config()) == 2
    epn.apply_expert_parallel(model, mesh)
    os.environ.pop("UNSLOTH_EP_EXPERT_ROWS", None)
    out["plain"] = _expert_grads(plain, ids)
    out["one_call"] = _expert_grads(model, ids)
    os.environ["UNSLOTH_EP_EXPERT_ROWS"] = str(ROWS)
    try:
        out["chunked"] = _expert_grads(model, ids)
        for reentrant in (True, False):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs = {"use_reentrant": reentrant}
            )
            model.enable_input_require_grads()
            model.train()
            out[f"gc_reentrant_{reentrant}"] = _expert_grads(model, ids)
    finally:
        os.environ.pop("UNSLOTH_EP_EXPERT_ROWS", None)
    shards = [m.__dict__.get("_unsloth_tp_expert_shard") for m in model.modules()]
    out["chunked_calls"] = sum(getattr(s, "chunked_calls", 0) for s in shards if s is not None)
    out["leftover"] = [
        name for m in model.modules() for name in m._parameters if name in m.__dict__
    ]  # no Q(W) left behind in any __dict__ after the steps
    return out


def _worker(rank, world, tmp):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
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
        res = _case(rank, world, tmp)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def _spawn(world = 2):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, tmp)) for r in range(world)]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 300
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
        return out


@pytest.mark.skipif(
    not hasattr(
        importlib.import_module("transformers.models.qwen3_moe.modeling_qwen3_moe"),
        "Qwen3MoeExperts",
    ),
    reason = "transformers 4.x keeps Qwen3-MoE experts as per-expert Linears",
)
def test_ep_expert_rows_recompute_reads_the_fake_quantized_stacks():
    results = _spawn()
    assert all(r is not None and "error" not in r for r in results), results
    for rank, res in enumerate(results):
        assert res["file"].startswith(os.path.join(REPO, "unsloth")), (res["file"], REPO)
        assert res["chunked_calls"] >= 3, ("the chunked path never ran", rank)
        assert res["leftover"] == [], (rank, res["leftover"])
        one = res["one_call"]
        assert sorted(one) == [
            "model.layers.0.mlp.experts.down_proj",
            "model.layers.0.mlp.experts.gate_up_proj",
        ], one.keys()
        for name, g in one.items():
            # QAT changes the expert gradients, so matching them is not vacuous.
            assert (g - res["plain"][name]).abs().max() > 1e-2 * g.abs().max(), (rank, name)
            for arm in ("chunked", "gc_reentrant_True", "gc_reentrant_False"):
                # main: the recompute reads the 16-bit stack, ~15% relative error.
                torch.testing.assert_close(
                    res[arm][name], g, rtol = 1e-4, atol = 1e-7, msg = f"rank {rank} {arm} {name}"
                )
