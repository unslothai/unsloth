# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""expert_parallel_loading of a DeepSeek-V4.1 checkpoint whose routed experts are kept MXFP4 packed (raw uint8
``{gate_up,down}_{blocks,scales}``, unsloth_experts_format = "mxfp4"; gloo CPU, 2 ranks): each experts module is
cut to this rank's experts as soon as its last packed tensor is set, so a rank holds half the expert bytes. The
cut stacks are the full load's rows, bitwise, before and after apply_expert_parallel, and the expert parallel
forward matches a one-process load."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tests", "_shared"))
from transformers5_loading import require_core_model_loading  # noqa: E402

if not os.path.exists(os.path.join(REPO, "unsloth", "models", "deepseek_v41", "modeling.py")):
    pytest.skip("this tree has no native DeepSeek-V4.1", allow_module_level = True)

E = 4
VOCAB = 512


def _modules():
    from unsloth_models_loader import load_models_module

    tpn, epn = load_models_module("tp_native"), load_models_module("ep_native")
    from unsloth.models.deepseek_v41 import modeling as dsv41

    return tpn, epn, dsv41


def _config(dsv41, experts = E):
    from unsloth.models.deepseek_v41.configuration import DeepseekV41Config

    text = dict(
        vocab_size = VOCAB,
        hidden_size = 64,
        moe_intermediate_size = 32,
        num_hidden_layers = 6,
        num_attention_heads = 4,
        head_dim = 32,
        qk_rope_head_dim = 8,
        q_lora_rank = 32,
        o_groups = 4,
        o_lora_rank = 16,
        n_routed_experts = experts,
        num_experts_per_tok = 2,
        sliding_window = 8,
        compress_ratios = [0, 0, 2, 2, 1, 1, 0],
        kv_source_layer_ids = [2, 4],
        index_source_layer_ids = [2, 3, 4, 5],
        candidate_source_layer_id = 4,
        candidate_topk_blocks = 2,
        candidate_block_size = 2,
        index_n_heads = 2,
        index_head_dim = 16,
        index_topk = 3,
        engram_layer_ids = [],
        engram_vocab_size = 101,
        engram_max_ngram_size = 3,
        engram_n_heads = 2,
        engram_head_dim = 32,
        engram_compressed_vocab_size = 97,
        num_nextn_predict_layers = 1,
        max_position_embeddings = 1024,
        unsloth_experts_format = "mxfp4",
    )
    text["engram_num_embeddings"] = []
    return DeepseekV41Config(text_config = text)


def _write_checkpoint(
    dsv41,
    path,
    experts = E,
):
    torch.manual_seed(0)
    model = dsv41.DeepseekV41ForCausalLM(_config(dsv41, experts)).float()
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dtype == torch.uint8:  # packed experts: random codes, scales near 2^0
                lo, hi = (122, 127) if name.endswith("_scales") else (0, 256)
                p.copy_(torch.randint(lo, hi, p.shape, dtype = torch.uint8, generator = g))
            elif p.ndim == 1:
                p.add_(torch.randn(p.shape, generator = g) * 0.1)
    model.save_pretrained(path)


def _load(dsv41, path):
    model = dsv41.DeepseekV41ForCausalLM.from_pretrained(path, dtype = torch.float32)
    model.bind_token_map([i % 97 for i in range(VOCAB)])
    model.config._attn_implementation = "eager"
    return model.eval()


def _stacks(model):
    """{name: (codes, scales)} of every routed expert stack, cloned."""
    out = {}
    for name, p in model.named_parameters():
        if ".experts." in name:
            scales = getattr(p, "mxfp4_scales", None)
            out[name] = (
                torch.Tensor.detach(p).clone(),
                None if scales is None else scales.clone(),
            )
    return out


def _held(stacks):
    return sum(t.numel() * t.element_size() for v in stacks.values() for t in v if t is not None)


def _case(
    rank,
    world,
    tmp,
    experts = E,
):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    tpn, epn, dsv41 = _modules()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    ckpt = os.path.join(tmp, "ckpt")
    if rank == 0:
        _write_checkpoint(dsv41, ckpt, experts)
    dist.barrier()
    full = _load(dsv41, ckpt)
    want = _stacks(full)
    with epn.expert_parallel_loading(mesh) as state:
        model = _load(dsv41, ckpt)
    have = _stacks(model)
    params = dict(model.named_parameters())
    per = experts // world
    lo, hi = rank * per, (rank + 1) * per
    out = {
        "models": len(state["models"]),
        "stats": dict(model.__dict__.get("_unsloth_tp_load_stats") or {}),
        "types": sorted({type(params[n]).__name__ for n in have}),
        "marks": sorted({getattr(params[n], tpn._EXPERT_PRELOAD, None) for n in have}, key = str),
        "logical": sorted(
            {tuple(getattr(params[n], "_original_shape", params[n].shape))[0] for n in have}
        ),
        "sliced": set(have) == set(want)
        and all(
            all(
                (a is None and b is None) or (b is not None and torch.equal(a, b[lo:hi]))
                for a, b in zip(have[k], want[k])
            )
            for k in want
        ),
        "held": _held(have),
        "whole": _held(want),
    }
    if (
        experts // world < 2
    ):  # fail closed: no cut, the whole packed stacks as without expert parallel
        out["whole_equal"] = set(have) == set(want) and all(
            all((a is None and b is None) or torch.equal(a, b) for a, b in zip(have[k], want[k]))
            for k in want
        )
        return out
    ids = torch.randint(1, VOCAB - 1, (2, 24), generator = torch.Generator().manual_seed(11))
    with torch.no_grad():
        ref = full(input_ids = ids).logits
    epn.apply_expert_parallel(model, mesh)
    epn.apply_expert_parallel(full, mesh)
    got, cut = _stacks(model), _stacks(full)
    out["applied"] = sorted({tuple(v[0].shape)[0] for v in got.values()})
    out["applied_equal"] = set(got) == set(cut) and all(
        all(
            (a is None and b is None) or (b is not None and torch.equal(a, b))
            for a, b in zip(got[k], cut[k])
        )
        for k in cut
    )
    with torch.no_grad():
        logits = model(input_ids = ids).logits
    out["max_diff"] = float((logits - ref).abs().max())
    return out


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
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("requires a PyTorch build with Gloo")
    require_core_model_loading()
    pytest.importorskip("unsloth_zoo.mxfp4_dequant")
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
        return out


def test_dsv41_mxfp4_experts_cut_to_the_ranks_experts_on_load():
    results = _spawn("_case")
    assert all(r is not None and "error" not in r for r in results), results
    for rank, r in enumerate(results):
        print(
            f"rank {rank}: expert bytes held after load {r['held']} of {r['whole']} "
            f"(stats loaded {r['stats'].get('loaded_bytes')} kept {r['stats'].get('kept_bytes')})"
        )
        assert r["models"] == 1, r
        assert r["types"] == ["Mxfp4ExpertParam"], r["types"]
        # every expert stack of every MoE layer cut to this rank's half as it loads
        assert r["held"] * 2 == r["whole"], (r["held"], r["whole"])
        assert r["stats"].get("sharded_expert_stacks") == 2 * 6, r["stats"]
        # the load counters (every tensor) see the expert half dropped
        assert r["stats"]["loaded_bytes"] - r["stats"]["kept_bytes"] == r["whole"] // 2, r["stats"]
        assert r["marks"] == [(E, 2, (0, 1))], r["marks"]
        assert r["logical"] == [E], r["logical"]  # PEFT still sizes expert LoRA for the whole stack
        assert r["sliced"], "a rank's stacks are not the full load's rows [lo, hi)"
        # apply_expert_parallel: bitwise what it cuts from a full load
        assert r["applied"] == [E // 2], r["applied"]
        assert r["applied_equal"]
        print(f"rank {rank}: expert parallel logits vs one process, max abs diff {r['max_diff']}")
        assert r["max_diff"] <= 1e-5, r["max_diff"]


def test_dsv41_mxfp4_experts_load_whole_when_they_cannot_be_cut():
    """2 experts over 2 ranks (one per rank) cannot be cut: every rank loads the whole packed stacks, unmarked."""
    results = _spawn("_case", experts = 2)
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["types"] == ["Mxfp4ExpertParam"], r["types"]
        assert r["held"] == r["whole"] and r["whole_equal"], r
        assert r["marks"] == [None], r["marks"]
        assert not r["stats"].get("sharded_expert_stacks"), r["stats"]
