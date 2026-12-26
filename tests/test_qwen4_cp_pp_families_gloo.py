# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses CP and native Pipeline Parallel parity across dense Qwen4, Qwen3.5-MoE, Qwen3-Next, and Muse Spark."""

import importlib.machinery
import importlib.util
import multiprocessing
import os
import socket
import sys
import types

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn as nn  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

pytest.importorskip("torch.distributed.pipelining")
pytest.importorskip("peft")


def _ensure_unsloth_pkg(monkeypatch = None):
    dev_stub = types.ModuleType("unsloth.device_type")
    dev_stub.DEVICE_TYPE = "cpu"
    dev_stub.DEVICE_TYPE_TORCH = "cpu"
    dev_stub.is_hip = lambda: False
    if monkeypatch is not None:
        if "unsloth.device_type" not in sys.modules:
            monkeypatch.setitem(sys.modules, "unsloth.device_type", dev_stub)
    else:
        sys.modules.setdefault("unsloth.device_type", dev_stub)
    for name, rel in (
        ("unsloth", ("unsloth",)),
        ("unsloth.models", ("unsloth", "models")),
        ("unsloth.utils", ("unsloth", "utils")),
    ):
        if name in sys.modules:
            continue
        pkg = types.ModuleType(name)
        pkg.__path__ = [os.path.join(REPO, *rel)]
        pkg.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package = True)
        pkg.__spec__.submodule_search_locations = pkg.__path__
        if monkeypatch is not None:
            monkeypatch.setitem(sys.modules, name, pkg)
        else:
            sys.modules[name] = pkg
    sys.modules["unsloth"].models = sys.modules["unsloth.models"]
    sys.modules["unsloth"].utils = sys.modules["unsloth.utils"]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn_two(worker, *args):
    port = _free_port()
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target = worker, args = (r, 2, port, *args)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        if p.is_alive():
            p.terminate()
            p.join(5)
            raise AssertionError(f"worker rank {p.pid} timed out")
    for r, p in enumerate(procs):
        assert p.exitcode == 0, f"rank {r} failed with exitcode {p.exitcode}"


def _build_pp_candidate(kind):
    torch.manual_seed(0)
    if kind == "qwen3_next_noaux":
        from transformers.models.qwen3_next import Qwen3NextConfig, Qwen3NextForCausalLM

        c = Qwen3NextConfig(
            vocab_size = 128,
            hidden_size = 32,
            intermediate_size = 64,
            moe_intermediate_size = 16,
            shared_expert_intermediate_size = 16,
            num_hidden_layers = 4,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            num_experts = 4,
            num_experts_per_tok = 2,
            output_router_logits = False,
            router_aux_loss_coef = 0.1,
            linear_num_key_heads = 2,
            linear_num_value_heads = 4,
            linear_key_head_dim = 8,
            linear_value_head_dim = 8,
            tie_word_embeddings = False,
            use_cache = False,
        )
        m = Qwen3NextForCausalLM(c)
        has_3d = any(
            n.endswith("mlp.experts.gate_up_proj") and isinstance(p, nn.Parameter)
            for n, p in m.named_parameters()
        )
        tp = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"] if has_3d else None
        tm = ["q_proj", "o_proj", "in_proj_qkvz", "out_proj"] + (
            [] if has_3d else ["gate_proj", "down_proj"]
        )
        return m, tm, tp
    if kind == "qwen3_next_aux":
        from transformers.models.qwen3_next import Qwen3NextConfig, Qwen3NextForCausalLM

        c = Qwen3NextConfig(
            vocab_size = 128,
            hidden_size = 32,
            intermediate_size = 64,
            moe_intermediate_size = 16,
            shared_expert_intermediate_size = 16,
            num_hidden_layers = 4,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            num_experts = 4,
            num_experts_per_tok = 2,
            output_router_logits = True,
            router_aux_loss_coef = 0.1,
            linear_num_key_heads = 2,
            linear_num_value_heads = 4,
            linear_key_head_dim = 8,
            linear_value_head_dim = 8,
            tie_word_embeddings = False,
            use_cache = False,
        )
        m = Qwen3NextForCausalLM(c)
        has_3d = any(
            n.endswith("mlp.experts.gate_up_proj") and isinstance(p, nn.Parameter)
            for n, p in m.named_parameters()
        )
        tp = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"] if has_3d else None
        tm = ["q_proj", "o_proj", "in_proj_qkvz", "out_proj"] + (
            [] if has_3d else ["gate_proj", "down_proj"]
        )
        return m, tm, tp
    if kind in ("qwen3_5_moe_noaux", "qwen3_5_moe_aux"):
        from transformers.models.qwen3_5_moe import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig
        c = Qwen3_5MoeTextConfig(
            vocab_size = 128,
            hidden_size = 32,
            moe_intermediate_size = 16,
            shared_expert_intermediate_size = 16,
            num_hidden_layers = 4,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            num_experts = 4,
            num_experts_per_tok = 2,
            output_router_logits = (kind == "qwen3_5_moe_aux"),
            router_aux_loss_coef = 0.1,
            linear_num_key_heads = 2,
            linear_num_value_heads = 4,
            linear_key_head_dim = 8,
            linear_value_head_dim = 8,
            tie_word_embeddings = False,
            use_cache = False,
        )
        return (
            Qwen3_5MoeForCausalLM(c),
            ["q_proj", "o_proj", "in_proj_qkv", "out_proj"],
            ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        )
    if kind == "qwen4_causal":
        from transformers.models.qwen4 import Qwen4ForCausalLM, Qwen4TextConfig
        c = Qwen4TextConfig(
            vocab_size = 128,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 4,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            linear_num_key_heads = 2,
            linear_num_value_heads = 4,
            linear_key_head_dim = 8,
            linear_value_head_dim = 8,
            hc_count = 2,
            hc_lowrank = 8,
            indexer_n_heads = 2,
            indexer_kv_heads = 1,
            indexer_head_dim = 8,
            indexer_budget = 4,
            indexer_compress_ratio = 2,
            tie_word_embeddings = False,
            use_cache = False,
        )
        return Qwen4ForCausalLM(c), ["q_proj", "o_proj", "in_proj_qkv", "out_proj"], None
    if kind == "qwen4_vl":
        from transformers.models.qwen4 import (
            Qwen4Config,
            Qwen4ForConditionalGeneration,
            Qwen4TextConfig,
            Qwen4VisionConfig,
        )

        tc = Qwen4TextConfig(
            vocab_size = 128,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 4,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            linear_num_key_heads = 2,
            linear_num_value_heads = 4,
            linear_key_head_dim = 8,
            linear_value_head_dim = 8,
            hc_count = 2,
            hc_lowrank = 8,
            indexer_n_heads = 2,
            indexer_kv_heads = 1,
            indexer_head_dim = 8,
            indexer_budget = 4,
            indexer_compress_ratio = 2,
            tie_word_embeddings = False,
            use_cache = False,
        )
        vc = Qwen4VisionConfig(
            depth = 1, hidden_size = 16, intermediate_size = 32, num_heads = 2, out_hidden_size = 32
        )
        cfg = Qwen4Config(text_config = tc, vision_config = vc, image_token_id = 10, video_token_id = 11)
        return (
            Qwen4ForConditionalGeneration(cfg),
            ["q_proj", "o_proj", "in_proj_qkv", "out_proj"],
            None,
        )
    if kind == "muse_spark_vl":
        from transformers.models.muse_spark import (
            MuseSparkAudioConfig,
            MuseSparkConfig,
            MuseSparkForConditionalGeneration,
            MuseSparkTextConfig,
            MuseSparkVisionConfig,
        )

        st = MuseSparkTextConfig(
            vocab_size = 128,
            hidden_size = 32,
            intermediate_size = 64,
            moe_hidden_size = 16,
            moe_intermediate_size = 16,
            num_local_experts = 4,
            num_experts_per_tok = 2,
            num_hidden_layers = 4,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            sliding_window = 8,
            mlp_layer_types = ["dense", "sparse", "dense", "sparse"],
            bos_token_id = 1,
            eos_token_id = 2,
            pad_token_id = 0,
            output_router_logits = True,
            tie_word_embeddings = False,
            use_cache = False,
        )
        sv = MuseSparkVisionConfig(
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            pos_emb_height = 2,
            pos_emb_width = 2,
            patch_size = 2,
        )
        sa = MuseSparkAudioConfig(
            patch_sizes = (2,),
            hidden_sizes = (16,),
            depths = (1,),
            num_hidden_layers = 1,
            out_hidden_size = 32,
        )
        sc = MuseSparkConfig(
            text_config = st,
            vision_config = sv,
            audio_config = sa,
            out_hidden_size = 16,
            projector_hidden_size = 16,
            image_token_id = 10,
            video_token_id = 11,
            audio_token_id = 12,
        )
        return (
            MuseSparkForConditionalGeneration(sc),
            ["q_proj", "o_proj", "gate_proj", "down_proj"],
            None,
        )
    raise ValueError(kind)


def _pp_parity_worker(rank, world, port, kinds):
    _ensure_unsloth_pkg()
    from peft import LoraConfig, get_peft_model
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth.models import pp_load as ppl
    from unsloth.models import pp_native as ppn

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank = rank, world_size = world)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("pp",))
    try:
        for kind in kinds:
            # Verify pipeline_sharded_loading preflight on CausalLM variants too.
            if kind in ("qwen3_next_aux", "qwen3_5_moe_aux", "qwen4_causal"):
                bm_pre, _, _ = _build_pp_candidate(kind)
                _, _, _, bounds, local = ppl._split_for(bm_pre, mesh["pp"], "1f1b", ppn.PPConfig())
                assert len(bounds) == world and local == (rank,)

            for sched in ("gpipe", "1f1b"):
                bm, tm, tp = _build_pp_candidate(kind)
                lkw = dict(r = 4, lora_alpha = 8, target_modules = tm)
                if tp is not None:
                    lkw["target_parameters"] = tp
                ref = get_peft_model(bm, LoraConfig(**lkw))
                for n, p in ref.named_parameters():
                    if "lora_B" in n:
                        nn.init.normal_(p, std = 0.02)
                state = {k: v.clone() for k, v in ref.state_dict().items()}
                g = torch.Generator().manual_seed(7)
                ids = torch.randint(3, 100, (4, 12), generator = g)
                labels = ids.clone()
                labels[0, :3] = -100
                labels[3, -2:] = -100

                ref.zero_grad()
                n_items = int((labels[:, 1:] != -100).sum())
                l1 = ref(input_ids = ids[:2], labels = labels[:2], num_items_in_batch = n_items).loss
                l2 = ref(input_ids = ids[2:], labels = labels[2:], num_items_in_batch = n_items).loss
                ref_loss = float((l1 + l2).detach())
                (l1 + l2).backward()
                ref_grads = {
                    n: p.grad.detach().clone()
                    for n, p in ref.named_parameters()
                    if p.grad is not None
                }

                bm2, _, _ = _build_pp_candidate(kind)
                m = get_peft_model(bm2, LoraConfig(**lkw))
                m.load_state_dict(state)
                pp = ppn.apply_pipeline_parallel(
                    m,
                    mesh["pp"],
                    n_microbatches = 2,
                    schedule = sched,
                    config = ppn.PPConfig(sync_trainable = False, text_only = True),
                )
                loss = pp.step(ids, labels = labels)
                local_grads = [
                    (n, (p.grad - ref_grads[n]).abs().max().item())
                    for n, p in m.named_parameters()
                    if p.grad is not None and n in ref_grads
                ]
                max_g = max((d for _, d in local_grads), default = 0.0)
                cnt = torch.tensor([len(local_grads)], dtype = torch.int64)
                dist.all_reduce(cnt, op = dist.ReduceOp.SUM)
                t = torch.tensor([max_g], dtype = torch.float64)
                dist.all_reduce(t, op = dist.ReduceOp.MAX)
                assert cnt.item() == len(ref_grads), (kind, sched, cnt.item(), len(ref_grads))
                assert t.item() < 1e-5, (kind, sched, t.item())
                if rank == world - 1:
                    assert abs(float(loss.detach()) - ref_loss) < 1e-5, (kind, sched)
    finally:
        dist.destroy_process_group()


def _cp_qwen4_worker(rank, world, port):
    os.environ["UNSLOTH_FORCE_CPU"] = "1"
    os.environ.pop("UNSLOTH_DISABLE_CPU_FALLBACK", None)
    import unsloth  # noqa: F401
    from peft import LoraConfig, get_peft_model
    from unsloth.context_parallel import ContextParallelManager, ulysses_packing_blocker

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank = rank, world_size = world)
    try:
        for kind in ("qwen4_causal", "qwen4_vl"):
            bm, tm, _ = _build_pp_candidate(kind)
            ref = get_peft_model(bm, LoraConfig(r = 4, lora_alpha = 8, target_modules = tm))
            for n, p in ref.named_parameters():
                if "lora_B" in n:
                    nn.init.normal_(p, std = 0.02)
            state = {k: v.clone() for k, v in ref.state_dict().items()}
            g = torch.Generator().manual_seed(123)
            # S = 24 > indexer_budget = 4 exercises cross-rank QSA top-k selection with padding.
            ids = torch.randint(3, 100, (2, 24), generator = g)
            mask = torch.ones((2, 24), dtype = torch.long)
            mask[1, 20:] = 0
            labels = ids.clone()
            labels[1, 20:] = -100
            ref.zero_grad()
            ref_out = ref(input_ids = ids, attention_mask = mask, labels = labels, use_cache = False)
            ref_out.loss.backward()
            ref_loss = float(ref_out.loss.detach())
            ref_grads = {
                n: p.grad.detach().clone() for n, p in ref.named_parameters() if p.grad is not None
            }

            bm2, _, _ = _build_pp_candidate(kind)
            m = get_peft_model(bm2, LoraConfig(r = 4, lora_alpha = 8, target_modules = tm))
            m.load_state_dict(state)
            mgr = ContextParallelManager(world, "ulysses")
            mgr.attach_attention_hooks(m)
            inp = {
                "input_ids": ids.clone(),
                "attention_mask": mask.clone(),
                "labels": labels.clone(),
                "use_cache": False,
            }
            mgr._prepare_inputs(inp)
            n_items = int(inp["shift_labels"].ne(-100).sum())
            with mgr.apply(inp):
                local_loss = m(**inp, num_items_in_batch = n_items).loss
                local_loss.backward()
            assert ulysses_packing_blocker(m) == "Qwen4TextAttention"
            tot = local_loss.detach().clone()
            dist.all_reduce(tot)
            for p in m.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad)
            max_g = max(
                (p.grad - ref_grads[n]).abs().max().item()
                for n, p in m.named_parameters()
                if p.grad is not None and n in ref_grads
            )
            assert abs(float(tot) - ref_loss) < 1e-5, (kind, float(tot), ref_loss)
            assert max_g < 1e-5, (kind, max_g)
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _torch_has_pp_schedules():
    parts = torch.__version__.split("+", 1)[0].split(".")
    return (int(parts[0]), int(parts[1])) >= (2, 10)


class _FakePPMesh:
    ndim = 1
    mesh_dim_names = ("pp",)

    def size(self):
        return 2

    def get_local_rank(self):
        return 0


def test_qwen3_next_pp2_gloo_and_registry_contracts(monkeypatch):
    pytest.importorskip("transformers.models.qwen3_next")
    _ensure_unsloth_pkg(monkeypatch)
    from unsloth.models import pp_load as ppl
    from unsloth.models import pp_native as ppn
    from unsloth.utils import ulysses_qwen4 as uq4

    for kind in ("qwen3_next_noaux", "qwen3_next_aux"):
        bm, _, _ = _build_pp_candidate(kind)
        ppn.check_pipeline_model(bm)
        _, _, _, bounds, local = ppl._split_for(bm, _FakePPMesh(), "1f1b", ppn.PPConfig())
        assert len(bounds) == 2 and local == (0,)

    if _torch_has_pp_schedules():
        _spawn_two(_pp_parity_worker, ("qwen3_next_noaux", "qwen3_next_aux"))

    for mt in ("qwen4", "qwen4_text"):
        assert uq4.QWEN4_MODEL_TYPES.get(mt) == "Qwen4TextAttention"


def test_qwen3_5_moe_causal_pp2_gloo():
    pytest.importorskip("transformers.models.qwen3_5_moe")
    _spawn_two(_pp_parity_worker, ("qwen3_5_moe_noaux", "qwen3_5_moe_aux"))


def test_qwen4_cp2_ulysses_and_pp2_and_muse_spark_pp2_gloo():
    pytest.importorskip("transformers.models.qwen4")
    pytest.importorskip("transformers.models.muse_spark")
    _spawn_two(_cp_qwen4_worker)
    _spawn_two(_pp_parity_worker, ("qwen4_causal", "qwen4_vl", "muse_spark_vl"))
