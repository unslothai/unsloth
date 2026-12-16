# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Trainer + native FSDP2 (2 gloo ranks) + optim = "muon_8bit": runs, keeps 8-bit momentum on the row shards,
and splits Phi-3's fused qkv_proj / gate_up_proj like one process 8-bit Muon."""

import importlib.util
import multiprocessing
import os
import sys
import types

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ACCELERATE_USE_CPU"] = "1"

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_dcp_resume_gloo import _free_port, _init  # noqa: E402
from test_fsdp2_native_units import _load_native  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytest.importorskip("transformers")


def _load_muon():
    _load_native()
    if "unsloth.optimizers" not in sys.modules:
        pkg = types.ModuleType("unsloth.optimizers")
        pkg.__path__ = [os.path.join(REPO, "unsloth", "optimizers")]
        sys.modules["unsloth.optimizers"] = pkg
    for mod in ("muon_8bit", "muon"):
        name = f"unsloth.optimizers.{mod}"
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                name, os.path.join(REPO, "unsloth", "optimizers", f"{mod}.py")
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
    return sys.modules["unsloth.optimizers.muon"]


def _model():
    import transformers

    # 256 wide rows take 8-bit momentum; one KV head makes qkv_proj 256 + 64 + 64 rows, so the rank boundary
    # (row 192) cuts through the q block.
    config = transformers.Phi3Config(
        vocab_size = 128, hidden_size = 256, intermediate_size = 256, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 1, max_position_embeddings = 64,
        tie_word_embeddings = False, pad_token_id = 0,
    )  # fmt: skip
    torch.manual_seed(0)
    return transformers.Phi3ForCausalLM(config).float()


def _trainer_case(rank, tmp):
    from datasets import Dataset
    from test_fsdp2_native_trainer_args_gloo import _install_wrapped_trainer_init
    from transformers import Trainer, TrainingArguments

    os.environ["UNSLOTH_MUON_8BIT_MIN_NUMEL"] = "0"
    os.environ["UNSLOTH_MUON_8BIT_SR"] = "0"
    native = _load_native()
    M = _load_muon()
    _install_wrapped_trainer_init()
    rows = [{"input_ids": list(range(5, 37)), "labels": list(range(5, 37))}] * 8
    args = TrainingArguments(
        output_dir = os.path.join(tmp, "out"), report_to = [], use_cpu = True, optim = "adamw_torch",
        max_steps = 3, learning_rate = 1e-3, per_device_train_batch_size = 1, lr_scheduler_type = "constant",
        save_strategy = "no", logging_steps = 1, seed = 0, data_seed = 0,
    )  # fmt: skip
    M.mark_muon(args, eight_bit = True)  # what UnslothTrainingArguments(optim = "muon_8bit") does
    trainer = Trainer(model = _model(), args = args, train_dataset = Dataset.from_list(rows))
    trainer.train()
    inner = native._inner_optimizer(trainer.optimizer)
    model = native._native_root(trainer.model)
    names = {id(p): n for n, p in model.named_parameters()}
    q8 = sorted(names[id(p)] for p, st in inner.state.items() if "momentum_q" in st)
    fused = sorted(names[i] for i in getattr(inner, "fused_blocks", {}) if i in names)
    return {
        "cls": type(inner).__name__,
        "native": native.is_native_fsdp2(trainer.model),
        "q8": q8,
        "fused": fused,
        "losses": [h["loss"] for h in trainer.state.log_history if "loss" in h],
    }


def _worker(rank, world, port, out, tmp):
    dist = _init(rank, world, port, timeout = 120)
    try:
        out.put((rank, _trainer_case(rank, tmp)))
    except BaseException as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def test_trainer_runs_muon_8bit_on_native_fsdp2(tmp_path):
    import queue

    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target = _worker, args = (r, 2, port, out, str(tmp_path))) for r in range(2)]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in procs:
            rank, r = out.get(timeout = 600)
            results[rank] = r
    except queue.Empty:
        pass
    finally:
        for p in procs:
            p.join(timeout = 60)
            if p.is_alive():
                p.kill()
    assert sorted(results) == [0, 1], f"ranks did not report: {results}"
    for rank, r in results.items():
        print("MUON_8BIT_FSDP2_TRAINER", rank, r)
        assert "crash" not in r, r["crash"]
        assert r["cls"] == "UnslothMuon" and r["native"], r
        assert len(r["losses"]) == 3 and all(l == l for l in r["losses"]), r
        assert {
            "model.layers.0.self_attn.qkv_proj.weight",
            "model.layers.0.mlp.gate_up_proj.weight",
        } <= set(r["q8"]), r
        assert {
            "model.layers.0.self_attn.qkv_proj.weight",
            "model.layers.0.mlp.gate_up_proj.weight",
        } <= set(r["fused"]), r
    assert results[0]["losses"] == results[1]["losses"]
