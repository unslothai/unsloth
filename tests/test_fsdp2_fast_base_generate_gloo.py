# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FastBaseModel generate() under Accelerate / HF Trainer FSDP2 gathers all units and selects a growing cache."""

import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch

import unsloth.models.vision as vision

if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
    pytest.skip(reason = "this torch build has no gloo backend", allow_module_level = True)

_REPO_ROOT = Path(__file__).resolve().parents[1]

_WORKER = textwrap.dedent(
    r"""
    import datetime, json, os, sys, types
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["UNSLOTH_NO_LOCAL_GPU"] = "1"
    os.environ["UNSLOTH_ALLOW_CPU"] = "1"
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

    rank, store_file, out_path, repo_root = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    sys.path.insert(0, repo_root)

    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    dist.init_process_group(
        "gloo",
        init_method = f"file://{store_file}",
        rank = rank,
        world_size = 2,
        timeout = datetime.timedelta(seconds = 60),
    )

    import unsloth  # noqa: F401
    import transformers

    name = "Gemma4" if hasattr(transformers, "Gemma4Config") else "Gemma3"  # transformers 4.x

    # get_peft_model() refuses a Trainer that from_pretrained() did not patch.
    def _fast_inner_training_loop(*args, **kwargs):
        pass

    transformers.Trainer._inner_training_loop = _fast_inner_training_loop

    from unsloth.models.vision import (
        FastBaseModel,
        _generate_restoring_training_mode,
        unsloth_base_fast_generate,
    )
    from unsloth.models import fsdp2 as f2

    try:
        from torch.distributed.fsdp import fully_shard
    except ImportError:
        from torch.distributed._composable.fsdp import fully_shard
    from torch.distributed.device_mesh import init_device_mesh

    torch.manual_seed(0)
    cfg = getattr(transformers, name + "Config")(
        text_config = dict(
            hidden_size = 64,
            intermediate_size = 128,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 16,
            global_head_dim = 16,
            num_global_key_value_heads = 2,
            vocab_size = 128,
            sliding_window = 16,
            layer_types = ["sliding_attention", "full_attention"],
            num_kv_shared_layers = 0,
            hidden_size_per_layer_input = 16,
            vocab_size_per_layer_input = 128,
            pad_token_id = 0,
            eos_token_id = 1,
        ),
        vision_config = dict(
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            image_size = 28,
            patch_size = 14,
        ),
    )
    base = getattr(transformers, name + "ForConditionalGeneration")(cfg)
    base.max_seq_length = 64
    base._old_generate = base.generate
    base.generate = types.MethodType(
        _generate_restoring_training_mode(unsloth_base_fast_generate), base
    )
    peft_model = FastBaseModel.get_peft_model(
        base,
        r = 4,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
        finetune_vision_layers = False,
        finetune_language_layers = True,
        use_gradient_checkpointing = "unsloth",
        random_state = 3407,
    )

    ids = torch.tensor([[2, 3, 4, 5]], dtype = torch.long)
    mask = torch.ones_like(ids)
    max_new = 2 if rank == 0 else 6
    ref_out = peft_model.generate(
        input_ids = ids,
        attention_mask = mask,
        max_new_tokens = max_new,
        min_new_tokens = max_new,
        do_sample = False,
        pad_token_id = 0,
    ).clone()

    mesh = init_device_mesh("cpu", (2,))
    for layer in peft_model.base_model.model.model.language_model.layers:
        fully_shard(layer, mesh = mesh)
    fully_shard(peft_model, mesh = mesh)
    accel_stub = types.SimpleNamespace(
        device = torch.device("cpu"),
        state = types.SimpleNamespace(
            fsdp_plugin = types.SimpleNamespace(reshard_after_forward = True)
        ),
    )
    f2.after_fsdp2_wrap(accel_stub, peft_model)

    result = {"rank": rank}
    try:
        # GRPO generates before any training forward and without explicit synced_gpus.
        out = peft_model.generate(
            input_ids = ids,
            attention_mask = mask,
            max_new_tokens = max_new,
            min_new_tokens = max_new,
            do_sample = False,
            pad_token_id = 0,
        )
        result["generate"] = "ok"
        result["exact_match"] = bool(torch.equal(out, ref_out))
        result["after_dtensor"] = all(isinstance(p, DTensor) for p in peft_model.parameters())
    except Exception as exc:
        result["generate"] = f"{type(exc).__name__}: {str(exc)[:200]}"

    full = lambda: not any(isinstance(p, DTensor) for p in peft_model.parameters())
    with f2.fsdp2_full_params_for_generate(peft_model) as outer:
        with f2.fsdp2_full_params_for_generate(base.model) as inner:
            pass
        result["nested"] = [outer, inner, full()]
    result["nested_resharded"] = not full()

    dist.barrier()
    try:
        peft_model.train()
        train_ids = torch.tensor([[2, 3, 4, 5, 6, 7]], dtype = torch.long)
        train_mask = torch.ones_like(train_ids)
        loss = peft_model(
            input_ids = train_ids, attention_mask = train_mask, labels = train_ids
        ).loss
        loss.backward()
        result["train_backward"] = "ok"
        result["has_grad"] = any(
            p.grad is not None for p in peft_model.parameters() if p.requires_grad
        )
    except Exception as exc:
        result["train_backward"] = f"{type(exc).__name__}: {str(exc)[:200]}"

    with open(f"{out_path}.{rank}", "w") as fh:
        json.dump(result, fh)
    dist.destroy_process_group()
    """
)


def test_auto_synced_gpus_forces_dynamic_cache_on_fsdp_multi_rank(monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM
    import transformers.generation.utils as gen_utils

    config = LlamaConfig(
        num_hidden_layers = 2,
        hidden_size = 32,
        intermediate_size = 64,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        vocab_size = 64,
    )
    model = LlamaForCausalLM(config).eval()
    model._old_generate = model.generate
    model.generate = types.MethodType(vision.unsloth_base_fast_generate, model)

    seen = {}

    def spy(*args, **kw):
        seen.update(kw)
        return kw["input_ids"]

    model._old_generate = spy
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group = None: 2)
    monkeypatch.setattr(gen_utils, "is_fsdp_managed_module", lambda m: m is model, raising = False)

    ids = torch.randint(3, 64, (1, 8), generator = torch.Generator().manual_seed(0))
    model.generate(input_ids = ids, max_new_tokens = 2, do_sample = False)
    assert seen["cache_implementation"] == "dynamic"

    seen.clear()
    model.generate(input_ids = ids, max_new_tokens = 2, do_sample = False, synced_gpus = False)
    assert seen["cache_implementation"] == "static"


@pytest.mark.parametrize("shared_kv", [0, 2])
def test_fast_base_model_fsdp2_generate_and_train_backward(tmp_path, shared_kv):
    worker = _WORKER
    if shared_kv:  # as Gemma 4 E2B: the last layers read the keys and values of earlier ones
        import transformers
        if not hasattr(transformers, "Gemma4Config"):
            pytest.skip("this transformers has no Gemma 4")
        for old, new in (
            ("num_hidden_layers = 2", "num_hidden_layers = 4"),
            ('"full_attention"]', '"full_attention"] * 2'),
            ("num_kv_shared_layers = 0", f"num_kv_shared_layers = {shared_kv}"),
        ):
            assert worker.count(old) == 1
            worker = worker.replace(old, new)
    script = tmp_path / "worker.py"
    script.write_text(worker)
    store = tmp_path / "store"
    out = tmp_path / "res"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1")
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(rank), str(store), str(out), str(_REPO_ROOT)],
            env = env,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
        )
        for rank in range(2)
    ]
    logs = []
    for proc in procs:
        try:
            logs.append(proc.communicate(timeout = 300)[0])
        except subprocess.TimeoutExpired:
            for p in procs:
                p.kill()
            pytest.fail("FSDP2 FastBaseModel generate() hung across uneven rollout lengths")
    for rank in range(2):
        path = Path(f"{out}.{rank}")
        assert path.exists(), f"rank {rank} produced no output:\n{logs[rank][-3000:]}"
        r = json.loads(path.read_text())
        assert r["generate"] == "ok", r
        assert r["exact_match"] is True, r
        assert r["after_dtensor"] is True, r
        assert r["nested"] == [True, False, True] and r["nested_resharded"] is True, r
        assert r["train_backward"] == "ok" and r["has_grad"] is True, r
