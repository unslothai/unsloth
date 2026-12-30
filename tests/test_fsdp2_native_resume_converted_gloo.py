# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest
import torch

if __import__("multiprocessing").parent_process() is not None or getattr(
    __import__("multiprocessing").current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import REPO, _load_native  # noqa: E402

transformers = pytest.importorskip("transformers")
# transformers 5 saves fused experts one by one; transformers 4 saves LLaVA under older names.
_V5 = int(transformers.__version__.split(".")[0]) >= 5
_MODEL_NAME, _SAVED_NAME, _LAYER_1 = (
    (
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "layers.1.mlp.experts",
    )
    if _V5
    else (
        "model.language_model.layers.0.mlp.up_proj.weight",
        "language_model.model.layers.0.mlp.up_proj.weight",
        "language_model.layers.1.mlp",
    )
)


def _llava(seed):
    from transformers import (
        CLIPVisionConfig,
        LlamaConfig,
        LlavaConfig,
        LlavaForConditionalGeneration,
    )

    sizes = dict(hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4)
    config = LlavaConfig(
        text_config = LlamaConfig(vocab_size = 128, num_key_value_heads = 2, **sizes),
        vision_config = CLIPVisionConfig(image_size = 28, patch_size = 14, **sizes),
        image_token_index = 1,
    )
    torch.manual_seed(seed)
    return LlavaForConditionalGeneration(config).float()


def _model(seed):
    if not _V5:
        return _llava(seed)
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 16,
        num_experts = 4,
        num_experts_per_tok = 2,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        tie_word_embeddings = False,
    )
    torch.manual_seed(seed)
    return Qwen3MoeForCausalLM(config).float()


def _saved_keys(directory):
    from safetensors import safe_open
    with safe_open(os.path.join(directory, "model.safetensors"), framework = "pt") as f:
        return set(f.keys())


def test_checkpoint_state_by_name_maps_converted_experts(tmp_path):
    native = _load_native()
    assert native.__file__.startswith(REPO), native.__file__
    model = _model(0)
    model.save_pretrained(tmp_path, state_dict = model.state_dict())
    keys = _saved_keys(tmp_path)
    assert _SAVED_NAME in keys
    assert _MODEL_NAME not in keys
    fresh = _model(1)
    mapped, _, is_adapter = native.checkpoint_state_by_name(fresh, str(tmp_path))
    assert not is_adapter
    want = dict(model.named_parameters())
    assert set(want) <= set(mapped)
    for name, param in want.items():
        assert torch.equal(mapped[name], param.detach()), name


def test_unconvertible_checkpoint_still_raises(tmp_path):
    native = _load_native()
    model = _model(0)
    state = {k: v for k, v in model.state_dict().items() if _LAYER_1 not in k}
    model.save_pretrained(tmp_path, state_dict = state)
    with pytest.raises(RuntimeError, match = "no saved tensor"):
        native.checkpoint_state_by_name(_model(1), str(tmp_path))


def _full_params(model):
    from torch.distributed.tensor import DTensor
    return {
        n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
        for n, p in model.named_parameters()
    }


def _step(model, opt, step, rank):
    g = torch.Generator().manual_seed(100 * step + rank)
    ids = torch.randint(3, 128, (2, 12), generator = g)
    loss = model(input_ids = ids, labels = ids.clone(), use_cache = False).loss
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none = True)
    return loss.item()


def _worker(rank, world, port, tmp, out):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        UNSLOTH_FSDP2 = "1",
    )
    import torch.distributed as dist

    dist.init_process_group("gloo", rank = rank, world_size = world)
    try:
        native = _load_native()
        cfg = native.FSDP2Config(param_dtype = torch.float32)
        model = native.shard_model(_model(0), cfg)
        opt = torch.optim.SGD(model.parameters(), lr = 1e-2)
        for step in (1, 2):
            _step(model, opt, step, rank)
        ckpt = os.path.join(tmp, "ckpt")
        state = native.native_full_state_dict(model)
        if rank == 0:
            os.makedirs(ckpt, exist_ok = True)
            model.save_pretrained(ckpt, state_dict = state, safe_serialization = True)
        dist.barrier()
        want = _full_params(model)
        resumed = native.shard_model(_model(1), cfg)
        error = None
        try:
            native.native_load_model_checkpoint(resumed, ckpt)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
        got = _full_params(resumed)
        diff = max((got[n] - want[n]).abs().max().item() for n in want)
        out.put(
            (
                rank,
                {
                    "error": error,
                    "diff": diff,
                    "converted": _SAVED_NAME in _saved_keys(ckpt),
                },
            )
        )
    except Exception as exc:
        import traceback
        out.put(
            (
                rank,
                {"error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}", "diff": None},
            )
        )
    finally:
        dist.destroy_process_group()


def test_native_fsdp2_resume_of_a_converted_full_checkpoint(tmp_path):
    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = free_port()
    procs = [ctx.Process(target = _worker, args = (r, 2, port, str(tmp_path), out)) for r in range(2)]
    for p in procs:
        p.start()
    results = dict(out.get(timeout = 600) for _ in procs)
    for p in procs:
        p.join(timeout = 60)
    for rank, r in results.items():
        print("CONVERTED_RESUME", rank, r)
        assert r["error"] is None, (rank, r)
        assert r["converted"], (rank, r)
        assert r["diff"] == 0.0, (rank, r)
