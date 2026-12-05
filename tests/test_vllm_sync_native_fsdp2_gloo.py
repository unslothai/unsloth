# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""vLLM weight sync from a native FSDP2 model (UNSLOTH_FSDP2=1): whole merged tensors, on CPU gloo.

Native FSDP2 leaves trainer.is_fsdp_enabled False (and TRL's `_dist.is_fsdp`), so TRL's own gather never
runs and Unsloth's sync must gather each DTensor itself. When the model fits a GPU, the frozen base stays
replicated (plain tensors) beside sharded LoRA weights, and merging the two raised "mixed torch.Tensor and
DTensor"; a sharded base streamed DTensors to the vLLM server."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import datetime  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))

CASES = (("sharded_frozen", "0"), ("replicated_frozen", "1"))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _peft_model(peft = True):
    import transformers

    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).float()
    if not peft:
        return model
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        model, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"])
    )
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(0, 0.05, generator = g)
    return model


def _shard(native, model, world):
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (world,))
    cfg = native.FSDP2Config(param_dtype = torch.float32, device = "cpu", mesh = mesh)
    return native.shard_model(model, cfg)


def _compare(streamed, expected):
    from torch.distributed.tensor import DTensor
    return dict(
        n = len(streamed),
        dtensors = sum(isinstance(t, DTensor) for _, t in streamed),
        names = [n for n, _ in streamed] == list(expected),
        mismatched = sum(
            not isinstance(t, DTensor)
            and (t.shape != expected[n].shape or not torch.allclose(t, expected[n], atol = 1e-6))
            for n, t in streamed
            if n in expected
        ),
    )


def _cases(rank, world):
    from unsloth_models_loader import load_models_module

    R = load_models_module(
        "rl_replacements"
    )  # first: it sets the package spec unsloth_zoo looks up
    native = load_models_module("fsdp2_native")
    out = {"file": R.__file__}
    expected = {n: t.clone() for n, t, _ in R._unsloth_vllm_iter_peft_merged(_peft_model())}
    expected_dense = {n: p.detach().clone() for n, p in _peft_model(peft = False).named_parameters()}
    for case, replicate in CASES:
        os.environ["UNSLOTH_FSDP2_REPLICATE_FROZEN"] = replicate
        try:
            model = _shard(native, _peft_model(), world)
            # The out-of-place merge every TRL >= 0.28 sync (server and colocate) and AsyncGRPO stream.
            streamed = [(n, t) for n, t, _ in R._unsloth_vllm_iter_peft_merged(model)]
            out[case] = _compare(streamed, expected)
            # TRL < 0.28 server sync: only the main process sends, the others gather with it.
            sent = []
            trainer = types.SimpleNamespace(
                model = model,
                vllm_mode = "server",
                accelerator = types.SimpleNamespace(is_main_process = rank == 0),
                vllm_client = types.SimpleNamespace(
                    _start_weight_update = lambda: None,
                    update_named_param = lambda name, tensor: sent.append((name, tensor)),
                    reset_prefix_cache = lambda: None,
                ),
            )
            R._unsloth_vllm_sync_peft_merged(trainer)
            out[case + "_legacy_server"] = _compare(sent, expected) if rank == 0 else len(sent)
            out[case + "_trl_merge_lora"] = _compare(list(_trl_walk(R, model)), expected)
        except Exception as exc:
            out[case] = {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}"}
    os.environ.pop("UNSLOTH_FSDP2_REPLICATE_FROZEN", None)
    try:
        # Full fine-tuning: TRL's own walk (not FSDP to TRL) yields the parameters as they are.
        model = _shard(native, _peft_model(peft = False), world)

        class Generation:
            def _iter_named_params(self):
                for name, p in self.model.named_parameters():
                    yield name, p.data

        R._unsloth_vllm_patch_iter_named_params(Generation)
        gen = Generation()
        gen.model = model
        gen.accelerator = types.SimpleNamespace(state = types.SimpleNamespace(fsdp_plugin = None))
        out["full_ft_server"] = _compare(list(gen._iter_named_params()), expected_dense)
    except Exception as exc:
        out["full_ft_server"] = {
            "crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}"
        }
    try:
        # AsyncGRPO keeps TRL's own walk (it gathers DTensors on every rank) instead of Unsloth's checkpoint-name
        # stream, whose weight manifest is built on the main process alone.
        model = _shard(native, _peft_model(), world)
        sync = _rl_function("_async_grpo_gguf_merged_sync")
        reverter = R._unsloth_vllm_checkpoint_reverter
        R._unsloth_vllm_checkpoint_reverter = lambda model: (lambda pairs: pairs)
        try:
            trainer = types.SimpleNamespace(
                _lora_sync = False,
                weight_transfer = None,
                accelerator = types.SimpleNamespace(state = None, device = torch.device("cpu")),
            )
            sync(trainer, model)
        finally:
            R._unsloth_vllm_checkpoint_reverter = reverter
        out["async_grpo_keeps_trl_stream"] = "_streaming_iter" not in vars(trainer)
    except Exception as exc:
        out["async_grpo_keeps_trl_stream"] = f"crash: {type(exc).__name__}: {exc}"
    return out


def _trl_walk(R, model):
    # TRL >= 1.19's PEFT walk (quantized bases, UNSLOTH_VLLM_INPLACE_MERGE=1) with its out-of-place _merge_lora.
    from peft.tuners.lora import LoraLayer

    def _merge_lora(module, weight):
        merged = weight
        for adapter in module.active_adapters:
            merged = merged + module.get_delta_weight(adapter)
        return merged.to(weight.dtype)

    trl = types.ModuleType("trl_vllm_generation")
    trl._merge_lora = _merge_lora
    assert R._unsloth_vllm_patch_trl_merge_lora(trl)
    lora = {m.get_base_layer().weight: m for m in model.modules() if isinstance(m, LoraLayer)}
    for name, p in model.named_parameters():
        if "lora_" in name:
            continue
        name = name.removeprefix("base_model.model.").replace(".base_layer", "")
        weight = trl._merge_lora(lora[p], p.data) if p in lora else p.data
        yield name, R._unsloth_vllm_full_tensor(weight)


def _rl_function(name):
    import ast

    path = os.path.join(REPO, "unsloth", "models", "rl.py")
    ns = {"torch": torch, "__name__": "unsloth.models.rl", "__package__": "unsloth.models"}
    for node in ast.parse(open(path, encoding = "utf-8").read()).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            exec(compile(ast.Module([node], []), path, "exec"), ns)
    return ns[name]


def _worker(rank, world, port, queue):
    # unsloth_zoo imports on this GPU-less rank through its CPU fallback; the test session's device masks
    # (HIP_VISIBLE_DEVICES = "") would read as a ROCm host.
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "UNSLOTH_DISABLE_CPU_FALLBACK"):
        os.environ.pop(name, None)
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
        UNSLOTH_FSDP2 = "1",
    )
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        try:
            res = _cases(rank, world)
        except Exception:
            res = {"fatal": traceback.format_exc()}
        queue.put((rank, res))
    finally:
        dist.destroy_process_group()


def test_native_fsdp2_sync_streams_whole_merged_tensors():
    pytest.importorskip("peft")
    import inspect

    from torch.distributed.fsdp import fully_shard

    if "ignored_params" not in inspect.signature(fully_shard).parameters:
        pytest.skip(
            reason = "fully_shard has no ignored_params (torch < 2.7): no replicated frozen base"
        )
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    mp.start_processes(
        _worker, args = (2, _free_port(), queue), nprocs = 2, join = True, start_method = "spawn"
    )
    results = {}
    while not queue.empty():
        rank, res = queue.get(timeout = 5)
        results[rank] = res
    assert sorted(results) == [0, 1], results
    for rank, res in results.items():
        print("NATIVE_FSDP2_VLLM_SYNC", rank, res)
        assert "fatal" not in res, res["fatal"]
        assert os.path.abspath(res["file"]).startswith(REPO), res["file"]
        for case, _ in CASES:
            r = res[case]
            assert "crash" not in r, (case, r["crash"])
            assert r == dict(n = 21, dtensors = 0, names = True, mismatched = 0), (case, r)
            trl_walk = res[case + "_trl_merge_lora"]
            assert trl_walk == dict(n = 21, dtensors = 0, names = True, mismatched = 0), (case, trl_walk)
            legacy = res[case + "_legacy_server"]
            if rank == 0:
                assert legacy == dict(n = 21, dtensors = 0, names = True, mismatched = 0), (case, legacy)
            else:
                assert legacy == 0, (case, legacy)
        full = res["full_ft_server"]
        assert "crash" not in full, full["crash"]
        assert full == dict(n = 21, dtensors = 0, names = True, mismatched = 0), full
        assert res["async_grpo_keeps_trl_stream"] is True, res["async_grpo_keeps_trl_stream"]
