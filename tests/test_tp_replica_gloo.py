# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import (  # noqa: E402
    _free_port,
    _import_checkout_unsloth,
    _qlora_model,
    _raised,
    _save_checkpoint,
    _train,
)
from test_tp_native_oracle import ARCHS, LLAMA, _batch, build, skip_unsupported  # noqa: E402


def _mesh(world, tp = None):
    from torch.distributed.device_mesh import init_device_mesh
    tp = tp or world
    return init_device_mesh("cpu", (world // tp, tp), mesh_dim_names = ("dp", "tp"))["tp"]


def _generate(model, prompt, **kwargs):
    kwargs.setdefault("max_new_tokens", 16)
    kwargs.setdefault("pad_token_id", 0)
    return model.generate(input_ids = prompt, **kwargs).tolist()


def _all_plain(model):
    from torch.distributed.tensor import DTensor
    return not any(isinstance(p, DTensor) for p in model.parameters())


def _case_generate(
    rank,
    world,
    tmp,
    arch,
    tp = None,
):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    from unsloth import FastLanguageModel
    from unsloth.models import tp_native, tp_replica

    repo, overrides = ARCHS[arch]
    model, ref = build(repo, overrides), build(repo, overrides)
    ids = _batch(model)
    tp_native.apply_tensor_parallel(model, _mesh(world, tp))
    _train(model, ids, 2, tp_native.tp_clip_grad_norm_)
    sharded = dict(model.named_parameters())
    with torch.no_grad():
        loss_before = float(model(input_ids = ids, labels = ids, use_cache = False).loss)
    ref.load_state_dict(tp_native.tp_full_state_dict(model))
    out = {}
    prompt = ids[:1, :5]
    FastLanguageModel.for_inference(model)
    FastLanguageModel.for_inference(ref)
    out["gathered_plain"] = _all_plain(model)
    with torch.no_grad():
        out["logits_err"] = float(
            (model(input_ids = ids).logits - ref(input_ids = ids).logits).abs().max()
        )
    out["greedy_tp"] = _generate(model, prompt, do_sample = False)
    out["greedy_ref"] = _generate(ref, prompt, do_sample = False)
    out["greedy_batch_tp"] = _generate(model, ids[:, :4], do_sample = False, max_new_tokens = 8)
    out["greedy_batch_ref"] = _generate(ref, ids[:, :4], do_sample = False, max_new_tokens = 8)
    torch.manual_seed(100 + rank)  # different on every rank: generate copies tp rank 0's RNG state
    out["sample_tp"] = _generate(model, prompt, do_sample = True, top_k = 0, temperature = 1.5)
    tp_rank0 = rank - rank % (tp or world)  # this tp group's first global rank
    torch.manual_seed(100 + tp_rank0)
    out["sample_ref"] = _generate(ref, prompt, do_sample = True, top_k = 0, temperature = 1.5)
    FastLanguageModel.for_training(model)
    out["restored"] = all(p is sharded[n] for n, p in model.named_parameters())
    out["is_tp"] = tp_native.is_tensor_parallel(model)
    with torch.no_grad():
        out["loss_err"] = abs(
            float(model(input_ids = ids, labels = ids, use_cache = False).loss) - loss_before
        )
    # A bare generate releases the replica it gathered when it returns.
    _generate(model, prompt, do_sample = False, max_new_tokens = 2)
    out["bare_generate_released"] = not tp_replica.replica_active(model)
    # for_inference keeps it; a forward that records gradients releases it before it runs.
    FastLanguageModel.for_inference(model)
    _generate(model, prompt, do_sample = False, max_new_tokens = 2)
    out["replica_after_generate"] = tp_replica.replica_active(model)
    model.train()
    loss = model(input_ids = ids, labels = ids, use_cache = False).loss
    loss.backward()
    out["released_by_forward"] = not tp_replica.replica_active(model)
    out["restored_2"] = all(p is sharded[n] for n, p in model.named_parameters())
    out["loss_err_2"] = abs(float(loss) - loss_before)
    out["dtensor_grads"] = all(
        p.grad is not None for n, p in model.named_parameters() if p.requires_grad
    )
    return out


def _case_qlora(rank, world, tmp, nested):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import bitsandbytes as bnb
    from unsloth.models import tp_native, tp_replica

    ref, model = _qlora_model(nested), _qlora_model(nested)
    ref_w = {
        n: (
            m.weight.data.reshape(-1).view(torch.uint8).clone(),
            bnb.functional.dequantize_4bit(m.weight.data, m.weight.quant_state),
        )
        for n, m in ref.named_modules()
        if type(m).__name__ == "Linear4bit"
    }
    tp_native.apply_tensor_parallel(model, _mesh(world))
    ids = _batch(ref)
    prompt = ids[:1, :5]
    with torch.no_grad():
        sharded_logits = model(input_ids = ids).logits
    tp_replica.gather_replica(model)
    codes_equal, deq_equal, shapes = True, True, True
    for n, m in model.named_modules():
        if type(m).__name__ != "Linear4bit":
            continue
        codes, deq = ref_w[n]
        got = m.weight.data.reshape(-1).view(torch.uint8)
        codes_equal &= torch.equal(got, codes)
        deq_equal &= torch.equal(
            bnb.functional.dequantize_4bit(m.weight.data, m.weight.quant_state), deq
        )
        shapes &= tuple(m.weight.quant_state.shape) == tuple(deq.shape)
        shapes &= m.weight.quant_state.nested == nested
    with torch.no_grad():
        logits = model(input_ids = ids).logits
        ref_logits = ref(input_ids = ids).logits
    out = {
        "codes_equal": codes_equal,
        "deq_equal": deq_equal,
        "shapes": shapes,
        "logits_err": float((logits - ref_logits).abs().max()),
        "sharded_logits_err": float((sharded_logits - ref_logits).abs().max()),
        "greedy_tp": _generate(model, prompt, do_sample = False),
        "greedy_ref": _generate(ref, prompt, do_sample = False),
    }
    tp_replica.release_replica(model)
    with torch.no_grad():
        out["released_logits_err"] = float(
            (model(input_ids = ids).logits - sharded_logits).abs().max()
        )
    return out


def _files(directory):
    out = {}
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            out[name] = open(path, "rb").read()
    return out


def _slow_rank0(
    obj,
    attr,
    seconds = 1.5,
):
    """Rank 0's writer sleeps, so a rank returning before the write would see no files."""
    import torch.distributed as dist

    original = getattr(obj, attr)
    if dist.get_rank() != 0:
        return

    def slow(*args, **kwargs):
        time.sleep(seconds)
        return original(*args, **kwargs)

    setattr(obj, attr, slow)


def _case_save(rank, world, tmp):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import torch.distributed as dist
    from transformers import AutoTokenizer
    from unsloth.models import tp_native, tp_replica
    from unsloth.save import patch_saving_functions

    model, ref = build(LLAMA), build(LLAMA)
    ids = _batch(model)
    tp_native.apply_tensor_parallel(model, _mesh(world))
    _train(model, ids, 2, tp_native.tp_clip_grad_norm_)
    ref.load_state_dict(tp_native.tp_full_state_dict(model))
    tokenizer = AutoTokenizer.from_pretrained(LLAMA)
    patch_saving_functions(model)
    patch_saving_functions(tokenizer)
    tokenizer.__dict__["_unsloth_tp_world_save"] = True  # what tp_env / apply_tensor_parallel mark
    out = {}
    tp_dir, ref_dir = os.path.join(tmp, "tp"), os.path.join(tmp, "ref")
    _slow_rank0(model, "original_model_save_pretrained")
    out["return"] = model.save_pretrained(tp_dir)
    out["files_on_return"] = os.path.isfile(os.path.join(tp_dir, "adapter_model.safetensors"))
    _slow_rank0(tokenizer, "original_save_pretrained")
    out["tok_return"] = tokenizer.save_pretrained(tp_dir)
    out["tok_files_on_return"] = os.path.isfile(os.path.join(tp_dir, "tokenizer_config.json"))
    out["still_sharded"] = not _all_plain(model) and not tp_replica.replica_active(model)
    if rank == 0:
        ref_tok = AutoTokenizer.from_pretrained(LLAMA)
        patch_saving_functions(ref)
        patch_saving_functions(ref_tok)
        ref.save_pretrained(ref_dir)
        ref_tok.save_pretrained(ref_dir)
    dist.barrier()
    out["files_tp"], out["files_ref"] = _files(tp_dir), _files(ref_dir)
    out["collective_return"] = tp_replica.tp_collective(
        model, "probe", lambda: {"written_by": dist.get_rank()}, "adapters"
    )

    def fail():
        raise ValueError("disk full")

    out["collective_error"] = _raised(
        lambda: tp_replica.tp_collective(model, "probe", fail, "adapters")
    )
    from peft import PeftModel

    base = build(LLAMA, lora = False)
    reloaded = PeftModel.from_pretrained(base, tp_dir, torch_device = "cpu")
    with torch.no_grad():
        out["reload_err"] = float(
            (reloaded(input_ids = ids).logits - ref(input_ids = ids).logits).abs().max()
        )
    return out


def _case_merged(rank, world, tmp, ckpt):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import unsloth_zoo.saving_utils as zoo_saving
    from unsloth.models import tp_native
    from unsloth.save import patch_saving_functions

    zoo_saving._active_merge_device = (
        lambda: "cpu"
    )  # the device spoof says cuda; these ranks have none
    zoo_saving.DEVICE_TYPE = "cpu"

    def load():
        torch.manual_seed(0)
        base = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype = torch.float32)
        torch.manual_seed(1)
        config = LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear", init_lora_weights = False)
        return get_peft_model(base, config)

    model, ref = load(), load()
    tp_native.apply_tensor_parallel(model, _mesh(world))
    tokenizer = AutoTokenizer.from_pretrained(LLAMA)
    patch_saving_functions(model)
    tp_dir, ref_dir = os.path.join(tmp, "merged_tp"), os.path.join(tmp, "merged_ref")
    out = {}
    out["error"] = _raised(
        lambda: model.save_pretrained_merged(tp_dir, tokenizer, save_method = "merged_16bit")
    )
    out["files_on_return"] = os.path.isdir(tp_dir) and any(
        f.endswith(".safetensors") for f in os.listdir(tp_dir)
    )
    out["still_sharded"] = not _all_plain(model)
    if rank == 0:
        patch_saving_functions(ref)
        out["ref_error"] = _raised(
            lambda: ref.save_pretrained_merged(ref_dir, tokenizer, save_method = "merged_16bit")
        )
    dist.barrier()

    def tensors(directory):
        state = {}
        for name in sorted(os.listdir(directory)):
            if name.endswith(".safetensors"):
                state.update(load_file(os.path.join(directory, name)))
        return state

    if out["error"] is None:
        out["tp"], out["ref"] = tensors(tp_dir), tensors(ref_dir)
    return out


def _case_refuse(rank, world, tmp):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    from unsloth import FastLanguageModel
    from unsloth.models import pp_native, tp_native, tp_replica

    model = build(LLAMA)
    tp_native.apply_tensor_parallel(model, _mesh(world))
    sharded = dict(model.named_parameters())
    real = tp_replica._free_bytes
    if rank == 1:
        tp_replica._free_bytes = lambda device: (1 << 10, "free on its GPU")
    out = {"for_inference": _raised(lambda: FastLanguageModel.for_inference(model))}
    out["generate"] = _raised(
        lambda: model.generate(input_ids = _batch(model)[:1, :4], max_new_tokens = 2)
    )
    tp_replica._free_bytes = real
    out["untouched"] = all(p is sharded[n] for n, p in model.named_parameters())
    out["replica"] = tp_replica.replica_active(model)
    pp = build(LLAMA)
    pp_native.apply_pipeline_parallel(pp, _mesh(world), n_microbatches = 2)
    out["pp_for_inference"] = _raised(lambda: FastLanguageModel.for_inference(pp))
    return out


def _tree(model):
    return [(n, type(m).__name__) for n, m in model.named_modules()]


def _case_destructive(rank, world, tmp):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    from unsloth import save
    from unsloth.models import tp_native, tp_replica

    model = build(LLAMA)
    ids = _batch(model)
    tp_native.apply_tensor_parallel(model, _mesh(world))
    before = _tree(model)
    with torch.no_grad():
        logits = model(input_ids = ids).logits
    out = {}
    for method in ("merged_4bit_forced", "merged_4bit"):
        out[method] = _raised(
            lambda: save.unsloth_save_model(
                model, None, os.path.join(tmp, f"m4_{rank}"), save_method = method
            )
        )
    out["tree_after_refusal"] = _tree(model) == before
    out["probe"] = _raised(
        lambda: tp_replica.tp_collective(model, "probe", lambda: model.merge_and_unload() and None)
    )
    out["tree_after_merge"] = _tree(model) == before
    out["merged_flags"] = [
        m.merged_adapters
        for m in model.modules()
        if hasattr(m, "merged_adapters") and m.merged_adapters
    ]
    with torch.no_grad():
        out["logits_err"] = float((model(input_ids = ids).logits - logits).abs().max())
    out["still_sharded"] = not _all_plain(model)
    return out


class _Processor:
    """ProcessorMixin is not a tokenizer, so Unsloth does not wrap its save_pretrained."""

    def __init__(self):
        self.writers = []

    def save_pretrained(self, directory, **kwargs):
        import torch.distributed as dist

        if dist.get_rank() == 0:
            time.sleep(1.5)
        self.writers.append(dist.get_rank())
        os.makedirs(directory, exist_ok = True)
        with open(os.path.join(directory, f"processor_config_{dist.get_rank()}.json"), "w") as f:
            f.write("{}")
        open(os.path.join(directory, "processor_config.json"), "w").write("{}")
        return [os.path.join(directory, "processor_config.json")]


def _case_processor(rank, world, tmp):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    from unsloth.models import tp_env, tp_native

    out = {}
    env_proc = _Processor()
    tp_env._mark_world_save((None, env_proc))
    model = build(LLAMA)
    kept = _Processor()
    model.base_model.model.__dict__["_saved_temp_tokenizer"] = kept
    tp_native.apply_tensor_parallel(model, _mesh(world))
    for label, proc in (("env", env_proc), ("kept", kept)):
        directory = os.path.join(tmp, label)
        out[f"{label}_return"] = proc.save_pretrained(directory)
        out[f"{label}_writers"] = list(proc.writers)
        out[f"{label}_written_on_return"] = os.path.isfile(
            os.path.join(directory, "processor_config.json")
        )
    return out


def _case_workspace(rank, world, tmp):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    from unsloth import save
    from unsloth.models import tp_native, tp_replica

    model = build(LLAMA)
    tp_native.apply_tensor_parallel(model, _mesh(world))
    sharded = dict(model.named_parameters())
    items = tp_replica._items(model, "all")
    workspace = 3 * max(tp_replica._bytes(p) for p, _ in items)  # tp_replica._workspace
    replica = sum(tp_replica._bytes(p) for p, _ in items)
    real = tp_replica._free_bytes
    out = {"workspace": workspace, "replica": replica}

    def export(directory):
        return _raised(lambda: save.unsloth_save_model(model, None, directory, save_method = "lora"))

    if rank == 1:  # the non-writer: room for less than one tensor's gather
        tp_replica._free_bytes = lambda device: (
            tp_replica._margin(workspace) + workspace // 2,
            "free on its GPU",
        )
    out["short"] = export(os.path.join(tmp, "short"))
    out["short_wrote"] = os.path.isdir(os.path.join(tmp, "short"))
    out["untouched"] = all(p is sharded[n] for n, p in model.named_parameters())
    if rank == 1:  # room for the workspace, not for a whole replica
        tp_replica._free_bytes = lambda device: (
            tp_replica._margin(workspace) + workspace,
            "free on its GPU",
        )
    out["enough"] = export(os.path.join(tmp, "enough"))
    tp_replica._free_bytes = real
    out["enough_wrote"] = os.path.isfile(os.path.join(tmp, "enough", "adapter_config.json"))
    return out


def _case_save_lora(rank, world, tmp):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import torch.distributed as dist
    from unsloth.models import tp_native, tp_replica
    from unsloth.models._utils import save_lora_adapter
    from unsloth.save import patch_saving_functions

    model, ref = build(LLAMA), build(LLAMA)
    ids = _batch(model)
    tp_native.apply_tensor_parallel(model, _mesh(world))
    _train(model, ids, 2, tp_native.tp_clip_grad_norm_)
    ref.load_state_dict(tp_native.tp_full_state_dict(model))
    patch_saving_functions(model)
    with torch.no_grad():
        model.generate(
            input_ids = ids[:, :4], max_new_tokens = 3, do_sample = False, use_cache = True, pad_token_id = 0
        )
    out = {}
    tp_dir, ref_dir = os.path.join(tmp, "tp"), os.path.join(tmp, "ref")
    _slow_rank0(model, "original_model_save_pretrained")
    try:
        save_lora_adapter(model, tp_dir)
        out["error"] = None
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    out["still_sharded"] = not _all_plain(model) and not tp_replica.replica_active(model)
    if rank == 0:
        patch_saving_functions(ref)
        save_lora_adapter(ref, ref_dir)
    dist.barrier()
    out["files_tp"] = _files(tp_dir) if out["error"] is None else {}
    out["files_ref"] = _files(ref_dir)
    return out


def _case_generate_lora_buckets(rank, world, tmp):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    from unsloth import FastLanguageModel
    from unsloth.models import tp_native, tp_replica

    repo, overrides = ARCHS["llama"]
    model = build(repo, overrides)
    ids = _batch(model)
    tp_native.apply_tensor_parallel(model, _mesh(world))
    _train(model, ids, 2, tp_native.tp_clip_grad_norm_)
    lora = {
        id(p): n for n, p in model.named_parameters() if "lora_" in n and tp_native._is_dtensor(p)
    }
    want = {n: p.full_tensor().clone() for n, p in model.named_parameters() if id(p) in lora}
    seen = {"single": 0, "many": 0}
    full, full_many = tp_native._full, tp_native._full_many

    def counted_full(tensor, *args, **kwargs):
        seen["single"] += id(tensor) in lora
        return full(tensor, *args, **kwargs)

    def counted_many(entries):
        entries = list(entries)
        seen["many"] += sum(id(t) in lora for t, _, _ in entries)
        return full_many(entries)

    tp_native._full, tp_native._full_many = counted_full, counted_many
    out = {"sharded_lora": len(lora)}
    try:
        prompt = ids[:1, :5]
        _generate(model, prompt, do_sample = False, max_new_tokens = 2)
        out["generate"] = dict(seen)
        seen.update(single = 0, many = 0)
        FastLanguageModel.for_inference(model)
        out["for_inference"] = dict(seen)
        out["replica_exact"] = all(
            torch.equal(p, want[n]) for n, p in model.named_parameters() if n in want
        )
        FastLanguageModel.for_training(model)
    finally:
        tp_native._full, tp_native._full_many = full, full_many
    return out


def _case_kept(
    rank,
    world,
    tmp,
    tp = 2,
):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import copy

    from unsloth import FastLanguageModel
    from unsloth.models import _decode_graphs, _gc_train_scope, tp_native, tp_replica

    repo, overrides = ARCHS["llama"]
    model = build(repo, overrides)
    ids = _batch(model)
    tp_native.apply_tensor_parallel(model, _mesh(world, tp))
    sharded = {n: p for n, p in model.named_parameters() if tp_native._is_dtensor(p)}
    frozen = {n: p for n, p in sharded.items() if "lora_" not in n}
    base = next(iter(frozen.values()))
    adapter = next(p for n, p in sharded.items() if "lora_B" in n)
    real, seen, alone = tp_native._full, [], {id(p) for p in frozen.values()}

    def counted(tensor, *args, **kwargs):
        seen.append(id(tensor))
        return real(tensor, *args, **kwargs)

    tp_native._full = counted
    # A CPU has no peak to judge by: the last rank says that it cannot keep the weights after round 5.
    state, free = {"round": 0, "full": 1}, tp_replica._free_bytes
    # Rank 0 has no room for the LoRA weights in round 7: every rank gathers everything again.
    tp_replica._free_bytes = lambda device: (
        (
            1 << 20
            if rank == 0 and state["round"] == 7 and state.pop("full", 0)
            else free(device)[0]
        ),
        "",
    )
    tp_replica._keeps_whole = lambda replica, growth: (
        bool(replica.frozen) and growth == 1 and (rank != world - 1 or state["round"] != 5)
    )

    def write(round_):  # none of these raises the version of the shard
        if round_ == 2:
            adapter.data.mul_(2.0)
        elif round_ == 3:
            base.copy_(base * 1.5)
        elif round_ == 4:
            base._local_tensor.data.mul_(0.5)

    out = {"gathered": [], "same": [], "moved": [], "tokens": [], "versions": [], "left": []}
    root, before = tp_replica.tp_root(model), None
    for round_ in range(11):
        state["round"] = round_
        _train(model, ids, 1, tp_native.tp_clip_grad_norm_)
        with torch.no_grad():
            write(round_)
        want = {
            n: real(p, p, tp_native._param_layouts(root).get(id(p))).clone()
            for n, p in sharded.items()
        }
        adapter.requires_grad_(round_ != 2)  # as disable_adapter() leaves it
        seen.clear()
        FastLanguageModel.for_inference(model)
        with _decode_graphs.rl_generation():
            out["tokens"].append(
                _generate(
                    model,
                    ids[:1, :5],
                    do_sample = False,
                    max_new_tokens = 8 if round_ > 8 else 4,
                    min_new_tokens = 8 if round_ > 8 else 4,
                )
            )
        out["gathered"].append(any(i in alone for i in seen))
        whole = dict(model.named_parameters())
        out["same"].append(all(torch.equal(w, whole[n]) for n, w in want.items()))
        addresses = [p.data_ptr() for p in whole.values()]
        out["versions"].append(next(p._version for n, p in whole.items() if "lora_B" in n))
        out["moved"].append(addresses != before)
        before = addresses
        FastLanguageModel.for_training(model)
        adapter.requires_grad_(True)
        out["left"].append(bool(root.__dict__[tp_replica._SEEN].whole))
    out["copied"] = len(copy.deepcopy(root.__dict__[tp_replica._SEEN]).whole)
    with torch.no_grad():
        fresh = _generate(model, ids[:1, :5], do_sample = False, max_new_tokens = 8, min_new_tokens = 8)
    out["fresh"] = fresh == out["tokens"][-1]
    out["dropped"] = not root.__dict__[tp_replica._SEEN].whole

    class Trainer:
        def train(self):
            FastLanguageModel.for_inference(self.model)
            with _decode_graphs.rl_generation():
                _generate(self.model, ids[:1, :5], do_sample = False, max_new_tokens = 8)
            FastLanguageModel.for_training(self.model)
            return bool(root.__dict__[tp_replica._SEEN].whole)

    _gc_train_scope.patch_trainer_train_gc_scope(Trainer)
    trainer = Trainer()
    trainer.model = model
    out["ended"] = trainer.train(), tp_replica._SEEN not in root.__dict__
    return out


def _case_kept_quantized(rank, world, tmp, kind):
    if kind == "nf4":
        error = _import_checkout_unsloth()
        if error is not None:
            return {"skip": error}
        from unsloth.models import tp_native as tpn

        model = _qlora_model(False)
    elif kind == "fp8":
        from test_tp_fp8_export_gloo import _fp8_llama, _peft, _unsloth
        tpn, model = _unsloth(), _peft(_fp8_llama((64, 64)))
    else:
        from test_tp_packed4_gloo import _packed_llama, _peft, _unsloth
        tpn, model = _unsloth(), _peft(_packed_llama(kind))
    from unsloth.models import tp_replica

    ids = torch.arange(8).view(1, 8)
    tpn.apply_tensor_parallel(model, _mesh(world))
    tp_replica._keeps_whole = lambda replica, growth: True
    step = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))])
    out, before = {"reused": [], "same": [], "frozen": 0}, {}
    for round_ in range(4):
        step.step()
        if round_ == 3:  # only the scales change
            for module in model.modules():
                weight = module._parameters.get("weight")
                state = getattr(weight, "quant_state", None)
                scale = next((p for n, p in module._parameters.items() if "scale" in n), None)
                if state is not None or scale is not None:
                    (state.absmax if state is not None else tpn._local(scale)).data.add_(1)
                    break
        replica = tp_replica.gather_replica(model)
        whole = {k: new for k, (param, new) in replica.whole.items() if not param.requires_grad}
        out["reused"].append(all(before.get(k) is new for k, new in whole.items()))
        out["frozen"], before = len(whole), whole
        with torch.no_grad():
            kept = model(input_ids = ids).logits.clone()
        replica.rollout, replica.size = True, (1, 8)
        tp_replica.release_replica(model)
        out["cached"] = [
            n for n, m in model.named_modules() if "_unsloth_packed_state" in m.__dict__
        ]
        root = tp_replica.tp_root(model)
        seen = root.__dict__.pop(tp_replica._SEEN)
        tp_replica.gather_replica(model)
        with torch.no_grad():
            out["same"].append(torch.equal(kept, model(input_ids = ids).logits))
        tp_replica.release_replica(model)
        root.__dict__[tp_replica._SEEN] = seen
    return out


CASES = {
    "kept": _case_kept,
    "kept_quantized": _case_kept_quantized,
    "workspace": _case_workspace,
    "destructive": _case_destructive,
    "processor": _case_processor,
    "generate": _case_generate,
    "generate_lora_buckets": _case_generate_lora_buckets,
    "qlora": _case_qlora,
    "save": _case_save,
    "save_lora": _case_save_lora,
    "merged": _case_merged,
    "refuse": _case_refuse,
}


def _worker(rank, world, port, case, tmp, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        res = CASES[case](rank, world, tmp, **kwargs)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        if case == "merged":
            kwargs["ckpt"] = _save_checkpoint("llama", os.path.join(tmp, "ckpt"))
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        results = [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]
    if "skip" in results[0]:
        pytest.skip(f"import unsloth failed on this host: {results[0]['skip']}")
    return results


@pytest.mark.parametrize("arch", ["llama", "llama_bias", "qwen3", "phi3", "gemma2"])
def test_tp2_generate_on_replica_equals_one_process(arch):
    skip_unsupported(arch)
    for rank, res in enumerate(_spawn("generate", 2, arch = arch)):
        assert res["gathered_plain"], rank
        assert res["logits_err"] == 0.0, (rank, res["logits_err"])
        assert res["greedy_tp"] == res["greedy_ref"], (rank, res["greedy_tp"], res["greedy_ref"])
        assert res["greedy_batch_tp"] == res["greedy_batch_ref"], rank
        assert res["sample_tp"] == res["sample_ref"], (rank, res["sample_tp"], res["sample_ref"])
        assert res["restored"] and res["is_tp"] and res["loss_err"] == 0.0, res
        assert res["bare_generate_released"], res
        assert (
            res["replica_after_generate"] and res["released_by_forward"] and res["restored_2"]
        ), res
        assert res["loss_err_2"] == 0.0 and res["dtensor_grads"], res


def test_tp2_generate_gathers_lora_shards_in_buckets():
    for rank, res in enumerate(_spawn("generate_lora_buckets", 2)):
        n = res["sharded_lora"]
        assert n > 0, res
        for key in ("generate", "for_inference"):
            assert res[key] == {"single": 0, "many": n}, (rank, key, res)
        assert res["replica_exact"], (rank, res)


@pytest.mark.parametrize("world", [2, 4])
def test_rollouts_keep_the_whole_weights(world):
    """With four ranks each tensor parallel pair has its own weights, but one rank without room counts for all."""
    for rank, res in enumerate(_spawn("kept", world, tp = 2)):
        # 0 knows no training step, 3 and 4 have a changed weight, the last rank let go after 5, rank 0 is full in 7,
        # and the longer rows of 9 have not been trained on yet.
        gathers = {0, 1, 3, 4, 6, 7, 10}
        assert res["gathered"] == [r in gathers for r in range(11)], (rank, res)
        lets_go = {0, 9} | ({5} if rank == world - 1 else set())
        assert res["left"] == [r not in lets_go for r in range(11)], (rank, res)
        assert res["same"] == [True] * 11, (rank, res)
        assert [r for r in range(11) if not res["moved"][r]] == [2, 5, 8, 9], (rank, res)
        # The cast of a LoRA weight is cached by its version.
        assert all(res["versions"][r] > res["versions"][r - 1] for r in (2, 5, 8, 9)), (rank, res)
        assert res["fresh"] and res["dropped"] and not res["copied"], (rank, res)
        assert res["ended"] == (True, True), (rank, res)


@pytest.mark.parametrize("kind", ["nf4", "fp8", "mxfp4"])
def test_kept_quantized_weights_equal_a_fresh_gather(kind):
    if kind == "nf4":
        pytest.importorskip("bitsandbytes")
    for rank, res in enumerate(_spawn("kept_quantized", 2, kind = kind)):
        assert res["frozen"] and res["reused"] == [False, False, True, False], (rank, res)
        assert res["same"] == [True] * 4 and not res["cached"], (rank, res)


def test_a_refilled_adapter_renews_its_cast_without_an_optimizer_step():
    tp_replica = pytest.importorskip("unsloth.models.tp_replica")
    kernels = pytest.importorskip("unsloth.kernels.utils")
    A, B = (torch.nn.Parameter(torch.randn(4, 4)) for _ in range(2))
    steps, address = kernels._OPTIMIZER_STEPS, A.data_ptr()
    with torch.no_grad():
        kernels._fast_lora_weights(A, B, torch.bfloat16)
        for mode in (torch.no_grad, torch.inference_mode):
            wanted = torch.randn(4, 4)
            with mode():
                assert tp_replica._refill(A, wanted) is A
                cast = kernels._fast_lora_weights(A, B, torch.bfloat16)[0]
            assert torch.equal(cast, wanted.to(torch.bfloat16))
    assert kernels._OPTIMIZER_STEPS == steps
    assert A.requires_grad and A.is_leaf and A.data_ptr() == address
    with torch.inference_mode():
        frozen = torch.zeros(4, 4)
    assert tp_replica._refill(frozen, wanted) is None  # it has no version: gathered anew


def _spoofed_card(monkeypatch, tp_replica, total, peak, used):
    from types import SimpleNamespace

    from unsloth.models import _utils

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (total - used, total))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: used)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device = None: peak)
    monkeypatch.setattr(_utils, "usable_cuda_bytes", lambda device: total - used)
    monkeypatch.setattr(tp_replica, "_bytes", lambda param: 4 << 30)
    monkeypatch.setattr(tp_replica, "_prints", lambda params, device: [0])
    param = torch.nn.Parameter(torch.zeros(1), requires_grad = False)

    def rollout(root, size):
        replica = tp_replica._Replica("all", torch.device("cuda", 0))
        replica.size, replica.whole, replica.frozen = size, {id(param): (param, param)}, [param]
        return tp_replica._keep(root, replica)

    return rollout


def test_longer_rows_than_any_trained_need_their_own_room(monkeypatch):
    tp_replica = pytest.importorskip("unsloth.models.tp_replica")
    kernels = type(sys)("unsloth.kernels.utils")
    kernels._OPTIMIZER_STEPS = 0
    monkeypatch.setitem(sys.modules, "unsloth.kernels.utils", kernels)
    GiB = 1 << 30

    def run(total, sizes):
        rollout = _spoofed_card(monkeypatch, tp_replica, total * GiB, 10 * GiB, 5 * GiB)
        root, kept = torch.nn.Module(), []
        for size in sizes:
            kept.append(rollout(root, size))
            kernels._OPTIMIZER_STEPS += 1
        return kept

    # Peak 10, whole weights 4, margin 2.4: 24 GiB have room for the same rows, not for twice their length or number.
    same, longer, more = (4, 100), (4, 200), (8, 100)
    assert run(24, [same, same, (4, 90), same]) == [False, True, True, True]
    assert run(24, [same, same, longer, longer]) == [False, True, False, True]
    assert run(24, [same, same, more, more]) == [False, True, False, True]
    assert run(24, [same, same, (4, 110)]) == [False, True, True]
    assert run(80, [same, same, longer]) == [False, True, True]
    assert run(15, [same, same, same]) == [False, False, False]
    # Rows of an evaluation were generated, not trained on.
    rollout = _spoofed_card(monkeypatch, tp_replica, 24 * GiB, 10 * GiB, 5 * GiB)
    root = torch.nn.Module()
    kept = [rollout(root, same)]
    kernels._OPTIMIZER_STEPS += 1
    kept += [rollout(root, longer), rollout(root, longer)]
    assert kept == [False, False, False]


def test_tp2_x_dp2_generate_per_tp_group():
    results = _spawn("generate", 4, arch = "llama", tp = 2)
    for rank, res in enumerate(results):
        assert res["logits_err"] == 0.0 and res["greedy_tp"] == res["greedy_ref"], rank
        assert res["sample_tp"] == res["sample_ref"], rank
        assert res["restored"] and res["restored_2"] and res["loss_err_2"] == 0.0, res
    assert results[0]["sample_tp"] == results[1]["sample_tp"] != results[2]["sample_tp"]
    assert results[2]["sample_tp"] == results[3]["sample_tp"]


def test_env_reload_of_an_adapter_directory_loads_in_full(tmp_path):
    import importlib.util

    # Loaded by path to avoid `import unsloth` in the pytest process.
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "unsloth",
        "models",
        "tp_env.py",
    )
    spec = importlib.util.spec_from_file_location("unsloth.models.tp_env", path)
    tp_env = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp_env)

    adapter, base = tmp_path / "lora_model", tmp_path / "base"
    adapter.mkdir()
    base.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (base / "config.json").write_text("{}")
    assert tp_env._is_adapter({"model_name": str(adapter)})
    assert not tp_env._is_adapter({"model_name": str(base)})
    assert not tp_env._is_adapter({"model_name": None})
    out = tp_env._mark_world_save((object(), type("Tok", (), {})()))
    assert out[1].__dict__.get("_unsloth_tp_world_save") is True


@pytest.mark.parametrize("nested", [False, True])
def test_tp2_qlora_replica_is_the_one_process_weight(nested):
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        pytest.skip("bitsandbytes not installed")
    for rank, res in enumerate(_spawn("qlora", 2, nested = nested)):
        assert res["codes_equal"] and res["deq_equal"] and res["shapes"], (rank, res)
        assert res["logits_err"] <= 1e-5, (rank, res["logits_err"], res["sharded_logits_err"])
        assert res["greedy_tp"] == res["greedy_ref"], (rank, res)
        assert res["released_logits_err"] == 0.0, res


def test_tp2_adapter_and_tokenizer_saves_equal_one_process():
    results = _spawn("save", 2)
    for rank, res in enumerate(results):
        assert res["return"] is None, res["return"]
        assert res["files_on_return"] and res["tok_files_on_return"], (rank, res)
        assert res["still_sharded"], rank
        assert res["files_tp"].keys() == res["files_ref"].keys(), (
            sorted(res["files_tp"]),
            sorted(res["files_ref"]),
        )
        for name in res["files_ref"]:
            assert res["files_tp"][name] == res["files_ref"][name], name
        assert res["collective_return"] == {"written_by": 0}, (rank, res["collective_return"])
        assert res["collective_error"] and "disk full" in res["collective_error"], res
        assert res["reload_err"] == 0.0, res["reload_err"]
    assert results[0]["tok_return"] == results[1]["tok_return"]
    assert "adapter_model.safetensors" in results[0]["files_ref"]


def test_tp2_save_lora_after_generate_equals_one_process():
    for rank, res in enumerate(_spawn("save_lora", 2)):
        assert res["error"] is None, (rank, res["error"])
        assert res["still_sharded"], rank
        assert "adapter_model.safetensors" in res["files_ref"]
        assert res["files_tp"].keys() == res["files_ref"].keys(), (
            sorted(res["files_tp"]),
            sorted(res["files_ref"]),
        )
        for name in res["files_ref"]:
            assert res["files_tp"][name] == res["files_ref"][name], name


def test_tp2_merged_save_equals_one_process():
    results = _spawn("merged", 2)
    ref = results[0]
    assert ref["ref_error"] is None, ref["ref_error"]
    for rank, res in enumerate(results):
        assert res["error"] is None, (rank, res["error"])
        assert res["files_on_return"] and res["still_sharded"], (rank, res)
    assert ref["tp"].keys() == ref["ref"].keys(), sorted(set(ref["tp"]) ^ set(ref["ref"]))
    for key, value in ref["ref"].items():
        assert ref["tp"][key].dtype == value.dtype, key
        assert torch.equal(ref["tp"][key], value), key


def test_tp2_replica_that_does_not_fit_is_refused_on_every_rank():
    for rank, res in enumerate(_spawn("refuse", 2)):
        for key in ("for_inference", "generate"):
            assert res[key] and "gathers a whole single-GPU replica" in res[key], (
                rank,
                key,
                res[key],
            )
            assert (
                "rank 1 needs" in res[key]
                and "MiB on its device" in res[key]
                and "has 0.0 MiB" in res[key]
            ), res[key]
        assert res["untouched"] and not res["replica"], res
        assert res["pp_for_inference"] and "pipeline parallel" in res["pp_for_inference"], res


def test_tp2_destructive_merges_are_refused_and_rank0_tree_is_kept():
    for rank, res in enumerate(_spawn("destructive", 2)):
        for method in ("merged_4bit_forced", "merged_4bit"):
            assert (
                res[method]
                and "merges the LoRA weights into the 4-bit base in place" in res[method]
            ), (
                rank,
                method,
                res[method],
            )
        assert res["tree_after_refusal"], rank
        assert res["probe"] is None, res["probe"]
        assert res["tree_after_merge"] and not res["merged_flags"], (rank, res["merged_flags"])
        assert res["logits_err"] == 0.0 and res["still_sharded"], res


def test_tp2_processor_saves_atomically_on_every_rank():
    for rank, res in enumerate(_spawn("processor", 2)):
        for label in ("env", "kept"):
            # Every rank writes its own private copy, and no rank waits for another.
            assert res[f"{label}_writers"] == [rank], (rank, label, res)
            assert res[f"{label}_written_on_return"], (rank, label)
            assert res[f"{label}_return"] and res[f"{label}_return"][0].endswith(
                "processor_config.json"
            ), res


def test_tp2_non_writer_without_gather_workspace_refuses_with_every_rank():
    results = _spawn("workspace", 2)
    for rank, res in enumerate(results):
        assert (
            res["replica"] > res["workspace"] // 3
        ), res  # the room given below is less than a replica
        assert (
            res["short"] and "rank 1 needs" in res["short"] and "gather workspace" in res["short"]
        ), (
            rank,
            res["short"],
        )
        assert not res["short_wrote"] and res["untouched"], (rank, res)
        assert res["enough"] is None, (rank, res["enough"])
    assert results[0]["enough_wrote"]
