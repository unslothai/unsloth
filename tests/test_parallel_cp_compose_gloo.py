# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os
import re

if os.environ.get("UNSLOTH_TEST_RANKS_ON_GPU") != "1" and (
    multiprocessing.parent_process() is not None
    or getattr(multiprocessing.current_process(), "_inheriting", False)
):
    from real_accelerator import hide_accelerators
    hide_accelerators()

import dataclasses  # noqa: E402
import importlib.metadata  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402
from unittest import mock  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import (  # noqa: E402
    _free_port,
    _import_checkout_unsloth,
    _save_checkpoint,
)

_ENV_KEYS = (
    "UNSLOTH_PARALLEL",
    "UNSLOTH_TP_SIZE",
    "UNSLOTH_PP_SIZE",
    "UNSLOTH_CP_SIZE",
    "UNSLOTH_CP_BACKEND",
    "UNSLOTH_EP_SIZE",
    "UNSLOTH_PP_MICROBATCHES",
    "UNSLOTH_PP_SCHEDULE",
    "UNSLOTH_FSDP2",
    "UNSLOTH_FSDP2_BACKEND",
    "ACCELERATE_USE_FSDP",
)
_ADAM_EPS = 1e-4
SEQ = 16
N_LAYERS = 4


def _shared_card_backend(device):
    """gloo takes CUDA tensors but not XPU ones."""
    import torch.distributed as dist

    override = os.environ.get("UNSLOTH_TEST_SHARED_GPU_BACKEND")
    if override:
        return override
    return "gloo" if device == "cuda" else dist.get_default_backend_for_device(device)


_LINEAR_HYBRID = dict(
    layer_types = ["linear_attention", "full_attention"],
    linear_num_key_heads = 2,
    linear_num_value_heads = 4,
    linear_key_head_dim = 8,
    linear_value_head_dim = 8,
    linear_conv_kernel_dim = 4,
)
_QWEN4 = dict(
    _LINEAR_HYBRID,
    moe_intermediate_size = 16,
    shared_expert_intermediate_size = 16,
    num_experts = 4,
    bos_token_id = 1,
    eos_token_id = 2,
    pad_token_id = 0,
    hc_count = 2,
    hc_lowrank = 4,
    indexer_budget = 8,
    indexer_compress_ratio = 4,
    indexer_head_dim = 8,
    indexer_kv_heads = 1,
    indexer_n_heads = 2,
    ple_layer_ids = [1],
    ple_embed_dim = 32,
    heads_per_ngram = 4,
    ngram_size = 3,
    ngram_vocab_size_base = 509,
    split_ngram_parts = 2,
    make_ngram_vocab_size_divisible_by = 8,
    ple_conv_kernel_size = 4,
    mtp_num_hidden_layers = 0,
)
# arch -> (transformers config / model class prefix, extra config kwargs)
_MOE_CONFIGS = {
    "mixtral": ("Mixtral", dict(intermediate_size = 32, num_local_experts = 4)),
    "qwen2_moe": (
        "Qwen2Moe",
        dict(
            intermediate_size = 32,
            moe_intermediate_size = 16,
            shared_expert_intermediate_size = 16,
            num_experts = 4,
            decoder_sparse_step = 1,
        ),
    ),
    "olmoe": ("Olmoe", dict(intermediate_size = 16, num_experts = 4)),
    "qwen3_5_moe": (
        "Qwen3_5MoeText:Qwen3_5Moe",
        dict(
            moe_intermediate_size = 16,
            shared_expert_intermediate_size = 16,
            num_experts = 4,
            **_LINEAR_HYBRID,
        ),
    ),
    "qwen3_next": (
        "Qwen3Next",
        dict(
            intermediate_size = 32,
            moe_intermediate_size = 16,
            shared_expert_intermediate_size = 16,
            num_experts = 4,
            decoder_sparse_step = 1,
            **_LINEAR_HYBRID,
        ),
    ),
    "phimoe": ("Phimoe", dict(intermediate_size = 16, num_local_experts = 4)),
    "gpt_oss": (
        "GptOss",
        dict(
            intermediate_size = 16,
            num_local_experts = 4,
            layer_types = ["sliding_attention", "full_attention"],
            sliding_window = 8,
        ),
    ),
    "qwen4_moe": ("Qwen4MoeText:Qwen4Moe", dict(_QWEN4, num_mtp_layers = 0)),
    "qwen4_exp": ("Qwen4ExpText:Qwen4Exp", _QWEN4),
}


def _checkpoint(tmp, arch = "llama"):
    from transformers import AutoTokenizer

    from test_tp_native_oracle import LLAMA, QWEN3, QWEN3_MOE, build

    if arch == "qwen3_5":
        import transformers

        tok = AutoTokenizer.from_pretrained(QWEN3)
        config = transformers.Qwen3_5TextConfig(
            vocab_size = len(tok),
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = N_LAYERS,
            layer_types = ["linear_attention", "full_attention"] * (N_LAYERS // 2),
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            linear_num_key_heads = 2,
            linear_num_value_heads = 4,
            linear_key_head_dim = 8,
            linear_value_head_dim = 8,
            linear_conv_kernel_dim = 4,
            attention_dropout = 0.0,
            tie_word_embeddings = False,
        )
        torch.manual_seed(0)
        model = transformers.Qwen3_5ForCausalLM(config)
        model.generation_config.pad_token_id = None
        path = os.path.join(tmp, "ckpt")
        model.save_pretrained(path, safe_serialization = True)
        tok.save_pretrained(path)
        return path
    if arch in _MOE_CONFIGS:
        import transformers

        tok = AutoTokenizer.from_pretrained(QWEN3)
        name, kwargs = _MOE_CONFIGS[arch]
        config_name, _, model_name = name.partition(":")
        if not hasattr(transformers, config_name + "Config"):
            pytest.skip(f"transformers {transformers.__version__} has no {config_name}Config")
        config = getattr(transformers, config_name + "Config")(
            vocab_size = len(tok),
            hidden_size = 32,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            num_experts_per_tok = 2,
            attention_dropout = 0.0,
            tie_word_embeddings = False,
            router_aux_loss_coef = 0.001,
            **kwargs,
        )
        config._attn_implementation = "eager"
        torch.manual_seed(0)
        model = getattr(transformers, (model_name or config_name) + "ForCausalLM")(config)
        with torch.no_grad():
            for pname, p in model.named_parameters():
                if pname.endswith("bias"):
                    p.normal_(0, 0.1)
        model.generation_config.pad_token_id = None
        path = os.path.join(tmp, "ckpt")
        model.save_pretrained(path, safe_serialization = True)
        tok.save_pretrained(path)
        return path
    if arch in ("qwen3_moe", "qwen3", "qwen3_moe_wide"):
        # qwen3_moe_wide: Triton grouped GEMM needs widths that are multiples of 16.
        repo = QWEN3 if arch == "qwen3" else QWEN3_MOE
        overrides = {"num_hidden_layers": 2}
        if arch == "qwen3_moe_wide":
            overrides.update(hidden_size = 32, moe_intermediate_size = 32)
        path = os.path.join(tmp, "ckpt")
        model = build(repo, overrides, lora = False)
        model.generation_config.pad_token_id = None
        model.save_pretrained(path, safe_serialization = True)
        AutoTokenizer.from_pretrained(repo).save_pretrained(path)
        return path
    if arch == "llama_wide":
        # GGUF blocks of 256, MXFP4 blocks of 32, fp8 multiples of 16.
        path = _save_checkpoint(
            "llama",
            os.path.join(tmp, "ckpt"),
            dict(
                num_hidden_layers = 2,
                hidden_size = 256,
                intermediate_size = 512,
                num_attention_heads = 4,
                num_key_value_heads = 4,
                head_dim = 64,
            ),
        )
        AutoTokenizer.from_pretrained(LLAMA).save_pretrained(path)
        return path
    path = _save_checkpoint("llama", os.path.join(tmp, "ckpt"), {"num_hidden_layers": N_LAYERS})
    AutoTokenizer.from_pretrained(LLAMA).save_pretrained(path)
    return path


# "pack" leaves a one-token tail that context parallel pads to the cp multiple.
_PACKED_DOCS = {
    "padfree": ([5, 7, 4], [3, 9, 4], [8, 2, 6], [4, 4, 8]),
    "pack": ([5, 7, 3], [3, 9, 3], [8, 2, 5], [6, 6, 3]),
}


def _packed_row(batch, kind, row):
    lengths = _PACKED_DOCS[kind][row % len(_PACKED_DOCS[kind])]
    n = sum(lengths)
    input_ids, labels = batch["input_ids"][:, :n], batch["labels"][:, :n].clone()
    starts = torch.tensor([0, *lengths[:-1]]).cumsum(0)
    labels[:, starts] = -100
    position_ids = torch.cat([torch.arange(k) for k in lengths])[None]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "position_ids": position_ids,
        "packed_seq_lengths": torch.tensor(lengths, dtype = torch.int32),
    }


# "short": one cp shard has no valid token; "odd": cp appends a token.
_PAD_LENGTHS = {"right": (16, 11, 7, 13, 9, 16, 12, 5), "short": (6, 8, 5, 3, 7, 2, 8, 4)}


def _padded_rows(batch, kind, rows):
    if kind == "odd":
        # No attention_mask: only the cp-appended token is padding.
        return {k: v[:, : SEQ - 1].contiguous() for k, v in batch.items() if k != "attention_mask"}
    lengths = torch.tensor([_PAD_LENGTHS[kind][r % len(_PAD_LENGTHS[kind])] for r in rows])
    keep = torch.arange(SEQ)[None] < lengths[:, None]
    batch["input_ids"] = batch["input_ids"].masked_fill(~keep, 0)
    batch["labels"] = batch["labels"].masked_fill(~keep, -100)
    batch["attention_mask"] = keep.long()
    return batch


def _packed_oracle(model, batch):
    lengths = batch["packed_seq_lengths"].tolist()
    batch = {k: v.to(next(model.parameters()).device) for k, v in batch.items()}
    ids = batch["input_ids"]
    was = model.training
    model.eval()
    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        full = model(
            input_ids = ids,
            position_ids = batch["position_ids"],
            packed_seq_lengths = batch["packed_seq_lengths"],
            use_cache = False,
        ).logits[0]
        worst, start = 0.0, 0
        for n in lengths:
            alone = model(input_ids = ids[:, start : start + n], use_cache = False).logits[0]
            worst = max(
                worst, float((full[start : start + n] - alone).abs().max() / alone.abs().max())
            )
            start += n
    model.train(was)
    return worst


def _full(t):
    from torch.distributed.tensor import DTensor
    return (t.full_tensor() if isinstance(t, DTensor) else t).detach().float().cpu().clone()


def _disable_use_cache(model):
    try:
        from unsloth_zoo.training_utils import disable_use_cache
    except ImportError:
        for module in model.modules():
            config = getattr(module, "config", None)
            if getattr(config, "use_cache", None):
                config.use_cache = False
        return
    disable_use_cache(model)


def _block_compile_on_cpu(model):
    """aot_eager stands in for inductor on CPU, so kernels are untested."""
    from unsloth.models import _block_compile as bc

    real_compile = torch.compile

    def compile_aot_eager(fn, **kwargs):
        kwargs.pop("options", None)
        kwargs["backend"] = "aot_eager"
        return real_compile(fn, **kwargs)

    available = torch.cuda.is_available
    bc.torch.cuda.is_available = lambda: True
    bc.torch.compile = compile_aot_eager
    try:
        return bc.patch_block_compile(model)
    finally:
        bc.torch.cuda.is_available = available
        bc.torch.compile = real_compile


def _install_unsloth_checkpoint(model, gc, stats):
    import contextlib

    import torch.utils.checkpoint as torch_checkpoint
    import transformers.modeling_utils as hf_modeling_utils
    import unsloth_zoo.gradient_checkpointing as G

    original_forward = G.UnslothCheckpointFunction.forward

    def counted_forward(ctx, run_function, preserve_rng_state, *args):
        stats["checkpoint_calls"] += 1
        return original_forward(ctx, run_function, preserve_rng_state, *args)

    G.UnslothCheckpointFunction.forward = staticmethod(counted_forward)
    if gc == "unsloth":
        os.environ["UNSLOTH_DISABLE_PINNED_MEMORY"] = "1"
        os.environ["UNSLOTH_DISABLE_DOUBLE_BUFFER"] = "1"
        G.patch_unsloth_smart_gradient_checkpointing(dtype = torch.float32)
        reentrant = True
    else:
        from unsloth.models import vision

        G.unpatch_unsloth_smart_gradient_checkpointing()

        class _Stream:
            def wait_event(self, event):
                pass

            def wait_stream(self, other):
                pass

        class _Event:
            def record(self, stream = None):
                pass

            def query(self):
                return True

        compute = _Stream()

        class CpuSeamOffloader(G.NonReentrantActivationOffloader):
            def _on_host(self, x):
                return x.numel() == 0  # torch's checkpoint sentinel

            def _streamable(self, x):
                return not G._is_compiling()

            def _new_stream(self, device_index):
                return _Stream()

            def _current_stream(self, device_index):
                return compute

            def _stream_ctx(self, stream):
                return contextlib.nullcontext()

            def _new_event(self):
                return _Event()

            def _record_stream(self, x, stream):
                pass

            def _host_copy(
                self,
                x,
                non_blocking = True,
            ):
                stats["offloaded"] += 1
                return x.detach().clone()

            def _device_copy(self, host, device):
                stats["restored"] += 1
                return host.clone()

            def _empty_on_device(self, host, device):
                return torch.empty_like(host)

        G._reserve_pinned = lambda nbytes: True
        G._release_pinned = lambda nbytes: None
        G.PINNED_MEMORY_AVAILABLE = True
        G._new_activation_offloader = lambda: CpuSeamOffloader()
        original = getattr(
            torch_checkpoint.checkpoint, "_unsloth_original", torch_checkpoint.checkpoint
        )
        vision._register_gc_offload_root(model, True)

        def _nonre_checkpoint(function, *args, **kwargs):
            stats["checkpoint_calls"] += 1
            kwargs["use_reentrant"] = False
            with vision._offload_activation_hooks(vision._gc_checkpoint_owner(function)):
                return original(function, *args, **kwargs)

        _nonre_checkpoint._unsloth_original = original
        _nonre_checkpoint._unsloth_offloads = True
        torch_checkpoint.checkpoint = _nonre_checkpoint
        hf_modeling_utils.checkpoint = _nonre_checkpoint
        reentrant = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": reentrant})
    model.enable_input_require_grads()


def _selected_moe_backend():
    try:
        from unsloth_zoo.temporary_patches import moe_utils
        return moe_utils.select_moe_backend()
    except Exception as e:
        return f"unknown: {e!r}"[:200]


def _count_moe_backend_calls():
    import collections

    calls = collections.Counter()
    try:
        from unsloth_zoo.temporary_patches import moe_utils
    except Exception:
        return calls
    modules = [moe_utils]
    try:
        cached = moe_utils._load_cached_moe_utils_module()
        if cached is not None and cached is not moe_utils:
            modules.append(cached)
    except Exception:
        pass
    try:
        from unsloth_zoo.temporary_patches import moe_utils_bnb4bit
        modules.append(moe_utils_bnb4bit)
    except Exception:
        pass

    def counted(name, fn):
        def wrapper(*a, **k):
            calls[name] += 1
            return fn(*a, **k)

        wrapper.__wrapped__ = fn
        return wrapper

    for module in modules:
        for name in (
            "forward_native_grouped_mm",
            "forward_triton_grouped_gemm",
            "forward_native_moe_loop",
            "forward_moe_backend_bnb4bit",
            "_triton_grouped_mm",
            "_manual_grouped_mm",
        ):
            if callable(getattr(module, name, None)):
                setattr(module, name, counted(name, getattr(module, name)))
    try:
        from unsloth.kernels.moe.grouped_gemm import interface
        interface.grouped_gemm = counted("unsloth grouped_gemm (Triton)", interface.grouped_gemm)
    except Exception:
        pass
    if hasattr(torch, "_grouped_mm"):
        torch._grouped_mm = counted("torch._grouped_mm", torch._grouped_mm)
    return calls


def _case_train(
    rank,
    world,
    tmp,
    ckpt,
    bs,
    cp = 1,
    steps = 2,
    ga = 2,
    sft_cp = True,
    keep = False,
    compile = False,
    arch = "llama",
    router_aux = False,
    attn = "sdpa",
    ungate = False,
    mode = "lora",
    trl_aux = False,
    aux_coef = None,
    zoo_compile = False,
    device = "cpu",
    bypass_pre = False,
    bypass_post = False,
    args_coef = "unset",
    probe_refusal = False,
    gc = "none",
    kept = 0,
    packed = None,
    eval_only = False,
    eval_no_grad = False,
    padding = None,
    hf_loss = False,
    dtype = "float32",
    optim = "adamw_torch",
    lr = 1e-2,
    weights_changed = False,
    fp32 = False,
    base = None,
    int8 = None,
):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import torch.distributed as dist
    import transformers
    import trl
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from unsloth import context_parallel as cpm
    from unsloth.models import pp_native, tp_env, tp_native
    from unsloth.models._utils import patch_gradient_accumulation_fix

    patch_gradient_accumulation_fix(transformers.Trainer)
    cpm.patch_sft_trainer()
    if device == "cpu":
        cpm.DEVICE_TYPE_TORCH = "cpu"
    else:
        if torch.get_device_module(device).device_count() < world:
            # One-GPU VM: ranks share the card; NCCL >= 2.32 needs NCCL_MULTI_RANK_GPU_ENABLE=1.
            os.environ["LOCAL_RANK"], os.environ["LOCAL_WORLD_SIZE"] = "0", "1"
            import torch.distributed as dist
            if world > 1 and not dist.is_initialized():
                dist.init_process_group(_shared_card_backend(device))
        torch.get_device_module(device).set_device(int(os.environ.get("LOCAL_RANK", "0")))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        # Math SDPA only: fused kernels differ in the last bits per head count.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.use_deterministic_algorithms(True, warn_only = True)
    if bypass_pre or bypass_post:
        from unsloth import parallel_capabilities
        if bypass_pre:
            parallel_capabilities._aux_loss_on = lambda *a, **k: False
        if bypass_post:
            cpm._refuse_router_aux_loss_after_init = lambda *a, **k: None
    if ungate:
        from unsloth import parallel_capabilities
        parallel_capabilities._gated = lambda query: False
    from unsloth.utils import attention_dispatch

    attention_dispatch.HAS_XFORMERS = False  # torch SDPA: flash / xformers take 16-bit
    attention_dispatch.HAS_FLASH_ATTENTION = False
    layout = tp_env.env_layout()

    def load(
        model_name,
        load_in_4bit = True,
        **kwargs,
    ):
        extra = {}
        if mode == "qlora":
            from transformers import BitsAndBytesConfig
            extra = dict(
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit = True,
                    bnb_4bit_quant_type = "nf4",
                    bnb_4bit_compute_dtype = torch.float32,
                ),
                device_map = {"": torch.get_device_module(device).current_device()},
            )
        return AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype = getattr(torch, dtype), attn_implementation = attn, **extra
        )

    def peft(model):
        torch.manual_seed(1)
        config = LoraConfig(
            r = 4,
            lora_alpha = 8,
            target_modules = "all-linear",
            init_lora_weights = False,
            lora_dropout = 0.0,
        )
        return get_peft_model(model, config)

    if zoo_compile:
        from unsloth_zoo.compiler import unsloth_compile_transformers
        unsloth_compile_transformers(model_type = arch)
    load = tp_env.tensor_parallel_env_load(load)
    peft = tp_env.tensor_parallel_env_peft(peft)
    model = load(ckpt, load_in_4bit = False)
    formats = base_calls = None
    if base is not None:
        import test_cp_low_precision_gloo as formats
        model = formats.convert_base(model, base)
    # transformers 4.x builds a KV cache, and block compile runs a layer handed one eager.
    _disable_use_cache(model)
    cpu_chunked_ce = False
    if eval_only:
        from unsloth_zoo.cpu.ops import patch_chunked_causal_lm_loss
        cpu_chunked_ce = patch_chunked_causal_lm_loss(model)
    gdn_calls = []
    if arch in ("qwen3_5", "qwen3_5_moe", "qwen3_next", "qwen4_moe", "qwen4_exp"):
        from test_ulysses_hybrid import _force_torch_kernels

        from unsloth.utils import ulysses_hybrid as gdn

        _force_torch_kernels(model)
        original_gdn = gdn.ulysses_gated_delta_forward

        def counted_gdn(*a, **k):
            gdn_calls.append(1)
            return original_gdn(*a, **k)

        gdn.ulysses_gated_delta_forward = counted_gdn
    gc_stats = {"checkpoint_calls": 0, "offloaded": 0, "restored": 0}
    if gc != "none":
        _install_unsloth_checkpoint(model, gc, gc_stats)
    if mode in ("lora", "qlora"):
        model = peft(model)
    else:
        model.train()
        if dtype == "bfloat16":
            model._unsloth_full_finetuning = True
    if formats is not None:
        base_calls = formats.attach_base(model, base)
    int8_ran = None
    if int8 is not None:
        from _int8_lora_ddp_worker import pend
        int8_ran = pend(model, rank, world, **int8)
    if kept:
        from unsloth.models._utils import _mark_checkpoint_skips
        _mark_checkpoint_skips(model, kept)
    count = device != "cpu" or os.environ.get("UNSLOTH_TEST_COUNT_MOE") == "1"
    moe_calls = _count_moe_backend_calls() if count else None
    if router_aux:
        model.config.output_router_logits = True
    if aux_coef is not None:
        # TRL < 1.6 has no SFTConfig.router_aux_loss_coef.
        for m in [model, *model.modules()]:
            config = getattr(m, "config", None)
            if config is not None and hasattr(config, "router_aux_loss_coef"):
                config.router_aux_loss_coef = aux_coef
            if "router_aux_loss_coef" in vars(m):
                m.router_aux_loss_coef = aux_coef
    compiled = _block_compile_on_cpu(model) if compile else []

    model_ranks = cp * (1 if layout is None else layout.tp * layout.pp)
    data_dp = world // model_ranks
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 1000, (steps * ga * bs * data_dp, SEQ), generator = g)
    import datasets

    data = datasets.Dataset.from_dict({"input_ids": ids.tolist(), "row": list(range(len(ids)))})
    rows_read = []  # parity needs the same rows on both sides

    def collate(rows):
        rows_read.append([int(r["row"]) for r in rows])
        input_ids = torch.tensor([r["input_ids"] for r in rows])
        batch = {"input_ids": input_ids, "labels": input_ids.clone()}
        batch["labels"][batch["labels"] % 5 == 0] = -100
        if eval_only:
            batch["attention_mask"] = torch.ones_like(input_ids)
        if packed:
            batch.update(_packed_row(batch, packed, int(rows[0]["row"])))
        if padding:
            batch = _padded_rows(batch, padding, [int(r["row"]) for r in rows])
        return batch

    class SequentialSFT(trl.SFTTrainer):
        def _get_train_sampler(self, *args, **kwargs):
            return torch.utils.data.SequentialSampler(self.train_dataset)

    if hf_loss:
        SequentialSFT.compute_loss = transformers.Trainer.compute_loss

    grads, query = {}, None

    class Grabber(transformers.TrainerCallback):
        def on_pre_optimizer_step(
            self,
            args,
            state,
            control,
            model = None,
            **kwargs,
        ):
            if grads:
                return
            target = trainer.model
            from unsloth.models import ep_native

            ep_mesh = ep_native._mesh(target)
            for name, p in target.named_parameters():
                if p.requires_grad and p.grad is not None:
                    if ep_mesh is not None and getattr(p, ep_native._EP, None) is not None:
                        # _gather_expert is collective.
                        grads[name] = _full(
                            ep_native._gather_expert(p, ep_mesh.get_group(), p.grad)
                        )
                    else:
                        grads[name] = _full(p.grad)

    args = trl.SFTConfig(
        output_dir = os.path.join(tmp, "out"),
        per_device_train_batch_size = bs,
        gradient_accumulation_steps = ga,
        max_steps = steps,
        learning_rate = lr,
        optim = optim,
        adam_epsilon = _ADAM_EPS,
        lr_scheduler_type = "constant",
        warmup_steps = 0,
        weight_decay = 0.0,
        max_grad_norm = 1.0,
        logging_steps = 1,
        save_strategy = "no",
        report_to = [],
        use_cpu = device == "cpu",
        seed = 0,
        dataloader_drop_last = True,
        remove_unused_columns = False,
        disable_tqdm = True,
        dataset_kwargs = {"skip_prepare_dataset": True},
        gradient_checkpointing = False,
        # The config fixes accelerate's precision when it is created.
        **({"bf16": False} if fp32 else {}),
    )
    if eval_only:
        args.loss_type = "nll"
    if packed:
        args.padding_free = True
    if device != "cpu" and torch.get_device_module(device).device_count() < world:
        args.ddp_backend = _shared_card_backend(device)
    if hasattr(args, "router_aux_loss_coef"):
        # TRL turns the MoE aux loss on unless this coefficient is 0.0.
        args.router_aux_loss_coef = aux_coef if (router_aux or trl_aux) else 0.0
        if args_coef != "unset":
            args.router_aux_loss_coef = args_coef
    if sft_cp:
        args.context_parallel_size = cp
        args.context_parallel_backend = "ulysses"
    if device != "cpu" or fp32:
        # bf16 = False alone still autocasts on a bf16 GPU; _unsloth_forced_float32 stops it.
        args.bf16 = args.fp16 = False
        model._unsloth_forced_float32 = True
    if packed:
        from unsloth import parallel_capabilities as caps

        # Query before the CPU route turns padding_free off inside the trainer's __init__.
        layout_now = types.SimpleNamespace(
            dp = 1, tp = 1, pp = 1, cp = cp, fsdp2 = False, cp_backend = "ulysses"
        )
        query = dataclasses.asdict(
            caps.query_from(layout_now, SequentialSFT, model, args, cp = cp, cp_backend = "ulysses")
        )
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    if probe_refusal:
        before = {n: (p.detach().clone(), p.device) for n, p in model.named_parameters()}

        def untouched():
            now = dict(model.named_parameters())
            return now.keys() == before.keys() and all(
                now[n].device == d and now[n].shape == t.shape and torch.equal(now[n].detach(), t)
                for n, (t, d) in before.items()
            )

        phase = "init"
        try:
            trainer = SequentialSFT(
                model = model,
                args = args,
                train_dataset = data,
                data_collator = collate,
                processing_class = tokenizer,
            )
            phase = "train"
            trainer.train()
        except Exception as e:
            return {
                "error": f"{type(e).__name__}: {e}",
                "phase": phase,
                "split": pp_native.pipeline_stage_of(model) is not None,
                "untouched": untouched(),
            }
        logs = [h for h in trainer.state.log_history if "loss" in h]
        stage = pp_native.pipeline_stage_of(trainer.model)
        return {
            "phase": None,
            "losses": [h["loss"] for h in logs],
            "stage": None if stage is None else int(stage.stage_index),
            "output_router_logits": bool(
                getattr(trainer.model.config, "output_router_logits", False)
            ),
        }
    trainer = SequentialSFT(
        model = model,
        args = args,
        train_dataset = data,
        data_collator = collate,
        processing_class = tokenizer,
        callbacks = [Grabber()],
    )
    if eval_only:
        trainer.args.per_device_eval_batch_size = bs
        eval_aux_calls = []
        original_eval_stats = pp_native._router_statistics

        def counted_eval_stats(*a, **k):
            eval_aux_calls.append(1)
            return original_eval_stats(*a, **k)

        pp_native._router_statistics = counted_eval_stats
        with torch.no_grad() if eval_no_grad else torch.enable_grad():
            metrics = trainer.evaluate(eval_dataset = data)
        stage = pp_native.pipeline_stage_of(trainer.model)
        manager = getattr(trainer, "_context_parallel_manager", None)
        return {
            "eval_loss": metrics["eval_loss"],
            "mixed_precision": trainer.accelerator.mixed_precision,
            "cp_aux_calls": len(eval_aux_calls),
            "router_aux_scale": getattr(manager, "router_aux_scale", None),
            "rows_read": rows_read,
            "stage": None if stage is None else int(stage.stage_index),
            "cpu_compute_loss": bool(getattr(type(trainer).compute_loss, "_unsloth_cpu", False)),
            "cpu_chunked_ce": cpu_chunked_ce,
        }
    if device != "cpu":
        assert trainer.accelerator.mixed_precision == "no", trainer.accelerator.mixed_precision
    manager = getattr(trainer, "_context_parallel_manager", None)
    seen_lengths, ulysses_calls = set(), []
    embed = trainer.model.get_input_embeddings()
    embed.register_forward_pre_hook(lambda m, a: seen_lengths.add(int(a[0].shape[-1])))
    autocast_seen = set()
    autocast_device = device
    embed.register_forward_pre_hook(
        lambda m, a: autocast_seen.add(bool(torch.is_autocast_enabled(autocast_device)))
    )
    from unsloth.utils import ulysses_hybrid

    original_ulysses = ulysses_hybrid._ulysses_hf_attention

    def counted(*a, **k):
        ulysses_calls.append(1)
        return original_ulysses(*a, **k)

    if not compile:
        # A Python counter inside a compiled region would cause a recompile per call.
        ulysses_hybrid._ulysses_hf_attention = counted
    from unsloth.utils import compile_counters

    packed_seen, oracle, exchanges = [], None, None
    if packed:
        original_shard = cpm.ContextParallelManager._ulysses_shard

        def recorded_shard(self, inputs):
            lengths = inputs.get("packed_seq_lengths")
            if lengths is not None:
                packed_seen.append([int(x) for x in torch.as_tensor(lengths).tolist()])
            return original_shard(self, inputs)

        cpm.ContextParallelManager._ulysses_shard = recorded_shard
        if world == 1:
            oracle = _packed_oracle(trainer.model, collate([data[0]]))
            rows_read.clear()  # the oracle's row is not a training micro-batch
    aux_calls = []
    if cp > 1:
        original_stats = pp_native._router_statistics

        def counted_stats(*a, **k):
            aux_calls.append(1)
            return original_stats(*a, **k)

        pp_native._router_statistics = counted_stats
    torch._dynamo.reset()
    before = compile_counters.snapshot()
    if packed:
        # No Python counter runs inside compiled layers, so the profiler counts collectives.
        from torch.profiler import ProfilerActivity, profile
        with profile(activities = [ProfilerActivity.CPU]) as prof:
            trainer.train()
        exchanges = sum(1 for e in prof.events() if e.name.endswith(":all_to_all"))
    else:
        trainer.train()
    compile_used = compile_counters.since(before)
    if packed:
        # torch >= 2.13 counts data-dependent breaks under "unimplemented".
        compile_used["unimplemented"] = int(
            sum(torch._dynamo.utils.counters.get("unimplemented", {}).values())
        )
    if device != "cpu":
        assert autocast_seen == {False}, ("a GPU cell ran under autocast", autocast_seen)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    is_tp = tp_native.is_tensor_parallel(trainer.model)
    from unsloth.models import ep_native

    is_ep = ep_native.is_expert_parallel(trainer.model)
    if is_tp:
        state = tp_native.tp_full_state_dict(trainer.model, adapters_only = True)
    elif is_ep:
        state = ep_native.ep_full_adapter_state_dict(trainer.model, adapter = mode != "full")
    else:
        state = {
            k: _full(v)
            for k, v in trainer.model.state_dict().items()
            if "lora_" in k or mode == "full"
        }
    stage = pp_native.pipeline_stage_of(trainer.model)
    res = {
        "layout": None if layout is None else repr(layout),
        "losses": [h["loss"] for h in logs],
        "grad_norms": [h.get("grad_norm") for h in logs],
        "grads": {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in grads.items()},
        "state": {
            k.replace("module.", "").replace("_orig_mod.", ""): _full(v)
            for k, v in state.items()
            if "lora_" in k or mode == "full"
        },
        "cp_group": None
        if manager is None
        else sorted(int(r) for r in manager.mesh.mesh.flatten().tolist()),
        "is_tp": is_tp,
        "is_ep": is_ep,
        "stage": None if stage is None else int(stage.stage_index),
        "pp_schedules": None
        if stage is None
        else sorted(
            {
                getattr(s, "schedule_name", type(s).__name__)
                for s in getattr(stage, "_shapes", {}).values()
            }
        ),
        "carried_aux_steps": None
        if stage is None
        else int(getattr(stage, "carried_router_aux_steps", 0)),
        "seen_lengths": sorted(seen_lengths),
        "autocast_seen": sorted(autocast_seen),
        "ulysses_calls": None if compile else len(ulysses_calls),
        "cp_backend": None if manager is None else manager.backend,
        "epoch": float(trainer.state.epoch or 0.0),
        "rows_read": rows_read,
        "dataset_rows": len(data),
        "ga": ga,
        "compiled_classes": [getattr(c, "__name__", c) for c in compiled],
        "blocks_compiled": sum(
            1 for m in trainer.model.modules() if m.__dict__.get("_unsloth_block_checked")
        ),
        "native_fsdp2": __import__("unsloth.models.fsdp2_native", fromlist = ["x"]).is_native_fsdp2(
            trainer.model
        ),
        "banner": trainer.__dict__.get("_unsloth_parallel_announced"),
        "output_router_logits": bool(getattr(trainer.model.config, "output_router_logits", False)),
        "compile": compile_used,
        "moe_calls": None if moe_calls is None else dict(moe_calls),
        "moe_backend": _selected_moe_backend(),
        "device_name": torch.get_device_module(device).get_device_name()
        if device != "cpu"
        else "cpu",
        "dist_backend": dist.get_backend() if dist.is_initialized() else None,
        "gc": dict(gc_stats),
        "memory": __import__("unsloth.parallel_capabilities", fromlist = ["x"])._memory(
            trainer.model, args
        ),
        "packed_seen": packed_seen,
        "oracle": oracle,
        "query": query,
        "exchanges": exchanges,
        "n_layers": int(trainer.model.config.num_hidden_layers),
        "gdn_calls": len(gdn_calls),
        "base_calls": None if base_calls is None else base_calls(),
        "int8": None if int8_ran is None else int8_ran(trainer),
        "cp_aux_calls": len(aux_calls),
        "aux_scaler": any(
            "unsloth_ga_scale_aux_loss" in fn.__code__.co_names
            for m in trainer.model.modules()
            if "router_aux_loss_coef" in vars(m)
            for fn in cpm._forward_functions(m)
        )
        if hasattr(cpm, "_forward_functions")
        else None,
        "router_aux_scale": getattr(manager, "router_aux_scale", None),
        "auto_fit_tier": trainer.__dict__.get("_unsloth_auto_fit_tier"),
        "in_backward": bool(trainer.__dict__.get("_unsloth_updates_in_backward", False)),
    }
    if weights_changed:
        res.update(_weights_changed(trainer, ckpt, dtype))
    if dist.is_initialized():
        dist.barrier()
    return res


def _weights_changed(trainer, ckpt, dtype):
    """Collective under FSDP2 / TP, so every rank must call it."""
    import glob

    from safetensors.torch import load_file

    init = {}
    for path in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
        init.update(load_file(path))
    changed = {}
    for name, p in trainer.model.named_parameters():
        if not p.requires_grad:
            continue
        key = name.replace("module.", "").replace("_orig_mod.", "")
        full = _full(p.detach())
        if key in init:
            want = init[key].to(getattr(torch, dtype))
            changed[key] = (int((full != want).sum()), full.numel())
    opt = trainer.optimizer
    while hasattr(opt, "optimizer") and opt.optimizer is not opt:
        opt = opt.optimizer
    from unsloth.optimizers import bf16_stochastic_rounding as sr

    counters = {
        k: v for k, v in vars(opt).items() if k.startswith("_unsloth_sr_") and isinstance(v, int)
    }
    return {
        "changed": changed,
        "sr_covered": getattr(opt, sr._MARK, None),
        "sr_counters": counters,
        "optimizer": type(opt).__module__ + "." + type(opt).__name__,
        "param_dtypes": sorted(
            {str(p.dtype) for p in trainer.model.parameters() if p.requires_grad}
        ),
    }


CASES = {"train": _case_train}


def _worker(rank, world, port, case, tmp, env, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    for key in _ENV_KEYS:
        os.environ.pop(key, None)
    os.environ.update(env)
    torch.set_num_threads(1)
    import datetime

    import torch.distributed as dist

    try:
        try:
            res = CASES[case](rank, world, tmp, **kwargs)
        except Exception as e:
            import traceback
            res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        if dist.is_initialized():
            try:
                # A rank that leaves first can cut off a joining peer; bounded in case one never comes.
                dist.monitored_barrier(timeout = datetime.timedelta(seconds = 60))
            except Exception:
                pass
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def _spawn(
    case,
    world = 1,
    env = None,
    **kwargs,
):
    if (
        os.environ.get("UNSLOTH_TEST_RANKS_ON_GPU") == "1"
        and os.environ.get("UNSLOTH_FORCE_CPU") != "1"
    ):
        kwargs.setdefault("device", getattr(torch.accelerator.current_accelerator(), "type", "cpu"))
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        kwargs["ckpt"] = _checkpoint(tmp, kwargs.get("arch", "llama"))
        env = dict(env or {})
        if kwargs.get("compile"):
            env.setdefault("UNSLOTH_COMPILE_DISABLE", "0")  # CI sets 1 for the whole run
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp, env, kwargs))
            for r in range(world)
        ]
        with mock.patch.dict(os.environ):
            if kwargs.get("compile"):  # another test file can have switched Dynamo off
                os.environ.pop("TORCHDYNAMO_DISABLE", None)
                os.environ.pop("TORCH_COMPILE_DISABLE", None)
            for p in procs:
                p.start()
        for p in procs:
            p.join(900)
        for p in procs:
            if p.is_alive():
                p.kill()
        results = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            results.append(
                torch.load(path, weights_only = False)
                if os.path.exists(path)
                else {"error": f"rank {r} exit code {procs[r].exitcode}"}
            )
    if "skip" in results[0]:
        pytest.skip(f"import unsloth failed on this host: {results[0]['skip']}")
    return results


_REF = {}


def _ref(
    bs,
    compile = False,
    arch = "llama",
    **kwargs,
):
    key = (bs, compile, arch, tuple(sorted(kwargs.items())))
    if key not in _REF:
        (_REF[key],) = _spawn("train", 1, bs = bs, compile = compile, arch = arch, **kwargs)
        assert "error" not in _REF[key], _REF[key]
    return _REF[key]


def _rows_per_step(res):
    assert "error" not in res, ("a worker failed", res.get("error"), res.get("trace"))
    ga, read = res["ga"], res["rows_read"]
    return [
        sorted(r for mb in read[i : i + ga] for r in mb)
        for i in range(0, len(read) - len(read) % ga, ga)
    ]


def _same_rows(
    results,
    want,
    what = "",
):
    for rank, res in enumerate([want, *results]):
        assert "error" not in res, (
            what,
            "reference" if rank == 0 else f"rank {rank - 1}",
            res.get("error"),
            res.get("trace"),
        )
    expected = _rows_per_step(want)
    flat = [r for step in expected for r in step]
    assert len(flat) == len(set(flat)), (what, "one process read a row twice", want["rows_read"])
    union = [set() for _ in expected]
    for res in results:
        for i, step in enumerate(_rows_per_step(res)[: len(expected)]):
            union[i] |= set(step)
    assert [sorted(u) for u in union] == expected, (
        what,
        "the composed run read other rows",
        union,
        expected,
    )


def _close(
    got,
    want,
    rel = 1e-4,
    what = "",
    state_atol = 1e-6,
):
    assert "error" not in got, (what, got.get("error"), got.get("trace"))
    # Too few rows would wrap the dataloader into a second epoch under data parallel.
    for side in (got, want):
        if "epoch" in side:
            assert side["epoch"] <= 1.0 + 1e-6, (what, "the dataloader wrapped", side["epoch"])
    assert got["losses"] == pytest.approx(want["losses"], rel = rel), (
        what,
        got["losses"],
        want["losses"],
    )
    assert got["grad_norms"] == pytest.approx(want["grad_norms"], rel = rel), (
        what,
        got["grad_norms"],
        want["grad_norms"],
    )
    for kind in ("grads", "state"):
        assert set(got[kind]) <= set(want[kind]) and got[kind], (
            what,
            kind,
            sorted(set(got[kind]) - set(want[kind])),
        )
        for key, value in got[kind].items():
            atol = state_atol if kind == "state" else 1e-6
            torch.testing.assert_close(
                value,
                want[kind][key],
                rtol = rel * 10,
                atol = atol,
                msg = lambda found, at = f"{what} {kind} {key}": f"{at}\n{found}",
            )


def test_cp2_alone_matches_one_process():
    ref = _ref(2)
    assert ref["seen_lengths"] == [SEQ] and ref["ulysses_calls"] == 0
    for rank, res in enumerate(_spawn("train", 2, bs = 2, cp = 2)):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["cp_group"] == [0, 1]
        assert res["seen_lengths"] == [SEQ // 2] and res["ulysses_calls"] >= N_LAYERS
        _close(res, ref, what = rank)


def test_cp2_with_ddp_dp2_matches_one_process():
    ref = _ref(4)
    for rank, res in enumerate(_spawn("train", 4, bs = 2, cp = 2)):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["cp_group"] == [rank - rank % 2, rank - rank % 2 + 1], (rank, res["cp_group"])
        assert not res["native_fsdp2"] and not res["is_tp"]
        assert res["seen_lengths"] == [SEQ // 2] and res["ulysses_calls"] >= N_LAYERS
        _close(res, ref, what = ("ddp", rank))


@pytest.mark.parametrize("env", [{"UNSLOTH_PP_SIZE": "2"}], ids = ["pp2"])
def test_cp_with_pipeline_parallel_env_is_refused_before_the_split(env):
    for res in _spawn("train", 4, env, bs = 2, cp = 2):
        assert "does not compose with" in (res.get("error") or ""), (
            res.get("error") or res["losses"]
        )
        assert "pipeline parallel (UNSLOTH_PP_SIZE=2)" in res["error"]


def test_cp_from_the_config_beside_a_tp_launch_is_refused_with_the_layout_hint():
    for res in _spawn("train", 4, {"UNSLOTH_TP_SIZE": "2"}, bs = 2, cp = 2):
        error = res.get("error") or ""
        assert "does not compose with" in error and "UNSLOTH_PARALLEL" in error, (
            error or res["losses"]
        )


_CP_TP_ARCHES = pytest.mark.parametrize("arch", ["llama", "qwen3"])
_DECODER = {"llama": ("LlamaDecoderLayer", N_LAYERS), "qwen3": ("Qwen3DecoderLayer", 2)}
# Qwen3 with dp 2: gradients agree to 3e-8, and two Adam steps (lr 1e-2, eps 1e-4) turn that into 4e-6 on a weight.
_STATE_ATOL = {"llama": 1e-6, "qwen3": 1e-5}


@_CP_TP_ARCHES
@pytest.mark.parametrize(
    "world, flag, bs, ref_bs, layout",
    [
        (4, "tp=2,cp=2", 2, 2, "cp 2 x tp 2"),
        (8, "tp=2,cp=2", 2, 4, "dp 2 (DDP) x cp 2 x tp 2"),
        (8, "dp=2,tp=2,cp=2,fsdp=1", 2, 4, "dp 2 (native FSDP2) x cp 2 x tp 2"),
        (
            8,
            "dp=2,tp=2,pp=1,cp=2,fsdp=1,cp_backend=ulysses",
            2,
            4,
            "dp 2 (native FSDP2) x cp 2 x tp 2",
        ),
    ],
    ids = ["cp2_tp2", "dp2_cp2_tp2", "fsdp2_cp2_tp2", "launcher_form"],
)
def test_cp_x_tp_from_unsloth_parallel_matches_one_process(world, flag, bs, ref_bs, layout, arch):
    ref = _ref(ref_bs, arch = arch)
    env = {"UNSLOTH_PARALLEL": flag}
    if flag.startswith("dp=2,tp=2,pp=1"):
        env.update(UNSLOTH_FSDP2 = "1", UNSLOTH_TP_SIZE = "2", UNSLOTH_CP_SIZE = "2", UNSLOTH_PP_SIZE = "1")
    results = _spawn("train", world, env, bs = bs, cp = 2, sft_cp = False, arch = arch)
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("trace"))
        assert res["layout"] == layout and res["is_tp"], res["layout"]
        # cp peers are 2 apart (tp innermost), never tp peers.
        tp_index = rank % 2
        base = rank - rank % 4
        assert res["cp_group"] == [base + tp_index, base + tp_index + 2], (rank, res["cp_group"])
        assert res["cp_backend"] == "ulysses" and res["seen_lengths"] == [SEQ // 2], res[
            "seen_lengths"
        ]
        assert res["ulysses_calls"] >= N_LAYERS, res["ulysses_calls"]
        _close(res, ref, what = (flag, rank), state_atol = _STATE_ATOL[arch])


_CP_PP_RUNS = {
    "lora": {},
    "ga1": dict(ga = 1),
    "pack": dict(packed = "pack"),
    "padfree": dict(packed = "padfree"),
}


@_CP_TP_ARCHES
@pytest.mark.parametrize(
    "world, flag, bs, ref_bs",
    [
        (4, "pp=2,cp=2", 2, 2),
        (8, "pp=2,cp=2", 2, 4),
        (8, "pp=2,tp=2,cp=2", 2, 2),
    ],
    ids = ["pp2_cp2", "pp2_dp2_cp2", "pp2_cp2_tp2"],
)
def test_cp_x_pp_matches_one_process(world, flag, bs, ref_bs, arch):
    ref = _ref(ref_bs, arch = arch)
    results = _spawn(
        "train", world, {"UNSLOTH_PARALLEL": flag}, bs = bs, cp = 2, sft_cp = False, arch = arch
    )
    _check_cp_pp(results, ref, (flag, arch), "tp=2" in flag)


@pytest.mark.parametrize("run", ["ga1", "pack", "padfree"])
def test_cp_x_pp_runs_match_one_process(run):
    kw = dict(_CP_PP_RUNS[run])
    bs = 1 if "packed" in kw else 2
    ref = _ref(bs, **kw)
    results = _spawn("train", 4, {"UNSLOTH_PARALLEL": "pp=2,cp=2"}, bs = bs, cp = 2, sft_cp = False, **kw)
    _check_cp_pp(results, ref, run, False)


def _check_cp_pp(results, ref, what, tp):
    layers = {}
    for rank, res in enumerate(results):
        assert "error" not in res, (what, rank, res.get("error"), res.get("trace"))
        assert "pp 2" in res["layout"] and "cp 2" in res["layout"], res["layout"]
        assert res["is_tp"] == tp and res["stage"] == rank // (len(results) // 2)
        assert res["ulysses_calls"] > 0, (what, rank)
        assert res["stage"] or max(res["seen_lengths"]) <= SEQ // 2, (what, res["seen_lengths"])
        layers.setdefault(res["stage"], set()).update(res["grads"])
        _close(res, ref, what = (what, rank), state_atol = 1e-5)
    assert layers[0] | layers[1] == set(ref["grads"]) and not layers[0] & layers[1]


@_CP_TP_ARCHES
@pytest.mark.skipif(
    tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 13),
    reason = "block compile cells need torch >= 2.13 (the registry runs them eager below)",
)
def test_cp_x_pp_block_compile_matches_one_process(arch):
    from unsloth.utils.compile_counters import not_above

    ref, single = _ref(2, arch = arch), _ref(2, arch = arch, compile = True)
    env = {"UNSLOTH_PARALLEL": "pp=2,cp=2"}
    results = _spawn("train", 4, env, bs = 2, cp = 2, sft_cp = False, compile = True, arch = arch)
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["compiled_classes"] and res["blocks_compiled"] > 0, res["compiled_classes"]
        assert res["compile"]["unique_graphs"] > 0, res["compile"]
        assert not not_above(res["compile"], single["compile"]), (res["compile"], single["compile"])
        _close(res, ref, what = (arch, rank), state_atol = 1e-5)


def test_cp_x_pp_evaluation_matches_one_process():
    ref = _ref(2, eval_only = True)
    for res in _spawn(
        "train", 4, {"UNSLOTH_PARALLEL": "pp=2,cp=2"}, bs = 2, cp = 2, sft_cp = False, eval_only = True
    ):
        assert "error" not in res, res.get("trace")
        assert res["eval_loss"] == pytest.approx(ref["eval_loss"], rel = 1e-5)


# Mirrors the registry's BLOCK_COMPILE_TORCH without importing unsloth.
_BLOCK_COMPILE_TORCH = (2, 13)
needs_block_compile_torch = pytest.mark.skipif(
    tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < _BLOCK_COMPILE_TORCH,
    reason = "block compile cells need torch >= 2.13 (the registry runs them eager below)",
)


@_CP_TP_ARCHES
@needs_block_compile_torch
@pytest.mark.parametrize(
    "world, flag, ref_bs",
    [(4, "tp=2,cp=2", 2), (8, "dp=2,tp=2,cp=2,fsdp=1", 4)],
    ids = ["cp2_tp2", "fsdp2_cp2_tp2"],
)
def test_block_compile_composes_like_one_process(world, flag, ref_bs, arch):
    from unsloth.utils.compile_counters import not_above

    layer, layers = _DECODER[arch]
    eager = _ref(ref_bs, arch = arch)
    single = _ref(ref_bs, compile = True, arch = arch)
    assert (
        single["compiled_classes"] == [layer]
        and single["compile"]["unique_graphs"] > 0
        and single["blocks_compiled"] == layers
    ), single["blocks_compiled"]
    _close(single, eager, what = "one process compiled", state_atol = _STATE_ATOL[arch])
    for rank, res in enumerate(
        _spawn(
            "train",
            world,
            {"UNSLOTH_PARALLEL": flag},
            bs = 2,
            cp = 2,
            sft_cp = False,
            compile = True,
            arch = arch,
        )
    ):
        assert "error" not in res, (rank, res.get("trace"))
        assert (
            res["compiled_classes"] == [layer]
            and res["compile"]["unique_graphs"] > 0
            and res["blocks_compiled"] == layers
        ), (rank, res["blocks_compiled"])
        assert res["cp_backend"] == "ulysses" and res["seen_lengths"] == [SEQ // 2], res[
            "seen_lengths"
        ]
        assert not not_above(res["compile"], single["compile"]), (
            rank,
            res["compile"],
            single["compile"],
        )
        _close(res, eager, what = (flag, "compiled", rank), state_atol = _STATE_ATOL[arch])


_CP_TP_RUNS = {
    "full": dict(mode = "full"),
    "pack": dict(packed = "pack"),
    "padfree": dict(packed = "padfree"),
    "full-pack": dict(mode = "full", packed = "pack"),
}


@_CP_TP_ARCHES
@pytest.mark.parametrize(
    "compile", [False, pytest.param(True, marks = needs_block_compile_torch)], ids = ["eager", "block"]
)
@pytest.mark.parametrize("run", list(_CP_TP_RUNS))
def test_cp_x_tp_packed_rows_and_full_finetuning_match_one_process(run, compile, arch):
    from unsloth.utils.compile_counters import not_above

    kw = dict(arch = arch, **_CP_TP_RUNS[run])
    bs = 1 if "packed" in kw else 2
    ref = _ref(bs, **kw)
    single = _ref(bs, compile = True, **kw) if compile else None
    results = _spawn(
        "train",
        4,
        {"UNSLOTH_PARALLEL": "tp=2,cp=2"},
        bs = bs,
        cp = 2,
        sft_cp = False,
        compile = compile,
        **kw,
    )
    for rank, res in enumerate(results):
        what = (run, arch, compile, rank)
        assert "error" not in res, (what, res.get("error"), res.get("trace"))
        assert res["layout"] == "cp 2 x tp 2" and res["is_tp"], (what, res["layout"])
        assert res["cp_group"] == [rank % 2, rank % 2 + 2], (what, res["cp_group"])
        assert res["seen_lengths"] == [SEQ // 2], (what, res["seen_lengths"])
        if "packed" in kw:
            micro = len(res["rows_read"])
            want = [list(_PACKED_DOCS[kw["packed"]][r[0] % 4]) for r in res["rows_read"]]
            assert res["packed_seen"] == want, (what, res["packed_seen"])
            assert res["exchanges"] >= 2 * res["n_layers"] * micro, (what, res["exchanges"])
        elif not compile:
            assert res["ulysses_calls"] >= res["n_layers"], (what, res["ulysses_calls"])
        if compile:
            assert res["compiled_classes"] and res["compile"]["unique_graphs"] > 0, what
            # On CPU only, packed lengths and their device copy become one tensor, which costs one more guard.
            same = [r for r in res["compile"]["recompile_reasons"] if "Duplicate tensors" in r]
            used = {k: v for k, v in res["compile"].items() if isinstance(v, int)}
            for k in ("unique_graphs", "frames"):
                used[k] -= len(same)
            # Such a recompile lists why each earlier graph did not fit: "3/1" is the second reason of frame 3.
            nth = [re.search(r"\b\d+/(\d+)", r) for r in same]
            used["recompiles"] -= sum(int(m[1]) + 1 if m else 1 for m in nth)
            assert not not_above(used, single["compile"]), (what, res["compile"], single["compile"])
        _close(res, ref, what = what, state_atol = 1e-5)


@needs_block_compile_torch
@pytest.mark.parametrize("ga", [1, 2])
@pytest.mark.parametrize("packed", ["pack", "padfree"])
@pytest.mark.parametrize("arch", ["qwen3", "llama"])
def test_block_compile_packed_rows_under_cp_match_one_process(arch, packed, ga):
    from unsloth.utils.compile_counters import not_above

    kw = dict(arch = arch, packed = packed, ga = ga)
    eager = _ref(1, **kw)
    single = _ref(1, compile = True, **kw)
    assert single["compiled_classes"] and single["compile"]["unique_graphs"] > 0, single["compile"]
    assert single["oracle"] < 1e-4, (
        "the one-process reference attends across documents",
        single["oracle"],
    )
    _close(single, eager, what = "one process compiled")
    micro = len(single["rows_read"])
    want_docs = [list(_PACKED_DOCS[packed][r[0] % 4]) for r in single["rows_read"]]
    results = _spawn("train", 2, bs = 1, cp = 2, compile = True, **kw)
    _same_rows(results, single, what = kw)
    for rank, res in enumerate(results):
        what = (kw, rank)
        assert res["compiled_classes"] == single["compiled_classes"], what
        query = res["query"]
        assert (
            query["compile"],
            query["packing"],
            query["cp"],
            query["cp_backend"],
            query["family"],
        ) == (
            "block",
            True,
            2,
            "ulysses",
            arch,
        ), (what, query)
        from unsloth import parallel_capabilities as caps

        status, cell = caps.cell_status(caps.Query(**query))
        assert (
            status == "supported" and "test_block_compile_packed_rows_under_cp" in cell.compile
        ), (what, cell)
        assert res["cp_backend"] == "ulysses" and res["seen_lengths"] == [SEQ // 2], (
            what,
            res["seen_lengths"],
        )
        assert res["packed_seen"] == want_docs, (what, res["packed_seen"], want_docs)
        # Ulysses swaps q / k / v and back, hence at least 2 per layer.
        assert res["exchanges"] >= 2 * res["n_layers"] * micro, (what, res["exchanges"])
        assert not not_above(res["compile"], single["compile"]), (
            what,
            res["compile"],
            single["compile"],
        )
        for key in ("unimplemented", "unique_graphs"):
            assert res["compile"][key] <= single["compile"][key], (
                what,
                key,
                res["compile"],
                single["compile"],
            )
        # Adam amplifies cp's fp32 reduction order on near-zero grads, eager too.
        _close(res, eager, what = what, state_atol = 5e-5)


@pytest.mark.parametrize(
    "env, sft_cp",
    [({"UNSLOTH_FSDP2": "1"}, True), ({"UNSLOTH_PARALLEL": "cp=2,fsdp=1"}, False)],
    ids = ["fsdp2_env_cp_config", "unsloth_parallel"],
)
def test_cp_with_native_fsdp2_matches_one_process(env, sft_cp):
    """Native FSDP2 never reads context_parallel_size."""
    ref = _ref(4)
    for rank, res in enumerate(_spawn("train", 4, env, bs = 2, cp = 2, sft_cp = sft_cp)):
        assert "error" not in res, (rank, res.get("trace"))
        assert res["native_fsdp2"] and res["cp_group"] == [rank - rank % 2, rank - rank % 2 + 1]
        assert res["seen_lengths"] == [SEQ // 2] and res["ulysses_calls"] >= N_LAYERS
        assert "FSDP2 shards and reduces over dp_shard x cp" in (res["banner"] or ""), res["banner"]
        _close(res, ref, what = (env, rank))


def _needs_qwen3_5():
    import transformers
    if not hasattr(transformers, "Qwen3_5TextConfig"):
        pytest.skip(f"transformers {transformers.__version__} has no Qwen3.5")


def test_hybrid_qwen3_5_under_cp_matches_one_process():
    _needs_qwen3_5()
    ref = _ref(2, arch = "qwen3_5")
    assert ref["gdn_calls"] == 0 and ref["ulysses_calls"] == 0
    for rank, res in enumerate(_spawn("train", 2, bs = 2, cp = 2, arch = "qwen3_5")):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["cp_group"] == [0, 1] and res["seen_lengths"] == [SEQ // 2]
        assert res["gdn_calls"] >= N_LAYERS // 2 and res["ulysses_calls"] >= N_LAYERS // 2, res
        _close(res, ref, what = ("qwen3_5 cp2", rank))


@pytest.mark.parametrize(
    "env, sft_cp",
    [({"UNSLOTH_FSDP2": "1"}, True), ({"UNSLOTH_PARALLEL": "cp=2,fsdp=1"}, False)],
    ids = ["fsdp2_env_cp_config", "unsloth_parallel"],
)
def test_hybrid_qwen3_5_cp_with_native_fsdp2_matches_one_process(env, sft_cp):
    _needs_qwen3_5()
    ref = _ref(4, arch = "qwen3_5")
    env = {**env, "UNSLOTH_PARALLEL_STRICT": "1"}
    for rank, res in enumerate(_spawn("train", 4, env, bs = 2, cp = 2, sft_cp = sft_cp, arch = "qwen3_5")):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["native_fsdp2"] and res["cp_group"] == [rank - rank % 2, rank - rank % 2 + 1]
        assert res["seen_lengths"] == [SEQ // 2]
        assert res["gdn_calls"] >= N_LAYERS // 2 and res["ulysses_calls"] >= N_LAYERS // 2, res
        assert "FSDP2 shards and reduces over dp_shard x cp" in (res["banner"] or ""), res["banner"]
        _close(res, ref, what = ("qwen3_5", env, rank), state_atol = 1e-5)


def test_dense_qwen3_under_cp_matches_one_process():
    ref = _ref(2, arch = "qwen3")
    for rank, res in enumerate(_spawn("train", 2, bs = 2, cp = 2, arch = "qwen3")):
        assert "error" not in res, (rank, res.get("trace"))
        assert res["seen_lengths"] == [SEQ // 2] and res["ulysses_calls"] >= 2
        _close(res, ref, what = ("qwen3", rank))


def _needs_expert_lora(ref):
    """target_modules = "all-linear" reaches fused experts from PEFT 0.20 on: these tests compare their gradients."""
    from packaging.version import Version

    if any(".experts." in k and "lora_" in k for k in ref["grads"]):
        return
    peft = importlib.metadata.version("peft")
    assert Version(peft) < Version("0.20"), sorted(ref["grads"])
    pytest.skip(f"PEFT {peft} puts no LoRA on fused experts here")


# transformers 4.x per-expert MoE modules are refused under cp.
_TRANSFORMERS_MAJOR = int(importlib.metadata.version("transformers").split(".")[0])
_cp_moe_needs_fused_experts = pytest.mark.skipif(
    _TRANSFORMERS_MAJOR < 5,
    reason = "Ulysses cp refuses per-expert MoE modules (transformers 4.x); fused experts need transformers >= 5",
)


@pytest.mark.parametrize(
    "mode, world, env, cp",
    [
        ("lora", 2, {}, 1),
        ("lora", 2, {"UNSLOTH_FSDP2": "1"}, 1),
        pytest.param("lora", 2, {}, 2, marks = _cp_moe_needs_fused_experts),
        pytest.param("lora", 4, {"UNSLOTH_FSDP2": "1"}, 2, marks = _cp_moe_needs_fused_experts),
        ("full", 2, {"UNSLOTH_FSDP2": "1"}, 1),
        pytest.param("full", 2, {}, 2, marks = _cp_moe_needs_fused_experts),
    ],
    ids = ["lora-ddp", "lora-fsdp2", "lora-cp2", "lora-fsdp2_cp2", "full-fsdp2", "full-cp2"],
)
def test_moe_under_data_and_context_parallel_matches_one_process(mode, world, env, cp):
    ref = _ref(2 * world // cp, arch = "qwen3_moe", mode = mode)
    assert not ref["output_router_logits"]
    if mode == "lora" and _TRANSFORMERS_MAJOR >= 5:
        _needs_expert_lora(ref)
    results = _spawn("train", world, env, bs = 2, cp = cp, arch = "qwen3_moe", mode = mode)
    _same_rows(results, ref, what = (mode, world, env, cp))
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("trace"))
        assert not res["output_router_logits"]
        experts = [k for k in res["grads"] if ".experts." in k]
        assert experts and all(res["grads"][k].abs().sum() > 0 for k in experts), experts
        if mode == "lora":
            assert any("lora_" in k for k in experts), experts
        if cp > 1:
            assert res["seen_lengths"] == [SEQ // cp] and res["ulysses_calls"] >= 2
        # Adam amplifies gradient noise on nearly unused embedding rows in full finetuning.
        _close(
            res, ref, what = (mode, world, env, cp, rank), state_atol = 1e-5 if mode == "full" else 1e-6
        )


@pytest.mark.parametrize("env", [{}, {"UNSLOTH_FSDP2": "1"}], ids = ["ddp", "fsdp2"])
def test_moe_with_router_aux_loss_under_ddp_matches_per_micro_batch(env):
    """The aux loss is per micro-batch, so dp 2 x ga 2 equals one process with ga 4."""
    (ref,) = _spawn("train", 1, bs = 2, ga = 4, arch = "qwen3_moe", router_aux = True)
    assert ref["output_router_logits"]
    results = _spawn("train", 2, env, bs = 2, ga = 2, arch = "qwen3_moe", router_aux = True)
    _same_rows(results, ref, what = env)
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("trace"))
        assert res["output_router_logits"]
        # Losses and gradients keep their limits. Adam turns a gradient noise of 2e-9 into 1e-6 of a weight here (lr 1e-2).
        _close(res, ref, what = (env, rank), state_atol = 1e-5)


# LoRA experts under cp are eager only: compiled, they recompile more than one process.
@needs_block_compile_torch
@_cp_moe_needs_fused_experts
@pytest.mark.parametrize("mode", ["full"])
def test_moe_block_compile_under_cp_is_compile_clean(mode):
    from unsloth.utils.compile_counters import not_above

    atol = 1e-5 if mode == "full" else 1e-6  # looser for the nearly unused embedding rows
    ref = _ref(2, arch = "qwen3_moe", mode = mode)
    single = _ref(2, compile = True, arch = "qwen3_moe", mode = mode)
    assert single["compiled_classes"] and single["compile"]["unique_graphs"] > 0
    _close(single, ref, what = "qwen3_moe one process compiled", state_atol = atol)
    results = _spawn("train", 2, bs = 2, cp = 2, arch = "qwen3_moe", mode = mode, compile = True)
    _same_rows(results, ref, what = ("compiled", mode))
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("trace"))
        assert res["compiled_classes"] and res["seen_lengths"] == [SEQ // 2]
        assert not not_above(res["compile"], single["compile"]), (res["compile"], single["compile"])
        _close(res, ref, what = ("qwen3_moe cp2 compiled", mode, rank), state_atol = atol)


def _trl_sets_the_router_loss():
    """TRL < 1.6 adds the loss only when the model's config has output_router_logits."""
    from trl import SFTConfig
    return "router_aux_loss_coef" in SFTConfig.__dataclass_fields__


@pytest.mark.parametrize(
    "config_flag", [True, False], ids = ["output_router_logits", "trl_default_coef"]
)
def test_moe_with_router_aux_loss_under_cp_is_refused(config_flag):
    for res in _spawn(
        "train",
        2,
        {"UNSLOTH_CP_ROUTER_AUX": "0"},
        bs = 2,
        cp = 2,
        arch = "qwen3_moe",
        router_aux = config_flag,
        trl_aux = True,
    ):
        error = res.get("error") or ""
        if _TRANSFORMERS_MAJOR < 5 and not config_flag:
            assert (
                "per-expert modules" in error and "pip install -U transformers, or drop cp" in error
            ), error or res["losses"]
            continue
        if not config_flag and not _trl_sets_the_router_loss():
            assert (
                not error and res["losses"]
            ), error  # nobody asked for the loss: nothing to refuse
            continue
        assert "MoE x pp / cp" in error and "router_aux_loss_coef = 0.0" in error, (
            error or res["losses"]
        )


_UNSLOTH_GC = pytest.mark.parametrize("gc", ["unsloth", "unsloth_nonre"])


def _checkpoint_engaged(res, gc):
    assert res["memory"] == "unsloth_offload", res["memory"]
    assert res["gc"]["checkpoint_calls"] > 0, res["gc"]
    if gc == "unsloth_nonre":
        assert res["gc"]["offloaded"] > 0 and res["gc"]["restored"] == res["gc"]["offloaded"], res[
            "gc"
        ]


@_CP_TP_ARCHES
@_UNSLOTH_GC
@pytest.mark.parametrize(
    "world, flag, ref_bs, layout",
    [
        (4, "tp=2,cp=2", 2, "cp 2 x tp 2"),
        (8, "tp=2,cp=2", 4, "dp 2 (DDP) x cp 2 x tp 2"),
        (8, "dp=2,tp=2,cp=2,fsdp=1", 4, "dp 2 (native FSDP2) x cp 2 x tp 2"),
    ],
    ids = ["cp2_tp2", "dp2_cp2_tp2", "fsdp2_cp2_tp2"],
)
def test_cp_x_tp_with_unsloth_checkpointing_matches_one_process(
    world, flag, ref_bs, layout, gc, arch
):
    ref = _ref(ref_bs, arch = arch)
    results = _spawn(
        "train", world, {"UNSLOTH_PARALLEL": flag}, bs = 2, cp = 2, sft_cp = False, gc = gc, arch = arch
    )
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["layout"] == layout and res["is_tp"], res["layout"]
        assert res["cp_backend"] == "ulysses" and res["seen_lengths"] == [SEQ // 2]
        assert res["ulysses_calls"] >= N_LAYERS, res["ulysses_calls"]
        _checkpoint_engaged(res, gc)
        _close(res, ref, what = (flag, gc, rank), state_atol = _STATE_ATOL[arch])


@_UNSLOTH_GC
def test_kept_layers_under_cp_exchange_once_and_match_one_process(gc):
    ref = _ref(1)
    full = _spawn("train", 2, bs = 1, cp = 2, gc = gc)
    kept = _spawn("train", 2, bs = 1, cp = 2, gc = gc, kept = "max")
    for rank in (0, 1):
        _checkpoint_engaged(full[rank], gc)
        assert kept[rank]["gc"]["checkpoint_calls"] == 0, kept[rank]["gc"]
        assert 0 < kept[rank]["ulysses_calls"] < full[rank]["ulysses_calls"]
        _close(kept[rank], ref, what = (gc, rank))


@_CP_TP_ARCHES
@needs_block_compile_torch
@_UNSLOTH_GC
@pytest.mark.parametrize(
    "world, flag, ref_bs",
    [(4, "tp=2,cp=2", 2), (8, "dp=2,tp=2,cp=2,fsdp=1", 4)],
    ids = ["cp2_tp2", "fsdp2_cp2_tp2"],
)
def test_block_compile_with_unsloth_checkpointing_composes_like_one_process(
    world, flag, ref_bs, gc, arch
):
    from unsloth.utils.compile_counters import not_above

    layer, layers = _DECODER[arch]
    eager = _ref(ref_bs, arch = arch)
    # 1-rank DDP refuses reentrant checkpointing, so path A's baseline runs without it.
    single = _ref(ref_bs, compile = True, gc = "none" if gc == "unsloth" else gc, arch = arch)
    assert single["compile"]["unique_graphs"] > 0 and single["blocks_compiled"] == layers, single[
        "blocks_compiled"
    ]
    if gc != "unsloth":
        _checkpoint_engaged(single, gc)
    _close(single, eager, what = ("one process compiled", gc), state_atol = _STATE_ATOL[arch])
    results = _spawn(
        "train",
        world,
        {"UNSLOTH_PARALLEL": flag},
        bs = 2,
        cp = 2,
        sft_cp = False,
        compile = True,
        gc = gc,
        arch = arch,
    )
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["compiled_classes"] == [layer] and res["seen_lengths"] == [SEQ // 2]
        assert res["blocks_compiled"] == layers, (rank, res["blocks_compiled"])
        _checkpoint_engaged(res, gc)
        assert not not_above(res["compile"], single["compile"]), (
            rank,
            res["compile"],
            single["compile"],
        )
        _close(res, eager, what = (flag, "compiled", gc, rank), state_atol = _STATE_ATOL[arch])


@_UNSLOTH_GC
@pytest.mark.parametrize(
    "env, sft_cp",
    [({"UNSLOTH_FSDP2": "1"}, True), ({"UNSLOTH_PARALLEL": "cp=2,fsdp=1"}, False)],
    ids = ["fsdp2_env_cp_config", "unsloth_parallel"],
)
def test_cp_with_native_fsdp2_and_unsloth_checkpointing_matches_one_process(env, sft_cp, gc):
    ref = _ref(4)
    for rank, res in enumerate(_spawn("train", 4, env, bs = 2, cp = 2, sft_cp = sft_cp, gc = gc)):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert (
            res["native_fsdp2"]
            and res["seen_lengths"] == [SEQ // 2]
            and res["ulysses_calls"] >= N_LAYERS
        )
        _checkpoint_engaged(res, gc)
        _close(res, ref, what = (env, gc, rank))


@_cp_moe_needs_fused_experts
@_UNSLOTH_GC
@pytest.mark.parametrize(
    "mode, world, env",
    [("lora", 2, {}), ("lora", 4, {"UNSLOTH_FSDP2": "1"}), ("full", 2, {})],
    ids = ["lora-cp2", "lora-fsdp2_cp2", "full-cp2"],
)
def test_moe_under_cp_with_unsloth_checkpointing_matches_one_process(mode, world, env, gc):
    ref = _ref(2 * world // 2, arch = "qwen3_moe", mode = mode)
    if mode == "lora":
        _needs_expert_lora(ref)
    results = _spawn("train", world, env, bs = 2, cp = 2, arch = "qwen3_moe", mode = mode, gc = gc)
    _same_rows(results, ref, what = (mode, world, env, gc))
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert not res["output_router_logits"]
        experts = [k for k in res["grads"] if ".experts." in k]
        assert experts and all(res["grads"][k].abs().sum() > 0 for k in experts), experts
        assert res["seen_lengths"] == [SEQ // 2] and res["ulysses_calls"] >= 2
        _checkpoint_engaged(res, gc)
        _close(
            res, ref, what = (mode, world, env, gc, rank), state_atol = 1e-5 if mode == "full" else 1e-6
        )


@needs_block_compile_torch
@_cp_moe_needs_fused_experts
@_UNSLOTH_GC
def test_moe_block_compile_under_cp_with_unsloth_checkpointing_is_compile_clean(gc):
    from unsloth.utils.compile_counters import not_above

    ref = _ref(2, arch = "qwen3_moe", mode = "full")
    single = _ref(2, compile = True, arch = "qwen3_moe", mode = "full", gc = gc)
    _checkpoint_engaged(single, gc)
    _close(single, ref, what = ("qwen3_moe one process compiled", gc), state_atol = 1e-5)
    results = _spawn("train", 2, bs = 2, cp = 2, arch = "qwen3_moe", mode = "full", compile = True, gc = gc)
    _same_rows(results, ref, what = ("compiled", gc))
    for rank, res in enumerate(results):
        assert "error" not in res, (rank, res.get("error"), res.get("trace"))
        assert res["compiled_classes"] and res["seen_lengths"] == [SEQ // 2]
        _checkpoint_engaged(res, gc)
        assert not not_above(res["compile"], single["compile"]), (res["compile"], single["compile"])
        _close(res, ref, what = ("qwen3_moe cp2 compiled", gc, rank), state_atol = 1e-5)
