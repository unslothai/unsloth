# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One training script for one process or UNSLOTH_PARALLEL ranks, whose results tests compare."""

import atexit
import functools
import json
import os
import subprocess
import sys
import tempfile

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOE = ("qwen3_moe", "mixtral", "olmoe", "qwen2_moe", "ernie4_5_moe")
# Checkpoints with vision / audio towers, trained on text (tests/_tiny_mm.py).
MULTIMODAL = (
    "gemma3",
    "qwen3_vl",
    "qwen3_5",
    "gemma4",
    "gemma4_e2b",
    "gemma4_moe",
    "gemma4_unified",
    "muse_glimmer",
)
DENSE = {
    "llama": ("Llama", {}),
    "gemma2": ("Gemma2", {"head_dim": 16, "sliding_window": 8, "query_pre_attn_scalar": 16}),
    "qwen3": ("Qwen3", {"head_dim": 16}),
    "gemma3_text": (
        "Gemma3",
        {"head_dim": 16, "sliding_window": 8, "query_pre_attn_scalar": 16, "layer_types": None},
    ),
}

RUN = r"""
import faulthandler, json, os, sys, time
# A run that hangs says where, in its log, before train() ends it.
faulthandler.enable()  # an abort shows its Python stack
faulthandler.dump_traceback_later(float(os.environ.get("PP_TEST_STACKS_AFTER", "840")), exit = True)
import torch
torch.set_num_threads(1)
import unsloth
from unsloth import FastLanguageModel
from datasets import Dataset
from transformers import TrainerCallback
cfg = json.loads(sys.argv[1])
path, out, kind = cfg["path"], cfg["out"], cfg["trainer"]
if not cfg.get("whole_passes"):
    from unsloth.models import pp_driver
    pp_driver._PIECE_WORK = 1e-6  # these models are too small to be cut into micro-batches by default
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(os.environ["TEST_REPO"]))
four, gpu = cfg.get("four", False), torch.cuda.is_available()
exchanges = []
if "cp=" in os.environ.get("UNSLOTH_PARALLEL", ""):
    from unsloth.utils import ulysses_hybrid, ulysses_qwen4
    def counted(exchange):
        def call(*args, **kwargs):
            exchanges.append(1)
            return exchange(*args, **kwargs)
        return call
    for owner, name in (
        (ulysses_hybrid, "_ulysses_hf_attention"),
        (ulysses_hybrid, "ulysses_gated_delta_forward"),
        (ulysses_qwen4, "ulysses_qwen4_attention_forward"),
    ):
        if not cfg.get("compile"):  # a counter in a compiled layer is a guard that fails at every call
            setattr(owner, name, counted(getattr(owner, name)))
    if hasattr(getattr(unsloth, "_cpu_init", None), "_refuse_cpu_cp"):  # CPU ranks stand in for GPUs here
        unsloth._cpu_init._refuse_cpu_cp = lambda *args, **kwargs: None
if four and not gpu:
    from unsloth_zoo.temporary_patches.common import TEMPORARY_PATCHES
    for patch in list(TEMPORARY_PATCHES):
        patch()
from transformers import AutoConfig
towers = hasattr(AutoConfig.from_pretrained(path), "vision_config")
if towers and not gpu:  # the class a GPU run loads: on a CPU the loader prefers a text-only one where it exists
    from transformers import AutoModelForImageTextToText
    from unsloth_zoo.cpu import loader as cpu_loader
    cpu_loader._causal_lm_from_pretrained = lambda name, load, kw: cpu_loader._load_with_its_weights(
        AutoModelForImageTextToText, name, **load, **kw)
gc = {} if cfg.get("gc") == "default" else {"use_gradient_checkpointing": cfg.get("gc", False)}
if cfg.get("fast"):  # Unsloth's own forwards and one-token step, which a CPU load leaves out
    import importlib
    from unsloth.models import llama as L
    patcher = getattr(importlib.import_module("unsloth.models." + cfg["fast"][0]), cfg["fast"][1])
    L.DEVICE_COUNT = 1
    before = L._snapshot_transformers_modules(patcher)
    patcher.pre_patch()
    L._record_pre_patch_changes(before)
    L._gate_pre_patch_to_unsloth_models(before)
if cfg.get("loaded"):  # the GPU loaders' wrapper, which refuses and shards at the load; a CPU load has its own
    from unsloth.models import tp_env
    FastLanguageModel.from_pretrained = tp_env.tensor_parallel_env_load(FastLanguageModel.from_pretrained)
model, tok = FastLanguageModel.from_pretrained(
    path, max_seq_length = cfg.get("max_seq_length", 128), load_in_4bit = four,
    dtype = torch.float32 if cfg.get("dtype", "float32") == "float32" else None,
    full_finetuning = bool(cfg.get("full")), **gc, **cfg.get("load", {}),
)
assert not towers or type(model).__name__.endswith("ForConditionalGeneration"), type(model).__name__
if not cfg.get("full"):
    model = FastLanguageModel.get_peft_model(
        model, r = 4, lora_alpha = 8, lora_dropout = 0, bias = "none", random_state = 3407,
        target_modules = cfg["targets"].split(","), **cfg.get("peft", {}), **gc,
    )
if cfg.get("trained"):  # an adapter from an earlier training
    noise = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn(p.shape, generator = noise), alpha = 0.02)
for name, p in model.named_parameters():
    if any(part in name for part in cfg.get("freeze", ())):
        p.requires_grad_(False)
if gc and not gpu:  # as a GPU load records it: Unsloth's trainers, forced here, read it over TRL's default
    model._unsloth_gradient_checkpointing = gc["use_gradient_checkpointing"]
if cfg.get("fast"):
    L.mark_unsloth_fast_path(model)
    decoder = next(m for m in model.modules() if hasattr(m, "embed_tokens"))
    for m in model.modules():
        if type(m).__name__.endswith("Attention"):
            m.apply_qkv, m.apply_o, m.rotary_emb = L.original_apply_qkv, L.original_apply_o, decoder.rotary_emb
if cfg.get("double"):
    model.double()
if cfg.get("words"):  # some model types pick a tokenizer class that does not read a word level file
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast.from_pretrained(path)
if cfg.get("compile") and not gpu:  # aot_eager stands in for inductor, no fused kernels
    from unsloth.models import _block_compile as bc
    real_compile, available = torch.compile, torch.cuda.is_available
    def aot_eager(fn, **kwargs):
        kwargs.pop("options", None)
        return real_compile(fn, **{**kwargs, "backend": "aot_eager"})
    bc.torch.cuda.is_available, bc.torch.compile = lambda: True, aot_eager
    try:
        assert bc.patch_block_compile(model)
    finally:
        bc.torch.cuda.is_available, bc.torch.compile = available, real_compile
grads, times = {}, []
def whole(tensor):
    return (tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor).cpu().clone()
def named():
    towers = ("tower", "visual", "embed_vision", "embed_audio")  # text only: a pipeline leaves them out
    return {
        n: p for n, p in model.named_parameters() if p.requires_grad and not any(t in n for t in towers)
    }
layer_runs = {"asked": 0, "ran": 0}  # checkpointed decoder layers: a recompute runs the function again
def counted(checkpoint):
    import torch.utils.checkpoint as tc
    original = getattr(tc, "_old_checkpoint", None) or tc.checkpoint
    original = getattr(original, "_unsloth_original", original)
    def call(fn, *args, **kwargs):
        def run(*a, **k):
            layer_runs["ran"] += 1
            return fn(*a, **k)
        layer_runs["asked"] += 1
        return checkpoint(run, *args, **kwargs)
    inner = getattr(checkpoint, "func", checkpoint)
    plain = inner is original and getattr(checkpoint, "keywords", {}).get("use_reentrant", True) is False
    if plain or getattr(inner, "_unsloth_original", None) is original:
        call._unsloth_original = original  # the pipeline reads whether it is torch's non-reentrant one
    call.counts = True
    return call
def count_layers():
    name = "_gradient_checkpointing_func"
    for cls in {type(m) for m in model.modules() if name in m.__dict__}:
        def put(self, key, value, _set = cls.__setattr__):  # leaving generation installs a new function
            if key == name and value is not None and not getattr(value, "counts", False):
                value = counted(value)
            _set(self, key, value)
        cls.__setattr__ = put
    for m in model.modules():
        if name in m.__dict__:
            setattr(m, name, m.__dict__[name])
class Record(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        from unsloth.models.pp_schedules import non_reentrant_checkpointing_only
        plain = non_reentrant_checkpointing_only(model)
        count_layers()
        assert non_reentrant_checkpointing_only(model) is plain
    def on_step_begin(self, args, state, control, **kwargs):
        torch.manual_seed(1000 + state.global_step)  # rollouts: the rank that samples has a rank's own seed
    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if gpu:
            torch.cuda.synchronize()
        times.append(time.perf_counter())
        grads[state.global_step] = {n: None if p.grad is None else whole(p.grad) for n, p in named().items()}
evaluated = []
def words(start, n):
    return " ".join(f"t{5 + (start * 37 + j * (start % 7 + 3)) % 100}" for j in range(n))
rows = cfg.get("rows", 16)
def prompt(i):
    return words(i, 4 + i % 5) + " "
def answer(i, shift = 50):
    return words(i + shift, 3 + (i * 7) % 20)
common = dict(
    output_dir = out + "_run", per_device_train_batch_size = 4, gradient_accumulation_steps = 1, max_steps = 3,
    num_train_epochs = 1, learning_rate = 2e-3, lr_scheduler_type = "constant", warmup_steps = 0, logging_steps = 1,
    optim = "adamw_torch", adam_epsilon = 1e-5, weight_decay = 0.0, seed = 3407, report_to = "none",
    save_strategy = "no", fp16 = False, bf16 = False, per_device_eval_batch_size = 4,
    dataset_num_proc = 1,  # KTO pairs its KL completions per map shard
)
if cfg.get("dtype", "float32") != "float32":
    common["bf16"] = torch.cuda.is_bf16_supported(including_emulation = False)
    common["fp16"] = not common["bf16"]
common.update(cfg.get("args", {}))
sft = [dict(prompt = prompt(i), completion = answer(i)) for i in range(rows)]
pairs = [dict(prompt = prompt(i), chosen = answer(i), rejected = answer(i, 90)) for i in range(rows)]
extra = {}
if kind == "sft":
    from trl import SFTConfig as Config, SFTTrainer as Trainer
    data = sft
    common.setdefault("max_length", 128)
elif kind == "dpo":
    from trl import DPOConfig as Config, DPOTrainer as Trainer
    data = pairs
elif kind == "kto":
    from trl import KTOConfig as Config, KTOTrainer as Trainer
    data = [dict(prompt = prompt(i), completion = answer(i), label = i % 3 != 0) for i in range(rows)]
elif kind == "orpo":
    try:
        from trl import ORPOConfig as Config, ORPOTrainer as Trainer
    except ImportError:
        from trl.experimental.orpo import ORPOConfig as Config, ORPOTrainer as Trainer
    data = pairs
elif kind == "cpo":
    try:
        from trl import CPOConfig as Config, CPOTrainer as Trainer
    except ImportError:
        from trl.experimental.cpo import CPOConfig as Config, CPOTrainer as Trainer
    data = pairs
elif kind in ("grpo", "rloo"):
    if kind == "grpo":
        from trl import GRPOConfig as Config, GRPOTrainer as Trainer
    else:
        from trl import RLOOConfig as Config, RLOOTrainer as Trainer
    data = [dict(prompt = prompt(i)) for i in range(rows)]
    def reward(completions, **kwargs):
        texts = [c if isinstance(c, str) else c[0]["content"] for c in completions]
        return [float(sum(int(w[1:]) for w in t.split() if w[1:].isdigit()) % 17) for t in texts]
    extra["reward_funcs"] = [reward]
fields = Config.__dataclass_fields__
common = {k: v for k, v in common.items() if k in fields}
args = Config(**common)
if cfg.get("eval"):
    extra["eval_dataset"] = Dataset.from_list(data[:6])
trainer = Trainer(
    model = model, processing_class = tok, args = args, train_dataset = Dataset.from_list(data), callbacks = [Record()],
    **extra,
)
if cfg.get("fail"):  # the last decoder layer runs out of memory once: in the forward or in the backward
    last = [m for m in model.modules() if type(m).__name__.endswith("DecoderLayer")][-1]
    left = [1]
    class Fail(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.view_as(x)
        @staticmethod
        def backward(ctx, grad):
            if left:
                left.pop()
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
            return grad
    def failing(module, args):
        if os.environ.get("RANK") != str(int(os.environ.get("WORLD_SIZE", 1)) - 1):
            return None
        if cfg["fail"] == "forward":
            if left:
                left.pop()
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
            return None
        return (Fail.apply(args[0]), *args[1:]) if args[0].requires_grad else None
    last.register_forward_pre_hook(failing)
seen = []
collate = trainer.data_collator
def record(examples):
    batch = collate(examples)
    if cfg.get("shared_positions"):  # a user's collator: two documents per row, one row of positions for all
        ids = torch.tensor([list(e["input_ids"][:8]) for e in examples]).view(-1, 16)
        labels = torch.where(torch.arange(16) % 8 == 0, -100, ids)  # the first token of a document has no target
        batch = dict(input_ids = ids, labels = labels, position_ids = torch.arange(8).repeat(2)[None])
    if isinstance(batch, dict) or hasattr(batch, "keys"):
        seen.append({k: tuple(v.shape) for k, v in batch.items() if torch.is_tensor(v)})
    return batch
if kind == "sft":
    trainer.data_collator = record
cut_forwards = 0
if cfg.get("cut"):  # one process whose training batches are cut as the pipeline driver cuts them
    from unsloth.models.pp_driver import _hidden, cut, plan_cuts
    from transformers.modeling_outputs import BaseModelOutputWithPast
    decoder = next(m for m in model.modules() if hasattr(m, "embed_tokens") and hasattr(m, "layers"))
    whole_forward = decoder.forward
    def in_pieces(input_ids = None, **kwargs):
        global cut_forwards
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        if kwargs.get("use_cache") or input_ids is None or {"past_key_values", "inputs_embeds"} & set(kwargs):
            return whole_forward(input_ids = input_ids, **kwargs)
        kwargs["input_ids"], rows = input_ids, input_ids.shape[0]
        cuts = plan_cuts(kwargs, rows, input_ids.shape[1], 4)
        pieces = [_hidden(whole_forward(**part)) for part in cut(kwargs, cuts, rows)]
        cut_forwards += len(pieces) > 1
        dim = 1 if cuts is not None and cuts[0] == "documents" else 0
        return BaseModelOutputWithPast(last_hidden_state = torch.cat(pieces, dim = dim))
    decoder.__dict__["forward"] = in_pieces
if cfg.get("stop"):
    class Stop(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            control.should_training_stop = state.global_step >= cfg["stop"]
    trainer.add_callback(Stop())
prof = None
if cfg.get("compile") and not gpu and "cp=" in os.environ.get("UNSLOTH_PARALLEL", ""):
    from torch.profiler import ProfilerActivity, profile
    prof = profile(activities = [ProfilerActivity.CPU])
    class LastStep(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            if state.global_step == state.max_steps - 1:
                prof.start()
    trainer.add_callback(LastStep())
host_reads = []  # per generated token: the places in our code that read a tensor's value
if cfg.get("host_reads"):
    import traceback
    from torch.utils._python_dispatch import TorchDispatchMode
    ours = tuple(os.path.realpath(p) + os.sep for name in ("unsloth", "unsloth_zoo") for p in sys.modules[name].__path__)
    class Reads(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            if "_local_scalar_dense" in str(func) and host_reads:
                frames = [f for f in traceback.extract_stack() if "/torch/" not in f.filename][:-1]
                # An exchange over gloo copies from the host anyway: only the last frames are the reader.
                near = [f for f in frames[-2:] if os.path.realpath(f.filename).startswith(ours)]
                if near:
                    host_reads[-1].append(f"{os.path.basename(near[-1].filename)}:{near[-1].name}")
            return func(*args, **(kwargs or {}))
    def token(module, args, kwargs):
        ids = kwargs.get("input", args[0] if args else None)
        if ids is not None and ids.shape[-1] == 1 and not torch.is_grad_enabled():
            host_reads.append([])
    for m in model.modules():
        if isinstance(getattr(m, "embed_tokens", None), torch.nn.Module):
            m.embed_tokens.register_forward_pre_hook(token, with_kwargs = True)
    Reads().__enter__()
tool_answers = []
if cfg.get("tools"):  # what each process that generates would read from a tool that answers differently in each
    share, generate = trainer._tool_call_loop.__func__.__globals__["_unsloth_same_tool_results"], trainer._generate
    def asked(*args, **kwargs):
        own = [[("tool", "answer of rank " + os.environ.get("RANK", "0"))]]
        tool_answers.append(share(trainer, own, 0)[0][0][0][1])
        return generate(*args, **kwargs)
    trainer._generate = asked
trainer.train(resume_from_checkpoint = cfg.get("resume"))
if prof is not None:
    prof.stop()
    exchanges = [1 for e in prof.events() if e.name.endswith(":all_to_all")]
evals = {}
predict = trainer.prediction_step
def prediction_step(model, inputs, *a, **k):
    evaluated.append({n: tuple(v.shape) for n, v in inputs.items() if torch.is_tensor(v)})
    return predict(model, inputs, *a, **k)
trainer.prediction_step = prediction_step
if cfg.get("eval"):
    evals = {k: v for k, v in trainer.evaluate().items() if isinstance(v, float) and "runtime" not in k and "per_second" not in k}
if cfg.get("save") == "model":
    from unsloth.save import patch_saving_functions
    patch_saving_functions(model)  # a CPU load leaves it out
    model.save_pretrained(out + "_saved")
elif cfg.get("save"):
    trainer.save_model(out + "_saved")
stage = getattr(trainer, "_unsloth_pipeline_parallel", None)
log = [x for x in trainer.state.log_history if "loss" in x]
from unsloth.models._block_compile import get_block_compile_stats
torch.save(
    dict(
        exchanges = len(exchanges), times = times, low_bases = sum("_unsloth_fp8_lora" in m.__dict__ for m in model.modules()),
        compiled = {k: dict(v) for k, v in get_block_compile_stats().items()},
        layer_modes = [m.__dict__.get("_unsloth_block_mode") for m in model.modules() if getattr(type(m).forward, "_unsloth_block_compiled", False)],
        layer_runs = layer_runs, cut_forwards = cut_forwards, host_reads = host_reads, tool_answers = tool_answers,
        loss = [x["loss"] for x in log], log = log, grads = grads, evals = evals, seen = seen, evaluated = evaluated,
        weights = {n: whole(p.detach()) for n, p in named().items()},
        stage = str(stage), fold = dict(getattr(stage, "__dict__", {}).get("_unsloth_fold_stats") or {}),
        driver = dict(getattr(stage, "__dict__", {}).get("_unsloth_driver_stats") or {}),
        packing = bool(getattr(trainer.args, "packing", False)), padding_free = bool(getattr(trainer.args, "padding_free", False)),
    ),
    out + "." + os.environ.get("RANK", "0"),
)
if torch.distributed.is_available() and torch.distributed.is_initialized():
    torch.distributed.destroy_process_group()  # else a gloo thread still running at exit can abort the process
"""


@functools.cache
def _warm():
    from tests._shared.warm_script import WarmScripts

    folder = tempfile.TemporaryDirectory()
    # Four ranks and the run of one process stay: about 0.6 GB each.
    warm = WarmScripts(folder.name, ("unsloth", "datasets", "unsloth.models.pp_driver"), most = 5)
    atexit.register(folder.cleanup)
    atexit.register(warm.close)  # runs first
    return warm


def two_cards():
    """CUDA_VISIBLE_DEVICES for two pipeline ranks; one GPU is shared only with PP_TEST_SHARE_GPU=1."""
    if not torch.cuda.is_available():
        return None
    if torch.cuda.device_count() >= 2:
        return "0,1"
    return "0" if os.environ.get("PP_TEST_SHARE_GPU") == "1" else None


def checkpoint(
    family,
    path,
    layers = 4,
    **wide,
):
    import transformers

    from tests.test_pp_moe_checkpoint_gloo import _checkpoint

    if family in MOE:
        return _checkpoint(family, path)
    _checkpoint("qwen3_moe", path)  # its tokenizer
    os.unlink(os.path.join(path, "model.safetensors"))
    if family in MULTIMODAL:
        from tests import _tiny_mm

        model = _tiny_mm.build(family, layers, lora = False)
        model.generation_config = transformers.GenerationConfig(
            pad_token_id = 1, eos_token_id = 2, bos_token_id = 3
        )
        model.save_pretrained(path)
        open(os.path.join(path, "words"), "w").close()
        return path
    prefix, extra = DENSE[family]
    extra = {k: v for k, v in extra.items() if v is not None}
    torch.manual_seed(0)
    config = getattr(
        transformers, prefix + ("TextConfig" if family == "gemma3_text" else "Config")
    )(
        vocab_size = 128,
        num_hidden_layers = layers,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        pad_token_id = 1,
        eos_token_id = 2,
        bos_token_id = 3,
        **{
            "tie_word_embeddings": False,
            "max_position_embeddings": 256,
            "hidden_size": 64,
            "intermediate_size": 64,
            **extra,
            **wide,
        },
    )
    model = getattr(transformers, prefix + "ForCausalLM")(config)
    model.save_pretrained(path)
    return path


def moe_layer_modes(arch = ""):
    if arch in ("deepseek_v41", "nemochonk"):
        return (False,)
    import torch
    return (
        (False, True) if tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 13) else (False,)
    )


def ran_compiled(results, compiled):
    for res in results:
        blocks = res["compiled"].values()
        assert any(b["compiled"] for b in blocks) == compiled, res["compiled"]
        for b in blocks:
            assert not b["fallback"] + b["recompile_limit"] + b["compile_error"], res["compiled"]


def train(
    tmp,
    name,
    path,
    layout = "",
    world = 1,
    env = None,
    timeout = 900,
    gpus = "",
    start = None,
    **cfg,
):
    drop = (
        "UNSLOTH_ALLOW_CPU",
        "UNSLOTH_FORCE_CPU",
        "UNSLOTH_DISABLE_CPU_FALLBACK",
        "UNSLOTH_FSDP2",
        "UNSLOTH_COMPILE_DISABLE",  # an earlier test's import of unsloth on a CPU leaves it at 1
        "ACCELERATE_MIXED_PRECISION",  # a trainer config built earlier in this process leaves bf16 there
    )
    full = {k: v for k, v in os.environ.items() if k not in drop and not k.startswith("UNSLOTH_P")}
    full.update(
        CUDA_VISIBLE_DEVICES = gpus,
        HIP_VISIBLE_DEVICES = "",
        TEST_REPO = REPO,
        PYTHONPATH = os.pathsep.join([REPO, *filter(None, [os.environ.get("PYTHONPATH")])]),
        UNSLOTH_CPU_LOAD_IN_4BIT = "1",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_CPU_AUTO_GC = "0",  # a tiny model fits in RAM, and checkpointing would be turned off
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        TOKENIZERS_PARALLELISM = "false",
        **(env or {}),
    )
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        full.pop(key, None)
    if world > 1:
        from tests._rendezvous_port import free_port

        port = free_port()
        full.update(
            UNSLOTH_PARALLEL = layout,
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = str(port),
            WORLD_SIZE = str(world),
            LOCAL_WORLD_SIZE = str(world),
        )
        if cfg.get("compile") and "cp=" not in layout:  # too few steps to compile by default
            full.setdefault("UNSLOTH_BLOCK_COMPILE", "1")
    script, out = os.path.join(tmp, "run.py"), os.path.join(tmp, name)
    with open(script, "w") as f:
        f.write(RUN)
    asked_gc = cfg.get("gc") in (True, "unsloth")
    cfg = json.dumps(
        {
            "path": path,
            "out": out,
            "words": os.path.exists(os.path.join(path, "words")),
            "targets": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
            **cfg,
        }
    )
    # More ranks than the warm processes that stay would close each other's.
    if start is None and not gpus and sys.platform == "linux" and world <= 4:
        start = _warm().start  # importing Unsloth takes most of a tiny run
    logs, procs = [], []
    cards = gpus.split(",") if gpus else []
    share = world > len(cards) > 0  # several ranks per card: correctness only
    if share:
        full.update(NCCL_MULTI_RANK_GPU_ENABLE = "1", LOCAL_WORLD_SIZE = "1")
    for rank in range(world):
        ranked = full
        if world > 1:
            ranked = dict(full, RANK = str(rank), LOCAL_RANK = "0" if share else str(rank))
        if share:
            ranked["CUDA_VISIBLE_DEVICES"] = cards[rank * len(cards) // world]
        logs.append(open(f"{out}.{rank}.log", "w+"))
        if start is not None:
            procs.append(start(script, [cfg], ranked, tmp, logs[-1].name))
            continue
        procs.append(
            subprocess.Popen(
                [sys.executable, script, cfg],
                env = ranked,
                cwd = tmp,
                stdout = logs[-1],
                stderr = subprocess.STDOUT,
            )
        )
    codes = []
    try:
        for p in procs:
            codes.append(p.wait(60 if any(codes) else timeout))
    except subprocess.TimeoutExpired:
        codes.append("timeout")
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        text = []
        for log in logs:
            log.seek(0)
            whole = log.read()
            first = whole.find("Traceback (most recent call last)")
            text.append((whole[first:][:5000] + "\n...\n" if first >= 0 else "") + whole[-6000:])
            log.close()
    written = [os.path.exists(f"{out}.{rank}") for rank in range(world)]
    assert codes == [0] * world, f"{codes}, results written {written}\n" + "\n=== next rank\n".join(
        text
    )
    results = [torch.load(f"{out}.{rank}", weights_only = False) for rank in range(world)]
    if asked_gc and not gpus:
        for res in results:  # every layer really ran again in the backward
            assert res["layer_runs"]["ran"] > res["layer_runs"]["asked"] > 0, res["layer_runs"]
    return results


def close(
    got,
    want,
    limit,
    what = "",
):
    """Largest difference of any tensor, relative to the norm of all of them."""
    assert set(got) == set(want), (what, sorted(set(got) ^ set(want))[:8])
    scale = sum(float(t.double().square().sum()) for t in want.values() if t is not None) ** 0.5
    for name, tensor in want.items():
        assert (got[name] is None) == (tensor is None), (what, name)
        if tensor is not None:
            error = float((got[name] - tensor).norm())
            assert error <= limit * scale, (what, name, error, scale)


def merged(
    ranks,
    key,
    step = None,
):
    out = {}
    for res in ranks:
        part = res[key] if step is None else res[key][step]
        for name in set(out) & set(part):  # peers of one stage hold the same numbers
            mine, theirs = out[name], part[name]
            assert (mine is None) == (theirs is None), name
            if mine is not None:  # CUDA adds an embedding's gradients in any order: not bitwise
                assert (mine - theirs).norm() <= 1e-6 * theirs.norm(), name
        out.update(part)
    return out


def same_training(
    ranks,
    one,
    limit = 2e-5,
    loss = 1e-5,
):
    """`limit`: one number, or one per update, the last for the weights too."""
    import pytest

    limits = limit if isinstance(limit, tuple) else (limit,)

    assert one["loss"]
    for res in ranks:
        assert res["loss"] == pytest.approx(one["loss"], abs = loss)
        # The last stage sends no logits: evaluation returns the loss alone.
        for key in set(res["evals"]) & set(one["evals"]):
            assert res["evals"][key] == pytest.approx(one["evals"][key], abs = 10 * loss), key
        assert ("eval_loss" in res["evals"]) == ("eval_loss" in one["evals"])
    assert one["grads"]
    for step, want in one["grads"].items():
        allowed = limits[min(step, len(limits) - 1)]
        close(merged(ranks, "grads", step), want, allowed, f"gradients of step {step}")
    close(merged(ranks, "weights"), one["weights"], limits[-1], "weights")


GRPO = dict(
    num_generations = 4,
    max_completion_length = 12,
    max_prompt_length = 64,
    temperature = 1.0,
    learning_rate = 1e-2,
    beta = 0.1,
    router_aux_loss_coef = 0.0,  # Unsloth's GRPO forms none; its one-process CPU scorer would
)


def same_logs(
    ranks,
    one,
    limit = 1e-3,
):
    import pytest
    for res in ranks:
        assert len(res["log"]) == len(one["log"])
        for step, (got, want) in enumerate(zip(res["log"], one["log"])):
            for key, value in want.items():
                if step == 0 and key == "rewards/accuracies":
                    continue  # before the first update every pair ties, up to rounding
                # Only one-process GRPO logs entropy, through Unsloth's CPU scorer.
                if (
                    isinstance(value, float)
                    and "time" not in key
                    and (key in got or key != "entropy")
                ):
                    assert got[key] == pytest.approx(value, abs = limit, rel = limit), key
