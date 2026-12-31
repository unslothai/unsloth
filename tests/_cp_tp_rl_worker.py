# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import faulthandler
import inspect
import json
import os
import sys

faulthandler.dump_traceback_later(int(os.environ.get("CP_TP_STACKS_AFTER", "600")), exit = True)

out, root, kind, per_device, arch = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    int(sys.argv[4]),
    sys.argv[5],
)
run = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
four, full, compiled = (bool(run.get(k)) for k in ("four", "full", "compile"))
layers = run.get("layers")  # None: the fewest that two cards need
if compiled:
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("UNSLOTH_FORCE_CPU", "1")
sys.path.insert(0, root)

import unsloth  # noqa: E402
from unsloth import FastLanguageModel, FastModel  # noqa: E402
from unsloth import context_parallel as cp  # noqa: E402
from unsloth.models import pp_native  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import transformers  # noqa: E402
from datasets import Dataset  # noqa: E402

assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
torch.set_num_threads(1)
rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
cp.DEVICE_TYPE_TORCH = "cpu"
_cpu_route = sys.modules.get("unsloth._cpu_init")
if _cpu_route is not None and hasattr(_cpu_route, "_refuse_cpu_cp"):
    # The CPU route refuses RL context parallel; these ranks stand in for GPUs.
    _cpu_route._refuse_cpu_cp = lambda *a, **k: None
if world > 1 and not dist.is_initialized():
    dist.init_process_group("gloo")

vlm = arch.partition("mm:")[2]
own_layers = vlm or arch in (
    "nemochonk",
    "deepseek_v41",
)
Loader = FastModel if own_layers else FastLanguageModel
fixture = os.path.join(out, "tiny")
if not os.path.isdir(fixture):
    from tokenizers import Tokenizer, models, pre_tokenizers

    V = 512
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, V)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    words = transformers.PreTrainedTokenizerFast(
        tokenizer_object = backend,
        pad_token = "<pad>",
        bos_token = "<s>",
        eos_token = "</s>",
        unk_token = "<unk>",
        model_input_names = ["input_ids", "attention_mask"],
    )
    torch.manual_seed(0)
    shape = dict(
        vocab_size = V,
        hidden_size = 64,
        num_hidden_layers = layers or 2,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        head_dim = 16,
        intermediate_size = 128,
        max_position_embeddings = 128,
        bos_token_id = 1,
        eos_token_id = 2,
        pad_token_id = 0,
        tie_word_embeddings = False,
    )
    if four:  # bitsandbytes packs 64 weights per scale, also in each rank's row share
        shape.update(hidden_size = 128, head_dim = 32, intermediate_size = 256)
    if arch.endswith("Moe"):
        shape.update(moe_intermediate_size = 64, num_experts = 4, num_experts_per_tok = 2)
        shape.update(output_router_logits = False, router_aux_loss_coef = 0.0)
    if vlm:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import _tiny_mm

        _tiny_mm.VOCAB = V
        tiny = _tiny_mm.build(
            vlm,
            layers = layers or (3 if vlm.startswith("qwen4") else 2),
            lora = False,
            wide = four or bool(layers),  # four cards need four linear attention heads
        )
        for key, value in vars(tiny.config).items():
            if key.endswith(("_token_id", "_token_index")) and value in range(120, 125):
                setattr(tiny.config, key, value + 380)
        tiny.save_pretrained(fixture)
    elif own_layers:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import _tiny_own_layers
        _tiny_own_layers.save(arch, fixture, words, V, wide = four, heads = 4 if layers else 2)
    else:
        config = getattr(transformers, arch + "Config")(**shape)
        getattr(transformers, arch + "ForCausalLM")(config).save_pretrained(fixture)
    words.save_pretrained(fixture)

if four:
    os.environ["UNSLOTH_CPU_LOAD_IN_4BIT"] = "1"
    from unsloth_zoo.temporary_patches.common import TEMPORARY_PATCHES
    for patch in list(TEMPORARY_PATCHES):
        patch()
if run.get("gc"):
    os.environ["UNSLOTH_DISABLE_PINNED_MEMORY"] = "1"
    os.environ["UNSLOTH_DISABLE_DOUBLE_BUFFER"] = "1"
    os.environ["UNSLOTH_CPU_AUTO_GC"] = "0"  # else checkpointing is turned off
from trl import SFTConfig as _Config  # noqa: E402

config_aux = None
if "router_aux_loss_coef" in run.get("args", {}) and not hasattr(_Config, "router_aux_loss_coef"):
    # TRL < 1: the model's config turns it on, and its reentrant checkpointing is refused with it.
    config_aux = run["args"].pop("router_aux_loss_coef")
    run["gc"] = False
gc = run.get("gc", False)
if vlm:  # The CPU backend prefers the text-only class, which reads config differently.
    from unsloth_zoo.cpu import loader as cpu_loader
    def full_model(name, load_kwargs, kwargs):
        config = transformers.AutoConfig.from_pretrained(name)
        return cpu_loader._image_text_from_pretrained(name, config, load_kwargs, kwargs)

    cpu_loader._causal_lm_from_pretrained = full_model
if run.get("rewritten"):
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
    from unsloth.models._utils import unsloth_compile_transformers
    unsloth_compile_transformers(
        torch.float32, fixture, [run["rewritten"]], fast_residual_stream = False
    )
model, tok = Loader.from_pretrained(
    model_name = fixture,
    max_seq_length = 64,
    dtype = torch.float32,
    load_in_4bit = four,
    full_finetuning = full,
    use_gradient_checkpointing = gc,
)
forwards = [
    os.path.basename(fn.__code__.co_filename) for fn in pp_native._forward_candidates(model)
]
if config_aux is not None:
    for config in (model.config, model.config.get_text_config()):
        config.output_router_logits = True
    model.config.router_aux_loss_coef = model.router_aux_loss_coef = config_aux
if vlm:
    assert type(model).__name__.endswith("ForConditionalGeneration"), type(model)
if full:
    for name, p in model.named_parameters():
        if any(part in name for part in ("vision", "visual", "audio")):
            p.requires_grad_(False)
if not full:
    targets = "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj".split()
    if arch == "Phi3":
        targets = "qkv_proj o_proj gate_up_proj down_proj".split()
    where = {} if own_layers else dict(target_modules = targets)
    if vlm:
        where = dict(finetune_vision_layers = False)
    if run.get("attention_only"):
        where = where | (
            dict(finetune_mlp_modules = False) if own_layers else dict(target_modules = targets[:4])
        )
    model = Loader.get_peft_model(
        model,
        r = 8,
        lora_alpha = 16,
        **where,
        use_gradient_checkpointing = gc,
        random_state = 0,
    )
if run.get("save"):  # as the GPU loaders do, before the layout wraps save_pretrained
    from unsloth.save import patch_saving_functions
    patch_saving_functions(model)
if compiled:  # aot_eager stands in for inductor, which needs a GPU
    from unsloth.models import _block_compile

    from torch._dynamo.backends.debugging import aot_eager as eager_backend, boxed_nop
    from torch._inductor.fx_passes.post_grad import view_to_reshape

    real_compile, available = torch.compile, torch.cuda.is_available

    def views_as_reshapes(graph, inputs):
        view_to_reshape(graph)  # as inductor does: saved tensors may have another stride
        return boxed_nop(graph, inputs)

    def like_inductor(graph, inputs):
        return eager_backend(
            graph, inputs, fw_compiler = views_as_reshapes, bw_compiler = views_as_reshapes
        )

    def aot_eager(fn, **kwargs):
        kwargs.pop("options", None)
        return real_compile(
            fn, **{**kwargs, "backend": os.environ.get("CP_TP_BACKEND") or like_inductor}
        )

    _block_compile.torch.cuda.is_available = lambda: True
    _block_compile.torch.compile = aot_eager
    try:
        # DeepSeek-V4.1 attention stays eager under context parallel.
        patched = _block_compile.patch_block_compile(model)
        assert bool(patched) == (arch != "deepseek_v41" or world == 1), patched
    finally:
        _block_compile.torch.cuda.is_available = available
        _block_compile.torch.compile = real_compile
from unsloth.models import ep_native, tp_native  # noqa: E402

if own_layers:
    tok = transformers.PreTrainedTokenizerFast.from_pretrained(fixture)

common = dict(
    output_dir = os.path.join(out, f"{kind}_{world}"),
    use_cpu = True,
    fp16 = False,
    bf16 = False,
    per_device_train_batch_size = per_device,
    gradient_accumulation_steps = 1,
    max_steps = 2,
    gradient_checkpointing = bool(gc),
    learning_rate = 1e-3,
    adam_epsilon = 1e-4,
    lr_scheduler_type = "constant",
    warmup_steps = 0,
    weight_decay = 0.0,
    optim = "adamw_torch",
    report_to = "none",
    save_strategy = "no",
    logging_steps = 1,
    seed = 321,
    disable_tqdm = True,
)
common.update(run.get("args", {}))
seen, exchanges = set(), []
from unsloth.utils import ulysses_hybrid  # noqa: E402

original_ulysses = ulysses_hybrid._ulysses_hf_attention


def counted(*args, **kwargs):
    exchanges.append(1)
    return original_ulysses(*args, **kwargs)


if not compiled:  # A counter in a compiled layer adds a guard.
    ulysses_hybrid._ulysses_hf_attention = counted
    from unsloth.utils import ulysses_deepseek_v41, ulysses_nemochonk, ulysses_qwen4
    for module, name in (
        (ulysses_hybrid, "ulysses_gated_delta_forward"),
        (ulysses_qwen4, "ulysses_qwen4_attention_forward"),
        (ulysses_nemochonk, "_with_earlier_shards"),
        (ulysses_deepseek_v41, "context_parallel_deepseek_v41_forward"),
    ):

        def counted_mixer(
            *args,
            _original = getattr(module, name),
            **kwargs,
        ):
            exchanges.append(1)
            return _original(*args, **kwargs)

        setattr(module, name, counted_mixer)
grpo = kind in ("grpo", "server")


def trl_classes(name):
    import trl
    if not hasattr(trl, f"{name}Trainer"):
        trl = importlib.import_module(f"trl.experimental.{name.lower()}")
    return getattr(trl, f"{name}Config"), getattr(trl, f"{name}Trainer")


if kind == "sft":
    from trl import SFTConfig, SFTTrainer
    class Trainer(SFTTrainer):
        def _get_train_sampler(self, *args, **kwargs):
            return torch.utils.data.SequentialSampler(self.train_dataset)

    trainer = Trainer(
        model = model,
        args = SFTConfig(**common, max_length = 64),
        train_dataset = Dataset.from_list(
            [
                {
                    "prompt": " ".join(f"w{100 + 7 * k + j}" for j in range(3 + k % 4)),
                    "completion": " " + " ".join(f"w{200 + 5 * k + j}" for j in range(4 + k % 5)),
                }
                for k in [*range(16)] * run.get("repeat", 1)
            ]
        ),
        processing_class = tok,
    )
elif kind == "kto":
    KTOConfig, KTOTrainer = trl_classes("KTO")
    # Rows by length: KTO's own sampler would differ between one process and replicas.
    rows = [
        {
            "prompt": " ".join(f"w{100 + 7 * k + j}" for j in range(3 + k % 4)),
            "completion": " " + " ".join(f"w{200 + 5 * k + j}" for j in range(4 + k % 5)),
            "label": k % 2 == 0,
        }
        for k in range(16)
    ]

    class Trainer(KTOTrainer):
        def _get_train_sampler(self, *args, **kwargs):
            return torch.utils.data.SequentialSampler(self.train_dataset)

    trainer = Trainer(
        model = model,
        args = KTOConfig(**common, max_length = 64),
        train_dataset = Dataset.from_list(rows),
        processing_class = tok,
    )
elif kind in ("dpo", "orpo"):
    DPOConfig, DPOTrainer = trl_classes(kind.upper())
    rows = [
        {
            "prompt": " ".join(f"w{100 + 7 * k + j}" for j in range(3 + k % 4)),
            "chosen": " " + " ".join(f"w{200 + 5 * k + j}" for j in range(4 + k % 5)),
            "rejected": " " + " ".join(f"w{300 + 3 * k + j}" for j in range(6 - k % 3)),
        }
        for k in range(16)
    ]

    class Trainer(DPOTrainer):
        def _get_train_sampler(self, *args, **kwargs):
            return torch.utils.data.SequentialSampler(self.train_dataset)

    trainer = Trainer(
        model = model,
        **({"ref_model": None} if kind == "dpo" else {}),
        args = DPOConfig(**common, beta = 0.5, max_length = 64),
        train_dataset = Dataset.from_list(rows),
        processing_class = tok,
    )
else:
    from trl import GRPOConfig, GRPOTrainer

    rewarded, generated, answers = [], [], {}
    served, synced = [], []
    server = kind == "server"

    def completion(prompt, nth):
        seed = sum(map(ord, prompt)) * 10 + nth
        g = torch.Generator().manual_seed(seed)
        return torch.randint(4, 500, (4 + seed % 5,), generator = g).tolist()

    one_x = importlib.util.find_spec("trl.generation") is not None

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def init_communicator(self, *args, **kwargs):
            pass

        def generate(self, prompts, n, **kwargs):
            served.append(len(prompts) * n)
            rows = [completion(str(p), i) for p in prompts for i in range(n)]
            return {
                "prompt_ids": [p if isinstance(p, list) else tok(p)["input_ids"] for p in prompts],
                "completion_ids": rows,
                "logprobs": [[[-1.0] if one_x else 0.0 for _ in row] for row in rows],
                "logprob_token_ids": [[[t] for t in row] for row in rows],
            }

        def update_named_param(self, name, tensor):
            synced.append(name)

        def update_named_params(self, metadata, params):
            synced.extend(name for name, _ in params)

        def get_server_info(self):
            return {
                "model_config": {
                    "logprobs_mode": "processed_logprobs",
                    "return_sampling_mask": False,
                },
                # TRL >= 1.21 asks whether the server takes adapters: this one takes merged weights.
                "lora_config": None,
                "parallel_config": {"data_parallel_size": 1},
            }

        def reset_prefix_cache(self):
            pass

        def reset_encoder_cache(self):
            pass

    if server:
        module = sys.modules[GRPOTrainer.__mro__[1].__module__]
        owners = {
            module,
            sys.modules[GRPOTrainer.__module__],
            sys.modules["trl.trainer.grpo_trainer"],
        }
        try:
            owners.add(importlib.import_module("trl.generation.vllm_generation"))
        except ImportError:
            pass
        for owner in owners:
            owner.VLLMClient = Client
            owner.is_vllm_available = lambda min_version = None: min_version is None
        torch.cuda.current_device = lambda: 0

    def reward(prompts, completions, completion_ids, **kwargs):
        rewarded.append(len(completion_ids))
        return [float(sum(ids) % 17) / 17.0 for ids in completion_ids]

    kwargs = dict(
        common,
        use_vllm = server,
        **({"vllm_mode": "server"} if server else {}),
        beta = 0.0,
        num_generations = 2,
        max_completion_length = 8,
        shuffle_dataset = False,
        scale_rewards = "group",
    )
    if "max_prompt_length" in GRPOConfig.__dataclass_fields__:
        kwargs["max_prompt_length"] = 16
    trainer = GRPOTrainer(
        model = model,
        reward_funcs = reward,
        processing_class = tok,
        args = GRPOConfig(**kwargs),
        train_dataset = Dataset.from_list(
            [{"prompt": f"w{100 + k} w{200 + k} w{300 + k}"} for k in range(16)]
        ),
    )
    single_turn = trainer._generate_single_turn
    # TRL 1.x returns completions first; older versions after the prompts.
    place = 0 if "prompt_ids" in inspect.signature(single_turn).parameters else 1

    def recorded(prompts, *args, **kwargs):
        generated.append(len(prompts))
        # Samples depend on the process split, so completions are replaced.
        out = list(single_turn(prompts, *args, **kwargs))
        completions, seen_prompts = out[place], {}
        for i, answer in enumerate(completions):
            prompt = str(prompts[i * len(prompts) // len(completions)])
            answers.setdefault(prompt, []).append([int(token) for token in answer])
        for i in range(len(completions)):
            prompt = str(prompts[i * len(prompts) // len(completions)])
            nth = seen_prompts[prompt] = seen_prompts.get(prompt, -1) + 1
            row = completion(prompt, nth)
            completions[i] = torch.tensor(row) if isinstance(completions[i], torch.Tensor) else row
        return tuple(out)

    if not server:
        trainer._generate_single_turn = recorded

grads = {}


class Grab(transformers.TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if grads:
            return
        layouts = tp_native._param_layouts(trainer.model)
        for name, p in trainer.model.named_parameters():
            if p.requires_grad and p.grad is not None:
                g = p.grad
                if hasattr(g, "full_tensor"):  # a shard of a fused layer holds parts of both halves
                    g = tp_native._full(g, p, layouts.get(id(p)))
                elif hasattr(p, ep_native._EP):
                    g = ep_native._gather_expert(p, ep_native._mesh(model).get_group(), g)
                grads[name.replace("module.", "").replace("_orig_mod.", "")] = g.detach().clone()


trainer.add_callback(Grab())
embed = trainer.model.get_input_embeddings()
embed.register_forward_pre_hook(
    lambda m, a: seen.add(int(a[0].shape[-1])) if torch.is_grad_enabled() else None
)
from unsloth.utils import compile_counters  # noqa: E402

before = compile_counters.snapshot()
layer_runs = {"asked": 0, "ran": 0}


def recomputes_counted(checkpoint):
    def call(fn, *args, **kwargs):
        def run_layer(*a, **k):
            layer_runs["ran"] += 1
            return fn(*a, **k)

        layer_runs["asked"] += 1
        return checkpoint(run_layer, *args, **kwargs)

    call.counts = True
    return call


def compute_loss(
    *args,
    _original = trainer.compute_loss,
    **kwargs,
):
    # GRPO sets new checkpoint functions after each rollout.
    for module in trainer.model.modules():
        checkpoint = module.__dict__.get("_gradient_checkpointing_func")
        if checkpoint is not None and not getattr(checkpoint, "counts", False):
            module._gradient_checkpointing_func = recomputes_counted(checkpoint)
    return _original(*args, **kwargs)


if arch == "deepseek_v41":
    from unsloth_zoo.temporary_patches import deepseek_v41 as own_replay
    pick = own_replay._non_reentrant_checkpoint
    own_replay._non_reentrant_checkpoint = lambda layer = None: recomputes_counted(pick(layer))
else:
    trainer.compute_loss = compute_loss
if compiled and "cp=" in os.environ.get("UNSLOTH_PARALLEL", ""):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities = [ProfilerActivity.CPU]) as prof:
        trainer.train()
    exchanges = [1 for e in prof.events() if e.name.endswith((":all_to_all", ":all_gather"))]
else:
    trainer.train()
compile_used = compile_counters.since(before)
if run.get("save"):
    trainer.model.save_pretrained(os.path.join(out, f"adapter_{world}"))
    if dist.is_initialized():
        dist.barrier()
after = None
if run.get("generate_after"):
    batch = {k: torch.tensor([[104, 204, 304]]) for k in ("input_ids",)}
    batch["attention_mask"] = torch.ones(1, 3, dtype = torch.long)
    greedy = dict(max_new_tokens = 8, do_sample = False)
    from unsloth.models import tp_replica
    from unsloth.models.llama import (
        FastLlamaModel,
    )  # CPU loader's for_inference gathers nothing

    after = dict(refused = [])
    if world > 1:  # one rank out of room: all stop, model still works
        free_bytes = tp_replica._free_bytes
        if dist.get_rank() == 1:
            tp_replica._free_bytes = lambda device: (0, "free")
        for call in (
            lambda: trainer.model.generate(**batch, **greedy),
            lambda: FastLlamaModel.for_inference(trainer.model),
        ):
            try:
                call()
            except RuntimeError as error:
                after["refused"].append(str(error))
        tp_replica._free_bytes = free_bytes
    after["plain"] = trainer.model.generate(**batch, **greedy).tolist()
    FastLlamaModel.for_inference(trainer.model)
    after["whole"] = [tp_replica.replica_active(trainer.model)]
    after["inference"] = trainer.model.generate(**batch, **greedy).tolist()
    saved = os.path.join(out, f"saved_{world}")
    from unsloth.save import patch_saving_functions

    patch_saving_functions(trainer.model)
    trainer.model.save_pretrained(saved)
    if dist.is_initialized():
        dist.barrier()
    from safetensors.torch import load_file

    after["saved"] = load_file(os.path.join(saved, "adapter_model.safetensors"))
    after["whole"].append(tp_replica.replica_active(trainer.model))
    FastLlamaModel.for_inference(trainer.model)
    after["loss"] = []
    for _ in range(2):
        loss = trainer.model(**batch, labels = batch["input_ids"]).loss
        loss.backward()
        after["loss"].append(float(loss))
        after["whole"].append(tp_replica.replica_active(trainer.model))
        trainer.model.zero_grad()
is_tp = tp_native.is_tensor_parallel(trainer.model)
if is_tp:
    state = tp_native.tp_full_state_dict(trainer.model, adapters_only = not full)
elif ep_native.is_expert_parallel(trainer.model):
    state = ep_native.ep_full_adapter_state_dict(trainer.model)
else:
    state = trainer.model.state_dict()
state = {
    k.replace("module.", "").replace("_orig_mod.", ""): (
        v.full_tensor() if hasattr(v, "full_tensor") else v
    )
    .detach()
    .clone()
    for k, v in state.items()
    if full or "lora_" in k
}
query = __import__("unsloth.parallel_capabilities", fromlist = ["x"]).query_from(
    None, type(trainer), trainer.model, trainer.args
)
manager = getattr(trainer, "_context_parallel_manager", None)
torch.save(
    dict(
        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h],
        norms = [h["grad_norm"] for h in trainer.state.log_history if "grad_norm" in h],
        grads = grads,
        state = state,
        is_tp = is_tp,
        is_ep = ep_native.is_expert_parallel(trainer.model),
        stage = str(getattr(trainer, "_unsloth_pipeline_parallel", None)),
        four_bit = sum(type(m).__name__ == "Linear4bit" for m in trainer.model.modules()),
        four_bit_experts = sum(
            type(p).__name__ == "Params4bit" and "experts" in n
            for n, p in trainer.model.named_parameters()
        ),
        compile = compile_used,
        blocks_compiled = sum(
            1 for m in trainer.model.modules() if m.__dict__.get("_unsloth_block_checked")
        ),
        forwards = forwards,
        ran = dict(
            mode = query.mode,
            compile = query.compile,
            memory = query.memory,
            packing = query.packing,
            expert_lora = query.expert_lora,
            router_aux_loss = query.router_aux_loss,
        ),
        layer_runs = layer_runs,
        driver = dict(
            getattr(getattr(trainer, "_unsloth_pipeline_parallel", None), "__dict__", {}).get(
                "_unsloth_driver_stats"
            )
            or {}
        ),
        seen = sorted(seen),
        exchanges = len(exchanges),
        cp_group = None if manager is None else sorted(manager.mesh.mesh.flatten().tolist()),
        generated = generated if grpo else None,
        rewarded = rewarded if grpo else None,
        answers = answers if grpo else None,
        after = after,
        served = (served, len(synced)) if grpo else None,
        metrics = {
            k: v
            for h in trainer.state.log_history
            for k, v in h.items()
            if k in ("reward", "rewards/reward/mean", "rewards/reward/std", "num_tokens")
        },
        total_batch = trainer.get_total_train_batch_size(trainer.args),
    ),
    os.path.join(out, f"{kind}_{world}_{rank}.pt"),
)
if dist.is_initialized():
    dist.barrier()
    dist.destroy_process_group()
