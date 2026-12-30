# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import inspect
import json
import os
import re
import subprocess
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STEPS, N_LAYERS = 4, 3
_VLMS = ("gemma4_moe", "muse_glimmer", "qwen4_moe", "qwen4_exp")
_OWN_LAYERS = ("nemochonk", "deepseek_v41")
_TORCH = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA GPU"),
]
_LAUNCH_ENV = re.compile(
    r"^(UNSLOTH_(PARALLEL|FSDP2|(TP|CP|PP|EP)_SIZE).*|RANK|LOCAL_RANK|WORLD_SIZE|MASTER_.*)$"
)


def _share_cards():
    """Gloo stages all_to_all on the host: NCCL refuses two or more ranks per card."""
    import torch.distributed as dist

    dist.init_process_group("gloo")
    exchange = dist.all_to_all_single

    def staged(
        output,
        input,
        output_split_sizes = None,
        input_split_sizes = None,
        group = None,
        async_op = False,
    ):
        host = torch.empty_like(output, device = "cpu")
        exchange(host, input.contiguous().cpu(), output_split_sizes, input_split_sizes, group)
        output.copy_(host)

    dist.all_to_all_single = staged


def _completions(trainer):
    """GRPO samples depend on the row split, so prompt and place in group decide each completion."""
    generate = trainer._generate_single_turn
    # TRL 1.x takes prompt token ids and returns the completions first; older versions put them after the prompts.
    place = 0 if "prompt_ids" in inspect.signature(generate).parameters else 1

    def decided(prompts, *args, **kwargs):
        out = list(generate(prompts, *args, **kwargs))
        completions, seen = out[place], {}
        for i in range(len(completions)):
            prompt = str(prompts[i * len(prompts) // len(completions)])
            nth = seen[prompt] = seen.get(prompt, -1) + 1
            seed = sum(map(ord, prompt)) * 10 + nth
            ids = torch.randint(
                100, 500, (8 + seed % 9,), generator = torch.Generator().manual_seed(seed)
            )
            completions[i] = ids if isinstance(completions[i], torch.Tensor) else ids.tolist()
        return tuple(out)

    trainer._generate_single_turn = decided


def _worker(ckpt, out, dtype, batch):
    rank = int(os.environ.get("RANK", 0))
    if os.environ.get("CP_TP_SHARED") == "1":
        _share_cards()
    sys.path.insert(0, REPO)
    import unsloth
    from datasets import Dataset
    from unsloth import FastLanguageModel, FastModel
    from unsloth import parallel_capabilities as caps

    assert os.path.abspath(unsloth.__file__).startswith(REPO), unsloth.__file__
    queries, query_from = [], caps.query_from

    def recorded(*args, **kwargs):
        queries.append(query_from(*args, **kwargs))
        return queries[-1]

    caps.query_from = recorded
    dtype, run = getattr(torch, dtype), json.loads(os.environ.get("CP_TP_RUN", "{}"))
    trainer_name, full = run.get("trainer", "sft"), bool(run.get("full"))
    vlm = os.path.basename(ckpt) in _VLMS
    own = os.path.basename(ckpt) in _OWN_LAYERS
    loader = FastModel if vlm or own else FastLanguageModel
    model, tokenizer = loader.from_pretrained(
        ckpt,
        max_seq_length = 128,
        dtype = dtype,
        load_in_4bit = os.environ.get("CP_TP_4BIT") == "1",
        full_finetuning = full,
    )
    if vlm or own:  # the checkpoint's text tokenizer: these tiny models come without a processor
        from transformers import PreTrainedTokenizerFast
        tokenizer = PreTrainedTokenizerFast.from_pretrained(ckpt)
    if not full:
        model = loader.get_peft_model(
            model,
            r = 8,
            lora_alpha = 16,
            use_gradient_checkpointing = "unsloth",
            random_state = 0,
            **({"finetune_vision_layers": False} if vlm else {}),
        )
    lengths = []
    four_bit = sum(type(module).__name__ == "Linear4bit" for module in model.modules())
    model.get_input_embeddings().register_forward_pre_hook(
        lambda module, args: lengths.append(args[0].shape[-1])
        if module.training and torch.is_grad_enabled()
        else None
    )
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".split()
    rows = [
        " ".join(words[(i * 7 + j * j) % len(words)] for j in range(20 + 5 * (i % 9)))
        for i in range(64)
    ]
    settings = dict(
        output_dir = os.path.join(out, "run"),
        per_device_train_batch_size = batch,
        max_steps = STEPS,
        learning_rate = 2e-4,
        warmup_steps = 0,
        logging_steps = 1,
        optim = "adamw_torch",
        bf16 = dtype == torch.bfloat16,
        report_to = "none",
        save_strategy = "no",
        seed = 0,
    )
    extra = {}
    if trainer_name == "sft":
        from trl import SFTConfig as Config
        from trl import SFTTrainer as Trainer

        settings |= dict(dataset_text_field = "text", max_length = 128)
        if run.get("packing"):
            settings["packing"] = True
        data = {"text": rows}
    elif trainer_name == "dpo":
        from trl import DPOConfig as Config
        from trl import DPOTrainer as Trainer

        settings |= dict(max_length = 128, beta = 0.5)
        halves = [row.split() for row in rows]
        data = {
            "prompt": [" ".join(row[:8]) for row in halves],
            "chosen": [" " + " ".join(row[8:]) for row in halves],
            "rejected": [" " + " ".join(reversed(row[6:])) for row in halves],
        }
    else:
        from trl import GRPOConfig as Config
        from trl import GRPOTrainer as Trainer

        settings |= dict(num_generations = 2, max_completion_length = 16, shuffle_dataset = False)
        data = {"prompt": [f"{i} {row}" for i, row in enumerate(rows)]}

        def reward(prompts, completions, completion_ids, **kwargs):
            return [float(sum(ids) % 17) / 17.0 for ids in completion_ids]

        extra["reward_funcs"] = reward
    trainer = Trainer(
        model = model,
        processing_class = tokenizer,
        train_dataset = Dataset.from_dict(data),
        args = Config(**settings),
        **extra,
    )
    if os.environ.get("CP_TP_EXACT") == "1":
        # Unsloth trains a float32 model under bf16 autocast on cards that have bf16: off, to compare in float32.
        trainer.args.bf16 = trainer.accelerator.native_amp = False
        trainer.accelerator.state._mixed_precision = "no"
        trainer.args.mixed_precision = "no"  # GRPO chooses its own autocast from this one
    if trainer_name == "grpo":
        _completions(trainer)
    trainer.train()
    peak = torch.cuda.max_memory_allocated()
    logs = trainer.state.log_history
    query = queries[-1] if queries else None
    result = {
        "losses": [h["loss"] for h in logs if "loss" in h],
        "grad_norms": [float(h["grad_norm"]) for h in logs if "grad_norm" in h],
        "query": {
            k: getattr(query, k)
            for k in (
                "trainer",
                "mode",
                "packing",
                "attention",
                "kernels",
                "loss",
                "compile",
                "tp",
                "cp",
                "dp",
                "fsdp2",
            )
        }
        if query
        else None,
        "four_bit": four_bit,
        "lengths": sorted(set(lengths)),
        "peak_mib": round(peak / 2**20, 1),
    }
    with open(os.path.join(out, f"rank{rank}.json"), "w") as f:
        json.dump(result, f, default = str)
    if os.environ.get("CP_TP_SAVE", "1") == "1":
        trainer.save_model(os.path.join(out, "adapter"))


def _run(
    ckpt,
    out,
    dtype,
    batch,
    world = 1,
    **env,
):
    from spawned_exit import rank_command
    from tests._rendezvous_port import free_port

    base = {k: v for k, v in os.environ.items() if not _LAUNCH_ENV.match(k)}
    count, mask = torch.cuda.device_count(), os.environ.get("CUDA_VISIBLE_DEVICES")
    cards = mask.split(",")[:count] if mask else [str(i) for i in range(count)]
    port = free_port()
    out.mkdir()
    procs = []
    for rank in range(world):
        launch = {}
        if world > count or world == 1:
            launch["CUDA_VISIBLE_DEVICES"] = cards[rank % count]
        if world > 1:
            launch |= {
                "RANK": str(rank),
                "LOCAL_RANK": "0" if world > count else str(rank),
                "WORLD_SIZE": str(world),
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(port),
                "CP_TP_SHARED": str(int(world > count and "NCCL_MULTI_RANK_GPU_ENABLE" not in env)),
            }
        with open(out / f"rank{rank}.log", "w") as log:
            command = rank_command(
                os.path.abspath(__file__), str(ckpt), str(out), dtype, str(batch)
            )
            procs.append(
                subprocess.Popen(command, env = {**base, **launch, **env}, stdout = log, stderr = log)
            )
    try:
        codes = [p.wait(timeout = 900) for p in procs]
    finally:
        for p in procs:
            p.kill()
    logs = "\n".join((out / f"rank{r}.log").read_text()[-3000:] for r in range(world))
    assert not any(codes), (codes, logs)
    return [json.loads((out / f"rank{r}.json").read_text()) for r in range(world)]


@pytest.fixture(scope = "module")
def checkpoints(tmp_path_factory):
    from transformers import (
        AutoTokenizer,
        LlamaConfig,
        LlamaForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
    )

    root = tmp_path_factory.mktemp("cp_tp")
    for name, config, model in (
        ("llama", LlamaConfig, LlamaForCausalLM),
        ("qwen3", Qwen3Config, Qwen3ForCausalLM),
    ):
        tokenizer = AutoTokenizer.from_pretrained(
            os.environ.get("CP_TP_TOKENIZER", "trl-internal-testing/tiny-Qwen3ForCausalLM")
        )
        torch.manual_seed(0)
        model(
            config(
                vocab_size = len(tokenizer),
                hidden_size = 128,
                intermediate_size = 256,
                num_hidden_layers = N_LAYERS,
                num_attention_heads = 4,
                num_key_value_heads = 2,
                head_dim = 32,
                max_position_embeddings = 512,
                tie_word_embeddings = False,
                pad_token_id = tokenizer.pad_token_id,
                eos_token_id = tokenizer.eos_token_id,
                bos_token_id = tokenizer.bos_token_id,
            )
        ).save_pretrained(root / name)
        tokenizer.save_pretrained(root / name)
    sys.path.insert(0, HERE)
    import _tiny_mm

    _tiny_mm.VOCAB = len(tokenizer) + 5
    for name, config in zip(
        _VLMS,
        ("Gemma4Config", "MuseGlimmerConfig", "Qwen4MoeConfig", "Qwen4ExpConfig"),
        strict = True,
    ):
        if not hasattr(__import__("transformers"), config):
            continue
        model = _tiny_mm.build(name, layers = 4, lora = False)
        for key, value in vars(model.config).items():  # media tokens past the tokenizer's own
            if key.endswith("_token_id") and value in range(120, 125):
                setattr(model.config, key, value - 120 + len(tokenizer))
        if name.startswith(
            "qwen4"
        ):  # TRL turns the router loss on from this for SFT and DPO, as for the real model
            model.config.get_text_config().router_aux_loss_coef = 0.05
        model.save_pretrained(root / name)
        tokenizer.save_pretrained(root / name)
    import _tiny_own_layers

    for name in _OWN_LAYERS:
        _tiny_own_layers.save(name, root / name, tokenizer, len(tokenizer))
    return root


@pytest.fixture(scope = "module")
def one_gpu(checkpoints, tmp_path_factory):
    runs = {}

    def get(arch, dtype, batch, env):
        key = arch, dtype, batch, *sorted(env.items())
        if key not in runs:
            out = tmp_path_factory.mktemp("one_gpu") / "out"
            runs[key] = _run(checkpoints / arch, out, dtype, batch, **env)[0], out
        return runs[key]

    return get


def _worst(got, want):
    # A GRPO loss is near zero whatever the model does.
    return max(abs(a - b) / max(abs(b), 1e-2) for a, b in zip(got, want, strict = True))


def _adapter(got_dir, want_dir):
    from safetensors.torch import load_file

    got, want = (
        load_file(next((d / "adapter").glob("*model.safetensors"))) for d in (got_dir, want_dir)
    )
    assert got.keys() == want.keys()
    full = not any("lora_" in k for k in want)
    trained = {
        k: ((got[k] - v).norm() / v.norm()).item() for k, v in want.items() if "lora_B" in k or full
    }
    assert trained and all(want[k].any() for k in trained)
    return trained


def _errors(
    got,
    got_dir,
    want,
    want_dir,
    adapter = True,
):
    return {
        "loss": _worst(got["losses"], want["losses"]),
        "gradient norm": _worst(got["grad_norms"], want["grad_norms"]),
        "adapter": _adapter(got_dir, want_dir) if adapter else {},
    }


def _show(what, errors):
    worst = max(errors["adapter"].values(), default = float("nan"))
    print(
        f"{what}: loss {errors['loss']:.2e}, gradient norm {errors['gradient norm']:.2e}, adapter {worst:.2e}"
    )


# Stages send GPU tensors, which gloo does not carry: NCCL with two ranks per card.
_SHARE = {"NCCL_MULTI_RANK_GPU_ENABLE": "1"}


def _within(what, errors, spread):
    _show(what, errors)
    for name, error in errors["adapter"].items():
        others = " ".join(f"{e['adapter'][name]:.1e}" for e in spread.values())
        print(f"  {name}: {error:.1e} (known right: {others})")
    for part in ("loss", "gradient norm"):
        limit = 2 * max(e[part] for e in spread.values())
        assert errors[part] <= limit, (what, part, errors[part], limit)
    if errors["adapter"]:
        limit = 2 * max(max(e["adapter"].values()) for e in spread.values())
        assert max(errors["adapter"].values()) <= limit, (what, errors["adapter"], limit)


@pytest.fixture(scope = "module")
def spread(checkpoints, one_gpu, tmp_path_factory):
    known = {}

    def get(
        arch,
        dtype,
        run,
        batch = 2,
        pipeline = False,
    ):
        key = arch, dtype, batch, pipeline, *sorted(run.items())
        if key not in known:
            want, want_dir = one_gpu(arch, dtype, batch, run)
            known[key] = {}
            share = _SHARE if pipeline else {}
            for name, world, env in (
                ("one GPU again", 1, {}),
                ("one GPU, no compile", 1, {"UNSLOTH_COMPILE_DISABLE": "1"}),
                ("tp=2", 2, {"UNSLOTH_PARALLEL": "tp=2", **share}),
                ("cp=2", 2, {"UNSLOTH_PARALLEL": "cp=2", **share}),
                *([("pp=2", 2, {"UNSLOTH_PARALLEL": "pp=2", **share})] if pipeline else []),
            ):
                out = tmp_path_factory.mktemp("spread") / "out"
                got = _run(checkpoints / arch, out, dtype, batch, world, **env, **run)[0]
                known[key][name] = _errors(got, out, want, want_dir)
                _show(f"known right: {arch} {dtype} {run} {name}", known[key][name])
        return known[key]

    return get


@pytest.mark.parametrize(
    "world, flag, dtype, env",
    [
        (4, "tp=2,cp=2", "float32", {}),
        (4, "tp=2,cp=2", "bfloat16", {}),
        (4, "tp=2,cp=2", "float32", {"UNSLOTH_COMPILE_DISABLE": "1"}),
        (4, "tp=2,cp=2", "float32", {"CP_TP_4BIT": "1"}),
        (8, "dp=2,tp=2,cp=2", "float32", {}),
        (8, "dp=2,tp=2,cp=2,fsdp=1", "float32", {}),
    ],
    ids = [
        "cp2_tp2",
        "cp2_tp2_bf16",
        "cp2_tp2_eager",
        "cp2_tp2_4bit",
        "dp2_cp2_tp2",
        "fsdp2_cp2_tp2",
    ],
)
@pytest.mark.parametrize("arch", ["llama", "qwen3"])
def test_cp_x_tp_fast_model_matches_one_gpu(
    checkpoints, one_gpu, spread, tmp_path, arch, world, flag, dtype, env
):
    if dtype == "bfloat16" and not torch.cuda.is_bf16_supported(including_emulation = False):
        pytest.skip(reason = "this GPU computes no bf16 (before Ampere)")
    if "UNSLOTH_COMPILE_DISABLE" not in env and _TORCH < (2, 13):
        pytest.skip(reason = "block compile under cp x tp needs torch 2.13 (BLOCK_COMPILE_TORCH)")
    out = tmp_path / "out"
    # torch crashes (SIGSEGV) gathering a CUDA DTensor over gloo: training is compared then, saving is not.
    saves = "fsdp" not in flag or torch.cuda.device_count() >= world
    if not saves:
        env = {**env, "CP_TP_SAVE": "0"}
    ranks = _run(checkpoints / arch, out, dtype, 2, world, UNSLOTH_PARALLEL = flag, **env)
    four_bit = "CP_TP_4BIT" in env
    run = {"CP_TP_4BIT": "1"} if four_bit else {}
    want, want_dir = one_gpu(arch, dtype, 2 * world // 4, run)
    for rank, got in enumerate(ranks):
        assert got["query"]["kernels"] and got["query"]["loss"] == "fused_ce", got["query"]
        assert (got["query"]["compile"] == "eager") == ("UNSLOTH_COMPILE_DISABLE" in env), got[
            "query"
        ]
        assert got["query"]["mode"] == ("qlora" if four_bit else "lora"), got["query"]
        assert (got["four_bit"] > 0) == four_bit and got["four_bit"] == want["four_bit"], got[
            "four_bit"
        ]
        assert max(got["lengths"]) < 0.75 * max(want["lengths"]), (got["lengths"], want["lengths"])
        assert len(got["losses"]) == len(got["grad_norms"]) == STEPS
        for part in ("losses", "grad_norms"):
            assert got[part] == pytest.approx(ranks[0][part], rel = 1e-6)
    errors = _errors(ranks[0], out, want, want_dir, adapter = saves)
    _within(f"{arch} {flag} {dtype} {env}", errors, spread(arch, dtype, run))


_FOUR = {"CP_TP_4BIT": "1"}
_RUNS = {
    "sft": ({"trainer": "sft"}, {}),
    "sft_4bit": ({"trainer": "sft"}, _FOUR),
    "sft_4bit_packed": ({"trainer": "sft", "packing": True}, _FOUR),
    "sft_full": ({"trainer": "sft", "full": True}, {}),
    "dpo": ({"trainer": "dpo"}, {}),
    "dpo_4bit": ({"trainer": "dpo"}, _FOUR),
    "dpo_full": ({"trainer": "dpo", "full": True}, {}),
    "grpo": ({"trainer": "grpo"}, {}),
    "grpo_4bit": ({"trainer": "grpo"}, _FOUR),
    "grpo_full": ({"trainer": "grpo", "full": True}, {}),
}


def _trainer_run(what, layout, checkpoints, one_gpu, spread, tmp_path, **launch):
    """Fused kernels, block compile and Unsloth's checkpointing on, as FastLanguageModel leaves them."""
    if _TORCH < (2, 13):
        pytest.skip(
            reason = "block compile under cp x tp / pp needs torch 2.13 (BLOCK_COMPILE_TORCH)"
        )
    run, env = _RUNS[what]
    env, out = {**env, "CP_TP_RUN": json.dumps(run)}, tmp_path / "out"
    flags = {"UNSLOTH_PARALLEL": layout, **launch}
    ranks = _run(checkpoints / "qwen3", out, "float32", 4, 4, **flags, **env)
    want, want_dir = one_gpu("qwen3", "float32", 4, env)
    pipeline = "pp=" in layout  # drops the padding of SFT rows by itself
    mode = "full" if run.get("full") else "qlora" if _FOUR.items() <= env.items() else "lora"
    for got in ranks:
        query = got["query"]
        assert query["compile"] == "block", query
        assert query["kernels"] or (pipeline and mode == "full"), query
        packed = bool(run.get("packing")) or (pipeline and run["trainer"] == "sft")
        assert query["trainer"] == run["trainer"] and query["packing"] == packed, query
        assert query["mode"] == mode, query
        # A later pipeline stage embeds no tokens.
        short = max(got["lengths"], default = 0) < 0.75 * max(want["lengths"])
        assert short, (got["lengths"], want["lengths"])
        for part in ("losses", "grad_norms"):
            assert got[part] == pytest.approx(ranks[0][part], rel = 1e-6)
    errors = _errors(ranks[0], out, want, want_dir)
    known = spread("qwen3", "float32", env, 4, pipeline = pipeline)
    _within(f"{what} {layout}", errors, known)


@pytest.mark.parametrize("what", list(_RUNS))
def test_cp_x_tp_trainers_with_default_settings_match_one_gpu(
    checkpoints, one_gpu, spread, tmp_path, what
):
    _trainer_run(what, "tp=2,cp=2", checkpoints, one_gpu, spread, tmp_path)


@pytest.mark.parametrize("what", list(_RUNS))
def test_cp_x_pp_trainers_with_default_settings_match_one_gpu(
    checkpoints, one_gpu, spread, tmp_path, what
):
    _trainer_run(what, "pp=2,cp=2", checkpoints, one_gpu, spread, tmp_path, **_SHARE)


_FAMILY_RUNS = {
    "sft": ({"trainer": "sft"}, {}),
    "sft_packed": ({"trainer": "sft", "packing": True}, {}),
    "dpo": ({"trainer": "dpo"}, {}),
    "grpo": ({"trainer": "grpo"}, {}),
}


@pytest.mark.parametrize("what", list(_FAMILY_RUNS))
@pytest.mark.parametrize("arch", _VLMS + _OWN_LAYERS)
def test_context_parallel_on_vision_language_and_moe_models_matches_one_gpu(
    checkpoints, one_gpu, tmp_path, arch, what
):
    """FastModel's defaults on two GPUs, text rows, against one GPU; a repeat on one GPU shows the noise."""
    if not (checkpoints / arch).exists():
        pytest.skip(reason = f"this transformers has no {arch}")
    if _TORCH < (2, 13):
        pytest.skip(reason = "block compile under cp needs torch 2.13 (BLOCK_COMPILE_TORCH)")
    run, env = _FAMILY_RUNS[what]
    if arch in ("qwen4_moe", "qwen4_exp", *_OWN_LAYERS) and run.get("packing"):
        pytest.skip(reason = "the rows of these models stay unpacked under context parallel")
    env = {**env, "CP_TP_RUN": json.dumps(run), "CP_TP_EXACT": "1"}
    want, want_dir = one_gpu(arch, "float32", 4, env)
    again = _run(checkpoints / arch, tmp_path / "again", "float32", 4, **env)[0]
    noise = _errors(again, tmp_path / "again", want, want_dir)
    _show(f"{arch} {what} one GPU again", noise)
    out = tmp_path / "out"
    ranks = _run(checkpoints / arch, out, "float32", 4, 2, UNSLOTH_PARALLEL = "cp=2", **env)
    for got in ranks:
        query = got["query"]
        assert query["cp"] == 2 and query["compile"] == "block", query
        assert query["trainer"] == run["trainer"] and query["packing"] == bool(run.get("packing"))
        assert got["four_bit"] == want["four_bit"] and (got["four_bit"] > 0) == (
            env.get("CP_TP_4BIT") == "1"
        )
        assert max(got["lengths"]) < 0.75 * max(want["lengths"]) or run.get("packing"), got[
            "lengths"
        ]
    errors = _errors(ranks[0], out, want, want_dir)
    _show(f"{arch} {what} cp=2", errors)
    assert errors["loss"] <= max(1e-4, 3 * noise["loss"]), (errors["loss"], noise["loss"])
    limit = max(2e-2, 3 * max(noise["adapter"].values()))
    assert max(errors["adapter"].values()) <= limit, (errors["adapter"], limit)


if __name__ == "__main__":
    _worker(*sys.argv[1:4], int(sys.argv[4]))
