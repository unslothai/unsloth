# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""get_peft_model without random_state: every rank draws one LoRA init, and every distributed route still
starts its replicas from one adapter.

Per route, two runs of one training step on gloo CPU ranks: "same" (random_state = 5 on every rank) and "omitted"
(no random_state, after rank r seeded its global RNG with 1000 + r, as unrelated per-rank work would leave it).
In "omitted" every rank must draw the identical adapter (hashed before any sharding or broadcast), the caller's
RNG must be left as it was, and a LoRA tensor that ranks hold identically in "same" must stay identical after
training."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import _Rows, _free_port, _import_checkout_unsloth, _trainer_args  # noqa: E402

_ENV_KEYS = (
    "UNSLOTH_TP_SIZE",
    "UNSLOTH_PP_SIZE",
    "UNSLOTH_PP_MICROBATCHES",
    "UNSLOTH_CP_SIZE",
    "UNSLOTH_EP_SIZE",
    "UNSLOTH_FSDP2",
    "UNSLOTH_FSDP2_BACKEND",
    "ACCELERATE_USE_FSDP",
    "UNSLOTH_PARALLEL",
)


def _save_tiny(path, moe):
    import transformers

    torch.manual_seed(0)
    if moe:
        cfg = transformers.Qwen3MoeConfig(
            vocab_size = 256,
            hidden_size = 32,
            intermediate_size = 64,
            moe_intermediate_size = 24,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            num_experts = 4,
            num_experts_per_tok = 2,
            decoder_sparse_step = 1,
            mlp_only_layers = [],
            tie_word_embeddings = False,
        )
        model = transformers.Qwen3MoeForCausalLM(cfg)
    else:
        cfg = transformers.LlamaConfig(
            vocab_size = 256,
            hidden_size = 64,
            intermediate_size = 128,
            num_hidden_layers = 4,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            max_position_embeddings = 128,
            tie_word_embeddings = False,
        )
        model = transformers.LlamaForCausalLM(cfg)
    model.save_pretrained(path)
    import tokenizers
    from transformers import PreTrainedTokenizerFast

    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(256)}, unk_token = "t0")
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tok, unk_token = "t0", pad_token = "t1", eos_token = "t2"
    ).save_pretrained(path)
    return path


def _case(rank, world, tmp, ckpt, moe, seeds):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from unsloth.models import tp_env
    from unsloth.models._utils import patch_gradient_accumulation_fix

    patch_gradient_accumulation_fix(transformers.Trainer)

    class SequentialTrainer(transformers.Trainer):
        def _get_train_sampler(self, *args, **kwargs):
            return torch.utils.data.SequentialSampler(self.train_dataset)

    def load(
        model_name,
        load_in_4bit = True,
        **kwargs,
    ):
        return AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype = torch.float32, attn_implementation = "eager"
        )

    try:
        from unsloth._lora_init_seed import seed_default_lora_init
    except ImportError:  # a checkout without the default LoRA seed

        def seed_default_lora_init(fn):
            return fn

    drawn = {}

    @seed_default_lora_init
    def peft(model, random_state = None):
        if random_state is not None:
            transformers.set_seed(random_state)
        kwargs = dict(r = 4, lora_alpha = 8, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"])
        if moe:
            experts = model.model.layers[0].mlp.experts
            if hasattr(experts, "gate_up_proj"):  # transformers 5 fused experts
                kwargs["target_parameters"] = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
            else:
                kwargs["target_modules"] = kwargs["target_modules"] + [
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ]
        else:
            kwargs["target_modules"] = kwargs["target_modules"] + [
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
        model = get_peft_model(model, LoraConfig(**kwargs))
        # Per tensor: under transformers 4 expert parallel a rank leaves the experts it does not own on meta.
        drawn["init"] = {
            n: hashlib.sha256(p.detach().float().numpy().tobytes()).hexdigest()
            for n, p in model.named_parameters()
            if "lora_" in n and not p.is_meta
        }
        return model

    load = tp_env.tensor_parallel_env_load(load)
    peft = tp_env.tensor_parallel_env_peft(peft)
    base = load(ckpt, load_in_4bit = False)
    if seeds == "same":
        model = peft(base, random_state = 5)
        caller_rng_kept = None
    else:
        torch.manual_seed(1000 + rank)
        expected = torch.get_rng_state()
        model = peft(base)
        caller_rng_kept = torch.equal(torch.get_rng_state(), expected)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 256, (64, 12), generator = g)
    args = _trainer_args(
        os.path.join(tmp, f"out{rank}"),
        2,
        max_steps = 1,
        gradient_accumulation_steps = 2,
        learning_rate = 1e-3,
    )
    if os.environ.get("UNSLOTH_CP_SIZE"):
        # Context parallel hooks into SFTTrainer only.
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer

        cfg = SFTConfig(
            output_dir = os.path.join(tmp, f"out{rank}"),
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 2,
            max_steps = 1,
            learning_rate = 1e-3,
            use_cpu = True,
            report_to = [],
            save_strategy = "no",
            seed = 0,
            disable_tqdm = True,
            max_length = 64,
            dataset_num_proc = 1,
            optim = "adamw_torch",
        )
        rows = Dataset.from_dict({"input_ids": [row.tolist() for row in ids]})
        trainer = SFTTrainer(model = model, args = cfg, train_dataset = rows)
    else:
        trainer = SequentialTrainer(model = model, args = args, train_dataset = _Rows(list(ids)))
    trainer.train()
    adapter = {}
    for n, p in model.named_parameters():
        if "lora_" in n:
            t = p.detach()
            adapter[n] = getattr(t, "_local_tensor", t).clone().float()
    return {
        "adapter": adapter,
        "wrapper": type(trainer.model_wrapped).__name__,
        "init": drawn["init"],
        "caller_rng_kept": caller_rng_kept,
    }


def _worker(rank, world, port, tmp, env, kwargs):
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
    import faulthandler
    import traceback

    faulthandler.dump_traceback_later(570, exit = True)
    import torch.distributed as dist

    try:
        res = _case(rank, world, tmp, **kwargs)
    except BaseException as exc:
        res = {
            "error": f"{type(exc).__name__}: {exc}"[:800] + "\n" + traceback.format_exc()[-3000:]
        }
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    if dist.is_initialized():
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _spawn(world, env, moe, seeds):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _save_tiny(os.path.join(tmp, "ckpt"), moe)
        kwargs = dict(ckpt = ckpt, moe = moe, seeds = seeds)
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, env, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        for p in procs:
            if p.is_alive():
                p.kill()
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(
                torch.load(path, weights_only = False)
                if os.path.exists(path)
                else {"error": "no result"}
            )
        return out


def _pairs_equal(results):
    """{name: set of (i, j) rank pairs holding the identical tensor}."""
    names = set().union(*(r["adapter"] for r in results))
    out = {}
    for n in names:
        held = [(i, r["adapter"][n]) for i, r in enumerate(results) if n in r["adapter"]]
        out[n] = {
            (i, j)
            for a, (i, x) in enumerate(held)
            for (j, y) in held[a + 1 :]
            if x.shape == y.shape and torch.equal(x, y)
        }
    return out


ROUTES = {
    "ddp": (2, {}, False),
    "fsdp2": (2, {"UNSLOTH_FSDP2": "1"}, False),
    "tp2": (2, {"UNSLOTH_TP_SIZE": "2"}, False),
    "tp2_dp2": (4, {"UNSLOTH_TP_SIZE": "2"}, False),
    "pp2_dp2": (4, {"UNSLOTH_PP_SIZE": "2", "UNSLOTH_PP_MICROBATCHES": "2"}, False),
    "ep2": (2, {"UNSLOTH_EP_SIZE": "2"}, True),
    "ep2_rep2": (4, {"UNSLOTH_EP_SIZE": "2"}, True),
}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_ranks_draw_one_adapter_without_a_seed(route):
    world, env, moe = ROUTES[route]
    same = _spawn(world, env, moe, "same")
    omitted = _spawn(world, env, moe, "omitted")
    report = {"route": route}
    for label, res in (("same", same), ("omitted", omitted)):
        errors = [r.get("error") or r.get("skip") for r in res if "adapter" not in r]
        if errors:
            report[label + "_error"] = errors[0][-2500:]
    if "same_error" in report or "omitted_error" in report:
        print("SEED_ROUTE " + json.dumps(report))
        pytest.fail(json.dumps(report)[:4000])
    s, d = _pairs_equal(same), _pairs_equal(omitted)
    broken = {n: sorted(s[n] - d.get(n, set())) for n in s if s[n] - d.get(n, set())}
    held = {}
    for r in omitted:
        for n, digest in r["init"].items():
            held.setdefault(n, set()).add(digest)
    split = sorted(n for n, digests in held.items() if len(digests) > 1)
    report.update(
        wrapper = same[0]["wrapper"],
        tensors = len(s),
        replicated = sum(1 for p in s.values() if p),
        diverged = len(broken),
        diverged_examples = dict(list(sorted(broken.items()))[:6]),
        init_tensors = len(held),
        init_split = len(split),
        init_split_examples = split[:6],
        caller_rng_kept = [r["caller_rng_kept"] for r in omitted],
    )
    print("SEED_ROUTE " + json.dumps(report))
    assert held and not split, json.dumps(report)[:4000]
    assert all(r["caller_rng_kept"] for r in omitted), json.dumps(report)[:4000]
    assert not broken, json.dumps(report)[:4000]
