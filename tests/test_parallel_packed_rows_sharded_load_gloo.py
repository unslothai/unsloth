# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The check for mixed rows must not read a sharded load's refusal to run as "mixes tokens across packed documents"."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("trl")

_ROOT = Path(__file__).resolve().parents[1]

_RANK = r"""
import json, os, sys
from pathlib import Path

out, root, kind, own, kind_of_run = Path(sys.argv[1]), *sys.argv[2:6]
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
import tokenizers, torch, torch.distributed as dist, transformers, trl
from datasets import Dataset
from unsloth.models import ep_native, tp_env, tp_native
from unsloth.models._utils import patch_gradient_accumulation_fix
from unsloth.trainer import _patch_sft_trainer_auto_packing

dist.init_process_group("gloo")
rank = dist.get_rank()
torch.manual_seed(190)
shape = dict(
    vocab_size = 128, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 2,
    num_key_value_heads = 2, head_dim = 16, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2,
    tie_word_embeddings = False,
)
if kind == "ep":
    config = transformers.Qwen3MoeConfig(
        **shape, moe_intermediate_size = 24, num_experts = 4, num_experts_per_tok = 2, decoder_sparse_step = 1,
        mlp_only_layers = [],
    )
else:
    config = transformers.LlamaConfig(**shape)
if rank == 0:
    transformers.AutoModelForCausalLM.from_config(config).save_pretrained(out / "model")
dist.barrier()
tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t3"))
tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
tok = transformers.PreTrainedTokenizerFast(
    tokenizer_object = tk, unk_token = "t3", pad_token = "t0", eos_token = "t2", bos_token = "t1",
    model_input_names = ["input_ids", "attention_mask"],
)
patch_gradient_accumulation_fix(transformers.Trainer)
_patch_sft_trainer_auto_packing(trl)


def load(model_name, load_in_4bit = False, full_finetuning = True, **kwargs):
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype = torch.float32, attn_implementation = "sdpa"
    )
    return model.requires_grad_(True)


model = tp_env.tensor_parallel_env_load(load)(str(out / "model"), load_in_4bit = False, full_finetuning = True)
sharded = tp_native._holds_unapplied_shards(model)
if kind_of_run == "dpo":
    from unsloth.models import rl
    rl._patch_trl_rl_trainers("dpo_trainer")  # UNSLOTH_ALLOW_CPU leaves TRL's trainers alone
    text = lambda i, step, n: " ".join(f"t{(step * i + j) % 100 + 4}" for j in range(n))
    rows = [dict(prompt = text(i, 1, 5), chosen = text(i, 3, 4 + i % 3), rejected = text(i, 5, 3 + i % 4)) for i in range(16)]
    ref = None
    if own == "ref":
        ref = transformers.AutoModelForCausalLM.from_pretrained(str(out / "model"), torch_dtype = torch.float32)
    result = dict(sharded = sharded, copies = hasattr(sys.modules["trl.trainer.dpo_trainer"], "create_reference_model"))
    try:
        trainer = trl.DPOTrainer(
            model = model, ref_model = ref, processing_class = tok, train_dataset = Dataset.from_list(rows),
            args = trl.DPOConfig(
                output_dir = str(out / "run"), use_cpu = True, bf16 = False, fp16 = False, max_steps = 3, max_length = 64,
                learning_rate = 1e-2, padding_free = True, per_device_train_batch_size = 2, report_to = "none",
                logging_steps = 1, save_strategy = "no", disable_tqdm = True, gradient_checkpointing = False,
            ),
        )
        trainer.train()
        result.update(
            generated = type(trainer).__name__, padding_free = trainer.args.padding_free,
            losses = [x["loss"] for x in trainer.state.log_history if "loss" in x],
        )
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    (out / f"{rank}.json").write_text(json.dumps(result))
    sys.exit(0)
rows = [dict(input_ids = [1] + [(7 * i + 3 * j) % 120 + 4 for j in range(11)]) for i in range(64)]
kwargs = {}
if own == "optimizer":
    kwargs["optimizers"] = (torch.optim.SGD(model.parameters(), lr = 0.1), None)
elif own.startswith("lora"):
    import peft
    if own == "lora_mixes":
        import unsloth._packed_rows
        unsloth._packed_rows._packed_rows_verdict = lambda *a, **k: "mixes"
    kwargs["peft_config"] = peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], task_type = "CAUSAL_LM")
elif own == "noise" and rank == 1:
    noise = model.model.register_forward_hook(
        lambda m, a, out: out.__setitem__("last_hidden_state", out.last_hidden_state + 1e-7 * torch.randn_like(out.last_hidden_state))
    )
error = None
try:
    trainer = trl.SFTTrainer(
        model = model, processing_class = tok, train_dataset = Dataset.from_list(rows), **kwargs,
        args = trl.SFTConfig(
            output_dir = str(out / "run"), use_cpu = True, bf16 = False, fp16 = False, max_steps = 2, max_length = 64,
            packing = True, per_device_train_batch_size = int(os.environ["ROWS"]), dataset_num_proc = 1, report_to = "none",
            logging_steps = 1, save_strategy = "no", disable_tqdm = True, gradient_checkpointing = False,
        ),
    )
except Exception as e:
    error = f"{type(e).__name__}: {e}"
result = dict(sharded = sharded, error = error)
if error is None:
    before = [p.detach().clone() for p in model.parameters()]
    trainer.train()
    moved = [not torch.equal(getattr(a, "_local_tensor", a), getattr(b, "_local_tensor", b)) for a, b in zip(before, model.parameters())]
    result.update(
        packing = trainer.args.packing, longest = max(len(x["input_ids"]) for x in trainer.train_dataset),
        split = tp_native.is_tensor_parallel(model) if kind == "tp" else ep_native.is_expert_parallel(model),
        moved = sum(moved), parameters = len(moved), lora = sum("lora_" in n for n, _ in model.named_parameters()), losses = [x["loss"] for x in trainer.state.log_history if "loss" in x],
    )
(out / f"{rank}.json").write_text(json.dumps(result))
"""


def _run(
    tmp_path,
    kind,
    own = "nothing",
    trainer = "sft",
    world = 2,
    rows = 1,
):
    from spawned_exit import rank_command
    from tests._rendezvous_port import free_port

    script = tmp_path / "rank.py"
    script.write_text(_RANK)
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")},
        CUDA_VISIBLE_DEVICES = "",
        PYTHONPATH = os.pathsep.join([str(_ROOT), os.environ.get("PYTHONPATH", "")]),
        UNSLOTH_ALLOW_CPU = "1",
        UNSLOTH_IS_PRESENT = "1",
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        WORLD_SIZE = str(world),
        LOCAL_WORLD_SIZE = str(world),
        ROWS = str(rows),
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(free_port()),
        OMP_NUM_THREADS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        **({"UNSLOTH_COMPILE_DISABLE": "1"} if trainer == "dpo" else {}),
        **({f"UNSLOTH_{kind.upper()}_SIZE": "2"} if world > 1 else {}),
    )
    logs = [open(tmp_path / f"{rank}.log", "w+") for rank in range(world)]
    procs = [
        subprocess.Popen(
            rank_command(str(script), str(tmp_path), str(_ROOT), kind, own, trainer),
            env = dict(env, RANK = str(rank), LOCAL_RANK = str(rank)),
            stdout = logs[rank],
            stderr = subprocess.STDOUT,
            cwd = tmp_path,
        )
        for rank in range(world)
    ]
    try:
        codes = [p.wait(timeout = 600) for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    text = ""
    for log in logs:
        log.seek(0)
        text += log.read()[-4000:]
        log.close()
    assert codes == [0] * world, text
    return [json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(world)], text


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
@pytest.mark.parametrize("kind", ["tp", "ep"])
def test_full_finetuning_keeps_packing(tmp_path, kind):
    results, text = _run(tmp_path, kind)
    for result in results:
        assert result["error"] is None, result["error"]
        assert result["sharded"] and result["split"], result
        assert result["packing"] is True and result["longest"] > 40, (result, text)
        assert result["moved"] == result["parameters"] and len(result["losses"]) == 2, result
    assert "mixes tokens" not in text
    # Under expert parallel each rank also reads its own rows: one process takes both.
    (tmp_path / "one").mkdir()
    (one,), text = _run(tmp_path / "one", kind, world = 1, rows = 2 if kind == "ep" else 1)
    assert not one["sharded"] and one["packing"] is True, (one, text)
    assert results[0]["losses"] == pytest.approx(one["losses"], rel = 1e-4)


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
def test_rounding_on_one_rank_does_not_stop_the_other(tmp_path):
    results, text = _run(tmp_path, "ep", "noise")
    assert [x["packing"] for x in results] == [True, True], (results, text)


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
def test_an_optimizer_of_the_script_is_still_refused(tmp_path):
    results, text = _run(tmp_path, "tp", "optimizer")
    for result in results:
        assert result["error"] is not None and "optimizer" in result["error"], (result, text)


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
@pytest.mark.parametrize("kind", ["tp", "ep"])
def test_a_lora_given_to_the_trainer_keeps_packing(tmp_path, kind):
    # The trainer attaches it before the split, so the check cannot run: these classes are measured to keep rows apart.
    results, text = _run(tmp_path, kind, "lora")
    for result in results:
        assert result["error"] is None and result["packing"] is True, (result, text)
        assert result["split"] and result["longest"] > 40 and result["moved"], result
    (tmp_path / "one").mkdir()
    (one,), text = _run(tmp_path / "one", kind, "lora", world = 1, rows = 2 if kind == "ep" else 1)
    assert one["packing"] is True and one["lora"] == results[0]["lora"] > 0, (one, results)
    assert results[0]["losses"] == pytest.approx(one["losses"], rel = 1e-4)


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
def test_a_lora_given_to_the_trainer_of_a_model_that_mixes_rows(tmp_path):
    results, text = _run(tmp_path, "tp", "lora_mixes")
    for result in results:
        assert result["error"] is None and result["packing"] is False, (result, text)
        assert (
            result["longest"] < 40 and result["split"] and result["moved"] == result["lora"] > 0
        ), result
    assert "mixes tokens across packed documents" in text
    (tmp_path / "one").mkdir()
    (one,), text = _run(tmp_path / "one", "tp", "lora_mixes", world = 1)
    assert results[0]["losses"] == pytest.approx(one["losses"], rel = 1e-4)


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
@pytest.mark.parametrize("own", ["nothing", "ref"])
def test_dpo_keeps_padding_free(tmp_path, own):
    results, text = _run(tmp_path, "tp", own, "dpo")
    if own == "nothing" and results[0]["copies"]:
        for result in results:
            assert "apply_tensor_parallel" in result["error"], (result, text)
        assert "mixes tokens" not in text
        return
    (tmp_path / "one").mkdir()
    (one,), _ = _run(tmp_path / "one", "tp", own, "dpo", world = 1)
    for result in [*results, one]:
        assert "error" not in result, (result, text)
        assert result["generated"] == "UnslothDPOTrainer" and result["padding_free"] is True, result
        assert len(set(result["losses"])) > 1, result
    assert results[0]["sharded"] and not one["sharded"]
    assert results[0]["losses"] == pytest.approx(one["losses"], rel = 1e-4)
