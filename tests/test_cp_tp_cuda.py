# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Context parallel x tensor parallel through FastLanguageModel on CUDA (fast attention, fused loss) vs one GPU.

One card per rank uses NCCL. With fewer cards the ranks share them over gloo, which checks the numbers, not the speed."""

import json
import os
import re
import socket
import subprocess
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STEPS, N_LAYERS = 4, 3
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA GPU"),
]
_LAUNCH_ENV = re.compile(
    r"^(UNSLOTH_(PARALLEL|FSDP2|(TP|CP|PP|EP)_SIZE).*|RANK|LOCAL_RANK|WORLD_SIZE|MASTER_.*)$"
)


def _share_cards(rank):
    """Two or more ranks per card: NCCL refuses that, gloo has no all_to_all for CUDA tensors, so stage it on the host."""
    import torch.distributed as dist

    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank % int(os.environ["CP_TP_CARDS"]))
    os.environ["LOCAL_RANK"] = "0"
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


def _worker(ckpt, out, dtype, batch):
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world > 1 and int(os.environ["CP_TP_CARDS"]) < world:
        _share_cards(rank)
    sys.path.insert(0, REPO)
    import unsloth
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth import parallel_capabilities as caps

    assert os.path.abspath(unsloth.__file__).startswith(REPO), unsloth.__file__
    queries, query_from = [], caps.query_from

    def recorded(*args, **kwargs):
        queries.append(query_from(*args, **kwargs))
        return queries[-1]

    caps.query_from = recorded
    dtype = getattr(torch, dtype)
    model, tokenizer = FastLanguageModel.from_pretrained(
        ckpt, max_seq_length = 128, dtype = dtype, load_in_4bit = os.environ.get("CP_TP_4BIT") == "1"
    )
    model = FastLanguageModel.get_peft_model(
        model, r = 8, lora_alpha = 16, use_gradient_checkpointing = "unsloth", random_state = 0
    )
    lengths = []
    four_bit = sum(type(module).__name__ == "Linear4bit" for module in model.modules())
    model.get_input_embeddings().register_forward_pre_hook(
        lambda module, args: lengths.append(args[0].shape[-1]) if module.training else None
    )
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".split()
    rows = [
        " ".join(words[(i * 7 + j * j) % len(words)] for j in range(20 + 5 * (i % 9)))
        for i in range(64)
    ]
    trainer = SFTTrainer(
        model = model,
        processing_class = tokenizer,
        train_dataset = Dataset.from_dict({"text": rows}),
        args = SFTConfig(
            output_dir = os.path.join(out, "run"),
            dataset_text_field = "text",
            max_length = 128,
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
        ),
    )
    trainer.train()
    peak = torch.cuda.max_memory_allocated()
    logs = trainer.state.log_history
    query = queries[-1] if queries else None
    result = {
        "losses": [h["loss"] for h in logs if "loss" in h],
        "grad_norms": [float(h["grad_norm"]) for h in logs if "grad_norm" in h],
        "query": {
            k: getattr(query, k)
            for k in ("mode", "kernels", "loss", "compile", "tp", "cp", "dp", "fsdp2")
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
    base = {k: v for k, v in os.environ.items() if not _LAUNCH_ENV.match(k)}
    base["CP_TP_CARDS"] = str(torch.cuda.device_count())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out.mkdir()
    procs = []
    for rank in range(world):
        launch = {}
        if world > 1:
            launch = {
                "RANK": str(rank),
                "LOCAL_RANK": str(rank),
                "WORLD_SIZE": str(world),
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(port),
            }
        else:
            launch["CUDA_VISIBLE_DEVICES"] = "0"
        with open(out / f"rank{rank}.log", "w") as log:
            command = [
                sys.executable,
                os.path.abspath(__file__),
                str(ckpt),
                str(out),
                dtype,
                str(batch),
            ]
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
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3ForCausalLM")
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
    return root


@pytest.fixture(scope = "module")
def one_gpu(checkpoints, tmp_path_factory):
    runs = {}

    def get(arch, dtype, batch, four_bit):
        key = arch, dtype, batch, four_bit
        if key not in runs:
            out = tmp_path_factory.mktemp("one_gpu") / "out"
            env = {"CP_TP_4BIT": "1"} if four_bit else {}
            runs[key] = _run(checkpoints / arch, out, dtype, batch, **env)[0], out
        return runs[key]

    return get


def _worst(got, want):
    return max(abs(a - b) / abs(b) for a, b in zip(got, want, strict = True))


def _adapter(got_dir, want_dir):
    """Relative difference of every trained lora_B (it starts at zero, so all of it is trained)."""
    from safetensors.torch import load_file

    got, want = (
        load_file(d / "adapter" / "adapter_model.safetensors") for d in (got_dir, want_dir)
    )
    assert got.keys() == want.keys()
    trained = {k: ((got[k] - v).norm() / v.norm()).item() for k, v in want.items() if "lora_B" in k}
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


def _within(what, errors, spread):
    """At most twice the largest difference that runs known to be right show against the same one GPU run."""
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
    """What rounding alone does to this case: one GPU again and without compile, tp 2 alone and cp 2 alone."""
    known = {}

    def get(arch, dtype, four_bit):
        key = arch, dtype, four_bit
        if key not in known:
            want, want_dir = one_gpu(arch, dtype, 2, four_bit)
            known[key] = {}
            for name, world, env in (
                ("one GPU again", 1, {}),
                ("one GPU, no compile", 1, {"UNSLOTH_COMPILE_DISABLE": "1"}),
                ("tp=2", 2, {"UNSLOTH_PARALLEL": "tp=2"}),
                ("cp=2", 2, {"UNSLOTH_PARALLEL": "cp=2"}),
            ):
                if four_bit:
                    env = {**env, "CP_TP_4BIT": "1"}
                out = tmp_path_factory.mktemp("spread") / "out"
                got = _run(checkpoints / arch, out, dtype, 2, world, **env)[0]
                known[key][name] = _errors(got, out, want, want_dir)
                _show(f"known right: {arch} {dtype} 4bit={four_bit} {name}", known[key][name])
        return known[key]

    return get


@pytest.mark.parametrize(
    "world, flag, dtype, env",
    [
        (4, "tp=2,cp=2", "float32", {}),
        (4, "tp=2,cp=2", "bfloat16", {}),
        (4, "tp=2,cp=2", "float32", {"UNSLOTH_COMPILE_DISABLE": "1"}),
        (4, "tp=2,cp=2", "float32", {"UNSLOTH_RETURN_LOGITS": "1"}),
        (4, "tp=2,cp=2", "float32", {"CP_TP_4BIT": "1"}),
        (4, "tp=2,cp=2", "float32", {"CP_TP_4BIT": "1", "UNSLOTH_COMPILE_DISABLE": "1"}),
        (8, "dp=2,tp=2,cp=2", "float32", {}),
        (8, "dp=2,tp=2,cp=2,fsdp=1", "float32", {}),
    ],
    ids = [
        "cp2_tp2",
        "cp2_tp2_bf16",
        "cp2_tp2_eager",
        "cp2_tp2_logits",
        "cp2_tp2_4bit",
        "cp2_tp2_4bit_eager",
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
    out = tmp_path / "out"
    # torch crashes (SIGSEGV) gathering a CUDA DTensor over gloo: training is compared then, saving is not.
    saves = "fsdp" not in flag or torch.cuda.device_count() >= world
    if not saves:
        env = {**env, "CP_TP_SAVE": "0"}
    ranks = _run(checkpoints / arch, out, dtype, 2, world, UNSLOTH_PARALLEL = flag, **env)
    four_bit = "CP_TP_4BIT" in env
    want, want_dir = one_gpu(arch, dtype, 2 * world // 4, four_bit)
    for rank, got in enumerate(ranks):
        # The fast paths this cell is about really ran, and each rank read its half of the row.
        loss = "standard" if "UNSLOTH_RETURN_LOGITS" in env else "fused_ce"
        assert got["query"]["kernels"] and got["query"]["loss"] == loss, got["query"]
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
    _within(f"{arch} {flag} {dtype} {env}", errors, spread(arch, dtype, four_bit))


if __name__ == "__main__":
    _worker(*sys.argv[1:4], int(sys.argv[4]))
