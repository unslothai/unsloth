# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DiffusionTrainer.train() on two CPU ranks: which rows, and which noise on them, each rank trains on."""

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("tensor_parallel", [False, True], ids = ["dp2", "tp2"])
def test_only_ranks_with_their_own_rows_draw_their_own_noise(tmp_path, tensor_parallel):
    for name in ("trl", "datasets", "torch"):
        pytest.importorskip(name, reason = f"real diffusion training needs {name}")
    from tests._rendezvous_port import free_port

    env = {k: v for k, v in os.environ.items() if k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK")}
    env = {k: v for k, v in env.items() if not k.startswith(("MASTER_", "UNSLOTH_PARALLEL"))}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "c"),
        UNSLOTH_TP_SIZE = "2" if tensor_parallel else "1",
    )
    launch = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2"]
    launch += ["--master-port", str(free_port()), os.path.abspath(__file__), str(tmp_path)]
    proc = subprocess.run(
        launch, env = env, cwd = str(tmp_path), capture_output = True, text = True, timeout = 900
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    ranks = [json.loads((tmp_path / f"{r}.json").read_text(encoding = "utf-8")) for r in (0, 1)]
    for name in ("llada", "sdar"):
        a, b = (rank[name] for rank in ranks)
        if tensor_parallel:
            assert a == b, "tensor parallel peers must train on the same noisy rows"
            continue
        # Equal RNG states also keep the shuffles in step: together the ranks still see every row once.
        assert sorted(row for step in a + b for row in step["rows"]) == list(range(4, 20))
        assert not any(x["masked"] == y["masked"] for x, y in zip(a, b)), name


def _train(out):
    os.environ.setdefault("UNSLOTH_FORCE_CPU", "1")
    sys.path.insert(0, ROOT)
    import unsloth  # noqa: F401
    import torch
    from datasets import Dataset
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from unsloth import DiffusionConfig, DiffusionTrainer

    torch.set_num_threads(1)
    vocab = {"<pad>": 0, "</s>": 1, **{f"w{i}": i for i in range(2, 64)}}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel(vocab, unk_token = "<pad>")),
        pad_token = "<pad>",
        eos_token = "</s>",
    )
    data = Dataset.from_list(
        [{"input_ids": [i] * 24, "labels": [-100] * 4 + [i] * 20} for i in range(4, 20)]
    )
    drawn = {}
    for name, architecture in (("llada", "LLaDAModelLM"), ("sdar", "SDARForCausalLM")):
        config = Qwen3Config(
            vocab_size = 64,
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            num_key_value_heads = 2,
            head_dim = 8,
            pad_token_id = 0,
            bos_token_id = 2,
            eos_token_id = 1,
            tie_word_embeddings = False,
        )
        config.architectures, config.mask_token_id = [architecture], 3
        torch.manual_seed(0)
        trainer = DiffusionTrainer(
            model = Qwen3ForCausalLM(config),
            processing_class = tokenizer,
            train_dataset = data,
            args = DiffusionConfig(
                output_dir = os.path.join(out, name),
                per_device_train_batch_size = 2,
                max_steps = 4,
                use_cpu = True,
                ddp_backend = "gloo",
                bf16 = False,
                fp16 = False,
                report_to = "none",
                save_strategy = "no",
                remove_unused_columns = False,
                dataset_kwargs = {"skip_prepare_dataset": True},
            ),
        )
        profile, steps = trainer.diffusion_profile, []
        method, clean, masked = (
            ("sample_noise", 0, 1) if name == "sdar" else ("prepare_batch", 0, 3)
        )
        draw = getattr(profile, method)

        def recorded(
            *args,
            draw = draw,
            steps = steps,
            masked = masked,
            sdar = name == "sdar",
        ):
            noise = draw(*args)
            rows = (args[0] if sdar else noise[0])[:, 0]
            steps.append(dict(rows = rows.tolist(), masked = noise[masked].tolist()))
            return noise

        setattr(profile, method, recorded)
        trainer.train()
        drawn[name] = steps
    with open(os.path.join(out, f"{os.environ['RANK']}.json"), "w", encoding = "utf-8") as f:
        json.dump(drawn, f)


if __name__ == "__main__":
    _train(sys.argv[1])
