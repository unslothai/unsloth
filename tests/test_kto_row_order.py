# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""KTO mixes good and bad answers in TRL's own trainer too: on the CPU backend, and where CUDA falls back to it."""

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("trl")
ROOT = str(Path(__file__).resolve().parents[1])

CPU_MACHINE = r"""
import json, sys
import unsloth, datasets, torch, transformers, trl
from tokenizers import Tokenizer, models, pre_tokenizers
out = sys.argv[1]
words = Tokenizer(models.WordLevel({f"w{i}": i for i in range(200)}, unk_token = "w3"))
words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok = transformers.PreTrainedTokenizerFast(
    tokenizer_object = words, pad_token = "w0", bos_token = "w1", eos_token = "w2", unk_token = "w3")
transformers.LlamaForCausalLM(transformers.LlamaConfig(
    vocab_size = 200, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
    num_key_value_heads = 2, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2)).save_pretrained(out + "/m")
tok.save_pretrained(out + "/m")
model, tok = unsloth.FastLanguageModel.from_pretrained(
    out + "/m", max_seq_length = 64, load_in_4bit = False, dtype = torch.float32)
model = unsloth.FastLanguageModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"])
pairs = [dict(prompt = f"w{10 + i}", chosen = f" w{50 + i} w5", rejected = f" w{100 + i} w6") for i in range(24)]
args = trl.KTOConfig(output_dir = out + "/o", per_device_train_batch_size = 4, max_steps = 1, report_to = "none",
                     save_strategy = "no", bf16 = False, fp16 = False, seed = 3407)
rows = datasets.Dataset.from_list(pairs)
trainer = trl.KTOTrainer(model = model, processing_class = tok, args = args, train_dataset = rows, eval_dataset = rows)
trainer.train()
print("LABELS", json.dumps([trainer.train_dataset["label"][:], trainer.eval_dataset["label"][:]]))
"""


def test_a_cpu_machine_mixes_good_and_bad_answers(tmp_path):
    env = dict(
        os.environ,
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "2",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
    )
    env["PYTHONPATH"] = os.pathsep.join([ROOT, env.get("PYTHONPATH", "")])
    proc = subprocess.run(
        [sys.executable, "-c", CPU_MACHINE, str(tmp_path)],
        env = env,
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-4000:]
    assert (
        "trl.experimental" not in proc.stderr
    ), "importing unsloth warns about TRL's experimental part"
    train, evaluation = json.loads(
        next(x for x in proc.stdout.splitlines() if x.startswith("LABELS "))[7:]
    )
    assert sorted(train) == [False] * 24 + [True] * 24
    batches = [set(train[i : i + 4]) for i in range(0, 48, 4)]
    assert sum(len(b) == 2 for b in batches) > 6, train
    assert evaluation == [True] * 24 + [False] * 24, "the evaluation keeps its order"


def _codes(code):
    yield code
    for const in code.co_consts:
        if inspect.iscode(const):
            yield from _codes(const)


def _lines(code):
    return {line for c in _codes(code) for *_, line in c.co_lines() if line}


def test_the_trainer_that_cuda_falls_back_to_shuffles_too():
    pytest.importorskip("unsloth.models.rl")
    from unsloth._kto_row_order import kto_trainer_shuffle_rows_once

    modules = [
        sys.modules.get(n) for n in ("trl.trainer.kto_trainer", "trl.experimental.kto.kto_trainer")
    ]
    classes = {
        k
        for m in modules
        for c in vars(m or sys).values()
        if isinstance(c, type)
        for k in c.__mro__
        if k.__name__ == "KTOTrainer" and k.__module__.startswith("trl.")
    }
    if not classes:
        pytest.skip("Unsloth's trainer has replaced TRL's class already")
    methods = [
        (n, inspect.unwrap(vars(c)[n]))
        for c in classes
        for n in ("__init__", "_prepare_dataset")
        if n in vars(c)
    ]
    shuffling = [(n, f) for n, f in methods if "shuffle" in f.__code__.co_names]
    assert shuffling
    for name, function in shuffling:
        # Unsloth's trainer is built from this text: still the right lines of TRL's file.
        source = inspect.getsource(function)
        assert f"def {name}(" in source and "self.calculate_KL" in source
        assert kto_trainer_shuffle_rows_once(name, source).count("dataset.shuffle(") == 1
        # Tracebacks and debuggers read these numbers too.
        in_file = compile(
            Path(function.__code__.co_filename).read_text(encoding = "utf-8"), "trl", "exec"
        )
        mine = [
            c
            for c in _codes(in_file)
            if (c.co_name, c.co_firstlineno) == (name, function.__code__.co_firstlineno)
        ]
        assert len(mine) == 1
        assert _lines(function.__code__) == _lines(mine[0])
