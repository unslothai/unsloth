# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""`max_steps = None` builds TrainingArguments but crashes Trainer.__init__ (`args.max_steps > 0`).

Unsloth's configs turn it into -1 (no limit). CPU only: the trainer runs in a subprocess with no GPU.
"""

import ast
import importlib.util
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Optional

import pytest

pytest.importorskip("trl")
from transformers import TrainingArguments  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _rl_config_extra_args(call_args):
    """Lift the generated-config `max_steps` check from rl.py and run it on `call_args`."""
    tree = ast.parse((ROOT / "unsloth" / "models" / "rl.py").read_text(encoding = "utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Constant)
            and node.test.left.value == "max_steps"
        ):
            ns = {"extra_args": "", "call_args": call_args}
            exec(compile(ast.Module([node], []), "rl.py", "exec"), ns)
            return ns["extra_args"]
    raise AssertionError('no `if "max_steps" in call_args` check in rl.py')


@pytest.mark.parametrize("value,expected", [(None, -1), (-1, -1), (30, 30)])
def test_generated_rl_config_normalizes_max_steps(value, expected):
    code = _rl_config_extra_args({"max_steps": -1})
    ns = {"max_steps": value}
    exec(code, ns)
    assert ns["max_steps"] == expected


def _unsloth_training_arguments():
    tree = ast.parse((ROOT / "unsloth" / "trainer.py").read_text(encoding = "utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UnslothTrainingArguments"
    )
    ns = {
        "TrainingArguments": TrainingArguments,
        "Optional": Optional,
        "QGaloreConfig": object,
        "warnings": warnings,
    }
    exec(compile(ast.Module([cls], []), "trainer.py", "exec"), ns)
    return ns["UnslothTrainingArguments"]


@pytest.mark.parametrize("value,expected", [(None, -1), (30, 30)])
def test_gpu_unsloth_training_arguments_normalizes_max_steps(tmp_path, value, expected):
    args = _unsloth_training_arguments()(
        output_dir = str(tmp_path), report_to = "none", max_steps = value, use_cpu = True
    )
    assert args.max_steps == expected


_CPU_SCRIPT = r"""
import json, sys
import torch
assert not torch.cuda.is_available(), "this check must run on the CPU backend"
import unsloth
assert unsloth.__file__.startswith(sys.argv[1]), unsloth.__file__
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
import trl
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from unsloth import UnslothTrainingArguments

out = sys.argv[2]
common = dict(output_dir = out, report_to = "none", max_steps = None, use_cpu = True, bf16 = False)
result = {
    "sft_config": trl.SFTConfig(**common).max_steps,
    "dpo_config": trl.DPOConfig(**common).max_steps,
    "unsloth_training_arguments": UnslothTrainingArguments(**common).max_steps,
}
repo, revision = sys.argv[3], sys.argv[4]
tokenizer = AutoTokenizer.from_pretrained(repo, revision = revision)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(repo, revision = revision, torch_dtype = torch.float32)
dataset = Dataset.from_dict({"text": ["hello world"] * 4})
trainer = trl.SFTTrainer(
    model = model,
    processing_class = tokenizer,
    train_dataset = dataset,
    args = trl.SFTConfig(num_train_epochs = 1, per_device_train_batch_size = 2, max_length = 16, **common),
)
result["trainer_max_steps"] = trainer.args.max_steps
# Configs that skip Unsloth's constructors (trl.experimental, dataclass subclasses, setattr overrides).
late = trl.SFTConfig(num_train_epochs = 1, per_device_train_batch_size = 2, max_length = 16, **common)
late.max_steps = None
trainer = trl.SFTTrainer(model = model, processing_class = tokenizer, train_dataset = dataset, args = late)
result["late_none_max_steps"] = trainer.args.max_steps
from transformers import Trainer, TrainingArguments
plain = TrainingArguments(output_dir = out, report_to = "none", use_cpu = True)
plain.max_steps = None
result["positional_trainer_max_steps"] = Trainer(model, plain).args.max_steps
print("RESULT " + json.dumps(result))
"""


_HAS_MLX = sys.platform == "darwin" and importlib.util.find_spec("mlx") is not None
_NOT_CPU_ENV = ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_FORCE_GPU_PATH")


@pytest.mark.skipif(_HAS_MLX, reason = "MLX is selected ahead of the CPU backend")
def test_cpu_backend_trainer_accepts_max_steps_none(tmp_path):
    from tests._tiny_fixture_revisions import REVISIONS

    repo = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    env = {k: v for k, v in os.environ.items() if k not in _NOT_CPU_ENV}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        PYTHONPATH = str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
    )
    process = subprocess.run(
        [sys.executable, "-c", _CPU_SCRIPT, str(ROOT), str(tmp_path), repo, REVISIONS[repo]],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(tmp_path),
        timeout = 900,
    )
    lines = [l for l in process.stdout.splitlines() if l.startswith("RESULT ")]
    assert process.returncode == 0 and lines, (process.stdout[-2000:], process.stderr[-4000:])
    result = json.loads(lines[-1][len("RESULT ") :])
    assert result == {
        "sft_config": -1,
        "dpo_config": -1,
        "unsloth_training_arguments": -1,
        "trainer_max_steps": -1,
        "late_none_max_steps": -1,
        "positional_trainer_max_steps": -1,
    }


_MLX_SCRIPT = r"""
import json, sys
import unsloth
assert unsloth.__file__.startswith(sys.argv[1]), unsloth.__file__
assert unsloth.DEVICE_TYPE == "mlx", unsloth.DEVICE_TYPE
import trl
from unsloth import UnslothTrainingArguments

def lengths(cfg):
    return [cfg.max_steps, cfg.num_train_epochs]

out = sys.argv[2]
result = {
    "unsloth_none": lengths(UnslothTrainingArguments(output_dir = out, max_steps = None)),
    "unsloth_none_epochs": lengths(
        UnslothTrainingArguments(output_dir = out, max_steps = None, num_train_epochs = 1)
    ),
    "sft_none": lengths(trl.SFTConfig(output_dir = out, max_steps = None)),
    "sft_none_epochs": lengths(trl.SFTConfig(output_dir = out, max_steps = None, num_train_epochs = 1)),
    "sft_steps": lengths(trl.SFTConfig(output_dir = out, max_steps = 30))[0],
}
print("RESULT " + json.dumps(result))
"""


@pytest.mark.skipif(not _HAS_MLX, reason = "MLX backend: Apple Silicon only")
def test_mlx_configs_accept_max_steps_none(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in _NOT_CPU_ENV + ("UNSLOTH_FORCE_CPU",)}
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    process = subprocess.run(
        [sys.executable, "-c", _MLX_SCRIPT, str(ROOT), str(tmp_path)],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(tmp_path),
        timeout = 900,
    )
    lines = [l for l in process.stdout.splitlines() if l.startswith("RESULT ")]
    assert process.returncode == 0 and lines, (process.stdout[-2000:], process.stderr[-4000:])
    result = json.loads(lines[-1][len("RESULT ") :])
    assert result == {
        "unsloth_none": [-1, 3],
        "unsloth_none_epochs": [-1, 1],
        "sft_none": [-1, 3],
        "sft_none_epochs": [-1, 1],
        "sft_steps": 30,
    }
