# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend: context parallelism is SFT only. DPOConfig / GRPOConfig take the CP fields as on the GPU route, and a
non-SFT trainer asking for context_parallel_size > 1 is refused instead of training every rank as plain DDP.
Fresh interpreters since the backend is chosen at import."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("trl")

_ROOT = Path(__file__).resolve().parents[1]
_REPO = "trl-internal-testing/tiny-Qwen3ForCausalLM"
_ROUTE = "import unsloth\nassert unsloth.DEVICE_TYPE == 'cpu', unsloth.DEVICE_TYPE\n"


def _run(code):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_PARALLEL")
        and not k.startswith("UNSLOTH_CP_")
    }
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_CPU = "1", OMP_NUM_THREADS = "2")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    out = subprocess.run(
        [sys.executable, "-c", _ROUTE + code],
        capture_output = True,
        text = True,
        env = env,
        timeout = 900,
        cwd = tempfile.gettempdir(),
    )
    for line in out.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    pytest.fail(f"no RESULT line\nstdout:\n{out.stdout[-3000:]}\nstderr:\n{out.stderr[-5000:]}")


def test_dpo_and_grpo_configs_take_cp_fields():
    code = (
        "import json, trl\n"
        "out = {}\n"
        "for name in ('DPOConfig', 'GRPOConfig'):\n"
        "    for size in (1, 2):\n"
        "        try:\n"
        "            cfg = getattr(trl, name)(output_dir = 'o', report_to = 'none', context_parallel_size = size,\n"
        "                                     context_parallel_backend = 'ulysses')\n"
        "            out[f'{name}{size}'] = [cfg.context_parallel_size, cfg.context_parallel_backend]\n"
        "        except Exception as e:\n"
        "            out[f'{name}{size}'] = type(e).__name__\n"
        "print('RESULT ' + json.dumps(out))\n"
    )
    assert _run(code) == {
        "DPOConfig1": [1, "ulysses"],
        "DPOConfig2": [2, "ulysses"],
        "GRPOConfig1": [1, "ulysses"],
        "GRPOConfig2": [2, "ulysses"],
    }


def test_dpo_trainer_refuses_config_cp():
    code = (
        "import sys, json, trl\n"
        "from unsloth import FastLanguageModel\n"
        f"model, tok = FastLanguageModel.from_pretrained({_REPO!r}, max_seq_length = 32, load_in_4bit = False)\n"
        "from datasets import Dataset\n"
        "ds = Dataset.from_dict({'prompt': ['hi'] * 4, 'chosen': [' yes'] * 4, 'rejected': [' no'] * 4})\n"
        "out = {}\n"
        "for size in (2, 1):\n"
        "    cfg = trl.DPOConfig(output_dir = 'o_dpo', max_steps = 1, report_to = 'none', dataset_num_proc = 1)\n"
        "    cfg.context_parallel_size = size\n"
        "    try:\n"
        "        trainer = trl.DPOTrainer(model = model, args = cfg, train_dataset = ds, processing_class = tok)\n"
        "        out[size] = 'built'\n"
        "    except NotImplementedError as e:\n"
        "        out[size] = 'refused' if 'context_parallel_size = 2' in str(e) else str(e)\n"
        "out['cp_loaded'] = 'unsloth.context_parallel' in sys.modules\n"
        "print('RESULT ' + json.dumps(out))\n"
    )
    assert _run(code) == {"2": "refused", "1": "built", "cp_loaded": False}


def test_trl_sft_subclass_and_plain_trainer_refuse_config_cp():
    # A TRL trainer built on SFTTrainer (GKDTrainer) and transformers.Trainer: refused before any __init__ body runs.
    code = (
        "import json, types, trl, transformers\n"
        "calls = []\n"
        "class GKDLike(trl.SFTTrainer):\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        super().__init__(*args, **kwargs)\n"
        "GKDLike.__module__ = 'trl.experimental.gkd.gkd_trainer'\n"
        "class Mine(trl.SFTTrainer):\n"
        "    pass\n"
        "cfg = types.SimpleNamespace(context_parallel_size = 2)\n"
        "out = {}\n"
        "for name, cls in (('gkd', GKDLike), ('trainer', transformers.Trainer)):\n"
        "    try:\n"
        "        cls(None, cfg)\n"
        "        out[name] = 'built'\n"
        "    except NotImplementedError as e:\n"
        "        out[name] = 'refused' if 'context_parallel_size = 2' in str(e) else str(e)\n"
        "    except Exception as e:\n"
        "        out[name] = type(e).__name__\n"
        "from unsloth import _cpu_init\n"
        "out['user_sft_subclass'] = _cpu_init._cpu_cp_sft_trainer(Mine)\n"
        "out['sft'] = _cpu_init._cpu_cp_sft_trainer(trl.SFTTrainer)\n"
        "print('RESULT ' + json.dumps(out))\n"
    )
    assert _run(code) == {
        "gkd": "refused",
        "trainer": "refused",
        "user_sft_subclass": True,
        "sft": True,
    }
