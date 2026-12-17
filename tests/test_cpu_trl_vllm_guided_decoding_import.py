# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU backend initialization must apply fix_vllm_guided_decoding_params before
install_cpu_training_defaults() so TRL <= 0.28 GRPOTrainer / RLOOTrainer / OnlineDPOTrainer
import cleanly and receive _unsloth_cpu_reference when vLLM >= 0.12 is installed."""

import os
import subprocess
import sys
from pathlib import Path
import pytest


def test_cpu_init_patches_vllm_guided_decoding_and_trl_rl_trainers(tmp_path):
    pytest.importorskip("trl")
    unsloth_zoo = pytest.importorskip("unsloth_zoo")
    repo_root = Path(__file__).resolve().parent.parent
    zoo_root = Path(unsloth_zoo.__file__).resolve().parent.parent
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["UNSLOTH_NO_LOCAL_GPU"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["TMPDIR"] = str(tmp_path)
    pypath = [str(repo_root)]
    if zoo_root.is_dir():
        pypath.append(str(zoo_root))
    if env.get("PYTHONPATH"):
        pypath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pypath)

    code = (
        "import types, sys\n"
        "import importlib.machinery, importlib.util\n"
        "if importlib.util.find_spec('vllm') is None:\n"
        "    vllm_mod = types.ModuleType('vllm')\n"
        "    sp_mod = types.ModuleType('vllm.sampling_params')\n"
        "    class StructuredOutputsParams: pass\n"
        "    sp_mod.StructuredOutputsParams = StructuredOutputsParams\n"
        "    vllm_mod.sampling_params = sp_mod\n"
        "    vllm_mod.__spec__ = importlib.machinery.ModuleSpec('vllm', loader=None)\n"
        "    sp_mod.__spec__ = importlib.machinery.ModuleSpec('vllm.sampling_params', loader=None)\n"
        "    sys.modules['vllm'] = vllm_mod\n"
        "    sys.modules['vllm.sampling_params'] = sp_mod\n"
        "import unsloth\n"
        "from trl import GRPOTrainer, RLOOTrainer\n"
        "try:\n"
        "    from trl import OnlineDPOTrainer\n"
        "except ImportError:\n"
        "    from trl.experimental.online_dpo import OnlineDPOTrainer\n"
        "assert any(getattr(c.__init__, '_unsloth_cpu_reference', False) for c in GRPOTrainer.__mro__)\n"
        "assert any(getattr(c.__init__, '_unsloth_cpu_reference', False) for c in RLOOTrainer.__mro__)\n"
        "print('CPU_TRL_RL_IMPORT_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env = env,
        capture_output = True,
        text = True,
        timeout = 60,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "CPU_TRL_RL_IMPORT_OK" in proc.stdout
