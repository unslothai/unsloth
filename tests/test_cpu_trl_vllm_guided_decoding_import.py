# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU backend initialization must apply fix_vllm_guided_decoding_params before
install_cpu_training_defaults() so TRL <= 0.28 GRPOTrainer / RLOOTrainer / OnlineDPOTrainer
import cleanly and receive _unsloth_cpu_reference when vLLM >= 0.12 is installed."""

import importlib.metadata
import importlib.util
import os
import subprocess
import sys
import textwrap
from pathlib import Path
import pytest
from packaging.version import Version


# A vLLM >= 0.12 shaped package: StructuredOutputsParams only, plus dist-info so TRL's
# metadata based availability check sees vLLM as installed and takes its vLLM import branch.
_FAKE_VLLM_FILES = {
    "vllm/__init__.py": """
        __version__ = "0.12.0"
        from . import sampling_params
        from .sampling_params import SamplingParams
        class LLM:
            pass
    """,
    "vllm/sampling_params.py": """
        class SamplingParams:
            pass
        class StructuredOutputsParams:
            pass
    """,
    "vllm/distributed/__init__.py": "",
    "vllm/distributed/utils.py": "class StatelessProcessGroup:\n    pass\n",
    "vllm/distributed/device_communicators/__init__.py": "",
    "vllm/distributed/device_communicators/pynccl.py": "class PyNcclCommunicator:\n    pass\n",
    "vllm-0.12.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: vllm\nVersion: 0.12.0\n",
    "vllm-0.12.0.dist-info/RECORD": "",
}


_LAST_TRL_WITH_GUIDED_DECODING = Version("0.28.99")


def _write_fake_vllm(root):
    for rel, body in _FAKE_VLLM_FILES.items():
        path = root / rel
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(textwrap.dedent(body).lstrip())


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
    trl_version = Version(importlib.metadata.version("trl"))
    has_vllm = importlib.util.find_spec("vllm") is not None
    use_fake_vllm = not has_vllm and trl_version <= _LAST_TRL_WITH_GUIDED_DECODING
    if use_fake_vllm:
        fake_root = tmp_path / "fake_vllm"
        _write_fake_vllm(fake_root)
        pypath.insert(0, str(fake_root))
    if zoo_root.is_dir():
        pypath.append(str(zoo_root))
    if env.get("PYTHONPATH"):
        pypath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pypath)

    code = (
        "import trl.import_utils as tiu\n"
        + (
            "assert tiu.is_vllm_available(), 'vLLM not visible to TRL'\n"
            if has_vllm or use_fake_vllm
            else ""
        )
        + "import unsloth\n"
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
        timeout = 120,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "CPU_TRL_RL_IMPORT_OK" in proc.stdout


def test_fix_vllm_guided_decoding_params_aliases_structured_outputs(tmp_path):
    # Runs on every TRL version, so the patch keeps CI coverage where the trainer test skips the fake.
    repo_root = Path(__file__).resolve().parent.parent
    fake_root = tmp_path / "fake_vllm"
    _write_fake_vllm(fake_root)
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('_uif', {str(repo_root / 'unsloth' / 'import_fixes.py')!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "mod.fix_vllm_guided_decoding_params()\n"
        "from vllm.sampling_params import GuidedDecodingParams, StructuredOutputsParams\n"
        "assert GuidedDecodingParams is StructuredOutputsParams\n"
        "print('GUIDED_ALIAS_OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(fake_root)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env = env,
        capture_output = True,
        text = True,
        timeout = 120,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "GUIDED_ALIAS_OK" in proc.stdout
