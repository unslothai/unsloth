# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""The tensor parallel first-batch check hashes a batch without importing the context parallel stack.

context_parallel resolves the device type at import, which raises on an accelerator-less host, so a TP
Trainer step that imported it failed every CPU gloo TP trainer test (#21453).
"""

import os
import subprocess
import sys
import textwrap

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SCRIPT = textwrap.dedent(
    """
    import importlib.machinery, importlib.util, os, sys, types

    import torch
    import torch.distributed as dist

    repo = sys.argv[1]
    for name, path in (("unsloth", ("unsloth",)), ("unsloth.models", ("unsloth", "models"))):
        package = types.ModuleType(name)
        package.__path__ = [os.path.join(repo, *path)]
        package.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package = True)
        package.__spec__.submodule_search_locations = package.__path__
        sys.modules[name] = package
    spec = importlib.util.spec_from_file_location(
        "unsloth.models.tp_native", os.path.join(repo, "unsloth", "models", "tp_native.py")
    )
    tpn = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tpn
    spec.loader.exec_module(tpn)

    class Mesh:
        def size(self):
            return 2

        def get_group(self):
            return None

    gathered = []

    def all_gather_object(out, obj, group = None):
        gathered.append(obj)
        out[:] = [obj] * len(out)

    dist.is_available = lambda: True
    dist.is_initialized = lambda: True
    dist.all_gather_object = all_gather_object
    tpn._check_same_tp_batch({"input_ids": torch.arange(8).reshape(1, 8)}, Mesh())
    assert len(gathered) == 1 and len(gathered[0]) == 64, gathered
    print("CP_IMPORTED", "unsloth.context_parallel" in sys.modules)
    """
)


def test_tp_batch_check_does_not_import_context_parallel():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", PYTHONPATH = REPO)
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT, REPO],
        capture_output = True,
        text = True,
        env = env,
        timeout = 300,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "CP_IMPORTED False" in proc.stdout, proc.stdout
