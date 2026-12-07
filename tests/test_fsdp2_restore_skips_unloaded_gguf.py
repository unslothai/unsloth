# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""FSDP2 sharding of a model without packed GGUF layers must not import gguf_packed: that pulls in unsloth.kernels and
unsloth_zoo's device probe, which raises on the CPU-only ranks the distributed tests (and CPU users) run."""

import os
import subprocess
import sys
import textwrap

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SCRIPT = textwrap.dedent(
    """
    import importlib.machinery, importlib.util, os, sys, types

    import torch

    repo = sys.argv[1]
    for name, path in (("unsloth", ("unsloth",)), ("unsloth.models", ("unsloth", "models"))):
        package = types.ModuleType(name)
        package.__path__ = [os.path.join(repo, *path)]
        package.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package = True)
        package.__spec__.submodule_search_locations = package.__path__
        sys.modules[name] = package
    spec = importlib.util.spec_from_file_location(
        "unsloth.models.fsdp2_native", os.path.join(repo, "unsloth", "models", "fsdp2_native.py")
    )
    native = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = native
    spec.loader.exec_module(native)

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    restored = native._restore_offloaded_replicated(model, list(model.parameters()), torch.device("cpu"))
    print("RESTORED", len(restored))
    # A non-GGUF packed weight (MXFP4 / NVFP4 / INT4) sharded on a CPU-only rank: no gguf_packed import either.
    packed = torch.nn.Module()
    packed.weight_packed = torch.nn.Parameter(torch.zeros(8, dtype = torch.uint8), requires_grad = False)
    native._drop_packed_state_caches(packed, {packed.weight_packed})
    print("DROPPED")
    print("GGUF_IMPORTED", "unsloth.models.gguf_packed" in sys.modules)
    print("KERNELS_IMPORTED", "unsloth.kernels" in sys.modules)
    """
)


def test_restore_without_packed_gguf_imports_nothing():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_DISABLE_CPU_FALLBACK = "1")
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT, REPO], capture_output = True, text = True, env = env, timeout = 300
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "RESTORED 0" in proc.stdout, proc.stdout
    assert "DROPPED" in proc.stdout, proc.stdout
    assert "GGUF_IMPORTED False" in proc.stdout, proc.stdout
    assert "KERNELS_IMPORTED False" in proc.stdout, proc.stdout
