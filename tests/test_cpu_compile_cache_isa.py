# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU torch.compile: AVX512 and AVX2 runs that share one Inductor cache folder both compute the right result."""

import json
import os
import shutil
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RUN = r"""
import json, os
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(os.environ["TEST_REPO"]))
import torch
from torch._inductor import config
torch.set_num_threads(1)

def documents(positions):  # as an attention mask of packed rows
    label = (torch.diff(positions, prepend = positions[:, :1] - 1, dim = -1) != 1).cumsum(-1)
    n = positions.shape[1]
    causal = torch.arange(n)[None, :] <= torch.arange(n)[:, None]
    return (label[:, None, :] == label[:, :, None]) & causal[None], label.sum(-1)

compiled = torch.compile(documents, dynamic = True)
wrong = 0
for a, b in ((18, 8), (20, 6), (14, 16), (19, 11), (33, 9)):
    positions = torch.tensor([list(range(a)) + list(range(b))])
    wrong += sum(not torch.equal(x, y) for x, y in zip(compiled(positions), documents(positions)))
print("RESULT", json.dumps(dict(wrong = wrong, isa = torch.backends.cpu.get_cpu_capability(), simdlen = config.cpp.simdlen)))
"""


def _run(cache, **extra):
    drop = (
        "ATEN_CPU_CAPABILITY",
        "TORCHDYNAMO_DISABLE",
        "TORCH_COMPILE_DISABLE",
        "UNSLOTH_IS_PRESENT",
        "UNSLOTH_ALLOW_CPU",  # the GPU import route without a GPU; a CPU user takes the other one
        "UNSLOTH_FORCE_CPU",
        "UNSLOTH_DISABLE_CPU_FALLBACK",
    )
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        HIP_VISIBLE_DEVICES = "",
        UNSLOTH_DISABLE_STATISTICS = "1",
        TORCHINDUCTOR_CACHE_DIR = str(cache),
        TEST_REPO = REPO,
        PYTHONPATH = os.pathsep.join([REPO, *filter(None, [os.environ.get("PYTHONPATH")])]),
        **extra,
    )
    done = subprocess.run([sys.executable, "-c", RUN], env = env, capture_output = True, text = True)
    lines = [x for x in done.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, (done.stdout + done.stderr)[-3000:]
    return json.loads(lines[-1][7:])


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("g++") is None, reason = "needs g++")
def test_avx2_run_after_an_avx512_run_in_one_cache(tmp_path):
    first = _run(tmp_path)
    if first["isa"] != "AVX512":
        pytest.skip(f"needs an AVX512 CPU, this one is {first['isa']}")
    second = _run(tmp_path, ATEN_CPU_CAPABILITY = "avx2")
    third = _run(tmp_path)
    assert second["isa"] == "AVX2" and third["isa"] == "AVX512"
    assert [r["wrong"] for r in (first, second, third)] == [0, 0, 0]
    assert [r["simdlen"] for r in (first, second, third)] == [None, 256, None]


@pytest.mark.parametrize(
    "isa,before,after",
    [("AVX2", None, 256), ("AVX2", 512, 512), ("AVX512", None, None), ("NEON", None, None)],
)
def test_only_avx2_gets_its_own_key_and_a_set_width_is_kept(isa, before, after, monkeypatch):
    import torch
    from torch._inductor import config

    from unsloth.import_fixes import separate_avx2_compile_cache

    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: isa)
    kept = config.cpp.simdlen
    try:
        config.cpp.simdlen = before
        separate_avx2_compile_cache()
        assert config.cpp.simdlen == after
    finally:
        config.cpp.simdlen = kept
