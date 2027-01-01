# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Two processes whose group exists before `import unsloth`, as Studio starts them; one cannot build every trainer."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason = "gloo over a file store, Linux / macOS"
)

_RANK = r"""
import datetime, json, os, sys, time
import torch
import torch.distributed as dist

rank, broken, how, later = int(os.environ["RANK"]), sys.argv[1].split(","), sys.argv[2], sys.argv[3] == "later"
out = {}

def group():
    dist.init_process_group(
        "gloo", init_method = os.environ["RENDEZVOUS"], rank = rank, world_size = 2, timeout = datetime.timedelta(seconds = 300)
    )

if not later:
    group()
sys.path.insert(0, os.path.join(os.environ["ROOT"], "tests"))
import _zoo_aggressive_cuda_spoof
_zoo_aggressive_cuda_spoof.apply()
calls = []
for name in ("broadcast_object_list", "all_reduce", "barrier"):
    def counted(*args, _inner = getattr(dist, name), **kwargs):
        calls.append(1)
        return _inner(*args, **kwargs)
    setattr(dist, name, counted)
if str(rank) in broken and how == "import":
    class Missing:
        def find_spec(self, name, path = None, target = None):
            if name.endswith(".dpo_trainer"):
                raise ImportError("a file named gguf.py hides the package")
    sys.meta_path.insert(0, Missing())
if str(rank) in broken and how == "build":
    import unsloth_zoo.compiler as compiler
    inner = compiler.create_new_function
    def broken_build(name, *args, **kwargs):
        if name == "UnslothSFTTrainer":
            raise OSError("source code\nnot available")
        return inner(name, *args, **kwargs)
    compiler.create_new_function = broken_build
import unsloth, trl
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(os.environ["ROOT"])), unsloth.__file__
out.update(calls = len(calls), sft = trl.SFTTrainer.__name__, grpo = trl.GRPOTrainer.__name__, reward = trl.RewardTrainer.__name__)
if later:
    group()
try:
    args = trl.SFTConfig(output_dir = os.environ["OUT"], report_to = "none", bf16 = False, fp16 = False)
    trl.SFTTrainer(model = None, args = args, train_dataset = None)
except BaseException as error:
    out["error"] = f"{type(error).__name__}: {error}"
print("RESULT " + json.dumps(out), flush = True)
sys.stdout.flush()
os._exit(0 if "could not build" not in out.get("error", "") else 3)
"""


def _run(
    tmp_path,
    broken = "",
    how = "",
    later = False,
):
    """Each rank's record, None for one that was still waiting when the other had stopped the run."""
    (tmp_path / "rank.py").write_text(_RANK)
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    env.update(
        ROOT = str(ROOT),
        OUT = str(tmp_path),
        RENDEZVOUS = f"file://{tmp_path}/rendezvous",
        PYTHONPATH = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]),
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "cache"),
        UNSLOTH_DISABLE_STATISTICS = "1",
        UNSLOTH_IS_PRESENT = "1",  # one rank imports unsloth_zoo first
        HF_HUB_OFFLINE = "1",
        CUDA_VISIBLE_DEVICES = "",
        WORLD_SIZE = "2",
    )
    logs = [open(tmp_path / f"{r}.log", "w+") for r in range(2)]
    procs = [
        subprocess.Popen(
            [sys.executable, "rank.py", broken, how, "later" if later else ""],
            env = dict(env, RANK = str(r), LOCAL_RANK = str(r)),
            stdout = logs[r],
            stderr = subprocess.STDOUT,
            cwd = tmp_path,
        )
        for r in range(2)
    ]
    end = time.monotonic() + 280  # under the group's own timeout: a rank that waits is caught here
    while time.monotonic() < end and None in (codes := [p.poll() for p in procs]):
        if any(codes):
            time.sleep(2)  # as torchrun and Studio: one rank stopped, so the others are ended
            break
        time.sleep(0.2)
    out = []
    for p, log in zip(procs, logs):
        if p.poll() is None:
            p.kill()
            p.wait()
        log.seek(0)
        text = log.read()
        log.close()
        found = [line for line in text.splitlines() if line.startswith("RESULT ")]
        assert found or p.returncode < 0, text[-3000:]
        out.append(json.loads(found[-1][7:]) if found else None)
    return out


def _needs_a_zoo_that_builds_on_each_rank_alone():
    if not hasattr(pytest.importorskip("unsloth_zoo.utils"), "rank_alone"):
        pytest.skip(
            reason = "an older unsloth_zoo builds each trainer on all ranks together, so the import itself hangs"
        )


def test_a_trainer_that_one_rank_cannot_import_changes_no_other(tmp_path):
    _needs_a_zoo_that_builds_on_each_rank_alone()
    for r in _run(tmp_path, "1", "import"):
        assert r["calls"] == 0, "a rank waits for the other one while it imports unsloth"
        assert [r["sft"], r["grpo"], r["reward"]] == [
            "UnslothSFTTrainer",
            "UnslothGRPOTrainer",
            "UnslothRewardTrainer",
        ]
        assert "could not build" not in r["error"]


@pytest.mark.parametrize(
    "rank, later", [(1, False), (0, False), (1, True)], ids = ["rank1", "rank0", "torchrun"]
)
def test_a_rank_with_trl_own_trainer_stops_the_run(tmp_path, rank, later):
    if not later:
        _needs_a_zoo_that_builds_on_each_rank_alone()
    r = _run(tmp_path, str(rank), "build", later)[rank]
    assert r is not None and r["sft"] == "SFTTrainer" and r["grpo"] == "UnslothGRPOTrainer"
    assert f"rank {rank} could not build Unsloth's SFTTrainer" in r["error"]
    assert "OSError: source code not available" in r["error"] and "\n" not in r["error"]


def test_no_rank_stops_when_all_keep_trl_own_trainer(tmp_path):
    for r in _run(tmp_path, "0,1", "build"):
        assert r["sft"] == "SFTTrainer" and "could not build" not in r["error"]


@pytest.mark.parametrize("world, looks", [(None, 0), ("1", 0), ("2", 2)])
def test_one_process_does_not_look_for_the_trainer(monkeypatch, world, looks):
    import trl
    import trl.trainer

    import unsloth  # noqa: F401
    from unsloth.models import rl

    seen = []

    class Package:
        def __getattr__(self, name):
            seen.append(name)
            raise ImportError(name)

    monkeypatch.setattr(trl, "trainer", Package())
    monkeypatch.setattr(rl, "_patch_trl_rl_trainers_impl", lambda trainer_file: None)
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    if world is not None:
        monkeypatch.setenv("WORLD_SIZE", world)
    rl._patch_trl_rl_trainers("sft_trainer")
    assert seen == ["sft_trainer"] * looks
