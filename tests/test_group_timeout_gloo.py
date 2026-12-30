# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The group from_pretrained creates outlives a rank 0 that prepares a dataset for longer than NCCL's 10 minutes."""

import ast
import importlib.util
import json
import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
if not (torch.distributed.is_available() and torch.distributed.is_gloo_available()):
    pytest.skip("torch without gloo", allow_module_level = True)

REPO = Path(__file__).resolve().parents[1]

WORKER = """
import faulthandler, json, os, sys, time
faulthandler.dump_traceback_later(500, exit = True)
from datetime import timedelta
from pathlib import Path
import torch, torch.distributed as dist
from torch.distributed import distributed_c10d as c10d
import transformers
from unsloth import parallel_env
from unsloth.models._utils import patch_gradient_accumulation_fix

rank, folder, scenario = int(os.environ["RANK"]), Path(sys.argv[1]), sys.argv[2]
assert Path(parallel_env.__file__).is_relative_to(Path(sys.argv[3])), parallel_env.__file__
out = {}

def seconds(group = None):
    group = group or c10d._get_default_group()
    return group._get_backend(torch.device("cpu")).options._timeout.total_seconds()

def together(name):  # both ranks have finished their imports
    (folder / f"{name}{rank}").touch()
    while not (folder / f"{name}{1 - rank}").exists():
        time.sleep(0.02)

def arguments(ddp_timeout):
    return transformers.TrainingArguments(
        output_dir = str(folder), report_to = [], use_cpu = True, ddp_backend = "gloo", ddp_timeout = ddp_timeout
    )

patch_gradient_accumulation_fix(transformers.Trainer)
layout = parallel_env.ParallelLayout(tp = 2, dp = 1, world = 2, fsdp2 = False)
together("ready")
if scenario in ("slow", "hang"):
    c10d.default_pg_timeout = timedelta(seconds = 5)  # stands in for NCCL's 10 minutes
    group = layout.mesh()["tp"].get_group()
    sub_group = dist.new_group([0, 1])
    for name, one in (("default", group), ("sub_group", sub_group)):
        if rank == 0:
            time.sleep(12)
        start = time.monotonic()
        try:
            dist.barrier(group = one)
            out[name] = "met"
        except Exception as error:
            out[name] = f"gave up after {time.monotonic() - start:.0f} s: {error}"[:200]
            break
elif scenario == "arguments":
    layout.mesh()
    vote = dist.new_group([0, 1], timeout = timedelta(minutes = 5))
    short = dist.new_group([0, 1], timeout = timedelta(minutes = 10))
    rewards = dist.new_group([0, 1], timeout = timedelta(days = 7))
    plain = dist.new_group([0, 1])
    arguments(1800)
    out["default_arguments"] = seconds()
    arguments(5400)
    out["longer"] = [seconds(), seconds(plain), seconds(dist.new_group([0, 1]))]
    arguments(6000)
    out["longer_again"] = [seconds(), seconds(plain)]
    out["chosen"] = [seconds(vote), seconds(short), seconds(rewards)]
    arguments(60)
    out["never_shorter"] = seconds()
    from unsloth.nccl_env import gloo_group_timeout
    out["beside_nccl"] = [gloo_group_timeout(g).total_seconds() for g in (None, plain, vote)]
elif scenario == "arguments_first":
    arguments(5400)
    layout.mesh()
    out["longer"] = [seconds(), seconds(dist.new_group([0, 1]))]
elif scenario == "own_group":
    dist.init_process_group("gloo", timeout = timedelta(minutes = int(os.environ["OWN_MINUTES"])))
    layout.mesh()
    own = dist.new_group([0, 1], timeout = timedelta(minutes = 10))
    arguments(5400)
    out["kept"] = [seconds(), seconds(own)]
elif scenario == "vllm":
    from unsloth.models import loader
    from unsloth.nccl_env import default_group_made_here
    with default_group_made_here():
        loader._agree_fast_inference_across_ranks(True, True, {})
    out["before"] = seconds()
    arguments(5400)
    out["after"] = seconds()
elif scenario == "shorter_arguments":
    before = c10d.default_pg_timeout, c10d.default_pg_nccl_timeout
    # What Transformers does on a GPU; with use_cpu it passes no timeout.
    dist.init_process_group("gloo", timeout = timedelta(seconds = 60))
    arguments(60)
    layout.mesh()
    from unsloth.nccl_env import gloo_group_timeout
    out["kept"] = seconds()
    out["torch_defaults_kept"] = before == (c10d.default_pg_timeout, c10d.default_pg_nccl_timeout)
    out["beside_nccl"] = gloo_group_timeout(dist.new_group([0, 1])).total_seconds()
elif scenario == "vote":
    from unsloth.nccl_env import GLOO_BESIDE_NCCL, gloo_group_timeout
    layout.mesh()
    vote = dist.new_group([0, 1], timeout = gloo_group_timeout(), group_desc = GLOO_BESIDE_NCCL)
    arguments(7200)
    out["limits"] = [seconds(), seconds(vote)]
print("RESULT=" + json.dumps(out), flush = True)
together("done")
os._exit(0)
"""


def _run(tmp_path, scenario, **env):
    from tests._rendezvous_port import free_port

    port = free_port()
    ranks = []
    for rank in range(2):
        settings = {
            **{
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("UNSLOTH_DDP", "ACCELERATE_"))
            },
            "CUDA_VISIBLE_DEVICES": "",
            "UNSLOTH_DISABLE_CPU_FALLBACK": "0",
            "PYTHONPATH": str(REPO),
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "WORLD_SIZE": "2",
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            **env,
        }
        command = [sys.executable, "-c", WORKER, str(tmp_path), scenario, str(REPO)]
        ranks.append(
            subprocess.Popen(
                command, env = settings, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True
            )
        )
    results = []
    try:
        for process in ranks:
            text = process.communicate(timeout = 600)[0]
            lines = [line for line in text.splitlines() if line.startswith("RESULT=")]
            assert lines, text[-3000:]
            results.append(json.loads(lines[0][len("RESULT=") :]))
    finally:
        for process in ranks:
            process.kill()
    return results


def test_the_other_rank_waits_for_a_slow_rank_0(tmp_path):
    for result in _run(tmp_path, "slow"):
        assert result == {"default": "met", "sub_group": "met"}


def test_a_real_hang_still_ends(tmp_path):
    result = _run(tmp_path, "hang", UNSLOTH_DDP_TIMEOUT = "5")[1]
    assert result["default"].startswith("gave up after"), result


def test_a_longer_ddp_timeout_reaches_the_groups_that_exist(tmp_path):
    for result in _run(tmp_path, "arguments"):
        assert result == {
            "default_arguments": 1800,
            "longer": [5400, 5400, 5400],
            "chosen": [300, 600, 7 * 86400],
            "longer_again": [6000, 6000],
            "never_shorter": 6000,
            "beside_nccl": [3000, 3000, 150],
        }


def test_sub_groups_follow_the_group_the_arguments_made(tmp_path):
    for result in _run(tmp_path, "arguments_first"):
        assert result == {"longer": [5400, 5400]}


@pytest.mark.parametrize("minutes", [10, 30])
def test_a_group_the_user_made_keeps_its_timeout(tmp_path, minutes):
    for result in _run(tmp_path, "own_group", OWN_MINUTES = str(minutes)):
        assert result == {"kept": [minutes * 60, 600]}


def test_the_group_of_the_vllm_path_follows_the_arguments(tmp_path):
    for result in _run(tmp_path, "vllm"):
        assert result == {"before": 1800, "after": 5400}


def test_a_shorter_ddp_timeout_is_kept(tmp_path):
    for result in _run(tmp_path, "shorter_arguments"):
        assert result == {"kept": 60, "torch_defaults_kept": True, "beside_nccl": 30}


def test_the_gloo_vote_stays_below_nccl_when_half_is_a_default(tmp_path):
    for result in _run(tmp_path, "vote", UNSLOTH_DDP_TIMEOUT = "3600"):
        assert result == {"limits": [7200, 1800]}


def test_from_pretrained_marks_the_group_of_the_vllm_path():
    tree = ast.parse((REPO / "unsloth" / "models" / "loader.py").read_text(encoding = "utf-8"))
    called = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and "_agree_fast_inference" in ast.unparse(n.func)
    ]
    marked = [
        n
        for w in ast.walk(tree)
        if isinstance(w, ast.With) and "default_group_made_here" in ast.unparse(w.items[0])
        for n in ast.walk(w)
        if n in called
    ]
    assert len(called) == len(marked) == 2


class _Group:  # torch's groups take weak references, SimpleNamespace does not
    def __init__(self, options):
        self._device_types = ["cuda"]
        self._get_backend = lambda device: type("Backend", (), {"options": options})


@pytest.fixture
def nccl_env():
    spec = importlib.util.spec_from_file_location(
        "_nccl_env_timeout", REPO / "unsloth" / "nccl_env.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "value, seconds",
    [(None, 1800), ("7200", 7200), ("60", 60), ("0", 1), ("-5", 1), ("", 1800), ("1h", 1800)],
)
def test_the_group_takes_its_timeout_from_the_environment(nccl_env, monkeypatch, value, seconds):
    calls = []
    monkeypatch.setattr(
        torch.distributed, "init_process_group", lambda **kwargs: calls.append(kwargs)
    )
    monkeypatch.delenv("UNSLOTH_DDP_TIMEOUT", raising = False)
    if value is not None:
        monkeypatch.setenv("UNSLOTH_DDP_TIMEOUT", value)
    nccl_env.init_default_process_group("gloo")
    nccl_env.init_default_process_group("gloo", timeout = None)
    nccl_env.init_default_process_group("gloo", timeout = timedelta(seconds = 9))
    assert [call["timeout"] for call in calls] == [
        timedelta(seconds = s) for s in (seconds, seconds, 9)
    ]


@pytest.mark.parametrize("public", [True, False])
def test_both_ways_torch_offers_and_the_line_when_it_does_not_work(
    nccl_env, monkeypatch, capsys, public
):
    import types

    from torch.distributed import distributed_c10d as c10d

    options = types.SimpleNamespace(_timeout = timedelta(minutes = 30))
    group = _Group(options)

    def setter(timeout, group):
        options._timeout = timeout

    def refuse(timeout, group):
        raise RuntimeError("no such backend")

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(c10d, "_get_default_group", lambda: group)
    monkeypatch.setattr(c10d, "get_rank", lambda *a: 0)
    monkeypatch.setattr(c10d, "_world", types.SimpleNamespace(pg_map = [group]))
    monkeypatch.setattr(c10d, "default_pg_nccl_timeout", timedelta(minutes = 10))
    monkeypatch.setattr(c10d, "default_pg_timeout", timedelta(minutes = 30))
    for one in (setter, refuse):
        options._timeout = timedelta(minutes = 30)
        monkeypatch.setattr(
            torch.distributed, "set_timeout", one if public else None, raising = False
        )
        monkeypatch.setattr(c10d, "_set_pg_timeout", refuse if public else one)
        nccl_env.remember_default_group()
        nccl_env.apply_ddp_timeout(7200)
        said = capsys.readouterr().out
        if one is setter:
            assert options._timeout == c10d.default_pg_nccl_timeout == timedelta(hours = 2)
            assert said == ""
        else:
            assert said.count("UNSLOTH_DDP_TIMEOUT=7200") == 1, said


def test_a_torch_without_the_private_names_only_says_so(nccl_env, monkeypatch, capsys):
    import types

    options = types.SimpleNamespace(_timeout = timedelta(minutes = 30))
    group = _Group(options)
    c10d = types.SimpleNamespace(_get_default_group = lambda: group, get_rank = lambda: 0)
    monkeypatch.setattr(nccl_env, "_initialized_c10d", lambda: c10d)
    monkeypatch.setattr(torch.distributed, "set_timeout", None, raising = False)
    nccl_env.remember_default_group()
    for world in (types.SimpleNamespace(), types.SimpleNamespace(pg_map = [group])):
        c10d._world = world
        nccl_env.apply_ddp_timeout(7200)
        assert capsys.readouterr().out.count("UNSLOTH_DDP_TIMEOUT=7200") == 1
    del c10d._get_default_group
    nccl_env.remember_default_group()
    nccl_env.share_default_group_timeout()
    assert nccl_env.gloo_group_timeout() == timedelta(minutes = 15)


def test_the_group_a_pipeline_saves_over_follows_its_nccl_group():
    tree = ast.parse((REPO / "unsloth" / "models" / "pp_native.py").read_text(encoding = "utf-8"))
    ram_group = next(n for n in ast.walk(tree) if getattr(n, "name", "") == "_ram_group")
    limits = [
        (k.arg, ast.unparse(k.value))
        for n in ast.walk(ram_group)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "dist.new_group"
        for k in n.keywords
        if k.arg in ("timeout", "group_desc")
    ]
    assert limits == [
        ("timeout", "gloo_group_timeout(self.group)"),
        ("group_desc", "GLOO_BESIDE_NCCL"),
    ]


def test_no_other_code_creates_the_default_group():
    makers = []
    for path in sorted((REPO / "unsloth").rglob("*.py")):
        source = path.read_text(encoding = "utf-8")
        if "init_process_group" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "attr", "") == "init_process_group"
            ):
                makers.append(path.name)
    assert makers == ["nccl_env.py"]
