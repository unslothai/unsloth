# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import multiprocessing
import os
import subprocess
import sys

import pytest
import torch  # noqa: F401  (as every gloo test module: imported before the rank function runs)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CONFTEST = os.path.join(REPO, "tests", "conftest.py")

pytestmark = [
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "fd passing / memfd: Linux"),
    # One worker: three at once exhaust a 16 GB runner.
    pytest.mark.xdist_group("rank_zygote"),
    # Two unsloth imports can exceed 330 s on a busy runner.
    pytest.mark.timeout(900),
]


def _fingerprint():
    import warnings

    import torch
    import transformers

    import unsloth  # noqa: F401
    from unsloth import device_type

    keep = (
        "UNSLOTH_",
        "TORCHINDUCTOR_",
        "TRITON_",
        "ACCELERATE_",
        "HF_",
        "TOKENIZERS_",
        "OMP_",
        "CUDA_",
    )
    env = {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith(keep) and not k.startswith("UNSLOTH_TEST_RANK_ZYGOTE")
    }
    # Built from a set, so order varies per rank.
    env["UNSLOTH_IGNORED_TOKENIZER_NAMES"] = sorted(
        env.get("UNSLOTH_IGNORED_TOKENIZER_NAMES", "").split("\n")
    )
    return {
        "env": env,
        "device_type": device_type.DEVICE_TYPE,
        "trainer_init": f"{transformers.Trainer.__init__.__module__}.{transformers.Trainer.__init__.__qualname__}",
        "manual_seed": torch.manual_seed.__module__,
        "adamw_init_group": torch.optim.AdamW._init_group.__module__,
        "warnings": len(warnings.filters),
        "unsloth_file": os.path.realpath(unsloth.__file__),
        "parent": multiprocessing.parent_process() is not None,
        "inheriting_flag_seen": _INHERITING,
        "str_hash": hash("rank zygote"),
    }


_INHERITING = bool(getattr(multiprocessing.current_process(), "_inheriting", False))


def _rank_via_conftest(
    rank,
    world,
    env,
    out,
    import_first = None,
    group_first = False,
):
    os.environ.update(RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank))
    # Both GPU-hiding styles must reuse the zygote's import.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if rank == 1:
        os.environ["ZE_AFFINITY_MASK"] = "-1"
    os.environ.update(env)
    if group_first:
        import datetime

        import torch.distributed as dist

        rendezvous = (
            {"init_method": "env://"}
            if group_first == ("env",)
            else {"store": dist.FileStore(out.rsplit("_", 1)[0] + ".store", world)}
        )
        dist.init_process_group(
            "gloo",
            rank = rank,
            world_size = world,
            timeout = datetime.timedelta(seconds = 120),
            **rendezvous,
        )
    for name in [import_first] if isinstance(import_first, str) else import_first or ():
        __import__(name)
    import importlib.util

    spec = importlib.util.spec_from_file_location("_tp_conftest", CONFTEST)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    fingerprint = _fingerprint()
    if group_first:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()
    with open(out, "w", encoding = "utf-8") as f:
        json.dump(fingerprint, f, sort_keys = True)


def _rank_exit(code, queue):
    queue.put(("alive", os.getpid()))
    queue.close()
    queue.join_thread()  # flushed before os._exit skips the feeder thread
    if code == "raise":
        raise RuntimeError("raised in the rank")
    os._exit(code)


def _drive(tmp, cases):
    sys.path.insert(0, os.path.join(HERE, "_shared"))
    import importlib.util

    spec = importlib.util.spec_from_file_location("_drive_conftest", CONFTEST)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    ctx = multiprocessing.get_context("spawn")
    report = {}
    for name, (env, import_first, *group_first) in cases.items():
        if env.get("MASTER_PORT") == "0":
            from _rendezvous_port import free_port
            env = {**env, "MASTER_PORT": str(free_port())}
        outs = [os.path.join(tmp, f"{name}_{r}.json") for r in range(2)]
        procs = [
            ctx.Process(
                target = _rank_via_conftest, args = (r, 2, env, outs[r], import_first, *group_first)
            )
            for r in range(2)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        report[name] = {
            "codes": [p.exitcode for p in procs],
            "ranks": [
                json.load(open(o, encoding = "utf-8")) if os.path.exists(o) else None for o in outs
            ],
        }
    queue = ctx.Queue()
    codes = {}
    for code in (0, 7, "raise"):
        p = ctx.Process(target = _rank_exit, args = (code, queue))
        p.start()
        p.join(600)
        codes[str(code)] = [p.exitcode, queue.get(timeout = 60)[0]]
    report["exit_codes"] = codes
    with open(os.path.join(tmp, "report.json"), "w", encoding = "utf-8") as f:
        json.dump(report, f, sort_keys = True)


CASES = {
    "plain": ({}, None),
    "tp_layout": (
        {"UNSLOTH_TP_SIZE": "2"},
        None,
    ),
    "plain_again": ({}, None),
    "imports_first": ({}, "transformers"),
    "imports_first_again": ({}, "transformers"),
}

# After a rendezvous the peer holds a connection, so a fork must re-execute there.
GROUP_CASES = {
    "group_first": ({}, ["transformers"], True),
    "group_first_env": (
        {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "0"},
        ["transformers"],
        ("env",),
    ),
}
# A FileStore re-executes at the group; env:// at the rendezvous.
GROUP_REEXEC = {
    "group_first": "a process group before the conftest",
    "group_first_env": "a rendezvous before the conftest",
}


def _run(
    tmp_path,
    zygote,
    names = None,
):
    tmp = tmp_path / f"zygote{zygote}"
    tmp.mkdir()
    stats = tmp / "stats"
    env = dict(os.environ)
    env.update(
        UNSLOTH_TEST_RANK_ZYGOTE = str(zygote),
        UNSLOTH_TEST_RANK_ZYGOTE_STATS = str(stats),
        UNSLOTH_TEST_RANK_ZYGOTE_HOT = "0",
        CUDA_VISIBLE_DEVICES = "",
        PYTHONPATH = os.pathsep.join(p for p in (HERE, REPO, env.get("PYTHONPATH")) if p),
        UNSLOTH_TEST_RANK_ZYGOTE_MAX = "4",
        UNSLOTH_TEST_RANK_ZYGOTE_MIN_FREE_GB = "0",
    )
    for name in ("PYTEST_XDIST_TESTRUNUID", "PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT"):
        env.pop(name, None)
    cases = (
        "t.CASES"
        if names is None
        else f"{{k: {{**t.CASES, **t.GROUP_CASES}}[k] for k in {names!r}}}"
    )
    code = f"import test_rank_zygote_gloo as t; t._drive({str(tmp)!r}, {cases})"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env = env,
        cwd = REPO,
        stdin = subprocess.DEVNULL,
        start_new_session = True,
        capture_output = True,
        text = True,
        timeout = 1500,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    report = json.loads((tmp / "report.json").read_text(encoding = "utf-8"))
    sys.path.insert(0, os.path.join(HERE, "_shared"))
    import rank_zygote

    return report, rank_zygote.summary(str(stats))


@pytest.fixture(scope = "module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rank_zygote")
    spawned, _ = _run(tmp, 0)
    forked, summary = _run(tmp, 1)
    return spawned, forked, summary


def test_a_forked_rank_reports_what_a_spawned_rank_does(runs):
    spawned, forked, _ = runs
    for name in CASES:
        assert spawned[name]["codes"] == [0, 0], spawned[name]
        assert forked[name]["codes"] == [0, 0], forked[name]
        for rank in range(2):
            got, want = (dict(r[name]["ranks"][rank]) for r in (forked, spawned))
            got.pop("str_hash"), want.pop("str_hash")
            assert got == want, (name, rank)


def test_two_ranks_hash_strings_differently(runs):
    if os.environ.get("PYTHONHASHSEED", "random") != "random":
        pytest.skip("PYTHONHASHSEED fixes one seed for every process")
    for report in runs[:2]:
        for name in ("plain", "tp_layout"):
            ranks = report[name]["ranks"]
            assert ranks[0]["str_hash"] != ranks[1]["str_hash"], name


def test_the_env_layout_reaches_the_import(runs):
    spawned, forked, _ = runs
    for report in (spawned, forked):
        assert (
            report["tp_layout"]["ranks"][0]["trainer_init"]
            != report["plain"]["ranks"][0]["trainer_init"]
        )


def test_the_zygote_path_is_taken(runs):
    _, _, summary = runs
    counts, reasons = summary["counts"], summary["reasons"]
    why = (counts, reasons)
    assert counts["hit"] >= 4, why
    assert counts["start"] >= 8, why
    assert counts["respawn"] <= 2, why
    assert set(reasons) <= {
        "spawned: observed",
        "imported transformers before the conftest",
    }, why


@pytest.mark.parametrize("name", sorted(GROUP_CASES))
def test_a_rank_that_rendezvouses_before_the_conftest_re_executes_first(tmp_path, name):
    names = ("plain", "plain_again", name)
    spawned, _ = _run(tmp_path, 0, names)
    forked, summary = _run(tmp_path, 1, names)
    assert spawned[name]["codes"] == [0, 0], spawned[name]
    assert forked[name]["codes"] == [0, 0], forked[name]
    for rank in range(2):
        got, want = (dict(r[name]["ranks"][rank]) for r in (forked, spawned))
        got.pop("str_hash"), want.pop("str_hash")
        assert got == want, rank
    assert summary["reasons"].get(GROUP_REEXEC[name]) == 2, summary
    assert "imported transformers before the conftest" not in summary["reasons"], summary


def test_exit_codes_exceptions_and_queues_come_back(runs):
    spawned, forked, _ = runs
    assert forked["exit_codes"] == spawned["exit_codes"]
    assert forked["exit_codes"] == {"0": [0, "alive"], "7": [7, "alive"], "raise": [1, "alive"]}
