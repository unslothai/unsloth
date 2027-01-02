# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "consolidated-tests-ci.yml"
)
ACTION = (
    Path(__file__).resolve().parents[2] / ".github" / "actions" / "core-cpu-setup" / "action.yml"
)

CORE_JOBS = ("consolidated", "consolidated-zoo")
SETUP_ACTION = "./.github/actions/core-cpu-setup"

ISOLATED = [
    ("tests/test_mlx_generate.py", "8 failures under xdist that serial does not produce"),
    (
        "tests/test_moe_bnb4bit_per_expert_conversions.py",
        "6 failures under xdist that serial does not produce",
    ),
    ("tests/test_hf_xet_fallback.py", "sub-second wall-clock margins under CPU contention"),
    # MLX shims alter sys.modules, so these files each need a fresh process.
    ("tests/test_mlx_neftune_quant_map.py", "the mlx shim un-skips it and the stub then raises"),
    ("tests/test_mlx_gated_delta_vjp.py", "the mlx shim changes which backend it exercises"),
    (
        "tests/test_gemma3_forced_float32_boundary_dtype.py",
        "the mlx shim leaves patch_Gemma3MLP unable to install its forward",
    ),
]

ZOO_MARKER = "--dist loadfile tests/"

MLX_FORMERLY_DESELECTED = (
    "tests/test_mlx_finetune_last_n_layers.py::"
    "test_get_peft_model_passes_finetune_last_n_layers_through"
)


def _commands() -> list[str]:
    text = WORKFLOW.read_text(encoding = "utf-8")
    joined = re.sub(r"\\\s*\n\s*", " ", text)
    return [
        line.strip()
        for line in joined.splitlines()
        if "python -m pytest" in line and not line.lstrip().startswith("#")
    ]


def _zoo_parallel() -> str:
    hits = [c for c in _commands() if ZOO_MARKER in c and "-n 4" in c]
    assert len(hits) == 1, (
        f"expected exactly one parallel zoo pytest run, found {len(hits)}. "
        f"This guard cannot check a command it cannot identify."
    )
    return hits[0]


def _zoo_mlx_group() -> str:
    hits = [c for c in _commands() if "$mlx_group" in c]
    assert len(hits) == 1, f"expected exactly one serial mlx group run, found {len(hits)}"
    return hits[0]


def _zoo_serial(path: str) -> str:
    hits = [c for c in _commands() if "-n 4" not in c and path in c]
    assert len(hits) == 1, f"expected exactly one serial rerun naming {path}, found {len(hits)}"
    return hits[0]


def test_the_zoo_suite_actually_runs_in_parallel() -> None:
    """If -n is dropped, the ignores below become pure test deletion."""
    cmd = _zoo_parallel()
    assert "--dist loadfile" in cmd, (
        "the parallel zoo run does not use --dist loadfile. 34 of the 236 zoo test files "
        "touch sys.modules or importlib.reload, so tests within a file have to stay on "
        "one worker and in order; the default `load` splits them per test."
    )


@pytest.mark.parametrize("path,reason", ISOLATED, ids = lambda v: v.split("/")[-1])
def test_an_isolated_file_is_ignored_by_the_parallel_run(path: str, reason: str) -> None:
    cmd = _zoo_parallel()
    covered = f"--ignore={path}" in cmd or (
        path.rsplit("/", 1)[-1].startswith("test_mlx_")
        and "--ignore-glob='tests/test_mlx_*.py'" in cmd
    )
    assert covered, (
        f"{path} ({reason}) is not ignored by the parallel zoo run, so it goes back to "
        f"failing intermittently depending on which worker picks it up"
    )


@pytest.mark.parametrize("path,reason", ISOLATED, ids = lambda v: v.split("/")[-1])
def test_an_isolated_file_still_runs_serially(path: str, reason: str) -> None:
    """An ignore with no rerun deletes the tests and stays green."""
    assert path in _zoo_serial(path), (
        f"{path} is ignored from the parallel run but never run again. Its tests are "
        f"simply not executed, and nothing else in CI would say so."
    )


@pytest.mark.parametrize("path,reason", ISOLATED, ids = lambda v: v.split("/")[-1])
def test_the_serial_rerun_is_not_itself_parallel(path: str, reason: str) -> None:
    assert "-n " not in _zoo_serial(path), (
        f"the serial rerun of {path} passes -n, which puts it back in the parallel "
        f"session whose ordering is what breaks it"
    )


def test_the_serial_reruns_tolerate_an_empty_collection() -> None:
    for path, _ in ISOLATED:
        assert "_keep" in _zoo_serial(path), (
            f"the rerun of {path} feeds its status straight into rc, so a module-level "
            f"skip (pytest exit 5, nothing collected) fails the whole job"
        )
    assert 'if [ "$1" = 5 ]' in WORKFLOW.read_text(
        encoding = "utf-8"
    ), "the isolated rerun no longer tolerates pytest's no-tests-collected exit"


@pytest.mark.parametrize("path,reason", ISOLATED, ids = lambda v: v.split("/")[-1])
def test_an_isolated_file_does_not_share_its_rerun(path: str, reason: str) -> None:
    cmd = _zoo_serial(path)
    others = [other for other, _ in ISOLATED if other != path and other in cmd]
    assert not others, (
        f"{path} shares its rerun process with {others}. These files are isolated "
        f"because they cannot share a process, and that includes each other."
    )


def test_the_deselects_survive_on_the_parallel_run() -> None:
    cmd = _zoo_parallel()
    assert (
        cmd.count("--deselect") == 1
    ), f"the parallel zoo run carries {cmd.count('--deselect')} deselects, expected 1"
    assert "test_merge_lora_moves_cpu_inputs_to_active_device" in cmd


def test_the_mlx_group_runs_the_last_n_layers_test() -> None:
    group = _zoo_mlx_group()
    assert MLX_FORMERLY_DESELECTED not in group, (
        f"{MLX_FORMERLY_DESELECTED} is deselected again, but it passes in the serial mlx "
        f"group on a GPU-less runner"
    )


def test_the_mlx_family_leaves_the_parallel_run_as_a_glob() -> None:
    """MLX tests' partial shims contaminate workers."""
    assert "--ignore-glob='tests/test_mlx_*.py'" in _zoo_parallel(), (
        "the parallel zoo run no longer excludes the mlx family as a glob, so the next "
        "test_mlx_*.py added upstream goes back to poisoning whichever file follows it"
    )


def test_the_mlx_group_runs_serially_and_skips_the_per_file_three() -> None:
    assert (
        "-n " not in _zoo_mlx_group()
    ), "the mlx group runs under xdist, which is the arrangement it exists to avoid"
    text = WORKFLOW.read_text(encoding = "utf-8")
    for path, _ in ISOLATED:
        name = path.rsplit("/", 1)[-1]
        if not name.startswith("test_mlx_"):
            continue
        stem = name[len("test_mlx_") : -len(".py")]
        assert f"{stem}|" in text or f"{stem})" in text, (
            f"{path} has its own process but is not excluded from the mlx group's file "
            f"list, so it runs twice and brings its shim back into that session"
        )


def test_an_empty_mlx_group_stops_the_step_instead_of_collecting_everything() -> None:
    """An empty unquoted mlx glob silently collects all of rootdir."""
    text = WORKFLOW.read_text(encoding = "utf-8")
    assert 'if [ -z "$mlx_group" ]' in text, (
        "nothing checks that the mlx group glob matched anything, so an empty glob "
        "silently turns this step into a serial run of the entire suite"
    )


def _doc() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))


def _job(jid: str) -> dict:
    jobs = _doc()["jobs"]
    assert jid in jobs, f"{jid} is gone from the workflow; the split it guards is undone"
    return jobs[jid]


def _job_commands(jid: str) -> list[str]:
    found = []
    for step in _job(jid)["steps"]:
        joined = re.sub(r"\\\s*\n\s*", " ", str(step.get("run", "")))
        found += [
            " ".join(line.split())
            for line in joined.splitlines()
            if "python -m pytest" in line and not line.lstrip().startswith("#")
        ]
    return found


def _preamble(jid: str) -> list[dict]:
    out: list[dict] = []
    for step in _job(jid)["steps"]:
        out.append(step)
        if str(step.get("uses", "")) == SETUP_ACTION:
            return out
    raise AssertionError(
        f"{jid} never calls {SETUP_ACTION}, so it no longer installs the environment "
        f"the other half of Core installs"
    )


def test_the_zoo_suite_runs_beside_core_and_not_inside_it() -> None:
    inside = [c for c in _job_commands("consolidated") if ZOO_MARKER in c]
    assert not inside, (
        f"the zoo suite is running inside the `consolidated` cell again ({inside}), so "
        f"every pull request waits through it before the rest of Core can finish"
    )
    beside = [c for c in _job_commands("consolidated-zoo") if ZOO_MARKER in c]
    assert (
        len(beside) == 1
    ), f"expected the parallel zoo run in the `consolidated-zoo` job, found {len(beside)}"


def test_a_selection_runs_in_the_core_job_only_when_it_is_short() -> None:
    (step,) = [s for s in _job("consolidated")["steps"] if "zoo_files.py" in str(s.get("run", ""))]
    assert "zoo_inside" in step["if"] and "zoo_inside" in step["env"]["ZOO_FILES"]


def test_every_zoo_file_is_collected_by_the_zoo_job() -> None:
    """The Core jobs no longer collect unsloth_zoo's tests only to look for import errors."""
    assert "--collect-only" not in WORKFLOW.read_text(encoding = "utf-8")
    assert " tests/ " in _zoo_parallel() and "-k " not in _zoo_parallel()


@pytest.mark.parametrize("jid", ["affected-zoo", "recorded-zoo"])
def test_the_other_zoo_jobs_are_the_zoo_job_with_another_matrix(jid: str) -> None:
    full, other = _job("consolidated-zoo"), _job(jid)
    for key in ("steps", "env", "runs-on", "timeout-minutes"):
        assert full[key] == other[key], key


def test_the_nightly_runs_every_combo_and_every_file() -> None:
    full, recorded = (_job(j)["strategy"]["matrix"] for j in ("consolidated-zoo", "recorded-zoo"))
    assert recorded["combo"] == full["combo"] and recorded["exclude"] == full["exclude"]
    shards = recorded["shard"]
    assert shards == list(range(1, len(shards) + 1)) and recorded["record"] == [True]
    runs = " ".join(str(s.get("run", "")) for s in _job("recorded-zoo")["steps"])
    assert 'zoo_files.py" --shard ${{ matrix.shard }}/' + str(len(shards)) in runs


def test_a_zoo_job_runs_exactly_one_of_selection_record_and_full_suite() -> None:
    steps = _job("consolidated-zoo")["steps"]
    run = {
        s["if"]: s["run"]
        for s in steps
        if re.search("zoo_files.py|" + ZOO_MARKER, s.get("run", ""))
    }
    full = "${{ !matrix.files && !matrix.record }}"
    assert set(run) == {"matrix.files", "matrix.record", full}
    assert 'zoo_files.py" $ZOO_FILES' in run["matrix.files"] and ZOO_MARKER in run[full]


def test_the_zoo_job_runs_every_zoo_step_that_left_the_cell() -> None:
    zoo = " \n".join(_job_commands("consolidated-zoo"))
    assert "_zoo_apply_fused_lm_head_shim.py" in zoo, (
        "unsloth_zoo.compiler.test_apply_fused_lm_head moved out of the consolidated "
        "cell but is not run by the zoo job either, so it runs nowhere"
    )
    for path, _ in ISOLATED:
        assert path in zoo, (
            f"{path}'s serial rerun is not in the zoo job. It is ignored by the parallel "
            f"run, so wherever its rerun went, it has to have gone with it"
        )


@pytest.mark.parametrize("jid", CORE_JOBS)
def test_both_halves_of_core_run_the_same_three_combos(jid: str) -> None:
    expected = _doc()["jobs"]["consolidated"]["strategy"]["matrix"]["combo"]
    assert [c["id"] for c in expected] == [
        "t4576-trl0latest",
        "tlatest5-trl1latest",
        "pyproject",
    ], "the Core combo ids changed; update this guard deliberately, not by accident"
    assert _job(jid)["strategy"]["matrix"]["combo"] == expected, (
        f"{jid}'s matrix no longer matches `consolidated`'s. GitHub Actions has no way to "
        f"share a matrix between jobs, so these are two copies, and a copy that drifts "
        f"means the two halves of Core are testing different (transformers, TRL) pins "
        f"while still reporting as one gate"
    )


def test_both_halves_of_core_share_one_install_preamble() -> None:
    a, b = (_preamble(jid) for jid in CORE_JOBS)
    assert len(a) == len(b), (
        f"the two Core jobs run {len(a)} and {len(b)} preamble steps. They install the "
        f"same environment, so their preambles have to be the same steps in the same order"
    )
    for left, right in zip(a, b):
        # consolidated-zoo borrows consolidated's pip cache read-only (see test_pip_cache_naming.py).
        assert left == right, (
            f"the Core preambles have drifted at step "
            f"{left.get('name') or left.get('uses')!r}:\n  consolidated:      {left}\n"
            f"  consolidated-zoo:  {right}"
        )


def test_both_halves_of_core_share_one_environment_and_one_runner() -> None:
    """ubuntu-latest queues far longer than other Ubuntu labels."""
    a, b = (_job(jid) for jid in CORE_JOBS)
    assert a["env"] == b["env"], (
        f"the two Core jobs no longer share a job-level env:\n  only in consolidated: "
        f"{ {k: v for k, v in a['env'].items() if b['env'].get(k) != v} }\n"
        f"  only in consolidated-zoo: "
        f"{ {k: v for k, v in b['env'].items() if a['env'].get(k) != v} }"
    )
    assert a["runs-on"] == b["runs-on"], (
        f"the two halves of Core run on different labels ({a['runs-on']} vs "
        f"{b['runs-on']}), so one of them queues behind a backlog the other skips"
    )


def test_the_shared_preamble_is_not_also_inlined() -> None:
    body = "\n".join(str(step.get("run", "")) for jid in CORE_JOBS for step in _job(jid)["steps"])
    for marker in ("pip install -e .", "download.pytorch.org/whl/cpu", "git clone"):
        assert marker not in body, (
            f"{marker!r} is inlined in a Core job again. The install lives in "
            f"{SETUP_ACTION} so both halves cannot drift apart; a second copy is the "
            f"drift, and it is silent until the two jobs disagree about a version"
        )
    action = yaml.safe_load(ACTION.read_text(encoding = "utf-8"))
    run = "\n".join(str(step.get("run", "")) for step in action["runs"]["steps"])
    for marker in ("pip install -e .", "download.pytorch.org/whl/cpu", "git clone"):
        assert marker in run, f"{SETUP_ACTION} no longer does {marker!r}"


def test_a_skipped_isolated_file_is_named_in_the_log() -> None:
    """Exit 5 is tolerated, so each isolated file must be named in the log."""
    text = WORKFLOW.read_text(encoding = "utf-8")
    for path, _ in ISOLATED:
        assert f'_keep "$?" {path}' in text, (
            f"the rerun of {path} does not pass its own name to _keep, so a silent "
            f"empty collection is reported without saying which file it was"
        )
