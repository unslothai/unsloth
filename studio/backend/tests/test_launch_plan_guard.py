# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Launch-plan guard: Studio's real GGUF planner over a hardware matrix, no GPU, no network.

The matrix (``_launch_plan_harness.cells``) covers CUDA / ROCm on Linux and Windows, Vulkan and CPU, 6 to
32 GB of VRAM, PCIe 3 and 4 links on CUDA, 16 / 32 / 64 GB hosts, and six popular GGUFs as header-only
fixtures. Every cell runs ``_resolve_gguf_load_intent`` and ``LlamaCppBackend.load_model`` and stops at
``Popen``.

Two kinds of checks:

* Invariants, each one a regression that shipped and cost decode speed on real hardware. They are
  computed from the argv and the fixture, never from Studio's own helpers, so a planner bug cannot
  hide itself.
* A golden table (``fixtures/launch_plan/golden.txt``), one line per cell with the flags that decide speed.
  Any change to any cell fails with a diff, so a PR that changes a launch shows which hardware it moves.
  Regenerate with ``python studio/backend/tests/_launch_plan_harness.py --regen`` and commit the diff.
"""

from __future__ import annotations

import difflib
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import _launch_plan_harness as H  # noqa: E402

GIB = 1 << 30
# Drafters that need recurrent rollback snapshots in llama.cpp (common_params_speculative::need_n_rs_seq).
ROLLBACK_SPEC = {
    "mtp",
    "draft-mtp",
    "draft-eagle3",
    "draft-dflash",
    "draft-dflash2",
    "draft-dspark",
}
LLAMA_DEFAULT_N_MAX = 3
LLAMA_DEFAULT_BATCH, LLAMA_DEFAULT_UBATCH = 2048, 512
MIN_CTX = 4096


@pytest.fixture(scope = "module")
def plan(tmp_path_factory):
    root = tmp_path_factory.mktemp("launch_plan")
    out = root / "plan.json"
    jobs = str(max(2, min(8, os.cpu_count() or 2)))
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, "_launch_plan_harness.py"),
            "--out",
            str(out),
            "-j",
            jobs,
            "--root",
            str(root / "work"),
        ],
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    with open(out) as f:
        data = json.load(f)
    data["facts"] = {m: H.model_facts(data["models_dir"], m) for m in H.MODELS}
    return data


def _flag(argv, *names):
    return H.flag(argv, *names)


def _int(v, default = None):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _spec_types(argv):
    """The drafters ``--spec-type`` names; llama.cpp takes a comma list (e.g. ``ngram-mod,draft-mtp``)."""
    st = _flag(argv, "--spec-type")
    return set(str(st).split(",")) - {"none"} if isinstance(st, str) else set()


def _launches(plan):
    for cid, row in sorted(plan["results"].items()):
        if row.get("argv"):
            yield cid, row, row["cell"], row["argv"], row.get("env_added") or {}


def _spilled(plan, cell):
    """The weights alone exceed the card: a spill no planner choice can avoid."""
    if not cell["vram_gb"]:
        return False
    return plan["facts"][cell["model"]]["weight_bytes"] > cell["vram_gb"] * GIB


def _report(bad, what):
    assert not bad, f"{len(bad)} cells {what}:\n" + "\n".join(bad[:40])


def test_every_cell_launches(plan):
    missing = [
        f"{cid}: {row.get('error')}"
        for cid, row in sorted(plan["results"].items())
        if not row.get("argv")
    ]
    _report(missing, "never reached llama-server")
    assert len(plan["results"]) == len(H.cells())


def test_no_default_moe_cache_cpu_share(plan):
    """#22404 / #22522 put --moe-cache-cpu-share 1 on PCIe 3 links: decode fell to 0.40-0.70x. Opt-in only (#22968)."""
    bad = []
    for cid, row, cell, argv, env in _launches(plan):
        if "--moe-cache-cpu-share" in argv or "LLAMA_ARG_MOE_CACHE_CPU_SHARE" in env:
            bad.append(
                f"{cid}: share={_flag(argv, '--moe-cache-cpu-share')} {row['summary'] if 'summary' in row else ''}"
            )
    _report(bad, "default a MoE cache CPU share nobody asked for")


def test_spilled_mtp_depth_at_most_two(plan):
    """#22765 drafted a spilled Qwen4 MTP 3 deep: prose decode lost 10-20%. Depth 2 since #22859."""
    bad = []
    for cid, row, cell, argv, env in _launches(plan):
        if not _spec_types(argv) & {"mtp", "draft-mtp"} or not _spilled(plan, cell):
            continue
        n_max = _int(_flag(argv, "--spec-draft-n-max"), LLAMA_DEFAULT_N_MAX)
        if n_max > 2:
            bad.append(f"{cid}: --spec-draft-n-max {n_max}")
    _report(bad, "draft a spilled MTP deeper than 2")


def _micro_batch(argv, env):
    b = _int(
        _flag(argv, "-b", "--batch-size"), _int(env.get("LLAMA_ARG_BATCH"), LLAMA_DEFAULT_BATCH)
    )
    ub = _int(
        _flag(argv, "-ub", "--ubatch-size"), _int(env.get("LLAMA_ARG_UBATCH"), LLAMA_DEFAULT_UBATCH)
    )
    return min(b, ub) if ub else b


def _planner_has(symbol):
    """Whether llama_cpp.py defines ``symbol``: a pending fix is detected without importing Studio here."""
    if os.environ.get("LAUNCH_PLAN_STRICT") == "1":
        return True
    with open(os.path.join(H.BACKEND, "core", "inference", "llama_cpp.py"), encoding = "utf-8") as f:
        return f"def {symbol}(" in f.read()


def test_rollback_drafter_micro_batch_above_keep_tail(plan, request):
    """A rollback drafter on a recurrent target needs n_ubatch > n_max + 1 (llama-batch.cpp GGML_ASSERT).

    #22344 cut spilled MoEs to 2 slots, so a batch size of 1 became -b 2 with no -ub; every MTP depth then
    aborted at warm-up and the retry ladder fell back to FA off, no expert cache and no MTP (#22854).
    """
    bad = []
    for cid, row, cell, argv, env in _launches(plan):
        st = ",".join(sorted(_spec_types(argv) & ROLLBACK_SPEC))
        if not st or not plan["facts"][cell["model"]]["recurrent"]:
            continue
        n_max = _int(_flag(argv, "--spec-draft-n-max"), LLAMA_DEFAULT_N_MAX)
        ub = _micro_batch(argv, env)
        if not ub > n_max + 1:
            bad.append(f"{cid}: micro-batch {ub} with {st} n_max {n_max} (needs > {n_max + 1})")
    # Until #22984 merges main emits the crashing micro-batch; its launch floor flips this to a hard fail.
    if bad and not _planner_has("_rs_keep_tail_batch_floor"):
        pytest.xfail("needs the micro-batch floor from #22984: " + bad[0])
    _report(bad, "launch a recurrent rollback drafter with a micro-batch llama.cpp aborts on")


def test_rocm_expert_copy_kept_when_it_fits(plan):
    """#22718 set LLAMA_MOE_CACHE_MATERIALIZE=0 on ROCm whenever copy + full --cache-ram + checkpoints
    exceeded RAM, so every 32 GB host looked up experts on the host. Shrinking the prompt cache makes room
    (#22966); the copy may only be skipped when the experts cannot fit next to the rest of the launch.

    Windows only: HIP on Linux registers the read-only mapping, llama.cpp makes no copy there, and
    MATERIALIZE=0 is a no-op."""
    bad = []
    for cid, row, cell, argv, env in _launches(plan):
        if cell["group"] != "rocm-win" or env.get("LLAMA_MOE_CACHE_MATERIALIZE") != "0":
            continue
        experts = plan["facts"][cell["model"]]["expert_bytes"]
        avail = H._ram_avail_gb(cell["ram_gb"]) * GIB
        if experts + max(2 * GIB, experts // 16) + 4 * GIB <= avail:
            bad.append(
                f"{cid}: experts {experts / GIB:.1f} GiB, {avail / GIB:.1f} GiB available, copy skipped"
            )
    # Until #22966 merges main skips the copy; its prompt-cache cap flips this to a hard fail.
    if bad and not _planner_has("_rocm_copy_cache_cap"):
        pytest.xfail("needs the prompt-cache trim from #22966: " + bad[0])
    _report(bad, "skip the ROCm expert copy although trimming the prompt cache makes room")


def test_launch_sanity(plan):
    bad = []
    for cid, row, cell, argv, env in _launches(plan):
        ctx = _int(_flag(argv, "-c", "--ctx-size"))
        if ctx is None or ctx < MIN_CTX:
            bad.append(f"{cid}: context {ctx} < {MIN_CTX}")
        npar = _int(_flag(argv, "-np", "--parallel"), 1)
        if npar < 1:
            bad.append(f"{cid}: --parallel {npar}")
        b, ub = _int(_flag(argv, "-b", "--batch-size")), _int(_flag(argv, "-ub", "--ubatch-size"))
        if b is not None and ub is not None and ub > b:
            bad.append(f"{cid}: -ub {ub} > -b {b}")
        ctv = _flag(argv, "-ctv", "--cache-type-v")
        if _flag(argv, "-fa", "--flash-attn") == "off" and ctv not in (None, "f16", "bf16", "f32"):
            bad.append(f"{cid}: flash attention off with a {ctv} V cache")
        st = _flag(argv, "--spec-type")
        n_max = _int(_flag(argv, "--spec-draft-n-max"))
        if _spec_types(argv) and n_max is not None and n_max < 1:
            bad.append(f"{cid}: {st} with n_max {n_max}")
        if "--moe-cache-cpu-share" in argv and "--moe-cache-mib" not in argv:
            bad.append(f"{cid}: CPU share without an expert cache")
        ft = _int(_flag(argv, "--fit-target"))
        if ft is not None and (ft < 0 or (cell["vram_gb"] and ft >= cell["vram_gb"] * 1024 // 2)):
            bad.append(f"{cid}: --fit-target {ft} MiB on a {cell['vram_gb']} GB card")
        if (
            cell["group"].startswith("cpu")
            and _int(_flag(argv, "-ngl", "--n-gpu-layers", "--gpu-layers"), 0) > 0
        ):
            bad.append(f"{cid}: GPU layers on a CPU-only host")
    _report(bad, "with a contradictory or out-of-range launch")


def test_golden_launch_table(plan):
    if os.environ.get("LAUNCH_PLAN_FILTER") or os.environ.get("LAUNCH_PLAN_FULL") == "1":
        pytest.skip("the golden table covers the whole CI matrix only")
    got = H.golden_lines(plan["results"], plan["models_dir"])
    with open(H.GOLDEN) as f:
        want = [ln.rstrip("\n") for ln in f if ln.strip() and not ln.startswith("#")]
    if got == want:
        return
    diff = list(difflib.unified_diff(want, got, "golden.txt", "this tree", n = 0, lineterm = ""))
    changed = sum(1 for d in diff if d.startswith("+") and not d.startswith("+++"))
    pytest.fail(
        f"{changed} launch plans changed. If intended, regenerate with\n"
        "  python studio/backend/tests/_launch_plan_harness.py --regen\n"
        "and commit fixtures/launch_plan/golden.txt so the review shows which hardware moves.\n"
        + "\n".join(diff[:200])
    )
