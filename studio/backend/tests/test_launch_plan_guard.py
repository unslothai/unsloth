# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Invariants use argv and fixture facts, never Studio's helpers, so planner bugs cannot hide."""

from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import _launch_plan_harness as H  # noqa: E402

_PLAN_TIMEOUT = 900
# Let subprocess.run reap the shared plan build before xdist loses the worker.
pytestmark = [pytest.mark.xdist_group("launch_plan_guard"), pytest.mark.timeout(_PLAN_TIMEOUT + 30)]

GIB = 1 << 30
# Drafters needing recurrent rollback snapshots (llama.cpp need_n_rs_seq).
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
    H.needs_fork()
    root = tmp_path_factory.mktemp("launch_plan")
    out = root / "plan.json"
    # CPUs this process may run on (affinity / cpuset), not the host's count.
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 2
    jobs = str(max(2, min(8, cpus)))
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, "_launch_plan_harness.py"),
            "--release",
            "--out",
            str(out),
            "-j",
            jobs,
            "--root",
            str(root / "work"),
        ],
        capture_output = True,
        text = True,
        timeout = _PLAN_TIMEOUT,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    with open(out) as f:
        data = json.load(f)
    H.materialize(data["models_dir"])
    data["facts"] = {m: H.model_facts(data["models_dir"], m) for m in H.load_manifest()["models"]}
    return data


NGRAM_KNOBS = [
    *("--spec-ngram-mod-n-match", "24"),
    *("--spec-ngram-mod-n-min", "8"),
    *("--spec-ngram-mod-n-max", "8"),
]


def _flag(argv, *names):
    return H.flag(argv, *names)


def _int(v, default = None):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _spec_types(argv):
    st = _flag(argv, "--spec-type")
    return set(str(st).split(",")) - {"none"} if isinstance(st, str) else set()


def _launches(plan):
    for cid, row in sorted(plan["results"].items()):
        if row.get("argv"):
            yield cid, row, row["cell"], row["argv"], row.get("env_added") or {}


def _spilled(plan, cell):
    # A "-cpubuild" / "-static" build cannot use its card, so nothing spills.
    if not cell["vram_gb"] or cell["group"].count("-") > 1:
        return False
    return plan["facts"][cell["model"]]["weight_bytes"] > cell["vram_gb"] * GIB


def _report(bad, what):
    assert not bad, f"{len(bad)} cells {what}:\n" + "\n".join(bad[:40])


def test_qwen4_parks_only_two_slots_on_nvidia_linux(plan):
    parked = [
        (cid, cell["model"][:6], cell["group"], _int(_flag(argv, "--parallel", "-np")))
        for cid, _, cell, argv, _ in _launches(plan)
        if cell["model"].startswith(("qwen4_", "qwen38_flash_next"))
        and _int(_flag(argv, "--preempt-ram"))
    ]
    assert parked
    _report(
        [cid for cid, *where in parked if where != ["qwen4_", "cuda-linux", 2]],
        "park chats never measured",
    )


def test_every_cell_launches(plan):
    missing = [
        f"{cid}: {row.get('error')}"
        for cid, row in sorted(plan["results"].items())
        if not row.get("argv")
    ]
    _report(missing, "never reached llama-server")
    assert len(plan["results"]) == len(H.cells())


def test_each_library_mapped_at_most_once_per_load(plan):
    twice = [
        f"{cid}: {path} x{n}"
        for cid, row in sorted(plan["results"].items())
        for path, n in sorted((row.get("scan_maps") or {}).items())
        if n > 1
    ]
    _report(twice, "read a native library more than once")
    assert any(row.get("scan_maps") for row in plan["results"].values()), "no scan was counted"


def test_no_default_moe_cache_cpu_share(plan):
    """Opt-in (#22968) except on thin links; share 1 on PCIe 3 slowed decode (#22404, #22522)."""
    bad = []
    for cid, row, cell, argv, env in _launches(plan):
        if "--moe-cache-cpu-share" not in argv and "LLAMA_ARG_MOE_CACHE_CPU_SHARE" not in env:
            continue
        width = H.PROFILES[cell["profile"]].get("width", 16)
        thin_link = cell["gen"] == 3 or (cell["gen"] == 4 and width <= 8)
        if (
            _flag(argv, "--moe-cache-cpu-share") == "0.75"
            and "LLAMA_ARG_MOE_CACHE_CPU_SHARE" not in env
            and cell["group"] == "cuda-linux"
            and cell["vram_gb"] <= 10
            and thin_link
        ):
            continue
        bad.append(
            f"{cid}: share={_flag(argv, '--moe-cache-cpu-share')} {row['summary'] if 'summary' in row else ''}"
        )
    _report(bad, "default a MoE cache CPU share nobody asked for")


def test_spilled_mtp_depth_at_most_two(plan):
    """A spilled Qwen4 MTP 3 deep slows prose decode (#22765); depth 2 since #22859."""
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
    if os.environ.get("LAUNCH_PLAN_STRICT") == "1":
        return True
    with open(os.path.join(H.BACKEND, "core", "inference", "llama_cpp.py"), encoding = "utf-8") as f:
        return f"def {symbol}(" in f.read()


def test_rollback_drafter_micro_batch_above_keep_tail(plan, request):
    """Rollback drafters on recurrent targets need min(-b, -ub) > n_max + 1 (llama-batch.cpp; #22344)."""
    bad = []
    for cid, row, cell, argv, env in _launches(plan):
        st = ",".join(sorted(_spec_types(argv) & ROLLBACK_SPEC))
        if not st or not plan["facts"][cell["model"]]["recurrent"]:
            continue
        n_max = _int(_flag(argv, "--spec-draft-n-max"), LLAMA_DEFAULT_N_MAX)
        ub = _micro_batch(argv, env)
        if not ub > n_max + 1:
            bad.append(f"{cid}: micro-batch {ub} with {st} n_max {n_max} (needs > {n_max + 1})")
    if bad and not _planner_has("_rs_keep_tail_batch_floor"):
        pytest.xfail("needs the micro-batch floor from #22984: " + bad[0])
    _report(bad, "launch a recurrent rollback drafter with a micro-batch llama.cpp aborts on")


def test_rocm_expert_copy_kept_when_it_fits(plan):
    """MATERIALIZE=0 (#22718) only if experts do not fit beside the lookup table (#23388); Windows only."""
    bad = []
    for cid, row, cell, argv, env in _launches(plan):
        if cell["group"] != "rocm-win" or env.get("LLAMA_MOE_CACHE_MATERIALIZE") != "0":
            continue
        experts = plan["facts"][cell["model"]]["expert_bytes"]
        table = plan["facts"][cell["model"]].get("table_bytes", 0)
        prof = H.PROFILES[cell["profile"]]
        room = (
            prof.get("avail_mib", H.cell_avail_gb(cell) * 1024),
            *prof.get("commit_mib", ())[:1],
        )
        avail = min(room) * (GIB // 1024)
        if experts + max(2 * GIB, experts // 16) + table + 4 * GIB <= avail:
            bad.append(
                f"{cid}: experts {experts / GIB:.1f} GiB, {avail / GIB:.1f} GiB available, copy skipped"
            )
    if bad and not _planner_has("_rocm_copy_cache_cap"):
        pytest.xfail("needs the prompt-cache trim from #22966: " + bad[0])
    _report(bad, "skip the ROCm expert copy although trimming the prompt cache makes room")


def _loads_mapped(argv, env):
    """ "auto" does not count as mapped: it is none on an integrated GPU."""
    mode = _flag(argv, "--load-mode", "-lm")
    if not isinstance(mode, str):
        mode = env.get("LLAMA_ARG_LOAD_MODE")
    return str(mode or "auto").strip().lower() in ("mmap", "mmap+mlock")


def _unified_margin_problems(cid, cell, argv, env, ft):
    """An iGPU --fit-target must keep a quarter of the fitter's free-memory reading (#24607)."""
    if ft is None or _flag(argv, "--fit", "-fit") in ("off", "0"):
        return []
    prof = H.PROFILES[cell["profile"]]
    _vendor, _spec, _total, free = H.fake_gpu(cell)
    reading = free
    if prof.get("uma_cap_lib") and not _loads_mapped(argv, env):
        reading = min(free, prof.get("avail_mib", H.cell_avail_gb(cell) * 1024))
    budget = reading - ft
    out = []
    if ft < 0 or budget < reading // 4:
        out.append(
            f"{cid}: --fit-target {ft} MiB leaves {budget} MiB of the fitter's {reading} MiB reading"
        )
    commit = prof.get("commit_mib")
    if commit and budget > commit[0]:
        out.append(
            f"{cid}: --fit-target {ft} MiB lets the GPU take {budget} MiB of {commit[0]} MiB commit"
        )
    return out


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
        # llama.cpp keeps only the last --fit-target; an earlier pair is a planner leak.
        n_ft = sum(1 for a in argv if a in ("--fit-target", "-fitt"))
        if n_ft > 1:
            bad.append(f"{cid}: {n_ft} --fit-target pairs (llama.cpp uses only the last)")
        ft = _int(_flag(argv, "--fit-target"))
        if H.PROFILES[cell["profile"]].get("integrated"):
            bad.extend(_unified_margin_problems(cid, cell, argv, env, ft))
        elif ft is not None and (ft < 0 or (cell["vram_gb"] and ft >= cell["vram_gb"] * 1024 // 2)):
            bad.append(f"{cid}: --fit-target {ft} MiB on a {cell['vram_gb']} GB card")
        if (
            cell["group"].startswith("cpu")
            and _int(_flag(argv, "-ngl", "--n-gpu-layers", "--gpu-layers"), 0) > 0
        ):
            bad.append(f"{cid}: GPU layers on a CPU-only host")
    _report(bad, "with a contradictory or out-of-range launch")


def test_dropped_auto_drafter_launches_the_spec_off_plan(plan):
    res = plan["results"]
    cell = "cuda-linux|nemochonk_95b_a7b_q4kxl|v{:02d}|g4|r64|{}"
    auto, off = res[cell.format(16, "r142")], res[cell.format(16, "r142_off")]
    assert H.normalize(auto["argv"], plan["models_dir"]) == H.normalize(
        off["argv"], plan["models_dir"]
    )
    assert auto.get("env_added") == off.get("env_added")
    assert not _spec_types(auto["argv"]) and auto.get("spec_mtp_dropped_for_cache")
    assert auto.get("requested_spec_mode") == "auto"
    for vram, profile in ((16, "r142_keep"), (12, "r142"), (24, "r142")):
        kept = _spec_types(res[cell.format(vram, profile)]["argv"])
        assert any("mtp" in t for t in kept), (vram, profile, kept)


def test_short_chat_turns_on_strix_halo(plan):
    res = plan["results"]
    cell = "{}|{}|v100|g4|r128|gfx1151_torch_span{}"
    want = {
        cell.format("rocm-linux", "inkling2_mini_q4kxl", ""): "64",
        cell.format("rocm-linux", "qwen35_9b_q4kxl", ""): "64",
        cell.format("rocm-linux", "qwen38_27b_q4kxl", ""): "64",
        cell.format("rocm-linux", "qwen4_35b_a3b_q4kxl", ""): "64",
        cell.format("rocm-linux", "gemma4_26b_a4b_q4kxl", ""): None,
        cell.format("rocm-linux", "qwen38_27b_q4kxl", "_off"): None,
        cell.format("rocm-win", "qwen38_27b_q4kxl", ""): "64",
    }
    got = {c: (res[c].get("env_added") or {}).get("LLAMA_SERVER_CKPT_MIN_SPAN") for c in want}
    assert got == want
    on = cell.format("rocm-linux", "qwen38_27b_q4kxl", "")
    assert _flag(res[on]["argv"], "-c", "--ctx-size") == _flag(
        res[on + "_off"]["argv"], "-c", "--ctx-size"
    )


def test_hip_hc_prompt_fuse_without_rocm_torch(plan):
    res = plan["results"]
    want = {
        "rocm-linux|qwen4_35b_a3b_q4kxl|v32|g4|r64|r9700_hip": "1",
        "rocm-linux|qwen4_35b_a3b_q4kxl|v32|g4|r64|r9700_hip_torch": "1",
        "rocm-win|qwen4_35b_a3b_q4kxl|v32|g4|r64|r9700_hip": "1",
        "rocm-win|qwen4_35b_a3b_q4kxl|v32|g4|r64|r9700_hip_torch": "1",
        "rocm-win|qwen4_35b_a3b_q4kxl|v100|g4|r128|gfx1151_hip": "1",
        "rocm-win|qwen4_35b_a3b_q4kxl|v100|g4|r128|gfx1151_hip_off": None,
        "rocm-win|nemochonk_95b_a7b_q4kxl|v100|g4|r128|gfx1151_hip": None,
    }
    got = {cid: (res[cid].get("env_added") or {}).get("GGML_HIP_HC_PROMPT_FUSE") for cid in want}
    assert got == want
    grid = {
        cid for cid in want if "GGML_CUDA_MOE_REDUCE_COL_GRID" in (res[cid].get("env_added") or {})
    }
    assert grid == {"rocm-win|qwen4_35b_a3b_q4kxl|v100|g4|r128|gfx1151_hip"}
    for cid in res:
        if "gfx1151_hip" in cid:
            assert 0 < _int(_flag(res[cid]["argv"], "-c", "--ctx-size"), 0) <= 262144, cid


def test_rdna4_prompt_kernels_keep_the_context(plan):
    res = plan["results"]

    def ctx(cid):
        return _flag(res[cid]["argv"], "-c", "--ctx-size")

    def added(cid):
        return set(res[cid].get("env_added") or {})

    kernels = {
        "GGML_HIP_MOE_FFN_WMMA",
        "GGML_HIP_GDN_CHUNK16",
        "GGML_HIP_LI_WMMA",
        "GGML_HIP_MM_F32_WMMA",
        "GGML_HIP_HC_UPMIX",
        "GGML_HIP_FA_256_GROUP",
        "LLAMA_QSA_BIT_MASK",
        "LLAMA_QSA_COMPACT_INDEXER",
    }
    for group in ("rocm-linux", "rocm-win"):
        linux = group == "rocm-linux"
        cell = f"{group}|qwen4_35b_a3b_q4kxl|v32|g4|r64|"
        for name in ("r9700_hip", "r9700_hip_torch", "r9700_hip_igpu", "r9700_hip_mask"):
            old, new = cell + name, cell + name + "_pk"
            assert _flag(res[old]["argv"], "--ubatch-size") is None
            assert _flag(res[new]["argv"], "--ubatch-size") == ("2048" if linux else None)
            assert _flag(res[new]["argv"], "--spec-draft-n-ubatch") == ("512" if linux else None)
            assert ctx(new) == ctx(old)
            assert added(new) - added(old) == (kernels if linux else set())
        off = cell + "r9700_hip_pk_off"
        assert added(off) - {"UNSLOTH_HIP_PROMPT_KERNELS"} == added(cell + "r9700_hip")
        assert ctx(off) == ctx(cell + "r9700_hip")
        assert _flag(res[off]["argv"], "--ubatch-size") is None
        assert not kernels & added(f"{group}|qwen4_35b_a3b_q4kxl|v16|g4|r64|r9700_hip_torch_pk")
        gemma = added(f"{group}|gemma4_26b_a4b_q4kxl|v32|g4|r64|r9700_hip_pk")
        assert ("GGML_HIP_FA_512_GROUP" in gemma) == linux and not kernels & gemma
        assert ("LLAMA_SWA_KV_MAX" in gemma) == linux
        assert "LLAMA_SWA_KV_MAX" not in added(cell + "r9700_hip_pk")


def test_strix_halo_prompt_kernels_change_nothing_else(plan):
    res = plan["results"]
    kernels = {
        "GGML_HIP_PROMPT_GFX11",
        "GGML_HIP_MOE_FFN_WMMA",
        "GGML_HIP_GDN_CHUNK16",
        "GGML_HIP_LI_WMMA",
        "GGML_HIP_MM_F32_WMMA",
        "GGML_HIP_HC_UPMIX",
        "GGML_HIP_FA_256_GROUP",
    }

    def added(cid):
        return set(res[cid].get("env_added") or {})

    for group in ("rocm-linux", "rocm-win"):
        cell = f"{group}|qwen4_35b_a3b_q4kxl|v100|g4|r128|"
        for name in ("gfx1151_hip", "gfx1151_torch"):
            old, new = cell + name, cell + name + "_pk"
            on = name == "gfx1151_torch"
            assert added(new) - added(old) == (kernels if on else set()), new
            assert (
                H.summary(res[new], plan["models_dir"]).split(" env")[0]
                == (H.summary(res[old], plan["models_dir"]).split(" env")[0])
            )
    linux = "rocm-linux|qwen4_35b_a3b_q4kxl|v100|g4|r128|gfx1151_torch"
    assert added(linux + "_pk_off") - {"UNSLOTH_HIP_PROMPT_KERNELS"} == added(linux)
    assert not kernels & added("rocm-linux|gemma4_26b_a4b_q4kxl|v100|g4|r128|gfx1151_torch_pk")
    five = kernels - {"GGML_HIP_LI_WMMA", "GGML_HIP_HC_UPMIX"}
    for group in ("rocm-linux", "rocm-win"):
        old = f"{group}|qwen36_35b_a3b_q4kxl|v100|g4|r128|gfx1151_torch"
        assert added(old + "_pk") - added(old) == five
        assert (
            H.summary(res[old + "_pk"], plan["models_dir"]).split(" env")[0]
            == (H.summary(res[old], plan["models_dir"]).split(" env")[0])
        )
    linux = "rocm-linux|qwen36_35b_a3b_q4kxl|v100|g4|r128|gfx1151_torch"
    assert added(linux + "_pk_off") - {"UNSLOTH_HIP_PROMPT_KERNELS"} == added(linux)


@pytest.mark.parametrize(
    "args, want",
    [
        ([], "none"),
        (["--spec-type", "none"], "none"),
        (["--spec-default"], "ngram-mod:24/48/64+default"),
        (["--spec-default", "--spec-ngram-mod-n-max", "8"], "ngram-mod:24/48/8+default"),
        (["--spec-type", "ngram-mod"], "ngram-mod:-/-/-"),
        (["--spec-type", "ngram-mod", *NGRAM_KNOBS], "ngram-mod:24/8/8"),
        (
            ["--spec-type", "ngram-mod,draft-mtp", *NGRAM_KNOBS, "--spec-draft-n-max", "3"],
            "ngram-mod:24/8/8,mtp:3",
        ),
        (["--spec-type", "draft-dflash", "--model-draft", "d.gguf"], "dflash:dflt+md"),
    ],
)
def test_the_table_shows_every_drafter(args, want):
    assert H.spec_summary(["-m", "m.gguf", *args]) == want
    assert f" spec={want} " in H.summary({"argv": ["llama-server", "-m", "m.gguf", *args]})


def _draft_kind(argv):
    kind = str(_flag(argv, "--spec-type") or "")
    return kind.removeprefix("draft-") if kind.startswith("draft-") else None


TYPED = {
    "context": lambda argv: {"ctx": int(_flag(argv, "-c"))},
    "K/V type": lambda argv: {"kv": _flag(argv, "--cache-type-k") or "f16"},
    "micro-batch": lambda argv: {
        "n_ubatch": int(_flag(argv, "--ubatch-size") or LLAMA_DEFAULT_UBATCH)
    },
    "batch": lambda argv: {"n_batch": int(_flag(argv, "--batch-size") or LLAMA_DEFAULT_BATCH)},
    "slots": lambda argv: {"n_parallel": int(_flag(argv, "--parallel") or 1)},
    "drafter": lambda argv: (
        {"spec": _draft_kind(argv), "depth": _int(_flag(argv, "--spec-draft-n-max"))}
        if _draft_kind(argv)
        else TYPED["context"](argv)
    ),
}


def _lost_by_typing(auto, typed):
    """Lost settings; [] where the typed launch has more context or slots, or a drafter, cache or switch Auto's lacks."""
    (a, a_env), (t, t_env) = auto, typed
    has = lambda argv: (
        _int(_flag(argv, "-c"), 0),
        _int(_flag(argv, "--parallel"), 1),
        bool(_draft_kind(argv)),
        bool(_flag(argv, "--moe-cache-mib")),
    )
    if any(y > x for x, y in zip(has(a), has(t))) or set(t_env) - set(a_env):
        return []
    default = {
        "-c": None,
        "--parallel": "1",
        "--cache-type-k": "f16",
        "--ubatch-size": str(LLAMA_DEFAULT_UBATCH),
        "--batch-size": str(LLAMA_DEFAULT_BATCH),
        "--spec-type": "none",
        "--spec-draft-n-max": None,
        "--moe-cache-mib": None,
        "--fit-target": None,
        "--load-mode": None,
    }
    lost = [
        f"{name} {_flag(a, name)} -> {_flag(t, name)}"
        for name, unset in default.items()
        if (_flag(a, name) or unset) != (_flag(t, name) or unset)
    ]
    return lost + sorted(set(a_env) - set(t_env))


def test_autos_own_value_set_by_hand_keeps_autos_launch(plan, tmp_path_factory):
    every = os.environ.get("LAUNCH_PLAN_FULL") == "1"
    cells = [c for c in H.cells() if c["profile"] == "auto" and (every or "avail_gb" not in c)]
    others = [kind for kind in TYPED if kind != "context"]
    profiles, typed = {}, {}
    for i, cell in enumerate(cells):
        row = plan["results"].get(cell["id"]) or {}
        if not row.get("argv"):
            continue
        for kind in TYPED if every else (others[i // 2 % len(others)] if i % 2 else "context",):
            name = f"typed{len(profiles)}"
            profiles[name] = {**H.PROFILES["auto"], **TYPED[kind](row["argv"])}
            typed[cell["id"].rsplit("|", 1)[0] + "|" + name] = (cell["id"], kind)
    assert len(typed) > 500
    work = tmp_path_factory.mktemp("typed_values")
    got = H.plan_variants(work, [(list(typed), {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles)[0]
    bad = []
    for cid, (cell, kind) in typed.items():
        rows = (plan["results"][cell], got[cid][0])
        lost = _lost_by_typing(*((r["argv"], r.get("env_added") or {}) for r in rows))
        if lost:
            bad.append(f"{cell}: {kind} {profiles[cid.rsplit('|', 1)[1]]}: {', '.join(lost)}")
    _report(bad, "lose something when Auto's own value is set by hand")


def test_a_q8_0_step_for_the_windows_commit_limit_is_shown(plan):
    rows = [row for cid, row in plan["results"].items() if cid.endswith("|radeon_commit")]
    for row in rows:
        assert "524,288-token" in row["warning"] and "q8_0" in row["warning"]


def test_a_load_mapped_for_the_windows_commit_limit_is_shown(plan):
    rows = [row for cid, row in plan["results"].items() if cid.endswith("|commit_none")]
    for row in rows:
        assert row["warning"].count("so Unsloth loaded it with memory mapping instead") == 1
        assert "none" != dict(zip(row["argv"], row["argv"][1:])).get("--load-mode")


@pytest.mark.skipif(
    sys.platform == "darwin",
    reason = "33 of the plans depend on the Linux machine that made the table (ARM PCs, CUDA libraries)",
)
def test_golden_launch_table(plan):
    if os.environ.get("LAUNCH_PLAN_FILTER") or os.environ.get("LAUNCH_PLAN_FULL") == "1":
        pytest.skip("the golden table covers the whole CI matrix only")
    got = H.golden_lines(plan["results"], plan["models_dir"])
    with open(H.GOLDEN, encoding = "utf-8") as f:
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


@pytest.mark.skipif(
    sys.platform == "darwin",
    reason = "a plan here depends on the Linux machine that made the table (ARM PCs, CUDA libraries)",
)
def test_moe_pin_avail_experts_kill_switch_restores_previous_plans(tmp_path):
    H.needs_fork()
    path = os.path.join(H.FIXTURES, "golden_moe_pin_avail_off.txt")
    with open(path, encoding = "utf-8") as f:
        want = dict(
            ln.rstrip("\n").split("  ", 1) for ln in f if ln.strip() and not ln.startswith("#")
        )
    with open(H.GOLDEN, encoding = "utf-8") as f:
        golden = dict(
            ln.rstrip("\n").split("  ", 1) for ln in f if ln.strip() and not ln.startswith("#")
        )
    same = [cid for cid in want if golden.get(cid) == want[cid]]
    assert not same, (
        f"{len(same)} cells listed as moved do not differ in golden.txt:\n" + "\n".join(same[:20])
    )
    out = tmp_path / "plan.json"
    env = dict(
        os.environ,
        LAUNCH_PLAN_ENV = json.dumps(
            {"UNSLOTH_MOE_PIN_AVAIL_EXPERTS": "0", "UNSLOTH_STATES_FOR_EDITS": "0"}
        ),
        LAUNCH_PLAN_FILTER = "^(" + "|".join(re.escape(cid) for cid in want) + ")$",
    )
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 2
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(HERE, "_launch_plan_harness.py"),
            "--release",
            "--out",
            str(out),
            "-j",
            str(max(2, min(8, cpus))),
            "--root",
            str(tmp_path / "work"),
        ],
        capture_output = True,
        text = True,
        timeout = _PLAN_TIMEOUT,
        env = env,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    with open(out) as f:
        data = json.load(f)
    got = dict(ln.split("  ", 1) for ln in H.golden_lines(data["results"], data["models_dir"]))
    assert sorted(got) == sorted(want)
    bad = [
        f"{cid}\n  want {want[cid]}\n  got  {got[cid]}"
        for cid in sorted(want)
        if got[cid] != want[cid]
    ]
    assert not bad, f"{len(bad)} cells differ with the kill switch on:\n" + "\n".join(bad[:20])
