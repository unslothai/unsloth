#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""`diffusion_mini`: every Studio image / video family as a tiny random-weight copy x the lever matrix, base vs head.

What it catches (each a class of regression Studio shipped and fixed in Oct-Dec 2026, see
outputs/regression_history/REGRESSIONS.md): a lever that silently stops engaging (int8 / fp8 Linears left as
nn.Linear, compile or CUDA graphs not armed, a cache lever that never skips), output bytes moving where the PR did
not mean to (accuracy), a crash on one lever / family, recompiles or new graph captures on a repeated or a
new-prompt-length render (first-step regressions), the first-step / steady-step time RATIO, batching exactness
(one batched call vs the same rows rendered alone), and peak VRAM / host RSS growth.

One side (the switchboard `cmd`, that side's Studio python and source tree):

    python studio_regress/diffusion_mini.py --src TREE --out DIR [--tier cpu|gpu] [--families a,b] [--jobs N]

builds (or reuses) the tiny copies (dmini/tiny.py, configs only, cached and shared by both sides), then runs one
worker process per family (dmini/worker.py; cells from dmini/cells.py) and writes DIR/results.json + the per-family
jsonl and output arrays. Exit 0 when every family ran (cell errors are data, compared below), 2 when the harness
could not run (VOID).

Compare (external.py `compare = "diffusion_mini"`, or by hand):

    python studio_regress/diffusion_mini.py --compare BASE_DIR HEAD_DIR
    python studio_regress/diffusion_mini.py ab --base TREE --head TREE --out DIR [--tier ...]   # both sides here

Flags per (family, cell), head vs base on the same machine:
  ERROR        the cell / a render raised on head only (FAIL_BOTH when both raised)
  LEVER_LOST   something base engaged is gone on head: a speed_optims entry, the quant scheme, the offload policy,
               a denoiser module class (Int8Linear -> Linear), CUDA graph captures / replays, cache skips, a LoRA
  RECOMPILE    head compiles more dynamo graphs on the first render (recompiles inside one render), or compiles /
               captures anything on the repeat (r2), the new prompt length (r3) or a LoRA weight change (r4 / r5 / r7)
  GRAPH_MISS   more denoiser calls ran eager on a graphed load than on base (a branch / length never recorded)
  MEMORY       head's peak VRAM per render > base + max(5%, 16 MiB), or host peak RSS > base + max(10%, 256 MiB)
  BATCH        a batched row (rb) moved away from its solo render (r1 / r3) by more than base did, + 3 / 255
  NONDET       r1 != r2 on head (same prompt / seed twice) while base was deterministic
  NO_EFFECT    a lever's r1 is byte-identical to its reference cell (it did not run)
  STALE / LEAK / ZERO_LORA (head only): half-strength LoRA rendered r1's bytes / LoRA removed != never-LoRA /
               LoRA at weight 0 != no LoRA. LORA_REF_MOVED (advisory): LEAK / ZERO_LORA against head's default r1,
               but the LoRA-off / weight-0 render is byte-identical to base's default r1 (head's reference moved)
  FIRST_STEP   (advisory) first / steady step ratio on r1 / r3 grew past max(1.5x base, base + 0.5), first step
               > 20 ms slower; SLOWER (advisory) steady step > 1.15x base. Gating needs DMINI_TIMING_GATE=1 on a
               card nobody else uses: an L4 A/A with 3 families per card read tiny steady steps 1.4-3x apart.
  FIRST_WAIT   (b2b cell, head only) a warm request's submit -> first denoise call is more than DMINI_FIRST_WAIT_MS
               (250) over the cell's own median: a host-side wait landed inside a request (R78)
  IN_REQUEST   (b2b cell, head only) deferred work (diffusion_int8_cutlass_defer units) or a background full GC ran
               inside a request window (submit -> response sent), or started in a back-to-back gap (R78). Work that
               started in the client's idle gap and was still running when the next request arrived is IDLE_ARRIVAL
               (advisory: a running full GC cannot be preempted; FIRST_WAIT judges the wait); (race_req, head only) a CUDA graph capture, a
               dynamo / Triton compile or a deferred CUTLASS unit inside the mid-race or a post-race request (R80)
  RACE_WORK    (race_req, head only) Studio's idle batch race itself recorded a CUDA graph, compiled (dynamo) or queued
               a deferred CUTLASS unit, or it started right after a user render that captured / compiled (no clean
               render served its canvas): a request arriving then waits for it (R80, #20871). FIRST_WAIT
               there: the mid-race or first post-race request's submit -> first step is more than
               DMINI_FIRST_WAIT_MS over the cell's warm requests (min of post1 / post2, and u2 / u3 when run).
               RACE_JIT (advisory): a Triton JIT specialisation on the race thread
  BATCH        (race_live, head only) the owner's batch race promoted a size on bit-exact rows (rows_exact /
               quality_gate "bit-exact"), but live new-prompt rows at that size differ from their solo replays: the
               race measured something live traffic does not get (R81, #20992). RACE_ERROR: a race cell request raised
  OUTPUT       a render's bytes moved past the cell's tolerance (cells.py `tol`; GPU floor 3 / 255 since two
               processes of one tree differ by up to 3 levels there; CPU 0): DIVERGED, a reader decides
Verdict FAIL_HEAD on any blocking flag (MISSING_ON_HEAD / MISSING_CELL: a family / cell base ran and head did not),
VOID when no cell was compared or a family was compared on neither side (VOID_BUILD, every cell ERROR_BOTH),
DIVERGED on OUTPUT only, SAME otherwise. Budgets (dmini/budgets.json,
optional): absolute peak VRAM caps per family x tier, checked on head alone (BUDGET flag, FAIL_HEAD).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = Path(os.environ.get("WORKSPACE") or HERE.parent)
sys.path.insert(0, str(HERE.parent))

from studio_regress.dmini import cells as CELLS  # noqa: E402

# SLOWER / FIRST_STEP gate only with DMINI_TIMING_GATE=1 (one family at a time on a card nobody else uses, and
# confirmed by `ab --confirm-timing`): an A/A on a Colab L4 with 3 families per card read tiny-model steady steps
# 1.4-3x apart, so by default they are advisory (reported, never FAIL_HEAD).
TIMING_GATE = os.environ.get("DMINI_TIMING_GATE", "0") == "1"
BLOCKING = ("NO_EFFECT", "ERROR", "LEVER_LOST", "RECOMPILE", "GRAPH_MISS", "MEMORY", "BATCH", "NONDET", "BUDGET",
            "STALE", "LEAK", "WARM_COMPILE", "FLAT", "LORA_DROPPED", "ZERO_LORA", "FIRST_WAIT", "IN_REQUEST", "B2B_ERROR",
            "RACE_WORK", "RACE_ERROR", "MISSING_ON_HEAD", "MISSING_CELL")
DEFAULT_PY = WS / "temp" / "diffusion_bench" / "venvs" / "studio-py3.12-9fde893c94" / "bin" / "python"
WORKER = HERE / "dmini" / "worker.py"
MIN_STEPS = int(os.environ.get("DMINI_MIN_STEPS", "4"))
# A batched row's own run-to-run wobble on a GPU (cuBLAS picks per process; L4 A/A: up to 5 / 255 on Lumina-2):
# BATCH flags a row that moved away from its solo render by more than this beyond base's distance.
BATCH_TOL = int(os.environ.get("DMINI_BATCH_TOL", "3"))
GPU_TOL = int(os.environ.get("DMINI_GPU_TOL", "3"))
# rb rows are judged by BATCH (row vs solo inside one side), not by bytes vs base
OUTPUT_SKIP = ("rb",)
# DMINI_TIMING=0: correctness-only host (a shared local B200): no SLOWER / FIRST_STEP verdicts
TIMING = os.environ.get("DMINI_TIMING", "1") != "0"
if os.environ.get("DMINI_TIMING_GATE", "0") == "1":
    BLOCKING = BLOCKING + ("FIRST_STEP", "SLOWER")
# b2b cell (R78): a warm request whose submit -> first step is more than this many ms over the cell's own median of
# warm requests waited on host-side work. Fixed ms, not a ratio: the stalls it guards are fixed waits (a 0.3 s x 4
# drained check, a 0.1-0.4 s full GC), and tiny steady values make any ratio wobble.
FIRST_WAIT_MS = float(os.environ.get("DMINI_FIRST_WAIT_MS", "250"))
FALLBACK_KEY = __import__("re").compile(r"stock|fallback|eager|refus|declin|skip|miss|unfused", __import__("re").I)


def log(*a):
    print("[diffusion_mini]", *a, flush = True)


# ---------------------------------------------------------------- one side

def host_caps(python: str, env: dict) -> dict:
    code = ("import json,torch;c=torch.cuda.is_available();n=torch.cuda.device_count() if c else 0;"
            "cap=torch.cuda.get_device_capability(0) if c else (0,0);"
            "rocm=bool(getattr(torch.version,'hip',None));"
            "name=torch.cuda.get_device_name(0) if c else 'cpu';"
            "print(json.dumps({'cuda':c,'n':n,'cap':list(cap),'rocm':rocm,'name':name,"
            "'bf16':c and (rocm or cap>=(8,0)),'fp8':c and not rocm and cap>=(8,9),'2gpu':n>=2,"
            "'torch':torch.__version__}))")
    r = subprocess.run([python, "-c", code], capture_output = True, text = True, env = env, timeout = 300)
    if r.returncode != 0:
        raise RuntimeError(f"capability probe failed: {r.stderr[-800:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def family_list(only: str, tier: str) -> list:
    from studio_regress.dmini import families  # noqa: F401
    from studio_regress.dmini.tiny import FAMILIES
    names = [n for n in only.split(",") if n] if only else list(FAMILIES)
    out = []
    for n in names:
        f = FAMILIES.get(n)
        if f is None:
            raise SystemExit(f"unknown family {n}; known: {', '.join(FAMILIES)}")
        if tier == "cpu" and (f.needs_gpu or f.tier == "gpu"):
            continue
        out.append(f)
    return out


def ensure_tiny(fams, python: str, src: str, env: dict) -> dict:
    """Build every tiny copy + its LoRA (cached, shared by both sides) with the given python; {name: dir}."""
    names = ",".join(f.name for f in fams)
    # The harness root (this file's repo / workspace) first: a $WORKSPACE with its own older studio_regress (no dmini)
    # must not shadow the harness that is running; $WORKSPACE after it, for anything only the workspace has.
    code = (f"import sys,json;sys.path.insert(0,{str(WS)!r});sys.path.insert(0,{str(HERE.parent)!r});"
            "from studio_regress.dmini import tiny, families, lora;out={};"
            f"names={names!r}.split(',');src={src!r};"
            "\nfor n in names:\n"
            "    try:\n"
            "        d=tiny.build(n,src_tree=src)\n"
            "        try:\n"
            "            lora.make(d)\n"
            "        except Exception as e:\n"
            "            print('lora',n,type(e).__name__,e,file=sys.stderr)\n"
            "        out[n]=str(d)\n"
            "    except Exception as e:\n"
            "        out[n]='ERROR '+type(e).__name__+': '+str(e)[:400]\n"
            "print('DMINI_TINY '+json.dumps(out))")
    r = subprocess.run([python, "-c", code], capture_output = True, text = True, env = {**env, "CUDA_VISIBLE_DEVICES": ""},
                       timeout = 3600, cwd = str(Path(src) / "studio" / "backend"))
    for line in r.stdout.splitlines():
        if line.startswith("DMINI_TINY "):
            return json.loads(line[len("DMINI_TINY "):])
    raise RuntimeError(f"tiny build failed (rc {r.returncode}): {r.stderr[-1500:]}")


def worker_env(base: dict, out: Path, tier: str, threads: int) -> dict:
    env = dict(base)
    env.update(OMP_NUM_THREADS = str(threads), MKL_NUM_THREADS = str(threads), HF_HUB_OFFLINE = "1",
               TOKENIZERS_PARALLELISM = "false", PYTHONDONTWRITEBYTECODE = "1",
               UNSLOTH_STUDIO_HOME = str(out / "home"))
    if tier == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("PYTHONPATH", None)
    return env


def run_family(f, tiny_dir: str, src: str, out: Path, python: str, tier: str, caps: dict, env: dict,
               timeout: int = 1800, only_cells: str = "") -> dict:
    cells = CELLS.cells_for(tier, f.name, caps, extended = bool(only_cells))
    if only_cells:
        keep = set(only_cells.split(","))
        cells = [c for c in cells if c["id"] in keep]
    for c in cells:
        why = f.skip.get(c["id"]) or (f.skip.get("gpu:*") if tier != "cpu" else None)
        if why and not c.get("skip"):
            c["skip"] = "family: " + why
        if f.max_steps:
            g = dict(c.get("gen") or {})
            if int(g.get("steps") or 0) > f.max_steps:
                g["steps"] = f.max_steps
                c["gen"] = g
    run = [c for c in cells if not c.get("skip")]
    if f.env:   # family env (e.g. MiniMax-H3's dense pick on a CPU-only torch); a cell's own env wins
        run = [{**c, "env": {**f.env, **(c.get("env") or {})}} for c in run]
    # >= 4 steps: the first-step / steady ratio needs a steady median of 3 (a family may pin more, never fewer)
    spec = {"gen": {**f.gen, "steps": max(int(f.gen.get("steps") or 4), MIN_STEPS)}, "load": f.load, "cells": run}
    out.mkdir(parents = True, exist_ok = True)
    (out / f"{f.name}.cells.json").write_text(json.dumps(spec, indent = 1))
    (out / f"{f.name}.jsonl").unlink(missing_ok = True)
    cmd = [python, str(WORKER), "--src", str(Path(src).resolve()), "--family", f.name, "--kind", f.kind,
           "--tiny", tiny_dir, "--cells", str(out / f"{f.name}.cells.json"), "--out", str(out),
           "--device", "cpu" if tier == "cpu" else "auto"]
    t0 = time.time()
    with open(out / f"{f.name}.log", "w") as fh:
        try:
            rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, timeout = timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    recs = [json.loads(x) for x in (out / f"{f.name}.jsonl").read_text().splitlines()] \
        if (out / f"{f.name}.jsonl").exists() else []
    return {"family": f.name, "kind": f.kind, "rc": rc, "s": round(time.time() - t0, 1), "cells": recs,
            "skipped": [{"id": c["id"], "why": c["skip"]} for c in cells if c.get("skip")]}


def run_side(src, out, python = None, tier = "cpu", families = "", jobs = 4, threads = 4, log = log,
             only_cells = "") -> int:
    out = Path(out).resolve()
    out.mkdir(parents = True, exist_ok = True)
    python = str(python or os.environ.get("DMINI_PYTHON") or (DEFAULT_PY if DEFAULT_PY.exists() else sys.executable))
    # One builder for both sides keeps the tiny bytes identical; by default the side's own python (same install
    # pins on both sides = same digest = same files; a diffusers pin bump builds its own copy, on purpose).
    builder = str(os.environ.get("DMINI_BUILDER_PYTHON") or python)
    if not (Path(src) / "studio" / "backend").is_dir():
        log(f"no studio/backend under {src}")
        return 2
    base_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    if tier == "cpu":
        base_env["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.time()
    try:
        caps = host_caps(python, base_env)
        fams = family_list(families, tier)
        tiny = ensure_tiny(fams, builder, str(Path(src).resolve()), base_env)
    except Exception as e:  # noqa: BLE001
        log(f"setup failed: {type(e).__name__}: {e}")
        (out / "results.json").write_text(json.dumps({"error": str(e)[:2000]}))
        return 2
    log(f"tier {tier}, {len(fams)} families, caps {caps}, setup {time.time() - t0:.0f} s")
    env = worker_env(base_env, out, tier, threads)
    results = []
    with cf.ThreadPoolExecutor(max_workers = max(1, jobs)) as ex:
        futs = {}
        for f in fams:
            if str(tiny.get(f.name, "")).startswith("ERROR") or not tiny.get(f.name):
                results.append({"family": f.name, "kind": f.kind, "rc": None, "cells": [],
                                "build_error": tiny.get(f.name)})
                continue
            futs[ex.submit(run_family, f, tiny[f.name], src, out, python, tier, caps, env, 1800, only_cells)] = f.name
        for fu in cf.as_completed(futs):
            r = fu.result()
            bad = [c["cell"] for c in r["cells"] if c.get("error")]
            log(f"{r['family']}: rc {r['rc']}, {len(r['cells'])} cells, {r['s']} s"
                + (f", errors in {bad}" if bad else ""))
            results.append(r)
    results.sort(key = lambda r: r["family"])
    doc = {"tier": tier, "caps": caps, "src": str(src), "python": python, "s": round(time.time() - t0, 1),
           "families": results, "absolute": absolute_checks(results, tier)}
    (out / "results.json").write_text(json.dumps(doc, indent = 1))
    crashed = [r["family"] for r in results if r.get("rc") not in (0,)]
    log(f"done in {doc['s']} s; absolute findings: {len(doc['absolute'])}; worker crashes: {crashed or 'none'}")
    return 0


# ---------------------------------------------------------------- checks

def b2b_findings(cell) -> list:
    """FIRST_WAIT / IN_REQUEST for one b2b cell (worker.py ``b2b``): flags of ONE side."""
    b = cell.get("b2b") or {}
    reqs = b.get("requests") or []
    out = []
    steady = b.get("steady_ms")
    for r in reqs:
        if r.get("error"):
            out.append(("B2B_ERROR", f"{r['tag']}: {r['error'][:300]}"))
        elif r.get("first_step_ms") is None:
            out.append(("B2B_ERROR", f"{r['tag']}: no denoiser call seen"))
    autos = [e for e in b.get("events") or [] if e.get("kind") == "gc_auto"]
    for r in reqs[1:]:   # the cold request pays load-time work by design
        v = r.get("first_step_ms")
        if steady is not None and v is not None and v > steady + FIRST_WAIT_MS:
            # Python's own allocation-triggered gen-2 collection (0.3-0.4 s on a GPU process heap) lands anywhere
            # on either tree: reported, never blocking. Studio's scheduled work is what IN_REQUEST / FIRST_WAIT judge.
            auto = [e for e in autos if e["t0"] < r["t0"] + v and e["t1"] > r["t0"]]
            if auto:
                out.append(("AUTO_GC", f"{r['tag']}: submit -> first step {v:.0f} ms (median {steady:.0f} ms) "
                                       f"includes an automatic gen-2 GC of {auto[0]['t1'] - auto[0]['t0']:.0f} ms"))
                continue
            out.append(("FIRST_WAIT", f"{r['tag']} (gap before {r.get('gap_before_s')} s): submit -> first step "
                                      f"{v:.0f} ms, cell median {steady:.0f} ms, bound +{FIRST_WAIT_MS:.0f} ms"))
    for e in b.get("events") or []:
        if e.get("kind") == "deferred" or (e.get("kind") == "gc" and not e.get("request_thread")):
            what = e.get("what") or e.get("caller")
            hit, idle = [], []
            for i, r in enumerate(reqs):
                if not (e["t0"] < r["t1"] and e["t1"] > r["t0"]):
                    continue
                # Started while the client was idle (after the previous response, inside the gap the client paused
                # before this request) and still running when this request arrived: Studio only defers the start of
                # idle work, a running full GC / unit cannot be preempted. Its length is host load (0.35-0.95 s on a
                # loaded CPU host), so this is reported, never blocking; FIRST_WAIT still judges the wait it caused.
                # Work that started inside a request window or in a back-to-back gap (no client pause) is IN_REQUEST.
                prev_t1 = reqs[i - 1]["t1"] if i else None
                if (r.get("gap_before_s") or 0) > 0 and prev_t1 is not None and prev_t1 <= e["t0"] < r["t0"]:
                    idle.append((r["tag"], e["t0"] - prev_t1, e["t1"] - r["t0"]))
                else:
                    hit.append(r["tag"])
            if hit:
                out.append(("IN_REQUEST", f"{e['kind']} ({what}, thread {e.get('thread')}, "
                                          f"{e['t1'] - e['t0']:.0f} ms) inside request {','.join(hit)}",
                            f"{e['kind']}:{what}"))
            for tag, after, overlap in idle:
                out.append(("IDLE_ARRIVAL", f"{e['kind']} ({what}, {e['t1'] - e['t0']:.0f} ms) started "
                                            f"{after:.0f} ms into the idle gap before {tag} and ran {overlap:.0f} ms "
                                            f"past its arrival", f"{e['kind']}:{what}"))
    if b and str(b.get("inject", "")).startswith("unavailable"):
        out.append(("B2B_PARTIAL", f"deferred-check injection {b['inject']}"))
    return out



def race_findings(cell) -> list:
    """Flags of ONE side for a batch race cell (worker.py ``race_req`` / ``race_live``): (flag, detail, sig)."""
    r = cell.get("race") or {}
    out = []
    if "requests" in r:   # race_req (R80)
        reqs = r.get("requests") or []
        for q in reqs:
            if q.get("error"):
                out.append(("RACE_ERROR", f"{q['tag']}: {q['error'][:300]}", f"error:{q['tag']}"))
            elif q.get("first_step_ms") is None:
                out.append(("RACE_ERROR", f"{q['tag']}: no denoiser call seen", f"error:{q['tag']}"))
        steady = r.get("steady_ms")
        for q in reqs:
            v = q.get("first_step_ms")
            if q["tag"] in ("mid", "post1") and steady is not None and v is not None and v > steady + FIRST_WAIT_MS:
                out.append(("FIRST_WAIT", f"{q['tag']} (race running at submit: {r.get('race_running_at_mid')}): "
                                          f"submit -> first step {v:.0f} ms, warm requests {steady:.0f} ms, "
                                          f"bound +{FIRST_WAIT_MS:.0f} ms", f"wait:{q['tag']}"))
        ev = r.get("events") or []
        # The served-canvas rule (#20871's fix): the race may start only after a user render at its canvas that
        # recorded no CUDA graph and compiled nothing; otherwise its own first render is the one that records.
        users = [q for q in reqs if str(q.get("tag", "")).startswith("u") and q.get("t0") is not None]
        if r.get("race_running_at_mid") and users:
            last = users[-1]
            dirty = sorted({e["kind"] for e in ev if e["kind"] in ("capture", "compile") and not e.get("racing")
                            and last["t0"] <= e["t"] <= last["t1"]})
            if dirty:
                out.append(("RACE_WORK", f"the idle race started right after {last['tag']}, a render that ran "
                                         f"{'/'.join(dirty)}: no clean render served its canvas, so its first render "
                                         f"records the canvas inside the slot", "race:early_start"))
        racing = {}
        for e in ev:
            if e.get("racing"):
                racing[e["kind"]] = racing.get(e["kind"], 0) + 1
        for kind, n in sorted(racing.items()):
            # A Triton JIT specialisation for a new batch shape (a fused RoPE kernel, ms on a tiny copy) is reported,
            # not blocking: the #20871 fix keeps it (L4 klein max, fixed tree: 1 racing JIT, as on the regressed one).
            # Graph captures, dynamo compiles and deferred CUTLASS units are what made a request wait 12.6 s.
            out.append(("RACE_JIT" if kind == "triton_compile" else "RACE_WORK",
                        f"the idle batch race thread ran {n} x {kind} (a request arriving then waits for it)",
                        f"race:{kind}"))
        for q in reqs:
            if q["tag"] not in ("mid", "post1", "post2") or q.get("t0") is None:
                continue
            inside = [e for e in ev if q["t0"] <= e["t"] <= q["t1"]]
            kinds = sorted({e["kind"] for e in inside})
            for kind in kinds:
                n = sum(e["kind"] == kind for e in inside)
                nr = sum(e["kind"] == kind and e.get("racing") for e in inside)
                out.append(("IN_REQUEST", f"{n} x {kind} inside request {q['tag']} ({nr} by the race thread)",
                            f"{kind}:{q['tag']}"))
    elif "live" in r:   # race_live (R81)
        v = r.get("verdict") or {}
        serves = v.get("serves") if "serves" in v else v.get("promoted")
        exact = v.get("rows_exact") is True or v.get("quality_gate") == "bit-exact"
        for p in r.get("live") or []:
            if p.get("error"):
                out.append(("RACE_ERROR", f"live batch {p.get('prompts')}: {p['error'][:300]}", "error:live"))
        diffs = [d for p in r.get("live") or [] for d in p.get("max_abs") or [] if d is not None]
        if serves and exact and diffs and max(diffs) > 0:
            out.append(("BATCH", f"race promoted batch {r.get('size')} as bit-exact ({json.dumps(v)[:200]}), live "
                                 f"new-prompt rows differ from their solo replays by up to {max(diffs)} / 255 "
                                 f"(policy {json.dumps(r.get('policy'))[:120]})", "race_live"))
        # The mechanism, whatever the card's numerics (a tiny copy's batched encode can equal its solo encode, so the
        # bytes alone may not show it): the race raced batched calls, yet never ran a multi-row text-encoder call
        # (its rows came from solo-cached embeddings), while a live new-prompt batch does run one.
        te = r.get("te_rows") or {}
        keys = r.get("te_keys") or {}
        multi = lambda ph: sum(1 for n in te.get(ph) or [] if isinstance(n, int) and n >= 2)   # noqa: E731
        raced = r.get("race") == "ran" and v and not v.get("skipped") and not v.get("failed")
        race_calls = [k for k in keys.get("race") or [] if k is not None]
        if race_calls:
            # The prompts the race encoded alone (its solo arm) must also be encoded as rows of a batch (its batched
            # arm), as a live batch's prompts are. Multi-row calls of other prompts (held-out quality pairs,
            # neighbours) do not count.
            solo = {k for c in race_calls if len(c) == 1 for k in c}
            batched = {k for c in race_calls if len(c) >= 2 for k in c}
            cached = bool(solo) and not (solo & batched)
        else:   # a run without row keys: whole-call counts
            cached = not multi("race")
        if raced and multi("live") and cached:
            out.append(("BATCH", f"the race's batched arm never encoded its own prompts as rows of a batch "
                                 f"({len(te.get('race') or [])} encoder calls, rows {sorted(set(te.get('race') or []), key = str)}): "
                                 f"its rows came from solo-cached embeddings, while a live new-prompt batch encodes its "
                                 f"rows together ({multi('live')} multi-row calls); verdict {json.dumps(v)[:160]}",
                        "race_live:cached_rows"))
    return out


def _renders(cell) -> dict:
    return {r["tag"]: r for r in cell.get("renders") or []}


def _arr(side_dir: Path, family: str, cell: str, fname: str):
    import numpy as np
    p = side_dir / family / cell / fname
    return np.load(p) if p.exists() else None


def _maxdiff(a, b):
    import numpy as np
    if a is None or b is None or a.shape != b.shape:
        return None
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())


def no_effect(fr, tier) -> dict:
    """{cell id: reference cell} for levers whose r1 output is byte-identical to their reference cell's r1."""
    spec = {c["id"]: c for c in (CELLS.CPU_CELLS if tier == "cpu" else CELLS.GPU_CELLS)}
    by = {c["cell"]: c for c in fr.get("cells") or []}
    out = {}
    for cid, c in by.items():
        ref = (spec.get(cid) or {}).get("changes_vs")
        if not ref or ref not in by or c.get("error") or by[ref].get("error"):
            continue
        a, b = _renders(c).get("r1") or {}, _renders(by[ref]).get("r1") or {}
        if a.get("sha") and a.get("sha") == b.get("sha"):
            out[cid] = ref
    return out


def absolute_checks(results, tier = "cpu") -> list:
    """Findings on ONE side: nondeterminism, flat outputs, a repeat render that compiles / captures."""
    out = []
    for fr in results:
        for cid, ref in no_effect(fr, tier).items():
            out.append({"key": f"{fr['family']}/{cid}", "flag": "NO_EFFECT",
                        "detail": f"r1 output identical to the {ref} cell: the lever did not run"})
        for c in fr.get("cells") or []:
            rr = _renders(c)
            r1, r2 = rr.get("r1"), rr.get("r2")
            key = f"{fr['family']}/{c['cell']}"
            if c.get("error"):
                out.append({"key": key, "flag": "ERROR", "detail": c["error"][:300]})
                continue
            for flag, detail, *sig in b2b_findings(c) + race_findings(c):
                out.append({"key": key, "flag": flag, "detail": detail, "sig": sig[0] if sig else ""})
            for r in rr.values():
                if r.get("error") and r["tag"] in ("r4", "r5", "r7") and "LoraReloadRequired" in r["error"]:
                    continue   # a build that merges adapters at load refuses a per-request change by design
                if r.get("error"):
                    out.append({"key": f"{key}/{r['tag']}", "flag": "ERROR", "detail": r["error"][:300]})
                elif any(s < 2.0 for s in r.get("std") or []):
                    out.append({"key": f"{key}/{r['tag']}", "flag": "FLAT", "detail": f"std {r.get('std')}"})
            r4, r5 = rr.get("r4"), rr.get("r5")
            if r1 and r4 and r4.get("sha") and r4.get("sha") == r1.get("sha"):
                out.append({"key": key, "flag": "STALE", "detail": "LoRA at half strength rendered r1's bytes"})
            ref = _renders(next((x for x in fr.get("cells") or [] if x.get("cell") == "default"), {})).get("r1")
            if r5 and ref and r5.get("sha") and ref.get("sha") and r5.get("sha") != ref.get("sha"):
                out.append({"key": key, "flag": "LEAK", "detail": "LoRA off after LoRA on differs from the default cell's r1"})
            r7 = rr.get("r7")
            if r7 and ref and r7.get("sha") and ref.get("sha") and r7.get("sha") != ref.get("sha"):
                out.append({"key": key, "flag": "ZERO_LORA", "detail": "the LoRA at weight 0 differs from no LoRA"})
            if r1 and r2 and r1.get("sha") and r1.get("sha") != r2.get("sha"):
                out.append({"key": key, "flag": "NONDET", "detail": f"r1 {r1.get('sha')} != r2 {r2.get('sha')}"})
            if r2 and not r2.get("error"):
                # Dynamo only: offload tiers record their step graphs on render 2 by design (after an eager measure),
                # so graph captures are judged head vs base (RECOMPILE), not here.
                d = r2.get("dynamo") or {}
                n = (d.get("unique_graphs") or 0) + (d.get("recompiles") or 0)
                if n:
                    out.append({"key": key, "flag": "WARM_COMPILE", "detail": f"repeat render compiled: dynamo {d}"})
    return out


def _speed_set(c) -> set:
    e = c.get("engaged") or {}
    v = e.get("speed_optims") or []
    return set(v) if isinstance(v, list) else set()


def _engagement(c) -> dict:
    """The comparable 'what engaged' view of a cell."""
    e = c.get("engaged") or {}
    cen = c.get("census") or {}
    rr = _renders(c)
    graphs = {"captures": sum((r.get("graphs") or {}).get("captures") or 0 for r in rr.values()),
              "replays": sum((r.get("graphs") or {}).get("replays") or 0 for r in rr.values())}
    loras = [(r.get("meta") or {}).get("active_loras") for r in rr.values()]
    return {"speed_optims": sorted(_speed_set(c)),
            "steps_engaged": _resolved_steps(e.get("resolved")),
            "lora_fuse": _lora_fuse(e.get("lora_fuse")),
            "offload_policy": e.get("offload_policy"),
            "transformer_quant": e.get("transformer_quant"),
            "attention_backend": e.get("attention_backend"),
            "device": e.get("device"), "dtype": e.get("dtype"),
            "census": {k: v for k, v in cen.items() if not k.startswith("_")},
            "compiled": cen.get("_compiled"),
            "graphs_used": graphs["captures"] + graphs["replays"] > 0,
            "lora_active": any(bool(x) for x in loras),
            "counters": {k: {kk: vv for kk, vv in v.items() if vv} for k, v in (c.get("counters") or {}).items()},
            "cache_skips": _cache_skips(c),
            "cfg_batch": _cfg_mode(e.get("cfg_batch"))}


def _resolved_steps(resolved) -> list:
    """Studio's own per-step record of the speed layer (resolved.<key>.steps: patch / lever, engaged or
    declined): the engaged ones, so a patch that quietly stops engaging is named."""
    out = []
    if isinstance(resolved, dict):
        for key, v in resolved.items():
            for st in (v.get("steps") or []) if isinstance(v, dict) else []:
                if isinstance(st, dict) and st.get("status") == "engaged":
                    out.append(f"{key}:{st.get('step')}")
    return sorted(out)


def _lora_fuse(v):
    if isinstance(v, dict):
        return v.get("state") or v.get("value") or json.dumps(v, sort_keys = True)[:80]
    return v


def _cfg_mode(v):
    if isinstance(v, dict):
        return v.get("mode") if not v.get("disabled_reason") else f"off:{str(v.get('disabled_reason'))[:60]}"
    return v


def _cache_skips(c):
    n = None
    for r in c.get("renders") or []:
        fb = ((r.get("render_engagement") or {}).get("fbcache") or {}) if isinstance(r.get("render_engagement"), dict) else {}
        if isinstance(fb, dict) and isinstance(fb.get("skipped"), (int, float)):
            n = (n or 0) + fb["skipped"]
    if n is not None:
        return n
    s = c.get("cache_stats")
    if isinstance(s, dict):
        for k in ("skipped", "skips", "cached_steps", "hits"):
            if isinstance(s.get(k), (int, float)):
                return s[k]
    return None


def _ratio(r):
    st = r.get("step_s") or []
    if len(st) < 3:
        return None, None
    steady = statistics.median(st[1:])
    return (st[0] / steady if steady > 0 else None), steady


def compare_cell(family, cid, b, h, bdir, hdir, tier, tol) -> list:
    flags = []

    def flag(kind, detail):
        flags.append({"family": family, "cell": cid, "flag": kind, "detail": detail})

    if h.get("error") or b.get("error"):
        if h.get("error") and not b.get("error"):
            flag("ERROR", f"head: {h['error'][:300]}")
        elif h.get("error"):
            flag("ERROR_BOTH", f"head: {h['error'][:200]} | base: {b['error'][:200]}")
        else:
            flag("FIXED", f"base: {b['error'][:300]}")
        return flags
    br, hr = _renders(b), _renders(h)
    for tag in hr:
        if hr[tag].get("error") and not (br.get(tag) or {}).get("error"):
            flag("ERROR", f"{tag}: {hr[tag]['error'][:300]}")
    for tag, b_ in br.items():
        h_ = hr.get(tag)
        if tag != "rb" and h_ is not None and not b_.get("error") and not h_.get("error") \
                and len(h_.get("files") or []) < len(b_.get("files") or []):
            flag("ERROR", f"{tag}: head returned {len(h_.get('files') or [])} output(s), base {len(b_['files'])}")
    # every render raised on one side or the other: nothing was compared, so the family must not read as SAME
    if br and hr and not any(t in br and not hr[t].get("error") and not br[t].get("error") for t in hr):
        if flags:
            return flags
        t0 = next(iter(hr))
        flag("ERROR_BOTH", f"no render succeeded on both sides; {t0} head: {str(hr[t0].get('error'))[:200]} | "
                           f"base: {str((br.get(t0) or {}).get('error'))[:200]}")
        return flags
    # engagement
    be, he = _engagement(b), _engagement(h)
    lost = sorted(set(be["speed_optims"]) - set(he["speed_optims"]))
    if lost:
        flag("LEVER_LOST", f"speed_optims lost {lost}")
    gained = sorted(set(he["speed_optims"]) - set(be["speed_optims"]))
    if gained:
        flag("LEVER_GAINED", f"speed_optims gained {gained}")
    lost_steps = sorted(set(be["steps_engaged"]) - set(he["steps_engaged"]))
    if lost_steps:
        flag("LEVER_LOST", f"speed-layer steps no longer engaged: {lost_steps[:8]}")
    new_steps = sorted(set(he["steps_engaged"]) - set(be["steps_engaged"]))
    if new_steps:
        flag("LEVER_GAINED", f"speed-layer steps newly engaged: {new_steps[:8]}")
    if be["lora_fuse"] != he["lora_fuse"] and (be["lora_fuse"] or he["lora_fuse"]):
        flag("LEVER_CHANGED", f"LoRA fuse state: {be['lora_fuse']} -> {he['lora_fuse']}")
    for k in ("transformer_quant", "offload_policy", "attention_backend", "dtype", "device", "compiled"):
        if be[k] != he[k]:
            flag("LEVER_LOST" if be[k] and not he[k] else "LEVER_CHANGED", f"{k}: {be[k]} -> {he[k]}")
    if be["census"] != he["census"]:
        gone = {k: v for k, v in be["census"].items() if he["census"].get(k, 0) < v}
        new = {k: v for k, v in he["census"].items() if be["census"].get(k, 0) < v}
        flag("LEVER_LOST" if gone else "LEVER_CHANGED", f"denoiser modules: base-only {gone}, head-only {new}")
    if be["graphs_used"] and not he["graphs_used"]:
        flag("LEVER_LOST", "CUDA graphs captured / replayed on base, none on head")
    if be["lora_active"] and not he["lora_active"]:
        flag("LEVER_LOST", "LoRA active on base, not on head")
    if (be["cache_skips"] or 0) > 0 and not (he["cache_skips"] or 0):
        flag("LEVER_LOST", f"cache skipped {be['cache_skips']} steps on base, {he['cache_skips']} on head")
    # Module counters: a fast-path count going to 0 is a silent fallback; a stock / fallback / eager count
    # appearing is one too. The opposite moves (a census removed, a fallback gone) are informational.
    for name in sorted(set(be["counters"]) | set(he["counters"])):
        bc, hc = be["counters"].get(name, {}), he["counters"].get(name, {})
        for k in sorted(set(bc) | set(hc)):
            bad_kind = bool(FALLBACK_KEY.search(k))
            if not bad_kind and bc.get(k) and not hc.get(k):
                flag("LEVER_LOST", f"counter {name}.{k}: {bc[k]} on base, 0 on head")
            elif bad_kind and hc.get(k) and not bc.get(k):
                flag("LEVER_LOST", f"fallback counter {name}.{k}: 0 on base, {hc[k]} on head")
            elif bool(bc.get(k)) != bool(hc.get(k)):
                flag("LEVER_CHANGED", f"counter {name}.{k}: {bc.get(k, 0)} -> {hc.get(k, 0)}")
    if be["cfg_batch"] != he["cfg_batch"]:
        flag("LEVER_LOST" if be["cfg_batch"] == "batch" else "LEVER_CHANGED",
             f"cfg batching: {be['cfg_batch']} -> {he['cfg_batch']}")
    # recompiles / captures on the repeat and on the new prompt length
    # r1: graphs compiled on the first render (more = graph breaks / guard failures inside one render, e.g. a
    # recompile per call until the limit); r2 / r3: anything compiled or captured on the repeat / new length.
    # r4 / r5 / r7 (LoRA strength change, removal, weight 0 on one load): a weight change must not recompile.
    for tag in ("r1", "r2", "r3", "r4", "r5", "r7"):
        b_, h_ = br.get(tag) or {}, hr.get(tag) or {}
        if not b_ or not h_ or b_.get("error") or h_.get("error"):
            continue
        bn = _compiles(b_, captures = tag != "r1")
        hn = _compiles(h_, captures = tag != "r1")
        if hn > bn:
            flag("RECOMPILE", f"{tag}: head compiled / captured {hn} (base {bn}): dynamo {h_.get('dynamo')}, "
                              f"graph captures {(h_.get('graphs') or {}).get('captures')}")
    # CUDA graph misses: denoiser calls that ran eager on a graphed load (a negative branch never recorded, a new
    # length never captured, a capture refused) where base replayed.
    for tag in ("r1", "r2", "r3"):
        b_, h_ = br.get(tag) or {}, hr.get(tag) or {}
        if not b_ or not h_ or b_.get("error") or h_.get("error"):
            continue
        be_, he_ = (b_.get("graphs") or {}).get("eager_calls"), (h_.get("graphs") or {}).get("eager_calls")
        if isinstance(be_, int) and isinstance(he_, int) and he_ > be_:
            flag("GRAPH_MISS", f"{tag}: {he_} denoiser calls ran eager on head, {be_} on base "
                               f"(replays {(h_.get('graphs') or {}).get('replays')} vs {(b_.get('graphs') or {}).get('replays')})")
    # first-step ratio, steady speed (meaningful on a GPU)
    if tier != "cpu" and TIMING:
        for tag in ("r1", "r3"):
            (brat, bst), (hrat, hst) = _ratio(br.get(tag) or {}), _ratio(hr.get(tag) or {})
            if brat and hrat and hrat > max(1.5 * brat, brat + 0.5):
                b0, h0 = (br[tag].get("step_s") or [0])[0], (hr[tag].get("step_s") or [0])[0]
                if h0 - b0 > 0.02:
                    flag("FIRST_STEP", f"{tag}: first/steady {hrat:.2f} vs base {brat:.2f} "
                                       f"(first {h0 * 1e3:.0f} ms vs {b0 * 1e3:.0f} ms)")
        (_, bst), (_, hst) = _ratio(br.get("r2") or {}), _ratio(hr.get("r2") or {})
        if bst and hst and hst > 1.15 * bst and hst - bst > 0.002:
            flag("SLOWER", f"steady step {hst * 1e3:.1f} ms vs base {bst * 1e3:.1f} ms")
    # memory
    for tag in hr:
        b_, h_ = br.get(tag) or {}, hr[tag]
        bv, hv = b_.get("vram_peak_mib"), h_.get("vram_peak_mib")
        if bv is not None and hv is not None and hv > bv + max(0.05 * bv, 16):
            flag("MEMORY", f"{tag}: peak VRAM {hv:.0f} MiB vs base {bv:.0f} MiB")
    bh = max([r.get("host_peak_mib") or 0 for r in br.values()] or [0])
    hh = max([r.get("host_peak_mib") or 0 for r in hr.values()] or [0])
    if bh and hh > bh + max(0.10 * bh, 256):
        flag("MEMORY", f"host peak RSS {hh:.0f} MiB vs base {bh:.0f} MiB")
    # determinism, batching exactness
    if hr.get("r1", {}).get("sha") and hr["r1"].get("sha") != hr.get("r2", {}).get("sha") \
            and br.get("r1", {}).get("sha") == br.get("r2", {}).get("sha"):
        flag("NONDET", "head r1 != r2 (same prompt and seed), base was deterministic")
    if "rb" in hr and "rb" in br and not hr["rb"].get("error") and not br["rb"].get("error"):
        fb = br["rb"].get("files") or [None] * 2
        fh_ = hr["rb"].get("files") or [None] * 2
        if len(fh_) < len(fb):
            flag("BATCH", f"batched request returned {len(fh_)} row(s) on head, {len(fb)} on base")
        for i, solo in ((0, "r1"), (1, "r3")):
            bsf, hsf = (br.get(solo) or {}).get("files") or [], (hr.get(solo) or {}).get("files") or []
            if len(fb) <= i or len(fh_) <= i or not bsf or not hsf:
                continue
            ba, bs = _arr(bdir, family, cid, fb[i]), _arr(bdir, family, cid, bsf[0])
            ha, hs = _arr(hdir, family, cid, fh_[i]), _arr(hdir, family, cid, hsf[0])
            db, dh = _maxdiff(ba, bs), _maxdiff(ha, hs)
            if db is not None and ha is not None and hs is not None and ha.shape != hs.shape:
                flag("BATCH", f"batched row {i} shape {ha.shape} vs solo {solo} {hs.shape} on head (base matched)")
            elif dh is not None and db is not None and dh > db + BATCH_TOL:
                flag("BATCH", f"batched row {i} vs solo {solo}: max diff {dh} on head, {db} on base")
    # output bytes
    for tag in hr:
        b_, h_ = br.get(tag) or {}, hr[tag]
        if tag in OUTPUT_SKIP or b_.get("error") or h_.get("error") or not b_.get("sha"):
            continue
        if b_.get("sha") != h_.get("sha"):
            diffs = [_maxdiff(_arr(bdir, family, cid, fb), _arr(hdir, family, cid, fh))
                     for fb, fh in zip(b_.get("files") or [], h_.get("files") or [])]
            worst = max([d for d in diffs if d is not None] or [999])
            if worst > tol:
                flag("OUTPUT", f"{tag}: output moved, max abs diff {worst} (tolerance {tol})")
    return flags


def _compiles(r, captures = True) -> int:
    d = r.get("dynamo") or {}
    g = r.get("graphs") or {}
    return int((d.get("unique_graphs") or 0) + (d.get("recompiles") or 0)
               + ((g.get("captures") or 0) if captures else 0))


def budget_flags(head_doc) -> list:
    p = HERE / "dmini" / "budgets.json"
    if not p.exists():
        return []
    budgets = json.loads(p.read_text())
    tier = head_doc.get("tier")
    out = []
    for fr in head_doc.get("families") or []:
        b = (budgets.get(tier) or {}).get(fr["family"]) or {}
        for c in fr.get("cells") or []:
            for r in c.get("renders") or []:
                v = r.get("vram_peak_mib")
                if v is not None and b.get("vram_peak_mib") and v > b["vram_peak_mib"]:
                    out.append({"family": fr["family"], "cell": c["cell"], "flag": "BUDGET",
                                "detail": f"{r['tag']} peak VRAM {v:.0f} MiB > budget {b['vram_peak_mib']}"})
    return out


def _ref_moved(f, bd, hd) -> bool:
    """A head LEAK / ZERO_LORA whose LoRA-off (r5) / weight-0 (r7) render is byte-identical to BASE's default r1.

    The flag compares that render with head's own default r1, the never-LoRA reference. When the render equals the
    never-LoRA bytes of the base tree exactly, the adapter left nothing behind; it is head's reference render that
    moved (a CPU A/A once moved ideogram-4's default r1 by 1 / 255 on one load, cascading into both flags). That
    move is reported by OUTPUT on the default cell. A real leak / weight-0 mismatch differs from both references.
    """
    fam, _, cell = f["key"].partition("/")
    tag = "r5" if f["flag"] == "LEAK" else "r7"

    def render(doc, cid, t):
        fr = next((x for x in doc.get("families") or [] if x.get("family") == fam), None) or {}
        c = next((x for x in fr.get("cells") or [] if x.get("cell") == cid), None) or {}
        return _renders(c).get(t) or {}
    h, b = render(hd, cell, tag).get("sha"), render(bd, "default", "r1").get("sha")
    return bool(h and b and h == b)


def compare_sides(before_dir, after_dir):
    bdir, hdir = Path(before_dir), Path(after_dir)
    bd = json.loads((bdir / "results.json").read_text())
    hd = json.loads((hdir / "results.json").read_text())
    if bd.get("error") or hd.get("error"):
        return {"verdict": "VOID", "note": f"side setup failed: base {bd.get('error')} head {hd.get('error')}"}
    tier = hd.get("tier")
    # GPU: Inductor / cuBLAS pick kernels per process, so two processes of the SAME tree differ by a few levels on
    # some families (Colab L4 A/A, 2026-12-02: HunyuanImage-2.1 2/255, MOSS-Image 3/255); CPU stays bit-exact.
    floor = 0 if tier == "cpu" else GPU_TOL
    tols = {c["id"]: max(c.get("tol", 0), floor) for c in (CELLS.CPU_CELLS if tier == "cpu" else CELLS.GPU_CELLS)}
    bmap = {(fr["family"], c["cell"]): c for fr in bd["families"] for c in fr.get("cells") or []}
    flags, ncell, void = [], 0, []
    hfams = {fr["family"] for fr in hd["families"]}
    for bfr in bd["families"]:
        if bfr["family"] not in hfams:
            flags.append({"family": bfr["family"], "cell": "*", "flag": "MISSING_ON_HEAD",
                          "detail": f"base ran it ({len(bfr.get('cells') or [])} cells), head has no record"})
    for fr in hd["families"]:
        bfr = next((x for x in bd["families"] if x["family"] == fr["family"]), None)
        if fr.get("build_error") or (bfr or {}).get("build_error"):
            flags.append({"family": fr["family"], "cell": "*", "flag": "VOID_BUILD",
                          "detail": str(fr.get("build_error") or bfr.get("build_error"))[:300]})
            void.append(fr["family"])
            continue
        hcells = {c["cell"] for c in fr.get("cells") or []}
        for c in (bfr or {}).get("cells") or []:
            if c["cell"] not in hcells:
                flags.append({"family": fr["family"], "cell": c["cell"], "flag": "MISSING_CELL",
                              "detail": "base ran this cell, head has no record of it"})
        fam_cells = fam_both = 0
        for c in fr.get("cells") or []:
            b = bmap.get((fr["family"], c["cell"]))
            if b is None:
                flags.append({"family": fr["family"], "cell": c["cell"], "flag": "NEW_CELL", "detail": "head only"})
                continue
            ncell += 1
            fam_cells += 1
            cf_ = compare_cell(fr["family"], c["cell"], b, c, bdir, hdir, tier, tols.get(c["cell"], 0))
            fam_both += any(f["flag"] == "ERROR_BOTH" for f in cf_)
            flags += cf_
        # dmini_gate.untested(): a family whose every cell raised on BOTH sides (or that has no cell on both sides)
        # was never compared, so it must not read as SAME
        if fam_both >= fam_cells:
            void.append(fr["family"])
        if bfr:
            hne, bne = no_effect(fr, tier), no_effect(bfr, tier)
            for cid, ref in hne.items():
                if cid not in bne:
                    flags.append({"family": fr["family"], "cell": cid, "flag": "LEVER_LOST",
                                  "detail": f"r1 identical to the {ref} cell on head (the lever moved it on base)"})
        if fr.get("rc") not in (0,) and (bfr or {}).get("rc") in (0,):
            flags.append({"family": fr["family"], "cell": "*", "flag": "ERROR",
                          "detail": f"head worker exit {fr.get('rc')} (base 0): see {fr['family']}.log"})
        elif bfr and (fr.get("rc") != 0 or bfr.get("rc") != 0):
            # a side did not complete: the cells it never ran were not compared
            flags.append({"family": fr["family"], "cell": "*", "flag": "VOID_BUILD",
                          "detail": f"worker exit head {fr.get('rc')}, base {bfr.get('rc')}: see {fr['family']}.log"})
            void.append(fr["family"])
    # sig: which event (an IN_REQUEST of one kind on base does not hide another kind on head)
    babs = {(f["key"], f["flag"], f.get("sig", "")) for f in bd.get("absolute") or []}
    for f in hd.get("absolute") or []:
        if f["flag"] in ("LEAK", "ZERO_LORA") and _ref_moved(f, bd, hd):
            fam_, _, cell_ = f["key"].partition("/")
            flags.append({"family": fam_, "cell": cell_, "flag": "LORA_REF_MOVED",
                          "detail": f"{f['detail']} on head, but that render is byte-identical to base's default r1 "
                                    f"(a never-LoRA render): head's default r1 is the one that moved (see OUTPUT)"})
            continue
        if f["flag"] in ("STALE", "LEAK", "WARM_COMPILE", "FLAT", "LORA_DROPPED", "ZERO_LORA", "NO_EFFECT",
                         "FIRST_WAIT", "IN_REQUEST", "IDLE_ARRIVAL", "B2B_PARTIAL", "B2B_ERROR", "RACE_WORK",
                         "RACE_ERROR", "BATCH") \
                and (f["key"], f["flag"], f.get("sig", "")) not in babs:
            fam_, _, cell_ = f["key"].partition("/")
            flags.append({"family": fam_, "cell": cell_, "flag": f["flag"], "detail": f["detail"] + " (head only)"})
    flags += budget_flags(hd)
    blocking = [f for f in flags if f["flag"] in BLOCKING]
    output = [f for f in flags if f["flag"] == "OUTPUT"]
    lines = [f"| {f['family']} | {f['cell']} | {f['flag']} | {f['detail'].replace('|', '/')} |" for f in
             sorted(flags, key = lambda f: (f["flag"] not in BLOCKING, f["family"], f["cell"]))]
    table = "| family | cell | flag | detail |\n|---|---|---|---|\n" + "\n".join(lines)
    (hdir / "diff.json").write_text(json.dumps({"flags": flags, "cells": ncell}, indent = 1))
    (hdir / "diff.md").write_text(f"# diffusion_mini ({tier}): {ncell} cells compared\n\n{table}\n")
    counts = {}
    for f in flags:
        counts[f["flag"]] = counts.get(f["flag"], 0) + 1
    # FAIL_HEAD first (a head-only regression is real whatever else was not compared), then VOID: nothing compared,
    # or a family compared on neither side (no tiny copy, every cell raised on both), is not a pass.
    if blocking:
        verdict = "FAIL_HEAD"
    elif ncell == 0 or void:
        verdict = "VOID"
    elif output:
        verdict = "DIVERGED"
    else:
        verdict = "SAME"
    note = f"{ncell} cells ({tier}); flags: {json.dumps(counts) if counts else 'none'}"
    if ncell == 0:
        note += "; VOID: no cell compared on both sides"
    if void:
        note += f"; VOID families (never compared, fix the setup): {', '.join(sorted(void))}"
    return {"verdict": verdict, "note": note, "summary": table if flags else "", "counts": counts, "flags": flags}


def rebuild(out: Path, tier: str) -> int:
    """results.json from the per-family jsonl of an interrupted side (cells that finished)."""
    fams = []
    for j in sorted(out.glob("*.jsonl")):
        recs = [json.loads(x) for x in j.read_text().splitlines() if x.strip()]
        fams.append({"family": j.stem, "kind": None, "rc": 0, "cells": recs, "rebuilt": True})
    doc = {"tier": tier, "caps": {}, "src": None, "families": fams, "absolute": absolute_checks(fams, tier),
           "rebuilt": True}
    (out / "results.json").write_text(json.dumps(doc, indent = 1))
    log(f"rebuilt {out / 'results.json'}: {len(fams)} families, {len(doc['absolute'])} absolute findings")
    return 0


# ---------------------------------------------------------------- A/B in one call

def run_ab(base, head, out, tier, families, jobs, python, threads, only_cells = "") -> int:
    """Both sides on this machine. Families run base then head back to back (same minute, same card)."""
    out = Path(out).resolve()
    rcs = {}
    for side, tree in (("before", base), ("after", head)):
        rcs[side] = run_side(tree, out / side, python = python, tier = tier, families = families, jobs = jobs,
                             threads = threads, only_cells = only_cells)
    if any(rcs.values()):
        log(f"VOID: side exits {rcs}")
        return 2
    res = compare_sides(out / "before", out / "after")
    print(f"{res['verdict']}: {res['note']}")
    if res.get("summary"):
        print(res["summary"])
    (out / "verdict.json").write_text(json.dumps({k: v for k, v in res.items() if k != "summary"}, indent = 1))
    return {"FAIL_HEAD": 1, "VOID": 2}.get(res["verdict"], 0)


def main(argv = None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    if argv and argv[0] == "ab":
        p.add_argument("cmd")
        p.add_argument("--base", required = True)
        p.add_argument("--head", required = True)
    p.add_argument("--src")
    p.add_argument("--out")
    p.add_argument("--python", default = None)
    p.add_argument("--tier", default = os.environ.get("DMINI_TIER", "cpu"), choices = ("cpu", "gpu"))
    p.add_argument("--families", default = os.environ.get("DMINI_FAMILIES", ""))
    p.add_argument("--jobs", type = int, default = int(os.environ.get("DMINI_JOBS", "6")))
    p.add_argument("--threads", type = int, default = 4)
    p.add_argument("--cells", default = os.environ.get("DMINI_CELLS", ""), help = "only these cell ids")
    p.add_argument("--compare", nargs = 2, metavar = ("BEFORE_DIR", "AFTER_DIR"))
    p.add_argument("--rebuild", metavar = "SIDE_DIR", help = "rewrite results.json from a side's <family>.jsonl")
    a = p.parse_args(argv)
    if a.rebuild:
        return rebuild(Path(a.rebuild), a.tier)
    if a.compare:
        res = compare_sides(*a.compare)
        print(f"{res['verdict']}: {res['note']}")
        if res.get("summary"):
            print(res["summary"])
        return 1 if res["verdict"] == "FAIL_HEAD" else 0
    if getattr(a, "cmd", None) == "ab":
        if not a.out:
            p.error("--out")
        return run_ab(a.base, a.head, a.out, a.tier, a.families, a.jobs, a.python, a.threads, a.cells)
    if not (a.src and a.out):
        p.error("--src and --out (or --compare, or ab)")
    return run_side(a.src, a.out, python = a.python, tier = a.tier, families = a.families, jobs = a.jobs,
                    threads = a.threads, only_cells = a.cells)


if __name__ == "__main__":
    sys.exit(main())
