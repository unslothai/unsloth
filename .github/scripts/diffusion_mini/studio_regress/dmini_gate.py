#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""One-command diffusion_mini gate for a Studio PR: merge base vs head, CPU tier, PASS / FAIL.

    python studio_regress/dmini_gate.py --pr N [--repo unslothai/unsloth] [--tier cpu|gpu] [--families a,b]
                                         [--all-families] [--cells x,y] [--jobs N] [--threads 2] [--python PY]
    python studio_regress/dmini_gate.py --base SHA --head SHA      # any two commits (validation, bisects)
    python studio_regress/dmini_gate.py --select-only --pr N       # print the family selection and exit
    python studio_regress/dmini_gate.py --build-map --base SHA     # (re)write dmini/family_map.json from one tree

Resolves the PR head and its merge base with the base branch (GitHub compare API), fetches just those two commits
(depth 1) into a gate-owned clone under $DMINI_GATE_ROOT (default $WORKSPACE/temp/dmini_gate), checks each out as a
worktree, then runs diffusion_mini on both sides. Prints PASS / FAIL with the blocking flags and the wall time; the full
table is in <out>/after/diff.md.

CPU tier, in order:
  1. family selection (``select_families``): the PR's changed files are mapped to the families whose worker process
     imported them on a main tree (dmini/family_map.json, refreshed from the base side of every full run). A shared
     module (diffusion.py, video.py, diffusion_memory.py, everything the worker imports eagerly) maps to every family;
     a file the map has never seen, a non-Python file under studio/backend, or a family whose own import structure
     changed since the map (``uncertain``) runs too. Unsure means everything. A change no CPU worker can reach (a
     CUDA-only kernel, an sd.cpp or route file) runs the sentinel families' non-timing cells only, as a smoke check.
  2. the non-timing cells of both sides at once (--jobs workers per side; outputs and counters are deterministic
     per process, so load does not move them);
  3. the timing cells (b2b, b2b_gc, race_req) one at a time, base then head;
  4. compare (diffusion_mini.compare_sides);
  5. ``recheck``: a cell whose ONLY blocking flags are timing-based (FIRST_WAIT, and IN_REQUEST when the work inside the
     request was a full GC) is rerun alone 3 times per side, interleaved B H H B B H, in the same venv and tiny copies.
     It stays a FAIL only if head flags in >= 2 of 3 runs, base in 0 of 3, and head's median excess exceeds base's
     maximum (``timing_decision``); otherwise it prints as ADVISORY with the counts. Counter-based flags (ERROR,
     LEVER_LOST, RECOMPILE, GRAPH_MISS, MEMORY, NONDET, BATCH, the LoRA flags, a deferred CUTLASS unit inside a request)
     block on the first run.

Exit 0 PASS (no blocking flag; OUTPUT-only moves print as DIVERGED-but-PASS for a reader), 1 FAIL (a blocking flag:
a merge blocker), 2 VOID (the harness could not run: no Studio python, a tree did not resolve, a side's setup
failed, a family was never compared because every one of its cells failed on BOTH sides, or a recheck run did not
produce its cell). VOID is never a pass. A cell that failed on both sides prints an UNTESTED line. Missing family
extras (tiktoken, sentencepiece, a protobuf new enough for sentencepiece's generated code, torchao) are installed into
the Studio python first. Run from any checkout: the gate's own modules resolve next to this file. race_live (R81)
blocks like any cell; race_req (R80, GPU tier only) prints ADVISORY lines and does not fail the gate (--enforce-race /
DMINI_GATE_ENFORCE_RACE=1 makes it blocking).

Caches, reused across PRs: the Studio venv is keyed by the head tree's Studio requirement files (setup_studio.ensure:
a PR that changes them gets its own venv, every other PR reuses it), the tiny copies by spec + config bytes + diffusers
/ transformers versions ($DMINI_ROOT, default $WORKSPACE/temp/diffusion_mini), the commits by sha.

The Studio python: --python, else $DMINI_PYTHON, else setup_studio.ensure() on the head tree.

What the CPU tier cannot see: the batch race cells (race_req / race_live, R80 / R81) and every CUDA graph, compile,
int8 / fp8 and VRAM cell are GPU tier only (``--tier gpu`` on a host with a GPU, or the remote GPU job)."""

from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = Path(os.environ.get("WORKSPACE") or HERE.parent)
ROOT = Path(os.environ.get("DMINI_GATE_ROOT") or WS / "temp" / "dmini_gate")
SUITE = HERE / "diffusion_mini.py"
REPO_MAP = HERE / "dmini" / "family_map.json"
sys.path.insert(0, str(HERE.parent))
# Cells whose blocking flags the gate reports as ADVISORY (--enforce-race or DMINI_GATE_ENFORCE_RACE=1 makes them
# blocking). race_req: GPU tier only (L4 / G4: FAIL on f683eb2151 vs 5e56d4c8fb, clean on the fix, SAME on a main A/A),
# so it never runs in the CPU gate. race_live blocks: CPU tier FAIL on e96675b16d vs 1d82a1f94d, PASS on #21135
# (c858fa17b4), SAME on a main A/A. On a GPU it does not see #20992 (the race there encodes its own prompts as batch
# rows on both trees), which is why it is enforced from the CPU tier.
ADVISORY_CELLS = ("race_req",)
# Families that always run when a change reaches no CPU worker (a smoke check that both trees still load and render
# an image and a video family, including the two b2b timing cells' families).
SENTINELS = ("flux.2-klein", "qwen-image-2.1", "wan2.2-ti2v-5b")
RECHECK_RUNS = 3
RECHECK_ORDER = ("before", "after", "after", "before", "before", "after")   # B H H B B H


def log(*a):
    print("[dmini_gate]", *a, flush = True)


def gh_json(args: list, timeout: int = 300) -> dict:
    r = subprocess.run(["gh", *args], capture_output = True, text = True, timeout = timeout)
    if r.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)}: {r.stderr.strip()[-400:]}")
    return json.loads(r.stdout)


def resolve_pr(pr: int, repo: str) -> tuple:
    """(merge base sha, head sha) of a PR: GitHub's compare API, else a history-only (blob-less) fetch of the base
    branch and the PR head into the gate's clone and ``git merge-base`` (the compare API can time out on a large
    repository)."""
    v = gh_json(["pr", "view", str(pr), "-R", repo, "--json", "headRefOid,baseRefName"])
    head = v["headRefOid"]
    try:
        cmp = gh_json(["api", f"repos/{repo}/compare/{v['baseRefName']}...{head}?per_page=1"], timeout = 120)
        return cmp["merge_base_commit"]["sha"], head
    except Exception as e:  # noqa: BLE001
        log(f"compare API failed ({type(e).__name__}): merge base from git")
    clone = _clone(repo)
    for depth in (300, 3000, 0):
        deep = ["--depth", str(depth)] if depth else ["--unshallow"]
        git("fetch", "-q", "--filter=blob:none", *deep, "origin", f"refs/heads/{v['baseRefName']}:refs/gate/base",
            f"refs/pull/{pr}/head:refs/gate/head", cwd = clone, check = False)
        mb = git("merge-base", "refs/gate/base", "refs/gate/head", cwd = clone, check = False).stdout.strip()
        if mb:
            return mb, head
    raise RuntimeError(f"no merge base of #{pr} with {v['baseRefName']}")


def full_sha(repo: str, sha: str) -> str:
    """A short sha from the command line: git fetch needs the full one."""
    if re.fullmatch(r"[0-9a-f]{40}", sha):
        return sha
    return gh_json(["api", f"repos/{repo}/commits/{sha}"])["sha"]


def git(*args, cwd = None, check = True):
    return subprocess.run(["git", *args], cwd = cwd, check = check, capture_output = True, text = True, timeout = 1800)


def _clone(repo: str) -> Path:
    clone = ROOT / "repo"
    if not (clone / ".git").exists():
        clone.mkdir(parents = True, exist_ok = True)
        git("init", "-q", str(clone))
        git("remote", "add", "origin", f"https://github.com/{repo}.git", cwd = clone)
    return clone


def tree(repo: str, sha: str) -> Path:
    """A worktree of ``sha`` from the gate's own clone (one commit fetched, depth 1)."""
    clone = _clone(repo)
    wt = ROOT / f"wt_{sha[:12]}"
    if (wt / "studio" / "backend").is_dir():
        if git("rev-parse", "HEAD", cwd = wt, check = False).stdout.strip() == sha:
            return wt
    if git("cat-file", "-e", f"{sha}^{{commit}}", cwd = clone, check = False).returncode != 0:
        git("fetch", "-q", "--depth", "1", "origin", sha, cwd = clone)
    git("worktree", "prune", cwd = clone, check = False)
    if wt.exists():
        git("worktree", "remove", "--force", str(wt), cwd = clone, check = False)
    git("worktree", "add", "-q", "--detach", str(wt), sha, cwd = clone)
    return wt


def changed_files(base_tree: Path, head_tree: Path) -> list:
    """Repo paths under studio/backend that differ between the two checked-out trees (added, removed or edited).
    Only studio/backend can change what a Studio worker runs, so nothing else is walked (no git, no network)."""
    def files(t):
        root = Path(t) / "studio" / "backend"
        out = {}
        for p in root.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                out[p.relative_to(t).as_posix()] = p
        return out
    b, h = files(base_tree), files(head_tree)
    diff = sorted(k for k in set(b) ^ set(h))
    for k in sorted(set(b) & set(h)):
        if b[k].stat().st_size != h[k].stat().st_size or b[k].read_bytes() != h[k].read_bytes():
            diff.append(k)
    return sorted(diff)


# Optional readers some families need, which Studio's requirement files leave out, each as (probe, uv pip args): Chroma's
# T5 tokenizer ships only spiece.model (no tokenizer.json, as the real lodestones/Chroma1-HD), so transformers 5 builds
# it through sentencepiece + protobuf; the Qwen-VL processors want protobuf too. sentencepiece 0.2.3's
# sentencepiece_model_pb2 is protobuf 7.36.1 gencode: an older protobuf runtime (a workspace venv held 7.35.1) makes the
# conversion fall back to the TikToken reader, which cannot parse spiece.model, and every chroma cell fails on both
# sides. The probe imports that module, so a mismatched pair is upgraded. torchao: the int8 / fp8 paths.
# dmini/remote_job.py installs the same on a rented card.
FAMILY_EXTRAS = (("import tiktoken", ["tiktoken"]),
                 ("import sentencepiece", ["sentencepiece"]),
                 ("import google.protobuf", ["protobuf"]),
                 ("from sentencepiece import sentencepiece_model_pb2", ["-U", "protobuf"]),
                 ("import torchao", ["--no-deps", "torchao"]))


def ensure_extras(py: str) -> list:
    """Install each extra whose probe fails into ``py`` (uv, else pip); returns the probes still failing."""
    failing = []
    for probe, args in FAMILY_EXTRAS:
        try:
            if subprocess.run([py, "-c", probe], capture_output = True).returncode == 0:
                continue
        except OSError as e:   # not a python at all: nothing can be installed into it
            log(f"cannot run the Studio python {py!r}: {e}")
            return [p for p, _ in FAMILY_EXTRAS]
        uv = shutil.which("uv")
        cmd = ([uv, "pip", "install", "--python", py] if uv else [py, "-m", "pip", "install"]) + list(args)
        log(f"installing {' '.join(args)} into the Studio python ({probe!r} failed; a family needs it)")
        subprocess.run(cmd, capture_output = True, timeout = 900)
        if subprocess.run([py, "-c", probe], capture_output = True).returncode != 0:
            failing.append(probe)
    return failing


def untested(out: Path, flags: list) -> tuple:
    """(lines, void families): cells that raised on BOTH sides were never compared (a missing dependency, a broken
    load) and must not read as SAME. A family whose every cell is like that, or whose tiny copy did not build, is VOID."""
    lines, by_fam = [], {}
    for f in flags:
        if f["flag"] in ("ERROR_BOTH", "VOID_BUILD"):
            by_fam.setdefault(f["family"], []).append(f)
            lines.append(f"UNTESTED {f['family']}/{f['cell']} ({f['flag']}): {f['detail'][:240]}")
    cells = {}
    try:
        doc = json.loads((out / "after" / "results.json").read_text())
        cells = {fr["family"]: len(fr.get("cells") or []) for fr in doc.get("families") or []}
    except Exception:  # noqa: BLE001
        pass
    void = sorted(fam for fam, fs in by_fam.items()
                  if any(f["flag"] == "VOID_BUILD" for f in fs) or len(fs) >= max(1, cells.get(fam, 0)))
    return lines, void


def studio_python(explicit: str, head_tree: Path) -> str:
    """--python / $DMINI_PYTHON as given, else the Studio venv keyed by the head tree's requirement files
    (setup_studio.ensure reuses it when the hash matches, so every PR that leaves them alone shares one venv)."""
    for p in (explicit, os.environ.get("DMINI_PYTHON")):
        if p:
            return p
    for d in (HERE.parent / "diffusion_bench", WS / "diffusion_bench"):
        if (d / "setup_studio.py").exists():
            sys.path.insert(0, str(d))
            break
    import setup_studio   # noqa: E402
    plan = setup_studio.ensure(studio_src = str(head_tree), dry_run = True)
    log(f"Studio venv {plan['venv']} ({'reused' if plan.get('exists') else 'building once for these requirements'})")
    return setup_studio.ensure(studio_src = str(head_tree))["python"]


# ---------------------------------------------------------------- family selection

BACKEND = "studio/backend/"
# changed paths that cannot change what a worker runs
IGNORED = (re.compile(r"^studio/backend/tests/"), re.compile(r"\.(md|rst)$"),
           re.compile(r"^(?!studio/backend/)"))
# never ignored even though they match the patterns above: they change the venv or the tree every worker loads
ALWAYS_ALL = (re.compile(r"^studio/backend/requirements/"), re.compile(r"^studio/backend/[^/]+\.(toml|cfg|ini)$"))
_MODNAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")


def backend_files(backend: Path) -> list:
    """Backend-relative paths of every .py under studio/backend, tests and venvs left out."""
    out = []
    for p in backend.rglob("*.py"):
        rel = p.relative_to(backend).as_posix()
        if rel.startswith(("tests/", ".venv")) or "/tests/" in rel or "site-packages" in rel:
            continue
        out.append(rel)
    return sorted(out)


def module_of(rel: str) -> str:
    m = rel[:-3].replace("/", ".")
    return m[:-len(".__init__")] if m.endswith(".__init__") else m


def import_signature(src: str, rel: str, modules: set) -> str:
    names = import_names(src, rel, modules)
    if names is None:
        return "syntax:" + hashlib.sha1(src.encode()).hexdigest()[:12]
    return hashlib.sha1("\n".join(sorted(names)).encode()).hexdigest()[:12]


def import_names(src: str, rel: str, modules: set):
    """The names behind import_signature (None on a syntax error). A hash of everything that decides which backend modules ``rel`` can bring into a process: every import
    statement anywhere in the file (function-level ones too, relative imports resolved), and every string constant
    that names a backend module (registries, importlib.import_module, a script a subprocess runs). Two trees with the
    same signature for a file give that file the same import edges."""
    try:
        tree_ = ast.parse(src)
    except SyntaxError:
        return None
    pkg = module_of(rel).split(".")
    if not rel.endswith("__init__.py"):
        pkg = pkg[:-1]
    names = set()
    stems = {m.rsplit(".", 1)[-1] for m in modules}
    for node in ast.walk(tree_):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = pkg[:len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                base = ".".join(up + ([base] if base else []))
            names.add(base)
            names.update(f"{base}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 200:
            v = node.value
            leaf = v[:-3].rsplit("/", 1)[-1] if v.endswith(".py") else v
            # a dotted module name, or a bare module stem distinctive enough to be one (has an underscore: "models",
            # "video" or "worker" in a string are words, not references)
            if _MODNAME.match(leaf) and (leaf in modules or leaf.rsplit(".", 1)[-1] in stems and "." in leaf
                                         or leaf in stems and "_" in leaf):
                names.add("str:" + leaf)
    return names


def tree_signatures(tree_dir: Path) -> dict:
    return tree_scan(tree_dir)[0]


def tree_named(tree_dir: Path) -> dict:
    return tree_scan(tree_dir)[2]


def tree_scan(tree_dir: Path) -> tuple:
    """({rel: import signature}, {rel: backend files it can import}, {rel: backend files a string in it names}) of one
    tree's studio/backend. The third is the subset of edges that come from string constants: a registry entry, an
    importlib.import_module argument, a script a subprocess runs (``-X importtime`` cannot see those)."""
    backend = Path(tree_dir) / "studio" / "backend"
    files = backend_files(backend)
    modules = {module_of(f): f for f in files}
    by_stem = {}
    for f in files:
        by_stem.setdefault(module_of(f).rsplit(".", 1)[-1], []).append(f)
    sigs, edges, named = {}, {}, {}
    for rel in files:
        try:
            src = (backend / rel).read_text(errors = "replace")
        except OSError:
            sigs[rel], edges[rel], named[rel] = "unreadable", set(files), set(files)
            continue
        names = import_names(src, rel, set(modules))
        if names is None:   # unparsable: it may import anything
            sigs[rel], edges[rel], named[rel] = "syntax:" + hashlib.sha1(src.encode()).hexdigest()[:12], set(files), set(files)
            continue
        sigs[rel] = hashlib.sha1("\n".join(sorted(names)).encode()).hexdigest()[:12]
        out, strs = set(), set()
        for n in names:
            dst = out
            if n.startswith("str:"):
                n, dst = n[4:], strs
                if n in by_stem and "_" in n:
                    strs.update(by_stem[n])
            parts = n.split(".")
            for i in range(1, len(parts) + 1):   # a.b.c runs a/__init__, a/b/__init__, then a/b/c
                hit = modules.get(".".join(parts[:i]))
                if hit:
                    dst.add(hit)
        out.discard(rel)
        strs.discard(rel)
        edges[rel] = out | strs
        named[rel] = strs
    return sigs, edges, named


def new_reach(edges: dict, old: list, g: str, fam_set: set, moved: set, memo: dict) -> set:
    """Files a family (map set ``fam_set``) may import now, through file ``g`` whose import structure moved: start from
    g's edges that are new since the map (``old``: g's edges on the map's tree; None = unknown, all count as new), and
    follow the static graph, not expanding files the family already imported whose own imports did not move (their
    reach is what the map recorded)."""
    key = (g, id(fam_set))
    if key in memo:
        return memo[key]
    start = set(edges.get(g, ())) - set(old or ()) if old is not None else set(edges.get(g, ()))
    seen, todo = set(), [x for x in start if x not in fam_set or x in moved]
    seen.update(todo)
    while todo:
        x = todo.pop()
        if x in fam_set and x not in moved:
            continue
        for y in edges.get(x, ()):
            if y not in seen:
                seen.add(y)
                todo.append(y)
    memo[key] = seen
    return seen


def reach(edges: dict, start: str, memo: dict) -> set:
    """Backend files ``start`` can import, transitively (static, so a superset of any run)."""
    if start in memo:
        return memo[start]
    seen, todo = set(), [start]
    while todo:
        x = todo.pop()
        for y in edges.get(x, ()):
            if y not in seen:
                seen.add(y)
                todo.append(y)
    memo[start] = seen
    return seen


def parse_importtime(text: str, universe: set) -> set:
    """Backend files a worker process imported, from its ``-X importtime`` stderr lines
    (``import time: self | cumulative | <indent>module``)."""
    by_mod = {module_of(f): f for f in universe}
    out = set()
    for line in text.splitlines():
        if not line.startswith("import time:") or line.count("|") < 2:
            continue
        mod = line.rsplit("|", 1)[-1].strip()
        if mod in by_mod:
            out.add(by_mod[mod])
    return out


def build_map(side_dirs: list, tree_dir: Path, sha: str, families: list) -> dict:
    """The family map from one tree's worker logs (run with PYTHONPROFILEIMPORTTIME=1): family -> backend files its
    worker imported, plus every file's import signature on that tree and the static import edges of the files some
    family imported (so a later tree's NEW edges can be told from old ones)."""
    sigs, tedges, _ = tree_scan(tree_dir)
    universe = set(sigs)
    fams = {}
    for d in side_dirs:
        for lg in Path(d).glob("*.log"):
            if lg.stem in families:
                fams.setdefault(lg.stem, set()).update(parse_importtime(lg.read_text(errors = "replace"), universe))
    return {"version": 1, "tree": sha, "tier": "cpu", "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "families": {k: sorted(v) for k, v in sorted(fams.items())}, "signatures": sigs,
            "edges": {g: sorted(tedges.get(g, ())) for g in sorted(set().union(*fams.values()) if fams else ())}}


def compact_map(m: dict) -> dict:
    """The map with the files every family imported stored once (``common``), for the copy kept in the repo."""
    sets = [set(v) for v in m["families"].values()]
    common = set.intersection(*sets) if sets else set()
    return {**m, "common": sorted(common), "families": {k: sorted(set(v) - common) for k, v in m["families"].items()}}


def load_maps(extra_dirs = ()) -> list:
    out = []
    for p in [REPO_MAP, *[q for d in extra_dirs if Path(d).is_dir() for q in sorted(Path(d).glob("*.json"))]]:
        try:
            m = json.loads(Path(p).read_text())
            if m.get("common") is not None:   # compact form (compact_map): files every family imported, stored once
                common = list(m.pop("common"))
                m["families"] = {k: sorted(set(common) | set(v)) for k, v in (m.get("families") or {}).items()}
            if m.get("families") and m.get("signatures"):
                m["_path"] = str(p)
                out.append(m)
        except Exception:  # noqa: BLE001
            continue
    return out


def select_families(changed: list, fmap: dict, base_sigs: dict, head_sigs: dict, all_families: list,
                    named: dict = None, edges: dict = None) -> tuple:
    """(families to run, reasons). ``changed``: repo-relative paths; ``fmap``: build_map() output (or None);
    ``base_sigs`` / ``head_sigs``: tree_signatures() of the two trees; ``named``: {backend rel: files a string in it
    names} (tree_scan, both trees) for a module no worker imported (optional); ``edges``: the static import graph of both trees (tree_scan, union),
    used to bound a stale map. Every unsure case returns ``all_families``.

    A family runs when a changed file is in its map set (its worker imported it), or when a file in its set whose
    import structure moved since the map (on main, or in this PR) can now reach the changed file statically (a new
    edge the map has not seen). Without ``edges`` any moved file in a family's set makes that family run."""
    reasons = []
    everything = list(all_families)
    if fmap is None:
        return everything, ["no family map: every family"]
    fam_files = {k: set(v) for k, v in fmap["families"].items() if k in all_families}
    msigs = fmap["signatures"]
    unknown_fams = [f for f in all_families if f not in fam_files]
    picked = set(unknown_fams)
    if unknown_fams:
        reasons.append(f"not in the map (new family): {', '.join(unknown_fams)}")
    moved = {rel for rel, sig in msigs.items() if base_sigs.get(rel, sig) != sig or head_sigs.get(rel, sig) != sig}
    memo = {}
    for path in changed:
        if any(p.search(path) for p in ALWAYS_ALL):
            return everything, reasons + [f"{path}: requirement / packaging file: every family"]
        if any(p.search(path) for p in IGNORED):
            continue
        rel = path[len(BACKEND):]
        if not rel.endswith(".py"):
            return everything, reasons + [f"{path}: non-Python file under studio/backend: every family"]
        if rel not in msigs:
            return everything, reasons + [f"{path}: not in the map's tree (new file or stale map): every family"]
        users = {f for f, s in fam_files.items() if rel in s}
        via = {}
        for f, s in fam_files.items():
            if f in users:
                continue
            for g in sorted(s & moved):
                if edges is None or rel in new_reach(edges, (fmap.get("edges") or {}).get(g), g, s, moved, memo):
                    via[f] = g
                    break
        if users | set(via) and len(users | set(via)) == len(fam_files) and not unknown_fams:
            why = "imported by every family's worker" if len(users) == len(fam_files) else \
                f"imported by {len(users)} families' workers, reachable from moved imports in the rest"
            return everything, reasons + [f"{path}: {why}: every family"]
        if users or via:
            picked.update(users | set(via))
            msg = f"{path}: {', '.join(sorted(users)) or 'no worker imported it'}"
            if via:
                msg += f"; reachable through moved imports for {', '.join(f'{f} (via {g})' for f, g in sorted(via.items())[:6])}" \
                       + (" ..." if len(via) > 6 else "")
            reasons.append(msg)
            continue
        # imported by no worker on the map's tree: a script run by a subprocess, a lazily loaded registry entry, or
        # a module only a GPU / ROCm / MPS path imports. Families whose files name it in a string (a subprocess script,
        # an import_module argument) get it; else no CPU worker can reach it.
        refs = sorted({f for f, s in fam_files.items() for g in s if named and rel in (named.get(g) or ())})
        if refs:
            picked.update(refs)
            reasons.append(f"{path}: no worker imports it; named by files of {', '.join(refs)}")
        else:
            reasons.append(f"{path}: no CPU worker imports, reaches or names it")
    if not picked:
        sent = [f for f in SENTINELS if f in all_families]
        reasons.append(f"no CPU worker can reach the change: sentinel families {', '.join(sent)} only")
        return sent, reasons
    return [f for f in all_families if f in picked], reasons


def pick_map(maps: list, base_sigs: dict) -> dict:
    """The map whose signatures disagree with the base tree on the fewest files (ties: the newest)."""
    if not maps:
        return None

    def stale(m):
        s = m["signatures"]
        return sum(1 for rel, sig in s.items() if base_sigs.get(rel) not in (None, sig)) + \
            sum(1 for rel in base_sigs if rel not in s)
    return min(maps, key = lambda m: (stale(m), _neg_time(m.get("generated", ""))))


def _neg_time(s: str) -> float:
    try:
        return -time.mktime(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ"))
    except Exception:  # noqa: BLE001
        return 0.0


# ---------------------------------------------------------------- timing-only flags: recheck

TIMING_FLAGS = ("FIRST_WAIT", "IN_REQUEST")


def is_timing_flag(f: dict) -> bool:
    """FIRST_WAIT, or an IN_REQUEST whose work was a full GC (b2b detail ``gc (caller, ...``). A deferred CUTLASS unit,
    a graph capture or a compile inside a request is counted work, not a timing: it blocks."""
    if f["flag"] == "FIRST_WAIT":
        return True
    return f["flag"] == "IN_REQUEST" and str(f.get("detail", "")).startswith("gc (")


def split_blocking(blocking: list) -> tuple:
    """(cells whose blocking flags are all timing-only -> their flags, flags that block outright)."""
    by_cell = {}
    for f in blocking:
        by_cell.setdefault((f["family"], f["cell"]), []).append(f)
    timing, hard = {}, []
    for key, fs in by_cell.items():
        if key[1] != "*" and all(is_timing_flag(f) for f in fs):
            timing[key] = fs
        else:
            hard += fs
    return timing, hard


def _overlaps(e, r) -> bool:
    return e["t0"] < r["t1"] and e["t1"] > r["t0"]


def timing_measure(cell: dict, kinds: set) -> tuple:
    """(flagged, excess ms) of ONE side's run of a timing cell, for the flag kinds the first run raised.
    FIRST_WAIT: the largest warm request's submit -> first step over the cell's median, a request whose wait holds an
    automatic gen-2 GC left out (as b2b_findings reports it as AUTO_GC). IN_REQUEST (GC): the total ms of background
    full GCs inside request windows, those that started in the client's idle gap left out (IDLE_ARRIVAL)."""
    from studio_regress import diffusion_mini as DM
    if cell.get("error"):
        return True, float("inf")
    findings = DM.b2b_findings(cell) + [(k, d) for k, d, *_ in DM.race_findings(cell)]
    flagged = any(k == "FIRST_WAIT" and "FIRST_WAIT" in kinds or
                  k == "IN_REQUEST" and "IN_REQUEST" in kinds and str(d).startswith("gc (")
                  for k, d, *_ in findings)
    b = cell.get("b2b") or cell.get("race") or {}
    reqs = b.get("requests") or []
    excess = 0.0
    if "FIRST_WAIT" in kinds:
        steady = b.get("steady_ms")
        autos = [e for e in b.get("events") or [] if e.get("kind") == "gc_auto"]
        for r in reqs[1:]:
            v = r.get("first_step_ms")
            if steady is None or v is None:
                continue
            if any(e["t0"] < r["t0"] + v and e["t1"] > r["t0"] for e in autos):
                continue
            excess = max(excess, v - steady)
    if "IN_REQUEST" in kinds:
        tot = 0.0
        for e in b.get("events") or []:
            if e.get("kind") != "gc" or e.get("request_thread"):
                continue
            for i, r in enumerate(reqs):
                if not _overlaps(e, r):
                    continue
                prev_t1 = reqs[i - 1]["t1"] if i else None
                if (r.get("gap_before_s") or 0) > 0 and prev_t1 is not None and prev_t1 <= e["t0"] < r["t0"]:
                    continue
                tot += min(e["t1"], r["t1"]) - max(e["t0"], r["t0"])
        excess = max(excess, tot)
    return flagged, round(excess, 1)


def timing_decision(base_runs: list, head_runs: list) -> tuple:
    """(verdict, why) from the recheck runs, each (flagged, excess ms): FAIL only when head flagged in >= 2 of 3 runs,
    base in 0 of 3, and head's median excess is over base's maximum; ADVISORY otherwise."""
    hf = sum(1 for f, _ in head_runs if f)
    bf = sum(1 for f, _ in base_runs if f)
    hmed = statistics.median([x for _, x in head_runs]) if head_runs else 0.0
    bmax = max([x for _, x in base_runs] or [0.0])
    why = (f"recheck {len(head_runs)}+{len(base_runs)} runs: head flagged {hf}/{len(head_runs)}, base "
           f"{bf}/{len(base_runs)}; head median excess {hmed:.0f} ms vs base max {bmax:.0f} ms")
    need = 2 if len(head_runs) >= 3 else len(head_runs)
    if head_runs and hf >= need and bf == 0 and hmed > bmax:
        return "FAIL", why
    return "ADVISORY", why


# ---------------------------------------------------------------- running the suite

def suite_cmd(py_driver: str, src: Path, out: Path, py: str, families: str, cells: str, jobs: int, threads: int,
              tier: str) -> list:
    cmd = [py_driver, str(SUITE), "--src", str(src), "--out", str(out), "--tier", tier, "--jobs", str(jobs),
           "--threads", str(threads), "--python", py]
    if families:
        cmd += ["--families", families]
    if cells:
        cmd += ["--cells", cells]
    return cmd


def run_logged(cmd: list, env: dict, logf: Path) -> int:
    logf.parent.mkdir(parents = True, exist_ok = True)
    with open(logf, "w") as fh:
        return subprocess.run(cmd, env = env, stdout = fh, stderr = subprocess.STDOUT).returncode


def timing_cell_ids(tier: str) -> tuple:
    from studio_regress.dmini import cells as CELLS
    src = CELLS.CPU_CELLS if tier == "cpu" else CELLS.GPU_CELLS
    timing = [c["id"] for c in src if c.get("b2b") or (c.get("race") or {}).get("kind") == "req"]
    other = [c["id"] for c in src if c["id"] not in timing]
    return other, timing


def timing_cells_present(families: list, tier: str, timing: list) -> list:
    from studio_regress.dmini import cells as CELLS
    src = {c["id"]: c for c in (CELLS.CPU_CELLS if tier == "cpu" else CELLS.GPU_CELLS)}
    return [(f, c) for f in families for c in timing if not src[c].get("families") or f in src[c]["families"]]


def merge_side(side: Path, extra: Path, tier: str) -> None:
    """Fold the timing phase's results (``extra``) into ``side``: cells appended per family, arrays moved next to the
    others (compare reads side/<family>/<cell>/), absolute findings recomputed."""
    from studio_regress import diffusion_mini as DM
    doc = json.loads((side / "results.json").read_text())
    if not (extra / "results.json").exists():
        return
    ext = json.loads((extra / "results.json").read_text())
    if ext.get("error"):
        doc["error"] = f"timing phase: {ext['error']}"
    by = {fr["family"]: fr for fr in doc.get("families") or []}
    for fr in ext.get("families") or []:
        cur = by.get(fr["family"])
        if cur is None:
            by[fr["family"]] = fr
            continue
        cur["cells"] = (cur.get("cells") or []) + (fr.get("cells") or [])
        cur["skipped"] = (cur.get("skipped") or []) + (fr.get("skipped") or [])
        if fr.get("rc") not in (0, None) and cur.get("rc") in (0, None):
            cur["rc"] = fr["rc"]
        if fr.get("build_error") and not cur.get("build_error"):
            cur["build_error"] = fr["build_error"]
        for c in fr.get("cells") or []:
            s, d = extra / fr["family"] / c["cell"], side / fr["family"] / c["cell"]
            if s.is_dir() and not d.exists():
                d.parent.mkdir(parents = True, exist_ok = True)
                shutil.move(str(s), str(d))
    doc["families"] = sorted(by.values(), key = lambda r: r["family"])
    doc["absolute"] = DM.absolute_checks(doc["families"], tier)
    doc["s"] = round((doc.get("s") or 0) + (ext.get("s") or 0), 1)
    (side / "results.phase1.json").write_text((side / "results.json").read_text())
    (side / "results.json").write_text(json.dumps(doc, indent = 1))


def longest_first(families: list) -> list:
    """Families in descending order of their last measured worker time (ROOT/durations.json, else the order given):
    the pool starts the slowest ones first, so one long family does not start last and set the wall time."""
    try:
        dur = json.loads((ROOT / "durations.json").read_text())
    except Exception:  # noqa: BLE001
        dur = {}
    return sorted(families, key = lambda f: -float(dur.get(f, 0.0)))


def record_durations(side_dirs: list) -> None:
    """Keep each family's worker seconds (max over the sides given) for longest_first."""
    try:
        dur = json.loads((ROOT / "durations.json").read_text())
    except Exception:  # noqa: BLE001
        dur = {}
    seen = {}
    for d in side_dirs:
        try:
            doc = json.loads((Path(d) / "results.phase1.json" if (Path(d) / "results.phase1.json").exists()
                              else Path(d) / "results.json").read_text())
        except Exception:  # noqa: BLE001
            continue
        for fr in doc.get("families") or []:
            if isinstance(fr.get("s"), (int, float)):
                seen[fr["family"]] = max(seen.get(fr["family"], 0.0), float(fr["s"]))
    if seen:
        dur.update(seen)
        ROOT.mkdir(parents = True, exist_ok = True)
        (ROOT / "durations.json").write_text(json.dumps(dur, indent = 1, sort_keys = True))


def run_cpu(bt: Path, ht: Path, out: Path, py: str, families: list, cells: str, jobs: int, threads: int,
            env: dict, map_env: bool) -> int:
    """Phase 1: non-timing cells, both sides at once. Phase 2: timing cells, one at a time, base then head."""
    from studio_regress import diffusion_mini as DM
    families = longest_first(families)
    fam_csv = ",".join(families)
    other, timing = timing_cell_ids("cpu")
    if cells:
        want = set(cells.split(","))
        other, timing = [c for c in other if c in want], [c for c in timing if c in want]
    t0 = time.time()
    # one tiny build for both sides (cached across PRs): two sides building the same copy at once would race
    fams = DM.family_list(fam_csv, "cpu")
    tiny = DM.ensure_tiny(fams, py, str(bt.resolve()), {**env, "PYTHONDONTWRITEBYTECODE": "1"})
    bad = {k: v for k, v in tiny.items() if str(v).startswith("ERROR")}
    log(f"tiny copies ready in {time.time() - t0:.0f} s ({len(tiny)} families"
        + (f", build errors {sorted(bad)}" if bad else "") + ")")
    penv = {**env, **({"PYTHONPROFILEIMPORTTIME": "1"} if map_env else {})}
    rcs = {}
    if other:
        t1 = time.time()
        with cf.ThreadPoolExecutor(2) as ex:
            futs = {ex.submit(run_logged, suite_cmd(sys.executable, tr, out / side, py, fam_csv, ",".join(other), jobs,
                                                    threads, "cpu"), penv, out / f"{side}.phase1.log"): side
                    for side, tr in (("before", bt), ("after", ht))}
            for fu in cf.as_completed(futs):
                rcs[futs[fu]] = fu.result()
        log(f"phase 1 (non-timing cells, both sides at once, {jobs} workers each): {time.time() - t1:.0f} s, exits {rcs}")
    present = timing_cells_present(families, "cpu", timing)
    if present:
        t2 = time.time()
        tf = ",".join(sorted({f for f, _ in present}))
        tc = ",".join(sorted({c for _, c in present}))
        for side, tr in (("before", bt), ("after", ht)):
            rc = run_logged(suite_cmd(sys.executable, tr, out / "timing" / side, py, tf, tc, 1, threads, "cpu"), penv,
                            out / f"{side}.timing.log")
            rcs[side] = rcs.get(side, 0) or rc
            if other:
                merge_side(out / side, out / "timing" / side, "cpu")
            else:
                shutil.copytree(out / "timing" / side, out / side, dirs_exist_ok = True)
        log(f"phase 2 (timing cells {tc} on {tf}, one at a time): {time.time() - t2:.0f} s")
    if any(rcs.values()):
        log(f"VOID: side exits {rcs}")
        return 2
    record_durations([out / "before", out / "after"])
    res = DM.compare_sides(out / "before", out / "after")
    print(f"{res['verdict']}: {res['note']}")
    (out / "verdict.json").write_text(json.dumps({k: v for k, v in res.items() if k != "summary"}, indent = 1))
    return {"FAIL_HEAD": 1, "VOID": 2}.get(res["verdict"], 0)


def recheck_settled(base_runs: list, head_runs: list):
    """The decision once it can no longer change (early stop), else None: base flagged once, or head clean twice,
    already rules out a FAIL."""
    if any(f for f, _ in base_runs) or sum(1 for f, _ in head_runs if not f) >= 2:
        return timing_decision(base_runs, head_runs)
    return None


def recheck(timing: dict, bt: Path, ht: Path, out: Path, py: str, threads: int, env: dict, tier: str) -> dict:
    """Rerun the timing-only cells alone (all of them in one worker pass per run, one family at a time), up to
    RECHECK_RUNS times per side, interleaved B H H B B H; a cell stops as soon as its verdict cannot change.
    Returns {(family, cell): {"verdict": FAIL | ADVISORY | VOID, "why": str, "runs": {...}}}."""
    res = {}
    runs = {key: {"before": [], "after": []} for key in timing}
    kinds = {key: {f["flag"] for f in fs} for key, fs in timing.items()}
    t0 = time.time()
    for k, side in enumerate(RECHECK_ORDER):
        open_ = sorted(key for key in timing if key not in res)
        if not open_:
            break
        fams = ",".join(sorted({f for f, _ in open_}))
        cells = ",".join(sorted({c for _, c in open_}))
        d = out / "recheck" / f"{k}_{side}"
        shutil.rmtree(d, ignore_errors = True)
        rc = run_logged(suite_cmd(sys.executable, bt if side == "before" else ht, d, py, fams, cells, 1, threads, tier),
                        env, out / "recheck" / f"{k}_{side}.log")
        try:
            doc = json.loads((d / "results.json").read_text())
        except Exception:  # noqa: BLE001
            doc = {}
        for key in open_:
            fr = next((x for x in doc.get("families") or [] if x["family"] == key[0]), None) or {}
            cell = next((c for c in fr.get("cells") or [] if c["cell"] == key[1]), None)
            if cell is None:
                res[key] = {"verdict": "VOID", "runs": runs[key],
                            "why": f"run {k} ({side}) produced no {key[0]}/{key[1]} record (exit {rc}; "
                                   f"{out / 'recheck' / f'{k}_{side}.log'})"}
                continue
            runs[key][side].append(timing_measure(cell, kinds[key]))
            done = recheck_settled(runs[key]["before"], runs[key]["after"])
            if done is None and k == len(RECHECK_ORDER) - 1:
                done = timing_decision(runs[key]["before"], runs[key]["after"])
            if done is not None:
                res[key] = {"verdict": done[0], "why": done[1] + f" (after {k + 1} runs, {time.time() - t0:.0f} s)",
                            "runs": runs[key]}
                log(f"recheck {key[0]}/{key[1]}: {res[key]['verdict']}: {res[key]['why']}")
    return res


# ---------------------------------------------------------------- main

def run_suite(a, bt: Path, ht: Path, out: Path, py: str, fams: list, env: dict, full: bool) -> int:
    """Both sides + compare; writes out/verdict.json. Exit as ``diffusion_mini.py ab``: 0, 1 FAIL_HEAD, 2 VOID."""
    if a.tier == "cpu":
        try:
            return run_cpu(bt, ht, out, py, fams, a.cells, a.jobs, a.threads, env, map_env = full)
        except Exception as e:  # noqa: BLE001
            log(f"suite setup failed: {type(e).__name__}: {e}")
            return 2
    cmd = [sys.executable, str(SUITE), "ab", "--base", str(bt), "--head", str(ht), "--out", str(out), "--tier", a.tier,
           "--jobs", str(a.jobs), "--threads", str(a.threads), "--python", py, "--families", ",".join(fams)]
    if a.cells:
        cmd += ["--cells", a.cells]
    log(" ".join(cmd))
    return subprocess.run(cmd, env = env).returncode


def selection(a, repo, base_sha, head_sha, bt, ht, families_all) -> tuple:
    if a.families:
        return [f for f in a.families.split(",") if f], ["--families given"]
    if a.all_families or a.tier != "cpu":
        return families_all, ["--all-families" if a.all_families else f"{a.tier} tier: every family"]
    try:
        changed = changed_files(bt, ht)
    except Exception as e:  # noqa: BLE001
        return families_all, [f"changed files unknown ({type(e).__name__}: {e}): every family"]
    (bs, be, bn), (hs, he, hn) = tree_scan(bt), tree_scan(ht)
    edges = {k: be.get(k, set()) | he.get(k, set()) for k in set(be) | set(he)}
    named = {k: bn.get(k, set()) | hn.get(k, set()) for k in set(bn) | set(hn)}
    fmap = pick_map(load_maps([ROOT / "family_maps"]), bs)
    fams, why = select_families(changed, fmap, bs, hs, families_all, named, edges)
    if fmap:
        why.insert(0, f"map {Path(fmap['_path']).name} (tree {fmap['tree'][:10]}, {fmap.get('generated')}); "
                      f"{len(changed)} changed file(s)")
    return fams, why


def main(argv = None) -> int:
    p = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    p.add_argument("--pr", type = int)
    p.add_argument("--repo", default = "unslothai/unsloth")
    p.add_argument("--base", help = "base sha (instead of --pr's merge base)")
    p.add_argument("--head", help = "head sha (instead of --pr's head)")
    p.add_argument("--tier", default = "cpu", choices = ("cpu", "gpu"))
    p.add_argument("--families", default = "", help = "run exactly these families (no selection)")
    p.add_argument("--all-families", action = "store_true", help = "skip the changed-file selection")
    p.add_argument("--cells", default = "")
    p.add_argument("--jobs", type = int, default = max(2, min(8, (os.cpu_count() or 8) // 24)),
                   help = "family workers per side (both sides run at once)")
    p.add_argument("--threads", type = int, default = 2)
    p.add_argument("--python", default = "")
    p.add_argument("--out", default = "")
    p.add_argument("--no-recheck", action = "store_true", help = "timing-only flags block on the first run (old rule)")
    p.add_argument("--select-only", action = "store_true", help = "print the family selection and exit")
    p.add_argument("--build-map", action = "store_true",
                   help = "run every family of --base (or --head) once with import tracing; write dmini/family_map.json")
    p.add_argument("--enforce-race", action = "store_true",
                   default = os.environ.get("DMINI_GATE_ENFORCE_RACE", "0") == "1",
                   help = "race_req flags block (default: advisory)")
    a = p.parse_args(argv)
    t0 = time.time()
    from studio_regress import diffusion_mini as DM
    families_all = [f.name for f in DM.family_list("", a.tier)]
    try:
        if a.pr and not (a.base and a.head):
            mb, hd = resolve_pr(a.pr, a.repo)
            base_sha, head_sha = a.base or mb, a.head or hd
        elif a.base and (a.head or a.build_map):
            base_sha, head_sha = a.base, a.head or a.base
        else:
            p.error("--pr N, or --base SHA --head SHA")
        base_sha, head_sha = full_sha(a.repo, base_sha), full_sha(a.repo, head_sha)
        log(f"base {base_sha[:12]} (merge base), head {head_sha[:12]}")
        bt, ht = tree(a.repo, base_sha), tree(a.repo, head_sha)
        if a.build_map:
            return build_map_cmd(a, bt, base_sha, families_all)
        fams, why = selection(a, a.repo, base_sha, head_sha, bt, ht, families_all)
        log(f"families ({len(fams)} of {len(families_all)}): {', '.join(fams)}")
        for w in why:
            log(f"  {w}")
        if why and why[-1].startswith("no CPU worker can reach the change") and not a.cells and a.tier == "cpu":
            # a smoke check only: nothing the change touches runs on a CPU worker, so neither can a timing cell move
            a.cells = ",".join(timing_cell_ids("cpu")[0])
            log("  sentinel smoke check: non-timing cells only")
        if a.select_only:
            print(json.dumps({"families": fams, "reasons": why}))
            return 0
        py = studio_python(a.python, ht)
        still = ensure_extras(py)
        if still:
            log(f"could not install {still}: the families that need them will show as UNTESTED / VOID")
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        log(f"VOID: setup failed: {type(e).__name__}: {e}")
        print("VOID")
        return 2
    out = Path(a.out) if a.out else ROOT / "runs" / f"{a.pr or 'x'}_{base_sha[:10]}_{head_sha[:10]}_{a.tier}"
    out.mkdir(parents = True, exist_ok = True)
    env = {**os.environ, "OMP_NUM_THREADS": str(a.threads), "MKL_NUM_THREADS": str(a.threads), "WORKSPACE": str(WS)}
    if a.tier == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    full = sorted(fams) == sorted(families_all) and not a.cells
    marker = out / ".gate_started"   # same filesystem clock as verdict.json: a verdict older than it is stale
    marker.write_text(str(time.time()))
    rc = run_suite(a, bt, ht, out, py, fams, env, full)
    suite_s = time.time() - t0
    vpath = out / "verdict.json"
    # exit 2 with a fresh verdict.json is a VOID verdict (reported below with its untested families); exit 2 with a
    # verdict.json older than this run is a side that did not complete
    if rc not in (0, 1, 2) or not vpath.exists() or (rc == 2 and vpath.stat().st_mtime < marker.stat().st_mtime):
        log(f"VOID: diffusion_mini exit {rc}, no verdict ({suite_s / 60:.1f} min); logs under {out}")
        print("VOID")
        return 2
    if full and a.tier == "cpu":
        try:
            m = build_map([out / "before", out / "timing" / "before"], bt, base_sha, families_all)
            if len(m["families"]) == len(families_all):
                (ROOT / "family_maps").mkdir(parents = True, exist_ok = True)
                (ROOT / "family_maps" / f"{base_sha[:12]}.json").write_text(json.dumps(m))
                log(f"family map refreshed from this run's base side: {ROOT / 'family_maps' / (base_sha[:12] + '.json')}")
        except Exception as e:  # noqa: BLE001
            log(f"family map not refreshed: {type(e).__name__}: {e}")
    v = json.loads(vpath.read_text())
    lines, void = untested(out, v.get("flags") or [])
    for line in lines:
        print(line)
    flagged = [f for f in v.get("flags") or [] if f["flag"] in DM.BLOCKING]
    advisory = [] if a.enforce_race else [f for f in flagged if f["cell"] in ADVISORY_CELLS]
    blocking = [f for f in flagged if f not in advisory]
    for f in advisory:
        print(f"ADVISORY (not blocking until validated on a GPU): {f['family']}/{f['cell']} {f['flag']}: "
              f"{f['detail'][:300]}")
    timing, hard = ({}, blocking) if a.no_recheck else split_blocking(blocking)
    rechecked = {}
    if timing and not hard:
        log(f"{len(timing)} cell(s) with timing-only flags: rechecking each alone, {RECHECK_RUNS} runs per side "
            f"interleaved ({', '.join(f'{k[0]}/{k[1]}' for k in sorted(timing))})")
        rechecked = recheck(timing, bt, ht, out, py, a.threads, env, a.tier)
        (out / "recheck.json").write_text(json.dumps({f"{k[0]}/{k[1]}": v_ for k, v_ in rechecked.items()}, indent = 1))
    elif timing:
        log(f"timing-only cell(s) not rechecked: the run already FAILs on counter flags "
            f"({', '.join(f'{k[0]}/{k[1]}' for k in sorted(timing))} reported below)")
        hard = blocking
        timing = {}
    for key, r in sorted(rechecked.items()):
        if r["verdict"] == "ADVISORY":
            fs = timing[key]
            kinds = ", ".join(f"{sum(f['flag'] == k for f in fs)} x {k}" for k in sorted({f["flag"] for f in fs}))
            print(f"ADVISORY (timing-only, did not hold on recheck): {key[0]}/{key[1]}: first run {kinds}, e.g. "
                  f"{fs[0]['detail'][:200]}; {r['why']}")
    held = [f for key, r in rechecked.items() if r["verdict"] == "FAIL" for f in timing[key]]
    rvoid = [f"{k[0]}/{k[1]}: {r['why']}" for k, r in rechecked.items() if r["verdict"] == "VOID"]
    blocking = hard + held
    wall = time.time() - t0
    sel = f"{len(fams)} of {len(families_all)} families"
    if blocking:
        print(f"FAIL: {len(blocking)} blocking flag(s), {v.get('note')}, {sel} ({wall / 60:.1f} min)")
        for f in blocking:
            extra = next((f" [{r['why']}]" for k, r in rechecked.items() if k == (f["family"], f["cell"])), "")
            print(f"  {f['family']}/{f['cell']} {f['flag']}: {f['detail'][:300]}{extra}")
        print(f"table: {out / 'after' / 'diff.md'}")
        return 1
    if rvoid:
        print(f"VOID: a timing recheck did not run: {'; '.join(rvoid)} ({wall / 60:.1f} min)")
        return 2
    if void:
        print(f"VOID: families never compared (every cell failed on BOTH sides, or no tiny copy): {', '.join(void)}; "
              f"fix the setup (a missing dependency?) and rerun ({wall / 60:.1f} min)")
        return 2
    if v.get("verdict") == "VOID":
        print(f"VOID: {v.get('note')} ({wall / 60:.1f} min)")
        return 2
    note = f"; {len(lines)} cell(s) UNTESTED (failed on both sides), see above" if lines else ""
    verdict = v.get("verdict")
    if verdict == "FAIL_HEAD":   # every blocking flag was timing-only and did not hold on recheck
        verdict = ("DIVERGED" if any(f["flag"] == "OUTPUT" for f in v.get("flags") or []) else "SAME") + \
            " (timing flags advisory after recheck)"
    print(f"PASS: {verdict} {v.get('note')}{note}, {sel} ({wall / 60:.1f} min); table: {out / 'after' / 'diff.md'}")
    return 0


def build_map_cmd(a, bt: Path, sha: str, families_all: list) -> int:
    """Run every CPU family of one tree once (non-timing and timing cells) with import tracing and write the map."""
    py = studio_python(a.python, bt)
    ensure_extras(py)
    out = Path(a.out) if a.out else ROOT / "map_runs" / sha[:12]
    shutil.rmtree(out, ignore_errors = True)
    env = {**os.environ, "OMP_NUM_THREADS": str(a.threads), "MKL_NUM_THREADS": str(a.threads), "WORKSPACE": str(WS),
           "CUDA_VISIBLE_DEVICES": "", "PYTHONPROFILEIMPORTTIME": "1"}
    rc = run_logged(suite_cmd(sys.executable, bt, out, py, ",".join(families_all), "", a.jobs, a.threads, "cpu"), env,
                    out.parent / f"{sha[:12]}.log")
    m = build_map([out], bt, sha, families_all)
    missing = [f for f in families_all if f not in m["families"]]
    REPO_MAP.write_text(json.dumps(compact_map(m), indent = 0, sort_keys = True))
    log(f"suite exit {rc}; wrote {REPO_MAP} ({len(m['families'])} families, {len(m['signatures'])} files)"
        + (f"; no log for {missing}" if missing else ""))
    return 0 if rc == 0 and not missing else 2


if __name__ == "__main__":
    sys.exit(main())
