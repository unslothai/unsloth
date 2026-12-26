#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Refresh / export the vendored family configs (configs/__init__.py has the layout).

    python studio_regress/dmini/configs/vendor.py snapshot [--from CFG_DIR]   # Hub (HF_TOKEN for gated) -> configs/
    python studio_regress/dmini/configs/vendor.py list                         # repos, class, licence, families
    python studio_regress/dmini/configs/vendor.py pin                          # public Hub revision per repo, verified
    python studio_regress/dmini/configs/vendor.py export --dest DIR [--classes permissive] [--with-files]

What is kept per repo (the digest in tiny.py covers every *.json of the snapshot, so every .json stays and a vendored
build has the same digest as a Hub one): every .json file (minus *.index.json), plus every file of the subfolders a
family copies or builds from (Comp.source or the component name: tokenizers, spiece.model, merges, chat templates),
plus the whole repo when a Comp.source points at it (HiDream's Llama). Weights and *.index.json never.

Redistribution classes (model card licence + gating, checked 2026-12-06; a public copy should carry only
``permissive``; anything else is the repo owner's decision):
  permissive  Apache-2.0 / MIT / OpenMDW, not gated
  notice      redistributable with the licence text and its use restrictions attached (OpenRAIL++-M, Llama 3.1)
  restricted  non-commercial, territory- or revenue-limited community licences
  gated       click-through on the Hub (whatever the licence)

``export`` writes a self-contained harness copy (studio_regress/diffusion_mini.py, dmini_gate.py, dmini/ with
family_map.json, tiny_make.py and the
configs of the chosen classes) for a repository that cannot read this one, e.g. a CI checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SR = HERE.parents[1]            # studio_regress/
SCRIPTS = SR.parent             # the dir holding studio_regress/ and tiny_make.py
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

LICENCES = {   # repo -> (licence, class)
    "black-forest-labs/FLUX.1-schnell": ("apache-2.0", "gated"),
    "black-forest-labs/FLUX.1-Kontext-dev": ("flux-1-dev-non-commercial-license", "gated"),
    "black-forest-labs/FLUX.2-klein-4B": ("apache-2.0", "permissive"),
    "black-forest-labs/flux-3-image-klein": ("flux-kommunity-license (non-commercial)", "gated"),
    "black-forest-labs/flux-3-image-klein-base": ("flux-kommunity-license (non-commercial)", "gated"),
    "krea/Krea-2-Turbo": ("krea-2-community-license", "gated"),
    "ideogram-ai/ideogram-4-fp8": ("ideogram-4-non-commercial", "gated"),
    "Lightricks/LTX-2.5-Diffusers": ("ltx-2.x-community-license-agreement", "gated"),
    "Tongyi-MAI/Z-Image-Turbo": ("apache-2.0", "permissive"),
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers": ("apache-2.0", "permissive"),
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": ("apache-2.0", "permissive"),
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers": ("apache-2.0", "permissive"),
    "lodestones/Chroma1-HD": ("apache-2.0", "permissive"),
    "Alpha-VLLM/Lumina-Image-2.0": ("apache-2.0", "permissive"),
    "Qwen/Qwen-Image": ("apache-2.0", "permissive"),
    "Qwen/Qwen-Image-Edit-2511": ("apache-2.0", "permissive"),
    "OpenMOSS-Team/MOSS-Image-SFT": ("apache-2.0", "permissive"),
    "HiDream-ai/HiDream-I1-Full": ("mit", "permissive"),
    "nvidia/Cosmos3-Nano": ("openmdw-1.1", "permissive"),
    "stabilityai/stable-diffusion-xl-base-1.0": ("openrail++ (CreativeML Open RAIL++-M)", "notice"),
    "unsloth/Meta-Llama-3.1-8B-Instruct": ("llama3.1 community license", "notice"),
    "Qwen/Qwen-Image-2.1": ("qwen-research (non-commercial)", "restricted"),
    "MiniMaxAI/MiniMax-H3": ("minimax-h3-community-license (territory-limited)", "restricted"),
    "MiniMaxAI/MiniMax-H3-Image": ("minimax-h3-image-community-license (territory-limited)", "restricted"),
    "hunyuanvideo-community/HunyuanImage-2.1-Diffusers": ("tencent-hunyuan-community (excludes EU, UK, KR)", "restricted"),
    "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v": ("other (Tencent Hunyuan community)", "restricted"),
    "Lightricks/LTX-2": ("ltx-2-community-license-agreement (revenue-limited)", "restricted"),
}
SKIP = (".index.json", ".safetensors", ".bin", ".pth", ".gguf", ".pt", ".ckpt", ".onnx")
# Harness files an export carries (relative to SCRIPTS); dmini/ minus the replay / remote / bisect drivers.
EXPORT_SKIP = ("replay.py", "bisect_nondet.py", "remote_job.py")


def _families() -> dict:
    from studio_regress.dmini import families  # noqa: F401
    from studio_regress.dmini.tiny import FAMILIES
    return FAMILIES


# Upstream example / UI workflow files some repos ship beside their configs: nothing loads them.
NOT_CONFIG = ("workflow",)


def _files(d: Path) -> list:
    return [p for p in sorted(d.rglob("*")) if p.is_file() and ".cache" not in p.parts
            and not p.name.startswith(".") and not p.name.endswith(SKIP)
            and not any(w in p.name.lower() for w in NOT_CONFIG)]


def needed(src_root: Path) -> dict:
    """{repo: {relpath: abs path}} kept from a Hub snapshot under src_root (<repo__>/...)."""
    out: dict = {}
    for f in _families().values():
        for r in (f.repo, *f.extra_repos):
            d = src_root / r.replace("/", "__")
            out.setdefault(r, {}).update({str(p.relative_to(d)): p for p in _files(d) if p.suffix == ".json"})
        root = src_root / f.repo.replace("/", "__")
        for cname, comp in f.components.items():
            src = comp.source or cname
            if os.path.isabs(src):   # a whole other repo (cfg_dir(repo) path): keep all of it
                repo = next(r for r in f.extra_repos if r.replace("/", "__") == Path(src).name)
                d = src_root / Path(src).name
                out[repo].update({str(p.relative_to(d)): p for p in _files(d)})
            else:
                sub = root / src
                if not sub.is_dir():
                    raise SystemExit(f"{f.name}.{cname}: {sub} missing from the snapshot")
                out[f.repo].update({str(p.relative_to(root)): p for p in _files(sub)})
    return out


def snapshot(src_root: Path) -> dict:
    from studio_regress.dmini import configs as C
    fams = _families()
    keep = needed(src_root)
    missing = sorted(set(keep) - set(LICENCES))
    if missing:
        raise SystemExit(f"no licence class for {missing}: add them to LICENCES first")
    for r in keep:   # rewrite every repo dir from scratch
        shutil.rmtree(C.repo_dir(r), ignore_errors = True)
    C.BLOBS.mkdir(exist_ok = True)
    used = set()
    repos = {}
    for r, files in sorted(keep.items()):
        ent = {}
        for rel, p in sorted(files.items()):
            data = p.read_bytes()
            h = hashlib.sha256(data).hexdigest()
            blob = len(data) > C.BLOB_MIN
            if blob:
                bp = C.BLOBS / f"{h}.xz"
                if not bp.exists():
                    bp.write_bytes(lzma.compress(data, preset = 9 | lzma.PRESET_EXTREME))
                used.add(bp.name)
            else:
                dst = C.repo_dir(r) / rel
                dst.parent.mkdir(parents = True, exist_ok = True)
                dst.write_bytes(data)
            ent[rel] = {"sha256": h, "size": len(data), "blob": blob}
        C.repo_dir(r).mkdir(parents = True, exist_ok = True)
        lic, cls = LICENCES[r]
        repos[r] = {"licence": lic, "class": cls, "families": sorted(n for n, f in fams.items()
                                                                     if r in (f.repo, *f.extra_repos)),
                    "files": ent}
    for bp in C.BLOBS.glob("*.xz"):
        if bp.name not in used:
            bp.unlink()
    doc = {"version": 1, "note": "written by vendor.py snapshot; do not edit by hand", "repos": repos}
    C.MANIFEST.write_text(json.dumps(doc, indent = 1, sort_keys = True) + "\n")
    C._CACHE.clear()
    return doc


def pin(workers: int = 8) -> dict:
    """For every repo: its current public Hub revision, kept in the manifest only if EVERY vendored file fetched
    anonymously from that revision matches its sha256 (gated repos answer 401 and get no revision). {repo: status}."""
    import concurrent.futures as cf
    import urllib.request
    from huggingface_hub import HfApi
    from studio_regress.dmini import configs as C
    api = HfApi()
    m = json.loads(C.MANIFEST.read_text())
    out = {}
    for repo, e in sorted(m["repos"].items()):
        e.pop("revision", None)
        try:
            rev = api.model_info(repo, token = False).sha
        except Exception as ex:  # noqa: BLE001
            out[repo] = f"no public revision ({type(ex).__name__})"
            continue

        def ok(item):
            rel, f = item
            try:
                req = urllib.request.Request(C._url(repo, rev, rel), headers = {"User-Agent": "dmini-ci"})
                with urllib.request.urlopen(req, timeout = 60) as r:
                    return hashlib.sha256(r.read()).hexdigest() == f["sha256"]
            except Exception:  # noqa: BLE001
                return False
        with cf.ThreadPoolExecutor(workers) as ex:
            good = sum(ex.map(ok, e["files"].items()))
        if good == len(e["files"]):
            e["revision"] = rev
            out[repo] = f"pinned {rev[:12]} ({good} files)"
        else:
            out[repo] = f"not pinned: {good}/{len(e['files'])} files match revision {rev[:12]} anonymously"
    C.MANIFEST.write_text(json.dumps(m, indent = 1, sort_keys = True) + "\n")
    C._CACHE.clear()
    return out


def family_classes() -> dict:
    """{family: (tier, worst class over its repos)}."""
    from studio_regress.dmini import configs as C
    order = ["permissive", "notice", "restricted", "gated"]
    m = C.manifest()["repos"]
    out = {}
    for n, f in _families().items():
        cls = [m.get(r, {}).get("class", "gated") for r in (f.repo, *f.extra_repos)]
        out[n] = ("gpu" if (f.needs_gpu or f.tier == "gpu") else "cpu", max(cls, key = order.index))
    return out


def export(dest: Path, classes: set, with_files: bool = False) -> dict:
    """The harness + the manifest of the chosen classes. Without ``with_files`` (the CI copy) no config bytes are
    copied: each exported repo must have a pinned public revision and is fetched at run time (configs.fetch)."""
    from studio_regress.dmini import configs as C
    dest = Path(dest)
    sr = dest / "studio_regress"
    shutil.rmtree(sr, ignore_errors = True)
    (sr / "dmini").mkdir(parents = True)
    shutil.copy2(SR / "__init__.py", sr / "__init__.py")
    shutil.copy2(SR / "diffusion_mini.py", sr / "diffusion_mini.py")
    shutil.copy2(SR / "dmini_gate.py", sr / "dmini_gate.py")   # the family selection ci_shard.py reuses
    shutil.copy2(SCRIPTS / "tiny_make.py", dest / "tiny_make.py")
    for p in sorted((SR / "dmini").iterdir()):
        if p.is_file() and p.suffix in (".py", ".json") and not p.name.startswith("test_") \
                and p.name not in EXPORT_SKIP:   # .json: family_map.json (file -> family map)
            shutil.copy2(p, sr / "dmini" / p.name)
    shutil.copytree(SR / "dmini" / "assets", sr / "dmini" / "assets")
    cdst = sr / "dmini" / "configs"
    (cdst / "blobs").mkdir(parents = True)
    shutil.copy2(C.HERE / "__init__.py", cdst / "__init__.py")
    shutil.copy2(C.HERE / "vendor.py", cdst / "vendor.py")
    m = C.manifest()
    repos = {r: e for r, e in m["repos"].items() if e["class"] in classes}
    for r, e in repos.items():
        if not with_files:
            if not e.get("revision"):
                raise SystemExit(f"{r}: no pinned public revision (vendor.py pin), cannot export it without files")
            continue
        if C.repo_dir(r).is_dir():
            shutil.copytree(C.repo_dir(r), cdst / C.repo_dir(r).name)
        for f in e["files"].values():
            if f["blob"]:
                shutil.copy2(C.BLOBS / f"{f['sha256']}.xz", cdst / "blobs" / f"{f['sha256']}.xz")
    if not with_files:
        shutil.rmtree(cdst / "blobs")
    # every repo keeps its licence / class (so a skipped family names why); only exported ones keep files
    meta = {r: ({**e, "exported": True} if r in repos else {**e, "files": {}, "exported": False})
            for r, e in m["repos"].items()}
    (cdst / "manifest.json").write_text(json.dumps({**m, "repos": meta, "exported_classes": sorted(classes)},
                                                   indent = 1, sort_keys = True) + "\n")
    fc = family_classes()
    rev = subprocess.run(["git", "-C", str(SCRIPTS), "rev-parse", "HEAD"], capture_output = True,
                         text = True).stdout.strip()
    info = {"source_rev": rev, "classes": sorted(classes), "config_bytes": "in the copy" if with_files else
            "fetched at run time from the pinned public Hub revisions (manifest.json), sha256-checked",
            "families": {n: {"tier": t, "class": c, "vendored": c in classes} for n, (t, c) in sorted(fc.items())},
            "bytes": sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())}
    (dest / "VENDORED.json").write_text(json.dumps(info, indent = 1, sort_keys = True) + "\n")
    return info


def main(argv = None) -> int:
    p = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    sub = p.add_subparsers(dest = "cmd", required = True)
    s = sub.add_parser("snapshot")
    s.add_argument("--from", dest = "src", default = "",
                   help = "an existing Hub snapshot root (<repo__>/...); default: fetch with tiny.fetch_cfg "
                          "(DMINI_CFG_HUB=1, HF_TOKEN for gated repos) into $DMINI_ROOT/cfg")
    sub.add_parser("list")
    sub.add_parser("pin")
    e = sub.add_parser("export")
    e.add_argument("--dest", required = True)
    e.add_argument("--classes", default = "permissive")
    e.add_argument("--with-files", action = "store_true", help = "copy the config bytes too (default: manifest only)")
    a = p.parse_args(argv)
    if a.cmd == "snapshot":
        src = Path(a.src) if a.src else None
        if src is None:
            os.environ["DMINI_CFG_HUB"] = "1"
            from studio_regress.dmini import tiny
            for f in _families().values():
                for r in (f.repo, *f.extra_repos):
                    tiny.fetch_cfg(r)
            src = tiny.CFG
        doc = snapshot(src)
        print(f"{len(doc['repos'])} repos, "
              f"{sum(len(e['files']) for e in doc['repos'].values())} files -> {HERE}")
        return 0
    if a.cmd == "list":
        from studio_regress.dmini import configs as C
        for n, (tier, cls) in family_classes().items():
            f = _families()[n]
            print(f"{n:20s} {tier:4s} {cls:10s} {f.repo:58s} {C.manifest()['repos'].get(f.repo, {}).get('licence')}")
        return 0
    if a.cmd == "pin":
        for r, st in pin().items():
            print(f"{r:60s} {st}")
        return 0
    info = export(Path(a.dest), {c for c in a.classes.split(",") if c}, with_files = a.with_files)
    print(json.dumps(info, indent = 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
