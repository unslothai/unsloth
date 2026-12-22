#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Tiny random-weight copies of Studio's image / video families, built from each family's REAL configs.

    python studio_regress/dmini/tiny.py build [--only flux.1,wan2.2-ti2v-5b] [--force] [--src TREE]
    python studio_regress/dmini/tiny.py list
    python studio_regress/dmini/tiny.py path flux.1

Why not the hf-internal-testing tiny pipes: their VAEs have one block (scale factor 1-2), so a 256^2 render is a
65k-token joint attention (11 s per CPU render for a 1-layer FLUX) and their DiTs are 24-32 wide, under every
Studio lever's width gate (int8 needs >= 512-wide Linears). Here every family keeps its real architecture:
the real model_index / scheduler / tokenizer files, the real VAE block structure (so the 8x / 16x spatial and
4x temporal scale factors and latent channels are real), the real DiT patch size, in/out channels and head dim,
and a DiT with ``heads`` x real head_dim (default 4 x 128 = 512 wide: int8 / fp8 / fused kernels engage) and 1-2
layers of each block type. Text encoders are the real class shrunk by tiny_make.shrink_config to 64 wide, and
the DiT's context / pooled dims are wired to it.

Only configs, tokenizers and scheduler files are downloaded (``hf download --include '*.json' ...``, a few MB per
family, into $WORKSPACE/temp/diffusion_mini/cfg); never weights. Builds are deterministic (seed 0, bf16 files)
and cached under $WORKSPACE/temp/diffusion_mini/tiny/<family>-<digest>; the digest covers the spec, the source
config bytes and the diffusers / transformers versions, so base and head of an A/B read the very same files.

Random init: a few DiT output layers are zero-initialised by diffusers (proj_out, adaLN gates); a zero layer makes
every lever "bit-identical" for free, so every all-zero weight matrix is refilled from N(0, 0.02).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent
WS = Path(os.environ.get("WORKSPACE") or HERE.parents[1])


def _harness_on_path() -> None:
    """This harness's root (the dir holding studio_regress/ with dmini/) first on sys.path, $WORKSPACE appended after
    it: a workspace with its own older studio_regress (no dmini/) must not shadow the harness (worker.harness_on_path)."""
    root = str(HERE.parents[1])
    if sys.path[:1] != [root]:
        sys.path.insert(0, root)
    if str(WS) not in sys.path:
        sys.path.append(str(WS))

ROOT = Path(os.environ.get("DMINI_ROOT") or WS / "temp" / "diffusion_mini")
CFG = ROOT / "cfg"
TINY = ROOT / "tiny"
CODE_VERSION = 1
CFG_PATTERNS = ["*.json", "*.txt", "*.model", "*.tiktoken", "tokenizer*", "*/tokenizer*", "*/*.json", "*/*.txt",
                "*/*.model", "*/spiece.model", "*/vocab*", "*/merges*", "*.jinja", "*/*.jinja"]
CFG_SKIP_SUFFIXES = (".index.json", ".safetensors", ".bin", ".pth", ".gguf", ".pt", ".ckpt", ".onnx")


@dataclasses.dataclass
class Comp:
    """One pipeline component. kind: diffusers (a diffusers / in-tree model class from its real config +
    ``overrides``), transformers (real config shrunk by tiny_make.shrink_config to ``hidden`` + ``overrides``),
    copy (files copied verbatim: scheduler, tokenizer, processor)."""
    kind: str
    cls: Optional[str] = None
    overrides: dict = dataclasses.field(default_factory = dict)
    hidden: int = 64
    layers: int = 2
    heads: int = 4
    head_dim: int = 16
    intermediate: int = 128
    source: Optional[str] = None      # subfolder in the cfg snapshot (default: the component name)
    post: Optional[Callable] = None   # post(cfg_dict) -> cfg_dict, applied after overrides


@dataclasses.dataclass
class Fam:
    name: str                          # Studio family name (diffusion_families / video_families)
    kind: str                          # image | video
    repo: str                          # real repo the configs come from
    components: dict                   # component name -> Comp
    gen: dict = dataclasses.field(default_factory = dict)   # smallest render Studio accepts for this family
    load: dict = dataclasses.field(default_factory = dict)  # extra begin_load kwargs (family_override, ...)
    needs_gpu: bool = False            # CPU cannot run the family at all (bf16-only kernels, ...)
    tier: str = "cpu"                  # cpu: in the CPU subset; gpu: GPU subset only
    notes: str = ""
    model_index: Optional[dict] = None # replaces the real model_index.json (else copied, minus dropped components)
    env: dict = dataclasses.field(default_factory = dict)   # env every cell of this family needs (runner merges it)
    extra_repos: tuple = ()           # more config repos to fetch (a Comp.source may be an absolute cfg_dir path)
    skip: dict = dataclasses.field(default_factory = dict)   # cell id -> why Studio does not offer it here
    max_steps: int = 0                 # the family refuses more steps (MiniMax-H3-Image: 1-6)
    setup: Optional[Callable] = None  # setup(tiny_dir) in the worker process before the first load (runtime redirects)


FAMILIES: dict = {}


def fam(f: Fam) -> Fam:
    FAMILIES[f.name] = f
    return f


# ---------------------------------------------------------------- generic shrinking helpers

def vae_kl(n_blocks: int = 4, width: int = 32) -> dict:
    """AutoencoderKL-style VAE: same block count (scale factor), narrow channels."""
    return {"block_out_channels": [width] * n_blocks, "layers_per_block": 1, "norm_num_groups": 8}


def vae_wan(base_dim: int = 16) -> dict:
    return {"base_dim": base_dim, "decoder_base_dim": base_dim * 2, "num_res_blocks": 1}


def te_t5(hidden: int = 64) -> dict:
    return {"d_model": hidden, "d_ff": hidden * 2, "d_kv": 16, "num_heads": 4, "num_layers": 2,
            "num_decoder_layers": 0}


# ---------------------------------------------------------------- build

# DMINI_CFG_HUB=1: fetch from the Hub (HF_TOKEN for the gated repos) instead of the vendored copy in dmini/configs/
CFG_HUB = os.environ.get("DMINI_CFG_HUB", "0") == "1"


def _vendored(repo: str) -> bool:
    if CFG_HUB:
        return False
    from studio_regress.dmini import configs as VC   # noqa: E402
    return VC.has(repo)


def cfg_dir(repo: str) -> Path:
    if _vendored(repo):
        return ROOT / "cfg_vendored" / repo.replace("/", "__")
    return CFG / repo.replace("/", "__")


def fetch_cfg(repo: str, force: bool = False) -> Path:
    """Configs, tokenizers, scheduler files of the real repo (no weights): the vendored copy (dmini/configs, no Hub
    call, no token) unless DMINI_CFG_HUB=1. A repo not vendored here (an export without the gated / restricted
    classes) raises unless DMINI_CFG_HUB=1. Hub: huggingface_hub's API, not the `hf` CLI: the CLI's --include
    parsing changed across releases (one read the patterns as file names and fetched nothing, so a remote build came
    out without tokenizers)."""
    if _vendored(repo):
        from studio_regress.dmini import configs as VC   # noqa: E402
        return VC.materialize(repo, cfg_dir(repo))
    if not CFG_HUB:
        raise RuntimeError(f"{repo}: configs not vendored in dmini/configs (gated or licence-restricted in this copy); "
                           f"DMINI_CFG_HUB=1 fetches them from the Hub")
    from huggingface_hub import snapshot_download
    d = cfg_dir(repo)
    marker = d / ".cfg_complete"
    if marker.exists() and not force:
        return d
    d.mkdir(parents = True, exist_ok = True)
    snapshot_download(repo, local_dir = str(d), allow_patterns = CFG_PATTERNS,
                      ignore_patterns = ["*.safetensors", "*.bin", "*.pth", "*.gguf", "*.pt", "*.ckpt", "*.onnx",
                                         "*.mp4", "*.png", "*.jpg", "*.webp"],
                      token = os.environ.get("HF_TOKEN") or None)
    if not (d / "model_index.json").exists() and not (d / "modular_model_index.json").exists() \
            and not (d / "config.json").exists():
        raise RuntimeError(f"{repo}: no model_index / config fetched (gated without a token?)")
    marker.write_text(time.strftime("%F %T"))
    return d

def _src_files(src: Path) -> list:
    out = []
    for p in sorted(src.rglob("*")):
        if p.is_dir() or ".cache" in p.parts or p.name.startswith(".") or p.name.endswith(CFG_SKIP_SUFFIXES):
            continue
        out.append(p)
    return out


def digest(f: Fam, src: Path) -> str:
    import diffusers
    import transformers
    h = hashlib.sha256()
    spec = {"code": CODE_VERSION, "name": f.name, "repo": f.repo, "gen": f.gen, "model_index": f.model_index,
            "comps": {k: {**dataclasses.asdict(c), "post": getattr(c.post, "__name__", None)}
                      for k, c in sorted(f.components.items())},
            "diffusers": diffusers.__version__, "transformers": transformers.__version__}
    h.update(json.dumps(spec, sort_keys = True, default = str).encode())
    for p in _src_files(src):
        if p.suffix == ".json":
            h.update(str(p.relative_to(src)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _nondegenerate(model, seed: int) -> int:
    """Refill every all-zero weight matrix (zero-init output / gate layers) from N(0, 0.02). Returns how many."""
    import torch
    g = torch.Generator().manual_seed(seed + 1)
    n = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 2 and p.numel() and not torch.any(p != 0):
                p.copy_(torch.randn(p.shape, generator = g, dtype = torch.float32).mul_(0.02).to(p.dtype))
                n += 1
    return n


def _resolve_class(cls_name: str, src_tree: Optional[str]):
    import diffusers
    c = getattr(diffusers, cls_name, None)
    if c is not None:
        return c
    import transformers
    c = getattr(transformers, cls_name, None)
    if c is not None:
        return c
    # Studio's in-tree model classes (MOSS-Image, MiniMax-H3, ...): the family module names them
    if src_tree:
        backend = str(Path(src_tree) / "studio" / "backend")
        if backend not in sys.path:
            sys.path.insert(0, backend)
    from studio_regress.dmini import intree   # noqa: E402  (per-family resolvers, needs the Studio tree)
    return intree.resolve(cls_name)


def _build_diffusers(comp: Comp, name: str, src: Path, out: Path, seed: int, src_tree: Optional[str]) -> dict:
    import torch
    sub = src / (comp.source or name)
    cfg = json.loads((sub / "config.json").read_text())
    cls_name = comp.cls or cfg.get("_class_name")
    cfg.update(comp.overrides)
    if comp.post:
        cfg = comp.post(cfg)
    cls = _resolve_class(cls_name, src_tree)
    torch.manual_seed(seed)
    keep = {k: v for k, v in cfg.items() if not k.startswith("_")}
    model = cls.from_config(keep) if hasattr(cls, "from_config") else cls(**keep)
    refilled = _nondegenerate(model, seed)
    model = model.to(torch.bfloat16)
    (out / name).mkdir(parents = True, exist_ok = True)
    model.save_pretrained(str(out / name), safe_serialization = True)
    for extra in _src_files(sub):   # e.g. a component's own extra json besides config.json
        rel = extra.relative_to(sub)
        if extra.name != "config.json" and not (out / name / rel).exists():
            (out / name / rel).parent.mkdir(parents = True, exist_ok = True)
            shutil.copy2(extra, out / name / rel)
    params = sum(p.numel() for p in model.parameters())
    return {"class": cls.__name__, "params": params, "refilled_zero": refilled}


def _build_transformers(comp: Comp, name: str, src: Path, out: Path, seed: int) -> dict:
    import torch
    import transformers
    _harness_on_path()
    import tiny_make as T
    sub = src / (comp.source or name)
    raw = json.loads((sub / "config.json").read_text())
    sizes = T.Sizes(hidden = comp.hidden, layers = comp.layers, heads = comp.heads, head_dim = comp.head_dim,
                    intermediate = comp.intermediate)
    cfgd = T.shrink_config(raw, sizes)
    cfgd.update(comp.overrides)
    if comp.post:
        cfgd = comp.post(cfgd)
    arch = comp.cls or (cfgd.get("architectures") or [None])[0]
    cls = getattr(transformers, arch)
    config = cls.config_class.from_dict(cfgd)
    torch.manual_seed(seed)
    model = cls._from_config(config, torch_dtype = torch.float32)
    refilled = _nondegenerate(model, seed)
    model = model.to(torch.bfloat16)
    model.save_pretrained(str(out / name), safe_serialization = True)
    for extra in _src_files(sub):   # generation_config, tokenizer files kept beside a text encoder, ...
        rel = extra.relative_to(sub)
        if extra.name != "config.json" and not (out / name / rel).exists():
            (out / name / rel).parent.mkdir(parents = True, exist_ok = True)
            shutil.copy2(extra, out / name / rel)
    return {"class": arch, "params": sum(p.numel() for p in model.parameters()), "refilled_zero": refilled}


def _copy(comp: Comp, name: str, src: Path, out: Path) -> dict:
    sub = src / (comp.source or name)
    if not sub.is_dir():
        raise FileNotFoundError(f"{sub} missing in the config snapshot")
    n = 0
    for p in _src_files(sub):
        dst = out / name / p.relative_to(sub)
        dst.parent.mkdir(parents = True, exist_ok = True)
        shutil.copy2(p, dst)
        n += 1
    return {"copied": n}


def _copy_modular_index(src_p: Path, dst_p: Path, f: Fam, out: Path) -> None:
    """A modular pipeline's index names its component repos (["lib", "Class", {pretrained_model_name_or_path:
    <real repo>, subfolder}]): send every spec naming the real repo to the tiny copy's own folder (else a local load
    reads the real weights from the Hub), and blank a component the tiny copy leaves out."""
    mi = json.loads(src_p.read_text())
    for k, v in mi.items():
        if not (isinstance(v, list) and len(v) == 3 and isinstance(v[2], dict)):
            continue
        spec = v[2]
        src_repo = spec.get("pretrained_model_name_or_path") or spec.get("repo")
        if k not in f.components:
            mi[k] = [None, None, {**spec, "pretrained_model_name_or_path": None}]
        elif src_repo == f.repo:
            spec["pretrained_model_name_or_path"] = str(out)
            spec.pop("repo", None)
    dst_p.write_text(json.dumps(mi, indent = 2))


def tiny_path(name: str) -> Optional[Path]:
    """The newest complete build of ``name`` (None when never built)."""
    # exact name match: "flux.3-klein-*" also globs flux.3-klein-base-<digest>, "flux.1-*" flux.1-kontext-<digest>
    cands = sorted((p for p in TINY.glob(f"{name}-*/build_info.json") if p.parent.name.rsplit("-", 1)[0] == name),
                   key = lambda p: p.stat().st_mtime)
    return cands[-1].parent if cands else None


def build(name: str, force: bool = False, src_tree: Optional[str] = None, seed: int = 0, log = print) -> Path:
    f = FAMILIES[name]
    src = fetch_cfg(f.repo)
    for extra_repo in getattr(f, "extra_repos", ()):   # configs a Comp.source points at (cfg_dir(repo) / sub)
        fetch_cfg(extra_repo)
    out = TINY / f"{name}-{digest(f, src)}"
    info_p = out / "build_info.json"
    if info_p.exists() and not force:
        return out
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors = True)
    tmp.mkdir(parents = True)
    t0 = time.time()
    info: dict = {"family": name, "kind": f.kind, "repo": f.repo, "seed": seed, "components": {}}
    for cname, comp in f.components.items():
        if comp.kind == "diffusers":
            info["components"][cname] = _build_diffusers(comp, cname, src, tmp, seed, src_tree)
        elif comp.kind == "transformers":
            info["components"][cname] = _build_transformers(comp, cname, src, tmp, seed)
        elif comp.kind == "copy":
            info["components"][cname] = _copy(comp, cname, src, tmp)
        else:
            raise ValueError(f"{name}.{cname}: unknown component kind {comp.kind}")
    # A modular-only repo (FLUX.3: modular_model_index.json, no model_index.json) gets none written.
    if f.model_index or (src / "model_index.json").exists():
        mi = dict(f.model_index) if f.model_index else json.loads((src / "model_index.json").read_text())
        for k, v in list(mi.items()):
            if isinstance(v, list) and len(v) == 2 and k not in f.components and v[0] is not None:
                mi[k] = [None, None]   # a component the tiny copy leaves out (e.g. an optional image encoder)
        (tmp / "model_index.json").write_text(json.dumps(mi, indent = 2))
    for extra in ("modular_model_index.json",):
        if (src / extra).exists() and not f.model_index:
            _copy_modular_index(src / extra, tmp / extra, f, out)
    info["build_s"] = round(time.time() - t0, 1)
    info["bytes"] = sum(p.stat().st_size for p in tmp.rglob("*") if p.is_file())
    (tmp / "build_info.json").write_text(json.dumps(info, indent = 1))
    shutil.rmtree(out, ignore_errors = True)
    tmp.rename(out)
    log(f"[tiny] {name}: {out} ({info['bytes'] / 2**20:.1f} MiB, {info['build_s']} s)")
    return out


def _load_specs() -> None:
    from studio_regress.dmini import families  # noqa: F401  (registers FAMILIES)


def main(argv = None) -> int:
    _harness_on_path()
    p = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    p.add_argument("cmd", choices = ("build", "list", "path"))
    p.add_argument("names", nargs = "*")
    p.add_argument("--only", default = "")
    p.add_argument("--force", action = "store_true")
    p.add_argument("--src", default = None, help = "Studio tree for in-tree classes (MOSS-Image, MiniMax-H3, ...)")
    a = p.parse_args(argv)
    _load_specs()
    names = [n for n in (a.only.split(",") if a.only else a.names) if n] or list(FAMILIES)
    if a.cmd == "list":
        for n in FAMILIES:
            f = FAMILIES[n]
            print(f"{n:24s} {f.kind:5s} {f.tier:4s} {f.repo:52s} {tiny_path(n) or '-'}")
        return 0
    if a.cmd == "path":
        for n in names:
            print(tiny_path(n) or "")
        return 0
    bad = 0
    for n in names:
        try:
            build(n, force = a.force, src_tree = a.src)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"[tiny] {n}: FAILED {type(e).__name__}: {str(e)[:800]}", file = sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    _harness_on_path()
    from studio_regress.dmini import tiny as _tiny   # one module object, so families.py registers into it
    sys.exit(_tiny.main())
