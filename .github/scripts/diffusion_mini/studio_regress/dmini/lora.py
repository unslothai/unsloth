# SPDX-License-Identifier: AGPL-3.0-only
"""A deterministic tiny LoRA for a tiny family copy: rank 4 on every attention Linear of the denoiser, diffusers
PEFT key layout (``transformer.<module>.lora_A.weight`` / ``lora_B.weight``; ``unet.`` for UNets). lora_B is
non-zero (N(0, 0.05)), so an applied adapter visibly moves the render and a silently dropped one does not.

    make(tiny_dir) -> <tiny_dir>/dmini_lora.safetensors   (cached; built from the denoiser's config, no weights read)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

RANK = 4
ATTN = re.compile(r"(^|\.)(attn\d*|attention|self_attn|cross_attn|attn1|attn2)\.")
LEAF = re.compile(r"\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out|q_proj|k_proj|v_proj|"
                  r"o_proj|qkv|to_qkv|to_qkv_mlp_proj|proj|out_proj|q|k|v|o)$")


def _denoiser(tiny: Path):
    for sub, prefix in (("transformer", "transformer"), ("transformer_diffusers", "transformer"), ("unet", "unet")):
        cfg = tiny / sub / "config.json"
        if cfg.exists():
            return sub, prefix, json.loads(cfg.read_text())
    raise FileNotFoundError(f"no transformer/ or unet/ under {tiny}")


def targets(model) -> list:
    import torch
    out = []
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and ATTN.search(name + ".") and LEAF.search("." + name):
            out.append((name, m.in_features, m.out_features))
    if not out:   # no attention naming this regex knows: every Linear inside a block
        out = [(n, m.in_features, m.out_features) for n, m in model.named_modules()
               if isinstance(m, torch.nn.Linear) and re.search(r"blocks?\.\d+\.", n)][:16]
    return out


def make(tiny_dir, force = False) -> Path:
    import torch
    from safetensors.torch import save_file

    tiny = Path(tiny_dir)
    dst = tiny / "dmini_lora.safetensors"
    if dst.exists() and not force:
        return dst
    sub, prefix, cfg = _denoiser(tiny)
    from studio_regress.dmini.tiny import _resolve_class
    cls = _resolve_class(cfg["_class_name"], None)
    with torch.device("meta"):
        model = cls.from_config({k: v for k, v in cfg.items() if not k.startswith("_")})
    g = torch.Generator().manual_seed(1234)
    sd = {}
    for name, fin, fout in targets(model):
        sd[f"{prefix}.{name}.lora_A.weight"] = (torch.randn(RANK, fin, generator = g) / fin ** 0.5).to(torch.bfloat16)
        sd[f"{prefix}.{name}.lora_B.weight"] = (torch.randn(fout, RANK, generator = g) * 0.05).to(torch.bfloat16)
    if not sd:
        raise RuntimeError(f"no LoRA target Linear in {cfg['_class_name']}")
    tmp = dst.with_suffix(".tmp")
    save_file(sd, str(tmp), metadata = {"format": "pt", "dmini_targets": str(len(sd) // 2)})
    tmp.rename(dst)
    return dst
