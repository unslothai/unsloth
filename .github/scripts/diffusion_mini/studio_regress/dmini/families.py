# SPDX-License-Identifier: AGPL-3.0-only
"""Tiny family specs for studio_regress/dmini/tiny.py. One ``fam(...)`` per Studio family; see tiny.py's docstring
for the shrinking rules. DiT: ``heads`` x the real head dim (512 wide), 1-2 layers per block type, context dims wired
to the 64-wide text encoders. VAE: real block count, narrow channels. ``gen``: the smallest render Studio accepts."""

from __future__ import annotations

from studio_regress.dmini.tiny import Comp, Fam, fam, te_t5, vae_kl, vae_wan

TE = 64            # text encoder width
COPY = Comp("copy")

# ---------------------------------------------------------------- image

fam(Fam("flux.1", "image", "black-forest-labs/FLUX.1-schnell", {
    "transformer": Comp("diffusers", overrides = {"num_layers": 1, "num_single_layers": 1, "num_attention_heads": 4,
                                                  "joint_attention_dim": TE, "pooled_projection_dim": TE}),
    "vae": Comp("diffusers", overrides = vae_kl(4)),
    "text_encoder": Comp("transformers", hidden = TE, overrides = {"projection_dim": TE}),
    "text_encoder_2": Comp("transformers", hidden = TE, overrides = te_t5(TE)),
    "tokenizer": COPY, "tokenizer_2": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 0.0}))

# Z-Image's FFN is int(dim / 3 * 8) wide: 512 gives 1365, which the int8 / fp8 GEMMs refuse (not a multiple of 8);
# 768 (6 x 128) gives 2048 like the real 3840 -> 10240.
fam(Fam("z-image", "image", "Tongyi-MAI/Z-Image-Turbo", {
    "transformer": Comp("diffusers", overrides = {"dim": 768, "n_heads": 6, "n_kv_heads": 6, "n_layers": 1,
                                                  "n_refiner_layers": 1, "cap_feat_dim": TE}),
    "vae": Comp("diffusers", overrides = vae_kl(4)),
    "text_encoder": Comp("transformers", hidden = TE),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 0.0}))

# ---------------------------------------------------------------- video

fam(Fam("wan2.2-ti2v-5b", "video", "Wan-AI/Wan2.2-TI2V-5B-Diffusers", {
    "transformer": Comp("diffusers", overrides = {"num_attention_heads": 4, "num_layers": 2, "ffn_dim": 1024,
                                                  "text_dim": TE}),
    "vae": Comp("diffusers", overrides = vae_wan(16)),
    "text_encoder": Comp("transformers", hidden = TE, overrides = te_t5(TE)),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "num_frames": 5, "steps": 2, "guidance": 1.0}))

# ---------------------------------------------------------------- per-group spec files (each registers via fam())
import importlib as _il  # noqa: E402

for _m in ("families_img_a", "families_img_b", "families_video"):
    try:
        _il.import_module(f"studio_regress.dmini.{_m}")
    except ModuleNotFoundError as _e:
        if _e.name != f"studio_regress.dmini.{_m}":
            raise

# ---------------------------------------------------------------- per-family cell limits (what Studio offers there)
from studio_regress.dmini.tiny import FAMILIES as _F  # noqa: E402

if "hunyuanimage-2.1" in _F:
    _F["hunyuanimage-2.1"].skip = {c: "Studio has no LoRA loader for this pipeline (refused by design)"
                                   for c in ("lora", "lora_off", "lora_int8")}
if "wan2.2-t2v-a14b" in _F:
    _F["wan2.2-t2v-a14b"].skip = {c: "two-expert model takes a high / low noise LoRA pair, not one adapter"
                                  for c in ("lora", "lora_off", "lora_int8")}
if "sdxl" in _F:
    _F["sdxl"].skip = {c: "a UNet: the dense torchao int8 / fp8 schemes cover transformers only (refused by design)"
                       for c in ("int8", "fp8", "lora_int8")}
if "minimax-h3" in _F:
    _F["minimax-h3"].skip = {"gpu:*": "its request VRAM guard prices the real model (121 GB for 256x256x124 on the "
                                      "tiny copy), so the tiny copy is CPU tier only"}
if "minimax-h3-image" in _F:
    _F["minimax-h3-image"].max_steps = 6   # its distilled head bank takes 1 to 6 steps
