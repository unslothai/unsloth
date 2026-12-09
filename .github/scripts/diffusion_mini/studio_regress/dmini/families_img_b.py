# SPDX-License-Identifier: AGPL-3.0-only
"""Tiny family specs, image group B: Qwen-Image (2.1 / Edit / base), MOSS-Image, MiniMax-H3-Image, HunyuanImage-2.1,
HiDream-I1. Rules: see tiny.py's docstring. DiT = 4 heads x the real head dim, 1-2 layers per block type, context dims
wired to the 64-wide text encoders (the hidden state each pipeline feeds the DiT)."""

from __future__ import annotations

from studio_regress.dmini.tiny import Comp, Fam, fam, te_t5, vae_kl

TE = 64
COPY = Comp("copy")

# ---------------------------------------------------------------- Qwen-Image-2.1 (Turbo: same arch, own repo)
# Single-stream DiT (QwenImage21Transformer2DModel, head 128, rope 16/56/56, patch 1, 64 latent ch), its own 16x VAE
# (AutoencoderKLQwenImage21: 5-level dim_mult, z_dim 64), Qwen3-VL text encoder: hidden_states[-1] -> context_in_dim.
fam(Fam("qwen-image-2.1", "image", "Qwen/Qwen-Image-2.1", {
    "transformer": Comp("diffusers", overrides = {"num_attention_heads": 4, "num_layers": 2, "context_in_dim": TE}),
    "vae": Comp("diffusers", overrides = {"base_dim": 16, "decoder_base_dim": 32, "num_res_blocks": 1}),
    "text_encoder": Comp("transformers", hidden = TE),
    "processor": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 4.0}))

# ---------------------------------------------------------------- Qwen-Image / Qwen-Image-Edit (2511)
# MMDiT QwenImageTransformer2DModel (head 128, patch 2, 64 in / 16 out), Wan-style 8x VAE (AutoencoderKLQwenImage,
# z 16), Qwen2.5-VL-7B text encoder: hidden_states[-1] -> joint_attention_dim. Edit reads the source image through
# the VLM's vision tower (processor/) and the VAE, so its gen carries a base64 init_image.
import base64 as _b64  # noqa: E402
from pathlib import Path as _P  # noqa: E402

EDIT_SRC = _P(__file__).resolve().parent / "assets" / "edit_src_256.png"
EDIT_SRC_B64 = _b64.b64encode(EDIT_SRC.read_bytes()).decode()

_QWEN_DIT = {"num_attention_heads": 4, "num_layers": 2, "joint_attention_dim": TE}
_QWEN_VAE = {"base_dim": 16, "num_res_blocks": 1}

fam(Fam("qwen-image-edit", "image", "Qwen/Qwen-Image-Edit-2511", {
    "transformer": Comp("diffusers", overrides = _QWEN_DIT),
    "vae": Comp("diffusers", overrides = _QWEN_VAE),
    "text_encoder": Comp("transformers", hidden = TE),
    "tokenizer": COPY, "processor": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 4.0, "init_image": EDIT_SRC_B64}))

fam(Fam("qwen-image", "image", "Qwen/Qwen-Image", {
    "transformer": Comp("diffusers", overrides = _QWEN_DIT),
    "vae": Comp("diffusers", overrides = _QWEN_VAE),
    "text_encoder": Comp("transformers", hidden = TE),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 4.0}))

# ---------------------------------------------------------------- MOSS-Image (in-tree MOSSImagePipeline / Transformer)
# Single-stream DiT (head 128, 128 latent ch = 32 x 2x2 patch) + text refiner, FLUX.2-style 16x VAE with its own
# narrow decoder (AutoencoderKLFlux2: 4 blocks + 2x2 patch), Qwen3.5 encoder: last_hidden_state -> text_dim.


def _moss_te(cfg: dict) -> dict:
    cfg["text_config"]["linear_num_value_heads"] = cfg["text_config"]["linear_num_key_heads"] * 2
    return cfg


fam(Fam("moss-image", "image", "OpenMOSS-Team/MOSS-Image-SFT", {
    "transformer": Comp("diffusers", overrides = {"dim": 512, "num_heads": 4, "ffn_dim": 1024, "num_layers": 2,
                                                  "text_dim": TE}),
    "vae": Comp("diffusers", overrides = {**vae_kl(4), "decoder_block_out_channels": [32] * 4}),
    "text_encoder": Comp("transformers", hidden = TE, post = _moss_te),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 4.0}))

# ---------------------------------------------------------------- MiniMax-H3-Image (in-tree, diffusers layout)
# Studio reads the native transformer/ + vae/ when present, else the converted transformer_diffusers/ + vae_diffusers/:
# the tiny copy ships only the converted layout (no native key conversion, no pdd_fused_heads file). DiT: head 128,
# patch 1x2x2, 24 latent ch, 6 PDD heads; text = Qwen3-VL hidden_states[50] (the encoder needs > 50 layers, so the
# 64-wide encoder keeps 51). VAE: real 6-level conv encoder (16x) + a 1-layer ViT decoder. Studio refuses non-CUDA
# devices unless UNSLOTH_H3_IMAGE_ALLOW_ANY_DEVICE=1.


def _h3_te(cfg: dict) -> dict:
    cfg["text_config"]["num_hidden_layers"] = 51
    return cfg


fam(Fam("minimax-h3-image", "image", "MiniMaxAI/MiniMax-H3-Image", {
    "transformer_diffusers": Comp("diffusers", overrides = {
        "num_attention_heads": 4, "hidden_size": 512, "num_layers": 2, "num_refiner_layers": 1, "ffn_dim": 1024,
        "text_dim": TE, "time_embed_hidden_dim": 512, "time_embed_dim": 256}),
    "vae_diffusers": Comp("diffusers", overrides = {
        "block_out_channels": [32] * 6, "layers_per_block": 1, "norm_num_groups": 8, "decoder_num_layers": 1,
        "decoder_num_attention_heads": 2}),
    "text_encoder": Comp("transformers", hidden = TE, post = _h3_te),
    "tokenizer": COPY, "processor": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 1.0},
   env = {"UNSLOTH_H3_IMAGE_ALLOW_ANY_DEVICE": "1"},
   notes = "guidance-distilled: guidance must be 1.0; CPU needs UNSLOTH_H3_IMAGE_ALLOW_ANY_DEVICE=1 (Fam.env)"))

# ---------------------------------------------------------------- HunyuanImage-2.1
# Dual+single-stream DiT (head 128, rope 64/64, patch 1, 64 latent ch) + token refiner, 32x VAE (6 levels, 64 latent
# ch), Qwen2.5-VL (text_embed_dim) + ByT5 glyph encoder (text_embed_2_dim), APG guiders copied verbatim.
fam(Fam("hunyuanimage-2.1", "image", "hunyuanvideo-community/HunyuanImage-2.1-Diffusers", {
    "transformer": Comp("diffusers", overrides = {"num_attention_heads": 4, "num_layers": 1, "num_single_layers": 1,
                                                  "num_refiner_layers": 1, "text_embed_dim": TE,
                                                  "text_embed_2_dim": TE}),
    "vae": Comp("diffusers", overrides = {"block_out_channels": [32, 32, 64, 64, 128, 128], "layers_per_block": 1}),
    "text_encoder": Comp("transformers", hidden = TE),
    "text_encoder_2": Comp("transformers", hidden = TE, overrides = te_t5(TE)),
    "tokenizer": COPY, "tokenizer_2": COPY, "scheduler": COPY, "guider": COPY, "ocr_guider": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 3.5}))

# ---------------------------------------------------------------- HiDream-I1 (Full)
# Sparse-MoE dual+single-stream DiT (head 128, rope 64/32/32, patch 2, 16 latent ch, 4 routed / 2 active experts),
# FLUX.1's 8x VAE, CLIP-L + CLIP-G (pooled -> text_emb_dim = both projections), T5 (caption_channels[0]) and
# Llama-3.1-8B (hidden_states[1:][llama_layers] -> caption_channels[1]; 32 layers kept so index 31 is real).
# The release names a text_encoder_4 / tokenizer_4 it does not ship: Studio always loads them from
# diffusion_hidream.HIDREAM_LLAMA_REPO (unsloth/Meta-Llama-3.1-8B-Instruct). The tiny copy carries its own 64-wide
# text_encoder_4 / tokenizer_4 (config from that repo), and the runner must point HIDREAM_LLAMA_REPO at
# <tiny>/text_encoder_4 (Fam.notes; see the report).
from studio_regress.dmini.tiny import cfg_dir as _cfg_dir  # noqa: E402

HIDREAM_LLAMA = "unsloth/Meta-Llama-3.1-8B-Instruct"
_LLAMA_SRC = str(_cfg_dir(HIDREAM_LLAMA))



def _hidream_setup(tiny_dir) -> None:
    """Worker-side, before the first load: TE4 / tokenizer_4 from the tiny copy, and a 256 px render area (the
    diffusers pipeline hardcodes default_sample_size 128 and rescales every request to that 1024 px area)."""
    import functools
    import os

    import diffusers
    from core.inference import diffusion_hidream as hd
    hd.HIDREAM_LLAMA_REPO = os.path.join(str(tiny_dir), "text_encoder_4")
    cls = diffusers.HiDreamImagePipeline
    if getattr(cls.__init__, "_dmini_small", False):
        return
    init = cls.__init__

    @functools.wraps(init)   # diffusers reads the component names from the signature
    def small_init(self, *a, **k):
        init(self, *a, **k)
        self.default_sample_size = 32
    small_init._dmini_small = True
    cls.__init__ = small_init


fam(Fam("hidream-i1", "image", "HiDream-ai/HiDream-I1-Full", {
    "transformer": Comp("diffusers", overrides = {"num_attention_heads": 4, "num_layers": 1, "num_single_layers": 1,
                                                  "caption_channels": [TE, TE], "text_emb_dim": 2 * TE,
                                                  "llama_layers": [0, 31]}),
    "vae": Comp("diffusers", overrides = vae_kl(4)),
    "text_encoder": Comp("transformers", hidden = TE, overrides = {"projection_dim": TE}),
    "text_encoder_2": Comp("transformers", hidden = TE, overrides = {"projection_dim": TE}),
    "text_encoder_3": Comp("transformers", hidden = TE, overrides = te_t5(TE)),
    "text_encoder_4": Comp("transformers", hidden = TE, layers = 32, source = _LLAMA_SRC),
    "tokenizer": COPY, "tokenizer_2": COPY, "tokenizer_3": COPY,
    "tokenizer_4": Comp("copy", source = _LLAMA_SRC),
    "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 5.0}, extra_repos = (HIDREAM_LLAMA,),
   setup = _hidream_setup,
   notes = "needs Fam.setup(tiny_dir) run in the worker before load: TE4 redirect + 256 px render area"))

# ---------------------------------------------------------------- Ideogram-4 (cond + uncond DiT pair)
# Two Ideogram4Transformer2DModel (head 256: 2 heads = 512 wide, mrope 24/20/20), FLUX.2 16x VAE, Qwen3-VL encoder whose
# decoder layers QWEN3_VL_ACTIVATION_LAYERS (0..35, 13 taps) are concatenated: llm_features_dim = 13 x 64, 36 layers.
_IDEO_DIT = {"num_attention_heads": 2, "num_layers": 2, "intermediate_size": 1024, "llm_features_dim": 13 * TE}

fam(Fam("ideogram-4", "image", "ideogram-ai/ideogram-4-fp8", {
    "transformer": Comp("diffusers", overrides = _IDEO_DIT),
    "unconditional_transformer": Comp("diffusers", overrides = _IDEO_DIT),
    "vae": Comp("diffusers", overrides = vae_kl(4)),
    "text_encoder": Comp("transformers", hidden = TE, layers = 36),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 4.0}))
