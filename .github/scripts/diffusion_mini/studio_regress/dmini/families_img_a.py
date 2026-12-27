# SPDX-License-Identifier: AGPL-3.0-only
"""Tiny family specs, image group A: FLUX.2 Klein, FLUX.3 Klein (+ base), Krea 2, SDXL, FLUX.1 Kontext, Chroma,
Lumina 2. Rules as in tiny.py's docstring: DiT = 4 heads x the real head dim, 1-2 layers per block type, context
dims wired to 64-wide text encoders; VAE = real block count, narrow channels."""

from __future__ import annotations

from studio_regress.dmini.tiny import Comp, Fam, fam, te_t5, vae_kl

TE = 64
COPY = Comp("copy")

# FLUX.2 Klein: Flux2KleinPipeline stacks Qwen3 hidden_states[9, 18, 27] -> joint dim 3 x TE; the encoder keeps 28
# layers so index 27 exists (64-wide layers cost ~50k params each).
fam(Fam("flux.2-klein", "image", "black-forest-labs/FLUX.2-klein-4B", {
    "transformer": Comp("diffusers", overrides = {"num_layers": 1, "num_single_layers": 1, "num_attention_heads": 4,
                                                  "joint_attention_dim": 3 * TE}),
    "vae": Comp("diffusers", overrides = vae_kl(4)),
    "text_encoder": Comp("transformers", hidden = TE, layers = 28),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 1.0}))


def _qwen3vl_te(n_text_layers: int):
    """Qwen3-VL encoder post hook: ``n_text_layers`` text layers (the stacked hidden_states indices must exist), a
    2-deep vision tower with its deepstack taps inside it."""
    def qwen3vl_te(cfg: dict) -> dict:
        cfg["text_config"]["num_hidden_layers"] = n_text_layers
        if "layer_types" in cfg["text_config"]:
            cfg["text_config"]["layer_types"] = ["full_attention"] * n_text_layers
        v = cfg.get("vision_config")
        if isinstance(v, dict):
            v["depth"] = 2
            v["deepstack_visual_indexes"] = [0, 1]
            v["out_hidden_size"] = cfg["text_config"]["hidden_size"]
        return cfg
    qwen3vl_te.__name__ = f"qwen3vl_te_{n_text_layers}"
    return qwen3vl_te


# FLUX.3 Klein: modular-only repo (modular_model_index.json, no model_index.json; Studio's diffusion_flux3 loads
# text_encoder/ (processor files beside it), transformer/, vae/). The text step stacks Qwen3-VL hidden_states
# [4, 8, ..., 32] -> joint dim 8 x TE, so the encoder keeps 33 text layers.
def _flux3(name: str, repo: str, gen: dict) -> Fam:
    return fam(Fam(name, "image", repo, {
        "transformer": Comp("diffusers", overrides = {"num_layers": 1, "num_single_layers": 1,
                                                      "num_attention_heads": 4, "joint_attention_dim": 8 * TE}),
        "vae": Comp("diffusers", overrides = vae_kl(4)),
        "text_encoder": Comp("transformers", hidden = TE, layers = 2, post = _qwen3vl_te(33)),
    }, gen = gen))


_flux3("flux.3-klein", "black-forest-labs/flux-3-image-klein",
       {"width": 256, "height": 256, "steps": 2, "guidance": 1.0})
_flux3("flux.3-klein-base", "black-forest-labs/flux-3-image-klein-base",
       {"width": 256, "height": 256, "steps": 2, "guidance": 4.0})


# Krea 2: Krea2Pipeline takes Qwen3-VL hidden_states at model_index.text_encoder_select_layers [2, 5, ..., 35]
# (12 layers, the DiT's num_text_layers), each TE wide: text_hidden_dim = TE, the encoder keeps 36 text layers.
# QwenImage VAE (Wan-style, base_dim narrowed, real dim_mult -> 8x). GQA 4:1 kept (4 q heads, 1 kv head).
fam(Fam("krea-2", "image", "krea/Krea-2-Turbo", {
    "transformer": Comp("diffusers", overrides = {
        "num_attention_heads": 4, "num_key_value_heads": 1, "intermediate_size": 1024, "num_layers": 2,
        "num_layerwise_text_blocks": 1, "num_refiner_text_blocks": 1, "text_hidden_dim": TE,
        "text_intermediate_size": 2 * TE, "text_num_attention_heads": 4, "text_num_key_value_heads": 4}),
    "vae": Comp("diffusers", overrides = {"base_dim": 16, "num_res_blocks": 1}),
    "text_encoder": Comp("transformers", hidden = TE, layers = 2, post = _qwen3vl_te(36)),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 1.0}))


# SDXL: the one U-Net. Real 3 levels / block types / layers_per_block 2 / addition_embed text_time; head dim 64 kept
# (attention_head_dim is a per-level head COUNT in this config: 1, 2, 4 -> the bottom level 4 x 64). Cross-attention
# context = CLIP-L hidden + CLIP-G hidden (2 x TE); the added-cond input = CLIP-G pooled projection (TE) + 6 x 256
# time ids.
fam(Fam("sdxl", "image", "stabilityai/stable-diffusion-xl-base-1.0", {
    "unet": Comp("diffusers", overrides = {
        "block_out_channels": [64, 128, 256], "attention_head_dim": [1, 2, 4], "transformer_layers_per_block": [1, 1, 1],
        "cross_attention_dim": 2 * TE, "projection_class_embeddings_input_dim": TE + 6 * 256}),
    "vae": Comp("diffusers", overrides = vae_kl(4)),
    "text_encoder": Comp("transformers", hidden = TE),
    "text_encoder_2": Comp("transformers", hidden = TE, overrides = {"projection_dim": TE}),
    "tokenizer": COPY, "tokenizer_2": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 7.0}))


def _source_png_b64(size: int = 256) -> str:
    """A deterministic RGB gradient PNG (base64), the edit source an edit-only family (Kontext) requires."""
    import base64
    import io

    import numpy as np
    from PIL import Image
    y, x = np.mgrid[0:size, 0:size]
    arr = np.stack([x * 255 // (size - 1), y * 255 // (size - 1), (x + y) * 255 // (2 * size - 2)], -1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format = "PNG", optimize = False)
    return base64.b64encode(buf.getvalue()).decode()


# FLUX.1 Kontext: FLUX.1-dev DiT (guidance_embeds) + CLIP-L / T5 as flux.1. Edit-only in Studio ("provide an input
# image"), so gen carries a 256^2 gradient source as init_image.
fam(Fam("flux.1-kontext", "image", "black-forest-labs/FLUX.1-Kontext-dev", {
    "transformer": Comp("diffusers", overrides = {"num_layers": 1, "num_single_layers": 1, "num_attention_heads": 4,
                                                  "joint_attention_dim": TE, "pooled_projection_dim": TE}),
    "vae": Comp("diffusers", overrides = vae_kl(4, 16)),   # 1 MP renders: narrowest VAE
    "text_encoder": Comp("transformers", hidden = TE, overrides = {"projection_dim": TE}),
    "text_encoder_2": Comp("transformers", hidden = TE, overrides = te_t5(TE)),
    "tokenizer": COPY, "tokenizer_2": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 2.5, "init_image": _source_png_b64()},
    notes = "edit-only: renders at 1 MP whatever the size (Studio _kontext_render_size), ~3.5 s per CPU render; "
            "run cells with batch=false (a prompts list is refused for edit)"))

# Chroma: FLUX.1-schnell-shaped DiT with the distilled-guidance approximator (1 layer, 512 wide) and T5 only.
fam(Fam("chroma", "image", "lodestones/Chroma1-HD", {
    "transformer": Comp("diffusers", overrides = {"num_layers": 1, "num_single_layers": 1, "num_attention_heads": 4,
                                                  "joint_attention_dim": TE, "approximator_layers": 1,
                                                  "approximator_hidden_dim": 512}),
    "vae": Comp("diffusers", overrides = vae_kl(4)),
    "text_encoder": Comp("transformers", hidden = TE, overrides = te_t5(TE)),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 3.5}))

# Lumina 2: head dim 96 (2304 / 24, rope axes 32 x 3) -> 4 x 96 = 384 wide, GQA kept (2 kv heads); Gemma2 encoder
# (hidden_states[-2]) -> cap_feat_dim = TE.
fam(Fam("lumina-2", "image", "Alpha-VLLM/Lumina-Image-2.0", {
    "transformer": Comp("diffusers", overrides = {"hidden_size": 384, "num_attention_heads": 4, "num_kv_heads": 2,
                                                  "num_layers": 1, "num_refiner_layers": 1, "cap_feat_dim": TE}),
    "vae": Comp("diffusers", overrides = vae_kl(4)),
    "text_encoder": Comp("transformers", hidden = TE),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "steps": 2, "guidance": 4.0}))
