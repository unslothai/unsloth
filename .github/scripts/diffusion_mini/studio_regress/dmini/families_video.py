# SPDX-License-Identifier: AGPL-3.0-only
"""Tiny specs for Studio's video families (beyond wan2.2-ti2v-5b in families.py): MiniMax-H3, LTX-2.5, LTX-2, the Wan
A14B MoE pair, HunyuanVideo-1.5, Wan2.1-1.3B. Shrinking rules: tiny.py docstring."""

from __future__ import annotations

from studio_regress.dmini.tiny import Comp, Fam, fam, te_t5, vae_wan

TE = 64
COPY = Comp("copy")

# Wan 2.1 VAE: decoder as wide as the encoder (2.2 TI2V widens it)
_VAE_WAN21 = {**vae_wan(16), "decoder_base_dim": None}
_WAN_DIT = {"num_attention_heads": 4, "num_layers": 2, "ffn_dim": 1024, "text_dim": TE}

fam(Fam("wan2.1-t2v-1.3b", "video", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", {
    "transformer": Comp("diffusers", overrides = dict(_WAN_DIT)),
    "vae": Comp("diffusers", overrides = _VAE_WAN21),
    "text_encoder": Comp("transformers", hidden = TE, overrides = te_t5(TE)),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "num_frames": 5, "steps": 2, "guidance": 1.0}))

# The MoE pair: transformer (high noise) + transformer_2 (low noise) switched at boundary_ratio 0.875; 4 steps so
# both experts run.
fam(Fam("wan2.2-t2v-a14b", "video", "Wan-AI/Wan2.2-T2V-A14B-Diffusers", {
    "transformer": Comp("diffusers", overrides = dict(_WAN_DIT)),
    "transformer_2": Comp("diffusers", overrides = dict(_WAN_DIT)),
    "vae": Comp("diffusers", overrides = _VAE_WAN21),
    "text_encoder": Comp("transformers", hidden = TE, overrides = te_t5(TE)),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "num_frames": 5, "steps": 4, "guidance": 1.0}))


# ---------------------------------------------------------------- MiniMax-H3 (modular pipeline, audio + video)

def _h3_te(cfg: dict) -> dict:
    """The conditioner feeds hidden_states[50] (MiniMaxH3ModularPipeline.text_encoder_layer), so the text tower keeps
    52 layers (64 wide: cheap); the vision tower (reference / keyframe clips only) stays 2 deep."""
    tc = cfg["text_config"]
    tc["num_hidden_layers"] = 52
    vc = cfg.get("vision_config") or {}
    vc["depth"] = 2
    vc["deepstack_visual_indexes"] = [0, 1]
    vc["out_hidden_size"] = tc["hidden_size"]
    return cfg


_H3_DIT = {"num_attention_heads": 4, "hidden_size": 512, "num_layers": 1, "num_refiner_layers": 1, "ffn_dim": 1024,
           "text_dim": TE, "time_embed_hidden_dim": 512, "time_embed_dim": 256}

fam(Fam("minimax-h3", "video", "MiniMaxAI/MiniMax-H3", {
    "transformer": Comp("diffusers", overrides = dict(_H3_DIT)),
    # ref2va's denoiser partition: Studio's completeness check wants every index component on disk
    "transformer_ref": Comp("diffusers", overrides = dict(_H3_DIT)),
    "vae": Comp("diffusers", overrides = {"block_out_channels": [16] * 6, "layers_per_block": 1,
                                          "norm_num_groups": 8, "decoder_num_layers": 1,
                                          "decoder_num_attention_heads": 2}),
    "audio_vae": Comp("diffusers", overrides = {"encoder_dim": 8, "latent_dim": 64, "decoder_dim": 256,
                                                "num_attention_heads": 2}),
    "text_encoder": Comp("transformers", hidden = TE, post = _h3_te),
    "tokenizer": COPY, "processor": COPY, "scheduler": COPY, "audio_scheduler": COPY,
}, gen = {"width": 256, "height": 256, "num_frames": 124, "steps": 2, "guidance": 1.0},
    env = {"UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK": "1"},
    notes = "CPU-only torch refuses a dense (non-GGUF) H3 pick (video.refuse_cpu_dense_video_pick); with cell env "
            "UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK=1 it renders on CPU (~19 s cell). 124 frames is H3's "
            "min_num_frames."))


# ---------------------------------------------------------------- HunyuanVideo-1.5 (Qwen2.5-VL text + ByT5 glyph encoder)
# The pipeline reads hidden_states[-3] of the Qwen2.5-VL text model, so it keeps 3 layers.

fam(Fam("hunyuanvideo-1.5", "video", "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v", {
    "transformer": Comp("diffusers", overrides = {"num_attention_heads": 4, "num_layers": 1, "num_refiner_layers": 1,
                                                  "text_embed_dim": TE, "text_embed_2_dim": TE}),
    "vae": Comp("diffusers", overrides = {"block_out_channels": [32] * 5, "layers_per_block": 1}),
    "text_encoder": Comp("transformers", hidden = TE, layers = 3),
    "text_encoder_2": Comp("transformers", hidden = TE, overrides = te_t5(TE)),
    "tokenizer": COPY, "tokenizer_2": COPY, "scheduler": COPY, "guider": COPY,
}, gen = {"width": 256, "height": 256, "num_frames": 5, "steps": 2, "guidance": 6.0}))


# ---------------------------------------------------------------- LTX-2 / LTX-2.5 (audio + video, Gemma text stack)
# The pipeline stacks EVERY Gemma hidden state (layers + 1) and the connectors' text_proj_in reads
# caption_channels x text_proj_in_factor, so both follow the 64-wide, LTX_TE_LAYERS-deep encoder. Connector width =
# heads x head_dim must equal what it feeds: caption_channels (LTX-2.0) or video / audio_hidden_dim (2.5 per-modality
# projections), which equal the DiT's video / audio inner dims (4 x 128, 4 x 64).
LTX_TE_LAYERS = 2
_LTX_DIT = {"num_attention_heads": 4, "num_layers": 1, "cross_attention_dim": 512, "audio_num_attention_heads": 4,
            "audio_cross_attention_dim": 256, "caption_channels": TE}
# base_channels stays 128: diffusers sizes the latents_mean / std buffers by it (= latent_channels x mel_bins / 4)
_LTX_AUDIO_VAE = {"num_res_blocks": 1}


def _ltx_vae(enc: list, dec: list) -> dict:
    """Real block / downsample structure (32x spatial, 8x temporal), channels / 16, one layer per block."""
    return {"block_out_channels": [c // 16 for c in enc], "decoder_block_out_channels": [c // 16 for c in dec],
            "layers_per_block": [1] * (len(enc) + 1), "decoder_layers_per_block": [1] * (len(dec) + 1)}


fam(Fam("ltx-2", "video", "Lightricks/LTX-2", {
    "transformer": Comp("diffusers", overrides = dict(_LTX_DIT)),
    "connectors": Comp("diffusers", overrides = {
        "caption_channels": TE, "text_proj_in_factor": LTX_TE_LAYERS + 1,
        "video_connector_num_attention_heads": 1, "video_connector_attention_head_dim": TE,
        "video_connector_num_layers": 1, "audio_connector_num_attention_heads": 1,
        "audio_connector_attention_head_dim": TE, "audio_connector_num_layers": 1}),
    "vae": Comp("diffusers", overrides = _ltx_vae([256, 512, 1024, 2048], [256, 512, 1024])),
    "audio_vae": Comp("diffusers", overrides = dict(_LTX_AUDIO_VAE)),
    "vocoder": Comp("diffusers", overrides = {"hidden_channels": 64}),
    "text_encoder": Comp("transformers", hidden = TE, layers = LTX_TE_LAYERS),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "num_frames": 9, "steps": 2, "guidance": 1.0}))


def _gemma4u_te(cfg: dict) -> dict:
    """Gemma 4 unified: global (full-attention) layers use their own head dim; keep the vision / audio projections
    pointed at the shrunk text width."""
    tc = cfg["text_config"]
    tc["global_head_dim"] = 2 * tc.get("head_dim", 16)
    tc["layer_types"] = ["sliding_attention", "full_attention"][:tc["num_hidden_layers"]]
    for k in ("vision_config", "audio_config"):
        sub = cfg.get(k) or {}
        for key in ("mm_embed_dim", "output_proj_dims"):
            if key in sub:
                sub[key] = tc["hidden_size"]
    return cfg


# LTX-2.5: Gemma 4 unified encoder (transformers >= 5.10.1): Studio runs it in a worker on the .venv_t5_510 sidecar
# under UNSLOTH_STUDIO_HOME, and the BUILD needs a transformers that has the class (PYTHONPATH to the sidecar's
# transformers). Per-modality connector projections: video / audio hidden dims = the DiT's 512 / 256 inner dims.
# Studio skips diffusion_decoder, duration_head, prompt_enhancer, processor, transformer_full, temporal upsampler.
fam(Fam("ltx-2.5", "video", "Lightricks/LTX-2.5-Diffusers", {
    "transformer": Comp("diffusers", overrides = dict(_LTX_DIT)),
    "connectors": Comp("diffusers", overrides = {
        "caption_channels": TE, "text_proj_in_factor": LTX_TE_LAYERS + 1, "video_hidden_dim": 512,
        "audio_hidden_dim": 256, "video_connector_num_attention_heads": 4, "video_connector_num_layers": 1,
        "audio_connector_num_attention_heads": 4, "audio_connector_num_layers": 1}),
    "vae": Comp("diffusers", overrides = _ltx_vae([256, 512, 1024, 1024], [256, 512, 512, 1024])),
    "audio_vae": Comp("diffusers", overrides = dict(_LTX_AUDIO_VAE)),
    "vocoder": Comp("diffusers", overrides = {"hidden_channels": 128, "bwe_hidden_channels": 64}),
    "latent_upsampler": Comp("diffusers", overrides = {"mid_channels": 64, "num_blocks_per_stage": 1}),
    "text_encoder": Comp("transformers", hidden = TE, layers = LTX_TE_LAYERS, post = _gemma4u_te),
    "tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "num_frames": 9, "steps": 2, "guidance": 1.0}, needs_gpu = True, tier = "gpu",
    notes = "CPU-only torch refuses a dense LTX-2.5 pick (video.refuse_cpu_dense_video_pick); cell env "
            "UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK=1 lifts it. Build with the 5.15.1 sidecar's transformers "
            "on PYTHONPATH; render needs <UNSLOTH_STUDIO_HOME>/.venv_t5_510."))


# ---------------------------------------------------------------- Cosmos3-Nano (text goes through the DiT itself)
# The transformer IS the Qwen3-VL-style LLM (text tokens + video latents, MoT layers): shrunk to 4 x 128 = 512 wide,
# 2 layers, real vocab (the tokenizer is real) and real mrope sections (sum = head_dim / 2). Studio still detects
# cosmos3-nano from the 512-wide copy (no family_override needed). vision_encoder (i2v only) left out.
fam(Fam("cosmos3-nano", "video", "nvidia/Cosmos3-Nano", {
    "transformer": Comp("diffusers", overrides = {"hidden_size": 512, "num_attention_heads": 4,
                                                  "num_key_value_heads": 4, "num_hidden_layers": 2,
                                                  "intermediate_size": 1024}),
    "vae": Comp("diffusers", overrides = vae_wan(16)),
    "sound_tokenizer": Comp("diffusers", cls = "Cosmos3AVAEAudioTokenizer", overrides = {"enc_dim": 16, "enc_num_blocks": 1, "dec_dim": 16}),
    "text_tokenizer": COPY, "scheduler": COPY,
}, gen = {"width": 256, "height": 256, "num_frames": 5, "steps": 2, "guidance": 1.0}))
