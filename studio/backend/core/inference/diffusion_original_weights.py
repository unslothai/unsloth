# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only

"""weights_digest (first 32 characters) of each published model's denoisers and text encoders, per folder.
A model that gets hosted files needs its rows here, else a plain copy of it counts as a fine-tune."""

ORIGINAL_WEIGHTS: dict[str, dict[str, str]] = {
    "alpha-vllm/lumina-image-2.0": {
        "text_encoder": "bcb3990ea3dad396f199a2cb88a38dee",
        "transformer": "96bfc43ff707d01ce8d657cd77618df6",
    },
    "black-forest-labs/flux-3-image-klein": {
        "text_encoder": "4a27e02e0587da7444a97d9b49909f3a",
        "transformer": "4de1eeffd0e4148ab8af27275ac601df",
    },
    "black-forest-labs/flux-3-image-klein-base": {
        "text_encoder": "4a27e02e0587da7444a97d9b49909f3a",
        "transformer": "e7a0f7e5b8637c4142c518eb8ff62ca8",
    },
    "black-forest-labs/flux.1-dev": {
        "text_encoder": "d267d3c6912a978b7e0622834306b660",
        "text_encoder_2": "2ad72967e2d37d34f7bb28ed34157fa0",
        "transformer": "a580f2330cc1842295e1b4382d242b3e",
    },
    "black-forest-labs/flux.1-kontext-dev": {
        "text_encoder": "d267d3c6912a978b7e0622834306b660",
        "text_encoder_2": "2ad72967e2d37d34f7bb28ed34157fa0",
    },
    "black-forest-labs/flux.1-krea-dev": {
        "text_encoder": "d267d3c6912a978b7e0622834306b660",
        "text_encoder_2": "2ad72967e2d37d34f7bb28ed34157fa0",
        "transformer": "e5c15876022cca00110195a2833195be",
    },
    "black-forest-labs/flux.1-schnell": {
        "text_encoder": "d267d3c6912a978b7e0622834306b660",
        "text_encoder_2": "2ad72967e2d37d34f7bb28ed34157fa0",
        "transformer": "6db1278481b8627cad62bca8497de9b9",
    },
    "black-forest-labs/flux.2-dev": {
        "text_encoder": "1eda80ed64b18f7f8846af14507c48c5",
        "transformer": "2983d0c7d49b43150096438bf4db65ab",
    },
    "black-forest-labs/flux.2-klein-4b": {
        "text_encoder": "85313ae7d0b92fa79ce63aa18dfc9443",
        "transformer": "608f57c0e669efef47c64daa1800a06d",
    },
    "black-forest-labs/flux.2-klein-9b": {
        "text_encoder": "b08f3981ff7b217ecbbeb299ee190d26",
    },
    "hidream-ai/hidream-i1-full": {
        "text_encoder": "890d6bb264524c886cdf0855bbc9fb18",
        "text_encoder_2": "d527ea1dacede8880ff486e69bea98f4",
        "text_encoder_3": "2ad72967e2d37d34f7bb28ed34157fa0",
        "transformer": "a7ca512b486a25d078bb4099e6d88925",
    },
    "hunyuanvideo-community/hunyuanimage-2.1-diffusers": {
        "text_encoder": "3f03a3dae1643ced9d570ce631c58b51",
        "text_encoder_2": "514c13f74104439f02d44895464c581e",
        "transformer": "fece830cf393a58a3470d88bfbeb8c79",
    },
    "hunyuanvideo-community/hunyuanvideo-1.5-diffusers-480p_t2v": {
        "text_encoder": "00837bc1065e75f5e4214e1cd9081e40",
        "text_encoder_2": "514c13f74104439f02d44895464c581e",
        "transformer": "bd69709646733399ff6cb90ee132f3b6",
    },
    "hunyuanvideo-community/hunyuanvideo-1.5-diffusers-720p_t2v": {
        "text_encoder": "00837bc1065e75f5e4214e1cd9081e40",
        "text_encoder_2": "514c13f74104439f02d44895464c581e",
        "transformer": "5d3a046e03a0f0e23d154b8b559d1349",
    },
    "ideogram-ai/ideogram-4-fp8": {
        "text_encoder": "01c23b6f58cfef87805486723999d9d5",
    },
    "ideogram-ai/ideogram-4.6-dev": {
        "text_encoder": "2c07966d7df89d0855f54d3f12cb5d99",
    },
    "ideogram-ai/ideogram-4.6-dev-fp8": {
        "text_encoder": "01c23b6f58cfef87805486723999d9d5",
    },
    "krea/krea-2-turbo": {
        "text_encoder": "41cbd73e29ea9853983a46fbb6bb9e0b",
        "transformer": "48c0c59687344e9cde69ee75530c0107",
    },
    "lightricks/ltx-2": {
        "text_encoder": "69f3564c461f1691cb6623d06777586b",
        "transformer": "41ab4d7192ca94748be1b2908d33565c",
    },
    "lightricks/ltx-2.5-diffusers": {
        "text_encoder": "871458468b44bce750769e62d080c812",
        "transformer": "209250442b48293f0f354427f56fc0c2",
        "transformer_full": "d3251e46b5d3f221c5eb5ac74573dbbf",
    },
    "minimaxai/minimax-h3": {
        "FL2VA/text_encoder": "d749736562da329762a592739410e304",
        "FL2VA/transformer": "90add8ba2f7af99aba99e91fa9e93427",
        "Ref2VA/text_encoder": "d749736562da329762a592739410e304",
        "Ref2VA/transformer": "c2e237386383a14186cf4b7e480149a5",
        "text_encoder": "d749736562da329762a592739410e304",
        "transformer": "70d060056cc047d8365c53fc13bff9de",
        "transformer_ref": "2518ee762d9bed3ac4fa40678b8f667d",
    },
    "minimaxai/minimax-h3-image": {
        "text_encoder": "d749736562da329762a592739410e304",
        "transformer": "fe57e24b398a9fe158909e496eec7efe",
        "transformer_diffusers": "4125f01499dc4107628d3e36b731f6ca",
    },
    "openmoss-team/moss-image-base": {
        "text_encoder": "fc848611f3f813f6408bd91f9590cfbf",
        "transformer": "0c38e6d8475b4bbc3c955c7af81ebeef",
    },
    "openmoss-team/moss-image-sft": {
        "text_encoder": "fc848611f3f813f6408bd91f9590cfbf",
        "transformer": "770f6e7f61bfc18a66ebf374dd023b74",
    },
    "qwen/qwen-image": {
        "text_encoder": "3f03a3dae1643ced9d570ce631c58b51",
        "transformer": "7fa6020d46b3069849fa180dc0157a5a",
    },
    "qwen/qwen-image-2.1": {
        "text_encoder": "f966b6b0ef1310eddf9d09ba09375e45",
        "transformer": "30bfe34c02c2e64e05ab699db240236c",
    },
    "qwen/qwen-image-2.1-turbo": {
        "text_encoder": "f966b6b0ef1310eddf9d09ba09375e45",
        "transformer": "9bb2054a24878ad9ccc318ef750bc09c",
    },
    "qwen/qwen-image-2512": {
        "text_encoder": "3f03a3dae1643ced9d570ce631c58b51",
        "transformer": "16cdba2497cc2dabc6028c7f157c1251",
    },
    "qwen/qwen-image-edit-2511": {
        "text_encoder": "3f03a3dae1643ced9d570ce631c58b51",
    },
    "qwen/qwen-image-layered": {
        "text_encoder": "3f03a3dae1643ced9d570ce631c58b51",
    },
    "tongyi-mai/z-image-turbo": {
        "text_encoder": "7914e937a4326db9e5557f67a2208641",
        "transformer": "8b96a2f574b3bec8423d5e6e530903fd",
    },
    "wan-ai/wan2.1-t2v-1.3b-diffusers": {
        "text_encoder": "1a47d3b8d9bf2617556134d473a1ec95",
    },
    "wan-ai/wan2.1-t2v-14b-diffusers": {
        "text_encoder": "1a47d3b8d9bf2617556134d473a1ec95",
    },
    "wan-ai/wan2.2-t2v-a14b-diffusers": {
        "text_encoder": "1a47d3b8d9bf2617556134d473a1ec95",
        "transformer": "38f9e2df1d438ca09e1aee8c38bb2ed2",
        "transformer_2": "c8532faece347e254ddbf9001f5183f3",
    },
    "wan-ai/wan2.2-ti2v-5b-diffusers": {
        "text_encoder": "1a47d3b8d9bf2617556134d473a1ec95",
        "transformer": "bb49f2271675f661a6fee5206622d581",
    },
}
