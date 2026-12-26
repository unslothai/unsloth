// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Mirrors backend model_identity (core/inference/family_name_match.py); pinned by model-path-identity.test.ts.
const LOCAL_PATH = /^(?:[/\\~]|\.{1,2}[/\\]|[a-zA-Z]:[/\\])/;
const WEIGHT_FILE = /\.(?:gguf|safetensors|sft|ckpt|pt|pth|bin)$/i;
const CONTAINER_FOLDER =
  /^(?:transformer(?:_\d)?|unet|vae|text_encoder(?:_\d)?|tokenizer(?:_\d)?|scheduler|diffusion_models|split_files|gguf|weights?|checkpoints?|ckpts?|models?|files|safetensors|original|(?:u?d-)?(?:i?q\d\w*|f16|bf16|f32|fp8\w*|fp16|int[48]|nvfp4|mxfp4))$/i;

/** The part of `text` naming the model: a Hub id unchanged, a local path without the folders above the model. */
export function modelPathIdentity(text: string): string {
  if (!LOCAL_PATH.test(text)) return text;
  const parts = text.split(/[/\\]+/).filter(Boolean);
  for (let i = parts.length - 1; i >= 0; i--) {
    if (!/^models--./i.test(parts[i])) continue;
    let rest = parts.slice(i + 1);
    if (rest.length >= 2 && rest[0].toLowerCase() === "snapshots") rest = rest.slice(2);
    return [parts[i].slice("models--".length).replaceAll("--", "/"), ...rest].join("/");
  }
  let start = parts.length - 1;
  if (start > 0 && WEIGHT_FILE.test(parts[start])) start--;
  while (start > 0 && CONTAINER_FOLDER.test(parts[start])) start--;
  return parts.slice(Math.max(start, 0)).join("/");
}
