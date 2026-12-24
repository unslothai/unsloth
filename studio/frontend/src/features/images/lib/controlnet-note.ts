// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

interface LoadedModel {
  repo_id?: string | null;
  base_repo?: string | null;
  gguf_filename?: string | null;
}

/** Why the picked ControlNet will hardly show in the picture, or null. Measured: Qwen-Image follows it, 2512 does not. */
export function controlnetFitNote(controlnetId: string, model: LoadedModel | null | undefined): string | null {
  if (controlnetId !== "qwen-union" || !model) return null;
  const names = [model.repo_id, model.base_repo, model.gguf_filename].join(" ");
  if (!names.includes("2512")) return null;
  return "This ControlNet was made for the first Qwen-Image and has little effect on Qwen-Image-2512. Load Qwen-Image to use it.";
}
