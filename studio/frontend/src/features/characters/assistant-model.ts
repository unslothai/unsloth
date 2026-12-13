// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const base = (id: string) => id.trim().toLowerCase().replace(/:[^/:]+$/, "");

/** Whether the loaded model is the one an assistant prefers; a quant suffix ("repo:Q4_K_M") is ignored. */
export function isPreferredModel(preferred: string, loaded: string | null | undefined): boolean {
  return Boolean(loaded) && base(preferred) === base(loaded!);
}

/** "unsloth/Qwen3-8B-GGUF:Q4_K_M" as the chip shows it: "Qwen3-8B-GGUF". */
export function modelLabel(id: string): string {
  const name = id.trim().replace(/:[^/:]+$/, "");
  return name.slice(name.lastIndexOf("/") + 1) || name;
}
