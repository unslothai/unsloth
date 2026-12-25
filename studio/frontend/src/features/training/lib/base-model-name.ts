// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Named as a base model ("Qwen3-4B-Base", Gemma's "-pt"); unnamed ones ("Llama-3.2-1B") are missed. */
export function isBaseModelName(model: string | null | undefined): boolean {
  const name = (model ?? "").split("/").pop() ?? "";
  return /(?:^|[-_.])base(?:$|[-_.])|^gemma.*-pt(?:$|[-_.])/i.test(name);
}
