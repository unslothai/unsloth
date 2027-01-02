// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

interface GgufPick {
  model: string | null | undefined;
  variant: string | null | undefined;
}

/** Whether a pick differs from the loaded GGUF. A Hub repo holds every quant, so the id alone can't tell. */
export function pickNeedsLoad(pick: GgufPick, loaded: GgufPick): boolean {
  if (!pick.model) return false;
  if (pick.model !== loaded.model) return true;
  return (
    !!pick.variant &&
    pick.variant.toLowerCase() !== (loaded.variant ?? "").toLowerCase()
  );
}
