// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { LoraSpecInput } from "../api";

/** Split on the LAST colon so an id containing ':' survives. */
export function lorasFromRecipe(entries: readonly string[] | null | undefined): LoraSpecInput[] {
  return (entries ?? []).flatMap((entry) => {
    const at = entry.lastIndexOf(":");
    const weight = Number(entry.slice(at + 1));
    return at > 0 && Number.isFinite(weight) ? [{ id: entry.slice(0, at), weight }] : [];
  });
}
