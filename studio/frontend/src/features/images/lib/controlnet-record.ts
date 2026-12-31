// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** `id:type:strength`; the id itself may hold a colon. */
export function controlnetFromRecipe(
  record: string | null | undefined,
): { id: string; type: string; strength: number } | null {
  const [, id, type, weight] = record?.match(/^(.+):([^:]+):([^:]+)$/) ?? [];
  const strength = Number(weight);
  return id && type && Number.isFinite(strength) ? { id, type, strength } : null;
}
