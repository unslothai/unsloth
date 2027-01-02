// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const API_KEY_EXPIRY_PRESETS = [
  { label: "Never", value: null as number | null },
  { label: "1d", value: 1 },
  { label: "7d", value: 7 },
  { label: "30d", value: 30 },
  { label: "90d", value: 90 },
  { label: "365d", value: 365 },
];

export const MAX_CUSTOM_EXPIRY_DAYS = 36500;

export function parseCustomExpiryDays(raw: string): number | null {
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const days = Number(trimmed);
  if (!Number.isSafeInteger(days) || days < 1 || days > MAX_CUSTOM_EXPIRY_DAYS) {
    return null;
  }
  return days;
}
