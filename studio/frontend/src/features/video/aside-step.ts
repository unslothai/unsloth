// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function asideStep<T>(
  usable: boolean | null,
  value: T | null,
  kept: T | null,
  free: boolean,
): { kept: T | null; put?: T | null } {
  if (usable === null) {
    return { kept };
  }
  if (!usable) {
    return value === null ? { kept } : { kept: value, put: null };
  }
  return kept !== null && value === null && free
    ? { kept: null, put: kept }
    : { kept: null };
}
