// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const DOUBLE_CLICK_MS = 500;

/** Stop and Queue take the place of Generate, so the second press of a double click lands on one of them. */
export function isSecondClick(startedAt: number | null, now: number): boolean {
  return startedAt !== null && now - startedAt < DOUBLE_CLICK_MS;
}
