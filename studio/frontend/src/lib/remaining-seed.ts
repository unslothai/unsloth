// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The seed field after only a part of an order was taken: the rest goes on where it stopped. */
export function remainingSeed(current: string, ordered: string, next: number): string {
  return ordered.trim() && current === ordered ? String(next) : current;
}
