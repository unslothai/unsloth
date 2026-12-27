// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GpuDropout } from "@/hooks/use-system";
import { withTimeFormat } from "../lib/time-format.ts";

/** Per drop, so the next one shows again after this one is dismissed. */
export function dropoutKey(drop: GpuDropout): string {
  return `${drop.pci_id}@${drop.lost_at}`;
}

export function shownDropouts(
  drops: readonly GpuDropout[] | undefined,
  dismissed: readonly string[],
): GpuDropout[] {
  return (drops ?? []).filter((drop) => !dismissed.includes(dropoutKey(drop)));
}

export function dropoutTime(seconds: number, now = new Date()): string {
  const at = new Date(seconds * 1000);
  const today = at.toDateString() === now.toDateString();
  return at.toLocaleString(
    [],
    withTimeFormat({
      ...(today ? {} : { month: "short", day: "numeric" }),
      hour: "numeric",
      minute: "2-digit",
    }),
  );
}
