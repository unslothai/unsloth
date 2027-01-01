// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GpuDropout } from "@/hooks/use-system";
import { displayDay, withTimeFormat } from "../lib/time-format.ts";

export function dropoutKey(drop: GpuDropout): string {
  return `${drop.pci_id}@${drop.lost_at}`;
}

export function shownDropouts(
  drops: readonly GpuDropout[] | undefined,
  dismissed: readonly string[],
): GpuDropout[] {
  return (drops ?? []).filter((drop) => !dismissed.includes(dropoutKey(drop)));
}

export function dropoutTime(seconds: number, locale?: string, now = new Date()): string {
  const at = new Date(seconds * 1000);
  const today = displayDay(at.getTime()).toDateString() === displayDay(now.getTime()).toDateString();
  return at.toLocaleString(
    locale,
    withTimeFormat(
      {
        ...(today ? {} : { month: "short", day: "numeric" }),
        hour: "numeric",
        minute: "2-digit",
      },
      locale,
    ),
  );
}
