// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Unit = "MB/s" | "Mbit/s";

export function formatLimit(mbps: number | null, unit: Unit = "MB/s") {
  if (mbps === null) {
    return "";
  }
  return String(unit === "MB/s" ? mbps / 8 : mbps);
}

export function parseLimit(draft: string, unit: Unit = "MB/s") {
  const mbps = Number(draft) * (unit === "MB/s" ? 8 : 1);
  if (mbps === 0) {
    return null;
  }
  return Number.isFinite(mbps) && mbps > 0 ? mbps : Number.NaN;
}
