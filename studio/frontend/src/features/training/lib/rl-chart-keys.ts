// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TrlMetricPoint } from "../types/runtime";

export const REWARD_ISOLATION_KEY = "sandbox/python_rewards_os_isolation";

/** Metric keys worth a chart; KL stays out while all 0 (beta 0: TRL never measures it). */
export function rlChartKeys(history: readonly TrlMetricPoint[]): Set<string> {
  const keys = new Set<string>();
  let klMeasured = false;
  for (const point of history) {
    for (const [key, value] of Object.entries(point.values)) {
      if (key.startsWith("sandbox/")) {
        continue;
      }
      if (key === "kl") {
        klMeasured ||= value !== 0;
      } else {
        keys.add(key);
      }
    }
  }
  if (klMeasured) {
    keys.add("kl");
  }
  return keys;
}
