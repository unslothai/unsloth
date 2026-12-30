// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ResolvedControl, resolvedRequestSelectValue } from "../../../lib/resolved-precision.ts";

/** The speed controls the loaded model runs with, which the reseed after a load leaves alone. Null: not recorded. */
export function loadedSpeedControls(record: Record<string, ResolvedControl> | null | undefined) {
  return {
    speedMode: resolvedRequestSelectValue(record?.speed_mode, (v) =>
      (["auto", "off", "eager", "default", "max"] as const).find((o) => o === v) ?? null,
    ),
    transformerCache: resolvedRequestSelectValue(record?.transformer_cache, (v) =>
      (["auto", "off", "fbcache", "static"] as const).find((o) => o === v) ?? null,
    ),
    cpuOffload: record?.cpu_offload ? record.cpu_offload.source !== "auto" : null,
  };
}
