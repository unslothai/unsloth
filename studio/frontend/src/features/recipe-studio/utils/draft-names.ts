// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { NodeConfig } from "../types";

/** The configs as the user sees them, with names that cannot be used yet. */
export function withDraftNames(
  configs: Record<string, NodeConfig>,
  nameDrafts: Record<string, string>,
): Record<string, NodeConfig> {
  let next = configs;
  for (const [id, name] of Object.entries(nameDrafts)) {
    if (configs[id] && configs[id].name !== name) {
      next = { ...next, [id]: { ...configs[id], name } };
    }
  }
  return next;
}
