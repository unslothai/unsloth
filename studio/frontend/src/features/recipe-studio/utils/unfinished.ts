// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { NodeConfig, RecipeProcessorConfig } from "../types";

/** What the recipe part cannot hold yet, saved as typed so that reopening shows it again. */
export type UnfinishedWork = {
  blocks?: Record<string, unknown>[];
  processors?: RecipeProcessorConfig[];
};

export function unfinishedWork(
  configs: NodeConfig[],
  processors: RecipeProcessorConfig[],
): UnfinishedWork | undefined {
  if (configs.length === 0 && processors.length === 0) {
    return undefined;
  }
  const blocks = configs.map((config) => ({
    ...config,
    id: undefined,
    // Already saved beside this, and may hold pictures.
    seed_preview_rows: undefined,
  }));
  return {
    ...(blocks.length > 0 && { blocks }),
    ...(processors.length > 0 && { processors }),
  };
}

export function restoreUnfinishedBlocks(
  blocks: unknown,
  configs: NodeConfig[],
  newId: () => string,
): void {
  for (const block of (Array.isArray(blocks) ? blocks : []) as NodeConfig[]) {
    const index = configs.findIndex(
      (config) =>
        config.kind === block?.kind &&
        (config.kind === "seed" || config.name === block.name),
    );
    if (index >= 0) {
      configs[index] = { ...block, id: configs[index].id };
    } else if (block?.kind === "seed" || block?.kind === "tool_config") {
      // Only these two can be missing from the recipe part.
      configs.push({ ...block, id: newId() });
    }
  }
}
