// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { resolveEmbeddingModel } from "../api/embedding-model";

const PARALLEL = 4;
const known = new Map<string, number | null>();

export type ListedModel = { id: string; sizeBytes: number | null };

/** What picking each model puts on disk: often a GGUF far smaller than the listed repo. */
export function useEmbeddingDownloadSizes(
  models: readonly ListedModel[],
  enabled: boolean,
  hfToken?: string,
): ReadonlyMap<string, number | null> {
  const [, redraw] = useState(0);
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    const queue = models.filter(({ id }) => !known.has(id));
    const work = async () => {
      for (let next = queue.shift(); live && next; next = queue.shift()) {
        try {
          const plan = await resolveEmbeddingModel(next.id, { hfToken });
          // Without a GGUF the listed safetensors are what is fetched.
          const listed =
            plan.backend === "sentence-transformers" && !plan.error
              ? next.sizeBytes
              : null;
          known.set(next.id, plan.sizeBytes ?? listed);
        } catch {
          continue;
        }
        if (live) redraw((n) => n + 1);
      }
    };
    for (let i = 0; i < PARALLEL; i++) void work();
    return () => {
      live = false;
    };
  }, [models, enabled, hfToken]);
  return known;
}
