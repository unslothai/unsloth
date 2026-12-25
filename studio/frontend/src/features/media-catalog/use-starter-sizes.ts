// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { inFlightMediaDownloadPlan } from "@/features/hub/lib/media-download-plan";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { useInventoryVersion } from "@/features/hub/stores/inventory-events";
import { loadSpecFor } from "@/features/model-picker/components/model-selector/model-catalog";
import { useEffect, useMemo, useState } from "react";
import type { MediaScope } from "./media-catalog";
import type { StarterCard } from "./starter-choice";
import { currentMediaCatalog } from "./use-media-catalog";

/** Bytes each card would download, from the planner the download prompt uses: the files depend on the engine this
 *  computer runs. Null when it could not say; absent while it is asked. */
export function useStarterSizes(scope: MediaScope, cards: readonly StarterCard[]): Readonly<Record<string, number | null>> {
  const inventory = useInventoryVersion();
  const wanted = useMemo(
    () =>
      JSON.stringify(
        cards
          .filter((card) => !card.option.downloaded)
          .map(({ entry, option }) => [entry.id, option.id, option.meta.ggufFilename ?? null]),
      ),
    [cards],
  );
  const [sizes, setSizes] = useState<{ wanted: string; bytes: Record<string, number | null> }>({ wanted: "", bytes: {} });
  useEffect(() => {
    let live = true;
    const token = hfApiToken(getHfToken());
    for (const [id, repoId, gguf] of JSON.parse(wanted) as [string, string, string | null][]) {
      const spec = gguf ? null : loadSpecFor(repoId, currentMediaCatalog()[scope]);
      void inFlightMediaDownloadPlan(
        scope === "video" ? "video" : "images",
        {
          model_path: repoId,
          gguf_filename: gguf ?? spec?.filename,
          model_kind: gguf ? "gguf" : (spec?.kind ?? "pipeline"),
          hf_token: token,
        },
        inventory,
      )
        .then((plan) => (plan.plan_failed ? null : plan.total_bytes))
        .catch(() => null)
        .then((found) => {
          if (!live) return;
          setSizes((prev) => ({ wanted, bytes: { ...(prev.wanted === wanted ? prev.bytes : {}), [id]: found } }));
        });
    }
    return () => {
      live = false;
    };
  }, [inventory, scope, wanted]);
  return sizes.wanted === wanted ? sizes.bytes : {};
}
