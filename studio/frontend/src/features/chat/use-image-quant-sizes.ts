// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* eslint-disable no-restricted-imports -- as the other callers of the plan */
import { keptMediaDownloadPlan } from "@/features/hub/lib/media-download-plan";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import { useInventoryVersion } from "@/features/hub/stores/inventory-events";
import { useEffect, useMemo, useState } from "react";
import { type ImageQuantRow, quantPartsKey, quantsToPlan } from "./create-image-mode";

/** Bytes of the text encoder and VAE that go with the quants of the open row, by `quantPartsKey`. */
export function useImageQuantParts(
  repoId: string | null,
  rows: readonly ImageQuantRow[],
): ReadonlyMap<string, number> {
  const inventory = useInventoryVersion();
  const wanted = useMemo(() => JSON.stringify([repoId, quantsToPlan(rows)]), [repoId, rows]);
  const [parts, setParts] = useState<{ wanted: string; bytes: ReadonlyMap<string, number> }>({
    wanted: "",
    bytes: new Map(),
  });
  useEffect(() => {
    let live = true;
    const [repo, quants] = JSON.parse(wanted) as [string | null, ImageQuantRow[]];
    for (const quant of repo ? quants : []) {
      void keptMediaDownloadPlan(
        "images",
        {
          model_path: repo as string,
          gguf_filename: quant.filename,
          model_kind: "gguf",
          hf_token: hfApiToken(getHfToken()),
        },
        inventory,
      )
        .then((plan) => {
          const bytes = (plan.required_bytes ?? 0) - (plan.checkpoint_bytes || quant.sizeBytes);
          if (!live || plan.plan_failed || bytes <= 0) return;
          setParts((prev) => ({
            wanted,
            bytes: new Map(prev.wanted === wanted ? prev.bytes : []).set(quantPartsKey(quant), bytes),
          }));
        })
        .catch(() => undefined);
    }
    return () => {
      live = false;
    };
  }, [wanted, inventory]);
  return parts.wanted === wanted ? parts.bytes : new Map();
}
