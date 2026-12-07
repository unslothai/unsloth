// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { HfModelResult } from "../hooks/use-hub-model-search";
import { ownerOf, repoOf } from "./format";
import {
  hasRecommendedCheckpointLikes,
  runsRecommendedFormat,
} from "./format-filters";
import { resolveOwnerProviderLogo } from "./provider-logos";

// Under Recommended, iconless models (no provider logo, e.g. Ornith, Inkling) show once they clear this many likes.
const MIN_ICONLESS_MODEL_LIKES = 30;

/** `runsMlx`: the host serves MLX, so MLX repos count like GGUFs. Unsloth's own uploads in a format the
 *  host runs skip the likes curation, as GGUFs do: new MLX / FP8 / NVFP4 releases start with few likes. */
export function matchesRecommendedBrowse(
  result: HfModelResult,
  quantFormats: readonly string[],
  browsing = true,
  runsMlx = false,
): boolean {
  const runnable = runsRecommendedFormat(result, quantFormats, runsMlx);
  return (
    (!browsing ||
      ((resolveOwnerProviderLogo(ownerOf(result.id), repoOf(result.id)) !==
        null ||
        (result.likes ?? 0) >= MIN_ICONLESS_MODEL_LIKES) &&
        ((runnable && ownerOf(result.id).toLowerCase() === "unsloth") ||
          hasRecommendedCheckpointLikes(result)))) &&
    runnable
  );
}
