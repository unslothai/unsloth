// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { HfModelResult } from "../hooks/use-hub-model-search";
import { ownerOf, repoOf } from "./format";
import {
  hasRecommendedCheckpointLikes,
  recommendedLikes,
  runsRecommendedFormat,
} from "./format-filters";
import { resolveOwnerProviderLogo } from "./provider-logos";

// Under Recommended, iconless models (no provider logo, e.g. Ornith, Inkling) show once they clear this many likes.
const MIN_ICONLESS_MODEL_LIKES = 30;

export function matchesRecommendedBrowse(
  result: HfModelResult,
  quantFormats: readonly string[],
  browsing = true,
  runsMlx = false,
  loadsCpuCheckpoints = false,
): boolean {
  const runnable = runsRecommendedFormat(
    result,
    quantFormats,
    runsMlx,
    loadsCpuCheckpoints,
  );
  return (
    (!browsing ||
      ((resolveOwnerProviderLogo(ownerOf(result.id), repoOf(result.id)) !==
        null ||
        recommendedLikes(result.likes) >= MIN_ICONLESS_MODEL_LIKES) &&
        hasRecommendedCheckpointLikes(result))) &&
    runnable
  );
}
