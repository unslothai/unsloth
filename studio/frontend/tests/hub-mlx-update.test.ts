// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (path: string) =>
  readFileSync(new URL(`../src/features/hub/catalog/${path}`, import.meta.url), "utf8");

test("a downloaded MLX copy offers the Update GGUF quants do, written into its own cache", () => {
  const action = read("mlx-update-action.tsx");
  const folders = read("mlx-precision-card.tsx");
  const root = read("safetensors-download-card.tsx");
  const section = read("download-section.tsx");
  for (const [source, pin] of [
    [action, /\.\.\.\(cachePath\s*\? \{ updateCachePath: cachePath \}\s*: \{ downloadDir: null \}\)/],
    // A finished download invalidates the listing, so the verdict is read again; unknown is no Update.
    [action, /useGgufVariantsCacheVersion\(repoId\)[\s\S]*checking = enabled && online;[\s\S]*return checking && answer\?\.key === key && answer\.stale;/],
    // That refetch keeps the card and the picked folder; another repo's listing never shows.
    [folders, /\}, \[repoId, hfToken, version, scope\]\);/],
    [folders, /fetched\?\.scope === scope \? fetched\.listing : null/],
    [folders, /picked\?\.scope === scope \? picked\.quant : listing\?\.default_variant/],
    [folders, /fetched\?\.version === version &&\s*online &&\s*chosen\.downloaded === true &&\s*chosen\.update_available === true &&\s*!jobActive &&\s*!runPending &&\s*!isLoadingThisModel &&/],
    [folders, /activeQuant\?\.toLowerCase\(\) !== chosen\.quant\.toLowerCase\(\)/],
    [folders, /variant=\{chosen\.quant\}[\s\S]{0,120}cachePath=\{cachePath\}/],
    [root, /useMlxRootUpdate\(\s*repoId,\s*loadId,\s*checkMlxUpdate && installed && !checkpoint && !isPartial,\s*\)/],
    [root, /mlxRootStale &&\s*!hubPlan &&\s*!downloading &&\s*!repoPeerActive &&\s*!cancelling &&\s*!downloadAction\.starting &&\s*!isActive &&\s*!isLoadingThisModel &&\s*!runPending;/],
    // A folder-only copy is not installed as a root checkpoint, so its folder load id is never checked.
    [section, /isDownloaded=\{isDownloaded && !foldersOnly\}[\s\S]*checkMlxUpdate=\{isMlx\}\s*loadId=\{loadId\}/],
    [section, /cachePath=\{cachePath\}\s*activeQuant=\{activeQuant\}\s*isLoadingThisModel=\{isLoadingThisModel\}/],
    [read("model-inspector.tsx"), /onRunPrecision=\{precisionRunAction\}\s*loadId=\{model\.loadId\}/],
  ] as const) {
    assert.match(source, pin);
  }
});
