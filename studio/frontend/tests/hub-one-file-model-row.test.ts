// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();

const { buildCachedInventoryRow, buildLocalInventoryRows } = await import(
  "../src/features/hub/inventory/view-models.ts",
);
const { inventoryItemSize } = await import("../src/features/hub/catalog/inventory-sort.ts");
const { dedupeSameSourceHubCacheRows, partialSetFromRows } = await import(
  "../src/features/hub/inventory/inventory-dedupe.ts",
);
const { buildDiscoverRows, discoveryInventorySignature } = await import(
  "../src/features/hub/lib/view-models.ts"
);
const LTX = "Lightricks/LTX-2.3";
const single = (extra: object) => ({
  id: LTX,
  model_id: LTX,
  inventory_id: `hf_cache:unknown:${LTX}`,
  display_name: "LTX-2.3",
  path: "/hub/models--Lightricks--LTX-2.3",
  source: "hf_cache" as const,
  size_bytes: 46e9,
  model_format: "unknown" as const,
  partial: true,
  ...extra,
});
const ready = single({ total_size_bytes: 61.4e9, elsewhere_size_bytes: 15.3e9, one_file_ready: true });

test("a model that is one file is as large as all it loads, and is not marked as unfinished", () => {
  const marks = (model: ReturnType<typeof single>) => {
    const [found] = buildLocalInventoryRows([model]);
    const [shown] = buildDiscoverRows([{ id: LTX, isGguf: false } as never], [], [found]);
    return {
      size: inventoryItemSize({ variant: "local", row: found }),
      elsewhere: found.elsewhereBytes,
      partial: partialSetFromRows([found], (item) => item.repoId).size > 0,
      discover: shown.isPartialOnDevice,
      signature: discoveryInventorySignature([], [found]).at(-1),
    };
  };
  assert.deepEqual(marks(ready), { size: 61.4e9, elsewhere: 15.3e9, partial: false, discover: false, signature: "c" });
  assert.deepEqual(marks(single({})), { size: 46e9, elsewhere: undefined, partial: true, discover: true, signature: "p" });
});

test("a ready one-file model stands above an unfinished download", () => {
  const torn = { ...single({}), id: "org/A", model_id: "org/A", inventory_id: "a", display_name: "A" };
  assert.deepEqual(buildLocalInventoryRows([torn, ready]).map((item) => item.repoId), [LTX, "org/A"]);
});

test("the list and the card of such a model show its full size", () => {
  const rows = readSrc("features/hub/catalog/models-catalog-rows.tsx");
  assert.match(rows, /row\.kind === "cache" \|\| \(row\.totalBytes && row\.repoId\) \?/);
  const view = readSrc("features/hub/hooks/use-selected-model-view.ts");
  assert.equal(view.match(/cachedTotalBytes: .*oneFileBytes\(selectedLocalRow\)/g)?.length, 2);
  assert.match(view, /row\?\.totalBytes \?\? \(row\?\.oneFileReady \? /);
});

test("the Video page lists a one-file model that is whole, once and with its full size", async () => {
  const { oneFileModelRepos } = await import(
    "../src/features/model-picker/inventory/one-file-models.ts"
  );
  const { artifactForRepoId, loadSpecFor, VIDEO_CATALOG } = await import(
    "../src/features/model-picker/components/model-selector/model-catalog.ts"
  );
  const listed = (...models: object[]) =>
    oneFileModelRepos(buildLocalInventoryRows(models as never)).map((repo) => [
      repo.repo_id,
      repo.total_size_bytes ?? repo.size_bytes,
      repo.partial,
      repo.cache_path,
    ]);
  const video = { task: "text-to-video", active_cache: true };
  const path = "/hub/models--unsloth--LTX-2.5-GGUF";
  const whole = {
    ...single({ ...video, path, one_file_ready: true, size_bytes: 71.1e9 }),
    id: "Lightricks/LTX-2.5",
    model_id: "Lightricks/LTX-2.5",
  };
  assert.deepEqual(listed({ ...ready, ...video }, whole), [
    [LTX, 61.4e9, false, ready.path],
    ["Lightricks/LTX-2.5", 71.1e9, false, path],
  ]);
  // Unfinished, in a cache that a load by id does not read, or a person's own file.
  assert.deepEqual(
    listed(
      single(video),
      { ...ready, ...video, active_cache: false },
      { ...ready, ...video, source: "custom" },
    ),
    [],
  );
  for (const id of [LTX, "Lightricks/LTX-2.5"]) {
    assert.ok(artifactForRepoId(id, VIDEO_CATALOG));
    assert.equal(loadSpecFor(id, VIDEO_CATALOG)?.kind, "single_file");
  }
  assert.match(
    readSrc("features/model-picker/inventory/use-chat-picker-inventory.ts"),
    /oneFileModelRepos\(inventory\.localRows\)/,
  );
});

test("a repository that only lends its text encoder has one row", () => {
  const repo = "unsloth/LTX-2-FP8";
  const lent = { size_bytes: 15e9, partial: true, companion_prefetch: true };
  const cached = buildCachedInventoryRow({ repo_id: repo, ...lent }, "safetensors");
  const local = buildLocalInventoryRows([
    { ...single(lent), id: repo, model_id: repo, inventory_id: `hf_cache:unknown:${repo}` },
    ready,
  ]);
  const rows = dedupeSameSourceHubCacheRows({ cachedRows: [cached], localRows: local });
  assert.deepEqual(
    [...rows.cachedRows, ...rows.localRows].map((row) => row.repoId),
    [repo, LTX],
  );
});

test("the card of a whole one-file model says so without a download plan", async () => {
  const { modelDownloadState } = await import(
    "../src/features/hub/catalog/model-download-state.ts"
  );
  const state = (view: object) => {
    const { isDownloaded, isPartial } = modelDownloadState(view as never);
    return [isDownloaded, isPartial];
  };
  const view = { isDownloaded: false, isPartial: true };
  assert.deepEqual(state({ ...view, oneFileReady: true }), [true, false]);
  assert.deepEqual(state(view), [false, true]);
  assert.match(
    readSrc("features/hub/catalog/model-inspector.tsx"),
    /onRun=\{runAction \?\? \(model\.oneFileReady \? plannedRunAction : undefined\)\}/,
  );
});
