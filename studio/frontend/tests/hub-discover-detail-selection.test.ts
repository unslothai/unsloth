// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();

const { discoverDetailSelectionId, resolveDiscoverSelection } = await import(
  "../src/features/hub/lib/selection-resolution.ts"
);

type Row = Parameters<
  typeof resolveDiscoverSelection
>[0]["discoverRows"][number];
const row = (id: string) => ({ id }) as unknown as Row;

// Feed mode: the selection resolves against the trending feed first, while the split view's
// master list (and so its auto-preview) leads with the newest release.
const TRENDING_FIRST = "unsloth/Qwen4-35B-A3B-GGUF";
const PREVIEWED = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF";
const feedRows = [row(TRENDING_FIRST), row(PREVIEWED)];
const DEFERRED_DETAIL_ID =
  /useDeferredValue\( ?discoverDetailSelectionId\( ?discoverSelectedId, ?discoverResolution\.selectedId,? ?\),? ?\)/;
const LEAVING_DISCOVER_CLEARS_PICK =
  /if \(prevIsDiscoverTab !== isDiscoverTab\) \{ setPrevIsDiscoverTab\(isDiscoverTab\); if \(!isDiscoverTab\) \{ setDiscoverSelectedId\(null\); setDiscoverSelectedSnapshot\(null\); \} \}/;
const DETAIL_READS_IT =
  /const detailSelectedId = isDiscoverTab \? deferredDiscoverDetailId : selectedId;/;

function detailId(selectionInputId: string | null): string | null {
  const { selectedId } = resolveDiscoverSelection({
    selectedId: selectionInputId,
    discoverRows: feedRows,
    filteredDiscoverRows: feedRows,
  });
  return discoverDetailSelectionId(selectionInputId, selectedId);
}

/** Repos whose detail pane (and so its variant listing fetch) mounts over a render sequence. The
 *  pane reads a deferred id, so each render first shows the previous render's id. */
function listingsFetched(
  renders: { urlModel: string | null; selectionInputId: string | null }[],
): string[] {
  const fetched: string[] = [];
  let deferred: string | null = null;
  for (const { urlModel, selectionInputId } of renders) {
    const current = detailId(selectionInputId);
    for (const shown of [deferred, current]) {
      if (urlModel !== null && shown && !fetched.includes(shown)) {
        fetched.push(shown);
      }
    }
    deferred = current;
  }
  return fetched;
}

test("the Hub landing fetches only the listing of the model it previews", () => {
  const fetched = listingsFetched([
    // Landing: no ?model yet, the pane is closed.
    { urlModel: null, selectionInputId: null },
    // The split view's auto-preview wrote ?model; the select sync has not run yet.
    { urlModel: PREVIEWED, selectionInputId: null },
    { urlModel: PREVIEWED, selectionInputId: PREVIEWED },
  ]);
  assert.deepEqual(fetched, [PREVIEWED]);
});

test("an opened Discover model still resolves, and a stale pick keeps the first-row fallback", () => {
  assert.equal(detailId(TRENDING_FIRST), TRENDING_FIRST);
  assert.equal(detailId(PREVIEWED), PREVIEWED);
  assert.equal(detailId(null), null);
  assert.equal(detailId("org/gone"), TRENDING_FIRST);
});

test("the Discover detail pane reads the opened model, not the resolver's fallback", () => {
  const source = readFileSync(
    new URL(
      "../src/features/hub/hooks/use-models-selection.ts",
      import.meta.url,
    ),
    "utf8",
  ).replace(/\s+/g, " ");
  assert.match(source, DEFERRED_DETAIL_ID);
  assert.match(source, DETAIL_READS_IT);
  assert.match(source, LEAVING_DISCOVER_CLEARS_PICK);
});
