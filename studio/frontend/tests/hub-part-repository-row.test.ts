// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerStoreStubResolver } from "./helpers/kit.ts";
import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

registerStoreStubResolver();

const { dedupeSameSourceHubCacheRows } = await import(
  "../src/features/hub/inventory/inventory-dedupe.ts"
);
const { buildCachedInventoryRow, buildLocalInventoryRows } = await import(
  "../src/features/hub/inventory/view-models.ts"
);
const { missingPartsHint, missingPartsLabel, ownFileRowProblem } = await import(
  "../src/features/hub/lib/missing-parts.ts"
);

const LTX = "unsloth/LTX-2.5-FP8";

function partRow(repo: string, partOf: string, missing: string[]) {
  return buildLocalInventoryRows([
    {
      id: repo,
      display_name: repo,
      path: `/hub/${repo}`,
      source: "hf_cache",
      model_id: repo,
      model_format: "unknown",
      partial: true,
      part_of: partOf,
      missing_parts: missing,
    } as never,
  ])[0];
}

function cached(repo: string, partial: boolean) {
  const row = { repo_id: repo, model_format: "safetensors", size_bytes: 63e9, partial };
  return buildCachedInventoryRow(row as never, "safetensors");
}

test("a repository that is also its own pipeline stands once, with what is missing", () => {
  const { cachedRows, localRows } = dedupeSameSourceHubCacheRows({
    cachedRows: [cached(LTX, true), cached("org/other", false)],
    localRows: [partRow(LTX, LTX, ["vae"])],
  });
  assert.equal(localRows.length, 0);
  assert.deepEqual(cachedRows[0].missingParts, ["vae"]);
  assert.equal(cachedRows[1].missingParts, undefined);
});

test("FP8 files alone are one row", () => {
  const row = partRow("unsloth/Q-FP8", "unsloth/Q", ["text_encoder"]);
  const { localRows } = dedupeSameSourceHubCacheRows({ cachedRows: [], localRows: [row] });
  assert.deepEqual(localRows, [row]);
});

test("the row names the missing parts, not while they are being downloaded", () => {
  const row = partRow("unsloth/Q-FP8", "unsloth/Q", ["model", "text_encoder", "vae", "settings"]);
  assert.equal(missingPartsLabel(row), "Missing: model weights, text encoder, VAE, settings");
  assert.equal(missingPartsLabel({ ...row, downloading: true }), null);
  assert.equal(missingPartsLabel({ ...row, partial: false }), null);
  assert.equal(missingPartsLabel(partRow("unsloth/Q-FP8", "unsloth/Q", [])), null);
});

test("on hover the row says whose files these are", () => {
  assert.equal(
    missingPartsHint(partRow("unsloth/Q-FP8", "unsloth/Q", ["vae"])),
    "Files of unsloth/Q. Missing: VAE. Open it to download the rest.",
  );
  assert.equal(
    missingPartsHint(partRow(LTX, LTX, ["vae"])),
    "Missing: VAE. Open it to download the rest.",
  );
  assert.equal(missingPartsHint(partRow(LTX, LTX, [])), null);
});

test("an own file that cannot run says why on its row", () => {
  const own = (extra: object) =>
    buildLocalInventoryRows([
      { id: "/m/q", display_name: "q", path: "/m/q", source: "custom", ...extra } as never,
    ])[0];
  assert.equal(ownFileRowProblem(own({ problem: "This file is cut off." })), "This file is cut off.");
  assert.match(ownFileRowProblem(own({ partial: true })) ?? "", /missing or not complete/);
  assert.equal(ownFileRowProblem(own({})), null);
  assert.equal(ownFileRowProblem(partRow(LTX, LTX, ["vae"])), null);
  assert.equal(ownFileRowProblem(cached(LTX, true)), null);
});

test("Delete names the repositories whose files go with the model", () => {
  const { DeleteImpactSummary } = loadWithStubs<{
    DeleteImpactSummary: (props: { impact: unknown }) => unknown;
  }>(new URL("../src/features/hub/catalog/delete-impact.tsx", import.meta.url), {
    react: {},
    "react/jsx-runtime": stubJsxRuntime(),
    "@/features/hub/lib/format": { formatBytes: (bytes: number) => `${bytes} B` },
    "@/i18n": {
      translate: (_key: string, values: Record<string, string>) => Object.values(values).join("+"),
      useT: () => (key: string, values: Record<string, string>) =>
        `${key.split(".").at(-1)}(${values.size}, ${values.assets})`,
    },
    "@/i18n/en/surfaces": {},
    "../inventory": {},
    "../stores/hf-token-store": {},
  });
  const impact = {
    repo_id: "unsloth/Q",
    reclaimed_bytes: 17,
    retained_companions: [],
    freeable_companions: [],
    blocked_by: [],
  };
  const parts = [{ repo_id: "unsloth/Q-FP8", size_bytes: 16 }];
  const said = JSON.stringify(DeleteImpactSummary({ impact: { ...impact, own_parts: parts } }));
  assert.match(said, /ownParts\(16 B, unsloth\/Q-FP8\)/);
  assert.doesNotMatch(JSON.stringify(DeleteImpactSummary({ impact })), /ownParts/);
});
