// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

type Copy = { repo_id: string; size_bytes: number; cache_path?: string; cache_ref?: string };
type Impact = { repo_id: string; variant?: string; blocked_by: string[]; delete_with?: Copy[] };

function load() {
  return loadWithStubs<{
    deleteConfirmGate: (impact: Impact | null) => { blocked: boolean; confirmLabel?: string };
    listedDependents: (impact: Impact | null) => Copy[];
  }>(new URL("../src/features/hub/catalog/delete-impact.tsx", import.meta.url), {
    react: {},
    "react/jsx-runtime": stubJsxRuntime(),
    "@/features/hub/lib/format": {},
    "@/i18n": {
      translate: (key: string, values?: { count: number }) =>
        `${key.split(".").at(-1)}${values ? `:${values.count}` : ""}`,
    },
    "../inventory": {},
    "../stores/hf-token-store": {},
  });
}

const base: Copy = { repo_id: "Org/Base", size_bytes: 14, cache_path: "/hub/base" };
const quant: Copy = { repo_id: "Org/Quant", size_bytes: 4, cache_ref: "ref-1" };

test("the button names how many models the delete covers", () => {
  const { deleteConfirmGate } = load();
  assert.deepEqual(deleteConfirmGate(null), { blocked: false });
  assert.deepEqual(deleteConfirmGate({ repo_id: "Org/FP8", blocked_by: [] }), { blocked: false });
  assert.deepEqual(
    deleteConfirmGate({ repo_id: "Org/FP8", blocked_by: ["Org/Base"], delete_with: [base] }),
    { blocked: false, confirmLabel: "deleteBoth" },
  );
  // Two cached copies of one model still count once.
  assert.deepEqual(
    deleteConfirmGate({
      repo_id: "Org/FP8",
      blocked_by: ["Org/Base", "Org/Quant"],
      delete_with: [quant, base, { ...base, cache_path: "/old/base" }],
    }),
    { blocked: false, confirmLabel: "deleteAll:3" },
  );
});

test("a blocked delete with nothing listed stays disabled", () => {
  const { deleteConfirmGate } = load();
  assert.deepEqual(deleteConfirmGate({ repo_id: "Org/FP8", blocked_by: ["Org/Base"] }), {
    blocked: true,
  });
});

test("the confirmed delete names the copies the dialog listed, and none otherwise", () => {
  const { listedDependents } = load();
  assert.deepEqual(
    listedDependents({ repo_id: "Org/FP8", blocked_by: ["Org/Base"], delete_with: [quant, base] }),
    [quant, base],
  );
  assert.deepEqual(listedDependents({ repo_id: "Org/FP8", blocked_by: [] }), []);
  assert.deepEqual(listedDependents(null), []);
});

test("every deleteCachedModel behind an impact dialog passes the listed copies", () => {
  const read = (path: string) =>
    readFileSync(new URL(`../src/features/${path}`, import.meta.url), "utf8");
  for (const [path, calls] of [
    ["model-picker/components/model-selector/pickers.tsx", 6],
    ["hub/catalog/models-catalog-rows.tsx", 1],
    ["hub/catalog/gguf-download-card.tsx", 1],
    ["hub/catalog/local-on-device-card.tsx", 1],
    ["hub/catalog/safetensors-download-card.tsx", 1],
    ["settings/components/hf-cache-model-clear.tsx", 1],
  ] as const) {
    const passed = read(path).match(/false,\s*(together|listedDependents\(\w+\)),\s*\)/g);
    assert.equal(passed?.length, calls, path);
  }
});

test("a file in the user's own folder and an unreadable folder are both named", () => {
  const { DeleteImpactSummary } = loadWithStubs<{
    DeleteImpactSummary: (props: { impact: unknown }) => unknown;
  }>(new URL("../src/features/hub/catalog/delete-impact.tsx", import.meta.url), {
    react: {},
    "react/jsx-runtime": stubJsxRuntime(),
    "@/features/hub/lib/format": { formatBytes: String },
    "@/i18n": {
      useT: () => (key: string, values?: object) =>
        `${key.split(".").at(-1)}:${Object.values(values ?? {}).join()}`,
    },
    "../inventory": {},
    "../stores/hf-token-store": {},
  });
  const said = (impact: object) =>
    JSON.stringify(
      DeleteImpactSummary({
        impact: {
          repo_id: "Org/Base",
          reclaimed_bytes: 1,
          retained_companions: [],
          freeable_companions: [],
          blocked_by: [],
          ...impact,
        },
      }),
    );
  const blocked = said({ blocked_by: ["my.gguf"], own_files_blocking: ["my.gguf"] });
  assert.match(blocked, /blocked:my\.gguf/);
  assert.match(blocked, /ownFiles:my\.gguf/);
  assert.doesNotMatch(said({ blocked_by: ["Org/Quant"] }), /ownFiles/);
  assert.match(said({ unread_folders: ["D:/models"] }), /unread:D:\/models/);
  assert.doesNotMatch(said({}), /unread/);
});
