// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

type Copy = { repo_id: string; size_bytes: number; cache_path?: string; cache_ref?: string };
type Impact = { repo_id: string; variant?: string; blocked_by: string[]; delete_with?: Copy[] };

function load(fail?: string) {
  const calls: unknown[][] = [];
  const mod = loadWithStubs<{
    deleteConfirmGate: (impact: Impact | null) => { blocked: boolean; confirmLabel?: string };
    deleteListedDependents: (impact: Impact | null) => Promise<void>;
  }>(new URL("../src/features/hub/catalog/delete-impact.tsx", import.meta.url), {
    react: {},
    "react/jsx-runtime": stubJsxRuntime(),
    "@/features/hub/lib/format": {},
    "@/i18n": {
      translate: (key: string, values?: { count: number }) =>
        `${key.split(".").at(-1)}${values ? `:${values.count}` : ""}`,
    },
    "../inventory": {
      deleteCachedModel: async (...args: unknown[]) => {
        calls.push(args);
        if (args[0] === fail) throw new Error("Unload the model before deleting");
      },
    },
    "../stores/hf-token-store": { useHfTokenStore: { getState: () => ({ token: "t" }) } },
  });
  return { ...mod, calls };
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

test("the listed copies are deleted in order, each naming the whole set", async () => {
  const run = load();
  await run.deleteListedDependents({
    repo_id: "Org/FP8",
    variant: "Q4_K_M",
    blocked_by: ["Org/Base"],
    delete_with: [quant, base],
  });
  const together = { "Org/FP8": "Q4_K_M", "Org/Quant": null, "Org/Base": null };
  assert.deepEqual(run.calls, [
    ["Org/Quant", undefined, "t", "ref-1", false, together],
    ["Org/Base", undefined, "t", "/hub/base", false, together],
  ]);
});

test("a refused delete stops the rest", async () => {
  const run = load("Org/Quant");
  await assert.rejects(
    run.deleteListedDependents({
      repo_id: "Org/FP8",
      blocked_by: ["Org/Base"],
      delete_with: [quant, base],
    }),
    /Unload the model/,
  );
  assert.equal(run.calls.length, 1);
});
