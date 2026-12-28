// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const REPO = "unsloth/Qwen4-35B-A3B-GGUF";

function loadApi(answer: { ok: boolean; status: number; detail?: string }) {
  const requests: { url: string; init: RequestInit }[] = [];
  const bumps: (string | undefined)[] = [];
  let inventoryBumps = 0;
  const api = loadWithStubs<{
    deleteEngramTable: (repoId: string, precision: string) => Promise<void>;
  }>(new URL("../src/features/hub/inventory/api.ts", import.meta.url), {
    "@/features/auth": {
      authFetch: async (url: string, init: RequestInit) => {
        requests.push({ url, init });
        return { ok: answer.ok, status: answer.status };
      },
    },
    "@/features/hub/lib/abort-signals": {},
    "@/features/hub/lib/hub-token-header": {},
    "@/lib/format-fastapi-error": {
      readFastApiError: async (_response: unknown, fallback?: string) =>
        answer.detail ?? fallback,
    },
    "@/features/hub/lib/local-path": {},
    "@/features/hub/lib/network": {},
    "@/features/hub/lib/token-fingerprint": {},
    "@/features/hub/stores/inventory-events": {
      bumpInventoryVersion: () => {
        inventoryBumps += 1;
      },
    },
    "@/lib/model-lifecycle-events": {},
    "../download-manager/download-manager-state": {},
    "./gguf-variants-cache-events": {
      bumpGgufVariantsCacheVersion: (repoId?: string) => bumps.push(repoId),
    },
  });
  return { api, requests, bumps, inventoryBumps: () => inventoryBumps };
}

test("a delete names the repo and precision and refreshes the listing", async () => {
  const { api, requests, bumps, inventoryBumps } = loadApi({ ok: true, status: 200 });
  await api.deleteEngramTable(REPO, "Q8_0");
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, "/api/hub/engram-table");
  assert.equal(requests[0].init.method, "DELETE");
  assert.deepEqual(JSON.parse(String(requests[0].init.body)), {
    repo_id: REPO,
    precision: "Q8_0",
  });
  assert.deepEqual(bumps, [REPO]);
  assert.equal(inventoryBumps(), 1);
});

test("a refused delete surfaces the server's reason and still refreshes", async () => {
  const detail = "The Q8_0 Engram table is in use. Unload the model before deleting it.";
  const { api, bumps, inventoryBumps } = loadApi({ ok: false, status: 409, detail });
  await assert.rejects(api.deleteEngramTable(REPO, "Q8_0"), { message: detail });
  assert.deepEqual(bumps, [REPO]);
  assert.equal(inventoryBumps(), 0);
});

test("only a deletable row that is not the selected table gets the trash button", () => {
  const page = readSrc("features/model-picker/components/model-config-page.tsx");
  assert.match(
    page,
    /const deletable =\s*isAccountOwner &&\s*downloaded &&\s*e\.deletable === true &&\s*!sameEngramPrecision\(e\.precision, selected\);/,
  );
  assert.match(page, /sameEngramPrecision\(e\.precision, own\)\s*&&\s*e\.deletable !== true/);
  assert.match(page, /aria-keyshortcuts=\{deletable \? "Delete" : undefined\}/);
  assert.match(page, /if \(ev\.key !== "Delete"\) return;[\s\S]{0,120}setPendingDelete\(e\);/);
  assert.match(page, /\{deletable && \(/);
  assert.match(page, /deleteEngramTable\(source\.repoId, pendingDelete\.precision\)/);
  assert.match(page, /\}, \[repoId, ggufVariant, hfToken, variantsVersion\]\);/);
  assert.match(
    page,
    /useEffect\(\(\) => \{\s*setListing\(null\);\s*\}, \[repoId, ggufVariant, hfToken\]\);/,
  );
});
