// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import type * as ModelChecksApi from "../src/features/settings/api/model-checks.ts";
import * as routeAbsent from "../src/features/settings/api/settings-route-absent.ts";
import * as formatFastApiError from "../src/lib/format-fastapi-error.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function client(response: () => Response) {
  const requests: { path: string; init?: RequestInit }[] = [];
  const api = loadWithStubs<typeof ModelChecksApi>(
    new URL("../src/features/settings/api/model-checks.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (path: string, init?: RequestInit) => {
          requests.push({ path, init });
          return response();
        },
      },
      "@/lib/format-fastapi-error": formatFastApiError,
      "./settings-route-absent": routeAbsent,
    },
  );
  return { api, requests };
}
const read = (file: string) => readFileSync(new URL(`../src/features/settings/${file}`, import.meta.url), "utf8");

test("one check is saved without touching the other, and the stored state comes back", async () => {
  const { api, requests } = client(() => new Response(JSON.stringify({ gguf: false, remote_code: true })));
  assert.deepEqual(await api.updateModelChecks({ gguf: false }, "failed"), { gguf: false, remoteCode: true });
  assert.equal(requests[0].init?.method, "PUT");
  assert.deepEqual(JSON.parse(String(requests[0].init?.body)), { gguf: false });
});

test("a server without the setting shows no section, and a refused save says why", async () => {
  const gone = client(() => new Response("", { status: 404 }));
  await assert.rejects(gone.api.loadModelChecks("failed"), (error) => routeAbsent.isSettingsRouteAbsent(error));
  const refused = client(() => new Response(JSON.stringify({ detail: "No." }), { status: 403 }));
  await assert.rejects(refused.api.updateModelChecks({ remoteCode: false }, "failed"), { message: "No." });
});

test("only the owner sees the checks, and each asks before it is turned off", () => {
  assert.match(read("tabs/sandbox-tab.tsx"), /\{isOwner \? <ModelChecksSection \/> : null\}/);
  const section = read("components/model-checks-section.tsx");
  assert.match(section, /<ProtectionSwitchRow[^]*offTitle=[^]*offDescription=/);
  assert.match(section, /const CHECKS = \["gguf", "remoteCode"\]/);
});
