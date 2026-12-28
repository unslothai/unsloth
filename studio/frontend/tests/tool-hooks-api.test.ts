// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as formatFastApiError from "../src/lib/format-fastapi-error.ts";
import * as routeAbsent from "../src/features/settings/api/settings-route-absent.ts";
import type * as ToolHooksApi from "../src/features/settings/api/tool-hooks.ts";

function client(response: () => Response) {
  const requests: { path: string; init?: RequestInit }[] = [];
  const api = loadWithStubs<typeof ToolHooksApi>(
    new URL("../src/features/settings/api/tool-hooks.ts", import.meta.url),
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

test("saving drops blank rows and returns what the backend stored", async () => {
  const stored = { rules: [{ id: "r1", pattern: "git push" }] };
  const { api, requests } = client(() => new Response(JSON.stringify(stored), { status: 200 }));
  const rule = { ...api.newToolHookRule(), pattern: "git push" };
  const blank = { ...api.newToolHookRule(), tool: "" };
  assert.deepEqual(await api.updateToolHooks([rule, blank], "fallback"), stored.rules);
  assert.equal(requests[0].path, "/api/settings/tool-hooks");
  assert.equal(requests[0].init?.method, "PUT");
  assert.deepEqual(JSON.parse(String(requests[0].init?.body)), { rules: [rule] });
});

test("a refused pattern surfaces the backend's reason", async () => {
  const { api } = client(
    () =>
      new Response(JSON.stringify({ detail: "Rule 1: pattern is not a valid regular expression" }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      }),
  );
  await assert.rejects(api.updateToolHooks([api.newToolHookRule()], "fallback"), /Rule 1: pattern/);
});

test("an older backend without the route reads as absent", async () => {
  const { api } = client(() => new Response("", { status: 404 }));
  await assert.rejects(api.loadToolHooks("fallback"), { name: "SettingsRouteAbsentError" });
});

test("a new rule asks before Terminal calls everywhere", () => {
  const { api } = client(() => new Response("{}"));
  const rule = api.newToolHookRule();
  assert.equal(rule.action, "ask");
  assert.equal(rule.tool, "terminal");
  assert.equal(rule.project_id, "");
  assert.equal(api.isBlankToolHookRule(rule), false);
  assert.equal(api.sameToolHookRules([rule], [{ ...rule }]), true);
  assert.equal(api.sameToolHookRules([rule], [{ ...rule, enabled: false }]), false);
});

test("damaged stored rules load as damaged, and readable ones as not", async () => {
  for (const [body, damaged] of [
    [{ rules: [], damaged: true }, true],
    [{ rules: [{ id: "r1" }] }, false],
  ] as const) {
    const { api } = client(() => new Response(JSON.stringify(body), { status: 200 }));
    assert.deepEqual(await api.loadToolHooks("fallback"), { rules: body.rules, damaged });
  }
});

test("the section treats a damaged store as a change, so saving can replace it", () => {
  const source = readFileSync(
    new URL("../src/features/settings/components/tool-rules-section.tsx", import.meta.url),
    "utf8",
  );
  assert.match(source, /const dirty = saved !== null && \(damaged \|\| !sameToolHookRules\(saved, draft\)\);/);
});
