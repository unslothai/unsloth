// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { enText } from "./helpers/en-text.ts";

register("./store-stub-resolver.mjs", import.meta.url);
const {
  classifyFetchFailure,
  fetchWithTimeout,
  getHubPhase,
  getLastHubFailure,
  hubAuthFailure,
  hubResponseFailure,
  markRemoteNetworkOnline,
  sanitizeHubErrorMessage,
} = await import("../src/features/hub/lib/network.ts");

import { readText } from "./helpers/kit.ts";

const HF = "https://huggingface.co";

function installWindow() {
  const listeners = new Map<string, Set<() => void>>();
  (globalThis as Record<string, unknown>).window = {
    addEventListener(type: string, fn: () => void) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type)?.add(fn);
    },
    removeEventListener(type: string, fn: () => void) {
      listeners.get(type)?.delete(fn);
    },
    dispatchEvent(event: { type: string }) {
      for (const fn of listeners.get(event.type) ?? []) fn();
      return true;
    },
    location: { href: "http://127.0.0.1:8888/hub" },
  };
}

test("a 401 is a refused token; 403, 404, 429 and 5xx are not", () => {
  const rejected = hubAuthFailure({ status: 401 }, HF);
  assert.equal(rejected?.kind, "auth-rejected");
  assert.equal(rejected?.status, 401);
  assert.equal(rejected?.origin, HF);
  assert.match(rejected?.message ?? "", /refused the saved Hugging Face token/);
  for (const status of [403, 404, 429, 500, 502, 503]) {
    assert.equal(hubAuthFailure({ status }, HF), null, `status ${status}`);
  }
});

test("the SDK's error text is enough when the status was not kept", () => {
  for (const message of [
    "OAuth token verification failed: Invalid Compact JWS",
    "Invalid credentials in Authorization header",
  ]) {
    assert.equal(hubAuthFailure({ message }, HF)?.kind, "auth-rejected", message);
  }
  // A bare 401 can be the Studio relay's own session answer, not a Hugging Face token refusal.
  for (const message of [
    "Api error with status 401",
    "Unauthorized",
    "Api error with status 403",
    "Api error with status 404",
    "Api error with status 429",
    "You have exceeded our hourly quotas for action: api. Too many requests",
    "Api error with status 503",
    "Failed to fetch",
    "Unexpected token < in JSON at position 0",
    "",
  ]) {
    assert.equal(hubAuthFailure({ message }, HF), null, message);
  }
  assert.equal(hubAuthFailure({ message: null }, HF), null);
});

test("a 429 is named as a rate limit, not an unreachable Hub", () => {
  for (const message of [
    "Api error with status 429",
    "You have exceeded our hourly quotas for action: api. Too many requests",
    "We had to rate limit your IP (203.0.113.7).",
    "Model filter metadata request failed (HTTP 429)",
  ]) {
    const failure = hubResponseFailure({ message }, HF);
    assert.equal(failure?.kind, "rate-limited", message);
    assert.doesNotMatch(failure?.message ?? "", /network connection/);
  }
  assert.equal(
    hubResponseFailure({ message: "Invalid credentials in Authorization header" }, HF)?.kind,
    "auth-rejected",
  );
  const searched = sanitizeHubErrorMessage(
    "Api error with status 503. URL: https://huggingface.co/api/models?search=rate+limit",
  );
  for (const message of [searched, "Failed to fetch", "no model org/x-429", ""]) {
    assert.equal(hubResponseFailure({ message }, HF), null, message);
  }
});

test("an explicit status wins over the text", () => {
  assert.equal(hubAuthFailure({ status: 403, message: "Unauthorized" }, HF), null);
});

test("network failures keep their own kinds", () => {
  assert.equal(
    classifyFetchFailure(new TypeError("Failed to fetch"), HF).kind,
    "network-opaque",
  );
  assert.equal(classifyFetchFailure(new Error("x"), HF, { timedOut: true }).kind, "timeout");
});

test("a 401 answer does not back the Hub off or record an outage", async () => {
  installWindow();
  markRemoteNetworkOnline();
  const original = globalThis.fetch;
  globalThis.fetch = (async () =>
    new Response(JSON.stringify({ error: "OAuth token verification failed" }), {
      status: 401,
      headers: { "Content-Type": "application/json" },
    })) as typeof fetch;
  try {
    const response = await fetchWithTimeout(`${HF}/api/models?search=qwen`, {}, 1_000);
    assert.equal(response.status, 401);
    // Offline fallbacks and backoff key off this phase, so a refused token must not trip them.
    assert.equal(getHubPhase(HF), "available");
    assert.equal(getLastHubFailure(HF), null);
  } finally {
    globalThis.fetch = original;
  }
});

test("the discovery feed names a refused token instead of an unreachable Hub", async () => {
  const search = await readText("../src/features/hub/hooks/use-discover-search.ts");
  assert.match(
    search,
    /isDiscoverTab\s*\?\s*\(failure \?\? hubResponseFailure\(\{ message: rawSearchError \}\)\)\s*:\s*null,/,
  );
  const states = await readText("../src/features/hub/catalog/catalog-states.tsx");
  const describe = states.slice(
    states.indexOf("function describeFailure"),
    states.indexOf("\nfunction UseModelScopeButton"),
  );
  const branch = describe.slice(describe.indexOf('case "auth-rejected":'));
  assert.match(branch, /"composerModelPicker\.hubFailure\.tokenRejected"/);
  assert.match(
    enText("composerModelPicker.hubFailure.tokenRejected", { hub: "X" }),
    /rejected your token/,
  );
  assert.match(branch, /offlineLike: false/);
  assert.match(branch, /tokenRejected: true/);
  assert.equal(states.match(/hubResponseFailure\(\{ message \}\)/g)?.length, 2);
  assert.equal(states.match(/\{tokenRejected \? <UpdateTokenButton \/> : null\}/g)?.length, 2);
  assert.equal(states.match(/!offlineLike && !tokenRejected \? <UseModelScopeButton \/>/g)?.length, 2);
  assert.match(states, /openSettings\("general"\)/);
  assert.match(states, /\(failure && failure\.kind !== "rate-limited"\) \|\| !message \? null/);
});
