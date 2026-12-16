// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Settings > Resources keeps the iGPU advice after its 12 s toast, and undoes "Don't show again".

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

register("./helpers/igpu-carveout-resolver.mjs", import.meta.url);

const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");
const { carveoutTipRow, parseCarveoutNoticeState } = await import(
  "../src/features/igpu-carveout/types.ts"
);
const { fetchCarveoutNotice, restoreCarveoutNotice } = await import(
  "../src/features/igpu-carveout/api/igpu-carveout-notice.ts"
);

const ADVICE = {
  current_gb: 32,
  needed_gb: 42.9,
  suggested_gb: 48,
  machine_gb: 127.8,
  host_left_gb: 79.8,
  message: "Weights need about 43 GB but only 32 GB is allocated to the integrated GPU.",
};

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status });
}

test("the state carries the advice and the allocation it was dismissed at", () => {
  assert.deepEqual(parseCarveoutNoticeState({ dismissed_at_gb: 32, advice: ADVICE }), {
    advice: ADVICE,
    dismissedAtGb: 32,
  });
});

test("a payload without either field reads as nothing to show", () => {
  for (const value of [null, undefined, "x", {}, { advice: null, dismissed_at_gb: null }]) {
    assert.deepEqual(parseCarveoutNoticeState(value), {
      advice: null,
      dismissedAtGb: null,
    });
  }
});

test("a partial advice or a non-finite dismissal is dropped, not guessed at", () => {
  const state = parseCarveoutNoticeState({
    advice: { ...ADVICE, message: "" },
    dismissed_at_gb: Number.POSITIVE_INFINITY,
  });
  assert.deepEqual(state, { advice: null, dismissedAtGb: null });
  assert.equal(parseCarveoutNoticeState({ dismissed_at_gb: "32" }).dismissedAtGb, null);
});

test("no advice and no dismissal shows no row", () => {
  assert.equal(carveoutTipRow(null), null);
  assert.equal(carveoutTipRow({ advice: null, dismissedAtGb: null }), null);
});

test("advice that was never dismissed is shown, with nothing to undo", () => {
  assert.deepEqual(carveoutTipRow({ advice: ADVICE, dismissedAtGb: null }), {
    message: ADVICE.message,
    canRestore: false,
  });
});

test("dismissed advice is still shown, and can be turned back on", () => {
  assert.deepEqual(carveoutTipRow({ advice: ADVICE, dismissedAtGb: 32 }), {
    message: ADVICE.message,
    canRestore: true,
  });
});

test("a dismissal with no model loaded still offers the way back", () => {
  assert.deepEqual(carveoutTipRow({ advice: null, dismissedAtGb: 32 }), {
    message: null,
    canRestore: true,
  });
});

test("the state is read from the settings endpoint", async () => {
  const seen: Array<{ url: string; method?: string }> = [];
  setAuthFetchHandler((url, init) => {
    seen.push({ url, method: init?.method });
    return json({ dismissed_at_gb: 32, advice: ADVICE });
  });
  assert.deepEqual(await fetchCarveoutNotice(), { advice: ADVICE, dismissedAtGb: 32 });
  assert.equal(seen.length, 1);
  assert.match(seen[0].url, /\/api\/settings\/igpu-carveout-notice$/);
  assert.equal(seen[0].method ?? "GET", "GET");
  setAuthFetchHandler(null);
});

test("an unreadable state is null, never a thrown error", async () => {
  setAuthFetchHandler(() => json({ detail: "nope" }, 500));
  assert.equal(await fetchCarveoutNotice(), null);
  setAuthFetchHandler(() => {
    throw new TypeError("network down");
  });
  assert.equal(await fetchCarveoutNotice(), null);
  setAuthFetchHandler(null);
});

test("show again deletes the dismissal", async () => {
  const seen: Array<{ url: string; method?: string }> = [];
  setAuthFetchHandler((url, init) => {
    seen.push({ url, method: init?.method });
    return json({ dismissed_at_gb: null });
  });
  assert.equal(await restoreCarveoutNotice(), true);
  assert.equal(seen.length, 1);
  assert.equal(seen[0].method, "DELETE");
  assert.match(seen[0].url, /\/api\/settings\/igpu-carveout-notice\/dismiss$/);
  setAuthFetchHandler(null);
});

test("a failed show again reports false so the row can say so", async () => {
  setAuthFetchHandler(() => json({ detail: "locked" }, 500));
  assert.equal(await restoreCarveoutNotice(), false);
  setAuthFetchHandler(() => {
    throw new TypeError("network down");
  });
  assert.equal(await restoreCarveoutNotice(), false);
  setAuthFetchHandler(null);
});
