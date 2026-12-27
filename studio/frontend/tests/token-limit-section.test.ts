// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);
const { fireWindowEvent } = installLocalStorageFake();
const { subscribeTokenLimit, updateTokenLimit, fetchTokenLimitStatus } =
  await import("../src/features/profile/api/token-limit.ts");

test("Account and chat share one enabled-only timer; a late read cannot undo disabling", async (t) => {
  let enabled = false;
  const calls = t.mock.method(globalThis, "fetch", async () =>
    Response.json({ settings: { enabled } }),
  );
  t.mock.timers.enable({ apis: ["setInterval"] });
  const seen: boolean[] = [];
  const stop = subscribeTokenLimit((s) => seen.push(s.settings.enabled));
  const stopProfile = subscribeTokenLimit(() => {});
  await new Promise<void>((done) => setImmediate(done));
  assert.deepEqual(seen, [false]);
  calls.mock.resetCalls();
  t.mock.timers.tick(120_000);
  assert.equal(calls.mock.callCount(), 0);
  enabled = true;
  await updateTokenLimit({ enabled }, "");
  t.mock.timers.tick(60_000);
  assert.equal(calls.mock.callCount(), 2);
  await new Promise<void>((done) => setImmediate(done));
  let resolve!: (value: Response) => void;
  calls.mock.mockImplementationOnce(() => new Promise<Response>((done) => { resolve = done; }));
  const read = fetchTokenLimitStatus("");
  enabled = false;
  await updateTokenLimit({ enabled }, "");
  resolve(Response.json({ settings: { enabled: true } }));
  await read;
  assert.equal(seen.at(-1), false);
  calls.mock.resetCalls();
  t.mock.timers.tick(120_000);
  assert.equal(calls.mock.callCount(), 0);
  stop();
  stopProfile();
  assert.equal(fireWindowEvent("storage", {}), 0);
});

test("the allowance switch saves the visible draft and can always turn it off", () => {
  const SECTION = readSrc("features/settings/components/token-limit-section.tsx");
  assert.match(SECTION, /onCheckedChange=\{\(next\) => void save\(\{ enabled: next \}\)\}/);
  assert.match(SECTION, /disabled=\{busy \|\| \(!enabled && cap === null\)\}/);
  assert.match(SECTION, /\{\s*period,\s*\.\.\.\(cap === null \? \{\} : \{ limit: cap \}\)/);
});
