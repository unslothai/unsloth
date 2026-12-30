// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Settings from "../src/features/media-catalog/saved-model-settings.ts";
import * as store from "../src/features/media-catalog/saved-settings-store.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { fireWindowEvent } = installLocalStorageFake();
const SIGNED_OUT = "unsloth:auth-session-cleared";

test("a save still waiting at sign-out is not sent, and a late answer is not shown", async () => {
  const sent: string[] = [];
  const errors: string[] = [];
  let retry = () => {};
  let answer = (_: Response) => {};
  const { saveModelSettings } = loadWithStubs<typeof Settings>(
    new URL("../src/features/media-catalog/saved-model-settings.ts", import.meta.url),
    {
      react: {},
      "@/features/auth": {
        AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT,
        authFetch: (_url: string, init: RequestInit, options: { beforeRetry: () => void }) => {
          retry = options.beforeRetry;
          sent.push(JSON.parse(String(init.body)).model);
          return new Promise<Response>((resolve) => {
            answer = resolve;
          });
        },
      },
      "@/lib/toast": { toast: { error: (text: string) => errors.push(text) } },
      "./saved-settings-store": store,
    },
  );
  const recipe = { steps: 9, guidance: 1 };
  const saves = ["a/one", "a/two"].map((model) => saveModelSettings("image", model, null, recipe));
  await new Promise((resolve) => setTimeout(resolve));
  assert.doesNotThrow(retry);
  fireWindowEvent(SIGNED_OUT, {});
  assert.throws(retry);
  answer(Response.json({ image: [{ model: "a/one", ...recipe }], video: [] }));
  const next = saveModelSettings("image", "b/mine", null, recipe);
  assert.deepEqual(await Promise.all(saves), [false, false]);
  assert.equal(store.savedSettingsFor("image", "a/one"), null);
  await new Promise((resolve) => setTimeout(resolve));
  assert.deepEqual(sent, ["a/one", "b/mine"]);
  answer(Response.json({ image: [{ model: "b/mine", ...recipe }], video: [] }));
  assert.equal(await next, true);
  assert.deepEqual(errors, []);
});

test("saving video quality while matching a source preserves only the same model's saved size", async () => {
  const sent: unknown[] = [];
  const previous = { model: "org/videos/wan.gguf", steps: 20, guidance: 5, width: 704, height: 1280 };
  const rows = { image: [], video: [previous] };
  store.setSavedSettings(rows);
  const { saveModelSettings, clearModelSettings } = loadWithStubs<typeof Settings>(
    new URL("../src/features/media-catalog/saved-model-settings.ts", import.meta.url),
    {
      react: {},
      "@/features/auth": {
        AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT,
        authFetch: async (_url: string, init: RequestInit) => {
          sent.push(JSON.parse(String(init.body)).settings);
          return Response.json(rows);
        },
      },
      "@/lib/toast": { toast: { error: assert.fail } },
      "./saved-settings-store": store,
    },
  );
  const quality = { steps: 21, guidance: 4 };
  const landscape = { ...quality, width: 1280, height: 704 };
  await saveModelSettings("video", "org/videos", "wan.gguf", quality);
  await saveModelSettings("video", "org/videos", "other.gguf", quality);
  await saveModelSettings("video", "org/videos", "wan.gguf", landscape);
  await clearModelSettings("video", "org/videos", "wan.gguf");
  store.setSavedSettings(null);
  assert.deepEqual(sent, [{ ...quality, width: 704, height: 1280 }, quality, landscape, null]);
});

test("a video quality save uses the size left by the requests queued before it", async () => {
  const sent: (Settings.SavedModelSettings | null)[] = [];
  const size = { width: 704, height: 1280 };
  let row: object | null = { steps: 20, guidance: 5, ...size };
  const rows = () => ({ image: [], video: row ? [{ model: "org/wan", ...row }] : [] }) as never;
  store.setSavedSettings(null);
  const { loadSavedModelSettings, saveModelSettings, clearModelSettings } = loadWithStubs<typeof Settings>(
    new URL("../src/features/media-catalog/saved-model-settings.ts", import.meta.url),
    {
      react: {},
      "@/features/auth": {
        AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT,
        authFetch: async (_url: string, init?: RequestInit) => {
          if (init) {
            row = JSON.parse(String(init.body)).settings;
            sent.push(row as Settings.SavedModelSettings | null);
          }
          return Response.json(rows());
        },
      },
      "@/lib/toast": { toast: { error: assert.fail } },
      "./saved-settings-store": store,
    },
  );
  const quality = { steps: 21, guidance: 4 };
  await Promise.all([
    loadSavedModelSettings(),
    saveModelSettings("video", "org/wan", null, quality),
    clearModelSettings("video", "org/wan"),
    saveModelSettings("video", "org/wan", null, quality),
  ]);
  store.setSavedSettings(null);
  assert.deepEqual(sent, [{ ...quality, ...size }, null, quality]);
});
