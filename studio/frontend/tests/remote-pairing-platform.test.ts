// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A remote Tauri target has no local port, but it must still read the hub's
// /api/health verdict instead of falling back to this computer's platform.

import assert from "node:assert/strict";
import { register } from "node:module";
import { after, test } from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

register("./helpers/vite-env-loader.mjs", import.meta.url);
registerBundlerResolver();

const values = new Map<string, string>();
const storage = {
  get length() {
    return values.size;
  },
  key: (index: number) => [...values.keys()][index] ?? null,
  getItem: (key: string) => values.get(key) ?? null,
  setItem: (key: string, value: string) => {
    values.set(key, String(value));
  },
  removeItem: (key: string) => {
    values.delete(key);
  },
  clear: () => values.clear(),
};

Object.defineProperty(globalThis, "window", {
  configurable: true,
  value: {
    __TAURI_INTERNALS__: {},
    localStorage: storage,
    location: { protocol: "tauri:", href: "tauri://localhost/" },
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
  },
});
Object.defineProperty(globalThis, "localStorage", {
  configurable: true,
  value: storage,
});
Object.defineProperty(globalThis, "navigator", {
  configurable: true,
  value: { platform: "Win32", userAgent: "Windows" },
});

const { resetApiBase } = await import(
  "../src/lib/api-base.ts"
);
const { setRemoteApiBase } = await import(
  "../src/lib/api-target.ts"
);
const { fetchDeviceType, usePlatformStore } = await import(
  "../src/config/env.ts"
);

const previousFetch = globalThis.fetch;
after(() => {
  globalThis.fetch = previousFetch;
});

function hubHealth(chatOnly: boolean): Response {
  return Response.json({
    device_type: "linux",
    apple_silicon: true,
    file_manager: "files",
    chat_only: chatOnly,
    chat_only_reason: chatOnly ? "no_gpu" : null,
    cpu_training: false,
    mlx_inference: null,
    version: "2026.1.1",
  });
}

test("a remote Tauri target reads hub health for device, chat-only, and picker gating", async () => {
  values.clear();
  resetApiBase();
  setRemoteApiBase("office", "https://office.example.com");
  const requests: string[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    requests.push(String(input));
    return hubHealth(true);
  }) as typeof fetch;

  assert.equal(await fetchDeviceType({ force: true }), "linux");
  assert.deepEqual(requests, ["https://office.example.com/api/health"]);
  assert.equal(usePlatformStore.getState().fetched, true);
  assert.equal(usePlatformStore.getState().isChatOnly(), true);
  assert.equal(usePlatformStore.getState().isTrainUnavailable(), true);

  globalThis.fetch = (async (input: RequestInfo | URL) => {
    requests.push(String(input));
    return hubHealth(false);
  }) as typeof fetch;
  assert.equal(await fetchDeviceType({ force: true }), "linux");
  assert.equal(usePlatformStore.getState().isChatOnly(), false);
  assert.equal(usePlatformStore.getState().isTrainUnavailable(), false);
  assert.deepEqual(requests, [
    "https://office.example.com/api/health",
    "https://office.example.com/api/health",
  ]);
});

test("a local Tauri target with no port still uses the desktop fallback without a request", async () => {
  values.clear();
  resetApiBase();
  let fetches = 0;
  globalThis.fetch = (async () => {
    fetches += 1;
    return hubHealth(false);
  }) as typeof fetch;

  assert.equal(await fetchDeviceType({ force: true }), "windows");
  assert.equal(fetches, 0);
  assert.equal(usePlatformStore.getState().isChatOnly(), false);
});
