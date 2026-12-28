// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

register("./helpers/settings-api-resolver.mjs", import.meta.url);
installLocalStorageFake();

const API = {
  enabled: true,
  auto_unload_idle_seconds: 300,
  default_enabled: false,
  idle_unload_active: true,
  auto_unload_keep_kv: true,
  auto_download_model: false,
  auto_unload_api_only: false,
  media_auto_unload_idle_seconds: 0,
  media_idle_unload_active: false,
  media_auto_switch_model: false,
};

let nextBody: Record<string, unknown> = { ...API };
const bodies: string[] = [];

globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
  if (init?.body) bodies.push(String(init.body));
  return new Response(JSON.stringify(nextBody), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}) as typeof fetch;

const {
  invalidateOpenAIAutoSwitchSettings,
  loadOpenAIAutoSwitchSettings,
  subscribeOpenAIAutoSwitchSettings,
  updateOpenAIAutoSwitchSettings,
} = await import("../src/features/settings/api/openai-auto-switch.ts");

test("a backend without the field reads as off, not as the chat toggle", async () => {
  invalidateOpenAIAutoSwitchSettings();
  const { media_auto_switch_model: _switch, ...older } = API;
  nextBody = older;
  const settings = await loadOpenAIAutoSwitchSettings();
  assert.equal(settings.enabled, true);
  assert.equal(settings.mediaAutoSwitchModel, false);
  nextBody = { ...API };
});

test("the toggle round-trips", async () => {
  invalidateOpenAIAutoSwitchSettings();
  nextBody = { ...API, media_auto_switch_model: true };
  const saved = await updateOpenAIAutoSwitchSettings({
    enabled: true,
    mediaAutoSwitchModel: true,
  });
  assert.equal(saved.mediaAutoSwitchModel, true);
  nextBody = { ...API };
});

test("saving it alone leaves the other switches untouched", async () => {
  invalidateOpenAIAutoSwitchSettings();
  bodies.length = 0;
  await updateOpenAIAutoSwitchSettings({
    enabled: true,
    mediaAutoSwitchModel: true,
  });
  assert.deepEqual(JSON.parse(bodies[0] ?? "{}"), {
    enabled: true,
    media_auto_switch_model: true,
  });
});

test("a false toggle is sent, not dropped as absent", async () => {
  invalidateOpenAIAutoSwitchSettings();
  bodies.length = 0;
  await updateOpenAIAutoSwitchSettings({
    enabled: true,
    mediaAutoSwitchModel: false,
  });
  assert.deepEqual(JSON.parse(bodies[0] ?? "{}"), {
    enabled: true,
    media_auto_switch_model: false,
  });
});

test("a saved auto-switch value reaches subscribers until they unsubscribe", async () => {
  invalidateOpenAIAutoSwitchSettings();
  const seen: boolean[] = [];
  const unsubscribe = subscribeOpenAIAutoSwitchSettings((settings) =>
    seen.push(settings.enabled),
  );
  nextBody = { ...API, enabled: false };
  await updateOpenAIAutoSwitchSettings({ enabled: false });
  unsubscribe();
  nextBody = { ...API, enabled: true };
  await updateOpenAIAutoSwitchSettings({ enabled: true });
  assert.deepEqual(seen, [false]);
});

test("a media TTL save from Model memory leaves the chat toggle stored", async () => {
  invalidateOpenAIAutoSwitchSettings();
  bodies.length = 0;
  await updateOpenAIAutoSwitchSettings({ mediaAutoUnloadIdleSeconds: 600 });
  assert.deepEqual(JSON.parse(bodies[0] ?? "{}"), {
    media_auto_unload_idle_seconds: 600,
  });
});
