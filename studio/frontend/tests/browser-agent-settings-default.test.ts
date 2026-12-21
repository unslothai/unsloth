// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";
import { readSrc } from "./helpers/kit.ts";

register("./helpers/browser-store-resolver.mjs", import.meta.url);

test("Settings can turn off an existing browser default across reloads without changing chat overrides", async () => {
  const settings = readSrc("features/settings/tabs/browser-agent-settings.tsx");
  assert.match(settings, /checked=\{enabled\}\s+onCheckedChange=\{setEnabled\}/);
  let saved = JSON.stringify({ version: 2, state: { enabled: true } });
  Object.assign(globalThis, {
    window: {
      addEventListener() {},
      localStorage: {
        getItem: () => saved,
        setItem: (_key: string, value: string) => { saved = value; },
      },
    },
  });
  const path = "../src/features/browser/agent/agent-store.ts";
  const agent = await import(path);
  assert.equal(agent.browserAgentEnabled("single:a"), true);
  agent.setBrowserAgentEnabled("single:b", true);
  agent.useBrowserAgentStore.getState().setEnabled(false);
  assert.equal(agent.browserAgentEnabled("single:a"), false);
  assert.equal(agent.browserAgentEnabled("single:b"), true);
  const reloaded = await import(path + "?reload");
  assert.equal(reloaded.browserAgentEnabled("single:a"), false);
  assert.equal(reloaded.browserAgentEnabled("single:b"), false);
});
