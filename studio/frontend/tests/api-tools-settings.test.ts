// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The two API switches: tools default to on, MCP to off, and both screens show them.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const read = (path: string) =>
  readFileSync(new URL(`../src/${path}`, import.meta.url), "utf8");

test("tools default to on and MCP to off when the server says nothing", async () => {
  const { normalizeApiTools } = await import(
    "../src/features/settings/api/api-tools-state.ts"
  );
  assert.deepEqual(normalizeApiTools({}), {
    enableTools: true,
    enableMcp: false,
  });
  assert.deepEqual(
    normalizeApiTools({ enable_tools: false, enable_mcp: true }),
    {
      enableTools: false,
      enableMcp: true,
    },
  );
});

test("Settings > API and the API & Serving page both show the two switches", () => {
  const settings = read("features/settings/tabs/api-keys-tab.tsx");
  const page = read("features/api-monitor/api-monitor-page.tsx");
  assert.match(settings, /<ApiToolsRows \/>/);
  assert.match(page, /<ApiToolsRows \/>/);
  const rows = read("features/settings/components/api-tools-section.tsx");
  assert.match(rows, /label="Enable tools"/);
  assert.match(rows, /label="Enable MCP"/);
});
