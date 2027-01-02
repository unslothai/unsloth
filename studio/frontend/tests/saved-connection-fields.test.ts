// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { parseServerTime, savedConnectionFields } from "../src/features/chat/external-providers.ts";
import { readSrc } from "./helpers/kit.ts";

const ROW = {
  id: "c1",
  provider_type: "custom",
  display_name: "Mine",
  base_url: "http://127.0.0.1:9",
  is_enabled: true,
  has_api_key: true,
  created_at: "2026-01-02T03:04:05Z",
  updated_at: "2026-01-03T03:04:05Z",
};

test("a full server row maps every shared field", () => {
  assert.deepEqual(
    savedConnectionFields({
      ...ROW,
      api_type: "responses",
      max_output_tokens: 4096,
      auto_compact_tokens: 9000,
      first_token_timeout_minutes: 0,
      auto_compact_percent: 60,
      auto_compact_percent_by_model: { big: 80 },
      compaction_mode: "rolling",
      request_usage: true,
      remote_tools_only: true,
      hold_mcp_tools: true,
      shared: true,
    }),
    {
      backendProviderType: "custom",
      name: "Mine",
      baseUrl: "http://127.0.0.1:9",
      apiType: "responses",
      decisionsOnly: false,
      maxOutputTokens: 4096,
      autoCompactTokens: 9000,
      firstTokenTimeoutMinutes: 0,
      autoCompactPercent: 60,
      autoCompactPercentByModel: { big: 80 },
      compactionMode: "rolling",
      requestUsage: true,
      remoteToolsOnly: true,
      holdMcpTools: true,
      hasApiKey: true,
      shared: true,
      updatedAt: Date.parse(ROW.updated_at),
    },
  );
});

test("null columns are unset, and usage is a custom connection's alone", () => {
  const fields = savedConnectionFields({ ...ROW, provider_type: "openai", max_output_tokens: null, request_usage: true });
  assert.equal(fields.maxOutputTokens, undefined);
  assert.equal(fields.requestUsage, undefined);
  assert.equal(fields.shared, false);
  assert.equal(savedConnectionFields(ROW).requestUsage, false);
});

test("a time the server did not send is now", () => {
  const before = Date.now();
  assert.ok(parseServerTime("") >= before);
  assert.equal(parseServerTime(ROW.created_at), Date.parse(ROW.created_at));
});

test("what the server's row does not decide alike stays with each caller", () => {
  assert.deepEqual(
    ["id", "models", "extraHeaders", "reasoningConfig", "authKind", "authStatus", "sharedByOwner", "createdAt"].filter(
      (key) => key in savedConnectionFields(ROW),
    ),
    [],
  );
  const dialog = readSrc("features/chat/chat-providers-dialog.tsx");
  assert.equal(dialog.match(/\.\.\.savedConnectionFields\((created|updated)\),/g)?.length, 2);
});
