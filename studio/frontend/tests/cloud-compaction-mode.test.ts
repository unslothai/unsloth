// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  apiCompactionRequestFields,
  compactingProviderName,
  normalizeCompactionMode,
} from "../src/features/chat/utils/auto-compaction.ts";
import { compactionNoticeKind } from "../src/features/chat/utils/context-truncation.ts";

import { readSrc } from "./helpers/kit.ts";

test("every mode but the default is sent on auto-compaction and on /compact", () => {
  for (const compactionMode of ["provider", "rolling", "checkpoint"] as const) {
  assert.deepEqual(
    apiCompactionRequestFields({
      autoCompactEnabled: true,
      contextLength: 128_000,
      compactionMode,
    }),
    {
      context_overflow: "truncate_oldest",
      compaction_threshold: 96_000,
      context_window: 128_000,
      compaction_mode: compactionMode,
    },
  );
  assert.deepEqual(
    apiCompactionRequestFields({
      autoCompactEnabled: false,
      contextLength: null,
      compactionMode,
      compactNow: true,
    }),
    {
      context_overflow: "truncate_oldest",
      compact_context: true,
      compaction_mode: compactionMode,
    },
  );
  }
});

test("the default summary mode sends no compaction_mode; auto-compact off sends only the mode", () => {
  for (const compactionMode of [undefined, null, "summary"] as const) {
    assert.equal(
      "compaction_mode" in
        apiCompactionRequestFields({
          autoCompactEnabled: true,
          contextLength: 128_000,
          compactionMode,
        }),
      false,
    );
  }
  assert.deepEqual(
    apiCompactionRequestFields({
      autoCompactEnabled: false,
      contextLength: 128_000,
      compactionMode: "checkpoint",
    }),
    // A /compact epoch must stay in force on later turns with auto-compact off.
    { compaction_mode: "checkpoint" },
  );
  assert.deepEqual(
    apiCompactionRequestFields({ autoCompactEnabled: false, contextLength: 128_000 }),
    {},
  );
});

test("only the known modes survive a saved or synced connection", () => {
  for (const mode of ["summary", "provider", "rolling", "checkpoint"] as const) {
    assert.equal(normalizeCompactionMode(mode), mode);
  }
  for (const value of [undefined, null, "", "evict", "drop", 1, true]) {
    assert.equal(normalizeCompactionMode(value), undefined);
  }
});

test("only Claude and OpenAI connections offer the provider's own compaction", () => {
  assert.equal(compactingProviderName("anthropic"), "Claude");
  assert.equal(compactingProviderName("openai"), "OpenAI");
  assert.equal(compactingProviderName("openai_codex"), "OpenAI");
  for (const type of ["claude_agent", "openrouter", "custom", "toString", "", null]) {
    assert.equal(compactingProviderName(type), null);
  }
});

test("the notice says when the provider compacted the chat", () => {
  const truncation = { dropped_messages: 4, fits: true, summarized: true } as const;
  assert.equal(
    compactionNoticeKind({ ...truncation, summary_source: "provider" }),
    "summarized-by-provider",
  );
  assert.equal(compactionNoticeKind({ ...truncation, summary_source: "unsloth" }), "summarized");
});

test("the connection's mode reaches the request and the saved connection", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(
    adapter,
    /\?\.contextLength,\s*compactionMode: externalProvider\.compactionMode,\s*autoCompactTokens: externalProvider\.autoCompactTokens,[\s\S]*?autoCompactPercent: effectiveAutoCompactPercent\([\s\S]*?autoCompactPercentForModel\(externalProvider, externalModelId\),/,
  );
  const sync = readSrc("features/chat/sync-external-providers.ts");
  assert.match(sync, /\.\.\.savedConnectionFields\(config\),/);
  const api = readSrc("features/chat/api/providers-api.ts");
  assert.equal(api.match(/compaction_mode: payload\.compactionMode/g)?.length, 2);
  const dialog = readSrc("features/chat/chat-providers-dialog.tsx");
  assert.match(dialog, /<SelectItem value="rolling">Drop oldest turns<\/SelectItem>/);
  assert.match(dialog, /<SelectItem value="checkpoint">Reset to latest turn<\/SelectItem>/);
  // Editing back to the default clears the column instead of leaving a mode behind.
  assert.match(
    dialog,
    /compactionMode: supportsAutoCompactTokens\s*\?\s*\(compactionModeDraft === "summary" \? null : compactionModeDraft\)/,
  );
});
