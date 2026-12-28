// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { enText } from "./helpers/en-text.ts";

import {
  compactMarkPercent,
  deriveContextUsageBar,
} from "../src/features/chat/lib/context-usage-bar-state.ts";
import {
  apiCompactionRequestFields,
  cloudCompactionTrigger,
  normalizeAutoCompactTokens,
  parseAutoCompactTokens,
} from "../src/features/chat/utils/auto-compaction.ts";
import {
  COMPACTION_NOTICE_LABEL,
  appendCompactionMarker,
  compactionNoticeKind,
  mergeContextTruncation,
} from "../src/features/chat/utils/context-truncation.ts";

import { readSrc } from "./helpers/kit.ts";

test("a connection's Auto-compact after replaces the 75% default and lifts the native cap", () => {
  assert.deepEqual(
    apiCompactionRequestFields({
      autoCompactEnabled: true,
      contextLength: 1_000_000,
      autoCompactTokens: 400_000,
    }),
    {
      context_overflow: "truncate_oldest",
      compaction_threshold: 400_000,
      compaction_uncapped: true,
      context_window: 1_000_000,
    },
  );
  // Never past the model's window.
  assert.equal(
    apiCompactionRequestFields({
      autoCompactEnabled: true,
      contextLength: 200_000,
      autoCompactTokens: 400_000,
    }).compaction_threshold,
    200_000,
  );
  // A connection with no catalogued window still carries its own trigger.
  assert.deepEqual(
    apiCompactionRequestFields({
      autoCompactEnabled: true,
      contextLength: null,
      autoCompactTokens: 6_000,
    }),
    {
      context_overflow: "truncate_oldest",
      compaction_threshold: 6_000,
      compaction_uncapped: true,
    },
  );
});

test("/compact on a cloud model asks for a compaction even with auto-compact off", () => {
  assert.deepEqual(
    apiCompactionRequestFields({
      autoCompactEnabled: false,
      contextLength: 200_000,
      compactNow: true,
    }),
    {
      context_overflow: "truncate_oldest",
      compaction_threshold: 150_000,
      context_window: 200_000,
      compact_context: true,
    },
  );
  assert.deepEqual(
    apiCompactionRequestFields({ autoCompactEnabled: false, contextLength: null, compactNow: true }),
    { context_overflow: "truncate_oldest", compact_context: true },
  );
});

test("the Auto-compact after field takes whole tokens within the server's range", () => {
  assert.equal(parseAutoCompactTokens(""), null);
  assert.equal(parseAutoCompactTokens("  "), null);
  assert.equal(parseAutoCompactTokens("300,000"), 300_000);
  assert.equal(parseAutoCompactTokens("1000"), 1_000);
  assert.equal(parseAutoCompactTokens("1200000"), 1_200_000);
  for (const bad of ["999", "1200001", "12.5", "lots", "-5"]) {
    assert.throws(() => parseAutoCompactTokens(bad), /Auto-compact after/);
  }
  assert.equal(normalizeAutoCompactTokens(300_000), 300_000);
  for (const bad of [999, 1.5, "300000", null, undefined]) {
    assert.equal(normalizeAutoCompactTokens(bad), undefined);
  }
  assert.equal(normalizeAutoCompactTokens(2_000_001), 1_200_000);
});

test("the meter marks the threshold Studio compacts at, on every provider", () => {
  for (const options of [
    { contextLength: 400_000 },
    { contextLength: 1_000_000 },
    { contextLength: 1_000_000, autoCompactTokens: 600_000 },
    { contextLength: 200_000, autoCompactTokens: 5_000 },
    { contextLength: 200_000, autoCompactPercent: 50 },
    { contextLength: null, autoCompactTokens: 6_000 },
  ]) {
    assert.equal(
      cloudCompactionTrigger(options),
      apiCompactionRequestFields({ autoCompactEnabled: true, ...options }).compaction_threshold ??
        null,
    );
  }
  assert.equal(cloudCompactionTrigger({ contextLength: 1_000_000 }), 750_000);
  assert.equal(cloudCompactionTrigger({ contextLength: null }), null);
  const page = readSrc("features/chat/chat-page.tsx");
  assert.doesNotMatch(page, /cloudCompactionTrigger\(\{\s*providerType/);
});

test("the context meter marks where a cloud chat compacts", () => {
  assert.equal(compactMarkPercent(150_000, 200_000), 75);
  assert.equal(compactMarkPercent(200_000, 200_000), null);
  assert.equal(compactMarkPercent(150_000, null), null);
  assert.equal(compactMarkPercent(null, 200_000), null);
  const state = deriveContextUsageBar({
    used: 190_000,
    total: 200_000,
    cloud: true,
    compactAt: 150_000,
  }, enText);
  assert.equal(state?.compactMarkPercent, 75);
  // The window belongs to the provider: no "raise Context Length" advice.
  assert.equal(state?.advice, "none");
  assert.equal(deriveContextUsageBar({ used: 190_000, total: 200_000 }, enText)?.advice, "stops-at-limit");
  assert.equal(deriveContextUsageBar({ used: 10, total: 200 }, enText)?.compactMarkPercent, null);

  const bar = readSrc("features/chat/components/context-usage-bar.tsx");
  assert.doesNotMatch(bar, /data-slot="compaction-mark"/);
  assert.match(bar, /t\("chatExtras\.contextUsage\.autoCompactsAt"\)/);
  assert.equal(enText("chatExtras.contextUsage.autoCompactsAt"), "Auto-compacts at");
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /total=\{isExternalModel \? cloudContextWindow : loadedContextLength\}/);
  assert.match(page, /compactAt=\{isExternalModel \? cloudCompactionThreshold : localCompactAt\}/);
  assert.match(page, /const cloudCompactionThreshold =\s*isExternalModel && autoCompactEnabled/);
});

test("the thread says whether history was summarized or had to be dropped", () => {
  const fit = { dropped_messages: 4, fits: true };
  assert.equal(compactionNoticeKind(fit), "compacted");
  assert.equal(
    compactionNoticeKind({ ...fit, summarized: true, summary_source: "unsloth" }),
    "summarized",
  );
  assert.equal(compactionNoticeKind({ ...fit, summarized: true }), "summarized-by-provider");
  assert.equal(compactionNoticeKind({ ...fit, summary_failed: true }), "dropped-after-failed-summary");
  assert.equal(compactionNoticeKind({ ...fit, summary_failed: false }), "dropped");
  assert.notEqual(COMPACTION_NOTICE_LABEL.summarized, COMPACTION_NOTICE_LABEL.dropped);
  assert.equal(COMPACTION_NOTICE_LABEL.compacted, "Older messages dropped");

  const divider = readSrc("components/assistant-ui/compaction-divider.tsx");
  assert.match(divider, /label=\{COMPACTION_NOTICE_LABEL\[kind\]\}/);
  assert.match(divider, /data-compaction-kind=\{kind\}/);
  // The divider is the record; only history dropped without a summary also raises a toast.
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(
    adapter,
    /if \(\s*\(noticeKind === "dropped" \|\| noticeKind === "dropped-after-failed-summary"\) &&/,
  );
  assert.match(adapter, /toast\.warning\(COMPACTION_NOTICE_LABEL\[noticeKind\]/);
  assert.doesNotMatch(adapter, /This conversation was compacted/);
});

test("the connection form stores Auto-compact at with the connection", () => {
  const dialog = readSrc("features/chat/chat-providers-dialog.tsx");
  assert.doesNotMatch(dialog, /const supportsAutoCompactTokens =[^;]*openai_codex/);
  assert.match(dialog, /id="provider-auto-compact-tokens"/);
  assert.match(dialog, /parseAutoCompactPercent\(autoCompactPercentDraft\)/);
  assert.match(dialog, /autoCompactPercent != null \? \{ autoCompactTokens: null \} : \{\}/);
  assert.match(dialog, /autoCompactTokens: updated\.auto_compact_tokens \?\? undefined/);
  const api = readSrc("features/chat/api/providers-api.ts");
  assert.equal(api.match(/auto_compact_percent: payload\.autoCompactPercent/g)?.length, 2);
  assert.equal(api.match(/auto_compact_tokens: payload\.autoCompactTokens/g)?.length, 2);
  const sync = readSrc("features/chat/sync-external-providers.ts");
  assert.match(sync, /autoCompactTokens: config\.auto_compact_tokens \?\? undefined/);
  assert.match(sync, /autoCompactPercent: normalizeAutoCompactPercent\(config\.auto_compact_percent\)/);
});

test("the composer offers no Compact chip: the header meter shows the context", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.doesNotMatch(thread, /CompactOnReturnChip|compact-on-return/);
  assert.match(thread, /<AuiIf[\s\S]{0,200}?>\s*<ComposerPrimitive\.Send asChild=\{true\}>/);
});

test("summary_covered survives mergeContextTruncation and preserves the dropped notice kind", () => {
  const first = {
    dropped_messages: 4,
    boundary_messages: 14,
    boundary_anchor: "TURN_U_7",
    fits: true,
    summary_failed: false,
    summary_covered: 10,
  };
  assert.equal(compactionNoticeKind(first), "dropped");
  assert.equal(
    compactionNoticeKind({ ...first, summary_failed: true }),
    "dropped-after-failed-summary",
  );
  const single = mergeContextTruncation(undefined, first);
  assert.equal(single.summary_covered, 10);
  const merged = mergeContextTruncation(single, {
    dropped_messages: 2,
    boundary_messages: 16,
    boundary_anchor: "TURN_U_8",
    fits: true,
    summary_failed: false,
    summary_covered: 10,
  });
  const persisted = JSON.parse(JSON.stringify(merged));
  assert.equal(persisted.summary_covered, 10);
  assert.equal(persisted.boundary_messages, 16);
  assert.equal(persisted.boundary_anchor, "TURN_U_8");
  assert.equal(compactionNoticeKind(persisted), "dropped");
});

test("the summary divider names the moment its prompt count was taken, not the chat's current size", () => {
  // A tool reply re-reports the same summary on every pass; the divider keeps the first pass's count.
  const summary = {
    dropped_messages: 80,
    boundary_messages: 80,
    fits: true,
    summarized: true,
    summary_source: "unsloth" as const,
    archived_messages: 0,
  };
  const first = { ...summary, prompt_tokens_before: 34_616, prompt_tokens_after: 598, checkpoint_started: true, manual: true };
  let markers = appendCompactionMarker(undefined, first, null);
  for (const after of [3_331, 3_601, 4_232]) {
    markers = appendCompactionMarker(markers, { ...summary, prompt_tokens_before: 34_616 + after, prompt_tokens_after: after }, "call");
  }
  assert.equal(markers?.length, 1);
  assert.equal(markers?.[0].truncation.prompt_tokens_after, 598);

  const divider = readSrc("components/assistant-ui/compaction-divider.tsx");
  assert.match(divider, /label="Chat size"/);
  assert.match(divider, /→ \$\{after\.toLocaleString\(\)\} tokens`/);
  assert.match(divider, /summarized \? "Before and after the summary\." : "Before and after older messages were dropped\."/);
  assert.match(divider, /New messages and tool calls add to it, so the token count at the top shows the size right now\./);
});
