// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("a created file opens in the Unsloth Browser on click and saves only from its download icon", () => {
  const view = readSrc("components/assistant-ui/sandbox-files-view.tsx");
  assert.match(view, /filesOpenInBrowser\(\)/);
  assert.match(view, /openFileInBrowser\(\{/);
  // A page opens as a chat canvas does (same frame and run rules), from its text.
  assert.match(view, /\.html\?\$\/i\.test\(file\.name\)\) \{\s*openHtmlInBrowser\(\{/);
  // Two buttons: the chip opens, the icon saves.
  assert.match(view, /onClick=\{\(\) => void open\(\)\}[\s\S]*title=\{`Open \$\{file\.name\}`\}/);
  assert.match(view, /onClick=\{\(\) => void save\(\)\}[\s\S]*aria-label=\{`Save \$\{file\.name\}`\}/);
  // The context menu's Open follows the click rather than saving.
  assert.match(view, /open: \(\) => void open\(\)/);
});

test("the header ring shows the /context split while it still matches the ring's total", () => {
  const bar = readSrc("features/chat/components/context-usage-bar.tsx");
  assert.match(bar, /breakdown\?: ContextView \| null/);
  for (const key of ["context.system", "context.messages", "context.tools", "context.free"]) {
    assert.ok(bar.includes(key), `ring hover lacks ${key}`);
  }
  const card = readSrc("components/assistant-ui/context-report.tsx");
  assert.match(card, /setBreakdown\(view\)/);
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /contextBreakdown\.used ===/);
  assert.match(page, /contextBreakdown\.window ===/);
});

test("clicking the header ring pins its details open until an outside click", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /<LiveContextUsageBar[\s\S]*?\n\s*pinOnClick\n/);
});

test("opening the ring counts the split on demand, so /context need not be typed", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /onOpen=\{\(\) => void refreshContextBreakdown\(\)\}/);
  const api = readSrc("features/chat/api/context-breakdown-refresh.ts");
  assert.match(api, /export function refreshContextBreakdown/);
  assert.match(api, /setBreakdown\(view\)/);
  const bar = readSrc("features/chat/components/context-usage-bar.tsx");
  assert.match(bar, /if \(open\) onOpen\?\.\(\)/);
});

test("the memory estimate for the loaded model prices its real context and slots, not the native window", () => {
  const page = readSrc("features/model-picker/components/model-config-page.tsx");
  assert.match(page, /nCtx: resolveEstimateContext\(runtimeConfig\.customContextLength \?\? activeLoadedContext\)/);
  assert.match(page, /runtimeConfig\.nParallel \?\? \(activeLoadedContext != null \? loadedParallelSlots : null\)/);
});

test("the loaded-weights line is gone and a loaded model's estimate does not wait for the header probe", () => {
  const page = readSrc("features/model-picker/components/model-config-page.tsx");
  assert.doesNotMatch(page, /LoadedPlacementRow/);
  assert.match(page, /classifiedIsDiffusion \?\? \(isActiveModel && loadedIsDiffusion === false \? false : undefined\)/);
  const estimate = readSrc("features/model-picker/components/memory-estimate-row.tsx");
  assert.doesNotMatch(estimate, /placement\?: ReactNode/);
  assert.match(estimate, /advisory && !\(loaded && advisory\.tone === "muted"\)/);
});

test("/context works on a new chat and its counting stays cheap", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.doesNotMatch(thread, /context\.emptyChat/);
  const api = readSrc("features/chat/api/context-breakdown-refresh.ts");
  // One count at a time, after the pointer rests, never while hidden or streaming, no retry loop.
  for (const guard of ["HOVER_INTENT_MS", "breakdownInFlight", "document.hidden", "failedFor === stateKey"]) {
    assert.ok(api.includes(guard), `missing ${guard}`);
  }
  assert.doesNotMatch(api, /branch\.length === 0\) return;/);
  const card = readSrc("components/assistant-ui/context-report.tsx");
  assert.match(card, /reuse && reuse\.used === shownTotal/);
});

test("the training start overlay can be hidden without cancelling the run", () => {
  const view = readSrc("features/studio/live-training-view.tsx");
  assert.match(view, /hiddenJobId === runtime\.jobId/);
  assert.match(view, /onHide=\{/);
  const overlay = readSrc("features/studio/training-start-overlay.tsx");
  assert.match(overlay, /onClick=\{onHide\}/);
  // Hiding never reaches the stop action.
  assert.doesNotMatch(overlay.slice(overlay.indexOf("onHide ?"), overlay.indexOf("onClick={onHide}")), /stopTrainingRun/);
});
