// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("a created file opens in the Unsloth Browser on click and saves only from its download icon", () => {
  const view = readSrc("components/assistant-ui/sandbox-files-view.tsx");
  assert.match(view, /filesOpenInBrowser\(\)/);
  assert.match(view, /openFileInBrowser\(\{/);
  assert.match(view, /\.html\?\$\/i\.test\(file\.name\)\) \{\s*openHtmlInBrowser\(\{/);
  assert.match(view, /onClick=\{\(\) => void open\(\)\}[\s\S]*title=\{`Open \$\{file\.name\}`\}/);
  assert.match(view, /onClick=\{\(\) => void save\(\)\}[\s\S]*aria-label=\{`Save \$\{file\.name\}`\}/);
  assert.match(view, /open: \(\) => void open\(\)/);
});

test("the header ring shows the /context split while it still matches the ring's total", () => {
  const bar = readSrc("features/chat/components/context-usage-bar.tsx");
  assert.match(bar, /breakdown\?: ContextView \| null/);
  for (const key of ["context.system", "context.messages", "context.tools", "context.free"]) {
    assert.ok(bar.includes(key), `ring hover lacks ${key}`);
  }
  const card = readSrc("components/assistant-ui/context-report.tsx");
  assert.match(card, /setBreakdown\(view, cached\.key\)/);
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /breakdownInScope\(contextBreakdownKey, breakdownScope\)/);
  assert.match(page, /contextBreakdown\.used ===/);
  assert.match(page, /contextBreakdown\.window ===/);
});

test("hovering the header ring opens the same panel a click pins", () => {
  const bar = readSrc("features/chat/components/context-usage-bar.tsx");
  assert.match(bar, /<TooltipTrigger asChild disableClickToggle=\{!!renderPanel\}>[\s\S]*?<PopoverTrigger asChild>/);
  assert.match(bar, /\{!renderPanel && \(\s*<TooltipContent/);
  assert.match(bar, /onPointerEnter: \(event: PointerEvent<HTMLButtonElement>\) =>/);
  assert.match(bar, /setPanelPinned\(true\)/);
});

test("hover-only dismissal keeps composer focus while a pinned panel restores trigger focus", () => {
  const bar = readSrc("features/chat/components/context-usage-bar.tsx");
  assert.match(bar, /restoreTriggerFocus\.current = true;\s*setPanelPinned\(true\)/);
  assert.match(bar, /onCloseAutoFocus=\{\(event\) => \{\s*if \(!restoreTriggerFocus\.current\) event\.preventDefault\(\);\s*restoreTriggerFocus\.current = false/);
});

test("the panel keeps full usage until a breakdown supplies its own totals", () => {
  const card = readSrc("components/assistant-ui/context-report.tsx");
  assert.match(card, /<ContextSummary>\s*\{renderUsage\(\)\}/);
  assert.match(card, /count\.state === "measured" \|\| count\.state === "loading"[\s\S]*?\{renderUsage\(\)\}[\s\S]*?context\.loading[\s\S]*?\{autoCompact\}/);
  assert.match(card, /!view && renderUsage\?\.\(\)/);
  assert.match(card, /technicalDetails=\{view \? renderUsage\?\.\(false\)/);
  const bar = readSrc("features/chat/components/context-usage-bar.tsx");
  assert.match(bar, /percent !== null && includeTotals/);
  assert.match(bar, /promptTokens !== undefined && \(/);
  assert.match(bar, /completionTokens !== undefined && \(/);
});

test("opening the ring counts the split on demand, so /context need not be typed", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /onOpen=\{refreshContextBreakdown\}/);
  assert.match(page, /onClose=\{cancelContextBreakdownRefresh\}/);
  const api = readSrc("features/chat/api/context-breakdown-refresh.ts");
  assert.match(api, /export function refreshContextBreakdown/);
  assert.match(api, /setBreakdown\(view, key\)/);
  const bar = readSrc("features/chat/components/context-usage-bar.tsx");
  assert.match(bar, /if \(open && !renderPanel\) onOpen\?\.\(\)/);
});

test("the memory estimate for the loaded model prices its real context and slots, not the native window", () => {
  const page = readSrc("features/model-picker/components/model-config-page.tsx");
  assert.match(page, /nCtx: resolveEstimateContext\(runtimeConfig\.customContextLength \?\? activeLoadedContext\)/);
  assert.match(page, /runtimeConfig\.nParallel \?\?\s*\(activeLoadedContext != null \? loadedParallelSlots : null\)/);
});

test("only the unchanged GGUF passes its running slots and batches to the panel estimate", () => {
  const page = readSrc("features/model-picker/components/model-config-page.tsx");
  assert.match(
    page,
    /estimateBatchSettings\(\s*\{\s*\.\.\.runtimeConfig,[^}]*\},\s*pricingResident && target\.isGguf\s*\? \{ loadedParallelSlots, loadedEffectiveNBatch, loadedEffectiveNUbatch \}\s*: null/,
  );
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
  for (const guard of ["HOVER_INTENT_MS", "breakdownInFlight", "document.hidden", "failedFor === stateKey"]) {
    assert.ok(api.includes(guard), `missing ${guard}`);
  }
  assert.doesNotMatch(api, /branch\.length === 0\) return;/);
  const card = readSrc("components/assistant-ui/context-report.tsx");
  assert.match(card, /reuse && breakdownKey === key && reuse\.used === shownTotal/);
  assert.match(card, /if \(cached\.view\) return;/);
});

test("the training start overlay can be hidden without cancelling the run", () => {
  const view = readSrc("features/studio/live-training-view.tsx");
  assert.match(view, /hiddenJobId === runtime\.jobId/);
  assert.match(view, /onHide=\{/);
  const overlay = readSrc("features/studio/training-start-overlay.tsx");
  assert.match(overlay, /onClick=\{onHide\}/);
  assert.doesNotMatch(overlay.slice(overlay.indexOf("onHide ?"), overlay.indexOf("onClick={onHide}")), /stopTrainingRun/);
});
