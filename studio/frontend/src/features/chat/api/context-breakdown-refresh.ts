// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useContextReportStore } from "../stores/context-report-store";
import { contextBreakdownKey, contextBreakdownScope } from "../utils/context-breakdown-key";
import { deriveContextView } from "../utils/context-command";
import { branchSignature, readActiveBranchNow } from "../utils/refresh-context-usage";
import { countContext } from "./context-breakdown";

let breakdownInFlight = false;
let failedFor: string | null = null;
let hoverTimer: ReturnType<typeof setTimeout> | null = null;
const HOVER_INTENT_MS = 250;

export function cancelContextBreakdownRefresh(): void {
  if (hoverTimer) clearTimeout(hoverTimer);
  hoverTimer = null;
}

export function refreshContextBreakdown(): void {
  cancelContextBreakdownRefresh();
  hoverTimer = setTimeout(() => {
    hoverTimer = null;
    void countBreakdownNow();
  }, HOVER_INTENT_MS);
}

async function countBreakdownNow(): Promise<void> {
  if (breakdownInFlight || (typeof document !== "undefined" && document.hidden)) return;
  const state = useChatRuntimeStore.getState();
  if (!state.params.checkpoint || Object.values(state.runningByThreadId ?? {}).some(Boolean)) return;
  const usage = state.contextUsage;
  const used = usage?.recountedTokens ?? usage?.contextTokens ?? usage?.totalTokens ?? null;
  const branch = readActiveBranchNow();
  if (!branch) return;
  const key = contextBreakdownKey(contextBreakdownScope(state), branchSignature(branch));
  const { breakdown: shown, breakdownKey } = useContextReportStore.getState();
  if (shown && breakdownKey === key && shown.used === used && shown.window === state.loadedContextLength) return;
  const stateKey = JSON.stringify([
    state.params.checkpoint,
    state.activeThreadId,
    branchSignature(branch),
    state.queuedSettingsEpoch,
    state.loadedContextLength,
  ]);
  if (failedFor === stateKey) return;
  breakdownInFlight = true;
  try {
    const counted = await countContext(
      branch,
      state.activeThreadId ?? undefined,
      () => readActiveBranchNow() ?? branch,
    );
    const view = counted && deriveContextView(counted, useChatRuntimeStore.getState().loadedContextLength);
    failedFor = null;
    if (view) useContextReportStore.getState().setBreakdown(view, key);
  } catch {
    failedFor = stateKey;
  } finally {
    breakdownInFlight = false;
  }
}
