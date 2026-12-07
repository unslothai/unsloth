// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useContextReportStore } from "../stores/context-report-store";
import { deriveContextView } from "../utils/context-command";
import { branchSignature, readActiveBranchNow } from "../utils/refresh-context-usage";
import { countContext } from "./context-breakdown";

let breakdownInFlight = false;
// The state a count last failed for; the same chat in the same state is not asked again.
let failedFor: string | null = null;
let hoverTimer: ReturnType<typeof setTimeout> | null = null;
const HOVER_INTENT_MS = 250;

/** Fills the header ring's System / Tools / Messages / Free split, the same count /context shows,
 *  without typing /context. Cheap by construction: it waits for the pointer to rest, runs one
 *  count at a time, skips a split that already matches the ring, a hidden tab and a streaming
 *  reply, and does not retry a chat that cannot be counted (images, audio) until it changes. */
export function refreshContextBreakdown(): void {
  if (hoverTimer) clearTimeout(hoverTimer);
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
  const shown = useContextReportStore.getState().breakdown;
  if (shown && shown.used === used && shown.window === state.loadedContextLength) return;
  // An empty chat counts too: the system prompt and tool schemas are most of what it holds.
  const branch = readActiveBranchNow();
  if (!branch) return;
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
    // A null answer means the model or branch moved mid-count; the next look counts again.
    failedFor = null;
    if (view) useContextReportStore.getState().setBreakdown(view);
  } catch {
    // Nothing countable (media, API model): the ring keeps its usual rows.
    failedFor = stateKey;
  } finally {
    breakdownInFlight = false;
  }
}
