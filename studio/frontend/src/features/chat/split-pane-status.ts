// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useGroupRounds } from "../characters/chat/group-round-pending";
import { COMPOSER_SURFACE } from "@/lib/surface-registry";
import { useSyncExternalStore } from "react";

import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { mainThreadId, useChatSplitStore } from "./stores/chat-split-store";
import { useApprovalWaitingStore } from "./utils/approval-waiting";
import {
  hasPreStreamRunReservation,
  subscribePreStreamRunReservations,
} from "./utils/pre-stream-run-reservation";

export function useMainThreadId() {
  const active = useChatRuntimeStore((s) => s.activeThreadId);
  return useChatSplitStore((s) => mainThreadId(active, s));
}

export type SplitPaneStatus = "generating" | "approval" | "idle";

export function useSplitPaneStatus(
  threadId: string | null | undefined,
): SplitPaneStatus {
  const advancing = useGroupRounds((pending) => Boolean(threadId && pending.has(threadId)));
  const generating = useChatRuntimeStore((state) =>
    threadId ? Boolean(state.runningByThreadId[threadId]) : false,
  );
  const running = useChatSplitStore(
    (state) => state.split?.threadId === threadId && (state.runtimeRunning || state.cancelParked !== null),
  );
  const starting = useSyncExternalStore(subscribePreStreamRunReservations, () =>
    Boolean(threadId && hasPreStreamRunReservation([threadId])),
  );
  const approval = useApprovalWaitingStore((state) =>
    threadId ? state.threadIds.has(threadId) : false,
  );
  if (generating && approval) return "approval";
  return generating || running || starting || advancing ? "generating" : "idle";
}

export function focusSplitComposer(side: "left" | "right"): boolean {
  const pane = side === "right" ? "[data-split-chat-pane]" : "[data-main-chat-pane]";
  const root = document.querySelector<HTMLElement>(pane);
  if (!root || root.closest("[inert]") || !root.getClientRects().length) return false;
  const input = root.querySelector<HTMLElement>(COMPOSER_SURFACE);
  input?.focus();
  if (!root.contains(document.activeElement)) root.focus();
  return true;
}
