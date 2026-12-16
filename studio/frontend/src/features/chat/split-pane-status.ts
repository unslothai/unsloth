// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { COMPOSER_SURFACE } from "@/lib/surface-registry";

import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { useApprovalWaitingStore } from "./utils/approval-waiting";

export type SplitPaneStatus = "generating" | "approval" | "idle";

/** What a pane shows next to its title: the same states the sidebar row marks. */
export function useSplitPaneStatus(threadId: string | null | undefined): SplitPaneStatus {
  const generating = useChatRuntimeStore((state) =>
    threadId ? Boolean(state.runningByThreadId[threadId]) : false,
  );
  const approval = useApprovalWaitingStore((state) =>
    threadId ? state.threadIds.has(threadId) : false,
  );
  if (generating && approval) return "approval";
  return generating ? "generating" : "idle";
}

export function focusSplitComposer(): boolean {
  const input = document.querySelector<HTMLElement>(
    `[data-split-chat-pane] ${COMPOSER_SURFACE}`,
  );
  if (!input) return false;
  input.focus();
  return true;
}
