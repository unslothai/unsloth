// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ThreadMessage } from "@assistant-ui/react";
import { create } from "zustand";

import type { ContextView } from "../utils/context-command";

// Ids and edit revisions only: no media or prompt text in the store.
export function contextReportBranch(
  messages: readonly ThreadMessage[],
): string {
  return JSON.stringify(
    messages.map((m) => [m.id, m.metadata?.custom?.revision]),
  );
}

interface ContextReportRequest {
  threadKey: string;
  branch: string;
  checkpoint: string;
  nonce: number;
}

export const useContextReportStore = create<{
  report: ContextReportRequest | null;
  breakdown: ContextView | null;
  breakdownKey: string | null;
  showContext: (threadKey: string, branch: string, checkpoint: string) => void;
  dismissContext: () => void;
  setBreakdown: (view: ContextView | null, key: string | null) => void;
}>((set) => ({
  report: null,
  breakdown: null,
  breakdownKey: null,
  setBreakdown: (breakdown, breakdownKey) => set({ breakdown, breakdownKey }),
  showContext: (threadKey, branch, checkpoint) =>
    set((state) => ({
      report: {
        threadKey,
        branch,
        checkpoint,
        nonce: (state.report?.nonce ?? 0) + 1,
      },
    })),
  dismissContext: () => set({ report: null }),
}));

export function shownContextReport(
  report: ContextReportRequest | null,
  threadKey: string,
  branch: string,
  checkpoint: string,
): ContextReportRequest | null {
  return report?.threadKey === threadKey &&
    report.branch === branch &&
    report.checkpoint === checkpoint
    ? report
    : null;
}
