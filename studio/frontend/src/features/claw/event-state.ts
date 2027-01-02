// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ClawApproval, ClawEvent, ClawStatus } from "./types";

export interface CommandCard {
  id: string;
  text: string;
  markdown: boolean;
  kind: "reply" | "notice" | "error" | "help";
}

export interface PendingSend {
  clientId: string;
  text: string;
  files: number;
  inboundId: string | null;
  at: number;
  queued: boolean;
  saved: boolean;
}

export interface ClawEventState {
  status: ClawStatus | null;
  pendingSends: PendingSend[];
  commandCards: CommandCard[];
  unseen: number;
  lastSeq: number;
  savedIds: string[];
}

export type ClawEffect =
  | { kind: "refetchStatus" }
  | { kind: "historyUpdated" }
  | { kind: "conversationChanged"; threadId: string }
  | { kind: "jobsChanged" }
  | { kind: "settingsChanged" }
  | { kind: "delivery"; job: string | null; source: string | null; text: string; telegram: boolean; alert: boolean }
  | { kind: "approval"; approval: ClawApproval }
  | { kind: "approvalSettled"; key: string; outcome: string; by: string | null; decision?: string }
  | { kind: "browserAction"; event: ClawEvent }
  | { kind: "turnFinished"; threadId: string | null; status: string }
  | { kind: "runEnded"; threadId: string };

export const MAX_CARDS = 6;

export function resolvePendingSend(
  state: Pick<ClawEventState, "pendingSends" | "savedIds">,
  clientId: string,
  inboundId: string | null,
): PendingSend[] {
  return state.pendingSends.flatMap((send) =>
    send.clientId !== clientId
      ? [send]
      : inboundId === null
        ? []
        : [{ ...send, inboundId, saved: state.savedIds.includes(inboundId) }],
  );
}

export function withCard(cards: CommandCard[], card: CommandCard): CommandCard[] {
  const kept = card.kind === "reply" ? cards.filter((shown) => shown.kind !== "reply") : cards;
  return [...kept, card].slice(-MAX_CARDS);
}

export function openApprovals(status: ClawStatus | null): ClawApproval[] {
  return (status?.approvals ?? []).filter((approval) => approval.outcome === null);
}
