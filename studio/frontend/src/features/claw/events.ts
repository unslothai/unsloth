// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  ClawApproval,
  ClawEvent,
  ClawNotice,
  ClawPairing,
  ClawQueued,
  ClawStatus,
} from "./types";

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
const MAX_SAVED_IDS = 100;

function withStatus(
  state: ClawEventState,
  change: (status: ClawStatus) => ClawStatus,
): ClawEventState {
  return state.status ? { ...state, status: change(state.status) } : state;
}

export function applyClawEvent(
  state: ClawEventState,
  event: ClawEvent,
): { state: ClawEventState; effects: ClawEffect[] } {
  const seq = typeof event.seq === "number" ? event.seq : null;
  let next: ClawEventState = seq !== null ? { ...state, lastSeq: Math.max(state.lastSeq, seq) } : state;
  const effects: ClawEffect[] = [];
  switch (event.type) {
    case "ping": {
      if (typeof event.seq === "number" && event.seq < state.lastSeq) {
        next = { ...next, lastSeq: event.seq };
        effects.push({ kind: "refetchStatus" });
      }
      if (state.status && typeof event.running === "boolean" && event.running !== state.status.running) {
        effects.push({ kind: "refetchStatus" });
      }
      break;
    }
    case "notice":
      if (typeof event.model_state === "string") effects.push({ kind: "refetchStatus" });
      break;
    case "status":
    case "model":
    case "browser_host":
    case "job_live":
      effects.push({ kind: "refetchStatus" });
      if (event.type === "job_live") effects.push({ kind: "jobsChanged" });
      break;
    case "queue": {
      const taken = new Set(next.savedIds);
      const queue = ((event.queue as ClawQueued[] | undefined) ?? []).filter(
        (item) => !taken.has(item.inbound_id),
      );
      next = withStatus(next, (status) => ({ ...status, queue }));
      break;
    }
    case "inbound_saved": {
      const saved = (event.inbound_ids as string[] | undefined) ?? [];
      const ids = new Set(saved);
      next = withStatus(
        {
          ...next,
          pendingSends: next.pendingSends.map((send) =>
            send.inboundId && ids.has(send.inboundId) ? { ...send, saved: true } : send,
          ),
          savedIds: [...next.savedIds, ...saved].slice(-MAX_SAVED_IDS),
        },
        (status) => ({ ...status, queue: status.queue.filter((item) => !ids.has(item.inbound_id)) }),
      );
      effects.push({ kind: "historyUpdated" });
      break;
    }
    case "turn_started": {
      next = withStatus(next, (status) => ({
        ...status,
        turn: {
          active: true,
          started_at: status.turn.active ? status.turn.started_at : (event.time as number) ?? Date.now(),
          origins: (event.origins as ClawStatus["turn"]["origins"]) ?? [],
          run_id: (event.run_id as string) ?? null,
          thread_id: (event.thread_id as string) ?? null,
        },
      }));
      effects.push({ kind: "historyUpdated" });
      break;
    }
    case "turn_finished": {
      next = withStatus({ ...dropSaved(next), savedIds: [] }, (status) => ({
        ...status,
        turn: { active: false, started_at: null, origins: [], run_id: null, thread_id: null },
      }));
      effects.push({ kind: "historyUpdated" });
      effects.push({ kind: "refetchStatus" });
      effects.push({
        kind: "turnFinished",
        threadId: (event.thread_id as string) ?? null,
        status: String(event.status ?? ""),
      });
      break;
    }
    case "conversation_changed": {
      const threadId = String(event.thread_id ?? "");
      next = withStatus({ ...dropSaved(next), commandCards: [] }, (status) => ({
        ...status,
        thread_id: threadId,
      }));
      effects.push({ kind: "conversationChanged", threadId });
      break;
    }
    case "delivery": {
      next = { ...next, unseen: next.unseen + 1 };
      effects.push({ kind: "historyUpdated" });
      effects.push({
        kind: "delivery",
        job: (event.job as string) ?? null,
        source: (event.job_kind as string) ?? null,
        text: String(event.text ?? ""),
        telegram: event.telegram === true,
        alert: event.kind === "alert",
      });
      break;
    }
    case "command_reply": {
      next = addCard(next, {
        id: `reply-${seq ?? Date.now()}`,
        text: String(event.reply ?? ""),
        markdown: event.markdown === true,
        kind: "reply",
      });
      break;
    }
    case "studio_notice": {
      const notice = event.notice as ClawNotice | undefined;
      if (notice) {
        next = withStatus(next, (status) => ({
          ...status,
          notices: [...status.notices.filter((n) => n.id !== notice.id), notice].slice(-50),
        }));
      }
      break;
    }
    case "studio_notices_cleared": {
      const ids = new Set((event.ids as string[] | undefined) ?? []);
      next = withStatus(next, (status) => ({
        ...status,
        notices: status.notices.filter((notice) => !ids.has(notice.id)),
      }));
      break;
    }
    case "approval": {
      const approval = event.approval as ClawApproval | undefined;
      if (approval) {
        next = withStatus(next, (status) => ({
          ...status,
          approvals: [...status.approvals.filter((a) => a.key !== approval.key), approval],
        }));
        effects.push({ kind: "approval", approval });
      }
      break;
    }
    case "approval_settled": {
      const key = String(event.key ?? "");
      const outcome = String(event.outcome ?? "");
      const by = (event.by as string | null) ?? null;
      next = withStatus(next, (status) => ({
        ...status,
        approvals: status.approvals.map((a) =>
          a.key === key ? { ...a, outcome: outcome as ClawApproval["outcome"], by: by as ClawApproval["by"] } : a,
        ),
      }));
      effects.push({
        kind: "approvalSettled",
        key,
        outcome,
        by,
        decision: typeof event.decision === "string" ? event.decision : undefined,
      });
      break;
    }
    case "browser_action":
      effects.push({ kind: "browserAction", event });
      break;
    case "pairing": {
      const pairing = { state: event.state, expires_at: event.expires_at ?? null } as ClawPairing;
      for (const key of ["code", "deep_link", "bot_username", "owner_user_id", "error"] as const) {
        if (event[key] !== undefined) (pairing as unknown as Record<string, unknown>)[key] = event[key];
      }
      next = withStatus(next, (status) => ({
        ...status,
        channels: { telegram: { ...status.channels.telegram, pairing } },
      }));
      effects.push({ kind: "refetchStatus" });
      break;
    }
    case "job_run":
      effects.push({ kind: "jobsChanged" });
      effects.push({ kind: "refetchStatus" });
      if (event.phase === "finished" && typeof event.thread_id === "string") {
        effects.push({ kind: "runEnded", threadId: event.thread_id });
      }
      break;
    case "jobs_changed":
      effects.push({ kind: "jobsChanged" });
      break;
    case "settings":
      effects.push({ kind: "settingsChanged" });
      effects.push({ kind: "refetchStatus" });
      break;
    default:
      break;
  }
  return { state: next, effects };
}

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

function dropSaved(state: ClawEventState): ClawEventState {
  const queued = new Set((state.status?.queue ?? []).map((item) => item.inbound_id));
  const keep = (send: PendingSend) => !send.saved && (!send.inboundId || queued.has(send.inboundId));
  return state.pendingSends.every(keep)
    ? state
    : { ...state, pendingSends: state.pendingSends.filter(keep) };
}

/** A command's next answer takes the place of its last one, such as "Loading" then "Loaded". */
export function withCard(cards: CommandCard[], card: CommandCard): CommandCard[] {
  const kept = card.kind === "reply" ? cards.filter((shown) => shown.kind !== "reply") : cards;
  return [...kept, card].slice(-MAX_CARDS);
}

function addCard(state: ClawEventState, card: CommandCard): ClawEventState {
  return { ...state, commandCards: withCard(state.commandCards, card) };
}

export function openApprovals(status: ClawStatus | null): ClawApproval[] {
  return (status?.approvals ?? []).filter((approval) => approval.outcome === null);
}
