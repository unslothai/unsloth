// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The Claw window's state: the claw's status kept current by its event stream, the window's own
 * sends in flight, and command replies. One stream per tab, opened by ClawEventsMount. */

import { create } from "zustand";
import { authFetch } from "@/features/auth";
import { expectThreadOpen } from "@/lib/thread-open-prefetch";
import { CLAW_API, getClawStatus } from "./api";
import {
  applyClawEvent,
  type ClawEffect,
  type ClawEventState,
  type CommandCard,
  MAX_CARDS,
  type PendingSend,
  resolvePendingSend,
} from "./events";
import type { ClawEvent, ClawStatus } from "./types";

export type ClawConnection = "idle" | "connecting" | "open" | "lost";

/** Settings sections a link can open at: the claw (its model), approvals (its access), Telegram. */
export type ClawSettingsSection = "claw" | "approvals" | "telegram";

interface ClawStore extends ClawEventState {
  connection: ClawConnection;
  /** The last status request failed (not signed in as the owner, or no claw routes). */
  unavailable: boolean;
  /** Job run threads opened from the Jobs tab: thread id -> job name. */
  runThreads: Record<string, string>;
  /** The file the Memory tab opens next (the heartbeat's "Edit HEARTBEAT.md"). */
  memoryFile: string | null;
  /** The Settings section the Settings tab shows next (a status-strip link names it). */
  settingsSection: ClawSettingsSection | null;
  /** The saved id of the chat Chat shows, so leaving it for the Claw window can come back to it
   * (a new chat keeps a local id in the runtime while its first reply streams). */
  chatThreadId: string | null;
  /** Waiting messages the owner removed, hidden while the claw confirms. */
  withdrawing: string[];
  setStatus: (status: ClawStatus) => void;
  apply: (event: ClawEvent) => void;
  addPending: (send: PendingSend) => void;
  resolvePending: (clientId: string, inboundId: string | null) => void;
  setWithdrawing: (inboundId: string, on: boolean) => void;
  dropPending: (clientId: string) => void;
  addCard: (card: Omit<CommandCard, "id"> & { id?: string }) => void;
  dismissCard: (id: string) => void;
  clearCards: () => void;
  clearUnseen: () => void;
}

const listeners = new Set<(effect: ClawEffect) => void>();

/** Side effects of events (reload the open thread, notify, run a browser action). */
export function onClawEffect(listener: (effect: ClawEffect) => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function dispatch(effects: ClawEffect[]): void {
  for (const effect of effects) {
    for (const listener of listeners) {
      try {
        listener(effect);
      } catch (error) {
        console.error("claw effect failed", error);
      }
    }
  }
}

/** A request answered (here or on Telegram) stays a few seconds as "Allowed on Telegram". */
const SETTLED_APPROVAL_MS = 5000;

function dropSettledApprovalLater(key: string): void {
  window.setTimeout(() => {
    useClawStore.setState((store) =>
      store.status
        ? {
            status: {
              ...store.status,
              approvals: store.status.approvals.filter(
                (approval) => approval.key !== key || approval.outcome === null,
              ),
            },
          }
        : {},
    );
  }, SETTLED_APPROVAL_MS);
}

export const useClawStore = create<ClawStore>()((set, get) => ({
  status: null,
  pendingSends: [],
  commandCards: [],
  unseen: 0,
  lastSeq: 0,
  savedIds: [],
  withdrawing: [],
  connection: "idle",
  unavailable: false,
  runThreads: {},
  memoryFile: null,
  settingsSection: null,
  chatThreadId: null,
  setStatus: (status) =>
    set((state) => ({
      status,
      unavailable: false,
      // First load: the status already holds what the backlog would replay. A lower number
      // means Studio restarted and counts from scratch. Else replay what came since.
      lastSeq:
        state.lastSeq === 0 || status.events_seq < state.lastSeq ? status.events_seq : state.lastSeq,
    })),
  apply: (event) => {
    const { state, effects } = applyClawEvent(get(), event);
    set({
      status: state.status,
      pendingSends: state.pendingSends,
      commandCards: state.commandCards,
      unseen: state.unseen,
      lastSeq: state.lastSeq,
      savedIds: state.savedIds,
    });
    dispatch(effects);
    for (const effect of effects) {
      if (effect.kind === "approvalSettled") dropSettledApprovalLater(effect.key);
    }
  },
  addPending: (send) => set((state) => ({ pendingSends: [...state.pendingSends, send] })),
  resolvePending: (clientId, inboundId) =>
    set((state) => ({ pendingSends: resolvePendingSend(state, clientId, inboundId) })),
  setWithdrawing: (inboundId, on) =>
    set((state) => ({
      withdrawing: on
        ? [...state.withdrawing, inboundId]
        : state.withdrawing.filter((id) => id !== inboundId),
      // A withdrawn send of this window's is gone for good.
      pendingSends: on
        ? state.pendingSends.filter((send) => send.inboundId !== inboundId)
        : state.pendingSends,
    })),
  dropPending: (clientId) =>
    set((state) => ({ pendingSends: state.pendingSends.filter((s) => s.clientId !== clientId) })),
  addCard: (card) =>
    set((state) => ({
      commandCards: [
        ...state.commandCards,
        { ...card, id: card.id ?? `card-${Date.now()}-${Math.random().toString(36).slice(2)}` },
      ].slice(-MAX_CARDS),
    })),
  dismissCard: (id) =>
    set((state) => ({ commandCards: state.commandCards.filter((card) => card.id !== id) })),
  clearCards: () => set({ commandCards: [] }),
  clearUnseen: () => set({ unseen: 0 }),
}));

export async function refreshClawStatus(): Promise<ClawStatus | null> {
  try {
    const status = await getClawStatus();
    useClawStore.getState().setStatus(status);
    return status;
  } catch {
    useClawStore.setState({ unavailable: true });
    return null;
  }
}

/** The thread the Claw window opens when it is the page being loaded: its read can start now,
 * before the window mounts (lib/thread-open-prefetch.ts). */
function expectWindowThread(status: ClawStatus): void {
  if (typeof window === "undefined" || window.location.pathname !== "/claw") return;
  const conversation = new URLSearchParams(window.location.search).get("conversation");
  const threadId = conversation || status.thread_id;
  if (threadId) expectThreadOpen(threadId);
}

const SILENCE_MS = 45_000;
const BACKOFF_MS = [1000, 2000, 4000, 8000, 15000];

/** Follow the claw's events until `signal` aborts: replay from the last event seen after a drop,
 * and refetch the status on each (re)connect, so nothing missed while away stays stale. */
export async function followClawEvents(signal: AbortSignal): Promise<void> {
  const store = useClawStore;
  let attempt = 0;
  let first = true;
  while (!signal.aborted) {
    store.setState({ connection: attempt === 0 ? "connecting" : "lost" });
    const status = await refreshClawStatus();
    if (signal.aborted) return;
    if (first && status !== null) {
      expectWindowThread(status);
      first = false;
    }
    if (status === null) {
      await wait(BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)], signal);
      attempt += 1;
      continue;
    }
    const controller = new AbortController();
    const abort = () => controller.abort();
    signal.addEventListener("abort", abort);
    let silence: number | undefined;
    const arm = () => {
      window.clearTimeout(silence);
      silence = window.setTimeout(() => controller.abort(), SILENCE_MS);
    };
    try {
      const after = store.getState().lastSeq;
      const response = await authFetch(`${CLAW_API}/events?after=${after}`, {
        headers: { Accept: "text/event-stream" },
        signal: controller.signal,
      });
      if (!response.ok || !response.body) throw new Error(`events ${response.status}`);
      store.setState({ connection: "open" });
      attempt = 0;
      arm();
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        arm();
        buffer += decoder.decode(value, { stream: true });
        let split = buffer.indexOf("\n\n");
        while (split >= 0) {
          const frame = buffer.slice(0, split);
          buffer = buffer.slice(split + 2);
          const data = frame
            .split("\n")
            .filter((line) => line.startsWith("data:"))
            .map((line) => line.slice(5).trimStart())
            .join("\n");
          if (data) {
            try {
              store.getState().apply(JSON.parse(data) as ClawEvent);
            } catch (error) {
              console.error("claw event", error);
            }
          }
          split = buffer.indexOf("\n\n");
        }
      }
    } catch {
      // Dropped, aborted by the silence watchdog, or the claw routes are gone: reconnect.
    } finally {
      window.clearTimeout(silence);
      signal.removeEventListener("abort", abort);
    }
    if (signal.aborted) return;
    store.setState({ connection: "lost" });
    await wait(BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)], signal);
    attempt += 1;
  }
}

function wait(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const timer = window.setTimeout(resolve, ms);
    signal.addEventListener(
      "abort",
      () => {
        window.clearTimeout(timer);
        resolve();
      },
      { once: true },
    );
  });
}
