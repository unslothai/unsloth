// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { AUTH_SESSION_CLEARED_EVENT, authFetch, getAuthSessionEpoch } from "@/features/auth";
import { openStreamResponse } from "@/lib/open-stream-response";
import { readSseJsonEvents } from "@/lib/sse-json-events";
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
import { createEventCursor, createEventShare } from "./event-share";
import type { ClawEvent, ClawStatus } from "./types";

const CLAW_PANEL_KEY = "unsloth_claw_panel";

function readPanelOpen(): boolean {
  try {
    return globalThis.localStorage?.getItem(CLAW_PANEL_KEY) !== "0";
  } catch {
    return true;
  }
}

export function keepPanelOpen(open: boolean): void {
  try {
    localStorage.setItem(CLAW_PANEL_KEY, open ? "1" : "0");
  } catch {
    // Private mode: the agent still keeps it.
  }
}

export type ClawConnection = "idle" | "connecting" | "open" | "lost";

export type ClawLibraryTab = "memory" | "skills" | "apps" | "mcp";
export type ClawSettingsSection = "claw" | "approvals" | "telegram";

interface ClawStore extends ClawEventState {
  connection: ClawConnection;
  unavailable: boolean;
  runThreads: Record<string, string>;
  memoryFile: string | null;
  panelOpen: boolean;
  panelChosen: boolean;
  phonePanelOpen: boolean;
  replyQuote: string | null;
  settingsSection: ClawSettingsSection | null;
  skillsOpen: boolean;
  introIn: string | null;
  newJobOpen: boolean;
  runSettingsOpen: boolean;
  summaryPopup: boolean;
  task: string | null;
  skillKey: string | null;
  libraryTab: ClawLibraryTab;
  chatThreadId: string | null;
  emptyChat: boolean;
  leftChat: string | null;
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

type ClawEffectListener = (effect: ClawEffect, event: ClawEvent | null) => void;

const listeners = new Set<ClawEffectListener>();

export function onClawEffect(listener: ClawEffectListener): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function dispatch(effects: ClawEffect[], event: ClawEvent | null = null): void {
  for (const effect of effects) {
    for (const listener of listeners) {
      try {
        listener(effect, event);
      } catch (error) {
        console.error("claw effect failed", error);
      }
    }
  }
}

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

const INITIAL = {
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
  panelOpen: readPanelOpen(),
  panelChosen: false,
  phonePanelOpen: false,
  replyQuote: null,
  settingsSection: null,
  skillsOpen: false,
  introIn: null,
  emptyChat: false,
  leftChat: null,
  newJobOpen: false,
  runSettingsOpen: false,
  summaryPopup: false,
  task: null,
  skillKey: null,
  libraryTab: "memory",
  chatThreadId: null,
} satisfies Partial<ClawStore>;

export const useClawStore = create<ClawStore>()((set, get) => ({
  ...INITIAL,
  setStatus: (status) => {
    const saved = status.summary_open;
    if (typeof saved === "boolean" && !useClawStore.getState().panelChosen) {
      keepPanelOpen(saved);
      set({ panelOpen: saved, panelChosen: true });
    }
    set((state) => ({
      status,
      unavailable: false,
      // First load: status already holds the backlog; a lower number means Studio restarted.
      lastSeq:
        state.lastSeq === 0 || status.events_seq < state.lastSeq ? status.events_seq : state.lastSeq,
    }));
  },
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
    dispatch(effects, event);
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

export function forgetClaw(): void {
  const { connection, lastSeq, panelOpen } = useClawStore.getState();
  useClawStore.setState({ ...INITIAL, connection, lastSeq, panelOpen });
  dispatch([{ kind: "settingsChanged" }, { kind: "jobsChanged" }]);
}

if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => useClawStore.setState(INITIAL));
}

export async function refreshClawStatus(): Promise<ClawStatus | null> {
  const epoch = getAuthSessionEpoch();
  try {
    const status = await getClawStatus();
    if (getAuthSessionEpoch() !== epoch) return null;
    useClawStore.getState().setStatus(status);
    return status;
  } catch {
    if (getAuthSessionEpoch() === epoch) useClawStore.setState({ unavailable: true });
    return null;
  }
}

function expectWindowThread(status: ClawStatus): void {
  if (typeof window === "undefined" || window.location.pathname !== "/agent") return;
  const conversation = new URLSearchParams(window.location.search).get("conversation");
  const threadId = conversation || status.thread_id;
  if (threadId) expectThreadOpen(threadId);
}

const SILENCE_MS = 45_000;
const BACKOFF_MS = [1000, 2000, 4000, 8000, 15000];

/** Nothing happens in an agent that was never started, so it needs no stream. */
export function usesClawEvents(status: ClawStatus | null): boolean {
  return Boolean(status && (status.configured || status.running || status.starting));
}

function whenSetUp(signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const check = () => {
      if (!signal.aborted && !usesClawEvents(useClawStore.getState().status)) return;
      stop();
      signal.removeEventListener("abort", check);
      resolve();
    };
    const stop = useClawStore.subscribe(check);
    signal.addEventListener("abort", check);
    check();
  });
}

function reread(): void {
  void refreshClawStatus();
  dispatch([{ kind: "historyUpdated" }, { kind: "jobsChanged" }, { kind: "settingsChanged" }]);
}

const FRESH_MS = 1000;

export async function followClawEvents(signal: AbortSignal): Promise<void> {
  const store = useClawStore;
  const epoch = getAuthSessionEpoch();
  const live = () => !signal.aborted && getAuthSessionEpoch() === epoch;
  const cursor = createEventCursor();
  const take = (event: ClawEvent) => {
    const place = cursor.take(event);
    if (place === "seen") return;
    try {
      store.getState().apply(event);
    } catch (error) {
      console.error("claw event", error);
    }
    if (place === "missed") reread();
  };
  const share = createEventShare((message) => {
    if (!live()) return;
    if (message.kind === "event") return take(message.event);
    if (message.kind === "lost") return store.setState({ connection: "lost" });
    store.setState({ connection: "open" });
    if (message.kind !== "opened") return;
    const behind = cursor.align(message.seq);
    if (behind || message.again || !usesClawEvents(store.getState().status)) reread();
  });
  signal.addEventListener("abort", share.close, { once: true });

  store.setState({ connection: "connecting" });
  let status = await refreshClawStatus();
  for (let attempt = 0; live() && status === null; attempt += 1) {
    store.setState({ connection: attempt === 0 ? "connecting" : "lost" });
    await backoff(attempt, signal);
    if (live()) status = await refreshClawStatus();
  }
  if (!live() || status === null) return;
  expectWindowThread(status);
  if (cursor.align(status.events_seq)) reread();
  const readAt = performance.now();

  const stream = async (stop: AbortSignal) => {
    let attempt = 0;
    let again = false;
    let fresh = performance.now() - readAt < FRESH_MS;
    while (!stop.aborted && live()) {
      store.setState({ connection: attempt === 0 ? "connecting" : "lost" });
      const now = fresh ? status : await refreshClawStatus();
      if (stop.aborted) return;
      if (now === null) {
        await backoff(attempt, stop);
        attempt += 1;
        continue;
      }
      // Events may have come in since a status read earlier: its number says nothing about a restart.
      if (!fresh) again = cursor.align(now.events_seq) || again;
      fresh = false;
      try {
        const response = await openStreamResponse(authFetch, `${CLAW_API}/events?after=${cursor.seq}`, {
          headers: { Accept: "text/event-stream" },
          signal: stop,
        });
        if (!response.ok || !response.body) throw new Error(`events ${response.status}`);
        store.setState({ connection: "open" });
        share.post({ kind: "opened", seq: Math.max(now.events_seq, cursor.seq), again });
        if (again) dispatch([{ kind: "jobsChanged" }, { kind: "settingsChanged" }]);
        again = true;
        attempt = 0;
        for await (const event of readSseJsonEvents<ClawEvent>(response.body, SILENCE_MS)) {
          if (stop.aborted || !live()) return;
          share.post({ kind: "event", event });
          take(event);
        }
      } catch {
      }
      if (stop.aborted) return;
      store.setState({ connection: "lost" });
      share.post({ kind: "lost" });
      await backoff(attempt, stop);
      attempt += 1;
    }
  };

  while (live()) {
    if (!usesClawEvents(store.getState().status)) store.setState({ connection: "idle" });
    await whenSetUp(signal);
    if (!live()) return;
    const holding = new AbortController();
    const stop = () => holding.abort();
    signal.addEventListener("abort", stop, { once: true });
    const off = store.subscribe((state) => {
      if (!usesClawEvents(state.status)) stop();
    });
    await share.hold(holding.signal, () => stream(holding.signal));
    off();
    signal.removeEventListener("abort", stop);
  }
}

function backoff(attempt: number, signal: AbortSignal): Promise<void> {
  return wait(BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)], signal);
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
